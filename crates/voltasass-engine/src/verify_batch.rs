//! Multi-token batch verification (`forward_verify_batch`) for speculative
//! decoding and MTP. Runs batched QPN `HMMA.884` projections (QKV, O, Gate/Up,
//! Down) once across all `M` candidate tokens, appends K/V at `start_pos..start_pos+M`
//! for Contiguous FP32 and Paged FP16/INT8 caches, and computes exact causal
//! attention (`0..=start_pos+t`) for each query position `t`.
use super::{
    gem,
    prefill::layout,
    require, upload, DecodeEngine, Matrix, ResidentLayer, R,
};
use std::{ffi::c_void, ptr};
use voltasass_kernels_ops::NORM_THREADS;
use voltasass_runtime::{DeviceBuffer, PinnedUpload, RuntimeError};

/// Launch the batched QPN `HMMA.884` kernel on a pre-converted FP16 activation buffer.
fn fast_matmul_half(e: &DecodeEngine, w: &Matrix, half: u64, dst: u64, m: u32) -> R<()> {
    let (f, gx, gy, block) = e.batch.small_m_for(w, m);
    launch_grid!(
        e,
        f,
        [gx, gy, 1],
        block;
        half,
        w.data.device_ptr(),
        dst,
        m,
        w.n,
        w.pk,
        w.code_bytes
    )
}

/// Single-pass batched QPN `HMMA.884` projection reading weights directly once
/// (no scale-split copy), maximizing HBM bandwidth efficiency for small verification
/// batches `M = 2..16`.
fn fast_matmul(e: &DecodeEngine, w: &Matrix, src: u64, half: u64, dst: u64, m: u32) -> R<()> {
    layout(
        e,
        &e.batch.half,
        src,
        half,
        [0; 2],
        [w.k, m, 1],
        [w.k, 0],
        [w.pk, 0],
    )?;
    fast_matmul_half(e, w, half, dst, m)
}

/// Output of `QwenModel::forward_verify_batch`.
#[derive(Debug, Clone, Default)]
pub struct VerifyBatchOutput {
    /// Final layer hidden states for all `M` positions, row-major `[M * hidden_size]`.
    pub hidden_states: Vec<f32>,
    /// Greedy next-token IDs (argmax over vocab) for each position `0..M`.
    pub greedy_tokens: Vec<usize>,
    /// Optional full vocabulary logits for each position `0..M`, row-major `[M * vocab_size]`.
    pub logits: Option<Vec<f32>>,
}

/// Persistent GPU scratch buffers for `forward_verify_batch`, reused across
/// speculative decode steps to avoid per-step CUDA allocations.
pub(crate) struct VerifyScratch {
    graphs: std::collections::BTreeMap<(usize, u32), Option<voltasass_runtime::CudaGraphExec>>,
    full_graphs: std::collections::BTreeMap<(u32, u32), voltasass_runtime::CudaGraphExec>,
    max_m: usize,
    host_words: Vec<u32>,
    state_buf: DeviceBuffer,
    state_upload: PinnedUpload,
    x: DeviceBuffer,
    n: DeviceBuffer,
    res: DeviceBuffer,
    raw: DeviceBuffer,
    half: DeviceBuffer,
    qs: DeviceBuffer,
    ks: DeviceBuffer,
    vs: DeviceBuffer,
    norm_batch: DeviceBuffer,
    winners: DeviceBuffer,
    logits_batch: Option<DeviceBuffer>,
}

impl VerifyScratch {
    pub(crate) fn clear_graphs(&mut self) {
        self.graphs.clear();
        self.full_graphs.clear();
    }

    fn new(
        e: &DecodeEngine,
        layer: &ResidentLayer,
        max_m: usize,
        vocab: usize,
        need_logits: bool,
    ) -> R<Self> {
        let c = layer.c;
        let q = c.q_width();
        let k = c.kv_width();
        let h = c.hidden_size;
        let i = c.intermediate_size;
        let alloc = |width: usize| e.ctx.alloc(max_m * width * 4);
        let half = e
            .ctx
            .alloc(max_m * q.max(h).max(i).next_multiple_of(128) * 2)?;
        let norm_batch = upload(&e.ctx, &vec![0f32; max_m * h.next_multiple_of(128)])?;
        let logits_batch = if need_logits || (h % 128) == 0 {
            Some(e.ctx.alloc(max_m * vocab * 4)?)
        } else {
            None
        };
        let state_bytes = max_m * 2 * 4;
        let scratch = Self {
            graphs: Default::default(),
            full_graphs: Default::default(),
            max_m,
            host_words: vec![0; max_m * 2],
            state_buf: e.ctx.alloc(state_bytes)?,
            state_upload: PinnedUpload::new(&e.ctx, state_bytes)?,
            x: alloc(h)?,
            n: alloc(h.max(q).max(i))?,
            res: alloc(h)?,
            raw: alloc((q + 2 * k).max(2 * i).max(h))?,
            half,
            qs: alloc(q)?,
            ks: alloc(k)?,
            vs: alloc(k)?,
            norm_batch,
            winners: e.ctx.alloc(max_m * 8)?,
            logits_batch,
        };
        // Order default-stream pageable HtoD (`upload` for `norm_batch`) before the nonblocking stream.
        e.ctx.synchronize()?;
        Ok(scratch)
    }

    pub(crate) fn bytes(&self) -> usize {
        [
            &self.state_buf,
            &self.x,
            &self.n,
            &self.res,
            &self.raw,
            &self.half,
            &self.qs,
            &self.ks,
            &self.vs,
            &self.norm_batch,
            &self.winners,
        ]
        .into_iter()
        .map(DeviceBuffer::size_bytes)
        .sum::<usize>()
            + self
                .logits_batch
                .as_ref()
                .map_or(0, DeviceBuffer::size_bytes)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    e: &DecodeEngine,
    layers: &mut [ResidentLayer],
    scratch_slot: &mut Option<VerifyScratch>,
    tokens: &[usize],
    start_pos: usize,
    vocab: usize,
    table: &DeviceBuffer,
    gamma: &DeviceBuffer,
    head: &Matrix,
    last_hidden: &DeviceBuffer,
    single_norm: &DeviceBuffer,
    single_logits: &DeviceBuffer,
    candidates: &DeviceBuffer,
    need_logits: bool,
    need_hidden: bool,
    out: &mut VerifyBatchOutput,
) -> R<()> {
    let m_usize = tokens.len();
    require(m_usize > 0 && !layers.is_empty(), "empty verify batch or model")?;
    let c = layers[0].c;
    let cap = layers[0].s.capacity;
    let prefix = layers[0].s.prefix;
    require(
        start_pos <= prefix && start_pos.checked_add(m_usize).is_some_and(|end| end <= cap),
        "verify batch position exceeds capacity or skips uninitialized prefix",
    )?;
    require(
        tokens.iter().all(|&t| t < vocab),
        "verify batch token outside vocabulary",
    )?;
    let (q, k, d, h, i, hq, hk) = (
        c.q_width() as u32,
        c.kv_width() as u32,
        c.head_dim as u32,
        c.hidden_size as u32,
        c.intermediate_size as u32,
        c.num_q_heads as u32,
        c.num_kv_heads as u32,
    );
    let m = u32::try_from(m_usize)
        .map_err(|_| RuntimeError::InvalidArg("verify batch too large"))?;
    let stride = (q + 2 * k)
        .max(2 * i)
        .max(q.max(h).max(i).next_multiple_of(128));
    require(
        m <= 65535 && hq <= 65535 && m.checked_mul(stride).is_some() && h <= u32::MAX / 4,
        "verify batch exceeds transform ABI",
    )?;

    // Ensure persistent scratch is allocated and large enough.
    let realloc = match scratch_slot.as_ref() {
        None => true,
        Some(sc) => sc.max_m < m_usize,
    };
    if realloc {
        let new_max = m_usize.max(8);
        *scratch_slot = Some(VerifyScratch::new(e, &layers[0], new_max, vocab, need_logits)?);
    } else if need_logits && scratch_slot.as_ref().unwrap().logits_batch.is_none() {
        let max_m = scratch_slot.as_ref().unwrap().max_m;
        scratch_slot.as_mut().unwrap().logits_batch = Some(e.ctx.alloc(max_m * vocab * 4)?);
    }
    let sc = scratch_slot.as_mut().unwrap();

    // Stage token IDs and positions into the pinned upload buffer.
    for (t, &tok) in tokens.iter().enumerate() {
        sc.host_words[t] = tok as u32;
        sc.host_words[m_usize + t] = (start_pos + t) as u32;
    }

    let p = DeviceBuffer::device_ptr;
    let ids_ptr = p(&sc.state_buf);
    let pos_base_ptr = ids_ptr + (m_usize * 4) as u64;
    let scale = 1f32 / (d as f32).sqrt();
    let h_aligned = (c.hidden_size % 128) == 0;
    let vocab_u32 = vocab as u32;
    let arg_blocks = crate::argmax::blocks(vocab_u32);
    let arg_stride = arg_blocks * 32;

    let can_full_graph = layers[0].graphs.is_some()
        && m <= 16
        && h_aligned
        && hq / hk >= 2
        && layers.iter().all(|l| {
            l.s.paged
                .as_ref()
                .is_some_and(|pg| pg.format != super::KvFormat::Q4)
                && l.rotary_dim == c.head_dim
                && l.window >= cap
        });

    if can_full_graph {
        let max_pages = (cap as u32).div_ceil(128);
        let page_bucket = ((start_pos + m_usize) as u32)
            .div_ceil(128)
            .next_power_of_two()
            .min(max_pages);
        let key = (m, page_bucket);
        if !sc.full_graphs.contains_key(&key) {
            let logits_buf = sc.logits_batch.as_ref().unwrap();
            let group = hq / hk;
            let gx = hk * group.div_ceil(4);
            e.stream.begin_capture()?;
            let cap_res = (|| -> R<()> {
                // 1. Batched embedding gather: [M, H]
                layout(
                    e,
                    &e.batch.gather,
                    p(table),
                    p(&sc.x),
                    [ids_ptr, 0],
                    [h, m, 1],
                    [h, 0],
                    [h, 0],
                )?;

                // 2. All transformer layers in a single position-parameterized graph.
                // Layer 0 input RMSNorm runs once; subsequent layers fuse the previous
                // layer's FFN residual add with the next layer's input RMSNorm via `e.fused`.
                launch!(e, e.norm, m, NORM_THREADS; p(&sc.x), p(&layers[0].weights.input_ln), p(&sc.n), m, h, c.rms_eps)?;
                for (li, layer) in layers.iter().enumerate() {
                    let (w, s) = (&layer.weights, &layer.s);
                    let pg = s.paged.as_ref().unwrap();

                    // Batched QKV projection + optional bias (`sc.n` already RMSNormed).
                    fast_matmul(e, &w.qkv_proj, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                    if let Some(bias) = &w.qkv_bias {
                        let width = q + 2 * k;
                        layout(
                            e,
                            &e.batch.bias,
                            p(&sc.raw),
                            p(&sc.raw),
                            [p(bias), 0],
                            [width, m, 1],
                            [width, 0],
                            [width, 0],
                        )?;
                    }

                    // Per-position QK-norm + RoPE + paged KV append + causal attention via devpos.
                    let prep = match (&w.q_norm, &w.k_norm) {
                        (Some(qg), Some(kg)) => Some((&e.qkv_prep_paged16_norm, p(qg), p(kg))),
                        (None, None) => Some((&e.qkv_prep_paged16_plain, 0, 0)),
                        _ => None,
                    };
                    let fused_prep = prep.filter(|_| d == 128 && pg.scales.is_none());
                    let qkv_stride_bytes = ((q + 2 * k) as u64) * 4;
                    let q_stride_bytes = (q as u64) * 4;
                    for t in 0..m_usize {
                        let pos_dev_ptr = pos_base_ptr + (t * 4) as u64;
                        let raw_t = p(&sc.raw) + (t as u64) * qkv_stride_bytes;
                        let out_ptr = p(&sc.n) + (t as u64) * q_stride_bytes;
                        let q_ptr = if let Some((kernel, q_gamma, k_gamma)) = fused_prep {
                            let q_out_t = p(&sc.qs) + (t as u64) * q_stride_bytes;
                            launch!(e, kernel, hq + hk, 64; raw_t, q_gamma, k_gamma, p(&s.cos), p(&s.sin), q_out_t, p(&s.k), p(&s.v), pos_dev_ptr, hq, hk, c.rms_eps)?;
                            q_out_t
                        } else {
                            let raw_k = raw_t + 4 * u64::from(q);
                            let raw_v = raw_k + 4 * u64::from(k);
                            if let Some(g) = &w.q_norm {
                                launch!(e, e.norm, hq, NORM_THREADS; raw_t, p(g), raw_t, hq, d, c.rms_eps)?;
                            }
                            if let Some(g) = &w.k_norm {
                                launch!(e, e.norm, hk, NORM_THREADS; raw_k, p(g), raw_k, hk, d, c.rms_eps)?;
                            }
                            let qk_ptr = p(&s.qk);
                            let k_roped = qk_ptr + 4 * u64::from(q);
                            launch!(e, e.rope_devpos, hq + hk, 64; raw_t, p(&s.cos), p(&s.sin), qk_ptr, pos_dev_ptr, hq + hk, d)?;
                            if let Some((ks_sc, vs_sc)) = &pg.scales {
                                launch!(e, e.append8_devpos, hk, 32; k_roped, raw_v, p(&s.k), p(&s.v), p(ks_sc), p(vs_sc), pos_dev_ptr, hk)?;
                            } else {
                                launch!(e, e.append16_devpos, hk, 32; k_roped, raw_v, p(&s.k), p(&s.v), pos_dev_ptr, hk)?;
                            }
                            qk_ptr
                        };

                        if d == 128 && pg.scales.is_none() && page_bucket == 1 {
                            launch!(e, e.paged16_devpos_direct, gx, 128; q_ptr, p(&s.k), p(&s.v), p(&pg.table), out_ptr, p(&s.lse), pos_dev_ptr, group, hk, scale)?;
                        } else {
                            if let Some((ks_sc, vs_sc)) = &pg.scales {
                                launch_grid!(e, e.paged8_devpos, [gx, page_bucket, 1], 128; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(ks_sc), p(vs_sc), p(&pg.work), pos_dev_ptr, group, hk, scale)?;
                            } else {
                                launch_grid!(e, e.paged16_devpos, [gx, page_bucket, 1], 128; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(&pg.work), pos_dev_ptr, group, hk, scale)?;
                            }
                            launch!(e, e.merge_devpos, hq, 32; p(&pg.work), out_ptr, p(&s.lse), pos_dev_ptr)?;
                        }
                    }

                    // Batched O projection + Fused Residual/RMSNorm + Paired Gate/Up + Fused SwiGLU->FP16 + Down + Fused Residual/Next-RMSNorm.
                    fast_matmul(e, &w.o_proj, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                    launch!(e, e.fused, m, NORM_THREADS; p(&sc.raw), p(&sc.x), p(&w.post_attn_ln), p(&sc.res), p(&sc.n), m, h, c.rms_eps)?;
                    fast_matmul(e, &w.gate_up, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                    layout(
                        e,
                        &e.batch.silu_half,
                        p(&sc.raw),
                        p(&sc.half),
                        [0; 2],
                        [i, m, 1],
                        [i, 0],
                        [w.down_proj.pk, 0],
                    )?;
                    fast_matmul_half(e, &w.down_proj, p(&sc.half), p(&sc.raw), m)?;
                    if let Some(next_layer) = layers.get(li + 1) {
                        launch!(e, e.fused, m, NORM_THREADS; p(&sc.raw), p(&sc.res), p(&next_layer.weights.input_ln), p(&sc.x), p(&sc.n), m, h, c.rms_eps)?;
                    } else {
                        launch!(e, e.fused, m, NORM_THREADS; p(&sc.raw), p(&sc.res), p(gamma), p(&sc.x), p(&sc.norm_batch), m, h, c.rms_eps)?;
                    }
                }

                // 3. Synchronize `model.hidden` + batched LM Head + GPU Argmax (`sc.norm_batch` already RMSNormed).
                launch!(e, e.copy, h.div_ceil(128), 128; p(&sc.x) + 4 * u64::from((m - 1) * h), p(last_hidden), h)?;
                fast_matmul(e, head, p(&sc.norm_batch), p(&sc.half), p(logits_buf), m)?;
                for t in 0..m_usize {
                    let logits_ptr = p(logits_buf) + (t * vocab * 4) as u64;
                    let winner_ptr = p(&sc.winners) + (t * 8) as u64;
                    launch!(e, e.arg_tiles, arg_blocks, 32; logits_ptr, p(candidates), vocab_u32, arg_stride, vocab_u32.div_ceil(arg_stride))?;
                    launch!(e, e.arg_final, 1, 32; p(candidates), winner_ptr, arg_blocks, 32u32, arg_blocks.div_ceil(32))?;
                }
                Ok(())
            })();
            let graph = e.stream.end_capture();
            cap_res?;
            sc.full_graphs.insert(key, graph?.instantiate()?);
        }

        // SAFETY: `state_upload` and `state_buf` are owned by `VerifyScratch`, and
        // `e.stream.synchronize()` drains the stream before returning even on error.
        unsafe {
            sc.state_upload
                .enqueue(&sc.host_words[..2 * m_usize], &sc.state_buf, &e.stream)?;
        }
        let launched = sc.full_graphs[&key].launch(&e.stream);
        e.stream.synchronize()?;
        launched?;
        for layer in layers.iter_mut() {
            layer.s.prefix = start_pos + m_usize;
        }
    } else {
        // SAFETY: `state_upload` and `state_buf` are owned by `VerifyScratch`, and
        // `e.stream.synchronize()` drains the stream before returning even on error.
        unsafe {
            sc.state_upload
                .enqueue(&sc.host_words[..m_usize], &sc.state_buf, &e.stream)?;
        }
        let exec_res = (|| -> R<()> {
            // 1. Batched embedding gather: [M, H]
            layout(
                e,
                &e.batch.gather,
                p(table),
                p(&sc.x),
                [ids_ptr, 0],
                [h, m, 1],
                [h, 0],
                [h, 0],
            )?;

            // 2. Transformer layers: batched HMMA.884 GEMMs + per-position KV append & causal attention.
            for (idx, layer) in layers.iter_mut().enumerate() {
                let (w, s, window) = (&layer.weights, &mut layer.s, layer.window);

                // Input RMSNorm: [M, H]
                launch!(e, e.norm, m, NORM_THREADS; p(&sc.x), p(&w.input_ln), p(&sc.n), m, h, c.rms_eps)?;

                // Batched QKV projection: [M, q + 2k]
                fast_matmul(e, &w.qkv_proj, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                if let Some(bias) = &w.qkv_bias {
                    let width = q + 2 * k;
                    layout(
                        e,
                        &e.batch.bias,
                        p(&sc.raw),
                        p(&sc.raw),
                        [p(bias), 0],
                        [width, m, 1],
                        [width, 0],
                        [width, 0],
                    )?;
                }

                // Split Q, K, V into contiguous token-major buffers.
                for (offset, width, dst) in [(0, q, &sc.qs), (q, k, &sc.ks), (q + k, k, &sc.vs)] {
                    layout(
                        e,
                        &e.batch.copy,
                        p(&sc.raw) + 4 * u64::from(offset),
                        p(dst),
                        [0; 2],
                        [width, m, 1],
                        [q + 2 * k, 0],
                        [width, 0],
                    )?;
                }

                // Optional Q/K head RMSNorm + batched RoPE at `start_pos..start_pos+M`.
                let rot_off = (start_pos * (layer.rotary_dim / 2) * 4) as u64;
                for (buf, nheads, head_gamma) in [(&sc.qs, hq, &w.q_norm), (&sc.ks, hk, &w.k_norm)] {
                    if let Some(g) = head_gamma {
                        launch!(e, e.norm, m * nheads, NORM_THREADS; p(buf), p(g), p(buf), m * nheads, d, c.rms_eps)?;
                    }
                    layout(
                        e,
                        &e.batch.rope,
                        p(buf),
                        p(buf),
                        [p(&s.cos) + rot_off, p(&s.sin) + rot_off],
                        [layer.rotary_dim as u32 / 2, m, nheads],
                        [nheads * d, d],
                        [nheads * d, d],
                    )?;
                }

                // Append K/V rows for all M positions `start_pos..start_pos+M`.
                for t in 0..m_usize {
                    let pos = start_pos + t;
                    let k_ptr = p(&sc.ks) + (t * c.kv_width() * 4) as u64;
                    let v_ptr = p(&sc.vs) + (t * c.kv_width() * 4) as u64;
                    if let Some(pg) = &s.paged {
                        let row = (pos / 128 * c.num_kv_heads * 128 + pos % 128) as u64;
                        if let Some((ks_sc, vs_sc)) = &pg.scales {
                            launch!(e, e.append8, hk, 32; k_ptr, v_ptr, p(&s.k) + row * 128, p(&s.v) + row * 128, p(ks_sc) + row * 4, p(vs_sc) + row * 4)?;
                        } else {
                            launch!(e, e.append16, hk, 32; k_ptr, v_ptr, p(&s.k) + row * 256, p(&s.v) + row * 256)?;
                        }
                    } else {
                        let token_off = (pos * c.head_dim * 4) as u64;
                        launch!(e, e.append, hk, d; k_ptr, v_ptr, p(&s.k) + token_off, p(&s.v) + token_off, (s.capacity * c.head_dim) as u32)?;
                    }
                }

                // Causal attention for each position `t = 0..M` (using GQA4 cooperative paged attention when group >= 2).
                for t in 0..m_usize {
                    let pos = start_pos + t;
                    let seq = (pos + 1) as u32;
                    let q_ptr = p(&sc.qs) + (t * c.q_width() * 4) as u64;
                    let out_ptr = p(&sc.n) + (t * c.q_width() * 4) as u64;
                    if pos + 1 > window {
                        let visible = window as u32;
                        let group = hq / hk;
                        for g in 0..hk {
                            let qo = u64::from(g * group * d) * 4;
                            let ko = (g as usize * s.capacity + pos + 1 - window) as u64 * u64::from(d) * 4;
                            launch!(e, e.attn, group, 32; q_ptr + qo, p(&s.k) + ko, p(&s.v) + ko, out_ptr + qo, p(&s.lse) + u64::from(g * group) * 4, group, 1u32, visible, d, scale)?;
                        }
                    } else if let Some(pg) = &s.paged {
                        let splits = seq.div_ceil(128);
                        let tail = seq - (splits - 1) * 128;
                        let group = hq / hk;
                        if group >= 2 {
                            let gx = hk * group.div_ceil(4);
                            if let Some((ks_sc, vs_sc)) = &pg.scales {
                                launch_grid!(e, e.paged8_gqa4, [gx, splits, 1], 128; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(ks_sc), p(vs_sc), p(&pg.work), group, hk, splits, tail, scale)?;
                            } else {
                                launch_grid!(e, e.paged16_gqa4, [gx, splits, 1], 128; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(&pg.work), group, hk, splits, tail, scale)?;
                            }
                        } else if let Some((ks_sc, vs_sc)) = &pg.scales {
                            launch_grid!(e, e.paged8, [hq, splits, 1], 32; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(ks_sc), p(vs_sc), p(&pg.work), group, hk, splits, tail, scale)?;
                        } else {
                            launch_grid!(e, e.paged16, [hq, splits, 1], 32; q_ptr, p(&s.k), p(&s.v), p(&pg.table), p(&pg.work), group, hk, splits, tail, scale)?;
                        }
                        launch!(e, e.merge, hq, 32; p(&pg.work), out_ptr, p(&s.lse), splits)?;
                    } else if let Some(runner) = s.split_full.as_ref().filter(|_| seq as usize == s.capacity)
                    {
                        unsafe {
                            runner.launch(&e.stream, q_ptr, p(&s.k), p(&s.v), out_ptr, p(&s.lse), scale)?;
                        }
                    } else if let Some(sw) = s.split_work.as_ref().filter(|_| seq >= 64) {
                        let splits = 32u32;
                        let cap_stride = s.capacity as u32;
                        let group = hq / hk;
                        let base = seq / splits;
                        let rem = seq % splits;
                        launch_grid!(e, e.split, [hq, splits, 1], 32; q_ptr, p(&s.k), p(&s.v), p(sw), group, cap_stride, splits, base, rem, scale)?;
                        launch!(e, e.merge, hq, 32; p(sw), out_ptr, p(&s.lse), splits)?;
                    } else {
                        let groups = if pos + 1 == s.capacity { 1 } else { hk };
                        let q_per = hq / groups;
                        for g in 0..groups {
                            let qo = u64::from(g * q_per * d) * 4;
                            let ko = g as u64 * s.capacity as u64 * u64::from(d) * 4;
                            launch!(e, e.attn, q_per, 32; q_ptr + qo, p(&s.k) + ko, p(&s.v) + ko, out_ptr + qo, p(&s.lse) + u64::from(g * q_per) * 4, q_per, hk / groups, seq, d, scale)?;
                        }
                    }
                }

                // Cache position-independent work for all verify widths m <= 16.
                let bucket = m <= 16;
                let slot = (layer.graphs.is_some() && bucket).then(|| sc.graphs.entry((idx, m)).or_default());
                super::segment(&e.stream, slot, || {
                    // Batched O projection + Fused Residual/RMSNorm + Paired Gate/Up + Fused SwiGLU->FP16 + Down + Residual Add.
                    fast_matmul(e, &w.o_proj, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                    launch!(e, e.fused, m, NORM_THREADS; p(&sc.raw), p(&sc.x), p(&w.post_attn_ln), p(&sc.res), p(&sc.n), m, h, c.rms_eps)?;
                    fast_matmul(e, &w.gate_up, p(&sc.n), p(&sc.half), p(&sc.raw), m)?;
                    layout(
                        e,
                        &e.batch.silu_half,
                        p(&sc.raw),
                        p(&sc.half),
                        [0; 2],
                        [i, m, 1],
                        [i, 0],
                        [w.down_proj.pk, 0],
                    )?;
                    fast_matmul_half(e, &w.down_proj, p(&sc.half), p(&sc.raw), m)?;
                    launch!(e, e.add, (m * h).div_ceil(128), 128; p(&sc.raw), p(&sc.res), p(&sc.x), m * h)?;

                    Ok(())
                })?;
                s.prefix = start_pos + m_usize;
            }

            // Keep `model.hidden` synchronized with the final token of the batch.
            launch!(e, e.copy, h.div_ceil(128), 128; p(&sc.x) + 4 * u64::from((m - 1) * h), p(last_hidden), h)?;

            // 3. Final RMSNorm + batched LM Head (`HMMA.884`) + GPU Argmax for all M positions.
            if h_aligned {
                let logits_buf = sc.logits_batch.as_ref().unwrap();
                launch!(e, e.norm, m, NORM_THREADS; p(&sc.x), p(gamma), p(&sc.norm_batch), m, h, c.rms_eps)?;
                fast_matmul(e, head, p(&sc.norm_batch), p(&sc.half), p(logits_buf), m)?;
                for t in 0..m_usize {
                    let logits_ptr = p(logits_buf) + (t * vocab * 4) as u64;
                    let winner_ptr = p(&sc.winners) + (t * 8) as u64;
                    launch!(e, e.arg_tiles, arg_blocks, 32; logits_ptr, p(candidates), vocab_u32, arg_stride, vocab_u32.div_ceil(arg_stride))?;
                    launch!(e, e.arg_final, 1, 32; p(candidates), winner_ptr, arg_blocks, 32u32, arg_blocks.div_ceil(32))?;
                }
            } else {
                for t in 0..m_usize {
                    let x_row = p(&sc.x) + (t * c.hidden_size * 4) as u64;
                    launch!(e, e.norm, 1, NORM_THREADS; x_row, p(gamma), p(single_norm), 1u32, h, c.rms_eps)?;
                    let logits_ptr = if need_logits {
                        p(sc.logits_batch.as_ref().unwrap()) + (t * vocab * 4) as u64
                    } else {
                        p(single_logits)
                    };
                    gem(e, head, p(single_norm), logits_ptr)?;
                    let winner_ptr = p(&sc.winners) + (t * 8) as u64;
                    launch!(e, e.arg_tiles, arg_blocks, 32; logits_ptr, p(candidates), vocab_u32, arg_stride, vocab_u32.div_ceil(arg_stride))?;
                    launch!(e, e.arg_final, 1, 32; p(candidates), winner_ptr, arg_blocks, 32u32, arg_blocks.div_ceil(32))?;
                }
            }
            Ok(())
        })();

        // 4. Single synchronization and error check.
        e.stream.synchronize()?;
        exec_res?;
    }

    out.hidden_states.clear();
    if need_hidden {
        out.hidden_states.resize(m_usize * c.hidden_size, 0.);
        sc.x.copy_to(&mut out.hidden_states)?;
    }

    let raw_winners = &mut sc.host_words[..m_usize * 2];
    sc.winners.copy_to(raw_winners)?;
    out.greedy_tokens.clear();
    out.greedy_tokens.reserve(m_usize);
    for t in 0..m_usize {
        let id = raw_winners[t * 2] as usize;
        if id >= vocab {
            return Err(RuntimeError::InvalidArg("no candidate token in verify batch"));
        }
        out.greedy_tokens.push(id);
    }

    if need_logits {
        let logits = out.logits.get_or_insert_with(Vec::new);
        logits.resize(m_usize * vocab, 0.);
        sc.logits_batch.as_ref().unwrap().copy_to(logits)?;
    } else {
        out.logits = None;
    }
    Ok(())
}
