//! DFlash 2 block-diffusion speculative draft model (SM70 native SASS).
//!
//! Supports `DFlash2DraftModel` checkpoints (`config.json` + `model.safetensors`),
//! dynamically configured for both 27B (`H=5120, is_causal=false`) and 35B
//! (`H=2048, is_causal=true`) architectures:
//! - Q4S-G128 QPN K32 HMMA for `fc`, `q/k/v/o_proj`, and paired `gate+up` / `down_proj`
//! - Full FP32 precision for `kernel_projection`, `base_kernel`, all RMSNorms,
//!   and `candidate_selector.hidden_projection`
//! - Host-resident BF16 codebooks (`predecessor_codebook`, `successor_codebook`)
//!   for zero-VRAM Candidate Selector Greedy Walk.

use crate::{
    batch_ops::{image, Op},
    native::{butterfly, manifest, Code},
    safetensors::{json_file, Dtype, Safetensors, Value},
};
use std::{
    error::Error,
    ffi::c_void,
    path::Path,
    ptr,
    thread,
    time::Duration,
};
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_kernels_attn::build_gqa_verify_attn_f32_devpos_cubin;
use voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_cubin;
use voltasass_kernels_ops::{build_rmsnorm_f32_cubin, NORM_THREADS};
use voltasass_pack::{
    fp16::{f16_to_f64, f64_to_f16},
    qpn::{lane_to_n, PI},
};
use voltasass_runtime::{
    CudaContext, CudaFunction, CudaGraphExec, CudaStream, DeviceBuffer, DeviceScalar, RuntimeError,
};
use voltasass_toolchain::isa::*;

type R<T> = Result<T, RuntimeError>;
type Res<T> = Result<T, Box<dyn Error>>;

macro_rules! launch_grid_on {
    ($stream:expr, $f:expr, $grid:expr, $block:expr; $($arg:expr),*) => {{
        unsafe {
            $f.launch(
                $grid,
                [$block, 1, 1],
                0,
                $stream.as_raw(),
                &mut [$(ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),*],
            )
        }
    }};
}

/// Dynamic DFlash 2 architecture configuration loaded from `config.json`.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub vocab_size: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub mask_token_id: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Res<Self> {
        let j = json_file(dir.join("config.json"))?;
        let usize_field = |v: &Value, k: &str| -> Res<usize> {
            Ok(v.get(k)?.scalar()?.parse::<f64>()? as usize)
        };
        let f64_field = |v: &Value, k: &str| -> Res<f64> { Ok(v.get(k)?.scalar()?.parse()?) };
        let bool_opt = |v: &Value, k: &str, default: bool| -> bool {
            v.get(k)
                .and_then(Value::scalar)
                .ok()
                .and_then(|s| match s {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                })
                .unwrap_or(default)
        };

        let dc = j.get("dflash_config")?;
        let target_layer_ids = dc
            .get("target_layer_ids")?
            .arr()?
            .iter()
            .map(|v| Ok(v.scalar()?.parse::<usize>()?))
            .collect::<Res<Vec<_>>>()?;

        let rope_theta = j
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::scalar)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .or_else(|| {
                j.get("rope_theta")
                    .and_then(Value::scalar)
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
            })
            .unwrap_or(10_000_000.0);

        let sliding_window = j
            .get("sliding_window")
            .and_then(Value::scalar)
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2048);

        let cfg = Self {
            hidden_size: usize_field(&j, "hidden_size")?,
            intermediate_size: usize_field(&j, "intermediate_size")?,
            num_hidden_layers: usize_field(&j, "num_hidden_layers")?,
            num_attention_heads: usize_field(&j, "num_attention_heads")?,
            num_key_value_heads: usize_field(&j, "num_key_value_heads")?,
            head_dim: usize_field(&j, "head_dim")?,
            rms_norm_eps: f64_field(&j, "rms_norm_eps")? as f32,
            rope_theta,
            sliding_window,
            is_causal: bool_opt(&j, "is_causal", false),
            vocab_size: usize_field(&j, "vocab_size")?,
            block_size: usize_field(dc, "block_size")?,
            conv_kernel_size: usize_field(dc, "conv_kernel_size")?,
            conv_group_size: usize_field(dc, "conv_group_size")?,
            mask_token_id: usize_field(dc, "mask_token_id")?,
            selector_rank: usize_field(dc, "selector_rank")?,
            selector_top_k: usize_field(dc, "selector_top_k")?,
            target_layer_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Res<()> {
        if self.hidden_size == 0
            || self.hidden_size % 128 != 0
            || self.conv_group_size == 0
            || !self.conv_group_size.is_power_of_two()
            || self.hidden_size % self.conv_group_size != 0
            || self.block_size < 2
            || self.num_hidden_layers == 0
            || self.target_layer_ids.is_empty()
            || self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
            || !matches!(self.head_dim, 64 | 128)
        {
            return Err("invalid DFlash2Config dimensions".into());
        }
        Ok(())
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    pub fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

/// Per-stage accumulated wall-clock timings for DFlash 2 speculative decoding.
#[derive(Debug, Clone, Default)]
pub struct DFlash2Timings {
    pub ctx_update: Duration,
    pub draft: Duration,
    pub lm_head: Duration,
    pub selector: Duration,
    pub verify: Duration,
}

/// End-to-end run summary for `HybridModel::generate_with_dflash2`.
#[derive(Debug, Clone, Default)]
pub struct DFlash2Run {
    pub tokens: Vec<usize>,
    pub reused: usize,
    pub ttft: Duration,
    pub decode: Duration,
    pub verify_steps: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub rollbacks: usize,
    pub timings: DFlash2Timings,
}

impl DFlash2Run {
    /// Average acceptance length `AL = decoded_tokens / verify_steps`.
    pub fn avg_acceptance_length(&self) -> f64 {
        let decoded = self.tokens.len().saturating_sub(1);
        if self.verify_steps == 0 {
            0.0
        } else {
            decoded as f64 / self.verify_steps as f64
        }
    }

    /// Decode throughput (tokens/sec, excluding prefill).
    pub fn decode_tok_s(&self) -> f64 {
        let decoded = self.tokens.len().saturating_sub(1);
        let secs = self.decode.as_secs_f64();
        if decoded == 0 || secs == 0.0 {
            0.0
        } else {
            decoded as f64 / secs
        }
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> R<DeviceBuffer> {
    let mut buf = ctx.alloc(std::mem::size_of_val(data))?;
    buf.copy_from(data)?;
    Ok(buf)
}

/// Q4S-G128 K32 QPN matrix resident in V100 VRAM for HMMA batched projections.
struct QpnMatrix {
    data: DeviceBuffer,
    n: u32,
    k: u32,
    pk: u32,
    code_bytes: u32,
}

#[inline(always)]
fn code_offset_k32(group: usize, lane: usize) -> usize {
    ((group / 2) * 32 + lane) * 16 + (group % 2) * 8
}

#[inline(always)]
fn pack_row_k32(row: &[f32], code: &mut [u8], scale: &mut [u8], lane: usize) -> std::io::Result<()> {
    for (g, group) in row.chunks_exact(128).enumerate() {
        let mut lo = 0f32;
        let mut hi = 0f32;
        for &v in group {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let s = (f64::from(-lo) / 8.).max(f64::from(hi) / 7.);
        let bits = if s == 0. { 0x3c00 } else { f64_to_f16(s) };
        if !(1..0x7c00).contains(&bits) {
            return Err(std::io::Error::other("unrepresentable Q4S scale"));
        }
        let ix = (g * 32 + lane) * 2;
        scale[ix..ix + 2].copy_from_slice(&bits.to_le_bytes());
        let divisor = f16_to_f64(bits);
        for (kk, v) in group.chunks_exact(16).enumerate() {
            let ix = code_offset_k32(g * 8 + kk, lane);
            for (pair, dst) in PI.chunks_exact(2).zip(&mut code[ix..ix + 8]) {
                let q = |p: usize| {
                    ((f64::from(v[p]) / divisor).round_ties_even().clamp(-8., 7.) as i8 + 8) as u8
                };
                *dst = q(pair[0]) | (q(pair[1]) << 4);
            }
        }
    }
    Ok(())
}

impl QpnMatrix {
    fn from_f32_rows(
        ctx: &CudaContext,
        rows: usize,
        k: usize,
        get_row: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Res<Self> {
        let pk = k.next_multiple_of(128);
        let tiles = rows.div_ceil(32);
        let tile_code_bytes = 16 * pk;
        let tile_scale_bytes = pk / 2;
        let code_bytes = tiles * tile_code_bytes;
        let mut payload = vec![0u8; code_bytes + tiles * tile_scale_bytes];
        let (codes, scales) = payload.split_at_mut(code_bytes);

        let workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(tiles)
            .max(1);
        let slab = tiles.div_ceil(workers);
        let err: std::sync::Mutex<Option<std::io::Error>> = std::sync::Mutex::new(None);
        thread::scope(|scope| {
            for (w_idx, (c_chunk, s_chunk)) in codes
                .chunks_mut(slab * tile_code_bytes)
                .zip(scales.chunks_mut(slab * tile_scale_bytes))
                .enumerate()
            {
                let start_tile = w_idx * slab;
                let get_row = &get_row;
                let err = &err;
                scope.spawn(move || {
                    let mut row_buf = vec![0.0f32; pk];
                    for (local_t, (c_tile, s_tile)) in c_chunk
                        .chunks_exact_mut(tile_code_bytes)
                        .zip(s_chunk.chunks_exact_mut(tile_scale_bytes))
                        .enumerate()
                    {
                        let tile = start_tile + local_t;
                        for lane in 0..32 {
                            let r = lane_to_n(lane, tile);
                            if r < rows {
                                get_row(r, &mut row_buf[..k]);
                                if pk > k {
                                    row_buf[k..pk].fill(0.0);
                                }
                                if let Err(e) = pack_row_k32(&row_buf, c_tile, s_tile, lane) {
                                    *err.lock().unwrap() = Some(e);
                                    return;
                                }
                            } else {
                                // Zero-padded lanes get scale 1.0 (0x3c00) and zero codes (0x88).
                                for g in 0..(pk / 128) {
                                    let ix = (g * 32 + lane) * 2;
                                    s_tile[ix..ix + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                                    for kk in 0..8 {
                                        let cix = code_offset_k32(g * 8 + kk, lane);
                                        c_tile[cix..cix + 8].fill(0x88);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e.into());
        }
        Ok(Self {
            data: upload(ctx, &payload)?,
            n: rows as u32,
            k: k as u32,
            pk: pk as u32,
            code_bytes: code_bytes as u32,
        })
    }

    fn load_single(st: &mut Safetensors, ctx: &CudaContext, name: &str) -> Res<Self> {
        let info = st.info(name)?.clone();
        if info.shape.len() != 2 {
            return Err(format!("{name}: expected 2D tensor, got {:?}", info.shape).into());
        }
        let (n, k) = (info.shape[0], info.shape[1]);
        let mut raw = Vec::new();
        let dt = st.read_raw(name, 0, n * k, &mut raw)?;
        let w = dt_width(dt);
        Self::from_f32_rows(ctx, n, k, |r, dst| {
            let off = r * k * w;
            dt.decode_into(&raw[off..off + k * w], dst);
        })
    }

    fn load_paired(
        st: &mut Safetensors,
        ctx: &CudaContext,
        gate_name: &str,
        up_name: &str,
    ) -> Res<Self> {
        let g_info = st.info(gate_name)?.clone();
        let u_info = st.info(up_name)?.clone();
        if g_info.shape.len() != 2 || g_info.shape != u_info.shape {
            return Err(format!("{gate_name} / {up_name}: shape mismatch").into());
        }
        let (n, k) = (g_info.shape[0], g_info.shape[1]);
        let mut raw_g = Vec::new();
        let mut raw_u = Vec::new();
        let dt_g = st.read_raw(gate_name, 0, n * k, &mut raw_g)?;
        let dt_u = st.read_raw(up_name, 0, n * k, &mut raw_u)?;
        let wg = dt_width(dt_g);
        let wu = dt_width(dt_u);
        // Interleave rows: even rows = gate, odd rows = up (matches `batch_ops::Op::Silu`).
        Self::from_f32_rows(ctx, 2 * n, k, |r, dst| {
            let src_row = r / 2;
            if r % 2 == 0 {
                let off = src_row * k * wg;
                dt_g.decode_into(&raw_g[off..off + k * wg], dst);
            } else {
                let off = src_row * k * wu;
                dt_u.decode_into(&raw_u[off..off + k * wu], dst);
            }
        })
    }
}

#[inline]
fn dt_width(dt: Dtype) -> usize {
    match dt {
        Dtype::F32 => 4,
        Dtype::F16 | Dtype::BF16 => 2,
    }
}

/// Native SM70 SASS FP32 GEMM: `Y[M, N] = X[M, K] @ W[N, K]^T` for `1 <= M <= 8`, `K % 128 == 0`.
/// Each warp computes 1 output row across all `M` tokens, reading `W` once via `LDG.E.128`.
/// Caller ensures `X` has at least `8 * K` readable floats (zero-padded or scratch-backed).
/// Launch: `grid = [N.div_ceil(4), 1, 1]`, `block = [128, 1, 1]`.
fn build_dflash2_gemm_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        "dflash2_gemm_f32",
        vec![
            P::ptr("x"),
            P::ptr("w"),
            P::ptr("y"),
            P::u32("m"),
            P::u32("n"),
            P::u32("k"),
        ],
    );
    m.reg_count = 64;
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 17, 18]);

    // row_n = ctid_x * 4 + (tid_x >> 5)
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(shf_r_u32_hi_imm(2, RZ, 5, 0));
    c.op(mov32i(3, 4));
    c.op(imad(1, 1, 3, 2));
    c.op(isetp_u32(0, Compare::Ge, 1, 17));
    c.op(exit().pred(0, false));

    c.result(s2r(0, Special::LaneId));
    // R5 = k * 4 (row stride in bytes)
    c.op(imad(5, 18, 3, RZ));
    // w_ptr += row_n * k_bytes + lane * 16
    c.op(imad_wide(12, 1, 5, 12));
    c.op(mov32i(3, 16));
    c.op(imad_wide(12, 0, 3, 12));
    // x_base_ptr += lane * 16
    c.op(imad_wide(10, 0, 3, 10));
    // y_ptr += row_n * 4
    c.op(mov32i(3, 4));
    c.op(imad_wide(14, 1, 3, 14));

    // R4 = k >> 7 (iterations of 128 floats), R6 = 512 (bytes/iter), R7 = 1
    c.op(shf_r_u32_hi_imm(4, RZ, 7, 18));
    c.op(mov32i(6, 512));
    c.op(mov32i(7, 1));
    for r in 32..40 {
        c.op(mov(r, RZ));
    }

    let loop_top = c.0.len();
    c.result(ldg(20, 12, Width::B128, Scope::Sys));
    c.op(mov(28, 10));
    c.op(mov(29, 11));
    for mi in 0..8u8 {
        c.result(ldg(24, 28, Width::B128, Scope::Sys));
        for j in 0..4u8 {
            c.op(ffma(32 + mi, 24 + j, 20 + j, 32 + mi));
        }
        if mi < 7 {
            c.op(imad_wide(28, 5, 7, 28));
        }
    }
    c.op(imad_wide(10, 6, 7, 10));
    c.op(imad_wide(12, 6, 7, 12));
    c.op(iadd_imm(4, 4, -1));
    c.op(isetp_u32(0, Compare::Ne, 4, RZ));
    let back = ((loop_top as i64) - (c.0.len() as i64) - 1) * 16;
    c.op(bra(back).pred(0, false));

    // Warp butterfly reduction across all 8 accumulators (all 32 lanes active).
    for mi in 0..8u8 {
        for delta in [16, 8, 4, 2, 1] {
            c.result(butterfly(24, 32 + mi, delta));
            c.op(fadd(32 + mi, 32 + mi, 24));
        }
    }

    // Only lane 0 stores the M output elements.
    c.op(isetp_u32(1, Compare::Ne, 0, RZ));
    c.op(exit().pred(1, false));
    c.op(mov32i(3, 4));
    c.op(imad(3, 17, 3, RZ)); // R3 = n * 4 (Y row stride in bytes)
    for mi in 0..8u8 {
        c.op(mov32i(2, u32::from(mi)));
        c.op(isetp_u32(0, Compare::Lt, 2, 16));
        c.store(stg(14, 32 + mi, Width::B32, Scope::Sys).pred(0, false));
        if mi < 7 {
            c.op(imad_wide(14, 3, 7, 14));
        }
    }
    c.finish(m)
}

/// Native SM70 SASS dynamic 2-tap grouped convolution (prepare or finish + optional residual).
/// `out[i, d] = sum_{tap=0..min(k_conv, i+1)} (base[side, tap, d] + delta[i, side, tap, d >> group_shift]) * x[i - tap, d] + (add_res ? res[i, d] : 0)`
/// Launch: `grid = [h.div_ceil(128), W, 1]`, `block = [128, 1, 1]`.
fn build_dflash2_conv_apply_cubin() -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        "dflash2_conv_apply",
        vec![
            P::ptr("x"),
            P::ptr("delta"),
            P::ptr("base"),
            P::ptr("res"),
            P::ptr("out"),
            P::u32("h"),
            P::u32("k_conv"),
            P::u32("groups"),
            P::u32("group_shift"),
            P::u32("side"),
            P::u32("add_res"),
        ],
    );
    m.reg_count = 40;
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 25]);

    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    let mut cy = s2r(2, Special::CtaidX);
    cy.hi += 1 << 8; // SR_CTAID.Y = token index i
    c.result(cy);
    c.op(mov32i(3, 128));
    c.op(imad(0, 1, 3, 0)); // R0 = d
    c.op(isetp_u32(0, Compare::Ge, 0, 20));
    c.op(exit().pred(0, false));

    // R3 = g = d >> group_shift
    c.op(shf_r_hi(3, RZ, 23, 0));
    c.op(mov(4, RZ)); // acc = 0.0
    c.op(mov(5, RZ)); // tap = 0
    c.op(mov32i(9, 4)); // sizeof(f32)

    let loop_top = c.0.len();
    c.op(isetp_u32(0, Compare::Ge, 5, 21));
    let br_end1 = c.0.len();
    c.op(nop());
    c.op(isetp_u32(0, Compare::Gt, 5, 2));
    let br_end2 = c.0.len();
    c.op(nop());

    // base[(side * k_conv + tap) * h + d]
    c.op(imad(6, 24, 21, 5));
    c.op(imad(6, 6, 20, 0));
    c.op(imad_wide(26, 6, 9, 14));
    c.result(ldg(7, 26, Width::B32, Scope::Sys));

    // delta[((i * 2 + side) * k_conv + tap) * groups + g]
    c.op(iadd3(6, 2, 2, 24));
    c.op(imad(6, 6, 21, 5));
    c.op(imad(6, 6, 22, 3));
    c.op(imad_wide(26, 6, 9, 12));
    c.result(ldg(8, 26, Width::B32, Scope::Sys));

    // x[(i - tap) * h + d]
    c.op(mov32i(6, u32::MAX));
    c.op(imad(6, 5, 6, 2));
    c.op(imad(6, 6, 20, 0));
    c.op(imad_wide(26, 6, 9, 10));
    c.result(ldg(28, 26, Width::B32, Scope::Sys));

    c.op(fadd(7, 7, 8));
    c.op(ffma(4, 7, 28, 4));
    c.op(iadd_imm(5, 5, 1));
    let back = ((loop_top as i64) - (c.0.len() as i64) - 1) * 16;
    c.op(bra(back));

    let loop_done = c.0.len();
    c.0[br_end1] = bra(((loop_done as i64) - (br_end1 as i64) - 1) * 16)
        .pred(0, false)
        .with_stall(15);
    c.0[br_end2] = bra(((loop_done as i64) - (br_end2 as i64) - 1) * 16)
        .pred(0, false)
        .with_stall(15);

    // out_idx = i * h + d
    c.op(imad(6, 2, 20, 0));
    c.op(isetp_u32(0, Compare::Eq, 25, RZ));
    let br_skip_res = c.0.len();
    c.op(nop());
    c.op(imad_wide(26, 6, 9, 16));
    c.result(ldg(7, 26, Width::B32, Scope::Sys));
    c.op(fadd(4, 4, 7));
    let store_pc = c.0.len();
    c.0[br_skip_res] = bra(((store_pc as i64) - (br_skip_res as i64) - 1) * 16)
        .pred(0, false)
        .with_stall(15);

    c.op(imad_wide(26, 6, 9, 18));
    c.store(stg(26, 4, Width::B32, Scope::Sys));
    c.finish(m)
}

fn build_dflash2_set_pos_ctx_cubin() -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        "dflash2_set_pos_ctx",
        vec![P::ptr("dst"), P::u32("pos"), P::u32("ctx_len")],
    );
    m.max_threads_per_block = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 13]);
    c.store(stg(10, 12, Width::B32, Scope::Sys));
    c.op(mov32i(2, 4));
    c.op(mov32i(3, 1));
    c.op(imad_wide(10, 2, 3, 10));
    c.store(stg(10, 13, Width::B32, Scope::Sys));
    c.finish(m)
}

fn build_dflash2_rope_devpos_cubin() -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        "dflash2_rope_devpos",
        vec![
            P::ptr("data"),
            P::ptr("cos"),
            P::ptr("sin"),
            P::ptr("dev_pos_ctx"),
            P::u32("half_d"),
            P::u32("sy"),
            P::u32("sz"),
        ],
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20]);
    for (r, dim) in [(1, 0), (2, 1), (3, 2)] {
        let mut i = s2r(r, Special::CtaidX);
        i.hi += dim << 8;
        c.result(i);
    }
    c.result(s2r(0, Special::TidX));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0));
    c.op(isetp_u32(0, Compare::Ge, 0, 18));
    c.op(exit().pred(0, false));
    c.op(mov32i(4, 4));
    c.op(imad(6, 2, 19, 0));
    c.op(imad(6, 3, 20, 6));
    c.op(imad_wide(10, 6, 4, 10));
    c.op(imad_wide(22, 18, 4, 10));
    c.result(ldg(8, 10, Width::B32, Scope::Sys));
    c.result(ldg(9, 22, Width::B32, Scope::Sys));
    c.result(ldg(5, 16, Width::B32, Scope::Sys));
    c.op(iadd3(5, 5, 2, RZ));
    c.op(imad(7, 5, 18, 0));
    c.op(imad_wide(12, 7, 4, 12));
    c.op(imad_wide(14, 7, 4, 14));
    c.result(ldg(26, 12, Width::B32, Scope::Sys));
    c.result(ldg(27, 14, Width::B32, Scope::Sys));
    c.op(fmul(28, 9, 27));
    c.op(mov32i(29, (-1f32).to_bits()));
    c.op(fmul(28, 28, 29));
    c.op(ffma(28, 8, 26, 28));
    c.op(fmul(27, 8, 27));
    c.op(ffma(27, 9, 26, 27));
    c.store(stg(10, 28, Width::B32, Scope::Sys));
    c.store(stg(22, 27, Width::B32, Scope::Sys));
    c.finish(m)
}

fn build_dflash2_kv_append_devpos_cubin() -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        "dflash2_kv_append_devpos",
        vec![
            P::ptr("k_src"),
            P::ptr("v_src"),
            P::ptr("k_cache"),
            P::ptr("v_cache"),
            P::ptr("dev_ctx_len"),
            P::u32("d"),
            P::u32("kv_w"),
            P::u32("kv_stride"),
        ],
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 21, 22]);
    for (r, dim) in [(1, 0), (2, 1), (3, 2)] {
        let mut i = s2r(r, Special::CtaidX);
        i.hi += dim << 8;
        c.result(i);
    }
    c.result(s2r(0, Special::TidX));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0));
    c.op(isetp_u32(0, Compare::Ge, 0, 20));
    c.op(exit().pred(0, false));
    c.result(ldg(5, 18, Width::B32, Scope::Sys));
    c.op(imad(6, 2, 21, 0));
    c.op(imad(6, 3, 20, 6));
    c.op(mov32i(4, 4));
    c.op(imad_wide(10, 6, 4, 10));
    c.op(imad_wide(12, 6, 4, 12));
    c.result(ldg(8, 10, Width::B32, Scope::Sys));
    c.result(ldg(9, 12, Width::B32, Scope::Sys));
    c.op(iadd3(5, 5, 2, RZ));
    c.op(imad(7, 3, 22, 5));
    c.op(imad(7, 7, 20, 0));
    c.op(imad_wide(14, 7, 4, 14));
    c.op(imad_wide(16, 7, 4, 16));
    c.store(stg(14, 8, Width::B32, Scope::Sys));
    c.store(stg(16, 9, Width::B32, Scope::Sys));
    c.finish(m)
}

struct DFlash2LayerWeights {
    input_ln: DeviceBuffer,
    post_attn_ln: DeviceBuffer,
    attn_conv_proj: DeviceBuffer, // FP32 [2 * K_conv * groups, H]
    attn_conv_base: DeviceBuffer, // FP32 [2, K_conv, H]
    mlp_conv_proj: DeviceBuffer,  // FP32 [2 * K_conv * groups, H]
    mlp_conv_base: DeviceBuffer,  // FP32 [2, K_conv, H]
    q_proj: QpnMatrix,
    k_proj: QpnMatrix,
    v_proj: QpnMatrix,
    o_proj: QpnMatrix,
    q_norm: DeviceBuffer,         // FP32 [head_dim]
    k_norm: DeviceBuffer,         // FP32 [head_dim]
    gate_up: QpnMatrix,           // Paired interleaved [2 * I, H]
    down_proj: QpnMatrix,         // [H, I]
}

struct DFlash2KvCache {
    k: DeviceBuffer, // FP32 [hkv, kv_stride, head_dim]
    v: DeviceBuffer, // FP32 [hkv, kv_stride, head_dim]
}

struct DFlash2Ops {
    hmma: CudaFunction,
    norm: CudaFunction,
    copy: CudaFunction,
    half: CudaFunction,
    rope: CudaFunction,
    silu: CudaFunction,
    attn_devpos: CudaFunction,
    set_pos_ctx: CudaFunction,
    rope_devpos: CudaFunction,
    kv_append_devpos: CudaFunction,
    gemm_f32: CudaFunction,
    conv_apply: CudaFunction,
}

struct DFlash2Scratch {
    max_ctx_chunk: usize,
    // Context update scratch (sized for max_ctx_chunk)
    ctx_half: DeviceBuffer,
    ctx_proj: DeviceBuffer,
    ctx_norm: DeviceBuffer,
    ctx_k: DeviceBuffer,
    ctx_v: DeviceBuffer,
    kv_shift_tmp: DeviceBuffer, // [Hkv, sliding_window, D] staging for race-free window shift
    // Draft block scratch (sized for W = block_size, padded to >= 8 rows for gemm_f32)
    x: DeviceBuffer,           // [W, H]
    y: DeviceBuffer,           // [W, H]
    n: DeviceBuffer,           // [max(W, 8), H]
    delta: DeviceBuffer,       // [W, 2 * K_conv * groups]
    prepared: DeviceBuffer,    // [W, H]
    half: DeviceBuffer,        // [W, max(H, I, Q)] FP16
    q: DeviceBuffer,           // [W, Hq * D]
    k: DeviceBuffer,           // [W, Hkv * D]
    v: DeviceBuffer,           // [W, Hkv * D]
    attn_out: DeviceBuffer,    // [W, Hq * D]
    lse: DeviceBuffer,         // [Hq]
    o: DeviceBuffer,           // [W, H]
    gu_out: DeviceBuffer,      // [W, 2 * I]
    mid: DeviceBuffer,         // [W, I]
    z: DeviceBuffer,           // [W, H]
    h_out: DeviceBuffer,       // [W + 8, H] (extra rows ensure h_out[1..] has >= 8 readable rows)
    proj_h: DeviceBuffer,      // [W, selector_rank]
    dev_pos_ctx: DeviceBuffer, // [pos, ctx_len] u32 pair for CUDA Graph replay
    // RoPE cos/sin tables [rope_cap, head_dim / 2]
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    rope_cap: usize,
}

struct CandidateSelectorHost {
    predecessor_bf16: Vec<u16>, // [vocab_size, selector_rank]
    successor_bf16: Vec<u16>,   // [vocab_size, selector_rank]
    rank: usize,
    top_k: usize,
    vocab_size: usize,
}

impl CandidateSelectorHost {
    fn host_bytes(&self) -> usize {
        (self.predecessor_bf16.len() + self.successor_bf16.len()) * 2
    }
}

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// DFlash 2 block-diffusion draft model resident on SM70 V100.
pub struct DFlash2DraftModel {
    // Drop captured graph before device buffers and CUDA context.
    draft_graph: Option<(u64, usize, CudaGraphExec)>,
    ctx: CudaContext,
    config: DFlash2Config,
    fc: QpnMatrix,
    hidden_norm: DeviceBuffer,
    final_norm: DeviceBuffer,
    selector_hidden_proj: DeviceBuffer, // FP32 [selector_rank, H] on GPU
    layers: Vec<DFlash2LayerWeights>,
    kv_caches: Vec<DFlash2KvCache>,
    kv_stride: usize,
    ctx_len: usize,
    shifted: bool,
    ops: DFlash2Ops,
    scratch: DFlash2Scratch,
    selector: CandidateSelectorHost,
    resident_bytes: usize,
}

fn load_f32_tensor(st: &mut Safetensors, name: &str) -> Res<Vec<f32>> {
    let info = st.info(name)?.clone();
    let count: usize = info.shape.iter().product();
    Ok(st.read_range(name, 0, count)?)
}

fn load_bf16_host_u16(st: &mut Safetensors, name: &str) -> Res<Vec<u16>> {
    let info = st.info(name)?.clone();
    let count: usize = info.shape.iter().product();
    let mut raw = Vec::new();
    let dt = st.read_raw(name, 0, count, &mut raw)?;
    match dt {
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()),
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 16) as u16)
            .collect()),
        Dtype::F16 => {
            let mut decoded = vec![0.0f32; count];
            dt.decode_into(&raw, &mut decoded);
            Ok(decoded.iter().map(|&v| (v.to_bits() >> 16) as u16).collect())
        }
    }
}

fn build_rope_tables(
    ctx: &CudaContext,
    cap: usize,
    head_dim: usize,
    rope_theta: f64,
) -> R<(DeviceBuffer, DeviceBuffer)> {
    let half_d = head_dim / 2;
    let mut cos = vec![0.0f32; cap * half_d];
    let mut sin = vec![0.0f32; cap * half_d];
    let inv_freq: Vec<f64> = (0..half_d)
        .map(|j| rope_theta.powf(-2.0 * (j as f64) / (head_dim as f64)))
        .collect();
    for p in 0..cap {
        let base = p * half_d;
        for j in 0..half_d {
            let ang = (p as f64) * inv_freq[j];
            cos[base + j] = ang.cos() as f32;
            sin[base + j] = ang.sin() as f32;
        }
    }
    Ok((upload(ctx, &cos)?, upload(ctx, &sin)?))
}

impl DFlash2DraftModel {
    /// Load a `DFlash2DraftModel` directory (`config.json` + `model.safetensors`) onto V100.
    pub fn load(dir: &Path, ctx: CudaContext) -> Res<Self> {
        let before = ctx.memory_info()?.0;
        let config = DFlash2Config::from_dir(dir)?;
        let mut st = Safetensors::open(dir)?;

        let fc = QpnMatrix::load_single(&mut st, &ctx, "fc.weight")?;
        let hidden_norm = upload(&ctx, &load_f32_tensor(&mut st, "hidden_norm.weight")?)?;
        let final_norm = upload(&ctx, &load_f32_tensor(&mut st, "norm.weight")?)?;
        let selector_hidden_proj = upload(
            &ctx,
            &load_f32_tensor(&mut st, "candidate_selector.hidden_projection.weight")?,
        )?;

        let predecessor_bf16 =
            load_bf16_host_u16(&mut st, "candidate_selector.predecessor_codebook")?;
        let successor_bf16 =
            load_bf16_host_u16(&mut st, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let pfx = format!("layers.{l}");
            layers.push(DFlash2LayerWeights {
                input_ln: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.input_layernorm.weight"))?,
                )?,
                post_attn_ln: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.post_attention_layernorm.weight"))?,
                )?,
                attn_conv_proj: upload(
                    &ctx,
                    &load_f32_tensor(
                        &mut st,
                        &format!("{pfx}.attention_conv.kernel_projection.weight"),
                    )?,
                )?,
                attn_conv_base: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.attention_conv.base_kernel"))?,
                )?,
                mlp_conv_proj: upload(
                    &ctx,
                    &load_f32_tensor(
                        &mut st,
                        &format!("{pfx}.mlp_conv.kernel_projection.weight"),
                    )?,
                )?,
                mlp_conv_base: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.mlp_conv.base_kernel"))?,
                )?,
                q_proj: QpnMatrix::load_single(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.self_attn.q_proj.weight"),
                )?,
                k_proj: QpnMatrix::load_single(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.self_attn.k_proj.weight"),
                )?,
                v_proj: QpnMatrix::load_single(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.self_attn.v_proj.weight"),
                )?,
                o_proj: QpnMatrix::load_single(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.self_attn.o_proj.weight"),
                )?,
                q_norm: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.self_attn.q_norm.weight"))?,
                )?,
                k_norm: upload(
                    &ctx,
                    &load_f32_tensor(&mut st, &format!("{pfx}.self_attn.k_norm.weight"))?,
                )?,
                gate_up: QpnMatrix::load_paired(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.mlp.gate_proj.weight"),
                    &format!("{pfx}.mlp.up_proj.weight"),
                )?,
                down_proj: QpnMatrix::load_single(
                    &mut st,
                    &ctx,
                    &format!("{pfx}.mlp.down_proj.weight"),
                )?,
            });
        }

        let kv_stride = config.sliding_window + config.block_size;
        let kv_elems = config.num_key_value_heads * kv_stride * config.head_dim;
        let mut kv_caches = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            kv_caches.push(DFlash2KvCache {
                k: ctx.alloc(kv_elems * 4)?,
                v: ctx.alloc(kv_elems * 4)?,
            });
        }

        let load_fn = |(m, b): (KernelManifest, Vec<u8>)| -> R<CudaFunction> {
            ctx.load_cubin(&b)?.get_function(&m.name)
        };
        let ops = DFlash2Ops {
            hmma: load_fn(build_w4a16_qpn_k32_hmma_cubin())?,
            norm: load_fn(build_rmsnorm_f32_cubin())?,
            copy: load_fn(image(Op::Copy))?,
            half: load_fn(image(Op::Half))?,
            rope: load_fn(image(Op::Rope))?,
            silu: load_fn(image(Op::Silu))?,
            attn_devpos: load_fn(build_gqa_verify_attn_f32_devpos_cubin())?,
            set_pos_ctx: load_fn(build_dflash2_set_pos_ctx_cubin())?,
            rope_devpos: load_fn(build_dflash2_rope_devpos_cubin())?,
            kv_append_devpos: load_fn(build_dflash2_kv_append_devpos_cubin())?,
            gemm_f32: load_fn(build_dflash2_gemm_f32_cubin())?,
            conv_apply: load_fn(build_dflash2_conv_apply_cubin())?,
        };

        let max_ctx_chunk = 128usize;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let q_w = config.q_width();
        let kv_w = config.kv_width();
        let w = config.block_size;
        let fc_k = config.target_layer_ids.len() * h;
        let delta_w = 2 * config.conv_kernel_size * config.conv_groups();
        let rope_cap = 16384usize;
        let (cos, sin) = build_rope_tables(&ctx, rope_cap, config.head_dim, config.rope_theta)?;

        let scratch = DFlash2Scratch {
            max_ctx_chunk,
            ctx_half: ctx.alloc(max_ctx_chunk * fc_k.next_multiple_of(128) * 2)?,
            ctx_proj: ctx.alloc(max_ctx_chunk * h * 4)?,
            ctx_norm: ctx.alloc(max_ctx_chunk * h * 4)?,
            ctx_k: ctx.alloc(max_ctx_chunk * kv_w * 4)?,
            ctx_v: ctx.alloc(max_ctx_chunk * kv_w * 4)?,
            kv_shift_tmp: ctx.alloc(
                config.num_key_value_heads * config.sliding_window * config.head_dim * 4,
            )?,
            x: ctx.alloc(w * h * 4)?,
            y: ctx.alloc(w * h * 4)?,
            n: ctx.alloc(w.max(8) * h * 4)?,
            delta: ctx.alloc(w * delta_w * 4)?,
            prepared: ctx.alloc(w * h * 4)?,
            half: ctx.alloc(w * h.max(inter).max(q_w).next_multiple_of(128) * 2)?,
            q: ctx.alloc(w * q_w * 4)?,
            k: ctx.alloc(w * kv_w * 4)?,
            v: ctx.alloc(w * kv_w * 4)?,
            attn_out: ctx.alloc(w * q_w * 4)?,
            lse: ctx.alloc(config.num_attention_heads * 4)?,
            o: ctx.alloc(w * h * 4)?,
            gu_out: ctx.alloc(w * 2 * inter * 4)?,
            mid: ctx.alloc(w * inter * 4)?,
            z: ctx.alloc(w * h * 4)?,
            h_out: ctx.alloc((w + 8) * h * 4)?,
            proj_h: ctx.alloc(w * config.selector_rank * 4)?,
            dev_pos_ctx: ctx.alloc(8)?,
            cos,
            sin,
            rope_cap,
        };

        ctx.synchronize()?;
        let resident_bytes = before.saturating_sub(ctx.memory_info()?.0);

        let selector = CandidateSelectorHost {
            predecessor_bf16,
            successor_bf16,
            rank: config.selector_rank,
            top_k: config.selector_top_k,
            vocab_size: config.vocab_size,
        };
        Ok(Self {
            draft_graph: None,
            ctx,
            config,
            fc,
            hidden_norm,
            final_norm,
            selector_hidden_proj,
            layers,
            kv_caches,
            kv_stride,
            ctx_len: 0,
            shifted: false,
            ops,
            scratch,
            selector,
            resident_bytes,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn host_bytes(&self) -> usize {
        self.selector.host_bytes()
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn shifted(&self) -> bool {
        self.shifted
    }

    pub fn can_truncate_context(&self, len: usize) -> bool {
        !self.shifted && len <= self.ctx_len
    }

    pub fn truncate_context(&mut self, len: usize) -> bool {
        if self.can_truncate_context(len) {
            self.ctx_len = len;
            true
        } else {
            false
        }
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.shifted = false;
    }

    fn ensure_rope_capacity(&mut self, needed_pos: usize) -> R<()> {
        if needed_pos <= self.scratch.rope_cap {
            return Ok(());
        }
        let new_cap = needed_pos.next_power_of_two();
        let (cos, sin) = build_rope_tables(
            &self.ctx,
            new_cap,
            self.config.head_dim,
            self.config.rope_theta,
        )?;
        self.draft_graph = None;
        self.scratch.cos = cos;
        self.scratch.sin = sin;
        self.scratch.rope_cap = new_cap;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_on(
        stream: &CudaStream,
        f: &CudaFunction,
        src: u64,
        dst: u64,
        aux: [u64; 2],
        shape: [u32; 3],
        from: [u32; 2],
        to: [u32; 2],
    ) -> R<()> {
        let [width, m, h] = shape;
        launch_grid_on!(
            stream,
            f,
            [width.div_ceil(128), m, h],
            128;
            src,
            dst,
            aux[0],
            aux[1],
            width,
            from[0],
            from[1],
            to[0],
            to[1]
        )
    }

    fn qpn_project(
        &self,
        stream: &CudaStream,
        w: &QpnMatrix,
        src: u64,
        half_buf: u64,
        dst: u64,
        m: u32,
    ) -> R<()> {
        Self::layout_on(
            stream,
            &self.ops.half,
            src,
            half_buf,
            [0; 2],
            [w.k, m, 1],
            [w.k, 0],
            [w.pk, 0],
        )?;
        launch_grid_on!(
            stream,
            &self.ops.hmma,
            [w.n.div_ceil(32), m.div_ceil(8), 1],
            256;
            half_buf,
            w.data.device_ptr(),
            dst,
            m,
            w.n,
            w.pk,
            w.code_bytes
        )
    }

    fn gemm_f32_on(
        &self,
        stream: &CudaStream,
        x: u64,
        w: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> R<()> {
        let mut done = 0usize;
        while done < m {
            let chunk = (m - done).min(8);
            let x_ptr = x + (done * k * 4) as u64;
            let y_ptr = y + (done * n * 4) as u64;
            launch_grid_on!(
                stream,
                &self.ops.gemm_f32,
                [(n as u32).div_ceil(4), 1, 1],
                128;
                x_ptr,
                w,
                y_ptr,
                chunk as u32,
                n as u32,
                k as u32
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Incrementally project `m` newly committed target hidden states `[m, 5*H]`
    /// and append their K/V projections to all draft layers' KV caches.
    pub fn update_context(
        &mut self,
        stream: &CudaStream,
        target_hidden_ptr: u64,
        m: usize,
        start_pos: usize,
    ) -> R<()> {
        if m == 0 {
            return Ok(());
        }
        self.ensure_rope_capacity(start_pos + m)?;
        let h = self.config.hidden_size;
        let fc_k = self.config.target_layer_ids.len() * h;
        let hkv = self.config.num_key_value_heads as u32;
        let d = self.config.head_dim as u32;
        let half_d = d / 2;
        let kv_w = self.config.kv_width() as u32;
        let eps = self.config.rms_norm_eps;
        let win = self.config.sliding_window;
        let kv_stride = self.kv_stride as u32;
        let p = DeviceBuffer::device_ptr;

        let mut offset = 0usize;
        while offset < m {
            let chunk = (m - offset).min(self.scratch.max_ctx_chunk);
            let chunk32 = chunk as u32;
            let pos = start_pos + offset;
            let src_ptr = target_hidden_ptr + (offset * fc_k * 4) as u64;

            // 1. ctx_proj = rmsnorm(fc(target_hidden), hidden_norm)
            self.qpn_project(
                stream,
                &self.fc,
                src_ptr,
                p(&self.scratch.ctx_half),
                p(&self.scratch.ctx_proj),
                chunk32,
            )?;
            launch_grid_on!(
                stream,
                &self.ops.norm,
                [chunk32, 1, 1],
                NORM_THREADS;
                p(&self.scratch.ctx_proj),
                p(&self.hidden_norm),
                p(&self.scratch.ctx_norm),
                chunk32,
                h as u32,
                eps
            )?;

            // Handle sliding window shift if needed.
            let write_slot = if self.ctx_len + chunk <= win {
                self.ctx_len
            } else {
                self.shifted = true;
                let keep = win.saturating_sub(chunk);
                let shift_from = self.ctx_len.saturating_sub(keep);
                if keep > 0 && shift_from > 0 {
                    let tmp_ptr = p(&self.scratch.kv_shift_tmp);
                    let win_u32 = win as u32;
                    for kv in &self.kv_caches {
                        for buf in [&kv.k, &kv.v] {
                            // Two-stage shift via disjoint staging buffer to avoid CUDA block-order
                            // data races when [shift_from..shift_from+keep] overlaps [0..keep].
                            Self::layout_on(
                                stream,
                                &self.ops.copy,
                                p(buf) + (shift_from * d as usize * 4) as u64,
                                tmp_ptr,
                                [0; 2],
                                [d, keep as u32, hkv],
                                [d, kv_stride * d],
                                [d, win_u32 * d],
                            )?;
                            Self::layout_on(
                                stream,
                                &self.ops.copy,
                                tmp_ptr,
                                p(buf),
                                [0; 2],
                                [d, keep as u32, hkv],
                                [d, win_u32 * d],
                                [d, kv_stride * d],
                            )?;
                        }
                    }
                }
                keep
            };

            let cos_ptr = p(&self.scratch.cos) + (pos * half_d as usize * 4) as u64;
            let sin_ptr = p(&self.scratch.sin) + (pos * half_d as usize * 4) as u64;

            // 2. For each draft layer, project K/V, apply k_norm + RoPE, and append to KV cache.
            for (layer, kv) in self.layers.iter().zip(&self.kv_caches) {
                self.qpn_project(
                    stream,
                    &layer.k_proj,
                    p(&self.scratch.ctx_norm),
                    p(&self.scratch.ctx_half),
                    p(&self.scratch.ctx_k),
                    chunk32,
                )?;
                self.qpn_project(
                    stream,
                    &layer.v_proj,
                    p(&self.scratch.ctx_norm),
                    p(&self.scratch.ctx_half),
                    p(&self.scratch.ctx_v),
                    chunk32,
                )?;
                launch_grid_on!(
                    stream,
                    &self.ops.norm,
                    [chunk32 * hkv, 1, 1],
                    NORM_THREADS;
                    p(&self.scratch.ctx_k),
                    p(&layer.k_norm),
                    p(&self.scratch.ctx_k),
                    chunk32 * hkv,
                    d,
                    eps
                )?;
                Self::layout_on(
                    stream,
                    &self.ops.rope,
                    p(&self.scratch.ctx_k),
                    p(&self.scratch.ctx_k),
                    [cos_ptr, sin_ptr],
                    [half_d, chunk32, hkv],
                    [kv_w, d],
                    [kv_w, d],
                )?;
                let dst_off = (write_slot * d as usize * 4) as u64;
                Self::layout_on(
                    stream,
                    &self.ops.copy,
                    p(&self.scratch.ctx_k),
                    p(&kv.k) + dst_off,
                    [0; 2],
                    [d, chunk32, hkv],
                    [kv_w, d],
                    [d, kv_stride * d],
                )?;
                Self::layout_on(
                    stream,
                    &self.ops.copy,
                    p(&self.scratch.ctx_v),
                    p(&kv.v) + dst_off,
                    [0; 2],
                    [d, chunk32, hkv],
                    [kv_w, d],
                    [d, kv_stride * d],
                )?;
            }

            self.ctx_len = (write_slot + chunk).min(win);
            offset += chunk;
        }
        Ok(())
    }

    /// Run parallel block forward for `W = block_size` tokens `[anchor, mask_id, ...]`.
    /// Returns `(draft_hidden_ptr, proj_h_ptr)`:
    /// - `draft_hidden_ptr`: device pointer to `h_out[1..W]` (`[W-1, H]` FP32)
    /// - `proj_h_ptr`: device pointer to `hidden_projection @ draft_hidden` (`[W-1, rank]` FP32)
    pub fn draft_block_hidden(
        &mut self,
        stream: &CudaStream,
        embed_ptr: u64,
        pos: usize,
    ) -> R<(u64, u64)> {
        let w = self.config.block_size;
        self.ensure_rope_capacity(pos + w)?;
        let h = self.config.hidden_size;
        let p = DeviceBuffer::device_ptr;
        let draft_hidden_ptr = p(&self.scratch.h_out) + (h * 4) as u64;

        launch_grid_on!(
            stream,
            &self.ops.set_pos_ctx,
            [1, 1, 1],
            1;
            p(&self.scratch.dev_pos_ctx),
            pos as u32,
            self.ctx_len as u32
        )?;

        if let Some((cached_embed, cached_cap, ref graph)) = self.draft_graph {
            if cached_embed == embed_ptr && cached_cap == self.scratch.rope_cap {
                graph.launch(stream)?;
                return Ok((draft_hidden_ptr, p(&self.scratch.proj_h)));
            }
        }

        self.draft_graph = None;
        stream.begin_capture()?;
        let res = self.record_draft_block_hidden(stream, embed_ptr);
        let graph = match res {
            Ok(()) => stream.end_capture()?.instantiate()?,
            Err(e) => {
                let _ = stream.end_capture();
                return Err(e);
            }
        };
        graph.launch(stream)?;
        self.draft_graph = Some((embed_ptr, self.scratch.rope_cap, graph));
        Ok((draft_hidden_ptr, p(&self.scratch.proj_h)))
    }

    fn record_draft_block_hidden(&self, stream: &CudaStream, embed_ptr: u64) -> R<()> {
        let w = self.config.block_size;
        let w32 = w as u32;
        let h = self.config.hidden_size;
        let h32 = h as u32;
        let inter = self.config.intermediate_size as u32;
        let hq = self.config.num_attention_heads as u32;
        let hkv = self.config.num_key_value_heads as u32;
        let d = self.config.head_dim as u32;
        let half_d = d / 2;
        let q_w = self.config.q_width() as u32;
        let kv_w = self.config.kv_width() as u32;
        let eps = self.config.rms_norm_eps;
        let k_conv = self.config.conv_kernel_size as u32;
        let groups = self.config.conv_groups() as u32;
        let group_shift = self.config.conv_group_size.trailing_zeros();
        let delta_n = 2 * self.config.conv_kernel_size * self.config.conv_groups();
        let kv_stride = self.kv_stride as u32;
        let scale = 1.0f32 / (d as f32).sqrt();
        let p = DeviceBuffer::device_ptr;

        // Copy input embeddings [W, H] into scratch.x
        Self::layout_on(
            stream,
            &self.ops.copy,
            embed_ptr,
            p(&self.scratch.x),
            [0; 2],
            [h32, w32, 1],
            [h32, 0],
            [h32, 0],
        )?;

        let dev_pos_ptr = p(&self.scratch.dev_pos_ctx);
        let dev_ctx_len_ptr = dev_pos_ptr + 4;
        let cos_base = p(&self.scratch.cos);
        let sin_base = p(&self.scratch.sin);

        for (layer, kv) in self.layers.iter().zip(&self.kv_caches) {
            // 1. n = rmsnorm(x, input_layernorm)
            launch_grid_on!(
                stream,
                &self.ops.norm,
                [w32, 1, 1],
                NORM_THREADS;
                p(&self.scratch.x),
                p(&layer.input_ln),
                p(&self.scratch.n),
                w32,
                h32,
                eps
            )?;

            // 2. delta_a = kernel_projection_a(n), prepared_a = conv_prepare(n, delta_a, base_a)
            self.gemm_f32_on(
                stream,
                p(&self.scratch.n),
                p(&layer.attn_conv_proj),
                p(&self.scratch.delta),
                w,
                delta_n,
                h,
            )?;
            launch_grid_on!(
                stream,
                &self.ops.conv_apply,
                [h32.div_ceil(128), w32, 1],
                128;
                p(&self.scratch.n),
                p(&self.scratch.delta),
                p(&layer.attn_conv_base),
                0u64,
                p(&self.scratch.prepared),
                h32,
                k_conv,
                groups,
                group_shift,
                0u32,
                0u32
            )?;

            // 3. Q, K, V projections + Q/K RMSNorm + RoPE
            self.qpn_project(
                stream,
                &layer.q_proj,
                p(&self.scratch.prepared),
                p(&self.scratch.half),
                p(&self.scratch.q),
                w32,
            )?;
            self.qpn_project(
                stream,
                &layer.k_proj,
                p(&self.scratch.prepared),
                p(&self.scratch.half),
                p(&self.scratch.k),
                w32,
            )?;
            self.qpn_project(
                stream,
                &layer.v_proj,
                p(&self.scratch.prepared),
                p(&self.scratch.half),
                p(&self.scratch.v),
                w32,
            )?;

            launch_grid_on!(
                stream,
                &self.ops.norm,
                [w32 * hq, 1, 1],
                NORM_THREADS;
                p(&self.scratch.q),
                p(&layer.q_norm),
                p(&self.scratch.q),
                w32 * hq,
                d,
                eps
            )?;
            launch_grid_on!(
                stream,
                &self.ops.norm,
                [w32 * hkv, 1, 1],
                NORM_THREADS;
                p(&self.scratch.k),
                p(&layer.k_norm),
                p(&self.scratch.k),
                w32 * hkv,
                d,
                eps
            )?;
            launch_grid_on!(
                stream,
                &self.ops.rope_devpos,
                [half_d.div_ceil(128), w32, hq],
                128;
                p(&self.scratch.q),
                cos_base,
                sin_base,
                dev_pos_ptr,
                half_d,
                q_w,
                d
            )?;
            launch_grid_on!(
                stream,
                &self.ops.rope_devpos,
                [half_d.div_ceil(128), w32, hkv],
                128;
                p(&self.scratch.k),
                cos_base,
                sin_base,
                dev_pos_ptr,
                half_d,
                kv_w,
                d
            )?;

            // 4. Temporarily place draft K/V right after ctx_len (ctx_len is NOT incremented).
            launch_grid_on!(
                stream,
                &self.ops.kv_append_devpos,
                [d.div_ceil(128), w32, hkv],
                128;
                p(&self.scratch.k),
                p(&self.scratch.v),
                p(&kv.k),
                p(&kv.v),
                dev_ctx_len_ptr,
                d,
                kv_w,
                kv_stride
            )?;

            // 5. GQA Attention:
            //    - is_causal = false (27B): every token i in 0..W attends to 0..(ctx_len + W)
            //    - is_causal = true  (35B): token i in 0..W attends to 0..(ctx_len + i + 1)
            for i in 0..w {
                let q_row = p(&self.scratch.q) + (i * q_w as usize * 4) as u64;
                let out_row = p(&self.scratch.attn_out) + (i * q_w as usize * 4) as u64;
                let pos_offset_arg = if self.config.is_causal {
                    i as u32
                } else {
                    (w - 1) as u32
                };
                launch_grid_on!(
                    stream,
                    &self.ops.attn_devpos,
                    [hq, 1, 1],
                    32;
                    q_row,
                    p(&kv.k),
                    p(&kv.v),
                    out_row,
                    p(&self.scratch.lse),
                    hq,
                    hkv,
                    1u32,
                    pos_offset_arg,
                    kv_stride,
                    d,
                    scale,
                    dev_ctx_len_ptr
                )?;
            }

            // 6. o = o_proj(a), y = x + conv_finish(o, delta_a, base_a)
            self.qpn_project(
                stream,
                &layer.o_proj,
                p(&self.scratch.attn_out),
                p(&self.scratch.half),
                p(&self.scratch.o),
                w32,
            )?;
            launch_grid_on!(
                stream,
                &self.ops.conv_apply,
                [h32.div_ceil(128), w32, 1],
                128;
                p(&self.scratch.o),
                p(&self.scratch.delta),
                p(&layer.attn_conv_base),
                p(&self.scratch.x),
                p(&self.scratch.y),
                h32,
                k_conv,
                groups,
                group_shift,
                1u32,
                1u32
            )?;

            // 7. m = rmsnorm(y, post_attention_layernorm)
            launch_grid_on!(
                stream,
                &self.ops.norm,
                [w32, 1, 1],
                NORM_THREADS;
                p(&self.scratch.y),
                p(&layer.post_attn_ln),
                p(&self.scratch.n),
                w32,
                h32,
                eps
            )?;

            // 8. delta_m = kernel_projection_m(m), prepared_m = conv_prepare(m, delta_m, base_m)
            self.gemm_f32_on(
                stream,
                p(&self.scratch.n),
                p(&layer.mlp_conv_proj),
                p(&self.scratch.delta),
                w,
                delta_n,
                h,
            )?;
            launch_grid_on!(
                stream,
                &self.ops.conv_apply,
                [h32.div_ceil(128), w32, 1],
                128;
                p(&self.scratch.n),
                p(&self.scratch.delta),
                p(&layer.mlp_conv_base),
                0u64,
                p(&self.scratch.prepared),
                h32,
                k_conv,
                groups,
                group_shift,
                0u32,
                0u32
            )?;

            // 9. z = down_proj(silu(gate_proj(prepared_m)) * up_proj(prepared_m))
            self.qpn_project(
                stream,
                &layer.gate_up,
                p(&self.scratch.prepared),
                p(&self.scratch.half),
                p(&self.scratch.gu_out),
                w32,
            )?;
            Self::layout_on(
                stream,
                &self.ops.silu,
                p(&self.scratch.gu_out),
                p(&self.scratch.mid),
                [0; 2],
                [inter, w32, 1],
                [inter, 0],
                [inter, 0],
            )?;
            self.qpn_project(
                stream,
                &layer.down_proj,
                p(&self.scratch.mid),
                p(&self.scratch.half),
                p(&self.scratch.z),
                w32,
            )?;

            // 10. x = y + conv_finish(z, delta_m, base_m)
            launch_grid_on!(
                stream,
                &self.ops.conv_apply,
                [h32.div_ceil(128), w32, 1],
                128;
                p(&self.scratch.z),
                p(&self.scratch.delta),
                p(&layer.mlp_conv_base),
                p(&self.scratch.y),
                p(&self.scratch.x),
                h32,
                k_conv,
                groups,
                group_shift,
                1u32,
                1u32
            )?;
        }

        // Final norm: h_out = rmsnorm(x, norm)
        launch_grid_on!(
            stream,
            &self.ops.norm,
            [w32, 1, 1],
            NORM_THREADS;
            p(&self.scratch.x),
            p(&self.final_norm),
            p(&self.scratch.h_out),
            w32,
            h32,
            eps
        )?;

        let draft_hidden_ptr = p(&self.scratch.h_out) + (h * 4) as u64;
        // Precompute proj_h = hidden_projection @ draft_hidden [W-1, selector_rank] on GPU.
        self.gemm_f32_on(
            stream,
            draft_hidden_ptr,
            p(&self.selector_hidden_proj),
            p(&self.scratch.proj_h),
            w - 1,
            self.config.selector_rank,
            h,
        )?;

        Ok(())
    }

    /// Copy the computed `proj_h [block_size - 1, selector_rank]` tensor to host memory.
    pub fn copy_proj_h_to(&self, dst: &mut [f32]) -> R<()> {
        self.scratch.proj_h.copy_to(dst)
    }

    /// Borrow the device buffer holding `proj_h [block_size - 1, selector_rank]`
    /// for stream-ordered pinned D2H downloads.
    pub fn proj_h_buffer(&self) -> &DeviceBuffer {
        &self.scratch.proj_h
    }

    /// Run Candidate Selector Greedy Walk over pre-extracted per-step top-K candidates
    /// `all_cands[t]` (sorted descending by unary logit) and `proj_h_host [>= steps, selector_rank]`.
    pub fn select_candidates_from_topk(
        &self,
        anchor: usize,
        all_cands: &[Vec<(usize, f32)>],
        proj_h_host: &[f32],
    ) -> Vec<usize> {
        let steps = all_cands.len();
        let rank = self.selector.rank;
        let mut draft_tokens = Vec::with_capacity(steps);
        let mut ctx_vec = vec![0.0f32; rank];
        let mut pred = anchor;
        for t in 0..steps {
            let cands = &all_cands[t];
            let pred_row = &self.selector.predecessor_bf16[pred * rank..(pred + 1) * rank];
            let ph_row = &proj_h_host[t * rank..(t + 1) * rank];
            for r in 0..rank {
                ctx_vec[r] = bf16_to_f32(pred_row[r]) * ph_row[r];
            }
            let mut best_id = cands[0].0;
            let mut best_score = f32::NEG_INFINITY;
            for &(cand_id, unary) in cands {
                let succ_row =
                    &self.selector.successor_bf16[cand_id * rank..(cand_id + 1) * rank];
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += ctx_vec[r] * bf16_to_f32(succ_row[r]);
                }
                let score = unary + dot;
                if score > best_score {
                    best_score = score;
                    best_id = cand_id;
                }
            }
            pred = best_id;
            draft_tokens.push(pred);
        }
        draft_tokens
    }

    /// Run Candidate Selector Greedy Walk (or plain argmax when `use_selector == false`)
    /// over `draft_logits_host [steps, vocab]` (`1 <= steps <= W-1`) and `proj_h_host [>= steps, selector_rank]`.
    pub fn select_candidates(
        &self,
        anchor: usize,
        draft_logits_host: &[f32],
        proj_h_host: &[f32],
        use_selector: bool,
    ) -> Vec<usize> {
        let vocab = self.selector.vocab_size;
        let steps = draft_logits_host.len() / vocab;
        let top_k = self.selector.top_k.min(vocab);
        debug_assert!(steps >= 1 && steps <= self.config.block_size - 1);
        debug_assert_eq!(draft_logits_host.len(), steps * vocab);

        // Extract top-K candidates in parallel across the `steps` rows.
        let mut all_cands: Vec<Vec<(usize, f32)>> = vec![Vec::new(); steps];
        thread::scope(|scope| {
            for (row_logits, dst) in draft_logits_host
                .chunks_exact(vocab)
                .zip(all_cands.iter_mut())
            {
                scope.spawn(move || {
                    if !use_selector {
                        let mut best_id = 0usize;
                        let mut best_val = f32::NEG_INFINITY;
                        for (id, &v) in row_logits.iter().enumerate() {
                            if v > best_val {
                                best_val = v;
                                best_id = id;
                            }
                        }
                        dst.push((best_id, best_val));
                    } else {
                        *dst = top_k_candidates(row_logits, top_k);
                    }
                });
            }
        });

        if !use_selector {
            return all_cands.into_iter().map(|v| v[0].0).collect();
        }
        self.select_candidates_from_topk(anchor, &all_cands, proj_h_host)
    }
}

/// Fast descending top-K extraction for a single logit row.
fn top_k_candidates(row: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (id, &val) in row.iter().enumerate().take(k) {
        top.push((id, val));
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let mut min_val = top.last().map_or(f32::NEG_INFINITY, |x| x.1);
    for (id, &val) in row.iter().enumerate().skip(k) {
        if val > min_val {
            // Insert in sorted descending order.
            let mut pos = k - 1;
            while pos > 0 && val > top[pos - 1].1 {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (id, val);
            min_val = top[k - 1].1;
        }
    }
    top
}

/// Merge GPU `dflash2_topk_tiles` output (`[steps, TOPK_TILES, k, 2]` u32 words of
/// `(id, val_bits)`) into exact descending `top_k` `(id, val)` lists per step,
/// breaking ties by smaller token ID to match `top_k_candidates` exactly.
pub(crate) fn merge_topk_tiles(tile_u32: &[u32], steps: usize, k: usize) -> Vec<Vec<(usize, f32)>> {
    let per_step_pairs = crate::hybrid::ops::TOPK_TILES as usize * k;
    let mut out = Vec::with_capacity(steps);
    for s in 0..steps {
        let slice = &tile_u32[s * per_step_pairs * 2..(s + 1) * per_step_pairs * 2];
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
        let mut min_val = f32::NEG_INFINITY;
        let mut min_id = usize::MAX;
        for pair in slice.chunks_exact(2) {
            let id_u32 = pair[0];
            if id_u32 == u32::MAX {
                continue;
            }
            let id = id_u32 as usize;
            let val = f32::from_bits(pair[1]);
            if top.len() < k {
                top.push((id, val));
                if top.len() == k {
                    top.sort_unstable_by(|a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    let last = top[k - 1];
                    min_id = last.0;
                    min_val = last.1;
                }
            } else if val > min_val || (val == min_val && id < min_id) {
                let mut pos = k - 1;
                while pos > 0 {
                    let prev = top[pos - 1];
                    if val > prev.1 || (val == prev.1 && id < prev.0) {
                        top[pos] = prev;
                        pos -= 1;
                    } else {
                        break;
                    }
                }
                top[pos] = (id, val);
                let last = top[k - 1];
                min_id = last.0;
                min_val = last.1;
            }
        }
        if top.len() < k {
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        out.push(top);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_runtime::CudaDriver;

    #[test]
    fn sm70_dflash2_gemm_and_conv_kernels_match_cpu() {
        let driver = CudaDriver::load().unwrap();
        let dev = driver.find_sm70_device().unwrap();
        let ctx = driver.retain_primary(dev.ordinal).unwrap();
        let stream = ctx.create_stream().unwrap();

        // 1. Test dflash2_gemm_f32 (M=7, N=64, K=256)
        let (m, n, k) = (7usize, 64usize, 256usize);
        let x_host: Vec<f32> = (0..8 * k)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let w_host: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let d_x = upload(&ctx, &x_host).unwrap();
        let d_w = upload(&ctx, &w_host).unwrap();
        let d_y = ctx.alloc(m * n * 4).unwrap();
        let (km, cubin) = build_dflash2_gemm_f32_cubin();
        let func = ctx.load_cubin(&cubin).unwrap().get_function(&km.name).unwrap();
        ctx.synchronize().unwrap();
        launch_grid_on!(
            &stream,
            &func,
            [(n as u32).div_ceil(4), 1, 1],
            128;
            d_x.device_ptr(),
            d_w.device_ptr(),
            d_y.device_ptr(),
            m as u32,
            n as u32,
            k as u32
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut y_gpu = vec![0.0f32; m * n];
        d_y.copy_to(&mut y_gpu).unwrap();
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc += f64::from(x_host[mi * k + ki]) * f64::from(w_host[ni * k + ki]);
                }
                let err = (y_gpu[mi * n + ni] as f64 - acc).abs();
                assert!(err < 1e-3, "gemm mismatch at ({mi},{ni}): err={err}");
            }
        }

        // 2. Test dflash2_conv_apply (W=8, H=256, K_conv=2, group_size=16)
        let (w_blk, h, k_conv, g_sz) = (8usize, 256usize, 2usize, 16usize);
        let groups = h / g_sz;
        let x_c: Vec<f32> = (0..w_blk * h)
            .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.03)
            .collect();
        let res_c: Vec<f32> = (0..w_blk * h)
            .map(|i| (((i * 7 + 11) % 53) as f32 - 26.0) * 0.05)
            .collect();
        let delta_c: Vec<f32> = (0..w_blk * 2 * k_conv * groups)
            .map(|i| (((i * 19 + 1) % 61) as f32 - 30.0) * 0.02)
            .collect();
        let base_c: Vec<f32> = (0..2 * k_conv * h)
            .map(|i| (((i * 23 + 9) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let d_xc = upload(&ctx, &x_c).unwrap();
        let d_res = upload(&ctx, &res_c).unwrap();
        let d_delta = upload(&ctx, &delta_c).unwrap();
        let d_base = upload(&ctx, &base_c).unwrap();
        let d_out = ctx.alloc(w_blk * h * 4).unwrap();
        let (cm, ccubin) = build_dflash2_conv_apply_cubin();
        let cfunc = ctx.load_cubin(&ccubin).unwrap().get_function(&cm.name).unwrap();
        ctx.synchronize().unwrap();
        for (side, add_res) in [(0u32, 0u32), (1u32, 1u32)] {
            launch_grid_on!(
                &stream,
                &cfunc,
                [(h as u32).div_ceil(128), w_blk as u32, 1],
                128;
                d_xc.device_ptr(),
                d_delta.device_ptr(),
                d_base.device_ptr(),
                d_res.device_ptr(),
                d_out.device_ptr(),
                h as u32,
                k_conv as u32,
                groups as u32,
                g_sz.trailing_zeros(),
                side,
                add_res
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut out_gpu = vec![0.0f32; w_blk * h];
            d_out.copy_to(&mut out_gpu).unwrap();
            for i in 0..w_blk {
                for ch in 0..h {
                    let g = ch / g_sz;
                    let mut acc = 0.0f64;
                    for tap in 0..k_conv.min(i + 1) {
                        let b = base_c[(side as usize * k_conv + tap) * h + ch];
                        let dl = delta_c[((i * 2 + side as usize) * k_conv + tap) * groups + g];
                        let xv = x_c[(i - tap) * h + ch];
                        acc += f64::from(b + dl) * f64::from(xv);
                    }
                    if add_res != 0 {
                        acc += f64::from(res_c[i * h + ch]);
                    }
                    let err = (out_gpu[i * h + ch] as f64 - acc).abs();
                    assert!(
                        err < 1e-4,
                        "conv mismatch side={side} ({i},{ch}): gpu={} ref={acc}",
                        out_gpu[i * h + ch]
                    );
                }
            }
        }
    }
}
