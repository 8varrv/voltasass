//! Device-resident prompt pipeline. Scratch is shared across layers and
//! released before decode. No intermediate activations cross PCIe.
use super::*;
use crate::batch_ops::{image, Op};
use voltasass_kernels_attn::{build_flash_attn_prefill_f32_cubin, PREFILL_BR};
use voltasass_kernels_attn::{
    build_flash_attn_prefill_hmma_cubin, HMMA_PREFILL_BR, HMMA_PREFILL_THREADS,
};
use voltasass_kernels_gemm::{
    build_w4a16_qpn_hmma_gemm_cubin, build_w4a16_qpn_hmma_small_m_cubin,
    build_w4a16_qpn_k32_hmma_cubin, build_w4a16_qpn_k32_hmma_small_m_cubin,
};

pub(super) struct Kernels {
    pub(super) copy: CudaFunction,
    pub(super) half: CudaFunction,
    pub(super) rope: CudaFunction,
    pub(super) gather: CudaFunction,
    pub(super) silu: CudaFunction,
    pub(super) silu_half: CudaFunction,
    gem: CudaFunction,
    gem_k32: CudaFunction,
    gem_small_m_w4: CudaFunction,
    gem_small_m_w8: CudaFunction,
    gem_small_m_k32_w4: CudaFunction,
    gem_small_m_k32_w8: CudaFunction,
    pub(super) flash: CudaFunction,
    pub(crate) flash_hmma: Option<CudaFunction>,
    pub(super) refine: [CudaFunction; 2],
    pub(super) cast: CudaFunction,
    pub(super) bias: CudaFunction,
    pub(super) hi: CudaFunction,
    pub(super) lo: CudaFunction,
    pub(super) tail: CudaFunction,
    pub(super) append16: CudaFunction,
    pub(super) append8: CudaFunction,
}

#[test]
fn prefill_writes_two_pages_and_matching_flash_operands() -> R<()> {
    use voltasass_pack::fp16::{f16_to_f32, f32_to_f16};
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let e = DecodeEngine::new(ctx.clone())?;
    let (m, hk) = (131u32, 2u32);
    let n = (m * hk * 128) as usize;
    let keys = crate::fixture::signal(n, 81);
    let values = crate::fixture::signal(n, 29);
    let k = upload(&ctx, &keys)?;
    let v = upload(&ctx, &values)?;
    let p = DeviceBuffer::device_ptr;
    for int8 in [false, true] {
        let rows = 2 * hk as usize * 128;
        let ck = ctx.alloc(rows * 128 * if int8 { 1 } else { 2 })?;
        let cv = ctx.alloc(ck.size_bytes())?;
        let sk = ctx.alloc(rows * 4)?;
        let sv = ctx.alloc(rows * 4)?;
        let ak = ctx.alloc(n * 4)?;
        let av = ctx.alloc(n * 4)?;
        ctx.synchronize()?;
        if int8 {
            launch_grid!(&e,e.batch.append8,[hk,m,1],32;p(&k),p(&v),p(&ck),p(&cv),p(&sk),p(&sv),p(&ak),p(&av),m,hk)?;
        } else {
            launch_grid!(&e,e.batch.append16,[hk,m,1],32;p(&k),p(&v),p(&ck),p(&cv),p(&ak),p(&av),m,hk)?;
        }
        e.stream.synchronize()?;
        for (source, cache, scales, flash) in [(&keys, ck, sk, ak), (&values, cv, sv, av)] {
            let mut b = vec![0u8; cache.size_bytes()];
            cache.copy_to(&mut b)?;
            let mut s = vec![0u16; rows * 2];
            if int8 {
                scales.copy_to(&mut s)?;
            }
            let mut f = vec![0f32; n];
            flash.copy_to(&mut f)?;
            for pos in 0..m as usize {
                for head in 0..hk as usize {
                    let row = (pos / 128 * hk as usize + head) * 128 + pos % 128;
                    for d in 0..128 {
                        let idx = row * 128 + d;
                        let src = source[(pos * hk as usize + head) * 128 + d];
                        let stored = if int8 {
                            let scale = f16_to_f32(s[row * 2 + d / 64]);
                            let val = (b[idx] as i8) as f32 * scale;
                            assert!((val - src).abs() <= 0.57 * scale + 1e-6);
                            val
                        } else {
                            let half = u16::from_le_bytes([b[idx * 2], b[idx * 2 + 1]]);
                            assert_eq!(half, f32_to_f16(src));
                            f16_to_f32(half)
                        };
                        assert_eq!(
                            stored.to_bits(),
                            f[(head * m as usize + pos) * 128 + d].to_bits()
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
impl Kernels {
    pub(super) fn gem_for(&self, matrix: &Matrix) -> &CudaFunction {
        if matrix.decode.is_some() {
            &self.gem_k32
        } else {
            &self.gem
        }
    }

    /// Select the optimized small-M (`M <= 16`, `N % 32 == 0`, G128 QPN K16/K32) HMMA
    /// kernel when eligible, falling back to the general HMMA kernel otherwise.
    /// Returns `(kernel, grid_x, grid_y, block_x)`.
    pub(super) fn small_m_for(&self, matrix: &Matrix, m: u32) -> (&CudaFunction, u32, u32, u32) {
        if m <= 16 && matrix.n % 32 == 0 {
            let gy = m.div_ceil(8);
            if matrix.decode.is_some() {
                // V100 sweep: W4S1 wins on 6144x4096; W8S1 wins on 24576x4096 and 4096x12288.
                if matrix.n / 32 >= 160 && matrix.n < 24576 && matrix.pk <= 4096 {
                    (&self.gem_small_m_k32_w4, matrix.n / 32, gy, 128)
                } else {
                    (&self.gem_small_m_k32_w8, matrix.n / 32, gy, 256)
                }
            } else if matrix.n / 32 >= 160 && matrix.pk <= 4096 {
                (&self.gem_small_m_w4, matrix.n / 32, gy, 128)
            } else {
                (&self.gem_small_m_w8, matrix.n / 32, gy, 256)
            }
        } else {
            (self.gem_for(matrix), matrix.n.div_ceil(32), m.div_ceil(8), 256)
        }
    }

    pub(super) fn new(load: impl Fn((KernelManifest, Vec<u8>)) -> R<CudaFunction>) -> R<Self> {
        Ok(Self {
            copy: load(image(Op::Copy))?,
            half: load(image(Op::Half))?,
            rope: load(image(Op::Rope))?,
            gather: load(image(Op::Gather))?,
            silu: load(image(Op::Silu))?,
            silu_half: load(image(Op::SiluHalf))?,
            hi: load(image(Op::ScaleHi))?,
            lo: load(image(Op::ScaleLo))?,
            tail: load(image(Op::HalfResidual))?,
            append16: load(crate::paged_append::prefill(false))?,
            append8: load(crate::paged_append::prefill(true))?,
            gem_k32: load(build_w4a16_qpn_k32_hmma_cubin())?,
            gem: load(build_w4a16_qpn_hmma_gemm_cubin())?,
            gem_small_m_w4: load(build_w4a16_qpn_hmma_small_m_cubin(4, 1))?,
            gem_small_m_w8: load(build_w4a16_qpn_hmma_small_m_cubin(8, 1))?,
            gem_small_m_k32_w4: load(build_w4a16_qpn_k32_hmma_small_m_cubin(4, 1))?,
            gem_small_m_k32_w8: load(build_w4a16_qpn_k32_hmma_small_m_cubin(8, 1))?,
            flash: load(build_flash_attn_prefill_f32_cubin())?,
            flash_hmma: load(build_flash_attn_prefill_hmma_cubin()).ok(),
            refine: [
                load(crate::attn_refine::image(64))?,
                load(crate::attn_refine::image(128))?,
            ],
            cast: load(image(Op::CastHalf))?,
            bias: load(image(Op::Bias))?,
        })
    }
}
// (token stride, head stride) in scalar elements for each operand.
pub(super) fn layout(
    e: &DecodeEngine,
    f: &CudaFunction,
    src: u64,
    dst: u64,
    aux: [u64; 2],
    shape: [u32; 3],
    from: [u32; 2],
    to: [u32; 2],
) -> R<()> {
    let [width, m, h] = shape;
    launch_grid!(e,f,[width.div_ceil(128),m,h],128;src,dst,aux[0],aux[1],width,from[0],from[1],to[0],to[1])
}
pub(super) fn matmul(
    e: &DecodeEngine,
    w: &Matrix,
    src: u64,
    half: u64,
    dst: u64,
    m: u32,
    work: [u64; 2],
) -> R<()> {
    // A single W4A16 product rounds both activations and dequantized weights.
    // Split each scale into an 8-significant-bit head and its exact tail;
    // both products with signed 4-bit codes are representable in FP16.
    // Include the activation tail in a third HMMA using the original weights.
    let [packed, tmp] = work;
    let cb = w.code_bytes;
    launch!(e,e.copy,(cb/4).div_ceil(128),128;w.data.device_ptr(),packed,cb/4)?;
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
    let hmma = |weights: u64, out: u64| launch_grid!(e,e.batch.gem_for(w),[w.n.div_ceil(32),m.div_ceil(8),1],256;half,weights,out,m,w.n,w.pk,cb);
    let add = || launch!(e,e.add,(m*w.n).div_ceil(128),128;dst,tmp,dst,m*w.n);
    for (op, out) in [(&e.batch.hi, dst), (&e.batch.lo, tmp)] {
        layout(
            e,
            op,
            w.data.device_ptr() + u64::from(cb),
            packed + u64::from(cb),
            [0; 2],
            [cb / 128, 1, 1],
            [0; 2],
            [0; 2],
        )?;
        hmma(packed, out)?;
    }
    add()?;
    layout(
        e,
        &e.batch.tail,
        src,
        half,
        [0; 2],
        [w.k, m, 1],
        [w.k, 0],
        [w.pk, 0],
    )?;
    hmma(w.data.device_ptr(), tmp)?;
    add()
}
pub(crate) fn run(
    e: &DecodeEngine,
    layers: &mut [ResidentLayer],
    tokens: &[u32],
    table: &DeviceBuffer,
    last: &DeviceBuffer,
    history: Option<&mut [f32]>,
    refine: bool,
) -> R<()> {
    run_with_visual(e, layers, tokens, table, None, last, history, refine)
}

pub(crate) fn run_with_visual(
    e: &DecodeEngine,
    layers: &mut [ResidentLayer],
    tokens: &[u32],
    table: &DeviceBuffer,
    visual_splice: Option<(&[f32], &[(usize, usize)])>,
    last: &DeviceBuffer,
    history: Option<&mut [f32]>,
    refine: bool,
) -> R<()> {
    let c = layers[0].c;
    let (q, k, d, h, i, hq, hk) = (
        c.q_width() as u32,
        c.kv_width() as u32,
        c.head_dim as u32,
        c.hidden_size as u32,
        c.intermediate_size as u32,
        c.num_q_heads as u32,
        c.num_kv_heads as u32,
    );
    let m = u32::try_from(tokens.len()).map_err(|_| RuntimeError::InvalidArg("prompt too long"))?;
    let stride = (q + 2 * k)
        .max(2 * i)
        .max(q.max(h).max(i).next_multiple_of(128));
    require(
        m > 0 && m <= 65535 && hq <= 65535 && m.checked_mul(stride).is_some() && h <= u32::MAX / 4,
        "prefill exceeds transform ABI",
    )?;
    let alloc = |width: u32| e.ctx.alloc((m * width) as usize * 4);
    let p = DeviceBuffer::device_ptr;
    let ids = upload(&e.ctx, tokens)?;
    let d_vis = match visual_splice {
        Some((vis_emb, _)) if !vis_emb.is_empty() => Some(upload(&e.ctx, vis_emb)?),
        _ => None,
    };
    let x = alloc(h)?;
    let n = alloc(h.max(q).max(i))?;
    let res = alloc(h)?;
    let raw = alloc((q + 2 * k).max(2 * i).max(h))?;
    let half = e
        .ctx
        .alloc((m * q.max(h).max(i).next_multiple_of(128)) as usize * 2)?;
    let w = &layers[0].weights;
    let packed = e.ctx.alloc(
        [&w.qkv_proj, &w.o_proj, &w.gate_up, &w.down_proj]
            .iter()
            .map(|w| w.data.size_bytes())
            .max()
            .unwrap(),
    )?;
    let tmp = alloc((q + 2 * k).max(2 * i).max(h))?;
    let work = [p(&packed), p(&tmp)];
    let qs = alloc(q)?;
    let ks = alloc(k)?;
    let vs = alloc(k)?;
    let aq = alloc(q)?;
    let ak = alloc(k)?;
    let av = alloc(k)?;
    // The projection temporary is idle between QKV and the output projection.
    let out = &tmp;
    let lse = alloc(hq)?;
    // Order default-stream pageable HtoD (`upload` for `ids`/`d_vis`) before the nonblocking stream.
    e.ctx.synchronize()?;
    layout(
        e,
        &e.batch.gather,
        p(table),
        p(&x),
        [p(&ids), 0],
        [h, m, 1],
        [h, 0],
        [h, 0],
    )?;
    if let (Some(vis_buf), Some((_, spans))) = (&d_vis, visual_splice) {
        let mut vis_elem_off = 0u64;
        for &(seq_pos, count) in spans {
            let elems = (count as u32) * h;
            launch!(
                e,
                e.copy,
                elems.div_ceil(128),
                128;
                p(vis_buf) + 4 * vis_elem_off,
                p(&x) + 4 * u64::from(seq_pos as u32) * u64::from(h),
                elems
            )?;
            vis_elem_off += u64::from(elems);
        }
    }
    for layer in layers {
        let (w, s) = (&layer.weights, &mut layer.s);
        launch!(e,e.norm,m,NORM_THREADS;p(&x),p(&w.input_ln),p(&n),m,h,c.rms_eps)?;
        matmul(e, &w.qkv_proj, p(&n), p(&half), p(&raw), m, work)?;
        if let Some(bias) = &w.qkv_bias {
            let width = q + 2 * k;
            layout(
                e,
                &e.batch.bias,
                p(&raw),
                p(&raw),
                [p(bias), 0],
                [width, m, 1],
                [width, 0],
                [width, 0],
            )?;
        }
        // Split the joined projection into contiguous token-major head rows.
        for (offset, width, dst) in [(0, q, &qs), (q, k, &ks), (q + k, k, &vs)] {
            layout(
                e,
                &e.batch.copy,
                p(&raw) + 4 * u64::from(offset),
                p(dst),
                [0; 2],
                [width, m, 1],
                [q + 2 * k, 0],
                [width, 0],
            )?;
        }
        for (src, dst, nheads, gamma) in [(&qs, &aq, hq, &w.q_norm), (&ks, &ak, hk, &w.k_norm)] {
            if let Some(g) = gamma {
                launch!(e,e.norm,m*nheads,NORM_THREADS;p(src),p(g),p(src),m*nheads,d,c.rms_eps)?;
            }
            // Rotate in place; the two halves of a pair have one owner.
            layout(
                e,
                &e.batch.rope,
                p(src),
                p(src),
                [p(&s.cos), p(&s.sin)],
                [layer.rotary_dim as u32 / 2, m, nheads],
                [nheads * d, d],
                [nheads * d, d],
            )?;
            if std::ptr::eq(src, &qs) || s.paged.is_none() {
                layout(
                    e,
                    &e.batch.copy,
                    p(src),
                    p(dst),
                    [0; 2],
                    [d, m, nheads],
                    [nheads * d, d],
                    [d, m * d],
                )?;
            }
        }
        if let Some(pg) = &s.paged {
            if let Some((sk, sv)) = &pg.scales {
                launch_grid!(e,e.batch.append8,[hk,m,1],32;p(&ks),p(&vs),p(&s.k),p(&s.v),p(sk),p(sv),p(&ak),p(&av),m,hk)?;
            } else {
                launch_grid!(e,e.batch.append16,[hk,m,1],32;p(&ks),p(&vs),p(&s.k),p(&s.v),p(&ak),p(&av),m,hk)?;
            }
        } else {
            layout(
                e,
                &e.batch.copy,
                p(&vs),
                p(&av),
                [0; 2],
                [d, m, hk],
                [k, d],
                [d, m * d],
            )?;
            for (src, dst) in [(&ak, &s.k), (&av, &s.v)] {
                layout(
                    e,
                    &e.batch.copy,
                    p(src),
                    p(dst),
                    [0; 2],
                    [d, m, hk],
                    [d, m * d],
                    [d, s.capacity as u32 * d],
                )?;
            }
        }
        if let Some(f) = &e.batch.flash_hmma {
            // The token-major split buffers are dead after KV append. Reuse
            // their storage for contiguous head-major half operands.
            for (src, dst, heads) in [(&aq, &qs, hq), (&ak, &ks, hk), (&av, &vs, hk)] {
                layout(
                    e,
                    &e.batch.cast,
                    p(src),
                    p(dst),
                    [0; 2],
                    [d, m, heads],
                    [d, m * d],
                    [d, m * d],
                )?;
            }
            launch_grid!(e,f,[m.div_ceil(HMMA_PREFILL_BR),hq,1],HMMA_PREFILL_THREADS;p(&qs),p(&ks),p(&vs),p(out),p(&lse),hq,hk,m,d,1f32/(d as f32).sqrt())?;
            if refine {
                launch_grid!(e,e.batch.refine[(d==128) as usize],[m,hq/hk,hk],32;p(&aq),p(&ak),p(&av),p(out),p(&lse),m,hq/hk,1f32/(d as f32).sqrt())?;
            }
        } else {
            launch_grid!(e,e.batch.flash,[m.div_ceil(PREFILL_BR),hq,1],32*PREFILL_BR;p(&aq),p(&ak),p(&av),p(out),p(&lse),hq,hk,m,d,1f32/(d as f32).sqrt())?;
        }
        layout(
            e,
            &e.batch.copy,
            p(out),
            p(&n),
            [0; 2],
            [d, m, hq],
            [d, m * d],
            [q, d],
        )?;
        matmul(e, &w.o_proj, p(&n), p(&half), p(&raw), m, work)?;
        launch!(e,e.fused,m,NORM_THREADS;p(&raw),p(&x),p(&w.post_attn_ln),p(&res),p(&n),m,h,c.rms_eps)?;
        matmul(e, &w.gate_up, p(&n), p(&half), p(&raw), m, work)?;
        layout(
            e,
            &e.batch.silu,
            p(&raw),
            p(&n),
            [0; 2],
            [i, m, 1],
            [i, 0],
            [i, 0],
        )?;
        matmul(e, &w.down_proj, p(&n), p(&half), p(&raw), m, work)?;
        launch!(e,e.add,(m*h).div_ceil(128),128;p(&raw),p(&res),p(&x),m*h)?;
        s.prefix = m as usize;
    }
    launch!(e,e.copy,h.div_ceil(128),128;p(&x)+4*u64::from((m-1)*h),p(last),h)?;
    e.stream.synchronize()?;
    if let Some(history) = history {
        x.copy_to(history)?;
    }
    Ok(())
}
