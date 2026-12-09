//! Native SM70 SASS W4A16 QPN GEMV / GEMM kernels.
mod batched;
mod multivec;
pub use multivec::*;
mod kernel;
mod moe;
pub use moe::*;
pub use batched::{
    build_w4a16_qpn_k32_hmma_compensated_cubin, build_w4a16_qpn_k32_hmma_cubin,
    run_w4a16_qpn_hmma_gemm, run_w4a16_qpn_hmma_small_m, run_w4a16_qpn_k32_hmma_gemm,
    run_w4a16_qpn_k32_hmma_small_m,
};
use kernel::Epilogue;
pub use kernel::{
    build_w4a16_qpn_hmma_gemm_cubin, build_w4a16_qpn_hmma_small_m_cubin,
    build_w4a16_qpn_k32_hmma_small_m_compensated_cubin, build_w4a16_qpn_k32_hmma_small_m_cubin,
};
mod sm70_ext;
mod stream;
pub use kernel::{
    build_w4a16_atomic_splitk_cubin, build_w4a16_intercta_cubin, build_w4a16_qpn_gemv_cubin,
    build_w4a16_qpn_paired_swiglu_cubin, build_w4a16_splitk_cubin, build_w4a16_splitk_merge_f32,
    build_w4a16_subtile_cubin,
};

use std::{ffi::c_void, mem::size_of_val, ptr};
use voltasass_core::KernelManifest;
use voltasass_pack::{Vpack, PAIRED_LAYOUT, QPN_LAYOUT};
use voltasass_runtime::{CudaContext, CudaStream, CudaTimer, RuntimeError};

/// Grid and block dimensions for launching a single-stage W4A16 QPN GEMV or
/// Paired Gate/Up SwiGLU kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvLaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub warps: u32,
    pub sub_k: u32,
}

/// Output operation for a K32 decode kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum K32Output {
    Store,
    Residual,
    Paired,
}

/// Build a raw G128-only K32 variant. Its pointer ABI carries no group size.
/// Validate external packs with [`select_k32_for_pack`] before a raw launch.
/// Launch ceil(N/32)*sub_k CTAs of 32*warps
/// threads with the K16 seven-argument ABI and activations padded through pk.
/// Paired output contains floor(N/2) values from interleaved gate/up rows.
pub fn build_w4a16_qpn_k32_subtile_cubin(
    warps: u32,
    sub_k: u32,
    output: K32Output,
) -> (KernelManifest, Vec<u8>) {
    build_k32_variant(warps, sub_k, output, true, false)
}

/// G128-only K32 variant with eight physical QPN lanes per CTA, four warps and sixteen independent K
/// partitions. Choose normal cache eviction for weights feeding out_proj.
pub fn build_w4a16_qpn_k32_n8_cubin(
    output: K32Output,
    normal_eviction: bool,
) -> (KernelManifest, Vec<u8>) {
    build_k32_variant(4, 4, output, true, normal_eviction)
}

pub(crate) fn build_k32_variant(
    warps: u32,
    sub_k: u32,
    output: K32Output,
    scatter_weights: bool,
    normal_eviction: bool,
) -> (KernelManifest, Vec<u8>) {
    kernel::build_k32(
        warps,
        sub_k,
        match output {
            K32Output::Store => Epilogue::Store,
            K32Output::Residual => Epilogue::Residual,
            K32Output::Paired => Epilogue::Paired,
        },
        scatter_weights,
        normal_eviction,
    )
}

/// Standard G128-only K32 GEMV with N32 tiles and 8 warps per CTA.
pub fn build_w4a16_qpn_k32_gemv_cubin() -> (KernelManifest, Vec<u8>) {
    build_w4a16_qpn_k32_subtile_cubin(8, 1, K32Output::Store)
}

/// Qwen4 HC down projection, N=256 or 260, K=8192. Launch four 128-thread
/// CTAs per N32 panel. Stores SiLU(dot/4) for the 256 bottleneck rows and
/// dot/4 for the optional four stream injection logits.
pub fn build_qwen4_k32_hc_down_cubin() -> (KernelManifest, Vec<u8>) {
    kernel::build_k32(4, 4, Epilogue::HcDown, true, false)
}

/// Paired G128-only K32 SwiGLU with N16 tiles and 4 warps per CTA.
pub fn build_w4a16_qpn_k32_paired_swiglu_cubin() -> (KernelManifest, Vec<u8>) {
    build_w4a16_qpn_k32_subtile_cubin(4, 2, K32Output::Paired)
}

/// Shape-specialized G128 N16/W4 projection of one RMS-normalized row.
/// ABI: (x*, packed_weights*, y*, n: u32, k: u32, code_bytes: u32, pk: u32,
/// gamma*, eps: f32). Pass the build-time K. Supply 16-byte aligned FP32 x
/// and gamma, zero-padded through pk. Paired weights interleave gate/up rows
/// and produce floor(n/2) outputs. Both dots are scaled before SiLU.
pub fn build_w4a16_qpn_k32_gemv_rmsnorm_cubin(
    n: usize,
    k: usize,
    paired_swiglu: bool,
) -> (Vec<u8>, GemvLaunchConfig) {
    assert!(k > 0 && n > 0);
    let (_, image) = kernel::build_k32_norm(u32::try_from(k).unwrap(), paired_swiglu);
    let config = w4a16_qpn_paired_swiglu_n16_launch_config(u32::try_from(n).unwrap());
    (image, config)
}

/// Select a K32 kernel from a verified pack, rejecting incompatible scale strides.
pub fn select_k32_for_pack(
    pack: &Vpack,
    output: K32Output,
) -> Result<(KernelManifest, Vec<u8>, GemvLaunchConfig), RuntimeError> {
    let m = pack.manifest();
    let layout = if output == K32Output::Paired {
        voltasass_pack::PAIRED_K32_LAYOUT
    } else {
        voltasass_pack::QPN_K32_LAYOUT
    };
    if m.group_size != 128 || m.layout_id != layout {
        return Err(RuntimeError::InvalidArg("expected matching K32 layout with G128 scales"));
    }
    let [n, k] = m.logical_shape;
    if [n, k, m.physical_shape[1], m.code_bytes]
        .iter().any(|&v| u32::try_from(v).is_err())
    {
        return Err(RuntimeError::InvalidArg("K32 operand exceeds u32 ABI"));
    }
    Ok(select_k32(n, k, output))
}

/// Select the raw G128-only K32 kernel and dimensions for plain or paired GEMV.
/// Callers with external pack metadata should use [`select_k32_for_pack`].
pub fn select_w4a16_qpn_k32_gemv_cubin(
    n: usize,
    k: usize,
    paired: bool,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    select_k32(
        n,
        k,
        if paired {
            K32Output::Paired
        } else {
            K32Output::Store
        },
    )
}

/// Select the G128-only K32 in-place GEMV add. Initialize c with the residual.
pub fn build_w4a16_qpn_k32_gemv_add_cubin(
    n: usize,
    k: usize,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    select_k32(n, k, K32Output::Residual)
}

fn select_k32(
    n: usize,
    k: usize,
    output: K32Output,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    // Matched V100 sweeps, including the residual and paired epilogues.
    let (warps, sub_k) = match (n, k, output) {
        (4096, 12288, K32Output::Store | K32Output::Residual)
        | (5120, 17408, K32Output::Residual) => (4, 4),
        (16480 | 14336 | 34816 | 248320, 5120, _) | (5120, 6144 | 17408, _) => (4, 2),
        _ => select_gemv_subtile(n, k, output == K32Output::Paired),
    };
    let (m, image) = build_w4a16_qpn_k32_shape_variant(n, k, output, warps, sub_k);
    (
        m,
        image,
        GemvLaunchConfig {
            grid: [(n as u32).div_ceil(32) * sub_k, 1, 1],
            block: [32 * warps, 1, 1],
            warps,
            sub_k,
        },
    )
}

/// Explicit G128-only K32 tile geometry with the production layout and eviction policy
/// for this projection. Useful for timing candidates against the dispatcher.
pub fn build_w4a16_qpn_k32_shape_variant(
    n: usize,
    k: usize,
    output: K32Output,
    warps: u32,
    sub_k: u32,
) -> (KernelManifest, Vec<u8>) {
    // The contiguous upper weights are faster on QKV and the two output
    // projections. GDN, gate/up and LM head benefit from the 94-register image.
    let scatter_weights = !matches!((n, k), (14336, 5120) | (5120, 6144 | 17408));
    // Normal eviction on the mixer output recovers FFN throughput after a
    // large recurrent-state write. The later FFN streams keep evict-first.
    let normal_eviction = output == K32Output::Store && (n, k) == (5120, 6144);
    build_k32_variant(warps, sub_k, output, scatter_weights, normal_eviction)
}

/// Fastest Paired Gate/Up SwiGLU kernel (`N16, W4`, `sub_k = 2`, 128 threads/CTA).
/// Same seven-argument ABI as `build_w4a16_qpn_paired_swiglu_cubin`:
/// `(a_f32*, payload*, c_f32*, n, k, code_bytes, pk)`, where `n = 2 * I` and
/// `c` holds `I` FP32 outputs. Use [`w4a16_qpn_paired_swiglu_n16_launch_config`]
/// to obtain the exact `(grid, block)` dimensions for launch.
pub fn build_w4a16_qpn_paired_swiglu_n16_cubin() -> (KernelManifest, Vec<u8>) {
    kernel::build_single_stage(4, 2, Epilogue::Paired, false)
}

/// Launch geometry `(grid, block)` for [`build_w4a16_qpn_paired_swiglu_n16_cubin`],
/// where `n` is the interleaved row count (`n = 2 * I`).
pub fn w4a16_qpn_paired_swiglu_n16_launch_config(n: u32) -> GemvLaunchConfig {
    GemvLaunchConfig {
        grid: [n.div_ceil(32) * 2, 1, 1],
        block: [128, 1, 1],
        warps: 4,
        sub_k: 2,
    }
}

/// Select and build the fastest single-stage W4A16 QPN GEMV (or Paired SwiGLU)
/// CUBIN and its exact `(grid, block)` launch geometry for logical shape `(n, k)`.
pub fn select_w4a16_qpn_gemv_cubin(
    n: usize,
    k: usize,
    paired: bool,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    select_single_stage(
        n,
        k,
        if paired {
            Epilogue::Paired
        } else {
            Epilogue::Store
        },
    )
}

fn select_single_stage(
    n: usize,
    k: usize,
    epilogue: Epilogue,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    let paired = epilogue == Epilogue::Paired;
    let (warps, sub_k) = select_gemv_subtile(n, k, paired);
    let split_panels = !paired && matches!((n, k), (16480 | 14336, 5120) | (5120, 6144));
    let (manifest, image) = kernel::build_single_stage(warps, sub_k, epilogue, split_panels);
    let cfg = GemvLaunchConfig {
        grid: [(n as u32).div_ceil(32) * sub_k, 1, 1],
        block: [manifest.max_threads_per_block, 1, 1],
        warps,
        sub_k,
    };
    (manifest, image, cfg)
}

/// Native in-place FP32 GEMV add and its launch geometry for logical `(n, k)`.
/// Initialize `c[0..n]` with the residual before launch. The seven arguments
/// match the split-K GEMV ABI, including zero-padded activations through `pk`.
/// Each valid row has one writer. Order concurrent accesses to `c` on the stream.
pub fn build_w4a16_qpn_gemv_add_cubin(
    n: usize,
    k: usize,
) -> (KernelManifest, Vec<u8>, GemvLaunchConfig) {
    select_single_stage(n, k, Epilogue::Residual)
}

/// Upload one packed Q4S-G128 matrix and activation vector and return its
/// logical FP32 output and the median of 50 CUDA-event timings (microseconds).
/// Copies, module loading and the five warm-up launches are outside the samples.
pub fn run_w4a16_qpn_gemv(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let [n, k] = vpack.manifest().logical_shape;
    let (manifest, image, cfg) = select_w4a16_qpn_gemv_cubin(n, k, false);
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        (manifest, image),
        1,
        Some(cfg.sub_k),
        false,
        false,
    )
}

fn select_gemv_subtile(n: usize, k: usize, paired: bool) -> (u32, u32) {
    match (paired, n, k) {
        (false, 16480, 5120) => return (8, 2),
        (false, 14336, 5120) | (true, 34816, 5120) => return (4, 2),
        _ => {}
    }
    let n32_tiles = n.div_ceil(32);
    // Splitting each N32 tile into two N16 CTAs (4 warps x 2 intra-warp K-splits)
    // doubles CTA concurrency on low-wave shapes (Down, O, QKV, Paired SwiGLU)
    // while keeping full 128B cache-line coalescing.
    if (paired && n32_tiles <= 1024 && k >= 1024) || (!paired && n32_tiles <= 256 && k >= 4096) {
        (4, 2)
    } else {
        let warps = if [n, k] == [6144, 4096] { 4 } else { 8 };
        (warps, 1)
    }
}

/// Explicit split/unroll choice for reproducible hardware tuning.
pub fn run_w4a16_splitk(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    warps: u32,
    unroll: u8,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    if !matches!(warps, 4 | 8 | 16) || !matches!(unroll, 2 | 4 | 8) {
        return Err(RuntimeError::InvalidArg("unsupported GEMV split/unroll"));
    }
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_splitk_cubin(warps, unroll),
        1,
        Some(1),
        false,
        false,
    )
}

/// Two-stage GEMV; returned event time includes both launches.
pub fn run_w4a16_intercta(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    warps: u32,
    splits: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    if !matches!(warps, 1 | 2 | 4 | 8 | 16) || !matches!(splits, 2 | 4 | 8) {
        return Err(RuntimeError::InvalidArg(
            "unsupported inter-CTA configuration",
        ));
    }
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_intercta_cubin(warps, splits),
        splits,
        Some(1),
        false,
        false,
    )
}

/// One FP32 output per interleaved gate/up pair. The one-stage default
/// keeps both dot products in registers through the nonlinear epilogue.
pub fn run_w4a16_qpn_paired_swiglu(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let [n, k] = vpack.manifest().logical_shape;
    let (manifest, image, cfg) = select_w4a16_qpn_gemv_cubin(n, k, true);
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        (manifest, image),
        1,
        Some(cfg.sub_k),
        true,
        false,
    )
}

/// Two-stage paired variant; applies SwiGLU only after both complete sums.
pub fn run_w4a16_paired_intercta(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    warps: u32,
    splits: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    if !matches!(warps, 1 | 2 | 4 | 8 | 16) || !matches!(splits, 2 | 4 | 8) {
        return Err(RuntimeError::InvalidArg(
            "unsupported inter-CTA configuration",
        ));
    }
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_intercta_cubin(warps, splits),
        splits,
        Some(1),
        true,
        false,
    )
}

/// Sub-tile single-stage GEMV (`sub_k` in {1, 2, 4} -> N32, N16, N8).
pub fn run_w4a16_subtile(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    warps: u32,
    sub_k: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    if !matches!(warps, 1 | 2 | 4 | 8 | 16) || !matches!(sub_k, 1 | 2 | 4) {
        return Err(RuntimeError::InvalidArg("unsupported subtile GEMV config"));
    }
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_subtile_cubin(warps, sub_k, false),
        1,
        Some(sub_k),
        false,
        false,
    )
}

/// Single-kernel Inter-CTA Split-K GEMV using `RED.E.ADD.F32.FTZ.RN`.
/// Timed window includes `cuMemsetD32Async` + kernel launch.
pub fn run_w4a16_atomic_splitk(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    warps: u32,
    splits: u32,
    sub_k: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    if !matches!(warps, 1 | 2 | 4 | 8 | 16)
        || !(2..=16).contains(&splits)
        || !matches!(sub_k, 1 | 2 | 4)
    {
        return Err(RuntimeError::InvalidArg(
            "unsupported atomic split-K configuration",
        ));
    }
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_atomic_splitk_cubin(warps, splits, sub_k),
        splits,
        Some(sub_k),
        false,
        true,
    )
}

/// Wave-2 launch, for a same-process A/B comparison with identical timing.
pub fn run_w4a16_qpn_gemv_legacy(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run(
        ctx,
        stream,
        vpack,
        act_f32,
        build_w4a16_qpn_gemv_cubin(),
        1,
        None,
        false,
        false,
    )
}

#[test]
fn n16_w4_last_odd_group() -> Result<(), RuntimeError> {
    use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
    use voltasass_verify::{gemm_f64_from_vpack, swiglu_f64};

    let driver = voltasass_runtime::CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let stream = ctx.create_stream()?;
    let g32 = pack_q4s_qpn(&[8; 128], &[0x3c00; 4], 1, 128, 32).unwrap();
    let g32 = repack_k16_to_k32(&g32).unwrap();
    assert!(matches!(
        select_k32_for_pack(&g32, K32Output::Store),
        Err(RuntimeError::InvalidArg(_))
    ));
    for k in [128usize, 384, 4224] {
        for n in [31usize, 33, 64] {
            let codes: Vec<_> = (0..n * k)
                .map(|i| ((i / k + i % k % 7) % 15 + 1) as u8)
                .collect();
            let scales = vec![0x2800; n * (k / 128)];
            let packed = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
            let packed = repack_k16_to_k32(&packed).unwrap();
            let mut act = vec![0f32; k];
            act[k - 128..].fill(0.25);
            let rows = gemm_f64_from_vpack(&act, &packed, 1);
            let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|x| (x[0], x[1])).unzip();
            let paired = swiglu_f64(&gate, &up);
            let mut a = ctx.alloc(k * 4)?;
            let mut w = ctx.alloc(packed.payload().len())?;
            let mut c = ctx.alloc((n + 1) * 4)?;
            a.copy_from(&act)?;
            w.copy_from(packed.payload())?;
            for mode in [K32Output::Store, K32Output::Residual, K32Output::Paired] {
                let (m, image) = build_w4a16_qpn_k32_subtile_cubin(4, 2, mode);
                let module = unsafe { ctx.load_trusted_cubin(&image)? };
                let kernel = module.get_function(&m.name)?;
                c.copy_from(&vec![1.25f32; n + 1])?;
                ctx.synchronize()?;
                let (ap, wp, cp) = (a.device_ptr(), w.device_ptr(), c.device_ptr());
                let (nu, ku, bytes) = (n as u32, k as u32, packed.manifest().code_bytes as u32);
                let mut args = [
                    ptr::from_ref(&ap).cast_mut().cast(),
                    ptr::from_ref(&wp).cast_mut().cast(),
                    ptr::from_ref(&cp).cast_mut().cast(),
                    ptr::from_ref(&nu).cast_mut().cast(),
                    ptr::from_ref(&ku).cast_mut().cast(),
                    ptr::from_ref(&bytes).cast_mut().cast(),
                    ptr::from_ref(&ku).cast_mut().cast(),
                ];
                unsafe {
                    kernel.launch(
                        [nu.div_ceil(32) * 2, 1, 1],
                        [128, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut args,
                    )?;
                }
                stream.synchronize()?;
                let mut actual = vec![0f32; n + 1];
                c.copy_to(&mut actual)?;
                let expected = if mode == K32Output::Paired {
                    &paired
                } else {
                    &rows
                };
                for (i, &x) in expected.iter().enumerate() {
                    let want = if mode == K32Output::Residual {
                        x + 1.25
                    } else {
                        x
                    };
                    assert!(
                        (f64::from(actual[i]) - want).abs() <= 1e-5 * (1. + want.abs()),
                        "K={k} N={n} {mode:?} row {i}: {} vs {want}",
                        actual[i]
                    );
                }
                assert!(actual[expected.len()..].iter().all(|&x| x == 1.25));
            }
        }
    }
    Ok(())
}

fn run(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    act_f32: &[f32],
    (manifest, image): (KernelManifest, Vec<u8>),
    splits: u32,
    subtile: Option<u32>,
    paired: bool,
    atomic_reduce: bool,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let m = vpack.manifest();
    let [n, k] = m.logical_shape;
    let layout = if paired { PAIRED_LAYOUT } else { QPN_LAYOUT };
    if m.layout_id != layout || (paired && n % 2 != 0) || m.group_size != 128 || act_f32.len() != k
    {
        return Err(RuntimeError::InvalidArg(
            "expected G128 QPN and K FP32 activations",
        ));
    }
    let to_u32 =
        |x| u32::try_from(x).map_err(|_| RuntimeError::InvalidArg("GEMV operand exceeds u32 ABI"));
    let (n32, k32, bytes, pk) = (
        to_u32(n)?,
        to_u32(k)?,
        to_u32(m.code_bytes)?,
        to_u32(m.physical_shape[1])?,
    );
    // The runtime exposes stream and context as independent handles. Check
    // their association before passing either to a low-level launch.
    stream::check_context(ctx, stream)?;
    // SAFETY: all callers pass a complete native ELF generated by this crate.
    let module = unsafe { ctx.load_trusted_cubin(&image)? };
    let f = module.get_function(&manifest.name)?;
    let padded;
    let act_f32 = if subtile.is_some() && pk as usize != k {
        padded = {
            let mut a = act_f32.to_vec();
            a.resize(pk as usize, 0.);
            a
        };
        &padded[..]
    } else {
        act_f32
    };
    let mut a = ctx.alloc(size_of_val(act_f32))?;
    let mut w = ctx.alloc(vpack.payload().len())?;
    let out_n = if paired { n / 2 } else { n };
    let c = ctx.alloc(out_n * 4)?;
    let merge_module;
    let partials;
    let merge = if splits > 1 && !atomic_reduce {
        let (m, image) = build_w4a16_splitk_merge_f32(splits, paired);
        merge_module = unsafe { ctx.load_trusted_cubin(&image)? };
        partials = Some(ctx.alloc(n * splits as usize * 4)?);
        Some(merge_module.get_function(&m.name)?)
    } else {
        partials = None;
        None
    };
    a.copy_from(act_f32)?;
    w.copy_from(vpack.payload())?;
    // Pageable HtoD may finish staging before the DMA completes; the
    // runtime's non-blocking launch stream does not wait on the null stream.
    ctx.synchronize()?;
    let (ap, wp, cp) = (a.device_ptr(), w.device_ptr(), c.device_ptr());
    let pp = partials.as_ref().map_or(cp, |p| p.device_ptr());
    let mut merge_args = [
        ptr::from_ref(&pp).cast_mut().cast::<c_void>(),
        ptr::from_ref(&cp).cast_mut().cast(),
        ptr::from_ref(&n32).cast_mut().cast(),
    ];
    let mut args = [
        ptr::from_ref(&ap).cast_mut().cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&pp).cast_mut().cast(),
        ptr::from_ref(&n32).cast_mut().cast(),
        ptr::from_ref(&k32).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
    ];
    let mut launch = || unsafe {
        if atomic_reduce {
            stream::memset_d32_async(stream, cp, 0, out_n)?;
        }
        // Arguments/launch shape follow build_w4a16_splitk_cubin; all
        // allocations remain live through the stop-event synchronization.
        f.launch(
            [
                n32.div_ceil(if subtile.is_some() { 32 } else { 128 }) * subtile.unwrap_or(1),
                splits,
                1,
            ],
            [manifest.max_threads_per_block, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )?;
        if let Some(m) = &merge {
            m.launch(
                [(out_n as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                stream.as_raw(),
                &mut merge_args,
            )?;
        }
        Ok::<_, RuntimeError>(())
    };
    for _ in 0..5 {
        launch()?;
    }
    stream.synchronize()?;
    let mut samples = [0.; 50];
    for us in &mut samples {
        let timer = CudaTimer::start(stream)?;
        launch()?;
        *us = 1000. * f64::from(timer.elapsed_ms()?);
    }
    samples.sort_unstable_by(f64::total_cmp);
    let mut output = vec![0.; out_n];
    c.copy_to(&mut output)?;
    Ok((output, (samples[24] + samples[25]) / 2.))
}
