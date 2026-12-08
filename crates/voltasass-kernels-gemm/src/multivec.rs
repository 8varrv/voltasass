//! Single-pass, FP32 activation K32 GEMV for contiguous batches of one to eight vectors.
use crate::{
    kernel::multivec::{build, Output},
    stream,
};
use std::{ffi::c_void, ptr};
use voltasass_core::KernelManifest;
use voltasass_pack::{Vpack, PAIRED_K32_LAYOUT, QPN_K32_LAYOUT};
use voltasass_runtime::{CudaContext, CudaStream, CudaTimer, RuntimeError};

/// Build a specialized M=1..8 plain projection. The seven serial GEMV arguments
/// are (x, payload, y, N, K, code_bytes, padded_K), with contiguous FP32
/// x[M,K] and y[M,N]. Launch ceil(N/32) blocks of 256 threads.
pub fn build_w4a16_qpn_k32_multivec_cubin(m_tile: u32) -> (KernelManifest, Vec<u8>) {
    build(m_tile, Output::Plain)
}
/// Interleaved gate/up G128 K32 weights, even N and contiguous y[M,N/2].
/// Same ABI as the plain builder. Launch 2*ceil(N/32) blocks of 128 threads.
pub fn build_w4a16_qpn_k32_multivec_paired_swiglu_cubin(m_tile: u32) -> (KernelManifest, Vec<u8>) {
    build(m_tile, Output::Paired)
}
/// HC down with K=8192 and N=256 or 260. Launch 8*ceil(N/32) blocks of
/// 256 threads. The seven arguments and FP32 row strides match the plain builder.
pub fn build_w4a16_qpn_k32_multivec_hc_down_cubin(m_tile: u32) -> (KernelManifest, Vec<u8>) {
    build(m_tile, Output::Hc)
}

/// Project M contiguous FP32 rows. Returns row-major results and elapsed CUDA-event microseconds.
pub fn run_w4a16_qpn_k32_multivec(
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &Vpack,
    x: &[f32],
    m: usize,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run(ctx, stream, w, x, m, Output::Plain)
}
/// Project M contiguous FP32 rows using paired K32 weights and fused SwiGLU.
pub fn run_w4a16_qpn_k32_multivec_paired_swiglu(
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &Vpack,
    x: &[f32],
    m: usize,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run(ctx, stream, w, x, m, Output::Paired)
}
/// Project M contiguous Qwen4 HC down rows and apply the per-row epilogue.
pub fn run_w4a16_qpn_k32_multivec_hc_down(
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &Vpack,
    x: &[f32],
    m: usize,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run(ctx, stream, w, x, m, Output::Hc)
}

fn run(
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &Vpack,
    x: &[f32],
    m: usize,
    mode: Output,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let meta = w.manifest();
    let [n, k] = meta.logical_shape;
    let paired = mode == Output::Paired;
    let layout = if paired {
        PAIRED_K32_LAYOUT
    } else {
        QPN_K32_LAYOUT
    };
    if !(1..=8).contains(&m)
        || n == 0
        || k == 0
        || meta.group_size != 128
        || meta.layout_id != layout
        || (paired && n % 2 != 0)
        || (mode == Output::Hc && (!matches!(n, 256 | 260) || k != 8192))
        || m.checked_mul(k) != Some(x.len())
    {
        return Err(RuntimeError::InvalidArg(
            "invalid K32 multivector shape, layout or activation length",
        ));
    }
    let abi =
        |size| u32::try_from(size).map_err(|_| RuntimeError::InvalidArg("operand exceeds K32 ABI"));
    let count = m * (if paired { n / 2 } else { n });
    let (n, k, bytes, pk) = (
        abi(n)?,
        abi(k)?,
        abi(meta.code_bytes)?,
        abi(meta.physical_shape[1])?,
    );
    stream::check_context(ctx, stream)?;
    let (spec, image) = build(m as u32, mode);
    // SAFETY: the emitter and seven-argument SASS ABI are defined in this crate.
    let module = unsafe { ctx.load_trusted_cubin(&image)? };
    let f = module.get_function(&spec.name)?;
    let mut a = ctx.alloc(size_of_val(x))?;
    let mut weights = ctx.alloc(w.payload().len())?;
    let output = ctx.alloc(count * 4)?;
    a.copy_from(x)?;
    weights.copy_from(w.payload())?;
    ctx.synchronize()?;
    let (ap, wp, cp) = (a.device_ptr(), weights.device_ptr(), output.device_ptr());
    let mut args = [
        ptr::from_ref(&ap).cast_mut().cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&cp).cast_mut().cast(),
        ptr::from_ref(&n).cast_mut().cast(),
        ptr::from_ref(&k).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
    ];
    let timer = CudaTimer::start(stream)?;
    // SAFETY: arguments, allocation lengths and launch dimensions match this specialization.
    unsafe {
        f.launch(
            [n.div_ceil(32) * (32 / mode.rows()), 1, 1],
            [spec.max_threads_per_block, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )?;
    }
    let us = f64::from(timer.elapsed_ms()?) * 1000.;
    let mut host = vec![0.; count];
    output.copy_to(&mut host)?;
    Ok((host, us))
}
