use super::*;

/// Launch the native multi-row-tile split-K HMMA kernel with logical row-major
/// `a[M,K]` supplied as IEEE FP16 bits. Returns row-major `C[M,N]` and
/// median kernel time in us (five warmups, fifty CUDA-event samples).
pub fn run_w4a16_qpn_hmma_gemm(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run_hmma(ctx, stream, vpack, a, m, false)
}

/// Build the general K32 HMMA kernel. Its ABI and grid match
/// `build_w4a16_qpn_hmma_gemm_cubin`. Paired outputs retain gate/up row order.
pub fn build_w4a16_qpn_k32_hmma_cubin() -> (KernelManifest, Vec<u8>) {
    kernel::build_hmma(1, false, true)
}

/// K32 single-read variant for recurrent verification. A contains two
/// contiguous [M,K] FP16 planes (rounded input and rounded residual).
pub fn build_w4a16_qpn_k32_hmma_compensated_cubin() -> (KernelManifest, Vec<u8>) {
    kernel::hmma::build_precise_k32()
}

/// Run batched HMMA directly on plain or paired K32 weights and return
/// row-major outputs and the median kernel time in microseconds.
pub fn run_w4a16_qpn_k32_hmma_gemm(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run_hmma(ctx, stream, vpack, a, m, true)
}

fn dispatch(m: usize, n: usize, pk: usize, k32: bool) -> (u32, u32, KernelManifest, Vec<u8>) {
    let tiled_ctas = (n / 128) * m.div_ceil(32);
    let use_tiled = m >= 64 && n % 128 == 0 && pk % 128 == 0 && tiled_ctas >= 64;
    let use_small_m = m <= 8 && n % 32 == 0;
    if use_tiled {
        // k_splits=2 uses 8 warps/CTA (max 160 CTAs/wave on 80 SMs);
        // k_splits=1 uses 4 warps/CTA (max 320 CTAs/wave).
        let k_splits = if tiled_ctas <= 160 && pk % 256 == 0 {
            2
        } else {
            1
        };
        let (spec, image) = kernel::build_hmma_tiled(k_splits, k32);
        (32u32, 128u32, spec, image)
    } else if use_small_m {
        // 4 warps/CTA gives higher CTA concurrency on wider N (e.g. QKV 192 CTAs);
        // 8 warps/CTA saturates HBM2 on 128-CTA shapes (O, Down).
        let warps = if n / 32 >= 160 && pk <= 4096 { 4 } else { 8 };
        let (spec, image) = kernel::build_hmma_small_m(warps, 1, k32);
        (8u32, 32u32, spec, image)
    } else {
        let (nacc, bulk) = kernel::select_hmma(m, n, pk);
        let (spec, image) = kernel::build_hmma(nacc, bulk, k32);
        (8 * u32::from(nacc), 32u32, spec, image)
    }
}

fn run_hmma(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
    k32: bool,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let manifest = vpack.manifest();
    let [n, k] = manifest.logical_shape;
    let pk = manifest.physical_shape[1];
    let valid_layout = if k32 {
        matches!(
            manifest.layout_id,
            voltasass_pack::QPN_K32_LAYOUT | voltasass_pack::PAIRED_K32_LAYOUT
        )
    } else {
        matches!(manifest.layout_id, QPN_LAYOUT | PAIRED_LAYOUT)
    };
    if !valid_layout
        || manifest.group_size != 128
        || m == 0
        || n == 0
        || k == 0
        || m.checked_mul(k) != Some(a.len())
    {
        return Err(RuntimeError::InvalidArg(
            "expected G128 QPN and M*K FP16 activations",
        ));
    }
    let size_err = || RuntimeError::InvalidArg("HMMA operand exceeds kernel ABI");
    // The kernel uses 32-bit element indices and wide byte addressing.
    let apad = m
        .checked_mul(pk)
        .filter(|&v| v <= u32::MAX as usize)
        .ok_or_else(size_err)?;
    let count = m
        .checked_mul(n)
        .filter(|&v| v <= u32::MAX as usize)
        .ok_or_else(size_err)?;
    let bytes = u32::try_from(manifest.code_bytes).map_err(|_| size_err())?;
    stream::check_context(ctx, stream)?;
    let (tile_rows, tile_cols, spec, image) = dispatch(m, n, pk, k32);
    // SAFETY: trusted native emitter, parameter order and buffers as documented on builder.
    let module = unsafe { ctx.load_trusted_cubin(&image)? };
    let f = module.get_function(&spec.name)?;
    let mut da = ctx.alloc(apad * 2)?;
    if k == pk {
        da.copy_from(a)?;
    } else {
        let mut pad = vec![0u16; apad];
        for (src, dst) in a.chunks_exact(k).zip(pad.chunks_exact_mut(pk)) {
            dst[..k].copy_from_slice(src);
        }
        da.copy_from(&pad)?;
    }
    let mut dw = ctx.alloc(vpack.payload().len())?;
    dw.copy_from(vpack.payload())?;
    let guard = if cfg!(test) { 32 } else { 0 };
    let mut dc = ctx.alloc((count + 2 * guard) * 4)?;
    const SENTINEL: u32 = 0x7fc0_abcd;
    if guard > 0 {
        dc.copy_from(&vec![SENTINEL; count + 2 * guard])?;
    }
    ctx.synchronize()?;
    let (ap, wp, cp) = (
        da.device_ptr(),
        dw.device_ptr(),
        dc.device_ptr() + (guard * 4) as u64,
    );
    let (m, n, pk) = (m as u32, n as u32, pk as u32);
    let launch = || {
        // SM70 limits grid.y to 65535. Rebase the two row-major buffers
        // on a tile boundary if an exceptionally tall matrix exceeds that.
        let limit = tile_rows * 65535;
        for row in (0..m).step_by(limit as usize) {
            let rows = (m - row).min(limit);
            let a0 = ap + u64::from(row) * u64::from(pk) * 2;
            let c0 = cp + u64::from(row) * u64::from(n) * 4;
            let mut args = [
                ptr::from_ref(&a0).cast_mut().cast::<c_void>(),
                ptr::from_ref(&wp).cast_mut().cast(),
                ptr::from_ref(&c0).cast_mut().cast(),
                ptr::from_ref(&rows).cast_mut().cast(),
                ptr::from_ref(&n).cast_mut().cast(),
                ptr::from_ref(&pk).cast_mut().cast(),
                ptr::from_ref(&bytes).cast_mut().cast(),
            ];
            unsafe {
                f.launch(
                    [n.div_ceil(tile_cols), rows.div_ceil(tile_rows), 1],
                    [spec.max_threads_per_block, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut args,
                )?;
            }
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
        *us = f64::from(timer.elapsed_ms()?) * 1000.;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let mut out = vec![0f32; count + 2 * guard];
    dc.copy_to(&mut out)?;
    if guard > 0 {
        assert!(out[..guard]
            .iter()
            .chain(&out[guard + count..])
            .all(|x| x.to_bits() == SENTINEL));
        out.copy_within(guard..guard + count, 0);
        out.truncate(count);
    }
    Ok((out, (samples[24] + samples[25]) / 2.))
}

/// Explicit small-M (M <= 8) HMMA.884 launcher for hardware tuning / atomic split-K.
pub fn run_w4a16_qpn_hmma_small_m(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
    warps: u16,
    splits: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run_hmma_small_m(ctx, stream, vpack, a, m, warps, splits, false)
}

/// Explicit K32 small-M (M <= 8) HMMA.884 launcher for hardware tuning / atomic split-K.
pub fn run_w4a16_qpn_k32_hmma_small_m(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
    warps: u16,
    splits: u32,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    run_hmma_small_m(ctx, stream, vpack, a, m, warps, splits, true)
}

fn run_hmma_small_m(
    ctx: &CudaContext,
    stream: &CudaStream,
    vpack: &Vpack,
    a: &[u16],
    m: usize,
    warps: u16,
    splits: u32,
    k32: bool,
) -> Result<(Vec<f32>, f64), RuntimeError> {
    let manifest = vpack.manifest();
    let [n, k] = manifest.logical_shape;
    let pk = manifest.physical_shape[1];
    let valid_layout = if k32 {
        matches!(
            manifest.layout_id,
            voltasass_pack::QPN_K32_LAYOUT | voltasass_pack::PAIRED_K32_LAYOUT
        )
    } else {
        matches!(manifest.layout_id, QPN_LAYOUT | PAIRED_LAYOUT)
    };
    if !valid_layout
        || manifest.group_size != 128
        || m == 0
        || m > 8
        || n == 0
        || n % 32 != 0
        || k == 0
        || m.checked_mul(k) != Some(a.len())
        || !matches!(warps, 1 | 2 | 4 | 8 | 16)
        || !(1..=16).contains(&splits)
    {
        return Err(RuntimeError::InvalidArg(
            "expected M<=8, N%32==0, G128 QPN and valid warps/splits",
        ));
    }
    let size_err = || RuntimeError::InvalidArg("HMMA operand exceeds kernel ABI");
    let apad = m
        .checked_mul(pk)
        .filter(|&v| v <= u32::MAX as usize)
        .ok_or_else(size_err)?;
    let count = m
        .checked_mul(n)
        .filter(|&v| v <= u32::MAX as usize)
        .ok_or_else(size_err)?;
    let bytes = u32::try_from(manifest.code_bytes).map_err(|_| size_err())?;
    stream::check_context(ctx, stream)?;
    let (spec, image) = kernel::build_hmma_small_m(warps, splits, k32);
    let module = unsafe { ctx.load_trusted_cubin(&image)? };
    let f = module.get_function(&spec.name)?;
    let mut da = ctx.alloc(apad * 2)?;
    if k == pk {
        da.copy_from(a)?;
    } else {
        let mut pad = vec![0u16; apad];
        for (src, dst) in a.chunks_exact(k).zip(pad.chunks_exact_mut(pk)) {
            dst[..k].copy_from_slice(src);
        }
        da.copy_from(&pad)?;
    }
    let mut dw = ctx.alloc(vpack.payload().len())?;
    dw.copy_from(vpack.payload())?;
    let dc = ctx.alloc(count * 4)?;
    ctx.synchronize()?;
    let (ap, wp, cp) = (da.device_ptr(), dw.device_ptr(), dc.device_ptr());
    let (m32, n32, pk32) = (m as u32, n as u32, pk as u32);
    let mut args = [
        ptr::from_ref(&ap).cast_mut().cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&cp).cast_mut().cast(),
        ptr::from_ref(&m32).cast_mut().cast(),
        ptr::from_ref(&n32).cast_mut().cast(),
        ptr::from_ref(&pk32).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
    ];
    let mut launch = || unsafe {
        if splits > 1 {
            stream::memset_d32_async(stream, cp, 0, count)?;
        }
        f.launch(
            [n32 / 32, splits, 1],
            [spec.max_threads_per_block, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )?;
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
        *us = f64::from(timer.elapsed_ms()?) * 1000.;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let mut out = vec![0.; count];
    dc.copy_to(&mut out)?;
    Ok((out, (samples[24] + samples[25]) / 2.))
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_pack::{
        fp16::{f16_to_f32, f32_to_f16},
        quantize_paired_gate_up, quantize_q4s_qpn, repack_k16_to_k32,
    };
    use voltasass_runtime::CudaDriver;
    use voltasass_verify::{error_report, gemm_f64_from_vpack};

    #[test]
    fn k32_matches_k16_and_fp64() {
        let driver = CudaDriver::load().unwrap();
        let device = driver.find_sm70_device().unwrap();
        let ctx = driver.retain_primary(device.ordinal).unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut state = 0x8745_f121u32;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i32 as f32 / i32::MAX as f32
        };

        for (width, k) in [32, 33, 128, 512]
            .into_iter()
            .flat_map(|width| [128, 256, 512, 1024].map(|k| (width, k)))
            // Exercise both tiled schedules and the four-warp small-M dispatch.
            .chain([(5120, 128), (2816, 256)])
        {
            let a: Vec<_> = (0..65 * k).map(|_| f32_to_f16(sample())).collect();
            let fp32: Vec<_> = a.iter().copied().map(f16_to_f32).collect();
            let weights: Vec<_> = (0..width * k).map(|_| sample()).collect();
            for paired in [false, true] {
                let k16 = if paired {
                    // Paired matrices have even output width. For the odd
                    // case use 33 gate/up pairs to exercise a partial N tile.
                    let pairs = if width % 2 == 0 { width / 2 } else { width };
                    let up: Vec<_> = (0..pairs * k).map(|_| sample()).collect();
                    quantize_paired_gate_up(&weights[..pairs * k], &up, pairs, k, 128)
                } else {
                    quantize_q4s_qpn(&weights, width, k, 128)
                }
                .unwrap();
                let n = k16.manifest().logical_shape[0];
                let k32 = repack_k16_to_k32(&k16).unwrap();
                let reference = gemm_f64_from_vpack(&fp32, &k16, 65);
                for m in [1, 7, 8, 9, 32, 65] {
                    let input = &a[..m * k];
                    let (baseline, _) =
                        run_w4a16_qpn_hmma_gemm(&ctx, &stream, &k16, input, m).unwrap();
                    let (actual, _) =
                        run_w4a16_qpn_k32_hmma_gemm(&ctx, &stream, &k32, input, m).unwrap();
                    assert!(
                        baseline
                            .iter()
                            .zip(&actual)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "bit mismatch M={m} N={n} K={k} paired={paired}"
                    );
                    let fp64: Vec<_> = actual.into_iter().map(f64::from).collect();
                    let err = error_report(&reference[..m * n], &fp64);
                    assert!(
                        err.non_finite_count == 0 && err.l2_rel <= 5e-4,
                        "M={m} N={n} K={k} paired={paired}: {err:?}"
                    );
                }
            }
        }
    }
}
