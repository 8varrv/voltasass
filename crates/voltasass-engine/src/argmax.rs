//! A fixed grid of warps reduces logits to `(value, smallest ID)` records.
//! A second warp reduces those records; the host only needs the final ID.
use crate::native::*;
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;

#[cfg(test)]
fn launch_test_stage(
    kernel: &voltasass_runtime::CudaFunction,
    stream: &voltasass_runtime::CudaStream,
    input: u64,
    output: u64,
    n: u32,
    grid: u32,
) -> Result<(), voltasass_runtime::RuntimeError> {
    let stride = grid * 32;
    let iterations = n.div_ceil(stride);
    unsafe {
        kernel.launch(
            [grid, 1, 1],
            [32, 1, 1],
            0,
            stream.as_raw(),
            &mut [
                std::ptr::from_ref(&input).cast_mut().cast(),
                std::ptr::from_ref(&output).cast_mut().cast(),
                std::ptr::from_ref(&n).cast_mut().cast(),
                std::ptr::from_ref(&stride).cast_mut().cast(),
                std::ptr::from_ref(&iterations).cast_mut().cast(),
            ],
        )
    }
}

#[test]
fn ties_across_tiles_and_warp_strides() -> Result<(), voltasass_runtime::RuntimeError> {
    use crate::{greedy_next_token, layer::upload};
    use voltasass_runtime::CudaDriver;
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let stream = ctx.create_stream()?;
    let load =
        |(m, bytes): (KernelManifest, Vec<u8>)| ctx.load_cubin(&bytes)?.get_function(&m.name);
    let tiles = load(image(false))?;
    let last = load(image(true))?;
    let out = ctx.alloc(8)?;
    for n in [1usize, 31, 32, 33, 151936, 151937, 248320] {
        let grid = blocks(n as u32);
        let tmp = ctx.alloc(grid as usize * 8)?;
        let mut logits = vec![f32::NAN; n];
        for pattern in 0..6 {
            match pattern {
                0 => logits.fill(f32::NAN),
                1 => logits.fill(f32::NEG_INFINITY),
                2 => {
                    logits.fill(f32::NAN);
                    logits[n - 1] = f32::NEG_INFINITY;
                }
                3 => {
                    logits.fill(-1.);
                    for i in [1, 2, 4, 32, 128, 32769, n - 1] {
                        if i < n {
                            logits[i] = if i == 1 { -0. } else { 0. };
                        }
                    }
                }
                4 => {
                    for (i, v) in logits.iter_mut().enumerate() {
                        *v = ((i.wrapping_mul(31337) ^ (i >> 4)) % 1009) as f32;
                    }
                }
                _ => {
                    logits.fill(f32::NAN);
                    logits[n - 1] = f32::INFINITY;
                }
            }
            let expected = greedy_next_token(&logits);
            for offset in [0, 1, 2, 3] {
                let mut padded = vec![f32::INFINITY; offset];
                padded.extend_from_slice(&logits);
                let src = upload(&ctx, &padded)?;
                ctx.synchronize()?;
                launch_test_stage(
                    &tiles,
                    &stream,
                    src.device_ptr() + 4 * offset as u64,
                    tmp.device_ptr(),
                    n as u32,
                    grid,
                )?;
                launch_test_stage(&last, &stream, tmp.device_ptr(), out.device_ptr(), grid, 1)?;
                stream.synchronize()?;
                let mut actual = [0u32; 2];
                out.copy_to(&mut actual)?;
                let want = expected.map_or([u32::MAX, f32::NEG_INFINITY.to_bits()], |i| {
                    [i as u32, logits[i].to_bits()]
                });
                assert_eq!(actual, want, "n={n}, pattern={pattern}, offset={offset}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "V100 latency measurement"]
fn measure_argmax_tiles() -> Result<(), voltasass_runtime::RuntimeError> {
    use voltasass_runtime::{CudaDriver, CudaTimer};
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let stream = ctx.create_stream()?;
    let (manifest, bytes) = image(false);
    let module = unsafe { ctx.load_trusted_cubin(&bytes)? };
    let kernel = module.get_function(&manifest.name)?;
    for n in [151936u32, 248320] {
        let src = crate::layer::upload(&ctx, &vec![1f32; n as usize])?;
        let grid = blocks(n);
        let dst = ctx.alloc(grid as usize * 8)?;
        ctx.synchronize()?;
        stream.begin_capture()?;
        for _ in 0..32 {
            launch_test_stage(
                &kernel,
                &stream,
                src.device_ptr(),
                dst.device_ptr(),
                n,
                grid,
            )?;
        }
        let graph = stream.end_capture()?.instantiate()?;
        graph.launch(&stream)?;
        stream.synchronize()?;
        let mut samples = [0f32; 21];
        for sample in &mut samples {
            let timer = CudaTimer::start(&stream)?;
            graph.launch(&stream)?;
            *sample = timer.elapsed_ms()? * 1000. / 32.;
        }
        samples.sort_by(f32::total_cmp);
        eprintln!("argmax tiles n={n} median {:.3} us", samples[10]);
    }
    Ok(())
}

pub(crate) fn blocks(n: u32) -> u32 {
    n.div_ceil(32).min(256)
}
// FSETP.{GT,EQ}.AND Pd,PT,Ra,Rb,Pc
fn compare(p: u8, cmp: Compare, a: u8, b: u8, pc: u8) -> Instruction {
    Instruction {
        lo: 0x720b | (a as u64) << 24 | (b as u64) << 32,
        hi: 0x00700000 | (pc as u64) << 23 | (p as u64) << 17 | (cmp as u64) << 12,
    }
}
// R6:7 best, R8:9 challenger. Ordered comparisons ignore NaNs, handle
// infinities, and compare signed zeros equal.
fn choose(c: &mut Code) {
    c.op(isetp_u32(1, Compare::Lt, 9, 7));
    c.op(compare(0, Compare::Gt, 8, 6, 7));
    c.op(compare(2, Compare::Eq, 8, 6, 1));
    for p in [0, 2] {
        c.op(mov(6, 8).pred(p, false));
        c.op(mov(7, 9).pred(p, false));
    }
}
// R3 is the scalar thread index. The vector loop visits float4 groups in
// descending order, so an ordered GE keeps the smaller index on a tie.
// Four independent accumulators expose the predicate and select latencies.
fn vector_tiles(c: &mut Code) {
    use voltasass_core::ControlCode;
    let issue = |c: &mut Code, i: Instruction, stall, write_sb, wait_mask| {
        c.0.push(
            i.control(ControlCode {
                write_sb,
                wait_mask,
                ..ControlCode::with_stall(stall)
            })
            .unwrap(),
        );
    };
    c.op(shf_r_u32_hi_imm(5, RZ, 2, 20)); // complete float4 count
    c.op(iadd_imm(22, 22, -1));
    c.op(shf_r_u32_hi_imm(22, RZ, 2, 22)); // last vector round
    c.op(imad(10, 22, 21, 3));
    c.op(mov32i(11, 16));
    c.op(mov32i(23, 4));
    for j in 0..4 {
        issue(c, mov32i(28 + j, f32::NAN.to_bits()), 1, 7, 0);
        issue(c, mov32i(32 + j, f32::NEG_INFINITY.to_bits()), 1, 7, 0);
        issue(c, mov32i(36 + j, u32::MAX), 1, 7, 0);
    }
    let top = c.0.len();
    issue(c, isetp_u32(0, Compare::Lt, 10, 5), 6, 7, 0);
    issue(c, imad_wide(24, 10, 11, 16), 8, 7, 0);
    issue(
        c,
        ldg(28, 24, Width::B128, Scope::Gpu).pred(0, false),
        1,
        0,
        0,
    );
    issue(c, imad(12, 10, 23, RZ), 1, 7, 0);
    issue(c, isetp_u32(4, Compare::Ne, 22, RZ), 1, 7, 0);
    issue(c, iadd_imm(22, 22, -1), 8, 7, 0);
    // Recompute the next group. An underflow on the final iteration is unused.
    issue(c, imad(10, 22, 21, 3), 1, 7, 0);
    for j in 0..4 {
        issue(
            c,
            compare(j, Compare::Ge, 28 + j, 32 + j, 7),
            if j == 3 { 10 } else { 1 },
            7,
            u8::from(j == 0),
        );
    }
    for j in 0..4 {
        issue(c, sel(32 + j, 28 + j, 32 + j, j, false), 1, 7, 0);
        issue(c, sel(36 + j, 12, 36 + j, j, false), 1, 7, 0);
    }
    c.op(bra((top as i64 - c.0.len() as i64 - 1) * 16).pred(4, false));

    for j in 0..4 {
        c.op(mov(8, 32 + j));
        // Keep the sentinel index for components containing only NaNs.
        c.op(mov(9, 36 + j));
        if j != 0 {
            c.op(mov32i(13, u32::MAX));
            c.op(isetp_u32(0, Compare::Ne, 9, 13));
            c.op(iadd_imm(9, 9, i32::from(j)).pred(0, false));
        }
        choose(c);
    }
    // Only the first one to three global threads load the scalar remainder.
    c.op(imad(9, 5, 23, 3));
    c.op(mov32i(13, 3));
    c.op(lop3(13, 20, 13, RZ, 0xc0));
    c.op(isetp_u32(0, Compare::Lt, 3, 13));
    c.op(imad_wide(24, 9, 23, 16));
    c.op(mov32i(8, f32::NAN.to_bits()));
    c.result(ldg(8, 24, Width::B32, Scope::Gpu).pred(0, false));
    choose(c);
}

pub(crate) fn image(final_stage: bool) -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        if final_stage {
            "argmax_f32_final"
        } else {
            "argmax_f32_tiles"
        },
        vec![
            P::ptr("input"),
            P::ptr("output"),
            P::u32("n"),
            P::u32("stride"),
            P::u32("iterations"),
        ],
    );
    if !final_stage {
        m.reg_count = 42; // R0..R39 plus two reserved registers
    }
    let mut c = Code(vec![]);
    c.params(&m, &[16, 18, 20, 21, 22]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX));
    c.op(mov32i(2, 32));
    c.op(imad(3, 1, 2, 0));
    c.op(mov32i(4, if final_stage { 8 } else { 4 }));
    c.op(mov32i(6, f32::NEG_INFINITY.to_bits()));
    c.op(mov32i(7, u32::MAX));
    let vector_end = if !final_stage {
        // Batched logits can start on a four-byte boundary when vocab is odd.
        c.op(mov32i(5, 15));
        c.op(lop3(5, 16, 5, RZ, 0xc0));
        c.op(isetp_u32(0, Compare::Ne, 5, RZ));
        let misaligned = c.0.len();
        c.op(nop());
        vector_tiles(&mut c);
        let done = c.0.len();
        c.op(nop());
        c.0[misaligned] = bra(((c.0.len() - misaligned - 1) * 16) as i64)
            .pred(0, false)
            .control(voltasass_core::ControlCode::with_stall(5))
            .unwrap();
        Some(done)
    } else {
        None
    };
    let top = c.0.len();
    c.op(imad_wide(24, 3, 4, 16));
    c.op(isetp_u32(0, Compare::Lt, 3, 20));
    c.op(mov32i(8, f32::NEG_INFINITY.to_bits()));
    c.op(mov32i(9, u32::MAX));
    c.result(
        ldg(
            8,
            24,
            if final_stage { Width::B64 } else { Width::B32 },
            Scope::Sys,
        )
        .pred(0, false),
    );
    if !final_stage {
        c.op(mov(9, 3).pred(0, false));
    }
    choose(&mut c);
    c.op(iadd3(3, 3, 21, RZ));
    c.op(iadd_imm(22, 22, -1));
    c.op(isetp_u32(0, Compare::Ne, 22, RZ));
    c.op(bra((top as i64 - c.0.len() as i64 - 1) * 16).pred(0, false));
    if let Some(done) = vector_end {
        c.0[done] = bra(((c.0.len() - done - 1) * 16) as i64)
            .control(voltasass_core::ControlCode::with_stall(5))
            .unwrap();
    }
    for delta in [16, 8, 4, 2, 1] {
        c.result(butterfly(8, 6, delta));
        c.result(butterfly(9, 7, delta));
        choose(&mut c);
    }
    c.op(isetp_u32(0, Compare::Eq, 0, RZ));
    c.op(mov32i(4, 8));
    c.op(imad_wide(24, 1, 4, 18));
    // Stage two puts the index first so copy_to(&mut [u32;1]) reads it alone.
    if final_stage {
        c.op(mov(8, 7));
        c.op(mov(9, 6));
    }
    c.store(stg(24, if final_stage { 8 } else { 6 }, Width::B64, Scope::Sys).pred(0, false));
    c.finish(m)
}
