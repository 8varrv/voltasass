use voltasass_kernels_gemm::{
    build_w4a16_qpn_hmma_gemm_cubin, build_w4a16_qpn_k32_hmma_compensated_cubin,
    build_w4a16_qpn_k32_hmma_cubin, build_w4a16_qpn_k32_hmma_small_m_compensated_cubin,
    run_w4a16_qpn_hmma_gemm, run_w4a16_qpn_hmma_small_m, run_w4a16_qpn_k32_hmma_small_m,
    run_w4a16_qpn_k32_multivec,
};
use voltasass_pack::{
    fp16::{f16_to_f32, f32_to_f16},
    pack_q4s_qpn, repack_k16_to_k32,
};
use voltasass_runtime::{CudaDriver, CudaTimer};
use voltasass_verify::{error_report, gemm_f64_from_vpack};

#[test]
fn native_hmma_disassembly() {
    let (_, image) = build_w4a16_qpn_hmma_gemm_cubin();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("wave7-{}.cubin", std::process::id()));
    std::fs::write(&path, image).unwrap();
    let out = std::process::Command::new("cuobjdump")
        .args(["-elf", "-sass"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    for op in [
        "LDG.E.64",
        "LDG.E.U16",
        "HMUL2",
        "STS.128",
        "BAR.SYNC",
        "LDS.128",
    ] {
        assert!(text.contains(op), "{op}");
    }
    for s in 0..4 {
        assert!(text.contains(&format!("HMMA.884.F32.F32.STEP{s}")));
    }
    assert!(!text.contains("SHFL"));
}

#[test]
fn live_hmma_r04_and_qwen() {
    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    println!("HMMA: {}", device.name);
    let mut state = 0x9e3779b9u32;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (n, k) in [
        (33usize, 129usize),
        (35, 257), // two G128s plus a single-panel cleanup
        (512, 1024),
        (6144, 4096),
        (4096, 4096),
        (4096, 12288),
    ] {
        let codes = (0..n * k)
            .map(|_| (random() & 15) as u8)
            .collect::<Vec<_>>();
        let scales = (0..n * k.div_ceil(128))
            .map(|_| 0x2000 + (random() & 0xfff) as u16)
            .collect::<Vec<_>>();
        let v = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        let a = (0..129 * k)
            .map(|_| f32_to_f16(random() as i32 as f32 / i32::MAX as f32))
            .collect::<Vec<_>>();
        // Each smaller input is a prefix of the M=129 case. Compute each
        // independent reference row once, distributing contiguous rows.
        let expected = {
            let fp32 = a.iter().copied().map(f16_to_f32).collect::<Vec<_>>();
            std::thread::scope(|s| {
                let jobs = fp32
                    .chunks(8 * k)
                    .map(|rows| s.spawn(|| gemm_f64_from_vpack(rows, &v, rows.len() / k)))
                    .collect::<Vec<_>>();
                jobs.into_iter()
                    .flat_map(|j| j.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let ms = &[1, 2, 4, 5, 6, 8, 9, 16, 17, 31, 32, 33, 64, 128, 129];
        for &m in ms {
            let (c, us) = run_w4a16_qpn_hmma_gemm(&ctx, &stream, &v, &a[..m * k], m).unwrap();
            let gb = (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1e3);
            let tf = 2. * (m * n * k) as f64 / (us * 1e6);
            println!("HMMA {n}x{k} M={m}: {us:.3} us {gb:.3} GB/s {tf:.4} TFLOPS");
            assert!(us > 0. && c.iter().all(|v| v.is_finite()));
            let err = error_report(
                &expected[..m * n],
                &c.into_iter().map(f64::from).collect::<Vec<_>>(),
            );
            println!("L2={:.8e}, nonfinite={}", err.l2_rel, err.non_finite_count);
            assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
        }
        if n >= 4096 && std::env::var_os("HMMA_SMALL_SWEEP").is_some() {
            for &m in &[2usize, 4, 5, 6, 8] {
                for &(w, s) in &[
                    (4u16, 1u32),
                    (8, 1),
                    (16, 1),
                    (4, 2),
                    (8, 2),
                    (4, 3),
                    (4, 4),
                    (4, 5),
                ] {
                    let (c, us) =
                        run_w4a16_qpn_hmma_small_m(&ctx, &stream, &v, &a[..m * k], m, w, s)
                            .unwrap();
                    let err = error_report(
                        &expected[..m * n],
                        &c.into_iter().map(f64::from).collect::<Vec<_>>(),
                    );
                    assert!(
                        err.non_finite_count == 0 && err.l2_rel <= 5e-4,
                        "small_m {n}x{k} M={m} W{w} S{s}: {err:?}"
                    );
                    let gb =
                        (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1e3);
                    println!(
                        "small_m {n}x{k} M={m} W{w} S{s}: {us:.3} us {gb:.2} GB/s L2={:.2e}",
                        err.l2_rel
                    );
                }
            }
        }
    }
}

#[test]
#[ignore]
fn bench_small_m_k32_shapes_v100() {
    use std::{ffi::c_void, ptr};

    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (old_spec, old_img) = build_w4a16_qpn_k32_hmma_cubin();
    let old_mod = unsafe { ctx.load_trusted_cubin(&old_img).unwrap() };
    let old_fn = old_mod.get_function(&old_spec.name).unwrap();

    let (comp_spec, comp_img) = build_w4a16_qpn_k32_hmma_compensated_cubin();
    let comp_mod = unsafe { ctx.load_trusted_cubin(&comp_img).unwrap() };
    let comp_fn = comp_mod.get_function(&comp_spec.name).unwrap();

    let shapes: &[(&str, usize, usize, &[usize])] = &[
        // Qwen3-8B
        ("8B-qkv", 6144, 4096, &[3, 5, 8]),
        ("8B-gu", 24576, 4096, &[3, 5, 8]),
        ("8B-down", 4096, 12288, &[3, 5, 8]),
        // Qwen3.8-27B
        ("27B-gdn", 16480, 5120, &[3, 5, 8]),
        ("27B-qkv", 14336, 5120, &[3, 5, 8]),
        ("27B-gu", 34816, 5120, &[3, 5, 8]),
        ("27B-out", 5120, 6144, &[3, 5, 8]),
        ("27B-down", 5120, 17408, &[3, 5, 8]),
        ("27B-lmhead", 248320, 5120, &[3, 5, 8]),
        // Qwen4-35B-A3B
        ("35B-qkvg", 12288, 2048, &[2, 3, 4, 5, 8]),
        ("35B-out", 2048, 4096, &[2, 3, 4, 5, 8]),
        ("35B-lmhead", 248320, 2048, &[2, 3, 4, 5, 8]),
    ];

    println!(
        "{:<11} {:>6}x{:<5} {:>2} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} | {:>6} {:>9}",
        "Shape",
        "N",
        "K",
        "M",
        "OLD_HMMA",
        "COMP_HM",
        "MULTIVEC",
        "SM_W4S1",
        "SM_W8S1",
        "SM_W4S2",
        "Best",
        "L2_vs_OLD"
    );

    let mut state = 0x1234_5678u32;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };

    for &(label, n, k, ms) in shapes {
        let codes: Vec<u8> = (0..n * k).map(|_| (rnd() & 15) as u8).collect();
        let scales: Vec<u16> = (0..n * k.div_ceil(128))
            .map(|_| 0x2000 + (rnd() & 0xfff) as u16)
            .collect();
        let k16 = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        let k32 = repack_k16_to_k32(&k16).unwrap();
        let pk = k32.manifest().physical_shape[1];
        let bytes = k32.manifest().code_bytes as u32;

        let a_f32: Vec<f32> = (0..8 * k)
            .map(|_| rnd() as i32 as f32 / i32::MAX as f32)
            .collect();
        let a_f16: Vec<u16> = a_f32.iter().copied().map(f32_to_f16).collect();
        let a_comp: Vec<u16> = a_f16.iter().copied().chain(a_f16.iter().copied()).collect();

        let mut dw = ctx.alloc(k32.payload().len()).unwrap();
        dw.copy_from(k32.payload()).unwrap();
        let mut da = ctx.alloc(8 * pk * 2).unwrap();
        da.copy_from(&a_f16).unwrap();
        let mut da_comp = ctx.alloc(16 * pk * 2).unwrap();
        da_comp.copy_from(&a_comp).unwrap();
        let dc = ctx.alloc(8 * n * 4).unwrap();
        ctx.synchronize().unwrap();

        for &m in ms {
            let (ap, acp, wp, cp) = (
                da.device_ptr(),
                da_comp.device_ptr(),
                dw.device_ptr(),
                dc.device_ptr(),
            );
            let (m32, n32, pk32) = (m as u32, n as u32, pk as u32);
            let time_fn = |f: &voltasass_runtime::CudaFunction, a_ptr: u64| -> (Vec<f32>, f64) {
                let mut args = [
                    ptr::from_ref(&a_ptr).cast_mut().cast::<c_void>(),
                    ptr::from_ref(&wp).cast_mut().cast(),
                    ptr::from_ref(&cp).cast_mut().cast(),
                    ptr::from_ref(&m32).cast_mut().cast(),
                    ptr::from_ref(&n32).cast_mut().cast(),
                    ptr::from_ref(&pk32).cast_mut().cast(),
                    ptr::from_ref(&bytes).cast_mut().cast(),
                ];
                for _ in 0..5 {
                    unsafe {
                        f.launch([n32 / 32, 1, 1], [256, 1, 1], 0, stream.as_raw(), &mut args)
                            .unwrap();
                    }
                }
                stream.synchronize().unwrap();
                let mut samples = [0.0f64; 30];
                for s in &mut samples {
                    let t = CudaTimer::start(&stream).unwrap();
                    unsafe {
                        f.launch([n32 / 32, 1, 1], [256, 1, 1], 0, stream.as_raw(), &mut args)
                            .unwrap();
                    }
                    *s = f64::from(t.elapsed_ms().unwrap()) * 1000.0;
                }
                samples.sort_unstable_by(f64::total_cmp);
                let mut out = vec![0.0f32; m * n];
                dc.copy_to(&mut out).unwrap();
                (out, (samples[14] + samples[15]) * 0.5)
            };

            let (old_out, old_us) = time_fn(&old_fn, ap);
            let (_, comp_us) = time_fn(&comp_fn, acp);
            let (_, mv_us) =
                run_w4a16_qpn_k32_multivec(&ctx, &stream, &k32, &a_f32[..m * k], m).unwrap();
            let (sm_w4s1_out, sm_w4s1_us) =
                run_w4a16_qpn_k32_hmma_small_m(&ctx, &stream, &k32, &a_f16[..m * k], m, 4, 1)
                    .unwrap();
            let (_, sm_w8s1_us) =
                run_w4a16_qpn_k32_hmma_small_m(&ctx, &stream, &k32, &a_f16[..m * k], m, 8, 1)
                    .unwrap();
            let (_, sm_w4s2_us) =
                run_w4a16_qpn_k32_hmma_small_m(&ctx, &stream, &k32, &a_f16[..m * k], m, 4, 2)
                    .unwrap();

            let ref_f64: Vec<f64> = old_out.iter().map(|&v| f64::from(v)).collect();
            let act_f64: Vec<f64> = sm_w4s1_out.iter().map(|&v| f64::from(v)).collect();
            let err = error_report(&ref_f64, &act_f64);
            assert!(
                err.non_finite_count == 0 && err.l2_rel <= 5e-4,
                "{label} M={m}: {err:?}"
            );

            let best_sm = sm_w4s1_us.min(sm_w8s1_us).min(sm_w4s2_us);
            let best_tag = if sm_w4s1_us == best_sm {
                "W4S1"
            } else if sm_w8s1_us == best_sm {
                "W8S1"
            } else {
                "W4S2"
            };
            println!(
                "{:<11} {:>6}x{:<5} {:>2} | {:>8.1} {:>8.1} {:>8.1} | {:>8.1} {:>8.1} {:>8.1} | {:>6} {:>9.2e}",
                label,
                n,
                k,
                m,
                old_us,
                comp_us,
                mv_us,
                sm_w4s1_us,
                sm_w8s1_us,
                sm_w4s2_us,
                best_tag,
                err.l2_rel
            );
        }
    }
}

#[test]
#[ignore]
fn bench_small_m_k32_comp_qwen4_v100() {
    use std::{ffi::c_void, ptr};

    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (comp_spec, comp_img) = build_w4a16_qpn_k32_hmma_compensated_cubin();
    let comp_mod = unsafe { ctx.load_trusted_cubin(&comp_img).unwrap() };
    let comp_fn = comp_mod.get_function(&comp_spec.name).unwrap();

    let (smc4_spec, smc4_img) = build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(4);
    let smc4_mod = unsafe { ctx.load_trusted_cubin(&smc4_img).unwrap() };
    let smc4_fn = smc4_mod.get_function(&smc4_spec.name).unwrap();

    let (smc8_spec, smc8_img) = build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(8);
    let smc8_mod = unsafe { ctx.load_trusted_cubin(&smc8_img).unwrap() };
    let smc8_fn = smc8_mod.get_function(&smc8_spec.name).unwrap();

    let shapes: &[(&str, usize, usize)] = &[
        ("35B-qkvg", 12288, 2048),
        ("35B-out", 2048, 4096),
        ("35B-attnq", 4096, 2048),
        ("35B-lmhead", 248320, 2048),
    ];

    println!(
        "{:<11} {:>6}x{:<5} {:>2} | {:>8} {:>8} | {:>8} {:>8} | {:>9}",
        "Shape", "N", "K", "M", "COMP_HM", "MULTIVEC", "SMC_W4", "SMC_W8", "L2_vs_COMP"
    );

    let mut state = 0x51a7_3311u32;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };

    for &(label, n, k) in shapes {
        let codes: Vec<u8> = (0..n * k).map(|_| (rnd() & 15) as u8).collect();
        let scales: Vec<u16> = (0..n * k.div_ceil(128))
            .map(|_| 0x2000 + (rnd() & 0xfff) as u16)
            .collect();
        let k16 = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        let k32 = repack_k16_to_k32(&k16).unwrap();
        let pk = k32.manifest().physical_shape[1];
        let bytes = k32.manifest().code_bytes as u32;

        let a_f32: Vec<f32> = (0..8 * k)
            .map(|_| rnd() as i32 as f32 / i32::MAX as f32)
            .collect();

        let mut dw = ctx.alloc(k32.payload().len()).unwrap();
        dw.copy_from(k32.payload()).unwrap();
        let dc = ctx.alloc(8 * n * 4).unwrap();
        ctx.synchronize().unwrap();

        for m in [2usize, 3, 4, 5, 8] {
            let mut a_hi = Vec::with_capacity(m * k);
            let mut a_lo = Vec::with_capacity(m * k);
            for &v in &a_f32[..m * k] {
                let hi = f32_to_f16(v);
                let lo = f32_to_f16(v - f16_to_f32(hi));
                a_hi.push(hi);
                a_lo.push(lo);
            }
            let a_comp: Vec<u16> = a_hi.into_iter().chain(a_lo).collect();
            let mut da_comp = ctx.alloc(a_comp.len() * 2).unwrap();
            da_comp.copy_from(&a_comp).unwrap();
            ctx.synchronize().unwrap();

            let (acp, wp, cp) = (da_comp.device_ptr(), dw.device_ptr(), dc.device_ptr());
            let (m32, n32, pk32) = (m as u32, n as u32, pk as u32);
            let time_fn = |f: &voltasass_runtime::CudaFunction, block: u32| -> (Vec<f32>, f64) {
                let mut args = [
                    ptr::from_ref(&acp).cast_mut().cast::<c_void>(),
                    ptr::from_ref(&wp).cast_mut().cast(),
                    ptr::from_ref(&cp).cast_mut().cast(),
                    ptr::from_ref(&m32).cast_mut().cast(),
                    ptr::from_ref(&n32).cast_mut().cast(),
                    ptr::from_ref(&pk32).cast_mut().cast(),
                    ptr::from_ref(&bytes).cast_mut().cast(),
                ];
                for _ in 0..5 {
                    unsafe {
                        f.launch([n32 / 32, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args)
                            .unwrap();
                    }
                }
                stream.synchronize().unwrap();
                let mut samples = [0.0f64; 30];
                for s in &mut samples {
                    let t = CudaTimer::start(&stream).unwrap();
                    unsafe {
                        f.launch([n32 / 32, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args)
                            .unwrap();
                    }
                    *s = f64::from(t.elapsed_ms().unwrap()) * 1000.0;
                }
                samples.sort_unstable_by(f64::total_cmp);
                let mut out = vec![0.0f32; m * n];
                dc.copy_to(&mut out).unwrap();
                (out, (samples[14] + samples[15]) * 0.5)
            };

            let (comp_out, comp_us) = time_fn(&comp_fn, 256);
            let (_, mv_us) =
                run_w4a16_qpn_k32_multivec(&ctx, &stream, &k32, &a_f32[..m * k], m).unwrap();
            let (smc4_out, smc4_us) = time_fn(&smc4_fn, 128);
            let (smc8_out, smc8_us) = time_fn(&smc8_fn, 256);

            let ref_f64: Vec<f64> = comp_out.iter().map(|&v| f64::from(v)).collect();
            let act4_f64: Vec<f64> = smc4_out.iter().map(|&v| f64::from(v)).collect();
            let act8_f64: Vec<f64> = smc8_out.iter().map(|&v| f64::from(v)).collect();
            let err4 = error_report(&ref_f64, &act4_f64);
            let err8 = error_report(&ref_f64, &act8_f64);
            assert!(
                err4.non_finite_count == 0 && err4.l2_rel <= 1e-5,
                "{label} W4 M={m}: {err4:?}"
            );
            assert!(
                err8.non_finite_count == 0 && err8.l2_rel <= 1e-5,
                "{label} W8 M={m}: {err8:?}"
            );
            println!(
                "{:<11} {:>6}x{:<5} {:>2} | {:>8.1} {:>8.1} | {:>8.1} {:>8.1} | {:>9.2e}",
                label, n, k, m, comp_us, mv_us, smc4_us, smc8_us, err8.l2_rel
            );
        }
    }
}
