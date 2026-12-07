use voltasass_kernels_gemm::{
    build_w4a16_qpn_hmma_gemm_cubin, run_w4a16_qpn_hmma_gemm, run_w4a16_qpn_hmma_small_m,
};
use voltasass_pack::{
    fp16::{f16_to_f32, f32_to_f16},
    pack_q4s_qpn,
};
use voltasass_runtime::CudaDriver;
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
