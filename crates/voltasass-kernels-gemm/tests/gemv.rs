use voltasass_kernels_gemm::*;
use voltasass_pack::pack_q4s_qpn;
use voltasass_runtime::CudaDriver;
use voltasass_verify::{error_report, gemm_f64_from_vpack};

#[test]
fn native_disassembly() {
    disassemble(build_w4a16_qpn_gemv_cubin().1, false);
    for w in [4, 8, 16] {
        for u in [2, 4, 8] {
            disassemble(build_w4a16_splitk_cubin(w, u).1, true);
        }
    }
    for s in [2, 4, 8] {
        for w in [1, 2, 4, 8, 16] {
            check_native(
                build_w4a16_intercta_cubin(w, s).1,
                &["SR_CTAID.Y", "FFMA", "STG.E"],
            );
        }
        for paired in [false, true] {
            let ops = if paired {
                &["LDG.E.64", "MUFU.EX2", "MUFU.RCP"][..]
            } else {
                &["LDG.E", "FADD", "STG.E"]
            };
            check_native(build_w4a16_splitk_merge_f32(s, paired).1, ops);
        }
    }
    check_native(
        build_w4a16_qpn_paired_swiglu_cubin().1,
        &["SHFL.BFLY", "MUFU.EX2", "MUFU.RCP"],
    );
    check_native(
        build_w4a16_qpn_paired_swiglu_n16_cubin().1,
        &["LDG.E.EF.64.GPU", "SHFL.BFLY", "MUFU.EX2", "MUFU.RCP"],
    );
    let cfg = w4a16_qpn_paired_swiglu_n16_launch_config(24576);
    assert_eq!(cfg.grid, [1536, 1, 1]);
    assert_eq!(cfg.block, [128, 1, 1]);
    check_native(
        build_w4a16_atomic_splitk_cubin(4, 5, 1).1,
        &["SR_CTAID.Y", "FFMA", "RED.E.ADD.F32.FTZ.RN"],
    );
    let (_, img, sel_cfg) = select_w4a16_qpn_gemv_cubin(4096, 12288, false);
    assert_eq!(sel_cfg.grid, [256, 1, 1]);
    assert_eq!(sel_cfg.block, [128, 1, 1]);
    check_native(img, &["LDG.E.EF.64.GPU", "SHFL.BFLY", "STG.E"]);
}

fn check_native(cubin: Vec<u8>, ops: &[&str]) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("wave5-{}.cubin", std::process::id()));
    std::fs::write(&path, cubin).unwrap();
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
    let sass = String::from_utf8_lossy(&out.stdout);
    for op in ops {
        assert!(sass.contains(op), "missing {op}");
    }
}

fn disassemble(cubin: Vec<u8>, split: bool) {
    // Executable ELF section, located by SHF_EXECINSTR.
    let word = |i| u64::from_le_bytes(cubin[i..i + 8].try_into().unwrap()) as usize;
    let sh = (word(40)..cubin.len() - 64)
        .step_by(64)
        .find(|i| word(i + 8) & 4 != 0)
        .unwrap();
    let start = word(sh + 24);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("test-disasm-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let image = dir.join("gemv.cubin");
    let text = dir.join("gemv.bin");
    std::fs::write(&image, &cubin).unwrap();
    std::fs::write(&text, &cubin[start..start + word(sh + 32)]).unwrap();
    for (tool, args, path) in [
        ("nvdisasm", &["-b", "SM70"][..], text),
        ("cuobjdump", &["-elf", "-sass"][..], image),
    ] {
        let out = std::process::Command::new(tool)
            .args(args)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "{tool}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let sass = String::from_utf8_lossy(&out.stdout);
        for op in [
            "LDG.E.64",
            "LDG.E.U16",
            "HADD2.F32",
            "SHF.R.U32.HI",
            "FFMA",
            "LDG.E.128",
        ] {
            assert!(sass.contains(op), "{tool}: missing {op}");
        }
        if tool == "nvdisasm" && split {
            for form in [
                "STS [R38], R41",
                "LDS R49, [R38+0x80]",
                "BAR.SYNC",
                "HADD2.F32 R56, R48.H1_H1, -R88.H0_H0",
                "HADD2.F32 R48, R48.H0_H0, -R88.H0_H0",
                "LDG.E.64.GPU R34, [R14+0x100]",
            ] {
                assert!(sass.contains(form), "missing {form}");
            }
        }
        if tool == "nvdisasm" && !split {
            for form in [
                "LDG.E.64.GPU R46, [R14+0x700]",
                "LDG.E.U16.GPU R28, [R16]",
                "HADD2.F32 R29, R28.H0_H0, -RZ.H0_H0",
                "SHF.R.U32.HI R30, RZ, 0x10, R32",
                "@P0 LDG.E.GPU R111, [R12+0x1fc]",
            ] {
                assert!(sass.contains(form), "missing {form}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn live_gate_b_and_p2() {
    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    println!("Device: {}", device.name);
    let mut state = 0x9e3779b9u32;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut shapes = vec![
        (33usize, 129usize),
        (128, 256),
        (512, 1024),
        (4096, 4096),
        (6144, 4096),
        (4096, 12288),
    ];
    if std::env::var_os("GEMV_LM_HEAD").is_some() {
        shapes.push((151936, 4096));
    }
    for (n, k) in shapes {
        let codes = (0..n * k)
            .map(|_| (random() & 15) as u8)
            .collect::<Vec<_>>();
        let scales = (0..n * k.div_ceil(128))
            .map(|_| 0x2000 + (random() & 0xfff) as u16)
            .collect::<Vec<_>>();
        let v = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        drop(codes);
        let a = (0..k)
            .map(|_| random() as i32 as f32 / i32::MAX as f32)
            .collect::<Vec<_>>();
        let (actual, us) = run_w4a16_qpn_gemv(&ctx, &stream, &v, &a).unwrap();
        let expected = gemm_f64_from_vpack(&a, &v, 1);
        let report = error_report(
            &expected,
            &actual.iter().copied().map(f64::from).collect::<Vec<_>>(),
        );
        let gb_s = (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.);
        println!("{n}x{k}: {report:?}; median {us:.6} us, weight {gb_s:.6} GB/s");
        assert!(us > 0. && report.non_finite_count == 0 && report.l2_rel <= 5e-4);
        if matches!(n, 33 | 4096 | 6144) {
            let sweep = std::env::var_os("GEMV_INTERCTA_SWEEP").is_some();
            for &w in if sweep {
                &[1, 2, 4, 8, 16][..]
            } else {
                &[4][..]
            } {
                for s in [2, 4, 8] {
                    let (c, us) = run_w4a16_intercta(&ctx, &stream, &v, &a, w, s).unwrap();
                    if (n, k, w, s) == (4096, 4096, 4, 4) {
                        let (repeat, _) = run_w4a16_intercta(&ctx, &stream, &v, &a, w, s).unwrap();
                        assert!(c
                            .iter()
                            .zip(repeat)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                    let err =
                        error_report(&expected, &c.into_iter().map(f64::from).collect::<Vec<_>>());
                    println!(
                        "inter {n}x{k} W{w} S{s}: {us:.6} us {:.6} GB/s L2 {:.12e} nonfinite {}",
                        (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.),
                        err.l2_rel,
                        err.non_finite_count
                    );
                    assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
                }
            }
        }
        if std::env::var_os("GEMV_BASELINE").is_some() {
            let (c, us) = run_w4a16_qpn_gemv_legacy(&ctx, &stream, &v, &a).unwrap();
            let err = error_report(&expected, &c.into_iter().map(f64::from).collect::<Vec<_>>());
            assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
            println!(
                "legacy {n}x{k}: L2 {:.12e}, {us:.6} us, {:.6} GB/s",
                err.l2_rel,
                (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.)
            );
        }
        if n >= 4096 && std::env::var_os("GEMV_OPT_SWEEP").is_some() {
            for sub_k in [1, 2, 4] {
                for w in [2, 4, 8, 16] {
                    let (c, us) = run_w4a16_subtile(&ctx, &stream, &v, &a, w, sub_k).unwrap();
                    let err =
                        error_report(&expected, &c.into_iter().map(f64::from).collect::<Vec<_>>());
                    assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
                    println!(
                        "subtile {n}x{k} N{} W{w}: {us:.3} us, {:.2} GB/s",
                        32 / sub_k,
                        (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.)
                    );
                }
            }
            for sub_k in [1, 2] {
                for splits in [2, 3, 4, 5] {
                    for w in [2, 4, 8] {
                        let (c, us) =
                            run_w4a16_atomic_splitk(&ctx, &stream, &v, &a, w, splits, sub_k)
                                .unwrap();
                        let err = error_report(
                            &expected,
                            &c.into_iter().map(f64::from).collect::<Vec<_>>(),
                        );
                        assert!(
                            err.non_finite_count == 0 && err.l2_rel <= 5e-4,
                            "atomic {n}x{k} N{} W{w} S{splits}: {err:?}",
                            32 / sub_k
                        );
                        println!(
                            "atomic {n}x{k} N{} W{w} S{splits}: {us:.3} us, {:.2} GB/s",
                            32 / sub_k,
                            (v.manifest().code_bytes + v.manifest().scale_bytes) as f64
                                / (us * 1000.)
                        );
                    }
                }
            }
        }
        if n >= 4096 && std::env::var_os("GEMV_SWEEP").is_some() {
            for w in [4, 8, 16] {
                for u in [2, 4, 8] {
                    let (c, us) = run_w4a16_splitk(&ctx, &stream, &v, &a, w, u).unwrap();
                    let err =
                        error_report(&expected, &c.into_iter().map(f64::from).collect::<Vec<_>>());
                    assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
                    println!(
                        "sweep {n}x{k} S{w} U{u}: {us:.6} us, {:.6} GB/s",
                        (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.)
                    );
                }
            }
        }
    }
    // A nearly full cold group exercises all eight predicated K16 panels.
    // Min subnormal and max finite FP16 scales must both survive conversion.
    let n = 35;
    let k = 127;
    let codes = (0..n * k).map(|i| (i % 16) as u8).collect::<Vec<_>>();
    let scales = (0..n)
        .map(|r| if r % 2 == 0 { 1 } else { 0x7bff })
        .collect::<Vec<_>>();
    let v = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
    for p in [0, 15, 16, 32, 112, 126] {
        let mut a = vec![0.; k];
        a[p] = 1.;
        let (c, _) = run_w4a16_qpn_gemv(&ctx, &stream, &v, &a).unwrap();
        for (row, value) in c.into_iter().enumerate() {
            assert_eq!(
                f64::from(value),
                v.weight_f64(row, p),
                "one-hot row={row} k={p}"
            );
        }
    }
    let a = vec![1.; k];
    let (c, _) = run_w4a16_qpn_gemv(&ctx, &stream, &v, &a).unwrap();
    assert_eq!(
        c.iter().copied().map(f64::from).collect::<Vec<_>>(),
        gemm_f64_from_vpack(&a, &v, 1)
    );
    // Same live test/stream so concurrently running tests cannot distort GPU timings.
    for (i, k) in [(17, 129), (64, 128), (12288, 4096)] {
        let mut fp = || random() as i32 as f32 / i32::MAX as f32;
        let gate: Vec<_> = (0..i * k).map(|_| fp() * 0.125).collect();
        let up: Vec<_> = (0..i * k).map(|_| fp() * 0.125).collect();
        let v = voltasass_pack::quantize_paired_gate_up(&gate, &up, i, k, 128).unwrap();
        drop((gate, up));
        let a: Vec<_> = (0..k).map(|_| fp()).collect();
        let rows = gemm_f64_from_vpack(&a, &v, 1);
        let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|r| (r[0], r[1])).unzip();
        let expected = voltasass_verify::swiglu_f64(&gate, &up);
        for (w, s) in [(8, 1), (4, 2), (4, 4), (4, 8)] {
            let (c, us) = if s == 1 {
                run_w4a16_qpn_paired_swiglu(&ctx, &stream, &v, &a)
            } else {
                run_w4a16_paired_intercta(&ctx, &stream, &v, &a, w, s)
            }
            .unwrap();
            assert_eq!(c.len(), i);
            let err = error_report(&expected, &c.into_iter().map(f64::from).collect::<Vec<_>>());
            println!(
                "paired I{i} K{k} W{w} S{s}: {us:.6} us {:.6} GB/s L2 {:.12e} nonfinite {}",
                (v.manifest().code_bytes + v.manifest().scale_bytes) as f64 / (us * 1000.),
                err.l2_rel,
                err.non_finite_count
            );
            assert!(err.non_finite_count == 0 && err.l2_rel <= 5e-4);
        }
    }
}
