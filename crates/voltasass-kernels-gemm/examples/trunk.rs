//! Live 27B projection tuning and FP64 verification. Run with --release.
use std::{ffi::c_void, process::Command, ptr};
use voltasass_kernels_gemm::*;
use voltasass_pack::pack_q4s_qpn;
use voltasass_runtime::{CudaDriver, CudaTimer};
use voltasass_verify::{error_report, gemm_f64_from_vpack, swiglu_f64};

fn main() {
    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    println!("Device {}", device.name);
    let (add_manifest, add_image) = voltasass_toolchain::build_vec_add_f32_cubin();
    let add_module = unsafe { ctx.load_trusted_cubin(&add_image).unwrap() };
    let add_fn = add_module.get_function(&add_manifest.name).unwrap();
    let mut state = 17790703u32;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (n, k, paired) in [
        (33usize, 129usize, false),
        (16480, 5120, false),
        (14336, 5120, false),
        (5120, 6144, false),
        (5120, 17408, false),
        (34816, 5120, true),
    ] {
        let pk = k.next_multiple_of(128);
        let codes: Vec<_> = (0..n * k).map(|_| (rand() & 15) as u8).collect();
        let scales: Vec<_> = (0..n * (pk / 128))
            .map(|_| 0x2400 + (rand() & 2047) as u16)
            .collect();
        let pack = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        drop(codes);
        let mut a: Vec<_> = (0..k)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect();
        let rows = gemm_f64_from_vpack(&a, &pack, 1);
        // Consecutive packed rows represent gate/up in the paired kernel ABI.
        let expected = if paired {
            let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|p| (p[0], p[1])).unzip();
            swiglu_f64(&gate, &up)
        } else {
            rows
        };
        a.resize(pk, 0.);
        let residual: Vec<_> = (0..expected.len())
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect();
        let mut da = ctx.alloc(pk * 4).unwrap();
        let mut dw = ctx.alloc(pack.payload().len()).unwrap();
        let mut dc = ctx.alloc(residual.len() * 4).unwrap();
        da.copy_from(&a).unwrap();
        dw.copy_from(pack.payload()).unwrap();
        let (ap, wp, cp) = (da.device_ptr(), dw.device_ptr(), dc.device_ptr());
        let (nu, ku, bytes, pku) = (
            n as u32,
            k as u32,
            pack.manifest().code_bytes as u32,
            pk as u32,
        );
        let mut args = [
            ptr::from_ref(&ap).cast_mut().cast::<c_void>(),
            ptr::from_ref(&wp).cast_mut().cast(),
            ptr::from_ref(&cp).cast_mut().cast(),
            ptr::from_ref(&nu).cast_mut().cast(),
            ptr::from_ref(&ku).cast_mut().cast(),
            ptr::from_ref(&bytes).cast_mut().cast(),
            ptr::from_ref(&pku).cast_mut().cast(),
        ];
        let mut conditioning_weights = ctx.alloc(pack.payload().len()).unwrap();
        conditioning_weights.copy_from(pack.payload()).unwrap();
        let conditioning_wp = conditioning_weights.device_ptr();
        let conditioning_output = ctx.alloc(residual.len() * 4).unwrap();
        let conditioning_ptr = conditioning_output.device_ptr();
        let mut conditioning_args = args;
        conditioning_args[1] = ptr::from_ref(&conditioning_wp).cast_mut().cast();
        conditioning_args[2] = ptr::from_ref(&conditioning_ptr).cast_mut().cast();
        let mut separate_residual = ctx.alloc(residual.len() * 4).unwrap();
        let residual_ptr = separate_residual.device_ptr();
        let mut add_args = [
            ptr::from_ref(&residual_ptr).cast_mut().cast::<c_void>(),
            ptr::from_ref(&cp).cast_mut().cast(),
            ptr::from_ref(&residual_ptr).cast_mut().cast(),
            ptr::from_ref(&nu).cast_mut().cast(),
        ];
        let mut variants = vec![];
        let (warps, sub) = if n == 5120 { (4, 2) } else { (8, 1) };
        let (baseline_m, baseline_img) = build_w4a16_subtile_cubin(warps, sub, paired);
        let baseline_grid = [nu.div_ceil(32) * sub, 1, 1];
        variants.push((
            "before".to_string(),
            baseline_m.clone(),
            baseline_img.clone(),
            baseline_grid,
            false,
        ));
        if k == 17408 {
            variants.push((
                "before+add".to_string(),
                baseline_m,
                baseline_img,
                baseline_grid,
                true,
            ));
        }
        if n == 33 || k == 17408 {
            let (m, img, cfg) = build_w4a16_qpn_gemv_add_cubin(n, k);
            variants.push(("add".into(), m, img, cfg.grid, true));
        }
        let (m, img, cfg) = select_w4a16_qpn_gemv_cubin(n, k, paired);
        variants.push(("selected".into(), m, img, cfg.grid, false));
        if n > 33 && std::env::var_os("GEMV_TRUNK_SWEEP").is_some() {
            for (w, sub) in [(4, 1), (8, 2), (2, 4), (4, 2)] {
                let (m, img) = build_w4a16_subtile_cubin(w, sub, paired);
                variants.push((
                    format!("N{}W{w}", 32 / sub),
                    m,
                    img,
                    [nu.div_ceil(32) * sub, 1, 1],
                    false,
                ));
            }
        }
        let modules: Vec<_> = variants
            .iter()
            .map(|(_, _, img, _, _)| unsafe { ctx.load_trusted_cubin(img).unwrap() })
            .collect();
        let funcs: Vec<_> = variants
            .iter()
            .zip(&modules)
            .map(|((_, m, _, _, _), module)| module.get_function(&m.name).unwrap())
            .collect();
        let mut samples = vec![Vec::new(); variants.len()];
        for round in 0..68 {
            for j in 0..variants.len() {
                let idx = (j + round) % variants.len();
                let (label, m, img, grid, add) = &variants[idx];
                if round == 0 {
                    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join(format!("trunk-{}.cubin", std::process::id()));
                    std::fs::write(&path, img).unwrap();
                    let output = Command::new("cuobjdump")
                        .args(["-elf", "-sass"])
                        .arg(&path)
                        .output()
                        .unwrap();
                    std::fs::remove_file(path).unwrap();
                    assert!(
                        output.status.success() && output.stderr.is_empty(),
                        "{label}: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    dc.copy_from(&residual).unwrap();
                    separate_residual.copy_from(&residual).unwrap();
                    ctx.synchronize().unwrap();
                }
                // Maintain a running stream before recording the start event.
                // Conditioning streams a separate allocation with identical weights.
                if round != 0 {
                    for _ in 0..8 {
                        unsafe {
                            funcs[0]
                                .launch(
                                    baseline_grid,
                                    [warps * 32, 1, 1],
                                    0,
                                    stream.as_raw(),
                                    &mut conditioning_args,
                                )
                                .unwrap()
                        };
                    }
                }
                let timer = CudaTimer::start(&stream).unwrap();
                {
                    // All seven ABI values and the initialized device buffers outlive the stop event.
                    unsafe {
                        funcs[idx]
                            .launch(
                                *grid,
                                [m.max_threads_per_block, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut args,
                            )
                            .unwrap()
                    };
                    if label == "before+add" {
                        unsafe {
                            add_fn
                                .launch(
                                    [nu.div_ceil(128), 1, 1],
                                    [128, 1, 1],
                                    0,
                                    stream.as_raw(),
                                    &mut add_args,
                                )
                                .unwrap()
                        };
                    }
                }
                let us = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
                if round >= 5 {
                    samples[idx].push(us);
                }
                if round == 0 {
                    let mut out = vec![0f32; expected.len()];
                    if label == "before+add" {
                        separate_residual.copy_to(&mut out).unwrap();
                    } else {
                        dc.copy_to(&mut out).unwrap();
                    }
                    let reference: Vec<_> = expected
                        .iter()
                        .zip(&residual)
                        .map(|(x, r)| if *add { x + f64::from(*r) } else { *x })
                        .collect();
                    let report = error_report(
                        &reference,
                        &out.into_iter().map(f64::from).collect::<Vec<_>>(),
                    );
                    println!(
                        "{n}x{k} {label} L2 {:.10e} nonfinite {}",
                        report.l2_rel, report.non_finite_count
                    );
                    assert!(report.non_finite_count == 0 && report.l2_rel <= 5e-4);
                }
            }
        }
        for ((label, _, _, _, _), mut times) in variants.into_iter().zip(samples) {
            times.sort_unstable_by(f64::total_cmp);
            let us = times[times.len() / 2];
            println!(
                "{n}x{k} {label} {us:.6} us {:.3} GB/s",
                pack.payload().len() as f64 / (us * 1000.)
            );
        }
    }
}
