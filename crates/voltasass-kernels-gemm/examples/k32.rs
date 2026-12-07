//! CUDA-event K16/K32 comparison on a live SM70, including FP64 and ELF/SASS checks.
use std::{ffi::c_void, process::Command, ptr};
use voltasass_kernels_gemm::*;
use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::{CudaDriver, CudaTimer};
use voltasass_verify::{error_report, gemm_f64_from_vpack, swiglu_f64};

fn disassemble(image: &[u8], sub: u32) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("k32-{}.cubin", std::process::id()));
    std::fs::write(&path, image).unwrap();
    let out = Command::new("cuobjdump")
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
    for (bank, offset) in [(32, ""), (72, "+0x200"), (32, "+0x400"), (72, "+0x600")] {
        let hint = if sub == 2 { "EF." } else { "" };
        assert!(sass.contains(&format!("LDG.E.{hint}128.GPU R{bank}, [R14{offset}]")));
    }
    assert!(sass.contains("LDG.E.128.CONSTANT"));
}

fn main() {
    use K32Output::*;
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    println!("Device {}", dev.name);
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let mut state = 17790703u32;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (n, k, mode) in [
        (33usize, 129usize, Store),
        (16480, 5120, Store),
        (14336, 5120, Store),
        (5120, 6144, Store),
        (5120, 17408, Residual),
        (34816, 5120, Paired),
        (248320, 5120, Store),
    ] {
        let pk = k.next_multiple_of(128);
        let codes: Vec<_> = (0..n * k).map(|_| (rand() & 15) as u8).collect();
        let scales: Vec<_> = (0..n * (pk / 128))
            .map(|_| 0x2400 + (rand() & 2047) as u16)
            .collect();
        let v = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        drop(codes);
        let mut a: Vec<_> = (0..k)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect();
        let rows = gemm_f64_from_vpack(&a, &v, 1);
        let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|p| (p[0], p[1])).unzip();
        let paired = swiglu_f64(&gate, &up);
        let residual: Vec<_> = (0..=n)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect();
        let added: Vec<_> = rows
            .iter()
            .zip(&residual)
            .map(|(r, s)| r + f64::from(*s))
            .collect();
        let bytes = v.payload().len();
        let mut w16 = ctx.alloc(bytes).unwrap();
        w16.copy_from(v.payload()).unwrap();
        let mut conditioning = ctx.alloc(bytes).unwrap();
        conditioning.copy_from(v.payload()).unwrap();
        let mut w32 = ctx.alloc(bytes).unwrap();
        w32.copy_from(repack_k16_to_k32(&v).unwrap().payload())
            .unwrap();
        let code_bytes = v.manifest().code_bytes as u32;
        drop(v);
        a.resize(pk, 0.);
        let mut da = ctx.alloc(pk * 4).unwrap();
        da.copy_from(&a).unwrap();
        let mut dc = ctx.alloc(residual.len() * 4).unwrap();
        let mut scratch = ctx.alloc(residual.len() * 4).unwrap();
        scratch.copy_from(&residual).unwrap();
        let (ap, cp, wp16, wp32, other, scratchptr) = (
            da.device_ptr(),
            dc.device_ptr(),
            w16.device_ptr(),
            w32.device_ptr(),
            conditioning.device_ptr(),
            scratch.device_ptr(),
        );
        let (nu, ku, pku) = (n as u32, k as u32, pk as u32);
        let args = [
            ptr::from_ref(&ap).cast_mut().cast::<c_void>(),
            ptr::from_ref(&wp16).cast_mut().cast(),
            ptr::from_ref(&cp).cast_mut().cast(),
            ptr::from_ref(&nu).cast_mut().cast(),
            ptr::from_ref(&ku).cast_mut().cast(),
            ptr::from_ref(&code_bytes).cast_mut().cast(),
            ptr::from_ref(&pku).cast_mut().cast(),
        ];
        let mut cold = args;
        cold[1] = ptr::from_ref(&other).cast_mut().cast();
        cold[2] = ptr::from_ref(&scratchptr).cast_mut().cast();
        let (m, img, cfg) = if mode == Residual {
            build_w4a16_qpn_gemv_add_cubin(n, k)
        } else {
            select_w4a16_qpn_gemv_cubin(n, k, mode == Paired)
        };
        // All argument values, buffers, and loaded images live through the event.
        let mut variants = vec![(mode, cfg.warps, cfg.sub_k, m, img)];
        for output in [Store, Residual, Paired] {
            let (selected_manifest, selected_image, selected_cfg) = if output == Residual {
                build_w4a16_qpn_k32_gemv_add_cubin(n, k)
            } else {
                select_w4a16_qpn_k32_gemv_cubin(n, k, output == Paired)
            };
            let mut selected = Some((selected_manifest, selected_image));
            for sub in [1, 2] {
                for w in [4, 8, 16] {
                    let (m, img) = if (w, sub) == (selected_cfg.warps, selected_cfg.sub_k) {
                        selected.take().unwrap()
                    } else {
                        build_w4a16_qpn_k32_subtile_cubin(w, sub, output)
                    };
                    if n == 33 {
                        disassemble(&img, sub);
                    }
                    variants.push((output, w, sub, m, img));
                }
            }
        }
        let modules: Vec<_> = variants
            .iter()
            .map(|v| unsafe { ctx.load_trusted_cubin(&v.4).unwrap() })
            .collect();
        let funcs: Vec<_> = variants
            .iter()
            .zip(&modules)
            .map(|(v, m)| m.get_function(&v.3.name).unwrap())
            .collect();
        let mut worst = [0f64; 3];
        let mut timed = Vec::new();
        for (i, (op, w, sub, _, _)) in variants.iter().enumerate() {
            let mut params = args;
            if i > 0 {
                params[1] = ptr::from_ref(&wp32).cast_mut().cast();
            }
            dc.copy_from(&residual).unwrap();
            ctx.synchronize().unwrap();
            unsafe {
                funcs[i]
                    .launch(
                        [nu.div_ceil(32) * sub, 1, 1],
                        [32 * w, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut params,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut out = vec![0f32; residual.len()];
            dc.copy_to(&mut out).unwrap();
            let (reference, idx) = match op {
                Store => (&rows, 0),
                Residual => (&added, 1),
                Paired => (&paired, 2),
            };
            assert_eq!(out[reference.len()..], residual[reference.len()..]);
            let report = error_report(
                reference,
                &out[..reference.len()]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect::<Vec<_>>(),
            );
            assert!(
                report.non_finite_count == 0 && report.l2_rel <= 5e-4,
                "{n}x{k} {op:?} W{w} sub{sub}: {report:?}"
            );
            if i > 0 {
                worst[idx] = worst[idx].max(report.l2_rel);
            }
            if *op == mode {
                timed.push(i);
            }
        }
        println!("Accuracy {n}x{k} {worst:?} nonfinite=0");
        let mut times = vec![Vec::new(); timed.len()];
        for round in 0..68 {
            for pos in 0..timed.len() {
                let j = (pos + round) % timed.len();
                let i = timed[j];
                let (_, w, sub, _, _) = variants[i];
                let mut params = args;
                if i > 0 {
                    params[1] = ptr::from_ref(&wp32).cast_mut().cast();
                }
                for _ in 0..4 {
                    unsafe {
                        funcs[0]
                            .launch(cfg.grid, cfg.block, 0, stream.as_raw(), &mut cold)
                            .unwrap();
                    }
                }
                let timer = CudaTimer::start(&stream).unwrap();
                unsafe {
                    funcs[i]
                        .launch(
                            [nu.div_ceil(32) * sub, 1, 1],
                            [w * 32, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut params,
                        )
                        .unwrap();
                }
                let us = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
                if round >= 5 {
                    times[j].push(us);
                }
            }
        }
        for (i, mut samples) in timed.into_iter().zip(times) {
            samples.sort_unstable_by(f64::total_cmp);
            let us = samples[samples.len() / 2];
            let (_, w, sub, _, _) = variants[i];
            println!(
                "{n}x{k} K{} N{} W{w} {us:.6} us {:.3} GB/s",
                if i == 0 { 16 } else { 32 },
                32 / sub,
                bytes as f64 / (us * 1000.)
            );
        }
    }
}
