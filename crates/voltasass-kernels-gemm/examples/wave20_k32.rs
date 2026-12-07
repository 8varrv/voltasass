//! Rotating K32 tile timings, FP64 references, output guards and SM70 ELF/SASS checks.
use std::{ffi::c_void, process::Command, ptr};
use voltasass_kernels_gemm::*;
use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::{CudaDriver, CudaTimer};
use voltasass_verify::{error_report, gemm_f64_from_vpack, swiglu_f64};

fn audit(image: &[u8], regs: u32) {
    let path = std::env::temp_dir().join(format!("wave20-{}.cubin", std::process::id()));
    std::fs::write(&path, image).unwrap();
    let dump = Command::new("cuobjdump")
        .args(["-elf", "-sass"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let sass = String::from_utf8_lossy(&dump.stdout);
    assert!(
        dump.status.success()
            && dump.stderr.is_empty()
            && !sass.contains("INVALID")
            && !sass.contains(".word")
            && sass.contains(&format!("register count: {regs}"))
            && sass.contains(".reuse")
            && sass.contains("LDG.E.")
    );
}
fn now() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis()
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
        (33, 129, Residual),
        (33, 129, Paired),
        (1024, 3072, Store),
        (1024, 3072, Residual),
        (1024, 2048, Store),
        (4096, 1024, Store),
        (6144, 1024, Paired),
        (4096, 12288, Store),
        (4096, 12288, Residual),
        (4096, 4096, Store),
        (6144, 4096, Store),
        (24576, 4096, Paired),
        (16480, 5120, Store),
        (5120, 6144, Store),
        (5120, 17408, Residual),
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
        let len = if mode == Paired { n / 2 } else { n };
        let residual: Vec<_> = (0..len + 64)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect();
        let added: Vec<_> = rows
            .iter()
            .zip(&residual[32..])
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
            dc.device_ptr() + 128,
            w16.device_ptr(),
            w32.device_ptr(),
            conditioning.device_ptr(),
            scratch.device_ptr() + 128,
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
        for (w, sub) in [(8, 1), (4, 2), (4, 4)] {
            let (m, img) = if sub == 1 {
                build_w4a16_qpn_k32_subtile_cubin(w, sub, mode)
            } else {
                build_w4a16_qpn_k32_shape_variant(n, k, mode, w, sub)
            };
            if sub == 4 {
                audit(&img, m.reg_count);
            }
            variants.push((mode, w, sub, m, img));
        }
        if n == 33 {
            let (m, img) = build_w4a16_qpn_k32_n8_cubin(mode, true);
            audit(&img, m.reg_count);
            variants.push((mode, 4, 4, m, img));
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
            assert_eq!(out[..32], residual[..32]);
            assert_eq!(out[32 + len..], residual[32 + len..]);
            let report = error_report(
                reference,
                &out[32..32 + len]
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
            if i > 0 && *op == mode {
                timed.push(i);
            }
        }
        println!("Accuracy {n}x{k} {worst:?} nonfinite=0");
        let mut times = vec![Vec::new(); timed.len()];
        if n == 33 {
            continue;
        }
        let warm = std::time::Instant::now();
        while warm.elapsed().as_secs_f64() < 0.6 {
            for _ in 0..32 {
                unsafe {
                    funcs[0]
                        .launch(cfg.grid, cfg.block, 0, stream.as_raw(), &mut cold)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
        }
        for round in 0..225 {
            let begin = now();
            let mut cycle = [0.; 3];
            for pos in 0..timed.len() {
                let j = (pos + round) % timed.len();
                let i = timed[j];
                let (_, w, sub, _, _) = variants[i];
                let mut params = args;
                if i > 0 {
                    params[1] = ptr::from_ref(&wp32).cast_mut().cast();
                }
                if mode == Residual {
                    dc.copy_from(&residual).unwrap();
                    ctx.synchronize().unwrap();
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
                cycle[j] = us;
                if round >= 36 {
                    times[j].push(us);
                }
            }
            if round >= 36 {
                println!(
                    "cycle {n} {k} {mode:?} {round} {begin} {} {} {} {}",
                    now(),
                    cycle[0],
                    cycle[1],
                    cycle[2]
                );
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
