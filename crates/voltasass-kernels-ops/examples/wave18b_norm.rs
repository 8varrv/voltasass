//! Compare both aligned single-row decode norms to the generic kernels.
use std::{ffi::c_void, process::Command, ptr};
use voltasass_kernels_ops::*;
use voltasass_runtime::*;
use voltasass_verify::{error_report, rmsnorm_f64};
fn main() {
    let driver = CudaDriver::load().unwrap();
    let ctx = driver
        .retain_primary(driver.find_sm70_device().unwrap().ordinal)
        .unwrap();
    let stream = ctx.create_stream().unwrap();
    for h in (1024usize..=8192).step_by(1024) {
        let input = (0..h + 100)
            .map(|i| ((i * 137 % 1031) as f32 - 491.) / 423.)
            .collect::<Vec<_>>();
        let res = (0..h).map(|i| input[i + 97]).collect::<Vec<_>>();
        let gamma = (0..h).map(|i| input[i + 35]).collect::<Vec<_>>();
        let oracle_gamma = gamma.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        let mut x = ctx.alloc(input.len() * 4).unwrap();
        x.copy_from(&input).unwrap();
        let mut r = ctx.alloc(h * 4).unwrap();
        r.copy_from(&res).unwrap();
        let mut g = ctx.alloc(h * 4).unwrap();
        g.copy_from(&gamma).unwrap();
        let mut y = ctx.alloc((h + 64) * 4).unwrap();
        let mut sum = ctx.alloc((h + 64) * 4).unwrap();
        let (xp, rp, gp, yp, sp) = (
            x.device_ptr(),
            r.device_ptr(),
            g.device_ptr(),
            y.device_ptr() + 128,
            sum.device_ptr() + 128,
        );
        let (rows, hidden, eps) = (1u32, h as u32, 1e-6f32);
        macro_rules! args {($($v:expr),+) => {vec![$(ptr::from_ref(&$v).cast_mut().cast::<c_void>()),+]}}
        for (fused, wide) in [(false, false), (false, true), (true, false), (true, true)] {
            let (m, img) = if wide {
                if fused {
                    build_residual_add_rmsnorm_f32_vec4_cubin(h)
                } else {
                    build_rmsnorm_f32_vec4_cubin(h)
                }
            } else if fused {
                build_residual_add_rmsnorm_f32_cubin()
            } else {
                build_rmsnorm_f32_cubin()
            };
            let path = std::env::temp_dir().join(format!(
                "wave18b-{}-{}.cubin",
                std::process::id(),
                m.name
            ));
            std::fs::write(&path, &img).unwrap();
            let audit = Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            let sass = String::from_utf8_lossy(&audit.stdout);
            assert!(
                !sass.contains("INVALID")
                    && !sass.contains(".word")
                    && sass.contains(&format!("register count: {}", m.reg_count))
                    && audit.status.success()
                    && audit.stderr.is_empty()
                    && sass.contains("LDG.E.128")
            );
            std::fs::remove_file(path).unwrap();
            let module = ctx.load_cubin(&img).unwrap();
            let f = module.get_function(&m.name).unwrap();
            let mut params = if fused {
                args![xp, rp, gp, sp, yp, rows, hidden, eps]
            } else {
                args![xp, gp, yp, rows, hidden, eps]
            };
            let block = if wide {
                NORM_VEC4_THREADS
            } else {
                NORM_THREADS
            };
            let mut launch = || unsafe {
                f.launch([1, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut params)
                    .unwrap()
            };
            let sentinel = vec![12345.25f32; h + 64];
            sum.copy_from(&sentinel).unwrap();
            y.copy_from(&sentinel).unwrap();
            ctx.synchronize().unwrap();
            launch();
            stream.synchronize().unwrap();
            let mut out = sentinel.clone();
            let rx = (0..h)
                .map(|i| {
                    let v = f64::from(input[i]);
                    if fused {
                        v + f64::from(res[i])
                    } else {
                        v
                    }
                })
                .collect::<Vec<_>>();
            let norm = rmsnorm_f64(&rx, &oracle_gamma, f64::from(eps));
            for (buf, reference) in std::iter::once((&y, &norm)).chain(fused.then_some((&sum, &rx)))
            {
                buf.copy_to(&mut out).unwrap();
                assert_eq!(&out[..32], &sentinel[..32]);
                assert_eq!(&out[h + 32..], &sentinel[h + 32..]);
                let err = error_report(
                    reference,
                    &out[32..h + 32]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect::<Vec<_>>(),
                );
                println!(
                    "{} L2={:.3e} nonfinite={} guards=ok",
                    m.name, err.l2_rel, err.non_finite_count
                );
                assert!(err.l2_rel <= 5e-5 && err.non_finite_count == 0);
            }
            stream.begin_capture().unwrap();
            for _ in 0..128 {
                launch();
            }
            let graph = stream.end_capture().unwrap().instantiate().unwrap();
            let warm = std::time::Instant::now();
            while warm.elapsed().as_secs_f64() < 0.35 {
                graph.launch(&stream).unwrap();
                stream.synchronize().unwrap();
            }
            let now = || {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
            };
            let start = now();
            let mut times = Vec::new();
            for i in 0..68 {
                let t = CudaTimer::start(&stream).unwrap();
                graph.launch(&stream).unwrap();
                let us = t.elapsed_ms().unwrap() * 1000. / 128.;
                if i >= 5 {
                    times.push(us);
                }
            }
            times.sort_by(f32::total_cmp);
            println!(
                "H{h} {} B{block} {:.4} us window={start}..{}",
                m.name,
                times[31],
                now()
            );
        }
    }
}
