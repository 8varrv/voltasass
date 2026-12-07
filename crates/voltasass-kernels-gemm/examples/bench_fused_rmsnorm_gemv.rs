//! Wave 26A. Timings are CUDA events on one stream, following a disjoint L2 sweep.
//! The printed epoch-ms windows can be joined to timestamped nvidia-smi telemetry.
use std::{
    ffi::c_void,
    process::Command,
    ptr,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use voltasass_kernels_gemm::*;
use voltasass_kernels_ops::{build_rmsnorm_f32_cubin, build_rmsnorm_f32_vec4_cubin};
use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::*;
use voltasass_verify::{error_report, gemm_f64_from_vpack, rmsnorm_f64, swiglu_f64};
macro_rules! args { ($($x:expr),*) => { [$(ptr::from_ref(&$x).cast_mut().cast::<c_void>()),*] } }
fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
fn main() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let mut state = 93247u32;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (n, k, paired) in [
        (33usize, 129usize, false),
        (33, 129, true),
        (33, 384, false),
        (33, 384, true),
        (4096, 1024, false),
        (6144, 1024, true),
        (6144, 4096, false),
        (24576, 4096, true),
        (16480, 5120, false),
        (14336, 5120, false),
        (34816, 5120, true),
    ] {
        let pk = k.next_multiple_of(128);
        let codes: Vec<_> = (0..n * k).map(|_| (rand() & 15) as u8).collect();
        let scales: Vec<_> = (0..n * (pk / 128))
            .map(|_| 0x2400 + (rand() & 2047) as u16)
            .collect();
        let pack = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
        drop(codes);
        let mut x = (0..k)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect::<Vec<_>>();
        let mut gamma = (0..k)
            .map(|_| rand() as i32 as f32 / i32::MAX as f32)
            .collect::<Vec<_>>();
        let eps = 1e-5f32;
        let doubles = |v: &[f32]| v.iter().copied().map(f64::from).collect::<Vec<_>>();
        let norm = rmsnorm_f64(&doubles(&x), &doubles(&gamma), eps.into());
        let norm = norm.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let rows = gemm_f64_from_vpack(&norm, &pack, 1);
        let reference = if paired {
            let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|v| (v[0], v[1])).unzip();
            swiglu_f64(&gate, &up)
        } else {
            rows
        };
        let cb = pack.manifest().code_bytes as u32;
        let pack = repack_k16_to_k32(&pack).unwrap();
        let mut weights = ctx.alloc(pack.payload().len()).unwrap();
        weights.copy_from(pack.payload()).unwrap();
        drop(pack);
        x.resize(pk, 0.);
        gamma.resize(pk, 0.);
        let mut dx = ctx.alloc(pk * 4).unwrap();
        dx.copy_from(&x).unwrap();
        let mut dg = ctx.alloc(pk * 4).unwrap();
        dg.copy_from(&gamma).unwrap();
        let mut normalized = ctx.alloc(pk * 4).unwrap();
        normalized.copy_from(&vec![0f32; pk]).unwrap();
        let sentinel = vec![12345.25f32; reference.len() + 64];
        let mut y = ctx.alloc(sentinel.len() * 4).unwrap();
        let (xp, gp, np, yp, wp) = (
            dx.device_ptr(),
            dg.device_ptr(),
            normalized.device_ptr(),
            y.device_ptr() + 128,
            weights.device_ptr(),
        );
        let (nu, ku, pku, one) = (n as u32, k as u32, pk as u32, 1u32);
        let (image, cfg) = build_w4a16_qpn_k32_gemv_rmsnorm_cubin(n, k, paired);
        let sym = if paired {
            "w4a16_qpn_k32_paired_swiglu_rmsnorm"
        } else {
            "w4a16_qpn_k32_gemv_rmsnorm"
        };
        let path = std::env::temp_dir().join(format!("wave26a-{}.cubin", std::process::id()));
        std::fs::write(&path, &image).unwrap();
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
                && sass.contains("register count: 112")
                && sass.contains("MUFU.RSQ")
                && !sass.contains("INVALID")
                && !sass.contains(".word")
        );
        let fm = ctx.load_cubin(&image).unwrap();
        let fused = fm.get_function(sym).unwrap();
        let output = if paired {
            K32Output::Paired
        } else {
            K32Output::Store
        };
        let (matched_manifest, matched_image) = build_w4a16_qpn_k32_subtile_cubin(4, 2, output);
        let matched_module = ctx.load_cubin(&matched_image).unwrap();
        let base = matched_module.get_function(&matched_manifest.name).unwrap();
        let (nm, ni) = if matches!(k, 1024 | 5120) {
            build_rmsnorm_f32_vec4_cubin(k)
        } else {
            build_rmsnorm_f32_cubin()
        };
        let norm_mod = ctx.load_cubin(&ni).unwrap();
        let rms = norm_mod.get_function(&nm.name).unwrap();
        // All launches retain device allocations, argument values and loaded modules.
        let launch_fused = || unsafe {
            fused
                .launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    stream.as_raw(),
                    &mut args![xp, wp, yp, nu, ku, cb, pku, gp, eps],
                )
                .unwrap()
        };
        let launch_base = || unsafe {
            base.launch(
                cfg.grid,
                cfg.block,
                0,
                stream.as_raw(),
                &mut args![np, wp, yp, nu, ku, cb, pku],
            )
            .unwrap()
        };
        let launch_rms = || unsafe {
            rms.launch(
                [1, 1, 1],
                [nm.max_threads_per_block, 1, 1],
                0,
                stream.as_raw(),
                &mut args![xp, gp, np, one, ku, eps],
            )
            .unwrap()
        };
        for candidate in [true, false] {
            y.copy_from(&sentinel).unwrap();
            if candidate {
                launch_fused();
            } else if n == 33 {
                // Generic norm requires aligned vector width. Verify the baseline GEMV with host normalization.
                let mut a = norm.clone();
                a.resize(pk, 0.);
                normalized.copy_from(&a).unwrap();
                launch_base();
            } else {
                launch_rms();
                launch_base();
            }
            stream.synchronize().unwrap();
            let mut actual = sentinel.clone();
            y.copy_to(&mut actual).unwrap();
            assert_eq!(&actual[..32], &sentinel[..32]);
            assert_eq!(
                &actual[32 + reference.len()..],
                &sentinel[32 + reference.len()..]
            );
            let e = error_report(&reference, &doubles(&actual[32..32 + reference.len()]));
            println!("accuracy {n} {k} paired={paired} candidate={candidate} L2={:.8e} nonfinite={} guards=ok",e.l2_rel,e.non_finite_count);
            assert!(e.l2_rel <= 5e-4 && e.non_finite_count == 0);
        }
        if n == 33 {
            continue;
        }
        stream.begin_capture().unwrap();
        launch_rms();
        launch_base();
        let control = stream.end_capture().unwrap().instantiate().unwrap();
        stream.begin_capture().unwrap();
        launch_fused();
        let candidate = stream.end_capture().unwrap().instantiate().unwrap();
        // A different matrix spanning at least 16 MiB of code evicts the timed weights.
        let cold_n = (32usize * 1024 * 1024).div_ceil(pk).next_multiple_of(32) as u32;
        let cold_cb = cold_n * pku / 2;
        let bytes = cold_cb as usize + cold_n as usize * (pk / 128) * 2;
        let mut cold = ctx.alloc(bytes).unwrap();
        cold.copy_from(&vec![0u8; bytes]).unwrap();
        let scratch = ctx.alloc(cold_n as usize * 4).unwrap();
        let mut cold_x = ctx.alloc(pk * 4).unwrap();
        cold_x.copy_from(&x).unwrap();
        let cold_xp = cold_x.device_ptr();
        let (cw, cy) = (cold.device_ptr(), scratch.device_ptr());
        let condition = || unsafe {
            base.launch(
                [cold_n.div_ceil(32) * cfg.sub_k, 1, 1],
                cfg.block,
                0,
                stream.as_raw(),
                &mut args![cold_xp, cw, cy, cold_n, ku, cold_cb, pku],
            )
            .unwrap()
        };
        let warm = Instant::now();
        while warm.elapsed().as_secs_f64() < 0.5 {
            for _ in 0..16 {
                condition();
                candidate.launch(&stream).unwrap();
            }
            stream.synchronize().unwrap();
        }
        let mut times = [const { Vec::new() }; 4];
        for round in 0..332 {
            let start = now();
            let mut sample = [0.; 4];
            for j in 0..4 {
                let i = (round + j) % 4;
                for _ in 0..4 {
                    condition();
                }
                let timer = CudaTimer::start(&stream).unwrap();
                match i {
                    0 => control.launch(&stream).unwrap(),
                    1 => candidate.launch(&stream).unwrap(),
                    2 => launch_base(),
                    _ => launch_fused(),
                }
                sample[i] = timer.elapsed_ms().unwrap() * 1000.;
                if round >= 12 {
                    times[i].push(sample[i]);
                }
            }
            if round >= 12 {
                println!(
                    "cycle {n} {k} {round} {start} {} {} {} {} {}",
                    now(),
                    sample[0],
                    sample[1],
                    sample[2],
                    sample[3]
                );
            }
        }
        let med = times.map(|mut v| {
            v.sort_by(f32::total_cmp);
            (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.
        });
        println!(
            "unfiltered median {n} {k} paired={paired} normB{} baseW{}sub{} {med:?}",
            nm.max_threads_per_block, cfg.warps, cfg.sub_k
        );
    }
}
