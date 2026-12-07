use std::{ffi::c_void, fs, process::Command};
use voltasass_kernels_attn::*;
use voltasass_runtime::*;
use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

#[test]
fn cuobjdump_native_image() {
    for (m, bytes) in [
        build_gqa_decode_attn_f32_cubin(),
        build_gqa_decode_splitkv_stage1_f32_cubin(),
        build_gqa_decode_splitkv_merge_f32_cubin(),
        build_gqa_decode_splitkv_d256_stage1_cubin(),
        build_gqa_decode_splitkv_d256_devlen_stage1_cubin(),
        build_gqa_decode_splitkv_d256_merge_cubin(),
        build_gqa_decode_paged_fp16_stage1_cubin(),
        build_gqa_decode_paged_int8_stage1_cubin(),
        build_flash_attn_prefill_f32_cubin(),
    ] {
        let path = std::env::temp_dir().join(format!("{}-{}.cubin", m.name, std::process::id()));
        fs::write(&path, bytes).unwrap();
        let result = Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        fs::remove_file(path).unwrap();
        let asm = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success()
                && result.stderr.is_empty()
                && !asm.to_lowercase().contains("error"),
            "{asm}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
        for text in [
            ".nv.info",
            "code for sm_70",
            &m.name,
            "LDG.E.128",
            "MUFU.EX2",
        ] {
            assert!(asm.contains(text), "missing {text}");
        }
        if !m.name.contains("merge") {
            assert!(asm.contains("SHFL.BFLY"));
        }
        if !m.name.contains("stage1") {
            assert!(asm.contains("MUFU.LG2") && asm.contains("MUFU.RCP"));
        }
        if m.name.contains("stage1") {
            assert!(asm.contains("SR_CTAID.Y"));
        }
        if m.name.contains("prefill") {
            for text in ["BAR.SYNC", "LDS.128", "STS.128", "SR_CTAID.Y"] {
                assert!(asm.contains(text), "missing {text}");
            }
        }
        if m.name.contains("paged_fp16") {
            assert!(asm.contains("LDG.E.64") && asm.contains(".H1_H1"));
        } else if m.name.contains("paged_int8") {
            assert!(asm.contains("LDG.E.SYS R52") && asm.contains("LDG.E.U16"));
            assert!(asm.contains("I2F.S8") && asm.contains(".B3"));
        }
    }
}

fn data(n: usize, mut state: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 * (1. / 4194304.) - 2.
        })
        .collect()
}
fn upload(ctx: &CudaContext, x: &[f32]) -> DeviceBuffer {
    let mut b = ctx.alloc(std::mem::size_of_val(x).max(4)).unwrap();
    if !x.is_empty() {
        b.copy_from(x).unwrap();
    }
    b
}
fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}
// The oracle takes [S,Hkv,D], whereas the kernel takes [Hkv,S,D].
fn time_major(x: &[f32], h: usize, s: usize, d: usize) -> Vec<f64> {
    let capacity = x.len() / (h * d);
    let mut y = Vec::with_capacity(h * s * d);
    for t in 0..s {
        for head in 0..h {
            let row = (head * capacity + t) * d;
            y.extend(x[row..row + d].iter().copied().map(f64::from));
        }
    }
    y
}

#[test]
fn d256_device_length_graph_replay() {
    const HQ: usize = 24;
    const HK: usize = 4;
    const D: usize = 256;
    const CAP: usize = 4096;
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let q = data(HQ * D, 117);
    let k = data(HK * CAP * D, 283);
    let v = data(HK * CAP * D, 701);
    let inputs = [upload(&ctx, &q), upload(&ctx, &k), upload(&ctx, &v)];
    let [qp, kp, vp] = inputs.each_ref().map(DeviceBuffer::device_ptr);
    let out = upload(&ctx, &vec![f32::NAN; HQ * D]);
    let lse = upload(&ctx, &vec![f32::NAN; HQ]);
    let mut len = ctx.alloc(4).unwrap();
    let runner = SplitKvD256DevLenRunner::new(&ctx, HQ as u32, HK as u32, CAP as u32, 32).unwrap();
    let capture = |splits| {
        stream.begin_capture().unwrap();
        unsafe {
            runner
                .launch_on_stream(
                    &stream,
                    qp,
                    kp,
                    vp,
                    out.device_ptr(),
                    lse.device_ptr(),
                    len.device_ptr(),
                    splits,
                    1. / 16.,
                )
                .unwrap();
        }
        stream.end_capture().unwrap().instantiate().unwrap()
    };
    let exec = capture(32);
    let short = capture(8);
    let q64 = q.into_iter().map(f64::from).collect::<Vec<_>>();
    for s in [0usize, 1, 6, 35, 128, CAP, 0] {
        len.copy_from(&[s as u32]).unwrap();
        exec.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let reference = causal_gqa_attention_f64(
            &q64,
            &time_major(&k, HK, s, D),
            &time_major(&v, HK, s, D),
            AttentionShape {
                queries: 1,
                query_heads: HQ,
                kv_heads: HK,
                head_dim: D,
                keys: s,
                query_start: s.saturating_sub(1),
            },
            None,
        );
        let verify = |splits: u32| {
            for (name, buf, want) in [
                ("out", &out, &reference.output),
                ("lse", &lse, &reference.lse),
            ] {
                let mut got = vec![0f32; want.len()];
                buf.copy_to(&mut got).unwrap();
                if s == 0 {
                    assert!(got
                        .iter()
                        .zip(want)
                        .all(|(x, y)| x.to_bits() == (*y as f32).to_bits()));
                } else {
                    let err =
                        error_report(want, &got.into_iter().map(f64::from).collect::<Vec<_>>());
                    println!(
                        "devlen graph S={s} splits={splits} {name} l2_rel={} non_finite={}",
                        err.l2_rel, err.non_finite_count
                    );
                    assert!(err.l2_rel <= 5e-4 && err.non_finite_count == 0);
                }
            }
        };
        verify(32);
        if s == 35 || s == CAP {
            let (bench, splits) = if s == 35 { (&short, 8) } else { (&exec, 32) };
            for _ in 0..8 {
                bench.launch(&stream).unwrap();
            }
            stream.synchronize().unwrap();
            let mut times = [0.; 31];
            for t in &mut times {
                let timer = CudaTimer::start(&stream).unwrap();
                bench.launch(&stream).unwrap();
                *t = 1000. * f64::from(timer.elapsed_ms().unwrap());
            }
            verify(splits);
            times.sort_by(f64::total_cmp);
            println!(
                "devlen graph S={s} splits={splits} median_us={:.6}",
                times[15]
            );
        }
    }
}

#[test]
fn live_accuracy_and_latency() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    println!(
        "{} SM {}.{}; driver API {}",
        dev.name,
        dev.sm_major,
        dev.sm_minor,
        drv.version().unwrap()
    );
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let (m, bin) = build_gqa_decode_attn_f32_cubin();
    let module = ctx.load_cubin(&bin).unwrap();
    let fun = module.get_function(&m.name).unwrap();
    for (hq, hk, d, s, case) in [
        (24, 4, 256, 0, "empty"),
        (24, 4, 256, 1, "single"),
        (24, 4, 256, 128, "random"),
        (24, 4, 256, 4096, "random"),
        (32, 8, 64, 0, "empty"),
        (32, 8, 128, 0, "empty"),
        (32, 8, 64, 1, "single"),
        (32, 8, 128, 1, "single"),
        (9, 3, 64, 37, "equal"),
        (9, 3, 128, 37, "large"),
        (32, 8, 64, 128, "random"),
        (32, 8, 128, 128, "random"),
        (32, 8, 64, 4096, "random"),
        (32, 8, 128, 4096, "random"),
    ] {
        let q = if case == "equal" {
            vec![0.; hq * d]
        } else {
            data(hq * d, 117)
        };
        let mut k = data(hk * s * d, 283);
        if case == "large" {
            for x in &mut k {
                *x *= 128.;
            }
        }
        let v = data(hk * s * d, 701);
        let mut buffers = [
            upload(&ctx, &q),
            upload(&ctx, &k),
            upload(&ctx, &v),
            upload(&ctx, &vec![f32::NAN; hq * d + 32]),
            upload(&ctx, &vec![f32::NAN; hq + 32]),
        ];
        let mut ptrs = buffers.each_ref().map(|b| b.device_ptr());
        if s == 0 {
            ptrs[..3].fill(0);
        } // empty path must not touch any input
        let mut args: Vec<_> = ptrs.iter_mut().map(arg).collect();
        let mut dims = [hq as u32, hk as u32, s as u32, d as u32];
        args.extend(dims.iter_mut().map(arg));
        let mut scale = 1. / (d as f32).sqrt();
        args.push(arg(&mut scale));
        let mut unsplit = || unsafe {
            fun.launch([hq as u32, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut args)
                .unwrap()
        };
        let reference = causal_gqa_attention_f64(
            &q.iter().copied().map(f64::from).collect::<Vec<_>>(),
            &time_major(&k, hk, s, d),
            &time_major(&v, hk, s, d),
            AttentionShape {
                queries: 1,
                query_heads: hq,
                kv_heads: hk,
                head_dim: d,
                keys: s,
                query_start: s.saturating_sub(1),
            },
            None,
        );
        let mut prior: Vec<[Vec<f64>; 2]> = Vec::new();
        for &splits in if d >= 128 {
            &[0, 1, 16, 32][..]
        } else {
            &[0][..]
        } {
            let wide = (d == 256 && splits != 0).then(|| {
                SplitKvD256Runner::new(&ctx, hq as u32, hk as u32, s as u32, splits).unwrap()
            });
            let runner = (d == 128 && splits != 0)
                .then(|| SplitKvDecode::new(&ctx, hq as u32, hk as u32, s as u32, splits).unwrap());
            buffers[3].copy_from(&vec![f32::NAN; hq * d + 32]).unwrap();
            buffers[4].copy_from(&vec![f32::NAN; hq + 32]).unwrap();
            let mut launch = || {
                if let Some(r) = &wide {
                    unsafe {
                        r.launch(&stream, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], scale)
                            .unwrap()
                    }
                } else if let Some(r) = &runner {
                    unsafe {
                        r.launch(&stream, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], scale)
                            .unwrap()
                    }
                } else {
                    unsplit()
                }
            };
            launch();
            stream.synchronize().unwrap();
            let mut current = [Vec::new(), Vec::new()];
            for (idx, (tensor, buf, want)) in [
                ("out", &buffers[3], &reference.output),
                ("lse", &buffers[4], &reference.lse),
            ]
            .into_iter()
            .enumerate()
            {
                let mut got = vec![0f32; want.len() + 32];
                buf.copy_to(&mut got).unwrap();
                assert!(
                    got[want.len()..].iter().all(|x| x.is_nan()),
                    "overwrote {tensor} guard"
                );
                got.truncate(want.len());
                if s == 0 {
                    assert!(got
                        .iter()
                        .zip(want)
                        .all(|(x, y)| x.to_bits() == (*y as f32).to_bits()));
                    println!("{case} D={d} splits={splits} {tensor} bit-exact");
                } else {
                    current[idx] = got.into_iter().map(f64::from).collect();
                    let metrics = error_report(want, &current[idx]);
                    println!(
                        "{case} H={hq}/{hk} D={d} S={s} splits={splits} {tensor}: {metrics:?}"
                    );
                    assert_eq!(metrics.non_finite_count, 0);
                    assert!(metrics.l2_rel <= 5e-4);
                    for prev in &prior {
                        let diff = error_report(&prev[idx], &current[idx]);
                        assert!(
                            diff.non_finite_count == 0 && diff.l2_rel <= 5e-4,
                            "split invariance: {diff:?}"
                        );
                    }
                }
            }
            if d >= 128 && s == 4096 {
                for _ in 0..8 {
                    launch();
                }
                stream.synchronize().unwrap();
                let mut times = [0.; 31];
                for t in &mut times {
                    let timer = CudaTimer::start(&stream).unwrap();
                    launch();
                    *t = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
                }
                times.sort_by(f64::total_cmp);
                let us = times[15];
                println!("D={d} splits={splits} median_us={us:.6} effective_KV_GB/s={:.6} (unique KV bytes={}, 31 CUDA event samples)",
                (2*hk*s*d*4) as f64/(us*1000.),2*hk*s*d*4);
            }
            prior.push(current);
        }
    }
}
