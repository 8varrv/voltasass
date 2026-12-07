use std::ffi::c_void;
use voltasass_kernels_attn::{build_flash_attn_prefill_f32_cubin, PREFILL_BR};
use voltasass_kernels_attn::{
    build_flash_attn_prefill_hmma_cubin, HMMA_PREFILL_BR, HMMA_PREFILL_THREADS,
};
use voltasass_runtime::*;
use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

fn random(n: usize, mut state: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 4194304. - 2.
        })
        .collect()
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, x: &[T]) -> DeviceBuffer {
    let mut b = ctx.alloc(std::mem::size_of_val(x)).unwrap();
    b.copy_from(x).unwrap();
    b
}

// The verifier expects [S,H,D], while every kernel tensor is head-major.
fn time_major(x: &[f32], h: usize, s: usize, d: usize) -> Vec<f64> {
    let mut result = Vec::with_capacity(x.len());
    for pos in 0..s {
        for head in 0..h {
            let start = (head * s + pos) * d;
            result.extend(x[start..start + d].iter().copied().map(f64::from));
        }
    }
    result
}

fn arg<T>(v: &mut T) -> *mut c_void {
    std::ptr::from_mut(v).cast()
}

#[test]
fn causal_prefill_accuracy_and_latency() {
    run(false);
}

#[test]
fn hmma_causal_prefill_accuracy_and_latency() {
    run(true);
}

// Uniform signed normal half bit patterns (or 0); decode the actual bits
// sent to the device, not the pre-quantization f32.
fn halves(x: &[f32], sparse: bool, d: usize, v: bool) -> (Vec<u16>, Vec<f32>) {
    let bits: Vec<_> = x
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if sparse {
                if i % d == (i / d) % d {
                    if v {
                        0x3c00
                    } else {
                        0x5000
                    }
                } else {
                    0
                }
            } else {
                let frac = (x.abs() * 1024.) as u16;
                (if x.is_sign_negative() { 0x8000 } else { 0 })
                    | (13 + (frac % 3)) << 10
                    | (frac & 1023)
            }
        })
        .collect();
    let decoded = bits
        .iter()
        .map(|&b| {
            if b == 0 {
                0.
            } else {
                f32::from_bits(
                    (u32::from(b & 0x8000) << 16)
                        | ((u32::from(b >> 10 & 31) + 112) << 23)
                        | (u32::from(b & 1023) << 13),
                )
            }
        })
        .collect();
    (bits, decoded)
}

fn run(tc: bool) {
    // The GPU is shared by the two benchmark tests in this test executable.
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = GPU.lock().unwrap();
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    println!(
        "Prefill on {}, driver API {}",
        dev.name,
        drv.version().unwrap()
    );
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let (m, bytes) = if tc {
        build_flash_attn_prefill_hmma_cubin()
    } else {
        build_flash_attn_prefill_f32_cubin()
    };
    if tc {
        let path = std::env::temp_dir().join(format!("prefill-hmma-{}.cubin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let out = std::process::Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let sass = String::from_utf8_lossy(&out.stdout);
        for step in 0..4 {
            for layout in [".COL", ".ROW"] {
                assert!(sass.lines().any(|line| line
                    .contains(&format!("HMMA.884.F32.F32.STEP{step}"))
                    && line.split(',').nth(2).is_some_and(|b| b.contains(layout))));
            }
        }
    }
    let module = ctx.load_cubin(&bytes).unwrap();
    let f = module.get_function(&m.name).unwrap();
    for (s, h, hk, d) in [
        (1, 8, 2, 64),
        (17, 8, 2, 64),
        (65, 8, 2, 64),
        (32, 1, 1, 64),
        (129, if tc { 32 } else { 16 }, 8, 128),
        (512, 32, 8, 128),
        (1024, 32, 8, 128),
        (2048, 32, 8, 128),
    ] {
        if s == 32 && !tc {
            continue;
        }
        let mut q = random(h * s * d, 117);
        let mut k = random(hk * s * d, 283);
        let mut v = random(hk * s * d, 701);
        let [qb, kb, vb] = [(&mut q, false), (&mut k, false), (&mut v, true)].map(|(x, v)| {
            if tc {
                let (bits, decoded) = halves(x, s == 32, d, v);
                *x = decoded;
                upload(&ctx, &bits)
            } else {
                upload(&ctx, x)
            }
        });
        let buffers = [
            qb,
            kb,
            vb,
            upload(&ctx, &vec![f32::NAN; h * s * d + 32]),
            upload(&ctx, &vec![f32::NAN; h * s + 32]),
        ];
        let mut ptrs = buffers.each_ref().map(|b| b.device_ptr());
        let mut dims = [h as u32, hk as u32, s as u32, d as u32];
        let mut scale = 1. / (d as f32).sqrt();
        let mut args: Vec<_> = ptrs
            .iter_mut()
            .map(arg)
            .chain(dims.iter_mut().map(arg))
            .collect();
        args.push(arg(&mut scale));
        let mut launch = || unsafe {
            f.launch(
                [
                    (s as u32).div_ceil(if tc { HMMA_PREFILL_BR } else { PREFILL_BR }),
                    h as u32,
                    1,
                ],
                [
                    if tc {
                        HMMA_PREFILL_THREADS
                    } else {
                        PREFILL_BR * 32
                    },
                    1,
                    1,
                ],
                0,
                stream.as_raw(),
                &mut args,
            )
            .unwrap()
        };
        if s <= 512 {
            launch();
            stream.synchronize().unwrap();
            let reference = causal_gqa_attention_f64(
                &time_major(&q, h, s, d),
                &time_major(&k, hk, s, d),
                &time_major(&v, hk, s, d),
                AttentionShape {
                    queries: s,
                    keys: s,
                    query_heads: h,
                    kv_heads: hk,
                    head_dim: d,
                    query_start: 0,
                },
                None,
            );
            for (name, idx, width, want) in [
                ("out", 3, d, &reference.output),
                ("lse", 4, 1, &reference.lse),
            ] {
                let mut got = vec![0f32; want.len() + 32];
                buffers[idx].copy_to(&mut got).unwrap();
                assert!(
                    got[want.len()..].iter().all(|x| x.is_nan()),
                    "S={s} {name} guard"
                );
                let metrics = error_report(want, &time_major(&got[..want.len()], h, s, width));
                println!("{} H={h}/{hk} D={d} S={s} {name}: {metrics:?}", m.name);
                assert_eq!(metrics.non_finite_count, 0);
                assert!(metrics.l2_rel <= 5e-4);
            }
        }
        if s >= 512 {
            for _ in 0..8 {
                launch();
            }
            stream.synchronize().unwrap();
            let mut times = [0.; 31];
            for us in &mut times {
                let timer = CudaTimer::start(&stream).unwrap();
                launch();
                *us = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
            }
            times.sort_by(f64::total_cmp);
            let us = times[15];
            let pairs = s * (s + 1) / 2;
            let tflops = (4 * h * d * pairs) as f64 / us / 1e6;
            println!(
                "{} S={s} median_us={us:.6} causal_useful_TFLOPS={tflops:.9}",
                m.name
            );
        }
    }
}
