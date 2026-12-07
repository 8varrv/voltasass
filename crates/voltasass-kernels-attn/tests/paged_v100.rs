use voltasass_kernels_attn::*;
use voltasass_runtime::*;
use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

const HQ: usize = 32;
const HK: usize = 8;
const D: usize = 128;
const PAGE: usize = 128;

fn upload<T: DeviceScalar>(ctx: &CudaContext, xs: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(xs).max(4)).unwrap();
    if !xs.is_empty() {
        buf.copy_from(xs).unwrap();
    }
    buf
}

fn random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

// Independent arithmetic decoder for the finite IEEE binary16 fixture bits.
fn half(bits: u16) -> f64 {
    let e = (bits >> 10) & 31;
    let mant = f64::from(bits & 1023);
    let mag = if e == 0 {
        mant * 2f64.powi(-24)
    } else {
        (1024. + mant) * 2f64.powi(i32::from(e) - 25)
    };
    if bits & 0x8000 == 0 {
        mag
    } else {
        -mag
    }
}

// Generate the logical tensor in oracle order. Scatter only the actual
// stored bits into physical pages; poison unused slots and tail padding.
fn tensor(
    ctx: &CudaContext,
    format: PagedKvFormat,
    s: usize,
    table: &[u32],
    capacity: usize,
    mut seed: u32,
) -> (DeviceBuffer, Option<DeviceBuffer>, Vec<f64>) {
    let rows = capacity * HK * PAGE;
    let int8 = format == PagedKvFormat::Int8G64;
    let mut codes = vec![0xff; rows * D * if int8 { 1 } else { 2 }];
    let mut scales = if int8 {
        vec![0x7e00u16; rows * 2]
    } else {
        Vec::new()
    };
    let verify = s <= 4096;
    let mut logical = Vec::with_capacity(if verify { s * HK * D } else { 0 });
    for t in 0..s {
        for h in 0..HK {
            let row = (table[t / PAGE] as usize * HK + h) * PAGE + t % PAGE;
            for g in 0..2 {
                let scale = if int8 {
                    let bits = 0x2000 | (random(&mut seed) as u16 & 0x07ff);
                    scales[row * 2 + g] = bits;
                    half(bits)
                } else {
                    1.
                };
                for j in 0..64 {
                    let i = row * D + 64 * g + j;
                    let r = random(&mut seed);
                    if int8 {
                        let b = r as u8;
                        codes[i] = b;
                        if verify {
                            logical.push(f64::from(b as i8) * scale);
                        }
                    } else {
                        let bits = (r as u16 & 0x83ff) | (((r >> 16) % 16) as u16) << 10;
                        codes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                        if verify {
                            logical.push(half(bits));
                        }
                    }
                }
            }
        }
    }
    (
        upload(ctx, &codes),
        int8.then(|| upload(ctx, &scales)),
        logical,
    )
}

fn median_us(stream: &CudaStream, launch: impl Fn()) -> f64 {
    for _ in 0..8 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut times = [0.; 31];
    for t in &mut times {
        let timer = CudaTimer::start(stream).unwrap();
        launch();
        *t = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
    }
    times.sort_by(f64::total_cmp);
    times[15]
}

#[test]
fn paged_accuracy_and_latency() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    println!(
        "Paged KV: {} SM {}.{} driver API {}",
        dev.name,
        dev.sm_major,
        dev.sm_minor,
        driver.version().unwrap()
    );
    let ctx = driver.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();
    let mut seed = 123;
    let q: Vec<f32> = (0..HQ * D)
        .map(|_| (random(&mut seed) as i32) as f32 / i32::MAX as f32)
        .collect();
    let dq = upload(&ctx, &q);
    let scale = 1. / (D as f32).sqrt();
    for s in [0usize, 1, 129, 4096, 32768] {
        let pages = s.div_ceil(PAGE);
        let capacity = pages.max(8).next_power_of_two();
        // Odd stride permutes a power-of-two pool. Page zero is physical 5;
        // the two-page boundary case maps to [5,2] in an eight-page pool.
        let table: Vec<u32> = (0..pages)
            .map(|p| ((5 + 13 * p) % capacity) as u32)
            .collect();
        let dt = upload(&ctx, &table);
        for format in [PagedKvFormat::Fp16, PagedKvFormat::Int8G64] {
            let (k, ks, kref) = tensor(&ctx, format, s, &table, capacity, 283);
            let (v, vs, vref) = tensor(&ctx, format, s, &table, capacity, 701);
            let out = upload(&ctx, &vec![f32::NAN; HQ * D + 16]);
            let lse = upload(&ctx, &[f32::NAN; HQ + 16]);
            let input = |b: &DeviceBuffer| if s == 0 { 0 } else { b.device_ptr() };
            let runner = PagedKvDecode::new(&ctx, HQ as u32, HK as u32, s as u32, format).unwrap();
            let launch = || unsafe {
                runner
                    .launch(
                        &stream,
                        input(&dq),
                        input(&k),
                        input(&v),
                        input(&dt),
                        ks.as_ref().map_or(0, input),
                        vs.as_ref().map_or(0, input),
                        out.device_ptr(),
                        lse.device_ptr(),
                        scale,
                    )
                    .unwrap()
            };
            launch();
            stream.synchronize().unwrap();
            if s <= 4096 {
                let oracle = causal_gqa_attention_f64(
                    &q.iter().copied().map(f64::from).collect::<Vec<_>>(),
                    &kref,
                    &vref,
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
                for (name, want, buf) in [("out", oracle.output, &out), ("lse", oracle.lse, &lse)] {
                    let mut got = vec![0f32; want.len() + 16];
                    buf.copy_to(&mut got).unwrap();
                    assert!(got[want.len()..].iter().all(|x| x.is_nan()));
                    got.truncate(want.len());
                    if s == 0 {
                        assert!(got
                            .iter()
                            .zip(want)
                            .all(|(x, y)| x.to_bits() == (y as f32).to_bits()));
                        println!("{format:?} S=0 {name} bit-exact");
                    } else {
                        let m = error_report(&want, &got.into_iter().map(f64::from).collect::<Vec<_>>());
                        println!("{format:?} S={s} {name} {m:?}");
                        assert!(m.non_finite_count == 0 && m.l2_rel <= 5e-4);
                    }
                }
            }
            if s >= 4096 {
                let us = median_us(&stream, launch);
                let bytes = 2
                    * s
                    * HK
                    * if format == PagedKvFormat::Fp16 {
                        D * 2
                    } else {
                        D + 4
                    };
                println!("{format:?} S={s} splits={pages} median_us={us:.6} effective_KV_GB/s={:.6} bytes={bytes}",bytes as f64/(us*1000.));
            }
        }
        if s >= 4096 {
            let mut make = || {
                upload(
                    &ctx,
                    &(0..HK * s * D)
                        .map(|_| (random(&mut seed) as i32) as f32 / i32::MAX as f32)
                        .collect::<Vec<_>>(),
                )
            };
            let (k, v) = (make(), make());
            let (out, lse) = (ctx.alloc(HQ * D * 4).unwrap(), ctx.alloc(HQ * 4).unwrap());
            let runner =
                SplitKvDecode::new(&ctx, HQ as u32, HK as u32, s as u32, pages as u32).unwrap();
            let us = median_us(&stream, || unsafe {
                runner
                    .launch(
                        &stream,
                        dq.device_ptr(),
                        k.device_ptr(),
                        v.device_ptr(),
                        out.device_ptr(),
                        lse.device_ptr(),
                        scale,
                    )
                    .unwrap()
            });
            let bytes = 2 * HK * s * D * 4;
            println!(
                "Fp32 S={s} splits={pages} median_us={us:.6} effective_KV_GB/s={:.6} bytes={bytes}",
                bytes as f64 / (us * 1000.)
            );
        }
    }
}
