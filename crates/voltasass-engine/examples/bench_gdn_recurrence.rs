//! Block-0 GDN parity with deterministic projections and actual GGUF mixer weights.
#[path = "../src/native.rs"]
mod native;
#[allow(dead_code)]
#[path = "../src/hybrid_ops.rs"]
mod ops;
use std::{env, error::Error, ptr};
use voltasass_engine::gdn::{GdnConfig, GdnInput, GdnState};
use voltasass_gguf::reader::Gguf;
use voltasass_runtime::{CudaDriver, CudaTimer, DeviceBuffer};

type ResultT<T> = Result<T, Box<dyn Error>>;
const D: usize = 128;
const V: usize = 48 * D;
const K: usize = 16 * D;
const CHANNELS: usize = 2 * K + V;

#[derive(Default)]
struct ErrorNorm {
    worst: f64,
    non_finite: usize,
}
impl ErrorNorm {
    fn observe(&mut self, gpu: &[f32], reference: impl Iterator<Item = f64>) {
        let (mut diff, mut norm) = (0., 0.);
        let mut count = 0;
        for (&x, y) in gpu.iter().zip(reference) {
            self.non_finite += usize::from(!x.is_finite() || !y.is_finite());
            diff += (f64::from(x) - y).powi(2);
            norm += y * y;
            count += 1;
        }
        assert_eq!(count, gpu.len());
        self.worst = self.worst.max((diff / norm).sqrt());
    }
}

fn main() -> ResultT<()> {
    let mut gguf = Gguf::open(env::args_os().nth(1).ok_or("expected GGUF")?)?;
    let mut floats = |name: &str| -> ResultT<Vec<f32>> {
        let b = gguf.read_tensor(&format!("blk.0.{name}"))?;
        Ok(b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    };
    let coeff = floats("ssm_a")?;
    let dt = floats("ssm_dt.bias")?;
    let taps = floats("ssm_conv1d.weight")?;
    assert_eq!((coeff.len(), dt.len(), taps.len()), (48, 48, 4 * CHANNELS));
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let stream = ctx.create_stream()?;
    let upload = |data: &[f32]| -> ResultT<DeviceBuffer> {
        let mut b = ctx.alloc(data.len() * 4)?;
        b.copy_from(data)?;
        Ok(b)
    };
    let ca = upload(&coeff)?;
    let bias = upload(&dt)?;
    let weights = upload(&taps)?;
    let hist = upload(&vec![0.; 3 * CHANNELS])?;
    let state = upload(&vec![0.; V * D])?;
    let gates = ctx.alloc(96 * 4)?;
    let output = ctx.alloc(V * 4)?;
    let (m, b) = ops::conv();
    let conv = ctx.load_cubin(&b)?.get_function(&m.name)?;
    let (m, b) = ops::recurrent();
    let rec = ctx.load_cubin(&b)?.get_function(&m.name)?;
    let run = |kernel: &voltasass_runtime::CudaFunction, grid, block, params: &[u64]| {
        let mut args: Vec<_> = params
            .iter()
            .map(|v| ptr::from_ref(v).cast_mut().cast())
            .collect();
        // Both manifests take device pointers exclusively; their buffers outlive stream completion.
        unsafe { kernel.launch([grid, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args) }
    };
    // Expand each tiled key to its corresponding V head for the grouped-head CPU ABI.
    let mut cpu = GdnState::new(GdnConfig {
        num_k_heads: 48,
        conv_width: 1,
        ..Default::default()
    })?;
    let dummy = vec![0.; 3 * V];
    let a_log: Vec<_> = coeff.iter().map(|a| (-a).ln()).collect();
    let mut state64 = vec![0f64; V * D];
    let mut history = vec![[0f64; 3]; CHANNELS];
    let mut errors: [ErrorNorm; 4] = Default::default();
    let mut rng = 739u32;
    let mut signal = |n| {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<f32>>()
    };
    let p = DeviceBuffer::device_ptr;
    for step in 0..8 {
        let raw = signal(CHANNELS);
        let alpha = signal(48);
        let beta = signal(48);
        let qkv = upload(&raw)?;
        let ad = upload(&alpha)?;
        let bd = upload(&beta)?;
        run(
            &conv,
            80,
            128,
            &[
                p(&qkv),
                p(&weights),
                p(&hist),
                p(&ad),
                p(&bd),
                p(&ca),
                p(&bias),
                p(&gates),
            ],
        )?;
        let args = [p(&qkv), p(&gates), p(&state), p(&output)];
        run(&rec, 768, 256, &args)?;
        stream.synchronize()?;
        let mut got_state = vec![0.; V * D];
        let mut got_out = vec![0.; V];
        state.copy_to(&mut got_state)?;
        output.copy_to(&mut got_out)?;
        let x: Vec<f64> = history
            .iter_mut()
            .enumerate()
            .map(|(i, h)| {
                let v = f64::from(raw[i]);
                let z = h
                    .iter()
                    .copied()
                    .chain([v])
                    .zip(&taps[i * 4..])
                    .map(|(x, &w)| x * f64::from(w))
                    .sum::<f64>();
                *h = [h[1], h[2], v];
                z / (1. + (-z).exp())
            })
            .collect();
        let tile = |base: usize| (0..V).map(|i| x[base + i % K] as f32).collect::<Vec<_>>();
        let cpu_out = cpu.step(GdnInput {
            q: &tile(0),
            k: &tile(K),
            v: &x[2 * K..].iter().map(|&v| v as f32).collect::<Vec<_>>(),
            a: &alpha,
            b: &beta,
            a_log: &a_log,
            dt_bias: &dt,
            conv_proj: &dummy,
        })?;
        errors[0].observe(
            &got_state,
            cpu.recurrent_state().iter().copied().map(f64::from),
        );
        errors[1].observe(&got_out, cpu_out.into_iter().map(f64::from));
        let mut out64 = vec![0.; V];
        for h in 0..48 {
            let z = f64::from(alpha[h]) + f64::from(dt[h]);
            let decay = (f64::from(coeff[h]) * (z.max(0.) + (-z.abs()).exp().ln_1p())).exp();
            let gate = 1. / (1. + (-f64::from(beta[h])).exp());
            let normalized = |base| {
                let off: usize = base + (h % 16) * D;
                let row = &x[off..off + D];
                let norm = (row.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                row.iter().map(|v| v / norm).collect::<Vec<_>>()
            };
            let q = normalized(0);
            let k = normalized(K);
            for i in h * D..(h + 1) * D {
                let row = &mut state64[i * D..(i + 1) * D];
                let pred = row.iter().zip(&k).map(|(v, k)| decay * v * k).sum::<f64>();
                let delta = gate * (x[2 * K + i] - pred);
                for (v, k) in row.iter_mut().zip(&k) {
                    *v = decay * *v + delta * k;
                }
                out64[i] = row.iter().zip(&q).map(|(v, q)| v * q).sum::<f64>() / (D as f64).sqrt();
            }
        }
        errors[2].observe(&got_state, state64.iter().copied());
        errors[3].observe(&got_out, out64.into_iter());
        if step == 7 {
            stream.begin_capture()?;
            for _ in 0..128 {
                run(&rec, 768, 256, &args)?;
            }
            let graph = stream.end_capture()?.instantiate()?;
            graph.launch(&stream)?;
            stream.synchronize()?;
            let timer = CudaTimer::start(&stream)?;
            for _ in 0..8 {
                graph.launch(&stream)?;
            }
            let us = timer.elapsed_ms()? * 1000. / 1024.;
            println!(
                "hot graph recurrence {us:.3} us, {:.1} logical state GB/s",
                (V * D * 8) as f32 / us / 1000.
            );
        }
    }
    for (name, e) in ["CPU state", "CPU output", "FP64 state", "FP64 output"]
        .into_iter()
        .zip(errors)
    {
        println!(
            "{name}: max_step_l2_rel={:.3e} non_finite={}",
            e.worst, e.non_finite
        );
        if e.worst > 5e-5 || e.non_finite != 0 {
            return Err("recurrence parity failed".into());
        }
    }
    Ok(())
}
