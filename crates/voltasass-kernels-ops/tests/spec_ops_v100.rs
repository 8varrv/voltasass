#[path = "../src/spec_ops.rs"]
mod spec_ops;

use spec_ops::*;
use std::{ffi::c_void, fs, process::Command};
use voltasass_core::KernelManifest;
use voltasass_runtime::*;
use voltasass_verify::{error_report, rmsnorm_f64};

type Image = (KernelManifest, Vec<u8>);

#[test]
fn cuobjdump_spec_ops() {
    for ((m, image), ops) in [
        (
            build_depthwise_conv1d_f32_cubin(),
            &[
                "SR_CTAID.Y",
                "LDG.E.128",
                "STG.E.128",
                "FFMA",
                "LDG.E.SYS",
                "STG.E.SYS",
            ][..],
        ),
        (
            build_chunked_rmsnorm_concat_f32_cubin(),
            &[
                "LDS.128",
                "SHFL.BFLY",
                "BAR.SYNC",
                "MUFU.RSQ",
                "LDG.E.128",
                "STG.E.128",
            ][..],
        ),
        (
            build_medusa_resblock_silu_f32_cubin(),
            &["LDG.E.128", "STG.E.128", "MUFU.EX2", "MUFU.RCP", "FFMA"][..],
        ),
        (
            build_fused_rmsnorm_pair_concat_f32_cubin(),
            &[
                "SEL",
                "LDS.128",
                "SHFL.BFLY",
                "BAR.SYNC",
                "MUFU.RSQ",
                "LDG.E.128",
                "STG.E.128",
            ][..],
        ),
    ] {
        let path =
            std::env::temp_dir().join(format!("spec-ops-{}-{}.cubin", std::process::id(), m.name));
        fs::write(&path, image).unwrap();
        let out = Command::new("cuobjdump")
            .args(["-elf", "-sass", "-res-usage"])
            .arg(&path)
            .output()
            .unwrap();
        fs::remove_file(&path).unwrap();
        let (asm, err) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            out.status.success()
                && err.trim().is_empty()
                && !asm.contains("INVALID")
                && !asm.contains("????")
                && asm.contains("LOCAL:0")
                && asm.contains("STACK:0")
                && !asm.contains("LDL")
                && !asm.contains("STL")
                && !asm.to_ascii_lowercase().contains("error"),
            "{}: {err}\n{asm}",
            m.name
        );
        for text in [".nv.info", "code for sm_70", &m.name].iter().chain(ops) {
            assert!(asm.contains(text), "{} missing {text}", m.name);
        }
    }
}

struct Gpu {
    ctx: CudaContext,
    stream: CudaStream,
}

impl Gpu {
    fn open() -> Self {
        let d = CudaDriver::load().unwrap();
        let info = d.find_sm70_device().unwrap();
        println!(
            "GPU: {} SM {}.{}; driver API {}",
            info.name,
            info.sm_major,
            info.sm_minor,
            d.version().unwrap()
        );
        let ctx = d.retain_primary(info.ordinal).unwrap();
        let stream = ctx.create_stream().unwrap();
        Self { ctx, stream }
    }

    fn upload(&self, x: &[f32]) -> DeviceBuffer {
        let mut buf = self.ctx.alloc(std::mem::size_of_val(x)).unwrap();
        buf.copy_from(x).unwrap();
        buf
    }

    fn run_grid(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        (m, bin): Image,
        args: &mut [*mut c_void],
        label: &str,
        bench: bool,
    ) {
        let module = self.ctx.load_cubin(&bin).unwrap();
        let fun = module.get_function(&m.name).unwrap();
        let mut launch = || unsafe {
            fun.launch(grid, block, 0, self.stream.as_raw(), args)
                .unwrap()
        };
        launch();
        self.stream.synchronize().unwrap();
        if bench {
            measure(&self.stream, &format!("{} {label}", m.name), launch);
        }
    }
}

fn measure(stream: &CudaStream, label: &str, mut launch: impl FnMut()) {
    stream.begin_capture().unwrap();
    launch();
    let replay = stream.end_capture().unwrap().instantiate().unwrap();
    for graph in [false, true] {
        let mut enqueue = || {
            if graph {
                replay.launch(stream).unwrap()
            } else {
                launch()
            }
        };
        for _ in 0..8 {
            enqueue();
        }
        stream.synchronize().unwrap();
        let mut times = [0.0f32; 31];
        for t in &mut times {
            let timer = CudaTimer::start(stream).unwrap();
            enqueue();
            *t = 1000.0 * timer.elapsed_ms().unwrap();
        }
        times.sort_by(f32::total_cmp);
        let mode = if graph { "Replay Graph" } else { "single" };
        println!("BENCH {label} | {mode} | {:.3}", times[15]);
    }
}

fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 127 + 13 * seed) ^ (i * (seed + 11))) % 509) as f32 / 73.0 - 3.5)
        .collect()
}

fn fp64(v: &[f32]) -> Vec<f64> {
    v.iter().copied().map(f64::from).collect()
}

const GUARD: usize = 128;

fn check_offset(name: &str, buf: &DeviceBuffer, skip: usize, want: &[f64]) -> Vec<f64> {
    let mut got = vec![0f32; skip + want.len() + GUARD];
    buf.copy_to(&mut got).unwrap();
    assert!(
        got[..skip].iter().all(|x| x.is_nan()),
        "{name}: overwritten leading guard"
    );
    assert!(
        got[skip + want.len()..].iter().all(|x| x.is_nan()),
        "{name}: overwritten trailing guard"
    );
    let got = fp64(&got[skip..skip + want.len()]);
    let e = error_report(want, &got);
    println!("{name}: {e:?}");
    assert_eq!(e.non_finite_count, 0, "{name}: non-finite output");
    assert!(e.l2_rel <= 2e-6 && e.max_abs <= 1e-5, "{name}: {e:?}");
    got
}

fn depthwise_conv1d_f64(
    x: &[f64],
    w: &[f64],
    bias: Option<&[f64]>,
    b_len: usize,
    h_len: usize,
    k_len: usize,
) -> Vec<f64> {
    let pad = (k_len / 2) as isize;
    let mut out = vec![0.0f64; b_len * h_len];
    for b in 0..b_len {
        for h in 0..h_len {
            let mut acc = bias.map_or(0.0, |bv| bv[h]);
            for k in 0..k_len {
                let sb = b as isize + k as isize - pad;
                if sb >= 0 && (sb as usize) < b_len {
                    acc += x[sb as usize * h_len + h] * w[k * h_len + h];
                }
            }
            out[b * h_len + h] = acc;
        }
    }
    out
}

fn medusa_resblock_silu_f64(x: &[f64], proj: &[f64], bias: Option<&[f64]>) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &xv)| {
            let z = proj[i] + bias.map_or(0.0, |bv| bv[i]);
            let silu = if z >= 0.0 {
                z / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                (z * e) / (1.0 + e)
            };
            xv + silu
        })
        .collect()
}

fn test_depthwise_conv1d(
    g: &Gpu,
    b_len: usize,
    h_len: usize,
    k_len: usize,
    with_bias: bool,
    unaligned_shift: usize,
    bench: bool,
) {
    let x = data(b_len * h_len, 3 + k_len);
    let w = data(k_len * h_len, 17 + b_len);
    let b_vec = data(h_len, 29);

    let mut x_pad = vec![f32::NAN; unaligned_shift];
    x_pad.extend_from_slice(&x);
    let mut out_pad = vec![f32::NAN; unaligned_shift + b_len * h_len + GUARD];

    let dx = g.upload(&x_pad);
    let dw = g.upload(&w);
    let db = if with_bias {
        Some(g.upload(&b_vec))
    } else {
        None
    };
    let dy = g.upload(&out_pad);
    out_pad.clear();

    let shift_bytes = (unaligned_shift * 4) as u64;
    let mut px = dx.device_ptr() + shift_bytes;
    let mut pw = dw.device_ptr();
    let mut pb = db.as_ref().map_or(0u64, DeviceBuffer::device_ptr);
    let mut py = dy.device_ptr() + shift_bytes;
    let mut nb = b_len as u32;
    let mut nh = h_len as u32;
    let mut nk = k_len as u32;

    // Force a second grid-stride iteration during accuracy checks.
    let gx = if !bench {
        1
    } else if unaligned_shift == 0 && h_len % 4 == 0 {
        (h_len as u32).div_ceil(512)
    } else {
        (h_len as u32).div_ceil(128)
    };
    let label = format!("B={b_len} H={h_len} K={k_len} bias={with_bias} shift={unaligned_shift}");
    g.run_grid(
        [gx, nb, 1],
        [128, 1, 1],
        build_depthwise_conv1d_f32_cubin(),
        &mut [
            arg(&mut px),
            arg(&mut pw),
            arg(&mut pb),
            arg(&mut py),
            arg(&mut nb),
            arg(&mut nh),
            arg(&mut nk),
        ],
        &label,
        bench,
    );

    let b64 = if with_bias { Some(fp64(&b_vec)) } else { None };
    let want = depthwise_conv1d_f64(&fp64(&x), &fp64(&w), b64.as_deref(), b_len, h_len, k_len);
    check_offset(
        &format!("depthwise_conv1d {label}"),
        &dy,
        unaligned_shift,
        &want,
    );
}

fn test_chunked_rmsnorm_concat(
    g: &Gpu,
    num_chunks: usize,
    hidden: usize,
    unaligned_shift: usize,
    bench: bool,
) {
    let n = num_chunks * hidden;
    let x = data(n, 7);
    let gammas = data(n, 13);
    let eps = 1e-6f32;

    let mut x_pad = vec![f32::NAN; unaligned_shift];
    x_pad.extend_from_slice(&x);
    let dx = g.upload(&x_pad);
    let dg = g.upload(&gammas);
    let dy = g.upload(&vec![f32::NAN; unaligned_shift + n + GUARD]);

    let shift_bytes = (unaligned_shift * 4) as u64;
    let mut px = dx.device_ptr() + shift_bytes;
    let mut pg = dg.device_ptr();
    let mut py = dy.device_ptr() + shift_bytes;
    let mut nc = num_chunks as u32;
    let mut nh = hidden as u32;
    let mut e = eps;

    let label = format!("C={num_chunks} H={hidden} shift={unaligned_shift}");
    g.run_grid(
        [nc, 1, 1],
        [SPEC_NORM_THREADS, 1, 1],
        build_chunked_rmsnorm_concat_f32_cubin(),
        &mut [
            arg(&mut px),
            arg(&mut pg),
            arg(&mut py),
            arg(&mut nc),
            arg(&mut nh),
            arg(&mut e),
        ],
        &label,
        bench,
    );

    let x64 = fp64(&x);
    let g64 = fp64(&gammas);
    let mut want = Vec::with_capacity(n);
    for c in 0..num_chunks {
        let xr = &x64[c * hidden..(c + 1) * hidden];
        let gr = &g64[c * hidden..(c + 1) * hidden];
        want.extend(rmsnorm_f64(xr, gr, f64::from(eps)));
    }
    check_offset(
        &format!("chunked_rmsnorm_concat {label}"),
        &dy,
        unaligned_shift,
        &want,
    );
}

fn test_medusa_resblock_silu(
    g: &Gpu,
    n: usize,
    with_bias: bool,
    unaligned_shift: usize,
    bench: bool,
) {
    let x = data(n, 5);
    let mut proj = data(n, 11);
    if n >= 5 {
        proj[..5].copy_from_slice(&[-50.0, 0.0, 50.0, -1e30, -100.0]);
    }
    let mut bias = data(n, 23);
    if n >= 5 {
        bias[..5].fill(0.0);
    }

    let mut x_pad = vec![f32::NAN; unaligned_shift];
    x_pad.extend_from_slice(&x);
    let dx = g.upload(&x_pad);
    let dp = g.upload(&proj);
    let db = if with_bias {
        Some(g.upload(&bias))
    } else {
        None
    };
    let dy = g.upload(&vec![f32::NAN; unaligned_shift + n + GUARD]);

    let shift_bytes = (unaligned_shift * 4) as u64;
    let mut px = dx.device_ptr() + shift_bytes;
    let mut pp = dp.device_ptr();
    let mut pb = db.as_ref().map_or(0u64, DeviceBuffer::device_ptr);
    let mut py = dy.device_ptr() + shift_bytes;
    let mut nn = n as u32;

    // Force a second grid-stride iteration during accuracy checks.
    let gx = if !bench {
        1
    } else if unaligned_shift == 0 && n % 4 == 0 {
        nn.div_ceil(512)
    } else {
        nn.div_ceil(128)
    };
    let label = format!("n={n} bias={with_bias} shift={unaligned_shift}");
    g.run_grid(
        [gx, 1, 1],
        [128, 1, 1],
        build_medusa_resblock_silu_f32_cubin(),
        &mut [
            arg(&mut px),
            arg(&mut pp),
            arg(&mut pb),
            arg(&mut py),
            arg(&mut nn),
        ],
        &label,
        bench,
    );

    let b64 = if with_bias { Some(fp64(&bias)) } else { None };
    let want = medusa_resblock_silu_f64(&fp64(&x), &fp64(&proj), b64.as_deref());
    let got = check_offset(
        &format!("medusa_resblock_silu {label}"),
        &dy,
        unaligned_shift,
        &want,
    );
    if n >= 5 {
        for idx in 0..5 {
            assert!(
                (got[idx] - want[idx]).abs() <= 1e-4 * want[idx].abs().max(1.0),
                "{label}: extreme idx={idx} got={} want={}",
                got[idx],
                want[idx]
            );
        }
    }
}

fn test_fused_rmsnorm_pair_concat(g: &Gpu, hidden: usize, unaligned_shift: usize, bench: bool) {
    let e_vec = data(hidden, 31);
    let h_vec = data(hidden, 37);
    let eg_vec = data(hidden, 41);
    let hg_vec = data(hidden, 43);
    let eps = 1e-6f32;

    let mut e_pad = vec![f32::NAN; unaligned_shift];
    e_pad.extend_from_slice(&e_vec);
    let de = g.upload(&e_pad);
    let dh = g.upload(&h_vec);
    let deg = g.upload(&eg_vec);
    let dhg = g.upload(&hg_vec);
    let dy = g.upload(&vec![f32::NAN; unaligned_shift + 2 * hidden + GUARD]);

    let shift_bytes = (unaligned_shift * 4) as u64;
    let mut pe = de.device_ptr() + shift_bytes;
    let mut ph = dh.device_ptr();
    let mut peg = deg.device_ptr();
    let mut phg = dhg.device_ptr();
    let mut py = dy.device_ptr() + shift_bytes;
    let mut nh = hidden as u32;
    let mut ep = eps;

    let label = format!("H={hidden} shift={unaligned_shift}");
    g.run_grid(
        [2, 1, 1],
        [SPEC_NORM_THREADS, 1, 1],
        build_fused_rmsnorm_pair_concat_f32_cubin(),
        &mut [
            arg(&mut pe),
            arg(&mut ph),
            arg(&mut peg),
            arg(&mut phg),
            arg(&mut py),
            arg(&mut nh),
            arg(&mut ep),
        ],
        &label,
        bench,
    );

    let mut want = rmsnorm_f64(&fp64(&e_vec), &fp64(&eg_vec), f64::from(eps));
    want.extend(rmsnorm_f64(&fp64(&h_vec), &fp64(&hg_vec), f64::from(eps)));
    check_offset(
        &format!("fused_rmsnorm_pair_concat {label}"),
        &dy,
        unaligned_shift,
        &want,
    );
}

#[test]
fn v100_accuracy_and_latency() {
    let g = Gpu::open();

    // 1. DFlash 2 local depthwise 1D conv
    for &b in &[8usize, 16] {
        for &k in &[3usize, 5] {
            for &h in &[129usize, 1024, 4096, 5120] {
                let bench = (b == 8 && k == 3 && (h == 4096 || h == 5120))
                    || (b == 16 && k == 5 && h == 4096);
                test_depthwise_conv1d(&g, b, h, k, true, 0, bench);
            }
        }
    }
    test_depthwise_conv1d(&g, 8, 4096, 3, false, 0, true);
    test_depthwise_conv1d(&g, 8, 1024, 3, true, 1, false); // unaligned pointer fallback
    test_depthwise_conv1d(&g, 8, 129, 5, false, 0, false); // odd width, no bias

    // 2. EAGLE-3.1 chunked RMSNorm + concat (C = 3)
    for &h in &[129usize, 1024, 4096, 5120] {
        test_chunked_rmsnorm_concat(&g, 3, h, 0, h == 4096 || h == 5120);
    }
    for h in [4608, 8192, 8193] {
        test_chunked_rmsnorm_concat(&g, 3, h, 0, false);
    }
    test_chunked_rmsnorm_concat(&g, 3, 1024, 1, false); // unaligned fallback

    // 3. Medusa / Hydra fused residual + SiLU
    for &h in &[129usize, 1024, 4096, 5120] {
        test_medusa_resblock_silu(&g, h, true, 0, h == 4096 || h == 5120);
        test_medusa_resblock_silu(&g, h, false, 0, h == 4096);
    }
    test_medusa_resblock_silu(&g, 1024, true, 1, false); // unaligned fallback

    // 4. MTP fused enorm(e) + hnorm(h) concat
    for &h in &[129usize, 1024, 4096, 5120] {
        test_fused_rmsnorm_pair_concat(&g, h, 0, h == 4096 || h == 5120);
    }
    test_fused_rmsnorm_pair_concat(&g, 1024, 1, false); // unaligned fallback
}
