use std::{ffi::c_void, fs, process::Command};
use voltasass_core::KernelManifest;
use voltasass_kernels_ops::*;
use voltasass_runtime::*;
use voltasass_verify::{error_report, rmsnorm_f64, rope_f64, swiglu_f64};

type Image = (KernelManifest, Vec<u8>);

#[test]
fn cuobjdump_all() {
    for ((m, image), ops) in [
        (
            build_rmsnorm_f32_cubin(),
            &["SHFL.BFLY", "BAR.SYNC", "MUFU.RSQ"][..],
        ),
        (
            build_residual_add_rmsnorm_f32_cubin(),
            &["SHFL.BFLY", "BAR.SYNC", "MUFU.RSQ", "FADD"][..],
        ),
        (build_swiglu_f32_cubin(), &["MUFU.EX2", "MUFU.RCP"][..]),
        (build_rope_f32_cubin(), &["FFMA", "FMUL"][..]),
        (
            build_rope_f32_devpos_cubin(),
            &["LDG.E.SYS", "LDG.E.128", "STG.E.128", "FFMA", "FMUL"][..],
        ),
        (
            build_rope_f32_batch_cubin(),
            &["SR_CTAID.Y", "LDG.E.128", "STG.E.128", "FFMA", "FMUL"][..],
        ),
        (
            build_embed_lookup_devid_f32_cubin(),
            &["LDG.E.128", "STG.E.128", "LDG.E.SYS", "STG.E.SYS"][..],
        ),
        (
            build_pos_step_u32_cubin(),
            &["LDG.E.SYS", "IADD3", "STG.E.SYS"][..],
        ),
    ] {
        let path =
            std::env::temp_dir().join(format!("ops-{}-{}.cubin", std::process::id(), m.name));
        fs::write(&path, image).unwrap();
        let out = Command::new("cuobjdump")
            .args(["-elf", "-sass"])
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
    fn upload_u32(&self, x: &[u32]) -> DeviceBuffer {
        let mut buf = self.ctx.alloc(std::mem::size_of_val(x)).unwrap();
        buf.copy_from(x).unwrap();
        buf
    }
    fn run(&self, img: Image, grid: u32, block: u32, args: &mut [*mut c_void], bench: bool) {
        self.run_grid([grid, 1, 1], [block, 1, 1], img, args, bench);
    }
    fn run_grid(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        (m, bin): Image,
        args: &mut [*mut c_void],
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
            for _ in 0..8 {
                launch();
            }
            self.stream.synchronize().unwrap();
            let mut samples = vec![];
            for _ in 0..31 {
                let timer = CudaTimer::start(&self.stream).unwrap();
                launch();
                samples.push(timer.elapsed_ms().unwrap() * 1000.);
            }
            samples.sort_by(f32::total_cmp);
            println!(
                "{} median_us={:.6} (31 single-launch CUDA event intervals, grid={:?}, block={:?})",
                m.name, samples[15], grid, block
            );
        }
    }
}
fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 127 + 13 * seed) ^ (i * (seed + 11))) % 509) as f32 / 73. - 3.5)
        .collect()
}
fn fp64(v: &[f32]) -> Vec<f64> {
    v.iter().copied().map(f64::from).collect()
}
const GUARD: usize = 128;
fn dest(g: &Gpu, n: usize) -> DeviceBuffer {
    g.upload(&vec![f32::NAN; n + GUARD])
}
fn check(name: &str, buf: &DeviceBuffer, want: &[f64]) -> Vec<f64> {
    let mut got = vec![0f32; want.len() + GUARD];
    buf.copy_to(&mut got).unwrap();
    assert!(
        got[want.len()..].iter().all(|x| x.is_nan()),
        "{name}: overwritten guard"
    );
    let got = fp64(&got[..want.len()]);
    let e = error_report(want, &got);
    println!("{name}: {e:?}");
    assert_eq!(e.non_finite_count, 0);
    assert!(e.l2_rel <= 5e-4, "{name}: {e:?}");
    got
}

#[derive(Clone, Copy)]
enum Norm {
    Plain,
    Fused,
    SumInX,
    SumInResidual,
}

fn norms(g: &Gpu, hidden: usize, rows: usize, case: &str, mode: Norm, bench: bool) {
    let fused = !matches!(mode, Norm::Plain);
    let n = rows * hidden;
    let x = match case {
        "zero" => vec![0.; n],
        "constant" => vec![2.75; n],
        _ => data(n, 5),
    };
    let gamma = data(hidden, 2);
    let r = data(n, 7);
    let guarded = |input: &[f32]| {
        let mut values = input.to_vec();
        values.resize(n + GUARD, f32::NAN);
        g.upload(&values)
    };
    let (dx, dr, dg, dy, ds) = (
        guarded(&x),
        guarded(&r),
        g.upload(&gamma),
        dest(g, n),
        dest(g, n),
    );
    let sum_out = match mode {
        Norm::SumInX => &dx,
        Norm::SumInResidual => &dr,
        _ => &ds,
    };
    let (mut px, mut pr, mut pg, mut py, mut ps) = (
        dx.device_ptr(),
        dr.device_ptr(),
        dg.device_ptr(),
        dy.device_ptr(),
        sum_out.device_ptr(),
    );
    let (mut nr, mut h, mut eps) = (rows as u32, hidden as u32, 1e-6f32);
    let mut args = vec![arg(&mut px)];
    if fused {
        args.push(arg(&mut pr));
    }
    args.push(arg(&mut pg));
    if fused {
        args.push(arg(&mut ps));
    }
    args.extend([arg(&mut py), arg(&mut nr), arg(&mut h), arg(&mut eps)]);
    let kernel = if fused {
        build_residual_add_rmsnorm_f32_cubin()
    } else {
        build_rmsnorm_f32_cubin()
    };
    g.run(kernel, nr, NORM_THREADS, &mut args, bench);
    let mut h64 = fp64(&x);
    if fused {
        for (a, &b) in h64.iter_mut().zip(&r) {
            *a += f64::from(b);
        }
        check("fused sum", sum_out, &h64);
    }
    let gamma = fp64(&gamma);
    let want: Vec<_> = h64
        .chunks_exact(hidden)
        .flat_map(|row| rmsnorm_f64(row, &gamma, f64::from(eps)))
        .collect();
    check(&format!("{case} RMSNorm {rows}x{hidden}"), &dy, &want);
}
fn swiglu(g: &Gpu, n: usize, bench: bool) {
    let mut gate = data(n, 8);
    gate[..5].copy_from_slice(&[-50., 0., 50., -1e30, -100.]);
    let mut up = data(n, 4);
    up[..5].fill(1.);
    let want = swiglu_f64(&fp64(&gate), &fp64(&up));
    let (dg, du, dy) = (g.upload(&gate), g.upload(&up), dest(g, n));
    let (mut pg, mut pu, mut py, mut nn) =
        (dg.device_ptr(), du.device_ptr(), dy.device_ptr(), n as u32);
    g.run(
        build_swiglu_f32_cubin(),
        nn.div_ceil(128),
        128,
        &mut [arg(&mut pg), arg(&mut pu), arg(&mut py), arg(&mut nn)],
        bench,
    );
    let got = check(&format!("SwiGLU n={n}"), &dy, &want);
    // Global norm alone would not detect a lost small negative result.
    assert!((got[0] / want[0] - 1.).abs() < 1e-5);
    assert_eq!(got[1], 0.);
    assert_eq!(got[2], 50.);
    assert_eq!(got[3], 0.);
}
fn rope(g: &Gpu, pos: usize, dim: usize, heads: usize, bench: bool) {
    let theta = 1e6f64;
    let x = data(heads * dim, 6);
    let want = rope_f64(&fp64(&x), pos, dim, theta);
    let (s, c): (Vec<_>, Vec<_>) = (0..dim / 2)
        .map(|i| {
            let (s, c) = (pos as f64 * theta.powf(-(i as f64) / (dim / 2) as f64)).sin_cos();
            (s as f32, c as f32)
        })
        .unzip();
    let (dx, dc, ds, dy) = (g.upload(&x), g.upload(&c), g.upload(&s), dest(g, x.len()));
    let (mut px, mut pc, mut ps, mut py, mut nh, mut hd) = (
        dx.device_ptr(),
        dc.device_ptr(),
        ds.device_ptr(),
        dy.device_ptr(),
        heads as u32,
        dim as u32,
    );
    g.run(
        build_rope_f32_cubin(),
        nh,
        64,
        &mut [
            arg(&mut px),
            arg(&mut pc),
            arg(&mut ps),
            arg(&mut py),
            arg(&mut nh),
            arg(&mut hd),
        ],
        bench,
    );
    check(&format!("RoPE {heads}x{dim} pos={pos}"), &dy, &want);
}

#[test]
fn accuracy_and_latency() {
    // All timing cases share a single stream and execute serially.
    let g = Gpu::open();
    for (h, r, case) in [
        (128, 1, "zero"),
        (128, 2, "constant"),
        (1, 3, "singleton"),
        (129, 3, "tail"),
        (1024, 2, "medium"),
        (4096, 8, "qwen"),
    ] {
        norms(&g, h, r, case, Norm::Plain, h == 4096);
    }
    norms(&g, 129, 3, "fused-tail", Norm::Fused, false);
    norms(&g, 4096, 4, "fused-qwen", Norm::Fused, true);
    norms(&g, 5120, 1, "decode", Norm::Plain, true);
    norms(&g, 5120, 1, "decode-fused", Norm::Fused, true);
    norms(&g, 5120, 1, "sum-in-x", Norm::SumInX, false);
    norms(&g, 5120, 1, "sum-in-residual", Norm::SumInResidual, false);
    for h in (4608..=8192).step_by(512).filter(|&h| h != 5120) {
        norms(&g, h, 2, "wide", Norm::Plain, false);
        norms(&g, h, 2, "wide-fused", Norm::Fused, false);
    }
    swiglu(&g, 129, false);
    swiglu(&g, 12288, true);
    rope(&g, 0, 128, 32, false);
    rope(&g, 4095, 128, 32, true);
    rope(&g, 316, 258, 3, false);
}

fn build_rope_tables(max_pos: usize, dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let mut cos_tbl = Vec::with_capacity(max_pos * half);
    let mut sin_tbl = Vec::with_capacity(max_pos * half);
    for pos in 0..max_pos {
        for i in 0..half {
            let (s, c) = (pos as f64 * theta.powf(-(i as f64) / half as f64)).sin_cos();
            cos_tbl.push(c as f32);
            sin_tbl.push(s as f32);
        }
    }
    (cos_tbl, sin_tbl)
}

fn rope_devpos(g: &Gpu, pos: usize, max_pos: usize, dim: usize, heads: usize, bench: bool) {
    let theta = 1e6f64;
    let x = data(heads * dim, 11);
    let want = rope_f64(&fp64(&x), pos, dim, theta);
    let (cos_tbl, sin_tbl) = build_rope_tables(max_pos, dim, theta);
    let (dx, dc, ds, dy, dpos) = (
        g.upload(&x),
        g.upload(&cos_tbl),
        g.upload(&sin_tbl),
        dest(g, x.len()),
        g.upload_u32(&[pos as u32]),
    );
    let (mut px, mut pc, mut ps, mut py, mut ppos, mut nh, mut hd) = (
        dx.device_ptr(),
        dc.device_ptr(),
        ds.device_ptr(),
        dy.device_ptr(),
        dpos.device_ptr(),
        heads as u32,
        dim as u32,
    );
    g.run(
        build_rope_f32_devpos_cubin(),
        nh,
        64,
        &mut [
            arg(&mut px),
            arg(&mut pc),
            arg(&mut ps),
            arg(&mut py),
            arg(&mut ppos),
            arg(&mut nh),
            arg(&mut hd),
        ],
        bench,
    );
    check(&format!("RoPE-devpos {heads}x{dim} pos={pos}"), &dy, &want);
}

fn rope_batch(
    g: &Gpu,
    start_pos: usize,
    num_tokens: usize,
    dim: usize,
    heads: usize,
    bench: bool,
) {
    let theta = 1e6f64;
    let max_pos = start_pos + num_tokens + 4;
    let x = data(num_tokens * heads * dim, 13);
    let (cos_tbl, sin_tbl) = build_rope_tables(max_pos, dim, theta);
    let mut want = Vec::with_capacity(x.len());
    for t in 0..num_tokens {
        let slice = &x[t * heads * dim..(t + 1) * heads * dim];
        want.extend(rope_f64(&fp64(slice), start_pos + t, dim, theta));
    }
    let (dx, dc, ds, dy) = (
        g.upload(&x),
        g.upload(&cos_tbl),
        g.upload(&sin_tbl),
        dest(g, x.len()),
    );
    let (mut px, mut pc, mut ps, mut py, mut sp, mut nt, mut nh, mut hd) = (
        dx.device_ptr(),
        dc.device_ptr(),
        ds.device_ptr(),
        dy.device_ptr(),
        start_pos as u32,
        num_tokens as u32,
        heads as u32,
        dim as u32,
    );
    g.run_grid(
        [nh, nt, 1],
        [64, 1, 1],
        build_rope_f32_batch_cubin(),
        &mut [
            arg(&mut px),
            arg(&mut pc),
            arg(&mut ps),
            arg(&mut py),
            arg(&mut sp),
            arg(&mut nt),
            arg(&mut nh),
            arg(&mut hd),
        ],
        bench,
    );
    check(
        &format!("RoPE-batch {num_tokens}x{heads}x{dim} start_pos={start_pos}"),
        &dy,
        &want,
    );
}

fn embed_lookup_devid(
    g: &Gpu,
    vocab: usize,
    hidden: usize,
    token_id: usize,
    grid: u32,
    block: u32,
    bench: bool,
) {
    let table = data(vocab * hidden, 19);
    let want = fp64(&table[token_id * hidden..(token_id + 1) * hidden]);
    let (dt, did, dy) = (
        g.upload(&table),
        g.upload_u32(&[token_id as u32]),
        dest(g, hidden),
    );
    let (mut pt, mut pid, mut py, mut h) = (
        dt.device_ptr(),
        did.device_ptr(),
        dy.device_ptr(),
        hidden as u32,
    );
    g.run(
        build_embed_lookup_devid_f32_cubin(),
        grid,
        block,
        &mut [arg(&mut pt), arg(&mut pid), arg(&mut py), arg(&mut h)],
        bench,
    );
    let got = check(
        &format!("embed_lookup_devid vocab={vocab} hidden={hidden} id={token_id} g={grid} b={block}"),
        &dy,
        &want,
    );
    assert_eq!(got, want, "embed_lookup_devid must be bit-exact");
}

#[test]
fn devpos_and_batch_kernels() {
    let g = Gpu::open();

    // 1. rope_f32_devpos: aligned fast path + scalar fallback
    rope_devpos(&g, 0, 16, 128, 32, false);
    rope_devpos(&g, 4095, 4096, 128, 32, true);
    rope_devpos(&g, 316, 320, 258, 3, false);

    // 2. rope_f32_batch: single token, speculative/MTP batch (8 tokens), scalar fallback
    rope_batch(&g, 0, 1, 128, 32, false);
    rope_batch(&g, 1024, 8, 128, 32, true);
    rope_batch(&g, 123, 5, 258, 4, false);

    // 3. embed_lookup_devid_f32: aligned 128-bit fast path, grid-stride, tail, unaligned fallback
    embed_lookup_devid(&g, 256, 4096, 173, 8, 128, true);
    embed_lookup_devid(&g, 64, 4096, 42, 1, 128, false);
    embed_lookup_devid(&g, 32, 4099, 4, 8, 128, false); // 16B aligned row + 3-element tail
    embed_lookup_devid(&g, 32, 4099, 7, 8, 128, false); // unaligned row fallback
    embed_lookup_devid(&g, 16, 129, 0, 1, 32, false); // aligned + 1-element tail
    embed_lookup_devid(&g, 16, 129, 1, 1, 32, false); // unaligned fallback
    embed_lookup_devid(&g, 16, 3, 5, 1, 1, false); // single-thread grid-stride tail

    // 4. pos_step_u32: single-thread increment + guard check + multi-thread safety + devpos chaining
    const SENTINEL: u32 = 0xDEAD_BEEF;
    let dpos = g.upload_u32(&[0, SENTINEL, SENTINEL, SENTINEL]);
    let mut ppos = dpos.device_ptr();
    g.run(build_pos_step_u32_cubin(), 1, 1, &mut [arg(&mut ppos)], false);
    let mut host = [0u32; 4];
    dpos.copy_to(&mut host).unwrap();
    assert_eq!(host, [1, SENTINEL, SENTINEL, SENTINEL]);

    // Multi-block / multi-thread launch must still increment exactly once.
    g.run(build_pos_step_u32_cubin(), 4, 64, &mut [arg(&mut ppos)], false);
    dpos.copy_to(&mut host).unwrap();
    assert_eq!(host, [2, SENTINEL, SENTINEL, SENTINEL]);

    // Chain pos_step_u32 -> rope_f32_devpos using the updated device position (pos = 2).
    let (dim, heads) = (128usize, 8usize);
    let x = data(heads * dim, 23);
    let (cos_tbl, sin_tbl) = build_rope_tables(16, dim, 1e6);
    let (dx, dc, ds, dy) = (
        g.upload(&x),
        g.upload(&cos_tbl),
        g.upload(&sin_tbl),
        dest(&g, x.len()),
    );
    let (mut px, mut pc, mut ps, mut py, mut nh, mut hd) = (
        dx.device_ptr(),
        dc.device_ptr(),
        ds.device_ptr(),
        dy.device_ptr(),
        heads as u32,
        dim as u32,
    );
    g.run(
        build_rope_f32_devpos_cubin(),
        nh,
        64,
        &mut [
            arg(&mut px),
            arg(&mut pc),
            arg(&mut ps),
            arg(&mut py),
            arg(&mut ppos),
            arg(&mut nh),
            arg(&mut hd),
        ],
        false,
    );
    let want = rope_f64(&fp64(&x), 2, dim, 1e6);
    check("pos_step_u32 -> rope_f32_devpos (pos=2)", &dy, &want);

    // Benchmark pos_step_u32 single-launch latency (1 + 8 + 31 = 40 increments -> 42).
    g.run(build_pos_step_u32_cubin(), 1, 1, &mut [arg(&mut ppos)], true);
    dpos.copy_to(&mut host).unwrap();
    assert_eq!(host, [42, SENTINEL, SENTINEL, SENTINEL]);
}
