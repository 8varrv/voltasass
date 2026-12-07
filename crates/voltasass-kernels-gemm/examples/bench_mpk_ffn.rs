//! Wave 27A. Run with cargo run --release -p voltasass-kernels-gemm --example bench_mpk_ffn.
#[path = "mpk/code.rs"]
mod code;
#[path = "mpk/driver.rs"]
mod driver;
use std::{
    ffi::c_void,
    process::Command,
    ptr,
    time::{Duration, Instant},
};
use voltasass_core::KernelManifest;
use voltasass_kernels_gemm::*;
use voltasass_kernels_ops::*;
use voltasass_pack::{fp16::f16_to_f64, pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::*;
use voltasass_verify::{error_report, rmsnorm_f64, swiglu_f64};
macro_rules! args { ($($x:expr),*) => { [$(ptr::from_ref(&$x).cast_mut().cast::<c_void>()),*] } }
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| self.next() as i32 as f32 / i32::MAX as f32)
            .collect()
    }
}
fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> DeviceBuffer {
    let mut b = ctx.alloc(std::mem::size_of_val(data)).unwrap();
    b.copy_from(data).unwrap();
    b
}
fn matrix(ctx: &CudaContext, rng: &mut Rng, n: usize, a: &[f64]) -> (DeviceBuffer, u32, Vec<f64>) {
    let k = a.len();
    let groups = k / 128;
    let codes = (0..n * k)
        .map(|_| (rng.next() % 16) as u8)
        .collect::<Vec<_>>();
    let scales = (0..n * groups)
        .map(|_| 0x1800 + (rng.next() & 1023) as u16)
        .collect::<Vec<_>>();
    let reference = codes
        .chunks_exact(k)
        .zip(scales.chunks_exact(groups))
        .map(|(row, scale)| {
            row.chunks_exact(128)
                .zip(scale)
                .zip(a.chunks_exact(128))
                .map(|((q, &s), x)| {
                    q.iter()
                        .zip(x)
                        .map(|(&q, &x)| (f64::from(q) - 8.) * x)
                        .sum::<f64>()
                        * f16_to_f64(s)
                })
                .sum()
        })
        .collect();
    let pack = pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap();
    let cb = pack.manifest().code_bytes as u32;
    let packed = repack_k16_to_k32(&pack).unwrap();
    (upload(ctx, packed.payload()), cb, reference)
}
const GUARD: f32 = 12345.25;
fn guarded(data: &[f32]) -> Vec<f32> {
    let mut v = vec![GUARD; data.len() + 64];
    v[32..32 + data.len()].copy_from_slice(data);
    v
}
fn read(b: &DeviceBuffer) -> Vec<f32> {
    let mut v = vec![0.; b.size_bytes() / 4];
    b.copy_to(&mut v).unwrap();
    let n = v.len() - 32;
    assert_eq!(v[..32], [GUARD; 32]);
    assert_eq!(v[n..], [GUARD; 32]);
    v[32..n].to_vec()
}
fn doubles(x: &[f32]) -> Vec<f64> {
    x.iter().copied().map(f64::from).collect()
}
fn load(ctx: &CudaContext, m: KernelManifest, img: Vec<u8>) -> CudaFunction {
    ctx.load_cubin(&img).unwrap().get_function(&m.name).unwrap()
}
fn validate_dump(bytes: &[u8]) {
    let path = std::env::temp_dir().join(format!("wave27-{}.cubin", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let dump = Command::new("cuobjdump")
        .args(["-elf", "-sass"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let s = String::from_utf8_lossy(&dump.stdout);
    assert!(
        dump.status.success()
            && dump.stderr.is_empty()
            && !s.contains("INVALID")
            && !s.contains(".word")
    );
    for opcode in [
        code::NAME,
        "MEMBAR.SC.GPU",
        "RED.E.ADD.STRONG.GPU",
        "LDG.E.STRONG.GPU",
        "LDG.E.128",
        "MUFU.RSQ",
        "CCTL.IVALL",
    ] {
        assert!(s.contains(opcode), "{opcode}");
    }
}
fn experiment(ctx: &CudaContext, session: &driver::Session, h: usize, i: usize, layers: usize) {
    println!("shape H={h} I={i} layers={layers}");
    let stream = ctx.create_stream().unwrap();
    let bytes = code::build(h as u32, i as u32, layers as u16);
    validate_dump(&bytes);
    let candidate = session.load(&bytes, layers);
    let mut rng = Rng(93247);
    let x = rng.floats(h);
    let seed = guarded(&x);
    let mut dx = upload(ctx, &seed);
    let eps = 1e-5f32;
    let poison_h = guarded(&vec![f32::NAN; h]);
    let poison_i = guarded(&vec![f32::NAN; i]);
    let mut d2 = upload(ctx, &poison_h);
    let mut dm = upload(ctx, &poison_i);
    let mut d1 = upload(ctx, &poison_h);
    let mut inputs = Vec::new();
    let mut params = Vec::new();
    let mut refs = [doubles(&x), vec![], vec![], vec![]];
    for _ in 0..layers {
        let o = rng.floats(h);
        let g = rng.floats(h);
        let ng = rng.floats(h);
        let sum = refs[0]
            .iter()
            .zip(&o)
            .map(|(&x, &o)| x + f64::from(o))
            .collect::<Vec<_>>();
        let norm2 = rmsnorm_f64(&sum, &doubles(&g), eps.into());
        let (gu, gcb, rows) = matrix(ctx, &mut rng, 2 * i, &norm2);
        let (gate, up): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|r| (r[0], r[1])).unzip();
        let mid = swiglu_f64(&gate, &up);
        let (down, dcb, mut final_x) = matrix(ctx, &mut rng, h, &mid);
        assert_eq!((gcb, dcb), ((i * h) as u32, (h * i / 2) as u32));
        final_x.iter_mut().zip(sum).for_each(|(d, s)| *d += s);
        let norm1 = rmsnorm_f64(&final_x, &doubles(&ng), eps.into());
        refs = [final_x, norm2, mid, norm1];
        let ob = upload(ctx, &o);
        let gb = upload(ctx, &g);
        let ngb = upload(ctx, &ng);
        params.push([
            ob.device_ptr(),
            dx.device_ptr() + 128,
            gb.device_ptr(),
            d2.device_ptr() + 128,
            gu.device_ptr(),
            dm.device_ptr() + 128,
            down.device_ptr(),
            ngb.device_ptr(),
            d1.device_ptr() + 128,
        ]);
        inputs.push([ob, gb, gu, down, ngb]);
    }
    let counters = upload(ctx, &[0u32; 4]);
    let cp = counters.device_ptr();
    let (gcb, dcb) = ((i * h) as u32, (h * i / 2) as u32);
    let (hu, iu, two, one) = (h as u32, i as u32, (2 * i) as u32, 1u32);
    let (fm, fi, rm, ri) = if h == 4096 {
        let (f, b) = build_residual_add_rmsnorm_f32_cubin();
        let (r, c) = build_rmsnorm_f32_cubin();
        (f, b, r, c)
    } else {
        let (f, b) = build_residual_add_rmsnorm_f32_vec4_cubin(h);
        let (r, c) = build_rmsnorm_f32_vec4_cubin(h);
        (f, b, r, c)
    };
    let threads = fm.max_threads_per_block;
    let first = load(ctx, fm, fi);
    let last = load(ctx, rm, ri);
    let (pm, pi, pc) = select_w4a16_qpn_k32_gemv_cubin(2 * i, h, true);
    let paired = load(ctx, pm, pi);
    let (dmf, di, dc) = build_w4a16_qpn_k32_gemv_add_cubin(h, i);
    let residual = load(ctx, dmf, di);
    println!("control normB={threads} paired={pc:?} down={dc:?}");
    let s = stream.as_raw();
    stream.begin_capture().unwrap();
    unsafe {
        for &[op, xp, gp, n2, wp, mp, dp, ngp, n1] in &params {
            first
                .launch(
                    [1; 3],
                    [threads, 1, 1],
                    0,
                    s,
                    &mut args![op, xp, gp, xp, n2, one, hu, eps],
                )
                .unwrap();
            paired
                .launch(
                    pc.grid,
                    pc.block,
                    0,
                    s,
                    &mut args![n2, wp, mp, two, hu, gcb, hu],
                )
                .unwrap();
            residual
                .launch(
                    dc.grid,
                    dc.block,
                    0,
                    s,
                    &mut args![mp, dp, xp, hu, iu, dcb, iu],
                )
                .unwrap();
            last.launch(
                [1; 3],
                [threads, 1, 1],
                0,
                s,
                &mut args![xp, ngp, n1, one, hu, eps],
            )
            .unwrap();
        }
    }
    let control = stream.end_capture().unwrap().instantiate().unwrap();
    stream.begin_capture().unwrap();
    unsafe {
        let mut args = params
            .iter()
            .flatten()
            .map(|v| ptr::from_ref(v).cast_mut().cast::<c_void>())
            .collect::<Vec<_>>();
        args.extend(args![cp, candidate.grid]);
        candidate.launch(&stream, &mut args);
    }
    let mpk = stream.end_capture().unwrap().instantiate().unwrap();
    let single = (layers > 1).then(|| session.load(&code::build(hu, iu, 1), 1));
    let mut graphs = vec![control, mpk];
    if let Some(kernel) = &single {
        stream.begin_capture().unwrap();
        for &[op, xp, gp, n2, wp, mp, dp, ngp, n1] in &params {
            unsafe {
                kernel.launch(
                    &stream,
                    &mut args![op, xp, gp, n2, wp, mp, dp, ngp, n1, cp, kernel.grid],
                );
            }
        }
        graphs.push(stream.end_capture().unwrap().instantiate().unwrap());
    }
    let mut baseline: Vec<Vec<f64>> = Vec::new();
    let mut prior = Vec::new();
    for replay in 0..=101 {
        let mode = usize::from(replay > 0);
        dx.copy_from(&seed).unwrap();
        d2.copy_from(&poison_h).unwrap();
        dm.copy_from(&poison_i).unwrap();
        d1.copy_from(&poison_h).unwrap();
        graphs[mode].launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let mut counts = [0u32; 4];
        counters.copy_to(&mut counts).unwrap();
        assert_eq!(
            counts,
            [
                replay * candidate.grid * layers as u32,
                replay * candidate.grid * layers as u32,
                replay * candidate.grid * layers as u32,
                0
            ]
        );
        let out = [&dx, &d2, &dm, &d1].map(read);
        if replay < 2 {
            for (j, v) in out.iter().enumerate() {
                let actual = doubles(v);
                let err = error_report(&refs[j], &actual);
                let cmp = if mode == 0 {
                    0.
                } else {
                    error_report(&baseline[j], &actual).l2_rel
                };
                println!(
                    "accuracy mode={mode} out={j} l2={:.9e} vs_control={cmp:.9e} nf={}",
                    err.l2_rel, err.non_finite_count
                );
                assert!(err.l2_rel <= 5e-4 && err.non_finite_count == 0 && cmp <= 5e-4);
                if mode == 0 {
                    baseline.push(actual);
                }
            }
        }
        let bits = out.map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>());
        if replay == 1 {
            prior = bits.to_vec();
        } else if replay > 1 {
            assert_eq!(prior, bits);
        }
    }
    println!("101 MPK replays bitwise repeatable, guards and counters intact");
    if graphs.len() == 3 {
        dx.copy_from(&seed).unwrap();
        graphs[2].launch(&stream).unwrap();
        stream.synchronize().unwrap();
        for (j, v) in [&dx, &d2, &dm, &d1].map(read).iter().enumerate() {
            let e = error_report(&refs[j], &doubles(v));
            assert!(e.non_finite_count == 0 && e.l2_rel <= 5e-4);
        }
    }
    // Disjoint 16 MiB of weight codes read by the paired kernel before each timed graph.
    let cn = (32 * 1024 * 1024 / hu).next_multiple_of(32);
    let ccb = cn * hu / 2;
    let cold = upload(ctx, &vec![0u8; ccb as usize + (cn as usize * h / 128) * 2]);
    let scratch = ctx.alloc(cn as usize * 2).unwrap();
    let cx = upload(ctx, &x);
    let (cw, cy, cxp) = (cold.device_ptr(), scratch.device_ptr(), cx.device_ptr());
    let condition = || unsafe {
        paired
            .launch(
                [cn / 32 * pc.sub_k, 1, 1],
                pc.block,
                0,
                s,
                &mut args![cxp, cw, cy, cn, hu, ccb, hu],
            )
            .unwrap()
    };
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(700) {
        for _ in 0..16 {
            condition();
        }
        stream.synchronize().unwrap();
    }
    let mut samples = vec![Vec::new(); graphs.len()];
    let mut last_clock = (0, 0, 0);
    for round in 0..2048 {
        let mut times = vec![0.; graphs.len()];
        let mut qualified = true;
        for step in 0..graphs.len() {
            let mode = (round + step) % graphs.len();
            dx.copy_from(&seed).unwrap();
            last_clock = session.sample();
            qualified &= last_clock == (1380, 0, 250000);
            for _ in 0..4 {
                condition();
            }
            let t = CudaTimer::start(&stream).unwrap();
            graphs[mode].launch(&stream).unwrap();
            times[mode] = t.elapsed_ms().unwrap() * 1000.;
            qualified &= session.sample() == (1380, 0, 250000);
        }
        if qualified && round >= 12 {
            for (s, t) in samples.iter_mut().zip(times) {
                s.push(t);
            }
        }
        if samples[0].len() == 101 {
            break;
        }
    }
    let mut counts = [0u32; 4];
    counters.copy_to(&mut counts).unwrap();
    assert_eq!(counts[3], 0);
    let count = samples[0].len();
    println!("qualified={count} last telemetry={last_clock:?}");
    assert!(count >= 63);
    let med: Vec<_> = samples
        .into_iter()
        .map(|mut v| {
            v.sort_by(f32::total_cmp);
            (v[(count - 1) / 2] + v[count / 2]) * 0.5
        })
        .collect();
    if layers > 1 {
        println!("four single MPK nodes {:.6} us", med[2]);
    }
    println!(
        "H={h} I={i} layers={layers} control_us={:.6} mpk_us={:.6}",
        med[0], med[1]
    );
}
fn main() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let session = driver::Session::new(&ctx, dev.ordinal);
    assert_eq!(session.sample().2, 250000);
    for (h, i) in [(1024, 3072), (4096, 12288), (5120, 17408)] {
        experiment(&ctx, &session, h, i, 1);
        experiment(&ctx, &session, h, i, 4);
    }
}
