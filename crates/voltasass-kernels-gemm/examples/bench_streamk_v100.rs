//! Isolated Wave 29A Stream-K experiment. Run in release mode on the V100.
#[path = "streamk/code.rs"]
mod code;
#[path = "streamk/driver.rs"]
mod driver;
use std::{
    ffi::c_void,
    process::Command,
    ptr,
    time::{Duration, Instant},
};
use voltasass_core::KernelManifest;
use voltasass_kernels_gemm::*;
use voltasass_pack::{fp16::f16_to_f64, pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::*;
use voltasass_verify::{error_report, swiglu_f64};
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

fn inspect(
    ctx: &CudaContext,
    session: &driver::Session,
    m: KernelManifest,
    bytes: Vec<u8>,
    striped: bool,
) -> CudaFunction {
    let path = std::env::temp_dir().join(format!("wave29-{}.cubin", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let out = Command::new("cuobjdump")
        .args(["-elf", "-sass"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let sass = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success()
            && out.stderr.is_empty()
            && !sass.contains("INVALID")
            && !sass.contains(".word")
    );
    for op in ["LDG.E.128", "LOP3", "HADD2", "FFMA", "EIATTR_REGCOUNT"] {
        assert!(sass.contains(op), "{op}");
    }
    if striped {
        for op in [
            "ATOMG.E.ADD.STRONG.GPU",
            "MEMBAR.ALL.GPU",
            "SHFL.IDX",
            "CCTL.IVALL",
        ] {
            assert!(sass.contains(op), "{op}");
        }
    }
    let active = session.occupancy(&bytes, &m.name);
    let regs = m.reg_count;
    let f = load(ctx, m, bytes);
    assert_eq!(f.get_num_regs().unwrap(), regs as i32);
    assert!(regs <= 102);
    println!("striped={striped} regs={regs} active={active}");
    f
}
fn experiment(
    ctx: &CudaContext,
    session: &driver::Session,
    n: usize,
    k: usize,
    paired: bool,
    layers: usize,
) {
    println!("shape n={n} k={k} paired={paired}");
    let mut rng = Rng(93247);
    let x = rng.floats(k);
    let dx = upload(ctx, &x);
    let (weight, cb, rows) = matrix(ctx, &mut rng, n, &doubles(&x));
    let oracle = if paired {
        let (g, u): (Vec<_>, Vec<_>) = rows.chunks_exact(2).map(|r| (r[0], r[1])).unzip();
        swiglu_f64(&g, &u)
    } else {
        rows
    };
    let poison = guarded(&vec![f32::NAN; oracle.len()]);
    let mut y = upload(ctx, &poison);
    let stream = ctx.create_stream().unwrap();
    let (m, img, config) = select_w4a16_qpn_k32_gemv_cubin(n, k, paired);
    assert_eq!((config.warps, config.sub_k), (4, 2));
    let plans = [320, 400].map(|p| code::plan(n, k, p));
    for p in &plans {
        println!(
            "slots={} partial_bytes={} descriptors={}",
            p.slots,
            p.slots * 132,
            p.words.len() * 4
        );
    }
    let (sm, si) = code::build(m.clone(), &img, k as u32);
    let candidate = inspect(ctx, session, sm, si, true);
    let prod = inspect(ctx, session, m, img, false);
    let descriptors = plans.each_ref().map(|p| upload(ctx, &p.words));
    let scratch = plans
        .each_ref()
        .map(|p| upload(ctx, &guarded(&vec![0.; p.slots * 33])));
    let (xp, wp, yp) = (dx.device_ptr(), weight.device_ptr(), y.device_ptr() + 128);
    let (nu, ku) = (n as u32, k as u32);
    let launch = |mode: usize| unsafe {
        let mut args = args![xp, wp, yp, nu, ku, cb, ku];
        if mode == 0 {
            prod.launch([nu / 16, 1, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)
                .unwrap();
        } else {
            let i = mode - 1;
            let (d, s) = (descriptors[i].device_ptr(), scratch[i].device_ptr() + 128);
            candidate
                .launch(
                    [[320, 400][i], 1, 1],
                    [128, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut args![xp, wp, yp, nu, ku, cb, ku, d, s],
                )
                .unwrap();
        }
    };
    let graphs = [1, 8].map(|len| {
        [0, 1, 2].map(|mode| {
            stream.begin_capture().unwrap();
            for _ in 0..len {
                launch(mode);
            }
            stream.end_capture().unwrap().instantiate().unwrap()
        })
    });
    let mut baseline = Vec::new();
    for mode in 0..3 {
        let mut bits = Vec::new();
        for replay in 0..if mode == 0 { 1 } else { 101 } {
            y.copy_from(&poison).unwrap();
            // Pageable host writes may return after staging on the default stream.
            ctx.synchronize().unwrap();
            graphs[0][mode].launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let out = read(&y);
            if mode > 0 {
                assert!(read(&scratch[mode - 1])
                    .chunks_exact(33)
                    .all(|s| s[32].to_bits() == 0));
            }
            if replay == 0 {
                let actual = doubles(&out);
                if mode == 0 {
                    baseline = actual.clone();
                }
                let e = error_report(&oracle, &actual);
                let d = error_report(&baseline, &actual);
                println!(
                    "mode={mode} l2={:.9e} vs_prod={:.9e} nonfinite={}",
                    e.l2_rel, d.l2_rel, e.non_finite_count
                );
                assert!(e.non_finite_count == 0 && e.l2_rel <= 5e-4 && d.l2_rel <= 5e-4);
                bits = out.into_iter().map(f32::to_bits).collect();
            } else {
                for (j, (&v, &b)) in out.iter().zip(&bits).enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        b,
                        "row={j} value={v} initial={} oracle={} replay={replay} mode={mode}",
                        f32::from_bits(b),
                        oracle[j]
                    );
                }
            }
        }
    }
    // Disjoint projection streams over at least 16 MiB before each timing.
    let cn = (32 * 1024 * 1024 / ku).next_multiple_of(32);
    let ccb = cn * ku / 2;
    let cold = upload(ctx, &vec![0u8; (ccb + cn * ku / 64) as usize]);
    let cy = ctx.alloc(cn as usize * 4).unwrap();
    let (cw, cp) = (cold.device_ptr(), cy.device_ptr());
    let condition = || unsafe {
        prod.launch(
            [cn / 16, 1, 1],
            [128, 1, 1],
            0,
            stream.as_raw(),
            &mut args![xp, cw, cp, cn, ku, ccb, ku],
        )
        .unwrap();
    };
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(700) {
        for _ in 0..16 {
            condition();
        }
        stream.synchronize().unwrap();
    }
    let bytes = weight.size_bytes() + dx.size_bytes() + oracle.len() * 4;
    for (g, len) in [1, 8].into_iter().enumerate() {
        let mut samples = [vec![], vec![], vec![]];
        let mut telemetry = (0, 0, 0);
        for round in 0..2048 {
            let mut times = [0.; 3];
            let mut qualified = true;
            for step in 0..3 {
                let mode = (round + step) % 3;
                for _ in 0..4 {
                    condition();
                }
                telemetry = session.sample();
                qualified &= telemetry == (1380, 0, 250000);
                let timer = CudaTimer::start(&stream).unwrap();
                graphs[g][mode].launch(&stream).unwrap();
                times[mode] = timer.elapsed_ms().unwrap() * 1000. / len as f32;
                qualified &= session.sample() == (1380, 0, 250000);
            }
            if qualified && round >= 12 {
                for (s, t) in samples.iter_mut().zip(times) {
                    s.push(t);
                }
            }
            if samples[0].len() == 63 {
                break;
            }
        }
        let count = samples[0].len();
        assert_eq!(count, 63, "last sample {telemetry:?}");
        let med = samples.map(|mut s| {
            s.sort_by(f32::total_cmp);
            s[count / 2]
        });
        for (i, t) in med.into_iter().enumerate() {
            println!("n={n} launches={len} retained={count} mode={i} us={t:.6} GBps={:.3} delta_us={:.6} savings_ms={:.6}",bytes as f64/(t as f64*1000.),med[0]-t,(med[0]-t)*layers as f32/1000.);
        }
    }
}
fn main() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let session = driver::Session::new(&ctx, dev.ordinal);
    assert_eq!(session.sample().2, 250000);
    for (n, k, p, l) in [
        (34816, 5120, true, 64),
        (16480, 5120, false, 48),
        (14336, 5120, false, 16),
        (24576, 4096, true, 36),
    ] {
        experiment(&ctx, &session, n, k, p, l);
    }
}
