//! Wave 37A hardware parity, raw SM70 disassembly, and same-stream event timing.
use std::{ffi::c_void, process::Command, ptr};
use voltasass_core::KernelManifest;
use voltasass_kernels_gemm::*;
use voltasass_pack::{
    fp16::{f16_to_f32, f32_to_f16},
    pack_q4s_qpn, repack_k16_to_k32,
};
use voltasass_runtime::*;

type Image = (KernelManifest, Vec<u8>);
#[derive(Clone, Copy, Debug)]
enum Mode {
    Plain,
    Paired,
    Hc,
}
impl Mode {
    fn multi(self, m: u32) -> Image {
        match self {
            Self::Plain => build_w4a16_qpn_k32_multivec_cubin(m),
            Self::Paired => build_w4a16_qpn_k32_multivec_paired_swiglu_cubin(m),
            Self::Hc => build_w4a16_qpn_k32_multivec_hc_down_cubin(m),
        }
    }
    fn serial(self) -> Image {
        match self {
            Self::Plain => build_w4a16_qpn_k32_gemv_cubin(),
            Self::Paired => build_w4a16_qpn_k32_paired_swiglu_cubin(),
            Self::Hc => build_qwen4_k32_hc_down_cubin(),
        }
    }
    fn tiles(self, serial: bool) -> u32 {
        match self {
            Self::Plain => 1,
            Self::Paired => 2,
            Self::Hc if serial => 4,
            Self::Hc => 8,
        }
    }
}

struct Kernel {
    f: CudaFunction,
    threads: u32,
}
impl Kernel {
    fn load(ctx: &CudaContext, (s, i): Image) -> Self {
        let f = unsafe { ctx.load_trusted_cubin(&i).unwrap() }
            .get_function(&s.name)
            .unwrap();
        Self {
            f,
            threads: s.max_threads_per_block,
        }
    }
    fn launch(&self, s: &CudaStream, grid: u32, p: [u64; 3], v: [u32; 4]) {
        let mut args = [ptr::null_mut::<c_void>(); 7];
        for (dst, val) in args[..3].iter_mut().zip(&p) {
            *dst = ptr::from_ref(val).cast_mut().cast();
        }
        for (dst, val) in args[3..].iter_mut().zip(&v) {
            *dst = ptr::from_ref(val).cast_mut().cast();
        }
        unsafe {
            self.f
                .launch([grid, 1, 1], [self.threads, 1, 1], 0, s.as_raw(), &mut args)
                .unwrap();
        }
    }
}

fn time(s: &CudaStream, mut run: impl FnMut()) -> f64 {
    for _ in 0..3 {
        run();
    }
    s.synchronize().unwrap();
    let mut samples = [0.; 11];
    for sample in &mut samples {
        let timer = CudaTimer::start(s).unwrap();
        run();
        *sample = f64::from(timer.elapsed_ms().unwrap()) * 1000.;
    }
    samples.sort_by(f64::total_cmp);
    samples[5]
}
fn upload<T: DeviceScalar>(ctx: &CudaContext, x: &[T]) -> DeviceBuffer {
    let mut d = ctx.alloc(size_of_val(x)).unwrap();
    d.copy_from(x).unwrap();
    d
}
fn audit() {
    for mode in [Mode::Plain, Mode::Paired, Mode::Hc] {
        for m in 1..=8 {
            let (s, i) = mode.multi(m);
            let path = std::env::temp_dir().join(format!("w37-{}.cubin", std::process::id()));
            std::fs::write(&path, i).unwrap();
            let d = Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            let sass = String::from_utf8_lossy(&d.stdout);
            assert!(
                d.status.success()
                    && d.stderr.is_empty()
                    && sass.matches("LDG.E.128.GPU R32, [R14").count()
                        == if matches!(mode, Mode::Hc) { 4 } else { 8 }
                    && sass.matches("LDG.E.U16.GPU R28, [R16]").count() == 1
                    && sass.contains("FFMA")
                    && sass.contains(&format!("register count: {}", s.reg_count))
                    && ["INVALID", ".word", " LDL", " STL", "HMMA"]
                        .iter()
                        .all(|op| !sass.contains(op)),
                "{} {}",
                s.name,
                String::from_utf8_lossy(&d.stderr)
            );
            println!(
                "audit {mode:?} {m} {} {}",
                s.reg_count, s.static_shared_bytes
            );
        }
    }
}

fn witness(ctx: &CudaContext, s: &CudaStream) {
    let (m, n, k) = (2usize, 32usize, 128usize);
    let mut q = vec![8; n * k];
    q[0] = 9;
    q[2] = 9;
    q[k + 1] = 9;
    let pack = repack_k16_to_k32(&pack_q4s_qpn(&q, &vec![0x3c00; n], n, k, 128).unwrap()).unwrap();
    let mut a = vec![0.; m * k];
    for row in a.chunks_exact_mut(k) {
        row[..3].copy_from_slice(&[1., 1.0003, 0.0001]);
    }
    let (multi, _) = run_w4a16_qpn_k32_multivec(ctx, s, &pack, &a, m).unwrap();
    let (half, _) = run_w4a16_qpn_k32_hmma_gemm(
        ctx,
        s,
        &pack,
        &a.iter().copied().map(f32_to_f16).collect::<Vec<_>>(),
        m,
    )
    .unwrap();
    let da = upload(ctx, &a);
    let w = upload(ctx, pack.payload());
    let y = ctx.alloc(m * n * 4).unwrap();
    ctx.synchronize().unwrap();
    let serial = Kernel::load(ctx, Mode::Plain.serial());
    for row in 0..m {
        serial.launch(
            s,
            1,
            [
                da.device_ptr() + (row * k * 4) as u64,
                w.device_ptr(),
                y.device_ptr() + (row * n * 4) as u64,
            ],
            [
                n as u32,
                k as u32,
                pack.manifest().code_bytes as u32,
                k as u32,
            ],
        );
    }
    s.synchronize().unwrap();
    let mut reference = vec![0.; m * n];
    y.copy_to(&mut reference).unwrap();
    assert_eq!(reference, multi);
    assert!(
        multi[0] < multi[1] && half[0] > half[1],
        "{:?} {:?}",
        &multi[..2],
        &half[..2]
    );
    println!(
        "witness serial {:?} multi {:?} FP16 HMMA {:?}",
        &reference[..2],
        &multi[..2],
        &half[..2]
    );
}

fn shape(ctx: &CudaContext, s: &CudaStream, n: u32, k: u32, mode: Mode, ms: &[u32]) {
    let pk = k.next_multiple_of(128);
    let pn = n.next_multiple_of(32);
    let codes = pn * pk / 2;
    let mut w = vec![0u8; codes as usize + (pn * pk / 64) as usize];
    let mut state = 17u32;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for bytes in w[..codes as usize].chunks_exact_mut(4) {
        bytes.copy_from_slice(&rand().to_le_bytes());
    }
    for scale in w[codes as usize..].chunks_exact_mut(2) {
        scale.copy_from_slice(&(0x2400u16 + (rand() % 2048) as u16).to_le_bytes());
    }
    let dw = upload(ctx, &w);
    drop(w);

    let x: Vec<f32> = (0..8 * k)
        .map(|_| rand() as i32 as f32 / i32::MAX as f32)
        .collect();
    let da = upload(ctx, &x);
    let mut padded = vec![0.; (8 * pk) as usize];
    for (to, from) in padded
        .chunks_exact_mut(pk as usize)
        .zip(x.chunks_exact(k as usize))
    {
        to[..k as usize].copy_from_slice(from);
    }
    let ds = upload(ctx, &padded);
    let y = ctx.alloc((n * 8 * 4) as usize).unwrap();
    let len = if matches!(mode, Mode::Paired) {
        n / 2
    } else {
        n
    };
    let serial = Kernel::load(ctx, mode.serial());
    let hmma = Kernel::load(ctx, build_w4a16_qpn_k32_hmma_compensated_cubin());
    ctx.synchronize().unwrap();
    let launch_serial = |row: u32| {
        serial.launch(
            s,
            n.div_ceil(32) * mode.tiles(true),
            [
                ds.device_ptr() + u64::from(row * pk * 4),
                dw.device_ptr(),
                y.device_ptr() + u64::from(row * len * 4),
            ],
            [n, k, codes, pk],
        )
    };
    let serial_us = time(s, || launch_serial(0));
    for row in 0..8 {
        launch_serial(row);
    }
    s.synchronize().unwrap();
    let mut ref_full = vec![0f32; (8 * n) as usize];
    y.copy_to(&mut ref_full).unwrap();
    for &m in ms {
        let mut halves = Vec::with_capacity((2 * m * pk) as usize);
        let input = &padded[..(m * pk) as usize];
        halves.extend(input.iter().copied().map(f32_to_f16));
        halves.extend(
            input
                .iter()
                .map(|&v| f32_to_f16(v - f16_to_f32(f32_to_f16(v)))),
        );
        let dh = upload(ctx, &halves);
        let kernel = Kernel::load(ctx, mode.multi(m));
        ctx.synchronize().unwrap();
        let hmma_us = time(s, || {
            hmma.launch(
                s,
                n.div_ceil(32),
                [dh.device_ptr(), dw.device_ptr(), y.device_ptr()],
                [m, n, pk, codes],
            )
        });
        let us = time(s, || {
            kernel.launch(
                s,
                n.div_ceil(32) * mode.tiles(false),
                [da.device_ptr(), dw.device_ptr(), y.device_ptr()],
                [n, k, codes, pk],
            )
        });
        let mut actual = vec![0f32; (8 * n) as usize];
        y.copy_to(&mut actual).unwrap();
        let mut max = 0f32;
        let mut err = 0.;
        let mut norm = 0.;
        let mut diffs = 0;
        for (&a, &b) in actual[..(m * len) as usize].iter().zip(&ref_full) {
            assert!(a.is_finite() && b.is_finite());
            if a.to_bits() != b.to_bits() {
                diffs += 1;
            }
            max = max.max((a - b).abs());
            err += f64::from(a - b).powi(2);
            norm += f64::from(b).powi(2);
        }
        let rel = (err / norm).sqrt();
        println!("result {mode:?} {n} {k} {m} {serial_us:.3} {us:.3} {hmma_us:.3} {max:e} {rel:e} {diffs}");
        assert_eq!(diffs, 0, "{:?} {:?}", &actual[..6], &ref_full[..6]);
    }
}
fn main() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    println!("device {}", dev.name);
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let s = ctx.create_stream().unwrap();
    witness(&ctx, &s);
    for mode in [Mode::Plain, Mode::Paired] {
        shape(&ctx, &s, 34, 133, mode, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
    shape(&ctx, &s, 128, 2048, Mode::Plain, &[6, 7, 8]);
    shape(&ctx, &s, 128, 2048, Mode::Paired, &[6, 7, 8]);
    shape(&ctx, &s, 256, 8192, Mode::Hc, &[1, 2, 3, 4, 5, 6, 7, 8]);
    for (n, k, mode) in [
        (260, 8192, Mode::Hc),
        (12288, 2048, Mode::Plain),
        (248320, 2048, Mode::Plain),
        (12288, 5120, Mode::Plain),
        (17408, 5120, Mode::Paired),
        (34816, 5120, Mode::Paired),
    ] {
        shape(&ctx, &s, n, k, mode, &[1, 2, 3, 4, 5]);
    }
    audit();
}
