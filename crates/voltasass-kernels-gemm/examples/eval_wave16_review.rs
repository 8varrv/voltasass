//! Run from the workspace root in release mode. Pass "probe" for the semantics probe.
//! Benchmark stdout contains verification rows, timing medians and UTC epoch-ms intervals.
use std::{
    error::Error,
    ffi::c_void,
    fs,
    mem::size_of_val,
    ptr,
    time::{SystemTime, UNIX_EPOCH},
};
use voltasass_kernels_gemm::build_w4a16_subtile_cubin;
use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
use voltasass_runtime::*;
use voltasass_verify::{error_report, gemm_f64_from_vpack, swiglu_f64};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const BUNDLE: &str = "results/Wave16_SM70_review/Wave16_SM70_review";
const VARIANTS: [&str; 6] = [
    "A_original",
    "B_control",
    "C_control",
    "D_control",
    "E_bank",
    "F_refill2",
];
const LEGACY: &str = "crates/voltasass-kernels-gemm/target/wave16-audit/before/248320-5120-0-8-1-w4a16_qpn_splitk.cubin";
const GUARD: usize = 32;

fn hash(bytes: &[u8]) -> String {
    cubin_sha256(bytes)
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect()
}
fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> Result<DeviceBuffer> {
    let mut b = ctx.alloc(size_of_val(data))?;
    b.copy_from(data)?;
    Ok(b)
}
fn load(ctx: &CudaContext, img: &[u8], name: &str) -> Result<CudaFunction> {
    // Only the supplied SM70 review images and the identified local builders/archive are used.
    Ok(unsafe { ctx.load_trusted_cubin(img)? }.get_function(name)?)
}
struct Args {
    pointers: [u64; 3],
    dims: [u32; 4],
}
impl Args {
    // All callers keep their buffers alive and synchronize before reading or releasing them.
    fn launch(&self, f: &CudaFunction, grid: u32, block: u32, s: &CudaStream) -> Result<()> {
        fn arg<T>(v: &T) -> *mut c_void {
            ptr::from_ref(v).cast_mut().cast()
        }
        let [a, b, c] = &self.pointers;
        let [n, k, code, pk] = &self.dims;
        let mut args = [arg(a), arg(b), arg(c), arg(n), arg(k), arg(code), arg(pk)];
        unsafe {
            f.launch([grid, 1, 1], [block, 1, 1], 0, s.as_raw(), &mut args)?;
        }
        Ok(())
    }
}
fn probe(ctx: &CudaContext, s: &CudaStream, dev: &DeviceInfo) -> Result<()> {
    let img = fs::read(format!(
        "{BUNDLE}/precision_probe/hfma_f32_semantics_sm70.cubin"
    ))?;
    let sha = hash(&img);
    assert_eq!(
        sha,
        "9399daa33e55854cd6a02823ac32b756d9866e2ec380dd42771d179555cbb70f"
    );
    let f = load(ctx, &img, "w4a16_qpn_k32_gemv")?;
    let mut input = ctx.alloc(16)?;
    let mut output = ctx.alloc(8)?;
    let args = Args {
        pointers: [input.device_ptr(), 0, output.device_ptr()],
        dims: [0; 4],
    };
    let step = 1.0f32 / 4096.;
    let cases = [
        ("retain_A", 1. + step, 1, 0.),
        ("retain_C", 0., 1, 1. + step),
        ("product_q7", 1. + 1. / 1024., 7, 0.),
        ("cancel_A", 1. + step, 1, -1.),
        ("cancel_C", -1., 1, 1. + step),
        ("rounding_A", 1. + 3. * step, 1, -1.),
        ("rounding_C", -1., 1, 1. + 3. * step),
        ("half_subnormal", 2f32.powi(-20), 1, 0.),
        ("below_half_min", 2f32.powi(-25), 1, 0.),
        ("above_half_max_C", 0., 1, 65536.),
    ];
    let mut records = Vec::new();
    let (mut controls, mut matches) = (true, true);
    for (name, a, q, c) in cases {
        let q16 = if q == 1 { 0x3c00 } else { 0x4700 };
        let expect = a.mul_add(q as f32, c).to_bits();
        input.copy_from(&[a.to_bits(), q16 | (q16 << 16), c.to_bits(), 0])?;
        output.copy_from(&[0xccccccccu32; 2])?;
        ctx.synchronize()?;
        args.launch(&f, 1, 128, s)?;
        s.synchronize()?;
        let mut words = [0u32; 2];
        output.copy_to(&mut words)?;
        let [mixed, ffma] = words;
        let (pass, same) = (ffma == expect, mixed == ffma);
        controls &= pass;
        matches &= same;
        let (a, c) = (f64::from(a), f64::from(c));
        records.push(format!(
            r#"    {{"name":"{name}", "A":{a}, "q":{q}, "C":{c},
     "expected_FP32":"0x{expect:08x}", "observed_HFMA2_F32":"0x{mixed:08x}",
     "observed_FFMA":"0x{ffma:08x}", "reference_pass":{pass}, "mixed_matches_FP32":{same}}}"#
        ));
    }
    let records = records.join(",\n");
    let json = format!(
        r#"{{
  "device":"{}", "device_index":{}, "compute_capability":[7,0],
  "probe_sha256":"{sha}",
  "cases":[
{records}
  ],
  "all_FFMA_references_pass":{controls}, "all_mixed_match_FP32":{matches}
}}
"#,
        dev.name, dev.ordinal
    );
    fs::write("results/hfma_probe_results.json", json)?;
    Ok(())
}

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn signed(&mut self) -> f32 {
        self.next() as i32 as f32 / i32::MAX as f32
    }
}
struct Conditioner {
    f: CudaFunction,
    args: Args,
    _buffers: [DeviceBuffer; 3],
}
impl Conditioner {
    fn new(ctx: &CudaContext) -> Result<Self> {
        let (n, k) = (34816u32, 5120u32);
        let mut rng = Rng(0x393024ab);
        let codes = n * k / 2;
        let bytes = codes + n * (k / 128) * 2;
        let mut payload: Vec<u8> = (0..codes).map(|_| rng.next() as u8).collect();
        for _ in 0..n * (k / 128) {
            payload.extend((0x2400 + (rng.next() & 2047) as u16).to_le_bytes());
        }
        assert_eq!(bytes, 91_914_240);
        let a = upload(ctx, &(0..k).map(|_| rng.signed()).collect::<Vec<_>>())?;
        let w = upload(ctx, &payload)?;
        let c = ctx.alloc(n as usize * 2)?;
        let (m, img) = build_w4a16_subtile_cubin(8, 1, true);
        let f = load(ctx, &img, &m.name)?;
        Ok(Self {
            args: Args {
                pointers: [a.device_ptr(), w.device_ptr(), c.device_ptr()],
                dims: [n, k, codes, k],
            },
            f,
            _buffers: [a, w, c],
        })
    }
    fn run(&self, s: &CudaStream) -> Result<()> {
        for _ in 0..8 {
            self.args.launch(&self.f, 1088, 256, s)?;
        }
        Ok(())
    }
}
struct Variant {
    name: &'static str,
    f: CudaFunction,
    args: Args,
    grid: u32,
    block: u32,
}
fn epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
fn bench(
    ctx: &CudaContext,
    s: &CudaStream,
    cold: &Conditioner,
    key: &str,
    n: usize,
    k: usize,
) -> Result<()> {
    let paired = key == "paired_swiglu";
    let residual = key == "down_residual";
    let lm = key == "lm_head";
    let mut rng = Rng(17790703);
    let codes: Vec<_> = (0..n * k).map(|_| (rng.next() & 15) as u8).collect();
    let scales: Vec<_> = (0..n * (k / 128))
        .map(|_| 0x2400 + (rng.next() & 2047) as u16)
        .collect();
    let pack = pack_q4s_qpn(&codes, &scales, n, k, 128)?;
    drop(codes);
    let act: Vec<_> = (0..k).map(|_| rng.signed()).collect();
    let a = upload(ctx, &act)?;
    let mut expected = gemm_f64_from_vpack(&act, &pack, 1);
    if paired {
        let (g, u): (Vec<_>, Vec<_>) = expected.chunks_exact(2).map(|p| (p[0], p[1])).unzip();
        expected = swiglu_f64(&g, &u);
    }
    let len = expected.len();
    let mut init = vec![0x7fc0a55au32; len + 2 * GUARD];
    if residual {
        for (val, word) in expected.iter_mut().zip(&mut init[GUARD..GUARD + len]) {
            let r = rng.signed();
            *val += f64::from(r);
            *word = r.to_bits();
        }
    }
    let mut out = upload(ctx, &init)?;
    let cp = out.device_ptr() + 4 * GUARD as u64;
    let code_bytes = pack.manifest().code_bytes as u32;
    let bytes = pack.payload().len();
    let old = if lm {
        Some(upload(ctx, pack.payload())?)
    } else {
        None
    };
    let w = upload(ctx, repack_k16_to_k32(&pack)?.payload())?;
    drop(pack);
    let symbol = if paired {
        "w4a16_qpn_k32_paired_swiglu"
    } else if residual {
        "w4a16_qpn_k32_gemv_add"
    } else {
        "w4a16_qpn_k32_gemv"
    };
    let names: &[&'static str] = if lm {
        &["K32_N16_W4", "K16_N32_W8"]
    } else {
        &VARIANTS
    };
    let mut variants = Vec::new();
    let mut baseline = None;
    for &name in names {
        let legacy = name == "K16_N32_W8";
        let path = if legacy {
            LEGACY.to_owned()
        } else {
            let (stem, suffix) = if lm {
                ("gdn_store", "A_original")
            } else {
                (key, name)
            };
            format!("{BUNDLE}/variants/wave16_k32_{stem}__{suffix}.cubin")
        };
        let img = fs::read(path)?;
        let sha = hash(&img);
        if legacy {
            assert_eq!(
                sha,
                "d5a8558b06c81177968625e13d867783b23ebf7cfca8f523293e9f4a218e8c17"
            );
        }
        let f = load(ctx, &img, if legacy { "w4a16_qpn_splitk" } else { symbol })?;
        let wp = if legacy {
            old.as_ref().unwrap().device_ptr()
        } else {
            w.device_ptr()
        };
        let args = Args {
            pointers: [a.device_ptr(), wp, cp],
            dims: [n as u32, k as u32, code_bytes, k as u32],
        };
        let (grid, block) = if legacy {
            (n as u32 / 32, 256)
        } else {
            (n as u32 / 16, 128)
        };
        out.copy_from(&init)?;
        ctx.synchronize()?;
        args.launch(&f, grid, block, s)?;
        s.synchronize()?;
        let mut got = vec![0u32; init.len()];
        out.copy_to(&mut got)?;
        let logical = &got[GUARD..GUARD + len];
        let base = baseline.get_or_insert_with(|| got.clone());
        let diff = logical
            .iter()
            .zip(&base[GUARD..GUARD + len])
            .filter(|(x, y)| x != y)
            .count();
        let mut guard = 0;
        let mut guard_diff = 0;
        for i in (0..GUARD).chain(GUARD + len..init.len()) {
            guard += usize::from(got[i] != init[i]);
            guard_diff += usize::from(got[i] != base[i]);
        }
        let acc = error_report(
            &expected,
            &logical
                .iter()
                .map(|&v| f64::from(f32::from_bits(v)))
                .collect::<Vec<_>>(),
        );
        println!("VERIFY {key} {name} {sha} {bytes} {diff} {guard_diff} {:.9e} {} {guard} {grid} {block}",acc.l2_rel,acc.non_finite_count);
        if (lm || diff == 0)
            && guard == 0
            && guard_diff == 0
            && acc.l2_rel <= 5e-4
            && acc.non_finite_count == 0
        {
            variants.push(Variant {
                name,
                f,
                args,
                grid,
                block,
            });
        }
    }
    let mut times = vec![Vec::new(); variants.len()];
    let start = epoch_ms();
    for round in 0..68 {
        for pos in 0..variants.len() {
            let i = (round + pos) % variants.len();
            let v = &variants[i];
            if residual {
                out.copy_from(&init)?;
                ctx.synchronize()?;
            }
            cold.run(s)?;
            let timer = CudaTimer::start(s)?;
            v.args.launch(&v.f, v.grid, v.block, s)?;
            let us = f64::from(timer.elapsed_ms()?) * 1000.;
            if round >= 5 {
                times[i].push(us);
            }
        }
    }
    println!("INTERVAL {key} {start} {}", epoch_ms());
    for (v, mut samples) in variants.iter().zip(times) {
        samples.sort_by(f64::total_cmp);
        println!(
            "EVENT {key} {} {} {:.6}",
            v.name,
            samples.len(),
            samples[31]
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    let drv = CudaDriver::load()?;
    let dev = drv.find_sm70_device()?;
    assert_eq!(dev.name, "Tesla V100-PCIE-32GB");
    let ctx = drv.retain_primary(dev.ordinal)?;
    let s = ctx.create_stream()?;
    if std::env::args().nth(1).as_deref() == Some("probe") {
        return probe(&ctx, &s, &dev);
    }
    let cold = Conditioner::new(&ctx)?;
    for (key, n, k) in [
        ("gdn_store", 16480, 5120),
        ("paired_swiglu", 34816, 5120),
        ("down_residual", 5120, 17408),
        ("lm_head", 248320, 5120),
    ] {
        bench(&ctx, &s, &cold, key, n, k)?;
    }
    Ok(())
}
