//! Isolate predecessor effects on one fixed-address K32 paired SwiGLU.
#[path = "../src/native.rs"]
mod native;
#[allow(dead_code)]
#[path = "../src/hybrid_ops.rs"]
mod ops;

use std::{error::Error, ffi::c_void, ptr};
use voltasass_kernels_gemm::select_w4a16_qpn_k32_gemv_cubin;
use voltasass_runtime::{CudaDriver, CudaFunction, CudaTimer, RuntimeError};
use voltasass_toolchain::isa::{ldg_hint, stg_hint, CacheHint, Scope, Width};

fn arg<T>(v: &T) -> *mut c_void {
    ptr::from_ref(v).cast_mut().cast()
}

fn main() -> Result<(), Box<dyn Error>> {
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let stream = ctx.create_stream()?;
    let load = |(m, b): (voltasass_core::KernelManifest, Vec<u8>)| {
        ctx.load_cubin(&b)?.get_function(&m.name)
    };
    let n = 34816u32;
    let k = 5120u32;
    let codes = n * k / 2;
    let (manifest, bytes, cfg) = select_w4a16_qpn_k32_gemv_cubin(n as usize, k as usize, true);
    let paired = load((manifest, bytes))?;
    let mut payload = vec![0u8; (codes + n * k / 64) as usize];
    let mut rng = 97439u32;
    for byte in &mut payload[..codes as usize] {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        *byte = rng as u8;
    }
    for scale in payload[codes as usize..].chunks_exact_mut(2) {
        scale.copy_from_slice(&0x2400u16.to_le_bytes());
    }
    let mut weights = ctx.alloc(payload.len())?;
    weights.copy_from(&payload)?;
    let mut cold = ctx.alloc(payload.len())?;
    cold.copy_from(&payload)?;
    let floats = |n, v: f32| {
        let mut buf = ctx.alloc(4 * n)?;
        buf.copy_from(&vec![v; n])?;
        Ok::<_, voltasass_runtime::RuntimeError>(buf)
    };
    let x = floats(k as usize, 0.0625)?;
    let y = floats(n as usize / 2, 0.)?;
    let qkv = floats(16480, 0.03125)?;
    let gates = floats(96, 0.5)?;
    let state = floats(48 * 128 * 128, 0.125)?;
    let mix = floats(6144, 0.)?;
    let norm = floats(128, 1.)?;
    let wp = weights.device_ptr();
    let cp = cold.device_ptr();
    let xp = x.device_ptr();
    let yp = y.device_ptr();
    let probe = |w: &u64| {
        let mut args = [
            arg(&xp),
            arg(w),
            arg(&yp),
            arg(&n),
            arg(&k),
            arg(&codes),
            arg(&k),
        ];
        // Buffers cover the selected shape and remain live through stream completion.
        unsafe { paired.launch(cfg.grid, cfg.block, 0, stream.as_raw(), &mut args) }
    };
    let rec = load(ops::recurrent())?;
    let variants = [
        (
            "no_store",
            Scope::Sys,
            CacheHint::Default,
            CacheHint::Default,
            false,
        ),
        (
            "gpu",
            Scope::Gpu,
            CacheHint::Default,
            CacheHint::Default,
            true,
        ),
        (
            "store_ef",
            Scope::Gpu,
            CacheHint::Default,
            CacheHint::EvictFirst,
            true,
        ),
        (
            "both_ef",
            Scope::Gpu,
            CacheHint::EvictFirst,
            CacheHint::EvictFirst,
            true,
        ),
        (
            "strong_sys",
            Scope::Sys,
            CacheHint::Strong,
            CacheHint::Strong,
            true,
        ),
        (
            "strong_store",
            Scope::Sys,
            CacheHint::Default,
            CacheHint::Strong,
            true,
        ),
    ];
    let mut variants_loaded = Vec::new();
    for (name, scope, ld, st, write) in variants {
        let load_op = ldg_hint(24, 20, Width::B128, scope, 0, ld);
        let store_op = stg_hint(20, 24, Width::B128, scope, 0, st).pred(7, !write);
        variants_loaded.push((name, load(ops::recurrent_with_state_io(load_op, store_op))?));
    }
    let gated = load(ops::gated_rmsnorm())?;
    let qgate = load(ops::qgate())?;
    let launch = |f: &CudaFunction, grid, block, params: &[u64]| {
        let mut args: Vec<_> = params.iter().map(arg).collect();
        // Each launch supplies its kernel's pointer-only ABI on this stream.
        unsafe { f.launch([grid, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args) }
    };
    let empty = |shared| {
        let mut m = native::manifest("empty", vec![]);
        m.max_threads_per_block = 256;
        m.static_shared_bytes = shared;
        load(native::Code(vec![]).finish(m))
    };
    let zero = empty(0)?;
    let small = empty(16)?;
    let mix_n = 5120u32;
    let mix_k = 6144u32;
    let mix_codes = mix_n * mix_k / 2;
    let mix_bytes = (mix_codes + mix_n * mix_k / 64) as usize;
    for scale in payload[mix_codes as usize..mix_bytes].chunks_exact_mut(2) {
        scale.copy_from_slice(&0x2400u16.to_le_bytes());
    }
    let mut mixer_weights = ctx.alloc(mix_bytes)?;
    mixer_weights.copy_from(&payload[..mix_bytes])?;
    let (manifest, image, mixer_cfg) =
        select_w4a16_qpn_k32_gemv_cubin(mix_n as usize, mix_k as usize, false);
    let mixer = load((manifest, image))?;
    let mixer_out = || {
        let input = mix.device_ptr();
        let w = mixer_weights.device_ptr();
        let mut args = [
            arg(&input),
            arg(&w),
            arg(&yp),
            arg(&mix_n),
            arg(&mix_k),
            arg(&mix_codes),
            arg(&mix_k),
        ];
        // The mixer writes the first 5120 elements of the 17408-element scratch.
        unsafe {
            mixer.launch(
                mixer_cfg.grid,
                mixer_cfg.block,
                0,
                stream.as_raw(),
                &mut args,
            )
        }
    };
    let rec_args = [
        qkv.device_ptr(),
        gates.device_ptr(),
        state.device_ptr(),
        mix.device_ptr(),
    ];
    let r = |grid| launch(&rec, grid, 256, &rec_args);
    let g = || {
        launch(
            &gated,
            48,
            128,
            &[
                mix.device_ptr(),
                norm.device_ptr(),
                qkv.device_ptr() + 40960,
            ],
        )
    };
    let q = || launch(&qgate, 48, 128, &[mix.device_ptr(), qkv.device_ptr()]);
    type Case<'a> = (&'a str, Box<dyn Fn() -> Result<(), RuntimeError> + 'a>);
    let mut cases: Vec<Case> = vec![
        ("none", Box::new(|| Ok(()))),
        ("rec", Box::new(|| r(768))),
        ("gated", Box::new(g)),
        ("qgate", Box::new(q)),
        ("empty256", Box::new(|| launch(&zero, 768, 256, &[]))),
        ("empty128", Box::new(|| launch(&zero, 48, 128, &[]))),
        ("shared16", Box::new(|| launch(&small, 48, 128, &[]))),
        (
            "rec_qgate",
            Box::new(|| {
                r(768)?;
                q()
            }),
        ),
        (
            "qgate_gated",
            Box::new(|| {
                q()?;
                g()
            }),
        ),
        ("rec_one", Box::new(|| r(1))),
        ("rec_quarter", Box::new(|| r(192))),
        ("rec_half", Box::new(|| r(384))),
        ("mixer_out", Box::new(mixer_out)),
        (
            "rec_mixer_out",
            Box::new(|| {
                r(768)?;
                mixer_out()
            }),
        ),
    ];
    for (name, function) in &variants_loaded {
        let (launch, args) = (&launch, &rec_args);
        cases.push((name, Box::new(move || launch(function, 768, 256, args))));
    }
    let mut samples = vec![Vec::new(); cases.len()];
    for round in 0..96 {
        for j in 0..cases.len() {
            let i = (j + round) % cases.len();
            for _ in 0..4 {
                probe(&cp)?;
            }
            cases[i].1()?;
            let timer = CudaTimer::start(&stream)?;
            probe(&wp)?;
            let us = timer.elapsed_ms()? * 1000.;
            if round >= 16 {
                samples[i].push(us);
            }
        }
    }
    for ((name, _), mut s) in cases.into_iter().zip(samples) {
        s.sort_by(f32::total_cmp);
        println!(
            "{name} p10={:.3} median={:.3} p90={:.3} us",
            s[8], s[40], s[72]
        );
    }
    Ok(())
}
