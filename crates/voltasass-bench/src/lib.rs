//! Gate C live Tesla V100 physical ceiling calibration (HBM read/copy, L2, launch).
mod kernel;
mod report;
mod sha256;
pub use report::{GateCReport, Measurement};

use kernel::{Mode, BLOCK, GRID, ILP, TILE};
use voltasass_runtime::*;

pub type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;
const RUNS: usize = 15;
const WARMUP: usize = 128;
const NOP_BATCH: usize = 1000;

fn measure(
    stream: &CudaStream,
    launches: usize,
    mut launch: impl FnMut() -> Result<(), RuntimeError>,
) -> BenchResult<Vec<f64>> {
    for _ in 0..WARMUP {
        launch()?;
    }
    stream.synchronize()?;
    let mut samples = Vec::new();
    for _ in 0..RUNS {
        let timer = CudaTimer::start(stream)?;
        for _ in 0..launches {
            launch()?;
        }
        let us = f64::from(timer.elapsed_ms()?) * 1000. / launches as f64;
        if !us.is_finite() || us <= 0. {
            return Err("invalid CUDA event duration".into());
        }
        samples.push(us);
    }
    Ok(samples)
}

// Finite f32 payloads with deterministic high-entropy mantissas. The checksum
// adds their bit representations, avoiding rounding-sensitive float reductions.
fn input(i: usize) -> u32 {
    let mut h = (i as u32).wrapping_add(1).wrapping_mul(0x85ebca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
    0x3f800000 | ((h ^ (h >> 16)) & 0x7fffff)
}

fn expected_read(src: &[u32], mode: Mode) -> Vec<u32> {
    let mut result = vec![0u32; GRID * BLOCK];
    for (tile, words) in src.chunks_exact(TILE / 4).enumerate() {
        let start = tile % GRID * BLOCK;
        for (v, lane) in words.chunks_exact(4).enumerate() {
            let out = &mut result[start + v % BLOCK];
            for &word in lane {
                *out = out.wrapping_add(word);
            }
        }
    }
    if mode == Mode::L2 {
        let period = src.len() / (4 * ILP);
        for i in 0..result.len() {
            if i >= period {
                result[i] = result[i % period];
            } else {
                result[i] = result[i].wrapping_mul(mode.iterations() as u32);
            }
        }
    }
    result
}

fn memory(ctx: &CudaContext, stream: &CudaStream, mode: Mode) -> BenchResult<Measurement> {
    let (manifest, image) = kernel::build(mode);
    // SAFETY: complete native ELF generated locally by emit_cubin.
    let f = unsafe { ctx.load_trusted_cubin(&image)? }.get_function(&manifest.name)?;
    let words: Vec<_> = (0..mode.size() / 4).map(input).collect();
    let mut src = ctx.alloc(mode.size())?;
    src.copy_from(&words)?;
    let expected = if mode == Mode::Copy {
        words
    } else {
        expected_read(&words, mode)
    };
    let mut observed: Vec<_> = expected.iter().map(|&w| !w).collect();
    let mut dst = ctx.alloc(observed.len() * 4)?;
    dst.copy_from(&observed)?;
    ctx.synchronize()?;
    let (mut a, mut b) = (src.device_ptr(), dst.device_ptr());
    let samples = measure(stream, 1, || {
        // SAFETY: two u64 pointer arguments, exact tile coverage; both buffers
        // and stream are in this context and live through stop-event sync.
        unsafe {
            f.launch(
                [GRID as u32, 1, 1],
                [BLOCK as u32, 1, 1],
                0,
                stream.as_raw(),
                &mut [(&mut a as *mut u64).cast(), (&mut b as *mut u64).cast()],
            )
        }
    })?;
    dst.copy_to(&mut observed)?;
    if let Some((i, (got, want))) = observed
        .iter()
        .zip(&expected)
        .enumerate()
        .find(|(_, (a, b))| a != b)
    {
        return Err(format!(
            "{}: word {i}: got {got:08x}, expected {want:08x}",
            mode.name()
        )
        .into());
    }
    Measurement::new(mode.name(), Some(mode), f.get_num_regs()?, samples, &image)
}

/// Runs the complete calibration on the named SM70 SKU, or fails (including
/// on any verification error) rather than returning a partial measurement.
pub fn run_gate_c_suite() -> BenchResult<GateCReport> {
    let driver = CudaDriver::load()?;
    let gpu = driver.find_sm70_device()?;
    if gpu.name != "Tesla V100-PCIE-32GB" {
        return Err(format!("unexpected SM70 GPU: {}", gpu.name).into());
    }
    let ctx = driver.retain_primary(gpu.ordinal)?;
    let stream = ctx.create_stream()?;
    let mut results = vec![];
    for mode in [Mode::Read, Mode::Copy, Mode::L2] {
        results.push(memory(&ctx, &stream, mode)?);
    }
    let (manifest, image) = voltasass_toolchain::build_nop_exit_cubin();
    let f = unsafe { ctx.load_trusted_cubin(&image)? }.get_function(&manifest.name)?;
    let samples = measure(&stream, NOP_BATCH, || unsafe {
        f.launch([1; 3], [1; 3], 0, stream.as_raw(), &mut [])
    })?;
    results.push(Measurement::new(
        "launch_overhead",
        None,
        f.get_num_regs()?,
        samples,
        &image,
    )?);
    Ok(GateCReport::new(gpu, driver.version()?, results))
}
