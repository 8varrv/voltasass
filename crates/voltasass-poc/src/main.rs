use std::ffi::c_void;
use voltasass_pack::{dequantize_q4s_to_f32, quantize_q4s_qpn};
use voltasass_runtime::{CudaDriver, CudaTimer};
use voltasass_toolchain::{
    build_gemv_f32_cubin, build_nop_exit_cubin, build_vec_add_f32_cubin, build_vec_copy_f32_cubin,
};
use voltasass_verify::{error_report, gemm_f64_from_vpack, qwen3_8b_decode_budget, KvFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== VoltaSASS SM70 Native SASS PoC (End-to-End on Live V100) ===");

    // 1. Discover Tesla V100 (SM70) via late-bound CUDA Driver API (no libcudart, no nvcc)
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    println!(
        "[Runtime] Found SM {}.{} device: {} (ordinal={}, SMs={}, VRAM={:.2} GiB, shared/SM={} KiB)",
        dev.sm_major,
        dev.sm_minor,
        dev.name,
        dev.ordinal,
        dev.multiprocessor_count,
        dev.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.max_shared_per_sm / 1024
    );
    let ctx = driver.retain_primary(dev.ordinal)?;
    let stream = ctx.create_stream()?;

    // 2. Gate A: Emit pure-SASS SM70 CUBINs and verify nop_exit, vec_copy_f32, vec_add_f32
    let (m_nop, cubin_nop) = build_nop_exit_cubin();
    let mod_nop = ctx.load_cubin(&cubin_nop)?;
    let fn_nop = mod_nop.get_function(&m_nop.name)?;
    unsafe {
        fn_nop.launch([1, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut [])?;
    }
    stream.synchronize()?;
    println!(
        "[Gate A] {}: loaded {} B CUBIN (driver regs={}), executed OK",
        m_nop.name,
        cubin_nop.len(),
        fn_nop.get_num_regs()?
    );

    let n_vec: u32 = 1024;
    let host_a: Vec<f32> = (0..n_vec).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let host_b: Vec<f32> = (0..n_vec).map(|i| ((i % 17) as f32) * 1.5).collect();
    let mut d_a = ctx.alloc((n_vec as usize) * 4)?;
    let mut d_b = ctx.alloc((n_vec as usize) * 4)?;
    let d_out = ctx.alloc((n_vec as usize) * 4)?;
    d_a.copy_from(&host_a)?;
    d_b.copy_from(&host_b)?;

    let (m_copy, cubin_copy) = build_vec_copy_f32_cubin();
    let mod_copy = ctx.load_cubin(&cubin_copy)?;
    let fn_copy = mod_copy.get_function(&m_copy.name)?;
    {
        let mut p_src = d_a.device_ptr();
        let mut p_dst = d_out.device_ptr();
        let mut p_n = n_vec;
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut u64).cast(),
            (&mut p_dst as *mut u64).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        unsafe {
            fn_copy.launch([n_vec.div_ceil(128), 1, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)?;
        }
        stream.synchronize()?;
    }
    let mut out_copy = vec![0.0f32; n_vec as usize];
    d_out.copy_to(&mut out_copy)?;
    assert_eq!(out_copy, host_a, "vec_copy_f32 mismatch");
    println!(
        "[Gate A] {}: loaded {} B CUBIN (driver regs={}), exact match on {} elements",
        m_copy.name,
        cubin_copy.len(),
        fn_copy.get_num_regs()?,
        n_vec
    );

    let (m_add, cubin_add) = build_vec_add_f32_cubin();
    let mod_add = ctx.load_cubin(&cubin_add)?;
    let fn_add = mod_add.get_function(&m_add.name)?;
    {
        let mut p_a = d_a.device_ptr();
        let mut p_b = d_b.device_ptr();
        let mut p_o = d_out.device_ptr();
        let mut p_n = n_vec;
        let mut args: [*mut c_void; 4] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_b as *mut u64).cast(),
            (&mut p_o as *mut u64).cast(),
            (&mut p_n as *mut u32).cast(),
        ];
        unsafe {
            fn_add.launch([n_vec.div_ceil(128), 1, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)?;
        }
        stream.synchronize()?;
    }
    let mut out_add = vec![0.0f32; n_vec as usize];
    d_out.copy_to(&mut out_add)?;
    for i in 0..n_vec as usize {
        assert_eq!(out_add[i], host_a[i] + host_b[i], "vec_add_f32 mismatch at {i}");
    }
    println!(
        "[Gate A] {}: loaded {} B CUBIN (driver regs={}), exact match on {} elements",
        m_add.name,
        cubin_add.len(),
        fn_add.get_num_regs()?,
        n_vec
    );

    // 3. Gate B: Q4S-G128 QPN vpack -> SM70 SASS gemv_f32 on V100 -> CPU FP64 Oracle check
    let n: usize = 512;
    let k: usize = 1024;
    let raw_w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 37 + 13) % 251) as f32 - 125.0) * 0.01)
        .collect();
    let act: Vec<f32> = (0..k)
        .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.02)
        .collect();

    let vpack = quantize_q4s_qpn(&raw_w, n, k, 128).map_err(|e| e.to_string())?;
    let m_vp = vpack.manifest();
    println!(
        "[Pack] Q4S-G128 QPN vpack [{}, {}]: code={} B, scale={} B, pad={} B, sha256={}..",
        m_vp.logical_shape[0],
        m_vp.logical_shape[1],
        m_vp.code_bytes,
        m_vp.scale_bytes,
        m_vp.padding_bytes,
        &m_vp.packed_sha256[..16]
    );

    let dequant_w = dequantize_q4s_to_f32(&vpack);
    let mut d_act = ctx.alloc(k * 4)?;
    let mut d_w = ctx.alloc(n * k * 4)?;
    let d_c = ctx.alloc(n * 4)?;
    d_act.copy_from(&act)?;
    d_w.copy_from(&dequant_w)?;

    let (m_gemv, cubin_gemv) = build_gemv_f32_cubin();
    let mod_gemv = ctx.load_cubin(&cubin_gemv)?;
    let fn_gemv = mod_gemv.get_function(&m_gemv.name)?;

    let block = 128u32;
    let grid = (n as u32).div_ceil(block);
    let mut p_a = d_act.device_ptr();
    let mut p_w = d_w.device_ptr();
    let mut p_c = d_c.device_ptr();
    let mut p_n = n as u32;
    let mut p_k = k as u32;
    let mut args: [*mut c_void; 5] = [
        (&mut p_a as *mut u64).cast(),
        (&mut p_w as *mut u64).cast(),
        (&mut p_c as *mut u64).cast(),
        (&mut p_n as *mut u32).cast(),
        (&mut p_k as *mut u32).cast(),
    ];

    // Warmup + timed run on V100
    unsafe {
        fn_gemv.launch([grid, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args)?;
    }
    stream.synchronize()?;

    let repeats = 20u32;
    let timer = CudaTimer::start(&stream)?;
    for _ in 0..repeats {
        unsafe {
            fn_gemv.launch([grid, 1, 1], [block, 1, 1], 0, stream.as_raw(), &mut args)?;
        }
    }
    let elapsed_ms = timer.elapsed_ms()?;
    let per_run_us = (elapsed_ms as f64 * 1000.0) / (repeats as f64);

    let mut gpu_c = vec![0.0f32; n];
    d_c.copy_to(&mut gpu_c)?;
    let gpu_c_f64: Vec<f64> = gpu_c.iter().map(|&x| f64::from(x)).collect();
    let ref_c_f64 = gemm_f64_from_vpack(&act, &vpack, 1);
    let report = error_report(&ref_c_f64, &gpu_c_f64);

    assert_eq!(report.non_finite_count, 0, "unexpected non-finite output");
    assert!(
        report.l2_rel <= 5e-4,
        "L2 relative error {} exceeds Spec §13.3 threshold 5e-4",
        report.l2_rel
    );
    println!(
        "[Gate B] {} (N={}, K={}, driver regs={}): median~{:.1} us, max_abs={:.3e}, rms={:.3e}, l2_rel={:.3e}, non_finite={}",
        m_gemv.name,
        n,
        k,
        fn_gemv.get_num_regs()?,
        per_run_us,
        report.max_abs,
        report.rms,
        report.l2_rel,
        report.non_finite_count
    );

    // 4. Roofline reference summary (Spec §3.4)
    let b_fp16 = qwen3_8b_decode_budget(4096, KvFormat::Fp16);
    let b_int8 = qwen3_8b_decode_budget(4096, KvFormat::Int8G64);
    println!(
        "[Roofline] Qwen3-8B S=4096 design target: FP16 KV = {:.2} tok/s, INT8 KV = {:.2} tok/s",
        b_fp16.target_tok_s, b_int8.target_tok_s
    );
    println!("=== ALL PoC GATES PASSED ON LIVE TESLA V100-PCIE-32GB ===");
    Ok(())
}
