use voltasass_kernels_attn::paged_q4;

use paged_q4::{
    build_gqa_decode_paged_q4_g64_stage1_cubin, build_paged_append_q4_g64_cubin, KvQuantQ4G64,
    KV_Q4_GROUP_SIZE, KV_Q4_PACKED_BYTES_PER_TOKEN, KV_Q4_PAGE_TOKENS, KV_Q4_SCALE_BYTES_PER_TOKEN,
    KV_Q4_SPLITKV_STRIDE, KV_Q4_TOTAL_BYTES_PER_TOKEN,
};
use std::{ffi::c_void, fs, process::Command};
use voltasass_kernels_attn::{
    build_gqa_decode_splitkv_merge_f32_cubin, PagedKvDecode, PagedKvFormat,
};
use voltasass_runtime::{
    CudaContext, CudaDriver, CudaStream, CudaTimer, DeviceBuffer, DeviceScalar,
};
use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

const HQ: usize = 32;
const HK: usize = 8;
const D: usize = 128;
const PAGE: usize = KV_Q4_PAGE_TOKENS as usize;
const GUARD: usize = 16;

fn arg<T>(v: &T) -> *mut c_void {
    std::ptr::from_ref(v).cast_mut().cast()
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, xs: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(xs).max(4)).unwrap();
    if !xs.is_empty() {
        buf.copy_from(xs).unwrap();
    }
    buf
}

fn xorshift32(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn rand_f32(state: &mut u32) -> f32 {
    (xorshift32(state) as i32) as f32 / (i32::MAX as f32)
}

fn median_us(stream: &CudaStream, launch: impl Fn()) -> f64 {
    for _ in 0..8 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut times = [0.0f64; 31];
    for t in &mut times {
        let timer = CudaTimer::start(stream).unwrap();
        launch();
        *t = f64::from(timer.elapsed_ms().unwrap()) * 1000.0;
    }
    times.sort_by(f64::total_cmp);
    times[15]
}

#[test]
fn cuobjdump_q4_g64_clean() {
    assert_eq!(KV_Q4_GROUP_SIZE, 64);
    assert_eq!(KV_Q4_PACKED_BYTES_PER_TOKEN, 64);
    assert_eq!(KV_Q4_SCALE_BYTES_PER_TOKEN, 4);
    assert_eq!(KV_Q4_TOTAL_BYTES_PER_TOKEN, 68);

    let (m_app, b_app) = build_paged_append_q4_g64_cubin();
    let (m_dec, b_dec) = build_gqa_decode_paged_q4_g64_stage1_cubin();

    for (m, bytes, required) in [
        (
            m_app,
            b_app,
            &["SHFL.BFLY", "F2F.F16.F32", "F2I", "LDG.E.128", "STG.E.SYS"][..],
        ),
        (
            m_dec,
            b_dec,
            &["LDG.E.128", "STS.128", "BAR.SYNC", "LOP3", "SHFL.BFLY"][..],
        ),
    ] {
        let path = std::env::temp_dir().join(format!("{}-{}.cubin", m.name, std::process::id()));
        fs::write(&path, &bytes).unwrap();
        let out = Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = fs::remove_file(&path);
        let asm = String::from_utf8_lossy(&out.stdout);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && err.is_empty(),
            "cuobjdump failed for {}: {err}\n{asm}",
            m.name
        );
        assert!(
            !asm.contains("INVALID") && !asm.contains("????") && !asm.to_lowercase().contains("error"),
            "invalid SASS in {}:\n{asm}",
            m.name
        );
        for tok in required {
            assert!(asm.contains(tok), "missing {tok} in {}:\n{asm}", m.name);
        }
        println!("cuobjdump -elf -sass CLEAN: {} ({} bytes)", m.name, bytes.len());
    }
}

#[test]
fn paged_q4_g64_append_decode_and_latency_v100() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    println!(
        "Paged Q4_0-G64 KV: {} SM {}.{} driver API {}",
        dev.name,
        dev.sm_major,
        dev.sm_minor,
        driver.version().unwrap()
    );
    let ctx = driver.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_app, b_app) = build_paged_append_q4_g64_cubin();
    let (m_dec, b_dec) = build_gqa_decode_paged_q4_g64_stage1_cubin();
    let (m_mrg, b_mrg) = build_gqa_decode_splitkv_merge_f32_cubin();
    let f_app = ctx.load_cubin(&b_app).unwrap().get_function(&m_app.name).unwrap();
    let f_dec = ctx.load_cubin(&b_dec).unwrap().get_function(&m_dec.name).unwrap();
    let f_mrg = ctx.load_cubin(&b_mrg).unwrap().get_function(&m_mrg.name).unwrap();

    // Sanity check f32<->f16 roundtrip helper
    assert_eq!(KvQuantQ4G64::f16_to_f32(KvQuantQ4G64::f32_to_f16(0.0)), 0.0);
    assert_eq!(KvQuantQ4G64::f16_to_f32(KvQuantQ4G64::f32_to_f16(1.5)), 1.5);

    let mut seed = 0x51a7_9021u32;
    let q_host: Vec<f32> = (0..HQ * D).map(|_| rand_f32(&mut seed)).collect();
    let q_f64: Vec<f64> = q_host.iter().copied().map(f64::from).collect();
    let dq = upload(&ctx, &q_host);
    let scale = 1.0f32 / (D as f32).sqrt();

    // 0) Empty sequence (S = 0): zero pointers, must output 0.0 and -inf with intact guards
    {
        let work = ctx.alloc(HQ * KV_Q4_SPLITKV_STRIDE as usize).unwrap();
        let out = upload(&ctx, &vec![f32::NAN; HQ * D + 2 * GUARD]);
        let lse = upload(&ctx, &vec![f32::NAN; HQ + 2 * GUARD]);
        let (zero, wp) = (0u64, work.device_ptr());
        let out_ptr = out.device_ptr() + (GUARD * 4) as u64;
        let lse_ptr = lse.device_ptr() + (GUARD * 4) as u64;
        let (group, hkv, splits, tail) = ((HQ / HK) as u32, HK as u32, 1u32, 0u32);
        unsafe {
            f_dec
                .launch(
                    [hkv * group.div_ceil(4), splits, 1],
                    [128, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [
                        arg(&zero),
                        arg(&zero),
                        arg(&zero),
                        arg(&zero),
                        arg(&zero),
                        arg(&zero),
                        arg(&wp),
                        arg(&group),
                        arg(&hkv),
                        arg(&splits),
                        arg(&tail),
                        arg(&scale),
                    ],
                )
                .unwrap();
            f_mrg
                .launch(
                    [HQ as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [arg(&wp), arg(&out_ptr), arg(&lse_ptr), arg(&splits)],
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut got_out = vec![0.0f32; HQ * D + 2 * GUARD];
        let mut got_lse = vec![0.0f32; HQ + 2 * GUARD];
        out.copy_to(&mut got_out).unwrap();
        lse.copy_to(&mut got_lse).unwrap();
        assert!(got_out[..GUARD].iter().chain(&got_out[GUARD + HQ * D..]).all(|x| x.is_nan()));
        assert!(got_lse[..GUARD].iter().chain(&got_lse[GUARD + HQ..]).all(|x| x.is_nan()));
        assert!(got_out[GUARD..GUARD + HQ * D].iter().all(|&x| x.to_bits() == 0));
        assert!(got_lse[GUARD..GUARD + HQ].iter().all(|&x| x.to_bits() == f32::NEG_INFINITY.to_bits()));
        println!("Q4_0-G64 S=0 bit-exact (out=0.0, lse=-inf, guards intact)");
    }

    // 1) Main verification for S = 128, 1024, 4096
    for s in [128usize, 1024, 4096] {
        let pages = s.div_ceil(PAGE);
        let capacity = (pages + 4).next_power_of_two();
        // Non-trivial physical page permutation via odd stride mod power-of-two pool
        let table: Vec<u32> = (0..pages)
            .map(|p| ((5 + 13 * p) % capacity) as u32)
            .collect();
        let dt = upload(&ctx, &table);

        // Generate FP32 K/V [s, HK, D] with realistic head-coherent signal + random variation
        // so both dequantized-FP64 kernel accuracy (<= 5e-4) and end-to-end FP32 quantization
        // accuracy (<= 1.5e-2) are meaningfully exercised.
        let head_base_v: Vec<f32> = (0..HK * D).map(|_| rand_f32(&mut seed)).collect();
        let mut k_f32 = vec![0.0f32; s * HK * D];
        let mut v_f32 = vec![0.0f32; s * HK * D];
        for t in 0..s {
            for h in 0..HK {
                for d in 0..D {
                    let i = (t * HK + h) * D + d;
                    let grp_gain = if d < 64 { 1.25f32 } else { 0.35f32 };
                    k_f32[i] = rand_f32(&mut seed) * grp_gain;
                    v_f32[i] = (0.75f32 * head_base_v[h * D + d] + 0.25f32 * rand_f32(&mut seed))
                        * grp_gain;
                }
            }
        }
        // Edge case: all-zero group 0 at token 0, head 0
        for d in 0..64 {
            k_f32[d] = 0.0;
            v_f32[d] = 0.0;
        }

        let dk_in = upload(&ctx, &k_f32);
        let dv_in = upload(&ctx, &v_f32);

        // Poisoned physical page pools
        let total_rows = capacity * HK * PAGE;
        let poison_byte = 0xa5u8;
        let poison_u16 = 0x7e5au16;
        let dk_pages = upload(&ctx, &vec![poison_byte; total_rows * 64]);
        let dv_pages = upload(&ctx, &vec![poison_byte; total_rows * 64]);
        let dk_scales = upload(&ctx, &vec![poison_u16; total_rows * 2]);
        let dv_scales = upload(&ctx, &vec![poison_u16; total_rows * 2]);

        // Run GPU paged_append_q4_g64 for every token 0..s
        let hkv = HK as u32;
        let (kp_ptr, vp_ptr) = (dk_pages.device_ptr(), dv_pages.device_ptr());
        let (ks_ptr, vs_ptr) = (dk_scales.device_ptr(), dv_scales.device_ptr());
        let tbl_ptr = dt.device_ptr();
        for t in 0..s {
            let off_bytes = (t * HK * D * 4) as u64;
            let k_tok_ptr = dk_in.device_ptr() + off_bytes;
            let v_tok_ptr = dv_in.device_ptr() + off_bytes;
            let pos = t as u32;
            unsafe {
                f_app
                    .launch(
                        [hkv, 1, 1],
                        [32, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            arg(&k_tok_ptr),
                            arg(&v_tok_ptr),
                            arg(&kp_ptr),
                            arg(&vp_ptr),
                            arg(&ks_ptr),
                            arg(&vs_ptr),
                            arg(&tbl_ptr),
                            arg(&hkv),
                            arg(&pos),
                        ],
                    )
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();

        // Build CPU reference pages and dequantized logical KV, then verify BIT-EXACT append
        let mut ref_k_pages = vec![poison_byte; total_rows * 64];
        let mut ref_v_pages = vec![poison_byte; total_rows * 64];
        let mut ref_k_scales = vec![poison_u16; total_rows * 2];
        let mut ref_v_scales = vec![poison_u16; total_rows * 2];
        let mut k_deq_f64 = Vec::with_capacity(s * HK * D);
        let mut v_deq_f64 = Vec::with_capacity(s * HK * D);
        let mut k_true_f64 = Vec::with_capacity(s * HK * D);
        let mut v_true_f64 = Vec::with_capacity(s * HK * D);

        for t in 0..s {
            let phys = table[t / PAGE] as usize;
            let slot = t % PAGE;
            for h in 0..HK {
                let src_off = (t * HK + h) * D;
                let k_arr: [f32; 128] = k_f32[src_off..src_off + D].try_into().unwrap();
                let v_arr: [f32; 128] = v_f32[src_off..src_off + D].try_into().unwrap();
                let (kp, ks) = KvQuantQ4G64::quantize_head_128(&k_arr);
                let (vp, vs) = KvQuantQ4G64::quantize_head_128(&v_arr);
                let row = (phys * HK + h) * PAGE + slot;
                ref_k_pages[row * 64..(row + 1) * 64].copy_from_slice(&kp);
                ref_v_pages[row * 64..(row + 1) * 64].copy_from_slice(&vp);
                ref_k_scales[row * 2..(row + 1) * 2].copy_from_slice(&ks);
                ref_v_scales[row * 2..(row + 1) * 2].copy_from_slice(&vs);
                k_deq_f64.extend_from_slice(&KvQuantQ4G64::dequantize_head_128_f64(&kp, &ks));
                v_deq_f64.extend_from_slice(&KvQuantQ4G64::dequantize_head_128_f64(&vp, &vs));
                k_true_f64.extend(k_arr.iter().map(|&x| f64::from(x)));
                v_true_f64.extend(v_arr.iter().map(|&x| f64::from(x)));
            }
        }

        let mut got_k_pages = vec![0u8; total_rows * 64];
        let mut got_v_pages = vec![0u8; total_rows * 64];
        let mut got_k_scales = vec![0u16; total_rows * 2];
        let mut got_v_scales = vec![0u16; total_rows * 2];
        dk_pages.copy_to(&mut got_k_pages).unwrap();
        dv_pages.copy_to(&mut got_v_pages).unwrap();
        dk_scales.copy_to(&mut got_k_scales).unwrap();
        dv_scales.copy_to(&mut got_v_scales).unwrap();

        assert_eq!(got_k_scales, ref_k_scales, "S={s} k_scales mismatch");
        assert_eq!(got_v_scales, ref_v_scales, "S={s} v_scales mismatch");
        assert_eq!(got_k_pages, ref_k_pages, "S={s} k_pages mismatch");
        assert_eq!(got_v_pages, ref_v_pages, "S={s} v_pages mismatch");
        println!("paged_append_q4_g64 S={s}: BIT-EXACT match vs CPU reference (including unused-slot poison)");

        // Run GPU gqa_decode_paged_q4_g64_stage1 + splitkv_merge
        let splits = pages as u32;
        let tail = (s - (pages - 1) * PAGE) as u32;
        let group = (HQ / HK) as u32;
        let work = ctx.alloc(HQ * pages * KV_Q4_SPLITKV_STRIDE as usize).unwrap();
        let out = upload(&ctx, &vec![f32::NAN; HQ * D + 2 * GUARD]);
        let lse = upload(&ctx, &vec![f32::NAN; HQ + 2 * GUARD]);
        let (qp, wp) = (dq.device_ptr(), work.device_ptr());
        let out_ptr = out.device_ptr() + (GUARD * 4) as u64;
        let lse_ptr = lse.device_ptr() + (GUARD * 4) as u64;

        let launch_q4 = || unsafe {
            f_dec
                .launch(
                    [hkv * group.div_ceil(4), splits, 1],
                    [128, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [
                        arg(&qp),
                        arg(&kp_ptr),
                        arg(&vp_ptr),
                        arg(&tbl_ptr),
                        arg(&ks_ptr),
                        arg(&vs_ptr),
                        arg(&wp),
                        arg(&group),
                        arg(&hkv),
                        arg(&splits),
                        arg(&tail),
                        arg(&scale),
                    ],
                )
                .unwrap();
            f_mrg
                .launch(
                    [HQ as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [arg(&wp), arg(&out_ptr), arg(&lse_ptr), arg(&splits)],
                )
                .unwrap();
        };
        launch_q4();
        stream.synchronize().unwrap();

        let mut got_out = vec![0.0f32; HQ * D + 2 * GUARD];
        let mut got_lse = vec![0.0f32; HQ + 2 * GUARD];
        out.copy_to(&mut got_out).unwrap();
        lse.copy_to(&mut got_lse).unwrap();
        assert!(
            got_out[..GUARD].iter().chain(&got_out[GUARD + HQ * D..]).all(|x| x.is_nan()),
            "S={s} out guard corrupted"
        );
        assert!(
            got_lse[..GUARD].iter().chain(&got_lse[GUARD + HQ..]).all(|x| x.is_nan()),
            "S={s} lse guard corrupted"
        );
        let actual_out: Vec<f64> = got_out[GUARD..GUARD + HQ * D]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let actual_lse: Vec<f64> = got_lse[GUARD..GUARD + HQ]
            .iter()
            .copied()
            .map(f64::from)
            .collect();

        let shape = AttentionShape {
            queries: 1,
            query_heads: HQ,
            kv_heads: HK,
            head_dim: D,
            keys: s,
            query_start: s - 1,
        };
        // A. Kernel numerical accuracy vs dequantized Q4 FP64 oracle
        let oracle_deq = causal_gqa_attention_f64(&q_f64, &k_deq_f64, &v_deq_f64, shape, None);
        let err_deq_out = error_report(&oracle_deq.output, &actual_out);
        let err_deq_lse = error_report(&oracle_deq.lse, &actual_lse);
        println!("Q4_0-G64 S={s} vs dequant-FP64 oracle: out={err_deq_out:?} lse={err_deq_lse:?}");
        assert!(
            err_deq_out.non_finite_count == 0 && err_deq_out.l2_rel <= 5e-4,
            "S={s} dequant out error too large: {err_deq_out:?}"
        );
        assert!(
            err_deq_lse.non_finite_count == 0 && err_deq_lse.l2_rel <= 5e-4,
            "S={s} dequant lse error too large: {err_deq_lse:?}"
        );

        // B. End-to-end quantized accuracy vs unquantized FP32->FP64 oracle
        let oracle_true = causal_gqa_attention_f64(&q_f64, &k_true_f64, &v_true_f64, shape, None);
        let err_e2e_out = error_report(&oracle_true.output, &actual_out);
        let err_e2e_lse = error_report(&oracle_true.lse, &actual_lse);
        println!("Q4_0-G64 S={s} vs FP32-FP64 oracle (e2e): out={err_e2e_out:?} lse={err_e2e_lse:?}");
        assert!(
            err_e2e_out.non_finite_count == 0 && err_e2e_out.l2_rel <= 1.5e-2,
            "S={s} e2e out error exceeds 1.5e-2: {err_e2e_out:?}"
        );
        assert!(
            err_e2e_lse.non_finite_count == 0 && err_e2e_lse.l2_rel <= 1.5e-2,
            "S={s} e2e lse error exceeds 1.5e-2: {err_e2e_lse:?}"
        );

        // 2) Latency benchmark at S = 4096 vs existing FP16 and INT8 Paged Attention
        if s == 4096 {
            let us_q4 = median_us(&stream, launch_q4);
            let bytes_q4 = 2 * s * HK * (KV_Q4_TOTAL_BYTES_PER_TOKEN as usize);
            let bw_q4 = bytes_q4 as f64 / (us_q4 * 1000.0);

            // Benchmark existing PagedKvDecode FP16 and INT8 on same V100
            let fp16_k = ctx.alloc(total_rows * D * 2).unwrap();
            let fp16_v = ctx.alloc(total_rows * D * 2).unwrap();
            let r_fp16 = PagedKvDecode::new(&ctx, HQ as u32, HK as u32, s as u32, PagedKvFormat::Fp16).unwrap();
            let us_fp16 = median_us(&stream, || unsafe {
                r_fp16
                    .launch(
                        &stream,
                        qp,
                        fp16_k.device_ptr(),
                        fp16_v.device_ptr(),
                        tbl_ptr,
                        0,
                        0,
                        out_ptr,
                        lse_ptr,
                        scale,
                    )
                    .unwrap();
            });
            let bytes_fp16 = 2 * s * HK * (D * 2);

            let int8_k = ctx.alloc(total_rows * D).unwrap();
            let int8_v = ctx.alloc(total_rows * D).unwrap();
            let int8_ks = ctx.alloc(total_rows * 4).unwrap();
            let int8_vs = ctx.alloc(total_rows * 4).unwrap();
            let r_int8 = PagedKvDecode::new(&ctx, HQ as u32, HK as u32, s as u32, PagedKvFormat::Int8G64).unwrap();
            let us_int8 = median_us(&stream, || unsafe {
                r_int8
                    .launch(
                        &stream,
                        qp,
                        int8_k.device_ptr(),
                        int8_v.device_ptr(),
                        tbl_ptr,
                        int8_ks.device_ptr(),
                        int8_vs.device_ptr(),
                        out_ptr,
                        lse_ptr,
                        scale,
                    )
                    .unwrap();
            });
            let bytes_int8 = 2 * s * HK * (D + 4);

            // Also measure single-token paged_append_q4_g64 latency
            let k_tok0 = dk_in.device_ptr();
            let v_tok0 = dv_in.device_ptr();
            let pos0 = 0u32;
            let us_app = median_us(&stream, || unsafe {
                f_app
                    .launch(
                        [hkv, 1, 1],
                        [32, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            arg(&k_tok0),
                            arg(&v_tok0),
                            arg(&kp_ptr),
                            arg(&vp_ptr),
                            arg(&ks_ptr),
                            arg(&vs_ptr),
                            arg(&tbl_ptr),
                            arg(&hkv),
                            arg(&pos0),
                        ],
                    )
                    .unwrap();
            });

            println!(
                "=== V100 Latency Comparison (S=4096, Hq=32, Hkv=8, D=128, splits={splits}) ==="
            );
            println!(
                "  Q4_0-G64 (68B/head) : {us_q4:.2} us | effective_KV_BW={bw_q4:.2} GB/s | KV={:.2} MB (3.76x vs FP16, 7.53x vs FP32)",
                bytes_q4 as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  INT8-G64 (132B/head): {us_int8:.2} us | effective_KV_BW={:.2} GB/s | KV={:.2} MB",
                bytes_int8 as f64 / (us_int8 * 1000.0),
                bytes_int8 as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  FP16     (256B/head): {us_fp16:.2} us | effective_KV_BW={:.2} GB/s | KV={:.2} MB",
                bytes_fp16 as f64 / (us_fp16 * 1000.0),
                bytes_fp16 as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Speedup Q4 vs FP16  : {:.2}x | Q4 vs INT8: {:.2}x",
                us_fp16 / us_q4,
                us_int8 / us_q4
            );
            println!("  paged_append_q4_g64 : {us_app:.2} us (1 token, Hkv=8)");
        }
    }
}
