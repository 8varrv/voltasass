use std::{ffi::c_void, ptr, time::Instant};
use voltasass_core::KernelManifest;
use voltasass_engine::context_shift::{
    self, apply_rope_split_half, ContextShiftPlan, ContextShiftRunner, CTX_HEAD_DIM,
    CTX_PAGE_TOKENS,
};
use voltasass_kernels_attn::{
    build_gqa_decode_attn_f32_cubin, build_gqa_decode_paged_fp16_gqa4_stage1_cubin,
    build_gqa_decode_paged_int8_gqa4_stage1_cubin, build_gqa_decode_splitkv_merge_f32_cubin,
    paged_q4::{build_gqa_decode_paged_q4_g64_stage1_cubin, build_paged_append_q4_g64_cubin},
};
use voltasass_runtime::{CudaContext, CudaDriver, CudaFunction, CudaStream, DeviceBuffer, DeviceScalar};
use voltasass_verify::error_report;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn signed(&mut self) -> f32 {
        2.0 * ((self.next() >> 8) as f32 / 16777216.0) - 1.0
    }
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(data)).expect("alloc");
    buf.copy_from(data).expect("copy_from");
    buf
}

fn load_fn(ctx: &CudaContext, (m, b): (KernelManifest, Vec<u8>)) -> CudaFunction {
    unsafe { ctx.load_trusted_cubin(&b) }
        .expect("load cubin")
        .get_function(&m.name)
        .expect("get_function")
}

/// CPU FP64 exact GQA decode attention reference for a given query `q_rot [hq, D]` and
/// rotated KV sequence `k_seq [seq, hkv, D]`, `v_seq [seq, hkv, D]`.
fn cpu_gqa_attn(
    hq: usize,
    hkv: usize,
    q_rot: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    seq_len: usize,
) -> Vec<f64> {
    let group = hq / hkv;
    let d = CTX_HEAD_DIM;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f64; hq * d];
    for qh in 0..hq {
        let kh = qh / group;
        let qv = &q_rot[qh * d..(qh + 1) * d];
        let mut scores = vec![0.0f64; seq_len];
        let mut max_s = f64::NEG_INFINITY;
        for t in 0..seq_len {
            let kv = &k_seq[(t * hkv + kh) * d..(t * hkv + kh + 1) * d];
            let s: f64 = (0..d).map(|i| qv[i] as f64 * kv[i] as f64).sum::<f64>() * scale;
            scores[t] = s;
            max_s = max_s.max(s);
        }
        let mut denom = 0.0f64;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            denom += *s;
        }
        for t in 0..seq_len {
            let w = scores[t] / denom;
            let vv = &v_seq[(t * hkv + kh) * d..(t * hkv + kh + 1) * d];
            for i in 0..d {
                out[qh * d + i] += w * vv[i] as f64;
            }
        }
    }
    out
}

/// Build rotated `(k_seq, v_seq)` for tokens `0..seq_len` from unrotated raw KV streams.
fn build_rotated_kv(
    k_raw: &[f32],
    v_raw: &[f32],
    indices: &[usize],
    hkv: usize,
    rope_base: f64,
) -> (Vec<f32>, Vec<f32>) {
    let d = CTX_HEAD_DIM;
    let mut k_rot = Vec::with_capacity(indices.len() * hkv * d);
    let mut v_out = Vec::with_capacity(indices.len() * hkv * d);
    for (new_pos, &orig_tok) in indices.iter().enumerate() {
        for h in 0..hkv {
            let base = (orig_tok * hkv + h) * d;
            let mut kv = k_raw[base..base + d].to_vec();
            apply_rope_split_half(&mut kv, new_pos as i32, rope_base);
            k_rot.extend_from_slice(&kv);
            v_out.extend_from_slice(&v_raw[base..base + d]);
        }
    }
    (k_rot, v_out)
}

#[test]
fn context_shift_wave_plan_invariants() {
    // Single-wave case: n_discard (128) >= n_tail (60)
    let p1 = ContextShiftPlan::build(192, 4, 128).unwrap();
    assert_eq!(p1.new_seq_len, 64);
    assert_eq!(p1.waves.len(), 1);
    assert_eq!(p1.waves[0].src_start, 132);
    assert_eq!(p1.waves[0].dst_start, 4);
    assert_eq!(p1.waves[0].len, 60);

    // Multi-wave case: n_discard (40) < n_tail (156) -> ceil(156/40) = 4 waves
    let p2 = ContextShiftPlan::build(200, 4, 40).unwrap();
    assert_eq!(p2.new_seq_len, 160);
    assert_eq!(p2.waves.len(), 4);
    for w in &p2.waves {
        assert!(w.dst_start + w.len <= w.src_start, "wave overlap: {w:?}");
    }
}

#[test]
fn context_shift_f32_head_major_v100_matches_fresh_prefill() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let shifter = ContextShiftRunner::new(&ctx).expect("build ContextShiftRunner");
    let attn_f32 = load_fn(&ctx, build_gqa_decode_attn_f32_cubin());

    let hq = 8usize;
    let hkv = 2usize;
    let group = (hq / hkv) as u32;
    let capacity = 256usize;
    let rope_base = 1_000_000.0f64;

    // Test both multi-wave (n_discard < n_tail) and single-wave (n_discard >= n_tail)
    for &(seq_len, n_keep, n_discard) in &[(200usize, 4usize, 40usize), (192, 4, 128)] {
        let plan = ContextShiftPlan::build(seq_len, n_keep, n_discard).unwrap();
        let mut rng = Rng(900 + seq_len as u64 + n_discard as u64);
        let k_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM)
            .map(|_| rng.signed() * 0.4)
            .collect();
        let v_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM)
            .map(|_| rng.signed() * 0.4)
            .collect();
        let mut q_rot: Vec<f32> = (0..hq * CTX_HEAD_DIM)
            .map(|_| rng.signed() * 0.4)
            .collect();
        for qh in 0..hq {
            apply_rope_split_half(
                &mut q_rot[qh * CTX_HEAD_DIM..(qh + 1) * CTX_HEAD_DIM],
                plan.new_seq_len as i32,
                rope_base,
            );
        }

        // 1) Prefill full sequence 0..seq_len into head-major [hkv, capacity, 128]
        let full_idx: Vec<usize> = (0..seq_len).collect();
        let (k_full, v_full) = build_rotated_kv(&k_raw, &v_raw, &full_idx, hkv, rope_base);
        let mut k_hm = vec![0.0f32; hkv * capacity * CTX_HEAD_DIM];
        let mut v_hm = vec![0.0f32; hkv * capacity * CTX_HEAD_DIM];
        for t in 0..seq_len {
            for h in 0..hkv {
                let s = (t * hkv + h) * CTX_HEAD_DIM;
                let d = (h * capacity + t) * CTX_HEAD_DIM;
                k_hm[d..d + CTX_HEAD_DIM].copy_from_slice(&k_full[s..s + CTX_HEAD_DIM]);
                v_hm[d..d + CTX_HEAD_DIM].copy_from_slice(&v_full[s..s + CTX_HEAD_DIM]);
            }
        }
        let dk = upload(&ctx, &k_hm);
        let dv = upload(&ctx, &v_hm);
        let dq = upload(&ctx, &q_rot);
        let dout = ctx.alloc(hq * CTX_HEAD_DIM * 4).unwrap();
        let dlse = ctx.alloc(hq * 4).unwrap();
        ctx.synchronize().unwrap();

        // 2) Run native SM70 SASS Context Shifting in-place on V100
        let t0 = Instant::now();
        shifter
            .shift_f32_head_major(&ctx, &stream, &plan, &dk, &dv, hkv, capacity, rope_base)
            .expect("shift_f32_head_major");
        let shift_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 3) Run V100 GQA decode attention on the shifted KV cache (len = new_seq_len)
        // Stable GQA ABI assumes KV head stride = seq_len * head_dim, so slice each KV head.
        let len32 = plan.new_seq_len as u32;
        let one32 = 1u32;
        let d32 = CTX_HEAD_DIM as u32;
        let scale = 1.0f32 / (CTX_HEAD_DIM as f32).sqrt();
        for g in 0..hkv {
            let qo = (g * group as usize * CTX_HEAD_DIM * 4) as u64;
            let ko = (g * capacity * CTX_HEAD_DIM * 4) as u64;
            let lo = (g * group as usize * 4) as u64;
            let (qp, kp, vp, op, lp) = (
                dq.device_ptr() + qo,
                dk.device_ptr() + ko,
                dv.device_ptr() + ko,
                dout.device_ptr() + qo,
                dlse.device_ptr() + lo,
            );
            let mut args = [
                ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
                ptr::from_ref(&kp).cast_mut().cast(),
                ptr::from_ref(&vp).cast_mut().cast(),
                ptr::from_ref(&op).cast_mut().cast(),
                ptr::from_ref(&lp).cast_mut().cast(),
                ptr::from_ref(&group).cast_mut().cast(),
                ptr::from_ref(&one32).cast_mut().cast(),
                ptr::from_ref(&len32).cast_mut().cast(),
                ptr::from_ref(&d32).cast_mut().cast(),
                ptr::from_ref(&scale).cast_mut().cast(),
            ];
            unsafe {
                attn_f32
                    .launch([group, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut args)
                    .expect("launch gqa_decode_attn_f32");
            }
        }
        stream.synchronize().unwrap();
        let mut gpu_out = vec![0.0f32; hq * CTX_HEAD_DIM];
        dout.copy_to(&mut gpu_out).unwrap();

        // 4) Compare against fresh prefill of [0..n_keep, n_keep+n_discard..seq_len]
        let mut shifted_idx: Vec<usize> = (0..n_keep).collect();
        shifted_idx.extend(n_keep + n_discard..seq_len);
        let (k_fresh, v_fresh) = build_rotated_kv(&k_raw, &v_raw, &shifted_idx, hkv, rope_base);
        let ref_out = cpu_gqa_attn(hq, hkv, &q_rot, &k_fresh, &v_fresh, plan.new_seq_len);
        let gpu_f64: Vec<f64> = gpu_out.iter().copied().map(f64::from).collect();
        let rep = error_report(&ref_out, &gpu_f64);
        println!(
            "V100 FP32 ContextShift (seq={seq_len}, keep={n_keep}, discard={n_discard}, waves={}): shift={shift_ms:.3} ms attn l2_rel={:.3e} max_abs={:.3e}",
            plan.waves.len(),
            rep.l2_rel,
            rep.max_abs
        );
        assert_eq!(rep.non_finite_count, 0);
        assert!(rep.l2_rel < 2e-6, "FP32 context shift mismatch: {rep:?}");
    }
}

#[test]
fn context_shift_paged_fp16_int8_q4_v100_matches_fresh_prefill() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let shifter = ContextShiftRunner::new(&ctx).expect("build ContextShiftRunner");

    let stage1_fp16 = load_fn(&ctx, build_gqa_decode_paged_fp16_gqa4_stage1_cubin());
    let stage1_int8 = load_fn(&ctx, build_gqa_decode_paged_int8_gqa4_stage1_cubin());
    let stage1_q4 = load_fn(&ctx, build_gqa_decode_paged_q4_g64_stage1_cubin());
    let append_q4 = load_fn(&ctx, build_paged_append_q4_g64_cubin());
    let merge_fn = load_fn(&ctx, build_gqa_decode_splitkv_merge_f32_cubin());

    let hq = 8usize;
    let hkv = 2usize;
    let group = (hq / hkv) as u32;
    let num_pages = 2usize;
    // Non-trivial physical page mapping (page 0 -> phys 1, page 1 -> phys 0) to verify page_table!
    let page_table_host: Vec<u32> = vec![1, 0];
    let page_table_d = upload(&ctx, &page_table_host);
    let seq_len = 200usize; // spans 2 pages (128 + 72)
    let n_keep = 4usize;
    let n_discard = 48usize; // multi-wave: tail=148, 4 waves, crosses page boundary 128!
    let plan = ContextShiftPlan::build(seq_len, n_keep, n_discard).unwrap();
    let rope_base = 1_000_000.0f64;

    let mut rng = Rng(20261208);
    let k_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM)
        .map(|_| rng.signed() * 0.4)
        .collect();
    let v_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM)
        .map(|_| rng.signed() * 0.4)
        .collect();
    let mut q_rot: Vec<f32> = (0..hq * CTX_HEAD_DIM)
        .map(|_| rng.signed() * 0.4)
        .collect();
    for qh in 0..hq {
        apply_rope_split_half(
            &mut q_rot[qh * CTX_HEAD_DIM..(qh + 1) * CTX_HEAD_DIM],
            plan.new_seq_len as i32,
            rope_base,
        );
    }
    let dq = upload(&ctx, &q_rot);
    let splits = (plan.new_seq_len as u32).div_ceil(CTX_PAGE_TOKENS as u32);
    let ws = ctx.alloc(hq * splits as usize * 528).unwrap();
    let dout = ctx.alloc(hq * CTX_HEAD_DIM * 4).unwrap();
    let dlse = ctx.alloc(hq * 4).unwrap();

    let full_idx: Vec<usize> = (0..seq_len).collect();
    let (k_full, v_full) = build_rotated_kv(&k_raw, &v_raw, &full_idx, hkv, rope_base);
    let mut shifted_idx: Vec<usize> = (0..n_keep).collect();
    shifted_idx.extend(n_keep + n_discard..seq_len);
    let (k_fresh, v_fresh) = build_rotated_kv(&k_raw, &v_raw, &shifted_idx, hkv, rope_base);
    let ref_out = cpu_gqa_attn(hq, hkv, &q_rot, &k_fresh, &v_fresh, plan.new_seq_len);

    let run_merge = |stream: &CudaStream| -> Vec<f64> {
        let (wsp, op, lp) = (ws.device_ptr(), dout.device_ptr(), dlse.device_ptr());
        let mut margs = [
            ptr::from_ref(&wsp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&op).cast_mut().cast(),
            ptr::from_ref(&lp).cast_mut().cast(),
            ptr::from_ref(&splits).cast_mut().cast(),
        ];
        unsafe {
            merge_fn
                .launch([hq as u32, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut margs)
                .expect("launch merge");
        }
        stream.synchronize().unwrap();
        let mut out = vec![0.0f32; hq * CTX_HEAD_DIM];
        dout.copy_to(&mut out).unwrap();
        out.into_iter().map(f64::from).collect()
    };

    let scale = 1.0f32 / (CTX_HEAD_DIM as f32).sqrt();
    let tail32 = (plan.new_seq_len as u32) - (splits - 1) * (CTX_PAGE_TOKENS as u32);
    let hkv32 = hkv as u32;
    let grid_x = hkv32 * group.div_ceil(4);

    // --- 1) Paged FP16 ---
    {
        let elems = num_pages * hkv * CTX_PAGE_TOKENS * CTX_HEAD_DIM;
        let mut kp_h = vec![0u16; elems];
        let mut vp_h = vec![0u16; elems];
        for pos in 0..seq_len {
            let pg = page_table_host[pos / CTX_PAGE_TOKENS] as usize;
            let off = pos % CTX_PAGE_TOKENS;
            for h in 0..hkv {
                let s = (pos * hkv + h) * CTX_HEAD_DIM;
                let d = ((pg * hkv + h) * CTX_PAGE_TOKENS + off) * CTX_HEAD_DIM;
                for i in 0..CTX_HEAD_DIM {
                    kp_h[d + i] = context_shift::f32_to_f16_bits(k_full[s + i]);
                    vp_h[d + i] = context_shift::f32_to_f16_bits(v_full[s + i]);
                }
            }
        }
        let mut kp_d = upload(&ctx, &kp_h);
        let mut vp_d = upload(&ctx, &vp_h);
        ctx.synchronize().unwrap();

        let t0 = Instant::now();
        shifter
            .shift_paged_fp16(&plan, &mut kp_d, &mut vp_d, &page_table_host, num_pages, hkv, rope_base)
            .expect("shift_paged_fp16");
        ctx.synchronize().unwrap();
        let shift_ms = t0.elapsed().as_secs_f64() * 1e3;

        let (qp, kp, vp, ptp, wsp) = (
            dq.device_ptr(),
            kp_d.device_ptr(),
            vp_d.device_ptr(),
            page_table_d.device_ptr(),
            ws.device_ptr(),
        );
        let mut args = [
            ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&ptp).cast_mut().cast(),
            ptr::from_ref(&wsp).cast_mut().cast(),
            ptr::from_ref(&group).cast_mut().cast(),
            ptr::from_ref(&hkv32).cast_mut().cast(),
            ptr::from_ref(&splits).cast_mut().cast(),
            ptr::from_ref(&tail32).cast_mut().cast(),
            ptr::from_ref(&scale).cast_mut().cast(),
        ];
        unsafe {
            stage1_fp16
                .launch([grid_x, splits, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)
                .expect("launch stage1_fp16");
        }
        let gpu_out = run_merge(&stream);
        let rep = error_report(&ref_out, &gpu_out);
        println!(
            "V100 Paged FP16 ContextShift (seq={seq_len}->{}): shift={shift_ms:.3} ms attn l2_rel={:.3e} max_abs={:.3e}",
            plan.new_seq_len, rep.l2_rel, rep.max_abs
        );
        assert_eq!(rep.non_finite_count, 0);
        assert!(rep.l2_rel < 2e-3, "Paged FP16 context shift mismatch: {rep:?}");
    }

    // --- 2) Paged INT8-G64 ---
    {
        let data_elems = num_pages * hkv * CTX_PAGE_TOKENS * CTX_HEAD_DIM;
        let scale_elems = num_pages * hkv * CTX_PAGE_TOKENS * 2;
        let mut kp_h = vec![0i8; data_elems];
        let mut vp_h = vec![0i8; data_elems];
        let mut ks_h = vec![0u16; scale_elems];
        let mut vs_h = vec![0u16; scale_elems];
        for pos in 0..seq_len {
            let pg = page_table_host[pos / CTX_PAGE_TOKENS] as usize;
            let off = pos % CTX_PAGE_TOKENS;
            for h in 0..hkv {
                let s = (pos * hkv + h) * CTX_HEAD_DIM;
                let tok = (pg * hkv + h) * CTX_PAGE_TOKENS + off;
                for g in 0..2 {
                    let ks = &k_full[s + g * 64..s + (g + 1) * 64];
                    let vs = &v_full[s + g * 64..s + (g + 1) * 64];
                    let ksc = (ks.iter().fold(0.0f32, |m, &x| m.max(x.abs())) / 127.0).max(1e-8);
                    let vsc = (vs.iter().fold(0.0f32, |m, &x| m.max(x.abs())) / 127.0).max(1e-8);
                    let ksh = context_shift::f32_to_f16_bits(ksc);
                    let vsh = context_shift::f32_to_f16_bits(vsc);
                    ks_h[tok * 2 + g] = ksh;
                    vs_h[tok * 2 + g] = vsh;
                    let ik = 1.0 / context_shift::f16_bits_to_f32(ksh).max(1e-8);
                    let iv = 1.0 / context_shift::f16_bits_to_f32(vsh).max(1e-8);
                    for i in 0..64 {
                        kp_h[tok * 128 + g * 64 + i] = (ks[i] * ik).round().clamp(-127.0, 127.0) as i8;
                        vp_h[tok * 128 + g * 64 + i] = (vs[i] * iv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
        let mut kp_d = upload(&ctx, &kp_h);
        let mut vp_d = upload(&ctx, &vp_h);
        let mut ks_d = upload(&ctx, &ks_h);
        let mut vs_d = upload(&ctx, &vs_h);
        ctx.synchronize().unwrap();

        let t0 = Instant::now();
        shifter
            .shift_paged_int8(
                &plan,
                &mut kp_d,
                &mut vp_d,
                &mut ks_d,
                &mut vs_d,
                &page_table_host,
                num_pages,
                hkv,
                rope_base,
            )
            .expect("shift_paged_int8");
        ctx.synchronize().unwrap();
        let shift_ms = t0.elapsed().as_secs_f64() * 1e3;

        let (qp, kp, vp, ptp, ksp, vsp, wsp) = (
            dq.device_ptr(),
            kp_d.device_ptr(),
            vp_d.device_ptr(),
            page_table_d.device_ptr(),
            ks_d.device_ptr(),
            vs_d.device_ptr(),
            ws.device_ptr(),
        );
        let mut args = [
            ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&ptp).cast_mut().cast(),
            ptr::from_ref(&ksp).cast_mut().cast(),
            ptr::from_ref(&vsp).cast_mut().cast(),
            ptr::from_ref(&wsp).cast_mut().cast(),
            ptr::from_ref(&group).cast_mut().cast(),
            ptr::from_ref(&hkv32).cast_mut().cast(),
            ptr::from_ref(&splits).cast_mut().cast(),
            ptr::from_ref(&tail32).cast_mut().cast(),
            ptr::from_ref(&scale).cast_mut().cast(),
        ];
        unsafe {
            stage1_int8
                .launch([grid_x, splits, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)
                .expect("launch stage1_int8");
        }
        let gpu_out = run_merge(&stream);
        let rep = error_report(&ref_out, &gpu_out);
        println!(
            "V100 Paged INT8 ContextShift (seq={seq_len}->{}): shift={shift_ms:.3} ms attn l2_rel={:.3e} max_abs={:.3e}",
            plan.new_seq_len, rep.l2_rel, rep.max_abs
        );
        assert_eq!(rep.non_finite_count, 0);
        assert!(rep.l2_rel < 2e-2, "Paged INT8 context shift mismatch: {rep:?}");
    }

    // --- 3) Paged Q4_0-G64 (appended via live V100 SM70 paged_append_q4_g64!) ---
    {
        let mut kp_d = ctx.alloc(num_pages * hkv * CTX_PAGE_TOKENS * 64).unwrap();
        let mut vp_d = ctx.alloc(num_pages * hkv * CTX_PAGE_TOKENS * 64).unwrap();
        let mut ks_d = ctx.alloc(num_pages * hkv * CTX_PAGE_TOKENS * 4).unwrap();
        let mut vs_d = ctx.alloc(num_pages * hkv * CTX_PAGE_TOKENS * 4).unwrap();
        let mut kin_d = ctx.alloc(hkv * CTX_HEAD_DIM * 4).unwrap();
        let mut vin_d = ctx.alloc(hkv * CTX_HEAD_DIM * 4).unwrap();
        for pos in 0..seq_len {
            let s = pos * hkv * CTX_HEAD_DIM;
            kin_d.copy_from(&k_full[s..s + hkv * CTX_HEAD_DIM]).unwrap();
            vin_d.copy_from(&v_full[s..s + hkv * CTX_HEAD_DIM]).unwrap();
            let (kinp, vinp, kp, vp, ksp, vsp, ptp) = (
                kin_d.device_ptr(),
                vin_d.device_ptr(),
                kp_d.device_ptr(),
                vp_d.device_ptr(),
                ks_d.device_ptr(),
                vs_d.device_ptr(),
                page_table_d.device_ptr(),
            );
            let pos32 = pos as u32;
            let mut aargs = [
                ptr::from_ref(&kinp).cast_mut().cast::<c_void>(),
                ptr::from_ref(&vinp).cast_mut().cast(),
                ptr::from_ref(&kp).cast_mut().cast(),
                ptr::from_ref(&vp).cast_mut().cast(),
                ptr::from_ref(&ksp).cast_mut().cast(),
                ptr::from_ref(&vsp).cast_mut().cast(),
                ptr::from_ref(&ptp).cast_mut().cast(),
                ptr::from_ref(&hkv32).cast_mut().cast(),
                ptr::from_ref(&pos32).cast_mut().cast(),
            ];
            unsafe {
                append_q4
                    .launch([hkv32, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut aargs)
                    .expect("launch paged_append_q4_g64");
            }
        }
        stream.synchronize().unwrap();

        let t0 = Instant::now();
        shifter
            .shift_paged_q4(
                &plan,
                &mut kp_d,
                &mut vp_d,
                &mut ks_d,
                &mut vs_d,
                &page_table_host,
                num_pages,
                hkv,
                rope_base,
            )
            .expect("shift_paged_q4");
        ctx.synchronize().unwrap();
        let shift_ms = t0.elapsed().as_secs_f64() * 1e3;

        let (qp, kp, vp, ptp, ksp, vsp, wsp) = (
            dq.device_ptr(),
            kp_d.device_ptr(),
            vp_d.device_ptr(),
            page_table_d.device_ptr(),
            ks_d.device_ptr(),
            vs_d.device_ptr(),
            ws.device_ptr(),
        );
        let mut args = [
            ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&ptp).cast_mut().cast(),
            ptr::from_ref(&ksp).cast_mut().cast(),
            ptr::from_ref(&vsp).cast_mut().cast(),
            ptr::from_ref(&wsp).cast_mut().cast(),
            ptr::from_ref(&group).cast_mut().cast(),
            ptr::from_ref(&hkv32).cast_mut().cast(),
            ptr::from_ref(&splits).cast_mut().cast(),
            ptr::from_ref(&tail32).cast_mut().cast(),
            ptr::from_ref(&scale).cast_mut().cast(),
        ];
        unsafe {
            stage1_q4
                .launch([grid_x, splits, 1], [128, 1, 1], 0, stream.as_raw(), &mut args)
                .expect("launch stage1_q4");
        }
        let gpu_out = run_merge(&stream);
        let rep = error_report(&ref_out, &gpu_out);
        println!(
            "V100 Paged Q4   ContextShift (seq={seq_len}->{}): shift={shift_ms:.3} ms attn l2_rel={:.3e} max_abs={:.3e}",
            plan.new_seq_len, rep.l2_rel, rep.max_abs
        );
        assert_eq!(rep.non_finite_count, 0);
        assert!(rep.l2_rel < 1.2e-1, "Paged Q4 context shift mismatch: {rep:?}");
    }
}
