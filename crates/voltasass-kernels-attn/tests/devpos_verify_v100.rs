use std::ffi::c_void;
use voltasass_kernels_attn::*;
use voltasass_runtime::*;
use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

const PAGE: usize = KV_PAGE_TOKENS as usize;
const WORKSPACE_STRIDE: usize = 528;

fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, xs: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(xs).max(4)).unwrap();
    if !xs.is_empty() {
        buf.copy_from(xs).unwrap();
    }
    buf
}

fn random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn half(bits: u16) -> f64 {
    let e = (bits >> 10) & 31;
    let mant = f64::from(bits & 1023);
    let mag = if e == 0 {
        mant * 2f64.powi(-24)
    } else {
        (1024. + mant) * 2f64.powi(i32::from(e) - 25)
    };
    if bits & 0x8000 == 0 {
        mag
    } else {
        -mag
    }
}

fn time_major(x: &[f32], h: usize, m: usize, d: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for t in 0..m {
        for head in 0..h {
            let base = (head * m + t) * d;
            out.extend(x[base..base + d].iter().copied().map(f64::from));
        }
    }
    out
}

fn paged_tensor(
    ctx: &CudaContext,
    format: PagedKvFormat,
    hk: usize,
    s: usize,
    table: &[u32],
    capacity: usize,
    mut seed: u32,
) -> (DeviceBuffer, Option<DeviceBuffer>, Vec<f64>) {
    let d = 128;
    let rows = capacity * hk * PAGE;
    let int8 = format == PagedKvFormat::Int8G64;
    let mut codes = vec![0xffu8; rows * d * if int8 { 1 } else { 2 }];
    let mut scales = if int8 {
        vec![0x7e00u16; rows * 2]
    } else {
        Vec::new()
    };
    let mut logical = Vec::with_capacity(s * hk * d);
    for t in 0..s {
        for h in 0..hk {
            let row = (table[t / PAGE] as usize * hk + h) * PAGE + t % PAGE;
            for g in 0..2 {
                let scale = if int8 {
                    let bits = 0x2000 | (random(&mut seed) as u16 & 0x07ff);
                    scales[row * 2 + g] = bits;
                    half(bits)
                } else {
                    1.
                };
                for j in 0..64 {
                    let i = row * d + 64 * g + j;
                    let r = random(&mut seed);
                    if int8 {
                        let b = r as u8;
                        codes[i] = b;
                        logical.push(f64::from(b as i8) * scale);
                    } else {
                        let bits = (r as u16 & 0x83ff) | (((r >> 16) % 16) as u16) << 10;
                        codes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                        logical.push(half(bits));
                    }
                }
            }
        }
    }
    (
        upload(ctx, &codes),
        int8.then(|| upload(ctx, &scales)),
        logical,
    )
}

#[test]
fn devpos_paged_gqa4_accuracy_and_excess_cta_exit() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_fp16, bin_fp16) = build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin();
    let (m_int8, bin_int8) = build_gqa_decode_paged_int8_gqa4_devpos_stage1_cubin();
    let (m_merge, bin_merge) = build_gqa_decode_splitkv_merge_devpos_f32_cubin();
    let fn_fp16 = ctx
        .load_cubin(&bin_fp16)
        .unwrap()
        .get_function(&m_fp16.name)
        .unwrap();
    let fn_int8 = ctx
        .load_cubin(&bin_int8)
        .unwrap()
        .get_function(&m_int8.name)
        .unwrap();
    let fn_merge = ctx
        .load_cubin(&bin_merge)
        .unwrap()
        .get_function(&m_merge.name)
        .unwrap();

    let d = 128usize;
    let max_splits = 8u32;
    let capacity = 16usize;
    let full_seq = 301usize;
    let table: Vec<u32> = (0..max_splits as usize)
        .map(|p| ((5 + 13 * p) % capacity) as u32)
        .collect();
    let dt = upload(&ctx, &table);
    let mut pos_dev_buf = ctx.alloc(4).unwrap();
    let mut scale = 1.0f32 / (d as f32).sqrt();

    for (hq, hk) in [(32usize, 8usize), (24, 8)] {
        let mut seed = 101 + hq as u32;
        let q: Vec<f32> = (0..hq * d)
            .map(|_| (random(&mut seed) as i32) as f32 / i32::MAX as f32)
            .collect();
        let dq = upload(&ctx, &q);
        let work = ctx.alloc(hq * max_splits as usize * WORKSPACE_STRIDE).unwrap();

        for format in [PagedKvFormat::Fp16, PagedKvFormat::Int8G64] {
            let (k_buf, ks_buf, kref_all) =
                paged_tensor(&ctx, format, hk, full_seq, &table, capacity, 283);
            let (v_buf, vs_buf, vref_all) =
                paged_tensor(&ctx, format, hk, full_seq, &table, capacity, 701);

            for pos in [0u32, 17, 127, 128, 200, 300] {
                let seq = (pos + 1) as usize;
                pos_dev_buf.copy_from(&[pos]).unwrap();
                let out = upload(&ctx, &vec![f32::NAN; hq * d + 16]);
                let lse = upload(&ctx, &vec![f32::NAN; hq + 16]);

                let mut q_ptr = dq.device_ptr();
                let mut k_ptr = k_buf.device_ptr();
                let mut v_ptr = v_buf.device_ptr();
                let mut t_ptr = dt.device_ptr();
                let mut w_ptr = work.device_ptr();
                let mut p_ptr = pos_dev_buf.device_ptr();
                let mut group = (hq / hk) as u32;
                let mut hkv = hk as u32;
                let mut out_ptr = out.device_ptr();
                let mut lse_ptr = lse.device_ptr();

                let grid_x = hkv * group.div_ceil(4);
                unsafe {
                    if format == PagedKvFormat::Int8G64 {
                        let mut ks_ptr = ks_buf.as_ref().unwrap().device_ptr();
                        let mut vs_ptr = vs_buf.as_ref().unwrap().device_ptr();
                        fn_int8
                            .launch(
                                [grid_x, max_splits, 1],
                                [128, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&mut q_ptr),
                                    arg(&mut k_ptr),
                                    arg(&mut v_ptr),
                                    arg(&mut t_ptr),
                                    arg(&mut ks_ptr),
                                    arg(&mut vs_ptr),
                                    arg(&mut w_ptr),
                                    arg(&mut p_ptr),
                                    arg(&mut group),
                                    arg(&mut hkv),
                                    arg(&mut scale),
                                ],
                            )
                            .unwrap();
                    } else {
                        fn_fp16
                            .launch(
                                [grid_x, max_splits, 1],
                                [128, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&mut q_ptr),
                                    arg(&mut k_ptr),
                                    arg(&mut v_ptr),
                                    arg(&mut t_ptr),
                                    arg(&mut w_ptr),
                                    arg(&mut p_ptr),
                                    arg(&mut group),
                                    arg(&mut hkv),
                                    arg(&mut scale),
                                ],
                            )
                            .unwrap();
                    }
                    fn_merge
                        .launch(
                            [hq as u32, 1, 1],
                            [32, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut [
                                arg(&mut w_ptr),
                                arg(&mut out_ptr),
                                arg(&mut lse_ptr),
                                arg(&mut p_ptr),
                            ],
                        )
                        .unwrap();
                }
                stream.synchronize().unwrap();

                let oracle = causal_gqa_attention_f64(
                    &q.iter().copied().map(f64::from).collect::<Vec<_>>(),
                    &kref_all[..seq * hk * d],
                    &vref_all[..seq * hk * d],
                    AttentionShape {
                        queries: 1,
                        query_heads: hq,
                        kv_heads: hk,
                        head_dim: d,
                        keys: seq,
                        query_start: seq - 1,
                    },
                    None,
                );
                for (name, want, buf) in [("out", oracle.output, &out), ("lse", oracle.lse, &lse)] {
                    let mut got = vec![0f32; want.len() + 16];
                    buf.copy_to(&mut got).unwrap();
                    assert!(
                        got[want.len()..].iter().all(|x| x.is_nan()),
                        "guard corrupted for {format:?} hq={hq} pos={pos} {name}"
                    );
                    got.truncate(want.len());
                    let rep = error_report(&want, &got.into_iter().map(f64::from).collect::<Vec<_>>());
                    assert!(
                        rep.non_finite_count == 0 && rep.l2_rel <= 5e-4,
                        "devpos {format:?} hq={hq} pos={pos} {name}: {rep:?}"
                    );
                }
            }
            println!(
                "devpos {format:?} hq={hq} hk={hk} max_splits={max_splits}: all pos=[0,17,127,128,200,300] passed"
            );
        }
    }
}

#[test]
fn verify_attn_f32_accuracy() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_kern, bin) = build_gqa_verify_attn_f32_cubin();
    let func = ctx
        .load_cubin(&bin)
        .unwrap()
        .get_function(&m_kern.name)
        .unwrap();

    let (hq, hk) = (32usize, 8usize);
    for d in [64usize, 128usize] {
        let mut scale = 1.0f32 / (d as f32).sqrt();
        for start_pos in [0usize, 17, 127, 128, 200] {
            for m in [1usize, 4, 8] {
                let total_keys = start_pos + m;
                let kv_stride = total_keys + 13; // test non-compact KV cache stride
                let mut seed = 1000 + (d * 17 + start_pos * 7 + m) as u32;
                let q: Vec<f32> = (0..hq * m * d)
                    .map(|_| (random(&mut seed) as i32) as f32 / i32::MAX as f32)
                    .collect();
                let mut k = vec![f32::NAN; hk * kv_stride * d];
                let mut v = vec![f32::NAN; hk * kv_stride * d];
                for h in 0..hk {
                    for t in 0..total_keys {
                        let base = (h * kv_stride + t) * d;
                        for j in 0..d {
                            k[base + j] = (random(&mut seed) as i32) as f32 / i32::MAX as f32;
                            v[base + j] = (random(&mut seed) as i32) as f32 / i32::MAX as f32;
                        }
                    }
                }
                let dq = upload(&ctx, &q);
                let dk = upload(&ctx, &k);
                let dv = upload(&ctx, &v);
                let out = upload(&ctx, &vec![f32::NAN; hq * m * d + 16]);
                let lse = upload(&ctx, &vec![f32::NAN; hq * m + 16]);

                let mut q_ptr = dq.device_ptr();
                let mut k_ptr = dk.device_ptr();
                let mut v_ptr = dv.device_ptr();
                let mut out_ptr = out.device_ptr();
                let mut lse_ptr = lse.device_ptr();
                let mut hq_u = hq as u32;
                let mut hk_u = hk as u32;
                let mut m_u = m as u32;
                let mut sp_u = start_pos as u32;
                let mut stride_u = kv_stride as u32;
                let mut d_u = d as u32;

                unsafe {
                    func.launch(
                        [hq_u, m_u, 1],
                        [32, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            arg(&mut q_ptr),
                            arg(&mut k_ptr),
                            arg(&mut v_ptr),
                            arg(&mut out_ptr),
                            arg(&mut lse_ptr),
                            arg(&mut hq_u),
                            arg(&mut hk_u),
                            arg(&mut m_u),
                            arg(&mut sp_u),
                            arg(&mut stride_u),
                            arg(&mut d_u),
                            arg(&mut scale),
                        ],
                    )
                    .unwrap();
                }
                stream.synchronize().unwrap();

                // Pack K/V in oracle time-major [total_keys, hk, d]
                let mut k_ref = Vec::with_capacity(total_keys * hk * d);
                let mut v_ref = Vec::with_capacity(total_keys * hk * d);
                for t in 0..total_keys {
                    for h in 0..hk {
                        let base = (h * kv_stride + t) * d;
                        k_ref.extend(k[base..base + d].iter().copied().map(f64::from));
                        v_ref.extend(v[base..base + d].iter().copied().map(f64::from));
                    }
                }
                let oracle = causal_gqa_attention_f64(
                    &time_major(&q, hq, m, d),
                    &k_ref,
                    &v_ref,
                    AttentionShape {
                        queries: m,
                        query_heads: hq,
                        kv_heads: hk,
                        head_dim: d,
                        keys: total_keys,
                        query_start: start_pos,
                    },
                    None,
                );

                let mut got_out = vec![0f32; hq * m * d + 16];
                out.copy_to(&mut got_out).unwrap();
                assert!(got_out[hq * m * d..].iter().all(|x| x.is_nan()));
                got_out.truncate(hq * m * d);
                let rep_out = error_report(&oracle.output, &time_major(&got_out, hq, m, d));
                assert!(
                    rep_out.non_finite_count == 0 && rep_out.l2_rel <= 5e-4,
                    "verify_f32 D={d} start_pos={start_pos} M={m} out: {rep_out:?}"
                );

                let mut got_lse = vec![0f32; hq * m + 16];
                lse.copy_to(&mut got_lse).unwrap();
                assert!(got_lse[hq * m..].iter().all(|x| x.is_nan()));
                got_lse.truncate(hq * m);
                let rep_lse = error_report(&oracle.lse, &time_major(&got_lse, hq, m, 1));
                assert!(
                    rep_lse.non_finite_count == 0 && rep_lse.l2_rel <= 5e-4,
                    "verify_f32 D={d} start_pos={start_pos} M={m} lse: {rep_lse:?}"
                );
            }
        }
        println!("verify_f32 D={d}: all M=[1,4,8] x start_pos=[0,17,127,128,200] passed");
    }
}

#[test]
fn verify_paged_fp16_and_int8_accuracy() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_fp16, bin_fp16) = build_gqa_verify_paged_fp16_cubin();
    let (m_int8, bin_int8) = build_gqa_verify_paged_int8_cubin();
    let fn_fp16 = ctx
        .load_cubin(&bin_fp16)
        .unwrap()
        .get_function(&m_fp16.name)
        .unwrap();
    let fn_int8 = ctx
        .load_cubin(&bin_int8)
        .unwrap()
        .get_function(&m_int8.name)
        .unwrap();

    let (hq, hk, d) = (32usize, 8usize, 128usize);
    let mut scale = 1.0f32 / (d as f32).sqrt();

    for format in [PagedKvFormat::Fp16, PagedKvFormat::Int8G64] {
        for start_pos in [0usize, 17, 127, 128, 200] {
            for m in [1usize, 4, 8] {
                let total_keys = start_pos + m;
                let pages = total_keys.div_ceil(PAGE);
                let capacity = pages.max(8).next_power_of_two();
                let table: Vec<u32> = (0..pages)
                    .map(|p| ((5 + 13 * p) % capacity) as u32)
                    .collect();
                let dt = upload(&ctx, &table);

                let mut seed = 3000 + (start_pos * 11 + m) as u32;
                let q: Vec<f32> = (0..hq * m * d)
                    .map(|_| (random(&mut seed) as i32) as f32 / i32::MAX as f32)
                    .collect();
                let dq = upload(&ctx, &q);
                let (k_buf, ks_buf, kref) =
                    paged_tensor(&ctx, format, hk, total_keys, &table, capacity, 283 + m as u32);
                let (v_buf, vs_buf, vref) =
                    paged_tensor(&ctx, format, hk, total_keys, &table, capacity, 701 + m as u32);
                let out = upload(&ctx, &vec![f32::NAN; hq * m * d + 16]);
                let lse = upload(&ctx, &vec![f32::NAN; hq * m + 16]);

                let mut q_ptr = dq.device_ptr();
                let mut k_ptr = k_buf.device_ptr();
                let mut v_ptr = v_buf.device_ptr();
                let mut t_ptr = dt.device_ptr();
                let mut out_ptr = out.device_ptr();
                let mut lse_ptr = lse.device_ptr();
                let mut group = (hq / hk) as u32;
                let mut hkv = hk as u32;
                let mut m_u = m as u32;
                let mut sp_u = start_pos as u32;

                unsafe {
                    if format == PagedKvFormat::Int8G64 {
                        let mut ks_ptr = ks_buf.as_ref().unwrap().device_ptr();
                        let mut vs_ptr = vs_buf.as_ref().unwrap().device_ptr();
                        fn_int8
                            .launch(
                                [hq as u32, m_u, 1],
                                [32, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&mut q_ptr),
                                    arg(&mut k_ptr),
                                    arg(&mut v_ptr),
                                    arg(&mut t_ptr),
                                    arg(&mut ks_ptr),
                                    arg(&mut vs_ptr),
                                    arg(&mut out_ptr),
                                    arg(&mut lse_ptr),
                                    arg(&mut group),
                                    arg(&mut hkv),
                                    arg(&mut m_u),
                                    arg(&mut sp_u),
                                    arg(&mut scale),
                                ],
                            )
                            .unwrap();
                    } else {
                        fn_fp16
                            .launch(
                                [hq as u32, m_u, 1],
                                [32, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&mut q_ptr),
                                    arg(&mut k_ptr),
                                    arg(&mut v_ptr),
                                    arg(&mut t_ptr),
                                    arg(&mut out_ptr),
                                    arg(&mut lse_ptr),
                                    arg(&mut group),
                                    arg(&mut hkv),
                                    arg(&mut m_u),
                                    arg(&mut sp_u),
                                    arg(&mut scale),
                                ],
                            )
                            .unwrap();
                    }
                }
                stream.synchronize().unwrap();

                let oracle = causal_gqa_attention_f64(
                    &time_major(&q, hq, m, d),
                    &kref,
                    &vref,
                    AttentionShape {
                        queries: m,
                        query_heads: hq,
                        kv_heads: hk,
                        head_dim: d,
                        keys: total_keys,
                        query_start: start_pos,
                    },
                    None,
                );

                let mut got_out = vec![0f32; hq * m * d + 16];
                out.copy_to(&mut got_out).unwrap();
                assert!(got_out[hq * m * d..].iter().all(|x| x.is_nan()));
                got_out.truncate(hq * m * d);
                let rep_out = error_report(&oracle.output, &time_major(&got_out, hq, m, d));
                assert!(
                    rep_out.non_finite_count == 0 && rep_out.l2_rel <= 5e-4,
                    "verify_paged {format:?} start_pos={start_pos} M={m} out: {rep_out:?}"
                );

                let mut got_lse = vec![0f32; hq * m + 16];
                lse.copy_to(&mut got_lse).unwrap();
                assert!(got_lse[hq * m..].iter().all(|x| x.is_nan()));
                got_lse.truncate(hq * m);
                let rep_lse = error_report(&oracle.lse, &time_major(&got_lse, hq, m, 1));
                assert!(
                    rep_lse.non_finite_count == 0 && rep_lse.l2_rel <= 5e-4,
                    "verify_paged {format:?} start_pos={start_pos} M={m} lse: {rep_lse:?}"
                );
            }
        }
        println!("verify_paged {format:?}: all M=[1,4,8] x start_pos=[0,17,127,128,200] passed");
    }
}
