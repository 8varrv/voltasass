//! One warp per KV head. Host bindings select the physical page and token
//! slot; the kernel strides between heads and quantizes independent G64 rows.
use crate::native::*;
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;
pub(crate) fn cvt(d: u8, b: u8, half: bool) -> Instruction {
    Instruction {
        lo: if half { 0x7304 } else { 0x7305 } | (d as u64) << 16 | (b as u64) << 32,
        hi: if half { 0x200800 } else { 0x203100 },
    }
}
pub(crate) fn narrow_store(ptr: u8, val: u8, half: bool) -> Instruction {
    let mut i = stg(ptr, val, Width::B32, Scope::Sys);
    i.hi = (i.hi & !(7 << 9)) | (if half { 2 } else { 0 } << 9);
    i
}
fn max(d: u8, a: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7209 | (d as u64) << 16 | (a as u64) << 24 | (b as u64) << 32,
        hi: 0x07800000,
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Single,
    Batch,
    DevPos,
}
pub(crate) fn image(int8: bool) -> (KernelManifest, Vec<u8>) {
    build(int8, Mode::Single)
}
pub(crate) fn prefill(int8: bool) -> (KernelManifest, Vec<u8>) {
    build(int8, Mode::Batch)
}
pub(crate) fn devpos(int8: bool) -> (KernelManifest, Vec<u8>) {
    build(int8, Mode::DevPos)
}
fn build(int8: bool, mode: Mode) -> (KernelManifest, Vec<u8>) {
    let batch = mode == Mode::Batch;
    let devpos = mode == Mode::DevPos;
    let mut params = vec![P::ptr("k"), P::ptr("v"), P::ptr("kc"), P::ptr("vc")];
    if int8 {
        params.extend([P::ptr("ks"), P::ptr("vs")]);
    }
    if batch {
        params.extend([
            P::ptr("flash_k"),
            P::ptr("flash_v"),
            P::u32("seq"),
            P::u32("hk"),
        ]);
    } else if devpos {
        params.extend([P::ptr("pos_dev"), P::u32("hk")]);
    }
    let m = manifest(
        match (mode, int8) {
            (Mode::Batch, true) => "prefill_append_i8",
            (Mode::Batch, false) => "prefill_append_f16",
            (Mode::DevPos, true) => "append_int8_g64_devpos",
            (Mode::DevPos, false) => "append_fp16_devpos",
            (Mode::Single, true) => "append_int8_g64",
            (Mode::Single, false) => "append_fp16",
        },
        params,
    );
    let mut c = Code(vec![]);
    let mut regs = vec![12, 14, 16, 18];
    if int8 {
        regs.extend([20, 22]);
    }
    if batch {
        regs.extend([30, 32, 34, 35]);
    } else if devpos {
        regs.extend([30, 35]);
    }
    c.params(&m, &regs);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX));
    c.op(isetp_u32(0, Compare::Eq, 0, RZ));
    let elem = if int8 { 1 } else { 2 };
    if batch || devpos {
        if batch {
            let mut pos = s2r(9, Special::CtaidX);
            pos.hi += 1 << 8;
            c.result(pos);
            c.op(imad(3, 9, 35, RZ));
            c.op(mov32i(2, 512));
            for ptr in [12, 14] {
                c.op(imad_wide(ptr, 3, 2, ptr));
            }
            c.op(imad(3, 1, 34, 9));
            c.op(mov32i(2, 128));
            c.op(imad(3, 3, 2, 0));
            c.op(mov32i(2, 4));
            for ptr in [30, 32] {
                c.op(imad_wide(ptr, 3, 2, ptr));
            }
        } else {
            c.result(ldg(9, 30, Width::B32, Scope::Sys));
        }
        c.op(mov32i(2, 127));
        c.op(lop3(3, 9, 2, RZ, 0xc0));
        c.op(mov32i(2, 7));
        c.op(shf_r_hi(9, RZ, 2, 9));
        c.op(mov32i(2, 128));
        c.op(imad(9, 9, 2, RZ));
        c.op(imad(9, 9, 35, 3));
        c.op(mov32i(2, 128 * elem));
        for ptr in [16, 18] {
            c.op(imad_wide(ptr, 9, 2, ptr));
        }
        if int8 {
            c.op(mov32i(2, 4));
            for ptr in [20, 22] {
                c.op(imad_wide(ptr, 9, 2, ptr));
            }
        }
    }
    for (src, dst, scale) in [(12, 16, 20), (14, 18, 22)] {
        c.op(mov32i(2, 128));
        c.op(imad(3, 1, 2, 0));
        c.op(mov32i(2, 4));
        c.op(imad_wide(24, 3, 2, src));
        c.op(mov32i(2, 128 * 128));
        c.op(imad(3, 1, 2, 0));
        c.op(mov32i(2, elem));
        c.op(imad_wide(26, 3, 2, dst));
        if int8 {
            c.op(mov32i(2, 128 * 4));
            c.op(imad_wide(28, 1, 2, scale));
        }
        for g in 0..2 {
            for j in 0..2 {
                let mut load = ldg(4 + j, 24, Width::B32, Scope::Sys);
                load.lo |= u64::from(g * 64 + j * 32) * 4 << 40;
                c.result(load);
            }
            if int8 {
                c.op(mov32i(2, 0x7fffffff)); // |x|, |y|
                c.op(lop3(6, 4, 2, RZ, 0xc0));
                c.op(lop3(7, 5, 2, RZ, 0xc0));
                c.op(max(6, 6, 7));
                for d in [16, 8, 4, 2, 1] {
                    c.result(butterfly(7, 6, d));
                    c.op(max(6, 6, 7));
                }
                c.op(mov32i(2, (1f32 / 127.).to_bits()));
                c.op(fmul(6, 6, 2));
                // A nonzero representable FP16 scale also covers all-zero rows.
                c.op(mov32i(2, 2f32.powi(-24).to_bits()));
                c.op(max(6, 6, 2));
                c.result(cvt(7, 6, true));
                let mut store = narrow_store(28, 7, true).pred(0, false);
                store.lo |= u64::from(g) * 2 << 40;
                c.store(store);
                if batch {
                    c.op(widen_half(36, 7));
                }
                c.result(mufu(7, 6, Mufu::Rcp));
            }
            for j in 0..2 {
                if int8 {
                    c.op(fmul(4 + j, 4 + j, 7));
                }
                c.result(cvt(8, 4 + j, !int8));
                let mut store = narrow_store(26, 8, !int8);
                store.lo |= u64::from(g * 64 + j * 32) * u64::from(elem) << 40;
                c.store(store);
                if batch {
                    if int8 {
                        c.result(Instruction {
                            lo: 0x7306 | 8 << 16 | 8 << 32,
                            hi: 0x1400,
                        });
                        c.op(fmul(8, 8, 36));
                    } else {
                        c.op(widen_half(8, 8));
                    }
                    let mut st = stg(if src == 12 { 30 } else { 32 }, 8, Width::B32, Scope::Sys);
                    st.lo |= u64::from(g * 64 + j * 32) * 4 << 40;
                    c.store(st);
                }
            }
        }
    }
    c.finish(m)
}
pub(crate) fn widen_half(d: u8, src: u8) -> Instruction {
    Instruction {
        lo: 0xa00000ff00007230 | u64::from(d) << 16 | u64::from(src) << 24,
        hi: 0x4800,
    }
}

/// Prepare one D=128 head per 64-thread CTA. The table row has 64 entries,
/// and the cache layout is [physical page, KV head, page token, 128].
pub(crate) fn build_qkv_prep_paged_fp16_devpos_cubin(
    with_qk_norm: bool,
    page_tokens: u32,
) -> Vec<u8> {
    qkv_prep_cubin(with_qk_norm, page_tokens, true)
}

pub(crate) fn qkv_prep_cubin(with_qk_norm: bool, page_tokens: u32, devpos: bool) -> Vec<u8> {
    assert!(page_tokens > 0);
    let mut m = manifest(
        if devpos { "qkv_prep_paged_fp16_devpos" } else { "qkv_prep_paged_fp16" },
        vec![
            P::ptr("qkv"),
            P::ptr("q_gamma"),
            P::ptr("k_gamma"),
            P::ptr("cos"),
            P::ptr("sin"),
            P::ptr("q_out"),
            P::ptr("k_cache"),
            P::ptr("v_cache"),
            if devpos { P::ptr("pos_dev") } else { P::u32("pos") },
            P::u32("hq"),
            P::u32("hk"),
            P::f32("rms_eps"),
        ],
    );
    m.max_threads_per_block = 64;
    if with_qk_norm {
        m.static_shared_bytes = 256;
        m.named_barriers = 1;
    }
    let mut c = Code(vec![]);
    c.params(&m, &[12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31, 32]);
    let offset = |mut i: Instruction, bytes: u32| {
        i.lo |= u64::from(bytes) << 40;
        i
    };
    // R0 = pair index, R1 = packed head index, P0 = Q head.
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(isetp_u32(0, Compare::Lt, 1, 30));
    if devpos {
        c.result(ldg(2, 28, Width::B32, Scope::Sys));
    } else {
        c.op(mov(2, 28));
    }
    c.op(mov32i(3, 128));
    c.op(imad(4, 1, 3, 0));
    c.op(mov32i(3, 4));
    c.op(imad_wide(12, 4, 3, 12));
    c.result(ldg(5, 12, Width::B32, Scope::Sys));
    c.result(offset(ldg(6, 12, Width::B32, Scope::Sys), 256));

    if with_qk_norm {
        // Match rmsnorm_f32's aligned D=128 tree. First reduce contiguous
        // groups of four in each half, then combine groups 16,8,4,2,1 apart.
        for (sum, x) in [(7, 5), (8, 6)] {
            c.op(fmul(sum, x, x));
            for delta in [1, 2] {
                c.result(butterfly(9, sum, delta));
                c.op(fadd(sum, sum, 9));
            }
        }
        c.op(fadd(7, 7, 8));
        c.op(imad(8, 0, 3, RZ));
        c.store(sts(8, 7, Width::B32, 0));
        c.op(bar_sync());
        c.op(mov32i(9, 128));
        c.op(lop3(8, 8, 9, RZ, 0x3c)); // byte address of peer in other warp
        c.result(lds(9, 8, Width::B32, 0));
        c.op(fadd(7, 7, 9));
        for delta in [16, 8, 4] {
            c.result(butterfly(9, 7, delta));
            c.op(fadd(7, 7, 9));
        }
        c.op(mov32i(8, (1.0f32 / 128.0).to_bits()));
        c.op(ffma(7, 7, 8, 32));
        c.result(mufu(7, 7, Mufu::Rsq));
        for r in [14, 15] {
            c.op(sel(r, r, r + 2, 0, false));
        }
        c.op(imad_wide(14, 0, 3, 14));
        c.0.push(ldg(8, 14, Width::B32, Scope::Sys).with_write_sb(0).with_stall(1));
        c.0.push(ldg_off(9, 14, Width::B32, Scope::Sys, 256).with_write_sb(1).with_stall(1));
        c.0.push(fmul(5, 5, 7).with_stall(1));
        c.0.push(fmul(6, 6, 7).with_stall(3));
        c.0.push(fmul(5, 5, 8).with_wait(1).with_stall(1));
        c.0.push(fmul(6, 6, 9).with_wait(2).with_stall(1));
    }

    c.op(mov32i(9, 256));
    for (base, val, sb) in [(18, 7, 0), (20, 8, 1)] {
        // Use wide arithmetic for the position stride independently of lane.
        c.op(imad_wide(base, 2, 9, base));
        c.op(imad_wide(base, 0, 3, base));
        c.0.push(ldg(val, base, Width::B32, Scope::Sys).with_write_sb(sb).with_stall(1));
    }
    c.0.push(fmul(9, 6, 8).with_wait(2).with_stall(1));
    c.0.push(fmul(10, 5, 8).with_stall(3));
    let mut subtract = ffma(9, 5, 7, 9);
    subtract.hi |= 1 << 11; // negate the addend
    c.0.push(subtract.with_wait(1).with_stall(1));
    c.0.push(ffma(10, 6, 7, 10).with_stall(1));

    c.op(imad_wide(22, 4, 3, 22));
    for (val, bytes) in [(9, 0), (10, 256)] {
        c.store(offset(stg(22, val, Width::B32, Scope::Sys), bytes).pred(0, false));
    }
    c.op(exit().pred(0, false));

    // R12 still points at this K pair. V is hk heads farther on.
    c.op(mov32i(3, 512));
    c.op(imad_wide(12, 31, 3, 12));
    c.result(ldg(5, 12, Width::B32, Scope::Sys));
    c.result(offset(ldg(6, 12, Width::B32, Scope::Sys), 256));

    // R7 = page, R8 = token within page. For arbitrary divisors the
    // reciprocal rounded down underestimates the quotient by at most one.
    c.op(mov32i(3, page_tokens.wrapping_neg()));
    if page_tokens.is_power_of_two() {
        c.op(shf_r_u32_hi_imm(
            7,
            RZ,
            page_tokens.trailing_zeros() as u8,
            2,
        ));
        c.op(imad(8, 7, 3, 2));
    } else {
        c.op(mov32i(7, ((1u64 << 32) / u64::from(page_tokens)) as u32));
        c.op(imad_wide(14, 2, 7, RZ));
        c.op(mov(7, 15));
        c.op(imad(8, 7, 3, 2));
        c.op(mov32i(4, page_tokens));
        c.op(isetp_u32(0, Compare::Ge, 8, 4));
        c.op(iadd_imm(7, 7, 1).pred(0, false));
        c.op(iadd3(8, 8, 3, RZ).pred(0, false));
    }
    c.op(mov32i(3, u32::MAX));
    c.op(imad(4, 30, 3, 1)); // kh = cta - hq
    c.op(imad(7, 7, 31, 4));
    c.op(mov32i(3, page_tokens));
    c.op(imad(7, 7, 3, 8));
    c.op(mov32i(3, 256));
    for (dst, low, high) in [(24, 9, 10), (26, 5, 6)] {
        c.op(imad_wide(dst, 7, 3, dst));
        c.op(mov32i(4, 2));
        c.op(imad_wide(dst, 0, 4, dst));
        for (val, bytes) in [(low, 0), (high, 128)] {
            c.result(cvt(8, val, true));
            c.store(offset(narrow_store(dst, 8, true), bytes));
        }
    }
    c.finish(m).1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{mem::size_of_val, ptr};
    use voltasass_pack::fp16::f32_to_f16;
    use voltasass_runtime::{CudaContext, CudaDriver, DeviceBuffer, DeviceScalar};

    fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> DeviceBuffer {
        let mut buf = ctx.alloc(size_of_val(data)).unwrap();
        buf.copy_from(data).unwrap();
        buf
    }

    #[test]
    fn qkv_prep_disassembles() {
        for norm in [false, true] {
            let bytes = build_qkv_prep_paged_fp16_devpos_cubin(norm, 128);
            let path =
                std::env::temp_dir().join(format!("qkv-prep-{}-{norm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            let dump = std::process::Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output();
            std::fs::remove_file(path).unwrap();
            let dump = dump.unwrap();
            let sass = String::from_utf8_lossy(&dump.stdout);
            assert!(
                dump.status.success(),
                "{}",
                String::from_utf8_lossy(&dump.stderr)
            );
            assert!(sass.contains("Function : qkv_prep_paged_fp16_devpos"));
            assert!(sass.contains("F2F.F16.F32"));
            assert_eq!(sass.contains("MUFU.RSQ"), norm);
        }
    }

    #[test]
    fn qkv_prep_matches_cpu_and_split_kernels() {
        use voltasass_kernels_ops::{build_rmsnorm_f32_cubin, build_rope_f32_devpos_cubin};
        const HQ: usize = 4;
        const HK: usize = 2;
        const GUARD: usize = 8;
        const POSITIONS: [usize; 7] = [0, 1, 15, 16, 31, 37, 128];
        const CACHE_GUARD: u16 = 0x7e55;
        let driver = CudaDriver::load().unwrap();
        let ctx = driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let load = |(m, bin): (KernelManifest, Vec<u8>)| {
            ctx.load_cubin(&bin).unwrap().get_function(&m.name).unwrap()
        };
        let norm_fn = load(build_rmsnorm_f32_cubin());
        let rope_fn = load(build_rope_f32_devpos_cubin());
        let append_fn = load(devpos(false));
        macro_rules! launch {
            ($f:expr,$grid:expr,$threads:expr; $($arg:expr),+) => {{
                // SAFETY: the typed arguments follow the corresponding manifest.
                // All buffers and functions outlive synchronization on this stream.
                unsafe { $f.launch([$grid as u32, 1, 1], [$threads, 1, 1], 0, stream.as_raw(),
                    &mut [$(ptr::from_ref(&$arg).cast_mut().cast()),+]) }.unwrap()
            }}
        }
        let raw: Vec<f32> = (0..(HQ + 2 * HK) * 128)
            .map(|i| (((i * 137 + 17 * i / 128) % 401) as f32 - 200.) / 47.)
            .collect();
        let gamma = |base, slope| {
            (0..128)
                .map(|i| base + i as f32 * slope)
                .collect::<Vec<f32>>()
        };
        let qg = gamma(0.25, 0.003);
        let kg = gamma(1.07, -0.011);
        let (cos, sin): (Vec<_>, Vec<_>) = (0..129 * 64)
            .map(|i| {
                let (s, c) = ((i / 64) as f32 / (1 + i % 64) as f32).sin_cos();
                (c, s)
            })
            .unzip();
        let input = upload(&ctx, &raw);
        let q_gamma = upload(&ctx, &qg);
        let k_gamma = upload(&ctx, &kg);
        let cos_buf = upload(&ctx, &cos);
        let sin_buf = upload(&ctx, &sin);
        let mut position = upload(&ctx, &[0u32]);
        let hq = HQ as u32;
        let hk = HK as u32;
        let eps = 0.013f32;
        for norm in [false, true] {
            let split = upload(&ctx, &raw);
            let rotated = ctx.alloc((HQ + HK) * 512).unwrap();
            if norm {
                let k = split.device_ptr() + (HQ * 512) as u64;
                launch!(norm_fn,HQ,128;split.device_ptr(),q_gamma.device_ptr(),split.device_ptr(),hq,128u32,eps);
                launch!(norm_fn,HK,128;k,k_gamma.device_ptr(),k,hk,128u32,eps);
            }
            let v = input.device_ptr() + ((HQ + HK) * 512) as u64;
            let split_k = ctx.alloc(2 * 128 * HK * 256).unwrap();
            let split_v = ctx.alloc(2 * 128 * HK * 256).unwrap();
            let mut ref_k = vec![0u16; split_k.size_bytes() / 2];
            let mut ref_v = ref_k.clone();
            for page in [16usize, 15, 128] {
                let bin = build_qkv_prep_paged_fp16_devpos_cubin(norm, page as u32);
                let fused = ctx
                    .load_cubin(&bin)
                    .unwrap()
                    .get_function("qkv_prep_paged_fp16_devpos")
                    .unwrap();
                let mut want_k =
                    vec![CACHE_GUARD; 2 * GUARD + 129usize.div_ceil(page) * page * HK * 128];
                let mut want_v = want_k.clone();
                let mut got_k = want_k.clone();
                let mut got_v = want_v.clone();
                let kc = upload(&ctx, &want_k);
                let vc = upload(&ctx, &want_v);
                let mut got_q = vec![f32::INFINITY; 2 * GUARD + HQ * 128];
                let q = upload(&ctx, &got_q);
                for pos in POSITIONS {
                    position.copy_from(&[pos as u32]).unwrap();
                    launch!(rope_fn,HQ+HK,64;split.device_ptr(),cos_buf.device_ptr(),sin_buf.device_ptr(),rotated.device_ptr(),position.device_ptr(),hq+hk,128u32);
                    launch!(append_fn,HK,32;rotated.device_ptr()+(HQ*512) as u64,v,split_k.device_ptr(),split_v.device_ptr(),position.device_ptr(),hk);
                    launch!(fused,HQ+HK,64; input.device_ptr(),if norm {q_gamma.device_ptr()} else {0u64},if norm {k_gamma.device_ptr()} else {0u64},
                        cos_buf.device_ptr(),sin_buf.device_ptr(),q.device_ptr()+(GUARD*4) as u64,kc.device_ptr()+(GUARD*2) as u64,
                        vc.device_ptr()+(GUARD*2) as u64,position.device_ptr(),hq,hk,eps);
                    stream.synchronize().unwrap();
                    q.copy_to(&mut got_q).unwrap();
                    kc.copy_to(&mut got_k).unwrap();
                    vc.copy_to(&mut got_v).unwrap();
                    split_k.copy_to(&mut ref_k).unwrap();
                    split_v.copy_to(&mut ref_v).unwrap();
                    for head in 0..HQ + HK {
                        let row = &raw[head * 128..(head + 1) * 128];
                        let rms = (row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / 128.
                            + f64::from(eps))
                        .sqrt();
                        let x = |i: usize| {
                            if norm {
                                f64::from(row[i]) / rms
                                    * f64::from(if head < HQ { qg[i] } else { kg[i] })
                            } else {
                                f64::from(row[i])
                            }
                        };
                        let mut err = 0.;
                        let mut mag = 0.;
                        for i in 0..64 {
                            let (c, s) =
                                (f64::from(cos[pos * 64 + i]), f64::from(sin[pos * 64 + i]));
                            for (j, expected) in [
                                (i, x(i) * c - x(i + 64) * s),
                                (i + 64, x(i + 64) * c + x(i) * s),
                            ] {
                                if head < HQ {
                                    let actual = got_q[GUARD + head * 128 + j];
                                    assert!(actual.is_finite());
                                    err += (f64::from(actual) - expected).powi(2);
                                    mag += expected.powi(2);
                                } else {
                                    let kh = head - HQ;
                                    let slot = |p| (((pos / p * HK + kh) * p + pos % p) * 128) + j;
                                    let dst = GUARD + slot(page);
                                    want_k[dst] = ref_k[slot(128)];
                                    want_v[dst] = ref_v[slot(128)];
                                    // FP16 rounding has its own error budget. Compare the
                                    // quantized CPU reference, as well as the exact GPU bits.
                                    let cpu_k = voltasass_pack::fp16::f16_to_f64(f32_to_f16(
                                        expected as f32,
                                    ));
                                    let actual = voltasass_pack::fp16::f16_to_f64(got_k[dst]);
                                    assert!(actual.is_finite());
                                    err += (actual - cpu_k).powi(2);
                                    mag += cpu_k.powi(2);
                                    assert_eq!(
                                        got_v[dst],
                                        f32_to_f16(raw[(HQ + HK + kh) * 128 + j])
                                    );
                                }
                            }
                        }
                        assert!(
                            (err / mag).sqrt() <= 5e-5,
                            "norm={norm} page={page} pos={pos} head={head}"
                        );
                    }
                    assert!(got_q[..GUARD]
                        .iter()
                        .chain(&got_q[GUARD + HQ * 128..])
                        .all(|&x| x == f32::INFINITY));
                    assert_eq!(got_k, want_k, "K norm={norm} page={page} pos={pos}");
                    assert_eq!(got_v, want_v, "V norm={norm} page={page} pos={pos}");
                }
            }
        }
    }
}
