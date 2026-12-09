//! Strided device-side layout transforms for the row-major GEMM / head-major
//! attention boundary. x covers features, y tokens, z heads.
use crate::native::*;
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;

pub(crate) enum Op {
    Copy,
    Bias,
    CastHalf,
    Half,
    HalfResidual,
    ScaleHi,
    ScaleLo,
    Rope,
    Gather,
    Silu,
    SiluHalf,
}
pub(crate) fn image(op: Op) -> (KernelManifest, Vec<u8>) {
    use Op::*;
    let mut m = manifest(
        match op {
            Copy => "batch_copy",
            Bias => "bias_add_f32",
            CastHalf => "batch_cast_fp16",
            Half => "batch_half",
            HalfResidual => "batch_half_tail",
            ScaleHi => "scale_hi",
            ScaleLo => "scale_lo",
            Rope => "batch_rope",
            Gather => "batch_embed",
            Silu => "batch_swiglu",
            SiluHalf => "batch_swiglu_half",
        },
        vec![
            P::ptr("src"),
            P::ptr("dst"),
            P::ptr("aux"),
            P::ptr("aux2"),
            P::u32("width"),
            P::u32("sy"),
            P::u32("sz"),
            P::u32("dy"),
            P::u32("dz"),
        ],
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20, 21, 22]);
    for (r, dim) in [(1, 0), (2, 1), (3, 2)] {
        let mut i = s2r(r, Special::CtaidX);
        i.hi += dim << 8;
        c.result(i);
    }
    c.result(s2r(0, Special::TidX));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0));
    c.op(isetp_u32(0, Compare::Ge, 0, 18));
    let half = matches!(op, Half | HalfResidual | SiluHalf);
    if !half {
        c.op(exit().pred(0, false));
    }
    c.op(mov32i(4, 4));
    c.op(imad(6, 2, 21, 0));
    c.op(imad(6, 3, 22, 6));
    c.op(mov32i(
        5,
        if half || matches!(op, CastHalf) { 2 } else { 4 },
    ));
    c.op(imad_wide(12, 6, 5, 12));
    if matches!(op, Gather) {
        c.op(imad_wide(14, 2, 4, 14));
        c.result(ldg(2, 14, Width::B32, Scope::Sys));
        // Embedding table may exceed 4GiB, multiply token by byte row stride wide.
        c.op(imad(19, 19, 4, RZ));
        c.op(imad_wide(10, 2, 19, 10));
        c.op(mov(7, 0));
    } else {
        c.op(imad(7, 2, 19, 0));
        c.op(imad(7, 3, 20, 7));
    }
    if matches!(op, Silu | SiluHalf) {
        c.op(iadd3(7, 7, 7, RZ));
    }
    c.op(imad_wide(10, 7, 4, 10));
    let load = ldg(8, 10, Width::B32, Scope::Sys);
    if half {
        c.op(mov(8, RZ));
        c.result(load.pred(0, true));
    } else {
        c.result(load);
    }
    match op {
        Bias => {
            c.op(imad_wide(14, 0, 4, 14));
            c.result(ldg(9, 14, Width::B32, Scope::Sys));
            c.op(fadd(8, 8, 9));
            c.store(stg(12, 8, Width::B32, Scope::Sys));
        }
        ScaleHi | ScaleLo => {
            c.op(mov32i(5, 0xfff8fff8));
            c.op(lop3(9, 8, 5, RZ, 0xc0));
            if matches!(op, ScaleLo) {
                c.op(Instruction {
                    lo: 0x8000_0000_0000_7230 | 9 << 16 | 8 << 24 | 9 << 32,
                    hi: 0,
                });
            }
            c.store(stg(12, 9, Width::B32, Scope::Sys));
        }
        CastHalf | Half | HalfResidual => {
            if matches!(op, HalfResidual) {
                c.result(crate::paged_append::cvt(9, 8, true));
                c.op(crate::paged_append::widen_half(9, 9));
                c.op(mov32i(5, (-1f32).to_bits()));
                c.op(ffma(8, 9, 5, 8));
            }
            c.result(crate::paged_append::cvt(8, 8, true));
            c.store(crate::paged_append::narrow_store(12, 8, true));
        }
        Rope => {
            c.op(imad_wide(24, 18, 4, 10));
            c.result(ldg(9, 24, Width::B32, Scope::Sys));
            c.op(imad(7, 2, 18, 0));
            c.op(imad_wide(14, 7, 4, 14));
            c.op(imad_wide(16, 7, 4, 16));
            c.result(ldg(26, 14, Width::B32, Scope::Sys));
            c.result(ldg(27, 16, Width::B32, Scope::Sys));
            c.op(fmul(28, 9, 27));
            c.op(mov32i(29, (-1f32).to_bits()));
            c.op(fmul(28, 28, 29));
            c.op(ffma(28, 8, 26, 28));
            c.op(fmul(27, 8, 27));
            c.op(ffma(27, 9, 26, 27));
            c.store(stg(12, 28, Width::B32, Scope::Sys));
            c.op(imad_wide(12, 18, 4, 12));
            c.store(stg(12, 27, Width::B32, Scope::Sys));
        }
        Silu | SiluHalf => {
            let mut up = ldg(9, 10, Width::B32, Scope::Sys);
            up.lo |= 4 << 40;
            if half {
                c.op(mov(9, RZ));
                c.result(up.pred(0, true));
            } else {
                c.result(up);
            }
            c.op(mov32i(5, 0x7fffffff));
            c.op(isetp_u32(0, Compare::Gt, 8, 5));
            c.op(lop3(6, 8, 5, RZ, 0xc0));
            c.op(mov32i(7, (-std::f32::consts::LOG2_E).to_bits()));
            c.op(fmul(6, 6, 7));
            c.result(mufu(6, 6, Mufu::Ex2));
            c.op(fmul(8, 8, 6).pred(0, false));
            c.op(mov32i(7, 1f32.to_bits()));
            c.op(fadd(6, 6, 7));
            c.result(mufu(6, 6, Mufu::Rcp));
            c.op(fmul(8, 8, 6));
            c.op(fmul(8, 8, 9));
            if half {
                c.result(crate::paged_append::cvt(8, 8, true));
                c.store(crate::paged_append::narrow_store(12, 8, true));
            } else {
                c.store(stg(12, 8, Width::B32, Scope::Sys));
            }
        }
        _ => c.store(stg(12, 8, Width::B32, Scope::Sys)),
    }
    c.finish(m)
}
