//! FP32 residual correction for the tensor-core predictor. HMMA supplies
//! a close estimate of both O and log Z. Given these, a single fixed-scale
//! pass needs no running maxima or per-key rescaling of past accumulators:
//! O += sum(exp(score - logZ) * (V - O)) / sum(exp(score - logZ)).
//! The normalization is necessary since logZ came from rounded Q and K.
use crate::native::{butterfly, manifest, Code};
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;

/// One warp per (query position, query head); each lane owns D/32 columns.
pub(crate) fn image(d: u32) -> (KernelManifest, Vec<u8>) {
    let mut m = manifest(
        if d == 64 {
            "attn_correct64"
        } else {
            "attn_correct128"
        },
        vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("o"),
            P::ptr("lse"),
            P::u32("m"),
            P::u32("group"),
            P::f32("scale"),
        ],
    );
    m.reg_count = 64;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 21, 22]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX)); // query
    let mut y = s2r(2, Special::CtaidX);
    y.hi += 1 << 8;
    c.result(y);
    let mut z = s2r(3, Special::CtaidX);
    z.hi += 2 << 8;
    c.result(z); // kv head
    c.op(imad(2, 3, 21, 2)); // absolute query head
    c.op(imad(4, 2, 20, 1));
    c.op(mov32i(5, 4));
    c.op(imad_wide(18, 4, 5, 18));
    c.result(ldg(9, 18, Width::B32, Scope::Sys));
    c.op(mov32i(5, d * 4));
    c.op(imad(6, 3, 20, RZ));
    let n = (d / 32) as u8;
    let w = if n == 2 { Width::B64 } else { Width::B128 };
    c.op(mov32i(7, 4 * u32::from(n)));
    for (ptr, idx) in [(10, 4), (16, 4), (12, 6), (14, 6)] {
        c.op(imad_wide(ptr, idx, 5, ptr));
        c.op(imad_wide(ptr, 0, 7, ptr));
    }
    c.result(ldg(32, 10, w, Scope::Sys));
    c.result(ldg(36, 16, w, Scope::Sys));
    c.op(mov32i(23, (-1f32).to_bits()));
    c.op(fmul(9, 9, 23));
    c.op(mov32i(24, std::f32::consts::LOG2_E.to_bits()));
    c.op(mov32i(8, 1));
    c.op(mov(25, RZ));
    c.op(mov(26, RZ));
    for j in 0..n {
        c.op(mov(48 + j, RZ));
    }
    let start = c.0.len();
    c.result(ldg(40, 12, w, Scope::Sys));
    c.result(ldg(44, 14, w, Scope::Sys));
    c.op(fmul(27, 32, 40));
    for j in 1..n {
        c.op(ffma(27, 32 + j, 40 + j, 27));
    }
    for delta in [16, 8, 4, 2, 1] {
        c.result(butterfly(28, 27, delta));
        c.op(fadd(27, 27, 28));
    }
    c.op(ffma(27, 27, 22, 9));
    c.op(fmul(27, 27, 24));
    c.result(mufu(27, 27, Mufu::Ex2));
    c.op(fadd(26, 26, 27));
    for j in 0..n {
        c.op(ffma(44 + j, 36 + j, 23, 44 + j));
        c.op(ffma(48 + j, 44 + j, 27, 48 + j));
    }
    for ptr in [12, 14] {
        c.op(imad_wide(ptr, 8, 5, ptr));
    }
    c.op(iadd_imm(25, 25, 1));
    c.op(isetp_u32(0, Compare::Le, 25, 1));
    c.op(bra((start as i64 - c.0.len() as i64 - 1) * 16).pred(0, false));
    c.result(mufu(26, 26, Mufu::Rcp));
    for j in 0..n {
        c.op(ffma(36 + j, 48 + j, 26, 36 + j));
    }
    c.store(stg(16, 36, w, Scope::Sys));
    c.finish(m)
}
