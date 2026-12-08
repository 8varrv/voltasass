//! Native SM70 pointwise and recurrent kernels for the Qwen35 trunk.
use crate::native::{butterfly, manifest, Code};
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;
type Image = (KernelManifest, Vec<u8>);
fn load(c: &mut Code, d: u8, p: u8, offset: i32) {
    c.result(ldg_off(d, p, Width::B32, Scope::Sys, offset));
}
fn store(c: &mut Code, p: u8, r: u8, offset: i32) {
    c.store(stg_off(p, r, Width::B32, Scope::Sys, offset));
}
fn sigmoid(c: &mut Code, r: u8) {
    c.op(mov32i(9, (-std::f32::consts::LOG2_E).to_bits()));
    c.op(fmul(r, r, 9));
    c.result(mufu(r, r, Mufu::Ex2));
    c.op(mov32i(9, 1f32.to_bits()));
    c.op(fadd(r, r, 9));
    c.result(mufu(r, r, Mufu::Rcp));
}
fn index(c: &mut Code) {
    c.0.push(s2r(0, Special::TidX).with_write_sb(0).with_stall(1));
    c.0.push(s2r(1, Special::CtaidX).with_write_sb(1).with_stall(1));
    c.0.push(mov32i(2, 128).with_stall(4));
    c.0.push(imad(0, 1, 2, 0).with_wait(3).with_stall(4));
}
fn address(c: &mut Code, p: u8, idx: u8, stride: u32) {
    c.op(mov32i(2, stride));
    c.op(imad_wide(p, idx, 2, p));
}
// The host launches exactly one thread per aligned 16-byte vector.
pub(crate) fn zero_state() -> Image {
    let mut m = manifest("qwen_zero_state", vec![P::ptr("state")]);
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.result(s2r(2, Special::TidX));
    c.result(s2r(3, Special::CtaidX));
    c.op(mov32i(5, 16));
    // ptxas SM70 encodings for LEA R2, R3, R2, 7 and
    // IMAD.WIDE.U32 R2, R2, R5, c[0][0x160] (the first pointer).
    c.op(Instruction {
        lo: 0x0000000203027211,
        hi: 0x078e38ff,
    });
    const { assert!(voltasass_core::sm70_hw::PARAM_CBANK_BASE == 0x160) };
    c.op(Instruction {
        lo: 0x0000580002027625,
        hi: 0x078e0005,
    });
    // STG.E.128.SYS [R2], RZ. The generic encoder requires aligned
    // register groups and does not model the special vector-zero operand.
    c.store(Instruction {
        lo: 0x000000ff02007386,
        hi: 0x0010ed00,
    });
    c.finish(m)
}
#[allow(dead_code)] // Used by the standalone GDN predecessor benchmark.
pub(super) fn qgate() -> Image {
    let mut m = manifest("qwen_q_gate", vec![P::ptr("x"), P::ptr("gate")]);
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12]);
    index(&mut c);
    address(&mut c, 10, 0, 4);
    // [head][q256, gate256]. The output and gate come from distinct buffers.
    c.op(shf_r_u32_hi_imm(3, RZ, 8, 0));
    c.op(mov32i(2, 256));
    c.op(imad(0, 3, 2, 0));
    c.op(iadd_imm(0, 0, 256));
    address(&mut c, 12, 0, 4);
    load(&mut c, 4, 10, 0);
    load(&mut c, 5, 12, 0);
    c.op(mov(6, 5));
    sigmoid(&mut c, 6);
    c.op(fmul(4, 4, 6));
    store(&mut c, 10, 4, 0);
    c.finish(m)
}
pub(super) fn conv() -> Image {
    let mut m = manifest(
        "gdn_conv4_l2_gates",
        [
            "qkv", "weight", "history", "alpha", "beta", "a", "dt", "gates",
        ]
        .map(P::ptr)
        .into(),
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 22, 24]);
    m.static_shared_bytes = 16;
    m.named_barriers = 1;
    index(&mut c);
    address(&mut c, 10, 0, 4);
    address(&mut c, 12, 0, 16);
    address(&mut c, 14, 0, 4);
    // Each channel owns four contiguous weights and three strided history words.
    // Wait for all old history values before shifting the window in place.
    for (sb, op) in [
        ldg(28, 12, Width::B128, Scope::Sys),
        ldg(32, 14, Width::B32, Scope::Sys),
        ldg_off(33, 14, Width::B32, Scope::Sys, 40960),
        ldg_off(34, 14, Width::B32, Scope::Sys, 81920),
        ldg(35, 10, Width::B32, Scope::Sys),
    ]
    .into_iter()
    .enumerate()
    {
        c.0.push(op.with_write_sb(sb as u8).with_stall(1));
    }
    c.0.push(mov(4, RZ).with_stall(6));
    for j in 0..4 {
        let wait = (1 << (j + 1)) | u8::from(j == 0);
        c.0.push(ffma(4, 32 + j, 28 + j, 4).with_wait(wait).with_stall(4));
    }
    for j in 0..3 {
        store(&mut c, 14, 33 + j, i32::from(j) * 40960);
    }
    c.op(mov(5, 4));
    sigmoid(&mut c, 5);
    c.op(fmul(4, 4, 5));
    // CTAs 0..32 hold Q/K. V CTAs store SiLU and one lane prepares
    // their head's two recurrence gates for every row of that head.
    c.op(mov32i(8, 32));
    c.op(isetp_u32(0, Compare::Lt, 1, 8));
    c.store(stg(10, 4, Width::B32, Scope::Sys).pred(0, true));
    c.result(s2r(0, Special::TidX));
    c.op(isetp_u32(1, Compare::Gt, 0, RZ));
    c.op(isetp_u32(2, Compare::Ge, 1, 8));
    // Branch on a CTA-uniform predicate, so the norm barrier is convergent.
    let branch = c.0.len();
    c.op(bra(0).pred(2, false));
    c.op(fmul(7, 4, 4));
    block_inv_rms(&mut c, 128., 1e-6 / 128.);
    c.op(fmul(4, 4, 7));
    c.op(mov32i(8, (1. / 128f32.sqrt()).to_bits()));
    c.op(fmul(4, 4, 8));
    store(&mut c, 10, 4, 0);
    c.op(exit());
    let skip = ((c.0.len() - branch - 1) * 16) as i64;
    c.0[branch] = bra(skip).pred(2, false).with_stall(15);
    c.op(exit().pred(1, false));
    c.op(iadd_imm(3, 1, -32));
    address(&mut c, 24, 3, 8);
    for p in [16, 18, 20, 22] {
        address(&mut c, p, 3, 4);
    }
    load(&mut c, 4, 16, 0);
    load(&mut c, 5, 22, 0);
    c.op(fadd(4, 4, 5));
    // softplus(x) = max(x,0) + log1p(exp(-abs(x))).
    c.op(mov32i(5, 0x7fffffff));
    c.op(lop3(5, 4, 5, RZ, 0xc0));
    c.op(mov32i(6, (-std::f32::consts::LOG2_E).to_bits()));
    c.op(fmul(5, 5, 6));
    c.result(mufu(5, 5, Mufu::Ex2));
    c.op(mov32i(6, 1f32.to_bits()));
    c.op(fadd(5, 5, 6));
    c.result(mufu(5, 5, Mufu::Lg2));
    c.op(mov32i(6, std::f32::consts::LN_2.to_bits()));
    c.op(fmnmx(4, 4, RZ, true));
    c.op(ffma(4, 5, 6, 4));
    load(&mut c, 5, 20, 0);
    c.op(fmul(4, 4, 5));
    c.op(mov32i(6, std::f32::consts::LOG2_E.to_bits()));
    c.op(fmul(4, 4, 6));
    c.result(mufu(4, 4, Mufu::Ex2));
    load(&mut c, 5, 18, 0);
    sigmoid(&mut c, 5);
    c.store(stg(24, 4, Width::B64, Scope::Sys));
    c.finish(m)
}
// Reduce lane-local sums of squares in R7 across a 128-thread CTA.
fn block_inv_rms(c: &mut Code, width: f32, eps: f32) {
    warp_sum_r7(c);
    c.result(s2r(3, Special::TidX));
    c.op(shf_r_u32_hi_imm(3, RZ, 5, 3));
    c.op(mov32i(2, 4));
    c.op(imad(3, 3, 2, RZ));
    c.result(s2r(8, Special::LaneId));
    c.op(isetp_u32(3, Compare::Eq, 8, RZ));
    c.store(sts(3, 7, Width::B32, 0).pred(3, false));
    c.op(bar_sync());
    // Four warp leaders wrote adjacent floats at the shared-memory base.
    c.result(lds_u(28, RZ, Width::B128, 0));
    c.0.push(fadd(7, 28, 29).with_stall(1));
    c.0.push(fadd(8, 30, 31).with_stall(4));
    c.0.push(fadd(7, 7, 8).with_stall(1));
    c.0.push(mov32i(8, (1f32 / width).to_bits()).with_stall(1));
    // The immediate MOV feeds the FFMA addend across execution pipelines.
    c.0.push(mov32i(9, eps.to_bits()).with_stall(6));
    c.0.push(ffma(7, 7, 8, 9).with_stall(6));
    c.result(mufu(7, 7, Mufu::Rsq));
}

pub(super) fn gated_rmsnorm() -> Image {
    let mut m = manifest(
        "gdn_gated_rmsnorm",
        ["x", "weight", "gate"].map(P::ptr).into(),
    );
    m.max_threads_per_block = 128;
    m.static_shared_bytes = 16;
    m.named_barriers = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14]);
    c.result(s2r(3, Special::TidX));
    address(&mut c, 12, 3, 4);
    index(&mut c);
    address(&mut c, 10, 0, 4);
    address(&mut c, 14, 0, 4);
    load(&mut c, 4, 10, 0);
    c.op(fmul(7, 4, 4));
    block_inv_rms(&mut c, 128., 1e-6);
    c.0.push(
        ldg(6, 12, Width::B32, Scope::Sys)
            .with_write_sb(0)
            .with_stall(1),
    );
    c.0.push(
        ldg(5, 14, Width::B32, Scope::Sys)
            .with_write_sb(1)
            .with_stall(1),
    );
    c.0.push(fmul(4, 4, 7).with_stall(4));
    c.0.push(fmul(4, 4, 6).with_wait(1).with_stall(1));
    c.0.push(mov(6, 5).with_wait(2).with_stall(4));
    sigmoid(&mut c, 6);
    c.op(fmul(6, 5, 6));
    c.op(fmul(4, 4, 6));
    store(&mut c, 10, 4, 0);
    c.finish(m)
}

fn warp_sum_r7(c: &mut Code) {
    for delta in [16, 8, 4, 2, 1] {
        c.0.push(
            butterfly(37, 7, delta)
                .with_read_sb(7)
                .with_write_sb(0)
                .with_stall(1),
        );
        c.0.push(fadd(7, 7, 37).with_wait(1).with_stall(6));
    }
}

pub(super) fn recurrent() -> Image {
    recurrent_with_state_io(
        ldg(24, 20, Width::B128, Scope::Sys),
        stg(20, 24, Width::B128, Scope::Sys),
    )
}

pub(super) fn recurrent_with_state_io(state_load: Instruction, state_store: Instruction) -> Image {
    let mut m = manifest(
        "gdn_state_recurrence",
        ["qkv", "gates", "state", "out"].map(P::ptr).into(),
    );
    m.max_threads_per_block = 256;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 20, 22]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(shf_r_u32_hi_imm(3, RZ, 5, 0));
    c.op(mov32i(2, 8));
    c.op(imad(1, 1, 2, 3)); // eight independent V rows per CTA
    c.result(s2r(0, Special::LaneId));
    c.op(shf_r_u32_hi_imm(3, RZ, 7, 1));
    address(&mut c, 12, 3, 8);
    c.0.push(
        ldg(4, 12, Width::B64, Scope::Sys)
            .with_write_sb(2)
            .with_stall(1),
    );
    address(&mut c, 22, 1, 4);
    c.op(imad_wide(16, 1, 2, 10)); // R2 = sizeof(float)
    c.0.push(
        ldg_off(6, 16, Width::B32, Scope::Sys, 4096 * 4)
            .with_write_sb(3)
            .with_stall(1),
    );
    c.op(mov32i(2, 15));
    c.op(lop3(3, 3, 2, RZ, 0xc0));
    c.op(mov32i(2, 32));
    c.op(imad(3, 3, 2, 0));
    address(&mut c, 10, 3, 16);
    c.op(mov32i(2, 32));
    c.op(imad(3, 1, 2, 0));
    address(&mut c, 20, 3, 16);
    // Distinct scoreboards overlap the state, K, Q, V and gate reads.
    c.0.push(state_load.with_write_sb(0).with_stall(1));
    c.0.push(
        ldg_off(28, 10, Width::B128, Scope::Sys, 8192)
            .with_write_sb(1)
            .with_stall(1),
    );
    c.0.push(
        ldg(32, 10, Width::B128, Scope::Sys)
            .with_write_sb(4)
            .with_stall(1),
    );
    c.0.push(mov(7, RZ).with_stall(2));
    // Four independent state components cover MUL latency before the ordered dot.
    for j in 0..4 {
        let wait = if j == 0 { 0b00101 } else { 0 };
        c.0.push(fmul(24 + j, 24 + j, 4).with_wait(wait).with_stall(1));
    }
    for j in 0..4 {
        let wait = if j == 0 { 1 << 1 } else { 0 };
        let stall = if j == 3 { 6 } else { 4 };
        c.0.push(ffma(7, 24 + j, 28 + j, 7).with_wait(wait).with_stall(stall));
    }
    warp_sum_r7(&mut c);
    c.0.push(fsub(6, 6, 7).with_wait(1 << 3).with_stall(4));
    c.0.push(fmul(6, 6, 5).with_stall(1));
    c.0.push(mov(7, RZ).with_stall(3));
    for j in 0..4 {
        c.0.push(ffma(24 + j, 28 + j, 6, 24 + j).with_stall(1));
    }
    for j in 0..4 {
        let wait = if j == 0 { 1 << 4 } else { 0 };
        c.0.push(ffma(7, 32 + j, 24 + j, 7).with_wait(wait).with_stall(4));
    }
    c.store(state_store);
    warp_sum_r7(&mut c);
    c.op(isetp_u32(0, Compare::Gt, 0, RZ));
    c.op(exit().pred(0, false));
    c.op(mov32i(8, (1. / 128f32.sqrt()).to_bits()));
    c.op(fmul(7, 7, 8));
    store(&mut c, 22, 7, 0);
    c.finish(m)
}

/// Copy an aligned embedding row and publish this step's position and live KV length on the stream.
pub(super) fn embedding_pos() -> Image {
    let mut m = manifest(
        "hybrid_embedding_pos",
        vec![P::ptr("src"), P::ptr("x"), P::ptr("dev_pos"), P::u32("pos")],
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16]);
    index(&mut c);
    address(&mut c, 10, 0, 16);
    address(&mut c, 12, 0, 16);
    c.0.push(
        ldg(24, 10, Width::B128, Scope::Sys)
            .with_write_sb(0)
            .with_stall(1),
    );
    c.op(isetp_u32(0, Compare::Eq, 0, RZ));
    c.0.push(iadd_imm(17, 16, 1).with_stall(4));
    c.0.push(
        stg(12, 24, Width::B128, Scope::Sys)
            .with_wait(1)
            .with_stall(1),
    );
    c.store(stg(14, 16, Width::B64, Scope::Sys).pred(0, false));
    c.finish(m)
}

/// CTAs 0..24 normalize Q heads and CTAs 24..28 append KV heads.
/// Warp zero in each CTA writes the 32 split-half RoPE pairs.
/// KV destinations are [head, capacity, 256].
pub(super) fn fused_attention_prep(capacity: u32) -> Image {
    let mut m = manifest(
        "qwen_qkv_norm_rope_append",
        [
            "src", "qnorm", "q", "cos", "sin", "dev_pos", "k_src", "knorm", "kcache", "vcache",
        ]
        .map(P::ptr)
        .into(),
    );
    m.max_threads_per_block = 128;
    m.static_shared_bytes = 16;
    m.named_barriers = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 26, 32, 34, 22]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(mov32i(2, 24));
    c.op(isetp_u32(0, Compare::Ge, 1, 2));
    let branch = c.0.len();
    c.op(nop());
    prep_head(&mut c, false, capacity);
    c.op(exit());
    let offset = ((c.0.len() - branch - 1) * 16) as i64;
    c.0[branch] = bra(offset).pred(0, false).with_stall(15);
    c.op(iadd_imm(1, 1, -24));
    for (dst, src) in [(10, 26), (12, 32), (14, 34)] {
        c.op(mov(dst, src));
        c.op(mov(dst + 1, src + 1));
    }
    prep_head(&mut c, true, capacity);
    c.finish(m)
}

fn prep_head(c: &mut Code, kv: bool, capacity: u32) {
    load(c, 3, 20, 0);
    c.op(mov32i(2, 32));
    c.op(imad(4, 3, 2, 0));
    for p in [16, 18] {
        address(c, p, 4, 4);
    }
    address(c, 12, 0, 4);
    c.op(mov32i(2, if kv { 256 } else { 512 }));
    c.op(imad(4, 1, 2, 0));
    address(c, 10, 4, 4);
    if kv {
        c.op(mov32i(2, capacity));
        c.op(imad(1, 1, 2, 3));
    }
    c.op(mov32i(2, 256));
    c.op(imad(4, 1, 2, 0));
    address(c, 14, 4, 4);
    if kv {
        address(c, 22, 4, 4);
    }
    c.0.push(
        ldg(24, 10, Width::B32, Scope::Sys)
            .with_write_sb(0)
            .with_stall(1),
    );
    c.0.push(
        ldg_off(25, 10, Width::B32, Scope::Sys, 512)
            .with_write_sb(1)
            .with_stall(1),
    );
    c.0.push(fmul(7, 24, 24).with_wait(1).with_stall(4));
    c.0.push(ffma(7, 25, 25, 7).with_wait(2).with_stall(6));
    block_inv_rms(c, 256., 1e-6);
    load(c, 5, 12, 0);
    load(c, 6, 12, 512);
    c.op(fmul(24, 24, 7));
    c.op(fmul(24, 24, 5));
    c.op(fmul(25, 25, 7));
    c.op(fmul(25, 25, 6));
    store(c, 14, 25, 512);
    c.op(mov32i(2, 64));
    c.op(isetp_u32(0, Compare::Ge, 0, 2));
    c.store(stg(14, 24, Width::B32, Scope::Sys).pred(0, false));
    if kv {
        for off in [0, 512] {
            load(c, 6, 10, 4096 + off);
            store(c, 22, 6, off);
        }
    }
    c.op(mov32i(2, 32));
    c.op(isetp_u32(0, Compare::Ge, 0, 2));
    c.op(exit().pred(0, false));
    load(c, 25, 10, 128);
    load(c, 5, 12, 128);
    c.op(fmul(25, 25, 7));
    c.op(fmul(25, 25, 5));
    load(c, 5, 16, 0);
    load(c, 6, 18, 0);
    c.op(fmul(7, 25, 6));
    c.op(mov32i(8, (-1f32).to_bits()));
    c.op(fmul(7, 7, 8));
    c.op(fmul(6, 24, 6));
    c.op(ffma(24, 24, 5, 7));
    c.op(ffma(25, 25, 5, 6));
    store(c, 14, 24, 0);
    store(c, 14, 25, 128);
}
