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

/// Fused M-step GDN depthwise conv4 + SiLU + Q/K L2 norm + V gate computation.
/// Reads raw `[m, 16480]` from `qkv` (`s.input`), writes filtered `[m, 10240]`
/// to `qkv_out`, `[m, 96]` to `gates_out`, post-token-0 3-tap conv history to
/// `before_conv`, raw tokens `1..m-1` to `raw_out` (for partial-accept history
/// settle), and updates `history` to post-token-`(m-1)` in one launch.
pub(super) fn conv_sequence(m_steps: usize) -> Image {
    assert!((2..=8).contains(&m_steps));
    let name = format!("gdn_conv4_seq_{m_steps}");
    let mut m = manifest(
        &name,
        [
            "qkv",
            "weight",
            "history",
            "a",
            "dt",
            "gates_out",
            "qkv_out",
            "before_conv",
            "raw_out",
        ]
        .map(P::ptr)
        .into(),
    );
    m.reg_count = 48;
    m.max_threads_per_block = 128;
    m.static_shared_bytes = 16;
    m.named_barriers = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16, 18, 20, 22, 24, 26]);
    index(&mut c);
    // Preserve raw base pointer for V-head alpha/beta loads before advancing R10:11.
    c.op(mov(38, 10));
    c.op(mov(39, 11));
    address(&mut c, 10, 0, 4);
    address(&mut c, 12, 0, 16);
    address(&mut c, 14, 0, 4);
    address(&mut c, 22, 0, 4);
    address(&mut c, 24, 0, 4);
    address(&mut c, 26, 0, 4);
    // Load 4 conv weights into R40..R43 (preserved across block_inv_rms) and
    // 3 initial history taps into R32..R34.
    c.result(ldg(40, 12, Width::B128, Scope::Sys));
    load(&mut c, 32, 14, 0);
    load(&mut c, 33, 14, 40960);
    load(&mut c, 34, 14, 81920);
    // Uniform branch: CTAs 0..32 are Q/K (SiLU + L2 norm), CTAs 32..80 are V + gates.
    c.op(mov32i(8, 32));
    c.op(isetp_u32(2, Compare::Ge, 1, 8));
    let branch_to_v = c.0.len();
    c.op(bra(0).pred(2, false));

    // --- Branch A: Q/K heads (CtaidX < 32) ---
    for j in 0..m_steps {
        load(&mut c, 35, 10, (j * 16480 * 4) as i32);
        if j >= 1 && j + 1 < m_steps {
            store(&mut c, 26, 35, ((j - 1) * 10240 * 4) as i32);
        }
        c.op(mov(4, RZ));
        for tap in 0..4u8 {
            c.op(ffma(4, 32 + tap, 40 + tap, 4));
        }
        if j == 0 {
            for tap in 0..3u8 {
                store(&mut c, 24, 33 + tap, i32::from(tap) * 40960);
            }
        }
        c.op(mov(5, 4));
        sigmoid(&mut c, 5);
        c.op(fmul(4, 4, 5));
        c.op(fmul(7, 4, 4));
        block_inv_rms(&mut c, 128., 1e-6 / 128.);
        c.op(fmul(4, 4, 7));
        c.op(mov32i(8, (1. / 128f32.sqrt()).to_bits()));
        c.op(fmul(4, 4, 8));
        store(&mut c, 22, 4, (j * 10240 * 4) as i32);
        if j + 1 < m_steps {
            c.op(mov(32, 33));
            c.op(mov(33, 34));
            c.op(mov(34, 35));
            c.op(bar_sync());
        }
    }
    for tap in 0..3u8 {
        store(&mut c, 14, 33 + tap, i32::from(tap) * 40960);
    }
    c.op(exit());

    // --- Branch B: V heads + gates (CtaidX >= 32) ---
    let skip_a = ((c.0.len() - branch_to_v - 1) * 16) as i64;
    c.0[branch_to_v] = bra(skip_a).pred(2, false).with_stall(15);
    for j in 0..m_steps {
        load(&mut c, 35, 10, (j * 16480 * 4) as i32);
        if j >= 1 && j + 1 < m_steps {
            store(&mut c, 26, 35, ((j - 1) * 10240 * 4) as i32);
        }
        c.op(mov(4, RZ));
        for tap in 0..4u8 {
            c.op(ffma(4, 32 + tap, 40 + tap, 4));
        }
        if j == 0 {
            for tap in 0..3u8 {
                store(&mut c, 24, 33 + tap, i32::from(tap) * 40960);
            }
        }
        c.op(mov(5, 4));
        sigmoid(&mut c, 5);
        c.op(fmul(4, 4, 5));
        store(&mut c, 22, 4, (j * 10240 * 4) as i32);
        if j + 1 < m_steps {
            c.op(mov(32, 33));
            c.op(mov(33, 34));
            c.op(mov(34, 35));
        }
    }
    for tap in 0..3u8 {
        store(&mut c, 14, 33 + tap, i32::from(tap) * 40960);
    }
    // Lane 0 of each V CTA computes the head's m_steps recurrence gates.
    c.result(s2r(0, Special::TidX));
    c.op(isetp_u32(1, Compare::Gt, 0, RZ));
    c.op(exit().pred(1, false));
    c.op(iadd_imm(3, 1, -32));
    address(&mut c, 38, 3, 4);
    address(&mut c, 16, 3, 4);
    address(&mut c, 18, 3, 4);
    address(&mut c, 20, 3, 8);
    load(&mut c, 44, 16, 0); // a[h]
    load(&mut c, 45, 18, 0); // dt[h]
    for j in 0..m_steps {
        let base_off = (j * 16480 * 4) as i32;
        load(&mut c, 4, 38, base_off + 16384 * 4);
        c.op(fadd(4, 4, 45));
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
        c.op(fmul(4, 4, 44));
        c.op(mov32i(6, std::f32::consts::LOG2_E.to_bits()));
        c.op(fmul(4, 4, 6));
        c.result(mufu(4, 4, Mufu::Ex2));
        load(&mut c, 5, 38, base_off + 16432 * 4);
        sigmoid(&mut c, 5);
        c.store(stg_off(20, 4, Width::B64, Scope::Sys, (j * 96 * 4) as i32));
    }
    c.finish(m)
}

/// Restore 3-tap conv1d history (`3 * 10240` floats) from three 10240-float sources.
/// Launch with grid = 20, block = 128 (`20 * 128 * 4 = 10240` floats).
pub(super) fn conv_history_settle() -> Image {
    let mut m = manifest(
        "gdn_conv_history_settle",
        ["src0", "src1", "src2", "dst"].map(P::ptr).into(),
    );
    m.max_threads_per_block = 128;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 16]);
    index(&mut c);
    for p in [10, 12, 14, 16] {
        address(&mut c, p, 0, 16);
    }
    c.0.push(ldg(20, 10, Width::B128, Scope::Sys).with_write_sb(0).with_stall(1));
    c.0.push(ldg(24, 12, Width::B128, Scope::Sys).with_write_sb(1).with_stall(1));
    c.0.push(ldg(28, 14, Width::B128, Scope::Sys).with_write_sb(2).with_stall(1));
    c.0.push(
        stg_off(16, 20, Width::B128, Scope::Sys, 0)
            .with_wait(1)
            .with_stall(1),
    );
    c.0.push(
        stg_off(16, 24, Width::B128, Scope::Sys, 40960)
            .with_wait(2)
            .with_stall(1),
    );
    c.0.push(
        stg_off(16, 28, Width::B128, Scope::Sys, 81920)
            .with_wait(4)
            .with_stall(1),
    );
    c.finish(m)
}

/// Fused M-step GDN state recurrence keeping `S[v, 0..128]` in registers `R24..R27`.
/// Reads packed filtered `qkv` (stride `10240 * 4`), `gates` (stride `96 * 4`),
/// writes `out` (stride `6144 * 4`). When `commit1 == true`, commits `S_1` to global
/// `state` immediately after step `j = 0` and evaluates steps `1..m` purely in registers.
pub(super) fn recurrent_steps(m_steps: usize, commit1: bool) -> Image {
    assert!((1..=8).contains(&m_steps));
    assert!(!commit1 || m_steps >= 2);
    let name = if commit1 {
        format!("gdn_state_recurrence_{m_steps}_commit1")
    } else if m_steps == 1 {
        "gdn_state_recurrence_1".to_owned()
    } else {
        format!("gdn_state_recurrence_{m_steps}")
    };
    let mut m = manifest(&name, ["qkv", "gates", "state", "out"].map(P::ptr).into());
    m.max_threads_per_block = 256;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 20, 22]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(shf_r_u32_hi_imm(3, RZ, 5, 0));
    c.op(mov32i(2, 8));
    c.op(imad(1, 1, 2, 3)); // v_row in 0..6144
    c.result(s2r(0, Special::LaneId));
    c.op(shf_r_u32_hi_imm(3, RZ, 7, 1)); // head h in 0..48
    address(&mut c, 12, 3, 8);
    address(&mut c, 22, 1, 4);
    c.op(mov32i(2, 4));
    c.op(imad_wide(16, 1, 2, 10)); // qkv + v_row * 4 (V at +16384)
    c.op(mov32i(2, 15));
    c.op(lop3(3, 3, 2, RZ, 0xc0)); // kh = h & 15
    c.op(mov32i(2, 32));
    c.op(imad(3, 3, 2, 0));
    address(&mut c, 10, 3, 16); // qkv + (kh * 32 + lane) * 16
    c.op(mov32i(2, 32));
    c.op(imad(3, 1, 2, 0));
    address(&mut c, 20, 3, 16); // state + (v_row * 32 + lane) * 16
    // Load initial state S_0 ONCE into R24..R27.
    c.0.push(
        ldg(24, 20, Width::B128, Scope::Sys)
            .with_write_sb(0)
            .with_stall(1),
    );
    c.op(isetp_u32(0, Compare::Eq, 0, RZ));

    for j in 0..m_steps {
        let qkv_off = (j * 10240 * 4) as i32;
        let gate_off = (j * 96 * 4) as i32;
        let out_off = (j * 6144 * 4) as i32;
        c.0.push(
            ldg_off(4, 12, Width::B64, Scope::Sys, gate_off)
                .with_write_sb(2)
                .with_stall(1),
        );
        c.0.push(
            ldg_off(6, 16, Width::B32, Scope::Sys, qkv_off + 4096 * 4)
                .with_write_sb(3)
                .with_stall(1),
        );
        c.0.push(
            ldg_off(28, 10, Width::B128, Scope::Sys, qkv_off + 8192)
                .with_write_sb(1)
                .with_stall(1),
        );
        c.0.push(
            ldg_off(32, 10, Width::B128, Scope::Sys, qkv_off)
                .with_write_sb(4)
                .with_stall(1),
        );
        c.0.push(mov(7, RZ).with_stall(2));
        let state_wait = if j == 0 { 1 << 0 } else { 0 };
        for i in 0..4u8 {
            let wait = if i == 0 { state_wait | (1 << 2) } else { 0 };
            c.0.push(fmul(24 + i, 24 + i, 4).with_wait(wait).with_stall(1));
        }
        for i in 0..4u8 {
            let wait = if i == 0 { 1 << 1 } else { 0 };
            let stall = if i == 3 { 6 } else { 4 };
            c.0.push(ffma(7, 24 + i, 28 + i, 7).with_wait(wait).with_stall(stall));
        }
        warp_sum_r7(&mut c);
        c.0.push(fsub(6, 6, 7).with_wait(1 << 3).with_stall(4));
        c.0.push(fmul(6, 6, 5).with_stall(1));
        c.0.push(mov(7, RZ).with_stall(3));
        for i in 0..4u8 {
            c.0.push(ffma(24 + i, 28 + i, 6, 24 + i).with_stall(1));
        }
        for i in 0..4u8 {
            let wait = if i == 0 { 1 << 4 } else { 0 };
            let stall = if i == 3 { 6 } else { 4 };
            c.0.push(ffma(7, 32 + i, 24 + i, 7).with_wait(wait).with_stall(stall));
        }
        if commit1 && j == 0 {
            c.store(stg(20, 24, Width::B128, Scope::Sys));
        }
        warp_sum_r7(&mut c);
        c.op(mov32i(8, (1. / 128f32.sqrt()).to_bits()));
        c.op(fmul(7, 7, 8));
        c.store(stg_off(22, 7, Width::B32, Scope::Sys, out_off).pred(0, false));
    }
    if !commit1 {
        c.store(stg(20, 24, Width::B128, Scope::Sys));
    }
    c.finish(m)
}

/// Batched GDN gated RMSNorm: grid = `[48, m, 1]`, block = `128`.
/// `x` row stride = `6144` floats, `gate` row stride = `16480` floats.
pub(super) fn gated_rmsnorm_batch() -> Image {
    let mut m = manifest(
        "gdn_gated_rmsnorm_batch",
        ["x", "weight", "gate"].map(P::ptr).into(),
    );
    m.max_threads_per_block = 128;
    m.static_shared_bytes = 16;
    m.named_barriers = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14]);
    c.result(s2r(3, Special::CtaidY));
    address(&mut c, 10, 3, 6144 * 4);
    address(&mut c, 14, 3, 16480 * 4);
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

// FSETP.{LT,GT,EQ}.AND Pd,PT,Ra,Rb,Pc (matches argmax.rs)
fn fsetp_and(p: u8, cmp: Compare, a: u8, b: u8, pc: u8) -> Instruction {
    Instruction {
        lo: 0x720b | (a as u64) << 24 | (b as u64) << 32,
        hi: 0x00700000 | (pc as u64) << 23 | (p as u64) << 17 | (cmp as u64) << 12,
    }
}

// R6:7 best (val, id), R8:9 challenger (val, id). Higher val wins; smaller id breaks ties.
fn topk_choose(c: &mut Code) {
    c.op(isetp_u32(1, Compare::Lt, 9, 7));
    c.op(fsetp_and(0, Compare::Gt, 8, 6, 7));
    c.op(fsetp_and(2, Compare::Eq, 8, 6, 1));
    for p in [0, 2] {
        c.op(mov(6, 8).pred(p, false));
        c.op(mov(7, 9).pred(p, false));
    }
}

pub(super) const TOPK_TILES: u32 = 64;

/// Exact GPU Top-K tile reducer for DFlash 2 Candidate Selector.
/// Grid = `[TOPK_TILES, steps, 1]`, Block = `[32, 1, 1]`.
/// Each CTA produces its exact top-`k` `(id: u32, val_bits: u32)` pairs for its
/// strided slice of row `CtaidY`, using strict total order `(val, -id)` with
/// `(prev_val, prev_id)` tracking so zero top-K elements can ever be missed.
pub(super) fn topk_tiles() -> Image {
    let mut m = manifest(
        "dflash2_topk_tiles",
        vec![P::ptr("logits"), P::ptr("out"), P::u32("vocab"), P::u32("k")],
    );
    m.max_threads_per_block = 32;
    let mut c = Code(vec![]);
    c.params(&m, &[10, 12, 14, 15]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(3, Special::CtaidY));
    // row_base = logits + CtaidY * vocab * 4
    c.op(imad(4, 3, 14, RZ));
    address(&mut c, 10, 4, 4);
    // out_base = out + ((CtaidY * TOPK_TILES + CtaidX) * k) * 8
    c.op(mov32i(4, TOPK_TILES));
    c.op(imad(4, 3, 4, 1));
    c.op(imad(4, 4, 15, RZ));
    address(&mut c, 12, 4, 8);
    // start_idx = CtaidX * 32 + LaneId
    c.op(mov32i(2, 32));
    c.op(imad(5, 1, 2, 0));
    c.op(mov32i(21, f32::NAN.to_bits()));
    c.op(mov32i(26, 4));
    c.op(mov32i(27, 8));
    c.op(mov(16, RZ)); // iter = 0
    c.op(mov32i(18, f32::INFINITY.to_bits()));
    c.op(mov(19, RZ));

    let outer_top = c.0.len();
    c.op(isetp_u32(3, Compare::Lt, 16, 15));
    let outer_exit = c.0.len();
    c.op(bra(0).pred(3, true));

    // p4 = (iter == 0)
    c.op(isetp_u32(4, Compare::Eq, 16, RZ));
    c.op(mov32i(6, f32::NEG_INFINITY.to_bits()));
    c.op(mov32i(7, u32::MAX));
    c.op(mov(20, 5)); // idx = start_idx

    let inner_top = c.0.len();
    c.op(isetp_u32(3, Compare::Lt, 20, 14));
    let inner_exit = c.0.len();
    c.op(bra(0).pred(3, true));

    c.op(imad_wide(24, 20, 26, 10));
    c.result(ldg(8, 24, Width::B32, Scope::Gpu));
    // If iter > 0 (!p4), mask out values >= (prev_val, prev_id) by setting R8 = NaN.
    c.op(isetp_u32(1, Compare::Gt, 20, 19));
    c.op(fsetp_and(0, Compare::Lt, 8, 18, 7));
    c.op(fsetp_and(2, Compare::Eq, 8, 18, 1));
    c.op(mov(22, 21));
    c.op(mov(22, 8).pred(0, false));
    c.op(mov(22, 8).pred(2, false));
    c.op(mov(8, 22).pred(4, true));
    c.op(mov(9, 20));
    topk_choose(&mut c);

    c.op(iadd_imm(20, 20, (TOPK_TILES * 32) as i32));
    let back_inner = ((inner_top as i64) - (c.0.len() as i64) - 1) * 16;
    c.op(bra(back_inner));
    let inner_skip = ((c.0.len() - inner_exit - 1) * 16) as i64;
    c.0[inner_exit] = bra(inner_skip).pred(3, true).with_stall(15);

    // Warp reduction of (R6=val, R7=id).
    for delta in [16u8, 8, 4, 2, 1] {
        c.result(butterfly(8, 6, delta));
        c.result(butterfly(9, 7, delta));
        topk_choose(&mut c);
    }
    // Broadcast winner becomes (prev_val, prev_id) for the next top-K iteration.
    c.op(mov(18, 6));
    c.op(mov(19, 7));
    c.op(isetp_u32(0, Compare::Eq, 0, RZ));
    c.op(imad_wide(28, 16, 27, 12));
    c.op(mov(24, 7));
    c.op(mov(25, 6));
    c.store(stg(28, 24, Width::B64, Scope::Sys).pred(0, false));

    c.op(iadd_imm(16, 16, 1));
    let back_outer = ((outer_top as i64) - (c.0.len() as i64) - 1) * 16;
    c.op(bra(back_outer));
    let outer_skip = ((c.0.len() - outer_exit - 1) * 16) as i64;
    c.0[outer_exit] = bra(outer_skip).pred(3, true).with_stall(15);

    c.finish(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer::upload;
    use voltasass_runtime::CudaDriver;

    #[test]
    fn hybrid_verify_kernels_match_scalar() {
        let driver = CudaDriver::load().unwrap();
        let ctx = driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let mut modules = Vec::new();
        let mut load = |(m, b): Image| {
            let module = ctx.load_cubin(&b).unwrap();
            let func = module.get_function(&m.name).unwrap();
            modules.push(module);
            func
        };

        let f_conv = load(conv());
        let f_rec = load(recurrent());
        let f_gn = load(gated_rmsnorm());
        let f_gn_batch = load(gated_rmsnorm_batch());
        let f_hist_settle = load(conv_history_settle());

        let m = 8usize;
        let state_elems = 48 * 128 * 128;
        let hist_elems = 3 * 10240;
        let raw_in: Vec<f32> = (0..m * 16480)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let conv_w: Vec<f32> = (0..10240 * 4)
            .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let a_w: Vec<f32> = (0..48).map(|i| -0.1 - (i as f32) * 0.01).collect();
        let dt_w: Vec<f32> = (0..48).map(|i| -1.0 + (i as f32) * 0.03).collect();
        let gn_w: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let init_state: Vec<f32> = (0..state_elems + hist_elems)
            .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.005)
            .collect();

        let d_conv_w = upload(&ctx, &conv_w).unwrap();
        let d_a = upload(&ctx, &a_w).unwrap();
        let d_dt = upload(&ctx, &dt_w).unwrap();
        let d_gn_w = upload(&ctx, &gn_w).unwrap();

        // Scalar reference run for all m=8 steps, saving state after every prefix c=1..=m.
        let d_in_ref = upload(&ctx, &raw_in).unwrap();
        let d_state_ref = upload(&ctx, &init_state).unwrap();
        ctx.synchronize().unwrap();
        let d_gates_ref = ctx.alloc(96 * 4).unwrap();
        let d_mix_ref = ctx.alloc(m * 6144 * 4).unwrap();
        let mut ref_states = Vec::new();
        for j in 0..m {
            let inp = d_in_ref.device_ptr() + (j * 16480 * 4) as u64;
            let alpha = inp + 16384 * 4;
            let beta = alpha + 48 * 4;
            let hist = d_state_ref.device_ptr() + (state_elems * 4) as u64;
            let mix = d_mix_ref.device_ptr() + (j * 6144 * 4) as u64;
            let cw = d_conv_w.device_ptr();
            let ap = d_a.device_ptr();
            let dtp = d_dt.device_ptr();
            let gp = d_gates_ref.device_ptr();
            let sp = d_state_ref.device_ptr();
            let gnw = d_gn_w.device_ptr();
            let z = inp + 10240 * 4;
            unsafe {
                f_conv
                    .launch(
                        [80, 1, 1],
                        [128, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            std::ptr::from_ref(&inp).cast_mut().cast(),
                            std::ptr::from_ref(&cw).cast_mut().cast(),
                            std::ptr::from_ref(&hist).cast_mut().cast(),
                            std::ptr::from_ref(&alpha).cast_mut().cast(),
                            std::ptr::from_ref(&beta).cast_mut().cast(),
                            std::ptr::from_ref(&ap).cast_mut().cast(),
                            std::ptr::from_ref(&dtp).cast_mut().cast(),
                            std::ptr::from_ref(&gp).cast_mut().cast(),
                        ],
                    )
                    .unwrap();
                f_rec
                    .launch(
                        [768, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            std::ptr::from_ref(&inp).cast_mut().cast(),
                            std::ptr::from_ref(&gp).cast_mut().cast(),
                            std::ptr::from_ref(&sp).cast_mut().cast(),
                            std::ptr::from_ref(&mix).cast_mut().cast(),
                        ],
                    )
                    .unwrap();
                f_gn.launch(
                    [48, 1, 1],
                    [128, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [
                        std::ptr::from_ref(&mix).cast_mut().cast(),
                        std::ptr::from_ref(&gnw).cast_mut().cast(),
                        std::ptr::from_ref(&z).cast_mut().cast(),
                    ],
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut st = vec![0.0f32; state_elems + hist_elems];
            d_state_ref.copy_to(&mut st).unwrap();
            ref_states.push(st);
        }
        let mut mix_ref = vec![0.0f32; m * 6144];
        d_mix_ref.copy_to(&mut mix_ref).unwrap();

        // Fused conv_sequence(8) + recurrent_steps(8, true) + gated_rmsnorm_batch + settle for every c=1..=8.
        let f_conv_seq = load(conv_sequence(m));
        let f_rec_c1 = load(recurrent_steps(m, true));
        for committed in 1..=m {
            let d_in = upload(&ctx, &raw_in).unwrap();
            let d_state = upload(&ctx, &init_state).unwrap();
            ctx.synchronize().unwrap();
            let d_qkv = ctx.alloc(m * 10240 * 4).unwrap();
            let d_gates = ctx.alloc(m * 96 * 4).unwrap();
            let d_bc = ctx.alloc(hist_elems * 4).unwrap();
            let d_raw = ctx.alloc((m - 2) * 10240 * 4).unwrap();
            let d_mix = ctx.alloc(m * 6144 * 4).unwrap();

            let inp = d_in.device_ptr();
            let cw = d_conv_w.device_ptr();
            let hist = d_state.device_ptr() + (state_elems * 4) as u64;
            let ap = d_a.device_ptr();
            let dtp = d_dt.device_ptr();
            let gp = d_gates.device_ptr();
            let qp = d_qkv.device_ptr();
            let bc = d_bc.device_ptr();
            let rp = d_raw.device_ptr();
            let sp = d_state.device_ptr();
            let mp = d_mix.device_ptr();
            let gnw = d_gn_w.device_ptr();
            let z = inp + 10240 * 4;
            unsafe {
                f_conv_seq
                    .launch(
                        [80, 1, 1],
                        [128, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            std::ptr::from_ref(&inp).cast_mut().cast(),
                            std::ptr::from_ref(&cw).cast_mut().cast(),
                            std::ptr::from_ref(&hist).cast_mut().cast(),
                            std::ptr::from_ref(&ap).cast_mut().cast(),
                            std::ptr::from_ref(&dtp).cast_mut().cast(),
                            std::ptr::from_ref(&gp).cast_mut().cast(),
                            std::ptr::from_ref(&qp).cast_mut().cast(),
                            std::ptr::from_ref(&bc).cast_mut().cast(),
                            std::ptr::from_ref(&rp).cast_mut().cast(),
                        ],
                    )
                    .unwrap();
                f_rec_c1
                    .launch(
                        [768, 1, 1],
                        [256, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            std::ptr::from_ref(&qp).cast_mut().cast(),
                            std::ptr::from_ref(&gp).cast_mut().cast(),
                            std::ptr::from_ref(&sp).cast_mut().cast(),
                            std::ptr::from_ref(&mp).cast_mut().cast(),
                        ],
                    )
                    .unwrap();
                f_gn_batch
                    .launch(
                        [48, m as u32, 1],
                        [128, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [
                            std::ptr::from_ref(&mp).cast_mut().cast(),
                            std::ptr::from_ref(&gnw).cast_mut().cast(),
                            std::ptr::from_ref(&z).cast_mut().cast(),
                        ],
                    )
                    .unwrap();
            }
            if committed < m {
                let stride = (10240 * 4) as u64;
                let (s0, s1, s2) = match committed {
                    1 => (bc, bc + stride, bc + 2 * stride),
                    2 => (bc + stride, bc + 2 * stride, rp),
                    3 => (bc + 2 * stride, rp, rp + stride),
                    c => (
                        rp + (c - 4) as u64 * stride,
                        rp + (c - 3) as u64 * stride,
                        rp + (c - 2) as u64 * stride,
                    ),
                };
                unsafe {
                    f_hist_settle
                        .launch(
                            [20, 1, 1],
                            [128, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut [
                                std::ptr::from_ref(&s0).cast_mut().cast(),
                                std::ptr::from_ref(&s1).cast_mut().cast(),
                                std::ptr::from_ref(&s2).cast_mut().cast(),
                                std::ptr::from_ref(&hist).cast_mut().cast(),
                            ],
                        )
                        .unwrap();
                }
            }
            if committed > 1 {
                let f_tail = load(recurrent_steps(committed - 1, false));
                let q1 = qp + (10240 * 4) as u64;
                let g1 = gp + (96 * 4) as u64;
                unsafe {
                    f_tail
                        .launch(
                            [768, 1, 1],
                            [256, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut [
                                std::ptr::from_ref(&q1).cast_mut().cast(),
                                std::ptr::from_ref(&g1).cast_mut().cast(),
                                std::ptr::from_ref(&sp).cast_mut().cast(),
                                std::ptr::from_ref(&mp).cast_mut().cast(),
                            ],
                        )
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            if committed == 1 {
                let mut mix_got = vec![0.0f32; m * 6144];
                d_mix.copy_to(&mut mix_got).unwrap();
                if let Some(idx) = mix_got.iter().zip(&mix_ref).position(|(a, b)| a != b) {
                    panic!(
                        "mix mismatch at idx={idx} (row={}, ch={}): got={} ref={}",
                        idx / 6144,
                        idx % 6144,
                        mix_got[idx],
                        mix_ref[idx]
                    );
                }
            }
            let mut st_got = vec![0.0f32; state_elems + hist_elems];
            d_state.copy_to(&mut st_got).unwrap();
            if let Some(idx) = st_got
                .iter()
                .zip(&ref_states[committed - 1])
                .position(|(a, b)| a != b)
            {
                let region = if idx < state_elems { "state" } else { "hist" };
                panic!(
                    "{region} mismatch for committed={committed} at idx={idx} (rel={}): got={} ref={}",
                    if idx < state_elems { idx } else { idx - state_elems },
                    st_got[idx],
                    ref_states[committed - 1][idx]
                );
            }
        }
    }

    #[test]
    fn topk_tiles_matches_cpu() {
        let driver = CudaDriver::load().unwrap();
        let ctx = driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let (m, b) = topk_tiles();
        let module = ctx.load_cubin(&b).unwrap();
        let func = module.get_function(&m.name).unwrap();

        let vocab = 248_320usize;
        let steps = 7usize;
        let k = 16usize;
        let mut logits = vec![0.0f32; steps * vocab];
        for s in 0..steps {
            for v in 0..vocab {
                let h = ((v.wrapping_mul(2_654_435_761) ^ s.wrapping_mul(224_682_251)) % 10_000)
                    as f32;
                logits[s * vocab + v] = (h - 5_000.0) * 0.01;
            }
            // Inject tied peak values, negatives, and NaNs across tiles.
            logits[s * vocab + 7] = 99.5;
            logits[s * vocab + 2048 + 7] = 99.5;
            logits[s * vocab + 4096 + 7] = 99.5;
            logits[s * vocab + 123_456] = 100.0;
            logits[s * vocab + 200_000] = f32::NAN;
        }
        let d_logits = upload(&ctx, &logits).unwrap();
        ctx.synchronize().unwrap();
        let out_pairs = steps * (TOPK_TILES as usize) * k;
        let d_out = ctx.alloc(out_pairs * 8).unwrap();
        let lp = d_logits.device_ptr();
        let op = d_out.device_ptr();
        let vocab_u32 = vocab as u32;
        let k_u32 = k as u32;
        unsafe {
            func.launch(
                [TOPK_TILES, steps as u32, 1],
                [32, 1, 1],
                0,
                stream.as_raw(),
                &mut [
                    std::ptr::from_ref(&lp).cast_mut().cast(),
                    std::ptr::from_ref(&op).cast_mut().cast(),
                    std::ptr::from_ref(&vocab_u32).cast_mut().cast(),
                    std::ptr::from_ref(&k_u32).cast_mut().cast(),
                ],
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut raw = vec![0u32; out_pairs * 2];
        d_out.copy_to(&mut raw).unwrap();

        let tiles = TOPK_TILES as usize;
        for s in 0..steps {
            // Merge GPU tile results identically to hybrid.rs::merge_topk_tiles.
            let mut gpu = Vec::with_capacity(tiles * k);
            for idx in 0..tiles * k {
                let base = (s * tiles * k + idx) * 2;
                let id = raw[base];
                let val = f32::from_bits(raw[base + 1]);
                if id != u32::MAX && val.is_finite() {
                    gpu.push((id as usize, val));
                }
            }
            gpu.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            gpu.truncate(k);

            // Exact CPU reference top-K.
            let row = &logits[s * vocab..(s + 1) * vocab];
            let mut cpu: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite())
                .map(|(i, &v)| (i, v))
                .collect();
            cpu.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cpu.truncate(k);
            assert_eq!(gpu, cpu, "top-k mismatch at step {s}");
        }
    }
}
