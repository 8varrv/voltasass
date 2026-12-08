//! Native SM70 SASS causal GQA decode and prefill attention kernels.
mod hmma;
mod paged;
mod prefill;
mod sm70;
mod splitkv;
pub mod tree_attn;
mod verify;
pub use hmma::*;
pub use paged::*;
pub use prefill::*;
pub use splitkv::*;
pub use tree_attn::{
    build_gqa_tree_verify_attn_f32_cubin, build_kv_compact_f32_cubin,
    build_kv_compact_paged_fp16_cubin, KvCompactionPlan,
};
pub use verify::*;
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
    ReuseOrMark,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

#[derive(Default)]
struct Code(Vec<Instruction>);
impl Code {
    fn issue(&mut self, i: Instruction, ctrl: ControlCode) {
        self.0.push(i.control(ctrl).unwrap())
    }
    fn op(&mut self, i: Instruction) {
        self.issue(i, ControlCode::with_stall(8))
    }
    fn alu(&mut self, i: Instruction, stall: u8) {
        self.issue(i, ControlCode::with_stall(stall))
    }
    fn alu_reuse(&mut self, i: Instruction, stall: u8, reuse: u8) {
        self.issue(
            i,
            ControlCode {
                stall,
                reuse_or_mark: ReuseOrMark::Reuse(reuse),
                ..ControlCode::default()
            },
        )
    }
    fn producer(&mut self, i: Instruction, sb: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(2)
            },
        )
    }
    fn prod(&mut self, i: Instruction, sb: u8, stall: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(stall)
            },
        )
    }
    fn prod_r(&mut self, i: Instruction, wsb: u8, rsb: u8, stall: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: wsb,
                read_sb: rsb,
                ..ControlCode::with_stall(stall)
            },
        )
    }
    fn wait(&mut self, mask: u8, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                ..ControlCode::with_stall(8)
            },
        )
    }
    fn wait_alu(&mut self, mask: u8, i: Instruction, stall: u8) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                ..ControlCode::with_stall(stall)
            },
        )
    }
    fn wait_alu_reuse(&mut self, mask: u8, i: Instruction, stall: u8, reuse: u8) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                reuse_or_mark: ReuseOrMark::Reuse(reuse),
                ..ControlCode::with_stall(stall)
            },
        )
    }
    fn result(&mut self, i: Instruction) {
        self.producer(i, 0);
        self.wait(1, nop())
    }
    fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 0,
                ..ControlCode::with_stall(2)
            },
        );
        self.wait(1, nop())
    }
    fn branch_at(&mut self, from: usize, to: usize, pred: u8) {
        self.0[from] = bra((to as i64 - from as i64 - 1) * 16)
            .pred(pred, false)
            .control(ControlCode::with_stall(0))
            .unwrap();
    }
    fn branch_at_neg(&mut self, from: usize, to: usize, pred: u8) {
        self.0[from] = bra((to as i64 - from as i64 - 1) * 16)
            .pred(pred, true)
            .control(ControlCode::with_stall(0))
            .unwrap();
    }
    fn back(&mut self, to: usize) {
        let from = self.0.len();
        self.op(nop());
        self.branch_at(from, to, 0);
    }
    fn back_pred(&mut self, to: usize, pred: u8) {
        let from = self.0.len();
        self.op(nop());
        self.branch_at(from, to, pred);
    }
}

/// Emit a single native CUBIN. Launch with grid `(hq,1,1)`, block `(32,1,1)`.
/// ABI: five device pointers `q,k,v,out,lse`, four u32s `hq,hkv,seq_len,head_dim`,
/// then f32 `scale`. K/V are head-major `[hkv,seq_len,head_dim]`; all keys in the
/// supplied prefix are visible. `hq` must be a positive multiple of `hkv > 0`.
/// D must be 64, 128 or 256. Q/K/V/out need 8-byte (D=64) or 16-byte (D=128/256)
/// alignment. Empty prefixes do not dereference Q/K/V.
pub fn build_gqa_decode_attn_f32_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = KernelManifest {
        name: "gqa_decode_attn_f32".into(),
        params: vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("out"),
            P::ptr("lse"),
            P::u32("hq"),
            P::u32("hkv"),
            P::u32("seq_len"),
            P::u32("head_dim"),
            P::f32("scale"),
        ],
        reg_count: 76 + 2, // R0..R75 plus the SM70 ABI reserve
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = Code::default();
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX));
    for ((param, (offset, _)), dst) in m
        .params
        .iter()
        .zip(layout_kernel_params(&m.params).0)
        .zip([16, 18, 20, 22, 24, 3, 4, 5, 6, 7])
    {
        let cb = (PARAM_CBANK_BASE + offset) as u16;
        c.op(mov_cbank(dst, cb));
        if param.size == 8 {
            c.op(mov_cbank(dst + 1, cb + 4));
        }
    }
    // Compute group size and KV head once, using integer comparisons even for
    // non-power-of-two GQA ratios. At the loop exits R8=hq/hkv, R10=head/R8.
    c.op(mov(8, RZ));
    c.op(mov(9, RZ));
    let group = c.0.len();
    c.op(iadd_imm(8, 8, 1));
    c.op(iadd3(9, 9, 4, RZ));
    c.op(isetp_u32(0, Compare::Lt, 9, 3));
    c.back(group);
    c.op(mov(10, RZ));
    c.op(mov(11, RZ));
    let scan = c.0.len();
    c.op(iadd3(11, 11, 8, RZ));
    c.op(isetp_u32(0, Compare::Le, 11, 2));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);
    c.op(imad_wide(14, 10, 5, RZ));
    c.op(mov32i(13, 1));
    c.op(mov32i(12, 4));
    c.op(imad_wide(24, 2, 12, 24));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // lane zero writes LSE
    c.op(mov32i(9, 256));
    c.op(isetp_u32(0, Compare::Eq, 6, 9));
    let dispatch_d256 = c.0.len();
    c.op(nop());
    c.op(mov32i(9, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 9));
    let dispatch = c.0.len();
    c.op(nop());
    head(&mut c, 2, Width::B64);
    c.branch_at(dispatch, c.0.len(), 0);
    head(&mut c, 4, Width::B128);
    c.branch_at(dispatch_d256, c.0.len(), 0);
    head(&mut c, 8, Width::B128);
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

// R16:25 pointer pairs; R32:35 Q, R36:39 K, R40:43 V, R44:47 online output.
// Each lane owns one contiguous vector. The warp covers exactly one whole row.
fn head(c: &mut Code, n: u8, w: Width) {
    c.op(mov32i(12, u32::from(n) * 128)); // bytes per row
    c.op(mov32i(6, u32::from(n.min(4)) * 4)); // bytes per lane
    for ptr in [16, 18, 20, 22] {
        if ptr == 18 || ptr == 20 {
            c.op(imad_wide(ptr, 14, 12, ptr));
            c.op(imad(ptr + 1, 15, 12, ptr + 1)); // high part of 64-bit KV row index
        } else {
            c.op(imad_wide(ptr, 2, 12, ptr));
        }
        c.op(imad_wide(ptr, 0, 6, ptr));
    }
    let empty = if n == 8 {
        accumulate_d256(c)
    } else {
        accumulate(c, n, w)
    };
    c.result(mufu(31, 27, Mufu::Rcp));
    for j in 0..n {
        c.op(fmul(output_reg(n) + j, output_reg(n) + j, 31));
    }
    c.result(sm70::lg2(27, 27));
    c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
    c.op(ffma(26, 27, 31, 26));
    c.branch_at(empty, c.0.len(), 0);
    c.store(stg(22, output_reg(n), w, Scope::Sys));
    if n == 8 {
        c.store(stg_off(22, output_reg(n) + 4, w, Scope::Sys, 512));
    }
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());
}

// Common unnormalized online softmax over R5 contiguous rows using
// double-buffered token prefetching (R36..43 on sb 0/1, R52..59 on sb 2/3).
// Returns the empty-branch patch site for the caller's choice of epilogue.
fn accumulate(c: &mut Code, n: u8, w: Width) -> usize {
    let empty = init_accumulator(c, n);
    c.result(ldg(32, 16, w, Scope::Sys));
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);
    // Prologue: prefetch token 0 into buffer A (R36..39, R40..43, sb 0/1).
    c.prod_r(ldg(36, 18, w, Scope::Sys), 0, 5, 1);
    c.prod_r(ldg(40, 20, w, Scope::Sys), 1, 5, 1);

    let loop_top = c.0.len();
    // Phase A: decrement remaining count; if >0, advance ptrs & prefetch B.
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(20, 13, 12, 20), 8);
    c.prod_r(ldg(52, 18, w, Scope::Sys).pred(2, false), 2, 5, 1);
    c.prod_r(ldg(56, 20, w, Scope::Sys).pred(2, false), 3, 5, 1);
    update_accumulator_regs(c, n, 36, 40, 0, 1);
    let exit_a = c.0.len();
    c.alu(nop(), 1); // patched to @!P2 BRA done

    // Phase B: decrement remaining count; if >0, advance ptrs & prefetch A.
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(20, 13, 12, 20), 8);
    c.prod_r(ldg(36, 18, w, Scope::Sys).pred(2, false), 0, 5, 1);
    c.prod_r(ldg(40, 20, w, Scope::Sys).pred(2, false), 1, 5, 1);
    update_accumulator_regs(c, n, 52, 56, 2, 3);
    c.back_pred(loop_top, 2);

    c.branch_at_neg(exit_a, c.0.len(), 2);
    empty
}

// Two 512-byte stripes. Q lives in R32..39, K in R52..59,
// V in R60..67, and the online output in R68..75.
fn accumulate_d256(c: &mut Code) -> usize {
    let empty = init_accumulator(c, 8);
    for (reg, offset) in [(32, 0), (36, 512)] {
        // The first dot waits on SB0 for both Q and K. Q is reused thereafter.
        c.prod(ldg_off(reg, 16, Width::B128, Scope::Sys, offset), 0, 1);
    }
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);
    let token = c.0.len();
    for (reg, ptr, offset, sb) in [
        (52, 18, 0, 0),
        (56, 18, 512, 0),
        (60, 20, 0, 1),
        (64, 20, 512, 1),
    ] {
        c.prod(ldg_off(reg, ptr, Width::B128, Scope::Sys, offset), sb, 1);
    }
    update_accumulator_regs(c, 8, 52, 60, 0, 1);
    for ptr in [18, 20] {
        c.alu(imad_wide(ptr, 13, 12, ptr), 1);
    }
    c.op(iadd_imm(5, 5, -1));
    c.op(isetp_u32(0, Compare::Ne, 5, RZ));
    c.back(token);
    empty
}

fn output_reg(n: u8) -> u8 {
    if n == 8 {
        68
    } else {
        44
    }
}

fn init_accumulator(c: &mut Code, n: u8) -> usize {
    c.alu(mov32i(26, f32::NEG_INFINITY.to_bits()), 1); // running max
    c.alu(mov(27, RZ), 1); // normalizer
    for j in 0..n {
        c.alu(mov(output_reg(n) + j, RZ), 1);
    }
    c.alu(isetp_u32(0, Compare::Eq, 5, RZ), 6);
    let empty = c.0.len();
    c.op(nop());
    empty
}

fn update_accumulator(c: &mut Code, n: u8) {
    update_accumulator_regs(c, n, 36, 40, 0, 1);
}

fn update_accumulator_regs(c: &mut Code, n: u8, k_base: u8, v_base: u8, k_sb: u8, v_sb: u8) {
    c.wait_alu(1 << k_sb, fmul(30, 32, k_base), 6);
    for j in 1..n {
        c.alu(ffma(30, 32 + j, k_base + j, 30), 6);
    }
    for delta in [1, 2, 4, 8, 16] {
        c.prod(sm70::butterfly(31, 30, delta), 4, 1);
        c.wait_alu(1 << 4, fadd(30, 30, 31), 6);
    }
    c.alu(fmul(30, 30, 7), 6);
    c.alu(sm70::max(48, 26, 30), 6);
    c.alu(sm70::sub(49, 26, 48), 1);
    c.alu(sm70::sub(50, 30, 48), 6);
    c.alu(fmul(49, 49, 28), 1);
    c.alu(fmul(50, 50, 28), 6);
    c.prod(mufu(49, 49, Mufu::Ex2), 4, 1);
    c.prod(mufu(50, 50, Mufu::Ex2), 4, 1);
    c.alu(mov(26, 48), 1);
    // Rescale O with alpha (sb 4) while V (v_sb) completes.
    c.wait_alu_reuse(
        1 << 4,
        fmul(output_reg(n), 49, output_reg(n)),
        1,
        if n > 1 { 1 } else { 0 },
    );
    for j in 1..n {
        let reuse = if j + 1 < n { 1 } else { 0 };
        let stall = if j + 1 == n { 5 } else { 1 };
        c.alu_reuse(fmul(output_reg(n) + j, 49, output_reg(n) + j), stall, reuse);
    }
    c.wait_alu(1 << v_sb, ffma(27, 49, 27, 50), 1);
    for j in 0..n {
        let reuse = if j + 1 < n { 1 } else { 0 };
        let stall = if j + 1 == n { 6 } else { 1 };
        c.alu_reuse(
            ffma(output_reg(n) + j, 50, v_base + j, output_reg(n) + j),
            stall,
            reuse,
        );
    }
}
