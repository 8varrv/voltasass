use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
    ReuseOrMark,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub(super) const NO_SB: u8 = 7;

pub(super) struct Kernel {
    pub m: KernelManifest,
    offsets: Vec<u16>,
    body: Vec<Instruction>,
}

impl Kernel {
    pub fn new(name: &str, params: Vec<KernelParam>, regs: u32) -> Self {
        let offsets = layout_kernel_params(&params)
            .0
            .into_iter()
            .map(|(o, _)| (o + PARAM_CBANK_BASE) as u16)
            .collect();
        Self {
            m: KernelManifest {
                name: name.into(),
                params,
                reg_count: regs + 2,
                static_shared_bytes: 0,
                dynamic_shared_bytes: 0,
                named_barriers: 0,
                max_threads_per_block: 1024,
            },
            offsets,
            body: vec![],
        }
    }

    #[inline]
    pub fn emit_ctrl(&mut self, i: Instruction, c: ControlCode) {
        self.body.push(i.control(c).unwrap());
    }

    /// Fixed-latency instruction with explicit stall count.
    #[inline]
    pub fn ins(&mut self, i: Instruction, stall: u8) {
        self.emit_ctrl(i, ControlCode::with_stall(stall));
    }

    /// Fixed-latency instruction merging a scoreboard wait mask directly (no NOP).
    #[inline]
    pub fn ins_wait(&mut self, i: Instruction, stall: u8, wait_mask: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                wait_mask,
                ..ControlCode::default()
            },
        );
    }

    /// Fixed-latency instruction with wait mask and `.reuse` operand cache hint.
    #[inline]
    pub fn ins_reuse(&mut self, i: Instruction, stall: u8, wait_mask: u8, reuse: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                wait_mask,
                reuse_or_mark: ReuseOrMark::Reuse(reuse),
                ..ControlCode::default()
            },
        );
    }

    /// Variable-latency producer (LDG, LDS, S2R, SHFL, MUFU, I2F) writing to `sb`.
    #[inline]
    pub fn prod(&mut self, i: Instruction, sb: u8, stall: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                write_sb: sb,
                ..ControlCode::default()
            },
        );
    }

    /// Variable-latency producer that also waits on `wait_mask` before issuing.
    #[inline]
    pub fn prod_wait(&mut self, i: Instruction, sb: u8, wait_mask: u8, stall: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                write_sb: sb,
                wait_mask,
                ..ControlCode::default()
            },
        );
    }

    /// Store instruction (STG, STS) with optional `read_sb` (pass `NO_SB` if operands
    /// are not overwritten before completion) and `wait_mask`.
    #[inline]
    pub fn store(&mut self, i: Instruction, read_sb: u8, wait_mask: u8, stall: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                read_sb,
                wait_mask,
                ..ControlCode::default()
            },
        );
    }

    pub fn param(&mut self, d: u8, p: usize, stall: u8) {
        if self.m.params[p].size == 8 {
            self.ins(mov_cbank(d, self.offsets[p]), 1);
            self.ins(mov_cbank(d + 1, self.offsets[p] + 4), stall);
        } else {
            self.ins(mov_cbank(d, self.offsets[p]), stall);
        }
    }

    pub fn mark(&self) -> usize {
        self.body.len()
    }

    pub fn loop_if(&mut self, pred: u8, mark: usize) {
        self.body.push(
            bra((mark as i64 - self.mark() as i64 - 1) * 16)
                .pred(pred, false)
                .control(ControlCode::with_stall(5))
                .unwrap(),
        );
    }

    /// Emit a forward conditional branch placeholder; resolve with `patch_branch`.
    pub fn branch_fwd(&mut self, pred: u8, neg: bool) -> usize {
        let idx = self.body.len();
        self.body.push(
            bra(0)
                .pred(pred, neg)
                .control(ControlCode::with_stall(5))
                .unwrap(),
        );
        idx
    }

    /// Patch a forward branch emitted at `idx` to target the current instruction position.
    pub fn patch_branch(&mut self, idx: usize) {
        let target = self.body.len();
        let delta = (target as i64 - idx as i64 - 1) * 16;
        let orig = self.body[idx];
        let pred_bits = orig.lo & 0xf000;
        let ctrl_bits = orig.hi & !((1u64 << 41) - 1);
        let mut patched = bra(delta);
        patched.lo = (patched.lo & !0xf000) | pred_bits;
        patched.hi = (patched.hi & ((1u64 << 41) - 1)) | ctrl_bits;
        self.body[idx] = patched;
    }

    pub fn finish(mut self) -> (KernelManifest, Vec<u8>) {
        self.ins(exit(), 5);
        let bytes = emit_cubin(&self.m, &self.body);
        (self.m, bytes)
    }

    // R2:R3 = uint64 element offset, R6 = 4. Add full row offset to
    // caller's base pointer without wrapping for tensors larger than 4 GiB.
    pub fn row_ptr(&mut self, dst: u8, param: usize, stall_end: u8) {
        self.param(dst, param, 5);
        self.ins(imad_wide(dst, 2, 6, dst), 5);
        self.ins(imad(dst + 1, 3, 6, dst + 1), stall_end);
    }
}
