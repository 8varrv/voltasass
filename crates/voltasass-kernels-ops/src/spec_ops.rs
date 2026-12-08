//! Native SM70 SASS fused operator kernels for speculative decoding and multi-token prediction:
//! - DFlash 2 local depthwise 1D convolution (`build_depthwise_conv1d_f32_cubin`)
//! - EAGLE-3.1 chunked RMSNorm + concat (`build_chunked_rmsnorm_concat_f32_cubin`)
//! - Medusa / Hydra fused residual + SiLU (`build_medusa_resblock_silu_f32_cubin`)
//! - MTP fused `enorm(e)` + `hnorm(h)` concat (`build_fused_rmsnorm_pair_concat_f32_cubin`)

use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam as P,
    ReuseOrMark,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

/// Required block.x for the block-level RMSNorm kernels (four complete warps).
pub const SPEC_NORM_THREADS: u32 = 128;

const NO_SB: u8 = 7;

type Image = (KernelManifest, Vec<u8>);

struct Kernel {
    m: KernelManifest,
    offsets: Vec<u16>,
    body: Vec<Instruction>,
}

impl Kernel {
    fn new(name: &str, params: Vec<P>, regs: u32) -> Self {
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
    fn emit_ctrl(&mut self, i: Instruction, c: ControlCode) {
        self.body.push(i.control(c).unwrap());
    }

    #[inline]
    fn ins(&mut self, i: Instruction, stall: u8) {
        self.emit_ctrl(i, ControlCode::with_stall(stall));
    }

    #[inline]
    fn ins_wait(&mut self, i: Instruction, stall: u8, wait_mask: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                wait_mask,
                ..ControlCode::default()
            },
        );
    }

    #[inline]
    fn ins_reuse(&mut self, i: Instruction, stall: u8, wait_mask: u8, reuse: u8) {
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

    #[inline]
    fn prod(&mut self, i: Instruction, sb: u8, stall: u8) {
        self.emit_ctrl(
            i,
            ControlCode {
                stall,
                write_sb: sb,
                ..ControlCode::default()
            },
        );
    }

    #[inline]
    fn prod_wait(&mut self, i: Instruction, sb: u8, wait_mask: u8, stall: u8) {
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

    #[inline]
    fn store(&mut self, i: Instruction, read_sb: u8, wait_mask: u8, stall: u8) {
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

    fn param(&mut self, d: u8, p: usize, stall: u8) {
        if self.m.params[p].size == 8 {
            self.ins(mov_cbank(d, self.offsets[p]), 1);
            self.ins(mov_cbank(d + 1, self.offsets[p] + 4), stall);
        } else {
            self.ins(mov_cbank(d, self.offsets[p]), stall);
        }
    }

    fn mark(&self) -> usize {
        self.body.len()
    }

    fn loop_if(&mut self, pred: u8, mark: usize) {
        self.body.push(
            bra((mark as i64 - self.mark() as i64 - 1) * 16)
                .pred(pred, false)
                .control(ControlCode::with_stall(5))
                .unwrap(),
        );
    }

    fn branch_fwd(&mut self, pred: u8, neg: bool) -> usize {
        let idx = self.body.len();
        self.body.push(
            bra(0)
                .pred(pred, neg)
                .control(ControlCode::with_stall(5))
                .unwrap(),
        );
        idx
    }

    fn patch_branch(&mut self, idx: usize) {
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

    fn finish(mut self) -> Image {
        self.ins(exit(), 5);
        let bytes = emit_cubin(&self.m, &self.body);
        (self.m, bytes)
    }

    // R2:R3 = uint64 element offset, R6 = 4.
    fn row_ptr(&mut self, dst: u8, param: usize, stall_end: u8) {
        self.param(dst, param, 5);
        self.ins(imad_wide(dst, 2, 6, dst), 5);
        self.ins(imad(dst + 1, 3, 6, dst + 1), stall_end);
    }
}

#[inline]
fn load32(d: u8, addr: u8) -> Instruction {
    ldg(d, addr, Width::B32, Scope::Sys)
}
#[inline]
fn save32(addr: u8, d: u8) -> Instruction {
    stg(addr, d, Width::B32, Scope::Sys)
}
#[inline]
fn load128(d: u8, addr: u8, off: i32) -> Instruction {
    ldg_off(d, addr, Width::B128, Scope::Sys, off)
}
#[inline]
fn save128(addr: u8, d: u8, off: i32) -> Instruction {
    stg_off(addr, d, Width::B128, Scope::Sys, off)
}

/// Emit warp-shuffle + shared-memory block reduction of `R23` -> `inv_rms` in `R23` (SB0).
/// Uses `R20`, `R21`, `R24..R27`, `P6`, and `SB0..SB1` (preserving `R28..R31`, `SB4..SB5`, `P0..P3`).
fn emit_block_reduce_inv_rms(k: &mut Kernel, eps_param: usize) {
    for delta in [16, 8, 4, 2, 1] {
        k.prod(shfl_bfly(24, 23, delta), 0, 1);
        k.ins_wait(fadd(23, 23, 24), 6, 1 << 0);
    }
    k.prod(s2r(25, Special::LaneId), 1, 1);
    k.ins(mov32i(26, 5), 4);
    k.ins(shf_r_hi(26, RZ, 26, 4), 5);
    k.ins(imad(26, 26, 6, RZ), 1);
    k.ins_wait(isetp_u32(6, Compare::Eq, 25, RZ), 6, 1 << 1);
    k.store(sts(26, 23, Width::B32, 0).pred(6, false), 0, 0, 1);
    k.ins_wait(bar_sync(), 5, 1 << 0);

    // All lanes read the same aligned four warp sums.
    k.prod(lds(24, RZ, Width::B128, 0), 0, 1);
    k.prod(i2f_u32(20, 7), 1, 1);
    k.param(21, eps_param, 1);

    k.ins_wait(fadd(23, 24, 25), 1, 1 << 0);
    k.ins(fadd(26, 26, 27), 3);
    k.prod_wait(mufu(20, 20, Mufu::Rcp), 1, 1 << 1, 1); // 1.0 / hidden
    k.ins(fadd(23, 23, 26), 4);
    k.ins_wait(ffma(23, 23, 20, 21), 6, 1 << 1); // mean_sq + eps
    k.prod(mufu(23, 23, Mufu::Rsq), 0, 1); // inv_rms in R23 (SB0)
}

/// Wide aligned vector path for `4096 < hidden <= 8192` (`hidden % 512 == 0`).
/// Caches `x` stripes in `R32..R95` across block reduction.
fn emit_wide_norm(k: &mut Kernel, eps_param: usize, decode_5120: bool) {
    let (stripes, group) = if decode_5120 { (10u8, 5u8) } else { (16, 2) };
    for normalize in [false, true] {
        for first in (0..stripes).step_by(usize::from(group)) {
            let vectors = (0..group).map(|j| {
                let stripe = first + j;
                let pred = if decode_5120 || stripe < 9 { 7 } else { j };
                let tmp = if decode_5120 { 72 + 4 * j } else { 28 * j };
                (j, pred, 32 + 4 * stripe, tmp, i32::from(stripe) * 2048)
            });
            for (j, pred, x, tmp, off) in vectors.clone() {
                if pred != 7 {
                    k.ins(mov32i(18, u32::from(first + j) * 512), 5);
                    k.ins(isetp_u32(pred, Compare::Gt, 7, 18), 13);
                }
                if !normalize {
                    k.prod(load128(x, 8, off).pred(pred, false), j, 1);
                } else {
                    k.prod(load128(tmp, 10, off).pred(pred, false), j, 1);
                }
            }
            for (j, pred, x, tmp, off) in vectors {
                if normalize {
                    for m in 0..4 {
                        let wait = if m == 0 { 1 << j } else { 0 };
                        k.ins_wait(fmul(x + m, x + m, 23).pred(pred, false), 1, wait);
                    }
                    for m in 0..4 {
                        k.ins(
                            fmul(x + m, x + m, tmp + m).pred(pred, false),
                            if m == 3 { 6 } else { 1 },
                        );
                    }
                    k.store(save128(12, x, off).pred(pred, false), NO_SB, 0, 1);
                } else {
                    for m in 0..4 {
                        let wait = if m == 0 { 1 << j } else { 0 };
                        let stall = if m == 3 && first + j + 1 == stripes {
                            3
                        } else {
                            1
                        };
                        k.ins_wait(
                            ffma(23 + m, x + m, x + m, 23 + m).pred(pred, false),
                            stall,
                            wait,
                        );
                    }
                }
            }
        }
        if !normalize {
            k.ins(fadd(23, 23, 24), 1);
            k.ins(fadd(25, 25, 26), 5);
            k.ins(fadd(23, 23, 25), 6);
            emit_block_reduce_inv_rms(k, eps_param);
            k.ins_wait(mov(23, 23), 5, 1 << 0);
        }
    }
    k.ins(exit(), 5);
}

/// Shared single-row RMSNorm body for 128-thread blocks.
/// Expects:
/// - `R6 = 4`, `R7 = hidden_size` (> 0)
/// - `R8:R9 = x_row`, `R10:R11 = gamma_row`, `R12:R13 = out_row`
fn emit_rmsnorm_single_row_body(k: &mut Kernel, eps_param: usize) {
    k.prod(s2r(4, Special::TidX), 0, 1); // R4 = tid (SB0)

    // Alignment and width dispatch: 16B aligned pointers && hidden % 4 == 0.
    k.ins(mov32i(22, 4096), 1);
    k.ins(mov32i(20, 15), 1);
    k.ins(mov32i(21, 3), 1);
    k.ins(lop3(18, 8, 10, 12, 0xfe), 4); // x | gamma | out
    k.ins(lop3(18, 18, 20, RZ, 0xc0), 1); // ptrs & 15
    k.ins(lop3(19, 7, 21, RZ, 0xc0), 4); // hidden & 3
    k.ins(lop3(18, 18, 19, RZ, 0xfe), 4);
    k.ins(isetp_u32(0, Compare::Ne, 18, RZ), 13);
    let br_slow_align = k.branch_fwd(0, false);
    k.ins(isetp_u32(0, Compare::Gt, 7, 22), 13);
    let br_wide = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: hidden <= 4096, hidden % 4 == 0, 16-byte aligned pointers.
    // LDG.E.128 + register-cached x + overlapped gamma loads (SB4/SB5) + STG.E.128.
    // =========================================================================
    k.ins(mov32i(19, 16), 1);
    k.ins(mov32i(20, 2), 4);
    k.ins(shf_r_hi(5, RZ, 20, 7), 1); // R5 = num_vecs = hidden >> 2
    k.ins_wait(imad_wide(8, 4, 19, 8), 1, 1 << 0);
    k.ins(imad_wide(10, 4, 19, 10), 1);
    k.ins(imad_wide(12, 4, 19, 12), 1);
    for acc in 23..27u8 {
        k.ins(mov(acc, RZ), 1);
    }

    // Group A (k = 0..4) vector indices & predicates P0..P3.
    k.ins(mov(28, 4), 1);
    k.ins(iadd_imm(29, 4, 128), 1);
    k.ins(iadd_imm(30, 4, 256), 1);
    k.ins(iadd_imm(31, 4, 384), 4);
    for j in 0..4u8 {
        k.ins(
            isetp_u32(j, Compare::Lt, 28 + j, 5),
            if j == 3 { 6 } else { 1 },
        );
    }
    for j in 0..4u8 {
        let off = (j as i32) * 0x800;
        k.prod(load128(32 + j * 4, 8, off).pred(j, false), j, 1);
    }
    for j in 0..4u8 {
        let xr = 32 + j * 4;
        for m in 0..4u8 {
            let w = if m == 0 { 1 << j } else { 0 };
            k.ins_wait(
                ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                if m == 3 { 2 } else { 1 },
                w,
            );
        }
    }

    // Group B (k = 4..8).
    for j in 0..4u8 {
        k.ins(iadd_imm(28 + j, 28 + j, 512), if j == 3 { 5 } else { 1 });
    }
    for j in 0..4u8 {
        k.ins(
            isetp_u32(j, Compare::Lt, 28 + j, 5),
            if j == 3 { 6 } else { 1 },
        );
    }
    for j in 0..4u8 {
        let off = ((4 + j) as i32) * 0x800;
        k.prod(load128(48 + j * 4, 8, off).pred(j, false), j, 1);
    }
    for j in 0..4u8 {
        let xr = 48 + j * 4;
        for m in 0..4u8 {
            let w = if m == 0 { 1 << j } else { 0 };
            k.ins_wait(
                ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                if m == 3 { 2 } else { 1 },
                w,
            );
        }
    }

    // Overlap gamma[4..8] (SB4) and gamma[0..4] (SB5) with block reduction.
    for j in 0..4u8 {
        let off = ((4 + j) as i32) * 0x800;
        k.prod(load128(80 + j * 4, 10, off).pred(j, false), 4, 1);
    }
    for j in 0..4u8 {
        k.ins(iadd_imm(28 + j, 28 + j, -512), if j == 3 { 4 } else { 1 });
    }
    for j in 0..4u8 {
        k.ins(
            isetp_u32(j, Compare::Lt, 28 + j, 5),
            if j == 3 { 6 } else { 1 },
        );
    }
    for j in 0..4u8 {
        let off = (j as i32) * 0x800;
        k.prod(load128(64 + j * 4, 10, off).pred(j, false), 5, 1);
    }

    k.ins(fadd(23, 23, 24), 1);
    k.ins(fadd(25, 25, 26), 5);
    k.ins(fadd(23, 23, 25), 6);
    emit_block_reduce_inv_rms(k, eps_param);

    // Pass 2 Group A (k = 0..4).
    for j in 0..4u8 {
        let xr = 32 + j * 4;
        let gr = 64 + j * 4;
        let off = (j as i32) * 0x800;
        let wait = if j == 0 { (1 << 0) | (1 << 5) } else { 0 };
        for m in 0..4u8 {
            let w = if m == 0 { wait } else { 0 };
            k.ins_reuse(
                fmul(xr + m, xr + m, 23).pred(j, false),
                if m == 3 { 2 } else { 1 },
                w,
                if m < 3 { 0b010 } else { 0 },
            );
        }
        for m in 0..4u8 {
            k.ins(
                fmul(xr + m, xr + m, gr + m).pred(j, false),
                if m == 3 { 6 } else { 1 },
            );
        }
        k.store(save128(12, xr, off).pred(j, false), NO_SB, 0, 1);
    }

    // Pass 2 Group B (k = 4..8).
    for j in 0..4u8 {
        k.ins(iadd_imm(28 + j, 28 + j, 512), if j == 3 { 5 } else { 1 });
    }
    for j in 0..4u8 {
        k.ins(
            isetp_u32(j, Compare::Lt, 28 + j, 5),
            if j == 3 { 6 } else { 1 },
        );
    }
    for j in 0..4u8 {
        let xr = 48 + j * 4;
        let gr = 80 + j * 4;
        let off = ((4 + j) as i32) * 0x800;
        let wait = if j == 0 { 1 << 4 } else { 0 };
        for m in 0..4u8 {
            let w = if m == 0 { wait } else { 0 };
            k.ins_reuse(
                fmul(xr + m, xr + m, 23).pred(j, false),
                if m == 3 { 2 } else { 1 },
                w,
                if m < 3 { 0b010 } else { 0 },
            );
        }
        for m in 0..4u8 {
            k.ins(
                fmul(xr + m, xr + m, gr + m).pred(j, false),
                if m == 3 { 6 } else { 1 },
            );
        }
        k.store(save128(12, xr, off).pred(j, false), NO_SB, 0, 1);
    }
    k.ins(exit(), 5);

    // =========================================================================
    // WIDE VECTOR PATH: 4096 < hidden <= 8192, hidden % 512 == 0, 16B aligned.
    // =========================================================================
    k.patch_branch(br_wide);
    k.ins(mov32i(22, 8192), 1);
    k.ins(mov32i(20, 511), 5);
    k.ins(lop3(18, 7, 20, RZ, 0xc0), 4);
    k.ins(isetp_u32(0, Compare::Ne, 18, RZ), 13);
    let br_partial = k.branch_fwd(0, false);
    k.ins(isetp_u32(0, Compare::Gt, 7, 22), 13);
    let br_slow_large = k.branch_fwd(0, false);

    k.ins(mov32i(19, 16), 5);
    for base in [8u8, 10, 12] {
        k.ins_wait(
            imad_wide(base, 4, 19, base),
            1,
            if base == 8 { 1 << 0 } else { 0 },
        );
    }
    for acc in 23..27u8 {
        k.ins(mov(acc, RZ), 1);
    }
    k.ins(mov32i(22, 5120), 5);
    k.ins(isetp_u32(0, Compare::Ne, 7, 22), 13);
    let br_general = k.branch_fwd(0, false);
    emit_wide_norm(k, eps_param, true);
    k.patch_branch(br_general);
    emit_wide_norm(k, eps_param, false);

    // =========================================================================
    // SCALAR FALLBACK: arbitrary hidden (odd, tail, > 8192) or unaligned ptrs.
    // =========================================================================
    k.patch_branch(br_partial);
    k.patch_branch(br_slow_align);
    k.patch_branch(br_slow_large);

    k.ins(mov32i(22, SPEC_NORM_THREADS), 1);
    k.ins(mov(23, RZ), 1);

    for pass in 0..2 {
        k.ins_wait(mov(19, 4), 1, if pass == 0 { 1 << 0 } else { 0 });
        k.ins(mov(18, 7), 5);
        let tile = k.mark();
        k.ins(isetp_u32(0, Compare::Lt, 4, 18), 1);
        k.ins(imad_wide(20, 19, 6, 8), 6);
        if pass == 0 {
            k.prod(load32(24, 20).pred(0, false), 0, 1);
            k.ins_wait(ffma(23, 24, 24, 23).pred(0, false), 1, 1 << 0);
        } else {
            k.ins(imad_wide(30, 19, 6, 10), 1);
            k.prod_wait(load32(24, 20).pred(0, false), 0, 1 << 2, 5);
            k.prod(load32(25, 30).pred(0, false), 1, 1);
            // The load above waited for the previous store to release R24 and R28:R29.
            k.ins(imad_wide(28, 19, 6, 12), 1);
            k.ins_wait(fmul(24, 24, 23).pred(0, false), 5, 1 << 0);
            k.ins_wait(fmul(24, 24, 25).pred(0, false), 6, 1 << 1);
            k.store(save32(28, 24).pred(0, false), 2, 0, 1);
        }
        k.ins(isetp_u32(1, Compare::Gt, 18, 22), 1);
        k.ins(iadd_imm(18, 18, -(SPEC_NORM_THREADS as i32)), 1);
        k.ins(iadd_imm(19, 19, SPEC_NORM_THREADS as i32), 11);
        k.loop_if(1, tile);
        if pass == 0 {
            emit_block_reduce_inv_rms(k, eps_param);
            k.ins_wait(mov(23, 23), 5, 1 << 0);
        }
    }
}

/// `(x, weight, bias, out, block_size, hidden_size, kernel_size)`
///
/// DFlash 2 local depthwise 1D convolution with same-length zero padding (`pad = kernel_size / 2`):
/// - `x`, `out`: `[B, H]` (f32)
/// - `weight`: `[K, H]` (f32)
/// - `bias`: `[H]` (f32) or null (`0`) for no bias
///
/// Supports arbitrary 1-D `grid.x` (`ceil(H/512)` or `ceil(H/128)`) with `grid.y = B`
/// and `block = (128, 1, 1)` via grid-stride loops. Uses `LDG.E.128`/`STG.E.128` when
/// `H % 4 == 0` and all active pointers are 16-byte aligned, with a scalar fallback otherwise.
pub fn build_depthwise_conv1d_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "depthwise_conv1d_f32",
        vec![
            P::ptr("x"),
            P::ptr("weight"),
            P::ptr("bias"),
            P::ptr("out"),
            P::u32("block_size"),
            P::u32("hidden_size"),
            P::u32("kernel_size"),
        ],
        72,
    );

    // Prologue: read launch coordinates and scalar parameters.
    k.prod(s2r(2, Special::CtaidY), 0, 1); // R2 = b (SB0)
    k.prod(s2r(20, Special::CtaidX), 1, 1); // R20 = ctaid.x (SB1)
    k.ins(s2r(21, Special::NtidX), 1); // R21 = ntid.x
    k.prod(s2r(4, Special::TidX), 2, 1); // R4 = tid.x (SB2)
    k.ins(mov_cbank(22, 0x0c), 1); // R22 = nctaid.x
    k.param(3, 4, 1); // R3 = block_size (B)
    k.param(6, 5, 1); // R6 = hidden_size (H)
    k.param(7, 6, 1); // R7 = kernel_size (K)
    k.ins(mov(5, RZ), 1); // R5 = 0 (hi half for gid_x)

    k.ins_wait(isetp_u32(0, Compare::Ge, 2, 3), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Eq, 6, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    // Compute gid_x (R4) and clamped grid_stride (R5).
    k.ins_wait(imad_wide(4, 20, 21, 4), 5, (1 << 1) | (1 << 2));
    k.ins(isetp_u32(0, Compare::Ne, 5, RZ), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(imad_wide(22, 22, 21, RZ), 5);
    k.ins(isetp_u32(0, Compare::Ne, 23, RZ), 12);
    k.ins(mov32i(22, u32::MAX).pred(0, false), 4);
    k.ins(mov(5, 22), 1); // R5 = grid_stride

    // row_bytes = H * 4 (R17), neg_pad = -(K >> 1) (R16).
    k.ins(mov32i(18, 4), 1);
    k.ins(shf_r_u32_hi_imm(16, RZ, 1, 7), 4); // pad = K >> 1
    k.ins(imad(17, 6, 18, RZ), 1); // R17 = H * 4
    k.ins(lop3(16, 16, RZ, RZ, 0x0f), 4); // ~pad
    k.ins(iadd_imm(16, 16, 1), 1); // R16 = -pad

    // Load base pointers; advance out to out_row = out + b * row_bytes.
    k.param(8, 0, 1); // R8:R9 = x
    k.param(10, 1, 1); // R10:R11 = weight
    k.param(12, 2, 1); // R12:R13 = bias
    k.param(14, 3, 5); // R14:R15 = out
    k.ins(imad_wide(14, 2, 17, 14), 5); // R14:R15 = out_row

    // P1 = (bias != 0).
    k.ins(lop3(18, 12, 13, RZ, 0xfe), 4);
    k.ins(isetp_u32(1, Compare::Ne, 18, RZ), 1);

    // Fast path eligibility: (H & 3) == 0 && ((x | weight | bias | out_row) & 15) == 0.
    k.ins(mov32i(20, 15), 1);
    k.ins(mov32i(21, 3), 1);
    k.ins(lop3(18, 8, 10, 12, 0xfe), 4);
    k.ins(lop3(18, 18, 14, RZ, 0xfe), 4);
    k.ins(lop3(18, 18, 20, RZ, 0xc0), 1);
    k.ins(lop3(19, 6, 21, RZ, 0xc0), 4);
    k.ins(lop3(18, 18, 19, RZ, 0xfe), 4);
    k.ins(isetp_u32(0, Compare::Ne, 18, RZ), 13);
    let br_scalar = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: 128-bit vectorized LDG.E.128 / STG.E.128 (4 elements/thread).
    // =========================================================================
    k.ins(shf_r_u32_hi_imm(18, RZ, 2, 6), 5); // R18 = num_vecs = H >> 2
    k.ins(mov32i(19, 16), 1); // sizeof(float4)
    k.ins(isetp_u32(0, Compare::Ge, 4, 18), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(mov32i(26, 3), 5);
    k.ins(isetp_u32(2, Compare::Eq, 7, 26), 1);
    let vec_loop = k.mark();
    k.ins(imad_wide(20, 4, 19, 8), 1); // x_col_ptr
    k.ins(imad_wide(22, 4, 19, 10), 1); // w_col_ptr
    k.ins_wait(imad_wide(24, 4, 19, 14), 1, 1 << 3); // out_ptr (wait prior STG read_sb SB3)
    k.ins(imad_wide(44, 4, 19, 12), 6); // bias_ptr

    // Initialize acc[0..3] (R28..R31) from bias (SB0) or zero.
    k.prod(load128(28, 44, 0).pred(1, false), 0, 1);
    for m in 0..4u8 {
        k.ins(mov(28 + m, RZ).pred(1, true), 1);
    }
    let generic_taps = k.branch_fwd(2, true);
    // The three-tap filter can issue all six vectors before its first FFMA.
    k.ins(iadd_imm(26, 2, -1), 1);
    k.ins(iadd_imm(27, 2, 1), 1);
    k.ins(mov32i(46, 1), 1);
    k.ins(mov32i(47, 2), 1);
    k.ins(isetp_u32(3, Compare::Ne, 2, RZ), 3);
    k.ins(isetp_u32(4, Compare::Lt, 27, 3), 1);
    k.ins(imad_wide(32, 26, 17, 20), 1);
    k.ins(imad_wide(34, 2, 17, 20), 1);
    k.ins(imad_wide(36, 27, 17, 20), 1);
    k.ins(imad_wide(38, 46, 17, 22), 1);
    k.ins(imad_wide(40, 47, 17, 22), 4);
    for (j, pred, x_ptr, w_ptr) in [(0, 3, 32, 22), (1, 7, 34, 38), (2, 4, 36, 40)] {
        k.prod(load128(48 + j * 8, x_ptr, 0).pred(pred, false), 1 + j, 1);
        k.prod(load128(52 + j * 8, w_ptr, 0).pred(pred, false), 1 + j, 1);
    }
    for (j, pred) in [(0, 3), (1, 7), (2, 4)] {
        for m in 0..4 {
            let waits = if m == 0 { (1 << (1 + j)) | 1 } else { 0 };
            k.ins_wait(
                ffma(28 + m, 48 + j * 8 + m, 52 + j * 8 + m, 28 + m).pred(pred, false),
                if m == 3 { 6 } else { 1 },
                waits,
            );
        }
    }
    let three_done = k.branch_fwd(7, false);
    k.patch_branch(generic_taps);
    k.ins(mov(26, RZ), 5); // k = 0
    k.ins(isetp_u32(0, Compare::Ge, 26, 7), 13);
    let br_vec_k_done = k.branch_fwd(0, false);

    let vec_k_loop = k.mark();
    k.ins(iadd3(27, 2, 26, 16), 5);
    k.ins(isetp_u32(0, Compare::Lt, 27, 3), 13); // P0 = (0 <= src_b < B)
    let br_vec_skip = k.branch_fwd(0, true);

    k.ins(imad_wide(32, 27, 17, 20), 1); // x_ptr = x_col + src_b * row_bytes
    k.ins(imad_wide(34, 26, 17, 22), 6); // w_ptr = w_col + k * row_bytes
    k.prod(load128(36, 32, 0), 1, 1); // xv[0..3] on SB1
    k.prod(load128(40, 34, 0), 2, 1); // wv[0..3] on SB2
    for m in 0..4u8 {
        let wait = if m == 0 {
            (1 << 0) | (1 << 1) | (1 << 2)
        } else {
            0
        };
        k.ins_wait(
            ffma(28 + m, 36 + m, 40 + m, 28 + m),
            if m == 3 { 6 } else { 1 },
            wait,
        );
    }

    k.patch_branch(br_vec_skip);
    k.ins(iadd_imm(26, 26, 1), 5);
    k.ins(isetp_u32(0, Compare::Lt, 26, 7), 13);
    k.loop_if(0, vec_k_loop);

    k.patch_branch(three_done);
    k.patch_branch(br_vec_k_done);
    k.store(save128(24, 28, 0), 3, 1 << 0, 1);
    k.ins(iadd3(4, 4, 5, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 5), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 18), 13);
    k.loop_if(0, vec_loop);
    k.ins(exit(), 5);

    // =========================================================================
    // SCALAR FALLBACK: arbitrary width / unaligned pointers (1 element/thread).
    // =========================================================================
    k.patch_branch(br_scalar);
    k.ins(mov32i(19, 4), 1); // sizeof(f32)
    k.ins(isetp_u32(0, Compare::Ge, 4, 6), 13);
    k.ins(exit().pred(0, false), 5);

    let sc_loop = k.mark();
    k.ins(imad_wide(20, 4, 19, 8), 1); // x_col_ptr
    k.ins(imad_wide(22, 4, 19, 10), 1); // w_col_ptr
    k.ins_wait(imad_wide(24, 4, 19, 14), 1, 1 << 3); // out_ptr
    k.ins(imad_wide(44, 4, 19, 12), 6); // bias_ptr

    k.prod(load32(28, 44).pred(1, false), 0, 1);
    k.ins(mov(28, RZ).pred(1, true), 1);
    k.ins(mov(26, RZ), 5);
    k.ins(isetp_u32(0, Compare::Ge, 26, 7), 13);
    let br_sc_k_done = k.branch_fwd(0, false);

    let sc_k_loop = k.mark();
    k.ins(iadd3(27, 2, 26, 16), 5);
    k.ins(isetp_u32(0, Compare::Lt, 27, 3), 13);
    let br_sc_skip = k.branch_fwd(0, true);

    k.ins(imad_wide(32, 27, 17, 20), 1);
    k.ins(imad_wide(34, 26, 17, 22), 6);
    k.prod(load32(36, 32), 1, 1);
    k.prod(load32(40, 34), 2, 1);
    k.ins_wait(ffma(28, 36, 40, 28), 6, (1 << 0) | (1 << 1) | (1 << 2));

    k.patch_branch(br_sc_skip);
    k.ins(iadd_imm(26, 26, 1), 5);
    k.ins(isetp_u32(0, Compare::Lt, 26, 7), 13);
    k.loop_if(0, sc_k_loop);

    k.patch_branch(br_sc_k_done);
    k.store(save32(24, 28), 3, 1 << 0, 1);
    k.ins(iadd3(4, 4, 5, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 5), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 6), 13);
    k.loop_if(0, sc_loop);
    k.finish()
}

/// `(x_chunks, gammas, out_concat, num_chunks, hidden_size, eps)`
///
/// EAGLE-3.1 `fc_norm` fused kernel: applies an independent RMSNorm with `gammas[c, 0..H]`
/// to each auxiliary hidden-state chunk `x_chunks[c, 0..H]` and writes the concatenated
/// output `[num_chunks * H]` directly into `out_concat`.
///
/// Launch Grid `(num_chunks, 1, 1)`, Block `(SPEC_NORM_THREADS, 1, 1)` (128 threads).
pub fn build_chunked_rmsnorm_concat_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "chunked_rmsnorm_concat_f32",
        vec![
            P::ptr("x_chunks"),
            P::ptr("gammas"),
            P::ptr("out_concat"),
            P::u32("num_chunks"),
            P::u32("hidden_size"),
            P::f32("eps"),
        ],
        96,
    );
    k.m.max_threads_per_block = SPEC_NORM_THREADS;
    k.m.static_shared_bytes = 16;
    k.m.named_barriers = 1;

    k.prod(s2r(4, Special::CtaidX), 0, 1); // R4 = c (SB0)
    k.param(5, 3, 1); // R5 = num_chunks
    k.param(7, 4, 1); // R7 = hidden_size
    k.ins(mov32i(6, 4), 4);
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 5), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Eq, 7, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(imad_wide(2, 4, 7, RZ), 5); // R2:R3 = c * hidden_size
    k.row_ptr(8, 0, 1); // x_row = x_chunks + c * H * 4
    k.row_ptr(10, 1, 1); // gamma_row = gammas + c * H * 4
    k.row_ptr(12, 2, 1); // out_row = out_concat + c * H * 4

    emit_rmsnorm_single_row_body(&mut k, 5);
    k.finish()
}

/// `(x, proj, bias, out, n)`
///
/// Medusa / Hydra fused residual + SiLU block:
/// `out[i] = x[i] + silu(proj[i] + (bias ? bias[i] : 0))`.
///
/// Uses 4-way `LDG.E.128` + 4-way overlapped `MUFU.EX2`/`MUFU.RCP` + `FFMA` + `STG.E.128`
/// when `n % 4 == 0` and active pointers are 16-byte aligned, with a scalar fallback otherwise.
/// Supports arbitrary 1-D grid/block launches via grid-stride loops.
pub fn build_medusa_resblock_silu_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "medusa_resblock_silu_f32",
        vec![
            P::ptr("x"),
            P::ptr("proj"),
            P::ptr("bias"),
            P::ptr("out"),
            P::u32("n"),
        ],
        42,
    );

    k.prod(s2r(2, Special::CtaidX), 0, 1); // R2 = ctaid.x (SB0)
    k.ins(s2r(3, Special::NtidX), 1); // R3 = ntid.x
    k.prod(s2r(4, Special::TidX), 1, 1); // R4 = tid.x (SB1)
    k.ins(mov_cbank(16, 0x0c), 1); // R16 = nctaid.x
    k.ins(mov(5, RZ), 1); // R5 = 0
    k.param(7, 4, 1); // R7 = n
    k.param(8, 0, 1); // R8:R9 = x
    k.param(10, 1, 1); // R10:R11 = proj
    k.param(12, 2, 1); // R12:R13 = bias
    k.param(14, 3, 1); // R14:R15 = out

    k.ins_wait(imad_wide(4, 2, 3, 4), 5, (1 << 0) | (1 << 1)); // R4:R5 = gid
    k.ins(isetp_u32(0, Compare::Ne, 5, RZ), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(imad_wide(16, 16, 3, RZ), 5); // R16:R17 = grid_stride
    k.ins(isetp_u32(0, Compare::Ne, 17, RZ), 12);
    k.ins(mov32i(16, u32::MAX).pred(0, false), 4);
    k.ins(mov(5, 16), 1); // R5 = grid_stride

    // P4 = (bias != 0).
    k.ins(lop3(2, 12, 13, RZ, 0xfe), 4);
    k.ins(isetp_u32(4, Compare::Ne, 2, RZ), 1);

    // Fast path eligibility: (n & 3) == 0 && ((x | proj | bias | out) & 15) == 0.
    k.ins(mov32i(24, 15), 1);
    k.ins(mov32i(25, 3), 1);
    k.ins(lop3(2, 8, 10, 12, 0xfe), 4);
    k.ins(lop3(2, 2, 14, RZ, 0xfe), 4);
    k.ins(lop3(2, 2, 24, RZ, 0xc0), 1);
    k.ins(lop3(3, 7, 25, RZ, 0xc0), 4);
    k.ins(lop3(2, 2, 3, RZ, 0xfe), 4);
    k.ins(isetp_u32(0, Compare::Ne, 2, RZ), 13);
    let br_slow = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: 4-way LDG.E.128 + 4-way overlapped MUFU.EX2 / MUFU.RCP + STG.E.128.
    // =========================================================================
    k.ins(shf_r_u32_hi_imm(31, RZ, 2, 7), 5); // R31 = num_vecs = n >> 2
    k.ins(isetp_u32(0, Compare::Ge, 4, 31), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(mov32i(6, 16), 1);
    k.ins(mov32i(30, 0x7fff_ffff), 1);
    k.ins(mov32i(24, (-std::f32::consts::LOG2_E).to_bits()), 1);
    k.ins(mov32i(25, 1f32.to_bits()), 1);

    let vec_loop = k.mark();
    k.ins(imad_wide(36, 4, 6, 8), 1); // x_ptr
    k.ins(imad_wide(38, 4, 6, 10), 1); // proj_ptr
    k.ins(imad_wide(40, 4, 6, 12), 1); // bias_ptr
    k.ins_wait(imad_wide(2, 4, 6, 14), 5, 1 << 0); // out_ptr (wait prior STG read_sb SB0)

    k.prod(load128(16, 36, 0), 0, 1); // x[0..3] on SB0
    k.prod(load128(20, 38, 0), 1, 1); // proj[0..3] on SB1
    k.prod(load128(32, 40, 0).pred(4, false), 2, 1); // @P4 bias[0..3] on SB2

    // z = proj + (bias ? bias : 0)
    for i in 0..4u8 {
        let wait = if i == 0 { (1 << 1) | (1 << 2) } else { 0 };
        k.ins_wait(
            fadd(20 + i, 20 + i, 32 + i).pred(4, false),
            if i == 3 { 5 } else { 1 },
            wait,
        );
    }

    for i in 0..4u8 {
        k.ins_reuse(
            lop3(26 + i, 20 + i, 30, RZ, 0xc0),
            if i == 3 { 2 } else { 1 },
            if i == 0 { 1 << 1 } else { 0 },
            if i < 3 { 0b010 } else { 0 },
        );
    }
    // Form sign predicates before scaling the absolute values for EX2.
    for i in 0..4u8 {
        k.ins(isetp_u32(i, Compare::Gt, 20 + i, 30), 1);
    }
    for i in 0..4u8 {
        k.ins_reuse(
            fmul(26 + i, 26 + i, 24),
            if i == 3 { 3 } else { 1 },
            0,
            if i < 3 { 0b010 } else { 0 },
        );
    }
    // 4-way overlapped MUFU.EX2 on SB2..SB5.
    for i in 0..4u8 {
        k.prod(mufu(26 + i, 26 + i, Mufu::Ex2), 2 + i, 1);
    }
    for i in 0..4u8 {
        k.ins_wait(fmul(20 + i, 20 + i, 26 + i).pred(i, false), 1, 1 << (2 + i));
    }
    for i in 0..4u8 {
        k.ins_reuse(
            fadd(26 + i, 26 + i, 25),
            if i == 3 { 3 } else { 1 },
            0,
            if i < 3 { 0b010 } else { 0 },
        );
    }
    // 4-way overlapped MUFU.RCP on SB2..SB5.
    for i in 0..4u8 {
        k.prod(mufu(26 + i, 26 + i, Mufu::Rcp), 2 + i, 1);
    }
    // Fused out = z * rcp + x.
    for i in 0..4u8 {
        let wait = (1 << (2 + i)) | if i == 0 { 1 << 0 } else { 0 };
        k.ins_wait(
            ffma(16 + i, 20 + i, 26 + i, 16 + i),
            if i == 3 { 6 } else { 1 },
            wait,
        );
    }
    k.store(save128(2, 16, 0), 0, 0, 1);

    k.ins(iadd3(4, 4, 5, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 5), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 31), 13);
    k.loop_if(0, vec_loop);
    k.ins(exit(), 5);

    // =========================================================================
    // SCALAR FALLBACK: arbitrary n / unaligned pointers (1 element/thread).
    // =========================================================================
    k.patch_branch(br_slow);
    k.ins(isetp_u32(0, Compare::Ge, 4, 7), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(mov32i(6, 4), 1);
    k.ins(mov32i(30, 0x7fff_ffff), 1);
    k.ins(mov32i(24, (-std::f32::consts::LOG2_E).to_bits()), 1);
    k.ins(mov32i(25, 1f32.to_bits()), 1);

    let sc_loop = k.mark();
    k.ins(imad_wide(36, 4, 6, 8), 1);
    k.ins(imad_wide(38, 4, 6, 10), 1);
    k.ins(imad_wide(40, 4, 6, 12), 1);
    k.ins_wait(imad_wide(2, 4, 6, 14), 5, 1 << 0);

    k.prod(load32(16, 36), 0, 1); // x on SB0
    k.prod(load32(20, 38), 1, 1); // proj on SB1
    k.prod(load32(32, 40).pred(4, false), 2, 1); // @P4 bias on SB2

    k.ins_wait(fadd(20, 20, 32).pred(4, false), 5, (1 << 1) | (1 << 2));
    k.ins_wait(isetp_u32(0, Compare::Gt, 20, 30), 1, 1 << 1);
    k.ins(lop3(26, 20, 30, RZ, 0xc0), 5);
    k.ins(fmul(26, 26, 24), 6);
    k.prod(mufu(26, 26, Mufu::Ex2), 2, 1);
    k.ins_wait(fmul(20, 20, 26).pred(0, false), 1, 1 << 2);
    k.ins(fadd(26, 26, 25), 6);
    k.prod(mufu(26, 26, Mufu::Rcp), 2, 1);
    k.ins_wait(ffma(16, 20, 26, 16), 6, (1 << 0) | (1 << 2));
    k.store(save32(2, 16), 0, 0, 1);

    k.ins(iadd3(4, 4, 5, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 5), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 7), 13);
    k.loop_if(0, sc_loop);
    k.finish()
}

/// `(e, h, e_gamma, h_gamma, out_2h, hidden_size, eps)`
///
/// MTP fused `enorm(e)` + `hnorm(h)` concat kernel:
/// - `ctaid.x == 0`: `RMSNorm(e, e_gamma, eps) -> out_2h[0..H]`
/// - `ctaid.x == 1`: `RMSNorm(h, h_gamma, eps) -> out_2h[H..2H]`
///
/// Launch Grid `(2, 1, 1)`, Block `(SPEC_NORM_THREADS, 1, 1)` (128 threads).
pub fn build_fused_rmsnorm_pair_concat_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "fused_rmsnorm_pair_concat_f32",
        vec![
            P::ptr("e"),
            P::ptr("h"),
            P::ptr("e_gamma"),
            P::ptr("h_gamma"),
            P::ptr("out_2h"),
            P::u32("hidden_size"),
            P::f32("eps"),
        ],
        96,
    );
    k.m.max_threads_per_block = SPEC_NORM_THREADS;
    k.m.static_shared_bytes = 16;
    k.m.named_barriers = 1;

    k.prod(s2r(4, Special::CtaidX), 0, 1); // R4 = ctaid.x (SB0)
    k.param(7, 5, 1); // R7 = hidden_size
    k.ins(mov32i(6, 4), 1); // R6 = 4
    k.ins(mov32i(18, 2), 4);
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 18), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Eq, 7, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    // Branchless pointer selection: P0 = (ctaid.x == 0).
    k.ins(isetp_u32(0, Compare::Eq, 4, RZ), 1);
    k.param(8, 0, 1); // R8:R9 = e
    k.param(14, 1, 1); // R14:R15 = h
    k.param(10, 2, 1); // R10:R11 = e_gamma
    k.param(16, 3, 5); // R16:R17 = h_gamma
    k.ins(sel(8, 8, 14, 0, false), 1);
    k.ins(sel(9, 9, 15, 0, false), 1);
    k.ins(sel(10, 10, 16, 0, false), 1);
    k.ins(sel(11, 11, 17, 0, false), 1);

    // out_row = out_2h + ctaid.x * hidden_size * 4.
    k.ins(imad_wide(2, 4, 7, RZ), 5);
    k.row_ptr(12, 4, 1);

    emit_rmsnorm_single_row_body(&mut k, 6);
    k.finish()
}
