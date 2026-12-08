//! Native SM70 SASS inference operator kernels (RMSNorm, SwiGLU, RoPE, fused Residual+RMSNorm,
//! device-side position/token-id CUDA Graph kernels, and multi-token batched RoPE).
mod emit;
mod sm70_ext;
pub mod spec_ops;
pub use spec_ops::*;

use emit::{Kernel, NO_SB};
use sm70_ext::{ffma_neg_c, i2f_u32, ldg_off, lds_uniform, shfl_bfly, stg_off, sts};
use voltasass_core::{KernelManifest, KernelParam as P};
use voltasass_toolchain::isa::*;

/// Required block.x for both normalization kernels (four complete warps).
pub const NORM_THREADS: u32 = 128;
/// Block width for a single aligned vec4 decode row.
pub const NORM_VEC4_THREADS: u32 = 256;
/// Historical launch constant for the 5120 specialization.
pub const NORM_5120_THREADS: u32 = NORM_VEC4_THREADS;
type Image = (KernelManifest, Vec<u8>);

fn load32(d: u8, addr: u8) -> Instruction {
    ldg(d, addr, Width::B32, Scope::Sys)
}
fn save32(addr: u8, d: u8) -> Instruction {
    stg(addr, d, Width::B32, Scope::Sys)
}
fn load128(d: u8, addr: u8, off: i32) -> Instruction {
    ldg_off(d, addr, off, Width::B128, Scope::Sys)
}
fn save128(addr: u8, d: u8, off: i32) -> Instruction {
    stg_off(addr, d, off, Width::B128, Scope::Sys)
}

/// `(x, gamma, out, rows, hidden, eps)`. Launch `[rows,1,1]` blocks of
/// `[NORM_THREADS,1,1]`; `gamma` contains one contiguous row.
pub fn build_rmsnorm_f32_cubin() -> Image {
    norm(false)
}

/// `(x, residual, gamma, sum_out, norm_out, rows, hidden, eps)`.
/// Same launch as RMSNorm. Supply distinct sum and normalization outputs.
pub fn build_residual_add_rmsnorm_f32_cubin() -> Image {
    norm(true)
}

/// Emit warp-shuffle + shared-memory block reduction of `R23` -> `inv_rms` in `R23` (SB0).
/// Uses `R20`, `R21`, `R24..R27`, `P6`, and scoreboards `SB0..SB1` (leaving `R28..R31`, `SB4`, `SB5`, `P0..P3` untouched).
fn emit_block_reduce_inv_rms(k: &mut Kernel, eps_param: usize) {
    // Warp butterfly reduction on R23 using SB0 (FP32 -> SHFL needs 6 cycles).
    for delta in [16, 8, 4, 2, 1] {
        k.prod(shfl_bfly(24, 23, delta), 0, 1);
        k.ins_wait(fadd(23, 23, 24), 6, 1 << 0);
    }
    // Compute warp_id * 4 in R26 while fetching LaneId into R25 (SB1).
    k.prod(s2r(25, Special::LaneId), 1, 1);
    k.ins(mov32i(26, 5), 4);
    k.ins(shf_r_hi(26, RZ, 26, 4), 5); // warp = tid >> 5
    k.ins(imad(26, 26, 6, RZ), 1); // warp * 4 (R6 = 4)
    k.ins_wait(isetp_u32(6, Compare::Eq, 25, RZ), 6, 1 << 1);
    k.store(sts(26, 23).pred(6, false), 0, 0, 1);
    k.ins_wait(bar_sync(), 5, 1 << 0);

    // Parallel uniform shared-memory loads (4 warps on SB0) + I2F(hidden) on SB1.
    k.prod(lds_uniform(24, 0), 0, 1);
    k.prod(lds_uniform(25, 4), 0, 1);
    k.prod(lds_uniform(26, 8), 0, 1);
    k.prod(lds_uniform(27, 12), 0, 1);
    k.prod(i2f_u32(20, 7), 1, 1);
    k.param(21, eps_param, 1); // eps in R21

    k.ins_wait(fadd(23, 24, 25), 1, 1 << 0);
    k.ins(fadd(26, 26, 27), 3);
    k.prod_wait(mufu(20, 20, Mufu::Rcp), 1, 1 << 1, 1); // 1.0 / hidden
    k.ins(fadd(23, 23, 26), 4);
    k.ins_wait(ffma(23, 23, 20, 21), 6, 1 << 1); // mean_sq + eps (FP32 -> MUFU needs 6 cycles)
    k.prod(mufu(23, 23, Mufu::Rsq), 0, 1); // inv_rms in R23 (SB0)
}

// Cache each stripe in R32..R95 until the block reduction finishes. The
// 5120 case has room for five additional float4s at R72..R91, so five
// independent residual or gamma loads can be in flight together. Wider
// rows use R0..R3 and R28..R31 as scratch and keep the same register budget.
fn emit_wide_norm(k: &mut Kernel, fused: bool, eps_param: usize, decode: bool) {
    let (stripes, group) = if decode { (10u8, 5u8) } else { (16, 2) };
    for normalize in [false, true] {
        for first in (0..stripes).step_by(usize::from(group)) {
            let vectors = (0..group).map(|j| {
                let stripe = first + j;
                let pred = if decode || stripe < 9 { 7 } else { j };
                let tmp = if decode { 72 + 4 * j } else { 28 * j };
                (j, pred, 32 + 4 * stripe, tmp, i32::from(stripe) * 2048)
            });
            for (j, pred, x, tmp, off) in vectors.clone() {
                if pred != 7 {
                    k.ins(mov32i(18, u32::from(first + j) * 512), 5);
                    k.ins(isetp_u32(pred, Compare::Gt, 7, 18), 13);
                }
                if !normalize {
                    k.prod(load128(x, 8, off).pred(pred, false), j, 1);
                }
                if fused || normalize {
                    let base = if normalize { 10 } else { 14 };
                    k.prod(load128(tmp, base, off).pred(pred, false), j, 1);
                }
            }
            for (j, pred, x, tmp, off) in vectors {
                if normalize || fused {
                    for m in 0..4 {
                        let op = if normalize {
                            fmul(x + m, x + m, 23)
                        } else {
                            fadd(x + m, x + m, tmp + m)
                        };
                        let wait = if m == 0 { 1 << j } else { 0 };
                        let stall = if !normalize && m == 3 { 6 } else { 1 };
                        k.ins_wait(op.pred(pred, false), stall, wait);
                    }
                    if !normalize {
                        k.store(save128(16, x, off).pred(pred, false), 5, 0, 1);
                    }
                }
                for m in 0..4 {
                    let op = if normalize {
                        fmul(x + m, x + m, tmp + m)
                    } else {
                        ffma(23 + m, x + m, x + m, 23 + m)
                    };
                    let wait = if !normalize && !fused && m == 0 {
                        1 << j
                    } else {
                        0
                    };
                    let stall = if normalize && m == 3 {
                        6 // FP32 to a vector store
                    } else if !normalize && m == 3 && first + j + 1 == stripes {
                        3 // R26 feeds the second pairwise add
                    } else {
                        1
                    };
                    k.ins_wait(op.pred(pred, false), stall, wait);
                }
                if normalize {
                    k.store(save128(12, x, off).pred(pred, false), NO_SB, 0, 1);
                }
            }
        }
        if !normalize {
            k.ins(fadd(23, 23, 24), 1);
            k.ins(fadd(25, 25, 26), 5);
            k.ins(fadd(23, 23, 25), 6);
            emit_block_reduce_inv_rms(k, eps_param);
            k.ins_wait(mov(23, 23), 5, 1 | if fused { 1 << 5 } else { 0 });
        }
    }
    k.ins(exit(), 5);
}

/// Normalize one 5120-element row. Launch exactly one block of
/// [`NORM_5120_THREADS`] threads with 16-byte aligned buffers. The ABI matches
/// the generic plain or fused norm, with `rows = 1` and `hidden = 5120`.
pub fn build_norm_5120(fused: bool) -> Image {
    norm_vec4(5120, fused)
}

/// Single-row 5120 specialization with the historical kernel symbol.
pub fn build_rmsnorm_f32_5120_cubin() -> Image {
    build_norm_5120(false)
}

/// Fused single-row 5120 specialization with the historical kernel symbol.
pub fn build_residual_add_rmsnorm_f32_5120_cubin() -> Image {
    build_norm_5120(true)
}

/// Normalize one aligned row with 256 threads. The runtime hidden argument
/// must match the specialized width (1024..=8192 in steps of 1024).
pub fn build_rmsnorm_f32_vec4_cubin(hidden: usize) -> Image {
    norm_vec4(hidden, false)
}

/// Fused residual addition with the same alignment, width, and launch contract.
pub fn build_residual_add_rmsnorm_f32_vec4_cubin(hidden: usize) -> Image {
    norm_vec4(hidden, true)
}

fn norm_vec4(hidden: usize, fused: bool) -> Image {
    assert!((1024..=8192).contains(&hidden) && hidden % 1024 == 0);
    let (name, ptrs) = if fused {
        (
            "residual_add_rmsnorm",
            &["x", "residual", "gamma", "sum_out", "norm_out"][..],
        )
    } else {
        ("rmsnorm", &["x", "gamma", "out"][..])
    };
    let mut params: Vec<_> = ptrs.iter().map(|&s| P::ptr(s)).collect();
    params.extend([P::u32("rows"), P::u32("hidden"), P::f32("eps")]);
    let stripes = (hidden / 1024) as u8;
    let gamma = 32 + 4 * stripes;
    let residual = gamma + 4 * stripes;
    let regs = if fused {
        residual + 4 * stripes.min(5)
    } else {
        residual
    };
    let mut k = Kernel::new(&format!("{name}_{hidden}"), params, u32::from(regs));
    k.m.max_threads_per_block = NORM_VEC4_THREADS;
    k.m.static_shared_bytes = 32;
    k.m.named_barriers = 1;
    k.prod(s2r(4, Special::TidX), 0, 1);
    k.ins(mov32i(6, 16), 4);
    let bases: &[u8] = if fused {
        &[8, 14, 10, 16, 12]
    } else {
        &[8, 10, 12]
    };
    for (j, &reg) in bases.iter().enumerate() {
        k.param(reg, j, 4);
        k.ins_wait(imad_wide(reg, 4, 6, reg), 5, 1);
    }
    // Each thread owns one float4 per 1024 elements. Keep all gamma and x vectors in
    // registers across the block reduction, including when x aliases sum_out.
    k.ins(mov32i(6, 4), 8);
    for a in 23..27 {
        k.ins(mov32i(a, 0), 1);
    }
    // Reserve SB5 for outstanding sum stores.
    for first in (0..stripes).step_by(5) {
        let end = stripes.min(first + 5);
        for j in first..end {
            let sb = j - first;
            let off = i32::from(j) * 4096;
            k.prod(load128(32 + 4 * j, 8, off), sb, 1);
            if fused {
                k.prod(load128(residual + 4 * sb, 14, off), sb, 1);
            }
            k.prod(load128(gamma + 4 * j, 10, off), sb, 1);
        }
        for j in first..end {
            let sb = j - first;
            let x = 32 + 4 * j;
            if fused {
                for a in 0..4 {
                    k.ins_wait(
                        fadd(x + a, x + a, residual + 4 * sb + a),
                        if a == 3 { 5 } else { 1 },
                        if a == 0 { 1 << sb } else { 0 },
                    );
                }
                k.store(save128(16, x, i32::from(j) * 4096), 5, 0, 1);
            }
            for a in 0..4 {
                k.ins_wait(
                    ffma(23 + a, x + a, x + a, 23 + a),
                    if a == 3 && j + 1 == stripes { 3 } else { 1 },
                    if !fused && a == 0 { 1 << sb } else { 0 },
                );
            }
        }
    }
    k.ins(fadd(23, 23, 24), 1);
    k.ins(fadd(25, 25, 26), 5);
    k.ins(fadd(23, 23, 25), 6);
    for d in [16, 8, 4, 2, 1] {
        k.prod(shfl_bfly(24, 23, d), 0, 1);
        k.ins_wait(fadd(23, 23, 24), 6, 1);
    }
    k.prod(s2r(25, Special::LaneId), 1, 1);
    k.ins(shf_r_u32_hi_imm(26, RZ, 5, 4), 8);
    k.ins(imad(26, 26, 6, RZ), 5);
    k.ins_wait(isetp_u32(6, Compare::Eq, 25, RZ), 13, 2);
    k.store(sts(26, 23).pred(6, false), 0, 0, 1);
    k.ins_wait(bar_sync(), 5, 1);
    // Eight warp leaders have written consecutive FP32 sums.
    k.prod(lds_u(24, RZ, Width::B128, 0), 0, 1);
    k.prod(lds_u(28, RZ, Width::B128, 16), 1, 1);
    for j in [0, 2, 4, 6] {
        k.ins_wait(
            fadd(24 + j, 24 + j, 25 + j),
            if j == 6 { 3 } else { 1 },
            match j {
                0 => 1,
                4 => 2,
                _ => 0,
            },
        );
    }
    k.ins(fadd(24, 24, 26), 1);
    k.ins(fadd(28, 28, 30), 5);
    k.ins(fadd(23, 24, 28), 5);
    k.ins(mov32i(20, (1.0f32 / hidden as f32).to_bits()), 1);
    k.param(21, ptrs.len() + 2, 5);
    k.ins(ffma(23, 23, 20, 21), 6);
    k.prod(mufu(23, 23, Mufu::Rsq), 0, 1);
    for j in 0..stripes {
        let x = 32 + 4 * j;
        for a in 0..4 {
            k.ins_wait(
                fmul(x + a, x + a, 23),
                1,
                if j == 0 && a == 0 {
                    1 | if fused { 32 } else { 0 }
                } else {
                    0
                },
            );
        }
        for a in 0..4 {
            k.ins(
                fmul(x + a, x + a, gamma + 4 * j + a),
                if a == 3 { 5 } else { 1 },
            );
        }
        k.store(save128(12, x, i32::from(j) * 4096), NO_SB, 0, 1);
    }
    k.finish()
}

fn norm(fused: bool) -> Image {
    let (name, ptrs) = if fused {
        (
            "residual_add_rmsnorm_f32",
            &["x", "residual", "gamma", "sum_out", "norm_out"][..],
        )
    } else {
        ("rmsnorm_f32", &["x", "gamma", "out"][..])
    };
    let np = ptrs.len();
    let mut params: Vec<_> = ptrs.iter().map(|&s| P::ptr(s)).collect();
    params.extend([P::u32("rows"), P::u32("hidden"), P::f32("eps")]);
    // Both vector paths fit in R0..R95.
    let mut k = Kernel::new(name, params, 96);
    k.m.max_threads_per_block = NORM_THREADS;
    k.m.static_shared_bytes = 16;
    k.m.named_barriers = 1;

    // Prologue: bounds check and row pointer setup.
    k.prod(s2r(4, Special::CtaidX), 0, 1);
    k.param(5, np, 1); // rows
    k.param(7, np + 1, 1); // hidden
    k.ins(mov32i(6, 4), 4);
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 5), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Eq, 7, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(imad_wide(2, 4, 7, RZ), 5); // R2:R3 = row * hidden
    k.row_ptr(8, 0, 1); // x row
    k.param(10, if fused { 2 } else { 1 }, 1); // gamma
    k.row_ptr(12, np - 1, 1); // out / norm_out row
    if fused {
        k.row_ptr(14, 1, 1); // residual row
        k.row_ptr(16, 3, 1); // sum_out row
    }
    k.prod(s2r(4, Special::TidX), 0, 1); // R4 = tid (SB0)

    // Both vector paths require aligned float4s. Select the width after checking alignment.
    k.ins(mov32i(22, 4096), 1);
    k.ins(mov32i(20, 15), 1);
    k.ins(mov32i(21, 3), 1);
    k.ins(lop3(18, 8, 10, 12, 0xfe), 4); // x | gamma | out
    if fused {
        k.ins(lop3(18, 18, 14, 16, 0xfe), 4); // | res | sum_out
    }
    k.ins(lop3(18, 18, 20, RZ, 0xc0), 1); // ptrs & 15
    k.ins(lop3(19, 7, 21, RZ, 0xc0), 4); // hidden & 3
    k.ins(lop3(18, 18, 19, RZ, 0xfe), 4);
    k.ins(isetp_u32(0, Compare::Ne, 18, RZ), 13);
    let br_slow_align = k.branch_fwd(0, false);
    k.ins(isetp_u32(0, Compare::Gt, 7, 22), 13);
    let br_wide = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: hidden <= 4096, hidden % 4 == 0, 16-byte aligned pointers.
    // 128-bit vectorized LDG/STG + register-cached x/sum + overlapped gamma load.
    // =========================================================================
    k.ins(mov32i(19, 16), 1); // sizeof(float4)
    k.ins(mov32i(20, 2), 4);
    k.ins(shf_r_hi(5, RZ, 20, 7), 1); // R5 = num_vecs = hidden >> 2
                                      // Offset all base pointers by tid * 16 (wait SB0 for R4 = tid).
    k.ins_wait(imad_wide(8, 4, 19, 8), 1, 1 << 0);
    k.ins(imad_wide(10, 4, 19, 10), 1);
    k.ins(imad_wide(12, 4, 19, 12), 1);
    if fused {
        k.ins(imad_wide(14, 4, 19, 14), 1);
        k.ins(imad_wide(16, 4, 19, 16), 1);
    }
    // 4 parallel sum-of-squares accumulators to hide FFMA 4-cycle latency.
    k.ins(mov(23, RZ), 1);
    k.ins(mov(24, RZ), 1);
    k.ins(mov(25, RZ), 1);
    k.ins(mov(26, RZ), 1);

    // Compute group A (k = 0..4) vector indices & predicates P0..P3.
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

    // Pass 1 Group A: issue 4x LDG.E.128 for x (and res if fused) on SB0..SB3.
    for j in 0..4u8 {
        let off = (j as i32) * 0x800;
        k.prod(load128(32 + j * 4, 8, off).pred(j, false), j, 1);
    }
    if fused {
        for j in 0..4u8 {
            let off = (j as i32) * 0x800;
            k.prod(load128(64 + j * 4, 14, off).pred(j, false), j, 1);
        }
    }
    for j in 0..4u8 {
        let xr = 32 + j * 4;
        let rr = 64 + j * 4;
        let off = (j as i32) * 0x800;
        let wait = 1 << j;
        if fused {
            for m in 0..4u8 {
                let w = if m == 0 { wait } else { 0 };
                k.ins_wait(
                    fadd(xr + m, xr + m, rr + m).pred(j, false),
                    if m == 3 { 6 } else { 1 },
                    w,
                );
            }
            // Use read_sb = 3 so operand collection finishes before Pass 2 overwrites xr.
            k.store(save128(16, xr, off).pred(j, false), 3, 0, 1);
            for m in 0..4u8 {
                k.ins(
                    ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                    if m == 3 { 2 } else { 1 },
                );
            }
        } else {
            for m in 0..4u8 {
                let w = if m == 0 { wait } else { 0 };
                k.ins_wait(
                    ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                    if m == 3 { 2 } else { 1 },
                    w,
                );
            }
        }
    }

    // Pass 1 Group B (k = 4..8): advance indices by +512 and update P0..P3.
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
    if fused {
        for j in 0..4u8 {
            let off = ((4 + j) as i32) * 0x800;
            k.prod(load128(80 + j * 4, 14, off).pred(j, false), j, 1);
        }
    }
    for j in 0..4u8 {
        let xr = 48 + j * 4;
        let rr = 80 + j * 4;
        let off = ((4 + j) as i32) * 0x800;
        let wait = 1 << j;
        if fused {
            for m in 0..4u8 {
                let w = if m == 0 { wait } else { 0 };
                k.ins_wait(
                    fadd(xr + m, xr + m, rr + m).pred(j, false),
                    if m == 3 { 6 } else { 1 },
                    w,
                );
            }
            k.store(save128(16, xr, off).pred(j, false), 3, 0, 1);
            for m in 0..4u8 {
                k.ins(
                    ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                    if m == 3 { 2 } else { 1 },
                );
            }
        } else {
            for m in 0..4u8 {
                let w = if m == 0 { wait } else { 0 };
                k.ins_wait(
                    ffma(23 + m, xr + m, xr + m, 23 + m).pred(j, false),
                    if m == 3 { 2 } else { 1 },
                    w,
                );
            }
        }
    }

    // Overlap gamma[4..8] loads (SB4) and gamma[0..4] loads (SB5) with block reduction!
    for j in 0..4u8 {
        let off = ((4 + j) as i32) * 0x800;
        k.prod(load128(80 + j * 4, 10, off).pred(j, false), 4, 1);
    }
    // Restore P0..P3 for group A (k = 0..4) before launching gamma[0..4] on SB5.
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

    // Merge 4 local accumulators -> R23, then block reduce to inv_rms in R23 (SB0).
    k.ins(fadd(23, 23, 24), 1);
    k.ins(fadd(25, 25, 26), 5);
    k.ins(fadd(23, 23, 25), 6); // FP32 -> SHFL needs 6 cycles
    emit_block_reduce_inv_rms(&mut k, np + 2);

    // Pass 2 Group A (k = 0..4): P0..P3 already valid; wait inv_rms (SB0) + gamma[0..4] (SB5).
    for j in 0..4u8 {
        let xr = 32 + j * 4;
        let gr = 64 + j * 4;
        let off = (j as i32) * 0x800;
        let wait = if j == 0 {
            (1 << 0) | (1 << 5) | if fused { 1 << 3 } else { 0 }
        } else {
            0
        };
        for m in 0..4u8 {
            let w = if m == 0 { wait } else { 0 };
            // Reuse R23 (slot 1 = Rb) across the 4 elements.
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

    // Pass 2 Group B (k = 4..8): restore P0..P3 and wait gamma[4..8] (SB4).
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

    k.patch_branch(br_wide);
    k.ins(mov32i(22, 8192), 1);
    k.ins(mov32i(20, 511), 5);
    k.ins(lop3(18, 7, 20, RZ, 0xc0), 4);
    k.ins(isetp_u32(0, Compare::Ne, 18, RZ), 13);
    let br_partial = k.branch_fwd(0, false);
    k.ins(isetp_u32(0, Compare::Gt, 7, 22), 13);
    let br_slow_large = k.branch_fwd(0, false);

    k.ins(mov32i(19, 16), 5);
    for base in [8, 10, 12, 14, 16].into_iter().take(np) {
        k.ins_wait(
            imad_wide(base, 4, 19, base),
            1,
            if base == 8 { 1 } else { 0 },
        );
    }
    for acc in 23..27 {
        k.ins(mov(acc, RZ), 1);
    }
    k.ins(mov32i(22, 5120), 5);
    k.ins(isetp_u32(0, Compare::Ne, 7, 22), 13);
    let br_general = k.branch_fwd(0, false);
    emit_wide_norm(&mut k, fused, np + 2, true);
    k.patch_branch(br_general);
    emit_wide_norm(&mut k, fused, np + 2, false);

    // =========================================================================
    // FALLBACK PATH: unaligned pointers or widths unsupported by either vector path.
    // Optimized stalls, overlapped loads, no NOP barriers.
    // =========================================================================
    k.patch_branch(br_partial);
    k.patch_branch(br_slow_align);
    k.patch_branch(br_slow_large);

    k.ins(mov32i(22, NORM_THREADS), 1);
    k.ins(mov(23, RZ), 1);

    for pass in 0..2 {
        k.ins_wait(mov(19, 4), 1, if pass == 0 { 1 << 0 } else { 0 }); // column = tid
        k.ins(mov(18, 7), 5); // remaining (MOV -> ISETP needs 5 cycles)
        let tile = k.mark();
        let base = if fused && pass == 1 { 16 } else { 8 };
        k.ins(isetp_u32(0, Compare::Lt, 4, 18), 1);
        k.ins(imad_wide(20, 19, 6, base), 6); // IMAD.WIDE -> LDG needs 6 cycles
        if pass == 0 {
            if fused {
                k.ins(imad_wide(30, 19, 6, 14), 1);
                k.prod_wait(load32(24, 20).pred(0, false), 0, 1 << 2, 5);
                k.prod(load32(25, 30).pred(0, false), 1, 1);
                k.ins(imad_wide(20, 19, 6, 16), 1);
                k.ins_wait(fadd(24, 24, 25).pred(0, false), 6, (1 << 0) | (1 << 1));
                k.store(save32(20, 24).pred(0, false), 2, 0, 1);
                k.ins(ffma(23, 24, 24, 23).pred(0, false), 1);
            } else {
                k.prod(load32(24, 20).pred(0, false), 0, 1);
                k.ins_wait(ffma(23, 24, 24, 23).pred(0, false), 1, 1 << 0);
            }
        } else {
            k.ins(imad_wide(30, 19, 6, 10), 1);
            k.prod_wait(load32(24, 20).pred(0, false), 0, 1 << 2, 5);
            k.prod(load32(25, 30).pred(0, false), 1, 1);
            k.ins(imad_wide(20, 19, 6, 12), 1);
            k.ins_wait(fmul(24, 24, 23).pred(0, false), 5, 1 << 0);
            k.ins_wait(fmul(24, 24, 25).pred(0, false), 6, 1 << 1);
            k.store(save32(20, 24).pred(0, false), 2, 0, 1);
        }
        k.ins(isetp_u32(1, Compare::Gt, 18, 22), 1);
        k.ins(iadd_imm(18, 18, -(NORM_THREADS as i32)), 1);
        k.ins(iadd_imm(19, 19, NORM_THREADS as i32), 11);
        k.loop_if(1, tile);
        if pass == 0 {
            emit_block_reduce_inv_rms(&mut k, np + 2);
            // Ensure inv_rms (SB0) is ready before Pass 2 loop begins.
            k.ins_wait(mov(23, 23), 5, (1 << 0) | if fused { 1 << 2 } else { 0 });
        }
    }
    k.finish()
}

/// `(gate, up, out, n)`. Launch a conventional 1-D grid covering `n`.
pub fn build_swiglu_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "swiglu_f32",
        vec![P::ptr("gate"), P::ptr("up"), P::ptr("out"), P::u32("n")],
        32,
    );
    k.prod(s2r(2, Special::CtaidX), 0, 1);
    k.ins(s2r(3, Special::NtidX), 1); // lowered to MOV c[0x0][0]
    k.prod(s2r(4, Special::TidX), 1, 1);
    k.ins(mov(5, RZ), 1); // 6+ cycles before imad_wide reads R4:R5
    k.param(7, 3, 1); // n
    k.param(8, 0, 1); // gate
    k.param(10, 1, 1); // up
    k.param(12, 2, 1); // out
    k.ins_wait(imad_wide(4, 2, 3, 4), 5, (1 << 0) | (1 << 1)); // R4:R5 = gid
    k.ins(isetp_u32(0, Compare::Ne, 5, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    // Check fast path: (n & 3) == 0 && ((gate | up | out) & 15) == 0
    k.ins(mov32i(14, 15), 1);
    k.ins(mov32i(15, 3), 1);
    k.ins(lop3(2, 8, 10, 12, 0xfe), 5);
    k.ins(lop3(2, 2, 14, RZ, 0xc0), 1);
    k.ins(lop3(3, 7, 15, RZ, 0xc0), 5);
    k.ins(lop3(2, 2, 3, RZ, 0xfe), 5);
    k.ins(isetp_u32(0, Compare::Ne, 2, RZ), 13);
    let br_slow = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: 128-bit vectorized (4 elements per thread, overlapped MUFU).
    // =========================================================================
    k.ins(mov32i(2, 2), 5);
    k.ins(shf_r_hi(3, RZ, 2, 7), 5); // num_vecs = n >> 2
    k.ins(isetp_u32(0, Compare::Ge, 4, 3), 13);
    k.ins(exit().pred(0, false), 5);

    k.ins(mov32i(6, 16), 5);
    k.ins(imad_wide(8, 4, 6, 8), 1);
    k.ins(imad_wide(10, 4, 6, 10), 1);
    k.ins(imad_wide(12, 4, 6, 12), 5);

    // Overlap gate[0..3] (SB0) and up[0..3] (SB1) 128-bit loads.
    k.prod(load128(16, 8, 0), 0, 1);
    k.prod(load128(20, 10, 0), 1, 1);
    // Prepare constants while loads are in flight.
    k.ins(mov32i(14, 0x7fff_ffff), 1);
    k.ins(mov32i(24, (-std::f32::consts::LOG2_E).to_bits()), 1);
    k.ins(mov32i(25, 1f32.to_bits()), 1);

    // Wait gate (SB0), compute sign predicates P0..P3 and -abs(g)*log2(e).
    for i in 0..4u8 {
        k.ins_wait(
            isetp_u32(i, Compare::Gt, 16 + i, 14),
            1,
            if i == 0 { 1 << 0 } else { 0 },
        );
    }
    for i in 0..4u8 {
        k.ins_reuse(
            lop3(26 + i, 16 + i, 14, RZ, 0xc0),
            if i == 3 { 2 } else { 1 },
            0,
            if i < 3 { 0b010 } else { 0 },
        );
    }
    for i in 0..4u8 {
        k.ins_reuse(
            fmul(26 + i, 26 + i, 24),
            if i == 3 { 3 } else { 1 },
            0,
            if i < 3 { 0b010 } else { 0 },
        );
    }
    // 4x overlapped MUFU.EX2 on SB2..SB5.
    for i in 0..4u8 {
        k.prod(mufu(26 + i, 26 + i, Mufu::Ex2), 2 + i, 1);
    }
    // Multiply negative gates by e, and compute 1 + e.
    for i in 0..4u8 {
        k.ins_wait(fmul(16 + i, 16 + i, 26 + i).pred(i, false), 1, 1 << (2 + i));
    }
    for i in 0..4u8 {
        k.ins_reuse(
            fadd(26 + i, 26 + i, 25),
            if i == 3 { 3 } else { 1 },
            0,
            if i < 3 { 0b010 } else { 0 },
        );
    }
    // 4x overlapped MUFU.RCP on SB2..SB5.
    for i in 0..4u8 {
        k.prod(mufu(26 + i, 26 + i, Mufu::Rcp), 2 + i, 1);
    }
    for i in 0..4u8 {
        k.ins_wait(
            fmul(16 + i, 16 + i, 26 + i),
            if i == 3 { 2 } else { 1 },
            1 << (2 + i),
        );
    }
    // Multiply by up[0..3] (wait SB1) and store 128-bit result.
    for i in 0..4u8 {
        k.ins_wait(
            fmul(16 + i, 16 + i, 20 + i),
            if i == 3 { 6 } else { 1 },
            if i == 0 { 1 << 1 } else { 0 },
        );
    }
    k.store(save128(12, 16, 0), NO_SB, 0, 1);
    k.ins(exit(), 5);

    // =========================================================================
    // FALLBACK PATH: scalar 1 element/thread, overlapped loads, minimal stalls.
    // =========================================================================
    k.patch_branch(br_slow);
    k.ins(isetp_u32(0, Compare::Ge, 4, 7), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(mov32i(6, 4), 5);
    k.ins(imad_wide(8, 4, 6, 8), 1);
    k.ins(imad_wide(10, 4, 6, 10), 1);
    k.ins(imad_wide(12, 4, 6, 12), 5);
    k.prod(load32(2, 8), 0, 1);
    k.prod(load32(3, 10), 1, 1);
    k.ins(mov32i(14, 0x7fff_ffff), 1);
    k.ins(mov32i(16, (-std::f32::consts::LOG2_E).to_bits()), 1);
    k.ins(mov32i(17, 1f32.to_bits()), 1);
    k.ins_wait(isetp_u32(0, Compare::Gt, 2, 14), 1, 1 << 0);
    k.ins(lop3(15, 2, 14, RZ, 0xc0), 5);
    k.ins(fmul(15, 15, 16), 6);
    k.prod(mufu(15, 15, Mufu::Ex2), 0, 1);
    k.ins_wait(fmul(2, 2, 15).pred(0, false), 1, 1 << 0);
    k.ins(fadd(15, 15, 17), 6);
    k.prod(mufu(15, 15, Mufu::Rcp), 0, 1);
    k.ins_wait(fmul(2, 2, 15), 5, 1 << 0);
    k.ins_wait(fmul(2, 2, 3), 6, 1 << 1);
    k.store(save32(12, 2), NO_SB, 0, 1);
    k.finish()
}

/// Shared RoPE kernel body (128-bit vectorized fast path + scalar fallback).
/// Expects:
/// - `R4` = `tid.x` (in flight on SB0)
/// - `R6` = `4` (`sizeof(f32)`)
/// - `R7` = `half = head_dim >> 1`
/// - `R8:R9` = `x_row`, `R10:R11` = `out_row`, `R12:R13` = `cos_row`, `R14:R15` = `sin_row`
/// - `R16` = `ntid.x`
fn emit_rope_body(k: &mut Kernel) {
    // Fast path eligibility: (half & 3) == 0 && ((x_row | out_row | cos | sin) & 15) == 0.
    k.ins(mov32i(18, 15), 1);
    k.ins(mov32i(19, 3), 1);
    k.ins(lop3(20, 8, 10, 12, 0xfe), 4);
    k.ins(lop3(20, 20, 14, RZ, 0xfe), 4);
    k.ins(lop3(20, 20, 18, RZ, 0xc0), 1);
    k.ins(lop3(21, 7, 19, RZ, 0xc0), 4);
    k.ins(lop3(20, 20, 21, RZ, 0xfe), 4);
    k.ins(isetp_u32(0, Compare::Ne, 20, RZ), 13);
    let br_slow = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: 128-bit vectorized (4 pairs per thread, 4-way overlapped LDG).
    // =========================================================================
    k.ins(mov32i(18, 2), 5);
    k.ins(shf_r_hi(19, RZ, 18, 7), 5); // R19 = num_vecs = half >> 2
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 19), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins(mov32i(6, 16), 5); // sizeof(float4)

    let vec_loop = k.mark();
    k.ins(iadd3(17, 4, 19, RZ), 5); // vec_idx + num_vecs
    k.ins(imad_wide(20, 4, 6, 8), 1); // x_lo_ptr
    k.ins(imad_wide(22, 17, 6, 8), 1); // x_hi_ptr
    k.ins(imad_wide(24, 4, 6, 12), 1); // cos_ptr
    k.ins(imad_wide(26, 4, 6, 14), 5); // sin_ptr

    // 4x overlapped 128-bit loads on SB0..SB3.
    k.prod(load128(32, 20, 0), 0, 1); // x0[0..3]
    k.prod(load128(36, 22, 0), 1, 1); // x1[0..3]
    k.prod(load128(40, 24, 0), 2, 1); // cos[0..3]
    k.prod(load128(44, 26, 0), 3, 1); // sin[0..3]

    // Overlap output address calculation with loads!
    k.ins_wait(imad_wide(28, 4, 6, 10), 1, 1 << 4); // out_lo_ptr
    k.ins_wait(imad_wide(30, 17, 6, 10), 1, 1 << 5); // out_hi_ptr

    // Prior store operands are released by the address waits above.
    for i in 0..4u8 {
        let w = if i == 0 {
            (1 << 1) | (1 << 3)
        } else {
            0
        };
        k.ins_wait(fmul(48 + i, 36 + i, 44 + i), 1, w); // x1 * sin
    }
    for i in 0..4u8 {
        let w = if i == 0 { 1 << 0 } else { 0 };
        k.ins_wait(fmul(52 + i, 32 + i, 44 + i), 1, w); // x0 * sin
    }
    for i in 0..4u8 {
        let w = if i == 0 { 1 << 2 } else { 0 };
        k.ins_wait(ffma_neg_c(48 + i, 32 + i, 40 + i, 48 + i), 1, w); // x0*cos - x1*sin
    }
    for i in 0..4u8 {
        k.ins(
            ffma(52 + i, 36 + i, 40 + i, 52 + i),
            if i == 3 { 6 } else { 1 },
        ); // x1*cos + x0*sin
    }

    k.store(save128(28, 48, 0), 4, 0, 1);
    k.store(save128(30, 52, 0), 5, 0, 1);
    k.ins(iadd3(4, 4, 16, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 19), 13);
    k.loop_if(0, vec_loop);
    k.ins(exit(), 5);

    // =========================================================================
    // FALLBACK PATH: scalar 1 pair/iter, 4-way overlapped loads, minimal stalls.
    // =========================================================================
    k.patch_branch(br_slow);
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 7), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);

    let pair = k.mark();
    k.ins(iadd3(17, 4, 7, RZ), 5);
    k.ins(imad_wide(20, 4, 6, 8), 1);
    k.ins(imad_wide(22, 17, 6, 8), 1);
    k.ins(imad_wide(24, 4, 6, 12), 1);
    k.ins(imad_wide(26, 4, 6, 14), 5);

    k.prod(load32(32, 20), 0, 1); // x0
    k.prod(load32(33, 22), 1, 1); // x1
    k.prod(load32(34, 24), 2, 1); // cos
    k.prod(load32(35, 26), 3, 1); // sin

    k.ins_wait(imad_wide(28, 4, 6, 10), 1, 1 << 4); // out0_ptr
    k.ins_wait(imad_wide(30, 17, 6, 10), 1, 1 << 5); // out1_ptr

    k.ins_wait(fmul(36, 33, 35), 1, (1 << 1) | (1 << 3));
    k.ins_wait(fmul(37, 32, 35), 5, 1 << 0);
    k.ins_wait(ffma_neg_c(36, 32, 34, 36), 1, 1 << 2);
    k.ins(ffma(37, 33, 34, 37), 6);

    k.store(save32(28, 36), 4, 0, 1);
    k.store(save32(30, 37), 5, 0, 1);
    k.ins(iadd3(4, 4, 16, RZ), 5);
    k.ins(isetp_u32(0, Compare::Lt, 4, 7), 13);
    k.loop_if(0, pair);
}

/// `(x, cos_table, sin_table, out, num_heads, head_dim)`. Launch one
/// 1-D block per head. `head_dim` is even; the two tables each contain
/// `head_dim/2` floats for the selected position, shared by all heads.
pub fn build_rope_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "rope_f32",
        vec![
            P::ptr("x"),
            P::ptr("cos_table"),
            P::ptr("sin_table"),
            P::ptr("out"),
            P::u32("num_heads"),
            P::u32("head_dim"),
        ],
        60,
    );
    k.prod(s2r(4, Special::CtaidX), 0, 1);
    k.param(5, 4, 1); // num_heads
    k.param(7, 5, 1); // head_dim
    k.ins(mov32i(6, 4), 4);
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 5), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);

    k.ins(imad_wide(2, 4, 7, RZ), 5); // R2:R3 = head * head_dim
    k.row_ptr(8, 0, 1); // x_row
    k.row_ptr(10, 3, 1); // out_row
    k.param(12, 1, 1); // cos_table
    k.param(14, 2, 1); // sin_table
    k.ins(mov32i(5, 1), 1);
    k.prod(s2r(4, Special::TidX), 0, 1); // R4 = tid (SB0)
    k.ins(s2r(16, Special::NtidX), 1); // R16 = ntid (cbank)
    k.ins(shf_r_hi(7, RZ, 5, 7), 4); // R7 = half = head_dim >> 1
    emit_rope_body(&mut k);
    k.finish()
}

/// `(x, cos_table, sin_table, out, pos_dev, num_heads, head_dim)`.
/// CUDA Graph-compatible RoPE that reads `pos = *pos_dev` (`u32`) on device
/// and indexes `cos_table` / `sin_table` at `pos * (head_dim / 2)`.
/// Launch `[num_heads, 1, 1]` blocks of `[block_x, 1, 1]`.
pub fn build_rope_f32_devpos_cubin() -> Image {
    let mut k = Kernel::new(
        "rope_f32_devpos",
        vec![
            P::ptr("x"),
            P::ptr("cos_table"),
            P::ptr("sin_table"),
            P::ptr("out"),
            P::ptr("pos_dev"),
            P::u32("num_heads"),
            P::u32("head_dim"),
        ],
        60,
    );
    k.prod(s2r(4, Special::CtaidX), 0, 1); // R4 = head (SB0)
    k.param(18, 4, 1); // R18:R19 = pos_dev_ptr
    k.param(5, 5, 1); // R5 = num_heads
    k.param(7, 6, 1); // R7 = head_dim
    k.ins(mov32i(6, 4), 4); // R6 = 4
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 5), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);

    // Load *pos_dev on SB1 early to overlap with x/out pointer setup.
    k.prod(load32(20, 18), 1, 1);
    k.ins(imad_wide(2, 4, 7, RZ), 5); // R2:R3 = head * head_dim
    k.row_ptr(8, 0, 1); // x_row
    k.row_ptr(10, 3, 1); // out_row
    k.ins(mov32i(5, 1), 1);
    k.prod(s2r(4, Special::TidX), 0, 1); // R4 = tid (SB0)
    k.ins(s2r(16, Special::NtidX), 1); // R16 = ntid
    k.ins(shf_r_hi(7, RZ, 5, 7), 5); // R7 = half = head_dim >> 1
    k.ins_wait(imad_wide(2, 20, 7, RZ), 5, 1 << 1); // R2:R3 = pos * half
    k.row_ptr(12, 1, 1); // cos_row = cos_table + pos * half * 4
    k.row_ptr(14, 2, 4); // sin_row = sin_table + pos * half * 4
    emit_rope_body(&mut k);
    k.finish()
}

/// `(x, cos_table, sin_table, out, start_pos, num_tokens, num_heads, head_dim)`.
/// Multi-token batched RoPE for speculative decoding / MTP verification.
/// Launch Grid `[num_heads, num_tokens, 1]` (`ctaid.x = head`, `ctaid.y = token_idx`).
/// `x` and `out` have contiguous layout `[num_tokens, num_heads, head_dim]`.
pub fn build_rope_f32_batch_cubin() -> Image {
    let mut k = Kernel::new(
        "rope_f32_batch",
        vec![
            P::ptr("x"),
            P::ptr("cos_table"),
            P::ptr("sin_table"),
            P::ptr("out"),
            P::u32("start_pos"),
            P::u32("num_tokens"),
            P::u32("num_heads"),
            P::u32("head_dim"),
        ],
        60,
    );
    k.prod(s2r(4, Special::CtaidX), 0, 1); // R4 = head (SB0)
    k.prod(s2r(18, Special::CtaidY), 1, 1); // R18 = token_idx (SB1)
    k.param(5, 6, 1); // R5 = num_heads
    k.param(19, 5, 1); // R19 = num_tokens
    k.param(7, 7, 1); // R7 = head_dim
    k.param(20, 4, 1); // R20 = start_pos
    k.ins(mov32i(6, 4), 4); // R6 = 4
    k.ins_wait(isetp_u32(0, Compare::Ge, 4, 5), 13, 1 << 0);
    k.ins(exit().pred(0, false), 5);
    k.ins_wait(isetp_u32(0, Compare::Ge, 18, 19), 13, 1 << 1);
    k.ins(exit().pred(0, false), 5);

    k.ins(imad(21, 18, 5, 4), 5); // R21 = token_idx * num_heads + head
    k.ins(iadd3(20, 20, 18, RZ), 1); // R20 = pos = start_pos + token_idx
    k.ins(imad_wide(2, 21, 7, RZ), 5); // R2:R3 = (token_idx * num_heads + head) * head_dim
    k.row_ptr(8, 0, 1); // x_row
    k.row_ptr(10, 3, 1); // out_row
    k.ins(mov32i(5, 1), 1);
    k.prod(s2r(4, Special::TidX), 0, 1); // R4 = tid (SB0)
    k.ins(s2r(16, Special::NtidX), 1); // R16 = ntid
    k.ins(shf_r_hi(7, RZ, 5, 7), 5); // R7 = half = head_dim >> 1
    k.ins(imad_wide(2, 20, 7, RZ), 5); // R2:R3 = pos * half
    k.row_ptr(12, 1, 1); // cos_row = cos_table + pos * half * 4
    k.row_ptr(14, 2, 4); // sin_row = sin_table + pos * half * 4
    emit_rope_body(&mut k);
    k.finish()
}

/// `(table, token_id_dev, out, hidden_size)`.
/// CUDA Graph-compatible embedding lookup reading `token_id = *token_id_dev` (`u32`)
/// on device and copying `table[token_id * hidden_size .. (token_id + 1) * hidden_size]`
/// to `out` with 128-bit vectorized `LDG.E.128`/`STG.E.128` + tail/unaligned fallback.
/// Supports any 1-D grid/block configuration via grid-stride loop.
pub fn build_embed_lookup_devid_f32_cubin() -> Image {
    let mut k = Kernel::new(
        "embed_lookup_devid_f32",
        vec![
            P::ptr("table"),
            P::ptr("token_id_dev"),
            P::ptr("out"),
            P::u32("hidden_size"),
        ],
        36,
    );
    k.param(14, 1, 1); // R14:R15 = token_id_dev_ptr
    k.param(7, 3, 1); // R7 = hidden_size
    k.prod(s2r(2, Special::CtaidX), 0, 1); // R2 = ctaid.x (SB0)
    k.ins(s2r(3, Special::NtidX), 1); // R3 = ntid.x
    k.prod(s2r(4, Special::TidX), 1, 1); // R4 = tid.x (SB1)
    k.ins(mov_cbank(16, 0x0c), 1); // R16 = nctaid.x
    k.ins(isetp_u32(0, Compare::Eq, 7, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    // Load *token_id_dev on SB2 while computing gid and grid stride.
    k.prod(load32(18, 14), 2, 1);
    k.ins(mov(5, RZ), 1); // R5 = 0 for imad_wide
    k.ins(mov32i(6, 4), 1); // R6 = 4
    k.ins(imad_wide(16, 16, 3, RZ), 5);
    // At most u32::MAX elements exist. A larger stride needs only one copy.
    k.ins(isetp_u32(0, Compare::Ne, 17, RZ), 12);
    k.ins(mov32i(16, u32::MAX).pred(0, false), 1);
    k.param(10, 2, 1); // R10:R11 = out_ptr
    k.ins_wait(imad_wide(4, 2, 3, 4), 5, (1 << 0) | (1 << 1)); // R4:R5 = gid
    k.ins(isetp_u32(0, Compare::Ne, 5, RZ), 13);
    k.ins(exit().pred(0, false), 5);

    // Compute 64-bit src_row = table + (token_id * hidden_size) * 4.
    k.ins_wait(imad_wide(2, 18, 7, RZ), 5, 1 << 2); // R2:R3 = token_id * hidden_size
    k.row_ptr(8, 0, 4); // R8:R9 = src_row

    // Check 16-byte alignment of src_row and out_ptr.
    k.ins(mov32i(19, 15), 1);
    k.ins(lop3(20, 8, 10, RZ, 0xfe), 4); // src_row | out_ptr
    k.ins(lop3(20, 20, 19, RZ, 0xc0), 4); // (src_row | out_ptr) & 15
    k.ins(isetp_u32(0, Compare::Ne, 20, RZ), 13);
    let br_unaligned = k.branch_fwd(0, false);

    // =========================================================================
    // FAST PATH: 16-byte aligned pointers, 128-bit vectorized copy + tail.
    // =========================================================================
    k.ins(mov32i(19, 2), 5);
    k.ins(shf_r_hi(19, RZ, 19, 7), 5); // R19 = num_vecs = hidden_size >> 2
    k.ins(mov(20, 4), 1); // R20 = vec_idx = gid
    k.ins(mov32i(21, 16), 4); // R21 = 16 (sizeof(float4))
    k.ins(isetp_u32(0, Compare::Ge, 20, 19), 13);
    let br_tail = k.branch_fwd(0, false);

    let vec_loop = k.mark();
    k.ins(imad_wide(22, 20, 21, 8), 1); // src_vec_ptr
    k.ins_wait(imad_wide(28, 20, 21, 10), 5, 1 << 1); // out_vec_ptr (src_vec_ptr ready in 1+5=6 cycles)
    k.prod(load128(24, 22, 0), 0, 1);
    k.store(save128(28, 24, 0), 1, 1 << 0, 1); // wait LDG (SB0), read_sb = SB1
    k.ins(iadd3(20, 20, 16, RZ), 5); // vec_idx += stride
    k.ins(isetp_u32(0, Compare::Lt, 20, 16), 13);
    let br_vec_wrap = k.branch_fwd(0, false);
    k.ins(isetp_u32(0, Compare::Lt, 20, 19), 13);
    k.loop_if(0, vec_loop);

    // Tail handling when hidden_size % 4 != 0 (0..3 remaining f32 elements).
    k.patch_branch(br_tail);
    k.patch_branch(br_vec_wrap);
    k.ins(mov32i(21, 3), 5);
    k.ins(lop3(21, 7, 21, RZ, 0xc0), 5); // hidden_size & 3
    k.ins(isetp_u32(0, Compare::Ge, 4, 21), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(imad(20, 19, 6, 4), 5); // gid < tail, so the addition fits
    let br_scalar_tail = k.branch_fwd(7, false);

    // =========================================================================
    // FALLBACK PATH: unaligned pointers or tail elements (32-bit scalar copy).
    // =========================================================================
    k.patch_branch(br_unaligned);
    k.ins(mov(20, 4), 5); // R20 = elem_idx = gid
    k.ins(isetp_u32(0, Compare::Ge, 20, 7), 13);
    k.ins(exit().pred(0, false), 5);

    k.patch_branch(br_scalar_tail);
    let scalar_loop = k.mark();
    k.ins(imad_wide(22, 20, 6, 8), 1); // src_elem_ptr
    k.ins_wait(imad_wide(28, 20, 6, 10), 5, 1 << 1); // out_elem_ptr (src_elem_ptr ready in 1+5=6 cycles)
    k.prod(load32(24, 22), 0, 1);
    k.store(save32(28, 24), 1, 1 << 0, 1); // wait LDG (SB0), read_sb = SB1
    k.ins(iadd3(20, 20, 16, RZ), 5); // elem_idx += stride
    k.ins(isetp_u32(0, Compare::Lt, 20, 16), 13);
    k.ins(exit().pred(0, false), 5);
    k.ins(isetp_u32(0, Compare::Lt, 20, 7), 13);
    k.loop_if(0, scalar_loop);
    k.finish()
}

/// `(pos_dev)`. Ultra-lightweight single-thread device position increment
/// (`*pos_dev += 1`) for CUDA Graph step transitions.
pub fn build_pos_step_u32_cubin() -> Image {
    let mut k = Kernel::new("pos_step_u32", vec![P::ptr("pos_dev")], 10);
    k.prod(s2r(2, Special::CtaidX), 0, 1);
    k.prod(s2r(3, Special::TidX), 1, 1);
    k.param(4, 0, 4); // R4:R5 = pos_dev_ptr
    k.ins_wait(lop3(2, 2, 3, RZ, 0xfe), 5, (1 << 0) | (1 << 1)); // ctaid.x | tid.x
    k.ins(isetp_u32(0, Compare::Ne, 2, RZ), 13);
    k.ins(exit().pred(0, false), 5);
    k.prod(load32(6, 4), 0, 1);
    k.ins_wait(iadd_imm(6, 6, 1), 6, 1 << 0);
    k.store(save32(4, 6), NO_SB, 0, 1);
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_loops_wait_before_store_address_reuse_and_guard_stride() {
        let (_, rope) = build_rope_f32_cubin();
        for (address, wait) in [(imad_wide(28, 4, 6, 10), 4), (imad_wide(30, 17, 6, 10), 5)] {
            let ins = address.with_wait(1 << wait).with_stall(1).bytes();
            assert_eq!(rope.windows(16).filter(|w| *w == ins).count(), 2);
        }
        let (_, embed) = build_embed_lookup_devid_f32_cubin();
        for size in [21, 6] {
            let ins = imad_wide(28, 20, size, 10).with_wait(2).with_stall(5).bytes();
            assert!(embed.windows(16).any(|w| w == ins));
        }
        let stride_guard: Vec<_> = [
            imad_wide(16, 16, 3, RZ).with_stall(5),
            isetp_u32(0, Compare::Ne, 17, RZ).with_stall(12),
            mov32i(16, u32::MAX).pred(0, false).with_stall(1),
        ].into_iter().flat_map(Instruction::bytes).collect();
        assert!(embed.windows(stride_guard.len()).any(|w| w == stride_guard));
        let wrap = isetp_u32(0, Compare::Lt, 20, 16).with_stall(13).bytes();
        assert_eq!(embed.windows(16).filter(|w| *w == wrap).count(), 2);
    }

    #[test]
    fn manifests_and_elf_headers() {
        let cases: &[(&str, Image, &[(&str, u32)])] = &[
            (
                "rope_f32_devpos",
                build_rope_f32_devpos_cubin(),
                &[
                    ("x", 8),
                    ("cos_table", 8),
                    ("sin_table", 8),
                    ("out", 8),
                    ("pos_dev", 8),
                    ("num_heads", 4),
                    ("head_dim", 4),
                ],
            ),
            (
                "rope_f32_batch",
                build_rope_f32_batch_cubin(),
                &[
                    ("x", 8),
                    ("cos_table", 8),
                    ("sin_table", 8),
                    ("out", 8),
                    ("start_pos", 4),
                    ("num_tokens", 4),
                    ("num_heads", 4),
                    ("head_dim", 4),
                ],
            ),
            (
                "embed_lookup_devid_f32",
                build_embed_lookup_devid_f32_cubin(),
                &[
                    ("table", 8),
                    ("token_id_dev", 8),
                    ("out", 8),
                    ("hidden_size", 4),
                ],
            ),
            (
                "pos_step_u32",
                build_pos_step_u32_cubin(),
                &[("pos_dev", 8)],
            ),
        ];
        for (expected_name, (m, bin), expected_params) in cases {
            assert_eq!(m.name, *expected_name);
            assert!(bin.starts_with(b"\x7fELF"), "{} invalid ELF header", m.name);
            assert_eq!(m.params.len(), expected_params.len(), "{}", m.name);
            for (p, (pname, psize)) in m.params.iter().zip(expected_params.iter()) {
                assert_eq!(p.name, *pname, "{}", m.name);
                assert_eq!(p.size, *psize, "{}.{}", m.name, p.name);
            }
        }
    }
}
