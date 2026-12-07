//! A warp owns eight queries. Each of its four quad-pairs handles eight
//! columns, both for scores (32 keys) and for each 32-column panel of O.
use super::*;
use prefill::shared;

pub const HMMA_PREFILL_BR: u32 = 32;
pub const HMMA_PREFILL_THREADS: u32 = 128;

fn imm(mut i: Instruction, x: u32) -> Instruction {
    i.lo = (i.lo & 0xffff_f0ff) | 0x800 | u64::from(x) << 32;
    i
}
fn mad(d: u8, a: u8, k: u32, b: u8) -> Instruction {
    imm(imad(d, a, 0, b), k)
}
fn wide(d: u8, a: u8, k: u32, b: u8) -> Instruction {
    imm(imad_wide(d, a, 0, b), k)
}
fn mask(d: u8, a: u8, k: u32) -> Instruction {
    imm(lop3(d, a, 0, RZ, 0xc0), k)
}
fn shr(d: u8, a: u8, k: u32) -> Instruction {
    imm(shf_r_hi(d, RZ, 0, a), k)
}
fn offset(mut i: Instruction, n: u32) -> Instruction {
    i.lo |= u64::from(n) << 40;
    i
}

/// Native causal FP16 GQA prefill, FP32 output and natural-log LSE.
/// ABI: `q,k,v,out,lse` pointers then `hq,hkv,S,D` u32 and `scale` f32.
/// Head-major contiguous tensors; Q/K/V 16-byte aligned, O 8-byte aligned.
/// D=64 or 128, hq a positive multiple of hkv. Skip empty grids.
/// Launch `(ceil(S/32),hq,1)` blocks of `(128,1,1)`, no dynamic shared memory.
pub fn build_flash_attn_prefill_hmma_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let mut m = splitkv::manifest(
        "flash_attn_prefill_hmma",
        vec![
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
        248,
    );
    m.max_threads_per_block = HMMA_PREFILL_THREADS;
    // Q, a K/V union, then row-major half P.
    m.static_shared_bytes = 8192 * 2 + 2048;
    m.named_barriers = 1;
    let mut c = Code::default();
    splitkv::load_args(&mut c, &m, &[16, 18, 20, 22, 24, 28, 29, 5, 6, 7]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(2, Special::CtaidX));
    let mut y = s2r(3, Special::CtaidX);
    y.hi += 1 << 8;
    c.result(y);
    c.op(mov(14, RZ));
    c.op(mov(15, RZ));
    let group = c.0.len();
    c.op(iadd_imm(14, 14, 1));
    c.op(iadd3(15, 15, 29, RZ));
    c.op(isetp_u32(0, Compare::Lt, 15, 28));
    c.back(group);
    c.op(mov(4, RZ));
    c.op(mov(15, RZ));
    let scan = c.0.len();
    c.op(iadd3(15, 15, 14, RZ));
    c.op(isetp_u32(0, Compare::Le, 15, 3));
    c.op(nop());
    c.op(iadd_imm(4, 4, 1).pred(0, false));
    c.back(scan);
    c.op(mad(2, 2, 32, RZ));
    c.op(shr(1, 0, 5));
    c.op(mad(9, 0, 16, RZ));
    c.op(mov32i(14, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 14));
    let br = c.0.len();
    c.op(nop());
    body(&mut c, 64);
    c.branch_at(br, c.0.len(), 0);
    body(&mut c, 128);
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

// Cooperative strip-mined global loads into R32..47 on sb 5.
// Zero invalid rows, including V (zero probability times a stale nonfinite value isn't zero).
fn stage_ldg(c: &mut Code, d: u32, ptr: u8, origin: u8) {
    c.alu(iadd3(14, origin, 8, RZ), 6);
    for i in 0..d / 32 {
        for j in 0..4 {
            c.alu(mov(32 + 4 * i as u8 + j, RZ), 1);
        }
        // SM70 ISETP->predicated LDG needs >=12 cycles (also clears MOV R32..35 latency).
        c.alu(isetp_u32(0, Compare::Lt, 14, 5), 12);
        c.prod(
            offset(
                ldg(32 + 4 * i as u8, ptr, Width::B128, Scope::Gpu),
                i * 2048,
            )
            .pred(0, false),
            5,
            1,
        );
        if i + 1 < d / 32 {
            c.alu(iadd_imm(14, 14, (1024 / d) as i32), 6);
        }
    }
}

// Wait for R32..47 (sb 5), store to SMEM `plane`, and synchronize all warps.
fn stage_sts(c: &mut Code, d: u32, plane: u32) {
    c.wait(1 << 5, nop());
    for i in 0..d / 32 {
        c.issue(
            shared(false, 32 + 4 * i as u8, 9, plane + i * 2048, Width::B128),
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(2)
            },
        );
    }
    c.wait(1 << 1, bar_sync());
}

fn mma_sched(
    c: &mut Code,
    d: u8,
    a: u8,
    b: u8,
    row: bool,
    zero: bool,
    stall: u8,
    first_wait: u8,
    write_sb: u8,
) {
    for s in 0..4 {
        let r = d + 2 * s;
        let mut h = hmma884(s, r, a, b, if zero { RZ } else { r });
        if row {
            h.hi &= !0x400;
        }
        c.issue(
            h,
            ControlCode {
                stall,
                write_sb,
                wait_mask: if s == 0 { first_wait } else { 0 },
                reuse_or_mark: if s < 3 {
                    ReuseOrMark::Reuse(0b011)
                } else {
                    ReuseOrMark::Reuse(0)
                },
                ..ControlCode::default()
            },
        );
    }
}

fn body(c: &mut Code, d: u32) {
    let panels = (d / 32) as u8;
    for (ptr, head, stride) in [
        (16, 3, 2 * d),
        (18, 4, 2 * d),
        (20, 4, 2 * d),
        (22, 3, 4 * d),
        (24, 3, 4),
    ] {
        c.op(imad_wide(30, head, 5, RZ));
        c.op(wide(ptr, 30, stride, ptr));
        c.op(mad(ptr + 1, 31, stride, ptr + 1));
        if ptr == 16 {
            c.op(wide(ptr, 2, stride, ptr));
        }
        if ptr <= 20 {
            c.op(wide(ptr, 9, 1, ptr));
        }
    }
    c.op(shr(8, 0, (d / 8).trailing_zeros()));
    c.op(mask(14, 0, 16));
    c.op(shr(14, 14, 2));
    c.op(mask(15, 0, 3));
    c.op(iadd3(15, 15, 14, RZ));
    c.op(mad(10, 1, 8, 15)); // A fragment row
    c.op(mask(13, 0, 12));
    c.op(mad(13, 13, 2, RZ)); // quad-pair column
    c.op(iadd3(12, 13, 15, RZ)); // COL B fragment column
    c.op(mask(15, 0, 2));
    c.op(iadd3(13, 13, 15, RZ)); // C column
    c.op(mask(15, 0, 1));
    c.op(iadd3(15, 15, 14, RZ));
    c.op(mad(11, 1, 8, 15)); // C row
    c.op(mad(230, 11, 32, 13));
    c.op(mad(230, 230, 2, RZ)); // P store address
    c.op(mad(231, 10, 64, RZ)); // P load
    c.op(iadd3(11, 11, 2, RZ)); // absolute C row
    c.op(mad(10, 10, 2 * d, RZ));
    c.op(mad(12, 12, 2 * d, RZ)); // Q/K LDS
    c.op(mask(15, 0, 3));
    c.op(mask(14, 0, 12));
    c.op(mad(14, 14, 2, RZ));
    c.op(mask(27, 0, 16));
    c.op(shr(27, 27, 2));
    c.op(iadd3(14, 14, 27, RZ));
    c.op(mad(232, 15, d, 14));
    c.op(mad(232, 232, 2, RZ)); // ROW B fragment: V[k][col:col+4]
    stage_ldg(c, d, 16, 2);
    stage_sts(c, d, 0);
    for i in 0..d / 8 {
        c.prod(shared(true, 48 + 4 * i as u8, 10, 16 * i, Width::B128), 0, 1);
    }
    c.alu(mov(26, RZ), 6); // absolute key tile origin
    // Overlap K[0] global load with Q LDS and accumulator zeroing.
    stage_ldg(c, d, 18, 26);
    for i in 0..panels * 8 {
        c.alu(mov(176 + i, RZ), 1);
    }
    c.alu(mov32i(234, f32::NEG_INFINITY.to_bits()), 1);
    c.alu(mov32i(235, std::f32::consts::LOG2_E.to_bits()), 6);
    for i in 0..2 {
        c.alu(mov(216 + i, 234), 1);
        c.alu(mov(218 + i, RZ), 1);
    }
    c.wait(1 << 0, nop()); // ensure Q fragments are ready before tile 0 Q*K
    let tile = c.0.len();
    stage_sts(c, d, 8192);
    for i in 0..d / 8 {
        c.prod(
            shared(true, 112 + 4 * i as u8, 12, 8192 + 16 * i, Width::B128),
            0,
            1,
        );
    }
    c.wait(1 << 0, bar_sync()); // all K fragments captured before union overwritten
    // Overlap V[tile] global load (sb 5) with Q*K HMMA + scale + mask + softmax + P store.
    stage_ldg(c, d, 20, 26);
    let k_steps = (d / 4) as u8;
    for k in 0..k_steps {
        mma_sched(
            c,
            208,
            48 + 2 * k,
            112 + 2 * k,
            false,
            k == 0,
            2,
            0,
            if k + 1 == k_steps { 2 } else { 7 },
        );
    }
    // Scale first so masking remains exact even for negative or zero scale.
    for i in 0..8 {
        let stall = if i == 7 { 6 } else { 1 };
        let reuse = if i < 7 { 2 } else { 0 };
        if i == 0 {
            c.wait_alu_reuse(1 << 2, fmul(208, 208, 7), stall, reuse);
        } else {
            c.alu_reuse(fmul(208 + i, 208 + i, 7), stall, reuse);
        }
    }
    // Mask only the diagonal tile. All rows of any earlier tile are valid.
    c.alu(isetp_u32(0, Compare::Lt, 26, 2), 6);
    let skip = c.0.len();
    c.alu(nop(), 1);
    for i in 0..8u8 {
        c.alu(iadd_imm(14, 13, (i & 5).into()), 6);
        c.alu(iadd3(14, 14, 26, RZ), 1);
        c.alu(iadd_imm(15, 11, (i & 2).into()), 6);
        c.alu(isetp_u32(0, Compare::Gt, 14, 15), 12);
        c.alu(mov(208 + i, 234).pred(0, false), 1);
    }
    c.alu(nop(), 5);
    c.branch_at(skip, c.0.len(), 0);
    for row in 0..2 {
        let s = 208 + row * 2;
        c.alu(sm70::max(14, s, s + 1), 1);
        c.alu(sm70::max(15, s + 4, s + 5), 6);
        c.alu(sm70::max(14, 14, 15), 6);
        reduce(c, true);
        c.alu(sm70::max(14, 14, 216 + row), 6);
        c.alu(sm70::sub(15, 216 + row, 14), 1);
        c.alu(mov(216 + row, 14), 1);
        for (idx, &j) in [0u8, 1, 4, 5].iter().enumerate() {
            c.alu(sm70::sub(s + j, s + j, 14), if idx == 3 { 6 } else { 1 });
        }
        c.alu_reuse(fmul(15, 15, 235), 1, 2);
        for (idx, &j) in [0u8, 1, 4, 5].iter().enumerate() {
            c.alu_reuse(
                fmul(s + j, s + j, 235),
                if idx == 3 { 6 } else { 1 },
                if idx < 3 { 2 } else { 0 },
            );
        }
        c.prod(mufu(220 + row, 15, Mufu::Ex2), 0, 1);
        for j in [0, 1, 4, 5] {
            c.prod(mufu(s + j, s + j, Mufu::Ex2), 0, 1);
        }
        c.wait_alu(1 << 0, fadd(14, s, s + 1), 1);
        c.alu(fadd(15, s + 4, s + 5), 6);
        c.alu(fadd(14, 14, 15), 6);
        reduce(c, false);
        c.alu(ffma(218 + row, 218 + row, 220 + row, 14), 1);
        let total_o = usize::from(panels) * 4;
        let mut idx = 0;
        for p in 0..panels {
            for j in [0, 1, 4, 5] {
                let r = 176 + p * 8 + row * 2 + j;
                idx += 1;
                c.alu_reuse(
                    fmul(r, r, 220 + row),
                    if idx == total_o { 6 } else { 1 },
                    if idx < total_o { 2 } else { 0 },
                );
            }
        }
    }
    // Scatter pairs in score-fragment order, reread in A.ROW order.
    for i in 0..8 {
        c.prod(
            Instruction {
                lo: 0x7304 | u64::from(208 + i as u8) << 16 | u64::from(208 + i as u8) << 32,
                hi: 0x200800,
            },
            0,
            1,
        );
    }
    for (idx, &i) in [0u8, 2, 4, 6].iter().enumerate() {
        let prmt_op = Instruction {
            lo: 0x5410_0000_7816 | u64::from(208 + i) << 16 | u64::from(208 + i) << 24,
            hi: u64::from(209 + i),
        };
        let stall = if idx == 3 { 6 } else { 1 };
        if idx == 0 {
            c.wait_alu(1 << 0, prmt_op, stall);
        } else {
            c.alu(prmt_op, stall);
        }
    }
    for i in [0u8, 2, 4, 6] {
        c.issue(
            shared(
                false,
                208 + i,
                230,
                16384 + u32::from(i & 2) * 64 + u32::from(i & 4) * 2,
                Width::B32,
            ),
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(2)
            },
        );
    }
    // Store prefetched V into SMEM 8192 and BAR.SYNC (synchronizes both P and V stores).
    stage_sts(c, d, 8192);
    // Overlap next-tile K global load (sb 5) with P*V HMMA.
    c.alu(iadd_imm(27, 26, 32), 6);
    c.alu(isetp_u32(1, Compare::Le, 27, 2), 6); // P1 = has_next_tile (uniform)
    let skip_k = c.0.len();
    c.alu(nop(), 1); // patched to @!P1 BRA skip_k_target
    c.alu(mov32i(14, 32 * 2 * d), 6);
    c.alu(wide(18, 14, 1, 18), 8);
    stage_ldg(c, d, 18, 27);
    c.branch_at_neg(skip_k, c.0.len(), 1);

    // Load P fragments (sb 0) and first V bank (k=0, Bank A = R128..135, sb 1).
    for i in 0..4 {
        c.prod(
            shared(
                true,
                112 + i * 4,
                231,
                16384 + u32::from(i) * 16,
                Width::B128,
            ),
            0,
            1,
        );
    }
    for p in 0..panels {
        c.prod(
            shared(true, 128 + 2 * p, 232, 8192 + u32::from(p) * 64, Width::B64),
            1,
            1,
        );
    }
    // Double-buffered P*V HMMA loop: Bank A (R128..135, sb 1) vs Bank B (R136..143, sb 3).
    // All 4*panels HMMA ops write independent O registers -> stall=1, zero NOP waits!
    for k in 0..8u32 {
        let cur_base = if k % 2 == 0 { 128u8 } else { 136u8 };
        let cur_sb = if k % 2 == 0 { 1u8 } else { 3u8 };
        let nxt_base = if k % 2 == 0 { 136u8 } else { 128u8 };
        let nxt_sb = if k % 2 == 0 { 3u8 } else { 1u8 };
        if k + 1 < 8 {
            for p in 0..panels {
                c.prod(
                    shared(
                        true,
                        nxt_base + 2 * p,
                        232,
                        8192 + (k + 1) * 8 * d + u32::from(p) * 64,
                        Width::B64,
                    ),
                    nxt_sb,
                    1,
                );
            }
        }
        for p in 0..panels {
            let first_wait = if p == 0 {
                (1 << cur_sb) | if k == 0 { 1 << 0 } else { 0 }
            } else {
                0
            };
            mma_sched(
                c,
                176 + p * 8,
                112 + 2 * k as u8,
                cur_base + 2 * p,
                true,
                false,
                1,
                first_wait,
                if k == 7 { 2 } else { 7 },
            );
        }
    }
    // Wait for P*V HMMAs and synchronize before next tile overwrites SMEM 8192.
    c.wait(1 << 2, bar_sync());
    c.alu(mov(26, 27), 1);
    c.alu(mov32i(14, 32 * 2 * d), 6);
    c.alu(wide(20, 14, 1, 20), 8);
    c.back_pred(tile, 1);
    for row in 0..2 {
        c.op(iadd_imm(14, 11, 2 * i32::from(row)));
        c.op(isetp_u32(2, Compare::Lt, 14, 5));
        c.result(mufu(15, 218 + row, Mufu::Rcp));
        c.op(wide(30, 14, 4 * d, 22));
        c.op(wide(30, 13, 4, 30));
        for p in 0..panels {
            for j in [0u8, 4] {
                let r = 176 + 8 * p + 2 * row + j;
                c.op(fmul(r, r, 15));
                c.op(fmul(r + 1, r + 1, 15));
                c.store(
                    offset(
                        stg(30, r, Width::B64, Scope::Gpu),
                        u32::from(p) * 128 + u32::from(j) * 4,
                    )
                    .pred(2, false),
                );
            }
        }
        c.result(sm70::lg2(15, 218 + row));
        c.op(mov32i(27, std::f32::consts::LN_2.to_bits()));
        c.op(ffma(15, 15, 27, 216 + row));
        c.op(mov(14, 5).pred(2, true));
        c.op(isetp_u32(1, Compare::Ne, 13, RZ));
        c.op(nop());
        c.op(mov(14, 5).pred(1, false));
        c.op(isetp_u32(2, Compare::Lt, 14, 5));
        c.op(wide(30, 14, 4, 24));
        c.store(stg(30, 15, Width::B32, Scope::Gpu).pred(2, false));
    }
    c.op(exit());
}

fn reduce(c: &mut Code, max: bool) {
    // Lanes differing in bits 1,2,3 cover the 32 columns of this row.
    for bit in [2, 4, 8] {
        c.prod(sm70::butterfly(15, 14, bit), 0, 1);
        c.wait_alu(
            1 << 0,
            if max {
                sm70::max(14, 14, 15)
            } else {
                fadd(14, 14, 15)
            },
            6,
        );
    }
}
