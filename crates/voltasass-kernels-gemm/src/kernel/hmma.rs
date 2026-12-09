use super::*;

fn packed(op: u64, d: u8, a: u8, b: u8) -> Instruction {
    Instruction {
        lo: op | u64::from(d) << 16 | u64::from(a) << 24 | u64::from(b) << 32,
        hi: 0,
    }
}
fn shared4(load: bool, data: u8, addr: u8, offset: u16) -> Instruction {
    let mut i = if load {
        lds(data, addr, 0)
    } else {
        sts(addr, data)
    };
    i.hi = 0xc00;
    i.lo |= u64::from(offset) << 40;
    i
}

fn sts64(data: u8, addr: u8, offset: u16) -> Instruction {
    let mut i = sts(addr, data);
    i.hi = 0xa00; // Width::B64
    i.lo |= u64::from(offset) << 40;
    i
}

fn store(b: &mut Code, i: Instruction) {
    b.0.push(
        i.control(ControlCode {
            read_sb: 2,
            ..ControlCode::with_stall(2)
        })
        .unwrap(),
    );
}

/// ABI: `(a_fp16*, payload*, c_fp32*, m, n, pk, code_bytes)` (sizes u32).
/// Grid `(ceil(n/32), ceil(m/8), 1)`, block `(256,1,1)`. A is row-major
/// with stride pk (K padded to G128 with zeros); C is row-major without padding.
pub fn build_w4a16_qpn_hmma_gemm_cubin() -> (KernelManifest, Vec<u8>) {
    build_hmma(1, false, false)
}

// A and C fragment banks are disjoint. SB0/1 follow even/odd weight
// loads, SB4/5 the corresponding activations. R56..63 hold the only B
// fragment: increasing nacc grows A and C, never the weight unpack.
fn act(nacc: u8, bank: u8, tile: u8) -> u8 {
    64 + 8 * (bank * nacc + tile)
}
fn acc(nacc: u8, tile: u8) -> u8 {
    64 + 16 * nacc + 8 * tile
}
fn panel_regs(nacc: u8, panel: u8) -> (u8, u8, u8) {
    let b = panel % 2;
    (b, 36 + 2 * b, act(nacc, b, 0))
}
// Offset of a K16 fragment inside a G128 group, relative to its lane.
fn panel_offset(panel: u8, k32: bool) -> u16 {
    let p = u16::from(panel);
    if k32 {
        512 * (p / 2) + 8 * (p % 2)
    } else {
        256 * p
    }
}

fn fetch(b: &mut Code, nacc: u8, panel: u8, bulk: bool, k32: bool) {
    let (bank, code, a) = panel_regs(nacc, panel);
    let g = u16::from(panel);
    b.load(
        ldg_offset(
            code,
            30,
            Width::B64,
            if bulk {
                panel_offset(panel, k32)
            } else {
                g * 2048
            },
        ),
        bank,
    );
    if !bulk || panel == 0 {
        let mut scale = ldg_u16(42 + bank, 32);
        if !bulk {
            scale.lo |= u64::from(g * 64) << 40;
        }
        b.load(scale, bank);
    }
    for t in 0..nacc {
        for h in 0..2 {
            let mut load = ldg_offset(
                a + 8 * t + 4 * h,
                48 + 2 * t,
                Width::B128,
                g * if bulk { 32 } else { 256 } + u16::from(h) * 16,
            )
            .pred(t + 1, false);
            // LDG.E.128.CONSTANT.SYS (ld.global.nc): A is immutable and
            // adjacent N32 CTAs read the same rows.
            load.hi = (load.hi & !0xe000) | 0x6000;
            b.load(load, 4 + bank);
        }
    }
}

fn compute(b: &mut Code, nacc: u8, panel: u8, bulk: bool) {
    let (bank, code, a) = panel_regs(nacc, panel);
    let scale = if bulk { 42 } else { 42 + bank };
    b.sched(shr(40, code, 8), 1, 7, 1 << bank);
    b.sched(shr(41, code + 1, 8), 5, 7, 0);
    if !bulk || panel == 0 {
        b.sched(mad(scale, scale, 0x10001, RZ), 3, 7, 0);
    }
    // QPN's even and odd nibbles sit 16 bits apart, so each LOP3
    // inserts both into the mantissas of a packed FP16x2.
    for j in 0..8 {
        let src = if j % 4 < 2 { code + j / 4 } else { 40 + j / 4 };
        let reuse = u8::from(j % 2 == 0);
        b.sched_reuse(
            lop3(56 + j, src, 2 + j % 2, 4 + j % 2, 0xea),
            1,
            7,
            0,
            reuse,
        );
    }
    for j in 0..8 {
        b.issue(packed(0x8000_0000_0000_7230, 56 + j, 56 + j, 44 + j % 2));
    }
    for j in 0..8 {
        let reuse = u8::from(j < 7) << 1;
        b.sched_reuse(packed(0x7232, 56 + j, 56 + j, scale), 1, 7, 0, reuse);
    }
    for k4 in 0..4 {
        // In the fast single-tile path give each K4 a partial sum to
        // cover HMMA latency. At NACC>=2 the intervening row tile(s)
        // already separate updates to the same accumulator.
        let wait_for_hmma = nacc == 1 && (!bulk || k4 == 3);
        for t in 0..nacc {
            for s in 0..4 {
                let d = acc(nacc, t) + 2 * s + if nacc == 1 && bulk { 8 * k4 } else { 0 };
                let wait_mask = if k4 == 0 && t == 0 && s == 0 {
                    1 << (4 + bank)
                } else {
                    0
                };
                let ctrl = ControlCode {
                    stall: 2,
                    write_sb: if s == 3 && wait_for_hmma && t + 1 == nacc {
                        3
                    } else {
                        7
                    },
                    wait_mask,
                    reuse_or_mark: voltasass_core::ReuseOrMark::Reuse(
                        u8::from(s < 3) | (u8::from(s < 3 || t + 1 < nacc) << 1),
                    ),
                    ..Default::default()
                };
                let mut i = hmma884(s, d, a + 8 * t + 2 * k4, 56 + 2 * k4, d)
                    .control(ctrl)
                    .unwrap();
                i.hi |= 1 << 45; // ptxas keep-current-warp hint on adjacent HMMA
                b.0.push(i);
            }
        }
        if wait_for_hmma {
            b.wait(8);
        }
    }
}

// R80..87 accumulate the scaled output. For each K16 panel the warp
// computes dot(a_hi,q) and dot(a_lo,q) using the same register-resident q.
// The group scale belongs to the output column, so redistribute it from
// the lane owning the packed row to the lanes owning accumulator elements.
fn compute_precise(b: &mut Code, panel: u8) {
    let (bank, code, a) = panel_regs(1, panel);
    b.wait(1 << bank);
    b.setup(imad_wide(118, 116, 34, 48));
    for h in 0..2 {
        b.load(
            ldg_offset(
                88 + 4 * h,
                118,
                Width::B128,
                256 * u16::from(panel) + 16 * u16::from(h),
            )
            .pred(1, false),
            3,
        );
    }
    b.setup(shr(40, code, 8));
    b.setup(shr(41, code + 1, 8));
    for j in 0..8 {
        let src = if j % 4 < 2 { code + j / 4 } else { 40 + j / 4 };
        b.issue(lop3(56 + j, src, 2 + j % 2, 4 + j % 2, 0xea));
    }
    for j in 0..8 {
        b.issue(packed(0x8000_0000_0000_7230, 56 + j, 56 + j, 44 + j % 2));
    }
    b.sched(half_to_float(108, 42 + bank), 8, 7, 0);
    b.load(shuffle_bfly(109, 108, 1), 0);
    b.wait(1);
    b.setup(mask(110, 15, 1));
    b.compare(2, Compare::Eq, 110, RZ);
    for (d, if_even, if_odd) in [(110, 108, 109), (111, 109, 108)] {
        b.setup(mov(d, if_even));
        b.setup(mov(d, if_odd).pred(2, true));
    }
    b.load(shuffle_bfly(112, 110, 16), 0);
    b.load(shuffle_bfly(113, 111, 16), 0);
    b.wait(1);
    b.setup(mask(114, 15, 16));
    b.compare(2, Compare::Eq, 114, RZ);
    for i in 0..2 {
        b.setup(mov(115, 110 + i));
        b.setup(mov(110 + i, 112 + i).pred(2, true));
        b.setup(mov(112 + i, 115).pred(2, true));
    }
    b.wait((1 << (4 + bank)) | 8);
    for (pass, input) in [a, 88].into_iter().enumerate() {
        for k4 in 0..4 {
            for step in 0..4 {
                let d = 96 + step * 2;
                let add = if pass == 0 && k4 == 0 { RZ } else { d };
                b.sched(
                    hmma884(step, d, input + 2 * k4, 56 + 2 * k4, add),
                    2,
                    if step == 3 { 3 } else { 7 },
                    0,
                );
            }
            b.wait(8);
        }
    }
    for i in 0..8 {
        let scale = 110 + (i & 1) + ((i & 4) >> 1);
        b.setup(ffma(80 + i, 96 + i, scale, 80 + i));
    }
}

fn bulk_warps(nacc: u8) -> u16 {
    if nacc == 1 {
        16
    } else {
        4
    }
}

pub(crate) fn select_hmma(m: usize, n: usize, pk: usize) -> (u8, bool) {
    let nacc = match m {
        1..=8 => 1,
        9..=16 => 2,
        _ => 4,
    };
    (
        nacc,
        n % 32 == 0 && pk % (128 * usize::from(bulk_warps(nacc))) == 0,
    )
}

// `bulk` consumes one G128 per warp and one full N32 per CTA. The
// general image splits G128 across eight warps, handles arbitrary N
// and branches around the second load if only a single G128 remains.
pub(crate) fn build_hmma(nacc: u8, bulk: bool, k32: bool) -> (KernelManifest, Vec<u8>) {
    build_hmma_mode(nacc, bulk, k32, false)
}

// Same K32 payload and tiling. Read two binary16 activation planes and apply
// the FP16 group scale after the integer-code dot in FP32.
pub(crate) fn build_precise_k32() -> (KernelManifest, Vec<u8>) {
    build_hmma_mode(1, false, true, true)
}

fn build_hmma_mode(nacc: u8, bulk: bool, k32: bool, precise: bool) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(nacc, 1 | 2 | 4));
    let warps = if bulk { bulk_warps(nacc) } else { 8 };
    let m = KernelManifest {
        name: if precise {
            "w4a16_qpn_k32_hmma_compensated"
        } else if k32 {
            "w4a16_qpn_k32_hmma_gemm"
        } else {
            "w4a16_qpn_hmma_gemm"
        }
        .into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("c"),
            KernelParam::u32("m"),
            KernelParam::u32("n"),
            KernelParam::u32("pk"),
            KernelParam::u32("code_bytes"),
        ],
        reg_count: if precise {
            122
        } else if nacc == 1 && bulk {
            114
        } else {
            u32::from(acc(nacc, nacc - 1)) + 10
        },
        static_shared_bytes: 1024 * u32::from(warps) * u32::from(nacc),
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: u32::from(warps) * 32,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9, 10, 11])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.issue(mov_cbank(r, off));
        if size == 8 {
            b.issue(mov_cbank(r + 1, off + 4));
        }
    }
    b.load(s2r(12, Special::TidX), 0);
    b.load(s2r(13, Special::CtaidX), 1);
    b.load(ctaid_y(14), 2);
    for (r, v) in [
        (44, 0x64086408),
        (45, 0x54805480),
        (34, 1),
        (35, 2),
        (47, 16),
    ] {
        b.issue(mov32i(r, v));
    }
    for r in 64..(if bulk && nacc == 1 {
        112
    } else {
        acc(nacc, nacc - 1) + 8
    }) {
        b.issue(mov32i(r, 0));
    }
    b.wait(7);
    b.setup(mask(15, 12, 31)); // lane
    b.setup(shr(16, 12, 5)); // split warp
    b.setup(mad(14, 14, 8 * u32::from(nacc), RZ)); // CTA row origin
    b.setup(mask(17, 15, 16));
    b.setup(shr(17, 17, 2));
    b.setup(iadd3(17, 17, 14, RZ)); // origin + (lane&16)/4
    b.setup(mask(18, 15, 3));
    b.setup(iadd3(18, 18, 17, RZ)); // A fragment row
    if bulk {
        b.setup(iadd3(19, 16, 13, RZ));
        b.setup(mask(19, 19, u32::from(warps) - 1));
        b.setup(mad(20, 19, 128, RZ));
    } else {
        b.setup(mad(20, 16, 16, RZ));
    }
    for t in 0..nacc {
        b.setup(iadd_imm(19, 18, 8 * i32::from(t)));
        b.compare(t + 1, Compare::Lt, 19, 8);
        b.setup(imad(19, 19, 10, 20));
        b.setup(imad_wide(48 + 2 * t, 19, 35, 2));
    }
    b.setup(imad(18, 13, 10, RZ)); // tile * pk
    b.setup(mad(19, 15, if k32 { 16 } else { 8 }, RZ));
    b.setup(mad(19, 18, 16, 19));
    if k32 && !bulk {
        // Each warp consumes its own K16 fragment of the same G128.
        b.setup(shr(21, 16, 1));
        b.setup(mad(19, 21, 512, 19));
        b.setup(mask(21, 16, 1));
        b.setup(mad(19, 21, 8, 19));
    } else {
        b.setup(mad(19, 20, 16, 19));
    }
    b.setup(imad_wide(24, 19, 34, 4)); // code base
    b.setup(shr(18, 18, 1));
    b.setup(iadd3(18, 18, 15, 15));
    if bulk {
        b.setup(shr(19, 20, 1));
        b.setup(iadd3(18, 19, 18, RZ));
    }
    b.setup(imad_wide(26, 11, 34, 4));
    b.setup(imad_wide(26, 18, 34, 26)); // scale base
    for (r, v) in [
        (2, 0x000f000f),
        (3, 0x00f000f0),
        (4, 0x64006400),
        (5, 0x54005400),
    ] {
        b.issue(mov32i(r, v));
    }
    b.setup(mov32i(20, 0)); // shared G128 start k, independent of warp
    if precise {
        // Byte displacement from an activation head to its binary16 residual.
        b.setup(imad(116, 8, 10, RZ));
        b.setup(mad(116, 116, 2, RZ));
    }
    let top = b.pos();
    b.setup(imad_wide(30, 20, 47, 24));
    b.setup(shr(18, 20, 1));
    b.setup(imad_wide(32, 18, 34, 26));
    let unroll = if bulk { 8 } else { 2 };
    fetch(&mut b, nacc, 0, bulk, k32);
    let peel = if bulk {
        None
    } else {
        b.setup(iadd_imm(18, 20, 128));
        b.compare(0, Compare::Ge, 18, 10);
        Some(b.placeholder())
    };
    for p in 0..unroll {
        if p + 1 < unroll {
            fetch(&mut b, nacc, p + 1, bulk, k32);
        }
        if precise {
            compute_precise(&mut b, p);
        } else {
            compute(&mut b, nacc, p, bulk);
        }
    }
    let stride = if bulk {
        128 * i32::from(warps)
    } else {
        128 * i32::from(unroll)
    };
    b.setup(mov32i(19, 2 * stride as u32));
    for t in 0..nacc {
        b.setup(imad_wide(48 + 2 * t, 19, 34, 48 + 2 * t));
    }
    b.setup(iadd_imm(20, 20, stride));
    b.compare(0, Compare::Lt, 20, 10);
    let back = b.placeholder();
    b.patch(back, top, 0);
    if let Some(peel) = peel {
        let skip = b.placeholder();
        b.patch(peel, b.pos(), 0);
        if precise {
            compute_precise(&mut b, 0);
        } else {
            compute(&mut b, nacc, 0, false);
        }
        b.patch(skip, b.pos(), 7);
    }
    if nacc == 1 && bulk {
        for q in 1..4 {
            for i in 0..8 {
                b.issue(fadd(80 + i, 80 + i, 80 + 8 * q + i));
            }
        }
    }

    if nacc >= 2 {
        b.sched(nop(), 15, 7, 0);
    }
    // Each warp contributes eight registers per lane and output tile.
    // Store two float4 planes per warp before crossing the CTA barrier.
    b.setup(mad(18, 12, 16, RZ));
    b.setup(mad(18, 16, 512, 18));
    for t in 0..nacc {
        let off = 1024 * warps * u16::from(t);
        store(&mut b, shared4(false, acc(nacc, t), 18, off));
        store(&mut b, shared4(false, acc(nacc, t) + 4, 18, off + 512));
    }
    b.sched(bar_sync(), 5, 7, 4);
    b.setup(mov32i(19, u32::from(nacc)));
    b.compare(0, Compare::Ge, 16, 19);
    b.setup(exit().pred(0, false));
    // Warp t reduces all split-K partials of output tile t.
    b.setup(mad(18, 15, 16, RZ));
    b.setup(mad(18, 16, 1024 * u32::from(warps), 18));
    b.load(shared4(true, 64, 18, 0), 0);
    b.load(shared4(true, 68, 18, 512), 1);
    b.wait(3);
    for base in (1..warps).step_by(4) {
        let count = (warps - base).min(4) as u8;
        for j in 0..count {
            let w = base + u16::from(j);
            b.load(shared4(true, 32 + j * 8, 18, 1024 * w), 0);
            b.load(shared4(true, 36 + j * 8, 18, 1024 * w + 512), 1);
        }
        b.wait(3);
        for j in 0..count {
            for i in 0..8 {
                b.issue(fadd(64 + i, 64 + i, 32 + j * 8 + i));
            }
        }
    }
    b.setup(mad(17, 16, 8, 17));
    b.setup(mask(18, 15, 1));
    b.setup(iadd3(17, 17, 18, RZ)); // C base row
    b.setup(mask(18, 15, 12));
    b.setup(mask(19, 15, 2));
    b.setup(mad(19, 18, 2, 19));
    b.setup(mad(19, 13, 32, 19)); // C base col
    b.setup(mov32i(46, 4));
    if bulk {
        // Whole N32 tiles have an even row stride. Each lane can commit
        // its two adjacent columns with a single aligned STG.E.64.
        for pair in 0..2 {
            b.setup(iadd_imm(20, 17, i32::from(pair) * 2));
            b.compare(1, Compare::Lt, 20, 8);
            b.setup(imad(20, 20, 9, 19));
            b.setup(imad_wide(30, 20, 46, 6));
            for half in 0..2 {
                let mut i =
                    stg(30, 64 + pair * 2 + half * 4, Width::B64, Scope::Gpu).pred(1, false);
                i.lo |= u64::from(half) * 16 << 40;
                store(&mut b, i);
            }
            b.wait(4);
        }
    } else {
        for i in 0..8 {
            b.setup(iadd_imm(20, 17, i32::from(i & 2)));
            b.setup(iadd_imm(21, 19, i32::from(i & 5)));
            b.compare(1, Compare::Lt, 20, 8);
            b.setup(mov(21, 9).pred(1, true)); // suppress all stores for invalid rows
            b.compare(0, Compare::Lt, 21, 9);
            b.setup(imad(20, 20, 9, 21));
            b.setup(imad_wide(30, 20, 46, 6));
            store(
                &mut b,
                stg(30, 64 + i, Width::B32, Scope::Gpu).pred(0, false),
            );
            b.wait(4);
        }
    }
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}

fn dequant_panel_ops(code: u8, b_dst: u8, scale: u8, code_wait: u8) -> Vec<(Instruction, u8, u8)> {
    let mut ops = Vec::with_capacity(26);
    ops.push((shr(40, code, 8), code_wait, 0));
    ops.push((shr(41, code + 1, 8), 0, 0));
    for j in 0..8u8 {
        let src = if j % 4 < 2 { code + j / 4 } else { 40 + j / 4 };
        ops.push((lop3(b_dst + j, src, 2 + j % 2, 4 + j % 2, 0xea), 0, 0));
    }
    for j in 0..8u8 {
        ops.push((
            packed(0x8000_0000_0000_7230, b_dst + j, b_dst + j, 22 + j % 2),
            0,
            0,
        ));
    }
    for j in 0..8u8 {
        ops.push((packed(0x7232, b_dst + j, b_dst + j, scale), 0, 0));
    }
    ops
}

/// Multi-N shared-A interleaved HMMA.884 kernel.
/// Each CTA has `4 * k_splits` warps computing M_tile=32 x N_tile=128 (four
/// independent N32 tiles, optionally split across `k_splits` in {1, 2} warps
/// along K). Threads cooperatively load A into double-buffered padded shared
/// memory (48B/row, bank-conflict-free) via coalesced LDG.E.64, interleave
/// next-panel dequantize + LDS/STS inside the 64 HMMA.884 instructions, and
/// pipeline across G128 boundaries.
/// Requires N % 128 == 0 and pk % (128 * k_splits) == 0.
/// Grid: (N/128, ceil(M/32), 1).
pub(crate) fn build_hmma_tiled(k_splits: u8, k32: bool) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(k_splits, 1 | 2));
    let warps = 4 * u32::from(k_splits);
    let m = KernelManifest {
        name: if k_splits == 2 {
            "w4a16_qpn_hmma_tiled_s2"
        } else {
            "w4a16_qpn_hmma_tiled"
        }
        .into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("c"),
            KernelParam::u32("m"),
            KernelParam::u32("n"),
            KernelParam::u32("pk"),
            KernelParam::u32("code_bytes"),
        ],
        // R0..R125 used (R124 = scale); 128 regs/thread -> 16 warps/SM.
        reg_count: 128,
        // Two 32x48B padded A buffers per k_split = 3072 * k_splits B.
        // For k_splits=2 (6144 B), epilogue reuses 4096 B for tile-by-tile reduction.
        static_shared_bytes: 3072 * u32::from(k_splits),
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: warps * 32,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9, 10, 11])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.issue(mov_cbank(r, off));
        if size == 8 {
            b.issue(mov_cbank(r + 1, off + 4));
        }
    }
    b.load(s2r(12, Special::TidX), 0);
    b.load(s2r(13, Special::CtaidX), 1);
    b.load(ctaid_y(14), 2);
    for (r, v) in [(22, 0x64086408), (23, 0x54805480), (34, 1), (35, 2)] {
        b.issue(mov32i(r, v));
    }
    for r in 92..124 {
        b.issue(mov32i(r, 0));
    }
    b.wait(7);
    b.setup(mask(15, 12, 31)); // lane (0..31)
    b.setup(shr(16, 12, 5)); // raw warp (0..4*k_splits-1)
    b.setup(mad(17, 14, 32, RZ)); // cta_row = ctaid.y * 32
    b.setup(mask(21, 16, 3)); // n_warp (0..3)
    b.setup(mad(14, 13, 4, 21)); // tile_n = ctaid.x * 4 + n_warp
    b.setup(shr(16, 16, 2)); // R16 = k_id (0 or 1)
    b.setup(mask(12, 12, 127)); // local_tid (0..127) within k_id group
                                // Cooperative A LDG.E.64: 128 threads = 32 rows x 4 threads/row (8B each).
    b.setup(shr(18, 12, 2)); // a_row (0..31)
    b.setup(mask(19, 12, 3));
    b.setup(mad(19, 19, 4, RZ)); // a_col_fp16 (0, 4, 8, 12)
    b.setup(iadd3(20, 17, 18, RZ)); // global row
    b.compare(6, Compare::Lt, 20, 8); // P6 = (global row < m)
    b.setup(imad(20, 20, 10, 19)); // global row * pk + a_col_fp16
    if k_splits > 1 {
        b.setup(mad(20, 16, 128, 20)); // + k_id * 128
    }
    b.setup(imad_wide(28, 20, 35, 2)); // R28:R29 = a_ldg ptr
    b.setup(mad(19, 19, 2, RZ)); // a_col_bytes (0, 8, 16, 24)
    b.setup(mad(19, 18, 48, 19)); // a_row * 48 + a_col_bytes
    if k_splits > 1 {
        b.setup(mad(19, 16, 3072, 19)); // + k_id * 3072
    }
    // Warp LDS.128 base offset for HMMA A fragment row (0..7).
    b.setup(mask(18, 15, 16));
    b.setup(shr(18, 18, 2));
    b.setup(mask(20, 15, 3));
    b.setup(iadd3(18, 18, 20, RZ));
    b.setup(mad(18, 18, 48, RZ)); // R18 = lds_off
    if k_splits > 1 {
        b.setup(mad(18, 16, 3072, 18)); // + k_id * 3072
    }
    // Weight code & scale base pointers for this warp's tile_n (R14).
    b.setup(imad(20, 14, 10, RZ)); // tile_n * pk
    b.setup(mad(21, 15, if k32 { 16 } else { 8 }, RZ));
    b.setup(mad(21, 20, 16, 21));
    b.setup(imad_wide(24, 21, 34, 4)); // R24:R25 = code base
    b.setup(shr(20, 20, 1));
    b.setup(iadd3(20, 20, 15, 15));
    b.setup(imad_wide(26, 11, 34, 4));
    b.setup(imad_wide(26, 20, 34, 26)); // R26:R27 = scale base
                                        // Now R2..R5 are free for dequant masks; R35 becomes 16 for code stride.
    for (r, v) in [
        (2, 0x000f000f),
        (3, 0x00f000f0),
        (4, 0x64006400),
        (5, 0x54005400),
        (35, 16),
    ] {
        b.issue(mov32i(r, v));
    }
    // Out-of-bounds A rows keep R42:R43 = 0 across the entire K-loop.
    b.setup(mov32i(42, 0).pred(6, true));
    b.setup(mov32i(43, 0).pred(6, true));
    if k_splits > 1 {
        b.setup(mad(20, 16, 128, RZ)); // k = k_id * 128
    } else {
        b.setup(mov32i(20, 0)); // k = 0
    }

    let k_stride = 128 * i32::from(k_splits);
    // Prime first G128 panel 0 before entering the loop.
    b.setup(imad_wide(30, 20, 35, 24)); // code_ptr = code_base + k * 16
    b.setup(shr(21, 20, 1));
    b.setup(imad_wide(32, 21, 34, 26)); // scale_ptr = scale_base + k / 2
    let mut a0 = ldg_offset(42, 28, Width::B64, 0).pred(6, false);
    a0.hi = (a0.hi & !0xe000) | 0x6000;
    b.load(a0, 2);
    b.load(ldg_offset(36, 30, Width::B64, 0), 0);
    b.load(ldg_u16(124, 32), 0);
    b.0.push(
        sts64(42, 19, 0)
            .control(ControlCode {
                read_sb: 3,
                wait_mask: 4,
                ..ControlCode::with_stall(2)
            })
            .unwrap(),
    );
    b.sched(mad(124, 124, 0x10001, RZ), 6, 7, 1);
    for (op, wait, reuse) in dequant_panel_ops(36, 44, 124, 0) {
        let stall = if op.lo & 0xfff == 0x819 && ((op.lo >> 16) & 0xff) == 41 {
            5
        } else {
            1
        };
        b.sched_reuse(op, stall, 7, wait, reuse);
    }
    b.sched(bar_sync(), 5, 7, 8);

    let emit_panel = |b: &mut Code, p: u8, prefetch_next_g128: bool| {
        let bank = p % 2;
        let next = (p + 1) % 2;
        let buf_off: u16 = if bank == 0 { 0 } else { 1536 };
        let next_buf_off: u16 = if next == 0 { 0 } else { 1536 };
        let b_cur = 44 + 8 * bank;
        let b_next = 44 + 8 * next;
        let code_next = 36 + 2 * next;
        let has_next = p < 7 || prefetch_next_g128;

        if p < 7 {
            let mut an = ldg_offset(42, 28, Width::B64, u16::from(p + 1) * 32).pred(6, false);
            an.hi = (an.hi & !0xe000) | 0x6000;
            b.load(an, 2);
            b.load(
                ldg_offset(code_next, 30, Width::B64, panel_offset(p + 1, k32)),
                next,
            );
        } else if prefetch_next_g128 {
            // Advance pointers to next G128 and prefetch its panel 0 (A, code, scale).
            b.setup(mov32i(21, (2 * k_stride) as u32));
            b.setup(imad_wide(28, 21, 34, 28));
            b.setup(imad_wide(30, 20, 35, 24));
            b.setup(shr(21, 20, 1));
            b.setup(imad_wide(32, 21, 34, 26));
            let mut an = ldg_offset(42, 28, Width::B64, 0).pred(6, false);
            an.hi = (an.hi & !0xe000) | 0x6000;
            b.load(an, 2);
            b.load(ldg_offset(code_next, 30, Width::B64, 0), next);
            b.load(ldg_u16(124, 32), next);
        }
        // Load A half 0 (k4 = 0, 1) from shared memory buffer `bank` (SB4).
        for t in 0..4u8 {
            b.load(
                shared4(true, 60 + 4 * t, 18, buf_off + u16::from(t) * 384),
                4,
            );
        }

        let mut deq = Vec::new();
        if has_next {
            if prefetch_next_g128 {
                // Pack new G128 scale (wait on SB next) before dequantizing panel 0.
                deq.push((mad(124, 124, 0x10001, RZ), 1 << next, 0));
                deq.extend(dequant_panel_ops(code_next, b_next, 124, 0));
            } else {
                deq.extend(dequant_panel_ops(code_next, b_next, 124, 1 << next));
            }
        }
        let deq_start = 32usize;
        let deq_end = deq_start + deq.len();
        let sts_idx = deq_end;

        for k4 in 0..4u8 {
            let a_half_base = if k4 < 2 { 60 } else { 76 };
            for t in 0..4u8 {
                for s in 0..4u8 {
                    let idx = usize::from(k4) * 16 + usize::from(t) * 4 + usize::from(s);
                    let d = 92 + 8 * t + 2 * s;
                    let a_reg = a_half_base + 4 * t + 2 * (k4 % 2);
                    let b_reg = b_cur + 2 * k4;
                    let has_interleaved =
                        idx < 4 || (has_next && (deq_start..=sts_idx).contains(&idx));
                    let wait_mask = if idx == 0 {
                        16 // SB4 (A half 0)
                    } else if idx == 32 {
                        32 // SB5 (A half 1)
                    } else {
                        0
                    };
                    let reuse = if has_interleaved {
                        0
                    } else {
                        u8::from(s < 3) | (u8::from(s < 3 || t < 3) << 1)
                    };
                    let ctrl = ControlCode {
                        stall: if has_interleaved { 1 } else { 2 },
                        write_sb: 7,
                        wait_mask,
                        reuse_or_mark: voltasass_core::ReuseOrMark::Reuse(reuse),
                        ..Default::default()
                    };
                    let mut i = hmma884(s, d, a_reg, b_reg, d).control(ctrl).unwrap();
                    i.hi |= 1 << 45;
                    b.0.push(i);

                    if idx < 4 {
                        b.load(
                            shared4(
                                true,
                                76 + 4 * idx as u8,
                                18,
                                buf_off + (idx as u16) * 384 + 16,
                            ),
                            5,
                        );
                    } else if has_next && (deq_start..deq_end).contains(&idx) {
                        let (op, w, r) = deq[idx - deq_start];
                        b.sched_reuse(op, 1, 7, w, r);
                    } else if has_next && idx == sts_idx {
                        b.0.push(
                            sts64(42, 19, next_buf_off)
                                .control(ControlCode {
                                    read_sb: 3,
                                    wait_mask: 4,
                                    ..ControlCode::with_stall(1)
                                })
                                .unwrap(),
                        );
                    }
                }
            }
        }
        if has_next {
            b.sched(bar_sync(), 5, 7, 8);
        }
    };

    let top = b.pos();
    for p in 0..7u8 {
        emit_panel(&mut b, p, false);
    }
    b.setup(iadd_imm(20, 20, k_stride));
    b.compare(0, Compare::Ge, 20, 10); // uniform: last G128?
    let to_last = b.placeholder();
    emit_panel(&mut b, 7, true);
    let back = b.placeholder();
    b.patch(back, top, 7); // unconditional jump back to top
    b.patch(to_last, b.pos(), 0);
    emit_panel(&mut b, 7, false);

    // Ensure final HMMA wave completes before reduction / store.
    b.sched(nop(), 15, 7, 0);

    if k_splits == 2 {
        // Reduce k_id == 1 partials into k_id == 0 tile-by-tile, reusing 4 KB of smem.
        b.sched(bar_sync(), 5, 7, 0);
        b.compare(0, Compare::Ne, 16, RZ); // P0 = (k_id == 1)
        b.setup(mask(18, 14, 3)); // n_warp (0..3)
        b.setup(mad(18, 18, 1024, RZ));
        b.setup(mad(18, 15, 16, 18)); // red_off = n_warp * 1024 + lane * 16
        for t in 0..4u8 {
            let base = 92 + 8 * t;
            store(&mut b, shared4(false, base, 18, 0).pred(0, false));
            store(&mut b, shared4(false, base + 4, 18, 512).pred(0, false));
            b.sched(bar_sync(), 5, 7, 4);
            b.load(shared4(true, 60, 18, 0).pred(0, true), 0);
            b.load(shared4(true, 64, 18, 512).pred(0, true), 1);
            b.wait(3);
            for i in 0..8u8 {
                b.issue(fadd(base + i, base + i, 60 + i).pred(0, true));
            }
            if t < 3 {
                b.sched(bar_sync(), 5, 7, 0);
            }
        }
        b.setup(exit().pred(0, false));
    }

    // Direct epilogue store: each surviving warp owns its full 32x32 output tile.
    b.setup(mask(18, 15, 16));
    b.setup(shr(18, 18, 2));
    b.setup(iadd3(17, 17, 18, RZ));
    b.setup(mask(18, 15, 1));
    b.setup(iadd3(17, 17, 18, RZ)); // C base row for t = 0
    b.setup(mask(18, 15, 12));
    b.setup(mask(19, 15, 2));
    b.setup(mad(19, 18, 2, 19));
    b.setup(mad(19, 14, 32, 19)); // C base col for this warp's tile_n
    b.setup(mov32i(46, 4));
    for t in 0..4u8 {
        for pair in 0..2u8 {
            b.setup(iadd_imm(20, 17, i32::from(t) * 8 + i32::from(pair) * 2));
            b.compare(1, Compare::Lt, 20, 8);
            b.setup(imad(20, 20, 9, 19));
            b.setup(imad_wide(30, 20, 46, 6));
            for half in 0..2u8 {
                let mut i = stg(30, 92 + 8 * t + pair * 2 + half * 4, Width::B64, Scope::Gpu)
                    .pred(1, false);
                i.lo |= u64::from(half) * 16 << 40;
                store(&mut b, i);
            }
            b.wait(4);
        }
    }
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}

/// Public builder for the optimized small-M (`M <= 8`, `N % 32 == 0`) HMMA.884 kernel.
/// Grid: `(N / 32, splits, 1)`, block: `(warps * 32, 1, 1)`.
/// When `splits > 1`, uses `RED.E.ADD.F32.FTZ.RN` and requires caller to zero `c[0..M*N]`.
pub fn build_w4a16_qpn_hmma_small_m_cubin(warps: u16, splits: u32) -> (KernelManifest, Vec<u8>) {
    build_hmma_small_m(warps, splits, false)
}

/// Public builder for the optimized K32 small-M (`M <= 8`, `N % 32 == 0`) HMMA.884 kernel.
/// Works on both plain (`QPN_K32_LAYOUT`) and paired (`PAIRED_K32_LAYOUT`) G128 K32 weights.
/// Grid: `(N / 32, splits, 1)`, block: `(warps * 32, 1, 1)`.
/// When `splits > 1`, uses `RED.E.ADD.F32.FTZ.RN` and requires caller to zero `c[0..M*N]`.
pub fn build_w4a16_qpn_k32_hmma_small_m_cubin(warps: u16, splits: u32) -> (KernelManifest, Vec<u8>) {
    build_hmma_small_m(warps, splits, true)
}

/// Public builder for the FP32-compensated K32 small-M (`M <= 8`, `N % 32 == 0`) HMMA.884
/// kernel. Input `a` contains two contiguous `[M, pk]` FP16 planes (rounded input and
/// residual). Keeps full cross-G128 weight prefetching and applies each G128 group scale
/// once in FP32 after accumulating all 8 K16 panels.
/// Grid: `(N / 32, 1, 1)`, block: `(warps * 32, 1, 1)`.
pub fn build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(warps: u16) -> (KernelManifest, Vec<u8>) {
    build_hmma_small_m_compensated(warps, true)
}

fn build_hmma_small_m_compensated(warps: u16, k32: bool) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(warps, 1 | 2 | 4 | 8 | 16));
    let m = KernelManifest {
        name: "w4a16_qpn_k32_hmma_small_m_compensated".into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("c"),
            KernelParam::u32("m"),
            KernelParam::u32("n"),
            KernelParam::u32("pk"),
            KernelParam::u32("code_bytes"),
        ],
        reg_count: 114,
        static_shared_bytes: if warps > 1 {
            1024 * u32::from(warps)
        } else {
            0
        },
        dynamic_shared_bytes: 0,
        named_barriers: u32::from(warps > 1),
        max_threads_per_block: u32::from(warps) * 32,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9, 10, 11])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.issue(mov_cbank(r, off));
        if size == 8 {
            b.issue(mov_cbank(r + 1, off + 4));
        }
    }
    b.load(s2r(12, Special::TidX), 0);
    b.load(s2r(13, Special::CtaidX), 1);
    for (r, v) in [
        (44, 0x64086408),
        (45, 0x54805480),
        (34, 1),
        (35, 2),
        (47, 16),
    ] {
        b.issue(mov32i(r, v));
    }
    for r in 64..96 {
        b.issue(mov32i(r, 0));
    }
    b.wait(3);
    b.setup(mask(15, 12, 31)); // lane
    b.setup(shr(16, 12, 5)); // warp
    b.setup(mask(17, 15, 16));
    b.setup(shr(17, 17, 2)); // (lane & 16) / 4
    b.setup(mask(18, 15, 3));
    b.setup(iadd3(18, 18, 17, RZ)); // A fragment row (0..7)
    b.compare(1, Compare::Lt, 18, 8); // P1: row < M
    b.setup(imad(19, 18, 10, RZ)); // row * pk
    b.setup(imad_wide(28, 19, 35, 2)); // a_hi_base = a + 2 * row * pk
    b.setup(imad(19, 8, 10, RZ)); // m * pk
    b.setup(imad_wide(36, 19, 35, 28)); // a_lo_base = a_hi_base + 2 * m * pk

    // R24:R25 = tile + lane code base; R26:R27 = tile + lane scale base.
    b.setup(imad(18, 13, 10, RZ)); // tile * pk
    b.setup(mad(19, 15, if k32 { 16 } else { 8 }, RZ));
    b.setup(mad(19, 18, 16, 19));
    b.setup(imad_wide(24, 19, 34, 4)); // code_base
    b.setup(shr(18, 18, 1));
    b.setup(iadd3(18, 18, 15, 15));
    b.setup(imad_wide(26, 11, 34, 4));
    b.setup(imad_wide(26, 18, 34, 26)); // scale_base

    let stride = (128 * u32::from(warps)) as i32;
    b.setup(mad(20, 16, 128, RZ));

    // Tile-based G128 XOR permutation mask.
    b.setup(iadd_imm(22, 10, -1));
    b.setup(lop3(22, 10, 22, RZ, 0x3c));
    b.setup(shr(22, 22, 1));
    b.setup(mad(19, 13, 128, RZ));
    b.setup(lop3(22, 22, 19, RZ, 0xc0));
    b.setup(lop3(23, 20, 22, RZ, 0x3c)); // phys_k

    for (r, v) in [
        (2, 0x000f000f),
        (3, 0x00f000f0),
        (4, 0x64006400),
        (5, 0x54005400),
    ] {
        b.issue(mov32i(r, v));
    }

    b.compare(0, Compare::Ge, 20, 10);
    let empty = b.placeholder();

    // Pre-issue all 8 K16 weight panels.
    b.setup(imad_wide(30, 23, 47, 24));
    for p in 0..8u8 {
        b.load(
            ldg_offset(96 + 2 * p, 30, Width::B64, panel_offset(p, k32)),
            p % 2,
        );
    }

    let fetch_a_plane = |b: &mut Code, dst_base: u8, ptr_reg: u8, p: u8, sb: u8| {
        for h in 0..2u8 {
            let mut load = ldg_offset(
                dst_base + 4 * h,
                ptr_reg,
                Width::B128,
                u16::from(p) * 32 + u16::from(h) * 16,
            )
            .pred(1, false);
            load.hi = (load.hi & !0xe000) | 0x6000;
            b.load(load, sb);
        }
    };

    let top = b.pos();
    b.sched(imad_wide(48, 23, 35, 28), 1, 7, 0); // a_hi_ptr
    b.sched(imad_wide(38, 23, 35, 36), 1, 7, 0); // a_lo_ptr
    b.sched(shr(18, 23, 1), 1, 7, 0); // phys_k / 2
    b.sched(iadd_imm(21, 20, stride), 4, 7, 0); // next_k
    b.sched(imad_wide(32, 18, 34, 26), 1, 7, 0); // scale_ptr
    b.sched(isetp_u32(6, Compare::Lt, 21, 10), 1, 7, 0); // P6: next_k < pk
    b.sched(lop3(23, 21, 22, RZ, 0x3c), 4, 7, 0); // next_phys_k
    b.load(ldg_u16(42, 32), 2); // scale on SB2

    for p in 0..8u8 {
        fetch_a_plane(&mut b, 64, 48, p, 4); // a_hi on SB4
        fetch_a_plane(&mut b, 72, 38, p, 5); // a_lo on SB5

        let bank = p % 2;
        let code = 96 + 2 * p;
        let code_wait = if p < 2 { 1 << p } else { 0 };
        b.sched(shr(40, code, 8), 1, 7, code_wait);
        if p == 0 {
            b.sched(shr(41, code + 1, 8), 1, 7, 0);
            b.sched(imad_wide(30, 23, 47, 24), 1, 7, 0);
        } else {
            b.sched(shr(41, code + 1, 8), 2, 7, 0);
        }
        for j in 0..8u8 {
            let src = if j % 4 < 2 { code + j / 4 } else { 40 + j / 4 };
            let reuse = u8::from(j % 2 == 0);
            b.sched_reuse(
                lop3(56 + j, src, 2 + j % 2, 4 + j % 2, 0xea),
                1,
                7,
                0,
                reuse,
            );
        }
        for j in 0..8u8 {
            b.issue(packed(0x8000_0000_0000_7230, 56 + j, 56 + j, 44 + j % 2));
        }

        if p == 0 {
            // Distribute the single G128 FP32 scale across accumulator lanes once per G128.
            b.sched(half_to_float(52, 42), 8, 7, 4); // wait SB2
            b.load(shuffle_bfly(53, 52, 1), 2);
            b.wait(4);
            b.setup(mask(50, 15, 1));
            b.compare(2, Compare::Eq, 50, RZ);
            b.setup(mov(50, 52));
            b.setup(mov(52, 53).pred(2, true));
            b.setup(mov(53, 50).pred(2, true));
            b.load(shuffle_bfly(54, 52, 16), 2);
            b.load(shuffle_bfly(55, 53, 16), 2);
            b.wait(4);
            b.setup(mask(50, 15, 16));
            b.compare(2, Compare::Eq, 50, RZ);
            for i in 0..2u8 {
                b.setup(mov(51, 52 + i));
                b.setup(mov(52 + i, 54 + i).pred(2, true));
                b.setup(mov(54 + i, 51).pred(2, true));
            }
        }

        for (pass, (a_base, sb_wait)) in [(64u8, 16u8), (72u8, 32u8)].into_iter().enumerate() {
            for k4 in 0..4u8 {
                for s in 0..4u8 {
                    let d = 88 + 2 * s;
                    let add = if p == 0 && pass == 0 && k4 == 0 { RZ } else { d };
                    let wait_mask = if k4 == 0 && s == 0 { sb_wait } else { 0 };
                    let ctrl = ControlCode {
                        stall: 2,
                        write_sb: if s == 3 { 3 } else { 7 },
                        wait_mask,
                        reuse_or_mark: voltasass_core::ReuseOrMark::Reuse(
                            u8::from(s < 3) | (u8::from(s < 3) << 1),
                        ),
                        ..Default::default()
                    };
                    let mut i = hmma884(s, d, a_base + 2 * k4, 56 + 2 * k4, add)
                        .control(ctrl)
                        .unwrap();
                    i.hi |= 1 << 45;
                    b.0.push(i);
                }
                b.wait(8);
            }
        }

        // Refill this panel's code registers for the next G128.
        b.load(
            ldg_hint(
                code,
                30,
                Width::B64,
                Scope::Gpu,
                i32::from(panel_offset(p, k32)),
                CacheHint::EvictFirst,
            )
            .pred(6, false),
            bank,
        );
    }

    // Apply the G128 FP32 scale once per G128 group into R80..R87.
    for i in 0..8u8 {
        let scale = 52 + (i & 1) + ((i & 4) >> 1);
        b.sched(ffma(80 + i, 88 + i, scale, 80 + i), 1, 7, 0);
    }

    b.sched(mov(20, 21), 1, 7, 0);
    let back = b.placeholder();
    b.patch(back, top, 6);

    b.patch(empty, b.pos(), 0);

    let out_base = if warps > 1 {
        b.sched(nop(), 6, 7, 0);
        b.setup(mad(18, 12, 16, RZ));
        b.setup(mad(18, 16, 512, 18));
        store(&mut b, shared4(false, 80, 18, 0));
        store(&mut b, shared4(false, 84, 18, 512));
        b.sched(bar_sync(), 5, 7, 4);
        b.compare(0, Compare::Ne, 16, RZ);
        b.setup(exit().pred(0, false));
        b.setup(mad(18, 15, 16, RZ));
        b.load(shared4(true, 64, 18, 0), 0);
        b.load(shared4(true, 68, 18, 512), 1);
        b.wait(3);
        for base in (1..warps).step_by(4) {
            let count = (warps - base).min(4) as u8;
            for j in 0..count {
                let w = base + u16::from(j);
                b.load(shared4(true, 32 + j * 8, 18, 1024 * w), 0);
                b.load(shared4(true, 36 + j * 8, 18, 1024 * w + 512), 1);
            }
            b.wait(3);
            for j in 0..count {
                for i in 0..8u8 {
                    b.issue(fadd(64 + i, 64 + i, 32 + j * 8 + i));
                }
            }
        }
        b.sched(nop(), 6, 7, 0);
        64u8
    } else {
        b.sched(nop(), 6, 7, 0);
        80u8
    };

    b.setup(mask(18, 15, 1));
    b.setup(iadd3(17, 17, 18, RZ)); // C base row
    b.setup(mask(18, 15, 12));
    b.setup(mask(19, 15, 2));
    b.setup(mad(19, 18, 2, 19));
    b.setup(mad(19, 13, 32, 19)); // C base col
    b.setup(mov32i(46, 4));
    for pair in 0..2u8 {
        b.setup(iadd_imm(20, 17, i32::from(pair) * 2));
        b.compare(1, Compare::Lt, 20, 8);
        b.setup(imad(20, 20, 9, 19));
        b.setup(imad_wide(30, 20, 46, 6));
        for half in 0..2u8 {
            let mut i =
                stg(30, out_base + pair * 2 + half * 4, Width::B64, Scope::Gpu).pred(1, false);
            i.lo |= u64::from(half) * 16 << 40;
            store(&mut b, i);
        }
        b.wait(4);
    }
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}

/// Optimized small-M (M <= 8) HMMA.884 kernel with full cross-G128 weight
/// prefetching (8 x LDG.E.64.EF in flight), 2-bank accumulator folding (zero
/// inner-loop HMMA wait barriers), tile-based G128 XOR permutation, and
/// optional single-kernel Inter-CTA Split-K via `RED.E.ADD.F32.FTZ.RN`.
/// Requires `N % 32 == 0` and `M <= 8`.
/// Grid: `(N / 32, splits, 1)`, block: `(warps * 32, 1, 1)`.
/// When `splits > 1`, caller must zero-initialize `c[0..M*N]` before launch.
pub(crate) fn build_hmma_small_m(warps: u16, splits: u32, k32: bool) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(warps, 1 | 2 | 4 | 8 | 16) && (1..=16).contains(&splits));
    let atomic_reduce = splits > 1;
    let m = KernelManifest {
        name: if atomic_reduce {
            "w4a16_qpn_hmma_small_m_atomic"
        } else {
            "w4a16_qpn_hmma_small_m"
        }
        .into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("c"),
            KernelParam::u32("m"),
            KernelParam::u32("n"),
            KernelParam::u32("pk"),
            KernelParam::u32("code_bytes"),
        ],
        // R0..R111 used; V100 reserves top 2 counted registers.
        reg_count: 114,
        static_shared_bytes: if warps > 1 {
            1024 * u32::from(warps)
        } else {
            0
        },
        dynamic_shared_bytes: 0,
        named_barriers: u32::from(warps > 1),
        max_threads_per_block: u32::from(warps) * 32,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9, 10, 11])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.issue(mov_cbank(r, off));
        if size == 8 {
            b.issue(mov_cbank(r + 1, off + 4));
        }
    }
    b.load(s2r(12, Special::TidX), 0);
    b.load(s2r(13, Special::CtaidX), 1);
    b.load(ctaid_y(43), 2);
    for (r, v) in [
        (44, 0x64086408),
        (45, 0x54805480),
        (34, 1),
        (35, 2),
        (47, 16),
    ] {
        b.issue(mov32i(r, v));
    }
    // Zero A fragment banks (R64..R79) and 2 accumulator banks (R80..R95).
    for r in 64..96 {
        b.issue(mov32i(r, 0));
    }
    b.wait(7);
    b.setup(mask(15, 12, 31)); // lane
    b.setup(shr(16, 12, 5)); // warp
    b.setup(mask(17, 15, 16));
    b.setup(shr(17, 17, 2)); // (lane & 16) / 4 (0 or 4)
    if !atomic_reduce {
        b.setup(mad(17, 43, 8, 17)); // CtaidY * 8 + (lane & 16) / 4
    }
    b.setup(mask(18, 15, 3));
    b.setup(iadd3(18, 18, 17, RZ)); // A fragment row (CtaidY*8 + 0..7)
    b.compare(1, Compare::Lt, 18, 8); // P1: row < M
    b.setup(imad(19, 18, 10, RZ)); // row * pk
    b.setup(imad_wide(28, 19, 35, 2)); // a_base = a + 2 * row * pk

    // R24:R25 = tile + lane code base; R26:R27 = tile + lane scale base.
    b.setup(imad(18, 13, 10, RZ)); // tile * pk
    b.setup(mad(19, 15, if k32 { 16 } else { 8 }, RZ));
    b.setup(mad(19, 18, 16, 19));
    b.setup(imad_wide(24, 19, 34, 4)); // code_base
    b.setup(shr(18, 18, 1));
    b.setup(iadd3(18, 18, 15, 15));
    b.setup(imad_wide(26, 11, 34, 4));
    b.setup(imad_wide(26, 18, 34, 26)); // scale_base

    // Initial logical k = (split_y * warps + warp) * 128.
    let total_splits = splits * u32::from(warps);
    let stride = (128 * total_splits) as i32;
    if atomic_reduce {
        b.setup(mad(20, 43, u32::from(warps), 16));
        b.setup(mad(20, 20, 128, RZ));
    } else {
        b.setup(mad(20, 16, 128, RZ));
    }

    // Tile-based G128 XOR permutation mask (power-of-two safe for pk).
    b.setup(iadd_imm(22, 10, -1));
    b.setup(lop3(22, 10, 22, RZ, 0x3c)); // pk ^ (pk - 1)
    b.setup(shr(22, 22, 1));
    b.setup(mad(19, 13, 128, RZ));
    b.setup(lop3(22, 22, 19, RZ, 0xc0)); // xor_mask
    b.setup(lop3(23, 20, 22, RZ, 0x3c)); // phys_k

    for (r, v) in [
        (2, 0x000f000f),
        (3, 0x00f000f0),
        (4, 0x64006400),
        (5, 0x54005400),
    ] {
        b.issue(mov32i(r, v));
    }

    b.compare(0, Compare::Ge, 20, 10);
    let empty = b.placeholder();

    // Pre-issue all 8 K16 weight panels.
    b.setup(imad_wide(30, 23, 47, 24));
    for p in 0..8u8 {
        b.load(
            ldg_offset(96 + 2 * p, 30, Width::B64, panel_offset(p, k32)),
            p % 2,
        );
    }

    let fetch_a = |b: &mut Code, p: u8| {
        let bank = p % 2;
        let a_dst = 64 + 8 * bank;
        for h in 0..2u8 {
            let mut load = ldg_offset(
                a_dst + 4 * h,
                48,
                Width::B128,
                u16::from(p) * 32 + u16::from(h) * 16,
            )
            .pred(1, false);
            // LDG.E.128.CONSTANT.SYS
            load.hi = (load.hi & !0xe000) | 0x6000;
            b.load(load, 4 + bank);
        }
    };

    let top = b.pos();
    b.sched(imad_wide(48, 23, 35, 28), 1, 7, 0); // a_ptr = a_base + 2 * phys_k
    b.sched(shr(18, 23, 1), 1, 7, 0); // phys_k / 2
    b.sched(iadd_imm(21, 20, stride), 4, 7, 0); // next_k
    b.sched(imad_wide(32, 18, 34, 26), 1, 7, 0); // scale_ptr
    b.sched(isetp_u32(6, Compare::Lt, 21, 10), 1, 7, 0); // P6: next_k < pk
    b.sched(lop3(23, 21, 22, RZ, 0x3c), 4, 7, 0); // next_phys_k
    b.load(ldg_u16(42, 32), 2); // scale on SB2
    fetch_a(&mut b, 0);

    for p in 0..8u8 {
        if p + 1 < 8 {
            fetch_a(&mut b, p + 1);
        }
        let bank = p % 2;
        let code = 96 + 2 * p;
        let a_reg_base = 64 + 8 * bank;
        let code_wait = if p < 2 { 1 << p } else { 0 };
        b.sched(shr(40, code, 8), 1, 7, code_wait);
        if p == 0 {
            b.sched(shr(41, code + 1, 8), 1, 7, 0);
            b.sched(mad(42, 42, 0x10001, RZ), 1, 7, 4); // wait SB2 for scale
                                                        // SB0 has returned, so R30:R31 is safe to update for the next G128.
            b.sched(imad_wide(30, 23, 47, 24), 1, 7, 0);
        } else {
            b.sched(shr(41, code + 1, 8), 2, 7, 0);
        }
        for j in 0..8u8 {
            let src = if j % 4 < 2 { code + j / 4 } else { 40 + j / 4 };
            let reuse = u8::from(j % 2 == 0);
            b.sched_reuse(
                lop3(56 + j, src, 2 + j % 2, 4 + j % 2, 0xea),
                1,
                7,
                0,
                reuse,
            );
        }
        for j in 0..8u8 {
            b.issue(packed(0x8000_0000_0000_7230, 56 + j, 56 + j, 44 + j % 2));
        }
        for j in 0..8u8 {
            let reuse = u8::from(j < 7) << 1;
            b.sched_reuse(packed(0x7232, 56 + j, 56 + j, 42), 1, 7, 0, reuse);
        }
        for k4 in 0..4u8 {
            let acc_base = 80 + 8 * (k4 % 2);
            for s in 0..4u8 {
                let d = acc_base + 2 * s;
                let wait_mask = if k4 == 0 && s == 0 {
                    1 << (4 + bank)
                } else {
                    0
                };
                let ctrl = ControlCode {
                    stall: 2,
                    write_sb: 7,
                    wait_mask,
                    reuse_or_mark: voltasass_core::ReuseOrMark::Reuse(
                        u8::from(s < 3) | (u8::from(s < 3) << 1),
                    ),
                    ..Default::default()
                };
                let mut i = hmma884(s, d, a_reg_base + 2 * k4, 56 + 2 * k4, d)
                    .control(ctrl)
                    .unwrap();
                i.hi |= 1 << 45;
                b.0.push(i);
            }
        }
        // Refill this panel's code registers for the next G128.
        b.load(
            ldg_hint(
                code,
                30,
                Width::B64,
                Scope::Gpu,
                i32::from(panel_offset(p, k32)),
                CacheHint::EvictFirst,
            )
            .pred(6, false),
            bank,
        );
    }
    b.sched(mov(20, 21), 1, 7, 0);
    let back = b.placeholder();
    b.patch(back, top, 6);

    b.patch(empty, b.pos(), 0);
    // Drain last HMMA then fold the 2 accumulator banks into R80..R87.
    b.sched(nop(), 12, 7, 0);
    for i in 0..8u8 {
        b.issue(fadd(80 + i, 80 + i, 88 + i));
    }

    let out_base = if warps > 1 {
        b.sched(nop(), 6, 7, 0);
        b.setup(mad(18, 12, 16, RZ));
        b.setup(mad(18, 16, 512, 18));
        store(&mut b, shared4(false, 80, 18, 0));
        store(&mut b, shared4(false, 84, 18, 512));
        b.sched(bar_sync(), 5, 7, 4);
        b.compare(0, Compare::Ne, 16, RZ);
        b.setup(exit().pred(0, false));
        b.setup(mad(18, 15, 16, RZ));
        b.load(shared4(true, 64, 18, 0), 0);
        b.load(shared4(true, 68, 18, 512), 1);
        b.wait(3);
        for base in (1..warps).step_by(4) {
            let count = (warps - base).min(4) as u8;
            for j in 0..count {
                let w = base + u16::from(j);
                b.load(shared4(true, 32 + j * 8, 18, 1024 * w), 0);
                b.load(shared4(true, 36 + j * 8, 18, 1024 * w + 512), 1);
            }
            b.wait(3);
            for j in 0..count {
                for i in 0..8u8 {
                    b.issue(fadd(64 + i, 64 + i, 32 + j * 8 + i));
                }
            }
        }
        b.sched(nop(), 6, 7, 0);
        64u8
    } else {
        b.sched(nop(), 6, 7, 0);
        80u8
    };

    b.setup(mask(18, 15, 1));
    b.setup(iadd3(17, 17, 18, RZ)); // C base row
    b.setup(mask(18, 15, 12));
    b.setup(mask(19, 15, 2));
    b.setup(mad(19, 18, 2, 19));
    b.setup(mad(19, 13, 32, 19)); // C base col
    b.setup(mov32i(46, 4));
    for pair in 0..2u8 {
        b.setup(iadd_imm(20, 17, i32::from(pair) * 2));
        b.compare(1, Compare::Lt, 20, 8);
        b.setup(imad(20, 20, 9, 19));
        b.setup(imad_wide(30, 20, 46, 6));
        if atomic_reduce {
            for half in 0..2u8 {
                for col in 0..2u8 {
                    let off = i32::from(half) * 16 + i32::from(col) * 4;
                    let src = out_base + pair * 2 + half * 4 + col;
                    store(&mut b, red_add_f32(30, src, off).pred(1, false));
                }
            }
            b.wait(4);
        } else {
            for half in 0..2u8 {
                let mut i =
                    stg(30, out_base + pair * 2 + half * 4, Width::B64, Scope::Gpu).pred(1, false);
                i.lo |= u64::from(half) * 16 << 40;
                store(&mut b, i);
            }
            b.wait(4);
        }
    }
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}

#[cfg(test)]
#[test]
fn disassemble_dispatch_variants() {
    for k32 in [false, true] {
        disassemble_layout(k32);
    }
}

#[cfg(test)]
fn disassemble_layout(k32: bool) {
    for nacc in [1, 2, 4] {
        for bulk in [false, true] {
            let (_, image) = build_hmma(nacc, bulk, k32);
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("hmma-{nacc}-{bulk}-{}.cubin", std::process::id()));
            std::fs::write(&path, image).unwrap();
            let out = std::process::Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                out.status.success() && out.stderr.is_empty(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let text = String::from_utf8_lossy(&out.stdout);
            // Check the static ratio per emitted dequant path. This catches
            // a duplicated unpack per tile even when numerical tests pass.
            let panels = text.matches("HMUL2").count() / 8;
            assert!(panels > 0 && text.contains(".reuse"));
            for step in 0..4 {
                assert_eq!(
                    text.matches(&format!("HMMA.884.F32.F32.STEP{step}"))
                        .count(),
                    panels * 4 * usize::from(nacc)
                );
            }
        }
    }
    // Also verify the tiled multi-N shared-A kernels disassemble cleanly.
    for k_splits in [1u8, 2] {
        let (_, image) = build_hmma_tiled(k_splits, k32);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "hmma-tiled-{k_splits}-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, image).unwrap();
        let out = std::process::Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.contains("STS") && text.contains("LDS.128") && text.contains(".reuse"),
            "k_splits={k_splits}: STS={} LDS.128={} reuse={}",
            text.contains("STS"),
            text.contains("LDS.128"),
            text.contains(".reuse")
        );
        for step in 0..4 {
            assert_eq!(
                text.matches(&format!("HMMA.884.F32.F32.STEP{step}"))
                    .count(),
                9 * 4 * 4
            );
        }
    }
    // Verify small-M HMMA kernels (single-stage and atomic split-K) disassemble cleanly.
    for (w, s) in [(4u16, 1u32), (8, 1), (4, 5)] {
        let (_, image) = build_hmma_small_m(w, s, k32);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("hmma-small-w{w}-s{s}-{}.cubin", std::process::id()));
        std::fs::write(&path, image).unwrap();
        let out = std::process::Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("LDG.E.EF.64.GPU") && text.contains(".reuse"));
        if s > 1 {
            assert!(text.contains("RED.E.ADD.F32.FTZ.RN"));
        }
        for step in 0..4 {
            assert_eq!(
                text.matches(&format!("HMMA.884.F32.F32.STEP{step}"))
                    .count(),
                8 * 4
            );
        }
    }
    if k32 {
        for w in [4u16, 8] {
            let (_, image) = build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(w);
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("hmma-small-comp-w{w}-{}.cubin", std::process::id()));
            std::fs::write(&path, image).unwrap();
            let out = std::process::Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                out.status.success() && out.stderr.is_empty(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(text.contains("LDG.E.EF.64.GPU") && text.contains("SHFL.BFLY"));
            for step in 0..4 {
                assert_eq!(
                    text.matches(&format!("HMMA.884.F32.F32.STEP{step}"))
                        .count(),
                    8 * 4 * 2
                );
            }
        }
    }
}
