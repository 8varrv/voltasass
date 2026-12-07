//! Eight warps each accumulate four-by-two independent 16x16 products.
//! Four rolling A tuples and two alternating banks of B tuples feed HMMA.
use super::*;
use voltasass_core::ReuseOrMark;

fn xor_imm(d: u8, a: u8, val: u32) -> Instruction {
    imm(lop3(d, a, 0, RZ, 0x3c), val)
}

// Vector number: (row/16)*64 + (row&4)*8 + v*8
//              + (((row&3) | ((row&8)/2)) ^ (2*v)).
fn row_address(b: &mut Code, d: u8, r: u8) {
    b.setup(mask(50, r, 0x70));
    b.setup(mask(51, r, 4));
    b.setup(mask(52, r, 8));
    b.setup(mask(d, r, 3));
    b.setup(shr(52, 52, 1));
    b.setup(iadd3(d, d, 52, RZ));
    b.setup(mad(d, 51, 8, d));
    b.setup(mad(d, 50, 4, d));
    b.setup(mad(d, d, 16, RZ));
}

fn advance(b: &mut Code) {
    for r in [0, 2, 4, 6] {
        b.op(imm(imad_wide(r, 125, 0, r), 64), 2, 7, 7, 0);
    }
}

fn fetch(b: &mut Code, i: u8, pred: Option<u8>) {
    let ld = ldg(44 + 4 * i, 2 * i, Width::B128, Scope::Gpu);
    b.op(pred.map_or(ld, |p| ld.pred(p, false)), 1, 0, 7, 0);
}

fn stage(b: &mut Code, guarded: bool) {
    for i in 0..4 {
        let st = shared(false, 44 + 4 * i, 11, 4096 * u32::from(i));
        b.op(
            if guarded { st.pred(0, false) } else { st },
            1,
            7,
            4,
            u8::from(i == 0),
        );
    }
}

fn fragments(b: &mut Code, base: u8, guarded: bool, wait: u8) {
    for i in 0..6 {
        let ld = shared(
            true,
            base + 4 * i,
            if i < 4 { 9 } else { 10 },
            1024 * u32::from(i % 4),
        );
        b.op(
            if guarded { ld.pred(0, false) } else { ld },
            1,
            1,
            7,
            if i == 0 { wait } else { 0 },
        );
    }
}

fn step(b: &mut Code, h: Instruction, final_step: bool, wait_mask: u8) {
    let mut op = h
        .control(ControlCode {
            stall: 2,
            write_sb: if final_step { 5 } else { 7 },
            wait_mask,
            reuse_or_mark: ReuseOrMark::Reuse(0b011),
            ..ControlCode::default()
        })
        .unwrap();
    // Preserve the keep-current-warp scheduling bit used by ptxas' adjacent
    // HMMA steps. The core encoder couples this bit to its mark union; on
    // native HMMA cuobjdump decodes both source reuse flags independently.
    op.hi |= 1 << 45;
    b.0.push(op);
}

pub(super) fn program() -> (KernelManifest, Vec<Instruction>) {
    let tile = 128;
    let m = KernelManifest {
        name: format!("hmma_gemm_{tile}x{tile}x32"),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("b"),
            KernelParam::ptr("c"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
        ],
        reg_count: 128,
        static_shared_bytes: 32768,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 256,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.setup(mov_cbank(r, off));
        if size == 8 {
            b.setup(mov_cbank(r + 1, off + 4));
        }
    }
    b.op(s2r(16, Special::TidX), 1, 0, 7, 0);
    b.op(s2r(17, Special::CtaidX), 1, 0, 7, 0);
    let mut by = s2r(18, Special::CtaidX);
    by.hi += 1 << 8;
    b.op(by, 1, 0, 7, 0);
    b.wait(1);
    b.setup(mad(17, 17, tile, RZ));
    b.setup(mad(18, 18, tile, RZ));
    b.setup(shr(19, 16, 2));
    b.setup(mask(20, 16, 3));
    row_address(&mut b, 32, 19);
    b.setup(mad(21, 20, 32, RZ));
    b.setup(lop3(32, 32, 21, RZ, 0x3c));
    b.setup(mad(32, 20, 128, 32));
    b.setup(mad(21, 20, 8, RZ));
    for (lo, origin) in [(10, 18), (12, 17)] {
        b.setup(iadd3(lo, origin, 19, RZ));
        b.setup(imad(lo, lo, 9, 21));
        b.setup(mad(lo + 1, 9, tile / 2, lo));
    }
    b.setup(mask(19, 16, tile));
    b.setup(shr(19, 19, 1));
    b.setup(mask(20, 16, tile - 32));
    b.setup(mask(21, 16, 8));
    b.setup(iadd3(19, 19, 21, RZ));
    b.setup(mask(21, 16, 4));
    b.setup(mad(20, 21, 2, 20));
    b.setup(mask(21, 16, 16));
    b.setup(shr(21, 21, 2));
    b.setup(iadd3(19, 19, 21, RZ));
    b.setup(mask(22, 16, 3));
    b.setup(iadd3(23, 19, 22, RZ));
    b.setup(iadd3(24, 20, 22, 21));
    row_address(&mut b, 33, 23);
    row_address(&mut b, 34, 24);
    b.setup(iadd_imm(34, 34, (tile * 64) as i32));
    b.setup(mask(21, 16, 1));
    b.setup(iadd3(19, 19, 18, 21));
    b.setup(mask(21, 16, 2));
    b.setup(iadd3(20, 20, 17, 21));
    b.setup(imad(35, 19, 8, 20));
    b.setup(mov32i(1, 2));
    for i in 0..4 {
        b.op(
            imad_wide(40 + 2 * i, 10 + i, 1, if i < 2 { 2 } else { 4 }),
            2,
            7,
            7,
            0,
        );
    }
    b.setup(mov(124, 9));
    b.setup(mov32i(125, 1));
    b.setup(mov(8, 35));
    b.setup(mov(9, 33));
    b.setup(mov(10, 34));
    b.setup(mov(11, 32));
    for r in 0..8 {
        b.op(mov(r, 40 + r), 1, 7, 7, 0);
    }
    b.setup(nop());
    for i in 0..4 {
        fetch(&mut b, i, None);
    }
    for r in 60..124 {
        b.op(mov32i(r, 0), 1, 7, 7, 0);
    }
    stage(&mut b, false);
    b.op(bar_sync(), 5, 7, 7, 16);
    fragments(&mut b, 12, false, 0);
    let top = b.0.len();
    b.setup(iadd_imm(124, 124, -32));
    b.op(isetp_u32(0, Compare::Ne, 124, RZ), 2, 7, 7, 0);
    advance(&mut b);
    for i in 0..4 {
        fetch(&mut b, i, Some(0));
    }
    b.op(xor_imm(11, 11, 16384), 2, 7, 7, 0);
    for v in 0..4 {
        let (base, next) = if v % 2 == 0 { (28, 36) } else { (36, 28) };
        let delta = [160, 480, 160, 480 ^ (tile * 128)][v];
        let guard = |i: Instruction| if v == 3 { i.pred(0, false) } else { i };
        for y in 0..4 {
            let slot = (y + v as u8) % 4;
            for kk in [0, 2] {
                if y == 0 && kk == 2 {
                    // Previous LDS must have captured R9 (read SB3). Allow
                    // the B address to settle before the first dependent LDS.
                    b.op(xor_imm(9, 9, delta), 2, 7, 7, 8);
                    b.op(xor_imm(10, 10, delta), 8, 7, 7, 0);
                    if v == 2 {
                        stage(&mut b, true);
                    }
                    if v == 3 {
                        b.op(bar_sync(), 5, 7, 7, 16);
                    }
                    for x in 0..2 {
                        b.op(
                            guard(shared(true, next + 4 * x, 10, 1024 * u32::from(x))),
                            1,
                            2,
                            7,
                            0,
                        );
                    }
                }
                for x in 0..2 {
                    for s in 0..4 {
                        let d = 60 + 8 * (2 * y + x) + 2 * s;
                        let op = hmma884(s, d, 12 + 4 * slot + kk, base + 4 * x + kk, d);
                        let wait = if kk == 0 && x == 0 && s == 0 {
                            if y == 0 {
                                2 | 4
                            } else if y == 2 {
                                16
                            } else {
                                0
                            }
                        } else {
                            0
                        };
                        step(&mut b, op, kk == 2 && y == 3 && x == 1 && s == 3, wait);
                    }
                }
            }
            // Row y is dead in this K8. Its vector slot becomes row y-1
            // of the *next* K8. In particular next row zero is ready two
            // full row products before it is needed. The last load (row
            // two) has its own completion dependency and isn't waited on
            // until row two consumes it. No extra accumulator registers.
            b.op(
                guard(shared(
                    true,
                    12 + 4 * slot,
                    9,
                    1024 * u32::from((y + 3) % 4),
                )),
                1,
                if y == 3 { 4 } else { 1 },
                3,
                0,
            );
        }
    }
    for i in &mut b.0[top..] {
        i.hi |= 1 << 45;
    }
    b.op(
        bra((top as i64 - b.0.len() as i64 - 1) * 16).pred(0, false),
        5,
        7,
        7,
        0,
    );
    b.wait(32);
    b.setup(mov(35, 8));
    b.setup(mov_cbank(6, (PARAM_CBANK_BASE + 16) as u16));
    b.setup(mov_cbank(7, (PARAM_CBANK_BASE + 20) as u16));
    b.setup(mov_cbank(8, (PARAM_CBANK_BASE + 24) as u16));
    b.setup(mov32i(1, 4));
    for y in 0..4 {
        for s in 0..2 {
            b.setup(mad(10, 8, u32::from(16 * y + 2 * s), 35));
            b.setup(imad_wide(14, 10, 1, 6));
            for x in 0..2 {
                for h in 0..2 {
                    let d = 60 + 8 * (2 * y + x) + 2 * s + 4 * h;
                    let mut st = stg(14, d, Width::B64, Scope::Gpu);
                    st.lo |= u64::from(64 * x + 16 * h) << 40;
                    b.op(st, 1, 7, 4, 0);
                }
            }
            b.wait(16);
        }
    }
    b.setup(exit());
    (m, b.0)
}
