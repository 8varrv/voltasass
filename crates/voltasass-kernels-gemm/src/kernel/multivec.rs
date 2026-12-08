//! One thread shares a K32 panel and its decoded weights across all activation rows.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Output {
    Plain,
    Paired,
    Hc,
}
impl Output {
    pub(crate) fn rows(self) -> u32 {
        match self {
            Self::Plain => 32,
            Self::Paired => 16,
            Self::Hc => 4,
        }
    }
}

// Four independent FP32 accumulators per vector, then one running scaled sum,
// aligned address pairs and an aligned octet of FP32 activation registers.
struct Tile(u8);
impl Tile {
    fn acc(&self, v: u8) -> u8 {
        64 + 4 * v
    }
    fn sum(&self, v: u8) -> u8 {
        64 + 4 * self.0 + v
    }
    fn addr(&self, v: u8) -> u8 {
        (64 + 5 * self.0).next_multiple_of(2) + 2 * v
    }
    fn x(&self, v: u8) -> u8 {
        self.addr(self.0).next_multiple_of(4) + 8 * v
    }
}

fn store_shared(b: &mut Code, addr: u8, src: u8, offset: u32) {
    let mut i = sts(addr, src);
    i.lo |= u64::from(offset) << 40;
    b.setup(i);
}

// R12 is the group start in elements and R14 is the code address.
// The cold path handles unaligned, contiguous logical-K rows without overreads.
fn dot_group(b: &mut Code, t: &Tile, hc: bool, scalar: bool) {
    for panel in 0..4u16 {
        b.load(ldg_offset(32, 14, Width::B128, panel * 512), 0);
        for word in 0..4u8 {
            let offset = panel * 128 + u16::from(word) * 32;
            for v in 0..t.0 {
                let a = t.addr(v);
                let dest = t.x(v);
                if scalar {
                    for j in 0..8 {
                        b.setup(iadd_imm(36, 12, i32::from(offset / 4 + j)));
                        b.compare(3, Compare::Lt, 36, 20);
                        b.setup(mov32i(dest + j as u8, 0));
                        b.load(
                            ldg_offset(dest + j as u8, a, Width::B32, offset + 4 * j)
                                .pred(3, false),
                            1,
                        );
                    }
                } else {
                    for j in 0..2 {
                        b.load(
                            ldg_offset(dest + 4 * j, a, Width::B128, offset + 16 * u16::from(j)),
                            1,
                        );
                    }
                }
            }
            let src = 32 + word;
            b.sched(shr(36, src, 8), 4, 7, u8::from(word == 0));
            for j in 0..4u8 {
                b.issue(insert_masked(
                    40 + j,
                    if j < 2 { src } else { 36 },
                    NIBBLE_MASKS[usize::from(j % 2)],
                    44 + j % 2,
                ));
            }
            for j in 0..4u8 {
                b.issue(half_diff_f32(48 + j, 40 + j, true, 46 + j % 2));
            }
            for j in 0..4u8 {
                b.issue(half_diff_f32(40 + j, 40 + j, false, 46 + j % 2));
            }
            b.wait(2);
            for i in 0..8u8 {
                for v in 0..t.0 {
                    let acc = t.acc(v) + i % 4;
                    let weight = if i < 4 { 40 + i } else { 48 + i % 4 };
                    b.issue(ffma(
                        acc,
                        weight,
                        t.x(v) + PI[usize::from(i)] as u8,
                        if (hc || panel == 0) && word == 0 && i < 4 {
                            RZ
                        } else {
                            acc
                        },
                    ));
                }
            }
        }
        if hc || panel == 3 {
            b.setup(nop());
            for v in 0..t.0 {
                let a = t.acc(v);
                b.sched(fadd(a, a, a + 2), 1, 7, 0);
                b.sched(fadd(a + 1, a + 1, a + 3), 4, 7, 0);
                // The shared-store operand needs a longer producer delay than FFMA.
                b.sched(fadd(a, a, a + 1), if hc { 12 } else { 4 }, 7, 0);
                if hc {
                    store_shared(b, 38, a, 1024 * (1 + u32::from(panel) + 4 * u32::from(v)));
                } else {
                    b.setup(ffma(t.sum(v), a, 29, t.sum(v)));
                }
            }
        }
    }
}

pub(crate) fn build(m: u32, out: Output) -> (KernelManifest, Vec<u8>) {
    assert!((1..=8).contains(&m));
    let t = Tile(m as u8);
    let rows = out.rows();
    let hc = out == Output::Hc;
    let paired = out == Output::Paired;
    let threads = if paired { 128 } else { 256 };
    let manifest = KernelManifest {
        name: format!(
            "w4a16_qpn_k32_multivec_{}_m{m}",
            match out {
                Output::Plain => "gemv",
                Output::Paired => "paired_swiglu",
                Output::Hc => "hc_down",
            }
        ),
        params: vec![
            KernelParam::ptr("x"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("y"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
            KernelParam::u32("code_bytes"),
            KernelParam::u32("pk"),
        ],
        reg_count: u32::from(t.x(t.0)) + 2,
        static_shared_bytes: if hc {
            1024 * (1 + 4 * m)
        } else {
            threads * 4 * m
        },
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: threads,
    };
    let mut b = Code::default();
    for ((offset, size), reg) in layout_kernel_params(&manifest.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 19, 20, 24, 21])
    {
        let offset = (PARAM_CBANK_BASE + offset) as u16;
        b.issue(mov_cbank(reg, offset));
        if size == 8 {
            b.issue(mov_cbank(reg + 1, offset + 4));
        }
    }
    b.load(s2r(30, Special::CtaidX), 0);
    b.load(s2r(31, Special::TidX), 1);
    for (r, value) in [
        (25, 1),
        (26, 4),
        (27, 16),
        (44, 0x64006400),
        (45, 0x54005400),
        (46, 0x6408),
        (47, 0x5480),
    ] {
        b.issue(mov32i(r, value));
    }
    b.wait(3);
    b.setup(shr(22, 30, (32 / rows).trailing_zeros() as u8));
    b.setup(mask(23, 30, 32 / rows - 1));
    b.setup(mask(36, 31, rows - 1));
    b.setup(mad(23, 23, rows, 36)); // physical lane in the QPN tile
    b.setup(mask(36, 23, 12));
    b.setup(mad(37, 22, 32, RZ));
    b.setup(mad(37, 36, 2, 37));
    b.setup(shr(36, 23, 4));
    b.setup(mad(37, 36, 4, 37));
    b.setup(mask(36, 23, 3));
    b.setup(iadd3(37, 37, 36, RZ)); // logical row, retained through epilogue
    b.compare(1, Compare::Lt, 37, 19);
    if paired {
        b.setup(shr(36, 37, 1));
        b.setup(shr(19, 19, 1));
        b.setup(imad_wide(6, 36, 26, 6));
    } else {
        b.setup(imad_wide(6, 37, 26, 6));
    }
    b.setup(imad(36, 22, 21, RZ)); // tile * padded K
    b.setup(iadd3(8, 36, 23, RZ));
    b.setup(imad_wide(8, 8, 27, 4));
    b.setup(imad_wide(10, 24, 25, 4));
    b.setup(shr(36, 36, 1));
    b.setup(iadd3(36, 36, 23, 23));
    b.setup(imad_wide(10, 36, 25, 10));
    b.setup(mad(38, 31, 4, RZ)); // shared byte offset
    b.setup(shr(18, 31, rows.trailing_zeros() as u8));
    if !hc {
        b.setup(mask(36, 22, 7));
        b.setup(lop3(18, 18, 36, RZ, 0x3c)); // serial G128 residue permutation
        for v in 0..t.0 {
            b.issue(mov32i(t.sum(v), 0));
        }
    }
    b.setup(shr(39, 21, 7)); // G128 count
    let group = b.pos();
    b.compare(0, Compare::Ge, 18, 39);
    let empty = b.placeholder();
    b.setup(mad(12, 18, 128, RZ));
    b.setup(mad(36, 18, 2048, RZ));
    b.setup(imad_wide(14, 36, 25, 8));
    b.setup(mad(36, 18, 64, RZ));
    b.setup(imad_wide(16, 36, 25, 10));
    b.load(ldg_u16(28, 16), 2);
    b.setup(imad_wide(t.addr(0), 12, 26, 2));
    for v in 1..t.0 {
        b.setup(imad_wide(t.addr(v), 20, 26, t.addr(v - 1)));
    }
    b.sched(half_to_float(29, 28), 8, 7, 4);
    if hc {
        store_shared(&mut b, 38, 29, 0);
    }
    let tail = if hc {
        None
    } else {
        b.compare(0, Compare::Ne, 20, 21);
        Some(b.placeholder())
    };
    dot_group(&mut b, &t, hc, false);
    if let Some(tail) = tail {
        let skip = b.placeholder();
        b.patch(tail, b.pos(), 0);
        dot_group(&mut b, &t, false, true);
        b.patch(skip, b.pos(), 7);
    }
    if !hc {
        b.setup(iadd_imm(18, 18, 8));
        let again = b.placeholder();
        b.patch(again, group, 7);
    }
    b.patch(empty, b.pos(), 0);
    if hc {
        hc_reduce(&mut b, &t);
    } else {
        regular_reduce(&mut b, &t, threads, paired);
    }
    for v in 0..t.0 {
        let sum = t.sum(v);
        if paired {
            silu(&mut b, sum, Some(t.acc(v)));
        }
        if hc {
            b.setup(mov32i(28, 0.25f32.to_bits()));
            b.setup(fmul(sum, sum, 28));
            b.setup(mov32i(28, 256));
            b.compare(0, Compare::Ge, 37, 28);
            let linear = b.placeholder();
            silu(&mut b, sum, None);
            b.patch(linear, b.pos(), 0);
        }
        b.setup(stg(6, sum, Width::B32, Scope::Gpu).pred(1, false).with_read_sb(5));
        if v + 1 < t.0 {
            b.setup(imad_wide(6, 19, 26, 6).with_wait(1 << 5));
        }
    }
    b.setup(exit());
    let image = emit_cubin(&manifest, &b.0);
    (manifest, image)
}

fn regular_reduce(b: &mut Code, t: &Tile, threads: u32, paired: bool) {
    if paired {
        b.setup(mov32i(36, u32::MAX));
        b.setup(Instruction {
            lo: (36u64 << 32) | 0x7348,
            hi: 0x03800000,
        });
    }
    for v in 0..t.0 {
        let sum = t.sum(v);
        if paired {
            b.load(shuffle_bfly(40, sum, 16), 0);
            b.sched(fadd(sum, sum, 40), 6, 7, 1);
        }
        store_shared(b, 38, sum, u32::from(v) * threads * 4);
    }
    b.setup(bar_sync());
    b.setup(shr(36, 31, 5));
    b.compare(0, Compare::Ne, 36, RZ);
    b.setup(exit().pred(0, false));
    for v in 0..t.0 {
        let sum = t.sum(v);
        for w in 1..threads / 32 {
            b.load(
                lds(
                    40 + w as u8,
                    38,
                    (u32::from(v) * threads * 4 + w * 128) as u16,
                ),
                0,
            );
        }
        b.wait(1);
        for w in 1..threads / 32 {
            b.setup(fadd(sum, sum, 40 + w as u8));
        }
        if paired {
            b.load(shuffle_pair(t.acc(v), sum), 0);
            b.wait(1);
        }
    }
    if paired {
        b.setup(mask(36, 31, 17)); // odd physical lanes or upper half-warp
        b.compare(0, Compare::Ne, 36, RZ);
        b.setup(exit().pred(0, false));
    }
}

// Each of 256 threads computed four unscaled K32 dots for one (row,G128).
// Replay the serial N8/W4 kernel's scale FFMA chains and shuffle/add tree.
fn hc_reduce(b: &mut Code, t: &Tile) {
    b.setup(bar_sync());
    b.setup(mov32i(36, 64));
    b.compare(0, Compare::Ge, 31, 36);
    b.setup(exit().pred(0, false));
    b.setup(shr(40, 31, 4)); // serial warp
    b.setup(mask(41, 22, 3));
    b.setup(lop3(40, 40, 41, RZ, 0x3c));
    b.setup(mask(41, 31, 3)); // local row
    b.setup(mad(40, 40, 4, 41));
    b.setup(mad(40, 40, 4, RZ)); // scale address
    b.setup(shr(41, 31, 2));
    b.setup(mask(41, 41, 3)); // serial K32 quadrant
    b.setup(mad(41, 41, 1024, 40));
    for v in 0..t.0 {
        b.issue(mov32i(t.sum(v), 0));
    }
    for g in 0..16u16 {
        b.load(lds(29, 40, g * 64), 0);
        for v in 0..t.0 {
            b.load(lds(t.acc(v), 41, 1024 + 4096 * u16::from(v) + g * 64), 1);
        }
        b.wait(3);
        for v in 0..t.0 {
            let s = t.sum(v);
            b.setup(ffma(s, t.acc(v), 29, s));
        }
    }
    b.setup(bar_sync()); // recycle shared memory for the cross-warp reduction

    for v in 0..t.0 {
        let sum = t.sum(v);
        for delta in [4, 8] {
            b.load(shuffle_bfly(42, sum, delta), 0);
            b.sched(fadd(sum, sum, 42), 6, 7, 1);
        }
        store_shared(b, 38, sum, u32::from(v) * 256);
    }
    b.setup(bar_sync());
    b.setup(mov32i(36, 4));
    b.compare(0, Compare::Ge, 31, 36);
    b.setup(exit().pred(0, false));
    for v in 0..t.0 {
        for w in 1..4u16 {
            b.load(lds(40 + w as u8, 38, u16::from(v) * 256 + w * 64), 0);
        }
        b.wait(1);
        for w in 1..4 {
            b.setup(fadd(t.sum(v), t.sum(v), 40 + w));
        }
    }
}
