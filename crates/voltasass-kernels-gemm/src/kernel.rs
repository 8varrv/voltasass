use crate::sm70_ext::{lds, sts, *};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};
use voltasass_pack::qpn::PI;
use voltasass_toolchain::{cubin::emit_cubin, isa::*};
pub(crate) mod hmma;
pub(crate) mod multivec;
pub(crate) use hmma::{build_hmma, build_hmma_small_m, build_hmma_tiled, select_hmma};
pub use hmma::{
    build_w4a16_qpn_hmma_gemm_cubin, build_w4a16_qpn_hmma_small_m_cubin,
    build_w4a16_qpn_k32_hmma_small_m_compensated_cubin, build_w4a16_qpn_k32_hmma_small_m_cubin,
};

const NIBBLE_MASKS: [u32; 2] = [0x000f000f, 0x00f000f0];

#[derive(Default)]
struct Code(Vec<Instruction>);
impl Code {
    fn sched(&mut self, i: Instruction, stall: u8, write_sb: u8, wait_mask: u8) {
        self.0.push(
            i.control(ControlCode {
                write_sb,
                wait_mask,
                ..ControlCode::with_stall(stall)
            })
            .unwrap(),
        );
    }
    fn sched_reuse(&mut self, i: Instruction, stall: u8, write_sb: u8, wait_mask: u8, reuse: u8) {
        self.0.push(
            i.control(ControlCode {
                write_sb,
                wait_mask,
                reuse_or_mark: voltasass_core::ReuseOrMark::Reuse(reuse),
                ..ControlCode::with_stall(stall)
            })
            .unwrap(),
        );
    }
    // Setup has integer dependencies (including IMAD); hot vector stages
    // below instead issue one independent element every cycle.
    fn setup(&mut self, i: Instruction) {
        self.sched(i, 8, 7, 0);
    }
    // Predicate-to-control/memory paths need a longer producer delay than
    // ordinary integer arithmetic (notably on alternating true/false tails).
    fn compare(&mut self, p: u8, op: Compare, a: u8, c: u8) {
        self.sched(isetp_u32(p, op, a, c), 15, 7, 0);
    }
    fn issue(&mut self, i: Instruction) {
        self.sched(i, 1, 7, 0);
    }
    fn load(&mut self, i: Instruction, sb: u8) {
        self.sched(i, 1, sb, 0);
    }
    fn wait(&mut self, mask: u8) {
        self.sched(nop(), 1, 7, mask);
    }
    fn pos(&self) -> usize {
        self.0.len()
    }
    fn placeholder(&mut self) -> usize {
        let p = self.pos();
        self.issue(nop());
        p
    }
    fn patch(&mut self, pos: usize, dst: usize, pred: u8) {
        self.0[pos] = bra((dst as i64 - pos as i64 - 1) * 16)
            .pred(pred, false)
            .control(ControlCode::with_stall(5))
            .unwrap();
    }

    // Let s be 0,4,8,12 (the nibble shift within a halfword). A float
    // with base 2^(23-s) has ULP 2^-s, so inserting the nibble at bit
    // s adds exactly its numeric value to the base. Subtract base+8.
    // Only two shifts per 16 codes; LOP3 composes each mantissa in place.
    // Each of the 16 independent accumulators follows a physical nibble slot.
    fn dot16(&mut self, codes: u8, act: u8) {
        self.issue(shr(30, codes, 16));
        self.issue(shr(31, codes + 1, 16));
        for slot in 0..16 {
            let src = if slot % 8 < 4 {
                codes + slot / 8
            } else {
                30 + slot / 8
            };
            self.issue(lop3(48 + slot, src, 80 + slot % 4, 84 + slot % 4, 0xea));
        }
        for s in 0..16 {
            self.issue(fadd(48 + s, 48 + s, 88 + s % 4));
        }
        for s in 0..16 {
            self.issue(fmul(48 + s, 48 + s, 29));
        }
        for (s, k) in PI.into_iter().enumerate() {
            let s = s as u8;
            let acc = 64 + s;
            self.issue(ffma(acc, 48 + s, act + k as u8, acc));
        }
    }

    fn init_magic(&mut self, layout: PanelLayout) {
        if layout == PanelLayout::K16 {
            for (slot, mask) in NIBBLE_MASKS.into_iter().enumerate() {
                self.issue(mov32i(80 + slot as u8, mask));
            }
        }
        let values = [[0x64006400, 0x54005400], [0x6408, 0x5480]];
        for (registers, values) in layout.magic_registers().into_iter().zip(values) {
            for (reg, value) in registers.into_iter().zip(values) {
                self.issue(mov32i(reg, value));
            }
        }
    }

    fn grouped_dot16(
        &mut self,
        codes: u8,
        bank: u8,
        first: bool,
        code_wait: u8,
        act_wait: u8,
        layout: PanelLayout,
        refill: Option<(Instruction, u8)>,
    ) {
        let compact = layout != PanelLayout::K16;
        let [base, bias] = layout.magic_registers();
        // Each LOP3 inserts two independent nibbles, one per halfword.
        // At base=1024 the FP16 ULP is 1; at base=64 it is 1/16, so
        // a nibble at bit 4 again contributes its unshifted integer value.
        self.sched(shr(30, codes, 8), 1, 7, code_wait);
        self.issue(shr(31, codes + 1, 8));
        for i in 0..8 {
            let src = if i % 4 < 2 { codes + i / 4 } else { 30 + i / 4 };
            let parity = usize::from(i % 2);
            let extract = if compact {
                insert_masked(48 + i, src, NIBBLE_MASKS[parity], base[parity])
            } else {
                lop3(48 + i, src, 80 + i % 2, base[parity], 0xea)
            };
            // The next LOP3 uses the same packed word in its first source slot.
            self.sched_reuse(extract, 1, 7, 0, u8::from(i % 2 == 0));
            // The remaining extracts read the shifted copy in R31.
            if i == 5 {
                if let Some((load, sb)) = refill {
                    self.load(load, sb);
                }
            }
        }
        for high in [true, false] {
            for i in 0..8 {
                self.issue(half_diff_f32(
                    if high { layout.upper_weight(i) } else { 48 + i },
                    48 + i,
                    high,
                    bias[usize::from(i % 2)],
                ));
            }
        }
        for (s, k) in PI.into_iter().enumerate() {
            let s = s as u8;
            let pair = (s / 8) * 4 + s % 4;
            let weight = if s & 4 != 0 {
                layout.upper_weight(pair)
            } else {
                48 + pair
            };
            let acc = layout.accumulator(s % 4);
            let wait = if s == 0 { act_wait } else { 0 };
            self.sched(
                ffma(
                    acc,
                    weight,
                    layout.activation_vector(bank, k as u8 / 4) + k as u8 % 4,
                    if first && s < 4 { RZ } else { acc },
                ),
                1,
                7,
                wait,
            );
        }
    }
}

/// Native SM70 GEMV. Launch a 1D block of whole warps (up to 128 threads)
/// and enough blocks to cover N. Parameters are a, payload, c, N, K,
/// code_bytes and padded K, in that order. Input buffers use Vpack G128.
pub fn build_w4a16_qpn_gemv_cubin() -> (KernelManifest, Vec<u8>) {
    build(None, 1, 1, Epilogue::Store, PanelLayout::K16)
}

/// One CTA per physical N32 tile. Launch exactly `warps * 32` threads.
/// Same parameters as the scalar-tail kernel, except `a` must contain `pk`
/// floats, with zeros from logical K onward. `unroll` is in K16 panels.
pub fn build_w4a16_splitk_cubin(warps: u32, unroll: u8) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(warps, 4 | 8 | 16));
    assert!(matches!(unroll, 2 | 4 | 8));
    build(
        Some((warps, unroll)),
        1,
        1,
        Epilogue::Store,
        PanelLayout::K16,
    )
}

/// Stage one: launch `(ceil(N/32), splits, 1)` CTAs of `warps*32` threads.
/// Same seven arguments as intra-CTA split-K; c is `splits*N` FP32 words.
pub fn build_w4a16_intercta_cubin(warps: u32, splits: u32) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(warps, 1 | 2 | 4 | 8 | 16) && matches!(splits, 2 | 4 | 8));
    build(
        Some((warps, 8)),
        splits,
        1,
        Epilogue::Store,
        PanelLayout::K16,
    )
}

/// Single-kernel Inter-CTA Split-K GEMV using `RED.E.ADD.F32.FTZ.RN`.
/// Launch `(ceil(N/32) * sub_k, splits, 1)` CTAs of `warps * 32` threads.
/// Caller must zero-initialize `c[0..N]` before launch.
pub fn build_w4a16_atomic_splitk_cubin(
    warps: u32,
    splits: u32,
    sub_k: u32,
) -> (KernelManifest, Vec<u8>) {
    assert!(
        matches!(warps, 1 | 2 | 4 | 8 | 16)
            && splits >= 2
            && splits <= 16
            && matches!(sub_k, 1 | 2 | 4)
    );
    build(
        Some((warps, 8)),
        splits,
        sub_k,
        Epilogue::Atomic,
        PanelLayout::K16,
    )
}

/// Same seven arguments; N is the number of interleaved rows (2*I).
/// Launch ceil(N/32) CTAs of 256 threads; c holds only I words.
pub fn build_w4a16_qpn_paired_swiglu_cubin() -> (KernelManifest, Vec<u8>) {
    build_single_stage(8, 1, Epilogue::Paired, false)
}

/// Sub-tile single-stage GEMV: each CTA owns `32 / sub_k` contiguous QPN lanes
/// (`sub_k` in {1, 2, 4} -> N32, N16, N8) with `warps * sub_k` K-splits per CTA.
/// Launch `(ceil(N/32) * sub_k, 1, 1)` CTAs of `warps * 32` threads.
pub fn build_w4a16_subtile_cubin(
    warps: u32,
    sub_k: u32,
    paired: bool,
) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(warps, 1 | 2 | 4 | 8 | 16) && matches!(sub_k, 1 | 2 | 4));
    build(
        Some((warps, 8)),
        1,
        sub_k,
        if paired {
            Epilogue::Paired
        } else {
            Epilogue::Store
        },
        PanelLayout::K16,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Epilogue {
    HcDown,
    Store,
    Paired,
    Atomic,
    Residual,
}

pub(crate) fn build_single_stage(
    warps: u32,
    sub_k: u32,
    epilogue: Epilogue,
    split_panels: bool,
) -> (KernelManifest, Vec<u8>) {
    debug_assert!(!split_panels || sub_k == 2);
    let layout = if split_panels {
        PanelLayout::K16Split
    } else {
        PanelLayout::K16Compact
    };
    build(Some((warps, 8)), 1, sub_k, epilogue, layout)
}

pub(crate) fn build_k32(
    warps: u32,
    sub_k: u32,
    epilogue: Epilogue,
    scatter_weights: bool,
    normal_eviction: bool,
) -> (KernelManifest, Vec<u8>) {
    assert!(
        (matches!(warps, 1 | 2 | 4 | 8 | 16) && matches!(sub_k, 1 | 2))
            || (warps, sub_k) == (4, 4)
    );
    build(
        Some((warps, 8)),
        1,
        sub_k,
        epilogue,
        PanelLayout::K32 {
            scatter_weights,
            normal_eviction,
            rms_k: None,
        },
    )
}

pub(crate) fn build_k32_norm(k: u32, paired: bool) -> (KernelManifest, Vec<u8>) {
    let epilogue = if paired { Epilogue::Paired } else { Epilogue::Store };
    build(
        Some((4, 8)),
        1,
        2,
        epilogue,
        PanelLayout::K32 {
            scatter_weights: true,
            normal_eviction: false,
            rms_k: Some(k),
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PanelLayout {
    K16,
    K16Compact,
    K16Split,
    K32 {
        scatter_weights: bool,
        normal_eviction: bool,
        rms_k: Option<u32>,
    },
}

fn build(
    split: Option<(u32, u8)>,
    splits: u32,
    sub_k: u32,
    epilogue: Epilogue,
    layout: PanelLayout,
) -> (KernelManifest, Vec<u8>) {
    let k32 = matches!(layout, PanelLayout::K32 { .. });
    let compact = layout != PanelLayout::K16;
    let paired = epilogue == Epilogue::Paired;
    let atomic_reduce = epilogue == Epilogue::Atomic;
    let narrow = k32 && sub_k == 4;
    let fused = layout.rms_k().is_some();
    let mut m = KernelManifest {
        name: if fused {
            if paired {
                "w4a16_qpn_k32_paired_swiglu_rmsnorm"
            } else {
                "w4a16_qpn_k32_gemv_rmsnorm"
            }
        } else if k32 {
            match epilogue {
                Epilogue::Store => "w4a16_qpn_k32_gemv",
                Epilogue::HcDown => "qwen4_k32_hc_down",
                Epilogue::Residual => "w4a16_qpn_k32_gemv_add",
                Epilogue::Paired => "w4a16_qpn_k32_paired_swiglu",
                Epilogue::Atomic => unreachable!(),
            }
        } else if epilogue == Epilogue::Residual {
            "w4a16_qpn_gemv_add"
        } else if paired {
            "w4a16_qpn_paired_swiglu"
        } else if atomic_reduce {
            "w4a16_qpn_atomic_splitk"
        } else if splits > 1 {
            "w4a16_qpn_intercta_partial"
        } else if split.is_some() {
            "w4a16_qpn_splitk"
        } else {
            "w4a16_qpn_gemv"
        }
        .into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("payload"),
            KernelParam::ptr("c"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
            KernelParam::u32("code_bytes"),
            KernelParam::u32("pk"),
        ],
        // V100's highest two counted registers are unavailable to user SASS.
        reg_count: split.map_or(226, |(warps, unroll)| {
            if narrow {
                // R60:R61 holds the activation base.
                return 64;
            }
            let banks = activation_banks(warps, unroll, splits, sub_k);
            u32::from(layout.activation_vector(banks - 1, 3)) + 6
        }),
        static_shared_bytes: split.map_or(0, |(w, _)| if w > 1 { w * 128 } else { 0 }),
        dynamic_shared_bytes: 0,
        named_barriers: u32::from(split.is_some_and(|(w, _)| w > 1)),
        max_threads_per_block: split.map_or(128, |(w, _)| w * 32),
    };
    if fused {
        m.params.extend([KernelParam::ptr("gamma"), KernelParam::f32("eps")]);
        m.reg_count = 112; // gamma panel R92:R107, address R108:R109
        m.static_shared_bytes += 16;
    }
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&m.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 19, 20, 24, 21])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.issue(mov_cbank(r, off));
        if size == 8 {
            b.issue(mov_cbank(r + 1, off + 4));
        }
    }
    b.load(s2r(30, Special::CtaidX), 0);
    b.load(s2r(31, Special::TidX), 1);
    b.load(s2r(23, Special::LaneId), 2);
    if split.is_none() {
        b.setup(s2r(83, Special::NtidX));
    }
    let [three, twelve, thirty_two, eight] = if narrow {
        [42, 43, 46, 47]
    } else {
        [84, 85, 86, 87]
    };
    for (r, v) in [
        (25, 1),
        (26, 4),
        (27, 16),
        (three, 3),
        (twelve, 12),
        (thirty_two, 32),
        (eight, 8),
    ] {
        b.issue(mov32i(r, v));
    }
    b.wait(7);
    if split.is_some() {
        if sub_k > 1 {
            let sub_shift = sub_k.trailing_zeros() as u8;
            let rows_per_cta = 32 / sub_k;
            let row_shift = rows_per_cta.trailing_zeros() as u8;
            b.setup(shr(22, 30, sub_shift)); // N32 tile = CTA.x / sub_k
            b.setup(mov32i(40, sub_k - 1));
            b.setup(lop3(40, 30, 40, RZ, 0xc0)); // sub_tile
            b.setup(shr(37, 23, row_shift)); // intra-warp K-split index
            b.setup(mov32i(36, rows_per_cta - 1));
            b.setup(lop3(23, 23, 36, RZ, 0xc0)); // sub_lane
            b.setup(mov32i(36, rows_per_cta));
            b.setup(imad(23, 40, 36, 23)); // orig QPN lane 0..31
        } else {
            b.setup(mov(22, 30)); // tile = CTA.x
        }
        b.setup(imad(38, 31, 26, RZ)); // shared byte offset
        b.setup(shr(39, 31, 5)); // warp in CTA
    } else {
        b.setup(imad(30, 30, 83, 31)); // global tid
        b.setup(shr(22, 30, 5)); // tile
    }
    b.setup(imad(31, 22, thirty_two, RZ));
    b.compare(0, Compare::Ge, 31, 19);
    b.setup(exit().pred(0, false)); // uniform: nonexistent tile, never read QPN
                                    // Row permutation: ((lane & 12)*2) + ((lane>>4)*4) + (lane&3).
    b.setup(lop3(30, 23, twelve, RZ, 0xc0));
    b.setup(iadd3(31, 31, 30, 30));
    b.setup(shr(30, 23, 4));
    b.setup(imad(31, 30, 26, 31));
    b.setup(lop3(30, 23, three, RZ, 0xc0));
    b.setup(iadd3(31, 31, 30, RZ));
    b.compare(1, Compare::Lt, 31, 19); // row-valid, kept until store
    if paired {
        // Only complete gate/up pairs own an output for odd N.
        b.setup(iadd_imm(30, 31, 1));
        b.compare(1, Compare::Lt, 30, 19);
    }
    if paired {
        b.setup(shr(31, 31, 1));
    } else if splits > 1 {
        let split_reg = if sub_k > 1 { 35 } else { 37 };
        b.load(ctaid_y(split_reg), 0);
        b.wait(1);
        if !atomic_reduce {
            b.setup(imad(31, split_reg, 19, 31)); // split*N + logical row
        }
    }
    b.setup(imad_wide(6, 31, 26, 6));
    // R8: lane code base; R10: lane scale base. Tile*pk fits because
    // tile*pk*16 < code_bytes <= UINT32_MAX for each launched tile.
    b.setup(imad(30, 22, 21, RZ));
    b.setup(imad(31, 23, if k32 { 27 } else { eight }, RZ));
    b.setup(imad(31, 30, 27, 31));
    b.setup(imad_wide(8, 31, 25, 4));
    b.setup(imad_wide(10, 24, 25, 4));
    b.setup(shr(30, 30, 1));
    b.setup(iadd3(30, 30, 23, 23));
    b.setup(imad_wide(10, 30, 25, 10));
    if split.is_some() && !compact {
        b.init_magic(layout);
    } else if split.is_none() {
        b.setup(mov32i(18, 0));
        for i in 0..4 {
            let shift = 4 * i;
            let base = (1u32 << (23 - shift)) as f32;
            b.issue(mov32i(80 + i, 15 << shift));
            b.issue(mov32i(84 + i, base.to_bits()));
            b.issue(mov32i(88 + i, (-base - 8.).to_bits()));
        }
    }
    if let Some((warps, unroll)) = split {
        split_body(&mut b, warps, unroll, splits, sub_k, epilogue, layout);
        let cubin = emit_cubin(&m, &b.0);
        return (m, cubin);
    }
    for r in 64..80 {
        b.issue(mov32i(r, 0));
    }
    let group = b.pos();
    b.setup(imad_wide(12, 18, 26, 2)); // a + 4*k
    b.setup(imad_wide(14, 18, 27, 8)); // code + 16*k
    b.setup(shr(30, 18, 1));
    b.setup(imad_wide(16, 30, 25, 10)); // scale + k/2
    b.load(ldg_u16(28, 16), 0);
    for g in 0..8 {
        b.load(
            ldg_offset(32 + 2 * g, 14, Width::B64, 256 * u16::from(g)),
            1,
        );
    }
    b.setup(iadd_imm(30, 18, 128));
    b.compare(0, Compare::Gt, 30, 20);
    b.sched(half_to_float(29, 28), 6, 7, 1);
    let to_tail = b.placeholder();
    // A whole group: 32 aligned vector broadcast loads. Queue them together
    // ahead of the arithmetic, with one barrier per pair of K16 panels.
    for v in 0..32 {
        b.load(
            ldg_offset(96 + 4 * v, 12, Width::B128, 16 * u16::from(v)),
            2 + v / 8,
        );
    }
    b.wait(2);
    for g in 0..8 {
        if g % 2 == 0 {
            b.wait(1 << (2 + g / 2));
        }
        b.dot16(32 + 2 * g, 96 + 16 * g);
    }
    b.setup(iadd_imm(18, 18, 128));
    b.compare(0, Compare::Lt, 18, 20);
    let again = b.placeholder();
    b.patch(again, group, 0);
    let to_store = b.placeholder();
    let tail = b.pos();
    b.patch(to_tail, tail, 0);
    // Only the final partial G128 takes this cold path. No padded activation
    // allocation or speculative read: each scalar LDG checks the logical K.
    b.wait(2);
    let mut ends = vec![];
    for g in 0..8u8 {
        if g != 0 {
            b.setup(iadd_imm(30, 18, i32::from(g) * 16));
            b.compare(0, Compare::Ge, 30, 20);
            ends.push(b.placeholder());
        }
        for k in 0..16 {
            let col = 16 * g + k;
            b.issue(mov32i(96 + k, 0));
            b.setup(iadd_imm(30, 18, i32::from(col)));
            b.compare(0, Compare::Lt, 30, 20);
            b.load(
                ldg_offset(96 + k, 12, Width::B32, 4 * u16::from(col)).pred(0, false),
                2,
            );
        }
        b.wait(4);
        b.dot16(32 + 2 * g, 96);
    }
    let store = b.pos();
    b.patch(to_store, store, 7);
    for end in ends {
        b.patch(end, store, 0);
    }
    for stride in [8, 4, 2, 1] {
        for k in 0..stride {
            b.setup(fadd(64 + k, 64 + k, 64 + k + stride));
        }
    }
    b.setup(stg(6, 64, Width::B32, Scope::Gpu).pred(1, false));
    b.setup(exit());
    let cubin = emit_cubin(&m, &b.0);
    (m, cubin)
}

impl PanelLayout {
    fn rms_k(self) -> Option<u32> {
        match self {
            Self::K32 { rms_k, .. } => rms_k,
            _ => None,
        }
    }

    fn magic_registers(self) -> [[u8; 2]; 2] {
        match self {
            Self::K16 => [[84, 85], [88, 89]],
            Self::K16Compact => [[37, 40], [68, 69]],
            Self::K32 { .. } | Self::K16Split => [[37, 40], [44, 45]],
        }
    }

    fn accumulator(self, slot: u8) -> u8 {
        if self == Self::K16 {
            64 + slot
        } else {
            [22, 4, 19, 5][usize::from(slot)]
        }
    }

    fn upper_weight(self, pair: u8) -> u8 {
        match self {
            // Both shifts and the permutation temporaries are dead by the first
            // HADD2. K32 has no pending code loads into R46:R47.
            Self::K32 {
                scatter_weights: true,
                ..
            } => [0, 30, 31, 36, 42, 43, 46, 47][usize::from(pair)],
            _ => 56 + pair,
        }
    }

    // Every vector begins on four-register alignment. The gaps are live code
    // banks or dequantization constants. The highest vector sets REGCOUNT.
    fn activation_vector(self, bank: u8, vector: u8) -> u8 {
        let i = usize::from(4 * bank + vector);
        match self {
            Self::K32 {
                scatter_weights: true,
                ..
            } => [56, 60, 64, 68, 76, 80, 84, 88, 92, 96, 100, 104][i],
            Self::K32 {
                scatter_weights: false,
                ..
            }
            | Self::K16Split => [64, 68, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112][i],
            Self::K16Compact => [64, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120][i],
            Self::K16 => 92 + i as u8 * 4,
        }
    }
}

fn load_gamma_panel(b: &mut Code, g: u8) {
    for v in 0..4 {
        let offset = u16::from(g) * 64 + u16::from(v) * 16;
        b.load(ldg_offset(92 + 4 * v, 108, Width::B128, offset), 5);
    }
}

fn panel(b: &mut Code, g: u8, unroll: u8, banks: u8, stride: u8, layout: PanelLayout) {
    let bank = g % banks;
    // Prime the even/odd code banks on SB0/1. On SB2/3, refill one
    // activation bank while the opposite bank is computing.
    // U8 keeps the complete G128 in flight across outer iterations instead.
    if unroll < 8 && g < 2 {
        for i in (g..unroll).step_by(2) {
            b.load(
                ldg_offset(code_reg(i), 14, Width::B64, u16::from(i) * 256),
                bank,
            );
        }
    }
    for v in 0..4 {
        let mut load = ldg_offset(
            layout.activation_vector(bank, v),
            12,
            Width::B128,
            u16::from(g * stride) * 64 + u16::from(v) * 16,
        );
        // LDG.E.128.CONSTANT.SYS: activation vector is read-only and broadcast.
        load.hi = (load.hi & !0xe000) | 0x6000;
        b.load(load, [2, 3, 5][bank as usize]);
    }
}

// R32..35 and R72..75 alternate between 512-byte warp panels.
fn k32_load(panel: u8, sub_k: u32, layout: PanelLayout) -> Instruction {
    let dst = [32, 72][usize::from(panel % 2)];
    let offset = u16::from(panel) * 512;
    if sub_k == 1
        || matches!(
            layout,
            PanelLayout::K32 {
                normal_eviction: true,
                ..
            }
        )
    {
        ldg_offset(dst, 14, Width::B128, offset)
    } else {
        ldg_hint(
            dst,
            14,
            Width::B128,
            Scope::Gpu,
            i32::from(offset),
            CacheHint::EvictFirst,
        )
    }
}

// Eight original QPN lanes per CTA. Each lane quadrant handles one K32
// panel of a shared G128 group. Pipeline two octets across R0..3 and R48..59.
fn narrow_dot16(b: &mut Code, g: u8, code_wait: u8, refill: Option<(Instruction, u8)>) {
    let codes = 32 + 2 * g;
    let packed = [42, 43, 46, 47];
    let high = [24, 30, 31, 36];
    let acc = [22, 4, 19, 5];
    let activations = [[48, 52], [56, 0]];
    let fetch = |b: &mut Code, octet: u8| {
        let bank = octet % 2;
        for v in 0..2 {
            let off = u16::from(octet) * 32 + v as u16 * 16;
            let mut load = ldg_offset(activations[usize::from(bank)][v], 12, Width::B128, off);
            load.hi = (load.hi & !0xe000) | 0x6000;
            b.load(load, 2 + bank);
        }
    };
    if g == 0 {
        fetch(b, 0);
    }
    for word in 0..2u8 {
        let src = codes + word;
        let octet = 2 * g + word;
        if octet < 3 {
            fetch(b, octet + 1);
        }
        b.sched(shr(30, src, 8), 4, 7, if word == 0 { code_wait } else { 0 });
        for i in 0..4 {
            b.sched_reuse(
                insert_masked(
                    packed[i],
                    if i < 2 { src } else { 30 },
                    NIBBLE_MASKS[i % 2],
                    [37, 40][i % 2],
                ),
                if i == 3 { 4 } else { 1 },
                7,
                0,
                u8::from(i % 2 == 0),
            );
            if word == 1 && i == 1 {
                if let Some((load, sb)) = refill {
                    b.load(load, sb);
                }
            }
        }
        for i in 0..4 {
            b.issue(half_diff_f32(high[i], packed[i], true, [44, 45][i % 2]));
        }
        for i in 0..4 {
            // Allow eight cycles from each packed-half conversion to its FP32 consumer.
            b.sched(
                half_diff_f32(packed[i], packed[i], false, [44, 45][i % 2]),
                if i == 3 { 5 } else { 1 },
                7,
                0,
            );
        }
        for i in 0..8 {
            let j = i % 4;
            b.sched(
                ffma(
                    acc[j],
                    if i < 4 { packed[j] } else { high[j] },
                    activations[usize::from(word)][PI[i] / 4] + (PI[i] % 4) as u8,
                    if g == 0 && word == 0 && i < 4 {
                        RZ
                    } else {
                        acc[j]
                    },
                ),
                if g == 1 && word == 1 && i == 7 { 4 } else { 1 },
                7,
                if i == 0 { 4 << word } else { 0 },
            );
        }
    }
}

fn code_reg(i: u8) -> u8 {
    [32, 34, 72, 74, 76, 78, 44, 46][i as usize]
}

fn activation_banks(warps: u32, unroll: u8, splits: u32, sub_k: u32) -> u8 {
    // More lookahead pays off with few warps on N32 tiles. For sub-tiles
    // (sub_k > 1), keeping reg_count=126 preserves higher CTA residency.
    if sub_k == 1 && unroll == 8 && ((splits == 1 && warps == 4) || (splits > 1 && warps <= 2)) {
        3
    } else {
        2
    }
}

fn split_body(
    b: &mut Code,
    warps: u32,
    unroll: u8,
    splits: u32,
    sub_k: u32,
    epilogue: Epilogue,
    layout: PanelLayout,
) {
    let atomic_reduce = epilogue == Epilogue::Atomic;
    let split_panels = layout == PanelLayout::K16Split;
    let k32 = matches!(layout, PanelLayout::K32 { .. });
    let compact = layout != PanelLayout::K16;
    // In the compact loop the index is the scale byte offset. One K128
    // group advances by 64 here; code and activation address multipliers double.
    let group_step = if compact { 64 } else { 128 };
    // N16 half-warps may share a G128, with one computing even K16 panels
    // and the other odd ones. Each warp advances to its next full group.
    let panel_stride = if split_panels { 2 } else { 1 };
    let narrow = k32 && sub_k == 4;
    let panels = if narrow { 2 } else { unroll / panel_stride };
    let total_splits = if split_panels || narrow {
        warps
    } else {
        splits * warps * sub_k
    };
    let use_xor_perm = unroll == 8 && (splits == 1 || atomic_reduce);
    if splits > 1 {
        let split_reg = if sub_k > 1 { 35 } else { 37 };
        b.setup(mov32i(40, warps));
        b.setup(imad(18, split_reg, 40, 39));
        if sub_k > 1 {
            b.setup(mov32i(40, sub_k));
            b.setup(imad(18, 18, 40, 37));
        } else if !atomic_reduce {
            // Rotate the first G128 by N tile. Adjacent CTAs otherwise all
            // start at identical offsets within large power-of-two tile strides.
            b.setup(iadd3(18, 18, 22, RZ));
            b.setup(mov32i(40, splits * warps - 1));
            b.setup(lop3(18, 18, 40, RZ, 0xc0));
        }
        b.setup(mov32i(40, group_step));
        b.setup(imad(18, 18, 40, RZ));
    } else if split_panels || narrow {
        b.setup(mov32i(40, if narrow { 512 } else { 256 }));
        b.setup(imad_wide(8, 37, 40, 8));
        b.setup(mov32i(40, if narrow { 128 } else { 64 }));
        b.setup(imad_wide(2, 37, 40, 2));
        b.setup(mov32i(40, group_step));
        b.setup(imad(18, 39, 40, RZ));
    } else if sub_k > 1 {
        b.setup(mov32i(40, sub_k));
        b.setup(imad(18, 39, 40, 37));
        b.setup(mov32i(40, group_step));
        b.setup(imad(18, 18, 40, RZ));
    } else {
        b.setup(mov32i(40, group_step));
        b.setup(imad(18, 39, 40, RZ));
    }
    if narrow {
        b.issue(mov(60, 2));
        b.issue(mov(61, 3));
    }
    b.setup(mov32i(41, 0)); // running scaled dot
    if compact {
        // XOR permutes the starting residues within a CTA. Stepping by the
        // split count then enumerates each physical group exactly once.
        b.issue(mov32i(42, (total_splits - 1) * group_step));
        b.setup(imad(43, 22, 40, RZ));
        b.setup(lop3(18, 18, 42, 43, 0x78)); // start ^ (mask & tile_offset)
        b.issue(mov32i(26, 8));
        b.issue(mov32i(27, 32));
        // A representable QPN code buffer needs at least 16 bytes per K.
        b.setup(iadd_imm(20, 20, 1));
        b.setup(shr(20, 20, 1)); // ceil(K/2), in scale-offset units
    } else if use_xor_perm {
        // Bound the original permutation by the low bit of padded K.
        b.setup(iadd_imm(42, 21, -1));
        b.setup(lop3(42, 21, 42, RZ, 0x3c)); // pk ^ (pk - 1)
        b.setup(shr(42, 42, 1));
        b.setup(mov32i(43, group_step));
        b.setup(imad(43, 22, 43, RZ));
        b.setup(lop3(42, 42, 43, RZ, 0xc0));
        b.setup(lop3(43, 18, 42, RZ, 0x3c));
    }
    if layout.rms_k().is_some() {
        // R21 (pk) is dead. Empty half-warps contribute zero.
        b.issue(mov32i(1, 0));
        b.issue(mov32i(21, 0));
    }
    b.compare(0, Compare::Ge, 18, 20);
    let empty = b.placeholder();
    if compact {
        b.init_magic(layout);
    }
    let physical = if use_xor_perm && !compact { 43 } else { 18 };
    let next_physical = if compact {
        18
    } else if use_xor_perm {
        43
    } else {
        36
    };
    if unroll == 8 {
        b.setup(imad_wide(14, physical, 27, 8));
        if k32 {
            for panel in 0..(if narrow { 1 } else { 2 }) {
                b.load(k32_load(panel, sub_k, layout), panel);
            }
        } else {
            for g in 0..panels {
                let load = if sub_k > 1 {
                    ldg_hint(
                        code_reg(g),
                        14,
                        Width::B64,
                        Scope::Gpu,
                        i32::from(g * panel_stride) * 256,
                        CacheHint::EvictFirst,
                    )
                } else {
                    ldg_offset(code_reg(g), 14, Width::B64, u16::from(g) * 256)
                };
                b.load(load, g % 2);
            }
        }
    }
    let group = b.pos();
    b.sched(
        imad_wide(12, physical, 26, if narrow { 60 } else { 2 }),
        1,
        7,
        0,
    );
    if layout.rms_k().is_some() {
        b.issue(mov_cbank(108, (PARAM_CBANK_BASE + 40) as u16));
        b.setup(mov_cbank(109, (PARAM_CBANK_BASE + 44) as u16));
        b.setup(imad_wide(108, physical, 26, 108));
        load_gamma_panel(b, 0);
    }
    if unroll != 8 {
        b.sched(imad_wide(14, 18, 27, 8), 1, 7, 0);
    }
    if !compact {
        b.sched(shr(30, physical, 1), 1, 7, 0);
    }
    if compact {
        b.sched(imad_wide(16, 18, 25, 10), 1, 7, 0);
        b.sched(
            iadd_imm(18, 18, (total_splits * group_step) as i32),
            4,
            7,
            0,
        );
        b.sched(isetp_u32(2, Compare::Lt, 18, 20), 1, 7, 0);
        b.load(ldg_u16(28, 16), 4);
    } else if unroll == 8 {
        b.sched(
            iadd_imm(36, 18, (total_splits * group_step) as i32),
            4,
            7,
            0,
        );
        b.sched(imad_wide(16, 30, 25, 10), 1, 7, 0);
        b.sched(isetp_u32(2, Compare::Lt, 36, 20), 1, 7, 0);
        if use_xor_perm {
            b.sched(lop3(43, 36, 42, RZ, 0x3c), 4, 7, 0);
        } else {
            b.sched(nop(), 4, 7, 0);
        }
        b.load(ldg_u16(28, 16), 4);
    } else {
        b.sched(nop(), 5, 7, 0);
        b.setup(imad_wide(16, 30, 25, 10));
        b.load(ldg_u16(28, 16), 4);
    }
    if unroll != 8 {
        for r in 64..68 {
            b.issue(mov32i(r, 0));
        }
    }
    if unroll < 8 {
        b.setup(mov32i(42, 0));
        b.setup(mov32i(43, 8));
    }
    let chunk = b.pos();
    let banks = activation_banks(warps, unroll, splits, sub_k);
    if !narrow {
        for g in 0..banks - 1 {
            panel(b, g, unroll, banks, panel_stride, layout);
        }
    }
    for g in 0..panels {
        if narrow {
            let refill = if g == 1 {
                b.sched(imad_wide(14, 18, 27, 8), 6, 7, 0);
                b.sched(half_to_float(29, 28), 1, 7, 16);
                Some((k32_load(0, sub_k, layout).pred(2, false), 0))
            } else {
                None
            };
            narrow_dot16(b, g, u8::from(g == 0), refill);
            continue;
        }
        if g + banks - 1 < panels {
            panel(b, g + banks - 1, unroll, banks, panel_stride, layout);
        }
        let bank = g % banks;
        let code_wait = if k32 {
            if g % 2 == 0 {
                1 << ((g / 2) % 2)
            } else {
                0
            }
        } else if unroll == 8 {
            if g < 2 {
                1 << g
            } else {
                0
            }
        } else {
            1 << (g % 2)
        };
        let act_wait = if unroll == 8 {
            [4, 8, 32][bank as usize]
        } else {
            4 << bank
        };
        let refill = if k32 && matches!(g, 1 | 3) {
            let next = g / 2 + 2;
            Some((k32_load(next, sub_k, layout), next % 2))
        } else {
            None
        };
        if layout.rms_k().is_some() {
            b.wait(act_wait | 32);
            for j in (0..16u8).step_by(2) {
                let x = layout.activation_vector(bank, j / 4) + j % 4;
                b.issue(ffma(1, x, x, 1));
                b.issue(ffma(21, x + 1, x + 1, 21));
                b.issue(fmul(x, x, 92 + j));
                b.issue(fmul(x + 1, x + 1, 93 + j));
            }
            if g + 1 < panels {
                load_gamma_panel(b, g + 1);
            }
        }
        b.grouped_dot16(
            if k32 {
                [32, 72][usize::from((g / 2) % 2)] + 2 * (g % 2)
            } else {
                code_reg(g)
            },
            bank,
            unroll == 8 && g == 0,
            code_wait,
            act_wait,
            layout,
            refill,
        );
        if k32 {
            if g == 5 {
                b.sched(imad_wide(14, 18, 27, 8), 6, 7, 0);
                b.sched(half_to_float(29, 28), 1, 7, 16);
            }
            if matches!(g, 5 | 7) {
                let next = (g / 2 + 2) % 4;
                let load = k32_load(next, sub_k, layout);
                // The final load also spaces the last two FFMA results from the reduction.
                let stall = if g == 7 { 2 } else { 1 };
                b.sched(load.pred(2, false), stall, next % 2, 0);
            }
        } else if unroll == 8 {
            if g == 0 {
                // SB0 has returned, so R14:R15 is safe to update for the next G128.
                b.sched(imad_wide(14, next_physical, 27, 8), 6, 7, 0);
            }
            let load = if sub_k > 1 {
                ldg_hint(
                    code_reg(g),
                    14,
                    Width::B64,
                    Scope::Gpu,
                    i32::from(g * panel_stride) * 256,
                    CacheHint::EvictFirst,
                )
            } else {
                ldg_offset(code_reg(g), 14, Width::B64, u16::from(g) * 256)
            };
            b.sched(
                load.pred(2, false),
                if split_panels && g + 1 == panels {
                    5
                } else {
                    1
                },
                g % 2,
                0,
            );
            if g == panels - 2 {
                b.sched(half_to_float(29, 28), 1, 7, 16);
            }
        }
    }
    if unroll < 8 {
        b.setup(iadd_imm(42, 42, i32::from(unroll)));
        // Recompute full-width chunk addresses rather than incrementing only
        // the low half of a pointer (allocations can cross 4 GiB boundaries).
        b.setup(mov32i(40, 16));
        b.setup(imad(30, 42, 40, 18));
        b.setup(imad_wide(12, 30, 26, 2));
        b.setup(imad_wide(14, 30, 27, 8));
        b.compare(0, Compare::Lt, 42, 43);
        let again = b.placeholder();
        b.patch(again, chunk, 0);
        b.sched(half_to_float(29, 28), 6, 7, 16);
    }
    let [sum0, sum1, sum2, sum3] = [0, 1, 2, 3].map(|i| layout.accumulator(i));
    b.sched(fadd(sum0, sum0, sum2), 1, 7, 0);
    b.sched(fadd(sum1, sum1, sum3), 4, 7, 0);
    b.sched(fadd(sum0, sum0, sum1), 4, 7, 0);
    if unroll == 8 {
        if !compact {
            b.sched(mov(18, 36), 1, 7, 0);
        }
        b.sched(ffma(41, sum0, 29, 41), 1, 7, 0);
        let again = b.placeholder();
        b.patch(again, group, 2);
    } else {
        b.sched(ffma(41, sum0, 29, 41), 1, 7, 0);
        b.sched(
            iadd_imm(18, 18, (total_splits * group_step) as i32),
            6,
            7,
            0,
        );
        b.compare(0, Compare::Lt, 18, 20);
        let again = b.placeholder();
        b.patch(again, group, 0);
    }
    b.patch(empty, b.pos(), 0);
    let paired = epilogue == Epilogue::Paired;
    if sub_k > 1 {
        if !split_panels && !narrow {
            // Empty partitions and loop backedges may split a warp. All live
            // lanes reach this point, including the padded output rows.
            b.setup(mov32i(42, u32::MAX));
            b.setup(Instruction { lo: (42u64 << 32) | 0x7348, hi: 0x03800000 }); // WARPSYNC R42
        }
        if sub_k == 4 {
            b.load(shuffle_bfly(42, 41, 8), 0);
            b.sched(fadd(41, 41, 42), 6, 7, 1);
        }
        b.load(shuffle_bfly(42, 41, 16), 0);
        b.sched(fadd(41, 41, 42), 6, 7, 1);
    }
    if layout.rms_k().is_some() {
        b.setup(fadd(1, 1, 21));
        b.load(shuffle_bfly(42, 1, 16), 0);
        b.sched(fadd(1, 1, 42), 6, 7, 1);
        // R38 is threadIdx.x * 4. One writer per warp.
        b.setup(mov32i(30, 127));
        b.setup(lop3(30, 38, 30, RZ, 0xc0));
        b.compare(0, Compare::Ne, 30, RZ);
        b.setup(mov32i(30, 4));
        b.setup(mov32i(31, 512));
        b.setup(imad(30, 39, 30, 31));
        b.setup(sts(30, 1).pred(0, true));
    }
    if warps > 1 {
        b.setup(sts(38, 41));
        b.setup(bar_sync());
        b.compare(0, Compare::Ne, 39, RZ);
        b.setup(exit().pred(0, false));
        // Each bank serves one lane; warp zero sums in ascending split index.
        for w in 1..warps {
            b.load(lds(48 + w as u8, 38, (w * 128) as u16), 0);
        }
        b.wait(1);
        for w in 1..warps {
            b.setup(fadd(41, 41, 48 + w as u8));
        }
    }
    if let Some(k) = layout.rms_k() {
        // Warp zero already holds its own sum.
        for w in 1..4u8 {
            b.load(lds(48 + w, RZ, 512 + 4 * u16::from(w)), 0);
        }
        b.wait(1);
        for w in 1..4u8 {
            b.setup(fadd(1, 1, 48 + w));
        }
        b.issue(mov32i(30, (1.0 / k as f32).to_bits()));
        b.setup(mov_cbank(31, (PARAM_CBANK_BASE + 48) as u16));
        b.setup(ffma(1, 1, 30, 31));
        b.load(mufu(1, 1, Mufu::Rsq), 0);
        b.sched(fmul(41, 41, 1), 6, 7, 1);
    }
    if paired {
        // lane_to_n preserves bit 0: lane^1 holds the partner in every
        // four-row run. Shuffle BEFORE removing odd or padded lanes.
        b.load(shuffle_pair(42, 41), 0);
        b.wait(1);
        if sub_k > 1 {
            b.setup(mov32i(30, (32 / sub_k) * 4));
            b.compare(0, Compare::Ge, 38, 30);
            b.setup(exit().pred(0, false));
        }
        b.setup(lop3(30, 23, 25, RZ, 0xc0));
        b.compare(0, Compare::Ne, 30, RZ);
        b.setup(exit().pred(0, false));
        silu(b, 41, Some(42));
    } else if sub_k > 1 {
        b.setup(mov32i(30, (32 / sub_k) * 4));
        b.compare(0, Compare::Ge, 38, 30);
        b.setup(exit().pred(0, false));
    }
    if atomic_reduce {
        b.setup(red_add_f32(6, 41, 0).pred(1, false));
    } else {
        if epilogue == Epilogue::HcDown {
            // The first 256 rows span eight N32 panels (32 N8 CTAs).
            // The optional final four injection rows only receive the scale.
            b.load(s2r(29, Special::CtaidX), 0);
            b.setup(mov32i(28, 0.25f32.to_bits()));
            b.wait(1);
            b.setup(fmul(41, 41, 28));
            b.setup(mov32i(28, 32));
            b.compare(0, Compare::Ge, 29, 28);
            let tail = b.placeholder();
            silu(b, 41, None);
            b.patch(tail, b.pos(), 0);
        }
        if epilogue == Epilogue::Residual {
            b.load(ldg(42, 6, Width::B32, Scope::Gpu).pred(1, false), 0);
            b.sched(fadd(41, 41, 42).pred(1, false), 6, 7, 1);
        }
        b.setup(stg(6, 41, Width::B32, Scope::Gpu).pred(1, false));
    }
    b.setup(exit());
}

// Optionally fuse the up projection. For negative gates split exp(-abs(gate))
// into two factors so EX2 can still represent both factors around gate = -90.
fn silu(b: &mut Code, gate: u8, up: Option<u8>) {
    b.setup(mov32i(28, 0x8000_0000));
    b.compare(0, Compare::Ge, gate, 28); // IEEE sign bit
    b.setup(lop3(29, gate, 28, RZ, 0x30)); // gate bits & !sign
    b.setup(mov32i(28, (-0.5 * std::f32::consts::LOG2_E).to_bits()));
    b.setup(fmul(29, 29, 28));
    b.load(mufu(29, 29, Mufu::Ex2), 0);
    b.setup(mov32i(28, 1f32.to_bits()));
    b.wait(1);
    b.setup(ffma(28, 29, 29, 28)); // 1 + exp(-abs(gate))
    b.load(mufu(28, 28, Mufu::Rcp), 0);
    b.setup(fmul(gate, gate, 29).pred(0, false));
    let second = up.unwrap_or(gate);
    b.setup(fmul(second, second, 29).pred(0, false));
    b.sched(fmul(gate, gate, 28), 8, 7, 1);
    if let Some(up) = up {
        b.setup(fmul(gate, gate, up));
    }
}

/// Stage two: `(partials, c, logical_N)`, 128 threads/CTA. One thread
/// per output (N/2 for paired). Paired mode exits on odd N. Each accumulator follows ascending split.
pub fn build_w4a16_splitk_merge_f32(splits: u32, paired: bool) -> (KernelManifest, Vec<u8>) {
    assert!(matches!(splits, 2 | 4 | 8));
    let m = KernelManifest {
        name: if paired {
            "w4a16_splitk_merge_swiglu"
        } else {
            "w4a16_splitk_merge_f32"
        }
        .into(),
        params: vec![
            KernelParam::ptr("partials"),
            KernelParam::ptr("c"),
            KernelParam::u32("n"),
        ],
        reg_count: 50,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 128,
    };
    let mut b = Code::default();
    for (idx, r) in [2, 3, 4, 5, 6].into_iter().enumerate() {
        b.issue(mov_cbank(r, (PARAM_CBANK_BASE + idx as u32 * 4) as u16));
    }
    b.load(s2r(7, Special::TidX), 0);
    b.load(s2r(8, Special::CtaidX), 1);
    b.setup(mov32i(9, 128));
    b.setup(mov32i(10, 4));
    b.wait(3);
    b.setup(imad(7, 8, 9, 7));
    b.setup(imad_wide(4, 7, 10, 4));
    if paired {
        b.setup(mov32i(11, 1));
        b.setup(lop3(11, 6, 11, RZ, 0xc0));
        b.compare(0, Compare::Ne, 11, RZ);
        b.setup(exit().pred(0, false));
        b.setup(shr(11, 6, 1));
        b.compare(0, Compare::Ge, 7, 11);
        b.setup(exit().pred(0, false));
        b.setup(iadd3(7, 7, 7, RZ));
    } else {
        b.compare(0, Compare::Ge, 7, 6);
        b.setup(exit().pred(0, false));
    }
    for s in 0..splits {
        let addr = 32 + 2 * s as u8;
        b.setup(imad_wide(addr, 7, 10, 2));
        b.load(
            ldg(
                16 + 2 * s as u8,
                addr,
                if paired { Width::B64 } else { Width::B32 },
                Scope::Gpu,
            ),
            0,
        );
        b.setup(iadd3(7, 7, 6, RZ));
    }
    b.wait(1);
    for s in 1..splits {
        for j in 0..if paired { 2 } else { 1 } {
            b.setup(fadd(16 + j, 16 + j, 16 + j + 2 * s as u8));
        }
    }
    if paired {
        silu(&mut b, 16, Some(17));
    }
    b.setup(stg(4, 16, Width::B32, Scope::Gpu));
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}

#[cfg(test)]
mod regression {
    use super::*;

    #[test]
    fn paired_merge_checks_parity_before_loading_and_uses_stable_silu() {
        let (_, image) = build_w4a16_splitk_merge_f32(2, true);
        let offset = |ins: Instruction| image.windows(8).position(|w| w == ins.lo.to_le_bytes()).unwrap();
        let parity = offset(lop3(11, 6, 11, RZ, 0xc0));
        assert_eq!(offset(isetp_u32(0, Compare::Ne, 11, RZ)), parity + 16);
        assert_eq!(offset(exit().pred(0, false)), parity + 32);
        assert!(offset(ldg(16, 32, Width::B64, Scope::Gpu)) > parity + 32);

        for ((_, image), gate, up) in [
            (build_w4a16_qpn_paired_swiglu_cubin(), 41, 42),
            (build_w4a16_splitk_merge_f32(2, true), 16, 17),
        ] {
            for ins in [
                lop3(29, gate, 28, RZ, 0x30),
                mov32i(28, (-0.5 * std::f32::consts::LOG2_E).to_bits()),
                ffma(28, 29, 29, 28),
                fmul(gate, gate, 29).pred(0, false),
                fmul(up, up, 29).pred(0, false),
            ] {
                assert!(image.windows(16).any(|w| w == ins.with_stall(8).bytes()));
            }
        }
    }
}
