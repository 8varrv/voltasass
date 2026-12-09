//! Device-side routing and indexed G128 K32 decode for a single token.
use crate::{build_k32_variant, sm70_ext::shr, K32Output};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, KernelManifest, KernelParam,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

type Image = (KernelManifest, Vec<u8>);
const WORD: Width = Width::B32;
const GPU: Scope = Scope::Gpu;

#[derive(Default)]
struct Code(Vec<Instruction>);

impl Code {
    fn op(&mut self, i: Instruction) {
        self.0.push(i.with_stall(8));
    }
    // STS can still be reading the address and value registers after issue.
    // Wait before the router reuses them for the next row or reduction.
    fn store(&mut self, i: Instruction) {
        self.0.push(i.with_read_sb(1).with_stall(1));
        self.0.push(nop().with_wait(2).with_stall(8));
    }
    fn cmp(&mut self, p: u8, cmp: Compare, a: u8, b: u8) {
        self.0.push(isetp_u32(p, cmp, a, b).with_stall(15));
    }
    fn load(&mut self, i: Instruction) {
        self.0.push(i.with_write_sb(0).with_stall(1));
    }
    fn wait(&mut self) {
        self.op(nop().with_wait(1));
    }
    fn read(&mut self, i: Instruction) {
        self.load(i);
        self.wait();
    }
    fn branch(&mut self, pred: u8, to: usize) {
        self.op(bra(16 * (to as i64 - self.0.len() as i64 - 1)).pred(pred, false));
    }
    fn forward(&mut self) -> usize {
        let pos = self.0.len();
        self.op(nop());
        pos
    }
    fn land(&mut self, pos: usize, pred: u8) {
        self.0[pos] = bra(((self.0.len() - pos - 1) * 16) as i64)
            .pred(pred, false)
            .with_stall(8);
    }
    fn params(&mut self, m: &KernelManifest, regs: &[u8]) {
        assert_eq!(m.params.len(), regs.len());
        for ((off, size), &r) in layout_kernel_params(&m.params).0.into_iter().zip(regs) {
            let off = (PARAM_CBANK_BASE + off) as u16;
            self.op(mov_cbank(r, off));
            if size == 8 {
                self.op(mov_cbank(r + 1, off + 4));
            }
        }
    }
    fn finish(self, m: KernelManifest) -> Image {
        let image = emit_cubin(&m, &self.0);
        (m, image)
    }
}

fn manifest(
    name: &str,
    params: Vec<KernelParam>,
    threads: u32,
    registers: u32,
    shared: u32,
) -> KernelManifest {
    KernelManifest {
        name: name.into(),
        params,
        reg_count: registers,
        static_shared_bytes: shared,
        dynamic_shared_bytes: 0,
        named_barriers: u32::from(shared != 0),
        max_threads_per_block: threads,
    }
}

// The dense builder exposes a CUBIN. Recover its relocatable instruction stream
// from the executable ELF section so indexed variants track its exact schedule.
// Only the straight-line constant-bank prologue changes. All branches stay
// inside the suffix, preserving their original PC-relative displacements.
fn dense_instructions(image: &[u8]) -> Vec<Instruction> {
    let word = |i| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
    let table = word(40) as usize;
    let count = u16::from_le_bytes(image[60..62].try_into().unwrap()) as usize;
    let size = u16::from_le_bytes(image[58..60].try_into().unwrap()) as usize;
    let header = (0..count)
        .map(|i| table + i * size)
        .find(|&i| word(i + 8) & 4 != 0)
        .unwrap();
    let begin = word(header + 24) as usize;
    let end = begin + word(header + 32) as usize;
    (begin..end)
        .step_by(16)
        .map(|i| Instruction {
            lo: word(i),
            hi: word(i + 8),
        })
        .collect()
}

fn indexed_variant(warps: u32, sub: u32, paired: bool, normal_eviction: bool) -> Image {
    let kind = if paired {
        K32Output::Paired
    } else {
        K32Output::Store
    };
    let (mut m, template) = build_k32_variant(warps, sub, kind, true, normal_eviction);
    let dense = dense_instructions(&template);
    let mut prefix = Code::default();
    let regs = [2, 4, 6, 19, 20, 24, 21];
    prefix.params(&m, &regs);
    assert!(
        dense.len() > prefix.0.len()
            && prefix
                .0
                .iter()
                .zip(&dense)
                .all(
                    |(expected, actual)| expected.control(actual.decode_control()).unwrap()
                        == *actual
                ),
        "K32 parameter prologue changed"
    );
    let suffix = &dense[prefix.0.len()..];
    m.name = if paired {
        "moe_k32_paired_swiglu_indexed"
    } else {
        "moe_k32_down_indexed"
    }
    .into();
    m.params.extend([
        KernelParam::ptr("expert_ids"),
        KernelParam::u64("expert_stride_bytes"),
    ]);
    let mut b = Code::default();
    b.params(&m, &[2, 4, 6, 19, 20, 24, 21, 8, 10]);
    b.read(s2r(12, Special::CtaidY));
    b.op(mov32i(13, 4));
    b.op(imad_wide(8, 12, 13, 8));
    b.read(ldg(14, 8, WORD, GPU));
    b.op(imad_wide(4, 14, 10, 4));
    b.op(imad(5, 14, 11, 5)); // high half of u64 expert_stride_bytes
    b.op(imad(12, 12, 13, RZ)); // slot * sizeof(f32)
    if paired {
        b.op(shr(14, 19, 1));
        // Match the down projection's padded K stride for every slot.
        b.op(iadd_imm(15, 14, 127));
        b.op(mov32i(16, !127u32));
        b.op(lop3(15, 15, 16, RZ, 0xc0));
        b.op(imad_wide(6, 12, 15, 6));
        b.cmp(0, Compare::Eq, 14, 15);
        let aligned = b.forward();
        // The first CTA in each slot clears at most 127 padding words.
        b.load(s2r(16, Special::CtaidX));
        b.load(s2r(17, Special::TidX));
        b.wait();
        b.cmp(0, Compare::Ne, 16, RZ);
        let other_tile = b.forward();
        b.op(iadd3(17, 17, 14, RZ));
        b.cmp(0, Compare::Lt, 17, 15);
        b.op(imad_wide(8, 17, 13, 6));
        b.op(stg(8, RZ, WORD, GPU).pred(0, false));
        b.land(aligned, 0);
        b.land(other_tile, 0);
    } else {
        b.op(imad_wide(2, 12, 21, 2)); // input rows padded through pk
        b.op(imad_wide(6, 12, 19, 6));
    }
    b.0.extend_from_slice(suffix);
    b.finish(m)
}

/// Configurable indexed K32 builder (`warps` in {1,2,4,8,16} for `sub_k` in {1,2},
/// or `(4, 4)` for N8/W4). When `warps < 4` and `paired == true`, `n / 2` must be
/// a multiple of 128. Launch `[sub_k * ceil(n/32), top_k, 1]` CTAs of `warps * 32` threads.
pub fn build_moe_k32_indexed_cubin(
    warps: u32,
    sub_k: u32,
    paired: bool,
    normal_eviction: bool,
) -> Image {
    indexed_variant(warps, sub_k, paired, normal_eviction)
}

/// Parallel rank-sort of `total_slots` (`<= 64`) expert IDs into `sorted_pair[0..total_slots]`,
/// grouping identical experts contiguously so downstream CTAs hit L2 cache across tokens.
/// Launch `grid=[1,1,1]`, `block=[total_slots.next_multiple_of(32), 1, 1]`.
/// ABI: `(ids*, sorted_pair*)`.
pub fn build_moe_sort_pairs_cubin(total_slots: usize) -> Image {
    assert!((2..=64).contains(&total_slots));
    let threads = total_slots.next_multiple_of(32) as u32;
    let total32 = total_slots as u32;
    let m = manifest(
        &format!("moe_sort_pairs_{total_slots}"),
        vec![KernelParam::ptr("ids"), KernelParam::ptr("sorted_pair")],
        threads,
        24,
        total32 * 4,
    );
    let mut b = Code::default();
    b.params(&m, &[2, 4]);
    b.read(s2r(10, Special::TidX));
    b.op(mov32i(11, 4));
    b.op(mov32i(12, total32));
    b.op(mov32i(18, 64));
    b.cmp(0, Compare::Lt, 10, 12);
    b.op(imad_wide(6, 10, 11, 2));
    b.read(ldg(13, 6, WORD, GPU).pred(0, false));
    b.op(imad(14, 13, 18, 10)); // unique key = (expert_id << 6) | tid
    b.op(imad(15, 10, 11, RZ));
    b.store(sts(15, 14, WORD, 0).pred(0, false));
    b.op(bar_sync());
    b.cmp(0, Compare::Ge, 10, 12);
    b.op(exit().pred(0, false));
    b.op(mov32i(16, 0)); // rank = 0
    for j in 0..total_slots {
        b.read(lds(17, RZ, WORD, (j * 4) as i32));
        b.cmp(1, Compare::Lt, 17, 14);
        b.op(iadd_imm(16, 16, 1).pred(1, false));
    }
    b.op(imad_wide(4, 16, 11, 4));
    b.store(stg(4, 10, WORD, GPU));
    b.op(exit());
    b.finish(m)
}

/// Expert-sorted indexed K32 GEMV for batched MoE Verify (`m` tokens, `top_k = 8`).
/// Launch `grid=[sub_k * ceil(n/32), m * 8, 1]`, `block=[warps * 32, 1, 1]`.
/// ABI: `(x*, experts*, y*, n, k, code_bytes, pk, ids*, stride_bytes: u64, sorted_pair*)`.
/// `sorted_pair[CtaidY] = p = tok * 8 + slot` groups identical experts contiguously in `grid.y`
/// so multiple tokens sharing an expert hit L2 cache.
pub fn build_moe_k32_sorted_indexed_cubin(
    warps: u32,
    sub_k: u32,
    paired: bool,
    normal_eviction: bool,
) -> Image {
    let kind = if paired {
        K32Output::Paired
    } else {
        K32Output::Store
    };
    let (mut m, template) = build_k32_variant(warps, sub_k, kind, true, normal_eviction);
    let dense = dense_instructions(&template);
    let mut prefix = Code::default();
    prefix.params(&m, &[2, 4, 6, 19, 20, 24, 21]);
    assert!(
        dense.len() > prefix.0.len()
            && prefix
                .0
                .iter()
                .zip(&dense)
                .all(
                    |(expected, actual)| expected.control(actual.decode_control()).unwrap()
                        == *actual
                ),
        "K32 parameter prologue changed"
    );
    let suffix = &dense[prefix.0.len()..];
    m.name = format!(
        "moe_k32_{}_sorted_w{warps}_s{sub_k}{}",
        if paired { "paired_swiglu" } else { "down" },
        if normal_eviction { "_norm" } else { "" }
    );
    m.params.extend([
        KernelParam::ptr("expert_ids"),
        KernelParam::u64("expert_stride_bytes"),
        KernelParam::ptr("sorted_pair"),
    ]);
    let mut b = Code::default();
    b.params(&m, &[2, 4, 6, 19, 20, 24, 21, 8, 10, 12]);
    // R12 = p = sorted_pair[CtaidY] = tok * 8 + slot (note R12:R13 holds 64-bit sorted_pair!)
    b.read(s2r(14, Special::CtaidY));
    b.op(mov32i(15, 4));
    b.op(imad_wide(12, 14, 15, 12));
    b.read(ldg(12, 12, WORD, GPU));
    b.op(mov32i(13, 4));
    // R14 = expert_ids[p]; advance experts pointer R4:5
    b.op(imad_wide(8, 12, 13, 8));
    b.read(ldg(14, 8, WORD, GPU));
    b.op(imad_wide(4, 14, 10, 4));
    b.op(imad(5, 14, 11, 5));
    if paired {
        // src = x + (p >> 3) * k * 4
        b.op(shr(14, 12, 3));
        b.op(imad(14, 14, 13, RZ));
        b.op(imad_wide(2, 14, 20, 2));
        // dst = y + p * padded_half_n * 4
        b.op(imad(12, 12, 13, RZ));
        b.op(shr(14, 19, 1));
        b.op(iadd_imm(15, 14, 127));
        b.op(mov32i(16, !127u32));
        b.op(lop3(15, 15, 16, RZ, 0xc0));
        b.op(imad_wide(6, 12, 15, 6));
        b.cmp(0, Compare::Eq, 14, 15);
        let aligned = b.forward();
        b.load(s2r(16, Special::CtaidX));
        b.load(s2r(17, Special::TidX));
        b.wait();
        b.cmp(0, Compare::Ne, 16, RZ);
        let other_tile = b.forward();
        b.op(iadd3(17, 17, 14, RZ));
        b.cmp(0, Compare::Lt, 17, 15);
        b.op(imad_wide(8, 17, 13, 6));
        b.op(stg(8, RZ, WORD, GPU).pred(0, false));
        b.land(aligned, 0);
        b.land(other_tile, 0);
    } else {
        // src = mid + p * pk * 4, dst = partials + p * n * 4
        b.op(imad(12, 12, 13, RZ));
        b.op(imad_wide(2, 12, 21, 2));
        b.op(imad_wide(6, 12, 19, 6));
    }
    b.0.extend_from_slice(suffix);
    b.finish(m)
}

/// N8/W4 indexed K32 with the same arguments and slot strides as the N16
/// paired SwiGLU or down projection. Launch `[4*ceil(n/32), top_k, 1]`
/// CTAs, each with 128 threads.
pub fn build_moe_k32_n8_indexed_cubin(paired: bool) -> Image {
    indexed_variant(4, 4, paired, false)
}

/// ABI (x*, experts*, mid*, n, k, code_bytes, pk, ids*, stride_bytes: u64).
/// `n = 2*I`, `k = H`. Launch `[2*ceil(n/32), top_k, 1]`, block `[128,1,1]`.
/// Pad x through pk. Each output row has `ceil(I/128)*128` FP32 elements,
/// with zeroed padding, ready for the indexed down projection.
/// Each expert contains one complete paired G128 K32 payload, including scales.
pub fn build_moe_k32_paired_swiglu_indexed_cubin() -> Image {
    indexed_variant(4, 2, true, false)
}

/// ABI (mid*, experts*, partials*, n, k, code_bytes, pk, ids*, stride_bytes: u64).
/// `n = H`, `k = I`. Launch `[2*ceil(n/32), top_k, 1]`, block `[128,1,1]`.
/// Each input slot has pk FP32 elements, including padding.
pub fn build_moe_k32_down_indexed_cubin() -> Image {
    indexed_variant(4, 2, false, false)
}

/// ABI (partials*, weights*, y*, h: u32, top_k: u32, shared_output*, shared_gate: f32).
/// Launch `[ceil(h/128),1,1]`, block `[128,1,1]`. Pass a null shared_output to omit it.
/// Reduces in increasing slot order with one FP32 FMA per term.
pub fn build_moe_weighted_reduce_f32_cubin() -> Image {
    weighted_reduce(false)
}
/// Device-resident shared gate, otherwise identical launch ABI.
pub fn build_moe_weighted_reduce_device_gate_cubin() -> Image {
    weighted_reduce(true)
}
fn weighted_reduce(device_gate: bool) -> Image {
    let m = manifest(
        if device_gate {
            "moe_weighted_reduce_device_gate"
        } else {
            "moe_weighted_reduce_f32"
        },
        vec![
            KernelParam::ptr("partials"),
            KernelParam::ptr("weights"),
            KernelParam::ptr("y"),
            KernelParam::u32("h"),
            KernelParam::u32("top_k"),
            KernelParam::ptr("shared_output"),
            if device_gate {
                KernelParam::ptr("shared_gate")
            } else {
                KernelParam::f32("shared_gate")
            },
        ],
        128,
        32,
        0,
    );
    let mut b = Code::default();
    b.params(&m, &[2, 4, 6, 8, 9, 10, 12]);
    if device_gate {
        b.read(ldg(12, 12, WORD, GPU));
    }
    b.load(s2r(13, Special::CtaidX));
    b.load(s2r(14, Special::TidX));
    b.op(mov32i(15, 128));
    b.wait();
    b.op(imad(13, 13, 15, 14));
    b.cmp(0, Compare::Ge, 13, 8);
    b.op(exit().pred(0, false));
    b.op(mov32i(14, 4));
    b.op(imad_wide(2, 13, 14, 2));
    b.op(imad_wide(6, 13, 14, 6));
    b.op(mov32i(15, 0));
    b.op(mov32i(16, 0));
    b.cmp(0, Compare::Eq, 9, RZ);
    b.op(mov32i(19, 1));
    let skip = b.forward();
    let again = b.0.len();
    b.load(ldg(17, 2, WORD, GPU));
    b.load(ldg(18, 4, WORD, GPU));
    b.wait();
    b.op(ffma(16, 17, 18, 16));
    b.op(imad_wide(2, 8, 14, 2));
    b.op(imad_wide(4, 19, 14, 4));
    b.op(iadd_imm(15, 15, 1));
    b.cmp(0, Compare::Lt, 15, 9);
    b.branch(0, again);
    b.land(skip, 0);
    b.op(lop3(19, 10, 11, RZ, 0xfc)); // low | high
    b.cmp(1, Compare::Ne, 19, RZ);
    b.op(imad_wide(10, 13, 14, 10));
    b.read(ldg(17, 10, WORD, GPU).pred(1, false));
    b.op(ffma(16, 17, 12, 16).pred(1, false));
    b.op(stg(6, 16, WORD, GPU));
    b.op(exit());
    b.finish(m)
}

/// Build both stages in launch order (indexed down, weighted reduce).
pub fn build_moe_k32_down_weighted_reduce_cubin() -> (Image, Image) {
    (
        build_moe_k32_down_indexed_cubin(),
        build_moe_weighted_reduce_f32_cubin(),
    )
}

fn warp_fold(b: &mut Code, reg: u8, lanes: u32, maximum: bool) {
    for bit in 0..lanes.trailing_zeros() {
        b.read(shfl_bfly(26, reg, 1 << bit));
        b.op(if maximum {
            fmnmx(reg, reg, 26, true)
        } else {
            fadd(reg, reg, 26)
        });
    }
}

// Warp sums/maxima are reduced a second time in every warp. R18 names
// this warp's scratch word, R19 names lane % warp_count's scratch word.
fn block_fold(b: &mut Code, reg: u8, threads: u32, maximum: bool) {
    warp_fold(b, reg, 32, maximum);
    b.store(sts(18, reg, WORD, (4 * threads) as i32).pred(2, false));
    b.op(bar_sync());
    b.read(lds(reg, 19, WORD, (4 * threads) as i32));
    warp_fold(b, reg, threads / 32, maximum);
    b.op(bar_sync());
}

/// Router for 1..=1024 finite expert logits. Launch one CTA with exactly
/// manifest.max_threads_per_block threads. ABI (x*, router_w*, ids*, weights*, h).
/// One warp per expert row, then a CTA-wide softmax. Equal FP32 probabilities
/// are ranked by ascending expert ID, including ties caused by underflow.
pub fn build_moe_router_topk_f32_cubin(num_experts: usize, top_k: usize) -> Image {
    assert!((1..=1024).contains(&num_experts) && (1..=num_experts).contains(&top_k));
    let e = num_experts as u32;
    let threads = (e.next_power_of_two() * 4).clamp(32, 1024);
    let warps = threads / 32;
    let m = manifest(
        "moe_router_topk_f32",
        vec![
            KernelParam::ptr("x"),
            KernelParam::ptr("router_w"),
            KernelParam::ptr("out_ids"),
            KernelParam::ptr("out_weights"),
            KernelParam::u32("h"),
        ],
        threads,
        52,
        (threads + warps) * 4,
    );
    let mut b = Code::default();
    b.params(&m, &[2, 4, 6, 8, 10]);
    b.load(s2r(11, Special::TidX));
    b.load(s2r(12, Special::LaneId));
    b.op(mov32i(14, 4));
    b.op(mov32i(15, warps));
    b.op(mov32i(17, e));
    b.wait();
    b.op(shr(13, 11, 5));
    b.op(imad(18, 13, 14, RZ));
    b.op(mov32i(19, warps - 1));
    b.op(lop3(19, 12, 19, RZ, 0xc0));
    b.op(imad(19, 19, 14, RZ));
    b.op(imad(27, 11, 14, RZ));
    b.op(mov32i(26, f32::NEG_INFINITY.to_bits()));
    b.store(sts(27, 26, WORD, 0));
    b.op(bar_sync());
    b.cmp(2, Compare::Eq, 12, RZ); // warp leader throughout
    b.op(mov(16, 13));
    b.op(shr(30, 10, 8)); // complete 256-column chunks
    b.op(mov32i(31, 256));
    // Aligned full chunks allow each lane to request four adjacent words.
    b.op(lop3(28, 2, 4, RZ, 0xfc));
    b.op(mov32i(29, 15));
    b.op(lop3(28, 28, 29, RZ, 0xc0));
    b.op(mov32i(29, 255));
    b.op(lop3(28, 10, 29, 28, 0xea));
    b.cmp(4, Compare::Ne, 28, RZ); // scalar/unaligned path
    b.op(mov32i(48, 16));
    b.op(sel(48, 14, 48, 4, false));
    let next_row = b.0.len();
    // Map unused warps in the final round to a readable row.
    b.cmp(3, Compare::Lt, 16, 17);
    b.op(sel(28, 16, RZ, 3, false));
    b.op(imad(28, 28, 14, RZ));
    b.op(imad_wide(22, 28, 10, 4));
    b.op(imad_wide(22, 12, 48, 22));
    b.op(imad_wide(20, 12, 48, 2));
    b.op(mov32i(24, 0));
    b.op(mov32i(25, 0));
    b.cmp(0, Compare::Eq, 30, RZ);
    let no_chunks = b.forward();
    let scalar = b.forward();
    let chunks = |b: &mut Code, width, registers| {
        let chunk = b.0.len();
        for j in (0..8).step_by(registers) {
            b.load(ldg_off(32 + j, 22, width, GPU, 128 * i32::from(j)));
            b.load(ldg_off(40 + j, 20, width, GPU, 128 * i32::from(j)));
        }
        b.wait();
        for j in 0..8 {
            b.op(ffma(25, 32 + j, 40 + j, 25));
        }
        b.op(imad_wide(20, 31, 14, 20));
        b.op(imad_wide(22, 31, 14, 22));
        b.op(iadd_imm(24, 24, 1));
        b.cmp(0, Compare::Lt, 24, 30);
        b.branch(0, chunk);
    };
    chunks(&mut b, Width::B128, 4);
    let full_row = b.forward();
    b.land(scalar, 4);
    chunks(&mut b, WORD, 1);
    b.land(no_chunks, 0);
    b.op(imad(24, 24, 31, RZ));
    b.cmp(0, Compare::Eq, 24, 10);
    let no_tail = b.forward();
    for j in 0..8 {
        b.op(iadd3_imm(28, 24, 32 * j, 12));
        b.cmp(0, Compare::Lt, 28, 10);
        b.load(ldg_off(32, 22, WORD, GPU, 128 * j).pred(0, false));
        b.load(ldg_off(40, 20, WORD, GPU, 128 * j).pred(0, false));
        b.wait();
        b.op(ffma(25, 32, 40, 25).pred(0, false));
    }
    b.land(no_tail, 0);
    b.land(full_row, 7);
    warp_fold(&mut b, 25, 32, false);
    b.op(imad(28, 16, 14, RZ));
    // All lanes agree on the warp sum. Only lane zero writes the row.
    b.store(sts(28, 25, WORD, 0).pred(2, false));
    b.op(iadd_imm(16, 16, warps as i32));
    b.op(mov32i(28, e.next_multiple_of(warps)));
    b.cmp(0, Compare::Lt, 16, 28);
    b.branch(0, next_row);
    b.op(bar_sync());
    b.read(lds(25, 27, WORD, 0));
    b.cmp(3, Compare::Lt, 11, 17);
    b.op(mov32i(28, f32::NEG_INFINITY.to_bits()));
    b.op(sel(25, 25, 28, 3, false));
    b.op(mov(29, 25));
    block_fold(&mut b, 29, threads, true);
    b.op(fsub(25, 25, 29));
    b.op(mov32i(28, std::f32::consts::LOG2_E.to_bits()));
    b.op(fmul(25, 25, 28));
    b.read(mufu(25, 25, Mufu::Ex2));
    b.op(mov(29, 25));
    block_fold(&mut b, 29, threads, false);
    b.read(mufu(29, 29, Mufu::Rcp));
    b.op(fmul(25, 25, 29));
    b.store(sts(27, 25, WORD, 0));
    b.op(bar_sync());

    // Split one expert's comparisons across adjacent lanes. Nonnegative
    // probabilities sort by their IEEE bits. Adding one to an earlier peer's
    // bits implements >= instead of >, including when both probabilities are 0.
    let lanes = (threads / e.next_power_of_two()).min(32);
    b.op(shr(21, 11, lanes.trailing_zeros() as u8)); // candidate expert
    b.op(imad(22, 21, 14, RZ)); // shared byte offset
    b.read(lds(23, 22, WORD, 0));
    b.op(mov32i(16, lanes - 1));
    b.op(lop3(16, 11, 16, RZ, 0xc0)); // first peer for this lane
    b.op(mov32i(24, 0));
    // A padded peer has zero probability and follows every valid candidate.
    let groups = e.div_ceil(lanes);
    let unroll = (1 << groups.trailing_zeros()).min(8);
    let ranks = b.0.len();
    b.op(imad(28, 16, 14, RZ));
    for j in 0..unroll {
        b.load(lds(32 + j as u8, 28, WORD, (4 * j * lanes) as i32));
    }
    b.wait();
    for j in 0..unroll {
        let peer = 32 + j as u8;
        b.op(iadd_imm(28, 16, (j * lanes) as i32));
        b.cmp(0, Compare::Lt, 28, 21);
        b.op(iadd_imm(peer, peer, 1).pred(0, false));
        b.cmp(0, Compare::Gt, peer, 23);
        b.op(iadd_imm(24, 24, 1).pred(0, false));
    }
    b.op(iadd_imm(16, 16, (lanes * unroll) as i32));
    b.op(mov32i(28, groups * lanes));
    b.cmp(0, Compare::Lt, 16, 28);
    b.branch(0, ranks);
    for bit in 0..lanes.trailing_zeros() {
        b.read(shfl_bfly(26, 24, 1 << bit));
        b.op(iadd3(24, 24, 26, RZ));
    }
    b.op(bar_sync()); // all probability reads complete before reusing shared memory
    b.op(mov32i(16, lanes - 1));
    b.op(lop3(16, 11, 16, RZ, 0xc0));
    b.cmp(0, Compare::Eq, 16, RZ);
    b.store(sts(22, 24, WORD, 0).pred(0, false));
    b.op(bar_sync());
    b.read(lds(24, 27, WORD, 0));
    b.op(mov32i(28, top_k as u32));
    b.op(sel(24, 24, 28, 3, false));
    b.cmp(1, Compare::Lt, 24, 28);
    b.op(sel(29, 25, RZ, 1, false));
    block_fold(&mut b, 29, threads, false);
    b.read(mufu(29, 29, Mufu::Rcp));
    b.op(fmul(25, 25, 29));
    b.op(imad_wide(6, 24, 14, 6));
    b.op(imad_wide(8, 24, 14, 8));
    b.op(stg(6, 11, WORD, GPU).pred(1, false));
    b.op(stg(8, 25, WORD, GPU).pred(1, false));
    b.op(exit());
    b.finish(m)
}

// Chain the shuffle scoreboard directly to its consuming arithmetic instruction.
fn router_warp_fold(b: &mut Code, reg: u8, lanes: u32, maximum: bool) {
    for bit in 0..lanes.trailing_zeros() {
        b.load(shfl_bfly(26, reg, 1 << bit));
        let fold = if maximum {
            fmnmx(reg, reg, 26, true)
        } else {
            fadd(reg, reg, 26)
        };
        b.0.push(fold.with_wait(1).with_stall(8));
    }
}

// Read the same aligned short vector in every warp. Adjacent pairs are
// reduced first, giving all lanes an identical floating-point reduction tree.
fn fold_shared_tile(b: &mut Code, words: u32, scratch: i32, maximum: bool) {
    let width = match words {
        1 => WORD,
        2 => Width::B64,
        _ => Width::B128,
    };
    for i in (0..words).step_by(words.min(4) as usize) {
        b.0.push(
            lds(28 + i as u8, RZ, width, scratch + 4 * i as i32)
                .with_write_sb((i / 16) as u8)
                .with_stall(1),
        );
    }
    b.op(nop().with_wait(if words > 16 { 3 } else { 1 }));
    let mut step = 1;
    while step < words {
        for i in (0..words).step_by(2 * step as usize) {
            let a = 28 + i as u8;
            let other = a + step as u8;
            let op = if maximum {
                fmnmx(a, a, other, true)
            } else {
                fadd(a, a, other)
            };
            b.0.push(op.with_stall(if i + 2 * step == words { 8 } else { 1 }));
        }
        step *= 2;
    }
    b.op(mov(29, 28));
}

// R18 addresses warp-leader write slots.
// Each invocation has its own scratch space, so only the producer barrier is needed.
fn router_block_fold(b: &mut Code, threads: u32, maximum: bool, scratch: i32) {
    router_warp_fold(b, 29, 32, maximum);
    b.store(sts(18, 29, WORD, scratch).pred(2, false));
    b.op(bar_sync());
    fold_shared_tile(b, threads / 32, scratch, maximum);
}

/// One 128-thread CTA per expert. ABI (x*, router_w*, logits*).
/// Both inputs are 16-byte aligned, with 2048 FP32 elements per row.
pub fn build_moe_router_logits_f32_cubin() -> Image {
    router_logits(false)
}

/// CTA 256 writes sigmoid(dot(x, shared_w)) into the separate scalar output.
pub fn build_qwen4_router_shared_gate_cubin() -> Image {
    router_logits(true)
}

fn router_logits(shared: bool) -> Image {
    let mut params = vec![
        KernelParam::ptr("x"),
        KernelParam::ptr("router_w"),
        KernelParam::ptr("logits"),
    ];
    if shared {
        params.extend([KernelParam::ptr("shared_w"), KernelParam::ptr("gate")]);
    }
    let m = manifest(
        if shared {
            "qwen4_router_logits_shared_gate"
        } else {
            "moe_router_logits_f32"
        },
        params,
        128,
        64,
        16,
    );
    let mut b = Code::default();
    b.params(
        &m,
        if shared {
            &[2, 4, 6, 16, 18]
        } else {
            &[2, 4, 6]
        },
    );
    b.load(s2r(8, Special::TidX));
    b.load(s2r(9, Special::CtaidX));
    b.op(mov32i(10, 16));
    b.op(mov32i(11, 8192));
    b.wait();
    if shared {
        b.op(mov32i(12, 256));
        b.cmp(3, Compare::Eq, 9, 12);
        for (dst, src) in [(4, 16), (5, 17), (6, 18), (7, 19), (9, RZ)] {
            b.op(mov(dst, src).pred(3, false));
        }
    }
    b.op(imad_wide(4, 9, 11, 4));
    b.op(imad_wide(4, 8, 10, 4));
    b.op(imad_wide(2, 8, 10, 2));
    // Issue every vector load before consuming any of the four stripes.
    for stripe in 0..4u8 {
        let offset = i32::from(stripe) * 2048;
        b.load(ldg_hint(
            28 + 4 * stripe,
            4,
            Width::B128,
            GPU,
            offset,
            CacheHint::Constant,
        ));
        b.0.push(
            ldg_hint(
                44 + 4 * stripe,
                2,
                Width::B128,
                GPU,
                offset,
                CacheHint::Constant,
            )
            .with_write_sb(2)
            .with_stall(1),
        );
    }
    b.op(mov32i(10, 4));
    b.op(imad_wide(6, 9, 10, 6));
    b.op(shr(12, 8, 5));
    b.op(imad(12, 12, 10, RZ));
    b.op(mov32i(13, 31));
    b.op(lop3(13, 8, 13, RZ, 0xc0));
    b.cmp(2, Compare::Eq, 13, RZ);
    b.op(nop().with_wait(5));
    for i in 0..16 {
        let acc = 16 + i % 4;
        b.0.push(ffma(acc, 28 + i, 44 + i, if i < 4 { RZ } else { acc }).with_stall(2));
    }
    b.op(fadd(16, 16, 17));
    b.op(fadd(18, 18, 19));
    b.op(fadd(16, 16, 18));
    router_warp_fold(&mut b, 16, 32, false);
    b.store(sts(12, 16, WORD, 0).pred(2, false));
    b.op(bar_sync());
    // Only thread zero needs the four warp sums.
    b.cmp(0, Compare::Eq, 8, RZ);
    b.read(lds(16, RZ, Width::B128, 0).pred(0, false));
    b.op(fadd(16, 16, 17));
    b.op(fadd(18, 18, 19));
    b.op(fadd(16, 16, 18));
    if shared {
        let skip = b.0.len();
        b.op(nop());
        b.op(mov32i(17, (-std::f32::consts::LOG2_E).to_bits()));
        b.op(fmul(16, 16, 17));
        b.read(mufu(16, 16, Mufu::Ex2));
        b.op(mov32i(17, 1f32.to_bits()));
        b.op(fadd(16, 16, 17));
        b.read(mufu(16, 16, Mufu::Rcp));
        b.0[skip] = bra(16 * (b.0.len() - skip - 1) as i64)
            .pred(3, true)
            .with_stall(8);
    }
    b.op(stg(6, 16, WORD, GPU).pred(0, false));
    b.op(exit());
    b.finish(m)
}

/// HC down for N=256 or 260, K=pk=8192. Launch exactly ceil(N/rows)
/// CTAs of 256 threads with the seven-argument dense K32 ABI.
/// Each CTA covers two or four consecutive physical QPN lanes. The other
/// thread-index bits partition 256 K32 panels across eight warps.
pub fn build_qwen4_hc_down_multiwarp(rows: u32) -> Image {
    use crate::sm70_ext::{half_diff_f32, half_to_float, insert_masked, ldg_u16, shuffle_bfly};
    assert!(matches!(rows, 2 | 4));
    let m = manifest(
        "qwen4_k32_hc_down_multiwarp",
        vec![
            KernelParam::ptr("x"),
            KernelParam::ptr("packed"),
            KernelParam::ptr("y"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
            KernelParam::u32("code_bytes"),
            KernelParam::u32("pk"),
        ],
        256,
        96,
        8 * rows * 4,
    );
    let mut b = Code::default();
    b.params(&m, &[2, 4, 6, 8, 9, 10, 11]);
    b.read(s2r(0, Special::TidX));
    b.read(s2r(1, Special::CtaidX));
    let mask = |b: &mut Code, dst, src, bits| {
        b.op(mov32i(15, bits));
        b.op(lop3(dst, src, 15, RZ, 0xc0));
    };
    let madd = |b: &mut Code, dst, a, factor, add| {
        b.op(mov32i(15, factor));
        b.op(imad(dst, a, 15, add));
    };
    let advance = |b: &mut Code, dst, src, idx, bytes| {
        b.op(mov32i(15, bytes));
        b.op(imad_wide(dst, idx, 15, src));
    };
    mask(&mut b, 12, 0, rows - 1);
    madd(&mut b, 12, 1, rows, 12); // linear physical lane
    b.op(shr(13, 12, 5)); // N32 tile
    mask(&mut b, 12, 12, 31);
    mask(&mut b, 14, 12, 12);
    madd(&mut b, 14, 14, 2, RZ);
    madd(&mut b, 14, 13, 32, 14);
    b.op(shr(16, 12, 4));
    madd(&mut b, 14, 16, 4, 14);
    mask(&mut b, 16, 12, 3);
    b.op(iadd3(14, 14, 16, RZ)); // logical output row
    advance(&mut b, 6, 6, 14, 4);
    b.op(shr(16, 0, rows.trailing_zeros() as u8)); // K32 panel
    advance(&mut b, 18, 4, 10, 1); // scale plane
    madd(&mut b, 17, 13, 256, 16);
    madd(&mut b, 20, 17, 32, 12);
    advance(&mut b, 4, 4, 20, 16);
    b.op(shr(17, 17, 2));
    madd(&mut b, 17, 17, 32, 12);
    advance(&mut b, 18, 18, 17, 2);
    advance(&mut b, 2, 2, 16, 128);
    for (r, value) in [
        (20, 0x64006400),
        (21, 0x54005400),
        (22, 0x6408),
        (23, 0x5480),
    ] {
        b.op(mov32i(r, value));
    }
    b.op(mov(24, RZ));
    let stride = 256 / rows;
    for pass in 0..rows {
        // One coalesced 16-byte code load per lane, plus 32 FP32 activations.
        b.load(ldg_off(
            28,
            4,
            Width::B128,
            GPU,
            (pass * stride * 512) as i32,
        ));
        for v in 0..8 {
            b.load(ldg_off(
                32 + 4 * v,
                2,
                Width::B128,
                GPU,
                (pass * stride * 128) as i32 + i32::from(v) * 16,
            ));
        }
        b.load(ldg_u16(25, 18));
        b.wait();
        b.op(half_to_float(25, 25));
        for word in 0..4u8 {
            let src = 28 + word;
            b.0.push(shr(26, src, 8).with_stall(4));
            for j in 0..4u8 {
                b.0.push(
                    insert_masked(
                        64 + j,
                        if j < 2 { src } else { 26 },
                        [0x000f000f, 0x00f000f0][usize::from(j % 2)],
                        20 + j % 2,
                    )
                    .with_stall(if j == 3 { 4 } else { 1 }),
                );
            }
            for j in 0..8u8 {
                b.0.push(
                    half_diff_f32(68 + j, 64 + j % 4, j >= 4, 22 + j % 2).with_stall(if j == 7 {
                        4
                    } else {
                        1
                    }),
                );
            }
            for j in 0..8u8 {
                let col = voltasass_pack::qpn::PI[usize::from(j)] as u8;
                let acc = 76 + j % 4;
                b.0.push(
                    ffma(
                        acc,
                        68 + j,
                        32 + 8 * word + col,
                        if word == 0 && j < 4 { RZ } else { acc },
                    )
                    .with_stall(if j == 7 { 5 } else { 2 }),
                );
            }
        }
        b.op(fadd(76, 76, 77));
        b.op(fadd(78, 78, 79));
        b.op(fadd(76, 76, 78));
        b.op(ffma(24, 76, 25, 24));
        if pass + 1 < rows {
            b.op(mov32i(17, stride * 16));
            advance(&mut b, 18, 18, 17, 1);
        }
    }
    let fold = |b: &mut Code, first: u32| {
        let mut delta = first;
        while delta >= rows {
            b.read(shuffle_bfly(25, 24, delta as u8));
            b.op(fadd(24, 24, 25));
            delta /= 2;
        }
    };
    fold(&mut b, 16);
    mask(&mut b, 12, 0, rows - 1);
    b.op(shr(13, 0, 5));
    madd(&mut b, 13, 13, rows, 12);
    madd(&mut b, 13, 13, 4, RZ);
    mask(&mut b, 16, 0, 31);
    b.op(mov32i(15, rows));
    b.cmp(0, Compare::Lt, 16, 15);
    b.store(sts(13, 24, WORD, 0).pred(0, false));
    b.op(bar_sync());
    mask(&mut b, 13, 0, 8 * rows - 1);
    madd(&mut b, 13, 13, 4, RZ);
    b.read(lds(24, 13, WORD, 0));
    fold(&mut b, 4 * rows);
    b.op(mov32i(15, rows));
    b.cmp(0, Compare::Ge, 0, 15);
    b.op(exit().pred(0, false));
    b.op(mov32i(15, 0.25f32.to_bits()));
    b.op(fmul(24, 24, 15));
    b.op(mov32i(15, 256));
    b.cmp(0, Compare::Lt, 14, 15);
    b.op(mov32i(15, (-std::f32::consts::LOG2_E).to_bits()));
    b.op(fmul(25, 24, 15));
    b.read(mufu(25, 25, Mufu::Ex2));
    b.op(mov32i(15, 1f32.to_bits()));
    b.op(fadd(25, 25, 15));
    b.read(mufu(25, 25, Mufu::Rcp));
    b.op(fmul(24, 24, 25).pred(0, false));
    b.op(stg(6, 24, WORD, GPU));
    b.op(exit());
    b.finish(m)
}

fn count_router_peers(b: &mut Code, rank: u8, base: u8, count: u8, cmp: Compare, threshold: u8) {
    // Interleave independent comparisons so that each predicate is ready
    // before its dependent add. Keep P2 for the block reduction.
    let predicates = [0, 1, 3, 4];
    for first in (0..count).step_by(4) {
        let chunk = &predicates[..usize::from((count - first).min(4u8))];
        for (i, &p) in chunk.iter().enumerate() {
            b.0.push(
                isetp_u32(p, cmp, base + first + i as u8, threshold)
                    .with_stall(if i + 1 == chunk.len() { 12 } else { 2 }),
            );
        }
        for &p in chunk {
            b.0.push(iadd_imm(rank, rank, 1).pred(p, false).with_stall(4));
        }
    }
}

/// Single CTA with the manifest block size. ABI (logits*, out_ids*, out_weights*).
/// Ranks finite logits by FP32 softmax probability, breaking ties by ascending ID.
pub fn build_moe_softmax_topk_f32_cubin(num_experts: usize, top_k: usize) -> Image {
    assert!((1..=1024).contains(&num_experts) && (1..=num_experts).contains(&top_k));
    let threads = (num_experts as u32).next_power_of_two().max(32);
    let warps = threads / 32;
    let m = manifest(
        "moe_softmax_topk_f32",
        vec![
            KernelParam::ptr("logits"),
            KernelParam::ptr("out_ids"),
            KernelParam::ptr("out_weights"),
        ],
        threads,
        64,
        threads * 8 + (2 * warps + (top_k as u32).min(32).max(warps)) * 4,
    );
    let mut b = Code::default();
    b.load(s2r(11, Special::TidX));
    b.load(s2r(12, Special::LaneId));
    b.params(&m, &[2, 6, 8]);
    b.op(mov32i(14, 4));
    b.op(mov32i(15, num_experts as u32));
    b.wait();
    b.op(imad_wide(2, 11, 14, 2));
    b.cmp(3, Compare::Lt, 11, 15);
    b.op(mov32i(25, f32::NEG_INFINITY.to_bits()));
    b.load(ldg(25, 2, WORD, GPU).pred(3, false));
    b.op(shr(13, 11, 5));
    b.op(imad(18, 13, 14, RZ));
    b.op(imad(27, 11, 14, RZ));
    b.cmp(2, Compare::Eq, 12, RZ);
    b.op(mov(29, 25).with_wait(1));
    let scratch = (threads * 8) as i32;
    let stride = (warps * 4) as i32;
    router_block_fold(&mut b, threads, true, scratch);
    b.op(fsub(25, 25, 29));
    b.op(mov32i(28, std::f32::consts::LOG2_E.to_bits()));
    b.op(fmul(25, 25, 28));
    b.read(mufu(25, 25, Mufu::Ex2));
    b.op(mov(29, 25));
    router_block_fold(&mut b, threads, false, scratch + stride);
    b.read(mufu(29, 29, Mufu::Rcp));
    b.op(fmul(25, 25, 29));

    // Circular warp-local window. Incrementing the second copy's positive
    // float bits counts equal probabilities only when the peer ID is lower.
    b.op(mov32i(20, 128));
    b.op(imad(20, 13, 20, 27));
    b.store(sts(20, 25, WORD, 0));
    b.op(iadd_imm(21, 25, 1));
    b.store(sts(20, 21, WORD, 128));
    b.op(bar_sync());
    b.op(mov32i(24, 0));
    for peer in 1..32 {
        b.0.push(
            lds(29 + peer, 20, WORD, 4 * i32::from(peer))
                .with_write_sb((peer - 1) / 6)
                .with_stall(1),
        );
    }
    b.op(nop().with_wait(63));
    count_router_peers(&mut b, 24, 30, 31, Compare::Gt, 25);
    b.op(bar_sync());
    // Store each warp's probabilities and IDs in descending stable order.
    b.op(mov32i(20, 128));
    b.op(imad(20, 13, 20, RZ));
    b.op(imad(21, 24, 14, 20));
    b.store(sts(21, 25, WORD, 0));
    b.store(sts(21, 11, WORD, (threads * 4) as i32));
    b.op(bar_sync());

    // Only the first min(k,32) entries from any warp can win. Divide
    // comparisons for each candidate across a power-of-two group of lanes.
    let slots = (top_k as u32).next_power_of_two().min(32);
    let group = 32 / slots;
    b.op(shr(22, 12, group.trailing_zeros() as u8));
    b.op(imad(21, 22, 14, 20));
    b.load(lds(25, 21, WORD, 0));
    b.load(lds(23, 21, WORD, (threads * 4) as i32));
    b.op(mov32i(16, group - 1));
    b.op(lop3(16, 12, 16, RZ, 0xc0));
    b.op(mov32i(24, 0));
    b.op(mov32i(10, 128));
    b.wait();
    let loop_start = b.0.len();
    b.op(imad(20, 16, 10, RZ));
    if group > warps {
        b.op(mov32i(31, warps));
        b.cmp(0, Compare::Lt, 16, 31);
        b.op(sel(20, 20, RZ, 0, false));
    }
    // Fetch independent peer tiles together before counting either one.
    let rounds = warps.div_ceil(group);
    let batch = rounds.min(32 / slots);
    let width = match slots {
        1 => WORD,
        2 => Width::B64,
        _ => Width::B128,
    };
    for tile in 0..batch {
        for i in (0..slots).step_by(slots.min(4) as usize) {
            let word = (tile * slots + i) as u8;
            let offset = (tile * group * 128 + 4 * i) as i32;
            b.0.push(
                lds(28 + word, 20, width, offset)
                    .with_write_sb(word / 16)
                    .with_stall(1),
            );
        }
    }
    b.op(iadd_imm(4, 25, 1));
    b.op(nop().with_wait(if slots * batch > 16 { 3 } else { 1 }));
    for tile in 0..batch {
        b.op(iadd_imm(5, 16, (tile * group) as i32));
        b.cmp(0, Compare::Lt, 5, 13);
        b.op(sel(21, 25, 4, 0, false));
        b.op(mov32i(17, 0));
        count_router_peers(
            &mut b,
            17,
            (28 + tile * slots) as u8,
            slots as u8,
            Compare::Ge,
            21,
        );
        b.cmp(0, Compare::Eq, 5, 13);
        b.op(sel(17, 22, 17, 0, false));
        if group > warps {
            b.op(mov32i(3, warps));
            b.cmp(0, Compare::Lt, 5, 3);
            b.op(sel(17, 17, RZ, 0, false));
        }
        b.op(iadd3(24, 24, 17, RZ));
    }
    if batch < rounds {
        b.op(iadd_imm(16, 16, (batch * group) as i32));
        b.op(mov32i(3, warps));
        b.cmp(0, Compare::Lt, 16, 3);
        b.branch(0, loop_start);
    }
    for bit in 0..group.trailing_zeros() {
        b.read(shfl_bfly(26, 24, 1 << bit));
        b.op(iadd3(24, 24, 26, RZ));
    }
    b.op(mov32i(28, top_k as u32));
    b.op(mov32i(16, group - 1));
    b.op(lop3(16, 12, 16, RZ, 0xc0));
    b.cmp(0, Compare::Eq, 16, RZ);
    b.op(sel(24, 24, 28, 0, false));
    b.cmp(1, Compare::Lt, 24, 28);
    if top_k <= 32 {
        // All winners fit in one warp. Every warp reads the same short vector
        // and computes the selected mass without another inter-warp reduction.
        b.op(imad(20, 24, 14, RZ));
        b.store(sts(20, 25, WORD, scratch + 2 * stride).pred(1, false));
        b.op(bar_sync());
        let selected = scratch + 2 * stride;
        if top_k.is_power_of_two() && selected % (4 * slots.min(4) as i32) == 0 {
            fold_shared_tile(&mut b, slots, selected, false);
        } else {
            b.op(mov32i(20, slots - 1));
            b.op(lop3(20, 12, 20, RZ, 0xc0));
            b.cmp(0, Compare::Lt, 20, 28);
            b.op(imad(20, 20, 14, RZ));
            b.op(mov32i(29, 0));
            b.read(lds(29, 20, WORD, selected).pred(0, false));
            router_warp_fold(&mut b, 29, slots, false);
        }
    } else {
        b.op(sel(29, 25, RZ, 1, false));
        router_block_fold(&mut b, threads, false, scratch + 2 * stride);
    }
    b.read(mufu(29, 29, Mufu::Rcp));
    b.op(fmul(25, 25, 29));
    b.op(imad_wide(6, 24, 14, 6));
    b.op(imad_wide(8, 24, 14, 8));
    b.op(stg(6, 23, WORD, GPU).pred(1, false));
    b.op(stg(8, 25, WORD, GPU).pred(1, false));
    b.op(exit());
    b.finish(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{ffi::c_void, process::Command};
    use voltasass_pack::{pack_q4s_qpn, repack_k16_to_k32};
    use voltasass_runtime::{
        CudaContext, CudaDriver, CudaFunction, CudaStream, CudaTimer, DeviceBuffer,
    };

    const GUARD: usize = 32;
    const CANARY: u32 = 0x7fc5_eead;

    struct Guarded(DeviceBuffer);
    impl Guarded {
        fn new(ctx: &CudaContext, words: &[u32]) -> Self {
            let mut host = Vec::with_capacity(words.len() + 2 * GUARD);
            host.resize(GUARD, CANARY);
            host.extend_from_slice(words);
            host.resize(host.len() + GUARD, CANARY);
            let mut buf = ctx.alloc(host.len() * 4).unwrap();
            buf.copy_from(&host).unwrap();
            Self(buf)
        }
        fn floats(ctx: &CudaContext, x: &[f32]) -> Self {
            Self::new(ctx, &x.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        }
        fn ptr(&self) -> u64 {
            self.0.device_ptr() + GUARD as u64 * 4
        }
        fn read(&self) -> Vec<u32> {
            let mut words = vec![0; self.0.size_bytes() / 4];
            self.0.copy_to(&mut words).unwrap();
            assert!(words[..GUARD]
                .iter()
                .chain(&words[words.len() - GUARD..])
                .all(|&x| x == CANARY));
            words.truncate(words.len() - GUARD);
            words.drain(..GUARD);
            words
        }
        fn values(&self) -> Vec<f32> {
            self.read().into_iter().map(f32::from_bits).collect()
        }
    }

    fn kernel(ctx: &CudaContext, image: Image) -> (CudaFunction, u32) {
        let (m, bytes) = image;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "{}-{}-{}.cubin",
            m.name,
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, &bytes).unwrap();
        let out = Command::new("cuobjdump")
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
        let asm = String::from_utf8_lossy(&out.stdout);
        if m.name == "moe_router_logits_f32" {
            assert_eq!(asm.matches("LDG.E.128").count(), 8);
        }
        assert!(asm.contains(&m.name) && asm.contains("STG.E") && !asm.contains("INVALID"));
        (
            ctx.load_cubin(&bytes)
                .unwrap()
                .get_function(&m.name)
                .unwrap(),
            m.max_threads_per_block,
        )
    }

    // The driver copies each argument's manifest size. Narrow scalars occupy
    // the low four bytes of a little-endian slot, pointers occupy all eight.
    #[cfg(target_endian = "little")]
    fn launch(f: &(CudaFunction, u32), grid: [u32; 3], stream: &CudaStream, args: &mut [u64]) {
        let mut ptrs: Vec<_> = args
            .iter_mut()
            .map(|v| (v as *mut u64).cast::<c_void>())
            .collect();
        unsafe {
            f.0.launch(grid, [f.1, 1, 1], 0, stream.as_raw(), &mut ptrs)
                .unwrap();
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn route(x: &[f32], w: &[f32], k: usize) -> (Vec<u32>, Vec<f64>) {
        let logits: Vec<f64> = w
            .chunks_exact(x.len())
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum()
            })
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<_> = logits.iter().map(|&l| (l - max).exp()).collect();
        let z = p.iter().sum::<f64>();
        p.iter_mut().for_each(|v| *v /= z);
        let mut ids: Vec<_> = (0..p.len()).collect();
        ids.sort_by(|&i, &j| p[j].total_cmp(&p[i]).then(i.cmp(&j)));
        ids.truncate(k);
        let z = ids.iter().map(|&i| p[i]).sum::<f64>();
        let weights = ids.iter().map(|&i| p[i] / z).collect();
        (ids.into_iter().map(|i| i as u32).collect(), weights)
    }

    fn close(name: &str, got: &[f32], expected: &[f64], limit: f64) {
        assert_eq!(got.len(), expected.len());
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{name} contains nonfinite output"
        );
        let err = got
            .iter()
            .zip(expected)
            .map(|(&a, &b)| (f64::from(a) - b).powi(2))
            .sum::<f64>();
        let rel = (err / dot(expected, expected).max(f64::MIN_POSITIVE)).sqrt();
        assert!(rel <= limit, "{name}: relative L2 {rel}");
        println!("{name} relative L2 {rel:e}");
    }

    fn random(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }

    // Use logical row-major nibbles and exactly representable group scales for
    // the oracle. Only the device input passes through the K32 repacker.
    fn projection(n: usize, k: usize, s: &mut u32, x: &[f64]) -> (Vec<u32>, Vec<f64>) {
        let codes: Vec<_> = (0..n * k).map(|_| (random(s) & 15) as u8).collect();
        let groups = k.div_ceil(128);
        let scales: Vec<_> = (0..n * groups)
            .map(|_| 0x1c00 + ((random(s) & 3) as u16) * 0x400)
            .collect();
        let rows = codes
            .chunks_exact(k)
            .zip(scales.chunks_exact(groups))
            .map(|(row, ss)| {
                row.iter()
                    .zip(x)
                    .enumerate()
                    .map(|(j, (&v, &a))| {
                        let scale = 2f64.powi(i32::from(ss[j / 128] >> 10) - 15);
                        (f64::from(v) - 8.) * scale * a
                    })
                    .sum()
            })
            .collect();
        let pack = repack_k16_to_k32(&pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap()).unwrap();
        let payload = pack
            .payload()
            .chunks_exact(4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .collect();
        (payload, rows)
    }

    #[test]
    fn live_moe_decode_graph() {
        const E: usize = 256;
        const K: usize = 8;
        const H: usize = 2048;
        const I: usize = 512;
        let driver = CudaDriver::load().unwrap();
        let dev = driver.find_sm70_device().unwrap();
        let ctx = driver.retain_primary(dev.ordinal).unwrap();
        let stream = ctx.create_stream().unwrap();
        let router = kernel(&ctx, build_moe_router_topk_f32_cubin(E, K));
        let pair = kernel(&ctx, build_moe_k32_paired_swiglu_indexed_cubin());
        let (down, reduce) = build_moe_k32_down_weighted_reduce_cubin();
        let down = kernel(&ctx, down);
        let reduce = kernel(&ctx, reduce);
        let mut s = 0xf812bdf3;
        let mut x: Vec<_> = (0..H)
            .map(|_| (random(&mut s) as i32 as f32) / (i32::MAX as f32))
            .collect();
        x[0] = 1.;
        let mut w: Vec<_> = (0..E * H)
            .map(|_| (random(&mut s) as i32 as f32) * 1.0e-13)
            .collect();
        for (rank, id) in [255, 15, 121, 243, 5, 82, 63, 201, 230]
            .into_iter()
            .enumerate()
        {
            w[id * H] = 3. - 0.18 * rank as f32;
        }
        // Duplicate two rows at the cutoff and two above it.
        w.copy_within(201 * H..202 * H, 230 * H);
        w.copy_within(15 * H..16 * H, 121 * H);
        let (ids, weights) = route(&x, &w, K);
        assert_eq!(ids, [255, 15, 121, 243, 5, 82, 63, 201]);
        let x64 = x.iter().copied().map(f64::from).collect::<Vec<_>>();
        let gate_bytes = 2 * I * H / 2 + 2 * I * (H / 128) * 2;
        let down_bytes = H * I / 2 + H * (I / 128) * 2;
        // Nonzero alignment gaps prevent a mistaken implicit payload stride from passing.
        let gate_stride = gate_bytes + 256;
        let down_stride = down_bytes + 256;
        let mut gates = vec![0; E * gate_stride / 4];
        let mut downs = vec![0; E * down_stride / 4];
        let mut mids = vec![];
        let mut partials = vec![];
        let mut expected = vec![0.; H];
        for (&id, &weight) in ids.iter().zip(&weights) {
            let (payload, gu) = projection(2 * I, H, &mut s, &x64);
            let offset = id as usize * gate_stride / 4;
            gates[offset..offset + payload.len()].copy_from_slice(&payload);
            let mid: Vec<_> = gu
                .chunks_exact(2)
                .map(|p| p[0] / (1. + (-p[0]).exp()) * p[1])
                .collect();
            let (payload, partial) = projection(H, I, &mut s, &mid);
            let offset = id as usize * down_stride / 4;
            downs[offset..offset + payload.len()].copy_from_slice(&payload);
            for (y, &value) in expected.iter_mut().zip(&partial) {
                *y += weight * value;
            }
            mids.extend(mid);
            partials.extend(partial);
        }
        let dx = Guarded::floats(&ctx, &x);
        let dw = Guarded::floats(&ctx, &w);
        let gates = Guarded::new(&ctx, &gates);
        let downs = Guarded::new(&ctx, &downs);
        let di = Guarded::new(&ctx, &[u32::MAX; K]);
        let weights_gpu = Guarded::new(&ctx, &[CANARY; K]);
        let mid = Guarded::new(&ctx, &vec![CANARY; K * I]);
        let partial = Guarded::new(&ctx, &vec![CANARY; K * H]);
        let y = Guarded::new(&ctx, &vec![CANARY; H]);

        stream.begin_capture().unwrap();
        launch(
            &router,
            [1, 1, 1],
            &stream,
            &mut [dx.ptr(), dw.ptr(), di.ptr(), weights_gpu.ptr(), H as u64],
        );
        launch(
            &pair,
            [64, K as u32, 1],
            &stream,
            &mut [
                dx.ptr(),
                gates.ptr(),
                mid.ptr(),
                (2 * I) as u64,
                H as u64,
                (2 * I * H / 2) as u64,
                H as u64,
                di.ptr(),
                gate_stride as u64,
            ],
        );
        launch(
            &down,
            [128, K as u32, 1],
            &stream,
            &mut [
                mid.ptr(),
                downs.ptr(),
                partial.ptr(),
                H as u64,
                I as u64,
                (H * I / 2) as u64,
                I as u64,
                di.ptr(),
                down_stride as u64,
            ],
        );
        let mut reduce_args = [
            partial.ptr(),
            weights_gpu.ptr(),
            y.ptr(),
            H as u64,
            K as u64,
            0,
            0,
        ];
        launch(&reduce, [16, 1, 1], &stream, &mut reduce_args);
        let graph = stream.end_capture().unwrap().instantiate().unwrap();
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(di.read(), ids);
        let actual = weights_gpu.values();
        close("router", &actual, &weights, 1e-5);
        assert!((actual.iter().sum::<f32>() - 1.).abs() < 1e-6);
        close("paired", &mid.values(), &mids, 5e-4);
        close("down", &partial.values(), &partials, 5e-4);
        close("reduce", &y.values(), &expected, 5e-4);

        for _ in 0..10 {
            graph.launch(&stream).unwrap();
        }
        stream.synchronize().unwrap();
        let mut samples = [0.; 31];
        for sample in &mut samples {
            let t = CudaTimer::start(&stream).unwrap();
            for _ in 0..10 {
                graph.launch(&stream).unwrap();
            }
            *sample = f64::from(t.elapsed_ms().unwrap()) * 100.;
        }
        samples.sort_by(f64::total_cmp);
        let us = samples[15];
        let expert_bytes = K * (gate_bytes + down_bytes);
        println!("{} four-kernel graph median {us:.6} us; {expert_bytes} active expert bytes, {:.6} GB/s; {} bytes including router, {:.6} GB/s",
            dev.name,expert_bytes as f64/(us*1000.),expert_bytes+E*H*4,(expert_bytes+E*H*4) as f64/(us*1000.));
        let shared: Vec<_> = (0..H).map(|i| (i as f32 - 1000.) / 1000.).collect();
        let shared_gpu = Guarded::floats(&ctx, &shared);
        reduce_args[5] = shared_gpu.ptr();
        reduce_args[6] = u64::from((-0.375f32).to_bits());
        launch(&reduce, [16, 1, 1], &stream, &mut reduce_args);
        stream.synchronize().unwrap();
        for (v, &extra) in expected.iter_mut().zip(&shared) {
            *v -= 0.375 * f64::from(extra);
        }
        close("shared reduce", &y.values(), &expected, 5e-4);
        for input in [&dx, &dw, &gates, &downs, &shared_gpu] {
            drop(input.read());
        }
    }

    #[test]
    fn two_stage_router_graph() {
        const E: usize = 256;
        const H: usize = 2048;
        const K: usize = 8;
        const REPEATS: usize = 32;
        let driver = CudaDriver::load().unwrap();
        let device = driver.find_sm70_device().unwrap();
        let ctx = driver.retain_primary(device.ordinal).unwrap();
        let stream = ctx.create_stream().unwrap();
        let legacy = kernel(&ctx, build_moe_router_topk_f32_cubin(E, K));
        let logits = kernel(&ctx, build_moe_router_logits_f32_cubin());
        let topk = kernel(&ctx, build_moe_softmax_topk_f32_cubin(E, K));
        let mut seed = 0xbedd1234;
        let mut rand = || random(&mut seed) as i32 as f32 / i32::MAX as f32;
        let x: Vec<_> = (0..H).map(|_| rand()).collect();
        let dx = Guarded::floats(&ctx, &x);
        for ties in [false, true] {
            let mut w: Vec<_> = (0..E * H).map(|_| rand() / 16.).collect();
            if ties {
                // Identical high rows straddle both warp boundaries and the cutoff.
                for id in [1, 2, 9, 31, 32, 78, 95, 184, 215, 255] {
                    w[id * H..(id + 1) * H].copy_from_slice(&x);
                }
            }
            let (expected_ids, expected_weights) = route(&x, &w, K);
            let expected_logits: Vec<f64> = w
                .chunks_exact(H)
                .map(|row| {
                    row.iter()
                        .zip(&x)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum()
                })
                .collect();
            let dw = Guarded::floats(&ctx, &w);
            let dl = Guarded::new(&ctx, &[CANARY; E]);
            let mut times = Vec::new();
            let mut reference = Vec::new();
            for split in [false, true] {
                let ids = Guarded::new(&ctx, &[CANARY; K]);
                let weights = Guarded::new(&ctx, &[CANARY; K]);
                stream.begin_capture().unwrap();
                for _ in 0..REPEATS {
                    if split {
                        launch(
                            &logits,
                            [E as u32, 1, 1],
                            &stream,
                            &mut [dx.ptr(), dw.ptr(), dl.ptr()],
                        );
                        launch(
                            &topk,
                            [1, 1, 1],
                            &stream,
                            &mut [dl.ptr(), ids.ptr(), weights.ptr()],
                        );
                    } else {
                        launch(
                            &legacy,
                            [1, 1, 1],
                            &stream,
                            &mut [dx.ptr(), dw.ptr(), ids.ptr(), weights.ptr(), H as u64],
                        );
                    }
                }
                let graph = stream.end_capture().unwrap().instantiate().unwrap();
                graph.launch(&stream).unwrap();
                stream.synchronize().unwrap();
                assert_eq!(ids.read(), expected_ids);
                let actual = weights.values();
                close("selected weights vs FP64", &actual, &expected_weights, 1e-5);
                if split {
                    close("selected weights vs legacy", &actual, &reference, 1e-5);
                    close("all logits", &dl.values(), &expected_logits, 1e-5);
                } else {
                    reference = actual.into_iter().map(f64::from).collect();
                }
                if !ties {
                    for _ in 0..256 {
                        graph.launch(&stream).unwrap();
                    }
                    stream.synchronize().unwrap();
                    let mut samples = [0.; 31];
                    for sample in &mut samples {
                        let timer = CudaTimer::start(&stream).unwrap();
                        graph.launch(&stream).unwrap();
                        *sample = f64::from(timer.elapsed_ms().unwrap()) * 1000. / REPEATS as f64;
                    }
                    samples.sort_by(f64::total_cmp);
                    times.push(samples[15]);
                }
            }
            if !ties {
                println!(
                    "{} graph median: one-stage {:.6} us, two-stage {:.6} us, {:.3}x",
                    device.name,
                    times[0],
                    times[1],
                    times[0] / times[1]
                );
            }
            drop(dw.read());
        }
        drop(dx.read());
    }

    #[test]
    fn softmax_router_partial_warps_and_underflow() {
        let driver = CudaDriver::load().unwrap();
        let ctx = driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        for (e, k) in [(1, 1), (37, 2), (193, 7), (256, 8), (1024, 41)] {
            let topk = kernel(&ctx, build_moe_softmax_topk_f32_cubin(e, k));
            // All but the last two probabilities round to zero in FP32.
            // Their unequal logits must still tie in ascending expert order.
            let x: Vec<_> = (0..e)
                .map(|i| {
                    if i + 2 >= e {
                        0.
                    } else {
                        -200. - (e - i) as f32
                    }
                })
                .collect();
            let logits = Guarded::floats(&ctx, &x);
            let ids = Guarded::new(&ctx, &vec![CANARY; k]);
            let weights = Guarded::new(&ctx, &vec![CANARY; k]);
            launch(
                &topk,
                [1, 1, 1],
                &stream,
                &mut [logits.ptr(), ids.ptr(), weights.ptr()],
            );
            stream.synchronize().unwrap();
            let head = e.min(2);
            let want: Vec<_> = (e - head..e)
                .chain(0..e - head)
                .take(k)
                .map(|i| i as u32)
                .collect();
            assert_eq!(ids.read(), want);
            let expected: Vec<_> = (0..k)
                .map(|i| {
                    if i < head {
                        1. / head.min(k) as f64
                    } else {
                        0.
                    }
                })
                .collect();
            close("underflow weights", &weights.values(), &expected, 1e-5);
            drop(logits.read());
        }
    }

    #[test]
    fn router_odd_width_and_uniform_ties() {
        let d = CudaDriver::load().unwrap();
        let ctx = d
            .retain_primary(d.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let (e, k, h) = (37, 5, 259);
        let f = kernel(&ctx, build_moe_router_topk_f32_cubin(e, k));
        let dx = Guarded::floats(&ctx, &vec![1.; h]);
        let ids = Guarded::new(&ctx, &vec![CANARY; k]);
        let weights = Guarded::new(&ctx, &vec![CANARY; k]);
        for tie in [true, false] {
            let mut w = vec![0.; e * h];
            for (i, row) in w.chunks_exact_mut(h).enumerate() {
                row[h - 1] = if tie { 0. } else { i as f32 };
            }
            let dw = Guarded::floats(&ctx, &w);
            let (want, p) = route(&vec![1.; h], &w, k);
            launch(
                &f,
                [1, 1, 1],
                &stream,
                &mut [dx.ptr(), dw.ptr(), ids.ptr(), weights.ptr(), h as u64],
            );
            stream.synchronize().unwrap();
            assert_eq!(ids.read(), want);
            close("odd router", &weights.values(), &p, 1e-5);
            drop(dw.read());
        }
        drop(dx.read());
    }

    #[test]
    fn indexed_projections_with_padded_slots() {
        let d = CudaDriver::load().unwrap();
        let ctx = d
            .retain_primary(d.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let pair = kernel(&ctx, build_moe_k32_paired_swiglu_indexed_cubin());
        let down = kernel(&ctx, build_moe_k32_down_indexed_cubin());
        let (h, i) = (47usize, 135usize);
        let (ph, pi) = (h.next_multiple_of(128), i.next_multiple_of(128));
        let mut s = 0x754fa2;
        let mut x: Vec<_> = (0..h)
            .map(|_| random(&mut s) as i32 as f32 / i32::MAX as f32)
            .collect();
        let x64 = x.iter().copied().map(f64::from).collect::<Vec<_>>();
        x.resize(ph, 0.);
        let mut gates = vec![];
        let mut downs = vec![];
        let mut mids = vec![];
        let mut partials = vec![];
        for _ in 0..2 {
            let (payload, gu) = projection(2 * i, h, &mut s, &x64);
            gates.extend(payload);
            let mut mid: Vec<_> = gu
                .chunks_exact(2)
                .map(|p| p[0] / (1. + (-p[0]).exp()) * p[1])
                .collect();
            let (payload, partial) = projection(h, i, &mut s, &mid);
            downs.extend(payload);
            mid.resize(pi, 0.);
            mids.push(mid);
            partials.push(partial);
        }
        let dx = Guarded::floats(&ctx, &x);
        let gates = Guarded::new(&ctx, &gates);
        let downs = Guarded::new(&ctx, &downs);
        let ids = Guarded::new(&ctx, &[1, 0]);
        let mid = Guarded::new(&ctx, &vec![CANARY; 2 * pi]);
        let partial = Guarded::new(&ctx, &vec![CANARY; 2 * h]);
        for (f, n, k, pk, input, w, out) in [
            (&pair, 2 * i, h, ph, &dx, &gates, &mid),
            (&down, h, i, pi, &mid, &downs, &partial),
        ] {
            let pn = n.next_multiple_of(32);
            let code_bytes = pn * pk / 2;
            let stride = code_bytes + pn * (pk / 128) * 2;
            launch(
                f,
                [(pn / 16) as u32, 2, 1],
                &stream,
                &mut [
                    input.ptr(),
                    w.ptr(),
                    out.ptr(),
                    n as u64,
                    k as u64,
                    code_bytes as u64,
                    pk as u64,
                    ids.ptr(),
                    stride as u64,
                ],
            );
        }
        stream.synchronize().unwrap();
        mids.reverse();
        partials.reverse();
        let actual = mid.values();
        for row in actual.chunks_exact(pi) {
            assert!(row[i..].iter().all(|&v| v == 0.));
        }
        close("padded mid", &actual, &mids.concat(), 5e-4);
        close("padded down", &partial.values(), &partials.concat(), 5e-4);
        for input in [&dx, &gates, &downs, &ids] {
            drop(input.read());
        }
    }
}
