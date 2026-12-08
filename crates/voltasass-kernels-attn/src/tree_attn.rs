//! Native SM70 SASS 2D Tree Attention verification kernel and GPU KV-cache
//! compaction kernels for speculative decoding (Medusa, Hydra, EAGLE-3, SuffixDecoding).
//!
//! This module is self-contained so it can be compiled either as part of
//! `voltasass-kernels-attn` or standalone via `#[path = "../src/tree_attn.rs"]`.

use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
    ReuseOrMark,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub const TREE_MAX_NODES: u32 = 64;
pub const KV_PAGE_TOKENS: u32 = 128;

/// Ordered list of slot-to-slot copies that compact accepted draft-tree KV entries
/// into contiguous cache slots immediately following the existing prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCompactionPlan {
    pub src_slots: Vec<u32>,
    pub dst_slots: Vec<u32>,
}

impl KvCompactionPlan {
    /// Build an in-place-safe compaction plan from a topologically ordered (ascending)
    /// list of accepted tree node indices `[0..num_nodes)` stored at
    /// `prefix_len + node_idx`, moving them into `prefix_len + 0..accepted_nodes.len()`.
    pub fn from_accepted_path(prefix_len: u32, accepted_nodes: &[u32]) -> Self {
        let mut src_slots = Vec::with_capacity(accepted_nodes.len());
        let mut dst_slots = Vec::with_capacity(accepted_nodes.len());
        for (k, &node) in accepted_nodes.iter().enumerate() {
            let src = prefix_len + node;
            let dst = prefix_len + k as u32;
            debug_assert!(
                dst <= src,
                "accepted_nodes must be strictly ascending for in-place compaction"
            );
            if src != dst {
                src_slots.push(src);
                dst_slots.push(dst);
            }
        }
        Self {
            src_slots,
            dst_slots,
        }
    }

    pub fn num_copies(&self) -> u32 {
        debug_assert_eq!(self.src_slots.len(), self.dst_slots.len());
        self.src_slots.len() as u32
    }
}

#[derive(Default)]
struct Code(Vec<Instruction>);

impl Code {
    fn issue(&mut self, i: Instruction, ctrl: ControlCode) {
        self.0.push(i.control(ctrl).unwrap());
    }
    fn op(&mut self, i: Instruction) {
        self.issue(i, ControlCode::with_stall(8));
    }
    fn alu(&mut self, i: Instruction, stall: u8) {
        self.issue(i, ControlCode::with_stall(stall));
    }
    fn alu_reuse(&mut self, i: Instruction, stall: u8, reuse: u8) {
        self.issue(
            i,
            ControlCode {
                stall,
                reuse_or_mark: ReuseOrMark::Reuse(reuse),
                ..ControlCode::default()
            },
        );
    }
    fn producer(&mut self, i: Instruction, sb: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(2)
            },
        );
    }
    fn prod(&mut self, i: Instruction, sb: u8, stall: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn prod_r(&mut self, i: Instruction, wsb: u8, rsb: u8, stall: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: wsb,
                read_sb: rsb,
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn wait(&mut self, mask: u8, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                ..ControlCode::with_stall(8)
            },
        );
    }
    fn wait_alu(&mut self, mask: u8, i: Instruction, stall: u8) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn wait_alu_reuse(&mut self, mask: u8, i: Instruction, stall: u8, reuse: u8) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                reuse_or_mark: ReuseOrMark::Reuse(reuse),
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn result(&mut self, i: Instruction) {
        self.producer(i, 0);
        self.wait(1, nop());
    }
    fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 0,
                ..ControlCode::with_stall(2)
            },
        );
        self.wait(1, nop());
    }
    fn store_pair(&mut self, k: Instruction, v: Instruction) {
        for (i, load_sb) in [(k, 0), (v, 1)] {
            self.issue(
                i,
                ControlCode {
                    wait_mask: 1 << load_sb,
                    read_sb: 2,
                    ..ControlCode::with_stall(1)
                },
            );
        }
        self.wait_alu(1 << 2, nop(), 1);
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

fn manifest(name: &str, params: Vec<KernelParam>, reg_count: u32) -> KernelManifest {
    KernelManifest {
        name: name.into(),
        params,
        reg_count,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    }
}

fn load_args(c: &mut Code, m: &KernelManifest, regs: &[u8]) {
    assert_eq!(m.params.len(), regs.len());
    for ((param, (offset, _)), &dst) in m
        .params
        .iter()
        .zip(layout_kernel_params(&m.params).0)
        .zip(regs)
    {
        let cb = (PARAM_CBANK_BASE + offset) as u16;
        c.op(mov_cbank(dst, cb));
        if param.size == 8 {
            c.op(mov_cbank(dst + 1, cb + 4));
        }
    }
}

fn update_accumulator_regs(c: &mut Code, n: u8, k_base: u8, v_base: u8, k_sb: u8, v_sb: u8) {
    c.wait_alu(1 << k_sb, fmul(30, 32, k_base), 4);
    for j in 1..n {
        c.alu(
            ffma(30, 32 + j, k_base + j, 30),
            if j + 1 == n { 6 } else { 4 },
        );
    }
    for delta in [1, 2, 4, 8, 16] {
        c.prod(shfl_bfly(31, 30, delta), 4, 1);
        c.wait_alu(1 << 4, fadd(30, 30, 31), 6);
    }
    update_softmax(c, n, 30, v_base, v_sb);
}

fn update_softmax(c: &mut Code, n: u8, score: u8, v_base: u8, v_sb: u8) {
    c.alu(fmul(30, score, 7), 6);
    c.alu(fmnmx(48, 26, 30, true), 6);
    c.alu(fsub(49, 26, 48), 1);
    c.alu(fsub(50, 30, 48), 1);
    c.alu(mov(26, 48), 4);
    c.alu(fmul(49, 49, 28), 1);
    c.alu(fmul(50, 50, 28), 6);
    c.prod(mufu(49, 49, Mufu::Ex2), 4, 1);
    c.prod(mufu(50, 50, Mufu::Ex2), 4, 1);
    // Rescale O with alpha (sb 4) while V (v_sb) completes.
    c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, if n > 1 { 1 } else { 0 });
    for j in 1..n {
        let reuse = if j + 1 < n { 1 } else { 0 };
        let stall = if j + 1 == n { 5 } else { 1 };
        c.alu_reuse(fmul(44 + j, 49, 44 + j), stall, reuse);
    }
    c.wait_alu(1 << v_sb, ffma(27, 49, 27, 50), 1);
    for j in 0..n {
        let reuse = if j + 1 < n { 1 } else { 0 };
        c.alu_reuse(ffma(44 + j, 50, v_base + j, 44 + j), 1, reuse);
    }
}

/// SM70 native SASS 2D Tree Attention verification kernel (FP32, D = 64 or 128).
///
/// Verifies an entire branching draft tree (`1 <= num_nodes <= 64`) in a single
/// kernel launch. Each warp handles one `(head, node_idx)` pair.
///
/// Launch with grid `(hq, num_nodes, 1)`, block `(32, 1, 1)`.
///
/// ABI:
/// `(q, k_prefix, v_prefix, k_tree, v_tree, ancestor_masks, out, lse,
///   hq, hkv, num_nodes, prefix_len, kv_stride, head_dim, scale)`
///
/// Layouts (all head-major FP32, except `ancestor_masks`):
/// - `q`, `out`: `[hq, num_nodes, head_dim]` (8B aligned for D=64, 16B for D=128)
/// - `k_prefix`, `v_prefix`: `[hkv, kv_stride, head_dim]` (`kv_stride >= prefix_len`)
/// - `k_tree`, `v_tree`: `[hkv, num_nodes, head_dim]`
/// - `ancestor_masks`: `u64[num_nodes]` (bit `j` of `ancestor_masks[i]` = 1 iff node `i` attends to node `j`)
/// - `lse`: `[hq, num_nodes]` (4B aligned)
pub fn build_gqa_tree_verify_attn_f32_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = manifest(
        "gqa_tree_verify_attn_f32",
        vec![
            P::ptr("q"),
            P::ptr("k_prefix"),
            P::ptr("v_prefix"),
            P::ptr("k_tree"),
            P::ptr("v_tree"),
            P::ptr("ancestor_masks"),
            P::ptr("out"),
            P::ptr("lse"),
            P::u32("hq"),
            P::u32("hkv"),
            P::u32("num_nodes"),
            P::u32("prefix_len"),
            P::u32("kv_stride"),
            P::u32("head_dim"),
            P::f32("scale"),
        ],
        86, // R0..R83 + 2 SM70 ABI reserve
    );
    let mut c = Code::default();
    load_args(
        &mut c,
        &m,
        &[16, 18, 20, 60, 62, 64, 22, 24, 3, 4, 11, 5, 29, 6, 7],
    );

    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // head
    c.result(s2r(1, Special::CtaidY)); // node_idx

    // group = hq / hkv -> R8; kv_head = head / group -> R10
    c.op(mov(8, RZ));
    c.op(mov(9, RZ));
    let group_loop = c.0.len();
    c.op(iadd_imm(8, 8, 1));
    c.op(iadd3(9, 9, 4, RZ));
    c.op(isetp_u32(0, Compare::Lt, 9, 3));
    c.back(group_loop);

    c.op(mov(10, RZ));
    c.op(mov(9, RZ));
    let scan_loop = c.0.len();
    c.op(iadd3(9, 9, 8, RZ));
    c.op(isetp_u32(0, Compare::Le, 9, 2));
    c.op(nop());
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan_loop);

    // Load 64-bit ancestor_masks[node_idx] into R8 (bits 0..31) and R9 (bits 32..63).
    c.op(mov32i(12, 8));
    c.op(imad_wide(64, 1, 12, 64));
    c.result(ldg(8, 64, Width::B64, Scope::Sys));

    // flat_q = head * num_nodes + node_idx -> R2
    c.op(imad(2, 2, 11, 1));
    c.op(mov32i(13, 1));
    c.op(mov32i(12, 4));
    c.op(imad_wide(24, 2, 12, 24)); // lse += flat_q * 4
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // P1 = (lane == 0)

    // Dispatch on head_dim == 128 vs 64.
    c.op(mov32i(3, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 3));
    let dispatch = c.0.len();
    c.op(nop());
    tree_head(&mut c, 2, Width::B64);
    c.branch_at(dispatch, c.0.len(), 0);
    tree_head(&mut c, 4, Width::B128);

    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

fn tree_head(c: &mut Code, n: u8, w: Width) {
    c.op(mov32i(12, u32::from(n) * 128)); // bytes_per_row (256 or 512)
    c.op(mov32i(6, u32::from(n) * 4)); // bytes_per_lane (8 or 16)

    // q (R16:17) and out (R22:23): + flat_q * bytes_per_row + lane * bytes_per_lane
    for ptr in [16, 22] {
        c.op(imad_wide(ptr, 2, 12, ptr));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }

    // k_prefix (R18:19) and v_prefix (R20:21): + (kv_head * kv_stride) * bytes_per_row + lane * bytes_per_lane
    c.op(imad_wide(14, 10, 29, RZ));
    for ptr in [18, 20] {
        c.op(imad_wide(ptr, 14, 12, ptr));
        c.op(imad(ptr + 1, 15, 12, ptr + 1));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }

    // k_tree (R60:61) and v_tree (R62:63): + (kv_head * num_nodes) * bytes_per_row + lane * bytes_per_lane
    c.op(imad_wide(14, 10, 11, RZ));
    for ptr in [60, 62] {
        c.op(imad_wide(ptr, 14, 12, ptr));
        c.op(imad(ptr + 1, 15, 12, ptr + 1));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }

    // Initialize online softmax state: m = -inf, l = 0, O = 0.
    c.alu(mov32i(26, f32::NEG_INFINITY.to_bits()), 1);
    c.alu(mov(27, RZ), 1);
    for j in 0..n {
        c.alu(mov(44 + j, RZ), 1);
    }
    // Load Q[head, node_idx, lane*n..+n] into R32..32+n.
    c.result(ldg(32, 16, w, Scope::Sys));
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);

    // Phase 1: Double-buffered prefix loop over 0..prefix_len (R5).
    c.alu(isetp_u32(0, Compare::Eq, 5, RZ), 12);
    let skip_prefix = c.0.len();
    c.op(nop());

    c.alu(mov32i(51, 2), 5);
    c.alu(isetp_u32(2, Compare::Lt, 5, 51), 12);
    let initial_tail = c.0.len();
    c.op(nop());
    let row_bytes = i32::from(n) * 128;
    let buffers = [[36, 40, 52, 56], [68, 72, 76, 80]];
    let load_pair = |c: &mut Code, bank: usize, pred: u8| {
        let [ka, va, kb, vb] = buffers[bank];
        for (dst, addr, off, sb) in [
            (ka, 18, 0, 0),
            (va, 20, 0, 1),
            (kb, 18, row_bytes, 0),
            (vb, 20, row_bytes, 1),
        ] {
            c.prod_r(
                ldg_off(dst, addr, w, Scope::Sys, off).pred(pred, false),
                bank as u8 * 2 + sb,
                5,
                1,
            );
        }
    };
    load_pair(c, 0, 7);
    let prefix_loop = c.0.len();
    let mut first_done = 0;
    for bank in 0..2 {
        let [ka, va, kb, vb] = buffers[bank];
        let sb = bank as u8 * 2;
        c.alu(iadd_imm(5, 5, -2), 1);
        c.wait_alu(1 << 5, imad_wide(18, 51, 12, 18), 1);
        c.alu(imad_wide(20, 51, 12, 20), 5);
        c.alu(isetp_u32(2, Compare::Ge, 5, 51), 12);
        load_pair(c, 1 - bank, 2);

        // Two independent dot products share shuffle latency. Keep the
        // original lane-local FFMA order and the butterfly order for each.
        c.wait_alu(1 << sb, fmul(30, 32, ka), 1);
        c.alu(fmul(64, 32, kb), 4);
        for j in 1..n {
            c.alu(ffma(30, 32 + j, ka + j, 30), 1);
            c.alu(ffma(64, 32 + j, kb + j, 64), if j + 1 == n { 6 } else { 4 });
        }
        for delta in [1, 2, 4, 8, 16] {
            c.prod(shfl_bfly(31, 30, delta), 4, 1);
            c.prod(shfl_bfly(65, 64, delta), 5, 1);
            c.wait_alu(1 << 4, fadd(30, 30, 31), 1);
            c.wait_alu(1 << 5, fadd(64, 64, 65), 6);
        }
        update_softmax(c, n, 30, va, sb + 1);
        update_softmax(c, n, 64, vb, sb + 1);
        if bank == 0 {
            first_done = c.0.len();
            c.op(nop());
        } else {
            c.back_pred(prefix_loop, 2);
        }
    }
    c.branch_at_neg(first_done, c.0.len(), 2);
    c.alu(isetp_u32(2, Compare::Eq, 5, RZ), 12);
    let even_done = c.0.len();
    c.op(nop());
    c.branch_at(initial_tail, c.0.len(), 2);
    c.prod(ldg(36, 18, w, Scope::Sys), 0, 1);
    c.prod(ldg(40, 20, w, Scope::Sys), 1, 1);
    update_accumulator_regs(c, n, 36, 40, 0, 1);
    c.branch_at(even_done, c.0.len(), 2);
    c.branch_at(skip_prefix, c.0.len(), 0);

    // Phase 2: Tree node loop over j = 0..num_nodes (R11), gated by ancestor_masks[node_idx].
    // R8 holds the active 32-bit half (shifted right by 1 each step); R9 holds upper 32 bits.
    c.op(mov(29, RZ)); // R29 = j = 0
    c.op(mov32i(3, 32)); // R3 = 32 (half-word switch threshold)

    let tree_loop = c.0.len();
    c.alu(lop3(51, 8, 13, RZ, 0xc0), 6); // R51 = cur_mask & 1
    c.alu(isetp_u32(4, Compare::Ne, 51, RZ), 12); // P4 = bit j is 1 (uniform across warp)
    let skip_node = c.0.len();
    c.alu(nop(), 1); // patched to @!P4 BRA skip_node_target

    c.prod_r(ldg(36, 60, w, Scope::Sys), 0, 5, 1);
    c.prod_r(ldg(40, 62, w, Scope::Sys), 1, 5, 1);
    update_accumulator_regs(c, n, 36, 40, 0, 1);

    let skip_node_target = c.0.len();
    c.branch_at_neg(skip_node, skip_node_target, 4);

    c.wait_alu(1 << 5, imad_wide(60, 13, 12, 60), 8);
    c.alu(imad_wide(62, 13, 12, 62), 8);
    c.alu(shf_r_u32_hi_imm(8, RZ, 1, 8), 6); // cur_mask >>= 1
    c.alu(iadd_imm(29, 29, 1), 6); // j += 1
    c.alu(isetp_u32(0, Compare::Eq, 29, 3), 12); // P0 = (j == 32)
    c.alu(mov(8, 9).pred(0, false), 6); // switch to upper 32 bits at j == 32
    c.alu(isetp_u32(0, Compare::Lt, 29, 11), 6); // P0 = (j < num_nodes)
    c.back(tree_loop);

    // Epilogue: normalize O and write LSE = m + log2(l) * ln(2).
    // Guard against empty mask + prefix_len == 0 (l == 0) to avoid NaN.
    c.alu(isetp_u32(0, Compare::Eq, 27, RZ), 12);
    let empty_all = c.0.len();
    c.op(nop());
    c.result(mufu(31, 27, Mufu::Rcp));
    for j in 0..n {
        c.op(fmul(44 + j, 44 + j, 31));
    }
    c.result(mufu(27, 27, Mufu::Lg2));
    c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
    c.op(ffma(26, 27, 31, 26));
    c.branch_at(empty_all, c.0.len(), 0);
    c.store(stg(22, 44, w, Scope::Sys));
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());
}

/// SM70 native SASS GPU KV-cache compaction kernel for contiguous FP32 caches (D = 64 or 128).
///
/// Executes `num_copies` sequential slot copies `dst_slots[i] <- src_slots[i]`
/// for every KV head, preserving in-place safety for ascending compaction plans.
///
/// Launch with grid `(hkv, 1, 1)`, block `(32, 1, 1)`.
///
/// ABI: `(k_cache, v_cache, src_slots, dst_slots, num_copies, hkv, kv_stride, head_dim)`
/// - `k_cache`, `v_cache`: FP32 `[hkv, kv_stride, head_dim]`
/// - `src_slots`, `dst_slots`: `u32[num_copies]`
pub fn build_kv_compact_f32_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = manifest(
        "kv_compact_f32",
        vec![
            P::ptr("k_cache"),
            P::ptr("v_cache"),
            P::ptr("src_slots"),
            P::ptr("dst_slots"),
            P::u32("num_copies"),
            P::u32("hkv"),
            P::u32("kv_stride"),
            P::u32("head_dim"),
        ],
        42, // R0..R39 + 2 SM70 ABI reserve
    );
    let mut c = Code::default();
    load_args(&mut c, &m, &[16, 18, 20, 22, 5, 4, 3, 6]);

    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // kv_head

    // Early exit when num_copies == 0.
    c.alu(isetp_u32(0, Compare::Eq, 5, RZ), 12);
    c.op(exit().pred(0, false));

    c.op(mov32i(13, 1));
    c.op(mov32i(8, 4)); // u32 slot stride

    // R14:15 = kv_head * kv_stride (64-bit)
    c.op(imad_wide(14, 2, 3, RZ));

    // Dispatch on head_dim == 128 vs 64.
    c.op(mov32i(9, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 9));
    let dispatch = c.0.len();
    c.op(nop());
    compact_f32_body(&mut c, 2, Width::B64);
    c.branch_at(dispatch, c.0.len(), 0);
    compact_f32_body(&mut c, 4, Width::B128);

    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

fn compact_f32_body(c: &mut Code, n: u8, w: Width) {
    c.op(mov32i(12, u32::from(n) * 128)); // bytes_per_row (256 or 512)
    c.op(mov32i(6, u32::from(n) * 4)); // bytes_per_lane (8 or 16)

    // Base pointers for (kv_head, slot 0, lane)
    for ptr in [16, 18] {
        c.op(imad_wide(ptr, 14, 12, ptr));
        c.op(imad(ptr + 1, 15, 12, ptr + 1));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }

    let copy_loop = c.0.len();
    // Load src_slot (R10) and dst_slot (R11)
    c.prod(ldg(10, 20, Width::B32, Scope::Sys), 0, 1);
    c.prod(ldg(11, 22, Width::B32, Scope::Sys), 1, 1);
    c.wait(1 << 0 | 1 << 1, nop());

    // Advance slot pointers by 4 bytes
    c.op(imad_wide(20, 13, 8, 20));
    c.op(imad_wide(22, 13, 8, 22));

    // Skip copy when src_slot == dst_slot
    c.alu(isetp_u32(0, Compare::Eq, 10, 11), 12);
    let skip_copy = c.0.len();
    c.alu(nop(), 1);

    // Compute src pointers: R24:25 = k_base + src * bytes_per_row, R26:27 = v_base + src * bytes_per_row
    c.op(imad_wide(24, 10, 12, 16));
    c.op(imad_wide(26, 10, 12, 18));
    // Load K and V vectors into R32..35 and R36..39
    c.prod(ldg(32, 24, w, Scope::Sys), 0, 1);
    c.prod(ldg(36, 26, w, Scope::Sys), 1, 1);

    // Compute dst pointers: R28:29 = k_base + dst * bytes_per_row, R30:31 = v_base + dst * bytes_per_row
    c.op(imad_wide(28, 11, 12, 16));
    c.op(imad_wide(30, 11, 12, 18));

    // Wait for K/V loads, then store K/V sequentially (preserving in-place order)
    c.store_pair(stg(28, 32, w, Scope::Sys), stg(30, 36, w, Scope::Sys));

    c.branch_at(skip_copy, c.0.len(), 0);
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(0, Compare::Ne, 5, RZ), 6);
    c.back(copy_loop);
    c.op(exit());
}

/// SM70 native SASS GPU KV-cache compaction kernel for paged FP16 caches
/// (`D = 128`, `page_size = 128`).
///
/// Copies `num_copies` logical slots `dst_slots[i] <- src_slots[i]` through
/// `page_table` with 16-byte vectors for aligned bases and 8-byte vectors otherwise.
///
/// Launch with grid `(hkv, 1, 1)`, block `(32, 1, 1)`.
///
/// ABI: `(k_pages, v_pages, page_table, src_slots, dst_slots, num_copies, hkv)`
/// - `k_pages`, `v_pages`: FP16 `[pages, hkv, 128, 128]`
/// - `page_table`: `u32[num_pages]`
/// - `src_slots`, `dst_slots`: `u32[num_copies]`
pub fn build_kv_compact_paged_fp16_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = manifest(
        "kv_compact_paged_fp16",
        vec![
            P::ptr("k_pages"),
            P::ptr("v_pages"),
            P::ptr("page_table"),
            P::ptr("src_slots"),
            P::ptr("dst_slots"),
            P::u32("num_copies"),
            P::u32("hkv"),
        ],
        46, // R0..R43 + 2 SM70 ABI reserve
    );
    let mut c = Code::default();
    load_args(&mut c, &m, &[16, 18, 20, 22, 24, 5, 4]);

    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // kv_head

    // Early exit when num_copies == 0.
    c.alu(isetp_u32(0, Compare::Eq, 5, RZ), 12);
    c.op(exit().pred(0, false));

    // 256 bytes per row: sixteen lanes can copy eight halves apiece.
    c.alu(mov32i(7, 15), 1);
    c.alu(lop3(10, 16, 18, RZ, 0xfe), 4);
    c.alu(lop3(10, 10, 7, RZ, 0xc0), 4);
    c.alu(isetp_u32(0, Compare::Ne, 10, RZ), 12);
    let narrow = c.0.len();
    c.op(nop());
    c.op(mov32i(7, 16));
    c.alu(isetp_u32(0, Compare::Ge, 0, 7), 12);
    c.op(exit().pred(0, false));
    compact_paged_body(&mut c, Width::B128, 16);
    c.branch_at(narrow, c.0.len(), 0);
    compact_paged_body(&mut c, Width::B64, 8);

    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

fn compact_paged_body(c: &mut Code, width: Width, bytes_per_lane: u32) {
    // Pre-offset k_pages (R16:17) and v_pages (R18:19) by kv_head * 32768 + lane * bytes_per_lane.
    c.op(mov32i(11, KV_PAGE_TOKENS * 128 * 2)); // 32768 bytes per (page, kv_head)
    c.op(mov32i(12, 128 * 2)); // 256 bytes per FP16 D=128 token row
    c.op(mov32i(6, bytes_per_lane));
    c.op(mov32i(8, 4)); // u32 table/slot element size
    c.op(mov32i(13, 1));
    c.op(mov32i(9, KV_PAGE_TOKENS - 1)); // 127 mask

    for ptr in [16, 18] {
        c.op(imad_wide(ptr, 2, 11, ptr));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }

    let copy_loop = c.0.len();
    // Load src_slot (R10) and dst_slot (R3)
    c.prod(ldg(10, 22, Width::B32, Scope::Sys), 0, 1);
    c.prod(ldg(3, 24, Width::B32, Scope::Sys), 1, 1);
    c.wait(1 << 0 | 1 << 1, nop());

    c.op(imad_wide(22, 13, 8, 22));
    c.op(imad_wide(24, 13, 8, 24));

    // Skip when src_slot == dst_slot
    c.alu(isetp_u32(0, Compare::Eq, 10, 3), 12);
    let skip_copy = c.0.len();
    c.alu(nop(), 1);

    // Resolve src logical page & in-page offset
    c.op(shf_r_u32_hi_imm(7, RZ, 7, 10)); // R7 = src_log_page = src_slot >> 7
    c.op(lop3(10, 10, 9, RZ, 0xc0)); // R10 = src_in_page = src_slot & 127
    c.op(imad_wide(26, 7, 8, 20)); // &page_table[src_log_page]

    // Resolve dst logical page & in-page offset
    c.op(shf_r_u32_hi_imm(7, RZ, 7, 3)); // R7 = dst_log_page = dst_slot >> 7
    c.op(lop3(3, 3, 9, RZ, 0xc0)); // R3 = dst_in_page = dst_slot & 127
    c.op(imad_wide(28, 7, 8, 20)); // &page_table[dst_log_page]

    // Load physical page IDs: R30 = src_phys_page, R31 = dst_phys_page
    c.prod(ldg(30, 26, Width::B32, Scope::Sys), 0, 1);
    c.prod(ldg(31, 28, Width::B32, Scope::Sys), 1, 1);
    c.wait(1 << 0 | 1 << 1, nop());

    // Interleave the independent K and V address chains. The high product
    // carries page offsets beyond 4 GiB into both base pointers.
    for (page, slot, k_addr, v_addr) in [(30, 10, 26, 28), (31, 3, 36, 38)] {
        c.alu(imad_wide(14, page, 4, RZ), 6);
        c.alu(imad_wide(k_addr, 14, 11, 16), 1);
        c.alu(imad_wide(v_addr, 14, 11, 18), 5);
        c.alu(imad(k_addr + 1, 15, 11, k_addr + 1), 1);
        c.alu(imad(v_addr + 1, 15, 11, v_addr + 1), 5);
        c.alu(imad_wide(k_addr, slot, 12, k_addr), 1);
        c.alu(imad_wide(v_addr, slot, 12, v_addr), 6);
        if page == 30 {
            c.prod(ldg(32, k_addr, width, Scope::Sys), 0, 1);
            c.prod(ldg(40, v_addr, width, Scope::Sys), 1, 1);
        }
    }

    // Wait for K/V loads and store sequentially
    c.store_pair(
        stg(36, 32, width, Scope::Sys),
        stg(38, 40, width, Scope::Sys),
    );

    c.branch_at(skip_copy, c.0.len(), 0);
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(0, Compare::Ne, 5, RZ), 6);
    c.back(copy_loop);
    c.op(exit());
}
