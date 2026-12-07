//! One warp per (query head, logical page): the page-table lookup and all
//! physical-page address calculations are outside the token loop.
use super::*;
use splitkv::{load_args, manifest, STRIDE};

pub const KV_PAGE_TOKENS: u32 = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PagedKvFormat {
    Fp16,
    Int8G64,
}

/// Grid `(hq, splits, 1)`, block `(32,1,1)`, D=128. `splits=max(ceil(S/128),1)`;
/// `tail=S-128*(splits-1)`. See [`PagedKvDecode`] for the device layout.
pub fn build_gqa_decode_paged_fp16_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1(PagedKvFormat::Fp16)
}

/// As for paged FP16, with two additional FP16 scale pointers in the ABI.
pub fn build_gqa_decode_paged_int8_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1(PagedKvFormat::Int8G64)
}

/// GQA-grouped 4-warp cooperative stage 1 for D=128 paged FP16 KV (group >= 2).
/// Grid `(hkv * ceil(group / 4), splits, 1)`, block `(128, 1, 1)`.
pub fn build_gqa_decode_paged_fp16_gqa4_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1_gqa4(PagedKvFormat::Fp16)
}

/// GQA-grouped 4-warp cooperative stage 1 for D=128 paged INT8-G64 KV (group >= 2).
/// Grid `(hkv * ceil(group / 4), splits, 1)`, block `(128, 1, 1)`.
pub fn build_gqa_decode_paged_int8_gqa4_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1_gqa4(PagedKvFormat::Int8G64)
}

/// CUDA-Graph-ready device-position GQA4 stage 1 for D=128 paged FP16 KV.
/// Reads `pos = *pos_dev`, computes `seq = pos + 1`, `splits = (seq + 127) / 128`,
/// `tail = seq - (splits - 1) * 128`, and safely `EXIT`s CTAs with `ctaid.y >= splits`.
/// Grid `(hkv * ceil(group / 4), max_splits, 1)`, block `(128, 1, 1)`.
/// ABI: `(q, k_pages, v_pages, page_table, workspace, pos_dev, group, hkv, scale)`.
pub fn build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1_gqa4_impl(PagedKvFormat::Fp16, Gqa4Mode::DevicePosition)
}

/// Single-page FP16 attention for lengths 0..=128, with FP32 output and LSE.
/// ABI: `(q, k_pages, v_pages, page_table, out, lse, pos_dev, group, hkv, scale)`.
/// Launch `(hkv * group.div_ceil(4), 1, 1)` CTAs of 128 threads. The device
/// position is length minus one (`u32::MAX` for empty).
pub fn build_gqa_decode_paged_fp16_gqa4_devpos_direct_cubin() -> Vec<u8> {
    stage1_gqa4_impl(PagedKvFormat::Fp16, Gqa4Mode::Direct).1
}

/// CUDA-Graph-ready device-position GQA4 stage 1 for D=128 paged INT8-G64 KV.
/// Reads `pos = *pos_dev`, computes `seq = pos + 1`, `splits = (seq + 127) / 128`,
/// `tail = seq - (splits - 1) * 128`, and safely `EXIT`s CTAs with `ctaid.y >= splits`.
/// Grid `(hkv * ceil(group / 4), max_splits, 1)`, block `(128, 1, 1)`.
/// ABI: `(q, k_pages, v_pages, page_table, k_scales, v_scales, workspace, pos_dev, group, hkv, scale)`.
pub fn build_gqa_decode_paged_int8_gqa4_devpos_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    stage1_gqa4_impl(PagedKvFormat::Int8G64, Gqa4Mode::DevicePosition)
}

pub(super) fn stage1(format: PagedKvFormat) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let int8 = format == PagedKvFormat::Int8G64;
    let mut params = vec![
        P::ptr("q"),
        P::ptr("k_pages"),
        P::ptr("v_pages"),
        P::ptr("page_table"),
    ];
    let mut regs = vec![16, 18, 20, 52];
    if int8 {
        params.extend([P::ptr("k_scales"), P::ptr("v_scales")]);
        regs.extend([56, 58]);
    }
    params.extend([
        P::ptr("workspace"),
        P::u32("group"),
        P::u32("hkv"),
        P::u32("splits"),
        P::u32("tail"),
        P::f32("scale"),
    ]);
    regs.extend([22, 3, 4, 6, 5, 7]);
    let name = if int8 {
        "gqa_decode_paged_int8_stage1"
    } else {
        "gqa_decode_paged_fp16_stage1"
    };
    let m = manifest(name, params, if int8 { 68 } else { 62 });
    let mut c = Code::default();
    load_args(&mut c, &m, &regs);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX));
    let mut y = s2r(9, Special::CtaidX);
    y.hi += 1 << 8;
    c.result(y);
    c.op(imad(10, 2, 6, 9)); // head-major workspace record
    c.op(mov32i(12, STRIDE));
    c.op(imad_wide(22, 10, 12, 22));
    c.op(mov32i(13, 1));
    c.op(mov32i(12, 512));
    c.op(imad_wide(24, 13, 12, 22));
    c.op(imad_wide(16, 2, 12, 16));
    c.op(mov32i(12, 16));
    c.op(imad_wide(22, 0, 12, 22));
    c.op(imad_wide(16, 0, 12, 16));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ));
    c.op(iadd_imm(6, 6, -1));
    c.op(isetp_u32(0, Compare::Ne, 9, 6));
    c.op(nop());
    c.op(mov32i(5, KV_PAGE_TOKENS).pred(0, false));
    let empty = init_accumulator(&mut c, 4);
    c.result(ldg(32, 16, Width::B128, Scope::Sys));
    c.op(mov32i(8, 4));
    c.op(imad_wide(52, 9, 8, 52));
    c.result(ldg(54, 52, Width::B32, Scope::Sys));
    c.op(imad_wide(14, 54, 4, RZ)); // physical_page * Hkv (64 bit)
    c.op(mov(10, RZ));
    c.op(mov(11, 3));
    let scan = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 11, 2));
    c.op(nop());
    c.op(iadd3(11, 11, 3, RZ).pred(0, false));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);

    let elem_bytes = if int8 { 1 } else { 2 };
    c.op(mov32i(11, 128 * 128 * elem_bytes));
    c.op(mov32i(12, 128 * elem_bytes));
    c.op(mov32i(6, 4 * elem_bytes));
    for ptr in [18, 20] {
        page_head(&mut c, ptr);
        c.op(imad_wide(ptr, 0, 6, ptr));
    }
    if int8 {
        c.op(mov32i(11, 128 * 4)); // 2 scales per token
        c.op(mov32i(6, 16));
        c.op(mov(4, RZ));
        c.op(isetp_u32(0, Compare::Ge, 0, 6));
        c.op(nop());
        c.op(mov32i(4, 2).pred(0, false)); // byte offset of second scale
        for ptr in [56, 58] {
            page_head(&mut c, ptr);
            c.op(imad_wide(ptr, 4, 13, ptr));
        }
    }
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);
    let width = if int8 { Width::B32 } else { Width::B64 };
    // Double-buffered token prefetching:
    // Buf A: K=R52(:53), V=R54(:55), [ks=R60, vs=R61] on sb 0/1
    // Buf B: K=R56(:57) [FP16] or R62 [INT8], V=R58(:59) [FP16] or R63 [INT8], [ks=R64, vs=R65] on sb 2/3
    let (kb, vb) = if int8 { (62, 63) } else { (56, 58) };
    let issue_loads = |c: &mut Code,
                       k_dst: u8,
                       v_dst: u8,
                       ks_dst: u8,
                       vs_dst: u8,
                       k_sb: u8,
                       v_sb: u8,
                       pred: bool| {
        let p = |i: Instruction| if pred { i.pred(2, false) } else { i };
        c.prod_r(p(ldg(k_dst, 18, width, Scope::Sys)), k_sb, 5, 1);
        c.prod_r(p(ldg(v_dst, 20, width, Scope::Sys)), v_sb, 5, 1);
        if int8 {
            c.prod_r(p(ldg_u16(ks_dst, 56)), k_sb, 5, 1);
            c.prod_r(p(ldg_u16(vs_dst, 58)), v_sb, 5, 1);
        }
    };
    let advance_ptrs = |c: &mut Code| {
        c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
        c.alu(imad_wide(20, 13, 12, 20), 8);
        if int8 {
            c.alu(imad_wide(56, 13, 8, 56), 8);
            c.alu(imad_wide(58, 13, 8, 58), 8);
        }
    };

    // Prologue: prefetch token 0 into Buf A
    issue_loads(&mut c, 52, 54, 60, 61, 0, 1, false);
    let token_loop = c.0.len();

    // Phase A: decrement count, prefetch Buf B if more tokens, compute Buf A
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    advance_ptrs(&mut c);
    issue_loads(&mut c, kb, vb, 64, 65, 2, 3, true);
    compute_paged_token(&mut c, int8, 52, 54, 60, 61, 0, 1);
    let exit_a = c.0.len();
    c.alu(nop(), 1); // patched to @!P2 BRA done

    // Phase B: decrement count, prefetch Buf A if more tokens, compute Buf B
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    advance_ptrs(&mut c);
    issue_loads(&mut c, 52, 54, 60, 61, 0, 1, true);
    compute_paged_token(&mut c, int8, kb, vb, 64, 65, 2, 3);
    c.back_pred(token_loop, 2);

    c.branch_at_neg(exit_a, c.0.len(), 2);
    c.branch_at(empty, c.0.len(), 0);
    c.store(stg(22, 44, Width::B128, Scope::Sys));
    c.store(stg(24, 26, Width::B64, Scope::Sys).pred(1, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

pub(super) fn ldg_u16(dst: u8, src: u8) -> Instruction {
    let mut load = ldg(dst, src, Width::B32, Scope::Sys);
    load.hi = (load.hi & !(7 << 9)) | (2 << 9); // LDG.E.U16
    load
}

pub(super) fn compute_paged_token(
    c: &mut Code,
    int8: bool,
    k_packed: u8,
    v_packed: u8,
    k_sc: u8,
    v_sc: u8,
    k_sb: u8,
    v_sb: u8,
) {
    if int8 {
        // Wait for K_i8 + k_scale, widen K bytes (sb 4) and k_scale (fixed latency).
        c.wait_alu(1 << k_sb, sm70::widen_half(k_sc, k_sc, false), 1);
        for j in 0..4 {
            c.prod(sm70::widen_byte(36 + j, k_packed, j), 4, 1);
        }
        c.wait_alu(1 << 4, fmul(30, 32, 36), 6);
        c.alu(ffma(30, 33, 37, 30), 6);
        c.alu(ffma(30, 34, 38, 30), 6);
        c.alu(ffma(30, 35, 39, 30), 6);
        c.alu(fmul(30, 30, k_sc), 6); // single per-lane scale multiply
    } else {
        c.wait_alu(1 << k_sb, sm70::widen_half(36, k_packed, false), 1);
        c.alu(sm70::widen_half(37, k_packed, true), 1);
        c.alu(sm70::widen_half(38, k_packed + 1, false), 1);
        c.alu(sm70::widen_half(39, k_packed + 1, true), 6);
        c.alu(fmul(30, 32, 36), 6);
        c.alu(ffma(30, 33, 37, 30), 6);
        c.alu(ffma(30, 34, 38, 30), 6);
        c.alu(ffma(30, 35, 39, 30), 6);
    }
    for delta in [1, 2, 4, 8, 16] {
        c.prod(sm70::butterfly(31, 30, delta), 4, 1);
        c.wait_alu(1 << 4, fadd(30, 30, 31), 6);
    }
    c.alu(fmul(30, 30, 7), 6);
    c.alu(sm70::max(48, 26, 30), 6);
    c.alu(sm70::sub(49, 26, 48), 1);
    c.alu(sm70::sub(50, 30, 48), 6);
    c.alu(fmul(49, 49, 28), 1);
    c.alu(fmul(50, 50, 28), 6);
    c.prod(mufu(49, 49, Mufu::Ex2), 4, 1);
    c.prod(mufu(50, 50, Mufu::Ex2), 4, 1);
    c.alu(mov(26, 48), 1);
    // Deferred V widening overlaps V LDG latency with K dot + butterfly + softmax + MUFU.
    if int8 {
        c.wait_alu(1 << v_sb, sm70::widen_half(v_sc, v_sc, false), 1);
        for j in 0..4 {
            c.prod(sm70::widen_byte(40 + j, v_packed, j), 4, 1);
        }
        c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, 1);
        c.alu_reuse(fmul(45, 49, 45), 1, 1);
        c.alu_reuse(fmul(46, 49, 46), 1, 1);
        c.alu(fmul(47, 49, 47), 1);
        c.alu(ffma(27, 49, 27, 50), 1);
        c.alu(fmul(50, 50, v_sc), 6); // single per-lane V scale multiply
        c.alu_reuse(ffma(44, 50, 40, 44), 1, 1);
        c.alu_reuse(ffma(45, 50, 41, 45), 1, 1);
        c.alu_reuse(ffma(46, 50, 42, 46), 1, 1);
        c.alu(ffma(47, 50, 43, 47), 6);
    } else {
        c.wait_alu(1 << v_sb, sm70::widen_half(40, v_packed, false), 1);
        c.alu(sm70::widen_half(41, v_packed, true), 1);
        c.alu(sm70::widen_half(42, v_packed + 1, false), 1);
        c.alu(sm70::widen_half(43, v_packed + 1, true), 1);
        c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, 1);
        c.alu_reuse(fmul(45, 49, 45), 1, 1);
        c.alu_reuse(fmul(46, 49, 46), 1, 1);
        c.alu(fmul(47, 49, 47), 5);
        c.alu(ffma(27, 49, 27, 50), 1);
        c.alu_reuse(ffma(44, 50, 40, 44), 1, 1);
        c.alu_reuse(ffma(45, 50, 41, 45), 1, 1);
        c.alu_reuse(ffma(46, 50, 42, 46), 1, 1);
        c.alu(ffma(47, 50, 43, 47), 6);
    }
}

// ptr += (R14:15 + kv_head) * bytes_per_head_page
pub(super) fn page_head(c: &mut Code, ptr: u8) {
    c.op(imad_wide(ptr, 14, 11, ptr));
    c.op(imad(ptr + 1, 15, 11, ptr + 1));
    c.op(imad_wide(ptr, 10, 11, ptr));
}

/// GQA-grouped 4-warp cooperative stage 1 for D=128 paged KV (used when group >= 2).
/// Grid `(hkv * ceil(group / 4), splits, 1)`, block `(128, 1, 1)`.
/// All 4 warps share a single cooperative LDG.E.128 load of K/V into double-buffered
/// shared memory (8 FP16 tokens or 16 INT8 tokens per tile), cutting HBM2 reads by up to 4x.
pub(super) fn stage1_gqa4(format: PagedKvFormat) -> (KernelManifest, Vec<u8>) {
    stage1_gqa4_impl(format, Gqa4Mode::HostPosition)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gqa4Mode {
    HostPosition,
    DevicePosition,
    Direct,
}

fn stage1_gqa4_impl(format: PagedKvFormat, mode: Gqa4Mode) -> (KernelManifest, Vec<u8>) {
    use prefill::shared;
    use KernelParam as P;
    let int8 = format == PagedKvFormat::Int8G64;
    let tile_tokens: u32 = if int8 { 16 } else { 8 };
    let buf_stride: u32 = if int8 { 5120 } else { 4096 };
    let mut params = vec![
        P::ptr("q"),
        P::ptr("k_pages"),
        P::ptr("v_pages"),
        P::ptr("page_table"),
    ];
    let mut regs = vec![16, 18, 20, 52];
    if int8 {
        params.extend([P::ptr("k_scales"), P::ptr("v_scales")]);
        regs.extend([64, 66]);
    }
    let direct = mode == Gqa4Mode::Direct;
    if direct {
        params.extend([P::ptr("out"), P::ptr("lse")]);
        regs.extend([22, 24]);
    } else {
        params.push(P::ptr("workspace"));
        regs.push(22);
    }
    if mode != Gqa4Mode::HostPosition {
        params.extend([
            P::ptr("pos_dev"),
            P::u32("group"),
            P::u32("hkv"),
            P::f32("scale"),
        ]);
        regs.extend([54, 3, 4, 7]);
    } else {
        params.extend([
            P::u32("group"),
            P::u32("hkv"),
            P::u32("splits"),
            P::u32("tail"),
            P::f32("scale"),
        ]);
        regs.extend([3, 4, 54, 5, 7]);
    }
    let name = match (int8, mode) {
        (_, Gqa4Mode::Direct) => "gqa_decode_paged_fp16_gqa4_devpos_direct",
        (true, Gqa4Mode::DevicePosition) => "gqa_decode_paged_int8_gqa4_devpos_stage1",
        (false, Gqa4Mode::DevicePosition) => "gqa_decode_paged_fp16_gqa4_devpos_stage1",
        (true, Gqa4Mode::HostPosition) => "gqa_decode_paged_int8_gqa4_stage1",
        (false, Gqa4Mode::HostPosition) => "gqa_decode_paged_fp16_gqa4_stage1",
    };
    let mut m = manifest(name, params, if int8 { 74 } else { 66 });
    m.max_threads_per_block = 128;
    m.static_shared_bytes = 2 * buf_stride;
    m.named_barriers = 1;
    let mut c = Code::default();
    load_args(&mut c, &m, &regs);

    // Thread/CTA coordinates: R6=tid, R0=lane, R1=warp, R2=ctaid.x, R9=split(ctaid.y)
    c.result(s2r(6, Special::TidX));
    c.result(s2r(0, Special::LaneId));
    c.op(mov32i(13, 5));
    c.op(shf_r_hi(1, RZ, 13, 6)); // R1 = warp (0..3)
    c.result(s2r(2, Special::CtaidX));
    if direct {
        c.op(mov(9, RZ)); // first logical page
    } else {
        let mut y = s2r(9, Special::CtaidX);
        y.hi += 1 << 8;
        c.result(y);
    }

    if direct {
        c.result(ldg(5, 54, Width::B32, Scope::Sys));
        c.op(iadd_imm(5, 5, 1)); // wraps to zero for the empty position
    } else if mode == Gqa4Mode::DevicePosition {
        // Load pos = *pos_dev (R54:55 -> R5).
        // seq = pos + 1, splits = (pos + 128) >> 7 -> R54, tail = (pos & 127) + 1 -> R5.
        c.result(ldg(5, 54, Width::B32, Scope::Sys));
        c.op(iadd_imm(54, 5, KV_PAGE_TOKENS as i32));
        c.op(mov32i(13, 7));
        c.op(shf_r_hi(54, RZ, 13, 54)); // R54 = splits >= 1
                                        // Uniform early exit when ctaid.y >= splits (before any BAR.SYNC or memory ops).
        c.op(isetp_u32(0, Compare::Ge, 9, 54));
        c.op(nop());
        c.op(exit().pred(0, false));
        c.op(mov32i(13, KV_PAGE_TOKENS - 1));
        c.op(lop3(5, 5, 13, RZ, 0xc0)); // pos & 127
        c.op(iadd_imm(5, 5, 1)); // R5 = tail in 1..=128
    }

    // q_groups = (group + 3) >> 2 -> R11
    c.op(iadd_imm(11, 3, 3));
    c.op(mov32i(13, 2));
    c.op(shf_r_hi(11, RZ, 13, 11));
    // kv_head = ctaid.x / q_groups (R10), sub_group = ctaid.x % q_groups (R12)
    c.op(mov(10, RZ));
    c.op(mov(14, 11));
    let scan_g = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 14, 2));
    c.op(nop());
    c.op(iadd3(14, 14, 11, RZ).pred(0, false));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan_g);
    // sub_group = ctaid.x - kv_head * q_groups -> compute via R12 = kv_head * q_groups, then scan
    // Even simpler: sub_group = R2 - R10 * R11; since we don't have isub, negate R12 = ~R12 + 1
    c.op(imad(12, 10, 11, RZ));
    c.op(lop3(12, 12, RZ, RZ, 0x0f)); // ~R12 (NOT A: lut 0x0f = ~a)
    c.op(iadd_imm(12, 12, 1)); // -R12
    c.op(iadd3(12, 2, 12, RZ)); // R12 = sub_group
                                // q_local = sub_group * 4 + warp (R12)
    c.op(mov32i(13, 4));
    c.op(imad(12, 12, 13, 1));
    // P3 = (q_local < group)
    c.op(isetp_u32(3, Compare::Lt, 12, 3));
    // q_head = kv_head * group + q_local (R2)
    c.op(imad(2, 10, 3, 12));

    c.op(mov32i(13, 1)); // also advances cooperative K/V loads
    if direct {
        c.op(mov32i(12, 4));
        c.op(imad_wide(24, 2, 12, 24));
        c.op(mov32i(12, 512));
        c.op(imad_wide(22, 2, 12, 22));
    } else {
        // Workspace pointers for (q_head, split): R54 = splits
        c.op(imad(14, 2, 54, 9));
        c.op(mov32i(12, STRIDE));
        c.op(imad_wide(22, 14, 12, 22));
        c.op(mov32i(12, 512));
        c.op(imad_wide(24, 13, 12, 22));
    }
    c.op(imad_wide(16, 2, 12, 16));
    c.op(mov32i(12, 16));
    c.op(imad_wide(22, 0, 12, 22));
    c.op(imad_wide(16, 0, 12, 16));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // P1 = lane == 0

    if !direct {
        // num_tokens = (split == splits - 1) ? tail : 128 -> R5
        c.op(iadd_imm(54, 54, -1));
        c.op(isetp_u32(0, Compare::Ne, 9, 54));
        c.op(nop());
        c.op(mov32i(5, KV_PAGE_TOKENS).pred(0, false));
    }

    // Init online softmax accumulators
    let empty = init_accumulator(&mut c, 4);

    // Valid Q warps load Q[q_head, lane*4..+4] into R32..35
    c.result(ldg(32, 16, Width::B128, Scope::Sys).pred(3, false));

    // Page table lookup (uniform across CTA): R52:53 = page_table ptr
    c.op(mov32i(8, 4));
    c.op(imad_wide(52, 9, 8, 52));
    c.result(ldg(54, 52, Width::B32, Scope::Sys)); // physical_page
    c.op(imad_wide(14, 54, 4, RZ)); // R14:15 = physical_page * hkv

    // Compute K/V page head base pointers + tid*16 cooperative load offset
    let elem_bytes = if int8 { 1 } else { 2 };
    c.op(mov32i(11, 128 * 128 * elem_bytes));
    c.op(mov32i(12, 16));
    for ptr in [18, 20] {
        page_head(&mut c, ptr);
        c.op(imad_wide(ptr, 6, 12, ptr)); // + tid * 16
    }
    if int8 {
        c.op(mov32i(11, 128 * 4)); // 2 FP16 scales (4B) per token
        c.op(mov32i(12, 4));
        for ptr in [64, 66] {
            page_head(&mut c, ptr);
            c.op(imad_wide(ptr, 6, 12, ptr)); // + tid * 4 (used by tid < 16)
        }
        c.op(mov32i(12, 16));
        c.op(isetp_u32(6, Compare::Ge, 0, 12)); // P6 = lane >= 16 (selects H1_H1)
    }

    // Cooperative load geometry:
    // R8 = t_row = tid >> (3 for int8, 4 for fp16)
    c.op(mov32i(12, if int8 { 3 } else { 4 }));
    c.op(shf_r_hi(8, RZ, 12, 6));
    // R29 = tid * 16 (base STS offset within buffer)
    c.op(mov32i(12, 16));
    c.op(imad(29, 6, 12, RZ));
    // R51 = lane * (4 for int8, 8 for fp16) (base LDS offset within row)
    c.op(mov32i(12, if int8 { 4 } else { 8 }));
    c.op(imad(51, 0, 12, RZ));
    if int8 {
        // R71 = tid * 4 (base scale STS offset within 4096/4160)
        c.op(mov32i(12, 4));
        c.op(imad(71, 6, 12, RZ));
    }

    c.op(mov32i(12, 2048)); // tile byte stride for K/V global ptrs
    c.op(mov32i(28, std::f32::consts::LOG2_E.to_bits()));
    c.op(mov(11, RZ)); // R11 = tile_base = 0
    c.op(mov(14, RZ)); // R14 = cur_buf = 0

    // Helper: issue cooperative LDG for tile at base `base_reg`
    let emit_ldg = |c: &mut Code, base_reg: u8| {
        // P4 = (base_reg + t_row) < num_tokens (SM70 ISETP->predicated LDG needs >=12 cycles)
        c.alu(iadd3(15, base_reg, 8, RZ), 6);
        c.alu(isetp_u32(4, Compare::Lt, 15, 5), 12);
        c.prod_r(ldg(52, 18, Width::B128, Scope::Sys).pred(4, false), 0, 5, 1);
        c.prod_r(ldg(56, 20, Width::B128, Scope::Sys).pred(4, false), 1, 5, 1);
        if int8 {
            // P5 = (tid < 16) && (base_reg + tid < num_tokens)
            c.alu(mov32i(70, 16), 6);
            c.alu(isetp_u32(5, Compare::Lt, 6, 70), 12);
            c.alu(mov(15, 5).pred(5, true), 1);
            c.alu(iadd3(15, base_reg, 6, RZ).pred(5, false), 6);
            c.alu(isetp_u32(5, Compare::Lt, 15, 5), 12);
            c.prod_r(ldg(68, 64, Width::B32, Scope::Sys).pred(5, false), 0, 5, 1);
            c.prod_r(ldg(69, 66, Width::B32, Scope::Sys).pred(5, false), 1, 5, 1);
        }
    };
    let emit_sts_and_bar = |c: &mut Code| {
        c.alu(iadd3(15, 14, 29, RZ), 6);
        c.issue(
            shared(false, 52, 15, 0, Width::B128),
            ControlCode {
                wait_mask: 1 << 0,
                read_sb: 4,
                ..ControlCode::with_stall(2)
            },
        );
        c.issue(
            shared(false, 56, 15, 2048, Width::B128),
            ControlCode {
                wait_mask: 1 << 1,
                read_sb: 4,
                ..ControlCode::with_stall(2)
            },
        );
        if int8 {
            c.alu(iadd3(70, 14, 71, RZ), 6);
            c.issue(
                shared(false, 68, 70, 4096, Width::B32),
                ControlCode {
                    read_sb: 4,
                    ..ControlCode::with_stall(2)
                },
            );
            c.issue(
                shared(false, 69, 70, 4608, Width::B32),
                ControlCode {
                    read_sb: 4,
                    ..ControlCode::with_stall(2)
                },
            );
        }
        c.wait(1 << 4, bar_sync());
    };

    // Prologue: load tile 0 into buf 0
    emit_ldg(&mut c, 11);
    emit_sts_and_bar(&mut c);

    // Main double-buffered tile loop
    let tile_loop = c.0.len();
    // next_base = tile_base + tile_tokens -> R10 (kv_head no longer needed!)
    c.alu(iadd_imm(10, 11, tile_tokens as i32), 6);
    c.alu(isetp_u32(2, Compare::Lt, 10, 5), 6); // P2 = has_next
                                                // Advance global pointers by 2048 (and 64 for int8 scales) and prefetch next tile
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(20, 13, 12, 20), 8);
    if int8 {
        c.alu(mov32i(70, 64), 6);
        c.alu(imad_wide(64, 13, 70, 64), 8);
        c.alu(imad_wide(66, 13, 70, 66), 8);
    }
    // Prefetch next tile (only when P2; P4/P5 naturally gate individual threads)
    emit_ldg(&mut c, 10);

    // Valid Q warps compute on current SMEM buffer R14 for rem = min(num_tokens - tile_base, tile_tokens) tokens
    let skip_compute = c.0.len();
    c.alu(nop(), 1); // patched to @!P3 BRA skip_compute_target

    // rem = num_tokens - tile_base -> R15 = R5 + (~R11 + 1); clamp to tile_tokens
    c.alu(lop3(15, 11, RZ, RZ, 0x0f), 6);
    c.alu(iadd_imm(15, 15, 1), 6);
    c.alu(iadd3(15, 5, 15, RZ), 6);
    c.alu(mov32i(16, tile_tokens), 6);
    c.alu(isetp_u32(0, Compare::Gt, 15, 16), 12);
    c.alu(mov(15, 16).pred(0, false), 6);

    // R16 = cur_buf + R51 (running SMEM row+lane byte offset for K/V)
    c.alu(iadd3(16, 14, 51, RZ), 1);
    if int8 {
        // R70 = cur_buf + 4096 (running SMEM scale offset)
        c.alu(iadd_imm(70, 14, 4096), 6);
    } else {
        c.alu(nop(), 5);
    }

    // Inner token loop over R15 tokens in current SMEM buffer (completely overlaps with next-tile LDG!)
    let inner_loop = c.0.len();
    if int8 {
        c.prod(shared(true, 60, 16, 0, Width::B32), 2, 1); // K_i8
        c.prod(shared(true, 61, 70, 0, Width::B32), 2, 1); // K_sc pair
        c.prod(shared(true, 62, 16, 2048, Width::B32), 3, 1); // V_i8
        c.prod(shared(true, 63, 70, 512, Width::B32), 3, 1); // V_sc pair
                                                             // Wait K_i8 + K_sc (sb 2)
        c.wait_alu(1 << 2, sm70::widen_half(17, 61, false).pred(6, true), 1);
        c.alu(sm70::widen_half(17, 61, true).pred(6, false), 1);
        for j in 0..4 {
            c.prod(sm70::widen_byte(36 + j, 60, j), 4, 1);
        }
        c.wait_alu(1 << 4, fmul(30, 32, 36), 6);
        c.alu(ffma(30, 33, 37, 30), 6);
        c.alu(ffma(30, 34, 38, 30), 6);
        c.alu(ffma(30, 35, 39, 30), 6);
        c.alu(fmul(30, 30, 17), 6);
    } else {
        c.prod(shared(true, 60, 16, 0, Width::B64), 2, 1); // K_f16
        c.prod(shared(true, 62, 16, 2048, Width::B64), 3, 1); // V_f16
        c.wait_alu(1 << 2, sm70::widen_half(36, 60, false), 1);
        c.alu(sm70::widen_half(37, 60, true), 1);
        c.alu(sm70::widen_half(38, 61, false), 1);
        c.alu(sm70::widen_half(39, 61, true), 6);
        c.alu(fmul(30, 32, 36), 6);
        c.alu(ffma(30, 33, 37, 30), 6);
        c.alu(ffma(30, 34, 38, 30), 6);
        c.alu(ffma(30, 35, 39, 30), 6);
    }
    for delta in [1, 2, 4, 8, 16] {
        c.prod(sm70::butterfly(31, 30, delta), 4, 1);
        c.wait_alu(1 << 4, fadd(30, 30, 31), 6);
    }
    c.alu(fmul(30, 30, 7), 6);
    c.alu(sm70::max(48, 26, 30), 6);
    c.alu(sm70::sub(49, 26, 48), 1);
    c.alu(sm70::sub(50, 30, 48), 6);
    c.alu(fmul(49, 49, 28), 1);
    c.alu(fmul(50, 50, 28), 6);
    c.prod(mufu(49, 49, Mufu::Ex2), 4, 1);
    c.prod(mufu(50, 50, Mufu::Ex2), 4, 1);
    c.alu(mov(26, 48), 1);
    if int8 {
        c.wait_alu(1 << 3, sm70::widen_half(17, 63, false).pred(6, true), 1);
        c.alu(sm70::widen_half(17, 63, true).pred(6, false), 1);
        for j in 0..4 {
            c.prod(sm70::widen_byte(40 + j, 62, j), 4, 1);
        }
        c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, 1);
        c.alu_reuse(fmul(45, 49, 45), 1, 1);
        c.alu_reuse(fmul(46, 49, 46), 1, 1);
        c.alu(fmul(47, 49, 47), 1);
        c.alu(ffma(27, 49, 27, 50), 1);
        c.alu(fmul(50, 50, 17), 6);
        c.alu_reuse(ffma(44, 50, 40, 44), 1, 1);
        c.alu_reuse(ffma(45, 50, 41, 45), 1, 1);
        c.alu_reuse(ffma(46, 50, 42, 46), 1, 1);
        c.alu(ffma(47, 50, 43, 47), 1);
        c.alu(iadd_imm(16, 16, 128), 1);
        c.alu(iadd_imm(70, 70, 4), 1);
    } else {
        c.wait_alu(1 << 3, sm70::widen_half(40, 62, false), 1);
        c.alu(sm70::widen_half(41, 62, true), 1);
        c.alu(sm70::widen_half(42, 63, false), 1);
        c.alu(sm70::widen_half(43, 63, true), 1);
        c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, 1);
        c.alu_reuse(fmul(45, 49, 45), 1, 1);
        c.alu_reuse(fmul(46, 49, 46), 1, 1);
        c.alu(fmul(47, 49, 47), 5);
        c.alu(ffma(27, 49, 27, 50), 1);
        c.alu_reuse(ffma(44, 50, 40, 44), 1, 1);
        c.alu_reuse(ffma(45, 50, 41, 45), 1, 1);
        c.alu_reuse(ffma(46, 50, 42, 46), 1, 1);
        c.alu(ffma(47, 50, 43, 47), 1);
        c.alu(iadd_imm(16, 16, 256), 1);
    }
    c.alu(iadd_imm(15, 15, -1), 6);
    c.alu(isetp_u32(0, Compare::Ne, 15, RZ), 6);
    c.back(inner_loop);

    // Converge all 4 warps
    c.branch_at_neg(skip_compute, c.0.len(), 3);

    // If no next tile (!P2), exit tile loop
    let tile_done = c.0.len();
    c.alu(nop(), 1); // patched to @!P2 BRA tile_done_target

    // Swap SMEM buffer: cur_buf = cur_buf ^ buf_stride (using mov32i + lop3 XOR 0x3c)
    c.alu(mov(11, 10), 1); // tile_base = next_base
    c.alu(mov32i(15, buf_stride), 6);
    c.alu(lop3(14, 14, 15, RZ, 0x3c), 6); // cur_buf ^= buf_stride
                                          // Store prefetched next tile into the OTHER SMEM buffer and BAR.SYNC
    emit_sts_and_bar(&mut c);
    c.back_pred(tile_loop, 2);

    // Epilogue
    let epilogue = c.0.len();
    c.branch_at_neg(tile_done, epilogue, 2);
    if direct {
        c.result(mufu(31, 27, Mufu::Rcp));
        for reg in 44..48 {
            c.op(fmul(reg, reg, 31));
        }
        c.result(sm70::lg2(27, 27));
        c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
        c.op(ffma(26, 27, 31, 26));
    }
    // Empty CTAs store the initialized zeros and negative infinity.
    c.branch_at(empty, c.0.len(), 0);
    c.op(exit().pred(3, true)); // excess warps (when group % 4 != 0) exit without storing
    c.store(stg(22, 44, Width::B128, Scope::Sys));
    let stats_width = if direct { Width::B32 } else { Width::B64 };
    c.store(stg(24, 26, stats_width, Scope::Sys).pred(1, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuobjdump_gqa4() {
        use std::{fs, process::Command};
        for (m, bytes) in [
            stage1_gqa4(PagedKvFormat::Fp16),
            stage1_gqa4(PagedKvFormat::Int8G64),
            stage1_gqa4_impl(PagedKvFormat::Fp16, Gqa4Mode::Direct),
        ] {
            let path =
                std::env::temp_dir().join(format!("{}-{}.cubin", m.name, std::process::id()));
            fs::write(&path, bytes).unwrap();
            let out = Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            fs::remove_file(path).unwrap();
            let asm = String::from_utf8_lossy(&out.stdout);
            assert!(!asm.contains("INVALID") && !asm.contains("????"));
            assert!(
                out.status.success()
                    && out.stderr.is_empty()
                    && !asm.to_lowercase().contains("error"),
                "{asm}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                asm.contains("LDG.E.128") && asm.contains("BAR.SYNC") && asm.contains("STS.128")
            );
        }
    }

    fn upload<T: voltasass_runtime::DeviceScalar>(
        ctx: &voltasass_runtime::CudaContext,
        data: &[T],
    ) -> voltasass_runtime::DeviceBuffer {
        let mut buf = ctx.alloc(std::mem::size_of_val(data)).unwrap();
        buf.copy_from(data).unwrap();
        buf
    }

    #[test]
    fn direct_first_page_v100() {
        use voltasass_runtime::{CudaDriver, CudaTimer};
        use voltasass_verify::{causal_gqa_attention_f64, error_report, AttentionShape};

        const HK: usize = 8;
        const D: usize = 128;
        const PAGE: usize = KV_PAGE_TOKENS as usize;
        const GUARD: usize = 2 * D;
        const POISON: u32 = 0x7fc0_1735;
        let driver = CudaDriver::load().unwrap();
        let ctx = driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap();
        let stream = ctx.create_stream().unwrap();
        let direct = ctx
            .load_cubin(&build_gqa_decode_paged_fp16_gqa4_devpos_direct_cubin())
            .unwrap()
            .get_function("gqa_decode_paged_fp16_gqa4_devpos_direct")
            .unwrap();
        let load = |(manifest, bytes): (KernelManifest, Vec<u8>)| {
            ctx.load_cubin(&bytes)
                .unwrap()
                .get_function(&manifest.name)
                .unwrap()
        };
        let stage = load(build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin());
        let merge = load(build_gqa_decode_splitkv_merge_devpos_f32_cubin());
        let table = upload(&ctx, &[1u32, 0]);
        let mut pos = ctx.alloc(4).unwrap();
        let mut seed = 0x12345678u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut tensor = || {
            let mut physical = vec![0x7e00u16; 2 * PAGE * HK * D];
            let mut logical = Vec::with_capacity(PAGE * HK * D);
            for t in 0..PAGE {
                for head in 0..HK {
                    for lane in 0..D {
                        let bits = (random() as u16 & 0x83ff) | 0x3800;
                        physical[(((HK + head) * PAGE + t) * D) + lane] = bits;
                        let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
                        logical.push(sign * f64::from(1024 + (bits & 1023)) / 2048.0);
                    }
                }
            }
            (upload(&ctx, &physical), logical)
        };
        let (k, keys) = tensor();
        let (v, values) = tensor();
        fn arg<T>(value: &T) -> *mut std::ffi::c_void {
            std::ptr::from_ref(value).cast_mut().cast()
        }

        for group in [2u32, 3, 4] {
            let hq = HK * group as usize;
            let query: Vec<_> = (0..hq * D)
                .map(|_| random() as i32 as f32 / i32::MAX as f32)
                .collect();
            let q = upload(&ctx, &query);
            let query: Vec<_> = query.into_iter().map(f64::from).collect();
            let work = ctx.alloc(hq * STRIDE as usize).unwrap();
            let grid = [HK as u32 * group.div_ceil(4), 1, 1];
            for len in [0usize, 1, 7, 8, 9, 64, 127, 128] {
                pos.copy_from(&[(len as u32).wrapping_sub(1)]).unwrap();
                let out = upload(&ctx, &vec![POISON; hq * D + 2 * GUARD]);
                let lse = upload(&ctx, &vec![POISON; hq + 2 * GUARD]);
                let out_ptr = out.device_ptr() + (4 * GUARD) as u64;
                let lse_ptr = lse.device_ptr() + (4 * GUARD) as u64;
                let hkv = HK as u32;
                let scale = 1.0 / (D as f32).sqrt();
                // CUDA reads the argument values during launch. All backing device
                // allocations live through the stream synchronization below.
                let launch = |use_direct: bool| unsafe {
                    let (qp, kp, vp, tp, pp, wp) = (
                        q.device_ptr(),
                        k.device_ptr(),
                        v.device_ptr(),
                        table.device_ptr(),
                        pos.device_ptr(),
                        work.device_ptr(),
                    );
                    if use_direct {
                        direct
                            .launch(
                                grid,
                                [128, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&qp),
                                    arg(&kp),
                                    arg(&vp),
                                    arg(&tp),
                                    arg(&out_ptr),
                                    arg(&lse_ptr),
                                    arg(&pp),
                                    arg(&group),
                                    arg(&hkv),
                                    arg(&scale),
                                ],
                            )
                            .unwrap();
                    } else {
                        stage
                            .launch(
                                grid,
                                [128, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [
                                    arg(&qp),
                                    arg(&kp),
                                    arg(&vp),
                                    arg(&tp),
                                    arg(&wp),
                                    arg(&pp),
                                    arg(&group),
                                    arg(&hkv),
                                    arg(&scale),
                                ],
                            )
                            .unwrap();
                        merge
                            .launch(
                                [hq as u32, 1, 1],
                                [32, 1, 1],
                                0,
                                stream.as_raw(),
                                &mut [arg(&wp), arg(&out_ptr), arg(&lse_ptr), arg(&pp)],
                            )
                            .unwrap();
                    }
                };
                launch(true);
                stream.synchronize().unwrap();
                let (want_out, want_lse) = if len == 0 {
                    (vec![0.0; hq * D], vec![f64::NEG_INFINITY; hq])
                } else {
                    let end = len * HK * D;
                    let reference = causal_gqa_attention_f64(
                        &query,
                        &keys[..end],
                        &values[..end],
                        AttentionShape {
                            queries: 1,
                            query_heads: hq,
                            kv_heads: HK,
                            head_dim: D,
                            keys: len,
                            query_start: len - 1,
                        },
                        None,
                    );
                    (reference.output, reference.lse)
                };
                for (name, buf, expected) in [("out", &out, want_out), ("lse", &lse, want_lse)] {
                    let mut bits = vec![0u32; expected.len() + 2 * GUARD];
                    buf.copy_to(&mut bits).unwrap();
                    let end = GUARD + expected.len();
                    assert!(
                        bits[..GUARD]
                            .iter()
                            .chain(&bits[end..])
                            .all(|&x| x == POISON),
                        "guard corrupted for {name} group={group} len={len}"
                    );
                    let actual: Vec<_> = bits[GUARD..end]
                        .iter()
                        .map(|&x| f64::from(f32::from_bits(x)))
                        .collect();
                    if len == 0 {
                        assert_eq!(actual, expected);
                    } else {
                        let err = error_report(&expected, &actual);
                        assert!(
                            err.non_finite_count == 0 && err.l2_rel <= 5e-5,
                            "{name} group={group} len={len}: {err:?}"
                        );
                    }
                }

                if matches!(len, 8 | 64 | 128) {
                    let mut times = [[0.0; 31]; 2];
                    for i in 0..39 {
                        for path in [i % 2, 1 - i % 2] {
                            let timer = CudaTimer::start(&stream).unwrap();
                            launch(path == 0);
                            let us = 1000.0 * f64::from(timer.elapsed_ms().unwrap());
                            if i >= 8 {
                                times[path][i - 8] = us;
                            }
                        }
                    }
                    for path in &mut times {
                        path.sort_by(f64::total_cmp);
                    }
                    println!(
                        "group={group} len={len} median direct={:.3} us stage+merge={:.3} us",
                        times[0][15], times[1][15]
                    );
                }
            }
        }
    }
}
