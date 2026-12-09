use super::*;
use voltasass_runtime::{CudaContext, CudaFunction, CudaStream, DeviceBuffer, RuntimeError};

// Per [head, split]: 128-vector, (m,l), two padding floats for LDG.E.128.
pub(super) const STRIDE: u32 = 528;
pub(super) fn manifest(name: &str, params: Vec<KernelParam>, reg_count: u32) -> KernelManifest {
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

pub(super) fn load_args(c: &mut Code, m: &KernelManifest, regs: &[u8]) {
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

/// D=128, one warp per `(query_head, split)`. See the manifest for argument
/// order. `group = hq/hkv`, `base = seq_len/splits`, `rem = seq_len%splits`.
/// Each workspace record (528 bytes, head-major) holds `(o[128],m,l,pad[2])`.
pub fn build_gqa_decode_splitkv_stage1_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build_stage1(128)
}

/// D=256 stage 1. Each head-major workspace record holds
/// (o[256], m, l, pad[2]) in 1040 bytes, with the D=128 stage 1 ABI.
pub fn build_gqa_decode_splitkv_d256_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    build_stage1(256)
}

fn build_stage1(dim: u32) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = manifest(
        if dim == 256 {
            "gqa_decode_splitkv_d256_stage1"
        } else {
            "gqa_decode_splitkv_stage1_f32"
        },
        vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("workspace"),
            P::u32("group"),
            P::u32("seq_len"),
            P::u32("splits"),
            P::u32("base"),
            P::u32("rem"),
            P::f32("scale"),
        ],
        if dim == 256 { 78 } else { 62 },
    );
    let mut c = Code::default();
    load_args(&mut c, &m, &[16, 18, 20, 22, 3, 4, 6, 5, 8, 7]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX));
    // SR_CTAID.Y selector 0x26 follows SR_CTAID.X (0x25).
    let mut y = s2r(9, Special::CtaidX);
    y.hi += 1 << 8;
    c.result(y);

    c.op(imad(10, 2, 6, 9));
    c.op(mov32i(12, dim * 4 + 16));
    c.op(imad_wide(22, 10, 12, 22));
    c.op(mov32i(13, 1));
    c.op(mov32i(12, dim * 4));
    c.op(imad_wide(24, 13, 12, 22)); // m,l
    c.op(mov32i(6, 16));
    c.op(imad_wide(22, 0, 6, 22));
    c.op(imad_wide(16, 2, 12, 16));
    c.op(imad_wide(16, 0, 6, 16));

    // kv_head = head / group; keep the slowly varying quotient computation
    // outside the token loop, including for non-power-of-two GQA ratios.
    c.op(mov(10, RZ));
    c.op(mov(11, 3));
    let scan = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 11, 2));
    c.op(nop()); // allow ISETP predicate to reach predicated ALU ops
    c.op(iadd3(11, 11, 3, RZ).pred(0, false));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);
    emit_split_tokens(&mut c, dim);
    c.store(stg(24, 26, Width::B64, Scope::Sys).pred(1, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

// R9=split, R5=base, R8=remainder, R10=KV head, R4=head stride in tokens.
fn emit_split_tokens(c: &mut Code, dim: u32) {
    // start = split*base + min(split,rem), length = base + (split<rem).
    c.op(isetp_u32(0, Compare::Lt, 9, 8));
    c.op(nop());
    c.op(mov(8, 9).pred(0, false));
    c.op(imad(8, 9, 5, 8));
    c.op(iadd_imm(5, 5, 1).pred(0, false));
    c.op(imad_wide(14, 10, 4, RZ));
    for ptr in [18, 20] {
        c.op(imad_wide(ptr, 14, 12, ptr));
        c.op(imad(ptr + 1, 15, 12, ptr + 1));
        c.op(imad_wide(ptr, 8, 12, ptr));
        c.op(imad_wide(ptr, 0, 6, ptr));
    }
    c.op(isetp_u32(1, Compare::Eq, 0, RZ));
    let empty = if dim == 256 {
        accumulate_d256(c)
    } else {
        accumulate(c, 4, Width::B128)
    };
    c.branch_at(empty, c.0.len(), 0);
    let out = output_reg((dim / 32) as u8);
    c.store(stg(22, out, Width::B128, Scope::Sys));
    if dim == 256 {
        c.store(stg_off(22, out + 4, Width::B128, Scope::Sys, 512));
    }
}

// Unsigned divmod. Double the trial divisor while it fits in the dividend,
// then subtract descending binary multiples. Half the dividend is the
// doubling threshold so neither the trial divisor nor its weight overflows.
// Scratch R38..41 and P0. Inputs and outputs must use distinct registers.
fn divmod(c: &mut Code, dividend: u8, divisor: u8, quotient: u8, rem: u8) {
    c.op(mov(quotient, RZ));
    c.op(mov(rem, dividend));
    c.op(mov(38, divisor));
    c.op(mov32i(39, 1));
    c.op(shf_r_u32_hi_imm(40, RZ, 1, dividend));
    c.op(mov32i(41, u32::MAX));
    let up = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 38, 40));
    c.op(nop());
    for r in [38, 39] {
        c.op(iadd3(r, r, r, RZ).pred(0, false));
    }
    c.back(up);
    let down = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 38, rem));
    c.op(nop());
    c.op(imad(rem, 38, 41, rem).pred(0, false));
    c.op(iadd3(quotient, quotient, 39, RZ).pred(0, false));
    for r in [38, 39] {
        c.op(shf_r_u32_hi_imm(r, RZ, 1, r));
    }
    c.op(isetp_u32(0, Compare::Ne, 39, RZ));
    c.back(down);
}

/// D=256, grid (hq, num_splits, 1), one warp per block. K/V are FP32
/// [hkv, capacity, 256], and the device scalar must be at most capacity.
/// All three partial pointers address their first field in a head-major
/// array of 1040-byte records. For the D=256 merge, pass workspace+1024,
/// workspace+1028 and workspace as m_partial, l_partial and o_partial.
pub fn build_gqa_decode_splitkv_d256_devlen_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    build_d256_devlen(None, false)
}

fn build_d256_devlen(fixed_splits: Option<u32>, batched: bool) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let mut params = vec![
        P::ptr("q"),
        P::ptr("k"),
        P::ptr("v"),
        P::ptr("m_partial"),
        P::ptr("l_partial"),
        P::ptr("o_partial"),
        P::ptr("dev_seq_len"),
        P::u32("hq"),
        P::u32("hkv"),
        P::u32("capacity"),
        P::u32("num_splits"),
        P::f32("scale"),
    ];
    if batched {
        params.push(P::u32("q_stride_bytes"));
        params.push(P::u32("devlen_stride_bytes"));
    }
    let m = manifest(
        if batched {
            "gqa_decode_splitkv_d256_devlen_stage1_batched"
        } else if fixed_splits.is_some() {
            "gqa_decode_splitkv_d256_g6_pow2_stage1"
        } else {
            "gqa_decode_splitkv_d256_devlen_stage1"
        },
        params,
        78,
    );
    let mut c = Code::default();
    if batched {
        load_args(
            &mut c,
            &m,
            &[16, 18, 20, 24, 44, 22, 32, 34, 35, 4, 6, 7, 38, 39],
        );
        c.result(s2r(11, Special::CtaidZ));
        c.op(imad_wide(16, 11, 38, 16));
        c.op(imad_wide(32, 11, 39, 32));
    } else {
        load_args(&mut c, &m, &[16, 18, 20, 24, 44, 22, 32, 34, 35, 4, 6, 7]);
    }
    c.result(ldg(36, 32, Width::B32, Scope::Sys));
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX));
    let mut y = s2r(9, Special::CtaidX);
    y.hi += 1 << 8;
    c.result(y);
    if batched {
        c.op(imad(11, 11, 34, 2));
        c.op(imad(11, 11, 6, 9));
    } else {
        c.op(imad(11, 2, 6, 9));
    }
    c.op(mov32i(12, 1040));
    for p in [22, 24, 44] {
        c.op(imad_wide(p, 11, 12, p));
    }
    if let Some(splits) = fixed_splits {
        c.op(mov(10, RZ));
        for threshold in [6, 12, 18] {
            c.op(mov32i(38, threshold));
            c.op(isetp_u32(0, Compare::Ge, 2, 38));
            c.op(nop());
            c.op(iadd_imm(10, 10, 1).pred(0, false));
        }
        c.op(shf_r_u32_hi_imm(5, RZ, splits.trailing_zeros() as u8, 36));
        c.op(mov32i(38, splits - 1));
        c.op(lop3(8, 36, 38, RZ, 0xc0));
    } else {
        divmod(&mut c, 34, 35, 3, 8); // group = hq / hkv
        divmod(&mut c, 2, 3, 10, 8); // kv_head = head / group
        divmod(&mut c, 36, 6, 5, 8); // split base and remainder
    }
    c.op(mov32i(13, 1));
    c.op(mov32i(12, 1024));
    c.op(mov32i(6, 16));
    c.op(imad_wide(16, 2, 12, 16));
    c.op(imad_wide(16, 0, 6, 16));
    c.op(imad_wide(22, 0, 6, 22));
    emit_split_tokens(&mut c, 256);
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.store(stg(44, 27, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// D=128, one warp per query head, merging `splits >= 1` workspace records
/// in ascending order. Output/LSE layouts match the unsplit kernel.
pub fn build_gqa_decode_splitkv_merge_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build_splitkv_merge_f32(false, 128, false, false)
}

/// Device-position Stage 2 merge for CUDA Graph integration (D=128).
/// Reads `pos = *pos_dev`, computes `splits = (pos + 128) >> 7`, and merges
/// workspace records `0..splits` for each query head.
/// ABI: `(workspace, out, lse, pos_dev)` — all 64-bit device pointers.
pub fn build_gqa_decode_splitkv_merge_devpos_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build_splitkv_merge_f32(true, 128, false, false)
}

/// D=256 deterministic stage 2. Uses the same ABI as the D=128 merge.
pub fn build_gqa_decode_splitkv_d256_merge_cubin() -> (KernelManifest, Vec<u8>) {
    build_splitkv_merge_f32(false, 256, false, false)
}

fn build_splitkv_merge_f32(
    devpos: bool,
    dim: u32,
    gated: bool,
    batched: bool,
) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let mut params = vec![
        P::ptr("workspace"),
        P::ptr("out"),
        P::ptr("lse"),
        if devpos {
            P::ptr("pos_dev")
        } else {
            P::u32("splits")
        },
    ];
    if gated {
        params.push(P::ptr("q_gate"));
    }
    if batched {
        params.push(P::u32("hq"));
        params.push(P::u32("out_stride_bytes"));
        if gated {
            params.push(P::u32("gate_stride_bytes"));
        }
    }
    let m = manifest(
        if batched && gated {
            "gqa_decode_splitkv_d256_merge_qgate_batched"
        } else if batched {
            "gqa_decode_splitkv_d256_merge_batched"
        } else if gated {
            "gqa_decode_splitkv_d256_merge_qgate"
        } else if dim == 256 {
            "gqa_decode_splitkv_d256_merge"
        } else if devpos {
            "gqa_decode_splitkv_merge_devpos_f32"
        } else {
            "gqa_decode_splitkv_merge_f32"
        },
        params,
        if dim == 256 { 62 } else { 50 },
    );
    let mut c = Code::default();
    if devpos {
        load_args(&mut c, &m, &[16, 22, 24, 28]);
        c.result(ldg(3, 28, Width::B32, Scope::Sys)); // R3 = *pos_dev
        c.op(iadd_imm(3, 3, KV_PAGE_TOKENS as i32)); // R3 = pos + 128
        c.op(mov32i(9, 7));
        c.op(shf_r_hi(3, RZ, 9, 3)); // R3 = splits = (pos + 128) >> 7
    } else if batched && gated {
        load_args(&mut c, &m, &[16, 22, 24, 3, 14, 9, 10, 11]);
        c.result(s2r(8, Special::CtaidZ));
        c.op(imad_wide(22, 8, 10, 22));
        c.op(imad_wide(14, 8, 11, 14));
        c.op(mov32i(10, 4));
        c.op(imad(10, 9, 10, RZ));
        c.op(imad_wide(24, 8, 10, 24));
    } else if batched {
        load_args(&mut c, &m, &[16, 22, 24, 3, 9, 10]);
        c.result(s2r(8, Special::CtaidZ));
        c.op(imad_wide(22, 8, 10, 22));
        c.op(mov32i(10, 4));
        c.op(imad(10, 9, 10, RZ));
        c.op(imad_wide(24, 8, 10, 24));
    } else if gated {
        load_args(&mut c, &m, &[16, 22, 24, 3, 14]);
    } else {
        load_args(&mut c, &m, &[16, 22, 24, 3]);
    }
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX));
    c.op(mov32i(12, dim * 4 + 16));
    c.op(mov32i(13, 1));
    if batched {
        c.op(imad(8, 8, 9, 2));
        c.op(imad(8, 8, 3, RZ));
    } else {
        c.op(imad(8, 2, 3, RZ));
    }
    c.op(imad_wide(16, 8, 12, 16));
    c.op(mov32i(9, dim * 4));
    c.op(imad_wide(18, 13, 9, 16)); // scalar pair
    c.op(imad_wide(22, 2, 9, 22));
    c.op(mov32i(9, 16));
    c.op(imad_wide(16, 0, 9, 16)); // vector
    c.op(imad_wide(22, 0, 9, 22));
    c.op(mov32i(9, 4));
    c.op(imad_wide(24, 2, 9, 24));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ));
    c.op(mov32i(8, f32::NEG_INFINITY.to_bits()));
    c.op(mov(26, 8)); // global max
    c.op(mov(20, 18));
    c.op(mov(21, 19));
    c.op(mov(5, 3));
    let no_records = devpos.then(|| {
        c.alu(isetp_u32(0, Compare::Eq, 3, RZ), 12);
        let branch = c.0.len();
        c.op(nop());
        branch
    });
    // Ping-pong max_loop: keep 2 LDG.E.32 in flight (R30 on sb 0, R32 on sb 1).
    c.prod_r(ldg(30, 20, Width::B32, Scope::Sys), 0, 5, 1);
    let max_loop = c.0.len();
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(20, 13, 12, 20).pred(2, false), 6);
    c.prod_r(ldg(32, 20, Width::B32, Scope::Sys).pred(2, false), 1, 5, 1);
    c.wait_alu(1 << 0, sm70::max(26, 26, 30), 6);
    let max_exit_a = c.0.len();
    c.alu(nop(), 1);
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(20, 13, 12, 20).pred(2, false), 6);
    c.prod_r(ldg(30, 20, Width::B32, Scope::Sys).pred(2, false), 0, 5, 1);
    c.wait_alu(1 << 1, sm70::max(26, 26, 32), 6);
    c.back_pred(max_loop, 2);
    c.branch_at_neg(max_exit_a, c.0.len(), 2);

    // R26 already holds -inf on the zero-split path. Reuse the empty epilogue.
    if let Some(branch) = no_records {
        c.branch_at(branch, c.0.len(), 0);
    }
    c.alu(mov(27, RZ), 1);
    for j in 44..44 + (dim / 32) as u8 {
        c.alu(mov(j, RZ), 1);
    }
    // All splits empty: avoid exp(-inf - -inf) and division by zero.
    c.alu(isetp_u32(0, Compare::Eq, 26, 8), 12);
    let empty = c.0.len();
    c.op(nop());
    c.alu(mov(5, 3), 6);
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);

    // Double-buffered sum_loop: buf A (R30:31, R40:43, sb 0/1) vs buf B (R32:33, R36:39, sb 2/3).
    c.prod_r(ldg(30, 18, Width::B64, Scope::Sys), 0, 5, 1);
    c.prod_r(ldg(40, 16, Width::B128, Scope::Sys), 1, 5, 1);
    if dim == 256 {
        c.prod_r(ldg_off(52, 16, Width::B128, Scope::Sys, 512), 1, 5, 1);
    }
    let sum_loop = c.0.len();
    // Phase A
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(16, 13, 12, 16), 8);
    c.prod_r(ldg(32, 18, Width::B64, Scope::Sys).pred(2, false), 2, 5, 1);
    c.prod_r(ldg(36, 16, Width::B128, Scope::Sys).pred(2, false), 3, 5, 1);
    if dim == 256 {
        c.prod_r(
            ldg_off(56, 16, Width::B128, Scope::Sys, 512).pred(2, false),
            3,
            5,
            1,
        );
    }
    c.wait_alu(1 << 0, sm70::sub(30, 30, 26), 6);
    c.alu(fmul(30, 30, 28), 6);
    c.prod(mufu(30, 30, Mufu::Ex2), 4, 1);
    c.wait_alu(1 << 4, ffma(27, 30, 31, 27), 1);
    c.wait_alu_reuse(1 << 1, ffma(44, 30, 40, 44), 1, 1);
    c.alu_reuse(ffma(45, 30, 41, 45), 1, 1);
    c.alu_reuse(ffma(46, 30, 42, 46), 1, 1);
    c.alu(ffma(47, 30, 43, 47), 1);
    if dim == 256 {
        for j in 0..4 {
            c.alu(ffma(48 + j, 30, 52 + j, 48 + j), 1);
        }
    }
    let sum_exit_a = c.0.len();
    c.alu(nop(), 1);
    // Phase B
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(16, 13, 12, 16), 8);
    c.prod_r(ldg(30, 18, Width::B64, Scope::Sys).pred(2, false), 0, 5, 1);
    c.prod_r(ldg(40, 16, Width::B128, Scope::Sys).pred(2, false), 1, 5, 1);
    if dim == 256 {
        c.prod_r(
            ldg_off(52, 16, Width::B128, Scope::Sys, 512).pred(2, false),
            1,
            5,
            1,
        );
    }
    c.wait_alu(1 << 2, sm70::sub(32, 32, 26), 6);
    c.alu(fmul(32, 32, 28), 6);
    c.prod(mufu(32, 32, Mufu::Ex2), 4, 1);
    c.wait_alu(1 << 4, ffma(27, 32, 33, 27), 1);
    c.wait_alu_reuse(1 << 3, ffma(44, 32, 36, 44), 1, 1);
    c.alu_reuse(ffma(45, 32, 37, 45), 1, 1);
    c.alu_reuse(ffma(46, 32, 38, 46), 1, 1);
    c.alu(ffma(47, 32, 39, 47), 1);
    if dim == 256 {
        for j in 0..4 {
            c.alu(ffma(48 + j, 32, 56 + j, 48 + j), 1);
        }
    }
    c.back_pred(sum_loop, 2);
    c.branch_at_neg(sum_exit_a, c.0.len(), 2);
    c.result(mufu(30, 27, Mufu::Rcp));
    for j in 44..44 + (dim / 32) as u8 {
        c.alu(fmul(j, j, 30), 1);
    }
    c.result(sm70::lg2(27, 27));
    c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
    c.op(ffma(26, 27, 31, 26));
    c.branch_at(empty, c.0.len(), 0);
    if gated {
        // One lane owns two float4s, separated by 128 elements.
        c.op(mov32i(9, 2048));
        c.op(imad_wide(14, 2, 9, 14));
        c.op(mov32i(9, 16));
        c.op(imad_wide(14, 0, 9, 14));
        c.prod(ldg_off(32, 14, Width::B128, Scope::Sys, 1024), 0, 1);
        c.prod(ldg_off(36, 14, Width::B128, Scope::Sys, 1536), 1, 1);
        c.alu(mov32i(9, (-std::f32::consts::LOG2_E).to_bits()), 1);
        c.alu(mov32i(10, 1f32.to_bits()), 5);
        for j in 0..8 {
            let wait = match j {
                0 => 1,
                4 => 2,
                _ => 0,
            };
            c.wait_alu(wait, fmul(32 + j, 32 + j, 9), 1);
        }
        // Eight independent components cover the fixed ALU-to-MUFU spacing.
        // Group the variable-latency results by float4.
        for kind in [Mufu::Ex2, Mufu::Rcp] {
            for j in 0..8 {
                c.prod(mufu(32 + j, 32 + j, kind), j / 4, 1);
            }
            for j in 0..8 {
                let wait = if j % 4 == 0 { 1 << (j / 4) } else { 0 };
                let op = match kind {
                    Mufu::Ex2 => fadd(32 + j, 32 + j, 10),
                    _ => fmul(44 + j, 44 + j, 32 + j),
                };
                c.wait_alu(wait, op, 1);
            }
        }
    }
    c.store(stg(22, 44, Width::B128, Scope::Sys));
    if dim == 256 {
        c.store(stg_off(22, 48, Width::B128, Scope::Sys, 512));
    }
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Reusable, fixed-shape FP32 two-stage runner. Owns its workspace and both
/// loaded kernels; no device allocation or synchronization in `launch`.
pub struct SplitKvDecode {
    stage1: CudaFunction,
    merge: CudaFunction,
    work: DeviceBuffer,
    hq: u32,
    group: u32,
    seq_len: u32,
    splits: u32,
    stage1_grid_x: u32,
    stage1_block_x: u32,
}
impl SplitKvDecode {
    pub fn new(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        seq_len: u32,
        splits: u32,
    ) -> Result<Self, RuntimeError> {
        Self::with_head_dim(ctx, hq, hkv, seq_len, splits, 128)
    }

    /// Select native contiguous Split-KV kernels for head_dim 128 or 256.
    pub fn with_head_dim(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        seq_len: u32,
        splits: u32,
        head_dim: u32,
    ) -> Result<Self, RuntimeError> {
        let build = match head_dim {
            128 => build_gqa_decode_splitkv_stage1_f32_cubin,
            256 => build_gqa_decode_splitkv_d256_stage1_cubin,
            _ => {
                return Err(RuntimeError::InvalidArg(
                    "unsupported split-KV head dimension",
                ))
            }
        };
        Self::prepare(
            ctx, hq, hkv, seq_len, splits, hq, 32, head_dim, false, build,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        seq_len: u32,
        splits: u32,
        stage1_grid_x: u32,
        stage1_block_x: u32,
        head_dim: u32,
        gated: bool,
        build: impl FnOnce() -> (KernelManifest, Vec<u8>),
    ) -> Result<Self, RuntimeError> {
        if hq == 0
            || hq > i32::MAX as u32
            || hkv == 0
            || !hq.is_multiple_of(hkv)
            || !(1..=65535).contains(&splits)
        {
            return Err(RuntimeError::InvalidArg("invalid split-KV shape"));
        }
        let bytes = hq
            .checked_mul(splits)
            .and_then(|n| (n as usize).checked_mul((head_dim * 4 + 16) as usize))
            .ok_or(RuntimeError::InvalidArg("workspace too large"))?;
        let load =
            |(m, bin): (KernelManifest, Vec<u8>)| ctx.load_cubin(&bin)?.get_function(&m.name);
        Ok(Self {
            stage1: load(build())?,
            merge: load(build_splitkv_merge_f32(false, head_dim, gated, false))?,
            work: ctx.alloc(bytes)?,
            hq,
            group: hq / hkv,
            seq_len,
            splits,
            stage1_grid_x,
            stage1_block_x,
        })
    }
    /// Enqueue both stages in order. `scale` typically equals `1/sqrt(head_dim)`.
    /// # Safety
    /// Pass same-context device pointers to FP32 Q/out `[hq,head_dim]`, K/V
    /// `[hkv,seq_len,head_dim]` (all 16-byte aligned) and LSE `[hq]` (4-byte
    /// aligned). Q/K/V may be null for empty prefixes. Outputs must not
    /// alias inputs or one another. Keep all allocations and the runner live
    /// through completion; serialize uses of this workspace across streams.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        out: u64,
        lse: u64,
        mut scale: f32,
    ) -> Result<(), RuntimeError> {
        let mut work = self.work.device_ptr();
        let (mut group, mut seq, mut splits) = (self.group, self.seq_len, self.splits);
        let (mut base, mut rem) = (seq / splits, seq % splits);
        unsafe {
            self.enqueue(
                stream,
                self.splits,
                out,
                lse,
                None,
                &mut [
                    arg(&mut q),
                    arg(&mut k),
                    arg(&mut v),
                    arg(&mut work),
                    arg(&mut group),
                    arg(&mut seq),
                    arg(&mut splits),
                    arg(&mut base),
                    arg(&mut rem),
                    arg(&mut scale),
                ],
            )
        }
    }
    unsafe fn enqueue(
        &self,
        stream: &CudaStream,
        mut splits: u32,
        mut out: u64,
        mut lse: u64,
        gate: Option<u64>,
        args: &mut [*mut std::ffi::c_void],
    ) -> Result<(), RuntimeError> {
        let mut work = self.work.device_ptr();
        unsafe {
            self.stage1.launch(
                [self.stage1_grid_x, splits, 1],
                [self.stage1_block_x, 1, 1],
                0,
                stream.as_raw(),
                args,
            )?;
            let count = if gate.is_some() { 5 } else { 4 };
            let mut gate = gate.unwrap_or(0);
            let mut params = [
                arg(&mut work),
                arg(&mut out),
                arg(&mut lse),
                arg(&mut splits),
                arg(&mut gate),
            ];
            self.merge.launch(
                [self.hq, 1, 1],
                [32, 1, 1],
                0,
                stream.as_raw(),
                &mut params[..count],
            )
        }
    }
}

/// Fixed-shape D=256 decode runner with a reusable device workspace.
pub struct SplitKvD256Runner(SplitKvDecode);

impl SplitKvD256Runner {
    pub fn new(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        seq_len: u32,
        splits: u32,
    ) -> Result<Self, RuntimeError> {
        SplitKvDecode::with_head_dim(ctx, hq, hkv, seq_len, splits, 256).map(Self)
    }

    /// Enqueue both D=256 stages in stream order.
    /// # Safety
    /// Follow the buffer, lifetime and stream requirements of [`SplitKvDecode::launch`] with head_dim=256.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        lse: u64,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        unsafe { self.0.launch(stream, q, k, v, out, lse, scale) }
    }
}

/// Two-stage D=256 decode with a device-resident sequence length. Construction
/// allocates the workspace and loads both kernels before stream capture.
pub struct SplitKvD256DevLenRunner {
    inner: SplitKvDecode,
    batched: Option<(CudaFunction, CudaFunction, DeviceBuffer, u32)>,
    gated: bool,
    hkv: u32,
    fixed_splits: bool,
}

impl SplitKvD256DevLenRunner {
    pub fn new(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        capacity: u32,
        max_splits: u32,
    ) -> Result<Self, RuntimeError> {
        Self::prepare(ctx, hq, hkv, capacity, max_splits, false, false, 0)
    }

    /// Construct a runner that multiplies the normalized merge result by sigmoid(gate).
    pub fn new_qgated(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        capacity: u32,
        max_splits: u32,
    ) -> Result<Self, RuntimeError> {
        Self::prepare(ctx, hq, hkv, capacity, max_splits, true, false, 0)
    }

    /// Construct a Q-gated runner with batched (`grid.z = m <= max_batch`) Stage 1 + Stage 2
    /// kernels sharing the K/V cache in L2 across all `m` verify candidates.
    pub fn new_qgated_batched(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        capacity: u32,
        max_splits: u32,
        max_batch: u32,
    ) -> Result<Self, RuntimeError> {
        Self::prepare(ctx, hq, hkv, capacity, max_splits, true, false, max_batch)
    }

    /// Build a 24-query, 4-KV-head runner with a compile-time split count.
    pub fn new_fixed_g6(
        ctx: &CudaContext,
        capacity: u32,
        splits: u32,
        gated: bool,
    ) -> Result<Self, RuntimeError> {
        if !(2..=32).contains(&splits) || !splits.is_power_of_two() {
            return Err(RuntimeError::InvalidArg(
                "expected 2 to 32 power-of-two splits",
            ));
        }
        Self::prepare(ctx, 24, 4, capacity, splits, gated, true, 0)
    }

    /// Build a 24-query, 4-KV-head runner with a compile-time split count and batched verify support.
    pub fn new_fixed_g6_batched(
        ctx: &CudaContext,
        capacity: u32,
        splits: u32,
        gated: bool,
        max_batch: u32,
    ) -> Result<Self, RuntimeError> {
        if !(2..=32).contains(&splits) || !splits.is_power_of_two() {
            return Err(RuntimeError::InvalidArg(
                "expected 2 to 32 power-of-two splits",
            ));
        }
        Self::prepare(ctx, 24, 4, capacity, splits, gated, true, max_batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        capacity: u32,
        max_splits: u32,
        gated: bool,
        fixed_splits: bool,
        max_batch: u32,
    ) -> Result<Self, RuntimeError> {
        let inner = SplitKvDecode::prepare(
            ctx,
            hq,
            hkv,
            capacity,
            max_splits,
            hq,
            32,
            256,
            gated,
            || build_d256_devlen(fixed_splits.then_some(max_splits), false),
        )?;
        let batched = if max_batch > 1 {
            let load =
                |(m, bin): (KernelManifest, Vec<u8>)| ctx.load_cubin(&bin)?.get_function(&m.name);
            let s1 = load(build_d256_devlen(
                fixed_splits.then_some(max_splits),
                true,
            ))?;
            let mg = load(build_splitkv_merge_f32(false, 256, gated, true))?;
            let bytes = (max_batch as usize)
                .checked_mul(hq as usize)
                .and_then(|n| n.checked_mul(max_splits as usize))
                .and_then(|n| n.checked_mul(1040))
                .ok_or(RuntimeError::InvalidArg("batched workspace too large"))?;
            Some((s1, mg, ctx.alloc(bytes)?, max_batch))
        } else {
            None
        };
        Ok(Self {
            inner,
            batched,
            hkv,
            gated,
            fixed_splits,
        })
    }

    /// Enqueue both stages with a split count in 1..=max_splits. A runner built
    /// with [`Self::new_fixed_g6`] requires its construction-time split count.
    /// # Safety
    /// Q/out are 16-byte-aligned FP32 [hq,256], K/V are 16-byte-aligned
    /// FP32 [hkv,capacity,256], LSE is FP32 [hq], and dev_seq_len is an
    /// aligned u32 in 0..=capacity. All pointers and the stream belong to
    /// the constructor's context. Outputs must be disjoint from other buffers.
    /// Keep allocations and runner alive through every replay and serialize
    /// launches sharing this workspace, including device length updates.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_on_stream(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        lse: u64,
        dev_seq_len: u64,
        num_splits: u32,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        unsafe {
            self.launch_with_gate(
                stream,
                q,
                k,
                v,
                out,
                lse,
                dev_seq_len,
                num_splits,
                scale,
                None,
            )
        }
    }

    /// Enqueue both stages. Supply the packed gate for a runner created with
    /// [`Self::new_qgated`], or `None` for a runner created with [`Self::new`].
    /// # Safety
    /// The [`Self::launch_on_stream`] contract applies. The gate source, if supplied,
    /// must be a live, 16-byte-aligned FP32 `[hq,2,256]` allocation on this context,
    /// disjoint from the outputs. The gate occupies the second row of each head.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_with_gate(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        out: u64,
        lse: u64,
        mut dev_seq_len: u64,
        mut num_splits: u32,
        mut scale: f32,
        gate: Option<u64>,
    ) -> Result<(), RuntimeError> {
        if self.gated != gate.is_some() {
            return Err(RuntimeError::InvalidArg(
                "merge kernel and gate argument disagree",
            ));
        }
        let r = &self.inner;
        if self.fixed_splits && num_splits != r.splits {
            return Err(RuntimeError::InvalidArg("fixed split count mismatch"));
        }
        if !(1..=r.splits).contains(&num_splits) {
            return Err(RuntimeError::InvalidArg(
                "split count exceeds device-length workspace or is zero",
            ));
        }
        let mut o = r.work.device_ptr();
        let mut m = o + 1024;
        let mut l = m + 4;
        let (mut hq, mut hkv, mut capacity) = (r.hq, self.hkv, r.seq_len);
        unsafe {
            r.enqueue(
                stream,
                num_splits,
                out,
                lse,
                gate,
                &mut [
                    arg(&mut q),
                    arg(&mut k),
                    arg(&mut v),
                    arg(&mut m),
                    arg(&mut l),
                    arg(&mut o),
                    arg(&mut dev_seq_len),
                    arg(&mut hq),
                    arg(&mut hkv),
                    arg(&mut capacity),
                    arg(&mut num_splits),
                    arg(&mut scale),
                ],
            )
        }
    }

    /// Enqueue batched Stage 1 (`grid=[hq, num_splits, batch]`) + Stage 2 (`grid=[hq, 1, batch]`)
    /// sharing K/V in L2 across `batch` verify candidates with per-candidate `dev_seq_len`.
    /// # Safety
    /// Same buffer/alignment/lifetime contract as [`Self::launch_with_gate`], with contiguous
    /// per-candidate byte strides for `q`, `out`, `dev_seq_len`, and `gate` (`lse` uses `hq * 4`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_with_gate_batched(
        &self,
        stream: &CudaStream,
        batch: u32,
        mut q: u64,
        mut q_stride_bytes: u32,
        mut k: u64,
        mut v: u64,
        mut out: u64,
        mut out_stride_bytes: u32,
        mut lse: u64,
        mut dev_seq_len: u64,
        mut devlen_stride_bytes: u32,
        mut num_splits: u32,
        mut scale: f32,
        gate: Option<(u64, u32)>,
    ) -> Result<(), RuntimeError> {
        if self.gated != gate.is_some() {
            return Err(RuntimeError::InvalidArg(
                "merge kernel and gate argument disagree",
            ));
        }
        let Some((ref s1, ref mg, ref work_buf, max_batch)) = self.batched else {
            return Err(RuntimeError::InvalidArg(
                "runner was not constructed with batched support",
            ));
        };
        let r = &self.inner;
        if !(1..=max_batch).contains(&batch) || !(1..=r.splits).contains(&num_splits) {
            return Err(RuntimeError::InvalidArg(
                "batch or split count out of workspace bounds",
            ));
        }
        let mut o = work_buf.device_ptr();
        let mut m = o + 1024;
        let mut l = m + 4;
        let (mut hq, mut hkv, mut capacity) = (r.hq, self.hkv, r.seq_len);
        let mut s1_args = [
            arg(&mut q),
            arg(&mut k),
            arg(&mut v),
            arg(&mut m),
            arg(&mut l),
            arg(&mut o),
            arg(&mut dev_seq_len),
            arg(&mut hq),
            arg(&mut hkv),
            arg(&mut capacity),
            arg(&mut num_splits),
            arg(&mut scale),
            arg(&mut q_stride_bytes),
            arg(&mut devlen_stride_bytes),
        ];
        unsafe {
            s1.launch(
                [r.hq, num_splits, batch],
                [32, 1, 1],
                0,
                stream.as_raw(),
                &mut s1_args,
            )?;
            let mut work = work_buf.device_ptr();
            if let Some((mut g_ptr, mut g_stride)) = gate {
                let mut mg_args = [
                    arg(&mut work),
                    arg(&mut out),
                    arg(&mut lse),
                    arg(&mut num_splits),
                    arg(&mut g_ptr),
                    arg(&mut hq),
                    arg(&mut out_stride_bytes),
                    arg(&mut g_stride),
                ];
                mg.launch([r.hq, 1, batch], [32, 1, 1], 0, stream.as_raw(), &mut mg_args)
            } else {
                let mut mg_args = [
                    arg(&mut work),
                    arg(&mut out),
                    arg(&mut lse),
                    arg(&mut num_splits),
                    arg(&mut hq),
                    arg(&mut out_stride_bytes),
                ];
                mg.launch([r.hq, 1, batch], [32, 1, 1], 0, stream.as_raw(), &mut mg_args)
            }
        }
    }
}

fn arg<T>(x: &mut T) -> *mut std::ffi::c_void {
    std::ptr::from_mut(x).cast()
}

/// Fixed-shape D=128 paged decoder. Owns both kernels and a compact FP32
/// partial-result workspace (528 bytes per query head per logical page).
pub struct PagedKvDecode {
    inner: SplitKvDecode,
    format: PagedKvFormat,
    hkv: u32,
}

#[test]
fn grouped_paged_fp16_rejects_half_aligned_k() -> Result<(), RuntimeError> {
    let driver = voltasass_runtime::CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let runner = PagedKvDecode::new(&ctx, 2, 1, 1, PagedKvFormat::Fp16)?;
    let stream = ctx.create_stream()?;
    let q = ctx.alloc(2 * 128 * 4)?;
    let kv = ctx.alloc(128 * 128 * 2 + 16)?;
    let mut table = ctx.alloc(4)?;
    table.copy_from(&[0u32])?;
    ctx.synchronize()?;
    let out = ctx.alloc(2 * 128 * 4)?;
    let lse = ctx.alloc(2 * 4)?;
    let result = unsafe {
        runner.launch(
            &stream,
            q.device_ptr(),
            kv.device_ptr() + 8,
            kv.device_ptr(),
            table.device_ptr(),
            0,
            0,
            out.device_ptr(),
            lse.device_ptr(),
            1.,
        )
    };
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidArg(
            "grouped paged K/V require 16-byte alignment"
        ))
    ));
    Ok(())
}

impl PagedKvDecode {
    /// Uses one split per logical page, at most 65535 pages per sequence.
    pub fn new(
        ctx: &CudaContext,
        hq: u32,
        hkv: u32,
        seq_len: u32,
        format: PagedKvFormat,
    ) -> Result<Self, RuntimeError> {
        let splits = seq_len.div_ceil(KV_PAGE_TOKENS).max(1);
        let group = if hkv > 0 { hq / hkv } else { 0 };
        let use_gqa4 = hkv > 0 && hq.is_multiple_of(hkv) && group >= 2;
        let (grid_x, block_x) = if use_gqa4 {
            (hkv * group.div_ceil(4), 128)
        } else {
            (hq, 32)
        };
        Ok(Self {
            inner: SplitKvDecode::prepare(
                ctx,
                hq,
                hkv,
                seq_len,
                splits,
                grid_x,
                block_x,
                128,
                false,
                || {
                    if use_gqa4 {
                        paged::stage1_gqa4(format)
                    } else {
                        paged::stage1(format)
                    }
                },
            )?,
            format,
            hkv,
        })
    }
    /// Enqueue paged stage 1 followed by deterministic FP32 merge on `stream`.
    /// # Safety
    /// Use same-context pointers, valid through completion. `q,out` are
    /// 16-byte-aligned FP32 `[hq,128]`, `lse` is FP32 `[hq]`. Each logical
    /// page has a valid `u32` entry indexing both physical `[pages,hkv,128,128]`
    /// arrays. Grouped launches require 16-byte K/V alignment and 4-byte
    /// INT8 scale alignment. Single-head groups require 8-byte FP16 or 4-byte
    /// INT8 K/V alignment and 2-byte scales. Scales are FP16 `[pages,hkv,128,2]`;
    /// pass zero for the unused FP16-path scale pointers. All inputs may be
    /// null for S=0. Outputs must be disjoint from each other and all inputs.
    /// Keep the runner live and serialize its workspace uses across streams.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut table: u64,
        mut k_scales: u64,
        mut v_scales: u64,
        out: u64,
        lse: u64,
        mut scale: f32,
    ) -> Result<(), RuntimeError> {
        let r = &self.inner;
        let mut work = r.work.device_ptr();
        if r.seq_len != 0 && r.group >= 2 {
            if (k | v) & 15 != 0 {
                return Err(RuntimeError::InvalidArg(
                    "grouped paged K/V require 16-byte alignment",
                ));
            }
            if self.format == PagedKvFormat::Int8G64 && (k_scales | v_scales) & 3 != 0 {
                return Err(RuntimeError::InvalidArg(
                    "grouped paged scales require 4-byte alignment",
                ));
            }
        }
        let (mut group, mut hkv, mut splits) = (r.group, self.hkv, r.splits);
        let mut tail = r.seq_len - (splits - 1) * KV_PAGE_TOKENS;
        let inputs = [arg(&mut q), arg(&mut k), arg(&mut v), arg(&mut table)];
        let shape = [
            arg(&mut work),
            arg(&mut group),
            arg(&mut hkv),
            arg(&mut splits),
            arg(&mut tail),
            arg(&mut scale),
        ];
        let mut args = [std::ptr::null_mut(); 12];
        args[..4].copy_from_slice(&inputs);
        let n = if self.format == PagedKvFormat::Int8G64 {
            args[4..6].copy_from_slice(&[arg(&mut k_scales), arg(&mut v_scales)]);
            6
        } else {
            4
        };
        args[n..n + 6].copy_from_slice(&shape);
        unsafe { r.enqueue(stream, r.splits, out, lse, None, &mut args[..n + 6]) }
    }
}

#[cfg(test)]
mod regression {
    use super::*;

    #[test]
    fn empty_device_prefix_bypasses_workspace_load() {
        let (_, image) = build_gqa_decode_splitkv_merge_devpos_f32_cubin();
        let offset = |ins: Instruction| image.windows(8).position(|w| w == ins.lo.to_le_bytes()).unwrap();
        let guard = offset(isetp_u32(0, Compare::Eq, 3, RZ)) + 16;
        let first_load = offset(ldg(30, 20, Width::B32, Scope::Sys));
        let init = offset(mov(27, RZ));
        assert!(guard < first_load && first_load < init);
        let branch = bra((init - guard - 16) as i64).pred(0, false).with_stall(0);
        assert_eq!(image[guard..guard + 16], branch.bytes());
        assert_eq!(image[guard - 16..guard], isetp_u32(0, Compare::Eq, 3, RZ).with_stall(12).bytes());
        assert!(offset(mov32i(8, f32::NEG_INFINITY.to_bits())) < guard);
        for reg in 44..48 {
            assert!(offset(mov(reg, RZ)) >= init);
        }
        let all_empty = offset(isetp_u32(0, Compare::Eq, 26, 8)) + 16;
        let output = offset(stg(22, 44, Width::B128, Scope::Sys));
        let store_empty = bra((output - all_empty - 16) as i64).pred(0, false).with_stall(0);
        assert_eq!(image[all_empty..all_empty + 16], store_empty.bytes());
        assert!(offset(stg(24, 26, Width::B32, Scope::Sys).pred(1, false)) > output);
    }
}
