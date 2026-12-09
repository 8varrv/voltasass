//! Multi-token causal GQA verification attention kernels (`start_pos >= 0`)
//! for speculative decoding and MTP batch verification.
//!
//! Each kernel computes `M` query tokens against a KV cache containing
//! `0..start_pos` prefix tokens plus `start_pos..start_pos + M` newly appended
//! tokens in a single launch. Query `q_idx in 0..M` attends causally to keys
//! `0..=start_pos + q_idx`.
use super::*;
use paged::{compute_paged_token, ldg_u16, page_head};
use splitkv::{load_args, manifest};

/// Multi-token causal GQA verification attention over contiguous FP32 KV.
///
/// Launch with grid `(hq, m, 1)`, block `(32, 1, 1)` (one warp per `(head, q_idx)`).
/// ABI: five device pointers `q, k, v, out, lse`, six u32s
/// `hq, hkv, m, start_pos, kv_stride, head_dim`, then f32 `scale`.
///
/// Tensor layouts (all head-major):
/// - `q`, `out`: FP32 `[hq, m, head_dim]` (8B aligned for D=64, 16B for D=128)
/// - `lse`: FP32 `[hq, m]` (4B aligned)
/// - `k`, `v`: FP32 `[hkv, kv_stride, head_dim]` (`kv_stride >= start_pos + m`)
///
/// `hq` must be a positive multiple of `hkv > 0`; `head_dim` must be 64 or 128; `m >= 1`.
pub fn build_gqa_verify_attn_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build_gqa_verify_attn_f32_impl(false)
}

/// Device-position variant of [`build_gqa_verify_attn_f32_cubin`] for CUDA Graph capture.
/// Takes an extra trailing `dev_ctx_len: *const u32` pointer and computes
/// `effective_start_pos = *dev_ctx_len + start_pos`.
pub fn build_gqa_verify_attn_f32_devpos_cubin() -> (KernelManifest, Vec<u8>) {
    build_gqa_verify_attn_f32_impl(true)
}

fn build_gqa_verify_attn_f32_impl(devpos: bool) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let mut params = vec![
        P::ptr("q"),
        P::ptr("k"),
        P::ptr("v"),
        P::ptr("out"),
        P::ptr("lse"),
        P::u32("hq"),
        P::u32("hkv"),
        P::u32("m"),
        P::u32("start_pos"),
        P::u32("kv_stride"),
        P::u32("head_dim"),
        P::f32("scale"),
    ];
    if devpos {
        params.push(P::ptr("dev_ctx_len"));
    }
    let m = manifest(
        if devpos {
            "gqa_verify_attn_f32_devpos"
        } else {
            "gqa_verify_attn_f32"
        },
        params,
        62,
    );
    let mut c = Code::default();
    if devpos {
        load_args(&mut c, &m, &[16, 18, 20, 22, 24, 3, 4, 29, 5, 28, 6, 7, 14]);
        c.result(ldg(32, 14, Width::B32, Scope::Sys));
        c.op(iadd3(5, 5, 32, RZ));
    } else {
        load_args(&mut c, &m, &[16, 18, 20, 22, 24, 3, 4, 29, 5, 28, 6, 7]);
    }
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // head
    let mut y = s2r(1, Special::CtaidX);
    y.hi += 1 << 8; // SR_CTAID.Y = q_idx
    c.result(y);

    // group = hq / hkv -> R8; kv_head = head / group -> R10
    c.op(mov(8, RZ));
    c.op(mov(9, RZ));
    let group = c.0.len();
    c.op(iadd_imm(8, 8, 1));
    c.op(iadd3(9, 9, 4, RZ));
    c.op(isetp_u32(0, Compare::Lt, 9, 3));
    c.back(group);
    c.op(mov(10, RZ));
    c.op(mov(11, RZ));
    let scan = c.0.len();
    c.op(iadd3(11, 11, 8, RZ));
    c.op(isetp_u32(0, Compare::Le, 11, 2));
    c.op(nop());
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);

    // R14:15 = kv_head * kv_stride (64-bit KV row base)
    c.op(imad_wide(14, 10, 28, RZ));
    // R2 = flat_q = head * m + q_idx (indexes q, out, lse)
    c.op(imad(2, 2, 29, 1));
    // R5 = causal key length = start_pos + q_idx + 1
    c.op(iadd3(5, 5, 1, RZ));
    c.op(iadd_imm(5, 5, 1));
    c.op(mov32i(13, 1));
    c.op(mov32i(12, 4));
    c.op(imad_wide(24, 2, 12, 24));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // lane 0 writes LSE
    c.op(mov32i(9, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 9));
    let dispatch = c.0.len();
    c.op(nop());
    head(&mut c, 2, Width::B64);
    c.branch_at(dispatch, c.0.len(), 0);
    head(&mut c, 4, Width::B128);
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Multi-token causal GQA verification attention over paged FP16 KV (D=128).
///
/// Launch with grid `(hq, m, 1)`, block `(32, 1, 1)`.
/// ABI: `(q, k_pages, v_pages, page_table, out, lse, group, hkv, m, start_pos, scale)`.
/// `q`, `out`: FP32 `[hq, m, 128]`; `lse`: FP32 `[hq, m]`;
/// `k_pages`, `v_pages`: FP16 `[pages, hkv, 128, 128]`; `page_table`: u32 `[num_pages]`.
pub fn build_gqa_verify_paged_fp16_cubin() -> (KernelManifest, Vec<u8>) {
    build_verify_paged(PagedKvFormat::Fp16)
}

/// Multi-token causal GQA verification attention over paged INT8-G64 KV (D=128).
///
/// Launch with grid `(hq, m, 1)`, block `(32, 1, 1)`.
/// ABI: `(q, k_pages, v_pages, page_table, k_scales, v_scales, out, lse, group, hkv, m, start_pos, scale)`.
/// `k_pages`, `v_pages`: INT8 `[pages, hkv, 128, 128]`; `k_scales`, `v_scales`: FP16 `[pages, hkv, 128, 2]`.
pub fn build_gqa_verify_paged_int8_cubin() -> (KernelManifest, Vec<u8>) {
    build_verify_paged(PagedKvFormat::Int8G64)
}

fn build_verify_paged(format: PagedKvFormat) -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let int8 = format == PagedKvFormat::Int8G64;
    let mut params = vec![
        P::ptr("q"),
        P::ptr("k_pages"),
        P::ptr("v_pages"),
        P::ptr("page_table"),
    ];
    let mut regs = vec![16, 66, 68, 70];
    if int8 {
        params.extend([P::ptr("k_scales"), P::ptr("v_scales")]);
        regs.extend([72, 74]);
    }
    params.extend([
        P::ptr("out"),
        P::ptr("lse"),
        P::u32("group"),
        P::u32("hkv"),
        P::u32("m"),
        P::u32("start_pos"),
        P::f32("scale"),
    ]);
    regs.extend([22, 24, 3, 4, 11, 5, 7]);

    let name = if int8 {
        "gqa_verify_paged_int8"
    } else {
        "gqa_verify_paged_fp16"
    };
    let m = manifest(name, params, if int8 { 78 } else { 74 });
    let mut c = Code::default();
    load_args(&mut c, &m, &regs);

    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // head
    let mut y = s2r(1, Special::CtaidX);
    y.hi += 1 << 8; // SR_CTAID.Y = q_idx
    c.result(y);

    // kv_head = head / group -> R10
    c.op(mov(10, RZ));
    c.op(mov(14, 3));
    let scan = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 14, 2));
    c.op(nop());
    c.op(iadd3(14, 14, 3, RZ).pred(0, false));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);

    // flat_q = head * m + q_idx -> R2
    c.op(imad(2, 2, 11, 1));
    c.op(mov32i(12, 512));
    c.op(mov32i(6, 16));
    c.op(imad_wide(16, 2, 12, 16));
    c.op(imad_wide(16, 0, 6, 16));
    c.op(imad_wide(22, 2, 12, 22));
    c.op(imad_wide(22, 0, 6, 22));
    c.op(mov32i(8, 4));
    c.op(imad_wide(24, 2, 8, 24));

    // Load Q[head, q_idx, lane*4..+4] into R32..35
    c.result(ldg(32, 16, Width::B128, Scope::Sys));

    // total_pos = start_pos + q_idx -> R5 (>= 0)
    // num_pages = (total_pos + 128) >> 7 -> R9 (>= 1)
    // tail = (total_pos & 127) + 1 -> R29 (1..=128)
    c.op(iadd3(5, 5, 1, RZ));
    c.op(iadd_imm(9, 5, KV_PAGE_TOKENS as i32));
    c.op(mov32i(13, 7));
    c.op(shf_r_hi(9, RZ, 13, 9));
    c.op(mov32i(13, KV_PAGE_TOKENS - 1));
    c.op(lop3(29, 5, 13, RZ, 0xc0));
    c.op(iadd_imm(29, 29, 1));

    let elem_bytes = if int8 { 1 } else { 2 };
    c.op(mov32i(13, 1));
    c.op(mov32i(8, 4));
    c.op(mov32i(12, 128 * elem_bytes));
    c.op(mov32i(6, 4 * elem_bytes));
    c.op(mov32i(28, std::f32::consts::LOG2_E.to_bits()));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // P1 = lane == 0
    if int8 {
        c.op(mov32i(11, 16));
        c.op(mov(51, RZ));
        c.op(isetp_u32(0, Compare::Ge, 0, 11));
        c.op(nop());
        c.op(mov32i(51, 2).pred(0, false));
    }

    // Initialize online softmax state
    c.alu(mov32i(26, f32::NEG_INFINITY.to_bits()), 1); // running max
    c.alu(mov(27, RZ), 1); // normalizer
    for j in 0..4 {
        c.alu(mov(44 + j, RZ), 1);
    }
    c.op(mov(3, RZ)); // R3 = page_idx = 0

    let width = if int8 { Width::B32 } else { Width::B64 };
    let (kb, vb) = if int8 { (62, 63) } else { (56, 58) };
    let issue_loads =
        |c: &mut Code, k_dst: u8, v_dst: u8, ks_dst: u8, vs_dst: u8, k_sb: u8, v_sb: u8, pred: bool| {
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

    // Outer loop over logical pages 0..num_pages
    let page_loop = c.0.len();
    c.result(ldg(11, 70, Width::B32, Scope::Sys)); // phys_page = *page_table_cur
    c.op(imad_wide(70, 13, 8, 70)); // page_table_cur += 4
    c.op(imad_wide(14, 11, 4, RZ)); // R14:15 = phys_page * hkv (64-bit)
    c.op(mov(18, 66));
    c.op(mov(19, 67));
    c.op(mov(20, 68));
    c.op(mov(21, 69));
    c.op(mov32i(11, 128 * 128 * elem_bytes));
    for ptr in [18, 20] {
        page_head(&mut c, ptr);
        c.op(imad_wide(ptr, 0, 6, ptr));
    }
    if int8 {
        c.op(mov(56, 72));
        c.op(mov(57, 73));
        c.op(mov(58, 74));
        c.op(mov(59, 75));
        c.op(mov32i(11, 128 * 4));
        for ptr in [56, 58] {
            page_head(&mut c, ptr);
            c.op(imad_wide(ptr, 51, 13, ptr));
        }
    }
    c.op(iadd_imm(3, 3, 1)); // page_idx += 1
    c.op(isetp_u32(3, Compare::Lt, 3, 9)); // P3 = has more pages after this one
    c.op(nop());
    c.op(mov32i(5, KV_PAGE_TOKENS).pred(3, false));
    c.op(mov(5, 29).pred(3, true));

    // Inner double-buffered token loop over R5 tokens (R5 >= 1 guaranteed)
    issue_loads(&mut c, 52, 54, 60, 61, 0, 1, false);
    let token_loop = c.0.len();

    // Phase A
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    advance_ptrs(&mut c);
    issue_loads(&mut c, kb, vb, 64, 65, 2, 3, true);
    compute_paged_token(&mut c, int8, 52, 54, 60, 61, 0, 1);
    let exit_a = c.0.len();
    c.alu(nop(), 1); // patched to @!P2 BRA page_done

    // Phase B
    c.alu(iadd_imm(5, 5, -1), 6);
    c.alu(isetp_u32(2, Compare::Ne, 5, RZ), 6);
    advance_ptrs(&mut c);
    issue_loads(&mut c, 52, 54, 60, 61, 0, 1, true);
    compute_paged_token(&mut c, int8, kb, vb, 64, 65, 2, 3);
    c.back_pred(token_loop, 2);

    c.branch_at_neg(exit_a, c.0.len(), 2);
    c.back_pred(page_loop, 3);

    // Epilogue: normalize O and compute LSE = m + log2(l) * ln(2)
    c.result(mufu(31, 27, Mufu::Rcp));
    for j in 0..4 {
        c.op(fmul(44 + j, 44 + j, 31));
    }
    c.result(sm70::lg2(27, 27));
    c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
    c.op(ffma(26, 27, 31, 26));
    c.store(stg(22, 44, Width::B128, Scope::Sys));
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());

    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_cuobjdump(m: &KernelManifest, bytes: &[u8]) {
        use std::{fs, process::Command};
        let path = std::env::temp_dir().join(format!("{}-{}.cubin", m.name, std::process::id()));
        fs::write(&path, bytes).unwrap();
        let out = Command::new("cuobjdump")
            .args(["-elf", "-sass"])
            .arg(&path)
            .output()
            .unwrap();
        fs::remove_file(path).unwrap();
        let asm = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && out.stderr.is_empty() && !asm.to_lowercase().contains("error"),
            "{}:\n{asm}\n{}",
            m.name,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(asm.contains("LDG.E") && asm.contains("STG.E"));
    }

    #[test]
    fn cuobjdump_verify_and_devpos_kernels() {
        for (m, bytes) in [
            build_gqa_verify_attn_f32_cubin(),
            build_gqa_verify_attn_f32_devpos_cubin(),
            build_gqa_verify_paged_fp16_cubin(),
            build_gqa_verify_paged_int8_cubin(),
            build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin(),
            build_gqa_decode_paged_int8_gqa4_devpos_stage1_cubin(),
            build_gqa_decode_splitkv_merge_devpos_f32_cubin(),
        ] {
            check_cuobjdump(&m, &bytes);
        }
    }
}
