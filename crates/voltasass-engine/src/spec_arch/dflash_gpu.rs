//! Native SM70 SASS GPU-resident DFlash 2 & EAGLE-3.1 speculative drafters for Volta (V100).
//!
//! All linear projections (`fc`, `qkv`, `o`, `gate_up`, `down`, `lm_head`) are quantized
//! into Q4S-G128 QPN (`quantize_q4s_qpn` / `quantize_paired_gate_up`) and kept resident in
//! V100 VRAM. Forward passes execute end-to-end on GPU via native SM70 SASS kernels:
//! - Linear projections use K32 HMMA.884 or N16/W4 GEMV, with matching single-vector reduction order.
//! - Paired Gate-Up MLP: `W4A16 QPN Paired SwiGLU N16` (`M == 1`) / `HMMA.884` + `swiglu_f32` (`M > 1`)
//! - Normalization: `rmsnorm_f32` and fused `residual_add_rmsnorm_f32`
//! - Rotary positional embeddings: `rope_f32` and `rope_f32_batch`
//! - Bidirectional block attention (DFlash 2), causal GQA decode attention (EAGLE-3.1),
//!   and DFlash 2 depthwise 1D convolution + SiLU residual: native SM70 SASS micro-kernels.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;

use voltasass_core::{ControlCode, KernelManifest, KernelParam as P};
use voltasass_engine::spec_arch::dflash::{
    DFlashConfig, DFlashDrafter, DFlashForwardOutput, DFlashLayer, DFlashVariant,
};
use voltasass_engine::spec_arch::eagle3::Eagle3Config;
use voltasass_kernels_gemm::{
    build_w4a16_qpn_k32_hmma_cubin, build_w4a16_qpn_k32_paired_swiglu_cubin,
    build_w4a16_qpn_k32_subtile_cubin, w4a16_qpn_paired_swiglu_n16_launch_config,
};
use voltasass_kernels_ops::{
    NORM_THREADS, build_residual_add_rmsnorm_f32_cubin, build_rmsnorm_f32_cubin,
    build_rope_f32_batch_cubin, build_rope_f32_cubin, build_swiglu_f32_cubin,
};
use voltasass_pack::{Vpack, dequantize_q4s_to_f32, quantize_paired_gate_up, quantize_q4s_qpn};
use voltasass_runtime::{
    CudaContext, CudaFunction, CudaStream, CudaTimer, DeviceBuffer, GraphBucketCache,
    GraphBucketKey, PinnedUpload, RuntimeError,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

// =============================================================================
// Minimal conservative SM70 SASS builder for device-side helper micro-kernels
// =============================================================================

struct SassCode(Vec<Instruction>);

impl SassCode {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn issue(&mut self, i: Instruction, ctrl: ControlCode) {
        self.0.push(i.control(ctrl).unwrap());
    }

    fn op(&mut self, i: Instruction) {
        // Predicate-to-branch and predicate-to-memory dependencies need a
        // longer producer delay than address arithmetic or FP32 operations.
        let stall = if i.lo & 0xfff == 0x20c { 15 } else { 12 };
        self.issue(i, ControlCode::with_stall(stall));
    }

    fn result(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                write_sb: 0,
                ..ControlCode::with_stall(2)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 1,
                ..ControlCode::with_stall(2)
            },
        );
    }

    fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(2)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 2,
                ..ControlCode::with_stall(2)
            },
        );
    }

    fn params(&mut self, m: &KernelManifest, regs: &[u8]) {
        for ((off, size), &r) in voltasass_core::layout_kernel_params(&m.params)
            .0
            .into_iter()
            .zip(regs)
        {
            let off = (voltasass_core::sm70_hw::PARAM_CBANK_BASE + off) as u16;
            self.op(mov_cbank(r, off));
            if size == 8 {
                self.op(mov_cbank(r + 1, off + 4));
            }
        }
    }

    fn pos(&self) -> usize {
        self.0.len()
    }

    fn placeholder(&mut self) -> usize {
        let p = self.pos();
        self.op(nop());
        p
    }

    fn patch_bra(&mut self, from: usize, to: usize, pred: u8, neg: bool) {
        let delta = (to as i64 - from as i64 - 1) * 16;
        self.0[from] = bra(delta)
            .pred(pred, neg)
            .control(ControlCode::with_stall(12))
            .unwrap();
    }

    fn finish(mut self, m: KernelManifest) -> (KernelManifest, Vec<u8>) {
        self.op(exit());
        let bytes = emit_cubin(&m, &self.0);
        (m, bytes)
    }
}

fn helper_manifest(
    name: &str,
    params: Vec<P>,
    reg_count: u32,
    max_threads_per_block: u32,
) -> KernelManifest {
    KernelManifest {
        name: name.into(),
        params,
        reg_count,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block,
    }
}

/// `F2F.F16.F32 Rd, Rb` (IEEE round-to-nearest-even).
fn cvt_f32_to_f16(d: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7304 | (u64::from(d) << 16) | (u64::from(b) << 32),
        hi: 0x200800,
    }
}

/// `STG.E.U16 [Rptr], Rval` (narrow 16-bit global store).
fn stg_u16(ptr_reg: u8, val_reg: u8) -> Instruction {
    let mut i = stg(ptr_reg, val_reg, Width::B32, Scope::Sys);
    i.hi = (i.hi & !(7 << 9)) | (2 << 9);
    i
}

/// Convert row-major FP32 `[M, K]` to zero-padded FP16 `[M, pk]` for HMMA.884.
/// Grid: `[pk.div_ceil(128), M, 1]`, Block: `[128, 1, 1]`.
fn build_f32_to_f16_pad_cubin() -> (KernelManifest, Vec<u8>) {
    let m = helper_manifest(
        "dflash_f32_to_f16_pad",
        vec![P::ptr("src"), P::ptr("dst"), P::u32("k"), P::u32("pk")],
        24,
        128,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 15]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0)); // R0 = col
    c.op(isetp_u32(0, Compare::Ge, 0, 15));
    c.op(exit().pred(0, false));

    c.op(imad(6, 2, 15, 0)); // dst_idx = row * pk + col
    c.op(mov32i(5, 2));
    c.op(imad_wide(12, 6, 5, 12)); // dst_ptr

    c.op(imad(7, 2, 14, 0)); // src_idx = row * k + col
    c.op(mov32i(4, 4));
    c.op(imad_wide(10, 7, 4, 10)); // src_ptr
    c.op(mov(8, RZ));
    c.op(isetp_u32(0, Compare::Lt, 0, 14));
    c.result(ldg(8, 10, Width::B32, Scope::Sys).pred(0, false));
    c.result(cvt_f32_to_f16(8, 8));
    c.store(stg_u16(12, 8));
    c.finish(m)
}

/// Deinterleave HMMA paired output `[M, 2 * inter]` into contiguous `gate[M, inter]` and `up[M, inter]`.
/// Grid: `[inter.div_ceil(128), M, 1]`, Block: `[128, 1, 1]`.
fn build_deinterleave_gate_up_cubin() -> (KernelManifest, Vec<u8>) {
    let m = helper_manifest(
        "dflash_deinterleave_gate_up",
        vec![P::ptr("src"), P::ptr("gate"), P::ptr("up"), P::u32("inter")],
        24,
        128,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 16]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0)); // R0 = col
    c.op(isetp_u32(0, Compare::Ge, 0, 16));
    c.op(exit().pred(0, false));

    c.op(imad(6, 2, 16, 0)); // idx = row * inter + col
    c.op(mov32i(4, 4));
    c.op(mov32i(5, 8));
    c.op(imad_wide(12, 6, 4, 12)); // gate_ptr
    c.op(imad_wide(14, 6, 4, 14)); // up_ptr
    c.op(imad_wide(10, 6, 5, 10)); // src_ptr (8-byte aligned)
    c.result(ldg(8, 10, Width::B64, Scope::Sys));
    c.store(stg(12, 8, Width::B32, Scope::Sys));
    c.store(stg(14, 9, Width::B32, Scope::Sys));
    c.finish(m)
}

/// Gather `[last_token, mask_token, ..., mask_token]` embeddings into `out_x[B, H]`.
/// Grid: `[H.div_ceil(128), B, 1]`, Block: `[128, 1, 1]`.
fn build_dflash_embed_block_cubin() -> (KernelManifest, Vec<u8>) {
    let m = helper_manifest(
        "dflash_embed_block",
        vec![
            P::ptr("embed"),
            P::ptr("out_x"),
            P::u32("last_tok"),
            P::u32("mask_tok"),
            P::u32("h"),
        ],
        24,
        128,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 15, 16]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0)); // col
    c.op(isetp_u32(0, Compare::Ge, 0, 16));
    c.op(exit().pred(0, false));

    c.op(isetp_u32(0, Compare::Eq, 2, RZ));
    c.op(sel(7, 14, 15, 0, false)); // tok = row == 0 ? last_tok : mask_tok
    c.op(mov32i(4, 4));
    c.op(imad(17, 16, 4, RZ)); // h * 4 bytes
    c.op(imad_wide(10, 7, 17, 10)); // embed + tok * h * 4
    c.op(imad_wide(10, 0, 4, 10)); // + col * 4
    c.op(imad(6, 2, 16, 0)); // row * h + col
    c.op(imad_wide(12, 6, 4, 12));
    c.result(ldg(8, 10, Width::B32, Scope::Sys));
    c.store(stg(12, 8, Width::B32, Scope::Sys));
    c.finish(m)
}

/// Strided FP32 copy: `dst[dst_off + row * dst_stride + col] = src[src_off + row * src_stride + col]`.
/// Grid: `[width.div_ceil(128), rows, 1]`, Block: `[128, 1, 1]`.
fn build_strided_copy_f32_cubin(vector: bool) -> (KernelManifest, Vec<u8>) {
    let m = helper_manifest(
        if vector {
            "dflash_strided_copy_f32x4"
        } else {
            "dflash_strided_copy_f32"
        },
        vec![
            P::ptr("src"),
            P::ptr("dst"),
            P::u32("width"),
            P::u32("src_stride"),
            P::u32("src_off"),
            P::u32("dst_stride"),
            P::u32("dst_off"),
        ],
        24,
        128,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 15, 16, 17, 18]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY));
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0)); // col
    c.op(isetp_u32(0, Compare::Ge, 0, 14));
    c.op(exit().pred(0, false));

    c.op(mov32i(4, if vector { 16 } else { 4 }));
    c.op(imad(6, 2, 15, 16));
    c.op(iadd3(6, 6, 0, RZ));
    c.op(imad_wide(10, 6, 4, 10));
    c.op(imad(7, 2, 17, 18));
    c.op(iadd3(7, 7, 0, RZ));
    c.op(imad_wide(12, 7, 4, 12));
    c.result(ldg_hint(
        4,
        10,
        if vector { Width::B128 } else { Width::B32 },
        Scope::Sys,
        0,
        CacheHint::Constant,
    ));
    c.store(stg(
        12,
        4,
        if vector { Width::B128 } else { Width::B32 },
        Scope::Sys,
    ));
    c.finish(m)
}

/// DFlash 2 depthwise 1D convolution across adjacent block positions + SiLU + in-place residual add.
/// Grid: `[H.div_ceil(128), B, 1]`, Block: `[128, 1, 1]`.
fn build_depthwise_conv1d_silu_res_f32_cubin(vector: bool) -> (KernelManifest, Vec<u8>) {
    let lanes = if vector { 4 } else { 1 };
    let width = if vector { Width::B128 } else { Width::B32 };
    let m = helper_manifest(
        if vector {
            "dflash_depthwise_conv1d_silu_res_f32x4"
        } else {
            "dflash_depthwise_conv1d_silu_res_f32"
        },
        vec![
            P::ptr("conv_norm"),
            P::ptr("weight"),
            P::ptr("bias"),
            P::ptr("x_inout"),
            P::u32("b"),
            P::u32("h"),
            P::u32("k_size"),
        ],
        50,
        128,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY)); // pos
    c.op(mov32i(4, 128));
    c.op(imad(0, 1, 4, 0)); // ch
    if vector {
        c.op(mov32i(4, 4));
        c.op(imad(0, 0, 4, RZ));
    }
    c.op(isetp_u32(0, Compare::Ge, 0, 19));
    c.op(exit().pred(0, false));

    c.op(mov32i(4, 4));
    c.op(imad_wide(22, 0, 4, 14));
    c.result(ldg(32, 22, width, Scope::Sys)); // acc = bias[ch]

    c.op(shf_r_u32_hi_imm(21, RZ, 1, 20)); // half = k_size >> 1
    c.op(iadd3(24, 18, 21, RZ)); // b_plus_half = b + half
    c.op(lop3(27, 21, RZ, RZ, 0x0f)); // ~half (~A in LOP3: A=0xF0 => ~A=0x0F)
    c.op(iadd_imm(27, 27, 1)); // neg_half = -half
    c.op(mov(25, RZ)); // tap = 0

    let loop_top = c.pos();
    c.op(iadd3(26, 2, 25, RZ)); // sum = pos + tap
    c.op(isetp_u32(0, Compare::Ge, 26, 21));
    let br_lo = c.placeholder();
    c.op(isetp_u32(1, Compare::Lt, 26, 24));
    let br_hi = c.placeholder();

    c.op(iadd3(28, 26, 27, RZ)); // src_pos = sum - half
    c.op(imad(28, 28, 19, 0)); // src_pos * h + ch
    c.op(imad_wide(22, 28, 4, 10));
    c.op(imad(29, 25, 19, 0)); // tap-major coefficient row
    c.op(imad_wide(30, 29, 4, 12));
    c.result(ldg(36, 22, width, Scope::Sys));
    c.result(ldg(40, 30, width, Scope::Sys));
    for i in 0..lanes {
        c.op(ffma(32 + i, 36 + i, 40 + i, 32 + i));
    }

    let next_tap = c.pos();
    c.patch_bra(br_lo, next_tap, 0, true);
    c.patch_bra(br_hi, next_tap, 1, true);
    c.op(iadd_imm(25, 25, 1));
    c.op(isetp_u32(0, Compare::Lt, 25, 20));
    let br_back = c.placeholder();
    c.patch_bra(br_back, loop_top, 0, false);

    c.op(imad(6, 2, 19, 0));
    c.op(imad_wide(16, 6, 4, 16));
    c.result(ldg(44, 16, width, Scope::Sys));
    c.op(mov32i(5, 0x7fff_ffff));
    c.op(mov32i(7, (-std::f32::consts::LOG2_E).to_bits()));
    c.op(mov32i(9, 1.0f32.to_bits()));
    for i in 0..lanes {
        let acc = 32 + i;
        c.op(isetp_u32(0, Compare::Gt, acc, 5));
        c.op(lop3(6, acc, 5, RZ, 0xc0));
        c.op(fmul(6, 6, 7));
        c.result(mufu(6, 6, Mufu::Ex2));
        c.op(fmul(acc, acc, 6).pred(0, false));
        c.op(fadd(6, 6, 9));
        c.result(mufu(6, 6, Mufu::Rcp));
        c.op(fmul(acc, acc, 6));
        c.op(fadd(acc, acc, 44 + i));
    }
    c.store(stg(16, 32, width, Scope::Sys));
    c.finish(m)
}

/// Token-major bidirectional / GQA attention kernel (1 warp per `(head, q_pos)`).
/// Supports any `head_dim <= 128` with online FP32 softmax and zero shared memory.
/// Grid: `[heads_per_kv, num_queries, num_kv_heads]`, Block: `[32, 1, 1]`.
fn build_bidir_gqa_attn_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = helper_manifest(
        "dflash_bidir_gqa_attn_f32",
        vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("out"),
            P::u32("num_heads"),
            P::u32("num_kv_heads"),
            P::u32("kv_len"),
            P::u32("head_dim"),
            P::f32("inv_sqrt_hd"),
            P::u32("heads_per_kv"),
        ],
        58,
        32,
    );
    let mut c = SassCode::new();
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20, 21, 22, 23]);
    c.op(isetp_u32(4, Compare::Eq, 20, RZ));
    c.op(exit().pred(4, false));

    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX)); // qh
    c.result(s2r(2, Special::CtaidY)); // q_pos

    c.result(s2r(24, Special::CtaidZ)); // KV head
    c.op(imad(1, 24, 23, 1)); // global query head
    c.op(mov32i(4, 4));
    c.op(imad(3, 2, 18, 1)); // q_pos * num_heads + qh
    c.op(imad(3, 3, 21, RZ)); // * head_dim
    c.op(imad_wide(10, 3, 4, 10)); // q_row_ptr
    c.op(imad_wide(16, 3, 4, 16)); // out_row_ptr

    // Load Q[0..4] into R32..R35, zero Acc[0..4] in R36..R39, keep valid masks in P0..P3.
    for chunk in 0..4u8 {
        c.op(iadd_imm(5, 0, i32::from(chunk) * 32));
        c.op(isetp_u32(chunk, Compare::Lt, 5, 21));
        c.op(mov(32 + chunk, RZ));
        c.op(mov(36 + chunk, RZ));
        c.op(imad_wide(6, 5, 4, 10));
        c.result(ldg(32 + chunk, 6, Width::B32, Scope::Sys).pred(chunk, false));
    }

    c.op(mov32i(40, (-1.0e30f32).to_bits())); // m_val (finite sentinel avoids -inf - -inf)
    c.op(mov(41, RZ)); // l_val = 0.0
    c.op(mov32i(42, std::f32::consts::LOG2_E.to_bits()));
    for reg in 48..56 {
        c.op(mov(reg, RZ));
    } // inactive tail lanes
    c.op(mov(25, RZ)); // t = 0

    let kv_loop = c.pos();
    c.op(imad(26, 25, 19, 24)); // t * num_kv_heads + kvh
    c.op(imad(26, 26, 21, 0)); // row base plus lane
    c.op(imad_wide(28, 26, 4, 12)); // k_row_ptr
    c.op(imad_wide(30, 26, 4, 14)); // v_row_ptr

    // Preload independent K and V components while preserving each lane's
    // four FFMA operations and the original butterfly summation order.
    for (base, addr, barrier) in [(48, 28, 2), (52, 30, 3)] {
        for chunk in 0..4u8 {
            c.issue(
                ldg_off(
                    base + chunk,
                    addr,
                    Width::B32,
                    Scope::Sys,
                    i32::from(chunk) * 128,
                )
                .pred(chunk, false),
                ControlCode {
                    write_sb: barrier,
                    ..ControlCode::with_stall(1)
                },
            );
        }
    }
    c.issue(
        mov(43, RZ),
        ControlCode {
            wait_mask: 1 << 2,
            ..ControlCode::with_stall(6)
        },
    );
    for chunk in 0..4u8 {
        c.op(ffma(43, 32 + chunk, 48 + chunk, 43));
    }
    for delta in [16u8, 8, 4, 2, 1] {
        c.result(shfl_bfly(44, 43, delta));
        c.op(fadd(43, 43, 44));
    }
    c.op(fmul(43, 43, 22)); // s = dot * inv_sqrt_hd

    // Online softmax update
    c.op(fmnmx(44, 40, 43, true)); // m_new = max(m_val, s)
    c.op(fsub(45, 40, 44)); // m_val - m_new
    c.op(fmul(45, 45, 42));
    c.result(mufu(45, 45, Mufu::Ex2)); // alpha
    c.op(fsub(46, 43, 44)); // s - m_new
    c.op(fmul(46, 46, 42));
    c.result(mufu(46, 46, Mufu::Ex2)); // p
    c.op(ffma(41, 41, 45, 46)); // l_val = l_val * alpha + p
    c.op(mov(40, 44)); // m_val = m_new

    c.issue(
        nop(),
        ControlCode {
            wait_mask: 1 << 3,
            ..ControlCode::with_stall(1)
        },
    );
    for chunk in 0..4u8 {
        c.op(fmul(36 + chunk, 36 + chunk, 45));
        c.op(ffma(36 + chunk, 46, 52 + chunk, 36 + chunk));
    }

    c.op(iadd_imm(25, 25, 1));
    c.op(isetp_u32(4, Compare::Lt, 25, 20));
    let br_kv = c.placeholder();
    c.patch_bra(br_kv, kv_loop, 4, false);

    // Finalize out = Acc / l_val
    c.result(mufu(41, 41, Mufu::Rcp));
    for chunk in 0..4u8 {
        c.op(iadd_imm(5, 0, i32::from(chunk) * 32));
        c.op(imad_wide(6, 5, 4, 16));
        c.op(fmul(36 + chunk, 36 + chunk, 41));
        c.store(stg(6, 36 + chunk, Width::B32, Scope::Sys).pred(chunk, false));
    }
    c.finish(m)
}

// =============================================================================
// Shared SM70 SASS kernel bundle & GPU-resident Q4S-G128 QPN matrix wrapper
// =============================================================================

/// Specialize the N16/W4 template for K32 while retaining its tile-dependent
/// G128 rotation, accumulation order and epilogue. Each aligned pair of K16
/// panels occupies one 16-byte lane in the K32 payload.
fn build_ordered_k32_gemv() -> (KernelManifest, Vec<u8>) {
    let (mut manifest, image) = voltasass_kernels_gemm::build_w4a16_subtile_cubin(4, 2, false);
    // Read the sole executable section of the in-tree ELF64 emitter's image.
    let word = |at| u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
    let half = |at| u16::from_le_bytes(image[at..at + 2].try_into().unwrap()) as usize;
    let section = (0..half(60))
        .map(|i| word(40) as usize + i * half(58))
        .find(|&at| word(at + 8) & 4 != 0)
        .expect("executable SM70 section");
    let start = word(section + 24) as usize;
    let mut code: Vec<_> = (start..start + word(section + 32) as usize)
        .step_by(16)
        .map(|at| Instruction {
            lo: word(at),
            hi: word(at + 8),
        })
        .collect();
    let mut stride_sites = 0;
    let mut loads = [[0u8; 8]; 2];
    for inst in &mut code {
        let ctrl = inst.decode_control();
        let operands = (1 << 41) - 1;
        let lane_stride = imad(31, 23, 87, RZ);
        if inst.lo == lane_stride.lo && (inst.hi ^ lane_stride.hi) & operands == 0 {
            *inst = imad(31, 23, 27, RZ).control(ctrl).unwrap(); // R27 = 16 bytes per lane
            stride_sites += 1;
            continue;
        }
        if inst.lo & 0xfff != 0x381 || ((inst.lo >> 24) & 255) != 14 {
            continue;
        }
        let offset = (inst.lo >> 40) as usize;
        let panel = offset / 256;
        let dest = [32, 34, 72, 74, 76, 78, 44, 46][panel];
        let pred = ((inst.lo >> 12) & 15) as u8;
        let expected = ldg_hint(
            dest,
            14,
            Width::B64,
            Scope::Gpu,
            offset as i32,
            CacheHint::EvictFirst,
        )
        .pred(pred, false);
        assert_eq!(inst.lo, expected.lo);
        assert_eq!((inst.hi ^ expected.hi) & operands, 0);
        assert!(matches!(pred, 2 | 7) && offset % 256 == 0);
        loads[usize::from(pred == 2)][panel] += 1;

        // Delay a refill until both halves of the previous register pair
        // have been consumed. All vector loads retire on scoreboard zero,
        // which the template waits on before consuming the first panel.
        *inst = if panel % 2 == 0 {
            nop()
                .control(ControlCode {
                    write_sb: 7,
                    ..ctrl
                })
                .unwrap()
        } else {
            ldg_hint(
                dest - 2,
                14,
                Width::B128,
                Scope::Gpu,
                (offset - 256) as i32,
                CacheHint::EvictFirst,
            )
            .pred(pred, false)
            .control(ControlCode {
                write_sb: 0,
                ..ctrl
            })
            .unwrap()
        };
    }
    assert_eq!(
        (stride_sites, loads),
        (1, [[1; 8]; 2]),
        "N16 template changed"
    );
    manifest.name = "dflash_ordered_k32_gemv".into();
    let image = emit_cubin(&manifest, &code);
    (manifest, image)
}

struct SassKernelBundle {
    hmma_gemm: CudaFunction,
    ordered_gemv: CudaFunction,
    hmma_block: u32,
    gemv_n16_w4: CudaFunction,
    gemv_paired_swiglu_n16: CudaFunction,
    rmsnorm: CudaFunction,
    residual_add_rmsnorm: CudaFunction,
    rope_single: CudaFunction,
    rope_batch: CudaFunction,
    swiglu: CudaFunction,
    f32_to_f16_pad: CudaFunction,
    deinterleave_gate_up: CudaFunction,
    embed_block: CudaFunction,
    strided_copy: CudaFunction,
    strided_copy4: CudaFunction,
    depthwise_conv1d: CudaFunction,
    depthwise_conv4: CudaFunction,
    bidir_gqa_attn: CudaFunction,
}

impl SassKernelBundle {
    fn load(ctx: &CudaContext) -> Result<Self, String> {
        let load_fn = |(m, bin): (KernelManifest, Vec<u8>)| -> Result<(CudaFunction, u32), String> {
            let module = unsafe { ctx.load_trusted_cubin(&bin) }.map_err(|e| e.to_string())?;
            let func = module.get_function(&m.name).map_err(|e| e.to_string())?;
            Ok((func, m.max_threads_per_block))
        };

        let (hmma_gemm, hmma_block) = load_fn(build_w4a16_qpn_k32_hmma_cubin())?;
        let (gemv_n16_w4, _) = load_fn(build_w4a16_qpn_k32_subtile_cubin(
            4,
            2,
            voltasass_kernels_gemm::K32Output::Store,
        ))?;
        let (gemv_paired_swiglu_n16, _) = load_fn(build_w4a16_qpn_k32_paired_swiglu_cubin())?;
        let (rmsnorm, _) = load_fn(build_rmsnorm_f32_cubin())?;
        let (residual_add_rmsnorm, _) = load_fn(build_residual_add_rmsnorm_f32_cubin())?;
        let (rope_single, _) = load_fn(build_rope_f32_cubin())?;
        let (rope_batch, _) = load_fn(build_rope_f32_batch_cubin())?;
        let (swiglu, _) = load_fn(build_swiglu_f32_cubin())?;
        let (f32_to_f16_pad, _) = load_fn(build_f32_to_f16_pad_cubin())?;
        let (deinterleave_gate_up, _) = load_fn(build_deinterleave_gate_up_cubin())?;
        let (embed_block, _) = load_fn(build_dflash_embed_block_cubin())?;
        let (strided_copy, _) = load_fn(build_strided_copy_f32_cubin(false))?;
        let (strided_copy4, _) = load_fn(build_strided_copy_f32_cubin(true))?;
        let (depthwise_conv1d, _) = load_fn(build_depthwise_conv1d_silu_res_f32_cubin(false))?;
        let (depthwise_conv4, _) = load_fn(build_depthwise_conv1d_silu_res_f32_cubin(true))?;
        let (bidir_gqa_attn, _) = load_fn(build_bidir_gqa_attn_f32_cubin())?;

        Ok(Self {
            ordered_gemv: load_fn(build_ordered_k32_gemv())?.0,
            hmma_gemm,
            hmma_block,
            gemv_n16_w4,
            gemv_paired_swiglu_n16,
            rmsnorm,
            residual_add_rmsnorm,
            rope_single,
            rope_batch,
            swiglu,
            f32_to_f16_pad,
            deinterleave_gate_up,
            embed_block,
            strided_copy,
            strided_copy4,
            depthwise_conv1d,
            depthwise_conv4,
            bidir_gqa_attn,
        })
    }
}

/// GPU-resident Q4S-G128 QPN quantized weight matrix.
pub struct GpuQpnMatrix {
    pub n: u32,
    pub k: u32,
    pub pk: u32,
    pub code_bytes: u32,
    pub paired: bool,
    buf: DeviceBuffer,
}

impl GpuQpnMatrix {
    pub fn from_vpack(ctx: &CudaContext, vpack: &Vpack, paired: bool) -> Result<Self, String> {
        let repacked;
        let m = vpack.manifest();
        if m.group_size != 128 {
            return Err("draft projections require G128 scales".into());
        }
        let vpack = match (m.layout_id, paired) {
            (voltasass_pack::QPN_LAYOUT, false) | (voltasass_pack::PAIRED_LAYOUT, true) => {
                repacked = voltasass_pack::repack_k16_to_k32(vpack).map_err(str::to_owned)?;
                &repacked
            }
            (voltasass_pack::QPN_K32_LAYOUT, false) | (voltasass_pack::PAIRED_K32_LAYOUT, true) => {
                vpack
            }
            _ => return Err("projection layout and paired flag disagree".into()),
        };
        let m = vpack.manifest();
        let [n, k] = m.logical_shape;
        let pk = m.physical_shape[1];
        let mut buf = ctx
            .alloc(vpack.payload().len())
            .map_err(|e| e.to_string())?;
        buf.copy_from(vpack.payload()).map_err(|e| e.to_string())?;
        Ok(Self {
            n: u32::try_from(n).map_err(|_| "n exceeds u32")?,
            k: u32::try_from(k).map_err(|_| "k exceeds u32")?,
            pk: u32::try_from(pk).map_err(|_| "pk exceeds u32")?,
            code_bytes: u32::try_from(m.code_bytes).map_err(|_| "code_bytes exceeds u32")?,
            paired,
            buf,
        })
    }

    pub fn from_f32(ctx: &CudaContext, w: &[f32], n: usize, k: usize) -> Result<Self, String> {
        let vp = quantize_q4s_qpn(w, n, k, 128).map_err(|e| e.to_string())?;
        Self::from_vpack(ctx, &vp, false)
    }

    pub fn from_paired_gate_up(
        ctx: &CudaContext,
        gate: &[f32],
        up: &[f32],
        inter: usize,
        k: usize,
    ) -> Result<Self, String> {
        let vp = quantize_paired_gate_up(gate, up, inter, k, 128).map_err(|e| e.to_string())?;
        Self::from_vpack(ctx, &vp, true)
    }

    #[inline]
    pub fn device_ptr(&self) -> u64 {
        self.buf.device_ptr()
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.buf.size_bytes()
    }
}

fn upload_f32(ctx: &CudaContext, data: &[f32]) -> Result<DeviceBuffer, String> {
    let bytes = (data.len().max(1)) * 4;
    let mut buf = ctx.alloc(bytes).map_err(|e| e.to_string())?;
    if !data.is_empty() {
        buf.copy_from(data).map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

fn build_rope_tables(max_pos: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_table = vec![0.0f32; max_pos * half];
    let mut sin_table = vec![0.0f32; max_pos * half];
    for pos in 0..max_pos {
        for i in 0..half {
            let freq = 10_000.0f32.powf(-(2.0 * i as f32) / (head_dim as f32));
            let (s, c) = ((pos as f32) * freq).sin_cos();
            cos_table[pos * half + i] = c;
            sin_table[pos * half + i] = s;
        }
    }
    (cos_table, sin_table)
}

fn launch_rmsnorm(
    k: &SassKernelBundle,
    stream: &CudaStream,
    x_ptr: u64,
    gamma_ptr: u64,
    out_ptr: u64,
    rows: u32,
    hidden: u32,
    eps: f32,
) -> Result<(), RuntimeError> {
    let mut args = [
        ptr::from_ref(&x_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&gamma_ptr).cast_mut().cast(),
        ptr::from_ref(&out_ptr).cast_mut().cast(),
        ptr::from_ref(&rows).cast_mut().cast(),
        ptr::from_ref(&hidden).cast_mut().cast(),
        ptr::from_ref(&eps).cast_mut().cast(),
    ];
    unsafe {
        k.rmsnorm.launch(
            [rows, 1, 1],
            [NORM_THREADS, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_residual_add_rmsnorm(
    k: &SassKernelBundle,
    stream: &CudaStream,
    x_ptr: u64,
    res_ptr: u64,
    gamma_ptr: u64,
    sum_out_ptr: u64,
    norm_out_ptr: u64,
    rows: u32,
    hidden: u32,
    eps: f32,
) -> Result<(), RuntimeError> {
    let mut args = [
        ptr::from_ref(&x_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&res_ptr).cast_mut().cast(),
        ptr::from_ref(&gamma_ptr).cast_mut().cast(),
        ptr::from_ref(&sum_out_ptr).cast_mut().cast(),
        ptr::from_ref(&norm_out_ptr).cast_mut().cast(),
        ptr::from_ref(&rows).cast_mut().cast(),
        ptr::from_ref(&hidden).cast_mut().cast(),
        ptr::from_ref(&eps).cast_mut().cast(),
    ];
    unsafe {
        k.residual_add_rmsnorm.launch(
            [rows, 1, 1],
            [NORM_THREADS, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

fn launch_gemv_n16_w4(
    k: &SassKernelBundle,
    stream: &CudaStream,
    a_f32_ptr: u64,
    w: &GpuQpnMatrix,
    c_f32_ptr: u64,
) -> Result<(), RuntimeError> {
    let wp = w.device_ptr();
    let (n, k_dim, bytes, pk) = (w.n, w.k, w.code_bytes, w.pk);
    let mut args = [
        ptr::from_ref(&a_f32_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&c_f32_ptr).cast_mut().cast(),
        ptr::from_ref(&n).cast_mut().cast(),
        ptr::from_ref(&k_dim).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
    ];
    unsafe {
        // At lowbit(pk) == 1024 both kernels rotate the same eight G128 groups.
        let kernel = if w.pk.trailing_zeros() == 10 {
            &k.gemv_n16_w4
        } else {
            &k.ordered_gemv
        };
        kernel.launch(
            [n.div_ceil(32) * 2, 1, 1],
            [128, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

fn launch_paired_swiglu_n16(
    k: &SassKernelBundle,
    stream: &CudaStream,
    a_f32_ptr: u64,
    w: &GpuQpnMatrix,
    c_f32_ptr: u64,
) -> Result<(), RuntimeError> {
    let wp = w.device_ptr();
    let (n, k_dim, bytes, pk) = (w.n, w.k, w.code_bytes, w.pk);
    let cfg = w4a16_qpn_paired_swiglu_n16_launch_config(n);
    let mut args = [
        ptr::from_ref(&a_f32_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&c_f32_ptr).cast_mut().cast(),
        ptr::from_ref(&n).cast_mut().cast(),
        ptr::from_ref(&k_dim).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
    ];
    unsafe {
        k.gemv_paired_swiglu_n16
            .launch(cfg.grid, cfg.block, 0, stream.as_raw(), &mut args)
    }
}

fn launch_hmma_linear(
    k: &SassKernelBundle,
    stream: &CudaStream,
    a_f32_ptr: u64,
    a_f16_scratch_ptr: u64,
    w: &GpuQpnMatrix,
    c_f32_ptr: u64,
    m: u32,
) -> Result<(), RuntimeError> {
    if m == 1 && !w.paired && w.k == w.pk {
        return launch_gemv_n16_w4(k, stream, a_f32_ptr, w, c_f32_ptr);
    }
    let (k_dim, pk) = (w.k, w.pk);
    let mut cast_args = [
        ptr::from_ref(&a_f32_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&a_f16_scratch_ptr).cast_mut().cast(),
        ptr::from_ref(&k_dim).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
    ];
    unsafe {
        k.f32_to_f16_pad.launch(
            [pk.div_ceil(128), m, 1],
            [128, 1, 1],
            0,
            stream.as_raw(),
            &mut cast_args,
        )?;
    }
    let wp = w.device_ptr();
    let (n, bytes) = (w.n, w.code_bytes);
    let mut gemm_args = [
        ptr::from_ref(&a_f16_scratch_ptr)
            .cast_mut()
            .cast::<c_void>(),
        ptr::from_ref(&wp).cast_mut().cast(),
        ptr::from_ref(&c_f32_ptr).cast_mut().cast(),
        ptr::from_ref(&m).cast_mut().cast(),
        ptr::from_ref(&n).cast_mut().cast(),
        ptr::from_ref(&pk).cast_mut().cast(),
        ptr::from_ref(&bytes).cast_mut().cast(),
    ];
    unsafe {
        k.hmma_gemm.launch(
            [n.div_ceil(32), m.div_ceil(8), 1],
            [k.hmma_block, 1, 1],
            0,
            stream.as_raw(),
            &mut gemm_args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_strided_copy(
    k: &SassKernelBundle,
    stream: &CudaStream,
    src_ptr: u64,
    dst_ptr: u64,
    width: u32,
    rows: u32,
    src_stride: u32,
    src_off: u32,
    dst_stride: u32,
    dst_off: u32,
) -> Result<(), RuntimeError> {
    let aligned = (src_ptr | dst_ptr) % 16 == 0
        && (width | src_stride | src_off | dst_stride | dst_off) % 4 == 0;
    let (func, scale) = if aligned {
        (&k.strided_copy4, 4)
    } else {
        (&k.strided_copy, 1)
    };
    let (width, src_stride, src_off, dst_stride, dst_off) = (
        width / scale,
        src_stride / scale,
        src_off / scale,
        dst_stride / scale,
        dst_off / scale,
    );
    let mut args = [
        ptr::from_ref(&src_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&dst_ptr).cast_mut().cast(),
        ptr::from_ref(&width).cast_mut().cast(),
        ptr::from_ref(&src_stride).cast_mut().cast(),
        ptr::from_ref(&src_off).cast_mut().cast(),
        ptr::from_ref(&dst_stride).cast_mut().cast(),
        ptr::from_ref(&dst_off).cast_mut().cast(),
    ];
    unsafe {
        func.launch(
            [width.div_ceil(128), rows, 1],
            [128, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_rope_batch(
    k: &SassKernelBundle,
    stream: &CudaStream,
    x_ptr: u64,
    cos_ptr: u64,
    sin_ptr: u64,
    out_ptr: u64,
    start_pos: u32,
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
) -> Result<(), RuntimeError> {
    let mut args = [
        ptr::from_ref(&x_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&cos_ptr).cast_mut().cast(),
        ptr::from_ref(&sin_ptr).cast_mut().cast(),
        ptr::from_ref(&out_ptr).cast_mut().cast(),
        ptr::from_ref(&start_pos).cast_mut().cast(),
        ptr::from_ref(&num_tokens).cast_mut().cast(),
        ptr::from_ref(&num_heads).cast_mut().cast(),
        ptr::from_ref(&head_dim).cast_mut().cast(),
    ];
    unsafe {
        k.rope_batch.launch(
            [num_heads, num_tokens, 1],
            [64, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

fn launch_rope_single(
    k: &SassKernelBundle,
    stream: &CudaStream,
    x_ptr: u64,
    cos_row_ptr: u64,
    sin_row_ptr: u64,
    out_ptr: u64,
    num_heads: u32,
    head_dim: u32,
) -> Result<(), RuntimeError> {
    let mut args = [
        ptr::from_ref(&x_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&cos_row_ptr).cast_mut().cast(),
        ptr::from_ref(&sin_row_ptr).cast_mut().cast(),
        ptr::from_ref(&out_ptr).cast_mut().cast(),
        ptr::from_ref(&num_heads).cast_mut().cast(),
        ptr::from_ref(&head_dim).cast_mut().cast(),
    ];
    unsafe {
        k.rope_single
            .launch([num_heads, 1, 1], [64, 1, 1], 0, stream.as_raw(), &mut args)
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_bidir_gqa_attn(
    k: &SassKernelBundle,
    stream: &CudaStream,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    out_ptr: u64,
    num_queries: u32,
    num_heads: u32,
    num_kv_heads: u32,
    kv_len: u32,
    head_dim: u32,
) -> Result<(), RuntimeError> {
    let heads_per_kv = num_heads / num_kv_heads;
    let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
    let mut args = [
        ptr::from_ref(&q_ptr).cast_mut().cast::<c_void>(),
        ptr::from_ref(&k_ptr).cast_mut().cast(),
        ptr::from_ref(&v_ptr).cast_mut().cast(),
        ptr::from_ref(&out_ptr).cast_mut().cast(),
        ptr::from_ref(&num_heads).cast_mut().cast(),
        ptr::from_ref(&num_kv_heads).cast_mut().cast(),
        ptr::from_ref(&kv_len).cast_mut().cast(),
        ptr::from_ref(&head_dim).cast_mut().cast(),
        ptr::from_ref(&inv_sqrt_hd).cast_mut().cast(),
        ptr::from_ref(&heads_per_kv).cast_mut().cast(),
    ];
    unsafe {
        k.bidir_gqa_attn.launch(
            [heads_per_kv, num_queries, num_kv_heads],
            [32, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )
    }
}

// =============================================================================
// Part 1: GPU-Resident SM70 SASS DFlash 2 Drafter
// =============================================================================

struct GpuDepthwiseConv1d {
    norm: DeviceBuffer,
    weight: DeviceBuffer,
    bias: DeviceBuffer,
    kernel_size: u32,
}

struct GpuDFlashLayer {
    input_layernorm: DeviceBuffer,
    qkv_proj: GpuQpnMatrix,
    kv_proj: GpuQpnMatrix,
    o_proj: GpuQpnMatrix,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    local_conv: Option<GpuDepthwiseConv1d>,
    post_attention_layernorm: DeviceBuffer,
    gate_up_proj: GpuQpnMatrix,
    down_proj: GpuQpnMatrix,
}

// Each scratch allocation has its own Replay Graph cache.
struct ReplayGraphs {
    cache: RefCell<GraphBucketCache>,
    enabled: bool,
}

impl ReplayGraphs {
    fn new(ctx: &CudaContext) -> Self {
        Self {
            cache: RefCell::new(GraphBucketCache::new(ctx)),
            enabled: ctx.supports_graphs(),
        }
    }

    fn run(
        &self,
        stream: &CudaStream,
        stage: u32,
        rows: u32,
        enqueue: impl FnOnce(&CudaStream) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        if !self.enabled {
            return enqueue(stream);
        }
        let key = GraphBucketKey {
            active_batch: stage,
            seq_bucket: rows,
            layout_hash: 0,
            precision_mode: 0,
        };
        self.cache
            .borrow_mut()
            .get_or_capture(key, stream, enqueue)?
            .launch(stream)
    }
}

struct InputStage {
    host: PinnedUpload,
    ctx: CudaContext,
    pending: bool,
}

impl InputStage {
    fn new(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        Ok(Self {
            host: PinnedUpload::new(ctx, bytes).map_err(|e| e.to_string())?,
            ctx: ctx.clone(),
            pending: false,
        })
    }

    fn upload(
        &mut self,
        data: &[f32],
        dst: &DeviceBuffer,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if self.pending {
            // A preceding call returned before its stream completion point.
            self.ctx.synchronize().map_err(|e| e.to_string())?;
        }
        self.pending = true;
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: each successful public call completes its stream before reuse.
        unsafe { self.host.enqueue(data, dst, stream) }.map_err(|e| e.to_string())
    }
}

impl Drop for InputStage {
    fn drop(&mut self) {
        if self.pending {
            let _ = self.ctx.synchronize();
        }
    }
}

/// Device scratch and stable Replay Graph bindings for one DFlash allocation.
struct DFlashScratch {
    last_ctx_len: std::cell::Cell<Option<usize>>,
    graphs: ReplayGraphs,
    stage: InputStage,
    max_ctx_len: usize,
    ctx_multi: DeviceBuffer,
    ctx_proj: DeviceBuffer,
    ctx_fused: DeviceBuffer,
    x_a: DeviceBuffer,
    x_b: DeviceBuffer,
    x_norm: DeviceBuffer,
    conv_norm: DeviceBuffer,
    block_hidden: DeviceBuffer,
    kv_ctx_raw: DeviceBuffer,
    qkv_raw: DeviceBuffer,
    q_buf: DeviceBuffer,
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    qk_norm_tmp: DeviceBuffer,
    attn_out: DeviceBuffer,
    proj_out: DeviceBuffer,
    gate_up_raw: DeviceBuffer,
    gate_buf: DeviceBuffer,
    up_buf: DeviceBuffer,
    act_buf: DeviceBuffer,
    logits: DeviceBuffer,
    a_f16: DeviceBuffer,
}

impl DFlashScratch {
    fn new(ctx: &CudaContext, cfg: &DFlashConfig, max_ctx_len: usize) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let draft_len = cfg.draft_len();
        let q_dim = cfg.num_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let l = cfg.target_layer_ids.len();
        let cap_ctx = max_ctx_len.max(1);
        let max_kv = cap_ctx + b;

        let alloc_f32 = |elems: usize| -> Result<DeviceBuffer, String> {
            ctx.alloc(elems.max(1) * 4).map_err(|e| e.to_string())
        };
        let pk_max = [
            (l * h).next_multiple_of(128),
            h.next_multiple_of(128),
            q_dim.next_multiple_of(128),
            inter.next_multiple_of(128),
        ]
        .into_iter()
        .max()
        .unwrap_or(128);
        let m_max = b.max(cap_ctx);
        let a_f16 = ctx.alloc(m_max * pk_max * 2).map_err(|e| e.to_string())?;

        Ok(Self {
            graphs: ReplayGraphs::new(ctx),
            stage: InputStage::new(ctx, cap_ctx * l * h * 4)?,
            last_ctx_len: std::cell::Cell::new(None),
            max_ctx_len: cap_ctx,
            ctx_multi: alloc_f32(cap_ctx * l * h)?,
            ctx_proj: alloc_f32(cap_ctx * h)?,
            ctx_fused: alloc_f32(cap_ctx * h)?,
            x_a: alloc_f32(b * h)?,
            x_b: alloc_f32(b * h)?,
            x_norm: alloc_f32(b * h)?,
            conv_norm: alloc_f32(b * h)?,
            block_hidden: alloc_f32(b * h)?,
            kv_ctx_raw: alloc_f32(cap_ctx * 2 * q_dim)?,
            qkv_raw: alloc_f32(b * 3 * q_dim)?,
            q_buf: alloc_f32(b * q_dim)?,
            k_buf: alloc_f32(max_kv * q_dim)?,
            v_buf: alloc_f32(max_kv * q_dim)?,
            qk_norm_tmp: alloc_f32(max_kv * q_dim)?,
            attn_out: alloc_f32(b * q_dim)?,
            proj_out: alloc_f32(b * h)?,
            gate_up_raw: alloc_f32(b * 2 * inter)?,
            gate_buf: alloc_f32(b * inter)?,
            up_buf: alloc_f32(b * inter)?,
            act_buf: alloc_f32(b * inter)?,
            logits: alloc_f32(draft_len * cfg.vocab_size)?,
            a_f16,
        })
    }
}

/// V100 real-hardware benchmark results for `GpuDFlash2Drafter`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DFlashBenchmarkReport {
    pub variant: DFlashVariant,
    pub block_size: usize,
    pub draft_tokens: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub median_block_us: f64,
    pub min_block_us: f64,
    pub p95_block_us: f64,
    pub us_per_draft_token: f64,
    pub vram_weight_bytes: usize,
}

/// GPU-resident SM70 SASS DFlash / DFlash 2 drafter.
pub struct GpuDFlash2Drafter {
    ctx: CudaContext,
    config: DFlashConfig,
    kernels: SassKernelBundle,
    embed_tokens: DeviceBuffer,
    fc: GpuQpnMatrix,
    hidden_norm: DeviceBuffer,
    layers: Vec<GpuDFlashLayer>,
    norm: DeviceBuffer,
    lm_head: GpuQpnMatrix,
    cos_table: DeviceBuffer,
    sin_table: DeviceBuffer,
    max_rope_pos: usize,
    scratch: DFlashScratch,
    vram_weight_bytes: usize,
}

impl GpuDFlash2Drafter {
    /// Quantize all linear weights of a CPU `DFlashDrafter` to Q4S-G128 QPN and upload to V100 VRAM.
    pub fn from_cpu_drafter(
        ctx: CudaContext,
        _stream: &CudaStream,
        cpu: &DFlashDrafter,
    ) -> Result<Self, String> {
        let cfg = cpu.config().clone();
        cfg.validate()?;
        if cfg.head_dim > 128 || cfg.head_dim % 2 != 0 {
            return Err(format!(
                "GpuDFlash2Drafter requires even head_dim <= 128, got {}",
                cfg.head_dim
            ));
        }
        let kernels = SassKernelBundle::load(&ctx)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let l = cfg.target_layer_ids.len();

        let embed_tokens = upload_f32(&ctx, &cpu.embed_tokens)?;
        let fc = GpuQpnMatrix::from_f32(&ctx, &cpu.fc, h, l * h)?;
        let hidden_norm = upload_f32(&ctx, &cpu.hidden_norm)?;

        let mut vram_weight_bytes =
            embed_tokens.size_bytes() + fc.vram_bytes() + hidden_norm.size_bytes();

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for layer in &cpu.layers {
            let input_layernorm = upload_f32(&ctx, &layer.input_layernorm)?;
            let mut qkv_w = Vec::with_capacity(3 * q_dim * h);
            qkv_w.extend_from_slice(&layer.q_proj);
            qkv_w.extend_from_slice(&layer.k_proj);
            qkv_w.extend_from_slice(&layer.v_proj);
            let qkv_proj = GpuQpnMatrix::from_f32(&ctx, &qkv_w, 3 * q_dim, h)?;

            let mut kv_w = Vec::with_capacity(2 * q_dim * h);
            kv_w.extend_from_slice(&layer.k_proj);
            kv_w.extend_from_slice(&layer.v_proj);
            let kv_proj = GpuQpnMatrix::from_f32(&ctx, &kv_w, 2 * q_dim, h)?;

            let o_proj = GpuQpnMatrix::from_f32(&ctx, &layer.o_proj, h, q_dim)?;
            let q_norm = upload_f32(&ctx, &layer.q_norm)?;
            let k_norm = upload_f32(&ctx, &layer.k_norm)?;

            let local_conv = if let Some(conv) = &layer.local_conv {
                let norm_b = upload_f32(&ctx, &conv.norm)?;
                let mut tap_major = vec![0.0; conv.weight.len()];
                for (ch, taps) in conv.weight.chunks_exact(conv.kernel_size).enumerate() {
                    for (tap, &value) in taps.iter().enumerate() {
                        tap_major[tap * h + ch] = value;
                    }
                }
                let w_b = upload_f32(&ctx, &tap_major)?;
                let bias_b = upload_f32(&ctx, &conv.bias)?;
                vram_weight_bytes += norm_b.size_bytes() + w_b.size_bytes() + bias_b.size_bytes();
                Some(GpuDepthwiseConv1d {
                    norm: norm_b,
                    weight: w_b,
                    bias: bias_b,
                    kernel_size: u32::try_from(conv.kernel_size).map_err(|_| "k_size overflow")?,
                })
            } else {
                None
            };

            let post_attention_layernorm = upload_f32(&ctx, &layer.post_attention_layernorm)?;
            let gate_up_proj = GpuQpnMatrix::from_paired_gate_up(
                &ctx,
                &layer.gate_proj,
                &layer.up_proj,
                inter,
                h,
            )?;
            let down_proj = GpuQpnMatrix::from_f32(&ctx, &layer.down_proj, h, inter)?;

            vram_weight_bytes += input_layernorm.size_bytes()
                + qkv_proj.vram_bytes()
                + kv_proj.vram_bytes()
                + o_proj.vram_bytes()
                + q_norm.size_bytes()
                + k_norm.size_bytes()
                + post_attention_layernorm.size_bytes()
                + gate_up_proj.vram_bytes()
                + down_proj.vram_bytes();

            layers.push(GpuDFlashLayer {
                input_layernorm,
                qkv_proj,
                kv_proj,
                o_proj,
                q_norm,
                k_norm,
                local_conv,
                post_attention_layernorm,
                gate_up_proj,
                down_proj,
            });
        }

        let norm = upload_f32(&ctx, &cpu.norm)?;
        let lm_w = cpu.lm_head.as_deref().unwrap_or(&cpu.embed_tokens);
        let lm_head = GpuQpnMatrix::from_f32(&ctx, lm_w, cfg.vocab_size, h)?;
        vram_weight_bytes += norm.size_bytes() + lm_head.vram_bytes();

        let max_ctx_len = cfg.max_context_window.max(64);
        let max_rope_pos = max_ctx_len + cfg.block_size + 16;
        let (cos_host, sin_host) = build_rope_tables(max_rope_pos, cfg.head_dim);
        let cos_table = upload_f32(&ctx, &cos_host)?;
        let sin_table = upload_f32(&ctx, &sin_host)?;

        let scratch = DFlashScratch::new(&ctx, &cfg, max_ctx_len)?;
        ctx.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            ctx,
            config: cfg,
            kernels,
            embed_tokens,
            fc,
            hidden_norm,
            layers,
            norm,
            lm_head,
            cos_table,
            sin_table,
            max_rope_pos,
            scratch,
            vram_weight_bytes,
        })
    }

    /// Build a CPU `DFlashDrafter` whose linear weights are the exact Q4S-G128 QPN
    /// dequantized weights matching `GpuDFlash2Drafter`, for bit-accurate GPU vs CPU validation.
    pub fn dequantize_cpu_drafter(cpu: &DFlashDrafter) -> Result<DFlashDrafter, String> {
        let cfg = cpu.config();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let l = cfg.target_layer_ids.len();

        let qdeq = |w: &[f32], n: usize, k: usize| -> Result<Vec<f32>, String> {
            let vp = quantize_q4s_qpn(w, n, k, 128).map_err(|e| e.to_string())?;
            Ok(dequantize_q4s_to_f32(&vp))
        };

        let mut out = cpu.clone();
        out.fc = qdeq(&cpu.fc, h, l * h)?;
        let mut new_layers = Vec::with_capacity(cpu.layers.len());
        for layer in &cpu.layers {
            let vp_gu = quantize_paired_gate_up(&layer.gate_proj, &layer.up_proj, inter, h, 128)
                .map_err(|e| e.to_string())?;
            let gu_deq = dequantize_q4s_to_f32(&vp_gu);
            let mut gate_deq = Vec::with_capacity(inter * h);
            let mut up_deq = Vec::with_capacity(inter * h);
            for r in 0..inter {
                gate_deq.extend_from_slice(&gu_deq[(2 * r) * h..(2 * r + 1) * h]);
                up_deq.extend_from_slice(&gu_deq[(2 * r + 1) * h..(2 * r + 2) * h]);
            }
            new_layers.push(DFlashLayer {
                input_layernorm: layer.input_layernorm.clone(),
                q_proj: qdeq(&layer.q_proj, q_dim, h)?,
                k_proj: qdeq(&layer.k_proj, q_dim, h)?,
                v_proj: qdeq(&layer.v_proj, q_dim, h)?,
                o_proj: qdeq(&layer.o_proj, h, q_dim)?,
                q_norm: layer.q_norm.clone(),
                k_norm: layer.k_norm.clone(),
                local_conv: layer.local_conv.clone(),
                post_attention_layernorm: layer.post_attention_layernorm.clone(),
                gate_proj: gate_deq,
                up_proj: up_deq,
                down_proj: qdeq(&layer.down_proj, h, inter)?,
            });
        }
        out.layers = new_layers;
        let lm_src = cpu.lm_head.as_deref().unwrap_or(&cpu.embed_tokens);
        out.lm_head = Some(qdeq(lm_src, cfg.vocab_size, h)?);
        Ok(out)
    }

    #[inline]
    #[allow(dead_code)]
    pub fn config(&self) -> &DFlashConfig {
        &self.config
    }

    #[inline]
    #[allow(dead_code)]
    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    fn ensure_ctx_capacity(&mut self, ctx_len: usize) -> Result<(), String> {
        if ctx_len > self.scratch.max_ctx_len {
            self.scratch = DFlashScratch::new(&self.ctx, &self.config, ctx_len)?;
        }
        let needed_pos = ctx_len + self.config.block_size;
        if needed_pos > self.max_rope_pos {
            let (cos_host, sin_host) = build_rope_tables(needed_pos, self.config.head_dim);
            self.cos_table = upload_f32(&self.ctx, &cos_host)?;
            self.sin_table = upload_f32(&self.ctx, &sin_host)?;
            self.max_rope_pos = needed_pos;
            self.ctx.synchronize().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Launch the entire GPU-resident DFlash 2 forward pass on `stream` without host-device sync.
    fn launch_forward_block_device(
        &self,
        stream: &CudaStream,
        last_token: usize,
        ctx_len: usize,
    ) -> Result<(), RuntimeError> {
        let cfg = &self.config;
        let k = &self.kernels;
        let s = &self.scratch;
        let h = cfg.hidden_size as u32;
        let b = cfg.block_size as u32;
        let nh = cfg.num_heads as u32;
        let hd = cfg.head_dim as u32;
        let q_dim = (cfg.num_heads * cfg.head_dim) as u32;
        let inter = cfg.intermediate_size as u32;
        let eps = cfg.rms_norm_eps;
        let ctx_u32 = ctx_len as u32;
        let kv_len = ctx_u32 + b;

        // Gather the changing token outside the Replay Graph.
        {
            let ep = self.embed_tokens.device_ptr();
            let xp = s.x_a.device_ptr();
            let lt = last_token as u32;
            let mt = cfg.mask_token_id as u32;
            let mut args = [
                ptr::from_ref(&ep).cast_mut().cast::<c_void>(),
                ptr::from_ref(&xp).cast_mut().cast(),
                ptr::from_ref(&lt).cast_mut().cast(),
                ptr::from_ref(&mt).cast_mut().cast(),
                ptr::from_ref(&h).cast_mut().cast(),
            ];
            unsafe {
                k.embed_block.launch(
                    [h.div_ceil(128), b, 1],
                    [128, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut args,
                )?;
            }
        }

        let enqueue = |stream: &CudaStream| {
            // Fuse multi-layer target context features before block attention.
            if ctx_len > 0 {
                launch_hmma_linear(
                    k,
                    stream,
                    s.ctx_multi.device_ptr(),
                    s.a_f16.device_ptr(),
                    &self.fc,
                    s.ctx_proj.device_ptr(),
                    ctx_u32,
                )?;
                launch_rmsnorm(
                    k,
                    stream,
                    s.ctx_proj.device_ptr(),
                    self.hidden_norm.device_ptr(),
                    s.ctx_fused.device_ptr(),
                    ctx_u32,
                    h,
                    eps,
                )?;
            }

            // 3. Layer 0 pre-attention RMSNorm.
            launch_rmsnorm(
                k,
                stream,
                s.x_a.device_ptr(),
                self.layers[0].input_layernorm.device_ptr(),
                s.x_norm.device_ptr(),
                b,
                h,
                eps,
            )?;

            // 4. Block diffusion decoder layers.
            for (li, layer) in self.layers.iter().enumerate() {
                // 4a. Target context K/V -> per-head k_norm + RoPE(0..ctx_len).
                if ctx_len > 0 {
                    launch_hmma_linear(
                        k,
                        stream,
                        s.ctx_fused.device_ptr(),
                        s.a_f16.device_ptr(),
                        &layer.kv_proj,
                        s.kv_ctx_raw.device_ptr(),
                        ctx_u32,
                    )?;
                    launch_strided_copy(
                        k,
                        stream,
                        s.kv_ctx_raw.device_ptr(),
                        s.k_buf.device_ptr(),
                        q_dim,
                        ctx_u32,
                        2 * q_dim,
                        0,
                        q_dim,
                        0,
                    )?;
                    launch_strided_copy(
                        k,
                        stream,
                        s.kv_ctx_raw.device_ptr(),
                        s.v_buf.device_ptr(),
                        q_dim,
                        ctx_u32,
                        2 * q_dim,
                        q_dim,
                        q_dim,
                        0,
                    )?;
                    launch_rmsnorm(
                        k,
                        stream,
                        s.k_buf.device_ptr(),
                        layer.k_norm.device_ptr(),
                        s.qk_norm_tmp.device_ptr(),
                        ctx_u32 * nh,
                        hd,
                        eps,
                    )?;
                    launch_rope_batch(
                        k,
                        stream,
                        s.qk_norm_tmp.device_ptr(),
                        self.cos_table.device_ptr(),
                        self.sin_table.device_ptr(),
                        s.k_buf.device_ptr(),
                        0,
                        ctx_u32,
                        nh,
                        hd,
                    )?;
                }

                // 4b. Block Q/K/V -> per-head QK RMSNorm + RoPE(ctx_len..ctx_len + B).
                launch_hmma_linear(
                    k,
                    stream,
                    s.x_norm.device_ptr(),
                    s.a_f16.device_ptr(),
                    &layer.qkv_proj,
                    s.qkv_raw.device_ptr(),
                    b,
                )?;
                let kv_block_off = ctx_u32 * q_dim;
                launch_strided_copy(
                    k,
                    stream,
                    s.qkv_raw.device_ptr(),
                    s.q_buf.device_ptr(),
                    q_dim,
                    b,
                    3 * q_dim,
                    0,
                    q_dim,
                    0,
                )?;
                launch_strided_copy(
                    k,
                    stream,
                    s.qkv_raw.device_ptr(),
                    s.k_buf.device_ptr(),
                    q_dim,
                    b,
                    3 * q_dim,
                    q_dim,
                    q_dim,
                    kv_block_off,
                )?;
                launch_strided_copy(
                    k,
                    stream,
                    s.qkv_raw.device_ptr(),
                    s.v_buf.device_ptr(),
                    q_dim,
                    b,
                    3 * q_dim,
                    2 * q_dim,
                    q_dim,
                    kv_block_off,
                )?;

                launch_rmsnorm(
                    k,
                    stream,
                    s.q_buf.device_ptr(),
                    layer.q_norm.device_ptr(),
                    s.qk_norm_tmp.device_ptr(),
                    b * nh,
                    hd,
                    eps,
                )?;
                launch_rope_batch(
                    k,
                    stream,
                    s.qk_norm_tmp.device_ptr(),
                    self.cos_table.device_ptr(),
                    self.sin_table.device_ptr(),
                    s.q_buf.device_ptr(),
                    ctx_u32,
                    b,
                    nh,
                    hd,
                )?;

                let k_block_ptr = s.k_buf.device_ptr() + u64::from(kv_block_off) * 4;
                launch_rmsnorm(
                    k,
                    stream,
                    k_block_ptr,
                    layer.k_norm.device_ptr(),
                    s.qk_norm_tmp.device_ptr(),
                    b * nh,
                    hd,
                    eps,
                )?;
                launch_rope_batch(
                    k,
                    stream,
                    s.qk_norm_tmp.device_ptr(),
                    self.cos_table.device_ptr(),
                    self.sin_table.device_ptr(),
                    k_block_ptr,
                    ctx_u32,
                    b,
                    nh,
                    hd,
                )?;

                // 4c. Bidirectional block attention over [ctx_len + B] KV positions.
                launch_bidir_gqa_attn(
                    k,
                    stream,
                    s.q_buf.device_ptr(),
                    s.k_buf.device_ptr(),
                    s.v_buf.device_ptr(),
                    s.attn_out.device_ptr(),
                    b,
                    nh,
                    nh,
                    kv_len,
                    hd,
                )?;

                // 4d. Output projection.
                launch_hmma_linear(
                    k,
                    stream,
                    s.attn_out.device_ptr(),
                    s.a_f16.device_ptr(),
                    &layer.o_proj,
                    s.proj_out.device_ptr(),
                    b,
                )?;

                // 4e. Fused residual add + optional DFlash 2 local depthwise conv1d + post-attn RMSNorm.
                if let Some(conv) = &layer.local_conv {
                    launch_residual_add_rmsnorm(
                        k,
                        stream,
                        s.proj_out.device_ptr(),
                        s.x_a.device_ptr(),
                        conv.norm.device_ptr(),
                        s.x_b.device_ptr(),
                        s.conv_norm.device_ptr(),
                        b,
                        h,
                        eps,
                    )?;
                    let cn_p = s.conv_norm.device_ptr();
                    let cw_p = conv.weight.device_ptr();
                    let cb_p = conv.bias.device_ptr();
                    let xb_p = s.x_b.device_ptr();
                    let ks = conv.kernel_size;
                    let mut conv_args = [
                        ptr::from_ref(&cn_p).cast_mut().cast::<c_void>(),
                        ptr::from_ref(&cw_p).cast_mut().cast(),
                        ptr::from_ref(&cb_p).cast_mut().cast(),
                        ptr::from_ref(&xb_p).cast_mut().cast(),
                        ptr::from_ref(&b).cast_mut().cast(),
                        ptr::from_ref(&h).cast_mut().cast(),
                        ptr::from_ref(&ks).cast_mut().cast(),
                    ];
                    unsafe {
                        let (kernel, tile) = if h % 4 == 0 {
                            (&k.depthwise_conv4, 512)
                        } else {
                            (&k.depthwise_conv1d, 128)
                        };
                        kernel.launch(
                            [h.div_ceil(tile), b, 1],
                            [128, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut conv_args,
                        )?;
                    }
                    launch_rmsnorm(
                        k,
                        stream,
                        s.x_b.device_ptr(),
                        layer.post_attention_layernorm.device_ptr(),
                        s.x_norm.device_ptr(),
                        b,
                        h,
                        eps,
                    )?;
                } else {
                    launch_residual_add_rmsnorm(
                        k,
                        stream,
                        s.proj_out.device_ptr(),
                        s.x_a.device_ptr(),
                        layer.post_attention_layernorm.device_ptr(),
                        s.x_b.device_ptr(),
                        s.x_norm.device_ptr(),
                        b,
                        h,
                        eps,
                    )?;
                }

                // 4f. Paired Gate-Up HMMA -> Deinterleave -> SwiGLU -> Down HMMA.
                launch_hmma_linear(
                    k,
                    stream,
                    s.x_norm.device_ptr(),
                    s.a_f16.device_ptr(),
                    &layer.gate_up_proj,
                    s.gate_up_raw.device_ptr(),
                    b,
                )?;
                {
                    let src_p = s.gate_up_raw.device_ptr();
                    let g_p = s.gate_buf.device_ptr();
                    let u_p = s.up_buf.device_ptr();
                    let mut deint_args = [
                        ptr::from_ref(&src_p).cast_mut().cast::<c_void>(),
                        ptr::from_ref(&g_p).cast_mut().cast(),
                        ptr::from_ref(&u_p).cast_mut().cast(),
                        ptr::from_ref(&inter).cast_mut().cast(),
                    ];
                    unsafe {
                        k.deinterleave_gate_up.launch(
                            [inter.div_ceil(128), b, 1],
                            [128, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut deint_args,
                        )?;
                    }
                }
                {
                    let g_p = s.gate_buf.device_ptr();
                    let u_p = s.up_buf.device_ptr();
                    let a_p = s.act_buf.device_ptr();
                    let total = b * inter;
                    let mut swi_args = [
                        ptr::from_ref(&g_p).cast_mut().cast::<c_void>(),
                        ptr::from_ref(&u_p).cast_mut().cast(),
                        ptr::from_ref(&a_p).cast_mut().cast(),
                        ptr::from_ref(&total).cast_mut().cast(),
                    ];
                    unsafe {
                        k.swiglu.launch(
                            [total.div_ceil(128), 1, 1],
                            [128, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut swi_args,
                        )?;
                    }
                }
                launch_hmma_linear(
                    k,
                    stream,
                    s.act_buf.device_ptr(),
                    s.a_f16.device_ptr(),
                    &layer.down_proj,
                    s.proj_out.device_ptr(),
                    b,
                )?;

                // 4g. Fused residual add + next layer's input_layernorm (or final norm).
                let (next_gamma, next_out) = if li + 1 < self.layers.len() {
                    (
                        self.layers[li + 1].input_layernorm.device_ptr(),
                        s.x_norm.device_ptr(),
                    )
                } else {
                    (self.norm.device_ptr(), s.block_hidden.device_ptr())
                };
                launch_residual_add_rmsnorm(
                    k,
                    stream,
                    s.proj_out.device_ptr(),
                    s.x_b.device_ptr(),
                    next_gamma,
                    s.x_a.device_ptr(),
                    next_out,
                    b,
                    h,
                    eps,
                )?;
            }

            // 5. Parallel LM head over the `block_size - 1` masked positions (indices 1..B).
            let masked_hidden_ptr = s.block_hidden.device_ptr() + u64::from(h) * 4;
            launch_hmma_linear(
                k,
                stream,
                masked_hidden_ptr,
                s.a_f16.device_ptr(),
                &self.lm_head,
                s.logits.device_ptr(),
                b - 1,
            )
        };
        if s.last_ctx_len.replace(Some(ctx_len)) != Some(ctx_len) {
            // Capture only when a context length recurs, and bound retained graph memory.
            *s.graphs.cache.borrow_mut() = GraphBucketCache::new(&self.ctx);
            enqueue(stream)
        } else {
            s.graphs.run(stream, 0, ctx_u32, enqueue)
        }
    }

    /// Execute one parallel block diffusion forward pass on V100 and return host logits & hidden states.
    pub fn forward_block(
        &mut self,
        stream: &CudaStream,
        last_token: usize,
        target_multi_hidden: &[f32],
    ) -> Result<DFlashForwardOutput, String> {
        let vocab_size = self.config.vocab_size;
        let hidden_size = self.config.hidden_size;
        let block_size = self.config.block_size;
        let draft_len = self.config.draft_len();
        let in_dim = self.config.target_layer_ids.len() * hidden_size;
        if last_token >= vocab_size {
            return Err(format!(
                "last_token {last_token} out of range for vocab_size {vocab_size}",
            ));
        }
        if !target_multi_hidden.is_empty() && !target_multi_hidden.len().is_multiple_of(in_dim) {
            return Err("target_multi_hidden length must be a multiple of L * H".into());
        }
        let ctx_len = if target_multi_hidden.is_empty() {
            0
        } else {
            target_multi_hidden.len() / in_dim
        };
        self.ensure_ctx_capacity(ctx_len)?;

        self.scratch
            .stage
            .upload(target_multi_hidden, &self.scratch.ctx_multi, stream)?;

        self.launch_forward_block_device(stream, last_token, ctx_len)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;

        let mut logits = vec![0.0f32; draft_len * vocab_size];
        let mut block_hidden = vec![0.0f32; block_size * hidden_size];
        self.scratch
            .logits
            .copy_to(&mut logits)
            .map_err(|e| e.to_string())?;
        self.scratch
            .block_hidden
            .copy_to(&mut block_hidden)
            .map_err(|e| e.to_string())?;

        Ok(DFlashForwardOutput {
            logits,
            block_hidden,
        })
    }

    /// Benchmark pure GPU-resident 1-block parallel draft latency on V100 using `CudaTimer`.
    pub fn benchmark_forward_block(
        &mut self,
        stream: &CudaStream,
        last_token: usize,
        target_multi_hidden: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<DFlashBenchmarkReport, String> {
        if iters == 0 {
            return Err("iters must be > 0".into());
        }
        if last_token >= self.config.vocab_size {
            return Err("benchmark token outside vocabulary".into());
        }
        let in_dim = self.config.target_layer_ids.len() * self.config.hidden_size;
        if !target_multi_hidden.is_empty() && !target_multi_hidden.len().is_multiple_of(in_dim) {
            return Err("target_multi_hidden length must be a multiple of L * H".into());
        }
        let ctx_len = if target_multi_hidden.is_empty() {
            0
        } else {
            target_multi_hidden.len() / in_dim
        };
        self.ensure_ctx_capacity(ctx_len)?;
        self.scratch
            .stage
            .upload(target_multi_hidden, &self.scratch.ctx_multi, stream)?;

        for _ in 0..warmup {
            self.launch_forward_block_device(stream, last_token, ctx_len)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;

        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let timer = CudaTimer::start(stream).map_err(|e| e.to_string())?;
            self.launch_forward_block_device(stream, last_token, ctx_len)
                .map_err(|e| e.to_string())?;
            let us = f64::from(timer.elapsed_ms().map_err(|e| e.to_string())?) * 1000.0;
            samples.push(us);
        }
        samples.sort_unstable_by(f64::total_cmp);
        let median = samples[iters / 2];
        let min = samples[0];
        let p95 = samples[(iters * 95 / 100).min(iters - 1)];
        let cfg = &self.config;

        Ok(DFlashBenchmarkReport {
            variant: cfg.variant,
            block_size: cfg.block_size,
            draft_tokens: cfg.draft_len(),
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: cfg.num_layers,
            vocab_size: cfg.vocab_size,
            ctx_len,
            median_block_us: median,
            min_block_us: min,
            p95_block_us: p95,
            us_per_draft_token: median / (cfg.draft_len() as f64),
            vram_weight_bytes: self.vram_weight_bytes,
        })
    }
}

// =============================================================================
// Part 2: GPU-Resident SM70 SASS EAGLE-3 / EAGLE-3.1 Drafter
// =============================================================================

/// Deterministic SplitMix64 matching `spec_arch::eagle3::Eagle3Drafter::new_synthetic`.
struct Eagle3SplitMix64(u64);

impl Eagle3SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_signed_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn gen_matrix(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            out.push(self.next_signed_f32() * scale);
        }
        out
    }
}

struct Eagle3HostWeights {
    embed_tokens: Vec<f32>,
    fc_norms: Vec<Vec<f32>>,
    fc_weight: Vec<f32>,
    input_proj: Vec<f32>,
    input_layernorm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    norm: Vec<f32>,
    lm_head: Vec<f32>,
}

impl Eagle3HostWeights {
    fn synthetic(config: &Eagle3Config, seed: u64) -> Self {
        let mut rng = Eagle3SplitMix64::new(seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let num_aux = config.aux_layer_ids.len();
        let scale = |fan_in: usize| (1.0f32 / (fan_in as f32).sqrt()) * 0.75;

        let embed_tokens = rng.gen_matrix(config.vocab_size, h, 0.5);
        let fc_norms = (0..num_aux).map(|_| vec![1.0f32; h]).collect();
        let fc_weight = rng.gen_matrix(h, num_aux * h, scale(num_aux * h));

        let mut input_proj = rng.gen_matrix(h, 2 * h, scale(2 * h));
        for r in 0..h {
            input_proj[r * (2 * h) + h + r] += 0.85;
        }

        let input_layernorm = vec![1.0f32; h];
        let q_proj = rng.gen_matrix(h, h, scale(h));
        let k_proj = rng.gen_matrix(kv_dim, h, scale(h));
        let v_proj = rng.gen_matrix(kv_dim, h, scale(h));
        let o_proj = rng.gen_matrix(h, h, scale(h));
        let post_attention_layernorm = vec![1.0f32; h];
        let gate_proj = rng.gen_matrix(inter, h, scale(h));
        let up_proj = rng.gen_matrix(inter, h, scale(h));
        let down_proj = rng.gen_matrix(h, inter, scale(inter));
        let norm = vec![1.0f32; h];
        let lm_head = rng.gen_matrix(config.draft_vocab_size, h, scale(h));

        Self {
            embed_tokens,
            fc_norms,
            fc_weight,
            input_proj,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            post_attention_layernorm,
            gate_proj,
            up_proj,
            down_proj,
            norm,
            lm_head,
        }
    }
}

/// V100 real-hardware benchmark results for `GpuEagle3Drafter`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Eagle3BenchmarkReport {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub draft_vocab_size: usize,
    pub kv_len: usize,
    pub fc_norm: bool,
    pub norm_output: bool,
    pub median_fuse_us: f64,
    pub median_step_us: f64,
    pub min_step_us: f64,
    pub p95_step_us: f64,
    pub vram_weight_bytes: usize,
}

struct Eagle3Scratch {
    graphs: ReplayGraphs,
    stage: InputStage,
    aux_in: DeviceBuffer,
    aux_concat: DeviceBuffer,
    fused_hidden: DeviceBuffer,
    step_concat: DeviceBuffer,
    x_a: DeviceBuffer,
    x_b: DeviceBuffer,
    x_norm: DeviceBuffer,
    qkv_raw: DeviceBuffer,
    q_rot: DeviceBuffer,
    attn_out: DeviceBuffer,
    proj_out: DeviceBuffer,
    act_buf: DeviceBuffer,
    raw_hidden: DeviceBuffer,
    normed_hidden: DeviceBuffer,
    logits: DeviceBuffer,
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    max_kv_len: usize,
}

impl Eagle3Scratch {
    fn new(ctx: &CudaContext, cfg: &Eagle3Config, max_kv_len: usize) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let h_pk = h.next_multiple_of(128);
        let aux_pk = (cfg.aux_layer_ids.len() * h).next_multiple_of(128);
        let step_pk = (2 * h).next_multiple_of(128);
        let inter_pk = cfg.intermediate_size.next_multiple_of(128);
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let alloc_zero = |elems: usize| -> Result<DeviceBuffer, String> {
            let zeros = vec![0.0f32; elems.max(1)];
            upload_f32(ctx, &zeros)
        };

        Ok(Self {
            graphs: ReplayGraphs::new(ctx),
            stage: InputStage::new(ctx, aux_pk * 4)?,
            aux_in: alloc_zero(aux_pk)?,
            aux_concat: alloc_zero(aux_pk)?,
            fused_hidden: alloc_zero(h_pk)?,
            step_concat: alloc_zero(step_pk)?,
            x_a: alloc_zero(h_pk)?,
            x_b: alloc_zero(h_pk)?,
            x_norm: alloc_zero(h_pk)?,
            qkv_raw: alloc_zero(h + 2 * kv_dim)?,
            q_rot: alloc_zero(h)?,
            attn_out: alloc_zero(h_pk)?,
            proj_out: alloc_zero(h_pk)?,
            act_buf: alloc_zero(inter_pk)?,
            raw_hidden: alloc_zero(h_pk)?,
            normed_hidden: alloc_zero(h_pk)?,
            logits: alloc_zero(cfg.draft_vocab_size)?,
            k_cache: alloc_zero(max_kv_len.max(1) * kv_dim)?,
            v_cache: alloc_zero(max_kv_len.max(1) * kv_dim)?,
            max_kv_len: max_kv_len.max(1),
        })
    }
}

/// GPU-resident SM70 SASS EAGLE-3 / EAGLE-3.1 drafter (`fc_norm` + `norm_output` + `draft_vocab_size`).
pub struct GpuEagle3Drafter {
    config: Eagle3Config,
    kernels: SassKernelBundle,
    embed_tokens: DeviceBuffer,
    fc_norms: Vec<DeviceBuffer>,
    fc: GpuQpnMatrix,
    input_proj: GpuQpnMatrix,
    input_layernorm: DeviceBuffer,
    qkv_proj: GpuQpnMatrix,
    o_proj: GpuQpnMatrix,
    post_attention_layernorm: DeviceBuffer,
    gate_up_proj: GpuQpnMatrix,
    down_proj: GpuQpnMatrix,
    norm: DeviceBuffer,
    lm_head: GpuQpnMatrix,
    cos_table: DeviceBuffer,
    sin_table: DeviceBuffer,
    scratch: Eagle3Scratch,
    kv_len: usize,
    vram_weight_bytes: usize,
}

impl GpuEagle3Drafter {
    /// Build a deterministic GPU-resident EAGLE-3 / EAGLE-3.1 drafter matching
    /// `spec_arch::eagle3::Eagle3Drafter::new_synthetic(config, seed)`.
    pub fn new_synthetic(
        ctx: CudaContext,
        _stream: &CudaStream,
        config: Eagle3Config,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        if config.head_dim > 128 || config.head_dim % 2 != 0 {
            return Err(format!(
                "GpuEagle3Drafter requires even head_dim <= 128, got {}",
                config.head_dim
            ));
        }
        let kernels = SassKernelBundle::load(&ctx)?;
        let hw = Eagle3HostWeights::synthetic(&config, seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let num_aux = config.aux_layer_ids.len();

        let embed_tokens = upload_f32(&ctx, &hw.embed_tokens)?;
        let mut fc_norms = Vec::with_capacity(num_aux);
        let mut vram_weight_bytes = embed_tokens.size_bytes();
        for n_vec in &hw.fc_norms {
            let b = upload_f32(&ctx, n_vec)?;
            vram_weight_bytes += b.size_bytes();
            fc_norms.push(b);
        }

        let fc = GpuQpnMatrix::from_f32(&ctx, &hw.fc_weight, h, num_aux * h)?;
        let input_proj = GpuQpnMatrix::from_f32(&ctx, &hw.input_proj, h, 2 * h)?;
        let input_layernorm = upload_f32(&ctx, &hw.input_layernorm)?;

        let mut qkv_w = Vec::with_capacity((h + 2 * kv_dim) * h);
        qkv_w.extend_from_slice(&hw.q_proj);
        qkv_w.extend_from_slice(&hw.k_proj);
        qkv_w.extend_from_slice(&hw.v_proj);
        let qkv_proj = GpuQpnMatrix::from_f32(&ctx, &qkv_w, h + 2 * kv_dim, h)?;

        let o_proj = GpuQpnMatrix::from_f32(&ctx, &hw.o_proj, h, h)?;
        let post_attention_layernorm = upload_f32(&ctx, &hw.post_attention_layernorm)?;
        let gate_up_proj =
            GpuQpnMatrix::from_paired_gate_up(&ctx, &hw.gate_proj, &hw.up_proj, inter, h)?;
        let down_proj = GpuQpnMatrix::from_f32(&ctx, &hw.down_proj, h, inter)?;
        let norm = upload_f32(&ctx, &hw.norm)?;
        let lm_head = GpuQpnMatrix::from_f32(&ctx, &hw.lm_head, config.draft_vocab_size, h)?;

        vram_weight_bytes += fc.vram_bytes()
            + input_proj.vram_bytes()
            + input_layernorm.size_bytes()
            + qkv_proj.vram_bytes()
            + o_proj.vram_bytes()
            + post_attention_layernorm.size_bytes()
            + gate_up_proj.vram_bytes()
            + down_proj.vram_bytes()
            + norm.size_bytes()
            + lm_head.vram_bytes();

        let max_kv_len = 512usize;
        let (cos_host, sin_host) = build_rope_tables(max_kv_len, config.head_dim);
        let cos_table = upload_f32(&ctx, &cos_host)?;
        let sin_table = upload_f32(&ctx, &sin_host)?;

        let scratch = Eagle3Scratch::new(&ctx, &config, max_kv_len)?;
        ctx.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            config,
            kernels,
            embed_tokens,
            fc_norms,
            fc,
            input_proj,
            input_layernorm,
            qkv_proj,
            o_proj,
            post_attention_layernorm,
            gate_up_proj,
            down_proj,
            norm,
            lm_head,
            cos_table,
            sin_table,
            scratch,
            kv_len: 0,
            vram_weight_bytes,
        })
    }

    #[inline]
    #[allow(dead_code)]
    pub fn config(&self) -> &Eagle3Config {
        &self.config
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    #[inline]
    pub fn reset_kv(&mut self) {
        self.kv_len = 0;
    }

    #[inline]
    pub fn truncate_kv(&mut self, new_len: usize) {
        if new_len < self.kv_len {
            self.kv_len = new_len;
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Launch GPU-resident `fc_norm` (if enabled) + `fc` QPN GEMV on `stream`.
    fn launch_fuse_aux_device(&self, stream: &CudaStream) -> Result<(), RuntimeError> {
        self.scratch.graphs.run(stream, 0, 0, |stream| {
            let h = self.config.hidden_size as u32;
            let num_aux = self.config.aux_layer_ids.len();
            let fc_in_ptr = if self.config.fc_norm {
                for i in 0..num_aux {
                    let off = (i * self.config.hidden_size * 4) as u64;
                    launch_rmsnorm(
                        &self.kernels,
                        stream,
                        self.scratch.aux_in.device_ptr() + off,
                        self.fc_norms[i].device_ptr(),
                        self.scratch.aux_concat.device_ptr() + off,
                        1,
                        h,
                        self.config.rms_eps,
                    )?;
                }
                self.scratch.aux_concat.device_ptr()
            } else {
                self.scratch.aux_in.device_ptr()
            };

            launch_gemv_n16_w4(
                &self.kernels,
                stream,
                fc_in_ptr,
                &self.fc,
                self.scratch.fused_hidden.device_ptr(),
            )
        })
    }

    /// Fuse multi-layer auxiliary hidden states on V100 (`fc_norm` + `fc` QPN GEMV).
    pub fn fuse_aux_features(
        &mut self,
        stream: &CudaStream,
        aux_hiddens: &[&[f32]],
    ) -> Result<Vec<f32>, String> {
        let num_aux = self.config.aux_layer_ids.len();
        let h = self.config.hidden_size;
        if aux_hiddens.len() != num_aux {
            return Err(format!(
                "expected {num_aux} auxiliary layers, got {}",
                aux_hiddens.len()
            ));
        }
        let mut flat = Vec::with_capacity(num_aux * h);
        for (i, &chunk) in aux_hiddens.iter().enumerate() {
            if chunk.len() != h {
                return Err(format!("aux layer {i} len {} != H {h}", chunk.len()));
            }
            flat.extend_from_slice(chunk);
        }
        self.scratch
            .stage
            .upload(&flat, &self.scratch.aux_in, stream)?;

        self.launch_fuse_aux_device(stream)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;

        let mut out = vec![0.0f32; h];
        self.scratch
            .fused_hidden
            .copy_to(&mut out)
            .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Launch one GPU-resident EAGLE-3.1 step at KV position `pos`, reading the staged hidden state
    /// from VRAM and writing feedback hidden + draft logits in VRAM.
    fn launch_step_device(
        &self,
        stream: &CudaStream,
        token_id: usize,
        pos: usize,
    ) -> Result<u64, RuntimeError> {
        let cfg = &self.config;
        let k = &self.kernels;
        let s = &self.scratch;
        let h = cfg.hidden_size as u32;
        let nh = cfg.num_heads as u32;
        let nkv = cfg.num_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_eps;

        // 1. Assemble step_concat = [embed(token_id), prev_hidden] on GPU.
        launch_strided_copy(
            k,
            stream,
            self.embed_tokens.device_ptr(),
            s.step_concat.device_ptr(),
            h,
            1,
            h,
            (token_id * cfg.hidden_size) as u32,
            h,
            0,
        )?;
        s.graphs.run(stream, 1, 0, |stream| {
            launch_strided_copy(
                k,
                stream,
                s.fused_hidden.device_ptr(),
                s.step_concat.device_ptr(),
                h,
                1,
                h,
                0,
                h,
                h,
            )?;

            // 2. input_proj [H, 2*H] -> x_a
            launch_gemv_n16_w4(
                k,
                stream,
                s.step_concat.device_ptr(),
                &self.input_proj,
                s.x_a.device_ptr(),
            )?;

            // 3. input_layernorm -> qkv_proj [H + 2*kv_dim, H]
            launch_rmsnorm(
                k,
                stream,
                s.x_a.device_ptr(),
                self.input_layernorm.device_ptr(),
                s.x_norm.device_ptr(),
                1,
                h,
                eps,
            )?;
            launch_gemv_n16_w4(
                k,
                stream,
                s.x_norm.device_ptr(),
                &self.qkv_proj,
                s.qkv_raw.device_ptr(),
            )?;

            Ok(())
        })?;

        // 4. RoPE on Q -> q_rot, RoPE on K -> k_cache[pos], copy V -> v_cache[pos].
        let q_ptr = s.qkv_raw.device_ptr();
        let k_ptr = q_ptr + u64::from(h) * 4;
        let v_ptr = k_ptr + u64::from(kv_dim) * 4;
        let rope_off = (pos * (cfg.head_dim / 2) * 4) as u64;
        let cos_row = self.cos_table.device_ptr() + rope_off;
        let sin_row = self.sin_table.device_ptr() + rope_off;
        let kv_slot_off = (pos * cfg.num_kv_heads * cfg.head_dim) as u32;
        let k_dst_ptr = s.k_cache.device_ptr() + u64::from(kv_slot_off) * 4;

        launch_rope_single(
            k,
            stream,
            q_ptr,
            cos_row,
            sin_row,
            s.q_rot.device_ptr(),
            nh,
            hd,
        )?;
        launch_rope_single(k, stream, k_ptr, cos_row, sin_row, k_dst_ptr, nkv, hd)?;
        launch_strided_copy(
            k,
            stream,
            v_ptr,
            s.v_cache.device_ptr(),
            kv_dim,
            1,
            kv_dim,
            0,
            kv_dim,
            kv_slot_off,
        )?;

        // 5. Causal GQA Self-Attention over 0..=pos -> o_proj.
        launch_bidir_gqa_attn(
            k,
            stream,
            s.q_rot.device_ptr(),
            s.k_cache.device_ptr(),
            s.v_cache.device_ptr(),
            s.attn_out.device_ptr(),
            1,
            nh,
            nkv,
            (pos + 1) as u32,
            hd,
        )?;
        s.graphs.run(stream, 2, 0, |stream| {
            launch_gemv_n16_w4(
                k,
                stream,
                s.attn_out.device_ptr(),
                &self.o_proj,
                s.proj_out.device_ptr(),
            )?;

            // 6. Fused residual add + post_attention_layernorm -> Paired Gate-Up SwiGLU N16 -> down_proj.
            launch_residual_add_rmsnorm(
                k,
                stream,
                s.proj_out.device_ptr(),
                s.x_a.device_ptr(),
                self.post_attention_layernorm.device_ptr(),
                s.x_b.device_ptr(),
                s.x_norm.device_ptr(),
                1,
                h,
                eps,
            )?;
            launch_paired_swiglu_n16(
                k,
                stream,
                s.x_norm.device_ptr(),
                &self.gate_up_proj,
                s.act_buf.device_ptr(),
            )?;
            launch_gemv_n16_w4(
                k,
                stream,
                s.act_buf.device_ptr(),
                &self.down_proj,
                s.proj_out.device_ptr(),
            )?;

            // 7. Fused residual add + model.norm -> produces BOTH raw_hidden and normed_hidden!
            launch_residual_add_rmsnorm(
                k,
                stream,
                s.proj_out.device_ptr(),
                s.x_b.device_ptr(),
                self.norm.device_ptr(),
                s.raw_hidden.device_ptr(),
                s.normed_hidden.device_ptr(),
                1,
                h,
                eps,
            )?;

            // 8. Reduced-vocabulary lm_head [draft_vocab_size, H] on normed_hidden.
            launch_gemv_n16_w4(
                k,
                stream,
                s.normed_hidden.device_ptr(),
                &self.lm_head,
                s.logits.device_ptr(),
            )?;

            Ok(())
        })?;

        Ok(if cfg.norm_output {
            s.normed_hidden.device_ptr()
        } else {
            s.raw_hidden.device_ptr()
        })
    }

    /// Execute one autoregressive EAGLE-3.1 step on V100, appending to the GPU KV cache.
    pub fn step_and_logits(
        &mut self,
        stream: &CudaStream,
        token_id: usize,
        prev_hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h = self.config.hidden_size;
        if token_id >= self.config.vocab_size {
            return Err(format!("token_id {token_id} out of vocab range"));
        }
        if prev_hidden.len() != h {
            return Err(format!("prev_hidden len {} != H {h}", prev_hidden.len()));
        }
        if self.kv_len >= self.scratch.max_kv_len {
            return Err(format!(
                "KV cache full ({} >= {})",
                self.kv_len, self.scratch.max_kv_len
            ));
        }

        self.scratch
            .stage
            .upload(prev_hidden, &self.scratch.fused_hidden, stream)?;

        let pos = self.kv_len;
        let _fb_ptr = self
            .launch_step_device(stream, token_id, pos)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;
        self.kv_len += 1;

        let mut feedback = vec![0.0f32; h];
        if self.config.norm_output {
            self.scratch
                .normed_hidden
                .copy_to(&mut feedback)
                .map_err(|e| e.to_string())?;
        } else {
            self.scratch
                .raw_hidden
                .copy_to(&mut feedback)
                .map_err(|e| e.to_string())?;
        }
        let mut logits = vec![0.0f32; self.config.draft_vocab_size];
        self.scratch
            .logits
            .copy_to(&mut logits)
            .map_err(|e| e.to_string())?;
        Ok((feedback, logits))
    }

    /// Exact CPU reference for `fuse_aux_features` + 1st `step_and_logits` on the identical
    /// Q4S-G128 QPN dequantized weights, for sub-`5e-4` GPU vs CPU verification.
    pub fn dequantized_cpu_fuse_and_step(
        config: &Eagle3Config,
        seed: u64,
        aux_hiddens: &[&[f32]],
        token_id: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        config.validate()?;
        let hw = Eagle3HostWeights::synthetic(config, seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let nh = config.num_heads;
        let nkv = config.num_kv_heads;
        let hd = config.head_dim;
        let kv_dim = nkv * hd;
        let num_aux = config.aux_layer_ids.len();

        let qdeq = |w: &[f32], n: usize, k: usize| -> Result<Vec<f32>, String> {
            let vp = quantize_q4s_qpn(w, n, k, 128).map_err(|e| e.to_string())?;
            Ok(dequantize_q4s_to_f32(&vp))
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ms + config.rms_eps).sqrt();
            x.iter().zip(w.iter()).map(|(&v, &g)| v * inv * g).collect()
        };
        let mv = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x.iter())
                        .map(|(&a, &b)| a * b)
                        .sum()
                })
                .collect()
        };

        let fc_w = qdeq(&hw.fc_weight, h, num_aux * h)?;
        let mut aux_cat = Vec::with_capacity(num_aux * h);
        for (i, &chunk) in aux_hiddens.iter().enumerate() {
            if config.fc_norm {
                aux_cat.extend_from_slice(&rms(chunk, &hw.fc_norms[i]));
            } else {
                aux_cat.extend_from_slice(chunk);
            }
        }
        let fused = mv(&fc_w, h, num_aux * h, &aux_cat);

        let input_w = qdeq(&hw.input_proj, h, 2 * h)?;
        let mut step_cat = Vec::with_capacity(2 * h);
        step_cat.extend_from_slice(&hw.embed_tokens[token_id * h..(token_id + 1) * h]);
        step_cat.extend_from_slice(&fused);
        let mut x = mv(&input_w, h, 2 * h, &step_cat);

        let x_norm = rms(&x, &hw.input_layernorm);
        let q_w = qdeq(&hw.q_proj, h, h)?;
        let k_w = qdeq(&hw.k_proj, kv_dim, h)?;
        let v_w = qdeq(&hw.v_proj, kv_dim, h)?;
        let _q = mv(&q_w, h, h, &x_norm);
        let _k = mv(&k_w, kv_dim, h, &x_norm);
        let v = mv(&v_w, kv_dim, h, &x_norm);

        // At pos == 0 (single KV token), softmax([s]) = [1.0], so attention output per head is v[kvh].
        let heads_per_kv = nh / nkv;
        let mut attn_out = vec![0.0f32; h];
        for qh in 0..nh {
            let kvh = qh / heads_per_kv;
            attn_out[qh * hd..(qh + 1) * hd].copy_from_slice(&v[kvh * hd..(kvh + 1) * hd]);
        }

        let o_w = qdeq(&hw.o_proj, h, h)?;
        let o_out = mv(&o_w, h, h, &attn_out);
        for (xi, &oi) in x.iter_mut().zip(o_out.iter()) {
            *xi += oi;
        }

        let x_norm2 = rms(&x, &hw.post_attention_layernorm);
        let vp_gu = quantize_paired_gate_up(&hw.gate_proj, &hw.up_proj, inter, h, 128)
            .map_err(|e| e.to_string())?;
        let gu_deq = dequantize_q4s_to_f32(&vp_gu);
        let mut swiglu = vec![0.0f32; inter];
        for r in 0..inter {
            let g: f32 = gu_deq[(2 * r) * h..(2 * r + 1) * h]
                .iter()
                .zip(x_norm2.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let u: f32 = gu_deq[(2 * r + 1) * h..(2 * r + 2) * h]
                .iter()
                .zip(x_norm2.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            swiglu[r] = (g / (1.0 + (-g).exp())) * u;
        }
        let down_w = qdeq(&hw.down_proj, h, inter)?;
        let mlp_out = mv(&down_w, h, inter, &swiglu);
        let mut raw_hidden = x;
        for (ri, &mi) in raw_hidden.iter_mut().zip(mlp_out.iter()) {
            *ri += mi;
        }
        let normed_hidden = rms(&raw_hidden, &hw.norm);
        let lm_w = qdeq(&hw.lm_head, config.draft_vocab_size, h)?;
        let logits = mv(&lm_w, config.draft_vocab_size, h, &normed_hidden);
        let feedback = if config.norm_output {
            normed_hidden
        } else {
            raw_hidden
        };
        Ok((fused, feedback, logits))
    }

    /// Benchmark pure GPU-resident EAGLE-3.1 `fuse_aux_features` and 1-step draft latency
    /// on V100 using `CudaTimer` (zero HtoD/DtoH inside timed loops).
    pub fn benchmark_step(
        &mut self,
        stream: &CudaStream,
        aux_hiddens: &[&[f32]],
        token_id: usize,
        kv_prefix_len: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<Eagle3BenchmarkReport, String> {
        if iters == 0 {
            return Err("iters must be > 0".into());
        }
        if token_id >= self.config.vocab_size
            || aux_hiddens.len() != self.config.aux_layer_ids.len()
            || aux_hiddens
                .iter()
                .any(|x| x.len() != self.config.hidden_size)
        {
            return Err("invalid benchmark token or auxiliary hidden shape".into());
        }
        let pos = kv_prefix_len.min(self.scratch.max_kv_len - 1);
        let h = self.config.hidden_size;
        let mut flat = Vec::with_capacity(self.config.aux_layer_ids.len() * h);
        for &chunk in aux_hiddens {
            flat.extend_from_slice(chunk);
        }
        self.scratch
            .stage
            .upload(&flat, &self.scratch.aux_in, stream)?;

        // Benchmark fuse_aux_features
        for _ in 0..warmup {
            self.launch_fuse_aux_device(stream)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;
        let mut fuse_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let timer = CudaTimer::start(stream).map_err(|e| e.to_string())?;
            self.launch_fuse_aux_device(stream)
                .map_err(|e| e.to_string())?;
            fuse_samples.push(f64::from(timer.elapsed_ms().map_err(|e| e.to_string())?) * 1000.0);
        }
        fuse_samples.sort_unstable_by(f64::total_cmp);
        let median_fuse_us = fuse_samples[iters / 2];

        // Benchmark 1-step EAGLE-3.1 decode at KV length `pos + 1`
        for _ in 0..warmup {
            self.launch_step_device(stream, token_id, pos)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        self.scratch.stage.pending = false;

        let mut step_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let timer = CudaTimer::start(stream).map_err(|e| e.to_string())?;
            self.launch_step_device(stream, token_id, pos)
                .map_err(|e| e.to_string())?;
            step_samples.push(f64::from(timer.elapsed_ms().map_err(|e| e.to_string())?) * 1000.0);
        }
        step_samples.sort_unstable_by(f64::total_cmp);

        Ok(Eagle3BenchmarkReport {
            hidden_size: self.config.hidden_size,
            intermediate_size: self.config.intermediate_size,
            draft_vocab_size: self.config.draft_vocab_size,
            kv_len: pos + 1,
            fc_norm: self.config.fc_norm,
            norm_output: self.config.norm_output,
            median_fuse_us,
            median_step_us: step_samples[iters / 2],
            min_step_us: step_samples[0],
            p95_step_us: step_samples[(iters * 95 / 100).min(iters - 1)],
            vram_weight_bytes: self.vram_weight_bytes,
        })
    }
}
