//! Chunkwise Parallel Gated DeltaNet (GDN) Prefill PoC for Tesla V100 (SM70).
//!
//! Implements the exact WY-representation chunkwise parallel GDN recurrence
//! (`CHUNK_SIZE = 32`, `d_k = d_v = 128`) as two native SM70 SASS GPU kernels:
//! 1. `gdn_chunk_wy_prep`: parallel across all `(head, chunk)` tiles; computes
//!    cumulative log-decays, unit lower-triangular `T`, forward-substitution
//!    inverse `M = T^{-1}`, WY factors `W = M K_scaled` and `U_raw = M V_scaled`,
//!    causal intra-chunk attention matrix `A`, and decayed `Q_decay` / `K_end`.
//! 2. `gdn_chunk_state_step`: keeps each head's recurrent state `S[v, 0..128]`
//!    pinned in registers across all chunks (single global load + single global
//!    store for the entire prefill), sharing `W`, `Q_decay`, `K_end`, `A` across
//!    8 warps in SMEM.
//!
//! Also includes the token-by-token GPU baseline kernel (`gdn_seq_step`) and
//! an FP32/FP64 CPU reference for exact numerical verification and V100
//! speedup benchmarking.

use std::{ffi::c_void, ptr};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam as P,
};
use voltasass_runtime::{CudaContext, CudaFunction, CudaStream, CudaTimer, DeviceBuffer, RuntimeError};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub const GDN_CHUNK_SIZE: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct GdnChunkConfig {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
}

impl GdnChunkConfig {
    pub fn qwen35_27b() -> Self {
        Self {
            num_k_heads: 16,
            num_v_heads: 48,
            d_k: GDN_HEAD_DIM,
            d_v: GDN_HEAD_DIM,
        }
    }

    #[allow(dead_code)]
    pub fn qwen4_35b() -> Self {
        Self {
            num_k_heads: 16,
            num_v_heads: 32,
            d_k: GDN_HEAD_DIM,
            d_v: GDN_HEAD_DIM,
        }
    }

    pub fn validate(self) -> Result<(), RuntimeError> {
        if self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.num_v_heads % self.num_k_heads != 0
            || self.d_k != GDN_HEAD_DIM
            || self.d_v != GDN_HEAD_DIM
        {
            return Err(RuntimeError::InvalidArg(
                "GdnChunkConfig requires d_k=d_v=128 and num_v_heads % num_k_heads == 0",
            ));
        }
        Ok(())
    }

    pub fn group_size(self) -> usize {
        self.num_v_heads / self.num_k_heads
    }
}

/// CPU FP32 token-by-token GDN recurrence reference (exact ground truth).
///
/// Layouts:
/// - `q`, `k`: `[seq_len, num_k_heads, 128]` (L2-normalized per head)
/// - `v`: `[seq_len, num_v_heads, 128]`
/// - `g`: `[seq_len, num_v_heads]` (log-decay <= 0, alpha = exp(g))
/// - `beta`: `[seq_len, num_v_heads]` (delta gate in (0, 1))
/// - `state`: `[num_v_heads, 128, 128]` (in/out)
/// Returns `out: [seq_len, num_v_heads, 128]`.
pub fn gdn_prefill_cpu_ref(
    cfg: GdnChunkConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
) -> Vec<f32> {
    let hk = cfg.num_k_heads;
    let hv = cfg.num_v_heads;
    let group = cfg.group_size();
    let d = GDN_HEAD_DIM;
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * hv * d];

    for t in 0..seq_len {
        for h in 0..hv {
            let kh = h / group;
            let k_vec = &k[(t * hk + kh) * d..(t * hk + kh + 1) * d];
            let q_vec = &q[(t * hk + kh) * d..(t * hk + kh + 1) * d];
            let v_vec = &v[(t * hv + h) * d..(t * hv + h + 1) * d];
            let alpha = g[t * hv + h].exp();
            let b = beta[t * hv + h];
            let st = &mut state[h * d * d..(h + 1) * d * d];
            let o_vec = &mut out[(t * hv + h) * d..(t * hv + h + 1) * d];

            for vr in 0..d {
                let row = &mut st[vr * d..(vr + 1) * d];
                let mut pred = 0.0f32;
                for i in 0..d {
                    row[i] *= alpha;
                    pred += row[i] * k_vec[i];
                }
                let delta = b * (v_vec[vr] - pred);
                let mut acc = 0.0f32;
                for i in 0..d {
                    row[i] += delta * k_vec[i];
                    acc += row[i] * q_vec[i];
                }
                o_vec[vr] = acc * inv_sqrt_d;
            }
        }
    }
    out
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
    fn prod(&mut self, i: Instruction, sb: u8, stall: u8) {
        self.issue(
            i,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn wait(&mut self, mask: u8, i: Instruction, stall: u8) {
        self.issue(
            i,
            ControlCode {
                wait_mask: mask,
                ..ControlCode::with_stall(stall)
            },
        );
    }
    fn result(&mut self, i: Instruction) {
        self.prod(i, 0, 2);
        self.wait(1, nop(), 4);
    }
    fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(2)
            },
        );
        self.wait(2, nop(), 4);
    }
    fn params(&mut self, m: &KernelManifest, regs: &[u8]) {
        assert_eq!(m.params.len(), regs.len());
        for ((param, (offset, _)), &dst) in m
            .params
            .iter()
            .zip(layout_kernel_params(&m.params).0)
            .zip(regs)
        {
            let cb = (PARAM_CBANK_BASE + offset) as u16;
            self.op(mov_cbank(dst, cb));
            if param.size == 8 {
                self.op(mov_cbank(dst + 1, cb + 4));
            }
        }
    }
    fn branch_at(&mut self, from: usize, to: usize, pred: u8, neg: bool) {
        self.0[from] = bra((to as i64 - from as i64 - 1) * 16)
            .pred(pred, neg)
            .control(ControlCode::with_stall(0))
            .unwrap();
    }
    fn back_pred(&mut self, to: usize, pred: u8, neg: bool) {
        let from = self.0.len();
        self.op(nop());
        self.branch_at(from, to, pred, neg);
    }
}

fn warp_sum(c: &mut Code, reg: u8, tmp: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        c.prod(shfl_bfly(tmp, reg, delta), 4, 1);
        c.wait(1 << 4, fadd(reg, reg, tmp), 6);
    }
}

/// Emit `dst = exp(src)` using `MUFU.EX2(src * LOG2_E)`. Clobbers `tmp`.
fn emit_exp(c: &mut Code, dst: u8, src: u8, tmp: u8) {
    c.op(mov32i(tmp, std::f32::consts::LOG2_E.to_bits()));
    c.op(fmul(dst, src, tmp));
    c.result(mufu(dst, dst, Mufu::Ex2));
}

/// Unsigned integer division `q = a / b` via repeated subtraction (small `q < 64`).
fn emit_div_small(c: &mut Code, q: u8, a: u8, b: u8, acc: u8) {
    c.op(mov(q, RZ));
    c.op(mov(acc, b));
    let loop_start = c.0.len();
    c.op(isetp_u32(0, Compare::Le, acc, a));
    let done = c.0.len();
    c.op(nop());
    c.op(iadd3(acc, acc, b, RZ));
    c.op(iadd_imm(q, q, 1));
    c.back_pred(loop_start, 7, false);
    c.branch_at(done, c.0.len(), 0, true);
}

/// Unsigned integer remainder `rem = a % b` via repeated subtraction (small quotient).
fn emit_mod_small(c: &mut Code, rem: u8, a: u8, b: u8, neg_b: u8) {
    c.op(mov(rem, a));
    c.op(lop3(neg_b, b, RZ, RZ, 0x0f)); // ~b (LOP3 truth table: ~A = 0x0f)
    c.op(iadd_imm(neg_b, neg_b, 1)); // -b (two's complement)
    let loop_start = c.0.len();
    c.op(isetp_u32(0, Compare::Ge, rem, b));
    let done = c.0.len();
    c.op(nop());
    c.op(iadd3(rem, rem, neg_b, RZ));
    c.back_pred(loop_start, 7, false);
    c.branch_at(done, c.0.len(), 0, true);
}

/// Token-by-token GPU GDN baseline kernel (1 token per launch, matching `hybrid_ops::recurrent`).
/// Launch: `grid = [hv, 16, 1]`, `block = [256, 1, 1]` (8 warps per CTA, 1 warp per V-row).
/// ABI: `(q, k, v, g, beta, state, out, hk, hv, group, token_t)`.
pub fn build_gdn_seq_step_cubin() -> (KernelManifest, Vec<u8>) {
    build_gdn_seq_step_inner(false)
}

/// Token-by-token GPU GDN kernel using interleaved/modulo K-head mapping (`kh = h % hk`),
/// matching `HybridModel` (Qwen3.5-27B) and `Qwen4Model` production weights.
pub fn build_gdn_seq_step_mod_cubin() -> (KernelManifest, Vec<u8>) {
    build_gdn_seq_step_inner(true)
}

fn build_gdn_seq_step_inner(modulo_heads: bool) -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: if modulo_heads {
            "gdn_seq_step_mod".into()
        } else {
            "gdn_seq_step".into()
        },
        params: vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("g"),
            P::ptr("beta"),
            P::ptr("state"),
            P::ptr("out"),
            P::u32("hk"),
            P::u32("hv"),
            P::u32("group"),
            P::u32("token_t"),
        ],
        reg_count: 48,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 256,
    };
    let mut c = Code::default();
    c.params(&m, &[10, 12, 14, 16, 18, 20, 22, 3, 4, 5, 6]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::LaneId));
    c.op(shf_r_u32_hi_imm(2, RZ, 5, 0)); // warp = tid >> 5
    c.result(s2r(7, Special::CtaidX)); // h
    c.result(s2r(8, Special::CtaidY)); // cta_y
    c.op(mov32i(26, 8));
    c.op(imad(9, 8, 26, 2)); // v_row = cta_y * 8 + warp

    // kh = h % hk (modulo) or h / group (contiguous) -> R24
    if modulo_heads {
        emit_mod_small(&mut c, 24, 7, 3, 26);
    } else {
        emit_div_small(&mut c, 24, 7, 5, 26);
    }

    // g_idx = token_t * hv + h -> R25
    c.op(imad(25, 6, 4, 7));
    c.op(mov32i(26, 4));
    c.op(imad_wide(16, 25, 26, 16)); // &g[t, h]
    c.op(imad_wide(18, 25, 26, 18)); // &beta[t, h]
    c.prod(ldg(28, 16, Width::B32, Scope::Sys), 0, 1); // g_val
    c.prod(ldg(29, 18, Width::B32, Scope::Sys), 1, 1); // beta_val

    // v_idx = (token_t * hv + h) * 128 + v_row -> R27
    c.op(mov32i(26, 128));
    c.op(imad(27, 25, 26, 9));
    c.op(mov32i(26, 4));
    c.op(imad_wide(14, 27, 26, 14)); // &v[t, h, v_row]
    c.op(imad_wide(22, 27, 26, 22)); // &out[t, h, v_row]
    c.prod(ldg(30, 14, Width::B32, Scope::Sys), 2, 1); // v_val

    // q, k offset = ((token_t * hk + kh) * 32 + lane) * 16
    c.op(imad(25, 6, 3, 24));
    c.op(mov32i(26, 32));
    c.op(imad(25, 25, 26, 1));
    c.op(mov32i(26, 16));
    c.op(imad_wide(10, 25, 26, 10));
    c.op(imad_wide(12, 25, 26, 12));

    // state offset = ((h * 128 + v_row) * 32 + lane) * 16
    c.op(mov32i(26, 128));
    c.op(imad(25, 7, 26, 9));
    c.op(mov32i(26, 32));
    c.op(imad(25, 25, 26, 1));
    c.op(mov32i(26, 16));
    c.op(imad_wide(20, 25, 26, 20));

    c.prod(ldg(32, 20, Width::B128, Scope::Sys), 3, 1); // S[4]
    c.prod(ldg(36, 12, Width::B128, Scope::Sys), 5, 1); // K[4]

    // Wait g_val (sb 0), compute alpha = exp(g_val) -> R28 (uses sb 0)
    c.wait(1 << 0, nop(), 2);
    emit_exp(&mut c, 28, 28, 26);

    // Wait S (sb 3), scale S *= alpha
    c.wait(1 << 3, fmul(32, 32, 28), 2);
    c.alu(fmul(33, 33, 28), 2);
    c.alu(fmul(34, 34, 28), 2);
    c.alu(fmul(35, 35, 28), 6);

    // Wait K (sb 5), dot(S, K) -> R31 (warp_sum uses sb 4)
    c.wait(1 << 5, fmul(31, 32, 36), 6);
    c.alu(ffma(31, 33, 37, 31), 6);
    c.alu(ffma(31, 34, 38, 31), 6);
    c.alu(ffma(31, 35, 39, 31), 6);
    warp_sum(&mut c, 31, 44);

    // Load Q[4] on sb 5 now that K is done
    c.prod(ldg(40, 10, Width::B128, Scope::Sys), 5, 1);

    // Wait v (sb 2) and beta (sb 1), delta = beta * (v - pred) -> R31
    c.wait((1 << 1) | (1 << 2), fsub(31, 30, 31), 6);
    c.alu(fmul(31, 31, 29), 6);

    // S += delta * K
    c.alu(ffma(32, 36, 31, 32), 2);
    c.alu(ffma(33, 37, 31, 33), 2);
    c.alu(ffma(34, 38, 31, 34), 2);
    c.alu(ffma(35, 39, 31, 35), 6);
    c.store(stg(20, 32, Width::B128, Scope::Sys));

    // Wait Q (sb 5), o = dot(S, Q) / sqrt(128)
    c.wait(1 << 5, fmul(31, 32, 40), 6);
    c.alu(ffma(31, 33, 41, 31), 6);
    c.alu(ffma(31, 34, 42, 31), 6);
    c.alu(ffma(31, 35, 43, 31), 6);
    warp_sum(&mut c, 31, 44);

    c.op(isetp_u32(0, Compare::Eq, 1, RZ)); // lane == 0
    c.op(mov32i(26, (1.0f32 / 128.0f32.sqrt()).to_bits()));
    c.op(fmul(31, 31, 26));
    c.store(stg(22, 31, Width::B32, Scope::Sys).pred(0, false));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Chunked GDN Stage 1: WY preparation (parallel across all `(chunk, head)` tiles).
/// Launch: `grid = [num_chunks, hv, 1]`, `block = [128, 1, 1]`.
pub fn build_gdn_chunk_wy_prep_cubin() -> (KernelManifest, Vec<u8>) {
    build_gdn_chunk_wy_prep_inner(false)
}

/// Chunked GDN Stage 1 with modulo/interleaved K-head mapping (`kh = h % hk`),
/// matching `HybridModel` (Qwen3.5-27B) and `Qwen4Model` production weights.
pub fn build_gdn_chunk_wy_prep_mod_cubin() -> (KernelManifest, Vec<u8>) {
    build_gdn_chunk_wy_prep_inner(true)
}

fn build_gdn_chunk_wy_prep_inner(modulo_heads: bool) -> (KernelManifest, Vec<u8>) {
    const SMEM_K: i32 = 0; // 32 * 128 * 4 = 16384
    const SMEM_T: i32 = 16384; // 32 * 32 * 4 = 4096
    const SMEM_M: i32 = 20480; // 32 * 32 * 4 = 4096
    const SMEM_GAMMA: i32 = 24576; // 32 * 4 = 128
    const SMEM_BETA: i32 = 24704; // 32 * 4 = 128
    const SMEM_QV: i32 = 24832; // 32 * 128 * 4 = 16384
    const TOTAL_SMEM: u32 = 41216;

    let m = KernelManifest {
        name: if modulo_heads {
            "gdn_chunk_wy_prep_mod".into()
        } else {
            "gdn_chunk_wy_prep".into()
        },
        params: vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("g"),
            P::ptr("beta"),
            P::ptr("w_out"),
            P::ptr("u_raw_out"),
            P::ptr("q_decay_out"),
            P::ptr("k_end_out"),
            P::ptr("a_out"),
            P::ptr("chunk_decay_out"),
            P::u32("hk"),
            P::u32("hv"),
            P::u32("group"),
            P::u32("num_chunks"),
        ],
        reg_count: 68,
        static_shared_bytes: TOTAL_SMEM,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 128,
    };
    let mut c = Code::default();
    c.params(
        &m,
        &[10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 3, 4, 5, 6],
    );

    c.result(s2r(0, Special::TidX)); // tid 0..127
    c.result(s2r(1, Special::LaneId)); // lane 0..31
    c.op(shf_r_u32_hi_imm(2, RZ, 5, 0)); // warp 0..3
    c.result(s2r(7, Special::CtaidX)); // chunk
    c.result(s2r(8, Special::CtaidY)); // h
    if modulo_heads {
        emit_mod_small(&mut c, 9, 8, 3, 34); // kh = h % hk
    } else {
        emit_div_small(&mut c, 9, 8, 5, 34); // kh = h / group
    }

    c.op(mov32i(34, 32));
    c.op(imad(32, 7, 34, RZ)); // chunk_t0 = chunk * 32
    c.op(imad(33, 8, 6, 7)); // hc_idx = h * num_chunks + chunk

    // Base pointers for this (h, chunk):
    // w_out, u_raw_out, q_decay_out, k_end_out += hc_idx * 32 * 128 * 4 (16384)
    c.op(mov32i(34, 16384));
    for ptr in [20u8, 22, 24, 26] {
        c.op(imad_wide(ptr, 33, 34, ptr));
    }
    // a_out += hc_idx * 32 * 32 * 4 (4096)
    c.op(mov32i(34, 4096));
    c.op(imad_wide(28, 33, 34, 28));
    // chunk_decay_out += hc_idx * 4
    c.op(mov32i(34, 4));
    c.op(imad_wide(30, 33, 34, 30));

    // --- Step A: Warp 0 loads g[32] and beta[32], Thread 0 prefix-sums gamma ---
    c.op(isetp_u32(1, Compare::Eq, 2, RZ)); // P1 = (warp == 0)
    let skip_gb = c.0.len();
    c.op(nop());
    // idx = (chunk_t0 + lane) * hv + h
    c.op(iadd3(34, 32, 1, RZ));
    c.op(imad(34, 34, 4, 8));
    c.op(mov32i(35, 4));
    c.op(mov(48, 16));
    c.op(mov(49, 17));
    c.op(imad_wide(48, 34, 35, 48));
    c.op(mov(50, 18));
    c.op(mov(51, 19));
    c.op(imad_wide(50, 34, 35, 50));
    c.result(ldg(40, 48, Width::B32, Scope::Sys)); // g
    c.result(ldg(41, 50, Width::B32, Scope::Sys)); // beta
    c.op(imad(36, 1, 35, RZ)); // lane * 4
    c.store(sts(36, 40, Width::B32, SMEM_GAMMA));
    c.store(sts(36, 41, Width::B32, SMEM_BETA));
    c.branch_at(skip_gb, c.0.len(), 1, true);
    c.op(bar_sync());

    // Warp 0 computes inclusive prefix sum of gamma_smem[0..32] (uniform across warp 0:
    // no intra-warp divergence before BAR.SYNC on SM70 ITS; only lane 0 writes).
    c.op(isetp_u32(1, Compare::Eq, 2, RZ)); // P1 = (warp == 0)
    let skip_scan = c.0.len();
    c.op(nop());
    c.op(isetp_u32(2, Compare::Eq, 1, RZ)); // P2 = (lane == 0)
    c.result(lds(40, RZ, Width::B32, SMEM_GAMMA)); // acc = gamma[0]
    c.op(mov32i(34, 1)); // i = 1
    let scan_loop = c.0.len();
    c.op(mov32i(35, 4));
    c.op(imad(36, 34, 35, RZ));
    c.result(lds(41, 36, Width::B32, SMEM_GAMMA));
    c.op(fadd(40, 40, 41));
    c.store(sts(36, 40, Width::B32, SMEM_GAMMA).pred(2, false));
    c.op(iadd_imm(34, 34, 1));
    c.op(mov32i(35, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 35));
    c.back_pred(scan_loop, 0, false);
    // chunk_decay = exp(gamma[31])
    emit_exp(&mut c, 42, 40, 35);
    c.store(stg(30, 42, Width::B32, Scope::Sys).pred(2, false));
    c.branch_at(skip_scan, c.0.len(), 1, true);
    c.op(bar_sync());

    // --- Step B: All 128 threads load K[32, 128] and Q[32, 128] into SMEM ---
    // tid = d in 0..128. For i in 0..32:
    // global idx = ((chunk_t0 + i) * hk + kh) * 128 + d
    c.op(mov(34, RZ)); // i = 0
    let load_kq_loop = c.0.len();
    c.op(iadd3(35, 32, 34, RZ)); // chunk_t0 + i
    c.op(imad(35, 35, 3, 9)); // * hk + kh
    c.op(mov32i(36, 128));
    c.op(imad(35, 35, 36, 0)); // * 128 + d
    c.op(mov32i(36, 4));
    c.op(mov(48, 12));
    c.op(mov(49, 13));
    c.op(imad_wide(48, 35, 36, 48));
    c.op(mov(50, 10));
    c.op(mov(51, 11));
    c.op(imad_wide(50, 35, 36, 50));
    c.prod(ldg(40, 48, Width::B32, Scope::Sys), 0, 1); // K
    c.prod(ldg(41, 50, Width::B32, Scope::Sys), 1, 1); // Q
    // smem offset = (i * 128 + d) * 4 = i * 512 + d * 4
    c.op(mov32i(36, 512));
    c.op(imad(37, 34, 36, RZ));
    c.op(mov32i(36, 4));
    c.op(imad(37, 0, 36, 37));
    c.wait((1 << 0) | (1 << 1), nop(), 2);
    c.store(sts(37, 40, Width::B32, SMEM_K));
    c.store(sts(37, 41, Width::B32, SMEM_QV));
    c.op(iadd_imm(34, 34, 1));
    c.op(mov32i(36, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 36));
    c.back_pred(load_kq_loop, 0, false);
    c.op(bar_sync());

    // --- Step C: Compute T[32, 32] (SMEM) and A[32, 32] (global a_out) ---
    // Each warp handles 8 rows: i = warp, warp+4, ..., warp+28; lane = j (0..31).
    // Keep all 32 lanes converged (no intra-warp branch before BAR.SYNC on SM70 ITS).
    c.op(mov(34, 2)); // i = warp
    let ta_row_loop = c.0.len();
    // P1 = (j <= i), P2 = (j < i)
    c.op(isetp_u32(1, Compare::Le, 1, 34));
    c.op(isetp_u32(2, Compare::Lt, 1, 34));
    c.op(mov(40, RZ)); // dot_qk
    c.op(mov(41, RZ)); // dot_kk
    // row_i_off = i * 512, row_j_off = j * 512
    c.op(mov32i(36, 512));
    c.op(imad(37, 34, 36, RZ)); // i * 512
    c.op(imad(38, 1, 36, RZ)); // j * 512
    c.op(mov(35, RZ)); // d_byte = 0..512 step 16 (unrolled by 4)
    let dot_loop = c.0.len();
    c.op(iadd3(52, 37, 35, RZ));
    c.op(iadd3(53, 38, 35, RZ));
    c.prod(lds(44, 52, Width::B128, SMEM_QV), 0, 1); // Q[i, d..+4]
    c.prod(lds(56, 52, Width::B128, SMEM_K), 1, 1); // K[i, d..+4]
    c.prod(lds(60, 53, Width::B128, SMEM_K), 2, 1); // K[j, d..+4]
    c.wait((1 << 0) | (1 << 2), ffma(40, 44, 60, 40), 6);
    c.alu(ffma(40, 45, 61, 40), 6);
    c.alu(ffma(40, 46, 62, 40), 6);
    c.alu(ffma(40, 47, 63, 40), 6);
    c.wait(1 << 1, ffma(41, 56, 60, 41), 6);
    c.alu(ffma(41, 57, 61, 41), 6);
    c.alu(ffma(41, 58, 62, 41), 6);
    c.alu(ffma(41, 59, 63, 41), 6);
    c.op(iadd_imm(35, 35, 16));
    c.op(mov32i(36, 512));
    c.op(isetp_u32(0, Compare::Lt, 35, 36));
    c.back_pred(dot_loop, 0, false);

    // Load gamma[i], gamma[j], beta[i]
    c.op(mov32i(36, 4));
    c.op(imad(52, 34, 36, RZ));
    c.op(imad(53, 1, 36, RZ));
    c.result(lds(42, 52, Width::B32, SMEM_GAMMA)); // gamma[i]
    c.result(lds(43, 53, Width::B32, SMEM_GAMMA)); // gamma[j]
    c.result(lds(54, 52, Width::B32, SMEM_BETA)); // beta[i]
    c.op(fsub(42, 42, 43)); // gamma[i] - gamma[j]
    c.op(mov(42, RZ).pred(1, true)); // clamp diff to 0 for j > i so exp never overflows
    emit_exp(&mut c, 42, 42, 36); // decay = exp(gamma[i] - gamma[j])
    c.op(fmul(40, 40, 42)); // a_ij = dot_qk * decay
    c.op(fmul(41, 41, 42));
    c.op(fmul(41, 41, 54)); // t_ij = beta[i] * decay * dot_kk
    c.op(mov(40, RZ).pred(1, true)); // zero if !(j <= i)
    c.op(mov(41, RZ).pred(2, true)); // zero if !(j < i)

    // Store T[i, j] to SMEM_T and A[i, j] to a_out
    c.op(mov32i(36, 32));
    c.op(imad(35, 34, 36, 1)); // i * 32 + j
    c.op(mov32i(36, 4));
    c.op(imad(52, 35, 36, RZ)); // (i*32 + j) * 4
    c.store(sts(52, 41, Width::B32, SMEM_T));
    c.op(mov(48, 28));
    c.op(mov(49, 29));
    c.op(imad_wide(48, 35, 36, 48));
    c.store(stg(48, 40, Width::B32, Scope::Sys));

    c.op(iadd_imm(34, 34, 4));
    c.op(mov32i(36, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 36));
    c.back_pred(ta_row_loop, 0, false);
    c.op(bar_sync());

    // --- Step D: Warp 0 inverts (I + T) -> M in SMEM_M ---
    // Lane j = 0..31 exclusively owns column j of M; keep all 32 lanes of warp 0
    // converged (uniform loop r = 0..i, predicated FFMA for r >= j) before BAR.SYNC.
    c.op(isetp_u32(1, Compare::Eq, 2, RZ)); // P1 = (warp == 0)
    let skip_inv = c.0.len();
    c.op(nop());
    c.op(mov(34, RZ)); // i = 0..31
    let inv_i_loop = c.0.len();
    c.op(isetp_u32(2, Compare::Eq, 1, 34)); // P2 = (j == i)
    c.op(isetp_u32(3, Compare::Lt, 1, 34)); // P3 = (j < i)
    c.op(mov(41, RZ)); // acc = 0
    // Uniform branch: skip inner r-loop when i == 0 (identical for all 32 lanes of warp 0)
    c.op(isetp_u32(4, Compare::Gt, 34, RZ)); // P4 = (i > 0)
    let skip_sub = c.0.len();
    c.op(nop());
    c.op(mov(35, RZ)); // r = 0..i (uniform across warp 0)
    c.op(mov32i(36, 128));
    c.op(imad(52, 34, 36, RZ)); // t_off = i * 128 (+= 4 each iter)
    c.op(mov32i(36, 4));
    c.op(imad(53, 1, 36, RZ)); // m_off = j * 4 (+= 128 each iter)
    let inv_r_loop = c.0.len();
    c.alu(isetp_u32(5, Compare::Ge, 35, 1), 4); // P5 = (r >= j)
    c.prod(lds(42, 52, Width::B32, SMEM_T), 0, 1);
    c.prod(lds(43, 53, Width::B32, SMEM_M), 1, 1);
    c.wait((1 << 0) | (1 << 1), ffma(41, 42, 43, 41).pred(5, false), 6);
    c.alu(iadd_imm(52, 52, 4), 2);
    c.alu(iadd_imm(53, 53, 128), 2);
    c.alu(iadd_imm(35, 35, 1), 4);
    c.alu(isetp_u32(0, Compare::Lt, 35, 34), 6);
    c.back_pred(inv_r_loop, 0, false);
    c.branch_at(skip_sub, c.0.len(), 4, true);

    // m = (j == i) ? 1.0 : ((j < i) ? -acc : 0.0)
    c.op(mov(40, RZ));
    c.op(mov32i(40, 1.0f32.to_bits()).pred(2, false));
    c.op(fsub(40, RZ, 41).pred(3, false));

    // Store M[i, j] = m
    c.op(mov32i(36, 32));
    c.op(imad(52, 34, 36, 1));
    c.op(mov32i(36, 4));
    c.op(imad(52, 52, 36, RZ));
    c.store(sts(52, 40, Width::B32, SMEM_M));

    c.op(iadd_imm(34, 34, 1));
    c.op(mov32i(36, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 36));
    c.back_pred(inv_i_loop, 0, false);
    c.branch_at(skip_inv, c.0.len(), 1, true);
    c.op(bar_sync());

    // --- Step E: All 128 threads (d = tid) compute Q_decay, K_end, scaled K/V, W, U_raw ---
    // Load gamma_last = gamma_smem[31] -> R55
    c.result(lds(55, RZ, Width::B32, SMEM_GAMMA + 31 * 4));
    c.op(mov(34, RZ)); // i = 0..31
    let scale_loop = c.0.len();
    c.op(mov32i(36, 4));
    c.op(imad(52, 34, 36, RZ)); // i * 4
    c.result(lds(42, 52, Width::B32, SMEM_GAMMA)); // g_i
    c.result(lds(43, 52, Width::B32, SMEM_BETA)); // b_i
    emit_exp(&mut c, 44, 42, 36); // eg = exp(g_i)
    c.op(fsub(45, 55, 42));
    emit_exp(&mut c, 45, 45, 36); // e_end = exp(gamma_last - g_i)

    // smem offset = i * 512 + d * 4
    c.op(mov32i(36, 512));
    c.op(imad(37, 34, 36, RZ));
    c.op(mov32i(36, 4));
    c.op(imad(37, 0, 36, 37));
    c.result(lds(40, 37, Width::B32, SMEM_QV)); // Q[i, d]
    c.result(lds(41, 37, Width::B32, SMEM_K)); // K[i, d]

    // Q_decay[i, d] = Q[i, d] * eg -> global q_decay_out
    c.op(fmul(46, 40, 44));
    // K_end[i, d] = K[i, d] * e_end -> global k_end_out
    c.op(fmul(47, 41, 45));
    c.op(mov32i(36, 128));
    c.op(imad(35, 34, 36, 0)); // i * 128 + d
    c.op(mov32i(36, 4));
    c.op(mov(48, 24));
    c.op(mov(49, 25));
    c.op(imad_wide(48, 35, 36, 48));
    c.store(stg(48, 46, Width::B32, Scope::Sys));
    c.op(mov(48, 26));
    c.op(mov(49, 27));
    c.op(imad_wide(48, 35, 36, 48));
    c.store(stg(48, 47, Width::B32, Scope::Sys));

    // Overwrite K_smem[i, d] = K[i, d] * (b_i * eg)
    c.op(fmul(46, 43, 44));
    c.op(fmul(41, 41, 46));
    c.store(sts(37, 41, Width::B32, SMEM_K));

    // Load V[(chunk_t0 + i) * hv + h, d], overwrite QV_smem[i, d] = V * b_i
    c.op(iadd3(38, 32, 34, RZ));
    c.op(imad(38, 38, 4, 8));
    c.op(mov32i(36, 128));
    c.op(imad(38, 38, 36, 0));
    c.op(mov32i(36, 4));
    c.op(mov(48, 14));
    c.op(mov(49, 15));
    c.op(imad_wide(48, 38, 36, 48));
    c.result(ldg(40, 48, Width::B32, Scope::Sys));
    c.op(fmul(40, 40, 43));
    c.store(sts(37, 40, Width::B32, SMEM_QV));

    c.op(iadd_imm(34, 34, 1));
    c.op(mov32i(36, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 36));
    c.back_pred(scale_loop, 0, false);

    // Compute W = M @ K_scaled and U_raw = M @ V_scaled (each thread owns column d)
    c.op(mov32i(36, 4));
    c.op(imad(54, 0, 36, RZ)); // d * 4
    c.op(mov(34, RZ)); // i = 0..31
    let wu_i_loop = c.0.len();
    c.op(mov(40, RZ)); // acc_w
    c.op(mov(41, RZ)); // acc_u
    c.op(mov(35, RZ)); // j = 0..=i
    c.op(mov32i(36, 128));
    c.op(imad(52, 34, 36, RZ)); // m_off = i * 128 (+= 4 each iter)
    c.op(mov(53, 54)); // kv_off = d * 4 (+= 512 each iter)
    let wu_j_loop = c.0.len();
    c.prod(lds(42, 52, Width::B32, SMEM_M), 0, 1);
    c.prod(lds(43, 53, Width::B32, SMEM_K), 1, 1);
    c.prod(lds(44, 53, Width::B32, SMEM_QV), 2, 1);
    c.wait((1 << 0) | (1 << 1), ffma(40, 42, 43, 40), 2);
    c.wait(1 << 2, ffma(41, 42, 44, 41), 4);
    c.alu(iadd_imm(52, 52, 4), 2);
    c.alu(iadd_imm(53, 53, 512), 2);
    c.alu(iadd_imm(35, 35, 1), 4);
    c.alu(isetp_u32(0, Compare::Le, 35, 34), 6);
    c.back_pred(wu_j_loop, 0, false);

    // Store w_out[i, d] and u_raw_out[i, d]
    c.op(mov32i(36, 128));
    c.op(imad(35, 34, 36, 0));
    c.op(mov32i(36, 4));
    c.op(mov(48, 20));
    c.op(mov(49, 21));
    c.op(imad_wide(48, 35, 36, 48));
    c.store(stg(48, 40, Width::B32, Scope::Sys));
    c.op(mov(48, 22));
    c.op(mov(49, 23));
    c.op(imad_wide(48, 35, 36, 48));
    c.store(stg(48, 41, Width::B32, Scope::Sys));

    c.op(iadd_imm(34, 34, 1));
    c.op(mov32i(36, 32));
    c.op(isetp_u32(0, Compare::Lt, 34, 36));
    c.back_pred(wu_i_loop, 0, false);

    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Chunked GDN Stage 2: fused cross-chunk state recurrence + output projection.
/// Keeps `S[h, v, 0..128]` pinned in registers (`R40..R43`) across all chunks,
/// loading `S` once and storing `S` once for the entire prefill sequence.
/// Launch: `grid = [hv, 16, 1]`, `block = [256, 1, 1]` (8 warps per CTA).
pub fn build_gdn_chunk_state_step_cubin() -> (KernelManifest, Vec<u8>) {
    const SMEM_BUF: i32 = 0; // 32 * 128 * 4 = 16384 (reused for W, Q_decay, K_end)
    const SMEM_A: i32 = 16384; // 32 * 32 * 4 = 4096
    const SMEM_U: i32 = 20480; // 8 * 32 * 4 = 1024
    const SMEM_QS: i32 = 21504; // 8 * 32 * 4 = 1024
    const TOTAL_SMEM: u32 = 22528;

    let m = KernelManifest {
        name: "gdn_chunk_state_step".into(),
        params: vec![
            P::ptr("w_buf"),
            P::ptr("u_raw_buf"),
            P::ptr("q_decay_buf"),
            P::ptr("k_end_buf"),
            P::ptr("a_buf"),
            P::ptr("chunk_decay_buf"),
            P::ptr("state"),
            P::ptr("out"),
            P::u32("hv"),
            P::u32("num_chunks"),
        ],
        reg_count: 72,
        static_shared_bytes: TOTAL_SMEM,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 256,
    };
    let mut c = Code::default();
    c.params(&m, &[10, 12, 14, 16, 18, 20, 22, 24, 3, 4]);

    c.result(s2r(0, Special::TidX)); // tid 0..255
    c.result(s2r(1, Special::LaneId)); // lane 0..31
    c.op(shf_r_u32_hi_imm(2, RZ, 5, 0)); // warp 0..7
    c.result(s2r(5, Special::CtaidX)); // h
    c.result(s2r(6, Special::CtaidY)); // cta_y
    c.op(mov32i(34, 8));
    c.op(imad(7, 6, 34, 2)); // v = cta_y * 8 + warp

    c.op(mov32i(34, 128));
    c.op(imad(38, 2, 34, RZ)); // warp_u_base = warp * 128
    c.op(mov32i(34, 16));
    c.op(imad(39, 1, 34, RZ)); // lane_x16 = lane * 16
    c.op(imad(51, 0, 34, RZ)); // tid_x16 = tid * 16
    c.op(mov32i(50, (1.0f32 / 128.0f32.sqrt()).to_bits()));

    // state_ptr = state + ((h * 128 + v) * 32 + lane) * 16 -> R30:31
    c.op(mov32i(34, 128));
    c.op(imad(35, 5, 34, 7));
    c.op(mov32i(34, 32));
    c.op(imad(35, 35, 34, 1));
    c.op(mov32i(34, 16));
    c.op(mov(30, 22));
    c.op(mov(31, 23));
    c.op(imad_wide(30, 35, 34, 30));
    // Load S[h, v, lane*4..+4] ONCE into R40..43
    c.result(ldg(40, 30, Width::B128, Scope::Sys));

    // Preload loop-invariant constants into R64..R66 (eliminates mov32i/imad inside inner loops)
    c.op(mov32i(64, 512));
    c.op(mov32i(65, 32));
    c.op(mov32i(66, 4));

    // Helper closure: cooperatively load 16 KB from base_reg + hc_idx * 16384 into SMEM_BUF
    // Issues all 4 LDG.128 in parallel across scoreboards 0..3 to hide global memory latency.
    let emit_coop_load_16k = |c: &mut Code, base_reg: u8| {
        c.op(mov32i(34, 16384));
        c.op(mov(26, base_reg));
        c.op(mov(27, base_reg + 1));
        c.op(imad_wide(26, 9, 34, 26));
        c.op(mov32i(34, 1));
        c.op(imad_wide(26, 51, 34, 26)); // + tid * 16
        c.prod(ldg_off(44, 26, Width::B128, Scope::Sys, 0), 0, 1);
        c.prod(ldg_off(52, 26, Width::B128, Scope::Sys, 4096), 1, 1);
        c.prod(ldg_off(56, 26, Width::B128, Scope::Sys, 8192), 2, 1);
        c.prod(ldg_off(60, 26, Width::B128, Scope::Sys, 12288), 3, 1);
        c.wait(1 << 0, sts(51, 44, Width::B128, SMEM_BUF), 2);
        c.wait(1 << 1, sts(51, 52, Width::B128, SMEM_BUF + 4096), 2);
        c.wait(1 << 2, sts(51, 56, Width::B128, SMEM_BUF + 8192), 2);
        c.wait(1 << 3, nop(), 2);
        c.store(sts(51, 60, Width::B128, SMEM_BUF + 12288));
    };

    // Main chunk loop: chunk = 0..num_chunks
    c.op(mov(8, RZ)); // chunk = 0
    c.op(isetp_u32(0, Compare::Lt, 8, 4));
    let skip_all = c.0.len();
    c.op(nop());

    let chunk_loop = c.0.len();
    c.op(imad(9, 5, 4, 8)); // hc_idx = h * num_chunks + chunk

    // 1. Load W[h, chunk] into SMEM_BUF and A[h, chunk] into SMEM_A
    emit_coop_load_16k(&mut c, 10);
    c.op(mov32i(34, 4096));
    c.op(mov(26, 18));
    c.op(mov(27, 19));
    c.op(imad_wide(26, 9, 34, 26));
    c.op(mov32i(34, 1));
    c.op(imad_wide(26, 51, 34, 26));
    c.result(ldg(44, 26, Width::B128, Scope::Sys));
    c.store(sts(51, 44, Width::B128, SMEM_A));
    c.op(bar_sync());

    // 2. Compute u[i] = U_raw[h, chunk, i, v] - dot(W[i, :], S[v, :]) for i = 0..31
    // Base pointer for u_raw[h, chunk, 0, v] -> R26:27
    c.op(mov32i(34, 16384));
    c.op(mov(26, 12));
    c.op(mov(27, 13));
    c.op(imad_wide(26, 9, 34, 26));
    c.op(mov32i(34, 4));
    c.op(imad_wide(26, 7, 34, 26)); // + v * 4
    c.op(isetp_u32(1, Compare::Eq, 1, RZ)); // P1 = (lane == 0)

    c.op(mov(32, RZ)); // i = 0
    c.op(mov(35, 39)); // w_smem_off = lane * 16 (+= 512 each iter)
    c.op(mov(52, 38)); // u_smem_off = warp * 128 (+= 4 each iter)
    c.op(mov32i(53, 1));
    let u_loop = c.0.len();
    c.prod(lds(44, 35, Width::B128, SMEM_BUF), 0, 1);
    c.prod(ldg(48, 26, Width::B32, Scope::Sys).pred(1, false), 1, 1);
    c.wait(1 << 0, fmul(36, 40, 44), 6);
    c.alu(ffma(36, 41, 45, 36), 6);
    c.alu(ffma(36, 42, 46, 36), 6);
    c.alu(ffma(36, 43, 47, 36), 6);
    c.alu(iadd_imm(35, 35, 512), 2);
    warp_sum(&mut c, 36, 37);
    // Lane 0 subtracts ws from U_raw[i, v], stores to SMEM_U[warp][i]
    c.wait(1 << 1, fsub(48, 48, 36), 6);
    c.store(sts(52, 48, Width::B32, SMEM_U).pred(1, false));
    c.alu(iadd_imm(52, 52, 4), 4);
    c.alu(imad_wide(26, 64, 53, 26), 6); // u_raw_ptr += 512
    c.alu(iadd_imm(32, 32, 1), 4);
    c.alu(isetp_u32(0, Compare::Lt, 32, 65), 6);
    c.back_pred(u_loop, 0, false);
    c.op(bar_sync());

    // 3. Load Q_decay[h, chunk] into SMEM_BUF
    emit_coop_load_16k(&mut c, 14);
    c.op(bar_sync());

    // 4a. Compute qs[i] = dot(Q_decay[i, :], S[v, :]) -> SMEM_QS[warp][i]
    c.op(mov(32, RZ)); // i = 0
    c.op(mov(35, 39)); // q_smem_off = lane * 16 (+= 512 each iter)
    c.op(mov(52, 38)); // qs_smem_off = warp * 128 (+= 4 each iter)
    let qs_loop = c.0.len();
    c.prod(lds(44, 35, Width::B128, SMEM_BUF), 0, 1);
    c.wait(1 << 0, fmul(36, 40, 44), 6);
    c.alu(ffma(36, 41, 45, 36), 6);
    c.alu(ffma(36, 42, 46, 36), 6);
    c.alu(ffma(36, 43, 47, 36), 6);
    c.alu(iadd_imm(35, 35, 512), 2);
    warp_sum(&mut c, 36, 37);
    c.store(sts(52, 36, Width::B32, SMEM_QS).pred(1, false));
    c.alu(iadd_imm(52, 52, 4), 4);
    c.alu(iadd_imm(32, 32, 1), 4);
    c.alu(isetp_u32(0, Compare::Lt, 32, 65), 6);
    c.back_pred(qs_loop, 0, false);
    c.op(bar_sync());

    // 4b. Parallel output across 32 lanes: lane = token i in 0..31!
    // Unrolled by 4 using LDS.128 on both SMEM_A[lane, j..+4] and SMEM_U[warp, j..+4] (8 iters).
    c.op(imad(35, 1, 66, 38)); // warp * 128 + lane * 4
    c.result(lds(36, 35, Width::B32, SMEM_QS));
    c.op(mov32i(34, 128));
    c.op(imad(35, 1, 34, RZ)); // a_off = lane * 128 (+= 16 each iter)
    c.op(mov(37, 38)); // u_off = warp * 128 (+= 16 each iter)
    c.op(mov(33, RZ)); // iter = 0..8
    c.op(mov32i(53, 8));
    let out_j_loop = c.0.len();
    c.prod(lds(56, 35, Width::B128, SMEM_A), 0, 1);
    c.prod(lds(60, 37, Width::B128, SMEM_U), 1, 1);
    c.wait((1 << 0) | (1 << 1), ffma(36, 56, 60, 36), 6);
    c.alu(ffma(36, 57, 61, 36), 6);
    c.alu(ffma(36, 58, 62, 36), 6);
    c.alu(ffma(36, 59, 63, 36), 6);
    c.alu(iadd_imm(35, 35, 16), 2);
    c.alu(iadd_imm(37, 37, 16), 2);
    c.alu(iadd_imm(33, 33, 1), 4);
    c.alu(isetp_u32(0, Compare::Lt, 33, 53), 6);
    c.back_pred(out_j_loop, 0, false);

    c.op(fmul(36, 36, 50)); // * inv_sqrt_128
    // Store out[((chunk * 32 + lane) * hv + h) * 128 + v]
    c.op(imad(35, 8, 65, 1)); // chunk * 32 + lane
    c.op(imad(35, 35, 3, 5)); // * hv + h
    c.op(mov32i(34, 128));
    c.op(imad(35, 35, 34, 7)); // * 128 + v
    c.op(mov(26, 24));
    c.op(mov(27, 25));
    c.op(imad_wide(26, 35, 66, 26));
    c.store(stg(26, 36, Width::B32, Scope::Sys));
    c.op(bar_sync());

    // 5. Load K_end[h, chunk] into SMEM_BUF
    emit_coop_load_16k(&mut c, 16);
    c.op(bar_sync());

    // 6. State update: S = chunk_decay * S + sum_{j=0..31} u[j] * K_end[j, lane*4..+4]
    c.op(mov(26, 20));
    c.op(mov(27, 21));
    c.op(imad_wide(26, 9, 66, 26));
    c.result(ldg(48, 26, Width::B32, Scope::Sys)); // chunk_decay
    c.alu(fmul(40, 40, 48), 1);
    c.alu(fmul(41, 41, 48), 1);
    c.alu(fmul(42, 42, 48), 1);
    c.alu(fmul(43, 43, 48), 4);

    c.op(mov(33, RZ)); // j = 0..31
    c.op(mov(35, 38)); // u_off = warp * 128 (+= 4 each iter)
    c.op(mov(37, 39)); // k_off = lane * 16 (+= 512 each iter)
    let state_j_loop = c.0.len();
    c.prod(lds(48, 35, Width::B32, SMEM_U), 0, 1);
    c.prod(lds(44, 37, Width::B128, SMEM_BUF), 1, 1);
    c.wait((1 << 0) | (1 << 1), ffma(40, 48, 44, 40), 1);
    c.alu(ffma(41, 48, 45, 41), 1);
    c.alu(ffma(42, 48, 46, 42), 1);
    c.alu(ffma(43, 48, 47, 43), 2);
    c.alu(iadd_imm(35, 35, 4), 2);
    c.alu(iadd_imm(37, 37, 512), 2);
    c.alu(iadd_imm(33, 33, 1), 4);
    c.alu(isetp_u32(0, Compare::Lt, 33, 65), 6);
    c.back_pred(state_j_loop, 0, false);
    c.op(bar_sync());

    // Next chunk
    c.op(iadd_imm(8, 8, 1));
    c.op(isetp_u32(0, Compare::Lt, 8, 4));
    c.back_pred(chunk_loop, 0, false);

    c.branch_at(skip_all, c.0.len(), 0, true);

    // Store final S[h, v, lane*4..+4] ONCE to global memory
    c.store(stg(30, 40, Width::B128, Scope::Sys));
    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Unpack packed per-token `(qkv, gates)` rows from `HybridModel` / `Qwen4Model`
/// into contiguous `(q, k, v, g, beta)` tensors consumed by `gdn_chunk_wy_prep_mod`.
///
/// Converts `alpha = exp(g)` back to `g = ln(max(alpha, 1e-30))` via `MUFU.LG2 * LN_2`.
/// Launch: `grid = [seq_len, 2 * hk + hv, 1]`, `block = [128, 1, 1]`.
pub fn build_gdn_unpack_qkv_gates_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "gdn_unpack_qkv_gates".into(),
        params: vec![
            P::ptr("qkv_src"),
            P::ptr("gates_src"),
            P::ptr("q_dst"),
            P::ptr("k_dst"),
            P::ptr("v_dst"),
            P::ptr("g_dst"),
            P::ptr("beta_dst"),
            P::u32("qkv_stride"),
            P::u32("gates_stride"),
            P::u32("hk"),
            P::u32("hv"),
            P::u32("interleaved"),
        ],
        reg_count: 48,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 128,
    };
    let mut c = Code::default();
    // qkv: R10:11, gates: R12:13, q: R14:15, k: R16:17, v: R18:19, g: R20:21, beta: R22:23
    // qkv_stride: R3, gates_stride: R4, hk: R5, hv: R6, interleaved: R7
    c.params(&m, &[10, 12, 14, 16, 18, 20, 22, 3, 4, 5, 6, 7]);

    c.result(s2r(0, Special::TidX)); // d in 0..127
    c.result(s2r(1, Special::CtaidX)); // t in 0..seq_len-1
    c.result(s2r(2, Special::CtaidY)); // slot in 0..(2*hk + hv - 1)

    // src_idx = t * qkv_stride + slot * 128 + d
    c.op(mov32i(30, 128));
    c.op(imad(8, 1, 3, 0)); // t * qkv_stride + d
    c.op(imad(8, 2, 30, 8)); // + slot * 128
    c.op(mov32i(31, 4));
    c.op(mov(24, 10));
    c.op(mov(25, 11));
    c.op(imad_wide(24, 8, 31, 24));
    c.result(ldg(28, 24, Width::B32, Scope::Sys)); // val = qkv_src[src_idx]

    // Branch 1: slot < hk -> Q
    c.op(isetp_u32(0, Compare::Lt, 2, 5));
    let not_q = c.0.len();
    c.op(nop());
    // dst_idx = (t * hk + slot) * 128 + d
    c.op(imad(9, 1, 5, 2));
    c.op(imad(9, 9, 30, 0));
    c.op(mov(26, 14));
    c.op(mov(27, 15));
    c.op(imad_wide(26, 9, 31, 26));
    c.store(stg(26, 28, Width::B32, Scope::Sys));
    c.op(exit());
    c.branch_at(not_q, c.0.len(), 0, true);

    // Branch 2: slot < 2 * hk -> K
    c.op(iadd3(8, 5, 5, RZ)); // 2 * hk
    c.op(isetp_u32(0, Compare::Lt, 2, 8));
    let not_k = c.0.len();
    c.op(nop());
    // kh = slot - hk
    c.op(lop3(9, 5, RZ, RZ, 0x0f));
    c.op(iadd_imm(9, 9, 1)); // -hk
    c.op(iadd3(9, 2, 9, RZ)); // kh
    c.op(imad(9, 1, 5, 9)); // t * hk + kh
    c.op(imad(9, 9, 30, 0)); // * 128 + d
    c.op(mov(26, 16));
    c.op(mov(27, 17));
    c.op(imad_wide(26, 9, 31, 26));
    c.store(stg(26, 28, Width::B32, Scope::Sys));
    c.op(exit());
    c.branch_at(not_k, c.0.len(), 0, true);

    // Branch 3: V (h = slot - 2 * hk)
    c.op(lop3(9, 8, RZ, RZ, 0x0f));
    c.op(iadd_imm(9, 9, 1)); // -(2 * hk)
    c.op(iadd3(8, 2, 9, RZ)); // h in 0..hv-1
    c.op(imad(9, 1, 6, 8)); // th_idx = t * hv + h
    c.op(imad(32, 9, 30, 0)); // * 128 + d
    c.op(mov(26, 18));
    c.op(mov(27, 19));
    c.op(imad_wide(26, 32, 31, 26));
    c.store(stg(26, 28, Width::B32, Scope::Sys));

    // Only tid == 0 converts gates[t, h] -> (g_dst[th_idx], beta_dst[th_idx])
    c.op(isetp_u32(0, Compare::Ne, 0, RZ));
    c.op(exit().pred(0, false));

    // Compute alpha_idx and beta_idx based on interleaved flag (CTA-uniform)
    c.op(imad(33, 1, 4, RZ)); // t * gates_stride
    c.op(isetp_u32(1, Compare::Ne, 7, RZ)); // P1 = (interleaved != 0)
    // interleaved: alpha_idx = t*gates_stride + 2*h, beta_idx = alpha_idx + 1
    // split:       alpha_idx = t*gates_stride + h,   beta_idx = alpha_idx + hv
    let is_split = c.0.len();
    c.op(nop());
    c.op(iadd3(34, 8, 8, 33)); // alpha_idx = t*gates_stride + 2*h
    c.op(iadd_imm(35, 34, 1)); // beta_idx = alpha_idx + 1
    let load_gates = c.0.len();
    c.op(nop());
    c.branch_at(is_split, c.0.len(), 1, true);
    c.op(iadd3(34, 33, 8, RZ)); // alpha_idx = t*gates_stride + h
    c.op(iadd3(35, 34, 6, RZ)); // beta_idx = alpha_idx + hv
    c.branch_at(load_gates, c.0.len(), 7, false);

    c.op(mov(24, 12));
    c.op(mov(25, 13));
    c.op(imad_wide(24, 34, 31, 24));
    c.op(mov(26, 12));
    c.op(mov(27, 13));
    c.op(imad_wide(26, 35, 31, 26));
    c.result(ldg(36, 24, Width::B32, Scope::Sys)); // alpha = exp(g)
    c.result(ldg(37, 26, Width::B32, Scope::Sys)); // beta

    // Clamp alpha >= 1e-30, then g = log2(alpha) * LN_2
    c.op(mov32i(38, 1e-30f32.to_bits()));
    c.op(fmnmx(36, 36, 38, true));
    c.result(mufu(36, 36, Mufu::Lg2));
    c.op(mov32i(38, std::f32::consts::LN_2.to_bits()));
    c.op(fmul(36, 36, 38));

    c.op(mov(24, 20));
    c.op(mov(25, 21));
    c.op(imad_wide(24, 9, 31, 24));
    c.store(stg(24, 36, Width::B32, Scope::Sys));

    c.op(mov(26, 22));
    c.op(mov(27, 23));
    c.op(imad_wide(26, 9, 31, 26));
    c.store(stg(26, 37, Width::B32, Scope::Sys));

    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Reusable GPU workspace for chunked GDN prefill.
pub struct GdnChunkedWorkspace {
    pub num_chunks: usize,
    pub w_buf: DeviceBuffer,
    pub u_raw_buf: DeviceBuffer,
    pub q_decay_buf: DeviceBuffer,
    pub k_end_buf: DeviceBuffer,
    pub a_buf: DeviceBuffer,
    pub chunk_decay_buf: DeviceBuffer,
}

impl GdnChunkedWorkspace {
    pub fn new(ctx: &CudaContext, cfg: GdnChunkConfig, max_seq_len: usize) -> Result<Self, RuntimeError> {
        cfg.validate()?;
        let num_chunks = max_seq_len.div_ceil(GDN_CHUNK_SIZE).max(1);
        let hv = cfg.num_v_heads;
        let mat_bytes = hv * num_chunks * GDN_CHUNK_SIZE * GDN_HEAD_DIM * 4;
        let a_bytes = hv * num_chunks * GDN_CHUNK_SIZE * GDN_CHUNK_SIZE * 4;
        let cd_bytes = hv * num_chunks * 4;
        Ok(Self {
            num_chunks,
            w_buf: ctx.alloc(mat_bytes)?,
            u_raw_buf: ctx.alloc(mat_bytes)?,
            q_decay_buf: ctx.alloc(mat_bytes)?,
            k_end_buf: ctx.alloc(mat_bytes)?,
            a_buf: ctx.alloc(a_bytes)?,
            chunk_decay_buf: ctx.alloc(cd_bytes)?,
        })
    }
}

/// Reusable unpacked buffers + WY workspace for production `HybridModel` / `Qwen4Model` prefill.
#[allow(dead_code)]
pub struct GdnChunkedPrefillBuffers {
    pub max_seq_len: usize,
    pub q: DeviceBuffer,
    pub k: DeviceBuffer,
    pub v: DeviceBuffer,
    pub g: DeviceBuffer,
    pub beta: DeviceBuffer,
    pub ws: GdnChunkedWorkspace,
}

#[allow(dead_code)]
impl GdnChunkedPrefillBuffers {
    pub fn new(
        ctx: &CudaContext,
        cfg: GdnChunkConfig,
        max_seq_len: usize,
    ) -> Result<Self, RuntimeError> {
        cfg.validate()?;
        let len = max_seq_len.max(GDN_CHUNK_SIZE);
        let ws = GdnChunkedWorkspace::new(ctx, cfg, len)?;
        Ok(Self {
            max_seq_len: len,
            q: ctx.alloc(len * cfg.num_k_heads * GDN_HEAD_DIM * 4)?,
            k: ctx.alloc(len * cfg.num_k_heads * GDN_HEAD_DIM * 4)?,
            v: ctx.alloc(len * cfg.num_v_heads * GDN_HEAD_DIM * 4)?,
            g: ctx.alloc(len * cfg.num_v_heads * 4)?,
            beta: ctx.alloc(len * cfg.num_v_heads * 4)?,
            ws,
        })
    }
}

/// V100 GPU runner holding both the chunkwise parallel WY kernels and the
/// token-by-token sequential GPU baseline kernel.
pub struct GdnChunkedRunner {
    seq_step: CudaFunction,
    #[allow(dead_code)]
    seq_step_mod: CudaFunction,
    wy_prep: CudaFunction,
    #[allow(dead_code)]
    wy_prep_mod: CudaFunction,
    state_step: CudaFunction,
    #[allow(dead_code)]
    unpack_qkv_gates: CudaFunction,
}

impl GdnChunkedRunner {
    pub fn new(ctx: &CudaContext) -> Result<Self, RuntimeError> {
        let load = |(m, b): (KernelManifest, Vec<u8>)| {
            // SAFETY: complete SM70 ELF generated by workspace emitter.
            unsafe { ctx.load_trusted_cubin(&b) }?.get_function(&m.name)
        };
        Ok(Self {
            seq_step: load(build_gdn_seq_step_cubin())?,
            seq_step_mod: load(build_gdn_seq_step_mod_cubin())?,
            wy_prep: load(build_gdn_chunk_wy_prep_cubin())?,
            wy_prep_mod: load(build_gdn_chunk_wy_prep_mod_cubin())?,
            state_step: load(build_gdn_chunk_state_step_cubin())?,
            unpack_qkv_gates: load(build_gdn_unpack_qkv_gates_cubin())?,
        })
    }

    /// Launch token-by-token sequential GPU recurrence for `seq_len` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_sequential(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        seq_len: usize,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        g: &DeviceBuffer,
        beta: &DeviceBuffer,
        state: &DeviceBuffer,
        out: &DeviceBuffer,
    ) -> Result<(), RuntimeError> {
        cfg.validate()?;
        let (qp, kp, vp, gp, bp, sp, op) = (
            q.device_ptr(),
            k.device_ptr(),
            v.device_ptr(),
            g.device_ptr(),
            beta.device_ptr(),
            state.device_ptr(),
            out.device_ptr(),
        );
        let hk = cfg.num_k_heads as u32;
        let hv = cfg.num_v_heads as u32;
        let group = cfg.group_size() as u32;
        for t in 0..seq_len {
            let t32 = t as u32;
            let mut args = [
                ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
                ptr::from_ref(&kp).cast_mut().cast(),
                ptr::from_ref(&vp).cast_mut().cast(),
                ptr::from_ref(&gp).cast_mut().cast(),
                ptr::from_ref(&bp).cast_mut().cast(),
                ptr::from_ref(&sp).cast_mut().cast(),
                ptr::from_ref(&op).cast_mut().cast(),
                ptr::from_ref(&hk).cast_mut().cast(),
                ptr::from_ref(&hv).cast_mut().cast(),
                ptr::from_ref(&group).cast_mut().cast(),
                ptr::from_ref(&t32).cast_mut().cast(),
            ];
            unsafe {
                self.seq_step
                    .launch([hv, 16, 1], [256, 1, 1], 0, stream.as_raw(), &mut args)?;
            }
        }
        Ok(())
    }

    /// Launch 2-stage Chunkwise Parallel WY GDN prefill for `padded_len = num_chunks * 32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_chunked(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        num_chunks: usize,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        g: &DeviceBuffer,
        beta: &DeviceBuffer,
        state: &DeviceBuffer,
        out: &DeviceBuffer,
        ws: &GdnChunkedWorkspace,
    ) -> Result<(), RuntimeError> {
        cfg.validate()?;
        if num_chunks == 0 || num_chunks > ws.num_chunks {
            return Err(RuntimeError::InvalidArg("num_chunks exceeds workspace capacity"));
        }
        let (qp, kp, vp, gp, bp) = (
            q.device_ptr(),
            k.device_ptr(),
            v.device_ptr(),
            g.device_ptr(),
            beta.device_ptr(),
        );
        let (wp, up, qdp, kep, ap, cdp) = (
            ws.w_buf.device_ptr(),
            ws.u_raw_buf.device_ptr(),
            ws.q_decay_buf.device_ptr(),
            ws.k_end_buf.device_ptr(),
            ws.a_buf.device_ptr(),
            ws.chunk_decay_buf.device_ptr(),
        );
        let (sp, op) = (state.device_ptr(), out.device_ptr());
        let hk = cfg.num_k_heads as u32;
        let hv = cfg.num_v_heads as u32;
        let group = cfg.group_size() as u32;
        let nc = num_chunks as u32;

        let mut prep_args = [
            ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&gp).cast_mut().cast(),
            ptr::from_ref(&bp).cast_mut().cast(),
            ptr::from_ref(&wp).cast_mut().cast(),
            ptr::from_ref(&up).cast_mut().cast(),
            ptr::from_ref(&qdp).cast_mut().cast(),
            ptr::from_ref(&kep).cast_mut().cast(),
            ptr::from_ref(&ap).cast_mut().cast(),
            ptr::from_ref(&cdp).cast_mut().cast(),
            ptr::from_ref(&hk).cast_mut().cast(),
            ptr::from_ref(&hv).cast_mut().cast(),
            ptr::from_ref(&group).cast_mut().cast(),
            ptr::from_ref(&nc).cast_mut().cast(),
        ];
        unsafe {
            self.wy_prep
                .launch([nc, hv, 1], [128, 1, 1], 0, stream.as_raw(), &mut prep_args)?;
        }

        let mut step_args = [
            ptr::from_ref(&wp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&up).cast_mut().cast(),
            ptr::from_ref(&qdp).cast_mut().cast(),
            ptr::from_ref(&kep).cast_mut().cast(),
            ptr::from_ref(&ap).cast_mut().cast(),
            ptr::from_ref(&cdp).cast_mut().cast(),
            ptr::from_ref(&sp).cast_mut().cast(),
            ptr::from_ref(&op).cast_mut().cast(),
            ptr::from_ref(&hv).cast_mut().cast(),
            ptr::from_ref(&nc).cast_mut().cast(),
        ];
        unsafe {
            self.state_step
                .launch([hv, 16, 1], [256, 1, 1], 0, stream.as_raw(), &mut step_args)?;
        }
        Ok(())
    }

    /// Unpack per-token `(qkv, gates)` rows into contiguous `(q, k, v, g, beta)` buffers.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_unpack_qkv_gates(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        seq_len: usize,
        qkv_src_ptr: u64,
        gates_src_ptr: u64,
        qkv_stride: u32,
        gates_stride: u32,
        interleaved_gates: bool,
        bufs: &GdnChunkedPrefillBuffers,
    ) -> Result<(), RuntimeError> {
        cfg.validate()?;
        if seq_len == 0 || seq_len > bufs.max_seq_len {
            return Err(RuntimeError::InvalidArg(
                "seq_len exceeds GdnChunkedPrefillBuffers capacity",
            ));
        }
        let (qp, kp, vp, gp, bp) = (
            bufs.q.device_ptr(),
            bufs.k.device_ptr(),
            bufs.v.device_ptr(),
            bufs.g.device_ptr(),
            bufs.beta.device_ptr(),
        );
        let hk = cfg.num_k_heads as u32;
        let hv = cfg.num_v_heads as u32;
        let inter = u32::from(interleaved_gates);
        let mut args = [
            ptr::from_ref(&qkv_src_ptr).cast_mut().cast::<c_void>(),
            ptr::from_ref(&gates_src_ptr).cast_mut().cast(),
            ptr::from_ref(&qp).cast_mut().cast(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&gp).cast_mut().cast(),
            ptr::from_ref(&bp).cast_mut().cast(),
            ptr::from_ref(&qkv_stride).cast_mut().cast(),
            ptr::from_ref(&gates_stride).cast_mut().cast(),
            ptr::from_ref(&hk).cast_mut().cast(),
            ptr::from_ref(&hv).cast_mut().cast(),
            ptr::from_ref(&inter).cast_mut().cast(),
        ];
        unsafe {
            self.unpack_qkv_gates.launch(
                [seq_len as u32, 2 * hk + hv, 1],
                [128, 1, 1],
                0,
                stream.as_raw(),
                &mut args,
            )?;
        }
        Ok(())
    }

    /// Launch 2-stage Chunkwise Parallel WY GDN prefill using modulo K-head mapping (`kh = h % hk`)
    /// directly onto raw `state_ptr` (`[hv, 128, 128]`) and `out_ptr` (`[num_chunks*32, hv, 128]`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_chunked_mod_raw(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        num_chunks: usize,
        bufs: &GdnChunkedPrefillBuffers,
        state_ptr: u64,
        out_ptr: u64,
    ) -> Result<(), RuntimeError> {
        cfg.validate()?;
        if num_chunks == 0 || num_chunks > bufs.ws.num_chunks {
            return Err(RuntimeError::InvalidArg("num_chunks exceeds workspace capacity"));
        }
        let (qp, kp, vp, gp, bp) = (
            bufs.q.device_ptr(),
            bufs.k.device_ptr(),
            bufs.v.device_ptr(),
            bufs.g.device_ptr(),
            bufs.beta.device_ptr(),
        );
        let (wp, up, qdp, kep, ap, cdp) = (
            bufs.ws.w_buf.device_ptr(),
            bufs.ws.u_raw_buf.device_ptr(),
            bufs.ws.q_decay_buf.device_ptr(),
            bufs.ws.k_end_buf.device_ptr(),
            bufs.ws.a_buf.device_ptr(),
            bufs.ws.chunk_decay_buf.device_ptr(),
        );
        let hk = cfg.num_k_heads as u32;
        let hv = cfg.num_v_heads as u32;
        let group = cfg.group_size() as u32;
        let nc = num_chunks as u32;

        let mut prep_args = [
            ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&kp).cast_mut().cast(),
            ptr::from_ref(&vp).cast_mut().cast(),
            ptr::from_ref(&gp).cast_mut().cast(),
            ptr::from_ref(&bp).cast_mut().cast(),
            ptr::from_ref(&wp).cast_mut().cast(),
            ptr::from_ref(&up).cast_mut().cast(),
            ptr::from_ref(&qdp).cast_mut().cast(),
            ptr::from_ref(&kep).cast_mut().cast(),
            ptr::from_ref(&ap).cast_mut().cast(),
            ptr::from_ref(&cdp).cast_mut().cast(),
            ptr::from_ref(&hk).cast_mut().cast(),
            ptr::from_ref(&hv).cast_mut().cast(),
            ptr::from_ref(&group).cast_mut().cast(),
            ptr::from_ref(&nc).cast_mut().cast(),
        ];
        unsafe {
            self.wy_prep_mod
                .launch([nc, hv, 1], [128, 1, 1], 0, stream.as_raw(), &mut prep_args)?;
        }

        let mut step_args = [
            ptr::from_ref(&wp).cast_mut().cast::<c_void>(),
            ptr::from_ref(&up).cast_mut().cast(),
            ptr::from_ref(&qdp).cast_mut().cast(),
            ptr::from_ref(&kep).cast_mut().cast(),
            ptr::from_ref(&ap).cast_mut().cast(),
            ptr::from_ref(&cdp).cast_mut().cast(),
            ptr::from_ref(&state_ptr).cast_mut().cast(),
            ptr::from_ref(&out_ptr).cast_mut().cast(),
            ptr::from_ref(&hv).cast_mut().cast(),
            ptr::from_ref(&nc).cast_mut().cast(),
        ];
        unsafe {
            self.state_step
                .launch([hv, 16, 1], [256, 1, 1], 0, stream.as_raw(), &mut step_args)?;
        }
        Ok(())
    }

    /// Launch sequential modulo-head GDN recurrence for token indices `start_t..end_t`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_sequential_mod_range_raw(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        start_t: usize,
        end_t: usize,
        bufs: &GdnChunkedPrefillBuffers,
        state_ptr: u64,
        out_ptr: u64,
    ) -> Result<(), RuntimeError> {
        cfg.validate()?;
        let (qp, kp, vp, gp, bp) = (
            bufs.q.device_ptr(),
            bufs.k.device_ptr(),
            bufs.v.device_ptr(),
            bufs.g.device_ptr(),
            bufs.beta.device_ptr(),
        );
        let hk = cfg.num_k_heads as u32;
        let hv = cfg.num_v_heads as u32;
        let group = cfg.group_size() as u32;
        for t in start_t..end_t {
            let t32 = t as u32;
            let mut args = [
                ptr::from_ref(&qp).cast_mut().cast::<c_void>(),
                ptr::from_ref(&kp).cast_mut().cast(),
                ptr::from_ref(&vp).cast_mut().cast(),
                ptr::from_ref(&gp).cast_mut().cast(),
                ptr::from_ref(&bp).cast_mut().cast(),
                ptr::from_ref(&state_ptr).cast_mut().cast(),
                ptr::from_ref(&out_ptr).cast_mut().cast(),
                ptr::from_ref(&hk).cast_mut().cast(),
                ptr::from_ref(&hv).cast_mut().cast(),
                ptr::from_ref(&group).cast_mut().cast(),
                ptr::from_ref(&t32).cast_mut().cast(),
            ];
            unsafe {
                self.seq_step_mod
                    .launch([hv, 16, 1], [256, 1, 1], 0, stream.as_raw(), &mut args)?;
            }
        }
        Ok(())
    }

    /// Production auto-routing GDN recurrence for packed `(qkv, gates)` prefill blocks:
    /// - Uses SM70 SASS Chunkwise Parallel WY (`C=32`) for all full chunks (`seq_len / 32`).
    /// - Seamlessly finishes any remainder (`seq_len % 32`) or short prompt (`seq_len < 32`)
    ///   with exact sequential modulo-head recurrence without padding state drift.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_packed_auto_raw(
        &self,
        stream: &CudaStream,
        cfg: GdnChunkConfig,
        seq_len: usize,
        qkv_src_ptr: u64,
        gates_src_ptr: u64,
        qkv_stride: u32,
        gates_stride: u32,
        interleaved_gates: bool,
        bufs: &GdnChunkedPrefillBuffers,
        state_ptr: u64,
        out_ptr: u64,
    ) -> Result<(), RuntimeError> {
        self.launch_unpack_qkv_gates(
            stream,
            cfg,
            seq_len,
            qkv_src_ptr,
            gates_src_ptr,
            qkv_stride,
            gates_stride,
            interleaved_gates,
            bufs,
        )?;
        let full_chunks = seq_len / GDN_CHUNK_SIZE;
        let full_len = full_chunks * GDN_CHUNK_SIZE;
        if full_chunks > 0 {
            self.launch_chunked_mod_raw(stream, cfg, full_chunks, bufs, state_ptr, out_ptr)?;
        }
        if full_len < seq_len {
            self.launch_sequential_mod_range_raw(
                stream, cfg, full_len, seq_len, bufs, state_ptr, out_ptr,
            )?;
        }
        Ok(())
    }

    /// Time a closure on the CUDA stream (median of `iters` runs after `warmups`).
    pub fn bench_ms(
        stream: &CudaStream,
        warmups: usize,
        iters: usize,
        mut f: impl FnMut() -> Result<(), RuntimeError>,
    ) -> Result<f64, RuntimeError> {
        for _ in 0..warmups {
            f()?;
        }
        stream.synchronize()?;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let timer = CudaTimer::start(stream)?;
            f()?;
            samples.push(f64::from(timer.elapsed_ms()?));
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[samples.len() / 2])
    }
}
