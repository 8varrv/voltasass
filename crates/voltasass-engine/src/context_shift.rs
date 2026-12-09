//! llama.cpp-style Context Shifting PoC for Tesla V100 (SM70).
//!
//! Preserves the first `n_keep` attention-sink tokens (`0..n_keep`), discards
//! `n_discard` middle tokens (`n_keep..n_keep + n_discard`), shifts surviving
//! tail tokens `[n_keep + n_discard .. seq_len)` left into `[n_keep .. new_seq_len)`,
//! and applies a negative delta RoPE rotation (`-n_discard`) in-place to the
//! surviving K cache (copying V verbatim without rotation).
//!
//! Supports:
//! - Contiguous FP32 head-major KV (`[hkv, capacity, 128]`) via native SM70 SASS
//!   kernel `ctx_shift_f32_head_major` with non-overlapping wave scheduling.
//! - Paged FP16 (`[num_pages, hkv, 128, 128]`), Paged INT8-G64, and Paged Q4_0-G64
//!   KV caches with page-table addressing across 128-token page boundaries.

use std::{ffi::c_void, ptr};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam as P,
};
use voltasass_runtime::{CudaContext, CudaFunction, CudaStream, DeviceBuffer, RuntimeError};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub const CTX_HEAD_DIM: usize = 128;
pub const CTX_HEAD_DIM_D256: usize = 256;
pub const CTX_ROTARY_DIM_64: usize = 64;
pub const CTX_PAGE_TOKENS: usize = 128;

/// Production Context Shifting policy: preserves the first `n_keep` sink tokens
/// and discards `n_discard` middle tokens (or half of the evictable span when `n_discard == 0`)
/// whenever `seq_len >= capacity`.
#[derive(Clone, Copy, Debug)]
pub struct ContextShiftPolicy {
    pub n_keep: usize,
    pub n_discard: usize,
    pub rope_base: f64,
}

impl ContextShiftPolicy {
    pub fn new(n_keep: usize, n_discard: usize, rope_base: f64) -> Self {
        Self {
            n_keep,
            n_discard,
            rope_base,
        }
    }

    /// Default policy for `HybridModel` (Qwen3.5-27B) / `Qwen4Model` Full Attention layers
    /// (`rope_base = 1e7`, automatic 50% discard when `n_discard == 0`).
    pub fn hybrid_default(n_keep: usize) -> Self {
        Self {
            n_keep,
            n_discard: 0,
            rope_base: 1e7,
        }
    }

    /// Build a `ContextShiftPlan` if `seq_len >= capacity`, or return `Ok(None)` if
    /// there is still room in the KV cache.
    pub fn plan_if_needed(
        &self,
        seq_len: usize,
        capacity: usize,
    ) -> Result<Option<ContextShiftPlan>, RuntimeError> {
        if seq_len < capacity {
            return Ok(None);
        }
        self.plan_force(seq_len).map(Some)
    }

    /// Build a `ContextShiftPlan` unconditionally for `seq_len`.
    pub fn plan_force(&self, seq_len: usize) -> Result<ContextShiftPlan, RuntimeError> {
        let avail = seq_len.saturating_sub(self.n_keep);
        if avail == 0 {
            return Err(RuntimeError::InvalidArg(
                "n_keep must be strictly less than seq_len to shift context",
            ));
        }
        let discard = if self.n_discard == 0 {
            (avail / 2).max(1)
        } else {
            self.n_discard.min(avail)
        };
        ContextShiftPlan::build(seq_len, self.n_keep, discard)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextShiftWave {
    pub src_start: usize,
    pub dst_start: usize,
    pub len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextShiftPlan {
    pub n_keep: usize,
    pub n_discard: usize,
    pub old_seq_len: usize,
    pub new_seq_len: usize,
    pub waves: Vec<ContextShiftWave>,
}

impl ContextShiftPlan {
    /// Build a race-free, in-place wave schedule for llama.cpp-style Context Shifting.
    ///
    /// Within every wave, `[dst_start .. dst_start + len)` and `[src_start .. src_start + len)`
    /// are strictly disjoint (`dst_start + len <= src_start`), so all tokens in a wave can be
    /// shifted and RoPE-rotated in parallel on the GPU.
    pub fn build(seq_len: usize, n_keep: usize, n_discard: usize) -> Result<Self, RuntimeError> {
        if n_discard == 0 {
            return Err(RuntimeError::InvalidArg("n_discard must be > 0"));
        }
        if n_keep + n_discard > seq_len {
            return Err(RuntimeError::InvalidArg("n_keep + n_discard exceeds seq_len"));
        }
        let n_tail = seq_len - n_keep - n_discard;
        let mut waves = Vec::new();
        let mut offset = 0usize;
        while offset < n_tail {
            let len = n_discard.min(n_tail - offset);
            waves.push(ContextShiftWave {
                src_start: n_keep + n_discard + offset,
                dst_start: n_keep + offset,
                len,
            });
            offset += len;
        }
        Ok(Self {
            n_keep,
            n_discard,
            old_seq_len: seq_len,
            new_seq_len: n_keep + n_tail,
            waves,
        })
    }
}

/// Precompute split-half NeoX RoPE `(cos, sin)` tables for a signed position delta
/// (e.g. `delta_pos = -(n_discard as i32)` for Context Shifting, or `+pos` for prefill).
pub fn rope_delta_tables(delta_pos: i32, rope_base: f64, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_t = Vec::with_capacity(half);
    let mut sin_t = Vec::with_capacity(half);
    for i in 0..half {
        let freq = rope_base.powf(-(2.0 * i as f64) / head_dim as f64);
        let angle = (delta_pos as f64) * freq;
        cos_t.push(angle.cos() as f32);
        sin_t.push(angle.sin() as f32);
    }
    (cos_t, sin_t)
}

/// Apply split-half RoPE in-place to a single `head_dim`-element vector for position `pos`.
pub fn apply_rope_split_half(vec: &mut [f32], pos: i32, rope_base: f64) {
    let half = vec.len() / 2;
    let (cos_t, sin_t) = rope_delta_tables(pos, rope_base, vec.len());
    for i in 0..half {
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_t[i] - x1 * sin_t[i];
        vec[i + half] = x0 * sin_t[i] + x1 * cos_t[i];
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
}

/// Native SM70 SASS kernel for wave-based in-place FP32 head-major Context Shifting:
/// shifts `K[h, src_start + tok, 0..128]` -> `K[h, dst_start + tok, 0..128]` with
/// split-half negative-delta RoPE rotation `(cos_tbl, sin_tbl)`, and copies `V` verbatim.
///
/// Launch: `grid = [wave.len, num_kv_heads, 1]`, `block = [64, 1, 1]`.
pub fn build_ctx_shift_f32_head_major_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "ctx_shift_f32_head_major".into(),
        params: vec![
            P::ptr("k_cache"),
            P::ptr("v_cache"),
            P::ptr("cos_tbl"),
            P::ptr("sin_tbl"),
            P::u32("capacity"),
            P::u32("src_start"),
            P::u32("dst_start"),
        ],
        reg_count: 48,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 64,
    };
    let mut c = Code::default();
    // k: R10:11, v: R12:13, cos: R14:15, sin: R16:17, cap: R3, src_start: R4, dst_start: R5
    c.params(&m, &[10, 12, 14, 16, 3, 4, 5]);

    c.result(s2r(0, Special::TidX)); // i in 0..63
    c.result(s2r(1, Special::CtaidX)); // tok in 0..wave.len
    c.result(s2r(2, Special::CtaidY)); // h in 0..hkv

    // Load cos[i] -> R20, sin[i] -> R21
    c.op(mov32i(30, 4));
    c.op(mov(24, 14));
    c.op(mov(25, 15));
    c.op(imad_wide(24, 0, 30, 24));
    c.op(mov(26, 16));
    c.op(mov(27, 17));
    c.op(imad_wide(26, 0, 30, 26));
    c.prod(ldg(20, 24, Width::B32, Scope::Sys), 0, 1);
    c.prod(ldg(21, 26, Width::B32, Scope::Sys), 1, 1);

    // src_pos = src_start + tok, dst_pos = dst_start + tok
    c.op(iadd3(6, 4, 1, RZ));
    c.op(iadd3(7, 5, 1, RZ));

    // src_idx = (h * capacity + src_pos) * 128 + i
    c.op(imad(8, 2, 3, 6));
    c.op(mov32i(31, 128));
    c.op(imad(8, 8, 31, 0));
    // dst_idx = (h * capacity + dst_pos) * 128 + i
    c.op(imad(9, 2, 3, 7));
    c.op(imad(9, 9, 31, 0));

    // K_src ptr (R24:25), V_src ptr (R26:27)
    c.op(mov(24, 10));
    c.op(mov(25, 11));
    c.op(imad_wide(24, 8, 30, 24));
    c.op(mov(26, 12));
    c.op(mov(27, 13));
    c.op(imad_wide(26, 8, 30, 26));

    // Load k0 = K[src, i], k1 = K[src, i+64], v0 = V[src, i], v1 = V[src, i+64]
    c.prod(ldg_off(32, 24, Width::B32, Scope::Sys, 0), 2, 1);
    c.prod(ldg_off(33, 24, Width::B32, Scope::Sys, 256), 3, 1);
    c.prod(ldg_off(34, 26, Width::B32, Scope::Sys, 0), 4, 1);
    c.prod(ldg_off(35, 26, Width::B32, Scope::Sys, 256), 5, 1);

    // K_dst ptr (R28:29), V_dst ptr (R36:37)
    c.op(mov(28, 10));
    c.op(mov(29, 11));
    c.op(imad_wide(28, 9, 30, 28));
    c.op(mov(36, 12));
    c.op(mov(37, 13));
    c.op(imad_wide(36, 9, 30, 36));

    // Rotate K by (cos, sin):
    // k0' = k0 * cos - k1 * sin
    // k1' = k0 * sin + k1 * cos
    c.wait((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), fmul(38, 32, 20), 8); // k0 * cos
    c.op(fmul(39, 33, 21)); // k1 * sin
    c.op(fsub(38, 38, 39)); // k0' = k0*cos - k1*sin
    c.op(fmul(40, 32, 21)); // k0 * sin
    c.op(ffma(40, 33, 20, 40)); // k1' = k0*sin + k1*cos

    // Store rotated K to dst
    c.store(stg_off(28, 38, Width::B32, Scope::Sys, 0));
    c.store(stg_off(28, 40, Width::B32, Scope::Sys, 256));

    // Wait for V loads and store V verbatim to dst
    c.wait((1 << 4) | (1 << 5), nop(), 4);
    c.store(stg_off(36, 34, Width::B32, Scope::Sys, 0));
    c.store(stg_off(36, 35, Width::B32, Scope::Sys, 256));

    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// Native SM70 SASS kernel for wave-based in-place FP32 head-major Context Shifting on
/// `head_dim = 256` with partial split-half RoPE on the first 64 dimensions (32 pairs),
/// matching `HybridModel` (Qwen3.5-27B) and `Qwen4Model` Full Attention / QSA caches:
/// - Rotates `K[h, src, 0..64]` by `-(n_discard)` via `(cos_tbl[0..32], sin_tbl[0..32])`.
/// - Copies `K[h, src, 64..256]` and `V[h, src, 0..256]` verbatim.
///
/// Launch: `grid = [wave.len, num_kv_heads, 1]`, `block = [32, 1, 1]`.
pub fn build_ctx_shift_f32_head_major_d256_rot64_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "ctx_shift_f32_head_major_d256_rot64".into(),
        params: vec![
            P::ptr("k_cache"),
            P::ptr("v_cache"),
            P::ptr("cos_tbl"),
            P::ptr("sin_tbl"),
            P::u32("capacity"),
            P::u32("src_start"),
            P::u32("dst_start"),
        ],
        reg_count: 48,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = Code::default();
    // k: R10:11, v: R12:13, cos: R14:15, sin: R16:17, cap: R3, src_start: R4, dst_start: R5
    c.params(&m, &[10, 12, 14, 16, 3, 4, 5]);

    c.result(s2r(0, Special::TidX)); // i in 0..31
    c.result(s2r(1, Special::CtaidX)); // tok in 0..wave.len
    c.result(s2r(2, Special::CtaidY)); // h in 0..hkv

    // src_pos = src_start + tok, dst_pos = dst_start + tok
    c.op(iadd3(6, 4, 1, RZ));
    c.op(iadd3(7, 5, 1, RZ));

    // src_idx = (h * capacity + src_pos) * 256 + i
    c.op(imad(8, 2, 3, 6));
    c.op(mov32i(31, 256));
    c.op(imad(8, 8, 31, 0));
    // dst_idx = (h * capacity + dst_pos) * 256 + i
    c.op(imad(9, 2, 3, 7));
    c.op(imad(9, 9, 31, 0));

    c.op(mov32i(30, 4));
    // K_src (R24:25), V_src (R26:27), K_dst (R28:29), V_dst (R36:37)
    c.op(mov(24, 10));
    c.op(mov(25, 11));
    c.op(imad_wide(24, 8, 30, 24));
    c.op(mov(26, 12));
    c.op(mov(27, 13));
    c.op(imad_wide(26, 8, 30, 26));
    c.op(mov(28, 10));
    c.op(mov(29, 11));
    c.op(imad_wide(28, 9, 30, 28));
    c.op(mov(36, 12));
    c.op(mov(37, 13));
    c.op(imad_wide(36, 9, 30, 36));

    // 1) Load cos[i] -> R20, sin[i] -> R21 and rotate split-half K pairs (i, i + 32)
    c.op(mov(18, 14));
    c.op(mov(19, 15));
    c.op(imad_wide(18, 0, 30, 18));
    c.op(mov(22, 16));
    c.op(mov(23, 17));
    c.op(imad_wide(22, 0, 30, 22));
    c.result(ldg(20, 18, Width::B32, Scope::Sys));
    c.result(ldg(21, 22, Width::B32, Scope::Sys));

    c.result(ldg_off(32, 24, Width::B32, Scope::Sys, 0));
    c.result(ldg_off(33, 24, Width::B32, Scope::Sys, 128));
    c.op(fmul(38, 32, 20));
    c.op(fmul(39, 33, 21));
    c.op(fsub(38, 38, 39));
    c.op(fmul(40, 32, 21));
    c.op(ffma(40, 33, 20, 40));
    c.store(stg_off(28, 38, Width::B32, Scope::Sys, 0));
    c.store(stg_off(28, 40, Width::B32, Scope::Sys, 128));

    // 2) Copy non-rotated K[64..256] (6 stripes of 32 floats)
    for byte_off in [256i32, 384, 512, 640, 768, 896] {
        c.result(ldg_off(32, 24, Width::B32, Scope::Sys, byte_off));
        c.store(stg_off(28, 32, Width::B32, Scope::Sys, byte_off));
    }

    // 3) Copy V[0..256] verbatim (8 stripes of 32 floats)
    for byte_off in [0i32, 128, 256, 384, 512, 640, 768, 896] {
        c.result(ldg_off(33, 26, Width::B32, Scope::Sys, byte_off));
        c.store(stg_off(36, 33, Width::B32, Scope::Sys, byte_off));
    }

    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// IEEE 754 binary16 (FP16) <-> FP32 helpers (zero external dependencies).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let half = 1u32 << (shift - 1);
        let mant = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (mant as u16);
    }
    let round = frac + 0x0000_0fff + ((frac >> 13) & 1);
    if round >= 0x0080_0000 {
        let e = (exp16 + 1) as u16;
        if e >= 31 {
            sign | 0x7c00
        } else {
            sign | (e << 10)
        }
    } else {
        sign | ((exp16 as u16) << 10) | ((round >> 13) as u16)
    }
}

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let fbits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(fbits)
}

/// Quantize a 128-element vector into two G64 INT8 groups (`[-127, 127]`) + 2 FP16 scales,
/// matching `paged_append_int8_g64`.
fn quantize_int8_g64(src: &[f32; 128]) -> ([i8; 128], [u16; 2]) {
    let mut out = [0i8; 128];
    let mut scales = [0u16; 2];
    for g in 0..2 {
        let slice = &src[g * 64..(g + 1) * 64];
        let amax = slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let s = (amax / 127.0).max(1e-8);
        let sh = f32_to_f16_bits(s);
        scales[g] = sh;
        let inv = 1.0 / f16_bits_to_f32(sh).max(1e-8);
        for i in 0..64 {
            out[g * 64 + i] = (slice[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (out, scales)
}

/// Quantize a 128-element vector into two G64 Q4_0 groups (`u4 = clamp(round(x/s), -7, 7) + 8`,
/// low nibble = even, high nibble = odd) + 2 FP16 scales, matching `paged_q4.rs`.
fn quantize_q4_g64(src: &[f32; 128]) -> ([u8; 64], [u16; 2]) {
    let mut packed = [0u8; 64];
    let mut scales = [0u16; 2];
    for g in 0..2 {
        let slice = &src[g * 64..(g + 1) * 64];
        let amax = slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let s = (amax / 7.0).max(1e-8);
        let sh = f32_to_f16_bits(s);
        scales[g] = sh;
        let inv = 1.0 / f16_bits_to_f32(sh).max(1e-8);
        for p in 0..32 {
            let lo = ((slice[2 * p] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
            let hi = ((slice[2 * p + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
            packed[g * 32 + p] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        }
    }
    (packed, scales)
}

fn rotate_k_128(k: &mut [f32; 128], cos_t: &[f32], sin_t: &[f32]) {
    for i in 0..64 {
        let x0 = k[i];
        let x1 = k[i + 64];
        k[i] = x0 * cos_t[i] - x1 * sin_t[i];
        k[i + 64] = x0 * sin_t[i] + x1 * cos_t[i];
    }
}

/// Context Shifting engine for Tesla V100 KV caches (FP32 head-major + Paged FP16/INT8/Q4).
pub struct ContextShiftRunner {
    shift_f32_fn: CudaFunction,
    shift_f32_d256_rot64_fn: CudaFunction,
}

impl ContextShiftRunner {
    pub fn new(ctx: &CudaContext) -> Result<Self, RuntimeError> {
        let (m, bytes) = build_ctx_shift_f32_head_major_cubin();
        // SAFETY: complete SM70 ELF generated by workspace emitter.
        let shift_f32_fn = unsafe { ctx.load_trusted_cubin(&bytes) }?.get_function(&m.name)?;
        let (m2, bytes2) = build_ctx_shift_f32_head_major_d256_rot64_cubin();
        // SAFETY: complete SM70 ELF generated by workspace emitter.
        let shift_f32_d256_rot64_fn =
            unsafe { ctx.load_trusted_cubin(&bytes2) }?.get_function(&m2.name)?;
        Ok(Self {
            shift_f32_fn,
            shift_f32_d256_rot64_fn,
        })
    }

    /// Automatic capacity-checked FP32 head-major (`head_dim = 128`) Context Shift.
    /// Returns `Ok(Some(plan))` when a shift was executed, or `Ok(None)` when `seq_len < capacity`.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_shift_f32_head_major(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        seq_len: usize,
        capacity: usize,
        policy: &ContextShiftPolicy,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        num_kv_heads: usize,
    ) -> Result<Option<ContextShiftPlan>, RuntimeError> {
        let Some(plan) = policy.plan_if_needed(seq_len, capacity)? else {
            return Ok(None);
        };
        self.shift_f32_head_major(
            ctx,
            stream,
            &plan,
            k_cache,
            v_cache,
            num_kv_heads,
            capacity,
            policy.rope_base,
        )?;
        Ok(Some(plan))
    }

    /// Execute wave-based in-place FP32 head-major Context Shifting on `head_dim = 256`
    /// with partial 64-dim split-half RoPE across one or more KV cache pairs
    /// (`HybridModel` Full Attention / `Qwen4Model` QSA layers).
    #[allow(clippy::too_many_arguments)]
    pub fn shift_f32_head_major_d256_rot64_layers(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        plan: &ContextShiftPlan,
        kv_layers: &[(&DeviceBuffer, &DeviceBuffer)],
        num_kv_heads: usize,
        capacity: usize,
        rope_base: f64,
    ) -> Result<(), RuntimeError> {
        if kv_layers.is_empty() || plan.waves.is_empty() {
            return Ok(());
        }
        let (cos_h, sin_h) =
            rope_delta_tables(-(plan.n_discard as i32), rope_base, CTX_ROTARY_DIM_64);
        let mut cos_d = ctx.alloc(cos_h.len() * 4)?;
        let mut sin_d = ctx.alloc(sin_h.len() * 4)?;
        cos_d.copy_from(&cos_h)?;
        sin_d.copy_from(&sin_h)?;
        ctx.synchronize()?;

        let (cp, sp) = (cos_d.device_ptr(), sin_d.device_ptr());
        let cap32 = capacity as u32;
        let hkv32 = num_kv_heads as u32;
        for &(k_cache, v_cache) in kv_layers {
            let (kp, vp) = (k_cache.device_ptr(), v_cache.device_ptr());
            for w in &plan.waves {
                let src32 = w.src_start as u32;
                let dst32 = w.dst_start as u32;
                let mut args = [
                    ptr::from_ref(&kp).cast_mut().cast::<c_void>(),
                    ptr::from_ref(&vp).cast_mut().cast(),
                    ptr::from_ref(&cp).cast_mut().cast(),
                    ptr::from_ref(&sp).cast_mut().cast(),
                    ptr::from_ref(&cap32).cast_mut().cast(),
                    ptr::from_ref(&src32).cast_mut().cast(),
                    ptr::from_ref(&dst32).cast_mut().cast(),
                ];
                unsafe {
                    self.shift_f32_d256_rot64_fn.launch(
                        [w.len as u32, hkv32, 1],
                        [32, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut args,
                    )?;
                }
            }
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Automatic capacity-checked FP32 head-major (`head_dim = 256`, `rotary_dim = 64`)
    /// Context Shift across all Full Attention / QSA KV layers.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_shift_f32_head_major_d256_rot64(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        seq_len: usize,
        capacity: usize,
        policy: &ContextShiftPolicy,
        kv_layers: &[(&DeviceBuffer, &DeviceBuffer)],
        num_kv_heads: usize,
    ) -> Result<Option<ContextShiftPlan>, RuntimeError> {
        let Some(plan) = policy.plan_if_needed(seq_len, capacity)? else {
            return Ok(None);
        };
        self.shift_f32_head_major_d256_rot64_layers(
            ctx,
            stream,
            &plan,
            kv_layers,
            num_kv_heads,
            capacity,
            policy.rope_base,
        )?;
        Ok(Some(plan))
    }

    /// Execute wave-based in-place FP32 head-major Context Shifting on V100 GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn shift_f32_head_major(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        plan: &ContextShiftPlan,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        num_kv_heads: usize,
        capacity: usize,
        rope_base: f64,
    ) -> Result<(), RuntimeError> {
        let (cos_h, sin_h) = rope_delta_tables(-(plan.n_discard as i32), rope_base, CTX_HEAD_DIM);
        let mut cos_d = ctx.alloc(cos_h.len() * 4)?;
        let mut sin_d = ctx.alloc(sin_h.len() * 4)?;
        cos_d.copy_from(&cos_h)?;
        sin_d.copy_from(&sin_h)?;
        ctx.synchronize()?;

        let (kp, vp, cp, sp) = (
            k_cache.device_ptr(),
            v_cache.device_ptr(),
            cos_d.device_ptr(),
            sin_d.device_ptr(),
        );
        let cap32 = capacity as u32;
        let hkv32 = num_kv_heads as u32;
        for w in &plan.waves {
            let src32 = w.src_start as u32;
            let dst32 = w.dst_start as u32;
            let mut args = [
                ptr::from_ref(&kp).cast_mut().cast::<c_void>(),
                ptr::from_ref(&vp).cast_mut().cast(),
                ptr::from_ref(&cp).cast_mut().cast(),
                ptr::from_ref(&sp).cast_mut().cast(),
                ptr::from_ref(&cap32).cast_mut().cast(),
                ptr::from_ref(&src32).cast_mut().cast(),
                ptr::from_ref(&dst32).cast_mut().cast(),
            ];
            unsafe {
                self.shift_f32_fn.launch(
                    [w.len as u32, hkv32, 1],
                    [64, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut args,
                )?;
            }
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Shift Paged FP16 KV cache (`[num_pages, hkv, 128, 128]` u16) in-place across page boundaries,
    /// preserving `0..n_keep` sinks and applying `-n_discard` RoPE rotation to surviving K.
    #[allow(clippy::too_many_arguments)]
    pub fn shift_paged_fp16(
        &self,
        plan: &ContextShiftPlan,
        k_pages: &mut DeviceBuffer,
        v_pages: &mut DeviceBuffer,
        page_table: &[u32],
        num_pages: usize,
        num_kv_heads: usize,
        rope_base: f64,
    ) -> Result<(), RuntimeError> {
        let elems = num_pages * num_kv_heads * CTX_PAGE_TOKENS * CTX_HEAD_DIM;
        let mut kh = vec![0u16; elems];
        let mut vh = vec![0u16; elems];
        k_pages.copy_to(&mut kh)?;
        v_pages.copy_to(&mut vh)?;
        let (cos_t, sin_t) = rope_delta_tables(-(plan.n_discard as i32), rope_base, CTX_HEAD_DIM);

        let slot = |pos: usize, h: usize| -> usize {
            let pg = page_table[pos / CTX_PAGE_TOKENS] as usize;
            let off = pos % CTX_PAGE_TOKENS;
            ((pg * num_kv_heads + h) * CTX_PAGE_TOKENS + off) * CTX_HEAD_DIM
        };

        for w in &plan.waves {
            for t in 0..w.len {
                for h in 0..num_kv_heads {
                    let s_off = slot(w.src_start + t, h);
                    let d_off = slot(w.dst_start + t, h);
                    let mut kf = [0.0f32; 128];
                    for d in 0..128 {
                        kf[d] = f16_bits_to_f32(kh[s_off + d]);
                    }
                    rotate_k_128(&mut kf, &cos_t, &sin_t);
                    for d in 0..128 {
                        kh[d_off + d] = f32_to_f16_bits(kf[d]);
                        vh[d_off + d] = vh[s_off + d];
                    }
                }
            }
        }
        k_pages.copy_from(&kh)?;
        v_pages.copy_from(&vh)?;
        Ok(())
    }

    /// Shift Paged INT8-G64 KV cache (`[num_pages, hkv, 128, 128]` i8 + `[num_pages, hkv, 128, 2]` u16)
    /// in-place, dequantizing K -> applying `-n_discard` RoPE -> re-quantizing G64, copying V verbatim.
    #[allow(clippy::too_many_arguments)]
    pub fn shift_paged_int8(
        &self,
        plan: &ContextShiftPlan,
        k_pages: &mut DeviceBuffer,
        v_pages: &mut DeviceBuffer,
        k_scales: &mut DeviceBuffer,
        v_scales: &mut DeviceBuffer,
        page_table: &[u32],
        num_pages: usize,
        num_kv_heads: usize,
        rope_base: f64,
    ) -> Result<(), RuntimeError> {
        let data_elems = num_pages * num_kv_heads * CTX_PAGE_TOKENS * CTX_HEAD_DIM;
        let scale_elems = num_pages * num_kv_heads * CTX_PAGE_TOKENS * 2;
        let mut kh = vec![0i8; data_elems];
        let mut vh = vec![0i8; data_elems];
        let mut ksh = vec![0u16; scale_elems];
        let mut vsh = vec![0u16; scale_elems];
        k_pages.copy_to(&mut kh)?;
        v_pages.copy_to(&mut vh)?;
        k_scales.copy_to(&mut ksh)?;
        v_scales.copy_to(&mut vsh)?;
        let (cos_t, sin_t) = rope_delta_tables(-(plan.n_discard as i32), rope_base, CTX_HEAD_DIM);

        let token_idx = |pos: usize, h: usize| -> usize {
            let pg = page_table[pos / CTX_PAGE_TOKENS] as usize;
            let off = pos % CTX_PAGE_TOKENS;
            (pg * num_kv_heads + h) * CTX_PAGE_TOKENS + off
        };

        for w in &plan.waves {
            for t in 0..w.len {
                for h in 0..num_kv_heads {
                    let s_tok = token_idx(w.src_start + t, h);
                    let d_tok = token_idx(w.dst_start + t, h);
                    let s_off = s_tok * 128;
                    let d_off = d_tok * 128;
                    let s0 = f16_bits_to_f32(ksh[s_tok * 2]);
                    let s1 = f16_bits_to_f32(ksh[s_tok * 2 + 1]);
                    let mut kf = [0.0f32; 128];
                    for d in 0..64 {
                        kf[d] = (kh[s_off + d] as f32) * s0;
                        kf[d + 64] = (kh[s_off + d + 64] as f32) * s1;
                    }
                    rotate_k_128(&mut kf, &cos_t, &sin_t);
                    let (kq, ks) = quantize_int8_g64(&kf);
                    kh[d_off..d_off + 128].copy_from_slice(&kq);
                    ksh[d_tok * 2] = ks[0];
                    ksh[d_tok * 2 + 1] = ks[1];
                    for d in 0..128 {
                        vh[d_off + d] = vh[s_off + d];
                    }
                    vsh[d_tok * 2] = vsh[s_tok * 2];
                    vsh[d_tok * 2 + 1] = vsh[s_tok * 2 + 1];
                }
            }
        }
        k_pages.copy_from(&kh)?;
        v_pages.copy_from(&vh)?;
        k_scales.copy_from(&ksh)?;
        v_scales.copy_from(&vsh)?;
        Ok(())
    }

    /// Shift Paged Q4_0-G64 KV cache (`[num_pages, hkv, 128, 64]` u8 + `[num_pages, hkv, 128, 2]` u16)
    /// in-place, dequantizing K -> applying `-n_discard` RoPE -> re-quantizing Q4_0-G64, copying V verbatim.
    #[allow(clippy::too_many_arguments)]
    pub fn shift_paged_q4(
        &self,
        plan: &ContextShiftPlan,
        k_pages: &mut DeviceBuffer,
        v_pages: &mut DeviceBuffer,
        k_scales: &mut DeviceBuffer,
        v_scales: &mut DeviceBuffer,
        page_table: &[u32],
        num_pages: usize,
        num_kv_heads: usize,
        rope_base: f64,
    ) -> Result<(), RuntimeError> {
        let data_elems = num_pages * num_kv_heads * CTX_PAGE_TOKENS * 64;
        let scale_elems = num_pages * num_kv_heads * CTX_PAGE_TOKENS * 2;
        let mut kh = vec![0u8; data_elems];
        let mut vh = vec![0u8; data_elems];
        let mut ksh = vec![0u16; scale_elems];
        let mut vsh = vec![0u16; scale_elems];
        k_pages.copy_to(&mut kh)?;
        v_pages.copy_to(&mut vh)?;
        k_scales.copy_to(&mut ksh)?;
        v_scales.copy_to(&mut vsh)?;
        let (cos_t, sin_t) = rope_delta_tables(-(plan.n_discard as i32), rope_base, CTX_HEAD_DIM);

        let token_idx = |pos: usize, h: usize| -> usize {
            let pg = page_table[pos / CTX_PAGE_TOKENS] as usize;
            let off = pos % CTX_PAGE_TOKENS;
            (pg * num_kv_heads + h) * CTX_PAGE_TOKENS + off
        };

        for w in &plan.waves {
            for t in 0..w.len {
                for h in 0..num_kv_heads {
                    let s_tok = token_idx(w.src_start + t, h);
                    let d_tok = token_idx(w.dst_start + t, h);
                    let s_off = s_tok * 64;
                    let d_off = d_tok * 64;
                    let s0 = f16_bits_to_f32(ksh[s_tok * 2]);
                    let s1 = f16_bits_to_f32(ksh[s_tok * 2 + 1]);
                    let mut kf = [0.0f32; 128];
                    for p in 0..32 {
                        let b0 = kh[s_off + p];
                        kf[2 * p] = ((b0 & 0x0f) as i32 - 8) as f32 * s0;
                        kf[2 * p + 1] = ((b0 >> 4) as i32 - 8) as f32 * s0;
                        let b1 = kh[s_off + 32 + p];
                        kf[64 + 2 * p] = ((b1 & 0x0f) as i32 - 8) as f32 * s1;
                        kf[64 + 2 * p + 1] = ((b1 >> 4) as i32 - 8) as f32 * s1;
                    }
                    rotate_k_128(&mut kf, &cos_t, &sin_t);
                    let (kq, ks) = quantize_q4_g64(&kf);
                    kh[d_off..d_off + 64].copy_from_slice(&kq);
                    ksh[d_tok * 2] = ks[0];
                    ksh[d_tok * 2 + 1] = ks[1];
                    for b in 0..64 {
                        vh[d_off + b] = vh[s_off + b];
                    }
                    vsh[d_tok * 2] = vsh[s_tok * 2];
                    vsh[d_tok * 2 + 1] = vsh[s_tok * 2 + 1];
                }
            }
        }
        k_pages.copy_from(&kh)?;
        v_pages.copy_from(&vh)?;
        k_scales.copy_from(&ksh)?;
        v_scales.copy_from(&vsh)?;
        Ok(())
    }
}
