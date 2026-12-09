//! Native SM70 SASS 4-bit Paged KV Cache (`KvQuantQ4G64`) kernels:
//! 1. `build_paged_append_q4_g64_cubin`: online symmetric Q4_0-G64 quantization
//!    and paged append (`[hkv, 128]` FP32 K/V -> physical Q4 pages + FP16 scales).
//! 2. `build_gqa_decode_paged_q4_g64_stage1_cubin`: 4-warp cooperative GQA decode
//!    attention (SplitKV stage 1, D=128, page_size=128) with double-buffered SMEM
//!    and on-the-fly register dequantization.
//!
//! Layout (`D = 128`, `page_size = 128`, group size `G = 64`):
//! - `k_pages`, `v_pages`: `[num_pages, hkv, 128, 64]` bytes (2 elements/byte,
//!   offset-4bit `u4 = clamp(round(x / scale), -7, 7) + 8` in `1..=15`;
//!   low nibble = even element, high nibble = odd element).
//! - `k_scales`, `v_scales`: `[num_pages, hkv, 128, 2]` IEEE FP16 (4 bytes/token).
//! - Total: 68 bytes/token/kv_head (3.76x vs FP16 256B, 7.53x vs FP32 512B).

use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
    ReuseOrMark,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub const KV_Q4_PAGE_TOKENS: u32 = 128;
pub const KV_Q4_GROUP_SIZE: u32 = 64;
pub const KV_Q4_PACKED_BYTES_PER_TOKEN: u32 = 64;
pub const KV_Q4_SCALE_BYTES_PER_TOKEN: u32 = 4;
pub const KV_Q4_TOTAL_BYTES_PER_TOKEN: u32 =
    KV_Q4_PACKED_BYTES_PER_TOKEN + KV_Q4_SCALE_BYTES_PER_TOKEN;
pub const KV_Q4_SPLITKV_STRIDE: u32 = 528;

/// Format descriptor and CPU reference helpers for `KvQuantQ4G64`.
pub struct KvQuantQ4G64;

impl KvQuantQ4G64 {
    /// IEEE binary32 -> binary16 round-to-nearest-even (matches SM70 `F2F.F16.F32`).
    pub fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7c00;
        }
        if unbiased < -14 {
            if unbiased < -25 {
                return sign;
            }
            let mant = frac | 0x0080_0000;
            let shift = (-14 - unbiased) as u32 + 13;
            let half = 1u32 << (shift - 1);
            let mut rounded = mant >> shift;
            let rem = mant & ((1u32 << shift) - 1);
            if rem > half || (rem == half && (rounded & 1) != 0) {
                rounded += 1;
            }
            return sign | (rounded as u16);
        }
        let h_exp = ((unbiased + 15) as u32) << 10;
        let mut h_mant = frac >> 13;
        let rem = frac & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        sign | ((h_exp + h_mant) as u16)
    }

    /// IEEE binary16 -> binary32 (matches SM70 `HADD2.F32`).
    pub fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let mant = (bits & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    /// Quantize one 128-element FP32 head vector into 64 packed Q4 bytes + 2 FP16 scales.
    pub fn quantize_head_128(src: &[f32; 128]) -> ([u8; 64], [u16; 2]) {
        let mut packed = [0u8; 64];
        let mut scales = [0u16; 2];
        for g in 0..2 {
            let group = &src[g * 64..(g + 1) * 64];
            let mut amax = 0.0f32;
            for &v in group {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let sc_f16 = Self::f32_to_f16(amax * (1.0f32 / 7.0f32));
            scales[g] = sc_f16;
            let sc_q = Self::f16_to_f32(sc_f16);
            let inv = if sc_q == 0.0 { 0.0 } else { 1.0f32 / sc_q };
            for pair in 0..32 {
                let q0 = (group[pair * 2] * inv).clamp(-7.0, 7.0) + 8.0;
                let q1 = (group[pair * 2 + 1] * inv).clamp(-7.0, 7.0) + 8.0;
                let u0 = q0.round_ties_even() as u8;
                let u1 = q1.round_ties_even() as u8;
                packed[g * 32 + pair] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
            }
        }
        (packed, scales)
    }

    /// Dequantize one 128-element head vector into FP64 for oracle comparison.
    pub fn dequantize_head_128_f64(packed: &[u8; 64], scales: &[u16; 2]) -> [f64; 128] {
        let mut out = [0.0f64; 128];
        for g in 0..2 {
            let sc = f64::from(Self::f16_to_f32(scales[g]));
            for pair in 0..32 {
                let b = packed[g * 32 + pair];
                let q0 = i32::from(b & 0x0f) - 8;
                let q1 = i32::from(b >> 4) - 8;
                out[g * 64 + pair * 2] = f64::from(q0) * sc;
                out[g * 64 + pair * 2 + 1] = f64::from(q1) * sc;
            }
        }
        out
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

/// SM70 `F2I.NTZ Rd, Rb` (FP32 -> S32 round-to-nearest-even, XU pipe).
fn f2i_ntz(d: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7305 | (u64::from(d) << 16) | (u64::from(b) << 32),
        hi: 0x0020_3100,
    }
}

/// SM70 `F2F.F16.F32 Rd, Rb` (FP32 -> IEEE FP16 in low 16 bits, XU pipe).
fn f2f_f16_f32(d: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7304 | (u64::from(d) << 16) | (u64::from(b) << 32),
        hi: 0x0020_0800,
    }
}

/// SM70 `LDS` / `STS` at `[addr + byte_offset]`.
fn shared(load: bool, data: u8, addr: u8, byte_offset: u32, w: Width) -> Instruction {
    Instruction {
        lo: if load {
            0x7984 | (u64::from(data) << 16)
        } else {
            0x7388 | (u64::from(data) << 32)
        } | (u64::from(addr) << 24)
            | (u64::from(byte_offset) << 40),
        hi: (w as u64) << 9,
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

// ptr += (R14:15 + head_reg) * bytes_per_head_page (R11)
fn add_page_head(c: &mut Code, ptr: u8, head_reg: u8) {
    c.op(imad_wide(ptr, 14, 11, ptr));
    c.op(imad(ptr + 1, 15, 11, ptr + 1));
    c.op(imad_wide(ptr, head_reg, 11, ptr));
}

/// Online SM70 SASS Q4_0-G64 quantization and paged KV append (`D = 128`, `page_size = 128`).
///
/// Launch with `grid = (hkv, 1, 1)`, `block = (32, 1, 1)` (one warp per KV head).
/// ABI: `(k_in, v_in, k_pages, v_pages, k_scales, v_scales, page_table, hkv, pos)`.
/// - `k_in`, `v_in`: 16-byte-aligned FP32 `[hkv, 128]`.
/// - `k_pages`, `v_pages`: 16-byte-aligned `[num_pages, hkv, 128, 64]` packed Q4 bytes.
/// - `k_scales`, `v_scales`: 4-byte-aligned `[num_pages, hkv, 128, 2]` IEEE FP16 scales.
/// - `page_table`: `u32` array mapping logical page `pos / 128` -> physical page index.
pub fn build_paged_append_q4_g64_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let m = KernelManifest {
        name: "paged_append_q4_g64".into(),
        params: vec![
            P::ptr("k_in"),
            P::ptr("v_in"),
            P::ptr("k_pages"),
            P::ptr("v_pages"),
            P::ptr("k_scales"),
            P::ptr("v_scales"),
            P::ptr("page_table"),
            P::u32("hkv"),
            P::u32("pos"),
        ],
        reg_count: 54,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = Code::default();
    load_args(&mut c, &m, &[16, 18, 20, 22, 24, 26, 28, 4, 5]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(2, Special::CtaidX)); // kv_head

    // Input pointers: k_in/v_in += head * 512 + lane * 16
    c.op(mov32i(11, 512));
    c.op(mov32i(12, 16));
    for ptr in [16, 18] {
        c.op(imad_wide(ptr, 2, 11, ptr));
        c.op(imad_wide(ptr, 0, 12, ptr));
    }
    // Issue both K and V 128-bit loads early to overlap with address setup.
    c.prod(ldg(32, 16, Width::B128, Scope::Sys), 0, 1);
    c.prod(ldg(36, 18, Width::B128, Scope::Sys), 1, 1);

    // logical_page = pos >> 7 (R6), slot = pos & 127 (R7)
    c.op(shf_r_u32_hi_imm(6, RZ, 7, 5));
    c.op(mov32i(11, KV_Q4_PAGE_TOKENS - 1));
    c.op(lop3(7, 5, 11, RZ, 0xc0));

    // phys_page = page_table[logical_page] -> R8
    c.op(mov32i(11, 4));
    c.op(imad_wide(28, 6, 11, 28));
    c.prod(ldg(8, 28, Width::B32, Scope::Sys), 2, 1);

    // Predicates: P1 = (lane == 0), P2 = ((lane & 1) == 0)
    c.op(isetp_u32(1, Compare::Eq, 0, RZ));
    c.op(mov32i(40, 1));
    c.op(lop3(40, 0, 40, RZ, 0xc0));
    c.op(isetp_u32(2, Compare::Eq, 40, RZ));

    // Wait for phys_page (sb 2) and compute physical addresses
    c.wait(1 << 2, imad_wide(14, 8, 4, RZ)); // R14:15 = phys_page * hkv

    // k_pages / v_pages += (phys_page * hkv + head) * 8192 + slot * 64 + (lane >> 1) * 4
    c.op(mov32i(11, KV_Q4_PAGE_TOKENS * KV_Q4_PACKED_BYTES_PER_TOKEN)); // 8192
    c.op(mov32i(12, KV_Q4_PACKED_BYTES_PER_TOKEN)); // 64
    c.op(shf_r_u32_hi_imm(40, RZ, 1, 0)); // lane >> 1
    c.op(mov32i(41, 4));
    for ptr in [20, 22] {
        add_page_head(&mut c, ptr, 2);
        c.op(imad_wide(ptr, 7, 12, ptr));
        c.op(imad_wide(ptr, 40, 41, ptr));
    }

    // k_scales / v_scales += (phys_page * hkv + head) * 512 + slot * 4
    c.op(mov32i(11, KV_Q4_PAGE_TOKENS * KV_Q4_SCALE_BYTES_PER_TOKEN)); // 512
    for ptr in [24, 26] {
        add_page_head(&mut c, ptr, 2);
        c.op(imad_wide(ptr, 7, 41, ptr));
    }

    // Quantization constants
    c.alu(mov32i(3, 0x7fff_ffff), 1);
    c.alu(mov32i(9, (1.0f32 / 7.0f32).to_bits()), 1);
    c.alu(mov32i(10, 1.0f32.to_bits()), 1);
    c.alu(mov32i(11, (-7.0f32).to_bits()), 1);
    c.alu(mov32i(12, 7.0f32.to_bits()), 1);
    c.alu(mov32i(13, 8.0f32.to_bits()), 1);
    c.alu(mov32i(30, 16), 1);
    c.alu(mov32i(31, 256), 1);
    c.alu(mov32i(48, 4096), 1);
    c.alu(mov32i(49, 65536), 1);
    c.alu(mov32i(50, 0x0000_ffff), 6);

    let emit_quant_pack_store =
        |c: &mut Code, src_base: u8, src_sb: u8, page_ptr: u8, scale_ptr: u8| {
            // 1. Absolute values and local max across 4 elements
            c.wait_alu(1 << src_sb, lop3(40, src_base, 3, RZ, 0xc0), 1);
            c.alu(lop3(41, src_base + 1, 3, RZ, 0xc0), 1);
            c.alu(lop3(42, src_base + 2, 3, RZ, 0xc0), 1);
            c.alu(lop3(43, src_base + 3, 3, RZ, 0xc0), 6);
            c.alu(fmnmx(44, 40, 41, true), 1);
            c.alu(fmnmx(45, 42, 43, true), 6);
            c.alu(fmnmx(44, 44, 45, true), 6);

            // 2. 16-lane group-64 max reduction (lanes 0..15 and 16..31 independently)
            for delta in [1u8, 2, 4, 8] {
                c.prod(shfl_bfly(45, 44, delta), 4, 1);
                c.wait_alu(1 << 4, fmnmx(44, 44, 45, true), 6);
            }

            // 3. Symmetric scale = amax / 7 -> FP16 -> widen back to FP32 -> NR-refined rcp
            c.alu(fmul(44, 44, 9), 6);
            c.prod(f2f_f16_f32(46, 44), 4, 1);
            c.wait_alu(1 << 4, lop3(46, 46, 50, RZ, 0xc0), 6);
            c.alu(hadd2_f32_widen(44, 46, false), 6);
            c.alu(isetp_u32(0, Compare::Eq, 44, RZ), 6);
            c.prod(mufu(45, 44, Mufu::Rcp), 4, 1);
            c.wait_alu(1 << 4, fmul(47, 44, 45), 6);
            c.alu(fsub(47, 10, 47), 6);
            c.alu(ffma(45, 45, 47, 45), 6);
            c.alu(mov(45, RZ).pred(0, false), 6);

            // 4. Quantize 4 elements: round_ties_even(clamp(x * inv, -7, 7) + 8) in 1..=15
            for j in 0..4 {
                c.alu(fmul(40 + j, src_base + j, 45), 6);
                c.alu(fmnmx(40 + j, 40 + j, 11, true), 6);
                c.alu(fmnmx(40 + j, 40 + j, 12, false), 6);
                c.alu(fadd(40 + j, 40 + j, 13), 6);
                c.prod(f2i_ntz(40 + j, 40 + j), 4, 1);
            }

            // 5. Pack 4 nibbles -> u16, shuffle odd lane into even lane -> u32, STG.E.32
            c.wait_alu(1 << 4, imad(44, 41, 30, 40), 6);
            c.alu(imad(44, 42, 31, 44), 6);
            c.alu(imad(44, 43, 48, 44), 6);
            c.prod(shfl_bfly(45, 44, 1), 4, 1);
            c.wait_alu(1 << 4, imad(47, 45, 49, 44), 6);
            c.store(stg(page_ptr, 47, Width::B32, Scope::Sys).pred(2, false));

            // 6. Pack (scale_g0, scale_g1) FP16 pair onto lane 0 and STG.E.32
            c.prod(shfl_bfly(45, 46, 16), 4, 1);
            c.wait_alu(1 << 4, imad(47, 45, 49, 46), 6);
            c.store(stg(scale_ptr, 47, Width::B32, Scope::Sys).pred(1, false));
        };

    emit_quant_pack_store(&mut c, 32, 0, 20, 24);
    emit_quant_pack_store(&mut c, 36, 1, 22, 26);

    c.op(exit());
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

/// 4-warp cooperative GQA decode attention (SplitKV stage 1) for `KvQuantQ4G64`
/// (`D = 128`, `page_size = 128`, `G = 64`).
///
/// Launch with `grid = (hkv * group.div_ceil(4), splits, 1)`, `block = (128, 1, 1)`.
/// `splits = seq_len.div_ceil(128).max(1)`, `tail = seq_len - 128 * (splits - 1)`.
/// ABI: `(q, k_pages, v_pages, page_table, k_scales, v_scales, workspace, group, hkv, splits, tail, scale)`.
/// Workspace layout matches `build_gqa_decode_splitkv_merge_f32_cubin` (528 bytes/record).
pub fn build_gqa_decode_paged_q4_g64_stage1_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    const TILE_TOKENS: u32 = 32; // 32 tokens * 64B = 2048B = 128 threads * 16B
    const BUF_STRIDE: u32 = 4352; // 2048B K + 2048B V + 128B K_sc + 128B V_sc

    let m = KernelManifest {
        name: "gqa_decode_paged_q4_g64_stage1".into(),
        params: vec![
            P::ptr("q"),
            P::ptr("k_pages"),
            P::ptr("v_pages"),
            P::ptr("page_table"),
            P::ptr("k_scales"),
            P::ptr("v_scales"),
            P::ptr("workspace"),
            P::u32("group"),
            P::u32("hkv"),
            P::u32("splits"),
            P::u32("tail"),
            P::f32("scale"),
        ],
        reg_count: 78,
        static_shared_bytes: 2 * BUF_STRIDE,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 128,
    };
    let mut c = Code::default();
    load_args(
        &mut c,
        &m,
        &[16, 18, 20, 52, 64, 66, 22, 3, 4, 54, 5, 7],
    );

    // Coordinates: R6=tid, R0=lane, R1=warp, R2=ctaid.x, R9=split(ctaid.y)
    c.result(s2r(6, Special::TidX));
    c.result(s2r(0, Special::LaneId));
    c.op(shf_r_u32_hi_imm(1, RZ, 5, 6)); // R1 = warp (0..3)
    c.result(s2r(2, Special::CtaidX));
    c.result(s2r(9, Special::CtaidY));

    // q_groups = (group + 3) >> 2 -> R11
    c.op(iadd_imm(11, 3, 3));
    c.op(shf_r_u32_hi_imm(11, RZ, 2, 11));
    // kv_head = ctaid.x / q_groups -> R10
    c.op(mov(10, RZ));
    c.op(mov(14, 11));
    let scan_g = c.0.len();
    c.op(isetp_u32(0, Compare::Le, 14, 2));
    c.op(nop());
    c.op(iadd3(14, 14, 11, RZ).pred(0, false));
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan_g);
    // sub_group = ctaid.x - kv_head * q_groups -> R12
    c.op(imad(12, 10, 11, RZ));
    c.op(lop3(12, 12, RZ, RZ, 0x0f));
    c.op(iadd_imm(12, 12, 1));
    c.op(iadd3(12, 2, 12, RZ));
    // q_local = sub_group * 4 + warp -> R12; P3 = (q_local < group)
    c.op(mov32i(13, 4));
    c.op(imad(12, 12, 13, 1));
    c.op(isetp_u32(3, Compare::Lt, 12, 3));
    // q_head = kv_head * group + q_local -> R2
    c.op(imad(2, 10, 3, 12));

    // Workspace and Q pointers: R22:23 = o, R24:25 = (m,l), R16:17 = q
    c.op(mov32i(13, 1));
    c.op(imad(14, 2, 54, 9));
    c.op(mov32i(12, KV_Q4_SPLITKV_STRIDE));
    c.op(imad_wide(22, 14, 12, 22));
    c.op(mov32i(12, 512));
    c.op(imad_wide(24, 13, 12, 22));
    c.op(imad_wide(16, 2, 12, 16));
    c.op(mov32i(12, 16));
    c.op(imad_wide(22, 0, 12, 22));
    c.op(imad_wide(16, 0, 12, 16));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ)); // P1 = (lane == 0)

    // num_tokens = (split == splits - 1) ? tail : 128 -> R5
    c.op(iadd_imm(54, 54, -1));
    c.op(isetp_u32(0, Compare::Ne, 9, 54));
    c.op(nop());
    c.op(mov32i(5, KV_Q4_PAGE_TOKENS).pred(0, false));

    // Initialize online softmax accumulators and fast-exit if num_tokens == 0
    c.alu(mov32i(26, f32::NEG_INFINITY.to_bits()), 1);
    c.alu(mov(27, RZ), 1);
    for j in 0..4 {
        c.alu(mov(44 + j, RZ), 1);
    }
    c.alu(isetp_u32(0, Compare::Eq, 5, RZ), 12);
    let empty = c.0.len();
    c.op(nop());

    // Valid Q warps load Q[q_head, lane*4..+4] into R32..35
    c.result(ldg(32, 16, Width::B128, Scope::Sys).pred(3, false));

    // Page table lookup (uniform across CTA)
    c.op(mov32i(8, 4));
    c.op(imad_wide(52, 9, 8, 52));
    c.result(ldg(54, 52, Width::B32, Scope::Sys)); // physical_page
    c.op(imad_wide(14, 54, 4, RZ)); // R14:15 = physical_page * hkv

    // K/V page pointers: + (phys_page * hkv + kv_head) * 8192 + tid * 16
    c.op(mov32i(11, KV_Q4_PAGE_TOKENS * KV_Q4_PACKED_BYTES_PER_TOKEN)); // 8192
    c.op(mov32i(12, 16));
    for ptr in [18, 20] {
        add_page_head(&mut c, ptr, 10);
        c.op(imad_wide(ptr, 6, 12, ptr));
    }
    // K/V scale pointers: + (phys_page * hkv + kv_head) * 512 + tid * 4
    c.op(mov32i(11, KV_Q4_PAGE_TOKENS * KV_Q4_SCALE_BYTES_PER_TOKEN)); // 512
    c.op(mov32i(12, 4));
    for ptr in [64, 66] {
        add_page_head(&mut c, ptr, 10);
        c.op(imad_wide(ptr, 6, 12, ptr));
    }
    c.op(mov32i(12, 16));
    c.op(isetp_u32(6, Compare::Ge, 0, 12)); // P6 = (lane >= 16) -> group 1 scale

    // Cooperative load and SMEM geometry
    // t_row = tid >> 2 (0..31, 4 threads per 64B token) -> R8
    c.op(shf_r_u32_hi_imm(8, RZ, 2, 6));
    // R29 = tid * 16 (STS offset for K/V within buffer)
    c.op(mov32i(12, 16));
    c.op(imad(29, 6, 12, RZ));
    // R51 = (lane & !1) * 2 (32-bit aligned LDS offset within 64B token row)
    c.op(mov32i(12, 0xffff_fffe));
    c.op(lop3(51, 0, 12, RZ, 0xc0));
    c.op(iadd3(51, 51, 51, RZ));
    // R71 = tid * 4 (STS offset for scales within [4096..4224) / [4224..4352))
    c.op(mov32i(12, 4));
    c.op(imad(71, 6, 12, RZ));

    // On-the-fly Q4 dequant constants:
    // R72 = 0x0F (nibble mask)
    // R73 = (lane & 1) * 16 (shift 0 for even lane, 16 for odd lane)
    // R74 = 0x4B00_0000 (2^23 = 8388608.0f32)
    // R75 = 0xCB00_0008 (-(2^23 + 8) = -8388616.0f32)
    c.op(mov32i(72, 0x0000_000f));
    c.op(mov32i(12, 1));
    c.op(lop3(73, 0, 12, RZ, 0xc0));
    c.op(mov32i(12, 16));
    c.op(imad(73, 73, 12, RZ));
    c.op(mov32i(74, 0x4b00_0000));
    c.op(mov32i(75, 0xcb00_0008));

    c.alu(mov32i(12, 2048), 1); // K/V tile byte stride
    c.alu(mov32i(28, std::f32::consts::LOG2_E.to_bits()), 1);
    c.alu(mov(11, RZ), 1); // R11 = tile_base = 0
    c.alu(mov(14, RZ), 6); // R14 = cur_buf = 0

    let emit_ldg = |c: &mut Code, base_reg: u8| {
        // P4 = (base_reg + t_row) < num_tokens
        c.alu(iadd3(15, base_reg, 8, RZ), 6);
        c.alu(isetp_u32(4, Compare::Lt, 15, 5), 12);
        c.prod_r(ldg(52, 18, Width::B128, Scope::Sys).pred(4, false), 0, 5, 1);
        c.prod_r(ldg(56, 20, Width::B128, Scope::Sys).pred(4, false), 1, 5, 1);
        // P5 = (tid < 32) && (base_reg + tid < num_tokens)
        c.alu(mov32i(70, TILE_TOKENS), 6);
        c.alu(isetp_u32(5, Compare::Lt, 6, 70), 12);
        c.alu(mov(15, 5).pred(5, true), 1);
        c.alu(iadd3(15, base_reg, 6, RZ).pred(5, false), 6);
        c.alu(isetp_u32(5, Compare::Lt, 15, 5), 12);
        c.prod_r(ldg(68, 64, Width::B32, Scope::Sys).pred(5, false), 0, 5, 1);
        c.prod_r(ldg(69, 66, Width::B32, Scope::Sys).pred(5, false), 1, 5, 1);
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
        c.alu(iadd3(70, 14, 71, RZ), 6);
        c.issue(
            shared(false, 68, 70, 4096, Width::B32).pred(5, false),
            ControlCode {
                read_sb: 4,
                ..ControlCode::with_stall(2)
            },
        );
        c.issue(
            shared(false, 69, 70, 4224, Width::B32).pred(5, false),
            ControlCode {
                read_sb: 4,
                ..ControlCode::with_stall(2)
            },
        );
        c.wait(1 << 4, bar_sync());
    };

    // Prologue: load tile 0 into SMEM buffer 0
    emit_ldg(&mut c, 11);
    emit_sts_and_bar(&mut c);

    // Main double-buffered tile loop (up to 4 tiles per 128-token page)
    let tile_loop = c.0.len();
    c.alu(iadd_imm(10, 11, TILE_TOKENS as i32), 6);
    c.alu(isetp_u32(2, Compare::Lt, 10, 5), 6); // P2 = has_next
    // Advance global pointers by 2048B (KV) and 128B (scales) and prefetch next tile
    c.wait_alu(1 << 5, imad_wide(18, 13, 12, 18), 8);
    c.alu(imad_wide(20, 13, 12, 20), 8);
    c.alu(mov32i(70, TILE_TOKENS * KV_Q4_SCALE_BYTES_PER_TOKEN), 6); // 128
    c.alu(imad_wide(64, 13, 70, 64), 8);
    c.alu(imad_wide(66, 13, 70, 66), 8);
    emit_ldg(&mut c, 10);

    // Valid Q warps compute on current SMEM buffer R14
    let skip_compute = c.0.len();
    c.alu(nop(), 1); // patched to @!P3 BRA skip_compute_target

    // rem = min(num_tokens - tile_base, TILE_TOKENS) -> R15
    c.alu(lop3(15, 11, RZ, RZ, 0x0f), 6);
    c.alu(iadd_imm(15, 15, 1), 6);
    c.alu(iadd3(15, 5, 15, RZ), 6);
    c.alu(mov32i(16, TILE_TOKENS), 6);
    c.alu(isetp_u32(0, Compare::Gt, 15, 16), 12);
    c.alu(mov(15, 16).pred(0, false), 6);

    c.alu(iadd3(16, 14, 51, RZ), 1); // SMEM KV offset
    c.alu(iadd_imm(70, 14, 4096), 6); // SMEM scale offset

    let inner_loop = c.0.len();
    c.prod(shared(true, 60, 16, 0, Width::B32), 2, 1); // K packed u32 (2 lanes share)
    c.prod(shared(true, 61, 70, 0, Width::B32), 2, 1); // K scale pair
    c.prod(shared(true, 62, 16, 2048, Width::B32), 3, 1); // V packed u32
    c.prod(shared(true, 63, 70, 128, Width::B32), 3, 1); // V scale pair

    // On-the-fly K dequantization (sb 2) + Q.K dot product
    c.wait_alu(1 << 2, shf_r_hi(60, RZ, 73, 60), 1);
    c.alu(hadd2_f32_widen(17, 61, false).pred(6, true), 1);
    c.alu(hadd2_f32_widen(17, 61, true).pred(6, false), 4);
    c.alu(lop3(36, 60, 72, 74, 0xea), 1); // 2^23 + u0
    c.alu(shf_r_u32_hi_imm(37, RZ, 4, 60), 1);
    c.alu(shf_r_u32_hi_imm(38, RZ, 8, 60), 1);
    c.alu(shf_r_u32_hi_imm(39, RZ, 12, 60), 4);
    c.alu(lop3(37, 37, 72, 74, 0xea), 1); // 2^23 + u1
    c.alu(lop3(38, 38, 72, 74, 0xea), 1); // 2^23 + u2
    c.alu(lop3(39, 39, 72, 74, 0xea), 1); // 2^23 + u3
    c.alu(fadd(36, 36, 75), 4); // u0 - 8
    c.alu(fadd(37, 37, 75), 1); // u1 - 8
    c.alu(fadd(38, 38, 75), 1); // u2 - 8
    c.alu(fadd(39, 39, 75), 2); // u3 - 8
    c.alu(fmul(30, 32, 36), 6);
    c.alu(ffma(30, 33, 37, 30), 6);
    c.alu(ffma(30, 34, 38, 30), 6);
    c.alu(ffma(30, 35, 39, 30), 6);
    c.alu(fmul(30, 30, 17), 6); // * k_scale

    // Warp dot reduction + online softmax
    for delta in [1u8, 2, 4, 8, 16] {
        c.prod(shfl_bfly(31, 30, delta), 4, 1);
        c.wait_alu(1 << 4, fadd(30, 30, 31), 6);
    }
    c.alu(fmul(30, 30, 7), 6);
    c.alu(fmnmx(48, 26, 30, true), 6);
    c.alu(fsub(49, 26, 48), 1);
    c.alu(fsub(50, 30, 48), 6);
    c.alu(fmul(49, 49, 28), 1);
    c.alu(fmul(50, 50, 28), 6);
    c.prod(mufu(49, 49, Mufu::Ex2), 4, 1);
    c.prod(mufu(50, 50, Mufu::Ex2), 4, 1);
    c.alu(mov(26, 48), 1);

    // On-the-fly V dequantization (sb 3), overlapped with MUFU.EX2 (sb 4)
    c.wait_alu(1 << 3, shf_r_hi(62, RZ, 73, 62), 1);
    c.alu(hadd2_f32_widen(17, 63, false).pred(6, true), 1);
    c.alu(hadd2_f32_widen(17, 63, true).pred(6, false), 4);
    c.alu(lop3(40, 62, 72, 74, 0xea), 1);
    c.alu(shf_r_u32_hi_imm(41, RZ, 4, 62), 1);
    c.alu(shf_r_u32_hi_imm(42, RZ, 8, 62), 1);
    c.alu(shf_r_u32_hi_imm(43, RZ, 12, 62), 4);
    c.alu(lop3(41, 41, 72, 74, 0xea), 1);
    c.alu(lop3(42, 42, 72, 74, 0xea), 1);
    c.alu(lop3(43, 43, 72, 74, 0xea), 1);
    c.alu(fadd(40, 40, 75), 4);
    c.alu(fadd(41, 41, 75), 1);
    c.alu(fadd(42, 42, 75), 1);
    c.alu(fadd(43, 43, 75), 1);

    // Rescale O and accumulate V (wait sb 4 for MUFU.EX2)
    c.wait_alu_reuse(1 << 4, fmul(44, 49, 44), 1, 1);
    c.alu_reuse(fmul(45, 49, 45), 1, 1);
    c.alu_reuse(fmul(46, 49, 46), 1, 1);
    c.alu(fmul(47, 49, 47), 1);
    c.alu(ffma(27, 49, 27, 50), 1);
    c.alu(fmul(50, 50, 17), 6); // p * v_scale
    c.alu_reuse(ffma(44, 50, 40, 44), 1, 1);
    c.alu_reuse(ffma(45, 50, 41, 45), 1, 1);
    c.alu_reuse(ffma(46, 50, 42, 46), 1, 1);
    c.alu(ffma(47, 50, 43, 47), 1);
    c.alu(iadd_imm(16, 16, KV_Q4_PACKED_BYTES_PER_TOKEN as i32), 1);
    c.alu(iadd_imm(70, 70, KV_Q4_SCALE_BYTES_PER_TOKEN as i32), 1);
    c.alu(iadd_imm(15, 15, -1), 6);
    c.alu(isetp_u32(0, Compare::Ne, 15, RZ), 6);
    c.back(inner_loop);

    c.branch_at_neg(skip_compute, c.0.len(), 3);

    let tile_done = c.0.len();
    c.alu(nop(), 1); // patched to @!P2 BRA epilogue

    c.alu(mov(11, 10), 1);
    c.alu(mov32i(15, BUF_STRIDE), 6);
    c.alu(lop3(14, 14, 15, RZ, 0x3c), 6); // cur_buf ^= BUF_STRIDE
    emit_sts_and_bar(&mut c);
    c.back_pred(tile_loop, 2);

    // Epilogue
    let epilogue = c.0.len();
    c.branch_at_neg(tile_done, epilogue, 2);
    c.branch_at(empty, epilogue, 0);
    c.op(exit().pred(3, true));
    c.store(stg(22, 44, Width::B128, Scope::Sys));
    c.store(stg(24, 26, Width::B64, Scope::Sys).pred(1, false));
    c.op(exit());

    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}
