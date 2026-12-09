//! Core shared types, SM70 hardware constants, control-code bitfields,
//! kernel manifests, and quantization/layout descriptors for VoltaSASS.

pub mod sha256;

pub const VS_ABI_VERSION: u32 = 1;

/// Tesla V100 PCIe 32GB (SM70) reference hardware constants (Spec §2.1).
pub mod sm70_hw {
    pub const SM_MAJOR: i32 = 7;
    pub const SM_MINOR: i32 = 0;
    pub const NUM_SMS: u32 = 80;
    pub const TENSOR_CORES: u32 = 640;
    pub const PCIE_FP16_TENSOR_TFLOPS: f64 = 112.0;
    pub const SXM2_FP16_TENSOR_TFLOPS: f64 = 125.0;
    pub const PCIE_FP32_TFLOPS: f64 = 14.0;
    pub const HBM2_BANDWIDTH_GBS: f64 = 900.0;
    pub const REGS_PER_SM: u32 = 65_536;
    pub const MAX_WARPS_PER_SM: u32 = 64;
    pub const MAX_THREADS_PER_SM: u32 = 2_048;
    pub const MAX_CTAS_PER_SM: u32 = 32;
    pub const MAX_REGS_PER_THREAD: u32 = 255;
    pub const MAX_SHARED_BYTES_PER_SM: u32 = 96 * 1024;
    /// SM70 user parameter base offset in constant bank 0 (.nv.constant0).
    pub const PARAM_CBANK_BASE: u32 = 0x160;
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Fp16 = 0,
    Fp32 = 1,
    Bf16 = 2,
    Int8 = 3,
    Int4 = 4,
    Uint32 = 5,
    Uint64 = 6,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantKind {
    NoneFp16 = 0,
    Q4SG128 = 1,
    Q4SG32 = 2,
    Q8SG64 = 3,
    Nvfp4G16 = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayoutId {
    RowMajor,
    Sm70QpnN32K16,
    Sm70QpnN32K16PairedGateUp,
}

impl LayoutId {
    pub fn as_str(&self) -> &'static str {
        match self {
            LayoutId::RowMajor => "row_major",
            LayoutId::Sm70QpnN32K16 => "sm70.qpn.n32.k16",
            LayoutId::Sm70QpnN32K16PairedGateUp => "sm70.qpn.n32.k16.paired_gate_up",
        }
    }
}

/// SM70 special mark values in bits 124:122 when warp yield is enabled (Spec §10.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecialMark {
    None = 0b000,
    Start = 0b001,
    Tile = 0b010,
    End = 0b100,
    Exempt = 0b101,
}

/// Typed union for SM70 control-code bits 124:122 (Spec §10.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReuseOrMark {
    /// Nonzero masks disable warp yield. Zero permits warp yield.
    Reuse(u8),
    /// Warp yield enabled (raw bit 109 clear): special mark.
    Mark(SpecialMark),
}

/// SM70 23-bit scheduling control code occupying bits 105..=127 of a 128-bit instruction
/// (i.e. bits 41..=63 of the upper 64-bit word `hi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlCode {
    /// Stall count: 0..=15 (bits 105..=108).
    pub stall: u8,
    /// Write dependency barrier / scoreboard: 0..=5, or 7 = none (bits 110..=112).
    pub write_sb: u8,
    /// Read dependency barrier / scoreboard: 0..=5, or 7 = none (bits 113..=115).
    pub read_sb: u8,
    /// Wait barrier bitmask: 0..=63 (bits 116..=121).
    pub wait_mask: u8,
    /// Typed reuse/mark union (sets hardware yield bit 109 and bits 122..=124).
    pub reuse_or_mark: ReuseOrMark,
}

impl Default for ControlCode {
    fn default() -> Self {
        Self {
            stall: 1,
            write_sb: 7,
            read_sb: 7,
            wait_mask: 0,
            reuse_or_mark: ReuseOrMark::Reuse(0),
        }
    }
}

impl ControlCode {
    pub fn with_stall(stall: u8) -> Self {
        Self {
            stall,
            ..Self::default()
        }
    }

    /// Encode into bits 41..=63 of the upper 64-bit word (`hi`), enforcing
    /// bits 125..=127 == 0 (Spec §10.4).
    pub fn encode_hi_bits(&self) -> Result<u64, &'static str> {
        if self.stall > 15 {
            return Err("stall must be in 0..=15");
        }
        if !matches!(self.write_sb, 0..=5 | 7) || !matches!(self.read_sb, 0..=5 | 7) {
            return Err("scoreboard index must be in 0..=5 or 7");
        }
        if self.wait_mask > 63 {
            return Err("wait_mask must be in 0..=63");
        }
        let (no_yield, union_bits): (u64, u64) = match self.reuse_or_mark {
            ReuseOrMark::Reuse(mask) => {
                if mask > 7 {
                    return Err("reuse mask must be in 0..=7 (bit 125 forbidden)");
                }
                // V100 / nvdisasm 12.6: operand reuse requires raw bit 109 set.
                (u64::from(mask != 0), mask as u64)
            }
            ReuseOrMark::Mark(mark) => (0, mark as u64),
        };
        let bits = ((self.stall as u64) << 41)
            | (no_yield << 45)
            | ((self.write_sb as u64) << 46)
            | ((self.read_sb as u64) << 49)
            | ((self.wait_mask as u64) << 52)
            | (union_bits << 58);
        Ok(bits)
    }
}

/// Kernel parameter descriptor used by the CUBIN emitter (Spec §10.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelParam {
    pub name: String,
    pub size: u32,
    pub align: u32,
}

impl KernelParam {
    pub fn ptr(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            size: 8,
            align: 8,
        }
    }
    pub fn u32(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            size: 4,
            align: 4,
        }
    }
    pub fn u64(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            size: 8,
            align: 8,
        }
    }
    pub fn f32(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            size: 4,
            align: 4,
        }
    }
}

/// Single-source manifest for an emitted SM70 CUBIN kernel (Spec §10.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelManifest {
    pub name: String,
    pub params: Vec<KernelParam>,
    pub reg_count: u32,
    pub static_shared_bytes: u32,
    pub dynamic_shared_bytes: u32,
    pub named_barriers: u32,
    pub max_threads_per_block: u32,
}

/// Compute aligned parameter offsets and total parameter byte count (Spec §10.3).
///
/// # Panics
/// Panics if an alignment is not a power of two or the layout exceeds `u32::MAX`.
pub fn layout_kernel_params(params: &[KernelParam]) -> (Vec<(u32, u32)>, u32) {
    let mut offset = 0u32;
    let mut out = Vec::with_capacity(params.len());
    for p in params {
        assert!(p.align.is_power_of_two(), "parameter alignment must be a power of two");
        offset = offset.checked_next_multiple_of(p.align).expect("parameter alignment overflow");
        out.push((offset, p.size));
        offset = offset.checked_add(p.size).expect("parameter size overflow");
    }
    (out, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waitable_scoreboards_and_none() {
        for sb in 0..=8 {
            let expected = matches!(sb, 0..=5 | 7);
            let base = ControlCode::default();
            assert_eq!(ControlCode { read_sb: sb, ..base }.encode_hi_bits().is_ok(), expected);
            assert_eq!(ControlCode { write_sb: sb, ..base }.encode_hi_bits().is_ok(), expected);
        }
    }

    #[test]
    fn invalid_parameter_layouts_fail() {
        let param = |size, align| KernelParam { name: String::new(), size, align };
        for params in [
            vec![param(1, 0)],
            vec![param(1, 3)],
            vec![param(u32::MAX, 1), param(0, 4)],
            vec![param(u32::MAX, 1), param(1, 1)],
        ] {
            assert!(std::panic::catch_unwind(|| layout_kernel_params(&params)).is_err());
        }
    }

    #[test]
    fn test_param_alignment_u32_u64() {
        let params = vec![KernelParam::u32("n"), KernelParam::ptr("out")];
        let (offsets, total) = layout_kernel_params(&params);
        assert_eq!(offsets, vec![(0, 4), (8, 8)]);
        assert_eq!(total, 16);
    }

    #[test]
    fn test_control_code_rejects_bit125() {
        let ctrl = ControlCode {
            reuse_or_mark: ReuseOrMark::Reuse(8),
            ..ControlCode::default()
        };
        assert!(ctrl.encode_hi_bits().is_err());
    }
}
