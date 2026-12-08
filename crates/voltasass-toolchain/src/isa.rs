//! SM70 little-endian 128-bit instructions. Operand order follows nvdisasm.
use voltasass_core::{ControlCode, ReuseOrMark, SpecialMark};

pub const RZ: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instruction {
    pub lo: u64,
    pub hi: u64,
}

impl Instruction {
    pub fn control(mut self, c: ControlCode) -> Result<Self, &'static str> {
        self.hi = (self.hi & ((1 << 41) - 1)) | c.encode_hi_bits()?;
        Ok(self)
    }

    /// Decode the 23-bit SM70 scheduling control code from bits 41..=63 of `hi`.
    pub fn decode_control(self) -> ControlCode {
        let stall = ((self.hi >> 41) & 0xf) as u8;
        let no_yield = ((self.hi >> 45) & 1) != 0;
        let write_sb = ((self.hi >> 46) & 0x7) as u8;
        let read_sb = ((self.hi >> 49) & 0x7) as u8;
        let wait_mask = ((self.hi >> 52) & 0x3f) as u8;
        let union_bits = ((self.hi >> 58) & 0x7) as u8;
        // A yield-enabled empty field is both Mark(None) and the default Reuse(0).
        let reuse_or_mark = if !no_yield && union_bits != 0 {
            let mark = match union_bits {
                0b001 => SpecialMark::Start,
                0b010 => SpecialMark::Tile,
                0b100 => SpecialMark::End,
                0b101 => SpecialMark::Exempt,
                _ => SpecialMark::None,
            };
            ReuseOrMark::Mark(mark)
        } else {
            ReuseOrMark::Reuse(union_bits)
        };
        ControlCode {
            stall,
            write_sb,
            read_sb,
            wait_mask,
            reuse_or_mark,
        }
    }

    /// Set stall cycles (0..=15), preserving all other control-code fields.
    pub fn with_stall(self, stall: u8) -> Self {
        assert!(stall <= 15, "stall must be in 0..=15");
        Self {
            hi: (self.hi & !(15 << 41)) | (u64::from(stall) << 41),
            ..self
        }
    }

    /// Set write dependency scoreboard (0..=5, or 7 = none).
    pub fn with_write_sb(self, sb: u8) -> Self {
        assert!(matches!(sb, 0..=5 | 7), "write_sb must be in 0..=5 or 7");
        Self {
            hi: (self.hi & !(7 << 46)) | (u64::from(sb) << 46),
            ..self
        }
    }

    /// Set read dependency scoreboard (0..=5, or 7 = none).
    pub fn with_read_sb(self, sb: u8) -> Self {
        assert!(matches!(sb, 0..=5 | 7), "read_sb must be in 0..=5 or 7");
        Self {
            hi: (self.hi & !(7 << 49)) | (u64::from(sb) << 49),
            ..self
        }
    }

    /// Set wait barrier bitmask (0..=63).
    pub fn with_wait(self, mask: u8) -> Self {
        assert!(mask <= 63, "wait_mask must be in 0..=63");
        Self {
            hi: (self.hi & !(63 << 52)) | (u64::from(mask) << 52),
            ..self
        }
    }

    /// Set 3-bit operand reuse mask (0..=7; nonzero masks disable warp yield).
    pub fn with_reuse(self, mask: u8) -> Self {
        let mut c = self.decode_control();
        c.reuse_or_mark = ReuseOrMark::Reuse(mask);
        self.control(c)
            .expect("reuse mask must be in 0..=7 (bit 125 forbidden)")
    }

    /// Set special mark (enables warp yield).
    pub fn with_mark(self, mark: SpecialMark) -> Self {
        let mut c = self.decode_control();
        c.reuse_or_mark = ReuseOrMark::Mark(mark);
        self.control(c).expect("valid special mark")
    }

    /// Apply @Pn or @!Pn; P7 is PT.
    pub fn pred(mut self, n: u8, neg: bool) -> Self {
        assert!(n < 8);
        self.lo = (self.lo & !0xf000) | ((n as u64 | (neg as u64) << 3) << 12);
        self
    }

    pub fn bytes(self) -> [u8; 16] {
        let mut out = [0; 16];
        out[..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..].copy_from_slice(&self.hi.to_le_bytes());
        out
    }

    pub fn is_exit(self) -> bool {
        self.lo & 0xfff == 0x94d
    }
}

fn ins(op: u16, d: u8, a: u8, b: u32, hi: u32) -> Instruction {
    Instruction {
        lo: u64::from(op | 0x7000) | (d as u64) << 16 | (a as u64) << 24 | (b as u64) << 32,
        hi: hi.into(),
    }
    .control(ControlCode::default())
    .unwrap()
}

fn check_i24(offset: i32) {
    assert!(
        (-(1 << 23)..(1 << 23)).contains(&offset),
        "24-bit signed offset out of range: {offset}"
    );
}

pub fn nop() -> Instruction {
    ins(0x918, 0, 0, 0, 0)
}

pub fn exit() -> Instruction {
    ins(0x94d, 0, 0, 0, 0x03800000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    TidX,
    TidY,
    TidZ,
    CtaidX,
    CtaidY,
    CtaidZ,
    NtidX,
    LaneId,
}

/// SM70 has a packed SR_NTID, not an SR_NTID.X selector. Lower the
/// scalar blockDim.x pseudo-register to its CUDA ABI constant, as ptxas does.
pub fn s2r(d: u8, s: Special) -> Instruction {
    let sr = match s {
        Special::TidX => 0x21,
        Special::TidY => 0x22,
        Special::TidZ => 0x23,
        Special::CtaidX => 0x25,
        Special::CtaidY => 0x26,
        Special::CtaidZ => 0x27,
        Special::LaneId => 0,
        Special::NtidX => return mov_cbank(d, 0),
    };
    ins(0x919, d, 0, 0, sr << 8)
}

pub fn mov(d: u8, b: u8) -> Instruction {
    ins(0x202, d, 0, b.into(), 0xf00)
}

pub fn mov_cbank(d: u8, offset: u16) -> Instruction {
    assert_eq!(offset % 4, 0);
    ins(0xa02, d, 0, (offset as u32) << 6, 0xf00)
}

pub fn mov32i(d: u8, imm: u32) -> Instruction {
    ins(0x802, d, 0, imm, 0xf00)
}

pub fn iadd3(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    ins(0x210, d, a, b.into(), 0x07ffe000 | c as u32)
}

pub fn iadd_imm(d: u8, a: u8, imm: i32) -> Instruction {
    iadd3_imm(d, a, imm, RZ)
}

/// `IADD3 Rd, Ra, imm32, Rc`
pub fn iadd3_imm(d: u8, a: u8, imm: i32, c: u8) -> Instruction {
    ins(0x810, d, a, imm as u32, 0x07ffe000 | c as u32)
}

pub fn imad(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    ins(0x224, d, a, b.into(), 0x078e0200 | c as u32)
}

pub fn imad_wide(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    assert!(d.is_multiple_of(2) && (c == RZ || c.is_multiple_of(2)));
    ins(0x225, d, a, b.into(), 0x078e0000 | c as u32)
}

pub fn imad_iadd(d: u8, a: u8, c: u8) -> Instruction {
    ins(0x824, d, a, 1, 0x078e0200 | c as u32)
}

pub fn shf_r_hi(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    ins(0x219, d, a, b.into(), 0x11600 | c as u32)
}

/// `SHF.R.U32.HI Rd, Ra, shift, Rc`
pub fn shf_r_u32_hi_imm(d: u8, a: u8, shift: u8, c: u8) -> Instruction {
    assert!(shift < 32);
    ins(0x819, d, a, shift.into(), 0x11600 | c as u32)
}

pub fn lea(d: u8, a: u8, b: u8, shift: u8) -> Instruction {
    assert!(shift < 32);
    ins(0x211, d, a, b.into(), 0x078e0000 | (shift as u32) << 11)
}

pub fn lop3(d: u8, a: u8, b: u8, c: u8, lut: u8) -> Instruction {
    ins(
        0x212,
        d,
        a,
        b.into(),
        0x078e0000 | (lut as u32) << 8 | c as u32,
    )
}

/// `PRMT Rd, Ra, Rsel, Rb` (byte permute with register selector).
pub fn prmt(d: u8, a: u8, sel: u8, b: u8) -> Instruction {
    ins(0x216, d, a, sel.into(), b.into())
}

/// `PRMT Rd, Ra, imm16, Rb` (byte permute with immediate selector).
pub fn prmt_imm(d: u8, a: u8, sel: u16, b: u8) -> Instruction {
    ins(0x816, d, a, sel.into(), b.into())
}

/// `SEL Rd, Ra, Rb, [!]Pp` (P7 is PT).
pub fn sel(d: u8, a: u8, b: u8, p: u8, neg: bool) -> Instruction {
    assert!(p < 8);
    ins(
        0x207,
        d,
        a,
        b.into(),
        ((p as u32) << 23) | ((neg as u32) << 26),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Compare {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

pub fn isetp_u32(p: u8, cmp: Compare, a: u8, b: u8) -> Instruction {
    assert!(p < 7);
    ins(
        0x20c,
        0,
        a,
        b.into(),
        0x03f00070 | (cmp as u32) << 12 | (p as u32) << 17,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Width {
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Scope {
    Cta = 0,
    Sm = 1,
    Gpu = 2,
    Sys = 3,
}

/// SM70 global memory cache and ordering qualifier for `LDG.E` / `STG.E`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheHint {
    /// Default weak memory ordering and normal cache policy.
    Default,
    /// `.CONSTANT` (read-only cache path; valid for `LDG.E` only).
    Constant,
    /// `.STRONG` (strong memory ordering; valid for `LDG.E` and `STG.E`).
    Strong,
    /// `.EF` (evict-first / streaming cache hint; valid for `LDG.E` and `STG.E`).
    EvictFirst,
    /// `.LU` (last-use cache hint; valid for `LDG.E` only).
    LastUse,
}

fn memory(
    load: bool,
    data: u8,
    addr: u8,
    w: Width,
    scope: Scope,
    offset: i32,
    hint: CacheHint,
) -> Instruction {
    assert!(addr.is_multiple_of(2));
    assert!(data.is_multiple_of(1 << (w as u8 - 4)));
    check_i24(offset);
    if !load {
        assert!(
            !matches!(hint, CacheHint::Constant | CacheHint::LastUse),
            "CacheHint::{hint:?} is only valid for LDG"
        );
    }
    let (order_bits, evict_bits): (u32, u32) = match hint {
        CacheHint::Default => (0x08000, 0x100000),
        CacheHint::Constant => (0x00000, 0x100000),
        CacheHint::Strong => (0x10000, 0x100000),
        CacheHint::EvictFirst => (0x08000, 0x000000),
        CacheHint::LastUse => (0x08000, 0x300000),
    };
    let off24 = (offset as u32) & 0x00ff_ffff;
    let flags = 0x0100 | order_bits | evict_bits | ((scope as u32) << 13) | ((w as u32) << 9);
    if load {
        ins(0x381, data, addr, off24 << 8, 0x0e0000 | flags)
    } else {
        ins(0x386, 0, addr, (data as u32) | (off24 << 8), flags)
    }
}

pub fn ldg(d: u8, addr: u8, w: Width, scope: Scope) -> Instruction {
    memory(true, d, addr, w, scope, 0, CacheHint::Default)
}

pub fn stg(addr: u8, b: u8, w: Width, scope: Scope) -> Instruction {
    memory(false, b, addr, w, scope, 0, CacheHint::Default)
}

/// `LDG.E[.{64,128}].<scope> Rd, [Raddr + offset]` with 24-bit signed byte offset.
pub fn ldg_off(d: u8, addr: u8, w: Width, scope: Scope, offset: i32) -> Instruction {
    memory(true, d, addr, w, scope, offset, CacheHint::Default)
}

/// `STG.E[.{64,128}].<scope> [Raddr + offset], Rb` with 24-bit signed byte offset.
pub fn stg_off(addr: u8, b: u8, w: Width, scope: Scope, offset: i32) -> Instruction {
    memory(false, b, addr, w, scope, offset, CacheHint::Default)
}

/// `LDG.E` with 24-bit signed byte offset and SM70 cache/ordering hint.
pub fn ldg_hint(
    d: u8,
    addr: u8,
    w: Width,
    scope: Scope,
    offset: i32,
    hint: CacheHint,
) -> Instruction {
    memory(true, d, addr, w, scope, offset, hint)
}

/// `STG.E` with 24-bit signed byte offset and SM70 cache/ordering hint.
pub fn stg_hint(
    addr: u8,
    b: u8,
    w: Width,
    scope: Scope,
    offset: i32,
    hint: CacheHint,
) -> Instruction {
    memory(false, b, addr, w, scope, offset, hint)
}

/// `LDS[.{64,128}] Rd, [Raddr + offset]` with 24-bit signed byte offset.
pub fn lds(d: u8, addr: u8, w: Width, offset: i32) -> Instruction {
    assert!(d.is_multiple_of(1 << (w as u8 - 4)));
    check_i24(offset);
    let off24 = (offset as u32) & 0x00ff_ffff;
    ins(0x984, d, addr, off24 << 8, (w as u32) << 9)
}

/// `LDS.U[.{64,128}] Rd, [Raddr + offset]` (uniform shared load) with 24-bit signed byte offset.
pub fn lds_u(d: u8, addr: u8, w: Width, offset: i32) -> Instruction {
    assert!(d.is_multiple_of(1 << (w as u8 - 4)));
    check_i24(offset);
    let off24 = (offset as u32) & 0x00ff_ffff;
    ins(0x984, d, addr, off24 << 8, 0x1000 | ((w as u32) << 9))
}

/// `STS[.{64,128}] [Raddr + offset], Rb` with 24-bit signed byte offset.
pub fn sts(addr: u8, b: u8, w: Width, offset: i32) -> Instruction {
    assert!(b.is_multiple_of(1 << (w as u8 - 4)));
    check_i24(offset);
    let off24 = (offset as u32) & 0x00ff_ffff;
    ins(0x388, 0, addr, (b as u32) | (off24 << 8), (w as u32) << 9)
}

pub fn fadd(d: u8, a: u8, b: u8) -> Instruction {
    ins(0x221, d, a, b.into(), 0)
}

/// `FADD Rd, Ra, -Rb`
pub fn fsub(d: u8, a: u8, b: u8) -> Instruction {
    let mut i = fadd(d, a, b);
    i.lo |= 1 << 63;
    i
}

pub fn fmul(d: u8, a: u8, b: u8) -> Instruction {
    ins(0x220, d, a, b.into(), 0x00400000)
}

pub fn ffma(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    ins(0x223, d, a, b.into(), c.into())
}

/// `FMNMX Rd, Ra, Rb, !PT` (max=true) or `PT` (max=false).
pub fn fmnmx(d: u8, a: u8, b: u8, max: bool) -> Instruction {
    ins(
        0x209,
        d,
        a,
        b.into(),
        if max { 0x0780_0000 } else { 0x0380_0000 },
    )
}

/// `HADD2 Rd, Ra, Rb` (packed FP16x2 add).
pub fn hadd2(d: u8, a: u8, b: u8) -> Instruction {
    ins(0x230, d, a, b.into(), 0)
}

/// `HMUL2 Rd, Ra, Rb` (packed FP16x2 multiply).
pub fn hmul2(d: u8, a: u8, b: u8) -> Instruction {
    ins(0x232, d, a, b.into(), 0)
}

/// `HFMA2 Rd, Ra, Rb, Rc` (packed FP16x2 fused multiply-add).
pub fn hfma2(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    ins(0x231, d, a, b.into(), c.into())
}

/// `HADD2.F32 Rd, Ra.H{0|1}_H{0|1}, -RZ.H0_H0` (SM70 FP16 -> FP32 widening).
pub fn hadd2_f32_widen(d: u8, src: u8, high: bool) -> Instruction {
    Instruction {
        lo: 0xa000_00ff_0000_7230 | (u64::from(d) << 16) | (u64::from(src) << 24),
        hi: 0x4800 | (u64::from(high) << 10),
    }
    .control(ControlCode::default())
    .unwrap()
}

/// `I2F.U32 Rd, Rb`
pub fn i2f_u32(d: u8, b: u8) -> Instruction {
    ins(0x306, d, 0, b.into(), 0x201000)
}

/// `I2F.S8 Rd, Rb[.B{1,2,3}]`
pub fn i2f_s8(d: u8, b: u8, byte: u8) -> Instruction {
    assert!(byte < 4);
    Instruction {
        lo: 0x7306 | (u64::from(d) << 16) | (u64::from(b) << 32) | (u64::from(byte) << 60),
        hi: 0x1400,
    }
    .control(ControlCode::default())
    .unwrap()
}

/// `SHFL.BFLY PT, Rd, Ra, delta, 0x1f` (full-warp butterfly shuffle).
pub fn shfl_bfly(d: u8, a: u8, delta: u8) -> Instruction {
    assert!(delta < 32);
    Instruction {
        lo: 0x0c00_1f00_0000_7f89 | (u64::from(d) << 16) | (u64::from(a) << 24) | (u64::from(delta) << 53),
        hi: 0xe0000,
    }
    .control(ControlCode::default())
    .unwrap()
}

/// Byte displacement relative to the instruction *after* the branch.
pub fn bra(delta: i64) -> Instruction {
    assert!(delta % 16 == 0 && (-(1i64 << 49)..(1i64 << 49)).contains(&delta));
    ins(
        0x947,
        0,
        0,
        delta as u32,
        0x03800000 | ((delta >> 32) as u32 & 0x3ffff),
    )
}

pub fn bar_sync() -> Instruction {
    ins(0xb1d, 0, 0, 0, 0)
}

pub fn hmma884(step: u8, d: u8, a: u8, b: u8, c: u8) -> Instruction {
    assert!(step < 4);
    ins(
        0x236,
        d,
        a,
        b.into(),
        0x5400 | (step as u32) << 15 | c as u32,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mufu {
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
}

pub fn mufu(d: u8, b: u8, op: Mufu) -> Instruction {
    ins(0x308, d, 0, b.into(), (op as u32) << 10)
}
