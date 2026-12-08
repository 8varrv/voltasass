//! Operand forms missing from the common SM70 encoder. The disassembly test
//! checks the complete emitted instruction stream in raw SM70 mode.
use voltasass_toolchain::isa::*;

fn imm(mut i: Instruction, value: u32) -> Instruction {
    i.lo = (i.lo & 0xffff_f0ff) | 0x800 | u64::from(value) << 32;
    i
}
pub(crate) fn mad(d: u8, a: u8, factor: u32, c: u8) -> Instruction {
    imm(imad(d, a, 0, c), factor)
}
pub(crate) fn mask(d: u8, a: u8, bits: u32) -> Instruction {
    imm(lop3(d, a, 0, RZ, 0xc0), bits)
}
pub fn ctaid_y(d: u8) -> Instruction {
    let mut i = s2r(d, Special::CtaidX);
    i.hi += 1 << 8; // SR_CTAID.Y follows SR_CTAID.X
    i
}

pub fn shuffle_bfly(d: u8, a: u8, offset: u8) -> Instruction {
    assert!(offset < 32);
    // SHFL.BFLY PT, d, a, offset, 0x1f
    Instruction {
        lo: 0x0c001f0000007f89
            | (u64::from(d) << 16)
            | (u64::from(a) << 24)
            | (u64::from(offset) << 53),
        hi: 0xe0000,
    }
}

pub fn shuffle_pair(d: u8, a: u8) -> Instruction {
    shuffle_bfly(d, a, 1)
}

pub fn shr(d: u8, a: u8, shift: u8) -> Instruction {
    assert!(shift < 32);
    let mut i = shf_r_hi(d, RZ, shift, a);
    i.lo = (i.lo & !0xfff) | 0x819; // SHF.R.U32.HI d, RZ, imm, a
    i
}

/// LOP3.LUT Rd, Ra, imm32, Rc, 0xea: (Ra & imm32) | Rc.
pub fn insert_masked(d: u8, a: u8, mask: u32, base: u8) -> Instruction {
    let mut i = lop3(d, a, 0, base, 0xea);
    i.lo = (i.lo & !0xfff) | 0x812 | (u64::from(mask) << 32);
    i
}

pub fn ldg_offset(d: u8, addr: u8, w: Width, offset: u16) -> Instruction {
    let mut i = ldg(d, addr, w, Scope::Gpu);
    i.lo |= u64::from(offset) << 40;
    i
}

pub fn ldg_u16(d: u8, addr: u8) -> Instruction {
    let mut i = ldg(d, addr, Width::B32, Scope::Gpu);
    i.hi = (i.hi & !(7 << 9)) | (2 << 9);
    i
}

pub fn half_to_float(d: u8, a: u8) -> Instruction {
    // CUDA 12.6 lowering of cvt.f32.f16 on Volta:
    // HADD2.F32 d, a.H0_H0, -RZ.H0_H0.
    Instruction {
        lo: 0xa00000ff00007230 | (u64::from(d) << 16) | (u64::from(a) << 24),
        hi: 0x4800,
    }
}

pub fn half_diff_f32(d: u8, a: u8, high: bool, b: u8) -> Instruction {
    let mut i = half_to_float(d, a);
    i.lo = (i.lo & !(255 << 32)) | ((b as u64) << 32);
    i.hi |= u64::from(high) << 10;
    i
}

pub fn sts(addr: u8, src: u8) -> Instruction {
    Instruction {
        lo: 0x7388 | (addr as u64) << 24 | (src as u64) << 32,
        hi: 0x800,
    }
}

pub fn lds(dst: u8, addr: u8, offset: u16) -> Instruction {
    Instruction {
        lo: 0x7984 | (dst as u64) << 16 | (addr as u64) << 24 | (offset as u64) << 40,
        hi: 0x800,
    }
}

/// `RED.E.ADD.F32.FTZ.RN.STRONG.GPU [Raddr + offset], Rsrc`
pub fn red_add_f32(addr: u8, src: u8, offset: i32) -> Instruction {
    assert!(addr.is_multiple_of(2));
    assert!((-(1 << 23)..(1 << 23)).contains(&offset));
    let off24 = (offset as u32) & 0x00ff_ffff;
    Instruction {
        lo: 0x798e | (u64::from(addr) << 24) | (u64::from(src) << 32) | (u64::from(off24) << 40),
        hi: 0x0011_4700,
    }
}
