use voltasass_toolchain::isa::*;

/// Volta's exact widening conversion (also used by ptxas for cvt.f32.f16).
pub(super) fn widen_half(d: u8, src: u8, high: bool) -> Instruction {
    Instruction {
        lo: 0xa00000ff00007230 | (u64::from(d) << 16) | (u64::from(src) << 24),
        hi: 0x4800 | (u64::from(high) << 10),
    }
}

pub(super) fn widen_byte(d: u8, src: u8, byte: u8) -> Instruction {
    assert!(byte < 4);
    Instruction {
        lo: 0x7306 | (u64::from(d) << 16) | (u64::from(src) << 32) | (u64::from(byte) << 60),
        hi: 0x1400,
    }
}

pub(super) fn max(d: u8, a: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7209 | (d as u64) << 16 | (a as u64) << 24 | (b as u64) << 32,
        hi: 0x0780_0000, // FMNMX with !PT selects max
    }
}
pub(super) fn sub(d: u8, a: u8, b: u8) -> Instruction {
    let mut i = fadd(d, a, b);
    i.lo |= 1 << 63;
    i
}
pub(super) fn lg2(d: u8, b: u8) -> Instruction {
    let mut i = mufu(d, b, Mufu::Ex2);
    i.hi |= 1 << 10;
    i
}
pub(super) fn butterfly(d: u8, a: u8, delta: u8) -> Instruction {
    assert!(delta < 32);
    Instruction {
        lo: 0x0c00_1f00_0000_7f89 | (d as u64) << 16 | (a as u64) << 24 | (delta as u64) << 53,
        hi: 0xe0000,
    }
}

#[test]
fn disassemble_native_forms() {
    use std::{fs, process::Command};
    let forms = [
        (
            widen_half(40, 55, false),
            "HADD2.F32 R40, R55.H0_H0, -RZ.H0_H0",
        ),
        (
            widen_half(41, 55, true),
            "HADD2.F32 R41, R55.H1_H1, -RZ.H0_H0",
        ),
        (widen_byte(37, 52, 0), "I2F.S8 R37, R52"),
        (widen_byte(37, 52, 1), "I2F.S8 R37, R52.B1"),
        (widen_byte(37, 52, 2), "I2F.S8 R37, R52.B2"),
        (widen_byte(37, 52, 3), "I2F.S8 R37, R52.B3"),
        (max(5, 4, 5), "FMNMX R5, R4, R5, !PT"),
        (sub(4, 4, 5), "FADD R4, R4, -R5"),
        (lg2(8, 9), "MUFU.LG2 R8, R9"),
        (butterfly(11, 10, 16), "SHFL.BFLY PT, R11, R10, 0x10, 0x1f"),
    ];
    let path = std::env::temp_dir().join(format!("attn-isa-{}.bin", std::process::id()));
    fs::write(
        &path,
        forms
            .iter()
            .flat_map(|(i, _)| i.control(Default::default()).unwrap().bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let out = Command::new("nvdisasm")
        .args(["-b", "SM70"])
        .arg(&path)
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let asm = String::from_utf8_lossy(&out.stdout);
    for (_, text) in forms {
        assert!(asm.contains(text), "{asm}");
    }
}
