//! Additional SM70 forms; the tests decode the raw words with nvdisasm.
use voltasass_toolchain::isa::{Instruction, Scope, Width};

pub(super) fn shfl_bfly(dst: u8, src: u8, delta: u8) -> Instruction {
    assert!(delta < 32);
    Instruction {
        lo: 0x0c00_1f00_0000_7f89 | (dst as u64) << 16 | (src as u64) << 24 | (delta as u64) << 53,
        hi: 0xe0000, // PT, full-warp clamp 0x1f
    }
}

pub(super) fn sts(addr: u8, src: u8) -> Instruction {
    Instruction {
        lo: 0x7388 | (addr as u64) << 24 | (src as u64) << 32,
        hi: 0x800,
    }
}

pub(super) fn lds_uniform(dst: u8, offset: u16) -> Instruction {
    Instruction {
        lo: 0xff00_7984 | (dst as u64) << 16 | (offset as u64) << 40,
        hi: 0x1800,
    }
}

pub(super) fn i2f_u32(dst: u8, src: u8) -> Instruction {
    Instruction {
        lo: 0x7306 | (dst as u64) << 16 | (src as u64) << 32,
        hi: 0x201000,
    }
}

/// Global load with signed 24-bit byte offset: `LDG.E[.64|.128][.GPU|.SYS] Rd, [Ra + offset]`.
pub(super) fn ldg_off(dst: u8, addr: u8, offset: i32, w: Width, scope: Scope) -> Instruction {
    assert!(addr % 2 == 0);
    assert!(dst % (1 << (w as u8 - 4)) == 0);
    assert!((-(1 << 23)..(1 << 23)).contains(&offset));
    let flags = 0x8100u64 | ((scope as u64) << 13) | ((w as u64) << 9);
    let off_bits = ((offset as u32) & 0x00ff_ffff) as u64;
    Instruction {
        lo: 0x7381 | (dst as u64) << 16 | (addr as u64) << 24 | (off_bits << 40),
        hi: 0x1e0000 | flags,
    }
}

/// Global store with signed 24-bit byte offset: `STG.E[.64|.128][.GPU|.SYS] [Ra + offset], Rb`.
pub(super) fn stg_off(addr: u8, src: u8, offset: i32, w: Width, scope: Scope) -> Instruction {
    assert!(addr % 2 == 0);
    assert!(src % (1 << (w as u8 - 4)) == 0);
    assert!((-(1 << 23)..(1 << 23)).contains(&offset));
    let flags = 0x8100u64 | ((scope as u64) << 13) | ((w as u64) << 9);
    let off_bits = ((offset as u32) & 0x00ff_ffff) as u64;
    Instruction {
        lo: 0x7386 | (addr as u64) << 24 | (src as u64) << 32 | (off_bits << 40),
        hi: 0x100000 | flags,
    }
}

/// `FFMA Rd, Ra, Rb, -Rc` (negated accumulator operand).
pub(super) fn ffma_neg_c(d: u8, a: u8, b: u8, c: u8) -> Instruction {
    Instruction {
        lo: 0x7223 | (d as u64) << 16 | (a as u64) << 24 | (b as u64) << 32,
        hi: (c as u64) | 0x800, // bit 75 (hi bit 11) = negate Rc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, process::Command};
    #[test]
    fn decode_extensions() {
        let mut examples = vec![
            (sts(26, 23).pred(2, false), "@P2 STS [R26], R23".into()),
            (i2f_u32(24, 7), "I2F.U32 R24, R7".into()),
            (
                ldg_off(32, 8, 0x800, Width::B128, Scope::Gpu),
                "LDG.E.128.GPU R32, [R8+0x800]".into(),
            ),
            (
                stg_off(12, 32, 0x1000, Width::B128, Scope::Gpu),
                "STG.E.128.GPU [R12+0x1000], R32".into(),
            ),
            (
                ffma_neg_c(26, 22, 24, 26),
                "FFMA R26, R22, R24, -R26".into(),
            ),
        ];
        for delta in [1, 2, 4, 8, 16] {
            examples.push((
                shfl_bfly(24, 23, delta),
                format!("SHFL.BFLY PT, R24, R23, 0x{delta:x}, 0x1f"),
            ));
        }
        for off in [0, 4, 8, 12] {
            let addr = if off == 0 {
                "RZ".into()
            } else {
                format!("0x{off:x}")
            };
            examples.push((lds_uniform(24, off), format!("LDS.U R24, [{addr}]")));
        }
        let path = std::env::temp_dir().join(format!("ops-{}-isa.bin", std::process::id()));
        fs::write(
            &path,
            examples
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
        for (_, text) in examples {
            assert!(asm.contains(&text), "missing {text}: {asm}");
        }
    }
}
