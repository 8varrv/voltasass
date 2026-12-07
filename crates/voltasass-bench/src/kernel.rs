use voltasass_core::{sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub(crate) const BLOCK: usize = 128;
pub(crate) const ILP: usize = 8;
pub(crate) const TILE: usize = BLOCK * ILP * 16;
pub(crate) const GRID: usize = 2048;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Read,
    Copy,
    L2,
}
impl Mode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Read => "hbm_read_128_f32",
            Self::Copy => "hbm_copy_128_f32",
            Self::L2 => "l2_read_128_f32",
        }
    }
    pub(crate) fn size(self) -> usize {
        match self {
            Self::Read => 256 << 20,
            Self::Copy => 128 << 20,
            Self::L2 => 2 << 20,
        }
    }
    pub(crate) fn iterations(self) -> usize {
        if self == Self::L2 {
            64
        } else {
            self.size() / (GRID * TILE)
        }
    }
    pub(crate) fn bytes(self) -> usize {
        GRID * TILE * self.iterations() * if self == Self::Copy { 2 } else { 1 }
    }
}

// Positive byte displacement occupies lo[63:40]. For ld.global.cg the
// CUDA 12.6 reference translation is LDG.E.128.STRONG.GPU (bypasses L1).
fn displaced(mut i: Instruction, bytes: usize) -> Instruction {
    assert!(bytes < 1 << 23);
    i.lo |= (bytes as u64) << 40;
    i
}
fn cg128(dst: u8, offset: usize) -> Instruction {
    let mut i = ldg(dst, 12, Width::B128, Scope::Gpu);
    // Replace the weak/strong access bits; retain the GPU scope.
    i.hi = (i.hi & !(3 << 15)) | (2 << 15);
    displaced(i, offset)
}
fn sched(i: Instruction, stall: u8, write: u8, read: u8, waits: u8) -> Instruction {
    i.control(ControlCode {
        write_sb: write,
        read_sb: read,
        wait_mask: waits,
        ..ControlCode::with_stall(stall)
    })
    .unwrap()
}
fn fixed(i: Instruction) -> Instruction {
    sched(i, 6, 7, 7, 0)
}

pub(crate) fn program(mode: Mode) -> (KernelManifest, Vec<Instruction>) {
    let mut code = Vec::new();
    code.push(sched(s2r(2, Special::CtaidX), 1, 0, 7, 0));
    code.push(sched(s2r(3, Special::TidX), 1, 1, 7, 0));
    for j in 0..4 {
        code.push(fixed(mov_cbank(
            8 + j,
            PARAM_CBANK_BASE as u16 + 4 * j as u16,
        )));
    }
    code.push(fixed(mov32i(6, BLOCK as u32)));
    code.push(sched(imad(7, 2, 6, 3), 6, 7, 7, 3)); // unique output thread
    code.push(fixed(mov32i(6, 4)));
    code.push(fixed(imad_wide(14, 7, 6, 10))); // checksum address
    if mode == Mode::L2 {
        let tiles = mode.size() / TILE;
        assert!(tiles.is_power_of_two() && GRID.is_multiple_of(tiles));
        code.push(fixed(mov32i(6, (tiles - 1) as u32)));
        code.push(fixed(lop3(2, 2, 6, RZ, 0xc0))); // CTA modulo number of L2 tiles
    }
    code.push(fixed(mov32i(6, (BLOCK * ILP) as u32)));
    code.push(fixed(imad(7, 2, 6, 3))); // thread's first float4 index
    code.push(fixed(mov32i(6, 16)));
    code.push(fixed(mov32i(4, mode.iterations() as u32)));
    code.push(fixed(mov32i(5, 0))); // checksum modulo 2^32
    let head = code.len();
    code.push(fixed(imad_wide(12, 7, 6, 8)));
    if mode == Mode::Copy {
        code.push(fixed(imad_wide(14, 7, 6, 10)));
    }
    // Leave all eight loads outstanding. Four scoreboard counters, two
    // loads per counter. No payload register or address is overwritten.
    for j in 0..ILP {
        code.push(sched(
            cg128((16 + 4 * j) as u8, BLOCK * 16 * j),
            1,
            (j % 4) as u8,
            7,
            0,
        ));
    }
    if mode == Mode::Copy {
        for j in 0..ILP {
            code.push(sched(
                displaced(
                    stg(14, (16 + 4 * j) as u8, Width::B128, Scope::Sys),
                    BLOCK * 16 * j,
                ),
                1,
                7,
                4,
                if j == 0 { 15 } else { 0 },
            ));
        }
    } else {
        // 32 words plus carry-in -> 1 wrapping integer checksum, via a
        // balanced ternary tree. Every lane of every float4 participates.
        let mut regs: Vec<u8> = (16..48).chain([5]).collect();
        let mut first = true;
        while regs.len() > 1 {
            let mut next = vec![];
            for group in regs.chunks(3) {
                if group.len() > 1 {
                    let dst = if regs.len() <= 3 { 5 } else { group[0] };
                    code.push(sched(
                        iadd3(dst, group[0], group[1], *group.get(2).unwrap_or(&RZ)),
                        4,
                        7,
                        7,
                        if first { 15 } else { 0 },
                    ));
                    first = false;
                    next.push(dst);
                } else {
                    next.push(group[0]);
                }
            }
            regs = next;
        }
    }
    if mode != Mode::L2 {
        code.push(sched(
            iadd_imm(7, 7, (GRID * BLOCK * ILP) as i32),
            4,
            7,
            7,
            if mode == Mode::Copy { 16 } else { 0 },
        ));
    }
    code.push(fixed(iadd_imm(4, 4, -1)));
    code.push(fixed(isetp_u32(0, Compare::Ne, 4, RZ)));
    code.push(sched(
        bra((head as i64 - code.len() as i64 - 1) * 16).pred(0, false),
        0,
        7,
        7,
        0,
    ));
    if mode != Mode::Copy {
        code.push(fixed(stg(14, 5, Width::B32, Scope::Sys)));
    }
    code.push(fixed(exit()));
    let m = KernelManifest {
        name: mode.name().into(),
        params: vec![KernelParam::ptr("src"), KernelParam::ptr("dst")],
        reg_count: 50,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: BLOCK as u32,
    };
    (m, code)
}
pub(crate) fn build(mode: Mode) -> (KernelManifest, Vec<u8>) {
    let (m, code) = program(mode);
    let image = emit_cubin(&m, &code);
    (m, image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::{Path, PathBuf},
        process::Command,
    };
    fn dump(tool: &str, args: &[&str], bytes: &[u8], ext: &str) -> String {
        struct Remove(PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("test-{}.{ext}", std::process::id()));
        fs::write(&p, bytes).unwrap();
        let _guard = Remove(p.clone());
        let o = Command::new(tool).args(args).arg(p).output().unwrap();
        assert!(
            o.status.success() && o.stderr.is_empty(),
            "{tool}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap()
    }
    #[test]
    fn native_images_and_cache_operators() {
        for mode in [Mode::Read, Mode::Copy, Mode::L2] {
            let (m, code) = program(mode);
            let cubin = emit_cubin(&m, &code);
            let sass = dump("cuobjdump", &["--dump-sass"], &cubin, "cubin");
            assert!(sass.contains(&format!("Function : {}", mode.name())));
            assert_eq!(sass.matches("LDG.E.128.STRONG.GPU").count(), ILP);
            assert_eq!(
                sass.matches("STG.E.128.SYS").count(),
                if mode == Mode::Copy { ILP } else { 0 }
            );
            let elf = dump("cuobjdump", &["--dump-elf"], &cubin, "cubin");
            assert!(elf.contains(&format!(".text.{}", mode.name())));
            let raw: Vec<_> = code.iter().flat_map(|i| i.bytes()).collect();
            let dis = dump("nvdisasm", &["-b", "SM70"], &raw, "bin");
            for j in 1..ILP {
                assert!(dis.contains(&format!(
                    "LDG.E.128.STRONG.GPU R{}, [R12+{:#x}]",
                    16 + 4 * j,
                    BLOCK * 16 * j
                )));
                if mode == Mode::Copy {
                    assert!(dis.contains(&format!(
                        "STG.E.128.SYS [R14+{:#x}], R{}",
                        BLOCK * 16 * j,
                        16 + 4 * j
                    )));
                }
            }
        }
        let (nop, image) = voltasass_toolchain::build_nop_exit_cubin();
        assert!(dump("cuobjdump", &["--dump-sass"], &image, "cubin")
            .contains(&format!("Function : {}", nop.name)));
    }
}
