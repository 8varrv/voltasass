use std::{fs, process::Command};
use voltasass_core::{ControlCode, ReuseOrMark};
use voltasass_toolchain::{isa::*, *};

// One input per invocation of this helper, grouped so a missing or
// unrecognized instruction cannot be hidden by a match somewhere else.
fn disassemble(tool: &str, args: &[&str], stem: &str, data: &[u8]) -> Option<String> {
    let p = std::env::temp_dir().join(format!("voltasass-{}-{stem}.bin", std::process::id()));
    fs::write(&p, data).unwrap();
    let result = Command::new(tool).args(args).arg(&p).output();
    fs::remove_file(&p).unwrap();
    let output = match result {
        Ok(x) => x,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("Skipping: {tool} not in PATH");
            return None;
        }
        Err(e) => panic!("{tool}: {e}"),
    };
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).unwrap())
}
#[test]
fn reserved_control_bits() {
    assert!(nop()
        .control(ControlCode {
            reuse_or_mark: ReuseOrMark::Reuse(8),
            ..Default::default()
        })
        .is_err());
}
#[test]
fn raw_sm70_operand_goldens() {
    let mut cases = vec![
        (nop(), "NOP"),
        (exit().pred(3, true), "@!P3 EXIT"),
        (s2r(5, Special::TidX), "S2R R5, SR_TID.X"),
        (s2r(2, Special::CtaidX), "S2R R2, SR_CTAID.X"),
        (s2r(3, Special::LaneId), "S2R R3, SR_LANEID"),
        (s2r(3, Special::NtidX), "MOV R3, c[0x0][0x0]"),
        (mov(2, 4), "MOV R2, R4"),
        (mov32i(2, 0xabc), "MOV R2, 0xabc"),
        (mov_cbank(4, 0x168), "MOV R4, c[0x0][0x168]"),
        (iadd3(1, 2, 3, 4), "IADD3 R1, R2, R3, R4"),
        (iadd_imm(1, 2, 11), "IADD3 R1, R2, 0xb, RZ"),
        (imad(1, 2, 3, 4), "IMAD R1, R2, R3, R4"),
        (imad_wide(2, 1, 3, 4), "IMAD.WIDE.U32 R2, R1, R3, R4"),
        (imad_iadd(1, 2, 3), "IMAD.IADD R1, R2, 0x1, R3"),
        (shf_r_hi(1, 2, 3, 4), "SHF.R.U32.HI R1, R2, R3, R4"),
        (lea(1, 2, 3, 5), "LEA R1, R2, R3, 0x5"),
        (lop3(1, 2, 3, 4, 0x96), "LOP3.LUT R1, R2, R3, R4, 0x96, !PT"),
        (fadd(1, 2, 3), "FADD R1, R2, R3"),
        (fmul(1, 2, 3), "FMUL R1, R2, R3"),
        (ffma(1, 2, 3, 4), "FFMA R1, R2, R3, R4"),
        (bar_sync(), "BAR.SYNC 0x0"),
        (mufu(1, 2, Mufu::Ex2), "MUFU.EX2 R1, R2"),
        (mufu(1, 2, Mufu::Rsq), "MUFU.RSQ R1, R2"),
        (mufu(1, 2, Mufu::Rcp), "MUFU.RCP R1, R2"),
    ]
    .drain(..)
    .map(|(i, s)| (i, s.to_owned()))
    .collect::<Vec<_>>();
    for (cmp, mn) in [
        (Compare::Lt, "LT"),
        (Compare::Eq, "EQ"),
        (Compare::Le, "LE"),
        (Compare::Gt, "GT"),
        (Compare::Ne, "NE"),
        (Compare::Ge, "GE"),
    ] {
        cases.push((
            isetp_u32(2, cmp, 4, 5),
            format!("ISETP.{mn}.U32.AND P2, PT, R4, R5, PT"),
        ))
    }
    for (scope, s) in [
        (Scope::Cta, "CTA"),
        (Scope::Sm, "SM"),
        (Scope::Gpu, "GPU"),
        (Scope::Sys, "SYS"),
    ] {
        for (width, w) in [(Width::B32, ""), (Width::B64, ".64"), (Width::B128, ".128")] {
            cases.push((ldg(4, 6, width, scope), format!("LDG.E{w}.{s} R4, [R6]")));
            cases.push((stg(6, 4, width, scope), format!("STG.E{w}.{s} [R6], R4")));
        }
    }
    for step in 0..4 {
        cases.push((
            hmma884(step, 2, 4, 6, 8),
            format!("HMMA.884.F32.F32.STEP{step} R2, R4.ROW, R6.COL, R8"),
        ))
    }
    let pc = cases.len() * 16;
    cases.push((bra(0).pred(1, false), format!("@P1 BRA {:#x}", pc + 16)));
    cases.push((bra(-32), format!("BRA {pc:#x}")));
    let data: Vec<_> = cases.iter().flat_map(|(i, _)| i.bytes()).collect();
    if let Some(text) = disassemble("nvdisasm", &["-b", "SM70"], "raw", &data) {
        let lines: Vec<_> = text
            .lines()
            .filter_map(|l| l.split_once("*/"))
            .map(|(_, s)| {
                s.split(';')
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        assert_eq!(lines, cases.into_iter().map(|(_, s)| s).collect::<Vec<_>>());
    }
}
#[test]
fn cubin_sections_and_sass() {
    for ((m, image), mn) in [
        (build_nop_exit_cubin(), "EXIT"),
        (build_vec_copy_f32_cubin(), "LDG.E.SYS"),
        (build_vec_add_f32_cubin(), "FADD"),
        (build_gemv_f32_cubin(), "FFMA"),
    ] {
        if let Some(text) = disassemble("cuobjdump", &["-elf", "-sass"], &m.name, &image) {
            for s in [
                "abi=7, sm=70",
                &format!("Function : {}", m.name),
                &format!("reg = {}", m.reg_count),
                "EIATTR_REGCOUNT",
                "EIATTR_PARAM_CBANK",
                "EIATTR_EXIT_INSTR_OFFSETS",
                mn,
            ] {
                assert!(text.contains(s), "missing {s}")
            }
            assert_eq!(text.matches("EIATTR_KPARAM_INFO").count(), m.params.len())
        }
    }
}

#[test]
fn extended_sm70_isa_goldens() {
    let cases: Vec<(Instruction, String)> = vec![
        // S2R Y/Z axes
        (s2r(1, Special::TidY), "S2R R1, SR_TID.Y".into()),
        (s2r(2, Special::TidZ), "S2R R2, SR_TID.Z".into()),
        (s2r(3, Special::CtaidY), "S2R R3, SR_CTAID.Y".into()),
        (s2r(4, Special::CtaidZ), "S2R R4, SR_CTAID.Z".into()),
        // LDG / STG with 24-bit signed offsets
        (
            ldg_off(4, 6, Width::B32, Scope::Gpu, 0x10),
            "LDG.E.GPU R4, [R6+0x10]".into(),
        ),
        (
            ldg_off(4, 6, Width::B32, Scope::Sys, -0x10),
            "LDG.E.SYS R4, [R6+-0x10]".into(),
        ),
        (
            ldg_off(4, 6, Width::B64, Scope::Gpu, 0x20),
            "LDG.E.64.GPU R4, [R6+0x20]".into(),
        ),
        (
            ldg_off(4, 6, Width::B128, Scope::Sys, -0x40),
            "LDG.E.128.SYS R4, [R6+-0x40]".into(),
        ),
        (
            stg_off(6, 4, Width::B32, Scope::Gpu, 0x10),
            "STG.E.GPU [R6+0x10], R4".into(),
        ),
        (
            stg_off(6, 4, Width::B32, Scope::Sys, -0x10),
            "STG.E.SYS [R6+-0x10], R4".into(),
        ),
        (
            stg_off(6, 4, Width::B64, Scope::Gpu, 0x20),
            "STG.E.64.GPU [R6+0x20], R4".into(),
        ),
        (
            stg_off(6, 4, Width::B128, Scope::Sys, 0x40),
            "STG.E.128.SYS [R6+0x40], R4".into(),
        ),
        // LDG / STG cache hints
        (
            ldg_hint(4, 6, Width::B32, Scope::Sys, 0x20, CacheHint::Constant),
            "LDG.E.CONSTANT.SYS R4, [R6+0x20]".into(),
        ),
        (
            ldg_hint(4, 6, Width::B32, Scope::Gpu, 0x30, CacheHint::Strong),
            "LDG.E.STRONG.GPU R4, [R6+0x30]".into(),
        ),
        (
            ldg_hint(4, 6, Width::B32, Scope::Sys, 0x40, CacheHint::EvictFirst),
            "LDG.E.EF.SYS R4, [R6+0x40]".into(),
        ),
        (
            ldg_hint(4, 6, Width::B32, Scope::Sys, 0x50, CacheHint::LastUse),
            "LDG.E.LU.SYS R4, [R6+0x50]".into(),
        ),
        (
            stg_hint(6, 4, Width::B32, Scope::Gpu, 0x20, CacheHint::Strong),
            "STG.E.STRONG.GPU [R6+0x20], R4".into(),
        ),
        (
            stg_hint(6, 4, Width::B32, Scope::Sys, 0x30, CacheHint::EvictFirst),
            "STG.E.EF.SYS [R6+0x30], R4".into(),
        ),
        // Shared memory LDS / LDS.U / STS (B32, B64, B128, signed offsets)
        (lds(4, 6, Width::B32, 0), "LDS R4, [R6]".into()),
        (lds(4, 6, Width::B32, 0x10), "LDS R4, [R6+0x10]".into()),
        (lds(4, 6, Width::B32, -0x10), "LDS R4, [R6+-0x10]".into()),
        (lds(4, 6, Width::B64, 0x20), "LDS.64 R4, [R6+0x20]".into()),
        (lds(4, 6, Width::B128, 0x40), "LDS.128 R4, [R6+0x40]".into()),
        (lds_u(4, 6, Width::B32, 0x10), "LDS.U R4, [R6+0x10]".into()),
        (sts(6, 4, Width::B32, 0), "STS [R6], R4".into()),
        (sts(6, 4, Width::B32, 0x10), "STS [R6+0x10], R4".into()),
        (sts(6, 4, Width::B32, -0x10), "STS [R6+-0x10], R4".into()),
        (sts(6, 4, Width::B64, 0x20), "STS.64 [R6+0x20], R4".into()),
        (sts(6, 4, Width::B128, 0x40), "STS.128 [R6+0x40], R4".into()),
        // Common SM70 arithmetic / shuffle / permute / select
        (
            shfl_bfly(11, 10, 16),
            "SHFL.BFLY PT, R11, R10, 0x10, 0x1f".into(),
        ),
        (
            shfl_bfly(11, 10, 1),
            "SHFL.BFLY PT, R11, R10, 0x1, 0x1f".into(),
        ),
        (hadd2(16, 4, 5), "HADD2 R16, R4, R5".into()),
        (hmul2(18, 16, 6), "HMUL2 R18, R16, R6".into()),
        (hfma2(5, 16, 18, 7), "HFMA2 R5, R16, R18, R7".into()),
        (
            hadd2_f32_widen(40, 55, false),
            "HADD2.F32 R40, R55.H0_H0, -RZ.H0_H0".into(),
        ),
        (
            hadd2_f32_widen(41, 55, true),
            "HADD2.F32 R41, R55.H1_H1, -RZ.H0_H0".into(),
        ),
        (prmt(9, 0, 6, 7), "PRMT R9, R0, R6, R7".into()),
        (prmt_imm(4, 16, 0x3210, 18), "PRMT R4, R16, 0x3210, R18".into()),
        (sel(7, 0, 7, 2, false), "SEL R7, R0, R7, P2".into()),
        (sel(7, 0, 7, 2, true), "SEL R7, R0, R7, !P2".into()),
        (iadd3_imm(4, 4, 0x3039, 5), "IADD3 R4, R4, 0x3039, R5".into()),
        (fsub(4, 4, 5), "FADD R4, R4, -R5".into()),
        (fmnmx(5, 4, 5, true), "FMNMX R5, R4, R5, !PT".into()),
        (fmnmx(5, 4, 5, false), "FMNMX R5, R4, R5, PT".into()),
        (
            shf_r_u32_hi_imm(1, RZ, 5, 4),
            "SHF.R.U32.HI R1, RZ, 0x5, R4".into(),
        ),
        (i2f_u32(24, 7), "I2F.U32 R24, R7".into()),
        (i2f_s8(37, 52, 2), "I2F.S8 R37, R52.B2".into()),
        (mufu(8, 9, Mufu::Lg2), "MUFU.LG2 R8, R9".into()),
        // ControlCode helpers + operand reuse bits (raw bit 109 set on SM70)
        (
            ffma(1, 2, 3, 4)
                .with_stall(4)
                .with_wait(0b000011)
                .with_reuse(0b011),
            "FFMA R1, R2.reuse, R3.reuse, R4".into(),
        ),
    ];

    // Verify decode_control round-trip on chained helpers.
    let chained = ldg_off(4, 6, Width::B32, Scope::Gpu, 16)
        .with_stall(2)
        .with_write_sb(3)
        .with_read_sb(4)
        .with_wait(0b101010)
        .with_reuse(0b101);
    let c = chained.decode_control();
    assert_eq!(c.stall, 2);
    assert_eq!(c.write_sb, 3);
    assert_eq!(c.read_sb, 4);
    assert_eq!(c.wait_mask, 0b101010);
    assert_eq!(c.reuse_or_mark, ReuseOrMark::Reuse(0b101));
    assert_eq!(chained.hi >> 61, 0, "bits 125..=127 must remain zero");

    let data: Vec<_> = cases.iter().flat_map(|(i, _)| i.bytes()).collect();
    if let Some(text) = disassemble("nvdisasm", &["-b", "SM70"], "extended", &data) {
        let lines: Vec<_> = text
            .lines()
            .filter_map(|l| l.split_once("*/"))
            .map(|(_, s)| {
                s.split(';')
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        assert_eq!(lines, cases.into_iter().map(|(_, s)| s).collect::<Vec<_>>());
    }
}
