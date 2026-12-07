use std::{fs, process::Command};
use voltasass_core::{KernelManifest, KernelParam, ReuseOrMark, SpecialMark};
use voltasass_toolchain::{
    cubin::emit_cubin,
    isa::*,
    sched::{optimize_control_codes, optimize_control_codes_with_config, OptConfig},
};

fn disassemble(tool: &str, args: &[&str], stem: &str, data: &[u8]) -> Option<String> {
    let p = std::env::temp_dir().join(format!("voltasass-sched-{}-{stem}.bin", std::process::id()));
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
fn stall_reduction_independent_and_dependent_chains() {
    let input = vec![
        // Independent pair: stall on instr 0 should drop from 15 -> 1
        ffma(10, 2, 3, 10).with_stall(15),
        ffma(11, 4, 5, 11).with_stall(15),
        // Dependent FFMA chain on R10: instr 1 needs stall >= 3 (since 1+3=4 after instr 0)
        ffma(12, 10, 6, 12).with_stall(15),
        // Immediate dependent IADD3 on R12: instr 2 needs stall = 4
        iadd3(13, 12, 1, RZ).with_stall(15),
        // Dependent IMAD on R13 -> consumed by LDG address (needs 6 cycles!)
        imad_wide(14, 13, 6, 8).with_stall(15),
        ldg(20, 14, Width::B32, Scope::Gpu)
            .with_write_sb(0)
            .with_stall(15),
        nop().with_wait(1).with_stall(15),
        fadd(20, 20, 12).with_stall(15),
        exit().with_stall(15),
    ];

    let (opt, stats) = optimize_control_codes_with_config(&input, OptConfig::default());
    assert_eq!(stats.nops_removed, 1);
    assert_eq!(opt.len(), input.len() - 1);
    assert!(stats.total_stalls_after < stats.total_stalls_before);

    // Check individual stall counts:
    // 0: FFMA R10 -> independent of 1 (FFMA R11) => stall = 1
    assert_eq!(opt[0].decode_control().stall, 1);
    // 1: FFMA R11 -> 2 reads R10 (ready at 0+4=4), issued at 1 => stall = 3
    assert_eq!(opt[1].decode_control().stall, 3);
    // 2: FFMA R12 -> 3 reads R12 immediately => stall = 4
    assert_eq!(opt[2].decode_control().stall, 4);
    // 3: IADD3 R13 -> 4 reads R13 immediately => stall = 4
    assert_eq!(opt[3].decode_control().stall, 4);
    // 4: IMAD.WIDE R14 -> 5 is LDG [R14] (MIO pipe needs 8) => stall = 8
    assert_eq!(opt[4].decode_control().stall, 8);
    // 5: LDG R20 (write_sb=0) -> next is FADD R20 (which now carries wait_mask=1)
    assert_eq!(opt[5].decode_control().write_sb, 0);
    assert_eq!(opt[5].decode_control().stall, 1);
    // 6: FADD R20 merged wait_mask=1 from the removed NOP!
    assert_eq!(opt[6].decode_control().wait_mask, 1);
    // 7: EXIT
    assert!(opt[7].is_exit());
    assert_eq!(opt[7].decode_control().stall, 5);

    // Verify zero bit-125 violations across all instructions.
    for ins in &opt {
        assert_eq!(ins.hi >> 61, 0);
    }
}

#[test]
fn wait_nop_merge_and_bra_relocation() {
    // Loop structure modeled after build_gemv_f32_cubin:
    // 0: MOV32I R3, 0
    // 1: [head] ISETP.GE P0, R3, R7
    // 2: @P0 BRA -> exit_block (index 10)
    // 3: IMAD.WIDE R18, R3, R6, R8
    // 4: LDG R22, [R18] (write_sb=0)
    // 5: NOP (wait_mask=1)          <-- removable! merges into FFMA (index 6)
    // 6: FFMA R16, R22, R23, R16
    // 7: IADD3 R3, R3, 1, RZ
    // 8: BRA -> head (index 1)
    // 9: [exit_block] STG [R12], R16
    // 10: EXIT
    let input = vec![
        mov32i(3, 0).with_stall(15),
        // index 1: head
        isetp_u32(0, Compare::Ge, 3, 7).with_stall(15),
        // index 2: @P0 BRA to index 9 => delta = (9 - 2 - 1) * 16 = 96
        bra(96).pred(0, false).with_stall(0),
        // index 3
        imad_wide(18, 3, 6, 8).with_stall(15),
        // index 4
        ldg(22, 18, Width::B32, Scope::Sys)
            .with_write_sb(0)
            .with_stall(15),
        // index 5: wait-NOP
        nop().with_wait(1).with_stall(15),
        // index 6: FFMA consumes R22
        ffma(16, 22, 23, 16).with_stall(15),
        // index 7: loop counter increment
        iadd_imm(3, 3, 1).with_stall(15),
        // index 8: BRA back to index 1 => delta = (1 - 8 - 1) * 16 = -128
        bra(-128).with_stall(0),
        // index 9: exit_block
        stg(12, 16, Width::B32, Scope::Sys).with_stall(15),
        // index 10
        exit().with_stall(15),
    ];

    let (opt, stats) = optimize_control_codes_with_config(&input, OptConfig::default());
    assert_eq!(stats.nops_removed, 1);
    assert_eq!(opt.len(), 10);
    // Index 5 is now FFMA with wait_mask=1
    assert_eq!(opt[5].decode_control().wait_mask, 1);
    // Index 1 (ISETP) must stall 12 cycles before @P0 BRA at index 2 on SM70!
    assert_eq!(opt[1].decode_control().stall, 12);

    // Disassemble with nvdisasm -b SM70 and verify relocated branch targets!
    // New layout:
    // 0x00: MOV R3, 0x0
    // 0x10: ISETP.GE.U32.AND P0, ...
    // 0x20: @P0 BRA 0x80   (index 8 = STG!)
    // 0x30: IMAD.WIDE R18, ...
    // 0x40: LDG.E.SYS R22, [R18]
    // 0x50: FFMA R16, R22, R23, R16
    // 0x60: IADD3 R3, R3, 0x1, RZ
    // 0x70: BRA 0x10       (index 1 = ISETP!)
    // 0x80: STG.E.SYS [R12], R16
    // 0x90: EXIT
    let raw: Vec<u8> = opt.iter().flat_map(|i| i.bytes()).collect();
    if let Some(asm) = disassemble("nvdisasm", &["-b", "SM70"], "bra-reloc", &raw) {
        assert!(asm.contains("@P0 BRA 0x80"), "expected @P0 BRA 0x80:\n{asm}");
        assert!(asm.contains("BRA 0x10"), "expected BRA 0x10:\n{asm}");
    }
}

#[test]
fn wait_nop_respects_branch_targets_and_barriers() {
    // 0: LDG R4, [R6] (write_sb=0)
    // 1: NOP (wait_mask=1) <-- branch target of index 4! Must NOT be deleted!
    // 2: BAR.SYNC 0
    // 3: FFMA R4, R4, R5, R4
    // 4: @P0 BRA -> index 1 (delta = (1 - 4 - 1)*16 = -64)
    // 5: EXIT
    let input = vec![
        ldg(4, 6, Width::B32, Scope::Gpu)
            .with_write_sb(0)
            .with_stall(15),
        nop().with_wait(1).with_stall(15),
        bar_sync().with_stall(15),
        ffma(4, 4, 5, 4).with_stall(15),
        bra(-64).pred(0, false).with_stall(0),
        exit().with_stall(15),
    ];

    let (opt, stats) = optimize_control_codes_with_config(&input, OptConfig::default());
    assert_eq!(stats.nops_removed, 0, "branch-target NOP must not be removed");
    assert_eq!(opt.len(), input.len());

    // Now test a wait-NOP before BAR.SYNC that is NOT a branch target:
    // Its wait_mask should merge onto BAR.SYNC (not cross the barrier!).
    let input2 = vec![
        ldg(4, 6, Width::B32, Scope::Gpu)
            .with_write_sb(0)
            .with_stall(15),
        nop().with_wait(1).with_stall(15),
        bar_sync().with_stall(15),
        ffma(4, 4, 5, 4).with_stall(15),
        exit().with_stall(15),
    ];
    let (opt2, stats2) = optimize_control_codes_with_config(&input2, OptConfig::default());
    assert_eq!(stats2.nops_removed, 1);
    assert_eq!(opt2[1].decode_control().wait_mask, 1); // BAR.SYNC carries wait_mask=1
    assert_eq!(opt2[2].decode_control().wait_mask, 0); // FFMA after barrier does not
}

#[test]
fn operand_reuse_cache_and_special_mark_preservation() {
    let input = vec![
        // R2 (slot A) and R3 (slot B) reused by instr 1; R10 is defined so NOT reused.
        ffma(10, 2, 3, 4).with_stall(15),
        ffma(11, 2, 3, 5).with_stall(15),
        // Instr 2 overwrites R2, so even though instr 3 uses R2 in slot A,
        // instr 2 must NOT mark R2 as .reuse!
        ffma(2, 2, 6, 7).with_stall(15),
        ffma(12, 2, 6, 8).with_stall(15),
        // SpecialMark must never be overwritten by reuse pass.
        ffma(13, 6, 7, 8).with_mark(SpecialMark::Tile).with_stall(15),
        ffma(14, 6, 7, 9).with_stall(15),
        exit().with_stall(15),
    ];

    let (opt, stats) = optimize_control_codes_with_config(&input, OptConfig::default());
    assert!(stats.reuse_bits_set >= 3);

    // Instr 0 reuses slot A (R2) and slot B (R3) -> mask 0b011
    assert_eq!(opt[0].decode_control().reuse_or_mark, ReuseOrMark::Reuse(0b011));
    // Instr 1 reuses slot A (R2) -> mask 0b001
    assert_eq!(opt[1].decode_control().reuse_or_mark, ReuseOrMark::Reuse(0b001));
    // Instr 2 writes R2, so slot A must NOT be set; slot B (R6) IS reused -> mask 0b010
    assert_eq!(opt[2].decode_control().reuse_or_mark, ReuseOrMark::Reuse(0b010));
    // Instr 4 had SpecialMark::Tile -> preserved!
    assert_eq!(
        opt[4].decode_control().reuse_or_mark,
        ReuseOrMark::Mark(SpecialMark::Tile)
    );

    // V100 and nvdisasm 12.6 confirm raw bit 109 selects reuse. Check bits 125..=127 == 0 on all reuse-annotated instructions.
    for &idx in &[0, 1, 2] {
        assert_eq!((opt[idx].hi >> 45) & 1, 1, "nonzero reuse disables yield");
        assert_eq!(opt[idx].hi >> 61, 0, "bits 125..=127 must be 0");
    }

    let raw: Vec<u8> = opt.iter().flat_map(|i| i.bytes()).collect();
    if let Some(asm) = disassemble("nvdisasm", &["-b", "SM70"], "reuse", &raw) {
        assert!(asm.contains("FFMA R10, R2.reuse, R3.reuse, R4"), "unexpected asm:\n{asm}");
        assert!(asm.contains("FFMA R2, R2, R6.reuse, R7"), "unexpected asm:\n{asm}");
    }
}

#[test]
fn optimized_cubin_disassembles_cleanly() {
    let manifest = KernelManifest {
        name: "opt_gemv_smoke".into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("b"),
            KernelParam::ptr("out"),
            KernelParam::u32("n"),
        ],
        reg_count: 16,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 256,
    };
    let raw_code = vec![
        s2r(2, Special::TidX).with_write_sb(0).with_stall(15),
        nop().with_wait(1).with_stall(15),
        mov_cbank(4, 0x160).with_stall(15),
        mov_cbank(5, 0x164).with_stall(15),
        mov32i(6, 4).with_stall(15),
        imad_wide(4, 2, 6, 4).with_stall(15),
        ldg_off(8, 4, Width::B32, Scope::Gpu, 0)
            .with_write_sb(0)
            .with_stall(15),
        nop().with_wait(1).with_stall(15),
        ffma(9, 8, 8, 8).with_stall(15),
        ffma(10, 8, 8, 9).with_stall(15),
        stg_off(4, 10, Width::B32, Scope::Gpu, 0).with_stall(15),
        exit().with_stall(15),
    ];
    let opt = optimize_control_codes(&raw_code);
    let cubin = emit_cubin(&manifest, &opt);

    if let Some(text) = disassemble("cuobjdump", &["-elf", "-sass"], "opt_cubin", &cubin) {
        assert!(text.contains("Function : opt_gemv_smoke"), "{text}");
        assert!(text.contains("FFMA R9, R8.reuse, R8.reuse, R8"), "{text}");
        assert!(text.contains("EXIT"), "{text}");
    }
}
