//! SM70 (Volta) static SASS control-code optimizer.
//!
//! Performs basic-block-scoped Def-Use analysis on 128-bit SM70 instruction
//! streams to:
//! 1. Merge standalone wait-`NOP` `wait_mask` bits into the first subsequent
//!    dependent consumer (or barrier/block boundary) and relocate `BRA`
//!    relative byte displacements accurately.
//! 2. Reduce conservative `stall=15` counts to SM70 pipeline-accurate minimum
//!    safe stall counts while respecting RAW, WAW, WAR, predicate, and
//!    cross-block live dependencies.
//! 3. Annotate consecutively reused source GPRs within a basic block with SM70
//!    operand reuse cache bits (`ReuseOrMark::Reuse(mask)`, `raw bit 109 set for nonzero masks`,
//!    bits 125..=127 == 0).

use crate::isa::{Instruction, RZ};
use voltasass_core::ReuseOrMark;

/// Configuration for [`optimize_control_codes_with_config`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptConfig {
    /// Reduce conservative stall counts using SM70 pipeline latency analysis.
    pub optimize_stalls: bool,
    /// Merge `wait_mask` from standalone wait-`NOP`s into the first subsequent
    /// dependent consumer (or safe boundary) and remove the redundant `NOP`,
    /// relocating all `BRA` byte displacements accurately.
    pub merge_wait_nops: bool,
    /// Annotate consecutively reused source GPRs with SM70 operand reuse cache
    /// bits (`ReuseOrMark::Reuse(mask)`, `raw bit 109 set for nonzero masks`, bit 125 == 0).
    pub enable_reuse_cache: bool,
    /// Minimum stall cycles for independent instructions (clamped to `1..=15`).
    pub min_independent_stall: u8,
    /// Extra safety margin cycles added to fixed-latency stalls.
    pub latency_margin: u8,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            optimize_stalls: true,
            merge_wait_nops: true,
            enable_reuse_cache: true,
            min_independent_stall: 1,
            latency_margin: 0,
        }
    }
}

/// Summary statistics from an optimization pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptStats {
    pub original_instructions: usize,
    pub optimized_instructions: usize,
    pub nops_removed: usize,
    pub total_stalls_before: usize,
    pub total_stalls_after: usize,
    pub reuse_bits_set: usize,
    pub basic_blocks: usize,
}

/// Optimize SM70 control codes with default settings.
pub fn optimize_control_codes(code: &[Instruction]) -> Vec<Instruction> {
    optimize_control_codes_with_config(code, OptConfig::default()).0
}

/// Optimize SM70 control codes with explicit configuration and return stats.
pub fn optimize_control_codes_with_config(
    code: &[Instruction],
    cfg: OptConfig,
) -> (Vec<Instruction>, OptStats) {
    let total_stalls_before: usize = code
        .iter()
        .map(|i| i.decode_control().stall as usize)
        .sum();
    let mut stats = OptStats {
        original_instructions: code.len(),
        optimized_instructions: code.len(),
        total_stalls_before,
        ..Default::default()
    };
    if code.is_empty() {
        return (Vec::new(), stats);
    }

    let mut out = code.to_vec();

    // Pass 1: Merge standalone wait-NOPs and relocate BRA displacements.
    if cfg.merge_wait_nops {
        let (merged, removed) = merge_wait_nops_pass(&out);
        out = merged;
        stats.nops_removed = removed;
        stats.optimized_instructions = out.len();
    }

    let infos: Vec<InstrInfo> = out.iter().copied().map(decode_instr).collect();
    let blocks = compute_basic_blocks(&infos);
    stats.basic_blocks = blocks.len();

    // Pass 2: SM70 pipeline-latency stall reduction.
    if cfg.optimize_stalls {
        optimize_stalls_pass(&mut out, &infos, &blocks, cfg);
    }

    // Pass 3: SM70 operand reuse cache assignment.
    if cfg.enable_reuse_cache {
        stats.reuse_bits_set = assign_reuse_pass(&mut out, &infos, &blocks);
    }

    stats.total_stalls_after = out
        .iter()
        .map(|i| i.decode_control().stall as usize)
        .sum();
    (out, stats)
}

#[derive(Clone, Debug, Default)]
struct InstrInfo {
    defs_gpr: Vec<u8>,
    /// Operand reuse slots: [slot A (bit 0), slot B (bit 1), slot C (bit 2)].
    reuse_slots: [Option<u8>; 3],
    /// Additional GPR uses (e.g. 64-bit address high reg, wide store data, HMMA).
    extra_uses_gpr: Vec<u8>,
    defs_pred: u8,
    uses_pred: u8,
    pred_reg: u8,
    latency: u8,
    is_nop: bool,
    is_bra: bool,
    bra_delta: Option<i64>,
    is_exit: bool,
    is_barrier: bool,
    is_mem: bool,
    is_store: bool,
    is_var_latency: bool,
    is_unknown: bool,
    can_reuse: bool,
}

impl InstrInfo {
    fn all_uses_gpr(&self) -> impl Iterator<Item = u8> + '_ {
        self.reuse_slots
            .into_iter()
            .flatten()
            .chain(self.extra_uses_gpr.iter().copied())
            .filter(|&r| r != RZ)
    }

    fn defines_gpr(&self, r: u8) -> bool {
        r != RZ && self.defs_gpr.contains(&r)
    }

    fn uses_gpr(&self, r: u8) -> bool {
        r != RZ && self.all_uses_gpr().any(|u| u == r)
    }

    fn is_block_terminator(&self) -> bool {
        self.is_bra || self.is_exit || self.is_barrier || self.is_unknown
    }
}

fn push_reg(v: &mut Vec<u8>, r: u8) {
    if r != RZ && !v.contains(&r) {
        v.push(r);
    }
}

fn push_reg_range(v: &mut Vec<u8>, base: u8, count: u8) {
    if base == RZ {
        return;
    }
    for k in 0..count {
        if let Some(r) = base.checked_add(k) {
            push_reg(v, r);
        }
    }
}

fn mem_width_regs(hi: u64) -> u8 {
    match (hi >> 9) & 0x7 {
        5 => 2,
        6 => 4,
        _ => 1,
    }
}

fn decode_bra_delta(ins: Instruction) -> i64 {
    let lo_bits = (ins.lo >> 32) as u32 as u64;
    let hi_bits = ins.hi & 0x3ffff;
    let raw50 = (hi_bits << 32) | lo_bits;
    ((raw50 << 14) as i64) >> 14
}

fn rewrite_bra_delta(mut ins: Instruction, delta: i64) -> Instruction {
    assert!(delta % 16 == 0 && (-(1i64 << 49)..(1i64 << 49)).contains(&delta));
    ins.lo = (ins.lo & 0x0000_0000_ffff_ffff) | ((delta as u32 as u64) << 32);
    ins.hi = (ins.hi & !0x3ffff) | (((delta >> 32) as u64) & 0x3ffff);
    ins
}

fn decode_instr(ins: Instruction) -> InstrInfo {
    let op = (ins.lo & 0xfff) as u16;
    let pred_reg = ((ins.lo >> 12) & 0x7) as u8;
    let rd = ((ins.lo >> 16) & 0xff) as u8;
    let ra = ((ins.lo >> 24) & 0xff) as u8;
    let rb = ((ins.lo >> 32) & 0xff) as u8;
    let rc = (ins.hi & 0xff) as u8;

    let mut info = InstrInfo {
        pred_reg,
        uses_pred: if pred_reg < 7 { 1 << pred_reg } else { 0 },
        latency: 4,
        ..Default::default()
    };

    match op {
        // NOP
        0x918 => {
            info.is_nop = true;
            info.latency = 1;
        }
        // EXIT
        0x94d => {
            info.is_exit = true;
            info.latency = 5;
        }
        // BRA
        0x947 => {
            info.is_bra = true;
            info.bra_delta = Some(decode_bra_delta(ins));
            info.latency = 0;
        }
        // BAR.SYNC
        0xb1d => {
            info.is_barrier = true;
            info.latency = 5;
        }
        // S2R
        0x919 => {
            push_reg(&mut info.defs_gpr, rd);
            info.is_var_latency = true;
            info.latency = 2;
        }
        // MOV reg
        0x202 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [None, Some(rb), None];
            info.latency = 6;
            info.can_reuse = true;
        }
        // MOV cbank / MOV32I (Volta constant/imm path needs 6 cycles to ALU/IMAD)
        0xa02 | 0x802 => {
            push_reg(&mut info.defs_gpr, rd);
            info.latency = 6;
        }
        // IADD3 reg
        0x210 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // IADD3 imm
        0x810 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), None, Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // IMAD reg
        0x224 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 5;
            info.can_reuse = true;
        }
        // IMAD imm / IMAD.IADD
        0x824 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), None, Some(rc)];
            info.latency = 5;
            info.can_reuse = true;
        }
        // IMAD.WIDE
        0x225 => {
            push_reg_range(&mut info.defs_gpr, rd, 2);
            info.reuse_slots = [Some(ra), Some(rb), None];
            push_reg_range(&mut info.extra_uses_gpr, rc, 2);
            info.latency = 5;
            info.can_reuse = true;
        }
        // SHF.R.HI reg
        0x219 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // SHF.R.HI imm
        0x819 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), None, Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // LEA
        0x211 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), None];
            info.latency = 4;
            info.can_reuse = true;
        }
        // LOP3
        0x212 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // PRMT reg
        0x216 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // PRMT imm
        0x816 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), None, Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // SEL
        0x207 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), None];
            let p = ((ins.hi >> 23) & 0x7) as u8;
            if p < 7 {
                info.uses_pred |= 1 << p;
            }
            info.latency = 4;
            info.can_reuse = true;
        }
        // ISETP
        0x20c => {
            let p0 = ((ins.hi >> 17) & 0x7) as u8;
            let p1 = ((ins.hi >> 20) & 0x7) as u8;
            if p0 < 7 {
                info.defs_pred |= 1 << p0;
            }
            if p1 < 7 {
                info.defs_pred |= 1 << p1;
            }
            let ps = ((ins.hi >> 23) & 0x7) as u8;
            if ps < 7 {
                info.uses_pred |= 1 << ps;
            }
            info.reuse_slots = [Some(ra), Some(rb), None];
            info.latency = 6;
            info.can_reuse = true;
        }
        // FADD / FSUB / FMUL / FMNMX / HADD2 / HMUL2
        0x221 | 0x220 | 0x209 | 0x230 | 0x232 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), None];
            if op == 0x209 {
                let p = ((ins.hi >> 23) & 0x7) as u8;
                if p < 7 {
                    info.uses_pred |= 1 << p;
                }
            }
            info.latency = 4;
            info.can_reuse = true;
        }
        // FFMA / HFMA2
        0x223 | 0x231 => {
            push_reg(&mut info.defs_gpr, rd);
            info.reuse_slots = [Some(ra), Some(rb), Some(rc)];
            info.latency = 4;
            info.can_reuse = true;
        }
        // I2F
        0x306 => {
            push_reg(&mut info.defs_gpr, rd);
            push_reg(&mut info.extra_uses_gpr, rb);
            info.latency = 6;
        }
        // MUFU
        0x308 => {
            push_reg(&mut info.defs_gpr, rd);
            push_reg(&mut info.extra_uses_gpr, rb);
            info.is_var_latency = true;
            info.latency = 2;
        }
        // SHFL.BFLY
        0xf89 => {
            push_reg(&mut info.defs_gpr, rd);
            push_reg(&mut info.extra_uses_gpr, ra);
            info.is_var_latency = true;
            info.latency = 2;
        }
        // HMMA.884
        0x236 => {
            push_reg_range(&mut info.defs_gpr, rd, 4);
            push_reg_range(&mut info.extra_uses_gpr, ra, 2);
            push_reg_range(&mut info.extra_uses_gpr, rb, 2);
            push_reg_range(&mut info.extra_uses_gpr, rc, 4);
            info.latency = 8;
        }
        // LDG.E
        0x381 => {
            let nregs = mem_width_regs(ins.hi);
            push_reg_range(&mut info.defs_gpr, rd, nregs);
            push_reg_range(&mut info.extra_uses_gpr, ra, 2);
            info.is_var_latency = true;
            info.is_mem = true;
            info.latency = 2;
        }
        // STG.E
        0x386 => {
            let nregs = mem_width_regs(ins.hi);
            push_reg_range(&mut info.extra_uses_gpr, ra, 2);
            push_reg_range(&mut info.extra_uses_gpr, rb, nregs);
            info.is_store = true;
            info.is_mem = true;
            info.latency = 2;
        }
        // LDS
        0x984 => {
            let nregs = mem_width_regs(ins.hi);
            push_reg_range(&mut info.defs_gpr, rd, nregs);
            push_reg(&mut info.extra_uses_gpr, ra);
            info.is_var_latency = true;
            info.is_mem = true;
            info.latency = 2;
        }
        // STS
        0x388 => {
            let nregs = mem_width_regs(ins.hi);
            push_reg(&mut info.extra_uses_gpr, ra);
            push_reg_range(&mut info.extra_uses_gpr, rb, nregs);
            info.is_store = true;
            info.is_mem = true;
            info.latency = 2;
        }
        // Unknown opcode: conservatively preserve stall and block boundary.
        _ => {
            info.is_unknown = true;
            info.latency = 15;
        }
    }

    info
}

/// Find branch target instruction indices and partition `infos` into
/// non-overlapping half-open basic blocks `[start, end)`.
fn compute_basic_blocks(infos: &[InstrInfo]) -> Vec<(usize, usize)> {
    let n = infos.len();
    if n == 0 {
        return Vec::new();
    }
    let mut is_leader = vec![false; n];
    is_leader[0] = true;

    for (i, info) in infos.iter().enumerate() {
        if let Some(delta) = info.bra_delta {
            let target = (i as i64) + 1 + (delta / 16);
            if target >= 0 && (target as usize) < n {
                is_leader[target as usize] = true;
            }
        }
        if info.is_block_terminator() && i + 1 < n {
            is_leader[i + 1] = true;
        }
    }

    let mut blocks = Vec::new();
    let mut start = 0;
    for i in 1..n {
        if is_leader[i] {
            blocks.push((start, i));
            start = i;
        }
    }
    blocks.push((start, n));
    blocks
}

fn merge_wait_nops_pass(code: &[Instruction]) -> (Vec<Instruction>, usize) {
    let n = code.len();
    let infos: Vec<InstrInfo> = code.iter().copied().map(decode_instr).collect();

    // Record exact branch targets before any deletion.
    let mut is_branch_target = vec![false; n + 1];
    let mut bra_targets: Vec<Option<usize>> = vec![None; n];
    for (i, info) in infos.iter().enumerate() {
        if let Some(delta) = info.bra_delta {
            let target = (i as i64) + 1 + (delta / 16);
            if target >= 0 && (target as usize) <= n {
                let t = target as usize;
                bra_targets[i] = Some(t);
                is_branch_target[t] = true;
            }
        }
    }

    let blocks = compute_basic_blocks(&infos);
    let mut work = code.to_vec();
    let mut deleted = vec![false; n];

    for &(bb_start, bb_end) in &blocks {
        // Track registers associated with each scoreboard (0..6) within this block.
        // None means scoreboard state is unknown (e.g. set in a prior block).
        let mut sb_regs: [Option<Vec<u8>>; 6] = Default::default();

        let mut previous_kept = None;
        for i in bb_start..bb_end {
            let ctrl = work[i].decode_control();
            let info = &infos[i];

            // Record scoreboard producers.
            if ctrl.write_sb < 6 {
                let sb = ctrl.write_sb as usize;
                if info.defs_gpr.is_empty() {
                    sb_regs[sb] = None;
                } else {
                    sb_regs[sb] = Some(info.defs_gpr.clone());
                }
            }
            if ctrl.read_sb < 6 {
                let sb = ctrl.read_sb as usize;
                let uses: Vec<u8> = info.all_uses_gpr().collect();
                if uses.is_empty() {
                    sb_regs[sb] = None;
                } else {
                    sb_regs[sb] = Some(uses);
                }
            }

            // Candidate wait-NOP: unpredicated NOP, not a branch target,
            // no write/read scoreboard, non-zero wait_mask, no special mark.
            let is_removable_wait_nop = info.is_nop
                && info.pred_reg == 7
                && !is_branch_target[i]
                && previous_kept.is_some()
                && ctrl.write_sb == 7
                && ctrl.read_sb == 7
                && ctrl.wait_mask != 0
                && ctrl.reuse_or_mark == ReuseOrMark::Reuse(0);

            if !is_removable_wait_nop || i + 1 >= bb_end {
                previous_kept = Some(i);
                // If we keep a wait, clear tracked regs for waited scoreboards.
                if ctrl.wait_mask != 0 {
                    for sb in 0..6 {
                        if (ctrl.wait_mask & (1 << sb)) != 0 {
                            sb_regs[sb] = None;
                        }
                    }
                }
                continue;
            }

            let wait_mask = ctrl.wait_mask;

            // Find the earliest instruction j in (i+1)..bb_end that must carry wait_mask.
            let mut target_j = None;
            for j in (i + 1)..bb_end {
                let j_info = &infos[j];
                let j_ctrl = work[j].decode_control();

                let mut must_stop = j_info.is_block_terminator() || j == bb_end - 1;

                for sb in 0..6 {
                    if (wait_mask & (1 << sb)) == 0 {
                        continue;
                    }
                    // Scoreboard reuse conflict?
                    if j_ctrl.write_sb == sb as u8 || j_ctrl.read_sb == sb as u8 {
                        must_stop = true;
                        break;
                    }
                    // Register dependency (RAW, WAR, WAW) or unknown producer?
                    match &sb_regs[sb] {
                        None => {
                            must_stop = true;
                            break;
                        }
                        Some(regs) => {
                            if regs.iter().any(|&r| j_info.uses_gpr(r) || j_info.defines_gpr(r)) {
                                must_stop = true;
                                break;
                            }
                        }
                    }
                }

                if must_stop {
                    target_j = Some(j);
                    break;
                }
            }

            if let Some(j) = target_j {
                // Preserve spacing for unrelated producers. After 15 cycles all
                // fixed-latency results from this or earlier instructions are ready.
                let prev = previous_kept.unwrap();
                let delay = (work[prev].decode_control().stall + ctrl.stall).min(15);
                work[prev] = work[prev].with_stall(delay);
                work[j] = work[j].with_wait(work[j].decode_control().wait_mask | wait_mask);
                deleted[i] = true;
            }
        }
    }

    // Compact instructions and build old->new index map (including sentinel n).
    let mut old_to_new = vec![0usize; n + 1];
    let mut compacted = Vec::with_capacity(n);
    let mut removed = 0usize;
    for i in 0..n {
        old_to_new[i] = compacted.len();
        if deleted[i] {
            removed += 1;
        } else {
            compacted.push((i, work[i]));
        }
    }
    old_to_new[n] = compacted.len();

    // Relocate all BRA byte displacements accurately.
    let result: Vec<Instruction> = compacted
        .into_iter()
        .enumerate()
        .map(|(new_i, (old_i, ins))| {
            if let Some(old_target) = bra_targets[old_i] {
                let new_target = old_to_new[old_target];
                let new_delta = (new_target as i64 - new_i as i64 - 1) * 16;
                rewrite_bra_delta(ins, new_delta)
            } else {
                ins
            }
        })
        .collect();

    (result, removed)
}

fn optimize_stalls_pass(
    code: &mut [Instruction],
    infos: &[InstrInfo],
    blocks: &[(usize, usize)],
    cfg: OptConfig,
) {
    let min_indep = cfg.min_independent_stall.clamp(1, 15);

    for &(bb_start, bb_end) in blocks {
        // An opaque consumer may read any earlier result in this block.
        if infos[bb_end - 1].is_unknown {
            continue;
        }
        let mut gpr_ready = [0usize; 256];
        let mut gpr_mem_ready = [0usize; 256];
        let mut pred_ready = [0usize; 7];
        let mut pred_long_ready = [0usize; 7];
        let mut store_read_until = [0usize; 256];

        let mut issue_cycles = vec![0usize; bb_end - bb_start];
        let mut cur_cycle = 0usize;

        for idx in bb_start..bb_end {
            let local = idx - bb_start;
            let info = &infos[idx];
            let ctrl = code[idx].decode_control();

            if idx > bb_start {
                let prev_idx = idx - 1;
                let prev_info = &infos[prev_idx];
                let prev_ctrl = code[prev_idx].decode_control();
                let prev_cycle = issue_cycles[local - 1];

                if prev_info.is_unknown {
                    cur_cycle = prev_cycle + prev_ctrl.stall as usize;
                } else {
                    let mut req_cycle = prev_cycle + min_indep as usize;

                    // RAW on GPRs
                    let needs_mem_lat = info.is_mem || info.is_var_latency;
                    for r in info.all_uses_gpr() {
                        let ready = if needs_mem_lat {
                            gpr_mem_ready[r as usize]
                        } else {
                            gpr_ready[r as usize]
                        };
                        if ready > req_cycle {
                            req_cycle = ready;
                        }
                    }

                    // WAW on GPRs and WAR against un-scoreboarded stores
                    for &r in &info.defs_gpr {
                        if gpr_ready[r as usize] > req_cycle {
                            req_cycle = gpr_ready[r as usize];
                        }
                        if store_read_until[r as usize] > req_cycle {
                            req_cycle = store_read_until[r as usize];
                        }
                    }

                    // RAW on predicates (SM70 memory and control flow need 12 cycles; ALU/SEL needs 6)
                    let long_pred_latency = info.is_bra || info.is_exit || info.is_mem;
                    for p in 0..7u8 {
                        if (info.uses_pred & (1 << p)) != 0 {
                            let pready = if long_pred_latency {
                                pred_long_ready[p as usize]
                            } else {
                                pred_ready[p as usize]
                            };
                            if pready > req_cycle {
                                req_cycle = pready;
                            }
                        }
                    }

                    // Un-scoreboarded variable-latency producer: preserve original stall.
                    let stall = if prev_info.is_var_latency && prev_ctrl.write_sb == 7 {
                        prev_ctrl.stall
                    } else if prev_info.is_barrier || prev_info.is_exit {
                        5
                    } else {
                        let raw_stall = req_cycle.saturating_sub(prev_cycle);
                        let min_s = min_indep as usize;
                        let with_margin = if raw_stall > min_s {
                            raw_stall + cfg.latency_margin as usize
                        } else {
                            min_s
                        };
                        with_margin.min(15) as u8
                    };

                    code[prev_idx] = code[prev_idx].with_stall(stall);
                    cur_cycle = prev_cycle + stall as usize;
                }
            }

            issue_cycles[local] = cur_cycle;

            // Update readiness tables for instruction `idx`.
            if info.is_var_latency {
                if ctrl.write_sb < 7 {
                    // Guarded by explicit scoreboard; clear fixed-latency pending state.
                    for &r in &info.defs_gpr {
                        gpr_ready[r as usize] = cur_cycle + 1;
                        gpr_mem_ready[r as usize] = cur_cycle + 1;
                    }
                } else {
                    for &r in &info.defs_gpr {
                        gpr_ready[r as usize] = cur_cycle + 15;
                        gpr_mem_ready[r as usize] = cur_cycle + 15;
                    }
                }
            } else if !info.is_unknown {
                let lat = info.latency as usize;
                let mem_lat = (info.latency.max(8)) as usize;
                for &r in &info.defs_gpr {
                    gpr_ready[r as usize] = cur_cycle + lat;
                    gpr_mem_ready[r as usize] = cur_cycle + mem_lat;
                }
                for p in 0..7u8 {
                    if (info.defs_pred & (1 << p)) != 0 {
                        pred_ready[p as usize] = cur_cycle + lat;
                        pred_long_ready[p as usize] = cur_cycle + 12;
                    }
                }
            }

            if info.is_store && ctrl.read_sb == 7 {
                for r in info.all_uses_gpr() {
                    store_read_until[r as usize] = cur_cycle + 6;
                }
            }
        }

        // Handle block-exit stall safely so cross-block live values mature.
        let last = bb_end - 1;
        let last_info = &infos[last];
        let last_ctrl = code[last].decode_control();
        let last_cycle = issue_cycles[bb_end - bb_start - 1];

        if last_info.is_unknown {
            continue;
        } else if last_info.is_exit || last_info.is_barrier {
            code[last] = code[last].with_stall(5);
        } else {
            let max_pending = gpr_mem_ready
                .iter()
                .chain(pred_long_ready.iter())
                .chain(store_read_until.iter())
                .copied()
                .max()
                .unwrap_or(0);

            if last_info.is_bra {
                // Keep BRA stall == 0 if already 0 (standard SM70 convention),
                // and push any remaining maturity cycles onto `last - 1` if needed.
                let bra_stall = if last_ctrl.stall == 0 {
                    0
                } else {
                    min_indep
                };
                if max_pending > last_cycle + bra_stall as usize && last > bb_start {
                    let prev_idx = last - 1;
                    if !infos[prev_idx].is_unknown {
                        let extra = max_pending - (last_cycle + bra_stall as usize);
                        let cur_prev = code[prev_idx].decode_control().stall as usize;
                        let new_prev = (cur_prev + extra + cfg.latency_margin as usize).min(15) as u8;
                        code[prev_idx] = code[prev_idx].with_stall(new_prev);
                    }
                }
                code[last] = code[last].with_stall(bra_stall);
            } else {
                // Fall-through block end (e.g. before a branch target): ensure
                // all writes mature before entering the next block.
                let needed = max_pending.saturating_sub(last_cycle);
                let stall = if last_info.is_var_latency && last_ctrl.write_sb == 7 {
                    last_ctrl.stall
                } else {
                    let s = needed.max(min_indep as usize);
                    let with_margin = if s > min_indep as usize {
                        s + cfg.latency_margin as usize
                    } else {
                        s
                    };
                    with_margin.min(15) as u8
                };
                code[last] = code[last].with_stall(stall);
            }
        }
    }
}

fn assign_reuse_pass(
    code: &mut [Instruction],
    infos: &[InstrInfo],
    blocks: &[(usize, usize)],
) -> usize {
    let mut total_bits = 0usize;

    for &(bb_start, bb_end) in blocks {
        if bb_end - bb_start < 2 {
            continue;
        }
        for i in bb_start..(bb_end - 1) {
            let cur = &infos[i];
            let next = &infos[i + 1];

            if !cur.can_reuse || !next.can_reuse {
                continue;
            }
            if cur.pred_reg != 7 || next.pred_reg != 7 {
                continue;
            }
            let ctrl = code[i].decode_control();
            if !matches!(ctrl.reuse_or_mark, ReuseOrMark::Reuse(_)) {
                continue;
            }
            if ctrl.write_sb != 7 || ctrl.read_sb != 7 {
                continue;
            }

            let mut mask = 0u8;
            for slot in 0..3 {
                if let (Some(r1), Some(r2)) = (cur.reuse_slots[slot], next.reuse_slots[slot]) {
                    if r1 != RZ && r1 == r2 && !cur.defines_gpr(r1) {
                        mask |= 1 << slot;
                    }
                }
            }

            if mask != 0 {
                debug_assert!(mask <= 7);
                code[i] = code[i].with_reuse(mask);
                total_bits += mask.count_ones() as usize;
            }
        }
    }

    total_bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::*;

    #[test]
    fn scoreboard_setters_reject_reserved_index() {
        assert!(std::panic::catch_unwind(|| nop().with_write_sb(6)).is_err());
        assert!(std::panic::catch_unwind(|| nop().with_read_sb(6)).is_err());
    }

    #[test]
    fn opaque_consumer_preserves_incoming_delays() {
        let mut wide = imad_wide(4, 2, 6, RZ);
        wide.lo = (wide.lo & !0xfff) | 0x825;
        let input = [mov32i(2, 1).with_stall(12), nop().with_stall(7), wide];
        assert_eq!(optimize_control_codes(&input), input);
    }

    #[test]
    fn wait_fusion_preserves_spacing_and_raw_recipient_bits() {
        let mut consumer = fadd(12, 8, 8);
        consumer.hi |= 1 << 45;
        let input = [
            ldg(8, 2, Width::B32, Scope::Gpu).with_write_sb(0),
            mov32i(10, 1).with_stall(1),
            nop().with_wait(1).with_stall(12),
            fadd(11, 10, 10),
            consumer,
        ];
        let (out, _) = optimize_control_codes_with_config(&input, OptConfig {
            optimize_stalls: false, enable_reuse_cache: false, ..OptConfig::default()
        });
        assert_eq!(out[1].decode_control().stall, 13);
        assert_eq!(out[3], consumer.with_wait(1));
    }

    #[test]
    fn predicate_to_memory_needs_twelve_cycles() {
        for mem in [ldg(8, 2, Width::B32, Scope::Gpu), stg(2, 8, Width::B32, Scope::Gpu)] {
            let input = [isetp_u32(0, Compare::Eq, 4, 6).with_stall(15), mem.pred(0, false)];
            assert_eq!(optimize_control_codes(&input)[0].decode_control().stall, 12);
        }
    }
}
