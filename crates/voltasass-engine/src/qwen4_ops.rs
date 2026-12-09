//! Qwen4 single-sequence decode primitives. Kernel arguments are device pointers
//! to contiguous FP32 arrays. Each image carries its exact one-dimensional launch shape.
use crate::native::{butterfly, manifest, Code};
use voltasass_core::{KernelManifest, KernelParam};
use voltasass_kernels_attn::SplitKvD256DevLenRunner;
use voltasass_runtime::{CudaContext, RuntimeError};
use voltasass_toolchain::isa::*;

#[derive(Debug, Clone)]
pub struct Lexicon {
    pub(crate) multipliers: [u64; 3],
    pub(crate) sizes: [u64; 16],
    pub(crate) offsets: [u64; 16],
    pub(crate) eos: u32,
}
impl Default for Lexicon {
    fn default() -> Self {
        let sizes = [
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        let mut end = 0;
        Self {
            multipliers: [23703573157769, 20109073645365, 8052911324071],
            sizes,
            offsets: sizes.map(|size| {
                let start = end;
                end += size;
                start
            }),
            eos: 248044,
        }
    }
}
/// Keep one history per sequence. None represents a masked token.
#[derive(Default, Clone, Copy)]
pub struct TokenHistory([Option<u32>; 2]);
impl Lexicon {
    pub fn rows(&self, history: &mut TokenHistory, token: Option<u32>) -> [u64; 16] {
        let current = token.unwrap_or(self.eos);
        let prev = history.0[0].unwrap_or(self.eos);
        let older = if prev == self.eos {
            self.eos
        } else {
            history.0[1].unwrap_or(self.eos)
        };
        history.0 = [Some(current), Some(prev)];
        let [m0, m1, m2] = self.multipliers;
        let bigram = u64::from(current).wrapping_mul(m0) ^ u64::from(prev).wrapping_mul(m1);
        let trigram = bigram ^ u64::from(older).wrapping_mul(m2);
        std::array::from_fn(|h| {
            self.offsets[h] + (if h < 8 { bigram } else { trigram }) % self.sizes[h]
        })
    }
}

// These templates come exclusively from the in-tree SM70 emitter (ELF64).
fn instructions(image: &[u8]) -> Vec<Instruction> {
    let word = |at| u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
    let half = |at| u16::from_le_bytes(image[at..at + 2].try_into().unwrap()) as usize;
    let section = (0..half(60))
        .map(|i| word(40) as usize + i * half(58))
        .find(|&at| word(at + 8) & 4 != 0)
        .expect("executable SM70 section");
    let start = word(section + 24) as usize;
    (start..start + word(section + 32) as usize)
        .step_by(16)
        .map(|at| Instruction {
            lo: word(at),
            hi: word(at + 8),
        })
        .collect()
}

pub(crate) fn multivec_image(
    (mut manifest, image): (KernelManifest, Vec<u8>),
    hc_up: bool,
) -> (KernelManifest, Vec<u8>) {
    let mut code = instructions(&image);
    // The HC input pitch is 260 FP32 values and every row is float4 aligned.
    // Its matrix still has exactly two full G128 groups. Select the aligned
    // path while retaining the original logical pitch and packed weight pitch.
    if hc_up {
        let test = isetp_u32(0, Compare::Ne, 20, 21);
        let mut matches = code
            .iter_mut()
            .filter(|i| i.lo == test.lo && (i.hi ^ test.hi) & ((1 << 41) - 1) == 0);
        let inst = matches.next().expect("multivector tail predicate");
        inst.lo = isetp_u32(0, Compare::Ne, 21, 21).lo;
        assert!(matches.next().is_none());
        manifest.name.push_str("_hc_up");
    }
    // The epilogue increments the output address between candidate stores.
    // Wait until the store has consumed that address before overwriting it.
    for i in 0..code.len() - 1 {
        if code[i].lo & 0xfff == 0x386 {
            code[i] = code[i].with_read_sb(5);
            let next = code[i + 1];
            code[i + 1] = next.with_wait(next.decode_control().wait_mask | 32);
        }
    }
    let cubin = voltasass_toolchain::cubin::emit_cubin(&manifest, &code);
    (manifest, cubin)
}
// The indexed expert builders use an SM70 instruction template with a constant-bank
// parameter prologue. Insert candidate addressing after that prologue, preserving
// the original relative control flow and the expert slot in grid.y.
pub(crate) fn candidate_grid(
    (mut manifest, image): (KernelManifest, Vec<u8>),
    regs: &[u8],
    pitches: &[(u8, u32)],
) -> (KernelManifest, Vec<u8>) {
    let mut body = instructions(&image);
    let mut prefix = Code(vec![]);
    prefix.params(&manifest, regs);
    let operands = (1u64 << 41) - 1;
    let at = body
        .windows(prefix.0.len())
        .position(|window| {
            window
                .iter()
                .zip(&prefix.0)
                .all(|(a, b)| a.lo == b.lo && (a.hi ^ b.hi) & operands == 0)
        })
        .expect("K32/router parameter prologue")
        + prefix.0.len();
    let mut offset = Code(vec![]);
    offset.result(s2r(0, Special::CtaidZ));
    for &(reg, words) in pitches {
        offset.op(mov32i(1, words * 4));
        offset.op(imad_wide(reg, 0, 1, reg));
    }
    body.splice(at..at, offset.0);
    manifest.name.push_str("_candidates");
    let cubin = voltasass_toolchain::cubin::emit_cubin(&manifest, &body);
    (manifest, cubin)
}

pub struct Kernel {
    pub manifest: KernelManifest,
    pub cubin: Vec<u8>,
    pub blocks: u32,
    pub threads: u32,
}
fn kernel(
    name: &str,
    params: &[&str],
    blocks: u32,
    threads: u32,
    emit: impl FnOnce(&mut Code),
) -> Kernel {
    kernel_with_shared(name, params, blocks, threads, 0, emit)
}

fn kernel_with_shared(
    name: &str,
    params: &[&str],
    blocks: u32,
    threads: u32,
    shared_bytes: u32,
    emit: impl FnOnce(&mut Code),
) -> Kernel {
    kernel_with_resources(name, params, blocks, threads, shared_bytes, 40, emit)
}

fn kernel_with_resources(
    name: &str,
    params: &[&str],
    blocks: u32,
    threads: u32,
    shared_bytes: u32,
    registers: u32,
    emit: impl FnOnce(&mut Code),
) -> Kernel {
    let mut m = manifest(name, params.iter().map(|s| KernelParam::ptr(*s)).collect());
    m.reg_count = registers;
    m.static_shared_bytes = shared_bytes;
    m.named_barriers = u32::from(shared_bytes != 0);
    m.max_threads_per_block = threads;
    let mut c = Code(Vec::new());
    let regs: Vec<_> = (0..params.len()).map(|i| 10 + 2 * i as u8).collect();
    c.params(&m, &regs);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    emit(&mut c);
    let (manifest, cubin) = c.finish(m);
    Kernel {
        manifest,
        cubin,
        blocks,
        threads,
    }
}
fn imm(c: &mut Code, r: u8, f: f32) {
    c.op(mov32i(r, f.to_bits()));
}
fn index(c: &mut Code, d: u8, block: u8, width: u32, lane: u8) {
    c.op(mov32i(2, width));
    c.op(imad(d, block, 2, lane));
}
fn advance(c: &mut Code, p: u8, i: u8, stride: u32) {
    c.op(mov32i(2, stride));
    c.op(imad_wide(p, i, 2, p));
}
fn read(c: &mut Code, r: u8, p: u8, off: i32) {
    c.result(ldg_off(r, p, Width::B32, Scope::Sys, off));
}
fn write(c: &mut Code, p: u8, r: u8, off: i32) {
    c.store(stg_off(p, r, Width::B32, Scope::Sys, off));
}
fn sum(c: &mut Code, r: u8) {
    for delta in [16, 8, 4, 2, 1] {
        c.result(butterfly(37, r, delta));
        c.op(fadd(r, r, 37));
    }
}
fn sigmoid(c: &mut Code, r: u8) {
    imm(c, 9, -std::f32::consts::LOG2_E);
    c.op(fmul(r, r, 9));
    c.result(mufu(r, r, Mufu::Ex2));
    imm(c, 9, 1.);
    c.op(fadd(r, r, 9));
    c.result(mufu(r, r, Mufu::Rcp));
}
fn norm(
    name: &str,
    width: u32,
    heads: u32,
    src_stride: u32,
    weight_stride: u32,
    l2: bool,
    gate: bool,
) -> Kernel {
    let mut args = vec!["input", "output"];
    if !l2 {
        args.push("gamma");
    }
    if gate {
        args.push("gate");
    }
    kernel(name, &args, heads, 32, |c| {
        index(c, 3, 1, src_stride, 0);
        advance(c, 10, 3, 4);
        index(c, 3, 1, width, 0);
        advance(c, 12, 3, 4);
        if gate {
            advance(c, 16, 3, 4);
        }
        if !l2 {
            index(c, 3, 1, weight_stride, 0);
            advance(c, 14, 3, 4);
        }
        c.op(mov(7, RZ));
        for t in 0..width as i32 / 32 {
            read(c, 4, 10, 128 * t);
            c.op(ffma(7, 4, 4, 7));
        }
        sum(c, 7);
        imm(c, 8, if l2 { 1. } else { 1. / width as f32 });
        imm(c, 9, 1e-6);
        c.op(ffma(7, 7, 8, 9));
        c.result(mufu(7, 7, Mufu::Rsq));
        for t in 0..width as i32 / 32 {
            let off = t * 128;
            read(c, 4, 10, off);
            c.op(fmul(4, 4, 7));
            if !l2 {
                read(c, 5, 14, off);
                c.op(fmul(4, 4, 5));
            }
            if gate {
                read(c, 5, 16, off);
                sigmoid(c, 5);
                c.op(fmul(4, 4, 5));
            }
            write(c, 12, 4, off);
        }
    })
}
fn reduce_lanes(c: &mut Code, lanes: u32) {
    let mut delta = lanes / 2;
    while delta != 0 {
        c.0.push(
            butterfly(37, 7, delta as u8)
                .with_read_sb(7)
                .with_write_sb(0)
                .with_stall(1),
        );
        c.0.push(fadd(7, 7, 37).with_wait(1).with_stall(6));
        delta /= 2;
    }
}

// Broadcast the sum in R7 across the CTA. R2, R3 and R37 are scratch.
fn block_sum(c: &mut Code, warps: u32) {
    reduce_lanes(c, 32);
    c.result(s2r(3, Special::LaneId));
    c.op(isetp_u32(0, Compare::Eq, 3, RZ));
    c.op(shf_r_u32_hi_imm(3, RZ, 5, 0));
    index(c, 3, 3, 4, RZ);
    c.store(sts(3, 7, Width::B32, 0).pred(0, false));
    c.op(bar_sync());
    c.op(mov32i(2, warps - 1));
    c.op(lop3(3, 0, 2, RZ, 0xc0));
    index(c, 3, 3, 4, RZ);
    c.result(lds(7, 3, Width::B32, 0));
    reduce_lanes(c, warps);
}

pub(crate) fn mtp_hidden_norm() -> Kernel {
    norm("mtp_hidden_norm", 8192, 1, 8192, 8192, false, false)
}

pub(crate) fn mtp_embed_norm() -> Kernel {
    norm("mtp_embed_norm", 2048, 1, 2048, 2048, false, false)
}

pub fn hc_stream_norm_4x2048() -> Kernel {
    kernel_with_shared(
        "hc_stream_norm_4x2048",
        &["input", "output", "gamma"],
        4,
        256,
        32,
        |c| {
            index(c, 3, 1, 512, 0);
            for p in [10, 12, 14] {
                advance(c, p, 3, 16);
            }
            // Cache both stripes before writing: input and output alias in the PLE path.
            for (sb, dst, ptr, off) in [
                (0, 16, 10, 0),
                (1, 20, 10, 4096),
                (2, 24, 14, 0),
                (3, 28, 14, 4096),
            ] {
                c.0.push(
                    ldg_off(dst, ptr, Width::B128, Scope::Sys, off)
                        .with_write_sb(sb)
                        .with_stall(1),
                );
            }
            c.op(mov(7, RZ));
            for x in 16..24 {
                let wait = match x {
                    16 => 1,
                    20 => 2,
                    _ => 0,
                };
                c.0.push(ffma(7, x, x, 7).with_wait(wait).with_stall(5));
            }
            c.0.push(nop().with_wait(12).with_stall(1));
            block_sum(c, 8);
            imm(c, 8, 1. / 2048.);
            imm(c, 9, 1e-6);
            c.op(ffma(7, 7, 8, 9));
            c.result(mufu(7, 7, Mufu::Rsq));
            for (base, off) in [(16, 0), (20, 4096)] {
                for x in base..base + 4 {
                    c.op(fmul(x, x, 7));
                    c.op(fmul(x, x, x + 8));
                }
                c.store(stg_off(12, base, Width::B128, Scope::Sys, off));
            }
        },
    )
}
/// In-place down projection. Set inject=true for 260 outputs, false for the 256-row final head.
pub fn hc_silu_div4(inject: bool) -> Kernel {
    kernel(
        if inject {
            "hc_down_inject_div4"
        } else {
            "hc_silu_div4"
        },
        &["down"],
        8,
        32,
        |c| {
            index(c, 3, 1, 32, 0);
            advance(c, 10, 3, 4);
            imm(c, 8, 0.25);
            read(c, 4, 10, 0);
            c.op(fmul(4, 4, 8));
            c.op(mov(5, 4));
            sigmoid(c, 5);
            c.op(fmul(4, 4, 5));
            write(c, 10, 4, 0);
            if inject {
                c.op(mov32i(2, 4));
                c.op(isetp_u32(0, Compare::Ge, 3, 2));
                c.op(exit().pred(0, false));
                read(c, 4, 10, 1024);
                c.op(fmul(4, 4, 8));
                write(c, 10, 4, 1024);
            }
        },
    )
}
pub fn hc_read_collapse() -> Kernel {
    kernel(
        "hc_read_collapse",
        &["normalized", "up", "out"],
        16,
        128,
        |c| {
            index(c, 3, 1, 128, 0);
            for p in [10, 12, 14] {
                advance(c, p, 3, 4);
            }
            for stream in 0..4u8 {
                let off = i32::from(stream) * 8192;
                c.0.push(
                    ldg_off(24 + stream, 10, Width::B32, Scope::Sys, off)
                        .with_write_sb(0)
                        .with_stall(1),
                );
                c.0.push(
                    ldg_off(28 + stream, 12, Width::B32, Scope::Sys, off)
                        .with_write_sb(1)
                        .with_stall(1),
                );
            }
            c.0.push(nop().with_wait(3).with_stall(1));
            c.op(mov(7, RZ));
            for stream in 0..4 {
                sigmoid(c, 28 + stream);
                c.op(ffma(7, 24 + stream, 28 + stream, 7));
            }
            imm(c, 8, 0.25);
            c.op(fmul(7, 7, 8));
            write(c, 14, 7, 0);
        },
    )
}
pub fn hc_inject_4x2048() -> Kernel {
    kernel("hc_inject_4x2048", &["state", "j", "y"], 16, 128, |c| {
        index(c, 3, 1, 128, 0);
        advance(c, 10, 3, 4);
        advance(c, 14, 3, 4);
        read(c, 6, 14, 0);
        c.op(fadd(6, 6, 6));
        for s in 0..4 {
            read(c, 4, 10, s * 8192);
            read(c, 5, 12, s * 4);
            sigmoid(c, 5);
            c.op(ffma(4, 5, 6, 4));
            write(c, 10, 4, s * 8192);
        }
    })
}
/// Normalize K and X with hc_stream_norm_4x2048 first. Output is U.
pub fn ple_gate() -> Kernel {
    kernel(
        "ple_gate",
        &["normalized_key", "normalized_query", "v", "u"],
        4,
        32,
        |c| {
            index(c, 3, 1, 2048, 0);
            for p in [10, 12, 16] {
                advance(c, p, 3, 4);
            }
            advance(c, 14, 0, 4);
            c.op(mov(7, RZ));
            for t in 0..64 {
                read(c, 4, 10, t * 128);
                read(c, 5, 12, t * 128);
                c.op(ffma(7, 4, 5, 7));
            }
            sum(c, 7);
            imm(c, 8, 1. / 2048f32.sqrt());
            c.op(fmul(7, 7, 8));
            c.op(mov32i(2, 0x7fffffff));
            c.op(lop3(4, 7, 2, RZ, 0xc0));
            c.op(isetp_u32(0, Compare::Eq, 4, RZ));
            imm(c, 8, 1e-6);
            c.op(fmnmx(4, 4, 8, true));
            c.result(mufu(5, 4, Mufu::Rsq));
            c.op(fmul(4, 4, 5));
            c.op(mov32i(2, 0x80000000));
            c.op(lop3(7, 7, 2, RZ, 0xc0));
            c.op(lop3(4, 4, 7, RZ, 0xfc));
            c.op(mov(4, RZ).pred(0, false));
            sigmoid(c, 4);
            for t in 0..64 {
                read(c, 5, 14, t * 128);
                c.op(fmul(5, 5, 4));
                write(c, 16, 5, t * 128);
            }
        },
    )
}
/// Normalize U with ple_norm_conv first. At step t the lag pointers select
/// ring slots t%9, (t+3)%9 and (t+6)%9. The oldest slot is recycled.
pub fn ple_conv_inject() -> Kernel {
    ple_conv(false)
}
pub(crate) fn ple_conv(dynamic: bool) -> Kernel {
    let mut args = vec!["state", "u", "c", "lag9", "lag6", "lag3", "weights"];
    if dynamic {
        args.push("slots");
    }
    kernel("ple_conv_inject", &args, 64, 128, |c| {
        index(c, 3, 1, 128, 0);
        if dynamic {
            for (i, p) in [16, 18, 20].into_iter().enumerate() {
                read(c, 4, 24, 4 * i as i32);
                advance(c, p, 4, 32768);
            }
        }
        for p in [10, 12, 14, 16, 18, 20] {
            advance(c, p, 3, 4);
        }
        advance(c, 22, 3, 16);
        c.op(mov(7, RZ));
        for (tap, p) in [16, 18, 20, 14].into_iter().enumerate() {
            read(c, 4, p, 0);
            read(c, 5, 22, 4 * tap as i32);
            c.op(ffma(7, 4, 5, 7));
        }
        write(c, 16, 4, 0);
        c.op(mov(5, 7));
        sigmoid(c, 5);
        read(c, 4, 12, 0);
        c.op(ffma(4, 7, 5, 4));
        read(c, 5, 10, 0);
        c.op(fadd(4, 4, 5));
        write(c, 10, 4, 0);
    })
}

pub fn gdn_conv4() -> Kernel {
    kernel(
        "qwen4_gdn_conv4",
        &["qkvz", "weights", "raw_history"],
        64,
        128,
        |c| {
            index(c, 3, 1, 128, 0);
            advance(c, 10, 3, 4);
            advance(c, 12, 3, 16);
            advance(c, 14, 3, 4);
            c.op(mov(7, RZ));
            for t in 0..4 {
                if t == 3 {
                    read(c, 4, 10, 0);
                } else {
                    read(c, 4, 14, t * 32768);
                }
                read(c, 5, 12, t * 4);
                c.op(ffma(7, 4, 5, 7));
                if t > 0 {
                    write(c, 14, 4, (t - 1) * 32768);
                }
            }
            c.op(mov(5, 7));
            sigmoid(c, 5);
            c.op(fmul(7, 7, 5));
            write(c, 10, 7, 0);
        },
    )
}
/// Normalize the first 32 contiguous heads (16 Q then 16 K) in place.
pub fn gdn_l2() -> Kernel {
    norm("qwen4_gdn_l2", 128, 32, 128, 0, true, false)
}
/// Produce decay and beta in two adjacent arrays of 32.
pub fn gdn_gates() -> Kernel {
    kernel(
        "qwen4_gdn_gates",
        &["beta_alpha", "ssm_a", "dt_bias", "gates"],
        1,
        32,
        |c| {
            emit_gdn_gates(c);
        },
    )
}
fn emit_gdn_gates(c: &mut Code) {
    for p in [10, 12, 14, 16] {
        advance(c, p, 0, 4);
    }
    read(c, 4, 10, 0);
    sigmoid(c, 4);
    write(c, 16, 4, 128);
    read(c, 4, 10, 128);
    read(c, 5, 14, 0);
    c.op(fadd(4, 4, 5));
    c.op(mov32i(2, 0x7fffffff));
    c.op(lop3(5, 4, 2, RZ, 0xc0));
    imm(c, 8, -std::f32::consts::LOG2_E);
    c.op(fmul(5, 5, 8));
    c.result(mufu(5, 5, Mufu::Ex2));
    imm(c, 8, 1.);
    c.op(fadd(5, 5, 8));
    c.result(mufu(5, 5, Mufu::Lg2));
    imm(c, 8, std::f32::consts::LN_2);
    c.op(fmnmx(4, 4, RZ, true));
    c.op(ffma(4, 5, 8, 4));
    read(c, 5, 12, 0);
    c.op(fmul(4, 4, 5));
    imm(c, 8, std::f32::consts::LOG2_E);
    c.op(fmul(4, 4, 8));
    c.result(mufu(4, 4, Mufu::Ex2));
    write(c, 16, 4, 0);
}

// All lanes in a CTA take the same path. Branch over the emitted section
// when P0 is true. Offsets are relative to the following instruction.
fn skip_if_p0(c: &mut Code, section: impl FnOnce(&mut Code)) {
    let branch = c.0.len();
    c.op(nop());
    section(c);
    let bytes = (c.0.len() - branch - 1) * 16;
    c.0[branch] = bra(bytes as i64)
        .pred(0, false)
        .control(c.0[branch].decode_control())
        .unwrap();
}

pub(crate) fn gdn_conv4_l2_gates() -> Kernel {
    gdn_conv4_with_output(false)
}
pub(crate) fn gdn_conv4_with_output(tape: bool) -> Kernel {
    let mut args = vec![
        "qkvz",
        "weights",
        "history",
        "beta_alpha",
        "a",
        "bias",
        "gates",
    ];
    if tape {
        args.push("filtered");
    }
    kernel_with_shared(
        if tape {
            "qwen4_gdn_conv4_tape"
        } else {
            "qwen4_gdn_conv4_l2_gates"
        },
        &args,
        65,
        128,
        512,
        |c| {
            c.op(mov32i(2, 64));
            c.op(isetp_u32(0, Compare::Lt, 1, 2));
            skip_if_p0(c, |c| {
                c.op(mov32i(2, 32));
                c.op(isetp_u32(0, Compare::Ge, 0, 2));
                c.op(exit().pred(0, false));
                for r in 10..18 {
                    c.op(mov(r, r + 6));
                }
                emit_gdn_gates(c);
                c.op(exit());
            });
            index(c, 3, 1, 128, 0);
            advance(c, 10, 3, 4);
            if tape {
                advance(c, 24, 3, 4);
            }
            advance(c, 12, 3, 16);
            advance(c, 14, 3, 4);
            // Each lane owns one channel. Fetch the four taps and raw inputs
            // before advancing the channel's independent history.
            c.result(ldg(28, 12, Width::B128, Scope::Sys));
            for tap in 0..3 {
                read(c, 32 + tap, 14, i32::from(tap) * 32768);
            }
            read(c, 35, 10, 0);
            c.op(mov(6, RZ));
            for tap in 0..4 {
                c.op(ffma(6, 32 + tap, 28 + tap, 6));
            }
            for tap in 0..3 {
                write(c, 14, 33 + tap, i32::from(tap) * 32768);
            }
            gdn_conv4_activate(c);
            write(c, if tape { 24 } else { 10 }, 6, 0);
        },
    )
}

// R6 holds a convolved channel. Keep the scalar filter's exact SiLU and
// four-stripe FP32 L2 reduction order in both scalar and sequence images.
fn gdn_conv4_activate(c: &mut Code) {
    c.op(mov(5, 6));
    sigmoid(c, 5);
    c.op(fmul(6, 6, 5));
    c.op(mov32i(2, 32));
    c.op(isetp_u32(0, Compare::Ge, 1, 2));
    skip_if_p0(c, |c| {
        index(c, 3, 0, 4, RZ);
        c.store(sts(3, 6, Width::B32, 0));
        c.op(bar_sync());
        c.result(s2r(3, Special::LaneId));
        index(c, 3, 3, 4, RZ);
        c.op(mov(7, RZ));
        for tap in 0..4 {
            c.result(lds(4, 3, Width::B32, tap * 128));
            c.op(ffma(7, 4, 4, 7));
        }
        sum(c, 7);
        imm(c, 8, 1.);
        imm(c, 9, 1e-6);
        c.op(ffma(7, 7, 8, 9));
        c.result(mufu(7, 7, Mufu::Rsq));
        c.op(fmul(6, 6, 7));
    });
}

/// Filter all verifier rows and save the post-token-0 convolution history in
/// one launch. The recurrent GDN state is owned by gdn_steps_commit1/settle.
/// Row pitches are raw=12288, beta/gates=64, filtered=8192 FP32 words.
pub(crate) fn gdn_conv4_sequence(m: usize) -> Kernel {
    assert!((2..=5).contains(&m));
    kernel_with_shared(
        &format!("qwen4_gdn_conv4_tape_{m}"),
        &[
            "qkvz",
            "weights",
            "history",
            "beta_alpha",
            "a",
            "bias",
            "gates",
            "filtered",
            "before_conv",
        ],
        65,
        128,
        512,
        |c| {
            c.op(mov32i(2, 64));
            c.op(isetp_u32(0, Compare::Lt, 1, 2));
            skip_if_p0(c, |c| {
                // The 65th CTA computes gates. Preserve the two row bases
                // outside emit_gdn_gates' R10..R17 argument registers.
                c.op(mov32i(2, 32));
                c.op(isetp_u32(0, Compare::Ge, 0, 2));
                c.op(exit().pred(0, false));
                for (dst, src) in [(24, 16), (25, 17), (26, 22), (27, 23)] {
                    c.op(mov(dst, src));
                }
                for j in 0..m {
                    for (dst, src) in [(10, 24), (12, 18), (14, 20), (16, 26)] {
                        c.op(mov(dst, src));
                        c.op(mov(dst + 1, src + 1));
                    }
                    c.op(mov32i(3, j as u32));
                    advance(c, 10, 3, 64 * 4);
                    advance(c, 16, 3, 64 * 4);
                    emit_gdn_gates(c);
                }
                c.op(exit());
            });
            index(c, 3, 1, 128, 0);
            for p in [10, 14, 24, 26] {
                advance(c, p, 3, 4);
            }
            advance(c, 12, 3, 16);
            c.result(ldg(28, 12, Width::B128, Scope::Sys));
            for tap in 0..3 {
                read(c, 32 + tap, 14, i32::from(tap) * 32768);
            }
            for j in 0..m {
                read(c, 35, 10, (j * 12288 * 4) as i32);
                c.op(mov(6, RZ));
                for tap in 0..4 {
                    c.op(ffma(6, 32 + tap, 28 + tap, 6));
                }
                if j == 0 {
                    for tap in 0..3 {
                        write(c, 26, 33 + tap, i32::from(tap) * 32768);
                    }
                }
                gdn_conv4_activate(c);
                write(c, 24, 6, (j * 8192 * 4) as i32);
                if j + 1 < m {
                    // Each lane owns its history; no candidate reads a
                    // different CTA's in-flight history or snapshot.
                    for tap in 0..3 {
                        c.op(mov(32 + tap, 33 + tap));
                    }
                    // Every warp must finish reading this row's shared L2
                    // inputs before any warp writes the next row's inputs.
                    c.op(bar_sync());
                }
            }
            for tap in 0..3 {
                write(c, 14, 33 + tap, i32::from(tap) * 32768);
            }
        },
    )
}

pub(crate) fn qsa_prep(capacity: u32) -> Kernel {
    qsa_prepare(capacity, false)
}
pub(crate) fn qsa_prepare(capacity: u32, kv_only: bool) -> Kernel {
    kernel(
        if kv_only {
            "qwen4_qsa_kv"
        } else {
            "qwen4_qsa_prep"
        },
        &["q", "k", "v", "qn", "kn", "qout", "kc", "vc", "step"],
        if kv_only { 2 } else { 18 },
        32,
        |c| {
            if kv_only {
                c.op(iadd_imm(1, 1, 16));
            }
            // Map the head's input, gamma and destination to R10, R16 and R20.
            c.op(mov32i(2, 16));
            c.op(isetp_u32(0, Compare::Ge, 1, 2));
            skip_if_p0(c, |c| {
                index(c, 3, 1, 512, 0);
                advance(c, 10, 3, 4);
                index(c, 3, 1, 256, 0);
                advance(c, 20, 3, 4);
            });
            c.op(mov32i(2, 16));
            c.op(isetp_u32(0, Compare::Lt, 1, 2));
            skip_if_p0(c, |c| {
                c.op(iadd_imm(1, 1, -16));
                for (dst, src) in [(10, 12), (16, 18), (20, 22)] {
                    c.op(mov(dst, src));
                    c.op(mov(dst + 1, src + 1));
                }
                index(c, 3, 1, 256, 0);
                advance(c, 10, 3, 4);
                advance(c, 14, 3, 4);
                read(c, 4, 26, 4);
                index(c, 3, 1, capacity, 4);
                advance(c, 20, 3, 1024);
                advance(c, 24, 3, 1024);
                advance(c, 20, 0, 4);
                advance(c, 24, 0, 4);
                for i in 0..8 {
                    read(c, 4, 14, i * 128);
                    write(c, 24, 4, i * 128);
                }
            });
            advance(c, 16, 0, 4);
            advance(c, 26, 0, 4);
            c.op(mov(7, RZ));
            for i in 0..8 {
                read(c, 28 + i, 10, i32::from(i) * 128);
                c.op(ffma(7, 28 + i, 28 + i, 7));
            }
            sum(c, 7);
            imm(c, 8, 1. / 256.);
            imm(c, 9, 1e-6);
            c.op(ffma(7, 7, 8, 9));
            c.result(mufu(7, 7, Mufu::Rsq));
            for i in 0..8 {
                c.op(fmul(28 + i, 28 + i, 7));
                read(c, 5, 16, i32::from(i) * 128);
                c.op(fmul(28 + i, 28 + i, 5));
            }
            read(c, 6, 26, 24);
            read(c, 7, 26, 152);
            c.op(fmul(8, 29, 7));
            c.op(fsub(8, RZ, 8));
            c.op(ffma(8, 28, 6, 8));
            c.op(fmul(28, 28, 7));
            c.op(ffma(29, 29, 6, 28));
            write(c, 20, 8, 0);
            for i in 1..8 {
                write(c, 20, 28 + i, i32::from(i) * 128);
            }
        },
    )
}

/// One CTA owns each stream's entire RMS reduction. The two float4 stripes
/// use the same lane assignment and reduction tree as hc_stream_norm_4x2048.
pub(crate) fn hc_inject_norm(moe: bool) -> Kernel {
    let mut args = vec!["state", "j", "src", "gamma", "norm"];
    if moe {
        args.extend(["weights", "shared", "gate"]);
    }
    let name = if moe {
        "qwen4_moe_reduce_hc_inject_norm"
    } else {
        "qwen4_hc_inject_norm"
    };
    kernel_with_resources(name, &args, 4, 256, 32, if moe { 72 } else { 40 }, |c| {
        index(c, 3, 1, 512, 0);
        for p in [10, 16, 18] {
            advance(c, p, 3, 16);
        }
        advance(c, 12, 1, 4);
        advance(c, 14, 0, 16);
        read(c, 6, 12, 0);
        sigmoid(c, 6);
        if moe {
            advance(c, 22, 0, 16);
            read(c, 5, 24, 0);
        }
        for (base, off) in [(28u8, 0), (32, 4096)] {
            // R24..27 hold the contribution, R28..35 retain updated H.
            if moe {
                for r in 24..28 {
                    c.op(mov(r, RZ));
                }
                for group in [0, 4] {
                    c.0.push(
                        ldg_off(40, 20, Width::B128, Scope::Sys, group * 4)
                            .with_write_sb(4)
                            .with_stall(1),
                    );
                    for slot in 0..4u8 {
                        c.0.push(
                            ldg_off(
                                44 + slot * 4,
                                14,
                                Width::B128,
                                Scope::Sys,
                                (group + i32::from(slot)) * 8192 + off,
                            )
                            .with_write_sb(slot)
                            .with_stall(1),
                        );
                    }
                    for slot in 0..4u8 {
                        for j in 0..4 {
                            let wait = if j == 0 {
                                (1 << slot) | if slot == 0 { 16 } else { 0 }
                            } else {
                                0
                            };
                            c.0.push(
                                ffma(24 + j, 44 + slot * 4 + j, 40 + slot, 24 + j)
                                    .with_wait(wait)
                                    .with_stall(if j == 3 { 4 } else { 1 }),
                            );
                        }
                    }
                }
                c.result(ldg_off(36, 22, Width::B128, Scope::Sys, off));
                for j in 0..4 {
                    c.op(ffma(24 + j, 36 + j, 5, 24 + j));
                }
            } else {
                c.result(ldg_off(24, 14, Width::B128, Scope::Sys, off));
            }
            c.result(ldg_off(base, 10, Width::B128, Scope::Sys, off));
            for j in 0..4 {
                c.op(fadd(24 + j, 24 + j, 24 + j));
                c.op(ffma(base + j, 6, 24 + j, base + j));
            }
            c.store(stg_off(10, base, Width::B128, Scope::Sys, off));
        }
        c.op(mov(7, RZ));
        for r in 28..36 {
            c.op(ffma(7, r, r, 7));
        }
        block_sum(c, 8);
        imm(c, 8, 1. / 2048.);
        imm(c, 9, 1e-6);
        c.op(ffma(7, 7, 8, 9));
        c.result(mufu(7, 7, Mufu::Rsq));
        for (base, off) in [(28, 0), (32, 4096)] {
            c.result(ldg_off(24, 16, Width::B128, Scope::Sys, off));
            for j in 0..4 {
                c.op(fmul(base + j, base + j, 7));
                c.op(fmul(base + j, base + j, 24 + j));
            }
            c.store(stg_off(18, base, Width::B128, Scope::Sys, off));
        }
    })
}

/// Each warp owns a value coordinate. State is physically [head,value,key]
/// so its 128 key coefficients can be reduced without cross-CTA writes.
pub fn gdn_recurrence() -> Kernel {
    gdn_steps(1)
}
pub(crate) fn gdn_steps(m: usize) -> Kernel {
    let name = if m == 1 {
        "qwen4_gdn_recurrence".to_owned()
    } else {
        format!("qwen4_gdn_recurrence_{m}")
    };
    kernel(&name, &["qkvz", "gates", "state", "y"], 512, 256, |c| {
        // One warp owns a state row, one lane owns four contiguous columns.
        c.result(s2r(9, Special::LaneId));
        c.op(shf_r_u32_hi_imm(3, RZ, 5, 0));
        index(c, 8, 1, 8, 3);
        c.op(shf_r_u32_hi_imm(3, RZ, 7, 8));
        advance(c, 12, 3, 4);
        if m == 1 {
            read(c, 4, 12, 0);
            read(c, 5, 12, 128);
        }
        advance(c, 16, 8, 4);
        index(c, 6, 8, 32, 9);
        advance(c, 14, 6, 16);
        c.op(mov32i(2, 15));
        c.op(lop3(3, 3, 2, RZ, 0xc0));
        c.op(mov(18, 10));
        c.op(mov(19, 11));
        advance(c, 18, 8, 4);
        if m == 1 {
            read(c, 6, 18, 16384);
        }
        index(c, 3, 3, 32, 9);
        advance(c, 10, 3, 16);
        c.result(ldg_off(24, 14, Width::B128, Scope::Sys, 0));
        if m > 1 {
            c.op(isetp_u32(0, Compare::Eq, 9, RZ));
        }
        for j in 0..m as i32 {
            if m > 1 {
                read(c, 4, 12, j * 256);
                read(c, 5, 12, j * 256 + 128);
                read(c, 6, 18, j * 32768 + 16384);
            }
            c.result(ldg_off(28, 10, Width::B128, Scope::Sys, j * 32768 + 8192));
            c.result(ldg_off(32, 10, Width::B128, Scope::Sys, j * 32768));
            c.op(mov(7, RZ));
            for i in 0..4 {
                c.op(fmul(24 + i, 24 + i, 4));
                c.op(ffma(7, 24 + i, 28 + i, 7));
            }
            reduce_lanes(c, 32);
            c.op(fsub(6, 6, 7));
            c.op(fmul(6, 6, 5));
            c.op(mov(7, RZ));
            for i in 0..4 {
                c.op(ffma(24 + i, 28 + i, 6, 24 + i));
                c.op(ffma(7, 24 + i, 32 + i, 7));
            }
            if m == 1 {
                c.store(stg_off(14, 24, Width::B128, Scope::Sys, 0));
            }
            reduce_lanes(c, 32);
            if m == 1 {
                c.op(isetp_u32(0, Compare::Gt, 9, RZ));
                c.op(exit().pred(0, false));
            }
            imm(c, 8, 1. / 128f32.sqrt());
            c.op(fmul(7, 7, 8));
            if m == 1 {
                write(c, 16, 7, 0);
            } else {
                c.store(stg_off(16, 7, Width::B32, Scope::Sys, j * 16384).pred(0, false));
            }
        }
        if m > 1 {
            c.store(stg_off(14, 24, Width::B128, Scope::Sys, 0));
        }
    })
}
pub fn gdn_output_norm() -> Kernel {
    norm("qwen4_gdn_output_norm", 128, 32, 128, 0, false, true)
}
pub fn qsa_q_norm() -> Kernel {
    norm("qwen4_qsa_q_norm", 256, 16, 512, 0, false, false)
}
pub fn qsa_k_norm() -> Kernel {
    norm("qwen4_qsa_k_norm", 256, 2, 256, 0, false, false)
}
/// Per-position cos/sin vectors for the first 32 split-half pairs.
pub fn qsa_angles(position: [u32; 3]) -> ([f32; 32], [f32; 32]) {
    qsa_angles_with_base(position, 1e7)
}

pub(crate) fn qsa_angles_with_base(position: [u32; 3], base: f64) -> ([f32; 32], [f32; 32]) {
    let angles: [f64; 32] =
        std::array::from_fn(|j| f64::from(position[j % 3]) * base.powf(-(j as f64) / 32.));
    (
        angles.map(|x| x.cos() as f32),
        angles.map(|x| x.sin() as f32),
    )
}
/// For KV pass cache pointers already offset by position*256 elements. For Q,
/// input and output may coincide. K/V cache layout is [2,capacity,256].
pub fn qsa_rope_append(kv: bool, capacity: u32) -> Kernel {
    qsa_rope(kv, capacity, false)
}
pub(crate) fn qsa_rope(kv: bool, capacity: u32, dynamic: bool) -> Kernel {
    assert!((1..=2048).contains(&capacity));
    let mut args = vec!["normalized", "output", "cos", "sin"];
    if kv {
        args.extend(["v", "vcache"]);
    }
    if kv && dynamic {
        args.push("pos");
    }
    kernel(
        if kv {
            "qwen4_qsa_append_kv"
        } else {
            "qwen4_qsa_rotate_q"
        },
        &args,
        if kv { 2 } else { 16 },
        32,
        |c| {
            if kv && dynamic {
                read(c, 4, 22, 0);
                advance(c, 12, 4, 1024);
                advance(c, 20, 4, 1024);
            }
            index(c, 3, 1, 256, 0);
            advance(c, 10, 3, 4);
            if kv {
                advance(c, 18, 3, 4);
            }
            index(c, 3, 1, if kv { capacity * 256 } else { 256 }, 0);
            advance(c, 12, 3, 4);
            if kv {
                advance(c, 20, 3, 4);
            }
            advance(c, 14, 0, 4);
            advance(c, 16, 0, 4);
            read(c, 4, 10, 0);
            read(c, 5, 10, 128);
            read(c, 6, 14, 0);
            read(c, 7, 16, 0);
            c.op(fmul(8, 5, 7));
            c.op(fsub(8, RZ, 8));
            c.op(ffma(8, 4, 6, 8));
            c.op(fmul(4, 4, 7));
            c.op(ffma(4, 5, 6, 4));
            write(c, 12, 8, 0);
            write(c, 12, 4, 128);
            for t in 2..8 {
                read(c, 4, 10, t * 128);
                write(c, 12, 4, t * 128);
            }
            if kv {
                for t in 0..8 {
                    read(c, 4, 18, t * 128);
                    write(c, 20, 4, t * 128);
                }
            }
        },
    )
}
/// Use launch_with_gate with scale 1/16 and the original interleaved attn_q.
pub fn qsa_attention(
    ctx: &CudaContext,
    capacity: u32,
    max_splits: u32,
) -> Result<SplitKvD256DevLenRunner, RuntimeError> {
    if !(1..=2048).contains(&capacity) {
        return Err(RuntimeError::InvalidArg(
            "Qwen4 dense attention capacity must be 1..=2048",
        ));
    }
    SplitKvD256DevLenRunner::new_qgated_batched(ctx, 16, 2, capacity, max_splits, 5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_runtime::{CudaDriver, DeviceBuffer};
    fn ctx() -> CudaContext {
        let d = CudaDriver::load().unwrap();
        d.retain_primary(d.find_sm70_device().unwrap().ordinal)
            .unwrap()
    }
    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let mut z = (i as u32).wrapping_add((seed as u32).wrapping_mul(1234567));
                z = (z ^ (z >> 16)).wrapping_mul(0x45d9f3b);
                z = (z ^ (z >> 16)).wrapping_mul(0x45d9f3b);
                ((z ^ (z >> 16)) >> 8) as f32 / 8388608. - 1.
            })
            .collect()
    }
    fn gpu(c: &CudaContext, x: &[f32]) -> DeviceBuffer {
        crate::layer::upload(c, x).unwrap()
    }
    fn zeros(c: &CudaContext, n: usize) -> DeviceBuffer {
        gpu(c, &vec![0.; n])
    }
    fn addr(b: &DeviceBuffer) -> u64 {
        b.device_ptr()
    }
    fn run(c: &CudaContext, k: &Kernel, ptrs: &[u64]) {
        assert_eq!(ptrs.len(), k.manifest.params.len());
        let m = c.load_cubin(&k.cubin).unwrap();
        let f = m.get_function(&k.manifest.name).unwrap();
        let mut args = ptrs.to_vec();
        let mut argv: Vec<_> = args
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast())
            .collect();
        // SAFETY: test-owned allocations cover this kernel's fixed shape and survive synchronization.
        unsafe {
            f.launch(
                [k.blocks, 1, 1],
                [k.threads, 1, 1],
                0,
                std::ptr::null_mut(),
                &mut argv,
            )
            .unwrap();
        }
        c.synchronize()
            .unwrap_or_else(|e| panic!("{}: {e}", k.manifest.name));
    }
    fn relative_l2(buf: &DeviceBuffer, expected: &[f64]) -> f64 {
        let mut actual = vec![0f32; expected.len()];
        buf.copy_to(&mut actual).unwrap();
        let delta = actual
            .iter()
            .zip(expected)
            .map(|(&a, b)| (f64::from(a) - b).powi(2))
            .sum::<f64>();
        (delta / expected.iter().map(|e| e * e).sum::<f64>().max(1e-30)).sqrt()
    }
    fn compare(buf: &DeviceBuffer, expected: &[f64]) {
        let rel = relative_l2(buf, expected);
        assert!(rel <= 1e-5, "relative L2 = {rel}");
    }
    #[test]
    fn packed_embedding_streams_match_dequantized_rows() {
        let ctx = ctx();
        let n = 64;
        let k = 2048;
        let src = data(n * k, 19);
        let pack = voltasass_pack::quantize_q4s_qpn(&src, n, k, 128).unwrap();
        let reference = voltasass_pack::dequantize_q4s_to_f32(&pack);
        let table = crate::layer::upload(&ctx, pack.payload()).unwrap();
        let out = zeros(&ctx, 4 * k);
        for token in [0usize, 7, 23, 32, 63] {
            let step = crate::layer::upload(&ctx, &[token as u32]).unwrap();
            run(
                &ctx,
                &embed_k16(),
                &[
                    addr(&table),
                    addr(&table) + (n * k / 2) as u64,
                    addr(&step),
                    addr(&out),
                ],
            );
            let mut actual = vec![0.; 4 * k];
            out.copy_to(&mut actual).unwrap();
            for stream in actual.chunks_exact(k) {
                assert_eq!(stream, &reference[token * k..(token + 1) * k]);
            }
        }
    }
    fn sig(x: f64) -> f64 {
        1. / (1. + (-x).exp())
    }
    fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
        let inv = 1. / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
        x.iter()
            .zip(w)
            .map(|(v, &g)| v * inv * f64::from(g))
            .collect()
    }
    fn wide(x: &[f64], w: &[f32]) -> Vec<f64> {
        x.chunks_exact(2048)
            .zip(w.chunks_exact(2048))
            .flat_map(|(v, g)| rms(v, g))
            .collect()
    }
    fn fp64(x: &[f32]) -> Vec<f64> {
        x.iter().copied().map(f64::from).collect()
    }
    #[test]
    fn ngram_boundary_and_overflow() {
        let l = Lexicon::default();
        let mut h = TokenHistory::default();
        l.rows(&mut h, Some(42));
        l.rows(&mut h, Some(91));
        assert_eq!(
            l.rows(&mut h, Some(248044)),
            [
                8691398, 10394857, 25642187, 36539435, 45546501, 56677656, 61912918, 74967937,
                86969643, 98935044, 100237611, 119141287, 124266023, 131258182, 144676274,
                158742430
            ]
        );
        assert_eq!(
            l.rows(&mut h, Some(7)),
            [
                5567144, 12260308, 21489151, 38617350, 48065091, 51109898, 65632245, 73885585,
                82633313, 96102998, 105926513, 119006284, 120738351, 137660030, 145320703,
                151871119
            ]
        );
        assert_eq!(
            l.rows(&mut h, Some(u32::MAX)),
            [
                8886419, 18008229, 23111075, 39982347, 46604845, 51893267, 68199407, 75296088,
                80122674, 93054441, 106774846, 119657004, 122924582, 133227972, 149297261,
                153194405
            ]
        );
        l.rows(&mut h, None);
        assert_eq!(
            l.rows(&mut h, Some(7)),
            l.rows(&mut TokenHistory::default(), Some(7))
        );
    }
    #[test]
    fn dot_rows_fp64() {
        let c = ctx();
        let input = data(2048, 5);
        let matrix: Vec<_> = data(64 * 2048, 9).into_iter().map(|v| v / 32.).collect();
        let x = gpu(&c, &input);
        let w = gpu(&c, &matrix);
        for (rows, gate) in [(64, false), (1, true)] {
            let out = zeros(&c, rows);
            run(
                &c,
                &dot_rows(rows as u32, gate),
                &[addr(&x), addr(&w), addr(&out)],
            );
            let expected: Vec<_> = matrix
                .chunks_exact(2048)
                .take(rows)
                .map(|row| {
                    let dot = row
                        .iter()
                        .zip(&input)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    if gate {
                        sig(dot)
                    } else {
                        dot
                    }
                })
                .collect();
            let rel = relative_l2(&out, &expected);
            assert!(rel <= 1e-6, "rows={rows} relative L2 = {rel}");
        }
    }
    #[test]
    fn hc_fp64() {
        let c = ctx();
        let x = data(8192, 1);
        let w = data(8192, 2);
        let a = data(8192, 3);
        let y = data(2048, 4);
        let xg = gpu(&c, &x);
        let ng = zeros(&c, 8192);
        let yg = gpu(&c, &y);
        let out = zeros(&c, 2048);
        run(
            &c,
            &hc_stream_norm_4x2048(),
            &[addr(&xg), addr(&ng), addr(&gpu(&c, &w))],
        );
        let n = wide(&fp64(&x), &w);
        let rel = relative_l2(&ng, &n);
        assert!(rel <= 1e-6, "HC norm relative L2 = {rel}");
        run(
            &c,
            &hc_read_collapse(),
            &[addr(&ng), addr(&gpu(&c, &a)), addr(&out)],
        );
        compare(
            &out,
            &(0..2048)
                .map(|j| {
                    (0..4)
                        .map(|s| {
                            let i = s * 2048 + j;
                            n[i] * sig(a[i] as f64)
                        })
                        .sum::<f64>()
                        / 4.
                })
                .collect::<Vec<_>>(),
        );
        for inj in [false, true] {
            let raw = data(if inj { 260 } else { 256 }, 5);
            let down = gpu(&c, &raw);
            run(&c, &hc_silu_div4(inj), &[addr(&down)]);
            let d: Vec<_> = raw
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    let p = r as f64 / 4.;
                    if i < 256 {
                        p * sig(p)
                    } else {
                        p
                    }
                })
                .collect();
            compare(&down, &d);
            if inj {
                run(
                    &c,
                    &hc_inject_4x2048(),
                    &[addr(&xg), addr(&down) + 1024, addr(&yg)],
                );
                compare(
                    &xg,
                    &(0..8192)
                        .map(|i| x[i] as f64 + 2. * sig(d[256 + i / 2048]) * y[i % 2048] as f64)
                        .collect::<Vec<_>>(),
                );
            }
        }
    }
    #[test]
    fn ple_twelve_tokens_fp64() {
        let c = ctx();
        let weights = data(8192 * 4, 9);
        let wg = gpu(&c, &weights);
        let norms = [data(8192, 2), data(8192, 3), data(8192, 4)];
        let ng = norms.each_ref().map(|v| gpu(&c, v));
        let ring = zeros(&c, 9 * 8192);
        let mut past = Vec::<Vec<f64>>::new();
        let [nk, nx, u, conv] = std::array::from_fn(|_| zeros(&c, 8192));
        let norm = hc_stream_norm_4x2048();
        let gate = ple_gate();
        let inject = ple_conv_inject();
        for t in 0..12 {
            let x = data(8192, 11 + t);
            let k = data(8192, 24 + t);
            let v = data(2048, 44 + t);
            let xg = gpu(&c, &x);
            run(&c, &norm, &[addr(&gpu(&c, &k)), addr(&nk), addr(&ng[0])]);
            run(&c, &norm, &[addr(&xg), addr(&nx), addr(&ng[1])]);
            run(
                &c,
                &gate,
                &[addr(&nk), addr(&nx), addr(&gpu(&c, &v)), addr(&u)],
            );
            run(&c, &norm, &[addr(&u), addr(&conv), addr(&ng[2])]);
            let slot = |offset: usize| addr(&ring) + ((t + offset) % 9 * 8192 * 4) as u64;
            run(
                &c,
                &inject,
                &[
                    addr(&xg),
                    addr(&u),
                    addr(&conv),
                    slot(0),
                    slot(3),
                    slot(6),
                    addr(&wg),
                ],
            );
            let a = wide(&fp64(&k), &norms[0]);
            let b = wide(&fp64(&x), &norms[1]);
            let mut gated = Vec::new();
            for (ak, bq) in a.chunks_exact(2048).zip(b.chunks_exact(2048)) {
                let z = ak.iter().zip(bq).map(|(l, r)| l * r).sum::<f64>() / 2048f64.sqrt();
                let s = sig(if z == 0. {
                    0.
                } else {
                    z.signum() * z.abs().max(1e-6).sqrt()
                });
                gated.extend(v.iter().map(|&val| s * f64::from(val)));
            }
            compare(&u, &gated);
            past.push(wide(&gated, &norms[2]));
            let y = (0..8192)
                .map(|j| {
                    let d = [9, 6, 3, 0]
                        .into_iter()
                        .enumerate()
                        .filter_map(|(k, lag)| {
                            t.checked_sub(lag)
                                .map(|s| past[s][j] * f64::from(weights[4 * j + k]))
                        })
                        .sum::<f64>();
                    f64::from(x[j]) + gated[j] + d * sig(d)
                })
                .collect::<Vec<_>>();
            compare(&xg, &y);
        }
    }

    #[test]
    fn gdn_eight_steps_fp64() {
        let ctx = ctx();
        let w = data(32768, 19);
        let dt = data(32, 20);
        let a = data(32, 21)
            .into_iter()
            .map(|x| -x.exp())
            .collect::<Vec<_>>();
        let gamma = data(128, 22);
        let history = zeros(&ctx, 3 * 8192);
        let state = zeros(&ctx, 32 * 128 * 128);
        let gates = zeros(&ctx, 64);
        let out = zeros(&ctx, 4096);
        let mut reference = vec![0.; 32 * 128 * 128];
        let mut past = Vec::new();
        let kernels = [
            gdn_conv4(),
            gdn_l2(),
            gdn_gates(),
            gdn_recurrence(),
            gdn_output_norm(),
        ];
        let wg = gpu(&ctx, &w);
        let ag = gpu(&ctx, &a);
        let dtg = gpu(&ctx, &dt);
        let norm = gpu(&ctx, &gamma);
        for t in 0..8 {
            let qkv = data(12288, t + 2);
            let ba = data(64, t + 31);
            let raw = gpu(&ctx, &qkv);
            run(&ctx, &kernels[0], &[addr(&raw), addr(&wg), addr(&history)]);
            run(&ctx, &kernels[1], &[addr(&raw), addr(&raw)]);
            run(
                &ctx,
                &kernels[2],
                &[addr(&gpu(&ctx, &ba)), addr(&ag), addr(&dtg), addr(&gates)],
            );
            run(
                &ctx,
                &kernels[3],
                &[addr(&raw), addr(&gates), addr(&state), addr(&out)],
            );
            run(
                &ctx,
                &kernels[4],
                &[addr(&out), addr(&out), addr(&norm), addr(&raw) + 8192 * 4],
            );
            past.push(qkv);
            let mut convolved: Vec<_> = (0..8192)
                .map(|j| {
                    let z = (0..4)
                        .filter_map(|k| {
                            t.checked_sub(3 - k)
                                .map(|s| f64::from(past[s][j]) * f64::from(w[j * 4 + k]))
                        })
                        .sum::<f64>();
                    z * sig(z)
                })
                .collect();
            for head in convolved[..4096].chunks_exact_mut(128) {
                let l = (head.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                head.iter_mut().for_each(|x| *x /= l);
            }
            let mut y = Vec::new();
            for v in 0..32 {
                let q = (v % 16) * 128;
                let key = &convolved[2048 + q..2048 + q + 128];
                let decay = (f64::from(a[v])
                    * (f64::from(ba[v + 32]) + f64::from(dt[v])).exp().ln_1p())
                .exp();
                let mut head = Vec::new();
                for j in 0..128 {
                    let start = (v * 128 + j) * 128;
                    let column = &mut reference[start..start + 128];
                    for p in &mut *column {
                        *p *= decay;
                    }
                    let d = sig(f64::from(ba[v]))
                        * (convolved[4096 + v * 128 + j]
                            - column.iter().zip(key).map(|(p, k)| p * k).sum::<f64>());
                    for (s, k) in column.iter_mut().zip(key) {
                        *s += d * k;
                    }
                    head.push(
                        column
                            .iter()
                            .zip(&convolved[q..q + 128])
                            .map(|(s, q)| s * q)
                            .sum::<f64>()
                            / 128f64.sqrt(),
                    );
                }
                y.extend(
                    rms(&head, &gamma)
                        .into_iter()
                        .enumerate()
                        .map(|(j, r)| r * sig(f64::from(past[t][8192 + v * 128 + j]))),
                );
            }
            compare(&state, &reference);
            compare(&out, &y);
        }
    }
    #[test]
    fn qsa_fp64() {
        let ctx = ctx();
        let stream = ctx.create_stream().unwrap();
        let cap = 7;
        let qg = zeros(&ctx, 4096);
        let kg = zeros(&ctx, 512);
        let kc = zeros(&ctx, 2 * cap * 256);
        let vc = zeros(&ctx, 2 * cap * 256);
        let qnorm = data(256, 1);
        let knorm = data(256, 2);
        let runner = qsa_attention(&ctx, cap as u32, 2).unwrap();
        let result = zeros(&ctx, 4096);
        let lse = zeros(&ctx, 16);
        let mut keys = Vec::new();
        let mut vals = Vec::new();
        for pos in 0..cap {
            let q = data(8192, pos + 3);
            let k = data(512, pos + 13);
            let v = data(512, pos + 23);
            let qraw = gpu(&ctx, &q);
            run(
                &ctx,
                &qsa_q_norm(),
                &[addr(&qraw), addr(&qg), addr(&gpu(&ctx, &qnorm))],
            );
            run(
                &ctx,
                &qsa_k_norm(),
                &[addr(&gpu(&ctx, &k)), addr(&kg), addr(&gpu(&ctx, &knorm))],
            );
            let p = [pos as u32, (19 + pos) as u32, (130 - pos) as u32];
            let (co, si) = qsa_angles(p);
            let cg = gpu(&ctx, &co);
            let sg = gpu(&ctx, &si);
            run(
                &ctx,
                &qsa_rope_append(false, cap as u32),
                &[addr(&qg), addr(&qg), addr(&cg), addr(&sg)],
            );
            let off = pos as u64 * 1024;
            run(
                &ctx,
                &qsa_rope_append(true, cap as u32),
                &[
                    addr(&kg),
                    addr(&kc) + off,
                    addr(&cg),
                    addr(&sg),
                    addr(&gpu(&ctx, &v)),
                    addr(&vc) + off,
                ],
            );
            let prepare = |x: &[f32], w: &[f32], stride: usize| {
                x.chunks_exact(stride)
                    .flat_map(|h| {
                        let mut h = rms(&fp64(&h[..256]), w);
                        for j in 0..32 {
                            let angle =
                                f64::from(p[j % 3]) * 10_000_000f64.powf(-2. * j as f64 / 64.);
                            let (s, c) = angle.sin_cos();
                            let (a, b) = (h[j], h[j + 32]);
                            h[j] = a * c - b * s;
                            h[j + 32] = b * c + a * s;
                        }
                        h
                    })
                    .collect::<Vec<_>>()
            };
            let queries = prepare(&q, &qnorm, 512);
            compare(&qg, &queries);
            keys.push(prepare(&k, &knorm, 256));
            vals.push(fp64(&v));
            let length = crate::layer::upload(&ctx, &[pos as u32 + 1]).unwrap();
            // SAFETY: all buffers have this runner's dimensions and stay live through synchronization.
            unsafe {
                runner
                    .launch_with_gate(
                        &stream,
                        addr(&qg),
                        addr(&kc),
                        addr(&vc),
                        addr(&result),
                        addr(&lse),
                        addr(&length),
                        2,
                        1. / 16.,
                        Some(addr(&qraw)),
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut expected = Vec::new();
            for h in 0..16 {
                let base = h / 8 * 256;
                let scores: Vec<_> = keys
                    .iter()
                    .map(|kt| {
                        queries[h * 256..(h + 1) * 256]
                            .iter()
                            .zip(&kt[base..base + 256])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / 16.
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exp: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                let sum = exp.iter().sum::<f64>();
                expected.extend((0..256).map(|j| {
                    exp.iter()
                        .zip(&vals)
                        .map(|(e, v)| e * v[base + j])
                        .sum::<f64>()
                        / sum
                        * sig(f64::from(q[h * 512 + 256 + j]))
                }));
            }
            compare(&result, &expected);
        }
    }
    #[test]
    fn disassemble_sm70() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "../../target".into()));
        let path = dir.join(format!("qwen4-{}.cubin", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (manifest, cubin) =
            voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_compensated_cubin();
        for k in [
            Kernel {
                manifest,
                cubin,
                blocks: 1,
                threads: 256,
            },
            qsa_prep(256),
            embed_k16(),
            mtp_hidden_norm(),
            mtp_embed_norm(),
            hc_stream_norm_4x2048(),
            dot_rows(64, false),
            dot_rows(1, true),
            hc_silu_div4(false),
            hc_silu_div4(true),
            hc_read_collapse(),
            hc_inject_4x2048(),
            hc_inject_norm(false),
            hc_inject_norm(true),
            ple_gate(),
            ple_conv_inject(),
            gdn_conv4(),
            gdn_l2(),
            gdn_gates(),
            gdn_recurrence(),
            gdn_output_norm(),
            qsa_q_norm(),
            qsa_k_norm(),
            qsa_rope_append(false, 2048),
            qsa_rope_append(true, 2048),
        ] {
            std::fs::write(&path, &k.cubin).unwrap();
            let output = std::process::Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(&path)
                .output()
                .unwrap();
            let asm = String::from_utf8_lossy(&output.stdout);
            let instruction = match k.manifest.name.as_str() {
                "mtp_hidden_norm" | "mtp_embed_norm" | "qwen4_qsa_prep" => Some("MUFU.RSQ"),
                "w4a16_qpn_k32_hmma_compensated" => Some("HMMA.884.F32"),
                _ => None,
            };
            if let Some(op) = instruction {
                let line = asm.lines().find(|line| line.contains(op)).expect(op);
                eprintln!("SM70 {} {}", k.manifest.name, line.trim());
            }
            match k.manifest.name.as_str() {
                "w4a16_qpn_k32_hmma_compensated" => {
                    assert!(asm.contains("HMMA.884.F32") && asm.contains("sm_70"));
                }
                "hc_stream_norm_4x2048" | "qwen4_gdn_recurrence" => {
                    assert!(asm.contains("LDG.E.128") && asm.contains("STG.E.128"));
                }
                "qwen4_beta_alpha" | "qwen4_shared_gate" => assert!(asm.contains("LDG.E.128")),
                _ => {}
            }
            assert!(
                output.status.success()
                    && asm.contains(&format!("Function : {}", k.manifest.name))
                    && asm.contains("EXIT")
                    && !asm.contains("INVALID")
                    && !asm.contains("error"),
                "{} {}",
                k.manifest.name,
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::fs::remove_file(path).unwrap();
    }
}

// Each thread expands sixteen features from one packed K16 embedding stripe.
pub(crate) fn embed_k16() -> Kernel {
    kernel(
        "qwen4_embed",
        &["codes", "scales", "step", "streams"],
        1,
        128,
        |c| {
            read(c, 3, 14, 0);
            c.op(shf_r_u32_hi_imm(4, RZ, 5, 3));
            advance(c, 10, 4, 32768);
            advance(c, 12, 4, 1024);
            // Invert the packer's lane_to_n mapping.
            for (reg, mask) in [(4, 3), (5, 4), (6, 24)] {
                c.op(mov32i(2, mask));
                c.op(lop3(reg, 3, 2, RZ, 0xc0));
            }
            index(c, 4, 5, 4, 4);
            c.op(shf_r_u32_hi_imm(6, RZ, 1, 6));
            c.op(iadd3(4, 4, 6, RZ));
            advance(c, 10, 4, 8);
            advance(c, 10, 0, 256);
            c.op(shf_r_u32_hi_imm(5, RZ, 1, 4));
            advance(c, 12, 5, 4);
            c.op(shf_r_u32_hi_imm(5, RZ, 3, 0));
            advance(c, 12, 5, 64);
            read(c, 6, 12, 0);
            c.op(mov32i(2, 1));
            c.op(lop3(5, 4, 2, RZ, 0xc0));
            c.op(isetp_u32(0, Compare::Ne, 5, RZ));
            c.op(shf_r_u32_hi_imm(6, RZ, 16, 6).pred(0, false));
            c.result(hadd2_f32_widen(7, 6, false));
            advance(c, 16, 0, 64);
            for i in 0..16 {
                if i % 8 == 0 {
                    read(c, 6, 10, (i / 8 * 4) as i32);
                }
                c.op(mov32i(2, 15));
                c.op(lop3(4, 6, 2, RZ, 0xc0));
                c.result(i2f_u32(4, 4));
                imm(c, 8, -8.);
                c.op(fadd(4, 4, 8));
                c.op(fmul(4, 4, 7));
                for stream in 0..4 {
                    write(
                        c,
                        16,
                        4,
                        stream * 8192 + 4 * voltasass_pack::qpn::PI[i] as i32,
                    );
                }
                c.op(shf_r_u32_hi_imm(6, RZ, 4, 6));
            }
        },
    )
}

pub(crate) fn dot_rows(rows: u32, gate: bool) -> Kernel {
    let threads = if gate { 256 } else { 128 };
    let warps = threads / 32;
    kernel_with_shared(
        if gate {
            "qwen4_shared_gate"
        } else {
            "qwen4_beta_alpha"
        },
        &["input", "matrix", "out"],
        rows,
        threads,
        warps * 4,
        |c| {
            advance(c, 10, 0, 16);
            index(c, 3, 1, 512, 0);
            advance(c, 12, 3, 16);
            advance(c, 14, 1, 4);
            for acc in 4..8 {
                c.0.push(mov(acc, RZ).with_stall(1));
            }
            // Each pair of stripes uses four independent load scoreboards.
            for pair in 0..256 / threads {
                for (sb, dst, ptr, stripe) in [
                    (0, 16, 10, 0),
                    (1, 20, 12, 0),
                    (2, 24, 10, 1),
                    (3, 28, 12, 1),
                ] {
                    let off = ((2 * pair + stripe) * threads * 16) as i32;
                    c.0.push(
                        ldg_off(dst, ptr, Width::B128, Scope::Sys, off)
                            .with_write_sb(sb)
                            .with_stall(1),
                    );
                }
                for (base, mask) in [(16, 3), (24, 12)] {
                    for j in 0..4 {
                        let wait = if j == 0 { mask } else { 0 };
                        c.0.push(
                            ffma(4 + j, base + j, base + 4 + j, 4 + j)
                                .with_wait(wait)
                                .with_stall(if j == 3 { 6 } else { 1 }),
                        );
                    }
                }
            }
            c.op(fadd(4, 4, 5));
            c.op(fadd(6, 6, 7));
            c.op(fadd(7, 4, 6));
            block_sum(c, warps);
            c.op(isetp_u32(0, Compare::Ne, 0, RZ));
            c.op(exit().pred(0, false));
            if gate {
                sigmoid(c, 7);
            }
            write(c, 14, 7, 0);
        },
    )
}
