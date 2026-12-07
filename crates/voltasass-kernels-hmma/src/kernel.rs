use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};
mod pipeline;

// SM70 immediate forms; retain register operands and opcode-specific flags.
fn imm(mut i: Instruction, value: u32) -> Instruction {
    i.lo = (i.lo & 0xffff_ffff & !0xf00) | 0x800 | (u64::from(value) << 32);
    i
}
fn shr(d: u8, a: u8, shift: u32) -> Instruction {
    imm(shf_r_hi(d, RZ, 0, a), shift)
}
fn mask(d: u8, a: u8, bits: u32) -> Instruction {
    imm(lop3(d, a, 0, RZ, 0xc0), bits)
}
fn mad(d: u8, a: u8, factor: u32, add: u8) -> Instruction {
    imm(imad(d, a, 0, add), factor)
}
fn shared(load: bool, data: u8, addr: u8, byte_offset: u32) -> Instruction {
    // LDS.128 d,[a+imm24] / STS.128 [a+imm24],b (aligned 4-register tuple).
    assert!(data.is_multiple_of(4) && byte_offset < 1 << 24);
    Instruction {
        lo: if load {
            0x7984 | u64::from(data) << 16
        } else {
            0x7388 | u64::from(data) << 32
        } | u64::from(addr) << 24
            | u64::from(byte_offset) << 40,
        hi: 0xc00,
    }
}

#[derive(Default)]
struct Code(Vec<Instruction>);
impl Code {
    fn op(&mut self, i: Instruction, stall: u8, write_sb: u8, read_sb: u8, wait_mask: u8) {
        self.0.push(
            i.control(ControlCode {
                write_sb,
                read_sb,
                wait_mask,
                ..ControlCode::with_stall(stall)
            })
            .unwrap(),
        );
    }
    fn setup(&mut self, i: Instruction) {
        self.op(i, 8, 7, 7, 0);
    }
    fn wait(&mut self, mask: u8) {
        self.op(nop(), 1, 7, 7, mask);
    }
}

/// Native ABI: (A*, B*, C*, N:u32, K:u32), grid (N/64,M/64,1),
/// block (128,1,1); M,N positive multiples of 64, K a positive multiple
/// of 16. A[M,K], B[N,K] and C[M,N] are contiguous row-major.
pub fn build_hmma_gemm_fp16_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build(64)
}

/// Same matrix layout and arguments as the 64x64 kernel. Launch 256 threads
/// on grid (N/128, M/128, 1); M,N must be multiples of 128, K of 32.
pub fn build_hmma_gemm_128x128x32_cubin() -> (KernelManifest, Vec<u8>) {
    build(128)
}

pub(crate) fn build(tile: u32) -> (KernelManifest, Vec<u8>) {
    let (m, ins) = program(tile);
    let image = emit_cubin(&m, &ins);
    (m, image)
}
pub(super) fn program(tile: u32) -> (KernelManifest, Vec<Instruction>) {
    if tile == 128 {
        return pipeline::program();
    }
    assert!(matches!(tile, 16 | 64));
    let repeats: u8 = if tile == 64 { 2 } else { 1 };
    let manifest = KernelManifest {
        name: format!("hmma_gemm_{tile}x{tile}x16"),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("b"),
            KernelParam::ptr("c"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
        ],
        // R0..R109 used; reserve whole 8-register allocation units.
        reg_count: 128,
        static_shared_bytes: tile * 64,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: tile * 2,
    };
    let mut b = Code::default();
    for ((off, size), r) in layout_kernel_params(&manifest.params)
        .0
        .into_iter()
        .zip([2, 4, 6, 8, 9])
    {
        let off = (PARAM_CBANK_BASE + off) as u16;
        b.setup(mov_cbank(r, off));
        if size == 8 {
            b.setup(mov_cbank(r + 1, off + 4));
        }
    }
    b.op(s2r(10, Special::TidX), 1, 0, 7, 0);
    b.op(s2r(11, Special::CtaidX), 1, 0, 7, 0);
    let mut by = s2r(12, Special::CtaidX);
    by.hi += 1 << 8; // SR_CTAID.Y
    b.op(by, 1, 0, 7, 0);
    b.wait(1);
    b.setup(mad(16, 12, tile, RZ));
    b.setup(mad(17, 11, tile, RZ));
    // Warp origins: CTA's 2x2 warp array, each warp owns 32x32 (16x16
    // for the small variant). Quad-pair q=(lane>>2)&3 owns an 8x8 product.
    b.setup(mask(18, 10, 64));
    b.setup(shr(18, 18, 1));
    b.setup(mask(19, 10, 32));
    b.setup(mask(13, 10, 8)); // q/2 * 8
    b.setup(iadd3(18, 18, 13, RZ));
    b.setup(mask(13, 10, 4)); // q%2 * 8
    b.setup(mad(19, 13, 2, 19));
    b.setup(mask(13, 10, 16));
    b.setup(shr(13, 13, 2)); // upper half warp +4
    b.setup(iadd3(18, 18, 13, RZ));
    b.setup(iadd3(20, 19, 13, RZ));
    b.setup(mask(13, 10, 3));
    b.setup(iadd3(21, 18, 13, RZ));
    b.setup(iadd3(20, 20, 13, RZ));
    b.setup(mad(22, 21, 32, RZ)); // A fragment byte address
    b.setup(mad(23, 20, 32, RZ)); // B fragment byte address
    b.setup(iadd_imm(23, 23, (tile * 32) as i32));
    // Output pair base: r=origin+(lane&1), c=origin+(lane&2).
    // STEP s adds (s&1)*2 rows and (s>>1)*4 columns.
    b.setup(mask(13, 10, 1));
    b.setup(iadd3(18, 16, 18, 13));
    b.setup(mask(13, 10, 2));
    b.setup(iadd3(19, 17, 19, 13));
    b.setup(imad(34, 18, 8, 19));
    // One coalesced 16-byte segment per lane from each global matrix.
    b.setup(shr(13, 10, 1));
    b.setup(iadd3(20, 16, 13, RZ));
    b.setup(iadd3(21, 17, 13, RZ));
    b.setup(mask(13, 10, 1));
    b.setup(mad(13, 13, 8, RZ));
    b.setup(imad(20, 20, 9, 13));
    b.setup(imad(21, 21, 9, 13));
    b.setup(mov32i(108, 2));
    b.setup(mov32i(109, 4));
    b.setup(imad_wide(26, 20, 108, 2));
    b.setup(imad_wide(28, 21, 108, 4));
    b.setup(mad(24, 10, 16, RZ));
    b.setup(mov32i(25, 0));
    for r in 76..76 + 8 * repeats * repeats {
        b.op(mov32i(r, 0), 1, 7, 7, 0);
    }

    let top = b.0.len();
    b.setup(imad_wide(30, 25, 108, 26));
    b.setup(imad_wide(32, 25, 108, 28));
    b.op(ldg(36, 30, Width::B128, Scope::Gpu), 1, 0, 7, 0);
    b.op(ldg(40, 32, Width::B128, Scope::Gpu), 1, 1, 7, 0);
    b.op(shared(false, 36, 24, 0), 1, 7, 3, 1);
    b.op(shared(false, 40, 24, tile * 32), 1, 7, 3, 2);
    b.op(bar_sync(), 5, 7, 7, 8);
    // Load whole K16 panels into register tuples; reused across the warp's
    // output tiles. BAR before next STS prevents inter-warp overwrite.
    for (first, addr) in [(44, 22), (60, 23)] {
        for j in 0..repeats {
            for half in 0..2 {
                b.op(
                    shared(
                        true,
                        first + 8 * j + 4 * half,
                        addr,
                        512 * u32::from(j) + 16 * u32::from(half),
                    ),
                    1,
                    0,
                    7,
                    0,
                );
            }
        }
    }
    b.op(bar_sync(), 5, 7, 7, 1);
    for kk in 0..4 {
        for y in 0..repeats {
            for x in 0..repeats {
                for s in 0..4 {
                    let d = 76 + 8 * (y * repeats + x) + 2 * s;
                    b.op(
                        hmma884(s, d, 44 + 8 * y + kk * 2, 60 + 8 * x + kk * 2, d),
                        2,
                        2,
                        7,
                        0,
                    );
                }
            }
        }
        b.wait(4);
    }
    b.setup(iadd_imm(25, 25, 16));
    b.op(isetp_u32(0, Compare::Lt, 25, 9), 15, 7, 7, 0);
    b.op(
        bra((top as i64 - b.0.len() as i64 - 1) * 16).pred(0, false),
        5,
        7,
        7,
        0,
    );
    for y in 0..repeats {
        for x in 0..repeats {
            for s in 0..4 {
                let r = u32::from(y * 16 + (s & 1) * 2);
                let c = i32::from(x * 16 + (s >> 1) * 4);
                b.setup(mad(13, 8, r, 34));
                b.setup(iadd_imm(13, 13, c));
                b.setup(imad_wide(30, 13, 109, 6));
                b.op(
                    stg(
                        30,
                        76 + 8 * (y * repeats + x) + 2 * s,
                        Width::B64,
                        Scope::Gpu,
                    ),
                    1,
                    7,
                    3,
                    0,
                );
                b.wait(8);
            }
        }
    }
    b.setup(exit());
    (manifest, b.0)
}

/// Test-only raw register probe: per block, each lane imports two consecutive
/// registers from each input and exports all eight FP32 registers verbatim.
/// No lane permutation or production GEMM address calculations take part.
#[cfg(test)]
pub(super) fn fragment_probe() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "hmma_raw_registers".into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("b"),
            KernelParam::ptr("d"),
        ],
        reg_count: 40,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut b = Code::default();
    for ((off, _), reg) in layout_kernel_params(&m.params).0.into_iter().zip([2, 4, 6]) {
        b.setup(mov_cbank(reg, (PARAM_CBANK_BASE + off) as u16));
        b.setup(mov_cbank(reg + 1, (PARAM_CBANK_BASE + off + 4) as u16));
    }
    b.op(s2r(20, Special::TidX), 1, 0, 7, 0);
    b.op(s2r(21, Special::CtaidX), 1, 1, 7, 0);
    b.wait(3);
    b.setup(mad(22, 21, 32, 20));
    b.setup(mov32i(30, 8));
    b.setup(mov32i(31, 32));
    b.setup(imad_wide(24, 22, 30, 2));
    b.setup(imad_wide(26, 22, 30, 4));
    b.setup(imad_wide(28, 22, 31, 6));
    b.op(ldg(16, 24, Width::B64, Scope::Gpu), 1, 0, 7, 0);
    b.op(ldg(18, 26, Width::B64, Scope::Gpu), 1, 1, 7, 0);
    b.wait(3);
    for s in 0..4 {
        b.op(hmma884(s, 8 + 2 * s, 16, 18, RZ), 2, 2, 7, 0);
    }
    b.wait(4);
    b.op(stg(28, 8, Width::B128, Scope::Gpu), 1, 7, 7, 0);
    let mut next = stg(28, 12, Width::B128, Scope::Gpu);
    next.lo |= 16 << 40;
    b.op(next, 1, 7, 7, 0);
    b.setup(exit());
    let image = emit_cubin(&m, &b.0);
    (m, image)
}
