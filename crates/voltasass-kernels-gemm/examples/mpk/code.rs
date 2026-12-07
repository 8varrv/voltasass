//! Relink complete production instruction streams. Replacements are one word
//! wide so local branch displacements and the hot-loop schedule are preserved.
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};
use voltasass_kernels_gemm::{build_w4a16_qpn_k32_shape_variant, K32Output};
use voltasass_kernels_ops::{build_residual_add_rmsnorm_f32_cubin, build_rmsnorm_f32_cubin};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub const NAME: &str = "mpk_ffn";
const TILE: u8 = 112;
const GRID: u8 = 113;
const GOAL: u8 = 114;
const BASE: u8 = 116;
const TID: u8 = 118;
const TMP: u8 = 119;
const LIMIT: u8 = 120;
const ONE: u8 = 121;
const PARAM: u16 = PARAM_CBANK_BASE as u16;
type Image = (KernelManifest, Vec<u8>);
enum Arg {
    Ptr(u16),
    Imm(u32),
}
use Arg::*;

#[derive(Default)]
struct Body(Vec<Instruction>);
impl Body {
    fn push(&mut self, i: Instruction) {
        self.0.push(i.control(ControlCode::with_stall(15)).unwrap())
    }
    fn load(&mut self, i: Instruction) {
        self.0.push(i.with_write_sb(0).with_stall(2));
        self.0.push(nop().with_wait(1).with_stall(8));
    }
    fn mark(&self) -> usize {
        self.0.len()
    }
    fn slot(&mut self) -> usize {
        let pc = self.mark();
        self.push(nop());
        pc
    }
    fn branch(&mut self, at: usize, to: usize, pred: u8, neg: bool) {
        self.0[at] = bra((to as i64 - at as i64 - 1) * 16)
            .pred(pred, neg)
            .with_stall(8);
    }
    fn phase(&mut self, image: Image, args: &[Arg], tiles: u32, projection: bool) {
        let (m, elf) = image;
        assert!(
            m.reg_count <= TILE as u32
                && m.max_threads_per_block == 128
                && m.static_shared_bytes <= 512
        );
        let offsets = layout_kernel_params(&m.params).0;
        assert_eq!(args.len(), offsets.len());
        self.load(s2r(TILE, Special::CtaidX));
        self.push(mov32i(LIMIT, tiles));
        let check = self.mark();
        self.push(isetp_u32(0, Compare::Ge, TILE, LIMIT));
        let skip = self.slot();
        // emit_cubin uses ELF64 section 7 for executable text.
        let word = |s: &[u8]| u64::from_le_bytes(s[..8].try_into().unwrap());
        let sh = word(&elf[40..]) as usize + 7 * 64;
        assert_eq!(word(&elf[sh + 8..]) & 6, 6);
        let start = word(&elf[sh + 24..]) as usize;
        let len = word(&elf[sh + 32..]) as usize;
        let mut exits = Vec::new();
        for b in elf[start..start + len].chunks_exact(16) {
            let mut op = Instruction {
                lo: word(b),
                hi: word(&b[8..]),
            };
            let d = (op.lo >> 16) as u8;
            if op.is_exit() {
                exits.push((self.slot(), (op.lo >> 12) as u8 & 15));
                continue;
            }
            if op.lo & 0xfff == 0xa02 {
                let cb = (op.lo >> 38) as u16;
                if cb >= PARAM {
                    let displacement = u32::from(cb - PARAM);
                    let (idx, (off, _)) = offsets
                        .iter()
                        .enumerate()
                        .find(|(_, (off, size))| (*off..off + size).contains(&displacement))
                        .unwrap();
                    let repl = match args[idx] {
                        Ptr(arg) => mov_cbank(d, PARAM + 8 * arg + (displacement - off) as u16),
                        Imm(value) => {
                            assert_eq!(displacement, *off);
                            mov32i(d, value)
                        }
                    };
                    op = repl.control(op.decode_control()).unwrap();
                }
            } else if op.lo & 0xfff == 0x919 && op.hi & 0xffff == 0x2500 {
                op = mov(d, TILE).with_stall(8);
            }
            self.0.push(op);
        }
        let join = self.mark();
        for (pc, p) in exits {
            self.branch(pc, join, p & 7, p >= 8);
        }
        self.warp_join();
        self.push(bar_sync());
        if projection {
            self.push(iadd3(TILE, TILE, GRID, RZ));
            let back = self.slot();
            self.branch(back, check, 7, false);
        }
        self.branch(skip, self.mark(), 0, false);
    }
    fn warp_join(&mut self) {
        // CTA barriers alone do not restore the full active mask for the next SHFL.
        self.push(mov32i(TMP, u32::MAX));
        self.push(Instruction {
            lo: (u64::from(TMP) << 32) | 0x7348,
            hi: 0x03800000,
        });
    }
    fn barrier(&mut self, phase: i32) {
        // All writers fence before the CTA leader publishes completion.
        self.push(Instruction {
            lo: 0x7992,
            hi: 0x2000,
        }); // MEMBAR.SC.GPU
        self.push(Instruction { lo: 0x79ab, hi: 0 }); // ERRBAR
        self.push(bar_sync());
        self.push(isetp_u32(0, Compare::Eq, TID, RZ));
        let reduce = Instruction {
            lo: 0x798e
                | (u64::from(BASE) << 24)
                | (u64::from(ONE) << 32)
                | ((phase as u64 * 4) << 40),
            hi: 0x114100,
        };
        self.push(reduce.pred(0, false));
        self.push(mov32i(LIMIT, 32));
        self.push(isetp_u32(0, Compare::Ge, TID, LIMIT));
        let follower = self.slot();
        self.push(mov32i(LIMIT, 65536));
        let spin = self.mark();
        self.load(ldg_hint(
            TMP,
            BASE,
            Width::B32,
            Scope::Gpu,
            phase * 4,
            CacheHint::Strong,
        ));
        self.push(isetp_u32(0, Compare::Eq, TMP, GOAL));
        let ready = self.slot();
        self.push(iadd_imm(LIMIT, LIMIT, -1));
        self.push(isetp_u32(1, Compare::Ne, LIMIT, RZ));
        let back = self.slot();
        self.branch(back, spin, 1, false);
        // A bad rendezvous sets a sticky failure flag at counters[3].
        self.push(stg_hint(
            BASE,
            ONE,
            Width::B32,
            Scope::Gpu,
            12,
            CacheHint::Strong,
        ));
        // Complete the CTA rendezvous even on timeout. The host rejects the result.
        self.branch(ready, self.mark(), 0, false);
        self.branch(follower, self.mark(), 0, false);
        self.warp_join();
        self.push(bar_sync());
        self.push(Instruction {
            lo: 0xff00798f,
            hi: 0x02000000,
        }); // CCTL.IVALL after acquire
        self.push(bar_sync());
    }
}

pub fn build(h: u32, i: u32, layers: u16) -> Vec<u8> {
    assert!(matches!(layers, 1 | 4));
    let mut params = Vec::new();
    for layer in 0..layers {
        params.extend(
            [
                "o",
                "x",
                "post_gamma",
                "norm2",
                "gu",
                "mid",
                "down",
                "next_gamma",
                "norm1",
            ]
            .into_iter()
            .map(|name| KernelParam::ptr(format!("{name}_{layer}"))),
        );
    }
    params.push(KernelParam::ptr("counters"));
    params.push(KernelParam::u32("grid"));
    let m = KernelManifest {
        name: NAME.into(),
        params,
        reg_count: 124,
        static_shared_bytes: 512,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 128,
    };
    let mut b = Body::default();
    b.push(mov_cbank(BASE, PARAM + 72 * layers));
    b.push(mov_cbank(BASE + 1, PARAM + 72 * layers + 4));
    b.push(mov_cbank(GRID, PARAM + 72 * layers + 8));
    b.push(mov32i(ONE, 1));
    b.load(s2r(TID, Special::TidX));
    // Every CTA snapshots the prior generation before the phase-0 rendezvous.
    b.load(ldg_hint(
        GOAL,
        BASE,
        Width::B32,
        Scope::Gpu,
        8,
        CacheHint::Strong,
    ));
    for layer in 0..layers {
        let ptr = |index| Ptr(9 * layer + index);
        b.push(iadd3(GOAL, GOAL, GRID, RZ));
        let eps = (1e-5f32).to_bits();
        b.phase(
            build_residual_add_rmsnorm_f32_cubin(),
            &[
                ptr(0),
                ptr(1),
                ptr(2),
                ptr(1),
                ptr(3),
                Imm(1),
                Imm(h),
                Imm(eps),
            ],
            1,
            false,
        );
        b.barrier(0);
        let paired = build_w4a16_qpn_k32_shape_variant(
            (2 * i) as usize,
            h as usize,
            K32Output::Paired,
            4,
            2,
        );
        b.phase(
            paired,
            &[
                ptr(3),
                ptr(4),
                ptr(5),
                Imm(2 * i),
                Imm(h),
                Imm(i * h),
                Imm(h),
            ],
            i / 8,
            true,
        );
        b.barrier(1);
        let down =
            build_w4a16_qpn_k32_shape_variant(h as usize, i as usize, K32Output::Residual, 4, 2);
        b.phase(
            down,
            &[
                ptr(5),
                ptr(6),
                ptr(1),
                Imm(h),
                Imm(i),
                Imm(h * i / 2),
                Imm(i),
            ],
            h / 16,
            true,
        );
        b.barrier(2);
        b.phase(
            build_rmsnorm_f32_cubin(),
            &[ptr(1), ptr(7), ptr(8), Imm(1), Imm(h), Imm(eps)],
            1,
            false,
        );
    }
    b.push(exit());
    emit_cubin(&m, &b.0)
}
