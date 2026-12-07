//! Relink the production cubin around its group loop. R1 is the relative
//! tile index and R21 holds the split tag. Both are unused by the K32 loop.
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, KernelManifest, KernelParam,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub struct Plan {
    pub words: Vec<u32>,
    pub slots: usize,
}
pub fn plan(n: usize, k: usize, p: usize) -> Plan {
    let tiles = n / 16;
    let pairs = k / 256;
    assert!(tiles >= p && n % 16 == 0 && k % 256 == 0);
    let cut = |i| i * tiles * pairs / p;
    let mut slots = vec![None; tiles];
    let mut count = 0;
    for i in 1..p {
        if cut(i) % pairs != 0 {
            let slot = &mut slots[cut(i) / pairs];
            assert!(slot.replace(count).is_none());
            count += 1;
        }
    }
    let mut words = Vec::with_capacity(p * 8);
    for i in 0..p {
        let (start, end) = (cut(i), cut(i + 1));
        let first = start / pairs;
        let last = (end - 1) / pairs;
        let tail = start % pairs;
        let head = end - last * pairs;
        let first_tag = if tail == 0 {
            0
        } else {
            3 + 2 * slots[first].unwrap()
        };
        let last_tag = if head == pairs {
            0
        } else {
            2 + 2 * slots[last].unwrap()
        };
        words.extend(
            [
                first,
                last - first,
                tail * 128,
                head * 128,
                first_tag,
                last_tag,
                0,
                0,
            ]
            .map(|v| v as u32),
        );
    }
    Plan {
        words,
        slots: count,
    }
}
struct Code(Vec<Instruction>);
impl Code {
    fn put(&mut self, op: Instruction) {
        self.0.push(
            op.control(voltasass_core::ControlCode::with_stall(15))
                .unwrap(),
        );
    }
    fn load(&mut self, op: Instruction) {
        self.0.push(
            op.control(voltasass_core::ControlCode::with_stall(2))
                .unwrap()
                .with_write_sb(0),
        );
        self.0.push(nop().with_wait(1).with_stall(8));
    }
    fn slot(&mut self) -> usize {
        let at = self.0.len();
        self.put(nop());
        at
    }
    fn patch(&mut self, at: usize, to: usize, p: u8, neg: bool) {
        self.0[at] = bra((to as i64 - at as i64 - 1) * 16)
            .pred(p, neg)
            .with_stall(8);
    }
    fn fence(&mut self) {
        self.put(Instruction {
            lo: 0x7992,
            hi: 0xa000,
        }); // MEMBAR.ALL.GPU
        self.put(Instruction { lo: 0x79ab, hi: 0 }); // ERRBAR
    }
    // Warp zero enters with both half-warps holding the same 16 partials.
    fn boundary(&mut self, scratch: u16, joins: &mut Vec<(usize, u8, bool)>) {
        self.put(isetp_u32(0, Compare::Eq, 21, RZ));
        let direct = self.slot();
        self.put(mov_cbank(8, scratch));
        self.put(mov_cbank(9, scratch + 4));
        self.put(iadd_imm(30, 21, -2));
        self.put(shf_r_u32_hi_imm(31, RZ, 1, 30)); // slot
        self.put(mov32i(28, 132));
        self.put(imad_wide(8, 31, 28, 8));
        self.put(mov32i(28, 1));
        self.put(lop3(30, 30, 28, RZ, 0xc0)); // half
        self.put(mov32i(31, 60));
        self.put(lop3(31, 38, 31, RZ, 0xc0)); // lower-lane tile index
        self.put(imad_wide(10, 31, 28, 8));
        self.put(mov32i(31, 64));
        self.put(isetp_u32(3, Compare::Lt, 38, 31));
        self.put(imad_wide(12, 30, 31, 10));
        self.put(stg_hint(12, 41, Width::B32, Scope::Gpu, 0, CacheHint::Strong).pred(3, false));
        self.fence();
        self.put(mov32i(31, u32::MAX));
        self.put(Instruction {
            lo: (31u64 << 32) | 0x7348,
            hi: 0x03800000,
        });
        self.put(isetp_u32(0, Compare::Eq, 38, RZ)); // one atomic per half
        self.put(mov32i(31, 128));
        self.put(imad_wide(14, 31, 28, 8));
        self.load(Instruction {
            lo: 0x0000001c0e2003a8,
            hi: 0x001f41ff,
        }); // @P0 ATOMG.E.ADD.STRONG.GPU R32,[R14],R28
        self.load(Instruction {
            lo: 0x00001fff20217589,
            hi: 0xe0000,
        }); // SHFL.IDX R33,R32,RZ,31
        self.put(isetp_u32(3, Compare::Eq, 33, RZ));
        joins.push((self.slot(), 3, false)); // first arrival leaves; no retry loop
        self.put(Instruction {
            lo: 0xff00798f,
            hi: 0x02000000,
        }); // acquire
        self.put(isetp_u32(3, Compare::Eq, 30, RZ)); // this CTA owns the lower K half
        self.put(mov32i(31, 0));
        self.put(mov32i(31, 64).pred(3, false));
        self.put(imad_wide(12, 31, 28, 10));
        self.load(ldg_hint(
            32,
            12,
            Width::B32,
            Scope::Gpu,
            0,
            CacheHint::Strong,
        ));
        self.put(fadd(41, 41, 32).pred(3, false));
        self.put(fadd(41, 32, 41).pred(3, true));
        self.put(stg_hint(14, RZ, Width::B32, Scope::Gpu, 0, CacheHint::Strong).pred(0, false));
        self.patch(direct, self.0.len(), 0, false);
    }
}
fn matches(op: Instruction, target: Instruction) -> bool {
    op.lo == target.lo && op.hi as u32 == target.hi as u32
}
pub fn build(mut manifest: KernelManifest, image: &[u8], k: u32) -> (KernelManifest, Vec<u8>) {
    manifest.name.push_str("_streamk");
    manifest
        .params
        .extend([KernelParam::ptr("descriptors"), KernelParam::ptr("scratch")]);
    let params = layout_kernel_params(&manifest.params).0;
    let desc = (PARAM_CBANK_BASE + params[7].0) as u16;
    let scratch = (PARAM_CBANK_BASE + params[8].0) as u16;
    // emit_cubin writes ELF64 executable text in section 7.
    let word = |b: &[u8]| u64::from_le_bytes(b[..8].try_into().unwrap());
    let sh = word(&image[40..]) as usize + 7 * 64;
    assert_eq!(word(&image[sh + 8..]) & 6, 6);
    let start = word(&image[sh + 24..]) as usize;
    let size = word(&image[sh + 32..]) as usize;
    let mut b = Code(vec![]);
    b.put(mov32i(1, 0));
    let top = b.0.len();
    b.load(s2r(30, Special::CtaidX));
    b.put(mov_cbank(8, desc));
    b.put(mov_cbank(9, desc + 4));
    b.put(mov32i(31, 32));
    b.put(imad_wide(8, 30, 31, 8));
    b.load(ldg(12, 8, Width::B128, Scope::Gpu));
    b.load(ldg_off(16, 8, Width::B64, Scope::Gpu, 16));
    b.put(isetp_u32(0, Compare::Gt, 1, 13));
    b.put(exit().pred(0, false));
    b.put(isetp_u32(0, Compare::Eq, 1, RZ)); // first tile
    b.put(isetp_u32(3, Compare::Eq, 1, 13)); // final tile
    b.put(iadd3(12, 12, 1, RZ));
    b.put(mov(13, RZ));
    b.put(mov(13, 14).pred(0, false));
    b.put(mov32i(14, k / 2));
    b.put(mov(14, 15).pred(3, false));
    b.put(mov(15, RZ));
    b.put(mov(15, 16).pred(0, false));
    b.put(mov(15, 17).pred(3, false));
    let mut joins = vec![];
    let mut seen = [0; 4];
    let mut hot_instructions = 0;
    for (pc, bytes) in image[start..start + size].chunks_exact(16).enumerate() {
        let op = Instruction {
            lo: word(bytes),
            hi: word(&bytes[8..]),
        };
        if matches(op, s2r(30, Special::CtaidX)) {
            b.put(mov(30, 12));
            seen[0] += 1;
        } else if matches(op, iadd_imm(20, 20, 1)) {
            b.put(iadd3(18, 18, 13, RZ));
            seen[1] += 1;
        } else if matches(op, shf_r_u32_hi_imm(20, RZ, 1, 20)) {
            b.put(mov(20, 14));
            b.put(mov(21, 15));
            seen[2] += 1;
        } else if matches(op, fadd(41, 41, 51)) {
            b.0.push(op);
            b.boundary(scratch, &mut joins);
            seen[3] += 1;
        } else if op.is_exit() {
            // The descriptor has already checked the tile bound. Followers
            // and masked output lanes must reconverge before reusing shared memory.
            let pred = ((op.lo >> 12) & 15) as u8;
            if pred == 0 && seen[1] == 0 {
                b.put(nop());
            } else if pred == 7 {
                break;
            } else {
                joins.push((b.slot(), pred & 7, pred >= 8));
            }
        } else {
            b.0.push(op);
            // Verify every instruction and scheduling control through the
            // production group's backward @P2 BRA, including its target.
            if op.lo & 0xffff == 0x2947 && op.hi & 0x3ffff == 0x3ffff {
                let count = (-((op.lo >> 32) as i32) / 16) as usize;
                let begin = start + (pc + 1 - count) * 16;
                assert!(b.0[b.0.len() - count..]
                    .iter()
                    .zip(image[begin..].chunks_exact(16))
                    .all(|(i, w)| i.bytes() == w));
                hot_instructions = count;
            }
        }
    }
    assert!(hot_instructions > 0);
    println!("identical hot-loop instructions={hot_instructions}");
    assert_eq!(seen, [1; 4]);
    let next = b.0.len();
    for (pc, p, neg) in joins {
        b.patch(pc, next, p, neg);
    }
    b.put(mov32i(31, u32::MAX));
    b.put(Instruction {
        lo: (31u64 << 32) | 0x7348,
        hi: 0x03800000,
    });
    b.put(bar_sync());
    b.put(iadd_imm(1, 1, 1));
    let back = b.slot();
    b.patch(back, top, 7, false);
    let bytes = emit_cubin(&manifest, &b.0);
    (manifest, bytes)
}
