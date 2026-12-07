//! Correctness-first 1-D kernels. Fixed-latency operations use a conservative
//! 15-cycle stall; each variable-latency result has an explicit scoreboard wait.
use super::{cubin::emit_cubin, isa::*};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};

struct Kernel {
    m: KernelManifest,
    offsets: Vec<u16>,
    body: Vec<Instruction>,
}
impl Kernel {
    fn new(name: &str, params: Vec<KernelParam>, reg_footprint: u32) -> Self {
        let offsets = layout_kernel_params(&params)
            .0
            .into_iter()
            .map(|(o, _)| (o + PARAM_CBANK_BASE) as u16)
            .collect();
        // CUDA 12.6 SM70 kernels reserve two registers above the last
        // application register. In particular R23 requires REGCOUNT >= 26.
        let reg_count = reg_footprint + 2;
        Self {
            m: KernelManifest {
                name: name.into(),
                params,
                reg_count,
                static_shared_bytes: 0,
                dynamic_shared_bytes: 0,
                named_barriers: 0,
                max_threads_per_block: 1024,
            },
            offsets,
            body: vec![],
        }
    }
    fn push(&mut self, i: Instruction) {
        self.body
            .push(i.control(ControlCode::with_stall(15)).unwrap())
    }
    fn load(&mut self, i: Instruction) {
        self.body.push(
            i.control(ControlCode {
                write_sb: 0,
                ..ControlCode::with_stall(15)
            })
            .unwrap(),
        );
        self.body.push(
            nop()
                .control(ControlCode {
                    wait_mask: 1,
                    ..ControlCode::with_stall(15)
                })
                .unwrap(),
        )
    }
    fn param(&mut self, d: u8, index: usize) {
        self.push(mov_cbank(d, self.offsets[index]));
        if self.m.params[index].size == 8 {
            self.push(mov_cbank(d + 1, self.offsets[index] + 4))
        }
    }
    // R4 = row/index, R5 must be zero (reject a 32-bit index overflow);
    // R6 = byte stride. R1 is left alone (stack pointer convention).
    fn index(&mut self, n: usize) {
        self.load(s2r(2, Special::CtaidX));
        self.push(s2r(3, Special::NtidX));
        self.load(s2r(4, Special::TidX));
        self.push(mov32i(5, 0));
        self.push(imad_wide(4, 2, 3, 4));
        self.push(isetp_u32(0, Compare::Ne, 5, RZ));
        self.push(exit().pred(0, false));
        self.param(7, n);
        self.push(isetp_u32(0, Compare::Ge, 4, 7));
        self.push(exit().pred(0, false));
        self.push(mov32i(6, 4))
    }
    fn address(&mut self, d: u8, param: usize) {
        self.param(d, param);
        self.push(imad_wide(d, 4, 6, d))
    }
    fn global_load(&mut self, d: u8, addr: u8) {
        self.load(ldg(d, addr, Width::B32, Scope::Sys))
    }
    fn store(&mut self, addr: u8, src: u8) {
        self.push(stg(addr, src, Width::B32, Scope::Sys))
    }
    fn finish(mut self) -> (KernelManifest, Vec<u8>) {
        self.push(exit());
        let image = emit_cubin(&self.m, &self.body);
        (self.m, image)
    }
}
pub fn build_nop_exit_cubin() -> (KernelManifest, Vec<u8>) {
    Kernel::new("nop_exit", vec![], 2).finish()
}
pub fn build_vec_copy_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let mut k = Kernel::new(
        "vec_copy_f32",
        vec![
            KernelParam::ptr("src"),
            KernelParam::ptr("dst"),
            KernelParam::u32("n"),
        ],
        12,
    );
    k.index(2);
    k.address(8, 0);
    k.global_load(2, 8);
    k.address(10, 1);
    k.store(10, 2);
    k.finish()
}
fn arithmetic(name: &str, gemv: bool) -> Kernel {
    let mut params = if gemv {
        vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("w"),
            KernelParam::ptr("c"),
        ]
    } else {
        vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("b"),
            KernelParam::ptr("out"),
        ]
    };
    params.push(KernelParam::u32("n"));
    if gemv {
        params.push(KernelParam::u32("k"))
    }
    let mut k = Kernel::new(name, params, if gemv { 24 } else { 14 });
    k.index(3);
    k
}
pub fn build_vec_add_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let mut k = arithmetic("vec_add_f32", false);
    k.address(8, 0);
    k.address(10, 1);
    k.address(12, 2);
    k.global_load(2, 8);
    k.global_load(3, 10);
    k.push(fadd(2, 2, 3));
    k.store(12, 2);
    k.finish()
}
pub fn build_gemv_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let mut k = arithmetic("gemv_f32", true);
    k.param(8, 0);
    k.param(10, 1);
    k.address(12, 2);
    k.param(7, 4);
    // Compute w + 4 * (uint64_t)row * k without truncating row*k to u32.
    k.push(imad_wide(14, 4, 7, RZ));
    k.push(imad_wide(10, 14, 6, 10));
    k.push(imad(11, 15, 6, 11));
    k.push(mov32i(3, 0));
    k.push(mov32i(16, 0));
    let head = k.body.len();
    k.push(isetp_u32(0, Compare::Ge, 3, 7));
    let done = k.body.len();
    k.push(nop());
    k.push(imad_wide(18, 3, 6, 8));
    k.push(imad_wide(20, 3, 6, 10));
    k.global_load(22, 18);
    k.global_load(23, 20);
    k.push(ffma(16, 22, 23, 16));
    k.push(iadd_imm(3, 3, 1));
    k.body.push(
        bra((head as i64 - k.body.len() as i64 - 1) * 16)
            .control(ControlCode::with_stall(0))
            .unwrap(),
    );
    k.body[done] = bra(((k.body.len() - done - 1) * 16) as i64)
        .pred(0, false)
        .control(ControlCode::with_stall(0))
        .unwrap();
    k.store(12, 16);
    k.finish()
}
