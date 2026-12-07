//! Small conservative issue schedule shared by the engine's warp kernels.
use voltasass_core::{ControlCode, KernelManifest, KernelParam};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};
pub(crate) struct Code(pub Vec<Instruction>);
impl Code {
    fn issue(&mut self, i: Instruction, ctrl: ControlCode) {
        self.0.push(i.control(ctrl).unwrap());
    }
    pub fn op(&mut self, i: Instruction) {
        self.issue(i, ControlCode::with_stall(15));
    }
    pub fn result(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                write_sb: 0,
                ..ControlCode::with_stall(15)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 1,
                ..ControlCode::with_stall(15)
            },
        );
    }
    pub fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(15)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 2,
                ..ControlCode::with_stall(15)
            },
        );
    }
    pub fn params(&mut self, m: &KernelManifest, regs: &[u8]) {
        for ((off, size), &r) in voltasass_core::layout_kernel_params(&m.params)
            .0
            .into_iter()
            .zip(regs)
        {
            let off = (voltasass_core::sm70_hw::PARAM_CBANK_BASE + off) as u16;
            self.op(mov_cbank(r, off));
            if size == 8 {
                self.op(mov_cbank(r + 1, off + 4));
            }
        }
    }
    pub fn finish(mut self, m: KernelManifest) -> (KernelManifest, Vec<u8>) {
        self.op(exit());
        let bytes = emit_cubin(&m, &self.0);
        (m, bytes)
    }
}
pub(crate) fn manifest(name: &str, params: Vec<KernelParam>) -> KernelManifest {
    KernelManifest {
        name: name.into(),
        params,
        reg_count: 40,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    }
}
pub(crate) fn butterfly(d: u8, a: u8, delta: u8) -> Instruction {
    Instruction {
        lo: 0x0c00_1f00_0000_7f89 | (d as u64) << 16 | (a as u64) << 24 | (delta as u64) << 53,
        hi: 0xe0000,
    }
}
