//! Scatter the newly projected K and V from contiguous [head,D] rows into
//! preallocated [head,capacity,D] caches. The base pointers include pos*D.
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam as P,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

pub(crate) fn image() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "append_kv".into(),
        params: vec![
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("kc"),
            P::ptr("vc"),
            P::u32("row_stride"),
        ],
        reg_count: 24,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 128,
    };
    let mut body = Vec::new();
    let plain = ControlCode::with_stall(15);
    let read = ControlCode {
        write_sb: 0,
        ..plain
    };
    let wait = ControlCode {
        wait_mask: 1,
        ..plain
    };
    let mut issue = |i: Instruction, ctrl| body.push(i.control(ctrl).unwrap());
    for (i, (off, _)) in layout_kernel_params(&m.params).0.into_iter().enumerate() {
        let off = (PARAM_CBANK_BASE + off) as u16;
        let r = 8 + 2 * i as u8;
        issue(mov_cbank(r, off), plain);
        if i < 4 {
            issue(mov_cbank(r + 1, off + 4), plain);
        }
    }
    // Launch exactly D lanes per CTA, one CTA per KV head. Both indices
    // fit in u32 (checked when constructing the scratch).
    issue(s2r(2, Special::CtaidX), read);
    issue(nop(), wait);
    issue(s2r(3, Special::TidX), read);
    issue(nop(), wait);
    issue(s2r(4, Special::NtidX), read);
    issue(nop(), wait);
    issue(imad(5, 2, 4, 3), plain);
    issue(imad(6, 2, 16, 3), plain);
    issue(mov32i(7, 4), plain);
    for (src, dst) in [(8, 12), (10, 14)] {
        issue(imad_wide(src, 5, 7, src), plain);
        issue(imad_wide(dst, 6, 7, dst), plain);
        issue(ldg(18, src, Width::B32, Scope::Sys), read);
        issue(
            stg(dst, 18, Width::B32, Scope::Sys),
            ControlCode {
                wait_mask: 1,
                read_sb: 1,
                ..plain
            },
        );
        issue(
            nop(),
            ControlCode {
                wait_mask: 2,
                ..plain
            },
        );
    }
    issue(exit(), plain);
    let bytes = emit_cubin(&m, &body);
    (m, bytes)
}
