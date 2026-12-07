#![cfg(all(windows, feature = "v100-tests"))]
use std::{
    ffi::{c_void, CString},
    ptr::null_mut,
};
use voltasass_toolchain::*;
type Handle = *mut c_void;
#[link(name = "nvcuda", kind = "raw-dylib")]
extern "system" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGetCount(c: *mut i32) -> i32;
    fn cuDeviceGetAttribute(v: *mut i32, attr: i32, dev: i32) -> i32;
    fn cuCtxCreate_v2(ctx: *mut Handle, flags: u32, dev: i32) -> i32;
    fn cuCtxDestroy_v2(ctx: Handle) -> i32;
    fn cuCtxSynchronize() -> i32;
    fn cuModuleLoadData(module: *mut Handle, image: *const u8) -> i32;
    fn cuModuleUnload(m: Handle) -> i32;
    fn cuModuleGetFunction(f: *mut Handle, m: Handle, name: *const i8) -> i32;
    fn cuMemAlloc_v2(p: *mut u64, size: usize) -> i32;
    fn cuMemFree_v2(p: u64) -> i32;
    fn cuMemcpyHtoD_v2(p: u64, x: *const f32, size: usize) -> i32;
    fn cuMemcpyDtoH_v2(x: *mut f32, p: u64, size: usize) -> i32;
    fn cuLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
}
macro_rules! cu {
    ($e:expr) => {
        assert_eq!(unsafe { $e }, 0, "{}", stringify!($e))
    };
}
fn upload(x: &[f32]) -> u64 {
    let mut p = 0;
    cu!(cuMemAlloc_v2(&mut p, std::mem::size_of_val(x)));
    cu!(cuMemcpyHtoD_v2(p, x.as_ptr(), std::mem::size_of_val(x)));
    p
}
fn run(kernel: (voltasass_core::KernelManifest, Vec<u8>), args: &mut [Handle]) {
    let (m, image) = kernel;
    eprintln!("Launching {}", m.name);
    let name = CString::new(m.name).unwrap();
    let mut module = null_mut();
    let mut f = null_mut();
    cu!(cuModuleLoadData(&mut module, image.as_ptr()));
    cu!(cuModuleGetFunction(&mut f, module, name.as_ptr()));
    cu!(cuLaunchKernel(
        f,
        3,
        1,
        1,
        64,
        1,
        1,
        0,
        null_mut(),
        if args.is_empty() {
            null_mut()
        } else {
            args.as_mut_ptr()
        },
        null_mut()
    ));
    cu!(cuCtxSynchronize());
    cu!(cuModuleUnload(module))
}
fn arg<T>(x: &mut T) -> Handle {
    (x as *mut T).cast()
}
#[test]
fn sm70_driver_launches() {
    cu!(cuInit(0));
    let mut count = 0;
    cu!(cuDeviceGetCount(&mut count));
    let dev = (0..count)
        .find(|&d| {
            let (mut major, mut minor) = (0, 0);
            cu!(cuDeviceGetAttribute(&mut major, 75, d));
            cu!(cuDeviceGetAttribute(&mut minor, 76, d));
            (major, minor) == (7, 0)
        })
        .expect("SM70 GPU required");
    let mut ctx = null_mut();
    cu!(cuCtxCreate_v2(&mut ctx, 0, dev));
    run(build_nop_exit_cubin(), &mut []);
    let (mut n, mut k) = (131u32, 7u32);
    let a: Vec<_> = (0..192).map(|i| i as f32 * 0.25 - 11.).collect();
    let w: Vec<_> = (0..(n * k)).map(|i| (i % 13) as f32 - 6.).collect();
    let (mut pa, mut pw) = (upload(&a), upload(&w));
    for mode in 0..5 {
        let mut expected = vec![-918.0f32; 192];
        let mut po = upload(&expected);
        if mode == 3 {
            k = 0
        }
        if mode == 4 {
            n = 0
        }
        match mode {
            0 => run(
                build_vec_copy_f32_cubin(),
                &mut [arg(&mut pa), arg(&mut po), arg(&mut n)],
            ),
            1 => run(
                build_vec_add_f32_cubin(),
                &mut [arg(&mut pa), arg(&mut pw), arg(&mut po), arg(&mut n)],
            ),
            _ => run(
                build_gemv_f32_cubin(),
                &mut [
                    arg(&mut pa),
                    arg(&mut pw),
                    arg(&mut po),
                    arg(&mut n),
                    arg(&mut k),
                ],
            ),
        }
        for i in 0..n as usize {
            expected[i] = match mode {
                0 => a[i],
                1 => a[i] + w[i],
                _ => (0..k as usize).fold(0., |v, j| a[j].mul_add(w[i * k as usize + j], v)),
            }
        }
        let mut actual = vec![0.; 192];
        cu!(cuMemcpyDtoH_v2(actual.as_mut_ptr(), po, actual.len() * 4));
        assert_eq!(actual, expected, "kernel {mode}");
        cu!(cuMemFree_v2(po));
    }
    cu!(cuMemFree_v2(pa));
    cu!(cuMemFree_v2(pw));
    cu!(cuCtxDestroy_v2(ctx))
}

#[test]
fn sm70_optimized_kernel_launches() {
    use voltasass_core::{KernelManifest, KernelParam};
    use voltasass_toolchain::{cubin::emit_cubin, isa::*, optimize_control_codes_with_config, OptConfig};

    cu!(cuInit(0));
    let mut count = 0;
    cu!(cuDeviceGetCount(&mut count));
    let dev = (0..count)
        .find(|&d| {
            let (mut major, mut minor) = (0, 0);
            cu!(cuDeviceGetAttribute(&mut major, 75, d));
            cu!(cuDeviceGetAttribute(&mut minor, 76, d));
            (major, minor) == (7, 0)
        })
        .expect("SM70 GPU required");
    let mut ctx = null_mut();
    cu!(cuCtxCreate_v2(&mut ctx, 0, dev));

    // Build a 1-D vector FMA loop (out[i] = sum_{j=0..k} a[j] * w[i*k + j])
    // with conservative stall=15 and standalone wait-NOPs, then optimize via sched.rs.
    let mut body = vec![
        s2r(2, Special::CtaidX).with_write_sb(0).with_stall(15),
        nop().with_wait(1).with_stall(15),
        s2r(3, Special::NtidX).with_stall(15),
        s2r(4, Special::TidX).with_write_sb(0).with_stall(15),
        nop().with_wait(1).with_stall(15),
        mov32i(5, 0).with_stall(15),
        imad_wide(4, 2, 3, 4).with_stall(15),
        mov_cbank(7, 0x178).with_stall(15), // n
        isetp_u32(0, Compare::Ge, 4, 7).with_stall(15),
        exit().pred(0, false).with_stall(15),
        mov32i(6, 4).with_stall(15),
        mov_cbank(8, 0x160).with_stall(15),  // a
        mov_cbank(9, 0x164).with_stall(15),
        mov_cbank(10, 0x168).with_stall(15), // w
        mov_cbank(11, 0x16c).with_stall(15),
        mov_cbank(12, 0x170).with_stall(15), // out
        mov_cbank(13, 0x174).with_stall(15),
        imad_wide(12, 4, 6, 12).with_stall(15),
        mov_cbank(7, 0x17c).with_stall(15), // k
        imad_wide(14, 4, 7, RZ).with_stall(15),
        imad_wide(10, 14, 6, 10).with_stall(15),
        imad(11, 15, 6, 11).with_stall(15),
        mov32i(3, 0).with_stall(15),
        mov32i(16, 0).with_stall(15),
    ];
    let head = body.len();
    body.push(isetp_u32(0, Compare::Ge, 3, 7).with_stall(15));
    let done = body.len();
    body.push(nop().with_stall(15));
    body.push(imad_wide(18, 3, 6, 8).with_stall(15));
    body.push(imad_wide(20, 3, 6, 10).with_stall(15));
    body.push(ldg_off(22, 18, Width::B32, Scope::Sys, 0).with_write_sb(0).with_stall(15));
    body.push(nop().with_wait(1).with_stall(15));
    body.push(ldg_off(23, 20, Width::B32, Scope::Sys, 0).with_write_sb(0).with_stall(15));
    body.push(nop().with_wait(1).with_stall(15));
    body.push(ffma(16, 22, 23, 16).with_stall(15));
    body.push(iadd3_imm(3, 3, 1, RZ).with_stall(15));
    let back_delta = (head as i64 - body.len() as i64 - 1) * 16;
    body.push(bra(back_delta).with_stall(0));
    let fwd_delta = ((body.len() - done - 1) * 16) as i64;
    body[done] = bra(fwd_delta).pred(0, false).with_stall(0);
    body.push(stg_off(12, 16, Width::B32, Scope::Sys, 0).with_stall(15));
    body.push(exit().with_stall(15));

    let (opt, stats) = optimize_control_codes_with_config(&body, OptConfig::default());
    assert!(stats.nops_removed >= 4, "expected >=4 NOPs removed: {stats:?}");
    assert!(stats.total_stalls_after < stats.total_stalls_before / 2, "stats: {stats:?}");

    let manifest = KernelManifest {
        name: "gemv_f32_opt".into(),
        params: vec![
            KernelParam::ptr("a"),
            KernelParam::ptr("w"),
            KernelParam::ptr("c"),
            KernelParam::u32("n"),
            KernelParam::u32("k"),
        ],
        reg_count: 26,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 1024,
    };
    let image = emit_cubin(&manifest, &opt);

    let (mut n, mut k) = (131u32, 7u32);
    let a: Vec<_> = (0..192).map(|i| i as f32 * 0.25 - 11.).collect();
    let w: Vec<_> = (0..(n * k)).map(|i| (i % 13) as f32 - 6.).collect();
    let (mut pa, mut pw) = (upload(&a), upload(&w));
    let mut expected = vec![-918.0f32; 192];
    let mut po = upload(&expected);
    run(
        (manifest, image),
        &mut [
            arg(&mut pa),
            arg(&mut pw),
            arg(&mut po),
            arg(&mut n),
            arg(&mut k),
        ],
    );
    for i in 0..n as usize {
        expected[i] = (0..k as usize).fold(0., |v, j| a[j].mul_add(w[i * k as usize + j], v));
    }
    let mut actual = vec![0.; 192];
    cu!(cuMemcpyDtoH_v2(actual.as_mut_ptr(), po, actual.len() * 4));
    assert_eq!(actual, expected, "optimized gemv_f32 mismatch on V100");
    cu!(cuMemFree_v2(po));
    cu!(cuMemFree_v2(pa));
    cu!(cuMemFree_v2(pw));
    cu!(cuCtxDestroy_v2(ctx));
}
