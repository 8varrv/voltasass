//! Example-local driver entry points for cooperative launch and NVML telemetry.
use std::{
    ffi::{c_char, c_void},
    ptr,
};
use voltasass_runtime::{CudaContext, CudaStream};
type H = *mut c_void;
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
extern "system" {
    fn cuCtxPushCurrent_v2(ctx: H) -> i32;
    fn cuCtxPopCurrent_v2(ctx: *mut H) -> i32;
    fn cuDeviceGetAttribute(value: *mut i32, attr: i32, dev: i32) -> i32;
    fn cuDeviceGetPCIBusId(id: *mut c_char, len: i32, dev: i32) -> i32;
    fn cuModuleLoadData(module: *mut H, data: *const u8) -> i32;
    fn cuModuleUnload(module: H) -> i32;
    fn cuModuleGetFunction(func: *mut H, module: H, name: *const c_char) -> i32;
    fn cuFuncGetAttribute(v: *mut i32, attr: i32, f: H) -> i32;
    fn cuOccupancyMaxActiveBlocksPerMultiprocessor(v: *mut i32, f: H, b: i32, smem: usize) -> i32;
    fn cuLaunchCooperativeKernel(
        f: H,
        g: u32,
        y: u32,
        z: u32,
        b: u32,
        by: u32,
        bz: u32,
        smem: u32,
        s: H,
        args: *mut H,
    ) -> i32;
}
#[cfg_attr(windows, link(name = "nvml", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "nvidia-ml"))]
extern "C" {
    fn nvmlInit_v2() -> i32;
    fn nvmlDeviceGetHandleByPciBusId_v2(id: *const c_char, h: *mut H) -> i32;
    fn nvmlDeviceGetClockInfo(h: H, kind: u32, value: *mut u32) -> i32;
    fn nvmlDeviceGetCurrentClocksThrottleReasons(h: H, value: *mut u64) -> i32;
    fn nvmlDeviceGetEnforcedPowerLimit(h: H, value: *mut u32) -> i32;
    fn nvmlShutdown() -> i32;
}
fn ok(rc: i32) {
    assert_eq!(rc, 0, "CUDA/NVML return code");
}
pub struct Session {
    _ctx: CudaContext,
    device: H,
    sms: i32,
}
impl Session {
    pub fn new(ctx: &CudaContext, dev: i32) -> Self {
        unsafe {
            ok(cuCtxPushCurrent_v2(ctx.as_raw()));
            let attr = |a| {
                let mut val = 0;
                ok(cuDeviceGetAttribute(&mut val, a, dev));
                val
            };
            assert_eq!(attr(95), 1, "device must support cooperative launch");
            let sms = attr(16);
            assert_eq!(sms, 80);
            let mut bus = [0; 32];
            ok(cuDeviceGetPCIBusId(bus.as_mut_ptr(), 32, dev));
            ok(nvmlInit_v2());
            let mut device = ptr::null_mut();
            ok(nvmlDeviceGetHandleByPciBusId_v2(bus.as_ptr(), &mut device));
            Self {
                _ctx: ctx.clone(),
                device,
                sms,
            }
        }
    }
    pub fn sample(&self) -> (u32, u64, u32) {
        unsafe {
            let (mut clock, mut reasons, mut power) = (0, 0, 0);
            ok(nvmlDeviceGetClockInfo(self.device, 1, &mut clock));
            ok(nvmlDeviceGetCurrentClocksThrottleReasons(
                self.device,
                &mut reasons,
            ));
            ok(nvmlDeviceGetEnforcedPowerLimit(self.device, &mut power));
            (clock, reasons, power)
        }
    }
    pub fn load(&self, bytes: &[u8], layers: usize) -> Cooperative<'_> {
        unsafe {
            let mut module = ptr::null_mut();
            ok(cuModuleLoadData(&mut module, bytes.as_ptr()));
            let mut f = ptr::null_mut();
            ok(cuModuleGetFunction(&mut f, module, c"mpk_ffn".as_ptr()));
            let mut active = 0;
            ok(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &mut active,
                f,
                128,
                0,
            ));
            let mut regs = 0;
            ok(cuFuncGetAttribute(&mut regs, 4, f));
            assert!(active >= 2);
            let capacity = (active * self.sms) as u32;
            let grid = 320.min(capacity);
            println!(
                "resident regs={regs} blocks_per_sm={active} sm={} grid={grid}",
                self.sms
            );
            Cooperative {
                module,
                f,
                _session: self,
                arg_count: layers * 9 + 2,
                grid,
                capacity,
            }
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            nvmlShutdown();
            cuCtxPopCurrent_v2(&mut ptr::null_mut());
        }
    }
}
pub struct Cooperative<'a> {
    module: H,
    f: H,
    _session: &'a Session,
    arg_count: usize,
    pub grid: u32,
    capacity: u32,
}
impl Cooperative<'_> {
    pub unsafe fn launch(&self, stream: &CudaStream, args: &mut [H]) {
        assert!(self.grid > 0 && self.grid <= self.capacity.min(320));
        assert_eq!(args.len(), self.arg_count);
        assert_eq!(*args[self.arg_count - 1].cast::<u32>(), self.grid);
        ok(cuLaunchCooperativeKernel(
            self.f,
            self.grid,
            1,
            1,
            128,
            1,
            1,
            0,
            stream.as_raw(),
            args.as_mut_ptr(),
        ));
    }
}
impl Drop for Cooperative<'_> {
    fn drop(&mut self) {
        unsafe {
            cuModuleUnload(self.module);
        }
    }
}
