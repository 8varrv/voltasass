//! Example-local driver entry points for occupancy and NVML telemetry.
use std::{
    ffi::{c_char, c_void},
    ptr,
};
use voltasass_runtime::CudaContext;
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
    fn cuOccupancyMaxActiveBlocksPerMultiprocessor(v: *mut i32, f: H, b: i32, smem: usize) -> i32;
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
    pub fn occupancy(&self, bytes: &[u8], name: &str) -> i32 {
        let name = std::ffi::CString::new(name).unwrap();
        unsafe {
            let mut module = ptr::null_mut();
            ok(cuModuleLoadData(&mut module, bytes.as_ptr()));
            let mut f = ptr::null_mut();
            ok(cuModuleGetFunction(&mut f, module, name.as_ptr()));
            let mut active = 0;
            ok(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &mut active,
                f,
                128,
                0,
            ));
            ok(cuModuleUnload(module));
            active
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
