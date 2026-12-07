//! The runtime owns both handles but currently exposes no public stream
//! context query. Resolve this single driver call locally until it does.
use std::{
    ffi::{c_char, c_void},
    ptr,
};
use voltasass_runtime::{CudaContext, CudaStream, RuntimeError};

type Handle = *mut c_void;
type StreamGetCtx = unsafe extern "system" fn(Handle, *mut Handle) -> i32;

pub fn check_context(ctx: &CudaContext, stream: &CudaStream) -> Result<(), RuntimeError> {
    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: Handle, flags: u32) -> Handle;
        fn GetProcAddress(module: Handle, name: *const c_char) -> Handle;
        fn FreeLibrary(module: Handle) -> i32;
    }
    #[cfg(target_os = "linux")]
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> Handle;
        fn dlsym(lib: Handle, name: *const c_char) -> Handle;
        fn dlclose(lib: Handle) -> i32;
    }
    // Resolve from the installed driver, never from the working directory
    // on Windows. Balance the extra loader reference after the call.
    unsafe {
        #[cfg(windows)]
        let lib = LoadLibraryExA(c"nvcuda.dll".as_ptr(), ptr::null_mut(), 0x800); // SEARCH_SYSTEM32
        #[cfg(target_os = "linux")]
        let lib = dlopen(c"libcuda.so.1".as_ptr(), 2 | 4); // RTLD_NOW|RTLD_NOLOAD
        if lib.is_null() {
            return Err(RuntimeError::Loader("CUDA driver not loaded".into()));
        }
        #[cfg(windows)]
        let sym = GetProcAddress(lib, c"cuStreamGetCtx".as_ptr());
        #[cfg(target_os = "linux")]
        let sym = dlsym(lib, c"cuStreamGetCtx".as_ptr());
        let mut owner = ptr::null_mut();
        let ok = !sym.is_null()
            && std::mem::transmute::<Handle, StreamGetCtx>(sym)(stream.as_raw(), &mut owner) == 0;
        #[cfg(windows)]
        FreeLibrary(lib);
        #[cfg(target_os = "linux")]
        dlclose(lib);
        if ok && owner == ctx.as_raw() {
            Ok(())
        } else {
            Err(RuntimeError::InvalidArg("cannot validate stream context"))
        }
    }
}
