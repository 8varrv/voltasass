//! Late-bound CUDA driver. Context switches are scoped to each operation.
use std::{
    ffi::{c_char, c_void, CStr, CString},
    fmt, mem, ptr,
    sync::Arc,
};
type H = *mut c_void;
type R<T> = Result<T, RuntimeError>;
#[derive(Debug)]
pub enum RuntimeError {
    Loader(String),
    Cuda {
        operation: &'static str,
        code: i32,
        detail: String,
    },
    NoSm70Device,
    InvalidArg(&'static str),
}
impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for RuntimeError {}

#[cfg(windows)]
mod os {
    use super::*;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemDirectoryA(buf: *mut u8, n: u32) -> u32;
        fn LoadLibraryA(name: *const u8) -> H;
        pub(super) fn GetProcAddress(lib: H, name: *const c_char) -> H;
        fn FreeLibrary(lib: H) -> i32;
    }
    pub(super) unsafe fn open() -> H {
        // Never search the working directory for a driver.
        let mut buf = [0u8; 32768];
        let n = GetSystemDirectoryA(buf.as_mut_ptr(), buf.len() as u32) as usize;
        let suffix = b"\\nvcuda.dll\0";
        if n == 0 || n + suffix.len() > buf.len() {
            return ptr::null_mut();
        }
        buf[n..n + suffix.len()].copy_from_slice(suffix);
        LoadLibraryA(buf.as_ptr())
    }
    pub(super) unsafe fn sym(lib: H, name: *const c_char) -> H {
        GetProcAddress(lib, name)
    }
    pub(super) unsafe fn close(lib: H) {
        FreeLibrary(lib);
    }
    pub(super) fn error() -> String {
        std::io::Error::last_os_error().to_string()
    }
}
#[cfg(target_os = "linux")]
mod os {
    use super::*;
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> H;
        fn dlsym(lib: H, name: *const c_char) -> H;
        fn dlclose(lib: H) -> i32;
        fn dlerror() -> *const c_char;
    }
    pub(super) unsafe fn open() -> H {
        dlopen(c"libcuda.so.1".as_ptr(), 2)
    }
    pub(super) unsafe fn sym(lib: H, name: *const c_char) -> H {
        dlsym(lib, name)
    }
    pub(super) unsafe fn close(lib: H) {
        dlclose(lib);
    }
    pub(super) fn error() -> String {
        unsafe {
            let e = dlerror();
            if e.is_null() {
                "unknown dl error".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        }
    }
}
struct Library(H);
// OS loader handles can be queried and released on different threads.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { os::close(self.0) }
    }
}
macro_rules! symbols {
    ($($name:ident($($ty:ty),*);)*) => {
        #[allow(non_snake_case, dead_code)]
        struct Api { $($name: unsafe extern "system" fn($($ty),*) -> i32,)* graphs: Option<GraphApi>, _library: Library }
        impl Api {fn load()->R<Self> {unsafe {
            let h=os::open();
            if h.is_null() {return Err(RuntimeError::Loader(os::error()))}
            let lib=Library(h);
            Ok(Self { $($name: {
                let p=os::sym(h,concat!(stringify!($name),"\0").as_ptr().cast());
                if p.is_null() {return Err(RuntimeError::Loader(format!("{}: {}",stringify!($name),os::error())))}
                mem::transmute::<H,unsafe extern "system" fn($($ty),*)->i32>(p)
            },)* graphs: GraphApi::load(h), _library:lib })
        }}}
    }
}
// Graphs are optional: absence of one entry point must not disable eager mode.
type InstantiateFlags = unsafe extern "system" fn(*mut H, H, u64) -> i32;
type InstantiateLegacy = unsafe extern "system" fn(*mut H, H, *mut H, *mut c_char, usize) -> i32;
enum Instantiate {
    Flags(InstantiateFlags),
    Legacy(InstantiateLegacy),
}
#[allow(non_snake_case)]
struct GraphApi {
    cuStreamBeginCapture_v2: unsafe extern "system" fn(H, i32) -> i32,
    cuStreamEndCapture: unsafe extern "system" fn(H, *mut H) -> i32,
    cuStreamIsCapturing: unsafe extern "system" fn(H, *mut i32) -> i32,
    instantiate: Instantiate,
    cuGraphLaunch: unsafe extern "system" fn(H, H) -> i32,
    cuGraphDestroy: unsafe extern "system" fn(H) -> i32,
    cuGraphExecDestroy: unsafe extern "system" fn(H) -> i32,
}
impl GraphApi {
    unsafe fn load(lib: H) -> Option<Self> {
        macro_rules! resolve {
            ($sym:ident, $ty:ty) => {{
                let p = os::sym(lib, concat!(stringify!($sym), "\0").as_ptr().cast());
                (!p.is_null()).then(|| mem::transmute::<H, $ty>(p))
            }};
        }
        Some(Self {
            cuStreamBeginCapture_v2: resolve!(
                cuStreamBeginCapture_v2,
                unsafe extern "system" fn(H, i32) -> i32
            )?,
            cuStreamEndCapture: resolve!(
                cuStreamEndCapture,
                unsafe extern "system" fn(H, *mut H) -> i32
            )?,
            cuStreamIsCapturing: resolve!(
                cuStreamIsCapturing,
                unsafe extern "system" fn(H, *mut i32) -> i32
            )?,
            instantiate: if let Some(f) = resolve!(cuGraphInstantiateWithFlags, InstantiateFlags) {
                Instantiate::Flags(f)
            } else {
                Instantiate::Legacy(
                    resolve!(cuGraphInstantiate_v2, InstantiateLegacy)
                        .or_else(|| resolve!(cuGraphInstantiate, InstantiateLegacy))?,
                )
            },
            cuGraphLaunch: resolve!(cuGraphLaunch, unsafe extern "system" fn(H, H) -> i32)?,
            cuGraphDestroy: resolve!(cuGraphDestroy, unsafe extern "system" fn(H) -> i32)?,
            cuGraphExecDestroy: resolve!(cuGraphExecDestroy, unsafe extern "system" fn(H) -> i32)?,
        })
    }
}
symbols! {
    cuInit(u32); cuDriverGetVersion(*mut i32); cuDeviceGetCount(*mut i32); cuDeviceGet(*mut i32,i32);
    cuDeviceGetName(*mut c_char,i32,i32); cuDeviceGetAttribute(*mut i32,i32,i32); cuDeviceTotalMem_v2(*mut usize,i32);
    cuDevicePrimaryCtxRetain(*mut H,i32); cuDevicePrimaryCtxRelease_v2(i32);
    cuCtxSetCurrent(H); cuCtxPushCurrent_v2(H); cuCtxPopCurrent_v2(*mut H); cuCtxGetCurrent(*mut H); cuCtxGetDevice(*mut i32); cuCtxSynchronize();
    cuMemAlloc_v2(*mut u64,usize); cuMemFree_v2(u64); cuMemcpyHtoD_v2(u64,*const c_void,usize); cuMemcpyDtoH_v2(H,u64,usize);
    cuMemAllocHost_v2(*mut H,usize); cuMemFreeHost(H);
    cuMemcpyDtoDAsync_v2(u64,u64,usize,H); cuMemcpyHtoDAsync_v2(u64,*const c_void,usize,H); cuMemcpyDtoHAsync_v2(H,u64,usize,H); cuMemGetInfo_v2(*mut usize,*mut usize);
    cuModuleLoad(*mut H,*const c_char); cuModuleLoadData(*mut H,*const c_void); cuModuleLoadDataEx(*mut H,*const c_void,u32,*mut i32,*mut H); cuModuleUnload(H); cuModuleGetFunction(*mut H,H,*const c_char);
    cuFuncGetAttribute(*mut i32,i32,H); cuFuncSetAttribute(H,i32,i32); cuLaunchKernel(H,u32,u32,u32,u32,u32,u32,u32,H,*mut H,*mut H);
    cuStreamCreate(*mut H,u32); cuStreamDestroy_v2(H); cuStreamSynchronize(H);
    cuEventCreate(*mut H,u32); cuEventDestroy_v2(H); cuEventRecord(H,H); cuEventSynchronize(H); cuEventElapsedTime(*mut f32,H,H);
    cuGetErrorName(i32,*mut *const c_char); cuGetErrorString(i32,*mut *const c_char);
}
impl Api {
    fn check(&self, op: &'static str, code: i32) -> R<()> {
        if code == 0 {
            return Ok(());
        }
        let detail = [self.cuGetErrorName, self.cuGetErrorString]
            .map(|query| unsafe {
                let mut p = ptr::null();
                if query(code, &mut p) == 0 && !p.is_null() {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                } else {
                    "unknown".into()
                }
            })
            .join(": ");
        Err(RuntimeError::Cuda {
            operation: op,
            code,
            detail,
        })
    }
}
macro_rules! call {
    ($api:expr,$sym:ident($($x:expr),*)) => {{
        let a = &$api;
        a.check(stringify!($sym), unsafe {(a.$sym)($($x),*)})
    }};
}
#[derive(Clone)]
pub struct CudaDriver(Arc<Api>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub total_mem_bytes: usize,
    pub multiprocessor_count: i32,
    pub max_shared_per_sm: i32,
}
impl CudaDriver {
    pub fn load() -> R<Self> {
        let api = Api::load()?;
        call!(api, cuInit(0))?;
        Ok(Self(Arc::new(api)))
    }
    pub fn version(&self) -> R<i32> {
        let mut n = 0;
        call!(self.0, cuDriverGetVersion(&mut n))?;
        Ok(n)
    }
    pub fn device_count(&self) -> R<i32> {
        let mut n = 0;
        call!(self.0, cuDeviceGetCount(&mut n))?;
        Ok(n)
    }
    fn device(&self, ordinal: i32) -> R<i32> {
        let mut d = 0;
        call!(self.0, cuDeviceGet(&mut d, ordinal))?;
        Ok(d)
    }
    pub fn device_info(&self, ordinal: i32) -> R<DeviceInfo> {
        let d = self.device(ordinal)?;
        let attr = |id| {
            let mut v = 0;
            call!(self.0, cuDeviceGetAttribute(&mut v, id, d))?;
            Ok::<_, RuntimeError>(v)
        };
        let mut name = [0u8; 256];
        let mut total = 0;
        call!(self.0, cuDeviceGetName(name.as_mut_ptr().cast(), 256, d))?;
        call!(self.0, cuDeviceTotalMem_v2(&mut total, d))?;
        let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        Ok(DeviceInfo {
            ordinal,
            name: String::from_utf8_lossy(&name[..end]).into_owned(),
            sm_major: attr(75)?,
            sm_minor: attr(76)?,
            total_mem_bytes: total,
            multiprocessor_count: attr(16)?,
            max_shared_per_sm: attr(81)?,
        })
    }
    pub fn find_sm70_device(&self) -> R<DeviceInfo> {
        for i in 0..self.device_count()? {
            let d = self.device_info(i)?;
            if (d.sm_major, d.sm_minor) == (7, 0) {
                return Ok(d);
            }
        }
        Err(RuntimeError::NoSm70Device)
    }
    pub fn current_context(&self) -> R<H> {
        let mut h = ptr::null_mut();
        call!(self.0, cuCtxGetCurrent(&mut h))?;
        Ok(h)
    }
    pub fn retain_primary(&self, ordinal: i32) -> R<CudaContext> {
        let device = self.device(ordinal)?;
        let mut raw = ptr::null_mut();
        call!(self.0, cuDevicePrimaryCtxRetain(&mut raw, device))?;
        Ok(CudaContext(Arc::new(ContextInner {
            api: self.0.clone(),
            raw,
            owner: Some(device),
        })))
    }
    /// # Safety
    /// `raw` must remain a live CUDA context until all derived resources are dropped.
    pub unsafe fn borrow_context(&self, raw: H, ordinal: i32) -> R<CudaContext> {
        if raw.is_null() {
            return Err(RuntimeError::InvalidArg("null context"));
        }
        let ctx = CudaContext(Arc::new(ContextInner {
            api: self.0.clone(),
            raw,
            owner: None,
        }));
        let device = self.device(ordinal)?;
        let _guard = ctx.enter()?;
        let mut current_device = 0;
        call!(self.0, cuCtxGetDevice(&mut current_device))?;
        if device != current_device {
            return Err(RuntimeError::InvalidArg("context device mismatch"));
        }
        Ok(ctx.clone())
    }
}
struct ContextInner {
    api: Arc<Api>,
    raw: H,
    owner: Option<i32>,
}
// CUDA permits a context to be pushed on several distinct thread-local stacks.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}
impl Drop for ContextInner {
    fn drop(&mut self) {
        if let Some(d) = self.owner {
            unsafe {
                (self.api.cuDevicePrimaryCtxRelease_v2)(d);
            }
        }
    }
}
#[derive(Clone)]
pub struct CudaContext(Arc<ContextInner>);
struct Current<'a>(&'a Api, std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped = ptr::null_mut();
        unsafe {
            (self.0.cuCtxPopCurrent_v2)(&mut popped);
        }
    }
}
impl CudaContext {
    pub fn supports_graphs(&self) -> bool {
        self.0.api.graphs.is_some()
    }
    fn graphs(&self) -> R<&GraphApi> {
        self.0
            .api
            .graphs
            .as_ref()
            .ok_or_else(|| RuntimeError::Loader("CUDA graph entry points unavailable".into()))
    }
    fn enter(&self) -> R<Current<'_>> {
        call!(self.0.api, cuCtxPushCurrent_v2(self.0.raw))?;
        Ok(Current(&self.0.api, std::marker::PhantomData))
    }
    pub fn as_raw(&self) -> H {
        self.0.raw
    }
    pub fn synchronize(&self) -> R<()> {
        let _g = self.enter()?;
        call!(self.0.api, cuCtxSynchronize())
    }
    pub fn memory_info(&self) -> R<(usize, usize)> {
        let _g = self.enter()?;
        let (mut f, mut t) = (0, 0);
        call!(self.0.api, cuMemGetInfo_v2(&mut f, &mut t))?;
        Ok((f, t))
    }
    pub fn alloc(&self, bytes: usize) -> R<DeviceBuffer> {
        if bytes == 0 {
            return Err(RuntimeError::InvalidArg("empty allocation"));
        }
        let _g = self.enter()?;
        let mut ptr = 0;
        call!(self.0.api, cuMemAlloc_v2(&mut ptr, bytes))?;
        Ok(DeviceBuffer {
            ctx: self.clone(),
            ptr,
            bytes,
        })
    }
    /// Load a length-bounded native module. The CUDA in-memory loader has no
    /// size parameter; use the file loader for unverified slices so even a
    /// truncated ELF cannot make the driver read past the Rust allocation.
    pub fn load_cubin(&self, image: &[u8]) -> R<CudaModule> {
        use std::{
            fs::OpenOptions,
            io::Write,
            sync::atomic::{AtomicU64, Ordering},
        };
        Self::check_magic(image)?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let path = std::env::temp_dir().join(format!(
            "voltasass-{}-{}.cubin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let name = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| RuntimeError::InvalidArg("NUL in temp path"))?;
        let io_err = |e: std::io::Error| RuntimeError::Loader(e.to_string());
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(io_err)?;
        let _temp = Temp(path);
        file.write_all(image).map_err(io_err)?;
        drop(file);
        let _g = self.enter()?;
        let mut raw = ptr::null_mut();
        call!(self.0.api, cuModuleLoad(&mut raw, name.as_ptr()))?;
        Ok(CudaModule(Arc::new(ModuleInner {
            ctx: self.clone(),
            raw,
        })))
    }
    fn check_magic(image: &[u8]) -> R<()> {
        if image.len() < 64
            || !image.starts_with(b"\x7fELF\x02\x01")
            || image[18..20] != 190u16.to_le_bytes()
        {
            return Err(RuntimeError::InvalidArg(
                "expected ELF64 little-endian CUBIN",
            ));
        }
        Ok(())
    }
    /// Load a known-complete artifact directly from memory (no file I/O).
    /// # Safety
    /// Supply a complete, trusted native CUDA ELF. cuModuleLoadData does not accept a length.
    pub unsafe fn load_trusted_cubin(&self, image: &[u8]) -> R<CudaModule> {
        Self::check_magic(image)?;
        let _g = self.enter()?;
        let mut raw = ptr::null_mut();
        call!(
            self.0.api,
            cuModuleLoadData(&mut raw, image.as_ptr().cast())
        )?;
        Ok(CudaModule(Arc::new(ModuleInner {
            ctx: self.clone(),
            raw,
        })))
    }
    pub fn create_stream(&self) -> R<CudaStream> {
        let _g = self.enter()?;
        let mut raw = ptr::null_mut();
        call!(self.0.api, cuStreamCreate(&mut raw, 1))?;
        Ok(CudaStream {
            ctx: self.clone(),
            raw,
            capture_owned: std::cell::Cell::new(false),
        })
    }
}
/// Types whose entire representation can be copied to and from the GPU.
/// # Safety
/// Every bit pattern must be valid and the type must have no padding or pointers.
pub unsafe trait DeviceScalar: Copy {}
macro_rules! scalars {($($t:ty),*)=>{$(unsafe impl DeviceScalar for $t {})*}}
scalars!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);
/// Reusable page-locked source for stream-ordered uploads.
pub struct PinnedUpload {
    ctx: CudaContext,
    ptr: H,
    bytes: usize,
}

impl PinnedUpload {
    pub fn new(ctx: &CudaContext, bytes: usize) -> R<Self> {
        let _guard = ctx.enter()?;
        let mut ptr = ptr::null_mut();
        call!(ctx.0.api, cuMemAllocHost_v2(&mut ptr, bytes))?;
        Ok(Self { ctx: ctx.clone(), ptr, bytes })
    }

    /// # Safety
    /// Prior uploads from this buffer must have completed. Keep both buffers
    /// alive until the copy completes and submit outside stream capture.
    pub unsafe fn enqueue<T: DeviceScalar>(
        &mut self, data: &[T], dst: &DeviceBuffer, stream: &CudaStream,
    ) -> R<()> {
        let bytes = mem::size_of_val(data);
        if bytes > self.bytes || bytes > dst.bytes
            || self.ctx.as_raw() != dst.ctx.as_raw() || self.ctx.as_raw() != stream.ctx.as_raw()
        {
            return Err(RuntimeError::InvalidArg("invalid pinned upload size or context"));
        }
        let _guard = self.ctx.enter()?;
        unsafe { ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.ptr.cast(), bytes) };
        call!(self.ctx.0.api, cuMemcpyHtoDAsync_v2(dst.ptr, self.ptr, bytes, stream.raw))
    }
}
impl Drop for PinnedUpload {
    fn drop(&mut self) {
        if let Ok(_guard) = self.ctx.enter() {
            unsafe { (self.ctx.0.api.cuMemFreeHost)(self.ptr); }
        }
    }
}

/// Reusable page-locked destination for stream-ordered D2H downloads.
pub struct PinnedDownload {
    ctx: CudaContext,
    ptr: H,
    bytes: usize,
}

impl PinnedDownload {
    pub fn new(ctx: &CudaContext, bytes: usize) -> R<Self> {
        let _guard = ctx.enter()?;
        let mut ptr = ptr::null_mut();
        call!(ctx.0.api, cuMemAllocHost_v2(&mut ptr, bytes))?;
        Ok(Self { ctx: ctx.clone(), ptr, bytes })
    }

    /// Enqueue a stream-ordered device-to-host copy into this page-locked buffer.
    ///
    /// # Safety
    /// Prior reads from this buffer must have completed. Synchronize `stream`
    /// before reading via `as_slice`, and submit outside stream capture.
    pub unsafe fn enqueue_from(
        &mut self, src: &DeviceBuffer, bytes: usize, stream: &CudaStream,
    ) -> R<()> {
        if bytes > self.bytes || bytes > src.bytes
            || self.ctx.as_raw() != src.ctx.as_raw() || self.ctx.as_raw() != stream.ctx.as_raw()
        {
            return Err(RuntimeError::InvalidArg("invalid pinned download size or context"));
        }
        let _guard = self.ctx.enter()?;
        call!(self.ctx.0.api, cuMemcpyDtoHAsync_v2(self.ptr, src.ptr, bytes, stream.raw))
    }

    /// View the downloaded page-locked bytes as a slice of `T` after stream sync.
    ///
    /// # Safety
    /// The caller must ensure the stream copy has completed and `len * size_of::<T>() <= bytes`.
    pub unsafe fn as_slice<T: DeviceScalar>(&self, len: usize) -> &[T] {
        debug_assert!(len * mem::size_of::<T>() <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<T>(), len) }
    }
}

impl Drop for PinnedDownload {
    fn drop(&mut self) {
        if let Ok(_guard) = self.ctx.enter() {
            unsafe { (self.ctx.0.api.cuMemFreeHost)(self.ptr); }
        }
    }
}

pub struct DeviceBuffer {
    ctx: CudaContext,
    ptr: u64,
    bytes: usize,
}
impl DeviceBuffer {
    /// Queue a whole-buffer device copy on the specified stream.
    pub fn copy_on(&self, dst: &Self, stream: &CudaStream) -> R<()> {
        if self.bytes != dst.bytes || self.ctx.as_raw() != dst.ctx.as_raw()
            || self.ctx.as_raw() != stream.ctx.as_raw() {
            return Err(RuntimeError::InvalidArg("device copy size or context mismatch"));
        }
        let _guard = self.ctx.enter()?;
        call!(self.ctx.0.api, cuMemcpyDtoDAsync_v2(dst.ptr, self.ptr, self.bytes, stream.raw))
    }

    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }
    pub fn size_bytes(&self) -> usize {
        self.bytes
    }
    pub fn copy_from<T: DeviceScalar>(&mut self, data: &[T]) -> R<()> {
        let n = mem::size_of_val(data);
        if n > self.bytes {
            return Err(RuntimeError::InvalidArg("copy exceeds allocation"));
        }
        let _g = self.ctx.enter()?;
        call!(
            self.ctx.0.api,
            cuMemcpyHtoD_v2(self.ptr, data.as_ptr().cast(), n)
        )
    }
    pub fn copy_to<T: DeviceScalar>(&self, data: &mut [T]) -> R<()> {
        let n = mem::size_of_val(data);
        if n > self.bytes {
            return Err(RuntimeError::InvalidArg("copy exceeds allocation"));
        }
        let _g = self.ctx.enter()?;
        call!(
            self.ctx.0.api,
            cuMemcpyDtoH_v2(data.as_mut_ptr().cast(), self.ptr, n)
        )
    }
}
impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Ok(_g) = self.ctx.enter() {
            unsafe {
                (self.ctx.0.api.cuMemFree_v2)(self.ptr);
            }
        }
    }
}
struct ModuleInner {
    ctx: CudaContext,
    raw: H,
}
// Module/function handles are context-scoped and may be used on any host thread.
unsafe impl Sync for ModuleInner {}
unsafe impl Send for ModuleInner {}
impl Drop for ModuleInner {
    fn drop(&mut self) {
        if let Ok(_g) = self.ctx.enter() {
            unsafe {
                (self.ctx.0.api.cuModuleUnload)(self.raw);
            }
        }
    }
}
#[derive(Clone)]
pub struct CudaModule(Arc<ModuleInner>);
impl CudaModule {
    pub fn get_function(&self, name: &str) -> R<CudaFunction> {
        let name =
            CString::new(name).map_err(|_| RuntimeError::InvalidArg("NUL in function name"))?;
        let _g = self.0.ctx.enter()?;
        let mut raw = ptr::null_mut();
        call!(
            self.0.ctx.0.api,
            cuModuleGetFunction(&mut raw, self.0.raw, name.as_ptr())
        )?;
        Ok(CudaFunction {
            module: self.0.clone(),
            raw,
        })
    }
}
pub struct CudaFunction {
    module: Arc<ModuleInner>,
    raw: H,
}
impl CudaFunction {
    pub fn get_num_regs(&self) -> R<i32> {
        self.attribute(4)
    }
    pub(crate) fn attribute(&self, attribute: i32) -> R<i32> {
        let ctx = &self.module.ctx;
        let _g = ctx.enter()?;
        let mut n = 0;
        call!(ctx.0.api, cuFuncGetAttribute(&mut n, attribute, self.raw))?;
        Ok(n)
    }
    pub fn set_max_dynamic_shared_bytes(&self, bytes: i32) -> R<()> {
        let ctx = &self.module.ctx;
        let _g = ctx.enter()?;
        call!(ctx.0.api, cuFuncSetAttribute(self.raw, 8, bytes))
    }
    /// # Safety
    /// Arguments must match the kernel parameter ABI, stream must belong to this context,
    /// and all GPU resources must remain valid and correctly ordered through completion.
    /// If capturing, keep the module and referenced memory valid for every replay,
    /// including asynchronous completion of the last launch.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: H,
        args: &mut [H],
    ) -> R<()> {
        let ctx = &self.module.ctx;
        let _g = ctx.enter()?;
        let [x, y, z] = grid;
        let [bx, by, bz] = block;
        call!(
            ctx.0.api,
            cuLaunchKernel(
                self.raw,
                x,
                y,
                z,
                bx,
                by,
                bz,
                shared_bytes,
                stream,
                args.as_mut_ptr(),
                ptr::null_mut()
            )
        )
    }
}
pub struct CudaStream {
    ctx: CudaContext,
    raw: H,
    capture_owned: std::cell::Cell<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureStatus {
    None,
    Active,
    Invalidated,
}
impl CudaStream {
    pub(crate) fn context(&self) -> &CudaContext {
        &self.ctx
    }
    pub fn capture_status(&self) -> R<CaptureStatus> {
        let _g = self.ctx.enter()?;
        let mut status = 0;
        self.ctx.0.api.check("cuStreamIsCapturing", unsafe {
            (self.ctx.graphs()?.cuStreamIsCapturing)(self.raw, &mut status)
        })?;
        match status {
            0 => Ok(CaptureStatus::None),
            1 => Ok(CaptureStatus::Active),
            2 => Ok(CaptureStatus::Invalidated),
            _ => Err(RuntimeError::Loader("unknown CUDA capture status".into())),
        }
    }
    /// Begin thread-local capture on this non-blocking stream.
    pub fn begin_capture(&self) -> R<()> {
        let _g = self.ctx.enter()?;
        self.ctx.0.api.check("cuStreamBeginCapture_v2", unsafe {
            (self.ctx.graphs()?.cuStreamBeginCapture_v2)(self.raw, 1)
        })?;
        self.capture_owned.set(true);
        Ok(())
    }
    pub fn end_capture(&self) -> R<CudaGraph> {
        let _g = self.ctx.enter()?;
        let mut raw = ptr::null_mut();
        let rc = unsafe { (self.ctx.graphs()?.cuStreamEndCapture)(self.raw, &mut raw) };
        self.capture_owned.set(false);
        self.ctx.0.api.check("cuStreamEndCapture", rc)?;
        Ok(CudaGraph {
            ctx: self.ctx.clone(),
            raw,
        })
    }
    pub fn as_raw(&self) -> H {
        self.raw
    }
    pub fn synchronize(&self) -> R<()> {
        let _g = self.ctx.enter()?;
        call!(self.ctx.0.api, cuStreamSynchronize(self.raw))
    }
}
impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.capture_owned.get() {
            let _ = self.end_capture();
        }
        if let Ok(_g) = self.ctx.enter() {
            unsafe {
                (self.ctx.0.api.cuStreamDestroy_v2)(self.raw);
            }
        }
    }
}
pub struct CudaGraph {
    ctx: CudaContext,
    raw: H,
}
impl CudaGraph {
    pub fn instantiate(&self) -> R<CudaGraphExec> {
        let _g = self.ctx.enter()?;
        let mut raw = ptr::null_mut();
        let (op, rc) = unsafe {
            match self.ctx.graphs()?.instantiate {
                Instantiate::Flags(f) => ("cuGraphInstantiateWithFlags", f(&mut raw, self.raw, 0)),
                Instantiate::Legacy(f) => (
                    "cuGraphInstantiate",
                    f(&mut raw, self.raw, ptr::null_mut(), ptr::null_mut(), 0),
                ),
            }
        };
        self.ctx.0.api.check(op, rc)?;
        Ok(CudaGraphExec {
            ctx: self.ctx.clone(),
            raw,
        })
    }
}
impl Drop for CudaGraph {
    fn drop(&mut self) {
        if let (Ok(_g), Ok(api)) = (self.ctx.enter(), self.ctx.graphs()) {
            unsafe {
                (api.cuGraphDestroy)(self.raw);
            }
        }
    }
}
pub struct CudaGraphExec {
    ctx: CudaContext,
    raw: H,
}
impl CudaGraphExec {
    /// Enqueue replay with the addresses captured in the original kernel arguments.
    pub fn launch(&self, stream: &CudaStream) -> R<()> {
        if stream.ctx.as_raw() != self.ctx.as_raw() {
            return Err(RuntimeError::InvalidArg("graph/stream context mismatch"));
        }
        let _g = self.ctx.enter()?;
        self.ctx.0.api.check("cuGraphLaunch", unsafe {
            (self.ctx.graphs()?.cuGraphLaunch)(self.raw, stream.raw)
        })
    }
}
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if let (Ok(_g), Ok(api)) = (self.ctx.enter(), self.ctx.graphs()) {
            unsafe {
                (api.cuGraphExecDestroy)(self.raw);
            }
        }
    }
}
struct Event {
    ctx: CudaContext,
    raw: H,
}
impl Event {
    fn new(ctx: &CudaContext) -> R<Self> {
        let _g = ctx.enter()?;
        let mut raw = ptr::null_mut();
        call!(ctx.0.api, cuEventCreate(&mut raw, 0))?;
        Ok(Self {
            ctx: ctx.clone(),
            raw,
        })
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(_g) = self.ctx.enter() {
            unsafe {
                (self.ctx.0.api.cuEventDestroy_v2)(self.raw);
            }
        }
    }
}
/// Both events are recorded on the same stream. Only the stop event is synchronized.
pub struct CudaTimer<'a> {
    stream: &'a CudaStream,
    start: Event,
    end: Event,
}
impl<'a> CudaTimer<'a> {
    pub fn start(stream: &'a CudaStream) -> R<Self> {
        let ctx = &stream.ctx;
        let start = Event::new(ctx)?;
        let end = Event::new(ctx)?;
        let _g = ctx.enter()?;
        call!(ctx.0.api, cuEventRecord(start.raw, stream.raw))?;
        Ok(Self { stream, start, end })
    }
    pub fn elapsed_ms(self) -> R<f32> {
        let ctx = &self.stream.ctx;
        let _g = ctx.enter()?;
        let mut t = 0.;
        call!(ctx.0.api, cuEventRecord(self.end.raw, self.stream.raw))?;
        call!(ctx.0.api, cuEventSynchronize(self.end.raw))?;
        call!(
            ctx.0.api,
            cuEventElapsedTime(&mut t, self.start.raw, self.end.raw)
        )?;
        Ok(t)
    }
}
