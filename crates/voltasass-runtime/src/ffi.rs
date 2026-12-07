//! C17 ABI. See `include/voltasass.h` for descriptor and lifetime contracts.
#![allow(non_camel_case_types)]
use crate::{
    cubin_sha256, CudaContext, CudaDriver, CudaFunction, DeviceInfo, KernelRecord, RuntimeError,
};
use std::{
    ffi::c_void,
    mem::size_of,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};
pub use voltasass_core::VS_ABI_VERSION;
pub const VS_OK: i32 = 0;
pub const VS_ERR_INVALID_ARG: i32 = 1;
pub const VS_ERR_ABI_MISMATCH: i32 = 2;
pub const VS_ERR_UNSUPPORTED: i32 = 3;
pub const VS_ERR_NO_SM70_DEVICE: i32 = 4;
pub const VS_ERR_CUDA: i32 = 5;
pub const VS_ERR_WORKSPACE_TOO_SMALL: i32 = 6;
pub const VS_ERR_INTERNAL: i32 = 7;
type F<T> = Result<T, i32>;
pub type vs_stream = *mut c_void;
pub struct vs_context {
    ctx: CudaContext,
    info: DeviceInfo,
}
pub struct vs_weight {
    ctx: CudaContext,
    desc: vs_weight_desc,
}
pub struct vs_plan {
    kernel: CudaFunction,
    record: KernelRecord,
    weight: u64,
    shape: [u64; 3],
    c_dtype: u32,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    workspace: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vs_context_desc {
    pub abi_version: u32,
    pub struct_size: u32,
    pub device_ordinal: i32,
    pub precision_policy: u32,
    pub borrowed_context: *mut c_void,
    pub registry_hash: [u8; 32],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vs_tensor {
    pub abi_version: u32,
    pub struct_size: u32,
    pub dtype: u32,
    pub rank: u32,
    pub device_address: u64,
    pub dims: [u64; 4],
    pub strides_bytes: [i64; 4],
}
#[repr(C)]
pub struct vs_workspace {
    pub abi_version: u32,
    pub struct_size: u32,
    pub size_bytes: u64,
    pub alignment_bytes: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vs_weight_desc {
    pub abi_version: u32,
    pub struct_size: u32,
    pub source_hash: [u8; 32],
    pub logical_shape: [u64; 2],
    pub physical_shape: [u64; 2],
    pub dtype: u32,
    pub quant_kind: u32,
    pub layout_id: u32,
    pub layout_version: u32,
    pub ownership: u32,
    pub reserved: u32,
    pub device_address: u64,
    pub size_bytes: u64,
}
#[repr(C)]
pub struct vs_gemm_desc {
    pub abi_version: u32,
    pub struct_size: u32,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub a_dtype: u32,
    pub c_dtype: u32,
    pub a_stride_bytes: i64,
    pub c_stride_bytes: i64,
    pub weight: *const vs_weight,
    pub alpha: f32,
    pub beta: f32,
    pub epilogue: u32,
    pub shared_bytes: u32,
    pub cubin: *const u8,
    pub cubin_bytes: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub workspace_bytes: u64,
}
#[repr(C)]
pub struct vs_bindings {
    pub abi_version: u32,
    pub struct_size: u32,
    pub a: vs_tensor,
    pub c: vs_tensor,
    pub workspace_bytes: u64,
    pub request_lengths_address: u64,
    pub error_buffer_address: u64,
}
#[repr(C)]
pub struct vs_device_info {
    pub abi_version: u32,
    pub struct_size: u32,
    pub ordinal: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub max_shared_per_sm: i32,
    pub total_mem_bytes: u64,
    pub name: [u8; 256],
}
#[repr(C)]
pub struct vs_kernel_info {
    pub abi_version: u32,
    pub struct_size: u32,
    pub sha256: [u8; 32],
    pub reg_count: u32,
    pub static_shared_bytes: u32,
    pub dynamic_shared_bytes: u32,
    pub max_threads_per_block: u32,
}

fn status(e: RuntimeError) -> i32 {
    match e {
        RuntimeError::InvalidArg(_) => VS_ERR_INVALID_ARG,
        RuntimeError::NoSm70Device | RuntimeError::Cuda { code: 100, .. } => VS_ERR_NO_SM70_DEVICE,
        _ => VS_ERR_CUDA,
    }
}
fn check(ok: bool, err: i32) -> F<()> {
    if ok {
        Ok(())
    } else {
        Err(err)
    }
}
unsafe fn live<'a, T>(p: *const T) -> F<&'a T> {
    check(!p.is_null() && p.is_aligned(), VS_ERR_INVALID_ARG)?;
    Ok(&*p)
}
// Only read the two initialized prefix words before deciding the rest fits.
unsafe fn header<T>(p: *const T) -> F<()> {
    check(!p.is_null() && p.is_aligned(), VS_ERR_INVALID_ARG)?;
    let h = p.cast::<u32>();
    check(
        h.read() == VS_ABI_VERSION && h.add(1).read() as usize >= size_of::<T>(),
        VS_ERR_ABI_MISMATCH,
    )
}
unsafe fn desc<'a, T>(p: *const T) -> F<&'a T> {
    header(p)?;
    Ok(&*p)
}
unsafe fn clear<T>(p: *mut *mut T) -> F<()> {
    check(!p.is_null() && p.is_aligned(), VS_ERR_INVALID_ARG)?;
    p.write(ptr::null_mut());
    Ok(())
}
fn boundary(f: impl FnOnce() -> F<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => VS_OK,
        Ok(Err(code)) => code,
        Err(_) => VS_ERR_INTERNAL,
    }
}
macro_rules! export {
    ($name:ident($($arg:ident:$ty:ty),*) $body:block) => {
        /// # Safety
        /// All non-null arguments must obey the memory and lifetime contracts in `voltasass.h`.
        #[no_mangle]
        pub unsafe extern "C" fn $name($($arg:$ty),*)->i32 {boundary(|| $body)}
    };
}
export!(vs_context_create(d:*const vs_context_desc,out:*mut *mut vs_context) {
    clear(out)?;let d=desc(d)?;
    check(d.device_ordinal>=-1,VS_ERR_INVALID_ARG)?;
    check(d.precision_policy==0 && d.registry_hash==[0;32],VS_ERR_UNSUPPORTED)?;
    let driver=CudaDriver::load().map_err(status)?;
    let info=if d.device_ordinal==-1 {driver.find_sm70_device()} else {
        check(d.device_ordinal<driver.device_count().map_err(status)?,VS_ERR_INVALID_ARG)?;
        driver.device_info(d.device_ordinal)
    }.map_err(status)?;
    check((info.sm_major,info.sm_minor)==(7,0),VS_ERR_NO_SM70_DEVICE)?;
    let ctx=if d.borrowed_context.is_null(){driver.retain_primary(info.ordinal)}else{driver.borrow_context(d.borrowed_context,info.ordinal)}.map_err(status)?;
    out.write(Box::into_raw(Box::new(vs_context{ctx,info})));Ok(())
});
export!(vs_context_get_device_info(context:*const vs_context,out:*mut vs_device_info) {
    header(out)?;let d=&live(context)?.info;let mut name=[0;256];
    let n=d.name.len().min(255);name[..n].copy_from_slice(&d.name.as_bytes()[..n]);
    out.write(vs_device_info{abi_version:VS_ABI_VERSION,struct_size:size_of::<vs_device_info>() as u32,ordinal:d.ordinal,sm_major:d.sm_major,sm_minor:d.sm_minor,multiprocessor_count:d.multiprocessor_count,max_shared_per_sm:d.max_shared_per_sm,total_mem_bytes:d.total_mem_bytes as u64,name});Ok(())
});
fn byte_count(rows: u64, cols: u64, elem: u64) -> F<u64> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(elem))
        .ok_or(VS_ERR_INVALID_ARG)
}
export!(vs_context_supports_graphs(context:*const vs_context,out:*mut u32) {
    check(!out.is_null() && out.is_aligned(),VS_ERR_INVALID_ARG)?;
    out.write(u32::from(live(context)?.ctx.supports_graphs()));Ok(())
});
fn span(base: u64, bytes: u64, align: u64) -> F<std::ops::Range<u64>> {
    check(
        base != 0 && base % align == 0 && bytes != 0,
        VS_ERR_INVALID_ARG,
    )?;
    Ok(base..base.checked_add(bytes).ok_or(VS_ERR_INVALID_ARG)?)
}
export!(vs_weight_create(context:*mut vs_context,d:*const vs_weight_desc,out:*mut *mut vs_weight) {
    clear(out)?;let ctx=&live(context)?.ctx;let d=desc(d)?;
    check(d.reserved==0 && !d.logical_shape.contains(&0),VS_ERR_INVALID_ARG)?;
    check(d.ownership==0 && d.dtype==0 && d.quant_kind==0 && d.layout_id==0 && d.layout_version==1 && d.physical_shape==d.logical_shape,VS_ERR_UNSUPPORTED)?;
    span(d.device_address,d.size_bytes,2)?;
    check(d.size_bytes>=byte_count(d.logical_shape[0],d.logical_shape[1],2)?,VS_ERR_INVALID_ARG)?;
    out.write(Box::into_raw(Box::new(vs_weight{ctx:ctx.clone(),desc:*d})));Ok(())
});
export!(vs_plan_create(context:*mut vs_context,d:*const vs_gemm_desc,out:*mut *mut vs_plan) {
    clear(out)?;let ctx=&live(context)?.ctx;let d=desc(d)?;let w=live(d.weight)?;
    check(w.ctx.as_raw()==ctx.as_raw() && w.desc.logical_shape==[d.n,d.k] && ![d.m,d.n,d.k].contains(&0),VS_ERR_INVALID_ARG)?;
    check(d.a_dtype==0 && d.c_dtype<=1 && d.alpha==1. && d.beta==0. && d.epilogue==0,VS_ERR_UNSUPPORTED)?;
    let csize=2<<d.c_dtype;
    byte_count(d.m,d.k,2)?;byte_count(d.m,d.n,csize)?;
    check(u64::try_from(d.a_stride_bytes)==Ok(byte_count(1,d.k,2)?) && u64::try_from(d.c_stride_bytes)==Ok(byte_count(1,d.n,csize)?),VS_ERR_UNSUPPORTED)?;
    check(!d.cubin.is_null(),VS_ERR_UNSUPPORTED)?;
    check(d.cubin_bytes>=64 && d.cubin_bytes<=isize::MAX as u64 && !d.grid.contains(&0) && !d.block.contains(&0),VS_ERR_INVALID_ARG)?;
    let image=std::slice::from_raw_parts(d.cubin,d.cubin_bytes as usize);
    check(image[48]==70,VS_ERR_UNSUPPORTED)?;
    let kernel=ctx.load_trusted_cubin(image).and_then(|m|m.get_function("vs_gemm_v1")).map_err(status)?;
    if d.shared_bytes>0 {kernel.set_max_dynamic_shared_bytes(i32::try_from(d.shared_bytes).map_err(|_|VS_ERR_INVALID_ARG)?).map_err(status)?;}
    let record=KernelRecord::inspect("vs_gemm_v1".into(),cubin_sha256(image),&kernel,d.shared_bytes,None).map_err(status)?;
    out.write(Box::into_raw(Box::new(vs_plan{kernel,record,weight:w.desc.device_address,shape:[d.m,d.n,d.k],c_dtype:d.c_dtype,grid:d.grid,block:d.block,shared:d.shared_bytes,workspace:d.workspace_bytes})));Ok(())
});
export!(vs_plan_get_kernel_info(p:*const vs_plan,out:*mut vs_kernel_info) {
    header(out)?; let r=&live(p)?.record;
    out.write(vs_kernel_info {abi_version:VS_ABI_VERSION, struct_size:size_of::<vs_kernel_info>() as u32,
        sha256:r.sha256, reg_count:r.reg_count, static_shared_bytes:r.static_shared_bytes,
        dynamic_shared_bytes:r.dynamic_shared_bytes,max_threads_per_block:r.max_threads_per_block});Ok(())
});
export!(vs_plan_workspace(p:*const vs_plan,out:*mut vs_workspace) {
    let p=live(p)?;header(out)?;out.write(vs_workspace{abi_version:VS_ABI_VERSION,struct_size:size_of::<vs_workspace>() as u32,size_bytes:p.workspace,alignment_bytes:if p.workspace>0 {256} else {1},reserved:0});Ok(())
});
fn tensor(t: &vs_tensor, rows: u64, cols: u64, dt: u32) -> F<std::ops::Range<u64>> {
    unsafe { header(t)? };
    let elem = 2 << dt;
    check(
        t.rank == 2
            && t.dims[..2] == [rows, cols]
            && t.dtype == dt
            && t.strides_bytes[1] == elem as i64
            && u64::try_from(t.strides_bytes[0]) == Ok(byte_count(1, cols, elem)?),
        VS_ERR_INVALID_ARG,
    )?;
    span(t.device_address, byte_count(rows, cols, elem)?, elem)
}
export!(vs_execute_async(p:*const vs_plan,b:*const vs_bindings,workspace_address:u64,stream:vs_stream) {
    let p=live(p)?;let b=desc(b)?;let [m,n,k]=p.shape;
    let a=tensor(&b.a,m,k,0)?;let c=tensor(&b.c,m,n,p.c_dtype)?;let w=span(p.weight,byte_count(n,k,2)?,2)?;
    let disjoint=|x:&std::ops::Range<u64>,y:&std::ops::Range<u64>| x.end<=y.start || y.end<=x.start;
    check(disjoint(&a,&c) && disjoint(&w,&c),VS_ERR_INVALID_ARG)?;
    check(b.request_lengths_address==0 && b.error_buffer_address==0,VS_ERR_UNSUPPORTED)?;
    check(b.workspace_bytes>=p.workspace,VS_ERR_WORKSPACE_TOO_SMALL)?;
    if p.workspace>0 {let ws=span(workspace_address,p.workspace,256)?;check([&a,&c,&w].iter().all(|x|disjoint(x,&ws)),VS_ERR_INVALID_ARG)?;}
    let mut values=[a.start,w.start,c.start,m,n,k,workspace_address];
    let mut args=values.each_mut().map(|v|(v as *mut u64).cast());
    p.kernel.launch(p.grid,p.block,p.shared,stream,&mut args).map_err(status)
});
macro_rules! destroy {($name:ident,$ty:ty)=>{export!($name(p:*mut $ty){check(!p.is_null()&&p.is_aligned(),VS_ERR_INVALID_ARG)?;drop(Box::from_raw(p));Ok(())});}}
destroy!(vs_context_destroy, vs_context);
destroy!(vs_plan_destroy, vs_plan);
destroy!(vs_weight_destroy, vs_weight);
