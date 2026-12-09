//! Context-local caches. Populate at plan creation; `get` performs no driver work.
pub use voltasass_core::sha256::sha256 as cubin_sha256;
use crate::{CudaContext, CudaFunction, CudaGraphExec, CudaModule, CudaStream, RuntimeError};
use std::collections::{hash_map::Entry, HashMap};

/// Qualified metadata for one entry point and launch configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelRecord {
    pub name: String,
    pub sha256: [u8; 32],
    pub reg_count: u32,
    pub static_shared_bytes: u32,
    /// Requested launch size, not the device's opt-in shared-memory limit.
    pub dynamic_shared_bytes: u32,
    pub max_threads_per_block: u32,
    pub measured_median_us: Option<f64>,
}
impl KernelRecord {
    pub(crate) fn inspect(
        name: String,
        sha256: [u8; 32],
        function: &CudaFunction,
        dynamic_shared_bytes: u32,
        measured_median_us: Option<f64>,
    ) -> Result<Self, RuntimeError> {
        let attr = |id| {
            u32::try_from(function.attribute(id)?)
                .map_err(|_| RuntimeError::InvalidArg("negative kernel attribute"))
        };
        Ok(Self {
            name,
            sha256,
            reg_count: attr(4)?,
            static_shared_bytes: attr(1)?,
            max_threads_per_block: attr(0)?,
            dynamic_shared_bytes,
            measured_median_us,
        })
    }
}

pub struct RegisteredKernel {
    pub record: KernelRecord,
    pub function: CudaFunction,
}
pub struct KernelRegistry {
    ctx: CudaContext,
    entries: HashMap<String, RegisteredKernel>,
    modules: HashMap<[u8; 32], CudaModule>,
}
impl KernelRegistry {
    pub fn new(ctx: &CudaContext) -> Self {
        Self {
            ctx: ctx.clone(),
            entries: HashMap::new(),
            modules: HashMap::new(),
        }
    }
    pub fn get(&self, dispatch_key: &str) -> Option<&RegisteredKernel> {
        self.entries.get(dispatch_key)
    }
    /// Check bytes against a trusted manifest *before* loading. A dispatch key
    /// cannot silently select a different artifact/geometry after warmup.
    pub fn register(
        &mut self,
        dispatch_key: &str,
        record: KernelRecord,
        image: &[u8],
    ) -> Result<&RegisteredKernel, RuntimeError> {
        if dispatch_key.is_empty()
            || record.name.is_empty()
            || record
                .measured_median_us
                .is_some_and(|t| !t.is_finite() || t < 0.)
        {
            return Err(RuntimeError::InvalidArg("invalid kernel record"));
        }
        if cubin_sha256(image) != record.sha256 {
            return Err(RuntimeError::InvalidArg("CUBIN SHA-256 mismatch"));
        }
        if image.get(48) != Some(&70) {
            return Err(RuntimeError::InvalidArg("expected sm_70 CUBIN"));
        }
        match self.entries.entry(dispatch_key.to_owned()) {
            Entry::Occupied(e) if e.get().record == record => Ok(e.into_mut()),
            Entry::Occupied(_) => Err(RuntimeError::InvalidArg("conflicting kernel dispatch key")),
            Entry::Vacant(e) => {
                let module = match self.modules.get(&record.sha256) {
                    Some(module) => module.clone(),
                    None => self.ctx.load_cubin(image)?,
                };
                let function = module.get_function(&record.name)?;
                if KernelRecord::inspect(
                    record.name.clone(),
                    record.sha256,
                    &function,
                    record.dynamic_shared_bytes,
                    record.measured_median_us,
                )? != record
                {
                    return Err(RuntimeError::InvalidArg(
                        "kernel resource footprint mismatch",
                    ));
                }
                let dyn_bytes = i32::try_from(record.dynamic_shared_bytes)
                    .map_err(|_| RuntimeError::InvalidArg("dynamic shared size overflow"))?;
                if dyn_bytes > 0 && dyn_bytes > function.attribute(8)? {
                    function.set_max_dynamic_shared_bytes(dyn_bytes)?;
                }
                self.modules.entry(record.sha256).or_insert(module);
                Ok(e.insert(RegisteredKernel { record, function }))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphBucketKey {
    pub active_batch: u32,
    pub seq_bucket: u32,
    pub layout_hash: u64,
    pub precision_mode: u32,
}
/// Use one cache per context and set of stable device bindings. A shape key
/// alone does not rebind captured pointers. Drop/rebuild on binding changes.
pub struct GraphBucketCache {
    ctx: CudaContext,
    entries: HashMap<GraphBucketKey, CudaGraphExec>,
}
impl GraphBucketCache {
    pub fn new(ctx: &CudaContext) -> Self {
        Self {
            ctx: ctx.clone(),
            entries: HashMap::new(),
        }
    }
    pub fn get(&self, key: &GraphBucketKey) -> Option<&CudaGraphExec> {
        self.entries.get(key)
    }
    /// On a hit, neither capture nor instantiation nor the callback occurs.
    /// The callback only enqueues work; it must not begin/end capture itself.
    pub fn get_or_capture(
        &mut self,
        key: GraphBucketKey,
        stream: &CudaStream,
        enqueue: impl FnOnce(&CudaStream) -> Result<(), RuntimeError>,
    ) -> Result<&CudaGraphExec, RuntimeError> {
        if stream.context().as_raw() != self.ctx.as_raw() {
            return Err(RuntimeError::InvalidArg("cache/stream context mismatch"));
        }
        match self.entries.entry(key) {
            Entry::Occupied(e) => Ok(e.into_mut()),
            Entry::Vacant(e) => {
                struct Pending<'a>(Option<&'a CudaStream>);
                impl Drop for Pending<'_> {
                    fn drop(&mut self) {
                        if let Some(s) = self.0 {
                            let _ = s.end_capture();
                        }
                    }
                }
                stream.begin_capture()?;
                let mut pending = Pending(Some(stream));
                enqueue(stream)?;
                pending.0.take();
                Ok(e.insert(stream.end_capture()?.instantiate()?))
            }
        }
    }
}
