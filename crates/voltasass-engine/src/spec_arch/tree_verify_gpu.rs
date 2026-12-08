//! Native SM70 SASS 2D Tree Attention + GPU KV-Cache Compaction runner
//! and multi-layer auxiliary hidden-state capture hook (`AuxHiddenCapture`)
//! for speculative decoding architectures (Medusa, Hydra, EAGLE-3/3.1, DFlash 2, SuffixDecoding).

use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    rc::Rc,
};
use voltasass_engine::spec_arch::tree_heads::{verify_tree_greedy, DraftTree, TreeVerifyResult};
use voltasass_kernels_attn::{
    build_gqa_tree_verify_attn_f32_cubin, build_kv_compact_f32_cubin,
    build_kv_compact_paged_fp16_cubin, tree_attn::TREE_MAX_NODES, KvCompactionPlan,
};
use voltasass_runtime::{
    CaptureStatus, CudaContext, CudaFunction, CudaGraphExec, CudaStream, CudaTimer, DeviceBuffer,
    DeviceScalar, PinnedUpload, RuntimeError,
};

#[inline]
fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}

fn require_idle_capture(stream: &CudaStream) -> Result<(), RuntimeError> {
    if stream.capture_status()? != CaptureStatus::None {
        return Err(RuntimeError::InvalidArg(
            "operation requires a stream outside CUDA graph capture",
        ));
    }
    Ok(())
}

// Each staging allocation is immutable while queued. The small bounded caches
// synchronize only on eviction or teardown, never on a warm enqueue.
#[derive(Default)]
struct Metadata<T> {
    current: Option<u64>,
    target: Option<DeviceBuffer>,
    entries: Vec<(Vec<T>, PinnedUpload, DeviceBuffer)>,
}

impl<T: DeviceScalar + PartialEq> Metadata<T> {
    fn pointer(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        replay: &mut ReplayCache,
        data: &[T],
    ) -> Result<u64, RuntimeError> {
        let idx = if let Some(i) = self.entries.iter().position(|entry| entry.0 == data) {
            i
        } else {
            if self.entries.len() == 32 {
                stream.synchronize()?;
                self.entries.remove(0);
                self.current = None;
            }
            // A fixed tree-sized target lets different masks and plans share a
            // captured kernel as long as the launch geometry is unchanged.
            let bytes = std::mem::size_of_val(data);
            let capacity = bytes.max(TREE_MAX_NODES as usize * std::mem::size_of::<T>());
            let buf = ctx.alloc(capacity)?;
            let mut pinned = PinnedUpload::new(ctx, bytes)?;
            let values = data.to_vec();
            // Fresh staging retained until the stream drains on eviction or drop.
            unsafe {
                pinned.enqueue(data, &buf, stream)?;
            }
            self.entries.push((values, pinned, buf));
            self.entries.len() - 1
        };
        let source = &self.entries[idx].2;
        if self
            .target
            .as_ref()
            .is_none_or(|t| t.size_bytes() != source.size_bytes())
        {
            let replacement = ctx.alloc(source.size_bytes())?;
            if let Some(old) = &self.target {
                stream.synchronize()?;
                replay.evict_buffer(old.device_ptr());
            }
            self.target = Some(replacement);
            self.current = None;
        }
        let target = self.target.as_ref().unwrap();
        if self.current != Some(source.device_ptr()) {
            source.copy_on(target, stream)?;
            self.current = Some(source.device_ptr());
        }
        let ptr = target.device_ptr();
        Ok(ptr)
    }
}

fn elements(dims: &[usize]) -> Result<usize, RuntimeError> {
    dims.iter()
        .try_fold(1usize, |n, &d| {
            u32::try_from(d).ok().and_then(|_| n.checked_mul(d))
        })
        .filter(|&n| n <= isize::MAX as usize / 4)
        .ok_or(RuntimeError::InvalidArg(
            "tensor exceeds kernel addressing range",
        ))
}

fn fits(buf: &DeviceBuffer, n: usize) -> Result<(), RuntimeError> {
    if buf.size_bytes() / 4 < n {
        return Err(RuntimeError::InvalidArg("device tensor too small"));
    }
    Ok(())
}

struct HostWorkspace {
    inputs: Vec<(PinnedUpload, DeviceBuffer)>,
    out: DeviceBuffer,
    lse: DeviceBuffer,
}
impl HostWorkspace {
    fn new(
        ctx: &CudaContext,
        inputs: &[&[f32]],
        q: usize,
        lse: usize,
    ) -> Result<Self, RuntimeError> {
        let inputs = inputs
            .iter()
            .map(|s| {
                let bytes = std::mem::size_of_val(*s);
                Ok((PinnedUpload::new(ctx, bytes)?, ctx.alloc(bytes)?))
            })
            .collect::<Result<_, RuntimeError>>()?;
        Ok(Self {
            inputs,
            out: ctx.alloc(q * 4)?,
            lse: ctx.alloc(lse * 4)?,
        })
    }
}

#[derive(PartialEq, Eq)]
enum LaunchKey {
    Attention {
        buffers: [u64; 8],
        shape: [u32; 6],
        scale: u32,
    },
    Contiguous {
        buffers: [u64; 4],
        shape: [u32; 4],
    },
    Paged {
        buffers: [u64; 5],
        shape: [u32; 2],
    },
}

struct ReplayCache {
    enabled: bool,
    entries: Vec<(LaunchKey, CudaGraphExec)>,
}

impl ReplayCache {
    fn evict_buffer(&mut self, ptr: u64) {
        self.entries.retain(|(key, _)| {
            let buffers: &[u64] = match key {
                LaunchKey::Attention { buffers, .. } => buffers,
                LaunchKey::Contiguous { buffers, .. } => buffers,
                LaunchKey::Paged { buffers, .. } => buffers,
            };
            !buffers.contains(&ptr)
        });
    }

    fn submit(
        &mut self,
        stream: &CudaStream,
        key: LaunchKey,
        kernel: impl FnOnce() -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        if !self.enabled {
            return kernel();
        }
        if let Some((_, exec)) = self.entries.iter().find(|e| e.0 == key) {
            return exec.launch(stream);
        }
        stream.begin_capture()?;
        let result = kernel();
        let graph = stream.end_capture();
        result?;
        let exec = graph?.instantiate()?;
        if self.entries.len() == 32 {
            self.entries.remove(0);
        }
        exec.launch(stream)?;
        self.entries.push((key, exec));
        Ok(())
    }
}

/// Convert an arbitrary branching [`DraftTree`] (up to 64 nodes) into the
/// 64-bit ancestor bitmask array expected by `gqa_tree_verify_attn_f32`.
///
/// Bit `j` of `masks[i]` is `1` iff node `j` lies on the ancestor chain of
/// node `i` (including `i == j`).
pub fn build_ancestor_masks(tree: &DraftTree) -> Result<Vec<u64>, RuntimeError> {
    let mut masks = [0; TREE_MAX_NODES as usize];
    fill_masks(tree, &mut masks)?;
    Ok(masks[..tree.len()].to_vec())
}

fn fill_masks(
    tree: &DraftTree,
    masks: &mut [u64; TREE_MAX_NODES as usize],
) -> Result<(), RuntimeError> {
    let n = tree.len();
    if n == 0 || n > TREE_MAX_NODES as usize {
        return Err(RuntimeError::InvalidArg(
            "DraftTree node count must be in 1..=64",
        ));
    }

    for (i, node) in tree.nodes().iter().enumerate() {
        let parent_mask = match node.parent {
            None => {
                if i != 0 {
                    return Err(RuntimeError::InvalidArg(
                        "only node 0 may be the DraftTree root",
                    ));
                }
                0u64
            }
            Some(p) => {
                if p >= i {
                    return Err(RuntimeError::InvalidArg(
                        "DraftTree must be topologically ordered (parent < child)",
                    ));
                }
                masks[p]
            }
        };
        masks[i] = parent_mask | (1u64 << i);
    }
    Ok(())
}

/// Output of a single SM70 SASS `gqa_tree_verify_attn_f32` launch.
#[derive(Debug, Clone)]
pub struct TreeAttentionGpuOutput {
    /// Attention output `[hq, num_nodes, head_dim]` (FP32, head-major).
    pub out: Vec<f32>,
    /// Log-sum-exp `[hq, num_nodes]` (FP32, head-major).
    pub lse: Vec<f32>,
    /// Measured GPU stream interval in microseconds.
    pub attn_us: f64,
}

/// End-to-end report from [`GpuTreeVerifyRunner::verify_and_compact_f32`].
#[derive(Debug, Clone)]
pub struct TreeVerifyPipelineReport {
    pub attn: TreeAttentionGpuOutput,
    pub verify: TreeVerifyResult,
    pub compaction: KvCompactionPlan,
    pub new_kv_len: usize,
    pub compact_us: f64,
    pub non_finite_count: usize,
}

/// End-to-end SM70 SASS GPU runner combining:
/// 1. 2D Tree Attention (`gqa_tree_verify_attn_f32`) over any `DraftTree`
/// 2. Greedy longest-accepted-path verification (`verify_tree_greedy`)
/// 3. In-place GPU KV-cache compaction (`kv_compact_f32` & `kv_compact_paged_fp16`)
pub struct GpuTreeVerifyRunner {
    ctx: CudaContext,
    stream: Rc<CudaStream>,
    fn_tree_attn: CudaFunction,
    fn_compact_f32: CudaFunction,
    fn_compact_paged_fp16: CudaFunction,
    d_masks: Metadata<u64>,
    sources: Metadata<u32>,
    destinations: Metadata<u32>,
    replay: ReplayCache,
    workspace: Option<HostWorkspace>,
    page_check: Vec<u32>,
    page_snapshot: Option<(PinnedUpload, DeviceBuffer)>,
}

impl Drop for GpuTreeVerifyRunner {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl GpuTreeVerifyRunner {
    /// Load and compile the three native SM70 SASS CUBINs onto the V100 context.
    pub fn new(ctx: CudaContext) -> Result<Self, RuntimeError> {
        let stream = Rc::new(ctx.create_stream()?);
        let (m_tree, bin_tree) = build_gqa_tree_verify_attn_f32_cubin();
        let fn_tree_attn = ctx.load_cubin(&bin_tree)?.get_function(&m_tree.name)?;

        let (m_cf32, bin_cf32) = build_kv_compact_f32_cubin();
        let fn_compact_f32 = ctx.load_cubin(&bin_cf32)?.get_function(&m_cf32.name)?;

        let (m_cpaged, bin_cpaged) = build_kv_compact_paged_fp16_cubin();
        let fn_compact_paged_fp16 = ctx.load_cubin(&bin_cpaged)?.get_function(&m_cpaged.name)?;

        Ok(Self {
            ctx,
            stream,
            fn_tree_attn,
            fn_compact_f32,
            fn_compact_paged_fp16,
            d_masks: Metadata::default(),
            sources: Metadata::default(),
            destinations: Metadata::default(),
            workspace: None,
            page_check: Vec::new(),
            page_snapshot: None,
            replay: ReplayCache {
                enabled: true,
                entries: Vec::new(),
            },
        })
    }

    /// Select eager submission for profiling the same kernels and metadata.
    pub fn set_replay(&mut self, enabled: bool) -> Result<(), RuntimeError> {
        require_idle_capture(&self.stream)?;
        self.replay.enabled = enabled;
        Ok(())
    }

    pub fn context(&self) -> &CudaContext {
        &self.ctx
    }

    pub fn shared_stream(&self) -> Rc<CudaStream> {
        Rc::clone(&self.stream)
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Launch `gqa_tree_verify_attn_f32` directly on GPU device buffers and return
    /// GPU stream interval in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tree_attention_f32_dev(
        &mut self,
        tree: &DraftTree,
        d_q: &DeviceBuffer,
        d_k_prefix: Option<&DeviceBuffer>,
        d_v_prefix: Option<&DeviceBuffer>,
        d_k_tree: &DeviceBuffer,
        d_v_tree: &DeviceBuffer,
        d_out: &mut DeviceBuffer,
        d_lse: &mut DeviceBuffer,
        hq: usize,
        hkv: usize,
        prefix_len: usize,
        kv_stride: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<f64, RuntimeError> {
        require_idle_capture(&self.stream)?;
        let stream = self.stream.clone();
        let timer = CudaTimer::start(&stream)?;
        self.enqueue_tree_attention_f32_dev(
            tree, d_q, d_k_prefix, d_v_prefix, d_k_tree, d_v_tree, d_out, d_lse, hq, hkv,
            prefix_len, kv_stride, head_dim, scale,
        )?;
        Ok(f64::from(timer.elapsed_ms()?) * 1000.)
    }

    /// Queue work on the runner stream. All buffers must belong to the runner context.
    /// Retain them until the stream completes and order all conflicting accesses on it.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_tree_attention_f32_dev(
        &mut self,
        tree: &DraftTree,
        d_q: &DeviceBuffer,
        d_k_prefix: Option<&DeviceBuffer>,
        d_v_prefix: Option<&DeviceBuffer>,
        d_k_tree: &DeviceBuffer,
        d_v_tree: &DeviceBuffer,
        d_out: &mut DeviceBuffer,
        d_lse: &mut DeviceBuffer,
        hq: usize,
        hkv: usize,
        prefix_len: usize,
        kv_stride: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), RuntimeError> {
        require_idle_capture(&self.stream)?;
        if hq == 0 || hkv == 0 || hq % hkv != 0 {
            return Err(RuntimeError::InvalidArg(
                "hq must be a positive multiple of hkv",
            ));
        }
        if head_dim != 64 && head_dim != 128 {
            return Err(RuntimeError::InvalidArg(
                "gqa_tree_verify_attn_f32 supports head_dim 64 or 128",
            ));
        }
        if kv_stride < prefix_len {
            return Err(RuntimeError::InvalidArg("kv_stride must be >= prefix_len"));
        }

        let mut masks = [0; TREE_MAX_NODES as usize];
        fill_masks(tree, &mut masks)?;
        let num_nodes = tree.len();
        let q_elems = elements(&[hq, num_nodes, head_dim])?;
        let kv_elems = elements(&[hkv, num_nodes, head_dim])?;
        if hq * num_nodes > u32::MAX as usize || hq > i32::MAX as usize {
            return Err(RuntimeError::InvalidArg(
                "attention grid exceeds kernel range",
            ));
        }
        fits(d_q, q_elems)?;
        fits(d_out, q_elems)?;
        fits(d_lse, hq * num_nodes)?;
        fits(d_k_tree, kv_elems)?;
        fits(d_v_tree, kv_elems)?;
        let cache_elems = elements(&[hkv, kv_stride, head_dim])?;
        let prefix_ptr = |buf: Option<&DeviceBuffer>| {
            if prefix_len == 0 {
                return Ok(0);
            }
            let buf = buf.ok_or(RuntimeError::InvalidArg("missing prefix buffer"))?;
            fits(buf, cache_elems)?;
            Ok::<_, RuntimeError>(buf.device_ptr())
        };
        let mut kp_ptr = prefix_ptr(d_k_prefix)?;
        let mut vp_ptr = prefix_ptr(d_v_prefix)?;
        let mut masks_ptr = self.d_masks.pointer(
            &self.ctx,
            &self.stream,
            &mut self.replay,
            &masks[..num_nodes],
        )?;

        let mut q_ptr = d_q.device_ptr();
        let mut kt_ptr = d_k_tree.device_ptr();
        let mut vt_ptr = d_v_tree.device_ptr();
        let mut out_ptr = d_out.device_ptr();
        let mut lse_ptr = d_lse.device_ptr();
        let mut hq_u = hq as u32;
        let mut hkv_u = hkv as u32;
        let mut n_u = num_nodes as u32;
        let mut p_u = prefix_len as u32;
        let mut stride_u = kv_stride as u32;
        let mut d_u = head_dim as u32;
        let mut scale_f = scale;

        let key = LaunchKey::Attention {
            buffers: [
                q_ptr, kp_ptr, vp_ptr, kt_ptr, vt_ptr, masks_ptr, out_ptr, lse_ptr,
            ],
            shape: [hq_u, hkv_u, n_u, p_u, stride_u, d_u],
            scale: scale.to_bits(),
        };
        self.replay.submit(&self.stream, key, || unsafe {
            self.fn_tree_attn.launch(
                [hq_u, n_u, 1],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut [
                    arg(&mut q_ptr),
                    arg(&mut kp_ptr),
                    arg(&mut vp_ptr),
                    arg(&mut kt_ptr),
                    arg(&mut vt_ptr),
                    arg(&mut masks_ptr),
                    arg(&mut out_ptr),
                    arg(&mut lse_ptr),
                    arg(&mut hq_u),
                    arg(&mut hkv_u),
                    arg(&mut n_u),
                    arg(&mut p_u),
                    arg(&mut stride_u),
                    arg(&mut d_u),
                    arg(&mut scale_f),
                ],
            )
        })
    }

    /// Execute in-place GPU KV compaction (`kv_compact_f32`) on contiguous FP32
    /// `[hkv, kv_stride, head_dim]` device buffers and return latency in microseconds.
    pub fn compact_kv_f32_dev(
        &mut self,
        d_k_cache: &mut DeviceBuffer,
        d_v_cache: &mut DeviceBuffer,
        plan: &KvCompactionPlan,
        hkv: usize,
        kv_stride: usize,
        head_dim: usize,
    ) -> Result<f64, RuntimeError> {
        require_idle_capture(&self.stream)?;
        let stream = self.stream.clone();
        let timer = CudaTimer::start(&stream)?;
        self.enqueue_compact_kv_f32_dev(d_k_cache, d_v_cache, plan, hkv, kv_stride, head_dim)?;
        Ok(f64::from(timer.elapsed_ms()?) * 1000.)
    }

    /// Queue work on the runner stream. All buffers must belong to the runner context.
    /// Retain them until the stream completes and order all conflicting accesses on it.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_compact_kv_f32_dev(
        &mut self,
        d_k_cache: &mut DeviceBuffer,
        d_v_cache: &mut DeviceBuffer,
        plan: &KvCompactionPlan,
        hkv: usize,
        kv_stride: usize,
        head_dim: usize,
    ) -> Result<(), RuntimeError> {
        require_idle_capture(&self.stream)?;
        if hkv == 0 || (head_dim != 64 && head_dim != 128) {
            return Err(RuntimeError::InvalidArg(
                "kv_compact_f32 requires hkv > 0 and head_dim 64 or 128",
            ));
        }
        let count = elements(&[hkv, kv_stride, head_dim])?;
        fits(d_k_cache, count)?;
        fits(d_v_cache, count)?;
        if plan
            .src_slots
            .iter()
            .chain(&plan.dst_slots)
            .any(|&s| s as usize >= kv_stride)
        {
            return Err(RuntimeError::InvalidArg("compaction slot exceeds cache"));
        }
        let mut k_ptr = d_k_cache.device_ptr();
        let mut v_ptr = d_v_cache.device_ptr();
        if plan.src_slots.len() != plan.dst_slots.len() || plan.src_slots.len() > u32::MAX as usize
        {
            return Err(RuntimeError::InvalidArg("invalid compaction plan lengths"));
        }
        let mut num_copies = plan.num_copies();
        let (mut src_ptr, mut dst_ptr) = if num_copies == 0 {
            (0u64, 0u64)
        } else {
            (
                self.sources
                    .pointer(&self.ctx, &self.stream, &mut self.replay, &plan.src_slots)?,
                self.destinations.pointer(
                    &self.ctx,
                    &self.stream,
                    &mut self.replay,
                    &plan.dst_slots,
                )?,
            )
        };
        let mut hkv_u = hkv as u32;
        let mut stride_u = kv_stride as u32;
        let mut d_u = head_dim as u32;

        let key = LaunchKey::Contiguous {
            buffers: [k_ptr, v_ptr, src_ptr, dst_ptr],
            shape: [num_copies, hkv_u, stride_u, d_u],
        };
        self.replay.submit(&self.stream, key, || unsafe {
            self.fn_compact_f32.launch(
                [hkv_u, 1, 1],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut [
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut src_ptr),
                    arg(&mut dst_ptr),
                    arg(&mut num_copies),
                    arg(&mut hkv_u),
                    arg(&mut stride_u),
                    arg(&mut d_u),
                ],
            )
        })
    }

    /// Execute in-place GPU KV compaction (`kv_compact_paged_fp16`) on paged FP16
    /// `[pages, hkv, 128, 128]` device buffers through `d_page_table` and return
    /// latency in microseconds.
    pub fn compact_kv_paged_fp16_dev(
        &mut self,
        d_k_pages: &mut DeviceBuffer,
        d_v_pages: &mut DeviceBuffer,
        d_page_table: &DeviceBuffer,
        plan: &KvCompactionPlan,
        hkv: usize,
    ) -> Result<f64, RuntimeError> {
        require_idle_capture(&self.stream)?;
        let stream = self.stream.clone();
        // The safe diagnostic wrapper validates device-provided physical IDs before submission.
        let page_elems = elements(&[hkv, 128, 128])?;
        if page_elems == 0 {
            return Err(RuntimeError::InvalidArg("empty KV page"));
        }
        let pages = d_k_pages.size_bytes().min(d_v_pages.size_bytes()) / 2 / page_elems;
        let slots = plan.src_slots.iter().chain(&plan.dst_slots);
        let snapshot_ptr = if let Some(&last) = slots.clone().max() {
            let needed = last as usize / 128 + 1;
            if needed > d_page_table.size_bytes() / 4 {
                return Err(RuntimeError::InvalidArg("logical page outside table"));
            }
            self.page_check.resize(needed, 0);
            stream.synchronize()?;
            d_page_table.copy_to(&mut self.page_check)?;
            if slots
                .map(|s| self.page_check[*s as usize / 128] as usize)
                .any(|p| p >= pages)
            {
                return Err(RuntimeError::InvalidArg("physical page outside allocation"));
            }
            let bytes = std::mem::size_of_val(self.page_check.as_slice());
            if self
                .page_snapshot
                .as_ref()
                .is_none_or(|(_, d)| d.size_bytes() < bytes)
            {
                let replacement = (PinnedUpload::new(&self.ctx, bytes)?, self.ctx.alloc(bytes)?);
                if let Some((_, old)) = &self.page_snapshot {
                    self.replay.evict_buffer(old.device_ptr());
                }
                self.page_snapshot = Some(replacement);
            }
            let (pinned, device) = self.page_snapshot.as_mut().unwrap();
            // SAFETY: the stream drained above. Both allocations remain owned by the
            // runner, and the kernel reads this exact snapshot on the same stream.
            unsafe { pinned.enqueue(&self.page_check, device, &stream)? };
            device.device_ptr()
        } else {
            0 // An empty plan exits before reading the table.
        };
        let timer = CudaTimer::start(&stream)?;
        self.enqueue_paged(d_k_pages, d_v_pages, snapshot_ptr, plan, hkv)?;
        Ok(f64::from(timer.elapsed_ms()?) * 1000.)
    }

    /// Queue paged compaction with a caller-validated page table.
    ///
    /// # Safety
    /// Referenced page table entries must map to physical pages in both allocations.
    /// All buffers must belong to the runner context and remain live through stream
    /// completion. Order table writes and buffer consumers on the runner stream.
    pub unsafe fn enqueue_compact_kv_paged_fp16_dev(
        &mut self,
        d_k_pages: &mut DeviceBuffer,
        d_v_pages: &mut DeviceBuffer,
        d_page_table: &DeviceBuffer,
        plan: &KvCompactionPlan,
        hkv: usize,
    ) -> Result<(), RuntimeError> {
        require_idle_capture(&self.stream)?;
        if plan
            .src_slots
            .iter()
            .chain(&plan.dst_slots)
            .any(|&s| s as usize / 128 >= d_page_table.size_bytes() / 4)
        {
            return Err(RuntimeError::InvalidArg("logical page outside table"));
        }
        self.enqueue_paged(d_k_pages, d_v_pages, d_page_table.device_ptr(), plan, hkv)
    }

    fn enqueue_paged(
        &mut self,
        d_k_pages: &mut DeviceBuffer,
        d_v_pages: &mut DeviceBuffer,
        mut t_ptr: u64,
        plan: &KvCompactionPlan,
        hkv: usize,
    ) -> Result<(), RuntimeError> {
        let page_elems = elements(&[hkv, 128, 128])?;
        if page_elems == 0
            || d_k_pages.size_bytes() / 2 < page_elems
            || d_v_pages.size_bytes() / 2 < page_elems
        {
            return Err(RuntimeError::InvalidArg(
                "paged compaction buffer too small",
            ));
        }
        let mut k_ptr = d_k_pages.device_ptr();
        let mut v_ptr = d_v_pages.device_ptr();
        if plan.src_slots.len() != plan.dst_slots.len() || plan.src_slots.len() > u32::MAX as usize
        {
            return Err(RuntimeError::InvalidArg("invalid compaction plan lengths"));
        }
        let mut num_copies = plan.num_copies();
        let (mut src_ptr, mut dst_ptr) = if num_copies == 0 {
            (0u64, 0u64)
        } else {
            (
                self.sources
                    .pointer(&self.ctx, &self.stream, &mut self.replay, &plan.src_slots)?,
                self.destinations.pointer(
                    &self.ctx,
                    &self.stream,
                    &mut self.replay,
                    &plan.dst_slots,
                )?,
            )
        };
        let mut hkv_u = hkv as u32;

        let key = LaunchKey::Paged {
            buffers: [k_ptr, v_ptr, t_ptr, src_ptr, dst_ptr],
            shape: [num_copies, hkv_u],
        };
        self.replay.submit(&self.stream, key, || unsafe {
            self.fn_compact_paged_fp16.launch(
                [hkv_u, 1, 1],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut [
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut t_ptr),
                    arg(&mut src_ptr),
                    arg(&mut dst_ptr),
                    arg(&mut num_copies),
                    arg(&mut hkv_u),
                ],
            )
        })
    }

    /// End-to-end GPU tree verification + in-place FP32 KV compaction pipeline:
    /// 1. Stage `k_tree`/`v_tree` into `k_cache`/`v_cache` at `prefix_len..prefix_len + num_nodes`.
    /// 2. Run 1-launch SM70 SASS `gqa_tree_verify_attn_f32` over `prefix + DraftTree`.
    /// 3. Evaluate `predict_argmax(&attn_out, hq, num_nodes, head_dim)` and select the
    ///    longest accepted path via `verify_tree_greedy`.
    /// 4. Build `KvCompactionPlan` and compact `k_cache`/`v_cache` in-place on GPU via
    ///    `kv_compact_f32` so slots `0..prefix_len + accepted_len` match serial decode.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_compact_f32(
        &mut self,
        tree: &DraftTree,
        q: &[f32],
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        k_tree: &[f32],
        v_tree: &[f32],
        hq: usize,
        hkv: usize,
        prefix_len: usize,
        kv_stride: usize,
        head_dim: usize,
        scale: f32,
        predict_argmax: impl FnOnce(&[f32], usize, usize, usize) -> Vec<usize>,
    ) -> Result<TreeVerifyPipelineReport, RuntimeError> {
        require_idle_capture(&self.stream)?;
        let num_nodes = tree.len();
        if num_nodes == 0 || num_nodes > TREE_MAX_NODES as usize {
            return Err(RuntimeError::InvalidArg(
                "DraftTree node count must be in 1..=64",
            ));
        }
        if hq == 0
            || hkv == 0
            || hq % hkv != 0
            || !matches!(head_dim, 64 | 128)
            || prefix_len
                .checked_add(num_nodes)
                .is_none_or(|n| n > kv_stride)
        {
            return Err(RuntimeError::InvalidArg(
                "invalid tree attention geometry or cache capacity",
            ));
        }
        let expected_q = elements(&[hq, num_nodes, head_dim])?;
        let expected_cache = elements(&[hkv, kv_stride, head_dim])?;
        let expected_tree_kv = elements(&[hkv, num_nodes, head_dim])?;
        if q.len() != expected_q
            || k_cache.len() != expected_cache
            || v_cache.len() != expected_cache
            || k_tree.len() != expected_tree_kv
            || v_tree.len() != expected_tree_kv
        {
            return Err(RuntimeError::InvalidArg(
                "tensor shape mismatch in verify_and_compact_f32",
            ));
        }

        // Stage draft-tree K/V into cache slots [prefix_len .. prefix_len + num_nodes).
        for h in 0..hkv {
            for node in 0..num_nodes {
                let dst = (h * kv_stride + prefix_len + node) * head_dim;
                let src = (h * num_nodes + node) * head_dim;
                k_cache[dst..dst + head_dim].copy_from_slice(&k_tree[src..src + head_dim]);
                v_cache[dst..dst + head_dim].copy_from_slice(&v_tree[src..src + head_dim]);
            }
        }

        let inputs: [&[f32]; 5] = [q, k_cache, v_cache, k_tree, v_tree];
        let ws = match self.workspace.take() {
            Some(ws)
                if ws
                    .inputs
                    .iter()
                    .zip(inputs)
                    .all(|((_, d), h)| d.size_bytes() / 4 >= h.len())
                    && ws.out.size_bytes() / 4 >= expected_q
                    && ws.lse.size_bytes() / 4 >= hq * num_nodes =>
            {
                ws
            }
            _ => HostWorkspace::new(&self.ctx, &inputs, expected_q, hq * num_nodes)?,
        };
        // Keep staging alive across errors and callback unwinding. On success the
        // synchronous host adapter has already completed all outstanding copies.
        struct Drain<'a>(&'a mut GpuTreeVerifyRunner, Option<HostWorkspace>);
        impl Drop for Drain<'_> {
            fn drop(&mut self) {
                if self.1.is_some() {
                    let _ = self.0.stream.synchronize();
                }
            }
        }
        let mut guard = Drain(self, Some(ws));
        let runner = &mut *guard.0;
        let ws = guard.1.as_mut().unwrap();
        for ((p, d), host) in ws.inputs.iter_mut().zip(inputs) {
            // The workspace is returned to the pool only after synchronized readback.
            unsafe {
                p.enqueue(host, d, &runner.stream)?;
            }
        }
        let [(_, d_q), (_, d_k_cache), (_, d_v_cache), (_, d_k_tree), (_, d_v_tree)] =
            ws.inputs.as_mut_slice()
        else {
            unreachable!()
        };
        let d_out = &mut ws.out;
        let d_lse = &mut ws.lse;
        let attn_us = runner.launch_tree_attention_f32_dev(
            tree,
            d_q,
            (prefix_len > 0).then_some(d_k_cache),
            (prefix_len > 0).then_some(d_v_cache),
            d_k_tree,
            d_v_tree,
            d_out,
            d_lse,
            hq,
            hkv,
            prefix_len,
            kv_stride,
            head_dim,
            scale,
        )?;

        let mut out = vec![0.0f32; expected_q];
        let mut lse = vec![0.0f32; hq * num_nodes];
        d_out.copy_to(&mut out)?;
        d_lse.copy_to(&mut lse)?;

        let non_finite_count = out.iter().chain(&lse).filter(|v| !v.is_finite()).count();
        let argmax = predict_argmax(&out, hq, num_nodes, head_dim);
        let verify = verify_tree_greedy(tree, &argmax)
            .map_err(|_| RuntimeError::InvalidArg("verify_tree_greedy failed"))?;

        let mut accepted = [0u32; TREE_MAX_NODES as usize];
        for (dst, &idx) in accepted.iter_mut().zip(&verify.accepted_node_indices) {
            *dst = idx as u32;
        }
        let compaction = KvCompactionPlan::from_accepted_path(
            prefix_len as u32,
            &accepted[..verify.accepted_node_indices.len()],
        );
        let compact_us = runner.compact_kv_f32_dev(
            d_k_cache,
            d_v_cache,
            &compaction,
            hkv,
            kv_stride,
            head_dim,
        )?;

        d_k_cache.copy_to(k_cache)?;
        d_v_cache.copy_to(v_cache)?;
        let new_kv_len = prefix_len + verify.accepted_node_indices.len();

        runner.workspace = guard.1.take();
        Ok(TreeVerifyPipelineReport {
            attn: TreeAttentionGpuOutput { out, lse, attn_us },
            verify,
            compaction,
            new_kv_len,
            compact_us,
            non_finite_count,
        })
    }
}

// ---------------------------------------------------------------------------
// AuxHiddenCapture: Multi-layer target hidden state hook (DFlash 2 / EAGLE-3.1)
// ---------------------------------------------------------------------------

/// Shared multi-layer hidden-state capture buffer and hook for extracting target
/// intermediate layer representations at `aux_layer_ids` to feed into DFlash 2
/// (`target_layer_ids`) or EAGLE-3.1 (`aux_layer_ids`).
pub struct AuxHiddenCapture {
    aux_layer_ids: Vec<usize>,
    hidden_size: usize,
    max_tokens: usize,
    host_buffers: Vec<RefCell<Vec<f32>>>,
    host_stale: Vec<Cell<bool>>,
    pinned_busy: Vec<Cell<bool>>,
    pinned: Vec<PinnedUpload>,
    stream: Option<Rc<CudaStream>>,
    copy: Option<CudaFunction>,
    device_buffers: Vec<DeviceBuffer>,
    captured_counts: Vec<usize>,
}

impl Drop for AuxHiddenCapture {
    fn drop(&mut self) {
        if let Some(stream) = &self.stream {
            let _ = stream.synchronize();
        }
    }
}

impl AuxHiddenCapture {
    /// Create a host-backed capture buffer for the requested target layer indices.
    pub fn new(
        aux_layer_ids: Vec<usize>,
        hidden_size: usize,
        max_tokens: usize,
    ) -> Result<Self, String> {
        if aux_layer_ids.is_empty() {
            return Err("aux_layer_ids must not be empty".to_string());
        }
        if hidden_size == 0 || max_tokens == 0 {
            return Err("hidden_size and max_tokens must be > 0".to_string());
        }
        if aux_layer_ids
            .iter()
            .enumerate()
            .any(|(i, id)| aux_layer_ids[..i].contains(id))
        {
            return Err("duplicate auxiliary layer".into());
        }
        let n_slots = aux_layer_ids.len();
        let capacity = hidden_size
            .checked_mul(max_tokens)
            .filter(|&n| n <= u32::MAX as usize && n <= isize::MAX as usize / 4)
            .ok_or("auxiliary hidden size overflow")?;
        n_slots
            .checked_mul(hidden_size)
            .ok_or("concatenated hidden size overflow")?;
        let host_buffers = (0..n_slots)
            .map(|_| RefCell::new(Vec::with_capacity(capacity)))
            .collect();
        Ok(Self {
            aux_layer_ids,
            hidden_size,
            max_tokens,
            host_buffers,
            host_stale: vec![false.into(); n_slots],
            pinned_busy: vec![false.into(); n_slots],
            pinned: Vec::new(),
            stream: None,
            copy: None,
            device_buffers: Vec::new(),
            captured_counts: vec![0; n_slots],
        })
    }

    /// Create a dedicated stream. Producers and consumers must use the returned
    /// capture's stream. Prefer `with_gpu_buffers_on` for an existing target stream.
    /// Allocate optional GPU-resident staging buffers (`[max_tokens, hidden_size]` FP32 per layer).
    pub fn with_gpu_buffers(self, ctx: &CudaContext) -> Result<Self, RuntimeError> {
        self.with_gpu_buffers_on(ctx, Rc::new(ctx.create_stream()?))
    }

    /// Share the target forward stream so each capture follows its producer in submission order.
    /// Supply the stream's owning context. Source buffers and device consumers
    /// must use that context and order their work on this stream.
    pub fn with_gpu_buffers_on(
        mut self,
        ctx: &CudaContext,
        stream: Rc<CudaStream>,
    ) -> Result<Self, RuntimeError> {
        require_idle_capture(&stream)?;
        let bytes = self
            .max_tokens
            .checked_mul(self.hidden_size)
            .and_then(|n| n.checked_mul(4))
            .ok_or(RuntimeError::InvalidArg(
                "AuxHiddenCapture GPU buffer size overflow",
            ))?;
        if self.stream.is_some() || self.captured_counts.iter().any(|&n| n != 0) {
            return Err(RuntimeError::InvalidArg(
                "attach GPU buffers before recording",
            ));
        }
        self.stream = Some(stream);
        let (manifest, image) = voltasass_toolchain::build_vec_copy_f32_cubin();
        self.copy = Some(ctx.load_cubin(&image)?.get_function(&manifest.name)?);
        self.device_buffers.reserve(self.aux_layer_ids.len());
        for _ in 0..self.aux_layer_ids.len() {
            self.device_buffers.push(ctx.alloc(bytes)?);
            self.pinned.push(PinnedUpload::new(ctx, bytes)?);
        }
        Ok(self)
    }

    /// Submit target-layer producers and device-side consumers on this stream.
    pub fn stream(&self) -> Option<&CudaStream> {
        self.stream.as_deref()
    }

    /// Queue reads outside graph capture on the configured target stream, before
    /// the next record can overwrite this slot. During capture the slot is unavailable.
    pub fn layer_device(&self, layer: usize) -> Option<(&DeviceBuffer, usize)> {
        self.check_capture().ok()?;
        let i = self.slot_for_layer(layer)?;
        let n = self.captured_counts[i];
        if n == 0 {
            return None;
        }
        Some((self.device_buffers.get(i)?, n))
    }

    fn check_capture(&self) -> Result<(), RuntimeError> {
        self.stream.as_deref().map_or(Ok(()), require_idle_capture)
    }

    /// Discard the speculative suffix from every layer as one operation.
    pub fn rollback(&mut self, tokens: usize) -> Result<(), RuntimeError> {
        self.check_capture()?;
        if self.captured_counts.iter().any(|&n| n < tokens) {
            return Err(RuntimeError::InvalidArg("rollback exceeds captured tokens"));
        }
        self.captured_counts.fill(tokens);
        Ok(())
    }

    pub fn aux_layer_ids(&self) -> &[usize] {
        &self.aux_layer_ids
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn slot_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.aux_layer_ids.iter().position(|&id| id == layer_idx)
    }

    pub fn should_capture(&self, layer_idx: usize) -> bool {
        self.slot_for_layer(layer_idx).is_some()
    }

    pub fn has_gpu_buffers(&self) -> bool {
        self.device_buffers.len() == self.aux_layer_ids.len()
    }

    /// Reset captured token counts before a new target forward/verify pass.
    pub fn clear(&mut self) -> Result<(), RuntimeError> {
        self.check_capture()?;
        for buf in &mut self.host_buffers {
            buf.get_mut().clear();
        }
        self.captured_counts.fill(0);
        for stale in &self.host_stale {
            stale.set(false);
        }
        Ok(())
    }

    /// Hook called after target layer `layer_idx` finishes on host FP32 hidden states
    /// (`[num_tokens, hidden_size]`). Returns `Ok(true)` if captured, `Ok(false)` if skipped.
    pub fn record_layer_host(&mut self, layer_idx: usize, hidden: &[f32]) -> Result<bool, String> {
        self.check_capture().map_err(|e| e.to_string())?;
        let Some(slot) = self.slot_for_layer(layer_idx) else {
            return Ok(false);
        };
        if hidden.is_empty() || hidden.len() % self.hidden_size != 0 {
            return Err(format!(
                "hidden slice length {} must be a positive multiple of hidden_size {}",
                hidden.len(),
                self.hidden_size
            ));
        }
        let num_tokens = hidden.len() / self.hidden_size;
        if num_tokens > self.max_tokens {
            return Err(format!(
                "captured num_tokens {num_tokens} exceeds max_tokens {}",
                self.max_tokens
            ));
        }
        self.captured_counts[slot] = 0;
        if let Some(stream) = &self.stream {
            if self.pinned_busy[slot].get() {
                stream.synchronize().map_err(|e| e.to_string())?;
                for busy in &self.pinned_busy {
                    busy.set(false);
                }
            }
            // Previous transfer from this slot completed; both buffers are retained.
            unsafe { self.pinned[slot].enqueue(hidden, &self.device_buffers[slot], stream) }
                .map_err(|e| e.to_string())?;
            self.pinned_busy[slot].set(true);
        }
        let host = self.host_buffers[slot].get_mut();
        host.clear();
        host.extend_from_slice(hidden);
        self.host_stale[slot].set(false);
        self.captured_counts[slot] = num_tokens;
        Ok(true)
    }

    /// Record a source produced on the configured target stream. Retain the source
    /// through completion and order subsequent writes on that same stream.
    pub fn record_layer_device(
        &mut self,
        layer_idx: usize,
        src: &DeviceBuffer,
        num_tokens: usize,
    ) -> Result<bool, RuntimeError> {
        if self.stream.is_none() && !self.should_capture(layer_idx) {
            return Ok(false);
        }
        let stream = self.stream.clone().ok_or(RuntimeError::InvalidArg(
            "host-backed recording requires the producer stream via record_layer_device_on",
        ))?;
        self.record_layer_device_on(layer_idx, src, num_tokens, &stream)
    }

    /// Record after the producer on its stream. GPU-backed slots require that
    /// exact stream for both writes and subsequent device-side reads. For host
    /// storage, wait for the producer before the synchronous readback.
    pub fn record_layer_device_on(
        &mut self,
        layer_idx: usize,
        src: &DeviceBuffer,
        num_tokens: usize,
        producer: &CudaStream,
    ) -> Result<bool, RuntimeError> {
        require_idle_capture(producer)?;
        if self
            .stream
            .as_ref()
            .is_some_and(|s| s.as_raw() != producer.as_raw())
        {
            return Err(RuntimeError::InvalidArg(
                "auxiliary producer must use the configured target stream",
            ));
        }
        let Some(slot) = self.slot_for_layer(layer_idx) else {
            return Ok(false);
        };
        if num_tokens == 0 || num_tokens > self.max_tokens {
            return Err(RuntimeError::InvalidArg(
                "num_tokens out of AuxHiddenCapture bounds",
            ));
        }
        let elems = num_tokens * self.hidden_size;
        if src.size_bytes() < elems * 4 {
            return Err(RuntimeError::InvalidArg(
                "source DeviceBuffer smaller than hidden slice",
            ));
        }
        self.captured_counts[slot] = 0;
        if let Some(stream) = &self.stream {
            let dst = &self.device_buffers[slot];
            if src.size_bytes() == dst.size_bytes() && src.size_bytes() == elems * 4 {
                src.copy_on(dst, stream)?;
            } else {
                let mut n = elems as u32;
                let mut source = src.device_ptr();
                let mut dest = dst.device_ptr();
                // The guarded vector kernel touches only the live prefix in each allocation.
                unsafe {
                    self.copy.as_ref().unwrap().launch(
                        [n.div_ceil(128), 1, 1],
                        [128, 1, 1],
                        0,
                        stream.as_raw(),
                        &mut [arg(&mut source), arg(&mut dest), arg(&mut n)],
                    )?;
                }
            }
            self.host_stale[slot].set(true);
        } else {
            producer.synchronize()?;
            let host = self.host_buffers[slot].get_mut();
            host.resize(elems, 0.0);
            src.copy_to(host)?;
        }
        self.captured_counts[slot] = num_tokens;
        Ok(true)
    }

    /// Returns `true` iff every configured auxiliary layer has captured the same
    /// positive token count.
    pub fn is_complete(&self) -> bool {
        let first = self.captured_counts.first().copied().unwrap_or(0);
        first > 0 && self.captured_counts.iter().all(|&c| c == first)
    }

    /// Concatenate all auxiliary layers for a single token index `token_idx`
    /// into `[aux_layer_ids.len() * hidden_size]` for EAGLE-3.1 / DFlash 2 `fc` fusion.
    pub fn concat_for_token(&self, token_idx: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0; self.aux_layer_ids.len() * self.hidden_size];
        self.concat_for_token_into(token_idx, &mut out)?;
        Ok(out)
    }

    /// Materialize one token into caller-owned storage. Device records are read once per layer.
    pub fn concat_for_token_into(&self, token_idx: usize, out: &mut [f32]) -> Result<(), String> {
        self.check_capture().map_err(|e| e.to_string())?;
        if !self.is_complete()
            || token_idx >= self.captured_counts[0]
            || out.len() != self.aux_layer_ids.len() * self.hidden_size
        {
            return Err("invalid auxiliary capture, token or output shape".into());
        }
        if self.host_stale.iter().any(|flag| flag.get()) {
            self.stream
                .as_ref()
                .unwrap()
                .synchronize()
                .map_err(|e| e.to_string())?;
            for busy in &self.pinned_busy {
                busy.set(false);
            }
        }
        let h = self.hidden_size;
        for (slot, dst) in out.chunks_exact_mut(h).enumerate() {
            let mut host = self.host_buffers[slot].borrow_mut();
            if self.host_stale[slot].get() {
                host.resize(self.captured_counts[slot] * h, 0.0);
                self.device_buffers[slot]
                    .copy_to(&mut host)
                    .map_err(|e| e.to_string())?;
                self.host_stale[slot].set(false);
            }
            dst.copy_from_slice(&host[token_idx * h..(token_idx + 1) * h]);
        }
        Ok(())
    }

    /// Gather accepted nodes in path order into a reusable row-major output.
    pub fn extract_accepted_tokens_into(
        &self,
        accepted: &[usize],
        out: &mut [f32],
    ) -> Result<(), String> {
        let row = self.hidden_size * self.aux_layer_ids.len();
        if accepted.len().checked_mul(row) != Some(out.len())
            || (!accepted.is_empty() && !self.is_complete())
            || accepted.iter().any(|&i| i >= self.captured_counts[0])
        {
            return Err("invalid accepted path or output shape".into());
        }
        for (&token, dst) in accepted.iter().zip(out.chunks_exact_mut(row)) {
            self.concat_for_token_into(token, dst)?;
        }
        Ok(())
    }

    /// Extract concatenated auxiliary hidden vectors for only the accepted tree nodes
    /// (in order), ready to feed into the next DFlash 2 / EAGLE-3.1 draft step.
    pub fn extract_accepted_tokens(
        &self,
        accepted_node_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        accepted_node_indices
            .iter()
            .map(|&idx| self.concat_for_token(idx))
            .collect()
    }
}
