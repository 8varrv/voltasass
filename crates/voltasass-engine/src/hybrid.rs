//! Qwen35 text-only forward pass. All activations, history and weights stay
//! resident on one stream. Only the final greedy ID crosses PCIe.
use super::*;
use crate::{
    context_shift::{ContextShiftPlan, ContextShiftPolicy, ContextShiftRunner},
    gdn_chunked::{GdnChunkConfig, GdnChunkedPrefillBuffers, GdnChunkedRunner, GDN_CHUNK_SIZE},
    gguf_loader::{self, Mixer, Weights, H, I, VOCAB},
    speculative::{AdaptiveDraftController, SpeculativeMethod},
    tokenizer::Tokenizer,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};
use voltasass_kernels_attn::SplitKvD256DevLenRunner;
use voltasass_kernels_gemm::{
    build_w4a16_qpn_k32_gemv_add_cubin, build_w4a16_qpn_k32_hmma_cubin,
    build_w4a16_qpn_k32_hmma_small_m_cubin, select_w4a16_qpn_k32_gemv_cubin, GemvLaunchConfig,
};
#[path = "hybrid_ops.rs"]
pub(crate) mod ops;
type ResultT<T> = gguf_loader::R<T>;
const STATE: usize = 48 * 128 * 128;
const CONV_HIST: usize = 3 * 10240;
const REC: usize = STATE + CONV_HIST;
const RECORD: usize = 10240 + 48 + 48;
const VERIFY_ROWS: usize = 8;
const GDN_LAYERS: usize = 48;
const QKV_WIDTH: usize = 10240;
const GATES_WIDTH: usize = 96;
const HYBRID_PREFILL_BLOCK: usize = 128;
const HYBRID_EOS_TOKEN_IDS: [usize; 2] = [248046, 248044];

/// Inspect a GGUF file's `general.architecture` metadata without loading weights.
pub fn gguf_architecture(path: &Path) -> ResultT<Option<String>> {
    let gguf = voltasass_gguf::reader::Gguf::open(path)?;
    Ok(match gguf.metadata.get("general.architecture") {
        Some(voltasass_gguf::reader::Value::String(arch)) => Some(arch.clone()),
        _ => None,
    })
}

/// Load the embedded tokenizer from a GGUF file.
pub fn load_gguf_tokenizer(path: &Path) -> ResultT<Tokenizer> {
    let gguf = voltasass_gguf::reader::Gguf::open(path)?;
    Tokenizer::from_gguf(&gguf)
}

fn row(buffer: &DeviceBuffer, index: usize, width: usize) -> u64 {
    buffer.device_ptr() + (index * width * 4) as u64
}

// The GGUF loader uploads output.weight in K16. One warp owns each 512-byte
// group and reads both K16 halves before overwriting them in K32 lane order.
// The scale plane follows the code plane and uses the same layout in both.
fn repack_head(e: &DecodeEngine, head: &mut Matrix) -> R<()> {
    use crate::native::{manifest, Code};
    use voltasass_core::KernelParam;
    use voltasass_toolchain::isa::*;

    let mut m = manifest("hybrid_head_k16_to_k32", vec![KernelParam::ptr("codes")]);
    m.named_barriers = 1;
    let mut c = Code(vec![]);
    c.params(&m, &[10]);
    c.result(s2r(0, Special::CtaidX));
    c.result(s2r(1, Special::LaneId));
    c.op(mov32i(2, 512));
    c.op(imad_wide(12, 0, 2, 10));
    c.op(mov32i(2, 8));
    c.op(imad_wide(14, 1, 2, 12));
    c.result(ldg(20, 14, Width::B64, Scope::Sys));
    c.result(ldg_off(22, 14, Width::B64, Scope::Sys, 256));
    c.op(bar_sync());
    c.op(mov32i(2, 16));
    c.op(imad_wide(14, 1, 2, 12));
    c.store(stg(14, 20, Width::B128, Scope::Sys));
    let (manifest, image) = c.finish(m);
    let kernel = e.ctx.load_cubin(&image)?.get_function(&manifest.name)?;
    let decode = e.k32_kernel(VOCAB, H, super::Projection::Plain)?;
    e.ctx.synchronize()?;
    launch!(e,kernel,head.code_bytes / 512,32;head.data.device_ptr())?;
    e.stream.synchronize()?;
    head.decode = Some(decode);
    Ok(())
}

struct Scratch {
    x: DeviceBuffer,
    n: DeviceBuffer,
    half: DeviceBuffer,
    input: DeviceBuffer,
    mix: DeviceBuffer,
    out: DeviceBuffer,
    q: DeviceBuffer,
    lse: DeviceBuffer,
    mid: DeviceBuffer,
    logits: DeviceBuffer,
    tmp: DeviceBuffer,
    id: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    gates: DeviceBuffer,
    // Adjacent u32 words for absolute position and live KV length.
    position: DeviceBuffer,
}
enum Cache {
    Gdn(DeviceBuffer),
    Full(DeviceBuffer, DeviceBuffer),
}
struct Projection(CudaFunction, GemvLaunchConfig);
impl Projection {
    fn launch(&self, e: &DecodeEngine, w: &Matrix, x: u64, y: u64) -> R<()> {
        launch_grid!(e,self.0,self.1.grid,self.1.block[0];x,w.data.device_ptr(),y,w.n,w.k,w.code_bytes,w.pk)
    }
}
struct Ops {
    hmma: CudaFunction,
    hmma_small_m_w4: CudaFunction,
    hmma_small_m_w8: CudaFunction,
    attention: SplitKvD256DevLenRunner,
    splits: u32,
    gdn_input: Projection,
    attn_input: Projection,
    output: Projection,
    paired: Projection,
    down_add: Projection,
    norm: CudaFunction,
    fused_norm: CudaFunction,
    embed: CudaFunction,
    prep_qkv: CudaFunction,
    zero: CudaFunction,
    conv: CudaFunction,
    rec: CudaFunction,
    gated_norm: CudaFunction,
    conv_seq: [CudaFunction; VERIFY_ROWS - 1],
    conv_hist_settle: CudaFunction,
    rec_steps: [CudaFunction; VERIFY_ROWS - 1],
    rec_commit1: [CudaFunction; VERIFY_ROWS - 1],
    gated_norm_batch: CudaFunction,
    topk_tiles: CudaFunction,
}
struct HybridVerifyWorkspace {
    // Drop captured graphs before their device allocations.
    verify_graphs: [Option<CudaGraphExec>; VERIFY_ROWS - 1],
    verify_dflash_graphs: [Option<CudaGraphExec>; VERIFY_ROWS - 1],
    dflash_layer_ids: Vec<usize>,
    settle_full_graphs: [Option<CudaGraphExec>; VERIFY_ROWS - 1],
    settle_partial_graphs: [Option<CudaGraphExec>; VERIFY_ROWS - 1],
    before_conv: DeviceBuffer,
    gdn_raw: DeviceBuffer,
    gdn_qkv: DeviceBuffer,
    gdn_gates: DeviceBuffer,
    dflash_capture: Option<DeviceBuffer>,
    dflash_capture_cap: usize,
    dflash_embed: Option<DeviceBuffer>,
    dflash_topk_dev: Option<DeviceBuffer>,
    dflash_topk_k: usize,
    pinned_winners: voltasass_runtime::PinnedDownload,
    pinned_topk: Option<voltasass_runtime::PinnedDownload>,
    pinned_proj_h: Option<voltasass_runtime::PinnedDownload>,
    pinned_proj_h_elems: usize,
}
impl HybridVerifyWorkspace {
    fn new(ctx: &CudaContext) -> R<Self> {
        let alloc = |n| ctx.alloc(n * 4);
        Ok(Self {
            verify_graphs: Default::default(),
            verify_dflash_graphs: Default::default(),
            dflash_layer_ids: Vec::new(),
            settle_full_graphs: Default::default(),
            settle_partial_graphs: Default::default(),
            before_conv: alloc(GDN_LAYERS * CONV_HIST)?,
            gdn_raw: alloc(GDN_LAYERS * (VERIFY_ROWS - 2) * QKV_WIDTH)?,
            gdn_qkv: alloc(GDN_LAYERS * VERIFY_ROWS * QKV_WIDTH)?,
            gdn_gates: alloc(GDN_LAYERS * VERIFY_ROWS * GATES_WIDTH)?,
            dflash_capture: None,
            dflash_capture_cap: 0,
            dflash_embed: None,
            dflash_topk_dev: None,
            dflash_topk_k: 0,
            pinned_winners: voltasass_runtime::PinnedDownload::new(ctx, VERIFY_ROWS * 8)?,
            pinned_topk: None,
            pinned_proj_h: None,
            pinned_proj_h_elems: 0,
        })
    }
    fn before_conv_ptr(&self, gdn_layer: usize) -> u64 {
        self.before_conv.device_ptr() + (gdn_layer * CONV_HIST * 4) as u64
    }
    fn gdn_raw_ptr(&self, gdn_layer: usize, slot: usize) -> u64 {
        self.gdn_raw.device_ptr()
            + ((gdn_layer * (VERIFY_ROWS - 2) + slot) * QKV_WIDTH * 4) as u64
    }
    fn gdn_qkv_ptr(&self, gdn_layer: usize, j: usize) -> u64 {
        self.gdn_qkv.device_ptr() + ((gdn_layer * VERIFY_ROWS + j) * QKV_WIDTH * 4) as u64
    }
    fn gdn_gates_ptr(&self, gdn_layer: usize, j: usize) -> u64 {
        self.gdn_gates.device_ptr() + ((gdn_layer * VERIFY_ROWS + j) * GATES_WIDTH * 4) as u64
    }
    fn ensure_dflash_buffers(
        &mut self,
        ctx: &CudaContext,
        target_layer_ids: &[usize],
        cap_rows: usize,
        top_k: usize,
        selector_rank: usize,
    ) -> R<()> {
        let num_layers = target_layer_ids.len();
        let cap_elems = cap_rows * num_layers * H;
        let cap_changed = self.dflash_capture.is_none() || self.dflash_capture_cap < cap_elems;
        if cap_changed || self.dflash_layer_ids != target_layer_ids {
            // Invalidate DFlash verify graphs before replacing capture buffer or layer IDs.
            self.verify_dflash_graphs = Default::default();
            self.dflash_layer_ids = target_layer_ids.to_vec();
        }
        if cap_changed {
            self.dflash_capture = Some(ctx.alloc(cap_elems * 4)?);
            self.dflash_capture_cap = cap_elems;
        }
        if self.dflash_embed.is_none() {
            self.dflash_embed = Some(ctx.alloc(VERIFY_ROWS * H * 4)?);
        }
        let max_steps = VERIFY_ROWS - 1;
        if self.dflash_topk_dev.is_none() || self.dflash_topk_k < top_k {
            let bytes = max_steps * ops::TOPK_TILES as usize * top_k * 8;
            self.dflash_topk_dev = Some(ctx.alloc(bytes)?);
            self.pinned_topk = Some(voltasass_runtime::PinnedDownload::new(ctx, bytes)?);
            self.dflash_topk_k = top_k;
        }
        let proj_elems = max_steps * selector_rank;
        if self.pinned_proj_h.is_none() || self.pinned_proj_h_elems < proj_elems {
            self.pinned_proj_h =
                Some(voltasass_runtime::PinnedDownload::new(ctx, proj_elems * 4)?);
            self.pinned_proj_h_elems = proj_elems;
        }
        Ok(())
    }
}
struct HybridPrefillWorkspace {
    max_m: usize,
    x: DeviceBuffer,
    n: DeviceBuffer,
    half: DeviceBuffer,
    input: DeviceBuffer,
    mix: DeviceBuffer,
    out: DeviceBuffer,
    mid: DeviceBuffer,
    gates: DeviceBuffer,
    position: DeviceBuffer,
    gdn_bufs: GdnChunkedPrefillBuffers,
}
impl HybridPrefillWorkspace {
    fn new(ctx: &CudaContext, max_m: usize) -> R<Self> {
        let alloc = |n| ctx.alloc(n * 4);
        Ok(Self {
            max_m,
            x: alloc(max_m * H)?,
            n: alloc(max_m * H)?,
            half: ctx.alloc(max_m * I * 2)?,
            input: alloc(max_m * 2 * I)?,
            mix: alloc(max_m * 6144)?,
            out: alloc(max_m * H)?,
            mid: alloc(max_m * I)?,
            gates: alloc(max_m * 96)?,
            position: alloc(max_m * 2)?,
            gdn_bufs: GdnChunkedPrefillBuffers::new(ctx, GdnChunkConfig::qwen35_27b(), max_m)?,
        })
    }
}
const MAX_PREFIX_CHECKPOINTS: usize = 2;

struct HybridPrefixCheckpoint {
    tokens: Vec<usize>,
    gdn_state: Vec<DeviceBuffer>,
    has_dflash_ctx: bool,
}

pub struct HybridModel {
    // Drop the executables before their captured kernels and allocations.
    decode_graph: Option<CudaGraphExec>,
    verify_ws: Option<HybridVerifyWorkspace>,
    prefill_ws: Option<HybridPrefillWorkspace>,
    prefix_cache: Vec<HybridPrefixCheckpoint>,
    gdn_runner: GdnChunkedRunner,
    ctx_shifter: Option<ContextShiftRunner>,
    engine: DecodeEngine,
    weights: Weights,
    state: Vec<Cache>,
    s: Scratch,
    ops: Ops,
    capacity: usize,
    graph: bool,
    chunked_gdn: bool,
    pub tokenizer: Tokenizer,
    pub resident_bytes: usize,
}
#[derive(Default, Debug)]
pub struct HybridRun {
    pub tokens: Vec<usize>,
    /// Full graph launches including the first output during prefill.
    pub graph_launches: usize,
    pub ttft: Duration,
    pub decode: Duration,
    pub proposed: usize,
    pub accepted: usize,
    pub rollbacks: usize,
    pub gdn: Duration,
    pub attention: Duration,
    pub head: Duration,
}
impl HybridModel {
    pub fn load(path: &Path, ctx: CudaContext, capacity: usize) -> ResultT<Self> {
        Self::load_cached(path, ctx, capacity, None, None)
    }
    pub fn load_cached(
        path: &Path,
        ctx: CudaContext,
        capacity: usize,
        save: Option<&Path>,
        load: Option<&Path>,
    ) -> ResultT<Self> {
        if !(1..=262144).contains(&capacity) {
            return Err("hybrid capacity out of range".into());
        }
        let before = ctx.memory_info()?.0;
        let e = DecodeEngine::new(ctx.clone())?;
        let (mut weights, tokenizer) = gguf_loader::load(path, &ctx, save, load)?;
        repack_head(&e, &mut weights.head)?;
        let alloc = |n| ctx.alloc(n * 4);
        let state = (0..64)
            .map(|i| {
                if i % 4 == 3 {
                    Ok(Cache::Full(
                        alloc(capacity * 1024)?,
                        alloc(capacity * 1024)?,
                    ))
                } else {
                    Ok(Cache::Gdn(alloc(REC)?))
                }
            })
            .collect::<R<_>>()?;
        let angle = |i: usize| (i / 32) as f64 * 1e7f64.powf(-((i % 32) as f64) / 32.);
        let table = |cos: bool| {
            upload(
                &ctx,
                &(0..capacity * 32)
                    .map(|i| {
                        if cos {
                            angle(i).cos() as f32
                        } else {
                            angle(i).sin() as f32
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let s = Scratch {
            x: alloc(VERIFY_ROWS * H)?,
            n: alloc(VERIFY_ROWS * H)?,
            half: ctx.alloc(VERIFY_ROWS * I * 2)?,
            input: alloc(VERIFY_ROWS * 2 * I)?,
            mix: alloc(VERIFY_ROWS * 6144)?,
            out: alloc(VERIFY_ROWS * H)?,
            q: alloc(VERIFY_ROWS * 6144)?,
            lse: alloc(VERIFY_ROWS * 24)?,
            mid: alloc(VERIFY_ROWS * I)?,
            logits: alloc(VERIFY_ROWS * VOCAB)?,
            tmp: alloc(512)?,
            id: alloc(VERIFY_ROWS * 2)?,
            cos: table(true)?,
            sin: table(false)?,
            gates: alloc(96)?,
            position: alloc(VERIFY_ROWS * 2)?,
        };
        let load = |(m, b): (KernelManifest, Vec<u8>)| ctx.load_cubin(&b)?.get_function(&m.name);
        let projection = |(m, b, cfg)| -> R<_> { Ok(Projection(load((m, b))?, cfg)) };
        let splits = (capacity as u32)
            .div_ceil(8)
            .next_power_of_two()
            .clamp(2, 32);
        let ops = Ops {
            hmma: load(build_w4a16_qpn_k32_hmma_cubin())?,
            hmma_small_m_w4: load(build_w4a16_qpn_k32_hmma_small_m_cubin(4, 1))?,
            hmma_small_m_w8: load(build_w4a16_qpn_k32_hmma_small_m_cubin(8, 1))?,
            attention: SplitKvD256DevLenRunner::new_fixed_g6_batched(
                &ctx,
                capacity as u32,
                splits,
                true,
                VERIFY_ROWS as u32,
            )?,
            splits,
            gdn_input: projection(select_w4a16_qpn_k32_gemv_cubin(16480, H, false))?,
            attn_input: projection(select_w4a16_qpn_k32_gemv_cubin(14336, H, false))?,
            output: projection(select_w4a16_qpn_k32_gemv_cubin(H, 6144, false))?,
            paired: projection(select_w4a16_qpn_k32_gemv_cubin(2 * I, H, true))?,
            down_add: projection(build_w4a16_qpn_k32_gemv_add_cubin(H, I))?,
            norm: load(build_norm_5120(false))?,
            fused_norm: load(build_norm_5120(true))?,
            embed: load(ops::embedding_pos())?,
            prep_qkv: load(ops::fused_attention_prep(capacity as u32))?,
            zero: load(ops::zero_state())?,
            conv: load(ops::conv())?,
            rec: load(ops::recurrent())?,
            gated_norm: load(ops::gated_rmsnorm())?,
            conv_seq: [
                load(ops::conv_sequence(2))?,
                load(ops::conv_sequence(3))?,
                load(ops::conv_sequence(4))?,
                load(ops::conv_sequence(5))?,
                load(ops::conv_sequence(6))?,
                load(ops::conv_sequence(7))?,
                load(ops::conv_sequence(8))?,
            ],
            conv_hist_settle: load(ops::conv_history_settle())?,
            rec_steps: [
                load(ops::recurrent_steps(1, false))?,
                load(ops::recurrent_steps(2, false))?,
                load(ops::recurrent_steps(3, false))?,
                load(ops::recurrent_steps(4, false))?,
                load(ops::recurrent_steps(5, false))?,
                load(ops::recurrent_steps(6, false))?,
                load(ops::recurrent_steps(7, false))?,
            ],
            rec_commit1: [
                load(ops::recurrent_steps(2, true))?,
                load(ops::recurrent_steps(3, true))?,
                load(ops::recurrent_steps(4, true))?,
                load(ops::recurrent_steps(5, true))?,
                load(ops::recurrent_steps(6, true))?,
                load(ops::recurrent_steps(7, true))?,
                load(ops::recurrent_steps(8, true))?,
            ],
            gated_norm_batch: load(ops::gated_rmsnorm_batch())?,
            topk_tiles: load(ops::topk_tiles())?,
        };
        let gdn_runner = GdnChunkedRunner::new(&ctx)?;
        ctx.synchronize()?;
        let resident_bytes = before.saturating_sub(ctx.memory_info()?.0);
        Ok(Self {
            decode_graph: None,
            verify_ws: None,
            prefill_ws: None,
            prefix_cache: Vec::new(),
            gdn_runner,
            ctx_shifter: None,
            engine: e,
            weights,
            state,
            s,
            ops,
            capacity,
            tokenizer,
            graph: false,
            chunked_gdn: true,
            resident_bytes,
        })
    }
    pub fn set_graph(&mut self, enabled: bool) {
        self.graph = enabled;
    }
    pub fn set_chunked_gdn(&mut self, enabled: bool) {
        self.chunked_gdn = enabled;
    }
    pub fn chunked_gdn_enabled(&self) -> bool {
        self.chunked_gdn
    }
    pub fn clear_prefix_cache(&mut self) {
        for cp in &mut self.prefix_cache {
            cp.tokens.clear();
            cp.has_dflash_ctx = false;
        }
    }

    /// Standard llama.cpp/vLLM-style hybrid prefix cache lookup: finds the longest
    /// cached checkpoint whose tokens are a strict prefix of `prompt`, restores the
    /// 48 GDN recurrent state tensors on GPU (~0.17 ms), truncates DFlash 2 context
    /// KV if active, and leaves Full-Attention KV `[0..reuse_len)` intact in place.
    fn restore_or_reset_prefix(
        &mut self,
        prompt: &[usize],
        mut dflash: Option<&mut crate::spec_arch::dflash2::DFlash2DraftModel>,
    ) -> R<usize> {
        let best_idx = self
            .prefix_cache
            .iter()
            .enumerate()
            .filter(|(_, cp)| {
                !cp.tokens.is_empty()
                    && cp.tokens.len() < prompt.len()
                    && prompt.starts_with(&cp.tokens)
            })
            .max_by_key(|(_, cp)| cp.tokens.len())
            .map(|(idx, _)| idx);

        if let Some(idx) = best_idx {
            let reuse_len = self.prefix_cache[idx].tokens.len();
            let has_dflash_ctx = self.prefix_cache[idx].has_dflash_ctx;
            self.snapshot(&self.prefix_cache[idx].gdn_state, true)?;
            if let Some(df) = dflash.as_deref_mut() {
                if !(has_dflash_ctx && df.truncate_context(reuse_len)) {
                    // DFlash 2 sliding window shifted past `reuse_len` (or checkpoint was
                    // created without DFlash 2): still reuse the 27B target KV + GDN state
                    // and repopulate DFlash 2's small draft context from the new suffix.
                    df.reset();
                }
            }
            // Any checkpoint longer than `reuse_len` will have its Full-Attention KV
            // overwritten by the new suffix; invalidate its tokens while keeping its
            // GPU buffers allocated for reuse.
            for cp in &mut self.prefix_cache {
                if cp.tokens.len() > reuse_len {
                    cp.tokens.clear();
                    cp.has_dflash_ctx = false;
                }
            }
            return Ok(reuse_len);
        }

        self.clear_prefix_cache();
        const { assert!(REC % (4 * 128) == 0) };
        for cache in &self.state {
            if let Cache::Gdn(r) = cache {
                launch!(
                    &self.engine,
                    self.ops.zero,
                    (REC / (4 * 128)) as u32,
                    128;
                    r.device_ptr()
                )?;
            }
        }
        if let Some(df) = dflash {
            df.reset();
        }
        Ok(0)
    }

    /// Snapshots the 48 GDN recurrent state tensors at the end of prefill for
    /// `tokens`. Allocates up to `MAX_PREFIX_CHECKPOINTS` slots lazily and
    /// gracefully skips caching if free VRAM is insufficient.
    fn save_prefix_checkpoint(&mut self, tokens: &[usize], has_dflash_ctx: bool) -> R<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if let Some(existing) = self.prefix_cache.iter_mut().find(|cp| cp.tokens == tokens) {
            existing.has_dflash_ctx |= has_dflash_ctx;
            return Ok(());
        }
        let slot_idx = if let Some(empty) = self
            .prefix_cache
            .iter()
            .position(|cp| cp.tokens.is_empty())
        {
            empty
        } else if self.prefix_cache.len() < MAX_PREFIX_CHECKPOINTS {
            let mut bufs = Vec::with_capacity(GDN_LAYERS);
            let mut ok = true;
            for _ in 0..GDN_LAYERS {
                match self.engine.ctx.alloc(REC * 4) {
                    Ok(b) => bufs.push(b),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                return Ok(());
            }
            self.prefix_cache.push(HybridPrefixCheckpoint {
                tokens: Vec::new(),
                gdn_state: bufs,
                has_dflash_ctx: false,
            });
            self.prefix_cache.len() - 1
        } else {
            self.prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, cp)| cp.tokens.len())
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        self.snapshot(&self.prefix_cache[slot_idx].gdn_state, false)?;
        let slot = &mut self.prefix_cache[slot_idx];
        slot.tokens.clear();
        slot.tokens.extend_from_slice(tokens);
        slot.has_dflash_ctx = has_dflash_ctx;
        Ok(())
    }

    fn step(
        &self,
        id: usize,
        pos: usize,
        head: bool,
        profile: bool,
        t: &mut HybridRun,
        graph: Option<&mut Option<CudaGraphExec>>,
    ) -> R<usize> {
        let e = &self.engine;
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        require(
            id < VOCAB && pos < self.capacity,
            "invalid hybrid token or position",
        )?;
        let embedding = p(&self.weights.embedding[id / 1024]) + ((id % 1024) * H * 4) as u64;
        launch!(e,self.ops.embed,(H/512) as u32,128;embedding,p(&s.x),p(&s.position),pos as u32)?;
        let graph = graph.filter(|_| head && !profile);
        let captured = graph.is_some();
        let mut head_start = None;
        segment(&e.stream, graph, || {
            self.forward_layers(1, profile, None, None, t)?;
            if head {
                head_start = profile.then(Instant::now);
                self.norm(&self.weights.final_norm, None)?;
                gem(e, &self.weights.head, p(&s.n), p(&s.logits))?;
                self.reduce_row(0)?;
            }
            Ok(())
        })?;
        if captured {
            t.graph_launches += 1;
        }
        if !head {
            return Ok(0);
        }
        e.stream.synchronize()?;
        let mut winner = [0u32; 2];
        s.id.copy_to(&mut winner)?;
        if let Some(start) = head_start {
            t.head += start.elapsed();
        }
        require((winner[0] as usize) < VOCAB, "no finite hybrid logits")?;
        Ok(winner[0] as usize)
    }

    fn norm(&self, gamma: &DeviceBuffer, batch_rows: Option<u32>) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        if let Some(m) = batch_rows {
            launch!(self.engine,self.engine.norm,m,NORM_THREADS;p(&self.s.x),p(gamma),p(&self.s.n),m,H as u32,1e-6f32)
        } else {
            launch!(self.engine,self.ops.norm,1,NORM_5120_THREADS;p(&self.s.x),p(gamma),p(&self.s.n),1u32,H as u32,1e-6f32)
        }
    }

    fn reduce_row(&self, index: usize) -> R<()> {
        let e = &self.engine;
        let n = VOCAB as u32;
        let blocks = crate::argmax::blocks(n);
        let stride = blocks * 32;
        let tmp = self.s.tmp.device_ptr();
        launch!(e,e.arg_tiles,blocks,32;row(&self.s.logits,index,VOCAB),tmp,n,stride,n.div_ceil(stride))?;
        launch!(e,e.arg_final,1,32;tmp,row(&self.s.id,index,2),blocks,32u32,blocks.div_ceil(32))
    }

    fn batch_project(&self, w: &Matrix, src: u64, dst: u64, m: u32) -> R<()> {
        self.batch_project_with_half(w, src, dst, m, self.s.half.device_ptr())
    }

    fn batch_project_with_half(
        &self,
        w: &Matrix,
        src: u64,
        dst: u64,
        m: u32,
        half: u64,
    ) -> R<()> {
        let e = &self.engine;
        prefill::layout(
            e,
            &e.batch.half,
            src,
            half,
            [0; 2],
            [w.k, m, 1],
            [w.k, 0],
            [w.pk, 0],
        )?;
        if m <= 8 && w.n % 32 == 0 {
            let (f, block) = if matches!(w.n, 16480 | 248320) && w.pk <= 5120 {
                (&self.ops.hmma_small_m_w4, 128)
            } else {
                (&self.ops.hmma_small_m_w8, 256)
            };
            return launch_grid!(e,f,[w.n / 32,1,1],block;half,w.data.device_ptr(),dst,m,w.n,w.pk,w.code_bytes);
        }
        launch_grid!(e,self.ops.hmma,[w.n.div_ceil(32),m.div_ceil(8),1],256;half,w.data.device_ptr(),dst,m,w.n,w.pk,w.code_bytes)
    }

    /// Production chunkwise-parallel GDN prefill (`L >= 32`):
    /// processes prompts in blocks of up to `HYBRID_PREFILL_BLOCK` (128) tokens using
    /// batched HMMA projections and `GdnChunkedRunner::launch_packed_auto_raw` (`C=32`),
    /// seamlessly handling remainder chunks (`L % 32`) via exact sequential recurrence.
    fn prefill_chunked_prompt(
        &mut self,
        prompt: &[usize],
        start_pos: usize,
        compute_head: bool,
        profile: bool,
        t: &mut HybridRun,
    ) -> R<()> {
        self.prefill_chunked_prompt_inner(prompt, start_pos, compute_head, profile, t, None)
    }

    fn prefill_chunked_prompt_inner(
        &mut self,
        prompt: &[usize],
        start_pos: usize,
        compute_head: bool,
        profile: bool,
        t: &mut HybridRun,
        mut dflash_capture: Option<(
            &mut crate::spec_arch::dflash2::DFlash2DraftModel,
            &DeviceBuffer,
        )>,
    ) -> R<()> {
        let block_cap = prompt.len().min(HYBRID_PREFILL_BLOCK);
        let needs_alloc = self
            .prefill_ws
            .as_ref()
            .is_none_or(|ws| ws.max_m < block_cap);
        if needs_alloc {
            self.prefill_ws = Some(HybridPrefillWorkspace::new(&self.engine.ctx, block_cap)?);
        }
        let ws = self.prefill_ws.take().expect("prefill workspace allocated");
        let res = (|| -> R<()> {
            let e = &self.engine;
            let p = DeviceBuffer::device_ptr;
            let cfg = GdnChunkConfig::qwen35_27b();
            let mut last_m = 0usize;
            for (blk_idx, chunk) in prompt.chunks(block_cap).enumerate() {
                let offset = start_pos + blk_idx * block_cap;
                let m = chunk.len();
                let m32 = m as u32;
                last_m = m;
                for (i, &id) in chunk.iter().enumerate() {
                    let embedding = row(&self.weights.embedding[id / 1024], id % 1024, H);
                    launch!(
                        e,
                        self.ops.embed,
                        (H / 512) as u32,
                        128;
                        embedding,
                        row(&ws.x, i, H),
                        row(&ws.position, i, 2),
                        (offset + i) as u32
                    )?;
                }
                for (layer_idx, (layer, cache)) in
                    self.weights.layers.iter().zip(&self.state).enumerate()
                {
                    let start = profile.then(Instant::now);
                    launch!(
                        e,
                        e.norm,
                        m32,
                        NORM_THREADS;
                        p(&ws.x),
                        p(&layer.norm),
                        p(&ws.n),
                        m32,
                        H as u32,
                        1e-6f32
                    )?;
                    match (&layer.mixer, cache) {
                        (
                            Mixer::Gdn {
                                input: w,
                                a,
                                dt,
                                conv,
                                norm,
                            },
                            Cache::Gdn(state),
                        ) => {
                            self.batch_project_with_half(
                                w,
                                p(&ws.n),
                                p(&ws.input),
                                m32,
                                p(&ws.half),
                            )?;
                            for i in 0..m {
                                let input = row(&ws.input, i, w.n as usize);
                                let alpha = input + 16384 * 4;
                                let gates = row(&ws.gates, i, 96);
                                launch!(
                                    e,
                                    self.ops.conv,
                                    80,
                                    128;
                                    input,
                                    p(conv),
                                    p(state) + (STATE * 4) as u64,
                                    alpha,
                                    alpha + 48 * 4,
                                    p(a),
                                    p(dt),
                                    gates
                                )?;
                            }
                            if m >= GDN_CHUNK_SIZE {
                                self.gdn_runner.launch_packed_auto_raw(
                                    &e.stream,
                                    cfg,
                                    m,
                                    p(&ws.input),
                                    p(&ws.gates),
                                    w.n,
                                    96,
                                    true,
                                    &ws.gdn_bufs,
                                    p(state),
                                    p(&ws.mix),
                                )?;
                            } else {
                                for i in 0..m {
                                    launch!(
                                        e,
                                        self.ops.rec,
                                        768,
                                        256;
                                        row(&ws.input, i, w.n as usize),
                                        row(&ws.gates, i, 96),
                                        p(state),
                                        row(&ws.mix, i, 6144)
                                    )?;
                                }
                            }
                            for i in 0..m {
                                let input = row(&ws.input, i, w.n as usize);
                                let mix = row(&ws.mix, i, 6144);
                                launch!(
                                    e,
                                    self.ops.gated_norm,
                                    48,
                                    128;
                                    mix,
                                    p(norm),
                                    input + 10240 * 4
                                )?;
                            }
                        }
                        (Mixer::Full { input: w, qn, kn }, Cache::Full(kc, vc)) => {
                            self.batch_project_with_half(
                                w,
                                p(&ws.n),
                                p(&ws.input),
                                m32,
                                p(&ws.half),
                            )?;
                            for i in 0..m {
                                let input = row(&ws.input, i, w.n as usize);
                                let position = row(&ws.position, i, 2);
                                launch!(
                                    e,
                                    self.ops.prep_qkv,
                                    28,
                                    128;
                                    input,
                                    p(qn),
                                    p(&self.s.q),
                                    p(&self.s.cos),
                                    p(&self.s.sin),
                                    position,
                                    input + 12288 * 4,
                                    p(kn),
                                    p(kc),
                                    p(vc)
                                )?;
                                unsafe {
                                    self.ops.attention.launch_with_gate(
                                        &e.stream,
                                        p(&self.s.q),
                                        p(kc),
                                        p(vc),
                                        row(&ws.mix, i, 6144),
                                        p(&self.s.lse),
                                        position + 4,
                                        self.ops.splits,
                                        0.0625,
                                        Some(input),
                                    )?;
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    self.batch_project_with_half(
                        &layer.out,
                        p(&ws.mix),
                        p(&ws.out),
                        m32,
                        p(&ws.half),
                    )?;
                    launch!(
                        e,
                        e.fused,
                        m32,
                        NORM_THREADS;
                        p(&ws.out),
                        p(&ws.x),
                        p(&layer.post),
                        p(&ws.x),
                        p(&ws.n),
                        m32,
                        H as u32,
                        1e-6f32
                    )?;
                    self.batch_project_with_half(
                        &layer.gu,
                        p(&ws.n),
                        p(&ws.input),
                        m32,
                        p(&ws.half),
                    )?;
                    prefill::layout(
                        e,
                        &e.batch.silu,
                        p(&ws.input),
                        p(&ws.mid),
                        [0; 2],
                        [I as u32, m32, 1],
                        [I as u32, 0],
                        [I as u32, 0],
                    )?;
                    self.batch_project_with_half(
                        &layer.down,
                        p(&ws.mid),
                        p(&ws.out),
                        m32,
                        p(&ws.half),
                    )?;
                    let elements = m32 * H as u32;
                    launch!(e, e.add, elements.div_ceil(128), 128; p(&ws.out), p(&ws.x), p(&ws.x), elements)?;
                    if let Some((dflash, cap_buf)) = dflash_capture.as_ref() {
                        let ids = &dflash.config().target_layer_ids;
                        if let Some(slot) = ids.iter().position(|&id| id == layer_idx) {
                            prefill::layout(
                                e,
                                &e.batch.copy,
                                p(&ws.x),
                                p(cap_buf) + (slot * H * 4) as u64,
                                [0; 2],
                                [H as u32, m32, 1],
                                [H as u32, 0],
                                [(ids.len() * H) as u32, 0],
                            )?;
                        }
                    }
                    if let Some(start) = start {
                        e.stream.synchronize()?;
                        match cache {
                            Cache::Full(..) => t.attention += start.elapsed(),
                            Cache::Gdn(_) => t.gdn += start.elapsed(),
                        }
                    }
                }
                if let Some((dflash, cap_buf)) = dflash_capture.as_mut() {
                    dflash.update_context(&e.stream, p(cap_buf), m, offset)?;
                }
            }
            if compute_head && last_m > 0 {
                let last_row = row(&ws.x, last_m - 1, H);
                launch!(e, e.copy, (H as u32).div_ceil(128), 128; last_row, p(&self.s.x), H as u32)?;
                let head_start = profile.then(Instant::now);
                self.norm(&self.weights.final_norm, None)?;
                gem(e, &self.weights.head, p(&self.s.n), p(&self.s.logits))?;
                self.reduce_row(0)?;
                if let Some(start) = head_start {
                    e.stream.synchronize()?;
                    t.head += start.elapsed();
                }
            }
            Ok(())
        })();
        self.prefill_ws = Some(ws);
        res
    }

    fn forward_layers(
        &self,
        m: u32,
        profile: bool,
        tape: Option<u64>,
        capture: Option<(&[usize], u64)>,
        t: &mut HybridRun,
    ) -> R<()> {
        let e = &self.engine;
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        let project = |single: &Projection, w: &Matrix, x, y| {
            if tape.is_some() {
                self.batch_project(w, x, y, m)
            } else {
                single.launch(e, w, x, y)
            }
        };
        let mut gdn_layer = 0;
        for (layer_idx, (layer, cache)) in self.weights.layers.iter().zip(&self.state).enumerate() {
            let start = profile.then(Instant::now);
            self.norm(&layer.norm, tape.map(|_| m))?;
            match (&layer.mixer, cache) {
                (
                    Mixer::Gdn {
                        input: w,
                        a,
                        dt,
                        conv,
                        norm,
                    },
                    Cache::Gdn(state),
                ) => {
                    project(&self.ops.gdn_input, w, p(&s.n), p(&s.input))?;
                    for i in 0..m as usize {
                        let input = row(&s.input, i, w.n as usize);
                        let mix = row(&s.mix, i, 6144);
                        let alpha = input + 16384 * 4;
                        if let Some(tape) = tape {
                            // Replay consumes token-major, layer-minor raw inputs.
                            let dst = tape + ((i * 48 + gdn_layer) * RECORD * 4) as u64;
                            launch!(e,e.copy,80,128;input,dst,10240u32)?;
                            launch!(e,e.copy,1,128;alpha,dst + 10240 * 4,96u32)?;
                        }
                        self.advance_gdn(
                            input,
                            alpha,
                            alpha + 48 * 4,
                            p(a),
                            p(dt),
                            p(conv),
                            p(state),
                            mix,
                        )?;
                        launch!(e,self.ops.gated_norm,48,128;mix,p(norm),input + 10240 * 4)?;
                    }
                    gdn_layer += 1;
                }
                (Mixer::Full { input: w, qn, kn }, Cache::Full(kc, vc)) => {
                    project(&self.ops.attn_input, w, p(&s.n), p(&s.input))?;
                    for i in 0..m as usize {
                        let input = row(&s.input, i, w.n as usize);
                        let position = row(&s.position, i, 2);
                        launch!(e,self.ops.prep_qkv,28,128;input,p(qn),p(&s.q),p(&s.cos),p(&s.sin),position,input + 12288 * 4,p(kn),p(kc),p(vc))?;
                        // Each append and gated attention run in order on the same
                        // stream. The length alongside position includes this row.
                        unsafe {
                            self.ops.attention.launch_with_gate(
                                &e.stream,
                                p(&s.q),
                                p(kc),
                                p(vc),
                                row(&s.mix, i, 6144),
                                p(&s.lse),
                                position + 4,
                                self.ops.splits,
                                0.0625,
                                Some(input),
                            )?;
                        }
                    }
                }
                _ => unreachable!(),
            }
            project(&self.ops.output, &layer.out, p(&s.mix), p(&s.out))?;
            if tape.is_some() {
                launch!(e,e.fused,m,NORM_THREADS;p(&s.out),p(&s.x),p(&layer.post),p(&s.x),p(&s.n),m,H as u32,1e-6f32)?;
                self.batch_project(&layer.gu, p(&s.n), p(&s.input), m)?;
                prefill::layout(
                    e,
                    &e.batch.silu,
                    p(&s.input),
                    p(&s.mid),
                    [0; 2],
                    [I as u32, m, 1],
                    [I as u32, 0],
                    [I as u32, 0],
                )?;
                self.batch_project(&layer.down, p(&s.mid), p(&s.out), m)?;
                let elements = m * H as u32;
                launch!(e,e.add,elements.div_ceil(128),128;p(&s.out),p(&s.x),p(&s.x),elements)?;
            } else {
                launch!(e,self.ops.fused_norm,1,NORM_5120_THREADS;p(&s.out),p(&s.x),p(&layer.post),p(&s.x),p(&s.n),1u32,H as u32,1e-6f32)?;
                self.ops.paired.launch(e, &layer.gu, p(&s.n), p(&s.mid))?;
                self.ops
                    .down_add
                    .launch(e, &layer.down, p(&s.mid), p(&s.x))?;
            }
            if let Some((layer_ids, dst_ptr)) = capture {
                if let Some(slot) = layer_ids.iter().position(|&id| id == layer_idx) {
                    prefill::layout(
                        e,
                        &e.batch.copy,
                        p(&s.x),
                        dst_ptr + (slot * H * 4) as u64,
                        [0; 2],
                        [H as u32, m, 1],
                        [H as u32, 0],
                        [(layer_ids.len() * H) as u32, 0],
                    )?;
                }
            }
            if let Some(start) = start {
                e.stream.synchronize()?;
                match cache {
                    Cache::Full(..) => t.attention += start.elapsed(),
                    Cache::Gdn(_) => t.gdn += start.elapsed(),
                }
            }
        }
        Ok(())
    }
    fn advance_gdn(
        &self,
        qkv: u64,
        alpha: u64,
        beta: u64,
        a: u64,
        dt: u64,
        conv: u64,
        state: u64,
        mix: u64,
    ) -> R<()> {
        let e = &self.engine;
        let gates = self.s.gates.device_ptr();
        launch!(e,self.ops.conv,80,128;qkv,conv,state+(STATE*4)as u64,alpha,beta,a,dt,gates)?;
        launch!(e,self.ops.rec,768,256;qkv,gates,state,mix)
    }
    // Only the accepted input prefix updates recurrent/conv state after a rollback.
    // The verifier already wrote its KV rows, which remain valid up to that prefix.
    fn replay(&self, record: u64, count: usize) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let mut data = record;
        for _ in 0..count {
            for (layer, cache) in self.weights.layers.iter().zip(&self.state) {
                if let (Mixer::Gdn { a, dt, conv, .. }, Cache::Gdn(state)) = (&layer.mixer, cache) {
                    let alpha = data + 10240 * 4;
                    self.advance_gdn(
                        data,
                        alpha,
                        alpha + 48 * 4,
                        p(a),
                        p(dt),
                        p(conv),
                        p(state),
                        p(&self.s.mix),
                    )?;
                    data += (RECORD * 4) as u64;
                }
            }
        }
        Ok(())
    }
    fn snapshot(&self, buf: &[DeviceBuffer], restore: bool) -> R<()> {
        let e = &self.engine;
        let rec = self.state.iter().filter_map(|x| match x {
            Cache::Gdn(r) => Some(r),
            _ => None,
        });
        for (state, checkpoint) in rec.zip(buf) {
            let (src, dst) = if restore {
                (checkpoint, state)
            } else {
                (state, checkpoint)
            };
            launch!(e,e.copy,REC.div_ceil(128) as u32,128;src.device_ptr(),dst.device_ptr(),REC as u32)?;
        }
        Ok(())
    }

    /// Fixed-address verify forward pass (`2 <= m <= VERIFY_ROWS`) using fused
    /// `conv_sequence(m)` + `recurrent_steps_commit1(m)` + `gated_rmsnorm_batch`.
    /// Commits only `S_1` to the 48-layer GDN state; tokens `1..m` evaluate in
    /// registers so no 156.9 MB snapshot/rollback copy is ever required.
    fn forward_verify_commit1(
        &self,
        ws: &HybridVerifyWorkspace,
        m: usize,
        profile: bool,
        capture: Option<(&[usize], u64)>,
        t: &mut HybridRun,
    ) -> R<()> {
        debug_assert!((2..=VERIFY_ROWS).contains(&m));
        let e = &self.engine;
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        let m32 = m as u32;
        let mut gdn_layer = 0usize;
        for (layer_idx, (layer, cache)) in self.weights.layers.iter().zip(&self.state).enumerate() {
            let start = profile.then(Instant::now);
            self.norm(&layer.norm, Some(m32))?;
            match (&layer.mixer, cache) {
                (
                    Mixer::Gdn {
                        input: w,
                        a,
                        dt,
                        conv,
                        norm,
                    },
                    Cache::Gdn(state),
                ) => {
                    self.batch_project(w, p(&s.n), p(&s.input), m32)?;
                    let qkv_out = ws.gdn_qkv_ptr(gdn_layer, 0);
                    let gates_out = ws.gdn_gates_ptr(gdn_layer, 0);
                    let before_conv = ws.before_conv_ptr(gdn_layer);
                    let raw_out = ws.gdn_raw_ptr(gdn_layer, 0);
                    launch!(
                        e,
                        self.ops.conv_seq[m - 2],
                        80,
                        128;
                        p(&s.input),
                        p(conv),
                        p(state) + (STATE * 4) as u64,
                        p(a),
                        p(dt),
                        gates_out,
                        qkv_out,
                        before_conv,
                        raw_out
                    )?;
                    launch!(
                        e,
                        self.ops.rec_commit1[m - 2],
                        768,
                        256;
                        qkv_out,
                        gates_out,
                        p(state),
                        p(&s.mix)
                    )?;
                    launch_grid!(
                        e,
                        self.ops.gated_norm_batch,
                        [48, m32, 1],
                        128;
                        p(&s.mix),
                        p(norm),
                        p(&s.input) + 10240 * 4
                    )?;
                    gdn_layer += 1;
                }
                (Mixer::Full { input: w, qn, kn }, Cache::Full(kc, vc)) => {
                    self.batch_project(w, p(&s.n), p(&s.input), m32)?;
                    for i in 0..m {
                        let input = row(&s.input, i, w.n as usize);
                        let position = row(&s.position, i, 2);
                        launch!(
                            e,
                            self.ops.prep_qkv,
                            28,
                            128;
                            input,
                            p(qn),
                            row(&s.q, i, 6144),
                            p(&s.cos),
                            p(&s.sin),
                            position,
                            input + 12288 * 4,
                            p(kn),
                            p(kc),
                            p(vc)
                        )?;
                    }
                    unsafe {
                        self.ops.attention.launch_with_gate_batched(
                            &e.stream,
                            m32,
                            p(&s.q),
                            6144 * 4,
                            p(kc),
                            p(vc),
                            p(&s.mix),
                            6144 * 4,
                            p(&s.lse),
                            p(&s.position) + 4,
                            2 * 4,
                            self.ops.splits,
                            0.0625,
                            Some((p(&s.input), (w.n as u32) * 4)),
                        )?;
                    }
                }
                _ => unreachable!(),
            }
            self.batch_project(&layer.out, p(&s.mix), p(&s.out), m32)?;
            launch!(
                e,
                e.fused,
                m32,
                NORM_THREADS;
                p(&s.out),
                p(&s.x),
                p(&layer.post),
                p(&s.x),
                p(&s.n),
                m32,
                H as u32,
                1e-6f32
            )?;
            self.batch_project(&layer.gu, p(&s.n), p(&s.input), m32)?;
            prefill::layout(
                e,
                &e.batch.silu,
                p(&s.input),
                p(&s.mid),
                [0; 2],
                [I as u32, m32, 1],
                [I as u32, 0],
                [I as u32, 0],
            )?;
            self.batch_project(&layer.down, p(&s.mid), p(&s.out), m32)?;
            let elements = m32 * H as u32;
            launch!(e, e.add, elements.div_ceil(128), 128; p(&s.out), p(&s.x), p(&s.x), elements)?;
            if let Some((layer_ids, dst_ptr)) = capture {
                if let Some(slot) = layer_ids.iter().position(|&id| id == layer_idx) {
                    prefill::layout(
                        e,
                        &e.batch.copy,
                        p(&s.x),
                        dst_ptr + (slot * H * 4) as u64,
                        [0; 2],
                        [H as u32, m32, 1],
                        [H as u32, 0],
                        [(layer_ids.len() * H) as u32, 0],
                    )?;
                }
            }
            if let Some(start) = start {
                e.stream.synchronize()?;
                match cache {
                    Cache::Full(..) => t.attention += start.elapsed(),
                    Cache::Gdn(_) => t.gdn += start.elapsed(),
                }
            }
        }
        let head_start = profile.then(Instant::now);
        self.norm(&self.weights.final_norm, Some(m32))?;
        self.batch_project(&self.weights.head, p(&s.n), p(&s.logits), m32)?;
        for i in 0..m {
            self.reduce_row(i)?;
        }
        if let Some(start) = head_start {
            e.stream.synchronize()?;
            t.head += start.elapsed();
        }
        Ok(())
    }

    /// Lightweight GDN state & conv-history settle after `commit1` verify.
    /// `committed` is `accepted + 1` in `1..=m`.
    fn settle_verify(&self, ws: &HybridVerifyWorkspace, m: usize, committed: usize) -> R<()> {
        debug_assert!((1..=m).contains(&committed));
        let e = &self.engine;
        let p = DeviceBuffer::device_ptr;
        let mut gdn_layer = 0usize;
        for cache in &self.state {
            if let Cache::Gdn(state) = cache {
                if committed < m {
                    let bc = ws.before_conv_ptr(gdn_layer);
                    let stride = (QKV_WIDTH * 4) as u64;
                    let (s0, s1, s2) = match committed {
                        1 => (bc, bc + stride, bc + 2 * stride),
                        2 => (bc + stride, bc + 2 * stride, ws.gdn_raw_ptr(gdn_layer, 0)),
                        3 => (
                            bc + 2 * stride,
                            ws.gdn_raw_ptr(gdn_layer, 0),
                            ws.gdn_raw_ptr(gdn_layer, 1),
                        ),
                        c => (
                            ws.gdn_raw_ptr(gdn_layer, c - 4),
                            ws.gdn_raw_ptr(gdn_layer, c - 3),
                            ws.gdn_raw_ptr(gdn_layer, c - 2),
                        ),
                    };
                    launch!(
                        e,
                        self.ops.conv_hist_settle,
                        20,
                        128;
                        s0,
                        s1,
                        s2,
                        p(state) + (STATE * 4) as u64
                    )?;
                }
                if committed > 1 {
                    let tail_steps = committed - 1;
                    launch!(
                        e,
                        self.ops.rec_steps[tail_steps - 1],
                        768,
                        256;
                        ws.gdn_qkv_ptr(gdn_layer, 1),
                        ws.gdn_gates_ptr(gdn_layer, 1),
                        p(state),
                        p(&self.s.mix)
                    )?;
                }
                gdn_layer += 1;
            }
        }
        Ok(())
    }

    fn run_settle_verify(
        &self,
        ws: &mut HybridVerifyWorkspace,
        m: usize,
        committed: usize,
        use_graph: bool,
    ) -> R<()> {
        if committed == m {
            let slot = m - 2;
            let mut graph = ws.settle_full_graphs[slot].take();
            let res = segment(&self.engine.stream, use_graph.then_some(&mut graph), || {
                self.settle_verify(ws, m, committed)
            });
            ws.settle_full_graphs[slot] = graph;
            res
        } else {
            let slot = committed - 1;
            let mut graph = ws.settle_partial_graphs[slot].take();
            let res = segment(&self.engine.stream, use_graph.then_some(&mut graph), || {
                self.settle_verify(ws, m, committed)
            });
            ws.settle_partial_graphs[slot] = graph;
            res
        }
    }
    pub fn generate(
        &mut self,
        prompt: &[usize],
        count: usize,
        method: SpeculativeMethod,
        adaptive: bool,
        profile: bool,
    ) -> ResultT<HybridRun> {
        if count == 0
            || prompt.is_empty()
            || prompt.iter().any(|&x| x >= VOCAB)
            || prompt
                .len()
                .checked_add(count - 1)
                .is_none_or(|n| n > self.capacity)
        {
            return Err("invalid hybrid request length or token".into());
        }
        let (min, max, width) = match method {
            SpeculativeMethod::None => (0, 0, 0),
            SpeculativeMethod::Ngram {
                min_n,
                max_n,
                draft_tokens,
            } if min_n > 0 && max_n >= min_n && draft_tokens > 0 => {
                (min_n, max_n, draft_tokens.min(count))
            }
            _ => {
                return Err(
                    "hybrid supports greedy, n-gram (via generate), and DFlash 2 (via generate_with_dflash2)"
                        .into(),
                )
            }
        };
        let mut history = Vec::with_capacity(prompt.len() + count);
        history.extend_from_slice(prompt);
        let mut proposal = Vec::with_capacity(width);
        let mut target = Vec::with_capacity(width + 1);
        let mut controller = AdaptiveDraftController::new(width);
        let use_commit1 = width > 0 && width + 1 <= VERIFY_ROWS;
        let mut checkpoint = Vec::new();
        let records = (width > 0 && !use_commit1)
            .then(|| self.engine.ctx.alloc((width + 1) * 48 * RECORD * 4))
            .transpose()?;
        const { assert!(REC % (4 * 128) == 0) };
        for cache in &self.state {
            if let Cache::Gdn(r) = cache {
                launch!(&self.engine,self.ops.zero,(REC / (4 * 128)) as u32,128;r.device_ptr())?;
                if width > 0 && !use_commit1 {
                    checkpoint.push(self.engine.ctx.alloc(REC * 4)?);
                }
            }
        }
        if use_commit1 && self.verify_ws.is_none() {
            self.verify_ws = Some(HybridVerifyWorkspace::new(&self.engine.ctx)?);
        }
        let mut graph = self.decode_graph.take();
        let mut ws = self.verify_ws.take();
        let mut run = HybridRun::default();
        let res = (|| -> ResultT<()> {
            let start = Instant::now();
            if self.chunked_gdn && prompt.len() >= GDN_CHUNK_SIZE {
                self.prefill_chunked_prompt(prompt, 0, true, profile, &mut run)?;
                self.engine.stream.synchronize()?;
                let mut winner = [0u32; 2];
                self.s.id.copy_to(&mut winner)?;
                require((winner[0] as usize) < VOCAB, "no finite hybrid logits")?;
                history.push(winner[0] as usize);
            } else {
                for (pos, &id) in prompt.iter().enumerate() {
                    let last = pos + 1 == prompt.len();
                    let next = self.step(
                        id,
                        pos,
                        last,
                        false,
                        &mut run,
                        self.graph.then_some(&mut graph),
                    )?;
                    if last {
                        history.push(next);
                    }
                }
            }
            run.ttft = start.elapsed();
            let start = Instant::now();
            while history.len() - prompt.len() < count {
                let pos = history.len() - 1;
                let last = history[pos];
                let remaining = count - (history.len() - prompt.len());
                let k = (if adaptive {
                    controller.draft_tokens()
                } else {
                    width
                })
                .min(remaining - 1);
                proposal.clear();
                if k > 0 && min <= pos {
                    for n in (min..=max.min(pos)).rev() {
                        let suffix = &history[history.len() - n..];
                        if let Some(i) = history[..history.len() - 1]
                            .windows(n)
                            .rposition(|v| v == suffix)
                        {
                            let j = i + n;
                            proposal.extend_from_slice(&history[j..(j + k).min(history.len())]);
                            break;
                        }
                    }
                }
                if proposal.is_empty() {
                    let next = self.step(
                        last,
                        pos,
                        true,
                        profile,
                        &mut run,
                        self.graph.then_some(&mut graph),
                    )?;
                    history.push(next);
                    continue;
                }
                let m = proposal.len() + 1;
                if use_commit1 && m <= VERIFY_ROWS {
                    let ws = ws.as_mut().expect("verify workspace initialized");
                    for (i, id) in std::iter::once(last)
                        .chain(proposal.iter().copied())
                        .enumerate()
                    {
                        let embedding = row(&self.weights.embedding[id / 1024], id % 1024, H);
                        launch!(
                            &self.engine,
                            self.ops.embed,
                            (H / 512) as u32,
                            128;
                            embedding,
                            row(&self.s.x, i, H),
                            row(&self.s.position, i, 2),
                            (pos + i) as u32
                        )?;
                    }
                    let use_graph = self.graph && !profile;
                    let mut vgraph = ws.verify_graphs[m - 2].take();
                    let vres = segment(
                        &self.engine.stream,
                        use_graph.then_some(&mut vgraph),
                        || self.forward_verify_commit1(ws, m, profile, None, &mut run),
                    );
                    ws.verify_graphs[m - 2] = vgraph;
                    vres?;
                    if use_graph {
                        run.graph_launches += 1;
                    }
                    unsafe {
                        ws.pinned_winners
                            .enqueue_from(&self.s.id, m * 8, &self.engine.stream)?;
                    }
                    self.engine.stream.synchronize()?;
                    let winners = unsafe { ws.pinned_winners.as_slice::<u32>(2 * m) };
                    target.clear();
                    for pair in winners.chunks_exact(2) {
                        require((pair[0] as usize) < VOCAB, "no finite hybrid logits")?;
                        target.push(pair[0] as usize);
                    }
                    let (accepted, bonus) = crate::speculative::verify_greedy(&proposal, &target);
                    run.accepted += accepted;
                    run.proposed += proposal.len();
                    if adaptive {
                        controller.observe(accepted, proposal.len());
                    }
                    if accepted < proposal.len() {
                        run.rollbacks += 1;
                    }
                    self.run_settle_verify(ws, m, accepted + 1, use_graph)?;
                    history.extend_from_slice(&proposal[..accepted]);
                    history.push(bonus);
                    continue;
                }
                self.snapshot(&checkpoint, false)?;
                let tape = records
                    .as_ref()
                    .expect("a proposal has replay storage")
                    .device_ptr();
                target.clear();
                let mut inputs = std::iter::once(last).chain(proposal.iter().copied());
                for offset in (0..=proposal.len()).step_by(VERIFY_ROWS) {
                    let m = VERIFY_ROWS.min(proposal.len() + 1 - offset);
                    for (i, id) in inputs.by_ref().take(m).enumerate() {
                        let embedding = row(&self.weights.embedding[id / 1024], id % 1024, H);
                        launch!(&self.engine,self.ops.embed,(H/512) as u32,128;embedding,row(&self.s.x,i,H),row(&self.s.position,i,2),(pos + offset + i) as u32)?;
                    }
                    self.forward_layers(
                        m as u32,
                        profile,
                        Some(tape + (offset * 48 * RECORD * 4) as u64),
                        None,
                        &mut run,
                    )?;
                    let head_start = profile.then(Instant::now);
                    self.norm(&self.weights.final_norm, Some(m as u32))?;
                    self.batch_project(
                        &self.weights.head,
                        self.s.n.device_ptr(),
                        self.s.logits.device_ptr(),
                        m as u32,
                    )?;
                    for i in 0..m {
                        self.reduce_row(i)?;
                    }
                    self.engine.stream.synchronize()?;
                    let mut winners = [0u32; 2 * VERIFY_ROWS];
                    self.s.id.copy_to(&mut winners[..2 * m])?;
                    for pair in winners[..2 * m].chunks_exact(2) {
                        require((pair[0] as usize) < VOCAB, "no finite hybrid logits")?;
                        target.push(pair[0] as usize);
                    }
                    if let Some(start) = head_start {
                        run.head += start.elapsed();
                    }
                }
                let (accepted, bonus) = crate::speculative::verify_greedy(&proposal, &target);
                run.accepted += accepted;
                run.proposed += proposal.len();
                if adaptive {
                    controller.observe(accepted, proposal.len());
                }
                if accepted < proposal.len() {
                    self.snapshot(&checkpoint, true)?;
                    run.rollbacks += 1;
                    self.replay(tape, accepted + 1)?;
                }
                history.extend_from_slice(&proposal[..accepted]);
                history.push(bonus);
            }
            self.engine.stream.synchronize()?;
            run.decode = start.elapsed();
            run.tokens = history.split_off(prompt.len());
            Ok(())
        })();
        self.decode_graph = graph;
        self.verify_ws = ws;
        res?;
        Ok(run)
    }

    pub fn vocab_size(&self) -> usize {
        VOCAB
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn eos_token_ids(&self) -> &'static [usize] {
        &HYBRID_EOS_TOKEN_IDS
    }

    fn step_logits(
        &self,
        id: usize,
        pos: usize,
        head: bool,
        t: &mut HybridRun,
        graph: Option<&mut Option<CudaGraphExec>>,
        logits_out: Option<&mut [f32]>,
    ) -> R<()> {
        let e = &self.engine;
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        require(
            id < VOCAB && pos < self.capacity,
            "invalid hybrid token or position",
        )?;
        let embedding = p(&self.weights.embedding[id / 1024]) + ((id % 1024) * H * 4) as u64;
        launch!(e,self.ops.embed,(H/512) as u32,128;embedding,p(&s.x),p(&s.position),pos as u32)?;
        let graph = graph.filter(|_| head);
        let captured = graph.is_some();
        segment(&e.stream, graph, || {
            self.forward_layers(1, false, None, None, t)?;
            if head {
                self.norm(&self.weights.final_norm, None)?;
                gem(e, &self.weights.head, p(&s.n), p(&s.logits))?;
                self.reduce_row(0)?;
            }
            Ok(())
        })?;
        if captured {
            t.graph_launches += 1;
        }
        if let Some(dst) = logits_out {
            require(dst.len() == VOCAB, "invalid hybrid logits buffer length")?;
            e.stream.synchronize()?;
            s.logits.copy_to(dst)?;
        }
        Ok(())
    }

    /// Stream tokens using `Sampler`, `AdvancedSamplerConfig`, `LogitConstraint`,
    /// repetition penalty, stop sequences, and per-token callbacks.
    /// Existing greedy / n-gram `generate` remains untouched.
    pub fn generate_stream(
        &mut self,
        tokenizer: &dyn crate::generate::TokenBytes,
        prompt_tokens: &[usize],
        params: &crate::generate::GenerateParams,
        options: crate::generate::GenerateOptions<'_>,
        mut event: impl FnMut(crate::generate::GenerationEvent<'_>) -> bool,
    ) -> ResultT<crate::generate::Generation> {
        use crate::generate::{Generation, GenerationDecoder, StopReason};

        if prompt_tokens.is_empty()
            || prompt_tokens
                .iter()
                .chain(&params.eos_token_ids)
                .any(|&x| x >= VOCAB)
            || prompt_tokens
                .len()
                .checked_add(params.max_tokens.saturating_sub(1))
                .is_none_or(|n| n > self.capacity)
        {
            return Err("invalid hybrid request length or token".into());
        }
        if params.max_tokens == 0 {
            return Ok(Generation {
                tokens: Vec::new(),
                reason: StopReason::MaxTokens,
                reused: 0,
                prefilled: 0,
            });
        }

        let mut decoder = GenerationDecoder::new(
            tokenizer,
            VOCAB,
            &HYBRID_EOS_TOKEN_IDS,
            prompt_tokens,
            params,
            options,
        )?;

        let reuse_len = self.restore_or_reset_prefix(prompt_tokens, None)?;
        let suffix = &prompt_tokens[reuse_len..];

        let mut graph = self.decode_graph.take();
        let mut run = HybridRun::default();
        let mut logits = vec![0.0f32; VOCAB];
        let result = (|| -> ResultT<Generation> {
            if self.chunked_gdn && suffix.len() >= GDN_CHUNK_SIZE {
                self.prefill_chunked_prompt(suffix, reuse_len, true, false, &mut run)?;
                self.engine.stream.synchronize()?;
                self.s.logits.copy_to(&mut logits)?;
            } else {
                for (i, &id) in suffix.iter().enumerate() {
                    let pos = reuse_len + i;
                    let last = i + 1 == suffix.len();
                    self.step_logits(
                        id,
                        pos,
                        last,
                        &mut run,
                        self.graph.then_some(&mut graph),
                        last.then_some(logits.as_mut_slice()),
                    )?;
                }
            }
            self.save_prefix_checkpoint(prompt_tokens, false)?;

            let mut tokens = Vec::with_capacity(params.max_tokens);
            let mut reason;
            loop {
                let (id, stop) = decoder.step(&mut logits, &mut event)?;
                if let Some(StopReason::Eos(eos_id)) = stop {
                    reason = StopReason::Eos(eos_id);
                    break;
                }
                tokens.push(id);
                if let Some(stop_reason) = stop {
                    reason = stop_reason;
                    break;
                }
                if tokens.len() >= params.max_tokens {
                    reason = StopReason::MaxTokens;
                    break;
                }
                let pos = prompt_tokens.len() + tokens.len() - 1;
                self.step_logits(
                    id,
                    pos,
                    true,
                    &mut run,
                    self.graph.then_some(&mut graph),
                    Some(logits.as_mut_slice()),
                )?;
            }

            if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
                if let Some(stop_reason) = decoder.finish(&mut event)? {
                    reason = stop_reason;
                }
            }
            self.engine.stream.synchronize()?;
            Ok(Generation {
                tokens,
                reason,
                reused: reuse_len,
                prefilled: suffix.len(),
            })
        })();
        self.decode_graph = graph;
        result
    }

    /// Shift all 16 Full Attention KV caches in-place when `seq_len >= self.capacity`,
    /// preserving the first `policy.n_keep` sink tokens and re-rotating surviving keys
    /// by `-n_discard` on the partial 64-dim split-half RoPE subspace (`rope_base = 1e7`).
    ///
    /// GDN recurrent layers hold constant-size state matrices and require no KV eviction.
    pub fn shift_full_attention_kv(
        &mut self,
        seq_len: usize,
        policy: &ContextShiftPolicy,
    ) -> ResultT<Option<ContextShiftPlan>> {
        let kv_layers: Vec<(&DeviceBuffer, &DeviceBuffer)> = self
            .state
            .iter()
            .filter_map(|c| match c {
                Cache::Full(kc, vc) => Some((kc, vc)),
                Cache::Gdn(_) => None,
            })
            .collect();
        if self.ctx_shifter.is_none() {
            self.ctx_shifter = Some(ContextShiftRunner::new(&self.engine.ctx)?);
        }
        let plan = self
            .ctx_shifter
            .as_ref()
            .expect("ctx_shifter initialized")
            .maybe_shift_f32_head_major_d256_rot64(
                &self.engine.ctx,
                &self.engine.stream,
                seq_len,
                self.capacity,
                policy,
                &kv_layers,
                4,
            )?;
        Ok(plan)
    }

    /// Continuous greedy generation with automatic llama.cpp-style Context Shifting:
    /// whenever the KV cache position reaches `self.capacity`, shifts all Full Attention
    /// layers in-place (keeping `policy.n_keep` sinks + negative-delta RoPE rotation)
    /// and continues seamlessly beyond `self.capacity`.
    pub fn generate_with_context_shift(
        &mut self,
        prompt: &[usize],
        count: usize,
        policy: ContextShiftPolicy,
    ) -> ResultT<(HybridRun, Vec<ContextShiftPlan>)> {
        if count == 0 || prompt.is_empty() || prompt.iter().any(|&x| x >= VOCAB) {
            return Err("invalid hybrid context-shift request".into());
        }
        if policy.n_keep >= self.capacity {
            return Err("context-shift n_keep must be < capacity".into());
        }
        const { assert!(REC % (4 * 128) == 0) };
        let e = &self.engine;
        for cache in &self.state {
            if let Cache::Gdn(r) = cache {
                launch!(e, self.ops.zero, (REC / (4 * 128)) as u32, 128; r.device_ptr())?;
            }
        }
        let mut graph = self.decode_graph.take();
        let mut run = HybridRun::default();
        let mut shifts = Vec::new();
        let mut kv_pos = 0usize;
        let start = Instant::now();
        let result = (|| -> ResultT<()> {
            if self.chunked_gdn && prompt.len() >= GDN_CHUNK_SIZE && prompt.len() <= self.capacity {
                self.prefill_chunked_prompt(prompt, 0, true, false, &mut run)?;
                self.engine.stream.synchronize()?;
                let mut winner = [0u32; 2];
                self.s.id.copy_to(&mut winner)?;
                require((winner[0] as usize) < VOCAB, "no finite hybrid logits")?;
                run.tokens.push(winner[0] as usize);
                kv_pos = prompt.len();
            } else {
                for (idx, &id) in prompt.iter().enumerate() {
                    if kv_pos >= self.capacity {
                        if let Some(plan) = self.shift_full_attention_kv(kv_pos, &policy)? {
                            kv_pos = plan.new_seq_len;
                            shifts.push(plan);
                        }
                    }
                    let last = idx + 1 == prompt.len();
                    let next = self.step(
                        id,
                        kv_pos,
                        last,
                        false,
                        &mut run,
                        self.graph.then_some(&mut graph),
                    )?;
                    kv_pos += 1;
                    if last {
                        run.tokens.push(next);
                    }
                }
            }
            run.ttft = start.elapsed();
            let decode_start = Instant::now();
            while run.tokens.len() < count {
                if kv_pos >= self.capacity {
                    if let Some(plan) = self.shift_full_attention_kv(kv_pos, &policy)? {
                        kv_pos = plan.new_seq_len;
                        shifts.push(plan);
                    }
                }
                let last = *run.tokens.last().unwrap();
                let next = self.step(
                    last,
                    kv_pos,
                    true,
                    false,
                    &mut run,
                    self.graph.then_some(&mut graph),
                )?;
                kv_pos += 1;
                run.tokens.push(next);
            }
            self.engine.stream.synchronize()?;
            run.decode = decode_start.elapsed();
            Ok(())
        })();
        self.decode_graph = graph;
        result?;
        Ok((run, shifts))
    }

    /// Greedy lossless speculative decoding using a `DFlash2DraftModel` (`block_size = 8`).
    ///
    /// Extracts target residual hidden states at `dflash.config().target_layer_ids`
    /// (`[5, 19, 33, 47, 61]`), incrementally updates the draft model's 5-layer KV cache,
    /// drafts `block_size - 1` tokens in parallel using the shared target embedding and LM head,
    /// and verifies them in a single target batch with exact GDN state rollback on rejection.
    pub fn generate_with_dflash2(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        use_selector: bool,
        profile: bool,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run> {
        self.generate_with_dflash2_callback(dflash, prompt, count, use_selector, profile, |_| true)
    }

    /// Streaming variant of `generate_with_dflash2` that invokes `on_token(id)` for every
    /// committed token (stopping early if `on_token` returns `false`).
    pub fn generate_with_dflash2_callback<F>(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        use_selector: bool,
        profile: bool,
        mut on_token: F,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run>
    where
        F: FnMut(usize) -> bool,
    {
        use crate::spec_arch::dflash2::{DFlash2Run, DFlash2Timings};

        if count == 0
            || prompt.is_empty()
            || prompt.iter().any(|&x| x >= VOCAB)
            || prompt
                .len()
                .checked_add(count - 1)
                .is_none_or(|n| n > self.capacity)
        {
            return Err("invalid hybrid DFlash 2 request length or token".into());
        }
        let dcfg = dflash.config().clone();
        if dcfg.hidden_size != H || dcfg.vocab_size != VOCAB {
            return Err("DFlash 2 hidden_size or vocab_size mismatch with HybridModel".into());
        }
        if dcfg.block_size < 2 || dcfg.block_size > VERIFY_ROWS {
            return Err("DFlash 2 block_size must be in 2..=8".into());
        }

        let block_size = dcfg.block_size;
        let num_target_layers = dcfg.target_layer_ids.len();
        let target_layer_ids = dcfg.target_layer_ids.clone();
        let mask_token_id = dcfg.mask_token_id;
        let selector_rank = dcfg.selector_rank;
        let top_k = dcfg.selector_top_k.min(VOCAB);

        let mut history = Vec::with_capacity(prompt.len() + count);
        history.extend_from_slice(prompt);

        let t_prefill = Instant::now();
        let reuse_len = self.restore_or_reset_prefix(prompt, Some(dflash))?;
        let suffix = &prompt[reuse_len..];

        let cap_rows = block_size.max(suffix.len().min(HYBRID_PREFILL_BLOCK));
        if self.verify_ws.is_none() {
            self.verify_ws = Some(HybridVerifyWorkspace::new(&self.engine.ctx)?);
        }
        let mut ws = self.verify_ws.take().expect("verify workspace initialized");
        let mut decode_graph = self.decode_graph.take();
        let res = (|| -> ResultT<crate::spec_arch::dflash2::DFlash2Run> {
            ws.ensure_dflash_buffers(
                &self.engine.ctx,
                &target_layer_ids,
                cap_rows,
                top_k,
                selector_rank,
            )?;

            let mut target_greedy = Vec::with_capacity(block_size);
            let mut full_draft = Vec::with_capacity(block_size - 1);

            let mut inner_run = HybridRun::default();
            let mut timings = DFlash2Timings::default();
            let p = DeviceBuffer::device_ptr;

            // 1. Prefill target suffix and populate DFlash 2 context KV cache.
            let first = {
                let capture_buf = ws
                    .dflash_capture
                    .as_ref()
                    .expect("dflash capture buffer allocated");
                if self.chunked_gdn && suffix.len() >= GDN_CHUNK_SIZE {
                    self.prefill_chunked_prompt_inner(
                        suffix,
                        reuse_len,
                        true,
                        false,
                        &mut inner_run,
                        Some((dflash, capture_buf)),
                    )?;
                    self.engine.stream.synchronize()?;
                    let mut winner = [0u32; 2];
                    self.s.id.copy_to(&mut winner)?;
                    require((winner[0] as usize) < VOCAB, "no finite hybrid logits")?;
                    winner[0] as usize
                } else {
                    let mut first_tok = 0usize;
                    for (i, &id) in suffix.iter().enumerate() {
                        let pos = reuse_len + i;
                        let last = i + 1 == suffix.len();
                        let embedding = p(&self.weights.embedding[id / 1024])
                            + ((id % 1024) * H * 4) as u64;
                        launch!(
                            &self.engine,
                            self.ops.embed,
                            (H / 512) as u32,
                            128;
                            embedding,
                            p(&self.s.x),
                            p(&self.s.position),
                            pos as u32
                        )?;
                        let cap_row =
                            p(capture_buf) + (i * num_target_layers * H * 4) as u64;
                        self.forward_layers(
                            1,
                            false,
                            None,
                            Some((&target_layer_ids, cap_row)),
                            &mut inner_run,
                        )?;
                        if last {
                            self.norm(&self.weights.final_norm, None)?;
                            gem(
                                &self.engine,
                                &self.weights.head,
                                p(&self.s.n),
                                p(&self.s.logits),
                            )?;
                            self.reduce_row(0)?;
                            self.engine.stream.synchronize()?;
                            let mut winner = [0u32; 2];
                            self.s.id.copy_to(&mut winner)?;
                            require((winner[0] as usize) < VOCAB, "no finite hybrid logits")?;
                            first_tok = winner[0] as usize;
                        }
                    }
                    dflash.update_context(
                        &self.engine.stream,
                        p(capture_buf),
                        suffix.len(),
                        reuse_len,
                    )?;
                    self.engine.stream.synchronize()?;
                    first_tok
                }
            };
            let ttft = t_prefill.elapsed();
            self.save_prefix_checkpoint(prompt, !dflash.shifted())?;
            history.push(first);
            let mut stopped = !on_token(first);

            // 2. DFlash 2 speculative decode loop.
            let mut verify_steps = 0usize;
            let mut proposed = 0usize;
            let mut accepted_total = 0usize;
            let mut rollbacks = 0usize;
            let steps = block_size - 1;
            let capture_ptr = p(ws
                .dflash_capture
                .as_ref()
                .expect("dflash capture buffer allocated"));
            let embed_ptr = p(ws
                .dflash_embed
                .as_ref()
                .expect("dflash embed buffer allocated"));

            // Pre-populate rows 1..block_size with the constant `mask_token_id` embedding once.
            let mask_src = row(
                &self.weights.embedding[mask_token_id / 1024],
                mask_token_id % 1024,
                H,
            );
            for i in 1..block_size {
                let dst = embed_ptr + (i * H * 4) as u64;
                launch!(&self.engine, self.engine.copy, (H as u32).div_ceil(128), 128; mask_src, dst, H as u32)?;
            }

            let t_decode = Instant::now();
            while !stopped && history.len() - prompt.len() < count {
                let pos = history.len() - 1;
                let last = history[pos];
                let remaining = count - (history.len() - prompt.len());
                if remaining == 1 {
                    let t_v = Instant::now();
                    let next = self.step(
                        last,
                        pos,
                        true,
                        false,
                        &mut inner_run,
                        self.graph.then_some(&mut decode_graph),
                    )?;
                    timings.verify += t_v.elapsed();
                    history.push(next);
                    let _ = on_token(next);
                    verify_steps += 1;
                    break;
                }
                let k = (remaining - 1).min(steps);

                // Phase 1: Draft block [anchor, mask_id, ..., mask_id] (rows 1..block_size pre-filled)
                let t_d = Instant::now();
                let anchor_src = row(&self.weights.embedding[last / 1024], last % 1024, H);
                launch!(&self.engine, self.engine.copy, (H as u32).div_ceil(128), 128; anchor_src, embed_ptr, H as u32)?;
                let (draft_hidden_ptr, _proj_h_ptr) =
                    dflash.draft_block_hidden(&self.engine.stream, embed_ptr, pos)?;
                if profile {
                    self.engine.stream.synchronize()?;
                    timings.draft += t_d.elapsed();
                }

                // Phase 2: Shared LM head over draft_hidden [block_size - 1, H]
                let t_h = Instant::now();
                self.batch_project(
                    &self.weights.head,
                    draft_hidden_ptr,
                    p(&self.s.logits),
                    steps as u32,
                )?;
                if profile {
                    self.engine.stream.synchronize()?;
                    timings.lm_head += t_h.elapsed();
                }

                // Phase 3: GPU Argmax or GPU Top-K + Pinned D2H + Candidate Selector
                let t_s = Instant::now();
                full_draft.clear();
                if !use_selector {
                    for i in 0..steps {
                        self.reduce_row(i)?;
                    }
                    unsafe {
                        ws.pinned_winners.enqueue_from(
                            &self.s.id,
                            steps * 8,
                            &self.engine.stream,
                        )?;
                    }
                    self.engine.stream.synchronize()?;
                    let winners = unsafe { ws.pinned_winners.as_slice::<u32>(2 * steps) };
                    for pair in winners.chunks_exact(2) {
                        require((pair[0] as usize) < VOCAB, "no finite dflash2 draft logits")?;
                        full_draft.push(pair[0] as usize);
                    }
                } else {
                    let topk_dev = ws
                        .dflash_topk_dev
                        .as_ref()
                        .expect("dflash topk buffer allocated");
                    launch_grid!(
                        &self.engine,
                        self.ops.topk_tiles,
                        [ops::TOPK_TILES, steps as u32, 1],
                        32;
                        p(&self.s.logits),
                        p(topk_dev),
                        VOCAB as u32,
                        top_k as u32
                    )?;
                    let topk_pairs = steps * ops::TOPK_TILES as usize * top_k;
                    let proj_elems = steps * selector_rank;
                    let pinned_topk = ws
                        .pinned_topk
                        .as_mut()
                        .expect("pinned topk buffer allocated");
                    let pinned_proj_h = ws
                        .pinned_proj_h
                        .as_mut()
                        .expect("pinned proj_h buffer allocated");
                    unsafe {
                        pinned_topk.enqueue_from(topk_dev, topk_pairs * 8, &self.engine.stream)?;
                        pinned_proj_h.enqueue_from(
                            dflash.proj_h_buffer(),
                            proj_elems * 4,
                            &self.engine.stream,
                        )?;
                    }
                    self.engine.stream.synchronize()?;
                    let topk_u32 = unsafe { pinned_topk.as_slice::<u32>(topk_pairs * 2) };
                    let proj_h_slice = unsafe { pinned_proj_h.as_slice::<f32>(proj_elems) };
                    let all_cands =
                        crate::spec_arch::dflash2::merge_topk_tiles(topk_u32, steps, top_k);
                    full_draft.extend(dflash.select_candidates_from_topk(
                        last,
                        &all_cands,
                        proj_h_slice,
                    ));
                }
                let proposal = &full_draft[..k];
                timings.selector += t_s.elapsed();

                // Phase 4: Target verification (single batch of m = k + 1 <= 8 tokens)
                // using commit1 GDN recurrence + cached Verify & Settle CUDA Graphs.
                let t_v = Instant::now();
                let m = k + 1;
                for (i, id) in std::iter::once(last)
                    .chain(proposal.iter().copied())
                    .enumerate()
                {
                    let embedding = row(&self.weights.embedding[id / 1024], id % 1024, H);
                    launch!(
                        &self.engine,
                        self.ops.embed,
                        (H / 512) as u32,
                        128;
                        embedding,
                        row(&self.s.x, i, H),
                        row(&self.s.position, i, 2),
                        (pos + i) as u32
                    )?;
                }
                let mut vgraph = ws.verify_dflash_graphs[m - 2].take();
                let vres = segment(
                    &self.engine.stream,
                    self.graph.then_some(&mut vgraph),
                    || {
                        self.forward_verify_commit1(
                            &ws,
                            m,
                            false,
                            Some((&target_layer_ids, capture_ptr)),
                            &mut inner_run,
                        )
                    },
                );
                ws.verify_dflash_graphs[m - 2] = vgraph;
                vres?;
                unsafe {
                    ws.pinned_winners
                        .enqueue_from(&self.s.id, m * 8, &self.engine.stream)?;
                }
                self.engine.stream.synchronize()?;
                let winners = unsafe { ws.pinned_winners.as_slice::<u32>(2 * m) };
                target_greedy.clear();
                for pair in winners.chunks_exact(2) {
                    require((pair[0] as usize) < VOCAB, "no finite hybrid logits")?;
                    target_greedy.push(pair[0] as usize);
                }
                let (accepted, bonus) =
                    crate::speculative::verify_greedy(proposal, &target_greedy);
                if accepted < k {
                    rollbacks += 1;
                }
                self.run_settle_verify(&mut ws, m, accepted + 1, self.graph)?;
                if profile {
                    self.engine.stream.synchronize()?;
                }
                timings.verify += t_v.elapsed();

                for tok in proposal[..accepted].iter().copied().chain(std::iter::once(bonus)) {
                    history.push(tok);
                    if !on_token(tok) {
                        stopped = true;
                        break;
                    }
                }

                // Phase 5: Incremental context update for the `accepted + 1` committed tokens
                if !stopped && history.len() - prompt.len() < count {
                    let t_c = Instant::now();
                    dflash.update_context(
                        &self.engine.stream,
                        capture_ptr,
                        accepted + 1,
                        pos,
                    )?;
                    if profile {
                        self.engine.stream.synchronize()?;
                    }
                    timings.ctx_update += t_c.elapsed();
                }

                verify_steps += 1;
                proposed += k;
                accepted_total += accepted;
            }
            self.engine.stream.synchronize()?;
            let decode = t_decode.elapsed();

            Ok(DFlash2Run {
                tokens: history.split_off(prompt.len()),
                reused: reuse_len,
                ttft,
                decode,
                verify_steps,
                proposed,
                accepted: accepted_total,
                rollbacks,
                timings,
            })
        })();
        self.decode_graph = decode_graph;
        self.verify_ws = Some(ws);
        res
    }
}
