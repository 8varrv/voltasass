//! Short-context, single-sequence Qwen4 decoder. All captured addresses are stable.
use super::*;
use crate::{ngram_propose, SpeculativeMethod};
use crate::{
    gdn_chunked::{GdnChunkConfig, GdnChunkedPrefillBuffers, GdnChunkedRunner, GDN_CHUNK_SIZE},
    qwen4_loader::{self, Qwen4Weights, Weight, Weights},
    qwen4_ops as ops,
    tokenizer::Tokenizer,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};
use voltasass_kernels_attn::SplitKvD256DevLenRunner;
use voltasass_kernels_gemm::{
    build_moe_k32_indexed_cubin, build_moe_k32_n8_indexed_cubin,
    build_moe_k32_sorted_indexed_cubin, build_moe_sort_pairs_cubin,
    build_moe_softmax_topk_f32_cubin, build_qwen4_router_shared_gate_cubin,
    build_w4a16_qpn_k32_shape_variant, K32Output,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};
#[cfg(test)]
#[path = "qwen4_mtp_test.rs"]
mod mtp_reference;
const H: usize = 2048;
const VOCAB: usize = 248320;
const STATE: usize = 32 * 128 * 128;
const CONV_HISTORY: usize = 3 * 8192;
const QWEN4_PREFILL_BLOCK: usize = 32;
const QWEN4_EOS_TOKEN_IDS: [usize; 2] = [248046, 248044];
type ResultT<T> = Result<T, Box<dyn std::error::Error>>;

/// Rewrite `gdn_steps(m)` (m >= 2) so that the 60 MiB state matrix is committed
/// in-place right after token 0 (`S_0 -> S_1`) instead of after token `m - 1`.
/// Tokens `1..m` keep reading/updating `r24..r27` in registers without dirtying
/// the global state buffer, eliminating the 62.81 MiB snapshot & rollback copies.
fn gdn_steps_commit1(m: usize) -> ops::Kernel {
    let mut k = ops::gdn_steps(m);
    let image = &k.cubin;
    let word = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
    let half = |at: usize| u16::from_le_bytes(image[at..at + 2].try_into().unwrap()) as usize;
    let section = (0..half(60))
        .map(|i| word(40) as usize + i * half(58))
        .find(|&at| word(at + 8) & 4 != 0)
        .expect("executable SM70 section");
    let start = word(section + 24) as usize;
    let mut code: Vec<Instruction> = (start..start + word(section + 32) as usize)
        .step_by(16)
        .map(|at| Instruction {
            lo: word(at),
            hi: word(at + 8),
        })
        .collect();
    let operands = (1u64 << 41) - 1;
    let state_store_pat = stg_off(14, 24, Width::B128, Scope::Sys, 0);
    let state_store_idx = code
        .iter()
        .rposition(|i| {
            i.lo == state_store_pat.lo && (i.hi ^ state_store_pat.hi) & operands == 0
        })
        .expect("gdn_steps final state store");
    let state_store = code.remove(state_store_idx);

    let y0_store_pat = stg_off(16, 7, Width::B32, Scope::Sys, 0).pred(0, false);
    let y0_store_idx = code
        .iter()
        .position(|i| i.lo == y0_store_pat.lo && (i.hi ^ y0_store_pat.hi) & operands == 0)
        .expect("gdn_steps j=0 output store");
    let insert_at = y0_store_idx + 1;
    // Wait until STG.128 has read r24..r27 before j=1 overwrites them in registers.
    code.insert(insert_at, state_store.with_read_sb(5));
    let next = code[insert_at + 1];
    code[insert_at + 1] = next.with_wait(next.decode_control().wait_mask | 32);

    k.manifest.name.push_str("_commit1");
    k.cubin = emit_cubin(&k.manifest, &code);
    k
}

struct Op {
    f: CudaFunction,
    blocks: u32,
    threads: u32,
}
impl Op {
    fn run(&self, e: &DecodeEngine, args: &[u64]) -> R<()> {
        self.run_rows(e, 1, args)
    }
    fn run_rows(&self, e: &DecodeEngine, m: usize, args: &[u64]) -> R<()> {
        let mut argv = [ptr::null_mut(); 9];
        for (dst, arg) in argv.iter_mut().zip(args) {
            *dst = ptr::from_ref(arg).cast_mut().cast();
        }
        // These elementwise images accept only pointers. Their device storage is model-owned.
        unsafe {
            self.f.launch(
                [self.blocks, 1, m as u32],
                [self.threads, 1, 1],
                0,
                e.stream.as_raw(),
                &mut argv[..args.len()],
            )
        }
    }
}
// Each field is a contiguous candidate-major array with a fixed row stride.
macro_rules! scratch {
    ($($field:ident: $width:expr),+ $(,)?) => {
        struct Scratch { $($field: DeviceBuffer),+ }
        #[derive(Clone, Copy)]
        struct Row { $($field: u64),+ }
        impl Scratch {
            fn new(ctx: &CudaContext) -> R<Self> { Self::batch(ctx, 1) }
            fn batch(ctx: &CudaContext, m: usize) -> R<Self> {
                Ok(Self { $($field: ctx.alloc(m * ($width) * 4)?),+ })
            }
            fn bytes(&self) -> usize { 0 $(+ self.$field.size_bytes())+ }
            fn row(&self, j: usize) -> Row {
                Row { $($field: self.$field.device_ptr() + (j * ($width) * 4) as u64),+ }
            }
        }
    }
}
scratch! {
    streams: 8192,
    norm: 8192,
    down: 260,
    up: 8192,
    x: H,
    y: H,
    input: 12288,
    mix: 4096,
    q: 8192,
    k: 512,
    v: 512,
    lse: 16,
    gates: 64,
    params: 64,
    ids: 8,
    sorted_pairs: 8,
    weights: 8,
    mid: 8 * 512,
    partials: 8 * H,
    shared: H,
    shared_gate: 1,
    ple: H,
    history: 9 * 8192,
    step: 70,
    router_logits: 256,
    logits: VOCAB,
    tmp: 512,
    winner: 2,
}
struct VerifyBatch {
    graphs: [Option<CudaGraphExec>; 4],
    /// Indexed by `((m - 2) * 5 + (committed - 1)) * 2 + usize::from(has_draft)`.
    settle_graphs: Vec<Option<CudaGraphExec>>,
    scratch: Scratch,
    /// Only the 3x8192 conv1d history per GDN layer (2.88 MiB total vs 62.81 MiB).
    before_conv: Vec<DeviceBuffer>,
    raw: DeviceBuffer,
    params: DeviceBuffer,
    /// Per-layer filtered GDN qkv & gates so full-accept settle skips re-filtering.
    gdn_q: DeviceBuffer,
    gdn_gates: DeviceBuffer,
    half: DeviceBuffer,
    host_ple: PinnedUpload,
    host_step: PinnedUpload,
    m: usize,
}
impl VerifyBatch {
    fn new(ctx: &CudaContext, m: usize) -> R<Self> {
        Ok(Self {
            graphs: Default::default(),
            settle_graphs: (0..40).map(|_| None).collect(),
            scratch: Scratch::batch(ctx, m)?,
            before_conv: (0..30)
                .map(|_| ctx.alloc(CONV_HISTORY * 4))
                .collect::<R<_>>()?,
            raw: ctx.alloc(30 * m * 12288 * 4)?,
            params: ctx.alloc(30 * m * 64 * 4)?,
            gdn_q: ctx.alloc(30 * m * 8192 * 4)?,
            gdn_gates: ctx.alloc(30 * m * 64 * 4)?,
            half: ctx.alloc(m * H * 8)?,
            host_ple: PinnedUpload::new(ctx, m * H * 4)?,
            host_step: PinnedUpload::new(ctx, m * 70 * 4)?,
            m,
        })
    }
    fn settle_slot(m: usize, committed: usize, has_draft: bool) -> usize {
        ((m - 2) * 5 + (committed - 1)) * 2 + usize::from(has_draft)
    }
    fn gdn_row(&self, layer: usize, j: usize) -> Row {
        let slot = ((layer - layer / 4) * self.m + j) as u64;
        Row {
            input: self.raw.device_ptr() + slot * 12288 * 4,
            params: self.params.device_ptr() + slot * 64 * 4,
            q: self.gdn_q.device_ptr() + slot * 8192 * 4,
            gates: self.gdn_gates.device_ptr() + slot * 64 * 4,
            ..self.scratch.row(j)
        }
    }
}
enum Cache {
    Gdn(DeviceBuffer),
    Qsa(DeviceBuffer, DeviceBuffer),
}
struct Kernels {
    point: HashMap<String, Op>,
    gem: HashMap<(usize, usize, bool), (CudaFunction, GemvLaunchConfig)>,
    candidate_gem: HashMap<(usize, usize, u32), (CudaFunction, GemvLaunchConfig)>,
    multivec: Vec<[CudaFunction; 4]>,
    hmma: CudaFunction,
    hmma_small_m_w4: CudaFunction,
    hmma_small_m_w8: CudaFunction,
    router_logits: CudaFunction,
    router_topk: CudaFunction,
    candidate_experts: [CudaFunction; 4],
    sort_pairs: [CudaFunction; 4],
    sorted_gate: CudaFunction,
    sorted_down: CudaFunction,
    paired: CudaFunction,
    down: CudaFunction,
    zero: CudaFunction,
    topk_tiles: CudaFunction,
    attn: SplitKvD256DevLenRunner,
    splits: u32,
}
#[derive(Default)]
pub struct Qwen4Run {
    pub tokens: Vec<usize>,
    pub ttft: Duration,
    pub ple_lookup: Duration,
    pub ple_lookup_max: Duration,
    pub decode: Duration,
    pub proposed: usize,
    pub accepted: usize,
    pub steps: usize,
    pub verify: Duration,
    pub draft: Duration,
    pub workspace_bytes: usize,
    pub graph_launches: usize,
}
struct Qwen4PrefillWorkspace {
    max_m: usize,
    streams: DeviceBuffer,
    norm: DeviceBuffer,
    down: DeviceBuffer,
    up: DeviceBuffer,
    x: DeviceBuffer,
    y: DeviceBuffer,
    input: DeviceBuffer,
    mix: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    lse: DeviceBuffer,
    gates: DeviceBuffer,
    params: DeviceBuffer,
    ids: DeviceBuffer,
    weights: DeviceBuffer,
    mid: DeviceBuffer,
    partials: DeviceBuffer,
    shared: DeviceBuffer,
    shared_gate: DeviceBuffer,
    ple: DeviceBuffer,
    step: DeviceBuffer,
    router_logits: DeviceBuffer,
    half: DeviceBuffer,
    host_ple: PinnedUpload,
    host_step: PinnedUpload,
    gdn_bufs: GdnChunkedPrefillBuffers,
}
impl Qwen4PrefillWorkspace {
    fn new(ctx: &CudaContext, max_m: usize) -> R<Self> {
        let a = |n: usize| ctx.alloc(max_m * n * 4);
        Ok(Self {
            max_m,
            streams: a(8192)?,
            norm: a(8192)?,
            down: a(260)?,
            up: a(8192)?,
            x: a(H)?,
            y: a(H)?,
            input: a(12288)?,
            mix: a(4096)?,
            q: a(8192)?,
            k: a(512)?,
            v: a(512)?,
            lse: a(16)?,
            gates: a(64)?,
            params: a(64)?,
            ids: a(8)?,
            weights: a(8)?,
            mid: a(8 * 512)?,
            partials: a(8 * H)?,
            shared: a(H)?,
            shared_gate: a(1)?,
            ple: a(H)?,
            step: a(70)?,
            router_logits: a(256)?,
            half: ctx.alloc(max_m * H * 4)?,
            host_ple: PinnedUpload::new(ctx, max_m * H * 4)?,
            host_step: PinnedUpload::new(ctx, max_m * 70 * 4)?,
            gdn_bufs: GdnChunkedPrefillBuffers::new(ctx, GdnChunkConfig::qwen4_35b(), max_m)?,
        })
    }
    fn row(&self, j: usize) -> Row {
        Row {
            streams: self.streams.device_ptr() + (j * 8192 * 4) as u64,
            norm: self.norm.device_ptr() + (j * 8192 * 4) as u64,
            down: self.down.device_ptr() + (j * 260 * 4) as u64,
            up: self.up.device_ptr() + (j * 8192 * 4) as u64,
            x: self.x.device_ptr() + (j * H * 4) as u64,
            y: self.y.device_ptr() + (j * H * 4) as u64,
            input: self.input.device_ptr() + (j * 12288 * 4) as u64,
            mix: self.mix.device_ptr() + (j * 4096 * 4) as u64,
            q: self.q.device_ptr() + (j * 8192 * 4) as u64,
            k: self.k.device_ptr() + (j * 512 * 4) as u64,
            v: self.v.device_ptr() + (j * 512 * 4) as u64,
            lse: self.lse.device_ptr() + (j * 16 * 4) as u64,
            gates: self.gates.device_ptr() + (j * 64 * 4) as u64,
            params: self.params.device_ptr() + (j * 64 * 4) as u64,
            ids: self.ids.device_ptr() + (j * 8 * 4) as u64,
            sorted_pairs: 0,
            weights: self.weights.device_ptr() + (j * 8 * 4) as u64,
            mid: self.mid.device_ptr() + (j * 8 * 512 * 4) as u64,
            partials: self.partials.device_ptr() + (j * 8 * H * 4) as u64,
            shared: self.shared.device_ptr() + (j * H * 4) as u64,
            shared_gate: self.shared_gate.device_ptr() + (j * 4) as u64,
            ple: self.ple.device_ptr() + (j * H * 4) as u64,
            history: 0,
            step: self.step.device_ptr() + (j * 70 * 4) as u64,
            router_logits: self.router_logits.device_ptr() + (j * 256 * 4) as u64,
            logits: 0,
            tmp: 0,
            winner: 0,
        }
    }
}
/// Target-layer feature tap point for DFlash 2 context extraction in 4-stream HC Qwen4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4DFlash2Tap {
    /// `attn_mix` (`s.x` after `hc_attn`) at layer `id` (`target_layer_ids`).
    AttnMix,
    /// `attn_mix` (`s.x` after `hc_attn`) at layer `id + 1` (post-layer HC read of layer `id`).
    AttnMixNext,
    /// `attn_mix` (`s.x` after `hc_attn`) at layer `id - 1` (1-indexed -> 0-indexed).
    AttnMixPrev,
    /// `ffn_mix` (`s.x` after `hc_ffn`) at layer `id`.
    FfnMix,
    /// Stream 0 of the 4-stream residual (`s.streams[0..H]`) after layer `id` MoE.
    Stream0After,
    /// Sum of the 4 residual streams (`s.streams`) after layer `id` MoE (scale-invariant under `hidden_norm`).
    StreamSumAfter,
    /// Sum of the 4 residual streams (`s.streams`) after layer `id - 1` MoE (entering layer `id`).
    StreamSumBefore,
}

struct DFlash2Qwen4Workspace {
    graphs: [Option<CudaGraphExec>; 4],
    capture_buf: DeviceBuffer,
    embed_buf: DeviceBuffer,
    emb_step: DeviceBuffer,
    emb_streams: DeviceBuffer,
    draft_half: DeviceBuffer,
    draft_logits: DeviceBuffer,
    draft_winners: DeviceBuffer,
    pinned_draft_winners: voltasass_runtime::PinnedDownload,
    topk_dev: Option<DeviceBuffer>,
    pinned_topk: Option<voltasass_runtime::PinnedDownload>,
    topk_k: usize,
    pinned_proj_h: Option<voltasass_runtime::PinnedDownload>,
    pinned_proj_h_elems: usize,
    max_cap_rows: usize,
    block_size: usize,
    target_layer_ids: Vec<usize>,
    tap: Qwen4DFlash2Tap,
}

impl DFlash2Qwen4Workspace {
    fn new(
        ctx: &CudaContext,
        max_cap_rows: usize,
        block_size: usize,
        target_layer_ids: Vec<usize>,
        tap: Qwen4DFlash2Tap,
    ) -> R<Self> {
        let num_layers = target_layer_ids.len();
        let max_steps = block_size - 1;
        Ok(Self {
            graphs: Default::default(),
            capture_buf: ctx.alloc(max_cap_rows * num_layers * H * 4)?,
            embed_buf: ctx.alloc(block_size * H * 4)?,
            emb_step: ctx.alloc(70 * 4)?,
            emb_streams: ctx.alloc(8192 * 4)?,
            draft_half: ctx.alloc(max_steps * H * 4)?,
            draft_logits: ctx.alloc(max_steps * VOCAB * 4)?,
            draft_winners: ctx.alloc(max_steps * 8)?,
            pinned_draft_winners: voltasass_runtime::PinnedDownload::new(ctx, max_steps * 8)?,
            topk_dev: None,
            pinned_topk: None,
            topk_k: 0,
            pinned_proj_h: None,
            pinned_proj_h_elems: 0,
            max_cap_rows,
            block_size,
            target_layer_ids,
            tap,
        })
    }
    fn ensure_selector_buffers(
        &mut self,
        ctx: &CudaContext,
        max_steps: usize,
        top_k: usize,
        selector_rank: usize,
    ) -> R<()> {
        let topk_bytes = max_steps * crate::hybrid::ops::TOPK_TILES as usize * top_k * 8;
        if self.topk_dev.as_ref().is_none_or(|b| b.size_bytes() < topk_bytes) || self.topk_k != top_k {
            self.topk_dev = Some(ctx.alloc(topk_bytes)?);
            self.pinned_topk = Some(voltasass_runtime::PinnedDownload::new(ctx, topk_bytes)?);
            self.topk_k = top_k;
        }
        let proj_elems = max_steps * selector_rank;
        if self.pinned_proj_h.is_none() || self.pinned_proj_h_elems < proj_elems {
            self.pinned_proj_h = Some(voltasass_runtime::PinnedDownload::new(ctx, proj_elems * 4)?);
            self.pinned_proj_h_elems = proj_elems;
        }
        Ok(())
    }
}

pub struct Qwen4Model {
    verify_workspace: Option<VerifyBatch>,
    prefill_workspace: Option<Qwen4PrefillWorkspace>,
    draft_workspace: Option<([Option<CudaGraphExec>; 2], Scratch)>,
    dflash_workspace: Option<DFlash2Qwen4Workspace>,
    graph: Option<CudaGraphExec>,
    gdn_runner: GdnChunkedRunner,
    e: DecodeEngine,
    w: Qwen4Weights,
    s: Scratch,
    caches: Vec<Cache>,
    mtp_cache: Option<Cache>,
    ops: Kernels,
    host_e: PinnedUpload,
    host_step: PinnedUpload,
    capacity: usize,
    enabled: bool,
    chunked_gdn: bool,
    pub tokenizer: Tokenizer,
    pub resident_bytes: usize,
    pub host_ple_bytes: usize,
}
impl Qwen4Model {
    pub fn load(path: &Path, ctx: CudaContext, capacity: usize) -> ResultT<Self> {
        Self::load_with_mtp(path, ctx, capacity, false)
    }
    pub fn load_with_mtp(
        path: &Path,
        ctx: CudaContext,
        capacity: usize,
        mtp: bool,
    ) -> ResultT<Self> {
        require(
            (1..=2048).contains(&capacity),
            "Qwen4 dense capacity must be 1..=2048",
        )?;
        let tokenizer = Tokenizer::from_gguf(&voltasass_gguf::reader::Gguf::open(path)?)?;
        let before = ctx.memory_info()?.0;
        let w = qwen4_loader::load_with_mtp(path, &ctx, mtp)?;
        let e = DecodeEngine::new(ctx.clone())?;
        let a = |n: usize| ctx.alloc(n * 4);
        let s = Scratch::new(&ctx)?;
        let caches = (0..40)
            .map(|i| {
                if i % 4 == 3 {
                    Ok(Cache::Qsa(a(capacity * 512)?, a(capacity * 512)?))
                } else {
                    Ok(Cache::Gdn(a(STATE + 3 * 8192)?))
                }
            })
            .collect::<R<Vec<_>>>()?;
        let mtp_cache = if mtp {
            Some(Cache::Qsa(a(capacity * 512)?, a(capacity * 512)?))
        } else {
            None
        };
        let load = |(m, b): (KernelManifest, Vec<u8>)| ctx.load_cubin(&b)?.get_function(&m.name);
        let mut point = HashMap::new();
        for k in [
            ops::embed_k16(),
            ops::mtp_embed_norm(),
            ops::mtp_hidden_norm(),
            ops::hc_stream_norm_4x2048(),
            ops::hc_read_collapse(),
            ops::hc_inject_norm(false),
            ops::ple_gate(),
            ops::ple_conv(true),
            ops::gdn_conv4_l2_gates(),
            ops::gdn_conv4_with_output(true),
            ops::gdn_recurrence(),
            ops::gdn_steps(2),
            ops::gdn_steps(3),
            ops::gdn_steps(4),
            ops::gdn_steps(5),
            gdn_steps_commit1(2),
            gdn_steps_commit1(3),
            gdn_steps_commit1(4),
            gdn_steps_commit1(5),
            ops::gdn_output_norm(),
            ops::qsa_prep(capacity as u32),
            ops::qsa_prepare(capacity as u32, true),
            ops::hc_inject_norm(true),
            ops::dot_rows(64, false),
        ]
        .into_iter()
        .chain((2..=5).map(ops::gdn_conv4_sequence))
        {
            // Pitches are in FP32 words. A zero shares the parameter across rows.
            let pitches: &[u32] = match k.manifest.name.as_str() {
                "hc_read_collapse" => &[8192, 8192, 2048],
                "qwen4_hc_inject_norm" => &[8192, 260, 2048, 0, 8192],
                "qwen4_moe_reduce_hc_inject_norm" => &[8192, 260, 16384, 0, 8192, 8, 2048, 1],
                "qwen4_beta_alpha" => &[2048, 0, 64],
                "qwen4_gdn_output_norm" => &[4096, 4096, 0, 12288],
                "hc_stream_norm_4x2048" => &[8192, 8192, 0],
                "qwen4_embed" => &[0, 0, 70, 8192],
                "qwen4_qsa_prep" => &[8192, 512, 512, 0, 0, 8192, 0, 0, 70],
                _ => &[],
            };
            if !pitches.is_empty() {
                let regs: Vec<_> = (0..k.manifest.params.len())
                    .map(|i| 10 + 2 * i as u8)
                    .collect();
                let fields: Vec<_> = regs
                    .iter()
                    .copied()
                    .zip(pitches.iter().copied())
                    .filter(|&(_, pitch)| pitch != 0)
                    .collect();
                let image =
                    ops::candidate_grid((k.manifest.clone(), k.cubin.clone()), &regs, &fields);
                point.insert(
                    format!("{}_batch", k.manifest.name),
                    Op {
                        f: load(image)?,
                        blocks: k.blocks,
                        threads: k.threads,
                    },
                );
            }
            point.insert(
                k.manifest.name.clone(),
                Op {
                    f: load((k.manifest, k.cubin))?,
                    blocks: k.blocks,
                    threads: k.threads,
                },
            );
        }
        let mut gem = HashMap::new();
        let mut candidate_gem = HashMap::new();
        for group in std::iter::once(&w.global)
            .chain(&w.layers)
            .chain(w.mtp.iter())
        {
            for (name, weight) in group {
                if weight.layout != qwen4_loader::Layout::K32 || weight.experts != 1 {
                    continue;
                }
                let key = (weight.rows, weight.columns, name == "ffn_gate_shexp.weight");
                if let std::collections::hash_map::Entry::Vacant(slot) = gem.entry(key) {
                    let (m, b, cfg) = match key {
                        (256 | 260, 8192, false) => {
                            let (m, b) = voltasass_kernels_gemm::build_qwen4_hc_down_multiwarp(4);
                            (
                                m,
                                b,
                                GemvLaunchConfig {
                                    grid: [(key.0 as u32).div_ceil(4), 1, 1],
                                    block: [256, 1, 1],
                                    warps: 8,
                                    sub_k: 8,
                                },
                            )
                        }
                        (8192, 256, false) | (2048, 512, false) | (512 | 2048, 2048, false) => {
                            let (m, b) = build_w4a16_qpn_k32_shape_variant(
                                key.0,
                                key.1,
                                K32Output::Store,
                                4,
                                4,
                            );
                            (
                                m,
                                b,
                                GemvLaunchConfig {
                                    grid: [(key.0 as u32).div_ceil(32) * 4, 1, 1],
                                    block: [128, 1, 1],
                                    warps: 4,
                                    sub_k: 4,
                                },
                            )
                        }
                        _ => select_w4a16_qpn_k32_gemv_cubin(key.0, key.1, key.2),
                    };
                    if matches!(
                        key,
                        (8192, 256, false)
                            | (2048, 512, false)
                            | (512 | 2048, 2048, false)
                    ) {
                        // Keep the production N8/W4 body and reduction order.
                        // HC up reads 256 columns from either a 256- or 260-word row.
                        let pitches = std::iter::once(key.1 as u32)
                            .chain((key.0 == 8192 && key.1 == 256).then_some(260));
                        for stride in pitches {
                            let image = ops::candidate_grid(
                                (m.clone(), b.clone()),
                                &[2, 4, 6, 19, 20, 24, 21],
                                &[(2, stride), (6, key.0 as u32)],
                            );
                            candidate_gem.insert((key.0, key.1, stride), (load(image)?, cfg));
                        }
                    }
                    slot.insert((load((m, b))?, cfg));
                }
            }
        }
        let splits = (capacity as u32)
            .div_ceil(8)
            .next_power_of_two()
            .clamp(2, if capacity <= 128 { 4 } else { 32 });
        let ops = Kernels {
            point,
            gem,
            candidate_gem,
            multivec: (2..=5)
                .map(|m| {
                    use voltasass_kernels_gemm::*;
                    Ok([
                        load(ops::multivec_image(
                            build_w4a16_qpn_k32_multivec_cubin(m),
                            false,
                        ))?,
                        load(ops::multivec_image(
                            build_w4a16_qpn_k32_multivec_paired_swiglu_cubin(m),
                            false,
                        ))?,
                        load(ops::multivec_image(
                            build_w4a16_qpn_k32_multivec_hc_down_cubin(m),
                            false,
                        ))?,
                        load(ops::multivec_image(
                            build_w4a16_qpn_k32_multivec_cubin(m),
                            true,
                        ))?,
                    ])
                })
                .collect::<R<_>>()?,
            hmma: load(voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_compensated_cubin())?,
            hmma_small_m_w4: load(
                voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(4),
            )?,
            hmma_small_m_w8: load(
                voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_small_m_compensated_cubin(8),
            )?,
            router_logits: load(build_qwen4_router_shared_gate_cubin())?,
            router_topk: load(build_moe_softmax_topk_f32_cubin(256, 8))?,
            candidate_experts: [
                load(ops::candidate_grid(
                    build_qwen4_router_shared_gate_cubin(),
                    &[2, 4, 6, 16, 18],
                    &[(2, 2048), (6, 256), (18, 1)],
                ))?,
                load(ops::candidate_grid(
                    build_moe_softmax_topk_f32_cubin(256, 8),
                    &[2, 6, 8],
                    &[(2, 256), (6, 8), (8, 8)],
                ))?,
                load(ops::candidate_grid(
                    build_moe_k32_indexed_cubin(4, 2, true, false),
                    &[2, 4, 6, 19, 20, 24, 21, 8, 10],
                    &[(2, 2048), (6, 4096), (8, 8)],
                ))?,
                load(ops::candidate_grid(
                    build_moe_k32_indexed_cubin(2, 1, false, true),
                    &[2, 4, 6, 19, 20, 24, 21, 8, 10],
                    &[(2, 4096), (6, 16384), (8, 8)],
                ))?,
            ],
            sort_pairs: [
                load(build_moe_sort_pairs_cubin(16))?,
                load(build_moe_sort_pairs_cubin(24))?,
                load(build_moe_sort_pairs_cubin(32))?,
                load(build_moe_sort_pairs_cubin(40))?,
            ],
            sorted_gate: load(build_moe_k32_sorted_indexed_cubin(4, 2, true, true))?,
            sorted_down: load(build_moe_k32_sorted_indexed_cubin(2, 1, false, true))?,
            paired: load(build_moe_k32_n8_indexed_cubin(true))?,
            down: load(build_moe_k32_indexed_cubin(2, 1, false, true))?,
            zero: load(super::hybrid::ops::zero_state())?,
            topk_tiles: load(super::hybrid::ops::topk_tiles())?,
            attn: ops::qsa_attention(&ctx, capacity as u32, splits)?,
            splits,
        };
        let host_e = PinnedUpload::new(&ctx, H * 4)?;
        let host_step = PinnedUpload::new(&ctx, 70 * 4)?;
        let gdn_runner = GdnChunkedRunner::new(&ctx)?;
        ctx.synchronize()?;
        let resident_bytes = before.saturating_sub(ctx.memory_info()?.0);
        let host_ple_bytes = w.ple.size_bytes();
        Ok(Self {
            verify_workspace: None,
            prefill_workspace: None,
            draft_workspace: None,
            dflash_workspace: None,
            graph: None,
            gdn_runner,
            e,
            w,
            s,
            caches,
            mtp_cache,
            ops,
            host_e,
            host_step,
            capacity,
            enabled: false,
            chunked_gdn: true,
            tokenizer,
            resident_bytes,
            host_ple_bytes,
        })
    }
    pub fn set_graph(&mut self, enabled: bool) {
        self.enabled = enabled;
    }
    pub fn set_chunked_gdn(&mut self, enabled: bool) {
        self.chunked_gdn = enabled;
    }
    pub fn chunked_gdn_enabled(&self) -> bool {
        self.chunked_gdn
    }
    pub fn vocab_size(&self) -> usize {
        VOCAB
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn eos_token_ids(&self) -> &'static [usize] {
        &QWEN4_EOS_TOKEN_IDS
    }
    fn op(&self, name: &str, args: &[u64]) -> R<()> {
        self.ops.point[name].run(&self.e, args)
    }
    fn proj(&self, w: &Weight, x: u64, y: u64, paired: bool) -> R<()> {
        let (f, cfg) = &self.ops.gem[&(w.rows, w.columns, paired)];
        let n = w.rows as u32;
        let k = w.columns as u32;
        launch_grid!(self.e,f,cfg.grid,cfg.block[0];x,w.buffer.device_ptr(),y,n,k,n.next_multiple_of(32)*k/2,k)
    }
    fn hc(&self, s: &Row, w: &Weights, stem: &str, inject: bool, needs_norm: bool) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        if needs_norm {
            self.op(
                "hc_stream_norm_4x2048",
                &[
                    s.streams,
                    s.norm,
                    p(&w[&format!("{stem}_norm.weight")].buffer),
                ],
            )?;
        }
        let down = if inject { "down_inject" } else { "down" };
        self.proj(&w[&format!("{stem}_{down}.weight")], s.norm, s.down, false)?;
        self.proj(&w[&format!("{stem}_up.weight")], s.down, s.up, false)?;
        self.op("hc_read_collapse", &[s.norm, s.up, s.x])
    }
    fn ple(&self, s: &Row, w: &Weights) -> R<()> {
        self.proj(&w["ple_key.weight"], s.ple, s.up, false)?;
        self.proj(&w["ple_value.weight"], s.ple, s.y, false)?;
        self.ple_finish(s, w)
    }
    fn ple_finish(&self, s: &Row, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        self.op(
            "hc_stream_norm_4x2048",
            &[s.up, s.up, p(&w["ple_norm_key.weight"].buffer)],
        )?;
        self.op("ple_gate", &[s.up, s.norm, s.y, s.input])?;
        self.op(
            "hc_stream_norm_4x2048",
            &[s.input, s.norm, p(&w["ple_norm_conv.weight"].buffer)],
        )?;
        let h = p(&self.s.history);
        self.op(
            "ple_conv_inject",
            &[
                s.streams,
                s.input,
                s.norm,
                h,
                h,
                h,
                p(&w["ple_conv1d.weight"].buffer),
                s.step + 12,
            ],
        )
    }
    fn mixer(&self, s: &Row, w: &Weights, cache: &Cache) -> R<()> {
        let x = s.x;
        let input = s.input;
        let mix = s.mix;
        match cache {
            Cache::Gdn(_) => self.proj(&w["attn_qkv_gate.weight"], x, input, false)?,
            Cache::Qsa(_, _) => {
                self.proj(&w["attn_q.weight"], x, input, false)?;
                self.proj(&w["attn_k.weight"], x, s.k, false)?;
                self.proj(&w["attn_v.weight"], x, s.v, false)?;
            }
        }
        let out = self.mix_state(s, w, cache)?;
        self.proj(&w[out], mix, s.y, false)
    }
    fn mix_state(&self, s: &Row, w: &Weights, cache: &Cache) -> R<&'static str> {
        let p = DeviceBuffer::device_ptr;
        let x = s.x;
        let input = s.input;
        let mix = s.mix;
        let wp = |name: &str| p(&w[name].buffer);
        Ok(match cache {
            Cache::Gdn(state) => {
                self.op(
                    "qwen4_beta_alpha",
                    &[x, wp("ssm_beta_alpha.weight"), s.params],
                )?;
                self.op(
                    "qwen4_gdn_conv4_l2_gates",
                    &[
                        input,
                        wp("ssm_conv1d.weight"),
                        p(state) + (STATE * 4) as u64,
                        s.params,
                        wp("ssm_a"),
                        wp("ssm_dt.bias"),
                        s.gates,
                    ],
                )?;
                self.op("qwen4_gdn_recurrence", &[input, s.gates, p(state), mix])?;
                self.op(
                    "qwen4_gdn_output_norm",
                    &[mix, mix, wp("ssm_norm.weight"), input + 8192 * 4],
                )?;
                "ssm_out.weight"
            }
            Cache::Qsa(kc, vc) => {
                self.op(
                    "qwen4_qsa_prep",
                    &[
                        input,
                        s.k,
                        s.v,
                        wp("attn_q_norm.weight"),
                        wp("attn_k_norm.weight"),
                        s.q,
                        p(kc),
                        p(vc),
                        s.step,
                    ],
                )?;
                unsafe {
                    self.ops.attn.launch_with_gate(
                        &self.e.stream,
                        s.q,
                        p(kc),
                        p(vc),
                        mix,
                        s.lse,
                        s.step + 8,
                        self.ops.splits,
                        0.0625,
                        Some(input),
                    )?;
                }
                "attn_output.weight"
            }
        })
    }
    fn indexed(&self, s: &Row, w: &Weights, m: usize) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let x = s.x;
        let ids = s.ids;
        let weights = s.weights;
        let rlogits = s.router_logits;
        let [router, topk, paired, down] = if m == 1 {
            [
                &self.ops.router_logits,
                &self.ops.router_topk,
                &self.ops.paired,
                &self.ops.down,
            ]
        } else {
            self.ops.candidate_experts.each_ref()
        };
        launch_grid!(self.e,router,[257,1,m as u32],128;x,p(&w["ffn_gate_inp.weight"].buffer),rlogits,p(&w["ffn_gate_inp_shexp.weight"].buffer),s.shared_gate)?;
        launch_grid!(self.e,topk,[1,1,m as u32],256;rlogits,ids,weights)?;
        let wg = &w["ffn_gate_exps.weight"];
        let (ng, kg) = (wg.rows as u32, wg.columns as u32);
        let wd = &w["ffn_down_exps.weight"];
        let (nd, kd) = (wd.rows as u32, wd.columns as u32);
        if (2..=5).contains(&m) && s.sorted_pairs != 0 {
            let total_slots = (m * 8) as u32;
            let sort_fn = &self.ops.sort_pairs[m - 2];
            launch_grid!(self.e,sort_fn,[1,1,1],total_slots.next_multiple_of(32);ids,s.sorted_pairs)?;
            launch_grid!(self.e,&self.ops.sorted_gate,[2*ng.div_ceil(32),total_slots,1],128;x,p(&wg.buffer),s.mid,ng,kg,ng*kg/2,kg,ids,wg.expert_stride_bytes as u64,s.sorted_pairs)?;
            launch_grid!(self.e,&self.ops.sorted_down,[nd.div_ceil(32),total_slots,1],64;s.mid,p(&wd.buffer),s.partials,nd,kd,nd*kd/2,kd,ids,wd.expert_stride_bytes as u64,s.sorted_pairs)?;
        } else {
            let gate_sub = if m == 1 { 4u32 } else { 2u32 };
            launch_grid!(self.e,paired,[gate_sub*ng.div_ceil(32),8,m as u32],128;x,p(&wg.buffer),s.mid,ng,kg,ng*kg/2,kg,ids,wg.expert_stride_bytes as u64)?;
            launch_grid!(self.e,down,[nd.div_ceil(32),8,m as u32],64;s.mid,p(&wd.buffer),s.partials,nd,kd,nd*kd/2,kd,ids,wd.expert_stride_bytes as u64)?;
        }
        Ok(())
    }
    fn moe(&self, s: &Row, w: &Weights, next_gamma: &Weight) -> R<()> {
        let x = s.x;
        self.indexed(s, w, 1)?;
        self.proj(&w["ffn_gate_shexp.weight"], x, s.mid, true)?;
        self.proj(&w["ffn_down_shexp.weight"], s.mid, s.shared, false)?;
        self.finish_moe(s, next_gamma)
    }
    fn finish_moe(&self, s: &Row, next_gamma: &Weight) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let weights = s.weights;
        self.op(
            "qwen4_moe_reduce_hc_inject_norm",
            &[
                s.streams,
                s.down + 1024,
                s.partials,
                p(&next_gamma.buffer),
                s.norm,
                weights,
                s.shared,
                s.shared_gate,
            ],
        )
    }
    fn embed(&self, s: &Row) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let emb = p(&self.w.global["token_embd.weight"].buffer);
        self.op(
            "qwen4_embed",
            &[emb, emb + (H * VOCAB / 2) as u64, s.step, s.streams],
        )
    }
    fn inject(&self, s: &Row, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        self.op(
            "qwen4_hc_inject_norm",
            &[
                s.streams,
                s.down + 1024,
                s.y,
                p(&w["hc_ffn_norm.weight"].buffer),
                s.norm,
            ],
        )
    }
    fn next_gamma(&self, i: usize) -> &Weight {
        match self.w.layers.get(i + 1) {
            Some(next) if i == 0 => &next["ple_norm_query.weight"],
            Some(next) => &next["hc_attn_norm.weight"],
            None => &self.w.global["output_hc_norm.weight"],
        }
    }
    fn capture_dflash2_attn_mix(
        &self,
        layer_idx: usize,
        m: usize,
        x_ptr: u64,
        capture: Option<(&[usize], u64, Qwen4DFlash2Tap)>,
    ) -> R<()> {
        let Some((ids, cap_ptr, tap)) = capture else {
            return Ok(());
        };
        let slot = match tap {
            Qwen4DFlash2Tap::AttnMix => ids.iter().position(|&id| id == layer_idx),
            Qwen4DFlash2Tap::AttnMixNext => {
                if layer_idx > 0 {
                    ids.iter().position(|&id| id + 1 == layer_idx)
                } else {
                    None
                }
            }
            Qwen4DFlash2Tap::AttnMixPrev => ids.iter().position(|&id| id == layer_idx + 1),
            Qwen4DFlash2Tap::FfnMix
            | Qwen4DFlash2Tap::Stream0After
            | Qwen4DFlash2Tap::StreamSumAfter
            | Qwen4DFlash2Tap::StreamSumBefore => None,
        };
        if let Some(slot) = slot {
            prefill::layout(
                &self.e,
                &self.e.batch.copy,
                x_ptr,
                cap_ptr + (slot * H * 4) as u64,
                [0; 2],
                [H as u32, m as u32, 1],
                [H as u32, 0],
                [(ids.len() * H) as u32, 0],
            )?;
        }
        Ok(())
    }

    fn capture_dflash2_ffn_mix(
        &self,
        layer_idx: usize,
        m: usize,
        x_ptr: u64,
        capture: Option<(&[usize], u64, Qwen4DFlash2Tap)>,
    ) -> R<()> {
        let Some((ids, cap_ptr, Qwen4DFlash2Tap::FfnMix)) = capture else {
            return Ok(());
        };
        if let Some(slot) = ids.iter().position(|&id| id == layer_idx) {
            prefill::layout(
                &self.e,
                &self.e.batch.copy,
                x_ptr,
                cap_ptr + (slot * H * 4) as u64,
                [0; 2],
                [H as u32, m as u32, 1],
                [H as u32, 0],
                [(ids.len() * H) as u32, 0],
            )?;
        }
        Ok(())
    }

    fn capture_dflash2_after_layer(
        &self,
        layer_idx: usize,
        m: usize,
        streams_ptr: u64,
        capture: Option<(&[usize], u64, Qwen4DFlash2Tap)>,
    ) -> R<()> {
        let Some((ids, cap_ptr, tap)) = capture else {
            return Ok(());
        };
        let slot = match tap {
            Qwen4DFlash2Tap::Stream0After | Qwen4DFlash2Tap::StreamSumAfter => {
                ids.iter().position(|&id| id == layer_idx)
            }
            Qwen4DFlash2Tap::StreamSumBefore => ids.iter().position(|&id| id == layer_idx + 1),
            Qwen4DFlash2Tap::AttnMix
            | Qwen4DFlash2Tap::AttnMixNext
            | Qwen4DFlash2Tap::AttnMixPrev
            | Qwen4DFlash2Tap::FfnMix => None,
        };
        let Some(slot) = slot else {
            return Ok(());
        };
        match tap {
            Qwen4DFlash2Tap::Stream0After => {
                prefill::layout(
                    &self.e,
                    &self.e.batch.copy,
                    streams_ptr,
                    cap_ptr + (slot * H * 4) as u64,
                    [0; 2],
                    [H as u32, m as u32, 1],
                    [8192, 0],
                    [(ids.len() * H) as u32, 0],
                )?;
            }
            Qwen4DFlash2Tap::StreamSumAfter | Qwen4DFlash2Tap::StreamSumBefore => {
                let h32 = H as u32;
                let blocks = h32.div_ceil(128);
                for j in 0..m {
                    let row_s = streams_ptr + (j * 8192 * 4) as u64;
                    let dst = cap_ptr + ((j * ids.len() + slot) * H * 4) as u64;
                    let s0 = row_s;
                    let s1 = row_s + (H * 4) as u64;
                    let s2 = row_s + (2 * H * 4) as u64;
                    let s3 = row_s + (3 * H * 4) as u64;
                    launch!(self.e, self.e.add, blocks, 128; s0, s1, dst, h32)?;
                    launch!(self.e, self.e.add, blocks, 128; dst, s2, dst, h32)?;
                    launch!(self.e, self.e.add, blocks, 128; dst, s3, dst, h32)?;
                }
            }
            Qwen4DFlash2Tap::AttnMix
            | Qwen4DFlash2Tap::AttnMixNext
            | Qwen4DFlash2Tap::AttnMixPrev
            | Qwen4DFlash2Tap::FfnMix => {}
        }
        Ok(())
    }

    fn forward(&self, head: bool) -> R<()> {
        self.forward_inner(head, None)
    }

    fn forward_inner(
        &self,
        head: bool,
        dflash_capture: Option<(&[usize], u64, Qwen4DFlash2Tap)>,
    ) -> R<()> {
        let s = &self.s.row(0);
        self.embed(s)?;
        for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
            if i == 1 {
                self.ple(s, w)?;
            }
            self.hc(s, w, "hc_attn", true, i <= 1)?;
            self.capture_dflash2_attn_mix(i, 1, s.x, dflash_capture)?;
            self.mixer(s, w, cache)?;
            self.inject(s, w)?;
            self.hc(s, w, "hc_ffn", true, false)?;
            self.capture_dflash2_ffn_mix(i, 1, s.x, dflash_capture)?;
            // PLE consumes the first MoE update before layer one's attention.
            self.moe(s, w, self.next_gamma(i))?;
            self.capture_dflash2_after_layer(i, 1, s.streams, dflash_capture)?;
        }
        if head {
            self.hc(s, &self.w.global, "output_hc", false, false)?;
            self.proj(&self.w.global["output.weight"], s.x, s.logits, false)?;
            self.e.reduce(&self.s.logits, &self.s.tmp, &self.s.winner)?;
        }
        Ok(())
    }
    fn copy_words(&self, from: u64, to: u64, n: u32) -> R<()> {
        launch!(self.e,self.e.copy,n.div_ceil(128),128;from,to,n)
    }

    fn batch_proj(
        &self,
        b: &VerifyBatch,
        m: usize,
        w: &Weight,
        src: u64,
        dst: u64,
        stride: u32,
        paired: bool,
    ) -> R<()> {
        let n = w.rows as u32;
        let k = w.columns as u32;
        let tiles = n.div_ceil(32);
        let cb = tiles * 32 * k / 2;
        if (2..=3).contains(&m) && !paired {
            if let Some((f, cfg)) = self.ops.candidate_gem.get(&(w.rows, w.columns, stride)) {
                // Small projections need enough CTAs to cover the SMs. Unlike the
                // generic N32 multivec tile, this retains the single-token geometry.
                // The image offsets x by `stride`; k and pk still describe weights.
                return launch_grid!(self.e,f,[cfg.grid[0],1,m as u32],cfg.block[0];src,w.buffer.device_ptr(),dst,n,k,cb,k);
            }
        }
        if (2..=8).contains(&m)
            && !paired
            && stride == k
            && (w.rows == VOCAB
                || w.rows == 12288
                || (m >= 3 && w.rows == 2048 && w.columns == 4096)
                || (m >= 4 && w.rows == 4096 && w.columns == 2048))
        {
            let half = b.half.device_ptr();
            for (f, to) in [
                (&self.e.batch.half, half),
                (&self.e.batch.tail, half + (m * w.columns * 2) as u64),
            ] {
                prefill::layout(
                    &self.e,
                    f,
                    src,
                    to,
                    [0; 2],
                    [k, m as u32, 1],
                    [stride, 0],
                    [k, 0],
                )?;
            }
            let (f, block) = if w.rows == VOCAB {
                (&self.ops.hmma_small_m_w4, 128)
            } else {
                (&self.ops.hmma_small_m_w8, 256)
            };
            return launch_grid!(self.e,f,[tiles,1,1],block;half,w.buffer.device_ptr(),dst,m as u32,n,k,cb);
        }
        if m >= 4 && (w.rows == VOCAB || w.rows == 12288) {
            let half = b.half.device_ptr();
            for (f, to) in [
                (&self.e.batch.half, half),
                (&self.e.batch.tail, half + (m * w.columns * 2) as u64),
            ] {
                prefill::layout(
                    &self.e,
                    f,
                    src,
                    to,
                    [0; 2],
                    [k, m as u32, 1],
                    [stride, 0],
                    [k, 0],
                )?;
            }
            return launch_grid!(self.e,self.ops.hmma,[tiles,1,1],256;half,w.buffer.device_ptr(),dst,m as u32,n,k,cb);
        }
        let (idx, blocks, threads) = if k == 8192 && matches!(n, 256 | 260) {
            (2, tiles * 8, 256)
        } else if stride != k {
            (3, tiles, 256)
        } else if paired {
            (1, tiles * 2, 128)
        } else {
            (0, tiles, 256)
        };
        let f = &self.ops.multivec[m - 2][idx];
        launch_grid!(self.e,f,[blocks,1,1],threads;src,w.buffer.device_ptr(),dst,n,stride,cb,k)
    }

    fn batch_hc(
        &self,
        b: &VerifyBatch,
        m: usize,
        w: &Weights,
        stem: &str,
        inject: bool,
        norm: bool,
    ) -> R<()> {
        let s = b.scratch.row(0);
        let down = if inject { "down_inject" } else { "down" };
        if norm {
            self.ops.point["hc_stream_norm_4x2048_batch"].run_rows(
                &self.e,
                m,
                &[
                    s.streams,
                    s.norm,
                    w[&format!("{stem}_norm.weight")].buffer.device_ptr(),
                ],
            )?;
        }
        self.batch_proj(
            b,
            m,
            &w[&format!("{stem}_{down}.weight")],
            s.norm,
            s.down,
            8192,
            false,
        )?;
        self.batch_proj(
            b,
            m,
            &w[&format!("{stem}_up.weight")],
            s.down,
            s.up,
            if inject { 260 } else { 256 },
            false,
        )?;
        self.ops.point["hc_read_collapse_batch"].run_rows(&self.e, m, &[s.norm, s.up, s.x])
    }
    fn filter_gdn(&self, r: &Row, w: &Weights, state: &DeviceBuffer) -> R<()> {
        let wp = |name: &str| w[name].buffer.device_ptr();
        self.op(
            "qwen4_gdn_conv4_tape",
            &[
                r.input,
                wp("ssm_conv1d.weight"),
                state.device_ptr() + (STATE * 4) as u64,
                r.params,
                wp("ssm_a"),
                wp("ssm_dt.bias"),
                r.gates,
                r.q,
            ],
        )
    }
    fn gdn_sequence_commit1(
        &self,
        b: &VerifyBatch,
        layer: usize,
        m: usize,
        state: &DeviceBuffer,
    ) -> R<()> {
        let r = b.gdn_row(layer, 0);
        let name = format!("qwen4_gdn_recurrence_{m}_commit1");
        self.op(&name, &[r.q, r.gates, state.device_ptr(), r.mix])
    }
    fn gdn_sequence_tail(
        &self,
        b: &VerifyBatch,
        layer: usize,
        steps: usize,
        state: &DeviceBuffer,
    ) -> R<()> {
        let r = b.gdn_row(layer, 1);
        let out = b.scratch.row(0).mix;
        let name = if steps == 1 {
            "qwen4_gdn_recurrence".to_owned()
        } else {
            format!("qwen4_gdn_recurrence_{steps}")
        };
        self.op(&name, &[r.q, r.gates, state.device_ptr(), out])
    }
    fn verify_batch(&self, b: &VerifyBatch, m: usize) -> R<()> {
        self.verify_batch_inner(b, m, None)
    }

    fn verify_batch_inner(
        &self,
        b: &VerifyBatch,
        m: usize,
        dflash_capture: Option<(&[usize], u64, Qwen4DFlash2Tap)>,
    ) -> R<()> {
        let s = b.scratch.row(0);
        let emb = self.w.global["token_embd.weight"].buffer.device_ptr();
        self.ops.point["qwen4_embed_batch"].run_rows(
            &self.e,
            m,
            &[emb, emb + (H * VOCAB / 2) as u64, s.step, s.streams],
        )?;
        for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
            let proj = |name: &str, src, dst, paired| {
                let weight = &w[name];
                self.batch_proj(b, m, weight, src, dst, weight.columns as u32, paired)
            };
            if i == 1 {
                proj("ple_key.weight", s.ple, s.up, false)?;
                proj("ple_value.weight", s.ple, s.y, false)?;
                for j in 0..m {
                    let r = b.scratch.row(j);
                    if j > 0 {
                        self.copy_words(self.s.history.device_ptr(), r.history, 9 * 8192)?;
                    }
                    self.ple_finish(&r, w)?;
                }
            }
            self.batch_hc(b, m, w, "hc_attn", true, i <= 1)?;
            self.capture_dflash2_attn_mix(i, m, s.x, dflash_capture)?;
            match cache {
                Cache::Gdn(state) => {
                    proj("attn_qkv_gate.weight", s.x, b.gdn_row(i, 0).input, false)?;
                    let first = b.gdn_row(i, 0);
                    self.ops.point["qwen4_beta_alpha_batch"].run_rows(
                        &self.e,
                        m,
                        &[
                            s.x,
                            w["ssm_beta_alpha.weight"].buffer.device_ptr(),
                            first.params,
                        ],
                    )?;
                    // Keep the post-token-0 conv history for rejection. The fused
                    // image processes candidates in order with lane-owned history,
                    // replacing m scalar filters and the snapshot copy with one launch.
                    self.op(
                        &format!("qwen4_gdn_conv4_tape_{m}"),
                        &[
                            first.input,
                            w["ssm_conv1d.weight"].buffer.device_ptr(),
                            state.device_ptr() + (STATE * 4) as u64,
                            first.params,
                            w["ssm_a"].buffer.device_ptr(),
                            w["ssm_dt.bias"].buffer.device_ptr(),
                            first.gates,
                            first.q,
                            b.before_conv[i - i / 4].device_ptr(),
                        ],
                    )?;
                    self.gdn_sequence_commit1(b, i, m, state)?;
                    self.ops.point["qwen4_gdn_output_norm_batch"].run_rows(
                        &self.e,
                        m,
                        &[
                            s.mix,
                            s.mix,
                            w["ssm_norm.weight"].buffer.device_ptr(),
                            first.input + 8192 * 4,
                        ],
                    )?;
                    proj("ssm_out.weight", s.mix, s.y, false)?;
                }
                Cache::Qsa(kc, vc) => {
                    proj("attn_q.weight", s.x, s.input, false)?;
                    proj("attn_k.weight", s.x, s.k, false)?;
                    proj("attn_v.weight", s.x, s.v, false)?;
                    self.ops.point["qwen4_qsa_prep_batch"].run_rows(
                        &self.e,
                        m,
                        &[
                            s.input,
                            s.k,
                            s.v,
                            w["attn_q_norm.weight"].buffer.device_ptr(),
                            w["attn_k_norm.weight"].buffer.device_ptr(),
                            s.q,
                            kc.device_ptr(),
                            vc.device_ptr(),
                            s.step,
                        ],
                    )?;
                    // All candidate K/V slots are ready. Batched grid.z=m shares K/V in L2.
                    unsafe {
                        self.ops.attn.launch_with_gate_batched(
                            &self.e.stream,
                            m as u32,
                            s.q,
                            8192 * 4,
                            kc.device_ptr(),
                            vc.device_ptr(),
                            s.mix,
                            4096 * 4,
                            s.lse,
                            s.step + 8,
                            70 * 4,
                            self.ops.splits,
                            0.0625,
                            Some((s.input, 8192 * 4)),
                        )?;
                    }
                    proj("attn_output.weight", s.mix, s.y, false)?;
                }
            }
            self.ops.point["qwen4_hc_inject_norm_batch"].run_rows(
                &self.e,
                m,
                &[
                    s.streams,
                    s.down + 1024,
                    s.y,
                    w["hc_ffn_norm.weight"].buffer.device_ptr(),
                    s.norm,
                ],
            )?;
            self.batch_hc(b, m, w, "hc_ffn", true, false)?;
            self.capture_dflash2_ffn_mix(i, m, s.x, dflash_capture)?;
            self.indexed(&s, w, m)?;
            // Indexed experts have finished reading mid. Reuse its prefix for
            // the tightly packed 512-column shared expert.
            proj("ffn_gate_shexp.weight", s.x, s.mid, true)?;
            proj("ffn_down_shexp.weight", s.mid, s.shared, false)?;
            self.ops.point["qwen4_moe_reduce_hc_inject_norm_batch"].run_rows(
                &self.e,
                m,
                &[
                    s.streams,
                    s.down + 1024,
                    s.partials,
                    self.next_gamma(i).buffer.device_ptr(),
                    s.norm,
                    s.weights,
                    s.shared,
                    s.shared_gate,
                ],
            )?;
            self.capture_dflash2_after_layer(i, m, s.streams, dflash_capture)?;
        }
        self.batch_hc(b, m, &self.w.global, "output_hc", false, false)?;
        self.batch_proj(
            b,
            m,
            &self.w.global["output.weight"],
            s.x,
            s.logits,
            H as u32,
            false,
        )?;
        let n = VOCAB as u32;
        let blocks = crate::argmax::blocks(n);
        let stride = blocks * 32;
        for j in 0..m {
            let r = b.scratch.row(j);
            launch!(self.e,self.e.arg_tiles,blocks,32;r.logits,r.tmp,n,stride,n.div_ceil(stride))?;
            launch!(self.e,self.e.arg_final,1,32;r.tmp,r.winner,blocks,32u32,blocks.div_ceil(32))?;
        }
        Ok(())
    }
    fn settle(
        &self,
        b: &VerifyBatch,
        m: usize,
        committed: usize,
        draft: Option<&Scratch>,
    ) -> R<()> {
        if committed < m {
            self.copy_words(
                b.scratch.row(committed).history,
                self.s.history.device_ptr(),
                9 * 8192,
            )?;
        }
        for (i, cache) in self.caches.iter().enumerate() {
            if let Cache::Gdn(state) = cache {
                if committed < m {
                    let conv_dst = state.device_ptr() + (STATE * 4) as u64;
                    self.copy_words(
                        b.before_conv[i - i / 4].device_ptr(),
                        conv_dst,
                        CONV_HISTORY as u32,
                    )?;
                    for j in 1..committed {
                        self.filter_gdn(&b.gdn_row(i, j), &self.w.layers[i], state)?;
                    }
                }
                if committed > 1 {
                    self.gdn_sequence_tail(b, i, committed - 1, state)?;
                }
            }
        }
        if let Some(d) = draft {
            for j in 1..committed {
                self.mtp_at_step(
                    d,
                    b.scratch.row(j - 1).streams,
                    false,
                    b.scratch.row(j).step,
                )?;
            }
            self.copy_words(
                b.scratch.row(committed - 1).streams,
                self.s.streams.device_ptr(),
                8192,
            )?;
        }
        Ok(())
    }
    fn mtp(&self, s: &Scratch, previous: u64, head: bool) -> R<()> {
        self.mtp_at_step(s, previous, head, s.step.device_ptr())
    }
    fn mtp_at_step(&self, s: &Scratch, previous: u64, head: bool, step: u64) -> R<()> {
        let row = Row { step, ..s.row(0) };
        let w = self
            .w
            .mtp
            .as_ref()
            .ok_or(RuntimeError::InvalidArg("MTP weights required"))?;
        let p = DeviceBuffer::device_ptr;
        // Normalize before overwriting streams: recursive proposals alias previous.
        self.op(
            "mtp_hidden_norm",
            &[previous, p(&s.norm), p(&w["nextn.hnorm.weight"].buffer)],
        )?;
        self.embed(&row)?;
        self.op(
            "mtp_embed_norm",
            &[
                p(&s.streams),
                p(&s.input),
                p(&w["nextn.enorm.weight"].buffer),
            ],
        )?;
        // Pack [en, hnorm[stream]] for all 4 streams into `s.partials` (16384 floats)
        // and launch a single 4-candidate multivec GEMV for `nextn.eh_proj.weight`,
        // cutting weight HBM traffic and kernel launches by 4x.
        let eh = &w["nextn.eh_proj.weight"];
        let en_ptr = p(&s.input);
        let hnorm_ptr = p(&s.norm);
        let packed_ptr = p(&s.partials);
        for stream in 0..4u64 {
            let dst_base = packed_ptr + stream * (2 * H * 4) as u64;
            self.copy_words(en_ptr, dst_base, H as u32)?;
            self.copy_words(
                hnorm_ptr + stream * (H * 4) as u64,
                dst_base + (H * 4) as u64,
                H as u32,
            )?;
        }
        let n = eh.rows as u32;
        let k = eh.columns as u32;
        let tiles = n.div_ceil(32);
        let cb = tiles * 32 * k / 2;
        let f = &self.ops.multivec[4 - 2][0];
        launch_grid!(self.e, f, [tiles, 1, 1], 256; packed_ptr, eh.buffer.device_ptr(), p(&s.streams), n, k, cb, k)?;
        self.hc(&row, w, "hc_attn", true, true)?;
        if !head {
            let Some(Cache::Qsa(kc, vc)) = self.mtp_cache.as_ref() else {
                return Err(RuntimeError::InvalidArg("MTP QSA cache required"));
            };
            self.proj(&w["attn_k.weight"], row.x, row.k, false)?;
            self.proj(&w["attn_v.weight"], row.x, row.v, false)?;
            return self.op(
                "qwen4_qsa_kv",
                &[
                    row.input,
                    row.k,
                    row.v,
                    p(&w["attn_q_norm.weight"].buffer),
                    p(&w["attn_k_norm.weight"].buffer),
                    row.q,
                    p(kc),
                    p(vc),
                    step,
                ],
            );
        }
        self.mixer(&row, w, self.mtp_cache.as_ref().unwrap())?;
        self.inject(&row, w)?;
        self.hc(&row, w, "hc_ffn", true, false)?;
        self.moe(&row, w, &w["nextn.hc_head_norm.weight"])?;
        self.hc(&row, w, "nextn.hc_head", false, false)?;
        self.proj(&self.w.global["output.weight"], row.x, row.logits, false)?;
        self.e.reduce(&s.logits, &s.tmp, &s.winner)
    }
    fn step(&self, token: usize, pos: usize) -> [u32; 70] {
        Self::make_step(self.w.rope_freq_base, token, pos)
    }
    fn make_step(base: f64, token: usize, pos: usize) -> [u32; 70] {
        let pos = pos as u32;
        let mut step = [0; 70];
        step[..6].copy_from_slice(&[
            token as u32,
            pos,
            pos + 1,
            pos % 9,
            (pos + 3) % 9,
            (pos + 6) % 9,
        ]);
        let (cos, sin) = ops::qsa_angles_with_base([pos; 3], base);
        step[6..38].copy_from_slice(&cos.map(f32::to_bits));
        step[38..].copy_from_slice(&sin.map(f32::to_bits));
        step
    }
    fn winner(&self, s: &Scratch) -> R<usize> {
        self.e.stream.synchronize()?;
        let mut result = [0u32; 2];
        s.winner.copy_to(&mut result)?;
        require((result[0] as usize) < VOCAB, "invalid Qwen4 argmax")?;
        Ok(result[0] as usize)
    }
    fn target_step(&mut self, head: bool, run: &mut Qwen4Run) -> R<()> {
        let capture = head && self.enabled;
        let mut graph = self.graph.take();
        let result = segment(&self.e.stream, capture.then_some(&mut graph), || {
            self.forward(head)
        });
        self.graph = graph;
        result?;
        run.graph_launches += usize::from(capture);
        Ok(())
    }

    fn lexical(&self, history: &mut ops::TokenHistory, token: u32, run: &mut Qwen4Run) -> [f32; H] {
        let mut lexical = [0.; H];
        let start = Instant::now();
        self.w.ple.lookup(history, Some(token), &mut lexical);
        let time = start.elapsed();
        run.ple_lookup += time;
        run.ple_lookup_max = run.ple_lookup_max.max(time);
        lexical
    }

    fn hmma_proj_raw(
        &self,
        half_ptr: u64,
        m: usize,
        w: &Weight,
        src: u64,
        dst: u64,
    ) -> R<()> {
        let n = w.rows as u32;
        let k = w.columns as u32;
        let tiles = n.div_ceil(32);
        let cb = tiles * 32 * k / 2;
        for (f, to) in [
            (&self.e.batch.half, half_ptr),
            (&self.e.batch.tail, half_ptr + (m * w.columns * 2) as u64),
        ] {
            prefill::layout(
                &self.e,
                f,
                src,
                to,
                [0; 2],
                [k, m as u32, 1],
                [k, 0],
                [k, 0],
            )?;
        }
        if (1..=8).contains(&m) && n % 32 == 0 {
            let (f, block) = if w.rows == VOCAB {
                (&self.ops.hmma_small_m_w4, 128)
            } else {
                (&self.ops.hmma_small_m_w8, 256)
            };
            return launch_grid!(
                self.e,
                f,
                [tiles, 1, 1],
                block;
                half_ptr,
                w.buffer.device_ptr(),
                dst,
                m as u32,
                n,
                k,
                cb
            );
        }
        launch_grid!(
            self.e,
            self.ops.hmma,
            [tiles, (m as u32).div_ceil(8), 1],
            256;
            half_ptr,
            w.buffer.device_ptr(),
            dst,
            m as u32,
            n,
            k,
            cb
        )
    }

    fn prefill_hmma_proj(
        &self,
        ws: &Qwen4PrefillWorkspace,
        m: usize,
        w: &Weight,
        src: u64,
        dst: u64,
    ) -> R<()> {
        self.hmma_proj_raw(ws.half.device_ptr(), m, w, src, dst)
    }

    /// Production chunkwise-parallel GDN prefill (`L >= 32`) for `Qwen4Model`:
    /// processes prompts in blocks of up to `QWEN4_PREFILL_BLOCK` (32) tokens, using
    /// `GdnChunkedRunner::launch_packed_auto_raw` (`C=32`, `Hk=16, Hv=32, D=128`) on full
    /// 32-token chunks and falling back cleanly to sequential `qwen4_gdn_recurrence` on
    /// any remainder tokens (`L % 32`).
    fn prefill_chunked_prompt(
        &mut self,
        prompt: &[usize],
        history: &mut ops::TokenHistory,
        run: &mut Qwen4Run,
    ) -> R<()> {
        self.prefill_chunked_prompt_inner(prompt, history, run, None)
    }

    fn prefill_chunked_prompt_inner(
        &mut self,
        prompt: &[usize],
        history: &mut ops::TokenHistory,
        run: &mut Qwen4Run,
        mut dflash_capture: Option<(
            &mut crate::spec_arch::dflash2::DFlash2DraftModel,
            u64,
            Qwen4DFlash2Tap,
        )>,
    ) -> R<()> {
        let block_cap = prompt.len().min(QWEN4_PREFILL_BLOCK);
        let needs_alloc = self
            .prefill_workspace
            .as_ref()
            .is_none_or(|ws| ws.max_m < block_cap);
        if needs_alloc {
            self.prefill_workspace = Some(Qwen4PrefillWorkspace::new(&self.e.ctx, block_cap)?);
        }
        let mut ws = self
            .prefill_workspace
            .take()
            .expect("Qwen4 prefill workspace allocated");
        let res = (|| -> R<()> {
            let p = DeviceBuffer::device_ptr;
            let cfg = GdnChunkConfig::qwen4_35b();
            let emb = p(&self.w.global["token_embd.weight"].buffer);
            let mut ple_buf = Vec::with_capacity(block_cap * H);
            let mut step_buf = Vec::with_capacity(block_cap * 70);
            let mut last_m = 0usize;

            for (blk_idx, chunk) in prompt.chunks(block_cap).enumerate() {
                let offset = blk_idx * block_cap;
                let m = chunk.len();
                last_m = m;
                ple_buf.clear();
                step_buf.clear();
                for (j, &tok) in chunk.iter().enumerate() {
                    let lexical = self.lexical(history, tok as u32, run);
                    ple_buf.extend_from_slice(&lexical);
                    step_buf.extend_from_slice(&Self::make_step(
                        self.w.rope_freq_base,
                        tok,
                        offset + j,
                    ));
                }
                self.e.stream.synchronize()?;
                unsafe {
                    ws.host_ple.enqueue(&ple_buf, &ws.ple, &self.e.stream)?;
                    ws.host_step.enqueue(&step_buf, &ws.step, &self.e.stream)?;
                }
                let s0 = ws.row(0);
                self.ops.point["qwen4_embed_batch"].run_rows(
                    &self.e,
                    m,
                    &[emb, emb + (H * VOCAB / 2) as u64, s0.step, s0.streams],
                )?;

                let cap_spec = dflash_capture
                    .as_ref()
                    .map(|(df, cap_ptr, tap)| (df.config().target_layer_ids.as_slice(), *cap_ptr, *tap));

                for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
                    if i == 1 {
                        for j in 0..m {
                            let rj = ws.row(j);
                            self.ple(&rj, w)?;
                        }
                    }
                    if i <= 1 {
                        self.ops.point["hc_stream_norm_4x2048_batch"].run_rows(
                            &self.e,
                            m,
                            &[s0.streams, s0.norm, p(&w["hc_attn_norm.weight"].buffer)],
                        )?;
                    }
                    for j in 0..m {
                        let rj = ws.row(j);
                        self.proj(&w["hc_attn_down_inject.weight"], rj.norm, rj.down, false)?;
                        self.proj(&w["hc_attn_up.weight"], rj.down, rj.up, false)?;
                    }
                    self.ops.point["hc_read_collapse_batch"]
                        .run_rows(&self.e, m, &[s0.norm, s0.up, s0.x])?;
                    self.capture_dflash2_attn_mix(i, m, s0.x, cap_spec)?;

                    match cache {
                        Cache::Gdn(state) => {
                            if m >= 4 {
                                self.prefill_hmma_proj(
                                    &ws,
                                    m,
                                    &w["attn_qkv_gate.weight"],
                                    s0.x,
                                    s0.input,
                                )?;
                            } else {
                                for j in 0..m {
                                    let rj = ws.row(j);
                                    self.proj(&w["attn_qkv_gate.weight"], rj.x, rj.input, false)?;
                                }
                            }
                            self.ops.point["qwen4_beta_alpha_batch"].run_rows(
                                &self.e,
                                m,
                                &[s0.x, p(&w["ssm_beta_alpha.weight"].buffer), s0.params],
                            )?;
                            for j in 0..m {
                                let rj = ws.row(j);
                                self.op(
                                    "qwen4_gdn_conv4_l2_gates",
                                    &[
                                        rj.input,
                                        p(&w["ssm_conv1d.weight"].buffer),
                                        p(state) + (STATE * 4) as u64,
                                        rj.params,
                                        p(&w["ssm_a"].buffer),
                                        p(&w["ssm_dt.bias"].buffer),
                                        rj.gates,
                                    ],
                                )?;
                            }
                            if m >= GDN_CHUNK_SIZE {
                                self.gdn_runner.launch_packed_auto_raw(
                                    &self.e.stream,
                                    cfg,
                                    m,
                                    s0.input,
                                    s0.gates,
                                    12288,
                                    64,
                                    false,
                                    &ws.gdn_bufs,
                                    p(state),
                                    s0.mix,
                                )?;
                            } else {
                                for j in 0..m {
                                    let rj = ws.row(j);
                                    self.op(
                                        "qwen4_gdn_recurrence",
                                        &[rj.input, rj.gates, p(state), rj.mix],
                                    )?;
                                }
                            }
                            self.ops.point["qwen4_gdn_output_norm_batch"].run_rows(
                                &self.e,
                                m,
                                &[
                                    s0.mix,
                                    s0.mix,
                                    p(&w["ssm_norm.weight"].buffer),
                                    s0.input + 8192 * 4,
                                ],
                            )?;
                            for j in 0..m {
                                let rj = ws.row(j);
                                self.proj(&w["ssm_out.weight"], rj.mix, rj.y, false)?;
                            }
                        }
                        Cache::Qsa(kc, vc) => {
                            for j in 0..m {
                                let rj = ws.row(j);
                                let q_in = s0.input + (j * 8192 * 4) as u64;
                                self.proj(&w["attn_q.weight"], rj.x, q_in, false)?;
                                self.proj(&w["attn_k.weight"], rj.x, rj.k, false)?;
                                self.proj(&w["attn_v.weight"], rj.x, rj.v, false)?;
                            }
                            self.ops.point["qwen4_qsa_prep_batch"].run_rows(
                                &self.e,
                                m,
                                &[
                                    s0.input,
                                    s0.k,
                                    s0.v,
                                    p(&w["attn_q_norm.weight"].buffer),
                                    p(&w["attn_k_norm.weight"].buffer),
                                    s0.q,
                                    p(kc),
                                    p(vc),
                                    s0.step,
                                ],
                            )?;
                            for j in 0..m {
                                let rj = ws.row(j);
                                let q_in = s0.input + (j * 8192 * 4) as u64;
                                unsafe {
                                    self.ops.attn.launch_with_gate(
                                        &self.e.stream,
                                        rj.q,
                                        p(kc),
                                        p(vc),
                                        rj.mix,
                                        rj.lse,
                                        rj.step + 8,
                                        self.ops.splits,
                                        0.0625,
                                        Some(q_in),
                                    )?;
                                }
                                self.proj(&w["attn_output.weight"], rj.mix, rj.y, false)?;
                            }
                        }
                    }

                    self.ops.point["qwen4_hc_inject_norm_batch"].run_rows(
                        &self.e,
                        m,
                        &[
                            s0.streams,
                            s0.down + 1024,
                            s0.y,
                            p(&w["hc_ffn_norm.weight"].buffer),
                            s0.norm,
                        ],
                    )?;
                    for j in 0..m {
                        let rj = ws.row(j);
                        self.proj(&w["hc_ffn_down_inject.weight"], rj.norm, rj.down, false)?;
                        self.proj(&w["hc_ffn_up.weight"], rj.down, rj.up, false)?;
                    }
                    self.ops.point["hc_read_collapse_batch"]
                        .run_rows(&self.e, m, &[s0.norm, s0.up, s0.x])?;
                    self.capture_dflash2_ffn_mix(i, m, s0.x, cap_spec)?;
                    self.indexed(&s0, w, m)?;
                    for j in 0..m {
                        let rj = ws.row(j);
                        self.proj(&w["ffn_gate_shexp.weight"], rj.x, rj.mid, true)?;
                        self.proj(&w["ffn_down_shexp.weight"], rj.mid, rj.shared, false)?;
                    }
                    self.ops.point["qwen4_moe_reduce_hc_inject_norm_batch"].run_rows(
                        &self.e,
                        m,
                        &[
                            s0.streams,
                            s0.down + 1024,
                            s0.partials,
                            p(&self.next_gamma(i).buffer),
                            s0.norm,
                            s0.weights,
                            s0.shared,
                            s0.shared_gate,
                        ],
                    )?;
                    self.capture_dflash2_after_layer(i, m, s0.streams, cap_spec)?;
                }
                if let Some((df, cap_ptr, _)) = dflash_capture.as_mut() {
                    df.update_context(&self.e.stream, *cap_ptr, m, offset)?;
                }
            }
            if last_m > 0 {
                let last_row = ws.row(last_m - 1);
                self.copy_words(last_row.streams, self.s.streams.device_ptr(), 8192)?;
                self.copy_words(last_row.norm, self.s.norm.device_ptr(), 8192)?;
                let s = &self.s.row(0);
                self.hc(s, &self.w.global, "output_hc", false, false)?;
                self.proj(&self.w.global["output.weight"], s.x, s.logits, false)?;
                self.e.reduce(&self.s.logits, &self.s.tmp, &self.s.winner)?;
            }
            Ok(())
        })();
        self.prefill_workspace = Some(ws);
        res
    }

    pub fn generate(&mut self, prompt: &[usize], count: usize) -> ResultT<Qwen4Run> {
        self.generate_with_spec(prompt, count, SpeculativeMethod::None)
    }
    pub fn generate_with_spec(
        &mut self,
        prompt: &[usize],
        count: usize,
        method: SpeculativeMethod,
    ) -> ResultT<Qwen4Run> {
        self.generate_internal(prompt, count, method, None, &mut |_| true)
    }
    /// Run greedy or speculative (`Ngram` / `Mtp`) generation, invoking `on_token`
    /// as each verified token is committed. Returning `false` from `on_token`
    /// stops generation immediately after the current step settles.
    pub fn generate_with_spec_callback(
        &mut self,
        prompt: &[usize],
        count: usize,
        method: SpeculativeMethod,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> ResultT<Qwen4Run> {
        self.generate_internal(prompt, count, method, None, &mut on_token)
    }
    /// Dynamic `k in {0, 1, 2}` MTP gating: starts at `k = 1`, promotes to `k = 2`
    /// only under sustained high acceptance, and immediately falls back to `k = 0`
    /// (baseline 1-shot Graph) when EMA acceptance drops below the SM70 break-even.
    pub fn generate_with_adaptive_mtp(
        &mut self,
        prompt: &[usize],
        count: usize,
        max_k: usize,
    ) -> ResultT<Qwen4Run> {
        let clamped = max_k.clamp(1, 2);
        self.generate_internal(
            prompt,
            count,
            SpeculativeMethod::Mtp {
                draft_tokens: clamped,
            },
            Some(clamped),
            &mut |_| true,
        )
    }
    fn generate_internal(
        &mut self,
        prompt: &[usize],
        count: usize,
        method: SpeculativeMethod,
        adaptive_max_k: Option<usize>,
        on_token: &mut dyn FnMut(usize) -> bool,
    ) -> ResultT<Qwen4Run> {
        let k = match method {
            SpeculativeMethod::None => 0,
            SpeculativeMethod::Ngram {
                min_n,
                max_n,
                draft_tokens,
            } if min_n > 0 && max_n >= min_n => draft_tokens,
            SpeculativeMethod::Mtp { draft_tokens } if self.w.mtp.is_some() => draft_tokens,
            _ => return Err("invalid Qwen4 speculative strategy or missing MTP weights".into()),
        };
        if method != SpeculativeMethod::None && !(1..=4).contains(&k) {
            return Err("Qwen4 supports one to four draft tokens".into());
        }
        if count == 0
            || prompt.is_empty()
            || prompt.iter().any(|&t| t >= VOCAB)
            || prompt
                .len()
                .checked_add(count - 1)
                .is_none_or(|n| n > self.capacity)
        {
            return Err("invalid Qwen4 request length or token".into());
        }
        let mut batch = if k > 0 {
            Some(match self.verify_workspace.take() {
                Some(b) => b,
                None => VerifyBatch::new(&self.e.ctx, 5)?,
            })
        } else {
            None
        };
        let (mut draft_graphs, mut draft) = if matches!(method, SpeculativeMethod::Mtp { .. }) {
            let (graphs, s) = match self.draft_workspace.take() {
                Some(pair) => pair,
                None => (Default::default(), Scratch::new(&self.e.ctx)?),
            };
            (graphs, Some(s))
        } else {
            (Default::default(), None)
        };
        let start = Instant::now();
        let mut run = Qwen4Run::default();
        let zero = |b: &DeviceBuffer| launch!(self.e,self.ops.zero,(b.size_bytes()/2048)as u32,128;b.device_ptr());
        run.workspace_bytes = batch.as_ref().map_or(0, |b| {
            b.before_conv
                .iter()
                .map(DeviceBuffer::size_bytes)
                .sum::<usize>()
                + b.raw.size_bytes()
                + b.params.size_bytes()
                + b.gdn_q.size_bytes()
                + b.gdn_gates.size_bytes()
                + b.half.size_bytes()
                + b.scratch.bytes()
        }) + draft.as_ref().map_or(0, Scratch::bytes);
        zero(&self.s.history)?;
        if draft.is_some() {
            zero(&self.s.streams)?;
        }
        for cache in self.caches.iter().chain(self.mtp_cache.iter()) {
            match cache {
                Cache::Gdn(b) => zero(b)?,
                Cache::Qsa(k, v) => {
                    zero(k)?;
                    zero(v)?;
                }
            }
        }
        let mut history = ops::TokenHistory::default();
        let mut first = start;
        let serial_inputs = if k > 0 {
            prompt.len()
        } else {
            prompt.len() + count - 1
        };
        let use_chunked = self.chunked_gdn && prompt.len() >= GDN_CHUNK_SIZE && draft.is_none();
        let mut stopped = false;
        let serial_start = if use_chunked {
            self.prefill_chunked_prompt(prompt, &mut history, &mut run)?;
            let tok = self.winner(&self.s)?;
            run.tokens.push(tok);
            first = Instant::now();
            run.ttft = first - start;
            if !on_token(tok) {
                stopped = true;
            }
            prompt.len()
        } else {
            0
        };
        if !stopped {
            for pos in serial_start..serial_inputs {
                let token = prompt
                    .get(pos)
                    .copied()
                    .unwrap_or_else(|| *run.tokens.last().unwrap()) as u32;
                let lexical = self.lexical(&mut history, token, &mut run);
                let step = self.step(token as usize, pos);
                // The previous iteration completed its transfer before these staging buffers are reused.
                self.e.stream.synchronize()?;
                if let Some(d) = draft.as_mut() {
                    let d_staging = &mut batch.as_mut().unwrap().host_step;
                    unsafe {
                        d_staging.enqueue(&step, &d.step, &self.e.stream)?;
                    }
                    self.mtp(d, self.s.streams.device_ptr(), false)?;
                }
                unsafe {
                    self.host_e.enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                    self.host_step
                        .enqueue(&step, &self.s.step, &self.e.stream)?;
                }
                let head = pos + 1 >= prompt.len();
                self.target_step(head, &mut run)?;
                if head {
                    let tok = self.winner(&self.s)?;
                    run.tokens.push(tok);
                    if run.tokens.len() == 1 {
                        first = Instant::now();
                        run.ttft = first - start;
                    }
                    if !on_token(tok) {
                        stopped = true;
                        break;
                    }
                }
            }
        }
        if !stopped {
            if let Some(b) = batch.as_mut() {
            let mut ids = prompt.to_vec();
            ids.push(run.tokens[0]);
            let mut histories = Vec::with_capacity(k + 1);
            let mut embeddings = Vec::with_capacity((k + 1) * H);
            let mut positions = Vec::with_capacity((k + 1) * 70);
            let mut cur_k = if adaptive_max_k.is_some() { 1usize } else { k };
            let mut ema_acc = 0.75f64;
            let mut spec_steps = 0usize;
            let mut streak_full = 0usize;
            while run.tokens.len() < count {
                let pos = ids.len() - 1;
                let last = ids[pos];
                let limit = cur_k.min(count - run.tokens.len() - 1);
                let proposals = if limit == 0 {
                    Vec::new()
                } else {
                    let t = Instant::now();
                    let out = match method {
                        SpeculativeMethod::Ngram { min_n, max_n, .. } => {
                            ngram_propose(&ids, min_n, max_n, limit)
                        }
                        SpeculativeMethod::Mtp { .. } => {
                            let d = draft.as_mut().unwrap();
                            let mut proposed = Vec::with_capacity(limit);
                            let mut previous = self.s.streams.device_ptr();
                            let mut token = last;
                            for j in 0..limit {
                                let step = self.step(token, pos + j);
                                // winner() or the preceding target step completed the previous upload.
                                unsafe {
                                    self.host_step.enqueue(&step, &d.step, &self.e.stream)?;
                                }
                                let idx = usize::from(j != 0);
                                let mut graph = draft_graphs[idx].take();
                                let result = segment(
                                    &self.e.stream,
                                    self.enabled.then_some(&mut graph),
                                    || self.mtp(d, previous, true),
                                );
                                draft_graphs[idx] = graph;
                                result?;
                                run.graph_launches += usize::from(self.enabled);
                                token = self.winner(d)?;
                                proposed.push(token);
                                previous = d.streams.device_ptr();
                            }
                            proposed
                        }
                        _ => unreachable!(),
                    };
                    run.draft += t.elapsed();
                    out
                };
                let verify_start = Instant::now();
                let m = proposals.len() + 1;
                histories.clear();
                embeddings.clear();
                positions.clear();
                for (j, token) in std::iter::once(last)
                    .chain(proposals.iter().copied())
                    .enumerate()
                {
                    histories.push(history);
                    let lexical = self.lexical(&mut history, token as u32, &mut run);
                    embeddings.extend_from_slice(&lexical);
                    positions.extend_from_slice(&Self::make_step(
                        self.w.rope_freq_base,
                        token,
                        pos + j,
                    ));
                }
                // The preceding round synchronized before these staging buffers are reused.
                let dest = if m == 1 { &self.s } else { &b.scratch };
                unsafe {
                    b.host_ple.enqueue(&embeddings, &dest.ple, &self.e.stream)?;
                    b.host_step
                        .enqueue(&positions, &dest.step, &self.e.stream)?;
                }
                if m == 1 {
                    self.target_step(true, &mut run)?;
                    let token = self.winner(&self.s)?;
                    ids.push(token);
                    run.tokens.push(token);
                    if !on_token(token) {
                        stopped = true;
                    }
                } else {
                    let mut graph = b.graphs[m - 2].take();
                    let result =
                        segment(&self.e.stream, self.enabled.then_some(&mut graph), || {
                            self.verify_batch(b, m)
                        });
                    b.graphs[m - 2] = graph;
                    result?;
                    run.graph_launches += usize::from(self.enabled);
                    self.e.stream.synchronize()?;
                    let mut winners = [0u32; 10];
                    b.scratch.winner.copy_to(&mut winners[..2 * m])?;
                    let mut committed = 0;
                    for (j, pair) in winners[..2 * m].chunks_exact(2).enumerate() {
                        let token = pair[0] as usize;
                        require(token < VOCAB, "invalid Qwen4 batch argmax")?;
                        run.tokens.push(token);
                        ids.push(token);
                        committed += 1;
                        if !stopped && !on_token(token) {
                            stopped = true;
                        }
                        if proposals.get(j) != Some(&token) {
                            break;
                        }
                    }
                    run.accepted += committed - 1;
                    if committed < m {
                        history = histories[committed];
                    }
                    // Single fused CUDA Graph for GDN state commit/rollback, PLE history
                    // restore, MTP KV teacher-forcing repair, and target stream handoff.
                    let slot = VerifyBatch::settle_slot(m, committed, draft.is_some());
                    let mut graph = b.settle_graphs[slot].take();
                    let result =
                        segment(&self.e.stream, self.enabled.then_some(&mut graph), || {
                            self.settle(b, m, committed, draft.as_ref())
                        });
                    b.settle_graphs[slot] = graph;
                    result?;
                    run.graph_launches += usize::from(self.enabled);

                    if let Some(max_k) = adaptive_max_k {
                        let step_rate = (committed - 1) as f64 / proposals.len() as f64;
                        ema_acc = if spec_steps == 0 {
                            step_rate
                        } else {
                            0.25 * step_rate + 0.75 * ema_acc
                        };
                        spec_steps += 1;
                        if committed == m {
                            streak_full += 1;
                        } else {
                            streak_full = 0;
                        }
                        if spec_steps >= 3 && ema_acc < 0.65 {
                            cur_k = 0;
                        } else if max_k >= 2 && cur_k == 1 && streak_full >= 6 && ema_acc >= 0.94 {
                            cur_k = 2;
                        } else if cur_k == 2 && ema_acc < 0.85 {
                            cur_k = 1;
                        }
                    }
                }
                run.verify += verify_start.elapsed();
                run.proposed += proposals.len();
                run.steps += 1;
                if stopped {
                    break;
                }
            }
            self.e.stream.synchronize()?;
        } else {
            run.steps = run.tokens.len().saturating_sub(1);
            run.verify = first.elapsed();
        }
        } else {
            run.steps = run.tokens.len().saturating_sub(1);
            run.verify = first.elapsed();
        }
        run.decode = first.elapsed();
        if batch.is_some() {
            self.verify_workspace = batch;
        }
        if let Some(s) = draft {
            self.draft_workspace = Some((draft_graphs, s));
        }
        Ok(run)
    }

    /// True per-token streaming generation with full sampling support
    /// (`Sampler`, `AdvancedSamplerConfig`, `LogitConstraint`, repetition penalty,
    /// stop sequences, cancellation, and per-token event callbacks), matching
    /// `HybridModel::generate_stream`.
    ///
    /// Guarantees 100% token identity with `Qwen4Model::generate` when `temperature == 0.0`
    /// (greedy decoding), and automatically uses SM70 SASS Chunkwise Parallel GDN prefill
    /// when `prompt_tokens.len() >= 32` and `chunked_gdn` is enabled.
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
            return Err("invalid Qwen4 request length or token".into());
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
            &QWEN4_EOS_TOKEN_IDS,
            prompt_tokens,
            params,
            options,
        )?;

        let zero = |b: &DeviceBuffer| launch!(self.e,self.ops.zero,(b.size_bytes()/2048)as u32,128;b.device_ptr());
        zero(&self.s.history)?;
        for cache in &self.caches {
            match cache {
                Cache::Gdn(b) => zero(b)?,
                Cache::Qsa(k, v) => {
                    zero(k)?;
                    zero(v)?;
                }
            }
        }

        let mut history = ops::TokenHistory::default();
        let mut run = Qwen4Run::default();
        let mut logits = vec![0.0f32; VOCAB];

        if self.chunked_gdn && prompt_tokens.len() >= GDN_CHUNK_SIZE {
            self.prefill_chunked_prompt(prompt_tokens, &mut history, &mut run)?;
            self.e.stream.synchronize()?;
            self.s.logits.copy_to(&mut logits)?;
        } else {
            for (pos, &tok) in prompt_tokens.iter().enumerate() {
                let lexical = self.lexical(&mut history, tok as u32, &mut run);
                let step = self.step(tok, pos);
                self.e.stream.synchronize()?;
                unsafe {
                    self.host_e.enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                    self.host_step
                        .enqueue(&step, &self.s.step, &self.e.stream)?;
                }
                let last = pos + 1 == prompt_tokens.len();
                self.target_step(last, &mut run)?;
                if last {
                    self.e.stream.synchronize()?;
                    self.s.logits.copy_to(&mut logits)?;
                }
            }
        }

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
            let lexical = self.lexical(&mut history, id as u32, &mut run);
            let step = self.step(id, pos);
            self.e.stream.synchronize()?;
            unsafe {
                self.host_e.enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                self.host_step
                    .enqueue(&step, &self.s.step, &self.e.stream)?;
            }
            self.target_step(true, &mut run)?;
            self.e.stream.synchronize()?;
            self.s.logits.copy_to(&mut logits)?;
        }

        if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
            if let Some(stop_reason) = decoder.finish(&mut event)? {
                reason = stop_reason;
            }
        }
        self.e.stream.synchronize()?;
        Ok(Generation {
            tokens,
            reason,
            reused: 0,
            prefilled: prompt_tokens.len(),
        })
    }

    /// Greedy lossless speculative decoding using a `DFlash2DraftModel` (`H = 2048, B = 8`)
    /// connected to `Qwen4Model`'s 4-stream Hyper-Connections and existing `VerifyBatch` (`K in 1..=4`).
    pub fn generate_with_dflash2(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        max_draft_tokens: usize,
        use_selector: bool,
        profile: bool,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run> {
        self.generate_with_dflash2_tap(
            dflash,
            prompt,
            count,
            max_draft_tokens,
            use_selector,
            profile,
            Qwen4DFlash2Tap::AttnMixPrev,
        )
    }

    /// Streaming variant of `generate_with_dflash2` that invokes `on_token(id)` for every
    /// committed token (stopping early if `on_token` returns `false`).
    pub fn generate_with_dflash2_callback<F>(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        max_draft_tokens: usize,
        use_selector: bool,
        profile: bool,
        on_token: F,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run>
    where
        F: FnMut(usize) -> bool,
    {
        self.generate_with_dflash2_tap_callback(
            dflash,
            prompt,
            count,
            max_draft_tokens,
            use_selector,
            profile,
            Qwen4DFlash2Tap::AttnMixPrev,
            on_token,
        )
    }

    /// Same as `generate_with_dflash2`, with configurable 4-stream HC feature tap point.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_dflash2_tap(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        max_draft_tokens: usize,
        use_selector: bool,
        profile: bool,
        tap: Qwen4DFlash2Tap,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run> {
        self.generate_with_dflash2_tap_callback(
            dflash,
            prompt,
            count,
            max_draft_tokens,
            use_selector,
            profile,
            tap,
            |_| true,
        )
    }

    /// Streaming variant of `generate_with_dflash2_tap`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_dflash2_tap_callback<F>(
        &mut self,
        dflash: &mut crate::spec_arch::dflash2::DFlash2DraftModel,
        prompt: &[usize],
        count: usize,
        max_draft_tokens: usize,
        use_selector: bool,
        profile: bool,
        tap: Qwen4DFlash2Tap,
        mut on_token: F,
    ) -> ResultT<crate::spec_arch::dflash2::DFlash2Run>
    where
        F: FnMut(usize) -> bool,
    {
        use crate::spec_arch::dflash2::{DFlash2Run, DFlash2Timings};

        if count == 0
            || prompt.is_empty()
            || prompt.iter().any(|&t| t >= VOCAB)
            || prompt
                .len()
                .checked_add(count - 1)
                .is_none_or(|n| n > self.capacity)
        {
            return Err("invalid Qwen4 DFlash 2 request length or token".into());
        }
        let dcfg = dflash.config().clone();
        if dcfg.hidden_size != H || dcfg.vocab_size != VOCAB {
            return Err("DFlash 2 hidden_size or vocab_size mismatch with Qwen4Model".into());
        }
        if dcfg.block_size < 2 || dcfg.block_size > 8 {
            return Err("DFlash 2 block_size must be in 2..=8".into());
        }
        if !(1..=4).contains(&max_draft_tokens) || max_draft_tokens >= dcfg.block_size {
            return Err("Qwen4 DFlash 2 max_draft_tokens must be in 1..=min(4, block_size-1)".into());
        }

        let block_size = dcfg.block_size;
        let num_target_layers = dcfg.target_layer_ids.len();
        let target_layer_ids = dcfg.target_layer_ids.clone();
        let mask_token_id = dcfg.mask_token_id;
        let selector_rank = dcfg.selector_rank;
        let top_k = dcfg.selector_top_k;

        let mut batch = match self.verify_workspace.take() {
            Some(b) => b,
            None => VerifyBatch::new(&self.e.ctx, 5)?,
        };

        let needed_cap_rows = if self.chunked_gdn && prompt.len() >= GDN_CHUNK_SIZE {
            block_size.max(QWEN4_PREFILL_BLOCK)
        } else {
            block_size.max(prompt.len())
        };
        let rebuild_dws = self.dflash_workspace.as_ref().is_none_or(|ws| {
            ws.max_cap_rows < needed_cap_rows
                || ws.block_size != block_size
                || ws.target_layer_ids != target_layer_ids
                || ws.tap != tap
        });
        if rebuild_dws {
            self.dflash_workspace = Some(DFlash2Qwen4Workspace::new(
                &self.e.ctx,
                needed_cap_rows,
                block_size,
                target_layer_ids.clone(),
                tap,
            )?);
        }
        let mut dws = self
            .dflash_workspace
            .take()
            .expect("Qwen4 DFlash 2 workspace allocated");
        if use_selector {
            dws.ensure_selector_buffers(&self.e.ctx, max_draft_tokens, top_k, selector_rank)?;
        }

        let run_result = (|| -> ResultT<DFlash2Run> {
            let p = DeviceBuffer::device_ptr;
            let zero = |b: &DeviceBuffer| {
                launch!(self.e, self.ops.zero, (b.size_bytes() / 2048) as u32, 128; b.device_ptr())
            };
            zero(&self.s.history)?;
            for cache in &self.caches {
                match cache {
                    Cache::Gdn(b) => zero(b)?,
                    Cache::Qsa(kc, vc) => {
                        zero(kc)?;
                        zero(vc)?;
                    }
                }
            }
            dflash.reset();

            // Pre-populate rows 1..block_size of `dws.embed_buf` with `mask_token_id` embedding.
            let emb = p(&self.w.global["token_embd.weight"].buffer);
            let mask_step = Self::make_step(self.w.rope_freq_base, mask_token_id, 0);
            self.e.stream.synchronize()?;
            unsafe {
                self.host_step
                    .enqueue(&mask_step, &dws.emb_step, &self.e.stream)?;
            }
            self.op(
                "qwen4_embed",
                &[
                    emb,
                    emb + (H * VOCAB / 2) as u64,
                    p(&dws.emb_step),
                    p(&dws.emb_streams),
                ],
            )?;
            for i in 1..block_size {
                self.copy_words(
                    p(&dws.emb_streams),
                    p(&dws.embed_buf) + (i * H * 4) as u64,
                    H as u32,
                )?;
            }
            self.e.stream.synchronize()?;

            let mut history = ops::TokenHistory::default();
            let mut inner_run = Qwen4Run::default();
            let mut timings = DFlash2Timings::default();
            let mut proposal = Vec::with_capacity(max_draft_tokens);

            // 1. Prefill target and populate DFlash 2 context KV cache.
            let t_prefill = Instant::now();
            let first = if self.chunked_gdn && prompt.len() >= GDN_CHUNK_SIZE {
                self.prefill_chunked_prompt_inner(
                    prompt,
                    &mut history,
                    &mut inner_run,
                    Some((dflash, p(&dws.capture_buf), tap)),
                )?;
                self.winner(&self.s)?
            } else {
                let mut first_tok = 0usize;
                for (pos, &tok) in prompt.iter().enumerate() {
                    let lexical = self.lexical(&mut history, tok as u32, &mut inner_run);
                    let step = self.step(tok, pos);
                    self.e.stream.synchronize()?;
                    unsafe {
                        self.host_e
                            .enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                        self.host_step
                            .enqueue(&step, &self.s.step, &self.e.stream)?;
                    }
                    let head = pos + 1 == prompt.len();
                    let cap_row = p(&dws.capture_buf) + (pos * num_target_layers * H * 4) as u64;
                    self.forward_inner(head, Some((&target_layer_ids, cap_row, tap)))?;
                    if head {
                        first_tok = self.winner(&self.s)?;
                    }
                }
                dflash.update_context(&self.e.stream, p(&dws.capture_buf), prompt.len(), 0)?;
                self.e.stream.synchronize()?;
                first_tok
            };
            let ttft = t_prefill.elapsed();

            let mut ids = Vec::with_capacity(prompt.len() + count);
            ids.extend_from_slice(prompt);
            ids.push(first);
            let mut tokens = Vec::with_capacity(count);
            tokens.push(first);
            let mut stopped = !on_token(first);

            let mut histories = Vec::with_capacity(max_draft_tokens + 1);
            let mut embeddings = Vec::with_capacity((max_draft_tokens + 1) * H);
            let mut positions = Vec::with_capacity((max_draft_tokens + 1) * 70);

            let mut verify_steps = 0usize;
            let mut proposed = 0usize;
            let mut accepted_total = 0usize;
            let mut rollbacks = 0usize;

            // 2. DFlash 2 speculative decode loop.
            let t_decode = Instant::now();
            while !stopped && tokens.len() < count {
                let pos = ids.len() - 1;
                let last = ids[pos];
                let remaining = count - tokens.len();
                if remaining == 1 {
                    let t_v = Instant::now();
                    let lexical = self.lexical(&mut history, last as u32, &mut inner_run);
                    let step = self.step(last, pos);
                    self.e.stream.synchronize()?;
                    unsafe {
                        self.host_e
                            .enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                        self.host_step
                            .enqueue(&step, &self.s.step, &self.e.stream)?;
                    }
                    self.target_step(true, &mut inner_run)?;
                    let next = self.winner(&self.s)?;
                    timings.verify += t_v.elapsed();
                    ids.push(next);
                    tokens.push(next);
                    let _ = on_token(next);
                    verify_steps += 1;
                    break;
                }
                let k = max_draft_tokens.min(remaining - 1);

                // Phase 1: Draft block [anchor, mask_id, ..., mask_id]
                let t_d = Instant::now();
                let anchor_step = Self::make_step(self.w.rope_freq_base, last, 0);
                unsafe {
                    self.host_step
                        .enqueue(&anchor_step, &dws.emb_step, &self.e.stream)?;
                }
                self.op(
                    "qwen4_embed",
                    &[
                        emb,
                        emb + (H * VOCAB / 2) as u64,
                        p(&dws.emb_step),
                        p(&dws.emb_streams),
                    ],
                )?;
                self.copy_words(p(&dws.emb_streams), p(&dws.embed_buf), H as u32)?;
                let (draft_hidden_ptr, _proj_h_ptr) =
                    dflash.draft_block_hidden(&self.e.stream, p(&dws.embed_buf), pos)?;
                if profile {
                    self.e.stream.synchronize()?;
                    timings.draft += t_d.elapsed();
                }

                // Phase 2: Shared LM head over draft_hidden [k, H] -> draft_logits [k, VOCAB]
                let t_h = Instant::now();
                self.hmma_proj_raw(
                    p(&dws.draft_half),
                    k,
                    &self.w.global["output.weight"],
                    draft_hidden_ptr,
                    p(&dws.draft_logits),
                )?;
                if profile {
                    self.e.stream.synchronize()?;
                    timings.lm_head += t_h.elapsed();
                }

                // Phase 3: GPU Argmax (argmax mode) or GPU topk_tiles + Pinned D2H (selector mode)
                let t_s = Instant::now();
                proposal.clear();
                if !use_selector {
                    let n = VOCAB as u32;
                    let blocks = crate::argmax::blocks(n);
                    let stride = blocks * 32;
                    let tmp_ptr = p(&self.s.tmp);
                    let base_logits = p(&dws.draft_logits);
                    let base_winners = p(&dws.draft_winners);
                    for i in 0..k {
                        let logits_ptr = base_logits + (i * VOCAB * 4) as u64;
                        let winner_ptr = base_winners + (i * 8) as u64;
                        launch!(self.e, self.e.arg_tiles, blocks, 32; logits_ptr, tmp_ptr, n, stride, n.div_ceil(stride))?;
                        launch!(self.e, self.e.arg_final, 1, 32; tmp_ptr, winner_ptr, blocks, 32u32, blocks.div_ceil(32))?;
                    }
                    unsafe {
                        dws.pinned_draft_winners.enqueue_from(
                            &dws.draft_winners,
                            k * 8,
                            &self.e.stream,
                        )?;
                    }
                    self.e.stream.synchronize()?;
                    let winners = unsafe { dws.pinned_draft_winners.as_slice::<u32>(2 * k) };
                    for pair in winners.chunks_exact(2) {
                        require((pair[0] as usize) < VOCAB, "no finite Qwen4 dflash2 draft logits")?;
                        proposal.push(pair[0] as usize);
                    }
                } else {
                    let topk_dev = dws
                        .topk_dev
                        .as_ref()
                        .expect("Qwen4 dflash2 topk buffer allocated");
                    launch_grid!(
                        self.e,
                        self.ops.topk_tiles,
                        [crate::hybrid::ops::TOPK_TILES, k as u32, 1],
                        32;
                        p(&dws.draft_logits),
                        p(topk_dev),
                        VOCAB as u32,
                        top_k as u32
                    )?;
                    let topk_pairs = k * crate::hybrid::ops::TOPK_TILES as usize * top_k;
                    let proj_elems = k * selector_rank;
                    let pinned_topk = dws
                        .pinned_topk
                        .as_mut()
                        .expect("Qwen4 pinned topk buffer allocated");
                    let pinned_proj_h = dws
                        .pinned_proj_h
                        .as_mut()
                        .expect("Qwen4 pinned proj_h buffer allocated");
                    unsafe {
                        pinned_topk.enqueue_from(topk_dev, topk_pairs * 8, &self.e.stream)?;
                        pinned_proj_h.enqueue_from(
                            dflash.proj_h_buffer(),
                            proj_elems * 4,
                            &self.e.stream,
                        )?;
                    }
                    self.e.stream.synchronize()?;
                    let topk_u32 = unsafe { pinned_topk.as_slice::<u32>(topk_pairs * 2) };
                    let proj_h_slice = unsafe { pinned_proj_h.as_slice::<f32>(proj_elems) };
                    let all_cands =
                        crate::spec_arch::dflash2::merge_topk_tiles(topk_u32, k, top_k);
                    proposal.extend(dflash.select_candidates_from_topk(
                        last,
                        &all_cands,
                        proj_h_slice,
                    ));
                }
                timings.selector += t_s.elapsed();

                // Phase 4: Target verification (existing VerifyBatch, m = k + 1 in 2..=5)
                let t_v = Instant::now();
                let m = k + 1;
                histories.clear();
                embeddings.clear();
                positions.clear();
                for (j, token) in std::iter::once(last)
                    .chain(proposal.iter().copied())
                    .enumerate()
                {
                    histories.push(history);
                    let lexical = self.lexical(&mut history, token as u32, &mut inner_run);
                    embeddings.extend_from_slice(&lexical);
                    positions.extend_from_slice(&Self::make_step(
                        self.w.rope_freq_base,
                        token,
                        pos + j,
                    ));
                }
                unsafe {
                    batch
                        .host_ple
                        .enqueue(&embeddings, &batch.scratch.ple, &self.e.stream)?;
                    batch
                        .host_step
                        .enqueue(&positions, &batch.scratch.step, &self.e.stream)?;
                }
                let cap_ptr = p(&dws.capture_buf);
                let mut graph = dws.graphs[m - 2].take();
                let res = segment(&self.e.stream, self.enabled.then_some(&mut graph), || {
                    self.verify_batch_inner(
                        &batch,
                        m,
                        Some((&target_layer_ids, cap_ptr, tap)),
                    )
                });
                dws.graphs[m - 2] = graph;
                res?;
                self.e.stream.synchronize()?;
                let mut winners = [0u32; 10];
                batch.scratch.winner.copy_to(&mut winners[..2 * m])?;
                let mut committed = 0usize;
                for (j, pair) in winners[..2 * m].chunks_exact(2).enumerate() {
                    let token = pair[0] as usize;
                    require(token < VOCAB, "invalid Qwen4 DFlash 2 batch argmax")?;
                    tokens.push(token);
                    ids.push(token);
                    committed += 1;
                    if !on_token(token) {
                        stopped = true;
                        break;
                    }
                    if proposal.get(j) != Some(&token) {
                        break;
                    }
                }
                let accepted = committed - 1;
                if committed < m {
                    history = histories[committed];
                    rollbacks += 1;
                }
                let slot = VerifyBatch::settle_slot(m, committed, false);
                let mut sgraph = batch.settle_graphs[slot].take();
                let sres = segment(&self.e.stream, self.enabled.then_some(&mut sgraph), || {
                    self.settle(&batch, m, committed, None)
                });
                batch.settle_graphs[slot] = sgraph;
                sres?;
                if profile {
                    self.e.stream.synchronize()?;
                }
                timings.verify += t_v.elapsed();

                // Phase 5: Incremental context update for the `committed` tokens
                if !stopped && tokens.len() < count {
                    let t_c = Instant::now();
                    dflash.update_context(&self.e.stream, cap_ptr, committed, pos)?;
                    if profile {
                        self.e.stream.synchronize()?;
                    }
                    timings.ctx_update += t_c.elapsed();
                }

                verify_steps += 1;
                proposed += k;
                accepted_total += accepted;
            }
            self.e.stream.synchronize()?;
            let decode = t_decode.elapsed();

            Ok(DFlash2Run {
                tokens,
                reused: 0,
                ttft,
                decode,
                verify_steps,
                proposed,
                accepted: accepted_total,
                rollbacks,
                timings,
            })
        })();

        self.verify_workspace = Some(batch);
        self.dflash_workspace = Some(dws);
        run_result
    }
}
