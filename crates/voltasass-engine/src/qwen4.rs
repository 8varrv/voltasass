//! Short-context, single-sequence Qwen4 decoder. All captured addresses are stable.
use super::*;
use crate::{ngram_propose, SpeculativeMethod};
use crate::{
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
    build_moe_k32_n8_indexed_cubin, build_moe_softmax_topk_f32_cubin,
    build_qwen4_router_shared_gate_cubin, build_w4a16_qpn_k32_shape_variant, K32Output,
};
#[cfg(test)]
#[path = "qwen4_mtp_test.rs"]
mod mtp_reference;
const H: usize = 2048;
const VOCAB: usize = 248320;
const STATE: usize = 32 * 128 * 128;
type ResultT<T> = Result<T, Box<dyn std::error::Error>>;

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
    rollback_graphs: [Option<CudaGraphExec>; 4],
    scratch: Scratch,
    before: Vec<DeviceBuffer>,
    raw: DeviceBuffer,
    params: DeviceBuffer,
    half: DeviceBuffer,
    host_ple: PinnedUpload,
    host_step: PinnedUpload,
    m: usize,
}
impl VerifyBatch {
    fn new(ctx: &CudaContext, m: usize) -> R<Self> {
        Ok(Self {
            graphs: Default::default(),
            rollback_graphs: Default::default(),
            scratch: Scratch::batch(ctx, m)?,
            before: (0..30)
                .map(|_| ctx.alloc((STATE + 3 * 8192) * 4))
                .collect::<R<_>>()?,
            raw: ctx.alloc(30 * m * 12288 * 4)?,
            params: ctx.alloc(30 * m * 64 * 4)?,
            half: ctx.alloc(m * H * 4)?,
            host_ple: PinnedUpload::new(ctx, m * H * 4)?,
            host_step: PinnedUpload::new(ctx, m * 70 * 4)?,
            m,
        })
    }
    fn gdn_row(&self, layer: usize, j: usize) -> Row {
        let slot = ((layer - layer / 4) * self.m + j) as u64;
        Row {
            input: self.raw.device_ptr() + slot * 12288 * 4,
            params: self.params.device_ptr() + slot * 64 * 4,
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
    multivec: Vec<[CudaFunction; 4]>,
    hmma: CudaFunction,
    router_logits: CudaFunction,
    router_topk: CudaFunction,
    candidate_experts: [CudaFunction; 4],
    paired: CudaFunction,
    down: CudaFunction,
    zero: CudaFunction,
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
pub struct Qwen4Model {
    verify_workspace: Option<VerifyBatch>,
    draft_workspace: Option<([Option<CudaGraphExec>; 2], Scratch)>,
    graph: Option<CudaGraphExec>,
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
            ops::gdn_output_norm(),
            ops::qsa_prep(capacity as u32),
            ops::qsa_prepare(capacity as u32, true),
            ops::hc_inject_norm(true),
            ops::dot_rows(64, false),
        ] {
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
                    build_moe_k32_n8_indexed_cubin(true),
                    &[2, 4, 6, 19, 20, 24, 21, 8, 10],
                    &[(2, 2048), (6, 4096), (8, 8)],
                ))?,
                load(ops::candidate_grid(
                    build_moe_k32_n8_indexed_cubin(false),
                    &[2, 4, 6, 19, 20, 24, 21, 8, 10],
                    &[(2, 4096), (6, 16384), (8, 8)],
                ))?,
            ],
            paired: load(build_moe_k32_n8_indexed_cubin(true))?,
            down: load(build_moe_k32_n8_indexed_cubin(false))?,
            zero: load(super::hybrid::ops::zero_state())?,
            attn: ops::qsa_attention(&ctx, capacity as u32, splits)?,
            splits,
        };
        let host_e = PinnedUpload::new(&ctx, H * 4)?;
        let host_step = PinnedUpload::new(&ctx, 70 * 4)?;
        ctx.synchronize()?;
        let resident_bytes = before.saturating_sub(ctx.memory_info()?.0);
        let host_ple_bytes = w.ple.size_bytes();
        Ok(Self {
            verify_workspace: None,
            draft_workspace: None,
            graph: None,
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
            tokenizer,
            resident_bytes,
            host_ple_bytes,
        })
    }
    pub fn set_graph(&mut self, enabled: bool) {
        self.enabled = enabled;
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
        for (name, kernel, src, dst) in [
            ("ffn_gate_exps.weight", paired, x, s.mid),
            ("ffn_down_exps.weight", down, s.mid, s.partials),
        ] {
            let weight = &w[name];
            let n = weight.rows as u32;
            let k = weight.columns as u32;
            launch_grid!(self.e,kernel,[4*n.div_ceil(32),8,m as u32],128;src,p(&weight.buffer),dst,n,k,n*k/2,k,ids,weight.expert_stride_bytes as u64)?;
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
    fn forward(&self, head: bool) -> R<()> {
        let s = &self.s.row(0);
        self.embed(s)?;
        for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
            if i == 1 {
                self.ple(s, w)?;
            }
            self.hc(s, w, "hc_attn", true, i <= 1)?;
            self.mixer(s, w, cache)?;
            self.inject(s, w)?;
            self.hc(s, w, "hc_ffn", true, false)?;
            // PLE consumes the first MoE update before layer one's attention.
            self.moe(s, w, self.next_gamma(i))?;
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
    fn gdn_sequence(&self, b: &VerifyBatch, m: usize, state: &DeviceBuffer) -> R<()> {
        let r = b.scratch.row(0);
        let name = if m == 1 {
            "qwen4_gdn_recurrence".to_owned()
        } else {
            format!("qwen4_gdn_recurrence_{m}")
        };
        self.op(&name, &[r.q, r.gates, state.device_ptr(), r.mix])
    }
    fn verify_batch(&self, b: &VerifyBatch, m: usize) -> R<()> {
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
            match cache {
                Cache::Gdn(state) => {
                    state.copy_on(&b.before[i - i / 4], &self.e.stream)?;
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
                    for j in 0..m {
                        self.filter_gdn(&b.gdn_row(i, j), w, state)?;
                    }
                    self.gdn_sequence(b, m, state)?;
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
                    for j in 0..m {
                        let r = b.scratch.row(j);
                        // All candidate K/V slots are ready. Each row supplies its own causal length.
                        unsafe {
                            self.ops.attn.launch_with_gate(
                                &self.e.stream,
                                r.q,
                                kc.device_ptr(),
                                vc.device_ptr(),
                                r.mix,
                                r.lse,
                                r.step + 8,
                                self.ops.splits,
                                0.0625,
                                Some(s.input + (j * 8192 * 4) as u64),
                            )?;
                        }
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
    fn rollback(&self, b: &VerifyBatch, committed: usize) -> R<()> {
        self.copy_words(
            b.scratch.row(committed).history,
            self.s.history.device_ptr(),
            9 * 8192,
        )?;
        for (i, cache) in self.caches.iter().enumerate() {
            if let Cache::Gdn(state) = cache {
                b.before[i - i / 4].copy_on(state, &self.e.stream)?;
                for j in 0..committed {
                    self.filter_gdn(&b.gdn_row(i, j), &self.w.layers[i], state)?;
                }
                self.gdn_sequence(b, committed, state)?;
            }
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
        for stream in 0..4 {
            let offset = stream * (H * 4) as u64;
            self.copy_words(p(&s.norm) + offset, p(&s.input) + (H * 4) as u64, H as u32)?;
            self.proj(
                &w["nextn.eh_proj.weight"],
                p(&s.input),
                p(&s.streams) + offset,
                false,
            )?;
        }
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

    pub fn generate(&mut self, prompt: &[usize], count: usize) -> ResultT<Qwen4Run> {
        self.generate_with_spec(prompt, count, SpeculativeMethod::None)
    }
    pub fn generate_with_spec(
        &mut self,
        prompt: &[usize],
        count: usize,
        method: SpeculativeMethod,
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
            b.before.iter().map(DeviceBuffer::size_bytes).sum::<usize>()
                + b.raw.size_bytes()
                + b.params.size_bytes()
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
        for pos in 0..serial_inputs {
            let token = prompt
                .get(pos)
                .copied()
                .unwrap_or_else(|| *run.tokens.last().unwrap()) as u32;
            let lexical = self.lexical(&mut history, token, &mut run);
            let step = self.step(token as usize, pos);
            if let Some(d) = draft.as_mut() {
                self.e.stream.synchronize()?;
                unsafe {
                    self.host_step.enqueue(&step, &d.step, &self.e.stream)?;
                }
                self.mtp(d, self.s.streams.device_ptr(), false)?;
            }
            // The previous iteration completed its transfer before these staging buffers are reused.
            self.e.stream.synchronize()?;
            unsafe {
                self.host_e.enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                self.host_step
                    .enqueue(&step, &self.s.step, &self.e.stream)?;
            }
            let head = pos + 1 >= prompt.len();
            self.target_step(head, &mut run)?;
            if head {
                run.tokens.push(self.winner(&self.s)?);
                if run.tokens.len() == 1 {
                    first = Instant::now();
                    run.ttft = first - start;
                }
            }
        }
        let mut repair_graphs: [Option<CudaGraphExec>; 4] = Default::default();
        if let Some(b) = batch.as_mut() {
            let mut ids = prompt.to_vec();
            ids.push(run.tokens[0]);
            let mut histories = Vec::with_capacity(k + 1);
            let mut embeddings = Vec::with_capacity((k + 1) * H);
            let mut positions = Vec::with_capacity((k + 1) * 70);
            while run.tokens.len() < count {
                let pos = ids.len() - 1;
                let last = ids[pos];
                let limit = k.min(count - run.tokens.len() - 1);
                let t = Instant::now();
                let proposals = match method {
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
                            let result =
                                segment(&self.e.stream, self.enabled.then_some(&mut graph), || {
                                    self.mtp(d, previous, true)
                                });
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
                        if proposals.get(j) != Some(&token) {
                            break;
                        }
                    }
                    run.accepted += committed - 1;
                    if committed < m {
                        let mut graph = b.rollback_graphs[committed - 1].take();
                        let result =
                            segment(&self.e.stream, self.enabled.then_some(&mut graph), || {
                                self.rollback(b, committed)
                            });
                        b.rollback_graphs[committed - 1] = graph;
                        result?;
                        run.graph_launches += usize::from(self.enabled);
                        history = histories[committed];
                    }
                    // Slot pos already used the committed previous target state. Repair
                    // later draft KV slots with verified target states (teacher forcing).
                    if let Some(d) = draft.as_mut() {
                        for j in 1..committed {
                            segment(
                                &self.e.stream,
                                self.enabled.then_some(&mut repair_graphs[j - 1]),
                                || {
                                    self.mtp_at_step(
                                        d,
                                        b.scratch.row(j - 1).streams,
                                        false,
                                        b.scratch.row(j).step,
                                    )
                                },
                            )?;
                            run.graph_launches += usize::from(self.enabled);
                        }
                    }
                    if draft.is_some() {
                        self.copy_words(
                            b.scratch.row(committed - 1).streams,
                            self.s.streams.device_ptr(),
                            8192,
                        )?;
                    }
                }
                self.e.stream.synchronize()?;
                run.verify += verify_start.elapsed();
                run.proposed += proposals.len();
                run.steps += 1;
            }
        } else {
            run.steps = count - 1;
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
}
