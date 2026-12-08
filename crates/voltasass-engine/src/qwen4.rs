//! Short-context, single-sequence Qwen4 decoder. All captured addresses are stable.
use super::*;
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
        let mut argv = [ptr::null_mut(); 9];
        for (dst, arg) in argv.iter_mut().zip(args) {
            *dst = ptr::from_ref(arg).cast_mut().cast();
        }
        // These elementwise images accept only pointers. Their device storage is model-owned.
        unsafe {
            self.f.launch(
                [self.blocks, 1, 1],
                [self.threads, 1, 1],
                0,
                e.stream.as_raw(),
                &mut argv[..args.len()],
            )
        }
    }
}
struct Scratch {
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
    router_logits: DeviceBuffer,
    mid: DeviceBuffer,
    partials: DeviceBuffer,
    shared: DeviceBuffer,
    shared_gate: DeviceBuffer,
    ple: DeviceBuffer,
    history: DeviceBuffer,
    step: DeviceBuffer,
    logits: DeviceBuffer,
    tmp: DeviceBuffer,
    winner: DeviceBuffer,
}
enum Cache {
    Gdn(DeviceBuffer),
    Qsa(DeviceBuffer, DeviceBuffer),
}
struct Kernels {
    point: HashMap<String, Op>,
    gem: HashMap<(usize, usize, bool), (CudaFunction, GemvLaunchConfig)>,
    router_logits: CudaFunction,
    router_topk: CudaFunction,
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
    pub graph_launches: usize,
}
pub struct Qwen4Model {
    graph: Option<CudaGraphExec>,
    e: DecodeEngine,
    w: Qwen4Weights,
    s: Scratch,
    caches: Vec<Cache>,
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
        require(
            (1..=2048).contains(&capacity),
            "Qwen4 dense capacity must be 1..=2048",
        )?;
        let tokenizer = Tokenizer::from_gguf(&voltasass_gguf::reader::Gguf::open(path)?)?;
        let before = ctx.memory_info()?.0;
        let w = qwen4_loader::load(path, &ctx)?;
        let e = DecodeEngine::new(ctx.clone())?;
        let a = |n: usize| ctx.alloc(n * 4);
        let s = Scratch {
            streams: a(8192)?,
            norm: a(8192)?,
            down: a(288)?,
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
            history: a(9 * 8192)?,
            step: a(70)?,
            router_logits: a(256)?,
            logits: a(VOCAB)?,
            tmp: a(512)?,
            winner: a(2)?,
        };
        let caches = (0..40)
            .map(|i| {
                if i % 4 == 3 {
                    Ok(Cache::Qsa(a(capacity * 512)?, a(capacity * 512)?))
                } else {
                    Ok(Cache::Gdn(a(STATE + 3 * 8192)?))
                }
            })
            .collect::<R<Vec<_>>>()?;
        let load = |(m, b): (KernelManifest, Vec<u8>)| ctx.load_cubin(&b)?.get_function(&m.name);
        let mut point = HashMap::new();
        for k in [
            ops::embed_k16(),
            ops::hc_stream_norm_4x2048(),
            ops::hc_read_collapse(),
            ops::hc_inject_norm(false),
            ops::ple_gate(),
            ops::ple_conv(true),
            ops::gdn_conv4_l2_gates(),
            ops::gdn_recurrence(),
            ops::gdn_output_norm(),
            ops::qsa_prep(capacity as u32),
            ops::hc_inject_norm(true),
            ops::dot_rows(64, false),
        ] {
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
        for group in std::iter::once(&w.global).chain(&w.layers) {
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
            router_logits: load(build_qwen4_router_shared_gate_cubin())?,
            router_topk: load(build_moe_softmax_topk_f32_cubin(256, 8))?,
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
            graph: None,
            e,
            w,
            s,
            caches,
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
    fn hc(&self, w: &Weights, stem: &str, inject: bool, needs_norm: bool) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let s = &self.s;
        if needs_norm {
            self.op(
                "hc_stream_norm_4x2048",
                &[
                    p(&s.streams),
                    p(&s.norm),
                    p(&w[&format!("{stem}_norm.weight")].buffer),
                ],
            )?;
        }
        let down = if inject { "down_inject" } else { "down" };
        self.proj(
            &w[&format!("{stem}_{down}.weight")],
            p(&s.norm),
            p(&s.down),
            false,
        )?;
        self.proj(
            &w[&format!("{stem}_up.weight")],
            p(&s.down),
            p(&s.up),
            false,
        )?;
        self.op("hc_read_collapse", &[p(&s.norm), p(&s.up), p(&s.x)])
    }
    fn ple(&self, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let s = &self.s;
        self.proj(&w["ple_key.weight"], p(&s.ple), p(&s.up), false)?;
        self.proj(&w["ple_value.weight"], p(&s.ple), p(&s.y), false)?;
        self.op(
            "hc_stream_norm_4x2048",
            &[p(&s.up), p(&s.up), p(&w["ple_norm_key.weight"].buffer)],
        )?;
        self.op("ple_gate", &[p(&s.up), p(&s.norm), p(&s.y), p(&s.input)])?;
        self.op(
            "hc_stream_norm_4x2048",
            &[
                p(&s.input),
                p(&s.norm),
                p(&w["ple_norm_conv.weight"].buffer),
            ],
        )?;
        let h = p(&s.history);
        self.op(
            "ple_conv_inject",
            &[
                p(&s.streams),
                p(&s.input),
                p(&s.norm),
                h,
                h,
                h,
                p(&w["ple_conv1d.weight"].buffer),
                p(&s.step) + 12,
            ],
        )
    }
    fn mixer(&self, w: &Weights, cache: &Cache) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let s = &self.s;
        let x = p(&s.x);
        let input = p(&s.input);
        let mix = p(&s.mix);
        let wp = |name: &str| p(&w[name].buffer);
        let out = match cache {
            Cache::Gdn(state) => {
                self.proj(&w["attn_qkv_gate.weight"], x, input, false)?;
                self.op(
                    "qwen4_beta_alpha",
                    &[x, wp("ssm_beta_alpha.weight"), p(&s.params)],
                )?;
                self.op(
                    "qwen4_gdn_conv4_l2_gates",
                    &[
                        input,
                        wp("ssm_conv1d.weight"),
                        p(state) + (STATE * 4) as u64,
                        p(&s.params),
                        wp("ssm_a"),
                        wp("ssm_dt.bias"),
                        p(&s.gates),
                    ],
                )?;
                self.op("qwen4_gdn_recurrence", &[input, p(&s.gates), p(state), mix])?;
                self.op(
                    "qwen4_gdn_output_norm",
                    &[mix, mix, wp("ssm_norm.weight"), input + 8192 * 4],
                )?;
                "ssm_out.weight"
            }
            Cache::Qsa(kc, vc) => {
                self.proj(&w["attn_q.weight"], x, input, false)?;
                self.proj(&w["attn_k.weight"], x, p(&s.k), false)?;
                self.proj(&w["attn_v.weight"], x, p(&s.v), false)?;
                self.op(
                    "qwen4_qsa_prep",
                    &[
                        input,
                        p(&s.k),
                        p(&s.v),
                        wp("attn_q_norm.weight"),
                        wp("attn_k_norm.weight"),
                        p(&s.q),
                        p(kc),
                        p(vc),
                        p(&s.step),
                    ],
                )?;
                unsafe {
                    self.ops.attn.launch_with_gate(
                        &self.e.stream,
                        p(&s.q),
                        p(kc),
                        p(vc),
                        mix,
                        p(&s.lse),
                        p(&s.step) + 8,
                        self.ops.splits,
                        0.0625,
                        Some(input),
                    )?;
                }
                "attn_output.weight"
            }
        };
        self.proj(&w[out], mix, p(&s.y), false)
    }
    fn moe(&self, w: &Weights, next_gamma: &Weight) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let s = &self.s;
        let x = p(&s.x);
        let ids = p(&s.ids);
        let weights = p(&s.weights);
        let rlogits = p(&s.router_logits);
        launch!(self.e,self.ops.router_logits,257,128;x,p(&w["ffn_gate_inp.weight"].buffer),rlogits,p(&w["ffn_gate_inp_shexp.weight"].buffer),p(&s.shared_gate))?;
        launch!(self.e,self.ops.router_topk,1,256;rlogits,ids,weights)?;
        for (name, kernel, src, dst) in [
            ("ffn_gate_exps.weight", &self.ops.paired, x, p(&s.mid)),
            (
                "ffn_down_exps.weight",
                &self.ops.down,
                p(&s.mid),
                p(&s.partials),
            ),
        ] {
            let weight = &w[name];
            let n = weight.rows as u32;
            let k = weight.columns as u32;
            launch_grid!(self.e,kernel,[4*n.div_ceil(32),8,1],128;src,p(&weight.buffer),dst,n,k,n*k/2,k,ids,weight.expert_stride_bytes as u64)?;
        }
        self.proj(&w["ffn_gate_shexp.weight"], x, p(&s.mid), true)?;
        self.proj(&w["ffn_down_shexp.weight"], p(&s.mid), p(&s.shared), false)?;
        self.op(
            "qwen4_moe_reduce_hc_inject_norm",
            &[
                p(&s.streams),
                p(&s.down) + 1024,
                p(&s.partials),
                p(&next_gamma.buffer),
                p(&s.norm),
                weights,
                p(&s.shared),
                p(&s.shared_gate),
            ],
        )
    }
    fn forward(&self, head: bool) -> R<()> {
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        let emb = p(&self.w.global["token_embd.weight"].buffer);
        self.op(
            "qwen4_embed",
            &[emb, emb + (H * VOCAB / 2) as u64, p(&s.step), p(&s.streams)],
        )?;
        for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
            if i == 1 {
                self.ple(w)?;
            }
            self.hc(w, "hc_attn", true, i <= 1)?;
            self.mixer(w, cache)?;
            self.op(
                "qwen4_hc_inject_norm",
                &[
                    p(&s.streams),
                    p(&s.down) + 1024,
                    p(&s.y),
                    p(&w["hc_ffn_norm.weight"].buffer),
                    p(&s.norm),
                ],
            )?;
            self.hc(w, "hc_ffn", true, false)?;
            // PLE consumes the first MoE update before layer one's attention.
            let next_gamma = match self.w.layers.get(i + 1) {
                Some(next) if i == 0 => &next["ple_norm_query.weight"],
                Some(next) => &next["hc_attn_norm.weight"],
                None => &self.w.global["output_hc_norm.weight"],
            };
            self.moe(w, next_gamma)?;
        }
        if head {
            self.hc(&self.w.global, "output_hc", false, false)?;
            self.proj(
                &self.w.global["output.weight"],
                p(&s.x),
                p(&s.logits),
                false,
            )?;
            self.e.reduce(&s.logits, &s.tmp, &s.winner)?;
        }
        Ok(())
    }
    pub fn generate(&mut self, prompt: &[usize], count: usize) -> ResultT<Qwen4Run> {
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
        let start = Instant::now();
        let mut run = Qwen4Run::default();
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
        let mut first = start;
        for pos in 0..prompt.len() + count - 1 {
            let token = prompt
                .get(pos)
                .copied()
                .unwrap_or_else(|| *run.tokens.last().unwrap()) as u32;
            let mut lexical = [0.; H];
            let lookup_start = Instant::now();
            self.w.ple.lookup(&mut history, Some(token), &mut lexical);
            let lookup = lookup_start.elapsed();
            run.ple_lookup += lookup;
            run.ple_lookup_max = run.ple_lookup_max.max(lookup);
            let pos32 = pos as u32;
            let mut step = [0u32; 70];
            step[..6].copy_from_slice(&[
                token,
                pos32,
                pos32 + 1,
                pos32 % 9,
                (pos32 + 3) % 9,
                (pos32 + 6) % 9,
            ]);
            let (cos, sin) = ops::qsa_angles_with_base([pos32; 3], self.w.rope_freq_base);
            step[6..38].copy_from_slice(&cos.map(f32::to_bits));
            step[38..].copy_from_slice(&sin.map(f32::to_bits));
            // The previous iteration completed its transfer before these staging buffers are reused.
            self.e.stream.synchronize()?;
            unsafe {
                self.host_e.enqueue(&lexical, &self.s.ple, &self.e.stream)?;
                self.host_step
                    .enqueue(&step, &self.s.step, &self.e.stream)?;
            }
            let head = pos + 1 >= prompt.len();
            let mut graph = self.graph.take();
            let graph_step = head && self.enabled;
            let result = segment(&self.e.stream, graph_step.then_some(&mut graph), || {
                self.forward(head)
            });
            self.graph = graph;
            result?;
            if head {
                self.e.stream.synchronize()?;
                let mut result = [0u32; 2];
                self.s.winner.copy_to(&mut result)?;
                require((result[0] as usize) < VOCAB, "invalid Qwen4 argmax")?;
                run.tokens.push(result[0] as usize);
                run.graph_launches += usize::from(graph_step);
                if run.tokens.len() == 1 {
                    first = Instant::now();
                    run.ttft = first - start;
                }
            }
        }
        run.decode = first.elapsed();
        Ok(run)
    }
}
