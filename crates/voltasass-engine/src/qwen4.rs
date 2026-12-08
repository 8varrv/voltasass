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
impl Scratch {
    fn new(ctx: &CudaContext) -> R<Self> {
        let a = |n: usize| ctx.alloc(n * 4);
        Ok(Self {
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
        })
    }
}
struct VerifyRow {
    s: Scratch,
    // Each entry holds both the delta matrix and raw conv4 history.
    before: Vec<DeviceBuffer>,
}
struct VerifyBatch {
    rows: Vec<VerifyRow>,
    half: DeviceBuffer,
    out: DeviceBuffer,
}
impl VerifyBatch {
    fn new(ctx: &CudaContext, m: usize) -> R<Self> {
        let rows = (0..m)
            .map(|_| {
                Ok(VerifyRow {
                    s: Scratch::new(ctx)?,
                    before: (0..30)
                        .map(|_| ctx.alloc((STATE + 3 * 8192) * 4))
                        .collect::<R<_>>()?,
                })
            })
            .collect::<R<_>>()?;
        Ok(Self {
            rows,
            half: ctx.alloc(m * 12288 * 4)?,
            out: ctx.alloc(m * VOCAB * 4)?,
        })
    }
}
enum Cache {
    Gdn(DeviceBuffer),
    Qsa(DeviceBuffer, DeviceBuffer),
}
struct Kernels {
    point: HashMap<String, Op>,
    gem: HashMap<(usize, usize, bool), (CudaFunction, GemvLaunchConfig)>,
    hmma: CudaFunction,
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
    pub proposed: usize,
    pub accepted: usize,
    pub steps: usize,
    pub verify: Duration,
    pub draft: Duration,
    pub workspace_bytes: usize,
    pub graph_launches: usize,
}
pub struct Qwen4Model {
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
            ops::hc_silu_div4(true),
            ops::hc_silu_div4(false),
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
            hmma: load(voltasass_kernels_gemm::build_w4a16_qpn_k32_hmma_compensated_cubin())?,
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
    fn hc(&self, s: &Scratch, w: &Weights, stem: &str, inject: bool, needs_norm: bool) -> R<()> {
        let p = DeviceBuffer::device_ptr;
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
    fn ple(&self, s: &Scratch, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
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
        let h = p(&self.s.history);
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
    fn mixer(&self, s: &Scratch, w: &Weights, cache: &Cache) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let x = p(&s.x);
        let input = p(&s.input);
        let mix = p(&s.mix);
        match cache {
            Cache::Gdn(_) => self.proj(&w["attn_qkv_gate.weight"], x, input, false)?,
            Cache::Qsa(_, _) => {
                self.proj(&w["attn_q.weight"], x, input, false)?;
                self.proj(&w["attn_k.weight"], x, p(&s.k), false)?;
                self.proj(&w["attn_v.weight"], x, p(&s.v), false)?;
            }
        }
        let out = self.mix_state(s, w, cache)?;
        self.proj(&w[out], mix, p(&s.y), false)
    }
    fn mix_state(&self, s: &Scratch, w: &Weights, cache: &Cache) -> R<&'static str> {
        let p = DeviceBuffer::device_ptr;
        let x = p(&s.x);
        let input = p(&s.input);
        let mix = p(&s.mix);
        let wp = |name: &str| p(&w[name].buffer);
        Ok(match cache {
            Cache::Gdn(state) => {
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
        })
    }
    fn indexed(&self, s: &Scratch, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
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
        Ok(())
    }
    fn moe(&self, s: &Scratch, w: &Weights, next_gamma: &Weight) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let x = p(&s.x);
        self.indexed(s, w)?;
        self.proj(&w["ffn_gate_shexp.weight"], x, p(&s.mid), true)?;
        self.proj(&w["ffn_down_shexp.weight"], p(&s.mid), p(&s.shared), false)?;
        self.finish_moe(s, next_gamma)
    }
    fn finish_moe(&self, s: &Scratch, next_gamma: &Weight) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let weights = p(&s.weights);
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
    fn embed(&self, s: &Scratch) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        let emb = p(&self.w.global["token_embd.weight"].buffer);
        self.op(
            "qwen4_embed",
            &[emb, emb + (H * VOCAB / 2) as u64, p(&s.step), p(&s.streams)],
        )
    }
    fn inject(&self, s: &Scratch, w: &Weights) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        self.op(
            "qwen4_hc_inject_norm",
            &[
                p(&s.streams),
                p(&s.down) + 1024,
                p(&s.y),
                p(&w["hc_ffn_norm.weight"].buffer),
                p(&s.norm),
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
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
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
    fn copy_words(&self, from: u64, to: u64, n: u32) -> R<()> {
        launch!(self.e,self.e.copy,n.div_ceil(128),128;from,to,n)
    }

    // Each input is independently staged as binary16. The entire M-by-N
    // result comes from a single CTA grid over the existing packed weights.
    fn batch_proj(
        &self,
        batch: &VerifyBatch,
        m: usize,
        w: &Weight,
        src: fn(&Scratch) -> &DeviceBuffer,
        dst: fn(&Scratch) -> &DeviceBuffer,
        paired: bool,
    ) -> R<()> {
        let k = w.columns as u32;
        let n = w.rows as u32;
        let packed_n = n.next_multiple_of(32);
        let half = batch.half.device_ptr();
        let out = batch.out.device_ptr();
        for (j, row) in batch.rows[..m].iter().enumerate() {
            prefill::layout(
                &self.e,
                &self.e.batch.half,
                src(&row.s).device_ptr(),
                half + (j * w.columns * 2) as u64,
                [0; 2],
                [k, 1, 1],
                [0; 2],
                [0; 2],
            )?;
            prefill::layout(
                &self.e,
                &self.e.batch.tail,
                src(&row.s).device_ptr(),
                half + ((m + j) * w.columns * 2) as u64,
                [0; 2],
                [k, 1, 1],
                [0; 2],
                [0; 2],
            )?;
        }
        launch_grid!(self.e,self.ops.hmma,[packed_n/32,1,1],256;half,w.buffer.device_ptr(),out,m as u32,packed_n,k,packed_n*k/2)?;
        for (j, row) in batch.rows[..m].iter().enumerate() {
            let result = out + (j * packed_n as usize * 4) as u64;
            let dest = dst(&row.s).device_ptr();
            if paired {
                prefill::layout(
                    &self.e,
                    &self.e.batch.silu,
                    result,
                    dest,
                    [0; 2],
                    [n / 2, 1, 1],
                    [0; 2],
                    [0; 2],
                )?;
            } else {
                self.copy_words(result, dest, n)?;
            }
        }
        Ok(())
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
        let p = DeviceBuffer::device_ptr;
        let rows = &b.rows[..m];
        if norm {
            for VerifyRow { s, .. } in rows {
                self.op(
                    "hc_stream_norm_4x2048",
                    &[
                        p(&s.streams),
                        p(&s.norm),
                        p(&w[&format!("{stem}_norm.weight")].buffer),
                    ],
                )?;
            }
        }
        let suffix = if inject { "down_inject" } else { "down" };
        self.batch_proj(
            b,
            m,
            &w[&format!("{stem}_{suffix}.weight")],
            |s| &s.norm,
            |s| &s.down,
            false,
        )?;
        for row in rows {
            self.op(
                if inject {
                    "hc_down_inject_div4"
                } else {
                    "hc_silu_div4"
                },
                &[p(&row.s.down)],
            )?;
        }
        self.batch_proj(
            b,
            m,
            &w[&format!("{stem}_up.weight")],
            |s| &s.down,
            |s| &s.up,
            false,
        )?;
        for VerifyRow { s, .. } in rows {
            self.op("hc_read_collapse", &[p(&s.norm), p(&s.up), p(&s.x)])?;
        }
        Ok(())
    }
    fn verify_batch(&self, b: &VerifyBatch, m: usize) -> R<()> {
        let rows = &b.rows[..m];
        for row in rows {
            self.embed(&row.s)?;
        }
        for (i, (w, cache)) in self.w.layers.iter().zip(&self.caches).enumerate() {
            if i == 1 {
                for row in rows {
                    self.s.history.copy_on(&row.s.history, &self.e.stream)?;
                    self.ple(&row.s, w)?;
                }
            }
            self.batch_hc(b, m, w, "hc_attn", true, i <= 1)?;
            let proj =
                |name: &str,
                 src: fn(&Scratch) -> &DeviceBuffer,
                 dst: fn(&Scratch) -> &DeviceBuffer,
                 paired| self.batch_proj(b, m, &w[name], src, dst, paired);
            let out = match cache {
                Cache::Gdn(_) => {
                    proj("attn_qkv_gate.weight", |s| &s.x, |s| &s.input, false)?;
                    "ssm_out.weight"
                }
                Cache::Qsa(_, _) => {
                    proj("attn_q.weight", |s| &s.x, |s| &s.input, false)?;
                    proj("attn_k.weight", |s| &s.x, |s| &s.k, false)?;
                    proj("attn_v.weight", |s| &s.x, |s| &s.v, false)?;
                    "attn_output.weight"
                }
            };
            for row in rows {
                if let Cache::Gdn(state) = cache {
                    state.copy_on(&row.before[i - i / 4], &self.e.stream)?;
                }
                self.mix_state(&row.s, w, cache)?;
            }
            proj(out, |s| &s.mix, |s| &s.y, false)?;
            for row in rows {
                self.inject(&row.s, w)?;
            }
            self.batch_hc(b, m, w, "hc_ffn", true, false)?;
            for row in rows {
                self.indexed(&row.s, w)?;
            }
            proj("ffn_gate_shexp.weight", |s| &s.x, |s| &s.mid, true)?;
            proj("ffn_down_shexp.weight", |s| &s.mid, |s| &s.shared, false)?;
            for row in rows {
                self.finish_moe(&row.s, self.next_gamma(i))?;
            }
        }
        self.batch_hc(b, m, &self.w.global, "output_hc", false, false)?;
        self.batch_proj(
            b,
            m,
            &self.w.global["output.weight"],
            |s| &s.x,
            |s| &s.logits,
            false,
        )?;
        for VerifyRow { s, .. } in rows {
            self.e.reduce(&s.logits, &s.tmp, &s.winner)?;
        }
        Ok(())
    }
    fn rollback(&self, row: &VerifyRow) -> R<()> {
        row.s.history.copy_on(&self.s.history, &self.e.stream)?;
        for (i, cache) in self.caches.iter().enumerate() {
            if let Cache::Gdn(state) = cache {
                row.before[i - i / 4].copy_on(state, &self.e.stream)?;
            }
        }
        // Both attention kernels use the position and visible length in step.
        // The next committed position overwrites the first discarded KV slot.
        Ok(())
    }
    fn mtp(&self, s: &Scratch, previous: u64, head: bool) -> R<()> {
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
        self.embed(s)?;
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
        self.hc(s, w, "hc_attn", true, true)?;
        self.mixer(s, w, self.mtp_cache.as_ref().unwrap())?;
        self.inject(s, w)?;
        self.hc(s, w, "hc_ffn", true, false)?;
        self.moe(s, w, &w["nextn.hc_head_norm.weight"])?;
        if head {
            self.hc(s, w, "nextn.hc_head", false, false)?;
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
        let free = self.e.ctx.memory_info()?.0;
        let mut batch = if k > 0 {
            Some(VerifyBatch::new(&self.e.ctx, k + 1)?)
        } else {
            None
        };
        let mut draft = if matches!(method, SpeculativeMethod::Mtp { .. }) {
            Some(Scratch::new(&self.e.ctx)?)
        } else {
            None
        };
        let workspace_bytes = free.saturating_sub(self.e.ctx.memory_info()?.0);
        let start = Instant::now();
        let mut run = Qwen4Run::default();
        let zero = |b: &DeviceBuffer| launch!(self.e,self.ops.zero,(b.size_bytes()/2048)as u32,128;b.device_ptr());
        run.workspace_bytes = workspace_bytes;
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
                d.step.copy_from(&step)?;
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
        if let Some(b) = batch.as_mut() {
            let mut ids = prompt.to_vec();
            ids.push(run.tokens[0]);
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
                            d.step.copy_from(&self.step(token, pos + j))?;
                            self.mtp(d, previous, true)?;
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
                let mut histories = Vec::with_capacity(m);
                for (j, token) in std::iter::once(last)
                    .chain(proposals.iter().copied())
                    .enumerate()
                {
                    histories.push(history);
                    let lexical = self.lexical(&mut history, token as u32, &mut run);
                    let s = if m == 1 {
                        &mut self.s
                    } else {
                        &mut b.rows[j].s
                    };
                    s.ple.copy_from(&lexical)?;
                    let step = Self::make_step(self.w.rope_freq_base, token, pos + j);
                    s.step.copy_from(&step)?;
                }
                if m == 1 {
                    self.target_step(true, &mut run)?;
                    let token = self.winner(&self.s)?;
                    ids.push(token);
                    run.tokens.push(token);
                } else {
                    self.verify_batch(b, m)?;
                    let mut committed = 0;
                    for (j, row) in b.rows[..m].iter().enumerate() {
                        let token = self.winner(&row.s)?;
                        run.tokens.push(token);
                        ids.push(token);
                        committed += 1;
                        if proposals.get(j) != Some(&token) {
                            break;
                        }
                    }
                    run.accepted += committed - 1;
                    if committed < m {
                        self.rollback(&b.rows[committed])?;
                        history = histories[committed];
                    }
                    // Slot pos already used the committed previous target state. Repair
                    // later draft KV slots with verified target states (teacher forcing).
                    if let Some(d) = draft.as_mut() {
                        for j in 1..committed {
                            self.e.stream.synchronize()?;
                            d.step.copy_from(&self.step(proposals[j - 1], pos + j))?;
                            self.mtp(d, b.rows[j - 1].s.streams.device_ptr(), false)?;
                        }
                    }
                    b.rows[committed - 1]
                        .s
                        .streams
                        .copy_on(&self.s.streams, &self.e.stream)?;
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
        Ok(run)
    }
}
