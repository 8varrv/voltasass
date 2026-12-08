//! Qwen35 text-only forward pass. All activations, history and weights stay
//! resident on one stream. Only the final greedy ID crosses PCIe.
use super::*;
use crate::{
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
    build_w4a16_qpn_k32_gemv_add_cubin, select_w4a16_qpn_k32_gemv_cubin, GemvLaunchConfig,
};
#[path = "hybrid_ops.rs"]
pub(super) mod ops;
type ResultT<T> = gguf_loader::R<T>;
const STATE: usize = 48 * 128 * 128;
const REC: usize = STATE + 3 * 10240;
const RECORD: usize = 10240 + 48 + 48;
struct Scratch {
    x: DeviceBuffer,
    n: DeviceBuffer,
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
}
pub struct HybridModel {
    // Drop the executable before its captured kernels and allocations.
    decode_graph: Option<CudaGraphExec>,
    engine: DecodeEngine,
    weights: Weights,
    state: Vec<Cache>,
    s: Scratch,
    ops: Ops,
    capacity: usize,
    graph: bool,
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
        let (weights, tokenizer) = gguf_loader::load(path, &ctx, save, load)?;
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
            x: alloc(H)?,
            n: alloc(H)?,
            input: alloc(16480)?,
            mix: alloc(6144)?,
            out: alloc(H)?,
            q: alloc(6144)?,
            lse: alloc(24)?,
            mid: alloc(I)?,
            logits: alloc(VOCAB)?,
            tmp: alloc(512)?,
            id: alloc(2)?,
            cos: table(true)?,
            sin: table(false)?,
            gates: alloc(96)?,
            position: alloc(2)?,
        };
        let load = |(m, b): (KernelManifest, Vec<u8>)| ctx.load_cubin(&b)?.get_function(&m.name);
        let projection = |(m, b, cfg)| -> R<_> { Ok(Projection(load((m, b))?, cfg)) };
        let splits = (capacity as u32)
            .div_ceil(8)
            .next_power_of_two()
            .clamp(2, 32);
        let ops = Ops {
            attention: SplitKvD256DevLenRunner::new_fixed_g6(&ctx, capacity as u32, splits, true)?,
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
        };
        ctx.synchronize()?;
        let resident_bytes = before.saturating_sub(ctx.memory_info()?.0);
        Ok(Self {
            engine: e,
            weights,
            state,
            s,
            ops,
            capacity,
            tokenizer,
            graph: false,
            decode_graph: None,
            resident_bytes,
        })
    }
    pub fn set_graph(&mut self, enabled: bool) {
        self.graph = enabled;
    }

    fn step(
        &self,
        id: usize,
        pos: usize,
        head: bool,
        profile: bool,
        record: Option<u64>,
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
        let graph = graph.filter(|_| head && record.is_none() && !profile);
        let captured = graph.is_some();
        let mut head_start = None;
        segment(&e.stream, graph, || {
            self.forward_layers(profile, record, t)?;
            if head {
                head_start = profile.then(Instant::now);
                self.norm(&self.weights.final_norm)?;
                gem(e, &self.weights.head, p(&s.n), p(&s.logits))?;
                e.reduce(&s.logits, &s.tmp, &s.id)?;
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

    fn norm(&self, gamma: &DeviceBuffer) -> R<()> {
        let p = DeviceBuffer::device_ptr;
        launch!(self.engine,self.ops.norm,1,NORM_5120_THREADS;p(&self.s.x),p(gamma),p(&self.s.n),1u32,H as u32,1e-6f32)
    }

    fn forward_layers(&self, profile: bool, mut record: Option<u64>, t: &mut HybridRun) -> R<()> {
        let e = &self.engine;
        let s = &self.s;
        let p = DeviceBuffer::device_ptr;
        let input = p(&s.input);
        for (layer, cache) in self.weights.layers.iter().zip(&self.state) {
            let start = profile.then(Instant::now);
            let project = |kernel: &Projection, w| {
                self.norm(&layer.norm)?;
                kernel.launch(e, w, p(&s.n), input)
            };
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
                    project(&self.ops.gdn_input, w)?;
                    let alpha = input + 16384 * 4;
                    let beta = alpha + 48 * 4;
                    if let Some(dst) = record.as_mut() {
                        for (src, n) in [(input, 10240u32), (alpha, 96)] {
                            launch!(e,e.copy,n.div_ceil(128),128;src,*dst,n)?;
                            *dst += u64::from(n) * 4;
                        }
                    }
                    self.advance_gdn(input, alpha, beta, p(a), p(dt), p(conv), p(state))?;
                    launch!(e,self.ops.gated_norm,48,128;p(&s.mix),p(norm),input + 10240 * 4)?;
                }
                (Mixer::Full { input: w, qn, kn }, Cache::Full(kc, vc)) => {
                    let k = input + 12288 * 4;
                    project(&self.ops.attn_input, w)?;
                    launch!(e,self.ops.prep_qkv,28,128;input,p(qn),p(&s.q),p(&s.cos),p(&s.sin),p(&s.position),k,p(kn),p(kc),p(vc))?;
                    // The stream serializes all uses of the shared workspace and length.
                    // Q, K/V, mix and LSE are disjoint, aligned model allocations.
                    unsafe {
                        self.ops.attention.launch_with_gate(
                            &e.stream,
                            p(&s.q),
                            p(kc),
                            p(vc),
                            p(&s.mix),
                            p(&s.lse),
                            p(&s.position) + 4,
                            self.ops.splits,
                            0.0625,
                            Some(input),
                        )?;
                    }
                }
                _ => unreachable!(),
            }
            self.ops
                .output
                .launch(e, &layer.out, p(&s.mix), p(&s.out))?;
            launch!(e,self.ops.fused_norm,1,NORM_5120_THREADS;p(&s.out),p(&s.x),p(&layer.post),p(&s.x),p(&s.n),1u32,H as u32,1e-6f32)?;
            self.ops.paired.launch(e, &layer.gu, p(&s.n), p(&s.mid))?;
            self.ops
                .down_add
                .launch(e, &layer.down, p(&s.mid), p(&s.x))?;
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
    ) -> R<()> {
        let e = &self.engine;
        let gates = self.s.gates.device_ptr();
        launch!(e,self.ops.conv,80,128;qkv,conv,state+(STATE*4)as u64,alpha,beta,a,dt,gates)?;
        launch!(e,self.ops.rec,768,256;qkv,gates,state,self.s.mix.device_ptr())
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
                    self.advance_gdn(data, alpha, alpha + 48 * 4, p(a), p(dt), p(conv), p(state))?;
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
            _ => return Err("hybrid supports greedy and n-gram decoding".into()),
        };
        let mut history = Vec::with_capacity(prompt.len() + count);
        history.extend_from_slice(prompt);
        let mut proposal = Vec::with_capacity(width);
        let mut target = Vec::with_capacity(width + 1);
        let mut controller = AdaptiveDraftController::new(width);
        let mut checkpoint = Vec::new();
        let records = (width > 0)
            .then(|| self.engine.ctx.alloc((width + 1) * 48 * RECORD * 4))
            .transpose()?;
        const { assert!(REC % (4 * 128) == 0) };
        let e = &self.engine;
        for cache in &self.state {
            if let Cache::Gdn(r) = cache {
                launch!(e,self.ops.zero,(REC / (4 * 128)) as u32,128;r.device_ptr())?;
                if width > 0 {
                    checkpoint.push(self.engine.ctx.alloc(REC * 4)?);
                }
            }
        }
        // The graph binds to resident model buffers. Tape addresses for
        // speculative recording vary per step, so those steps run eagerly.
        let mut graph = self.decode_graph.take();
        let mut run = HybridRun::default();
        let start = Instant::now();
        for (pos, &id) in prompt.iter().enumerate() {
            let last = pos + 1 == prompt.len();
            let next = self.step(
                id,
                pos,
                last,
                false,
                None,
                &mut run,
                self.graph.then_some(&mut graph),
            )?;
            if last {
                history.push(next);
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
                    None,
                    &mut run,
                    self.graph.then_some(&mut graph),
                )?;
                history.push(next);
                continue;
            }
            self.snapshot(&checkpoint, false)?;
            let tape = records
                .as_ref()
                .expect("a proposal has replay storage")
                .device_ptr();
            target.clear();
            for (i, id) in std::iter::once(last)
                .chain(proposal.iter().copied())
                .enumerate()
            {
                target.push(self.step(
                    id,
                    pos + i,
                    true,
                    profile,
                    Some(tape + (i * 48 * RECORD * 4) as u64),
                    &mut run,
                    None,
                )?);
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
        self.decode_graph = graph;
        Ok(run)
    }
}
