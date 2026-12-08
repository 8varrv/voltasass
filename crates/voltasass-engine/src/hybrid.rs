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
    build_w4a16_qpn_k32_gemv_add_cubin, build_w4a16_qpn_k32_hmma_cubin,
    select_w4a16_qpn_k32_gemv_cubin, GemvLaunchConfig,
};
#[path = "hybrid_ops.rs"]
pub(super) mod ops;
type ResultT<T> = gguf_loader::R<T>;
const STATE: usize = 48 * 128 * 128;
const REC: usize = STATE + 3 * 10240;
const RECORD: usize = 10240 + 48 + 48;
const VERIFY_ROWS: usize = 8;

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
            q: alloc(6144)?,
            lse: alloc(24)?,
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
            self.forward_layers(1, profile, None, t)?;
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
        let e = &self.engine;
        let half = self.s.half.device_ptr();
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
        launch_grid!(e,self.ops.hmma,[w.n.div_ceil(32),m.div_ceil(8),1],256;half,w.data.device_ptr(),dst,m,w.n,w.pk,w.code_bytes)
    }

    fn forward_layers(&self, m: u32, profile: bool, tape: Option<u64>, t: &mut HybridRun) -> R<()> {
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
        for (layer, cache) in self.weights.layers.iter().zip(&self.state) {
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
            let mut inputs = std::iter::once(last).chain(proposal.iter().copied());
            for offset in (0..=proposal.len()).step_by(VERIFY_ROWS) {
                let m = VERIFY_ROWS.min(proposal.len() + 1 - offset);
                for (i, id) in inputs.by_ref().take(m).enumerate() {
                    let embedding = row(&self.weights.embedding[id / 1024], id % 1024, H);
                    launch!(e,self.ops.embed,(H/512) as u32,128;embedding,row(&self.s.x,i,H),row(&self.s.position,i,2),(pos + offset + i) as u32)?;
                }
                self.forward_layers(
                    m as u32,
                    profile,
                    Some(tape + (offset * 48 * RECORD * 4) as u64),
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
                e.stream.synchronize()?;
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
        self.decode_graph = graph;
        Ok(run)
    }
}
