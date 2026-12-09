use std::{path::Path, time::Instant};
use voltasass_engine::{
    context_shift::{
        apply_rope_split_half, ContextShiftPolicy, ContextShiftRunner, CTX_HEAD_DIM_D256,
        CTX_ROTARY_DIM_64,
    },
    gdn_chunked::{
        GdnChunkConfig, GdnChunkedPrefillBuffers, GdnChunkedRunner, GDN_CHUNK_SIZE, GDN_HEAD_DIM,
    },
    generate::{GenerateOptions, GenerateParams, GenerationEvent, StopReason},
    hybrid::HybridModel,
    qwen4::Qwen4Model,
    sampling::Sampler,
    SpeculativeMethod,
};
use voltasass_runtime::{CudaContext, CudaDriver, DeviceBuffer, DeviceScalar};
use voltasass_verify::error_report;

const HYBRID_MODEL_PATH: &str = r"D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf";
const QWEN4_MODEL_PATH: &str = r"D:\SASS\models\Qwen4-35B-A3B-IQ4_XS.gguf";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn signed(&mut self) -> f32 {
        2.0 * ((self.next() >> 8) as f32 / 16777216.0) - 1.0
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 8) as f32 / 16777216.0)
    }
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(data)).expect("alloc");
    buf.copy_from(data).expect("copy_from");
    buf
}

/// CPU FP32 reference for modulo-head (`kh = h % hk`) GDN recurrence.
#[allow(clippy::too_many_arguments)]
fn cpu_gdn_mod_ref(
    cfg: GdnChunkConfig,
    seq_len: usize,
    qkv_packed: &[f32],
    gates_packed: &[f32],
    qkv_stride: usize,
    gates_stride: usize,
    interleaved_gates: bool,
    state: &mut [f32],
) -> Vec<f32> {
    let hk = cfg.num_k_heads;
    let hv = cfg.num_v_heads;
    let d = GDN_HEAD_DIM;
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * hv * d];

    for t in 0..seq_len {
        let qkv_row = &qkv_packed[t * qkv_stride..];
        let gate_row = &gates_packed[t * gates_stride..];
        for h in 0..hv {
            let kh = h % hk;
            let q_vec = &qkv_row[kh * d..(kh + 1) * d];
            let k_vec = &qkv_row[(hk + kh) * d..(hk + kh + 1) * d];
            let v_vec = &qkv_row[(2 * hk + h) * d..(2 * hk + h + 1) * d];
            let (alpha, beta) = if interleaved_gates {
                (gate_row[2 * h], gate_row[2 * h + 1])
            } else {
                (gate_row[h], gate_row[hv + h])
            };
            let st = &mut state[h * d * d..(h + 1) * d * d];
            let o_vec = &mut out[(t * hv + h) * d..(t * hv + h + 1) * d];
            for vr in 0..d {
                let row = &mut st[vr * d..(vr + 1) * d];
                let mut pred = 0.0f32;
                for i in 0..d {
                    row[i] *= alpha;
                    pred += row[i] * k_vec[i];
                }
                let delta = beta * (v_vec[vr] - pred);
                let mut acc = 0.0f32;
                for i in 0..d {
                    row[i] += delta * k_vec[i];
                    acc += row[i] * q_vec[i];
                }
                o_vec[vr] = acc * inv_sqrt_d;
            }
        }
    }
    out
}

#[test]
fn gdn_packed_auto_mod_head_v100() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let runner = GdnChunkedRunner::new(&ctx).expect("build GdnChunkedRunner");

    // Verify both HybridModel (Hk=16, Hv=48, interleaved gates) and Qwen4Model (Hk=16, Hv=32, split gates)
    // across short (<32), exact-chunk (32), remainder (77 = 2*32 + 13), and multi-chunk (128).
    let cases = [
        ("Hybrid(Hk=16,Hv=48)", GdnChunkConfig::qwen35_27b(), 16480usize, 96usize, true),
        ("Qwen4(Hk=16,Hv=32)", GdnChunkConfig::qwen4_35b(), 12288usize, 64usize, false),
    ];

    for (label, cfg, qkv_stride, gates_stride, interleaved) in cases {
        let bufs = GdnChunkedPrefillBuffers::new(&ctx, cfg, 128).expect("alloc GdnChunkedPrefillBuffers");
        for &seq_len in &[13usize, 32, 77, 128] {
            let mut rng = Rng(4200 + seq_len as u64 + cfg.num_v_heads as u64);
            let mut qkv = vec![0.0f32; seq_len * qkv_stride];
            let mut gates = vec![0.0f32; seq_len * gates_stride];
            let d = GDN_HEAD_DIM;
            for t in 0..seq_len {
                let qr = &mut qkv[t * qkv_stride..];
                for kh in 0..cfg.num_k_heads {
                    let (mut nq, mut nk) = (0.0f32, 0.0f32);
                    for i in 0..d {
                        let qv = rng.signed();
                        let kv = rng.signed();
                        qr[kh * d + i] = qv;
                        qr[(cfg.num_k_heads + kh) * d + i] = kv;
                        nq += qv * qv;
                        nk += kv * kv;
                    }
                    let iq = 1.0 / (nq + 1e-6).sqrt();
                    let ik = 1.0 / (nk + 1e-6).sqrt();
                    for i in 0..d {
                        qr[kh * d + i] *= iq;
                        qr[(cfg.num_k_heads + kh) * d + i] *= ik;
                    }
                }
                for h in 0..cfg.num_v_heads {
                    for i in 0..d {
                        qr[(2 * cfg.num_k_heads + h) * d + i] = rng.signed() * 0.5;
                    }
                    let g = rng.uniform(-0.15, -0.005);
                    let alpha = g.exp();
                    let beta = rng.uniform(0.05, 0.6);
                    let gr = &mut gates[t * gates_stride..];
                    if interleaved {
                        gr[2 * h] = alpha;
                        gr[2 * h + 1] = beta;
                    } else {
                        gr[h] = alpha;
                        gr[cfg.num_v_heads + h] = beta;
                    }
                }
            }
            let state0: Vec<f32> = (0..cfg.num_v_heads * d * d)
                .map(|_| rng.signed() * 0.05)
                .collect();

            let mut cpu_state = state0.clone();
            let cpu_out = cpu_gdn_mod_ref(
                cfg,
                seq_len,
                &qkv,
                &gates,
                qkv_stride,
                gates_stride,
                interleaved,
                &mut cpu_state,
            );

            let d_qkv = upload(&ctx, &qkv);
            let d_gates = upload(&ctx, &gates);
            let d_state = upload(&ctx, &state0);
            let d_out = ctx.alloc(seq_len * cfg.num_v_heads * d * 4).expect("alloc out");
            ctx.synchronize().unwrap();

            runner
                .launch_packed_auto_raw(
                    &stream,
                    cfg,
                    seq_len,
                    d_qkv.device_ptr(),
                    d_gates.device_ptr(),
                    qkv_stride as u32,
                    gates_stride as u32,
                    interleaved,
                    &bufs,
                    d_state.device_ptr(),
                    d_out.device_ptr(),
                )
                .expect("launch_packed_auto_raw");
            stream.synchronize().unwrap();

            let mut gpu_out = vec![0.0f32; cpu_out.len()];
            let mut gpu_state = vec![0.0f32; state0.len()];
            d_out.copy_to(&mut gpu_out).unwrap();
            d_state.copy_to(&mut gpu_state).unwrap();

            let to_f64 = |s: &[f32]| s.iter().copied().map(f64::from).collect::<Vec<_>>();
            let rep_out = error_report(&to_f64(&cpu_out), &to_f64(&gpu_out));
            let rep_st = error_report(&to_f64(&cpu_state), &to_f64(&gpu_state));
            println!(
                "{label} L={seq_len:3} (chunks={}, rem={}): out_l2={:.3e} st_l2={:.3e}",
                seq_len / GDN_CHUNK_SIZE,
                seq_len % GDN_CHUNK_SIZE,
                rep_out.l2_rel,
                rep_st.l2_rel
            );
            assert_eq!(rep_out.non_finite_count, 0);
            assert_eq!(rep_st.non_finite_count, 0);
            assert!(rep_out.l2_rel < 5e-5, "{label} L={seq_len} out mismatch: {rep_out:?}");
            assert!(rep_st.l2_rel < 5e-5, "{label} L={seq_len} state mismatch: {rep_st:?}");
        }
    }
}

#[test]
fn context_shift_d256_rot64_v100() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let shifter = ContextShiftRunner::new(&ctx).expect("ContextShiftRunner::new");

    let hkv = 4usize;
    let capacity = 96usize;
    let seq_len = 96usize;
    let policy = ContextShiftPolicy::hybrid_default(4); // n_keep=4, auto 50% discard (46), rope_base=1e7
    let mut rng = Rng(20261209);

    let k_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM_D256)
        .map(|_| rng.signed() * 0.5)
        .collect();
    let v_raw: Vec<f32> = (0..seq_len * hkv * CTX_HEAD_DIM_D256)
        .map(|_| rng.signed() * 0.5)
        .collect();

    // Populate [hkv, capacity, 256] with partial RoPE on first 64 dims
    let mut k_hm = vec![0.0f32; hkv * capacity * CTX_HEAD_DIM_D256];
    let mut v_hm = vec![0.0f32; hkv * capacity * CTX_HEAD_DIM_D256];
    for pos in 0..seq_len {
        for h in 0..hkv {
            let s = (pos * hkv + h) * CTX_HEAD_DIM_D256;
            let d = (h * capacity + pos) * CTX_HEAD_DIM_D256;
            k_hm[d..d + CTX_HEAD_DIM_D256].copy_from_slice(&k_raw[s..s + CTX_HEAD_DIM_D256]);
            apply_rope_split_half(
                &mut k_hm[d..d + CTX_ROTARY_DIM_64],
                pos as i32,
                policy.rope_base,
            );
            v_hm[d..d + CTX_HEAD_DIM_D256].copy_from_slice(&v_raw[s..s + CTX_HEAD_DIM_D256]);
        }
    }

    let dk = upload(&ctx, &k_hm);
    let dv = upload(&ctx, &v_hm);
    ctx.synchronize().unwrap();

    // No shift when seq_len < capacity
    assert!(shifter
        .maybe_shift_f32_head_major_d256_rot64(
            &ctx,
            &stream,
            capacity - 1,
            capacity,
            &policy,
            &[(&dk, &dv)],
            hkv,
        )
        .unwrap()
        .is_none());

    // Auto shift when seq_len >= capacity
    let plan = shifter
        .maybe_shift_f32_head_major_d256_rot64(
            &ctx,
            &stream,
            seq_len,
            capacity,
            &policy,
            &[(&dk, &dv)],
            hkv,
        )
        .unwrap()
        .expect("expected context shift at capacity");
    assert_eq!(plan.n_keep, 4);
    assert_eq!(plan.n_discard, 46);
    assert_eq!(plan.new_seq_len, 50);

    let mut gpu_k = vec![0.0f32; k_hm.len()];
    let mut gpu_v = vec![0.0f32; v_hm.len()];
    dk.copy_to(&mut gpu_k).unwrap();
    dv.copy_to(&mut gpu_v).unwrap();

    // Compare surviving [0..new_seq_len] against fresh prefill of [0..n_keep, n_keep+n_discard..seq_len]
    let mut expected_k = Vec::with_capacity(hkv * plan.new_seq_len * CTX_HEAD_DIM_D256);
    let mut actual_k = Vec::with_capacity(hkv * plan.new_seq_len * CTX_HEAD_DIM_D256);
    let mut expected_v = Vec::with_capacity(hkv * plan.new_seq_len * CTX_HEAD_DIM_D256);
    let mut actual_v = Vec::with_capacity(hkv * plan.new_seq_len * CTX_HEAD_DIM_D256);
    let mut kept_indices: Vec<usize> = (0..plan.n_keep).collect();
    kept_indices.extend(plan.n_keep + plan.n_discard..seq_len);

    for h in 0..hkv {
        for (new_pos, &orig_tok) in kept_indices.iter().enumerate() {
            let s = (orig_tok * hkv + h) * CTX_HEAD_DIM_D256;
            let d = (h * capacity + new_pos) * CTX_HEAD_DIM_D256;
            let mut kv = k_raw[s..s + CTX_HEAD_DIM_D256].to_vec();
            apply_rope_split_half(&mut kv[..CTX_ROTARY_DIM_64], new_pos as i32, policy.rope_base);
            expected_k.extend(kv.iter().copied().map(f64::from));
            actual_k.extend(gpu_k[d..d + CTX_HEAD_DIM_D256].iter().copied().map(f64::from));
            expected_v.extend(v_raw[s..s + CTX_HEAD_DIM_D256].iter().copied().map(f64::from));
            actual_v.extend(gpu_v[d..d + CTX_HEAD_DIM_D256].iter().copied().map(f64::from));
        }
    }

    let rep_k = error_report(&expected_k, &actual_k);
    let rep_v = error_report(&expected_v, &actual_v);
    println!(
        "V100 D256-rot64 ContextShift (seq={seq_len}->{}, keep={}, discard={}): K l2_rel={:.3e} V l2_rel={:.3e}",
        plan.new_seq_len, plan.n_keep, plan.n_discard, rep_k.l2_rel, rep_v.l2_rel
    );
    assert_eq!(rep_k.non_finite_count, 0);
    assert_eq!(rep_v.non_finite_count, 0);
    assert!(rep_k.l2_rel < 2e-6, "D256-rot64 K mismatch: {rep_k:?}");
    assert!(rep_v.l2_rel < 1e-7, "D256-rot64 V mismatch: {rep_v:?}");
}

#[test]
fn hybrid_model_prod_chunked_gdn_and_context_shift_v100() {
    let model_path = Path::new(HYBRID_MODEL_PATH);
    if !model_path.exists() {
        println!("SKIP: Hybrid model not found at {}", model_path.display());
        return;
    }

    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");

    let capacity = 160usize;
    let mut model = HybridModel::load(model_path, ctx, capacity).expect("load HybridModel");
    model.set_graph(true);
    assert!(model.chunked_gdn_enabled());

    // Build deterministic prompts of lengths 12 (<32), 77 (2*32 + 13), and 128 (4*32)
    let base_text = "Explain how Tesla V100 SM70 warp-level matrix multiply-accumulate and chunkwise parallel Gated DeltaNet recurrence accelerate long-context autoregressive language model prefill without losing numerical precision. ";
    let base_tokens = model.tokenizer.encode(&base_text.repeat(6));
    assert!(base_tokens.len() >= 128);

    // (a) Short prompt (<32), remainder prompt (77), and exact-chunk prompt (128):
    // compare sequential (chunked_gdn=false) vs chunked (chunked_gdn=true)
    for &prompt_len in &[12usize, 77, 128] {
        let prompt = &base_tokens[..prompt_len];
        let gen_len = 8usize;

        model.set_chunked_gdn(false);
        let seq_run = model
            .generate(prompt, gen_len, SpeculativeMethod::None, false, false)
            .expect("Hybrid seq generate");

        model.set_chunked_gdn(true);
        let chk_run = model
            .generate(prompt, gen_len, SpeculativeMethod::None, false, false)
            .expect("Hybrid chunked generate");

        let seq_ms = seq_run.ttft.as_secs_f64() * 1e3;
        let chk_ms = chk_run.ttft.as_secs_f64() * 1e3;
        let speedup = seq_ms / chk_ms.max(1e-6);
        println!(
            "HybridModel L={prompt_len:3}: seq_ttft={seq_ms:7.2} ms | chunk_ttft={chk_ms:7.2} ms | speedup={speedup:5.2}x | tokens_match={}",
            seq_run.tokens == chk_run.tokens
        );
        assert_eq!(
            seq_run.tokens, chk_run.tokens,
            "HybridModel L={prompt_len} token mismatch: seq={:?} vs chk={:?}",
            seq_run.tokens, chk_run.tokens
        );
    }

    // (b) Context Shifting continuous inference beyond capacity (prompt=140 + gen=40 = 180 > capacity=160)
    model.set_chunked_gdn(true);
    let long_prompt = &base_tokens[..140];
    let policy = ContextShiftPolicy::hybrid_default(4);
    let (shift_run, shifts) = model
        .generate_with_context_shift(long_prompt, 40, policy)
        .expect("HybridModel generate_with_context_shift");
    assert_eq!(shift_run.tokens.len(), 40);
    assert!(
        !shifts.is_empty(),
        "expected at least one automatic Context Shift when prompt(140)+gen(40) > capacity(160)"
    );
    assert_eq!(shifts[0].n_keep, 4);
    assert!(shifts[0].new_seq_len < capacity);
    assert!(shift_run.tokens.iter().all(|&t| t < model.vocab_size()));
    let text = model.tokenizer.decode(&shift_run.tokens).unwrap_or_default();
    println!(
        "HybridModel ContextShift continuous inference: shifts={} ({:?}), generated 40 tokens, sample={:?}",
        shifts.len(),
        shifts[0],
        text.chars().take(80).collect::<String>()
    );
}

#[test]
fn qwen4_model_prod_chunked_gdn_and_streaming_sampling_v100() {
    let model_path = Path::new(QWEN4_MODEL_PATH);
    if !model_path.exists() {
        println!("SKIP: Qwen4 model not found at {}", model_path.display());
        return;
    }

    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");

    let capacity = 256usize;
    let mut model = Qwen4Model::load(model_path, ctx, capacity).expect("load Qwen4Model");
    model.set_graph(true);
    assert!(model.chunked_gdn_enabled());

    let base_text = "Describe how hybrid Gated DeltaNet and grouped-query attention layers work together with Mixture-of-Experts routing to achieve high throughput on Tesla V100 GPUs. ";
    let base_tokens = model.tokenizer.encode(&base_text.repeat(6));
    assert!(base_tokens.len() >= 128);

    // (a) Chunked GDN Prefill vs Sequential Prefill across L=12 (<32), L=77 (rem=13), L=128 (4 chunks)
    for &prompt_len in &[12usize, 77, 128] {
        let prompt = &base_tokens[..prompt_len];
        let gen_len = 8usize;

        model.set_chunked_gdn(false);
        let seq_run = model.generate(prompt, gen_len).expect("Qwen4 seq generate");

        model.set_chunked_gdn(true);
        let chk_run = model.generate(prompt, gen_len).expect("Qwen4 chunked generate");

        let seq_ms = seq_run.ttft.as_secs_f64() * 1e3;
        let chk_ms = chk_run.ttft.as_secs_f64() * 1e3;
        let speedup = seq_ms / chk_ms.max(1e-6);
        println!(
            "Qwen4Model L={prompt_len:3}: seq_ttft={seq_ms:7.2} ms | chunk_ttft={chk_ms:7.2} ms | speedup={speedup:5.2}x | tokens_match={}",
            seq_run.tokens == chk_run.tokens
        );
        assert_eq!(
            seq_run.tokens, chk_run.tokens,
            "Qwen4Model L={prompt_len} token mismatch: seq={:?} vs chk={:?}",
            seq_run.tokens, chk_run.tokens
        );
    }

    // (b) True per-token streaming + Greedy 100% identity + non-greedy sampling + cancellation
    let stream_prompt = &base_tokens[..40];
    let greedy_ref = model.generate(stream_prompt, 12).expect("Qwen4 greedy ref");

    let tok_clone =
        voltasass_engine::hybrid::load_gguf_tokenizer(model_path).expect("load Qwen4 tokenizer");
    let greedy_params = GenerateParams {
        sampler: Sampler {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        },
        repetition_penalty: 1.0,
        max_tokens: 12,
        eos_token_ids: vec![],
        stop_sequences: vec![],
    };
    let mut greedy_chunks = Vec::new();
    let t0 = Instant::now();
    let greedy_stream = model
        .generate_stream(
            &tok_clone,
            stream_prompt,
            &greedy_params,
            GenerateOptions::default(),
            |ev| {
                if let GenerationEvent::Content(s) = ev {
                    greedy_chunks.push(s.to_owned());
                }
                true
            },
        )
        .expect("Qwen4 greedy stream");
    let greedy_ms = t0.elapsed().as_secs_f64() * 1e3;
    // If EOS did not stop early, greedy stream tokens must match greedy_ref prefix 100%
    assert_eq!(
        greedy_stream.tokens.as_slice(),
        &greedy_ref.tokens[..greedy_stream.tokens.len()],
        "Qwen4 generate_stream(temp=0) must match Qwen4::generate 100%"
    );
    assert!(
        greedy_chunks.len() >= 2,
        "expected per-token streaming callbacks, got {}",
        greedy_chunks.len()
    );

    // Cancellation mid-stream (stop after 3 callbacks)
    let mut cancel_seen = 0usize;
    let cancel_res = model
        .generate_stream(
            &tok_clone,
            stream_prompt,
            &greedy_params,
            GenerateOptions::default(),
            |ev| {
                if matches!(ev, GenerationEvent::Content(_)) {
                    cancel_seen += 1;
                    return cancel_seen < 3;
                }
                true
            },
        )
        .expect("Qwen4 cancel stream");
    assert_eq!(cancel_res.reason, StopReason::Cancelled);
    assert!(cancel_res.tokens.len() <= 4);

    // Non-greedy sampling: deterministic seed repeatability + seed diversity
    let sampled_params_a = GenerateParams {
        sampler: Sampler {
            temperature: 0.9,
            top_k: 40,
            top_p: 0.95,
            seed: 2026,
        },
        repetition_penalty: 1.1,
        max_tokens: 12,
        eos_token_ids: vec![],
        stop_sequences: vec![],
    };
    let mut sampled_params_b = sampled_params_a.clone();
    sampled_params_b.sampler.seed = 99991;

    let mut text_a1 = String::new();
    let res_a1 = model
        .generate_stream(
            &tok_clone,
            stream_prompt,
            &sampled_params_a,
            GenerateOptions::default(),
            |ev| {
                if let GenerationEvent::Content(s) = ev {
                    text_a1.push_str(s);
                }
                true
            },
        )
        .expect("Qwen4 sampled a1");

    let res_a2 = model
        .generate_stream(
            &tok_clone,
            stream_prompt,
            &sampled_params_a,
            GenerateOptions::default(),
            |_| true,
        )
        .expect("Qwen4 sampled a2");
    assert_eq!(
        res_a1.tokens, res_a2.tokens,
        "identical seed must reproduce identical sampled tokens"
    );

    let mut text_b = String::new();
    let res_b = model
        .generate_stream(
            &tok_clone,
            stream_prompt,
            &sampled_params_b,
            GenerateOptions::default(),
            |ev| {
                if let GenerationEvent::Content(s) = ev {
                    text_b.push_str(s);
                }
                true
            },
        )
        .expect("Qwen4 sampled b");

    println!(
        "Qwen4Model streaming+sampling: greedy_match=true (chunks={}, {greedy_ms:.1} ms), cancel={:?}, seed_repeat=true, seed_a!=seed_b={}",
        greedy_chunks.len(),
        cancel_res.reason,
        res_a1.tokens != res_b.tokens
    );
    assert_ne!(
        res_a1.tokens, res_b.tokens,
        "different high-temp seeds should produce different sampled tokens"
    );
    assert!(!text_a1.is_empty() && !text_b.is_empty());
}
