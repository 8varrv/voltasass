use std::{collections::BTreeMap, path::Path};
use voltasass_engine::{
    fixture::signal,
    mtp::{forward_mtp_reference, MtpReferenceWeights},
    ref_layer::ReferenceCache,
    safetensors::{write_safetensors, TensorData},
    sampling::Sampler,
    tokenizer::Tokenizer,
    *,
};
use voltasass_pack::{quantize_paired_gate_up, quantize_q4s_qpn, Vpack};
use voltasass_runtime::CudaDriver;
use voltasass_verify::error_report;

const CFG_D128: ModelConfig = ModelConfig {
    hidden_size: 512,
    intermediate_size: 1024,
    num_q_heads: 4,
    num_kv_heads: 2,
    head_dim: 128,
    rms_eps: 1e-6,
    rope_theta: 10000.0,
};

struct SyntheticBuilder {
    tensors: BTreeMap<String, TensorData>,
    seed: u64,
}

impl SyntheticBuilder {
    fn new(seed: u64) -> Self {
        Self {
            tensors: BTreeMap::new(),
            seed,
        }
    }
    fn raw(&mut self, name: String, shape: Vec<usize>, factor: f32, bias: f32) -> Vec<f32> {
        self.seed += 1;
        let mut x = signal(shape.iter().product(), self.seed);
        for v in &mut x {
            *v = *v * factor + bias;
        }
        self.tensors.insert(name, TensorData::f32(shape, &x));
        x
    }
    fn projection(&mut self, name: String, n: usize, k: usize) -> Vpack {
        quantize_q4s_qpn(
            &self.raw(name, vec![n, k], 1.0 / (k as f32).sqrt(), 0.0),
            n,
            k,
            128,
        )
        .unwrap()
    }
    fn add_layer(&mut self, prefix: &str, c: ModelConfig) -> PackedLayerWeights {
        let name = |s: &str| format!("{prefix}.{s}.weight");
        let (h, i, q, kv) = (c.hidden_size, c.intermediate_size, c.q_width(), c.kv_width());
        let mut qkv = Vec::new();
        for (s, n) in [("q", q), ("k", kv), ("v", kv)] {
            qkv.extend(self.raw(
                name(&format!("self_attn.{s}_proj")),
                vec![n, h],
                1.0 / (h as f32).sqrt(),
                0.0,
            ));
        }
        let q_norm = Some(self.raw(name("self_attn.q_norm"), vec![c.head_dim], 0.2, 1.0));
        let k_norm = Some(self.raw(name("self_attn.k_norm"), vec![c.head_dim], 0.2, 1.0));
        PackedLayerWeights {
            qkv_bias: None,
            qkv_proj: quantize_q4s_qpn(&qkv, q + 2 * kv, h, 128).unwrap(),
            o_proj: self.projection(name("self_attn.o_proj"), h, q),
            gate_up: quantize_paired_gate_up(
                &self.raw(
                    name("mlp.gate_proj"),
                    vec![i, h],
                    1.0 / (h as f32).sqrt(),
                    0.0,
                ),
                &self.raw(name("mlp.up_proj"), vec![i, h], 1.0 / (h as f32).sqrt(), 0.0),
                i,
                h,
                128,
            )
            .unwrap(),
            q_norm,
            k_norm,
            down_proj: self.projection(name("mlp.down_proj"), h, i),
            input_ln: self.raw(name("input_layernorm"), vec![h], 0.25, 1.0),
            post_attn_ln: self.raw(name("post_attention_layernorm"), vec![h], 0.25, 1.0),
        }
    }
    fn add_mtp_layer(&mut self, prefix: &str, c: ModelConfig) -> MtpReferenceWeights {
        let h = c.hidden_size;
        let enorm = self.raw(format!("{prefix}.enorm.weight"), vec![h], 0.25, 1.0);
        let hnorm = self.raw(format!("{prefix}.hnorm.weight"), vec![h], 0.25, 1.0);
        let eh_proj = self.projection(format!("{prefix}.eh_proj.weight"), h, 2 * h);
        let shared_head_norm = self.raw(
            format!("{prefix}.shared_head.norm.weight"),
            vec![h],
            0.25,
            1.0,
        );
        let layer = self.add_layer(prefix, c);
        MtpReferenceWeights {
            enorm,
            hnorm,
            eh_proj,
            layer,
            shared_head_norm,
        }
    }
}

/// 1. Verify `forward_verify_batch` + `truncate_kv` match sequential `forward_token`
/// across FP32, Paged FP16, and Paged INT8 KV caches.
#[test]
fn verify_batch_matches_serial_fp32_and_paged_fp16() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let vocab = 256usize;
    let cfg = QwenConfig {
        model_type: model::ModelType::Qwen3,
        rope_scaling: None,
        sliding_window: None,
        eos_token_ids: vec![2],
        layer: CFG_D128,
        num_layers: 2,
        vocab_size: vocab,
        max_seq_len: 32,
        tie_word_embeddings: false,
        num_nextn_predict_layers: 0,
    };

    let mut b = SyntheticBuilder::new(501);
    b.raw(
        "model.embed_tokens.weight".into(),
        vec![vocab, CFG_D128.hidden_size],
        1.0,
        0.0,
    );
    b.raw(
        "model.norm.weight".into(),
        vec![CFG_D128.hidden_size],
        0.25,
        1.0,
    );
    b.projection("lm_head.weight".into(), vocab, CFG_D128.hidden_size);
    b.add_layer("model.layers.0", CFG_D128);
    b.add_layer("model.layers.1", CFG_D128);

    let path = std::env::temp_dir().join(format!(
        "voltasass-verify-batch-{}.safetensors",
        std::process::id()
    ));
    write_safetensors(&path, &b.tensors).unwrap();

    let prefix_tokens = [11usize, 27, 45, 9];
    let batch_tokens = [63usize, 14, 102, 77, 5];
    let alt_tokens = [19usize, 88, 33];

    for kv_format in [KvFormat::Fp32, KvFormat::Fp16, KvFormat::Int8] {
        let opts = DecodeOptions {
            kv_format,
            graph: false,
        };
        let mut serial = load_model_with_options(&path, cfg.clone(), ctx.clone(), opts).unwrap();
        let mut batched = load_model_with_options(&path, cfg.clone(), ctx.clone(), opts).unwrap();

        // Advance both models through the same prefix.
        for (pos, &tok) in prefix_tokens.iter().enumerate() {
            let _ = serial.forward_token(tok, pos).unwrap();
            let _ = batched.forward_token(tok, pos).unwrap();
        }
        assert_eq!(batched.kv_prefix(), prefix_tokens.len());

        // Compare `forward_verify_batch_with_logits` vs sequential `forward_token`.
        let vout = batched
            .forward_verify_batch_with_logits(&batch_tokens, prefix_tokens.len())
            .unwrap();
        let v_logits = vout.logits.as_ref().unwrap();
        assert_eq!(batched.kv_prefix(), prefix_tokens.len() + batch_tokens.len());

        for (i, &tok) in batch_tokens.iter().enumerate() {
            let s_logits = serial.forward_token(tok, prefix_tokens.len() + i).unwrap();
            let s_greedy = greedy_next_token(&s_logits).unwrap();
            let b_slice = &v_logits[i * vocab..(i + 1) * vocab];
            let rep = error_report(
                &s_logits.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                &b_slice.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            );
            println!(
                "{kv_format:?} verify_batch pos={}: l2_rel={:.3e}, max_abs={:.3e}, greedy={} vs {}",
                prefix_tokens.len() + i,
                rep.l2_rel,
                rep.max_abs,
                vout.greedy_tokens[i],
                s_greedy
            );
            assert_eq!(rep.non_finite_count, 0);
            let tol = if kv_format == KvFormat::Int8 { 2e-3 } else { 5e-4 };
            assert!(
                rep.l2_rel < tol,
                "{kv_format:?} verify_batch l2_rel too high: {}",
                rep.l2_rel
            );
            assert_eq!(vout.greedy_tokens[i], s_greedy);
        }

        // Test O(1) `truncate_kv` rollback to `prefix_tokens.len() + 1` and verify new branch.
        let rollback_pos = prefix_tokens.len() + 1;
        serial.truncate_kv(rollback_pos).unwrap();
        batched.truncate_kv(rollback_pos).unwrap();
        assert_eq!(batched.kv_prefix(), rollback_pos);

        let vout2 = batched
            .forward_verify_batch_with_logits(&alt_tokens, rollback_pos)
            .unwrap();
        let v_logits2 = vout2.logits.as_ref().unwrap();
        let tol = if kv_format == KvFormat::Int8 { 2e-3 } else { 5e-4 };
        for (i, &tok) in alt_tokens.iter().enumerate() {
            let s_logits = serial.forward_token(tok, rollback_pos + i).unwrap();
            let rep = error_report(
                &s_logits.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                &v_logits2[i * vocab..(i + 1) * vocab]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(rep.non_finite_count, 0);
            assert!(rep.l2_rel < tol);
            assert_eq!(vout2.greedy_tokens[i], greedy_next_token(&s_logits).unwrap());
        }
    }

    let _ = std::fs::remove_file(path);
}

/// 2. Verify synthetic MTP module (both DeepSeek-V3 `model.layers.{N+k}.*` and
/// `mtp.layers.{k}.*` formats) against FP64 CPU reference on V100, and verify
/// MTP speculative decoding + KV rollback matches serial decode 100% identically.
#[test]
fn synthetic_mtp_fp64_and_lossless_speculative() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let vocab = 256usize;
    let cfg = QwenConfig {
        model_type: model::ModelType::Qwen3,
        rope_scaling: None,
        sliding_window: None,
        eos_token_ids: vec![2],
        layer: CFG_D128,
        num_layers: 2,
        vocab_size: vocab,
        max_seq_len: 32,
        tie_word_embeddings: false,
        num_nextn_predict_layers: 1,
    };

    for (tag, mtp_prefix) in [("deepseek_v3", "model.layers.2"), ("qwen_mtp", "mtp.layers.0")] {
        let mut b = SyntheticBuilder::new(911);
        let embeddings = b.raw(
            "model.embed_tokens.weight".into(),
            vec![vocab, CFG_D128.hidden_size],
            1.0,
            0.0,
        );
        b.raw(
            "model.norm.weight".into(),
            vec![CFG_D128.hidden_size],
            0.25,
            1.0,
        );
        let head_vpack = b.projection("lm_head.weight".into(), vocab, CFG_D128.hidden_size);
        b.add_layer("model.layers.0", CFG_D128);
        b.add_layer("model.layers.1", CFG_D128);
        let mtp_ref = b.add_mtp_layer(mtp_prefix, CFG_D128);

        let path = std::env::temp_dir().join(format!(
            "voltasass-mtp-{tag}-{}.safetensors",
            std::process::id()
        ));
        write_safetensors(&path, &b.tensors).unwrap();

        let mut model =
            load_model_from_safetensors(&path, cfg.clone(), ctx.clone()).unwrap();
        assert_eq!(model.num_mtp_layers(), 1);

        // 2a. FP64 CPU reference check across 3 consecutive MTP positions.
        let mut ref_cache = ReferenceCache::default();
        let mut prev_h_f32 = signal(CFG_D128.hidden_size, 777);
        let mut prev_h_f64: Vec<f64> = prev_h_f32.iter().map(|&v| f64::from(v)).collect();
        for (pos, &tok) in [15usize, 42, 7].iter().enumerate() {
            let (gpu_h, gpu_logits) = model.mtp_step_probe(0, &prev_h_f32, tok, pos).unwrap();
            let (ref_h, ref_logits) = forward_mtp_reference(
                CFG_D128,
                &mtp_ref,
                &mut ref_cache,
                &embeddings,
                &head_vpack,
                &prev_h_f64,
                tok,
                pos,
            );
            let rh = error_report(
                &ref_h,
                &gpu_h.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            );
            let rl = error_report(
                &ref_logits,
                &gpu_logits.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            );
            println!(
                "MTP [{tag}] FP64 check pos={pos}: hidden l2_rel={:.3e}, logits l2_rel={:.3e}",
                rh.l2_rel, rl.l2_rel
            );
            assert_eq!(rh.non_finite_count, 0);
            assert_eq!(rl.non_finite_count, 0);
            assert!(rh.l2_rel < 5e-4, "MTP hidden l2_rel={}", rh.l2_rel);
            assert!(rl.l2_rel < 5e-4, "MTP logits l2_rel={}", rl.l2_rel);
            prev_h_f32 = gpu_h;
            prev_h_f64 = ref_h;
        }

        // 2b. End-to-end MTP speculative decoding vs baseline serial greedy decode.
        model.truncate_kv(0).unwrap();
        let prompt = [17usize, 31, 23, 57];
        let max_tokens = 12;

        let mut baseline_model =
            load_model_from_safetensors(&path, cfg.clone(), ctx.clone()).unwrap();
        let (baseline_tokens, _) = baseline_model.generate(&prompt, max_tokens).unwrap();

        let spec_out = generate_speculative(
            &mut model,
            None,
            &prompt,
            max_tokens,
            SpeculativeMethod::Mtp { draft_tokens: 3 },
            Sampler::default(),
        )
        .unwrap();

        println!(
            "MTP [{tag}] greedy speculative: steps={}, draft={}, accepted={}, accept_rate={:.2}%, avg_tok/step={:.2}",
            spec_out.stats.verify_steps,
            spec_out.stats.draft_tokens,
            spec_out.stats.accepted_tokens,
            spec_out.stats.acceptance_rate * 100.0,
            spec_out.stats.avg_tokens_per_step,
        );
        assert_eq!(
            spec_out.tokens, baseline_tokens,
            "MTP [{tag}] speculative tokens must match serial greedy decode 100% exactly"
        );

        // 2c. Stochastic rejection sampling (Leviathan et al., temperature > 0).
        model.truncate_kv(0).unwrap();
        let stoch_out = generate_speculative(
            &mut model,
            None,
            &prompt,
            8,
            SpeculativeMethod::Mtp { draft_tokens: 2 },
            Sampler {
                temperature: 0.8,
                top_k: 32,
                top_p: 0.9,
                seed: 2026,
            },
        )
        .unwrap();
        assert_eq!(stoch_out.tokens.len(), 8);
        assert!(stoch_out.tokens.iter().all(|&t| t < vocab));

        let _ = std::fs::remove_file(path);
    }
}

/// 3. N-gram Prompt Lookup Decoding: verify 100% exact token-for-token match
/// and measure speedup on a repetitive / copy prompt with real Qwen3-0.6B on V100.
#[test]
fn ngram_prompt_lookup_exact_match_and_speedup() {
    let dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    if !dir.join("model.safetensors").exists() {
        println!("Skipping real Qwen3-0.6B N-gram benchmark (model not found).");
        return;
    }
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let tok = Tokenizer::load(dir.join("tokenizer.json")).unwrap();
    let prompt_text = "Repeat the following sentence exactly three times without changing a single word:\nThe quick brown fox jumps over the lazy dog near the riverbank.\n1. The quick brown fox jumps over the lazy dog near the riverbank.\n2. The quick brown fox jumps over the lazy dog near the riverbank.\n3.";
    let prompt = tok.encode(prompt_text);
    let max_tokens = 48;
    let capacity = prompt.len() + max_tokens;

    let cfg = QwenConfig::from_json(dir.join("config.json"), capacity).unwrap();
    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let mut model = load_model_with_options(dir, cfg, ctx, opts).unwrap();

    // Baseline greedy decode.
    let base = generate_speculative(
        &mut model,
        None,
        &prompt,
        max_tokens,
        SpeculativeMethod::None,
        Sampler::default(),
    )
    .unwrap();

    // N-gram Prompt Lookup Decoding.
    let spec = generate_speculative(
        &mut model,
        None,
        &prompt,
        max_tokens,
        SpeculativeMethod::Ngram {
            min_n: 2,
            max_n: 5,
            draft_tokens: 5,
        },
        Sampler::default(),
    )
    .unwrap();

    let speedup = if base.stats.decode_tok_s > 0.0 {
        spec.stats.decode_tok_s / base.stats.decode_tok_s
    } else {
        0.0
    };
    println!(
        "\n[V100 N-gram Benchmark — Qwen3-0.6B FP16 KV]\n  Baseline : {:.2} tok/s\n  N-gram   : {:.2} tok/s (speedup {:.2}x)\n  Stats    : draft={}, accepted={}, accept_rate={:.1}%, avg_tok/step={:.2}\n  Output   : {}",
        base.stats.decode_tok_s,
        spec.stats.decode_tok_s,
        speedup,
        spec.stats.draft_tokens,
        spec.stats.accepted_tokens,
        spec.stats.acceptance_rate * 100.0,
        spec.stats.avg_tokens_per_step,
        tok.decode(&spec.tokens).unwrap(),
    );

    assert_eq!(
        spec.tokens, base.tokens,
        "N-gram Prompt Lookup Decoding must match baseline greedy tokens 100% identically"
    );
    assert!(
        spec.stats.accepted_tokens > 0,
        "expected N-gram prompt lookup to accept at least some tokens on repetitive prompt"
    );
}

/// 4. Real V100 Draft-Model Speculative Decoding: Qwen3-0.6B (draft) -> Qwen3-8B-vpack (target).
#[test]
fn draft_model_speculative_qwen3_v100() {
    let draft_dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    let target_dir = Path::new(r"D:\SASS\models\Qwen3-8B-vpack");
    if !draft_dir.join("model.safetensors").exists() || !target_dir.join("manifest.sha256").exists()
    {
        println!("Skipping real Qwen3-0.6B -> Qwen3-8B-vpack draft speculative test (models not found).");
        return;
    }
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let tok = vpack_cache::load_tokenizer(target_dir).unwrap();
    let prompt_text = "Write a concise Python function to compute the Fibonacci sequence using dynamic programming:\n```python\ndef fibonacci(n: int) -> int:\n";
    let prompt = tok.encode(prompt_text);
    let max_tokens = 32;
    let capacity = prompt.len() + max_tokens;

    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let mut target = vpack_cache::load(target_dir, capacity, ctx.clone(), opts).unwrap();
    let draft_cfg = QwenConfig::from_json(draft_dir.join("config.json"), capacity).unwrap();
    let mut draft = load_model_with_options(draft_dir, draft_cfg, ctx, opts).unwrap();

    // Baseline Qwen3-8B greedy decode.
    let base = generate_speculative(
        &mut target,
        None,
        &prompt,
        max_tokens,
        SpeculativeMethod::None,
        Sampler::default(),
    )
    .unwrap();

    // Draft-Model speculative decode (Qwen3-0.6B -> Qwen3-8B).
    let spec = generate_speculative(
        &mut target,
        Some(&mut draft),
        &prompt,
        max_tokens,
        SpeculativeMethod::DraftModel { draft_tokens: 4 },
        Sampler::default(),
    )
    .unwrap();

    let speedup = if base.stats.decode_tok_s > 0.0 {
        spec.stats.decode_tok_s / base.stats.decode_tok_s
    } else {
        0.0
    };
    println!(
        "\n[V100 Draft-Model Benchmark — Qwen3-0.6B -> Qwen3-8B-vpack FP16 KV]\n  Baseline : {:.2} tok/s\n  DraftSpec: {:.2} tok/s (speedup {:.2}x)\n  Stats    : steps={}, draft={}, accepted={}, accept_rate={:.1}%, avg_tok/step={:.2}\n  Output   : {}",
        base.stats.decode_tok_s,
        spec.stats.decode_tok_s,
        speedup,
        spec.stats.verify_steps,
        spec.stats.draft_tokens,
        spec.stats.accepted_tokens,
        spec.stats.acceptance_rate * 100.0,
        spec.stats.avg_tokens_per_step,
        tok.decode(&spec.tokens).unwrap(),
    );

    assert_eq!(
        spec.tokens, base.tokens,
        "Draft-Model speculative decoding must match baseline Qwen3-8B greedy tokens 100% identically"
    );
}
