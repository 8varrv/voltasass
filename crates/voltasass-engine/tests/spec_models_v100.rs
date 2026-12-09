//! V100 real-model speculative decoding verification and benchmark suite.
//!
//! Covers:
//! 1. `Qwen3-8B-vpack` (FP16 KV + Replay Graph): `none` vs `ngram` vs `suffix` vs `lookahead`
//!    across 3 prompt patterns (code edit, repetition, technical explanation), asserting
//!    100% exact token match against greedy baseline.
//! 2. GGUF models on V100 32GB:
//!    - `Qwen3.8-27B-Uncensored-IQ4_XS.gguf` (`HybridModel` / `qwen35`): `none` vs `ngram`
//!    - `Qwen4-35B-A3B-IQ4_XS.gguf` (`Qwen4Model` / `qwen4exp`): `none` vs `ngram` vs `mtp`
//! 3. CLI `--spec-type suffix|lookahead` JSON output & exact-match smoke test on `Qwen3-0.6B`.

use std::{
    path::Path,
    process::Command,
    sync::Mutex,
    time::Instant,
};
use voltasass_engine::{
    hybrid::HybridModel,
    qwen4::Qwen4Model,
    sampling::Sampler,
    spec_arch::suffix::{
        generate_lookahead, generate_suffix, LookaheadConfig, SuffixDecodingConfig, SuffixTreeCache,
    },
    speculative::{generate_speculative, SpeculativeMethod},
    vpack_cache, DecodeOptions, KvFormat,
};
use voltasass_runtime::CudaDriver;

static GPU_LOCK: Mutex<()> = Mutex::new(());

const PROMPTS: [(&str, &str); 3] = [
    (
        "code_edit",
        "Refactor this Rust struct by adding a `capacity: usize` field and keeping the exact same method style:\n\
struct CacheEntry {\n    key: String,\n    value: Vec<u8>,\n    hits: u64,\n}\n\
impl CacheEntry {\n    pub fn new(key: String, value: Vec<u8>) -> Self {\n        Self { key, value, hits: 0 }\n    }\n    pub fn key(&self) -> &str { &self.key }\n    pub fn value(&self) -> &[u8] { &self.value }\n    pub fn hits(&self) -> u64 { self.hits }\n}\n\nRefactored version:\nstruct CacheEntry {\n",
    ),
    (
        "repetition",
        "Repeat the following sentence exactly three times without changing a single word:\n\
The quick brown fox jumps over the lazy dog near the riverbank.\n\
1. The quick brown fox jumps over the lazy dog near the riverbank.\n\
2. The quick brown fox jumps over the lazy dog near the riverbank.\n\
3.",
    ),
    (
        "explanation",
        "Explain concisely how NVIDIA Volta SM70 Tensor Cores accelerate FP16 matrix multiplication and why warp-level matrix fragments improve arithmetic intensity:",
    ),
];

#[test]
fn v100_qwen3_8b_vpack_spec_matrix() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(r"D:\SASS\models\Qwen3-8B-vpack");
    if !dir.exists() {
        println!("Skipping Qwen3-8B-vpack benchmark (directory not found).");
        return;
    }

    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let tok = vpack_cache::load_tokenizer(dir).unwrap();
    let max_tokens = 64usize;
    let max_prompt_len = PROMPTS
        .iter()
        .map(|(_, text)| tok.encode(text).len())
        .max()
        .unwrap_or(128);
    let capacity = max_prompt_len + max_tokens + 16;

    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let t_load = Instant::now();
    let mut model = vpack_cache::load(dir, capacity, ctx, opts).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();

    println!(
        "\n================================================================================\n\
         [V100 Benchmark] Qwen3-8B-vpack (FP16 KV + Replay Graph) | load={:.2}s | VRAM={:.2} GiB\n\
         ================================================================================",
        load_s,
        model.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let ngram_method = SpeculativeMethod::Ngram {
        min_n: 2,
        max_n: 5,
        draft_tokens: 4,
    };
    let suffix_cfg = SuffixDecodingConfig::default();
    let lookahead_cfg = LookaheadConfig::default();

    for (label, prompt_text) in PROMPTS {
        let prompt = tok.encode(prompt_text);

        let base = generate_speculative(
            &mut model,
            None,
            &prompt,
            max_tokens,
            SpeculativeMethod::None,
            Sampler::default(),
        )
        .unwrap();

        let ngram = generate_speculative(
            &mut model,
            None,
            &prompt,
            max_tokens,
            ngram_method,
            Sampler::default(),
        )
        .unwrap();

        let mut cache = SuffixTreeCache::new(suffix_cfg.max_depth);
        let suffix = generate_suffix(
            &mut model,
            &prompt,
            max_tokens,
            &mut cache,
            &suffix_cfg,
            Sampler::default(),
        )
        .unwrap();

        let lookahead = generate_lookahead(
            &mut model,
            &prompt,
            max_tokens,
            &lookahead_cfg,
            Sampler::default(),
        )
        .unwrap();

        assert_eq!(
            ngram.tokens, base.tokens,
            "Qwen3-8B-vpack ngram token mismatch on prompt '{label}'"
        );
        assert_eq!(
            suffix.tokens, base.tokens,
            "Qwen3-8B-vpack suffix token mismatch on prompt '{label}'"
        );
        assert_eq!(
            lookahead.tokens, base.tokens,
            "Qwen3-8B-vpack lookahead token mismatch on prompt '{label}'"
        );

        let base_tps = base.stats.decode_tok_s;
        println!(
            "\n--- Prompt: {label} (prompt_tok={}, gen_tok={max_tokens}, exact_match=100%) ---",
            prompt.len()
        );
        for (name, res) in [
            ("none     ", &base),
            ("ngram    ", &ngram),
            ("suffix   ", &suffix),
            ("lookahead", &lookahead),
        ] {
            let speedup = if base_tps > 0.0 {
                res.stats.decode_tok_s / base_tps
            } else {
                0.0
            };
            println!(
                "  {name} | {:7.2} tok/s ({:.2}x) | ttft={:6.1}ms | steps={:2} | draft={:3} | acc={:3} | rate={:5.1}% | avg_tok/step={:.2}",
                res.stats.decode_tok_s,
                speedup,
                res.ttft.as_secs_f64() * 1000.0,
                res.stats.verify_steps,
                res.stats.draft_tokens,
                res.stats.accepted_tokens,
                res.stats.acceptance_rate * 100.0,
                res.stats.avg_tokens_per_step,
            );
        }
    }
}

#[test]
fn v100_gguf_qwen38_27b_and_qwen4_35b_bench() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let max_tokens = 48usize;
    let ngram_method = SpeculativeMethod::Ngram {
        min_n: 2,
        max_n: 5,
        draft_tokens: 4,
    };

    // 1. Qwen3.8-27B-Uncensored-IQ4_XS.gguf (architecture: qwen35 -> HybridModel)
    let qwen38_path = Path::new(r"D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf");
    if qwen38_path.exists() {
        let ctx = driver.retain_primary(dev.ordinal).unwrap();
        let t_load = Instant::now();
        let mut model = HybridModel::load(qwen38_path, ctx, 512).unwrap();
        model.set_graph(true);
        let load_s = t_load.elapsed().as_secs_f64();
        let vram_gib = model.resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "\n================================================================================\n\
             [V100 GGUF Benchmark] Qwen3.8-27B-Uncensored-IQ4_XS (qwen35 / HybridModel)\n\
             load={load_s:.2}s | VRAM={vram_gib:.2} GiB (fits 32 GiB V100: {})\n\
             Note: HybridModel does not implement SpeculativeTarget -> suffix/lookahead N/A\n\
             ================================================================================",
            vram_gib < 32.0,
        );

        for (label, prompt_text) in [PROMPTS[0], PROMPTS[1]] {
            let ids = model.tokenizer.encode(prompt_text);
            let base = model
                .generate(&ids, max_tokens, SpeculativeMethod::None, false, false)
                .unwrap();
            let ng = model
                .generate(&ids, max_tokens, ngram_method, false, false)
                .unwrap();
            assert_eq!(
                ng.tokens, base.tokens,
                "Qwen3.8-27B ngram token mismatch on '{label}'"
            );
            let base_tps = (max_tokens - 1) as f64 / base.decode.as_secs_f64();
            let ng_tps = (max_tokens - 1) as f64 / ng.decode.as_secs_f64();
            let acc_rate = if ng.proposed > 0 {
                ng.accepted as f64 / ng.proposed as f64 * 100.0
            } else {
                0.0
            };
            println!(
                "  [{label:10}] none: {:6.2} tok/s (ttft={:6.1}ms) | ngram: {:6.2} tok/s ({:.2}x) | proposed={} accepted={} ({:.1}%) rollbacks={} | exact=100%",
                base_tps,
                base.ttft.as_secs_f64() * 1000.0,
                ng_tps,
                ng_tps / base_tps,
                ng.proposed,
                ng.accepted,
                acc_rate,
                ng.rollbacks,
            );
        }
        drop(model);
    } else {
        println!("Skipping Qwen3.8-27B-Uncensored-IQ4_XS.gguf (not found).");
    }

    // 2. Qwen4-35B-A3B-IQ4_XS.gguf (architecture: qwen4exp -> Qwen4Model)
    let qwen4_path = Path::new(r"D:\SASS\models\Qwen4-35B-A3B-IQ4_XS.gguf");
    if qwen4_path.exists() {
        let ctx = driver.retain_primary(dev.ordinal).unwrap();
        let t_load = Instant::now();
        let mut model = Qwen4Model::load_with_mtp(qwen4_path, ctx, 512, true).unwrap();
        model.set_graph(true);
        let load_s = t_load.elapsed().as_secs_f64();
        let vram_gib = model.resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let host_ple_gib = model.host_ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "\n================================================================================\n\
             [V100 GGUF Benchmark] Qwen4-35B-A3B-IQ4_XS (qwen4exp / Qwen4Model + MTP)\n\
             load={load_s:.2}s | VRAM={vram_gib:.2} GiB | Host PLE={host_ple_gib:.2} GiB (fits 32 GiB V100: {})\n\
             Note: Qwen4Model does not implement SpeculativeTarget -> suffix/lookahead N/A\n\
             ================================================================================",
            vram_gib < 32.0,
        );

        let mtp_method = SpeculativeMethod::Mtp { draft_tokens: 4 };
        for (label, prompt_text) in [PROMPTS[0], PROMPTS[1]] {
            let ids = model.tokenizer.encode(prompt_text);
            let base = model
                .generate_with_spec(&ids, max_tokens, SpeculativeMethod::None)
                .unwrap();
            let ng = model
                .generate_with_spec(&ids, max_tokens, ngram_method)
                .unwrap();
            let mtp = model
                .generate_with_spec(&ids, max_tokens, mtp_method)
                .unwrap();
            assert_eq!(
                ng.tokens, base.tokens,
                "Qwen4-35B-A3B ngram token mismatch on '{label}'"
            );
            assert_eq!(
                mtp.tokens, base.tokens,
                "Qwen4-35B-A3B mtp token mismatch on '{label}'"
            );
            let base_tps = (max_tokens - 1) as f64 / base.decode.as_secs_f64();
            println!(
                "  [{label:10}] none : {:6.2} tok/s (ttft={:6.1}ms) | exact=100%",
                base_tps,
                base.ttft.as_secs_f64() * 1000.0,
            );
            for (name, run) in [("ngram", &ng), ("mtp  ", &mtp)] {
                let tps = (max_tokens - 1) as f64 / run.decode.as_secs_f64();
                let acc_rate = if run.proposed > 0 {
                    run.accepted as f64 / run.proposed as f64 * 100.0
                } else {
                    0.0
                };
                let avg = if run.steps > 0 {
                    (max_tokens - 1) as f64 / run.steps as f64
                } else {
                    0.0
                };
                println!(
                    "  [{label:10}] {name}: {:6.2} tok/s ({:.2}x) | steps={:2} | proposed={:3} accepted={:3} ({:5.1}%) | avg_tok/step={:.2} | exact=100%",
                    tps,
                    tps / base_tps,
                    run.steps,
                    run.proposed,
                    run.accepted,
                    acc_rate,
                    avg,
                );
            }
        }
    } else {
        println!("Skipping Qwen4-35B-A3B-IQ4_XS.gguf (not found).");
    }
}

#[test]
fn v100_cli_suffix_and_lookahead_json_smoke() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    if !model_dir.join("model.safetensors").exists() {
        println!("Skipping CLI smoke test (Qwen3-0.6B not found).");
        return;
    }

    let bin = env!("CARGO_BIN_EXE_voltasass-engine");
    let prompt = PROMPTS[1].1;
    let run_cli = |spec_type: &str| -> (String, String) {
        let out = Command::new(bin)
            .args([
                "--model",
                model_dir.to_str().unwrap(),
                "--kv-format",
                "fp16",
                "--graph",
                "--max-tokens",
                "32",
                "--print-token-ids",
                "--spec-type",
                spec_type,
                "--prompt",
                prompt,
            ])
            .output()
            .expect("failed to execute voltasass-engine CLI");
        assert!(
            out.status.success(),
            "CLI --spec-type {spec_type} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let ids_line = stdout
            .lines()
            .find(|l| l.starts_with("ids=["))
            .expect("missing ids=[...] line")
            .to_string();
        let json_line = stdout
            .lines()
            .rev()
            .find(|l| l.starts_with("{\"gate\":\"E\""))
            .expect("missing JSON telemetry line")
            .to_string();
        (ids_line, json_line)
    };

    let (base_ids, _) = run_cli("none");
    for spec in ["suffix", "lookahead"] {
        let (ids, json) = run_cli(spec);
        assert_eq!(ids, base_ids, "CLI --spec-type {spec} token ID mismatch");
        for field in [
            &format!("\"spec_type\":\"{spec}\""),
            "\"spec_draft_tokens\":",
            "\"spec_accepted_tokens\":",
            "\"spec_verify_steps\":",
            "\"spec_acceptance_rate\":",
            "\"spec_avg_tokens_per_step\":",
        ] {
            assert!(
                json.contains(field),
                "CLI --spec-type {spec} JSON missing {field}: {json}"
            );
        }
        println!("[CLI smoke OK] {spec:9}: {json}");
    }
}

#[test]
fn v100_qwen3_8b_verify_latency() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(r"D:\SASS\models\Qwen3-8B-vpack");
    if !dir.exists() {
        println!("Skipping Qwen3-8B-vpack verify latency test (directory not found).");
        return;
    }
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let tok = vpack_cache::load_tokenizer(dir).unwrap();
    let prompt = tok.encode(PROMPTS[0].1);
    let start_pos = prompt.len();
    let capacity = start_pos + 32;
    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let mut model = vpack_cache::load(dir, capacity, ctx, opts).unwrap();
    let (gen1, _) = model.generate(&prompt, 1).unwrap();
    let first = gen1[0];
    let mut cand = Vec::with_capacity(16);
    let mut cur = first;
    for step in 0..16 {
        cand.push(cur);
        cur = model.forward_greedy(cur, start_pos + step).unwrap();
    }
    model.truncate_kv(start_pos).unwrap();

    // Measure single-token decode latency T_base for reference.
    let mut base_samples = Vec::with_capacity(15);
    for r in 0..18 {
        model.truncate_kv(start_pos).unwrap();
        let t0 = Instant::now();
        let _ = model.forward_greedy(cand[0], start_pos).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= 3 {
            base_samples.push(ms);
        }
    }
    base_samples.sort_by(f64::total_cmp);
    let t_base = base_samples[base_samples.len() / 2];
    println!("\n[Verify Latency] Qwen3-8B-vpack (start_pos={start_pos}, FP16 KV + Graph)");
    println!("  T_base(M=1) = {t_base:.3} ms ({:.2} tok/s)", 1000.0 / t_base);

    for m in [2usize, 4, 5, 8, 16] {
        let batch = &cand[..m];
        // Reference serial greedy tokens for this batch.
        model.truncate_kv(start_pos).unwrap();
        let mut expected = Vec::with_capacity(m);
        for (i, &t) in batch.iter().enumerate() {
            expected.push(model.forward_greedy(t, start_pos + i).unwrap());
        }

        let mut samples = Vec::with_capacity(15);
        for r in 0..18 {
            model.truncate_kv(start_pos).unwrap();
            let t0 = Instant::now();
            let out = model.forward_verify_batch(batch, start_pos).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if r == 0 {
                assert_eq!(
                    out.greedy_tokens, expected,
                    "verify batch M={m} greedy_tokens mismatch"
                );
            }
            if r >= 3 {
                samples.push(ms);
            }
        }
        samples.sort_by(f64::total_cmp);
        let med = samples[samples.len() / 2];
        println!(
            "  T_verify(M={m:2}) = {med:.3} ms ({:.2}x T_base, {:.2} tok/s @ 100% acc)",
            med / t_base,
            (m as f64) * 1000.0 / med
        );
    }
}
