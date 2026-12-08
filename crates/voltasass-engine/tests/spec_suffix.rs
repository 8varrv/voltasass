#[path = "../src/spec_arch/suffix.rs"]
mod suffix;

use std::path::Path;
use suffix::{
    generate_lookahead, generate_suffix, LookaheadConfig, LookaheadPool, SuffixDecodingConfig,
    SuffixTreeCache,
};
use voltasass_engine::{
    sampling::Sampler,
    speculative::{generate_speculative, SpeculativeMethod, SpeculativeTarget},
    tokenizer::Tokenizer,
    DecodeOptions, KvFormat, QwenConfig, VerifyBatchOutput,
};
use voltasass_runtime::{CudaDriver, RuntimeError};

/// Deterministic mock `SpeculativeTarget` that strictly tracks committed KV tokens
/// and verifies causal consistency on every `verify_rows` and `settle_rows` call.
struct MockTarget {
    vocab: usize,
    kv_tokens: Vec<usize>,
    /// Deterministic logits generator given the full prefix ending at the current token.
    logits_fn: Box<dyn Fn(&[usize], usize) -> Vec<f32>>,
}

impl MockTarget {
    fn new(vocab: usize, logits_fn: impl Fn(&[usize], usize) -> Vec<f32> + 'static) -> Self {
        Self {
            vocab,
            kv_tokens: Vec::new(),
            logits_fn: Box::new(logits_fn),
        }
    }

    /// Serial greedy baseline generation using the exact same logits function.
    fn baseline_greedy(&self, prompt: &[usize], max_tokens: usize) -> Vec<usize> {
        let mut seq = prompt.to_vec();
        let mut out = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let logits = (self.logits_fn)(&seq, self.vocab);
            let next = voltasass_engine::greedy_next_token(&logits).unwrap();
            out.push(next);
            seq.push(next);
        }
        out
    }
}

impl SpeculativeTarget for MockTarget {
    fn vocabulary_size(&self) -> usize {
        self.vocab
    }

    fn verify_rows(
        &mut self,
        tokens: &[usize],
        start: usize,
        logits: bool,
        _hidden: bool,
        out: &mut VerifyBatchOutput,
    ) -> Result<(), RuntimeError> {
        if tokens.is_empty() || start > self.kv_tokens.len() {
            return Err(RuntimeError::InvalidArg("invalid mock verify_rows start"));
        }
        self.kv_tokens.truncate(start);
        out.greedy_tokens.clear();
        out.hidden_states.clear();
        if logits {
            out.logits.get_or_insert_with(Vec::new).clear();
        } else {
            out.logits = None;
        }
        for &tok in tokens {
            if tok >= self.vocab {
                return Err(RuntimeError::InvalidArg("mock token out of range"));
            }
            self.kv_tokens.push(tok);
            let row = (self.logits_fn)(&self.kv_tokens, self.vocab);
            let best = voltasass_engine::greedy_next_token(&row).unwrap();
            out.greedy_tokens.push(best);
            if let Some(buf) = out.logits.as_mut() {
                buf.extend_from_slice(&row);
            }
        }
        Ok(())
    }

    fn settle_rows(
        &mut self,
        start: usize,
        keep: usize,
        total: usize,
    ) -> Result<(), RuntimeError> {
        if keep > total || start + keep > self.kv_tokens.len() {
            return Err(RuntimeError::InvalidArg("invalid mock settle_rows"));
        }
        self.kv_tokens.truncate(start + keep);
        Ok(())
    }
}

#[test]
fn suffix_tree_multiturn_longest_match_and_adaptive_len() {
    let mut cache = SuffixTreeCache::new(16);
    assert_eq!(cache.max_depth(), 16);

    // Turn 1: agent code block
    let turn1 = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
    cache.insert_sequence(&turn1);
    cache.reset_stream();

    // Turn 2: overlapping prefix [10, 20, 30, 40, 50] with repeated suffix + branch
    let turn2 = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 99, 10, 20, 31];
    cache.insert_sequence(&turn2);
    assert!(cache.node_count() > 1);
    assert_eq!(cache.indexed_tokens(), turn1.len() + turn2.len());

    // Strong, long match: [10, 20, 30, 40, 50] -> deterministic continuation [60, 70, 80, 90]
    let strong_ctx = [1, 2, 10, 20, 30, 40, 50];
    let m_strong = cache
        .longest_match(&strong_ctx, 2)
        .expect("expected strong suffix match");
    assert_eq!(m_strong.match_len, 5);
    assert_eq!(m_strong.node_count, 2);
    assert_eq!(m_strong.top_child_count, 2);
    assert!((m_strong.confidence - 1.0).abs() < 1e-9);

    // Weaker, shorter match with branch: [10, 20] appeared 3 times -> 30 (x2) and 31 (x1)
    let weak_ctx = [7, 8, 10, 20];
    let m_weak = cache
        .longest_match(&weak_ctx, 2)
        .expect("expected branched suffix match");
    assert_eq!(m_weak.match_len, 2);
    assert_eq!(m_weak.node_count, 3);
    assert_eq!(m_weak.top_child_count, 2);
    assert!((m_weak.confidence - (2.0 / 3.0)).abs() < 1e-9);

    let cfg = SuffixDecodingConfig {
        max_depth: 16,
        min_match_len: 2,
        min_draft: 1,
        max_draft: 12,
        alpha: 1.5,
        min_confidence: 0.4,
        max_tree_nodes: 24,
    };

    let d_strong = cfg.adaptive_draft_len(m_strong.match_len, m_strong.confidence);
    let d_weak = cfg.adaptive_draft_len(m_weak.match_len, m_weak.confidence);
    assert_eq!(d_strong, 8); // round(1.5 * 5 * 1.0) = 8
    assert_eq!(d_weak, 2); // round(1.5 * 2 * 0.6667) = 2
    assert!(d_strong > d_weak);
    // Below confidence threshold or min_match_len -> 0 (skip wasteful verification)
    assert_eq!(cfg.adaptive_draft_len(5, 0.2), 0);
    assert_eq!(cfg.adaptive_draft_len(1, 1.0), 0);

    // Online streaming append_token / append_tokens preserves exact counts
    cache.append_tokens(&[32, 33]);
    let after_stream = cache.longest_match(&[10, 20, 31], 2).unwrap();
    assert_eq!(after_stream.match_len, 3);
    assert_eq!(after_stream.confidence, 1.0);
}

#[test]
fn suffix_tree_propose_chain_and_tree() {
    let mut cache = SuffixTreeCache::new(16);
    // Pattern [1, 2] -> [3, 4, 5] (3x) and [1, 2] -> [6, 7] (1x)
    for _ in 0..3 {
        cache.insert_sequence(&[1, 2, 3, 4, 5]);
        cache.reset_stream();
    }
    cache.insert_sequence(&[1, 2, 6, 7]);
    cache.reset_stream();

    let cfg = SuffixDecodingConfig {
        max_depth: 16,
        min_match_len: 2,
        min_draft: 1,
        max_draft: 4,
        alpha: 2.0,
        min_confidence: 0.3,
        max_tree_nodes: 10,
    };

    // Frequency-first chain should pick the 3x path [3, 4, 5].
    let chain = cache.propose_chain(&[99, 1, 2], &cfg);
    assert_eq!(chain, vec![3, 4, 5]);

    // Probability-weighted draft tree should contain both branches with 0.75 vs 0.25 root probs.
    let tree = cache.propose_tree(&[99, 1, 2], &cfg);
    assert!(!tree.is_empty());
    assert!(tree.len() >= 4);
    assert_eq!(tree.match_len, 2);
    assert!((tree.confidence - 0.75).abs() < 1e-9);
    assert_eq!(tree.target_draft_len, 3);
    assert_eq!(tree.best_chain(), vec![3, 4, 5]);

    let paths = tree.candidate_paths(4);
    assert!(paths.len() >= 2);
    assert_eq!(paths[0], vec![3, 4, 5]);
    assert!(paths.contains(&vec![6, 7]));
}

#[test]
fn mock_target_suffix_greedy_and_stochastic_lossless() {
    // Periodic target: next token follows a repeating 6-token motif [1, 2, 3, 4, 5, 6].
    let vocab = 16usize;
    let make_target = || {
        MockTarget::new(vocab, |prefix, v| {
            let last = *prefix.last().unwrap_or(&0);
            let next = if (1..=6).contains(&last) {
                (last % 6) + 1
            } else {
                1
            };
            let mut logits = vec![-2.0f32; v];
            logits[next] = 4.0;
            logits[(next + 1) % v] = 2.0;
            logits
        })
    };

    let prompt = vec![0, 1, 2, 3, 4, 5, 6, 1, 2, 3];
    let max_tokens = 30;
    let mut target = make_target();
    let baseline = target.baseline_greedy(&prompt, max_tokens);

    let mut cache = SuffixTreeCache::new(16);
    let cfg = SuffixDecodingConfig::default();
    let greedy_out = generate_suffix(
        &mut target,
        &prompt,
        max_tokens,
        &mut cache,
        &cfg,
        Sampler::default(),
    )
    .unwrap();

    assert_eq!(greedy_out.tokens, baseline);
    assert!(greedy_out.stats.accepted_tokens > 10);
    assert!(greedy_out.stats.avg_tokens_per_step > 2.0);
    assert_eq!(greedy_out.stats.generated_tokens, max_tokens);

    // Stochastic lossless distribution test: constant target distribution over 4 tokens.
    let target_logits = vec![2.0f32, 1.0, 0.0, -1.0];
    let temp_sampler = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
    };
    let expected_probs = temp_sampler.probabilities(&target_logits).unwrap();

    let mut counts = [0usize; 4];
    let trials = 400;
    let tokens_per_trial = 8;
    for t in 0..trials {
        let tl = target_logits.clone();
        let mut stoch_target = MockTarget::new(4, move |_prefix, _v| tl.clone());
        let mut scache = SuffixTreeCache::new(8);
        let s = Sampler {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 1000 + t as u64,
        };
        let out = generate_suffix(
            &mut stoch_target,
            &[0, 1, 0, 1],
            tokens_per_trial,
            &mut scache,
            &cfg,
            s,
        )
        .unwrap();
        assert_eq!(out.tokens.len(), tokens_per_trial);
        for &tok in &out.tokens {
            counts[tok] += 1;
        }
    }
    let total = (trials * tokens_per_trial) as f64;
    for (tok, &exp_p) in expected_probs.iter().enumerate() {
        let emp_p = counts[tok] as f64 / total;
        assert!(
            (emp_p - exp_p).abs() < 0.035,
            "stochastic SuffixDecoding distribution drift for token {tok}: emp={emp_p:.4}, exp={exp_p:.4}"
        );
    }
}

#[test]
fn lookahead_pool_accumulation_and_mock_lossless() {
    let cfg = LookaheadConfig {
        window_size: 4,
        ngram_size: 4,
        guess_set_size: 2,
        max_pool_entries_per_key: 4,
    };
    let mut pool = LookaheadPool::new(cfg.clone());

    // Observe repeated sequence -> (N-1)=3-gram key [10, 11, 12] -> [13, 14, 15]
    pool.observe_sequence(&[10, 11, 12, 13, 14, 15]);
    pool.observe_sequence(&[10, 11, 12, 13, 14, 15]);
    pool.observe_sequence(&[10, 11, 12, 20, 21, 22]);
    pool.observe_sequence(&[10, 11, 12, 30, 31, 32]);
    assert!(pool.key_count() > 0);
    assert!(pool.total_ngrams_recorded() >= 4);

    // Guess set size G=2 returns top-2 ranked by frequency then recency.
    let cands = pool.query_candidates(&[1, 10, 11, 12]);
    assert_eq!(cands.len(), 2);
    assert_eq!(cands[0], vec![13, 14, 15]);
    assert_eq!(cands[1], vec![30, 31, 32]);

    // Jacobi vertical trajectory accumulation across N=4 steps.
    pool.observe_jacobi_step(&[100, 200, 300, 400]);
    pool.observe_jacobi_step(&[101, 201, 301, 401]);
    pool.observe_jacobi_step(&[102, 202, 302, 402]);
    pool.observe_jacobi_step(&[103, 203, 303, 403]);
    let jacobi_cands = pool.query_candidates(&[100, 101, 102]);
    assert_eq!(jacobi_cands, vec![vec![103]]);

    // End-to-end Lookahead Decoding on MockTarget (Greedy + Stochastic).
    let vocab = 16usize;
    let mut target = MockTarget::new(vocab, |prefix, v| {
        let last = *prefix.last().unwrap_or(&0);
        let next = if (1..=5).contains(&last) {
            (last % 5) + 1
        } else {
            1
        };
        let mut logits = vec![-2.0f32; v];
        logits[next] = 5.0;
        logits[(next + 1) % v] = 1.0;
        logits
    });

    let prompt = vec![1, 2, 3, 4, 5, 1, 2, 3];
    let max_tokens = 25;
    let baseline = target.baseline_greedy(&prompt, max_tokens);
    let la_out = generate_lookahead(&mut target, &prompt, max_tokens, &cfg, Sampler::default())
        .unwrap();

    assert_eq!(la_out.tokens, baseline);
    assert!(la_out.stats.accepted_tokens > 8);
    assert!(la_out.stats.avg_tokens_per_step > 1.5);

    let stoch = generate_lookahead(
        &mut target,
        &prompt,
        12,
        &cfg,
        Sampler {
            temperature: 0.7,
            top_k: 8,
            top_p: 0.95,
            seed: 2026,
        },
    )
    .unwrap();
    assert_eq!(stoch.tokens.len(), 12);
    assert!(stoch.tokens.iter().all(|&t| t < vocab));
}

#[test]
fn v100_qwen3_06b_suffix_decoding_exact_match_and_bench() {
    let dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    if !dir.join("model.safetensors").exists() {
        println!("Skipping real Qwen3-0.6B SuffixDecoding V100 benchmark (model not found).");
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

    let cfg_model = QwenConfig::from_json(dir.join("config.json"), capacity).unwrap();
    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let mut model = voltasass_engine::load_model_with_options(dir, cfg_model, ctx, opts).unwrap();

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

    // SuffixDecoding (adaptive suffix tree, zero extra VRAM).
    let mut cache = SuffixTreeCache::new(32);
    let suffix_cfg = SuffixDecodingConfig::default();
    let suffix_out = generate_suffix(
        &mut model,
        &prompt,
        max_tokens,
        &mut cache,
        &suffix_cfg,
        Sampler::default(),
    )
    .unwrap();

    // Lookahead Decoding (Jacobi N-gram pool, zero extra VRAM).
    let lookahead_cfg = LookaheadConfig::default();
    let lookahead_out = generate_lookahead(
        &mut model,
        &prompt,
        max_tokens,
        &lookahead_cfg,
        Sampler::default(),
    )
    .unwrap();

    let suffix_speedup = if base.stats.decode_tok_s > 0.0 {
        suffix_out.stats.decode_tok_s / base.stats.decode_tok_s
    } else {
        0.0
    };
    let lookahead_speedup = if base.stats.decode_tok_s > 0.0 {
        lookahead_out.stats.decode_tok_s / base.stats.decode_tok_s
    } else {
        0.0
    };

    println!(
        "\n[V100 SuffixDecoding & Lookahead Benchmark — Qwen3-0.6B FP16 KV]\n  Baseline  : {:.2} tok/s\n  Suffix    : {:.2} tok/s (speedup {:.2}x) | steps={}, draft={}, accepted={}, accept_rate={:.1}%, avg_tok/step={:.2}\n  Lookahead : {:.2} tok/s (speedup {:.2}x) | steps={}, draft={}, accepted={}, accept_rate={:.1}%, avg_tok/step={:.2}\n  Output    : {}",
        base.stats.decode_tok_s,
        suffix_out.stats.decode_tok_s,
        suffix_speedup,
        suffix_out.stats.verify_steps,
        suffix_out.stats.draft_tokens,
        suffix_out.stats.accepted_tokens,
        suffix_out.stats.acceptance_rate * 100.0,
        suffix_out.stats.avg_tokens_per_step,
        lookahead_out.stats.decode_tok_s,
        lookahead_speedup,
        lookahead_out.stats.verify_steps,
        lookahead_out.stats.draft_tokens,
        lookahead_out.stats.accepted_tokens,
        lookahead_out.stats.acceptance_rate * 100.0,
        lookahead_out.stats.avg_tokens_per_step,
        tok.decode(&suffix_out.tokens).unwrap(),
    );

    assert_eq!(
        suffix_out.tokens, base.tokens,
        "SuffixDecoding must match baseline greedy tokens 100% identically on Qwen3-0.6B"
    );
    assert!(
        suffix_out.stats.accepted_tokens > 0,
        "expected SuffixDecoding to accept draft tokens on repetitive prompt"
    );
    assert_eq!(
        lookahead_out.tokens, base.tokens,
        "Lookahead Decoding must match baseline greedy tokens 100% identically on Qwen3-0.6B"
    );
    assert!(
        lookahead_out.stats.accepted_tokens > 0,
        "expected Lookahead Decoding to accept draft tokens on repetitive prompt"
    );
}
