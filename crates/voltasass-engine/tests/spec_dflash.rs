#[path = "../src/spec_arch/dflash.rs"]
mod dflash;

use dflash::{
    generate_dflash, select_coherent_path, DFlashConfig, DFlashDrafter, DFlashVariant,
};
use voltasass_engine::{
    sampling::Sampler,
    speculative::SpeculativeTarget,
    VerifyBatchOutput,
};
use voltasass_runtime::RuntimeError;

fn base_config(variant: DFlashVariant) -> DFlashConfig {
    DFlashConfig {
        variant,
        block_size: 8,
        mask_token_id: 31,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 2,
        head_dim: 8,
        vocab_size: 32,
        target_layer_ids: vec![0, 2, 4],
        rms_norm_eps: 1e-6,
        share_lm_head: true,
        max_context_window: 64,
        local_conv_kernel: 3,
        candidate_top_k: 4,
        coherence_weight: 0.4,
    }
}

/// Deterministic mock `SpeculativeTarget` supporting:
/// - Exact-match mode (oracle echoes a provided fixed sequence or scripted next tokens)
/// - Deterministic sequence rule mode (partial / zero rejections)
/// - Stationary distribution mode (stochastic lossless distribution check)
struct MockTarget {
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    /// Committed token history tracked via `settle_rows` to verify exact KV rollback.
    committed: Vec<usize>,
    /// Temporary tokens from the latest `verify_rows` call awaiting `settle_rows`.
    pending: Vec<usize>,
    mode: MockMode,
}

enum MockMode {
    /// Target next token at position `abs_pos` is `next_fn(abs_pos, token)`.
    DeterministicRule {
        /// Sharpness of logits around the greedy winner.
        peak_logit: f32,
        rule: fn(usize, usize, usize) -> usize,
    },
    /// Target always returns the exact token predicted by an oracle sequence (full acceptance test).
    OracleSequence {
        sequence: Vec<usize>,
    },
    /// Position-independent fixed logits for stochastic lossless distribution verification.
    StationaryLogits {
        logits: Vec<f32>,
    },
}

impl MockTarget {
    fn new_rule(
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        peak_logit: f32,
        rule: fn(usize, usize, usize) -> usize,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            num_layers,
            committed: Vec::new(),
            pending: Vec::new(),
            mode: MockMode::DeterministicRule { peak_logit, rule },
        }
    }

    fn new_oracle(
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        sequence: Vec<usize>,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            num_layers,
            committed: Vec::new(),
            pending: Vec::new(),
            mode: MockMode::OracleSequence { sequence },
        }
    }

    fn new_stationary(
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        logits: Vec<f32>,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            num_layers,
            committed: Vec::new(),
            pending: Vec::new(),
            mode: MockMode::StationaryLogits { logits },
        }
    }

    fn logits_for(&self, abs_pos: usize, tok: usize) -> Vec<f32> {
        let v = self.vocab_size;
        match &self.mode {
            MockMode::DeterministicRule { peak_logit, rule } => {
                let winner = rule(abs_pos, tok, v);
                let mut row = vec![-1.0f32; v];
                for (i, slot) in row.iter_mut().enumerate() {
                    *slot = -0.25 * (((i + abs_pos + tok) % 5) as f32);
                }
                row[winner] = *peak_logit;
                row
            }
            MockMode::OracleSequence { sequence } => {
                let winner = sequence.get(abs_pos).copied().unwrap_or(0) % v;
                let mut row = vec![-6.0f32; v];
                row[winner] = 6.0;
                row
            }
            MockMode::StationaryLogits { logits } => logits.clone(),
        }
    }

    fn synth_hidden_row(&self, abs_pos: usize, tok: usize) -> Vec<f32> {
        let stride = self.num_layers * self.hidden_size;
        let mut row = Vec::with_capacity(stride);
        for i in 0..stride {
            let phase = ((abs_pos * 13 + tok * 7 + i * 3) as f32) * 0.17;
            row.push(phase.sin() * 0.5);
        }
        row
    }
}

impl SpeculativeTarget for MockTarget {
    fn vocabulary_size(&self) -> usize {
        self.vocab_size
    }

    fn verify_rows(
        &mut self,
        tokens: &[usize],
        start: usize,
        logits: bool,
        hidden: bool,
        out: &mut VerifyBatchOutput,
    ) -> Result<(), RuntimeError> {
        if start != self.committed.len() {
            return Err(RuntimeError::InvalidArg(
                "mock target start position does not match committed KV length",
            ));
        }
        self.pending = tokens.to_vec();
        out.greedy_tokens.clear();
        out.hidden_states.clear();
        let mut all_logits = if logits {
            Some(Vec::with_capacity(tokens.len() * self.vocab_size))
        } else {
            None
        };

        for (offset, &tok) in tokens.iter().enumerate() {
            let abs_pos = start + offset;
            let row_logits = self.logits_for(abs_pos, tok);
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (id, &val) in row_logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = id;
                }
            }
            out.greedy_tokens.push(best_id);
            if let Some(buf) = all_logits.as_mut() {
                buf.extend_from_slice(&row_logits);
            }
            if hidden {
                out.hidden_states
                    .extend_from_slice(&self.synth_hidden_row(abs_pos, tok));
            }
        }
        out.logits = all_logits;
        Ok(())
    }

    fn settle_rows(
        &mut self,
        start: usize,
        keep: usize,
        total: usize,
    ) -> Result<(), RuntimeError> {
        if start != self.committed.len() || keep > total || total != self.pending.len() {
            return Err(RuntimeError::InvalidArg("invalid settle_rows arguments"));
        }
        self.committed.extend_from_slice(&self.pending[..keep]);
        self.pending.clear();
        Ok(())
    }
}

/// Pure 1-token-at-a-time target greedy baseline for lossless equivalence checks.
fn baseline_greedy(target: &mut MockTarget, prompt: &[usize], max_tokens: usize) -> Vec<usize> {
    let mut vout = VerifyBatchOutput::default();
    target
        .verify_rows(prompt, 0, false, false, &mut vout)
        .unwrap();
    target.settle_rows(0, prompt.len(), prompt.len()).unwrap();
    let mut out = vec![*vout.greedy_tokens.last().unwrap()];
    let mut pos = prompt.len();
    while out.len() < max_tokens {
        let last = *out.last().unwrap();
        target
            .verify_rows(&[last], pos, false, false, &mut vout)
            .unwrap();
        target.settle_rows(pos, 1, 1).unwrap();
        out.push(vout.greedy_tokens[0]);
        pos += 1;
    }
    out
}

#[test]
fn config_validation_and_weight_names() {
    let v1 = base_config(DFlashVariant::V1);
    assert!(v1.validate().is_ok());
    let v1_names = v1.expected_weight_names();
    assert!(v1_names.contains(&"embed_tokens.weight".to_string()));
    assert!(v1_names.contains(&"fc.weight".to_string()));
    assert!(v1_names.contains(&"hidden_norm.weight".to_string()));
    assert!(!v1_names.iter().any(|n| n.contains("local_conv")));
    assert!(!v1_names.contains(&"lm_head.weight".to_string()));

    let mut v2 = base_config(DFlashVariant::V2);
    v2.share_lm_head = false;
    assert!(v2.validate().is_ok());
    let v2_names = v2.expected_weight_names();
    let v2_drafter = DFlashDrafter::new_synthetic(v2.clone(), 7).unwrap();
    assert_eq!(v2_drafter.expected_weight_names(), v2_names);
    assert!(v2_names.contains(&"layers.0.local_conv.norm.weight".to_string()));
    assert!(v2_names.contains(&"layers.0.local_conv.conv1d.weight".to_string()));
    assert!(v2_names.contains(&"layers.0.local_conv.conv1d.bias".to_string()));
    assert!(v2_names.contains(&"lm_head.weight".to_string()));

    let mut bad = v1.clone();
    bad.block_size = 1;
    assert!(bad.validate().is_err());

    let mut bad_mask = v1.clone();
    bad_mask.mask_token_id = bad_mask.vocab_size;
    assert!(bad_mask.validate().is_err());

    let mut bad_layers = v1;
    bad_layers.target_layer_ids.clear();
    assert!(bad_layers.validate().is_err());
}

#[test]
fn synthetic_drafter_determinism_and_finite_outputs() {
    for variant in [DFlashVariant::V1, DFlashVariant::V2] {
        let cfg = base_config(variant);
        let d1 = DFlashDrafter::new_synthetic(cfg.clone(), 42).unwrap();
        let d2 = DFlashDrafter::new_synthetic(cfg.clone(), 42).unwrap();
        let d3 = DFlashDrafter::new_synthetic(cfg.clone(), 99).unwrap();

        let ctx_len = 5;
        let stride = cfg.target_layer_ids.len() * cfg.hidden_size;
        let ctx: Vec<f32> = (0..ctx_len * stride)
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();

        let out1 = d1.forward_block(3, &ctx).unwrap();
        let out2 = d2.forward_block(3, &ctx).unwrap();
        let out3 = d3.forward_block(3, &ctx).unwrap();

        assert_eq!(out1.logits.len(), cfg.draft_len() * cfg.vocab_size);
        assert_eq!(out1.block_hidden.len(), cfg.block_size * cfg.hidden_size);
        assert!(out1.logits.iter().all(|v| v.is_finite()));
        assert!(out1.block_hidden.iter().all(|v| v.is_finite()));
        assert_eq!(out1.logits, out2.logits);
        assert_ne!(out1.logits, out3.logits);
    }
}

#[test]
fn dflash_v1_vs_v2_depthwise_conv_changes_block_representations() {
    let cfg_v2 = base_config(DFlashVariant::V2);
    let drafter_v2 = DFlashDrafter::new_synthetic(cfg_v2.clone(), 1234).unwrap();

    // Clone V2 weights and strip `local_conv` to isolate the exact effect of DFlash 2's depthwise 1D conv.
    let mut cfg_v1 = cfg_v2.clone();
    cfg_v1.variant = DFlashVariant::V1;
    let mut drafter_v1 = DFlashDrafter::new_synthetic(cfg_v1, 1234).unwrap();
    drafter_v1.embed_tokens = drafter_v2.embed_tokens.clone();
    drafter_v1.fc = drafter_v2.fc.clone();
    drafter_v1.hidden_norm = drafter_v2.hidden_norm.clone();
    drafter_v1.norm = drafter_v2.norm.clone();
    drafter_v1.lm_head = drafter_v2.lm_head.clone();
    for (l1, l2) in drafter_v1.layers.iter_mut().zip(drafter_v2.layers.iter()) {
        l1.input_layernorm = l2.input_layernorm.clone();
        l1.q_proj = l2.q_proj.clone();
        l1.k_proj = l2.k_proj.clone();
        l1.v_proj = l2.v_proj.clone();
        l1.o_proj = l2.o_proj.clone();
        l1.q_norm = l2.q_norm.clone();
        l1.k_norm = l2.k_norm.clone();
        l1.post_attention_layernorm = l2.post_attention_layernorm.clone();
        l1.gate_proj = l2.gate_proj.clone();
        l1.up_proj = l2.up_proj.clone();
        l1.down_proj = l2.down_proj.clone();
        l1.local_conv = None;
    }

    let stride = cfg_v2.target_layer_ids.len() * cfg_v2.hidden_size;
    let ctx: Vec<f32> = (0..4 * stride)
        .map(|i| ((i as f32) * 0.21).cos() * 0.5)
        .collect();

    let out_v1 = drafter_v1.forward_block(7, &ctx).unwrap();
    let out_v2 = drafter_v2.forward_block(7, &ctx).unwrap();

    assert!(out_v1.logits.iter().all(|v| v.is_finite()));
    assert!(out_v2.logits.iter().all(|v| v.is_finite()));

    let max_diff = out_v1
        .logits
        .iter()
        .zip(out_v2.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "DFlash 2 local depthwise 1D conv should alter block logits (max_diff={max_diff})"
    );
}

#[test]
fn dflash2_select_coherent_path_viterbi_and_repetition_penalty() {
    // 4 tokens in 2D embedding space:
    // token 0 (anchor): [1, 0]
    // token 1:          [0.95, 0.31]  (coherent with 0 and 2)
    // token 2:          [0.85, 0.52]  (coherent with 1)
    // token 3:          [-1, 0]       (anti-aligned with 0, 1, 2)
    let vocab_size = 4;
    let hidden_size = 2;
    let embed_tokens = vec![
        1.0, 0.0,
        0.95, 0.31,
        0.85, 0.52,
        -1.0, 0.0,
    ];

    // 3 draft positions. Independent argmax would pick [3, 3, 3] (slightly higher logit by 0.05),
    // but token 3 is anti-aligned with anchor 0 and repeats itself.
    // Tokens [1, 2, 1] have almost identical logits and much stronger transition coherence.
    let block_logits = vec![
        0.0, 2.00, 1.50, 2.05, // pos 0: argmax=3, coherent=1
        0.0, 1.95, 2.00, 2.05, // pos 1: argmax=3, coherent=2
        0.0, 2.00, 1.95, 2.05, // pos 2: argmax=3, coherent=1
    ];

    // With coherence_weight == 0.0, selector must match independent argmax [3, 3, 3].
    let indep = select_coherent_path(&block_logits, vocab_size, 0, &embed_tokens, hidden_size, 4, 0.0)
        .unwrap();
    assert_eq!(indep.tokens, vec![3, 3, 3]);
    assert!(indep.total_score.is_finite());

    // With coherence_weight == 0.5, Viterbi DP selects the coherent non-repeating path [1, 2, 1].
    let coherent =
        select_coherent_path(&block_logits, vocab_size, 0, &embed_tokens, hidden_size, 4, 0.5)
            .unwrap();
    assert_eq!(coherent.tokens, vec![1, 2, 1]);
    assert!(coherent.total_score.is_finite());
    assert_eq!(coherent.candidates.len(), 3);
    assert!(coherent.candidates.iter().all(|c| c.len() == 4));
    assert_eq!(coherent.candidates[0][0].0, 3);
}

#[test]
fn generate_dflash_greedy_exact_match_full_acceptance() {
    for variant in [DFlashVariant::V1, DFlashVariant::V2] {
        let cfg = base_config(variant);
        let drafter = DFlashDrafter::new_synthetic(cfg.clone(), 777).unwrap();
        let prompt = vec![1, 4, 9, 2];
        let max_tokens = 22;

        // Build an oracle sequence by simulating what the drafter will propose at every block,
        // guaranteeing 100% acceptance across multiple verify steps.
        let mut oracle_seq = vec![0usize; prompt.len() + max_tokens + cfg.block_size];
        let mut ctx_hidden = Vec::new();
        let stride = cfg.target_layer_ids.len() * cfg.hidden_size;
        let synth_row = |abs_pos: usize, tok: usize| -> Vec<f32> {
            (0..stride)
                .map(|i| (((abs_pos * 13 + tok * 7 + i * 3) as f32) * 0.17).sin() * 0.5)
                .collect()
        };
        for (i, &tok) in prompt.iter().enumerate() {
            ctx_hidden.extend_from_slice(&synth_row(i, tok));
        }
        // First generated token after prompt:
        oracle_seq[prompt.len() - 1] = 5;
        let mut cur_tok = 5usize;
        let mut pos = prompt.len();
        let mut generated = 1usize;
        while generated < max_tokens {
            let rem = max_tokens - generated;
            let k = cfg.draft_len().min(rem.saturating_sub(1));
            if k == 0 {
                oracle_seq[pos] = (cur_tok + 1) % cfg.vocab_size;
                break;
            }
            let draft = drafter.draft_greedy(cur_tok, &ctx_hidden, k).unwrap();
            for (j, &d_tok) in draft.iter().enumerate() {
                oracle_seq[pos + j] = d_tok;
            }
            let bonus = (draft[k - 1] + 3) % cfg.vocab_size;
            oracle_seq[pos + k] = bonus;

            // Advance context hidden with [cur_tok, draft[0..k]] (total k + 1 committed rows).
            ctx_hidden.extend_from_slice(&synth_row(pos, cur_tok));
            for (j, &d_tok) in draft.iter().enumerate() {
                ctx_hidden.extend_from_slice(&synth_row(pos + 1 + j, d_tok));
            }
            let max_elems = cfg.max_context_window * stride;
            if ctx_hidden.len() > max_elems {
                ctx_hidden.drain(0..ctx_hidden.len() - max_elems);
            }
            cur_tok = bonus;
            pos += k + 1;
            generated += k + 1;
        }

        let mut target_spec = MockTarget::new_oracle(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            oracle_seq.clone(),
        );
        let mut target_base = MockTarget::new_oracle(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            oracle_seq,
        );

        let expected = baseline_greedy(&mut target_base, &prompt, max_tokens);
        let result =
            generate_dflash(&mut target_spec, &drafter, &prompt, max_tokens, Sampler::default())
                .unwrap();

        assert_eq!(result.tokens, expected, "variant {variant:?} must be lossless");
        assert_eq!(result.stats.generated_tokens, max_tokens);
        assert!(result.stats.draft_tokens > 0);
        assert_eq!(
            result.stats.accepted_tokens, result.stats.draft_tokens,
            "oracle match should achieve 100% acceptance for {variant:?}"
        );
        assert!((result.stats.acceptance_rate - 1.0).abs() < 1e-12);
        assert!(result.stats.avg_tokens_per_step > 4.0);
        assert!(result.stats.decode_tok_s.is_finite());
        assert!(result.ttft.as_nanos() < u128::MAX && result.decode_time.as_nanos() < u128::MAX);
        assert_eq!(target_spec.committed, target_base.committed);
    }
}

#[test]
fn generate_dflash_greedy_partial_rejection_lossless() {
    fn rule(abs_pos: usize, tok: usize, vocab: usize) -> usize {
        (abs_pos * 5 + tok * 3 + 1) % vocab
    }

    for variant in [DFlashVariant::V1, DFlashVariant::V2] {
        let cfg = base_config(variant);
        let drafter = DFlashDrafter::new_synthetic(cfg.clone(), 2026).unwrap();
        let prompt = vec![2, 6, 11, 0, 15];
        let max_tokens = 25;

        let mut target_spec = MockTarget::new_rule(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            5.0,
            rule,
        );
        let mut target_base = MockTarget::new_rule(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            5.0,
            rule,
        );

        let expected = baseline_greedy(&mut target_base, &prompt, max_tokens);
        let result =
            generate_dflash(&mut target_spec, &drafter, &prompt, max_tokens, Sampler::default())
                .unwrap();

        assert_eq!(
            result.tokens, expected,
            "partial-rejection greedy decoding must be 100% lossless ({variant:?})"
        );
        assert_eq!(result.stats.generated_tokens, max_tokens);
        assert!(result.stats.verify_steps > 0);
        assert!(result.stats.draft_tokens > 0);
        assert!(result.stats.acceptance_rate >= 0.0 && result.stats.acceptance_rate <= 1.0);
        assert_eq!(
            target_spec.committed, target_base.committed,
            "KV prefix after rollback must match baseline exactly"
        );
    }
}

#[test]
fn generate_dflash_stochastic_lossless_and_distribution_consistency() {
    // 1. End-to-end stochastic run with V1 and V2 on MockTarget (KV consistency + valid stats).
    fn rule(abs_pos: usize, tok: usize, vocab: usize) -> usize {
        (abs_pos * 7 + tok * 2 + 3) % vocab
    }
    for variant in [DFlashVariant::V1, DFlashVariant::V2] {
        let cfg = base_config(variant);
        let drafter = DFlashDrafter::new_synthetic(cfg.clone(), 31415).unwrap();
        let prompt = vec![3, 8, 12];
        let max_tokens = 20;
        let sampler = Sampler {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            seed: 4242,
        };
        let mut target = MockTarget::new_rule(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            1.5,
            rule,
        );
        let res = generate_dflash(&mut target, &drafter, &prompt, max_tokens, sampler).unwrap();
        assert_eq!(res.tokens.len(), max_tokens);
        assert_eq!(res.stats.generated_tokens, max_tokens);
        assert!(res.stats.verify_steps > 0);
        assert!(res.tokens.iter().all(|&t| t < cfg.vocab_size));
        // Committed KV length equals prompt + (max_tokens - 1) consumed tokens.
        assert_eq!(target.committed.len(), prompt.len() + max_tokens - 1);
    }

    // 2. Statistical losslessness check: under stationary target logits, empirical token
    //    frequencies from DFlash 2 stochastic decoding must converge to the target softmax.
    let mut cfg = base_config(DFlashVariant::V2);
    cfg.vocab_size = 8;
    cfg.mask_token_id = 7;
    cfg.block_size = 5;
    cfg.candidate_top_k = 4;
    cfg.coherence_weight = 0.6;
    let drafter = DFlashDrafter::new_synthetic(cfg.clone(), 9001).unwrap();

    let target_logits = vec![1.6f32, 1.1, 0.7, 0.2, -0.3, -0.8, -1.2, -1.6];
    let temp = 1.0f64;
    let sampler_ref = Sampler {
        temperature: temp,
        top_k: 0,
        top_p: 1.0,
        seed: 1,
    };
    let expected_probs = sampler_ref.probabilities(&target_logits).unwrap();

    let mut counts = vec![0usize; cfg.vocab_size];
    let trials = 40;
    let tokens_per_trial = 40;
    for t in 0..trials {
        let mut target = MockTarget::new_stationary(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.target_layer_ids.len(),
            target_logits.clone(),
        );
        let sampler = Sampler {
            temperature: temp,
            top_k: 0,
            top_p: 1.0,
            seed: 10_000 + t as u64,
        };
        let out = generate_dflash(&mut target, &drafter, &[0, 1], tokens_per_trial, sampler).unwrap();
        for &tok in &out.tokens {
            counts[tok] += 1;
        }
    }

    let total = (trials * tokens_per_trial) as f64;
    let l1_err: f64 = counts
        .iter()
        .zip(expected_probs.iter())
        .map(|(&c, &p)| ((c as f64) / total - p).abs())
        .sum();
    assert!(
        l1_err < 0.12,
        "stochastic DFlash 2 distribution drifted from target (L1={l1_err:.4}, counts={counts:?})"
    );
}
