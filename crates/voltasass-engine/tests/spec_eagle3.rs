#[path = "../src/spec_arch/eagle3.rs"]
mod eagle3;

use eagle3::{
    generate_eagle3, l2_norm, Eagle3Config, Eagle3DecodeMode, Eagle3Drafter,
};
use voltasass_engine::sampling::Sampler;
use voltasass_engine::speculative::{SpeculativeTarget, VerificationMode};
use voltasass_engine::VerifyBatchOutput;
use voltasass_runtime::RuntimeError;

/// Deterministic mock target implementing `SpeculativeTarget` with position- and context-dependent
/// logits and hidden states, plus KV prefix tracking to verify exact rollback consistency.
struct MockTarget {
    vocab_size: usize,
    hidden_size: usize,
    committed_tokens: Vec<usize>,
    /// Optional forced sequence of preferred next tokens by position for high-acceptance testing.
    preferred_by_pos: Vec<usize>,
}

impl MockTarget {
    fn new(vocab_size: usize, hidden_size: usize, initial_prefix: usize, preferred: Vec<usize>) -> Self {
        Self {
            vocab_size,
            hidden_size,
            committed_tokens: vec![0; initial_prefix],
            preferred_by_pos: preferred,
        }
    }

    fn logits_for(&self, token: usize, pos: usize) -> Vec<f32> {
        let mut logits = vec![-2.0f32; self.vocab_size];
        let base_top = if pos < self.preferred_by_pos.len() {
            self.preferred_by_pos[pos] % self.vocab_size
        } else {
            (token.wrapping_mul(7) + pos.wrapping_mul(13) + 5) % self.vocab_size
        };
        let alt1 = (base_top + 2) % self.vocab_size;
        let alt2 = (base_top + 4) % self.vocab_size;
        logits[base_top] = 4.0;
        logits[alt1] = 2.2;
        logits[alt2] = 1.0;
        for (v, slot) in logits.iter_mut().enumerate() {
            if v != base_top && v != alt1 && v != alt2 {
                let hash = ((v * 31 + pos * 17 + token * 11) % 100) as f32;
                *slot = -3.0 + hash * 0.01;
            }
        }
        logits
    }

    fn hidden_for(&self, token: usize, pos: usize) -> Vec<f32> {
        (0..self.hidden_size)
            .map(|i| {
                let angle = ((token + 1) * (i + 1) + pos * 3) as f32 * 0.17;
                angle.sin() * 0.8
            })
            .collect()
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
        if start != self.committed_tokens.len() {
            return Err(RuntimeError::InvalidArg("mock target start mismatch"));
        }
        out.greedy_tokens.clear();
        out.hidden_states.clear();
        let mut all_logits = if logits {
            Some(Vec::with_capacity(tokens.len() * self.vocab_size))
        } else {
            None
        };

        for (offset, &tok) in tokens.iter().enumerate() {
            let pos = start + offset;
            let row_logits = self.logits_for(tok, pos);
            let best = row_logits
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| {
                    a.partial_cmp(b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            out.greedy_tokens.push(best);
            if let Some(buf) = all_logits.as_mut() {
                buf.extend_from_slice(&row_logits);
            }
            if hidden {
                out.hidden_states.extend_from_slice(&self.hidden_for(tok, pos));
            }
        }
        out.logits = all_logits;
        self.committed_tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn settle_rows(
        &mut self,
        start: usize,
        keep: usize,
        total: usize,
    ) -> Result<(), RuntimeError> {
        if keep > total || start + total != self.committed_tokens.len() {
            return Err(RuntimeError::InvalidArg("mock target settle mismatch"));
        }
        self.committed_tokens.truncate(start + keep);
        Ok(())
    }
}

fn make_aux_hiddens(h: usize, scales: &[f32]) -> Vec<Vec<f32>> {
    scales
        .iter()
        .enumerate()
        .map(|(layer_idx, &scale)| {
            (0..h)
                .map(|i| {
                    let v = (((i + 1) * (layer_idx + 3)) as f32 * 0.23).sin();
                    v * scale
                })
                .collect()
        })
        .collect()
}

#[test]
fn eagle3_vs_eagle31_attention_drift_stability() {
    let h = 32;
    let base_cfg = Eagle3Config {
        hidden_size: h,
        intermediate_size: 64,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: 64,
        draft_vocab_size: 32,
        d2t: (0..32).map(|i| i * 2).collect(),
        aux_layer_ids: vec![2, 12, 24],
        rms_eps: 1e-6,
        fc_norm: false,
        norm_output: false,
        draft_depth: 12,
        tree_top_k: 3,
        max_tree_nodes: 16,
    };

    let mut cfg_v31 = base_cfg.clone();
    cfg_v31.fc_norm = true;
    cfg_v31.norm_output = true;

    let mut drafter_v3 = Eagle3Drafter::new_synthetic(base_cfg, 42).expect("v3 synthetic");
    let mut drafter_v31 = Eagle3Drafter::new_synthetic(cfg_v31, 42).expect("v3.1 synthetic");

    // 1. Multi-layer feature fusion scale-imbalance test (low=0.2x, mid=1.0x, high=25.0x).
    let aux_imbalanced = make_aux_hiddens(h, &[0.2, 1.0, 25.0]);
    let aux_refs: Vec<&[f32]> = aux_imbalanced.iter().map(|v| v.as_slice()).collect();

    let fused_v3 = drafter_v3.fuse_aux_features(&aux_refs).expect("fuse v3");
    let fused_v31 = drafter_v31.fuse_aux_features(&aux_refs).expect("fuse v3.1");

    let aux_balanced = make_aux_hiddens(h, &[1.0, 1.0, 1.0]);
    let aux_bal_refs: Vec<&[f32]> = aux_balanced.iter().map(|v| v.as_slice()).collect();
    let fused_v31_bal = drafter_v31
        .fuse_aux_features(&aux_bal_refs)
        .expect("fuse v3.1 balanced");

    let norm_v3_fused = l2_norm(&fused_v3);
    let norm_v31_fused = l2_norm(&fused_v31);
    let norm_v31_bal = l2_norm(&fused_v31_bal);
    println!(
        "[Fusion Norm] EAGLE-3 (fc_norm=false)={norm_v3_fused:.4}, EAGLE-3.1 (fc_norm=true)={norm_v31_fused:.4}, EAGLE-3.1 balanced={norm_v31_bal:.4}"
    );
    // fc_norm makes fusion invariant to positive per-layer scaling.
    assert!(
        (norm_v31_fused - norm_v31_bal).abs() < 1e-3,
        "fc_norm should make fusion scale-invariant: {norm_v31_fused} vs {norm_v31_bal}"
    );
    assert!(
        norm_v3_fused > norm_v31_fused * 5.0,
        "unnormalized EAGLE-3 fusion should blow up under layer scale imbalance"
    );

    // 2. Multi-step (TTT) attention drift comparison over 12 draft steps.
    let chain_v3 = drafter_v3
        .draft_chain(2, &fused_v3, 12, None)
        .expect("draft v3");
    let chain_v31 = drafter_v31
        .draft_chain(2, &fused_v31, 12, None)
        .expect("draft v3.1");

    let max_norm_v3 = chain_v3
        .hidden_norms
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let min_norm_v31 = chain_v31
        .hidden_norms
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let max_norm_v31 = chain_v31
        .hidden_norms
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let expected_rms_l2 = (h as f32).sqrt();

    println!(
        "[Multi-Step Norms] EAGLE-3 first={:.3} -> last={:.3} (max={:.3})",
        chain_v3.hidden_norms[0],
        *chain_v3.hidden_norms.last().unwrap(),
        max_norm_v3
    );
    println!(
        "[Multi-Step Norms] EAGLE-3.1 min={min_norm_v31:.3}, max={max_norm_v31:.3} (target sqrt(H)={expected_rms_l2:.3})"
    );

    // EAGLE-3.1 norms remain tightly pinned around sqrt(H).
    assert!(
        (max_norm_v31 - expected_rms_l2).abs() < 0.05
            && (min_norm_v31 - expected_rms_l2).abs() < 0.05,
        "EAGLE-3.1 norm_output should stabilize hidden L2 norm near sqrt(H)={expected_rms_l2}"
    );
    // EAGLE-3 drifts significantly beyond EAGLE-3.1.
    assert!(
        max_norm_v3 > max_norm_v31 * 3.0,
        "EAGLE-3 without fc_norm/norm_output should exhibit severe hidden norm drift"
    );

    // Verify O(1) KV cache rollback & reset.
    assert_eq!(drafter_v31.kv_len(), 12);
    drafter_v31.truncate_kv(4);
    assert_eq!(drafter_v31.kv_len(), 4);
    drafter_v31.reset_kv();
    assert_eq!(drafter_v31.kv_len(), 0);
}

#[test]
fn d2t_vocabulary_mapping_and_weight_names() {
    let d2t = vec![3, 7, 11, 19, 23, 31, 42, 55];
    let cfg = Eagle3Config {
        hidden_size: 16,
        intermediate_size: 32,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        vocab_size: 64,
        draft_vocab_size: d2t.len(),
        d2t: d2t.clone(),
        aux_layer_ids: vec![1, 8, 15],
        rms_eps: 1e-6,
        fc_norm: true,
        norm_output: true,
        draft_depth: 5,
        tree_top_k: 2,
        max_tree_nodes: 10,
    };

    let mut drafter = Eagle3Drafter::new_synthetic(cfg.clone(), 123).expect("drafter");
    let names = drafter.expected_weight_names();
    assert!(names.contains(&"model.fc_norm.0.weight".to_string()));
    assert!(names.contains(&"model.fc_norm.1.weight".to_string()));
    assert!(names.contains(&"model.fc_norm.2.weight".to_string()));
    assert!(names.contains(&"model.fc.weight".to_string()));
    assert!(names.contains(&"model.norm.weight".to_string()));
    assert!(names.contains(&"lm_head.weight".to_string()));
    assert!(names.contains(&"d2t".to_string()));

    let mut cfg_no_fc_norm = cfg.clone();
    cfg_no_fc_norm.fc_norm = false;
    let names_v3 = cfg_no_fc_norm.expected_weight_names();
    assert!(!names_v3.iter().any(|n| n.starts_with("model.fc_norm.")));

    // Verify draft_chain maps every draft_id via d2t and preserves probability mass.
    let aux = make_aux_hiddens(16, &[1.0, 1.0, 1.0]);
    let aux_refs: Vec<&[f32]> = aux.iter().map(|v| v.as_slice()).collect();
    let fused = drafter.fuse_aux_features(&aux_refs).expect("fuse");
    let mut sampler = Sampler {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        seed: 77,
    };
    let chain = drafter
        .draft_chain(3, &fused, 5, Some(&mut sampler))
        .expect("stochastic chain");

    assert_eq!(chain.draft_tokens.len(), 5);
    assert_eq!(chain.target_tokens.len(), 5);
    assert_eq!(chain.target_probs.len(), 5);
    for step in 0..5 {
        let did = chain.draft_tokens[step];
        let tid = chain.target_tokens[step];
        assert_eq!(tid, d2t[did]);
        let probs = &chain.target_probs[step];
        assert_eq!(probs.len(), cfg.vocab_size);
        let mass: f64 = probs.iter().sum();
        assert!((mass - 1.0).abs() < 1e-9, "probability mass must sum to 1");
        for (v, &p) in probs.iter().enumerate() {
            if !d2t.contains(&v) {
                assert_eq!(p, 0.0, "unmapped target token {v} must have 0 draft prob");
            }
        }
    }
}

#[test]
fn dynamic_draft_tree_construction_and_best_path() {
    let cfg = Eagle3Config {
        hidden_size: 32,
        intermediate_size: 64,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: 64,
        draft_vocab_size: 16,
        d2t: (0..16).map(|i| i * 3 + 1).collect(),
        aux_layer_ids: vec![2, 10, 20],
        rms_eps: 1e-6,
        fc_norm: true,
        norm_output: true,
        draft_depth: 4,
        tree_top_k: 3,
        max_tree_nodes: 12,
    };
    let drafter = Eagle3Drafter::new_synthetic(cfg.clone(), 999).expect("drafter");
    let aux = make_aux_hiddens(32, &[1.0, 1.0, 1.0]);
    let aux_refs: Vec<&[f32]> = aux.iter().map(|v| v.as_slice()).collect();
    let fused = drafter.fuse_aux_features(&aux_refs).expect("fuse");

    let kv_before = drafter.kv_len();
    let tree = drafter.draft_tree(1, &fused).expect("draft_tree");
    assert_eq!(drafter.kv_len(), kv_before, "draft_tree must not mutate base KV");

    assert!(!tree.nodes.is_empty());
    assert!(tree.nodes.len() <= cfg.max_tree_nodes);
    assert_eq!(tree.max_depth(), cfg.draft_depth);

    for node in &tree.nodes {
        assert!(node.token_log_prob <= 1e-9);
        assert_eq!(node.target_token_id, cfg.d2t[node.draft_token_id]);
        if let Some(pid) = node.parent {
            let parent = &tree.nodes[pid];
            assert_eq!(node.depth, parent.depth + 1);
            assert!(
                (node.cumulative_log_prob - (parent.cumulative_log_prob + node.token_log_prob))
                    .abs()
                    < 1e-9
            );
        } else {
            assert_eq!(node.depth, 1);
            assert!((node.cumulative_log_prob - node.token_log_prob).abs() < 1e-9);
        }
    }

    let best_path = tree.best_path();
    assert_eq!(best_path.len(), tree.max_depth());
    for &tid in &best_path {
        assert!(cfg.d2t.contains(&tid));
    }
    println!(
        "[Dynamic Tree] nodes={}, max_depth={}, best_path={:?}",
        tree.nodes.len(),
        tree.max_depth(),
        best_path
    );
}

#[test]
fn lossless_greedy_equivalence_chain_and_tree() {
    let vocab = 64;
    let h = 32;
    let initial_pos = 5;
    let initial_token = 4;
    let max_tokens = 24;

    let cfg = Eagle3Config {
        hidden_size: h,
        intermediate_size: 64,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: vocab,
        draft_vocab_size: 32,
        d2t: (0..32).map(|i| i * 2).collect(),
        aux_layer_ids: vec![2, 16, 30],
        rms_eps: 1e-6,
        fc_norm: true,
        norm_output: true,
        draft_depth: 4,
        tree_top_k: 3,
        max_tree_nodes: 12,
    };

    // Precompute drafter's greedy preference on the first few positions to exercise partial & full acceptance.
    let mut probe_drafter = Eagle3Drafter::new_synthetic(cfg.clone(), 2026).expect("probe");
    let aux = make_aux_hiddens(h, &[0.5, 1.0, 2.0]);
    let aux_refs: Vec<&[f32]> = aux.iter().map(|v| v.as_slice()).collect();
    let fused = probe_drafter.fuse_aux_features(&aux_refs).expect("fuse");
    let first_chain = probe_drafter
        .draft_chain(initial_token, &fused, 4, None)
        .expect("probe chain");

    let mut preferred = vec![0usize; initial_pos];
    preferred.extend_from_slice(&first_chain.target_tokens);

    // 1. Baseline 1-token-at-a-time greedy decoding directly via SpeculativeTarget.
    let mut baseline_target = MockTarget::new(vocab, h, initial_pos, preferred.clone());
    let mut baseline_tokens = Vec::with_capacity(max_tokens);
    let mut vout = VerifyBatchOutput::default();
    let mut last_tok = initial_token;
    let mut pos = initial_pos;
    for _ in 0..max_tokens {
        let (_, next_tok) = baseline_target
            .verify_proposal(&[last_tok], pos, false, VerificationMode::Greedy, &mut vout)
            .expect("baseline step");
        baseline_tokens.push(next_tok);
        last_tok = next_tok;
        pos += 1;
    }

    // 2. EAGLE-3.1 Chain mode greedy decoding.
    let mut chain_target = MockTarget::new(vocab, h, initial_pos, preferred.clone());
    let mut chain_drafter = Eagle3Drafter::new_synthetic(cfg.clone(), 2026).expect("chain drafter");
    let chain_out = generate_eagle3(
        &mut chain_target,
        &mut chain_drafter,
        initial_token,
        initial_pos,
        &aux_refs,
        max_tokens,
        Eagle3DecodeMode::Chain,
        Sampler::default(),
    )
    .expect("chain generate_eagle3");

    assert_eq!(chain_out.tokens, baseline_tokens, "Chain greedy must be 100% lossless");
    assert_eq!(chain_target.committed_tokens.len(), initial_pos + max_tokens);
    assert_eq!(chain_drafter.kv_len(), max_tokens);
    assert!(chain_out.stats.accepted_tokens > 0, "expected non-zero accepted tokens");
    assert_eq!(chain_out.stats.generated_tokens, max_tokens);

    // 3. EAGLE-3.1 DynamicTree mode greedy decoding.
    let mut tree_target = MockTarget::new(vocab, h, initial_pos, preferred);
    let mut tree_drafter = Eagle3Drafter::new_synthetic(cfg, 2026).expect("tree drafter");
    let tree_out = generate_eagle3(
        &mut tree_target,
        &mut tree_drafter,
        initial_token,
        initial_pos,
        &aux_refs,
        max_tokens,
        Eagle3DecodeMode::DynamicTree,
        Sampler::default(),
    )
    .expect("tree generate_eagle3");

    assert_eq!(tree_out.tokens, baseline_tokens, "DynamicTree greedy must be 100% lossless");
    assert_eq!(tree_target.committed_tokens.len(), initial_pos + max_tokens);
    assert_eq!(tree_drafter.kv_len(), max_tokens);
    assert_eq!(tree_out.stats.generated_tokens, max_tokens);
    println!(
        "[Greedy Lossless] Chain: accepted={}/{} ({:.1}%), avg_tok/step={:.2}, decode_time={:?}",
        chain_out.stats.accepted_tokens,
        chain_out.stats.draft_tokens,
        chain_out.stats.acceptance_rate * 100.0,
        chain_out.stats.avg_tokens_per_step,
        chain_out.decode_time
    );
    println!(
        "[Greedy Lossless] Tree:  accepted={}/{} ({:.1}%), avg_tok/step={:.2}, decode_time={:?}",
        tree_out.stats.accepted_tokens,
        tree_out.stats.draft_tokens,
        tree_out.stats.acceptance_rate * 100.0,
        tree_out.stats.avg_tokens_per_step,
        tree_out.decode_time
    );
}

#[test]
fn lossless_stochastic_rejection_sampling_distribution() {
    let vocab = 16;
    let h = 16;
    let cfg = Eagle3Config {
        hidden_size: h,
        intermediate_size: 32,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        vocab_size: vocab,
        draft_vocab_size: 8,
        d2t: (0..8).map(|i| i * 2).collect(),
        aux_layer_ids: vec![1, 6, 12],
        rms_eps: 1e-6,
        fc_norm: true,
        norm_output: true,
        draft_depth: 3,
        tree_top_k: 2,
        max_tree_nodes: 8,
    };

    let aux = make_aux_hiddens(h, &[1.0, 1.0, 1.0]);
    let aux_refs: Vec<&[f32]> = aux.iter().map(|v| v.as_slice()).collect();

    // True target distribution at (token=2, pos=0) with temperature=1.0.
    let ref_target = MockTarget::new(vocab, h, 0, Vec::new());
    let ref_logits = ref_target.logits_for(2, 0);
    let ref_sampler = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
    };
    let expected_probs = ref_sampler.probabilities(&ref_logits).expect("ref probs");

    let trials = 400;
    for mode in [Eagle3DecodeMode::Chain, Eagle3DecodeMode::DynamicTree] {
        let mut counts = vec![0usize; vocab];
        for trial in 0..trials {
            let mut target = MockTarget::new(vocab, h, 0, Vec::new());
            let mut drafter = Eagle3Drafter::new_synthetic(cfg.clone(), 555).expect("drafter");
            let sampler = Sampler {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: (trial as u64).wrapping_mul(1009) + 17,
            };
            let out = generate_eagle3(
                &mut target,
                &mut drafter,
                2,
                0,
                &aux_refs,
                4,
                mode,
                sampler,
            )
            .expect("stochastic generate_eagle3");
            assert_eq!(out.tokens.len(), 4);
            assert_eq!(target.committed_tokens.len(), 4);
            assert_eq!(drafter.kv_len(), 4);
            counts[out.tokens[0]] += 1;
        }
        // Check empirical frequency of top target token matches theoretical probability within 4 sigma.
        let top_tok = expected_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let emp = counts[top_tok] as f64 / trials as f64;
        let p = expected_probs[top_tok];
        let se = (p * (1.0 - p) / trials as f64).sqrt();
        println!(
            "[Stochastic {mode:?}] top_tok={top_tok}: empirical={emp:.3}, expected={p:.3} (4*SE={:.3})",
            4.0 * se
        );
        assert!(
            (emp - p).abs() <= 4.0 * se + 0.02,
            "stochastic distribution mismatch for {mode:?}: emp={emp} vs expected={p}"
        );
    }
}
