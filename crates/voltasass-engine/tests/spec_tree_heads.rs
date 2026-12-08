#[path = "../src/spec_arch/tree_heads.rs"]
mod tree_heads;

use tree_heads::{
    generate_hydra, generate_medusa, verify_tree_greedy, verify_tree_stochastic, DraftTree,
    HydraConditioning, HydraConfig, HydraHeads, KvCompactionPlan, MedusaConfig, MedusaHeads,
    TreeDecodeOptions,
};
use voltasass_engine::sampling::Sampler;
use voltasass_engine::speculative::SpeculativeTarget;
use voltasass_engine::VerifyBatchOutput;
use voltasass_runtime::RuntimeError;

/// Stateful, context-dependent mock target that validates KV cache prefix
/// integrity on every `verify_rows` / `settle_rows` call.
struct MockTarget {
    vocab_size: usize,
    hidden_size: usize,
    kv_tokens: Vec<usize>,
    /// Optional fixed logits table (indexed by context hash) or stationary distribution.
    stationary_logits: Option<Vec<f32>>,
}

impl MockTarget {
    fn new(vocab_size: usize, hidden_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size,
            kv_tokens: Vec::new(),
            stationary_logits: None,
        }
    }

    fn with_stationary_logits(vocab_size: usize, hidden_size: usize, logits: Vec<f32>) -> Self {
        assert_eq!(logits.len(), vocab_size);
        Self {
            vocab_size,
            hidden_size,
            kv_tokens: Vec::new(),
            stationary_logits: Some(logits),
        }
    }

    fn row_hidden(&self, prefix: &[usize]) -> Vec<f32> {
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for (i, &t) in prefix.iter().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(((t as u64) + 1).wrapping_mul((i as u64) + 17));
        }
        let mut h = Vec::with_capacity(self.hidden_size);
        for d in 0..self.hidden_size {
            let mut z = state.wrapping_add((d as u64).wrapping_mul(0x9e3779b97f4a7c15));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let u = (((z ^ (z >> 31)) >> 11) as f64) * 2f64.powi(-53);
            h.push((u * 2.0 - 1.0) as f32);
        }
        h
    }

    fn row_logits(&self, prefix: &[usize]) -> Vec<f32> {
        if let Some(ref fixed) = self.stationary_logits {
            return fixed.clone();
        }
        let h = self.row_hidden(prefix);
        let mut logits = Vec::with_capacity(self.vocab_size);
        for v in 0..self.vocab_size {
            let mut acc = 0.0f32;
            for (d, &hv) in h.iter().enumerate() {
                let w = (((v * 31 + d * 17) % 97) as f32 / 97.0) - 0.5;
                acc += hv * w;
            }
            logits.push(acc);
        }
        logits
    }

    fn greedy_baseline(&mut self, prompt: &[usize], max_tokens: usize) -> Vec<usize> {
        let mut vout = VerifyBatchOutput::default();
        self.verify_rows(prompt, 0, false, false, &mut vout).unwrap();
        self.settle_rows(0, prompt.len(), prompt.len()).unwrap();
        let mut out = vec![*vout.greedy_tokens.last().unwrap()];
        let mut pos = prompt.len();
        while out.len() < max_tokens {
            let last = *out.last().unwrap();
            self.verify_rows(&[last], pos, false, false, &mut vout).unwrap();
            self.settle_rows(pos, 1, 1).unwrap();
            out.push(vout.greedy_tokens[0]);
            pos += 1;
        }
        out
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
        if start != self.kv_tokens.len() {
            return Err(RuntimeError::InvalidArg(
                "verify_rows start does not match committed KV length",
            ));
        }
        self.kv_tokens.extend_from_slice(tokens);
        out.greedy_tokens.clear();
        out.hidden_states.clear();
        let mut all_logits = if logits {
            Some(Vec::with_capacity(tokens.len() * self.vocab_size))
        } else {
            None
        };

        for i in 0..tokens.len() {
            let prefix = &self.kv_tokens[..start + i + 1];
            let row_logits = self.row_logits(prefix);
            let best = row_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            out.greedy_tokens.push(best);
            if let Some(ref mut buf) = all_logits {
                buf.extend_from_slice(&row_logits);
            }
            if hidden {
                out.hidden_states.extend_from_slice(&self.row_hidden(prefix));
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
        if keep > total || start + total != self.kv_tokens.len() {
            return Err(RuntimeError::InvalidArg("invalid settle_rows range"));
        }
        self.kv_tokens.truncate(start + keep);
        Ok(())
    }
}

#[test]
fn draft_tree_attention_mask_and_position_offsets() {
    // Topology:
    //       0 (tok 100, d=0)
    //      / \
    //     1   2   (d=1)
    //    / \   \
    //   3   4   5 (d=2)
    //        \
    //         6   (d=3)
    let mut tree = DraftTree::new(100);
    let n1 = tree.add_node(0, 10, -0.5).unwrap();
    let n2 = tree.add_node(0, 20, -0.2).unwrap();
    let n3 = tree.add_node(n1, 30, -1.2).unwrap();
    let n4 = tree.add_node(n1, 40, -0.8).unwrap();
    let n5 = tree.add_node(n2, 50, -0.6).unwrap();
    let n6 = tree.add_node(n4, 60, -0.9).unwrap();

    assert_eq!(tree.len(), 7);
    assert_eq!(tree.max_depth(), 3);
    assert_eq!(tree.token_ids(), vec![100, 10, 20, 30, 40, 50, 60]);
    assert_eq!(tree.position_offsets(), vec![0, 1, 1, 2, 2, 2, 3]);

    let mask = tree.attention_mask();
    assert_eq!(mask.len(), 7);
    let expected = [
        vec![true, false, false, false, false, false, false], // 0
        vec![true, true, false, false, false, false, false],  // 1
        vec![true, false, true, false, false, false, false],  // 2
        vec![true, true, false, true, false, false, false],   // 3
        vec![true, true, false, false, true, false, false],   // 4
        vec![true, false, true, false, false, true, false],   // 5
        vec![true, true, false, false, true, false, true],    // 6
    ];
    for i in 0..7 {
        assert_eq!(mask[i], expected[i], "mask row {i} mismatch");
    }

    // Highest-scoring leaf is n5 (score -0.6) -> chain [0, 2, 5].
    assert_eq!(tree.best_chain(), vec![0, n2, n5]);
    assert_eq!(tree.best_chain_tokens(), vec![100, 20, 50]);
    // All 3 leaves: n5 (-0.6), n6 (-0.9), n3 (-1.2).
    assert_eq!(
        tree.all_chains(),
        vec![vec![0, n2, n5], vec![0, n1, n4, n6], vec![0, n1, n3]]
    );
}

#[test]
fn verify_tree_greedy_longest_path_and_kv_compaction() {
    let mut tree = DraftTree::new(100);
    let n1 = tree.add_node(0, 10, -0.5).unwrap();
    let n2 = tree.add_node(0, 20, -0.2).unwrap();
    let _n3 = tree.add_node(n1, 30, -1.2).unwrap();
    let n4 = tree.add_node(n1, 40, -0.8).unwrap();
    let _n5 = tree.add_node(n2, 50, -0.6).unwrap();
    let n6 = tree.add_node(n4, 60, -0.9).unwrap();

    // Case 1: target follows 0 -> n1(10) -> n4(40) -> n6(60), then bonus 77.
    let target_argmax = vec![10, 40, 99, 88, 60, 55, 77];
    let res = verify_tree_greedy(&tree, &target_argmax).unwrap();
    assert_eq!(res.accepted_node_indices, vec![0, n1, n4, n6]);
    assert_eq!(res.accepted_tokens, vec![10, 40, 60]);
    assert_eq!(res.bonus_token, 77);
    assert_eq!(res.emitted_tokens(), vec![10, 40, 60, 77]);

    // Verify KV compaction plan packs [0, 1, 4, 6] into start_pos..start_pos+4.
    let start_pos = 5;
    let plan = KvCompactionPlan::from_accepted_nodes(start_pos, &res.accepted_node_indices).unwrap();
    assert_eq!(plan.accepted_len, 4);
    assert_eq!(plan.new_kv_len, 9);
    // Node 0 -> slot 5 (no-op), node 1 -> slot 6 (no-op), node 4 -> slot 7 (9->7), node 6 -> slot 8 (11->8).
    assert_eq!(plan.copies, vec![(9, 7), (11, 8)]);

    let mut kv_slots = vec![
        1000, 1001, 1002, 1003, 1004, // prefix 0..5
        100, 10, 20, 30, 40, 50, 60,  // tree nodes 0..7 at slots 5..12
    ];
    plan.apply_to_slice(&mut kv_slots).unwrap();
    kv_slots.truncate(plan.new_kv_len);
    assert_eq!(kv_slots, vec![1000, 1001, 1002, 1003, 1004, 100, 10, 40, 60]);

    // Case 2: immediate mismatch at root -> 0 accepted, bonus = target_argmax[0].
    let target_reject = vec![999, 40, 50, 1, 2, 3, 4];
    let res2 = verify_tree_greedy(&tree, &target_reject).unwrap();
    assert_eq!(res2.accepted_node_indices, vec![0]);
    assert!(res2.accepted_tokens.is_empty());
    assert_eq!(res2.bonus_token, 999);
}

#[test]
fn verify_tree_stochastic_exact_unbiased_distribution() {
    // Target distribution p at root over 4 tokens, draft distribution q over 4 tokens.
    let p_root = vec![0.45, 0.30, 0.15, 0.10];
    let q_draft = vec![0.20, 0.50, 0.20, 0.10];
    let p_leaf = vec![0.10, 0.20, 0.30, 0.40];

    let mut sampler = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 20261208,
    };

    let sample_from = |probs: &[f64], s: &mut Sampler| -> usize {
        let mut u = s.next_f64();
        for (i, &p) in probs.iter().enumerate() {
            if u < p {
                return i;
            }
            u -= p;
        }
        probs.len() - 1
    };

    // 3-branch tree at depth 1 (children sampled independently from q_draft).
    let trials = 40_000usize;
    let mut first_token_counts = [0usize; 4];
    let mut second_token_counts = [0usize; 4];
    let mut accepted_first = 0usize;

    for _ in 0..trials {
        let mut tree = DraftTree::new(0);
        let c1 = sample_from(&q_draft, &mut sampler);
        let c2 = sample_from(&q_draft, &mut sampler);
        let c3 = sample_from(&q_draft, &mut sampler);
        tree.add_node(0, c1, q_draft[c1].ln()).unwrap();
        tree.add_node(0, c2, q_draft[c2].ln()).unwrap();
        tree.add_node(0, c3, q_draft[c3].ln()).unwrap();

        let target_probs = vec![
            p_root.clone(),
            p_leaf.clone(),
            p_leaf.clone(),
            p_leaf.clone(),
        ];
        let draft_probs = vec![
            vec![],
            q_draft.clone(),
            q_draft.clone(),
            q_draft.clone(),
        ];

        let res = verify_tree_stochastic(&tree, &target_probs, &draft_probs, &mut sampler).unwrap();
        let emitted = res.emitted_tokens();
        first_token_counts[emitted[0]] += 1;
        if res.accepted_tokens.len() == 1 {
            accepted_first += 1;
            second_token_counts[res.bonus_token] += 1;
        }
    }

    for v in 0..4 {
        let empirical = first_token_counts[v] as f64 / trials as f64;
        assert!(
            (empirical - p_root[v]).abs() < 0.015,
            "token {v}: empirical {empirical:.4} != target {:.4}",
            p_root[v]
        );
    }
    assert!(accepted_first > trials / 2, "multi-branch tree should boost acceptance");
    for v in 0..4 {
        let empirical_leaf = second_token_counts[v] as f64 / accepted_first as f64;
        assert!(
            (empirical_leaf - p_leaf[v]).abs() < 0.02,
            "leaf token {v}: empirical {empirical_leaf:.4} != target {:.4}",
            p_leaf[v]
        );
    }
}

#[test]
fn medusa_and_hydra_draft_generation_and_sequential_dependence() {
    let hidden_size = 32;
    let vocab_size = 64;
    let hidden: Vec<f32> = (0..hidden_size)
        .map(|i| ((i as f32) * 0.37).sin() * 0.8)
        .collect();

    // 1. Medusa
    let m_cfg = MedusaConfig {
        hidden_size,
        vocab_size,
        num_heads: 4,
        num_layers: 2,
    };
    let medusa = MedusaHeads::new_synthetic(m_cfg.clone(), 42).unwrap();
    assert_eq!(medusa.config(), &m_cfg);
    let m_names = medusa.expected_weight_names();
    assert_eq!(m_names.len(), 4 * (2 * 2 + 1));
    assert!(m_names.contains(&"medusa_head.0.layers.0.linear.weight".to_string()));
    assert!(m_names.contains(&"medusa_head.3.lm_head.weight".to_string()));

    let m_logits = medusa.forward_logits(&hidden).unwrap();
    assert_eq!(m_logits.len(), 4);
    for row in &m_logits {
        assert_eq!(row.len(), vocab_size);
        assert!(row.iter().all(|v| v.is_finite()), "Medusa produced non-finite logit");
    }

    let m_tree = medusa.draft_tree(7, &hidden, 3, 18).unwrap();
    assert!(m_tree.len() <= 18);
    assert!(m_tree.len() > 1);
    assert_eq!(m_tree.nodes()[0].token_id, 7);
    assert!(m_tree.nodes().iter().all(|n| n.score.is_finite()));

    // 2. Hydra (ConcatPrefix and RecurrentState)
    for conditioning in [
        HydraConditioning::ConcatPrefix,
        HydraConditioning::RecurrentState,
    ] {
        let h_cfg = HydraConfig {
            hidden_size,
            vocab_size,
            num_heads: 4,
            num_layers: 2,
            conditioning,
        };
        let hydra = HydraHeads::new_synthetic(h_cfg.clone(), 99).unwrap();
        assert_eq!(hydra.config(), &h_cfg);
        let h_names = hydra.expected_weight_names();
        assert_eq!(h_names.len(), 1 + 4 * (2 * 2 + 2));
        assert_eq!(h_names[0], "hydra_head.embed_tokens.weight");
        assert!(h_names.contains(&"hydra_head.2.input_proj.weight".to_string()));

        let (chain, probs) = hydra.draft_chain(&hidden, 4, None).unwrap();
        assert_eq!(chain.len(), 4);
        assert_eq!(probs.len(), 4);
        for dist in &probs {
            assert_eq!(dist.len(), vocab_size);
            assert!(dist.iter().all(|p| p.is_finite() && *p >= 0.0));
            let sum: f64 = dist.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }

        let h_tree = hydra.draft_tree(7, &hidden, 3, 18).unwrap();
        assert!(h_tree.len() <= 18);
        assert!(h_tree.len() > 1);
        assert_eq!(h_tree.nodes()[0].token_id, 7);
        assert!(h_tree.nodes().iter().all(|n| n.score.is_finite()));

        // Verify true sequential dependence: changing t_1 changes head 1 logits.
        let (s0, _) = hydra.forward_head_logits(0, &hidden, &[], None).unwrap();
        let (_, logits_a) = hydra
            .forward_head_logits(1, &hidden, &[3], Some(&s0))
            .unwrap();
        let (_, logits_b) = hydra
            .forward_head_logits(1, &hidden, &[19], Some(&s0))
            .unwrap();
        assert!(logits_a.iter().all(|v| v.is_finite()));
        assert!(logits_b.iter().all(|v| v.is_finite()));
        let max_diff = logits_a
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "Hydra ({conditioning:?}) head 1 must depend on preceding draft token, max_diff={max_diff}"
        );
    }
}

#[test]
fn mock_target_greedy_lossless_medusa_and_hydra() {
    let vocab_size = 32;
    let hidden_size = 16;
    let prompt = vec![1, 5, 12, 3];
    let max_tokens = 20;

    let mut baseline_target = MockTarget::new(vocab_size, hidden_size);
    let baseline = baseline_target.greedy_baseline(&prompt, max_tokens);
    assert_eq!(baseline.len(), max_tokens);

    let medusa = MedusaHeads::new_synthetic(
        MedusaConfig {
            hidden_size,
            vocab_size,
            num_heads: 3,
            num_layers: 1,
        },
        101,
    )
    .unwrap();

    for multi_path in [false, true] {
        let mut target = MockTarget::new(vocab_size, hidden_size);
        let out = generate_medusa(
            &mut target,
            &medusa,
            &prompt,
            max_tokens,
            Sampler::default(),
            TreeDecodeOptions {
                top_k: 2,
                max_tree_nodes: 12,
                multi_path_verify: multi_path,
            },
        )
        .unwrap();
        assert_eq!(
            out.tokens, baseline,
            "Medusa greedy (multi_path={multi_path}) must be 100% lossless"
        );
        assert_eq!(out.stats.generated_tokens, max_tokens);
        assert!(out.stats.verify_steps > 0);
        assert_eq!(target.kv_tokens.len(), prompt.len() + max_tokens - 1);
    }

    for conditioning in [
        HydraConditioning::ConcatPrefix,
        HydraConditioning::RecurrentState,
    ] {
        let hydra = HydraHeads::new_synthetic(
            HydraConfig {
                hidden_size,
                vocab_size,
                num_heads: 3,
                num_layers: 1,
                conditioning,
            },
            202,
        )
        .unwrap();

        for multi_path in [false, true] {
            let mut target = MockTarget::new(vocab_size, hidden_size);
            let out = generate_hydra(
                &mut target,
                &hydra,
                &prompt,
                max_tokens,
                Sampler::default(),
                TreeDecodeOptions {
                    top_k: 2,
                    max_tree_nodes: 12,
                    multi_path_verify: multi_path,
                },
            )
            .unwrap();
            assert_eq!(
                out.tokens, baseline,
                "Hydra ({conditioning:?}, multi_path={multi_path}) greedy must be 100% lossless"
            );
            assert_eq!(out.stats.generated_tokens, max_tokens);
            assert!(out.stats.verify_steps > 0);
            assert_eq!(target.kv_tokens.len(), prompt.len() + max_tokens - 1);
        }
    }
}

#[test]
fn mock_target_stochastic_lossless_medusa_and_hydra() {
    let vocab_size = 8;
    let hidden_size = 16;
    let prompt = vec![0, 2];
    let fixed_logits = vec![2.2f32, 1.4, 0.9, 0.3, -0.2, -0.8, -1.3, -2.0];

    let expected_probs = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1,
    }
    .probabilities(&fixed_logits)
    .unwrap();

    let medusa = MedusaHeads::new_synthetic(
        MedusaConfig {
            hidden_size,
            vocab_size,
            num_heads: 3,
            num_layers: 1,
        },
        303,
    )
    .unwrap();
    let hydra = HydraHeads::new_synthetic(
        HydraConfig {
            hidden_size,
            vocab_size,
            num_heads: 3,
            num_layers: 1,
            conditioning: HydraConditioning::ConcatPrefix,
        },
        404,
    )
    .unwrap();

    // Verify stochastic lossless marginal distribution for Medusa and Hydra.
    let rounds = 400usize;
    let max_tokens = 25usize;

    for is_hydra in [false, true] {
        let mut counts = vec![0usize; vocab_size];
        let mut total_tokens = 0usize;
        let mut total_accepted = 0usize;

        for r in 0..rounds {
            let mut target =
                MockTarget::with_stationary_logits(vocab_size, hidden_size, fixed_logits.clone());
            let sampler = Sampler {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 10_000 + r as u64 + if is_hydra { 1_000_000 } else { 0 },
            };
            let out = if is_hydra {
                generate_hydra(
                    &mut target,
                    &hydra,
                    &prompt,
                    max_tokens,
                    sampler,
                    TreeDecodeOptions::default(),
                )
                .unwrap()
            } else {
                generate_medusa(
                    &mut target,
                    &medusa,
                    &prompt,
                    max_tokens,
                    sampler,
                    TreeDecodeOptions::default(),
                )
                .unwrap()
            };
            assert_eq!(out.tokens.len(), max_tokens);
            assert_eq!(target.kv_tokens.len(), prompt.len() + max_tokens - 1);
            total_accepted += out.stats.accepted_tokens;
            for &tok in &out.tokens {
                assert!(tok < vocab_size);
                counts[tok] += 1;
                total_tokens += 1;
            }
        }

        assert!(total_accepted > 0, "stochastic decoding should accept draft tokens");
        for v in 0..vocab_size {
            let emp = counts[v] as f64 / total_tokens as f64;
            assert!(
                (emp - expected_probs[v]).abs() < 0.025,
                "is_hydra={is_hydra} token {v}: empirical {emp:.4} != target {:.4}",
                expected_probs[v]
            );
        }
    }
}
