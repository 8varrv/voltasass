//! EAGLE-3 & EAGLE-3.1 (Multi-Layer Feature Fusion + Attention Drift Fix + Dynamic Draft Tree)
//! speculative drafting module compatible with `voltasass_engine::speculative::SpeculativeTarget`.

use std::cmp::Ordering;
use std::error::Error;
use std::time::{Duration, Instant};

use voltasass_engine::sampling::Sampler;
use voltasass_engine::speculative::{SpeculativeStats, SpeculativeTarget, VerificationMode};
use voltasass_engine::VerifyBatchOutput;

/// Configuration for EAGLE-3 / EAGLE-3.1 drafter architecture.
#[derive(Debug, Clone)]
pub struct Eagle3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    /// Reduced draft vocabulary size (`<= vocab_size`).
    pub draft_vocab_size: usize,
    /// Draft-to-target vocabulary mapping (`d2t[draft_id] = target_id`).
    /// If empty and `draft_vocab_size == vocab_size`, identity mapping is used.
    pub d2t: Vec<usize>,
    /// Target model auxiliary layer indices fused by `fuse_aux_features` (default: 3 layers: low/mid/high).
    pub aux_layer_ids: Vec<usize>,
    pub rms_eps: f32,
    /// EAGLE-3.1 toggle: apply independent RMSNorm (`model.fc_norm.{i}.weight`) to each auxiliary
    /// hidden state chunk before concatenation and `model.fc` projection.
    pub fc_norm: bool,
    /// EAGLE-3.1 toggle: feed post-RMSNorm (`model.norm`) output hidden state into both the next
    /// multi-step (TTT) draft iteration and `lm_head` to prevent attention drift.
    pub norm_output: bool,
    /// Maximum speculative draft depth.
    pub draft_depth: usize,
    /// Top-k branching factor per expansion in dynamic draft tree construction.
    pub tree_top_k: usize,
    /// Maximum number of nodes in the dynamic draft tree.
    pub max_tree_nodes: usize,
}

impl Default for Eagle3Config {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            vocab_size: 128,
            draft_vocab_size: 64,
            d2t: (0..64).map(|i| i * 2).collect(),
            aux_layer_ids: vec![2, 16, 30],
            rms_eps: 1e-6,
            fc_norm: true,
            norm_output: true,
            draft_depth: 4,
            tree_top_k: 3,
            max_tree_nodes: 16,
        }
    }
}

impl Eagle3Config {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err("hidden_size and intermediate_size must be > 0".into());
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err("num_heads, num_kv_heads, and head_dim must be > 0".into());
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err("num_heads must be divisible by num_kv_heads".into());
        }
        if self.num_heads * self.head_dim != self.hidden_size {
            return Err("num_heads * head_dim must equal hidden_size".into());
        }
        if self.vocab_size == 0 || self.draft_vocab_size == 0 {
            return Err("vocab_size and draft_vocab_size must be > 0".into());
        }
        if self.draft_vocab_size > self.vocab_size {
            return Err("draft_vocab_size cannot exceed vocab_size".into());
        }
        if self.d2t.is_empty() {
            if self.draft_vocab_size != self.vocab_size {
                return Err("d2t mapping is required when draft_vocab_size < vocab_size".into());
            }
        } else {
            if self.d2t.len() != self.draft_vocab_size {
                return Err("d2t.len() must equal draft_vocab_size".into());
            }
            if let Some(&bad) = self.d2t.iter().find(|&&tid| tid >= self.vocab_size) {
                return Err(format!("d2t target token {bad} out of vocab range {}", self.vocab_size));
            }
        }
        if self.aux_layer_ids.is_empty() {
            return Err("aux_layer_ids must not be empty".into());
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err("rms_eps must be finite and > 0".into());
        }
        if self.draft_depth == 0 || self.tree_top_k == 0 || self.max_tree_nodes == 0 {
            return Err("draft_depth, tree_top_k, and max_tree_nodes must be > 0".into());
        }
        Ok(())
    }

    /// Map a draft vocabulary token ID to the target model vocabulary ID.
    #[inline]
    pub fn map_draft_to_target(&self, draft_id: usize) -> usize {
        if self.d2t.is_empty() {
            draft_id
        } else {
            self.d2t[draft_id]
        }
    }

    /// Scatter a probability distribution over the reduced draft vocabulary into
    /// a full target-vocabulary probability vector of length `vocab_size`.
    pub fn map_draft_probs_to_target(&self, draft_probs: &[f64]) -> Result<Vec<f64>, String> {
        if draft_probs.len() != self.draft_vocab_size {
            return Err(format!(
                "expected {} draft probabilities, got {}",
                self.draft_vocab_size,
                draft_probs.len()
            ));
        }
        let mut target_probs = vec![0.0f64; self.vocab_size];
        for (draft_id, &p) in draft_probs.iter().enumerate() {
            let target_id = self.map_draft_to_target(draft_id);
            target_probs[target_id] += p;
        }
        Ok(target_probs)
    }

    /// Expected Safetensors tensor names compatible with vLLM / SGLang `LlamaEagle3DraftModel`.
    pub fn expected_weight_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        names.push("model.embed_tokens.weight".to_string());
        if self.fc_norm {
            for i in 0..self.aux_layer_ids.len() {
                names.push(format!("model.fc_norm.{i}.weight"));
            }
        }
        names.push("model.fc.weight".to_string());
        names.push("midlayer.input_proj.weight".to_string());
        names.push("midlayer.input_layernorm.weight".to_string());
        names.push("midlayer.self_attn.q_proj.weight".to_string());
        names.push("midlayer.self_attn.k_proj.weight".to_string());
        names.push("midlayer.self_attn.v_proj.weight".to_string());
        names.push("midlayer.self_attn.o_proj.weight".to_string());
        names.push("midlayer.post_attention_layernorm.weight".to_string());
        names.push("midlayer.mlp.gate_proj.weight".to_string());
        names.push("midlayer.mlp.up_proj.weight".to_string());
        names.push("midlayer.mlp.down_proj.weight".to_string());
        names.push("model.norm.weight".to_string());
        names.push("lm_head.weight".to_string());
        if !self.d2t.is_empty() || self.draft_vocab_size < self.vocab_size {
            names.push("d2t".to_string());
        }
        names
    }
}

/// Decoding strategy for `generate_eagle3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eagle3DecodeMode {
    /// Linear chain drafting of length `draft_depth`.
    Chain,
    /// Dynamic cumulative-log-probability draft tree followed by best-path extraction.
    DynamicTree,
}

/// Output of `Eagle3Drafter::draft_chain`.
#[derive(Debug, Clone)]
pub struct DraftChainResult {
    /// Proposed target-vocabulary token IDs.
    pub target_tokens: Vec<usize>,
    /// Proposed draft-vocabulary token IDs before `d2t` mapping.
    pub draft_tokens: Vec<usize>,
    /// Target-vocabulary probability distributions (populated only when stochastic sampling is used).
    pub target_probs: Vec<Vec<f64>>,
    /// L2 norm of the feedback hidden state at each draft step.
    pub hidden_norms: Vec<f32>,
    /// Feedback hidden state produced at the final step.
    pub last_hidden: Vec<f32>,
}

/// A single node in the dynamic cumulative-log-probability draft tree.
#[derive(Debug, Clone)]
pub struct DraftTreeNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub depth: usize,
    pub draft_token_id: usize,
    pub target_token_id: usize,
    pub token_log_prob: f64,
    pub cumulative_log_prob: f64,
    pub hidden: Vec<f32>,
    pub k_vec: Vec<f32>,
    pub v_vec: Vec<f32>,
}

/// Dynamic draft tree built by `Eagle3Drafter::draft_tree`.
#[derive(Debug, Clone)]
pub struct DraftTree {
    /// KV entry computed for the root input token before branching.
    pub root_k: Vec<f32>,
    pub root_v: Vec<f32>,
    pub root_hidden: Vec<f32>,
    pub nodes: Vec<DraftTreeNode>,
}

impl DraftTree {
    /// Maximum depth reached by any node in the tree.
    pub fn max_depth(&self) -> usize {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }

    /// Extract the highest-scoring path (preferring deepest reached depth, then highest
    /// cumulative log-probability) as target-vocabulary token IDs from depth 1 to leaf.
    pub fn best_path(&self) -> Vec<usize> {
        self.best_path_nodes()
            .into_iter()
            .map(|idx| self.nodes[idx].target_token_id)
            .collect()
    }

    /// Extract node indices along the optimal path from depth 1 to the selected leaf.
    pub fn best_path_nodes(&self) -> Vec<usize> {
        let Some(best_idx) = self
            .nodes
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.depth
                    .cmp(&b.depth)
                    .then_with(|| {
                        a.cumulative_log_prob
                            .partial_cmp(&b.cumulative_log_prob)
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|(idx, _)| idx)
        else {
            return Vec::new();
        };

        let mut path = Vec::new();
        let mut cursor = Some(best_idx);
        while let Some(idx) = cursor {
            path.push(idx);
            cursor = self.nodes[idx].parent;
        }
        path.reverse();
        path
    }
}

/// Complete output of `generate_eagle3`.
#[derive(Debug, Clone)]
pub struct Eagle3Output {
    pub tokens: Vec<usize>,
    pub decode_time: Duration,
    pub stats: SpeculativeStats,
}

/// Contiguous FP32 KV cache for the single-layer EAGLE-3 drafter with O(1) rollback.
#[derive(Debug, Clone)]
struct DraftKvCache {
    kv_dim: usize,
    len: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl DraftKvCache {
    fn new(kv_dim: usize) -> Self {
        Self {
            kv_dim,
            len: 0,
            k: Vec::new(),
            v: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, k_vec: &[f32], v_vec: &[f32]) {
        debug_assert_eq!(k_vec.len(), self.kv_dim);
        debug_assert_eq!(v_vec.len(), self.kv_dim);
        self.k.extend_from_slice(k_vec);
        self.v.extend_from_slice(v_vec);
        self.len += 1;
    }

    /// O(1) KV rollback (`Vec::truncate` on `Copy` `f32` only adjusts length without dropping or reallocating).
    #[inline]
    fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
            self.k.truncate(new_len * self.kv_dim);
            self.v.truncate(new_len * self.kv_dim);
        }
    }

    #[inline]
    fn k_at(&self, pos: usize) -> &[f32] {
        let start = pos * self.kv_dim;
        &self.k[start..start + self.kv_dim]
    }

    #[inline]
    fn v_at(&self, pos: usize) -> &[f32] {
        let start = pos * self.kv_dim;
        &self.v[start..start + self.kv_dim]
    }
}

/// Deterministic SplitMix64 PRNG for synthetic weight generation.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform value in `[-1.0, 1.0]`.
    fn next_signed_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn gen_matrix(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            out.push(self.next_signed_f32() * scale);
        }
        out
    }
}

/// L2 norm of a slice.
#[inline]
pub fn l2_norm(x: &[f32]) -> f32 {
    x.iter().map(|&v| v * v).sum::<f32>().sqrt()
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv_rms * w)
        .collect()
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    let mut y = vec![0.0f32; rows];
    for (r, out) in y.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (&wij, &xj) in row.iter().zip(x.iter()) {
            acc += wij * xj;
        }
        *out = acc;
    }
    y
}

fn apply_rope(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize) {
    let half = head_dim / 2;
    let theta = 10_000.0f32;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f32) / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos - x1 * sin;
            vec[base + i + half] = x0 * sin + x1 * cos;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rank_logits(logits: &[f32], k: usize, ranked: &mut Vec<(usize, f64)>) {
    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits
        .iter()
        .map(|&x| ((x as f64) - max_val).exp())
        .sum();
    let log_z = max_val + sum_exp.ln();
    ranked.clear();
    ranked.extend(logits.iter().enumerate().map(|(id, &x)| (id, x as f64 - log_z)));
    let order = |a: &(usize, f64), b: &(usize, f64)| {
        b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then_with(|| a.0.cmp(&b.0))
    };
    if log_z.is_finite() {
        if k < ranked.len() {
            ranked.select_nth_unstable_by(k, order);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(order);
    } else {
        // Preserve the original stable ordering for non-finite model output.
        ranked.sort_by(order);
        ranked.truncate(k);
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| {
            a.partial_cmp(b)
                .unwrap_or(Ordering::Equal)
                .then_with(|| ib.cmp(ia))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn sample_from_probs(probs: &[f64], sampler: &mut Sampler) -> usize {
    let mut u = sampler.next_f64();
    let mut last_nonzero = 0usize;
    for (id, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = id;
            if u < p {
                return id;
            }
            u -= p;
        }
    }
    last_nonzero
}

struct StepOutput {
    feedback_hidden: Vec<f32>,
    draft_logits: Vec<f32>,
    k_vec: Vec<f32>,
    v_vec: Vec<f32>,
}

/// EAGLE-3 / EAGLE-3.1 single-layer lightweight Transformer drafter.
pub struct Eagle3Drafter {
    config: Eagle3Config,
    embed_tokens: Vec<f32>,
    fc_norms: Vec<Vec<f32>>,
    fc_weight: Vec<f32>,
    input_proj: Vec<f32>,
    input_layernorm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    norm: Vec<f32>,
    lm_head: Vec<f32>,
    kv: DraftKvCache,
}

impl Eagle3Drafter {
    /// Deterministic synthetic drafter builder for testing and prototyping.
    pub fn new_synthetic(config: Eagle3Config, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = SplitMix64::new(seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let num_aux = config.aux_layer_ids.len();

        let scale = |fan_in: usize| (1.0f32 / (fan_in as f32).sqrt()) * 0.75;

        let embed_tokens = rng.gen_matrix(config.vocab_size, h, 0.5);
        let fc_norms = (0..num_aux).map(|_| vec![1.0f32; h]).collect();
        let fc_weight = rng.gen_matrix(h, num_aux * h, scale(num_aux * h));

        // Slightly amplified hidden projection + residual path exposes multi-step attention drift
        // when `norm_output == false`, while `norm_output == true` stabilizes norms at ~sqrt(H).
        let mut input_proj = rng.gen_matrix(h, 2 * h, scale(2 * h));
        for r in 0..h {
            // Identity-biased skip on the hidden half [h..2*h] so unnormalized hidden states compound.
            input_proj[r * (2 * h) + h + r] += 0.85;
        }

        let input_layernorm = vec![1.0f32; h];
        let q_proj = rng.gen_matrix(h, h, scale(h));
        let k_proj = rng.gen_matrix(kv_dim, h, scale(h));
        let v_proj = rng.gen_matrix(kv_dim, h, scale(h));
        let o_proj = rng.gen_matrix(h, h, scale(h));
        let post_attention_layernorm = vec![1.0f32; h];
        let gate_proj = rng.gen_matrix(inter, h, scale(h));
        let up_proj = rng.gen_matrix(inter, h, scale(h));
        let down_proj = rng.gen_matrix(h, inter, scale(inter));
        let norm = vec![1.0f32; h];
        let lm_head = rng.gen_matrix(config.draft_vocab_size, h, scale(h));

        Ok(Self {
            config,
            embed_tokens,
            fc_norms,
            fc_weight,
            input_proj,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            post_attention_layernorm,
            gate_proj,
            up_proj,
            down_proj,
            norm,
            lm_head,
            kv: DraftKvCache::new(kv_dim),
        })
    }

    #[inline]
    pub fn config(&self) -> &Eagle3Config {
        &self.config
    }

    /// Expected vLLM / SGLang `LlamaEagle3DraftModel` Safetensors weight names.
    pub fn expected_weight_names(&self) -> Vec<String> {
        self.config.expected_weight_names()
    }

    /// Current length of the draft KV cache.
    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    /// O(1) rollback of the draft KV cache to `new_len`.
    #[inline]
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.kv.truncate(new_len);
    }

    /// Reset the draft KV cache to empty in O(1).
    #[inline]
    pub fn reset_kv(&mut self) {
        self.kv.truncate(0);
    }

    /// Multi-layer feature fusion:
    /// - When `fc_norm == true` (EAGLE-3.1): applies independent RMSNorm (`model.fc_norm.{i}.weight`)
    ///   to each auxiliary hidden chunk before concatenation.
    /// - Concatenates chunks to `[num_aux * H]` and projects via `model.fc [H, num_aux * H]`.
    pub fn fuse_aux_features(&self, aux_hiddens: &[&[f32]]) -> Result<Vec<f32>, String> {
        let num_aux = self.config.aux_layer_ids.len();
        let h = self.config.hidden_size;
        if aux_hiddens.len() != num_aux {
            return Err(format!(
                "expected {} auxiliary hidden layers, got {}",
                num_aux,
                aux_hiddens.len()
            ));
        }
        let mut concat = Vec::with_capacity(num_aux * h);
        for (i, &chunk) in aux_hiddens.iter().enumerate() {
            if chunk.len() != h {
                return Err(format!(
                    "auxiliary layer {i} hidden length {} != hidden_size {h}",
                    chunk.len()
                ));
            }
            if self.config.fc_norm {
                let normed = rms_norm(chunk, &self.fc_norms[i], self.config.rms_eps);
                concat.extend_from_slice(&normed);
            } else {
                concat.extend_from_slice(chunk);
            }
        }
        Ok(matvec(&self.fc_weight, h, num_aux * h, &concat))
    }

    fn embed(&self, token_id: usize) -> Result<&[f32], String> {
        if token_id >= self.config.vocab_size {
            return Err(format!(
                "token_id {token_id} out of vocab range {}",
                self.config.vocab_size
            ));
        }
        let h = self.config.hidden_size;
        let start = token_id * h;
        Ok(&self.embed_tokens[start..start + h])
    }

    fn step_core(
        &self,
        token_id: usize,
        prev_hidden: &[f32],
        extra_kv: &[(&[f32], &[f32])],
    ) -> Result<StepOutput, String> {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let heads_per_kv = num_heads / num_kv_heads;

        if prev_hidden.len() != h {
            return Err(format!(
                "prev_hidden length {} != hidden_size {h}",
                prev_hidden.len()
            ));
        }

        // 1. concat(embed(token), hidden) -> input_proj [H, 2*H]
        let emb = self.embed(token_id)?;
        let mut concat = Vec::with_capacity(2 * h);
        concat.extend_from_slice(emb);
        concat.extend_from_slice(prev_hidden);
        let mut x = matvec(&self.input_proj, h, 2 * h, &concat);

        // 2. Pre-attention RMSNorm + QKV projections + RoPE
        let x_norm = rms_norm(&x, &self.input_layernorm, self.config.rms_eps);
        let mut q = matvec(&self.q_proj, h, h, &x_norm);
        let mut k = matvec(&self.k_proj, kv_dim, h, &x_norm);
        let v = matvec(&self.v_proj, kv_dim, h, &x_norm);

        let pos = self.kv.len() + extra_kv.len();
        apply_rope(&mut q, num_heads, head_dim, pos);
        apply_rope(&mut k, num_kv_heads, head_dim, pos);

        // 3. Causal GQA Self-Attention over (base KV + extra_kv + current (k, v))
        let total_kv = pos + 1;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let mut attn_concat = vec![0.0f32; h];
        let mut scores = vec![0.0f32; total_kv];

        for qh in 0..num_heads {
            let kvh = qh / heads_per_kv;
            let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
            let kv_off = kvh * head_dim;

            let mut max_score = f32::NEG_INFINITY;
            for (t, score_slot) in scores.iter_mut().enumerate() {
                let k_vec = if t < self.kv.len() {
                    self.kv.k_at(t)
                } else if t < pos {
                    extra_kv[t - self.kv.len()].0
                } else {
                    &k
                };
                let k_slice = &k_vec[kv_off..kv_off + head_dim];
                let mut dot = 0.0f32;
                for (&qi, &ki) in q_slice.iter().zip(k_slice.iter()) {
                    dot += qi * ki;
                }
                let s = dot * inv_sqrt_d;
                if s > max_score {
                    max_score = s;
                }
                *score_slot = s;
            }

            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0f32 / sum_exp.max(1e-12);

            let out_slice = &mut attn_concat[qh * head_dim..(qh + 1) * head_dim];
            for (t, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_sum;
                let v_vec = if t < self.kv.len() {
                    self.kv.v_at(t)
                } else if t < pos {
                    extra_kv[t - self.kv.len()].1
                } else {
                    &v
                };
                let v_slice = &v_vec[kv_off..kv_off + head_dim];
                for (o, &vi) in out_slice.iter_mut().zip(v_slice.iter()) {
                    *o += w * vi;
                }
            }
        }

        let attn_out = matvec(&self.o_proj, h, h, &attn_concat);
        for (xi, &ai) in x.iter_mut().zip(attn_out.iter()) {
            *xi += ai;
        }

        // 4. Post-attention RMSNorm + SwiGLU MLP + residual
        let x_norm2 = rms_norm(&x, &self.post_attention_layernorm, self.config.rms_eps);
        let gate = matvec(&self.gate_proj, inter, h, &x_norm2);
        let up = matvec(&self.up_proj, inter, h, &x_norm2);
        let swiglu: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        let mlp_out = matvec(&self.down_proj, h, inter, &swiglu);

        let mut raw_hidden = x;
        for (ri, &mi) in raw_hidden.iter_mut().zip(mlp_out.iter()) {
            *ri += mi;
        }

        // 5. Post-RMSNorm (`model.norm`) + `lm_head` + EAGLE-3.1 `norm_output` feedback toggle
        let normed_hidden = rms_norm(&raw_hidden, &self.norm, self.config.rms_eps);
        let draft_logits = matvec(
            &self.lm_head,
            self.config.draft_vocab_size,
            h,
            &normed_hidden,
        );
        let feedback_hidden = if self.config.norm_output {
            normed_hidden
        } else {
            raw_hidden
        };

        Ok(StepOutput {
            feedback_hidden,
            draft_logits,
            k_vec: k,
            v_vec: v,
        })
    }

    /// Execute one autoregressive drafter step, appending to the draft KV cache.
    /// Returns `(feedback_hidden, draft_logits)`.
    pub fn step_and_logits(
        &mut self,
        token_id: usize,
        prev_hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let out = self.step_core(token_id, prev_hidden, &[])?;
        self.kv.push(&out.k_vec, &out.v_vec);
        Ok((out.feedback_hidden, out.draft_logits))
    }

    /// Autoregressive chain drafting (`depth` tokens) using `lm_head` + `d2t` vocabulary mapping.
    pub fn draft_chain(
        &mut self,
        start_token: usize,
        start_hidden: &[f32],
        depth: usize,
        mut sampler: Option<&mut Sampler>,
    ) -> Result<DraftChainResult, String> {
        let stochastic = sampler
            .as_deref()
            .is_some_and(|s| s.temperature > 0.0);

        let mut target_tokens = Vec::with_capacity(depth);
        let mut draft_tokens = Vec::with_capacity(depth);
        let mut target_probs = Vec::with_capacity(if stochastic { depth } else { 0 });
        let mut hidden_norms = Vec::with_capacity(depth);

        let mut cur_token = start_token;
        let mut cur_hidden = start_hidden.to_vec();

        for _ in 0..depth {
            let (next_hidden, draft_logits) = self.step_and_logits(cur_token, &cur_hidden)?;
            hidden_norms.push(l2_norm(&next_hidden));

            let draft_id = if let Some(s) = sampler.as_deref_mut().filter(|s| s.temperature > 0.0) {
                let q_draft = s
                    .probabilities(&draft_logits)
                    .map_err(|e| e.to_string())?;
                let picked = sample_from_probs(&q_draft, s);
                let q_target = self.config.map_draft_probs_to_target(&q_draft)?;
                target_probs.push(q_target);
                picked
            } else {
                argmax(&draft_logits)
            };

            let target_id = self.config.map_draft_to_target(draft_id);
            draft_tokens.push(draft_id);
            target_tokens.push(target_id);

            cur_token = target_id;
            cur_hidden = next_hidden;
        }

        Ok(DraftChainResult {
            target_tokens,
            draft_tokens,
            target_probs,
            hidden_norms,
            last_hidden: cur_hidden,
        })
    }

    /// Build a dynamic cumulative-log-probability draft tree without mutating the base KV cache.
    pub fn draft_tree(
        &self,
        start_token: usize,
        start_hidden: &[f32],
    ) -> Result<DraftTree, String> {
        let root_step = self.step_core(start_token, start_hidden, &[])?;

        let top_k = self.config.tree_top_k.min(self.config.draft_vocab_size);
        let max_nodes = self.config.max_tree_nodes;

        let mut ranked = Vec::with_capacity(self.config.draft_vocab_size);
        rank_logits(&root_step.draft_logits, top_k, &mut ranked);

        let mut nodes: Vec<DraftTreeNode> = Vec::with_capacity(max_nodes);
        let mut frontier: Vec<usize> = Vec::new();

        for &(draft_id, lp) in &ranked {
            if nodes.len() >= max_nodes {
                break;
            }
            let id = nodes.len();
            nodes.push(DraftTreeNode {
                id,
                parent: None,
                depth: 1,
                draft_token_id: draft_id,
                target_token_id: self.config.map_draft_to_target(draft_id),
                token_log_prob: lp,
                cumulative_log_prob: lp,
                hidden: root_step.feedback_hidden.clone(),
                k_vec: Vec::new(),
                v_vec: Vec::new(),
            });
            frontier.push(id);
        }

        let mut ancestor_chain = Vec::new();
        struct Candidate {
            parent_id: usize,
            draft_id: usize,
            token_log_prob: f64,
            cumulative_log_prob: f64,
            feedback_idx: usize,
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut feedback = Vec::new();
        for depth in 2..=self.config.draft_depth {
            if frontier.is_empty() || nodes.len() >= max_nodes {
                break;
            }

            // Expand top-k frontier nodes by cumulative log probability.
            frontier.sort_by(|&a, &b| {
                nodes[b]
                    .cumulative_log_prob
                    .partial_cmp(&nodes[a].cumulative_log_prob)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            candidates.clear();
            feedback.clear();
            for &parent_id in &frontier {
                ancestor_chain.clear();
                let mut cur = nodes[parent_id].parent;
                while let Some(anc) = cur {
                    ancestor_chain.push(anc);
                    cur = nodes[anc].parent;
                }
                ancestor_chain.reverse();

                let mut extra_kv: Vec<(&[f32], &[f32])> = Vec::with_capacity(1 + ancestor_chain.len());
                extra_kv.push((&root_step.k_vec, &root_step.v_vec));
                for &anc in &ancestor_chain {
                    extra_kv.push((&nodes[anc].k_vec, &nodes[anc].v_vec));
                }

                let parent_tok = nodes[parent_id].target_token_id;
                let parent_hidden = &nodes[parent_id].hidden;
                let parent_cum = nodes[parent_id].cumulative_log_prob;

                let step = self.step_core(parent_tok, parent_hidden, &extra_kv)?;
                nodes[parent_id].k_vec = step.k_vec;
                nodes[parent_id].v_vec = step.v_vec;

                rank_logits(&step.draft_logits, top_k, &mut ranked);
                let feedback_idx = feedback.len();
                feedback.push(step.feedback_hidden);
                for &(draft_id, lp) in &ranked {
                    candidates.push(Candidate {
                        parent_id,
                        draft_id,
                        token_log_prob: lp,
                        cumulative_log_prob: parent_cum + lp,
                        feedback_idx,
                    });
                }
            }

            let order = |a: &Candidate, b: &Candidate| {
                b.cumulative_log_prob
                    .partial_cmp(&a.cumulative_log_prob)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.parent_id.cmp(&b.parent_id))
                    .then_with(|| a.draft_id.cmp(&b.draft_id))
            };
            let budget = (max_nodes - nodes.len()).min(top_k);
            if candidates.iter().all(|c| c.cumulative_log_prob.is_finite()) {
                if budget < candidates.len() {
                    candidates.select_nth_unstable_by(budget, order);
                    candidates.truncate(budget);
                }
                candidates.sort_unstable_by(order);
            } else {
                candidates.sort_by(order);
                candidates.truncate(budget);
            }

            frontier.clear();
            for cand in &candidates {
                let id = nodes.len();
                nodes.push(DraftTreeNode {
                    id,
                    parent: Some(cand.parent_id),
                    depth,
                    draft_token_id: cand.draft_id,
                    target_token_id: self.config.map_draft_to_target(cand.draft_id),
                    token_log_prob: cand.token_log_prob,
                    cumulative_log_prob: cand.cumulative_log_prob,
                    hidden: feedback[cand.feedback_idx].clone(),
                    k_vec: Vec::new(),
                    v_vec: Vec::new(),
                });
                frontier.push(id);
            }
        }

        Ok(DraftTree {
            root_k: root_step.k_vec,
            root_v: root_step.v_vec,
            root_hidden: root_step.feedback_hidden,
            nodes,
        })
    }
}

/// Integrated EAGLE-3 / EAGLE-3.1 speculative decoding loop for any `SpeculativeTarget`.
///
/// Generates `max_tokens` new tokens starting from `(initial_token, initial_pos)` using
/// multi-layer auxiliary feature fusion, lossless target verification (Greedy or Stochastic),
/// and O(1) draft KV cache rollback.
pub fn generate_eagle3<T: SpeculativeTarget>(
    target: &mut T,
    drafter: &mut Eagle3Drafter,
    initial_token: usize,
    initial_pos: usize,
    initial_aux_hiddens: &[&[f32]],
    max_tokens: usize,
    mode: Eagle3DecodeMode,
    mut sampler: Sampler,
) -> Result<Eagle3Output, Box<dyn Error>> {
    sampler.validate()?;
    if target.vocabulary_size() != drafter.config().vocab_size {
        return Err("target and drafter vocab_size mismatch".into());
    }
    if max_tokens == 0 {
        return Ok(Eagle3Output {
            tokens: Vec::new(),
            decode_time: Duration::ZERO,
            stats: SpeculativeStats::default(),
        });
    }

    let greedy = sampler.temperature == 0.0;
    let h = drafter.config().hidden_size;
    let mut cur_hidden = drafter.fuse_aux_features(initial_aux_hiddens)?;
    let mut last_token = initial_token;
    let mut pos = initial_pos;

    let mut out = Vec::with_capacity(max_tokens);
    let mut stats = SpeculativeStats::default();
    let mut verify_in = Vec::new();
    let mut vout = VerifyBatchOutput::default();
    let mut target_probs = Vec::new();

    let t_start = Instant::now();
    while out.len() < max_tokens {
        let remaining = max_tokens - out.len();
        let max_k = remaining
            .saturating_sub(1)
            .min(drafter.config().draft_depth);
        let base_kv_len = drafter.kv_len();

        if max_k == 0 {
            verify_in.clear();
            verify_in.push(last_token);
            let vmode = if greedy {
                VerificationMode::Greedy
            } else {
                VerificationMode::Stochastic {
                    sampler: &mut sampler,
                    draft_probabilities: None,
                    probabilities: &mut target_probs,
                }
            };
            let (_, bonus) = target.verify_proposal(&verify_in, pos, true, vmode, &mut vout)?;
            out.push(bonus);
            stats.verify_steps += 1;
            let (next_h, _) = drafter.step_and_logits(last_token, &cur_hidden)?;
            cur_hidden = if vout.hidden_states.len() >= h {
                vout.hidden_states[..h].to_vec()
            } else {
                next_h
            };
            last_token = bonus;
            pos += 1;
            continue;
        }

        match mode {
            Eagle3DecodeMode::Chain => {
                let chain = drafter.draft_chain(
                    last_token,
                    &cur_hidden,
                    max_k,
                    if greedy { None } else { Some(&mut sampler) },
                )?;
                let k = chain.target_tokens.len();

                verify_in.clear();
                verify_in.reserve(k + 1);
                verify_in.push(last_token);
                verify_in.extend_from_slice(&chain.target_tokens);

                let vmode = if greedy {
                    VerificationMode::Greedy
                } else {
                    VerificationMode::Stochastic {
                        sampler: &mut sampler,
                        draft_probabilities: Some(&chain.target_probs),
                        probabilities: &mut target_probs,
                    }
                };
                let (accepted, bonus) =
                    target.verify_proposal(&verify_in, pos, true, vmode, &mut vout)?;

                stats.draft_tokens += k;
                stats.accepted_tokens += accepted;
                stats.verify_steps += 1;

                for &tok in &chain.target_tokens[..accepted] {
                    if out.len() < max_tokens {
                        out.push(tok);
                    }
                }
                if out.len() < max_tokens {
                    out.push(bonus);
                }

                // O(1) draft KV rollback for rejected tokens, or 1-step sync when all `k` accepted.
                let committed = 1 + accepted;
                if accepted < k {
                    drafter.truncate_kv(base_kv_len + committed);
                } else if k > 0 {
                    let _ = drafter.step_and_logits(chain.target_tokens[k - 1], &chain.last_hidden)?;
                }

                cur_hidden = if vout.hidden_states.len() >= (accepted + 1) * h {
                    vout.hidden_states[accepted * h..(accepted + 1) * h].to_vec()
                } else {
                    chain.last_hidden
                };
                last_token = bonus;
                pos += committed;
            }
            Eagle3DecodeMode::DynamicTree => {
                let tree = drafter.draft_tree(last_token, &cur_hidden)?;
                let mut best_nodes = tree.best_path_nodes();
                best_nodes.truncate(max_k);
                let draft_tokens: Vec<usize> = best_nodes
                    .iter()
                    .map(|&idx| tree.nodes[idx].target_token_id)
                    .collect();
                let k = draft_tokens.len();

                verify_in.clear();
                verify_in.reserve(k + 1);
                verify_in.push(last_token);
                verify_in.extend_from_slice(&draft_tokens);

                // Optimal tree path is deterministic, so point-mass rejection sampling (`None`)
                // guarantees 100% lossless target distribution equivalence in stochastic mode.
                let vmode = if greedy {
                    VerificationMode::Greedy
                } else {
                    VerificationMode::Stochastic {
                        sampler: &mut sampler,
                        draft_probabilities: None,
                        probabilities: &mut target_probs,
                    }
                };
                let (accepted, bonus) =
                    target.verify_proposal(&verify_in, pos, true, vmode, &mut vout)?;

                stats.draft_tokens += k;
                stats.accepted_tokens += accepted;
                stats.verify_steps += 1;

                for &tok in &draft_tokens[..accepted] {
                    if out.len() < max_tokens {
                        out.push(tok);
                    }
                }
                if out.len() < max_tokens {
                    out.push(bonus);
                }

                // Commit accepted KV prefix from the tree and enforce exact O(1) rollback bound.
                drafter.kv.push(&tree.root_k, &tree.root_v);
                let mut fallback_hidden = tree.root_hidden.clone();
                for &node_idx in best_nodes.iter().take(accepted) {
                    let node = &tree.nodes[node_idx];
                    if !node.k_vec.is_empty() {
                        drafter.kv.push(&node.k_vec, &node.v_vec);
                        fallback_hidden = node.hidden.clone();
                    } else {
                        let (next_h, _) =
                            drafter.step_and_logits(node.target_token_id, &node.hidden)?;
                        fallback_hidden = next_h;
                    }
                }
                let committed = 1 + accepted;
                drafter.truncate_kv(base_kv_len + committed);

                cur_hidden = if vout.hidden_states.len() >= (accepted + 1) * h {
                    vout.hidden_states[accepted * h..(accepted + 1) * h].to_vec()
                } else {
                    fallback_hidden
                };
                last_token = bonus;
                pos += committed;
            }
        }
    }

    let decode_time = t_start.elapsed();
    stats.generated_tokens = out.len();
    stats.acceptance_rate = if stats.draft_tokens == 0 {
        0.0
    } else {
        stats.accepted_tokens as f64 / stats.draft_tokens as f64
    };
    stats.avg_tokens_per_step = if stats.verify_steps == 0 {
        0.0
    } else {
        stats.generated_tokens as f64 / stats.verify_steps as f64
    };
    stats.decode_tok_s = if stats.generated_tokens == 0 || decode_time.as_secs_f64() == 0.0 {
        0.0
    } else {
        stats.generated_tokens as f64 / decode_time.as_secs_f64()
    };

    Ok(Eagle3Output {
        tokens: out,
        decode_time,
        stats,
    })
}
