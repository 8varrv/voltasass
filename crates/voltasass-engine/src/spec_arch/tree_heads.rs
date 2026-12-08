//! Generic Tree Attention verification infrastructure (`DraftTree`),
//! Medusa parallel multi-head drafter, and Hydra sequentially-dependent
//! multi-head drafter (arXiv:2402.05109).

use std::error::Error;
use std::time::Instant;
use voltasass_engine::sampling::Sampler;
use voltasass_engine::speculative::{
    verify_greedy, SpeculativeStats, SpeculativeTarget, VerificationMode,
};
use voltasass_engine::VerifyBatchOutput;

/// A single node inside a [`DraftTree`].
///
/// Index `0` is always the root (last committed token) with `parent == None`
/// and `depth == 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeNode {
    pub token_id: usize,
    pub parent: Option<usize>,
    pub depth: usize,
    pub score: f64,
}

/// Arbitrary branching draft tree rooted at the last committed token.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftTree {
    nodes: Vec<TreeNode>,
}

impl DraftTree {
    /// Create a new draft tree containing only the root node (committed token).
    pub fn new(root_token: usize) -> Self {
        Self {
            nodes: vec![TreeNode {
                token_id: root_token,
                parent: None,
                depth: 0,
                score: 0.0,
            }],
        }
    }

    /// Append a child node under `parent` and return its new node index.
    pub fn add_node(
        &mut self,
        parent: usize,
        token_id: usize,
        score: f64,
    ) -> Result<usize, String> {
        let parent_node = self
            .nodes
            .get(parent)
            .ok_or_else(|| format!("parent index {parent} out of bounds (len {})", self.nodes.len()))?;
        if !score.is_finite() {
            return Err("tree node score must be finite".to_string());
        }
        let depth = parent_node.depth + 1;
        let idx = self.nodes.len();
        self.nodes.push(TreeNode {
            token_id,
            parent: Some(parent),
            depth,
            score,
        });
        Ok(idx)
    }

    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Token IDs in node-index order (length `N`).
    pub fn token_ids(&self) -> Vec<usize> {
        self.nodes.iter().map(|n| n.token_id).collect()
    }

    /// Maximum depth in the tree (`0` if only the root is present).
    pub fn max_depth(&self) -> usize {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }

    /// Direct children indices of `node_idx` in ascending index order.
    pub fn children(&self, node_idx: usize) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.parent == Some(node_idx)).then_some(i))
            .collect()
    }

    /// Ancestor chain from root (`0`) down to `node_idx` inclusive.
    pub fn ancestors(&self, node_idx: usize) -> Vec<usize> {
        let Some(node) = self.nodes.get(node_idx) else { return Vec::new() };
        let mut chain = Vec::with_capacity(node.depth + 1);
        let mut cur = Some(node_idx);
        while let Some(idx) = cur {
            if idx >= self.nodes.len() {
                break;
            }
            chain.push(idx);
            cur = self.nodes[idx].parent;
        }
        chain.reverse();
        chain
    }

    /// 2D Tree Attention mask (`N x N`) where `mask[i][j]` is `true` iff
    /// node `j` lies on the ancestor chain of node `i` (including `i == j`).
    pub fn attention_mask(&self) -> Vec<Vec<bool>> {
        let n = self.nodes.len();
        let mut mask: Vec<Vec<bool>> = Vec::with_capacity(n);
        for (i, node) in self.nodes.iter().enumerate() {
            let mut row = vec![false; n];
            if let Some(parent) = node.parent {
                // In insertion order every ancestor lies at or before the parent.
                row[..=parent].copy_from_slice(&mask[parent][..=parent]);
            }
            row[i] = true;
            mask.push(row);
        }
        mask
    }

    /// Relative position offsets from the root for RoPE / positional indexing.
    /// Root has offset `0`; a node at depth `d` has offset `d`.
    pub fn position_offsets(&self) -> Vec<usize> {
        self.nodes.iter().map(|n| n.depth).collect()
    }

    /// Return all root-to-leaf node-index paths, ordered by leaf score descending
    /// (tie-broken by greater depth, then smaller leaf index).
    pub fn all_chains(&self) -> Vec<Vec<usize>> {
        let mut leaves: Vec<_> = self.leaves().collect();
        leaves.sort_unstable_by(|&a, &b| self.leaf_order(a, b));
        leaves.into_iter().map(|leaf| self.ancestors(leaf)).collect()
    }

    fn leaves(&self) -> impl Iterator<Item = usize> {
        let mut has_child = vec![false; self.len()];
        for parent in self.nodes.iter().filter_map(|node| node.parent) {
            has_child[parent] = true;
        }
        has_child.into_iter().enumerate().filter_map(|(i, flag)| (!flag).then_some(i))
    }

    fn leaf_order(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.nodes[b].score.total_cmp(&self.nodes[a].score)
            .then_with(|| self.nodes[b].depth.cmp(&self.nodes[a].depth))
            .then_with(|| a.cmp(&b))
    }

    /// Extract the highest-scoring root-to-leaf chain (node indices starting at `0`).
    pub fn best_chain(&self) -> Vec<usize> {
        self.leaves().min_by(|&a, &b| self.leaf_order(a, b))
            .map(|leaf| self.ancestors(leaf)).unwrap_or_default()
    }

    /// Token IDs along `best_chain()` (starting with the root token).
    pub fn best_chain_tokens(&self) -> Vec<usize> {
        self.best_chain()
            .into_iter()
            .map(|idx| self.nodes[idx].token_id)
            .collect()
    }
}

/// Outcome of verifying a [`DraftTree`] against target predictions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyResult {
    /// Accepted node indices from root (`0`) along the winning path.
    /// Length is `1 + accepted_tokens.len()`.
    pub accepted_node_indices: Vec<usize>,
    /// Accepted draft tokens excluding the root token.
    pub accepted_tokens: Vec<usize>,
    /// Target's bonus (or correction) token predicted at the final accepted node.
    pub bonus_token: usize,
}

impl TreeVerifyResult {
    /// All newly emitted tokens: `accepted_tokens` followed by `bonus_token`.
    pub fn emitted_tokens(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.accepted_tokens.len() + 1);
        out.extend_from_slice(&self.accepted_tokens);
        out.push(self.bonus_token);
        out
    }
}

/// In-place KV cache compaction plan to pack only the accepted tree path
/// into contiguous slots `start_pos..start_pos + accepted_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCompactionPlan {
    pub start_pos: usize,
    pub accepted_len: usize,
    /// Ordered `(src_slot, dst_slot)` copy operations safe for sequential in-place execution.
    pub copies: Vec<(usize, usize)>,
    pub new_kv_len: usize,
}

impl KvCompactionPlan {
    /// Build a compaction plan for `accepted_node_indices` evaluated at `start_pos`.
    ///
    /// Node indices must be strictly increasing (topological root-to-descendant order),
    /// ensuring `src_slot >= dst_slot` so sequential copies never clobber unread slots.
    pub fn from_accepted_nodes(
        start_pos: usize,
        accepted_node_indices: &[usize],
    ) -> Result<Self, String> {
        if accepted_node_indices.is_empty() {
            return Err("accepted_node_indices must contain at least the root node".to_string());
        }
        for w in accepted_node_indices.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "accepted_node_indices must be strictly increasing, got {} then {}",
                    w[0], w[1]
                ));
            }
        }
        // Strictly increasing indices agree with their destination offsets for
        // one initial prefix. Once an index skips a slot, all later rows move.
        start_pos.checked_add(*accepted_node_indices.last().unwrap())
            .ok_or_else(|| "src_slot overflow".to_string())?;
        let first_move = accepted_node_indices.iter().enumerate()
            .position(|(i, &node)| i != node).unwrap_or(accepted_node_indices.len());
        let mut copies = Vec::with_capacity(accepted_node_indices.len() - first_move);
        for (i, &node_idx) in accepted_node_indices[first_move..].iter().enumerate() {
            let src_slot = start_pos + node_idx;
            copies.push((src_slot, start_pos + (first_move + i)));
        }
        let accepted_len = accepted_node_indices.len();
        let new_kv_len = start_pos
            .checked_add(accepted_len)
            .ok_or_else(|| "new_kv_len overflow".to_string())?;
        Ok(Self {
            start_pos,
            accepted_len,
            copies,
            new_kv_len,
        })
    }

    /// Apply this compaction plan in-place to a slice representing KV cache slots.
    pub fn apply_to_slice<T: Copy>(&self, slots: &mut [T]) -> Result<(), String> {
        for &(src, dst) in &self.copies {
            if src >= slots.len() || dst >= slots.len() {
                return Err(format!(
                    "copy ({src} -> {dst}) out of bounds for slice len {}",
                    slots.len()
                ));
            }
            slots[dst] = slots[src];
        }
        Ok(())
    }
}

/// Greedy tree verification: walk from root (`0`), following any child whose
/// `token_id` matches `target_argmax_per_node[cur]`, until no child matches.
/// Returns the longest accepted path and the final bonus token.
pub fn verify_tree_greedy(
    tree: &DraftTree,
    target_argmax_per_node: &[usize],
) -> Result<TreeVerifyResult, String> {
    if tree.is_empty() {
        return Err("cannot verify an empty DraftTree".to_string());
    }
    if target_argmax_per_node.len() != tree.len() {
        return Err(format!(
            "target_argmax_per_node length {} != tree node count {}",
            target_argmax_per_node.len(),
            tree.len()
        ));
    }

    let nodes = tree.nodes();
    let mut accepted_node_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;

    loop {
        let target_tok = target_argmax_per_node[cur];
        let mut matching_child: Option<usize> = None;
        for child_idx in tree.children(cur) {
            if nodes[child_idx].token_id == target_tok {
                matching_child = match matching_child {
                    None => Some(child_idx),
                    Some(prev) => {
                        if nodes[child_idx].score > nodes[prev].score {
                            Some(child_idx)
                        } else {
                            Some(prev)
                        }
                    }
                };
            }
        }
        match matching_child {
            Some(next_idx) => {
                accepted_node_indices.push(next_idx);
                accepted_tokens.push(target_tok);
                cur = next_idx;
            }
            None => {
                return Ok(TreeVerifyResult {
                    accepted_node_indices,
                    accepted_tokens,
                    bonus_token: target_tok,
                });
            }
        }
    }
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

/// Exact lossless stochastic rejection sampling on an arbitrary branching [`DraftTree`]
/// (SpecInfer multi-branch residual rejection sampling).
///
/// - `target_probs_per_node[i]`: normalized target distribution `p` at tree node `i`.
/// - `draft_probs_per_node[c]`: normalized draft distribution `q` from which child node `c`
///   was proposed (index `0` is unused for the committed root).
pub fn verify_tree_stochastic(
    tree: &DraftTree,
    target_probs_per_node: &[Vec<f64>],
    draft_probs_per_node: &[Vec<f64>],
    sampler: &mut Sampler,
) -> Result<TreeVerifyResult, String> {
    if tree.is_empty() {
        return Err("cannot verify an empty DraftTree".to_string());
    }
    if target_probs_per_node.len() != tree.len() || draft_probs_per_node.len() != tree.len() {
        return Err(format!(
            "probability table lengths ({}, {}) must match tree node count {}",
            target_probs_per_node.len(),
            draft_probs_per_node.len(),
            tree.len()
        ));
    }

    let nodes = tree.nodes();
    let mut accepted_node_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;

    loop {
        let target_p = &target_probs_per_node[cur];
        if target_p.is_empty() {
            return Err(format!("empty target probability vector at node {cur}"));
        }
        let vocab = target_p.len();
        let children = tree.children(cur);
        if children.is_empty() {
            let bonus_token = sample_from_probs(target_p, sampler);
            return Ok(TreeVerifyResult {
                accepted_node_indices,
                accepted_tokens,
                bonus_token,
            });
        }

        let mut residual_p = target_p.clone();
        let mut accepted_child: Option<usize> = None;

        for &child_idx in &children {
            let q = &draft_probs_per_node[child_idx];
            if q.len() != vocab {
                return Err(format!(
                    "draft probability length {} != vocab {} at node {child_idx}",
                    q.len(),
                    vocab
                ));
            }
            let tok = nodes[child_idx].token_id;
            let p_tok = residual_p.get(tok).copied().unwrap_or(0.0);
            let q_tok = q.get(tok).copied().unwrap_or(0.0);
            let accept_prob = if q_tok <= 0.0 {
                0.0
            } else {
                (p_tok / q_tok).min(1.0)
            };

            if sampler.next_f64() < accept_prob {
                accepted_child = Some(child_idx);
                break;
            }

            // Update residual distribution: p' <- norm(max(0, p' - q)).
            let mut mass = 0.0f64;
            for v in 0..vocab {
                let diff = (residual_p[v] - q[v]).max(0.0);
                residual_p[v] = diff;
                mass += diff;
            }
            if mass > 0.0 {
                for p in &mut residual_p {
                    *p /= mass;
                }
            } else {
                // Zero residual mass: fall back to the original target distribution at `cur`.
                residual_p.copy_from_slice(target_p);
            }
        }

        match accepted_child {
            Some(next_idx) => {
                accepted_node_indices.push(next_idx);
                accepted_tokens.push(nodes[next_idx].token_id);
                cur = next_idx;
            }
            None => {
                let bonus_token = sample_from_probs(&residual_p, sampler);
                return Ok(TreeVerifyResult {
                    accepted_node_indices,
                    accepted_tokens,
                    bonus_token,
                });
            }
        }
    }
}

/// Verify the highest-scoring chain of `tree` against a generic 1D [`SpeculativeTarget`].
pub fn verify_tree_best_chain_with_target<T: SpeculativeTarget>(
    target: &mut T,
    tree: &DraftTree,
    start_pos: usize,
    need_hidden: bool,
    mode: VerificationMode<'_>,
    out: &mut VerifyBatchOutput,
) -> Result<TreeVerifyResult, Box<dyn Error>> {
    let chain = tree.best_chain();
    if chain.is_empty() {
        return Err("cannot verify an empty DraftTree".into());
    }
    let nodes = tree.nodes();
    let inputs: Vec<usize> = chain.iter().map(|&idx| nodes[idx].token_id).collect();
    let (accepted, bonus_token) =
        target.verify_proposal(&inputs, start_pos, need_hidden, mode, out)?;
    let accepted_node_indices = chain[..=accepted].to_vec();
    let accepted_tokens = inputs[1..=accepted].to_vec();
    Ok(TreeVerifyResult {
        accepted_node_indices,
        accepted_tokens,
        bonus_token,
    })
}

/// Probe all root-to-leaf chains of `tree` on a generic 1D [`SpeculativeTarget`]
/// (greedy mode) and commit the longest accepted path to the target KV cache.
pub fn verify_tree_multi_path_greedy<T: SpeculativeTarget>(
    target: &mut T,
    tree: &DraftTree,
    start_pos: usize,
    need_hidden: bool,
    out: &mut VerifyBatchOutput,
) -> Result<TreeVerifyResult, Box<dyn Error>> {
    let chains = tree.all_chains();
    if chains.is_empty() {
        return Err("cannot verify an empty DraftTree".into());
    }
    let nodes = tree.nodes();
    let mut best_chain_idx = 0usize;
    let mut best_accepted = 0usize;
    let mut best_bonus = 0usize;
    let mut has_best = false;
    let last_idx = chains.len() - 1;

    for (ci, chain) in chains.iter().enumerate() {
        let inputs: Vec<usize> = chain.iter().map(|&idx| nodes[idx].token_id).collect();
        target.verify_rows(&inputs, start_pos, false, need_hidden, out)?;
        if out.greedy_tokens.len() != inputs.len() {
            target.settle_rows(start_pos, 0, inputs.len())?;
            return Err("mismatched greedy verification shape".into());
        }
        let (accepted, bonus) = verify_greedy(&inputs[1..], &out.greedy_tokens);
        if !has_best || accepted > best_accepted {
            best_chain_idx = ci;
            best_accepted = accepted;
            best_bonus = bonus;
            has_best = true;
        }
        if ci != last_idx {
            target.settle_rows(start_pos, 0, inputs.len())?;
        }
    }

    let winning_chain = &chains[best_chain_idx];
    let winning_inputs: Vec<usize> = winning_chain
        .iter()
        .map(|&idx| nodes[idx].token_id)
        .collect();
    if best_chain_idx != last_idx {
        let last_len = chains[last_idx].len();
        target.settle_rows(start_pos, 0, last_len)?;
        target.verify_rows(&winning_inputs, start_pos, false, need_hidden, out)?;
    }
    target.settle_rows(start_pos, best_accepted + 1, winning_inputs.len())?;

    Ok(TreeVerifyResult {
        accepted_node_indices: winning_chain[..=best_accepted].to_vec(),
        accepted_tokens: winning_inputs[1..=best_accepted].to_vec(),
        bonus_token: best_bonus,
    })
}

// ---------------------------------------------------------------------------
// Deterministic synthetic math helpers
// ---------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform value in `[-1.0, 1.0)`.
    fn next_signed_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) * 2f64.powi(-53);
        (u * 2.0 - 1.0) as f32
    }

    fn matrix(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            out.push(self.next_signed_f32() * scale);
        }
        out
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(weight.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &weight[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            acc += w * xv;
        }
        *dst = acc;
    }
}

fn log_softmax_f64(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits
        .iter()
        .map(|&x| ((x as f64) - max_v).exp())
        .sum();
    let log_z = max_v + sum_exp.ln();
    logits.iter().map(|&x| (x as f64) - log_z).collect()
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs: Vec<f64> = logits
        .iter()
        .map(|&x| ((x as f64) - max_v).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}

fn top_k_candidates(log_probs: &[f64], top_k: usize) -> Vec<(usize, f64)> {
    let mut items: Vec<(usize, f64)> = log_probs
        .iter()
        .enumerate()
        .filter(|(_, &lp)| lp.is_finite())
        .map(|(id, &lp)| (id, lp))
        .collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(top_k.max(1).min(items.len()));
    items
}

/// Residual MLP block: `ResBlock(x) = x + SiLU(W_1 x + b_1)`.
#[derive(Debug, Clone)]
struct ResBlock {
    hidden_size: usize,
    weight: Vec<f32>, // [hidden_size, hidden_size]
    bias: Vec<f32>,   // [hidden_size]
}

impl ResBlock {
    fn new_synthetic(hidden_size: usize, rng: &mut SplitMix64) -> Self {
        let scale = 1.0 / (hidden_size as f32).sqrt();
        let weight = rng.matrix(hidden_size, hidden_size, scale * 0.5);
        let bias = rng.matrix(hidden_size, 1, 0.05);
        Self {
            hidden_size,
            weight,
            bias,
        }
    }

    fn forward_into(&self, x: &[f32], scratch: &mut [f32], out: &mut [f32]) {
        matvec(&self.weight, self.hidden_size, self.hidden_size, x, scratch);
        for i in 0..self.hidden_size {
            out[i] = x[i] + silu(scratch[i] + self.bias[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Medusa: Parallel Multi-Head Draft Module
// ---------------------------------------------------------------------------

/// Configuration for [`MedusaHeads`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MedusaConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
}

impl MedusaConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.vocab_size == 0 || self.num_heads == 0 {
            return Err(
                "MedusaConfig requires non-zero hidden_size, vocab_size, and num_heads".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct MedusaHead {
    layers: Vec<ResBlock>,
    lm_head: Vec<f32>, // [vocab_size, hidden_size]
}

impl MedusaHead {
    fn forward(&self, hidden: &[f32], vocab_size: usize) -> Vec<f32> {
        let h = hidden.len();
        let mut cur = hidden.to_vec();
        let mut next = vec![0.0f32; h];
        let mut scratch = vec![0.0f32; h];
        for layer in &self.layers {
            layer.forward_into(&cur, &mut scratch, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }
        let mut logits = vec![0.0f32; vocab_size];
        matvec(&self.lm_head, vocab_size, h, &cur, &mut logits);
        logits
    }
}

/// Parallel Medusa multi-head drafter: `num_heads` independent residual MLP
/// heads predicting positions `t+2 .. t+1+num_heads` from a single hidden state.
#[derive(Debug, Clone)]
pub struct MedusaHeads {
    config: MedusaConfig,
    heads: Vec<MedusaHead>,
}

impl MedusaHeads {
    /// Build a deterministic synthetic Medusa module for testing and benchmarking.
    pub fn new_synthetic(config: MedusaConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = SplitMix64::new(seed ^ 0x4d45_4455_5341_0001);
        let lm_scale = 1.0 / (config.hidden_size as f32).sqrt();
        let mut heads = Vec::with_capacity(config.num_heads);
        for _ in 0..config.num_heads {
            let mut layers = Vec::with_capacity(config.num_layers);
            for _ in 0..config.num_layers {
                layers.push(ResBlock::new_synthetic(config.hidden_size, &mut rng));
            }
            let lm_head = rng.matrix(config.vocab_size, config.hidden_size, lm_scale);
            heads.push(MedusaHead { layers, lm_head });
        }
        Ok(Self { config, heads })
    }

    pub fn config(&self) -> &MedusaConfig {
        &self.config
    }

    /// Expected Safetensors tensor names for loading real Medusa checkpoints.
    pub fn expected_weight_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(
            self.config.num_heads * (self.config.num_layers * 2 + 1),
        );
        for h in 0..self.config.num_heads {
            for l in 0..self.config.num_layers {
                names.push(format!("medusa_head.{h}.layers.{l}.linear.weight"));
                names.push(format!("medusa_head.{h}.layers.{l}.linear.bias"));
            }
            names.push(format!("medusa_head.{h}.lm_head.weight"));
        }
        names
    }

    /// Run all `num_heads` parallel heads on a single hidden vector `[hidden_size]`.
    pub fn forward_logits(&self, hidden: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        if hidden.len() != self.config.hidden_size {
            return Err(format!(
                "hidden length {} != configured hidden_size {}",
                hidden.len(),
                self.config.hidden_size
            ));
        }
        let logits = self
            .heads
            .iter()
            .map(|head| head.forward(hidden, self.config.vocab_size))
            .collect();
        Ok(logits)
    }

    /// Predict the top-1 draft chain and full probability distributions per head.
    pub fn draft_chain(
        &self,
        hidden: &[f32],
        max_steps: usize,
        mut sampler: Option<&mut Sampler>,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String> {
        let all_logits = self.forward_logits(hidden)?;
        let steps = max_steps.min(self.config.num_heads);
        let mut tokens = Vec::with_capacity(steps);
        let mut probs = Vec::with_capacity(steps);
        for logits in all_logits.iter().take(steps) {
            let dist = if let Some(s) = sampler.as_deref() {
                s.probabilities(logits).map_err(|e| e.to_string())?
            } else {
                softmax_f64(logits)
            };
            let tok = if let Some(s) = sampler.as_deref_mut() {
                sample_from_probs(&dist, s)
            } else {
                top_k_candidates(&log_softmax_f64(logits), 1)[0].0
            };
            tokens.push(tok);
            probs.push(dist);
        }
        Ok((tokens, probs))
    }

    /// Build a pruned Cartesian-product [`DraftTree`] from one hidden state.
    ///
    /// At each depth `d = 1..=num_heads`, every frontier node is expanded with
    /// the top-`top_k` candidates of head `d - 1`, scored by cumulative log-prob,
    /// and pruned so total tree size never exceeds `max_nodes` (including root).
    pub fn draft_tree(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
    ) -> Result<DraftTree, String> {
        self.draft_tree_with_depth(root_token, hidden, top_k, max_nodes, self.config.num_heads)
    }

    /// Same as [`Self::draft_tree`], with an explicit maximum draft depth cap.
    pub fn draft_tree_with_depth(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DraftTree, String> {
        let mut tree = DraftTree::new(root_token);
        let effective_depth = max_depth.min(self.config.num_heads);
        if max_nodes <= 1 || effective_depth == 0 {
            return Ok(tree);
        }
        let all_logits = self.forward_logits(hidden)?;
        let k = top_k.max(1).min(self.config.vocab_size);

        let mut frontier = vec![0usize];
        for (depth_idx, logits) in all_logits.iter().take(effective_depth).enumerate() {
            let remaining_slots = max_nodes.saturating_sub(tree.len());
            if remaining_slots == 0 || frontier.is_empty() {
                break;
            }
            let remaining_depths = effective_depth - depth_idx;
            // Reserve at least 1 slot for each deeper level when budget permits.
            let level_budget = if remaining_slots >= remaining_depths {
                remaining_slots - (remaining_depths - 1)
            } else {
                remaining_slots
            };

            let log_probs = log_softmax_f64(logits);
            let top_cands = top_k_candidates(&log_probs, k);

            let mut expanded: Vec<(usize, usize, f64)> =
                Vec::with_capacity(frontier.len() * top_cands.len());
            for &parent_idx in &frontier {
                let parent_score = tree.nodes()[parent_idx].score;
                for &(tok, lp) in &top_cands {
                    expanded.push((parent_idx, tok, parent_score + lp));
                }
            }
            expanded.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            // Keep at most `level_budget` (and cap per-level beam width to avoid blowing up early levels).
            let per_level_cap = level_budget.min(k * k.max(1));
            expanded.truncate(per_level_cap.max(1).min(remaining_slots));

            let mut next_frontier = Vec::with_capacity(expanded.len());
            for (parent_idx, tok, score) in expanded {
                let idx = tree.add_node(parent_idx, tok, score)?;
                next_frontier.push(idx);
            }
            frontier = next_frontier;
        }
        Ok(tree)
    }
}

// ---------------------------------------------------------------------------
// Hydra: Sequentially-Dependent Multi-Head Draft Module (arXiv:2402.05109)
// ---------------------------------------------------------------------------

/// Conditioning strategy for [`HydraHeads`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HydraConditioning {
    /// Prefix-concatenated Hydra head: head `k` takes
    /// `concat(h, embed(t_1), ..., embed(t_k))` projected to `hidden_size`.
    #[default]
    ConcatPrefix,
    /// Recurrent-state Hydra head: maintains state `s_k` updated from
    /// `concat(s_{k-1}, embed(t_k))`.
    RecurrentState,
}

/// Configuration for [`HydraHeads`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HydraConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub conditioning: HydraConditioning,
}

impl HydraConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.vocab_size == 0 || self.num_heads == 0 {
            return Err(
                "HydraConfig requires non-zero hidden_size, vocab_size, and num_heads".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct HydraHead {
    input_dim: usize,
    input_proj: Vec<f32>, // [hidden_size, input_dim]
    layers: Vec<ResBlock>,
    lm_head: Vec<f32>, // [vocab_size, hidden_size]
}

impl HydraHead {
    fn forward(&self, input: &[f32], hidden_size: usize, vocab_size: usize) -> (Vec<f32>, Vec<f32>) {
        debug_assert_eq!(input.len(), self.input_dim);
        let mut cur = vec![0.0f32; hidden_size];
        matvec(&self.input_proj, hidden_size, self.input_dim, input, &mut cur);
        for v in &mut cur {
            *v = silu(*v);
        }
        let mut next = vec![0.0f32; hidden_size];
        let mut scratch = vec![0.0f32; hidden_size];
        for layer in &self.layers {
            layer.forward_into(&cur, &mut scratch, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }
        let mut logits = vec![0.0f32; vocab_size];
        matvec(&self.lm_head, vocab_size, hidden_size, &cur, &mut logits);
        (cur, logits)
    }
}

/// Sequentially-dependent Hydra multi-head drafter (arXiv:2402.05109).
///
/// Unlike Medusa's independent heads, Hydra head `k` conditions on both the
/// base hidden state `h` and the embeddings of preceding draft tokens `t_1..t_k`.
#[derive(Debug, Clone)]
pub struct HydraHeads {
    config: HydraConfig,
    embed_tokens: Vec<f32>, // [vocab_size, hidden_size]
    heads: Vec<HydraHead>,
}

impl HydraHeads {
    /// Build a deterministic synthetic Hydra module for testing and benchmarking.
    pub fn new_synthetic(config: HydraConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = SplitMix64::new(seed ^ 0x4859_4452_4100_0002);
        let h = config.hidden_size;
        let v = config.vocab_size;
        let embed_tokens = rng.matrix(v, h, 1.0 / (h as f32).sqrt());
        let lm_scale = 1.0 / (h as f32).sqrt();

        let mut heads = Vec::with_capacity(config.num_heads);
        for k in 0..config.num_heads {
            let input_dim = match config.conditioning {
                HydraConditioning::ConcatPrefix => h * (k + 1),
                HydraConditioning::RecurrentState => {
                    if k == 0 {
                        h
                    } else {
                        h * 2
                    }
                }
            };
            let proj_scale = 1.0 / (input_dim as f32).sqrt();
            let input_proj = rng.matrix(h, input_dim, proj_scale);
            let mut layers = Vec::with_capacity(config.num_layers);
            for _ in 0..config.num_layers {
                layers.push(ResBlock::new_synthetic(h, &mut rng));
            }
            let lm_head = rng.matrix(v, h, lm_scale);
            heads.push(HydraHead {
                input_dim,
                input_proj,
                layers,
                lm_head,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            heads,
        })
    }

    pub fn config(&self) -> &HydraConfig {
        &self.config
    }

    /// Expected Safetensors tensor names for loading real Hydra checkpoints.
    pub fn expected_weight_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(
            1 + self.config.num_heads * (self.config.num_layers * 2 + 2),
        );
        names.push("hydra_head.embed_tokens.weight".to_string());
        for k in 0..self.config.num_heads {
            names.push(format!("hydra_head.{k}.input_proj.weight"));
            for l in 0..self.config.num_layers {
                names.push(format!("hydra_head.{k}.layers.{l}.linear.weight"));
                names.push(format!("hydra_head.{k}.layers.{l}.linear.bias"));
            }
            names.push(format!("hydra_head.{k}.lm_head.weight"));
        }
        names
    }

    fn token_embedding(&self, token_id: usize) -> Result<&[f32], String> {
        if token_id >= self.config.vocab_size {
            return Err(format!(
                "token_id {token_id} out of bounds for vocab_size {}",
                self.config.vocab_size
            ));
        }
        let h = self.config.hidden_size;
        Ok(&self.embed_tokens[token_id * h..(token_id + 1) * h])
    }

    /// Evaluate Hydra head `head_idx` conditioned on `base_hidden`, preceding
    /// draft tokens `prev_tokens` (length `head_idx`), and optional recurrent state.
    /// Returns `(next_state, logits)`.
    pub fn forward_head_logits(
        &self,
        head_idx: usize,
        base_hidden: &[f32],
        prev_tokens: &[usize],
        prev_state: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if head_idx >= self.config.num_heads {
            return Err(format!(
                "head_idx {head_idx} out of bounds for num_heads {}",
                self.config.num_heads
            ));
        }
        let h = self.config.hidden_size;
        if base_hidden.len() != h {
            return Err(format!(
                "base_hidden length {} != configured hidden_size {h}",
                base_hidden.len()
            ));
        }
        if prev_tokens.len() != head_idx {
            return Err(format!(
                "head {head_idx} expects {head_idx} preceding draft tokens, got {}",
                prev_tokens.len()
            ));
        }

        let head = &self.heads[head_idx];
        let mut input = Vec::with_capacity(head.input_dim);
        match self.config.conditioning {
            HydraConditioning::ConcatPrefix => {
                input.extend_from_slice(base_hidden);
                for &tok in prev_tokens {
                    input.extend_from_slice(self.token_embedding(tok)?);
                }
            }
            HydraConditioning::RecurrentState => {
                if head_idx == 0 {
                    input.extend_from_slice(base_hidden);
                } else {
                    let state = prev_state.unwrap_or(base_hidden);
                    if state.len() != h {
                        return Err(format!(
                            "prev_state length {} != configured hidden_size {h}",
                            state.len()
                        ));
                    }
                    input.extend_from_slice(state);
                    let last_tok = *prev_tokens.last().unwrap();
                    input.extend_from_slice(self.token_embedding(last_tok)?);
                }
            }
        }
        Ok(head.forward(&input, h, self.config.vocab_size))
    }

    /// Sequentially draft a chain of up to `max_steps` tokens and their
    /// normalized probability distributions.
    pub fn draft_chain(
        &self,
        hidden: &[f32],
        max_steps: usize,
        mut sampler: Option<&mut Sampler>,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String> {
        let steps = max_steps.min(self.config.num_heads);
        let mut tokens = Vec::with_capacity(steps);
        let mut probs = Vec::with_capacity(steps);
        let mut prev_state: Option<Vec<f32>> = None;

        for k in 0..steps {
            let (next_state, logits) =
                self.forward_head_logits(k, hidden, &tokens, prev_state.as_deref())?;
            let dist = if let Some(s) = sampler.as_deref() {
                s.probabilities(&logits).map_err(|e| e.to_string())?
            } else {
                softmax_f64(&logits)
            };
            let tok = if let Some(s) = sampler.as_deref_mut() {
                sample_from_probs(&dist, s)
            } else {
                top_k_candidates(&log_softmax_f64(&logits), 1)[0].0
            };
            tokens.push(tok);
            probs.push(dist);
            prev_state = Some(next_state);
        }
        Ok((tokens, probs))
    }

    /// Build a pruned sequentially-conditioned [`DraftTree`] from `hidden`.
    pub fn draft_tree(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
    ) -> Result<DraftTree, String> {
        self.draft_tree_with_depth(root_token, hidden, top_k, max_nodes, self.config.num_heads)
    }

    /// Same as [`Self::draft_tree`], with an explicit maximum draft depth cap.
    pub fn draft_tree_with_depth(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DraftTree, String> {
        let mut tree = DraftTree::new(root_token);
        let effective_depth = max_depth.min(self.config.num_heads);
        if max_nodes <= 1 || effective_depth == 0 {
            return Ok(tree);
        }
        if hidden.len() != self.config.hidden_size {
            return Err(format!(
                "hidden length {} != configured hidden_size {}",
                hidden.len(),
                self.config.hidden_size
            ));
        }

        let k = top_k.max(1).min(self.config.vocab_size);
        // Track per-node recurrent states (index 0 = None -> uses base hidden).
        let mut node_states: Vec<Option<Vec<f32>>> = vec![None];
        let mut frontier = vec![0usize];

        for depth_idx in 0..effective_depth {
            let remaining_slots = max_nodes.saturating_sub(tree.len());
            if remaining_slots == 0 || frontier.is_empty() {
                break;
            }
            let remaining_depths = effective_depth - depth_idx;
            let level_budget = if remaining_slots >= remaining_depths {
                remaining_slots - (remaining_depths - 1)
            } else {
                remaining_slots
            };

            let mut expanded: Vec<(usize, usize, f64, Vec<f32>)> = Vec::new();
            for &parent_idx in &frontier {
                let ancestors = tree.ancestors(parent_idx);
                // Exclude root token (index 0); preceding draft tokens are ancestors[1..].
                let prev_tokens: Vec<usize> = ancestors[1..]
                    .iter()
                    .map(|&idx| tree.nodes()[idx].token_id)
                    .collect();
                let parent_state = node_states[parent_idx].as_deref();
                let (next_state, logits) =
                    self.forward_head_logits(depth_idx, hidden, &prev_tokens, parent_state)?;
                let log_probs = log_softmax_f64(&logits);
                let top_cands = top_k_candidates(&log_probs, k);
                let parent_score = tree.nodes()[parent_idx].score;
                for (tok, lp) in top_cands {
                    expanded.push((parent_idx, tok, parent_score + lp, next_state.clone()));
                }
            }

            expanded.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let per_level_cap = level_budget.min(k * k.max(1));
            expanded.truncate(per_level_cap.max(1).min(remaining_slots));

            let mut next_frontier = Vec::with_capacity(expanded.len());
            for (parent_idx, tok, score, state) in expanded {
                let idx = tree.add_node(parent_idx, tok, score)?;
                node_states.push(Some(state));
                next_frontier.push(idx);
            }
            frontier = next_frontier;
        }
        Ok(tree)
    }
}

// ---------------------------------------------------------------------------
// End-to-End Speculative Decoding Loops (`generate_medusa`, `generate_hydra`)
// ---------------------------------------------------------------------------

/// Options controlling tree construction and verification during Medusa/Hydra decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeDecodeOptions {
    /// Top-k candidates per head when building a [`DraftTree`].
    pub top_k: usize,
    /// Maximum total nodes (including root) in each step's [`DraftTree`].
    pub max_tree_nodes: usize,
    /// When `true` in greedy mode, probe all tree paths on [`SpeculativeTarget`]
    /// via [`verify_tree_multi_path_greedy`]; otherwise verify [`DraftTree::best_chain`].
    pub multi_path_verify: bool,
}

impl Default for TreeDecodeOptions {
    fn default() -> Self {
        Self {
            top_k: 2,
            max_tree_nodes: 16,
            multi_path_verify: true,
        }
    }
}

/// Output returned by [`generate_medusa`] and [`generate_hydra`].
#[derive(Debug, Clone)]
pub struct TreeSpeculativeOutput {
    pub tokens: Vec<usize>,
    pub stats: SpeculativeStats,
}

trait TreeDrafter {
    fn hidden_size(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn build_tree(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DraftTree, String>;
    fn build_stochastic_chain(
        &self,
        hidden: &[f32],
        max_steps: usize,
        sampler: &mut Sampler,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String>;
}

impl TreeDrafter for MedusaHeads {
    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn build_tree(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DraftTree, String> {
        self.draft_tree_with_depth(root_token, hidden, top_k, max_nodes, max_depth)
    }
    fn build_stochastic_chain(
        &self,
        hidden: &[f32],
        max_steps: usize,
        sampler: &mut Sampler,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String> {
        self.draft_chain(hidden, max_steps, Some(sampler))
    }
}

impl TreeDrafter for HydraHeads {
    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn build_tree(
        &self,
        root_token: usize,
        hidden: &[f32],
        top_k: usize,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DraftTree, String> {
        self.draft_tree_with_depth(root_token, hidden, top_k, max_nodes, max_depth)
    }
    fn build_stochastic_chain(
        &self,
        hidden: &[f32],
        max_steps: usize,
        sampler: &mut Sampler,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String> {
        self.draft_chain(hidden, max_steps, Some(sampler))
    }
}

fn generate_with_tree_drafter<T: SpeculativeTarget, D: TreeDrafter>(
    target: &mut T,
    drafter: &D,
    prompt: &[usize],
    max_tokens: usize,
    mut sampler: Sampler,
    options: TreeDecodeOptions,
) -> Result<TreeSpeculativeOutput, Box<dyn Error>> {
    sampler.validate()?;
    if prompt.is_empty() || max_tokens == 0 {
        return Err("prompt must be non-empty and max_tokens must be > 0".into());
    }
    let vocab = target.vocabulary_size();
    if drafter.vocab_size() != vocab {
        return Err(format!(
            "drafter vocab_size {} != target vocabulary_size {vocab}",
            drafter.vocab_size()
        )
        .into());
    }
    let hidden_size = drafter.hidden_size();
    let greedy = sampler.temperature == 0.0;

    let mut vout = VerifyBatchOutput::default();
    let mut target_probs = Vec::new();

    // 1. Prefill prompt on target and extract initial token + hidden state.
    target.verify_rows(prompt, 0, !greedy, true, &mut vout)?;
    target.settle_rows(0, prompt.len(), prompt.len())?;

    let last_prompt_idx = prompt.len() - 1;
    let first_token = if greedy {
        *vout
            .greedy_tokens
            .get(last_prompt_idx)
            .ok_or("missing greedy token after prefill")?
    } else {
        let logits = vout.logits.as_deref().ok_or("missing logits after prefill")?;
        sampler.sample(&logits[last_prompt_idx * vocab..(last_prompt_idx + 1) * vocab])?
    };

    if vout.hidden_states.len() != prompt.len() * hidden_size {
        return Err(format!(
            "prefill hidden_states length {} != prompt.len() * hidden_size ({})",
            vout.hidden_states.len(),
            prompt.len() * hidden_size
        )
        .into());
    }
    let mut last_hidden =
        vout.hidden_states[last_prompt_idx * hidden_size..(last_prompt_idx + 1) * hidden_size]
            .to_vec();

    let mut out_tokens = Vec::with_capacity(max_tokens);
    out_tokens.push(first_token);

    let mut pos = prompt.len();
    let mut stats = SpeculativeStats::default();
    let t_decode = Instant::now();

    // 2. Speculative decode loop.
    while out_tokens.len() < max_tokens {
        let remaining = max_tokens - out_tokens.len();
        let max_k = remaining - 1;
        let last_token = *out_tokens.last().unwrap();

        if max_k == 0 {
            target.verify_rows(&[last_token], pos, !greedy, true, &mut vout)?;
            target.settle_rows(pos, 1, 1)?;
            let next = if greedy {
                *vout.greedy_tokens.first().ok_or("missing greedy token")?
            } else {
                let logits = vout.logits.as_deref().ok_or("missing logits")?;
                sampler.sample(&logits[..vocab])?
            };
            out_tokens.push(next);
            stats.verify_steps += 1;
            break;
        }

        if greedy {
            let tree = drafter.build_tree(
                last_token,
                &last_hidden,
                options.top_k,
                options.max_tree_nodes,
                max_k,
            )?;
            let proposed = if options.multi_path_verify {
                tree.max_depth()
            } else {
                tree.best_chain().len().saturating_sub(1)
            };

            let res = if options.multi_path_verify {
                verify_tree_multi_path_greedy(target, &tree, pos, true, &mut vout)?
            } else {
                verify_tree_best_chain_with_target(
                    target,
                    &tree,
                    pos,
                    true,
                    VerificationMode::Greedy,
                    &mut vout,
                )?
            };

            let accepted = res.accepted_tokens.len();
            stats.draft_tokens += proposed;
            stats.accepted_tokens += accepted;
            stats.verify_steps += 1;

            for tok in res.emitted_tokens() {
                if out_tokens.len() < max_tokens {
                    out_tokens.push(tok);
                }
            }

            let expected_h_end = (accepted + 1) * hidden_size;
            if vout.hidden_states.len() < expected_h_end {
                return Err("target did not populate hidden_states for accepted path".into());
            }
            last_hidden.clear();
            last_hidden.extend_from_slice(
                &vout.hidden_states[accepted * hidden_size..expected_h_end],
            );
            pos += 1 + accepted;
        } else {
            let (draft_tokens, draft_probs) =
                drafter.build_stochastic_chain(&last_hidden, max_k, &mut sampler)?;
            let k = draft_tokens.len();
            let mut verify_in = Vec::with_capacity(k + 1);
            verify_in.push(last_token);
            verify_in.extend_from_slice(&draft_tokens);

            let (accepted, bonus) = target.verify_proposal(
                &verify_in,
                pos,
                true,
                VerificationMode::Stochastic {
                    sampler: &mut sampler,
                    draft_probabilities: Some(&draft_probs),
                    probabilities: &mut target_probs,
                },
                &mut vout,
            )?;

            stats.draft_tokens += k;
            stats.accepted_tokens += accepted;
            stats.verify_steps += 1;

            for &tok in &draft_tokens[..accepted] {
                if out_tokens.len() < max_tokens {
                    out_tokens.push(tok);
                }
            }
            if out_tokens.len() < max_tokens {
                out_tokens.push(bonus);
            }

            let expected_h_end = (accepted + 1) * hidden_size;
            if vout.hidden_states.len() < expected_h_end {
                return Err("target did not populate hidden_states for accepted path".into());
            }
            last_hidden.clear();
            last_hidden.extend_from_slice(
                &vout.hidden_states[accepted * hidden_size..expected_h_end],
            );
            pos += 1 + accepted;
        }
    }

    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decoded_after_prefill = out_tokens.len().saturating_sub(1);
    stats.generated_tokens = out_tokens.len();
    stats.acceptance_rate = if stats.draft_tokens == 0 {
        0.0
    } else {
        stats.accepted_tokens as f64 / stats.draft_tokens as f64
    };
    stats.avg_tokens_per_step = if stats.verify_steps == 0 {
        0.0
    } else {
        decoded_after_prefill as f64 / stats.verify_steps as f64
    };
    stats.decode_tok_s = if decoded_after_prefill == 0 || decode_secs == 0.0 {
        0.0
    } else {
        decoded_after_prefill as f64 / decode_secs
    };

    Ok(TreeSpeculativeOutput {
        tokens: out_tokens,
        stats,
    })
}

/// Lossless Medusa speculative generation against any [`SpeculativeTarget`].
pub fn generate_medusa<T: SpeculativeTarget>(
    target: &mut T,
    medusa: &MedusaHeads,
    prompt: &[usize],
    max_tokens: usize,
    sampler: Sampler,
    options: TreeDecodeOptions,
) -> Result<TreeSpeculativeOutput, Box<dyn Error>> {
    generate_with_tree_drafter(target, medusa, prompt, max_tokens, sampler, options)
}

/// Lossless Hydra speculative generation against any [`SpeculativeTarget`].
pub fn generate_hydra<T: SpeculativeTarget>(
    target: &mut T,
    hydra: &HydraHeads,
    prompt: &[usize],
    max_tokens: usize,
    sampler: Sampler,
    options: TreeDecodeOptions,
) -> Result<TreeSpeculativeOutput, Box<dyn Error>> {
    generate_with_tree_drafter(target, hydra, prompt, max_tokens, sampler, options)
}
