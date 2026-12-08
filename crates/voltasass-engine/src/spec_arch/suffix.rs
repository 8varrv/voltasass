//! Model-free, zero-extra-VRAM speculative decoding engines:
//! - **SuffixDecoding** (NeurIPS 2025): path-compressed suffix tree cache with
//!   multi-turn history indexing, adaptive speculation length, greedy chain
//!   drafting, and probability-weighted draft tree expansion.
//! - **Lookahead Decoding** (Jacobi N-gram pool): parallel verification of
//!   `(N-1)`-gram keyed continuation candidates accumulated from target
//!   predictions and Jacobi trajectories.
//!
//! Both engines operate generically over any `voltasass_engine::speculative::SpeculativeTarget`
//! and preserve 100% lossless output for greedy (`temperature == 0`) and
//! stochastic (`temperature > 0`) decoding.

use std::{
    any::Any,
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
    error::Error,
    time::Instant,
};
use voltasass_engine::{
    sampling::Sampler,
    speculative::{SpeculativeOutput, SpeculativeStats, SpeculativeTarget, VerificationMode},
    QwenModel, VerifyBatchOutput,
};

const PREFILL_CHUNK: usize = 32;

// ---------------------------------------------------------------------------
// SuffixDecoding (NeurIPS 2025)
// ---------------------------------------------------------------------------

/// Configuration for SuffixDecoding (compressed suffix tree + adaptive draft length).
#[derive(Debug, Clone)]
pub struct SuffixDecodingConfig {
    /// Maximum suffix depth indexed in the compressed suffix tree (typically 16..=32).
    pub max_depth: usize,
    /// Minimum suffix match length required to trigger speculation.
    pub min_match_len: usize,
    /// Minimum draft length when speculation triggers.
    pub min_draft: usize,
    /// Maximum draft length per verification step.
    pub max_draft: usize,
    /// Scaling factor `alpha` in `draft_len = clamp(round(alpha * match_len * p_top), min_draft, max_draft)`.
    pub alpha: f64,
    /// Minimum top-child confidence `p_top = child_count / node_count` to draft.
    pub min_confidence: f64,
    /// Maximum total nodes expanded in `propose_tree`.
    pub max_tree_nodes: usize,
}

impl Default for SuffixDecodingConfig {
    fn default() -> Self {
        Self {
            max_depth: 32,
            min_match_len: 2,
            min_draft: 1,
            max_draft: 16,
            alpha: 1.5,
            min_confidence: 0.30,
            max_tree_nodes: 32,
        }
    }
}

impl SuffixDecodingConfig {
    /// Compute the adaptive speculation length from the longest matched suffix
    /// length `match_len` and top-child confidence `p_top = child_count / node_count`.
    ///
    /// Returns `0` when the match is too short or confidence is below `min_confidence`
    /// so weak matches avoid wasted verification cost.
    pub fn adaptive_draft_len(&self, match_len: usize, confidence: f64) -> usize {
        if match_len < self.min_match_len
            || !confidence.is_finite()
            || confidence < self.min_confidence
            || self.max_draft == 0
        {
            return 0;
        }
        let min_d = self.min_draft.min(self.max_draft);
        let raw = (self.alpha * (match_len as f64) * confidence.clamp(0.0, 1.0)).round() as usize;
        raw.clamp(min_d, self.max_draft)
    }
}

// Most compressed nodes are leaves or have only one outgoing edge.
#[derive(Debug, Clone)]
enum Children {
    Inline(Option<(usize, usize)>),
    Branch(HashMap<usize, usize>),
}

impl Children {
    fn get(&self, token: usize) -> Option<usize> {
        match self {
            Self::Inline(link) => link.filter(|&(key, _)| key == token).map(|(_, idx)| idx),
            Self::Branch(map) => map.get(&token).copied(),
        }
    }

    fn insert(&mut self, token: usize, idx: usize) {
        match self {
            Self::Inline(Some((old, child))) if *old != token => {
                *self = Self::Branch(HashMap::from([(*old, *child), (token, idx)]));
            }
            Self::Inline(link) => *link = Some((token, idx)),
            Self::Branch(map) => {
                map.insert(token, idx);
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (single, map) = match self {
            Self::Inline(link) => (*link, None),
            Self::Branch(map) => (None, Some(map)),
        };
        single.into_iter().chain(map.into_iter().flatten().map(|(&k, &v)| (k, v)))
    }
}

#[derive(Debug, Clone)]
struct SuffixNode {
    /// Path-compressed edge tokens (empty only for root).
    edge: Vec<usize>,
    /// Number of indexed suffixes passing through this node.
    count: u64,
    /// Child nodes keyed by the first token of each child's edge.
    children: Children,
}

impl SuffixNode {
    fn new(edge: Vec<usize>, count: u64) -> Self {
        Self {
            edge,
            count,
            children: Children::Inline(None),
        }
    }
}

/// Result of matching the longest suffix of a context against `SuffixTreeCache`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuffixMatch {
    /// Length of the longest suffix match that has at least one continuation.
    pub match_len: usize,
    /// Internal node index where the match ended.
    pub node_idx: usize,
    /// Offset within `nodes[node_idx].edge` (`== edge.len()` if on a node boundary).
    pub edge_offset: usize,
    /// Visit count at the matched position.
    pub node_count: u64,
    /// Visit count of the most frequent continuation token.
    pub top_child_count: u64,
    /// Top-child confidence `p_top = top_child_count / node_count`.
    pub confidence: f64,
}

/// Single node inside a probability-weighted draft tree returned by `propose_tree`.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftTreeNode {
    pub token: usize,
    pub parent: Option<usize>,
    pub depth: usize,
    /// Cumulative conditional probability along the path from the matched context.
    pub prob: f64,
    pub children: Vec<usize>,
}

/// Probability-weighted draft tree expanded from a `SuffixTreeCache` match.
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub nodes: Vec<DraftTreeNode>,
    pub match_len: usize,
    pub confidence: f64,
    pub target_draft_len: usize,
}

impl DraftTree {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return the highest-scoring token chain (preferring deeper paths weighted by probability).
    pub fn best_chain(&self) -> Vec<usize> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        // Pick the leaf (or node) maximizing expected accepted tokens along its path.
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, node) in self.nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let mut score = 0.0;
            let mut cur = Some(idx);
            while let Some(i) = cur {
                score += self.nodes[i].prob;
                cur = self.nodes[i].parent;
            }
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        self.path_to(best_idx)
    }

    /// Return up to `max_paths` root-to-leaf candidate chains sorted by expected accepted length.
    pub fn candidate_paths(&self, max_paths: usize) -> Vec<Vec<usize>> {
        if self.nodes.is_empty() || max_paths == 0 {
            return Vec::new();
        }
        let mut leaves: Vec<(f64, usize)> = Vec::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let mut score = 0.0;
            let mut cur = Some(idx);
            while let Some(i) = cur {
                score += self.nodes[i].prob;
                cur = self.nodes[i].parent;
            }
            leaves.push((score, idx));
        }
        leaves.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        leaves
            .into_iter()
            .take(max_paths)
            .map(|(_, idx)| self.path_to(idx))
            .collect()
    }

    fn path_to(&self, mut idx: usize) -> Vec<usize> {
        let mut rev = Vec::new();
        loop {
            rev.push(self.nodes[idx].token);
            match self.nodes[idx].parent {
                Some(p) => idx = p,
                None => break,
            }
        }
        rev.reverse();
        rev
    }
}

#[derive(Debug, Clone)]
struct TreeFrontier {
    prob: f64,
    parent_tree_idx: Option<usize>,
    depth: usize,
    token: usize,
    /// Suffix tree position reached *after* consuming `token`.
    node_idx: usize,
    edge_offset: usize,
}

impl PartialEq for TreeFrontier {
    fn eq(&self, other: &Self) -> bool {
        self.prob.to_bits() == other.prob.to_bits()
            && self.token == other.token
            && self.depth == other.depth
    }
}

impl Eq for TreeFrontier {}

impl PartialOrd for TreeFrontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TreeFrontier {
    fn cmp(&self, other: &Self) -> Ordering {
        self.prob
            .total_cmp(&other.prob)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.token.cmp(&self.token))
    }
}

/// Path-compressed suffix tree cache supporting multi-turn history indexing
/// and online streaming token updates.
#[derive(Debug, Clone)]
pub struct SuffixTreeCache {
    max_depth: usize,
    nodes: Vec<SuffixNode>,
    active_tail: Vec<usize>,
    indexed_tokens: usize,
}

impl SuffixTreeCache {
    /// Create a new empty suffix tree cache with maximum indexed suffix depth `max_depth`.
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth: max_depth.max(2),
            nodes: vec![SuffixNode::new(Vec::new(), 0)],
            active_tail: Vec::new(),
            indexed_tokens: 0,
        }
    }

    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn indexed_tokens(&self) -> usize {
        self.indexed_tokens
    }

    /// Clear the active streaming tail (e.g., between unrelated turns) while keeping
    /// all previously indexed suffix statistics in the tree.
    pub fn reset_stream(&mut self) {
        self.active_tail.clear();
    }

    /// Index an entire token sequence (prompt, past response, or multi-turn history)
    /// into the compressed suffix tree and set the active streaming tail to its suffix.
    pub fn insert_sequence(&mut self, tokens: &[usize]) {
        if tokens.is_empty() {
            return;
        }
        let n = tokens.len();
        for i in 0..n {
            let end = (i + self.max_depth).min(n);
            self.insert_path(&tokens[i..end]);
        }
        self.indexed_tokens += n;
        let keep = (self.max_depth - 1).min(n);
        self.active_tail.clear();
        self.active_tail.extend_from_slice(&tokens[n - keep..]);
    }

    /// Online incremental update: append one newly generated token to the active stream,
    /// extending all active suffixes of length `1..=max_depth` without double-counting.
    pub fn append_token(&mut self, token: usize) {
        let mut tail = std::mem::take(&mut self.active_tail);
        let t = tail.len();
        for start in 0..=t {
            self.extend_suffix_one(&tail[start..], token);
        }
        self.indexed_tokens += 1;
        if tail.len() + 1 >= self.max_depth {
            tail.remove(0);
        }
        tail.push(token);
        self.active_tail = tail;
    }

    /// Append a slice of newly accepted tokens incrementally.
    pub fn append_tokens(&mut self, tokens: &[usize]) {
        for &tok in tokens {
            self.append_token(tok);
        }
    }

    fn insert_path(&mut self, mut slice: &[usize]) {
        let mut cur = 0usize;
        self.nodes[cur].count += 1;
        while !slice.is_empty() {
            let first = slice[0];
            let Some(child_idx) = self.nodes[cur].children.get(first) else {
                let new_idx = self.nodes.len();
                self.nodes.push(SuffixNode::new(slice.to_vec(), 1));
                self.nodes[cur].children.insert(first, new_idx);
                return;
            };
            let lcp = {
                let edge = &self.nodes[child_idx].edge;
                edge.iter()
                    .zip(slice.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            let edge_len = self.nodes[child_idx].edge.len();
            if lcp == edge_len {
                self.nodes[child_idx].count += 1;
                cur = child_idx;
                slice = &slice[lcp..];
            } else {
                let mid_idx = self.split_edge(cur, first, child_idx, lcp, 1);
                if lcp < slice.len() {
                    let leaf_idx = self.nodes.len();
                    let leaf_first = slice[lcp];
                    self.nodes.push(SuffixNode::new(slice[lcp..].to_vec(), 1));
                    self.nodes[mid_idx].children.insert(leaf_first, leaf_idx);
                }
                return;
            }
        }
    }

    /// Split `parent --(first)--> child` at `offset` (`0 < offset < child.edge.len()`).
    /// The new intermediate node gets `count = child.count + count_delta`.
    fn split_edge(
        &mut self,
        parent: usize,
        first: usize,
        child_idx: usize,
        offset: usize,
        count_delta: u64,
    ) -> usize {
        let old_count = self.nodes[child_idx].count;
        let mut prefix_edge = std::mem::take(&mut self.nodes[child_idx].edge);
        let suffix_edge = prefix_edge.split_off(offset);
        let suffix_first = suffix_edge[0];
        self.nodes[child_idx].edge = suffix_edge;

        let mid_idx = self.nodes.len();
        let mut mid = SuffixNode::new(prefix_edge, old_count + count_delta);
        mid.children.insert(suffix_first, child_idx);
        self.nodes.push(mid);
        self.nodes[parent].children.insert(first, mid_idx);
        mid_idx
    }

    fn extend_suffix_one(&mut self, prefix: &[usize], next_tok: usize) {
        if prefix.is_empty() {
            self.nodes[0].count += 1;
        }
        let mut cur = 0usize;
        let mut i = 0usize;
        while i < prefix.len() {
            let first = prefix[i];
            let Some(child_idx) = self.nodes[cur].children.get(first) else {
                return;
            };
            let edge_len = self.nodes[child_idx].edge.len();
            let rem = prefix.len() - i;
            let cmp_len = edge_len.min(rem);
            if self.nodes[child_idx].edge[..cmp_len] != prefix[i..i + cmp_len] {
                return;
            }
            if rem < edge_len {
                // Prefix ends inside a compressed edge: materialize boundary without double-counting.
                cur = self.split_edge(cur, first, child_idx, rem, 0);
                i = prefix.len();
            } else {
                cur = child_idx;
                i += edge_len;
            }
        }

        if let Some(child_idx) = self.nodes[cur].children.get(next_tok) {
            if self.nodes[child_idx].edge.len() == 1 {
                self.nodes[child_idx].count += 1;
            } else {
                let _ = self.split_edge(cur, next_tok, child_idx, 1, 1);
            }
        } else {
            let new_idx = self.nodes.len();
            self.nodes.push(SuffixNode::new(vec![next_tok], 1));
            self.nodes[cur].children.insert(next_tok, new_idx);
        }
    }

    /// Locate an exact token slice in the compressed suffix tree, returning
    /// `(node_idx, edge_offset)` if found.
    fn find_exact(&self, pat: &[usize]) -> Option<(usize, usize)> {
        let mut cur = 0usize;
        let mut i = 0usize;
        while i < pat.len() {
            let child_idx = self.nodes[cur].children.get(pat[i])?;
            let edge = &self.nodes[child_idx].edge;
            let rem = pat.len() - i;
            let cmp_len = edge.len().min(rem);
            if edge[..cmp_len] != pat[i..i + cmp_len] {
                return None;
            }
            cur = child_idx;
            if rem < edge.len() {
                return Some((cur, rem));
            }
            i += edge.len();
        }
        Some((cur, self.nodes[cur].edge.len()))
    }

    /// Inspect continuation statistics at `(node_idx, edge_offset)`:
    /// returns `Some((node_count, top_child_count))` if at least one continuation exists.
    fn continuation_stats(&self, node_idx: usize, edge_offset: usize) -> Option<(u64, u64)> {
        let node = &self.nodes[node_idx];
        if edge_offset < node.edge.len() {
            // Inside a compressed edge: deterministic continuation along the edge.
            return Some((node.count, node.count));
        }
        let mut best = 0u64;
        for (_, child_idx) in node.children.iter() {
            let c = self.nodes[child_idx].count;
            if c > best {
                best = c;
            }
        }
        if best == 0 || node.count == 0 {
            None
        } else {
            Some((node.count, best))
        }
    }

    /// Find the longest suffix of `history` (with length in `min_match_len..=max_depth-1`)
    /// that has at least one continuation in the suffix tree.
    pub fn longest_match(&self, history: &[usize], min_match_len: usize) -> Option<SuffixMatch> {
        self.longest_match_bounded(history, min_match_len, self.max_depth)
    }

    fn longest_match_bounded(
        &self,
        history: &[usize],
        min_match_len: usize,
        depth_limit: usize,
    ) -> Option<SuffixMatch> {
        let min_len = min_match_len.max(1);
        let eff_depth = self.max_depth.min(depth_limit.max(2));
        let max_len = history.len().min(eff_depth.saturating_sub(1));
        if max_len < min_len {
            return None;
        }
        for len in (min_len..=max_len).rev() {
            let pat = &history[history.len() - len..];
            if let Some((node_idx, edge_offset)) = self.find_exact(pat) {
                if let Some((node_count, top_child_count)) =
                    self.continuation_stats(node_idx, edge_offset)
                {
                    let confidence = (top_child_count as f64 / node_count as f64).clamp(0.0, 1.0);
                    return Some(SuffixMatch {
                        match_len: len,
                        node_idx,
                        edge_offset,
                        node_count,
                        top_child_count,
                        confidence,
                    });
                }
            }
        }
        None
    }

    /// Frequency-first greedy chain draft from the longest suffix match, using
    /// adaptive speculation length.
    pub fn propose_chain(&self, history: &[usize], config: &SuffixDecodingConfig) -> Vec<usize> {
        let Some(m) = self.longest_match_bounded(history, config.min_match_len, config.max_depth)
        else {
            return Vec::new();
        };
        let draft_len = config.adaptive_draft_len(m.match_len, m.confidence);
        if draft_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(draft_len);
        let mut node_idx = m.node_idx;
        let mut edge_offset = m.edge_offset;
        while out.len() < draft_len {
            let node = &self.nodes[node_idx];
            if edge_offset < node.edge.len() {
                let end = node.edge.len().min(edge_offset.saturating_add(draft_len - out.len()));
                out.extend_from_slice(&node.edge[edge_offset..end]);
                edge_offset = end;
            } else {
                let mut best: Option<(usize, usize, u64)> = None;
                for (tok, child_idx) in node.children.iter() {
                    let c = self.nodes[child_idx].count;
                    let better = match best {
                        None => true,
                        Some((best_tok, _, best_c)) => c > best_c || (c == best_c && tok < best_tok),
                    };
                    if better {
                        best = Some((tok, child_idx, c));
                    }
                }
                let Some((tok, child_idx, _)) = best else {
                    break;
                };
                out.push(tok);
                node_idx = child_idx;
                edge_offset = 1;
            }
        }
        out
    }

    /// Probability-weighted best-first draft tree expansion from the longest suffix match.
    pub fn propose_tree(&self, history: &[usize], config: &SuffixDecodingConfig) -> DraftTree {
        let Some(m) = self.longest_match_bounded(history, config.min_match_len, config.max_depth)
        else {
            return DraftTree {
                nodes: Vec::new(),
                match_len: 0,
                confidence: 0.0,
                target_draft_len: 0,
            };
        };
        let draft_len = config.adaptive_draft_len(m.match_len, m.confidence);
        let budget = config.max_tree_nodes.min(draft_len.saturating_mul(2).max(draft_len));
        if draft_len == 0 || budget == 0 {
            return DraftTree {
                nodes: Vec::new(),
                match_len: m.match_len,
                confidence: m.confidence,
                target_draft_len: 0,
            };
        }

        let mut heap = BinaryHeap::new();
        self.push_continuations(m.node_idx, m.edge_offset, None, 0, 1.0, &mut heap);

        let mut nodes: Vec<DraftTreeNode> = Vec::with_capacity(budget);
        while nodes.len() < budget {
            let Some(item) = heap.pop() else {
                break;
            };
            let tree_idx = nodes.len();
            if let Some(parent_idx) = item.parent_tree_idx {
                nodes[parent_idx].children.push(tree_idx);
            }
            nodes.push(DraftTreeNode {
                token: item.token,
                parent: item.parent_tree_idx,
                depth: item.depth,
                prob: item.prob,
                children: Vec::new(),
            });
            if item.depth < draft_len {
                self.push_continuations(
                    item.node_idx,
                    item.edge_offset,
                    Some(tree_idx),
                    item.depth,
                    item.prob,
                    &mut heap,
                );
            }
        }

        DraftTree {
            nodes,
            match_len: m.match_len,
            confidence: m.confidence,
            target_draft_len: draft_len,
        }
    }

    fn push_continuations(
        &self,
        node_idx: usize,
        edge_offset: usize,
        parent_tree_idx: Option<usize>,
        parent_depth: usize,
        parent_prob: f64,
        heap: &mut BinaryHeap<TreeFrontier>,
    ) {
        let node = &self.nodes[node_idx];
        if edge_offset < node.edge.len() {
            heap.push(TreeFrontier {
                prob: parent_prob,
                parent_tree_idx,
                depth: parent_depth + 1,
                token: node.edge[edge_offset],
                node_idx,
                edge_offset: edge_offset + 1,
            });
        } else if node.count > 0 {
            let denom = node.count as f64;
            for (tok, child_idx) in node.children.iter() {
                let p = (self.nodes[child_idx].count as f64 / denom).clamp(0.0, 1.0);
                if p > 0.0 {
                    heap.push(TreeFrontier {
                        prob: parent_prob * p,
                        parent_tree_idx,
                        depth: parent_depth + 1,
                        token: tok,
                        node_idx: child_idx,
                        edge_offset: 1,
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Single-Step Hook & Shared Target Prefill / Stats Helpers
// ---------------------------------------------------------------------------

/// Optional fast single-step decode & prefill hook for targets exposing a
/// dedicated 1-token CUDA Graph fast path (e.g., `QwenModel::forward_greedy`).
pub trait FastSingleStep: SpeculativeTarget {
    /// Fast prompt prefill returning the first generated token.
    fn prefill_fast(
        &mut self,
        prompt: &[usize],
        greedy: bool,
        sampler: &mut Sampler,
    ) -> Result<usize, Box<dyn Error>>;

    /// Fast single-token decode step used when no draft tokens are proposed (`k == 0`).
    fn step_single_fast(
        &mut self,
        token: usize,
        pos: usize,
        greedy: bool,
        sampler: &mut Sampler,
    ) -> Result<usize, Box<dyn Error>>;
}

impl FastSingleStep for QwenModel {
    fn prefill_fast(
        &mut self,
        prompt: &[usize],
        greedy: bool,
        sampler: &mut Sampler,
    ) -> Result<usize, Box<dyn Error>> {
        let prompt_u32: Vec<u32> = prompt
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        if greedy {
            Ok(self.prefill_tokens(&prompt_u32)? as usize)
        } else {
            Ok(sampler.sample(&self.prefill_logits(&prompt_u32)?)?)
        }
    }

    fn step_single_fast(
        &mut self,
        token: usize,
        pos: usize,
        greedy: bool,
        sampler: &mut Sampler,
    ) -> Result<usize, Box<dyn Error>> {
        if greedy {
            Ok(self.forward_greedy(token, pos)?)
        } else {
            Ok(sampler.sample(&self.forward_token(token, pos)?)?)
        }
    }
}

fn prefill_target<T: SpeculativeTarget>(
    target: &mut T,
    prompt: &[usize],
    greedy: bool,
    sampler: &mut Sampler,
    vout: &mut VerifyBatchOutput,
) -> Result<usize, Box<dyn Error>> {
    target.settle_rows(0, 0, 0)?;
    let vocab = target.vocabulary_size();
    let mut offset = 0usize;
    while offset < prompt.len() {
        let end = (offset + PREFILL_CHUNK).min(prompt.len());
        let is_last = end == prompt.len();
        let chunk = &prompt[offset..end];
        target.verify_rows(chunk, offset, is_last && !greedy, false, vout)?;
        target.settle_rows(offset, chunk.len(), chunk.len())?;
        if is_last {
            return if greedy {
                vout.greedy_tokens
                    .last()
                    .copied()
                    .ok_or_else(|| "missing greedy token after prefill".into())
            } else {
                let logits = vout
                    .logits
                    .as_deref()
                    .ok_or("missing logits after stochastic prefill")?;
                let row_start = (chunk.len() - 1) * vocab;
                let row_end = row_start + vocab;
                if row_end > logits.len() {
                    return Err("mismatched prefill logits shape".into());
                }
                Ok(sampler.sample(&logits[row_start..row_end])?)
            };
        }
        offset = end;
    }
    Err("empty prompt".into())
}

fn finalize_stats(stats: &mut SpeculativeStats, total_generated: usize, decode_secs: f64) {
    let decoded_after_prefill = total_generated.saturating_sub(1);
    stats.generated_tokens = total_generated;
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
    stats.decode_tok_s = if decoded_after_prefill == 0 || decode_secs <= 0.0 {
        0.0
    } else {
        decoded_after_prefill as f64 / decode_secs
    };
}

/// End-to-end SuffixDecoding over any `SpeculativeTarget` (Greedy and Stochastic lossless).
///
/// The caller may pre-populate `cache` with previous conversation turns or code context;
/// `prompt` and newly generated tokens are incrementally indexed into `cache`.
pub fn generate_suffix<T: SpeculativeTarget + 'static>(
    target: &mut T,
    prompt: &[usize],
    max_tokens: usize,
    cache: &mut SuffixTreeCache,
    config: &SuffixDecodingConfig,
    mut sampler: Sampler,
) -> Result<SpeculativeOutput, Box<dyn Error>> {
    sampler.validate()?;
    if prompt.is_empty() || max_tokens == 0 {
        return Err("empty prompt or zero max_tokens".into());
    }

    let greedy = sampler.temperature == 0.0;
    let mut vout = VerifyBatchOutput::default();
    let mut target_probs = Vec::new();
    let mut verify_in = Vec::new();

    cache.insert_sequence(prompt);

    let t_prefill = Instant::now();
    let first = if let Some(qwen) = (&mut *target as &mut dyn Any).downcast_mut::<QwenModel>() {
        qwen.prefill_fast(prompt, greedy, &mut sampler)?
    } else {
        prefill_target(target, prompt, greedy, &mut sampler, &mut vout)?
    };
    let ttft = t_prefill.elapsed();

    let mut out = Vec::with_capacity(max_tokens);
    out.push(first);
    let mut history = Vec::with_capacity(prompt.len() + max_tokens);
    history.extend_from_slice(prompt);
    history.push(first);
    cache.append_token(first);

    let mut pos = prompt.len();
    let mut stats = SpeculativeStats::default();

    let t_decode = Instant::now();
    while out.len() < max_tokens {
        let remaining = max_tokens - out.len();
        let max_k = remaining.saturating_sub(1);
        let last_token = *out.last().unwrap();

        let mut draft = if max_k == 0 {
            Vec::new()
        } else {
            cache.propose_chain(&history, config)
        };
        if draft.len() > max_k {
            draft.truncate(max_k);
        }

        if draft.is_empty() {
            if let Some(qwen) = (&mut *target as &mut dyn Any).downcast_mut::<QwenModel>() {
                // Fast 1-token CUDA Graph path when no suffix continuation is proposed (k == 0).
                let next = qwen.step_single_fast(last_token, pos, greedy, &mut sampler)?;
                stats.verify_steps += 1;
                if out.len() < max_tokens {
                    out.push(next);
                    history.push(next);
                    cache.append_token(next);
                }
                pos += 1;
                continue;
            }
        }

        let k = draft.len();
        verify_in.clear();
        verify_in.reserve(k + 1);
        verify_in.push(last_token);
        verify_in.extend_from_slice(&draft);

        let mode = if greedy {
            VerificationMode::Greedy
        } else {
            VerificationMode::Stochastic {
                sampler: &mut sampler,
                draft_probabilities: None,
                probabilities: &mut target_probs,
            }
        };
        let (accepted, bonus) = target.verify_proposal(&verify_in, pos, false, mode, &mut vout)?;

        stats.draft_tokens += k;
        stats.accepted_tokens += accepted;
        stats.verify_steps += 1;

        for &tok in &verify_in[1..1 + accepted] {
            if out.len() < max_tokens {
                out.push(tok);
                history.push(tok);
                cache.append_token(tok);
            }
        }
        if out.len() < max_tokens {
            out.push(bonus);
            history.push(bonus);
            cache.append_token(bonus);
        }
        pos += 1 + accepted;
    }
    let decode_time = t_decode.elapsed();
    finalize_stats(&mut stats, out.len(), decode_time.as_secs_f64());

    Ok(SpeculativeOutput {
        tokens: out,
        ttft,
        decode_time,
        stats,
    })
}

// ---------------------------------------------------------------------------
// Lookahead Decoding (Jacobi N-gram Pool)
// ---------------------------------------------------------------------------

/// Configuration for Lookahead Decoding (Jacobi N-gram pool).
#[derive(Debug, Clone)]
pub struct LookaheadConfig {
    /// Jacobi lookahead window size `W` (number of parallel trajectory slots).
    pub window_size: usize,
    /// N-gram size `N` (`>= 2`). Keys are `(N - 1)`-grams mapping to continuation N-grams.
    pub ngram_size: usize,
    /// Maximum number of candidate continuations `G` returned per `(N - 1)`-gram key.
    pub guess_set_size: usize,
    /// Maximum stored entries per `(N - 1)`-gram key in the pool.
    pub max_pool_entries_per_key: usize,
}

impl Default for LookaheadConfig {
    fn default() -> Self {
        Self {
            window_size: 5,
            ngram_size: 4,
            guess_set_size: 4,
            max_pool_entries_per_key: 8,
        }
    }
}

#[derive(Debug, Clone)]
struct PoolEntry {
    continuation: Vec<usize>,
    count: u64,
    last_seen: u64,
}

/// Jacobi N-gram pool mapping `(N - 1)`-gram context keys to candidate continuations.
#[derive(Debug, Clone)]
pub struct LookaheadPool {
    config: LookaheadConfig,
    pool: HashMap<Vec<usize>, Vec<PoolEntry>>,
    /// Rolling buffer of recent Jacobi window predictions (up to `N` rows).
    jacobi_rows: std::collections::VecDeque<Vec<usize>>,
    key_scratch: Vec<usize>,
    step_counter: u64,
    total_ngrams_recorded: usize,
}

impl LookaheadPool {
    pub fn new(mut config: LookaheadConfig) -> Self {
        config.ngram_size = config.ngram_size.max(2);
        config.window_size = config.window_size.max(1);
        config.guess_set_size = config.guess_set_size.max(1);
        config.max_pool_entries_per_key = config
            .max_pool_entries_per_key
            .max(config.guess_set_size);
        Self {
            config,
            pool: HashMap::new(),
            jacobi_rows: Default::default(),
            key_scratch: Vec::new(),
            step_counter: 0,
            total_ngrams_recorded: 0,
        }
    }

    pub fn config(&self) -> &LookaheadConfig {
        &self.config
    }

    pub fn key_count(&self) -> usize {
        self.pool.len()
    }

    pub fn total_ngrams_recorded(&self) -> usize {
        self.total_ngrams_recorded
    }

    /// Record a single `(key, continuation)` mapping into the N-gram pool.
    fn record_entry(&mut self, key: &[usize], continuation: &[usize]) {
        let key_len = self.config.ngram_size - 1;
        if key.len() != key_len || continuation.is_empty() {
            return;
        }
        self.step_counter += 1;
        let now = self.step_counter;
        let max_per_key = self.config.max_pool_entries_per_key;

        let bucket = match self.pool.get_mut(key) {
            Some(bucket) => bucket,
            None => self.pool.entry(key.to_vec()).or_default(),
        };
        if let Some(existing) = bucket.iter_mut().find(|e| e.continuation == continuation) {
            existing.count += 1;
            existing.last_seen = now;
            self.total_ngrams_recorded += 1;
            return;
        }
        if bucket.len() >= max_per_key {
            // Evict least-frequent (tie-broken by oldest) entry.
            if let Some((evict_idx, _)) = bucket
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.count, e.last_seen))
            {
                bucket.swap_remove(evict_idx);
            }
        }
        bucket.push(PoolEntry {
            continuation: continuation.to_vec(),
            count: 1,
            last_seen: now,
        });
        self.total_ngrams_recorded += 1;
    }

    /// Extract all `(N - 1)`-gram keys and their continuations (up to `N - 1` tokens)
    /// from a contiguous token sequence (e.g., prompt or verified target output).
    pub fn observe_sequence(&mut self, tokens: &[usize]) {
        let key_len = self.config.ngram_size - 1;
        let cont_len = self.config.ngram_size - 1;
        if tokens.len() <= key_len {
            return;
        }
        for i in 0..(tokens.len() - key_len) {
            let key = &tokens[i..i + key_len];
            let end = (i + key_len + cont_len).min(tokens.len());
            let cont = &tokens[i + key_len..end];
            self.record_entry(key, cont);
        }
    }

    /// Accumulate N-grams from a target verification / Jacobi step prediction slice:
    /// - Horizontal N-grams along `predictions`
    /// - Vertical Jacobi trajectory N-grams across the rolling window of size `W`
    pub fn observe_jacobi_step(&mut self, predictions: &[usize]) {
        if predictions.is_empty() {
            return;
        }
        // Horizontal N-grams from the batch predictions themselves.
        self.observe_sequence(predictions);

        // Maintain rolling Jacobi trajectory window of up to `N` steps.
        let w = self.config.window_size;
        let max_rows = self.config.ngram_size;
        let mut row = if self.jacobi_rows.len() == max_rows {
            self.jacobi_rows.pop_front().unwrap()
        } else {
            Vec::new()
        };
        row.clear();
        row.extend_from_slice(&predictions[..predictions.len().min(w)]);
        self.jacobi_rows.push_back(row);

        // Once we have `N` trajectory rows, harvest vertical N-grams across shared slots.
        if self.jacobi_rows.len() == max_rows {
            let min_cols = self
                .jacobi_rows
                .iter()
                .map(Vec::len)
                .min()
                .unwrap_or(0);
            let key_len = self.config.ngram_size - 1;
            let mut key_buf = std::mem::take(&mut self.key_scratch);
            for col in 0..min_cols {
                key_buf.clear();
                for r in 0..key_len {
                    key_buf.push(self.jacobi_rows[r][col]);
                }
                let next_tok = self.jacobi_rows[key_len][col];
                self.record_entry(&key_buf, &[next_tok]);
            }
            self.key_scratch = key_buf;
        }
    }

    /// Query up to `guess_set_size (G)` continuation candidates matching the trailing
    /// `(N - 1)`-gram of `history`, ranked by `(count desc, last_seen desc, len desc)`.
    pub fn query_candidates(&self, history: &[usize]) -> Vec<Vec<usize>> {
        let key_len = self.config.ngram_size - 1;
        if history.len() < key_len {
            return Vec::new();
        }
        let key = &history[history.len() - key_len..];
        let Some(entries) = self.pool.get(key) else {
            return Vec::new();
        };
        let mut ranked: Vec<&PoolEntry> = entries.iter().collect();
        ranked.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| b.last_seen.cmp(&a.last_seen))
                .then_with(|| b.continuation.len().cmp(&a.continuation.len()))
        });
        ranked
            .into_iter()
            .take(self.config.guess_set_size)
            .map(|e| e.continuation.clone())
            .collect()
    }
}

/// End-to-end Lookahead Decoding over any `SpeculativeTarget` (Greedy and Stochastic lossless).
///
/// Accumulates `(N - 1)`-gram -> continuation candidates from the prompt, verified
/// tokens, and target verification predictions, then verifies matching candidates via
/// `SpeculativeTarget::verify_proposal`.
pub fn generate_lookahead<T: SpeculativeTarget + 'static>(
    target: &mut T,
    prompt: &[usize],
    max_tokens: usize,
    config: &LookaheadConfig,
    mut sampler: Sampler,
) -> Result<SpeculativeOutput, Box<dyn Error>> {
    sampler.validate()?;
    if prompt.is_empty() || max_tokens == 0 {
        return Err("empty prompt or zero max_tokens".into());
    }

    let greedy = sampler.temperature == 0.0;
    let mut vout = VerifyBatchOutput::default();
    let mut target_probs = Vec::new();
    let mut verify_in = Vec::new();

    let mut pool = LookaheadPool::new(config.clone());
    pool.observe_sequence(prompt);

    let t_prefill = Instant::now();
    let first = if let Some(qwen) = (&mut *target as &mut dyn Any).downcast_mut::<QwenModel>() {
        qwen.prefill_fast(prompt, greedy, &mut sampler)?
    } else {
        prefill_target(target, prompt, greedy, &mut sampler, &mut vout)?
    };
    let ttft = t_prefill.elapsed();

    let mut out = Vec::with_capacity(max_tokens);
    out.push(first);
    let mut history = Vec::with_capacity(prompt.len() + max_tokens);
    history.extend_from_slice(prompt);
    history.push(first);
    let tail_start = history.len().saturating_sub(pool.config().ngram_size * 2);
    pool.observe_sequence(&history[tail_start..]);

    let mut pos = prompt.len();
    let mut stats = SpeculativeStats::default();

    let t_decode = Instant::now();
    while out.len() < max_tokens {
        let remaining = max_tokens - out.len();
        let max_k = remaining.saturating_sub(1);
        let last_token = *out.last().unwrap();

        let candidates = if max_k == 0 {
            Vec::new()
        } else {
            pool.query_candidates(&history)
        };

        // Select the top-ranked candidate from the guess set (or fall back to a
        // 1-token step when no N-gram candidate matches yet).
        let mut draft = candidates.into_iter().next().unwrap_or_default();
        if draft.len() > max_k {
            draft.truncate(max_k);
        }

        if draft.is_empty() {
            if let Some(qwen) = (&mut *target as &mut dyn Any).downcast_mut::<QwenModel>() {
                // Fast 1-token CUDA Graph path when no N-gram candidate matches (k == 0).
                let next = qwen.step_single_fast(last_token, pos, greedy, &mut sampler)?;
                pool.observe_jacobi_step(&[next]);
                stats.verify_steps += 1;
                if out.len() < max_tokens {
                    out.push(next);
                    history.push(next);
                }
                let obs_start = history
                    .len()
                    .saturating_sub(pool.config().ngram_size * 2 + 1);
                pool.observe_sequence(&history[obs_start..]);
                pos += 1;
                continue;
            }
        }

        let k = draft.len();
        verify_in.clear();
        verify_in.reserve(k + 1);
        verify_in.push(last_token);
        verify_in.extend_from_slice(&draft);

        let mode = if greedy {
            VerificationMode::Greedy
        } else {
            VerificationMode::Stochastic {
                sampler: &mut sampler,
                draft_probabilities: None,
                probabilities: &mut target_probs,
            }
        };
        let (accepted, bonus) = target.verify_proposal(&verify_in, pos, false, mode, &mut vout)?;

        // Harvest N-grams from target verification predictions (Jacobi step feedback).
        if !vout.greedy_tokens.is_empty() {
            pool.observe_jacobi_step(&vout.greedy_tokens);
        }

        stats.draft_tokens += k;
        stats.accepted_tokens += accepted;
        stats.verify_steps += 1;

        for &tok in &verify_in[1..1 + accepted] {
            if out.len() < max_tokens {
                out.push(tok);
                history.push(tok);
            }
        }
        if out.len() < max_tokens {
            out.push(bonus);
            history.push(bonus);
        }
        let obs_start = history
            .len()
            .saturating_sub(pool.config().ngram_size * 2 + accepted + 1);
        pool.observe_sequence(&history[obs_start..]);

        pos += 1 + accepted;
    }
    let decode_time = t_decode.elapsed();
    finalize_stats(&mut stats, out.len(), decode_time.as_secs_f64());

    Ok(SpeculativeOutput {
        tokens: out,
        ttft,
        decode_time,
        stats,
    })
}
