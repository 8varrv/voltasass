//! DFlash & DFlash 2 (Block Diffusion Speculative Decoding, 2026) prototype module.
//!
//! References:
//! - DFlash: "DFlash: Block Diffusion for Flash Speculative Decoding" (arXiv:2602.06036, 2026)
//! - DFlash 2: "DFlash 2: Keep Drafting Parallel" (Inco AI, 2026)
//!
//! Architecture summary:
//! - Multi-layer target context feature fusion (`fc` + `hidden_norm`)
//! - Parallel block input `[last_token, MASK, ..., MASK]` of length `block_size`
//! - Target-conditioned bidirectional block attention + SwiGLU MLP
//! - DFlash 2 extensions:
//!   1. Lightweight depthwise 1D convolution across adjacent block positions
//!   2. Coherent candidate path selector (Viterbi dynamic programming over top-k candidates)
//! - Lossless integration with `voltasass_engine::speculative::SpeculativeTarget`

use std::{error::Error, time::{Duration, Instant}};
use voltasass_engine::{
    sampling::Sampler,
    speculative::{SpeculativeStats, SpeculativeTarget, VerificationMode},
    VerifyBatchOutput,
};

/// DFlash architecture variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashVariant {
    /// Original DFlash (arXiv:2602.06036): parallel block diffusion with target K/V injection.
    V1,
    /// DFlash 2 (Inco AI, 2026): adds local depthwise 1D convolution and coherent path selection.
    V2,
}

/// Configuration for DFlash / DFlash 2 drafter models.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlashConfig {
    pub variant: DFlashVariant,
    /// Total parallel block length including the anchor token (`block_size - 1` masked slots).
    pub block_size: usize,
    /// Mask token ID used to fill parallel draft slots `1..block_size`.
    pub mask_token_id: usize,
    /// Hidden dimension `H`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Number of block diffusion decoder layers.
    pub num_layers: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Per-head attention dimension.
    pub head_dim: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Layer indices of the target model whose hidden features are concatenated and fused.
    pub target_layer_ids: Vec<usize>,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// If true, reuse `embed_tokens` as tied `lm_head` weights; otherwise allocate an independent `lm_head`.
    pub share_lm_head: bool,
    /// Maximum context feature window retained for K/V conditioning.
    pub max_context_window: usize,
    /// DFlash 2: lightweight depthwise 1D convolution kernel width across adjacent block positions (e.g. 3).
    pub local_conv_kernel: usize,
    /// DFlash 2: number of top candidates kept per block position for path selection.
    pub candidate_top_k: usize,
    /// DFlash 2: weight of adjacent transition coherence in `select_coherent_path`.
    pub coherence_weight: f32,
}

impl DFlashConfig {
    /// Validate configuration invariants before model construction or inference.
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size < 2 {
            return Err("block_size must be at least 2 (anchor + >=1 mask slot)".to_string());
        }
        if self.hidden_size == 0 {
            return Err("hidden_size must be > 0".to_string());
        }
        if self.intermediate_size == 0 {
            return Err("intermediate_size must be > 0".to_string());
        }
        if self.num_layers == 0 {
            return Err("num_layers must be > 0".to_string());
        }
        if self.num_heads == 0 || self.head_dim == 0 {
            return Err("num_heads and head_dim must be > 0".to_string());
        }
        if self.vocab_size == 0 {
            return Err("vocab_size must be > 0".to_string());
        }
        if self.mask_token_id >= self.vocab_size {
            return Err("mask_token_id must be < vocab_size".to_string());
        }
        if self.target_layer_ids.is_empty() {
            return Err("target_layer_ids must not be empty".to_string());
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err("rms_norm_eps must be finite and > 0".to_string());
        }
        if self.max_context_window == 0 {
            return Err("max_context_window must be > 0".to_string());
        }
        if self.variant == DFlashVariant::V2 {
            if self.local_conv_kernel == 0 {
                return Err("local_conv_kernel must be >= 1 for DFlash V2".to_string());
            }
            if self.candidate_top_k == 0 {
                return Err("candidate_top_k must be >= 1 for DFlash V2".to_string());
            }
            if !self.coherence_weight.is_finite() || self.coherence_weight < 0.0 {
                return Err("coherence_weight must be finite and >= 0".to_string());
            }
        }
        Ok(())
    }

    /// Number of parallel draft tokens predicted per forward pass (`block_size - 1`).
    pub fn draft_len(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    /// Expected Safetensors tensor names for this configuration.
    pub fn expected_weight_names(&self) -> Vec<String> {
        let mut names = vec![
            "embed_tokens.weight".to_string(),
            "fc.weight".to_string(),
            "hidden_norm.weight".to_string(),
        ];
        for i in 0..self.num_layers {
            let p = format!("layers.{i}");
            names.push(format!("{p}.input_layernorm.weight"));
            names.push(format!("{p}.self_attn.q_proj.weight"));
            names.push(format!("{p}.self_attn.k_proj.weight"));
            names.push(format!("{p}.self_attn.v_proj.weight"));
            names.push(format!("{p}.self_attn.o_proj.weight"));
            names.push(format!("{p}.self_attn.q_norm.weight"));
            names.push(format!("{p}.self_attn.k_norm.weight"));
            if self.variant == DFlashVariant::V2 {
                names.push(format!("{p}.local_conv.norm.weight"));
                names.push(format!("{p}.local_conv.conv1d.weight"));
                names.push(format!("{p}.local_conv.conv1d.bias"));
            }
            names.push(format!("{p}.post_attention_layernorm.weight"));
            names.push(format!("{p}.mlp.gate_proj.weight"));
            names.push(format!("{p}.mlp.up_proj.weight"));
            names.push(format!("{p}.mlp.down_proj.weight"));
        }
        names.push("norm.weight".to_string());
        if !self.share_lm_head {
            names.push("lm_head.weight".to_string());
        }
        names
    }
}

/// DFlash 2 lightweight depthwise 1D convolution block across adjacent block positions.
#[derive(Debug, Clone)]
pub struct DepthwiseConv1d {
    /// Pre-conv RMSNorm scale `[H]`.
    pub norm: Vec<f32>,
    /// Depthwise kernel weights `[H, kernel_size]` (row-major by channel).
    pub weight: Vec<f32>,
    /// Per-channel bias `[H]`.
    pub bias: Vec<f32>,
    pub kernel_size: usize,
}

/// One DFlash / DFlash 2 block diffusion decoder layer.
#[derive(Debug, Clone)]
pub struct DFlashLayer {
    pub input_layernorm: Vec<f32>,
    /// `[num_heads * head_dim, H]`
    pub q_proj: Vec<f32>,
    /// `[num_heads * head_dim, H]`
    pub k_proj: Vec<f32>,
    /// `[num_heads * head_dim, H]`
    pub v_proj: Vec<f32>,
    /// `[H, num_heads * head_dim]`
    pub o_proj: Vec<f32>,
    /// Per-head QK RMSNorm `[head_dim]`
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// DFlash 2 local depthwise 1D convolution across block positions (`None` in V1).
    pub local_conv: Option<DepthwiseConv1d>,
    pub post_attention_layernorm: Vec<f32>,
    /// SwiGLU projections: `[intermediate_size, H]`, `[intermediate_size, H]`, `[H, intermediate_size]`.
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Result of a single parallel block diffusion forward pass.
#[derive(Debug, Clone)]
pub struct DFlashForwardOutput {
    /// Logits for the `block_size - 1` masked positions, row-major `[draft_len * vocab_size]`.
    pub logits: Vec<f32>,
    /// Final hidden states for all `block_size` positions, row-major `[block_size * hidden_size]`.
    pub block_hidden: Vec<f32>,
}

/// Result of DFlash 2 coherent candidate path selection.
#[derive(Debug, Clone)]
pub struct CoherentPathResult {
    /// Selected draft token sequence of length `draft_len`.
    pub tokens: Vec<usize>,
    /// Total dynamic programming path score (log-prob + weighted transition coherence).
    pub total_score: f32,
    /// Per-position top-k candidates `(token_id, log_prob)` considered by the selector.
    pub candidates: Vec<Vec<(usize, f32)>>,
}

/// Complete output of `generate_dflash`.
#[derive(Debug, Clone)]
pub struct DFlashOutput {
    pub tokens: Vec<usize>,
    pub ttft: Duration,
    pub decode_time: Duration,
    pub stats: SpeculativeStats,
}

/// DFlash / DFlash 2 parallel block diffusion drafter.
#[derive(Debug, Clone)]
pub struct DFlashDrafter {
    config: DFlashConfig,
    /// Token embedding table `[vocab_size, H]`.
    pub embed_tokens: Vec<f32>,
    /// Multi-layer target feature fusion projection `[H, len(target_layer_ids) * H]`.
    pub fc: Vec<f32>,
    /// Post-fusion RMSNorm `[H]`.
    pub hidden_norm: Vec<f32>,
    /// Block diffusion decoder layers.
    pub layers: Vec<DFlashLayer>,
    /// Final RMSNorm `[H]`.
    pub norm: Vec<f32>,
    /// Independent LM head `[vocab_size, H]`; `None` when `share_lm_head` is true (ties to `embed_tokens`).
    pub lm_head: Option<Vec<f32>>,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform value in `[-1.0, 1.0]`.
    fn next_signed_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        2.0 * u - 1.0
    }

    fn fill_scaled(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_signed_f32() * scale);
        }
        out
    }

    fn fill_norm(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(1.0 + 0.05 * self.next_signed_f32());
        }
        out
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rmsnorm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as f32;
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / ((sum_sq / n) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let n = x.len() as f32;
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / ((sum_sq / n) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// Row-major matrix-vector product: `y[r] = dot(w[r, :], x)`.
fn matvec_into(w: &[f32], x: &[f32], y: &mut [f32]) {
    let in_dim = x.len();
    debug_assert_eq!(w.len(), y.len() * in_dim);
    for (r, slot) in y.iter_mut().enumerate() {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for c in 0..in_dim {
            acc += row[c] * x[c];
        }
        *slot = acc;
    }
}

/// Apply standard rotary positional embedding (RoPE) in-place to one head vector `[head_dim]`.
fn apply_rope_head(vec: &mut [f32], pos: usize) {
    let d = vec.len();
    let half = d / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f32;
    for i in 0..half {
        let freq = 10_000.0f32.powf(-(2.0 * i as f32) / d as f32);
        let theta = pos_f * freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_t - x1 * sin_t;
        vec[i + half] = x0 * sin_t + x1 * cos_t;
    }
}

fn softmax_inplace(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let max_val = xs
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in xs.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in xs.iter_mut() {
            *v *= inv;
        }
    } else {
        let uniform = 1.0 / xs.len() as f32;
        for v in xs.iter_mut() {
            *v = uniform;
        }
    }
}

fn log_normalizer(xs: &[f32]) -> f32 {
    let max_val = xs
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = xs.iter().map(|&v| (v - max_val).exp()).sum();
    max_val + sum_exp.ln()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 && denom.is_finite() {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Adjacent token transition score used by DFlash 2's coherent candidate path selector.
/// Combines embedding cosine similarity with a repetition penalty for consecutive identical tokens.
pub fn token_transition_score(
    prev_token: usize,
    cur_token: usize,
    embed_tokens: &[f32],
    hidden_size: usize,
) -> f32 {
    let vocab = embed_tokens.len() / hidden_size;
    if prev_token >= vocab || cur_token >= vocab || hidden_size == 0 {
        return 0.0;
    }
    let a = &embed_tokens[prev_token * hidden_size..(prev_token + 1) * hidden_size];
    let b = &embed_tokens[cur_token * hidden_size..(cur_token + 1) * hidden_size];
    let cos = cosine_similarity(a, b);
    if prev_token == cur_token {
        cos - 0.5
    } else {
        cos
    }
}

/// DFlash 2 coherent candidate path selector (Viterbi dynamic programming).
///
/// Given parallel block logits of shape `[draft_len, vocab_size]`, selects the
/// highest-scoring sequence of tokens across the top-`top_k` candidates at each
/// position by combining token log-probability and weighted adjacent transition
/// coherence (`coherence_weight * transition_score(prev, cur)`).
pub fn select_coherent_path(
    block_logits: &[f32],
    vocab_size: usize,
    anchor_token: usize,
    embed_tokens: &[f32],
    hidden_size: usize,
    top_k: usize,
    coherence_weight: f32,
) -> Result<CoherentPathResult, String> {
    if vocab_size == 0 {
        return Err("vocab_size must be > 0".to_string());
    }
    if hidden_size == 0 || embed_tokens.len() != vocab_size * hidden_size {
        return Err("embed_tokens shape mismatch with vocab_size * hidden_size".to_string());
    }
    if block_logits.is_empty() || !block_logits.len().is_multiple_of(vocab_size) {
        return Err("block_logits length must be a non-zero multiple of vocab_size".to_string());
    }
    if top_k == 0 {
        return Err("top_k must be >= 1".to_string());
    }
    if !coherence_weight.is_finite() || coherence_weight < 0.0 {
        return Err("coherence_weight must be finite and >= 0".to_string());
    }

    let draft_len = block_logits.len() / vocab_size;
    let k = top_k.min(vocab_size);
    let mut candidates: Vec<Vec<(usize, f32)>> = Vec::with_capacity(draft_len);

    let mut ranked = Vec::with_capacity(vocab_size);
    for pos in 0..draft_len {
        let row = &block_logits[pos * vocab_size..(pos + 1) * vocab_size];
        if row.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite logit at draft position {pos}"));
        }
        let lse = log_normalizer(row);
        ranked.clear();
        ranked.extend(row.iter().enumerate().map(|(id, &v)| (id, v - lse)));
        let order = |a: &(usize, f32), b: &(usize, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if k < ranked.len() {
            ranked.select_nth_unstable_by(k, order);
        }
        ranked[..k].sort_unstable_by(order);
        candidates.push(ranked[..k].to_vec());
    }

    let mut previous = vec![0.0; k];
    let mut current = vec![0.0; k];
    let mut back = vec![0usize; draft_len * k];

    for (j, &(tok, lp)) in candidates[0].iter().enumerate() {
        let trans = if coherence_weight > 0.0 {
            coherence_weight * token_transition_score(anchor_token, tok, embed_tokens, hidden_size)
        } else {
            0.0
        };
        previous[j] = lp + trans;
    }

    for pos in 1..draft_len {
        for (j, &(cur_tok, cur_lp)) in candidates[pos].iter().enumerate() {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_prev = 0usize;
            for (i, &(prev_tok, _)) in candidates[pos - 1].iter().enumerate() {
                let trans = if coherence_weight > 0.0 {
                    coherence_weight
                        * token_transition_score(prev_tok, cur_tok, embed_tokens, hidden_size)
                } else {
                    0.0
                };
                let score = previous[i] + cur_lp + trans;
                if score > best_score {
                    best_score = score;
                    best_prev = i;
                }
            }
            current[j] = best_score;
            back[pos * k + j] = best_prev;
        }
        std::mem::swap(&mut current, &mut previous);
    }

    let mut best_last = 0usize;
    let mut best_total = f32::NEG_INFINITY;
    for (j, &score) in previous.iter().enumerate() {
        if score > best_total {
            best_total = score;
            best_last = j;
        }
    }

    let mut tokens = vec![0usize; draft_len];
    let mut idx = best_last;
    for pos in (0..draft_len).rev() {
        tokens[pos] = candidates[pos][idx].0;
        if pos > 0 {
            idx = back[pos * k + idx];
        }
    }

    Ok(CoherentPathResult {
        tokens,
        total_score: best_total,
        candidates,
    })
}

impl DFlashDrafter {
    /// Build a deterministic synthetic DFlash / DFlash 2 drafter from `cfg` and `seed`.
    pub fn new_synthetic(cfg: DFlashConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let mut rng = SplitMix64::new(seed);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let num_target_layers = cfg.target_layer_ids.len();

        let embed_scale = 1.0 / (h as f32).sqrt();
        let fc_scale = 1.0 / ((num_target_layers * h) as f32).sqrt();
        let proj_scale = 1.0 / (h as f32).sqrt();
        let o_scale = 1.0 / (q_dim as f32).sqrt();
        let down_scale = 1.0 / (inter as f32).sqrt();

        let embed_tokens = rng.fill_scaled(cfg.vocab_size * h, embed_scale);
        let fc = rng.fill_scaled(h * num_target_layers * h, fc_scale);
        let hidden_norm = rng.fill_norm(h);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let local_conv = if cfg.variant == DFlashVariant::V2 {
                let k = cfg.local_conv_kernel;
                let mut weight = rng.fill_scaled(h * k, 0.25 / (k as f32).sqrt());
                // Emphasize center tap for stable identity-like residual initialization.
                let center = k / 2;
                for ch in 0..h {
                    weight[ch * k + center] += 0.35;
                }
                let bias = rng.fill_scaled(h, 0.02);
                let norm = rng.fill_norm(h);
                Some(DepthwiseConv1d {
                    norm,
                    weight,
                    bias,
                    kernel_size: k,
                })
            } else {
                None
            };

            layers.push(DFlashLayer {
                input_layernorm: rng.fill_norm(h),
                q_proj: rng.fill_scaled(q_dim * h, proj_scale),
                k_proj: rng.fill_scaled(q_dim * h, proj_scale),
                v_proj: rng.fill_scaled(q_dim * h, proj_scale),
                o_proj: rng.fill_scaled(h * q_dim, o_scale),
                q_norm: rng.fill_norm(cfg.head_dim),
                k_norm: rng.fill_norm(cfg.head_dim),
                local_conv,
                post_attention_layernorm: rng.fill_norm(h),
                gate_proj: rng.fill_scaled(inter * h, proj_scale),
                up_proj: rng.fill_scaled(inter * h, proj_scale),
                down_proj: rng.fill_scaled(h * inter, down_scale),
            });
        }

        let norm = rng.fill_norm(h);
        let lm_head = if cfg.share_lm_head {
            None
        } else {
            Some(rng.fill_scaled(cfg.vocab_size * h, proj_scale))
        };

        Ok(Self {
            config: cfg,
            embed_tokens,
            fc,
            hidden_norm,
            layers,
            norm,
            lm_head,
        })
    }

    pub fn config(&self) -> &DFlashConfig {
        &self.config
    }

    /// Return the expected Safetensors weight tensor names for this drafter.
    pub fn expected_weight_names(&self) -> Vec<String> {
        self.config.expected_weight_names()
    }

    /// Fuse concatenated multi-layer target hidden states `[ctx_len, L * H]` into `[ctx_len, H]`.
    pub fn fuse_target_features(&self, target_multi_hidden: &[f32]) -> Result<Vec<f32>, String> {
        let h = self.config.hidden_size;
        let in_dim = self.config.target_layer_ids.len() * h;
        if target_multi_hidden.is_empty() {
            return Ok(Vec::new());
        }
        if !target_multi_hidden.len().is_multiple_of(in_dim) {
            return Err(format!(
                "target_multi_hidden len {} is not a multiple of len(target_layer_ids) * H ({in_dim})",
                target_multi_hidden.len()
            ));
        }
        let ctx_len = target_multi_hidden.len() / in_dim;
        let mut fused = vec![0.0f32; ctx_len * h];
        for pos in 0..ctx_len {
            let src = &target_multi_hidden[pos * in_dim..(pos + 1) * in_dim];
            let dst = &mut fused[pos * h..(pos + 1) * h];
            matvec_into(&self.fc, src, dst);
            rmsnorm_inplace(dst, &self.hidden_norm, self.config.rms_norm_eps);
        }
        Ok(fused)
    }

    /// Run one parallel block diffusion forward pass for `[last_token, MASK, ..., MASK]`,
    /// returning logits for all `block_size - 1` masked positions in a single pass.
    pub fn forward_block(
        &self,
        last_token: usize,
        target_multi_hidden: &[f32],
    ) -> Result<DFlashForwardOutput, String> {
        let cfg = &self.config;
        if last_token >= cfg.vocab_size {
            return Err(format!(
                "last_token {last_token} out of range for vocab_size {}",
                cfg.vocab_size
            ));
        }

        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let nh = cfg.num_heads;
        let hd = cfg.head_dim;
        let q_dim = nh * hd;
        let eps = cfg.rms_norm_eps;

        let context = self.fuse_target_features(target_multi_hidden)?;
        let ctx_len = context.len() / h;
        let kv_len = ctx_len + b;

        // Build block input embeddings: [last_token, MASK, ..., MASK]
        let mut x = vec![0.0f32; b * h];
        x[0..h].copy_from_slice(&self.embed_tokens[last_token * h..(last_token + 1) * h]);
        let mask_emb =
            &self.embed_tokens[cfg.mask_token_id * h..(cfg.mask_token_id + 1) * h];
        for pos in 1..b {
            x[pos * h..(pos + 1) * h].copy_from_slice(mask_emb);
        }

        let mut x_norm = vec![0.0f32; b * h];
        let mut conv_norm = vec![0.0f32; b * h];
        let mut q_buf = vec![0.0f32; b * q_dim];
        let mut k_buf = vec![0.0f32; kv_len * q_dim];
        let mut v_buf = vec![0.0f32; kv_len * q_dim];
        let mut scores = vec![0.0f32; kv_len];
        let mut attn_concat = vec![0.0f32; q_dim];
        let mut projected = vec![0.0; h];
        let mut gate = vec![0.0; cfg.intermediate_size];
        let mut up = vec![0.0; cfg.intermediate_size];
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        for layer in &self.layers {
            // 1. Pre-attention RMSNorm on block tokens.
            for pos in 0..b {
                rmsnorm_into(
                    &x[pos * h..(pos + 1) * h],
                    &layer.input_layernorm,
                    eps,
                    &mut x_norm[pos * h..(pos + 1) * h],
                );
            }

            // 2. Compute K/V from target context features (positions 0..ctx_len).
            for c in 0..ctx_len {
                let c_vec = &context[c * h..(c + 1) * h];
                let k = &mut k_buf[c * q_dim..(c + 1) * q_dim];
                matvec_into(&layer.k_proj, c_vec, k);
                matvec_into(&layer.v_proj, c_vec, &mut v_buf[c * q_dim..(c + 1) * q_dim]);
                for head in 0..nh {
                    let slice = &mut k[head * hd..(head + 1) * hd];
                    rmsnorm_inplace(slice, &layer.k_norm, eps);
                    apply_rope_head(slice, c);
                }
            }

            // 3. Compute Q/K/V from block positions (positions ctx_len..ctx_len + b).
            for pos in 0..b {
                let row = &x_norm[pos * h..(pos + 1) * h];
                let rope_pos = ctx_len + pos;
                let kv_range = rope_pos * q_dim..(rope_pos + 1) * q_dim;
                let q = &mut q_buf[pos * q_dim..(pos + 1) * q_dim];
                let k = &mut k_buf[kv_range.clone()];
                matvec_into(&layer.q_proj, row, q);
                matvec_into(&layer.k_proj, row, k);
                matvec_into(&layer.v_proj, row, &mut v_buf[kv_range]);
                for head in 0..nh {
                    let q_head = &mut q[head * hd..(head + 1) * hd];
                    rmsnorm_inplace(q_head, &layer.q_norm, eps);
                    apply_rope_head(q_head, rope_pos);

                    let k_head = &mut k[head * hd..(head + 1) * hd];
                    rmsnorm_inplace(k_head, &layer.k_norm, eps);
                    apply_rope_head(k_head, rope_pos);
                }
            }

            // 4. Bidirectional block attention over [context_features, block_tokens].
            for pos in 0..b {
                attn_concat.fill(0.0);
                for head in 0..nh {
                    let q_head = &q_buf[pos * q_dim + head * hd..pos * q_dim + (head + 1) * hd];
                    for kv_pos in 0..kv_len {
                        let k_head =
                            &k_buf[kv_pos * q_dim + head * hd..kv_pos * q_dim + (head + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_head[d] * k_head[d];
                        }
                        scores[kv_pos] = dot * inv_sqrt_hd;
                    }
                    softmax_inplace(&mut scores);
                    let out_head = &mut attn_concat[head * hd..(head + 1) * hd];
                    for kv_pos in 0..kv_len {
                        let w = scores[kv_pos];
                        let v_head =
                            &v_buf[kv_pos * q_dim + head * hd..kv_pos * q_dim + (head + 1) * hd];
                        for d in 0..hd {
                            out_head[d] += w * v_head[d];
                        }
                    }
                }
                matvec_into(&layer.o_proj, &attn_concat, &mut projected);
                let x_row = &mut x[pos * h..(pos + 1) * h];
                for d in 0..h {
                    x_row[d] += projected[d];
                }
            }

            // 5. DFlash 2 lightweight depthwise 1D convolution across adjacent block positions.
            if let Some(conv) = &layer.local_conv {
                for pos in 0..b {
                    rmsnorm_into(
                        &x[pos * h..(pos + 1) * h],
                        &conv.norm,
                        eps,
                        &mut conv_norm[pos * h..(pos + 1) * h],
                    );
                }
                let k_size = conv.kernel_size;
                let half = (k_size / 2) as isize;
                for pos in 0..b {
                    for ch in 0..h {
                        let mut acc = conv.bias[ch];
                        for tap in 0..k_size {
                            let src_pos = pos as isize + tap as isize - half;
                            if src_pos >= 0 && (src_pos as usize) < b {
                                acc += conv_norm[src_pos as usize * h + ch]
                                    * conv.weight[ch * k_size + tap];
                            }
                        }
                        x[pos * h + ch] += silu(acc);
                    }
                }
            }

            // 6. SwiGLU MLP with residual connection.
            for pos in 0..b {
                rmsnorm_into(
                    &x[pos * h..(pos + 1) * h],
                    &layer.post_attention_layernorm,
                    eps,
                    &mut x_norm[pos * h..(pos + 1) * h],
                );
                let row = &x_norm[pos * h..(pos + 1) * h];
                matvec_into(&layer.gate_proj, row, &mut gate);
                matvec_into(&layer.up_proj, row, &mut up);
                for i in 0..cfg.intermediate_size {
                    gate[i] = silu(gate[i]) * up[i];
                }
                matvec_into(&layer.down_proj, &gate, &mut projected);
                let x_row = &mut x[pos * h..(pos + 1) * h];
                for d in 0..h {
                    x_row[d] += projected[d];
                }
            }
        }

        // 7. Final RMSNorm across all block positions.
        let mut block_hidden = vec![0.0f32; b * h];
        for pos in 0..b {
            rmsnorm_into(
                &x[pos * h..(pos + 1) * h],
                &self.norm,
                eps,
                &mut block_hidden[pos * h..(pos + 1) * h],
            );
        }

        // 8. Parallel LM head over the `block_size - 1` masked positions (indices 1..b).
        let lm_weight = self.lm_head.as_deref().unwrap_or(&self.embed_tokens);
        let draft_len = cfg.draft_len();
        let v = cfg.vocab_size;
        let mut logits = vec![0.0f32; draft_len * v];
        for slot in 0..draft_len {
            let pos = slot + 1;
            let h_vec = &block_hidden[pos * h..(pos + 1) * h];
            matvec_into(lm_weight, h_vec, &mut logits[slot * v..(slot + 1) * v]);
        }

        Ok(DFlashForwardOutput {
            logits,
            block_hidden,
        })
    }

    /// Run DFlash 2's coherent candidate path selector using this drafter's embedding table and config.
    pub fn select_coherent_path(
        &self,
        block_logits: &[f32],
        anchor_token: usize,
    ) -> Result<CoherentPathResult, String> {
        select_coherent_path(
            block_logits,
            self.config.vocab_size,
            anchor_token,
            &self.embed_tokens,
            self.config.hidden_size,
            self.config.candidate_top_k,
            self.config.coherence_weight,
        )
    }

    /// Propose up to `max_draft` greedy draft tokens in a single parallel block forward pass.
    pub fn draft_greedy(
        &self,
        last_token: usize,
        target_multi_hidden: &[f32],
        max_draft: usize,
    ) -> Result<Vec<usize>, String> {
        let take = max_draft.min(self.config.draft_len());
        if take == 0 {
            return Ok(Vec::new());
        }
        let fwd = self.forward_block(last_token, target_multi_hidden)?;
        let v = self.config.vocab_size;
        let active_logits = &fwd.logits[..take * v];

        match self.config.variant {
            DFlashVariant::V1 => {
                let mut tokens = Vec::with_capacity(take);
                for slot in 0..take {
                    let row = &active_logits[slot * v..(slot + 1) * v];
                    tokens.push(argmax_f32(row)?);
                }
                Ok(tokens)
            }
            DFlashVariant::V2 => {
                let path = self.select_coherent_path(active_logits, last_token)?;
                Ok(path.tokens)
            }
        }
    }

    /// Propose up to `max_draft` stochastic draft tokens together with their exact normalized
    /// draft probability distributions `q_j` for lossless Leviathan et al. rejection sampling.
    pub fn draft_stochastic(
        &self,
        last_token: usize,
        target_multi_hidden: &[f32],
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>), String> {
        let take = max_draft.min(self.config.draft_len());
        if take == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let fwd = self.forward_block(last_token, target_multi_hidden)?;
        let v = self.config.vocab_size;
        let mut tokens = Vec::with_capacity(take);
        let mut probs = Vec::with_capacity(take);
        let mut prev_tok = last_token;

        for slot in 0..take {
            let base_row = &fwd.logits[slot * v..(slot + 1) * v];
            let q = match self.config.variant {
                DFlashVariant::V1 => sampler
                    .probabilities(base_row)
                    .map_err(|e| e.to_string())?,
                DFlashVariant::V2 => {
                    // Bias top-k candidates by transition coherence from `prev_tok` while
                    // keeping `q` as the exact sampling distribution for lossless verification.
                    let mut adjusted = base_row.to_vec();
                    if self.config.coherence_weight > 0.0 {
                        let k = self.config.candidate_top_k.min(v);
                        let mut ranked: Vec<(usize, f32)> = base_row
                            .iter()
                            .copied()
                            .enumerate()
                            .filter(|(_, x)| x.is_finite())
                            .collect();
                        ranked.sort_unstable_by(|a, b| {
                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                        });
                        ranked.truncate(k);
                        for (tok, _) in ranked {
                            let trans = token_transition_score(
                                prev_tok,
                                tok,
                                &self.embed_tokens,
                                self.config.hidden_size,
                            );
                            adjusted[tok] += self.config.coherence_weight * trans;
                        }
                    }
                    sampler
                        .probabilities(&adjusted)
                        .map_err(|e| e.to_string())?
                }
            };
            let sampled = sample_from_probs(&q, sampler);
            tokens.push(sampled);
            probs.push(q);
            prev_tok = sampled;
        }

        Ok((tokens, probs))
    }
}

fn argmax_f32(xs: &[f32]) -> Result<usize, String> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite logit at index {i}"));
        }
        if v > best_val {
            best_val = v;
            best_idx = Some(i);
        }
    }
    best_idx.ok_or_else(|| "empty logit slice".to_string())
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

/// Append newly committed target hidden rows into the multi-layer context buffer `[ctx_len, L * H]`.
///
/// Accepts either:
/// - full multi-layer features (`rows * L * H`),
/// - single-layer final hidden states (`rows * H`, replicated across `L` slots), or
/// - empty `hidden_states` (falls back to the drafter's token embeddings for `committed_tokens`).
fn append_context_features(
    ctx_multi_hidden: &mut Vec<f32>,
    hidden_states: &[f32],
    committed_tokens: &[usize],
    drafter: &DFlashDrafter,
) {
    let cfg = drafter.config();
    let h = cfg.hidden_size;
    let l = cfg.target_layer_ids.len();
    let stride = l * h;
    let rows = committed_tokens.len();
    if rows == 0 {
        return;
    }

    if hidden_states.len() >= rows * stride {
        ctx_multi_hidden.extend_from_slice(&hidden_states[..rows * stride]);
    } else if hidden_states.len() >= rows * h {
        for r in 0..rows {
            let row = &hidden_states[r * h..(r + 1) * h];
            for _ in 0..l {
                ctx_multi_hidden.extend_from_slice(row);
            }
        }
    } else {
        for &tok in committed_tokens {
            let emb = if tok < cfg.vocab_size {
                &drafter.embed_tokens[tok * h..(tok + 1) * h]
            } else {
                &drafter.embed_tokens[..h]
            };
            for _ in 0..l {
                ctx_multi_hidden.extend_from_slice(emb);
            }
        }
    }

    let max_elems = cfg.max_context_window * stride;
    if ctx_multi_hidden.len() > max_elems {
        let drop_elems = ctx_multi_hidden.len() - max_elems;
        ctx_multi_hidden.drain(0..drop_elems);
    }
}

/// End-to-end lossless DFlash / DFlash 2 speculative decoding loop for any `SpeculativeTarget`.
pub fn generate_dflash<T: SpeculativeTarget>(
    target: &mut T,
    drafter: &DFlashDrafter,
    prompt: &[usize],
    max_tokens: usize,
    mut sampler: Sampler,
) -> Result<DFlashOutput, Box<dyn Error>> {
    sampler.validate()?;
    drafter.config().validate()?;
    if prompt.is_empty() || max_tokens == 0 {
        return Err("prompt must be non-empty and max_tokens must be > 0".into());
    }
    if target.vocabulary_size() != drafter.config().vocab_size {
        return Err(format!(
            "target vocabulary_size ({}) != drafter vocab_size ({})",
            target.vocabulary_size(),
            drafter.config().vocab_size
        )
        .into());
    }

    let greedy = sampler.temperature == 0.0;
    let vocab = target.vocabulary_size();
    let mut vout = VerifyBatchOutput::default();
    let mut target_probs = Vec::new();
    let mut ctx_multi_hidden = Vec::new();

    // 1. Prefill prompt through `SpeculativeTarget::verify_rows` + `settle_rows`.
    let t_prefill = Instant::now();
    target.verify_rows(prompt, 0, !greedy, true, &mut vout)?;
    target.settle_rows(0, prompt.len(), prompt.len())?;

    let first_token = if greedy {
        *vout
            .greedy_tokens
            .last()
            .ok_or("prefill returned empty greedy_tokens")?
    } else {
        let logits = vout
            .logits
            .as_deref()
            .ok_or("prefill missing logits in stochastic mode")?;
        if logits.len() < prompt.len() * vocab {
            return Err("prefill logits shorter than prompt_len * vocab_size".into());
        }
        let last_row = &logits[(prompt.len() - 1) * vocab..prompt.len() * vocab];
        sampler.sample(last_row)?
    };
    let ttft = t_prefill.elapsed();

    append_context_features(&mut ctx_multi_hidden, &vout.hidden_states, prompt, drafter);

    let mut out = Vec::with_capacity(max_tokens);
    out.push(first_token);

    let mut pos = prompt.len();
    let mut stats = SpeculativeStats::default();
    let mut verify_in = Vec::with_capacity(drafter.config().block_size);

    // 2. Parallel block draft -> lossless target verify loop.
    let t_decode = Instant::now();
    while out.len() < max_tokens {
        let remaining = max_tokens - out.len();
        let last_token = *out.last().unwrap();
        let k = drafter.config().draft_len().min(remaining.saturating_sub(1));

        if k == 0 {
            verify_in.clear();
            verify_in.push(last_token);
            target.verify_rows(&verify_in, pos, !greedy, true, &mut vout)?;
            target.settle_rows(pos, 1, 1)?;
            let next = if greedy {
                *vout
                    .greedy_tokens
                    .first()
                    .ok_or("single-step verify returned empty greedy_tokens")?
            } else {
                let logits = vout
                    .logits
                    .as_deref()
                    .ok_or("single-step verify missing logits")?;
                sampler.sample(&logits[..vocab])?
            };
            append_context_features(&mut ctx_multi_hidden, &vout.hidden_states, &[last_token], drafter);
            out.push(next);
            pos += 1;
            stats.verify_steps += 1;
            continue;
        }

        let (draft_tokens, draft_probs) = if greedy {
            (
                drafter.draft_greedy(last_token, &ctx_multi_hidden, k)?,
                Vec::new(),
            )
        } else {
            drafter.draft_stochastic(last_token, &ctx_multi_hidden, k, &mut sampler)?
        };

        let proposed_k = draft_tokens.len();
        verify_in.clear();
        verify_in.push(last_token);
        verify_in.extend_from_slice(&draft_tokens);

        let mode = if greedy {
            VerificationMode::Greedy
        } else {
            VerificationMode::Stochastic {
                sampler: &mut sampler,
                draft_probabilities: Some(draft_probs.as_slice()),
                probabilities: &mut target_probs,
            }
        };

        let (accepted, bonus) = target.verify_proposal(&verify_in, pos, true, mode, &mut vout)?;

        stats.draft_tokens += proposed_k;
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

        append_context_features(
            &mut ctx_multi_hidden,
            &vout.hidden_states,
            &verify_in[..accepted + 1],
            drafter,
        );
        pos += 1 + accepted;
    }
    let decode_time = t_decode.elapsed();

    let decoded_after_prefill = out.len().saturating_sub(1);
    stats.generated_tokens = out.len();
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
    stats.decode_tok_s = if decoded_after_prefill == 0 || decode_time.as_secs_f64() == 0.0 {
        0.0
    } else {
        decoded_after_prefill as f64 / decode_time.as_secs_f64()
    };

    Ok(DFlashOutput {
        tokens: out,
        ttft,
        decode_time,
        stats,
    })
}
