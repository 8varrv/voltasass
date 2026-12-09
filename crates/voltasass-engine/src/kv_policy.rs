//! Dynamic KV cache precision planner.
//!
//! Computes exact per-token and page-aligned KV cache footprints across FP32,
//! Paged FP16, Paged INT8 (G64), and Paged Q4_0-G64 (`paged_q4.rs`) layouts and
//! selects the highest-precision format that fits within the available VRAM
//! budget after reserving workspace/CUDA-Graph headroom.

use crate::{layer::KvFormat, model::QwenConfig};
use voltasass_runtime::{CudaContext, RuntimeError};

/// Default paged KV block length in tokens (matches SM70 paged kernels).
pub const DEFAULT_PAGE_SIZE: usize = 128;

/// Default VRAM safety margin reserved for activations, workspace, and CUDA graphs (512 MiB).
pub const DEFAULT_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Geometric dimensions governing KV cache allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
}

impl KvGeometry {
    pub const fn new(
        num_kv_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        page_size: usize,
    ) -> Self {
        Self {
            num_kv_layers,
            num_kv_heads,
            head_dim,
            page_size,
        }
    }

    /// Derive KV geometry for a dense Transformer model configuration.
    pub fn from_qwen_config(cfg: &QwenConfig) -> Self {
        Self {
            num_kv_layers: cfg.num_layers,
            num_kv_heads: cfg.layer.num_kv_heads,
            head_dim: cfg.layer.head_dim,
            page_size: DEFAULT_PAGE_SIZE,
        }
    }

    /// Number of token slots actually allocated per sequence for `context_len`.
    pub fn aligned_tokens(&self, context_len: usize, paged: bool) -> u64 {
        if context_len == 0 {
            return 0;
        }
        if !paged || self.page_size <= 1 {
            return context_len as u64;
        }
        let page = self.page_size as u64;
        (context_len as u64).div_ceil(page).saturating_mul(page)
    }
}

/// Logical KV cache precision tier evaluated by the budget planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    Fp32,
    Fp16,
    Int8,
    Q4,
}

impl KvPrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Q4 => "q4",
        }
    }

    pub const fn is_paged(self) -> bool {
        !matches!(self, Self::Fp32)
    }

    pub const fn from_kv_format(fmt: KvFormat) -> Self {
        match fmt {
            KvFormat::Fp32 => Self::Fp32,
            KvFormat::Fp16 => Self::Fp16,
            KvFormat::Int8 => Self::Int8,
            KvFormat::Q4 => Self::Q4,
        }
    }

    /// Bytes per single K or V head vector for a given `head_dim`.
    ///
    /// At `head_dim = 128`:
    /// - `Fp32`: `128 * 4 = 512 B/head`
    /// - `Fp16`: `128 * 2 = 256 B/head`
    /// - `Int8`: `128 + 2 * (128 / 64) = 132 B/head` (int8 codes + FP16 G64 scales)
    /// - `Q4`:   `128 / 2 + 2 * (128 / 64) = 68 B/head` (Q4_0-G64 packed + FP16 scales)
    pub const fn bytes_per_head(self, head_dim: usize) -> u64 {
        let d = head_dim as u64;
        let groups_g64 = d.div_ceil(64);
        match self {
            Self::Fp32 => d.saturating_mul(4),
            Self::Fp16 => d.saturating_mul(2),
            Self::Int8 => d.saturating_add(groups_g64.saturating_mul(2)),
            Self::Q4 => d.div_ceil(2).saturating_add(groups_g64.saturating_mul(2)),
        }
    }

    /// Total KV bytes per token across all layers and KV heads (`K` + `V`).
    pub const fn bytes_per_token(self, geometry: KvGeometry) -> u64 {
        2u64.saturating_mul(geometry.num_kv_layers as u64)
            .saturating_mul(geometry.num_kv_heads as u64)
            .saturating_mul(self.bytes_per_head(geometry.head_dim))
    }

    /// Estimated total KV cache bytes for `concurrent_seqs` sequences of `context_len`,
    /// accounting for page alignment on paged formats.
    pub fn estimate_kv_bytes(
        self,
        geometry: KvGeometry,
        context_len: usize,
        concurrent_seqs: usize,
    ) -> u64 {
        if context_len == 0 || concurrent_seqs == 0 {
            return 0;
        }
        let tokens_per_seq = geometry.aligned_tokens(context_len, self.is_paged());
        self.bytes_per_token(geometry)
            .saturating_mul(tokens_per_seq)
            .saturating_mul(concurrent_seqs as u64)
    }

    /// Maximum context length per sequence that fits in `budget_bytes` across `concurrent_seqs`.
    pub fn max_context_len_for_budget(
        self,
        geometry: KvGeometry,
        budget_bytes: u64,
        concurrent_seqs: usize,
    ) -> usize {
        if budget_bytes == 0 || concurrent_seqs == 0 {
            return 0;
        }
        let per_seq_token = self
            .bytes_per_token(geometry)
            .saturating_mul(concurrent_seqs as u64);
        if per_seq_token == 0 {
            return 0;
        }
        let raw_tokens = budget_bytes / per_seq_token;
        let aligned = if self.is_paged() && geometry.page_size > 1 {
            let page = geometry.page_size as u64;
            (raw_tokens / page).saturating_mul(page)
        } else {
            raw_tokens
        };
        usize::try_from(aligned).unwrap_or(usize::MAX)
    }

    /// Map a planned precision tier to the live runtime `KvFormat`.
    ///
    /// Returns `(effective_format, recommended_q4)`. `KvPrecision::Q4` now maps
    /// directly to live `KvFormat::Q4` (backed by `paged_q4.rs`) with
    /// `recommended_q4 = true`.
    pub const fn to_effective_format(self) -> (KvFormat, bool) {
        match self {
            Self::Fp32 => (KvFormat::Fp32, false),
            Self::Fp16 => (KvFormat::Fp16, false),
            Self::Int8 => (KvFormat::Int8, false),
            Self::Q4 => (KvFormat::Q4, true),
        }
    }
}

/// User-facing `--kv-format` selector (`auto | fp32 | fp16 | int8 | q4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormatSelection {
    Auto,
    Fixed(KvFormat),
}

impl KvFormatSelection {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "fp32" => Some(Self::Fixed(KvFormat::Fp32)),
            "fp16" => Some(Self::Fixed(KvFormat::Fp16)),
            "int8" => Some(Self::Fixed(KvFormat::Int8)),
            "q4" => Some(Self::Fixed(KvFormat::Q4)),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fixed(KvFormat::Fp32) => "fp32",
            Self::Fixed(KvFormat::Fp16) => "fp16",
            Self::Fixed(KvFormat::Int8) => "int8",
            Self::Fixed(KvFormat::Q4) => "q4",
        }
    }
}

/// Complete decision returned by [`select_kv_format_for_budget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvBudgetDecision {
    pub available_vram_bytes: u64,
    pub headroom_bytes: u64,
    pub budget_bytes: u64,
    pub target_context_len: usize,
    pub concurrent_seqs: usize,
    pub selected_precision: KvPrecision,
    pub effective_format: KvFormat,
    pub recommended_q4: bool,
    pub clamped: bool,
    pub clamped_context_len: usize,
    pub effective_context_len: usize,
    pub estimated_kv_bytes: u64,
    pub effective_kv_bytes: u64,
    pub max_ctx_fp32: usize,
    pub max_ctx_fp16: usize,
    pub max_ctx_int8: usize,
    pub max_ctx_q4: usize,
}

impl KvBudgetDecision {
    /// Human-readable single-line log summary of the KV budget decision.
    pub fn format_summary(&self) -> String {
        let to_mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let q4_note = if self.recommended_q4 {
            format!(
                " (recommended_q4=true, effective_ctx={}, effective_kv_mib={:.1})",
                self.effective_context_len,
                to_mib(self.effective_kv_bytes),
            )
        } else {
            String::new()
        };
        let clamp_note = if self.clamped {
            format!(
                " [CLAMPED {} -> {}]",
                self.target_context_len, self.clamped_context_len
            )
        } else {
            String::new()
        };
        format!(
            "free_vram_mib={:.1} headroom_mib={:.1} kv_budget_mib={:.1} seqs={} selected={} effective={} est_kv_mib={:.1} ctx={}{}{} max_ctx(fp32={}, fp16={}, int8={}, q4={})",
            to_mib(self.available_vram_bytes),
            to_mib(self.headroom_bytes),
            to_mib(self.budget_bytes),
            self.concurrent_seqs,
            self.selected_precision.as_str(),
            KvPrecision::from_kv_format(self.effective_format).as_str(),
            to_mib(self.estimated_kv_bytes),
            self.clamped_context_len,
            clamp_note,
            q4_note,
            self.max_ctx_fp32,
            self.max_ctx_fp16,
            self.max_ctx_int8,
            self.max_ctx_q4,
        )
    }
}

/// Select the highest-quality KV cache precision that fits `target_context_len`
/// across `concurrent_seqs` within `available_vram_bytes - headroom_bytes`.
///
/// Priority order:
/// - `allow_fp32 == false`: `Fp16 -> Int8 -> Q4`
/// - `allow_fp32 == true`:  `Fp32 -> Fp16 -> Int8 -> Q4`
///
/// If even `Q4` cannot fit `target_context_len`, `selected_precision` is `Q4`,
/// `clamped` is `true`, and `clamped_context_len` is set to the largest
/// page-aligned context length that fits in `budget_bytes`.
pub fn select_kv_format_for_budget(
    geometry: KvGeometry,
    target_context_len: usize,
    concurrent_seqs: usize,
    available_vram_bytes: u64,
    headroom_bytes: u64,
    allow_fp32: bool,
) -> KvBudgetDecision {
    let budget_bytes = available_vram_bytes.saturating_sub(headroom_bytes);
    let max_ctx_fp32 =
        KvPrecision::Fp32.max_context_len_for_budget(geometry, budget_bytes, concurrent_seqs);
    let max_ctx_fp16 =
        KvPrecision::Fp16.max_context_len_for_budget(geometry, budget_bytes, concurrent_seqs);
    let max_ctx_int8 =
        KvPrecision::Int8.max_context_len_for_budget(geometry, budget_bytes, concurrent_seqs);
    let max_ctx_q4 =
        KvPrecision::Q4.max_context_len_for_budget(geometry, budget_bytes, concurrent_seqs);

    let candidates: &[KvPrecision] = if allow_fp32 {
        &[
            KvPrecision::Fp32,
            KvPrecision::Fp16,
            KvPrecision::Int8,
            KvPrecision::Q4,
        ]
    } else {
        &[KvPrecision::Fp16, KvPrecision::Int8, KvPrecision::Q4]
    };

    let mut chosen = None;
    for &precision in candidates {
        let needed = precision.estimate_kv_bytes(geometry, target_context_len, concurrent_seqs);
        if needed <= budget_bytes {
            chosen = Some(precision);
            break;
        }
    }

    let (selected_precision, clamped, clamped_context_len) = match chosen {
        Some(p) => (p, false, target_context_len),
        None => (
            KvPrecision::Q4,
            true,
            max_ctx_q4.min(target_context_len),
        ),
    };

    let (effective_format, recommended_q4) = selected_precision.to_effective_format();
    let effective_context_len = clamped_context_len;
    let estimated_kv_bytes =
        selected_precision.estimate_kv_bytes(geometry, clamped_context_len, concurrent_seqs);
    let effective_kv_bytes = KvPrecision::from_kv_format(effective_format)
        .estimate_kv_bytes(geometry, effective_context_len, concurrent_seqs);

    KvBudgetDecision {
        available_vram_bytes,
        headroom_bytes,
        budget_bytes,
        target_context_len,
        concurrent_seqs,
        selected_precision,
        effective_format,
        recommended_q4,
        clamped,
        clamped_context_len,
        effective_context_len,
        estimated_kv_bytes,
        effective_kv_bytes,
        max_ctx_fp32,
        max_ctx_fp16,
        max_ctx_int8,
        max_ctx_q4,
    }
}

/// Query current free VRAM in bytes on the context's CUDA device (`cuMemGetInfo_v2`).
pub fn query_free_vram_bytes(ctx: &CudaContext) -> Result<u64, RuntimeError> {
    let (free, _total) = ctx.memory_info()?;
    Ok(free as u64)
}

/// Query current `(free_bytes, total_bytes)` on the context's CUDA device (`cuMemGetInfo_v2`).
pub fn query_vram_info_bytes(ctx: &CudaContext) -> Result<(u64, u64), RuntimeError> {
    let (free, total) = ctx.memory_info()?;
    Ok((free as u64, total as u64))
}

/// Estimate the resident non-KV VRAM footprint (weights + embeddings + norms + logits)
/// of a dense `QwenModel` so `auto` KV selection can subtract it from pre-load free VRAM.
pub fn estimate_dense_model_weight_bytes(cfg: &QwenConfig) -> u64 {
    let qpn_bytes = |n: usize, k: usize| -> u64 {
        let pn = n.next_multiple_of(32) as u64;
        let pk = k.next_multiple_of(128) as u64;
        let code_bytes = pn.saturating_mul(pk) / 2;
        code_bytes.saturating_add(code_bytes / 32)
    };
    let c = cfg.layer;
    let h = c.hidden_size;
    let i = c.intermediate_size;
    let q = c.q_width();
    let kv = c.kv_width();

    let embeddings = (cfg.vocab_size as u64).saturating_mul(h as u64).saturating_mul(4);
    let head = qpn_bytes(cfg.vocab_size, h);
    let globals = (h as u64).saturating_mul(12)
        .saturating_add((cfg.vocab_size as u64).saturating_mul(4));

    let per_layer = qpn_bytes(q + 2 * kv, h)
        .saturating_add(qpn_bytes(h, q))
        .saturating_add(qpn_bytes(2 * i, h))
        .saturating_add(qpn_bytes(h, i))
        .saturating_add((h as u64).saturating_mul(8))
        .saturating_add((c.head_dim as u64).saturating_mul(8));

    embeddings
        .saturating_add(head)
        .saturating_add(globals)
        .saturating_add(per_layer.saturating_mul(cfg.num_layers as u64))
}
