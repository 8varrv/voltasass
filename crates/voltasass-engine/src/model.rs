//! Resident decoder. Tensor names use the HF `model.layers.N`
//! naming convention. The output projection may be tied to the embedding table.
use crate::{
    layer::{gem, run_resident, upload, Matrix, Projection, ResidentLayer},
    safetensors::Safetensors,
    *,
};
use std::{error::Error, path::Path};
use voltasass_pack::quantize_g128_planes;
use voltasass_runtime::{CudaContext, DeviceBuffer, RuntimeError};

type LoadResult<T> = Result<T, Box<dyn Error>>;
#[path = "vpack_cache.rs"]
mod vpack_impl;
pub mod vpack_cache {
    pub(crate) use super::vpack_impl::sha256_hex;
    pub use super::vpack_impl::{load, load_config, load_tokenizer};
    use super::*;

    pub fn save(
        model: &QwenModel,
        dir: &Path,
        tokenizer: Option<&Path>,
        position_limit: usize,
    ) -> LoadResult<()> {
        if model.e.extended_rope.is_some() || model.e.softcap.is_some() {
            return Err("vpack v1 cannot encode extended RoPE or final logit softcap".into());
        }
        super::vpack_impl::save(model, dir, tokenizer, position_limit)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Qwen3,
    Qwen2,
    Llama,
    Mistral,
}
impl ModelType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen2 => "qwen2",
            Self::Llama => "llama",
            Self::Mistral => "mistral",
        }
    }
}
#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub sliding_window: Option<usize>,
    pub rope_scaling: Option<Llama3Scaling>,
    pub model_type: ModelType,
    pub eos_token_ids: Vec<usize>,
    pub layer: ModelConfig,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub tie_word_embeddings: bool,
    pub num_nextn_predict_layers: usize,
}
/// Wavelength-dependent RoPE scaling used by Llama 3.1 and 3.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Llama3Scaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: usize,
}
impl Llama3Scaling {
    pub(crate) fn frequency(self, f: f64) -> f64 {
        let cycles = self.original_max_position_embeddings as f64 * f / std::f64::consts::TAU;
        let mix = ((cycles - self.low_freq_factor)
            / (self.high_freq_factor - self.low_freq_factor))
            .clamp(0., 1.);
        f * (mix + (1. - mix) / self.factor)
    }
}
fn rotary_dim(j: &crate::safetensors::Value, head_dim: usize) -> LoadResult<usize> {
    let dim = if let Ok(v) = j.get("rotary_dim") {
        v.scalar()?.parse()?
    } else if let Ok(v) = j.get("partial_rotary_factor") {
        let value = v.scalar()?.parse::<f64>()? * head_dim as f64;
        if value.fract() != 0. {
            return Err("nonintegral rotary dimension".into());
        }
        value as usize
    } else {
        head_dim
    };
    if dim == 0 || dim > head_dim || dim % 2 != 0 {
        return Err("invalid rotary dimension".into());
    }
    Ok(dim)
}
/// Optional architecture settings kept separately so existing QwenConfig literals remain valid.
#[derive(Default, Clone, Debug)]
pub struct ArchitectureOptions {
    pub rope: Option<ExtendedRope>,
    pub final_logit_softcap: Option<f32>,
}
#[derive(Clone, Debug)]
pub enum ExtendedRope {
    Yarn(arch_ext::YarnRopeScaling),
    LongRope {
        scaling: arch_ext::LongRopeScaling,
        attention_factor: Option<f32>,
    },
}

impl ArchitectureOptions {
    fn parse(j: &safetensors::Value, cfg: &QwenConfig, width: usize) -> LoadResult<Self> {
        let float = |v: &safetensors::Value, k: &str| -> LoadResult<Option<f32>> {
            match v.get(k) {
                Ok(a) if a.scalar()? != "null" => Ok(Some(a.scalar()?.parse()?)),
                _ => Ok(None),
            }
        };
        let final_logit_softcap =
            float(j, "final_logit_softcap")?.or(float(j, "final_logit_softcapping")?);
        let mut opts = Self {
            rope: None,
            final_logit_softcap,
        };
        if let Ok(v) = j.get("rope_scaling") {
            if v.scalar().ok() != Some("null") {
                let kind = v.get("rope_type").or_else(|_| v.get("type"))?.text()?;
                let original = || -> LoadResult<usize> {
                    Ok(v.get("original_max_position_embeddings")
                        .or_else(|_| j.get("original_max_position_embeddings"))?
                        .scalar()?
                        .parse()?)
                };
                let theta = cfg.layer.rope_theta as f32;
                opts.rope = match kind {
                    "yarn" => Some(ExtendedRope::Yarn(arch_ext::YarnRopeScaling {
                        head_dim: width,
                        rope_theta: theta,
                        factor: v.get("factor")?.scalar()?.parse()?,
                        original_max_pos: original()?,
                        beta_fast: float(v, "beta_fast")?.unwrap_or(32.),
                        beta_slow: float(v, "beta_slow")?.unwrap_or(1.),
                        attention_factor: float(v, "attention_factor")?,
                    })),
                    "longrope" => {
                        let factors = |k: &str| -> LoadResult<Vec<f32>> {
                            v.get(k)?
                                .arr()?
                                .iter()
                                .map(|x| Ok(x.scalar()?.parse()?))
                                .collect()
                        };
                        let scaling = arch_ext::LongRopeScaling {
                            head_dim: width,
                            rope_theta: theta,
                            original_max_pos: original()?,
                            max_pos: j.get("max_position_embeddings")?.scalar()?.parse()?,
                            short_factor: factors("short_factor")?,
                            long_factor: factors("long_factor")?,
                        };
                        Some(ExtendedRope::LongRope {
                            scaling,
                            attention_factor: float(v, "attention_factor")?,
                        })
                    }
                    "default" | "llama3" => None,
                    _ => return Err("unsupported scaled RoPE type".into()),
                };
            }
        }
        opts.validate(width)?;
        Ok(opts)
    }

    pub fn validate(&self, width: usize) -> LoadResult<()> {
        let positive = |x: f32| x.is_finite() && x > 0.;
        if width == 0 || width % 2 != 0 {
            return Err("invalid rotary width".into());
        }
        let valid = match &self.rope {
            None => true,
            Some(ExtendedRope::Yarn(y)) => {
                y.head_dim == width
                    && y.rope_theta.is_finite()
                    && y.rope_theta > 1.
                    && y.original_max_pos > 0
                    && y.factor.is_finite()
                    && y.factor >= 1.
                    && positive(y.beta_slow)
                    && y.beta_fast.is_finite()
                    && y.beta_fast > y.beta_slow
                    && y.attention_factor.is_none_or(positive)
                    && y.inv_freqs().iter().all(|f| f.is_finite())
            }
            Some(ExtendedRope::LongRope { scaling: l, attention_factor }) => {
                attention_factor.is_none_or(positive)
                    && l.head_dim == width
                    && positive(l.rope_theta)
                    && l.original_max_pos > 1
                    && l.max_pos >= l.original_max_pos
                    && [&l.short_factor, &l.long_factor]
                        .iter()
                        .all(|v| v.len() == width / 2
                            && v.iter().copied().all(positive)
                            && l.frequencies(v).all(f32::is_finite))
            }
        };
        if !valid
            || self
                .final_logit_softcap
                .is_some_and(|c| !arch_ext::valid_softcap(c))
        {
            return Err("invalid extended RoPE settings or logit softcap".into());
        }
        Ok(())
    }
}

impl QwenConfig {
    /// Load all checkpoint settings for use with a standalone weights file.
    pub fn from_json_with_architecture(
        path: impl AsRef<Path>,
        capacity: usize,
    ) -> LoadResult<(Self, usize, ArchitectureOptions)> {
        let j = safetensors::json_file(path)?;
        let cfg = Self::base_from_value(&j, capacity)?;
        let width = rotary_dim(&j, cfg.layer.head_dim)?;
        let opts = ArchitectureOptions::parse(&j, &cfg, width)?;
        Ok((cfg, width, opts))
    }

    /// Read the base config. Directory loaders read architecture options from the checkpoint.
    /// Use from_json_with_architecture for settings stored separately from the weights.
    pub fn from_json(path: impl AsRef<Path>, capacity: usize) -> LoadResult<Self> {
        Ok(Self::from_json_with_architecture(path, capacity)?.0)
    }
    /// Read the architecture and the width of its rotated head prefix together.
    /// Use this with load_model_with_rotary_dim for a standalone weight file.
    pub fn from_json_with_rotary_dim(
        path: impl AsRef<Path>,
        capacity: usize,
    ) -> LoadResult<(Self, usize)> {
        let (config, width, opts) = Self::from_json_with_architecture(path, capacity)?;
        if opts.rope.is_some() || opts.final_logit_softcap.is_some() {
            return Err("extended RoPE and logit soft-capping require from_json_with_architecture".into());
        }
        Ok((config, width))
    }
    fn from_value(j: &crate::safetensors::Value, capacity: usize) -> LoadResult<Self> {
        let cfg = Self::base_from_value(j, capacity)?;
        let opts = ArchitectureOptions::parse(j, &cfg, rotary_dim(j, cfg.layer.head_dim)?)?;
        if opts.rope.is_some() || opts.final_logit_softcap.is_some() {
            return Err("unsupported architecture in vpack v1".into());
        }
        Ok(cfg)
    }

    fn base_from_value(j: &safetensors::Value, capacity: usize) -> LoadResult<Self> {
        let number = |k: &str| -> LoadResult<usize> { Ok(j.get(k)?.scalar()?.parse()?) };
        let model_type = match j.get("model_type")?.text()? {
            "qwen3" => ModelType::Qwen3,
            "qwen2" => ModelType::Qwen2,
            "llama" => ModelType::Llama,
            "mistral" => ModelType::Mistral,
            _ => return Err("unsupported model_type".into()),
        };
        if capacity == 0 || capacity > number("max_position_embeddings")? {
            return Err("unsupported context capacity".into());
        }
        let sliding_window = if (model_type == ModelType::Mistral
            || j.get("use_sliding_window")
                .is_ok_and(|v| v.scalar().ok() == Some("true")))
            && j.get("sliding_window")
                .is_ok_and(|v| v.scalar().ok() != Some("null"))
        {
            let w = number("sliding_window")?;
            if w == 0 {
                return Err("empty sliding window".into());
            }
            if model_type != ModelType::Mistral && capacity > w {
                return Err("mixed sliding-window layers are not supported".into());
            }
            Some(w)
        } else {
            None
        };
        let rope_scaling = if let Some(v) = j
            .get("rope_scaling")
            .ok()
            .filter(|v| v.scalar().ok() != Some("null"))
        {
            match v.get("rope_type").or_else(|_| v.get("type"))?.text()? {
                "yarn" | "longrope" | "default" => None,
                "llama3" => {
                    let s = Llama3Scaling {
                        factor: v.get("factor")?.scalar()?.parse()?,
                        low_freq_factor: v.get("low_freq_factor")?.scalar()?.parse()?,
                        high_freq_factor: v.get("high_freq_factor")?.scalar()?.parse()?,
                        original_max_position_embeddings: v
                            .get("original_max_position_embeddings")?
                            .scalar()?
                            .parse()?,
                    };
                    if !(s.factor.is_finite()
                        && s.factor >= 1.
                        && s.low_freq_factor > 0.
                        && s.high_freq_factor.is_finite()
                        && s.high_freq_factor > s.low_freq_factor
                        && s.original_max_position_embeddings > 0)
                    {
                        return Err("invalid RoPE scaling".into());
                    }
                    Some(s)
                }
                _ => return Err("unsupported scaled RoPE type".into()),
            }
        } else {
            None
        };
        let mut eos_token_ids = Vec::new();
        if let Ok(v) = j.get("eos_token_id") {
            for id in v.arr().unwrap_or_else(|_| std::slice::from_ref(v)) {
                let id = id.scalar()?.parse::<usize>()?;
                if id >= number("vocab_size")? {
                    return Err("EOS outside vocabulary".into());
                }
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
        let hidden_size = number("hidden_size")?;
        let num_q_heads = number("num_attention_heads")?;
        let head_dim = if j.get("head_dim").is_ok() {
            number("head_dim")?
        } else if num_q_heads != 0 && hidden_size % num_q_heads == 0 {
            hidden_size / num_q_heads
        } else {
            return Err("cannot derive head_dim".into());
        };
        let layer = ModelConfig {
            hidden_size,
            intermediate_size: number("intermediate_size")?,
            num_q_heads,
            num_kv_heads: number("num_key_value_heads")?,
            head_dim,
            rms_eps: j.get("rms_norm_eps")?.scalar()?.parse()?,
            rope_theta: j
                .get("rope_theta")
                .ok()
                .map(|v| v.scalar()?.parse().map_err(std::io::Error::other))
                .transpose()?
                .unwrap_or(10000.),
        };
        layer.validate()?;
        rotary_dim(j, head_dim)?;
        Ok(Self {
            model_type,
            sliding_window,
            rope_scaling,
            eos_token_ids,
            layer,
            num_layers: number("num_hidden_layers")?,
            vocab_size: number("vocab_size")?,
            max_seq_len: capacity,
            tie_word_embeddings: j
                .get("tie_word_embeddings")
                .ok()
                .map(|v| v.scalar()?.parse().map_err(std::io::Error::other))
                .transpose()?
                .unwrap_or(false),
            num_nextn_predict_layers: j
                .get("num_nextn_predict_layers")
                .ok()
                .and_then(|v| v.scalar().ok())
                .filter(|&s| s != "null")
                .map(|s| s.parse::<usize>().map_err(std::io::Error::other))
                .transpose()?
                .unwrap_or(0),
        })
    }
}
pub struct QwenModel {
    adapters: Option<arch_ext::GpuLoraRunner>,
    refine_prefill: bool,
    head_graph: Option<voltasass_runtime::CudaGraphExec>,
    full_graph: std::collections::BTreeMap<u32, voltasass_runtime::CudaGraphExec>,
    step_state: DeviceBuffer,
    step_upload: voltasass_runtime::PinnedUpload,
    options: DecodeOptions,
    candidates: DeviceBuffer,
    winner: DeviceBuffer,
    e: DecodeEngine,
    c: QwenConfig,
    layers: Vec<ResidentLayer>,
    mtp_layers: Vec<crate::mtp::MtpModule>,
    verify_scratch: Option<crate::layer::verify_batch::VerifyScratch>,
    embeddings: DeviceBuffer,
    gamma: DeviceBuffer,
    head: Matrix,
    hidden: DeviceBuffer,
    norm: DeviceBuffer,
    logits: DeviceBuffer,
}
fn shape(f: &Safetensors, name: &str, expected: &[usize]) -> LoadResult<()> {
    let actual = &f.info(name)?.shape;
    if actual != expected {
        return Err(format!("{name}: expected {expected:?}, got {actual:?}").into());
    }
    Ok(())
}
fn dense(
    f: &mut Safetensors,
    ctx: &CudaContext,
    name: &str,
    dims: &[usize],
) -> LoadResult<DeviceBuffer> {
    shape(f, name, dims)?;
    let data = f.read_range(name, 0, dims.iter().product())?;
    if !data.iter().all(|x| x.is_finite()) {
        return Err(format!("{name}: non-finite weight").into());
    }
    Ok(upload(ctx, &data)?)
}
/// Concatenate Q/K/V in N. Each N32 tile is independently packed by the
/// canonical workspace quantizer. Join its code and scale planes separately,
/// yielding exactly the physical payload of one full-matrix Vpack.
fn matrix(
    f: &mut Safetensors,
    e: &DecodeEngine,
    parts: &[(String, usize)],
    k: usize,
    projection: Option<Projection>,
) -> LoadResult<Matrix> {
    let mut n = 0usize;
    for (name, rows) in parts {
        shape(f, name, &[*rows, k])?;
        if n % 32 != 0 {
            return Err("unaligned QKV join".into());
        }
        n = n.checked_add(*rows).ok_or("matrix row count overflow")?;
    }
    let code_size = n
        .next_multiple_of(32)
        .checked_mul(k.next_multiple_of(128))
        .ok_or("QPN payload overflow")?
        / 2;
    if code_size > u32::MAX as usize {
        return Err("QPN code plane exceeds split-K ABI".into());
    }
    let mut packed = vec![0; code_size + code_size / 32];
    let (code, scales) = packed.split_at_mut(code_size);
    let mut offset = 0;
    for (name, rows) in parts {
        let size = rows.div_ceil(32) * 16 * k.next_multiple_of(128);
        pack_rows(
            f,
            name,
            None,
            *rows,
            k,
            &mut code[offset..offset + size],
            &mut scales[offset / 32..(offset + size) / 32],
        )?;
        offset += size;
    }
    Ok(match projection {
        Some(role) => Matrix::from_trunk_tiles(e, n, k, &mut packed, role)?,
        None => Matrix::from_tiles(&e.ctx, n, k, &packed)?,
    })
}
/// One N32 physical tile is 16 adjacent gate/up pairs. Code and scale
/// planes have independent offsets in the final payload.
fn paired(
    f: &mut Safetensors,
    e: &DecodeEngine,
    gate: &str,
    up: &str,
    i: usize,
    k: usize,
) -> LoadResult<Matrix> {
    for name in [gate, up] {
        shape(f, name, &[i, k])?
    }
    let pk = k.next_multiple_of(128);
    let code_bytes = (2 * i)
        .next_multiple_of(32)
        .checked_mul(pk)
        .ok_or("paired matrix overflow")?
        / 2;
    if code_bytes > u32::MAX as usize {
        return Err("paired code plane exceeds split-K ABI".into());
    }
    let mut packed = vec![0; code_bytes + code_bytes / 32];
    let (code, scales) = packed.split_at_mut(code_bytes);
    pack_rows(f, gate, Some(up), i, k, code, scales)?;
    Ok(Matrix::from_trunk_tiles(e, 2 * i, k, &mut packed, Projection::Paired)?)
}
/// Read bounded contiguous stripes while previous stripes convert on scoped workers.
fn pack_rows(
    f: &mut Safetensors,
    name: &str,
    up: Option<&str>,
    rows: usize,
    k: usize,
    code: &mut [u8],
    scales: &mut [u8],
) -> LoadResult<()> {
    let tile_rows = if up.is_some() { 16 } else { 32 };
    let tile_bytes = 16 * k.next_multiple_of(128);
    let tiles = rows.div_ceil(tile_rows);
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let window = tiles.min((8 * 1024 * 1024 / (32 * k)).max(1));
    let mut scratch = std::mem::take(&mut f.stripes);
    scratch.resize_with(workers.min(window), Default::default);
    for (batch, (codes, scale)) in code
        .chunks_mut(window * tile_bytes)
        .zip(scales.chunks_mut(window * tile_bytes / 32))
        .enumerate()
    {
        let stripe = (codes.len() / tile_bytes).div_ceil(workers);
        std::thread::scope(|scope| -> LoadResult<()> {
            let mut jobs = Vec::new();
            for (j, ((dst, sd), buffers)) in codes
                .chunks_mut(stripe * tile_bytes)
                .zip(scale.chunks_mut(stripe * tile_bytes / 32))
                .zip(&mut scratch)
                .enumerate()
            {
                let first = (batch * window + j * stripe) * tile_rows;
                let count = (rows - first).min(dst.len() / tile_bytes * tile_rows);
                let elems = count * k;
                let dt = f.read_raw(name, first * k, elems, &mut buffers.raw[0])?;
                let second = up.map(|n| f.read_raw(n, first * k, elems, &mut buffers.raw[1])).transpose()?;
                jobs.push(scope.spawn(move || {
                    let [src, other] = &mut buffers.decoded;
                    src.resize(elems, 0.);
                    dt.decode_into(&buffers.raw[0], src);
                    let paired = second.map(|dt| {
                        other.resize(elems, 0.);
                        dt.decode_into(&buffers.raw[1], other);
                        other.as_slice()
                    });
                    quantize_g128_planes(src, paired, k, dst, sd)
                }));
            }
            for job in jobs {
                job.join().map_err(|_| "quantizer worker panicked")??;
            }
            Ok(())
        })?;
    }
    f.stripes = scratch;
    Ok(())
}
fn optional_norm(
    f: &mut Safetensors,
    ctx: &CudaContext,
    name: &str,
    d: usize,
) -> LoadResult<Option<DeviceBuffer>> {
    if f.info(name).is_ok() {
        Ok(Some(dense(f, ctx, name, &[d])?))
    } else {
        Ok(None)
    }
}
fn load_layer_weights(
    f: &mut Safetensors,
    e: &DecodeEngine,
    c: ModelConfig,
    prefix: &str,
) -> LoadResult<GpuLayerWeights> {
    let ctx = &e.ctx;
    let (h, i, kv) = (c.hidden_size, c.intermediate_size, c.kv_width());
    let name = |part: &str| format!("{prefix}.{part}.weight");
    let qkv = [
        (name("self_attn.q_proj"), c.q_width()),
        (name("self_attn.k_proj"), kv),
        (name("self_attn.v_proj"), kv),
    ];
    let mut biases = Vec::new();
    let mut any_bias = false;
    for (weight, width) in &qkv {
        let bias = weight.replace(".weight", ".bias");
        if f.info(&bias).is_ok() {
            shape(f, &bias, &[*width])?;
            let values = f.read_range(&bias, 0, *width)?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite {bias}").into());
            }
            biases.extend(values);
            any_bias = true;
        } else {
            biases.resize(biases.len() + width, 0.);
        }
    }
    Ok(GpuLayerWeights {
        qkv_bias: any_bias.then(|| upload(ctx, &biases)).transpose()?,
        qkv_proj: matrix(f, e, &qkv, h, Some(Projection::Plain))?,
        o_proj: matrix(f, e, &[(name("self_attn.o_proj"), h)], c.q_width(), Some(Projection::Plain))?,
        gate_up: paired(
            f,
            e,
            &name("mlp.gate_proj"),
            &name("mlp.up_proj"),
            i,
            h,
        )?,
        q_norm: optional_norm(f, ctx, &name("self_attn.q_norm"), c.head_dim)?,
        k_norm: optional_norm(f, ctx, &name("self_attn.k_norm"), c.head_dim)?,
        down_proj: matrix(f, e, &[(name("mlp.down_proj"), h)], i, Some(Projection::Down))?,
        input_ln: dense(f, ctx, &name("input_layernorm"), &[h])?,
        post_attn_ln: dense(f, ctx, &name("post_attention_layernorm"), &[h])?,
    })
}
pub fn load_model_from_safetensors(
    path: impl AsRef<Path>,
    config: QwenConfig,
    ctx: CudaContext,
) -> LoadResult<QwenModel> {
    load_model_with_options(path, config, ctx, DecodeOptions::default())
}
pub fn load_model_with_options(
    path: impl AsRef<Path>,
    config: QwenConfig,
    ctx: CudaContext,
    options: DecodeOptions,
) -> LoadResult<QwenModel> {
    load_checkpoint(path.as_ref(), config, ctx, options, None)
}

/// Explicit rotary width for a standalone safetensors file or programmatic configuration.
pub fn load_model_with_rotary_dim(
    path: impl AsRef<Path>,
    config: QwenConfig,
    ctx: CudaContext,
    options: DecodeOptions,
    rotary: usize,
) -> LoadResult<QwenModel> {
    load_checkpoint(path.as_ref(), config, ctx, options, Some(rotary))
}

fn load_checkpoint(
    path: &Path,
    config: QwenConfig,
    ctx: CudaContext,
    options: DecodeOptions,
    width: Option<usize>,
) -> LoadResult<QwenModel> {
    let json = if path.is_dir() {
        path.join("config.json")
    } else {
        path.with_file_name("config.json")
    };
    let (rotary, arch) = if json.try_exists()? {
        let metadata = safetensors::json_file(json)?;
        let rotary = match width {
            Some(rotary) => rotary,
            None => rotary_dim(&metadata, config.layer.head_dim)?,
        };
        (rotary, ArchitectureOptions::parse(&metadata, &config, rotary)?)
    } else {
        (width.unwrap_or(config.layer.head_dim), ArchitectureOptions::default())
    };
    load_model_with_architecture(path, config, ctx, options, rotary, arch)
}

/// Load weights with explicit architecture settings, including when metadata lives elsewhere.
pub fn load_model_with_architecture(
    path: impl AsRef<Path>,
    config: QwenConfig,
    ctx: CudaContext,
    options: DecodeOptions,
    rotary: usize,
    arch: ArchitectureOptions,
) -> LoadResult<QwenModel> {
    let c = config.layer;
    arch.validate(rotary)?;
    if config.rope_scaling.is_some() && arch.rope.is_some() {
        return Err("conflicting RoPE configurations".into());
    }
    c.validate()?;
    let h = c.hidden_size;
    let vocab = config.vocab_size;
    if rotary == 0
        || rotary % 2 != 0
        || rotary > c.head_dim
        || config.num_layers == 0
        || vocab == 0
        || vocab > u32::MAX as usize
        || config.max_seq_len == 0
        || config.max_seq_len > u32::MAX as usize / c.kv_width()
    {
        return Err("invalid model dimensions".into());
    }
    let mut f = Safetensors::open(path)?;
    let mut e = DecodeEngine::new(ctx)?;
    e.set_final_logit_softcap(arch.final_logit_softcap)?;
    e.extended_rope = arch.rope;
    let ctx = &e.ctx;
    let embeddings = dense(&mut f, ctx, "model.embed_tokens.weight", &[vocab, h])?;
    let gamma = dense(&mut f, ctx, "model.norm.weight", &[h])?;
    let head_name = if config.tie_word_embeddings {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let head = matrix(&mut f, &e, &[(head_name.into(), vocab)], h, None)?;
    let mut layers = Vec::new();
    for j in 0..config.num_layers {
        let weights = load_layer_weights(&mut f, &e, c, &format!("model.layers.{j}"))?;
        layers.push(e.resident_arch(
            c,
            weights,
            config.max_seq_len,
            options,
            config.sliding_window,
            config.rope_scaling,
            rotary,
        )?);
    }
    let mut mtp_layers = Vec::with_capacity(config.num_nextn_predict_layers);
    for k in 0..config.num_nextn_predict_layers {
        let ds_prefix = format!("model.layers.{}", config.num_layers + k);
        let qwen_prefix = format!("mtp.layers.{k}");
        let prefix = if f.info(&format!("{ds_prefix}.enorm.weight")).is_ok() {
            ds_prefix
        } else {
            qwen_prefix
        };
        let enorm = dense(&mut f, ctx, &format!("{prefix}.enorm.weight"), &[h])?;
        let hnorm = dense(&mut f, ctx, &format!("{prefix}.hnorm.weight"), &[h])?;
        let eh_proj = matrix(
            &mut f,
            &e,
            &[(format!("{prefix}.eh_proj.weight"), h)],
            2 * h,
            None,
        )?;
        let shared_head_norm = if f.info(&format!("{prefix}.shared_head.norm.weight")).is_ok() {
            dense(
                &mut f,
                ctx,
                &format!("{prefix}.shared_head.norm.weight"),
                &[h],
            )?
        } else if f.info(&format!("{prefix}.norm.weight")).is_ok() {
            dense(&mut f, ctx, &format!("{prefix}.norm.weight"), &[h])?
        } else {
            dense(&mut f, ctx, "model.norm.weight", &[h])?
        };
        let mtp_weights = load_layer_weights(&mut f, &e, c, &prefix)?;
        let mtp_layer = e.resident_arch(
            c,
            mtp_weights,
            config.max_seq_len,
            options,
            config.sliding_window,
            config.rope_scaling,
            rotary,
        )?;
        mtp_layers.push(crate::mtp::MtpModule::new(
            &e,
            h,
            enorm,
            hnorm,
            eh_proj,
            mtp_layer,
            shared_head_norm,
        )?);
    }
    assemble(
        e, config, options, layers, mtp_layers, embeddings, gamma, head,
    )
}

fn assemble(
    e: DecodeEngine,
    config: QwenConfig,
    options: DecodeOptions,
    layers: Vec<ResidentLayer>,
    mtp_layers: Vec<crate::mtp::MtpModule>,
    embeddings: DeviceBuffer,
    gamma: DeviceBuffer,
    head: Matrix,
) -> LoadResult<QwenModel> {
    let (ctx, h, vocab) = (&e.ctx, config.layer.hidden_size, config.vocab_size);
    let hidden = ctx.alloc(h * 4)?;
    let norm = upload(ctx, &vec![0f32; h.next_multiple_of(128)])?;
    let logits = ctx.alloc(vocab * 4)?;
    ctx.synchronize()?;
    Ok(QwenModel {
        adapters: None,
        refine_prefill: true,
        candidates: ctx.alloc(crate::argmax::blocks(vocab as u32) as usize * 8)?,
        winner: ctx.alloc(8)?,
        step_state: ctx.alloc(8)?,
        step_upload: voltasass_runtime::PinnedUpload::new(ctx, 8)?,
        options,
        head_graph: None,
        full_graph: Default::default(),
        e,
        c: config,
        layers,
        mtp_layers,
        verify_scratch: None,
        embeddings,
        gamma,
        head,
        hidden,
        norm,
        logits,
    })
}
/// Output and timing metrics from `QwenModel::generate_multimodal`.
#[derive(Debug, Clone)]
pub struct MultimodalGeneration {
    pub tokens: Vec<usize>,
    pub visual_tokens: usize,
    pub prompt_tokens: usize,
    pub ttft: std::time::Duration,
    pub decode: std::time::Duration,
}

impl QwenModel {
    fn invalidate_projection_graphs(&mut self) -> Result<(), RuntimeError> {
        self.e.stream().synchronize()?;
        self.full_graph.clear();
        self.head_graph = None;
        if let Some(sc) = self.verify_scratch.as_mut() {
            sc.clear_graphs();
        }
        Ok(())
    }

    /// Upload or replace a LoRA adapter for the language-model output projection.
    pub fn attach_adapter(&mut self, adapter: &arch_ext::LoraAdapter) -> Result<(), RuntimeError> {
        adapter.validate().map_err(RuntimeError::InvalidArg)?;
        if adapter.in_dim != self.c.layer.hidden_size || adapter.out_dim != self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("adapter must target lm_head"));
        }
        if self.active_adapter() == Some(adapter.id.as_str()) {
            self.invalidate_projection_graphs()?;
        }
        if self.adapters.is_none() {
            self.adapters = Some(arch_ext::GpuLoraRunner::new(self.e.ctx.clone())?);
        }
        self.adapters.as_mut().unwrap().upload_adapter(adapter)
    }

    pub fn active_adapter(&self) -> Option<&str> {
        self.adapters.as_ref()?.active_id()
    }

    pub fn set_active_adapter(&mut self, id: Option<&str>) -> Result<(), RuntimeError> {
        if self.active_adapter() == id {
            return Ok(());
        }
        self.invalidate_projection_graphs()?;
        let runner = self
            .adapters
            .as_mut()
            .ok_or(RuntimeError::InvalidArg("no adapters attached"))?;
        match id {
            Some(id) => runner.activate(id),
            None => {
                runner.deactivate();
                Ok(())
            }
        }
    }

    pub fn detach_adapter(&mut self, id: &str) -> Result<bool, RuntimeError> {
        if self.active_adapter() == Some(id) {
            self.invalidate_projection_graphs()?;
        }
        Ok(self.adapters.as_mut().is_some_and(|r| r.detach(id)))
    }

    pub fn set_final_logit_softcap(&mut self, cap: Option<f32>) -> Result<(), RuntimeError> {
        self.invalidate_projection_graphs()?;
        self.e.set_final_logit_softcap(cap)
    }

    fn project_normalized(&self, norm: u64) -> Result<(), RuntimeError> {
        gem(&self.e, &self.head, norm, self.logits.device_ptr())?;
        if let Some(r) = self.adapters.as_ref().filter(|r| r.active_id().is_some()) {
            r.launch_ptr(self.e.stream(), norm, self.logits.device_ptr())?;
        }
        self.e.apply_model_logit_softcap(&self.logits)
    }

    pub fn has_hmma_prefill(&self) -> bool {
        self.e.has_hmma_prefill()
    }
    /// FP32 residual correction is on by default. Disable only when raw
    /// tensor-core throughput matters more than the FP32 model error budget.
    pub fn set_prefill_refinement(&mut self, enabled: bool) {
        self.refine_prefill = enabled;
    }
    pub fn rotary_dim(&self) -> usize {
        self.layers[0].rotary_dim
    }
    pub fn config(&self) -> &QwenConfig {
        &self.c
    }
    pub fn position_limit(path: impl AsRef<Path>) -> LoadResult<usize> {
        Ok(crate::safetensors::json_file(path)?
            .get("max_position_embeddings")?
            .scalar()?
            .parse()?)
    }
    /// Bytes in allocated K/V pages (including slack), scales and page tables.
    /// Excludes attention workspace and other model buffers.
    pub fn kv_cache_bytes(&self) -> usize {
        self.layers.iter().map(ResidentLayer::kv_bytes).sum::<usize>()
            + self
                .mtp_layers
                .iter()
                .map(crate::mtp::MtpModule::kv_bytes)
                .sum::<usize>()
    }
    /// Live model-owned CUDA buffer bytes after prefill scratch is released.
    /// Excludes CUDA driver/module allocations and unrelated processes.
    pub fn resident_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(ResidentLayer::resident_bytes)
            .sum::<usize>()
            + self
                .mtp_layers
                .iter()
                .map(crate::mtp::MtpModule::resident_bytes)
                .sum::<usize>()
            + self.adapters.as_ref().map_or(0, arch_ext::GpuLoraRunner::resident_bytes)
            + self
                .verify_scratch
                .as_ref()
                .map_or(0, crate::layer::verify_batch::VerifyScratch::bytes)
            + [
                &self.step_state,
                &self.candidates,
                &self.winner,
                &self.embeddings,
                &self.gamma,
                &self.head.data,
                &self.hidden,
                &self.norm,
                &self.logits,
            ]
            .into_iter()
            .map(DeviceBuffer::size_bytes)
            .sum::<usize>()
    }
    pub fn set_graph(&mut self, enabled: bool) -> Result<(), RuntimeError> {
        if enabled != self.options.graph {
            self.e.stream().synchronize()?;
            for l in &mut self.layers {
                l.set_graph(enabled);
            }
            for m in &mut self.mtp_layers {
                m.set_graph(enabled);
            }
            self.head_graph = None;
            self.full_graph.clear();
            self.options.graph = enabled;
        }
        Ok(())
    }
    /// Number of resident MTP (Multi-Token Prediction) modules loaded.
    pub fn num_mtp_layers(&self) -> usize {
        self.mtp_layers.len()
    }
    /// O(1) KV cache rollback across all transformer layers and MTP modules.
    pub fn truncate_kv(&mut self, new_prefix: usize) -> Result<(), RuntimeError> {
        if new_prefix > self.c.max_seq_len {
            return Err(RuntimeError::InvalidArg("truncate_kv exceeds max_seq_len"));
        }
        if self.layers.iter().any(|layer| new_prefix > layer.kv_prefix()) {
            return Err(RuntimeError::InvalidArg("truncate_kv cannot advance a trunk prefix"));
        }
        for l in &mut self.layers {
            l.truncate_kv(new_prefix)?;
        }
        for m in &mut self.mtp_layers {
            m.truncate_kv(new_prefix.min(m.kv_prefix()))?;
        }
        Ok(())
    }
    pub(crate) fn reset_mtp_prefixes(&mut self) -> Result<(), RuntimeError> {
        for module in &mut self.mtp_layers {
            module.truncate_kv(0)?;
        }
        Ok(())
    }
    pub(crate) fn settle_mtp(
        &mut self,
        before: &[usize],
        pos: usize,
        committed: usize,
    ) -> Result<(), RuntimeError> {
        let count = before.len();
        for (idx, (&prefix, module)) in before.iter().zip(&mut self.mtp_layers).enumerate() {
            let advanced = committed.saturating_sub(idx).div_ceil(count);
            let end = if advanced == 0 {
                prefix
            } else {
                prefix.min(pos + idx) + advanced
            };
            module.truncate_kv(end.min(module.kv_prefix()))?;
        }
        Ok(())
    }
    /// Current valid KV cache prefix length.
    pub fn kv_prefix(&self) -> usize {
        self.layers.first().map_or(0, ResidentLayer::kv_prefix)
    }
    /// Current valid KV cache prefix length for MTP module `mtp_idx`.
    pub fn mtp_kv_prefix(&self, mtp_idx: usize) -> usize {
        self.mtp_layers
            .get(mtp_idx)
            .map_or(0, crate::mtp::MtpModule::kv_prefix)
    }
    /// Copy the current final-layer hidden state (`[hidden_size]`) to host.
    pub fn current_hidden(&self) -> Result<Vec<f32>, RuntimeError> {
        let mut out = vec![0f32; self.c.layer.hidden_size];
        self.copy_hidden(&mut out)?;
        Ok(out)
    }
    /// Multi-token batch verification (`start_pos..start_pos + M`).
    /// Runs batched QPN `HMMA.884` projections across all `M` tokens, appends
    /// K/V to existing caches (Contiguous FP32 / Paged FP16 / Paged INT8), and
    /// returns final hidden states + GPU-computed greedy next-token IDs.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[usize],
        start_pos: usize,
    ) -> Result<crate::layer::verify_batch::VerifyBatchOutput, RuntimeError> {
        let mut out = VerifyBatchOutput::default();
        self.verify_into(tokens, start_pos, false, true, &mut out)?;
        Ok(out)
    }
    /// Same as `forward_verify_batch`, additionally returning full vocabulary
    /// logits (`[M * vocab_size]`) for stochastic rejection sampling or verification.
    pub fn forward_verify_batch_with_logits(
        &mut self,
        tokens: &[usize],
        start_pos: usize,
    ) -> Result<crate::layer::verify_batch::VerifyBatchOutput, RuntimeError> {
        let mut out = VerifyBatchOutput::default();
        self.verify_into(tokens, start_pos, true, true, &mut out)?;
        Ok(out)
    }

    pub(crate) fn verify_into(
        &mut self, tokens: &[usize], start_pos: usize, want_logits: bool,
        need_hidden: bool, out: &mut VerifyBatchOutput,
    ) -> Result<(), RuntimeError> {
        if self.c.layer.head_dim == 256 || self.active_adapter().is_some() || self.e.softcap.is_some() {
            return self.verify_serial(tokens, start_pos, want_logits, need_hidden, out);
        }
        crate::layer::verify_batch::run(
            &self.e,
            &mut self.layers,
            &mut self.verify_scratch,
            tokens,
            start_pos,
            self.c.vocab_size,
            &self.embeddings,
            &self.gamma,
            &self.head,
            &self.hidden,
            &self.norm,
            &self.logits,
            &self.candidates,
            want_logits,
            need_hidden,
            out,
        )
    }
    fn verify_serial(
        &mut self,
        tokens: &[usize],
        start: usize,
        want_logits: bool,
        need_hidden: bool,
        out: &mut VerifyBatchOutput,
    ) -> Result<(), RuntimeError> {
        if tokens.is_empty()
            || start > self.kv_prefix()
            || start
                .checked_add(tokens.len())
                .is_none_or(|n| n > self.c.max_seq_len)
            || tokens.iter().any(|&id| id >= self.c.vocab_size)
        {
            return Err(RuntimeError::InvalidArg("invalid verify inputs"));
        }
        out.hidden_states.clear();
        out.greedy_tokens.clear();
        if want_logits {
            out.logits.get_or_insert_with(Vec::new).clear();
        } else {
            out.logits = None;
        }
        for (i, &id) in tokens.iter().enumerate() {
            self.forward_hidden(id, start + i)?;
            out.greedy_tokens.push(self.select_greedy()?);
            if let Some(all) = &mut out.logits {
                let offset = all.len();
                all.resize(offset + self.c.vocab_size, 0.);
                self.logits.copy_to(&mut all[offset..])?;
            }
            if need_hidden {
                let offset = out.hidden_states.len();
                out.hidden_states.resize(offset + self.c.layer.hidden_size, 0.);
                self.copy_hidden(&mut out.hidden_states[offset..])?;
            }
        }
        Ok(())
    }
    /// Single-step probe of MTP module `mtp_idx` returning `(hidden, logits)` for verification.
    pub fn mtp_step_probe(
        &mut self,
        mtp_idx: usize,
        prev_hidden: &[f32],
        token_id: usize,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), RuntimeError> {
        if mtp_idx >= self.mtp_layers.len() {
            return Err(RuntimeError::InvalidArg("MTP module index out of range"));
        }
        if token_id >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("MTP token outside vocabulary"));
        }
        let eps = self.c.layer.rms_eps;
        let mtp = &mut self.mtp_layers[mtp_idx];
        mtp.forward_step_host(&self.e, &self.embeddings, prev_hidden, token_id, pos, eps)?;
        let norm = mtp.norm_ptr();
        self.project_normalized(norm)?;
        let hidden = self.mtp_layers[mtp_idx].download_hidden(&self.e)?;
        let mut logits = vec![0f32; self.c.vocab_size];
        self.logits.copy_to(&mut logits)?;
        Ok((hidden, logits))
    }
    /// Recursive / multi-stage MTP draft generation producing up to `num_steps`
    /// greedy candidate tokens starting from `(last_hidden, last_token)` at `pos`.
    pub fn draft_mtp(
        &mut self,
        last_hidden: &[f32],
        last_token: usize,
        pos: usize,
        num_steps: usize,
    ) -> Result<Vec<usize>, RuntimeError> {
        Ok(self
            .draft_mtp_with_logits(last_hidden, last_token, pos, num_steps, false)?
            .tokens)
    }
    /// Recursive / multi-stage MTP draft generation with optional full logits per step.
    pub fn draft_mtp_with_logits(
        &mut self,
        last_hidden: &[f32],
        last_token: usize,
        pos: usize,
        num_steps: usize,
        need_logits: bool,
    ) -> Result<crate::mtp::MtpDraftOutput, RuntimeError> {
        let num_mtp = self.mtp_layers.len();
        if num_mtp == 0 {
            return Err(RuntimeError::InvalidArg("model has no MTP modules"));
        }
        if last_token >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("MTP draft token outside vocabulary"));
        }
        let eps = self.c.layer.rms_eps;
        let mut tokens = Vec::with_capacity(num_steps);
        let mut all_logits = need_logits.then(|| Vec::with_capacity(num_steps));
        let mut cur_token = last_token;
        let mut prev_mtp_idx: Option<usize> = None;

        for step in 0..num_steps {
            let mtp_idx = step % num_mtp;
            let mtp_pos = (pos + step).min(self.mtp_layers[mtp_idx].kv_prefix());
            if mtp_pos >= self.c.max_seq_len {
                break;
            }
            if step == 0 {
                self.mtp_layers[mtp_idx].forward_step_host(
                    &self.e,
                    &self.embeddings,
                    last_hidden,
                    cur_token,
                    mtp_pos,
                    eps,
                )?;
            } else {
                let prev_ptr = self.mtp_layers[prev_mtp_idx.unwrap()].hidden_ptr();
                self.mtp_layers[mtp_idx].forward_step_ptr(
                    &self.e,
                    &self.embeddings,
                    prev_ptr,
                    cur_token,
                    mtp_pos,
                    eps,
                )?;
            }
            let norm_ptr = self.mtp_layers[mtp_idx].norm_ptr();
            self.project_normalized(norm_ptr)?;
            let next_tok = if need_logits {
                self.e.stream().synchronize()?;
                let mut l = vec![0f32; self.c.vocab_size];
                self.logits.copy_to(&mut l)?;
                let id = greedy_next_token(&l)
                    .ok_or(RuntimeError::InvalidArg("no candidate token in MTP draft"))?;
                all_logits.as_mut().unwrap().push(l);
                id
            } else {
                self.e
                    .reduce(&self.logits, &self.candidates, &self.winner)?;
                self.e.stream().synchronize()?;
                let mut id = [u32::MAX];
                self.winner.copy_to(&mut id)?;
                if id[0] as usize >= self.c.vocab_size {
                    return Err(RuntimeError::InvalidArg("no candidate token in MTP draft"));
                }
                id[0] as usize
            };
            tokens.push(next_tok);
            cur_token = next_tok;
            prev_mtp_idx = Some(mtp_idx);
        }
        Ok(crate::mtp::MtpDraftOutput {
            tokens,
            logits: all_logits,
        })
    }
    /// Batched greedy prefill and decode. The last prompt position supplies the
    /// first token; only the remaining N-1 complete decode iterations are timed.
    pub fn generate(
        &mut self,
        prompt: &[usize],
        count: usize,
    ) -> LoadResult<(Vec<usize>, std::time::Duration)> {
        if prompt.is_empty()
            || count == 0
            || prompt
                .len()
                .checked_add(count - 1)
                .is_none_or(|n| n > self.c.max_seq_len)
        {
            return Err("empty prompt, zero token limit, or insufficient KV capacity".into());
        }
        let tokens = prompt
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let first = self.prefill_tokens(&tokens)? as usize;
        let mut ids = Vec::with_capacity(count);
        ids.push(first);
        let start = std::time::Instant::now();
        while ids.len() < count {
            ids.push(self.forward_greedy(*ids.last().unwrap(), prompt.len() + ids.len() - 1)?);
        }
        Ok((ids, start.elapsed()))
    }
    /// Probe the actual resident first layer. Restart decoding at position 0
    /// after probing; subsequent probes may advance sequentially.
    pub fn probe_layer_zero(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, RuntimeError> {
        if token >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("token outside vocabulary"));
        }
        self.e.embedding(&self.embeddings, token, &self.hidden)?;
        run_resident(&self.e, &mut self.layers[0], &self.hidden, pos, None)?;
        self.e.stream().synchronize()?;
        let mut out = vec![0.; self.c.layer.hidden_size];
        self.hidden.copy_to(&mut out)?;
        Ok(out)
    }
    pub(crate) fn forward_hidden(
        &mut self,
        token_id: usize,
        pos: usize,
    ) -> Result<(), RuntimeError> {
        if token_id >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("token outside vocabulary"));
        }
        self.e.embedding(&self.embeddings, token_id, &self.hidden)?;
        for l in &mut self.layers {
            run_resident(&self.e, l, &self.hidden, pos, None)?
        }
        Ok(())
    }
    /// Synchronizes only to return the requested host logits. All GPU
    /// weights, caches and intermediates persist across decode steps.
    pub fn forward_token(&mut self, token_id: usize, pos: usize) -> Result<Vec<f32>, RuntimeError> {
        self.forward_hidden(token_id, pos)?;
        self.current_logits()
    }
    pub(crate) fn current_logits(&self) -> Result<Vec<f32>, RuntimeError> {
        self.project()?;
        self.e.stream().synchronize()?;
        let mut out = vec![0.; self.c.vocab_size];
        self.logits.copy_to(&mut out)?;
        Ok(out)
    }
    fn project(&self) -> Result<(), RuntimeError> {
        self.e
            .final_norm(&self.hidden, &self.gamma, &self.norm, self.c.layer.rms_eps)?;
        self.project_normalized(self.norm.device_ptr())
    }
    fn prefill_hidden(&mut self, tokens: &[u32]) -> Result<(), RuntimeError> {
        self.prefill_history(tokens, None)
    }
    pub(crate) fn prefill_history(
        &mut self,
        tokens: &[u32],
        history: Option<&mut [f32]>,
    ) -> Result<(), RuntimeError> {
        if tokens.is_empty()
            || tokens.len() > self.c.max_seq_len
            || tokens.iter().any(|&t| t as usize >= self.c.vocab_size)
        {
            return Err(RuntimeError::InvalidArg(
                "empty, oversized, or out-of-vocabulary prompt",
            ));
        }
        if tokens.len() == 1 {
            self.forward_hidden(tokens[0] as usize, 0)?;
            if let Some(history) = history {
                self.copy_hidden(history)?;
            }
            return Ok(());
        }
        if self.c.layer.head_dim == 256 || self.c.sliding_window.is_some_and(|w| tokens.len() > w) {
            let mut history = history;
            let h = self.c.layer.hidden_size;
            for (i, &t) in tokens.iter().enumerate() {
                self.forward_hidden(t as usize, i)?;
                if let Some(dst) = history.as_deref_mut() {
                    self.copy_hidden(&mut dst[i * h..(i + 1) * h])?;
                }
            }
            return Ok(());
        }
        crate::layer::prefill::run(
            &self.e,
            &mut self.layers,
            tokens,
            &self.embeddings,
            &self.hidden,
            history,
            self.refine_prefill,
        )
    }
    pub(crate) fn copy_hidden(&self, dst: &mut [f32]) -> Result<(), RuntimeError> {
        self.e.stream().synchronize()?;
        self.hidden.copy_to(dst)
    }
    pub(crate) fn restore_hidden(&mut self, state: &[f32]) -> Result<(), RuntimeError> {
        // Pageable HtoD can return after staging. Order the default-stream
        // copy between the previous and next users on the nonblocking stream.
        self.e.stream().synchronize()?;
        self.hidden.copy_from(state)?;
        self.e.ctx.synchronize()
    }
    /// Start a new sequence and return the GPU argmax at the last position.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<u32, RuntimeError> {
        self.prefill_hidden(tokens)?;
        Ok(self.select_greedy()? as u32)
    }
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        self.prefill_hidden(tokens)?;
        self.project()?;
        self.e.stream().synchronize()?;
        let mut out = vec![0.; self.c.vocab_size];
        self.logits.copy_to(&mut out)?;
        Ok(out)
    }
    fn forward_embedding_hidden(&mut self, emb: &[f32], pos: usize) -> Result<(), RuntimeError> {
        if emb.len() != self.c.layer.hidden_size {
            return Err(RuntimeError::InvalidArg("embedding length mismatch"));
        }
        self.restore_hidden(emb)?;
        for l in &mut self.layers {
            run_resident(&self.e, l, &self.hidden, pos, None)?;
        }
        Ok(())
    }
    fn prefill_visual_hidden(
        &mut self,
        token_ids: &[usize],
        visual_embeddings: &[f32],
        special: crate::vlm::VisionSpecialTokens,
    ) -> Result<usize, RuntimeError> {
        if token_ids.is_empty() || token_ids.len() > self.c.max_seq_len {
            return Err(RuntimeError::InvalidArg("empty or oversized multimodal prompt"));
        }
        let h = self.c.layer.hidden_size;
        let mut safe_tokens = Vec::with_capacity(token_ids.len());
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut vis_count = 0usize;
        let mut i = 0usize;
        while i < token_ids.len() {
            if token_ids[i] == special.image_pad_id {
                let start = i;
                while i < token_ids.len() && token_ids[i] == special.image_pad_id {
                    safe_tokens.push(0u32);
                    vis_count += 1;
                    i += 1;
                }
                spans.push((start, i - start));
            } else {
                let tid = token_ids[i];
                if tid >= self.c.vocab_size {
                    return Err(RuntimeError::InvalidArg("multimodal text token outside vocabulary"));
                }
                safe_tokens.push(tid as u32);
                i += 1;
            }
        }
        if visual_embeddings.len() != vis_count * h {
            return Err(RuntimeError::InvalidArg(
                "visual_embeddings length does not match <|image_pad|> count * hidden_size",
            ));
        }
        if !visual_embeddings.iter().all(|v| v.is_finite()) {
            return Err(RuntimeError::InvalidArg("non-finite visual embedding"));
        }
        if vis_count == 0 {
            self.prefill_hidden(&safe_tokens)?;
            return Ok(0);
        }
        if token_ids.len() == 1
            || self.c.layer.head_dim == 256
            || self.c.sliding_window.is_some_and(|w| token_ids.len() > w)
        {
            let mut vis_cursor = 0usize;
            for (pos, &tid) in token_ids.iter().enumerate() {
                if tid == special.image_pad_id {
                    let start = vis_cursor * h;
                    self.forward_embedding_hidden(&visual_embeddings[start..start + h], pos)?;
                    vis_cursor += 1;
                } else {
                    self.forward_hidden(tid, pos)?;
                }
            }
            return Ok(vis_count);
        }
        crate::layer::prefill::run_with_visual(
            &self.e,
            &mut self.layers,
            &safe_tokens,
            &self.embeddings,
            Some((visual_embeddings, &spans)),
            &self.hidden,
            None,
            self.refine_prefill,
        )?;
        Ok(vis_count)
    }
    /// Prefill a multimodal prompt by splicing `visual_embeddings` (`[N_vis, hidden_size]`)
    /// into every `<|image_pad|>` position and return the GPU-selected next token ID.
    pub fn prefill_with_visual_embeddings(
        &mut self,
        token_ids: &[usize],
        visual_embeddings: &[f32],
        special: crate::vlm::VisionSpecialTokens,
    ) -> Result<usize, RuntimeError> {
        self.prefill_visual_hidden(token_ids, visual_embeddings, special)?;
        self.select_greedy()
    }
    /// Prefill a multimodal prompt with visual embedding splicing and return full vocabulary logits.
    pub fn prefill_with_visual_embeddings_logits(
        &mut self,
        token_ids: &[usize],
        visual_embeddings: &[f32],
        special: crate::vlm::VisionSpecialTokens,
    ) -> Result<Vec<f32>, RuntimeError> {
        self.prefill_visual_hidden(token_ids, visual_embeddings, special)?;
        self.current_logits()
    }
    /// End-to-end multimodal prefill (splicing `visual_embeddings` at `<|image_pad|>` positions)
    /// followed by autoregressive text decoding across all layers.
    pub fn generate_multimodal(
        &mut self,
        prompt_tokens: &[usize],
        visual_embeddings: &[f32],
        special: crate::vlm::VisionSpecialTokens,
        max_tokens: usize,
        mut sampler: crate::sampling::Sampler,
    ) -> LoadResult<MultimodalGeneration> {
        sampler.validate()?;
        if prompt_tokens.is_empty()
            || max_tokens == 0
            || prompt_tokens
                .len()
                .checked_add(max_tokens - 1)
                .is_none_or(|n| n > self.c.max_seq_len)
        {
            return Err("empty prompt, zero token limit, or insufficient KV capacity".into());
        }
        let prefill_start = std::time::Instant::now();
        let visual_tokens =
            self.prefill_visual_hidden(prompt_tokens, visual_embeddings, special)?;
        let first = if sampler.temperature == 0. {
            self.select_greedy()?
        } else {
            let logits = self.current_logits()?;
            sampler.sample(&logits)?
        };
        let ttft = prefill_start.elapsed();
        let mut tokens = Vec::with_capacity(max_tokens);
        tokens.push(first);
        let decode_start = std::time::Instant::now();
        for step in 1..max_tokens {
            let pos = prompt_tokens.len() + step - 1;
            let prev = *tokens.last().unwrap();
            let next = if sampler.temperature == 0. {
                self.forward_greedy(prev, pos)?
            } else {
                sampler.sample(&self.forward_token(prev, pos)?)?
            };
            tokens.push(next);
        }
        let decode = decode_start.elapsed();
        Ok(MultimodalGeneration {
            tokens,
            visual_tokens,
            prompt_tokens: prompt_tokens.len(),
            ttft,
            decode,
        })
    }
    /// Token-at-a-time baseline with identical last-position-only projection.
    pub fn prefill_serial(&mut self, tokens: &[u32]) -> Result<u32, RuntimeError> {
        let (&last, rest) = tokens
            .split_last()
            .ok_or(RuntimeError::InvalidArg("empty prompt"))?;
        for (pos, &t) in rest.iter().enumerate() {
            self.forward_hidden(t as usize, pos)?;
        }
        Ok(self.forward_greedy(last as usize, rest.len())? as u32)
    }
    /// Return the GPU-selected token; the sole DtoH transfer is one u32.
    pub fn forward_greedy(&mut self, id: usize, pos: usize) -> Result<usize, RuntimeError> {
        if id >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("token outside vocabulary"));
        }
        let can_full_graph = self.options.graph
            && self.options.kv_format != KvFormat::Fp32
            && self.rotary_dim() == self.c.layer.head_dim
            && self.c.sliding_window.is_none()
            && self.c.layer.num_q_heads / self.c.layer.num_kv_heads >= 2
            && pos < self.c.max_seq_len
            && !self.layers.is_empty()
            && pos <= self.layers[0].kv_prefix();
        if can_full_graph {
            let max_pages = (self.c.max_seq_len as u32).div_ceil(128);
            let bucket = (pos as u32 + 1)
                .div_ceil(128)
                .next_power_of_two()
                .min(max_pages);
            if !self.full_graph.contains_key(&bucket) {
                let stream = self.e.stream();
                stream.begin_capture()?;
                let cap_res = (|| -> Result<(), RuntimeError> {
                    let base = self.step_state.device_ptr();
                    self.e.embedding_devid(&self.embeddings, base, &self.hidden)?;
                    for l in &self.layers {
                        crate::layer::run_resident_devpos(&self.e, l, &self.hidden, base + 4, bucket)?;
                    }
                    self.project()?;
                    self.e.reduce(&self.logits, &self.candidates, &self.winner)
                })();
                let graph = stream.end_capture();
                cap_res?;
                self.full_graph.insert(bucket, graph?.instantiate()?);
            }
            let stream = self.e.stream();
            // SAFETY: every upload is drained before returning, including on graph-launch
            // errors. Capture has ended and both allocations are owned by the model.
            unsafe { self.step_upload.enqueue(&[id as u32, pos as u32], &self.step_state, stream)? };
            let launched = self.full_graph[&bucket].launch(stream);
            stream.synchronize()?;
            launched?;
            for l in &mut self.layers {
                l.truncate_kv(pos + 1)?;
            }
            let mut out = [u32::MAX];
            self.winner.copy_to(&mut out)?;
            if out[0] as usize >= self.c.vocab_size {
                return Err(RuntimeError::InvalidArg("no candidate token"));
            }
            return Ok(out[0] as usize);
        }
        self.forward_hidden(id, pos)?;
        self.select_greedy()
    }
    pub(crate) fn select_greedy(&mut self) -> Result<usize, RuntimeError> {
        let mut graph = self.head_graph.take();
        let result = crate::layer::segment(
            self.e.stream(),
            self.options.graph.then_some(&mut graph),
            || {
                self.project()?;
                self.e.reduce(&self.logits, &self.candidates, &self.winner)
            },
        );
        self.head_graph = graph;
        result?;
        self.e.stream().synchronize()?;
        let mut id = [u32::MAX];
        self.winner.copy_to(&mut id)?;
        if id[0] as usize >= self.c.vocab_size {
            return Err(RuntimeError::InvalidArg("no candidate token"));
        }
        Ok(id[0] as usize)
    }
}
/// Return the first maximal logit. NaNs are not candidates.
pub fn greedy_next_token(logits: &[f32]) -> Option<usize> {
    let mut best = None;
    for (id, &x) in logits.iter().enumerate() {
        if !x.is_nan() && best.is_none_or(|b| x > logits[b]) {
            best = Some(id)
        }
    }
    best
}

#[test]
fn forward_rollback_preserves_every_layer_prefix() -> LoadResult<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-0.6B");
    let checkpoint = dir.join("model.safetensors");
    if !checkpoint.exists() {
        eprintln!(
            "skipping rollback checkpoint test: {}",
            checkpoint.display()
        );
        return Ok(());
    }
    let mut cfg = QwenConfig::from_json(dir.join("config.json"), 4)?;
    cfg.num_layers = 2;
    let driver = voltasass_runtime::CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let mut model = load_model_from_safetensors(checkpoint, cfg, ctx)?;
    model.layers[0].truncate_kv(3)?;
    model.layers[1].truncate_kv(1)?;
    assert!(matches!(
        model.truncate_kv(2),
        Err(RuntimeError::InvalidArg(_))
    ));
    assert_eq!(model.layers[0].kv_prefix(), 3);
    assert_eq!(model.layers[1].kv_prefix(), 1);
    Ok(())
}

#[test]
fn architecture_config() -> LoadResult<()> {
    for (ty, eos, expected) in [
        ("qwen2", "42", vec![42]),
        ("llama", "[2, 7, 9]", vec![2, 7, 9]),
        ("mistral", "2", vec![2]),
    ] {
        let json = format!(
            r#"{{"model_type":"{ty}","hidden_size":1024,"intermediate_size":4096,"num_attention_heads":8,"num_key_value_heads":2,"rms_norm_eps":0.00001,"rope_theta":500000,"num_hidden_layers":4,"max_position_embeddings":4096,"vocab_size":128,"tie_word_embeddings":false,"eos_token_id":{eos}}}"#
        );
        let c = QwenConfig::from_value(&crate::safetensors::parse_json(json.as_bytes())?, 128)?;
        assert_eq!(c.model_type.as_str(), ty);
        assert_eq!(c.layer.head_dim, 128);
        assert!(!c.tie_word_embeddings);
        assert_eq!(c.eos_token_ids, expected);
    }
    Ok(())
}
#[test]
fn real_g64_attention_at_page_boundary() -> LoadResult<()> {
    use voltasass_runtime::CudaDriver;
    let dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    if !dir.join("model.safetensors").try_exists()? {
        return Ok(());
    }
    let d = CudaDriver::load()?;
    let ctx = d.retain_primary(d.find_sm70_device()?.ordinal)?;
    let mut c = QwenConfig::from_json(dir.join("config.json"), 256)?;
    c.num_layers = 1;
    let mut m = load_model_with_options(
        dir,
        c,
        ctx,
        DecodeOptions {
            kv_format: KvFormat::Int8,
            graph: true,
        },
    )?;
    for pos in 0..130 {
        m.probe_layer_zero([785, 6722, 315, 9625, 374][pos % 5], pos)?;
        if matches!(pos, 0 | 1 | 127..=129) {
            m.layers[0].verify_g64_attention(pos)?;
        }
    }
    Ok(())
}
