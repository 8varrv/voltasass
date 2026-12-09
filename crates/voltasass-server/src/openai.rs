use crate::chat::{
    parse_tool_choice, parse_tools, render_chat_with_jinja_messages, render_chat_with_template,
    ChatRenderOptions, ChatTemplate, ToolChoice, ToolDefinition,
};
use crate::jinja::JinjaValue;
use crate::json::{parse, quote, Json};
use crate::prod_middleware::{
    openai_to_anthropic_response, AnthropicSseTranslator, OpenAiChatRequest, OpenAiChatResponse,
    OpenAiStreamDelta, OpenAiToolCall, OpenAiToolChoice, OpenAiUsage,
};
use crate::tool_constraint::{
    build_tool_constraint_from_json, ToolCallConstraint, ToolConstraintPlan,
};
use crate::vlm_api::{
    expand_image_placeholders, parse_multimodal_messages, ContentPart, ImageSource,
    VisionPlaceholderTemplate,
};
use crate::{http, scheduler::Metrics};
use std::{
    cell::Cell,
    error::Error,
    io,
    sync::{mpsc::SyncSender, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use voltasass_engine::{
    chat::ChatMessage,
    generate::{
        generate_ngram_stream, GenerateOptions, GenerationDecoder, GenerationEvent, TokenBytes,
    },
    hybrid::HybridModel,
    model::ModelType,
    qwen4::Qwen4Model,
    sampling::SamplingParams,
    spec_arch::dflash2::DFlash2DraftModel,
    tokenizer::Tokenizer,
    vlm::VisionSpecialTokens,
    GenerateParams, Generation, QwenModel, Session, SpeculativeMethod, SpeculativeStats,
    StopReason,
};

use voltasass_engine::structured::{
    GbnfGrammar, JsonSchema, JsonSchemaConstraint, JsonValue, LogitConstraint, ParsedEvent,
    ParsedToolCall, RegexConstraint, TokenLogprob,
};

fn enum_value(value: &Json) -> Result<JsonValue, &'static str> {
    Ok(match value {
        Json::Null => JsonValue::Null,
        Json::Bool(b) => JsonValue::Bool(*b),
        Json::String(s) => JsonValue::String(s.clone()),
        Json::Number(n) => {
            voltasass_engine::structured::parse_json(n).map_err(|_| "invalid enum number")?
        }
        Json::Array(a) => JsonValue::Array(a.iter().map(enum_value).collect::<Result<_, _>>()?),
        Json::Object(o) => JsonValue::Object(
            o.iter()
                .map(|(k, v)| Ok((k.clone(), enum_value(v)?)))
                .collect::<Result<_, &'static str>>()?,
        ),
    })
}

fn schema(value: &Json) -> Result<JsonSchema, &'static str> {
    let o = value.object()?;
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "type"
                | "properties"
                | "required"
                | "additionalProperties"
                | "items"
                | "minItems"
                | "maxItems"
                | "enum"
                | "description"
                | "title"
                | "$schema"
        )
    }) {
        return Err("unsupported JSON schema keyword");
    }
    let ty = o.get("type").map(Json::text).transpose()?;
    let base = match ty {
        Some("object") => {
            let mut properties = std::collections::BTreeMap::new();
            if let Some(p) = o.get("properties") {
                for (k, v) in p.object()? {
                    properties.insert(k.clone(), schema(v)?);
                }
            }
            let mut required = Vec::new();
            if let Some(r) = o.get("required") {
                for v in r.array()? {
                    required.push(v.text()?.to_owned());
                }
            }
            let additional_properties = match o.get("additionalProperties") {
                None => true,
                Some(Json::Bool(b)) => *b,
                _ => return Err("additionalProperties must be boolean"),
            };
            if !additional_properties && required.iter().any(|k| !properties.contains_key(k)) {
                return Err("unknown required property");
            }
            JsonSchema::Object {
                properties,
                required,
                additional_properties,
            }
        }
        Some("array") => {
            let bound = |key| {
                o.get(key)
                    .map(|v| {
                        v.number()?
                            .parse::<usize>()
                            .map_err(|_| "invalid array bound")
                    })
                    .transpose()
            };
            let min_items = bound("minItems")?;
            let max_items = bound("maxItems")?;
            if min_items.zip(max_items).is_some_and(|(min, max)| min > max) {
                return Err("invalid array bounds");
            }
            let items = Box::new(
                o.get("items")
                    .map(schema)
                    .transpose()?
                    .unwrap_or(JsonSchema::Any),
            );
            JsonSchema::Array {
                items,
                min_items,
                max_items,
            }
        }
        Some("integer") => JsonSchema::Integer,
        Some("number") => JsonSchema::Number,
        Some("boolean") => JsonSchema::Boolean,
        Some("string") => JsonSchema::String,
        Some("null") => JsonSchema::Null,
        None if o
            .keys()
            .all(|k| matches!(k.as_str(), "enum" | "description" | "title" | "$schema")) =>
        {
            JsonSchema::Any
        }
        _ => return Err("unsupported or missing schema type"),
    };
    if let Some(v) = o.get("enum") {
        let accepts = JsonSchemaConstraint::new(base);
        let values = v
            .array()?
            .iter()
            .map(enum_value)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|v| accepts.is_complete(&v.to_json_string()))
            .collect::<Vec<_>>();
        if values.is_empty() {
            return Err("empty enum");
        }
        return Ok(JsonSchema::Enum(values));
    }
    Ok(base)
}

fn response_format(v: &Json) -> Result<Option<JsonSchemaConstraint>, &'static str> {
    let obj = v.object()?;
    let s = match obj
        .get("type")
        .ok_or("missing response_format type")?
        .text()?
    {
        "text" => return Ok(None),
        "json_object" => JsonSchema::Object {
            properties: Default::default(),
            required: vec![],
            additional_properties: true,
        },
        "json_schema" => schema(
            obj.get("json_schema")
                .ok_or("missing json_schema")?
                .object()?
                .get("schema")
                .ok_or("missing schema")?,
        )?,
        _ => return Err("unsupported response_format"),
    };
    Ok(Some(JsonSchemaConstraint::new(s)))
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamOptions {
    pub include_usage: bool,
}

fn parse_f32_field(obj: &std::collections::BTreeMap<String, Json>, key: &str, err: &'static str) -> Result<Option<f32>, &'static str> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number()?.parse::<f32>().map(Some).map_err(|_| err),
    }
}

fn parse_usize_field(obj: &std::collections::BTreeMap<String, Json>, key: &str, err: &'static str) -> Result<Option<usize>, &'static str> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number()?.parse::<usize>().map(Some).map_err(|_| err),
    }
}

type VisionReply = Result<(usize, Vec<f32>), String>;
type VisionRequest = (Vec<u8>, SyncSender<VisionReply>);

/// Loaded GPU vision encoder (`mmproj*.gguf`) running on a dedicated CUDA
/// worker thread so HTTP worker threads can safely encode `image_url` inputs
/// on V100 SM70 with proper CUDA context affinity.
pub struct VisionRuntime {
    tx: Mutex<SyncSender<VisionRequest>>,
}

impl VisionRuntime {
    /// Opens an `mmproj*.gguf` file on a dedicated CUDA worker thread and
    /// uploads its vision encoder + projector weights to the given SM70 device.
    pub fn load_mmproj(
        path: &std::path::Path,
        device_ordinal: i32,
    ) -> Result<Self, Box<dyn Error>> {
        use voltasass_engine::vlm::{
            GpuVisionEncoder, ImageNormConfig, MmprojGguf, PreprocessConfig, VisionMlpKind,
            VisionNormKind, VisionPosEmbedKind,
        };
        use voltasass_runtime::CudaDriver;

        let path = path.to_path_buf();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<VisionRequest>(16);

        std::thread::spawn(move || {
            let init = (|| -> Result<(GpuVisionEncoder, PreprocessConfig, usize), String> {
                let driver = CudaDriver::load().map_err(|e| e.to_string())?;
                let ctx = driver
                    .retain_primary(device_ordinal)
                    .map_err(|e| e.to_string())?;
                let mut mmproj = MmprojGguf::open(&path).map_err(|e| e.to_string())?;
                let md = mmproj.metadata.clone();
                let pos_embed = if md.vision_tensors.iter().any(|t| t == "v.position_embd.weight")
                {
                    VisionPosEmbedKind::Learned2D
                } else {
                    VisionPosEmbedKind::VisionRope2D {
                        rope_theta: 10_000.0,
                    }
                };
                let mlp_kind = if md.vision_tensors.iter().any(|t| t.contains("ffn_gate")) {
                    VisionMlpKind::SwiGlu
                } else {
                    VisionMlpKind::Gelu
                };
                let norm_kind = if md.projector_type.contains("qwen2.5")
                    || md.projector_type.contains("qwen3")
                {
                    VisionNormKind::RmsNorm
                } else {
                    VisionNormKind::LayerNorm
                };
                let weights = mmproj
                    .load_weights(norm_kind, mlp_kind, pos_embed)
                    .map_err(|e| e.to_string())?;
                let llm_hidden_size = weights.config.llm_hidden_size;
                let preprocess = PreprocessConfig {
                    target_width: md.image_size,
                    target_height: md.image_size,
                    patch_size: md.patch_size,
                    spatial_merge_size: md.spatial_merge_size,
                    norm: ImageNormConfig {
                        mean: md.image_mean,
                        std: md.image_std,
                    },
                };
                let encoder = GpuVisionEncoder::new(ctx, &weights).map_err(|e| e.to_string())?;
                Ok((encoder, preprocess, llm_hidden_size))
            })();

            let (encoder, preprocess, llm_hidden_size) = match init {
                Ok(state) => {
                    let _ = ready_tx.send(Ok(()));
                    state
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };

            for (bytes, reply_tx) in job_rx {
                let res = (|| -> VisionReply {
                    use voltasass_engine::vlm::{preprocess_image, RgbImage};
                    let rgb = RgbImage::from_bytes(&bytes)
                        .map_err(|e| format!("invalid image payload: {e}"))?;
                    let pre = preprocess_image(&rgb, &preprocess)
                        .map_err(|e| format!("image preprocess failed: {e}"))?;
                    let (embeddings, _ms) = encoder
                        .encode_image(&pre)
                        .map_err(|e| format!("vision encoder failed: {e}"))?;
                    if embeddings.is_empty() || !embeddings.iter().all(|v| v.is_finite()) {
                        return Err(
                            "vision encoder produced empty or non-finite embeddings".into()
                        );
                    }
                    if llm_hidden_size == 0 || !embeddings.len().is_multiple_of(llm_hidden_size) {
                        return Err("vision encoder output dimension mismatch".into());
                    }
                    let num_tokens = embeddings.len() / llm_hidden_size;
                    Ok((num_tokens, embeddings))
                })();
                let _ = reply_tx.send(res);
            }
        });

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Mutex::new(job_tx),
            }),
            Ok(Err(e)) => Err(e.into()),
            Err(_) => Err("vision encoder worker thread terminated during init".into()),
        }
    }

    /// Decodes an image buffer (PNG/BMP/PPM), preprocesses patches, runs the
    /// GPU vision encoder + projector, and validates finite projected embeddings.
    /// Returns `(num_visual_tokens, projected_embeddings)`.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<(usize, Vec<f32>), String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send((bytes.to_vec(), reply_tx))
            .map_err(|_| "vision encoder worker stopped".to_owned())?;
        reply_rx
            .recv()
            .map_err(|_| "vision encoder worker dropped response".to_owned())?
    }
}

/// Wire protocol used to format the HTTP/SSE response for a `Completion` job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ApiProtocol {
    #[default]
    OpenAi,
    Anthropic,
}

/// Polymorphic structured decoding constraint wired into `GenerateOptions`.
pub enum DecodeConstraint {
    JsonSchema(JsonSchemaConstraint),
    Gbnf(GbnfGrammar),
    Regex(RegexConstraint),
    ToolCall(ToolCallConstraint),
}

impl DecodeConstraint {
    pub fn as_logit_constraint(&self) -> &dyn LogitConstraint {
        match self {
            Self::JsonSchema(c) => c,
            Self::Gbnf(c) => c,
            Self::Regex(c) => c,
            Self::ToolCall(c) => c,
        }
    }

    pub fn is_tool_call(&self) -> bool {
        matches!(self, Self::ToolCall(_))
    }
}

pub struct Completion {
    pub timeout_ms: Option<u64>,
    pub constraint: Option<DecodeConstraint>,
    pub advanced: SamplingParams,
    pub logprobs: bool,
    pub requested_top_logprobs: usize,
    pub explicit_seed: Option<u64>,
    pub stream_options: Option<StreamOptions>,
    pub enable_thinking: Option<bool>,
    pub protocol: ApiProtocol,
    pub cors_headers: String,
    pub visual_embeddings: Vec<Vec<f32>>,
    model: Option<String>,
    pub policy: GenerateParams,
    pub prompt: String,
    pub speculative: Option<bool>,
    chat: bool,
    stream: bool,
}
impl Completion {
    pub fn has_advanced(&self) -> bool {
        !self.advanced.logit_bias.is_empty()
            || self.advanced.dry_multiplier != 0.0
            || self.advanced.min_p != 0.0
            || self.advanced.typical_p != 1.0
            || self.advanced.xtc_probability != 0.0
            || self.advanced.mirostat_v2
            || self.advanced.top_logprobs != 0
            || self.logprobs
    }
    pub fn use_speculative(&self, default: bool) -> bool {
        self.speculative.unwrap_or(default)
            && self.visual_embeddings.is_empty()
            && self.constraint.is_none()
            && !self.has_advanced()
            && self.policy.repetition_penalty == 1.0
    }
    pub fn generation_options<'a>(
        advanced: &mut SamplingParams,
        logprobs: bool,
        constraint: Option<&'a DecodeConstraint>,
    ) -> GenerateOptions<'a> {
        let active = !advanced.logit_bias.is_empty()
            || advanced.dry_multiplier != 0.0
            || advanced.min_p != 0.0
            || advanced.typical_p != 1.0
            || advanced.xtc_probability != 0.0
            || advanced.mirostat_v2
            || advanced.top_logprobs != 0
            || logprobs;
        GenerateOptions {
            advanced: active.then(|| {
                let mut cfg = std::mem::take(advanced);
                if logprobs && cfg.top_logprobs == 0 {
                    cfg.top_logprobs = 1;
                }
                cfg
            }),
            constraint: constraint.map(DecodeConstraint::as_logit_constraint),
            ..Default::default()
        }
    }
    pub fn encode(
        &self,
        name: &str,
        capacity: usize,
        vocab: usize,
        tok: &MeteredTokenizer,
    ) -> Result<Vec<usize>, (&'static str, &'static str)> {
        if self.model.as_deref().is_some_and(|m| m != name) {
            return Err(("404 Not Found", "requested model is not loaded"));
        }
        if self
            .advanced
            .logit_bias
            .keys()
            .any(|id| *id >= vocab || tok.tokenizer.token_bytes(*id).is_err())
        {
            return Err(("400 Bad Request", "unknown logit_bias token"));
        }
        let ids = tok.tokenizer.encode(&self.prompt);
        if ids.is_empty()
            || ids
                .len()
                .checked_add(self.policy.max_tokens - 1)
                .is_none_or(|n| n > capacity)
        {
            return Err((
                "400 Bad Request",
                "prompt and max_tokens exceed model context",
            ));
        }
        Ok(ids)
    }
    pub fn parse(body: &str, chat: bool, kind: ModelType) -> Result<Self, String> {
        Self::parse_with_context(body, chat, kind, None, None)
    }

    pub fn parse_with_context(
        body: &str,
        chat: bool,
        kind: ModelType,
        chat_template: Option<&ChatTemplate>,
        vision: Option<&VisionRuntime>,
    ) -> Result<Self, String> {
        let json = parse(body).map_err(str::to_owned)?;
        let obj = json.object().map_err(str::to_owned)?;
        let model = obj
            .get("model")
            .filter(|v| !matches!(v, Json::Null))
            .map(Json::text)
            .transpose()
            .map_err(str::to_owned)?
            .map(str::to_owned);
        let mut policy = GenerateParams::default();
        if let Some(n) =
            parse_usize_field(obj, "max_tokens", "invalid max_tokens").map_err(str::to_owned)?
        {
            if n == 0 {
                return Err("max_tokens must be positive".into());
            }
            policy.max_tokens = n;
        }
        if let Some(n) =
            parse_usize_field(obj, "max_completion_tokens", "invalid max_completion_tokens")
                .map_err(str::to_owned)?
        {
            if n == 0 {
                return Err("max_completion_tokens must be positive".into());
            }
            policy.max_tokens = n;
        }
        if policy.max_tokens == 0 {
            return Err("max_tokens must be positive".into());
        }
        if let Some(j) = obj.get("temperature").filter(|v| !matches!(v, Json::Null)) {
            policy.sampler.temperature = j
                .number()
                .map_err(str::to_owned)?
                .parse()
                .map_err(|_| "invalid temperature".to_owned())?;
        }
        if let Some(j) = obj.get("top_p").filter(|v| !matches!(v, Json::Null)) {
            policy.sampler.top_p = j
                .number()
                .map_err(str::to_owned)?
                .parse()
                .map_err(|_| "invalid top_p".to_owned())?;
        }
        if let Some(j) = obj.get("top_k").filter(|v| !matches!(v, Json::Null)) {
            policy.sampler.top_k = j
                .number()
                .map_err(str::to_owned)?
                .parse()
                .map_err(|_| "invalid top_k".to_owned())?;
        }
        policy.sampler.validate().map_err(str::to_owned)?;

        let explicit_seed = match obj.get("seed") {
            None | Some(Json::Null) => None,
            Some(v) => Some(
                v.number()
                    .map_err(str::to_owned)?
                    .parse::<u64>()
                    .map_err(|_| "invalid seed".to_owned())?,
            ),
        };
        if let Some(seed) = explicit_seed {
            policy.sampler.seed = seed;
        }

        if let Some(rp) = parse_f32_field(obj, "repetition_penalty", "invalid repetition_penalty")
            .map_err(str::to_owned)?
        {
            if !rp.is_finite() || rp < 1.0 {
                return Err("repetition_penalty must be finite and >= 1.0".into());
            }
            policy.repetition_penalty = rp;
        }

        let mut advanced = SamplingParams::default();
        if let Some(v) = parse_f32_field(obj, "min_p", "invalid min_p").map_err(str::to_owned)? {
            if !(0.0..=1.0).contains(&v) {
                return Err("min_p must be in [0.0, 1.0]".into());
            }
            advanced.min_p = v;
        }
        if let Some(v) =
            parse_f32_field(obj, "typical_p", "invalid typical_p").map_err(str::to_owned)?
        {
            if !(0.0..=1.0).contains(&v) {
                return Err("typical_p must be in [0.0, 1.0]".into());
            }
            advanced.typical_p = v;
        }
        if let Some(v) = parse_f32_field(obj, "dry_multiplier", "invalid dry_multiplier")
            .map_err(str::to_owned)?
        {
            if !v.is_finite() || v < 0.0 {
                return Err("dry_multiplier must be finite and >= 0.0".into());
            }
            advanced.dry_multiplier = v;
        }
        if let Some(v) =
            parse_f32_field(obj, "dry_base", "invalid dry_base").map_err(str::to_owned)?
        {
            if !v.is_finite() || v < 1.0 {
                return Err("dry_base must be finite and >= 1.0".into());
            }
            advanced.dry_base = v;
        }
        if let Some(v) =
            parse_usize_field(obj, "dry_allowed_length", "invalid dry_allowed_length")
                .map_err(str::to_owned)?
        {
            advanced.dry_allowed_length = v;
        }
        if let Some(v) = parse_f32_field(obj, "xtc_threshold", "invalid xtc_threshold")
            .map_err(str::to_owned)?
        {
            if !(0.0..=1.0).contains(&v) {
                return Err("xtc_threshold must be in [0.0, 1.0]".into());
            }
            advanced.xtc_threshold = v;
        }
        if let Some(v) = parse_f32_field(obj, "xtc_probability", "invalid xtc_probability")
            .map_err(str::to_owned)?
        {
            if !(0.0..=1.0).contains(&v) {
                return Err("xtc_probability must be in [0.0, 1.0]".into());
            }
            advanced.xtc_probability = v;
        }
        if let Some(mode) = parse_usize_field(obj, "mirostat_mode", "invalid mirostat_mode")
            .map_err(str::to_owned)?
        {
            match mode {
                0 => advanced.mirostat_v2 = false,
                2 => advanced.mirostat_v2 = true,
                _ => return Err("mirostat_mode must be 0 or 2".into()),
            }
        }
        if let Some(v) =
            parse_f32_field(obj, "mirostat_tau", "invalid mirostat_tau").map_err(str::to_owned)?
        {
            if !v.is_finite() || v <= 0.0 {
                return Err("mirostat_tau must be finite and > 0.0".into());
            }
            advanced.mirostat_tau = v;
        }
        if let Some(v) =
            parse_f32_field(obj, "mirostat_eta", "invalid mirostat_eta").map_err(str::to_owned)?
        {
            if !v.is_finite() || v <= 0.0 {
                return Err("mirostat_eta must be finite and > 0.0".into());
            }
            advanced.mirostat_eta = v;
        }

        let explicit_logprobs = match obj.get("logprobs") {
            None | Some(Json::Null) => None,
            Some(Json::Bool(b)) => Some(*b),
            _ => return Err("logprobs must be boolean".into()),
        };
        let requested_top_logprobs =
            parse_usize_field(obj, "top_logprobs", "invalid top_logprobs")
                .map_err(str::to_owned)?
                .unwrap_or(0);
        if requested_top_logprobs > 20 {
            return Err("top_logprobs must be between 0 and 20".into());
        }
        if explicit_logprobs == Some(false) && requested_top_logprobs > 0 {
            return Err("top_logprobs requires logprobs=true".into());
        }
        let logprobs = explicit_logprobs.unwrap_or(requested_top_logprobs > 0);
        advanced.top_logprobs = requested_top_logprobs;

        match obj.get("stop") {
            None | Some(Json::Null) => {}
            Some(Json::String(s)) => policy.stop_sequences.push(s.clone()),
            Some(j) => {
                for s in j.array().map_err(str::to_owned)? {
                    policy
                        .stop_sequences
                        .push(s.text().map_err(str::to_owned)?.into())
                }
            }
        }
        if policy.stop_sequences.len() > 4 || policy.stop_sequences.iter().any(String::is_empty) {
            return Err("expected at most four nonempty stop sequences".into());
        }
        if let Some(n) = obj.get("n").filter(|v| !matches!(v, Json::Null)) {
            if n.number().map_err(str::to_owned)? != "1" {
                return Err("only n=1 is supported".into());
            }
        }
        let stream = match obj.get("stream") {
            None | Some(Json::Null) => false,
            Some(Json::Bool(b)) => *b,
            _ => return Err("stream must be boolean".into()),
        };
        let stream_options = match obj.get("stream_options") {
            None | Some(Json::Null) => None,
            Some(v) => {
                if !stream {
                    return Err("stream_options requires stream=true".into());
                }
                let so = v.object().map_err(str::to_owned)?;
                let include_usage = match so.get("include_usage") {
                    None | Some(Json::Null) => false,
                    Some(Json::Bool(b)) => *b,
                    _ => return Err("stream_options.include_usage must be boolean".into()),
                };
                Some(StreamOptions { include_usage })
            }
        };
        let speculative = match obj.get("speculative") {
            None | Some(Json::Null) => None,
            Some(Json::Bool(b)) => Some(*b),
            _ => return Err("speculative must be boolean".into()),
        };

        let mut enable_thinking = match obj.get("chat_template_kwargs") {
            None | Some(Json::Null) => None,
            Some(v) => match v.object().map_err(str::to_owned)?.get("enable_thinking") {
                None | Some(Json::Null) => None,
                Some(Json::Bool(b)) => Some(*b),
                _ => return Err("chat_template_kwargs.enable_thinking must be boolean".into()),
            },
        };
        match obj.get("enable_thinking") {
            None | Some(Json::Null) => {}
            Some(Json::Bool(b)) => enable_thinking = Some(*b),
            _ => return Err("enable_thinking must be boolean".into()),
        }

        let mut visual_embeddings = Vec::new();
        let mut auto_tool_constraint: Option<ToolCallConstraint> = None;

        let prompt = if chat {
            let raw_msgs = obj.get("messages").ok_or("missing messages")?;
            let mm_msgs = parse_multimodal_messages(raw_msgs).map_err(|e| e.to_string())?;
            if mm_msgs.is_empty() {
                return Err("messages is empty".into());
            }
            for m in &mm_msgs {
                if !matches!(
                    m.role.as_str(),
                    "developer" | "system" | "user" | "assistant" | "tool"
                ) {
                    return Err("invalid message role".into());
                }
            }
            let total_images: usize = mm_msgs.iter().map(|m| m.image_count()).sum();
            let mut jinja_msgs: Vec<JinjaValue> = Vec::with_capacity(mm_msgs.len());
            let owned_text_msgs: Vec<(String, String)> = if total_images > 0 {
                let Some(v_rt) = vision else {
                    return Err(
                        "image_url input requires --mmproj <path> vision projector to be configured"
                            .into(),
                    );
                };
                let mut token_counts = Vec::with_capacity(total_images);
                for m in &mm_msgs {
                    for part in &m.parts {
                        if let ContentPart::ImageUrl { source, .. } = part {
                            match source {
                                ImageSource::DataUri { bytes, .. } => {
                                    let (num_tokens, embs) = v_rt.encode_image_bytes(bytes)?;
                                    token_counts.push(num_tokens);
                                    visual_embeddings.push(embs);
                                }
                                ImageSource::RemoteUrl(_) => {
                                    return Err(
                                        "remote http(s) image URLs are not supported; use data:image/...;base64,..."
                                            .into(),
                                    );
                                }
                            }
                        }
                    }
                }
                let expanded = expand_image_placeholders(
                    &mm_msgs,
                    &token_counts,
                    &VisionPlaceholderTemplate::qwen_vl(),
                )
                .map_err(|e| e.to_string())?;
                let msgs: Vec<(String, String)> = expanded
                    .messages
                    .into_iter()
                    .map(|m| (m.role, m.content))
                    .collect();
                for (r, c) in &msgs {
                    let mut map = std::collections::BTreeMap::new();
                    map.insert("role".to_owned(), JinjaValue::Str(r.clone()));
                    map.insert("content".to_owned(), JinjaValue::Str(c.clone()));
                    jinja_msgs.push(JinjaValue::Map(map));
                }
                msgs
            } else {
                let mut text_msgs: Vec<(String, String)> = Vec::with_capacity(mm_msgs.len());
                for m in mm_msgs {
                    let mut raw_text = String::new();
                    for part in m.parts {
                        if let ContentPart::Text(s) = part {
                            raw_text.push_str(&s);
                        }
                    }
                    let mut jmap = std::collections::BTreeMap::new();
                    jmap.insert("role".to_owned(), JinjaValue::Str(m.role.clone()));
                    jmap.insert("content".to_owned(), JinjaValue::Str(raw_text.clone()));
                    if let Some(tc_id) = &m.tool_call_id {
                        jmap.insert("tool_call_id".to_owned(), JinjaValue::Str(tc_id.clone()));
                    }
                    if !m.tool_calls.is_empty() {
                        let jcalls: Vec<JinjaValue> = m
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                let mut fobj = std::collections::BTreeMap::new();
                                fobj.insert("name".to_owned(), JinjaValue::Str(tc.name.clone()));
                                let args_raw = tc.arguments.trim();
                                let args_val = if args_raw.is_empty() {
                                    JinjaValue::Map(std::collections::BTreeMap::new())
                                } else {
                                    JinjaValue::from_json_str(args_raw)
                                        .unwrap_or_else(|_| JinjaValue::Str(args_raw.to_owned()))
                                };
                                fobj.insert("arguments".to_owned(), args_val);
                                let mut tc_obj = std::collections::BTreeMap::new();
                                if let Some(id) = &tc.id {
                                    tc_obj.insert("id".to_owned(), JinjaValue::Str(id.clone()));
                                }
                                tc_obj.insert(
                                    "type".to_owned(),
                                    JinjaValue::Str("function".to_owned()),
                                );
                                tc_obj.insert("function".to_owned(), JinjaValue::Map(fobj));
                                JinjaValue::Map(tc_obj)
                            })
                            .collect();
                        jmap.insert("tool_calls".to_owned(), JinjaValue::List(jcalls));
                    }
                    jinja_msgs.push(JinjaValue::Map(jmap));

                    let mut text = raw_text;
                    if m.role == "assistant" && !m.tool_calls.is_empty() {
                        for tc in &m.tool_calls {
                            if !text.is_empty() && !text.ends_with('\n') {
                                text.push('\n');
                            }
                            let args_raw = tc.arguments.trim();
                            let args_json = if args_raw.is_empty() { "{}" } else { args_raw };
                            text.push_str(&format!(
                                "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                                quote(&tc.name),
                                args_json
                            ));
                        }
                    }
                    if m.role == "tool" {
                        let wrapped = format!("<tool_response>\n{text}\n</tool_response>");
                        if let Some(prev) = text_msgs
                            .last_mut()
                            .filter(|(r, c)| r == "user" && c.starts_with("<tool_response>\n"))
                        {
                            prev.1.push('\n');
                            prev.1.push_str(&wrapped);
                        } else {
                            text_msgs.push(("user".to_owned(), wrapped));
                        }
                    } else {
                        text_msgs.push((m.role, text));
                    }
                }
                text_msgs
            };
            let messages: Vec<ChatMessage<'_>> = owned_text_msgs
                .iter()
                .map(|(role, content)| ChatMessage {
                    role: role.as_str(),
                    content: content.as_str(),
                })
                .collect();

            let tools_val = obj.get("tools").filter(|v| !matches!(v, Json::Null));
            let tool_choice_val = obj.get("tool_choice").filter(|v| !matches!(v, Json::Null));
            let tools = match tools_val {
                None => Vec::new(),
                Some(v) => parse_tools(v).map_err(str::to_owned)?,
            };
            let tool_choice = match tool_choice_val {
                None => ToolChoice::Auto,
                Some(v) => parse_tool_choice(v, &tools).map_err(str::to_owned)?,
            };
            if !tools.is_empty()
                && matches!(tool_choice, ToolChoice::Required | ToolChoice::Function(_))
            {
                let tools_json = tools_val.unwrap().to_json_string();
                let tc_json = tool_choice_val.map(Json::to_json_string);
                if let ToolConstraintPlan::Required(tc) =
                    build_tool_constraint_from_json(&tools_json, tc_json.as_deref())
                        .map_err(|e| e.to_string())?
                {
                    auto_tool_constraint = Some(tc);
                }
            }
            let render_opts = ChatRenderOptions {
                enable_thinking,
                tools,
                tool_choice,
            };
            render_chat_with_jinja_messages(
                &messages,
                &jinja_msgs,
                kind,
                &render_opts,
                chat_template,
            )
        } else {
            obj.get("prompt")
                .ok_or("missing prompt")?
                .text()
                .map_err(str::to_owned)?
                .to_string()
        };
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }

        let rf_constraint = obj
            .get("response_format")
            .filter(|v| !matches!(v, Json::Null))
            .map(response_format)
            .transpose()
            .map_err(str::to_owned)?
            .flatten()
            .map(DecodeConstraint::JsonSchema);
        let gbnf_constraint = match obj.get("grammar") {
            None | Some(Json::Null) => None,
            Some(Json::String(g)) => Some(DecodeConstraint::Gbnf(
                GbnfGrammar::parse(g).map_err(|e| format!("invalid GBNF grammar: {e}"))?,
            )),
            _ => return Err("grammar must be a string".into()),
        };
        let regex_constraint = match obj.get("regex") {
            None | Some(Json::Null) => None,
            Some(Json::String(r)) => Some(DecodeConstraint::Regex(
                RegexConstraint::new(r).map_err(|e| format!("invalid regex: {e}"))?,
            )),
            _ => return Err("regex must be a string".into()),
        };
        let explicit_count = usize::from(rf_constraint.is_some())
            + usize::from(gbnf_constraint.is_some())
            + usize::from(regex_constraint.is_some());
        if explicit_count > 1 {
            return Err("specify at most one of response_format, grammar, or regex".into());
        }
        let constraint = rf_constraint
            .or(gbnf_constraint)
            .or(regex_constraint)
            .or_else(|| auto_tool_constraint.map(DecodeConstraint::ToolCall));

        if let Some(v) = obj.get("logit_bias").filter(|v| !matches!(v, Json::Null)) {
            for (k, v) in v.object().map_err(str::to_owned)? {
                let id = k
                    .parse()
                    .map_err(|_| "invalid logit_bias token id".to_owned())?;
                let value = v
                    .number()
                    .map_err(str::to_owned)?
                    .parse::<f32>()
                    .map_err(|_| "invalid logit_bias value".to_owned())?;
                if !(-100.0..=100.0).contains(&value) {
                    return Err("logit_bias must be between -100 and 100".into());
                }
                advanced.logit_bias.insert(id, value);
            }
        }
        let timeout_ms = obj
            .get("timeout_ms")
            .filter(|v| !matches!(v, Json::Null))
            .map(|v| {
                v.number()
                    .map_err(str::to_owned)?
                    .parse::<u64>()
                    .map_err(|_| "invalid timeout_ms".to_owned())
            })
            .transpose()?;
        Ok(Self {
            timeout_ms,
            advanced,
            logprobs,
            requested_top_logprobs,
            explicit_seed,
            stream_options,
            enable_thinking,
            protocol: ApiProtocol::OpenAi,
            cors_headers: String::new(),
            visual_embeddings,
            constraint,
            model,
            speculative,
            policy,
            prompt,
            chat,
            stream,
        })
    }

    /// Converts a parsed Anthropic `/v1/messages` request (already adapted into
    /// `OpenAiChatRequest` via `prod_middleware::anthropic_to_openai_request`)
    /// into a `Completion` job that runs through the standard inference scheduler.
    pub fn from_anthropic_openai(
        oa: &OpenAiChatRequest,
        kind: ModelType,
        chat_template: Option<&ChatTemplate>,
    ) -> Result<Self, String> {
        let mut policy = GenerateParams::default();
        if let Some(n) = oa.max_tokens {
            if n == 0 {
                return Err("max_tokens must be positive".into());
            }
            policy.max_tokens = n as usize;
        }
        if let Some(t) = oa.temperature {
            policy.sampler.temperature = t;
        }
        if let Some(p) = oa.top_p {
            policy.sampler.top_p = p;
        }
        policy.sampler.validate().map_err(str::to_owned)?;
        if oa.stop.len() > 4 || oa.stop.iter().any(String::is_empty) {
            return Err("expected at most four nonempty stop_sequences".into());
        }
        policy.stop_sequences = oa.stop.clone();

        if oa.messages.is_empty() {
            return Err("messages is empty".into());
        }
        let owned_msgs: Vec<(String, String)> = oa
            .messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone().unwrap_or_default()))
            .collect();
        let messages: Vec<ChatMessage<'_>> = owned_msgs
            .iter()
            .map(|(role, content)| ChatMessage {
                role: role.as_str(),
                content: content.as_str(),
            })
            .collect();

        let tools: Vec<ToolDefinition> = oa
            .tools
            .iter()
            .map(|t| {
                let mut fn_obj = std::collections::BTreeMap::new();
                fn_obj.insert("name".to_owned(), JsonValue::String(t.name.clone()));
                if let Some(desc) = &t.description {
                    fn_obj.insert("description".to_owned(), JsonValue::String(desc.clone()));
                }
                fn_obj.insert("parameters".to_owned(), t.parameters.clone());
                let mut wrapper = std::collections::BTreeMap::new();
                wrapper.insert("type".to_owned(), JsonValue::String("function".to_owned()));
                wrapper.insert("function".to_owned(), JsonValue::Object(fn_obj));
                ToolDefinition {
                    name: t.name.clone(),
                    raw_json: JsonValue::Object(wrapper).to_json_string(),
                }
            })
            .collect();

        let tool_choice = match &oa.tool_choice {
            None | Some(OpenAiToolChoice::Auto) => ToolChoice::Auto,
            Some(OpenAiToolChoice::None) => ToolChoice::None,
            Some(OpenAiToolChoice::Required) => ToolChoice::Required,
            Some(OpenAiToolChoice::Function(name)) => ToolChoice::Function(name.clone()),
        };

        let mut constraint = None;
        if !tools.is_empty()
            && matches!(tool_choice, ToolChoice::Required | ToolChoice::Function(_))
        {
            let tools_json = format!(
                "[{}]",
                tools
                    .iter()
                    .map(|t| t.raw_json.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let tc_json = match &tool_choice {
                ToolChoice::Required => Some("\"required\"".to_owned()),
                ToolChoice::Function(name) => Some(format!(
                    r#"{{"type":"function","function":{{"name":{}}}}}"#,
                    quote(name)
                )),
                _ => None,
            };
            if let ToolConstraintPlan::Required(tc) =
                build_tool_constraint_from_json(&tools_json, tc_json.as_deref())
                    .map_err(|e| e.to_string())?
            {
                constraint = Some(DecodeConstraint::ToolCall(tc));
            }
        }

        let render_opts = ChatRenderOptions {
            enable_thinking: oa.enable_thinking,
            tools,
            tool_choice,
        };
        let prompt = render_chat_with_template(&messages, kind, &render_opts, chat_template);
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }

        Ok(Self {
            timeout_ms: None,
            constraint,
            advanced: SamplingParams::default(),
            logprobs: false,
            requested_top_logprobs: 0,
            explicit_seed: None,
            stream_options: None,
            enable_thinking: oa.enable_thinking,
            protocol: ApiProtocol::Anthropic,
            cors_headers: String::new(),
            visual_embeddings: Vec::new(),
            model: Some(oa.model.clone()),
            policy,
            prompt,
            speculative: None,
            chat: true,
            stream: oa.stream,
        })
    }
}
// Session callbacks deliver UTF-8 fragments, not necessarily one per token.
// Timestamp token selection before stop filtering and partial UTF-8 buffering.
pub struct MeteredTokenizer {
    pub tokenizer: Tokenizer,
    first: Cell<Option<Instant>>,
}
impl MeteredTokenizer {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            first: Cell::new(None),
        }
    }
}
impl TokenBytes for MeteredTokenizer {
    fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>> {
        if self.first.get().is_none() {
            self.first.set(Some(Instant::now()))
        }
        self.tokenizer.token_bytes(id)
    }
}
struct Response {
    // Common fields, excluding braces.
    metadata: String,
}
impl Response {
    fn frame(&self, choice: &str, finish: &str, extra: &str) -> String {
        format!(
            r#"{{{},"choices":[{{"index":0,{choice},"finish_reason":{finish}}}]{extra}}}"#,
            self.metadata
        )
    }
}

/// Routes ordinary and speculative text through the same chat formatter. While
/// inside a tool block, closing delimiters are active only outside JSON strings.
#[derive(Default, Copy, Clone, PartialEq)]
enum Channel {
    #[default]
    Content,
    Reasoning,
    Tool,
}
#[derive(Default)]
struct ChatOutputParser {
    channel: Channel,
    pending: String,
    tool_payload: String,
    in_string: bool,
    escaped: bool,
    next_tool_id: usize,
}
impl ChatOutputParser {
    fn push(&mut self, text: &str, mut emit: impl FnMut(ParsedEvent<'_>) -> bool) -> bool {
        self.pending.push_str(text);
        let mut pos = 0;
        loop {
            let tags: &[(&str, Channel)] = match self.channel {
                Channel::Content => &[
                    ("<think>", Channel::Reasoning),
                    ("<tool_call>", Channel::Tool),
                ],
                Channel::Reasoning => &[("</think>", Channel::Content)],
                Channel::Tool => &[("</tool_call>", Channel::Content)],
            };
            let rest = &self.pending[pos..];
            let hit = if self.channel == Channel::Tool {
                let (tag, to) = tags[0];
                let first_non_ws = self
                    .tool_payload
                    .bytes()
                    .chain(rest.bytes())
                    .find(|b| !b.is_ascii_whitespace());
                if first_non_ws == Some(b'<') {
                    // Qwen3.5/3.8 XML `<function=...><parameter=...>` format: quotes inside
                    // parameter bodies are literal text, not JSON string delimiters.
                    rest.find(tag).map(|i| (i, tag, to))
                } else {
                    let mut found = None;
                    for (i, b) in rest.bytes().enumerate() {
                        if self.escaped {
                            self.escaped = false;
                        } else if self.in_string && b == b'\\' {
                            self.escaped = true;
                        } else if b == b'"' {
                            self.in_string = !self.in_string;
                        } else if !self.in_string && b == b'<' && rest[i..].starts_with(tag) {
                            found = Some((i, tag, to));
                            break;
                        }
                    }
                    found
                }
            } else {
                tags.iter()
                    .filter_map(|&(tag, to)| rest.find(tag).map(|n| (n, tag, to)))
                    .min_by_key(|h| h.0)
            };
            let cut = hit.map_or_else(
                || {
                    if self.channel == Channel::Tool && self.in_string {
                        return rest.len();
                    }
                    let hold = tags
                        .iter()
                        .map(|(tag, _)| {
                            (1..tag.len())
                                .rev()
                                .find(|&n| rest.ends_with(&tag[..n]))
                                .unwrap_or(0)
                        })
                        .max()
                        .unwrap_or(0);
                    rest.len() - hold
                },
                |h| h.0,
            );
            let piece = &rest[..cut];
            if !piece.is_empty() {
                let ok = match self.channel {
                    Channel::Content => emit(ParsedEvent::Content(piece)),
                    Channel::Reasoning => emit(ParsedEvent::Reasoning(piece)),
                    Channel::Tool => {
                        self.tool_payload.push_str(piece);
                        true
                    }
                };
                if !ok {
                    return false;
                }
            }
            pos += cut;
            let Some((_, tag, to)) = hit else { break };
            if self.channel == Channel::Tool {
                self.in_string = false;
                self.escaped = false;
                let payload = std::mem::take(&mut self.tool_payload);
                if let Some(call) = parse_tool_payload(&payload, &mut self.next_tool_id) {
                    if !emit(ParsedEvent::ToolCall(call)) {
                        return false;
                    }
                } else if !emit(ParsedEvent::Content("<tool_call>"))
                    || !emit(ParsedEvent::Content(&payload))
                    || !emit(ParsedEvent::Content(tag))
                {
                    return false;
                }
            }
            self.channel = to;
            pos += tag.len();
        }
        self.pending.drain(..pos);
        true
    }
    fn finish(&mut self, mut emit: impl FnMut(ParsedEvent<'_>) -> bool) -> bool {
        let tail = std::mem::take(&mut self.pending);
        match self.channel {
            Channel::Content => tail.is_empty() || emit(ParsedEvent::Content(&tail)),
            Channel::Reasoning => tail.is_empty() || emit(ParsedEvent::Reasoning(&tail)),
            Channel::Tool => {
                emit(ParsedEvent::Content("<tool_call>"))
                    && emit(ParsedEvent::Content(&self.tool_payload))
                    && emit(ParsedEvent::Content(&tail))
            }
        }
    }
}

fn parse_xml_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    let trimmed = payload.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let body = &rest[name_end + 1..];
    let body = match body.rfind("</function>") {
        Some(end) => &body[..end],
        None => body,
    };
    let mut args = std::collections::BTreeMap::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_eq = &cursor[p_start + "<parameter=".len()..];
        let key_end = after_eq.find('>')?;
        let key = after_eq[..key_end].trim().to_owned();
        let val_start = &after_eq[key_end + 1..];
        let val_end = val_start.find("</parameter>")?;
        let mut raw_val = &val_start[..val_end];
        raw_val = raw_val
            .strip_prefix("\r\n")
            .or_else(|| raw_val.strip_prefix('\n'))
            .unwrap_or(raw_val);
        raw_val = raw_val
            .strip_suffix("\r\n")
            .or_else(|| raw_val.strip_suffix('\n'))
            .unwrap_or(raw_val);
        let jval = match voltasass_engine::structured::parse_json(raw_val.trim()) {
            Ok(
                v @ (JsonValue::Bool(_)
                | JsonValue::Null
                | JsonValue::Integer(_)
                | JsonValue::Number(_)),
            ) if !raw_val.contains('\n') => v,
            _ => JsonValue::String(raw_val.to_owned()),
        };
        args.insert(key, jval);
        cursor = &val_start[val_end + "</parameter>".len()..];
    }
    let id = format!("call_{next_id}");
    *next_id += 1;
    Some(ParsedToolCall {
        id,
        name: name.to_owned(),
        arguments_json: JsonValue::Object(args).to_json_string(),
    })
}

fn parse_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    if let Ok(JsonValue::Object(mut object)) =
        voltasass_engine::structured::parse_json(payload.trim())
    {
        if let Some(JsonValue::String(name)) = object.remove("name") {
            let id = match object.remove("id") {
                Some(JsonValue::String(id)) if !id.is_empty() => id,
                _ => {
                    let id = format!("call_{next_id}");
                    *next_id += 1;
                    id
                }
            };
            let arguments_json = match object.remove("arguments") {
                Some(JsonValue::String(s)) => s,
                Some(value) => value.to_json_string(),
                None => "{}".into(),
            };
            return Some(ParsedToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }
    parse_xml_tool_payload(payload, next_id)
}

#[derive(Default)]
struct ChatOutput {
    content: String,
    reasoning: String,
    calls: Vec<String>,
    structured_calls: Vec<OpenAiToolCall>,
    num_calls: usize,
}
impl ChatOutput {
    fn accept(
        &mut self,
        event: voltasass_engine::structured::ParsedEvent<'_>,
        stream: bool,
    ) -> Option<String> {
        use voltasass_engine::structured::ParsedEvent::*;
        let field = match event {
            Content(s) => {
                if !stream {
                    self.content.push_str(s);
                    return None;
                }
                format!(r#""content":{}"#, quote(s))
            }
            Reasoning(s) => {
                if !stream {
                    self.reasoning.push_str(s);
                    return None;
                }
                format!(r#""reasoning_content":{}"#, quote(s))
            }
            ToolCall(call) => {
                let index = self.num_calls;
                self.num_calls += 1;
                let fields = format!(
                    r#""id":{},"type":"function","function":{{"name":{},"arguments":{}}}"#,
                    quote(&call.id),
                    quote(&call.name),
                    quote(&call.arguments_json)
                );
                if !stream {
                    self.structured_calls.push(OpenAiToolCall {
                        id: call.id,
                        name: call.name,
                        arguments: call.arguments_json,
                    });
                    self.calls.push(format!("{{{fields}}}"));
                    return None;
                }
                format!(r#""tool_calls":[{{"index":{index},{fields}}}]"#)
            }
        };
        Some(format!(r#""delta":{{{field}}}"#))
    }
    fn message(&self) -> String {
        let mut fields = format!(
            r#""role":"assistant","content":{}"#,
            if self.content.is_empty() && !self.calls.is_empty() {
                "null".into()
            } else {
                quote(&self.content)
            }
        );
        if !self.reasoning.is_empty() {
            fields.push_str(&format!(
                r#","reasoning_content":{}"#,
                quote(&self.reasoning)
            ));
        }
        if !self.calls.is_empty() {
            fields.push_str(&format!(r#","tool_calls":[{}]"#, self.calls.join(",")));
        }
        format!(r#""message":{{{fields}}}"#)
    }
}
pub struct Job {
    pub(crate) ticket: crate::scheduler::Ticket,
    pub conn: http::Connection,
    pub done: SyncSender<io::Result<()>>,
    pub request: Completion,
    pub received: Instant,
}
pub trait CachedSession {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Generation, Box<dyn Error>>;
}
impl CachedSession for Session<'_> {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Generation, Box<dyn Error>> {
        self.generate_stream_with_options(ids, params, options, emit)
    }
}
pub enum Backend<'a> {
    Cached(&'a mut dyn CachedSession),
    Multimodal(&'a mut QwenModel),
    Ngram(&'a mut QwenModel, usize),
    Hybrid {
        model: &'a mut HybridModel,
        dflash2: Option<&'a mut DFlash2DraftModel>,
        dflash2_use_selector: bool,
    },
    Qwen4 {
        model: &'a mut Qwen4Model,
        spec_method: SpeculativeMethod,
        dflash2: Option<&'a mut DFlash2DraftModel>,
        dflash2_use_selector: bool,
        dflash2_draft_tokens: usize,
    },
}

const GGUF_EOS_TOKEN_IDS: [usize; 2] = [248046, 248044];

fn format_logprob_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn format_bytes_array(bytes: &[u8]) -> String {
    let mut out = String::from("[");
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push(']');
    out
}

fn format_chat_logprob_entry(lp: &TokenLogprob, tok: &dyn TokenBytes, top_k: usize) -> String {
    let bytes = tok.token_bytes(lp.token_id).unwrap_or(&[]);
    let token = String::from_utf8_lossy(bytes);
    let mut top = String::new();
    for (i, &(id, prob)) in lp.top_logprobs.iter().take(top_k).enumerate() {
        if i > 0 {
            top.push(',');
        }
        let tb = tok.token_bytes(id).unwrap_or(&[]);
        let ts = String::from_utf8_lossy(tb);
        top.push_str(&format!(
            r#"{{"token":{},"logprob":{},"bytes":{}}}"#,
            quote(&ts),
            format_logprob_f32(prob),
            format_bytes_array(tb)
        ));
    }
    format!(
        r#"{{"token":{},"logprob":{},"bytes":{},"top_logprobs":[{top}]}}"#,
        quote(&token),
        format_logprob_f32(lp.logprob),
        format_bytes_array(bytes)
    )
}

fn format_text_logprobs(entries: &[TokenLogprob], tok: &dyn TokenBytes, top_k: usize) -> String {
    let mut tokens = String::new();
    let mut probs = String::new();
    let mut tops = String::new();
    for (i, lp) in entries.iter().enumerate() {
        if i > 0 {
            tokens.push(',');
            probs.push(',');
            tops.push(',');
        }
        let bytes = tok.token_bytes(lp.token_id).unwrap_or(&[]);
        tokens.push_str(&quote(&String::from_utf8_lossy(bytes)));
        probs.push_str(&format_logprob_f32(lp.logprob));
        let mut map = String::from("{");
        for (j, &(id, prob)) in lp.top_logprobs.iter().take(top_k).enumerate() {
            if j > 0 {
                map.push(',');
            }
            let tb = tok.token_bytes(id).unwrap_or(&[]);
            map.push_str(&format!(
                "{}:{}",
                quote(&String::from_utf8_lossy(tb)),
                format_logprob_f32(prob)
            ));
        }
        map.push('}');
        tops.push_str(&map);
    }
    format!(r#","logprobs":{{"tokens":[{tokens}],"token_logprobs":[{probs}],"top_logprobs":[{tops}]}}"#)
}

fn first_stop_pos(bytes: &[u8], stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|s| bytes.windows(s.len()).position(|w| w == s.as_bytes()))
        .min()
}

#[allow(clippy::too_many_arguments)]
fn stream_multimodal(
    model: &mut QwenModel,
    tok: &dyn TokenBytes,
    ids: &[usize],
    visual_embeddings: &[Vec<f32>],
    params: &GenerateParams,
    options: GenerateOptions<'_>,
    emit: &mut impl FnMut(GenerationEvent<'_>) -> bool,
) -> Result<Generation, Box<dyn Error>> {
    let cfg = model.config();
    if ids.is_empty()
        || ids
            .len()
            .checked_add(params.max_tokens.saturating_sub(1))
            .is_none_or(|n| n > cfg.max_seq_len)
    {
        return Err("empty or oversized multimodal generation request".into());
    }
    if params.max_tokens == 0 {
        return Ok(Generation {
            tokens: Vec::new(),
            reason: StopReason::MaxTokens,
            reused: 0,
            prefilled: 0,
        });
    }
    let total_floats: usize = visual_embeddings.iter().map(Vec::len).sum();
    let mut flat_visual = Vec::with_capacity(total_floats);
    for emb in visual_embeddings {
        flat_visual.extend_from_slice(emb);
    }
    let special = VisionSpecialTokens::qwen_vl_default();
    let mut decoder = GenerationDecoder::new(
        tok,
        cfg.vocab_size,
        &cfg.eos_token_ids,
        ids,
        params,
        options,
    )?;
    let mut logits = model.prefill_with_visual_embeddings_logits(ids, &flat_visual, special)?;
    let mut tokens = Vec::with_capacity(params.max_tokens);
    let mut reason;
    loop {
        let (id, stop) = decoder.step(&mut logits, &mut *emit)?;
        if let Some(StopReason::Eos(eos_id)) = stop {
            reason = StopReason::Eos(eos_id);
            break;
        }
        tokens.push(id);
        if let Some(stop_reason) = stop {
            reason = stop_reason;
            break;
        }
        if tokens.len() >= params.max_tokens {
            reason = StopReason::MaxTokens;
            break;
        }
        let pos = ids.len() + tokens.len() - 1;
        logits = model.forward_token(id, pos)?;
    }
    if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
        if let Some(stop_reason) = decoder.finish(&mut *emit)? {
            reason = stop_reason;
        }
    }
    Ok(Generation {
        tokens,
        reason,
        reused: 0,
        prefilled: ids.len(),
    })
}

struct SpecRunSummary {
    reused: usize,
    proposed: usize,
    accepted: usize,
    steps: usize,
    decode: Duration,
}

fn stream_callback_tokens(
    tok: &dyn TokenBytes,
    ids: &[usize],
    params: &GenerateParams,
    emit: &mut impl FnMut(GenerationEvent<'_>) -> bool,
    drive: impl FnOnce(&mut dyn FnMut(usize) -> bool) -> Result<SpecRunSummary, Box<dyn Error>>,
) -> Result<(Generation, Option<SpeculativeStats>), Box<dyn Error>> {
    if params.max_tokens == 0 {
        return Ok((
            Generation {
                tokens: Vec::new(),
                reason: StopReason::MaxTokens,
                reused: 0,
                prefilled: 0,
            },
            None,
        ));
    }
    let mut tokens = Vec::with_capacity(params.max_tokens);
    let mut pending = Vec::new();
    let mut reason = StopReason::MaxTokens;
    let mut decode_err: Option<Box<dyn Error>> = None;
    let run = {
        let mut on_token = |id: usize| {
            if GGUF_EOS_TOKEN_IDS.contains(&id) || params.eos_token_ids.contains(&id) {
                reason = StopReason::Eos(id);
                return false;
            }
            tokens.push(id);
            let bytes = match tok.token_bytes(id) {
                Ok(b) => b,
                Err(e) => {
                    decode_err = Some(e);
                    return false;
                }
            };
            pending.extend_from_slice(bytes);
            if let Some(hit) = first_stop_pos(&pending, &params.stop_sequences) {
                if hit > 0
                    && !emit(GenerationEvent::Content(&String::from_utf8_lossy(
                        &pending[..hit],
                    )))
                {
                    reason = StopReason::Cancelled;
                } else {
                    reason = StopReason::StopSequence;
                }
                pending.clear();
                return false;
            }
            let hold = params
                .stop_sequences
                .iter()
                .filter_map(|s| {
                    (1..=pending.len().min(s.len().saturating_sub(1)))
                        .rev()
                        .find(|&n| pending.ends_with(&s.as_bytes()[..n]))
                })
                .max()
                .unwrap_or(0);
            let mut end = pending.len() - hold;
            let mut start = 0;
            while let Err(e) = std::str::from_utf8(&pending[start..end]) {
                start += e.valid_up_to();
                match e.error_len() {
                    Some(n) => start += n,
                    None => {
                        end = start;
                        break;
                    }
                }
            }
            if end > 0 {
                if !emit(GenerationEvent::Content(&String::from_utf8_lossy(
                    &pending[..end],
                ))) {
                    reason = StopReason::Cancelled;
                    return false;
                }
                pending.drain(..end);
            }
            true
        };
        drive(&mut on_token)?
    };
    if let Some(err) = decode_err {
        return Err(err);
    }
    if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) && !pending.is_empty() {
        if !emit(GenerationEvent::Content(&String::from_utf8_lossy(&pending))) {
            reason = StopReason::Cancelled;
        }
    }
    let stats = (run.proposed > 0).then(|| SpeculativeStats {
        draft_tokens: run.proposed,
        accepted_tokens: run.accepted,
        verify_steps: run.steps,
        generated_tokens: tokens.len(),
        acceptance_rate: run.accepted as f64 / run.proposed as f64,
        avg_tokens_per_step: if run.steps > 0 {
            tokens.len() as f64 / run.steps as f64
        } else {
            1.0
        },
        decode_tok_s: if run.decode.as_secs_f64() > 0. {
            tokens.len() as f64 / run.decode.as_secs_f64()
        } else {
            0.0
        },
    });
    Ok((
        Generation {
            tokens,
            reason,
            reused: run.reused,
            prefilled: ids.len().saturating_sub(run.reused),
        },
        stats,
    ))
}

pub fn generate(
    mut job: Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let result = generate_reply(&mut job, backend, ids, metrics, tok, name, serial);
    if result.is_err() && !job.ticket.timed_out() {
        job.ticket.cancel();
    }
    result
}

/// Drive a `CachedSession` with any `TokenBytes` implementation (used by tests
/// to validate HTTP/SSE framing, logprobs, and `stream_options` without GPU weights).
pub fn generate_cached_with_vocab(
    conn: &mut http::Connection,
    request: &mut Completion,
    session: &mut dyn CachedSession,
    ids: &[usize],
    tok: &dyn TokenBytes,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let metrics = Mutex::new(Metrics::default());
    let received = Instant::now();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = timestamp.as_secs();
    if let Some(seed) = request.explicit_seed {
        request.policy.sampler.seed = seed;
    } else {
        request.policy.sampler.seed = (timestamp.as_nanos() as u64) ^ serial;
    }
    generate_reply_inner(
        conn,
        request,
        Backend::Cached(session),
        ids,
        &metrics,
        tok,
        None,
        name,
        serial,
        received,
        created,
        || false,
    )
}

fn generate_reply(
    job: &mut Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = timestamp.as_secs();
    if let Some(seed) = job.request.explicit_seed {
        job.request.policy.sampler.seed = seed;
    } else {
        job.request.policy.sampler.seed = (timestamp.as_nanos() as u64) ^ serial;
    }
    tok.first.set(None);
    let ticket = &job.ticket;
    generate_reply_inner(
        &mut job.conn,
        &mut job.request,
        backend,
        ids,
        metrics,
        tok,
        Some(&tok.first),
        name,
        serial,
        job.received,
        created,
        || ticket.timed_out(),
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_reply_inner(
    conn: &mut http::Connection,
    q: &mut Completion,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &dyn TokenBytes,
    tok_first: Option<&Cell<Option<Instant>>>,
    name: &str,
    serial: u64,
    received: Instant,
    created: u64,
    timed_out: impl Fn() -> bool,
) -> io::Result<()> {
    let n = ids.len();
    let is_anthropic = q.protocol == ApiProtocol::Anthropic;
    let is_tool_constraint = q
        .constraint
        .as_ref()
        .is_some_and(DecodeConstraint::is_tool_call);
    let object = match (q.chat, q.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let prefix = if is_anthropic {
        "msg"
    } else if q.chat {
        "chatcmpl"
    } else {
        "cmpl"
    };
    let message_id = format!("{prefix}-{created}-{serial}");
    let response = Response {
        metadata: format!(
            r#""id":{},"object":"{object}","created":{created},"model":{}"#,
            quote(&message_id),
            quote(name)
        ),
    };
    let mut anth_sse = (is_anthropic && q.stream)
        .then(|| AnthropicSseTranslator::new(&message_id, name, n as u32));
    if q.stream {
        http::begin_sse_with_headers(conn, &q.cors_headers)?;
        if q.chat && !is_anthropic {
            http::event(
                conn,
                &response.frame(r#""delta":{"role":"assistant","content":""}"#, "null", ""),
            )?;
        }
    }
    let mut text = String::new();
    let mut tool_json_buf = String::new();
    let mut constrained_tool_id = 0usize;
    let start = Instant::now();
    let mut parser = (q.chat && q.constraint.is_none()).then(ChatOutputParser::default);
    let mut output = ChatOutput::default();
    let mut first_visible = None;
    let mut wire = Vec::new();
    let mut chat_logprobs: Vec<String> = Vec::new();
    let mut pending_stream_logprobs: Vec<String> = Vec::new();
    let mut text_logprobs: Vec<TokenLogprob> = Vec::new();
    let want_logprobs = q.logprobs;
    let top_logprobs_k = q.requested_top_logprobs;

    let mut deliver = |event: ParsedEvent<'_>, pending_lp: &mut Vec<String>| {
        if let Some(translator) = anth_sse.as_mut() {
            let events = match event {
                ParsedEvent::Content(s) => translator.push(OpenAiStreamDelta::Text(s.to_owned())),
                ParsedEvent::Reasoning(s) => {
                    translator.push(OpenAiStreamDelta::Thinking(s.to_owned()))
                }
                ParsedEvent::ToolCall(call) => {
                    let index = output.num_calls;
                    output.num_calls += 1;
                    let mut evs = translator.push(OpenAiStreamDelta::ToolCallStart {
                        index,
                        id: call.id,
                        name: call.name,
                    });
                    evs.extend(translator.push(OpenAiStreamDelta::ToolCallArguments {
                        index,
                        partial_json: call.arguments_json,
                    }));
                    evs
                }
            };
            for ev in events {
                if http::raw_sse_frame(conn, &ev.to_wire_frame()).is_err() {
                    return false;
                }
            }
            return true;
        }
        let choice = if q.chat {
            output.accept(event, q.stream)
        } else if let ParsedEvent::Content(s) = event {
            if q.stream {
                Some(format!(r#""text":{}"#, quote(s)))
            } else {
                text.push_str(s);
                None
            }
        } else {
            None
        };
        choice.is_none_or(|mut choice| {
            if want_logprobs && q.chat && !pending_lp.is_empty() {
                choice.push_str(&format!(
                    r#","logprobs":{{"content":[{}]}}"#,
                    pending_lp.join(",")
                ));
                pending_lp.clear();
            }
            http::event_buffered(
                &mut conn.socket,
                &response.frame(&choice, "null", ""),
                conn.http11,
                &mut wire,
            )
            .is_ok()
        })
    };
    let mut emit_event = |ev: GenerationEvent<'_>| {
        if timed_out() {
            return false;
        }
        match ev {
            GenerationEvent::Logprobs(lp) => {
                if want_logprobs {
                    if q.chat {
                        let entry = format_chat_logprob_entry(&lp, tok, top_logprobs_k);
                        if q.stream {
                            pending_stream_logprobs.push(entry);
                        } else {
                            chat_logprobs.push(entry);
                        }
                    } else {
                        text_logprobs.push(lp);
                    }
                }
                true
            }
            GenerationEvent::Content(delta) => {
                first_visible.get_or_insert_with(Instant::now);
                if is_tool_constraint {
                    tool_json_buf.push_str(delta);
                    return true;
                }
                match &mut parser {
                    Some(p) => p.push(delta, |ev| deliver(ev, &mut pending_stream_logprobs)),
                    None => deliver(ParsedEvent::Content(delta), &mut pending_stream_logprobs),
                }
            }
            GenerationEvent::Reasoning(s) => {
                first_visible.get_or_insert_with(Instant::now);
                deliver(ParsedEvent::Reasoning(s), &mut pending_stream_logprobs)
            }
            GenerationEvent::ToolCall(call) => {
                first_visible.get_or_insert_with(Instant::now);
                deliver(ParsedEvent::ToolCall(call), &mut pending_stream_logprobs)
            }
        }
    };
    let mut spec_stats = None;
    let generated = match backend {
        Backend::Cached(session) => session.stream(
            ids,
            &q.policy,
            Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref()),
            &mut emit_event,
        ),
        Backend::Multimodal(model) => stream_multimodal(
            model,
            tok,
            ids,
            &q.visual_embeddings,
            &q.policy,
            Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref()),
            &mut emit_event,
        ),
        Backend::Ngram(model, k) => {
            generate_ngram_stream(model, tok, ids, &q.policy, k, |delta| {
                emit_event(GenerationEvent::Content(delta))
            })
            .map(|(generation, stats)| {
                spec_stats = Some(stats);
                generation
            })
        }
        Backend::Hybrid {
            model,
            dflash2,
            dflash2_use_selector,
        } => {
            let options =
                Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref());
            let greedy_unconstrained = q.policy.sampler.temperature == 0.0
                && q.policy.repetition_penalty == 1.0
                && !q.logprobs
                && options.advanced.is_none()
                && options.constraint.is_none();
            if let (true, Some(dflash)) = (greedy_unconstrained, dflash2) {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_dflash2_callback(
                        dflash,
                        ids,
                        q.policy.max_tokens,
                        dflash2_use_selector,
                        false,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: run.reused,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.verify_steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else {
                model.generate_stream(tok, ids, &q.policy, options, &mut emit_event)
            }
        }
        Backend::Qwen4 {
            model,
            spec_method,
            dflash2,
            dflash2_use_selector,
            dflash2_draft_tokens,
        } => {
            let options =
                Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref());
            let greedy_unconstrained = q.policy.sampler.temperature == 0.0
                && q.policy.repetition_penalty == 1.0
                && !q.logprobs
                && options.advanced.is_none()
                && options.constraint.is_none();
            if let (true, Some(dflash)) = (greedy_unconstrained, dflash2) {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_dflash2_callback(
                        dflash,
                        ids,
                        q.policy.max_tokens,
                        dflash2_draft_tokens,
                        dflash2_use_selector,
                        false,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: run.reused,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.verify_steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else if greedy_unconstrained && spec_method != SpeculativeMethod::None {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_spec_callback(
                        ids,
                        q.policy.max_tokens,
                        spec_method,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: 0,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else {
                model.generate_stream(tok, ids, &q.policy, options, &mut emit_event)
            }
        }
    };
    if generated
        .as_ref()
        .is_ok_and(|g| g.reason != StopReason::Cancelled)
        && !timed_out()
    {
        if is_tool_constraint && !tool_json_buf.is_empty() {
            let ok = if let Some(call) = parse_tool_payload(&tool_json_buf, &mut constrained_tool_id)
            {
                deliver(ParsedEvent::ToolCall(call), &mut pending_stream_logprobs)
            } else {
                deliver(
                    ParsedEvent::Content(&tool_json_buf),
                    &mut pending_stream_logprobs,
                )
            };
            if !ok {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                ));
            }
        } else if !parser
            .as_mut()
            .is_none_or(|p| p.finish(|ev| deliver(ev, &mut pending_stream_logprobs)))
        {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ));
        }
    }
    let end = Instant::now();
    let generated = match generated {
        Ok(g) => g,
        Err(e) => {
            eprintln!("inference: {e}");
            if q.stream {
                if is_anthropic {
                    let frame = format!(
                        "event: error\ndata: {}\n\n",
                        http::error_body("inference failed", "server_error")
                    );
                    http::raw_sse_frame(conn, &frame)?;
                    return http::finish_sse(conn);
                }
                http::event(conn, &http::error_body("inference failed", "server_error"))?;
                return http::done(conn);
            }
            return http::error_with_headers(
                conn,
                "500 Internal Server Error",
                "inference failed",
                &q.cors_headers,
            );
        }
    };
    let count =
        generated.tokens.len() + usize::from(matches!(generated.reason, StopReason::Eos(_)));
    let first = if q.constraint.is_some() || spec_stats.is_some() {
        first_visible
    } else {
        tok_first.and_then(Cell::get).or(first_visible)
    }
    .unwrap_or(end);
    let ttft = (first - received).as_secs_f64();
    let cached = generated.reused;
    {
        let mut m = metrics.lock().unwrap();
        m.generation(n, count, ttft, (end - first).as_secs_f64());
        if spec_stats.is_none() {
            m.record(n, cached, (first - start).as_secs_f64());
        }
    }
    if timed_out() {
        if q.stream {
            if is_anthropic {
                let frame = format!(
                    "event: error\ndata: {}\n\n",
                    http::error_body("inference deadline expired", "timeout")
                );
                http::raw_sse_frame(conn, &frame)?;
                return http::finish_sse(conn);
            }
            http::event(
                conn,
                &http::error_body("inference deadline expired", "timeout"),
            )?;
            return http::done(conn);
        }
        return http::error_with_headers(
            conn,
            "408 Request Timeout",
            "inference deadline expired",
            &q.cors_headers,
        );
    }
    let finish_raw = match generated.reason {
        StopReason::Cancelled => {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ))
        }
        _ if output.num_calls > 0 => "tool_calls",
        StopReason::MaxTokens => "length",
        _ => "stop",
    };

    if is_anthropic {
        if let Some(mut translator) = anth_sse {
            let final_events = translator.push(OpenAiStreamDelta::Finish {
                finish_reason: finish_raw.to_owned(),
                stop_sequence: None,
                output_tokens: count as u32,
            });
            for ev in final_events {
                http::raw_sse_frame(conn, &ev.to_wire_frame())?;
            }
            return http::finish_sse(conn);
        }
        let oa_resp = OpenAiChatResponse {
            id: message_id,
            model: name.to_owned(),
            content: if output.content.is_empty() && !output.structured_calls.is_empty() {
                None
            } else {
                Some(output.content)
            },
            reasoning_content: (!output.reasoning.is_empty()).then_some(output.reasoning),
            tool_calls: output.structured_calls,
            finish_reason: finish_raw.to_owned(),
            stop_sequence: None,
            usage: OpenAiUsage {
                prompt_tokens: n as u32,
                completion_tokens: count as u32,
            },
        };
        let anth_resp = openai_to_anthropic_response(&oa_resp);
        return http::json(conn, "200 OK", &anth_resp.to_json_string(), &q.cors_headers);
    }

    let finish = match finish_raw {
        "tool_calls" => "\"tool_calls\"",
        "length" => "\"length\"",
        _ => "\"stop\"",
    };
    let rate = |tokens: usize, secs: f64| if secs > 0. { tokens as f64 / secs } else { 0. };
    let spec = if let Some(stats) = &spec_stats {
        format!(
            r#","spec_acceptance_rate":{},"avg_tokens_per_step":{}"#,
            stats.acceptance_rate, stats.avg_tokens_per_step
        )
    } else {
        String::new()
    };
    let usage_json = format!(
        r#","usage":{{"prompt_tokens":{n},"prompt_tokens_details":{{"cached_tokens":{cached}}},"completion_tokens":{count},"total_tokens":{}}}"#,
        n + count
    );
    let timings_json = format!(
        r#","timings":{{"ttft_ms":{},"prefill_tok_s":{},"decode_tok_s":{},"prefix_cached_tokens":{cached}{spec}}}"#,
        ttft * 1000.,
        rate(generated.prefilled, (first - start).as_secs_f64()),
        rate(count.saturating_sub(1), (end - first).as_secs_f64())
    );
    if q.stream {
        let mut choice = if q.chat {
            r#""delta":{}"#.to_owned()
        } else {
            r#""text":"""#.to_owned()
        };
        if want_logprobs && q.chat && !pending_stream_logprobs.is_empty() {
            choice.push_str(&format!(
                r#","logprobs":{{"content":[{}]}}"#,
                pending_stream_logprobs.join(",")
            ));
        }
        match q.stream_options {
            None => {
                let extra = format!("{usage_json}{timings_json}");
                http::event(conn, &response.frame(&choice, finish, &extra))?;
            }
            Some(StreamOptions {
                include_usage: false,
            }) => {
                http::event(conn, &response.frame(&choice, finish, &timings_json))?;
            }
            Some(StreamOptions {
                include_usage: true,
            }) => {
                http::event(conn, &response.frame(&choice, finish, &timings_json))?;
                let usage_chunk = format!(
                    r#"{{{},"choices":[]{usage_json}}}"#,
                    response.metadata
                );
                http::event(conn, &usage_chunk)?;
            }
        }
        http::done(conn)
    } else {
        let text = quote(&text);
        let mut choice = if q.chat {
            output.message()
        } else {
            format!(r#""text":{text}"#)
        };
        if want_logprobs {
            if q.chat {
                choice.push_str(&format!(
                    r#","logprobs":{{"content":[{}]}}"#,
                    chat_logprobs.join(",")
                ));
            } else {
                choice.push_str(&format_text_logprobs(&text_logprobs, tok, top_logprobs_k));
            }
        }
        let extra = format!("{usage_json}{timings_json}");
        http::json(
            conn,
            "200 OK",
            &response.frame(&choice, finish, &extra),
            &q.cors_headers,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_engine::generate::GenerationDecoder;

    struct Pieces;
    impl TokenBytes for Pieces {
        fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>> {
            Ok([b"7".as_slice(), b"{}", b"[]", b""][id])
        }
    }
    #[test]
    fn response_format_and_bias_drive_decoder() {
        for (format, expected) in [
            (r#"{"type":"json_object"}"#, 1),
            (
                r#"{"type":"json_schema","json_schema":{"name":"digits","strict":true,"schema":{"type":"integer","enum":[7]}}}"#,
                0,
            ),
            (r#"{"type":"text"}"#, 2),
        ] {
            let request =
                format!(r#"{{"prompt":"x","logit_bias":{{"2":50}},"response_format":{format}}}"#);
            let mut q = Completion::parse(&request, false, ModelType::Qwen3).unwrap();
            assert!(!q.use_speculative(true));
            let options = Completion::generation_options(
                &mut q.advanced,
                q.logprobs,
                q.constraint.as_ref(),
            );
            let mut decoder =
                GenerationDecoder::new(&Pieces, 4, &[3], &[0], &q.policy, options).unwrap();
            let mut text = String::new();
            let (id, _) = decoder
                .step(&mut [1., 2., 0., -100.], |e| {
                    if let GenerationEvent::Content(s) = e {
                        text.push_str(s);
                    }
                    true
                })
                .unwrap();
            assert_eq!(id, expected);
            decoder.finish(|_| true).unwrap();
            assert!(!text.is_empty());
        }
        for body in [
            r#"{"prompt":"x","logit_bias":{"1":101}}"#,
            r#"{"prompt":"x","response_format":{"type":"json_schema"}}"#,
        ] {
            assert!(Completion::parse(body, false, ModelType::Qwen3).is_err());
        }
    }
    #[test]
    fn chat_message_and_stream_split_tags() {
        for streaming in [true, false] {
            let mut parser = ChatOutputParser::default();
            let mut output = ChatOutput::default();
            let mut frames = Vec::new();
            let mut emit = |ev: voltasass_engine::structured::ParsedEvent<'_>| {
                if let Some(delta) = output.accept(ev, streaming) {
                    let response = Response {
                        metadata: r#""id":"chatcmpl-test""#.into(),
                    };
                    let frame = response.frame(&delta, "null", "");
                    frames.push(parse(&frame).unwrap());
                }
                true
            };
            let answer = r#"<think>why</think>yes<tool_call>{"name":"run","arguments":{"a":"\"</tool_call>\\</tool_call>"}}</tool_call>"#;
            for b in answer.as_bytes().chunks(1) {
                assert!(parser.push(std::str::from_utf8(b).unwrap(), &mut emit));
            }
            assert!(parser.finish(&mut emit));
            assert_eq!(output.num_calls, 1);
            if streaming {
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut calls = 0;
                for f in frames {
                    let d = f.object().unwrap()["choices"].array().unwrap()[0]
                        .object()
                        .unwrap()["delta"]
                        .object()
                        .unwrap();
                    if let Some(v) = d.get("reasoning_content") {
                        reasoning.push_str(v.text().unwrap());
                    }
                    if let Some(v) = d.get("content") {
                        content.push_str(v.text().unwrap());
                    }
                    if let Some(v) = d.get("tool_calls") {
                        calls += 1;
                        assert_eq!(
                            v.array().unwrap()[0].object().unwrap()["index"]
                                .number()
                                .unwrap(),
                            "0"
                        );
                    }
                }
                assert_eq!(
                    (reasoning.as_str(), content.as_str(), calls),
                    ("why", "yes", 1)
                );
            } else {
                let msg = parse(&format!("{{{}}}", output.message())).unwrap();
                let m = msg.object().unwrap()["message"].object().unwrap();
                assert_eq!(m["content"].text().unwrap(), "yes");
                assert_eq!(m["reasoning_content"].text().unwrap(), "why");
                let f = m["tool_calls"].array().unwrap()[0].object().unwrap()["function"]
                    .object()
                    .unwrap();
                assert_eq!(f["name"].text().unwrap(), "run");
                assert_eq!(
                    f["arguments"].text().unwrap(),
                    r#"{"a":"\"</tool_call>\\</tool_call>"}"#
                );
            }
        }
    }

    #[test]
    fn multiturn_tool_calls_and_xml_tool_parser() {
        let req = r#"{
            "model": "qwen3.8",
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_0", "content": "fn f() -> i32 { 1 }"}
            ],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        }"#;
        let parsed = Completion::parse(req, true, ModelType::Qwen3).unwrap();
        assert!(parsed.prompt.contains("<tool_call>"));
        assert!(parsed.prompt.contains("\"read_file\""));
        assert!(parsed.prompt.contains("<tool_response>\nfn f() -> i32 { 1 }\n</tool_response>"));

        let mut parser = ChatOutputParser::default();
        let mut calls = Vec::new();
        let xml_reply = "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=content>\npub fn hi() -> &'static str { \"hello\" }\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>";
        for chunk in xml_reply.as_bytes().chunks(3) {
            assert!(parser.push(std::str::from_utf8(chunk).unwrap(), |ev| {
                if let ParsedEvent::ToolCall(c) = ev {
                    calls.push(c);
                }
                true
            }));
        }
        assert!(parser.finish(|_| true));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let args = parse(&calls[0].arguments_json).unwrap();
        let obj = args.object().unwrap();
        assert_eq!(obj["path"].text().unwrap(), "src/lib.rs");
        assert_eq!(
            obj["content"].text().unwrap(),
            "pub fn hi() -> &'static str { \"hello\" }"
        );
        assert_eq!(obj["line"].number().unwrap(), "42");
    }
}
