use crate::chat::{
    parse_tool_choice, parse_tools, render_chat_with_jinja_messages, render_chat_with_template,
    ChatRenderOptions, ChatTemplate, ToolChoice, ToolDefinition,
};
use crate::jinja::JinjaValue;
use crate::json::{parse, quote, Json};
use crate::prod_middleware::{
    openai_to_anthropic_response, AnthropicSseTranslator, OpenAiChatRequest, OpenAiChatResponse,
    OpenAiStreamDelta, OpenAiToolChoice, OpenAiUsage,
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
    GbnfGrammar, JsonSchemaConstraint, JsonValue, LogitConstraint, ParsedEvent,
    RegexConstraint, TokenLogprob,
};


mod generate;
mod output_parser;
mod schema;
mod vision;

pub use generate::{generate, generate_cached_with_vocab};
pub use vision::VisionRuntime;

use schema::{parse_f32_field, parse_usize_field, response_format};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamOptions {
    pub include_usage: bool,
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

