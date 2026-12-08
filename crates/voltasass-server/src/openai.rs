use crate::json::{parse, quote, Json};
use crate::{http, scheduler::Metrics};
use std::{
    cell::Cell,
    error::Error,
    io,
    sync::{mpsc::SyncSender, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use voltasass_engine::{
    chat::{self, ChatMessage},
    generate::{generate_ngram_stream, GenerateOptions, GenerationEvent, TokenBytes},
    model::ModelType,
    tokenizer::Tokenizer,
    GenerateParams, Generation, QwenModel, Session, StopReason,
};

use voltasass_engine::structured::{
    JsonSchema, JsonSchemaConstraint, JsonValue, LogitConstraint, ParsedEvent, ParsedToolCall,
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
pub struct Completion {
    pub timeout_ms: Option<u64>,
    constraint: Option<JsonSchemaConstraint>,
    bias: std::collections::HashMap<usize, f32>,
    model: Option<String>,
    policy: GenerateParams,
    prompt: String,
    pub speculative: Option<bool>,
    chat: bool,
    stream: bool,
}
impl Completion {
    pub(crate) fn use_speculative(&self, default: bool) -> bool {
        self.speculative.unwrap_or(default) && self.constraint.is_none() && self.bias.is_empty()
    }
    fn generation_options<'a>(
        bias: &mut std::collections::HashMap<usize, f32>,
        constraint: Option<&'a JsonSchemaConstraint>,
    ) -> GenerateOptions<'a> {
        GenerateOptions {
            advanced: (!bias.is_empty()).then(|| voltasass_engine::sampling::SamplingParams {
                logit_bias: std::mem::take(bias),
                ..Default::default()
            }),
            constraint: constraint.map(|c| c as &dyn LogitConstraint),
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
            .bias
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
    pub fn parse(body: &str, chat: bool, kind: ModelType) -> Result<Self, &'static str> {
        let json = parse(body)?;
        let obj = json.object()?;
        let model = obj
            .get("model")
            .map(Json::text)
            .transpose()?
            .map(str::to_owned);
        let mut policy = GenerateParams::default();
        if let Some(j) = obj.get("max_tokens") {
            policy.max_tokens = j.number()?.parse().map_err(|_| "invalid max_tokens")?;
        }
        if policy.max_tokens == 0 {
            return Err("max_tokens must be positive");
        }
        if let Some(j) = obj.get("temperature") {
            policy.sampler.temperature = j.number()?.parse().map_err(|_| "invalid temperature")?;
        }
        if let Some(j) = obj.get("top_p") {
            policy.sampler.top_p = j.number()?.parse().map_err(|_| "invalid top_p")?;
        }
        if let Some(j) = obj.get("top_k") {
            policy.sampler.top_k = j.number()?.parse().map_err(|_| "invalid top_k")?;
        }
        policy.sampler.validate()?;
        match obj.get("stop") {
            None | Some(Json::Null) => {}
            Some(Json::String(s)) => policy.stop_sequences.push(s.clone()),
            Some(j) => {
                for s in j.array()? {
                    policy.stop_sequences.push(s.text()?.into())
                }
            }
        }
        if policy.stop_sequences.len() > 4 || policy.stop_sequences.iter().any(String::is_empty) {
            return Err("expected at most four nonempty stop sequences");
        }
        if let Some(n) = obj.get("n") {
            if n.number()? != "1" {
                return Err("only n=1 is supported");
            }
        }
        let stream = match obj.get("stream") {
            None => false,
            Some(Json::Bool(b)) => *b,
            _ => return Err("stream must be boolean"),
        };
        let speculative = match obj.get("speculative") {
            None => None,
            Some(Json::Bool(b)) => Some(*b),
            _ => return Err("speculative must be boolean"),
        };
        let prompt = if chat {
            let a = obj.get("messages").ok_or("missing messages")?.array()?;
            if a.is_empty() {
                return Err("messages is empty");
            }
            let mut messages = Vec::new();
            for m in a {
                let m = m.object()?;
                let role = m.get("role").ok_or("missing role")?.text()?;
                if !matches!(role, "developer" | "system" | "user" | "assistant" | "tool") {
                    return Err("invalid message role");
                }
                messages.push(ChatMessage {
                    role,
                    content: m.get("content").ok_or("missing content")?.text()?,
                });
            }
            match kind {
                ModelType::Llama => chat::llama3(&messages),
                ModelType::Qwen3 => chat::chatml(&messages, Some(false)),
                _ => chat::chatml(&messages, None),
            }
        } else {
            obj.get("prompt")
                .ok_or("missing prompt")?
                .text()?
                .to_string()
        };
        if prompt.is_empty() {
            return Err("empty prompt");
        }
        let constraint = obj
            .get("response_format")
            .map(response_format)
            .transpose()?
            .flatten();
        let mut bias = std::collections::HashMap::new();
        if let Some(v) = obj.get("logit_bias") {
            for (k, v) in v.object()? {
                let id = k.parse().map_err(|_| "invalid logit_bias token id")?;
                let value = v
                    .number()?
                    .parse::<f32>()
                    .map_err(|_| "invalid logit_bias value")?;
                if !(-100.0..=100.0).contains(&value) {
                    return Err("logit_bias must be between -100 and 100");
                }
                bias.insert(id, value);
            }
        }
        let timeout_ms = obj
            .get("timeout_ms")
            .map(|v| v.number()?.parse::<u64>().map_err(|_| "invalid timeout_ms"))
            .transpose()?;
        Ok(Self {
            timeout_ms,
            bias,
            constraint,
            model,
            speculative,
            policy,
            prompt,
            chat,
            stream,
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

fn parse_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    let JsonValue::Object(mut object) =
        voltasass_engine::structured::parse_json(payload.trim()).ok()?
    else {
        return None;
    };
    let JsonValue::String(name) = object.remove("name")? else {
        return None;
    };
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
    Some(ParsedToolCall {
        id,
        name,
        arguments_json,
    })
}

#[derive(Default)]
struct ChatOutput {
    content: String,
    reasoning: String,
    calls: Vec<String>,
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
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, Box<dyn Error>>;
}
impl CachedSession for Session<'_> {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, Box<dyn Error>> {
        self.generate_stream_with_options(ids, params, options, |event| match event {
            GenerationEvent::Content(s) => emit(s),
            _ => true,
        })
    }
}
pub enum Backend<'a> {
    Cached(&'a mut dyn CachedSession),
    Ngram(&'a mut QwenModel, usize),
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

fn generate_reply(
    job: &mut Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let ticket = &job.ticket;
    let conn = &mut job.conn;
    let q = &mut job.request;
    let received = job.received;
    let n = ids.len();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = timestamp.as_secs();
    q.policy.sampler.seed = (timestamp.as_nanos() as u64) ^ serial;
    let object = match (q.chat, q.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let prefix = if q.chat { "chatcmpl" } else { "cmpl" };
    let response = Response {
        metadata: format!(
            r#""id":"{prefix}-{created}-{serial}","object":"{object}","created":{created},"model":{}"#,
            quote(name)
        ),
    };
    if q.stream {
        http::begin_sse(conn)?;
        if q.chat {
            http::event(
                conn,
                &response.frame(r#""delta":{"role":"assistant","content":""}"#, "null", ""),
            )?;
        }
    }
    let mut text = String::new();
    let start = Instant::now();
    tok.first.set(None);
    let mut parser = (q.chat && q.constraint.is_none()).then(ChatOutputParser::default);
    let mut output = ChatOutput::default();
    let mut first_visible = None;
    let mut wire = Vec::new();
    let mut deliver = |event: voltasass_engine::structured::ParsedEvent<'_>| {
        let choice = if q.chat {
            output.accept(event, q.stream)
        } else if let voltasass_engine::structured::ParsedEvent::Content(s) = event {
            if q.stream {
                Some(format!(r#""text":{}"#, quote(s)))
            } else {
                text.push_str(s);
                None
            }
        } else {
            None
        };
        choice.is_none_or(|choice| {
            http::event_buffered(
                &mut conn.socket,
                &response.frame(&choice, "null", ""),
                conn.http11,
                &mut wire,
            )
            .is_ok()
        })
    };
    let mut emit = |delta: &str| {
        first_visible.get_or_insert_with(Instant::now);
        if ticket.timed_out() {
            return false;
        }
        match &mut parser {
            Some(p) => p.push(delta, &mut deliver),
            None => deliver(voltasass_engine::structured::ParsedEvent::Content(delta)),
        }
    };
    let mut spec_stats = None;
    let generated = match backend {
        Backend::Cached(session) => session.stream(
            ids,
            &q.policy,
            Completion::generation_options(&mut q.bias, q.constraint.as_ref()),
            &mut emit,
        ),
        Backend::Ngram(model, k) => generate_ngram_stream(model, tok, ids, &q.policy, k, &mut emit)
            .map(|(generation, stats)| {
                spec_stats = Some(stats);
                generation
            }),
    };
    if generated
        .as_ref()
        .is_ok_and(|g| g.reason != StopReason::Cancelled)
        && !ticket.timed_out()
        && !parser.as_mut().is_none_or(|p| p.finish(&mut deliver))
    {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "client disconnected",
        ));
    }
    let end = Instant::now();
    let generated = match generated {
        Ok(g) => g,
        Err(e) => {
            eprintln!("inference: {e}");
            if q.stream {
                http::event(conn, &http::error_body("inference failed", "server_error"))?;
                return http::done(conn);
            }
            return http::error(conn, "500 Internal Server Error", "inference failed");
        }
    };
    let count =
        generated.tokens.len() + usize::from(matches!(generated.reason, StopReason::Eos(_)));
    let first = if q.constraint.is_some() || spec_stats.is_some() {
        first_visible
    } else {
        tok.first.get()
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
    if ticket.timed_out() {
        if q.stream {
            http::event(
                conn,
                &http::error_body("inference deadline expired", "timeout"),
            )?;
            return http::done(conn);
        }
        return http::error(conn, "408 Request Timeout", "inference deadline expired");
    }
    let finish = match generated.reason {
        StopReason::Cancelled => {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ))
        }
        _ if output.num_calls > 0 => "\"tool_calls\"",
        StopReason::MaxTokens => "\"length\"",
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
    let extra = format!(
        r#","usage":{{"prompt_tokens":{n},"prompt_tokens_details":{{"cached_tokens":{cached}}},"completion_tokens":{count},"total_tokens":{}}},"timings":{{"ttft_ms":{},"prefill_tok_s":{},"decode_tok_s":{},"prefix_cached_tokens":{cached}{spec}}}"#,
        n + count,
        ttft * 1000.,
        rate(generated.prefilled, (first - start).as_secs_f64()),
        rate(count.saturating_sub(1), (end - first).as_secs_f64())
    );
    if q.stream {
        let choice = if q.chat {
            r#""delta":{}"#
        } else {
            r#""text":"""#
        };
        http::event(conn, &response.frame(choice, finish, &extra))?;
        http::done(conn)
    } else {
        let text = quote(&text);
        let choice = if q.chat {
            output.message()
        } else {
            format!(r#""text":{text}"#)
        };
        http::json(conn, "200 OK", &response.frame(&choice, finish, &extra), "")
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
            let options = Completion::generation_options(&mut q.bias, q.constraint.as_ref());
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
}
