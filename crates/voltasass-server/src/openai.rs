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
    generate::TokenBytes,
    generate_speculative,
    model::ModelType,
    tokenizer::Tokenizer,
    GenerateParams, Generation, QwenModel, Session, SpeculativeMethod, StopReason,
};
use voltasass_server::json::{parse, quote, quote_into, Json};

pub struct Completion {
    model: Option<String>,
    policy: GenerateParams,
    prompt: String,
    pub speculative: Option<bool>,
    chat: bool,
    stream: bool,
}
impl Completion {
    pub fn encode(
        &self,
        name: &str,
        capacity: usize,
        tok: &MeteredTokenizer,
    ) -> Result<Vec<usize>, (&'static str, &'static str)> {
        if self.model.as_deref().is_some_and(|m| m != name) {
            return Err(("404 Not Found", "requested model is not loaded"));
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
        Ok(Self {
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
    chat: bool,
}
impl Response {
    fn frame(&self, choice: &str, finish: &str, extra: &str) -> String {
        format!(
            r#"{{{},"choices":[{{"index":0,{choice},"finish_reason":{finish}}}]{extra}}}"#,
            self.metadata
        )
    }
    fn delta(&self, out: &mut String, text: &str) {
        out.clear();
        out.push('{');
        out.push_str(&self.metadata);
        out.push_str(r#","choices":[{"index":0,"#);
        out.push_str(if self.chat {
            r#""delta":{"content":"#
        } else {
            r#""text":"#
        });
        quote_into(out, text);
        if self.chat {
            out.push('}');
        }
        out.push_str(r#","finish_reason":null}]}"#);
    }
}
pub struct Job {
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
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, Box<dyn Error>>;
}
impl CachedSession for Session<'_> {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation, Box<dyn Error>> {
        self.generate_stream(ids, params, emit)
    }
}
pub enum Backend<'a> {
    Cached(&'a mut dyn CachedSession),
    Ngram(&'a mut QwenModel, usize),
}
pub fn generate(
    job: Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let Job {
        mut conn,
        request: mut q,
        received,
        ..
    } = job;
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
        chat: q.chat,
        metadata: format!(
            r#""id":"{prefix}-{created}-{serial}","object":"{object}","created":{created},"model":{}"#,
            quote(name)
        ),
    };
    if q.stream {
        http::begin_sse(&mut conn)?;
        if q.chat {
            http::event(
                &mut conn,
                &response.frame(r#""delta":{"role":"assistant","content":""}"#, "null", ""),
            )?;
        }
    }
    let mut text = String::new();
    let start = Instant::now();
    tok.first.set(None);
    let mut json = String::new();
    let mut wire = Vec::new();
    let mut emit = |delta: &str| {
        if q.stream {
            response.delta(&mut json, delta);
            http::event_buffered(&mut conn.socket, &json, conn.http11, &mut wire).is_ok()
        } else {
            text.push_str(delta);
            true
        }
    };
    let mut spec_stats = None;
    let generated = match backend {
        Backend::Cached(session) => session.stream(ids, &q.policy, &mut emit),
        Backend::Ngram(model, k) => (|| -> Result<Generation, Box<dyn Error>> {
            let out = generate_speculative(
                model,
                None,
                ids,
                q.policy.max_tokens,
                SpeculativeMethod::Ngram {
                    min_n: 1,
                    max_n: 4,
                    draft_tokens: k,
                },
                q.policy.sampler,
            )?;
            tok.first.set(Some(start + out.ttft));
            spec_stats = Some(out.stats);
            // The engine returns verified IDs in one batch. Apply HTTP stop and EOS
            // rules to the raw bytes, including stops that cross a token boundary.
            let mut bytes = Vec::new();
            let mut tokens = Vec::new();
            let mut reason = StopReason::MaxTokens;
            let max_stop = q
                .policy
                .stop_sequences
                .iter()
                .map(String::len)
                .max()
                .unwrap_or(1);
            for id in out.tokens {
                if model.config().eos_token_ids.contains(&id) {
                    reason = StopReason::Eos(id);
                    break;
                }
                tokens.push(id);
                let from = bytes.len().saturating_sub(max_stop - 1);
                bytes.extend_from_slice(tok.tokenizer.token_bytes(id)?);
                if let Some(i) = q
                    .policy
                    .stop_sequences
                    .iter()
                    .filter_map(|s| {
                        bytes[from..]
                            .windows(s.len())
                            .position(|w| w == s.as_bytes())
                    })
                    .min()
                {
                    bytes.truncate(from + i);
                    reason = StopReason::StopSequence;
                    break;
                }
            }
            if !bytes.is_empty() && !emit(&String::from_utf8_lossy(&bytes)) {
                reason = StopReason::Cancelled;
            }
            Ok(Generation {
                tokens,
                reason,
                reused: 0,
                prefilled: n,
            })
        })(),
    };
    let end = Instant::now();
    let generated = match generated {
        Ok(g) => g,
        Err(e) => {
            eprintln!("inference: {e}");
            if q.stream {
                http::event(
                    &mut conn,
                    &http::error_body("inference failed", "server_error"),
                )?;
                return http::done(&mut conn);
            }
            return http::error(&mut conn, "500 Internal Server Error", "inference failed");
        }
    };
    let finish = match generated.reason {
        StopReason::MaxTokens => "\"length\"",
        StopReason::Cancelled => {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ))
        }
        _ => "\"stop\"",
    };
    let count =
        generated.tokens.len() + usize::from(matches!(generated.reason, StopReason::Eos(_)));
    let first = tok.first.get().unwrap_or(end);
    let ttft = (first - received).as_secs_f64();
    let rate = |tokens: usize, secs: f64| if secs > 0. { tokens as f64 / secs } else { 0. };
    let spec = if let Some(stats) = &spec_stats {
        format!(
            r#","spec_acceptance_rate":{},"avg_tokens_per_step":{}"#,
            stats.acceptance_rate, stats.avg_tokens_per_step
        )
    } else {
        String::new()
    };
    let cached = generated.reused;
    if spec_stats.is_none() {
        metrics
            .lock()
            .unwrap()
            .record(n, cached, (first - start).as_secs_f64());
    }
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
        http::event(&mut conn, &response.frame(choice, finish, &extra))?;
        http::done(&mut conn)
    } else {
        let text = quote(&text);
        let choice = if q.chat {
            format!(r#""message":{{"role":"assistant","content":{text}}}"#)
        } else {
            format!(r#""text":{text}"#)
        };
        http::json(
            &mut conn,
            "200 OK",
            &response.frame(&choice, finish, &extra),
            "",
        )
    }
}
