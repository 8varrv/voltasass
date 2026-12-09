//! Production server middleware (API-key auth, configurable CORS, graceful
//! shutdown with in-flight draining) and Anthropic `/v1/messages` <-> OpenAI
//! bidirectional request/response/SSE adapter.
//!
//! Zero external crate dependencies (standard library + `voltasass_engine::structured`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use voltasass_engine::structured::{parse_json, JsonValue};

// ============================================================================
// 1. Constant-Time API Key Authentication Middleware
// ============================================================================

/// Constant-time byte slice comparison to prevent timing side-channels.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff: u8 = (a.len() != b.len()) as u8;
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

/// Configuration for `Authorization: Bearer <key>` and `x-api-key: <key>` auth.
#[derive(Debug, Clone)]
pub struct AuthConfig {
    api_keys: Vec<String>,
    excluded_paths: Vec<String>,
}

impl AuthConfig {
    /// Creates an auth config with a single valid API key and `/health` excluded by default.
    pub fn with_key(key: impl Into<String>) -> Self {
        Self {
            api_keys: vec![key.into()],
            excluded_paths: vec!["/health".to_string()],
        }
    }

    /// Creates an auth config with multiple valid API keys and `/health` excluded by default.
    pub fn with_keys(keys: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            api_keys: keys.into_iter().map(Into::into).collect(),
            excluded_paths: vec!["/health".to_string()],
        }
    }

    /// Creates a disabled auth config (allows all requests).
    pub fn disabled() -> Self {
        Self {
            api_keys: Vec::new(),
            excluded_paths: vec!["/health".to_string()],
        }
    }

    /// Replaces the excluded path list (e.g. `["/health", "/metrics"]` or empty `[]`).
    pub fn with_excluded_paths(
        mut self,
        paths: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.excluded_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Adds a single path to the auth-exempt list.
    pub fn exclude_path(mut self, path: impl Into<String>) -> Self {
        self.excluded_paths.push(path.into());
        self
    }

    /// Checks whether a request with `(path, headers)` is authorized.
    pub fn check(&self, path: &str, headers: &[(&str, &str)]) -> AuthDecision {
        if self.api_keys.is_empty() {
            return AuthDecision::Allow;
        }
        let clean_path = path.split('?').next().unwrap_or(path);
        if self.excluded_paths.iter().any(|p| p == clean_path) {
            return AuthDecision::Allow;
        }

        let candidate = extract_api_key(headers);
        let Some(provided) = candidate else {
            return AuthDecision::unauthorized("missing API key");
        };

        // Evaluate against all keys without short-circuiting.
        let mut matched = false;
        for valid in &self.api_keys {
            matched |= constant_time_eq(provided.as_bytes(), valid.as_bytes());
        }
        if matched {
            AuthDecision::Allow
        } else {
            AuthDecision::unauthorized("invalid API key")
        }
    }
}

fn extract_api_key<'a>(headers: &[(&'a str, &'a str)]) -> Option<&'a str> {
    for &(name, value) in headers {
        if name.eq_ignore_ascii_case("authorization") {
            let trimmed = value.trim();
            if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                let token = trimmed[7..].trim();
                if !token.is_empty() {
                    return Some(token);
                }
            }
        } else if name.eq_ignore_ascii_case("x-api-key") {
            let token = value.trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    None
}

/// Result of an authentication check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthDecision {
    Allow,
    Unauthorized {
        status_code: u16,
        www_authenticate: &'static str,
        body: String,
    },
}

impl AuthDecision {
    fn unauthorized(msg: &str) -> Self {
        let mut err = BTreeMap::new();
        err.insert("message".to_string(), JsonValue::String(msg.to_string()));
        err.insert(
            "type".to_string(),
            JsonValue::String("authentication_error".to_string()),
        );
        let mut root = BTreeMap::new();
        root.insert("error".to_string(), JsonValue::Object(err));
        Self::Unauthorized {
            status_code: 401,
            www_authenticate: "Bearer",
            body: JsonValue::Object(root).to_json_string(),
        }
    }

    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow)
    }
}

// ============================================================================
// 2. Configurable CORS Header Builder & Preflight Handler
// ============================================================================

/// Allowed origin policy for CORS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowedOrigins {
    /// Wildcard `*`.
    Any,
    /// Explicit list of exact origin strings (e.g. `https://app.example.com`).
    List(Vec<String>),
}

/// Configurable CORS middleware policy.
#[derive(Debug, Clone)]
pub struct CorsConfig {
    pub origins: AllowedOrigins,
    pub allow_methods: Vec<String>,
    pub allow_headers: Vec<String>,
    pub expose_headers: Vec<String>,
    pub allow_credentials: bool,
    pub max_age_secs: Option<u32>,
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self {
            origins: AllowedOrigins::Any,
            allow_methods: vec![
                "GET".to_string(),
                "POST".to_string(),
                "OPTIONS".to_string(),
            ],
            allow_headers: vec![
                "Authorization".to_string(),
                "Content-Type".to_string(),
                "x-api-key".to_string(),
                "anthropic-version".to_string(),
            ],
            expose_headers: Vec::new(),
            allow_credentials: false,
            max_age_secs: Some(600),
        }
    }
}

/// HTTP response produced for an `OPTIONS` CORS preflight request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorsPreflightResponse {
    pub status_code: u16,
    pub status_line: &'static str,
    pub headers: Vec<(String, String)>,
}

impl CorsPreflightResponse {
    /// Formats a complete HTTP/1.1 preflight response wire payload.
    pub fn to_http_response(&self) -> String {
        let mut out = format!("HTTP/1.1 {}\r\n", self.status_line);
        for (k, v) in &self.headers {
            out.push_str(k);
            out.push_str(": ");
            out.push_str(v);
            out.push_str("\r\n");
        }
        out.push_str("Content-Length: 0\r\n\r\n");
        out
    }
}

impl CorsConfig {
    pub fn wildcard() -> Self {
        Self::default()
    }

    pub fn allow_list(origins: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            origins: AllowedOrigins::List(origins.into_iter().map(Into::into).collect()),
            ..Self::default()
        }
    }

    pub fn is_origin_allowed(&self, origin: &str) -> bool {
        match &self.origins {
            AllowedOrigins::Any => true,
            AllowedOrigins::List(list) => list.iter().any(|o| o == origin),
        }
    }

    /// Builds CORS headers for a standard request.
    pub fn response_headers(&self, origin: Option<&str>) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        match &self.origins {
            AllowedOrigins::Any => {
                if self.allow_credentials {
                    if let Some(o) = origin {
                        headers.push(("Access-Control-Allow-Origin".to_string(), o.to_string()));
                        headers.push(("Vary".to_string(), "Origin".to_string()));
                    }
                } else {
                    headers.push(("Access-Control-Allow-Origin".to_string(), "*".to_string()));
                }
            }
            AllowedOrigins::List(_) => {
                headers.push(("Vary".to_string(), "Origin".to_string()));
                if let Some(o) = origin {
                    if self.is_origin_allowed(o) {
                        headers.push(("Access-Control-Allow-Origin".to_string(), o.to_string()));
                    } else {
                        return headers;
                    }
                } else {
                    return headers;
                }
            }
        }
        if self.allow_credentials {
            headers.push((
                "Access-Control-Allow-Credentials".to_string(),
                "true".to_string(),
            ));
        }
        if !self.expose_headers.is_empty() {
            headers.push((
                "Access-Control-Expose-Headers".to_string(),
                self.expose_headers.join(", "),
            ));
        }
        headers
    }

    /// Formats `response_headers()` as a `\r\n`-terminated HTTP header block.
    pub fn response_headers_block(&self, origin: Option<&str>) -> String {
        let mut out = String::new();
        for (k, v) in self.response_headers(origin) {
            out.push_str(&k);
            out.push_str(": ");
            out.push_str(&v);
            out.push_str("\r\n");
        }
        out
    }

    /// Handles an `OPTIONS` preflight request.
    pub fn handle_preflight(&self, origin: Option<&str>) -> CorsPreflightResponse {
        let allowed = match (&self.origins, origin) {
            (AllowedOrigins::Any, _) => true,
            (AllowedOrigins::List(_), Some(o)) => self.is_origin_allowed(o),
            (AllowedOrigins::List(_), None) => false,
        };
        if !allowed {
            return CorsPreflightResponse {
                status_code: 403,
                status_line: "403 Forbidden",
                headers: vec![("Vary".to_string(), "Origin".to_string())],
            };
        }

        let mut headers = self.response_headers(origin);
        headers.push((
            "Access-Control-Allow-Methods".to_string(),
            self.allow_methods.join(", "),
        ));
        headers.push((
            "Access-Control-Allow-Headers".to_string(),
            self.allow_headers.join(", "),
        ));
        if let Some(age) = self.max_age_secs {
            headers.push(("Access-Control-Max-Age".to_string(), age.to_string()));
        }
        CorsPreflightResponse {
            status_code: 204,
            status_line: "204 No Content",
            headers,
        }
    }
}

// ============================================================================
// 3. Graceful Shutdown Controller (In-Flight Counter + 503 Draining + Condvar)
// ============================================================================

struct ShutdownInner {
    draining: AtomicBool,
    in_flight: AtomicUsize,
    drain_lock: Mutex<()>,
    drain_cv: Condvar,
}

/// Rejection returned when the server is draining and refuses new requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShutdownRejection {
    pub status_code: u16,
    pub retry_after_secs: u32,
    pub body: String,
}

impl ShutdownRejection {
    fn draining() -> Self {
        Self {
            status_code: 503,
            retry_after_secs: 5,
            body: r#"{"error":{"message":"server is shutting down","type":"server_error"}}"#
                .to_string(),
        }
    }
}

/// RAII guard tracking an active in-flight HTTP request.
pub struct InFlightGuard {
    inner: Arc<ShutdownInner>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let prev = self.inner.in_flight.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.inner.draining.load(Ordering::Acquire) {
            let _guard = self.inner.drain_lock.lock().unwrap();
            self.inner.drain_cv.notify_all();
        }
    }
}

/// Coordinates graceful shutdown: rejects new requests with HTTP 503 once
/// draining begins and notifies waiters when all in-flight requests finish.
#[derive(Clone)]
pub struct ShutdownController {
    inner: Arc<ShutdownInner>,
}

impl Default for ShutdownController {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownController {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ShutdownInner {
                draining: AtomicBool::new(false),
                in_flight: AtomicUsize::new(0),
                drain_lock: Mutex::new(()),
                drain_cv: Condvar::new(),
            }),
        }
    }

    /// Acquires an in-flight slot or rejects with 503 if shutdown has started.
    pub fn try_acquire(&self) -> Result<InFlightGuard, ShutdownRejection> {
        if self.inner.draining.load(Ordering::Acquire) {
            return Err(ShutdownRejection::draining());
        }
        self.inner.in_flight.fetch_add(1, Ordering::AcqRel);
        // Re-check after incrementing to close the race window with `begin_shutdown`.
        if self.inner.draining.load(Ordering::Acquire) {
            let prev = self.inner.in_flight.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                let _g = self.inner.drain_lock.lock().unwrap();
                self.inner.drain_cv.notify_all();
            }
            return Err(ShutdownRejection::draining());
        }
        Ok(InFlightGuard {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Transitions the controller into draining mode.
    pub fn begin_shutdown(&self) {
        self.inner.draining.store(true, Ordering::Release);
        if self.inner.in_flight.load(Ordering::Acquire) == 0 {
            let _g = self.inner.drain_lock.lock().unwrap();
            self.inner.drain_cv.notify_all();
        }
    }

    pub fn is_draining(&self) -> bool {
        self.inner.draining.load(Ordering::Acquire)
    }

    pub fn in_flight(&self) -> usize {
        self.inner.in_flight.load(Ordering::Acquire)
    }

    /// Waits until all in-flight requests complete or `timeout` elapses.
    /// Returns `true` if cleanly drained, `false` if timed out.
    pub fn wait_for_drain(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.drain_lock.lock().unwrap();
        while self.inner.in_flight.load(Ordering::Acquire) > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let rem = deadline - now;
            let (g, wait_res) = self.inner.drain_cv.wait_timeout(guard, rem).unwrap();
            guard = g;
            if wait_res.timed_out() && self.inner.in_flight.load(Ordering::Acquire) > 0 {
                return false;
            }
        }
        true
    }
}

// ============================================================================
// 4. Anthropic `/v1/messages` <-> OpenAI Bidirectional Adapter (JSON + SSE)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    InvalidJson(String),
    InvalidField(String),
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(m) => write!(f, "invalid JSON: {m}"),
            Self::InvalidField(m) => write!(f, "invalid field: {m}"),
        }
    }
}

impl std::error::Error for AdapterError {}

// --- Internal OpenAI Representation ---

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiMessage {
    pub role: String,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<OpenAiToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiTool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: JsonValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenAiToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiChatRequest {
    pub model: String,
    pub messages: Vec<OpenAiMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub tools: Vec<OpenAiTool>,
    pub tool_choice: Option<OpenAiToolChoice>,
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenAiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiChatResponse {
    pub id: String,
    pub model: String,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<OpenAiToolCall>,
    pub finish_reason: String,
    pub stop_sequence: Option<String>,
    pub usage: OpenAiUsage,
}

/// Incremental OpenAI streaming chunk fed into `AnthropicSseTranslator`.
#[derive(Debug, Clone, PartialEq)]
pub enum OpenAiStreamDelta {
    /// Text token delta.
    Text(String),
    /// Reasoning/thinking token delta.
    Thinking(String),
    /// Tool call start (`index`, `id`, `name`).
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Tool call JSON arguments fragment.
    ToolCallArguments { index: usize, partial_json: String },
    /// Stream completion metadata.
    Finish {
        finish_reason: String,
        stop_sequence: Option<String>,
        output_tokens: u32,
    },
}

// --- Anthropic `/v1/messages` Representation ---

#[derive(Debug, Clone, PartialEq)]
pub enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: JsonValue,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Vec<AnthropicContentBlock>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicTool {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: JsonValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnthropicToolChoice {
    Auto,
    Any,
    None,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: u32,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop_sequences: Vec<String>,
    pub stream: bool,
    pub tools: Vec<AnthropicTool>,
    pub tool_choice: Option<AnthropicToolChoice>,
    pub thinking_enabled: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicResponse {
    pub id: String,
    pub model: String,
    pub role: String,
    pub content: Vec<AnthropicContentBlock>,
    pub stop_reason: String,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

impl AnthropicResponse {
    pub fn to_json_value(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("id".to_string(), JsonValue::String(self.id.clone()));
        obj.insert("type".to_string(), JsonValue::String("message".to_string()));
        obj.insert("role".to_string(), JsonValue::String(self.role.clone()));
        obj.insert("model".to_string(), JsonValue::String(self.model.clone()));
        obj.insert(
            "content".to_string(),
            JsonValue::Array(
                self.content
                    .iter()
                    .map(anthropic_block_to_json)
                    .collect(),
            ),
        );
        obj.insert(
            "stop_reason".to_string(),
            JsonValue::String(self.stop_reason.clone()),
        );
        obj.insert(
            "stop_sequence".to_string(),
            match &self.stop_sequence {
                Some(s) => JsonValue::String(s.clone()),
                None => JsonValue::Null,
            },
        );
        let mut usage = BTreeMap::new();
        usage.insert(
            "input_tokens".to_string(),
            JsonValue::Integer(self.usage.input_tokens as i64),
        );
        usage.insert(
            "output_tokens".to_string(),
            JsonValue::Integer(self.usage.output_tokens as i64),
        );
        obj.insert("usage".to_string(), JsonValue::Object(usage));
        JsonValue::Object(obj)
    }

    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }
}

fn anthropic_block_to_json(block: &AnthropicContentBlock) -> JsonValue {
    let mut map = BTreeMap::new();
    match block {
        AnthropicContentBlock::Text { text } => {
            map.insert("type".to_string(), JsonValue::String("text".to_string()));
            map.insert("text".to_string(), JsonValue::String(text.clone()));
        }
        AnthropicContentBlock::Thinking { thinking } => {
            map.insert(
                "type".to_string(),
                JsonValue::String("thinking".to_string()),
            );
            map.insert("thinking".to_string(), JsonValue::String(thinking.clone()));
        }
        AnthropicContentBlock::ToolUse { id, name, input } => {
            map.insert(
                "type".to_string(),
                JsonValue::String("tool_use".to_string()),
            );
            map.insert("id".to_string(), JsonValue::String(id.clone()));
            map.insert("name".to_string(), JsonValue::String(name.clone()));
            map.insert("input".to_string(), input.clone());
        }
        AnthropicContentBlock::ToolResult {
            tool_use_id,
            content,
        } => {
            map.insert(
                "type".to_string(),
                JsonValue::String("tool_result".to_string()),
            );
            map.insert(
                "tool_use_id".to_string(),
                JsonValue::String(tool_use_id.clone()),
            );
            map.insert("content".to_string(), JsonValue::String(content.clone()));
        }
    }
    JsonValue::Object(map)
}

/// Parses an Anthropic `/v1/messages` JSON request body.
pub fn parse_anthropic_request(json_str: &str) -> Result<AnthropicRequest, AdapterError> {
    let val = parse_json(json_str).map_err(AdapterError::InvalidJson)?;
    let JsonValue::Object(obj) = val else {
        return Err(AdapterError::InvalidField("request must be a JSON object".into()));
    };

    let model = match obj.get("model") {
        Some(JsonValue::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(AdapterError::InvalidField("missing or invalid 'model'".into())),
    };
    let max_tokens = match obj.get("max_tokens") {
        Some(JsonValue::Integer(n)) if *n > 0 => *n as u32,
        _ => {
            return Err(AdapterError::InvalidField(
                "missing or invalid 'max_tokens' (must be positive integer)".into(),
            ))
        }
    };
    let system = match obj.get("system") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Array(blocks)) => {
            let mut parts = Vec::new();
            for b in blocks {
                if let JsonValue::Object(bm) = b {
                    if let Some(JsonValue::String(t)) = bm.get("text") {
                        parts.push(t.clone());
                    }
                }
            }
            Some(parts.join("\n"))
        }
        _ => return Err(AdapterError::InvalidField("invalid 'system' field".into())),
    };

    let Some(JsonValue::Array(raw_msgs)) = obj.get("messages") else {
        return Err(AdapterError::InvalidField("missing 'messages' array".into()));
    };
    let mut messages = Vec::with_capacity(raw_msgs.len());
    for m in raw_msgs {
        let JsonValue::Object(mobj) = m else {
            return Err(AdapterError::InvalidField("message must be an object".into()));
        };
        let role = match mobj.get("role") {
            Some(JsonValue::String(r)) if r == "user" || r == "assistant" => r.clone(),
            _ => return Err(AdapterError::InvalidField("invalid message role".into())),
        };
        let content = match mobj.get("content") {
            Some(JsonValue::String(s)) => vec![AnthropicContentBlock::Text { text: s.clone() }],
            Some(JsonValue::Array(blocks)) => {
                let mut parsed = Vec::with_capacity(blocks.len());
                for b in blocks {
                    parsed.push(parse_anthropic_block(b)?);
                }
                parsed
            }
            _ => return Err(AdapterError::InvalidField("invalid message content".into())),
        };
        messages.push(AnthropicMessage { role, content });
    }

    let temperature = parse_opt_f64(obj.get("temperature"), "temperature")?;
    let top_p = parse_opt_f64(obj.get("top_p"), "top_p")?;
    let stream = match obj.get("stream") {
        None | Some(JsonValue::Null) => false,
        Some(JsonValue::Bool(b)) => *b,
        _ => return Err(AdapterError::InvalidField("'stream' must be boolean".into())),
    };

    let mut stop_sequences = Vec::new();
    if let Some(ss) = obj.get("stop_sequences") {
        let JsonValue::Array(arr) = ss else {
            return Err(AdapterError::InvalidField(
                "'stop_sequences' must be an array".into(),
            ));
        };
        for item in arr {
            let JsonValue::String(s) = item else {
                return Err(AdapterError::InvalidField(
                    "stop_sequences elements must be strings".into(),
                ));
            };
            stop_sequences.push(s.clone());
        }
    }

    let mut tools = Vec::new();
    if let Some(tval) = obj.get("tools") {
        let JsonValue::Array(arr) = tval else {
            return Err(AdapterError::InvalidField("'tools' must be an array".into()));
        };
        for t in arr {
            let JsonValue::Object(tobj) = t else {
                return Err(AdapterError::InvalidField("tool must be an object".into()));
            };
            let name = match tobj.get("name") {
                Some(JsonValue::String(s)) if !s.is_empty() => s.clone(),
                _ => return Err(AdapterError::InvalidField("tool missing 'name'".into())),
            };
            let description = match tobj.get("description") {
                Some(JsonValue::String(s)) => Some(s.clone()),
                None | Some(JsonValue::Null) => None,
                _ => return Err(AdapterError::InvalidField("invalid tool description".into())),
            };
            let input_schema = tobj
                .get("input_schema")
                .cloned()
                .ok_or_else(|| AdapterError::InvalidField("tool missing 'input_schema'".into()))?;
            tools.push(AnthropicTool {
                name,
                description,
                input_schema,
            });
        }
    }

    let tool_choice = match obj.get("tool_choice") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Object(tc)) => match tc.get("type") {
            Some(JsonValue::String(t)) if t == "auto" => Some(AnthropicToolChoice::Auto),
            Some(JsonValue::String(t)) if t == "any" => Some(AnthropicToolChoice::Any),
            Some(JsonValue::String(t)) if t == "none" => Some(AnthropicToolChoice::None),
            Some(JsonValue::String(t)) if t == "tool" => match tc.get("name") {
                Some(JsonValue::String(n)) if !n.is_empty() => {
                    Some(AnthropicToolChoice::Tool(n.clone()))
                }
                _ => {
                    return Err(AdapterError::InvalidField(
                        "tool_choice type 'tool' requires 'name'".into(),
                    ))
                }
            },
            _ => return Err(AdapterError::InvalidField("invalid tool_choice type".into())),
        },
        _ => return Err(AdapterError::InvalidField("invalid tool_choice".into())),
    };

    let thinking_enabled = match obj.get("thinking") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Object(th)) => match th.get("type") {
            Some(JsonValue::String(t)) if t == "enabled" => Some(true),
            Some(JsonValue::String(t)) if t == "disabled" => Some(false),
            _ => return Err(AdapterError::InvalidField("invalid thinking.type".into())),
        },
        _ => return Err(AdapterError::InvalidField("invalid thinking field".into())),
    };

    Ok(AnthropicRequest {
        model,
        system,
        messages,
        max_tokens,
        temperature,
        top_p,
        stop_sequences,
        stream,
        tools,
        tool_choice,
        thinking_enabled,
    })
}

fn parse_anthropic_block(v: &JsonValue) -> Result<AnthropicContentBlock, AdapterError> {
    let JsonValue::Object(obj) = v else {
        return Err(AdapterError::InvalidField(
            "content block must be an object".into(),
        ));
    };
    let Some(JsonValue::String(kind)) = obj.get("type") else {
        return Err(AdapterError::InvalidField("content block missing 'type'".into()));
    };
    match kind.as_str() {
        "text" => {
            let Some(JsonValue::String(text)) = obj.get("text") else {
                return Err(AdapterError::InvalidField("text block missing 'text'".into()));
            };
            Ok(AnthropicContentBlock::Text { text: text.clone() })
        }
        "thinking" => {
            let Some(JsonValue::String(thinking)) = obj.get("thinking") else {
                return Err(AdapterError::InvalidField(
                    "thinking block missing 'thinking'".into(),
                ));
            };
            Ok(AnthropicContentBlock::Thinking {
                thinking: thinking.clone(),
            })
        }
        "tool_use" => {
            let Some(JsonValue::String(id)) = obj.get("id") else {
                return Err(AdapterError::InvalidField("tool_use missing 'id'".into()));
            };
            let Some(JsonValue::String(name)) = obj.get("name") else {
                return Err(AdapterError::InvalidField("tool_use missing 'name'".into()));
            };
            let input = obj
                .get("input")
                .cloned()
                .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
            Ok(AnthropicContentBlock::ToolUse {
                id: id.clone(),
                name: name.clone(),
                input,
            })
        }
        "tool_result" => {
            let Some(JsonValue::String(tool_use_id)) = obj.get("tool_use_id") else {
                return Err(AdapterError::InvalidField(
                    "tool_result missing 'tool_use_id'".into(),
                ));
            };
            let content = match obj.get("content") {
                Some(JsonValue::String(s)) => s.clone(),
                Some(JsonValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|item| match item {
                        JsonValue::Object(m) => match m.get("text") {
                            Some(JsonValue::String(s)) => Some(s.as_str()),
                            _ => None,
                        },
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                None | Some(JsonValue::Null) => String::new(),
                Some(other) => other.to_json_string(),
            };
            Ok(AnthropicContentBlock::ToolResult {
                tool_use_id: tool_use_id.clone(),
                content,
            })
        }
        other => Err(AdapterError::InvalidField(format!(
            "unsupported content block type '{other}'"
        ))),
    }
}

fn parse_opt_f64(v: Option<&JsonValue>, field: &str) -> Result<Option<f64>, AdapterError> {
    match v {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Integer(n)) => Ok(Some(*n as f64)),
        Some(JsonValue::Number(f)) => Ok(Some(*f)),
        _ => Err(AdapterError::InvalidField(format!(
            "'{field}' must be numeric"
        ))),
    }
}

/// Converts an Anthropic `/v1/messages` request into the internal OpenAI representation.
pub fn anthropic_to_openai_request(req: &AnthropicRequest) -> OpenAiChatRequest {
    let mut messages = Vec::new();
    if let Some(sys) = &req.system {
        messages.push(OpenAiMessage {
            role: "system".to_string(),
            content: Some(sys.clone()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }

    for msg in &req.messages {
        let mut text_parts = Vec::new();
        let mut thinking_parts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut tool_results = Vec::new();

        for block in &msg.content {
            match block {
                AnthropicContentBlock::Text { text } => text_parts.push(text.clone()),
                AnthropicContentBlock::Thinking { thinking } => {
                    thinking_parts.push(thinking.clone())
                }
                AnthropicContentBlock::ToolUse { id, name, input } => {
                    tool_calls.push(OpenAiToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: input.to_json_string(),
                    });
                }
                AnthropicContentBlock::ToolResult {
                    tool_use_id,
                    content,
                } => {
                    tool_results.push((tool_use_id.clone(), content.clone()));
                }
            }
        }

        if !tool_results.is_empty() {
            for (call_id, content) in tool_results {
                messages.push(OpenAiMessage {
                    role: "tool".to_string(),
                    content: Some(content),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(call_id),
                });
            }
            if !text_parts.is_empty() {
                messages.push(OpenAiMessage {
                    role: msg.role.clone(),
                    content: Some(text_parts.join("\n")),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
        } else {
            let content = if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join("\n"))
            };
            let reasoning_content = if thinking_parts.is_empty() {
                None
            } else {
                Some(thinking_parts.join("\n"))
            };
            messages.push(OpenAiMessage {
                role: msg.role.clone(),
                content,
                reasoning_content,
                tool_calls,
                tool_call_id: None,
            });
        }
    }

    let tools = req
        .tools
        .iter()
        .map(|t| OpenAiTool {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: t.input_schema.clone(),
        })
        .collect();

    let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
        AnthropicToolChoice::Auto => OpenAiToolChoice::Auto,
        AnthropicToolChoice::Any => OpenAiToolChoice::Required,
        AnthropicToolChoice::None => OpenAiToolChoice::None,
        AnthropicToolChoice::Tool(n) => OpenAiToolChoice::Function(n.clone()),
    });

    OpenAiChatRequest {
        model: req.model.clone(),
        messages,
        max_tokens: Some(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        stop: req.stop_sequences.clone(),
        stream: req.stream,
        tools,
        tool_choice,
        enable_thinking: req.thinking_enabled,
    }
}

/// Converts an OpenAI chat request back into an Anthropic `/v1/messages` request.
pub fn openai_to_anthropic_request(req: &OpenAiChatRequest) -> AnthropicRequest {
    let mut system_parts = Vec::new();
    let mut messages = Vec::new();

    for m in &req.messages {
        if m.role == "system" || m.role == "developer" {
            if let Some(c) = &m.content {
                system_parts.push(c.clone());
            }
            continue;
        }
        if m.role == "tool" {
            let block = AnthropicContentBlock::ToolResult {
                tool_use_id: m.tool_call_id.clone().unwrap_or_default(),
                content: m.content.clone().unwrap_or_default(),
            };
            messages.push(AnthropicMessage {
                role: "user".to_string(),
                content: vec![block],
            });
            continue;
        }
        let mut blocks = Vec::new();
        if let Some(r) = &m.reasoning_content {
            if !r.is_empty() {
                blocks.push(AnthropicContentBlock::Thinking {
                    thinking: r.clone(),
                });
            }
        }
        if let Some(c) = &m.content {
            if !c.is_empty() {
                blocks.push(AnthropicContentBlock::Text { text: c.clone() });
            }
        }
        for tc in &m.tool_calls {
            let input = parse_json(&tc.arguments).unwrap_or(JsonValue::Object(BTreeMap::new()));
            blocks.push(AnthropicContentBlock::ToolUse {
                id: tc.id.clone(),
                name: tc.name.clone(),
                input,
            });
        }
        messages.push(AnthropicMessage {
            role: m.role.clone(),
            content: blocks,
        });
    }

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n"))
    };

    let tools = req
        .tools
        .iter()
        .map(|t| AnthropicTool {
            name: t.name.clone(),
            description: t.description.clone(),
            input_schema: t.parameters.clone(),
        })
        .collect();

    let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
        OpenAiToolChoice::Auto => AnthropicToolChoice::Auto,
        OpenAiToolChoice::Required => AnthropicToolChoice::Any,
        OpenAiToolChoice::None => AnthropicToolChoice::None,
        OpenAiToolChoice::Function(n) => AnthropicToolChoice::Tool(n.clone()),
    });

    AnthropicRequest {
        model: req.model.clone(),
        system,
        messages,
        max_tokens: req.max_tokens.unwrap_or(1024),
        temperature: req.temperature,
        top_p: req.top_p,
        stop_sequences: req.stop.clone(),
        stream: req.stream,
        tools,
        tool_choice,
        thinking_enabled: req.enable_thinking,
    }
}

/// Maps OpenAI `finish_reason` to Anthropic `stop_reason`.
pub fn map_openai_finish_to_anthropic(finish_reason: &str) -> String {
    match finish_reason {
        "stop" => "end_turn".to_string(),
        "length" => "max_tokens".to_string(),
        "tool_calls" => "tool_use".to_string(),
        "stop_sequence" => "stop_sequence".to_string(),
        other => other.to_string(),
    }
}

/// Maps Anthropic `stop_reason` to OpenAI `finish_reason`.
pub fn map_anthropic_stop_to_openai(stop_reason: &str) -> String {
    match stop_reason {
        "end_turn" => "stop".to_string(),
        "max_tokens" => "length".to_string(),
        "tool_use" => "tool_calls".to_string(),
        "stop_sequence" => "stop_sequence".to_string(),
        other => other.to_string(),
    }
}

/// Converts an OpenAI chat completion response into an Anthropic `/v1/messages` response.
pub fn openai_to_anthropic_response(resp: &OpenAiChatResponse) -> AnthropicResponse {
    let mut content = Vec::new();
    if let Some(thinking) = &resp.reasoning_content {
        if !thinking.is_empty() {
            content.push(AnthropicContentBlock::Thinking {
                thinking: thinking.clone(),
            });
        }
    }
    if let Some(text) = &resp.content {
        if !text.is_empty() {
            content.push(AnthropicContentBlock::Text { text: text.clone() });
        }
    }
    for tc in &resp.tool_calls {
        let input = parse_json(&tc.arguments).unwrap_or(JsonValue::Object(BTreeMap::new()));
        content.push(AnthropicContentBlock::ToolUse {
            id: tc.id.clone(),
            name: tc.name.clone(),
            input,
        });
    }

    AnthropicResponse {
        id: resp.id.clone(),
        model: resp.model.clone(),
        role: "assistant".to_string(),
        content,
        stop_reason: map_openai_finish_to_anthropic(&resp.finish_reason),
        stop_sequence: resp.stop_sequence.clone(),
        usage: AnthropicUsage {
            input_tokens: resp.usage.prompt_tokens,
            output_tokens: resp.usage.completion_tokens,
        },
    }
}

/// Converts an Anthropic `/v1/messages` response back into the internal OpenAI response.
pub fn anthropic_to_openai_response(resp: &AnthropicResponse) -> OpenAiChatResponse {
    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    for block in &resp.content {
        match block {
            AnthropicContentBlock::Text { text } => text_parts.push(text.clone()),
            AnthropicContentBlock::Thinking { thinking } => thinking_parts.push(thinking.clone()),
            AnthropicContentBlock::ToolUse { id, name, input } => {
                tool_calls.push(OpenAiToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: input.to_json_string(),
                });
            }
            AnthropicContentBlock::ToolResult { .. } => {}
        }
    }

    OpenAiChatResponse {
        id: resp.id.clone(),
        model: resp.model.clone(),
        content: if text_parts.is_empty() {
            None
        } else {
            Some(text_parts.join("\n"))
        },
        reasoning_content: if thinking_parts.is_empty() {
            None
        } else {
            Some(thinking_parts.join("\n"))
        },
        tool_calls,
        finish_reason: map_anthropic_stop_to_openai(&resp.stop_reason),
        stop_sequence: resp.stop_sequence.clone(),
        usage: OpenAiUsage {
            prompt_tokens: resp.usage.input_tokens,
            completion_tokens: resp.usage.output_tokens,
        },
    }
}

// --- Anthropic SSE Streaming Event Translator ---

/// A single Anthropic SSE event frame (`event: <name>\ndata: <json>\n\n`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicSseEvent {
    pub event: String,
    pub data: JsonValue,
}

impl AnthropicSseEvent {
    pub fn to_wire_frame(&self) -> String {
        format!(
            "event: {}\ndata: {}\n\n",
            self.event,
            self.data.to_json_string()
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
    ToolUse(usize),
}

/// Stateful translator converting OpenAI streaming deltas into Anthropic SSE
/// events (`message_start`, `content_block_start`, `content_block_delta`,
/// `content_block_stop`, `message_delta`, `message_stop`).
pub struct AnthropicSseTranslator {
    message_id: String,
    model: String,
    input_tokens: u32,
    started: bool,
    finished: bool,
    next_block_index: usize,
    active_block: Option<(usize, ActiveBlockKind)>,
}

impl AnthropicSseTranslator {
    pub fn new(
        message_id: impl Into<String>,
        model: impl Into<String>,
        input_tokens: u32,
    ) -> Self {
        Self {
            message_id: message_id.into(),
            model: model.into(),
            input_tokens,
            started: false,
            finished: false,
            next_block_index: 0,
            active_block: None,
        }
    }

    fn ensure_started(&mut self, out: &mut Vec<AnthropicSseEvent>) {
        if self.started {
            return;
        }
        self.started = true;
        let mut usage = BTreeMap::new();
        usage.insert(
            "input_tokens".to_string(),
            JsonValue::Integer(self.input_tokens as i64),
        );
        usage.insert("output_tokens".to_string(), JsonValue::Integer(0));

        let mut msg = BTreeMap::new();
        msg.insert("id".to_string(), JsonValue::String(self.message_id.clone()));
        msg.insert("type".to_string(), JsonValue::String("message".to_string()));
        msg.insert("role".to_string(), JsonValue::String("assistant".to_string()));
        msg.insert("model".to_string(), JsonValue::String(self.model.clone()));
        msg.insert("content".to_string(), JsonValue::Array(Vec::new()));
        msg.insert("stop_reason".to_string(), JsonValue::Null);
        msg.insert("stop_sequence".to_string(), JsonValue::Null);
        msg.insert("usage".to_string(), JsonValue::Object(usage));

        let mut data = BTreeMap::new();
        data.insert(
            "type".to_string(),
            JsonValue::String("message_start".to_string()),
        );
        data.insert("message".to_string(), JsonValue::Object(msg));

        out.push(AnthropicSseEvent {
            event: "message_start".to_string(),
            data: JsonValue::Object(data),
        });
    }

    fn close_active_block(&mut self, out: &mut Vec<AnthropicSseEvent>) {
        if let Some((idx, _)) = self.active_block.take() {
            let mut data = BTreeMap::new();
            data.insert(
                "type".to_string(),
                JsonValue::String("content_block_stop".to_string()),
            );
            data.insert("index".to_string(), JsonValue::Integer(idx as i64));
            out.push(AnthropicSseEvent {
                event: "content_block_stop".to_string(),
                data: JsonValue::Object(data),
            });
        }
    }

    fn start_block(
        &mut self,
        kind: ActiveBlockKind,
        content_block: JsonValue,
        out: &mut Vec<AnthropicSseEvent>,
    ) -> usize {
        self.close_active_block(out);
        let idx = self.next_block_index;
        self.next_block_index += 1;
        self.active_block = Some((idx, kind));

        let mut data = BTreeMap::new();
        data.insert(
            "type".to_string(),
            JsonValue::String("content_block_start".to_string()),
        );
        data.insert("index".to_string(), JsonValue::Integer(idx as i64));
        data.insert("content_block".to_string(), content_block);
        out.push(AnthropicSseEvent {
            event: "content_block_start".to_string(),
            data: JsonValue::Object(data),
        });
        idx
    }

    /// Consumes an `OpenAiStreamDelta` and emits zero or more Anthropic SSE events.
    pub fn push(&mut self, delta: OpenAiStreamDelta) -> Vec<AnthropicSseEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.ensure_started(&mut out);

        match delta {
            OpenAiStreamDelta::Thinking(text) => {
                let idx = match self.active_block {
                    Some((i, ActiveBlockKind::Thinking)) => i,
                    _ => {
                        let mut cb = BTreeMap::new();
                        cb.insert(
                            "type".to_string(),
                            JsonValue::String("thinking".to_string()),
                        );
                        cb.insert("thinking".to_string(), JsonValue::String(String::new()));
                        self.start_block(ActiveBlockKind::Thinking, JsonValue::Object(cb), &mut out)
                    }
                };
                let mut d = BTreeMap::new();
                d.insert(
                    "type".to_string(),
                    JsonValue::String("thinking_delta".to_string()),
                );
                d.insert("thinking".to_string(), JsonValue::String(text));
                emit_block_delta(&mut out, idx, JsonValue::Object(d));
            }
            OpenAiStreamDelta::Text(text) => {
                let idx = match self.active_block {
                    Some((i, ActiveBlockKind::Text)) => i,
                    _ => {
                        let mut cb = BTreeMap::new();
                        cb.insert("type".to_string(), JsonValue::String("text".to_string()));
                        cb.insert("text".to_string(), JsonValue::String(String::new()));
                        self.start_block(ActiveBlockKind::Text, JsonValue::Object(cb), &mut out)
                    }
                };
                let mut d = BTreeMap::new();
                d.insert(
                    "type".to_string(),
                    JsonValue::String("text_delta".to_string()),
                );
                d.insert("text".to_string(), JsonValue::String(text));
                emit_block_delta(&mut out, idx, JsonValue::Object(d));
            }
            OpenAiStreamDelta::ToolCallStart { index, id, name } => {
                let mut cb = BTreeMap::new();
                cb.insert(
                    "type".to_string(),
                    JsonValue::String("tool_use".to_string()),
                );
                cb.insert("id".to_string(), JsonValue::String(id));
                cb.insert("name".to_string(), JsonValue::String(name));
                cb.insert("input".to_string(), JsonValue::Object(BTreeMap::new()));
                self.start_block(
                    ActiveBlockKind::ToolUse(index),
                    JsonValue::Object(cb),
                    &mut out,
                );
            }
            OpenAiStreamDelta::ToolCallArguments {
                index,
                partial_json,
            } => {
                if let Some((block_idx, ActiveBlockKind::ToolUse(tc_idx))) = self.active_block {
                    if tc_idx == index {
                        let mut d = BTreeMap::new();
                        d.insert(
                            "type".to_string(),
                            JsonValue::String("input_json_delta".to_string()),
                        );
                        d.insert(
                            "partial_json".to_string(),
                            JsonValue::String(partial_json),
                        );
                        emit_block_delta(&mut out, block_idx, JsonValue::Object(d));
                    }
                }
            }
            OpenAiStreamDelta::Finish {
                finish_reason,
                stop_sequence,
                output_tokens,
            } => {
                self.close_active_block(&mut out);

                let mut delta_obj = BTreeMap::new();
                delta_obj.insert(
                    "stop_reason".to_string(),
                    JsonValue::String(map_openai_finish_to_anthropic(&finish_reason)),
                );
                delta_obj.insert(
                    "stop_sequence".to_string(),
                    match stop_sequence {
                        Some(s) => JsonValue::String(s),
                        None => JsonValue::Null,
                    },
                );
                let mut usage = BTreeMap::new();
                usage.insert(
                    "output_tokens".to_string(),
                    JsonValue::Integer(output_tokens as i64),
                );

                let mut md = BTreeMap::new();
                md.insert(
                    "type".to_string(),
                    JsonValue::String("message_delta".to_string()),
                );
                md.insert("delta".to_string(), JsonValue::Object(delta_obj));
                md.insert("usage".to_string(), JsonValue::Object(usage));
                out.push(AnthropicSseEvent {
                    event: "message_delta".to_string(),
                    data: JsonValue::Object(md),
                });

                let mut ms = BTreeMap::new();
                ms.insert(
                    "type".to_string(),
                    JsonValue::String("message_stop".to_string()),
                );
                out.push(AnthropicSseEvent {
                    event: "message_stop".to_string(),
                    data: JsonValue::Object(ms),
                });
                self.finished = true;
            }
        }
        out
    }
}

fn emit_block_delta(out: &mut Vec<AnthropicSseEvent>, index: usize, delta: JsonValue) {
    let mut data = BTreeMap::new();
    data.insert(
        "type".to_string(),
        JsonValue::String("content_block_delta".to_string()),
    );
    data.insert("index".to_string(), JsonValue::Integer(index as i64));
    data.insert("delta".to_string(), delta);
    out.push(AnthropicSseEvent {
        event: "content_block_delta".to_string(),
        data: JsonValue::Object(data),
    });
}
