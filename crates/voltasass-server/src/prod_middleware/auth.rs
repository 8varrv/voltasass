use std::collections::BTreeMap;
use voltasass_engine::structured::JsonValue;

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

