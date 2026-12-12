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

