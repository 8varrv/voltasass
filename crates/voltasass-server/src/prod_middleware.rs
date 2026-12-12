//! Production server middleware (API-key auth, configurable CORS, graceful
//! shutdown with in-flight draining) and Anthropic `/v1/messages` <-> OpenAI
//! bidirectional request/response/SSE adapter.
//!
//! Zero external crate dependencies (standard library + `voltasass_engine::structured`).

mod anthropic;
mod auth;
mod cors;
mod shutdown;

pub use anthropic::{
    anthropic_to_openai_request, anthropic_to_openai_response, map_anthropic_stop_to_openai,
    map_openai_finish_to_anthropic, openai_to_anthropic_request, openai_to_anthropic_response,
    parse_anthropic_request, AdapterError, AnthropicContentBlock, AnthropicMessage,
    AnthropicRequest, AnthropicResponse, AnthropicSseEvent, AnthropicSseTranslator, AnthropicTool,
    AnthropicToolChoice, AnthropicUsage, OpenAiChatRequest, OpenAiChatResponse, OpenAiMessage,
    OpenAiStreamDelta, OpenAiTool, OpenAiToolCall, OpenAiToolChoice, OpenAiUsage,
};
pub use auth::{constant_time_eq, AuthConfig, AuthDecision};
pub use cors::{AllowedOrigins, CorsConfig, CorsPreflightResponse};
pub use shutdown::{InFlightGuard, ShutdownController, ShutdownRejection};
