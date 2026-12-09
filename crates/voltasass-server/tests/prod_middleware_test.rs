#[path = "../src/prod_middleware.rs"]
mod prod_middleware;

use prod_middleware::{
    anthropic_to_openai_request, anthropic_to_openai_response, constant_time_eq,
    openai_to_anthropic_request, openai_to_anthropic_response, parse_anthropic_request,
    AnthropicContentBlock, AnthropicSseTranslator, AnthropicToolChoice, AuthConfig, AuthDecision,
    CorsConfig, OpenAiChatResponse, OpenAiStreamDelta, OpenAiToolCall, OpenAiToolChoice,
    OpenAiUsage, ShutdownController,
};
use std::thread;
use std::time::Duration;
use voltasass_engine::structured::{parse_json, JsonValue};

#[test]
fn auth_bearer_x_api_key_constant_time_and_health_exclusion() {
    assert!(constant_time_eq(b"sk-secret-123", b"sk-secret-123"));
    assert!(!constant_time_eq(b"sk-secret-123", b"sk-secret-124"));
    assert!(!constant_time_eq(b"sk-short", b"sk-longer-key"));

    let auth = AuthConfig::with_keys(["sk-prod-alpha", "sk-prod-beta"]);

    // `/health` is excluded by default even without credentials
    assert!(auth.check("/health", &[]).is_allowed());
    assert!(auth.check("/health?verbose=1", &[]).is_allowed());

    // Missing key on protected path -> 401
    let missing = auth.check("/v1/messages", &[]);
    assert!(matches!(
        missing,
        AuthDecision::Unauthorized {
            status_code: 401,
            www_authenticate: "Bearer",
            ..
        }
    ));

    // Bearer token succeeds (case-insensitive header and scheme)
    assert!(auth
        .check(
            "/v1/chat/completions",
            &[("authorization", "bearer sk-prod-alpha")]
        )
        .is_allowed());

    // x-api-key header succeeds
    assert!(auth
        .check("/v1/messages", &[("X-Api-Key", "sk-prod-beta")])
        .is_allowed());

    // Wrong key rejected
    assert!(!auth
        .check("/v1/messages", &[("x-api-key", "sk-wrong-key")])
        .is_allowed());

    // Removing /health exclusion requires auth on /health too, while exclude_path adds custom exemptions
    let strict_auth = AuthConfig::with_key("sk-only")
        .with_excluded_paths(Vec::<String>::new())
        .exclude_path("/readyz");
    assert!(!strict_auth.check("/health", &[]).is_allowed());
    assert!(strict_auth.check("/readyz", &[]).is_allowed());

    // Disabled auth allows everything
    assert!(AuthConfig::disabled().check("/v1/messages", &[]).is_allowed());
}

#[test]
fn cors_wildcard_allowlist_and_preflight_options() {
    // Wildcard mode
    let wildcard = CorsConfig::wildcard();
    let hdrs = wildcard.response_headers(Some("https://any.example"));
    assert!(hdrs.contains(&(
        "Access-Control-Allow-Origin".to_string(),
        "*".to_string()
    )));
    let pre = wildcard.handle_preflight(Some("https://any.example"));
    assert_eq!(pre.status_code, 204);
    let wire = pre.to_http_response();
    assert!(wire.starts_with("HTTP/1.1 204 No Content\r\n"));
    assert!(wire.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"));
    assert!(wire.contains("Access-Control-Allow-Headers:"));
    assert!(wire.contains("Access-Control-Max-Age: 600\r\n"));

    // Allowlist mode with credentials
    let mut allowlist = CorsConfig::allow_list(["https://console.voltasass.dev"]);
    allowlist.allow_credentials = true;
    allowlist.expose_headers = vec!["X-Request-Id".to_string()];

    let ok_block = allowlist.response_headers_block(Some("https://console.voltasass.dev"));
    assert!(ok_block.contains("Access-Control-Allow-Origin: https://console.voltasass.dev\r\n"));
    assert!(ok_block.contains("Access-Control-Allow-Credentials: true\r\n"));
    assert!(ok_block.contains("Access-Control-Expose-Headers: X-Request-Id\r\n"));
    assert!(ok_block.contains("Vary: Origin\r\n"));

    let ok_pre = allowlist.handle_preflight(Some("https://console.voltasass.dev"));
    assert_eq!(ok_pre.status_code, 204);

    let denied_block = allowlist.response_headers_block(Some("https://evil.example"));
    assert!(!denied_block.contains("Access-Control-Allow-Origin"));

    let denied_pre = allowlist.handle_preflight(Some("https://evil.example"));
    assert_eq!(denied_pre.status_code, 403);
}

#[test]
fn graceful_shutdown_tracks_inflight_rejects_503_and_drains() {
    let ctrl = ShutdownController::new();
    assert!(!ctrl.is_draining());
    assert_eq!(ctrl.in_flight(), 0);

    let g1 = ctrl.try_acquire().unwrap();
    let g2 = ctrl.try_acquire().unwrap();
    assert_eq!(ctrl.in_flight(), 2);

    // Begin shutdown -> new requests get 503 immediately
    ctrl.begin_shutdown();
    assert!(ctrl.is_draining());
    let rej = ctrl.try_acquire().err().expect("must reject during drain");
    assert_eq!(rej.status_code, 503);

    // Timeout while requests are still in flight
    assert!(!ctrl.wait_for_drain(Duration::from_millis(20)));

    // Background thread completes in-flight requests -> wait_for_drain wakes up and returns true
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        drop(g1);
        thread::sleep(Duration::from_millis(20));
        drop(g2);
    });

    assert!(ctrl.wait_for_drain(Duration::from_secs(2)));
    assert_eq!(ctrl.in_flight(), 0);
    handle.join().unwrap();
}

#[test]
fn anthropic_openai_request_and_response_bidirectional_conversion() {
    let raw_req = r#"{
      "model": "qwen3-8b",
      "max_tokens": 512,
      "temperature": 0.2,
      "top_p": 0.9,
      "stop_sequences": ["DONE"],
      "stream": true,
      "system": "You are a V100 systems engineer.",
      "thinking": { "type": "enabled", "budget_tokens": 256 },
      "tools": [
        {
          "name": "get_weather",
          "description": "Lookup weather",
          "input_schema": {
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
          }
        }
      ],
      "tool_choice": { "type": "any" },
      "messages": [
        { "role": "user", "content": "Check Shizuoka weather." },
        {
          "role": "assistant",
          "content": [
            { "type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": { "city": "Shizuoka" } }
          ]
        },
        {
          "role": "user",
          "content": [
            { "type": "tool_result", "tool_use_id": "toolu_01", "content": "{\"temp\":21}" }
          ]
        }
      ]
    }"#;

    let anth_req = parse_anthropic_request(raw_req).unwrap();
    let oai_req = anthropic_to_openai_request(&anth_req);

    assert_eq!(oai_req.model, "qwen3-8b");
    assert_eq!(oai_req.max_tokens, Some(512));
    assert_eq!(oai_req.stop, vec!["DONE"]);
    assert_eq!(oai_req.enable_thinking, Some(true));
    assert_eq!(oai_req.tool_choice, Some(OpenAiToolChoice::Required));
    assert_eq!(oai_req.tools.len(), 1);
    assert_eq!(oai_req.messages.len(), 4);
    assert_eq!(oai_req.messages[0].role, "system");
    assert_eq!(oai_req.messages[2].tool_calls.len(), 1);
    assert_eq!(oai_req.messages[3].role, "tool");
    assert_eq!(oai_req.messages[3].tool_call_id.as_deref(), Some("toolu_01"));

    // Round-trip back to Anthropic request
    let roundtrip_req = openai_to_anthropic_request(&oai_req);
    assert_eq!(roundtrip_req.system.as_deref(), Some("You are a V100 systems engineer."));
    assert_eq!(roundtrip_req.tool_choice, Some(AnthropicToolChoice::Any));
    assert_eq!(roundtrip_req.messages.len(), 3);

    // Response conversion OpenAI -> Anthropic -> OpenAI
    let oai_resp = OpenAiChatResponse {
        id: "msg_01abc".to_string(),
        model: "qwen3-8b".to_string(),
        content: Some("It is 21C in Shizuoka.".to_string()),
        reasoning_content: Some("Need to report the weather.".to_string()),
        tool_calls: vec![OpenAiToolCall {
            id: "toolu_02".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Shizuoka"}"#.to_string(),
        }],
        finish_reason: "tool_calls".to_string(),
        stop_sequence: None,
        usage: OpenAiUsage {
            prompt_tokens: 42,
            completion_tokens: 19,
        },
    };

    let anth_resp = openai_to_anthropic_response(&oai_resp);
    assert_eq!(anth_resp.stop_reason, "tool_use");
    assert_eq!(anth_resp.usage.input_tokens, 42);
    assert_eq!(anth_resp.usage.output_tokens, 19);
    assert_eq!(anth_resp.content.len(), 3);
    assert!(matches!(
        &anth_resp.content[0],
        AnthropicContentBlock::Thinking { .. }
    ));
    assert!(matches!(
        &anth_resp.content[1],
        AnthropicContentBlock::Text { .. }
    ));
    assert!(matches!(
        &anth_resp.content[2],
        AnthropicContentBlock::ToolUse { name, .. } if name == "get_weather"
    ));

    // Verify valid JSON serialization
    let parsed_json = parse_json(&anth_resp.to_json_string()).unwrap();
    let JsonValue::Object(map) = parsed_json else {
        panic!("expected JSON object");
    };
    assert_eq!(
        map.get("stop_reason"),
        Some(&JsonValue::String("tool_use".to_string()))
    );

    // Round-trip back to OpenAI response
    let back_oai = anthropic_to_openai_response(&anth_resp);
    assert_eq!(back_oai, oai_resp);
}

#[test]
fn anthropic_sse_translator_emits_full_event_lifecycle() {
    let mut tr = AnthropicSseTranslator::new("msg_stream_1", "qwen3-8b", 30);
    let mut events = Vec::new();

    events.extend(tr.push(OpenAiStreamDelta::Thinking("plan...".to_string())));
    events.extend(tr.push(OpenAiStreamDelta::Text("Hello ".to_string())));
    events.extend(tr.push(OpenAiStreamDelta::Text("V100!".to_string())));
    events.extend(tr.push(OpenAiStreamDelta::ToolCallStart {
        index: 0,
        id: "toolu_99".to_string(),
        name: "get_weather".to_string(),
    }));
    events.extend(tr.push(OpenAiStreamDelta::ToolCallArguments {
        index: 0,
        partial_json: r#"{"city":"#.to_string(),
    }));
    events.extend(tr.push(OpenAiStreamDelta::ToolCallArguments {
        index: 0,
        partial_json: r#""Shizuoka"}"#.to_string(),
    }));
    events.extend(tr.push(OpenAiStreamDelta::Finish {
        finish_reason: "tool_calls".to_string(),
        stop_sequence: None,
        output_tokens: 25,
    }));

    let names: Vec<&str> = events.iter().map(|e| e.event.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",  // index 0: thinking
            "content_block_delta",  // thinking_delta
            "content_block_stop",   // close thinking
            "content_block_start",  // index 1: text
            "content_block_delta",  // "Hello "
            "content_block_delta",  // "V100!"
            "content_block_stop",   // close text
            "content_block_start",  // index 2: tool_use
            "content_block_delta",  // input_json_delta part 1
            "content_block_delta",  // input_json_delta part 2
            "content_block_stop",   // close tool_use
            "message_delta",
            "message_stop",
        ]
    );

    // Every frame formats as valid SSE (`event: ...\ndata: <valid json>\n\n`)
    for ev in &events {
        let wire = ev.to_wire_frame();
        assert!(wire.starts_with(&format!("event: {}\ndata: ", ev.event)));
        assert!(wire.ends_with("\n\n"));
        let json_line = wire
            .lines()
            .nth(1)
            .unwrap()
            .strip_prefix("data: ")
            .unwrap();
        assert!(parse_json(json_line).is_ok());
    }

    // Verify message_delta carries mapped stop_reason & output_tokens
    let msg_delta = &events[events.len() - 2];
    let wire_delta = msg_delta.data.to_json_string();
    assert!(wire_delta.contains(r#""stop_reason":"tool_use""#));
    assert!(wire_delta.contains(r#""output_tokens":25"#));
}
