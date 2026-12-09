use std::{
    error::Error,
    io::{BufRead, BufReader, Read},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    thread,
    time::Duration,
};
use voltasass_engine::{
    generate::{GenerateOptions, Generation, GenerationDecoder, GenerationEvent, StopReason, TokenBytes},
    model::ModelType,
    GenerateParams,
};
use voltasass_server::{
    app::{parse_args, ModelSource, SpecType},
    http,
    json::{parse, Json},
    openai::{generate_cached_with_vocab, CachedSession, Completion, StreamOptions},
    scheduler::{resolve_gguf_backend, GgufBackendKind},
};

struct TestVocab;

impl TokenBytes for TestVocab {
    fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>> {
        match id {
            0 => Ok(b"Hello"),
            1 => Ok(b" world"),
            2 => Ok(b"!"),
            3 => Ok(b""), // EOS
            _ => Err("unknown token id".into()),
        }
    }
}

struct MockLogitSession {
    steps: Vec<[f32; 4]>,
    captured_seed: Option<u64>,
    captured_min_p: Option<f32>,
}

impl MockLogitSession {
    fn new(steps: Vec<[f32; 4]>) -> Self {
        Self {
            steps,
            captured_seed: None,
            captured_min_p: None,
        }
    }
}

impl CachedSession for MockLogitSession {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Generation, Box<dyn Error>> {
        self.captured_seed = Some(params.sampler.seed);
        self.captured_min_p = options.advanced.as_ref().map(|a| a.min_p);
        let mut decoder = GenerationDecoder::new(&TestVocab, 4, &[3], ids, params, options)?;
        let mut tokens = Vec::new();
        let mut reason = StopReason::MaxTokens;
        for step_logits in &self.steps {
            if tokens.len() >= params.max_tokens {
                reason = StopReason::MaxTokens;
                break;
            }
            let mut buf = *step_logits;
            let (id, stop) = decoder.step(&mut buf, &mut *emit)?;
            if let Some(StopReason::Eos(e)) = stop {
                reason = StopReason::Eos(e);
                break;
            }
            tokens.push(id);
            if let Some(r) = stop {
                reason = r;
                break;
            }
        }
        if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
            if let Some(r) = decoder.finish(&mut *emit)? {
                reason = r;
            }
        }
        Ok(Generation {
            tokens,
            reason,
            reused: 0,
            prefilled: ids.len(),
        })
    }
}

fn run_mock_http(
    request_json: &str,
    chat: bool,
    session: &mut MockLogitSession,
) -> (String, String) {
    let mut req = Completion::parse(request_json, chat, ModelType::Qwen3).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let client_thread = thread::spawn(move || {
        let stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream);
        let mut headers = String::new();
        while !headers.ends_with("\r\n\r\n") {
            let n = reader.read_line(&mut headers).unwrap();
            assert!(n > 0, "unexpected EOF while reading headers");
        }
        let mut body = Vec::new();
        if let Some(len) = headers
            .lines()
            .find_map(|h| h.strip_prefix("Content-Length: "))
        {
            body.resize(len.parse().unwrap(), 0);
            reader.read_exact(&mut body).unwrap();
        } else if headers
            .lines()
            .any(|h| h == "Transfer-Encoding: chunked")
        {
            loop {
                let mut size_line = String::new();
                reader.read_line(&mut size_line).unwrap();
                let n = usize::from_str_radix(size_line.trim(), 16).unwrap();
                let start = body.len();
                body.resize(start + n, 0);
                reader.read_exact(&mut body[start..]).unwrap();
                let mut crlf = [0u8; 2];
                reader.read_exact(&mut crlf).unwrap();
                assert_eq!(&crlf, b"\r\n");
                if n == 0 {
                    break;
                }
            }
        } else {
            reader.read_to_end(&mut body).unwrap();
        }
        (headers, String::from_utf8(body).unwrap())
    });

    let (socket, _) = listener.accept().unwrap();
    let mut conn = http::Connection {
        socket,
        keep_alive: false,
        http11: true,
    };
    generate_cached_with_vocab(&mut conn, &mut req, session, &[0], &TestVocab, "test-model", 7)
        .unwrap();
    let _ = conn.socket.shutdown(std::net::Shutdown::Write);
    client_thread.join().unwrap()
}

fn field<'a>(obj: &'a Json, key: &str) -> &'a Json {
    &obj.object().unwrap()[key]
}

#[test]
fn parse_all_openai_advanced_parameters() {
    let body = r#"{
        "model": "qwen-gguf",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "max_completion_tokens": 32,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "typical_p": 0.95,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 3,
        "xtc_threshold": 0.2,
        "xtc_probability": 0.5,
        "mirostat_mode": 2,
        "mirostat_tau": 4.5,
        "mirostat_eta": 0.15,
        "repetition_penalty": 1.15,
        "logprobs": true,
        "top_logprobs": 5,
        "seed": 123456789,
        "stream": true,
        "stream_options": {"include_usage": true}
    }"#;
    let q = Completion::parse(body, true, ModelType::Qwen3).unwrap();
    assert_eq!(q.policy.max_tokens, 32);
    assert!((q.policy.repetition_penalty - 1.15).abs() < 1e-6);
    assert_eq!(q.explicit_seed, Some(123456789));
    assert_eq!(q.policy.sampler.seed, 123456789);
    assert!((q.advanced.min_p - 0.05).abs() < 1e-6);
    assert!((q.advanced.typical_p - 0.95).abs() < 1e-6);
    assert!((q.advanced.dry_multiplier - 0.8).abs() < 1e-6);
    assert!((q.advanced.dry_base - 1.75).abs() < 1e-6);
    assert_eq!(q.advanced.dry_allowed_length, 3);
    assert!((q.advanced.xtc_threshold - 0.2).abs() < 1e-6);
    assert!((q.advanced.xtc_probability - 0.5).abs() < 1e-6);
    assert!(q.advanced.mirostat_v2);
    assert!((q.advanced.mirostat_tau - 4.5).abs() < 1e-6);
    assert!((q.advanced.mirostat_eta - 0.15).abs() < 1e-6);
    assert!(q.logprobs);
    assert_eq!(q.requested_top_logprobs, 5);
    assert_eq!(q.stream_options, Some(StreamOptions { include_usage: true }));
    assert!(q.has_advanced());
    assert!(!q.use_speculative(true));

    // Reject invalid parameter values cleanly.
    for bad in [
        r#"{"prompt":"x","min_p":1.5}"#,
        r#"{"prompt":"x","typical_p":-0.1}"#,
        r#"{"prompt":"x","dry_multiplier":-0.5}"#,
        r#"{"prompt":"x","dry_base":0.5}"#,
        r#"{"prompt":"x","xtc_threshold":1.2}"#,
        r#"{"prompt":"x","xtc_probability":-0.1}"#,
        r#"{"prompt":"x","mirostat_mode":1}"#,
        r#"{"prompt":"x","mirostat_tau":0}"#,
        r#"{"prompt":"x","mirostat_eta":0}"#,
        r#"{"prompt":"x","repetition_penalty":0.9}"#,
        r#"{"prompt":"x","top_logprobs":21}"#,
        r#"{"prompt":"x","logprobs":false,"top_logprobs":2}"#,
        r#"{"prompt":"x","max_completion_tokens":0}"#,
        r#"{"prompt":"x","stream":false,"stream_options":{"include_usage":true}}"#,
    ] {
        assert!(
            Completion::parse(bad, false, ModelType::Qwen3).is_err(),
            "expected error for {bad}"
        );
    }
}

#[test]
fn enable_thinking_request_toggle() {
    let default_req = r#"{"messages":[{"role":"user","content":"2+2?"}]}"#;
    let q_default = Completion::parse(default_req, true, ModelType::Qwen3).unwrap();
    assert!(
        q_default
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "default Qwen3 prompt should disable thinking: {}",
        q_default.prompt
    );

    let thinking_on =
        r#"{"messages":[{"role":"user","content":"2+2?"}],"enable_thinking":true}"#;
    let q_on = Completion::parse(thinking_on, true, ModelType::Qwen3).unwrap();
    assert_eq!(q_on.enable_thinking, Some(true));
    assert!(q_on.prompt.ends_with("<|im_start|>assistant\n"));
    assert!(!q_on.prompt.contains("<think>\n\n</think>"));

    let kwargs_on = r#"{"messages":[{"role":"user","content":"2+2?"}],"chat_template_kwargs":{"enable_thinking":true}}"#;
    let q_kwargs = Completion::parse(kwargs_on, true, ModelType::Qwen3).unwrap();
    assert_eq!(q_kwargs.enable_thinking, Some(true));
    assert!(q_kwargs.prompt.ends_with("<|im_start|>assistant\n"));

    let override_off = r#"{"messages":[{"role":"user","content":"2+2?"}],"chat_template_kwargs":{"enable_thinking":true},"enable_thinking":false}"#;
    let q_override = Completion::parse(override_off, true, ModelType::Qwen3).unwrap();
    assert_eq!(q_override.enable_thinking, Some(false));
    assert!(q_override
        .prompt
        .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

#[test]
fn tools_and_tool_choice_template_injection() {
    let tools = r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;

    // Auto injection with existing system prompt
    let req_auto = format!(
        r#"{{"messages":[{{"role":"system","content":"Be concise."}},{{"role":"user","content":"Tokyo weather?"}}],"tools":{tools},"tool_choice":"auto"}}"#
    );
    let q_auto = Completion::parse(&req_auto, true, ModelType::Qwen3).unwrap();
    assert!(q_auto.prompt.contains("<|im_start|>system\nBe concise."));
    assert!(q_auto.prompt.contains("<tools>\n"));
    assert!(q_auto.prompt.contains("\"name\":\"get_weather\""));
    assert!(q_auto.prompt.contains("<tool_call>"));

    // tool_choice = "none" suppresses injection
    let req_none = format!(
        r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":{tools},"tool_choice":"none"}}"#
    );
    let q_none = Completion::parse(&req_none, true, ModelType::Qwen3).unwrap();
    assert!(!q_none.prompt.contains("<tools>"));

    // tool_choice = "required" adds mandatory instruction and inserts system block
    let req_req = format!(
        r#"{{"messages":[{{"role":"user","content":"Tokyo?"}}],"tools":{tools},"tool_choice":"required"}}"#
    );
    let q_req = Completion::parse(&req_req, true, ModelType::Qwen3).unwrap();
    assert!(q_req.prompt.starts_with("<|im_start|>system\n# Tools"));
    assert!(q_req
        .prompt
        .contains("You must call at least one of the provided tools."));

    // Named function tool_choice
    let req_fn = format!(
        r#"{{"messages":[{{"role":"user","content":"Tokyo?"}}],"tools":{tools},"tool_choice":{{"type":"function","function":{{"name":"get_weather"}}}}}}"#
    );
    let q_fn = Completion::parse(&req_fn, true, ModelType::Qwen3).unwrap();
    assert!(q_fn
        .prompt
        .contains("You must call the function \"get_weather\"."));

    // Assistant message with null content (tool_calls turn) is accepted
    let req_null_assistant = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null},{"role":"tool","content":"{\"temp\":22}"}]}"#;
    assert!(Completion::parse(req_null_assistant, true, ModelType::Qwen3).is_ok());

    // Invalid tool_choice references unknown function
    let req_bad = format!(
        r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{tools},"tool_choice":{{"type":"function","function":{{"name":"missing_fn"}}}}}}"#
    );
    assert!(Completion::parse(&req_bad, true, ModelType::Qwen3).is_err());
}

#[test]
fn min_p_logprobs_seed_and_stream_options_e2e() {
    // Non-streaming chat with min_p, seed, logprobs + top_logprobs=2
    let mut session = MockLogitSession::new(vec![
        [10.0, 2.0, -5.0, -10.0], // picks token 0 ("Hello")
        [-5.0, 9.0, 1.0, -10.0],  // picks token 1 (" world")
        [-10.0, -10.0, -10.0, 10.0], // EOS (3)
    ]);
    let req = r#"{
        "messages": [{"role": "user", "content": "greet"}],
        "temperature": 0.5,
        "min_p": 0.1,
        "seed": 42,
        "logprobs": true,
        "top_logprobs": 2,
        "max_completion_tokens": 8,
        "stream": false
    }"#;
    let (_, body) = run_mock_http(req, true, &mut session);
    assert_eq!(session.captured_seed, Some(42));
    assert_eq!(session.captured_min_p, Some(0.1));
    let json = parse(&body).unwrap();
    let choice = &field(&json, "choices").array().unwrap()[0];
    assert_eq!(
        field(field(choice, "message"), "content").text().unwrap(),
        "Hello world"
    );
    let lp_content = field(field(choice, "logprobs"), "content").array().unwrap();
    assert!(lp_content.len() >= 2, "expected token logprobs: {body}");
    assert_eq!(field(&lp_content[0], "token").text().unwrap(), "Hello");
    assert_eq!(
        field(&lp_content[0], "top_logprobs").array().unwrap().len(),
        2
    );

    // Streaming with stream_options.include_usage = true + logprobs
    let mut stream_session = MockLogitSession::new(vec![
        [10.0, 1.0, -5.0, -10.0],
        [-10.0, -10.0, -10.0, 10.0],
    ]);
    let stream_req = r#"{
        "messages": [{"role": "user", "content": "greet"}],
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 1,
        "stream": true,
        "stream_options": {"include_usage": true}
    }"#;
    let (headers, sse) = run_mock_http(stream_req, true, &mut stream_session);
    assert!(headers.contains("Content-Type: text/event-stream"));
    let body_events = sse.strip_suffix("data: [DONE]\n\n").unwrap();
    let frames: Vec<Json> = body_events
        .split_terminator("\n\n")
        .map(|f| parse(f.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert!(
        frames.iter().any(|f| {
            f.object()
                .unwrap()
                .get("choices")
                .and_then(|c| c.array().ok())
                .and_then(|a| a.first())
                .and_then(|c| c.object().ok())
                .and_then(|c| c.get("logprobs"))
                .is_some()
        }),
        "expected streaming logprobs frame: {sse}"
    );
    let last = frames.last().unwrap();
    assert!(field(last, "choices").array().unwrap().is_empty());
    assert!(last.object().unwrap().contains_key("usage"));

    // Streaming with stream_options.include_usage = false omits usage completely
    let mut no_usage_session = MockLogitSession::new(vec![
        [10.0, 1.0, -5.0, -10.0],
        [-10.0, -10.0, -10.0, 10.0],
    ]);
    let no_usage_req = r#"{
        "messages": [{"role": "user", "content": "greet"}],
        "stream": true,
        "stream_options": {"include_usage": false}
    }"#;
    let (_, sse_no_usage) = run_mock_http(no_usage_req, true, &mut no_usage_session);
    assert!(
        !sse_no_usage.contains("\"usage\""),
        "usage must be omitted when include_usage=false: {sse_no_usage}"
    );
}

#[test]
fn gguf_backend_dispatch_and_cli_args() {
    assert_eq!(
        resolve_gguf_backend(Some("qwen4exp")),
        GgufBackendKind::Qwen4
    );
    assert_eq!(GgufBackendKind::Qwen4.as_str(), "qwen4");
    assert_eq!(GgufBackendKind::Qwen4.default_capacity(), 2048);

    assert_eq!(
        resolve_gguf_backend(Some("qwen35")),
        GgufBackendKind::Hybrid
    );
    assert_eq!(resolve_gguf_backend(None), GgufBackendKind::Hybrid);
    assert_eq!(GgufBackendKind::Hybrid.as_str(), "hybrid");
    assert_eq!(GgufBackendKind::Hybrid.default_capacity(), 4096);

    let parsed = parse_args(
        [
            "--gguf",
            "models/Qwen4-35B-A3B-IQ4_XS.gguf",
            "--spec-type",
            "mtp",
            "--spec-draft-tokens",
            "3",
            "--graph",
            "--max-seq",
            "1024",
            "--port",
            "9090",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        parsed.source,
        ModelSource::GgufFile(PathBuf::from("models/Qwen4-35B-A3B-IQ4_XS.gguf"))
    );
    assert_eq!(parsed.spec_type, SpecType::Mtp);
    assert_eq!(parsed.draft_tokens, 3);
    assert!(parsed.options.graph);
    assert_eq!(parsed.max_seq, Some(1024));
    assert_eq!(parsed.port, 9090);

    // Reject specifying both --model and --gguf
    assert!(parse_args(
        ["--model", "models/Qwen3-0.6B", "--gguf", "models/foo.gguf"]
            .into_iter()
            .map(String::from)
    )
    .is_err());

    // Reject missing both --model and --gguf
    assert!(parse_args(std::iter::empty::<String>()).is_err());
}
