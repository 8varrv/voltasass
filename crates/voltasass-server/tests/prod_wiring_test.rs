use std::{
    error::Error,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        mpsc::{sync_channel, Receiver},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};
use voltasass_engine::{
    generate::{
        GenerateOptions, Generation, GenerationDecoder, GenerationEvent, StopReason, TokenBytes,
    },
    load_model_with_rotary_dim,
    model::ModelType,
    tokenizer::Tokenizer,
    vlm::{
        write_dummy_mmproj_gguf, RgbImage, VisionEncoderConfig, VisionEncoderWeights,
        VisionMlpKind, VisionNormKind, VisionPosEmbedKind,
    },
    DecodeOptions, GenerateParams, KvFormat, QwenConfig,
};
use voltasass_runtime::CudaDriver;
use voltasass_server::{
    app::{parse_args, Routes},
    chat::ChatTemplate,
    json::{parse, Json},
    openai::{generate_cached_with_vocab, CachedSession, Job, MeteredTokenizer, VisionRuntime},
    prod_middleware::{AuthConfig, CorsConfig, ShutdownController},
    scheduler::{run_backend, Metrics, ModelBackend},
    vlm_api::encode_base64,
};

struct FixedVocab(&'static [&'static [u8]]);

impl TokenBytes for FixedVocab {
    fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>> {
        self.0
            .get(id)
            .copied()
            .ok_or_else(|| "unknown token id".into())
    }
}

struct MockStepSession {
    vocab: &'static [&'static [u8]],
    eos_id: usize,
    steps: Vec<Vec<f32>>,
}

impl CachedSession for MockStepSession {
    fn stream(
        &mut self,
        ids: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Generation, Box<dyn Error>> {
        let tok = FixedVocab(self.vocab);
        let mut decoder =
            GenerationDecoder::new(&tok, self.vocab.len(), &[self.eos_id], ids, params, options)?;
        let mut tokens = Vec::new();
        let mut reason = StopReason::MaxTokens;
        for step_logits in &self.steps {
            if tokens.len() >= params.max_tokens {
                reason = StopReason::MaxTokens;
                break;
            }
            let mut buf = step_logits.clone();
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

fn send_http(routes: &Routes, raw_request: &str) -> (String, String) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let req_bytes = raw_request.as_bytes().to_vec();

    let client = thread::spawn(move || {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream.write_all(&req_bytes).unwrap();
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        let mut headers = String::new();
        while !headers.ends_with("\r\n\r\n") {
            let n = reader.read_line(&mut headers).unwrap();
            assert!(n > 0, "unexpected EOF reading headers: {headers}");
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
            .any(|h| h.eq_ignore_ascii_case("Transfer-Encoding: chunked"))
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
    routes.serve(socket).unwrap();
    client.join().unwrap()
}

fn spawn_mock_worker(
    jobs: Receiver<Job>,
    vocab: &'static [&'static [u8]],
    eos_id: usize,
    steps: Vec<Vec<f32>>,
    captured_prompts: Arc<Mutex<Vec<(String, usize)>>>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let tok = FixedVocab(vocab);
        for (serial, mut job) in jobs.into_iter().enumerate() {
            captured_prompts
                .lock()
                .unwrap()
                .push((job.request.prompt.clone(), job.request.visual_embeddings.len()));
            let mut session = MockStepSession {
                vocab,
                eos_id,
                steps: steps.clone(),
            };
            let res = generate_cached_with_vocab(
                &mut job.conn,
                &mut job.request,
                &mut session,
                &[0, 1],
                &tok,
                "test-model",
                serial as u64,
            );
            let _ = job.done.send(res);
        }
    })
}

fn field<'a>(obj: &'a Json, key: &str) -> &'a Json {
    &obj.object().unwrap()[key]
}

#[test]
fn cli_args_parse_api_key_cors_and_mmproj() {
    let args = parse_args(
        [
            "--model",
            "models/Qwen3-0.6B",
            "--api-key",
            "sk-prod-123",
            "--cors-origin",
            "https://app.example.com,https://admin.example.com",
            "--mmproj",
            "models/mmproj-f16.gguf",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap()
    .unwrap();
    assert_eq!(args.api_key.as_deref(), Some("sk-prod-123"));
    assert_eq!(
        args.cors_origins,
        vec![
            "https://app.example.com".to_owned(),
            "https://admin.example.com".to_owned()
        ]
    );
    assert_eq!(args.mmproj, Some(PathBuf::from("models/mmproj-f16.gguf")));

    let auth = args.build_auth_config();
    assert!(auth
        .check("/v1/models", &[("Authorization", "Bearer sk-prod-123")])
        .is_allowed());
    assert!(!auth.check("/v1/models", &[]).is_allowed());

    let cors = args.build_cors_config();
    assert!(cors.is_origin_allowed("https://app.example.com"));
    assert!(!cors.is_origin_allowed("https://evil.example.com"));
}

#[test]
fn auth_cors_and_shutdown_http_routing() {
    let (queue, _jobs) = sync_channel(4);
    let metrics = Arc::new(Mutex::new(Metrics::default()));
    let shutdown = ShutdownController::new();
    let routes = Routes {
        health: r#"{"status":"ok"}"#.into(),
        models: r#"{"object":"list","data":[{"id":"test-model"}]}"#.into(),
        kind: ModelType::Qwen3,
        queue,
        metrics,
        auth: AuthConfig::with_key("secret-key-42"),
        cors: CorsConfig::allow_list(["https://app.example.com"]),
        shutdown: shutdown.clone(),
        chat_template: None,
        vision: None,
    };

    // 1. /health is auth-exempt -> 200 OK
    let (h, b) = send_http(
        &routes,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert!(b.contains(r#""status":"ok""#), "{b}");

    // 2. Missing API key on /v1/models -> 401 Unauthorized
    let (h, b) = send_http(
        &routes,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 401 Unauthorized"), "{h}");
    assert!(h.contains("WWW-Authenticate: Bearer"), "{h}");
    assert!(b.contains("authentication_error"), "{b}");

    // 3. Wrong API key -> 401 Unauthorized
    let (h, _) = send_http(
        &routes,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 401 Unauthorized"), "{h}");

    // 4. Valid Bearer key + allowed Origin -> 200 OK with CORS headers
    let (h, b) = send_http(
        &routes,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key-42\r\nOrigin: https://app.example.com\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert!(
        h.contains("Access-Control-Allow-Origin: https://app.example.com"),
        "{h}"
    );
    assert!(h.contains("Vary: Origin"), "{h}");
    assert!(b.contains("test-model"), "{b}");

    // 5. Valid x-api-key header -> 200 OK
    let (h, _) = send_http(
        &routes,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-key-42\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");

    // 6. CORS OPTIONS preflight (allowed origin, no API key required) -> 204 No Content
    let (h, _) = send_http(
        &routes,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example.com\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 204 No Content"), "{h}");
    assert!(
        h.contains("Access-Control-Allow-Origin: https://app.example.com"),
        "{h}"
    );
    assert!(h.contains("Access-Control-Allow-Methods:"), "{h}");
    assert!(h.contains("Access-Control-Allow-Headers:"), "{h}");

    // 7. CORS OPTIONS preflight (disallowed origin) -> 403 Forbidden
    let (h, _) = send_http(
        &routes,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example.com\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 403 Forbidden"), "{h}");

    // 8. Graceful shutdown draining -> 503 Service Unavailable with Retry-After
    shutdown.begin_shutdown();
    let (h, b) = send_http(
        &routes,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key-42\r\nConnection: close\r\n\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 503 Service Unavailable"), "{h}");
    assert!(h.contains("Retry-After: 5"), "{h}");
    assert!(b.contains("server is shutting down"), "{b}");
}

#[test]
fn anthropic_messages_json_and_sse_http_routing() {
    static VOCAB: &[&[u8]] = &[b"Hello", b" Anthropic", b""];
    let steps = vec![
        vec![10.0, 1.0, -5.0],
        vec![-5.0, 10.0, -5.0],
        vec![-5.0, -5.0, 10.0],
    ];
    let (queue, jobs) = sync_channel(4);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let worker = spawn_mock_worker(jobs, VOCAB, 2, steps, captured.clone());

    let routes = Routes {
        health: r#"{"status":"ok"}"#.into(),
        models: r#"{"object":"list","data":[]}"#.into(),
        kind: ModelType::Qwen3,
        queue,
        metrics: Arc::new(Mutex::new(Metrics::default())),
        auth: AuthConfig::with_key("anth-key"),
        cors: CorsConfig::wildcard(),
        shutdown: ShutdownController::new(),
        chat_template: None,
        vision: None,
    };

    // Non-streaming POST /v1/messages
    let body = r#"{"model":"test-model","max_tokens":16,"system":"Be brief.","messages":[{"role":"user","content":"Hi"}]}"#;
    let req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: anth-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (h, resp_body) = send_http(&routes, &req);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{resp_body}");
    let json = parse(&resp_body).unwrap();
    assert_eq!(field(&json, "type").text().unwrap(), "message");
    assert_eq!(field(&json, "role").text().unwrap(), "assistant");
    assert_eq!(field(&json, "model").text().unwrap(), "test-model");
    assert_eq!(field(&json, "stop_reason").text().unwrap(), "end_turn");
    let content = field(&json, "content").array().unwrap();
    assert_eq!(field(&content[0], "type").text().unwrap(), "text");
    assert_eq!(
        field(&content[0], "text").text().unwrap(),
        "Hello Anthropic"
    );
    assert_eq!(
        field(field(&json, "usage"), "input_tokens").number().unwrap(),
        "2"
    );

    // Streaming POST /v1/messages (Anthropic SSE)
    let stream_body = r#"{"model":"test-model","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]}"#;
    let stream_req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: anth-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{stream_body}",
        stream_body.len()
    );
    let (h, sse_body) = send_http(&routes, &stream_req);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert!(h.contains("Content-Type: text/event-stream"), "{h}");
    for expected in [
        "event: message_start\n",
        "event: content_block_start\n",
        "event: content_block_delta\n",
        "\"text_delta\"",
        "\"Hello\"",
        "\" Anthropic\"",
        "event: content_block_stop\n",
        "event: message_delta\n",
        "\"end_turn\"",
        "event: message_stop\n",
    ] {
        assert!(sse_body.contains(expected), "missing {expected} in:\n{sse_body}");
    }

    drop(routes);
    worker.join().unwrap();
}

#[test]
fn vlm_multipart_and_mmproj_gpu_http_routing() {
    static VOCAB: &[&[u8]] = &[b"A red square", b""];
    let steps = vec![vec![10.0, -5.0], vec![-5.0, 10.0]];

    // Build a valid 4x4 uncompressed PNG encoded as data URI
    let img = RgbImage::from_raw_rgb(4, 4, vec![200u8; 4 * 4 * 3]).unwrap();
    let png_b64 = encode_base64(&img.to_uncompressed_png_bytes());
    let data_uri = format!("data:image/png;base64,{png_b64}");

    // 1. Without --mmproj: multipart text-only succeeds, image_url returns 400 Bad Request
    {
        let (queue, jobs) = sync_channel(4);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let worker = spawn_mock_worker(jobs, VOCAB, 1, steps.clone(), captured.clone());
        let routes = Routes {
            health: "{}".into(),
            models: "{}".into(),
            kind: ModelType::Qwen3,
            queue,
            metrics: Arc::new(Mutex::new(Metrics::default())),
            auth: AuthConfig::disabled(),
            cors: CorsConfig::wildcard(),
            shutdown: ShutdownController::new(),
            chat_template: None,
            vision: None,
        };

        let text_only = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Just text"}]}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text_only}",
            text_only.len()
        );
        let (h, b) = send_http(&routes, &req);
        assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{b}");

        let with_img = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"Describe"}},{{"type":"image_url","image_url":{{"url":"{data_uri}"}}}}]}}]}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{with_img}",
            with_img.len()
        );
        let (h, b) = send_http(&routes, &req);
        assert!(h.starts_with("HTTP/1.1 400 Bad Request"), "{h}\n{b}");
        assert!(b.contains("--mmproj"), "expected clear --mmproj error: {b}");

        drop(routes);
        worker.join().unwrap();
    }

    // 2. With --mmproj loaded on real V100 SM70 GPU via GpuVisionEncoder
    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let cfg = VisionEncoderConfig {
        patch_size: 4,
        spatial_merge_size: 2,
        hidden_size: 64,
        intermediate_size: 128,
        num_heads: 2,
        num_layers: 1,
        llm_hidden_size: 64,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::LayerNorm,
        mlp_kind: VisionMlpKind::Gelu,
        pos_embed: VisionPosEmbedKind::Learned2D,
    };
    // 8x8 image with patch_size=4 -> 2x2=4 patches, spatial_merge_size=2 -> 1 merged visual token
    let weights = VisionEncoderWeights::synthetic(cfg, 4, 12345);
    let mmproj_path = std::env::temp_dir().join(format!(
        "voltasass-test-mmproj-{}.gguf",
        std::process::id()
    ));
    write_dummy_mmproj_gguf(&mmproj_path, &weights, 8).unwrap();
    let vision = Arc::new(VisionRuntime::load_mmproj(&mmproj_path, device.ordinal).unwrap());
    let _ = std::fs::remove_file(&mmproj_path);

    let (queue, jobs) = sync_channel(4);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let worker = spawn_mock_worker(jobs, VOCAB, 1, steps, captured.clone());
    let routes = Routes {
        health: "{}".into(),
        models: "{}".into(),
        kind: ModelType::Qwen3,
        queue,
        metrics: Arc::new(Mutex::new(Metrics::default())),
        auth: AuthConfig::disabled(),
        cors: CorsConfig::wildcard(),
        shutdown: ShutdownController::new(),
        chat_template: None,
        vision: Some(vision),
    };

    let with_img = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"What is this? "}},{{"type":"image_url","image_url":{{"url":"{data_uri}"}}}}]}}]}}"#
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{with_img}",
        with_img.len()
    );
    let (h, b) = send_http(&routes, &req);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{b}");
    assert!(b.contains("A red square"), "{b}");

    let log = captured.lock().unwrap();
    assert_eq!(log.len(), 1);
    assert!(
        log[0]
            .0
            .contains("<|vision_start|><|image_pad|><|vision_end|>"),
        "expected expanded vision placeholders in prompt: {}",
        log[0].0
    );
    assert_eq!(log[0].1, 1, "expected 1 encoded visual embedding tensor");

    drop(routes);
    worker.join().unwrap();
}

fn write_minimal_gguf_with_chat_template(path: &std::path::Path, template: &str) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
    buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count = 2

    // KV 0: general.architecture = "qwen2"
    let k0 = b"general.architecture";
    buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    buf.extend_from_slice(k0);
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    let v0 = b"qwen2";
    buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    buf.extend_from_slice(v0);

    // KV 1: tokenizer.chat_template = template
    let k1 = b"tokenizer.chat_template";
    buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    buf.extend_from_slice(k1);
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    buf.extend_from_slice(&(template.len() as u64).to_le_bytes());
    buf.extend_from_slice(template.as_bytes());

    std::fs::write(path, buf).unwrap();
}

#[test]
fn jinja_chat_template_and_fallback_http_routing() {
    static VOCAB: &[&[u8]] = &[b"OK", b""];
    let steps = vec![vec![10.0, -5.0], vec![-5.0, 10.0]];

    // 1. Load tokenizer_config.json from temp dir and verify HTTP routing renders Jinja2
    let dir = std::env::temp_dir().join(format!("voltasass-jinja-dir-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tc = r#"{"bos_token":"<BOS>","chat_template":"{{ bos_token }}{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}{% if add_generation_prompt %}[assistant:]{% endif %}"}"#;
    std::fs::write(dir.join("tokenizer_config.json"), tc).unwrap();
    let tpl = ChatTemplate::load_from_model_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let (queue, jobs) = sync_channel(4);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let worker = spawn_mock_worker(jobs, VOCAB, 1, steps.clone(), captured.clone());
    let routes = Routes {
        health: "{}".into(),
        models: "{}".into(),
        kind: ModelType::Qwen3,
        queue,
        metrics: Arc::new(Mutex::new(Metrics::default())),
        auth: AuthConfig::disabled(),
        cors: CorsConfig::wildcard(),
        shutdown: ShutdownController::new(),
        chat_template: Some(tpl),
        vision: None,
    };

    let body = r#"{"messages":[{"role":"user","content":"ping"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (h, _) = send_http(&routes, &req);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert_eq!(captured.lock().unwrap()[0].0, "<BOS>[user:ping][assistant:]");
    drop(routes);
    worker.join().unwrap();

    // 2. Load tokenizer.chat_template from synthetic GGUF file
    let gguf_path =
        std::env::temp_dir().join(format!("voltasass-jinja-tpl-{}.gguf", std::process::id()));
    write_minimal_gguf_with_chat_template(
        &gguf_path,
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}",
    );
    let gguf_tpl = ChatTemplate::load_from_gguf(&gguf_path).unwrap();
    let _ = std::fs::remove_file(&gguf_path);
    assert!(gguf_tpl.template.contains("<{{ m.role }}>"));

    // 3. Broken Jinja2 template falls back cleanly to built-in ChatML
    let broken_tpl = ChatTemplate {
        template: "{% for m in messages %}{{ unclosed".into(),
        bos_token: String::new(),
        eos_token: String::new(),
    };
    let (queue, jobs) = sync_channel(4);
    let captured_fb = Arc::new(Mutex::new(Vec::new()));
    let worker = spawn_mock_worker(jobs, VOCAB, 1, steps, captured_fb.clone());
    let routes = Routes {
        health: "{}".into(),
        models: "{}".into(),
        kind: ModelType::Qwen3,
        queue,
        metrics: Arc::new(Mutex::new(Metrics::default())),
        auth: AuthConfig::disabled(),
        cors: CorsConfig::wildcard(),
        shutdown: ShutdownController::new(),
        chat_template: Some(broken_tpl),
        vision: None,
    };
    let (h, _) = send_http(&routes, &req);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert!(
        captured_fb.lock().unwrap()[0]
            .0
            .contains("<|im_start|>user\nping<|im_end|>"),
        "expected ChatML fallback: {}",
        captured_fb.lock().unwrap()[0].0
    );
    drop(routes);
    worker.join().unwrap();
}

#[test]
fn tool_constraint_grammar_and_regex_http_routing() {
    // 1. GBNF grammar constraint masks higher-logit invalid token "no" and forces "yes"
    {
        static VOCAB: &[&[u8]] = &[b"no", b"yes", b""];
        let steps = vec![
            vec![10.0, 2.0, -5.0], // "no" has highest logit, but grammar allows only "yes"
            vec![-5.0, -5.0, 10.0],
        ];
        let (queue, jobs) = sync_channel(4);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let worker = spawn_mock_worker(jobs, VOCAB, 2, steps, captured);
        let routes = Routes {
            health: "{}".into(),
            models: "{}".into(),
            kind: ModelType::Qwen3,
            queue,
            metrics: Arc::new(Mutex::new(Metrics::default())),
            auth: AuthConfig::disabled(),
            cors: CorsConfig::wildcard(),
            shutdown: ShutdownController::new(),
            chat_template: None,
            vision: None,
        };
        let body = r#"{"messages":[{"role":"user","content":"answer"}],"grammar":"root ::= \"yes\""}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (h, resp) = send_http(&routes, &req);
        assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{resp}");
        let j = parse(&resp).unwrap();
        let choice = &field(&j, "choices").array().unwrap()[0];
        assert_eq!(field(field(choice, "message"), "content").text().unwrap(), "yes");
        drop(routes);
        worker.join().unwrap();
    }

    // 2. Regex constraint masks non-digits "abc" and forces "42"
    {
        static VOCAB: &[&[u8]] = &[b"abc", b"42", b""];
        let steps = vec![
            vec![10.0, 2.0, -5.0], // "abc" has highest logit, regex "[0-9]+" forces "42"
            vec![-5.0, -5.0, 10.0],
        ];
        let (queue, jobs) = sync_channel(4);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let worker = spawn_mock_worker(jobs, VOCAB, 2, steps, captured);
        let routes = Routes {
            health: "{}".into(),
            models: "{}".into(),
            kind: ModelType::Qwen3,
            queue,
            metrics: Arc::new(Mutex::new(Metrics::default())),
            auth: AuthConfig::disabled(),
            cors: CorsConfig::wildcard(),
            shutdown: ShutdownController::new(),
            chat_template: None,
            vision: None,
        };
        let body = r#"{"messages":[{"role":"user","content":"number"}],"regex":"[0-9]+"}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (h, resp) = send_http(&routes, &req);
        assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{resp}");
        let j = parse(&resp).unwrap();
        let choice = &field(&j, "choices").array().unwrap()[0];
        assert_eq!(field(field(choice, "message"), "content").text().unwrap(), "42");
        drop(routes);
        worker.join().unwrap();
    }

    // 3. Tool Calling structured constraint (`tool_choice: "required"` and forced function)
    {
        static VOCAB: &[&[u8]] = &[
            b"plain text",
            br#"{"name":"other_fn","arguments":{}}"#,
            br#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#,
            b"",
        ];
        // Token 0 ("plain text") has highest logit, token 1 ("other_fn") second highest,
        // token 2 ("get_weather") third highest — ToolCallConstraint must mask tokens 0 & 1!
        let steps = vec![
            vec![20.0, 15.0, 5.0, -10.0],
            vec![-10.0, -10.0, -10.0, 10.0],
        ];
        let (queue, jobs) = sync_channel(4);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let worker = spawn_mock_worker(jobs, VOCAB, 3, steps, captured);
        let routes = Routes {
            health: "{}".into(),
            models: "{}".into(),
            kind: ModelType::Qwen3,
            queue,
            metrics: Arc::new(Mutex::new(Metrics::default())),
            auth: AuthConfig::disabled(),
            cors: CorsConfig::wildcard(),
            shutdown: ShutdownController::new(),
            chat_template: None,
            vision: None,
        };
        let tools = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}},{"type":"function","function":{"name":"other_fn","parameters":{"type":"object","properties":{}}}}]"#;
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Tokyo weather?"}}],"tools":{tools},"tool_choice":{{"type":"function","function":{{"name":"get_weather"}}}}}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (h, resp) = send_http(&routes, &req);
        assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{resp}");
        let j = parse(&resp).unwrap();
        let choice = &field(&j, "choices").array().unwrap()[0];
        assert_eq!(field(choice, "finish_reason").text().unwrap(), "tool_calls");
        let calls = field(field(choice, "message"), "tool_calls").array().unwrap();
        assert_eq!(calls.len(), 1);
        let func = field(&calls[0], "function");
        assert_eq!(field(func, "name").text().unwrap(), "get_weather");
        assert_eq!(
            field(func, "arguments").text().unwrap(),
            r#"{"city":"Tokyo"}"#
        );

        // Also test tool_choice: "required" (allows either valid tool, rejects plain text)
        let body_req = format!(
            r#"{{"messages":[{{"role":"user","content":"Call a tool"}}],"tools":{tools},"tool_choice":"required"}}"#
        );
        let req_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_req}",
            body_req.len()
        );
        let (h2, resp2) = send_http(&routes, &req_req);
        assert!(h2.starts_with("HTTP/1.1 200 OK"), "{h2}\n{resp2}");
        let j2 = parse(&resp2).unwrap();
        let choice2 = &field(&j2, "choices").array().unwrap()[0];
        assert_eq!(field(choice2, "finish_reason").text().unwrap(), "tool_calls");
        let calls2 = field(field(choice2, "message"), "tool_calls").array().unwrap();
        assert_eq!(
            field(field(&calls2[0], "function"), "name").text().unwrap(),
            "other_fn"
        );

        drop(routes);
        worker.join().unwrap();
    }
}

#[test]
fn vlm_server_scheduler_visual_embeddings_e2e_v100() {
    let model_dir = std::path::Path::new(r"D:\SASS\models\Qwen3-0.6B");
    if !model_dir.exists() {
        eprintln!("skipping V100 server VLM E2E: {} not found", model_dir.display());
        return;
    }

    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    let device_ordinal = device.ordinal;

    // Build synthetic mmproj targeting Qwen3-0.6B hidden_size=1024 (56x56 -> 4 merged tokens)
    let v_cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 128,
        intermediate_size: 256,
        num_heads: 4,
        num_layers: 2,
        llm_hidden_size: 1024,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::RmsNorm,
        mlp_kind: VisionMlpKind::SwiGlu,
        pos_embed: VisionPosEmbedKind::VisionRope2D {
            rope_theta: 10_000.0,
        },
    };
    let v_weights = VisionEncoderWeights::synthetic(v_cfg, 16, 20261209);
    let mmproj_path = std::env::temp_dir().join(format!(
        "voltasass-server-vlm-e2e-mmproj-{}.gguf",
        std::process::id()
    ));
    write_dummy_mmproj_gguf(&mmproj_path, &v_weights, 56).unwrap();
    let vision = Arc::new(VisionRuntime::load_mmproj(&mmproj_path, device_ordinal).unwrap());
    let _ = std::fs::remove_file(&mmproj_path);

    let capacity = 128usize;
    let (queue, jobs) = sync_channel(8);
    let metrics = Arc::new(Mutex::new(Metrics::default()));
    let worker_metrics = metrics.clone();
    let (ready_tx, ready_rx) = sync_channel(1);
    let model_dir_owned = model_dir.to_path_buf();
    let worker = thread::spawn(move || {
        let driver = CudaDriver::load().unwrap();
        let ctx = driver.retain_primary(device_ordinal).unwrap();
        let (cfg, rotary) =
            QwenConfig::from_json_with_rotary_dim(model_dir_owned.join("config.json"), capacity)
                .unwrap();
        let options = DecodeOptions {
            kv_format: KvFormat::Fp16,
            graph: false,
        };
        let primary =
            load_model_with_rotary_dim(&model_dir_owned, cfg, ctx, options, rotary).unwrap();
        let tok = Tokenizer::load(model_dir_owned.join("tokenizer.json")).unwrap();
        let _ = ready_tx.send(());
        let mut backend = ModelBackend::Dense {
            primary,
            others: Vec::new(),
            warm_tokens: None,
        };
        run_backend(
            &mut backend,
            MeteredTokenizer::new(tok),
            jobs,
            "Qwen3-0.6B",
            capacity,
            worker_metrics,
            false,
            4,
        )
        .unwrap();
    });
    ready_rx.recv().unwrap();

    let routes = Routes {
        health: "{}".into(),
        models: "{}".into(),
        kind: ModelType::Qwen3,
        queue,
        metrics,
        auth: AuthConfig::disabled(),
        cors: CorsConfig::wildcard(),
        shutdown: ShutdownController::new(),
        chat_template: None,
        vision: Some(vision),
    };

    // Two distinct images (bright red vs bright blue) encoded as data URIs
    let img_a = RgbImage::from_raw_rgb(16, 16, [250u8, 10, 10].repeat(16 * 16)).unwrap();
    let img_b = RgbImage::from_raw_rgb(16, 16, [10u8, 10, 250].repeat(16 * 16)).unwrap();
    let uri_a = format!(
        "data:image/png;base64,{}",
        encode_base64(&img_a.to_uncompressed_png_bytes())
    );
    let uri_b = format!(
        "data:image/png;base64,{}",
        encode_base64(&img_b.to_uncompressed_png_bytes())
    );

    let post_img = |uri: &str, stream: bool| {
        let body = format!(
            r#"{{"model":"Qwen3-0.6B","temperature":0,"max_tokens":4,"logprobs":true,"top_logprobs":3,"stream":{stream},"messages":[{{"role":"user","content":[{{"type":"text","text":"Describe the image:"}},{{"type":"image_url","image_url":{{"url":"{uri}"}}}}]}}]}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        send_http(&routes, &req)
    };

    let (h_a, b_a) = post_img(&uri_a, false);
    assert!(h_a.starts_with("HTTP/1.1 200 OK"), "{h_a}\n{b_a}");
    let (h_b, b_b) = post_img(&uri_b, false);
    assert!(h_b.starts_with("HTTP/1.1 200 OK"), "{h_b}\n{b_b}");

    let j_a = parse(&b_a).unwrap();
    let j_b = parse(&b_b).unwrap();
    let choice_a = &field(&j_a, "choices").array().unwrap()[0];
    let choice_b = &field(&j_b, "choices").array().unwrap()[0];
    let content_a = field(field(choice_a, "message"), "content").text().unwrap();
    let content_b = field(field(choice_b, "message"), "content").text().unwrap();
    let lp_a: f64 = field(&field(field(choice_a, "logprobs"), "content").array().unwrap()[0], "logprob")
        .number()
        .unwrap()
        .parse()
        .unwrap();
    let lp_b: f64 = field(&field(field(choice_b, "logprobs"), "content").array().unwrap()[0], "logprob")
        .number()
        .unwrap()
        .parse()
        .unwrap();
    assert!(lp_a.is_finite() && lp_b.is_finite(), "non-finite logprobs: {lp_a}, {lp_b}");
    assert!(
        content_a != content_b || (lp_a - lp_b).abs() > 1e-4,
        "expected distinct images to influence server VLM inference: content_a={content_a:?}, content_b={content_b:?}, lp_a={lp_a}, lp_b={lp_b}"
    );

    // Streaming multimodal request through the same scheduler path
    let (h_s, b_s) = post_img(&uri_a, true);
    assert!(h_s.starts_with("HTTP/1.1 200 OK"), "{h_s}\n{b_s}");
    assert!(h_s.contains("Content-Type: text/event-stream"), "{h_s}");
    assert!(b_s.contains("data: [DONE]"), "{b_s}");

    // Follow-up text-only request confirms Session prefix-cache path remains intact
    let text_body = r#"{"model":"Qwen3-0.6B","temperature":0,"max_tokens":4,"messages":[{"role":"user","content":"Hello"}]}"#;
    let text_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text_body}",
        text_body.len()
    );
    let (h_t, b_t) = send_http(&routes, &text_req);
    assert!(h_t.starts_with("HTTP/1.1 200 OK"), "{h_t}\n{b_t}");

    drop(routes);
    worker.join().unwrap();
}
