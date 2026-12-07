use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use voltasass_server::json::{parse, quote, Json};

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    status: &str,
) -> (String, String) {
    let mut socket = connect(addr);
    exchange(&mut socket, method, path, body, status)
}

fn connect(addr: SocketAddr) -> BufReader<TcpStream> {
    let socket = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    socket.set_nodelay(true).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    BufReader::new(socket)
}

fn exchange(
    socket: &mut BufReader<TcpStream>,
    method: &str,
    path: &str,
    body: &str,
    status: &str,
) -> (String, String) {
    let request = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    socket.get_mut().write_all(request.as_bytes()).unwrap();
    let mut headers = String::new();
    while !headers.ends_with("\r\n\r\n") {
        assert!(socket.read_line(&mut headers).unwrap() > 0);
    }
    assert_eq!(
        headers.lines().next().unwrap(),
        format!("HTTP/1.1 {status}"),
        "{headers}"
    );
    assert!(headers
        .lines()
        .any(|h| h == "Access-Control-Allow-Origin: *"));
    assert!(headers.lines().any(|h| h == "Connection: keep-alive"));
    let mut bytes = Vec::new();
    if let Some(n) = headers
        .lines()
        .find_map(|h| h.strip_prefix("Content-Length: "))
    {
        bytes.resize(n.parse().unwrap(), 0);
        socket.read_exact(&mut bytes).unwrap();
    } else {
        assert!(headers.lines().any(|h| h == "Transfer-Encoding: chunked"));
        loop {
            let mut size = String::new();
            socket.read_line(&mut size).unwrap();
            let n = usize::from_str_radix(size.trim_end(), 16).unwrap();
            let start = bytes.len();
            bytes.resize(start + n, 0);
            socket.read_exact(&mut bytes[start..]).unwrap();
            let mut end = [0; 2];
            socket.read_exact(&mut end).unwrap();
            assert_eq!(&end, b"\r\n");
            if n == 0 {
                break;
            }
        }
    }
    (headers, String::from_utf8(bytes).unwrap())
}

fn metric(obj: &Json, name: &str) -> f64 {
    field(obj, name).number().unwrap().parse().unwrap()
}

fn field<'a>(obj: &'a Json, name: &str) -> &'a Json {
    &obj.object().unwrap()[name]
}

fn tokens(obj: &Json, name: &str) -> usize {
    field(obj, name).number().unwrap().parse().unwrap()
}

fn start_server(dir: &Path, spec_type: &str, slots: &str) -> (Server, SocketAddr) {
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_voltasass-server"))
            .arg("--model")
            .arg(dir)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--kv-format",
                "fp16",
                "--graph",
                "--max-sessions",
                slots,
                "--spec-type",
                spec_type,
                "--spec-draft-tokens",
                "4",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(address) = line.strip_prefix("Listening on http://") {
                let _ = tx.send(address.parse::<SocketAddr>());
            }
        }
    });
    let addr = rx
        .recv_timeout(Duration::from_secs(240))
        .expect("server readiness")
        .unwrap();
    (server, addr)
}

#[test]
fn live_qwen3_on_v100() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-0.6B");
    if !dir.join("model.safetensors").is_file() {
        eprintln!(
            "Skipping live test because {} is absent",
            dir.join("model.safetensors").display()
        );
        return;
    }

    let (server, addr) = start_server(&dir, "none", "2");
    let (_, health) = request(addr, "GET", "/health", "", "200 OK");
    let health = parse(&health).unwrap();
    assert_eq!(
        field(&health, "device").text().unwrap(),
        "Tesla V100-PCIE-32GB"
    );
    assert_eq!(field(&health, "graph"), &Json::Bool(true));
    assert_eq!(field(&health, "kv_format").text().unwrap(), "fp16");
    let (_, models) = request(addr, "GET", "/v1/models", "", "200 OK");
    let models = parse(&models).unwrap();
    assert_eq!(field(&models, "object").text().unwrap(), "list");
    let model = &field(&models, "data").array().unwrap()[0];
    assert_eq!(field(model, "id").text().unwrap(), "Qwen3-0.6B");
    assert_eq!(field(model, "owned_by").text().unwrap(), "voltasass");

    let path = "/v1/chat/completions";
    let (_, reply) = request(
        addr,
        "POST",
        path,
        r#"{"model":"Qwen3-0.6B","messages":[{"role":"system","content":"Answer with only the name of the city."},{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":64,"stream":false}"#,
        "200 OK",
    );
    println!("{reply}");
    let chat = parse(&reply).unwrap();
    let choice = &field(&chat, "choices").array().unwrap()[0];
    let message = field(choice, "message");
    assert_eq!(field(message, "role").text().unwrap(), "assistant");
    assert!(
        field(message, "content").text().unwrap().contains("Paris"),
        "{reply}"
    );
    let usage = field(&chat, "usage");
    let prompt = tokens(usage, "prompt_tokens");
    let output = tokens(usage, "completion_tokens");
    assert!(prompt > 0 && output > 0);
    assert_eq!(tokens(usage, "total_tokens"), prompt + output);
    for metric in ["ttft_ms", "prefill_tok_s", "decode_tok_s"] {
        assert!(
            field(field(&chat, "timings"), metric)
                .number()
                .unwrap()
                .parse::<f64>()
                .unwrap()
                > 0.
        );
    }
    let history = format!(
        r#"{{"messages":[{{"role":"system","content":"Answer with only the name of the city."}},{{"role":"user","content":"What is the capital of France?"}},{{"role":"assistant","content":{}}},{{"role":"user","content":"And Italy?"}}],"temperature":0,"max_tokens":8}}"#,
        quote(field(message, "content").text().unwrap())
    );
    let (_, second_chat) = request(addr, "POST", path, &history, "200 OK");
    let second_chat = parse(&second_chat).unwrap();
    assert!(tokens(field(&second_chat, "timings"), "prefix_cached_tokens") > prompt / 2);
    let (headers, stream) = request(
        addr,
        "POST",
        path,
        r#"{"messages":[{"role":"user","content":"Count 1 to 3."}],"temperature":0,"max_tokens":32,"stream":true}"#,
        "200 OK",
    );
    assert!(headers
        .lines()
        .any(|h| h == "Content-Type: text/event-stream"));
    let events = stream.strip_suffix("data: [DONE]\n\n").unwrap();
    let mut fragments = 0;
    for frame in events.split_terminator("\n\n") {
        let chunk = parse(frame.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(
            field(&chunk, "object").text().unwrap(),
            "chat.completion.chunk"
        );
        let choice = &field(&chunk, "choices").array().unwrap()[0];
        if let Some(text) = field(choice, "delta").object().unwrap().get("content") {
            fragments += usize::from(!text.text().unwrap().is_empty());
        }
    }
    assert!(fragments > 1, "{stream}");
    println!("Received {fragments} nonempty chat deltas and [DONE]");

    let (_, text) = request(
        addr,
        "POST",
        "/v1/completions",
        r#"{"prompt":"Hello","max_tokens":2,"top_p":1,"top_k":1,"stop":["\n"]}"#,
        "200 OK",
    );
    let text = parse(&text).unwrap();
    assert_eq!(field(&text, "object").text().unwrap(), "text_completion");
    field(&field(&text, "choices").array().unwrap()[0], "text")
        .text()
        .unwrap();
    let (_, stream) = request(
        addr,
        "POST",
        "/v1/completions",
        r#"{"prompt":"Hello","max_tokens":2,"stream":true}"#,
        "200 OK",
    );
    assert!(stream.ends_with("data: [DONE]\n\n"));
    request(addr, "POST", path, "{}", "400 Bad Request");
    request(addr, "GET", "/missing", "", "404 Not Found");
    request(
        addr,
        "POST",
        "/v1/completions",
        r#"{"model":"missing","prompt":"Hello"}"#,
        "404 Not Found",
    );
    request(addr, "GET", path, "", "405 Method Not Allowed");
    let mut socket = connect(addr);
    exchange(&mut socket, "GET", "/health", "", "200 OK");
    let start = Instant::now();
    for _ in 0..30 {
        exchange(&mut socket, "GET", "/metrics", "", "200 OK");
    }
    println!(
        "Persistent GET /metrics mean RTT {:.3} ms (30 requests)",
        start.elapsed().as_secs_f64() * 1000. / 30.
    );
    let complete = "/v1/completions";
    let mut post =
        |body: &str| parse(&exchange(&mut socket, "POST", complete, body, "200 OK").1).unwrap();
    let prompt = format!(
        "Conversation transcript. {}\nUser: Say hello.\nAssistant:",
        "A previous reply is recorded here. ".repeat(320)
    );
    let turn = |prompt: &str| {
        format!(
            r#"{{"prompt":{},"max_tokens":8,"temperature":0}}"#,
            quote(prompt)
        )
    };
    let first = post(&turn(&prompt));
    let first_text = field(&field(&first, "choices").array().unwrap()[0], "text")
        .text()
        .unwrap();
    let usage = field(&first, "usage");
    let committed_prompt = tokens(usage, "prompt_tokens");
    let committed_output = tokens(usage, "completion_tokens").saturating_sub(1);
    let followup = turn(&format!(
        "{prompt}{first_text}\nUser: And goodbye?\nAssistant:"
    ));
    post(&turn("Independent conversation B"));
    let hit = post(&followup);
    let cached = tokens(
        field(field(&hit, "usage"), "prompt_tokens_details"),
        "cached_tokens",
    );
    assert_eq!(
        cached,
        tokens(field(&hit, "timings"), "prefix_cached_tokens")
    );
    assert!(cached >= committed_prompt + committed_output, "{hit:?}");
    post(&turn("Distinct prompt C"));
    post(&turn("Different prompt D"));
    let miss = post(&followup);
    assert_eq!(tokens(field(&miss, "timings"), "prefix_cached_tokens"), 0);
    assert_eq!(field(&miss, "choices"), field(&hit, "choices"));
    let warm_ms = metric(field(&hit, "timings"), "ttft_ms");
    let cold_ms = metric(field(&miss, "timings"), "ttft_ms");
    println!("Turn two: {cached} cached tokens, TTFT hit {warm_ms:.2} ms, identical cold request {cold_ms:.2} ms");
    assert!(warm_ms * 2. < cold_ms);
    let start = Instant::now();
    let spec = post(
        r#"{"prompt":"red blue red blue red blue red blue","temperature":0,"max_tokens":64,"speculative":true}"#,
    );
    let elapsed = start.elapsed();
    let timings = field(&spec, "timings");
    let acceptance = metric(timings, "spec_acceptance_rate");
    let avg = metric(timings, "avg_tokens_per_step");
    assert!((0.0..=1.0).contains(&acceptance) && avg >= 1.);
    println!("Speculative HTTP {:.2} tok/s ({} tokens), acceptance {acceptance:.4}, tokens/step {avg:.3}",
        tokens(field(&spec,"usage"),"completion_tokens") as f64 / elapsed.as_secs_f64(),tokens(field(&spec,"usage"),"completion_tokens"));
    let (_, events) = exchange(
        &mut socket,
        "POST",
        path,
        r#"{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":4,"stream":true,"speculative":true}"#,
        "200 OK",
    );
    assert!(events.contains("\"spec_acceptance_rate\"") && events.ends_with("data: [DONE]\n\n"));
    let (_, metrics) = exchange(&mut socket, "GET", "/metrics", "", "200 OK");
    let metrics = parse(&metrics).unwrap();
    assert!(tokens(&metrics, "saved_prefill_tokens") >= cached);
    assert!(metric(&metrics, "estimated_ttft_saved_ms") > 0.);
    assert!((0.0..=1.0).contains(&metric(&metrics, "prefix_cache_hit_rate")));
    drop(socket);
    drop(server);
    let (_server, addr) = start_server(&dir, "ngram", "1");
    let (_, cli_spec) = request(
        addr,
        "POST",
        complete,
        r#"{"prompt":"red blue red blue","max_tokens":4,"temperature":0}"#,
        "200 OK",
    );
    assert!(
        metric(
            field(&parse(&cli_spec).unwrap(), "timings"),
            "avg_tokens_per_step"
        ) >= 1.
    );
}
