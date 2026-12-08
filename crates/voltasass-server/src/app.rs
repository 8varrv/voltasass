//! OpenAI-compatible HTTP/1.1 inference server for VoltaSASS.
use crate::json::quote;
use crate::{http, openai, scheduler};
use openai::{Completion, Job, MeteredTokenizer};
use std::{
    error::Error,
    io::{self, BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        mpsc::{sync_channel, SyncSender, TrySendError},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use voltasass_engine::{
    load_model_with_options, model::ModelType, tokenizer::Tokenizer, vpack_cache, DecodeOptions,
    KvFormat, QwenConfig,
};
use voltasass_runtime::CudaDriver;

struct Routes {
    health: String,
    models: String,
    kind: ModelType,
    queue: SyncSender<Job>,
    metrics: Arc<Mutex<scheduler::Metrics>>,
}
impl Routes {
    fn serve(&self, socket: TcpStream) -> io::Result<()> {
        socket.set_read_timeout(Some(Duration::from_secs(15)))?;
        socket.set_write_timeout(Some(Duration::from_secs(15)))?;
        socket.set_nodelay(true)?;
        let mut reader = BufReader::new(socket.try_clone()?);
        let mut header = Vec::new();
        let mut conn = http::Connection {
            socket,
            keep_alive: false,
            http11: true,
        };
        loop {
            match reader.fill_buf() {
                Ok([]) => return Ok(()),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return Ok(())
                }
                Err(e) => return Err(e),
                _ => {}
            }
            let received = Instant::now();
            let req = match http::read_with_buffer(&mut reader, &mut header, &mut conn.socket) {
                Ok(req) => req,
                Err(e) => {
                    conn.keep_alive = false;
                    return http::error(&mut conn, "400 Bad Request", &e.to_string());
                }
            };
            conn.keep_alive = req.keep_alive;
            conn.http11 = req.http11;
            self.respond(&mut conn, req, received)?;
            if !conn.keep_alive {
                return conn.socket.shutdown(std::net::Shutdown::Write);
            }
        }
    }
    fn respond(
        &self,
        conn: &mut http::Connection,
        req: http::Request,
        received: Instant,
    ) -> io::Result<()> {
        let method = match req.path.as_str() {
            "/metrics" | "/health" | "/v1/models" => "GET",
            "/v1/completions" | "/v1/chat/completions" => "POST",
            _ => return http::error(conn, "404 Not Found", "unknown endpoint"),
        };
        if req.method == "OPTIONS" {
            return http::json(conn, "200 OK", "{}", "");
        }
        if req.method != method {
            return http::json(
                conn,
                "405 Method Not Allowed",
                &http::error_body("method not allowed", "invalid_request_error"),
                &format!("Allow: {method}, OPTIONS\r\n"),
            );
        }
        if req.path == "/metrics" {
            let metrics = self.metrics.lock().unwrap();
            let (body, mime) = if req.json_metrics {
                (metrics.json(), "application/json")
            } else {
                (
                    metrics.prometheus(),
                    "text/plain; version=0.0.4; charset=utf-8",
                )
            };
            drop(metrics);
            return http::reply(
                conn,
                "200 OK",
                &body,
                "Vary: Accept, Content-Type\r\n",
                mime,
            );
        }
        if method == "GET" {
            return http::json(
                conn,
                "200 OK",
                if req.path == "/health" {
                    &self.health
                } else {
                    &self.models
                },
                "",
            );
        }
        let request =
            match Completion::parse(&req.body, req.path == "/v1/chat/completions", self.kind) {
                Ok(q) => q,
                Err(e) => return http::error(conn, "400 Bad Request", e),
            };
        let (done, result) = sync_channel(1);
        let socket = conn.socket.try_clone()?;
        let ticket = scheduler::Ticket::new(self.metrics.clone(), received, request.timeout_ms);
        let id = ticket.id;
        let timeout = request.timeout_ms.map(Duration::from_millis);
        match self.queue.try_send(Job {
            ticket,
            conn: http::Connection {
                socket,
                keep_alive: conn.keep_alive,
                http11: conn.http11,
            },
            done,
            request,
            received,
        }) {
            Ok(()) => {
                if let Some(timeout) = timeout {
                    match result.recv_timeout(timeout.saturating_sub(received.elapsed())) {
                        Ok(done) => return done,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                            if self.metrics.lock().unwrap().expire_queued(id, received) =>
                        {
                            return http::error(
                                conn,
                                "408 Request Timeout",
                                "inference deadline expired",
                            );
                        }
                        Err(_) => {}
                    }
                }
                result
                    .recv()
                    .map_err(|_| io::Error::other("inference worker stopped"))?
            }
            Err(TrySendError::Full(mut j) | TrySendError::Disconnected(mut j)) => http::error(
                &mut j.conn,
                "503 Service Unavailable",
                "inference queue unavailable",
            ),
        }
    }
}
const USAGE:&str="voltasass-server --model DIR [--load-vpack DIR] [--host 127.0.0.1] [--port 8080] [--kv-format fp16|int8|fp32] [--warm-snapshot FILE] [--graph] [--max-seq 4096] [--max-sessions 1] [--spec-type none|ngram] [--spec-draft-tokens 4]";
pub fn run_server() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (mut dir, mut cache) = (None, None);
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut capacity = 4096usize;
    let mut max_sessions = 1usize;
    let mut warm_snapshot = None;
    let mut spec_enabled = false;
    let mut draft_tokens = 4usize;
    let mut options = DecodeOptions {
        kv_format: KvFormat::Fp16,
        ..Default::default()
    };
    while let Some(flag) = args.next() {
        let mut arg = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--model" => dir = Some(PathBuf::from(arg()?)),
            "--load-vpack" => cache = Some(PathBuf::from(arg()?)),
            "--host" => host = arg()?,
            "--port" => port = arg()?.parse()?,
            "--max-seq" => capacity = arg()?.parse()?,
            "--max-sessions" => max_sessions = arg()?.parse()?,
            "--spec-draft-tokens" => draft_tokens = arg()?.parse()?,
            "--spec-type" => {
                spec_enabled = match arg()?.as_str() {
                    "none" => false,
                    "ngram" => true,
                    _ => return Err(USAGE.into()),
                }
            }
            "--warm-snapshot" => warm_snapshot = Some(PathBuf::from(arg()?)),
            "--graph" => options.graph = true,
            "--kv-format" => {
                options.kv_format = match arg()?.as_str() {
                    "fp16" => KvFormat::Fp16,
                    "int8" => KvFormat::Int8,
                    "fp32" => KvFormat::Fp32,
                    _ => return Err(USAGE.into()),
                }
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(USAGE.into()),
        }
    }
    let dir = dir.ok_or(USAGE)?;
    if max_sessions == 0 || draft_tokens == 0 {
        return Err("max-sessions and spec-draft-tokens must be positive".into());
    }
    if capacity == 0 {
        return Err("max-seq must be positive".into());
    }
    let name = dir
        .canonicalize()
        .unwrap_or_else(|_| dir.clone())
        .file_name()
        .ok_or("missing model name")?
        .to_string_lossy()
        .into_owned();
    let driver = CudaDriver::load()?;
    let device = driver.find_sm70_device()?;
    let load_slot = || -> Result<_, Box<dyn Error>> {
        let ctx = driver.retain_primary(device.ordinal)?;
        Ok(if let Some(cache) = &cache {
            vpack_cache::load(cache, capacity, ctx, options)?
        } else {
            load_model_with_options(
                &dir,
                QwenConfig::from_json(dir.join("config.json"), capacity)?,
                ctx,
                options,
            )?
        })
    };
    let mut model = load_slot()?;
    let mut others = (1..max_sessions)
        .map(|_| load_slot())
        .collect::<Result<Vec<_>, _>>()?;
    let tok = if let Some(cache) = &cache {
        vpack_cache::load_tokenizer(cache)?
    } else {
        Tokenizer::load(dir.join("tokenizer.json"))?
    };
    let config = model.config();
    let layout = scheduler::SessionSnapshotLayout {
        num_layers: config.num_layers,
        num_kv_heads: config.layer.num_kv_heads,
        head_dim: config.layer.head_dim,
        context: capacity,
        vocab: config.vocab_size,
    };
    let warm_tokens = warm_snapshot
        .as_deref()
        .map(|p| layout.load(p).map(|s| s.committed_tokens))
        .transpose()?;
    let kind = config.model_type;
    let kv = match options.kv_format {
        KvFormat::Fp16 => "fp16",
        KvFormat::Fp32 => "fp32",
        KvFormat::Int8 => "int8",
    };
    let (queue, jobs) = sync_channel(32);
    let metrics = Arc::new(Mutex::new(scheduler::Metrics::default()));
    let routes = Arc::new(Routes {
        kind,
        queue,
        metrics: metrics.clone(),
        health: format!(
            r#"{{"status":"ok","device":{},"model":{},"kv_format":"{kv}","graph":{}}}"#,
            quote(&device.name),
            quote(&name),
            options.graph
        ),
        models: format!(
            r#"{{"object":"list","data":[{{"id":{},"object":"model","created":0,"owned_by":"voltasass"}}]}}"#,
            quote(&name)
        ),
    });
    let listener = TcpListener::bind((host.as_str(), port))?;
    for _ in 0..32 {
        let listener = listener.try_clone()?;
        let routes = routes.clone();
        thread::spawn(move || {
            for conn in listener.incoming() {
                match conn {
                    Ok(c) => {
                        if let Err(e) = routes.serve(c) {
                            eprintln!("connection: {e}")
                        }
                    }
                    Err(e) => {
                        eprintln!("accept: {e}");
                        break;
                    }
                }
            }
        });
    }
    println!("Listening on http://{}", listener.local_addr()?);
    io::stdout().flush()?;
    scheduler::run(
        &mut model,
        &mut others,
        MeteredTokenizer::new(tok),
        jobs,
        &name,
        capacity,
        metrics,
        spec_enabled,
        draft_tokens,
        warm_tokens,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    fn exchange(routes: &Routes, req: &str) -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        client.write_all(req.as_bytes()).unwrap();
        routes.serve(listener.accept().unwrap().0).unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        reply
    }
    #[test]
    fn get_metrics_tracks_queue_deadline_and_generation() {
        let (queue, _jobs) = sync_channel(2);
        let metrics = Arc::new(Mutex::new(scheduler::Metrics::default()));
        let routes = Routes {
            health: String::new(),
            models: String::new(),
            kind: ModelType::Qwen3,
            queue,
            metrics: metrics.clone(),
        };
        let body = r#"{"prompt":"test","timeout_ms":1}"#;
        let post=format!("POST /v1/completions HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len());
        assert!(exchange(&routes, &post).starts_with("HTTP/1.1 408"));
        let pending = scheduler::Ticket::new(metrics.clone(), Instant::now(), None);
        {
            let mut m = metrics.lock().unwrap();
            m.record(5, 3, 0.01);
            m.generation(5, 2, 0.01, 0.01);
        }
        let reply = exchange(
            &routes,
            "GET /metrics HTTP/1.1\r\nConnection: close\r\n\r\n",
        );
        for s in [
            "HTTP/1.1 200",
            "Content-Type: text/plain; version=0.0.4",
            "voltasass_requests_total 2\n",
            "voltasass_requests_waiting 1\n",
            "voltasass_requests_timed_out_total 1\n",
            "voltasass_prefix_cache_hits_total 1\n",
            "voltasass_tokens_generated_total 2\n",
            "voltasass_prompt_tokens_total 5\n",
            "voltasass_time_to_first_token_ms_count 1\n",
        ] {
            assert!(reply.contains(s), "{s}: {reply}");
        }
        drop(pending);
        let legacy = exchange(
            &routes,
            "GET /metrics HTTP/1.1\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n",
        );
        assert!(legacy.contains(r#""saved_prefill_tokens":3"#));
    }
}
