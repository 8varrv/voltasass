//! OpenAI-compatible HTTP/1.1 inference server for VoltaSASS.
mod http;
mod openai;
mod scheduler;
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
use voltasass_server::json::quote;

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
                return Ok(());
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
            let metrics = *self.metrics.lock().unwrap();
            let body = metrics.json();
            return http::json(conn, "200 OK", &body, "");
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
        match self.queue.try_send(Job {
            conn: http::Connection {
                socket: conn.socket.try_clone()?,
                keep_alive: conn.keep_alive,
                http11: conn.http11,
            },
            done,
            request,
            received,
        }) {
            Ok(()) => result
                .recv()
                .map_err(|_| io::Error::other("inference worker stopped"))?,
            Err(TrySendError::Full(mut j) | TrySendError::Disconnected(mut j)) => http::error(
                &mut j.conn,
                "503 Service Unavailable",
                "inference queue unavailable",
            ),
        }
    }
}
const USAGE:&str="voltasass-server --model DIR [--load-vpack DIR] [--host 127.0.0.1] [--port 8080] [--kv-format fp16|int8|fp32] [--graph] [--max-seq 4096] [--max-sessions 1] [--spec-type none|ngram] [--spec-draft-tokens 4]";
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (mut dir, mut cache) = (None, None);
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut capacity = 4096usize;
    let mut max_sessions = 1usize;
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
    let kind = model.config().model_type;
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
    );
    Ok(())
}
