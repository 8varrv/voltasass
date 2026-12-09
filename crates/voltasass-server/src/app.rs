//! OpenAI-compatible and Anthropic-compatible HTTP/1.1 inference server for VoltaSASS.
use crate::chat::ChatTemplate;
use crate::json::quote;
use crate::prod_middleware::{
    anthropic_to_openai_request, parse_anthropic_request, AuthConfig, AuthDecision, CorsConfig,
    ShutdownController,
};
use crate::openai::VisionRuntime;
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
    hybrid::{gguf_architecture, load_gguf_tokenizer, HybridModel},
    kv_policy::{
        estimate_dense_model_weight_bytes, query_free_vram_bytes, select_kv_format_for_budget,
        KvFormatSelection, KvGeometry, DEFAULT_HEADROOM_BYTES,
    },
    load_model_with_options,
    model::ModelType,
    qwen4::Qwen4Model,
    spec_arch::dflash2::DFlash2DraftModel,
    tokenizer::Tokenizer,
    vpack_cache, DecodeOptions, KvFormat, QwenConfig, SpeculativeMethod,
};
use voltasass_runtime::CudaDriver;

pub struct Routes {
    pub health: String,
    pub models: String,
    pub kind: ModelType,
    pub queue: SyncSender<Job>,
    pub metrics: Arc<Mutex<scheduler::Metrics>>,
    pub auth: AuthConfig,
    pub cors: CorsConfig,
    pub shutdown: ShutdownController,
    pub chat_template: Option<ChatTemplate>,
    pub vision: Option<Arc<VisionRuntime>>,
}
impl Routes {
    pub fn serve(&self, socket: TcpStream) -> io::Result<()> {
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
            if !conn.keep_alive || self.shutdown.is_draining() {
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
        let origin = req.header("origin");
        let cors_headers = self.cors.response_headers_block(origin);

        let _in_flight = match self.shutdown.try_acquire() {
            Ok(guard) => guard,
            Err(rej) => {
                return http::json(
                    conn,
                    "503 Service Unavailable",
                    &rej.body,
                    &format!("Retry-After: {}\r\n{cors_headers}", rej.retry_after_secs),
                );
            }
        };

        if req.method == "OPTIONS" {
            let preflight = self.cors.handle_preflight(origin);
            return http::write_preflight(conn, preflight.status_line, &preflight.headers);
        }

        let header_pairs = req.header_pairs();
        if let AuthDecision::Unauthorized {
            www_authenticate,
            body,
            ..
        } = self.auth.check(&req.path, &header_pairs)
        {
            return http::json(
                conn,
                "401 Unauthorized",
                &body,
                &format!("WWW-Authenticate: {www_authenticate}\r\n{cors_headers}"),
            );
        }

        let method = match req.path.as_str() {
            "/metrics" | "/health" | "/v1/models" => "GET",
            "/v1/completions" | "/v1/chat/completions" | "/v1/messages" => "POST",
            _ => {
                return http::error_with_headers(
                    conn,
                    "404 Not Found",
                    "unknown endpoint",
                    &cors_headers,
                );
            }
        };
        if req.method != method {
            return http::json(
                conn,
                "405 Method Not Allowed",
                &http::error_body("method not allowed", "invalid_request_error"),
                &format!("Allow: {method}, OPTIONS\r\n{cors_headers}"),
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
                &format!("Vary: Accept, Content-Type\r\n{cors_headers}"),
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
                &cors_headers,
            );
        }
        let mut request = if req.path == "/v1/messages" {
            let anth_req = match parse_anthropic_request(&req.body) {
                Ok(r) => r,
                Err(e) => {
                    return http::error_with_headers(
                        conn,
                        "400 Bad Request",
                        &e.to_string(),
                        &cors_headers,
                    );
                }
            };
            let oa_req = anthropic_to_openai_request(&anth_req);
            match Completion::from_anthropic_openai(
                &oa_req,
                self.kind,
                self.chat_template.as_ref(),
            ) {
                Ok(q) => q,
                Err(e) => {
                    return http::error_with_headers(conn, "400 Bad Request", &e, &cors_headers);
                }
            }
        } else {
            match Completion::parse_with_context(
                &req.body,
                req.path == "/v1/chat/completions",
                self.kind,
                self.chat_template.as_ref(),
                self.vision.as_deref(),
            ) {
                Ok(q) => q,
                Err(e) => {
                    return http::error_with_headers(conn, "400 Bad Request", &e, &cors_headers);
                }
            }
        };
        request.cors_headers = cors_headers.clone();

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
                            return http::error_with_headers(
                                conn,
                                "408 Request Timeout",
                                "inference deadline expired",
                                &cors_headers,
                            );
                        }
                        Err(_) => {}
                    }
                }
                result
                    .recv()
                    .map_err(|_| io::Error::other("inference worker stopped"))?
            }
            Err(TrySendError::Full(mut j) | TrySendError::Disconnected(mut j)) => {
                http::error_with_headers(
                    &mut j.conn,
                    "503 Service Unavailable",
                    "inference queue unavailable",
                    &cors_headers,
                )
            }
        }
    }
}
const USAGE: &str = "voltasass-server (--model DIR | --gguf FILE) [--mmproj FILE] [--load-vpack DIR] [--save-vpack DIR] [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--cors-origin ORIGIN] [--kv-format auto|fp16|int8|q4|fp32] [--warm-snapshot FILE] [--graph] [--max-seq N] [--max-sessions 1] [--spec-type none|ngram|mtp|dflash2] [--spec-draft-tokens 4] [--dflash2 DIR] [--dflash2-no-selector]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecType {
    None,
    Ngram,
    Mtp,
    DFlash2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSource {
    DenseDir(PathBuf),
    GgufFile(PathBuf),
}

#[derive(Clone, Debug)]
pub struct ServerArgs {
    pub source: ModelSource,
    pub mmproj: Option<PathBuf>,
    pub load_vpack: Option<PathBuf>,
    pub save_vpack: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub cors_origins: Vec<String>,
    pub max_seq: Option<usize>,
    pub max_sessions: usize,
    pub warm_snapshot: Option<PathBuf>,
    pub spec_type: SpecType,
    pub draft_tokens: usize,
    pub dflash2_dir: Option<PathBuf>,
    pub dflash2_use_selector: bool,
    pub options: DecodeOptions,
    pub kv_auto: bool,
}

impl ServerArgs {
    /// Resolves the effective API key (`--api-key` takes precedence over
    /// `VOLTASASS_API_KEY` environment variable) and builds `AuthConfig`.
    pub fn build_auth_config(&self) -> AuthConfig {
        let key = self
            .api_key
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("VOLTASASS_API_KEY")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
        match key {
            Some(k) => AuthConfig::with_key(k),
            None => AuthConfig::disabled(),
        }
    }

    /// Builds `CorsConfig` from `--cors-origin` flags (wildcard if empty or `*`).
    pub fn build_cors_config(&self) -> CorsConfig {
        if self.cors_origins.is_empty() || self.cors_origins.iter().any(|o| o == "*") {
            CorsConfig::wildcard()
        } else {
            CorsConfig::allow_list(self.cors_origins.iter().cloned())
        }
    }
}

pub fn parse_args<I: IntoIterator<Item = String>>(
    iter: I,
) -> Result<Option<ServerArgs>, Box<dyn Error>> {
    let mut args = iter.into_iter();
    let mut dir = None;
    let mut gguf = None;
    let mut mmproj = None;
    let mut load_vpack = None;
    let mut save_vpack = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut api_key = None;
    let mut cors_origins = Vec::new();
    let mut max_seq = None;
    let mut max_sessions = 1usize;
    let mut warm_snapshot = None;
    let mut spec_type = SpecType::None;
    let mut draft_tokens = 4usize;
    let mut dflash2_dir = None;
    let mut dflash2_use_selector = true;
    let mut options = DecodeOptions {
        kv_format: KvFormat::Fp16,
        ..Default::default()
    };
    let mut kv_auto = false;
    while let Some(flag) = args.next() {
        let mut arg = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--model" => dir = Some(PathBuf::from(arg()?)),
            "--gguf" => gguf = Some(PathBuf::from(arg()?)),
            "--mmproj" => mmproj = Some(PathBuf::from(arg()?)),
            "--load-vpack" => load_vpack = Some(PathBuf::from(arg()?)),
            "--save-vpack" => save_vpack = Some(PathBuf::from(arg()?)),
            "--host" => host = arg()?,
            "--port" => port = arg()?.parse()?,
            "--api-key" => api_key = Some(arg()?),
            "--cors-origin" => {
                for origin in arg()?.split(',') {
                    let trimmed = origin.trim();
                    if !trimmed.is_empty() {
                        cors_origins.push(trimmed.to_owned());
                    }
                }
            }
            "--max-seq" => max_seq = Some(arg()?.parse()?),
            "--max-sessions" => max_sessions = arg()?.parse()?,
            "--spec-draft-tokens" => draft_tokens = arg()?.parse()?,
            "--spec-type" => {
                spec_type = match arg()?.as_str() {
                    "none" => SpecType::None,
                    "ngram" => SpecType::Ngram,
                    "mtp" => SpecType::Mtp,
                    "dflash2" => SpecType::DFlash2,
                    _ => return Err(USAGE.into()),
                }
            }
            "--dflash2" => dflash2_dir = Some(PathBuf::from(arg()?)),
            "--dflash2-no-selector" => dflash2_use_selector = false,
            "--warm-snapshot" => warm_snapshot = Some(PathBuf::from(arg()?)),
            "--graph" => options.graph = true,
            "--kv-format" => match KvFormatSelection::parse(&arg()?) {
                Some(KvFormatSelection::Auto) => {
                    kv_auto = true;
                }
                Some(KvFormatSelection::Fixed(fmt)) => {
                    kv_auto = false;
                    options.kv_format = fmt;
                }
                None => return Err(USAGE.into()),
            },
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(None);
            }
            _ => return Err(USAGE.into()),
        }
    }
    let source = match (dir, gguf) {
        (Some(d), None) => ModelSource::DenseDir(d),
        (None, Some(g)) => ModelSource::GgufFile(g),
        (Some(_), Some(_)) => return Err("specify either --model DIR or --gguf FILE, not both".into()),
        (None, None) => return Err(USAGE.into()),
    };
    if dflash2_dir.is_some() && spec_type == SpecType::None {
        spec_type = SpecType::DFlash2;
    }
    if spec_type == SpecType::DFlash2 {
        if dflash2_dir.is_none() {
            return Err("--spec-type dflash2 requires --dflash2 DIR".into());
        }
        if matches!(source, ModelSource::DenseDir(_)) {
            return Err(
                "--spec-type dflash2 is only supported with --gguf FILE (Hybrid or Qwen4)".into(),
            );
        }
    }
    if max_sessions == 0 || draft_tokens == 0 {
        return Err("max-sessions and spec-draft-tokens must be positive".into());
    }
    if max_seq == Some(0) {
        return Err("max-seq must be positive".into());
    }
    Ok(Some(ServerArgs {
        source,
        mmproj,
        load_vpack,
        save_vpack,
        host,
        port,
        api_key,
        cors_origins,
        max_seq,
        max_sessions,
        warm_snapshot,
        spec_type,
        draft_tokens,
        dflash2_dir,
        dflash2_use_selector,
        options,
        kv_auto,
    }))
}

#[cfg(windows)]
mod signal_handler {
    use crate::prod_middleware::ShutdownController;
    use std::sync::OnceLock;

    static SHUTDOWN: OnceLock<ShutdownController> = OnceLock::new();

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> i32 {
        if let Some(ctrl) = SHUTDOWN.get() {
            ctrl.begin_shutdown();
            return 1;
        }
        0
    }

    pub fn install(ctrl: ShutdownController) {
        let _ = SHUTDOWN.set(ctrl);
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(ctrl_handler), 1);
        }
    }
}

#[cfg(not(windows))]
mod signal_handler {
    use crate::prod_middleware::ShutdownController;
    use std::sync::atomic::{AtomicBool, Ordering};

    static SIGNALLED: AtomicBool = AtomicBool::new(false);

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }

    extern "C" fn handle_sig(_sig: i32) {
        SIGNALLED.store(true, Ordering::Release);
    }

    pub fn install(ctrl: ShutdownController) {
        unsafe {
            let _ = signal(2, handle_sig); // SIGINT
            let _ = signal(15, handle_sig); // SIGTERM
        }
        std::thread::spawn(move || loop {
            if SIGNALLED.load(Ordering::Acquire) {
                ctrl.begin_shutdown();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        });
    }
}

pub fn run_server() -> Result<(), Box<dyn Error>> {
    let Some(cfg) = parse_args(std::env::args().skip(1))? else {
        return Ok(());
    };
    let driver = CudaDriver::load()?;
    let device = driver.find_sm70_device()?;
    let (mut backend, tok, name, kind, capacity, kv_label) = match &cfg.source {
        ModelSource::DenseDir(dir) => {
            if matches!(cfg.spec_type, SpecType::Mtp) {
                return Err("--spec-type mtp is only supported with Qwen4 GGUF models".into());
            }
            let mut capacity = cfg.max_seq.unwrap_or(4096);
            let mut options = cfg.options;
            if cfg.kv_auto {
                let ctx = driver.retain_primary(device.ordinal)?;
                let probe_cfg = if let Some(cache) = &cfg.load_vpack {
                    vpack_cache::load_config(cache, capacity)?
                } else {
                    QwenConfig::from_json(dir.join("config.json"), capacity)?
                };
                let free_vram = query_free_vram_bytes(&ctx)?;
                let weight_bytes = estimate_dense_model_weight_bytes(&probe_cfg)
                    .saturating_mul(cfg.max_sessions as u64);
                let avail_after_weights = free_vram.saturating_sub(weight_bytes);
                let decision = select_kv_format_for_budget(
                    KvGeometry::from_qwen_config(&probe_cfg),
                    capacity,
                    cfg.max_sessions,
                    avail_after_weights,
                    DEFAULT_HEADROOM_BYTES,
                    false,
                );
                options.kv_format = decision.effective_format;
                if decision.effective_context_len > 0 && decision.effective_context_len < capacity {
                    capacity = decision.effective_context_len;
                }
                eprintln!("[kv-policy] {}", decision.format_summary());
            }
            let name = dir
                .canonicalize()
                .unwrap_or_else(|_| dir.clone())
                .file_name()
                .ok_or("missing model name")?
                .to_string_lossy()
                .into_owned();
            let load_slot = || -> Result<_, Box<dyn Error>> {
                let ctx = driver.retain_primary(device.ordinal)?;
                Ok(if let Some(cache) = &cfg.load_vpack {
                    vpack_cache::load(cache, capacity, ctx, options)?
                } else {
                    load_model_with_options(
                        dir,
                        QwenConfig::from_json(dir.join("config.json"), capacity)?,
                        ctx,
                        options,
                    )?
                })
            };
            let primary = load_slot()?;
            let others = (1..cfg.max_sessions)
                .map(|_| load_slot())
                .collect::<Result<Vec<_>, _>>()?;
            if cfg.kv_auto {
                let ctx = driver.retain_primary(device.ordinal)?;
                if let Ok(post_free) = query_free_vram_bytes(&ctx) {
                    eprintln!(
                        "[kv-policy] post-load free_vram_mib={:.1}",
                        post_free as f64 / (1024.0 * 1024.0)
                    );
                }
            }
            let tok = if let Some(cache) = &cfg.load_vpack {
                vpack_cache::load_tokenizer(cache)?
            } else {
                Tokenizer::load(dir.join("tokenizer.json"))?
            };
            let config = primary.config();
            let layout = scheduler::SessionSnapshotLayout {
                num_layers: config.num_layers,
                num_kv_heads: config.layer.num_kv_heads,
                head_dim: config.layer.head_dim,
                context: capacity,
                vocab: config.vocab_size,
            };
            let warm_tokens = cfg
                .warm_snapshot
                .as_deref()
                .map(|p| layout.load(p).map(|s| s.committed_tokens))
                .transpose()?;
            let kind = config.model_type;
            let kv = match options.kv_format {
                KvFormat::Fp16 => "fp16",
                KvFormat::Fp32 => "fp32",
                KvFormat::Int8 => "int8",
                KvFormat::Q4 => "q4",
            };
            (
                scheduler::ModelBackend::Dense {
                    primary,
                    others,
                    warm_tokens,
                },
                tok,
                name,
                kind,
                capacity,
                kv,
            )
        }
        ModelSource::GgufFile(path) => {
            let arch = gguf_architecture(path)?;
            let gguf_kind = scheduler::resolve_gguf_backend(arch.as_deref());
            let capacity = cfg.max_seq.unwrap_or_else(|| gguf_kind.default_capacity());
            let name = path
                .file_stem()
                .or_else(|| path.file_name())
                .ok_or("missing GGUF model name")?
                .to_string_lossy()
                .into_owned();
            let tok = load_gguf_tokenizer(path)?;
            let ctx = driver.retain_primary(device.ordinal)?;
            let backend = match gguf_kind {
                scheduler::GgufBackendKind::Hybrid => {
                    let dflash2 = match cfg.spec_type {
                        SpecType::None => None,
                        SpecType::DFlash2 => {
                            let dir = cfg
                                .dflash2_dir
                                .as_deref()
                                .ok_or("--spec-type dflash2 requires --dflash2 DIR")?;
                            Some(Box::new(DFlash2DraftModel::load(dir, ctx.clone())?))
                        }
                        SpecType::Ngram | SpecType::Mtp => {
                            return Err(
                                "Hybrid GGUF server streaming supports only --spec-type none or --spec-type dflash2"
                                    .into(),
                            );
                        }
                    };
                    let mut model = HybridModel::load_cached(
                        path,
                        ctx,
                        capacity,
                        cfg.save_vpack.as_deref(),
                        cfg.load_vpack.as_deref(),
                    )?;
                    model.set_graph(cfg.options.graph);
                    scheduler::ModelBackend::Hybrid {
                        model: Box::new(model),
                        dflash2,
                        dflash2_use_selector: cfg.dflash2_use_selector,
                    }
                }
                scheduler::GgufBackendKind::Qwen4 => {
                    let use_mtp = matches!(cfg.spec_type, SpecType::Mtp);
                    let spec_method = match cfg.spec_type {
                        SpecType::None | SpecType::DFlash2 => SpeculativeMethod::None,
                        SpecType::Ngram => SpeculativeMethod::Ngram {
                            min_n: 2,
                            max_n: 5,
                            draft_tokens: cfg.draft_tokens,
                        },
                        SpecType::Mtp => SpeculativeMethod::Mtp {
                            draft_tokens: cfg.draft_tokens,
                        },
                    };
                    let (dflash2, dflash2_draft_tokens) = if cfg.spec_type == SpecType::DFlash2 {
                        let dir = cfg
                            .dflash2_dir
                            .as_deref()
                            .ok_or("--spec-type dflash2 requires --dflash2 DIR")?;
                        let dflash = DFlash2DraftModel::load(dir, ctx.clone())?;
                        let max_k = dflash.config().block_size.saturating_sub(1).min(4).max(1);
                        let k = cfg.draft_tokens.min(max_k).max(1);
                        (Some(Box::new(dflash)), k)
                    } else {
                        (None, 0)
                    };
                    let mut model = Qwen4Model::load_with_mtp(path, ctx, capacity, use_mtp)?;
                    model.set_graph(cfg.options.graph);
                    scheduler::ModelBackend::Qwen4 {
                        model: Box::new(model),
                        spec_method,
                        dflash2,
                        dflash2_use_selector: cfg.dflash2_use_selector,
                        dflash2_draft_tokens,
                    }
                }
            };
            (backend, tok, name, ModelType::Qwen3, capacity, "fp32")
        }
    };
    let backend_name = backend.kind_name();
    let spec_enabled = matches!(cfg.spec_type, SpecType::Ngram);
    let chat_template = match &cfg.source {
        ModelSource::DenseDir(dir) => ChatTemplate::load_from_model_dir(dir)
            .or_else(|| cfg.load_vpack.as_deref().and_then(ChatTemplate::load_from_model_dir)),
        ModelSource::GgufFile(path) => ChatTemplate::load_from_gguf(path),
    };
    let vision = match &cfg.mmproj {
        Some(mmproj_path) => Some(Arc::new(VisionRuntime::load_mmproj(
            mmproj_path,
            device.ordinal,
        )?)),
        None => None,
    };
    let auth = cfg.build_auth_config();
    let cors = cfg.build_cors_config();
    let shutdown = ShutdownController::new();
    signal_handler::install(shutdown.clone());
    {
        let shutdown_watcher = shutdown.clone();
        thread::spawn(move || {
            while !shutdown_watcher.is_draining() {
                thread::sleep(Duration::from_millis(50));
            }
            eprintln!("[shutdown] signal received, draining in-flight requests...");
            if shutdown_watcher.wait_for_drain(Duration::from_secs(30)) {
                eprintln!("[shutdown] all in-flight requests drained cleanly");
            } else {
                eprintln!(
                    "[shutdown] drain timeout reached with {} in-flight requests",
                    shutdown_watcher.in_flight()
                );
            }
            std::process::exit(0);
        });
    }
    let (queue, jobs) = sync_channel(32);
    let metrics = Arc::new(Mutex::new(scheduler::Metrics::default()));
    let routes = Arc::new(Routes {
        kind,
        queue,
        metrics: metrics.clone(),
        auth,
        cors,
        shutdown,
        chat_template,
        vision,
        health: format!(
            r#"{{"status":"ok","backend":"{backend_name}","device":{},"model":{},"kv_format":"{kv_label}","graph":{}}}"#,
            quote(&device.name),
            quote(&name),
            cfg.options.graph
        ),
        models: format!(
            r#"{{"object":"list","data":[{{"id":{},"object":"model","created":0,"owned_by":"voltasass"}}]}}"#,
            quote(&name)
        ),
    });
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))?;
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
    scheduler::run_backend(
        &mut backend,
        MeteredTokenizer::new(tok),
        jobs,
        &name,
        capacity,
        metrics,
        spec_enabled,
        cfg.draft_tokens,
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
            auth: AuthConfig::disabled(),
            cors: CorsConfig::wildcard(),
            shutdown: ShutdownController::new(),
            chat_template: None,
            vision: None,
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

    #[test]
    fn parse_args_supports_kv_format_auto() {
        let auto = parse_args(
            [
                "--model",
                "models/Qwen3-8B",
                "--kv-format",
                "auto",
                "--max-seq",
                "32768",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(auto.kv_auto);
        assert_eq!(auto.max_seq, Some(32768));

        let fixed = parse_args(
            ["--model", "models/Qwen3-8B", "--kv-format", "int8"]
                .into_iter()
                .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(!fixed.kv_auto);
        assert_eq!(fixed.options.kv_format, KvFormat::Int8);
    }

    #[test]
    fn parse_args_supports_dflash2() {
        let implicit = parse_args(
            [
                "--gguf",
                "models/qwen.gguf",
                "--dflash2",
                "models/dflash2",
                "--dflash2-no-selector",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(implicit.spec_type, SpecType::DFlash2);
        assert_eq!(implicit.dflash2_dir, Some(PathBuf::from("models/dflash2")));
        assert!(!implicit.dflash2_use_selector);

        // Missing --dflash2 DIR must fail.
        assert!(parse_args(
            ["--gguf", "models/qwen.gguf", "--spec-type", "dflash2"]
                .into_iter()
                .map(String::from),
        )
        .is_err());

        // Dense --model DIR with --spec-type dflash2 must fail.
        assert!(parse_args(
            [
                "--model",
                "models/Qwen3-8B",
                "--dflash2",
                "models/dflash2",
            ]
            .into_iter()
            .map(String::from),
        )
        .is_err());
    }
}
