//! The bounded FIFO serializes GPU work. Each cache slot owns real KV through
//! an exclusive Session. Keep LRU order separately from the engine token ledger.
use crate::openai::{generate, Backend, Job, MeteredTokenizer};
use std::sync::{mpsc::Receiver, Arc, Mutex};
use voltasass_engine::{
    hybrid::HybridModel, qwen4::Qwen4Model, spec_arch::dflash2::DFlash2DraftModel, QwenModel,
    Session, SpeculativeMethod,
};

use std::fmt::Write;
use std::time::Instant;
use voltasass_engine::serving::{ContinuousBatchScheduler, SchedulerConfig};

pub struct Metrics {
    scheduler: ContinuousBatchScheduler,
    epoch: Instant,
    admitted: u64,
    cancelled: u64,
    expired: u64,
    prompt_tokens: u64,
    generated: u64,
    kv_ratio: f64,
    latency: Histogram,
    ttft: Histogram,
    decode_ms: f64,
    intervals: u64,
    cold_tokens: u64,
    cold_seconds: f64,
    saved_seconds: f64,
}
const BOUNDS: [f64; 7] = [1., 5., 10., 50., 100., 1000., 10000.];
#[derive(Default)]
struct Histogram {
    buckets: [u64; 7],
    count: u64,
    sum: f64,
}
impl Histogram {
    fn observe(&mut self, ms: f64) {
        self.count += 1;
        self.sum += ms;
        for (count, bound) in self.buckets.iter_mut().zip(BOUNDS) {
            *count += u64::from(ms <= bound);
        }
    }
    fn render(&self, out: &mut String, name: &str) {
        writeln!(out, "# TYPE {name} histogram").unwrap();
        for (count, bound) in self.buckets.iter().zip(BOUNDS) {
            writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {count}").unwrap();
        }
        writeln!(
            out,
            "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_sum {}\n{name}_count {}",
            self.count, self.sum, self.count
        )
        .unwrap();
    }
}
impl Default for Metrics {
    fn default() -> Self {
        Self {
            scheduler: ContinuousBatchScheduler::new(SchedulerConfig {
                max_num_batched_tokens: 1,
                max_num_seqs: 1,
                page_size: 1,
                total_pages: 1,
                chunk_size: 1,
                eos_token_id: None,
            }),
            epoch: Instant::now(),
            admitted: 0,
            cancelled: 0,
            expired: 0,
            prompt_tokens: 0,
            generated: 0,
            kv_ratio: 0.,
            latency: Histogram::default(),
            ttft: Histogram::default(),
            decode_ms: 0.,
            intervals: 0,
            cold_tokens: 0,
            cold_seconds: 0.,
            saved_seconds: 0.,
        }
    }
}
pub(crate) struct Ticket {
    pub(crate) id: u64,
    state: Arc<Mutex<Metrics>>,
    received: Instant,
    timeout_ms: Option<u64>,
}
impl Ticket {
    pub(crate) fn new(
        state: Arc<Mutex<Metrics>>,
        received: Instant,
        timeout_ms: Option<u64>,
    ) -> Self {
        let mut m = state.lock().unwrap();
        let arrival = received.saturating_duration_since(m.epoch).as_millis() as u64;
        let id = m.scheduler.enqueue_session(arrival, timeout_ms);
        m.admitted += 1;
        drop(m);
        Self {
            id,
            state,
            received,
            timeout_ms,
        }
    }
    pub(crate) fn timed_out(&self) -> bool {
        self.timeout_ms
            .is_some_and(|t| self.received.elapsed().as_millis() >= t as u128)
    }
    pub(crate) fn cancel(&self) {
        let mut m = self.state.lock().unwrap();
        if m.scheduler.cancel(self.id) {
            m.cancelled += 1;
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut m = self.state.lock().unwrap();
        if m.scheduler.request(self.id).is_none() {
            return;
        }
        if self.timed_out() {
            let now = m.epoch.elapsed().as_millis() as u64;
            if m.scheduler.expire_request(self.id, now) {
                m.expired += 1;
            }
        }
        m.scheduler.retire_session(self.id);
        m.latency
            .observe(self.received.elapsed().as_secs_f64() * 1000.);
    }
}
impl Metrics {
    pub(crate) fn expire_queued(&mut self, id: u64, received: Instant) -> bool {
        let now = self.epoch.elapsed().as_millis() as u64;
        if self
            .scheduler
            .request(id)
            .is_some_and(|r| r.state == voltasass_engine::serving::RequestState::Waiting)
            && self.scheduler.expire_request(id, now)
        {
            self.expired += 1;
            self.scheduler.retire_session(id);
            self.latency
                .observe(received.elapsed().as_secs_f64() * 1000.);
            return true;
        }
        false
    }
    pub(crate) fn generation(&mut self, prompt: usize, count: usize, ttft: f64, decode: f64) {
        self.prompt_tokens += prompt as u64;
        self.generated += count as u64;
        if count > 0 {
            self.ttft.observe(ttft * 1000.);
        }
        if count > 1 {
            self.decode_ms += decode * 1000.;
            self.intervals += count as u64 - 1;
        }
    }
    pub(crate) fn prometheus(&self) -> String {
        let mut snapshot = self.scheduler.metrics();
        snapshot.tokens_generated_total = self.generated;
        snapshot.kv_cache_usage_ratio = self.kv_ratio;
        snapshot.ttft_ms_avg = self.ttft.sum / self.ttft.count.max(1) as f64;
        snapshot.tpot_ms_avg = self.decode_ms / self.intervals.max(1) as f64;
        let mut out = snapshot.render_prometheus();
        for (name, value) in [
            ("requests", self.admitted),
            ("requests_cancelled", self.cancelled),
            ("requests_timed_out", self.expired),
            ("prompt_tokens", self.prompt_tokens),
            (
                "prefix_cache_hits",
                self.scheduler.prefix_cache().hit_count(),
            ),
            (
                "prefix_cached_tokens",
                self.scheduler.prefix_cache().matched_token_count(),
            ),
        ] {
            writeln!(
                out,
                "# TYPE voltasass_{name}_total counter\nvoltasass_{name}_total {value}"
            )
            .unwrap();
        }
        self.latency
            .render(&mut out, "voltasass_request_latency_ms");
        self.ttft
            .render(&mut out, "voltasass_time_to_first_token_ms");
        out
    }

    pub(crate) fn record(&mut self, prompt: usize, cached: usize, prefill_seconds: f64) {
        self.scheduler
            .prefix_cache_mut()
            .record_session_match(prompt, cached);
        if cached == 0 {
            self.cold_tokens += prompt as u64;
            self.cold_seconds += prefill_seconds;
        } else if self.cold_tokens > 0 {
            self.saved_seconds += (prompt as f64 * self.cold_seconds / self.cold_tokens as f64
                - prefill_seconds)
                .max(0.);
        }
    }
    pub fn json(&self) -> String {
        let cache = self.scheduler.prefix_cache();
        format!(
            r#"{{"prefix_cache_requests":{},"prefix_cache_hits":{},"prefix_cache_hit_rate":{},"saved_prefill_tokens":{},"estimated_ttft_saved_ms":{}}}"#,
            cache.lookup_count(),
            cache.hit_count(),
            cache.request_hit_ratio(),
            cache.matched_token_count(),
            self.saved_seconds * 1000.
        )
    }
}

/// Host-side snapshot boundary. Validate the layout before accepting a prefix
/// from disk or persisting a backend's packed layer-major K and V planes.
pub struct SessionSnapshotLayout {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub vocab: usize,
}
impl SessionSnapshotLayout {
    fn validate(&self, snap: &voltasass_engine::serving::KvSessionSnapshot) -> std::io::Result<()> {
        let bytes = [
            snap.committed_tokens.len(),
            self.num_layers,
            2,
            self.num_kv_heads,
            self.head_dim,
            snap.kv_format.element_bytes(),
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul);
        if snap.num_layers as usize != self.num_layers
            || snap.num_kv_heads as usize != self.num_kv_heads
            || snap.head_dim as usize != self.head_dim
            || snap.committed_tokens.len() > self.context
            || snap.committed_tokens.iter().any(|&id| id >= self.vocab)
            || bytes != Some(snap.payload.len())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "KV snapshot does not match model dimensions or vocabulary",
            ));
        }
        Ok(())
    }
    pub fn load(
        &self,
        path: &std::path::Path,
    ) -> Result<voltasass_engine::serving::KvSessionSnapshot, Box<dyn std::error::Error>> {
        let max_payload = [
            self.context,
            self.num_layers,
            2,
            self.num_kv_heads,
            self.head_dim,
            4,
        ]
        .into_iter()
        .fold(1usize, usize::saturating_mul);
        let snapshot = voltasass_engine::serving::KvSessionSnapshot::load_bounded(
            path,
            self.context,
            max_payload,
        )?;
        self.validate(&snapshot)?;
        Ok(snapshot)
    }
    pub fn save(
        &self,
        path: &std::path::Path,
        snapshot: &voltasass_engine::serving::KvSessionSnapshot,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.validate(snapshot)?;
        snapshot.save_to_file(path)?;
        Ok(())
    }
}

const GGUF_VOCAB_SIZE: usize = 248320;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufBackendKind {
    Hybrid,
    Qwen4,
}

impl GgufBackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Qwen4 => "qwen4",
        }
    }

    pub fn default_capacity(self) -> usize {
        match self {
            Self::Hybrid => 4096,
            Self::Qwen4 => 2048,
        }
    }
}

/// Dispatch a GGUF file's `general.architecture` metadata to the matching backend.
pub fn resolve_gguf_backend(architecture: Option<&str>) -> GgufBackendKind {
    match architecture {
        Some("qwen4exp") => GgufBackendKind::Qwen4,
        _ => GgufBackendKind::Hybrid,
    }
}

pub enum ModelBackend {
    Dense {
        primary: QwenModel,
        others: Vec<QwenModel>,
        warm_tokens: Option<Vec<usize>>,
    },
    Hybrid {
        model: Box<HybridModel>,
        dflash2: Option<Box<DFlash2DraftModel>>,
        dflash2_use_selector: bool,
    },
    Qwen4 {
        model: Box<Qwen4Model>,
        spec_method: SpeculativeMethod,
        dflash2: Option<Box<DFlash2DraftModel>>,
        dflash2_use_selector: bool,
        dflash2_draft_tokens: usize,
    },
}

impl ModelBackend {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Dense { .. } => "dense",
            Self::Hybrid { .. } => "hybrid",
            Self::Qwen4 { .. } => "qwen4",
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Dense { primary, .. } => primary.config().vocab_size,
            Self::Hybrid { model, .. } => model.vocab_size(),
            Self::Qwen4 { .. } => GGUF_VOCAB_SIZE,
        }
    }
}

pub fn run_backend(
    backend: &mut ModelBackend,
    tok: MeteredTokenizer,
    jobs: Receiver<Job>,
    name: &str,
    capacity: usize,
    metrics: Arc<Mutex<Metrics>>,
    spec_enabled: bool,
    draft_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    match backend {
        ModelBackend::Dense {
            primary,
            others,
            warm_tokens,
        } => run(
            primary,
            others,
            tok,
            jobs,
            name,
            capacity,
            metrics,
            spec_enabled,
            draft_tokens,
            warm_tokens.take(),
        ),
        ModelBackend::Hybrid {
            model,
            dflash2,
            dflash2_use_selector,
        } => {
            let vocab = model.vocab_size();
            for (serial, mut job) in jobs.into_iter().enumerate() {
                if !metrics
                    .lock()
                    .unwrap()
                    .scheduler
                    .start_session(job.ticket.id)
                {
                    continue;
                }
                if job.ticket.timed_out() {
                    let result = crate::http::error_with_headers(
                        &mut job.conn,
                        "408 Request Timeout",
                        "inference deadline expired",
                        &job.request.cors_headers,
                    );
                    let _ = job.done.send(result);
                    continue;
                }
                if !job.request.visual_embeddings.is_empty() {
                    let result = crate::http::error_with_headers(
                        &mut job.conn,
                        "400 Bad Request",
                        "multimodal image inputs are not supported with GGUF Hybrid models; use --model DIR with --mmproj",
                        &job.request.cors_headers,
                    );
                    let _ = job.done.send(result);
                    continue;
                }
                let ids = match job.request.encode(name, capacity, vocab, &tok) {
                    Ok(ids) => ids,
                    Err((status, message)) => {
                        let result = crate::http::error_with_headers(
                            &mut job.conn,
                            status,
                            message,
                            &job.request.cors_headers,
                        );
                        let _ = job.done.send(result);
                        continue;
                    }
                };
                let done = job.done.clone();
                let result = generate(
                    job,
                    Backend::Hybrid {
                        model,
                        dflash2: dflash2.as_deref_mut(),
                        dflash2_use_selector: *dflash2_use_selector,
                    },
                    &ids,
                    &metrics,
                    &tok,
                    name,
                    serial as u64,
                );
                let _ = done.send(result);
            }
            Ok(())
        }
        ModelBackend::Qwen4 {
            model,
            spec_method,
            dflash2,
            dflash2_use_selector,
            dflash2_draft_tokens,
        } => {
            let vocab = GGUF_VOCAB_SIZE;
            for (serial, mut job) in jobs.into_iter().enumerate() {
                if !metrics
                    .lock()
                    .unwrap()
                    .scheduler
                    .start_session(job.ticket.id)
                {
                    continue;
                }
                if job.ticket.timed_out() {
                    let result = crate::http::error_with_headers(
                        &mut job.conn,
                        "408 Request Timeout",
                        "inference deadline expired",
                        &job.request.cors_headers,
                    );
                    let _ = job.done.send(result);
                    continue;
                }
                if !job.request.visual_embeddings.is_empty() {
                    let result = crate::http::error_with_headers(
                        &mut job.conn,
                        "400 Bad Request",
                        "multimodal image inputs are not supported with GGUF Qwen4 models; use --model DIR with --mmproj",
                        &job.request.cors_headers,
                    );
                    let _ = job.done.send(result);
                    continue;
                }
                let ids = match job.request.encode(name, capacity, vocab, &tok) {
                    Ok(ids) => ids,
                    Err((status, message)) => {
                        let result = crate::http::error_with_headers(
                            &mut job.conn,
                            status,
                            message,
                            &job.request.cors_headers,
                        );
                        let _ = job.done.send(result);
                        continue;
                    }
                };
                let done = job.done.clone();
                let result = generate(
                    job,
                    Backend::Qwen4 {
                        model,
                        spec_method: *spec_method,
                        dflash2: dflash2.as_deref_mut(),
                        dflash2_use_selector: *dflash2_use_selector,
                        dflash2_draft_tokens: *dflash2_draft_tokens,
                    },
                    &ids,
                    &metrics,
                    &tok,
                    name,
                    serial as u64,
                );
                let _ = done.send(result);
            }
            Ok(())
        }
    }
}

pub(crate) fn run(
    model: &mut QwenModel,
    others: &mut [QwenModel],
    tok: MeteredTokenizer,
    jobs: Receiver<Job>,
    name: &str,
    capacity: usize,
    metrics: Arc<Mutex<Metrics>>,
    spec_enabled: bool,
    draft_tokens: usize,
    mut warm_tokens: Option<Vec<usize>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let vocab = model.config().vocab_size;
    let mut slots: Vec<_> = others.iter_mut().map(|m| Session::new(m, &tok)).collect();
    let mut last_used = vec![0u64; slots.len() + 1];
    let mut jobs = jobs.into_iter().enumerate();
    enum DirectDispatch {
        Ngram,
        Multimodal,
    }
    loop {
        let mut primary = Session::new(model, &tok);
        if let Some(tokens) = warm_tokens.take().filter(|t| !t.is_empty()) {
            // Session owns both GPU KV and hidden-state checkpoints. Replaying the
            // verified IDs rebuilds both under the currently loaded weights.
            primary.generate_stream(
                &tokens,
                &voltasass_engine::GenerateParams {
                    max_tokens: 0,
                    ..Default::default()
                },
                |_| true,
            )?;
        }
        let (serial, job, ids, dispatch) = loop {
            let Some((serial, mut job)) = jobs.next() else {
                return Ok(());
            };
            if !metrics
                .lock()
                .unwrap()
                .scheduler
                .start_session(job.ticket.id)
            {
                continue;
            }
            if job.ticket.timed_out() {
                let result = crate::http::error_with_headers(
                    &mut job.conn,
                    "408 Request Timeout",
                    "inference deadline expired",
                    &job.request.cors_headers,
                );
                let _ = job.done.send(result);
                continue;
            }
            let ids = match job.request.encode(name, capacity, vocab, &tok) {
                Ok(ids) => ids,
                Err((status, message)) => {
                    let result = crate::http::error_with_headers(
                        &mut job.conn,
                        status,
                        message,
                        &job.request.cors_headers,
                    );
                    let _ = job.done.send(result);
                    continue;
                }
            };
            if !job.request.visual_embeddings.is_empty() {
                break (serial, job, ids, DirectDispatch::Multimodal);
            }
            if job.request.use_speculative(spec_enabled) {
                break (serial, job, ids, DirectDispatch::Ngram);
            }
            let index = std::iter::once(primary.committed_tokens())
                .chain(slots.iter().map(Session::committed_tokens))
                .enumerate()
                .max_by_key(|(i, s)| {
                    let prefix = s.iter().zip(&ids).take_while(|(a, b)| a == b).count();
                    (prefix, std::cmp::Reverse(last_used[*i]))
                })
                .unwrap()
                .0;
            last_used[index] = serial as u64 + 1;
            let session: &mut dyn crate::openai::CachedSession = if index == 0 {
                &mut primary
            } else {
                &mut slots[index - 1]
            };
            let done = job.done.clone();
            let result = generate(
                job,
                Backend::Cached(session),
                &ids,
                &metrics,
                &tok,
                name,
                serial as u64,
            );
            let occupied = primary.committed_tokens().len()
                + slots
                    .iter()
                    .map(|s| s.committed_tokens().len())
                    .sum::<usize>();
            metrics.lock().unwrap().kv_ratio =
                occupied as f64 / (capacity as f64 * (slots.len() + 1) as f64);
            let _ = done.send(result);
        };
        // Direct speculative or multimodal generation overwrites this model's KV.
        // End its Session borrow and start with an empty ledger on the next iteration.
        drop(primary);
        last_used[0] = 0;
        let done = job.done.clone();
        let backend = match dispatch {
            DirectDispatch::Ngram => Backend::Ngram(model, draft_tokens),
            DirectDispatch::Multimodal => Backend::Multimodal(model),
        };
        let result = generate(
            job,
            backend,
            &ids,
            &metrics,
            &tok,
            name,
            serial as u64,
        );
        let occupied = slots
            .iter()
            .map(|s| s.committed_tokens().len())
            .sum::<usize>();
        metrics.lock().unwrap().kv_ratio =
            occupied as f64 / (capacity as f64 * (slots.len() + 1) as f64);
        let _ = done.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_engine::serving::KvSessionSnapshot;
    #[test]
    fn snapshot_helpers_roundtrip_and_reject_wrong_model() {
        let path = std::env::temp_dir().join(format!("voltasass-server-kv-{}", std::process::id()));
        let layout = SessionSnapshotLayout {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 2,
            context: 8,
            vocab: 32,
        };
        let snapshot = KvSessionSnapshot::new_fp16(vec![10, 11], 2, 1, 2, &[7; 16]);
        layout.save(&path, &snapshot).unwrap();
        assert_eq!(layout.load(&path).unwrap(), snapshot);
        let incompatible = SessionSnapshotLayout {
            head_dim: 4,
            ..layout
        };
        assert!(incompatible.load(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
