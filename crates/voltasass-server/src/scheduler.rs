//! The bounded FIFO serializes GPU work. Each cache slot owns real KV through
//! an exclusive Session. Keep LRU order separately from the engine token ledger.
use crate::openai::{generate, Backend, Job, MeteredTokenizer};
use std::sync::{mpsc::Receiver, Arc, Mutex};
use voltasass_engine::{QwenModel, Session};

#[derive(Clone, Copy, Default)]
pub struct Metrics {
    requests: u64,
    hits: u64,
    saved_tokens: u64,
    cold_tokens: u64,
    cold_seconds: f64,
    saved_seconds: f64,
}
impl Metrics {
    pub fn record(&mut self, prompt: usize, cached: usize, prefill_seconds: f64) {
        self.requests += 1;
        if cached == 0 {
            self.cold_tokens += prompt as u64;
            self.cold_seconds += prefill_seconds;
        } else {
            self.hits += 1;
            self.saved_tokens += cached as u64;
            if self.cold_tokens > 0 {
                self.saved_seconds += (prompt as f64 * self.cold_seconds / self.cold_tokens as f64
                    - prefill_seconds)
                    .max(0.);
            }
        }
    }
    pub fn json(&self) -> String {
        format!(
            r#"{{"prefix_cache_requests":{},"prefix_cache_hits":{},"prefix_cache_hit_rate":{},"saved_prefill_tokens":{},"estimated_ttft_saved_ms":{}}}"#,
            self.requests,
            self.hits,
            self.hits as f64 / self.requests.max(1) as f64,
            self.saved_tokens,
            self.saved_seconds * 1000.
        )
    }
}

pub fn run(
    model: &mut QwenModel,
    others: &mut [QwenModel],
    tok: MeteredTokenizer,
    jobs: Receiver<Job>,
    name: &str,
    capacity: usize,
    metrics: Arc<Mutex<Metrics>>,
    spec_enabled: bool,
    draft_tokens: usize,
) {
    let mut slots: Vec<_> = others.iter_mut().map(|m| Session::new(m, &tok)).collect();
    let mut last_used = vec![0u64; slots.len() + 1];
    let mut jobs = jobs.into_iter().enumerate();
    loop {
        let mut primary = Session::new(model, &tok);
        let (serial, job, ids) = loop {
            let Some((serial, mut job)) = jobs.next() else {
                return;
            };
            let ids = match job.request.encode(name, capacity, &tok) {
                Ok(ids) => ids,
                Err((status, message)) => {
                    let result = crate::http::error(&mut job.conn, status, message);
                    let _ = job.done.send(result);
                    continue;
                }
            };
            if job.request.speculative.unwrap_or(spec_enabled) {
                break (serial, job, ids);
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
            let _ = done.send(result);
        };
        // Direct speculative generation overwrites this model's KV. End its
        // Session borrow and start with an empty ledger on the next iteration.
        drop(primary);
        last_used[0] = 0;
        let done = job.done.clone();
        let result = generate(
            job,
            Backend::Ngram(model, draft_tokens),
            &ids,
            &metrics,
            &tok,
            name,
            serial as u64,
        );
        let _ = done.send(result);
    }
}
