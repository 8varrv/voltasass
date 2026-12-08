use voltasass_engine::serving;

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use serving::{
    BatchStepBackend, ContinuousBatchScheduler, KvFormat, KvSessionSnapshot, RadixPrefixCache,
    RequestState, RequestSubmission, ScheduledBatch, SchedulerConfig, SnapshotError, StepOutput,
};

/// Deterministic mock backend that observes mixed batches and emits deterministic next tokens.
struct MockServingBackend {
    eos_token_id: Option<usize>,
    /// Tracks whether we ever observed a single batch containing both prefill and decode entries.
    saw_mixed_prefill_and_decode: bool,
    /// Total chunks executed per request ID.
    prefill_chunks_by_req: HashMap<u64, usize>,
    /// Decode steps executed per request ID.
    decode_steps_by_req: HashMap<u64, usize>,
    /// Optional per-request early EOS after N generated tokens.
    early_eos_after: HashMap<u64, usize>,
    generated_count: HashMap<u64, usize>,
}

impl MockServingBackend {
    fn new(eos_token_id: Option<usize>) -> Self {
        Self {
            eos_token_id,
            saw_mixed_prefill_and_decode: false,
            prefill_chunks_by_req: HashMap::new(),
            decode_steps_by_req: HashMap::new(),
            early_eos_after: HashMap::new(),
            generated_count: HashMap::new(),
        }
    }
}

impl BatchStepBackend for MockServingBackend {
    fn execute_batch(&mut self, batch: &ScheduledBatch) -> Result<Vec<StepOutput>, String> {
        assert!(batch.step_id >= 1);
        assert_eq!(
            batch.total_tokens,
            batch.entries.iter().map(|e| e.num_tokens).sum::<usize>()
        );
        let has_prefill = batch.entries.iter().any(|e| e.is_prefill);
        let has_decode = batch.entries.iter().any(|e| !e.is_prefill);
        if has_prefill && has_decode {
            self.saw_mixed_prefill_and_decode = true;
        }

        let mut outputs = Vec::with_capacity(batch.entries.len());
        for entry in &batch.entries {
            assert_eq!(entry.input_tokens.len(), entry.num_tokens);
            assert!(!entry.kv_pages.is_empty());
            if entry.is_prefill {
                *self.prefill_chunks_by_req.entry(entry.req_id).or_insert(0) += 1;
                if entry.is_last_prefill_chunk {
                    let count = self.generated_count.entry(entry.req_id).or_insert(0);
                    *count += 1;
                    let tok = if self.early_eos_after.get(&entry.req_id) == Some(count) {
                        self.eos_token_id.unwrap_or(9999)
                    } else {
                        10_000 + (entry.req_id as usize) * 100 + *count
                    };
                    outputs.push(StepOutput {
                        req_id: entry.req_id,
                        next_token: Some(tok),
                    });
                } else {
                    outputs.push(StepOutput {
                        req_id: entry.req_id,
                        next_token: None,
                    });
                }
            } else {
                *self.decode_steps_by_req.entry(entry.req_id).or_insert(0) += 1;
                let count = self.generated_count.entry(entry.req_id).or_insert(0);
                *count += 1;
                let tok = if self.early_eos_after.get(&entry.req_id) == Some(count) {
                    self.eos_token_id.unwrap_or(9999)
                } else {
                    10_000 + (entry.req_id as usize) * 100 + *count
                };
                outputs.push(StepOutput {
                    req_id: entry.req_id,
                    next_token: Some(tok),
                });
            }
        }
        Ok(outputs)
    }
}

#[test]
fn test_radix_prefix_cache_shared_prefix_refcount_and_lru_eviction() {
    let mut cache = RadixPrefixCache::new(16, 8);
    assert_eq!(cache.page_size(), 16);
    assert_eq!(cache.total_pages(), 8);
    assert_eq!(cache.free_page_count(), 8);
    assert_eq!(cache.kv_cache_usage_ratio(), 0.0);

    // Shared system prompt (32 tokens = 2 pages)
    let sys_prompt: Vec<usize> = (100..132).collect();
    // Branch A: sys_prompt + 32 tokens (total 64 tokens = 4 pages)
    let mut seq_a = sys_prompt.clone();
    seq_a.extend(200..232);
    // Branch B: sys_prompt + 32 tokens (total 64 tokens = 4 pages)
    let mut seq_b = sys_prompt.clone();
    seq_b.extend(300..332);

    // Allocate 4 pages for seq_a and insert into radix tree.
    let pages_a = cache.allocate_pages(4).expect("4 pages available");
    assert_eq!(pages_a.len(), 4);
    assert_eq!(cache.free_page_count(), 4);
    let redundant = cache.insert_prefix(&seq_a, &pages_a);
    assert!(redundant.is_empty());

    // Match seq_b: should hit the 32-token shared prefix (2 pages) and increment ref_count to 2.
    let m_b = cache.match_prefix(&seq_b);
    assert_eq!(m_b.matched_tokens, 32);
    assert_eq!(m_b.page_ids, pages_a[0..2]);
    for &p in &pages_a[0..2] {
        assert_eq!(
            cache.page_ref_count(p),
            2,
            "shared prefix must have ref_count=2"
        );
    }
    for &p in &pages_a[2..4] {
        assert_eq!(
            cache.page_ref_count(p),
            1,
            "branch A tail must have ref_count=1"
        );
    }

    // Allocate 2 more pages for branch B's unique suffix and insert seq_b.
    let b_tail_pages = cache.allocate_pages(2).expect("2 pages available");
    let mut full_b_pages = m_b.page_ids.clone();
    full_b_pages.extend(&b_tail_pages);
    let redundant_b = cache.insert_prefix(&seq_b, &full_b_pages);
    assert!(redundant_b.is_empty());
    assert_eq!(cache.used_page_count(), 6);
    assert_eq!(cache.active_page_count(), 6);
    assert_eq!(cache.evictable_page_count(), 0);

    // While all pages are pinned (ref_count > 0), LRU eviction must reclaim 0 pages.
    assert_eq!(cache.evict_lru(4), 0);

    // Release seq_a first (older access), then touch seq_b (newer access), then release seq_b.
    cache.release_pages(&pages_a);
    // Now branch A's 2 tail pages have ref_count=0, while shared prefix still has ref_count=1.
    assert_eq!(cache.page_ref_count(pages_a[0]), 1);
    assert_eq!(cache.page_ref_count(pages_a[2]), 0);
    assert_eq!(cache.evictable_page_count(), 2);

    // Release seq_b so all 6 pages become evictable (branch A leaf is older than branch B leaf).
    cache.release_pages(&full_b_pages);
    assert_eq!(cache.active_page_count(), 0);
    assert_eq!(cache.evictable_page_count(), 6);

    // Touch branch A via match_prefix + release so branch A becomes MRU and branch B becomes LRU!
    let touch_a = cache.match_prefix(&seq_a);
    assert_eq!(touch_a.matched_tokens, 64);
    cache.release_pages(&touch_a.page_ids);

    // Allocate 4 pages when only 2 are free -> must evict 2 pages from LRU leaf (branch B tail!).
    let new_pages = cache.allocate_pages(4).expect("eviction frees 2 pages");
    assert_eq!(new_pages.len(), 4);
    assert_eq!(cache.total_evicted_pages(), 2);

    // Verify branch A is still fully cached, while branch B only matches the 32-token shared prefix.
    let check_a = cache.match_prefix(&seq_a);
    assert_eq!(check_a.matched_tokens, 64);
    cache.release_pages(&check_a.page_ids);

    let check_b = cache.match_prefix(&seq_b);
    assert_eq!(check_b.matched_tokens, 32);
    cache.release_pages(&check_b.page_ids);

    // Release untracked `new_pages` -> they return directly to free pool.
    cache.release_pages(&new_pages);
    assert_eq!(cache.free_page_count(), 4);
    assert!(cache.prefix_cache_hit_ratio() > 0.5);
    assert!(cache.request_hit_ratio() > 0.5);

    // Verify sibling nodes that diverge inside the first page (same first token) coexist cleanly.
    let mut cache128 = RadixPrefixCache::new(128, 4);
    let mut p1: Vec<usize> = vec![42; 128];
    let mut p2: Vec<usize> = vec![42; 128];
    p1[127] = 1;
    p2[127] = 2;
    let pg1 = cache128.allocate_pages(1).unwrap();
    let pg2 = cache128.allocate_pages(1).unwrap();
    cache128.insert_prefix(&p1, &pg1);
    cache128.insert_prefix(&p2, &pg2);
    cache128.release_pages(&pg1);
    cache128.release_pages(&pg2);
    assert_eq!(cache128.match_prefix(&p1).matched_tokens, 128);
    assert_eq!(cache128.match_prefix(&p2).matched_tokens, 128);
}

#[test]
fn test_continuous_batching_chunked_prefill_mixed_decode_and_prefix_reuse() {
    let config = SchedulerConfig {
        max_num_batched_tokens: 24,
        max_num_seqs: 4,
        page_size: 16,
        total_pages: 32,
        chunk_size: 16,
        eos_token_id: Some(9999),
    };
    let mut sched = ContinuousBatchScheduler::new(config);
    let mut backend = MockServingBackend::new(Some(9999));

    // Shared 32-token system prompt
    let shared_prefix: Vec<usize> = (1..=32).collect();

    // Req 1: Short prompt (10 tokens), decodes 5 tokens (enters Decoding quickly).
    let req_short = sched.submit(RequestSubmission {
        prompt_tokens: (500..510).collect(),
        max_new_tokens: 5,
        arrival_ms: 0,
        timeout_ms: None,
    });

    // Req 2: Long prompt (64 tokens = 4 chunks of 16), decodes 3 tokens.
    let mut long_prompt = shared_prefix.clone();
    long_prompt.extend(600..632);
    let req_long = sched.submit(RequestSubmission {
        prompt_tokens: long_prompt,
        max_new_tokens: 3,
        arrival_ms: 0,
        timeout_ms: None,
    });

    let summary1 = sched
        .run_until_empty(&mut backend, 0, 10)
        .expect("run 1 succeeds");
    assert!(summary1.steps_executed >= 4);
    assert_eq!(summary1.finished_requests, 2);
    assert_eq!(summary1.cancelled_requests, 0);
    assert_eq!(summary1.timed_out_requests, 0);
    assert_eq!(summary1.total_generated_tokens, 8);
    assert!(
        backend.saw_mixed_prefill_and_decode,
        "expected at least one batch mixing short decode and long chunked prefill"
    );
    assert!(
        backend.prefill_chunks_by_req[&req_long] >= 4,
        "64-token prompt with chunk_size=16 must take >= 4 prefill chunks"
    );
    assert_eq!(sched.request(req_short).unwrap().req_id, req_short);
    assert_eq!(
        sched.request(req_short).unwrap().state,
        RequestState::Finished
    );
    assert_eq!(
        sched.request(req_long).unwrap().state,
        RequestState::Finished
    );
    assert_eq!(sched.request(req_short).unwrap().generated_tokens.len(), 5);
    assert_eq!(sched.request(req_long).unwrap().generated_tokens.len(), 3);

    // Req 3: Reuses the 32-token shared prefix + 16 new tokens (48 total).
    // With prefix cache hit, only the 16 uncached tokens should be prefilled (1 chunk!).
    let mut reuse_prompt = shared_prefix;
    reuse_prompt.extend(700..716);
    let req_reuse = sched.submit(RequestSubmission {
        prompt_tokens: reuse_prompt,
        max_new_tokens: 2,
        arrival_ms: 200,
        timeout_ms: None,
    });

    let summary2 = sched
        .run_until_empty(&mut backend, 200, 10)
        .expect("run 2 succeeds");
    assert_eq!(summary2.finished_requests, 3);
    let rec_reuse = sched.request(req_reuse).unwrap();
    assert_eq!(rec_reuse.matched_prefix_tokens, 32);
    assert_eq!(
        backend.prefill_chunks_by_req[&req_reuse], 1,
        "prefix cache hit should reduce 48-token prefill to 1 chunk of 16 tokens"
    );
    assert!(sched.prefix_cache().prefix_cache_hit_ratio() > 0.0);
    assert_eq!(sched.prefix_cache().active_page_count(), 0);
}

#[test]
fn test_scheduler_cancel_and_timeout() {
    let config = SchedulerConfig {
        max_num_batched_tokens: 16,
        max_num_seqs: 4,
        page_size: 16,
        total_pages: 16,
        chunk_size: 16,
        eos_token_id: None,
    };
    let mut sched = ContinuousBatchScheduler::new(config);
    let mut backend = MockServingBackend::new(None);

    let req_cancel_running = sched.submit(RequestSubmission {
        prompt_tokens: (1..=48).collect(),
        max_new_tokens: 5,
        arrival_ms: 0,
        timeout_ms: None,
    });
    let req_timeout = sched.submit(RequestSubmission {
        prompt_tokens: (100..=115).collect(),
        max_new_tokens: 10,
        arrival_ms: 0,
        timeout_ms: Some(25),
    });
    let req_cancel_waiting = sched.submit(RequestSubmission {
        prompt_tokens: (200..=215).collect(),
        max_new_tokens: 4,
        arrival_ms: 0,
        timeout_ms: None,
    });

    // Step 1 at t=0: req_cancel_running consumes the 16-token budget (first chunk).
    let b1 = sched.step_schedule(0);
    assert_eq!(b1.entries.len(), 1);
    assert_eq!(b1.entries[0].req_id, req_cancel_running);
    let o1 = backend.execute_batch(&b1).unwrap();
    sched.commit_step(&b1, &o1, 10);
    assert!(sched
        .request(req_cancel_running)
        .unwrap()
        .state
        .is_running());
    assert_eq!(
        sched.request(req_cancel_running).unwrap().state,
        RequestState::Prefilling { offset: 16 }
    );
    assert!(sched.prefix_cache().active_page_count() >= 1);

    // Cancel running request and waiting request; verify KV pages are freed immediately.
    assert!(sched.cancel(req_cancel_running));
    assert_eq!(
        sched.request(req_cancel_running).unwrap().state,
        RequestState::Cancelled
    );
    assert!(
        !sched.cancel(req_cancel_running),
        "double cancel returns false"
    );

    assert!(sched.cancel(req_cancel_waiting));
    assert_eq!(
        sched.request(req_cancel_waiting).unwrap().state,
        RequestState::Cancelled
    );
    assert_eq!(sched.prefix_cache().active_page_count(), 0);

    // Advance time to t=30 -> req_timeout (deadline=25) must expire.
    let expired = sched.expire_timed_out(30);
    assert_eq!(expired, vec![req_timeout]);
    assert_eq!(
        sched.request(req_timeout).unwrap().state,
        RequestState::TimedOut
    );
    assert!(!sched.has_pending_work());
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.waiting_count(), 0);
}

#[test]
fn test_scheduler_kv_page_exhaustion_preemption() {
    // Tight KV pool: only 4 physical pages (64 tokens total capacity).
    let config = SchedulerConfig {
        max_num_batched_tokens: 64,
        max_num_seqs: 4,
        page_size: 16,
        total_pages: 4,
        chunk_size: 32,
        eos_token_id: None,
    };
    let mut sched = ContinuousBatchScheduler::new(config);
    let mut backend = MockServingBackend::new(None);

    // Each request starts with a 31-token prompt (2 pages) and generates 3 tokens -> reaches 34
    // tokens (3 pages needed!). Together they start with 2 + 2 = 4 pages (full pool), then when
    // req1 needs its 3rd page during decoding, req2 must be preempted to Waiting!
    let r1 = sched.submit(RequestSubmission {
        prompt_tokens: (1..=31).collect(),
        max_new_tokens: 3,
        arrival_ms: 0,
        timeout_ms: None,
    });
    let r2 = sched.submit(RequestSubmission {
        prompt_tokens: (1001..=1031).collect(),
        max_new_tokens: 3,
        arrival_ms: 0,
        timeout_ms: None,
    });

    let summary = sched
        .run_until_empty(&mut backend, 0, 10)
        .expect("preemption resolves KV exhaustion cleanly");

    assert_eq!(summary.finished_requests, 2);
    assert!(
        summary.total_preemptions >= 1,
        "expected at least one preemption under 4-page KV pool pressure"
    );
    assert_eq!(sched.request(r1).unwrap().state, RequestState::Finished);
    assert_eq!(sched.request(r2).unwrap().state, RequestState::Finished);
    assert_eq!(sched.request(r1).unwrap().generated_tokens.len(), 3);
    assert_eq!(sched.request(r2).unwrap().generated_tokens.len(), 3);
    assert!(
        sched.request(r2).unwrap().preempt_count >= 1
            || sched.request(r1).unwrap().preempt_count >= 1
    );
    assert_eq!(sched.prefix_cache().active_page_count(), 0);
}

#[test]
fn test_prometheus_metrics_format() {
    let config = SchedulerConfig {
        max_num_batched_tokens: 32,
        max_num_seqs: 2,
        page_size: 16,
        total_pages: 16,
        chunk_size: 16,
        eos_token_id: None,
    };
    let mut sched = ContinuousBatchScheduler::new(config);
    let mut backend = MockServingBackend::new(None);

    sched.submit(RequestSubmission {
        prompt_tokens: (1..=32).collect(),
        max_new_tokens: 4,
        arrival_ms: 100,
        timeout_ms: None,
    });
    sched.run_until_empty(&mut backend, 100, 15).unwrap();

    // Submit a second request reusing the cached 32-token prefix so prefix_cache_hit_ratio > 0.
    let mut second_prompt: Vec<usize> = (1..=32).collect();
    second_prompt.extend(50..66);
    sched.submit(RequestSubmission {
        prompt_tokens: second_prompt,
        max_new_tokens: 3,
        arrival_ms: 200,
        timeout_ms: None,
    });
    sched.run_until_empty(&mut backend, 200, 15).unwrap();

    let metrics = sched.metrics();
    let text = metrics.render_prometheus();
    println!("--- Prometheus /metrics output ---\n{text}---");

    // Verify prefix_cache_mut() can explicitly evict cached pages when needed.
    assert!(sched.prefix_cache_mut().evict_lru(1) >= 1);

    let expected_metrics = [
        ("voltasass_requests_running", "gauge"),
        ("voltasass_requests_waiting", "gauge"),
        ("voltasass_tokens_generated_total", "counter"),
        ("voltasass_kv_cache_usage_ratio", "gauge"),
        ("voltasass_prefix_cache_hit_ratio", "gauge"),
        ("voltasass_ttft_ms_avg", "gauge"),
        ("voltasass_tpot_ms_avg", "gauge"),
    ];

    for (name, kind) in expected_metrics {
        assert!(
            text.contains(&format!("# HELP {name} ")),
            "missing HELP for {name}"
        );
        assert!(
            text.contains(&format!("# TYPE {name} {kind}\n")),
            "missing TYPE {kind} for {name}"
        );
        let value_line = text
            .lines()
            .find(|line| line.starts_with(&format!("{name} ")))
            .unwrap_or_else(|| panic!("missing value line for {name}"));
        let val: f64 = value_line
            .split_whitespace()
            .nth(1)
            .expect("metric value token")
            .parse()
            .expect("numeric metric value");
        assert!(
            val.is_finite() && val >= 0.0,
            "invalid value for {name}: {val}"
        );
    }

    assert_eq!(metrics.requests_running, 0);
    assert_eq!(metrics.requests_waiting, 0);
    assert_eq!(metrics.tokens_generated_total, 7);
    assert!(metrics.ttft_ms_avg > 0.0);
    assert!(metrics.tpot_ms_avg > 0.0);
}

fn temp_snapshot_path(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "voltasass_poc_serving_{}_{}.vskv",
        tag,
        std::process::id()
    ));
    p
}

#[test]
fn test_kv_session_snapshot_roundtrip_and_tamper_detection() {
    // 1. FP16 roundtrip
    let fp16_path = temp_snapshot_path("fp16");
    let fp16_words: Vec<u16> = vec![0x3c00, 0x4000, 0xc200, 0x0000, 0x3555, 0x7bff];
    let snap_fp16 = KvSessionSnapshot::new_fp16(vec![10, 20, 30, 40], 24, 8, 128, &fp16_words);
    snap_fp16.save_to_file(&fp16_path).expect("save fp16");
    let bytes = fs::read(&fp16_path).unwrap();
    let trailer = bytes[bytes.len() - 32..]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(
        trailer,
        "b06bf8e2e4c95136ae8c89068d7c37822db7c200405335e0ed62a00a4ea2e234"
    );
    let loaded_fp16 = KvSessionSnapshot::load_from_file(&fp16_path).expect("load fp16");
    assert_eq!(loaded_fp16, snap_fp16);
    assert_eq!(loaded_fp16.kv_format, KvFormat::Fp16);
    assert_eq!(loaded_fp16.payload_as_fp16_bits().unwrap(), fp16_words);

    // 2. FP32 roundtrip
    let fp32_path = temp_snapshot_path("fp32");
    let fp32_vals: Vec<f32> = vec![0.0, 1.0, -2.5, 3.1415927, 42.0];
    let snap_fp32 = KvSessionSnapshot::new_fp32(vec![1, 2, 3], 32, 4, 64, &fp32_vals);
    snap_fp32.save_to_file(&fp32_path).expect("save fp32");
    let loaded_fp32 = KvSessionSnapshot::load_from_file(&fp32_path).expect("load fp32");
    assert_eq!(loaded_fp32, snap_fp32);
    assert_eq!(loaded_fp32.kv_format, KvFormat::Fp32);
    assert_eq!(loaded_fp32.payload_as_fp32().unwrap(), fp32_vals);

    // 3. Tamper detection: flip 1 bit in payload
    let tamper_payload_path = temp_snapshot_path("tamper_payload");
    fs::copy(&fp16_path, &tamper_payload_path).unwrap();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tamper_payload_path)
            .unwrap();
        let meta_len = f.metadata().unwrap().len();
        // Flip a byte right before the 32-byte SHA-256 trailer (inside payload).
        let target_pos = meta_len - 34;
        f.seek(SeekFrom::Start(target_pos)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x01;
        f.seek(SeekFrom::Start(target_pos)).unwrap();
        f.write_all(&b).unwrap();
    }
    let err = KvSessionSnapshot::load_from_file(&tamper_payload_path).unwrap_err();
    assert!(
        matches!(err, SnapshotError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch on payload bit flip, got {err:?}"
    );

    // 4. Tamper detection: flip 1 bit in header (`num_layers`)
    let tamper_hdr_path = temp_snapshot_path("tamper_hdr");
    fs::copy(&fp32_path, &tamper_hdr_path).unwrap();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tamper_hdr_path)
            .unwrap();
        f.seek(SeekFrom::Start(12)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x80;
        f.seek(SeekFrom::Start(12)).unwrap();
        f.write_all(&b).unwrap();
    }
    let err = KvSessionSnapshot::load_from_file(&tamper_hdr_path).unwrap_err();
    assert!(
        matches!(err, SnapshotError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch on header tamper, got {err:?}"
    );

    // 5. Tamper detection: truncated file
    let trunc_path = temp_snapshot_path("truncated");
    fs::write(&trunc_path, b"VSKV\x01\x00\x00\x00").unwrap();
    let err = KvSessionSnapshot::load_from_file(&trunc_path).unwrap_err();
    assert!(
        matches!(err, SnapshotError::Truncated { .. }),
        "expected Truncated error, got {err:?}"
    );

    // Clean up temporary files
    for p in [
        &fp16_path,
        &fp32_path,
        &tamper_payload_path,
        &tamper_hdr_path,
        &trunc_path,
    ] {
        let _ = fs::remove_file(p);
    }
}

#[test]
fn external_sessions_release_accounting_and_keep_exact_prefix_lengths() {
    let mut scheduler = ContinuousBatchScheduler::new(SchedulerConfig {
        max_num_batched_tokens: 4,
        max_num_seqs: 2,
        page_size: 4,
        total_pages: 4,
        chunk_size: 4,
        eos_token_id: None,
    });
    let first = scheduler.enqueue_session(0, None);
    let second = scheduler.enqueue_session(1, Some(4));
    assert!(scheduler.start_session(first));
    assert!(scheduler.step_schedule(4).is_empty());
    assert_eq!(
        (
            scheduler.metrics().requests_running,
            scheduler.metrics().requests_waiting
        ),
        (1, 1)
    );
    assert_eq!(scheduler.expire_timed_out(5), [second]);
    assert!(scheduler.cancel(first));
    assert!(!scheduler.cancel(first));
    scheduler.retire_session(first);
    scheduler.retire_session(second);
    assert!(scheduler.request(first).is_none());
    scheduler.prefix_cache_mut().record_session_match(7, 0);
    scheduler.prefix_cache_mut().record_session_match(5, 3);
    assert_eq!(scheduler.prefix_cache().request_hit_ratio(), 0.5);
    assert_eq!(scheduler.metrics().prefix_cache_hit_ratio, 0.25);
}

fn small_scheduler(total_pages: usize) -> ContinuousBatchScheduler {
    ContinuousBatchScheduler::new(SchedulerConfig {
        max_num_batched_tokens: 16,
        max_num_seqs: 4,
        page_size: 2,
        total_pages,
        chunk_size: 4,
        eos_token_id: None,
    })
}

fn submission(
    tokens: &[usize],
    max_new_tokens: usize,
    timeout_ms: Option<u64>,
) -> RequestSubmission {
    RequestSubmission {
        prompt_tokens: tokens.to_vec(),
        max_new_tokens,
        arrival_ms: 0,
        timeout_ms,
    }
}

#[test]
fn intrinsic_capacity_failures_leave_room_for_followers() {
    let mut sched = small_scheduler(1);
    let oversized = sched.submit(submission(&[1, 2, 3], 1, None));
    assert_eq!(sched.waiting_count(), 0);
    let overflow = sched.submit(submission(&[1, 2], 2, None));
    let follower = sched.submit(submission(&[3], 1, None));
    let summary = sched
        .run_until_empty(&mut MockServingBackend::new(None), 0, 1)
        .unwrap();
    assert_eq!(summary.failed_requests, 2);
    for id in [oversized, overflow] {
        let req = sched.request(id).unwrap();
        assert_eq!(req.state, RequestState::Failed);
        assert!(req.kv_pages.is_empty());
    }
    assert_eq!(
        sched.request(follower).unwrap().state,
        RequestState::Finished
    );
    assert_eq!(sched.prefix_cache().active_page_count(), 0);
}

#[test]
fn only_matching_backend_ack_releases_in_flight_pages() {
    for abort in [false, true] {
        let mut sched = small_scheduler(2);
        let cancelled = sched.submit(submission(&[1], 1, None));
        let expired = sched.submit(submission(&[2], 1, Some(5)));
        let batch = sched.step_schedule(0);
        assert_eq!(batch.entries.len(), 2);
        assert!(sched.cancel(cancelled));
        let next = sched.submit(submission(&[3], 1, None));
        let busy = sched.step_schedule(5);
        assert_eq!(busy.timed_out_ids, [expired]);
        assert!(busy.is_empty());
        assert!(!sched.abort_batch(&busy));
        assert!(!sched.commit_batch(&busy, &[], 5));
        assert!(sched.prefix_cache_mut().allocate_pages(1).is_none());
        assert!(if abort {
            sched.abort_batch(&batch)
        } else {
            sched.commit_batch(&batch, &[], 5)
        });
        assert_eq!(sched.prefix_cache().active_page_count(), 0);
        let fresh = sched.step_schedule(5);
        assert_eq!(fresh.entries[0].req_id, next);
        assert!(!sched.commit_batch(&batch, &[], 6));
        assert!(!sched.abort_batch(&batch));
        assert!(sched.abort_batch(&fresh));
        assert_eq!(sched.request(next).unwrap().state, RequestState::Failed);
    }
}

#[test]
fn exact_prefix_rebuilds_final_page_privately() {
    let mut sched = small_scheduler(4);
    let tokens = [1, 2, 3, 4];
    let cached = sched.prefix_cache_mut().allocate_pages(2).unwrap();
    sched.prefix_cache_mut().insert_prefix(&tokens, &cached);
    sched.prefix_cache_mut().release_pages(&cached);
    for _ in 0..2 {
        sched.submit(submission(&tokens, 1, None));
    }
    let batch = sched.step_schedule(0);
    assert_eq!(batch.entries.len(), 2);
    for entry in &batch.entries {
        assert_eq!(entry.input_tokens, [3, 4]);
        assert_eq!(entry.token_offset, 2);
        assert_eq!(entry.kv_pages[0], cached[0]);
        assert_ne!(entry.kv_pages[1], cached[1]);
        assert_eq!(
            sched.request(entry.req_id).unwrap().matched_prefix_tokens,
            2
        );
    }
    assert_ne!(batch.entries[0].kv_pages[1], batch.entries[1].kv_pages[1]);
}

#[test]
fn commit_at_deadline_discards_token_and_telemetry() {
    let mut sched = small_scheduler(1);
    let id = sched.submit(submission(&[1, 2], 1, Some(5)));
    let batch = sched.step_schedule(0);
    sched.commit_step(
        &batch,
        &[StepOutput {
            req_id: id,
            next_token: Some(3),
        }],
        5,
    );
    let req = sched.request(id).unwrap();
    assert_eq!(req.state, RequestState::TimedOut);
    assert!(req.generated_tokens.is_empty());
    assert!(req.first_token_ms.is_none());
    assert_eq!(sched.prefix_cache().free_page_count(), 1);
    assert_eq!(sched.metrics().tokens_generated_total, 0);
}

#[test]
fn backend_error_retires_only_the_issued_batch() {
    struct Broken;
    impl BatchStepBackend for Broken {
        fn execute_batch(&mut self, _: &ScheduledBatch) -> Result<Vec<StepOutput>, String> {
            Err("backend stopped".into())
        }
    }
    let mut sched = small_scheduler(1);
    let failed = sched.submit(submission(&[1, 2], 1, None));
    let follower = sched.submit(submission(&[3], 1, None));
    assert_eq!(
        sched.run_until_empty(&mut Broken, 0, 1).unwrap_err(),
        "backend stopped"
    );
    assert_eq!(sched.request(failed).unwrap().state, RequestState::Failed);
    assert_eq!(sched.prefix_cache().free_page_count(), 1);
    assert_eq!(
        sched.request(follower).unwrap().state,
        RequestState::Waiting
    );
    assert_eq!(
        sched
            .run_until_empty(&mut MockServingBackend::new(None), 1, 1)
            .unwrap()
            .finished_requests,
        1
    );
}

#[test]
fn invalid_prefix_insertions_are_atomic() {
    let mut cache = RadixPrefixCache::new(1, 3);
    let p = cache.allocate_pages(2).unwrap();
    cache.insert_prefix(&[1], &p[..1]);
    for invalid in [[p[1], 2], [p[1], usize::MAX], [p[1], p[1]], [p[1], p[0]]] {
        assert_eq!(cache.insert_prefix(&[2, 3], &invalid), invalid);
        assert_eq!(cache.match_prefix(&[2, 3]).matched_tokens, 0);
    }
    assert!(cache.insert_prefix(&[1, 2], &p).is_empty());
    cache.release_pages(&p);
    assert_eq!(cache.evict_lru(3), 2);
    assert_eq!(cache.free_page_count(), 3);
}

#[test]
fn snapshot_header_lengths_checked_before_body_or_checksum() {
    let path = temp_snapshot_path("header_bounds");
    KvSessionSnapshot::new_fp16(vec![1], 1, 1, 1, &[2])
        .save_to_file(&path)
        .unwrap();
    assert!(matches!(
        KvSessionSnapshot::load_bounded(&path, 0, 2),
        Err(SnapshotError::ValueOutOfRange)
    ));
    assert!(matches!(
        KvSessionSnapshot::load_bounded(&path, 1, 1),
        Err(SnapshotError::ValueOutOfRange)
    ));
    let original = fs::read(&path).unwrap();
    for (at, value) in [(24, u64::MAX), (32, u64::MAX), (24, 1u64 << 32), (32, 8)] {
        let mut malformed = original.clone();
        malformed[at..at + 8].copy_from_slice(&value.to_le_bytes());
        fs::write(&path, malformed).unwrap();
        assert!(matches!(
            KvSessionSnapshot::load_from_file(&path),
            Err(SnapshotError::LengthMismatch { .. } | SnapshotError::ValueOutOfRange)
        ));
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn snapshot_token_ids_preserve_their_full_wire_width() {
    let path = temp_snapshot_path("wide_token");
    KvSessionSnapshot::new_fp16(vec![0], 1, 1, 1, &[])
        .save_to_file(&path)
        .unwrap();
    let mut bytes = fs::read(&path).unwrap();
    let id = 0x1_0000_0001u64;
    bytes[40..48].copy_from_slice(&id.to_le_bytes());
    let checksum = voltasass_pack::sha256::sha256_hex(&bytes[..48]);
    for (i, byte) in bytes[48..].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&checksum[2 * i..2 * i + 2], 16).unwrap();
    }
    fs::write(&path, bytes).unwrap();
    let loaded = KvSessionSnapshot::load_from_file(&path);
    match usize::try_from(id) {
        Ok(value) => assert_eq!(loaded.unwrap().committed_tokens, [value]),
        Err(_) => assert!(matches!(loaded, Err(SnapshotError::ValueOutOfRange))),
    }
    fs::remove_file(path).unwrap();
}
