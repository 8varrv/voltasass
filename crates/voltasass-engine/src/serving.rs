//! Serving and scheduling for single-GPU backends.
//!
//! Includes:
//! - [`RadixPrefixCache`]: RadixAttention-style multi-request paged KV prefix cache with
//!   reference counting and leaf-first LRU eviction.
//! - [`ContinuousBatchScheduler`]: Iteration-level continuous batching with chunked prefill,
//!   KV-page exhaustion preemption, cancellation, and timeout handling.
//! - [`PrometheusMetrics`]: Prometheus text exposition renderer for `/metrics`.
//! - [`KvSessionSnapshot`]: Binary KV session save/load with SHA-256 integrity verification.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use voltasass_pack::sha256::Sha256;

// ============================================================================
// 1. RadixPrefixCache (RadixAttention-style paged KV prefix cache)
// ============================================================================

/// Result of a longest-prefix lookup in [`RadixPrefixCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Number of tokens matched (always a multiple of `page_size`).
    pub matched_tokens: usize,
    /// Physical KV page IDs corresponding to the matched prefix (ref-counted / pinned).
    pub page_ids: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RadixNode {
    parent: Option<usize>,
    /// Tokens stored on this edge; invariant: `tokens.len() == pages.len() * page_size`.
    tokens: Vec<usize>,
    /// Physical KV page IDs corresponding 1-to-1 with `tokens.chunks_exact(page_size)`.
    pages: Vec<usize>,
    /// Child edges keyed by the first page (`page_size` tokens) of the child's edge.
    children: HashMap<Vec<usize>, usize>,
    /// Monotonic tick of the most recent match/insert touching this node.
    last_access_tick: u64,
}

/// RadixAttention-style prefix cache managing a single-GPU physical KV page pool.
#[derive(Debug)]
pub struct RadixPrefixCache {
    page_size: usize,
    total_pages: usize,
    free_pages: Vec<usize>,
    /// Per-physical-page active reference count (pinned by in-flight requests).
    page_ref_counts: Vec<usize>,
    /// Arena of radix tree nodes; index `0` is always the root node.
    nodes: Vec<Option<RadixNode>>,
    vacant_nodes: Vec<usize>,
    cached_pages: Vec<bool>,
    /// Logical clock for LRU ordering.
    tick: u64,
    /// Statistics for hit ratio calculation.
    total_lookup_tokens: u64,
    total_matched_tokens: u64,
    total_lookups: u64,
    total_hits: u64,
    total_evicted_pages: u64,
}

impl RadixPrefixCache {
    /// Create a new prefix cache with `total_pages` physical KV pages of `page_size` tokens each.
    pub fn new(page_size: usize, total_pages: usize) -> Self {
        assert!(page_size > 0, "page_size must be > 0");
        assert!(total_pages > 0, "total_pages must be > 0");
        // Reverse so pop() allocates 0, 1, 2, ... deterministically.
        let free_pages: Vec<usize> = (0..total_pages).rev().collect();
        let root = RadixNode {
            parent: None,
            tokens: Vec::new(),
            pages: Vec::new(),
            children: HashMap::new(),
            last_access_tick: 0,
        };
        Self {
            page_size,
            total_pages,
            free_pages,
            page_ref_counts: vec![0; total_pages],
            nodes: vec![Some(root)],
            vacant_nodes: Vec::new(),
            cached_pages: vec![false; total_pages],
            tick: 0,
            total_lookup_tokens: 0,
            total_matched_tokens: 0,
            total_lookups: 0,
            total_hits: 0,
            total_evicted_pages: 0,
        }
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn used_page_count(&self) -> usize {
        self.total_pages - self.free_pages.len()
    }

    /// Number of physical pages currently pinned (`ref_count > 0`) by active requests.
    pub fn active_page_count(&self) -> usize {
        self.page_ref_counts.iter().filter(|&&c| c > 0).count()
    }

    /// Number of physical pages cached in the radix tree with `ref_count == 0` (evictable).
    pub fn evictable_page_count(&self) -> usize {
        self.used_page_count()
            .saturating_sub(self.active_page_count())
    }

    pub fn total_evicted_pages(&self) -> u64 {
        self.total_evicted_pages
    }

    /// Active reference count of a specific physical page.
    pub fn page_ref_count(&self, page_id: usize) -> usize {
        self.page_ref_counts.get(page_id).copied().unwrap_or(0)
    }

    /// Ratio of used pages (active + cached) to total pool capacity in `[0.0, 1.0]`.
    pub fn kv_cache_usage_ratio(&self) -> f64 {
        self.used_page_count() as f64 / self.total_pages as f64
    }

    /// Token-weighted prefix cache hit ratio in `[0.0, 1.0]`.
    pub fn prefix_cache_hit_ratio(&self) -> f64 {
        if self.total_lookup_tokens == 0 {
            0.0
        } else {
            self.total_matched_tokens as f64 / self.total_lookup_tokens as f64
        }
    }

    pub fn lookup_count(&self) -> u64 {
        self.total_lookups
    }
    pub fn hit_count(&self) -> u64 {
        self.total_hits
    }
    pub fn matched_token_count(&self) -> u64 {
        self.total_matched_tokens
    }

    /// Request-level prefix cache hit ratio in `[0.0, 1.0]`.
    pub fn request_hit_ratio(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            self.total_hits as f64 / self.total_lookups as f64
        }
    }

    /// Record exact reuse reported by a backend that owns its KV slots.
    pub fn record_session_match(&mut self, prompt: usize, matched: usize) {
        debug_assert!(matched <= prompt);
        self.total_lookups += 1;
        self.total_lookup_tokens += prompt as u64;
        self.total_hits += u64::from(matched > 0);
        self.total_matched_tokens += matched as u64;
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(id) = self.vacant_nodes.pop() {
            self.nodes[id] = Some(node);
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Some(node));
        id
    }

    /// Longest prefix match on page boundaries.
    /// Increments `ref_count` on every matched physical page and updates LRU timestamps.
    pub fn match_prefix(&mut self, tokens: &[usize]) -> PrefixMatch {
        self.match_prefix_before(tokens, tokens.len())
    }

    fn match_prefix_before(&mut self, tokens: &[usize], end: usize) -> PrefixMatch {
        let now = self.next_tick();
        let aligned_len = (end / self.page_size) * self.page_size;
        if aligned_len == 0 {
            self.record_session_match(tokens.len(), 0);
            return PrefixMatch {
                matched_tokens: 0,
                page_ids: Vec::new(),
            };
        }

        let mut matched_pages = Vec::new();
        let mut cursor = 0usize;
        let mut node_id = 0usize;

        while cursor < aligned_len {
            let page_key = &tokens[cursor..cursor + self.page_size];
            let child_id = match self.nodes[node_id]
                .as_ref()
                .and_then(|n| n.children.get(page_key).copied())
            {
                Some(id) => id,
                None => break,
            };

            let (common_pages, edge_pages) = {
                let child = self.nodes[child_id].as_ref().expect("valid child node");
                let max_cmp = (aligned_len - cursor).min(child.tokens.len());
                let mut common_toks = 0usize;
                while common_toks < max_cmp
                    && child.tokens[common_toks] == tokens[cursor + common_toks]
                {
                    common_toks += 1;
                }
                (common_toks / self.page_size, child.pages.len())
            };

            if common_pages == 0 {
                break;
            }

            // If we matched strictly less than the full edge, split the edge at `common_pages`
            // so the matched prefix has its own node and accurate LRU timestamp.
            if common_pages < edge_pages {
                self.split_node(child_id, common_pages);
            }

            {
                let child = self.nodes[child_id].as_mut().expect("valid child node");
                child.last_access_tick = now;
                for &p in &child.pages {
                    self.page_ref_counts[p] += 1;
                    matched_pages.push(p);
                }
            }

            cursor += common_pages * self.page_size;
            node_id = child_id;
        }

        let matched_tokens = matched_pages.len() * self.page_size;
        self.record_session_match(tokens.len(), matched_tokens);

        PrefixMatch {
            matched_tokens,
            page_ids: matched_pages,
        }
    }

    /// Split `node_id` after `split_pages` pages:
    /// `node_id` keeps `[0..split_pages]`, and a new child holds `[split_pages..]`.
    fn split_node(&mut self, node_id: usize, split_pages: usize) -> usize {
        let split_toks = split_pages * self.page_size;
        let (tail_tokens, tail_pages, old_children, last_tick) = {
            let node = self.nodes[node_id].as_mut().expect("node exists");
            let tail_tokens = node.tokens.split_off(split_toks);
            let tail_pages = node.pages.split_off(split_pages);
            let old_children = std::mem::take(&mut node.children);
            let last_tick = node.last_access_tick;
            (tail_tokens, tail_pages, old_children, last_tick)
        };

        let first_tail_page = tail_tokens[..self.page_size].to_vec();
        let new_child_id = self.alloc_node(RadixNode {
            parent: Some(node_id),
            tokens: tail_tokens,
            pages: tail_pages,
            children: old_children,
            last_access_tick: last_tick,
        });

        // Reparent grand-children to `new_child_id`.
        let grand_children: Vec<usize> = self.nodes[new_child_id]
            .as_ref()
            .unwrap()
            .children
            .values()
            .copied()
            .collect();
        for gc in grand_children {
            if let Some(gc_node) = self.nodes[gc].as_mut() {
                gc_node.parent = Some(new_child_id);
            }
        }

        self.nodes[node_id]
            .as_mut()
            .unwrap()
            .children
            .insert(first_tail_page, new_child_id);

        new_child_id
    }

    /// Insert a sequence of full pages (`tokens.len() >= pages.len() * page_size`) into the radix tree.
    ///
    /// Returns the list of physical pages that were redundant (already present in the tree under the
    /// same prefix) so the caller can release/rebind if needed, and updates LRU timestamps.
    /// An invalid mapping is rejected atomically and all candidate pages are returned unused.
    pub fn insert_prefix(&mut self, tokens: &[usize], pages: &[usize]) -> Vec<usize> {
        let full_pages = (tokens.len() / self.page_size).min(pages.len());
        if full_pages == 0 {
            return Vec::new();
        }
        // A cached handle may only appear at its existing logical prefix. Validate the
        // entire mapping before changing even the first edge or its eviction timestamp.
        let candidates = &pages[..full_pages];
        let mut seen = HashSet::with_capacity(full_pages);
        let mut children_of = Some(0);
        let mut edge = None;
        for (&p, key) in candidates.iter().zip(tokens.chunks_exact(self.page_size)) {
            if self.page_ref_count(p) == 0 || !seen.insert(p) {
                return candidates.to_vec();
            }
            if edge.is_none() {
                edge = children_of.take().and_then(|id: usize| {
                    self.nodes[id]
                        .as_ref()?
                        .children
                        .get(key)
                        .map(|&child| (child, 0usize))
                });
            }
            let mut existing = None;
            if let Some((id, i)) = edge.take() {
                let node = self.nodes[id].as_ref().unwrap();
                let start = i * self.page_size;
                if &node.tokens[start..start + self.page_size] == key {
                    existing = Some(node.pages[i]);
                    if i + 1 == node.pages.len() {
                        children_of = Some(id);
                    } else {
                        edge = Some((id, i + 1));
                    }
                }
            }
            if self.cached_pages[p] && existing != Some(p) {
                return candidates.to_vec();
            }
        }
        let now = self.next_tick();
        let mut redundant_pages = Vec::new();
        let mut page_cursor = 0usize;
        let mut node_id = 0usize;

        while page_cursor < full_pages {
            let tok_offset = page_cursor * self.page_size;
            let page_key = &tokens[tok_offset..tok_offset + self.page_size];

            let maybe_child = self.nodes[node_id]
                .as_ref()
                .and_then(|n| n.children.get(page_key).copied());

            match maybe_child {
                None => {
                    // Attach the remaining tail as a new leaf node.
                    let rem_tokens = tokens[tok_offset..full_pages * self.page_size].to_vec();
                    let rem_pages = pages[page_cursor..full_pages].to_vec();
                    for &p in &rem_pages {
                        self.cached_pages[p] = true;
                    }
                    let key_owned = page_key.to_vec();
                    let new_id = self.alloc_node(RadixNode {
                        parent: Some(node_id),
                        tokens: rem_tokens,
                        pages: rem_pages,
                        children: HashMap::new(),
                        last_access_tick: now,
                    });
                    self.nodes[node_id]
                        .as_mut()
                        .unwrap()
                        .children
                        .insert(key_owned, new_id);
                    break;
                }
                Some(child_id) => {
                    let (common_pages, edge_pages) = {
                        let child = self.nodes[child_id].as_ref().unwrap();
                        let max_toks =
                            ((full_pages - page_cursor) * self.page_size).min(child.tokens.len());
                        let mut c = 0usize;
                        while c < max_toks && child.tokens[c] == tokens[tok_offset + c] {
                            c += 1;
                        }
                        (c / self.page_size, child.pages.len())
                    };

                    if common_pages == 0 {
                        // Divergence within the very first page of `child_id` (same first token,
                        // different subsequent token in the same page). Since edges are page-aligned,
                        // keep existing child and treat the rest as uncached (caller still owns pages).
                        break;
                    }

                    if common_pages < edge_pages {
                        self.split_node(child_id, common_pages);
                    }

                    {
                        let child = self.nodes[child_id].as_mut().unwrap();
                        child.last_access_tick = now;
                        for (i, &existing_p) in child.pages.iter().enumerate() {
                            let incoming_p = pages[page_cursor + i];
                            if incoming_p != existing_p {
                                redundant_pages.push(incoming_p);
                            }
                        }
                    }

                    page_cursor += common_pages;
                    node_id = child_id;
                }
            }
        }

        redundant_pages
    }

    /// Allocate `count` physical KV pages, automatically evicting LRU leaf nodes if needed.
    /// Each allocated page starts with `ref_count = 1`.
    pub fn allocate_pages(&mut self, count: usize) -> Option<Vec<usize>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if self.free_pages.len() < count {
            let deficit = count - self.free_pages.len();
            self.evict_lru(deficit);
        }
        if self.free_pages.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let p = self.free_pages.pop().expect("checked length");
            debug_assert_eq!(self.page_ref_counts[p], 0);
            self.page_ref_counts[p] = 1;
            out.push(p);
        }
        Some(out)
    }

    /// Decrement `ref_count` for each page in `page_ids`.
    /// Pages cached in the radix tree remain resident for future prefix reuse until evicted;
    /// pages not tracked in the radix tree are immediately returned to the free pool when their
    /// `ref_count` reaches `0`.
    pub fn release_pages(&mut self, page_ids: &[usize]) {
        for &p in page_ids {
            if p < self.total_pages && self.page_ref_counts[p] > 0 {
                self.page_ref_counts[p] -= 1;
                if self.page_ref_counts[p] == 0 && !self.cached_pages[p] {
                    self.free_pages.push(p);
                }
            }
        }
    }

    fn node_is_evictable_leaf(&self, node_id: usize) -> bool {
        if node_id == 0 {
            return false;
        }
        match self.nodes[node_id].as_ref() {
            Some(node) => {
                node.children.is_empty() && node.pages.iter().all(|&p| self.page_ref_counts[p] == 0)
            }
            None => false,
        }
    }

    /// Evict unreferenced (`ref_count == 0`) leaf nodes in LRU order until at least `needed_pages`
    /// pages are reclaimed or no evictable leaves remain. Returns the number of reclaimed pages.
    pub fn evict_lru(&mut self, needed_pages: usize) -> usize {
        let mut reclaimed = 0usize;
        while reclaimed < needed_pages {
            // Find the evictable leaf with the smallest `last_access_tick`.
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, opt)| {
                    opt.as_ref().and_then(|n| {
                        if self.node_is_evictable_leaf(id) {
                            Some((n.last_access_tick, id))
                        } else {
                            None
                        }
                    })
                })
                .min_by_key(|&(tick, id)| (tick, id));

            let Some((_, victim_id)) = victim else {
                break;
            };

            let node = self.nodes[victim_id].take().expect("victim exists");
            if let Some(parent_id) = node.parent {
                if let Some(parent) = self.nodes[parent_id].as_mut() {
                    if node.tokens.len() >= self.page_size {
                        parent.children.remove(&node.tokens[..self.page_size]);
                    }
                }
            }

            self.vacant_nodes.push(victim_id);
            for p in node.pages {
                self.cached_pages[p] = false;
                debug_assert_eq!(self.page_ref_counts[p], 0);
                self.free_pages.push(p);
                reclaimed += 1;
                self.total_evicted_pages += 1;
            }
        }
        reclaimed
    }
}

// ============================================================================
// 2. ContinuousBatchScheduler & ChunkedPrefill
// ============================================================================

/// Lifecycle state of an inference request managed by [`ContinuousBatchScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    Waiting,
    Prefilling { offset: usize },
    Decoding,
    Finished,
    Failed,
    Cancelled,
    TimedOut,
}

impl RequestState {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            RequestState::Failed
                | RequestState::Finished
                | RequestState::Cancelled
                | RequestState::TimedOut
        )
    }

    pub fn is_running(&self) -> bool {
        matches!(
            self,
            RequestState::Prefilling { .. } | RequestState::Decoding
        )
    }
}

/// Configuration for [`ContinuousBatchScheduler`].
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum total tokens (prefill chunks + decode tokens) scheduled per iteration.
    pub max_num_batched_tokens: usize,
    /// Maximum number of concurrent running sequences (prefilling + decoding).
    pub max_num_seqs: usize,
    /// Number of tokens per physical KV page (e.g. 16 or 128).
    pub page_size: usize,
    /// Total number of physical KV pages in the single-GPU V100 pool.
    pub total_pages: usize,
    /// Maximum tokens per prefill chunk (`ChunkedPrefill`).
    pub chunk_size: usize,
    /// Optional EOS token ID to terminate decoding early.
    pub eos_token_id: Option<usize>,
}

/// User-facing submission parameters for a request.
#[derive(Debug, Clone)]
pub struct RequestSubmission {
    pub prompt_tokens: Vec<usize>,
    pub max_new_tokens: usize,
    pub arrival_ms: u64,
    pub timeout_ms: Option<u64>,
}

/// Internal and inspectable record of a request in the scheduler.
#[derive(Debug, Clone)]
pub struct RequestRecord {
    pub req_id: u64,
    pub prompt_tokens: Vec<usize>,
    pub generated_tokens: Vec<usize>,
    pub max_new_tokens: usize,
    pub state: RequestState,
    pub arrival_ms: u64,
    pub timeout_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub last_token_ms: Option<u64>,
    pub kv_pages: Vec<usize>,
    pub matched_prefix_tokens: usize,
    pub preempt_count: usize,
}

impl RequestRecord {
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens.len() + self.generated_tokens.len()
    }
}

/// A single sequence entry scheduled into a batch iteration.
#[derive(Debug, Clone)]
pub struct ScheduledSeq {
    pub req_id: u64,
    pub is_prefill: bool,
    /// Starting logical token position in the sequence for this chunk/step.
    pub token_offset: usize,
    /// Number of tokens processed in this iteration (`1` for decode, `<= chunk_size` for prefill).
    pub num_tokens: usize,
    /// Token IDs fed into the model for this iteration.
    pub input_tokens: Vec<usize>,
    /// Snapshot of physical KV page IDs assigned to this sequence.
    pub kv_pages: Vec<usize>,
    /// True if this prefill chunk reaches the end of the prompt (so logits produce the first token).
    pub is_last_prefill_chunk: bool,
}

/// Batch plan produced by [`ContinuousBatchScheduler::step_schedule`].
#[derive(Debug, Clone)]
pub struct ScheduledBatch {
    pub step_id: u64,
    pub entries: Vec<ScheduledSeq>,
    pub total_tokens: usize,
    pub preempted_ids: Vec<u64>,
    pub timed_out_ids: Vec<u64>,
}

impl ScheduledBatch {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Output produced by a [`BatchStepBackend`] for one scheduled sequence.
#[derive(Debug, Clone)]
pub struct StepOutput {
    pub req_id: u64,
    /// Sampled next token. Required for decode entries and for `is_last_prefill_chunk == true`.
    pub next_token: Option<usize>,
}

/// Inference backend abstraction driven by [`ContinuousBatchScheduler::run_until_empty`].
pub trait BatchStepBackend {
    fn execute_batch(&mut self, batch: &ScheduledBatch) -> Result<Vec<StepOutput>, String>;
}

/// Summary returned by [`ContinuousBatchScheduler::run_until_empty`].
#[derive(Debug, Clone)]
pub struct RunSummary {
    pub steps_executed: u64,
    pub finished_requests: usize,
    pub failed_requests: usize,
    pub cancelled_requests: usize,
    pub timed_out_requests: usize,
    pub total_generated_tokens: u64,
    pub total_preemptions: u64,
}

/// Continuous batching scheduler with chunked prefill, RadixAttention prefix cache,
/// KV-page preemption, cancellation, timeouts, and Prometheus telemetry.
#[derive(Debug)]
pub struct ContinuousBatchScheduler {
    config: SchedulerConfig,
    prefix_cache: RadixPrefixCache,
    next_req_id: u64,
    step_id: u64,
    // Only commit metadata is retained. The caller owns the backend plan.
    in_flight: Option<(u64, BTreeMap<u64, Option<usize>>)>,
    requests: BTreeMap<u64, RequestRecord>,
    waiting_queue: VecDeque<u64>,
    running_seqs: Vec<u64>,
    session_waiting: Vec<u64>,
    session_running: Vec<u64>,
    // Telemetry accumulators
    tokens_generated_total: u64,
    ttft_sum_ms: f64,
    ttft_count: u64,
    tpot_sum_ms: f64,
    tpot_count: u64,
    total_preemptions: u64,
}

impl ContinuousBatchScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        assert!(config.max_num_batched_tokens > 0);
        assert!(config.max_num_seqs > 0);
        assert!(config.page_size > 0);
        assert!(config.total_pages > 0);
        assert!(config.chunk_size > 0);
        let prefix_cache = RadixPrefixCache::new(config.page_size, config.total_pages);
        Self {
            config,
            prefix_cache,
            next_req_id: 1,
            step_id: 0,
            in_flight: None,
            session_waiting: Vec::new(),
            session_running: Vec::new(),
            requests: BTreeMap::new(),
            waiting_queue: VecDeque::new(),
            running_seqs: Vec::new(),
            tokens_generated_total: 0,
            ttft_sum_ms: 0.0,
            ttft_count: 0,
            tpot_sum_ms: 0.0,
            tpot_count: 0,
            total_preemptions: 0,
        }
    }

    pub fn prefix_cache(&self) -> &RadixPrefixCache {
        &self.prefix_cache
    }

    pub fn prefix_cache_mut(&mut self) -> &mut RadixPrefixCache {
        &mut self.prefix_cache
    }

    pub fn request(&self, req_id: u64) -> Option<&RequestRecord> {
        self.requests.get(&req_id)
    }

    pub fn running_count(&self) -> usize {
        self.running_seqs.len() + self.session_running.len()
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting_queue.len() + self.session_waiting.len()
    }

    pub fn has_pending_work(&self) -> bool {
        self.in_flight.is_some() || !self.running_seqs.is_empty() || !self.waiting_queue.is_empty()
    }

    /// Submit a new inference request. An oversized prompt gets a terminal Failed record.
    pub fn submit(&mut self, sub: RequestSubmission) -> u64 {
        assert!(
            !sub.prompt_tokens.is_empty(),
            "prompt_tokens must not be empty"
        );
        let fits =
            sub.prompt_tokens.len().div_ceil(self.config.page_size) <= self.config.total_pages;
        let id = self.register(sub);
        if fits {
            self.waiting_queue.push_back(id);
        } else {
            self.requests.get_mut(&id).unwrap().state = RequestState::Failed;
        }
        id
    }

    /// Register a FIFO request before tokenization on an external session backend.
    pub fn enqueue_session(&mut self, arrival_ms: u64, timeout_ms: Option<u64>) -> u64 {
        let id = self.register(RequestSubmission {
            prompt_tokens: Vec::new(),
            max_new_tokens: 0,
            arrival_ms,
            timeout_ms,
        });
        self.session_waiting.push(id);
        id
    }

    /// Claim a queued request for a backend which executes the full generation.
    pub fn start_session(&mut self, id: u64) -> bool {
        let Some(index) = self.session_waiting.iter().position(|req| *req == id) else {
            return false;
        };
        self.session_waiting.remove(index);
        self.session_running.push(id);
        self.requests.get_mut(&id).unwrap().state = RequestState::Decoding;
        true
    }

    /// Retire an externally executed request and release its lifecycle record.
    pub fn retire_session(&mut self, id: u64) {
        if self
            .requests
            .get(&id)
            .is_none_or(|r| !r.prompt_tokens.is_empty())
        {
            return;
        }
        self.session_waiting.retain(|&req| req != id);
        self.session_running.retain(|&req| req != id);
        if let Some(rec) = self.requests.remove(&id) {
            self.prefix_cache.release_pages(&rec.kv_pages);
        }
    }

    fn register(&mut self, sub: RequestSubmission) -> u64 {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        let record = RequestRecord {
            req_id,
            prompt_tokens: sub.prompt_tokens,
            generated_tokens: Vec::new(),
            max_new_tokens: sub.max_new_tokens,
            state: RequestState::Waiting,
            arrival_ms: sub.arrival_ms,
            timeout_ms: sub.timeout_ms,
            first_token_ms: None,
            last_token_ms: None,
            kv_pages: Vec::new(),
            matched_prefix_tokens: 0,
            preempt_count: 0,
        };
        self.requests.insert(req_id, record);
        req_id
    }

    /// Cancel a request. Issued pages remain pinned until the backend acknowledges the batch.
    pub fn cancel(&mut self, req_id: u64) -> bool {
        self.terminate(req_id, RequestState::Cancelled)
    }

    fn terminate(&mut self, req_id: u64, state: RequestState) -> bool {
        let Some(rec) = self.requests.get_mut(&req_id) else {
            return false;
        };
        if rec.state.is_terminal() {
            return false;
        }
        rec.state = state;
        if !self
            .in_flight
            .as_ref()
            .is_some_and(|(_, entries)| entries.contains_key(&req_id))
        {
            self.prefix_cache
                .release_pages(&std::mem::take(&mut rec.kv_pages));
        }
        self.waiting_queue.retain(|&id| id != req_id);
        self.running_seqs.retain(|&id| id != req_id);
        self.session_waiting.retain(|&id| id != req_id);
        self.session_running.retain(|&id| id != req_id);
        true
    }

    /// Expire any non-terminal request whose `arrival_ms + timeout_ms <= now_ms`.
    pub fn expire_timed_out(&mut self, now_ms: u64) -> Vec<u64> {
        let mut expired = Vec::new();
        let candidate_ids: Vec<u64> = self
            .waiting_queue
            .iter()
            .chain(self.running_seqs.iter())
            .chain(self.session_waiting.iter())
            .chain(self.session_running.iter())
            .copied()
            .collect();

        for req_id in candidate_ids {
            if self.expire_request(req_id, now_ms) {
                expired.push(req_id);
            }
        }
        expired
    }

    pub fn expire_request(&mut self, id: u64, now_ms: u64) -> bool {
        let Some(rec) = self.requests.get_mut(&id) else {
            return false;
        };
        if rec.state.is_terminal()
            || !rec
                .timeout_ms
                .is_some_and(|t| rec.arrival_ms.saturating_add(t) <= now_ms)
        {
            return false;
        }
        self.terminate(id, RequestState::TimedOut)
    }

    /// Preempt the lowest-priority running sequence (other than `protected_req_id`) back to the
    /// front of the waiting queue, releasing its KV pages to relieve memory pressure.
    fn preempt_victim(&mut self, protected_req_id: u64, scheduled: &[ScheduledSeq]) -> Option<u64> {
        let pos = self
            .running_seqs
            .iter()
            .rposition(|&id| id != protected_req_id && !scheduled.iter().any(|e| e.req_id == id))?;
        let victim_id = self.running_seqs.remove(pos);
        if let Some(rec) = self.requests.get_mut(&victim_id) {
            // Preserve any full prompt/generated pages already computed by caching them in the radix
            // tree if complete, or simply release them so pages become immediately reclaimable.
            let pages = std::mem::take(&mut rec.kv_pages);
            self.prefix_cache.release_pages(&pages);
            rec.state = RequestState::Waiting;
            rec.preempt_count += 1;
            self.total_preemptions += 1;
        }
        self.waiting_queue.push_front(victim_id);
        Some(victim_id)
    }

    /// Ensure `req_id` owns at least `needed_pages` physical KV pages, preempting lower-priority
    /// running requests if the page pool is exhausted.
    fn ensure_pages_with_preemption(
        &mut self,
        req_id: u64,
        needed_pages: usize,
        scheduled: &[ScheduledSeq],
        preempted_ids: &mut Vec<u64>,
    ) -> bool {
        if needed_pages > self.config.total_pages {
            self.terminate(req_id, RequestState::Failed);
            return false;
        }
        let current_pages = self
            .requests
            .get(&req_id)
            .map(|r| r.kv_pages.len())
            .unwrap_or(0);
        if current_pages >= needed_pages {
            return true;
        }
        let deficit = needed_pages - current_pages;
        loop {
            if let Some(new_pages) = self.prefix_cache.allocate_pages(deficit) {
                if let Some(rec) = self.requests.get_mut(&req_id) {
                    rec.kv_pages.extend(new_pages);
                }
                return true;
            }
            if let Some(victim_id) = self.preempt_victim(req_id, scheduled) {
                preempted_ids.push(victim_id);
            } else {
                return false;
            }
        }
    }

    /// An unacknowledged batch prevents further dispatch; repeated calls return empty plans.
    /// Build the next iteration batch under `max_num_batched_tokens` and `max_num_seqs`.
    pub fn step_schedule(&mut self, now_ms: u64) -> ScheduledBatch {
        self.step_id += 1;
        let timed_out_ids = self.expire_timed_out(now_ms);
        if self.in_flight.is_some() {
            return ScheduledBatch {
                step_id: self.step_id,
                entries: vec![],
                total_tokens: 0,
                preempted_ids: vec![],
                timed_out_ids,
            };
        }
        let mut preempted_ids = Vec::new();
        let mut entries = Vec::new();
        let mut remaining_tokens = self.config.max_num_batched_tokens;
        let page_size = self.config.page_size;

        // Phase 1: Running Decoding requests first (1 token each, latency sensitive).
        let decode_ids: Vec<u64> = self
            .running_seqs
            .iter()
            .copied()
            .filter(|id| {
                self.requests
                    .get(id)
                    .is_some_and(|r| r.state == RequestState::Decoding)
            })
            .collect();

        for req_id in decode_ids {
            if remaining_tokens == 0 {
                break;
            }
            // Could have been preempted by an earlier sequence in this very step.
            if !self.running_seqs.contains(&req_id) {
                continue;
            }
            let total_len = self.requests[&req_id].total_tokens();
            // The input is the last sampled token. Its prediction has no KV yet.
            let needed_pages = total_len.div_ceil(page_size);
            if !self.ensure_pages_with_preemption(
                req_id,
                needed_pages,
                &entries,
                &mut preempted_ids,
            ) {
                // Even after preempting all other running requests, pages are insufficient.
                continue;
            }
            let rec = &self.requests[&req_id];
            let last_tok = rec
                .generated_tokens
                .last()
                .copied()
                .unwrap_or_else(|| *rec.prompt_tokens.last().unwrap());
            entries.push(ScheduledSeq {
                req_id,
                is_prefill: false,
                token_offset: total_len.saturating_sub(1),
                num_tokens: 1,
                input_tokens: vec![last_tok],
                kv_pages: rec.kv_pages.clone(),
                is_last_prefill_chunk: false,
            });
            remaining_tokens -= 1;
        }

        // Phase 2: Running Prefilling requests (ChunkedPrefill continuation).
        let prefill_ids: Vec<u64> = self
            .running_seqs
            .iter()
            .copied()
            .filter(|id| {
                self.requests
                    .get(id)
                    .is_some_and(|r| matches!(r.state, RequestState::Prefilling { .. }))
            })
            .collect();

        for req_id in prefill_ids {
            if remaining_tokens == 0 {
                break;
            }
            if !self.running_seqs.contains(&req_id) {
                continue;
            }
            let (offset, full_context) = {
                let rec = &self.requests[&req_id];
                match rec.state {
                    RequestState::Prefilling { offset } => {
                        let mut ctx = rec.prompt_tokens.clone();
                        ctx.extend_from_slice(&rec.generated_tokens);
                        (offset, ctx)
                    }
                    _ => continue,
                }
            };
            let target_len = full_context.len();
            let chunk = (target_len.saturating_sub(offset))
                .min(self.config.chunk_size)
                .min(remaining_tokens);
            if chunk == 0 {
                continue;
            }
            let needed_pages = (offset + chunk).div_ceil(page_size);
            if !self.ensure_pages_with_preemption(
                req_id,
                needed_pages,
                &entries,
                &mut preempted_ids,
            ) {
                continue;
            }
            let rec = &self.requests[&req_id];
            entries.push(ScheduledSeq {
                req_id,
                is_prefill: true,
                token_offset: offset,
                num_tokens: chunk,
                input_tokens: full_context[offset..offset + chunk].to_vec(),
                kv_pages: rec.kv_pages.clone(),
                is_last_prefill_chunk: offset + chunk == target_len,
            });
            remaining_tokens -= chunk;
        }

        // Phase 3: Admit Waiting requests up to `max_num_seqs` and remaining token budget.
        while remaining_tokens > 0 && self.running_seqs.len() < self.config.max_num_seqs {
            let Some(&req_id) = self.waiting_queue.front() else {
                break;
            };
            let (prompt_tokens, generated_tokens) = {
                let rec = &self.requests[&req_id];
                (rec.prompt_tokens.clone(), rec.generated_tokens.clone())
            };

            // If this request was previously preempted after generating tokens, treat
            // `prompt + generated` as the prefix to recompute/match.
            let mut full_context = prompt_tokens.clone();
            full_context.extend_from_slice(&generated_tokens);

            if full_context.len().div_ceil(page_size) > self.config.total_pages {
                self.terminate(req_id, RequestState::Failed);
                continue;
            }
            // The last input produces logits. Recompute its entire page in private KV.
            let prefix_match = self
                .prefix_cache
                .match_prefix_before(&full_context, full_context.len() - 1);
            let start_offset = prefix_match.matched_tokens;

            let chunk = (full_context.len() - start_offset)
                .min(self.config.chunk_size)
                .min(remaining_tokens);
            let needed_pages = (start_offset + chunk).div_ceil(page_size);
            let extra_pages = needed_pages.saturating_sub(prefix_match.page_ids.len());

            let allocated = match self.prefix_cache.allocate_pages(extra_pages) {
                Some(p) => p,
                None => {
                    // Roll back prefix ref-counts and stop admitting for this step.
                    self.prefix_cache.release_pages(&prefix_match.page_ids);
                    break;
                }
            };

            self.waiting_queue.pop_front();
            let mut kv_pages = prefix_match.page_ids;
            kv_pages.extend(allocated);

            let rec = self.requests.get_mut(&req_id).unwrap();
            rec.matched_prefix_tokens = prefix_match.matched_tokens;
            rec.kv_pages = kv_pages.clone();
            // Store combined tokens in prompt_tokens if resuming from preemption with generated tokens
            // so `Prefilling { offset }` tracks cleanly; keep `generated_tokens` intact by tracking
            // total context length.
            let input_slice = full_context[start_offset..start_offset + chunk].to_vec();
            let is_last = start_offset + chunk == full_context.len();
            rec.state = RequestState::Prefilling {
                offset: start_offset,
            };
            self.running_seqs.push(req_id);

            entries.push(ScheduledSeq {
                req_id,
                is_prefill: true,
                token_offset: start_offset,
                num_tokens: chunk,
                input_tokens: input_slice,
                kv_pages,
                is_last_prefill_chunk: is_last,
            });
            remaining_tokens -= chunk;
        }

        let total_tokens = entries.iter().map(|e| e.num_tokens).sum();
        if !entries.is_empty() {
            let metadata = entries
                .iter()
                .map(|e| {
                    (
                        e.req_id,
                        e.is_prefill.then_some(e.token_offset + e.num_tokens),
                    )
                })
                .collect();
            self.in_flight = Some((self.step_id, metadata));
        }
        ScheduledBatch {
            step_id: self.step_id,
            entries,
            total_tokens,
            preempted_ids,
            timed_out_ids,
        }
    }

    /// Apply backend step outputs to update request states, insert completed prefixes into the
    /// radix cache, release finished pages, and record TTFT / TPOT telemetry.
    pub fn commit_step(&mut self, batch: &ScheduledBatch, outputs: &[StepOutput], now_ms: u64) {
        self.commit_batch(batch, outputs, now_ms);
    }

    // Taking the matching batch is the backend's acknowledgement that its KV accesses are done.
    fn take_batch(&mut self, step_id: u64) -> Option<BTreeMap<u64, Option<usize>>> {
        if self.in_flight.as_ref()?.0 != step_id {
            return None;
        }
        let (_, entries) = self.in_flight.take()?;
        for id in entries.keys() {
            let rec = self.requests.get_mut(id).unwrap();
            if rec.state.is_terminal() {
                self.prefix_cache
                    .release_pages(&std::mem::take(&mut rec.kv_pages));
            }
        }
        Some(entries)
    }

    /// Acknowledge a stopped backend and retire the failed batch without publishing its KV.
    pub fn abort_batch(&mut self, batch: &ScheduledBatch) -> bool {
        let Some(entries) = self.take_batch(batch.step_id) else {
            return false;
        };
        for id in entries.into_keys() {
            self.terminate(id, RequestState::Failed);
        }
        true
    }

    /// Commit the active step. A stale or duplicate acknowledgement returns false.
    pub fn commit_batch(
        &mut self,
        batch: &ScheduledBatch,
        outputs: &[StepOutput],
        now_ms: u64,
    ) -> bool {
        let Some(entries) = self.take_batch(batch.step_id) else {
            return false;
        };
        let out_map: HashMap<u64, Option<usize>> =
            outputs.iter().map(|o| (o.req_id, o.next_token)).collect();

        let mut finished_ids = Vec::new();

        for (req_id, prefill_end) in entries {
            if self.expire_request(req_id, now_ms) {
                continue;
            }
            let Some(rec) = self.requests.get_mut(&req_id) else {
                continue;
            };
            if rec.state.is_terminal() {
                continue;
            }

            if let Some(new_offset) = prefill_end {
                let target_len = rec.prompt_tokens.len() + rec.generated_tokens.len();
                if new_offset < target_len {
                    rec.state = RequestState::Prefilling { offset: new_offset };
                } else {
                    // Prefill completed: insert prompt/context full pages into RadixPrefixCache.
                    let mut full_toks = rec.prompt_tokens.clone();
                    full_toks.extend_from_slice(&rec.generated_tokens);
                    let redundant = self.prefix_cache.insert_prefix(&full_toks, &rec.kv_pages);
                    if !redundant.is_empty() {
                        // Redundant pages remain owned by this request until release_pages on finish.
                        let _ = redundant;
                    }

                    if rec.max_new_tokens == 0 {
                        rec.state = RequestState::Finished;
                        finished_ids.push(req_id);
                        continue;
                    }

                    if let Some(Some(tok)) = out_map.get(&req_id) {
                        rec.generated_tokens.push(*tok);
                        self.tokens_generated_total += 1;
                        if rec.first_token_ms.is_none() {
                            rec.first_token_ms = Some(now_ms);
                            self.ttft_sum_ms += now_ms.saturating_sub(rec.arrival_ms) as f64;
                            self.ttft_count += 1;
                        }
                        rec.last_token_ms = Some(now_ms);

                        let hit_eos = self.config.eos_token_id == Some(*tok);
                        if hit_eos || rec.generated_tokens.len() >= rec.max_new_tokens {
                            rec.state = RequestState::Finished;
                            finished_ids.push(req_id);
                        } else {
                            rec.state = RequestState::Decoding;
                        }
                    } else {
                        rec.state = RequestState::Decoding;
                    }
                }
            } else if let Some(Some(tok)) = out_map.get(&req_id) {
                if let Some(prev_ms) = rec.last_token_ms {
                    self.tpot_sum_ms += now_ms.saturating_sub(prev_ms) as f64;
                    self.tpot_count += 1;
                }
                rec.generated_tokens.push(*tok);
                rec.last_token_ms = Some(now_ms);
                self.tokens_generated_total += 1;

                let hit_eos = self.config.eos_token_id == Some(*tok);
                if hit_eos || rec.generated_tokens.len() >= rec.max_new_tokens {
                    rec.state = RequestState::Finished;
                    finished_ids.push(req_id);
                }
            }
        }

        for req_id in finished_ids {
            if let Some(rec) = self.requests.get_mut(&req_id) {
                let mut full_toks = rec.prompt_tokens.clone();
                full_toks.extend_from_slice(&rec.generated_tokens);
                if !rec.generated_tokens.is_empty() {
                    full_toks.pop();
                }
                let _ = self.prefix_cache.insert_prefix(&full_toks, &rec.kv_pages);
                let pages = std::mem::take(&mut rec.kv_pages);
                self.prefix_cache.release_pages(&pages);
            }
            self.running_seqs.retain(|&id| id != req_id);
        }
        true
    }

    /// Drive continuous batching on an arbitrary [`BatchStepBackend`] until all queued and running
    /// requests reach a terminal state.
    pub fn run_until_empty<B: BatchStepBackend>(
        &mut self,
        backend: &mut B,
        start_ms: u64,
        step_latency_ms: u64,
    ) -> Result<RunSummary, String> {
        let mut now_ms = start_ms;
        let mut steps_executed = 0u64;
        let max_guard_steps = 100_000u64;

        while self.has_pending_work() {
            if steps_executed >= max_guard_steps {
                return Err("scheduler exceeded safety step limit (possible deadlock)".to_string());
            }
            if self.in_flight.is_some() {
                return Err("scheduler is awaiting acknowledgement of an issued batch".into());
            }
            let batch = self.step_schedule(now_ms);
            if batch.is_empty() {
                if !self.has_pending_work() {
                    break;
                }
                if !batch.timed_out_ids.is_empty() || !batch.preempted_ids.is_empty() {
                    now_ms = now_ms.saturating_add(step_latency_ms);
                    continue;
                }
                return Err(
                    "scheduler made no progress: insufficient KV pages for any waiting request"
                        .to_string(),
                );
            }
            let outputs = match backend.execute_batch(&batch) {
                Ok(outputs) => outputs,
                Err(err) => {
                    self.abort_batch(&batch);
                    return Err(err);
                }
            };
            now_ms = now_ms.saturating_add(step_latency_ms);
            self.commit_step(&batch, &outputs, now_ms);
            steps_executed += 1;
        }

        let mut failed_requests = 0;
        let mut finished_requests = 0;
        let mut cancelled_requests = 0;
        let mut timed_out_requests = 0;
        for rec in self.requests.values() {
            match rec.state {
                RequestState::Failed => failed_requests += 1,
                RequestState::Finished => finished_requests += 1,
                RequestState::Cancelled => cancelled_requests += 1,
                RequestState::TimedOut => timed_out_requests += 1,
                _ => {}
            }
        }

        Ok(RunSummary {
            steps_executed,
            finished_requests,
            failed_requests,
            cancelled_requests,
            timed_out_requests,
            total_generated_tokens: self.tokens_generated_total,
            total_preemptions: self.total_preemptions,
        })
    }

    /// Capture a [`PrometheusMetrics`] snapshot from the current scheduler state.
    pub fn metrics(&self) -> PrometheusMetrics {
        let ttft_ms_avg = if self.ttft_count == 0 {
            0.0
        } else {
            self.ttft_sum_ms / self.ttft_count as f64
        };
        let tpot_ms_avg = if self.tpot_count == 0 {
            0.0
        } else {
            self.tpot_sum_ms / self.tpot_count as f64
        };
        PrometheusMetrics {
            requests_running: self.running_count(),
            requests_waiting: self.waiting_count(),
            tokens_generated_total: self.tokens_generated_total,
            kv_cache_usage_ratio: self.prefix_cache.kv_cache_usage_ratio(),
            prefix_cache_hit_ratio: self.prefix_cache.prefix_cache_hit_ratio(),
            ttft_ms_avg,
            tpot_ms_avg,
        }
    }
}

// ============================================================================
// 3. PrometheusMetrics (`/metrics` text exposition format)
// ============================================================================

/// Snapshot of serving metrics rendered in Prometheus text exposition format.
#[derive(Debug, Clone, PartialEq)]
pub struct PrometheusMetrics {
    pub requests_running: usize,
    pub requests_waiting: usize,
    pub tokens_generated_total: u64,
    pub kv_cache_usage_ratio: f64,
    pub prefix_cache_hit_ratio: f64,
    pub ttft_ms_avg: f64,
    pub tpot_ms_avg: f64,
}

impl PrometheusMetrics {
    /// Render metrics in Prometheus text exposition format (`# HELP` + `# TYPE`).
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(768);
        out.push_str(
            "# HELP voltasass_requests_running Number of currently running inference requests.\n",
        );
        out.push_str("# TYPE voltasass_requests_running gauge\n");
        out.push_str(&format!(
            "voltasass_requests_running {}\n",
            self.requests_running
        ));

        out.push_str(
            "# HELP voltasass_requests_waiting Number of inference requests waiting in queue.\n",
        );
        out.push_str("# TYPE voltasass_requests_waiting gauge\n");
        out.push_str(&format!(
            "voltasass_requests_waiting {}\n",
            self.requests_waiting
        ));

        out.push_str(
            "# HELP voltasass_tokens_generated_total Total number of generated output tokens.\n",
        );
        out.push_str("# TYPE voltasass_tokens_generated_total counter\n");
        out.push_str(&format!(
            "voltasass_tokens_generated_total {}\n",
            self.tokens_generated_total
        ));

        out.push_str("# HELP voltasass_kv_cache_usage_ratio Fraction of KV cache capacity currently occupied.\n");
        out.push_str("# TYPE voltasass_kv_cache_usage_ratio gauge\n");
        out.push_str(&format!(
            "voltasass_kv_cache_usage_ratio {:.6}\n",
            self.kv_cache_usage_ratio
        ));

        out.push_str("# HELP voltasass_prefix_cache_hit_ratio Fraction of prompt tokens matched by the prefix cache.\n");
        out.push_str("# TYPE voltasass_prefix_cache_hit_ratio gauge\n");
        out.push_str(&format!(
            "voltasass_prefix_cache_hit_ratio {:.6}\n",
            self.prefix_cache_hit_ratio
        ));

        out.push_str("# HELP voltasass_ttft_ms_avg Average time to first token in milliseconds.\n");
        out.push_str("# TYPE voltasass_ttft_ms_avg gauge\n");
        out.push_str(&format!("voltasass_ttft_ms_avg {:.6}\n", self.ttft_ms_avg));

        out.push_str(
            "# HELP voltasass_tpot_ms_avg Average time per output token in milliseconds.\n",
        );
        out.push_str("# TYPE voltasass_tpot_ms_avg gauge\n");
        out.push_str(&format!("voltasass_tpot_ms_avg {:.6}\n", self.tpot_ms_avg));

        out
    }
}

// ============================================================================
// 4. KvSessionSnapshot (Binary KV session persistence with SHA-256 checksum)
// ============================================================================

const SNAPSHOT_MAGIC: &[u8; 4] = b"VSKV";
const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_HEADER_LEN: usize = 4 + 4 + 1 + 3 + 4 + 4 + 4 + 8 + 8; // 40 bytes
const SHA256_DIGEST_LEN: usize = 32;

/// Element precision of a persisted KV cache payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KvFormat {
    Fp16 = 1,
    Fp32 = 2,
}

impl KvFormat {
    fn from_u8(v: u8) -> Result<Self, SnapshotError> {
        match v {
            1 => Ok(KvFormat::Fp16),
            2 => Ok(KvFormat::Fp32),
            other => Err(SnapshotError::InvalidFormat(other)),
        }
    }

    pub fn element_bytes(self) -> usize {
        match self {
            KvFormat::Fp16 => 2,
            KvFormat::Fp32 => 4,
        }
    }
}

/// Error type returned by [`KvSessionSnapshot`] save/load operations.
#[derive(Debug)]
pub enum SnapshotError {
    Io(std::io::Error),
    Truncated {
        expected_min: usize,
        actual: usize,
    },
    ValueOutOfRange,
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    InvalidFormat(u8),
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    UnalignedPayload {
        format: KvFormat,
        payload_len: usize,
    },
    ChecksumMismatch {
        expected: String,
        actual: String,
    },
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::ValueOutOfRange => write!(f, "snapshot field exceeds supported bounds"),
            SnapshotError::Io(e) => write!(f, "I/O error: {e}"),
            SnapshotError::Truncated {
                expected_min,
                actual,
            } => write!(
                f,
                "snapshot truncated: expected at least {expected_min} bytes, got {actual}"
            ),
            SnapshotError::InvalidMagic(m) => write!(f, "invalid snapshot magic: {m:?}"),
            SnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported snapshot version: {v}")
            }
            SnapshotError::InvalidFormat(v) => write!(f, "invalid KV format tag: {v}"),
            SnapshotError::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "snapshot length mismatch: expected {expected} bytes, got {actual}"
                )
            }
            SnapshotError::UnalignedPayload {
                format,
                payload_len,
            } => write!(
                f,
                "payload length {payload_len} is not aligned to {format:?} element size"
            ),
            SnapshotError::ChecksumMismatch { expected, actual } => write!(
                f,
                "SHA-256 checksum mismatch: header/trailer expected {expected}, computed {actual}"
            ),
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<std::io::Error> for SnapshotError {
    fn from(e: std::io::Error) -> Self {
        SnapshotError::Io(e)
    }
}

/// Serializable KV session snapshot with binary header and trailing SHA-256 checksum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSessionSnapshot {
    pub committed_tokens: Vec<usize>,
    pub kv_format: KvFormat,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    /// Little-endian raw bytes of the KV cache payload (FP16 `u16` or FP32 `f32` words).
    pub payload: Vec<u8>,
}

impl KvSessionSnapshot {
    /// Construct an FP16 KV session snapshot from raw IEEE-754 half-precision bit patterns.
    pub fn new_fp16(
        committed_tokens: Vec<usize>,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        fp16_bits: &[u16],
    ) -> Self {
        let mut payload = Vec::with_capacity(fp16_bits.len() * 2);
        for &bits in fp16_bits {
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        Self {
            committed_tokens,
            kv_format: KvFormat::Fp16,
            num_layers,
            num_kv_heads,
            head_dim,
            payload,
        }
    }

    /// Construct an FP32 KV session snapshot from `f32` slices.
    pub fn new_fp32(
        committed_tokens: Vec<usize>,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        values: &[f32],
    ) -> Self {
        let mut payload = Vec::with_capacity(values.len() * 4);
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            committed_tokens,
            kv_format: KvFormat::Fp32,
            num_layers,
            num_kv_heads,
            head_dim,
            payload,
        }
    }

    /// Decode payload as IEEE-754 FP16 raw `u16` bit patterns.
    pub fn payload_as_fp16_bits(&self) -> Result<Vec<u16>, SnapshotError> {
        if self.kv_format != KvFormat::Fp16 || self.payload.len() % 2 != 0 {
            return Err(SnapshotError::UnalignedPayload {
                format: self.kv_format,
                payload_len: self.payload.len(),
            });
        }
        Ok(self
            .payload
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Decode payload as `f32` values.
    pub fn payload_as_fp32(&self) -> Result<Vec<f32>, SnapshotError> {
        if self.kv_format != KvFormat::Fp32 || self.payload.len() % 4 != 0 {
            return Err(SnapshotError::UnalignedPayload {
                format: self.kv_format,
                payload_len: self.payload.len(),
            });
        }
        Ok(self
            .payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Serialize to a binary file with header and trailing SHA-256 digest.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), SnapshotError> {
        if self.payload.len() % self.kv_format.element_bytes() != 0 {
            return Err(SnapshotError::UnalignedPayload {
                format: self.kv_format,
                payload_len: self.payload.len(),
            });
        }

        let mut buf = Vec::with_capacity(SNAPSHOT_HEADER_LEN + self.committed_tokens.len() * 8);
        buf.extend_from_slice(SNAPSHOT_MAGIC);
        buf.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        buf.push(self.kv_format as u8);
        buf.extend_from_slice(&[0u8; 3]); // reserved
        buf.extend_from_slice(&self.num_layers.to_le_bytes());
        buf.extend_from_slice(&self.num_kv_heads.to_le_bytes());
        buf.extend_from_slice(&self.head_dim.to_le_bytes());
        buf.extend_from_slice(&(self.committed_tokens.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.payload.len() as u64).to_le_bytes());

        for &tok in &self.committed_tokens {
            buf.extend_from_slice(&(tok as u64).to_le_bytes());
        }
        let digest = sha256_bytes(&[&buf, &self.payload]);
        let path = path.as_ref();
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        static NEXT_FILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (temporary, mut file) = loop {
            let serial = NEXT_FILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let temporary =
                directory.join(format!(".voltasass-kv-{}-{serial}.tmp", std::process::id()));
            if temporary == path {
                continue;
            }
            match File::create_new(&temporary) {
                Ok(file) => break (temporary, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        };
        let result = (|| -> std::io::Result<()> {
            file.write_all(&buf)?;
            file.write_all(&self.payload)?;
            file.write_all(&digest)?;
            drop(file);
            std::fs::rename(&temporary, path)
        })();
        if let Err(e) = result {
            let _ = std::fs::remove_file(temporary);
            return Err(e.into());
        }
        Ok(())
    }

    /// Load and strictly verify a binary KV session snapshot file.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, SnapshotError> {
        Self::load_bounded(path, usize::MAX, usize::MAX)
    }

    /// Load a snapshot within caller-provided token and payload limits.
    pub fn load_bounded(
        path: impl AsRef<Path>,
        max_tokens: usize,
        max_payload: usize,
    ) -> Result<Self, SnapshotError> {
        let mut file = File::open(path)?;
        let actual =
            usize::try_from(file.metadata()?.len()).map_err(|_| SnapshotError::ValueOutOfRange)?;
        let min_len = SNAPSHOT_HEADER_LEN + SHA256_DIGEST_LEN;
        if actual < min_len {
            return Err(SnapshotError::Truncated {
                expected_min: min_len,
                actual,
            });
        }
        let mut body = [0u8; SNAPSHOT_HEADER_LEN];
        file.read_exact(&mut body)?;
        let magic: [u8; 4] = body[0..4].try_into().unwrap();
        if &magic != SNAPSHOT_MAGIC {
            return Err(SnapshotError::InvalidMagic(magic));
        }

        let version = u32::from_le_bytes(body[4..8].try_into().unwrap());
        if version != SNAPSHOT_VERSION {
            return Err(SnapshotError::UnsupportedVersion(version));
        }

        let kv_format = KvFormat::from_u8(body[8])?;
        let num_layers = u32::from_le_bytes(body[12..16].try_into().unwrap());
        let num_kv_heads = u32::from_le_bytes(body[16..20].try_into().unwrap());
        let head_dim = u32::from_le_bytes(body[20..24].try_into().unwrap());
        let read_usize = |field: &[u8]| {
            usize::try_from(u64::from_le_bytes(field.try_into().unwrap()))
                .map_err(|_| SnapshotError::ValueOutOfRange)
        };
        let token_count = read_usize(&body[24..32])?;
        let payload_len = read_usize(&body[32..40])?;
        let expected = token_count
            .checked_mul(8)
            .and_then(|v| v.checked_add(payload_len))
            .and_then(|v| v.checked_add(min_len))
            .ok_or(SnapshotError::ValueOutOfRange)?;
        if expected != actual {
            return Err(SnapshotError::LengthMismatch { expected, actual });
        }
        if token_count > max_tokens || payload_len > max_payload {
            return Err(SnapshotError::ValueOutOfRange);
        }
        if payload_len % kv_format.element_bytes() != 0 {
            return Err(SnapshotError::UnalignedPayload {
                format: kv_format,
                payload_len,
            });
        }

        let mut hasher = Sha256::default();
        hasher.update(&body);
        let mut committed_tokens = Vec::new();
        committed_tokens
            .try_reserve_exact(token_count)
            .map_err(|_| SnapshotError::ValueOutOfRange)?;
        let mut block = [0u8; 8192];
        while committed_tokens.len() < token_count {
            let n = (token_count - committed_tokens.len()).min(block.len() / 8) * 8;
            file.read_exact(&mut block[..n])?;
            hasher.update(&block[..n]);
            for field in block[..n].chunks_exact(8) {
                committed_tokens.push(read_usize(field)?);
            }
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(payload_len)
            .map_err(|_| SnapshotError::ValueOutOfRange)?;
        payload.resize(payload_len, 0);
        file.read_exact(&mut payload)?;
        hasher.update(&payload);
        let mut stored_digest = [0; SHA256_DIGEST_LEN];
        file.read_exact(&mut stored_digest)?;
        let computed = hasher.finish_hex();
        let stored = hex_encode(&stored_digest);
        if stored != computed {
            return Err(SnapshotError::ChecksumMismatch {
                expected: stored,
                actual: computed,
            });
        }

        Ok(Self {
            committed_tokens,
            kv_format,
            num_layers,
            num_kv_heads,
            head_dim,
            payload,
        })
    }
}

fn sha256_bytes(parts: &[&[u8]]) -> [u8; SHA256_DIGEST_LEN] {
    let mut hasher = Sha256::default();
    for part in parts {
        hasher.update(part);
    }
    let hex = hasher.finish_hex();
    let mut out = [0u8; SHA256_DIGEST_LEN];
    let bytes = hex.as_bytes();
    for i in 0..SHA256_DIGEST_LEN {
        let hi = hex_nibble(bytes[i * 2]);
        let lo = hex_nibble(bytes[i * 2 + 1]);
        out[i] = (hi << 4) | lo;
    }
    out
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::RadixPrefixCache;

    #[test]
    fn radix_slots_are_reused_under_churn() {
        let mut cache = RadixPrefixCache::new(1, 1);
        for token in 0..100 {
            let page = cache.allocate_pages(1).unwrap();
            cache.insert_prefix(&[token], &page);
            cache.release_pages(&page);
            assert_eq!(cache.nodes.len(), 2);
        }
    }
}
