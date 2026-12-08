# Wave 40b serving correctness review

Reviewed the working tree at Git base `9ecef1d`, including the in-progress Wave 40b files. Scope covers `crates/voltasass-engine/src/serving.rs`, `crates/voltasass-engine/tests/poc_serving.rs`, and all Rust files in `crates/voltasass-server/src`. Engine generation, structured decoding, tokenization, and SHA-256 code were traced where the reviewed files call them. The trigger paths below are source traces. No source changes, builds, tests, GPU benchmarks, or live HTTP requests were performed.

The HTTP process serializes inference through one worker and uses `ContinuousBatchScheduler` for external-session accounting. The paged `step_schedule` path has its own callers and is exercised by `poc_serving.rs`. Its page-lifetime findings apply to paged backends. The HTTP findings apply to the server entry point.

## Paged prefix cache and scheduler

### S1 [HIGH] A sequence that exceeds the physical pool can block unrelated work

- **Location** `crates/voltasass-engine/src/serving.rs:699–706, 851–878, 911–922, 971–986, 1000–1035, 1180–1193`.
- **Trigger and impact** With one page, page size two, and `max_num_seqs=1`, admit a three-token prompt in two-token chunks. The first chunk pins the only page. The next chunk needs a second page, and preemption excludes the request that needs it. The batch stays empty while a valid follower waits for the running slot. If the first chunk itself requires more than the pool, admission leaves the impossible request at the head instead. A prompt fitting exactly in the pool can reach the same blocked state after sampling a nonfinal token whose decode would exceed capacity. `run_until_empty` returns an error and leaves the blocker queued or pinned.
- **Minimal fix** Reject prompts that exceed pool capacity before queuing and retire a sequence independently if its next step exceeds the physical limit. Release its pins and continue scheduling other requests. Skip eviction and victim selection when the total request is intrinsically too large.

### S2 [HIGH] Cancellation can release KV pages before an issued batch has finished using them

- **Location** `crates/voltasass-engine/src/serving.rs:569–582, 769–784, 807–825, 882–885, 1055–1063, 1079–1092`.
- **Trigger and impact** A caller dispatches the owned plan from `step_schedule` to an asynchronous backend, then cancels or expires that request before the backend finishes. The scheduler immediately releases the pages. A following scheduler call can assign the same physical pages to a new request while the old plan still names them. Skipping the cancelled request's commit only protects the request record. It does not prevent stale backend reads or writes. The same issue arises when a second scheduling call preempts a request still present in an earlier uncommitted batch. The synchronous `run_until_empty` driver serializes submission and commit, but the public split-phase API has no such guard.
- **Minimal fix** Track the in-flight batch and retain its pins until commit or an explicit backend abort acknowledgement. Prevent scheduling and preemption from reusing pages referenced by that batch, and use `step_id` to reject stale or duplicate commits.

### S3 [HIGH] Exact cache hits issue writes into shared KV pages

- **Location** `crates/voltasass-engine/src/serving.rs:183–185, 232–238, 570–582, 1015–1044, 1055–1063`.
- **Trigger and impact** Cache a prompt whose length is exactly one or more full pages, then admit two copies in one batch. Each lookup pins the whole same prefix. Admission backs up by one token to obtain logits while retaining the matched page handle. Both `ScheduledSeq` entries now give an ordinary prefill backend the same physical destination for the last token. A backend that writes KV for its inputs can write to a shared page concurrently or overwrite a page being read by another sequence. The mock backend in `crates/voltasass-engine/tests/poc_serving.rs:40–91` validates sizes and returns tokens without consulting KV contents.
- **Minimal fix** Exclude the replayed token from the page match and rebuild the final page in private storage, or explicitly support replay that obtains logits without writing the shared page. Keep the reported reuse count aligned with the chosen behavior.

### S4 [MEDIUM] A final step can commit after its deadline

- **Location** `crates/voltasass-engine/src/serving.rs:882–886, 1085–1092, 1115–1128, 1136–1148, 1180–1198`. The explicit timeout test is at `crates/voltasass-engine/tests/poc_serving.rs:324–365`.
- **Trigger and impact** Schedule a one-token completion at time 0 with `timeout_ms=5`, then commit the backend output at time 10. Expiration ran at scheduling time. Commit still records the token and marks the request `Finished`. Since the request is terminal and the queue can now be empty, no later expiry corrects the state or metrics.
- **Minimal fix** Apply the deadline at commit time once the backend has released its use of the pages, before publishing tokens or recording a successful completion.

### S5 [MEDIUM] Backend failure exits with the batch still admitted and pinned

- **Location** `crates/voltasass-engine/src/serving.rs:847–878, 1038–1053, 1077–1098, 1170–1198`.
- **Trigger and impact** The first scheduled prefill allocates pages and moves its request from waiting to running. If `execute_batch` returns `Err`, the driver propagates it with `?` and leaves those pins and the running slot in place. An application that treats the error as the end of this run retains the failed work. A subsequent run on the same scheduler still sees that work and can attempt to resume with the old page assignments. The API defines no rollback or retirement for a backend failure after partial work.
- **Minimal fix** Add an explicit batch-abort path that settles the affected state and releases pins after the backend has stopped using them. If retry is supported, distinguish retryable failures and rebuild or validate the affected KV before retrying.

### S6 [MEDIUM] Evicted radix nodes and terminal requests accumulate indefinitely

- **Location** `crates/voltasass-engine/src/serving.rs:177–180, 422–428, 444–468, 748–766, 777–784, 818–825, 1153–1165, 1201–1209`.
- **Trigger and impact** Repeatedly submit and finish unique prompts against a small pool. Eviction clears a node slot, but insertion always appends and the release and eviction scans traverse historical slots. Arena memory and scan cost grow with lifetime churn even if the resident page count stays flat. Terminal paged requests also retain their full prompt and output in `requests`, with no retirement API for them. Each run summary walks that full history. HTTP retires its external-session records through a separate path at `crates/voltasass-engine/src/serving.rs:732–745`.
- **Minimal fix** Reuse vacant radix-node IDs and provide paged-request retirement after result collection. Keep cumulative counters separately if summaries need to remain cumulative.

### S7 [MEDIUM] Public prefix insertion can create a page that is both cached and free

- **Location** `crates/voltasass-engine/src/serving.rs:299–338, 386–403, 430–479`.
- **Trigger and impact** Insert one full page with a physical ID still on the free list. `insert_prefix` installs the handle directly. Allocation can then hand the same page to a different caller while the tree still associates it with the original prefix. Inserting an out-of-range ID instead leaves a leaf that panics on lookup or eviction. Inserting the same physical page into distinct edges can cause eviction to return it more than once. The scheduler normally supplies its own allocated or matched handles, but the public cache method documents only the token/page-length condition and cannot enforce page ownership.
- **Minimal fix** Check range, allocated state, and uniqueness before mutating the tree, and reject aliases across distinct logical pages. Existing shared ancestor handles should remain valid. An opaque allocated-page handle can encode these invariants at the API boundary.

## Snapshot persistence

### K1 [MEDIUM] Snapshot size is checked only after an unbounded read

- **Location** `crates/voltasass-engine/src/serving.rs:1567–1617`; `crates/voltasass-server/src/scheduler.rs:233–265`; `crates/voltasass-server/src/app.rs:265–275`.
- **Trigger and impact** Give `--warm-snapshot` a mistakenly oversized or sparse file. `load_from_file` buffers the entire physical file and computes its SHA-256 before reading the format fields and lengths. The server's known model bounds are applied only after deserialization. Startup can exhaust memory instead of quickly rejecting a file larger than its maximum valid snapshot.
- **Minimal fix** Read the fixed header, use checked arithmetic to derive bounded token and payload sizes, and verify the file length before allocating. Pass the model's context-derived cap from the server loader and hash bounded reads as they are consumed.

### K2 [LOW] Portable 64-bit snapshot fields silently narrow on 32-bit readers

- **Location** `crates/voltasass-engine/src/serving.rs:1527–1535, 1602–1617, 1627–1632`; `crates/voltasass-server/src/scheduler.rs:245–250`.
- **Trigger and impact** On a 32-bit build, read a validly checksummed snapshot written on a 64-bit host containing a token ID above `u32::MAX`. The token silently becomes its low 32 bits and can then pass the vocabulary check as a different ID. Declared token and payload lengths also narrow before the body-length check, so the strict reader can accept length metadata with nonzero upper bits when the low bits match the file. This does not affect the reviewed 64-bit Windows host.
- **Minimal fix** Use `usize::try_from` for sizes and token IDs and return a format error for out-of-range values. Use `checked_mul(8)` for token bytes before computing offsets.

## HTTP request lifetime and framing

### H1 [HIGH] A slow HTTP response can block the sole inference worker

- **Location** `crates/voltasass-server/src/app.rs:31–34, 130–164, 319–332`; `crates/voltasass-server/src/scheduler.rs:355–394`; `crates/voltasass-server/src/openai.rs:628–635, 657–665, 768–783`; `crates/voltasass-server/src/http.rs:230–247`.
- **Trigger and impact** When a streaming client reads more slowly than the server generates, its TCP send buffer can fill during a generation callback. `write_all` then blocks the inference worker. It cannot start the next FIFO job, even if an idle model slot is available. A write timeout limits a stalled socket operation. A stream whose writes repeatedly make slow progress can occupy the worker for much longer than that timeout or the request deadline.
- **Minimal fix** Put socket writes on the connection side behind a bounded output channel. Make channel backpressure cancellable or fail fast and bound downstream write duration independently of GPU scheduling.

### H2 [HIGH] Idle persistent sockets can occupy every accept worker

- **Location** `crates/voltasass-server/src/app.rs:31–70, 299–318`; `crates/voltasass-server/src/http.rs:157–163`.
- **Trigger and impact** When 32 HTTP/1.1 clients hold reusable sockets after requests, every accept worker can be blocked in `fill_buf` waiting for a next request. A fresh client cannot get `/health`, `/metrics`, or inference until a connection worker frees up. The same architecture dedicates an accept worker to header/body reads, and the 15-second read timeout applies to individual operations, so slow but active connections can hold workers beyond 15 seconds. This connection model predates the Wave 40b integration and remains on its live path.
- **Minimal fix** Multiplex idle sockets and apply an absolute request-read deadline, or close the connection after each response until persistent connections can be serviced independently of accept capacity.

### H3 [MEDIUM] Running deadlines are sampled on visible text rather than on inference progress

- **Location** `crates/voltasass-server/src/app.rs:146–165`; `crates/voltasass-server/src/scheduler.rs:320–339`; `crates/voltasass-server/src/openai.rs:667–690, 703–739`; dependency `crates/voltasass-engine/src/generate.rs:95–132, 711–736, 754–807`.
- **Trigger and impact** If a request expires during tokenization or long prefill, the route fails the waiting-only `expire_queued` condition and blocks in `recv`. Generation keeps running until a text callback or final return. Stop-prefix or UTF-8 buffering can suppress callbacks even while decode is advancing. If the backend returns an error after the deadline, the error branch can send a 500 instead of the timeout response because it runs before the post-generation deadline check.
- **Minimal fix** Recheck after tokenization and before opening SSE. Add a cancellation/deadline check independent of text emission at prefill and decode checkpoints. Give deadline expiry precedence when mapping the backend result to the wire.

### H4 [MEDIUM] Expired jobs still consume bounded FIFO slots

- **Location** `crates/voltasass-server/src/app.rs:135–170, 282–283`; `crates/voltasass-server/src/scheduler.rs:137–150, 308–319`.
- **Trigger and impact** While a long request occupies inference, a queued request with a short timeout gets a 408 and disappears from `requests_waiting`. Its `Job` and socket clone stay in the `sync_channel` until the worker resumes draining. If enough queued jobs expire during that period, subsequent valid jobs receive 503 while the waiting gauge can read zero. The queue has stale entries where it could hold live work.
- **Minimal fix** Make queued entries removable by ID on expiry, or have a dispatcher drain and discard expired entries (and release their sockets) independently of model execution while enforcing a bound on live jobs.

### H5 [MEDIUM] Client disconnect is invisible while queued and for nonstreaming inference

- **Location** `crates/voltasass-server/src/app.rs:130–165`; `crates/voltasass-server/src/scheduler.rs:308–336`; `crates/voltasass-server/src/openai.rs:590–593, 644–675, 776–783`.
- **Trigger and impact** A client closes after submitting a nonstreaming completion with no deadline. The connection thread is blocked on a channel receive, and the callback only appends output text. The server can run the full prefill and decode and discover the disconnect only at the final write. A queued streaming request also stays queued after disconnect and may begin inference before a write reveals the closure.
- **Minimal fix** Detect connection termination during queue and generation waits, mark the ticket cancelled, and poll that cancellation state at backend checkpoints. Preserve ordinary HTTP half-close behavior when only the client's write side is finished.

### H6 [MEDIUM] HTTP/1.1 requests with missing or ambiguous Host are accepted

- **Location** `crates/voltasass-server/src/http.rs:61–123, 157–164`; `crates/voltasass-server/src/app.rs:57–66, 78–110`; fixtures at `crates/voltasass-server/src/http.rs:263–271` and `crates/voltasass-server/src/app.rs:363–375`.
- **Trigger and impact** A syntactically complete HTTP/1.1 request for `/metrics` reaches the route even if it has no `Host`, multiple `Host` lines, or a malformed authority. The current fixtures even expect success for missing `Host`. HTTP/1.1 requires an error for these cases, so upstream HTTP components and this origin can disagree about request validity. [RFC 9112 §3.2](https://www.rfc-editor.org/rfc/rfc9112.html#section-3.2)
- **Minimal fix** Require one valid Host field for HTTP/1.1 and route parse failures through the existing 400-and-close path.

### H7 [LOW] Expect handling waits for bodies before rejecting requests the headers already rule out

- **Location** `crates/voltasass-server/src/http.rs:97–99, 114–155`; `crates/voltasass-server/src/app.rs:57–66, 78–93`.
- **Trigger and impact** A client sends valid `Expect: 100-continue` for a request with an unsupported method or route. The reader sends `100 Continue` and reads the entire body before the route can issue the known 404 or 405. If the expectation is unsupported, the reader silently ignores it and can wait for a body from a client waiting for a response. Also, HTTP/1.0 input with `Transfer-Encoding: chunked` is parsed and dispatched although the framing is faulty for that version. [RFC 9110 §10.1.1](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.1.1), [RFC 9112 §6.1](https://www.rfc-editor.org/rfc/rfc9112.html#section-6.1)
- **Minimal fix** Validate route and framing after parsing headers, then choose a final response or send `100 Continue` and read the body. Reject unsupported expectations promptly with 417 and reject chunked framing on HTTP/1.0 input.

## Metrics

### M1 [MEDIUM] Ticket destruction can classify successful responses as timed out

- **Location** `crates/voltasass-server/src/scheduler.rs:108–133, 329–335, 355–372`; `crates/voltasass-server/src/openai.rs:731–740, 768–784`.
- **Trigger and impact** Generation finishes just before its deadline and passes the final timeout check. A response write crosses the deadline and succeeds. `Ticket::drop` sees the wall clock past the deadline and increments `voltasass_requests_timed_out_total` even though success was sent. The same late clock check can override the accounting for a validation or backend response whose write runs past the deadline. The mutex serializes the update but cannot make that outcome classification correct.
- **Minimal fix** Record the selected terminal outcome explicitly and have `Drop` retire the session and observe latency without reclassifying completed outcomes. Keep the waiting timeout transition atomic with the dequeue claim.

### M2 [LOW] Warmed KV is reported as empty until a generation completes

- **Location** `crates/voltasass-server/src/scheduler.rs:73, 164–169, 294–307, 365–371`; `crates/voltasass-server/src/app.rs:94–111, 299–332`.
- **Trigger and impact** Start with a nonempty warm snapshot, allow replay to finish, and scrape `/metrics` before sending any completion. The primary session has committed tokens but `voltasass_kv_cache_usage_ratio` stays at the initialization value of zero. The first update occurs only after a generated job returns.
- **Minimal fix** Publish occupancy immediately after successful warm replay using the same ratio calculation as the post-generation path.

### M3 [LOW] Metrics content negotiation mishandles repeated fields and quality weights

- **Location** `crates/voltasass-server/src/http.rs:68–95, 157–163`; `crates/voltasass-server/src/app.rs:94–110`.
- **Trigger and impact** A scrape with `Accept: text/plain, application/json;q=0` receives JSON, even though JSON was explicitly assigned zero quality. Repeating separate `Accept` lines lets the last line overwrite every preceding preference. A Prometheus scraper can receive an unparsable response despite listing the supported exposition type. [RFC 9110 §12.5.1](https://www.rfc-editor.org/rfc/rfc9110.html#section-12.5.1)
- **Minimal fix** Combine `Accept` lines and compare quality and specificity for the supported media types. Keep the legacy `Content-Type` fallback for absent `Accept`.

## OpenAI request parsing, structured output, and SSE

### A1 [MEDIUM] The chat endpoint silently ignores `max_completion_tokens`

- **Location** `crates/voltasass-server/src/openai.rs:198–226, 229–243, 335–345, 678–689`; default at `crates/voltasass-engine/src/generate.rs:27–35`.
- **Trigger and impact** A chat client requests `max_completion_tokens: 1` without `max_tokens`. Parsing leaves the 128-token default. The server may generate beyond the requested cap or reject a near-context-limit request whose requested single token would fit. This parsing omission predates the Wave 40b integration. [OpenAI Chat Completions request fields](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- **Minimal fix** Parse and validate `max_completion_tokens` on chat, define precedence or reject conflicts with `max_tokens`, and use the resulting cap for the existing context check and both backends.

### A2 [MEDIUM] Tool output has no corresponding request or follow-up handling

- **Location** `crates/voltasass-server/src/openai.rs:170–179, 281–308, 335–345, 398–410, 640–647, 741–750`; dependency `crates/voltasass-engine/src/chat.rs:9–25, 30–39`.
- **Trigger and impact** `tools` and `tool_choice` are silently dropped. A request with `tool_choice: "none"` can still receive a structured tool call if tagged text is produced. A request that specifies a required named tool does not pass its definition or policy to the model. When a client replays the resulting assistant message with `content: null` and `tool_calls`, the parser rejects it as a non-string `content`. Tool call IDs are also omitted from message formatting on subsequent requests. Standard two-turn function calling therefore fails even when the first response's wire shape is correct. [OpenAI Chat Completions tool and message fields](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- **Minimal fix** Parse and preserve tool definitions, call IDs, results, and choices through the model template, then gate and validate structured tool emission. If the server only supports tagged-output extraction, reject unsupported tool request fields instead of silently accepting them.

### A3 [MEDIUM] A closing tool delimiter inside a JSON string truncates a valid tool call

- **Location** `crates/voltasass-server/src/openai.rs:398–451, 456–474, 508–524`; dependency `crates/voltasass-engine/src/structured.rs:2189–2230`; existing split-tag fixture at `crates/voltasass-server/src/openai.rs:835–856`.
- **Trigger and impact** A generated tagged tool call contains `</tool_call>` as data inside a quoted JSON argument. The parser uses `find` even while in the tool channel and treats that occurrence as the closing delimiter. The inner parser sees incomplete JSON and emits the text as ordinary `content`; the true closing delimiter then also becomes content. Both SSE and nonstreaming output lose the structured call.
- **Minimal fix** Track JSON string and escape state across fragments. Recognize the closing tag only outside a quoted string, and maintain one delimiter scanner for both output modes.

### A4 [MEDIUM] `json_schema` enum translation can change the required value

- **Location** `crates/voltasass-server/src/openai.rs:22–35, 128–141, 159–168`; dependency `crates/voltasass-engine/src/structured.rs:66–79, 349–356, 627–663, 967–973`.
- **Trigger and impact** A valid JSON Schema with a type-free `enum` containing `1e400` is accepted. The numeric conversion produces an infinite `f64`, then canonical serialization emits `null`, which passes the `Any` base constraint. A constrained completion can therefore succeed with `null`, a value the client never allowed. Large decimal values that round to a different finite `f64` have the same issue. Separately, enum comparison uses one canonical spelling, so a generated object with the right members in another order, or a number written as `1.0` for enum `1`, is masked despite being semantically equal. [JSON Schema Core §4.2.2](https://json-schema.org/draft/2020-12/json-schema-core#section-4.2.2)
- **Minimal fix** Preserve exact numeric values, or reject enum members that cannot be represented without change. Where semantic alternatives are supported, compare parsed values while using prefix checks that allow equivalent JSON spellings.

### A5 [MEDIUM] JSON Unicode escapes can change constrained property names and tool arguments

- **Location** `crates/voltasass-server/src/openai.rs:63–86, 159–168, 445–446, 508–516`; comparison parser `crates/voltasass-server/src/json.rs:108–121`; dependencies `crates/voltasass-engine/src/structured.rs:197–207, 524–545, 781–805, 2364–2385`.
- **Trigger and impact** Given a strict object whose required key is the replacement character `U+FFFD`, the constraint can accept a generated key spelled `\ud800`. Its key parser maps the lone surrogate to `U+FFFD`, while the server's own request JSON decoder rejects that escape. For tools, a legitimate JSON argument encoded with the surrogate pair `\ud83c\udfb5` is decoded into two replacement characters when `arguments` is an object, then reserialized with the changed value in either response mode.
- **Minimal fix** Share Unicode escape handling across the complete JSON parser and the incremental constraint. Combine valid surrogate pairs, preserve partial pairs while decoding prefixes, and reject lone surrogates instead of replacing them.

### A6 [LOW] `logit_bias` rejects null and silently overwrites aliased token IDs

- **Location** `crates/voltasass-server/src/openai.rs:185–196, 208–214, 317–329`; map ordering at `crates/voltasass-server/src/json.rs:144–167`.
- **Trigger and impact** `logit_bias: null` returns 400, even though the OpenAI field is nullable. Two distinct object keys such as `"01"` and `"1"` parse to the same token ID. The latter in `BTreeMap` order silently wins and may reverse the intended bias. Exact duplicate literal keys are already rejected by the request JSON parser. [OpenAI Chat Completions logit bias](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- **Minimal fix** Treat null as absent. Reject duplicate parsed token IDs, or require a canonical decimal spelling at the API boundary.

### A7 [LOW] The chat stream ignores the requested usage-frame contract

- **Location** `crates/voltasass-server/src/openai.rs:229–345, 374–379, 761–775`.
- **Trigger and impact** A chat request sets `stream_options.include_usage: true`. The field is ignored and the server always attaches `usage` to the final choice-bearing chunk. An OpenAI client looking for the usage-only chunk with `choices: []` before `[DONE]` never sees it. Clients omitting the option also receive usage on the final choice chunk. [OpenAI Chat Completions stream options](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- **Minimal fix** Parse the option and emit a usage-only chunk before `[DONE]` on opt-in, with `usage: null` in other chunks per the API contract.

### A8 [LOW] A previous tool call can hide a length cutoff

- **Location** `crates/voltasass-server/src/openai.rs:466–474, 508–521, 741–750, 768–783`; dependency `crates/voltasass-engine/src/structured.rs:2238–2246`.
- **Trigger and impact** A chat completion finishes one tool call and then reaches the token budget partway through a second tagged call. The parser flushes the unfinished fragment as content. The response still reports `finish_reason: "tool_calls"` because the prior call takes precedence over `StopReason::MaxTokens`. Neither response mode communicates that output was cut short.
- **Minimal fix** Give the length stop precedence over completed-call detection and keep the incomplete fragment distinguishable for callers.

## Other verified invariants

- In the ordinary radix split path, splitting moves the corresponding token and page slices together, reparents descendants, and does not change pin counts. Leaf eviction checks every page's pin count. The review found no path in that ordinary ownership flow where LRU frees a pinned page. See `crates/voltasass-engine/src/serving.rs:210–241, 254–294, 430–481` and `crates/voltasass-engine/tests/poc_serving.rs:113–202`.
- Snapshot numeric encodings and payload words are little-endian in both directions. On the supported 64-bit path, the loader compares the digest over the exact header, token, and payload bytes before accepting data. The existing test checks a fixed expected digest and corruption of both header and payload. SHA-256 here provides integrity against accidental changes. The on-disk format defines no source authentication. See `crates/voltasass-engine/src/serving.rs:1440–1510, 1522–1536, 1581–1589, 1649–1662` and `crates/voltasass-engine/tests/poc_serving.rs:512–597`.
- Prometheus scrapes render under the same mutex used by counter and histogram updates. Both histograms emit ascending cumulative buckets with `+Inf` equal to `_count`. The only labels are static numeric bucket bounds and `+Inf`, so there is no dynamic label to escape. The ordering, grouping, and termination of the text exposition follow the reviewed format. See `crates/voltasass-server/src/app.rs:94–110`, `crates/voltasass-server/src/scheduler.rs:28–53, 153–195`, and `crates/voltasass-engine/src/serving.rs:1263–1319`. [Prometheus text exposition](https://prometheus.io/docs/instrumenting/exposition_formats/#text-based-format)
- HTTP/1.1 SSE chunk sizes account for the byte length of `data: ` and both LF separators. The complete response ends with `[DONE]` and the terminal chunk, and JSON quoting escapes newlines in reasoning, content, and arguments. Finite logit bias is applied before sampling and does not unmask grammar-filtered logits. See `crates/voltasass-server/src/http.rs:216–257`, `crates/voltasass-server/src/json.rs:40–59`, `crates/voltasass-engine/src/generate.rs:403–424`, and `crates/voltasass-engine/src/structured.rs:2498–2506, 2726–2750`.
