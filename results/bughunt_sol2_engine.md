# Repository bug hunt 2

Reviewed revision `7d55e18` across `voltasass-engine`, `voltasass-gguf`, `voltasass-server`, and `voltasass-verify`. Source locations refer to that revision. The Qwen4 forward audit used [the repository’s Qwen4-35B-A3B spec](qwen4_35b_a3b_spec.md). CPU probes confirmed the tokenizer, GGUF truncation, and FP64 metrics findings. The remaining findings come from source and ABI inspection. GPU reproductions below are proposed checks.

## [HIGH] Qwen4 splits vocabulary hits and changes the lexical-memory input

**Location** `crates/voltasass-engine/src/tokenizer.rs:40`, `:72`, `:204`. The GGUF loader recognizes `qwen4` and enables the Qwen3.5-style mark grouping, but the tokenizer always starts multi-byte pieces from individual byte tokens. Qwen4 first looks up the entire byte-encoded piece in the vocabulary. If it exists, that ID takes precedence over ranked merges. The omission affects ordinary text in the released checkpoint and changes both embedding lookup and the raw-ID bigram/trigram history passed into PLE at `qwen4.rs:504`–`:510`. [Pinned llama.cpp tokenizer selection](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/llama-vocab.cpp#L2402-L2409) · [Whole-piece lookup](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/llama-vocab.cpp#L700-L710)

**Reproduction and fix.** Load only GGUF metadata and call `Tokenizer::from_gguf`. The CPU probe returned `[710, 2562, 2059]` for `" Kaffee"`, while normal token `196502` holds the whole piece. It also returned `[1915, 67, 24940]` for `" terdapat"`, whose whole-piece ID is `172420`. Assert a single ID for each. Retain the vocabulary lookup for this mode, check it per pretokenized piece, and use ranked BPE on misses.

## [HIGH] Batched verification can accept a different greedy winner than serial decode

**Location** `crates/voltasass-engine/src/verify_batch.rs:18`, `:399`–`:411`; `crates/voltasass-engine/src/model.rs:1028`, `:1171`; `crates/voltasass-engine/src/speculative.rs:403`–`:416`. The aligned batch path rounds final normalized activations to FP16, uses HMMA for the LM head, and treats that argmax as the target's decision. Serial generation projects FP32 activations through GEMV. A near tie can become a tie or change order, making verification accept or emit a token the serial target would never choose. Earlier batch projections also round differently, so correcting just the final argmax cannot establish equivalence.

**Reproduction and fix.** Use a local one-layer fixture with hidden width 128, zero residual-branch weights, an all-ones embedding, and a final norm whose first two gammas are `1` and `1 + 2^-12`. Have head rows 0 and 1 select these features with equal exactly representable weights, with all other scores lower. Serial prefers ID 1. The FP16 inputs to the batched head round to the same value and its tie-break chooses ID 0. Compare `forward_verify_batch` over two tokens with serial `forward_greedy` from the same prefix. For an exact mode, verify with the same arithmetic and KV representation as serial decode, or use a certified error bound with serial replay when the result is ambiguous. Apply the equivalence requirement to target probabilities as well if stochastic verification retains its exactness guarantee.

## [MEDIUM] MTP reads previous hidden state without waiting for its upload

**Location** `crates/voltasass-engine/src/mtp.rs:116`–`:119`, `:145`–`:152`; `crates/voltasass-runtime/src/driver.rs:450`, `:516`–`:525`. The stream sync precedes the pageable host-to-device copy. CUDA may return from that copy after staging, before DMA finishes, and the model's nonblocking stream has no implicit dependency on the copy. MTP normalization can therefore consume stale or partially uploaded values. The host-state probe and first step of each greedy draft use this path. [CUDA copy synchronization](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html) · [CUDA nonblocking streams](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html)

**Reproduction and fix.** In an isolated MTP regression using a small fixture, alternate two distinct host hidden vectors at position 0 and compare each output with the same call using an explicit post-copy synchronization. A deterministic ordering test can model pageable-copy completion after the normalization enqueue. Submit a pinned upload on the model stream with completion-aware reuse, or synchronize the context after the existing copy as `model.rs:1086`–`:1091` does.

## [MEDIUM] Qwen4 rejects context before its first sparse-pruning boundary

**Location** `crates/voltasass-engine/src/qwen4.rs:116`–`:120`, `:367`–`:399`, `:477`–`:486`; `crates/voltasass-engine/src/qwen4_ops.rs:567`–`:568`, `:628`–`:638`. The model and kernels cap capacity at 2,048 and every QSA call scans its whole causal cache. Indexer weights are loaded at `qwen4_loader.rs:362`–`:365` but there is no pooled-key state or selection. The spec preserves all positions through visible length 2,051 and first excludes one four-token group at 2,052. Requests needing even 2,049 positions fail despite requiring only mathematically dense attention.

**Reproduction and fix.** Check model construction at capacities 2,048 and 2,049. With a sparse implementation, construct unequal group scores and compare selected positions at lengths 2,048, 2,049, 2,051, and 2,052 across a chunk boundary. The first three retain every causal token and the final case drops the four positions of the lowest-ranked group. Extend the dense fast path through 2,051 and implement per-layer pooled raw-key state, selection, and partial-group append for longer contexts. Preserve or rebuild the indexer state when transitioning from dense to sparse.

## [MEDIUM] Qwen4 silently substitutes its RoPE base for checkpoint metadata

**Location** `crates/voltasass-engine/src/qwen4_loader.rs:285`–`:300`; `crates/voltasass-engine/src/qwen4_ops.rs:554`–`:559`; `crates/voltasass-engine/src/qwen4.rs:524`. The loader validates the rotary dimension but does not read or validate `qwen4exp.rope.freq_base`. Every token uses a hard-coded ten million. The audited checkpoint declares that value and is unaffected. A shape-compatible checkpoint with another declared base passes the checks and uses the wrong phase at nonzero positions and nonzero rotary pairs.

**Reproduction and fix.** Exercise metadata validation with otherwise supported geometry and `rope.freq_base = 10000`. Check pair 1 at position 64 against that base, or require load to reject the unsupported value. Carry validated metadata into `qsa_angles`, or enforce the base as part of the fixed-checkpoint contract.

## [MEDIUM] Dense vpack round trips silently discard MTP

**Location** `crates/voltasass-engine/src/vpack_cache.rs:139`–`:154`, `:169`–`:190`, `:311`; `crates/voltasass-engine/src/model.rs:520`–`:573`; `crates/voltasass-engine/src/speculative.rs:247`–`:248`. A Safetensors model can have resident MTP layers, but cache save emits neither the module count nor the module weights. Cache load supplies an empty MTP vector. Save succeeds even though reopening the checkpoint makes `--spec-type mtp` fail.

**Reproduction and fix.** Use the one-module Safetensors fixture from `tests/speculative_v100.rs:245`. Save and reload a vpack and assert that `num_mtp_layers()` remains one. Store MTP config and tensors in a versioned format with legacy cache support, or reject MTP-bearing models before creating a trunk-only cache.

## [MEDIUM] N-gram SSE delays all text and checks EOS, stops, and cancellation after decoding

**Location** `crates/voltasass-server/src/openai.rs:283`–`:335`, `:372`–`:395`; `crates/voltasass-engine/src/speculative.rs:299`–`:305`. N-gram dispatch runs the whole generation before examining any output IDs or invoking `emit`. A streaming client receives framing immediately and at most one text delta after every requested token has been generated. Even if EOS or a stop sequence appears in the first few tokens, decode consumes the entire budget. Reported TTFT is the engine's time to the first sampled ID and omits the time until that ID can reach the client.

**Reproduction and fix.** Use a short deterministic fixture that emits an ordinary token followed by EOS with `stream` and `speculative` enabled. Verify that the first visible event arrives before generation finishes and that decode submits no further work after EOS. Expose verified tokens incrementally, apply the existing byte-stream stop/UTF-8 handling as each verified prefix is committed, and propagate cancellation into the decode loop.

## [MEDIUM] Blocking response writes stall the sole inference scheduler

**Location** `crates/voltasass-server/src/scheduler.rs:57`–`:100`, `:107`–`:116`; `crates/voltasass-server/src/openai.rs:271`–`:275`, `:397`–`:417`; `crates/voltasass-server/src/http.rs:147`–`:150`, `:188`–`:205`. Each queued job owns the inference thread until every applicable socket write returns. A normal client experiencing network backpressure can therefore delay the next client's prompt computation even when the GPU has finished the first request. Multiple cache slots still share this scheduler.

**Reproduction and fix.** In a local scheduler test, use a response writer that pauses on its first output and a second job that records when it starts. Assert that a paused writer cannot block unrelated jobs. Move network writes into the connection workers and send response frames through per-job bounded buffers with an explicit cancellation/backpressure policy.

## [MEDIUM] HTTP/1.1 body reads start before honoring `Expect: 100-continue`

**Location** `crates/voltasass-server/src/http.rs:62`–`:99`, `:114`–`:123`; `crates/voltasass-server/src/main.rs:34`, `:59`–`:68`. A client waiting for the interim response holds its body while the server, which ignores the header, waits for that body. A legitimate request is delayed until the client falls back to sending its body, or it fails at the configured read timeout. [RFC 9110 §10.1.1](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.1.1)

**Reproduction and fix.** Use a compliant local client that waits for `100 Continue` while uploading an ordinary completion JSON body. Check that the handshake receives an interim response or a final header-based rejection before the client sends the body. Validate the request head first, then handle the expectation before reading fixed-length or chunked data.

## [LOW] GGUF metadata inspection succeeds for an incomplete file with known tensor types

**Location** `crates/voltasass-gguf/src/reader.rs:246`–`:270`, `:303`–`:308`; `crates/voltasass-gguf/src/main.rs:11`–`:18`. Opening verifies that tensor end offsets can be represented, but it does not compare them with file length. The metadata inspector exits successfully for a checkpoint copy truncated after its header. A model load finds the truncation only when it reaches the corresponding tensor, potentially after other allocations and uploads.

**Reproduction and fix.** The CPU probe used a one-value F32 fixture truncated at the beginning of its data section. `Gguf::open` succeeded and `read_tensor("x")` returned `UnexpectedEof`. Check the known tensor extents against the observed file length during normal open. Expose intentional header-only inspection separately if partial downloads are a supported workflow.

## [LOW] FP64 error metric reports infinity for a representable relative error

**Location** `crates/voltasass-verify/src/metrics.rs:65`–`:69`. For finite operands, `scale / max_ref` can overflow before multiplication by the ratio of normalized norms, even when the final relative L2 is representable.

**Reproduction and fix.** The CPU probe returned `inf` for `error_report(&[0.75; 4], &[f64::MAX, 0.75, 0.75, 0.75]).l2_rel`. The expected value is approximately `1.1984620899082105e308`. Combine the terms with exponent-aware scaling so only an out-of-range final result saturates.

## Checks completed without a finding

- The four HC streams use per-stream RMS, down division by four, 256 SiLU features and four scalar injection gates. The read weights each normalized feature by its sigmoid gate and divides the stream sum by four. The head uses the same read without injection or an extra RMS.
- PLE uses the specified wrapping integer products, per-head modulo and offset, and the `248044` predecessor boundary. The `t % 9`, `(t + 3) % 9`, and `(t + 6) % 9` slots implement lags 9, 6, and 3. The old lag-9 value is read before its slot is overwritten. A fresh request resets both token history and the ring. The current API takes unpadded single-sequence token IDs.
- GDN uses the committed GGUF value-head order `v % 16`, preserves the three raw convolution vectors, and applies `sigmoid(Z)` after per-value-head RMS. Static SM70 review found matching load waits, aligned vector register groups and addresses, and a convergent block reduction in HC normalization, the beta/alpha and shared-gate dots, and the vector GDN recurrence.
- Short-context QSA uses the 16/2 head grouping, 256-dimensional heads, a 64-coordinate split-half rotation, and the interleaved gate after value accumulation. MoE normalizes the chosen probabilities and always adds the gated shared expert. Routed expert stride multiplication in the indexed GEMM prologue uses a wide low-half multiply-add plus the high-half contribution.
- Normal Qwen4 graph reuse refreshes lexical inputs, position, length, ring slots, and RoPE data before the captured work on the same stream. The hybrid verifier's rejected suffix is excluded by live length for KV and handled by snapshot/restore plus committed-prefix replay for GDN. Dense prefill and batched verify enqueue scratch consumers in stream order. HTTP JSON escape parsing and streaming partial UTF-8 handling use byte boundaries or checked UTF-8 slicing. Standard fixed-length and chunked requests consume their bodies before keep-alive reuse.
