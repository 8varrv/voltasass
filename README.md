# VoltaSASS

VoltaSASS is a pure-Rust inference engine that runs native SM70 machine code on NVIDIA Tesla V100 GPUs. Its 14 crates have no external Rust dependencies. The toolchain emits 128-bit SASS instructions and packages them directly into ABI 7 ELF64 CUBINs. At runtime it loads the CUDA Driver API from `nvcuda.dll` on Windows or `libcuda.so.1` on Linux. Building and running inference requires no `nvcc`, `ptxas`, PTX JIT, `libcudart`, cuBLAS, or PyTorch. [Workspace](Cargo.toml) · [Emitter](crates/voltasass-toolchain/src) · [Driver loader](crates/voltasass-runtime/src/driver.rs)

| Model path | Inputs and execution |
|---|---|
| Dense Transformers | Qwen3, Qwen2.5, Llama-3 and Mistral configurations. Load a single or sharded Safetensors checkpoint or a dense `vpack` cache. The measured Qwen3 graph path uses paged FP16 KV. [Model loader](crates/voltasass-engine/src/model.rs) |
| Hybrid GDN + full attention | The `qwen35` GGUF runner executes the Qwen3.8-27B trunk with FP32 KV. The reader handles quantized tensor types including IQ4_XS, Q4_K, Q5_K, Q6_K and Q8_0. The measured IQ4_XS checkpoint mixes IQ4_XS, Q5_K, Q6_K and F32 tensors. [GGUF formats](crates/voltasass-gguf/src/dequant.rs) · [Checkpoint mapping](crates/voltasass-engine/Qwen38-27B-V100-results.md#checkpoint-mapping) |
| Hybrid MoE + N-gram (PLE) | The `qwen4exp` GGUF runner executes Qwen4-35B-A3B (40 layers: 30 GDN + 10 QSA, 256→Top-8 MoE + shared expert, 4-stream Hyper-Connections, and a 11.52 GB host-resident `IQ4_NL` N-gram lexical table with ~7.4 µs/token lookup). [Qwen4 engine](crates/voltasass-engine/src/qwen4.rs) · [MoE kernels](crates/voltasass-kernels-gemm/src/moe.rs) |

The engine CLI serves both model paths. The dense-model HTTP server supports OpenAI-compatible completions and chat completions over HTTP/1.1 with keep-alive and SSE streaming. For embedding the low-level runtime, the C17 ABI exposes contexts, weights, plans and asynchronous execution. [Server](crates/voltasass-server/src) · [C header](include/voltasass.h)

## Verified V100 decode performance

Wave 29 / High-Level Loops 1–2 measured single-request release inference on a **Tesla V100-PCIE-32GB**. Every sampled decode interval in the table showed a **250 W limit, 1380 MHz SM clock and zero active throttle flags**. The table uses the first clock-qualified run of each dense mode and one hybrid load for all modes and prompts.

| Model and prompt | Loader / KV | Load ms, eager / graph | Resident bytes | Eager tok/s | Graph tok/s | Exact IDs per mode |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B · capital | Safetensors / FP16 | 1,436.601 / 1,467.911 | 945,299,392 | 490.914 | **627.634** | 64/64 |
| Qwen3-8B · capital | v1 vpack / FP16 | 5,245.988 / 5,266.596 | 6,412,581,152 | 147.449 | **160.816** | 64/64 |
| Qwen3.8-27B IQ4_XS · capital | GGUF / FP32 | 17,646 shared | 18,657,050,624 | 50.515 | **52.921** | 32/32 |
| Same hybrid · GPU explanation | Same load | 17,646 shared | 18,657,050,624 | 50.518 | **52.897** | 48/48 |
| Qwen4-35B-A3B IQ4_XS · capital | GGUF / FP32 + Host PLE | 43,563 shared | 18,582,994,944 (+11.52 GB host) | 152.991 | **157.612** | 32/32 |
| Same MoE · GPU explanation | Same load | 43,563 shared | 18,582,994,944 (+11.52 GB host) | 152.747 | **157.097** | 48/48 |

Rates cover decode after the first token. On the two hybrid prompts, greedy, graph, adaptive and profile each reproduced all 80 archived IDs. The previous Wave 25 graph measurements were 621.485, 157.799 and 52.854 tok/s on the capital prompt for 0.6B, 8B and 27B respectively.

Wave 28B retained the D=256 hybrid attention specialization. At 16 splits and 128 tokens, median Stage 1 latency fell from 8.512 to 7.744 µs, while paired graph decode medians moved by less than 0.02%. The N8/W4 schedule change was rejected. Wave 29A kept the production GEMV schedule for all four shapes after Stream-K lost all eight grid comparisons.

| Independent V100 measurement | Result | What was measured |
|---|---:|---|
| 27B LM head / paired SwiGLU | **851.3 / 816.7 GB/s** | Logical packed-weight bytes per kernel time in the Wave 19 eager trace. |
| HMMA.884 GEMM | **75.02 TFLOPS** | Useful throughput for a 4096 × 4096 × 4096 dense tensor-core GEMM. [GEMM results](crates/voltasass-kernels-hmma/V100-results.md) |
| Causal FlashAttention prefill | **11.06 TFLOPS** | Causal useful work at S=2048, D=128, 32 query heads and 8 KV heads. [Attention results](crates/voltasass-kernels-attn/V100-results.md) |
| Gate C HBM2 read | **821.77 GB/s** | Effective read bandwidth on a 256 MiB source, with a verified checksum. The separate Gate C suite recorded a 150 W limit in its post-suite sample. |

## Quick start

Run the PowerShell examples from the repository root with Rust and Cargo installed. For inference and GPU tests, install an NVIDIA driver and provide an SM70 GPU. Set the model paths to your local checkpoints.

```powershell
cargo build --release --workspace
$dense = ".\models\Qwen3-0.6B"
$cache = ".\models\Qwen3-0.6B-vpack"
$hybrid = ".\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf"
```

**Generate and cache.** The first command loads Safetensors, writes a dense vpack and generates text. The second reloads that cache. For the hybrid, pass the GGUF file directly. An optional hybrid projection cache uses the same save/load flags and requires the original GGUF on reload. [Engine CLI](crates/voltasass-engine/src/main.rs)

```powershell
cargo run --release -p voltasass-engine -- --model $dense --save-vpack $cache --kv-format fp16 --graph --prompt "The capital of France is" --max-tokens 64
cargo run --release -p voltasass-engine -- --load-vpack $cache --kv-format fp16 --graph --prompt "The capital of France is" --max-tokens 64
cargo run --release -p voltasass-engine -- --gguf $hybrid --kv-format fp32 --graph --prompt "The capital of France is" --max-tokens 32 --print-token-ids
```

**Serve the dense model.** The server requires `--model` even when `--load-vpack` supplies the weights. Omit the cache flag to load Safetensors directly. [Server CLI](crates/voltasass-server/src/main.rs)

```powershell
cargo run --release -p voltasass-server -- --model $dense --load-vpack $cache --host 127.0.0.1 --port 8080 --kv-format fp16 --graph
```

From another PowerShell terminal, list the models and submit a streaming chat request. The server also exposes `GET /health` and `POST /v1/completions`. [HTTP verification](crates/voltasass-server/V100-results.md)

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models
$body = '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32,"stream":true}'
$body | curl.exe -sS -N -H "Content-Type: application/json" --data-binary '@-' http://127.0.0.1:8080/v1/chat/completions
```

**Run the GPU release tests.** High-Level Loop 2 recorded 113 passes across the full workspace. The opt-in V100 argmax timing case also passed separately (114 distinct passes, zero failures).

```powershell
$env:RUST_TEST_THREADS = "1"
cargo test --release --workspace
```

## Workspace architecture

| Crate | Role |
|---|---|
| [voltasass-core](crates/voltasass-core) | Shared SM70 hardware constants, control fields, kernel manifests and layout descriptors. |
| [voltasass-toolchain](crates/voltasass-toolchain) | Encodes SM70 instructions and emits loadable ELF64 CUBINs. |
| [voltasass-pack](crates/voltasass-pack) | Quantizes weights, packs QPN tiles, converts FP16 and hashes packed payloads. |
| [voltasass-verify](crates/voltasass-verify) | CPU FP64 reference operators, numerical error metrics and decode bandwidth estimates. |
| [voltasass-runtime](crates/voltasass-runtime) | CUDA driver binding, device contexts and memory, kernel registry, graph capture/replay and C ABI. |
| [voltasass-bench](crates/voltasass-bench) | Gate C calibration for HBM, L2 and launch overhead. |
| [voltasass-kernels-gemm](crates/voltasass-kernels-gemm) | Quantized W4A16 QPN GEMV, paired gate/up SwiGLU and HMMA prefill GEMM. |
| [voltasass-kernels-hmma](crates/voltasass-kernels-hmma) | Dense FP16-input, FP32-accumulating Volta tensor-core GEMM. |
| [voltasass-kernels-ops](crates/voltasass-kernels-ops) | RMSNorm, residual updates, SwiGLU, RoPE and GPU argmax. |
| [voltasass-kernels-attn](crates/voltasass-kernels-attn) | Split-KV decode, paged KV attention and causal tensor-core prefill. |
| [voltasass-gguf](crates/voltasass-gguf) | GGUF metadata and tensor reader, GGML block decoding and checkpoint inspection. |
| [voltasass-engine](crates/voltasass-engine) | Model loading and caching, tokenizer, dense and hybrid execution, generation and CLI. |
| [voltasass-server](crates/voltasass-server) | Dense inference over HTTP, OpenAI-compatible JSON endpoints and SSE token streaming. |
| [voltasass-poc](crates/voltasass-poc) | Live V100 proof of concept for device discovery, CUBIN loading, kernel launches and reference checks. |

## SM70 engineering lessons

### Changes retained in the engine

- **Quantized projection loads.** The K32 QPN layout supports 128-bit `LDG.E.128` weight loads. Wave 17 used real SM70 operand reuse (raw bit 109 set) and `F_refill2` to issue two packed-code refills 34 instructions earlier. For selected down projections, the later N8/W4 kernel uses 64 registers per thread, allowing eight 128-thread CTAs per SM by register capacity. [Wave 17 disassembly](crates/voltasass-engine/Qwen38-27B-V100-results.md)
- **GDN cache eviction.** A 3 MiB recurrent-state write slowed the following FFN. Selecting normal eviction for weight reads in GDN `out_proj` removed the downstream timing anomaly. The weighted gap fell from +0.945 to −0.006 ms/tok. The experiments implicate dirty L2 lines through their timing effects.
- **Norm and QKV preparation.** A 256-thread Vec4 RMSNorm keeps activations and gamma in registers across the reduction. On the dense D=128 path (both graph and eager), fused QKV preparation replaced four launches with one.
- **First-page attention and single-copy weights.** For eligible D=128 FP16 single-split graph buckets with at least two query heads per KV head, attention writes output and log-sum-exp directly, eliminating the merge. K32-native `HMMA.884` lets prefill and decode share aligned trunk weights, reclaiming **3,581,411,328 bytes** on 8B (plus shared rotary/scratch buffers reclaiming another ~98 MB). The two-stage GPU argmax uses 128-bit vector loads for the logits scan. [Ops kernels](crates/voltasass-kernels-ops/src)
- **High-level runtime & loader optimizations.** Pinned same-stream graph input uploads eliminate per-token `cuCtxSynchronize`, GPU `STG.E.128` zero-fill cuts hybrid state reset from 50.03 ms to 0.36 ms (eliminating 156.9 MB HtoD), and `std::thread::scope` parallel repacking cuts uncached 27B GGUF load from 33.0 s to 17.6 s and 0.6B Safetensors load from 3.26 s to 1.44 s.
- **MoE vs. Dense optimization (Qwen4-35B-A3B, Waves 31–34).** Unlike the 27B dense hybrid (257 large HBM-saturated GEMVs at 241–247 W), Qwen4-35B-A3B activates ~3.09 GB/token across many small matrices and 4-stream Hyper-Connections, making it launch-count and SM-occupancy bound. Vectorizing the 2-stage router (`56.6 → 7.4 µs`), fusing GDN/QSA prep (`130 → 40` launches), fusing `moe_reduce + hc_inject + hc_stream_norm` (`-120` launches), fusing `shared_gate` into the 257th router CTA (`-40` launches), and moving `hc_down` (`260×8192` × 81) from `N8/W4` (33 CTAs) to `N4/W8` (65 CTAs on 80 SMs, `1,119 → 542 µs`) cut per-token launches from 1,156 to 825 and lifted 250 W V100 graph decode from **61.84 → 157.61 tok/s** (**2.55×**, exact 80/80 greedy IDs).
- **Speculative decoding & Verify redesign (Dense vs. Hybrid-Dense vs. MoE, Waves 35–38).** Batched `K32 HMMA.884` verification (`M <= 8`, single HMMA tile) delivers large lossless gains on weight-bandwidth-bound dense models: **Qwen3-8B** N-gram `K=4` jumps from `143.0 → 200.1 tok/s` (**+39.9%**) on YAML editing, and **Qwen3.8-27B** N-gram jumps from `52.8 → 105.2 tok/s` (**1.99×**, `K=7`) on YAML editing and `52.8 → 61.2 tok/s` (**+15.8%**, `K=4`) on Rust code generation with identical output. For **Qwen4-35B-A3B** (MoE), Wave 37–38 introduced pure-FP32 multi-vector `K32 GEMV` kernels (`M=1..8`, `0 ULP` bit-exact with serial GEMV, zero register spills, `HC down` 3.1–3.7× faster than compensated HMMA), contiguous `[M, D]` scratch, single-snapshot GDN replay, and per-`M` **Replay Graphs** — slashing `K=1` verify from `29.5 → 10.7 ms/step` (**2.75×**) and lifting **Native MTP (`blk.40`, `0.74 ms/draft`, `rel L2 = 4.36e-7`) `K=1` to `172.79 tok/s`** (**+12.7%** over the `153.27 tok/s` Baseline Replay Graph, 36/36 exact greedy parity). `voltasass-verify` now consolidates CPU FP64 oracles for GDN, HC, PLE, MoE, and speculative parity contracts.
- **Advanced speculative architectures & engine/server production features (Waves 39–41).** Added and optimized native SM70 **DFlash 2** (`-3.1%` to `-19.4%` block latency, `39.4 µs/draft` at `H=2048, B=8`), **EAGLE-3.1** (`-39.5%` to `-52.4%` step latency), **2D Tree Attention** (`-19.3%` to `-37.1%` across all 12 shapes) + GPU KV compaction, **SuffixDecoding / Lookahead / Medusa / Hydra** (`6.95×` Viterbi, `4.29×` EAGLE-3 tree), **Structured Output & Advanced Samplers** (JSON Schema / GBNF / Regex, Min-P / Typical-P / DRY / XTC / Mirostat v2 / Top-Logprobs, `<think>` & `<tool_call>` streaming), **Serving** (`GET /metrics` Prometheus, `RadixPrefixCache`, `ContinuousBatchScheduler`, SHA-256 `KvSessionSnapshot`, OpenAI `response_format` / `reasoning_content` / `tool_calls`), and **Architecture Extensions** (Dynamic Multi-LoRA, Gemma Logit Soft-Capping, YaRN / LongRoPE, DeepSeek-V3 MLA with latent RMSNorms, and 4-bit KV cache). All 14 crates pass serial V100 GPU release tests with zero warnings and zero failures; detailed V100 measurements and audit reports are archived in [results/](results/).
- **Correctness & SASS hazard hardening.** Audited all 14 crates and fixed Qwen4 whole-piece vocabulary lookup (matching `llama.cpp` prior to BPE merges), metadata-driven `qwen4exp.rope.freq_base`, SM70 read-barrier placement before address overwrite in RoPE/embedding kernels, `splitkv` devpos empty-prefix guard, scheduler incoming-stall/wait-NOP/predicate-to-memory rules, sign-conditioned paired SiLU, `Vpack::from_parts` SHA-256/scale validation, MTP H2D sync, HTTP `Expect: 100-continue`, GGUF extent bounds, and exponent-safe FP64 `l2_rel`.

### Experiments that missed their target

| Experiment | V100 evidence and decision |
|---|---|
| `HFMA2.F32` for FP32-equivalent accumulation | Hardware witnesses showed FP16 truncation on tested A/C inputs. An above-range C input produced 65,504 and cancellation witnesses lost their residual. Keep FP32 FFMA where FP32 equivalence is required. |
| Register-bank permutation (`E_bank`), activation evict-last (`.EL`) and pipe interleaving | Removing same-parity source triples, changing activation residency and reordering independent arithmetic yielded no repeatable graph win on both prompts. The combination chosen from isolated timings slowed both. |
| Split-K on `down_residual` | Two-way splitting wrote 40 KiB of partials. Merging them in the next norm raised its time from 3.616 to 5.640 µs and slowed both graph runs. Retain one-stage down projection. |
| On-the-fly RMSNorm inside GEMV | Register count rose from 94 to 112, and CTAs repeated normalization work. Saving a launch tied the control on 0.6B QKV and added 3.072–24.576 µs on the other six projections. |
| Mirage-style persistent megakernel for the FFN | Combining phases required 124 registers/thread, limited residency to four CTAs/SM and introduced software grid barriers. The production four-kernel CUDA Graph won at all three scales. |
| Stream-K / striped partitioning on wave-quantized shapes | With byte-identical 384-instruction hot loops, production `K32 N16/W4` beat both `P=320` and `P=400` striped grids on all four shapes (+0.070 to +0.434 ms/tok). |

### MTP break-even analysis and Go/No-Go decision on SM70 (Tesla V100)

Speculative decoding with native Multi-Token Prediction (MTP) is governed by two break-even conditions against single-token decode latency `T_base`:

- **Total-step condition:** `E[tokens] > (T_draft(k) + T_verify(1+k)) / T_base`
- **Marginal increment condition:** `alpha^k > (ΔT_draft + ΔT_verify) / T_base`

On a **Tesla V100-PCIE-32GB** running `Qwen4-35B-A3B-IQ4_XS.gguf` (100% greedy parity), extreme SM70 optimization reduced the 30-layer GDN state backup from `62.81 MiB → 2.88 MiB` (cutting workspace VRAM from `79.1 → 23.8 MiB`, `-70%`), fused 4-stream `eh_proj` into a single `multivec` launch, and captured post-processing into persistent `settle_graphs`. That implementation reported `T_verify(M=2) = 10.51 ms` (`1.55×`) against `T_base = 6.76 ms/tok` (`147.86 tok/s`). This is an observed host timing region, not a hardware lower bound; asynchronous settle work can also be charged to the next draft region.

Two architectural costs contribute to the measured break-even acceptance rate of **~66–74%**:

- **256-expert Top-8 MoE expansion:** Moving from `M=1` to `M=2` can double the number of distinct active experts. The current indexed path issues weight loads and decoding per candidate, including when expert IDs overlap; disjoint experts limit possible cross-token reuse.
- **Per-draft LM head bandwidth:** Every MTP draft step must read `output.weight` (`248,320 × 2,048` ≈ `254 MiB` ≈ `0.34 ms` on V100 HBM2).

The table below predates the [Verify dispatch rework](results/moe_verify_dispatch_rework.md). The new path retains N8/W4 candidate grids for small M=2/3 projections and fuses each GDN layer's candidate filters plus convolution snapshot into one native SASS launch. `VOLTASASS_QWEN4_VERIFY=legacy` selects the previous path; `optimized` is the default and is fixed at model load. Build, CPU checks and emitter inspection are recorded in the rework note. New V100 throughput and full-model parity measurements are pending.

| Mode | Combined (3 prompts) | Speedup | France | GPU | YAML | Go / No-Go decision |
|---|---:|---:|---:|---:|---:|---|
| Baseline (`none`) | **147.86 tok/s** | **1.000×** | 147.89 | 148.20 | 147.48 | Recommended default for general chat (`none` 1-shot Graph) |
| Fixed `MTP k=1` | **142.26 tok/s** | **0.962×** | 139.72 | 129.28 | 161.39 | **No-Go** as an always-on default |
| Fixed `MTP k=2` | **127.42 tok/s** | **0.862×** | 132.39 | 107.27 | 149.96 | **No-Go** |
| `Adaptive k∈{0,1,2}` (`generate_with_adaptive_mtp`) | **150.88 tok/s** | **1.020×** | 145.32 (-1.7%) | 145.24 (-2.0%) | **163.49 (+10.9%)** | **Conditional Go** as opt-in for structured output & code completion |
