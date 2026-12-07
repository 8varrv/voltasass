# Qwen3.8-27B IQ4_XS on Tesla V100-PCIE-32GB

## Wave 18C, 250 W

Two full-attention fusions removed 32 graph nodes per token. A vector weight load and overlapping input/history reads accelerated GDN conv4. In four alternating rounds on one resident model, the retained build beat the Wave 18B control on both prompts in every round.

| Matched graph decode | Capital, tok/s | GPU, tok/s |
|---|---:|---:|
| Wave 18B control, median | 52.150 | 52.116 |
| Wave 18C, median | **52.524** | **52.528** |
| Final Wave 18C `bench_hybrid` | **53.005** | **52.946** |

Median within-round gains were **0.140 / 0.148 ms per token** (+0.73% / +0.78%). The final run matched all 80 Wave 18B token IDs in each of the four modes. All 35 inference telemetry samples showed a 250 W limit, 1380 MHz SM and zero clock-event mask. Both release suites passed, totaling 37 tests. The GDN state store and output eviction policy retain their Wave 18B settings. [Wave 18C measurements and telemetry](../../results/wave18c_non_gemv_fusion.md)

## Waves 18A and 18B, 250 W

| Single-graph decode | Capital, tok/s | GPU, tok/s |
|---|---:|---:|
| Wave 17 | 48.751 | 48.719 |
| Wave 18A, published repeat | 52.298 | 52.253 |
| Wave 18A, matched Wave 18B control median | 51.789 | 51.769 |
| Wave 18B, 256-thread norms, matched median | 52.128 | 52.095 |
| Wave 18B, final release run | 52.136 | 52.096 |

Wave 18A recovered FFN throughput after GDN state writes by selecting normal eviction for the mixer output projection. Wave 18B retained that policy and introduced a 256-thread aligned norm for the 5120-wide hybrid decoder. In nine alternating graph comparisons per prompt, the new norms saved 0.125 / 0.121 ms per token against the resident Wave 18A control. The two-way split-down trial measured 51.813 / 51.786 tok/s with fused reduction. Production uses one-stage projections. All 80 generated IDs matched Waves 17 and 18A across all four decode modes. [Wave 18A report](../../results/wave18a_gdn_anomaly.md) · [Wave 18B report and telemetry](../../results/wave18b_splitk_norm.md)

## Wave 17 (250 W + SM70 `.reuse` & `F_refill2`)

Single-graph decode reached **48.751 tok/s** on the capital prompt and **48.719 tok/s** on the GPU prompt. At the same 250 W limit, Wave 17 gained 0.105 and 0.020 tok/s over the supplied Wave 16 run. Against the fresh pre-change executable used for the token-ID comparison, the gains were 0.050 and 0.029 tok/s. These single-run differences are too small to establish a repeatable speedup.

| Build and power limit | Capital tok/s | ms/tok | % of 60.8 | GPU tok/s | ms/tok | % of 60.8 |
|---|---:|---:|---:|---:|---:|---:|
| Wave 16, 150 W | — | — | — | — | — | — |
| Wave 16, 250 W, supplied run | 48.646 | 20.557 | 80.01% | 48.699 | 20.534 | 80.10% |
| Wave 16, 250 W, fresh pre-change run | 48.701 | 20.533 | 80.10% | 48.690 | 20.538 | 80.08% |
| Wave 17, 250 W | 48.751 | 20.512 | 80.18% | 48.719 | 20.526 | 80.13% |

The archived 150 W Wave 16 run measured 18.954622 ms/token for six projection kernels combined. It did not time end-to-end decode, so the table leaves those cells open. [Wave 16 measurements](../voltasass-kernels-gemm/V100-results.md)

The V100 ran at 1380 MHz in 115 of 120 decode samples and at 1230–1357 MHz in the other five. All 120 reported a 250 W limit and a `0x0` clock-event mask. Peak sampled power was 217.92 W, compared with 216.7 W in the 250 W Wave 16 run. Samples span the first capital prompt through 23:06:13.397 JST, about one second before the final GPU profile output. [Wave 17 telemetry](../../results/wave17_bench_telemetry.csv)

Greedy, graph, adaptive and profile each reproduced all 32 capital and 48 GPU token IDs from a fresh run of the pre-change Wave 16 executable. Wave 17 replayed 32 and 48 graphs respectively. Both decoded continuations also matched the Wave 14/15 publication in all four modes. The available Wave 14/15 report preserves the strings and counts but omits the raw ID arrays. [Benchmark output](../../target/wave17-hybrid.log) · [Wave 16 reference IDs](../../target/wave17-baseline.log)

| Selected K32/N16/W4 kernel | Event median (µs) | GB/s | Registers | LOP3 operands with `.reuse` |
|---|---:|---:|---:|---:|
| GDN store | 60.928 | 714.1 | 94 | 32 |
| Paired SwiGLU | 117.216 | 784.1 | 94 | 32 |
| Down + residual | 65.344 | 703.3 | 102 | 32 |

The `k32` example took the median of 63 retained event samples after four shape-sized conditioning launches per sample. Across all seven shapes and tested K32 configurations it found zero non-finite outputs and a worst FP64 relative L2 of 2.94 × 10⁻⁷ (limit 5 × 10⁻⁴). [Microbenchmark output](../../target/wave17-k32.log)

Both `nvdisasm -c` and `cuobjdump` showed 32 real LOP3 reuse modifiers per image. Each complete image differed from its archived `F_refill2` counterpart only at raw bit 109 on those 32 instructions. This preserves the register count, instruction count, barriers and FP32 accumulation order. The R32 and R72 refill-to-wait distances grew from 98 to 132 and from 100 to 134 instructions. [GDN CUBIN](../../results/wave17_k32_gdn_store.cubin) · [Paired CUBIN](../../results/wave17_k32_paired_swiglu.cubin) · [Down CUBIN](../../results/wave17_k32_down_residual.cubin)

All 42 release tests passed across `voltasass-core`, `voltasass-toolchain`, `voltasass-kernels-gemm` and `voltasass-engine`. [Release test output](../../target/wave17-release-tests.log)

## Wave 15 K32 vector loads

Single-graph decode on the local V100 reached **44.643 tok/s** for the capital prompt and **43.102 tok/s** for the GPU prompt. All 80 output IDs and both decoded strings matched a fresh run of the unmodified Wave 14 engine in every benchmark mode and in four separate eager and graph CLI processes. The benchmark observed 32 and 48 graph launches respectively, one per output ID. [Exact generated continuations](#exact-generated-continuations)

| Capital prompt | Decode mode | tok/s | ms/tok | % of 60.8 tok/s |
|---|---|---:|---:|---:|
| Wave 11 | Eager | 34.706 | 28.813 | 57.08% |
| Wave 12 | Segmented graph | 43.781 | 22.841 | 72.01% |
| Wave 13 | Segmented graph | 44.464 | 22.490 | 73.13% |
| Wave 14 | Single graph | 44.527 | 22.458 | 73.24% |
| Wave 15 | Single graph, K32 `LDG.E.128` | 44.643 | 22.400 | 73.43% |

| Prompt | Mode | Benchmark TTFT (ms) | Benchmark tok/s | Benchmark ms/tok | % of 60.8 tok/s | CLI tok/s |
|---|---|---:|---:|---:|---:|---:|
| Capital, 32 outputs | Eager | 106.582 | 44.155 | 22.647 | 72.62% | 44.094 |
| Capital, 32 outputs | Graph | 107.222 | 44.643 | 22.400 | 73.43% | 44.526 |
| GPU, 48 outputs | Eager | 237.466 | 42.882 | 23.320 | 70.53% | 42.869 |
| GPU, 48 outputs | Graph | 237.124 | 43.102 | 23.201 | 70.89% | 43.184 |

The benchmark used capacity 128 and timed 31 and 47 decode steps after the first output. The fresh K16 graph run measured 44.930 and 43.413 tok/s on the same prompts. K32 exceeded the published Wave 14 measurements by 0.26% and 0.06% and fell below the fresh K16 measurements by 0.64% and 0.72%. These runs do not establish a repeatable end-to-end speedup.

All 48 GDN and 16 full-attention blocks use N16/W4 K32 kernels for the joined input, mixer output, paired Gate/Up SwiGLU and in-place FFN down projections. The LM head uses K16. The loader converts one tile of weight codes at a time after processing the K16 cache records and assembling joined matrices. Both benchmark builds reported 18,657,050,624 resident bytes.

### Wave 15 release verification

Two additional graph CLI processes exercised `--save-vpack` and `--load-vpack` on the real checkpoint. Each reproduced all 32 capital-prompt IDs. Cache creation and model loading took 37.264 s together, and loading the saved cache took 22.658 s.

Using `$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w15b"`, the benchmark and four CLI commands in the Wave 14 reproduction block ran against `Qwen3.8-27B-Uncensored-IQ4_XS.gguf`. The command `cargo test --release -p voltasass-engine -- --nocapture` exited with code 0. All 25 existing tests passed, with zero failed, ignored, measured or filtered out.

| Target | Passed | Time (s) |
|---|---:|---:|
| Library | 13 | 1.50 |
| Binary | 0 | 0.00 |
| e2e | 2 | 1.25 |
| model_e2e | 2 | 1.02 |
| real_qwen3 | 1 | 21.76 |
| safetensors | 3 | 0.03 |
| speculative_v100 | 4 | 12.78 |
| Doc tests | 0 | 0.00 |

## Wave 14 single-graph decode

On the local Tesla V100-PCIE-32GB, `bench_hybrid` recorded **32 graph launches for 32 output IDs** on the capital prompt and **48 for 48** on the GPU prompt. Eager recorded zero. All 80 IDs matched across eager, graph, adaptive and layer-profiled generation. Four independent CLI processes reproduced the same IDs and the strings in [Exact generated continuations](#exact-generated-continuations), including the GPU prompt's end-of-text marker and subsequent tokens.

| Capital prompt progression | Mode | tok/s | ms/tok | % of 60.8 tok/s |
|---|---|---:|---:|---:|
| Wave 11 | Eager | 34.706 | 28.813 | 57.08% |
| Wave 12 | Segmented graph | 43.781 | 22.841 | 72.01% |
| Wave 13 | Segmented graph | 44.464 | 22.490 | 73.13% |
| Wave 14 | Single graph | 44.527 | 22.458 | 73.24% |

The 60.8 tok/s HBM2 throughput reference corresponds to a theoretical latency floor of 16.447 ms/tok. Each percentage divides observed throughput by that reference. The final Wave 14 graph measurements exceed the Wave 13 values by 0.14% on the capital prompt and 0.16% on the GPU prompt. An earlier Wave 14 run measured 44.866 and 43.422 tok/s respectively. The variation between runs exceeds the final measured differences from Wave 13.

| Prompt | Mode | Benchmark TTFT (ms) | Benchmark tok/s | Benchmark ms/tok | % of reference | CLI tok/s |
|---|---|---:|---:|---:|---:|---:|
| Capital, 32 outputs | Eager | 105.145 | 44.311 | 22.568 | 72.88% | 44.452 |
| Capital, 32 outputs | Graph | 104.984 | 44.527 | 22.458 | 73.24% | 44.769 |
| GPU, 48 outputs | Eager | 235.384 | 42.932 | 23.293 | 70.61% | 43.211 |
| GPU, 48 outputs | Graph | 234.954 | 43.078 | 23.214 | 70.85% | 43.336 |

The benchmark used capacity 128. Decode rates cover the 31 and 47 steps after the first output. The graph launch counter includes the first output during prompt evaluation. For each output a stream-ordered input kernel copies the selected embedding and writes the position and live KV length. One graph then runs the 48 GDN blocks, 16 full-attention blocks, final RMSNorm, LM head and both argmax stages. The host reads the 8-byte winning record after stream synchronization. All layers use the in-place down projection, eliminating 64 residual-add launches per step. The full-attention layers reuse one device-length Split-KV workspace on the same stream.

The Wave 14 release suite exited with code 0. All 25 tests passed, with zero failed, ignored, measured or filtered out.

| Release target | Passed | Time (s) |
|---|---:|---:|
| Library | 13 | 1.47 |
| Binary | 0 | 0.00 |
| e2e | 2 | 1.18 |
| model_e2e | 2 | 0.91 |
| real_qwen3 | 1 | 20.32 |
| safetensors | 3 | 0.02 |
| speculative_v100 | 4 | 11.24 |
| Doc tests | 0 | 0.00 |

Reproduce on the local V100 with these PowerShell commands.

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w14"
$m = "D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf"
cargo run --release -p voltasass-engine --example bench_hybrid -- $m
foreach ($graphArgs in @("eager", "graph")) {
    $opts = @()
    if ($graphArgs -eq "graph") { $opts += "--graph" }
    cargo run --release -p voltasass-engine -- --gguf $m --prompt "The capital of France is" --max-tokens 32 --print-token-ids @opts
    cargo run --release -p voltasass-engine -- --gguf $m --prompt "Explain how a GPU works in one concise sentence:" --max-tokens 48 --print-token-ids @opts
}
cargo test --release -p voltasass-engine -- --nocapture
```

## Wave 13 results

On the Tesla V100-PCIE-32GB, block 0's GDN recurrence took **9.196 µs**, down from **20.004 µs** in the earlier CUPTI audit. That is a **2.18× speedup** and **684 GB/s** of logical FP32 state traffic. In the full model, graph decode reached **44.464 tok/s** on the capital prompt and **43.010 tok/s** on the GPU prompt.

| Prompt | Decode mode | Wave 12 tok/s | Wave 13 tok/s | Wave 13 ms/tok | Change |
|---|---|---:|---:|---:|---:|
| Capital | Eager | 42.266 | 43.791 | 22.836 | +3.61% |
| Capital | Graph | 43.781 | 44.464 | 22.490 | +1.56% |
| GPU explanation | Eager | 41.750 | 42.817 | 23.355 | +2.56% |
| GPU explanation | Graph | 42.848 | 43.010 | 23.250 | +0.38% |

Each cell represents one unprofiled `bench_hybrid` run at capacity 128. Decode timing covers 31 and 47 steps after the first output. Capital TTFT was 105.936 ms eager and 104.619 ms graph. GPU TTFT was 238.620 ms eager and 234.612 ms graph. The small GPU-prompt graph difference is within the range where run-to-run variation matters. Eager, graph, adaptive and profile modes agreed on all 32 and 48 generated IDs. Both decoded strings matched the historical continuations below, including special tokens. The capital prompt accepted 9 of 15 proposed tokens across three rollbacks.

Four separate CLI processes also matched all benchmark IDs using their prompt-dependent cache capacities. Capital measured 43.826 tok/s eager and 44.510 with `--graph`. The GPU prompt measured 42.939 and 43.284 tok/s respectively.

### Kernel measurements

CUDA 12.6 nvprof traced eager generation from `Hello` for 16 output IDs on the real GGUF. The means exclude prompt evaluation. Block 0 contributes one observation per decode step. The all-layer columns aggregate 720 GDN or 240 full-attention launches across those 15 steps. [Earlier GDN audit](../../results/bottleneck_gdn_27b.md)

| Kernel | Block 0 mean µs | All relevant layers mean µs |
|---|---:|---:|
| GDN conv4, SiLU, Q/K L2 norm and gate preparation | 6.583 | 6.649 |
| GDN state recurrence | 9.196 | 9.334 |
| GDN per-head RMSNorm and SiLU gate | 3.887 | 3.934 |
| Full-attention Q gather, RMSNorm and partial RoPE | — | 5.737 |
| Full-attention K RMSNorm, partial RoPE and K/V append | — | 5.752 |

Block 0's recurrence ranged from 8.448 to 9.696 µs. Throughput uses 6,291,456 logical state bytes per block, counting one read and one write per element. Actual HBM traffic was not measured. Disassembly shows `LDG.E.128.SYS R24, [R20]` and `STG.E.128.SYS [R20], R24` for state, plus two 128-bit loads for Q and K. Each 256-thread CTA covers eight state rows. The convolution kernel computes decay and beta once per value head.

The two GDN fusions remove 96 launches per token. Full-attention preparation goes from seven launches to two, saving another 80. The trace contains 677 kernels per model step. Embedding lookup writes the step's device position on the decode stream. Both RoPE operations and the K/V cache append read that position within the captured prefix. The existing Split-KV dispatch still receives its live split bounds from the host.

### Numerical verification

The independent block-0 benchmark used actual GGUF convolution taps, decay coefficients and timestep biases with eight deterministic projection inputs. It checked all 786,432 FP32 state elements and all 6,144 outputs after every step. It expanded each tiled GGUF key head for the grouped-head interface in `gdn.rs`. The FP64 calculation independently applied convolution, SiLU, normalization, recurrence and readout.

| Reference | Worst step state relative L2 | Worst step output relative L2 | Non-finite values |
|---|---:|---:|---:|
| FP32 `gdn.rs` | 2.082e-7 | 3.920e-7 | 0 |
| FP64 | 1.480e-7 | 2.467e-7 | 0 |

The final release suite exited with code 0. All **25 passed**, with zero failed, ignored, measured or filtered out. The library passed 13, e2e passed 2, model_e2e passed 2, real_qwen3 passed 1, safetensors passed 3 and speculative_v100 passed 4. Binary and doc-test targets had zero tests. An earlier suite invocation stopped in the independent Qwen3-0.6B `live_checkpoint` test with `no candidate token`. The full rerun passed without an engine source change between attempts.

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w13"
$m = "D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf"
cargo run --release -p voltasass-engine --example bench_gdn_recurrence -- $m
cargo run --release -p voltasass-engine --example bench_hybrid -- $m
cargo test --release -p voltasass-engine -- --nocapture
```

## Wave 12 results

The integrated release includes the engine changes and the updated 5,120-wide RMSNorm kernels. At the same 128-token KV capacity used in Wave 11, graph decode reached **43.781 tok/s on the capital prompt** and **42.848 tok/s on the GPU explanation**. Both modes produced the exact continuations printed below. The benchmark compared all 32 and 48 generated token IDs against eager decoding and also checked adaptive n-gram replay, including three rollbacks on the capital prompt.

| Prompt | Wave 12 mode | Wave 11 eager tok/s | Wave 11 ms/tok | Wave 12 tok/s | Wave 12 ms/tok | Speedup vs Wave 11 |
|---|---|---:|---:|---:|---:|---:|
| Capital | Eager | 34.706 | 28.813 | 42.266 | 23.660 | 1.218× |
| Capital | Graph | 34.706 | 28.813 | 43.781 | 22.841 | 1.261× |
| GPU explanation | Eager | 33.939 | 29.465 | 41.750 | 23.952 | 1.230× |
| GPU explanation | Graph | 33.939 | 29.465 | 42.848 | 23.338 | 1.263× |

One timed run per cell on the local Tesla V100-PCIE-32GB. Decode covers 31 and 47 steps after the first generated token. Graph capture took place during prompt evaluation. Capital TTFT was 112.074 ms eager and 108.272 ms with graphs. GPU explanation TTFT was 248.635 and 239.502 ms respectively. Uncached loading took 25.461 s and the observed device-memory delta was 18,659,147,776 bytes.

The loader uploads one 16,480-row input matrix per GDN block and one 14,336-row matrix per full-attention block. It retains the existing projection-cache format and joins the packed code and scale planes before upload. The two 48-row controls share a physical N32 tile. Full attention uses one D=256 Split-KV stage 1 grid and one merge per layer. Both stages share a request-independent scratch allocation. The head pitch is the KV capacity, and the split bounds come from the live sequence length. Graph replay covers each GDN block and the position-independent portions of each full-attention block.

Four separate CLI processes also exercised both prompts with and without `--graph` before the RMSNorm rebuild. The CLI chose capacities of 55 and 95. Capital measured 38.289 tok/s eager and 39.454 tok/s graph. GPU explanation measured 38.178 and 39.286 tok/s respectively. All 80 output IDs matched across CLI modes.

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w12"
$m = "D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf"
cargo run --release -p voltasass-engine --example bench_hybrid -- $m
cargo run --release -p voltasass-engine -- --gguf $m --prompt "The capital of France is" --max-tokens 32 --print-token-ids --graph
cargo run --release -p voltasass-engine -- --gguf $m --prompt "Explain how a GPU works in one concise sentence:" --max-tokens 48 --print-token-ids --graph
cargo test --release -p voltasass-engine -- --nocapture
```

The integrated release suite exited with code 0. All 25 tests passed, with zero failed, ignored, measured or filtered out. The library passed 13, e2e passed 2, model_e2e passed 2, real_qwen3 passed 1, safetensors passed 3 and speculative_v100 passed 4. The binary and doc-test targets each contained zero tests.

## Wave 11 results

On 2026-12-07 the native SM70 engine generated both fixed-length continuations from the local GGUF. The adaptive and greedy token IDs matched at every position. The capital prompt exercised three recurrent-state rollbacks. The GPU prompt produced no draft candidates.

## Decode measurements

| Prompt | Output tokens | Mode | TTFT (ms) | Decode (tok/s) | Accepted / proposed | Acceptance |
|---|---:|---|---:|---:|---:|---:|
| Capital | 32 | Greedy | 138.782 | 34.706 | — | — |
| Capital | 32 | Adaptive n-gram | 136.225 | 28.192 | 9 / 15 | 60% |
| GPU | 48 | Greedy | 299.814 | 33.939 | — | — |
| GPU | 48 | Adaptive n-gram | 300.476 | 33.940 | 0 / 0 | N/A |

Single timed run per cell on the Tesla V100-PCIE-32GB (TCC, driver 561.17). TTFT covers serial prompt evaluation through the first greedy ID, after tokenization and request-state initialization. Decode throughput counts the remaining 31 or 47 tokens. N-gram lookup used lengths 2–5 and adaptive draft width 1–4. The verifier executes candidate tokens serially, checkpoints the recurrent state and convolution history, and replays saved GDN projection inputs through the accepted prefix after a rejection. Its overhead reduced throughput by 18.8% on the capital prompt.

Uncached loading took **25.831 s** and the measured decrease in free device memory was **18,707,382,272 bytes** (17.42 GiB) at 128-token capacity. That interval includes tokenizer construction, native kernel loading, parallel tile repacking, HBM upload and scratch allocation. The loader used up to 16 CPU threads on an AMD Ryzen 7 5700X. Embeddings were expanded in 1,024-row FP32 slabs. The quantized projection matrices were repacked directly into Q4S-G128 QPN buffers one matrix or gate/up pair at a time. The adaptive request additionally reserves 156,893,184 bytes of device checkpoint data and 9,922,560 bytes for replay records at width four.

In separate CLI launches, writing the optional 13,215,451,482-byte cache took **33.991 s** including model load. Reloading it with the original GGUF took **19.548 s** including checksum verification and device upload. Both returned the same 32 capital-prompt token IDs. Use `--gguf FILE --save-vpack DIR` to create the projection cache and `--gguf FILE --load-vpack DIR` to reuse it. Filesystem cache state was uncontrolled.

### Decode time by layer type

These figures are averages in milliseconds per decoded token from separate greedy profiling runs. Each block measurement includes its norms, mixer, residuals and MLP. Synchronizing the stream after each block adds profiling overhead. The head measurement includes final norm, projection, argmax and the device-to-host read.

| Prompt | 48 GDN blocks | 16 full-attention blocks | LM head |
|---|---:|---:|---:|
| Capital | 20.984 | 7.557 | 0.869 |
| GPU | 20.938 | 8.124 | 0.867 |

## Exact generated continuations

The JSON strings preserve leading spaces, newlines, and special tokens. The fixed-count benchmark consumed 32 and 48 output tokens respectively. The model gave the requested GPU explanation before continuing past its end-of-text marker.

**The capital of France is** (5 prompt tokens)

```json
" Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome.\nThe capital of Spain is Madrid.\nThe capital of Portugal is"
```

**Explain how a GPU works in one concise sentence:** (11 prompt tokens)

```json
"\n\nA GPU processes massive parallel computations by using thousands of small, specialized cores to perform the same operation on many data points simultaneously, making it ideal for graphics rendering and other data-parallel workloads.<|endoftext|><|im_start|><|im_start|><think>\nThe user wants"
```

## Checkpoint mapping

`Gguf::open` read the 15,309,039,200-byte checkpoint. The header declares 65 blocks and one NextN block. The trunk uses blocks 0–63, with full attention at indices 3, 7, …, 63. The attached MTP block 64 is outside this trunk. The file contains 440 IQ4_XS, 360 F32, 65 Q5_K and one Q6_K tensor. Its byte-BPE vocabulary has 248,320 entries and 247,587 merges. BOS is 248044, EOS is 248046, and the tokenizer metadata disables automatic BOS insertion.

Raw GGUF dimensions below list the contiguous input dimension first. The last three columns give the arithmetic mean, minimum and maximum over every element of the named F32 tensor.

| Tensor | Dimensions | GGML type | Mean | Min | Max |
|---|---|---|---:|---:|---:|
| `output.weight` | 5120 × 248320 | Q6_K | — | — | — |
| `output_norm.weight` | 5120 | F32 | 1.944138 | 0.714844 | 2.710938 |
| `token_embd.weight` | 5120 × 248320 | IQ4_XS | — | — | — |
| `blk.0.attn_gate.weight` | 5120 × 6144 | IQ4_XS | — | — | — |
| `blk.0.attn_norm.weight` | 5120 | F32 | 0.966635 | 0.868164 | 1.198242 |
| `blk.0.attn_qkv.weight` | 5120 × 10240 | Q5_K | — | — | — |
| `blk.0.ffn_down.weight` | 17408 × 5120 | IQ4_XS | — | — | — |
| `blk.0.ffn_gate.weight` | 5120 × 17408 | IQ4_XS | — | — | — |
| `blk.0.ffn_up.weight` | 5120 × 17408 | IQ4_XS | — | — | — |
| `blk.0.post_attention_norm.weight` | 5120 | F32 | 0.782715 | 0.003906 | 1.002930 |
| `blk.0.ssm_a` | 48 | F32 | -0.048102 | -0.337585 | -0.003839 |
| `blk.0.ssm_alpha.weight` | 5120 × 48 | IQ4_XS | — | — | — |
| `blk.0.ssm_beta.weight` | 5120 × 48 | IQ4_XS | — | — | — |
| `blk.0.ssm_conv1d.weight` | 4 × 10240 | F32 | 0.000095 | -0.511719 | 0.431641 |
| `blk.0.ssm_dt.bias` | 48 | F32 | 2.794922 | -5.718750 | 19.250000 |
| `blk.0.ssm_norm.weight` | 128 | F32 | 0.868561 | 0.785156 | 0.929688 |
| `blk.0.ssm_out.weight` | 6144 × 5120 | IQ4_XS | — | — | — |
| `blk.3.attn_k.weight` | 5120 × 1024 | IQ4_XS | — | — | — |
| `blk.3.attn_k_norm.weight` | 256 | F32 | 1.220321 | 0.425781 | 1.753906 |
| `blk.3.attn_norm.weight` | 5120 | F32 | 1.249278 | 1.021606 | 1.890625 |
| `blk.3.attn_output.weight` | 6144 × 5120 | IQ4_XS | — | — | — |
| `blk.3.attn_q.weight` | 5120 × 12288 | IQ4_XS | — | — | — |
| `blk.3.attn_q_norm.weight` | 256 | F32 | 1.230426 | 0.824219 | 1.480469 |
| `blk.3.attn_v.weight` | 5120 × 1024 | Q5_K | — | — | — |
| `blk.3.ffn_down.weight` | 17408 × 5120 | IQ4_XS | — | — | — |
| `blk.3.ffn_gate.weight` | 5120 × 17408 | IQ4_XS | — | — | — |
| `blk.3.ffn_up.weight` | 5120 × 17408 | IQ4_XS | — | — | — |
| `blk.3.post_attention_norm.weight` | 5120 | F32 | 0.892707 | 0.003906 | 1.107422 |

The measured F32 scales are applied directly for attention input, post-attention, Q, K, final and gated SSM RMSNorm. The Qwen GGUF converter adds the zero-centered offset to the applicable original weights during conversion and preserves the linear-attention norm. The full-attention Q projection interleaves 256 query and 256 sigmoid-gate values per head. On text, all RoPE position axes have the same position, with 32 split-half pairs, base 10,000,000 and 192 unrotated dimensions per head. [GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py) · [Qwen35 GGUF graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp)

GDN uses 16 key heads and 48 value heads. The GGUF converter tiles value heads across the 16 key heads, giving key index `v_head % 16`. The file supplies the negative decay coefficient directly. The recurrent update applies `exp(ssm_a * softplus(alpha + dt_bias))`, sigmoid beta and L2-normalized Q/K after a four-tap causal convolution and SiLU. Q contributes an additional factor of `1/sqrt(128)`. Gated RMSNorm multiplies its normalized output by SiLU of the separate gate projection. [Model implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [GGUF head ordering](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py)

## Reproduction

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w11"
$m = "D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf"
cargo run --release -p voltasass-engine --example inspect_gguf -- $m
cargo run --release -p voltasass-engine --example bench_hybrid -- $m
cargo run --release -p voltasass-engine -- --gguf $m --prompt "The capital of France is" --max-tokens 32 --print-token-ids
cargo run --release -p voltasass-engine -- --gguf $m --prompt "Explain how a GPU works in one concise sentence:" --max-tokens 48 --spec-type ngram --spec-adaptive --print-token-ids
cargo test --release -p voltasass-engine -- --nocapture
```

## Release test results

Cargo exited with code 0. Across all targets, 25 tests passed, zero failed, zero were ignored, zero were measured and zero were filtered out.

| Target | Passed | Time (s) |
|---|---:|---:|
| Library unit tests | 13 | 1.48 |
| Binary unit tests | 0 | 0.00 |
| e2e | 2 | 1.18 |
| model_e2e | 2 | 0.92 |
| real_qwen3 | 1 | 20.77 |
| safetensors | 3 | 0.01 |
| speculative_v100 | 4 | 12.09 |
| Doc tests | 0 | 0.00 |

The two real-model generations and ID comparisons above ran separately from the release suite. They establish end-to-end behavior on these prompts. Per-layer numerical parity with an independent 27B backend was outside these measurements.
