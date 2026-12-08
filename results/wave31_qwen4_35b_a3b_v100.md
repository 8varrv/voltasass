# Wave 31 · Qwen4-35B-A3B on Tesla V100

The 40-layer decoder produced identical eager and CUDA Graph token IDs on both prompts, **80/80 overall**. Graph decode sustained **61.84 and 61.83 tokens/s**. The GPU explanation was readable English and continued beyond the single sentence requested in the prompt.

## Real-checkpoint measurements

The IQ4_XS GGUF measured **32,227,348,768 bytes**. Load time was **51.172414 s**. The CUDA free-memory delta during load was **18,582,994,944 bytes** (17.307 GiB), including weights, recurrent state, FP32 KV, scratch and runtime allocations. The packed host PLE table occupied **11,520,258,048 bytes** (10.729 GiB). The numerical reference is the Wave 30 Q4S-G128 packing, which requantizes applicable source matrices.

| Prompt | Input tokens | Output IDs matched | Eager TTFT, ms | Graph TTFT, ms | Eager tok/s | Graph tok/s | Graph launches |
|---|---:|---:|---:|---:|---:|---:|---:|
| The capital of France is | 5 | 32/32 | 87.270700 | 92.873900 | 56.392950 | 61.835345 | 32 |
| Explain how a GPU works in one concise sentence: | 11 | 48/48 | 190.797100 | 189.328000 | 56.367960 | 61.833920 | 48 |

A second process reproduced the same 80 output IDs and both launch counts. Its graph rates were 61.944671 and 61.932396 tokens/s.

Capacity was 128. TTFT includes request reset and prompt processing. The first graph TTFT includes capture and instantiation. The second request reused that executable. Throughput covers the 31 and 47 tokens following the first output. Each graph launch includes embedding expansion, all 40 layers, output HC, LM head and both argmax stages. Earlier prompt tokens run eagerly without the head.

Each lexical lookup reads 16 packed rows (1,152 payload bytes). Mean lookup times for France were 8.628 µs eager and 8.950 µs graph. For the GPU prompt they were 8.640 and 9.262 µs. The slowest lookup across these four runs took **15.5 µs**, below the requested 50 µs. Each step uploads 8,192 bytes of FP32 lexical features and 280 bytes of token, position, length, ring-slot and rotary data.

On 2026-12-08 JST, nvidia-smi reported a Tesla V100-PCIE-32GB in TCC mode with driver 561.17. The 14:08:57.672 sample recorded **77.75 W draw, 250.00 W limit, 1,380 MHz SM clock, throttle mask 0x0, 98% utilization and 18,049 MiB used**. The device-wide memory reading includes the context and graph executable. The load-time memory delta above precedes graph capture.

## Generated continuations

Generation used a fixed number of tokens. Whitespace in the continuations is preserved.

**The capital of France is**

~~~text
 Paris, and the capital of Spain is Madrid. The capital of Belgium is Brussels, and the capital of Germany is Berlin. The capital of Sweden is Stockholm,
~~~

**Explain how a GPU works in one concise sentence:**

~~~text


> “A GPU is like a super‑fast math guy who handles graphics calculations. These chips are not like the general‑purpose computer programs that run on CPUs; they are designed to make calculations fast. Game developers use GPUs to make
~~~

| Prompt | Output token IDs, identical in both modes |
|---|---|
| France | 11751, 11, 321, 279, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314, 31868, 369, 35938, 11, 321, 279, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 22466, 369, 50332, 11 |
| GPU | 271, 29, 1001, 32, 21966, 369, 1040, 264, 2184, 54087, 9071, 6673, 7177, 852, 13081, 13775, 27204, 13, 4081, 22858, 513, 524, 1040, 279, 4437, 54087, 74041, 6165, 7233, 421, 1542, 383, 63266, 26, 781, 513, 5995, 310, 1236, 27204, 4778, 13, 3914, 13015, 958, 68022, 310, 1236 |

## CUPTI · one populated-cache decode step

The release benchmark's `--trace-step` mode ran with capacity 128 under `nvprof --csv --normalized-time-unit us --print-gpu-trace`. The final eager step processed the first generated token at position 5 with six visible KV entries. **1,116 kernel launches** accumulated **15,435.051 µs** of GPU execution. The interval from embedding start to final argmax completion was **16,414.543 µs**. Two pinned HtoD transfers took 1.536 and 2.303 µs, and the final eight-byte DtoH took 1.759 µs. [Per-launch CUPTI trace](wave31_qwen4_decode_step.csv)

| Kernel symbol | Launches | Total µs | Kernel time |
|---|---:|---:|---:|
| `w4a16_qpn_k32_gemv` | 305 | 3664.878 | 23.74% |
| `hc_stream_norm_4x2048` | 84 | 3270.064 | 21.19% |
| `moe_router_topk_f32` | 40 | 2363.692 | 15.31% |
| `qwen4_shared_gate` | 40 | 1356.785 | 8.79% |
| `qwen4_beta_alpha` | 30 | 1255.830 | 8.14% |
| `moe_k32_paired_swiglu_indexed` | 40 | 739.850 | 4.79% |
| `moe_k32_down_indexed` | 40 | 486.638 | 3.15% |
| `qwen4_gdn_recurrence` | 30 | 436.364 | 2.83% |
| `hc_inject_4x2048` | 80 | 253.943 | 1.65% |
| `hc_read_collapse` | 81 | 244.565 | 1.58% |
| `w4a16_qpn_k32_paired_swiglu` | 40 | 243.223 | 1.58% |
| `qwen4_gdn_output_norm` | 30 | 146.682 | 0.95% |
| `moe_weighted_reduce_device_gate` | 40 | 134.716 | 0.87% |
| `hc_down_inject_div4` | 80 | 130.204 | 0.84% |
| `qwen4_gdn_conv4` | 30 | 123.127 | 0.80% |
| `gqa_decode_splitkv_d256_merge_qgate` | 10 | 107.805 | 0.70% |
| `qwen4_gdn_l2` | 30 | 83.419 | 0.54% |
| `qwen4_gdn_gates` | 30 | 82.430 | 0.53% |
| `qwen4_qsa_k_norm` | 10 | 59.384 | 0.38% |
| `qwen4_qsa_q_norm` | 10 | 59.296 | 0.38% |
| `qwen4_qsa_append_kv` | 10 | 53.439 | 0.35% |
| `qwen4_qsa_rotate_q` | 10 | 37.662 | 0.24% |
| `ple_gate` | 1 | 36.382 | 0.24% |
| `gqa_decode_splitkv_d256_devlen_stage1` | 10 | 34.688 | 0.22% |
| `qwen4_embed` | 1 | 11.648 | 0.08% |
| `argmax_f32_tiles` | 1 | 7.136 | 0.05% |
| `argmax_f32_final` | 1 | 5.216 | 0.03% |
| `ple_conv_inject` | 1 | 4.288 | 0.03% |
| `hc_silu_div4` | 1 | 1.697 | 0.01% |

**Wave 32 targets.** Dense K32 GEMVs took 3,664.878 µs across 305 launches, including 315.605 µs for the LM head. The 84 four-stream RMSNorm launches consumed 3,270.064 µs. Parallelizing their one-warp-per-stream reductions is a focused optimization target. The router took 2,363.692 µs. The shared gate and beta/alpha projections together took 2,612.615 µs and use serial 64-iteration per-lane dot products. Recheck numerical agreement when changing reduction order.

## Verification

`RUST_TEST_THREADS=1 cargo test --release -p voltasass-engine` completed with **37 passed, 0 failed and 1 ignored**. The ignored case is an opt-in argmax latency measurement. The suite includes FP64 comparisons for HC, PLE, GDN and QSA, and a bitwise comparison of the packed embedding gather across four streams. Full-model parity was measured on greedy token IDs. Independent full-model FP64 logits remain unverified.

The public CLI automatically selected the decoder with `--gguf`. With `--graph --max-tokens 2` on the France prompt, it returned ` Paris,` (IDs 11751 and 11) in two graph launches. The six GEMM library tests also passed in release mode. Compute Sanitizer racecheck reported zero hazards on the corrected router during the live MoE decode graph test.

An initial run diverged at output token 28 on the GPU prompt. Intermediate captures showed differing router weights with identical inputs. The router now waits for shared-store operands before reusing their registers. The reported measurements followed this change and request-wide cache reset.
