# Qwen3.8-27B decode projection profile on Tesla V100

The real GGUF spent **20.298 ms/token inside projection kernels** across 31 greedy decode steps. Its 13,215,375,360 packed weight bytes/token imply **16.082 ms/token** at the calibrated 821.77 GB/s. Against the supplied 28.800 ms/token baseline, the 12.718 ms gap splits into **4.216 ms of projection time above the streaming reference** and **8.502 ms remaining**. The residual uses two runs. The same-run decomposition below directly measures the other kernels and timestamp gaps.

## Production projections

The table uses the median of individual kernel durations for each projection in the live model. The last column multiplies that median by the number of calls per token. Effective bandwidth counts packed codes and scales, including physical padding. The two output projections have identical geometry and separate observations in their respective layer contexts.

| Projection | N × K | CTAs × threads | Calls/token | Packed bytes/call | Median µs | GB/s | % ceiling | ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired gate/up SwiGLU | 34816 × 5120 | 1088 × 256 | 64 | 91,914,240 | 120.764 | 761.1 | 92.6% | 7.72890 |
| FFN down | 5120 × 17408 | 320 × 128 | 64 | 45,957,120 | 65.758 | 698.9 | 85.0% | 4.20851 |
| GDN attn_qkv | 10240 × 5120 | 320 × 256 | 48 | 27,033,600 | 41.054 | 658.5 | 80.1% | 1.97059 |
| GDN attn_gate | 6144 × 5120 | 384 × 128 | 48 | 16,220,160 | 34.591 | 468.9 | 57.1% | 1.66037 |
| GDN ssm_out | 5120 × 6144 | 320 × 128 | 48 | 16,220,160 | 27.295 | 594.3 | 72.3% | 1.31016 |
| GDN ssm_alpha | 48 × 5120 | 4 × 128 | 48 | 168,960 | 11.136 | 15.2 | 1.8% | 0.53453 |
| GDN ssm_beta | 48 × 5120 | 4 × 128 | 48 | 168,960 | 10.816 | 15.6 | 1.9% | 0.51917 |
| Full attn_q | 12288 × 5120 | 384 × 256 | 16 | 32,440,320 | 49.662 | 653.2 | 79.5% | 0.79459 |
| Full attn_k | 1024 × 5120 | 64 × 128 | 16 | 2,703,360 | 13.056 | 207.1 | 25.2% | 0.20890 |
| Full attn_v | 1024 × 5120 | 64 × 128 | 16 | 2,703,360 | 12.512 | 216.1 | 26.3% | 0.20019 |
| Full attn_output | 5120 × 6144 | 320 × 128 | 16 | 16,220,160 | 25.087 | 646.6 | 78.7% | 0.40139 |
| LM head | 248320 × 5120 | 7760 × 256 | 1 | 655,564,800 | 772.806 | 848.3 | 103.2% | 0.77281 |

The weighted medians sum to **20.31010 ms/token**. The mean of the actual per-token sums is **20.29789 ms/token**, or **651.1 GB/s**. The LM head's effective rate exceeds the separate streaming calibration by 3.2%. Both are measured rates under their respective workloads. No hardware memory-traffic counters were collected.

## Where the rest of the token goes

| Component | Mean ms/token in traced decode |
|---|---:|
| 433 GEMV / paired SwiGLU kernels | 20.29789 |
| 628 other kernels | 6.55882 |
| Time outside kernel intervals between consecutive final argmax completions | 2.48210 |
| **Total device-timestamp interval** | **29.33882** |

The traced CLI reported **34.086 tok/s (29.338 ms/token)**. The interval residual includes stream gaps, host round trips and any other activity between measured kernels. Its components cannot be individually assigned from kernel records. Of the 6.559 ms of other kernel execution, residual-add/RMSNorm took **2.037 ms**, standalone RMSNorm **1.866 ms**, full-attention decode **1.030 ms**, and GDN recurrence **0.966 ms**. The remaining kernels together took 0.660 ms. The prior capital-prompt benchmark reported 34.706 tok/s. [Baseline and prompt](../crates/voltasass-engine/Qwen38-27B-V100-results.md)

## Fused input projections

Matched microbenchmark on the same V100. Each unfused group used one shared activation buffer, distinct output buffers and consecutive production launches. Each fused group used one contiguous QPN matrix, one contiguous output and the production shape selector. Physical storage for separate alpha and beta pads each 48-row matrix to 64 rows. Fusing them removes 32 padded rows, saving 84,480 bytes per GDN layer. All full-attention variants read the same packed bytes.

| Projection | N × K | CTAs × threads | Calls/token | Packed bytes/call | Median µs | GB/s | % ceiling | ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fused GDN inputs | 16480 × 5120 | 515 × 256 | 48 | 43,507,200 | 73.406 | 592.7 | 72.1% | 3.52349 |
| Fused full QKV | 14336 × 5120 | 448 × 256 | 16 | 37,847,040 | 64.542 | 586.4 | 71.4% | 1.03267 |

| Group | Individual kernel medians (µs) | Sum (µs) | Fused (µs) | Kernel saving (ms/token) | Original group span, median (µs) | Span saving (ms/token) |
|---|---|---:|---:|---:|---:|---:|
| GDN × 48 | 49.598 + 44.958 + 16.927 + 16.543 | 128.026 | 73.406 | 2.621760 | 136.220 | 3.015072 |
| Full QKV × 16 | 61.310 + 19.647 + 18.559 | 99.516 | 64.542 | 0.559584 | 104.796 | 0.644064 |

The sum-of-medians comparison saves **3.181344 ms/token**. Measuring first-kernel start to last-kernel end includes intervening dispatch gaps and yields **3.659136 ms/token** for the two groups combined. Both alternatives together would remove 176 launches per token. Production input groups run faster than the synthetic groups. Their weighted median kernel totals are 4.685 ms/token for GDN and 1.204 ms/token for full QKV. These benchmarks establish a matched A/B difference; an integrated fused model still needs its own throughput measurement.

## Ranked work

1. **Fuse GDN qkv, gate, alpha and beta.** This saves **2.622 ms/token** in the matched kernel comparison and eliminates 144 launches. Separate alpha and beta each use only four CTAs on 80 SMs. Together they consume 1.054 ms/token in the model for just 16.22 MB/token of packed storage. Pack all four matrices by rows when loading and pass offsets into one FP32 output allocation to the existing consumers.
2. **Profile and optimize the two normalization paths.** Their combined **3.903 ms/token** is a measured cost, with the saving still open. A 25% reduction would save **0.976 ms/token**. Prioritize the 64 residual-add/RMSNorm launches and distinguish the single-row and multi-head shapes in standalone RMSNorm before choosing the implementation.
3. **Fuse full-attention Q, K and V.** This saves **0.560 ms/token** in the matched kernel comparison and eliminates 32 launches. Preserve Q's existing gate layout and pass contiguous K and V views to normalization, rotary and cache writes.
4. **Tune FFN down and paired gate/up.** They contribute **11.937 ms/token** in the production median table, with **1.200 ms/token** combined headroom against the calibrated read reference. In an additional matched single-kernel experiment the paired N16/128-thread variant took 132.475 µs versus 135.004 µs for N32/256, equivalent to **0.162 ms/token**. FFN down got slower with N32/256 (76.766 versus 74.493 µs). Retain its current geometry in that comparison.
5. **Try the N16 fused variants after integration.** Fused GDN fell from 73.406 to 72.830 µs and full QKV from 64.542 to 63.518 µs in the grouped experiment, a combined additional **0.044 ms/token**. The measured attention and recurrence costs above provide separate targets if a larger gain is needed.

## Measurement details

- Measured locally on 2026-12-07 with Tesla V100-PCIE-32GB, SM70, 80 SMs, TCC, driver 561.17 and CUDA 12.6 CUPTI concurrent-kernel activity timestamps. Used device end minus start for every kernel. Timing excludes GGUF load, weight upload, module construction, prompt evaluation and first-token latency. Decimal GB and GB/s throughout.
- Real run used the release engine, the local `Qwen3.8-27B-Uncensored-IQ4_XS.gguf`, prompt `The capital of France is`, greedy FP32-KV decode and 32 generated tokens. The trace contained 32 final argmax calls. Discarded everything through the first final argmax, then verified all 31 decode steps, 433 projection launches per step, launch geometry and layer order. [Layer dispatch](../crates/voltasass-engine/src/layer.rs) · [Hybrid decode order](../crates/voltasass-engine/src/hybrid.rs)
- Packed bytes equal `ceil(N / 32) × 32 × K / 128 × 66` for these G128-aligned K values: 64 code bytes and two FP16 scale bytes per 128 weights. Only the two separate 48-row matrices require N padding. The byte sum excludes activations, logits, recurrent state, norms and embeddings. [GGUF packing and shape definitions](../crates/voltasass-engine/src/gguf_loader.rs) · [Streaming calibration](../README.md)
- The temporary release harness used the native CUBIN builders, the engine's dispatch rules and seven-argument ABI. Synthetic codes used deterministic mixed 64-bit words, scales were finite FP16 and inputs FP32. For each sample, eight separate 91.9 MB paired-kernel launches streamed an unrelated weight buffer first. The timed cases ran eagerly on one stream, with round-robin starting order, five warm-up rounds and 63 retained rounds. Fused results are medians of device timestamps. The separate paired/down tuning pass used the same conditioning around individual kernels. [Kernel selector and ABI](../crates/voltasass-kernels-gemm/src/lib.rs)
