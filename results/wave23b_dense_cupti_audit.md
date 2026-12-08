# Wave 23B · Dense decode on the 250 W Tesla V100

Eager 0.6B used about 1.42 ms/token of kernel time in both qualified runs, yet complete steps averaged 3.491 and 1.821 ms/token. The four projections in each 8B layer consumed 4.985 ms/token in eager decode. Several projections slowed together at the start of its first decode step. Later steps ran at ordinary speed in those same layers.

## Capture and accounting

On 8 December 2026 JST, CUDA 12.6 nvprof traced the existing Wave 22 release executable (1,974,784 bytes, SHA-256 D8A6593B5967C1EB93C6E06484233361F7A0E765FFEDD5ECBEE996324F667EFE). GPU 1 was the Tesla V100-PCIE-32GB in TCC mode, driver 561.17. Its UUID exposed it as CUDA ordinal 0. The 250 W value is its enforced limit. In-window power draws appear below.

~~~powershell
$env:PATH = "$env:CUDA_PATH\extras\CUPTI\lib64;$env:CUDA_PATH\bin;$env:PATH"
$env:CUDA_VISIBLE_DEVICES = "GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981"
# Repeat each invocation with --graph appended.
nvprof --csv --normalized-time-unit us --print-gpu-trace D:\SASS\target\release\voltasass-engine.exe --load-vpack D:\SASS\models\Qwen3-8B-vpack --kv-format fp16 --prompt "The capital of France is" --max-tokens 4 --print-token-ids
nvprof --csv --normalized-time-unit us --print-gpu-trace D:\SASS\target\release\voltasass-engine.exe --model D:\SASS\models\Qwen3-0.6B --kv-format fp16 --prompt "The capital of France is" --max-tokens 4 --print-token-ids
~~~

Both modes returned the same four greedy IDs for each five-token prompt. They were 12095, 11, 323, 279 on 0.6B and 12095, 13, 576, 6722 on 8B. Token 1 came from prefill. The final four token-ID device-to-host copies delimit three decode intervals. Each interval starts at the end of the previous ID copy and ends at completion of its own ID copy. Each contains one embedding operation, the full layer sequence, final RMSNorm, vocabulary GEMV and two argmax kernels. Graph nodes share their replay correlation ID. GPU activities are serial in each interval.

Telemetry came from nvidia-smi -i 1 -lms 5. Windows typically spaced samples about 16 ms apart. As in Wave 22, the estimated decode window ends at receipt of the first IDs line and extends back three CLI decode periods. Retained runs have at least one in-window sample and matching samples immediately before and after the window. Every such sample reported 250 W limit, 1380 MHz SM, 877 MHz HBM and throttle mask 0x0. Shorter excursions between samples are unresolved. Five of ten small-model attempts had empty windows and were excluded. The first two eager attempts also bracketed at 1230 MHz. Every qualified token has equal weight.

| Run (within mode) | JST end | In-window samples | Draw W in window | Step 2 / 3 / 4 ms | CLI ms/tok |
|---|---|---|---|---|---|
| 0.6B eager 4 | 01:59:48.257 | 1 | 59.53 | 3.146 / 3.433 / 3.894 | 3.487 |
| 0.6B eager 5 | 01:59:57.570 | 1 | 65.94 | 1.754 / 1.778 / 1.929 | 1.820 |
| 0.6B graph 2 | 01:59:33.218 | 1 | 65.39 | 3.088 / 1.721 / 1.719 | 2.175 |
| 0.6B graph 3 | 01:59:43.222 | 1 | 56.38 | 3.599 / 1.786 / 1.782 | 2.388 |
| 0.6B graph 4 | 01:59:52.882 | 1 | 48.07 | 3.131 / 1.717 / 1.726 | 2.191 |
| 8B eager 1 | 01:58:38.439 | 1 | 169.1 | 6.751 / 6.554 / 6.605 | 6.635 |
| 8B graph 1 | 01:58:51.108 | 2 | 131.38, 174.27 | 9.061 / 6.467 / 6.574 | 7.369 |

## Token time and inter-kernel gaps

| Model / mode | Kernels/tok | Kernel ms | Copy ms | Idle ms | Total ms | Steps 3–4 ms¹ | Wave 22 ms |
|---|---|---|---|---|---|---|---|
| 0.6B eager | 341 | 1.417 | 0.002 | 1.237 | 2.656 | 2.759 | 2.338 |
| 0.6B graph | 257 | 1.526 | 0.002 | 0.723 | 2.252 | 1.742 | 1.712 |
| 8B eager | 437 | 6.153 | 0.002 | 0.482 | 6.637 | 6.579 | 7.235 |
| 8B graph | 329 | 6.150 | 0.003 | 1.214 | 7.367 | 6.521 | 6.450 |

¹ Mean after the first decode interval in each run. On 8B, 2.597 ms elapsed from completion of the first graph input copy to the first kernel, versus 0.099 and 0.087 ms on subsequent replays. The later graph intervals averaged 6.521 ms against Wave 22’s unprofiled 63-step 6.450 ms/token. The first-replay delay and tracing overhead limit direct throughput comparisons. [Wave 22 matched runs](wave22_universal_engine_v100.md)

Tables use the full decode interval as denominator. Idle time is the interval from the preceding GPU activity’s end to the row’s start, credited to the receiving operation, including gaps at token boundaries. Copies are separate rows. A single dimension means (x,1,1). Symbols with different grid or projection role have separate rows. Grid-1 plain RMSNorm includes the final norm. Weight traffic includes packed four-bit codes and FP16 G128 scales, NK × 33/64 bytes. GB/s uses decimal units and mean duration.

### 0.6B eager

| Kernel / role | Grid | Block | Calls/tok | Mean µs | Active ms/tok | Step % | Weight GB/s | Preceding idle ms/tok |
|---|---|---|---|---|---|---|---|---|
| vec_copy_f32 | 8 | 128 | 1 | 1.968 | 0.0020 | 0.07 | — | 0.0391 |
| rmsnorm_1024 | 1 | 256 | 29 | 1.838 | 0.0533 | 2.01 | — | 0.0477 |
| w4a16_qpn_k32_gemv · QKV | 128 | 256 | 28 | 6.012 | 0.1683 | 6.34 | 359.7 | 0.0935 |
| rmsnorm_f32 | 16 | 128 | 28 | 1.905 | 0.0534 | 2.01 | — | 0.0495 |
| rmsnorm_f32 | 8 | 128 | 28 | 1.837 | 0.0514 | 1.94 | — | 0.0967 |
| rope_f32 | 24 | 64 | 28 | 1.814 | 0.0508 | 1.91 | — | 0.1825 |
| append_fp16 | 8 | 32 | 28 | 3.058 | 0.0856 | 3.22 | — | 0.1190 |
| gqa_decode_paged_fp16_gqa4_stage1 | 8 | 128 | 28 | 4.274 | 0.1197 | 4.51 | — | 0.0940 |
| gqa_decode_splitkv_merge_f32 | 16 | 32 | 28 | 1.916 | 0.0537 | 2.02 | — | 0.0811 |
| w4a16_qpn_k32_gemv · O | 32 | 256 | 28 | 5.921 | 0.1658 | 6.24 | 182.6 | 0.1571 |
| residual_add_rmsnorm_1024 | 1 | 256 | 28 | 1.946 | 0.0545 | 2.05 | — | 0.0752 |
| w4a16_qpn_k32_paired_swiglu · paired SwiGLU | 384 | 128 | 28 | 7.553 | 0.2115 | 7.96 | 429.5 | 0.1101 |
| w4a16_qpn_k32_gemv_add · down + residual | 32 | 256 | 28 | 7.985 | 0.2236 | 8.42 | 203.1 | 0.0449 |
| w4a16_qpn_splitk · LM head | 4748 | 256 | 1 | 106.135 | 0.1061 | 4.00 | 755.8 | 0.0029 |
| argmax_f32_tiles | 256 | 32 | 1 | 12.144 | 0.0121 | 0.46 | — | 0.0009 |
| argmax_f32_final | 1 | 32 | 1 | 5.163 | 0.0052 | 0.19 | — | 0.0008 |
| [CUDA memcpy DtoH] | — | — | 1 | 1.776 | 0.0018 | 0.07 | — | 0.0419 |

### 0.6B graph

| Kernel / role | Grid | Block | Calls/tok | Mean µs | Active ms/tok | Step % | Weight GB/s | Preceding idle ms/tok |
|---|---|---|---|---|---|---|---|---|
| [CUDA memcpy HtoD] | — | — | 1 | 0.679 | 0.0007 | 0.03 | — | 0.0202 |
| embed_lookup_devid_f32 | 2 | 128 | 1 | 2.837 | 0.0028 | 0.13 | — | 0.5529 |
| rmsnorm_1024 | 1 | 256 | 29 | 2.306 | 0.0669 | 2.97 | — | 0.0128 |
| w4a16_qpn_k32_gemv · QKV | 128 | 256 | 28 | 6.635 | 0.1858 | 8.25 | 326.0 | 0.0129 |
| qkv_prep_paged_fp16_devpos | 24 | 64 | 28 | 5.035 | 0.1410 | 6.26 | — | 0.0131 |
| gqa_decode_paged_fp16_gqa4_devpos_stage1 | 8 | 128 | 28 | 4.990 | 0.1397 | 6.20 | — | 0.0135 |
| gqa_decode_splitkv_merge_devpos_f32 | 16 | 32 | 28 | 2.586 | 0.0724 | 3.22 | — | 0.0142 |
| w4a16_qpn_k32_gemv · O | 32 | 256 | 28 | 6.781 | 0.1899 | 8.43 | 159.5 | 0.0129 |
| residual_add_rmsnorm_1024 | 1 | 256 | 28 | 2.408 | 0.0674 | 2.99 | — | 0.0123 |
| w4a16_qpn_k32_paired_swiglu · paired SwiGLU | 384 | 128 | 28 | 9.357 | 0.2620 | 11.63 | 346.7 | 0.0123 |
| w4a16_qpn_k32_gemv_add · down + residual | 32 | 256 | 28 | 9.702 | 0.2716 | 12.06 | 167.2 | 0.0119 |
| w4a16_qpn_splitk · LM head | 4748 | 256 | 1 | 108.981 | 0.1090 | 4.84 | 736.1 | 0.0005 |
| argmax_f32_tiles | 256 | 32 | 1 | 12.476 | 0.0125 | 0.55 | — | 0.0007 |
| argmax_f32_final | 1 | 32 | 1 | 5.369 | 0.0054 | 0.24 | — | 0.0007 |
| [CUDA memcpy DtoH] | — | — | 1 | 1.753 | 0.0018 | 0.08 | — | 0.0323 |

### 8B eager

| Kernel / role | Grid | Block | Calls/tok | Mean µs | Active ms/tok | Step % | Weight GB/s | Preceding idle ms/tok |
|---|---|---|---|---|---|---|---|---|
| vec_copy_f32 | 32 | 128 | 1 | 2.176 | 0.0022 | 0.03 | — | 0.0372 |
| rmsnorm_f32 | 1 | 128 | 37 | 2.713 | 0.1004 | 1.51 | — | 0.0372 |
| w4a16_qpn_k32_gemv · QKV | 384 | 128 | 36 | 19.546 | 0.7037 | 10.60 | 663.9 | 0.0351 |
| rmsnorm_f32 | 32 | 128 | 36 | 1.999 | 0.0720 | 1.08 | — | 0.0306 |
| rmsnorm_f32 | 8 | 128 | 36 | 1.834 | 0.0660 | 0.99 | — | 0.0304 |
| rope_f32 | 40 | 64 | 36 | 1.929 | 0.0694 | 1.05 | — | 0.0325 |
| append_fp16 | 8 | 32 | 36 | 3.069 | 0.1105 | 1.66 | — | 0.0338 |
| gqa_decode_paged_fp16_gqa4_stage1 | 8 | 128 | 36 | 4.469 | 0.1609 | 2.42 | — | 0.0328 |
| gqa_decode_splitkv_merge_f32 | 32 | 32 | 36 | 1.938 | 0.0698 | 1.05 | — | 0.0315 |
| w4a16_qpn_k32_gemv · O | 256 | 128 | 36 | 14.535 | 0.5233 | 7.88 | 595.2 | 0.0354 |
| residual_add_rmsnorm_f32 | 1 | 128 | 36 | 3.277 | 0.1180 | 1.78 | — | 0.0303 |
| w4a16_qpn_k32_paired_swiglu · paired SwiGLU | 1536 | 128 | 36 | 67.038 | 2.4134 | 36.36 | 774.3 | 0.0298 |
| w4a16_qpn_k32_gemv_add · down + residual | 512 | 128 | 36 | 37.350 | 1.3446 | 20.26 | 694.8 | 0.0305 |
| w4a16_qpn_splitk · LM head | 4748 | 256 | 1 | 381.331 | 0.3813 | 5.75 | 841.5 | 0.0009 |
| argmax_f32_tiles | 256 | 32 | 1 | 12.341 | 0.0123 | 0.19 | — | 0.0009 |
| argmax_f32_final | 1 | 32 | 1 | 5.024 | 0.0050 | 0.08 | — | 0.0008 |
| [CUDA memcpy DtoH] | — | — | 1 | 1.771 | 0.0018 | 0.03 | — | 0.0525 |

### 8B graph

| Kernel / role | Grid | Block | Calls/tok | Mean µs | Active ms/tok | Step % | Weight GB/s | Preceding idle ms/tok |
|---|---|---|---|---|---|---|---|---|
| [CUDA memcpy HtoD] | — | — | 1 | 0.683 | 0.0007 | 0.01 | — | 0.0296 |
| embed_lookup_devid_f32 | 8 | 128 | 1 | 3.456 | 0.0035 | 0.05 | — | 0.9279 |
| rmsnorm_f32 | 1 | 128 | 37 | 3.374 | 0.1248 | 1.69 | — | 0.0161 |
| w4a16_qpn_k32_gemv · QKV | 384 | 128 | 36 | 19.862 | 0.7150 | 9.71 | 653.3 | 0.0163 |
| qkv_prep_paged_fp16_devpos | 40 | 64 | 36 | 5.058 | 0.1821 | 2.47 | — | 0.0167 |
| gqa_decode_paged_fp16_gqa4_devpos_stage1 | 8 | 128 | 36 | 5.156 | 0.1856 | 2.52 | — | 0.0173 |
| gqa_decode_splitkv_merge_devpos_f32 | 32 | 32 | 36 | 2.606 | 0.0938 | 1.27 | — | 0.0173 |
| w4a16_qpn_k32_gemv · O | 256 | 128 | 36 | 14.909 | 0.5367 | 7.29 | 580.2 | 0.0158 |
| residual_add_rmsnorm_f32 | 1 | 128 | 36 | 3.973 | 0.1430 | 1.94 | — | 0.0144 |
| w4a16_qpn_k32_paired_swiglu · paired SwiGLU | 1536 | 128 | 36 | 66.999 | 2.4120 | 32.74 | 774.7 | 0.0147 |
| w4a16_qpn_k32_gemv_add · down + residual | 512 | 128 | 36 | 37.569 | 1.3525 | 18.36 | 690.8 | 0.0155 |
| w4a16_qpn_splitk · LM head | 4748 | 256 | 1 | 383.155 | 0.3832 | 5.20 | 837.5 | 0.0006 |
| argmax_f32_tiles | 256 | 32 | 1 | 12.640 | 0.0126 | 0.17 | — | 0.0007 |
| argmax_f32_final | 1 | 32 | 1 | 5.408 | 0.0054 | 0.07 | — | 0.0007 |
| [CUDA memcpy DtoH] | — | — | 1 | 2.272 | 0.0023 | 0.03 | — | 0.1105 |

## Projection bandwidth and remaining latency

Wave 20 measured cache-conditioned single launches with CUDA events. Each comparison selects the production geometry and epilogue, including N32/W8 for small-model QKV even though N16/W4 won the standalone comparison. Time recoverable at 850 GB/s assumes one HBM read of each weight byte and no other cost. It is an optimistic budget. The timings measure effective weight throughput and cannot establish physical DRAM traffic. Wave 20 omitted both vocabulary shapes. [Wave 20 timing method and shapes](wave20_universal_kernels.md)

### 0.6B eager projections

| Role | N × K | Tile | W20 µs | W20 GB/s | Live GB/s | Δ vs W20 GB/s | 850 − live GB/s | % of 850 | µs/call above ideal | ms/tok above ideal |
|---|---|---|---|---|---|---|---|---|---|---|
| QKV | 4096 × 1024 | N32/W8 | 11.264 | 192.0 | 359.7 | 167.7 | 490.3 | 42.3 | 3.468 | 0.0971 |
| O | 1024 × 2048 | N32/W8 | 10.240 | 105.6 | 182.6 | 77.0 | 667.4 | 21.5 | 4.649 | 0.1302 |
| paired SwiGLU | 6144 × 1024 | N16/W4 | 11.264 | 288.0 | 429.5 | 141.5 | 420.5 | 50.5 | 3.737 | 0.1046 |
| down + residual | 1024 × 3072 | N32/W8 | 11.264 | 144.0 | 203.1 | 59.1 | 646.9 | 23.9 | 6.076 | 0.1701 |
| LM head | 151936 × 1024 | N32/W8 | — | — | 755.8 | — | 94.2 | 88.9 | 11.756 | 0.0118 |

### 0.6B graph projections

| Role | N × K | Tile | W20 µs | W20 GB/s | Live GB/s | Δ vs W20 GB/s | 850 − live GB/s | % of 850 | µs/call above ideal | ms/tok above ideal |
|---|---|---|---|---|---|---|---|---|---|---|
| QKV | 4096 × 1024 | N32/W8 | 11.264 | 192.0 | 326.0 | 134.0 | 524.0 | 38.3 | 4.090 | 0.1145 |
| O | 1024 × 2048 | N32/W8 | 10.240 | 105.6 | 159.5 | 53.9 | 690.5 | 18.8 | 5.509 | 0.1543 |
| paired SwiGLU | 6144 × 1024 | N16/W4 | 11.264 | 288.0 | 346.7 | 58.7 | 503.3 | 40.8 | 5.540 | 0.1551 |
| down + residual | 1024 × 3072 | N32/W8 | 11.264 | 144.0 | 167.2 | 23.2 | 682.8 | 19.7 | 7.793 | 0.2182 |
| LM head | 151936 × 1024 | N32/W8 | — | — | 736.1 | — | 113.9 | 86.6 | 14.602 | 0.0146 |

### 8B eager projections

| Role | N × K | Tile | W20 µs | W20 GB/s | Live GB/s | Δ vs W20 GB/s | 850 − live GB/s | % of 850 | µs/call above ideal | ms/tok above ideal |
|---|---|---|---|---|---|---|---|---|---|---|
| QKV | 6144 × 4096 | N16/W4 | 21.504 | 603.4 | 663.9 | 60.4 | 186.1 | 78.1 | 4.280 | 0.1541 |
| O | 4096 × 4096 | N16/W4 | 19.456 | 444.6 | 595.2 | 150.5 | 254.8 | 70.0 | 4.358 | 0.1569 |
| paired SwiGLU | 24576 × 4096 | N16/W4 | 69.632 | 745.4 | 774.3 | 28.8 | 75.7 | 91.1 | 5.974 | 0.2151 |
| down + residual | 4096 × 12288 | N8/W4 | 40.960 | 633.6 | 694.8 | 61.2 | 155.2 | 81.7 | 6.818 | 0.2454 |
| LM head | 151936 × 4096 | N32/W8 | — | — | 841.5 | — | 8.5 | 99.0 | 3.815 | 0.0038 |

### 8B graph projections

| Role | N × K | Tile | W20 µs | W20 GB/s | Live GB/s | Δ vs W20 GB/s | 850 − live GB/s | % of 850 | µs/call above ideal | ms/tok above ideal |
|---|---|---|---|---|---|---|---|---|---|---|
| QKV | 6144 × 4096 | N16/W4 | 21.504 | 603.4 | 653.3 | 49.9 | 196.7 | 76.9 | 4.596 | 0.1654 |
| O | 4096 × 4096 | N16/W4 | 19.456 | 444.6 | 580.2 | 135.6 | 269.8 | 68.3 | 4.731 | 0.1703 |
| paired SwiGLU | 24576 × 4096 | N16/W4 | 69.632 | 745.4 | 774.7 | 29.3 | 75.3 | 91.1 | 5.935 | 0.2137 |
| down + residual | 4096 × 12288 | N8/W4 | 40.960 | 633.6 | 690.8 | 57.2 | 159.2 | 81.3 | 7.036 | 0.2533 |
| LM head | 151936 × 4096 | N32/W8 | — | — | 837.5 | — | 12.5 | 98.5 | 5.639 | 0.0056 |

## Layer distributions and cache interference

Quantiles in µs use linear interpolation across individual launches in all retained runs. First and last are medians at layer 1 and layer L.

| Mode | Projection | n | Min | p10 | p50 | p90 | Max | First | Last |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B eager | QKV | 168 | 5.728 | 5.856 | 5.984 | 6.144 | 7.743 | 5.935 | 5.888 |
| 0.6B eager | O | 168 | 5.695 | 5.760 | 5.888 | 6.047 | 8.255 | 5.792 | 5.808 |
| 0.6B eager | paired SwiGLU | 168 | 7.167 | 7.328 | 7.520 | 7.776 | 9.407 | 7.344 | 7.600 |
| 0.6B eager | down + residual | 168 | 7.743 | 7.840 | 7.967 | 8.074 | 10.112 | 8.096 | 7.919 |
| 0.6B graph | QKV | 252 | 6.176 | 6.336 | 6.559 | 6.877 | 8.703 | 8.384 | 6.367 |
| 0.6B graph | O | 252 | 6.175 | 6.304 | 6.528 | 7.740 | 8.608 | 8.415 | 6.272 |
| 0.6B graph | paired SwiGLU | 252 | 8.320 | 8.832 | 9.312 | 9.920 | 10.431 | 9.760 | 9.311 |
| 0.6B graph | down + residual | 252 | 8.800 | 9.183 | 9.696 | 10.271 | 10.688 | 10.496 | 10.175 |
| 8B eager | QKV | 108 | 18.431 | 18.837 | 19.232 | 19.785 | 31.710 | 18.784 | 19.104 |
| 8B eager | O | 108 | 13.824 | 14.048 | 14.367 | 14.911 | 19.840 | 14.400 | 14.272 |
| 8B eager | paired SwiGLU | 108 | 64.382 | 65.406 | 66.221 | 67.322 | 87.293 | 64.446 | 66.174 |
| 8B eager | down + residual | 108 | 35.838 | 36.309 | 36.943 | 37.800 | 48.894 | 36.319 | 36.543 |
| 8B graph | QKV | 108 | 19.040 | 19.295 | 19.680 | 20.383 | 31.039 | 21.792 | 19.583 |
| 8B graph | O | 108 | 14.304 | 14.495 | 14.848 | 15.231 | 17.247 | 17.247 | 14.975 |
| 8B graph | paired SwiGLU | 108 | 65.469 | 66.141 | 66.925 | 67.943 | 69.214 | 68.030 | 66.366 |
| 8B graph | down + residual | 108 | 36.446 | 36.895 | 37.535 | 38.152 | 39.807 | 37.343 | 37.406 |

In 8B eager, step 2 layers 1–4 form a distinct slow group. Paired SwiGLU took 84.765–87.293 µs and down took 43.743–48.894 µs there. All other paired observations were ≤69.693 µs and all other down observations ≤38.174 µs. QKV and O slowed at the same positions. The exception disappears on steps 3–4, despite the same predecessor sequence. The isolated slowest observations on 0.6B eager likewise occur at the first layer of step 2. Graph replay shows a recurring layer-1 premium for QKV/O, particularly on 0.6B, without an analogous four-layer FFN split on 8B.

In eager order, append_fp16 is followed by GQA stage 1 and merge before O. O is followed by residual-add RMSNorm before paired SwiGLU. Graph mode fuses Q/K preparation and KV append and retains those intervening operations. Both models append 8 × 128 × 2 × 2 = 4,096 logical KV bytes/layer/token. These operations occur at every layer. The observed slow group is confined to a few layers of one token. The traces show no persistent depth-dependent penalty attributable to either predecessor. They cannot identify a uniform cache penalty or causally explain the outliers. A matched predecessor/eviction A/B with fixed addresses and L2 counters would distinguish those effects. The 27B recurrence has separate evidence from an intervention on a 3 MiB state write. [27B predecessor experiment](wave18a_gdn_anomaly.md)

### Per-layer medians in µs

Each cell lists QKV / O / paired SwiGLU / down, in that order. Layer numbers are one-based.

| Layer | 0.6B eager | 0.6B graph | 8B eager | 8B graph |
|---|---|---|---|---|
| 1 | 5.94 / 5.79 / 7.34 / 8.10 | 8.38 / 8.41 / 9.76 / 10.50 | 18.78 / 14.40 / 64.45 / 36.32 | 21.79 / 17.25 / 68.03 / 37.34 |
| 2 | 6.16 / 5.81 / 7.62 / 7.92 | 6.78 / 7.13 / 9.89 / 9.66 | 19.17 / 14.69 / 65.21 / 37.28 | 20.03 / 15.39 / 67.49 / 38.02 |
| 3 | 5.90 / 5.87 / 7.58 / 7.92 | 6.43 / 7.17 / 8.90 / 9.73 | 18.88 / 14.30 / 66.20 / 37.02 | 19.55 / 15.07 / 67.00 / 37.47 |
| 4 | 5.95 / 5.82 / 7.47 / 8.00 | 6.40 / 6.40 / 9.12 / 10.21 | 19.71 / 14.37 / 66.94 / 36.77 | 19.36 / 14.91 / 67.55 / 37.82 |
| 5 | 6.06 / 5.92 / 7.52 / 8.00 | 6.50 / 6.37 / 9.15 / 9.09 | 19.23 / 14.53 / 65.85 / 37.70 | 19.94 / 14.72 / 66.69 / 37.85 |
| 6 | 6.02 / 6.03 / 7.58 / 7.95 | 7.42 / 7.23 / 9.79 / 9.41 | 19.62 / 14.02 / 65.41 / 37.12 | 19.81 / 14.82 / 67.33 / 38.02 |
| 7 | 6.00 / 5.95 / 7.31 / 8.05 | 6.59 / 7.30 / 9.31 / 9.09 | 19.10 / 14.14 / 66.08 / 37.53 | 19.26 / 14.62 / 66.88 / 37.66 |
| 8 | 5.94 / 5.79 / 7.58 / 7.86 | 6.69 / 8.00 / 9.79 / 10.08 | 19.26 / 14.37 / 66.85 / 37.31 | 19.36 / 15.07 / 66.46 / 37.73 |
| 9 | 6.00 / 5.97 / 7.58 / 7.92 | 6.59 / 6.37 / 9.22 / 9.47 | 19.17 / 14.56 / 66.59 / 36.96 | 19.52 / 15.17 / 67.61 / 37.41 |
| 10 | 5.90 / 5.97 / 7.54 / 7.98 | 6.43 / 6.56 / 9.66 / 9.82 | 18.85 / 14.53 / 65.95 / 36.83 | 19.74 / 14.53 / 66.81 / 36.90 |
| 11 | 6.14 / 5.87 / 7.62 / 7.95 | 6.56 / 6.37 / 8.99 / 9.50 | 19.36 / 14.30 / 67.13 / 36.93 | 19.39 / 14.82 / 66.24 / 38.05 |
| 12 | 5.98 / 5.86 / 7.55 / 8.00 | 6.40 / 6.50 / 9.25 / 10.27 | 19.36 / 14.34 / 65.66 / 36.22 | 20.10 / 14.69 / 66.84 / 37.38 |
| 13 | 5.97 / 5.86 / 7.66 / 7.95 | 6.59 / 6.43 / 9.47 / 9.25 | 19.55 / 14.24 / 66.94 / 37.50 | 20.00 / 14.65 / 67.04 / 37.95 |
| 14 | 5.98 / 5.78 / 7.47 / 8.02 | 6.62 / 6.37 / 9.12 / 9.60 | 18.98 / 14.34 / 66.08 / 37.15 | 19.49 / 14.91 / 66.53 / 37.53 |
| 15 | 5.92 / 5.98 / 7.65 / 7.94 | 6.50 / 6.50 / 8.99 / 9.31 | 19.52 / 14.24 / 65.37 / 36.67 | 19.65 / 14.69 / 66.43 / 37.25 |
| 16 | 6.02 / 5.89 / 7.54 / 7.97 | 6.34 / 6.37 / 9.92 / 9.38 | 18.98 / 14.24 / 66.75 / 37.09 | 19.55 / 14.72 / 66.88 / 37.38 |
| 17 | 5.94 / 5.87 / 7.42 / 7.95 | 6.59 / 6.34 / 9.38 / 9.82 | 19.42 / 14.59 / 67.39 / 36.93 | 19.58 / 14.94 / 66.94 / 37.79 |
| 18 | 6.02 / 6.00 / 7.52 / 7.87 | 6.50 / 6.56 / 8.83 / 9.76 | 19.26 / 14.27 / 65.95 / 37.31 | 19.87 / 14.72 / 66.62 / 37.95 |
| 19 | 5.87 / 5.84 / 7.81 / 7.92 | 6.40 / 6.91 / 8.96 / 9.95 | 18.94 / 14.37 / 66.85 / 36.83 | 19.71 / 14.98 / 67.01 / 37.85 |
| 20 | 5.95 / 5.86 / 7.58 / 7.97 | 6.59 / 7.55 / 9.76 / 9.47 | 19.07 / 14.30 / 66.27 / 37.18 | 19.49 / 15.10 / 66.59 / 37.73 |
| 21 | 6.05 / 5.94 / 7.47 / 7.97 | 6.46 / 6.46 / 9.38 / 9.34 | 19.10 / 14.18 / 66.40 / 36.64 | 19.42 / 14.66 / 66.97 / 37.15 |
| 22 | 5.98 / 5.97 / 7.42 / 7.92 | 6.53 / 6.50 / 8.83 / 9.15 | 19.04 / 14.40 / 66.33 / 37.34 | 19.42 / 14.69 / 66.85 / 37.60 |
| 23 | 5.92 / 5.81 / 7.41 / 8.00 | 6.59 / 6.24 / 8.93 / 9.34 | 19.55 / 14.37 / 66.11 / 36.22 | 19.71 / 14.88 / 66.81 / 37.22 |
| 24 | 6.03 / 5.82 / 7.55 / 7.89 | 6.46 / 6.43 / 9.50 / 9.95 | 18.94 / 14.46 / 66.56 / 36.35 | 19.93 / 15.01 / 67.39 / 38.17 |
| 25 | 6.03 / 5.86 / 7.49 / 7.98 | 6.56 / 6.37 / 9.79 / 10.18 | 19.01 / 14.37 / 66.46 / 36.67 | 19.55 / 14.85 / 67.61 / 37.73 |
| 26 | 5.94 / 5.95 / 7.49 / 7.92 | 6.91 / 6.53 / 9.41 / 9.86 | 19.36 / 14.27 / 65.60 / 37.38 | 19.77 / 14.49 / 67.23 / 37.31 |
| 27 | 5.90 / 6.02 / 7.47 / 8.00 | 6.53 / 7.74 / 8.96 / 9.89 | 19.81 / 14.37 / 66.05 / 37.50 | 20.38 / 14.94 / 66.97 / 37.79 |
| 28 | 5.89 / 5.81 / 7.60 / 7.92 | 6.37 / 6.27 / 9.31 / 10.18 | 19.49 / 13.95 / 66.08 / 37.15 | 19.52 / 14.56 / 66.78 / 37.02 |
| 29 | — | — | 19.45 / 14.59 / 66.97 / 37.09 | 19.61 / 14.49 / 66.94 / 37.28 |
| 30 | — | — | 19.04 / 14.37 / 65.98 / 36.19 | 20.57 / 14.69 / 66.65 / 36.90 |
| 31 | — | — | 19.33 / 14.69 / 66.72 / 37.38 | 19.58 / 15.01 / 66.69 / 37.53 |
| 32 | — | — | 19.36 / 14.27 / 65.89 / 36.67 | 20.00 / 15.07 / 66.17 / 36.96 |
| 33 | — | — | 19.17 / 14.59 / 65.76 / 36.93 | 19.65 / 14.62 / 67.26 / 38.02 |
| 34 | — | — | 18.66 / 14.37 / 66.33 / 36.45 | 19.36 / 14.85 / 68.86 / 37.02 |
| 35 | — | — | 19.39 / 14.18 / 66.43 / 37.05 | 19.74 / 14.69 / 66.24 / 37.47 |
| 36 | — | — | 19.10 / 14.27 / 66.17 / 36.54 | 19.58 / 14.97 / 66.37 / 37.41 |

## Fixed work in the K32 emitter

In kernel.rs, Code::setup schedules eight cycles, compare schedules 15, ordinary issue and loads schedule one, and patched branches schedule five. Parameter unpacking, tile and lane mapping, predicate generation and address construction precede the main loop. The epilogue reduces split lanes with SHFL.BFLY, stores partials in shared memory, synchronizes the CTA, reduces the warp partials and stores the result. A residual read and dependent add add seven scheduled cycles. N8/W4 adds an eight-lane butterfly and dependent add. Its packed-half conversion spacing inside the repeated loop is separate from fixed entry and exit work. [Emitter](../crates/voltasass-kernels-gemm/src/kernel.rs) · [Dispatcher](../crates/voltasass-kernels-gemm/src/lib.rs)

| Geometry | Prologue cycles | Store epilogue cycles | Store µs | Residual µs |
|---|---:|---:|---:|---:|
| N16/W4 | 376 | 121 | 0.360 | 0.365 |
| N8/W4 | 393 | 128 | 0.378 | 0.383 |
| N32/W8 (small O/down) | 304 | 119 | 0.307 | 0.312 |

The count sums the encoded stall field along a nonempty output-lane path up to the first loop instruction, then from the final loop exit through EXIT. Archived store disassemblies give 71 + 18 instructions for N16 and 74 + 20 for N8. The N32 estimate follows the source branches. Its simpler subtile and initial K-index setup save 72 prologue cycles relative to N16. Its epilogue drops the lane butterfly and output-lane exit and increases the shared reduction from three to seven extra warp partials. Dividing by 1,380 cycles/µs gives a per-warp schedule estimate. Concurrent warps and CTAs overlap, scoreboard and barrier waits vary, and front-end latency and CTA waves contribute separately. The trace cannot isolate a fixed, additive duration for the entire grid. [N16 disassembly](wave16_k32_gdn_store_cuobjdump.sass) · [N8 disassembly](../target/w20-audit/Store-false.cubin.sass)

| Eager shape and role | Actual tile | Fixed scheduled µs | Observed µs | Packed-stream ideal µs | Observed minus ideal µs |
|---|---|---:|---:|---:|---:|
| 1024 × 2048 O | N32/W8 | 0.307 | 5.921 | 1.272 | 4.649 |
| 1024 × 3072 down + residual | N32/W8 | 0.312 | 7.985 | 1.908 | 6.076 |
| 4096 × 4096 O | N16/W4 | 0.360 | 14.535 | 10.177 | 4.358 |
| 6144 × 4096 QKV | N16/W4 | 0.360 | 19.546 | 15.266 | 4.280 |

The two 1024-row projections each launch only 32 CTAs on an 80-SM V100. N16 would launch 64 and N8 would launch 128, changing parallelism and K work per CTA together. Wave 20’s N8 timings of 11.264 and 12.288 µs for small O and down were slower than N32’s 10.240 and 11.264 µs. On 8B O and QKV, N8 measured 19.456 and 29.696 µs against N16’s 19.456 and 21.504 µs.

## Ranked optimization work

1. **Reduce small-model launch and synchronization cost.** Port the existing graph QKV-preparation fusion to eligible eager FP16 calls and evaluate graph capture reuse for short requests. The fusion removes 84 launches/token at 0.6B and 108 at 8B. The two qualified 0.6B eager runs differed by 1.67 ms/token, almost entirely in gaps. Compare matched resident-model runs and report first replay separately from steady replay. The 27B graph already has nine launches/layer. Target its remaining boundaries individually.
2. **Tune projection tiling by shape, beginning with down and paired SwiGLU on 8B and 27B.** In 8B eager, down and paired leave 0.245 and 0.215 ms/token respectively to the 850 GB/s reference. The 27B Wave 20 down kernel reached 712.4 GB/s at 64.512 µs across 64 layers, leaving about 0.67 ms/token to the same ideal. Compare variants in the live decoder before dispatching. For 0.6B, A/B N16 QKV first. Wave 20 found 10.240 versus 11.264 µs for active N32, a standalone lead of 0.029 ms/token over 28 calls. [Wave 20](wave20_universal_kernels.md) · [Wave 19 live A/B](wave19_k32_microarch.md)
3. **Target latency in small projections and reductions.** Reschedule independent address calculations around parameter and special-register reads, then measure full-grid time. The 0.3–0.4 µs fixed schedule alone cannot explain the multi-microsecond difference from ideal streaming. Compare CTA subdivision and shared reduction together. For greedy vocabulary selection, a GEMV epilogue that exports per-tile argmax candidates could avoid the logits scan. The 8B vocabulary sweep itself has only 0.004 ms/token of eager bandwidth headroom.
4. **Condition any dense cache-policy change on a predecessor experiment.** The four slow eager layers justify a warm-up and L2-counter experiment on 8B. Later tokens at the same layer provide an internal comparison. Retain the 27B mixer-output eviction policy while evaluating dense candidates. All 27B timings cited here are historical.
