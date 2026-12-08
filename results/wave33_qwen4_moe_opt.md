# Wave 33 · Qwen4-35B-A3B on V100 PCIe 32 GB

At the 250 W limit, graph decode reached **142.014545 tok/s on France** and **141.566990 tok/s on GPU**. Pooling the 31 and 47 timed decode intervals gives **141.745 tok/s**, up **16.49%** from the same-session Wave 32 run. CUPTI counted **1156 → 945 kernels per token**. Both builds matched the archived Wave 31 greedy sequences in eager and graph modes (32/32 and 48/48). This parity check covers token IDs for these prompts.

## Unprofiled benchmark

| Prompt | Wave 32 eager tok/s | Wave 33 eager tok/s | Wave 32 graph tok/s | Wave 33 graph tok/s | Graph executions |
|---|---:|---:|---:|---:|---:|
| France | 119.694632 | 138.324127 | 121.333668 | 142.014545 | 32 |
| GPU | 119.071747 | 137.978127 | 121.917055 | 141.566990 | 48 |

Capacity 128, release build, same IQ4_XS checkpoint and GPU UUID `GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981`. During the final benchmark, GPU 1 reported 2026/12/08 15:04:36.607, 250.00 W limit, 98.65 W draw, 1380 MHz SM clock, throttle mask 0x0000000000000000, and 99 % utilization. The pooled result is also 19.26% above the supplied historical Wave 32 figure of 118.856 tok/s.

## CUPTI for one populated-cache step

Both captures used `nvprof --csv --normalized-time-unit us --print-gpu-trace` and `bench_qwen4 --trace-step` with the checkpoint as the first argument. The final eager step consumes position 5 with six visible tokens. Summed kernel time fell from **7,662.670 to 6,707.039 µs**. Embedding start through final argmax completion took **8,649.559 → 7,498.339 µs**. [Wave 32 launch records](wave33_before_decode_step.csv) · [Wave 33 launch records](wave33_after_decode_step.csv). Full nvprof output includes load, prefill and copies. [Before capture](wave33_before.csv) · [After capture](wave33_after.csv)

| Kernel symbol | Before launches | Before µs | After launches | After µs |
|---|---:|---:|---:|---:|
| `w4a16_qpn_k32_gemv` | 305 | 3655.658 | 224 | 2321.105 |
| `qwen4_k32_hc_down` | 0 | 0.000 | 81 | 1118.816 |
| `moe_k32_paired_swiglu_indexed` | 40 | 734.987 | 40 | 679.658 |
| `moe_k32_down_indexed` | 40 | 486.506 | 40 | 440.337 |
| `hc_inject_4x2048` | 80 | 254.426 | 40 | 144.986 |
| `hc_read_collapse` | 81 | 244.217 | 81 | 154.843 |
| `qwen4_gdn_recurrence` | 30 | 240.823 | 30 | 233.655 |
| `w4a16_qpn_k32_paired_swiglu` | 40 | 231.129 | 40 | 231.705 |
| `hc_stream_norm_4x2048` | 84 | 208.629 | 84 | 210.645 |
| `moe_router_logits_f32` | 40 | 183.542 | 40 | 179.224 |
| `qwen4_moe_reduce_hc_inject` | 0 | 0.000 | 40 | 156.764 |
| `qwen4_gdn_output_norm` | 30 | 142.869 | 30 | 142.586 |
| `qwen4_gdn_conv4_l2_gates` | 0 | 0.000 | 30 | 138.235 |
| `moe_weighted_reduce_device_gate` | 40 | 133.659 | 0 | 0.000 |
| `hc_down_inject_div4` | 80 | 129.818 | 0 | 0.000 |
| `moe_softmax_topk_f32` | 40 | 127.896 | 40 | 127.996 |
| `qwen4_gdn_conv4` | 30 | 118.362 | 0 | 0.000 |
| `qwen4_beta_alpha` | 30 | 103.196 | 30 | 113.691 |
| `gqa_decode_splitkv_d256_merge_qgate` | 10 | 107.228 | 10 | 38.463 |
| `qwen4_shared_gate` | 40 | 92.218 | 40 | 91.327 |
| `qwen4_gdn_l2` | 30 | 83.936 | 0 | 0.000 |
| `qwen4_qsa_prep` | 0 | 0.000 | 10 | 82.238 |
| `qwen4_gdn_gates` | 30 | 80.288 | 0 | 0.000 |
| `qwen4_qsa_q_norm` | 10 | 59.453 | 0 | 0.000 |
| `qwen4_qsa_k_norm` | 10 | 58.847 | 0 | 0.000 |
| `qwen4_qsa_append_kv` | 10 | 51.965 | 0 | 0.000 |
| `gqa_decode_splitkv_d256_devlen_stage1` | 10 | 31.804 | 10 | 36.799 |
| `ple_gate` | 1 | 36.351 | 1 | 36.222 |
| `qwen4_qsa_rotate_q` | 10 | 34.656 | 0 | 0.000 |
| `qwen4_embed` | 1 | 11.648 | 1 | 11.392 |
| `argmax_f32_tiles` | 1 | 7.008 | 1 | 6.688 |
| `argmax_f32_final` | 1 | 5.343 | 1 | 4.896 |
| `ple_conv_inject` | 1 | 4.544 | 1 | 4.768 |
| `hc_silu_div4` | 1 | 1.664 | 0 | 0.000 |

## Retained changes

| Operation | Before launches | After launches | Before µs | After µs |
|---|---:|---:|---:|---:|
| GDN prep | 90 | 30 | 282.586 | 138.235 |
| QSA prep | 40 | 10 | 204.921 | 82.238 |
| MoE reduction and all HC injections | 120 | 80 | 388.085 | 301.750 |

GDN uses one CTA per 128-channel head and one gate CTA. Shared memory preserves the four strided FMAs and butterfly order of Q/K normalization. QSA uses 16 Q CTAs and two KV CTAs, keeps normalized coordinates in registers, and writes rotated K and raw V directly to the position-addressed cache. Together these remove 90 launches.

The MoE reduction accumulates eight expert slots in order, adds the shared contribution, and injects into four HC streams, removing 40 launches. The HC down projection applies the quarter-scale and SiLU during its epilogue, with quarter-scale alone on the four injection logits. This removes another 81 launches including the final head. HC collapse overlaps loads from four streams. The attention-side injection keeps its scalar implementation after the vector-load experiment.

## Dispatch measurements

Each column sums GPU microseconds across one position-5 decode step. The three experimental geometries were applied to all dense and indexed projections on the loaded checkpoint. The final column uses the mixed production dispatch. For HC down, its final timing includes the activation epilogue.

| N×K or indexed kernel | Count | Wave 32 µs | N32/W8 | N16/W4 | N8/W4 | Final µs |
|---|---:|---:|---:|---:|---:|---:|
| 260x8192 | 80 | 1249.9 | 1373.2 | 1249.9 | 1101.3 | 1104.4 |
| 8192x256 | 81 | 488.5 | 501.8 | 510.6 | 439.7 | 437.4 |
| 12288x2048 | 30 | 679.8 | 641.1 | 643.2 | 668.9 | 695.7 |
| 2048x4096 | 40 | 423.4 | 454.2 | 452.2 | 439.3 | 421.9 |
| moe_k32_paired_swiglu_indexed | 40 | 735.0 | 662.0 | 746.7 | 703.0 | 679.7 |
| moe_k32_down_indexed | 40 | 486.5 | 528.7 | 490.7 | 443.4 | 440.3 |
| 1024x2048p | 40 | 231.1 | 259.2 | 235.5 | 237.5 | 231.7 |
| 2048x512 | 40 | 149.7 | 157.8 | 162.6 | 135.1 | 134.0 |
| 8192x2048 | 11 | 197.2 | 169.2 | 199.1 | 180.9 | 201.0 |
| 2048x2048 | 1 | 8.0 | 8.1 | 7.2 | 7.0 | 7.4 |
| 512x2048 | 20 | 126.4 | 129.2 | 106.8 | 101.3 | 109.9 |
| 256x8192 | 1 | 17.4 | 17.7 | 17.9 | 13.1 | 14.4 |
| 248320x2048 | 1 | 315.5 | 315.1 | 325.4 | 328.7 | 313.8 |

The largest repeated dense cost was the 260×8192 HC down projection. It uses N8/W4, as do HC up, the final HC down, shared down, QSA K/V, and PLE value. Both indexed expert kernels use N8/W4. Larger QKV, shared paired SwiGLU, mixer output and vocabulary projection keep their original dispatch.

| KV splits | Stage 1 µs, ten layers | Merge µs, ten layers | Total µs |
|---:|---:|---:|---:|
| 16 | 33.214 | 107.835 | 141.049 |
| 8 | 32.416 | 63.608 | 96.024 |
| 4 | 37.600 | 38.174 | 75.774 |
| 2 | 43.999 | 28.575 | 72.574 |

For capacities up to 128 the dispatcher caps the existing split heuristic at four. Larger capacities retain the previous sizing rule. Two splits had the lowest stage-plus-merge time at six visible tokens. Four splits won the longer unprofiled prompt sweep below, which includes up to 58 visible tokens.

## End-to-end selection

With all other kernels fixed, six configurations each decoded both full prompts four times in one process, alternating forward and reverse order. Each run checked all 80 IDs against the initial configuration. The table gives median pooled graph throughput over 78 timed intervals per trial.

| Indexed paired tile | KV splits | Median tok/s |
|---|---:|---:|
| N32/W8 | 2 | 140.451 |
| N16/W4 | 2 | 140.368 |
| N8/W4 | 2 | 141.032 |
| N32/W8 | 4 | 141.168 |
| N32/W8 | 8 | 141.103 |
| N32/W8 | 16 | 140.114 |

At two splits, N8/W4 beat both other paired tiles in every round. At fixed N32/W8, four splits had the highest median throughput. The unprofiled production benchmark above measures the combined selection.

## Verification

The serial release suites for `voltasass-kernels-gemm` and `voltasass-engine` reported 50 passed, 0 failed and 1 ignored, including reported integration and doc-test targets. The benchmark also checked 32 and 48 graph executions. [Wave 31 reference IDs](wave31_qwen4_35b_a3b_v100.md)

The one default-ignored test, the V100 argmax tile latency measurement, also passed when run explicitly.
