# Wave 39 · DFlash 2 and EAGLE-3.1 on the 250 W V100

DFlash 2 median block latency fell by **3.1–19.4%** across five configurations. EAGLE-3.1 median step latency fell by **39.5–52.4%**. All five accuracy-case fingerprints matched the original implementation, and all four integration tests passed.

## Measurement

Both runs used the Tesla V100-PCIE-32GB, UUID `GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981`, driver 561.17, and the existing 250 W power limit. The baseline used the original drafter implementation, with the B=4 case added to the benchmark. The final run used identical synthetic seeds and shapes. Each reported distribution comprises 30 single-stream event samples after five warmups. Medians use sorted sample index 15 and p95 uses index 28. Measurements cover GPU-resident computation. Weight upload, host input staging, output download, and warmup-time Replay Graph instantiation fall outside the timed interval. Both runs used the release profile and one test thread.

## DFlash 2

Each case uses context length 16, head dimension 128 and vocabulary size 32,000. A block returns B−1 draft tokens. All latency columns are microseconds.

| H | B | Layers | Before median (min / p95) | After median (min / p95) | Median reduction | µs/draft token before → after | Weight MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 4 | 1 | 314.4 (311.3 / 319.5) | 258.0 (255.0 / 263.2) | 17.9% | 104.8 → 86.0 | 317.5 |
| 2048 | 8 | 1 | 342.0 (338.9 / 346.1) | 275.5 (271.4 / 281.6) | 19.4% | 48.9 → 39.4 | 317.5 |
| 4096 | 8 | 1 | 716.8 (708.6 / 722.9) | 596.0 (591.9 / 602.1) | 16.9% | 102.4 → 85.1 | 705.4 |
| 4096 | 16 | 1 | 986.1 (982.0 / 992.3) | 890.9 (884.7 / 900.1) | 9.7% | 65.7 → 59.4 | 705.4 |
| 4096 | 16 | 2 | 1601.5 (1596.4 / 1607.7) | 1551.4 (1542.1 / 1559.6) | 3.1% | 106.8 → 103.4 | 821.5 |

## EAGLE-3.1

KV length includes the current token. The fuse and decode measurements time separate operations. All latency columns are microseconds.

| H | Draft vocab | KV length | Fuse median before → after | Step before median (min / p95) | Step after median (min / p95) | Step reduction | Weight MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 32000 | 65 | 26.6 → 23.6 | 273.4 (271.4 / 279.6) | 162.8 (160.8 / 164.9) | 40.5% | 314.4 |
| 4096 | 32000 | 65 | 52.2 → 46.1 | 529.4 (527.4 / 535.6) | 320.5 (317.4 / 323.6) | 39.5% | 692.9 |
| 4096 | 16384 | 129 | 51.2 → 46.1 | 692.2 (685.1 / 696.3) | 329.7 (326.7 / 332.8) | 52.4% | 661.5 |

## Implementation and numerical decisions

- All projection payloads use G128 K32, with a single device allocation per weight matrix. The repository conversion is `repack_k16_to_k32`. Batched HMMA retains the original FP16 activation conversion. Paired single-row gate/up uses the K32 fused SwiGLU kernel.
- Plain single-row GEMV uses the standard K32 subtile when its eight-group rotation matches the original. Other shapes use a K32 specialization of the N16/W4 instruction template. It combines each pair of 64-bit weight reads into one aligned 128-bit read while preserving group rotation, FFMA order and warp reduction. Direct comparisons against the original GEMV matched every FP32 output word for N=521 and K=512, 1024, 1536, 2048, 3072, 4096, 5504 and 11008.
- The Wave 37A FP32 multivector trial changed all three DFlash accuracy fingerprints. For V2 L=1 the logits relative L2 moved from 6.081218e−4 to 2.607716e−4. The shipped dispatch retains the original HMMA arithmetic for M=2–8 to satisfy exact parity.
- Attention maps the KV head to grid Z, issues independent K and V loads on separate scoreboards, and retains the original warp-shuffle butterfly and FP32 softmax order. Depthwise convolution uses tap-major coefficients, 128-bit loads and stores for groups of four aligned channels, and scalar handling for other widths. Strided copies also select scalar or aligned vector access. Helper kernels use explicit producer delays and scoreboard waits.
- Repeated DFlash context lengths reuse one Replay Graph for the forward computation after token gather. A changed length runs eagerly on its first use and replaces the previous cache. EAGLE replays auxiliary fusion, the fixed projection prefix and the fixed output suffix. Token gather and position-dependent KV operations run on the same stream with their current arguments. Host features and feedback use reusable pinned staging. These timings include the eager launches in each path.

## Validation

The final serial integration suite passed all four tests in 78.77 s with no compiler warnings. H=512 outputs contained zero non-finite values. The original and final FP64 error reports against the dequantized CPU reference agreed at the displayed precision.

| Accuracy case | Hidden or fused relative L2 | Feedback relative L2 | Logits relative L2 |
|---|---:|---:|---:|
| DFlash V2, L=1 | 5.201837e−4 | — | 6.081218e−4 |
| DFlash V1, L=1 | 5.420908e−4 | — | 6.233701e−4 |
| DFlash V2, L=2 | 5.806083e−4 | — | 6.449537e−4 |
| EAGLE, both norms enabled | 7.069675e−7 | 8.807700e−7 | 9.500679e−7 |
| EAGLE, both norms disabled | 6.891552e−7 | 9.657784e−7 | 1.149725e−6 |

The accuracy tests exercise changed token and feature data on a reused DFlash graph, a context-length change, and EAGLE KV reset and rollback. Compute Sanitizer memcheck reported zero errors across both accuracy tests. CUDA Toolkit 12.6 cuobjdump decoded all 17 production kernel images for SM70. Every image had zero local memory and stack bytes, with no local loads or stores, unknown opcodes or disassembly warnings. The ordered K32 GEMV uses 126 registers, attention uses 58, and convolution uses 50.

```powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
cargo test --release --target-dir target-astra1 -p voltasass-engine --test spec_dflash_gpu_v100 -- --test-threads=1 --nocapture
```
