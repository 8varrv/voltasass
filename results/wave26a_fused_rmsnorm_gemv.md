# Wave 26A · Fused RMSNorm and K32 GEMV on V100

**NO-GO for engine integration.** At 250 W the fused graph tied the two-kernel control on 0.6B QKV and took 3.072–24.576 µs longer on the other six projections. Both epilogues passed the FP64 accuracy and guard checks. [Raw timings and accuracy](../target/w26a-matched.log)

## Matched timings

Median CUDA-event time in µs. The graph control launches RMSNorm then K32 GEMV. The fused graph launches one kernel. The last two timing columns measure direct single-kernel launches, using a pre-normalized activation for baseline GEMV. All GEMVs use the same N16/W4 geometry, weight layout, scattered upper-weight registers and eviction policy. Positive graph deltas indicate additional time.

| Model | Projection, N × K | Samples per arm | Control graph | Fused graph | Graph delta | GEMV alone | Fused alone | Fused relative L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B | QKV 4096 × 1024 | 320 | 13.312 | 13.312 | 0.000 | 11.264 | 13.312 | 1.747e-7 |
| 0.6B | Paired SwiGLU 6144 × 1024 | 320 | 15.360 | 18.432 | +3.072 | 12.288 | 17.408 | 2.323e-7 |
| 8B | QKV 6144 × 4096 | 320 | 26.624 | 40.960 | +14.336 | 23.552 | 40.960 | 1.334e-7 |
| 8B | Paired SwiGLU 24576 × 4096 | 320 | 71.680 | 87.040 | +15.360 | 68.608 | 86.016 | 2.240e-7 |
| 27B | GDN input 16480 × 5120 | 296 | 63.488 | 75.776 | +12.288 | 60.416 | 75.776 | 1.522e-7 |
| 27B | QKV 14336 × 5120 | 320 | 59.392 | 68.608 | +9.216 | 56.320 | 68.608 | 1.406e-7 |
| 27B | Paired SwiGLU 34816 × 5120 | 188 | 117.760 | 142.336 | +24.576 | 114.688 | 142.336 | 2.455e-7 |

The standalone overhead grew from 2.048 µs on 0.6B QKV to 27.648 µs on 27B paired SwiGLU. The graph recovered enough time to cover that overhead only on the smallest QKV projection.

## Projected decode cost

Applying the measured graph deltas once per eligible projection gives the following **projected savings in ms/token**. Negative savings mean slower decode.

| Model | Projections per token | Projected savings |
|---|---|---:|
| 0.6B | 28 QKV + 28 paired | −0.086 |
| 8B | 36 QKV + 36 paired | −1.069 |
| 27B | 48 GDN input + 16 QKV + 64 paired | −2.310 |

These projections assume independent substitution of each measured two-node subgraph. Real decode also includes residual updates and other consumers of normalized activations. The experiment timed isolated projections. [Dense layer counts](wave25_final_v100.md) · [Hybrid layer counts](adversarial_rev2_engine.md)

## Kernel and numerical verification

The Rust builder emits plain GEMV and paired SwiGLU cubins. Its nine arguments are `(x, packed_weights, y, n, k, code_bytes, pk, gamma, eps)`. Both activation vectors are FP32, aligned to 16 bytes and zero-padded through physical K. The normalization divisor uses logical K, specialized at build time. Both cubins passed `cuobjdump -elf -sass` with **112 registers/thread**, 128 threads/CTA and 528 bytes of static shared memory. Register capacity permits four resident CTAs/SM. [Builder](../crates/voltasass-kernels-gemm/src/lib.rs) · [SM70 emitter](../crates/voltasass-kernels-gemm/src/kernel.rs)

Each half-warp accumulates two FP32 sums of squares before multiplying its activation registers by gamma. Eight half-warps traverse disjoint G128 groups. After reconvergence a lane-XOR-16 shuffle combines the two halves, and one lane per warp writes its sum. Warp zero reduces these values after the existing CTA barrier. Empty half-warps start with zero sums. Both gate and up receive the inverse RMS before SwiGLU. The packed quantization is identical in both arms. FP32 operation order differs.

The CPU reference ran FP64 RMSNorm, rounded its output to the activation type accepted by `gemm_f64_from_vpack`, accumulated the projection in FP64 and applied FP64 SwiGLU for complete gate/up pairs. The worst fused relative L2 was **2.4551e-7** against the **5e-4** limit. All outputs were finite and all 32-word prefix and suffix guards survived. On 33 × 129, plain and paired errors were 1.3733e-7 and 2.3841e-7. On 33 × 384, with three G128 groups, they were 1.4568e-7 and 1.5291e-7. The serial release suite passed all seven tests. [Benchmark and oracle](../crates/voltasass-kernels-gemm/examples/bench_fused_rmsnorm_gemv.rs) · [Test output](../target/w26a-final-tests.log)

## Measurement protocol

The device was a Tesla V100-PCIE-32GB. The control used Wave 20 B256 RMSNorm at H=1024 and H=5120 and B128 at H=4096. CUDA graph capture and instantiation occurred before timing. After warmup, each trial ran four cache-conditioning GEMVs on disjoint allocations spanning at least 16 MiB of weight codes, then recorded the start event. The four measurement arms rotated through all starting positions. The first 12 rounds were discarded. [Wave 20 norm selection](wave20_universal_kernels.md) · [Benchmark source](../crates/voltasass-kernels-gemm/examples/bench_fused_rmsnorm_gemv.rs)

The telemetry filter retained complete four-round rotations only. Every reading from the sample immediately preceding the rotation through the first sample at or after its end had to report **1380 MHz SM, 250 W power limit and 0x0 clock-event reasons**. Gaps over 40 ms rejected the rotation. The 250 W figure is the configured limit. The table uses the qualified rounds from the raw log. Run `node target/w26a-qualify.cjs` from the workspace root to reproduce the counts and medians. [Telemetry](../target/w26a-matched-telemetry.csv) · [Qualification script](../target/w26a-qualify.cjs)
