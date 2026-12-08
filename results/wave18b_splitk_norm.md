# Wave 18B on the 250 W V100

The production hybrid decoder uses 256 threads for both 5120-element norms and one-stage K32 GEMV for both projections. Across nine rotating-order graph comparisons per prompt on the same resident model, the norm change saved **0.125 ms/token on capital and 0.121 ms/token on GPU**. The final release command measured **52.136 / 52.096 tok/s**. The published Wave 18A peaks of 52.298 / 52.253 remain higher. [Matched measurements](../target/wave18b/ab.log) · [Final run](../target/wave18b/final.log)

| Graph decode, tok/s | Capital | GPU |
|---|---:|---:|
| Published Wave 17 | 48.751 | 48.719 |
| Published Wave 18A repeat | 52.298 | 52.253 |
| Wave 18A, matched median | 51.789 | 51.769 |
| Wave 18B, 256-thread norms, matched median | **52.128** | **52.095** |
| Same norms plus two-way split-down and fused merge, matched median | 51.813 | 51.786 |

Each round exercised all three configurations on each prompt with the same weights, allocations and benchmark code. The norm-only path beat the control in all 18 comparisons. Its median gain was 0.65% / 0.63%. The fused experiment wrote 40 KiB of partials, reduced the two rows in order, updated the residual and produced the next layer's normalized input in the existing norm launch. [Wave 18A measurements](wave18a_gdn_anomaly.md) · [Graph comparison](../target/wave18b/ab.log)

## Split-K sweep

Median CUDA-event microseconds for the GEMV stage alone, after a conditioning launch on separate weights. Four warps per CTA, 63 retained observations. The one-stage down control already includes the residual add. Split timings exclude the subsequent reduction.

| N × K | S=1 | S=2 | S=3 | S=4 |
|---|---:|---:|---:|---:|
| 5120 × 17408, down | 67.520 | 67.104 | 67.232 | 70.048 |
| 5120 × 6144, output | 30.976 | 31.552 | 32.576 | 35.072 |
| 16480 × 5120, GDN input | 63.648 | 63.552 | — | — |
| 14336 × 5120, QKV | 56.224 | 58.240 | — | — |

Each CTA writes one disjoint partial tile. Splits own contiguous G128 groups, with boundaries aligned to pairs for the N16 half-warps. For 136 groups across three splits the lengths are 46, 46 and 44. The output projection retained normal eviction in every split image. Across the two-, four- and eight-warp sweeps the largest relative L2 error against FP64 was 1.430e-7, all outputs were finite, and all guard words survived. The benchmark decoded every image with `cuobjdump -elf -sass` and checked weight-load eviction. [Four warps](../target/wave18b/splits-w4.log) · [Two warps](../target/wave18b/splits-w2.log) · [Eight warps](../target/wave18b/splits-w8.log)

## Single-row normalization

The existing 128-thread aligned path already used float4 loads and stores. The selected 256-thread kernel assigns five float4s per thread, keeps gamma and inputs in registers across the reduction, and reads eight warp sums using two 128-bit shared loads. The original entry points still serve generic widths and batches. [Emitter](../crates/voltasass-kernels-ops/src/lib.rs) · [Hybrid call sites](../crates/voltasass-engine/src/hybrid.rs)

| Standalone graph time, µs per launch | Control B128 | Candidate | Candidate block |
|---|---:|---:|---:|
| RMSNorm, final binary | 3.476 | **3.258** | 256 |
| Residual add + RMSNorm, final binary | 4.143 | **3.890** | 256 |
| RMSNorm, separate B512 trial | 3.462 | 3.329 | 512 |
| Residual add + RMSNorm, separate B512 trial | 4.108 | 4.058 | 512 |

Each time is the median of 60 graph replays with 128 calls per replay. In the B256 split trial, the two-partial fused residual norm took 5.640 µs versus 3.616 µs for plain B256 RMSNorm following a one-stage down projection. All norm and sum outputs passed the FP64 threshold and guard checks. [Final standalone run](../target/wave18b/norm-final.log) · [Fused B256 trial](../target/wave18b/norm.log) · [B512 trial](../target/wave18b/norm512.log)

In a separate replay, all four-warp GEMV outputs (including individual partial words), fused sums and normalized outputs matched bit for bit on repeated launches. [GEMV repeat](../target/wave18b/partials-repeat.log) · [Norm repeat](../target/wave18b/norm-repeat.log)

## Release verification

The requested GEMM, ops and engine release suite passed **35 tests with zero failures**. The final real-GGUF run reproduced all **32 + 48 token IDs** from Waves 17 and 18A in greedy, graph, adaptive and profile modes. Graph mode replayed 32 and 48 graphs. All 38 telemetry samples from the first prompt through the last output showed a 250 W limit, 877 MHz memory and a zero clock-event mask. The first sample showed 1357 MHz SM and the remaining 37 showed 1380 MHz. Peak sampled power was 232.57 W. [Tests](../target/wave18b/tests.log) · [Wave 17 IDs](../target/wave17-hybrid.log) · [Final IDs](../target/wave18b/final.log) · [Telemetry](../target/wave18b/final-telemetry.csv)

The experimental patch preserves the Rust split-K emitter, fused engine path and standalone and graph benchmarks. Applying it to a separate copy of the final source enables the `wave18b` GEMM sweep and the `wave18b_ab` engine comparison. The retained norm benchmark runs directly with `cargo run --release -p voltasass-kernels-ops --example wave18b_norm`. [Experimental patch](wave18b_experiment.patch)
