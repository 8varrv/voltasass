# Wave 28B · Lossless SM70 verification

**Retain the D=256 hybrid attention specialization. Reject the N8/W4 schedule change.** Attention Stage 1 saved 0.768–1.536 µs per launch across the ten timed configurations. Whole-model graph throughput was effectively flat.

Measurements used the Tesla V100-PCIE-32GB and the default release target. Both arms of each reported pair were bracketed by telemetry showing a 250 W limit, 1380 MHz SM clock and zero active throttle flags. The filter excluded missing brackets and sample gaps over 100 ms. The power limit stayed at 250 W throughout.

## N8/W4 GEMM

The candidate moved the next-panel `IMAD.WIDE R14, R18, R27, R8` into the first octet’s low-half conversion gap. R18 had already advanced, and the current code load using R14:R15 had completed at the first code-word scoreboard wait. Splitting the last conversion’s five-cycle stall into one cycle followed by four on IMAD kept each low-half producer eight cycles ahead of its FFMA. The move used the existing register pair and preserved FFMA order, load widths, cache controls and the 64-register allocation.

A shape-filtered copy of `wave20_k32` loaded the saved original cubin and candidate in one context, initialized both outputs identically, and rotated launch order. All outputs and guard words matched bitwise. The worst relative L2 error against FP64 was 1.36e−7. Two runs returned the same unfiltered medians. The table uses the second run’s qualified pairs.

| Shape (N × K) | Output | Pairs | Original µs | Candidate µs |
|---|---|---:|---:|---:|
| 4096 × 12288 | Store | 189 | 40.960 | 40.960 |
| 4096 × 12288 | Residual | 189 | 40.960 | 40.960 |
| 5120 × 17408 | Residual | 189 | 64.512 | 64.512 |

The median paired difference was zero in every row. The restored GEMM source matches its pre-experiment SHA-256.

## D=256 hybrid split-KV attention

Hybrid construction fixes 24 query heads, four KV heads and a power-of-two split count from 2 through 32. The specialized kernel counts thresholds 6, 12 and 18 reached by the query head and replaces sequence-length division and remainder with a shift and mask. Its runner rejects launches with a different split count. Generic constructors retain their original launch contracts. Both emitters use 78 registers and share token boundary calculation, FP32 accumulation, record stores and merge code.

All **35 split/length cases** passed. For each of 2, 4, 8, 16 and 32 splits, the run checked lengths 0, 1, S−1, S, S+1, 128 and 2048 at capacity 2048. It compared every 1040-byte workspace record (including identically initialized padding), all 6144 output words and all 24 LSE words by bit pattern. Both variants also matched the FP64 causal GQA reference within relative L2 ≤ 5e−4 on nonempty inputs with zero nonfinite values. Empty output and LSE matched the oracle’s FP32 bit patterns.

Each standalone sample timed a captured batch of 16 Stage-1 launches with CUDA events, divided the elapsed time by 16, and excluded merge. Each row includes 32 qualified alternating-order pairs per length after warmup.

| Splits | Length 128 generic µs | Specialized µs | Length 2048 generic µs | Specialized µs |
|---:|---:|---:|---:|---:|
| 2 | 30.976 | 29.760 | 641.024 | 639.488 |
| 4 | 17.536 | 16.512 | 326.816 | 325.280 |
| 8 | 11.456 | 10.432 | 168.640 | 167.552 |
| 16 | 8.512 | 7.744 | 91.584 | 90.688 |
| 32 | 8.064 | 7.232 | 55.328 | 54.080 |

### Resident 27B graph decode

One resident IQ4_XS checkpoint served both variants with production GEMM, capacity 128 and 16 splits. Ten A/B rounds per prompt alternated order. Each arm reset recurrent state and captured its graph with the selected kernel. Rates exclude the first token. Every run checked its graph launch count and matched the baseline IDs. The 32 capital and 48 GPU-explanation IDs also matched the archived Wave 22 sequences.

| Prompt | Qualified pairs | Generic median tok/s | Specialized median tok/s | Median paired difference tok/s |
|---|---:|---:|---:|---:|
| Capital | 9 | 52.881225 | 52.885691 | +0.008991 |
| GPU explanation | 5 | 52.881460 | 52.891761 | +0.010680 |

The standalone reduction was repeatable and neither live median regressed. The live differences are too small to establish a meaningful model-wide speedup. Timing and telemetry logs are in `target/w28b/` under `gemm2`, `stage2` and `live2`.

## Release verification

With `RUST_TEST_THREADS=1`, `cargo test --release -p voltasass-kernels-gemm -p voltasass-kernels-attn -p voltasass-engine` passed 49 tests with zero failures. The single ignored V100 argmax latency test passed when run explicitly. The separate 35-case attention matrix passed twice.

On the retained build, Qwen3-8B graph decode with paged FP16 KV matched all **64/64** archived Wave 25 capital-prompt IDs. Qwen3.8-27B graph decode matched **80/80** as detailed above.
