# Wave 20 universal SM70 kernels

The Tesla V100-PCIE-32GB selected N8/W4 for three down-projection cases. Both 4096×12288 epilogues improved from 41.984 to 40.960 µs. The 5120×17408 residual add improved from 65.536 to 64.512 µs. On the 27B GGUF, the latter change preserved all 80 token IDs and improved graph decode by a median 0.29% on each prompt in matched comparisons.

## K32 GEMV

Each 128-thread CTA covers eight physical QPN lanes. Within a warp, four eight-lane groups handle consecutive K32 panels of one G128 scale group. The four warps advance through independent groups. The emitter pipelines two eight-float activation batches and hoists the next 128-bit weight load after the final packed source has been read. It uses the existing K32 payload and seven-argument ABI. All six combinations of store, residual add, paired SwiGLU and the two eviction policies disassembled successfully. Each reported 64 registers and eight operand-reuse instructions with raw bit 109 set. For 128-thread blocks this permits eight resident CTAs per SM by register capacity. [CUBIN audit](../target/w20-audit/summary.csv)

Median CUDA-event time in µs, with N×K denoting physical rows by input width. Each result retained 189 samples per variant in complete order rotations. Each bracketed interval sampled 250 W limit, 1380 MHz SM, 877 MHz memory and zero clock-event reasons. A separate K16 allocation conditioned the cache before each timed launch. Weight uploads, cache conditioning and residual resets precede the timing event. [Benchmark source](../crates/voltasass-kernels-gemm/examples/wave20_k32.rs) · [Raw samples](../target/w20-gemv.log) · [Telemetry](../target/w20-clock.csv)

| Model | N×K | Operation | N32/W8 | N16/W4 | N8/W4 | Enable N8 |
|---|---|---|---:|---:|---:|---|
| 0.6B | 1024×3072 | Down, store | 11.264 | 12.288 | 12.288 | |
| 0.6B | 1024×3072 | Down, add | 11.264 | 12.288 | 12.288 | |
| 0.6B | 1024×2048 | Out, store | 10.240 | 10.240 | 11.264 | |
| 0.6B | 4096×1024 | QKV, store | 11.264 | 10.240 | 11.264 | |
| 0.6B | 6144×1024 | Paired SwiGLU | 13.312 | 11.264 | 13.312 | |
| 8B | 4096×12288 | Down, store | 45.056 | 41.984 | 40.960 | Yes |
| 8B | 4096×12288 | Down, add | 45.056 | 41.984 | 40.960 | Yes |
| 8B | 4096×4096 | Out, store | 20.480 | 19.456 | 19.456 | |
| 8B | 6144×4096 | QKV, store | 29.696 | 21.504 | 29.696 | |
| 8B | 24576×4096 | Paired SwiGLU | 72.704 | 69.632 | 69.632 | |
| 27B | 16480×5120 | GDN in, store | 66.560 | 60.416 | 62.464 | |
| 27B | 5120×6144 | Out, normal eviction | 30.720 | 28.672 | 28.672 | |
| 27B | 5120×17408 | Down, add | 70.656 | 65.536 | 64.512 | Yes |

All checked K32 outputs, including the odd 33×129 case in all six N8 configurations, had finite values and intact 32-word guards on both sides. The maximum relative L2 error against FP64 was 2.35×10⁻⁷ or less. An early N8 schedule passed the isolated oracle but corrupted live layers. Giving the packed-half conversion eight cycles before FP32 consumption eliminated that failure in the final image. [Guard and oracle results](../target/w20-gemv.log)

## Single-row RMSNorm

Both vec4 builders accept H from 1024 through 8192 in steps of 1024. A 256-thread block processes H/1024 float4s per thread. The x and gamma vectors remain in registers across the reduction. Eight warp sums are read with two 128-bit shared loads. The 5120 wrapper retains its name, device symbols and launch ABI. The new entry points require 16-byte-aligned buffers and a single row of the specialized width.

Median µs per launch over 63 CUDA-event samples, each covering a 128-launch graph. All measurement windows passed the same clock and throttle checks. The largest improvement was at 8192. At 4096 the generic B128 kernel was faster for both operations. [Benchmark source](../crates/voltasass-kernels-ops/examples/wave18b_norm.rs) · [Oracle and timings](../target/w20-norm.log) · [Telemetry](../target/w20-norm-clock.csv)

| H | Plain B128 | Plain B256 | Fused B128 | Fused B256 |
|---:|---:|---:|---:|---:|
| 1024 | 2.128 | 2.000 | 2.352 | 2.208 |
| 2048 | 2.296 | 2.304 | 2.720 | 2.608 |
| 3072 | 2.608 | 2.648 | 3.080 | 2.976 |
| 4096 | 2.768 | 2.960 | 3.392 | 3.408 |
| 5120 | 3.448 | 3.152 | 4.048 | 3.832 |
| 6144 | 5.000 | 3.504 | 5.856 | 4.328 |
| 7168 | 5.432 | 3.776 | 6.408 | 4.616 |
| 8192 | 6.024 | 4.048 | 6.568 | 4.968 |

All 16 specializations passed cuobjdump ELF/SASS and register-count checks. FP64 comparisons covered the normalized output and the fused sum at every width. Maximum relative L2 error was 1.053×10⁻⁷, with zero non-finite values and intact 32-word guards. [Verification log](../target/w20-norm.log)

## 27B decode and release verification

The production bench_hybrid run on Qwen3.8-27B-Uncensored-IQ4_XS.gguf matched the archived 32 capital-prompt IDs and 48 GPU-prompt IDs exactly in greedy, graph, adaptive and profile modes. It issued 32 and 48 graph launches. Standalone graph throughput was 52.664 and 48.451 tok/s, respectively. [Production run](../target/w20-hybrid.log) · [Archived IDs](../target/wave19/final.log)

To isolate the small timing effect, eight alternating-order A/B rounds swapped only the down projection on one resident model. All rounds preserved identical IDs. Seven capital-prompt pairs and eight GPU-prompt pairs passed the clock criteria for both decode windows. N16 and N8 median throughputs were 52.643 and 52.780 tok/s on the capital prompt, and 52.584 and 52.725 tok/s on the GPU prompt. N8 won every qualifying pair. Median paired throughput gains were 0.290% and 0.290%. [Matched timings](../target/w20-resident.log) · [Telemetry](../target/w20-resident-clock.csv)

The requested release command passed **37 tests with zero failures** in the default target directory. The successful run set `RUST_TEST_THREADS=1` because concurrent GPU tests sharing the primary context invalidated CUDA graph capture in an earlier run. [Release test log](../target/w20-serial-tests.log)
