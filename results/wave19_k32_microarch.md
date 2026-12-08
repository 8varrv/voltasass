# Wave 19 · SM70 K32 microarchitecture on the 250 W V100

**Retain Wave 18C at 250 W.** Reserving 102 registers improved paired SwiGLU in isolation, but none of the matched graph comparisons established a gain on both prompts. The combination chosen by the fastest CUPTI medians slowed graph decode by **18.20 / 15.13 µs per token** on the capital and GPU prompts. All 56 images passed output and guard verification.

## Experiment and correctness

The control images came directly from the Wave 18C shape dispatcher. All images retain Wave 17's two hoisted weight refills. Each case uses 128 threads, 512 bytes of static shared memory, a single CUDA stream, the same input and output addresses, and the same 91.91 MB conditioning operand. One separate 2176-CTA K32 paired launch streams the conditioning operand before each timed launch. The in-place residual is reset to the same values before each measurement.

| Mask bit | Isolated change | Checks |
|---:|---|---|
| 1 | Reserve 102 instead of 94 registers on paired and GDN input | Exactly two bytes changed, in global EIATTR_REGCOUNT and the text section's SHI_REGISTERS. The SASS matches at every PC. Both cuobjdump and the loaded driver's NUM_REGS attribute report 94 and 102. Other shapes already reserve 102. |
| 2 | Mark all 32 activation vector loads evict-last | nvdisasm shows LDG.E.EL.128.CONSTANT.SYS at the same PCs. All weight instructions stay byte-identical, including normal eviction on out_proj. |
| 4 | Interleave arithmetic in each of eight 16-element groups | After the first six LOP3 instructions, conversion starts before the last two extracts. Four early FFMAs alternate with four later low-half HADD2s. All global loads keep their PCs. The entire FFMA instruction sequence and accumulator dependency order match the control. |
| 8 | Permute two register pairs throughout the entry | R48↔R31 and R52↔R47 on GDN input and paired. R48↔R59 and R52↔R63 on down and the two other contiguous-register shapes. All 31 distinct three-source same-parity FFMAs disappear in each image. |

Combining bits applies the corresponding changes. All **56 shape/image combinations** produced zero differing FP32 words, zero guard errors, and zero nonfinite outputs. The FP64 relative L2 errors were 1.252e−7 on GDN input, 1.854e−7 on paired, 1.473e−7 on down, and at most 1.291e−7 on out_proj and qkv. The check uses deterministic packed four-bit weights, FP32 input, an independent FP64 reference including the epilogue, and 32 guard words at each end. It covers every output for that input. Every case was disassembled with nvdisasm and checked with cuobjdump. The bank-only listings also match an independent textual register substitution at every PC. [Correctness and driver registers](../target/wave19/strict.log) · [Disassembly audit](../target/wave19/audit.csv) · [Benchmark source](../target/wave19/w19_strict.rs) · [Variant generator](../target/wave19/w19_dump.rs)

The 2176 paired CTAs occupy five full 400-CTA waves plus 176 at the lower reservation, or six full 320-CTA waves plus 256 at the higher reservation, under the stated five- versus four-CTA residency model. GDN input launches 1030 CTAs, giving two full waves plus 230 versus three plus 70. These are scheduling-capacity calculations. The timers measure completed launches. An attempted continuous real-model sweep eventually reached the HBM thermal limit and clock-event mask 0x20. All reported graph comparisons below use matched pairs whose decode-window samples passed the clock and mask checks. No power-limit or clock setting was changed.

## Rotating microbenchmarks

Each cell gives **CUDA-event / CUPTI median µs**. The event measurements and the nvprof GPU trace come from separate runs with identical cyclic order and operands. Each pass warms the device, discards 128 rounds and records a further 512. We retained whole cyclic orderings only when the corresponding CUDA-event and CUPTI time windows both had 1380 MHz SM, 877 MHz HBM, a 250 W limit and a zero event-reason mask. The two telemetry samples bracketing a cycle must also pass, with at most 250 ms to the boundary. All 512 observations per image qualified in both passes, for 28,672 timed launches per timer. The harness paused 1 ms before each round and used a 58 °C HBM entry limit before warming each shape. Every qualifying image has equal representation in every position. CUPTI rows were assigned by launch order, with grid and row counts checked independently. Weights-only bandwidth uses the packed payload including scale words, or N × K × 33/64 bytes for these aligned shapes.


| Mask | Down + residual | Paired SwiGLU | GDN input | Output projection | QKV |
|---:|---:|---:|---:|---:|---:|
| 0 | 63.488 / 62.206 | 116.736 / 114.364 | 59.392 / 56.831 | 27.648 / 24.159 | 52.224 / 48.831 |
| 1 | n/a | 116.736 / 113.757 | 60.416 / 57.406 | n/a | n/a |
| 2 | 63.488 / 62.206 | 116.736 / 114.716 | 59.392 / 56.894 | 27.648 / 24.191 | 52.224 / 48.847 |
| 3 | n/a | 117.760 / 115.196 | 61.440 / 58.206 | n/a | n/a |
| 4 | 63.488 / 62.318 | 116.736 / 114.076 | 60.416 / 56.655 | 27.648 / 24.191 | 52.224 / 48.958 |
| 5 | n/a | 117.760 / 115.644 | 61.440 / 57.918 | n/a | n/a |
| 6 | 63.488 / 62.302 | 117.760 / 115.804 | 60.416 / 57.022 | 27.648 / 24.191 | 52.224 / 48.958 |
| 7 | n/a | 117.760 / 115.004 | 61.440 / 58.398 | n/a | n/a |
| 8 | 63.488 / 62.302 | 116.736 / 115.068 | 59.392 / 56.830 | 27.648 / 24.191 | 52.224 / 48.863 |
| 9 | n/a | 118.784 / 115.612 | 61.440 / 58.222 | n/a | n/a |
| 10 | 63.488 / 62.398 | 117.760 / 115.772 | 59.392 / 56.862 | 27.648 / 24.223 | 52.224 / 48.926 |
| 11 | n/a | 117.760 / 114.876 | 61.440 / 57.662 | n/a | n/a |
| 12 | 63.488 / 62.398 | 118.784 / 117.053 | 60.416 / 57.150 | 27.648 / 24.223 | 52.224 / 48.927 |
| 13 | n/a | 117.760 / 115.612 | 61.440 / 59.358 | n/a | n/a |
| 14 | 64.512 / 62.366 | 117.760 / 116.892 | 60.416 / 58.366 | 27.648 / 24.224 | 52.224 / 48.895 |
| 15 | n/a | 116.736 / 115.324 | 61.440 / 59.198 | n/a | n/a |

The paired reservation reduced median CUPTI time by **0.607 µs** (0.53%). It increased GDN input by **0.575 µs** (1.01%). Pipe interleaving reduced GDN CUPTI time by 0.176 µs but added 1.024 µs to its event median. The event medians were coarser than the CUPTI medians and frequently tied. QKV, out_proj and down had their best or tied-best CUPTI result with the original image. [Event records](../target/wave19/strict.log) · [Complete CUPTI trace](../target/wave19/strictprof.csv) · [512-sample medians](../target/wave19/stricttimes.csv) · [Timing-window counts](../target/wave19/cycles.log)

## Same-resident-model CUDA graph A/B

Every comparison held the 27B checkpoint, repacked weights, recurrent state allocations, scratch buffers and KV addresses resident. Switching variants replaced the five projection functions before generation. Each generation reset recurrent state and captured a new graph. Variant selection, graph capture and prompt processing fall outside the decode timer. Every generation checked exact token ID equality and one graph launch per output. The capital prompt produced 32 IDs (31 timed decode steps) and the GPU prompt produced 48 (47 timed steps).

Each table reports median throughput and median **paired** time saved per token, against the same prompt and round. A negative saving is a regression. Wins count strictly faster matched pairs. Round zero is warm-up. The five mask values follow **GDN input, paired SwiGLU, down + residual, output projection, QKV**.

### Individual hypotheses and initial combinations

| Masks (GDN, paired, down, out, QKV) | Capital tok/s | Saved us/tok | Wins/pairs | GPU tok/s | Saved us/tok | Wins/pairs |
|---|---:|---:|---:|---:|---:|---:|
| 0,0,0,0,0 | 52.5313 | 0 | 0/3 | 52.51947 | 0 | 0/2 |
| 0,1,0,0,0 | 52.52774 | -1.29 | 1/3 | 52.49663 | -8.29 | 1/2 |
| 1,0,0,0,0 | 52.37867 | -59.47 | 0/3 | 52.34221 | -64.48 | 0/2 |
| 2,2,2,2,2 | 52.54819 | 2.72 | 3/3 | 52.52307 | 1.3 | 1/2 |
| 4,4,4,4,4 | 52.52998 | -0.48 | 1/3 | 52.47321 | -16.79 | 0/2 |
| 8,8,8,0,0 | 52.53379 | -0.22 | 1/3 | 52.45271 | -24.24 | 0/2 |
| 4,1,2,2,10 | 52.48927 | -15.24 | 0/3 | 52.48811 | -11.38 | 0/2 |
| 8,1,0,0,2 | 52.53468 | -3.83 | 1/3 | 52.49622 | -8.43 | 0/2 |

The first sweep used back-to-back cases. The table excludes both sides of a pair if either had any sampled deviation from 1380/877 MHz, the 250 W limit or the zero clock-event mask. An additional 1.8 s pause between cases still produced thermal events, so that exploratory run contributes no reported medians. [Initial graph runs](../target/wave19/graph.log) · [Pair eligibility](../target/wave19/graph-qualified.csv) · [Initial telemetry](../target/wave19/graph.telemetry)

### Independent confirmation of activation eviction and two combinations

| Masks (GDN, paired, down, out, QKV) | Capital tok/s | Saved us/tok | Wins/pairs | GPU tok/s | Saved us/tok | Wins/pairs |
|---|---:|---:|---:|---:|---:|---:|
| 0,0,0,0,0 | 52.56073 | 0 | 0/4 | 52.52296 | 0 | 0/4 |
| 2,2,2,2,2 | 52.54842 | -4.49 | 2/4 | 52.50973 | -4.54 | 1/4 |
| 4,1,8,0,2 | 52.48091 | -27.48 | 0/4 | 52.44716 | -26.21 | 0/4 |
| 12,9,8,0,2 | 52.51005 | -20.49 | 0/4 | 52.4837 | -14.24 | 0/4 |

Before each group of four comparisons, the benchmark waited for HBM to cool to 58 °C and then ran a 12-token warm-up. All four retained rounds per prompt qualified. Across warm-up and retained generations, all **273** sampled decode records showed 1380/877 MHz, 250 W limit and zero clock-event flags. Peak draw was **241.89 W**. [Resident graph run](../target/wave19/confirm.log) · [Telemetry](../target/wave19/confirm.telemetry) · [Per-generation eligibility](../target/wave19/confirm-qualified.csv)

### Combinations selected by the clock-qualified sweep

The lowest CUPTI medians selected mask 4 for GDN input and mask 1 for paired. Requiring both event and CUPTI medians to match or beat baseline selected mask 8 for GDN input and mask 1 for paired. The last candidate adds the bank swap to all three projections proposed by the review.

| Masks (GDN, paired, down, out, QKV) | Capital tok/s | Saved us/tok | Wins/pairs | GPU tok/s | Saved us/tok | Wins/pairs |
|---|---:|---:|---:|---:|---:|---:|
| 0,0,0,0,0 | 52.53213 | 0 | 0/4 | 52.49021 | 0 | 0/4 |
| 4,1,0,0,0 | 52.46893 | -18.2 | 0/4 | 52.44853 | -15.13 | 1/4 |
| 8,1,0,0,0 | 52.50438 | -14.21 | 1/4 | 52.46398 | -6.83 | 2/4 |
| 8,9,8,0,0 | 52.50646 | -10.43 | 0/4 | 52.44438 | -14.57 | 0/4 |

These runs used a fresh resident model and a 12-token warm-up before each prompt group. Four retained rounds covered every order position. All 269 decode-window samples showed 1380/877 MHz and zero clock-event flags at the 250 W limit. Peak draw was 246.19 W. The CUPTI-selected combination cost 18.20 / 15.13 µs per token, and adding bank permutations to the joint-timer selection also lost on both prompts. The production dispatcher and emitters retain the Wave 18C images. [Graph comparison](../target/wave19/recheck.log) · [Eligibility and rates](../target/wave19/recheck-qualified.csv) · [Telemetry](../target/wave19/recheck.telemetry)

## Full eager CUPTI kernel and gap breakdown

The release CLI used the real GGUF, the five-ID capital prompt, and three generated IDs. The full columns cover all prompt and decode launches. The decode columns cover the two steps after the first generated ID. GDN input, QKV and output projection share a symbol and use distinct grids; the table identifies them by grid. The gap columns attribute elapsed device-timeline time between successive kernels to the following kernel. Full gaps include token boundaries. Decode gaps exclude token boundaries, setup, and final readback. Effective GB/s divides the resident packed weights plus scales by mean kernel duration, using decimal GB. [Full nvprof GPU trace](../target/wave19/eager.csv) · [CLI output](../target/wave19/eager.log) · [Aggregation source](../target/wave19/breakdown.rs)

| Kernel | Full trace launches | Full mean µs | Full total ms | Full preceding gaps ms | Decode launches | Mean µs | Kernel ms/tok | Weight GB/s | Gap before kernel ms/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w4a16_qpn_k32_paired_swiglu` | 448 | 112.593 | 50.442 | 0.402 | 128 | 112.550 | 7.20319 | 816.7 | 0.05787 |
| `w4a16_qpn_k32_gemv_add` | 448 | 63.499 | 28.447 | 0.397 | 128 | 63.421 | 4.05897 | 724.6 | 0.05686 |
| `w4a16_qpn_k32_gemv (gdn_in)` | 336 | 57.884 | 19.449 | 0.311 | 96 | 57.731 | 2.77111 | 753.6 | 0.04587 |
| `w4a16_qpn_k32_gemv (out_proj)` | 448 | 29.292 | 13.123 | 0.409 | 128 | 29.276 | 1.87368 | 554.0 | 0.05890 |
| `w4a16_qpn_k32_gemv (qkv)` | 112 | 50.462 | 5.652 | 0.100 | 32 | 50.353 | 0.80565 | 751.6 | 0.01459 |
| `w4a16_qpn_splitk` | 3 | 771.452 | 2.314 | 0.003 | 2 | 770.087 | 0.77009 | 851.3 | 0.00098 |
| `gdn_state_recurrence` | 336 | 8.126 | 2.730 | 0.311 | 96 | 8.123 | 0.38991 | — | 0.04435 |
| `residual_add_rmsnorm_5120` | 448 | 4.446 | 1.992 | 0.399 | 128 | 4.444 | 0.28439 | — | 0.05699 |
| `rmsnorm_5120` | 451 | 3.318 | 1.496 | 0.434 | 130 | 3.315 | 0.21545 | — | 0.06649 |
| `gdn_conv4_l2_gates` | 336 | 3.991 | 1.341 | 0.304 | 96 | 3.984 | 0.19121 | — | 0.04342 |
| `gdn_gated_rmsnorm` | 336 | 2.981 | 1.002 | 0.304 | 96 | 2.979 | 0.14297 | — | 0.04302 |
| `gqa_decode_splitkv_d256_merge_qgate` | 112 | 4.796 | 0.537 | 0.105 | 32 | 4.797 | 0.07675 | — | 0.01470 |
| `qwen_qkv_norm_rope_append` | 112 | 4.693 | 0.526 | 0.100 | 32 | 4.708 | 0.07532 | — | 0.01454 |
| `gqa_decode_splitkv_d256_devlen_stage1` | 112 | 4.047 | 0.453 | 0.106 | 32 | 4.493 | 0.07189 | — | 0.01502 |
| `argmax_f32_tiles` | 3 | 20.394 | 0.061 | 0.003 | 2 | 20.303 | 0.02030 | — | 0.00091 |
| `argmax_f32_final` | 3 | 5.717 | 0.017 | 0.003 | 2 | 5.615 | 0.00562 | — | 0.00096 |
| `hybrid_embedding_pos` | 7 | 2.505 | 0.018 | 0.301 | 2 | 2.160 | 0.00216 | — | 0.00000 |

The two decode steps averaged **18.9587 ms/tok in kernels** and **0.5355 ms/tok between kernels**, or 19.4941 ms/tok from embedding start to final argmax end. The 1160 within-step gaps had median 0.896 µs, p95 1.024 µs and maximum 10.431 µs. The single interval between steps was 121.116 µs and includes ID readback and host turnaround. The full trace contains 4051 kernel launches.

The six GEMV rows account for 17.483 ms/token, or 92.2% of traced kernel time. The output projection had the lowest measured effective weight bandwidth at 554.0 GB/s. Across all layers, paired SwiGLU consumed the most kernel time at 7.203 ms/token.

## Release verification

The retained production build ran at **52.961 / 52.949 graph tok/s** on the capital and GPU prompts, respectively. The published Wave 18C reference is 53.005 / 52.946. The release decision uses the paired resident-model comparisons above.

- All four modes (greedy, graph, adaptive and profile) reproduced the archived Wave 18C token arrays exactly, **80/80 IDs per mode**. The graph runs issued 32 and 48 full graph launches. [Final bench_hybrid output](../target/wave19/final.log) · [Reference output](../target/wave18c/final.log)
- All **14 telemetry samples inside final graph decode** showed 250 W limit, 1380 MHz SM, 877 MHz HBM and zero clock-event mask. From the first prompt through the last output, all 70 samples had the same power limit and zero event flags. Sixty-seven samples showed 1380 MHz. During the initial ramp, one showed 1230 MHz and two showed 1357 MHz. Peak sampled draw was 241.47 W. Sampling cannot resolve individual-kernel clock transients. [Final GPU 1 telemetry](../target/wave19/final.telemetry)
- The requested release command passed **40 tests with zero failures** across voltasass-toolchain, voltasass-kernels-gemm and voltasass-engine. The workspace used the default target directory. The trial kernels were generated in Rust, and experimental selection code was removed from the engine after benchmarking. [Release tests](../target/wave19/tests.log)
