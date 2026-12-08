# Wave 18C — full-attention fusion and GDN conv4 on Tesla V100

The hybrid decoder fuses query preparation with KV cache append, folds the packed query gate into the D256 Split-KV merge, and issues the four-tap GDN convolution's weight, input and history loads together. The two attention fusions remove 32 kernel nodes per token across 16 full-attention layers. The GDN recurrence store and output-projection eviction policy retain their Wave 18B encodings.

## Matched graph decode

A dedicated two-way confirmation alternated Wave 18B and the retained build on one resident model. The retained configuration won **all eight comparisons**. Across four rounds, median rates rose from **52.150 to 52.524 tok/s** on capital and **52.116 to 52.528 tok/s** on GPU. The median within-round gains were **0.140 / 0.148 ms per token** or **0.73% / 0.78%**. All 54 samples in timed decode windows showed a 250 W limit and a zero clock-event mask. SM clocks sampled at 1380 and 1357 MHz. [Confirmation](../target/wave18c/confirm.log) · [Confirmation telemetry](../target/wave18c/confirm-telemetry.csv)

The separate component comparison held one Qwen3.8-27B-Uncensored-IQ4_XS.gguf model resident at capacity 128. Each round rotated the six configurations by one position on both the 32-ID capital prompt and 48-ID GPU prompt. Each generation reset state and captured a fresh graph. Three seconds of idle time between configurations were outside the decode timer. Rates use the 31 and 47 post-prefill tokens. All configurations produced identical IDs within every round. [Comparison log](../target/wave18c/paced.log) · [GPU 1 telemetry](../target/wave18c/paced-telemetry.csv)

| Change vs. resident Wave 18B | Capital ms/token saved | GPU ms/token saved | Qualifying pairs, capital / GPU |
|---|---:|---:|---:|
| Q + KV preparation | 0.081 | 0.064 | 3 / 2 |
| Merge + query gate | 0.027 | 0.037 | 4 / 3 |
| Conv4 loads | 0.045 | 0.054 | 4 / 3 |
| **All three** | **0.139** | **0.146** | **3 / 3** |

These are medians of within-round latency differences. A pair qualifies when each decode contains at least one 200 ms telemetry sample and every sampled value in both decode windows shows a 250 W limit, 1380 MHz SM, 877 MHz memory and zero clock-event mask. The combined path won all six qualifying pairs. Matched median rates rose from **52.590 to 52.973 tok/s** on capital and **52.554 to 52.948** on GPU. Median paired throughput gains were **0.74% and 0.77%**. Across all six rounds per prompt, including clock excursions, median savings were 0.136 and 0.146 ms/token. An earlier unpaced six-round comparison also favored the combined path, with 0.150 and 0.120 ms/token median savings. [Unpaced comparison](../target/wave18c/ab.log)

## Kernel measurements

One 28-CTA launch dispatches 24 query heads and four KV heads to disjoint output buffers. Each CTA takes a uniform path through its reduction barrier. The gated merge reads the second 256-float row of each packed query/gate pair and applies the original FP32 sigmoid before storing its two output vectors per lane. GDN conv4 uses one aligned 128-bit weight load and four scalar input/history loads on distinct scoreboards. Its four FFMAs retain their tap order, and every old history word is available before the shift.

In the real-model eager trace, separate Q/KV preparation averaged 4.065 + 4.043 µs and the fused launch averaged 4.224 µs. Merge and gate averaged 10.341 + 1.742 µs and the fused merge averaged 11.132 µs. Conv4 fell from 4.865 to 3.637 µs. The trace used 16 splits at capacity 128 and excluded the first token of each four-token generation. [CUPTI trace](../target/wave18c/crossover.csv)

## GDN write-through crossover

An offline CUDA 12.6 assembler probe lowered PTX `st.global.wt.v4.b32` to SM70 `STG.E.128.STRONG.SYS`, which the Rust emitter already supports. Only the state store changed in the WT path. The experiment independently varied the GDN output GEMV's weight-load eviction. A warm-up preceded four rotating rounds on the same model, with 576 measured GDN layers per policy. Entries are mean kernel durations in µs. [Disassembly](../target/wave18c/store.sass) · [Crossover order and IDs](../target/wave18c/crossover.log) · [Kernel trace](../target/wave18c/crossover.csv)

| State store | Output eviction | Recurrence | Output | Paired SwiGLU | Down + residual | Four-kernel total |
|---|---|---:|---:|---:|---:|---:|
| Wave 18B | Normal | 7.611 | 30.021 | 111.608 | 62.604 | 211.844 |
| WT | Normal | 7.590 | 29.974 | 111.563 | 62.650 | 211.777 |
| Wave 18B | EF | 7.770 | 25.629 | 127.343 | 69.384 | 230.126 |
| WT | EF | 7.778 | 25.696 | 127.424 | 69.426 | 230.323 |

With normal eviction, WT lowered the four-kernel total in two of four rounds. Adding WT to all three retained changes increased median graph latency by 0.008 / 0.007 ms per token across the six rounds per prompt. With EF, WT also increased the four-kernel mean. WT yielded no repeatable throughput gain. The trace measures kernel durations and leaves dirty L2 occupancy unresolved.

## Release verification

Final `bench_hybrid` reached **53.005 / 52.946 tok/s** in graph mode and recorded 32 / 48 graph launches. All eight ID arrays matched Wave 18B exactly, covering **80/80 tokens in each of greedy, graph, adaptive and profile**. All 35 GPU 1 telemetry samples between the first prompt and last output showed a 250 W power limit, 1380 MHz SM, 877 MHz memory and a zero clock-event mask. Peak sampled draw was 247.26 W. [Final run](../target/wave18c/final.log) · [Wave 18B IDs](../target/wave18b/final.log) · [Final telemetry](../target/wave18c/final-telemetry.csv)

`cargo test --release -p voltasass-kernels-attn -p voltasass-engine` passed **37 tests with zero failures**. The existing real-weight recurrence benchmark measured maximum relative L2 errors of 1.480e-7 for state and 2.467e-7 for output against FP64, with zero nonfinite values. [Release tests](../target/wave18c/tests.log) · [Recurrence results](../target/wave18c/recurrence.log)
