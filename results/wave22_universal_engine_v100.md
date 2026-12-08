# Wave 22 · Dense and hybrid decode on Tesla V100 PCIe 32 GB

Dense FP16 graph decode gained **13.16% on Qwen3-0.6B** and **4.48% on Qwen3-8B**. Fused QKV preparation removed three kernel launches per layer. Both models reproduced all 64 pre-change greedy token IDs in eager and graph mode. The 27B hybrid model reproduced the Wave 18C and Wave 20 IDs in all four modes and sustained **52.7 tok/s** on both graph prompts.

## Decode results

| Model and prompt | Mode | Before tok/s | Wave 22 tok/s | Before ms/token | Wave 22 ms/token | Kernel launches/layer, before → after |
|---|---|---:|---:|---:|---:|---:|
| 0.6B · capital | Eager | 418.801 | 427.774 | 2.388 | 2.338 | 12 → 12 |
| 0.6B · capital | Graph | 516.226 | **584.136** | 1.937 | **1.712** | 12 → 9 |
| 8B · capital | Eager | 137.879 | 138.212 | 7.253 | 7.235 | 12 → 12 |
| 8B · capital | Graph | 148.380 | **155.028** | 6.739 | **6.450** | 12 → 9 |
| 27B · capital | Graph | 52.780 | **52.731** | 18.947 | 18.964 | 9 → 9 |
| 27B · GPU | Graph | 52.725 | **52.714** | 18.966 | 18.970 | 9 → 9 |

Dense baselines used a release executable built immediately before the edit. Each table entry is the median rate across qualifying before/after pairs, with latency calculated as 1000 divided by that rate. The 27B baselines are Wave 20's clock-qualified resident N8/W4 medians. Wave 20's standalone `bench_hybrid` recorded 52.664 and 48.451 tok/s. Wave 22 ran the production `bench_hybrid` once. The hybrid decoder already used the 5120-wide B256 norms and N8/W4 down projection. [Wave 20 results](wave20_universal_kernels.md) · [Wave 22 rates and sample counts](../target/wave22/comparison.txt)

Launch counts follow the production decode call paths and exclude embedding, final norm, LM head and token selection. Dense graph capture saves 84 kernel nodes across 28 layers on 0.6B and 108 across 36 layers on 8B. Each of the hybrid model's 48 GDN and 16 full-attention layers executes nine kernels in greedy graph decode. The hybrid benchmark counted 32 and 48 whole-model graph launches for the two generations. [Dense engine](../crates/voltasass-engine/src/layer.rs) · [Hybrid engine](../crates/voltasass-engine/src/hybrid.rs) · [Hybrid benchmark output](../target/wave22/hybrid.log)

## Measurement and parity

The dense CLI generated 64 greedy IDs for `The capital of France is` using `--kv-format fp16 --max-tokens 64 --print-token-ids`. Each run timed the 63 decode steps after prefill. The 0.6B run loaded the checkpoint via `--model`, and the 8B run loaded `models/Qwen3-8B-vpack` via `--load-vpack`. Eager and graph IDs matched the pre-change eager array on every run, including those excluded from timing. [Paired runner](../target/wave22/paired.cjs) · [ID and telemetry comparison](../target/wave22/summarize.cjs)

Runs used GPU 1 exclusively and retained its existing 250 W limit. The paired runs alternated build order. A pair qualified when both decode windows contained a telemetry sample and all samples showed a 250 W limit, 1380 MHz SM clock and a zero throttle mask. Windows were estimated from the timestamp of the first output line following decode and the reported decode rate. Sampling used `nvidia-smi -i 1 -lms 50`. The 0.6B graph qualified in 2 of 6 pairs (8 samples), 0.6B eager in 3 of 3 (14), 8B graph in 3 of 3 (40), and 8B eager in 3 of 3 (43). The short 0.6B graph windows yielded just two samples per qualifying run. [Paired telemetry](../target/wave22/paired.csv) · [Additional 0.6B graph telemetry](../target/wave22/extra.csv)

The 27B benchmark generated 32 IDs for the capital prompt and 48 for `Explain how a GPU works in one concise sentence:`. Greedy, graph, adaptive and profile each matched **80/80 IDs** against both archives. The two graph decode windows contained 10 and 14 qualifying samples, respectively, with peak sampled draws of 233.18 and 234.52 W. [Hybrid telemetry](../target/wave22/hybrid.csv) · [Wave 18C IDs](../target/wave18c/final.log) · [Wave 20 IDs](../target/w20-hybrid.log)

## Implementation and release checks

The dense graph applies optional QKV bias before the D=128, 128-token-page FP16 fusion. Layers with both head norms use the normalized kernel. Layers with neither use the plain kernel. Partial norms and INT8 retain split preparation, and other head dimensions retain their existing paths. Single-row plain and residual-add norms select B256 at widths 1024, 5120, 6144, 7168 and 8192. The 8B model uses B128 at width 4096. [Dense dispatch](../crates/voltasass-engine/src/layer.rs)

`RUST_TEST_THREADS=1 cargo test --release -p voltasass-kernels-gemm -p voltasass-kernels-ops -p voltasass-engine` passed **37 tests, zero failures, zero ignored** using the default target directory. The totals were 27 engine, 5 GEMM and 5 ops. The suite includes fused-versus-split kernel comparisons, page-boundary coverage and real-checkpoint decoding. [Release test log](../target/wave22/tests.log)
