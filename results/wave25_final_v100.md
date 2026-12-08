# Wave 25 · First-page attention and single-copy K32 on V100

Qwen3-0.6B reached **621.485 tok/s** and Qwen3-8B reached **157.799 tok/s** in FP16 graph decode, up 6.39% and 1.79% from Wave 22. Removing the second trunk allocation freed **227,082,240 bytes** and **3,581,411,328 bytes**, respectively. Both dense models reproduced all 64 archived token IDs in graph and eager mode. The 27B hybrid reproduced all 80 archived IDs in each of four modes.

## Throughput and latency

| Model and prompt | Mode | Wave 22 tok/s | Wave 25 tok/s | Change | Wave 25 ms/decode token | Wave 22 TTFT ms | Wave 25 TTFT ms | Clean Wave 25 samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B · capital | Graph | 584.136 | 621.485 | +6.39% | 1.609 | 9.906 | 9.921 | 4 |
| 0.6B · capital | Eager | 427.774 | 420.055 | −1.80% | 2.381 | 9.729 | 13.885 | 4 |
| 8B · capital | Graph | 155.028 | 157.799 | +1.79% | 6.337 | 42.813 | 42.346 | 12 |
| 8B · capital | Eager | 138.212 | 138.030 | −0.13% | 7.245 | 43.180 | 42.354 | 15 |
| 27B · capital | Graph | 52.731 | 52.854 | +0.23% | 18.920 | 95.071 | 95.188 | 19 |
| 27B · GPU | Graph | 52.714 | 52.794 | +0.15% | 18.942 | 208.237 | 208.764 | 26 |

Wave 22 dense values are medians over the original clock-qualified pairs. Wave 25 reports the first qualifying release run for each mode. The first 0.6B eager run failed clock qualification. These comparisons include changes since Wave 22 and use a single qualifying observation per Wave 25 row. Wave 23A measured static instruction schedules and ran correctness tests. Its audit provides no three-model throughput, TTFT, resident-memory or generated-ID baseline. [Wave 22 report](wave22_universal_engine_v100.md) · [Wave 22 paired timings](../target/wave22/comparison.txt) · [Wave 23A audit](wave23a_stall_audit.md)

## Memory, launches and parity

| Model | Wave 22 resident bytes | Wave 25 resident bytes | Bytes freed | Graph kernels/layer, Wave 22 → 25 | Wave 25 exact IDs vs Wave 22 |
|---|---:|---:|---:|---|---|
| Qwen3-0.6B | 1,175,210,360 | 948,128,120 | 227,082,240 | 9 → 8 | 64/64 each, eager and graph |
| Qwen3-8B | 10,001,397,912 | 6,419,986,584 | 3,581,411,328 | 9 → 8 | 64/64 each, eager and graph |
| Qwen3.8-27B IQ4_XS | 18,657,050,624 | 18,657,050,624 | 0 | 9 → 9 | 80/80 each, greedy, graph, adaptive and profile |

Dense memory values are engine-reported `vram_bytes`; hybrid uses `resident_bytes`. Launch counts follow the decode call paths and exclude embedding, final norm, LM head and argmax. Wave 23A rescheduled instructions within kernels and retained the Wave 22 launch structure. Dense eager uses 12 kernels/layer. First-page graph decode removes one merge per dense layer, or 28 launches/token on 0.6B and 36 on 8B. Both hybrid layer types retain nine kernels/layer. The hybrid graph issued 32 and 48 whole-model launches for the two prompts. [Dense dispatch](../crates/voltasass-engine/src/layer.rs) · [Hybrid run](../target/wave25/hybrid-1.log)

## Measurement conditions

GPU 1 was a Tesla V100-PCIE-32GB. Every sampled decode interval reported a **250.00 W limit, 1380 MHz SM clock and 0x0 active throttle mask** for the included rows. Telemetry used read-only `nvidia-smi -i 1` polling at a requested 25 ms interval. The decode window ends at the first result line and extends backward by the reported duration. The sample counts above apply to decode, not loading or prefill. [Runner and qualification logic](../target/wave25/measure.py) · [Raw logs and telemetry CSVs](../target/wave25/)

Dense runs used the default release binary, FP16 KV, the five-token prompt `The capital of France is`, 64 output tokens and printed IDs. Each rate covers 63 decode steps. The 0.6B model used safetensors and the 8B model used the existing v1 vpack. The release `bench_hybrid` example loaded the IQ4_XS GGUF and generated 32 tokens for the capital prompt and 48 for `Explain how a GPU works in one concise sentence:`. The runner compared every generated ID with its Wave 22 archive. [0.6B graph](../target/wave25/0.6B-graph-1.log) · [0.6B eager](../target/wave25/0.6B-eager-2.log) · [8B graph](../target/wave25/8B-graph-1.log) · [8B eager](../target/wave25/8B-eager-1.log) · [Hybrid](../target/wave25/hybrid-1.log)

## Implementation and release verification

The direct kernel writes FP32 attention output and LSE when head dimension is 128, KV is FP16, the graph bucket has one split and the GQA group has at least two heads. Other paged graph cases retain stage 1 and merge. Aligned dense trunk projections upload once after host K16-to-K32 conversion. Both prefill scale products, the activation-tail product and batch verification select the HMMA cubin for the resident layout. The LM head and unaligned matrices retain K16. Export reconstructs the v1 K16 code order in 512-byte tiles and preserves the scale suffix. [Layer and storage](../crates/voltasass-engine/src/layer.rs) · [Prefill](../crates/voltasass-engine/src/prefill.rs) · [Batch verification](../crates/voltasass-engine/src/verify_batch.rs) · [v1 export](../crates/voltasass-engine/src/vpack_cache.rs)

| Wave | Release suites | Passed | Failed |
|---|---|---:|---:|
| 22 | Engine, GEMM, ops | 37 | 0 |
| 23A | Engine, attention, ops | 44 | 0 |
| 25 | Engine 28, attention 14, GEMM 7, ops 5 | 54 | 0 |

A fresh 8B safetensors-to-v1 export matched the archived SHA-256 digest for all 144 trunk matrices and every other tensor. Across 293 manifest entries, only `config.json` differed. The existing exporter includes additional architecture metadata such as EOS IDs and rotary dimension. Reloading the new export reproduced all 64 archived graph IDs. [Export hashes and reload output](../target/wave25/vpack-hashes.log)

Wave 25 ran the requested four-crate release command under `RUST_TEST_THREADS=1` in the default target directory. Its one ignored case, the opt-in V100 argmax timing measurement, also passed when invoked separately. The combined total was **55 distinct passes and zero failures**. The suite covered direct attention, K32/K16 HMMA equivalence, batched verification and v1 save/reload logits. [Release log](../target/wave25/tests.log) · [Opt-in measurement](../target/wave25/ignored.log)
