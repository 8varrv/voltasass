# Wave 29 / High-Level Loops 1–2 on V100

Qwen3-0.6B loaded from safetensors in **1.44–1.47 s** and Qwen3-8B loaded from v1 vpack in **5.25–5.27 s** in the final clock-qualified runs. The approximate starting observations were 3.26 s and 6.07 s. These are individual process timings with uncontrolled filesystem cache state.

| Dense model | Mode | Load ms | TTFT ms | Decode tok/s | VRAM bytes | Archived IDs | Decode samples |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.6B | Eager | 1,436.601 | 9.790 | 490.914 | 945,299,392 | 64/64 | 4 |
| 0.6B | Graph | 1,467.911 | 14.079 | 627.634 | 945,299,392 | 64/64 | 3 |
| 8B | Eager | 5,245.988 | 41.464 | 147.449 | 6,412,581,152 | 64/64 | 13 |
| 8B | Graph | 5,266.596 | 41.544 | 160.816 | 6,412,581,152 | 64/64 | 12 |

The release CLI used FP16 KV, the five-token prompt `The capital of France is`, 64 generated tokens and printed IDs. Throughput covers the 63 decode steps after prefill. Both modes matched each model’s Wave 22 archive token for token. The first 0.6B graph run missed clock qualification and the table uses the second. [Dense logs and telemetry](../target/hl-loops/) · [Reference IDs](../target/wave22/)

## Qwen3.8-27B-Uncensored-IQ4_XS

The release `bench_hybrid` example loaded the GGUF once in **17.646 s** with **18,657,050,624 resident bytes**. It used FP32 KV and generated 32 tokens for the capital prompt and 48 for `Explain how a GPU works in one concise sentence:`. Decode rates cover 31 and 47 steps respectively. [Hybrid run](../target/hl-loops/hybrid-1.log)

| Mode | Capital TTFT ms | Capital tok/s | GPU TTFT ms | GPU tok/s | Archived IDs |
|---|---:|---:|---:|---:|---:|
| Greedy eager | 95.762 | 50.515 | 209.340 | 50.518 | 80/80 |
| Graph | 95.509 | 52.921 | 208.382 | 52.897 | 80/80 |
| Adaptive | 95.597 | 41.183 | 209.168 | 50.500 | 80/80 |
| Profile | 95.734 | 49.545 | 209.377 | 49.507 | 80/80 |

All benchmarks used the default release target. Read-only GPU 1 telemetry used a requested 25 ms interval. All samples in the selected decode windows showed a 250 W limit, 1380 MHz SM clock and zero active throttle flags. Hybrid capital sample counts were 18, 18, 24 and 20 in table order. The GPU prompt counts were 30, 28, 29 and 29. [Telemetry](../target/hl-loops/hybrid-1.csv) · [Window selection](../target/wave25/measure.py)

## Implementation and verification

The safetensors loader reuses raw and decoded staging buffers across quantization stripes. Workers write the final G128 code and scale planes directly, including interleaved gate/up rows. Large dense tensors decode in parallel. Safetensors and vpack share a scoped parallel K16-to-K32 conversion before upload. The vpack loader overlaps the head checksum with the embedding load.

Seeded sampling reuses per-thread ranking storage and sorts only the selected top K. Speculative verification reuses host result and ID buffers, reads hidden states on demand, and represents prompt-lookup proposals as borrowed tokens and point probabilities. Prefill uses its idle projection temporary for attention output. Public sampling and verification calls that return owned vectors still allocate their results.

The 14-crate release workspace suite passed **113 tests with zero failures** under `RUST_TEST_THREADS=1`. The single opt-in V100 argmax timing case passed separately, bringing the total to **114 distinct passes**. [Workspace log](../target/hl-loops/final-tests.log) · [Argmax log](../target/hl-loops/argmax.log)

A fresh 8B safetensors export matched the archived v1 SHA-256 hashes for all 144 trunk projections and all other tensor payloads. Of 293 manifest entries, 292 matched. Only `config.json` differed, as the current exporter includes additional architecture metadata. Both the export run and a separate reload matched all 64 archived graph IDs. [Hash comparison](../target/hl-loops/hashes.txt) · [Reload](../target/hl-loops/reload.log)

Wave 28B kept the D=256 attention specialization and rejected the N8/W4 schedule candidate. Wave 29A measured higher latency for Stream-K at both grid sizes on all four projection shapes and retained the production kernels. [Wave 28B](wave28b_lossless_verify.md) · [Wave 29A](wave29a_streamk_v100.md)
