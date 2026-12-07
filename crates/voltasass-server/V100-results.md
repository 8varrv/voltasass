# Qwen3-0.6B serving on Tesla V100-PCIE-32GB

Measured on December 7, 2026, over Windows TCP loopback. The server used FP16 KV, CUDA graphs, a 4,096-token context, and two resident sessions. One client issued requests sequentially. The release suite passed all five unit tests and its live integration test.

| Measurement | Observed |
| --- | ---: |
| Turn-two cold TTFT after eviction | 925.98 ms |
| Same turn with 2,258 cached tokens | 28.30 ms |
| TTFT reduction | 897.68 ms (96.94%, 32.72x speedup) |
| Persistent GET /metrics round-trip, mean of 30 | 0.042 ms |
| N-gram completion, 64 output tokens per HTTP round-trip | 331.29 tok/s |
| Draft acceptance rate, up to 4 draft tokens | 27.27% |
| Mean decoded tokens per verification step | 1.235 |

The cache benchmark continued a tokenized conversation transcript after an unrelated request used another slot. It checked reuse of the first turn's prompt and forwarded completion IDs, evicted the history with two distinct prompts, and replayed the identical follow-up. Both responses had the same greedy completion. TTFT measures request arrival through first token selection. The table shows a single paired observation.

The keep-alive measurement excludes the initial TCP connection and warm-up request. The speculative benchmark includes request transmission, prefill, verification, response transfer, and client-side JSON parsing. It used the repeated prompt “red blue red blue red blue red blue” with temperature zero. The integration test also exercised chat multi-turn reuse, chunked SSE followed by another request on the same socket, and both CLI and JSON selection of speculative decoding.

## Serving behavior

Each slot requires a resident model and its own KV because the engine Session borrows its model exclusively. The default is one slot. Ordinary requests select the longest committed token prefix, breaking ties by least recent use. GET /metrics reports hit rate over successful cache-eligible generations, exact skipped prefill tokens, and estimated cumulative TTFT savings based on measured cold time per prompt token.

Speculative generation uses the first slot, which starts a fresh session afterward. The engine returns verified tokens as a batch. Speculative SSE delivers its content after that batch returns, and its acceptance statistics describe the entire verification run, including work beyond a response stop. Ordinary streaming flushes each engine text delta as it arrives.

## Reproduction

Run from D:\SASS with models\Qwen3-0.6B present.

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-server-w10"
cargo test --release -p voltasass-server -- --nocapture
```
