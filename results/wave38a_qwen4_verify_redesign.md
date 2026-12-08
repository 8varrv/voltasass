# Wave 38A · Qwen4-35B-A3B speculative verification on V100

Native MTP K=1 reached **172.79 tok/s on the YAML edit**, 12.7% above the 153.27 tok/s Baseline Replay Graph. Native MTP K=2 reached 164.91 tok/s on the same prompt. All 18 warmups and all 18 timed generations matched their prompt’s greedy reference across the full requested length.

Native MTP K=1 verification fell from 28.36–29.52 ms/step in Wave 35 to **10.72–10.88 ms/step**. K=4 fell from 45.29–52.49 to 18.31–19.01 ms/step. The 9–12 ms target was reached for K=1. Larger batches still cost more, and the GPU explanation accepted too few drafts to pay for verification. [Wave 35 measurements](wave35_qwen4_speculative.md)

Pooling the 285 post-prefill tokens over the three prompts gave 153.30 tok/s for Baseline Replay Graph, 151.14 for N-gram K=4, and 138.83, 124.66, 104.46 and 88.53 for Native MTP K=1 through 4. The throughput win was workload-dependent. N-gram’s 0.19 tok/s lead on France was a near tie.

## Measurements

December 8, 2026. One single-sequence release run per timed cell after a full-length warmup of the same mode and prompt. The checkpoint was Qwen4-35B-A3B-IQ4_XS.gguf, 32,227,348,768 bytes. The Tesla V100-PCIE-32GB reported driver 561.17 and a 250 W power limit. Capacity was 256 positions. The benchmark warms the target, draft, and verification paths and checks the warmup token IDs as well. Times describe these runs. Sub-percent throughput differences are within the resolution of a single-run comparison.

Throughput excludes prefill and counts 63, 127, or 95 decode tokens. Parity includes the first generated token. Verify is synchronized wall time per speculative round including lexical lookup, staging, verification, greedy selection, rollback and draft-cache repair. A round with no proposals uses the single-token Replay Graph. Draft includes proposal generation and its greedy reads. MiB gives the model-residency delta plus allocated device workspace relative to the baseline, excluding pinned host memory and graph instantiation overhead.

### France · 64 output tokens

| Mode | tok/s | Accepted / proposed | Rounds | Tokens/round | Verify ms/round | Draft ms/round | Extra MiB | Warm / timed parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Replay Graph | 153.27 | — | 63 | 1.000 | 6.525 | 0.0000 | 0.0 | Reference / exact |
| N-gram K=4 | 153.46 | 13 / 28 | 50 | 1.260 | 8.209 | 0.0011 | 77.6 | Exact / exact |
| Native MTP K=1 | 142.71 | 25 / 38 | 38 | 1.658 | 10.846 | 0.7710 | 513.6 | Exact / exact |
| Native MTP K=2 | 133.35 | 31 / 63 | 32 | 1.969 | 13.183 | 1.5795 | 513.6 | Exact / exact |
| Native MTP K=3 | 113.10 | 32 / 90 | 31 | 2.032 | 15.609 | 2.3590 | 513.6 | Exact / exact |
| Native MTP K=4 | 101.50 | 34 / 110 | 29 | 2.172 | 18.307 | 3.0958 | 513.6 | Exact / exact |

### GPU · 128 output tokens

| Mode | tok/s | Accepted / proposed | Rounds | Tokens/round | Verify ms/round | Draft ms/round | Extra MiB | Warm / timed parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Replay Graph | 153.34 | — | 127 | 1.000 | 6.521 | 0.0000 | 0.0 | Reference / exact |
| N-gram K=4 | 148.61 | 0 / 8 | 127 | 1.000 | 6.727 | 0.0019 | 77.6 | Exact / exact |
| Native MTP K=1 | 119.63 | 36 / 90 | 91 | 1.396 | 10.881 | 0.7838 | 513.6 | Exact / exact |
| Native MTP K=2 | 102.61 | 43 / 166 | 84 | 1.512 | 13.132 | 1.6016 | 513.6 | Exact / exact |
| Native MTP K=3 | 85.60 | 45 / 242 | 82 | 1.549 | 15.663 | 2.4286 | 513.6 | Exact / exact |
| Native MTP K=4 | 71.46 | 45 / 322 | 82 | 1.549 | 18.449 | 3.2223 | 513.6 | Exact / exact |

### YAML · 96 output tokens

| Mode | tok/s | Accepted / proposed | Rounds | Tokens/round | Verify ms/round | Draft ms/round | Extra MiB | Warm / timed parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Replay Graph | 153.27 | — | 95 | 1.000 | 6.524 | 0.0000 | 0.0 | Reference / exact |
| N-gram K=4 | 153.09 | 40 / 88 | 55 | 1.727 | 11.279 | 0.0029 | 77.6 | Exact / exact |
| Native MTP K=1 | 172.79 | 47 / 47 | 48 | 1.979 | 10.718 | 0.7354 | 513.6 | Exact / exact |
| Native MTP K=2 | 164.91 | 56 / 76 | 39 | 2.436 | 13.227 | 1.5432 | 513.6 | Exact / exact |
| Native MTP K=3 | 138.16 | 58 / 109 | 37 | 2.568 | 16.124 | 2.4584 | 513.6 | Exact / exact |
| Native MTP K=4 | 115.68 | 58 / 145 | 37 | 2.568 | 19.011 | 3.1834 | 513.6 | Exact / exact |

## Implementation and numerical checks

- Each scratch field owns a contiguous candidate-major array. Dense operators read and write its row addresses directly. HC down produces 260 values per block, with 256 consumed by HC up and four retained for injection. The HC up specialization keeps a 260-word activation pitch and the original 256-column packed weights.
- All dense K32 projections, including the PLE pair and vocabulary head, use the Wave 37A FP32 multivector kernels for M=2 and 3. At M=4 and 5, the 248,320-row vocabulary head and the 12,288-row GDN input use compensated HMMA. Its FP16 high and residual activation planes are packed in two launches for the whole batch. The other K32 projections retain the FP32 variants. The indexed experts, FP32 router, top-k and independent pointwise work dispatch across a candidate grid. [Wave 37A kernel measurements](wave37a_multivec_k32_gemv.md)
- Every round takes one logical GDN snapshot across 30 layers, 62.81 MiB in total including the convolution histories. Projections write raw GDN inputs and beta/alpha directly into a 7.07 MiB tape sized for five candidates. On rejection, each layer restores its snapshot and advances exactly the accepted drafts plus the preceding target input. The recurrence keeps state in registers across the committed prefix. PLE restores the matching ring history. QSA uses a per-row causal length and overwrites discarded KV slots on subsequent steps.
- Replay Graphs are cached by verifier row count and by rollback prefix length. Stable input addresses receive pinned lexical vectors and step records on the same stream. The step record carries the token ID, cache position, visible length, ring slots and rotation coefficients. Native MTP caches separate first-proposal and recursive Replay Graphs. Teacher forcing repairs only the committed KV slots.
- During development, direct projection comparisons found intermittent errors over one 32-channel tile in candidate zero, including the vocabulary head. The integration now applies an SM70 store read-dependency barrier before reusing the destination-address register in each multivector epilogue. The focused comparison and full token-parity matrix passed after the change. The engine applies this scheduling fix when loading the Wave 37A images. Direct callers of the kernel crate still receive its original epilogue. Greedy parity here is measured on the three prompts. The serial model uses several specialized reduction orders.

## Reproduction

~~~powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
$env:CARGO_TARGET_DIR = 'D:/SASS/target-w38a'
$env:QWEN4_GGUF = 'D:/SASS/models/Qwen4-35B-A3B-IQ4_XS.gguf'
cargo run --release --target-dir target-w38a -p voltasass-engine --example bench_qwen4 -- $env:QWEN4_GGUF
cargo test --release --target-dir target-w38a -p voltasass-engine qwen4 -- --include-ignored --test-threads=1 --nocapture
~~~

The serial release filter ran 13 Qwen4 tests, including the full-checkpoint MTP logits comparison with FP64. MTP full-vocabulary relative L2 error was 4.363463799867608e-7. The benchmark enforces exact token parity for each mode and prompt. The three fixed input strings and CLI are in [bench_qwen4.rs](../crates/voltasass-engine/examples/bench_qwen4.rs).
