# Native SM70 decoder — live V100 results

Device: Tesla V100-PCIE-32GB (SM 7.0, driver API version 12060). CUDA Driver API and workspace-emitted SASS CUBINs only.

For the real 28-layer checkpoint, see [Qwen3-0.6B verification](#real-qwen3-06b-verification). The preceding synthetic layer and safetensors measurements below are the historical Wave 5 baseline.

## Four consecutive decode steps

H=512, I=1024, Hq=8, Hkv=2, D=64. Each side feeds its own output into its next step and keeps its own KV history. Reference: FP64 using the same packed codes and FP16 scales.

| Position | Relative L2 | Max absolute | RMS error | Non-finite |
|---:|---:|---:|---:|---:|
| 0 | 2.2560697599557641e-7 | 9.7463252934915090e-7 | 3.4719107740595543e-7 | 0 |
| 1 | 2.0268512170315146e-7 | 1.6484332392430190e-6 | 5.3565783068254321e-7 | 0 |
| 2 | 2.0060250075926892e-7 | 2.4666723588140371e-6 | 7.5193277366975979e-7 | 0 |
| 3 | 1.9746007116594828e-7 | 2.9506353955710551e-6 | 9.6147196754190614e-7 | 0 |

## Qwen3-8B layer shape

H=4096, I=12288, Hq=32, Hkv=8, D=128. Deterministic synthetic G128 QPN weights, nonuniform norm weights and populated FP32 KV caches. S includes the newly appended token. Both benchmarks use 32-way Split-KV (stage 1 plus merge) at full capacity. During generation the same two kernels use the capacity as physical head stride and the live prefix as the split extent.

Median of 21 same-stream CUDA-event samples after 5 warmups. Stage events synchronize individually. Total layer and chained layers are independently timed without intermediate fences; stage medians need not sum to the total. Input reset, cache initialization, packing and uploads are outside the events.

| Stage | S=128 (µs) | S=4096 (µs) | 36 × S=128 (ms) | 36 × S=4096 (ms) |
|---|---:|---:|---:|---:|
| RMSNorm | 30.720 | 30.720 | 1.1059 | 1.1059 |
| QKV GEMV | 31.744 | 31.744 | 1.1428 | 1.1428 |
| RoPE (Q + K) | 9.216 | 9.216 | 0.3318 | 0.3318 |
| KV append | 8.192 | 8.192 | 0.2949 | 0.2949 |
| GQA attention | 34.816 | 126.976 | 1.2534 | 4.5711 |
| O GEMV | 24.576 | 24.576 | 0.8847 | 0.8847 |
| Residual + RMSNorm | 43.008 | 43.008 | 1.5483 | 1.5483 |
| Gate GEMV | 48.128 | 48.128 | 1.7326 | 1.7326 |
| Up GEMV | 48.128 | 48.128 | 1.7326 | 1.7326 |
| SwiGLU | 8.192 | 9.216 | 0.2949 | 0.3318 |
| Down GEMV | 51.200 | 52.224 | 1.8432 | 1.8801 |
| Residual add | 8.192 | 8.192 | 0.2949 | 0.2949 |
| **Total layer** | 305.152 | 396.288 | 10.9855 | 14.2664 |

**Measured 2-layer chain:** 605.184 µs (S=128), 785.408 µs (S=4096), with separate resident weights and caches, and a shared in-place hidden vector. The 36-layer columns above are linear extrapolations, excluding embeddings, final norm, LM head and sampling.

Against the Wave 4 S=4096 unsplit result (2832.384 µs/layer), the measured layer speedup is 7.15×. A 36-layer decoder-only extrapolation is 14.27 ms/token (70.1 tokens/s).

Reproduce in PowerShell from the workspace root:

```powershell
$env:CARGO_TARGET_DIR = 'D:\SASS\target-engine-w5'
cargo test --release -p voltasass-engine -- --nocapture
cargo run --release -p voltasass-engine -- --layers 2
```

## Safetensors model verification

`tests/model_e2e.rs` wrote a single F32 Safetensors checkpoint for two independent
GQA layers (H=512, I=1024, Hq=8, Hkv=2, D=64, vocabulary 256). The loader
packed projections in N32 tiles, uploaded them, and closed the checkpoint.
Starting from token 17, the GPU and FP64 reference each advanced their own
KV caches and greedy token stream. The reference quantized the original
matrices independently, before serialization. Every comparison covered all
256 logits after the final RMSNorm and LM projection.

| Position | GPU / CPU greedy ID | Relative L2 | Non-finite |
|---:|---:|---:|---:|
| 0 | 221 / 221 | 1.805124741026e-7 | 0 |
| 1 | 86 / 86 | 1.832372476746e-7 | 0 |
| 2 | 253 / 253 | 1.682851252164e-7 | 0 |
| 3 | 77 / 77 | 1.623143144000e-7 | 0 |
| 4 | 212 / 212 | 1.561824823914e-7 | 0 |
| 5 | 94 / 94 | 1.624022933850e-7 | 0 |
| 6 | 165 / 165 | 1.562955356474e-7 | 0 |
| 7 | 205 / 205 | 1.664564880304e-7 | 0 |

**8/8 exact tokens; 6 release tests passed, 0 failed, 0 ignored.** The separate
D=128 FP64 regression exercised the dispatch threshold, unequal physical and
logical cache lengths, and full capacity (S=63, 64, 65, 66; capacity 66).

## Real Qwen3-0.6B verification

**7 release tests passed**, including `tests/real_qwen3.rs` on the local Tesla V100-PCIE-32GB. The checkpoint was `D:\SASS\models\Qwen3-0.6B\model.safetensors` (1,503,300,328 bytes). All 28 layers ran: hidden 1024, Q width 2048, KV width 1024, 16 query heads, 8 KV heads, head dimension 128, intermediate width 3072. The BF16 input embeddings and norm weights are losslessly expanded to FP32; projections, including the head derived from the tied embedding table, use Q4S-G128. The decode loop uses the fused paired gate/up SwiGLU kernel.

Layer 0 reference: CPU FP64, whole-matrix packing from the original BF16 tensors, versus the production loader's tiled packs. Position 1 exercises nontrivial attention across two keys, including Q/K normalization and RoPE.

| Position | Input token (ID) | Relative L2 | Max absolute error | Non-finite |
|---:|---|---:|---:|---:|
| 0 | `The` (785) | 1.4880865860201903e-7 | 1.5410481976618762e-7 | 0 |
| 1 | ` capital` (6722) | 2.1432766965430685e-7 | 2.4462899750332667e-7 | 0 |

**Resident VRAM delta: 1,057,619,968 bytes** (`cuMemGetInfo` free fell from 33,879,621,632 to 32,822,001,664 bytes after loading; context already retained, KV capacity 36). Both raw prompts encode to five tokens. The last prefill step produces the first generated token. For each prompt the timer covers the remaining 31 consecutive batch-one decode steps, including all 28 layers, final norm, vocabulary projection, synchronization, logits download, and host greedy selection. No speculative tokens, tokenization, packing or prefill are counted in the rate.

| Prompt | Generated tokens | Timed steps | Wall time | Decode tok/s |
|---|---:|---:|---:|---:|
| `The capital of France is` | 32 | 31 | 0.205773 s | **150.651** |
| `2 + 2 =` | 32 | 31 | 0.201184 s | **154.088** |

Exact decoded text, prompt plus continuation, with no chat template:

```text
The capital of France is Paris, and the capital of France is also the capital of the country of a country. So, what is the capital of the country of France?

Let me
```

```text
2 + 2 = 4, 4 + 4 = 8, 8 + 8 = 12, 12 + 12 = 2
```

Both start with the expected answer; subsequent text is verbatim, including the arithmetic error. Reproduce from `D:\SASS`:

```powershell
$env:CARGO_TARGET_DIR = 'D:\SASS\target-engine-w6'
cargo test --release -p voltasass-engine -- --nocapture
cargo run --release -p voltasass-engine -- --model 'D:\SASS\models\Qwen3-0.6B' --prompt 'The capital of France is' --max-tokens 32
```

## Wave 7 — sharded checkpoints, paged KV, GPU greedy selection and graphs

**Fastest measured: paged FP16 with graphs, 356.75 / 356.82 decode tok/s**
on the same Tesla V100-PCIE-32GB, real Qwen3-0.6B, all 28 layers. The
columns below are for the same two five-token prompts and 32 generated tokens
as Wave 6. Rates include the 31 subsequent serial decode steps, with a stream
synchronization and token download each step. No batching or speculative tokens.

| KV / selection | Capacity | Launch mode | France tok/s | Arithmetic tok/s |
|---|---:|---|---:|---:|
| Wave 6 FP32 / host | 36 | Eager | 150.651 | 154.088 |
| Wave 7 FP32 / GPU | 36 | Eager | 165.176 | 165.055 |
| Wave 7 FP32 / GPU | 256 | Eager | 160.470 | 160.612 |
| Wave 7 FP32 / GPU | 256 | Graph | 170.746 | 170.793 |
| Wave 7 paged FP16 / GPU | 256 | Eager | 314.631 | 314.476 |
| Wave 7 paged FP16 / GPU | 256 | Graph | **356.753** | **356.821** |
| Wave 7 paged INT8-G64 / GPU | 256 | Eager | 307.473 | 307.235 |
| Wave 7 paged INT8-G64 / GPU | 256 | Graph | **345.472** | **345.149** |

Capacity 36 repeats the original single-run protocol. Capacity 256 compares
all modes at equal allocation: median of three wall-clock runs following a
warmup generation per mode/prompt, excluding model loading, tokenization,
prefill, and graph construction. At these short live prefixes the FP32 path
launches attention per KV head; paged attention launches one stage over all
heads/pages, then one merge. The speedup is not solely a bandwidth saving.
Graphs capture two static segments per layer (input norm through Q/K head
norms; O projection through final residual) and one final norm/LM head/argmax
segment. Embedding, position-specific RoPE, append and live-prefix attention
remain eager. Graph replay produced exactly the eager token IDs in each format.

| KV format | Allocated KV bytes (28 layers, capacity 256) | Saving vs FP32 | Whole-model free VRAM delta before graph capture |
|---|---:|---:|---:|
| FP32 | 58,720,256 | — | 1,116,864,512 B |
| FP16 | 29,360,352 | 50.00% | 1,074,921,472 B |
| INT8-G64 | 15,139,040 | 74.22% | 1,058,144,256 B |

KV bytes count both cache planes, the two FP16 scales per INT8 head/token per
plane, and per-layer page tables. Paged allocation rounds up to 128 tokens:
these percentages do not apply to a 36-token capacity. The whole-model delta
uses `cuMemGetInfo` and also includes workspaces, weights and allocator effects.

FP16 reproduced the Wave 6 text on both prompts. INT8 generated
`The capital of France is Paris. So, what is the capital of the country that is the capital of France? Also, what is the capital of the country that is the capital of`
and reproduced the arithmetic continuation. INT8 is lossy: on a repeated
five-token sequence, layer-zero output relative L2 vs FP32 KV was 0.25344,
0.04371 and 0.05183 at positions 127–129 (FP16: 0.000251, 0.000156,
0.000137). The INT8 attention kernel itself matched a CPU FP64 reference on
the **same dequantized cache** at those positions with relative L2 at most
1.94e-7. This distinguishes quantization drift from a page-boundary error.

Native two-stage argmax matched CPU greedy IDs on real prompt logits in
each mode, and chose the smallest ID across tied tiles, warp strides and
signed zeros. Generation copies **4 bytes**, versus 607,744 bytes per
151,936-logit host vector. `forward_token` still returns the full logits for
diagnostics. The model loader accepts a checkpoint directory, a single file,
or the HF index; sharded reads retain metadata and one active payload file.

**Release suite on the V100: 11 passed, 0 failed, 0 ignored** (library 3,
binary 0, `e2e` 2, `model_e2e` 2, `real_qwen3` 1, `safetensors` 3,
doc tests 0). Includes all seven prior tests plus sharded/single reads,
GPU argmax edge cases, GPU group quantization and the INT8 page-boundary oracle.

```powershell
$env:CARGO_TARGET_DIR = 'D:\SASS\target-engine-w7'
cargo test --release -p voltasass-engine -- --nocapture
cargo run --release -p voltasass-engine -- --model 'D:\SASS\models\Qwen3-0.6B' --prompt 'The capital of France is' --max-tokens 32 --kv-format fp16 --graph
```

## Wave 8 — batched prefill, checkpoint reload and Gate E

Real Qwen3-0.6B, 28 layers, Tesla V100-PCIE-32GB. The last prompt row alone
goes through final RMSNorm, the LM head, and GPU argmax. The following
32-token comparison uses contiguous FP32 KV and no graphs. Both paths start
at position zero on the same resident model; TTFT includes prompt processing
and the synchronized return of the first ID. Model loading and tokenization
are outside that interval.

| 32-token prefill (`tests/real_qwen3.rs`) | TTFT (ms) | Prompt tokens/s |
|---|---:|---:|
| Token at a time, one LM head | 187.768 | 170.42 |
| Batched QPN HMMA + causal FlashAttention, one LM head | 17.126 | 1,868.47 |

The batched path reduced TTFT by **10.96×** in this run. Both returned ID
**13**. Across all 151,936 last-position logits, relative L2 was
**5.538789780573176e-6**, max absolute error **4.315376281738281e-5**,
with **0 non-finite**. Three HMMA products per projection account for both
the FP16 activation rounding and the FP16 rounding of dequantized weights.
The large projection matrices stay in HBM; scratch is reused across layers.

The numerical gate above is for FP32 KV. Paged prefill hands FlashAttention
the same FP16-rounded or INT8-dequantized values it writes to KV pages. An
independent two-page test checks the FP32 attention operands bit-for-bit
against those pages. Quantization boundaries can amplify small differences
between serial and batched arithmetic: in a separate 32-token comparison,
relative L2 was 8.35e-4 with FP16 KV and 4.52e-2 with INT8 KV.

### Checkpoint load and Gate E CLI

Fresh processes, warm OS file cache, 32 input and 32 generated tokens,
paged FP16 KV, graphs enabled, deterministic greedy. Each row is one
invocation (including first-use graph capture during generation, no warmup).
The two invocations emitted identical text.

| Source | Model load (ms) | `ttft_ms` | `prefill_tok_s` | `decode_tok_s` | `vram_bytes` |
|---|---:|---:|---:|---:|---:|
| BF16 Safetensors, quantize then upload | 15,095.814 | 15.452 | 2,070.903 | 280.362 | 948,285,816 |
| Verified vpack, upload packed bytes | 1,057.726 | 15.259 | 2,097.109 | 303.131 | 948,285,816 |

**14.27× faster model load** on the 0.6B checkpoint; 8B was not measured.
`load_ms` starts after tokenizer setup and primary context acquisition, and
includes the cache integrity checks for the model loader. This cache occupied
941,337,227 bytes including config, tokenizer and SHA-256 manifest. It is
independent of the original HF directory and of the conversion-time KV
capacity. It stores resident dense FP32 embeddings/norms and the QPN packed
projections, not intermediate KV, logits, or graphs.

`decode_tok_s` counts 31 complete non-speculative decode steps; for only one
generated token the JSON field is `null`. `vram_bytes` counts resident
model-owned device buffers after prompt scratch is released, excluding
driver allocations and other processes. With positive `--temperature`,
timing includes downloading logits and seeded CPU sampling. `--top-k 0`
and `--top-p 1` disable their respective filters. For example, append
`--temperature 0.8 --top-k 40 --top-p 0.95 --seed 1234` to a generation
command; omitting all four flags keeps GPU greedy selection.

**Release suite: 14 passed, 0 failed, 0 ignored** (library 6, binary 0,
`e2e` 2, `model_e2e` 2, `real_qwen3` 1, `safetensors` 3, doc tests 0).
The synthetic two-layer round-trip compares bitwise logits and greedy
sequences and rejects an altered norm file. Warm graph decode medians on the
two five-token real prompts were 356.780 and 357.136 tok/s with FP16 KV.

```powershell
$env:CARGO_TARGET_DIR = 'D:\SASS\target-engine-w8'
$p = 'Please answer the following question in one sentence using only the name of the city that would appear on a map of Europe as the capital of the country of France.'
$model = 'D:\SASS\models\Qwen3-0.6B'
$cache = 'D:\SASS\crates\voltasass-engine\qwen3-0.6b-vpack' # new or empty directory
cargo run --release -p voltasass-engine -- --model $model --save-vpack $cache --prompt $p --max-tokens 32 --kv-format fp16 --graph
cargo run --release -p voltasass-engine -- --load-vpack $cache --prompt $p --max-tokens 32 --kv-format fp16 --graph
cargo test --release -p voltasass-engine -- --nocapture
```
