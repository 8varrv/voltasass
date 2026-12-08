# Qwen4-35B-A3B speculative decoding on Tesla V100

Every speculative run returned the same token IDs as Baseline Graph. Baseline Graph was faster on all three prompts. The verification cost exceeded the gain from accepting multiple tokens, even on the YAML edit.

## Measurements

Measured December 8, 2026. One release-mode run per prompt and configuration, using a 256-position FP32 KV cache and a single sequence. The first generated token belongs to prefill. Throughput and tokens per step count the remaining 63, 127, or 95 outputs. Acceptance is accepted drafts divided by proposed drafts. Each step emits one target prediction in addition to the accepted drafts. The parity comparison covers every generated ID, including the first.

Draft and verify times are synchronized wall-clock means per decode step. Verify includes host lexical lookup, input staging, checkpoint operations, target execution, greedy selection, and repair of committed MTP cache slots. For the baseline it is the full decode time per token. VRAM delta uses the CUDA free-memory change across model load plus speculative workspace allocation, relative to the baseline at the same capacity. It is an allocation-time measurement and excludes later CUDA Graph instantiation. Rates describe these runs on this device.

### France · 64 generated tokens

| Mode | tok/s | Accepted / proposed | Acceptance | Steps | Tokens/step | Verify ms/step | Draft ms/step | Δ VRAM MiB | Greedy IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Graph | 153.76 | — | — | 63 | 1.000 | 6.504 | 0.0000 | 0.0 | Reference |
| N-gram K=4 | 99.91 | 13/28 | 46.43% | 50 | 1.260 | 12.610 | 0.0009 | 606.0 | Exact |
| Native MTP K=1 | 56.83 | 25/38 | 65.79% | 38 | 1.658 | 28.360 | 0.8125 | 676.5 | Exact |
| Native MTP K=2 | 54.58 | 31/63 | 49.21% | 32 | 1.969 | 34.441 | 1.6276 | 798.5 | Exact |
| Native MTP K=3 | 44.55 | 32/90 | 35.56% | 31 | 2.032 | 43.209 | 2.4056 | 918.5 | Exact |
| Native MTP K=4 | 44.80 | 34/110 | 30.91% | 29 | 2.172 | 45.294 | 3.1927 | 1040.5 | Exact |

### GPU · 128 generated tokens

| Mode | tok/s | Accepted / proposed | Acceptance | Steps | Tokens/step | Verify ms/step | Draft ms/step | Δ VRAM MiB | Greedy IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Graph | 153.18 | — | — | 127 | 1.000 | 6.528 | 0.0000 | 0.0 | Reference |
| N-gram K=4 | 138.20 | 0/8 | 0.00% | 127 | 1.000 | 7.234 | 0.0011 | 606.0 | Exact |
| Native MTP K=1 | 47.19 | 36/90 | 40.00% | 91 | 1.396 | 28.771 | 0.8035 | 676.5 | Exact |
| Native MTP K=2 | 40.68 | 43/166 | 25.90% | 84 | 1.512 | 35.534 | 1.6333 | 798.5 | Exact |
| Native MTP K=3 | 34.16 | 45/242 | 18.59% | 82 | 1.549 | 42.890 | 2.4529 | 918.5 | Exact |
| Native MTP K=4 | 27.77 | 45/322 | 13.98% | 82 | 1.549 | 52.492 | 3.2763 | 1040.5 | Exact |

### YAML · 96 generated tokens

| Mode | tok/s | Accepted / proposed | Acceptance | Steps | Tokens/step | Verify ms/step | Draft ms/step | Δ VRAM MiB | Greedy IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Graph | 153.18 | — | — | 95 | 1.000 | 6.528 | 0.0000 | 0.0 | Reference |
| N-gram K=4 | 69.43 | 40/88 | 45.45% | 55 | 1.727 | 24.877 | 0.0016 | 606.0 | Exact |
| Native MTP K=1 | 65.31 | 47/47 | 100.00% | 48 | 1.979 | 29.516 | 0.7869 | 676.5 | Exact |
| Native MTP K=2 | 64.80 | 56/76 | 73.68% | 39 | 2.436 | 35.985 | 1.6074 | 798.5 | Exact |
| Native MTP K=3 | 59.21 | 58/109 | 53.21% | 37 | 2.568 | 40.899 | 2.4612 | 918.5 | Exact |
| Native MTP K=4 | 47.05 | 58/145 | 40.00% | 37 | 2.568 | 51.301 | 3.2750 | 1040.5 | Exact |

## Forward and rollback

The loader converts the optional block 40 matrices to G128 K32, including Q4_0 inputs and paired gate/up rows. Norm and router weights use FP32. The host PLE table is shared. The single-layer MTP cache is separate from the ten trunk QSA caches. The draft normalizes the next-token embedding once over 2048 features and the previous state once over all 8192. For each stream, it concatenates the common embedding followed by the corresponding 2048 hidden coordinates. Block 40 then applies its own HC, QSA, and routed-plus-shared MoE. Its HC head reads the four updated streams and uses the trunk vocabulary matrix. Prefill teacher-forces the prompt with zero initial previous state. Recursive proposals feed the draft block's updated wide state into its next invocation.

Verification processes the current token plus up to four proposed tokens layer by layer. A single K32 HMMA grid per dense projection covers every position. PLE, recurrence, attention visibility, and expert dispatch follow token order. Before each position changes a GDN layer, a stream-ordered device copy checkpoints that layer's delta matrix and its three raw convolution rows. PLE uses the same scheme for its nine-row history. The two-token host hash history is copied by value. On rejection, the first uncommitted row supplies the saved state. The next position bounds visible KV to the committed prefix, and later writes overwrite discarded slots. Committed MTP slots following the first are reconstructed from verified target hidden states.

The stock W4A16 K32 HMMA implementation initially failed greedy parity. The first mismatches were at zero-based generated indices 55 and 88 for N-gram on France and GPU. Native MTP diverged on all three prompts. The final verifier uses a compensated variant of the same K32 HMMA builder. It splits each FP32 input into a rounded FP16 head and FP16 residual, reuses the register-resident signed codes for both products, then applies the group scale in FP32. Both products share the one packed-weight panel load. Dense output rows are scattered back to per-position scratch; indexed experts retain their existing native kernels. The short-context runtime supports up to 2048 positions. All measured contexts fit inside the dense-equivalent QSA window. The parity result covers these prompts and lengths. Baseline GEMV and batched HMMA use different FP32 reduction orders.

## Numerical and instruction checks

The serial release filter passed all 13 Qwen4 tests, including the checkpoint-backed block 40 test. Its CPU reference decodes the represented K16/K32 weights, performs the entire draft forward in FP64 with a prepopulated two-head KV history, and compares all 248,320 logits and the winning token. Relative L2 was **4.36346 × 10⁻⁷**, below 5 × 10⁻⁴. This comparison uses the model's repacked weights.

The SM70 disassembly test invokes CUDA 12.6 `cuobjdump -elf -sass`. It checks named functions, valid instructions, vector loads/stores on the applicable kernels, and tensor-core instructions in the verifier. Selected disassembled instructions follow.

```text
w4a16_qpn_k32_hmma_compensated /*0840*/ HMMA.884.F32.F32.STEP0 R96, R64.ROW, R56.COL, RZ ;
qwen4_qsa_prep /*08c0*/ MUFU.RSQ R7, R7 ;
mtp_hidden_norm /*3290*/ MUFU.RSQ R7, R7 ;
mtp_embed_norm /*0e90*/ MUFU.RSQ R7, R7 ;
```

## Reproduction

A separate engine CLI run with `--graph --spec-type mtp --spec-draft-tokens 2 --max-tokens 4` on the France prompt returned `[11751, 11, 321, 279]` (" Paris, and the"). It proposed three tokens, accepted one, and completed two verification steps.

The checkpoint was `models/Qwen4-35B-A3B-IQ4_XS.gguf` (32,227,348,768 bytes). The device was Tesla V100-PCIE-32GB, SM 7.0, driver 561.17, with a 250 W power limit. The run used the existing power setting. The benchmark prints the first mismatch index and exits unsuccessfully if any token differs.

```powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
$env:CARGO_TARGET_DIR = 'D:/SASS/target-w35'
cargo test --release --target-dir target-w35 -p voltasass-engine qwen4 -- --include-ignored --test-threads=1 --nocapture
cargo run --release --target-dir target-w35 -p voltasass-engine --example bench_qwen4 -- models/Qwen4-35B-A3B-IQ4_XS.gguf
```

| Prompt | Exact input |
|---|---|
| France | The capital of France is |
| GPU | Explain how a GPU works in one concise sentence: |
| YAML | Repeat this exact YAML config and change only version from 1 to 2: name: voltasass, arch: sm70, gpu: Tesla V100-PCIE-32GB, version: 1, features: [pure-rust, sass-emitter, cuda-graph, paged-kv, speculative]. Output: |
