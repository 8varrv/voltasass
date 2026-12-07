# Wave 10 engine results

Measured locally on a Tesla V100-PCIE-32GB and Ryzen 7 5700X (8 cores, 16 logical processors). Both checkpoints were loaded from the workspace models directory.

## Model loading

| Checkpoint | Serial baseline | Parallel loader | Speedup |
|---|---:|---:|---:|
| Qwen3-0.6B safetensors | 15,692.475 ms | 3,280.583 ms | 4.78x |
| Qwen3-8B-vpack | 7,483.065 ms | 6,015.878 ms | 1.24x |

These are the CLI's model-load wall times on the first non-speculative run of each version, excluding tokenizer loading. Filesystem caches were left under OS control. The six post-change CLI invocations per checkpoint spanned 3.24–3.53 seconds and 5.82–6.02 seconds respectively. The safetensors loader reads bounded stripes and converts and packs them on scoped workers. The vpack loader verifies independent projection files in parallel and prepares the following layer while the CUDA-owning thread uploads the current layer. Each upload consumes the bytes that were hashed.

## Greedy decode

Each cell is a single fresh-process measurement in tokens per second over 31 decode steps after prefill. All runs used 32 output tokens, FP32 KV, CUDA graphs, temperature zero and identical capacity within each comparison. Fixed and adaptive used prompt lookup with maximum draft length four. Timings include on-demand graph capture. The acceptance column counts accepted/proposed tokens for adaptive mode.

| Model | Prompt | Non-speculative | Fixed | Adaptive | Adaptive / non-spec | Adaptive acceptance |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | one two one two one two | 232.443 | 252.707 | 258.757 | 1.11x | 14/15 |
| 0.6B | The capital of France is | 237.670 | 217.226 | 217.194 | 0.91x | 5/13 |
| 8B | one two one two one two | 100.980 | 155.965 | 159.440 | 1.58x | 20/20 |
| 8B | The capital of France is | 102.286 | 175.719 | 167.015 | 1.63x | 20/20 |

Both speculative modes matched all 32 generated token IDs for both prompts on both models. These comparisons cover the measured sequences. The existing batched HMMA verifier and serial decoder use different floating-point arithmetic, so these measurements alone do not establish a universal token-equivalence guarantee. On the 0.6B prose run both speculative modes were slower than ordinary decoding. The controller starts at width one, doubles at an acceptance EMA of at least 0.75 and returns to one at or below 0.35. The EMA gives equal weight to the previous estimate and the latest nonempty proposal's accepted fraction.

Reproduce from the workspace root in PowerShell. Change the prompt to repeat the second comparison. Use the same command with each of the three mode settings.

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-engine-w10"
cargo build --release -p voltasass-engine
$exe = ".\target-engine-w10\release\voltasass-engine.exe"
$common = @("--prompt","one two one two one two","--temperature","0","--graph","--max-tokens","32","--print-token-ids")
foreach ($model in @(@("--model","models/Qwen3-0.6B"), @("--load-vpack","models/Qwen3-8B-vpack"))) {
    & $exe @model @common
    & $exe @model @common --spec-type ngram --spec-draft-tokens 4
    & $exe @model @common --spec-type ngram --spec-draft-tokens 4 --spec-adaptive
}
cargo test --release -p voltasass-engine -- --nocapture
```

## Hybrid state and attention

The CPU GDN recurrence accepts projected Q/K/V and gate inputs. ReplaySSM keeps speculative recurrent and convolution state separate from the committed state. The release test verifies bit patterns of the recurrent matrix and channel-major convolution history for every accepted prefix from zero through five, starting from a populated checkpoint. The hybrid manager supports one commit across all 48 recurrent layers in the 64-block layout, with every fourth slot reserved for full attention.

Directory and vpack loaders carry the rotary prefix width into decode, prefill and verification. The wide-head FP32-KV path rotates the configured prefix and uses the host attention reference for D=256. The existing V100 attention kernels handle D=64 and D=128. The timed runs exercised the real Qwen3 checkpoints. End-to-end Qwen3.8-27B GGUF inference and D=256 throughput were not measured. The hybrid manager is a library API for callers that supply the projected activations.

## Release verification

25 tests passed, including the existing real-checkpoint, MTP, paged KV, and speculative suites and the new bit-exact ReplaySSM test. During verification, an MTP rollback advanced its KV prefix over unwritten entries. The corrected path tracks the committed inputs of each MTP module and resets its history when starting a new speculative generation.
