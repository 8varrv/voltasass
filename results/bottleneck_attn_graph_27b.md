# V100 hybrid 27B decode audit

**Capital prompt, 31 decode steps.** An uninstrumented repeat gave **34.686 tok/s (28.830 ms/token)**, close to the recorded 34.706. With GPU activity tracing in a separate run, wall time was **28.048 ms**, of which **26.949 ms** ran kernels. Inter-kernel gaps occupied **0.999 ms**, and token handoff plus the readback occupied **0.101 ms**. The 16 full-attention blocks consumed **6.808 ms of kernel time**. Their MLP took 2.938 ms, the four per-KV-head attention calls took 1.037 ms, and Q/K/V projections took 1.213 ms. The D=256 path runs entirely on the GPU.

## Same-run timing ledger

Tesla V100-PCIE-32GB, TCC, driver 561.17, CUDA 12.6 nvprof, release build of the current source, IQ4_XS GGUF, capacity 128. Both prompts used the existing `bench_hybrid` example. Each greedy row below averages the entire decode interval after the prompt's first output. Native kernel durations come from device activity records, with one compute stream and no overlapping kernels. The measured CPU interval comes from `HybridRun.decode`. All numbers are ms per decoded token.

| Measurement | Capital, 31 steps, S=6–36 | GPU explanation, 47 steps, S=12–58 |
|---|---:|---:|
| Wall, same traced run | 28.0481 | 28.7109 |
| Embedding / 48 GDN / 16 full / head kernels | 0.0021 / 19.3172 / 6.8077 / 0.8215 | 0.0021 / 19.3435 / 7.4161 / 0.8220 |
| All kernels | 26.9485 | 27.5837 |
| Between adjacent compute kernels | 0.9988 | 1.0036 |
| Last argmax end to DtoH start | 0.0591 | 0.0722 |
| 8-byte DtoH activity | 0.0017 | 0.0017 |
| Previous DtoH end to embedding start | 0.0400 | 0.0498 |
| Wall minus kernel sum | **1.0996** | **1.1272** |

The sum of activity durations and gaps gives 28.0481 / 28.7110 ms. The profiler changes timing. Subtracting these device durations from a different run's 28.8 ms would overstate the gap. The original 7.557 / 8.124 ms full-block numbers likewise include a host stream synchronization after each layer. The same instrumentation in this trace gave 7.437 / 7.967 ms. For normal greedy dispatch, assigning the preceding inter-kernel interval to each kernel gives about **7.12 / 7.73 ms** wall span across the 16 blocks. Shared machine, single samples per mode, no clock locking. The V100 memory counter varied during other model loads, so it was excluded from the analysis.

**Host submission versus GPU dispatch.** A second capital run captured both GPU and driver activity (`--print-gpu-trace --print-api-trace`, 35.514 tok/s). Joining `cuLaunchKernel` with its GPU kernel by correlation ID gives 32,860 adjacent-kernel boundaries over 31 steps. At **32,829 boundaries (99.91%)** the next launch API had already returned before the preceding kernel finished. Those boundaries accounted for **0.9672 ms/token** of the 0.9772 ms inter-kernel gap. At 13 boundaries the call straddled the preceding completion (0.0026 ms/token of gaps), and at 18 it began later (0.0074 ms/token of gaps). Median time from launch API return to GPU execution was **10.66 ms**. The host normally had a deep queue. At most **~0.010 ms/token** of internal gaps coincided with a launch still outstanding or unissued by this criterion. Device dispatch and inter-kernel scheduling can still improve under a graph. This distinction rules out treating a millisecond of observed gaps as a millisecond of CPU starvation. Raw correlation data are in `%TEMP%\attn27-api.csv`.

## What blk.3 actually does

The table follows `HybridModel::step` in launch order. The first timing column measures blk.3 alone on the capital prompt. The next two columns average all 16 blocks. The last column assigns the interval since the preceding kernel ended, averaged across all full blocks on the capital prompt. Units are microseconds.

| GPU operation | blk.3 capital | Full mean, capital | Full mean, GPU | Preceding gap |
|---|---:|---:|---:|---:|
| Input RMSNorm, 1 × 5120 | 24.65 | 24.69 | 24.77 | 0.93 |
| Q and gate GEMV, 12288 × 5120 | 49.72 | 49.97 | 50.05 | 0.93 |
| K GEMV, 1024 × 5120 | 13.04 | 13.23 | 13.26 | 0.92 |
| V GEMV, 1024 × 5120 | 12.60 | 12.63 | 12.66 | 0.92 |
| Gather 24 Q rows, leave gate in original buffer | 2.14 | 2.02 | 2.02 | 0.93 |
| Q RMSNorm, 24 × 256 | 2.28 | 2.25 | 2.25 | 0.97 |
| K RMSNorm, 4 × 256 | 2.08 | 2.03 | 2.03 | 0.95 |
| Partial RoPE, Q | 2.75 | 2.75 | 2.76 | 0.97 |
| Partial RoPE, K | 2.42 | 2.42 | 2.43 | 0.88 |
| Append K to head-major cache | 1.73 | 1.73 | 1.74 | 0.92 |
| Append V to head-major cache | 1.73 | 1.73 | 1.75 | 0.90 |
| GQA, KV head 0 | 16.19 | 16.23 | 25.63 | 0.92 |
| GQA, KV head 1 | 16.20 | 16.19 | 25.58 | 0.94 |
| GQA, KV head 2 | 16.17 | 16.18 | 25.58 | 0.94 |
| GQA, KV head 3 | 16.13 | 16.20 | 25.58 | 0.94 |
| Multiply by sigmoid of interleaved gate | 2.07 | 2.06 | 2.07 | 0.93 |
| Output GEMV, 5120 × 6144 | 25.15 | 25.14 | 25.15 | 1.00 |
| Attention residual + post-attention RMSNorm | 31.85 | 31.92 | 32.01 | 0.92 |
| Paired gate/up GEMV + SwiGLU, I=17408 | 117.12 | 117.42 | 117.49 | 0.92 |
| Down GEMV, 5120 × 17408 | 65.54 | 66.20 | 66.18 | 0.92 |
| MLP residual add | 2.48 | 2.49 | 2.50 | 0.94 |
| **Kernel sum per full block** | **424.02** | **425.48** | **463.50** | **≈19.5** |

Every operation in the table is one eager kernel. `layer.rs::gem` picks the N16 path for K/V, output and down and the eight-warp path for Q. Gate/up uses the paired kernel. For the partial RoPE launches, the CPU computes the sine/cosine table byte offset `pos*32*4`. Each head rotates 32 split-half pairs and leaves 192 dimensions alone. KV append starts at `pos*256*4` bytes and strides by `capacity*256` floats between heads. The four calls to `gqa_decode_attn_f32` each use 6 one-warp CTAs, one per query head, one KV head, live prefix `pos+1` and scale 0.0625. Each warp scans its prefix. This explains the observed length dependence and low grid parallelism. The longer prompt adds 0.601 ms/token of attention-kernel time, accounting for nearly the entire 0.608 ms increase in full-block kernel time.

CPU work consists of token/position validation, embedding slab and row selection, layer and head loops, pointer/shape arithmetic, context guards and eager driver calls. No layer-local PCIe copy, CPU attention calculation, allocation or synchronization occurs in ordinary greedy decode. Gating, layout changes and cache writes all use the compute stream. After the head, one stream sync and one synchronous two-u32 copy return the winner record. The CPU checks its ID, updates history and selects the next embedding. Request setup separately zeroes 48 GDN states with HtoD and synchronizes before TTFT. Generation also synchronizes once at decode exit.

**Launch count verified against every traced greedy step.** One embedding copy + 48 × 15 GDN kernels + 16 × 21 full kernels + 4 head kernels = **1,061**. GDN uses input norm, four projections, conv, Q/K norm, recurrence, output norm, SiLU gate, output projection, fused residual/norm, paired gate/up, down and add. The head uses final RMSNorm, vocabulary GEMV and two argmax reductions. The headless prompt steps skip those four kernels and the ID readback.

## Ranked changes and expected benefit

1. **Change D=256 attention dispatch and pack Q/K/V together.** Current `hybrid.rs` never calls `SplitKvD256Runner`. In a separate resident-operand V100 microbenchmark, its native two-stage implementation took **10.30 µs at S=6 (2 splits), 13.25 µs at S=21 (4), 13.89 µs at S=35 (8), and 15.94 µs at S=58 (8)**. At S=21, splits 1/2/4/8/16 took 18.56/14.02/13.25/13.38/15.87 µs. At S=35 the run used one fewer cached token than the final capital step. Current four-call attention averaged 64.80 / 102.36 µs per full block. Substitution at representative lengths projects **~0.8 / ~1.4 ms per token** savings. The current runner fixes sequence length at construction and derives head pitch from it. Integration needs independent capacity pitch and live length, reusable workspace/modules, and device length for graph replay. Repacking growing KV or constructing a runner per step would change these economics. The recorded S=4096, 32-split result is 131.07 µs and should be compared at that length separately.
   
   In a second microbenchmark using the current GEMV dispatch, N=12288, N=1024 and N=14336 (all K=5120) took 51.20, 10.75 and 55.74 µs. Separate vs packed arithmetic gives **~0.27 ms/token**; against the production 75.83 µs sum the estimate is **~0.32 ms/token**, before layout overhead. Preserve the 512-element Q/gate interleave and produce contiguous K and V rows. Repack physical QPN tiles, codes and scale metadata at load, and resize/alias scratch for 14336 outputs. Both changes together remove 64 launches and project **~1.1 ms on capital (~1.04×)** and **~1.7 ms on GPU (~1.06×)**. These are isolated-kernel estimates. The split microbench used contiguous, zero-filled, repeatedly reused inputs. Both probes used eight warmups and median of 31 CUDA-event windows of 16 repetitions. Real model integration and parity remain unmeasured.

2. **Batch verification before deploying a speculative drafter.** On the same live trace, greedy/adaptive were 35.653/29.082 tok/s on capital, with equal output IDs and 9/15 accepted. The original untraced 34.706/28.192 represents an 18.77% throughput drop and a 23.1% increase in time per output. Of 31 emitted decode tokens, 17 used ordinary steps. Five proposal rounds had widths 1, 2, 4, 4, 4. They ran 20 serial target steps for 14 outputs (9 accepted + 5 bonus). Thus 37 full, head-bearing target passes replaced 31, with a sync and readback for every pass. The six excess passes alone predict ~168 ms extra at the traced greedy rate. The actual difference was ~196 ms across the 31 outputs. Additional GPU work comprised **384 snapshot/restore copies (5.190 ms), 2,880 tape-copy kernels (5.015 ms), and 1,296 replay kernels (12.458 ms)** over the request. Snapshots/restores copy 156,893,184 device bytes apiece, with five saves and three restores. Replay advances 48 GDN layers for 1, 4 and 4 inputs, using conv, Q/K norm and recurrence. Existing KV rows for the valid prefix survive. The remaining difference includes launch intervals, sequence lengths and clock variation. With no proposals on the GPU prompt, the trace returned 34.830/34.843 tok/s. CPU n-gram lookup cannot explain the capital result.
   
   For the **same proposal history**, with greedy cost G and mean all-in batched verification-round time B, projected speedup is **31G/(17G+5B)**. B=G yields 1.41×; B=1.5G yields 1.27×; B=2G yields 1.15×. Break-even B=2.8G. The ordinary model’s `verify_batch.rs` exposes QPN HMMA.884 and activation-to-half conversion. The hybrid implementation must handle its paired gate/up layout, gated full attention, causal per-token positions and masks, recurrent time ordering across M=K+1, and committing only the accepted recurrent/conv state. Batch the vocabulary head and copy winner IDs once per round. Preserve the greedy-ID contract when half conversions or reduction order change near-tied logits.
   
   For **native MTP** the loader validates one NextN layer but only uploads blocks 0–63. Direct inspection with `voltasass_gguf::reader::Gguf::open` found the following **15 tensors in blk.64** (dimensions in GGUF input-first order). The head must carry the relevant trunk hidden state, look up the token embedding, apply the two input norms, combine via the EH projection, execute the extra attention/MLP block and use the shared-head norm and vocabulary projection. Keep its KV and accepted-prefix position consistent. Loading and model-specific numerical parity are prerequisites.

   | blk.64 tensor suffixes | Dimensions | Source type |
   |---|---|---|
   | attn_q.weight / attn_k.weight / attn_output.weight | [5120,12288] / [5120,1024] / [6144,5120] | IQ4_XS |
   | attn_v.weight | [5120,1024] | Q5_K |
   | attn_q_norm.weight / attn_k_norm.weight | [256] each | F32 |
   | attn_norm.weight / post_attention_norm.weight | [5120] each | F32 |
   | ffn_gate.weight / ffn_up.weight / ffn_down.weight | [5120,17408] / [5120,17408] / [17408,5120] | IQ4_XS |
   | nextn.eh_proj.weight | [10240,5120] | IQ4_XS |
   | nextn.enorm.weight / nextn.hnorm.weight / nextn.shared_head_norm.weight | [5120] each | F32 |

   For a K=4 MTP round with independent conditional acceptance p, expected emissions are 1+p+p²+p³+p⁴. As an illustrative sensitivity calculation, borrowing **p=0.60** gives 2.306 emissions. At B=1.5G and **1.4 ms per draft** (proxy using ~0.45 ms for one full block plus ~0.82 ms for shared vocabulary output and an allowance for fusion/projection), speedup is **~1.36×** at G=28.05 ms. That acceptance was measured for n-grams, not MTP. Neither MTP cost nor B is an end-to-end 27B measurement. Low acceptance or expensive batched projections can reverse the gain.

3. **Capture one hybrid greedy graph.** The GGUF CLI currently rejects `--graph`. Capture stable buffers for all 64 layers, LM head and argmax. Make the token ID, position, rotary-table selection, KV append row and active attention length device-resident. Embeddings currently live in separately allocated 1024-row slabs, so supply a device pointer table or a contiguous allocation. Preserve device-position reset/advance semantics, and stage output IDs for the requested host delivery cadence. The current 1,061 launches become one graph submission per token; the graph still executes its kernel nodes. If every observed inter-kernel gap vanished, the traced capital ceiling for that change alone is **28.048/(28.048−0.999)=1.037×**. Eliminating *all* non-kernel time would cap throughput at **37.11 tok/s (1.041×)**. Some GPU scheduling intervals survive graph replay and a host-delivered ID still costs time. Only an eager-versus-captured run with identical kernels, output policy, clocks and input can attribute the actual graph benefit. Avoid adding this full bound to the fusion estimates, which already remove launch boundaries.

4. **Target the largest remaining full-layer kernels.** Paired gate/up plus down account for 43% of full-block kernel time on capital. The two 5120-wide single-row norms consume 56.61 µs/layer (~0.91 ms/token). A specialized reduction is a stronger candidate than optimizing all Q/K norms, both RoPEs and both cache appends combined (12.90 µs/layer). Quantify actual savings against the ledger after each change.

## Reproduction and source locations

From the repository root in PowerShell, build into the assigned private target. Run the example once without profiling and once with GPU activities. Limit device visibility to the V100 UUID because this host also exposes an Ampere display adapter to nvprof.

```powershell
$env:CARGO_TARGET_DIR = 'D:\SASS\target-audit-attn'
cargo build --release -p voltasass-engine --example bench_hybrid
$env:CUDA_VISIBLE_DEVICES = (nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader).Trim()
$env:PATH = "$env:CUDA_PATH\extras\CUPTI\lib64;$env:PATH"
$bench = '.\target-audit-attn\release\examples\bench_hybrid.exe'
$model = 'models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf'
& $bench $model
nvprof --csv --print-gpu-trace --normalized-time-unit us --log-file "$env:TEMP\attn27-bench.csv" $bench $model
```

The activity CSV for this run is `%TEMP%\attn27-bench.csv`. Count successive 8-byte DtoH completions: in zero-based order the capital greedy intervals start after completion 0 and end at 31; GPU-prompt greedy intervals start after completion 102 and end at 149. Each such interval contains 1,061 kernels and one DtoH. After embedding, parse three 15-kernel GDN blocks followed by one 21-kernel full block, repeated 16 times, then four head kernels. Kernel time is the sum of Duration, and each internal gap is next.Start minus (previous.Start + previous.Duration). The profiler warned about limited host API timer resolution; device activity durations and `Instant` wall timing provide the ledger above.

Source anchors: [decode, state and verification loop](../crates/voltasass-engine/src/hybrid.rs), [GEMV selection, norm, embedding and argmax](../crates/voltasass-engine/src/layer.rs), [GGUF mapping](../crates/voltasass-engine/src/gguf_loader.rs), [runner ABI](../crates/voltasass-kernels-attn/src/splitkv.rs), [batched verifier](../crates/voltasass-engine/src/verify_batch.rs), [prior 27B measurements](../crates/voltasass-engine/Qwen38-27B-V100-results.md), [long-context kernel evidence](../crates/voltasass-kernels-attn/V100-results.md).

