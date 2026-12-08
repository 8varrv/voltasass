# Qwen3.8-27B GDN decode on Tesla V100-PCIE-32GB

The 48 GDN blocks occupied **20.716 ms per generated token** in the real-model trace. Kernels ran for **19.882 ms** and the intervals between kernels accounted for **0.834 ms**. The paired gate/up and down projections consumed **9.033 ms of GPU time**, the four mixer input projections **4.811 ms**, the two 5120-wide normalization kernels **2.680 ms**, and the recurrent state kernel **0.964 ms**. All 720 GDN launches ran on one stream. No host transfer or synchronization occurred inside a greedy GDN block.

The largest individually measured opportunity was combining the four mixer input projections. Its block-0 wall-time improvement scales to **1.931 ms/token** for 48 blocks, with a small change in FP32 results. The 5120-wide norm specialization preserved the sampled block outputs bit for bit and scales to **1.093 ms/token**. These are isolated A/B results. The original full-model executable produced the baseline timings below.

## Full-model timing

December 7, 2026. Release build of the local engine, CUDA 12.6 nvprof 12.6.80, driver 561.17, V100 TCC, FP32 activations/state, resident QPN-G128 projections, greedy decoding. Prompt `Hello`, 16 output IDs, 15 decode iterations after the first token. The application recorded **34.776 tok/s**. Consecutive end-of-token DtoH completions independently gave **28.7564 ms/token**. GPU activity from another audit process was observed during model loading, so exclusivity across this capture cannot be certified.

Each row averages 720 samples (15 tokens × 48 blocks). The last column independently selects block 0 across the 15 tokens. GPU is kernel duration. Gap runs from the preceding kernel's finish to this kernel's start, including the boundary into a GDN block. Elapsed is completion-to-completion wall time on the GPU timeline. Host is the CPU interval from entering the context push through returning from the matching pop; it overlaps queued GPU work. Grid and block are CUDA x dimensions; y and z are 1.

| Operation in launch order | Grid × block | GPU µs | Gap µs | Elapsed µs | Host µs | 48× GPU ms | 48× elapsed ms | Blk.0 GPU µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| attn_norm | 1 × 128 | 24.264 | 1.537 | 25.802 | 7.238 | 1.165 | 1.238 | 24.178 |
| attn_qkv | 320 × 256 | 41.817 | 1.317 | 43.134 | 6.809 | 2.007 | 2.070 | 42.108 |
| attn_gate | 384 × 128 | 34.422 | 1.181 | 35.603 | 6.657 | 1.652 | 1.709 | 34.602 |
| ssm_alpha | 4 × 128 | 12.145 | 1.027 | 13.172 | 6.946 | 0.583 | 0.632 | 12.463 |
| ssm_beta | 4 × 128 | 11.848 | 1.257 | 13.105 | 8.835 | 0.569 | 0.629 | 12.132 |
| conv4 + SiLU | 80 × 128 | 5.596 | 1.434 | 7.029 | 6.838 | 0.269 | 0.337 | 6.231 |
| Q/K L2 normalization | 32 × 128 | 4.062 | 1.225 | 5.286 | 6.580 | 0.195 | 0.254 | 4.211 |
| state recurrence | 6144 × 32 | 20.081 | 0.924 | 21.005 | 7.099 | 0.964 | 1.008 | 20.004 |
| per-head RMSNorm | 48 × 128 | 4.347 | 0.948 | 5.295 | 7.282 | 0.209 | 0.254 | 4.808 |
| SiLU gate | 48 × 128 | 3.719 | 1.009 | 4.728 | 6.586 | 0.179 | 0.227 | 4.388 |
| ssm_out | 320 × 128 | 27.640 | 0.967 | 28.607 | 7.975 | 1.327 | 1.373 | 27.762 |
| residual + post_attn_norm | 1 × 128 | 31.573 | 0.945 | 32.518 | 6.964 | 1.516 | 1.561 | 31.498 |
| paired gate/up + SwiGLU | 1088 × 256 | 121.743 | 0.885 | 122.628 | 6.776 | 5.844 | 5.886 | 121.114 |
| ffn_down | 320 × 128 | 66.437 | 1.631 | 68.067 | 6.610 | 3.189 | 3.267 | 65.412 |
| residual add | 40 × 128 | 4.524 | 1.089 | 5.613 | 7.767 | 0.217 | 0.269 | 3.740 |
| **Total** | **15 launches** | **414.218** | **17.375** | **431.593** | **106.960** | **19.882** | **20.716** | |

**Reconciliation.** The supplied 20.980 ms corresponds to 437.083 µs/block. The measured difference is **0.264 ms/token (1.26%)**, or 5.490 µs/block. Individual token GDN totals spanned 19.430–25.030 ms, with a median of 19.978 ms. The in-tree profile mode starts a host timer before each block and synchronizes its stream after the final add. The first block may include outstanding embedding work. Ordinary greedy decode queues across block boundaries. This difference in timing boundaries and the observed run variation preclude assigning the 0.264 ms to a specific operation. The other 16 layers, embedding, head and token-boundary work together account for the other 8.040 ms of the 28.756 ms traced interval.

## What runs on the host and device

- At step entry the CPU checks ID and position, computes the embedding row address and launches a device copy. Each GDN block iterates resident weight/cache handles, selects the GDN branch, takes buffer pointers, computes launch arguments and grids, selects GEMV variants, issues kernels, and checks driver return codes. Each launch passes through `cuCtxPushCurrent`, `cuLaunchKernel`, and `cuCtxPopCurrent`. The trace confirms **720 of each call/token** for these blocks. The projection shape selects the 256-thread N32 kernel for QKV, and the 128-thread N16 kernel for gate, alpha, beta, output and down. The paired gate/up uses one N32 kernel for all 34,816 rows with an in-kernel SwiGLU.
- The four mixer projections are distinct launches. Each 48-row projection dispatches four CTAs on an 80-SM V100. Conv4 updates three FP32 history planes and applies SiLU in place. A separate kernel normalizes the 16 Q and 16 K heads. Recurrence uses one warp per value row, maps value head to K head modulo 16, computes the decay and update gates, and keeps four state elements per lane in registers between read and write. It computes the output dot product before lane 0 stores the result. Then two launches apply per-head RMSNorm and the SiLU gate. The first residual is already fused into post-attention normalization. Only the last residual add launches separately.
- Total measured host-wrapper time was **5.134 ms/token**, including **4.487 ms/token inside cuLaunchKernel**. For 10,786 of 10,800 launches the call had already returned before the preceding GPU kernel finished. Only 12 calls began after the previous kernel finished. The observable interval before entry on these late calls totaled **0.00169 ms/token**. The 0.834 ms of inter-kernel gaps also includes GPU dispatch/stream transitions. Adding the host-wrapper time to GPU duration would count overlapped work twice.
- Greedy GDN block traffic across PCIe is **0 B HtoD, 0 B DtoH**, with zero copy APIs, allocations or waits in its loop. At the token head, final norm, vocabulary GEMV and two argmax reductions precede one stream wait and one **8-byte DtoH** (two u32 fields). There is also a trailing stream wait at the end of generation. At request setup, 48 separate zero-state HtoD copies transfer **156,893,184 B** and a context sync precedes the prompt. The CPU reference in `gdn.rs` is distinct from the executing GPU path. GGUF dequantization/repacking occurs at load time.
- With per-layer profiling enabled, each GDN adds one stream sync and host timer accounting, i.e. 48 extra waits here and 16 more for full-attention layers. Speculative verification with a record adds three device copy kernels per GDN block (QKV, alpha, beta; 41,344 bytes of payload). Speculative snapshots and rollback/replay are separate paths. This run recorded zero proposals and zero rollbacks.

Source locations: [step, copy and synchronization sites](../crates/voltasass-engine/src/hybrid.rs), [native GDN kernels](../crates/voltasass-engine/src/hybrid_ops.rs), [GEMV dispatch and launch wrappers](../crates/voltasass-engine/src/layer.rs), [CUDA context guards and copies](../crates/voltasass-runtime/src/driver.rs), [CPU reference](../crates/voltasass-engine/src/gdn.rs).

## Bytes per block and token

The table accounts for packed weight payload and logical buffer accesses. Each GEMV counts its full allocated packed matrix, one logical input vector and one output vector. Shared weight/activation vectors count once per kernel irrespective of CTA or warp reuse. The 5120-wide norm rows include their second global read. State and history count both directions. This convention describes working data and data dependencies; instruction-level requests, cache sector traffic and DRAM transactions have different totals. An isolated block-0 collection of `dram_read_bytes,dram_write_bytes` returned **ERR_NVGPUCTRPERM** on this machine, so physical HBM read/write totals are unavailable.

| Operation | Weight / scale B | State R+W B | History R+W B | Activations B |
|---|---:|---:|---:|---:|
| attn_norm | 20,480 | 0 | 0 | 61,440 |
| attn_qkv | 27,033,600 | 0 | 0 | 61,440 |
| attn_gate | 16,220,160 | 0 | 0 | 45,056 |
| ssm_alpha | 168,960 | 0 | 0 | 20,672 |
| ssm_beta | 168,960 | 0 | 0 | 20,672 |
| conv4 + SiLU | 163,840 | 0 | 245,760 | 81,920 |
| Q/K L2 normalization | 512 | 0 | 0 | 32,768 |
| state recurrence | 384 | 6,291,456 | 0 | 65,920 |
| per-head RMSNorm | 512 | 0 | 0 | 49,152 |
| SiLU gate | 0 | 0 | 0 | 73,728 |
| ssm_out | 16,220,160 | 0 | 0 | 45,056 |
| residual + post_attn_norm | 20,480 | 0 | 0 | 102,400 |
| paired gate/up + SwiGLU | 91,914,240 | 0 | 0 | 90,112 |
| ffn_down | 45,957,120 | 0 | 0 | 90,112 |
| residual add | 0 | 0 | 0 | 61,440 |
| **Per block** | **197,889,408** | **6,291,456** | **245,760** | **901,888** |
| **48 blocks** | **9,498,691,584** | **301,989,888** | **11,796,480** | **43,290,624** |

The combined logical total is **205,328,512 B/block and 9,855,768,576 B/token**. Of the weight column, seven packed projections occupy 197,683,200 B/block. The loader uses 64 bytes of codes plus a 2-byte scale per 128 coefficients, and rounds rows up to 32. Alpha and beta therefore each occupy 168,960 B, including 16 padded rows. Predication can skip accesses to padding. The Q/K norm uses a shared 512-byte scale vector. Repeated warp reads of Q/K and scalar gates are included only once as distinct input values in the recurrence row. The FP32 state itself occupies 3,145,728 B and the three history planes occupy 122,880 B/block. [Tensor geometry and packing](../crates/voltasass-engine/src/gguf_loader.rs)

## Ranked changes with measured A/B deltas

To measure a change without modifying production, a scratch executable loaded the actual tensors for block 0's projections, norms and mixer parameters (including the separately stored gate and up weights). It ran the same launch sequence on a fixed synthetic input, including the same device embedding copy to reset the input on each pass. Measurements cover 100 consecutive block executions per case, synchronized at the batch boundary. Nine paired rounds after one warm-up round rotated/reversed the order. Each case began with the same zero state and an explicit context sync. The table uses median batch wall time per execution and the median of within-round differences multiplied by 48. Ranges are observed paired minima and maxima. Timings include the common input reset; graph replay captures it too.

| Change vs ordinary block 0 | Block wall µs | 48× wall saving ms/token | Paired range ms/token | Output evidence |
|---|---:|---:|---:|---|
| Fuse QKV, gate, alpha and beta in one N32 GEMV | 396.752 | **1.931** | 1.851–2.121 | Max block-output absolute difference 7.63e−6 |
| Replay the baseline block through one CUDA Graph | 412.124 | **1.276** | 1.165–1.551 | Captures the original kernel sequence and addresses |
| Specialize both H=5120 RMSNorm kernels | 415.336 | **1.093** | 0.864–1.242 | Sampled block outputs bitwise identical |
| Combine projection fusion and the two norm specializations | 375.039 | **2.991** | 2.913–3.088 | Max block-output absolute difference 7.63e−6 |
| Unmodified launch sequence | 437.878 | reference | | Repeated baseline bitwise identical |

1. **Projection fusion.** Repack the existing code tiles together and the scale tiles together at load time. Write one contiguous FP32 output with row offsets 0, 10,240, 16,384 and 16,448, retaining the padded rows. Conv4, recurrence and the SiLU gate can consume offsets directly. In the standalone projection comparison, 2,661 of 16,480 logical outputs differed in bits, maximum absolute difference 2.38e−7. Against an eight-step block-0 baseline, 4,589 of 5,120 final components differed in bits. The original gate/alpha/beta path uses a different split-K reduction geometry. Greedy-ID equivalence on the full model remains unverified.
2. **Graph replay.** The measured 1.276 ms is a projection from one captured block (and input reset). A 64-layer graph has different boundaries, includes 16 full-attention blocks and a dynamic position, and must handle token inputs and head readback. Its exact end-to-end saving remains unmeasured. The block replay timing and the 0.834 ms full-model inter-kernel gap were measured in different execution schedules; one cannot subtract them to infer CPU stalls. The GGUF CLI currently rejects `--graph`.
3. **H=5120 RMSNorm.** Both H-wide kernels branch to a scalar two-pass implementation because the vectorized path stops at H=4096. Each uses just one 128-thread CTA and walks 40 elements per thread per pass. The prototype unrolls the 40-element loop, keeps intermediate values in registers and preserves the original warp and block reduction order, including residual-output aliasing. Both standalone norm kernels and all 5,120 block outputs after eight input steps matched the sampled baseline bit for bit. [Existing normalization fast path and fallback](../crates/voltasass-kernels-ops/src/lib.rs)
4. **FFN and recurrence.** The FFN pair is the largest cost in absolute time. The packed payloads achieved effective rates of **755 GB/s** for gate/up and **692 GB/s** for down. Relative to the supplied **821.77 GB/s** read calibration, streaming those bytes once leaves only **0.980 ms/token** of combined GPU time above the weight-only ideal. Recurrence achieved **313 GB/s** counting just state read/write. Its 6,291,456 B/block would take 7.656 µs at the same rate, versus 20.081 µs measured. The difference scales to **0.596 ms/token** before allowing for scalar gate math, reductions, other inputs and stores. That read-only calibration is an optimistic reference for a read/write kernel. A recurrence candidate could amortize gate exponentials across multiple value rows of a head. Neither calculation establishes achievable savings.
5. **Smaller fusions and host work.** Per-head RMSNorm plus the following SiLU gate consumed 0.388 ms/token of GPU time and 0.481 ms including leading gaps. Fusion can remove one launch and an intermediate pass; these totals include necessary work. Conv4 already fuses the history update and SiLU. Removing a supposed greedy in-block host synchronization saves **0 ms** on this path.

The combined row is a separately measured case. Exact whole-token improvements for modified executables require a full-model run at the original inference settings. The figures above cover GDN only.

## Reproduction and measurement records

```powershell
$env:CARGO_TARGET_DIR = 'D:/SASS/target-audit-gdn'
cargo build --release -p voltasass-engine --bin voltasass-engine
$env:Path = "$env:CUDA_PATH/extras/CUPTI/lib64;$env:Path"
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
nvprof --csv --normalized-time-unit us --print-gpu-trace --print-api-trace --log-file "$env:TEMP/gdn-audit-prof.csv" ./target-audit-gdn/release/voltasass-engine.exe --gguf models/Qwen3.8-27B-Uncensored-IQ4_XS.gguf --prompt Hello --max-tokens 16 --print-token-ids
```

In the CSV, each `gdn_conv4` marks kernel 6 in a 15-kernel block. Skip the first 48 blocks (prompt); aggregate the following 720 on stream 13. Join each kernel's correlation ID to the driver launch; adjacent driver IDs are its context push and pop. The kernel and host timestamps share a time base; nvprof reported 1,596 driver calls with sub-resolution durations in the entire process, including model load and teardown. The original CSV SHA-256 is `7f9aa0ae1e7544f1bd894f4f29e385cb059094295696bb6037ec7f97f3f410a6`. Local temporary evidence includes the [full GPU/driver trace](C:/Users/gucch/AppData/Local/Temp/gdn-audit-prof.csv), [block A/B records](C:/Users/gucch/AppData/Local/Temp/gdn-op-audit-dec7/block2.txt), [counter-permission result](C:/Users/gucch/AppData/Local/Temp/gdn-op-audit-dec7/bytes.csv) and [scratch implementation](C:/Users/gucch/AppData/Local/Temp/gdn-op-audit-dec7/src/hybrid.rs). No production source changes were made.
