# Wave 34 · Qwen4-35B-A3B on V100 PCIe 32 GB

Graph decode reached **157.278 pooled tok/s**, **10.96% above Wave 33's 141.745 tok/s**. A populated-cache decode step issued **825 GPU kernels**, down from 945. The release build reproduced all 32 France IDs and all 48 GPU IDs in each of eager and CUDA Graph mode. [Wave 33 baseline](wave33_qwen4_moe_opt.md) · [Wave 31 reference sequences](wave31_qwen4_35b_a3b_v100.md)

## Unprofiled checkpoint benchmark

| Prompt | Eager tok/s | Graph tok/s | Eager TTFT ms | Graph TTFT ms | Graph executions | Exact IDs per mode |
|---|---:|---:|---:|---:|---:|---:|
| The capital of France is | 153.631 | 157.585 | 31.336 | 36.456 | 32 | 32/32 |
| Explain how a GPU works in one concise sentence: | 153.273 | 157.076 | 67.705 | 67.538 | 48 | 48/48 |
| Pooled decode | **153.415** | **157.278** | | | | **80/80** |

A Wave 33 executable built before the kernel changes also ran with the same V100 visibility setting. It reproduced all IDs and reached 141.923 and 141.409 graph tok/s on France and GPU, respectively, or 141.613 pooled. Wave 34 gained 11.06% against that run.

The timed portions contain 31 and 47 decode intervals. Pooled throughput divides 78 by their combined elapsed time. The final run used capacity 128, the IQ4_XS GGUF, a release build of `bench_qwen4`, and `CUDA_VISIBLE_DEVICES=GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981`. Immediately before the run the V100 reported a 250 W limit and a 1380 MHz SM clock. Model loading took 44.469 s. The CUDA allocation delta was 18,582,994,944 bytes and the host PLE table occupied 11,520,258,048 bytes.

## HC down geometry

| 260 × 8192 geometry | CTAs | Single weight buffer µs | Rotating weight buffers µs | Relative L2 vs FP64 |
|---|---:|---:|---:|---:|
| Wave 33 N8/W4 | 33 | 10.035 | 14.643 | 1.24e-7 |
| **N4/W8** | **65** | **6.533** | **7.450** | **1.09e-7** |
| N2/W8 | 130 | 7.680 | 8.294 | 1.18e-7 |

The single-buffer measurement is the median of 21 CUDA event timings of 50 graph launches. The rotating measurement used 80 independent weight allocations in each graph, rotated the order of the three geometries, and took the median of 30 samples after three warm-up rounds. N4/W8 won both kernel comparisons. Sixty-five CTAs can cover up to 65 of the 80 SMs in the first wave. This is a grid-coverage calculation. The experiment did not collect a hardware occupancy counter.

Each 256-thread CTA partitions the 256 K32 panels among lanes and warps. It decodes the original packed nibbles and FP16 group scales, reduces per-row partials with warp shuffles and shared memory, and scales each dot product by one quarter. The first 256 logical rows receive SiLU. The four injection rows keep the scaled linear result. For the 260-row matrices, the first four physical lanes of the final N32 tile map to the last four logical outputs. The 256-row final projection launches 64 CTAs.

With the final instruction schedule, N2/W8 reached 156.347 graph tok/s on France and 156.219 on GPU, or 156.270 pooled. N4/W8 reached 157.278 pooled. Both builds matched all 80 IDs in both modes.

## CUPTI decode step

| Operation | Wave 33 launches | Wave 34 launches | Wave 33 µs | Wave 34 µs |
|---|---:|---:|---:|---:|
| HC down, including final head | 81 | 81 | 1,118.816 | **541.555** |
| HC injection, MoE reduction and stream normalization | 164 | 84 | 512.395 | **476.689** |
| Router logits and shared gate | 80 | 40 | 270.551 | **189.177** |
| All kernels | **945** | **825** | **6,707.039** | **6,026.219** |
| Embedding start through argmax completion | | | 7,498.339 | **6,752.123** |

Both traces cover the final eager step of `bench_qwen4 <GGUF> --trace-step`, at position 5 with six visible tokens. The Wave 34 HC total comprises 534.515 µs across 80 layer projections and 7.040 µs for the final head. CUPTI timings come from `nvprof --csv --normalized-time-unit us --print-gpu-trace`. The CSV retains the original timestamps and durations in microseconds. [Wave 34 per-launch records](wave34_after_decode_step.csv) · [Wave 33 per-launch records](wave33_after_decode_step.csv)

Each of the 40 attention updates and 40 MoE updates now writes both the residual streams and their normalized values. Each CTA owns a stream and retains its updated values in registers through the RMS reduction. This removes 80 launches and 80 reads of the 32 KiB stream array per headed token. The first MoE update uses the following PLE query weights. PLE then changes the streams before layer 1 attention. Four standalone normalizations remain for initial attention, the PLE key, the PLE convolution input, and attention immediately after PLE.

The trace contains 40 attention update-and-normalize launches (200.059 µs) and 40 MoE reduce-update-and-normalize launches (266.486 µs). The router now launches 257 CTAs. CTA 256 writes the sigmoid of the shared-expert dot product to its own scalar. The 256 router logits and that scalar feed the existing top-k and MoE reduction paths.

## Numerical and binary verification

The loader reads `qwen4exp.rope.freq_base` before allocating model weights. It accepts positive finite FP32 and FP64 bases that produce finite angles throughout the supported context. An absent key selects 10,000,000. The unit test exercises the fallback, both float types at an alternate base, the resulting nonzero-position phase, and invalid metadata.

| Production output | Relative L2 vs FP64 |
|---|---:|
| HC down including four injection logits | 1.09e-7 |
| Router logits | 9.55e-8 |
| Shared sigmoid gate | 4.63e-8 |
| Attention updated H / normalized H | 3.70e-8 / 8.02e-8 |
| MoE updated H / normalized H | 5.99e-8 / 7.32e-8 |

These comparisons use deterministic inputs and independent FP64 arithmetic on the host. The HC reference uses the dequantized packed weights. The tolerance was 5e-4. The full-checkpoint comparison checks greedy IDs for the two prompts.

`cuobjdump --dump-elf --dump-sass` decoded both HC geometries, both fused updates, and the fused router as SM70 images. Each disassembly contained vector loads, global stores, a reduction barrier, and EXIT. All kernels use the pure-Rust SASS emitter. The serial release filters passed **12 Qwen4 tests and 5 MoE tests**, including the metadata and SM70 disassembly checks.

```powershell
$env:CUDA_VISIBLE_DEVICES="GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981"
$env:CARGO_TARGET_DIR=Join-Path $PWD target-w34
$env:Path="$env:CUDA_PATH\extras\CUPTI\lib64;$env:Path"
cargo build --release --target-dir target-w34 -p voltasass-engine --example bench_qwen4
./target-w34/release/examples/bench_qwen4.exe models/Qwen4-35B-A3B-IQ4_XS.gguf
nvprof --csv --normalized-time-unit us --print-gpu-trace --log-file target-w34/trace.csv ./target-w34/release/examples/bench_qwen4.exe models/Qwen4-35B-A3B-IQ4_XS.gguf --trace-step
cargo test --release --target-dir target-w34 -p voltasass-engine qwen4 -- --test-threads=1
cargo test --release --target-dir target-w34 -p voltasass-kernels-gemm moe -- --test-threads=1
```
