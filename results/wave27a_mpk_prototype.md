# Wave 27A — Persistent FFN + RMSNorm on Tesla V100

**NO-GO for production at 0.6B, 8B and 27B.** The four-kernel production graph was faster at every scale. The persistent kernel passed numerical, replay and guard checks. Four layers in one launch narrowed the deficit at the larger shapes, but the production graph still took about 3% less time.

## One FFN chain per graph

Median CUDA-event times in µs, from 101 clock-qualified paired rounds per shape. Signed savings use `(control − MPK) × layer count / 1000`. Negative values mean additional token latency. These are projections for the FFN change alone.

| Scale | H × I | Control, 4 kernels (µs) | MPK, 1 kernel (µs) | MPK overhead | Layers | Projected savings (ms/token) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| 0.6B | 1024 × 3072 | 23.552 | 29.696 | 26.1% | 28 | −0.172032 | NO-GO |
| 8B | 4096 × 12288 | 109.568 | 115.712 | 5.6% | 36 | −0.221184 | NO-GO |
| 27B | 5120 × 17408 | 184.320 | 192.512 | 4.4% | 64 | −0.524288 | NO-GO |

The driver reported **124 registers/thread, four resident CTAs/SM and 80 SMs** for every MPK image. Each cooperative launch used 320 CTAs of 128 threads, 512 bytes static shared memory per CTA and zero dynamic shared memory. The example checks cooperative-launch support and caps the grid using occupancy queried for the actual function and block size. [CUDA driver execution control](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html)

## Four consecutive FFN chains

All arms used the same four distinct sets of weights, activation additions and normalization parameters. The updated residual fed the following layer. Each graph timed four FFN chains with precomputed attention outputs. The control contained 16 production kernel nodes, the second arm contained four single-layer cooperative nodes, and the third used one unrolled four-layer cooperative node. Each shape retained 101 clock-qualified three-arm rounds.

| Scale | Production graph (µs) | Four single-layer MPKs (µs) | One four-layer MPK (µs) | Four-layer projected savings vs production (ms/token) |
|---|---:|---:|---:|---:|
| 0.6B | 86.016 | 95.232 | 98.304 | −0.086016 |
| 8B | 440.320 | 456.704 | 453.632 | −0.119808 |
| 27B | 730.112 | 753.664 | 751.616 | −0.344064 |

Collapsing four MPK launches saved 3.072 µs at 8B and 2.048 µs at 27B relative to the four-node MPK graph. At 0.6B it added 3.072 µs. These measurements include both persistent scheduling and kernel-shape differences versus production. They do not isolate the cost of an individual barrier.

## Accuracy and replay evidence

Single-layer MPK relative L2 errors against the CPU FP64 chain are shown for every output. The final column is the maximum relative L2 error against the production CUDA chain across those same four outputs.

| Scale | Updated x | norm2 | mid | norm1 | Max vs production |
|---|---:|---:|---:|---:|---:|
| 0.6B | 3.717e−8 | 6.474e−8 | 2.110e−7 | 5.558e−8 | 2.795e−7 |
| 8B | 6.900e−8 | 4.497e−8 | 2.036e−7 | 1.119e−7 | 5.743e−8 |
| 27B | 1.047e−7 | 6.365e−8 | 2.241e−7 | 1.128e−7 | 8.476e−8 |

At four layers, the largest final-output error against FP64 was 2.265e−7, 2.387e−7 and 3.015e−7 respectively. The maximum against production was 3.182e−7 across all six cases. Every measured output was finite and every error was below 5e−4. The FP64 oracle computed projections directly from the original row-major nibble codes and group scales, independently of the K32 packing and kernel indexing.

For each of the six cases, 101 consecutive MPK graph replays produced bitwise-identical outputs. The host restored the in-place residual and poisoned the three output buffers before each correctness replay. All 32-word prefix and suffix guards on all four outputs remained intact. After each replay the host checked all three phase totals against the expected generation and the timeout flag against zero. There were zero timeouts or deadlocks. Each generated image passed `cuobjdump -elf -sass` with empty stderr and no invalid or undecoded instruction words.

## Kernel and measurement details

- The MPK uses static strided tiles and the production K32 N16/W4 instruction streams for both projections. CTA 0 runs each 128-thread RMSNorm. The control uses the production dispatcher, including N32/W8 down at 0.6B, N8/W4 down at 8B and 27B, and the 256-thread vec4 norm at widths 1024 and 5120.
- Writers execute a device-scope fence and CTA barrier. One thread per CTA increments the phase counter with `RED.E.ADD.STRONG.GPU`. Warp zero polls with `LDG.E.STRONG.GPU`. The CTA reconverges and invalidates L1 before consuming the new data. Counters advance once per layer and persist across sequential replays on one stream. Each poll loop has a finite budget and a sticky timeout flag. Warp reconvergence is explicit at tile exits and phase transitions. During development, the FP64 check caught an incorrect final norm before the full-warp join was added.
- The V100-PCIE-32GB ran in TCC with driver 561.17. Each timed graph followed four disjoint GEMV cache-conditioning passes reading at least 16 MiB of weight codes per pass. The host restored the residual outside the event window. After warm-up, the benchmark discarded 12 rounds and rotated arm order. It retained a round only when every arm's NVML readings before conditioning and after the timed event showed 1380 MHz SM clock, throttle mask 0x0 and a 250 W enforced power limit. Qualification uses endpoint telemetry. The limit was read only.
- The experiment covers deterministic synthetic G128 weights at the stated dimensions and the static tile schedule. The four-layer experiment excludes attention. No end-to-end token timings or dynamic-queue measurements enter the verdict.

## Reproduction

The serial release GEMM regression run passed all seven existing tests (three library, two GEMV and two HMMA), with zero failures or ignored tests.

```powershell
cargo run --release -p voltasass-kernels-gemm --example bench_mpk_ffn
$env:RUST_TEST_THREADS = "1"
cargo test --release -p voltasass-kernels-gemm
```

The benchmark, instruction relinker and cooperative driver bindings are isolated under the GEMM examples directory. [Benchmark](../crates/voltasass-kernels-gemm/examples/bench_mpk_ffn.rs) · [MPK SASS builder](../crates/voltasass-kernels-gemm/examples/mpk/code.rs) · [Driver and telemetry](../crates/voltasass-kernels-gemm/examples/mpk/driver.rs)
