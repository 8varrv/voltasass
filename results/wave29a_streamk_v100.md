# Wave 29A · Stream-K on Tesla V100-PCIE-32GB

**NO-GO for all four shapes.** Production won all eight grid-size comparisons under both timing methods. At the faster striped grid size for each shape, the eight-launch graph projects the following **added** latency per token.

| Shape (N × K) | Best striped P | Production µs | Striped µs | Repetitions/token | Added ms/token | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 27B paired SwiGLU (34816 × 5120) | 400 | 109.184 | 115.968 | 64 | 0.434176 | NO-GO |
| 27B GDN input (16480 × 5120) | 400 | 55.680 | 59.520 | 48 | 0.184320 | NO-GO |
| 27B QKV (14336 × 5120) | 320 | 48.640 | 52.992 | 16 | 0.069632 | NO-GO |
| 8B paired SwiGLU (24576 × 4096) | 400 | 63.616 | 68.864 | 36 | 0.188928 | NO-GO |

## Device measurements

Tesla V100-PCIE-32GB, 80 SMs, driver 561.17. Each median uses 63 retained rounds after warmup. Each round cycles the first variant among production, P=320 and P=400. The entire round qualifies only when all three measurements have a 1380 MHz SM clock, zero active throttle reasons and a 250 W enforced power limit at both sampling points. The limit was read through NVML. The clock qualification is sampled at the endpoints.

Four disjoint GEMV launches stream at least 16 MiB of weight codes each before every timed graph. CUDA events bracket either one graph node or a graph of eight consecutive GEMV nodes; the latter duration is divided by eight. The multi-launch timing amortizes graph overhead and permits cache reuse within the batch. Effective GB/s counts packed weights and scales, one activation vector and one output vector per GEMV. These are logical bytes. Positive savings would favor Stream-K. The token estimates multiply the median difference by the specified repetition count.

| Shape | Graph nodes | Variant / P | µs per launch | GB/s | Production − variant µs | Projected savings ms/token |
|---|---:|---|---:|---:|---:|---:|
| 27B paired SwiGLU | 1 | Production | 115.712006 | 795.115 | 0.000000 | 0.000000 |
| 27B paired SwiGLU | 1 | 320 | 123.903999 | 742.545 | -8.191994 | -0.524288 |
| 27B paired SwiGLU | 1 | 400 | 122.879997 | 748.733 | -7.167992 | -0.458751 |
| 27B paired SwiGLU | 8 | Production | 109.183998 | 842.654 | 0.000000 | 0.000000 |
| 27B paired SwiGLU | 8 | 320 | 116.608002 | 789.005 | -7.424004 | -0.475136 |
| 27B paired SwiGLU | 8 | 400 | 115.967995 | 793.360 | -6.783997 | -0.434176 |
| 27B GDN input | 1 | Production | 63.487999 | 686.643 | 0.000000 | 0.000000 |
| 27B GDN input | 1 | 320 | 67.584000 | 645.028 | -4.096001 | -0.196608 |
| 27B GDN input | 1 | 400 | 66.559998 | 654.952 | -3.071999 | -0.147456 |
| 27B GDN input | 8 | Production | 55.680000 | 782.931 | 0.000000 | 0.000000 |
| 27B GDN input | 8 | 320 | 59.776001 | 729.283 | -4.096001 | -0.196608 |
| 27B GDN input | 8 | 400 | 59.520000 | 732.419 | -3.840000 | -0.184320 |
| 27B QKV | 1 | Production | 56.320000 | 673.382 | 0.000000 | 0.000000 |
| 27B QKV | 1 | 320 | 60.416000 | 627.729 | -4.096001 | -0.065536 |
| 27B QKV | 1 | 400 | 74.752007 | 507.342 | -18.432007 | -0.294912 |
| 27B QKV | 8 | Production | 48.640003 | 779.705 | 0.000000 | 0.000000 |
| 27B QKV | 8 | 320 | 52.992001 | 715.671 | -4.351997 | -0.069632 |
| 27B QKV | 8 | 400 | 68.351997 | 554.846 | -19.711994 | -0.315392 |
| 8B paired SwiGLU | 1 | Production | 70.655998 | 735.536 | 0.000000 | 0.000000 |
| 8B paired SwiGLU | 1 | 320 | 76.800003 | 676.693 | -6.144005 | -0.221184 |
| 8B paired SwiGLU | 1 | 400 | 76.800003 | 676.693 | -6.144005 | -0.221184 |
| 8B paired SwiGLU | 8 | Production | 63.616001 | 816.934 | 0.000000 | 0.000000 |
| 8B paired SwiGLU | 8 | 320 | 69.760002 | 744.983 | -6.144001 | -0.221184 |
| 8B paired SwiGLU | 8 | 400 | 68.864006 | 754.677 | -5.248005 | -0.188928 |

## Partition and residency

A work unit contains two G128 groups. CTA i receives the half-open interval between consecutive floor divisions of total work by grid size. One 32-byte descriptor per CTA gives its endpoint tiles, bounds and compact scratch tags (10,240 or 12,800 descriptor bytes per grid). Each split tile uses two 16-float partials and one counter. The exact splits exceed the proposed 25 KB scratch estimate on every shape. The direct paths range from 58.93% to 88.24% of tiles.

| Shape | P | Tiles | Split tiles | Direct tiles | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| 27B paired SwiGLU | 320 | 2176 | 256 | 88.24% | 33792 |
| 27B paired SwiGLU | 400 | 2176 | 368 | 83.09% | 48576 |
| 27B GDN input | 320 | 1030 | 300 | 70.87% | 39600 |
| 27B GDN input | 400 | 1030 | 380 | 63.11% | 50160 |
| 27B QKV | 320 | 896 | 256 | 71.43% | 33792 |
| 27B QKV | 400 | 896 | 368 | 58.93% | 48576 |
| 8B paired SwiGLU | 320 | 1536 | 256 | 83.33% | 33792 |
| 8B paired SwiGLU | 400 | 1536 | 368 | 76.04% | 48576 |

Production and striped cubins used **94 registers and 5 active CTAs/SM** on both paired projections and GDN input. QKV used **102 registers and 4 active CTAs/SM** for both kernels. CUDA driver occupancy queries used 128 threads and zero dynamic shared memory. QKV P=400 exceeds the 320-CTA simultaneous residency limit by 80 CTAs and shows the largest regression. The experiment does not isolate the individual costs of descriptor reads, per-tile setup, warp reconvergence and split reduction.

## Accuracy and synchronization

For every shape the relinker verified all **384 instructions** from the production group-loop target through its backward branch byte-for-byte, including their scheduling controls. The prototype uses the production FP32 per-group arithmetic and applies paired SwiGLU after both halves are available. All production and candidate cubins passed `cuobjdump -elf -sass` without diagnostics. Each arriving half publishes 16 partials with strong GPU stores and a GPU fence. After warp synchronization, one lane increments the slot counter. The first arrival continues; the second broadcasts its returned count, acquires visibility, reads the peer partial and adds lower K then upper K. It resets the counter before completing the output. There is no inter-CTA polling or cooperative launch.

Each mode used the same seeded Q4 weights, FP16 group scales and FP32 activation vector. The CPU oracle accumulates in FP64. Each of the eight striped configurations completed an initial graph launch and 100 further replays, with exact output-bit agreement against its initial result. Output buffers were poisoned before each launch. All output and scratch guards (32 words per end) survived, all counters returned to zero after every replay, and all measured outputs were finite. Splitting changes FP32 summation order, so agreement with production is tolerance-based.

| Shape | Variant / P | Relative L2 vs FP64 | Relative L2 vs production |
|---|---|---:|---:|
| 27B paired SwiGLU | Production | 1.916572937e-7 | 0.000000000e0 |
| 27B paired SwiGLU | 320 | 1.912914525e-7 | 4.829399390e-8 |
| 27B paired SwiGLU | 400 | 1.908558173e-7 | 5.235688456e-8 |
| 27B GDN input | Production | 1.276026437e-7 | 0.000000000e0 |
| 27B GDN input | 320 | 1.276465786e-7 | 4.315932430e-8 |
| 27B GDN input | 400 | 1.273212007e-7 | 4.917548344e-8 |
| 27B QKV | Production | 1.282353530e-7 | 0.000000000e0 |
| 27B QKV | 320 | 1.282218884e-7 | 4.673091191e-8 |
| 27B QKV | 400 | 1.288652255e-7 | 5.258775004e-8 |
| 8B paired SwiGLU | Production | 1.920293007e-7 | 0.000000000e0 |
| 8B paired SwiGLU | 320 | 1.937526808e-7 | 5.348759915e-8 |
| 8B paired SwiGLU | 400 | 1.939486234e-7 | 6.143382257e-8 |

## Reproduction

From the workspace root in PowerShell, with the default target directory:

```powershell
cargo run --release -p voltasass-kernels-gemm --example bench_streamk_v100
$env:RUST_TEST_THREADS = "1"
cargo test --release -p voltasass-kernels-gemm
```

The release regression suite completed with seven tests passed and zero failed. The example builds native SM70 cubins in Rust. Production engine and kernel sources were unchanged.

