# Native SM70 operator verification

## Wide RMSNorm on the Tesla V100-PCIE-32GB

At one row and 5120 features, each of 128 threads loads ten float4s from each activation input. The fused kernel writes the residual sum and keeps it in registers for normalization. Both kernels retain the existing launch ABI and register budget.

| Kernel | Scalar baseline (µs) | Cached, 128 threads (µs) | Prototype, 256 threads (µs) |
|---|---:|---:|---:|
| RMSNorm | 24.351999 | 9.216001 | 8.960000 |
| Residual add + RMSNorm | 25.375999 | 9.728000 | 10.240000 |

These isolated measurements use eight warmup launches and the median of 31 single-launch CUDA event intervals per kernel. The 128-thread configuration had the lower combined median and preserves existing callers. One launch of each kernel in each of 64 layers projects to **1.970 ms/token saved** from these medians. End-to-end decode timing requires a separate model run.

The requested full release test invocation measured **10.304000 µs** and **10.335999 µs**, respectively, while the other V100 integration test ran concurrently. Two unit tests and three integration tests passed. `cuobjdump.exe -elf -sass` parsed all eight CUBINs. Both kernels passed at every newly supported width from 4608 through 8192 in steps of 512.

| 1 × 5120 output | Relative L2 against FP64 | Non-finite values |
|---|---:|---:|
| RMSNorm | 1.060963498997261e-7 | 0 |
| Fused norm, separate output or sum aliased to either input | 4.2205682927322326e-8 | 0 |
| Fused sum, all three output placements | 1.799836331332578e-8 | 0 |

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-ops-w12"
cargo test --release -p voltasass-kernels-ops -- --nocapture
```

## Earlier operator measurements

Local Tesla V100-PCIE-32GB, SM 7.0, CUDA driver API 12060. Reproduce with:

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-ops"
cargo test -p voltasass-kernels-ops -- --nocapture
```

Three tests passed. `nvdisasm -b SM70` decoded the local instruction
extensions, and `cuobjdump -elf -sass` parsed all four emitted images without
diagnostics. All output guards remained intact.

## Median per-launch event time

31 individual launches per operator, after warm-up, on the same CUDA stream.
Intervals exclude module loading and data transfers.

| Kernel | Input shape | Grid × block | Median (µs) |
|---|---|---:|---:|
| RMSNorm | 8 rows × 4096 | 8 × 128 | 26.624001 |
| Residual add + RMSNorm | 4 rows × 4096 | 4 × 128 | 31.743999 |
| SwiGLU | 12288 elements | 96 × 128 | 8.192000 |
| RoPE | 32 heads × 128, position 4095 | 32 × 64 | 8.192000 |

## Accuracy against FP64

`non_finite_count = 0` for every output; required relative L2 ≤ 5e-4.

| Case | Max absolute error | RMS error | Relative L2 |
|---|---:|---:|---:|
| RMSNorm zero 1×128 | 0 | 0 | 0 |
| RMSNorm constant 2×128 | 1.0030016417417187e-7 | 4.3968442137601345e-8 | 2.1638155698852075e-8 |
| RMSNorm 3×1 | 1.3640274154624876e-7 | 9.689846774279857e-8 | 3.082177601778371e-8 |
| RMSNorm 3×129 | 4.5462151554431784e-7 | 9.740198415038921e-8 | 5.210222640139059e-8 |
| RMSNorm 2×1024 | 3.791083438287046e-7 | 7.305861955557926e-8 | 3.665385020120566e-8 |
| RMSNorm 8×4096 | 9.917913583734617e-7 | 1.4190815291095344e-7 | 7.045896949718815e-8 |
| Fused sum 3×129 | 2.384185791015625e-7 | 4.6938611922154294e-8 | 1.582421247236275e-8 |
| Fused norm 3×129 | 3.2990252751829985e-7 | 8.18537554777608e-8 | 4.05574832443664e-8 |
| Fused sum 4×4096 | 2.384185791015625e-7 | 5.254343357658584e-8 | 1.8127808320739997e-8 |
| Fused norm 4×4096 | 1.0227041240540302e-6 | 1.0531964672907587e-7 | 5.1962287383240727e-8 |
| SwiGLU 129 | 6.993800756305291e-7 | 1.2423519103107913e-7 | 2.4102233273798193e-8 |
| SwiGLU 12288 | 1.2595839429252464e-6 | 1.3883468769053378e-7 | 5.1842701289026505e-8 |
| RoPE 32×128, position 0 | 0 | 0 | 0 |
| RoPE 32×128, position 4095 | 3.3651365249909304e-7 | 7.083474741049123e-8 | 3.5155293680955995e-8 |
| RoPE 3×258, position 316 | 2.458576879860175e-7 | 6.994004399172535e-8 | 3.486185364843792e-8 |
