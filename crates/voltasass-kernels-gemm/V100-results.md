# Native Q4S-G128 QPN GEMM and GEMV on Tesla V100-PCIE-32GB

## Wave 16 SM70 magic-bias GEMV

The selected K32 kernels took **18.954622 ms/token** across the six projections on Tesla V100-PCIE-32GB. The Wave 15 binaries took **19.242286 ms/token in the same CUPTI trace**, a saving of **0.287664 ms/token (1.49%)**. CUDA-event subtotals were 20.271616 and 19.997792 ms/token, saving 0.273824. The previous Wave 15 publication recorded 19.640510 ms/token, 0.685888 above this Wave 16 run. These are weighted resident-kernel medians. Model decoding and end-to-end tokens/s were outside this measurement.

### Matched K32 timings

| Projection and N×K | Calls/token | Wave 15 CUPTI µs / GB/s | Wave 16 CUPTI µs / GB/s | Wave 15 event µs / GB/s | Wave 16 event µs / GB/s | CUPTI saved ms/token |
|---|---|---|---|---|---|---|
| GDN input 16480x5120 | 48 | 61.886 / 703.0 | 60.734 / 716.4 | 65.888 / 660.3 | 64.800 / 671.4 | 0.055296 |
| Full QKV 14336x5120 | 16 | 52.191 / 725.2 | 51.742 / 731.5 | 56.192 / 673.5 | 55.520 / 681.7 | 0.007184 |
| Output 5120x6144 | 64 | 23.456 / 691.5 | 23.423 / 692.5 | 26.944 / 602.0 | 26.912 / 602.7 | 0.002112 |
| Down + residual 5120x17408 | 64 | 67.421 / 681.6 | 66.462 / 691.5 | 71.392 / 643.7 | 70.752 / 649.6 | 0.061376 |
| Paired gate/up 34816x5120 | 64 | 134.332 / 684.2 | 132.060 / 696.0 | 138.880 / 661.8 | 136.512 / 673.3 | 0.145408 |
| LM head 248320x5120 | 1 | 1023.326 / 640.6 | 1007.038 / 651.0 | 1028.096 / 637.6 | 1011.808 / 647.9 | 0.016288 |

### K16 and FP32-bias comparison

| Projection | Wave 15 K16 CUPTI µs / GB/s | Wave 16 K16 CUPTI µs / GB/s | Wave 15 K16 event µs / GB/s | Wave 16 K16 event µs / GB/s | FP32 bias K16 CUPTI µs / GB/s | FP32 bias K32 CUPTI µs / GB/s |
|---|---|---|---|---|---|---|
| GDN input | 64.222 / 677.5 | 64.670 / 672.8 | 68.256 / 637.4 | 68.832 / 632.1 | 69.469 / 626.3 | 63.678 / 683.2 |
| Full QKV | 54.686 / 692.1 | 53.182 / 711.7 | 58.688 / 644.9 | 57.056 / 663.3 | 57.182 / 661.9 | 54.206 / 698.2 |
| Output | 23.487 / 690.6 | 23.423 / 692.5 | 26.976 / 601.3 | 26.880 / 603.4 | 24.031 / 675.0 | 23.679 / 685.0 |
| Down + residual | 67.869 / 677.1 | 67.230 / 683.6 | 71.936 / 638.9 | 71.392 / 643.7 | 67.998 / 675.9 | 66.334 / 692.8 |
| Paired gate/up | 137.116 / 670.3 | 135.291 / 679.4 | 141.472 / 649.7 | 139.616 / 658.3 | 141.979 / 647.4 | 139.291 / 659.9 |
| LM head | 1026.302 / 638.8 | 1008.190 / 650.2 | 1031.104 / 635.8 | 1013.344 / 646.9 | 1090.940 / 600.9 | 1056.733 / 620.4 |

The K16 selector saved 0.182464 ms/token by CUPTI (19.606142 to 19.423678). Its event subtotal moved from 20.630975 to 20.455008. GDN K16 regressed by 0.448 µs in this trace. The FP32-bias prototype took 20.316876 ms/token for K16 and 19.656029 for K32. Down K32 crossed over between trials. FP32 bias led by 0.128 µs in the final trace, and the production packed-bias binary led by 1.152 µs in the larger candidate sweep. The dispatcher keeps packed bias for Down.

### Emitted instructions and registers

Both Wave 15 winners already emitted zero `I2F` and zero `F2F` instructions. Each arithmetic-only K16 dot still contains 42 instructions (two `SHF`, eight `LOP3`, sixteen `HADD2.F32`, sixteen `FFMA`), or 84 for K32. Option B takes 50 per K16 (two shifts, sixteen `LOP3`, sixteen `FADD`, sixteen `FFMA`). The reductions below include the loads, group bookkeeping, scale conversion, reduction and taken loop backedge. Predicated instructions count once in the emitted body.

| Selected loop | Nibbles/lane per backedge | Wave 15 → 16 instructions | Instructions per 16 | Instructions per 32 | Wave 15 → 16 REGCOUNT |
|---|---:|---:|---:|---:|---|
| K16 split panels (GDN, QKV, Output) | 64 | 204 → 200 | 51 → 50 | 102 → 100 | 126 → 102 |
| K16 full panels (Down, gate/up, LM head) | 128 | 391 → 388 | 48.875 → 48.5 | 97.75 → 97 | 126 → 110 |
| K32 (all six) | 128 | 387 → 384 | 48.375 → 48 | 96.75 → 96 | 126 → 94 for GDN, gate/up and LM head, 102 for QKV, Output and Down |

| Opcode family per backedge | K16 split Wave 15 → 16 | K16 full Wave 15 → 16 | K32 Wave 15 → 16 |
|---|---:|---:|---:|
| Code / activation / scale `LDG` | 4 / 16 / 1 | 8 / 32 / 1 | 4 / 32 / 1 |
| `SHF` | 9 → 8 | 17 → 16 | 17 → 16 |
| `LOP3` | 33 → 32 | 65 → 64 | 65 → 64 |
| `HADD2.F32` (includes one scale conversion) | 65 | 129 | 129 |
| `FFMA` (includes one scale application) | 65 | 129 | 129 |
| `FADD` | 3 | 3 | 3 |
| `IMAD.WIDE` / `IADD3` / `ISETP` / `BRA` | 3 / 1 / 1 / 1 | 3 / 1 / 1 / 1 | 3 / 1 / 1 / 1 |
| `MOV` / `NOP` | 1 / 1 → 0 / 0 | 1 / 0 → 0 / 0 | 1 / 0 → 0 / 0 |
| `I2F`, `F2F`, `PRMT`, `HFMA2` | 0 | 0 | 0 |

K16 loads codes with `LDG.E.64` and K32 with `LDG.E.128`. Both load FP32 activations in four-register vectors. The new immediate-mask form decodes as `LOP3.LUT R48, R32, 0xf000f, R37, 0xea, !PT` (low word `0x000f000f20307812`). The two masks use half bases 1024 and 64. Subtracting 1032 or 72 with `HADD2.F32` yields an exact integer in [-8, 7] in FP32. Option B inserted each nibble at shift `s` into an FP32 base of `2^(23-s)` and subtracted base+8. Both use FP32 activations and FP32 group and long-K accumulation.

The selector permutes each warp's starting group once and advances a single index in scale-offset units. The split-panel schedule puts the final dependency delay on the code reload. The dot issues at stall 1 and marks the shared packed source for reuse on adjacent `LOP3` instructions. Each activation operand is read once. The 94-register K32 schedule reclaims dead shift and permutation registers for upper-half weights. At four warps per CTA, the register allocation permits five resident CTAs at 94 registers versus four at 126. Achieved occupancy was outside the counter set. K32 N16/W4 remains selected for all six model shapes.

### Accuracy and measurement

All 42 selected cases (seven shapes, two layouts, three epilogues) met the FP64 limit of 5e-4 with zero nonfinite outputs and intact output guards. The K16 paired epilogue now checks that the up row exists before storing the pair, including the 16-output odd tail. Worst relative L2 across K16 and K32 follows. All 42 FP32-bias cases also passed; their maximum relative L2 was 2.93649173e-7.

| N×K | GEMV | Residual add | Paired SwiGLU |
|---|---:|---:|---:|
| 33×129 | 9.38322311e-8 | 8.53201555e-8 | 2.93649173e-7 |
| 16480×5120 | 1.24263401e-7 | 1.26662265e-7 | 1.81983471e-7 |
| 14336×5120 | 1.27526505e-7 | 1.29940822e-7 | 1.86976987e-7 |
| 5120×6144 | 1.26984419e-7 | 1.29242133e-7 | 1.81550703e-7 |
| 5120×17408 | 1.37856014e-7 | 1.39653088e-7 | 1.87336406e-7 |
| 34816×5120 | 1.27984137e-7 | 1.29872887e-7 | 1.82924201e-7 |
| 248320×5120 | 1.29668757e-7 | 1.31818962e-7 | 1.88219357e-7 |

The release suite passed all five existing tests (one library, two GEMV and two HMMA). The public tuning example also passed the FP64 and guard checks for all 126 K32 shape, geometry and epilogue combinations.

CUDA 12.6 `cuobjdump -elf -sass` and `nvdisasm -b SM70` decoded every 16-byte instruction in all 63 distinct CUBINs from the two baseline layouts, the FP32-bias prototype, the Wave 16 selectors and the explicit K32 geometries and fixed K16 paired builders. Identical CUBINs were checked once. The raw-section and ELF instruction counts agreed for each image.

The matched run used Tesla V100-PCIE-32GB, driver 561.17, identical logical weights and activations, and the same FP64 references for all binaries. For each shape, six timed candidates (three implementations × two payload layouts) rotated their order each round. Four baseline K16 launches over separate weight and output allocations preceded each timed launch. The medians cover 63 rounds after five warmups. CUPTI durations came from `nvprof --csv --print-gpu-trace --normalized-time-unit us`, and stream CUDA events came from the same run. GB/s counts physical code and scale bytes. The public tuning example exercises the dispatched image at its selected geometry. The local audit archive retains the matched trace and disassembly counts. [V100 tuning example](examples/k32.rs) | [CUPTI trace](target/wave16-audit/trace16.csv) | [Instruction counts](target/wave16-audit/production-audit.log)

```powershell
$env:CARGO_TARGET_DIR = "D:\SASS\target-gemm-w16"
cargo test --release -p voltasass-kernels-gemm -- --nocapture
cargo run --release -p voltasass-kernels-gemm --example k32
```

## Wave 15 K32 decode on Tesla V100-PCIE-32GB

Double-buffered K32 reduced the weighted kernel subtotal from **20.346878 to 19.640510 ms/token**, saving **0.706368 ms/token** in the matched CUPTI trace. All five trunk projections improved. The LM head took 2.688 µs longer. N16/W4 had the lowest K32 median for each model shape. Peak selected K32 bandwidth was 743.260 effective GB/s, below the 821.77 GB/s calibration. These timings cover resident synthetic weights and kernel launches. End-to-end model throughput was outside this run.

| Projection N×K | Calls/token | CUPTI K16 µs / GB/s | CUPTI K32 µs / GB/s | CUDA events K16 µs / GB/s | CUDA events K32 µs / GB/s | CUPTI saved ms/token |
|---|---:|---:|---:|---:|---:|---:|
| GDN input 16480x5120 | 48 | 66.686 / 652.419 | 63.102 / 689.474 | 70.848003 / 614.092 | 67.295998 / 646.505 | 0.172032 |
| Full QKV 14336x5120 | 16 | 56.478 / 670.120 | 53.246 / 710.796 | 60.384002 / 626.773 | 57.087999 / 662.960 | 0.051712 |
| Output 5120x6144 | 64 | 24.671 / 657.459 | 21.823 / 743.260 | 28.287999 / 573.394 | 25.408000 / 638.388 | 0.182272 |
| Down + residual 5120x17408 | 64 | 69.150 / 664.600 | 66.782 / 688.166 | 73.344000 / 626.597 | 71.359999 / 644.018 | 0.151552 |
| Paired gate/up 34816x5120 | 64 | 144.091 / 637.890 | 141.724 / 648.544 | 148.672000 / 618.235 | 146.144003 / 628.929 | 0.151488 |
| LM head 248320x5120 | 1 | 1015.934 / 645.283 | 1018.622 / 643.580 | 1020.928025 / 642.126 | 1023.584008 / 640.460 | -0.002688 |

The CUDA-event weighted subtotal fell from 21.407232 to 20.713568 ms/token (0.693664 saved). Each comparison uses the existing K16 selector, the same seven kernel arguments and identical logical data. The down row includes the in-place residual addition on both sides. Bandwidth counts physical packed codes and scales.

### K32 tuning sweep

Median CUPTI kernel duration in µs across 63 measured launches per configuration.

| Shape | N32/W4 | N32/W8 | N32/W16 | N16/W4 | N16/W8 | N16/W16 |
|---|---:|---:|---:|---:|---:|---:|
| 16480x5120 | 74.205 | 65.854 | 71.933 | 63.102 | 65.758 | 84.957 |
| 14336x5120 | 57.534 | 55.262 | 60.702 | 53.246 | 57.790 | 74.366 |
| 5120x6144 | 28.767 | 26.079 | 26.975 | 21.823 | 26.367 | 28.127 |
| 5120x17408 | 82.590 | 70.654 | 75.357 | 66.782 | 68.702 | 73.790 |
| 34816x5120 | 153.339 | 144.987 | 165.114 | 141.724 | 153.339 | 210.297 |
| 248320x5120 | 1089.787 | 1021.886 | 1189.465 | 1018.622 | 1098.235 | 1512.526 |

### FP64 and SASS verification

Worst relative L2 across the six K32 configurations per epilogue follows. All 126 K32 comparisons returned zero nonfinite values and preserved the guard region after the logical output. The odd tail has 16 complete gate/up pairs. The FP64 reference decoded the original K16 pack with the same activation and residual.

| Shape | GEMV | Residual add | Paired SwiGLU |
|---|---:|---:|---:|
| 33x129 | 9.38322311e-8 | 8.53201555e-8 | 2.93649173e-7 |
| 16480x5120 | 1.38813697e-7 | 1.40951275e-7 | 2.01821851e-7 |
| 14336x5120 | 1.40333830e-7 | 1.42215593e-7 | 2.09733915e-7 |
| 5120x6144 | 1.41055256e-7 | 1.42582766e-7 | 2.09655051e-7 |
| 5120x17408 | 1.57162319e-7 | 1.58754769e-7 | 2.07302569e-7 |
| 34816x5120 | 1.39476515e-7 | 1.41340910e-7 | 2.01301648e-7 |
| 248320x5120 | 1.41389487e-7 | 1.43330733e-7 | 2.04932024e-7 |

CUDA 12.6 `cuobjdump.exe -elf -sass` parsed all 18 distinct K32 CUBINs with empty stderr. The benchmark checks 128-bit code loads from R14 at offsets 0, 512, 1024 and 1536, alternating four-register destinations R32 and R72. Activation loads are 128-bit broadcasts from R12. Code scoreboards 0 and 1 overlap the current and next K32 panels, including predicated prefetch into the following G128.

### Reproduction

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-gemm-w15"
cargo test --release -p voltasass-kernels-gemm -- --nocapture
cargo build --release -p voltasass-kernels-gemm --example k32
$env:CUDA_VISIBLE_DEVICES=(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader).Trim()
$env:Path="$env:CUDA_PATH\extras\CUPTI\lib64;$env:Path"
nvprof --csv --print-gpu-trace --normalized-time-unit us --log-file crates/voltasass-kernels-gemm/k32-trace.csv ./target-gemm-w15/release/examples/k32.exe
```

For each shape, skip 19 correctness launches. Each timing round rotates the seven candidates by one position. Four K16 launches over separate weight/output allocations condition the GPU before each timed launch. Discard the first five rounds and take the median of the next 63. The event and CUPTI columns come from the same profiled run. The release suite passed 1 library test, 2 GEMV integration tests and 2 HMMA integration tests, with 0 failures, 0 ignored and 0 doc tests. [Benchmark source](examples/k32.rs)

## Qwen3.8-27B trunk GEMV and fused residual add, 2026-12-07

**The matched V100 microbenchmark saved 0.610704 ms/token in kernel execution** when weighted by the 27B layer counts. The measured subtotal fell from 18.866960 to 18.256256 ms/token. The five selected projections remained below their requested bandwidth targets. The engine has its own dispatch and still launches the residual add separately. End-to-end decode throughput requires an engine integration and model run.

| Projection (N × K) | Calls/token | Prior audit µs / GB/s | Matched before µs / GB/s | Matched after µs / GB/s | Target GB/s | Saved ms/token |
|---|---:|---:|---:|---:|---:|---:|
| Fused GDN input, 16480 × 5120 | 48 | 73.406 / 592.7 | 64.061 / 679.153 | 61.182 / 711.111 | 750 | 0.138192 |
| Fused full QKV, 14336 × 5120 | 16 | 64.542 / 586.4 | 55.070 / 687.253 | 54.078 / 699.860 | 740 | 0.015872 |
| GDN / full-attention output, 5120 × 6144 | 48 + 16 | 27.295 / 594.3 and 25.087 / 646.6 | 24.415 / 664.352 | 23.359 / 694.386 | 730 | 0.067584 |
| Paired gate/up SwiGLU, 34816 × 5120 | 64 | 120.764 / 761.1 | 136.379 / 673.962 | 132.859 / 691.818 | 800 | 0.225280 |
| FFN down + residual, 5120 × 17408 | 64 | — | 72.189 / 636.622 | 69.630 / 660.019 | 780 | 0.163776 |
| FFN down alone, same shape (comparison only) | 64 | 65.758 / 698.9 | 69.470 / 661.539 | 69.565 / 660.636 | 780 | −0.006080 |

The subtotal charges FFN down once using the residual row. Its baseline is the median of the **sum of the down and add kernel durations in each sample**. The median elapsed span from down start to add end was 73.278 µs. Counting that inter-launch gap increases projected savings to 0.680400 ms/token. The paired kernel was 3.520 µs faster in the matched comparison while both paired medians ran slower than the prior model trace. The prior audit combined in-model and synthetic measurements, so its times are shown only for context. [Prior audit](../../results/bottleneck_gemv_27b.md)

### Kernel selection and limits

- **GDN input and full QKV** move from N32/W8 to N16/W8 and N16/W4 respectively. Each 16-lane half-warp computes four alternating K16 panels from one G128 group. Both halves use the group's scale, and a butterfly shuffle combines the halves before the shared-memory warp reduction. Each half-warp still issues contiguous 128-byte weight accesses. The new selector uses this schedule for the 5120 × 6144 outputs as well.
- **Paired gate/up** uses the existing N16/W4 image. **FFN down** retains its N16/W4 whole-group split. The alternate panel schedule was slower on down in two cold-weight sweeps. The small difference for down alone in the table measures repeat timing of the same SASS. Its gain comes from adding the residual in the store epilogue.
- The audited LM head launches 7,760 N32 CTAs on 80 SMs, about 97 CTAs/SM. The original trunk grids launch 320 to 1,088 CTAs, about 4 to 14 CTAs/SM. Doubling the fused input grid increases independent work available to cover memory latency. On the 16.2 MB output projection, startup, reduction, and the final underfilled wave can account for a larger share of each launch. These are explanations consistent with the geometry and timings. No stall or HBM transaction counters were collected.
- Live trials included N32/N16/N8/N4, warp counts spanning 1–16, a four-bank cross-group activation pipeline, static two-group weight lookahead, L2 prefetch, a reduced-register activation schedule, and cache policy changes. For example, the four-bank N16/W4 output variant took 32.608 µs against 27.004 µs for its control. In the cache-policy sweep the split-panel N16/W4 output measured 26.120 µs with evict-first weights and 26.140 µs with last-use weights. These exploratory timings are medians of 16-launch batch averages. The shipped split-panel kernels use evict-first weights and cached read-only activations.

### Accuracy and native verification

The exported `build_w4a16_qpn_gemv_add_cubin(n, k)` returns the manifest, native image and launch geometry. The seven GEMV arguments are unchanged. Initialize the output with the residual and zero-pad the activation through physical K on a tail. After reduction, each valid writer executes one predicated FP32 load from its output address, waits for that load, adds the dot product and stores once.

| FP64 comparison | Relative L2 | Non-finite outputs |
|---|---:|---:|
| Residual add, 33 × 129 | 8.5320155530e-8 | 0 |
| Residual add, 5120 × 17408 | 1.4313246005e-7 | 0 |
| GDN input | 1.1158878975e-7 | 0 |
| Full QKV | 1.1174051803e-7 | 0 |
| GDN / full-attention output | 1.1435020795e-7 | 0 |
| FFN down alone | 1.4081500906e-7 | 0 |
| Paired gate/up, after SwiGLU | 1.7904279035e-7 | 0 |

Every selected image and both residual test images passed CUDA 12.6 `cuobjdump.exe -elf -sass` with exit code 0 and empty stderr. The requested release suite passed **5 tests, 0 failures, 0 ignored** (1 library test, 2 GEMV integration tests, 2 HMMA integration tests, 0 doc tests).

### Measurement and reproduction

Tesla V100-PCIE-32GB, TCC, driver 561.17, CUDA 12.6. Packed bytes per call were 43,507,200 for GDN, 37,847,040 for QKV, 16,220,160 for output, 45,957,120 for down and 91,914,240 for paired. GB/s divides these bytes by the measured duration, including only packed codes and scales in the numerator. The residual pair uses the same numerator. Inputs were deterministic synthetic data with FP32 activations and a nonzero, varying residual. The FP64 oracle decoded the packed matrix independently.

The example rotates the starting variant each round. After the correctness round, eight launches of the original kernel stream a separate allocation of the same size before each timed case. Discard rounds 0–4 and keep rounds 5–67 (63 samples per case). The table uses median GPU activity durations from `nvprof`'s CUPTI trace. The example also prints separate CUDA-event medians. To reconstruct the table from the trace, take only kernels on the launch stream, follow the example's round order, and skip each eight-launch conditioner. Combine the two consecutive kernels of `before+add` within each sample before taking its median. [Benchmark source](examples/trunk.rs)

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-gemm-w13"
cargo test --release -p voltasass-kernels-gemm -- --nocapture
cargo build --release -p voltasass-kernels-gemm --example trunk
$env:CUDA_VISIBLE_DEVICES=(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader).Trim()
$env:Path="$env:CUDA_PATH\extras\CUPTI\lib64;$env:Path"
nvprof --csv --print-gpu-trace --normalized-time-unit us --log-file crates/voltasass-kernels-gemm/trunk-trace.csv ./target-gemm-w13/release/examples/trunk.exe
```

## Wave 8: reuse each dequantized B fragment across M tiles

**M=128 improved on all three projections, to 20.56–22.80 useful TFLOPS.
M=8 improved on all three but missed 700 GB/s:** QKV reached 372.706,
O 337.920 and Down 469.333 GB/s. At M=128 each N32 tile now issues four
weight scans rather than sixteen. The speedup was 1.39–1.65×; the scan
count alone does not measure HBM traffic or predict wall-clock speedup.

Tesla V100-PCIE-32GB, driver 561.17. Same method as Wave 7: five warmups,
median of 50 individually event-timed launches with operands on device;
GB/s = physical code and scale bytes counted **once** / elapsed time.

| Projection (N × K) | M | W8 µs | W7 GB/s | W8 GB/s | W7 TFLOPS | W8 TFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| QKV (6144 × 4096) | 1 | 30.720 | 253.440 | 422.400 | 0.9830 | 1.6384 |
| QKV | 8 | 34.816 | 248.471 | 372.706 | 7.7101 | 11.5652 |
| QKV | 16 | 47.104 | 160.405 | 275.478 | 9.9548 | 17.0963 |
| QKV | 32 | 83.968 | 96.733 | 154.537 | 12.0066 | 19.1813 |
| QKV | 128 | 282.624 | 27.851 | 45.913 | 13.8274 | 22.7951 |
| O (4096 × 4096) | 1 | 23.552 | 281.600 | 367.304 | 1.0923 | 1.4247 |
| O | 8 | 25.600 | 264.000 | 337.920 | 8.1920 | 10.4858 |
| O | 16 | 35.840 | 157.907 | 241.371 | 9.7998 | 14.9797 |
| O | 32 | 59.392 | 94.921 | 145.655 | 11.7818 | 18.0789 |
| O | 128 | 208.896 | 28.784 | 41.412 | 14.2906 | 20.5603 |
| Down (4096 × 12288) | 1 | 49.152 | 356.958 | 528.000 | 1.3846 | 2.0480 |
| Down | 8 | 55.296 | 333.474 | 469.333 | 10.3478 | 14.5636 |
| Down | 16 | 88.064 | 187.733 | 294.698 | 11.6508 | 18.2891 |
| Down | 32 | 157.696 | 99.388 | 164.571 | 12.3362 | 20.4268 |
| Down | 128 | 606.208 | 30.832 | 42.811 | 15.3077 | 21.2549 |

`run_w4a16_qpn_hmma_gemm` selects 8, 16 or 32 rows per CTA for M≤8,
9–16 or ≥17. Each K16 unpack yields eight scaled half2 registers shared by
all row tiles; each tile has distinct activation and FP32 accumulator
registers. Alternating weight banks use SB0/SB1 and activation banks use
SB4/SB5. On the trunk shapes each warp consumes a whole G128, loading the
scale once. The single-tile path uses 16 split-K warps; the multi-tile paths
use four. Each of the first NACC warps reduces its corresponding tile.
The public no-argument CUBIN builder retains its original 8-row launch ABI.

At M=8 there is no inter-row-tile weight reuse to gain. A four-way inter-CTA
split with a timed merge measured 333.474 / 312.889 / 415.475 GB/s
(QKV / O / Down); staging A through padded shared memory measured
333.474 / 301.714 / 429.559. Neither beat the selected single-launch path.

**Verification:** 72 full-output FP64 comparisons, all zero nonfinite.
The six shapes were 33×129, 35×257 (odd G128 count), 512×1024, and all
three trunk projections. Each ran M = 1, 4, 8, 9, 16, 17, 31, 32, 33, 64,
128, 129. Worst relative L2 was `2.99282976e-4` (35×257, M=1), below
`5e-4`. `cuobjdump.exe -elf -sass` parsed all six HMMA dispatch images
with empty stderr; the disassembly test checks all four STEP counts per
static dequantization and the presence of `.reuse`.

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-gemm-w8"
cargo test --release -p voltasass-kernels-gemm -- --nocapture
```

Passed: one unit test (1.06 s), both GEMV tests (6.33 s), both HMMA tests
(12.22 s); zero failed or ignored.

## Wave 7: batched/prefill HMMA.884

Each CTA computes 8 × 32 outputs. Eight warps split each G128 into eight
K16 panels. The kernel unpacks weights directly into FP16 register pairs,
scales them in FP16, accumulates with FP32 HMMA, and reduces in CTA shared
memory. It allocates no expanded FP16 weight matrix. At M=1 the specialized
GEMV remains faster on all three trunk shapes; at M=128 the HMMA kernel
delivered 13.83–15.31 useful TFLOPS.

Median of 50 individual CUDA-event intervals after five warmups on the
Tesla V100-PCIE-32GB (driver 561.17). Timing excludes upload, padding, and
module load. GB/s counts physical code + scale bytes **once per GEMM**, not
once per M tile; TFLOPS counts `2*M*N*K` logical operations.

| Projection (N × K) | M | Median µs | Effective weight GB/s | Useful TFLOPS |
|---|---:|---:|---:|---:|
| QKV (6144 × 4096) | 1 | 51.200 | 253.440 | 0.9830 |
| QKV | 8 | 52.224 | 248.471 | 7.7101 |
| QKV | 16 | 80.896 | 160.405 | 9.9548 |
| QKV | 32 | 134.144 | 96.733 | 12.0066 |
| QKV | 128 | 465.920 | 27.851 | 13.8274 |
| O (4096 × 4096) | 1 | 30.720 | 281.600 | 1.0923 |
| O | 8 | 32.768 | 264.000 | 8.1920 |
| O | 16 | 54.784 | 157.907 | 9.7998 |
| O | 32 | 91.136 | 94.921 | 11.7818 |
| O | 128 | 300.544 | 28.784 | 14.2906 |
| Down (4096 × 12288) | 1 | 72.704 | 356.958 | 1.3846 |
| Down | 8 | 77.824 | 333.474 | 10.3478 |
| Down | 16 | 138.240 | 187.733 | 11.6508 |
| Down | 32 | 261.120 | 99.388 | 12.3362 |
| Down | 128 | 841.728 | 30.832 | 15.3077 |

**Correctness:** Compared every logical output to `gemm_f64_from_vpack` using
the same FP16 activations widened exactly to FP32 for the oracle. Shapes
33 × 129, 512 × 1024, and 6144 × 4096 each ran M = 1, 4, 8, 9, 16, 17, 31,
32, 64, 128. Worst relative L2 by shape: `1.97830468e-4`, `1.82275137e-4`,
and `1.84004066e-4`; all 30 comparisons had zero nonfinite outputs. The
emitted ELF passed `cuobjdump.exe -elf -sass` with no diagnostics and all
four `HMMA.884.F32.F32.STEP0..3` opcodes present.

**Release checks** (`CARGO_TARGET_DIR=D:\SASS\target-gemm-w7`):
`cargo test --release -p voltasass-kernels-gemm -- --nocapture` passed:
0 unit tests; `gemv.rs` 2 passed (6.96 s); `hmma.rs` 2 passed (5.01 s);
0 doc tests; 0 failed or ignored. `cargo check --release -p voltasass-engine`
also passed.

## Wave 5: Inter-CTA split-K and paired SwiGLU

**One-stage GEMV won on all three trunk shapes when the merge was included.**
O was unchanged, QKV improved to 436.97 GB/s and Down to 539.23 GB/s. None
reached the 650–720 GB/s trunk goal. The fused paired MLP projection reached
675.84 GB/s and wrote only 12,288 output floats.

Tesla V100-PCIE-32GB, CUDA 12.6, driver 561.17. Same timing and numerator
as Wave 3: five warmups, median of 50 individual CUDA-event intervals, physical
code + scale bytes per interval. Every two-stage interval spans both launches on
the same stream; allocations, copies and host reference calculations are excluded.
These are effective weight rates, not DRAM counters. Small timing differences
(often about one microsecond) should not be treated as precise rankings.

| Shape | Wave 3 GB/s | Wave 5 default µs / GB/s | Default relative L2 | Fastest two-stage W/S | Two-stage µs / GB/s | Two-stage relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| 33 × 129 | 0.916667 | 9.216000 / 0.916667 | 1.572128750762e-7 | 16/2 | 12.288000 / 0.687500 | 1.572128750762e-7 |
| O | 367.304340 | 23.552001 / 367.304340 | 1.275851271275e-7 | 4/2 | 26.624000 / 324.923081 | 1.239198601322e-7 |
| QKV | 396.000001 | 29.696001 / 436.965506 | 1.289131017687e-7 | 1/4 | 33.792000 / 383.999997 | 1.279907169081e-7 |
| Down | 496.941185 | 48.128001 / 539.234027 | 1.354966114930e-7 | 8/8 | 54.272000 / 478.188681 | 1.371476598042e-7 |
| LM head | 816.062471 | 389.120013 / 824.652605 | 1.282119554118e-7 | — | — | — |

Two-stage sweep in µs. W = CTA warps; each cell shows S = **2 / 4 / 8**
independent CTAs per N32 tile. All 45 configurations passed the FP64 oracle.

| Shape | W=1 | W=2 | W=4 | W=8 | W=16 |
|---|---:|---:|---:|---:|---:|
| O | 43.01 / 30.72 / 30.72 | 30.72 / 31.74 / 28.67 | 26.62 / 28.67 / 28.67 | 28.69 / 28.67 / 29.70 | 30.72 / 32.77 / 36.86 |
| QKV | 45.06 / 33.79 / 36.37 | 34.82 / 35.84 / 35.84 | 37.89 / 35.84 / 35.82 | 36.86 / 35.84 / 37.89 | 37.89 / 41.98 / 52.22 |
| Down | 102.40 / 66.56 / 66.56 | 67.58 / 69.63 / 58.37 | 55.30 / 57.34 / 55.30 | 56.32 / 57.34 / 54.27 | 58.37 / 55.30 / 62.46 |

`run_w4a16_intercta` exposes the two-stage path. Stage one rotates the
`W*S` starting G128 indices by tile and strides by `W*S` groups, writing
one FP32 word at `partial[split*N + row]` (zero for an empty split).
Stage two issues independent loads, then adds them in ascending split
order. Repeated O W4/S4 runs were bit-identical. O S4 launches 512 CTAs,
but increased parallelism did not repay the partial stores, loads and extra
launch. The default uses one CTA per tile, with four warps for QKV and eight
for O/Down. Its full-unroll path permutes G128 offsets by tile without
moving weights; QKV prefetches three activation panels rather than two.

### Paired gate/up

| I × K | Direct fused µs / GB/s | Relative L2 | W4 two-stage µs, S=2 / 4 / 8 |
|---|---:|---:|---:|
| 17 × 129 (tail) | 9.216000 / 0.916667 | 2.257428601249e-7 | 13.312 / 13.312 / 13.312 |
| 64 × 128 | 9.216000 / 0.916667 | 1.503290783152e-7 | 13.312 / 13.312 / 13.312 |
| 12288 × 4096 | 76.800004 / 675.839968 | 1.901362591222e-7 | 88.064 / 86.016 / 91.136 |

The inputs are `quantize_paired_gate_up` packs, verified against
`swiglu_f64` on even/odd `gemm_f64_from_vpack` rows. Every result above
had **zero nonfinite outputs**. `lane_to_n` preserves the low two bits
of the lane, so the even gate lane takes its up value from `lane ^ 1`
with `SHFL.BFLY`; only valid even lanes store after `MUFU.EX2` and
`MUFU.RCP`. Direct fusion changes projection/activation output traffic
from five FP32 words per pair (two writes, two reads, one write) to one,
an 80% reduction in that traffic, not in total kernel bytes. The optional
two-stage paired path loads adjacent gate/up partials as a 64-bit pair
and applies SwiGLU after both fixed-order reductions.

Reproduce the measurements above from the workspace root:

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-gemm-w5"
$env:GEMV_INTERCTA_SWEEP="1"
$env:GEMV_LM_HEAD="1"
cargo test --release -p voltasass-kernels-gemm -- --nocapture
```

Both integration tests passed. `cuobjdump -elf -sass` parsed all 22 new
images (15 partials, six merges, one direct fused kernel) without stderr.

## Wave 3: Split-K results (CUDA 12.6, driver 561.17)

**The LM head reached 816.06 effective weight GB/s**, 99.3% of the
821.77 GB/s Gate C streaming-read calibration. The three smaller production
shapes improved 1.97–3.29× over Wave 2 but did not reach 720 GB/s.

| N × K | Split warps | Wave 2 µs / GB/s | Legacy release rerun µs / GB/s | Split-K release µs / GB/s | Speedup¹ | Split-K relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| 33 × 129 | 8 | 9.216000 / 0.916667 | 9.216000 / 0.916667 | 9.216000 / 0.916667 | 1.00× | 1.5721287507623327e-7 |
| 128 × 256 | 8 | 11.264000 / 1.500000 | 11.264000 / 1.500000 | 9.216000 / 1.833333 | 1.22× | 1.1614054854645253e-7 |
| 512 × 1024 | 8 | 19.455999 / 13.894737 | 19.455999 / 13.894737 | 10.240000 / 26.400001 | 1.90× | 1.2750244602608997e-7 |
| O: 4096 × 4096 | 8 | 64.479999 / 134.161788 | 63.487999 / 136.258066 | 23.552001 / 367.304340 | 2.74× | 1.2675591801279792e-7 |
| QKV: 6144 × 4096 | 4 | 64.511999 / 201.142859 | 64.511999 / 201.142859 | 32.768000 / 396.000001 | 1.97× | 1.282902200677199e-7 |
| Down: 4096 × 12288 | 8 | 172.031999 / 150.857144 | 172.048002 / 150.843111 | 52.223999 / 496.941185 | 3.29× | 1.3591878258034594e-7 |
| LM head: 151936 × 4096 | 8 | — | 530.431986 / 604.957545 | 393.216014 / 816.062471 | 1.35× | 1.2852629552110286e-7 |

¹ Against Wave 2, or the legacy rerun for LM head. All rows passed against
`gemm_f64_from_vpack` with **zero nonfinite outputs**; the 35 × 127 one-hot
and all-ones checks were exact, including subnormal and max finite scales.
Each median covers 50 individually event-timed launches after five warmups.
GB/s = (physical code bytes + scale bytes) / elapsed time, in decimal units.
No preprocessing, allocation, copies, or oracle work is timed. These are
effective rates, not hardware DRAM traffic counters.

### Warp and unroll selection

Independent live sweep, median µs. Columns are K16 unroll counts **2 / 4 / 8**.
Every combination was checked against the FP64 oracle.

| Shape | 4 warps | 8 warps | 16 warps |
|---|---:|---:|---:|
| O | 31.74 / 29.70 / 30.72 | 24.56 / 24.58 / 23.55 | 25.60 / 25.60 / 26.62 |
| QKV | 34.78 / 33.78 / 32.77 | 35.84 / 36.86 / 36.86 | 33.79 / 32.77 / 33.79 |
| Down | 75.78 / 70.66 / 72.70 | 54.27 / 52.26 / 52.22 | 55.30 / 54.27 / 51.20 |
| LM head | 456.67 / 406.53 / 394.24 | 448.51 / 406.02 / 391.17 | 517.12 / 445.44 / 452.61 |

The default uses eight unrolled panels, four warps for QKV and eight
otherwise. On Down the 8- and 16-warp choices were within one timing tick
in this sweep. The eight-warp launch puts 1024 warps on O/Down instead of
128, but still has only 128 independent CTAs on 80 SMs, versus 4748 CTAs
on LM head. Limited work per SM and fixed launch/reduction costs are plausible
contributors to the difference; these measurements do not isolate stall reasons.

### Kernel and reproduction

Each CTA owns 32 rows. Warp `w` accumulates groups `w, w+S, …`; each lane
loads two packed words per K16. In the full-unroll schedule SB0/SB1 track
even/odd K16 code loads: as each panel is consumed, its registers are
refilled for the next G128. A separate pair of activation banks (SB2/SB3)
ping-pongs `LDG.E.128` broadcasts. Two shifts, eight `LOP3` and sixteen
`HADD2.F32` extract and center 16 nibbles. Activations and accumulations
stay FP32, and a single `FFMA` applies the FP16 scale per group. The wrapper
zero-pads only the last partial activation group. Warp zero sums the shared
FP32 partials in ascending split index after `STS; BAR.SYNC` (no atomics).
The split manifest specifies 126 registers versus 226 in the legacy kernel.

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-gemm-opt"
# Optional: include LM head and reproduce the release A/B comparison.
$env:GEMV_LM_HEAD="1"
$env:GEMV_BASELINE="1"
# Also set GEMV_SWEEP=1 to repeat all 9 tuning combinations.
cargo test --release -p voltasass-kernels-gemm -- --nocapture
```

Both integration tests passed. `nvdisasm.exe -b SM70` on raw executable
sections and `cuobjdump.exe -elf -sass` on complete CUBINs returned success
and empty stderr for the legacy image and all nine split/unroll combinations.

## Wave 2 reference

Live SM70 results for `cargo test -p voltasass-kernels-gemm -- --nocapture`
with `CARGO_TARGET_DIR=D:\SASS\target-gemm`. Both integration tests passed,
including CUDA 12.6 `cuobjdump -elf -sass` on the CUBIN and `nvdisasm -b SM70`
on its executable section (zero errors).

| N × K | Max absolute error | RMS error | Relative L2 | Nonfinite | Median µs | Weight GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 33 × 129 | 3.3536221621943696e-7 | 1.0358479177469524e-7 | 1.013398142160017e-7 | 0 | 9.216000 | 0.916667 |
| 128 × 256 | 1.217294311572914e-6 | 2.0252142818512962e-7 | 9.623738492387772e-8 | 0 | 11.264000 | 1.500000 |
| 512 × 1024 | 3.1703424312468087e-6 | 7.308916345726062e-7 | 1.553758083745709e-7 | 0 | 19.455999 | 13.894737 |
| O: 4096 × 4096 | 1.3797647675062308e-5 | 2.6616017860067182e-6 | 2.827540519602346e-7 | 0 | 64.479999 | 134.161788 |
| QKV: 6144 × 4096 | 1.2080534805392062e-5 | 2.6669840124113222e-6 | 2.8794523546814993e-7 | 0 | 64.511999 | 201.142859 |
| Down: 4096 × 12288 | 3.686815622927497e-5 | 7.954518556736708e-6 | 4.836589416653306e-7 | 0 | 172.031999 | 150.857144 |

Each launch uses 128 threads per CTA and one warp per N32 tile. Each lane's
64-bit code load contributes 8 contiguous bytes to the aligned 256-byte warp
footprint (served by multiple hardware transactions). The full-group loop
prefetches eight K16 code panels and one FP16 scale per lane. No expanded
weight buffer is allocated. Additional one-hot and all-ones tests passed
exactly at 35 × 127 with alternating minimum subnormal / maximum finite scales.

Timing uses five warmups and the median of 50 individually event-timed
launches with inputs already resident. Weight GB/s counts physical code and
scale bytes per launch; it is effective bandwidth, not a DRAM counter.
