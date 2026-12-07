# Native SM70 causal GQA attention

## D=256 device-length graph replay

On the Tesla V100-PCIE-32GB, one captured 32-split graph executable ran both
attention stages for 24 query heads, 4 KV heads and a cache capacity of 4096.
Between replays the test updated one device-resident u32. Output and LSE were
compared with `causal_gqa_attention_f64`.

| Live tokens | Output relative L2 | LSE relative L2 |
|---:|---:|---:|
| 0 | bit-exact +0 | bit-exact −∞ |
| 1 | 0 | 1.323e-7 |
| 6 | 1.010e-7 | 4.538e-8 |
| 35 | 1.693e-7 | 3.160e-8 |
| 128 | 2.163e-7 | 3.258e-8 |
| 4096 | 3.226e-7 | 3.533e-8 |

All nonempty comparisons had zero nonfinite values. Replaying length zero
again after 4096 reproduced the exact empty output and LSE.

| Live tokens | Fixed splits | Median graph replay (µs) |
|---:|---:|---:|
| 35 | 8 | 15.616 |
| 4096 | 32 | 130.080 |

Each median covers one graph launch containing stage 1 and merge, using 31
CUDA-event samples after eight warm-ups. The 8-split timing used a separate
capture and produced relative L2 errors of 1.524e-7 (output) and 3.473e-8
(LSE).

`cuobjdump.exe -elf -sass` parsed the native device-length CUBIN. With
`CARGO_TARGET_DIR=D:\SASS\target-attn-w13`, the release crate test run passed
all 12 tests (11 existing and one new graph replay test), with zero failures
and zero ignored tests. There were no doctests.

## D=256 contiguous FP32 Split-KV decode

Tesla V100-PCIE-32GB, SM 7.0, driver API 12060. At the Qwen3.8-27B
attention shape (24 query heads, 4 KV heads, 4096 cached tokens), the CUDA
events included both stage 1 and merge. Each median uses 31 samples after
eight warm-ups, with the inputs and workspace resident on the device.
Effective bandwidth counts 33,554,432 unique FP32 K/V bytes per decode.

| Splits | Median (µs) | Effective KV GB/s |
|---:|---:|---:|
| 1 | 2620.415926 | 12.805002 |
| 16 | 197.632000 | 169.782384 |
| 32 | 131.072000 | 256.000001 |

The live comparison used `voltasass_verify::causal_gqa_attention_f64` with
the same head counts and dimension. The table gives the worst relative L2
error across 1, 16 and 32 splits.

| Cached tokens | Output | LSE |
|---:|---:|---:|
| 0 | bit-exact +0 | bit-exact −∞ |
| 1 | 0 | 8.8632e-8 |
| 128 | 3.1373e-7 | 4.0444e-8 |
| 4096 | 1.36594e-6 | 8.4143e-8 |

All nonempty cases had zero non-finite values. All pairwise comparisons
across split counts and the unsplit kernel passed the 5e-4 relative L2
threshold for both output and LSE. The empty case used null input pointers.
Output and LSE guards remained intact at every sequence length.

`cuobjdump.exe -elf -sass` parsed both D=256 CUBINs without diagnostics.
`cargo test --release -p voltasass-kernels-attn -- --nocapture` passed
11 tests (3 unit, 3 device-position/verify, 1 paged, 2 prefill, 2 decode).
There were 0 failures, 0 ignored, 0 measured, 0 filtered out and 0 doc tests.

## Wave 8: FP16 Tensor Core causal prefill

`build_flash_attn_prefill_hmma_cubin` reached **11.061224164 causal useful
TFLOPS at S=2048**, reducing median latency from 15.471 ms to 3.108 ms.
The table compares the recorded Wave 7 and Wave 8 medians at each shape;
the last column compares throughput to the rounded 2.22 TFLOPS baseline.

| S | HMMA median (µs) | Causal useful TFLOPS | Speedup vs same-shape Wave 7 | TFLOPS / 2.22 |
|---:|---:|---:|---:|---:|
| 512 | 265.215993 | 8.112926857 | 3.652510× | 3.654472× |
| 1024 | 864.256024 | 9.948814885 | 4.603080× | 4.481448× |
| 2048 | 3107.840061 | 11.061224164 | 4.977924× | 4.982533× |

Tesla V100-PCIE-32GB, driver API 12060; Hq=32, Hkv=8, D=128. Median of
31 single-launch CUDA event samples after eight warm-ups. Useful work counts
`4 * Hq * D * S * (S+1)/2` FLOPs. Each 128-thread CTA computes 32 queries
and visits 32-key tiles through the diagonal. Its 18 KiB shared allocation
holds Q, a K/V union, and packed half probabilities. The only global stores
are FP32 O and LSE. `cuobjdump.exe -elf -sass` parsed the native CUBIN and
confirmed all four `HMMA.884.F32.F32` steps with B.COL for QK and B.ROW for PV.

| S | Hq/Hkv | D | Output relative L2 | LSE relative L2 |
|---:|---:|---:|---:|---:|
| 1 | 8/2 | 64 | 0 | 1.43341010e-7 |
| 17 | 8/2 | 64 | 9.95074249e-5 | 7.44338850e-8 |
| 32 (one-hot) | 1/1 | 64 | 1.01267984e-55 | 0 |
| 65 | 8/2 | 64 | 1.18018665e-4 | 5.91512149e-8 |
| 129 | 32/8 | 128 | 1.29381939e-4 | 6.63078988e-8 |
| 512 | 32/8 | 128 | 1.40425201e-4 | 5.93447026e-8 |

`causal_gqa_attention_f64` consumed the exact decoded half values. All twelve
comparisons had zero non-finites and intact output guards. In the one-hot
case, the causal probability tile rounds to the identity in FP16; basis-vector
V rows expose its column order. The other cases use independent signed,
asymmetric Q/K/V inputs. S=1024 and 2048 were timed only.

Full release suite: **6 passed, 0 failed**, including the five prior tests.

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-attn-w8"
cargo test --release -p voltasass-kernels-attn -- --nocapture
```

## Wave 7: FP32 causal prefill

One launch on the Tesla V100-PCIE-32GB (SM 7.0, driver 561.17, driver API
12060) processes the entire prompt. Each 256-thread CTA computes eight
query rows for one head. It stages eight K/V rows at a time with `LDG.E.128`
and `STS.128`, reuses them across the query warps, and stops after the
diagonal tile. The only global writes are output vectors and one natural-log
LSE per query row. The kernel reserves 8 KiB of static shared memory per CTA
and needs no global scratch buffer.

### Qwen3-8B attention prefill (Hq=32, Hkv=8, D=128)

| S | Median latency (µs) | Causal useful TFLOPS |
|---:|---:|---:|
| 512 | 968.703985 | 2.221192423 |
| 1024 | 3978.240013 | 2.161338474 |
| 2048 | 15470.591545 | 2.222055665 |

Median of 31 single-kernel CUDA event intervals after eight warm-ups, excluding
allocation, transfers and oracle work. Useful FLOPs count only the lower triangle
including its diagonal: `4 * Hq * D * (S * (S + 1) / 2)`.

### Full-output comparison against `causal_gqa_attention_f64`

| S | Hq/Hkv | D | Output relative L2 | LSE relative L2 |
|---:|---:|---:|---:|---:|
| 1 | 8/2 | 64 | 0 | 7.968856648807594e-8 |
| 17 | 8/2 | 64 | 1.0060560455780485e-7 | 4.16956908370811e-8 |
| 65 | 8/2 | 64 | 1.5285201753863302e-7 | 4.031584045266389e-8 |
| 129 | 16/8 | 128 | 1.8751666190158757e-7 | 4.295745778211652e-8 |
| 512 | 32/8 | 128 | 2.890005562334677e-7 | 5.083447740444676e-8 |

All ten comparisons had `non_finite_count == 0` and passed the `5e-4` relative
L2 limit. Output and LSE guard regions were unchanged. `cuobjdump.exe -elf
-sass` parsed the emitted image successfully with no diagnostics. The complete
release attention suite passed (5 tests, including existing decode coverage):

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-attn-w7"
cargo test --release -p voltasass-kernels-attn -- --nocapture
```

## Wave 6: paged FP16 and INT8-G64

On the Tesla V100-PCIE-32GB (SM 7.0, driver 561.17, CUDA driver API 12060),
FP16 halves the KV payload and INT8-G64 reduces it by 3.88× including scales.
At S=4096 neither paged format beat the historical 125.952005 µs FP32 baseline:
FP16 took 7.3% longer and INT8 took 13.8% longer. At S=32768, FP16 and INT8
reduced latency by 8.6% and 2.0%, respectively, versus the same-run FP32 control.

| S | Format | Splits | Unique KV bytes | Median µs | Effective KV GB/s |
|---:|---|---:|---:|---:|---:|
| 4096 | Contiguous FP32 control | 32 | 33,554,432 | 135.168001 | 248.242422 |
| 4096 | Paged FP16 | 32 | 16,777,216 | 135.168001 | 124.121211 |
| 4096 | Paged INT8-G64 | 32 | 8,650,752 | 143.360004 | 60.342856 |
| 32768 | Contiguous FP32 control | 256 | 268,435,456 | 699.392021 | 383.812580 |
| 32768 | Paged FP16 | 256 | 134,217,728 | 638.975978 | 210.051289 |
| 32768 | Paged INT8-G64 | 256 | 69,206,016 | 685.055971 | 101.022426 |

All rows use Hq=32, Hkv=8, D=128. The median covers stage 1 **and** the
unchanged deterministic FP32 merge: 31 CUDA event intervals on one stream,
after eight warm-ups, excluding allocation, module loading, copies and oracle
work. Effective bandwidth counts each K/V payload once, including both FP16
scales per INT8 row; it excludes the page table, Q, outputs and workspace.
It is not measured HBM traffic. One split covers one logical page. The only
intermediate on device is the 528-byte partial-result record per head/split.

### Accuracy on shuffled physical pages

| S | FP16 output relative L2 | FP16 LSE relative L2 | INT8 output relative L2 | INT8 LSE relative L2 |
|---:|---:|---:|---:|---:|
| 0 | exact +0 | exact −∞ | exact +0 | exact −∞ |
| 1 | 0 | 6.65518e-8 | 0 | 7.38187e-8 |
| 129 | 2.71143e-7 | 6.25702e-8 | 3.67814e-7 | 5.48704e-8 |
| 4096 | 2.61220e-7 | 5.05621e-8 | 2.74125e-7 | 4.58907e-8 |

The oracle consumed the exact decoded input values in logical order. The
129-token case maps logical pages to physical pages `[5,2]`; empty prefixes
pass null input pointers. All nonempty comparisons had zero non-finite values
and all output guards were intact. S=32768 was timed only.

`nvdisasm.exe -b SM70` confirmed both half selectors in `HADD2.F32` (Volta's
half-to-float widening operation) and all four byte selectors of `I2F.S8`.
`cuobjdump.exe -elf -sass` parsed all five CUBINs without diagnostics. The
FP16 loop loads four halves per lane with `LDG.E.64`; INT8 uses `LDG.E`
(32 bits) plus `LDG.E.U16` scales, dequantizing in registers.

**Release test result:** 4 passed, 0 failed, 0 ignored (1 ISA unit test,
1 paged V100 test, 2 existing V100/image tests; 0 doc-tests).
`cargo check --release -p voltasass-engine` also passed.

## Wave 4: contiguous FP32 Split-KV

**Split-KV with 32 splits: 125.952005 µs median for both kernels, 266.406493 GB/s, 20.406503× faster than the Wave 3 unsplit baseline.** Qwen3-8B shape (32 query heads, 8 KV heads, D=128, S=4096); Tesla V100-PCIE-32GB, SM 7.0, Windows driver 561.17, CUDA driver API 12060.

| Path | Stage 1 warps | Median µs | Effective KV GB/s | Speedup vs Wave 3 | Output relative L2 | LSE relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| Wave 3 unsplit | 32 | 2570.240021 | 13.054980 | 1.00× | 1.517e-6 | 1.030e-7 |
| Unsplit, same run | 32 | 2593.791962 | 12.936439 | 0.99× | 1.517e-6 | 1.030e-7 |
| 1 split + merge | 32 | 2578.432083 | 13.013502 | 0.996823× | 1.517e-6 | 1.030e-7 |
| 16 splits + merge | 512 | 190.464005 | 176.172039 | 13.494623× | 3.668e-7 | 3.696e-8 |
| 32 splits + merge | 1024 | 125.952005 | 266.406493 | 20.406503× | 3.176e-7 | 3.455e-8 |

Each split timing is one CUDA event interval around both launches, on one stream, after eight warm-ups (median of 31 intervals). Device allocation, module load, transfers and the reference are excluded. Stage 1 covers 128 tokens per warp with 32 splits; each warp issues one coalesced vector load per K row and one per V row. Stage 2 uses 32 warps to merge in fixed split order. The 32-split workspace is 540,672 bytes.

At S=0 all split counts gave bitwise `+0.0` output and `-inf` LSE with null Q/K/V. At S=1, all gave exact output and LSE relative L2 `7.373e-8`. At S=128, worst output/LSE relative L2 across split counts was `3.103e-7`/`4.482e-8`. The test also checked S=37 with uneven splits, large scores and a 3:1 GQA ratio. Every nonempty comparison had zero non-finites; both tensors passed the `5e-4` relative L2 threshold against the f64 oracle and in pairwise comparisons across split counts 1, 16 and 32. Output guards were intact.

## Wave 3 unsplit baseline

Timing uses 31 single-launch CUDA event intervals on one stream after eight warm-ups, excluding allocation, copies, module loading and the CPU reference. Bandwidth counts the unique FP32 K and V tensors once (`2 × 8 × 4096 × 128 × 4 = 33,554,432` bytes); it is not a measurement of physical HBM traffic. The grid has only 32 one-warp CTAs, and each query head scans its KV prefix independently.

## Accuracy vs. `causal_gqa_attention_f64`

All nonempty cases had `non_finite_count = 0` for both tensors and passed the `5e-4` relative L2 limit. For S=0, both D=64 and D=128 produced bit-exact `+0.0` output and `-infinity` LSE with null Q/K/V pointers. All output guards remained intact.

| Case | Hq/Hkv | D | S | Output relative L2 | LSE relative L2 |
|---|---:|---:|---:|---:|---:|
| Single key | 32/8 | 64 | 1 | 0 | 6.484989574467994e-8 |
| Single key | 32/8 | 128 | 1 | 0 | 7.372493967862207e-8 |
| Equal scores | 9/3 | 64 | 37 | 1.4193232271081317e-7 | 2.93606392340709e-8 |
| Large scores | 9/3 | 128 | 37 | 1.3375949104954656e-6 | 5.283995507461309e-8 |
| Random | 32/8 | 64 | 128 | 3.0386586962400296e-7 | 3.888230608020811e-8 |
| Random | 32/8 | 128 | 128 | 3.102777657213632e-7 | 4.481975580231305e-8 |
| Random | 32/8 | 64 | 4096 | 1.513296308145868e-6 | 9.201686694127767e-8 |
| Random | 32/8 | 128 | 4096 | 1.5165198444853467e-6 | 1.0298052703441596e-7 |

## Reproduce

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-attn-w6"
cargo test --release -p voltasass-kernels-attn -- --nocapture
```

The Rust builders require neither CUDA compiler nor assembler.
