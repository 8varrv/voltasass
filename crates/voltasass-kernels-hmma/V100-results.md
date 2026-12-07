# Native SM70 HMMA GEMM: Tesla V100-PCIE-32GB

**Wave 5: 58.05 useful TFLOPS at 2048³ and 75.02 at 4096³**, using the median of five independent runs. The 4096³ result is 67.0% of the specified 112 TFLOPS peak; the 90–100.8 TFLOPS goal was not reached.

| Shape | Wave 3 TFLOPS | Wave 4 TFLOPS | Wave 5 median µs | Wave 5 TFLOPS | Range of five run medians |
|---|---:|---:|---:|---:|---:|
| 2048³ | 25.811101468 | 55.738260477 | 295.935988 | 58.052652789 | 53.60–58.25 |
| 4096³ | — | 73.786546562 | 1831.936002 | 75.023883661 | 67.28–76.92 |
| 8192×4096×4096 | — | — | 3724.287987 | 73.806834466 | 72.06–75.94 |

Each run used five warmups and the median of 15 single-launch CUDA event timings per shape. All benchmark outputs were checked. Clocks were not locked and the V100 was capped at 150 W. The 4096³ historical improvement is small relative to run-to-run variability. A Wave 4 rerun at the start of this session measured 50.99 / 67.18 TFLOPS at 2048³ / 4096³.

### What changed in Wave 5

Wave 4 already had an XOR-swizzled shared layout and issued adjacent HMMA steps with operand reuse. Its first two within-panel K8 transitions issued six LDS instructions into the *current* fragment registers and immediately waited for them. Wave 5 instead loads next-K8 B into an alternate pair of tuples while issuing current HMMA. After both K4 halves consume an A row, its slot is refilled with **a different row of the next K8**. This rotation permits lookahead at every K8 boundary without displacing the 64 accumulators or four global-load tuples. Each of the 256 HMMA instructions per K32 uses stall 2 and two typed source-reuse bits; both disassemblers confirm both `.reuse` operands. The block still uses 128 registers/thread and 32 KiB shared, allowing two blocks/SM by resource count.

The bank test traces the integer address instructions in the emitted program, not just the intended permutation. Across the prologue and two panel iterations, all eight warps and all 32 lanes were checked: **2,112 eight-lane vector transactions, zero conflicting words**. Repeated reads of the same word are broadcasts. Hardware stall/bank counters were unavailable (`nvprof`: `ERR_NVGPUCTRPERM`), so this is an address proof, not a claim of zero measured Tensor Core stalls. Another utilization limit is grid size: 2048³ has only 256 CTAs across 80 SMs, versus 1,024 CTAs at 4096³.

Timing experiments informed the choice: disabling source reuse in a rolling schedule reduced 4096³ to ~49 TFLOPS; a verified 64×64×32 double-buffered candidate reached only 46.06. Specializing the K stride and expanding the loop to two panels did not consistently beat the single-panel code. An experimental 128×256×32 kernel failed the random 1024³ accuracy test and was discarded. The retained path uses the original public API and eligibility rules.

### Wave 4 historical measurements

| Shape | 64×64×16 baseline µs | Baseline TFLOPS | 128×128×32 µs | New TFLOPS | % of 112 TFLOPS |
|---|---:|---:|---:|---:|---:|
| 2048³ | 669.695973 | 25.653236493 | 308.223993 | 55.738260477 | 49.8% |
| 4096³ | 4526.080132 | 30.366000927 | 1862.655997 | 73.786546562 | 65.9% |

Both columns use five warmups followed by the median of 15 individual `CudaTimer` launches; useful TFLOPS = `2*M*N*K / (median_us * 1e6)`. Upload, module load and download are excluded. Wave 3 originally reported **665.600002 µs / 25.811101468 TFLOPS** at 2048³ with 21 samples. The GPU had a 150 W power limit; no clocks or power settings were changed. All benchmark elements matched −256 (2048³) or −512 (4096³) exactly.

For `M,N` divisible by 128 and `K` divisible by 32, eight warps form a 2×4 array of 64×32 output regions. Each thread owns 64 FP32 accumulators; 128 declared registers and 32 KiB shared per 256-thread block fit two CTAs/SM by resource count. `LDG.E.128` fetches the next K32 panel while the current one is consumed. `STS.128` publishes it to the opposite 16 KiB stage; an XOR permutation maps eight-lane vector transactions to separate banks (or identical broadcast addresses). Near the end of the panel, the LDG registers become the final K8 fragments, freeing the main fragment registers to preload the next stage. The original 64×64 and 16×16 kernels handle the other supported shapes.

CUDA 12.6 `cuobjdump.exe -elf -sass` and `nvdisasm -b SM70` parsed all three kernels without errors and showed the four `HMMA.884.F32.F32.STEP` variants, vector global/shared operations and `BAR.SYNC`.

## Fragment mapping measured on hardware

For physical lane `l`, quad-pair `q=(l>>2)&3` owns an independent 8×8 product. In `.ROW, .COL` mode, a source lane supplies one A row and one B column, each numbered `(l&3) + 4*(l>>4)` within its quad-pair. Four consecutive K values occupy low/high halves of the first register, then low/high halves of the second. For STEP `s=0..3`, the destination pair contains columns `c,c+1` of row `r`, where:

```
r = (l&1) + 4*(l>>4) + 2*(s&1)
c = (l&2) + 4*(s>>1)
```

A separate raw-register kernel isolated every FP16 slot in every lane on each operand in turn. The other operand contained 128 distinct signed odd integers. The kernel stored its eight destination registers per lane directly, without the GEMM tile addressing or scatter. **All 65,536 output registers matched exactly.** The GEMM places the four quad-pairs in a 2×2 array, at row offset `8*(q>>1)` and column offset `8*(q&1)`.

## End-to-end accuracy

Against `gemm_f64_from_f32`, decoding the actual input bits with `f16_to_f32`. Both 16³ identity/signature probes (identity on either side) were exact. Deterministic synthetic inputs gave:

| M × N × K | Max absolute error | RMS error | Relative L2 error | Non-finite count |
|---|---:|---:|---:|---:|
| 16³ | 4.6193599700927734e-7 | 9.766481269542277e-8 | 7.936056761851368e-8 | 0 |
| 64³ | 4.990026354789734e-6 | 5.249278116759513e-7 | 1.996664730967124e-7 | 0 |
| 128³ | 1.2354925274848938e-5 | 1.1254700667903096e-6 | 2.993320829533259e-7 | 0 |
| 256³ | 2.9428862035274506e-5 | 2.4057279609334967e-6 | 4.497078738174613e-7 | 0 |
| 1024³ | 0.00018662057118490338 | 1.0589043919670689e-5 | 9.937368040250228e-7 | 0 |
| 256 × 384 × 32 | 3.1907111406326294e-6 | 2.362799884912167e-7 | 1.2546890033333823e-7 | 0 |
| 128 × 256 × 96 | 8.64535104483366e-6 | 8.173829296649521e-7 | 2.4641785226293713e-7 | 0 |

Wave 5 reproduced the accuracy table above, including zero non-finite outputs at 128³, 256³ and 1024³. CUDA 12.6 `cuobjdump.exe -elf -sass` and `nvdisasm -b SM70` parsed all three shipped kernels without errors. Reproduction on the live SM 7.0 device (80 SMs), **3 tests passed**:

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-hmma-w5"
cargo test --release -p voltasass-kernels-hmma -- --nocapture
```
