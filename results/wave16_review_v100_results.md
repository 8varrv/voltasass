# Wave 16 SM70 review on Tesla V100-PCIE-32GB

All 18 external CUBINs matched A on every logical output and both guards. The largest relative L2 error against FP64 was 1.854e-7. The legacy LM head reached **682.6 GB/s** and Wave 16 reached **697.6 GB/s** in the same trace. The HFMA2.F32 probe matched FFMA on one of ten inputs.

## Matched kernel measurements

Each cell with two timings or rates gives **CUDA event / CUPTI device activity** from the same 63 launches. Δ is the difference in median duration from the first row of each group, in microseconds. Negative values indicate shorter duration. Bandwidth counts physical packed codes and FP16 scales. The verification columns count differing logical and guard words against the baseline, then nonfinite logical outputs and overwritten guard words. A supplies its own baseline. Telemetry IDs refer to the shared timing windows below.

### GDN store · 16480 × 5120

16,480 outputs, 1030 CTAs × 128 threads, 43,507,200 packed bytes per launch. B_control and F_refill2 tied at 70.782 µs, 0.063 µs below A.

| Kernel | Variant | CUBIN SHA-256 | Median µs (event / CUPTI) | GB/s (event / CUPTI) | Δ µs (event / CUPTI) | Samples | Bitwise match (logical / guard diffs) | FP64 relative L2 | Nonfinite / guard errors | Telemetry |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| gdn_store | A_original | 56069d9528d4144691360ebaf8ccc2ea6dbb26b0d0c0137e181f592da2e30087 | 75.456 / 70.845 | 576.6 / 614.1 | 0.000 / 0.000 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |
| gdn_store | B_control | 3db98135b2399b3ad5317b9497e4e2b549d64b7c4f9a536e49f0225069dbb0dd | 75.392 / 70.782 | 577.1 / 614.7 | -0.064 / -0.063 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |
| gdn_store | C_control | ce8826e73144303595c7476301f134a1e3fb7689c7c27bf3671755ad9dcf7c8c | 75.488 / 71.038 | 576.3 / 612.4 | +0.032 / +0.193 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |
| gdn_store | D_control | c1f9a5d0c258143ed4b875a621b413ff13d64cb0770193428d8c45b783f51b99 | 75.552 / 70.974 | 575.9 / 613.0 | +0.096 / +0.129 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |
| gdn_store | E_bank | 0541a8f09a9566987bdddfeaf64718b28539cfc70e3499f22abc66bbfe218824 | 76.000 / 71.421 | 572.5 / 609.2 | +0.544 / +0.576 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |
| gdn_store | F_refill2 | 0351e9dfad1233e6d5d26810048e0dc2ece0e6c08d37b2dd5a181d46119ada22 | 75.360 / 70.782 | 577.3 / 614.7 | -0.096 / -0.063 | 63 | yes (0 / 0) | 1.251733496e-7 | 0 / 0 | T1 |

### Paired SwiGLU · 34816 × 5120

17,408 paired outputs, 2176 CTAs × 128 threads, 91,914,240 packed bytes per launch. D_control had the lowest CUPTI median at 135.131 µs (-0.096 µs versus A).

| Kernel | Variant | CUBIN SHA-256 | Median µs (event / CUPTI) | GB/s (event / CUPTI) | Δ µs (event / CUPTI) | Samples | Bitwise match (logical / guard diffs) | FP64 relative L2 | Nonfinite / guard errors | Telemetry |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| paired_swiglu | A_original | 8e1a38bb825cc9843bf0d7942bdf04f4671dd5f0811318985beb897048cb1236 | 139.744 / 135.227 | 657.7 / 679.7 | 0.000 / 0.000 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |
| paired_swiglu | B_control | 8011d4048ee4fabf032895b8919cf1f55446d3b48beb78ec314dc20f4dae821d | 139.936 / 135.387 | 656.8 / 678.9 | +0.192 / +0.160 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |
| paired_swiglu | C_control | 345e2209bb04769003d4c61dccb0a59358ea178c3d7c368cb3145a7ab5fa41e6 | 139.744 / 135.132 | 657.7 / 680.2 | 0.000 / -0.095 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |
| paired_swiglu | D_control | d31f95f3aa4d91551bbb5d489aab003e981e9ff320d51ddf807fd37c74f00a32 | 139.616 / 135.131 | 658.3 / 680.2 | -0.128 / -0.096 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |
| paired_swiglu | E_bank | e511a9271c4ffaf626f8b5499800f313b730eadd4193d58cc425cfd7b1dbdc4a | 139.872 / 135.419 | 657.1 / 678.7 | +0.128 / +0.192 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |
| paired_swiglu | F_refill2 | a7515099ed875645fe45644347aae5072c5e19e2df9eeee8af1cc521bb469693 | 139.744 / 135.291 | 657.7 / 679.4 | 0.000 / +0.064 | 63 | yes (0 / 0) | 1.853667850e-7 | 0 / 0 | T2 |

### Down + residual · 5120 × 17408

5,120 in-place residual outputs, 320 CTAs × 128 threads, 45,957,120 packed bytes per launch. F_refill2 had the lowest CUPTI median at 72.318 µs (-0.351 µs versus A).

| Kernel | Variant | CUBIN SHA-256 | Median µs (event / CUPTI) | GB/s (event / CUPTI) | Δ µs (event / CUPTI) | Samples | Bitwise match (logical / guard diffs) | FP64 relative L2 | Nonfinite / guard errors | Telemetry |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| down_residual | A_original | 48ebb53aa1820dded4ffa9664cd42d80b71bf4ddeedf443700c77af635227569 | 77.120 / 72.669 | 595.9 / 632.4 | 0.000 / 0.000 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |
| down_residual | B_control | a0b88348ca5b70c3312cf64b8eae11ae44f906acc588e225ae0ebcc5728223f7 | 76.960 / 72.477 | 597.2 / 634.1 | -0.160 / -0.192 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |
| down_residual | C_control | 4fea4958fd88f1d773dad23d281d5629bda76caf5a2c95304a77545cd423d02c | 77.120 / 72.574 | 595.9 / 633.2 | 0.000 / -0.095 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |
| down_residual | D_control | c16555c7827d8efed6a249a08e15ef44d31550a202e5fda4b6250d4e9c889b08 | 77.152 / 72.733 | 595.7 / 631.9 | +0.032 / +0.064 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |
| down_residual | E_bank | d649acdd5f5a7b269f93bf5aba30836b5b720fa4d275a8363db11e6d3f80502a | 77.056 / 72.669 | 596.4 / 632.4 | -0.064 / 0.000 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |
| down_residual | F_refill2 | 4f45e437133f803567fbf9c0bc497fbc0f981732826635db38690d557cbe2ae1 | 76.800 / 72.318 | 598.4 / 635.5 | -0.320 / -0.351 | 63 | yes (0 / 0) | 1.472583317e-7 | 0 / 0 | T3 |

## LM head · 248320 × 5120

| Kernel | Variant | CUBIN SHA-256 | Median µs (event / CUPTI) | GB/s (event / CUPTI) | Δ µs (event / CUPTI) | Samples | Bitwise match (logical / guard diffs) | FP64 relative L2 | Nonfinite / guard errors | Telemetry |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| lm_head | K32_N16_W4 | 56069d9528d4144691360ebaf8ccc2ea6dbb26b0d0c0137e181f592da2e30087 | 944.576 / 939.744 | 694.0 / 697.6 | 0.000 / 0.000 | 63 | yes (0 / 0) | 1.262508058e-7 | 0 / 0 | T4 |
| lm_head | K16_N32_W8 | d5a8558b06c81177968625e13d867783b23ebf7cfca8f523293e9f4a218e8c17 | 965.088 / 960.351 | 679.3 / 682.6 | +20.512 / +20.607 | 63 | no (117687 / 0) | 1.289796686e-7 | 0 / 0 | T4 |

Both images read 655,564,800 packed bytes representing the same weights and activations. Wave 16 used 15,520 × 128 and legacy K16 used 7,760 × 256. The K32 image matched the archived Wave 16 LM-head SHA. The K16 SHA matched both the archived pre-Wave-16 LM image and the N32/W8 module emitted by the historical local projection audit executable. The two layouts produced 117,687 different FP32 words across 248,320 outputs. Both passed the independent FP64 gate.

Under this workload, Wave 16 took 20.607 µs less device time (2.15%). The legacy kernel fell 165.7 GB/s short of the historical 848.3 GB/s measured in real-model decode. This comparison measures the combined code-generation and layout difference. The workloads and clock histories differ across publications, so the historical gap cannot be assigned to geometry alone. [Historical trace](bottleneck_gemv_27b.md)

## Clock and power during each timing sweep

Tesla V100-PCIE-32GB, SM70, TCC, driver 561.17, CUDA 12.6, GPU UUID GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981. CUDA ordinal 0 after UUID selection, nvidia-smi index 1. Times are local JST on 2026-12-07. The table gives the first and last in-window telemetry timestamps and observed ranges. The sampler requested a 25 ms interval. Each sweep interleaved its variants under the same clock policy and 150 W power limit. Actual SM frequency varied. A fixed-clock repeat was unavailable because the NVIDIA driver denied the application-clock change. The samples cannot establish identical instantaneous clocks for individual launches.

| ID | Kernel | First–last sample (JST) | Readings | SM MHz | Memory MHz | Draw W | Limit W | °C | Active throttle masks |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| T1 | gdn_store | 22:33:41.026–22:33:41.480 | 12 | 847–1230 | 877 | 152.18–182.11 | 150 | 40–42 | 0x0, 0x4 |
| T2 | paired_swiglu | 22:33:44.434–22:33:44.920 | 12 | 840–1252 | 877 | 151.59–184.4 | 150 | 40–43 | 0x0, 0x4 |
| T3 | down_residual | 22:33:46.459–22:33:46.880 | 11 | 885–1087 | 877 | 151.99–189.96 | 150 | 42–43 | 0x0, 0x4 |
| T4 | lm_head | 22:34:08.012–22:34:08.277 | 7 | 810–1380 | 877 | 111.15–216.94 | 150 | 41–43 | 0x0, 0x4 |

0x0 means no active reason, 0x4 means software power cap. Power draw is sampled board power and can briefly exceed the enforced limit.

## HFMA2.F32 hardware probe

The FFMA control matched the exact FP32 reference in all ten cases. Both cancellation and rounding-direction witnesses returned zero with HFMA2.F32. The above-range C input produced 65,504, and the representable half subnormal 2⁻²⁰ survived. The observations support truncation toward zero on A and C in the tested cases. The q=7 product rounded to the half-precision result. These witnesses rule out replacing ordinary FP32 FFMA with this instruction when FP32 equivalence is required. [Probe JSON](hfma_probe_results.json)

| Case | Expected FP32 | Observed HFMA2.F32 | Observed FFMA | FFMA control | Mixed equals FFMA |
|---|---|---|---|---|---|
| retain_A | 0x3f800800 | 0x3f800000 | 0x3f800800 | pass | no |
| retain_C | 0x3f800800 | 0x3f800000 | 0x3f800800 | pass | no |
| product_q7 | 0x40e03800 | 0x40e04000 | 0x40e03800 | pass | no |
| cancel_A | 0x39800000 | 0x00000000 | 0x39800000 | pass | no |
| cancel_C | 0x39800000 | 0x00000000 | 0x39800000 | pass | no |
| rounding_A | 0x3a400000 | 0x00000000 | 0x3a400000 | pass | no |
| rounding_C | 0x3a400000 | 0x00000000 | 0x3a400000 | pass | no |
| half_subnormal | 0x35800000 | 0x35800000 | 0x35800000 | pass | yes |
| below_half_min | 0x33000000 | 0x00000000 | 0x33000000 | pass | no |
| above_half_max_C | 0x47800000 | 0x477fe000 | 0x47800000 | pass | no |

## Measurement and trace reconstruction

The release-mode Rust runner used the same seeded xorshift generator for every variant of a shape, FP32 activations, integer Q4 codes and finite varying G128 scales. The FP64 oracle decoded the K16 pack independently of K32 repacking, then used the paired gate/up or residual epilogue as applicable. Each output had 32 guard words on either side. Each residual sample received its original input before conditioning. All 18 SHA-256 values matched the supplied manifest. The probe SHA-256 was 9399daa33e55854cd6a02823ac32b756d9866e2ec380dd42771d179555cbb70f. [Rust runner](../crates/voltasass-kernels-gemm/examples/eval_wave16_review.rs)

For each shape, one correctness launch per image preceded 68 rotating rounds. Round r started at variant r modulo the number of variants. Before every measured or warm-up launch, eight K16 paired kernels on the same stream each read an unrelated 91,914,240-byte allocation. Events enclosed just the candidate. The median is the 32nd sorted duration after discarding the first five rounds. The CUPTI trace contained exactly 12,260 kernel records including correctness, conditioning, warm-up and retained samples. Trace reconstruction checked every symbol, grid, block and stream, including each eight-launch conditioning sequence. Small sub-microsecond differences are from a single sweep.

The fixed-size 91.9 MB conditioner follows the historical projection microbenchmark protocol specified for this task. The repository's K32 example instead uses four shape-sized K16 conditioning launches. This distinction matters when comparing absolute durations across reports. [Historical projection protocol](bottleneck_gemv_27b.md) · [K32 example](../crates/voltasass-kernels-gemm/examples/k32.rs)

The original stdout, CUPTI CSV (microseconds) and timestamped telemetry are in the dedicated build directory. [Benchmark log](../target-eval-w16/review.log) · [CUPTI trace](../target-eval-w16/review-trace.csv) · [V100 telemetry](../target-eval-w16/telemetry.csv)

## 250 W Re-measurement

CUDA-event medians in microseconds on the same V100 at its default 250 W limit.

| Kernel | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| GDN store | 63.232 | 63.168 | 63.488 | 63.104 | 63.552 | 63.392 |
| Paired SwiGLU | 118.176 | 118.112 | 118.080 | 118.048 | 118.144 | 117.792 |
| Down + residual | 67.680 | 67.456 | 67.520 | 67.712 | 67.680 | 67.616 |

The 655.56 MB LM head took 785.600 µs at K32/N16/W4 (834.5 GB/s) and 775.968 µs at K16/N32/W8 (844.8 GB/s). Under load the SM ran at 1230–1380 MHz, power peaked at 242.4 W and the active clock-event mask was `0x0`. [250 W sweep telemetry](telemetry_250w_af.csv)
