# Wave 37A · FP32 multivector K32 GEMV on SM70

All three kernels process M = 1–8 in one launch and one weight pass. Every compared output matched the corresponding serial K32 GEMV bit for bit. HC down at M=4 took 15.360 µs, compared with 14.336 µs for one serial row and 48.128 µs for the four-row compensated HMMA projection.

## V100 kernel timings

M columns give **multivector FP32 / compensated HMMA** in microseconds per batch. The serial column gives measured latency for one row of the existing matching K32 kernel. N counts projection rows before the paired epilogue. The last row also covers a 17,408-wide intermediate with two 17,408-row matrices.

| Projection N × K | Serial M=1 | M=1 | M=2 | M=3 | M=4 | M=5 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 HC down 260 × 8192 | 14.336 | 10.208 / 41.984 | 11.264 / 41.984 | 13.344 / 43.008 | 15.360 / 48.128 | 19.456 / 51.200 |
| GDN QKV 12288 × 2048 | 24.608 | 33.792 / 51.200 | 39.936 / 52.224 | 46.080 / 52.224 | 54.272 / 53.248 | 75.776 / 55.296 |
| LM head 248320 × 2048 | 318.464 | 416.768 / 746.496 | 513.024 / 747.520 | 652.288 / 752.640 | 804.896 / 758.784 | 1294.336 / 814.080 |
| 27B QKV 12288 × 5120 | 50.176 | 71.680 / 108.544 | 99.328 / 108.544 | 122.880 / 111.616 | 146.432 / 114.688 | 196.608 / 118.784 |
| Paired SwiGLU 17408 × 5120 | 60.416 | 80.896 / 142.336 | 122.880 / 143.360 | 155.648 / 146.432 | 182.272 / 150.528 | 229.376 / 157.696 |
| Paired SwiGLU 34816 × 5120 | 111.616 | 142.336 / 245.760 | 211.968 / 247.808 | 268.288 / 252.928 | 313.344 / 261.120 | 442.368 / 269.312 |

The 260-row HC projection was faster than compensated HMMA at every measured M. On the LM head the multivector kernel was faster at M=2 and M=3, and compensated HMMA was faster at M=4 and M=5. At M=5 the LM head took 1,294.336 µs, about 19% below five times the measured single-row latency. That serial multiple is an estimate.

Measurements used deterministic synthetic packed 4-bit weights, positive finite FP16 group scales, and distinct FP32 activation rows. Each entry is the median of 11 single-launch CUDA-event samples after three warmups on one stream, with fixed resident device buffers. HMMA received a prepared FP16 high plane and a rounded FP16 residual plane. HC and paired GEMV timings include the nonlinear epilogue. The HMMA timing covers the projection alone. Transfers, activation conversion, allocation and module loading are outside the event interval.

## Arithmetic and coverage

- The plain kernel reproduces the standard N32/W8 serial GEMV. Paired SwiGLU reproduces the N16/W4 serial kernel, including the sign-conditioned exponential. Both preserve the four FP32 dot accumulators, scale FFMA order, group permutation and CTA reduction order.
- The N4/W8 HC kernel maps 256 threads to four rows and 64 G128 groups. Each thread produces four K32 dot products per activation vector. Shared memory holds the dots and group scales while 64 threads replay the N8/W4 serial kernel’s FP32 scale accumulations and reduction tree. Rows 0–255 use SiLU(dot/4). Rows 256–259 use dot/4.
- On all measured shapes, maximum absolute error and relative L2 error against serial were both **0**. Additional cases covered M=1–8 on plain and paired 34 × 133 with contiguous, unpadded activations, M=6–8 on aligned 128 × 2048, and M=1–8 on HC 256 × 8192. HC 260 × 8192 also exercised the four linear rows.
- The near-tie witness used unit group scales. Row 0 selected activation 1.0 plus 0.0001, and row 1 selected 1.0003. Serial GEMV and M=2 multivector both returned [1.0001, 1.0003], choosing row 1. Live single-plane FP16 HMMA returned [1.0001, 1.0], choosing row 0. The timing table used compensated HMMA.

## Machine code

CUDA 12.6.77 cuobjdump decoded all 24 specialized images. Each contains FFMA, zero LDL or STL, and zero HMMA. Each G128 path has one LDG.E.U16 scale load and four LDG.E.128 code loads, one for each K32 panel, independent of M. The plain and paired images contain mutually exclusive paths for aligned K and logical-K tails. FP16 operands occur in weight decoding and scale conversion. Activations enter FFMA as FP32.

| Per-thread register count | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All three kernels | 82 | 98 | 114 | 126 | 142 | 158 | 174 | 186 |

Static shared memory per CTA is 1,024 × M bytes for plain, 512 × M for paired, and 1,024 × (1 + 4M) for HC. All images use zero dynamic shared memory.

## Reproduction

Tesla V100-PCIE-32GB, driver 561.17, power limit 250 W. The benchmark and suite selected GPU UUID GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
$env:CARGO_TARGET_DIR = 'D:/SASS/target-w37a'
cargo run --target-dir target-w37a --release -p voltasass-kernels-gemm --example wave37a_multivec
cargo test --target-dir target-w37a --release -p voltasass-kernels-gemm -- --test-threads=1
~~~
GPU parity comparison covered 60 shape/M combinations and 4504104 output values.
The serial release suite passed all 13 tests (9 library, 2 GEMV integration and 2 HMMA integration).
