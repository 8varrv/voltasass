# Wave 39: SM70 tree attention and speculative operators

Tree attention improved across all 12 measured shapes on the 250 W Tesla V100-PCIE-32GB. At 32 query heads, 8 KV heads, D=128, 32 nodes and a 512-token prefix, single-launch latency fell from 149.504 to 120.832 microseconds (19.2%). Replay Graph latency fell from 148.480 to 119.808 microseconds (19.3%).

Depthwise convolution and chunked RMSNorm medians were flat at the measured shapes. Paged FP16 compaction replay rose from 7.168 to 8.192 microseconds. Medusa replay improved by 1.024 microseconds at 4096 elements with bias and rose by 1.024 microseconds at 5120. Most small-kernel medians fell on approximately one-microsecond timing increments.

## Latency in microseconds

Each measurement used GPU events around one launch or one replay of a pre-instantiated single-node Replay Graph. Both modes received eight warmups and 31 individually synchronized timing samples. Values are medians from one benchmark run per revision. Both runs used release builds, identical timed launch grids, driver API 12060 and device GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981. The power limit read 250 W. Run-to-run uncertainty was not estimated. Compaction repeatedly applied the same slot schedule to resident buffers after a separate one-pass correctness check.

| Kernel and shape | Single before | Single after | Replay Graph before | Replay Graph after |
|---|---:|---:|---:|---:|
| kv_f32 D=64 Hkv=8 | 7.168 | 7.168 | 6.144 | 6.144 |
| kv_f32 D=64 Hkv=4 | 7.168 | 6.144 | 6.144 | 6.144 |
| kv_f32 D=128 Hkv=8 | 7.168 | 7.168 | 6.144 | 6.144 |
| kv_f32 D=128 Hkv=4 | 6.144 | 6.144 | 6.144 | 5.120 |
| kv_fp16 Hkv=8 | 8.192 | 8.192 | 7.168 | 8.192 |
| tree D=64 N=8 P=128 | 35.840 | 24.576 | 34.816 | 24.576 |
| tree D=64 N=8 P=512 | 119.808 | 75.776 | 118.784 | 74.752 |
| tree D=64 N=16 P=128 | 37.888 | 27.648 | 36.864 | 27.648 |
| tree D=64 N=16 P=512 | 120.832 | 82.944 | 120.832 | 82.944 |
| tree D=64 N=32 P=128 | 43.008 | 36.864 | 43.008 | 35.840 |
| tree D=64 N=32 P=512 | 133.120 | 102.400 | 133.120 | 103.424 |
| tree D=128 N=8 P=128 | 39.936 | 28.672 | 38.912 | 28.672 |
| tree D=128 N=8 P=512 | 132.096 | 81.920 | 130.048 | 81.920 |
| tree D=128 N=16 P=128 | 40.960 | 30.720 | 39.936 | 30.720 |
| tree D=128 N=16 P=512 | 132.096 | 93.184 | 132.096 | 92.160 |
| tree D=128 N=32 P=128 | 48.128 | 40.960 | 47.104 | 40.960 |
| tree D=128 N=32 P=512 | 149.504 | 120.832 | 148.480 | 119.808 |
| depthwise_conv1d_f32 B=8 H=4096 K=3 bias=true shift=0 | 6.144 | 6.144 | 5.120 | 5.120 |
| depthwise_conv1d_f32 B=8 H=5120 K=3 bias=true shift=0 | 6.144 | 6.144 | 5.120 | 5.120 |
| depthwise_conv1d_f32 B=16 H=4096 K=5 bias=true shift=0 | 7.168 | 7.168 | 6.144 | 6.144 |
| depthwise_conv1d_f32 B=8 H=4096 K=3 bias=false shift=0 | 6.144 | 6.144 | 5.120 | 5.120 |
| chunked_rmsnorm_concat_f32 C=3 H=4096 shift=0 | 6.144 | 6.144 | 5.120 | 5.120 |
| chunked_rmsnorm_concat_f32 C=3 H=5120 shift=0 | 6.144 | 6.144 | 6.144 | 6.144 |
| medusa_resblock_silu_f32 n=4096 bias=true shift=0 | 6.144 | 5.120 | 5.120 | 4.096 |
| medusa_resblock_silu_f32 n=4096 bias=false shift=0 | 5.120 | 5.120 | 5.120 | 5.120 |
| medusa_resblock_silu_f32 n=5120 bias=true shift=0 | 5.120 | 5.120 | 4.096 | 5.120 |
| fused_rmsnorm_pair_concat_f32 H=4096 shift=0 | 6.144 | 6.144 | 6.144 | 5.120 |
| fused_rmsnorm_pair_concat_f32 H=5120 shift=0 | 7.168 | 6.144 | 6.144 | 6.144 |

## Implementation and verification

- Tree attention prefetches the next pair of prefix K/V vectors while reducing two independent dot products. Each dot product retains its FFMA and butterfly order. Online softmax consumes tokens in sequence. Immediate offsets address the second row and an odd final token takes the single-token path.
- Contiguous compaction waits for each input on its store and drains both store-address reads before register reuse. Paged compaction interleaves K/V address calculations. Aligned bases use 128-bit transfers across sixteen lanes. Bases offset by eight bytes use all 32 lanes. Both passed bit-exact guarded cross-page checks.
- Aligned three-tap convolution issues six vectors before the first FFMA. Both RMSNorm operators read four shared warp sums with one LDS.128. Scalar RMSNorm dedicates a pair of registers to its output address and waits before reusing the previous store operands. Medusa schedules sign comparisons between absolute-value and exponential-input calculations.
- All four tree tests and both operator tests passed with one test thread. Tree attention peaked at 5.510e-7 relative L2 and 1.561e-6 absolute error against CPU FP64. The four operators peaked at 9.009e-8 relative L2 and 3.380e-6 absolute error. Both suites enforce 2e-6 relative L2 and 1e-5 absolute error limits with guard and finite checks.
- cuobjdump decoded all seven SM70 functions. Resource usage reported zero stack and local memory and the disassembly had no local load or store instructions. Source review traced the store addresses through vector, scalar and grid-stride paths. Vector RMSNorm retains its output base until exit. Depthwise and Medusa wait on the preceding store before rewriting the address.
- Compute Sanitizer memcheck reported zero errors on both serial suites. The final tests covered one-token prefix tails, repeated prefix pairs, forced grid-stride iterations, wide RMSNorm rows and both paged FP16 alignments.
