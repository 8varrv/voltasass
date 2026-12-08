# Wave 18A · GDN recurrence and FFN throughput on V100

**The 3 MiB recurrent-state write triggers the slowdown, and evict-first weight loads on the following mixer-output GEMV allow it to persist into the FFN.** Switching that projection to normal eviction reduced the real-model paired SwiGLU gap from 13.759 to 0.146 µs before any norm changes. The final build reached **52.298 / 52.253 tok/s**, reproduced every Wave 17 token ID, and passed all 25 engine tests.

## Fixed-input causal experiment

The standalone Rust example runs in about two seconds after compilation and needs no checkpoint. Every timed launch uses one paired SwiGLU function, one weight address, fixed finite FP32 activations and one output address. Four conditioning launches read a separate 91.91 MB allocation. The example rotates case order, discards 16 rounds and retains 80 CUDA-event samples per case. Predecessors execute on the same stream before the start event. [Diagnostic source](../crates/voltasass-engine/examples/bench_gdn_ffn.rs)

| Predecessor | Paired SwiGLU median, µs |
|---|---:|
| None | 116.736 |
| Recurrence, full 768 CTAs | 133.760 |
| Same recurrence, only the vector state store predicated off | 117.920 |
| Recurrence, 1 / 192 / 384 CTAs | 116.160 / 119.296 / 122.464 |
| Full recurrence with GPU-scope state load and store | 134.080 |
| Full recurrence with explicit strong SYS state load and store | 133.344 |
| Full recurrence with evict-first state store / both state operations evict-first | 137.376 / 136.992 |
| GDN gated RMSNorm / full-attention Q gate | 116.320 / 116.256 |
| Full recurrence then Q gate | 134.016 |
| Empty 768×256 CTA launch / empty 48×128 with 16 bytes shared | 116.288 / 116.384 |

Predicating off a single store retains the state read, arithmetic, warp reductions, grid, scalar output store and probe inputs. The original state instructions use the emitter's default ordering with SYS scope. Strong ordering is a separate encoding. Weight alignment, activation values, changing shared-memory requirements and profiler overhead are unnecessary to reproduce the effect. The Q gate also fails to clear it in isolation. [Probe output](../target/wave18a-probe-normal.log) · [Memory instruction encodings](../crates/voltasass-toolchain/src/isa.rs)

A second crossover changed only the cache hint for code loads in the intervening 5120×6144 mixer-output projection. The FFN retained its original evict-first loads throughout.

| Predecessor before fixed paired SwiGLU | Evict-first mixer output, µs | Normal-eviction mixer output, µs |
|---|---:|---:|
| Mixer output alone | 116.320 | 117.280 |
| Recurrence then mixer output | 132.960 | 117.856 |
| Within-build cost of preceding recurrence | **16.640** | **0.576** |

These interventions establish the software cause and recovery. Dirty L2 lines and their displacement are consistent with the store-size dependence and cache-hint crossover. The relative contributions of dirty-line occupancy, HBM writeback and read/write turnaround remain unresolved. The driver denied hardware-counter access with `ERR_NVGPUCTRPERM`. [Evict-first run](../target/wave18a-probe-ef.log) · [Normal-eviction run](../target/wave18a-probe-normal.log) · [Counter result](../target/wave18a-counter-detail.log)

## Real-checkpoint CUPTI results

Means below cover the two decode steps after five prompt IDs in each eager trace. Each FFN column contains 96 GDN and 32 full-attention observations. All three captures used the same model, prompt and three-output command. The middle column isolates the projection policy. [Fresh Wave 17 control](../target/wave18a-control-trace.csv) · [Cache change alone](../target/wave18a-selective-trace.csv) · [Final trace](../target/wave18a-final-trace.csv)

| Kernel and layer group | Control, µs | Cache change alone, µs | Final, µs |
|---|---:|---:|---:|
| Mixer output, GDN / full | 25.957 / 25.046 | 30.072 / 25.165 | 30.421 / 25.732 |
| Paired SwiGLU, GDN / full | 127.664 / 113.905 | 111.776 / 111.629 | 112.545 / 112.500 |
| Down + residual, GDN / full | 70.080 / 65.951 | 62.669 / 62.811 | 63.324 / 63.488 |
| GDN input, layer index modulo 4 in {1,2} / equal to 0 | 60.743 / 58.049 | 56.477 / 56.593 | 57.740 / 57.752 |

Weighting the three signed gaps by 48, 48 and 32 layers gives **+0.945 ms/token** in the fresh control and **−0.006 ms/token** in the final trace. The GDN mixer output absorbs 4.464 µs more per layer in the final build. Layer zero follows the previous token's head. Excluding it from the modulo-zero group gives 58.019 µs in the control and 57.782 µs in the final build.

The dispatcher selects normal eviction only for the plain 5120×6144 projection. The norm change reuses the recurrence's scoreboard-scheduled butterfly reduction and loads the four warp sums with one aligned, 16-byte uniform shared load. It preserves their pairwise FP32 addition order. In matched standalone CUPTI runs, gated RMSNorm fell from 3.008 to 2.848 µs median across 160 retained launches. The Q gate control measured 2.112 and 2.111 µs. [Dispatcher](../crates/voltasass-kernels-gemm/src/lib.rs) · [Norm implementation](../crates/voltasass-engine/src/hybrid_ops.rs) · [Original norm](../target/wave18a-norm-old.csv) · [Updated norm](../target/wave18a-norm-new.csv)

## End-to-end verification

| Graph decode | Capital, tok/s | GPU, tok/s |
|---|---:|---:|
| Published Wave 17 | 48.751 | 48.719 |
| Fresh pre-change control | 49.179 | 49.135 |
| Final, run 1 | 52.274 | 52.282 |
| Final, repeat | **52.298** | **52.253** |

The repeat saved 1.391 / 1.388 ms per token against published Wave 17 and 1.213 / 1.214 ms against the fresh control. All eight raw ID arrays matched Wave 17 across greedy, graph, adaptive and profile modes, covering the same 32 and 48 output IDs in each mode. Graph launch counts were 32 and 48. All 109 telemetry samples between the first prompt and final output reported 250 W limit, 1380 MHz SM, 877 MHz memory and zero clock-event mask. Peak sampled draw was 232.24 W. Sampling cannot resolve microsecond clock transients. [Wave 17 IDs](../target/wave17-hybrid.log) · [Control](../target/wave18a-control-bench.log) · [Run 1](../target/wave18a-final-bench.log) · [Repeat](../target/wave18a-confirm-bench.log) · [Telemetry](../target/wave18a-bench-telemetry.csv)

All 25 release engine tests passed. The separate real-weight recurrence check recorded maximum relative L2 errors of 1.480×10⁻⁷ for state and 2.467×10⁻⁷ for output against FP64, with zero nonfinite values. [Release tests](../target/wave18a-final-tests.log) · [Recurrence check](../target/wave18a-recurrence.log)

```powershell
cargo run --release -p voltasass-engine --example bench_gdn_ffn
cargo test --release -p voltasass-engine
cargo run --release -p voltasass-engine --example bench_hybrid -- D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf
```
