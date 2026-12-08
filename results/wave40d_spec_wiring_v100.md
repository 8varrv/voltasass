# Wave 40d · Speculative tree verification on Tesla V100

The release build emitted zero compiler warnings. All six integration tests passed on the Tesla V100-PCIE-32GB with its 250 W limit. Both complete test binaries also passed Compute Sanitizer memcheck, including the model CLI child processes.

## Verification

| Test binary | Release | Full memcheck | Memcheck errors |
| --- | --- | --- | --- |
| `poc_spec_wiring_v100` | 3 passed in 12.72 s | 3 passed in 454.49 s | 0 |
| `spec_models_v100` | 3 passed in 106.58 s | 3 passed in 2799.43 s | 0 |

All fixtures were present. Each run used one test thread. The two binaries ran sequentially. The device UUID was `GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981`, compute capability 7.0, with 32,768 MiB of memory and driver 561.17. The toolchain was Rust/Cargo 1.99.1 and Compute Sanitizer 2024.3.0.0.

| Test | Evidence |
| --- | --- |
| `v100_gpu_tree_verify_runner_e2e_f32_and_paged_fp16` | Greedy IDs from GPU attention matched independent serial FP64 attention at all 16 nodes. The accepted path was `[0, 2, 5, 9, 13]`, with bonus token 116 and four copies. On the accepted path the maximum relative L2 error was 2.914e-7, maximum absolute error 6.974e-7, and non-finite count zero. Contiguous FP32 and cross-page FP16 K and V matched the serial copies bit-for-bit. The same tensor addresses also handled a changed tree topology and alternating slot plans. |
| `v100_aux_hidden_capture_hook_for_dflash2_eagle3` | Layers 2, 16 and 30 captured width-128 states. Five accepted nodes were gathered in path order using both output interfaces. Rollback to four tokens, rejected growth, clear, and a subsequent one-token device-only pass all passed. |
| `v100_qwen3_8b_vpack_suffix_lookahead_k0_fast_path` | Suffix and lookahead matched greedy for all 64 generated tokens on explanation, repetition and code-edit prompts. Both retained the existing 0.90× throughput floor in the final run. |
| `v100_qwen3_8b_vpack_spec_matrix` | N-gram, suffix and lookahead each matched the 64-token greedy sequence on all three prompts. |
| `v100_gguf_qwen38_27b_and_qwen4_35b_bench` | For two prompts and 48 generated tokens, 27B n-gram matched greedy, and 35B n-gram and MTP each matched greedy. |
| `v100_cli_suffix_and_lookahead_json_smoke` | Both 0.6B CLI methods emitted the same 32 token IDs as greedy and included the requested speculative telemetry fields. |

The branching-tree check uses head zero of deterministic attention as a token readout. The real-model checks exercise their existing decoding methods. They establish separate runner-level and model-level parity.

## Runner latency

The warm comparison used 32 query heads, eight KV heads, head dimension 128, 16 nodes, a 128-token prefix, and four contiguous KV copies. Each sample queued 32 attention-and-compaction pairs and synchronized once. Eager and Replay Graph alternated order between rounds on the same buffers. The table reports the median of seven measured rounds per mode after one warm-up round.

| Warm metric, µs per attention-and-compaction pair | Eager | Replay Graph | Reduction |
| --- | ---: | ---: | ---: |
| Host submission | 4.934 | 3.831 | 22.4% |
| Completed GPU work, measured by host wall clock | 36.513 | 36.356 | 0.4% |

The host saved 1.103 µs per pair. Completed latency differed by 0.157 µs, too little to establish a material end-to-end speedup on this workload.

Before editing, the original eager runner measured 59.39 µs for attention, 8.19 µs for contiguous compaction and 13.28 µs for paged compaction in a single diagnostic run. The final first-use timed calls measured 49.79, 84.99 and 64.51 µs respectively. These individual measurements have different staging and capture boundaries. The controlled warm measurements above isolate submission mode.

## Implementation and review

- The three `enqueue_*_dev` entry points submit on the runner stream. Captured executables are keyed by operation, every tensor and metadata address, launch dimensions, and attention scale bits. Repeated metadata uses retained pinned staging and stable device destinations. Alternating resident metadata uses stream-ordered device copies. The warm device path uses stack masks and performs no explicit allocation, timer creation, or host synchronization. This property was verified by source inspection.
- The executable cache and each metadata cache hold up to 32 entries. Cold metadata and capture can allocate. Metadata eviction drains the stream before pinned storage is released. The caller owns the page-table validity contract on the asynchronous paged path. Its synchronous convenience wrapper validates referenced physical page IDs.
- The host callback adapter pools device tensors and pinned input storage. Its CPU predictor, returned owned vectors and event-timed compatibility methods retain host synchronization and allocation costs. The device enqueue methods provide the asynchronous production path.
- Auxiliary capture reserves host, device and pinned storage per layer and can share the target producer stream. Full device records use an ordered D2D transfer. Short records use the bounded device copy kernel. CPU readback is lazy. Reusable output slices support allocation-free gathering. Host upload staging waits before overwriting storage still in use. Logical rollback and reset invalidate discarded records without resizing device buffers.
- The review traced warm hits, metadata replacement, changed topology and slots, capture failure cleanup, staging lifetime through error and callback unwinding, partial captures, and rollback boundaries. During verification two new fixture vectors inferred FP64 for FP32 transfers. Both were explicitly typed and the full suites reran. One early unsanitized 8B run fell below the throughput threshold on the explanation prompt. The original assertions passed in the final runs.

## Reproduction

Run from `D:\SASS` in PowerShell with the listed model files installed. The commands build the two requested release test binaries and exercise them serially.

```powershell
$env:CUDA_VISIBLE_DEVICES = 'GPU-dc5ebc78-a42b-de12-1fa8-420c1581e981'
cargo test --release --target-dir target-w40d -p voltasass-engine --test poc_spec_wiring_v100 --test spec_models_v100 --no-run
$wiring = (Get-Item target-w40d/release/deps/poc_spec_wiring_v100-*.exe).FullName
$models = (Get-Item target-w40d/release/deps/spec_models_v100-*.exe).FullName
& $wiring --test-threads=1 --nocapture
& $models --test-threads=1 --nocapture
compute-sanitizer --tool memcheck --target-processes all --error-exitcode 88 $wiring --test-threads=1 --nocapture
compute-sanitizer --tool memcheck --target-processes all --error-exitcode 88 $models --test-threads=1 --nocapture
```

The final power-limit query read 250.00 W. The temporary `D:\SASS\target-w40d` directory was removed after recording the results.
