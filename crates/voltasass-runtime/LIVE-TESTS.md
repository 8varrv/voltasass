# Local runtime verification

## Release: 100-kernel CUDA graph replay

Tesla V100-PCIE-32GB (SM 7.0, CUDA Driver API 12060, ordinal 0), Windows x86-64:

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-runtime-w6"
cargo test --release -p voltasass-runtime -- --nocapture
```

| Median over 51 alternating pairs | 100 eager launches | One 100-node graph replay | Speedup |
|---|---:|---:|---:|
| Stream elapsed (`CudaTimer`, CUDA events) | 381.952 µs | 160.768 µs | 2.38× |
| Host enqueue (`Instant`, excludes completion wait) | 258.500 µs | 44.500 µs | 5.81× |

Both paths execute the same single-thread increment kernel 100 times on a
non-blocking stream. Capture left the counter at zero; the first replay
produced exactly 100. After warming both paths and timing 51 pairs the counter
was exactly 10,400. The event interval includes gaps in stream execution;
the host interval measures submission separately. Neither includes registry
loading, graph capture or instantiation. These timings measure launch overhead
on this machine, not full-model decode throughput.

```text
unit: 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
live: 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.25s
docs: 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

`kernel_registry_checks_manifest_and_reuses_handle` rejected a modified CUBIN,
incorrect register count and conflicting dispatch key. `graph_replay_100_kernels`
checked that a failed capture did not populate the cache, a changed bucket
missed, and a hit skipped the capture callback. The test CUBIN is included
alongside its PTX in `tests/fixtures`; rebuild there with CUDA 12.6.85
`ptxas -arch=sm_70 -v increment.ptx -o increment.cubin`.

The extended C17 smoke consumer also compiled with MSVC `/std:c17 /W4 /WX`
and ran against the release DLL:

```text
C17 DLL query: Tesla V100-PCIE-32GB, ordinal 0, 34210971648 bytes, graphs supported
```

For Rust plan creation, pass the release manifest's `KernelRecord` and CUBIN
to `KernelRegistry::register`. Select the entry by dispatch key with `get`;
on the decode path, `GraphBucketCache::get_or_capture` reuses its executable.
Use a cache per stable binding set: CUDA captures pointer **values**. Retain
the backing allocations and modules until the last replay completes.
The C ABI retains its explicit-kernel mode; `vs_plan_get_kernel_info` reports
that plan's observed SHA-256 and resources, not verification against an
external release manifest.

## Earlier eager-mode baseline

Windows x86-64, NVIDIA display driver 561.17, CUDA Driver API 12060.
The target has 34,210,971,648 bytes of driver-visible memory, 80 SMs and
98,304 bytes of shared memory per SM. `nvidia-smi` reports the V100 at index 1
(PCI `00000000:3F:00.0`) and the RTX 3080 at index 0. CUDA's default enumeration
returns the V100 at ordinal 0 on this machine; with `CUDA_DEVICE_ORDER=PCI_BUS_ID`
the same discovery test selected it at ordinal 1.

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-runtime"
cargo test -p voltasass-runtime -- --nocapture
```

```text
   Compiling voltasass-runtime v0.1.0 (D:\SASS\crates\voltasass-runtime)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.64s
     Running unittests src\lib.rs (target-runtime\debug\deps\voltasass_runtime-9264ef0f25591f4b.exe)

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

     Running tests\live.rs (target-runtime\debug\deps\live-0757f4ea9e4c3aad.exe)

running 5 tests
test abi_rejects_invalid_headers_and_nulls ... ok
test c17_layouts ... ok
CUDA driver API version 12060: DeviceInfo { ordinal: 0, name: "Tesla V100-PCIE-32GB", sm_major: 7, sm_minor: 0, total_mem_bytes: 34210971648, multiprocessor_count: 80, max_shared_per_sm: 98304 }
test sm70_discovery ... ok
test abi_context_lifecycle ... ok
test primary_and_borrowed_round_trip ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.22s

   Doc-tests voltasass_runtime

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

`tests/c17_smoke.c` was also compiled using MSVC `/std:c17 /W4 /WX`, linked to
`voltasass_runtime.dll.lib`, and run against the Rust DLL:

```text
C17 DLL query: Tesla V100-PCIE-32GB, ordinal 0, 34210971648 bytes
```

These checks cover the runtime and C ABI, not numerical qualification of a
GEMM kernel. The PoC plan API expects a caller-qualified SM70 CUBIN using
the `vs_gemm_v1` convention documented in `include/voltasass.h`.
