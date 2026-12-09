# Qwen4 MoE Verify: projection dispatch and GDN filter fusion

Base: `a368e3b78aeb0dd50145ec97ec75e8397d9d06d1`.

The verifier had two avoidable differences from production single-token decode:
small projections lost their N8/W4 dispatch, and each GDN layer launched a
filter per candidate plus a separate convolution-history copy. This change
addresses those costs in the existing Rust → SM70 SASS → CUBIN path.

## Small projections retain the production geometry

The single-token loader already selects N8/W4 kernels for the shapes below.
The previous verifier selected a generic N32/W8 multivector image for them.
For M=2 and M=3, the new verifier uses the existing N8/W4 image with candidate
addressing in grid.z. The source of the arithmetic instructions remains the
single-token kernel. A candidate grid changes activation/output pointers after
the parameter prologue and preserves the kernel body and reduction order.

| Projection, output rows N × input columns K | Old CTAs per Verify call | New CTAs at M=2 | New CTAs at M=3 | Threads/CTA, old → new |
|---|---:|---:|---:|---:|
| QSA K/V, 512 × 2048 | 16 | 128 | 192 | 256 → 128 |
| Shared expert down, 2048 × 512 | 64 | 512 | 768 | 256 → 128 |
| PLE value, 2048 × 2048 | 64 | 512 | 768 | 256 → 128 |
| HC up, 8192 × 256 | 256 | 2048 | 3072 | 256 → 128 |

These are launch dimensions from the code, not measured speedups. The old
multivector kernel shares weights across candidates; the candidate grid instead
provides more independent CTAs and keeps the production schedule. V100 timing
must determine the resulting tradeoff for these small matrices. M=4/5 and large
projections retain the existing multivector/compensated-HMMA dispatch.

HC up has two input pitches: 256 FP32 words for the output HC, and 260 words
when four injection values follow the bottleneck. Both candidate images are
loaded explicitly. The kernel's K and padded-K arguments stay at 256; only the
candidate's input base advances by 260 where required.

The earlier single-token comparison in [Wave 33](wave33_qwen4_moe_opt.md) supports
the choice of geometry. It is not a measurement of this new candidate grid.

## GDN convolution and snapshot use one launch per layer

Each verifier batch contains one known anchor token and one to four draft
tokens, so M is 2 through 5. Previously each of the 30 GDN layers executed:

1. Filter candidate 0 and update the convolution history.
2. Copy that history to `before_conv` for rejection.
3. Filter candidates 1 through M−1 in separate launches.

`gdn_conv4_sequence(M)` now keeps each channel's three history samples and four
weights in registers, filters candidates in order, saves the same post-token-0
history, and writes the final history once. The gate CTA computes all M rows.
Every row retains the existing four-tap FFMA order and SiLU/L2 instructions.
A CTA barrier separates shared-memory normalization for consecutive rows.

| Draft count k | Verify rows M=1+k | Previous filter/copy launches across 30 layers | New launches | Launches removed per Verify call |
|---|---:|---:|---:|---:|
| 1 | 2 | 90 | 30 | 60 |
| 2 | 3 | 120 | 30 | 90 |
| 3 | 4 | 150 | 30 | 120 |
| 4 | 5 | 180 | 30 | 150 |

Graph replay includes these kernel nodes; capturing them does not remove the
device work or the dependency between the old scalar filters. No additional
scratch allocation or per-round host synchronization is required by this change.

### State and numerical contracts

- Raw input tape remains `[M,12288]`; filtered tape is `[M,8192]`;
  beta/alpha and gate rows have pitch 64 FP32 words.
- `before_conv` still contains the history immediately after candidate 0.
  The new final history equals the history after all M scalar filters.
- `gdn_steps_commit1` still commits only recurrent state S1; accepted tails
  still use the existing settle replay. The fusion does not change that policy.
- Gate and convolution CTAs have disjoint output ownership. All 128 threads in
  each convolution CTA take its shared-memory barriers together.
- Snapshot stores use the existing store/read-scoreboard wait before source
  registers are shifted. The image uses the existing 40-register, 512-byte
  shared-memory allocation per CTA.
- QSA causal lengths, PLE history restoration, Top-8 weighted reduction order,
  and MTP cache repair use the existing paths.

## Selection and A/B reproduction

`VOLTASASS_QWEN4_VERIFY` accepts `optimized` (default) or `legacy`. It is read
once by `Qwen4Model::load_with_mtp`; changing the environment after loading does
not alter existing graph policy. Invalid values fail with `InvalidArg`.
`legacy` uses the previous projection and scalar-filter dispatch, which permits
comparison with the same binary, model and benchmark.

On the V100 host, use the existing full-model benchmark. The suite exercises
M=2 through 5 and checks both warmup and timed token sequences against greedy
decode. The extreme benchmark separately covers k=1, k=2 and adaptive MTP.

```powershell
$env:QWEN4_GGUF = 'D:\SASS\models\Qwen4-35B-A3B-IQ4_XS.gguf'

foreach ($mode in @('legacy', 'optimized')) {
    $env:VOLTASASS_QWEN4_VERIFY = $mode
    cargo run --release -p voltasass-engine --example bench_qwen4 -- $env:QWEN4_GGUF `
        2>&1 | Tee-Object "verify-suite-$mode.log"
    if ($LASTEXITCODE -ne 0) { throw "Verify suite failed: $mode" }

    cargo test --release -p voltasass-engine --test mtp_verify_extreme_v100 -- `
        --test-threads=1 --nocapture 2>&1 | Tee-Object "verify-extreme-$mode.log"
    if ($LASTEXITCODE -ne 0) { throw "Extreme benchmark failed: $mode" }
}
Remove-Item Env:\VOLTASASS_QWEN4_VERIFY
```

Compare identical prompts and output lengths under both modes. The main
performance metric is generated decode tokens per synchronized `run.decode`
second, with each run's regular greedy baseline. `run.verify` and `run.draft`
are host timing regions: settle is queued after verification and can finish
during the next draft's synchronization. They are not isolated GPU stage times.
The previous 10.51 ms Verify-region measurement is therefore not a physical
lower bound for this implementation.

## Validation in the implementation environment

- `cargo check --offline -p voltasass-engine -p voltasass-kernels-gemm --all-targets`
  passes.
- `cargo test --offline -p voltasass-engine --test mtp_verify_extreme_v100 --no-run`
  passes, so the existing V100 comparison binary builds.
- 34 existing focused CPU tests pass after the change: `voltasass-verify` 24,
  `voltasass-toolchain` 4, `qwen4_loader` 3, speculative helpers 2, and the GEMM
  emitter regression 1. These exercise CPU references, packing/configuration
  and code generation; they are not GPU execution tests.
- Two independent source reviews found no blocking arithmetic, addressing,
  barrier or state-contract defect.
- A scratch-only emitter probe confirms that both legacy convolution images
  are byte-identical to the base commit (4640 and 4768 bytes), all four new
  sequence images emit with 40 registers and 512 shared bytes, and all five
  candidate shape/pitch images preserve the original 64-register body with
  only six candidate-addressing instructions inserted. No repository test was
  added for this probe.
- `git diff --check` passes.
- V100 execution, full-model token parity and throughput of the new images
  require the target host; this change does not report new GPU speed figures.

Implementation owners are `qwen4.rs` for kernel loading, fixed policy and Verify
dispatch, and `qwen4_ops.rs` for native convolution emission. No external Rust
dependency or public model API was added.
