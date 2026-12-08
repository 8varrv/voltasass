# Rust and SM70 kernel correctness review

Reviewed `D:\SASS` at `7d55e18` with local working-tree changes present. Locations refer to the working-tree source inspected. This was a static review of all eight requested crates. The only file written was this report. No Cargo builds, tests, GPU launches, or benchmarks were run. The examples below are source-derived triggers. Timing-dependent SASS findings describe the missing dependency and the operation that can race.

## High severity

### 1. [HIGH] Stall optimization can issue an instruction before an unmodeled input is ready

- **Location** — `crates/voltasass-toolchain/src/sched.rs:282–289, 445–449, 465–474, 665–730, 779–780`. An example of the unmodeled immediate wide-multiply form is emitted at `crates/voltasass-kernels-attn/src/hmma.rs:9–17`.
- **Trigger** — Call `optimize_control_codes` on `MOV32I R2` with stall 15 followed by an `IMAD.WIDE.U32` immediate form (opcode `0x825`) using `R2` as its multiplicand, then emit and launch the optimized code. `decode_instr` handles register form `0x225` but marks `0x825` unknown. The unknown instruction terminates a block while still belonging to its predecessor's block. It has no recorded register inputs, so the preceding MOV's stall shrinks to one cycle with the default config. The branch that preserves unknown stalls protects the unknown instruction's outgoing delay. Its incoming dependency can read stale `R2`, including when the multiply constructs a device address.
- **Minimal fix** — Keep timing unchanged across the incoming edge of an unknown instruction and preserve enough delay for earlier producers in the same block. Add full operand decoding before optimizing across that form.

### 2. [HIGH] Wait-NOP fusion drops delay required by unrelated fixed-latency producers

- **Location** — `crates/voltasass-toolchain/src/sched.rs:86–91, 539–547, 563–606`.
- **Trigger** — Call `optimize_control_codes_with_config` with `merge_wait_nops=true`, `optimize_stalls=false`, and `enable_reuse_cache=false`. Use a sequence with `LDG R8` on SB0, `MOV32I R10` with stall 1, a NOP with `wait_mask=1` and stall 12, `FADD R11,R10,R10`, then `FADD R12,R8,R8`. The original NOP guarantees the MOV-to-FADD spacing even if SB0 has already completed. Fusion moves the wait to the second FADD and deletes the 12-cycle delay. The first FADD can execute one cycle after the MOV and consume stale data. The dependency walk only checks registers associated with the waited scoreboard.
- **Minimal fix** — Preserve the NOP's timing contribution or retain the NOP whenever the pass cannot prove the shortened schedule satisfies every dependency. Use the wait-field setter when updating the recipient so its other raw control bits survive.

### 3. [HIGH] Device-position paged attention merge walks out of bounds on an empty prefix

- **Location** — `crates/voltasass-kernels-attn/src/splitkv.rs:247–253, 289–294, 314–336`. Stage 1 and the direct path handle the empty position at `crates/voltasass-kernels-attn/src/paged.rs:386–399`. The comparison harness skips stage-plus-merge for this case at `crates/voltasass-kernels-attn/src/paged.rs:839–840, 951–959`.
- **Trigger** — Launch `build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin` and `build_gqa_decode_splitkv_merge_devpos_f32_cubin` in sequence, with `*pos_dev = u32::MAX` as used to encode length zero. Stage 1 computes zero splits and exits. Stage 2 computes the same split count, loads record zero unconditionally, then decrements zero to `UINT32_MAX`. With one workspace record, the first lookahead already reads record one out of bounds. The same merge path serves the INT8 stage 1.
- **Minimal fix** — Branch on zero splits before the first workspace load. Store zero output and negative-infinity LSE using the existing empty-prefix convention.

### 4. [HIGH] Future V rows can inject NaNs into earlier queries in HMMA prefill

- **Location** — `crates/voltasass-kernels-attn/src/hmma.rs:93–115, 241–243, 268–303, 362–363, 388–433`.
- **Trigger** — Build `build_flash_attn_prefill_hmma_cubin` and launch a valid `hq=hkv=1`, `S=2`, `D=64` prefill with zero Q/K, finite `V[0]`, and a quiet NaN in one component of `V[1]`. The causal mask zeroes query 0's probability for key 1. The V staging predicate keeps row 1 because it is inside `S`. Tensor Core `P*V` still multiplies that future-row NaN by zero, contaminating query 0's corresponding output even though its only visible value was finite. The same mechanism applies to a future-row infinity.
- **Minimal fix** — Use an explicitly predicated accumulation for the diagonal tile that skips future V operands, or validate a finite-V precondition at the input boundary and document it on the public builder.

### 5. [HIGH] RoPE rewrites store-address registers before waiting for their reads

- **Location** — `crates/voltasass-kernels-ops/src/lib.rs:839–867, 880–884, 894–918, 924–953, 961–995, 1003–1042`; barrier encoding at `crates/voltasass-kernels-ops/src/emit.rs:102–114`.
- **Trigger** — Launch a RoPE image with aligned buffers, `head_dim=128` and eight threads per head. Each participating thread executes two vector iterations. Its first two stores put their address/data operands under read barriers SB4/SB5. The next iteration overwrites address pairs R28:R29 and R30:R31 before the waits on those barriers, which appear on the later FMUL instructions. The scalar loop repeats the same order with R28/R30 for e.g. `head_dim=18`, eight threads. A delayed store operand read can pick up an address from the next iteration. The existing waits protect the result registers only.
- **Minimal fix** — Wait on SB4/SB5 at or before the first next-iteration instruction that writes either store address or store data. The waits can be attached to the two address calculations.

## Medium severity

### 6. [MEDIUM] Stall optimization underestimates predicate latency for predicated memory instructions

- **Location** — `crates/voltasass-toolchain/src/sched.rs:199–210, 343–359, 409–443, 699–710, 758–762`. The matching SM70 load scheduling constraint is recorded at `crates/voltasass-kernels-attn/src/hmma.rs:101–109` and `crates/voltasass-kernels-attn/src/paged.rs:513–518`.
- **Trigger** — Pass a conservatively scheduled `ISETP` with stall 12 immediately followed by an `@P0 LDG` to `optimize_control_codes`. The predicate read is recognized, but the lookup selects six-cycle `pred_ready` for anything except BRA/EXIT. The default pass shortens 12 to 6. If the predicate just changed from true to false to guard a tail load, the predicated LDG can still see true and execute with a tail address.
- **Minimal fix** — Use a separate latency class for predicate-to-memory issue and keep the qualified delay for predicated LDG/STG and any other affected forms.

### 7. [MEDIUM] Vpack assembly accepts corrupt payloads and invalid physical data

- **Location** — `crates/voltasass-pack/src/vpack.rs:108–124, 135–160, 232–251, 267–281`; GEMV upload in `crates/voltasass-kernels-gemm/src/lib.rs:594–610, 629–645`.
- **Trigger** — Create a valid pack with `quantize_q4s_qpn` and then call `Vpack::from_parts` with its cloned manifest and a payload with a modified code byte. It accepts the stale SHA-256. Replacing the first scale with binary16 `0x7e00` also succeeds and can poison a row's dequantization or GEMV output. Even a recomputed digest leaves the NaN scale admissible, although `pack_q4s_qpn` rejects it. `from_parts` also accepts unsupported format/layout versions, arbitrary layout IDs, and odd logical N under paired layout IDs. A false supported K16/K32 tag can change weight indexing while leaving byte counts unchanged.
- **Minimal fix** — Verify the payload digest against `packed_sha256`, validate supported versions and layout IDs, and enforce layout-specific invariants and positive finite scale bits when reconstructing externally supplied packs. Bind metadata to the trusted artifact if the layout tag crosses a trust boundary.

### 8. [MEDIUM] Non-blocking streams can observe an upload before DMA completion

- **Location** — `crates/voltasass-runtime/src/driver.rs:447–455, 509–536, 742–751`. In-tree launchers already work around it at `crates/voltasass-kernels-hmma/src/lib.rs:53–58` and `crates/voltasass-kernels-gemm/src/lib.rs:643–647`.
- **Trigger** — After setting up a graph that reads a persistent input buffer, update that buffer with `DeviceBuffer::copy_from` from a normal Rust slice, immediately invoke `CudaGraphExec::launch` on a stream returned by `CudaContext::create_stream`, and synchronize the replay stream. For pageable memory, DMA can still be in flight on the default stream when the copy call returns. The replay stream is created with `CU_STREAM_NON_BLOCKING` and has no dependency on the default stream, so the graph can read old input. The reverse dependency also needs ordering when calling `copy_to` on graph output immediately after enqueue. [CUDA Driver API synchronization behavior](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/api-sync-behavior.html) · [CUDA stream management](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__STREAM.html)
- **Minimal fix** — Document the completion and ordering contracts on buffer and graph methods. If `copy_from` is intended to complete the upload before returning, explicitly synchronize the copy stream. Otherwise use the existing pinned upload on the replay stream and preserve its source lifetime.

### 9. [MEDIUM] Embedding lookup rewrites store-address registers before its read barrier clears

- **Location** — `crates/voltasass-kernels-ops/src/lib.rs:1046–1051, 1102–1109, 1130–1138`. Store read-barrier encoding is in `crates/voltasass-kernels-ops/src/emit.rs:102–114`.
- **Trigger** — Launch `build_embed_lookup_devid_f32_cubin` with a single thread, aligned buffers, `token_id=0`, and `hidden_size=8`. The source and destination addresses are recomputed in R22 and R28 on the second vector iteration. The previous `STG` has read barrier 1, but the wait is attached to the following LDG, after R28 has been overwritten. A delayed store can read the next output pointer. The same order occurs in the scalar fallback, for example with a 4-byte-aligned but 16-byte-unaligned output.
- **Minimal fix** — Move the SB1 wait onto the next destination address calculation, before it writes R28:R29. That also keeps the existing wait ahead of the next LDG overwriting its data input.

### 10. [MEDIUM] RMSNorm can turn a finite row into zeros after square overflow

- **Location** — `crates/voltasass-kernels-ops/src/lib.rs:34–41, 61–74, 438–445, 529–554` (generic path), `crates/voltasass-kernels-ops/src/lib.rs:175–184, 250–264, 288–312` (specialized path).
- **Trigger** — Launch `build_rmsnorm_f32_cubin` with one aligned row of four `2e20f32` values, unit gamma, and positive epsilon. The square in the FP32 accumulator exceeds `f32::MAX`. The mean square is infinity, so `RSQ` produces zero and the stored row is zero. The normalized result is approximately four ones and is representable. The vector-specialized and fused paths use the same unscaled squares.
- **Minimal fix** — Accumulate a scaled sum of squares, using a row magnitude in the reduction or a robust fallback for extreme inputs. Keep the epsilon adjustment consistent with the scaling.

### 11. [MEDIUM] Paired GEMV SiLU overflows the exponential on finite negative gates

- **Location** — `crates/voltasass-kernels-gemm/src/lib.rs:373–392`; `crates/voltasass-kernels-gemm/src/kernel.rs:1252–1267, 1327–1329`. A sign-conditioned formulation already exists in `crates/voltasass-kernels-ops/src/lib.rs:721–770, 795–807`.
- **Trigger** — Use `quantize_paired_gate_up` for one pair with K=2, `gate=[-1,0]`, `up=[0,1]`, and group size 128. Pass activation `[90,1e30]` to `run_w4a16_qpn_paired_swiglu`. The gate is `-90` and the up dot is approximately `1e30`. The emitted SiLU evaluates `exp(90)`, which overflows FP32. It then multiplies by a zero reciprocal and stores zero. The expected product is approximately `-7.4e-8`. The two-stage merge uses the same SiLU routine.
- **Minimal fix** — Use the sign-conditioned formula with `exp(-abs(gate))`. For better behavior when EX2 flushes tiny results, multiply the negative gate and up value before applying the exponential where that product is representable, or use an exponent-scaled fallback.

### 12. [MEDIUM] W4A16 HMMA accepts finite QPN weights that overflow its half dequantizer

- **Location** — `crates/voltasass-pack/src/vpack.rs:285–303, 350–380`; `crates/voltasass-kernels-gemm/src/batched.rs:6–14, 34–58, 69–90`; `crates/voltasass-kernels-gemm/src/kernel/hmma.rs:117–144, 324–355`.
- **Trigger** — Quantize a single FP32 weight of `70000.0` with `quantize_q4s_qpn(&[70000.0], 1, 1, 128)`, then call `run_w4a16_qpn_hmma_gemm` with `M=1` and half-precision activation `1.0`. Stored scale `10000.0` and code 15 both pass validation, and Vpack dequantization reports the finite weight `70000`. The odd N selects the general kernel. It multiplies the decoded nibble by the scale in packed FP16 before HMMA, overflowing to infinity, even though the FP32 output can represent the exact represented weight.
- **Minimal fix** — Reject or route packs with any decoded magnitude outside FP16 range at the HMMA boundary. Keep these packs usable by kernels that dequantize to FP32.

### 13. [MEDIUM] Paired split-K merge reads an incomplete last pair for odd N

- **Location** — `crates/voltasass-kernels-gemm/src/kernel.rs:1269–1272, 1299–1320, 1327–1330`. The safe runner rejects the shape at `crates/voltasass-kernels-gemm/src/lib.rs:595–601`.
- **Trigger** — Use the public raw builder `build_w4a16_splitk_merge_f32(2, true)` with N=3, a `[2,3]` FP32 partial buffer, and one FP32 output according to the documented `N/2` sizing. The generated guard compares `2 * gid < N`. Thread 1 passes it, reads elements 5 and 6 for its second pair from a six-element buffer, and stores output index 1 beyond the one-element allocation. The odd stride also misaligns the B64 read for thread 0 on split 1. The safe Rust runner's validation does not cover this raw ABI.
- **Minimal fix** — Document and enforce even N in the emitted paired merge before reading partials. If odd paired shapes should be supported, bound by `gid < floor(N/2)` and use aligned scalar loads for odd split strides.

### 14. [MEDIUM] Device embedding loop can have zero stride for a legal CUDA launch geometry

- **Location** — `crates/voltasass-kernels-ops/src/lib.rs:1046–1051, 1064–1079, 1095–1109, 1130–1138`.
- **Trigger** — Launch `build_embed_lookup_devid_f32_cubin` with `grid.x=4_194_304`, `block.x=1024`, `hidden_size=4`, and aligned live buffers for token zero. The grid-stride increment uses a 32-bit IMAD, so `grid.x * block.x` wraps to zero. Thread zero passes the vector bound and never advances in the copy loop. The per-thread high-half check is for the initial thread ID and does not catch zero stride. This is a legal SM70 X grid/block configuration under the builder's stated one-dimensional contract. [CUDA C++ Programming Guide technical specifications](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#features-and-technical-specifications)
- **Minimal fix** — Compute a wide stride and use overflow-safe loop advancement, or explicitly bound the supported `grid.x * block.x` product and guard the device loop against wraparound.

## Low severity

### 15. [LOW] Core parameter layout silently calculates invalid offsets for public descriptors

- **Location** — `crates/voltasass-core/src/lib.rs:153–159, 204–215`. The stricter CUBIN-side validation is at `crates/voltasass-toolchain/src/cubin.rs:57–63`.
- **Trigger** — Call `layout_kernel_params` with a one-byte first parameter and a second parameter aligned to 3. It returns offset 1 for the second parameter. The bit mask only rounds correctly for power-of-two alignments. A second trigger is a first parameter of size `u32::MAX` followed by a four-byte-aligned parameter. Computing the next offset panics with overflow checks and wraps with checks disabled. The CUBIN emitter rejects these descriptors, but direct public consumers can use the bad offset.
- **Minimal fix** — Apply the same validation to the shared layout function, use checked alignment and size addition, and return a validation error for unrepresentable descriptors.

### 16. [LOW] Control-code constructors can select an un-waitable scoreboard index

- **Location** — `crates/voltasass-core/src/lib.rs:85–96, 123–148`; `crates/voltasass-toolchain/src/isa.rs:57–79`; six-scoreboard tracking at `crates/voltasass-toolchain/src/sched.rs:512–530`.
- **Trigger** — Use `ControlCode { write_sb: 6, ..Default::default() }` with `Instruction::control` on an LDG, or call `Instruction::with_write_sb(6)`, then try to wait before consuming the loaded register. The encoder accepts index 6 even though the only waitable barriers are SB0–SB5. The required bit `1 << 6` is rejected by the wait encoder. Masking it into the six-bit field leaves the consumer unprotected. The same applies to `read_sb=6`.
- **Minimal fix** — Accept indices 0–5 and sentinel 7 in both construction paths. Keep raw instruction decoding available for inspection.

## Coverage notes

- `voltasass-core` and `voltasass-toolchain` — reviewed control fields, opcode and operand decoding, branch relocation, scoreboard transformations, parameter placement and ELF metadata.
- `voltasass-pack` — reviewed logical/physical shape rounding, nibble and scale planes, K16/K32 repacking, binary16 conversion, streaming digest and JSON manifest generation.
- `voltasass-runtime` — reviewed dynamic symbols, context guards, device and pinned allocations, launch argument and stream dispatch, graph capture/replay, loaded-module ownership, registry cache and C ABI. The C ABI's trusted-image and replay-resource lifetimes are stated in `include/voltasass.h:53–56, 80–84`.
- `voltasass-kernels-gemm` — reviewed legacy, intra-/inter-CTA, atomic, compact K16/K32, paired and fused GEMV, indexed MoE, router, and quantized HMMA launch paths.
- `voltasass-kernels-hmma` — traced 16/64/128 tile selection, buffer products, launch geometry, SMEM panels, fragment addressing and output stores. No actionable defect was established specific to this crate's dense FP16 kernels.
- `voltasass-kernels-ops` — reviewed scalar/vector paths, tails, alias-relevant loop dependencies and the device-position ABI.
- `voltasass-kernels-attn` — reviewed contiguous and paged decode, workspace shapes, stage/merge ABI, FP16/INT8 page strides, masked prefill and verification builders.
