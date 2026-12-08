# Wave 23A · SM70 non-GEMV stall and scoreboard audit

All 44 release tests passed on the V100. All 45 final CUBINs inspected with `nvdisasm -c -hex` and `cuobjdump -elf -sass` disassembled without errors. The largest reduction in a single requested image was 444 static encoded stall cycles in the D256 gated merge.

Each total sums bits 41–44 of the high instruction word once per 16-byte instruction in the kernel's ELF text section, including alignment NOPs, alternate paths and one copy of each loop body. The baseline came from the emitters before editing. These counts measure the encoded schedule. Runtime speedup was outside this correctness run.

| Kernel | Before → after | Schedule change |
|---|---:|---|
| `gdn_state_recurrence` | 862 → 758 | Issue four state scales together, then accumulate the K dot in component order. Issue four independent state updates before the ordered Q dot. Wait for state and gates on the first scale, K on the first dot, V on subtraction and Q on the second dot. Keep six cycles into SHFL. |
| `gdn_conv4_l2_gates` | 2036 → 1879 | Overlap thread and CTA special-register reads. Replace the five-load wait on accumulator initialization with per-tap waits on the four ordered FMAs. Schedule independent adds and constants in the shared RMS reduction. |
| `gdn_gated_rmsnorm` | 1001 → 752 | Use the same coordinate and reduction schedules. Overlap weight and gate loads on SB0/SB1 and wait at their respective consumers. |
| `qwen_qkv_norm_rope_append` | 3250 → 2956 | On both CTA paths, issue both head-half loads before the square and ordered FMA, with separate waits. Use the revised shared RMS reduction. Capacity 2048. |
| `hybrid_embedding_pos` | 396 → 243 | Overlap coordinate reads, then compute the publishing predicate and next position while the embedding load is outstanding. Wait on the vector store. |
| `qkv_prep_paged_fp16_devpos`, QK norm off | 1398 → 1288 (128 tokens/page), 1490 → 1380 (127) | Overlap sin/cos loads on separate scoreboards. Issue the two independent sine products first, then the pair of cosine FMAs. |
| Same, QK norm on | 2118 → 1898 (128), 2210 → 1982 (127) | Also overlap the two gamma loads and issue the independent inverse-RMS products before consuming gamma. Preserve FP16 store conversion and both quotient paths. |
| `rmsnorm_f32` | 1988 → 1720 | In the register-cached wide paths, issue independent stripe FMAs and the first set of normalization multiplies one cycle apart. Reserve spacing for reduction entry and the final vector store. Shorten the block reduction's pairwise adds around the reciprocal. |
| `residual_add_rmsnorm_f32` | 2410 → 2142 | Same wide-path changes, retaining six cycles from the last residual add to the vector sum store and its read scoreboard. |
| `gqa_decode_paged_fp16_gqa4_devpos_stage1` | 1076 → 1062 | In both tile fills, calculate the shared address while K/V are in flight and wait for K at its STS and V at its STS. Keep the STS read barrier before BAR.SYNC. |
| `gqa_decode_splitkv_merge_devpos_f32` | 535 → 497 | Drop the trailing stalls on independent output FMAs in both halves of the split loop and issue the four final normalization multiplies consecutively. |
| `gqa_decode_splitkv_d256_devlen_stage1` | 1077 → 1040 | Overlap both Q stripes on the K scoreboard. The first token dot drains both Q and K. Issue the independent K/V pointer increments consecutively before the loop control instructions. |
| `gqa_decode_splitkv_d256_merge_qgate` | 1031 → 587 | Issue both halves' independent FMAs and all eight normalization multiplies at one-cycle spacing. Issue gate loads together. Batch the eight sigmoid components by operation and wait for each float4's MUFU results at its first consumer. |

### B256 single-row vec4 specializations

Both families already had four ordered square accumulators. The revised schedule uses the distance between successive stripes, waits on each shared float4 at its first pairwise add, and issues the four inverse-RMS multiplies consecutively before the four gamma multiplies. Fused sums retain the store read scoreboard until the first overwrite. The fused path removes the second wait on already-consumed input loads.

| Hidden width | `rmsnorm_f32_vec4` before → after | `residual_add_rmsnorm_f32_vec4` before → after |
|---:|---:|---:|
| 1024 | 193 → 185 | 227 → 219 |
| 2048 | 221 → 205 | 267 → 251 |
| 3072 | 249 → 225 | 299 → 275 |
| 4096 | 277 → 245 | 339 → 307 |
| 5120 | 305 → 265 | 371 → 331 |
| 6144 | 333 → 285 | 411 → 363 |
| 7168 | 361 → 305 | 451 → 395 |
| 8192 | 389 → 325 | 483 → 419 |

### Correctness and retained dependencies

- Ran `cargo test --release -p voltasass-kernels-ops -p voltasass-kernels-attn -p voltasass-engine` with one test thread and the isolated target directory. All 44 passed, with zero failures or ignored tests. Coverage included live checkpoint decode, graph replay, paged attention, QKV preparation against CPU and separate kernels, and RMSNorm aliasing.
- Ran the eight correctness steps from the GDN recurrence example using actual block-0 mixer weights from the 27B GGUF, omitting its timing loop. A four-cycle immediate-MOV-to-FFMA gap for epsilon failed this check. Six cycles restored the baseline results. Worst relative L2 against FP64 was `1.480e-7` for state and `2.467e-7` for output, with zero nonfinite values. Against the existing CPU implementation the corresponding errors were `2.082e-7` and `3.920e-7`.
- Exercised the existing guarded RMSNorm reference check at all eight B256 widths with plain output, fused output, and both supported sum-output aliases. All 32 launches passed. Maximum relative L2 was `1.122e-7` or less.
- Exercised the D256 graph-replay reference check with a varying packed sigmoid gate and device lengths 0, 1, 6, 35, 128 and 4096. Empty output matched exactly. Maximum output relative L2 against gated FP64 attention was `3.277e-7` or less.
- Compared the Rust emitters with decoded opcodes, control fields and branch targets. The audit includes both page-division paths, shared-emitter attention variants, the predecessor Q gate and six recurrence state-I/O variants. FP32 contribution order and reduction trees were preserved. A separate before/after 27B greedy-generation comparison was not run.
- Remaining conservative regions include the engine's 15-cycle parameter and address setup, scoreboard drains around serial transcendentals and stores, predicate-to-memory issue gaps, and the attention SHFL reduction chains. The paged FP16 inner loop keeps its half-widening and warp-reduction spacing. Dynamic stall attribution requires a separate profiling run.
