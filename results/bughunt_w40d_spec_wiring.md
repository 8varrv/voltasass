# Rust and CUDA correctness review of speculative wiring

This source review covers the tree-verification runner, its V100 proof of concept, and the V100 real-model matrix. I traced the relevant runtime and SASS call paths. GPU execution and Cargo builds were outside the review scope. Severity reflects the consequence and the conditions needed to trigger it.

## Findings

### 1. [HIGH] An outer graph capture can mark a metadata upload current without executing it

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:35–78,149–171,299–314,404–428,505–524,624–641`.

**Trigger and effect.** Submit two same-sized, different masks A and B on the runner, then submit A again and let the stream finish. Disable the runner's own replay, begin capture through the shared stream, enqueue B and end capture without launching the resulting graph. The upload from B's existing device entry to the shared metadata target is captured, while `Metadata::current` immediately changes to B. The next ordinary B launch skips the upload and reads A. The same sequence applies to changing compaction slot lists and can move the wrong KV rows. With replay enabled, a cold launch also attempts a nested `begin_capture` after metadata has already been touched.

**Minimal fix.** Reject active and invalidated caller-owned capture before any operation that reads or mutates runner state, including allocations, staging, events and metadata submissions. Apply the guard to both eager and replay paths. The runtime already exposes `CudaStream::capture_status`. [CUDA Driver API stream capture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html)

### 2. [HIGH] An outer graph can replay a reused or released auxiliary pinned buffer

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:848–854,907–947,979–1027,1053–1079,1106–1124`. The pinned upload contract is in `crates/voltasass-runtime/src/driver.rs:479–500`.

**Trigger and effect.** On a fresh GPU-backed capture, begin CUDA capture on its stream and call `record_layer_host(layer, A)`. The slot is initially idle, so the pinned HtoD is accepted as a graph node and the method publishes A as available. End capture and retain the graph. Record B into the same slot before replaying that graph. Stream synchronization now completes independently of the retained graph, so the host writes B into the pinned address still referenced by A's graph. Launching the graph can upload B. Dropping the capture object first leaves the retained graph referring to freed staging and device allocations. The device-recording path has the same premature publication and can likewise leave an external graph holding raw buffer addresses. Synchronization in a second record or destructor can also fail while the stream is still capturing.

**Minimal fix.** Check capture state before modifying counts, pinned memory, or device-record state. Reject both recording methods during outer capture unless the implementation explicitly gives the graph ownership of the buffers and publishes the records on execution. [CUDA Programming Guide, stream capture](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

### 3. [HIGH] Paged compaction checks one page-table snapshot and executes against a mutable table

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:547–583,605–650`. The GPU resolves the live table in `crates/voltasass-kernels-attn/src/tree_attn.rs:685–720`. The safe whole-buffer copy API takes a shared destination reference at `crates/voltasass-runtime/src/driver.rs:509–517`.

**Trigger and effect.** In the same CUDA context, start with a valid page table and schedule a table update on a second nonblocking stream, or submit that update concurrently through `copy_on(&d_page_table, ...)`. The safe paged wrapper synchronizes its own stream and checks host readback. A second-stream update can replace a checked entry after readback and before the kernel loads it. A replacement physical page ID equal to the allocation's page count lets the kernel read or write beyond that allocation. The executable reads table contents on every replay, so matching the table pointer in the replay key does not close this window.

**Minimal fix.** Upload the validated host snapshot to private runner-owned device storage and launch against that snapshot, with upload and kernel ordered on the runner stream. A kernel-side physical-page bound check plus a surfaced error status also closes the out-of-bounds path. [CUDA Driver API, nonblocking streams](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html)

### 4. [HIGH] Auxiliary capture has no dependency on a producer running on another stream

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:902–912,936–947,1031–1079,1098–1124`.

**Trigger and effect.** Use `with_gpu_buffers(ctx)`, produce a layer's hidden data on the target's own nonblocking stream, then call `record_layer_device` before that producer finishes. The layer copy runs on the separately created capture stream and can read the previous layer's scratch values. `concat_for_token_into` waits only for the capture stream. The host-only configuration similarly uses a default-stream DtoH copy and has no dependency on an independent nonblocking producer. In the other direction, consuming `layer_device` on a second stream can race an outstanding capture write or a same-slot write in the next pass after `clear` or `rollback`.

**Minimal fix.** Use the target stream for GPU recording and consumption through `with_gpu_buffers_on`, and make this an explicit API requirement. For cross-stream calls, accept a producer stream or readiness event and provide a completion event for consumers. The host-only path must wait on the producer before readback. [CUDA Driver API, stream and event ordering](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html)

### 5. [MEDIUM] Raw kernel paths accept buffers or a capture stream from another CUDA context

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:388–434,488–529,555–581,604–646,907–931,1047–1069`. Compare `crates/voltasass-runtime/src/driver.rs:511–517,612–626`.

**Trigger and effect.** On a two-GPU machine, pass a correctly sized query buffer from GPU B to an attention runner on GPU A without enabling peer access. The size checks pass and the raw address is passed to the kernel in A's context. The same missing check affects compaction, including a paged table that can be read and validated under B's context before being passed to A. For auxiliary recording, pass a B source for a one-token capture into an A allocation with capacity for two tokens. The partial copy uses a kernel and bypasses the context checks that the exact-size `copy_on` would perform. Separately, `with_gpu_buffers_on` accepts a stream belonging to B when it allocates on A. These cases can fail asynchronously or submit to the driver with mismatched resource handles.

**Minimal fix.** Add runtime context-identity checks for the supplied stream and every device buffer before taking a raw handle or performing any submission. Reuse that validation in the sized and partial auxiliary paths.

### 6. [MEDIUM] Replacing compaction metadata can retire pointers still referenced by queued kernels

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:41–75,149–171,501–524,620–641`. Device allocations and frees are at `crates/voltasass-runtime/src/driver.rs:363–374,549–556`.

**Trigger and effect.** Enqueue a direct compaction with 64 valid copy pairs, then enqueue one with 65 pairs before the first finishes. The direct methods accept both lengths. Metadata target capacity rises from 256 to 260 bytes, so each old target is immediately dropped. A queued eager kernel or graph launch can still reference the old address. The graph executable cache also retains entries for the retired target. The code relies on implicit synchronization of legacy `cuMemFree`, which NVIDIA describes as possible for these allocations. The same dependency appears at the caller boundary of asynchronous APIs taking plain `DeviceBuffer` references. The auxiliary PoC drops its block-local `d_h30` immediately after queueing its copy at `crates/voltasass-engine/tests/poc_spec_wiring_v100.rs:761–772`.

**Minimal fix.** Drain the runner stream before replacing a metadata target and evict executable entries referencing that target, or retain retired targets until a completion event fires. Give the public enqueue methods an explicit buffer-retention contract or a completion object that owns the references. In the PoC, retain `d_h30` through the capture's synchronization. [CUDA 12.6 Driver API, memory management](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__MEM.html)

### 7. [MEDIUM] The exported compaction-plan builder can wrap a high prefix into valid low slots

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:488–505,561–575,604–624,690–704,794–801`. The builder is in `crates/voltasass-kernels-attn/src/tree_attn.rs:24–47`.

**Trigger and effect.** Build a plan with `KvCompactionPlan::from_accepted_path(u32::MAX, &[0, 2])` and pass it to a direct GPU compaction method. The second pair overflows both additions. Debug builds panic during construction. A typical release build produces the apparently valid pair `1 -> 0`, which passes slot checks for a small cache and can overwrite the first row. The host tree adapter itself prevents this through the checked prefix-plus-tree bound and the `u32` stride check. This defect is reachable through the separately exposed plan-builder and direct-launch path.

**Minimal fix.** Use checked additions and checked conversion of the destination ordinal in the builder, returning an error on overflow before any plan reaches the GPU.

### 8. [MEDIUM] The host adapter can compact a shorter path than its contract specifies

**Location** `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:660–666,789–809`. Duplicate children are accepted at `crates/voltasass-engine/src/spec_arch/tree_heads.rs:44–66`, and verification selects among them at `crates/voltasass-engine/src/spec_arch/tree_heads.rs:267–319`.

**Trigger and effect.** Give the root two children with the same token ID. Give the higher-scoring child no matching continuation and give the lower-scoring child a matching grandchild. The root prediction matches both children. `verify_tree_greedy` picks the higher score before checking either continuation, so the GPU adapter compacts two nodes although three are verifiable. The accepted length and bonus can differ from the documented longest-path outcome.

**Minimal fix.** Evaluate matching branches for accepted depth before using score as a tie breaker, or reject duplicate sibling token IDs before staging if the tree API intends to require unique outgoing token labels.

### 9. [MEDIUM] PoC uploads can race the kernels they are initializing

**Location** `crates/voltasass-engine/tests/poc_spec_wiring_v100.rs:506–545,587–608,689–698,762–766,799–805`. `DeviceBuffer::copy_from` uses `cuMemcpyHtoD_v2` at `crates/voltasass-runtime/src/driver.rs:526–535`, and the runtime creates nonblocking streams at `crates/voltasass-runtime/src/driver.rs:447–455`.

**Trigger and effect.** The initial tensor uploads and later resets use pageable Rust slices. If the driver returns after staging, device DMA can still be running on stream 0 when runner attention or the auxiliary copy starts on its separate nonblocking stream. Event timing and a synchronization after submission wait for the consumer stream, which leaves the input dependency missing. The paged test also uploads its page table and page buffers this way. Results can be nondeterministic even when the tree kernels are correct.

**Minimal fix.** After each group of test uploads, establish completion before submitting a consumer, for example with one context synchronization per group. Same-stream pinned uploads with retained staging also establish the needed dependency. [CUDA Driver API synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html)

### 10. [LOW] The timed replay loop compacts zero-filled draft slots

**Location** `crates/voltasass-engine/tests/poc_spec_wiring_v100.rs:327–337,393–404,512–565,635–653`.

**Trigger and effect.** The timed eager and replay batches restore snapshots taken before the host tree adapter stages draft K/V. All sources in the timed accepted-path plan lie in the zero-filled suffix of those snapshots. The post-batch assertion checks attention output only. Attention reads separate draft K/V tensors and the untouched prefix, so even a compaction that writes none of the expected rows can pass this assertion. The later nonzero replay check uses different plans targeting the prefix and checks only K.

**Minimal fix.** Seed the timed device caches with the staged draft rows and verify both K and V against the intended compacted result outside the timing window.

## Boundary cases and verified invariants

| Case | Source-review result |
| --- | --- |
| Empty tree | The public `DraftTree` constructor creates a root and its node storage is private. Both the mask builder and host pipeline reject a zero count before indexing, staging, or launching. |
| One node | The root mask is `1`. With a zero-length prefix, the kernel skips prefix loads and reads the root's tree row. Accepting only the root produces an empty compaction plan, and both compaction kernels exit before dereferencing the null slot pointers. |
| 64 nodes | Rust shifts range from 0 through 63. SASS switches to the upper mask word after node 31, visits node 63, and exits when the loop index reaches 64. The accepted array has 64 entries, including the root. The host adapter bounds the entire tree by `kv_stride` before staging. |
| More than 64 nodes | The tree runner rejects the count before constructing masks or issuing work. The independently exposed compaction methods accept larger copy lists and validate array lengths and slot bounds. Finding 6 covers the resulting metadata-capacity transition. |

The boundary paths are at `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:181–219,374–406,491–515,561–575,604–634,684–704,794–813`, `crates/voltasass-engine/src/spec_arch/tree_heads.rs:25–66`, and `crates/voltasass-kernels-attn/src/tree_attn.rs:382–480,532–534,635–637`.

With runner-owned capture and ordinary single-stream submission, the graph keys cover the raw kernel pointers, launch dimensions, and attention scale bits. A tree-shape, tensor-address, or copy-count change selects a distinct key. Same-size topology and plan changes write the shared device metadata before the corresponding launch on the same stream. The runner owns a single fixed stream handle. Per-entry pinned metadata remains immutable through use, eviction drains that stream, and the host adapter drains transfers before pooling its staging. CUDA permits executable graph destruction while a launch is in flight and defers the executable's release. This guarantee covers the graph executable itself. See `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:25–78,127–173,248–265,269–314,421–451,520–540,637–656,727–759,784–815`. [CUDA Driver API graph management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html)

Auxiliary layer IDs are mapped to dense slots by lookup, duplicates are rejected, and extraction bounds every token against the common positive captured count. An absent configured layer keeps the capture incomplete. The generic capture object has no model layer count with which to validate an ID. `clear` resets counts and host visibility and preserves pending pinned-upload flags so a subsequent same-slot host write waits. `rollback` truncates a contiguous prefix and rejects growth across every layer. Branch-selective extraction uses the explicit accepted-index list. See `crates/voltasass-engine/src/spec_arch/tree_verify_gpu.rs:856–899,941–989,992–1028,1083–1159`.

The real-model matrix at `crates/voltasass-engine/tests/spec_models_v100.rs:53–183,186–323,326–393` exercises the model and CLI graph paths through token parity and telemetry checks. Those calls do not route through the tree runner or auxiliary capture. The hybrid model's own speculative verification explicitly uses eager submissions for steps with varying tape addresses at `crates/voltasass-engine/src/hybrid.rs:543–545,600–630`. The scoped tree and auxiliary integration evidence is in `crates/voltasass-engine/tests/poc_spec_wiring_v100.rs:288–814`.
