# Wave 40C architecture extensions

Existing QwenModel and DecodeEngine method signatures and QwenConfig struct literals remain source-compatible. Safetensors loaders initialize YaRN or LongRoPE for the configured rotary width. Standard RoPE uses the original FP64 frequency and trigonometric path. LongRoPE selects its factors from the resident context capacity. For separately stored metadata, use QwenConfig::from_json_with_architecture and model::load_model_with_architecture.

The output head applies the active LoRA adapter after GEMV and optional final_logit_softcap after LoRA. Decode, prefill, greedy graphs, MTP, and verification consume those logits. Disabled extensions add zero GPU launches or allocations. Adapter changes invalidate affected projection graphs. Verification uses serial projection with active extensions. Gemma-style final soft-capping applies to supported decoder architectures. Vpack v1 rejects export of extended RoPE and soft-capped models because its metadata cannot preserve these settings.

MlaDecoder validates checkpoint matrices and owns the compressed CPU cache. KvQuantQ4G64 provides checked group metadata and online attention over packed nibbles with O(head_dim) scratch. The seeded standard and absorbed MLA outputs differed by 4.54e-8 relative L2. Symmetric and asymmetric Q4 attention errors against the unquantized oracle were 0.00583 and 0.00406.

## Verification

- `cargo check --release --target-dir target-w40c -p voltasass-engine` passed with zero warnings.
- `cargo test --target-dir target-w40c -p voltasass-engine --test poc_arch_ext -- --skip v100` passed all seven tests. Two GPU tests were filtered out.
- cuobjdump decoded all three SM70 images without diagnostics. lora_down_f32, lora_up_add_f32, and logit_softcap_f32 reserve 19, 21, and 18 registers respectively. All have zero stack and local memory, no local load/store instructions, and one global store with an explicit read barrier and a verified drain before exit.
- Live GPU numerical parity, graph replay, and timing remain unmeasured in this run.
