# Wave 9: resident generation on Tesla V100-PCIE-32GB

From `D:\SASS`:

```powershell
$env:CARGO_TARGET_DIR="D:\SASS\target-engine-w9"
cargo test --release -p voltasass-engine -- --nocapture
```

Exit code 0. **18 passed, 0 failed, 0 ignored.**

| Suite | Passed | Time |
|---|---:|---:|
| lib | 10 | 4.92 s |
| main | 0 | 0.00 s |
| e2e | 2 | 1.13 s |
| model_e2e | 2 | 0.97 s |
| real_qwen3 | 1 | 69.52 s |
| safetensors | 3 | 0.02 s |
| doc-tests | 0 | 0.00 s |

## What was verified

- Qwen3-0.6B, 28 layers, D=128: a 32-token prompt took 22.329 ms batched versus 189.571 ms serial. Both selected ID 13; full final logits had relative L2 `9.121482692740514e-6`, zero non-finites against serial FP32. The HMMA prefill cubin was available.
- The synthetic D=64 two-layer checkpoint has distinct Q/K/V biases, no Q/K norms, and an untied output head. Batched final logits versus the independent packed-weight FP64 reference had relative L2 `1.977133923107767e-7`, zero non-finites.
- Qwen3 ChatML, thinking disabled: the stream emitted `Hello は、日本語で「Hello」です。` as 12 valid chunks, then stopped at EOS 151645. The second turn reused 42 committed IDs and evaluated 21 new IDs instead of 63. Both paths generated `[15216, 28374, 13]` followed by EOS 151645. Rewinding to the original prompt required zero prefill.
- Real-checkpoint testing used Qwen3-0.6B. Qwen2.5, Llama-3 and Mistral configurations were exercised separately; no real checkpoints for those architectures were used in this run.

## Integration

`Session::new(&mut model, &tokenizer).generate_stream(&ids, &params, callback)` streams `&str` deltas. Keep the session between requests to reuse KV. Use `chat::chatml(&messages, Some(false))` for non-thinking Qwen3, `None` for plain ChatML, or `chat::llama3(&messages)` for Llama-3. A caller with a different tokenizer can implement `generate::TokenBytes` and supply its own prompt IDs.

`GenerateParams` includes a seeded `Sampler`, repetition penalty, additional EOS IDs, stop strings and token budget. A callback returning `false` cancels generation. `Generation` reports the sampled IDs, reason, and prefill/reuse counts. String stops can occur **inside** a token; use the emitted text for display. The session keeps one final hidden vector per committed position on the host so even an exact or shortened prompt can get fresh logits without re-running a layer.

The default batched pipeline converts its operands to half, runs Wave 8 HMMA, then corrects the output in FP32 using the predicted output and log-normalizer. Half rounding alone exceeded the end-to-end error target (`1.90e-3` relative L2 on the real 32-token probe). `set_prefill_refinement(false)` explicitly trades this correction for raw HMMA attention speed. The upstream 11.06 TFLOPS figure is a kernel measurement, not engine throughput.

The sliding-window path beyond one full window requires FP32 KV and serial suffix evaluation. Paged FP16/INT8 caches require D=128. Unsupported RoPE scaling types are rejected; default RoPE and the `llama3` scaling scheme are supported.
