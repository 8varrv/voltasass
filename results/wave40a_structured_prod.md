# Wave 40a structured generation

`Session::generate_stream_with_options` supports JSON Schema, GBNF and regex constraints, ordered reasoning and tool-call events, and token logprobs. `Sampler::with_advanced` integrates Min-P, Typical-P, DRY, XTC, Mirostat v2 and logit bias. The base sampler supplies temperature and seed. Existing signatures and struct literals remain compatible. Disabled options use the existing generation path.

Regex and GBNF masks reuse prefix state across vocabulary candidates. JSON masking caches first-byte checks and borrows unescaped strings. Streaming parsers reuse their input and payload buffers. The decoder supports split UTF-8 and tokenizer padding. EOS requires a complete match. A stop or length cap that leaves an incomplete constrained response returns an error.

## Release verification

| CPU test target | Passed |
| --- | ---: |
| `poc_structured` | 18 |
| `sampling::` library unit tests | 1 |
| `generate::` library unit tests | 3 |

All three final Cargo runs completed with zero compiler warnings. Integration tests used CPU-supplied logits with the production decoder and covered seeded replay, DRY prompt history, Mirostat feedback, split Unicode, invalid token bytes, split tags and stop trimming. GPU execution and throughput were outside this verification. Cargo removed `target-w40a` after testing.
