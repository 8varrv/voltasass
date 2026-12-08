# Wave 40b serving

GET /metrics defaults to Prometheus text. It exposes request and token counts, running and waiting requests, prefix hits and reused tokens, KV occupancy, and request-latency and time-to-first-token histograms. Clients can request the existing JSON response with an application/json Accept header. The server also recognizes the legacy JSON Content-Type header when Accept is absent.

The GPU worker keeps its bounded FIFO and exclusive model sessions. The continuous scheduler tracks queue admission, execution, cancellations, and optional timeout_ms deadlines. Radix cache statistics use each session's observed prefix reuse. Snapshot helpers verify SHA-256, model dimensions, payload size, and token IDs. The --warm-snapshot option replays verified tokens to rebuild GPU KV and hidden checkpoints. The engine session API does not expose raw GPU KV import or export.

OpenAI requests support json_object, the engine-supported subset of json_schema, and logit_bias. Requests using these controls select the session decoder. Chat responses expose reasoning_content and tool_calls in both SSE and ordinary JSON.

Both requested release CPU suites passed with zero compiler warnings. The engine poc_serving suite passed 7 tests and the server library passed 10. Coverage includes an HTTP scrape and queue deadline, prefix hits, preemption and cancellation, a known SHA-256 snapshot digest, schema-constrained and biased sampling, and chat tags split at byte boundaries. The server CLI help smoke check passed. Live V100 behavior was not exercised. Removed target-w40b.
