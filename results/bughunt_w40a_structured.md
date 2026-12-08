# Structured output, sampling, and streaming correctness review

Reviewed the working tree in `D:\SASS` against baseline `9ecef1d`. This was a read-only source review of the four requested files and their immediate callers. The triggers below are source-derived. No Cargo builds, test suites, or GPU benchmarks ran.

The highest-impact findings are a mismatch between stop trimming and constraint validation, erroneous XTC and Mirostat decisions, premature termination of tool payloads, and unbounded parser work. Each finding includes a concrete trigger and a proposed fix.

## High severity

### 1. [HIGH] Constraint masking prevents valid string stops

**Locations** `crates/voltasass-engine/src/generate.rs:88–132,266–296,403–445,470–477`.

**Trigger** Construct a `GenerationDecoder` with regex `ok`, stop sequence `STOP`, and a token whose bytes are `okSTOP`. The constraint checks the entire candidate before `TextStream` has a chance to trim the stop. It masks the candidate even though its visible text would be a complete match. With the tokens `ok`, `ST`, and `OP`, the same failure occurs on `ST` after `ok`. There is a second failure when the raw rule permits a tail: with regex `ok|okSTOP.` and a token `b"okSTOP\xF0"`, the partial UTF-8 lead byte is viable for the raw rule, but `check_complete` rejects the successful stop because it sees pending bytes after the marker.

**Minimal fix** Share stop matching between candidate validation and the committed stream. Validate through the first stop hit, reserve a potential stop suffix across tokens, and ignore bytes past a terminal stop when checking UTF-8 completeness. Preserve the incomplete-output error when the bytes before the stop fail the rule.

### 2. [HIGH] A closing tool marker inside a JSON string terminates the call

**Locations** `crates/voltasass-engine/src/structured.rs:2170–2193,2215–2232,2364–2373` and `crates/voltasass-server/src/openai.rs:403–447`. The nearby mixed-tag coverage is `crates/voltasass-engine/tests/poc_structured.rs:753–805`.

**Trigger** Feed `<tool_call>{"name":"echo","arguments":{"s":"</tool_call>"}}</tool_call>` to `ToolCallParser`, the combined engine scanner, or ordinary server chat. The first close tag is inside a quoted JSON value. The parser tries to decode the preceding incomplete JSON, emits it as plain text, and loses the tool call. Splitting the first close tag at `</tool_` / `call>` produces the same failure. The existing mixed-tag example puts a reasoning marker inside the tool payload, which follows a different path.

**Minimal fix** Track JSON string and escape state across chunks and recognize a tool delimiter only outside a JSON string. Use the same scanner in the server or give its outer scanner the same boundary rules.

### 3. [HIGH] Ambiguous GBNF incurs cubic prefix work and quartic generation work

**Locations** `crates/voltasass-engine/src/structured.rs:1652–1691,1696–1738,1755–1768,1782–1788` and `crates/voltasass-engine/src/generate.rs:266–273`.

**Trigger** Parse `root ::= root root | "a"` and generate `N` single-character `a` tokens. At column `i`, completed roots exist for each origin `j < i`. The completer walks the entire origin column for each completion. Those columns contain a linear number of waiting items, giving cubic work and quadratic retained chart size for a single prefix parse. Each generation step rebuilds the prefix for completeness and masking, which sums to quartic work even with a tiny vocabulary.

**Minimal fix** Retain the accepted-prefix chart in request state, reuse it for EOS and masking, and index waiting items by nonterminal. Set an explicit chart-work or item budget to bound ambiguous grammars.

### 4. [HIGH] Deep nesting can exhaust the Rust stack

**Locations** `crates/voltasass-engine/src/structured.rs:227–293,666–683,687–722,756–822,856–886,1322–1342,1369–1381,1425–1495,1968–2001,2066–2075,2364–2368`.

**Trigger** Pass deeply nested arrays to `parse_json` or `JsonSchemaConstraint::new(JsonSchema::Any).is_prefix_valid`. Each level descends recursively, including an unfinished value made solely of opening brackets. A tool call with deeply nested arguments reaches the same recursion at its close tag. Independently, deeply parenthesized regex or GBNF input recurses during pattern parsing. Repeated regex postfix quantifiers also build a deep AST without needing parentheses. The stack depth grows with the input and a stack overflow can abort the process.

**Minimal fix** Apply a shared nesting limit before each recursive descent or move parsing to explicit stacks. Reject excess grammar or pattern depth as a compile error and reject excess JSON depth in both prefix and complete parsing paths.

### 5. [HIGH] XTC can remove every viable token and force a tail draw

**Locations** `crates/voltasass-engine/src/structured.rs:2672–2705,2853–2862,2873–2886` and `crates/voltasass-engine/tests/poc_structured.rs:434–444,741–750`.

**Trigger** With probabilities `[0.70, 0.20, 0.10]`, threshold `0.30`, and activation `1.0`, the implementation removes the only candidate above threshold. XTC should leave this distribution intact. With `[0.50, 0.30, 0.15, 0.05]` at threshold `0.25`, it removes both leading tokens, including the least probable eligible token that XTC is designed to preserve. The POC assertion at lines 434–438 explicitly expects this incorrect behavior. A numerical consequence is visible with raw logits `[0, -745, -900]`, temperature `1`, threshold `0.5`, activation `1`, and seed `1`. The surviving weights are the smallest positive `f64` subnormal and zero. The categorical target rounds to the total at the second RNG draw and fallback selects the zero-weight ID.

**Minimal fix** Remove threshold-qualified candidates only when more than one qualifies, and preserve the lowest-ranked qualifying candidate along with the below-threshold tail. Resolve threshold ties explicitly. Have the categorical sampler ignore zero weights and fall back to the last positive-weight candidate. Correct the POC oracle for the mixed above- and below-threshold case. [Original XTC algorithm](https://github.com/oobabooga/textgen/pull/6335)

### 6. [HIGH] Mirostat v2 can lock into its fallback because feedback uses the untruncated distribution

**Locations** `crates/voltasass-engine/src/structured.rs:2807–2829` and `crates/voltasass-engine/tests/poc_structured.rs:454–489,727–739,921–944`.

**Trigger** Repeatedly sample eight equal logits with `tau=1` and `eta=0.5`. Initial `mu=2` rejects all eight candidates, each at 3 bits of surprise. The deterministic fallback has probability one in the distribution actually sampled. The implementation uses its original probability of `1/8` to update `mu`, so `mu` drops to 1 and then 0 and the fallback persists on every step. Measuring the sampled distribution gives zero bits at the fallback and raises `mu` to 2.5 and then 3, reopening the candidate set. The production parity tests compare two entry points to the same implementation, and the standalone update test leaves the whole uniform distribution eligible.

**Minimal fix** After truncation, compute the selected token's surprise using its weight divided by the retained mass. Apply the same rule to the singleton fallback. Keep the documented pre-truncation logprob metadata independent of the feedback value. [Mirostat paper, Algorithm 2](https://arxiv.org/pdf/2007.14966#page=21), [llama.cpp reference implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp)

## Medium severity

### 7. [MEDIUM] JSON Schema enum matches serialized bytes instead of instance values

**Locations** `crates/voltasass-engine/src/structured.rs:66–103,627–663,875,944–947`.

**Trigger** Use an enum containing the JSON string `"a"`. The valid JSON string `"\u0061"` is masked. An enum containing an object with keys `a` and `b` rejects an equivalent object with the keys reversed or whitespace inside the braces. A numeric enum containing `1` rejects `1e0`. A direct enum containing only `JsonValue::Number(f64::INFINITY)` produces the opposite error by accepting `null` through the serializer's fallback.

**Minimal fix** Match viable partial JSON values against enum instances and compare decoded complete values according to JSON Schema equality. Reject non-JSON enum values at construction. Precompile constant representations once if canonical-only output is an intentional restriction and expose that restriction in the API contract. [JSON Schema instance equality](https://json-schema.org/draft/2020-12/json-schema-core#section-4.2.2)

### 8. [MEDIUM] JSON Unicode escape decoding corrupts valid values and can admit malformed syntax

**Locations** `crates/voltasass-engine/src/structured.rs:197–207,524–545,785–804,2364–2385`.

**Trigger** A restricted object with required key `😀` rejects the valid spelling `{"\uD83D\uDE00":null}`. Each surrogate is replaced independently with U+FFFD. The reverse case with a required key consisting of two replacement characters accepts those same escaped bytes as that key, even though they decode to a different key. The complete parser also accepts `"\u+123"` because it passes four bytes directly to unsigned radix parsing, which accepts a leading plus. The prefix parser rejects that malformed escape, creating divergent behavior between constrained JSON and tool payloads.

**Minimal fix** Share one incremental JSON string decoder. Validate exactly four hexadecimal digits, combine high and low surrogate escapes, and apply an explicit policy for unpaired surrogates. Carry an unfinished surrogate pair across prefix checks. [RFC 8259 string grammar](https://www.rfc-editor.org/rfc/rfc8259#section-7), [Rust unsigned radix parsing](https://doc.rust-lang.org/std/primitive.u32.html#method.from_str_radix)

### 9. [MEDIUM] A partial escape can be an impossible prefix of a restricted object key

**Locations** `crates/voltasass-engine/src/structured.rs:486–490,524–543,785–796`.

**Trigger** For an object with only the property `a` and `additional_properties=false`, `is_prefix_valid` returns true for `{"\u1`. The decoded prefix is still empty, so the name comparison succeeds even though no escape beginning `\u1` can decode to `a`. With `{"a\`, the decoded prefix is already the complete key, but any valid continuation of the backslash necessarily adds a character to it. A high-scoring token reaching either state leaves the decoder with no legal way to finish.

**Minimal fix** Include pending escape state in `KeyStep` and check that it can produce the next scalar of at least one remaining property name.

### 10. [MEDIUM] JSON Schema integers reject integral fraction and exponent spellings

**Locations** `crates/voltasass-engine/src/structured.rs:566–624,856–875` and `crates/voltasass-server/src/openai.rs:115–116,128–137`.

**Trigger** With `JsonSchema::Integer`, `is_complete("1.0")` and `is_complete("1e2")` both return false. These represent integers in JSON Schema. In sampling, the dot or exponent is masked as soon as it follows a digit, so a vocabulary piece containing an entire integral decimal is excluded as well.

**Minimal fix** Scan the full JSON number syntax for both types. For integer schemas, determine mathematical integrality from decimal digits and exponent, and allow an unfinished number while an integral extension remains possible. [JSON Schema numeric types](https://json-schema.org/understanding-json-schema/reference/numeric)

### 11. [MEDIUM] Unsatisfiable JSON Schema branches are advertised as viable

**Locations** `crates/voltasass-engine/src/structured.rs:418–421,627–634,687–728,756–779,819–835,856–859,958–971`.

**Trigger** `JsonSchemaConstraint::new(JsonSchema::Enum(vec![])).is_prefix_valid("")` returns true although the enum has no values. An array with `min_items=Some(1)` and `items=Enum([])` accepts `[` even though it can never supply the required item. With the direct API, an object that requires `x`, declares no properties, and disallows additional properties accepts the prefix `{`, then has no legal continuation. The HTTP adapter rejects several malformed schema shapes, while the engine constructors accept them.

**Minimal fix** Compute schema satisfiability at construction, or return an error for impossible shapes. Use that information to distinguish an empty but viable parser state from an impossible one at EOF and before admitting an item or property.

### 12. [MEDIUM] Regex and GBNF prefix reachability treats empty character classes as productive

**Locations** `crates/voltasass-engine/src/structured.rs:1003–1014,1166–1189,1309–1318,1571–1603,1730–1738`.

**Trigger** Construct a character class that negates the full scalar interval, using actual NUL and U+10FFFF characters as its endpoints. Regex `a[^<NUL>-<U+10FFFF>]` and GBNF `root ::= "a" [^<NUL>-<U+10FFFF>]` both accept `a` as a prefix. No Unicode scalar can follow it. Regex graph reachability traverses the impossible terminal and GBNF productivity classifies every terminal as satisfiable.

**Minimal fix** Compute whether each normalized matcher contains any Unicode scalar. Exclude empty matcher edges from regex reachability and GBNF productivity and rule retention.

### 13. [MEDIUM] GBNF silently changes escaped terminals and rejects multiline groups

**Locations** `crates/voltasass-engine/src/structured.rs:1060–1096,1968–1999,2028–2075`.

**Trigger** A grammar source containing `root ::= "\u7802"` is accepted and generates the five ASCII characters `u7802` in place of `砂`. The literal parser strips the backslash and otherwise treats the escape as plain text. Similar code handles class endpoints. A grouped sequence that places `"a"` on one line and `"b"` on the next is rejected as an unclosed group because sequence parsing stops at every newline even when nested.

**Minimal fix** Implement the documented GBNF scalar escapes in literals and classes, or reject unsupported escape forms explicitly. Pass grouping context into sequence and alternative parsing so nested newlines act as whitespace. [llama.cpp grammar specification](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), [llama.cpp grammar parser](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-grammar.cpp)

### 14. [MEDIUM] Unsupported regex syntax silently compiles as literal text

**Locations** `crates/voltasass-engine/src/structured.rs:1136–1155,1335–1359,1387–1419`.

**Trigger** Compile `^[0-9]{2}$`. Construction succeeds, but the NFA accepts text such as `^7{2}$` and rejects `42`. Similarly, `\bword\b` becomes literal `bwordb`. The engine documents a subset, but there is no error to tell the caller that an ordinary regex construct changed the accepted language.

**Minimal fix** Reject recognized but unsupported regex metacharacters and unsupported escaped letters. Continue to accept explicit escapes for literal punctuation. Implement anchors and bounded repeats if they are part of the planned surface.

### 15. [MEDIUM] JSON string scans are quadratic within a parse and repeated on the vocabulary path

**Locations** `crates/voltasass-engine/src/structured.rs:148–222,457–481,548–560,891–920` and `crates/voltasass-engine/src/generate.rs:266–273`.

**Trigger** For a JSON string containing an early escaped backslash followed by `N` ordinary characters, `step_json_string` enters its owned-string path and calls `from_utf8` on the entire remaining suffix for each character. A single candidate check does quadratic work. The mask replays that prefix for each surviving token in the vocabulary, so single-character generation can accumulate cubic string work even with a fixed vocabulary. The complete tool parser repeats this suffix validation even for an unescaped JSON string. The regex path avoids per-candidate replay for valid UTF-8 pieces, but still reconstructs its entire prefix at each generation step. See `crates/voltasass-engine/src/structured.rs:1240–1277,1282–1296,1314–1318`.

**Minimal fix** Scan strings through a validated `&str` with a single character iterator or advance using byte offsets at known boundaries. Keep incremental JSON and regex state for the accepted prefix so candidate validation and EOS reuse it.

### 16. [MEDIUM] DRY arithmetic can remove a token whose intended finite penalty is representable

**Locations** `crates/voltasass-engine/src/sampling.rs:42–45,58–62` and `crates/voltasass-engine/src/structured.rs:2531–2563,2747–2751`.

**Trigger** Use a lookback that includes 203 occurrences of token 0, `allowed_length=2`, `base=2`, and `multiplier=1e-30`. The maximum suffix match length is 202, so the desired penalty is approximately `1.6e30`, which fits in `f32`. Computing `2^200` before the multiplication overflows to infinity, and the token becomes masked. A grammar with token 0 as its only continuation then errors. The accepted configuration also permits final penalty or subtraction overflow.

**Minimal fix** Calculate exponentiation and subtraction in a wider or log-domain representation. Define finite saturation when converting to the sampler's logit type so DRY does not masquerade as a hard constraint.

### 17. [MEDIUM] DRY scans repetitive history quadratically

**Locations** `crates/voltasass-engine/src/sampling.rs:58–62,73–82` and `crates/voltasass-engine/src/structured.rs:2521–2555`.

**Trigger** Seed the prompt history with a long run of token 0 and set `dry_penalty_last_n` to the prompt length. For each earlier 0, DRY walks backward through the repeated prefix to measure its match with the suffix. This does quadratic comparisons on precisely the repeated input DRY is intended to handle. With a long list of sequence-breaker IDs, the inner membership check adds a linear scan to each comparison.

**Minimal fix** Compute suffix-match lengths in one reversed pass with a Z-function or equivalent prefix-matching algorithm, and pre-index sequence breaker IDs. Retain the existing longest-match rule per continuation.

### 18. [MEDIUM] Positive logit-bias overflow silently drops the boosted candidate

**Locations** `crates/voltasass-engine/src/sampling.rs:51–56` and `crates/voltasass-engine/src/structured.rs:2497–2505,2575–2595,2729–2751`.

**Trigger** Give `Sampler::with_advanced` finite raw logits `[f32::MAX, 0.0]` and finite bias `{0: f32::MAX}`. The bias addition yields positive infinity, which softmax skips. The request deterministically selects token 1 even though token 0 was strongly boosted. A sole admissible token instead causes a no-finite-logits error. The repetition penalty can independently do the same if a finite negative logit multiplied by an accepted finite penalty overflows after constraint masking. See `crates/voltasass-engine/src/generate.rs:54–64,349–350,403–423`. The bias trigger uses the engine API, since the HTTP request adapter has a narrower bias range.

**Minimal fix** Add finite logits and deltas in `f64`, preserving explicit `-inf` bans. Carry wide logits into softmax or intentionally saturate on conversion. Handle unexpected NaN and positive infinity consistently at the sampler boundary.

### 19. [MEDIUM] All-masked greedy sampling can emit token 0

**Locations** `crates/voltasass-engine/src/sampling.rs:139–155,159–175,192–206`, `crates/voltasass-engine/src/generate.rs:403–427`, and `crates/voltasass-engine/src/model.rs:1448–1455`.

**Trigger** Give the base sampler `[-inf, -inf]` at temperature 0. `probabilities` returns `[1,0]` and `sample` returns token 0 because the greedy helper skips only NaNs. A default `GenerationDecoder` without a constraint or advanced config can emit token 0 or treat it as EOS. Temperature above zero and the advanced sampler return an error for the same input. The explicit constrained no-advanced path catches this result, so its dead-end error is intact.

**Minimal fix** Make the base sampler's greedy and probability paths share a finite-candidate selection rule with its stochastic path. Reject empty support before returning a token or constructing a point mass.

### 20. [MEDIUM] Mirostat state overflows on accepted finite parameters

**Locations** `crates/voltasass-engine/src/sampling.rs:46–50,58` and `crates/voltasass-engine/src/structured.rs:2468–2480,2809–2828`.

**Trigger** Use `tau=f32::MAX` and `eta=1`. Validation accepts both, then `mu=2*tau` becomes infinite before the first step. The filter admits every positive-probability token indefinitely. With `tau=1`, `eta=f32::MAX`, and eight equal logits, the existing fallback feedback can drive `mu` to negative infinity in a single update. `mu` is request-local, so the bad value persists for the rest of that request.

**Minimal fix** Store and update `mu` in `f64` or bound validated parameters and the controller update so the state stays finite. Apply the retained-distribution feedback fix independently.

### 21. [MEDIUM] Enabling metadata can turn nonzero temperature into greedy or reject a valid base setting

**Locations** `crates/voltasass-engine/src/sampling.rs:29–38,107–115,175–179`, `crates/voltasass-engine/src/structured.rs:2769–2802`, and `crates/voltasass-engine/tests/poc_structured.rs:829–852`.

**Trigger** Set base temperature `7e-46`, seed 0 and logits `[0.0, f32::from_bits(1)]`. The `f64` base sampler retains a roughly 12% chance of selecting token 0, and the first SplitMix draw of about 0.8833 selects it. Add only `top_logprobs=1`. The conversion to `f32` rounds temperature to zero and advanced sampling selects token 1 greedily before reaching the seeded compatibility path. Temperatures larger than `f32::MAX` are valid with `Sampler::validate` and are rejected after the same narrowing. The existing parity assertion exercises a normal-range temperature.

**Minimal fix** Use the base `f64` temperature for the advanced production path, or carry an optional `f64` override internally. Let the unchanged base sampler select metadata-only requests across its entire validated range.

### 22. [MEDIUM] Nested reasoning can leak the outer block into visible content

**Locations** `crates/voltasass-engine/src/structured.rs:2156–2173,2206–2233`, `crates/voltasass-server/src/openai.rs:403–415,432–451`, and `crates/voltasass-engine/tests/poc_structured.rs:753–805`.

**Trigger** Feed `<think>outer<think>inner</think>still private</think>answer`. The second opener is emitted as reasoning text and the inner closing delimiter switches the scanner to content, so visible output is `still private</think>answer`. The same classification occurs when the inner delimiter is split across chunks. The server scanner follows the same first-close rule. The mixed-tag POC example only checks that an opener for another channel stays literal inside a reasoning block.

**Minimal fix** Track depth for same-channel reasoning markers if nested blocks are valid. If the protocol forbids nesting, detect the malformed block and keep its ambiguous tail out of the visible channel instead of silently switching at the first close.

### 23. [MEDIUM] Decoding tool argument objects can silently change their values

**Locations** `crates/voltasass-engine/src/structured.rs:68–79,349–356,2364–2386`.

**Trigger** Parse `<tool_call>{"name":"f","arguments":{"n":1e400}}</tool_call>`. The complete JSON parser uses an `f64` fallback and the serializer emits `null` for its infinity. For `9223372036854775809`, the fallback rounds the integer and the emitted value differs from the supplied number. Both inputs still emit a successful `ToolCall` event. Also, string-valued arguments bypass argument validation entirely. The mixed-tag POC expects a raw `<think>x</think>` value at `crates/voltasass-engine/tests/poc_structured.rs:755–760,785–791`, which cannot be parsed as JSON by a client consuming `arguments_json`.

**Minimal fix** Preserve raw numeric lexemes or the validated JSON source span for object and array arguments. If the engine only supports a restricted numeric range, reject an out-of-range tool argument explicitly. If accepting strings containing serialized arguments, validate their decoded JSON before emitting a tool call.

## Low severity

### 24. [LOW] Top-logprobs ranks rounded scores and can promote the wrong token

**Locations** `crates/voltasass-engine/src/structured.rs:2587–2605,2753–2764`.

**Trigger** Request two top entries at temperature 1 for logits `[0, 1, 100000000]`. The true logprobs of IDs 0 and 1 are approximately `-100000000` and `-99999999`. Both round to the same `f32`, so the ID tiebreak incorrectly puts ID 0 ahead of ID 1 and omits ID 1. At very small positive temperatures a finite `f64` logprob can also narrow to negative infinity.

**Minimal fix** Rank and truncate the `f64` values first. Convert only the returned entries, using a documented finite-range policy or a wider metadata type.

### 25. [LOW] Empty non-EOS pieces can starve constrained decoding

**Locations** `crates/voltasass-engine/src/generate.rs:199–210,266–311,429–439`.

**Trigger** Use a token vocabulary containing `b""` and `b"a"`, a regex constraint `a`, and prefer the empty token at every greedy step. The token passes the unchanged-prefix check, consumes a generation step, and leaves both constraint and text streams unchanged. The request hits its limit and returns an incomplete-match error even though an admissible text token remained. An empty piece also bypasses revalidation while a UTF-8 scalar is pending.

**Minimal fix** Mask zero-byte non-EOS tokens for constrained output by default, with an explicit exception only for supported control tokens that have a defined effect.

### 26. [LOW] Finishing a public parser has inconsistent cross-stream reset behavior

**Locations** `crates/voltasass-engine/src/structured.rs:2135–2145,2238–2255,2278–2289,2343–2351,2374–2380`.

**Trigger** Reuse one `ReasoningParser` across streams. Call `push("<think>private</thi")`, then `finish()`, then push `"public"` for the next stream. EOF emits the partial tag as reasoning but leaves the channel set to `Reasoning`, so `public` is also classified as reasoning. In a reused `ToolCallParser`, generated IDs start the next stream at the previous counter. Engine sessions construct fresh parser state, so their request separation is unaffected.

**Minimal fix** Define EOF lifecycle explicitly. Reset channel, buffers, and ID state on a successful finish if the parser supports reuse, or expose a reset method and require callers to reset before starting a new stream.

### 27. [LOW] Tool call IDs can collide within one response

**Locations** `crates/voltasass-engine/src/structured.rs:2132–2145,2374–2380`.

**Trigger** Stream an explicit `"id":"call_0"` on the first tool call and omit the ID on the second. The counter only advances when the parser generates an ID, so both events carry `call_0`. Repeated explicit IDs can cause the same ambiguity when the client correlates tool results.

**Minimal fix** Track emitted IDs for the current stream. Allocate the next unused generated ID and define how an explicit duplicate is handled before emitting it.

### 28. [LOW] Advanced parameter validation depends on the chosen entry point

**Locations** `crates/voltasass-engine/src/sampling.rs:9–17,28–58`, `crates/voltasass-engine/src/generate.rs:360–368,626–647`, and `crates/voltasass-engine/src/structured.rs:2568–2574,2708–2745`.

**Trigger** A default advanced config with `xtc_threshold=NaN` and `xtc_probability=0` is silently ignored by the generation fast-path predicate, while direct `Sampler::with_advanced` returns an invalid-parameter error. The public `AdvancedSamplerState::sample` has no common validation path. Passing NaN as its temperature runs a unit-temperature categorical draw, because the softmax and greedy comparisons both miss the NaN case.

**Minimal fix** Share config validation or normalization across entry points. Apply it consistently before selecting the fast path, and choose one policy for parameters belonging to disabled filters.

### 29. [LOW] Bulk masks leave logits outside the supplied vocabulary untouched

**Locations** `crates/voltasass-engine/src/structured.rs:32–46,891–919,1282–1297,1755–1767`.

**Trigger** Call the public regex bulk mask for `a` with a vocabulary slice containing only `"a"` and logits `[0.0, 10.0]`. The extra logit retains its score because the loop zips the slices. A consumer sampling those logits selects a token with no vocabulary entry and no constraint check. `GenerationDecoder` supplies equal lengths, including explicit placeholders for padded IDs.

**Minimal fix** Require matching lengths at the public API boundary or explicitly mask the unmatched logits in every implementation.

## Additional review notes

- The raw byte mask distinguishes definitively invalid UTF-8 from a viable incomplete sequence and keeps EOS masked while bytes are pending. The POC checks a three-byte scalar split into three pieces through JSON, GBNF, and regex. The stop and JSON escape findings concern separate paths. See `crates/voltasass-engine/src/generate.rs:216–311` and `crates/voltasass-engine/tests/poc_structured.rs:629–696`.
- Min-P's relative cutoff and Typical-P's entropy and retained-mass calculation are consistent for finite production distributions. The top-logprob results are explicitly pre-truncation metadata, so their probabilities can differ from the distribution used to draw the token. See `crates/voltasass-engine/src/structured.rs:2609–2669,2747–2782,2849–2887` and `crates/voltasass-engine/src/generate.rs:147–153`.
- The session constructs new decoder, sampler, and parser state for each request. That keeps Mirostat, DRY, the tag scanner, and pending UTF-8 separate from the reusable model prefix. The public parser reuse defect concerns callers reusing a parser directly. See `crates/voltasass-engine/src/generate.rs:333–390,619–656,694–739`.
