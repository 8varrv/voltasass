use voltasass_engine::structured;

use std::collections::BTreeMap;
use structured::{
    parse_json, AdvancedSamplerConfig, AdvancedSamplerState, BeamSearchDecoder, GbnfGrammar,
    JsonSchema, JsonSchemaConstraint, JsonValue, LogitConstraint, ParsedToolCall, ReasoningParser,
    RegexConstraint, ToolCallParser,
};

struct TestRng(u64);

impl TestRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn random_logits(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_f32() * 10.0 - 5.0).collect()
    }
}

/// Runs constrained token-by-token generation under random logits.
/// Token index `vocab.len()` represents EOS and is only allowed when `is_complete(prefix)` is true.
fn generate_constrained(
    constraint: &dyn LogitConstraint,
    vocab: &[&str],
    max_steps: usize,
    seed: u64,
) -> String {
    let mut rng = TestRng::new(seed);
    let mut prefix = String::new();
    let eos_id = vocab.len();
    let mut sampler_cfg = AdvancedSamplerConfig::default();
    sampler_cfg.temperature = 1.0;
    sampler_cfg.seed = seed ^ 0xA5A5_5A5A;
    let mut sampler_state = AdvancedSamplerState::new(&sampler_cfg);

    for step in 0..max_steps {
        let mut logits = rng.random_logits(vocab.len() + 1);
        if step > max_steps / 3 {
            // Gently encourage closing tokens (still subject to mask_logits) so random walks terminate.
            for (i, &tok) in vocab.iter().enumerate() {
                if matches!(tok, "\"" | "}" | "]" | ")") {
                    logits[i] += 2.5;
                }
            }
        }
        constraint.mask_logits(&prefix, vocab, &mut logits[..vocab.len()]);
        if !constraint.is_complete(&prefix) {
            logits[eos_id] = f32::NEG_INFINITY;
        } else if step > max_steps / 3 {
            logits[eos_id] += 5.0;
        }

        let res = sampler_state
            .sample(&logits, &sampler_cfg)
            .expect("at least one valid token or EOS must remain unmasked");
        if res.token_id == eos_id {
            break;
        }
        prefix.push_str(vocab[res.token_id]);
        assert!(
            constraint.is_prefix_valid(&prefix),
            "prefix became invalid after step {}: {:?}",
            step,
            prefix
        );
    }
    prefix
}

// ============================================================================
// 1. Constrained Decoding Tests: JSON Schema / GBNF / Regex
// ============================================================================

#[test]
fn test_json_schema_constrained_generation_random_logits() {
    let mut props = BTreeMap::new();
    props.insert("name".to_string(), JsonSchema::String);
    props.insert("age".to_string(), JsonSchema::Integer);
    props.insert("score".to_string(), JsonSchema::Number);
    props.insert("active".to_string(), JsonSchema::Boolean);
    props.insert("note".to_string(), JsonSchema::Null);
    props.insert(
        "role".to_string(),
        JsonSchema::Enum(vec![
            JsonValue::String("admin".to_string()),
            JsonValue::String("user".to_string()),
        ]),
    );
    props.insert(
        "tags".to_string(),
        JsonSchema::Array {
            items: Box::new(JsonSchema::String),
            min_items: Some(1),
            max_items: Some(2),
        },
    );

    let schema = JsonSchema::object(props, ["name", "age", "role"], false);
    let constraint = JsonSchemaConstraint::new(schema.clone());
    assert_eq!(constraint.schema(), &schema);

    // Negative prefix unit checks
    assert!(!constraint.is_prefix_valid(r#"{"unknown":1}"#));
    assert!(!constraint.is_prefix_valid(r#"{"x"#));
    assert!(!constraint.is_prefix_valid(r#"{"name":"a","name":"b"}"#));
    assert!(!constraint.is_prefix_valid(r#"{"name":"a"}"#)); // missing required age, role
    assert!(!constraint.is_prefix_valid(r#"{"age":01}"#)); // leading zero
    assert!(!constraint.is_prefix_valid(r#"{"age":1.5}"#)); // float for integer
    assert!(!constraint.is_prefix_valid(r#"{"role":"guest"}"#)); // invalid enum
    assert!(!constraint.is_prefix_valid(r#"{"tags":[]}"#)); // violates min_items=1

    let vocab: &[&str] = &[
        "{", "}", "[", "]", ":", ",", "\"", "name", "age", "score", "active", "note", "role",
        "tags", "admin", "user", "x", "y", "0", "1", "2", ".", "-", "true", "false", "null",
        "INVALID", "extra",
    ];

    // Verify convenience JsonSchema::array constructor as well
    let simple_arr = JsonSchemaConstraint::new(JsonSchema::array(JsonSchema::Integer));
    assert!(simple_arr.is_complete("[1, -2, 0]"));
    assert!(!simple_arr.is_prefix_valid("[1.5]"));

    for seed in 1..=20 {
        let generated = generate_constrained(&constraint, vocab, 200, seed * 131);
        assert!(
            constraint.is_complete(&generated),
            "seed {} did not finish valid JSON: {}",
            seed,
            generated
        );
        let parsed = parse_json(&generated).expect("generated output must be valid JSON");
        let obj = match parsed {
            JsonValue::Object(m) => m,
            other => panic!("expected JSON object, got {:?}", other),
        };
        // Required fields
        assert!(obj.contains_key("name"));
        assert!(obj.contains_key("age"));
        assert!(obj.contains_key("role"));
        // No additional properties
        for (k, v) in &obj {
            match k.as_str() {
                "name" => assert!(matches!(v, JsonValue::String(_))),
                "age" => assert!(matches!(v, JsonValue::Integer(_))),
                "score" => assert!(matches!(v, JsonValue::Integer(_) | JsonValue::Number(_))),
                "active" => assert!(matches!(v, JsonValue::Bool(_))),
                "note" => assert!(matches!(v, JsonValue::Null)),
                "role" => assert!(matches!(v, JsonValue::String(s) if s == "admin" || s == "user")),
                "tags" => match v {
                    JsonValue::Array(items) => {
                        assert!((1..=2).contains(&items.len()));
                        for it in items {
                            assert!(matches!(it, JsonValue::String(_)));
                        }
                    }
                    _ => panic!("tags must be array"),
                },
                unexpected => panic!("unexpected additional property: {}", unexpected),
            }
        }
    }
    println!("[PASS] JsonSchemaConstraint: 20/20 random-logit runs 100% schema compliant");
}

#[test]
fn test_gbnf_grammar_constrained_generation_random_logits() {
    let grammar_src = r#"
        # llama.cpp-compatible GBNF subset with recursion, literals, char classes, quantifiers
        root ::= cmd
        cmd  ::= ("GET" | "SET") " " key ("=" expr)?
        key  ::= [a-z][a-z0-9]*
        expr ::= num | "(" expr "+" expr ")"
        num  ::= [1-9][0-9]*
    "#;
    let grammar = GbnfGrammar::parse(grammar_src).expect("valid GBNF grammar");

    assert!(grammar.is_complete("GET foo1"));
    assert!(grammar.is_complete("SET a=(1+(2+3))"));
    assert!(!grammar.is_complete("SET a=(1+2"));
    assert!(grammar.is_prefix_valid("SET a=(1+2"));
    assert!(!grammar.is_prefix_valid("DEL a"));
    assert!(!grammar.is_prefix_valid("GET 1abc"));

    let vocab: &[&str] = &[
        "GET", "SET", "DEL", " ", "=", "(", ")", "+", "a", "b", "0", "1", "2", "9", "!",
    ];

    for seed in 1..=20 {
        let generated = generate_constrained(&grammar, vocab, 30, seed * 97);
        assert!(
            grammar.is_complete(&generated),
            "seed {} generated incomplete/invalid GBNF string: {:?}",
            seed,
            generated
        );
        assert!(generated.starts_with("GET ") || generated.starts_with("SET "));
        assert!(!generated.contains("DEL") && !generated.contains('!'));
        // Verify balanced parentheses
        let mut depth = 0i32;
        for ch in generated.chars() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                assert!(depth >= 0);
            }
        }
        assert_eq!(depth, 0);
    }
    println!("[PASS] GbnfGrammar: 20/20 random-logit runs 100% grammar compliant");
}

#[test]
fn test_regex_constraint_constrained_generation_random_logits() {
    // Concatenation, alternation, *, +, ?, char classes, wildcard '.'
    let regex =
        RegexConstraint::new(r"(ID|KEY)-[a-z][0-9]+(\.[a-z].?)?").expect("valid regex pattern");

    assert!(regex.is_complete("ID-a0"));
    assert!(regex.is_complete("KEY-z98.x!"));
    assert!(regex.is_prefix_valid("KEY-z9."));
    assert!(!regex.is_prefix_valid("BAD-a0"));
    assert!(!regex.is_prefix_valid("ID-0"));
    assert!(!regex.is_complete("ID-a"));

    let vocab: &[&str] = &[
        "ID", "KEY", "BAD", "-", ".", "a", "z", "0", "7", "!", "\n", "X",
    ];

    for seed in 1..=20 {
        let generated = generate_constrained(&regex, vocab, 20, seed * 53);
        assert!(
            regex.is_complete(&generated),
            "seed {} generated non-matching regex string: {:?}",
            seed,
            generated
        );
        assert!(generated.starts_with("ID-") || generated.starts_with("KEY-"));
        assert!(!generated.contains('\n'));
    }
    println!("[PASS] RegexConstraint: 20/20 random-logit runs 100% regex compliant");
}

// ============================================================================
// 2. Streaming Parser Tests: ReasoningParser & ToolCallParser
// ============================================================================

#[test]
fn test_reasoning_parser_byte_and_arbitrary_chunk_splitting() {
    let full = "Intro <think>Step 1: check 2 < 3 and <thi not a tag.</think>Answer: 42.<think>Double check: 日本語OK</think> Done!";
    let expected_reasoning = "Step 1: check 2 < 3 and <thi not a tag.Double check: 日本語OK";
    let expected_content = "Intro Answer: 42. Done!";

    // Test 1: 1-char streaming (1-byte for all ASCII including tag boundaries)
    let mut p_char = ReasoningParser::new();
    let mut got_r = String::new();
    let mut got_c = String::new();
    for ch in full.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        let d = p_char.push(s);
        got_r.push_str(&d.reasoning_content);
        got_c.push_str(&d.content);
    }
    let tail = p_char.finish();
    got_r.push_str(&tail.reasoning_content);
    got_c.push_str(&tail.content);
    assert!(!p_char.is_in_reasoning());
    assert_eq!(got_r, expected_reasoning);
    assert_eq!(got_c, expected_content);

    // Test 2: Arbitrary chunk sizes (2, 3, 5, 7, 13 chars)
    let chars: Vec<char> = full.chars().collect();
    for chunk_size in [2usize, 3, 5, 7, 13, 64] {
        let mut parser = ReasoningParser::default();
        let mut r = String::new();
        let mut c = String::new();
        for slice in chars.chunks(chunk_size) {
            let chunk: String = slice.iter().collect();
            let d = parser.push(&chunk);
            r.push_str(&d.reasoning_content);
            c.push_str(&d.content);
        }
        let t = parser.finish();
        r.push_str(&t.reasoning_content);
        c.push_str(&t.content);
        assert_eq!(r, expected_reasoning, "chunk_size={}", chunk_size);
        assert_eq!(c, expected_content, "chunk_size={}", chunk_size);
    }
    println!("[PASS] ReasoningParser: 1-char & arbitrary chunk splitting verified");
}

#[test]
fn test_tool_call_parser_batch_and_streaming_multiple_calls() {
    let full = concat!(
        "Let me check both.\n",
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shizuoka\", \"units\": \"celsius\"}}</tool_call>",
        " Also querying time: ",
        "<tool_call>{\"id\": \"custom_99\", \"name\": \"get_time\", \"arguments\": {\"tz\": \"Asia/Tokyo\", \"nested\": {\"a\": [1, 2]}}}</tool_call>",
        "\nAll done."
    );

    let expected_content = "Let me check both.\n Also querying time: \nAll done.";
    let expected_calls = vec![
        ParsedToolCall {
            id: "call_0".to_string(),
            name: "get_weather".to_string(),
            arguments_json: r#"{"city":"Shizuoka","units":"celsius"}"#.to_string(),
        },
        ParsedToolCall {
            id: "custom_99".to_string(),
            name: "get_time".to_string(),
            arguments_json: r#"{"nested":{"a":[1,2]},"tz":"Asia/Tokyo"}"#.to_string(),
        },
    ];

    // Batch mode
    let batch = ToolCallParser::parse_all(full);
    assert_eq!(batch.content, expected_content);
    assert_eq!(batch.tool_calls, expected_calls);

    // Streaming mode across chunk sizes (1, 3, 7, 19)
    let chars: Vec<char> = full.chars().collect();
    for chunk_size in [1usize, 3, 7, 19] {
        let mut parser = ToolCallParser::default();
        let mut content = String::new();
        let mut calls = Vec::new();
        for slice in chars.chunks(chunk_size) {
            let chunk: String = slice.iter().collect();
            let d = parser.push(&chunk);
            content.push_str(&d.content);
            calls.extend(d.tool_calls);
        }
        let t = parser.finish();
        content.push_str(&t.content);
        calls.extend(t.tool_calls);
        assert_eq!(content, expected_content, "chunk_size={}", chunk_size);
        assert_eq!(calls, expected_calls, "chunk_size={}", chunk_size);
    }
    println!("[PASS] ToolCallParser: batch & streaming multi-call extraction verified");
}

// ============================================================================
// 3. Advanced Sampler & Beam Search Tests
// ============================================================================

#[test]
fn test_logit_bias_and_top_logprobs() {
    let mut cfg = AdvancedSamplerConfig::default();
    cfg.temperature = 0.0; // greedy
    cfg.top_logprobs = 3;
    cfg.logit_bias.insert(2, 5.0);
    cfg.logit_bias.insert(0, -10.0);
    cfg.logit_bias.insert(3, 100.0); // masked -inf must stay -inf

    let logits = [3.0f32, 2.0, 1.0, f32::NEG_INFINITY, 0.5];
    let mut state = AdvancedSamplerState::new(&cfg);
    let out = state.sample(&logits, &cfg).expect("sample succeeds");

    // Token 2 became 6.0 (highest), token 3 stayed -inf.
    assert_eq!(out.token_id, 2);
    assert_eq!(out.top_logprobs.len(), 3);
    assert_eq!(out.top_logprobs[0].0, 2);
    assert_eq!(out.top_logprobs[1].0, 1);
    assert_eq!(out.top_logprobs[2].0, 4);
    assert!((out.logprob - out.top_logprobs[0].1).abs() < 1e-6);

    // Check full softmax probabilities sum to 1
    let mut biased = logits;
    AdvancedSamplerState::apply_logit_bias(&mut biased, &cfg.logit_bias);
    assert!(biased[3].is_infinite() && biased[3].is_sign_negative());
    let dist = AdvancedSamplerState::softmax_logprobs(&biased, 1.0);
    let sum_p: f64 = dist.iter().map(|&(_, _, lp)| lp.exp()).sum();
    assert!((sum_p - 1.0).abs() < 1e-6);
    println!("[PASS] Logit Bias & Top-Logprobs verified");
}

#[test]
fn test_dry_penalty() {
    // History ends with [1, 2]; earlier [1, 2] was followed by 3 (match_len=2)
    // and [0, 1, 2] was followed by 4 (match_len=3).
    let history = vec![0, 1, 2, 4, 9, 1, 2, 3, 9, 0, 1, 2];
    let mut logits = vec![5.0f32; 10];
    AdvancedSamplerState::apply_dry_penalty(&mut logits, &history, 1.0, 2.0, 2, 64, &[]);

    // Token 3: match_len=2 => penalty = 1.0 * 2^(2-2) = 1.0 => logit = 4.0
    assert!((logits[3] - 4.0).abs() < 1e-5, "got {}", logits[3]);
    // Token 4: match_len=3 => penalty = 1.0 * 2^(3-2) = 2.0 => logit = 3.0
    assert!((logits[4] - 3.0).abs() < 1e-5, "got {}", logits[4]);
    // Unrelated token 5 unchanged
    assert!((logits[5] - 5.0).abs() < 1e-5);

    // Sequence breaker on token 1 stops extending match across token 1
    let mut logits_brk = vec![5.0f32; 10];
    AdvancedSamplerState::apply_dry_penalty(&mut logits_brk, &history, 1.0, 2.0, 2, 64, &[1]);
    assert!((logits_brk[3] - 5.0).abs() < 1e-5);
    assert!((logits_brk[4] - 5.0).abs() < 1e-5);
    println!("[PASS] DRY penalty verified");
}

#[test]
fn test_min_p_typical_p_and_xtc() {
    // Min-P: p_max = 0.6, min_p = 0.5 => threshold = 0.3 => keeps 0.6 and 0.3, drops 0.1
    let mut cands = vec![(0, 0.6), (1, 0.3), (2, 0.1)];
    AdvancedSamplerState::filter_min_p(&mut cands, 0.5);
    let ids: Vec<usize> = cands.iter().map(|&(id, _)| id).collect();
    assert_eq!(ids, vec![0, 1]);

    // Typical-P: distribution with one huge outlier (0.8), two typical mid tokens (0.09, 0.09), one tiny (0.02)
    // Entropy H ~= 0.692; surprisals: -ln(0.8)=0.223 (dev=0.469), -ln(0.09)=2.408, etc.
    // Token 0 is closest to entropy here, so typical_p=0.5 keeps token 0 immediately.
    let mut typ = vec![(0, 0.50), (1, 0.25), (2, 0.24), (3, 0.01)];
    AdvancedSamplerState::filter_typical_p(&mut typ, 0.5);
    assert!(!typ.is_empty() && typ.len() < 4);
    assert!(
        !typ.iter().any(|&(id, _)| id == 3),
        "low-prob outlier must be dropped"
    );

    // Keep the least probable eligible candidate as well as the tail.
    let mut xtc_cands = vec![(0, 0.50), (1, 0.30), (2, 0.15), (3, 0.05)];
    AdvancedSamplerState::apply_xtc(&mut xtc_cands, 0.30, 1.0, 0.0);
    let xtc_ids: Vec<usize> = xtc_cands.iter().map(|&(id, _)| id).collect();
    assert_eq!(xtc_ids, vec![1, 2, 3]);
    let mut single = vec![(0, 0.8), (1, 0.2), (2, 0.0)];
    AdvancedSamplerState::apply_xtc(&mut single, 0.5, 1.0, 0.0);
    assert_eq!(single, [(0, 0.8), (1, 0.2), (2, 0.0)]);

    // XTC invariant: when ALL candidates >= threshold, at least 1 candidate must remain
    let mut all_high = vec![(0, 0.6), (1, 0.4)];
    AdvancedSamplerState::apply_xtc(&mut all_high, 0.2, 1.0, 0.0);
    assert_eq!(all_high.len(), 1);
    assert_eq!(all_high[0].0, 1);

    // XTC disabled when u >= xtc_probability
    let mut unchanged = vec![(0, 0.6), (1, 0.4)];
    AdvancedSamplerState::apply_xtc(&mut unchanged, 0.2, 0.5, 0.75);
    assert_eq!(unchanged.len(), 2);
    println!("[PASS] Min-P, Typical-P & XTC verified");
}

#[test]
fn test_mirostat_v2_state_update() {
    let mut cfg = AdvancedSamplerConfig::default();
    cfg.temperature = 1.0;
    cfg.mirostat_v2 = true;
    cfg.mirostat_tau = 3.0;
    cfg.mirostat_eta = 0.2;
    cfg.seed = 777;

    let mut state = AdvancedSamplerState::new(&cfg);
    assert!((state.mirostat_mu - 6.0).abs() < 1e-6);

    // Very peaked logits: chosen token has probability ~1 => surprise ~0 < tau (3.0)
    // error = surprise - tau < 0 => mu -= eta * error => mu increases!
    let peaked = [20.0f32, 0.0, 0.0, 0.0];
    let mu_before = state.mirostat_mu;
    let res = state.sample(&peaked, &cfg).expect("mirostat sample");
    assert_eq!(res.token_id, 0);
    assert!(
        state.mirostat_mu > mu_before,
        "mu should increase when surprise < tau ({} -> {})",
        mu_before,
        state.mirostat_mu
    );

    // Uniform logits over 64 tokens: surprise = log2(64) = 6.0 > tau (3.0)
    // error = +3.0 => mu decreases by 0.2 * 3.0 = 0.6
    let uniform = vec![0.0f32; 64];
    let mu_mid = state.mirostat_mu;
    let _ = state
        .sample(&uniform, &cfg)
        .expect("mirostat uniform sample");
    assert!(
        (state.mirostat_mu - (mu_mid - 0.6)).abs() < 1e-4,
        "expected mu={} got {}",
        mu_mid - 0.6,
        state.mirostat_mu
    );
    println!("[PASS] Mirostat v2 verified");
}

#[test]
fn test_beam_search_decoder() {
    let eos = 0usize;

    // Length penalty = 0.0 (no length normalization) vs 1.5 (favors longer sequences)
    let mut short_pref = BeamSearchDecoder::new(2, 0.0, eos);
    // Step 1: token 1 (-0.5) vs token 2 (-0.8)
    short_pref.step(&[&[-10.0, 2.0, 1.7, -10.0]]).unwrap();
    assert_eq!(short_pref.active_beams().len(), 2);

    // Step 2:
    // Beam A ([1]): EOS (0) with high logit -> finishes at len 2
    // Beam B ([2]): token 3 with high logit -> continues
    short_pref
        .step(&[
            &[3.0, -10.0, -10.0, -10.0], // Beam [1] -> EOS
            &[-10.0, -10.0, -10.0, 3.0], // Beam [2] -> token 3
        ])
        .unwrap();
    assert_eq!(short_pref.finished_beams().len(), 1);
    assert_eq!(short_pref.finished_beams()[0].tokens, vec![1, 0]);
    assert!(!short_pref.is_done());

    // Step 3: remaining active beam(s) emit EOS
    let n_active = short_pref.active_beams().len();
    let eos_logits = [5.0f32, -10.0, -10.0, -10.0];
    let batch: Vec<&[f32]> = vec![&eos_logits; n_active];
    short_pref.step(&batch).unwrap();

    let best = short_pref.best_hypotheses();
    assert!(!best.is_empty());
    assert!(best[0].finished);
    assert_eq!(best[0].tokens, vec![1, 0]);

    // Now test length_penalty > 0 where a slightly lower raw logprob longer sequence wins
    let mut long_pref = BeamSearchDecoder::new(2, 1.5, eos);
    long_pref.step(&[&[-10.0, 2.0, 1.9, -10.0]]).unwrap();
    long_pref
        .step(&[
            &[2.0, -10.0, -10.0, -10.0], // [1, 0] finishes early
            &[-10.0, -10.0, -10.0, 4.0], // [2, 3] continues with very high prob
        ])
        .unwrap();
    let n_act = long_pref.active_beams().len();
    let cont_logits = [-10.0f32, -10.0, -10.0, 4.0];
    let batch2: Vec<&[f32]> = vec![&cont_logits; n_act];
    long_pref.step(&batch2).unwrap();
    let n_act2 = long_pref.active_beams().len();
    let finish_logits = [4.0f32, -10.0, -10.0, -10.0];
    let batch3: Vec<&[f32]> = vec![&finish_logits; n_act2];
    long_pref.step(&batch3).unwrap();

    let best_long = long_pref.best_hypotheses();
    assert_eq!(best_long[0].tokens, vec![2, 3, 3, 0]);
    println!("[PASS] BeamSearchDecoder (width, length_penalty, EOS management) verified");
}

#[test]
fn test_integrated_constrained_advanced_sampler_pipeline() {
    let schema = JsonSchema::object(
        [
            (
                "status",
                JsonSchema::Enum(vec![JsonValue::String("ok".to_string())]),
            ),
            ("count", JsonSchema::Integer),
        ],
        ["status", "count"],
        false,
    );
    let constraint = JsonSchemaConstraint::new(schema);
    let vocab: &[&str] = &["{", "}", ":", ",", "\"", "status", "count", "ok", "4", "2"];
    let eos_id = vocab.len();

    let mut cfg = AdvancedSamplerConfig::default();
    cfg.temperature = 0.8;
    cfg.min_p = 0.05;
    cfg.dry_multiplier = 0.5;
    cfg.dry_base = 1.75;
    cfg.dry_allowed_length = 2;
    cfg.top_logprobs = 2;
    cfg.logit_bias.insert(8, 1.5); // bias towards '4'
    cfg.seed = 2026;

    let mut state = AdvancedSamplerState::new(&cfg);
    let mut rng = TestRng::new(2026);
    let mut text = String::new();

    for step in 0..40 {
        let mut logits = rng.random_logits(vocab.len() + 1);
        constraint.mask_logits(&text, vocab, &mut logits[..vocab.len()]);
        if !constraint.is_complete(&text) {
            logits[eos_id] = f32::NEG_INFINITY;
        } else if step > 10 {
            logits[eos_id] += 5.0;
        }
        let sampled = state.sample(&logits, &cfg).expect("integrated sample");
        assert!(!sampled.top_logprobs.is_empty());
        assert!(sampled.logprob.is_finite());
        if sampled.token_id == eos_id {
            break;
        }
        text.push_str(vocab[sampled.token_id]);
    }

    assert!(constraint.is_complete(&text), "incomplete JSON: {}", text);
    let parsed = parse_json(&text).expect("valid JSON");
    match parsed {
        JsonValue::Object(m) => {
            assert_eq!(m.get("status"), Some(&JsonValue::String("ok".to_string())));
            assert!(matches!(m.get("count"), Some(JsonValue::Integer(_))));
        }
        _ => panic!("expected object"),
    }
    println!(
        "[PASS] Integrated Constrained Decoding + AdvancedSampler pipeline: {}",
        text
    );
}

use voltasass_engine::generate::{
    GenerateOptions, GenerateParams, GenerationDecoder, GenerationEvent, StopReason, TokenBytes,
};
use voltasass_engine::sampling::Sampler;

struct Pieces<'a>(&'a [&'a [u8]]);
impl TokenBytes for Pieces<'_> {
    fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn std::error::Error>> {
        self.0
            .get(id)
            .copied()
            .ok_or_else(|| "missing token".into())
    }
}

#[test]
fn production_constraints_split_utf8_and_eos() {
    // Both valid pieces and incomplete byte tokens compete with high-scoring
    // invalid alternatives, padding, and premature EOS at every prediction.
    let json = JsonSchemaConstraint::new(JsonSchema::Enum(vec![JsonValue::String("砂".into())]));
    let grammar = GbnfGrammar::parse("root ::= \"\\\"砂\\\"\"").unwrap();
    let regex = RegexConstraint::new("\"砂\"").unwrap();
    let unicode = "砂".as_bytes();
    let vocab = Pieces(&[
        b"\"",
        &unicode[..1],
        &unicode[1..2],
        &unicode[2..],
        b"X",
        &[0xf0],
        &[0xff],
    ]);
    let eos = 8;
    let params = GenerateParams {
        sampler: Sampler {
            temperature: 0.8,
            ..Default::default()
        },
        ..Default::default()
    };
    for rule in [&json as &dyn LogitConstraint, &grammar, &regex] {
        let mut advanced = AdvancedSamplerConfig {
            min_p: 0.8,
            dry_multiplier: 1.0,
            top_logprobs: 9,
            ..Default::default()
        };
        advanced.logit_bias.insert(4, 100.);
        let mut decode = GenerationDecoder::new(
            &vocab,
            9,
            &[eos],
            &[],
            &params,
            GenerateOptions {
                advanced: Some(advanced),
                constraint: Some(rule),
                ..Default::default()
            },
        )
        .unwrap();
        let mut text = String::new();
        for expected in [0, 1, 2, 3, 0, eos] {
            let mut logits = [3., 3., 3., 3., 50., 50., 50., 50., 50.];
            let mut sampled = None;
            let (id, stop) = decode
                .step(&mut logits, |ev| {
                    match ev {
                        GenerationEvent::Content(s) => text.push_str(s),
                        GenerationEvent::Logprobs(p) => sampled = Some(p),
                        _ => panic!("unexpected parsed event"),
                    }
                    true
                })
                .unwrap();
            assert_eq!(id, expected);
            assert_eq!(stop, (id == eos).then_some(StopReason::Eos(eos)));
            assert_eq!(sampled.unwrap().top_logprobs, [(expected, 0.)]);
        }
        assert_eq!(decode.finish(|_| true).unwrap(), None);
        assert_eq!(text, "\"砂\"");
        assert!(rule.is_complete(&text));
    }
}

#[test]
fn production_filters_prompt_history_and_mirostat_state() {
    let base = Sampler {
        temperature: 1.0,
        seed: 1234,
        ..Default::default()
    };
    let cfg = AdvancedSamplerConfig {
        dry_allowed_length: 1,
        dry_multiplier: 5.,
        min_p: 0.8,
        top_logprobs: 2,
        ..Default::default()
    };
    let mut sampler = base.with_advanced(cfg, &[0, 1, 0]).unwrap();
    let p = sampler.sample(&[-20., 3., 2.]).unwrap();
    assert_eq!(p.token_id, 2);
    assert_eq!(p.top_logprobs[0].0, 2);

    let cfg = AdvancedSamplerConfig {
        mirostat_v2: true,
        mirostat_tau: 2.,
        mirostat_eta: 1.,
        temperature: 1.,
        seed: base.seed,
        top_logprobs: 3,
        ..Default::default()
    };
    let mut reference = AdvancedSamplerState::new(&cfg);
    let mut sampler = base.with_advanced(cfg.clone(), &[]).unwrap();
    for step in 0..32 {
        let logits = if step % 2 == 0 {
            [0.; 8]
        } else {
            [2., 1., 0., -1., -2., -3., -4., -5.]
        };
        assert_eq!(
            sampler.sample(&logits).unwrap(),
            reference.sample(&logits, &cfg).unwrap()
        );
    }

    let cfg = AdvancedSamplerConfig {
        typical_p: 1.,
        xtc_probability: 1.,
        xtc_threshold: 0.2,
        ..Default::default()
    };
    let mut sampler = Sampler { top_k: 2, ..base }
        .with_advanced(cfg, &[])
        .unwrap();
    assert_eq!(sampler.sample(&[4., 3., 1.]).unwrap().token_id, 1);
}

#[test]
fn production_tag_stream_preserves_payload_order_and_stop() {
    let chunks: &[&[u8]] = &[
        b"A<th",
        b"ink>thought <tool_call>",
        b"</think>B<tool_",
        br#"call>{"name":"lookup","arguments":"<think>x</think></tool_call>"}</tool_call>C<thi"#,
        b"STOPignored",
    ];
    let pieces = Pieces(chunks);
    let params = GenerateParams {
        stop_sequences: vec!["STOP".into()],
        ..Default::default()
    };
    let mut decode = GenerationDecoder::new(
        &pieces,
        chunks.len(),
        &[],
        &[],
        &params,
        GenerateOptions {
            parse_reasoning: true,
            parse_tool_calls: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut rendered = String::new();
    for expected in 0..chunks.len() {
        let mut logits = vec![0.; chunks.len()];
        logits[expected] = 1.;
        let (id, stop) = decode
            .step(&mut logits, |ev| {
                match ev {
                    GenerationEvent::Content(s) => rendered.push_str(s),
                    GenerationEvent::Reasoning(s) => rendered.push_str(&format!("({s})")),
                    GenerationEvent::ToolCall(call) => {
                        assert_eq!(call.arguments_json, "<think>x</think></tool_call>");
                        rendered.push_str(&format!("[{}]", call.name));
                    }
                    _ => panic!("unexpected metadata"),
                }
                true
            })
            .unwrap();
        assert_eq!(id, expected);
        assert_eq!(
            stop,
            (expected == chunks.len() - 1).then_some(StopReason::StopSequence)
        );
    }
    assert_eq!(rendered, "A(thought <tool_call>)B[lookup]C<thi");
}

#[test]
fn production_constraint_errors_on_dead_end_and_incomplete_length_cap() {
    let regex = RegexConstraint::new("ab").unwrap();
    let pieces = Pieces(&[b"a", b"X"]);
    let params = GenerateParams::default();
    let mut decoder = GenerationDecoder::new(
        &pieces,
        2,
        &[],
        &[],
        &params,
        GenerateOptions {
            constraint: Some(&regex),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(decoder.step(&mut [1., 2.], |_| true).unwrap(), (0, None));
    assert!(decoder.step(&mut [1., 2.], |_| true).is_err());
    assert!(decoder.finish(|_| true).is_err());
}

#[test]
fn requesting_logprobs_preserves_seeded_base_draws() {
    let mut base = Sampler {
        temperature: 0.75,
        seed: 2026,
        top_k: 4,
        top_p: 0.9,
    };
    let mut reporting = base
        .with_advanced(
            AdvancedSamplerConfig {
                top_logprobs: 2,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    for i in 0..48 {
        let logits = [i as f32 % 4., 2., -2., 1., 3.];
        let sample = reporting.sample(&logits).unwrap();
        assert_eq!(sample.token_id, base.sample(&logits).unwrap());
        assert_eq!(sample.top_logprobs.len(), 2);
    }
}

#[test]
fn bulk_masks_match_individual_prefix_checks() {
    let recursive = GbnfGrammar::parse("root ::= (\"a\" root \"b\")?").unwrap();
    let regex = RegexConstraint::new("(ab|a)*c?").unwrap();
    let json = JsonSchemaConstraint::new(JsonSchema::array(JsonSchema::String));
    let tokens = [
        "", "a", "bb", "b", "ab", "c", "[]", "[", "\"", "\"]", "bad", "xx",
    ];
    for rule in [&recursive as &dyn LogitConstraint, &regex, &json] {
        for prefix in ["", "a", "aa", "aab", "ab", "oops", "[", "[\""] {
            let mut logits = [1.; 12];
            logits[11] = f32::NEG_INFINITY;
            rule.mask_logits(prefix, &tokens, &mut logits);
            for (i, piece) in tokens.iter().enumerate() {
                assert_eq!(
                    logits[i].is_finite(),
                    i != 11 && rule.is_prefix_valid(&format!("{prefix}{piece}"))
                );
            }
        }
    }
}

#[test]
fn production_decoder_min_p_typical_and_mirostat() {
    let pieces = Pieces(&[b"a", b"b", b"c", b"d"]);
    let logits = [0.50f32.ln(), 0.25f32.ln(), 0.24f32.ln(), 0.01f32.ln()];
    for (min_p, typical_p, expected) in [(0.9, 1., 0), (0., 0.1, 1)] {
        for seed in 0..16 {
            let params = GenerateParams {
                sampler: Sampler {
                    temperature: 1.,
                    seed,
                    ..Default::default()
                },
                ..Default::default()
            };
            let options = GenerateOptions {
                advanced: Some(AdvancedSamplerConfig {
                    min_p,
                    typical_p,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut dec = GenerationDecoder::new(&pieces, 4, &[], &[], &params, options).unwrap();
            assert_eq!(
                dec.step(&mut logits.clone(), |_| true).unwrap(),
                (expected, None)
            );
        }
    }
    let cfg = AdvancedSamplerConfig {
        mirostat_v2: true,
        mirostat_tau: 1.,
        mirostat_eta: 0.5,
        top_logprobs: 2,
        ..Default::default()
    };
    let params = GenerateParams {
        sampler: Sampler {
            temperature: 1.,
            seed: cfg.seed,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut state = AdvancedSamplerState::new(&cfg);
    let mut dec = GenerationDecoder::new(
        &pieces,
        4,
        &[],
        &[],
        &params,
        GenerateOptions {
            advanced: Some(cfg.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    for _ in 0..32 {
        let expected = state.sample(&logits, &cfg).unwrap();
        let (id, stop) = dec
            .step(&mut logits.clone(), |ev| {
                if let GenerationEvent::Logprobs(p) = ev {
                    assert_eq!(p, expected);
                }
                true
            })
            .unwrap();
        assert_eq!((id, stop), (expected.token_id, None));
    }
}

#[test]
fn constrained_stop_validates_only_visible_bytes() {
    let rule = RegexConstraint::new("ok").unwrap();
    let params = GenerateParams {
        stop_sequences: vec!["STOP".into()],
        ..Default::default()
    };
    let pieces = Pieces(&[
        b"okSTOP",
        b"ok",
        b"ST",
        b"OP",
        b"okSTOP\xf0",
        b"oSTOP",
        b"X",
        b"ok\xffSTOP",
    ]);
    for ids in [&[0][..], &[1, 2, 3], &[4]] {
        let mut dec = GenerationDecoder::new(
            &pieces,
            9,
            &[8],
            &[],
            &params,
            GenerateOptions {
                constraint: Some(&rule),
                ..Default::default()
            },
        )
        .unwrap();
        let mut visible = String::new();
        for (i, &id) in ids.iter().enumerate() {
            let mut logits = [f32::NEG_INFINITY; 9];
            logits[id] = 1.;
            logits[5] = 9.;
            logits[6] = 9.;
            logits[7] = 9.;
            if id == 3 {
                logits[8] = 9.;
            }
            let result = dec
                .step(&mut logits, |ev| {
                    if let GenerationEvent::Content(s) = ev {
                        visible.push_str(s);
                    }
                    true
                })
                .unwrap();
            assert_eq!(
                result,
                (id, (i + 1 == ids.len()).then_some(StopReason::StopSequence))
            );
        }
        assert_eq!(dec.finish(|_| true).unwrap(), None);
        assert_eq!(visible, "ok");
    }
}

#[test]
fn tool_close_inside_escaped_string_across_chunks() {
    let input = r#"<tool_call>{"name":"echo","arguments":{"s":"\"</tool_call>\\"}}</tool_call>"#;
    for split in 0..=input.len() {
        let mut parser = ToolCallParser::new();
        let mut events = parser.push(&input[..split]);
        let rest = parser.push(&input[split..]);
        events.tool_calls.extend(rest.tool_calls);
        assert!(
            events.content.is_empty()
                && rest.content.is_empty()
                && parser.finish().content.is_empty()
        );
        assert_eq!(events.tool_calls.len(), 1);
        assert_eq!(
            events.tool_calls[0].arguments_json,
            r#"{"s":"\"</tool_call>\\"}"#
        );
    }
}

#[test]
fn nesting_limits_cover_json_groups_and_quantifiers() {
    let rule = JsonSchemaConstraint::new(JsonSchema::Any);
    let valid = format!("{}0{}", "[".repeat(64), "]".repeat(64));
    assert!(parse_json(&valid).is_ok() && rule.is_complete(&valid));
    let opens = "[".repeat(1024);
    assert!(!rule.is_prefix_valid(&opens));
    let nested = format!("{opens}0{}", "]".repeat(1024));
    assert!(parse_json(&nested).is_err() && !rule.is_complete(&nested));
    for pattern in [
        format!("{}a{}", "(".repeat(1024), ")".repeat(1024)),
        format!("a{}", "?".repeat(1024)),
    ] {
        assert!(RegexConstraint::new(&pattern).is_err());
        assert!(
            GbnfGrammar::parse(&format!("root ::= {}", pattern.replace('a', "\"a\""))).is_err()
        );
    }
}

#[test]
fn json_escape_decoding_and_key_prefixes_agree() {
    let key = "\u{1f600}";
    let rule =
        JsonSchemaConstraint::new(JsonSchema::object([(key, JsonSchema::Null)], [key], false));
    let json = r#"{"\uD83D\uDE00":null}"#;
    for i in 0..=json.len() {
        assert!(rule.is_prefix_valid(&json[..i]));
    }
    assert!(rule.is_complete(json));
    assert_eq!(
        parse_json(r#""\uD83D\uDE00""#).unwrap(),
        JsonValue::String(key.into())
    );
    let string = JsonSchemaConstraint::new(JsonSchema::String);
    for bad in [
        r#""\u+123""#,
        r#""\uD83D""#,
        r#""\uDE00""#,
        r#""\uD83D\u0061""#,
    ] {
        assert!(parse_json(bad).is_err() && !string.is_prefix_valid(bad));
    }
}

#[test]
fn mirostat_reopens_support_after_singleton_fallback() {
    let cfg = AdvancedSamplerConfig {
        temperature: 1.,
        mirostat_v2: true,
        mirostat_tau: 1.,
        mirostat_eta: 0.5,
        ..Default::default()
    };
    let mut state = AdvancedSamplerState::new(&cfg);
    for expected in [2.5, 3., 2.] {
        let token = state.sample(&[0.; 8], &cfg).unwrap();
        assert_eq!(state.mirostat_mu, expected);
        assert!((token.logprob + 8.0_f32.ln()).abs() < 1e-6);
    }
    // At mu=2 the weights 4 and 3 survive and the weight 1 is discarded.
    let mut state = AdvancedSamplerState::new(&cfg);
    let weights = [4.0_f32, 3.0, 1.0];
    let chosen = state.sample(&weights.map(f32::ln), &cfg).unwrap().token_id;
    let surprise = -(weights[chosen] / 7.0).log2();
    assert!((state.mirostat_mu - (2.0 - 0.5 * (surprise - 1.0))).abs() < 1e-6);
}

#[test]
fn xtc_categorical_never_selects_underflowed_tail() {
    let cfg = AdvancedSamplerConfig {
        temperature: 1.,
        xtc_threshold: 0.,
        xtc_probability: 1.,
        ..Default::default()
    };
    let mut state = AdvancedSamplerState::new(&cfg);
    for _ in 0..16 {
        assert_eq!(state.sample(&[0., -1., -1000.], &cfg).unwrap().token_id, 1);
    }
}
