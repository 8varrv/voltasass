use std::{error::Error, path::Path};
use voltasass_engine::{
    ref_layer::{forward_reference, ReferenceCache},
    safetensors::Safetensors,
    tokenizer::Tokenizer,
    *,
};
use voltasass_pack::{quantize_paired_gate_up, quantize_q4s_qpn};
use voltasass_runtime::CudaDriver;
use voltasass_verify::error_report;

fn bilingual_chat(model: &mut QwenModel, tok: &Tokenizer) -> Result<(), Box<dyn Error>> {
    use chat::{chatml, ChatMessage};
    let first = ChatMessage {
        role: "user",
        content: "日本語で答えてください。Hello は日本語で何と言いますか？",
    };
    let prompt = tok.encode(&chatml(&[first.clone()], Some(false)));
    let params = GenerateParams {
        max_tokens: 48,
        ..Default::default()
    };
    let mut session = Session::new(model, tok);
    let mut text = String::new();
    let mut chunks = Vec::new();
    let a = session.generate_stream(&prompt, &params, |s| {
        chunks.push(s.to_owned());
        text.push_str(s);
        true
    })?;
    println!("Bilingual stream: {chunks:?}, termination {:?}", a.reason);
    assert!(matches!(a.reason, StopReason::Eos(_)));
    assert_eq!(text, tok.decode(&a.tokens)?);
    assert!(text.contains("日本語") && text.contains("Hello") && !text.contains('\u{fffd}'));
    let previous = format!("<think>\n\n</think>\n\n{text}");
    let second = tok.encode(&chatml(
        &[
            first,
            ChatMessage {
                role: "assistant",
                content: &previous,
            },
            ChatMessage {
                role: "user",
                content: "Now repeat exactly: Goodbye.",
            },
        ],
        Some(false),
    ));
    let prefix = session
        .committed_tokens()
        .iter()
        .zip(&second)
        .take_while(|(a, b)| a == b)
        .count();
    let b = session.generate_stream(&second, &params, |_| true)?;
    assert!(prefix >= prompt.len());
    assert_eq!((b.reused, b.prefilled), (prefix, second.len() - prefix));
    let replay = session.generate_stream(
        &prompt,
        &GenerateParams {
            max_tokens: 1,
            ..Default::default()
        },
        |_| true,
    )?;
    assert_eq!((replay.reused, replay.prefilled), (prompt.len(), 0));
    assert_eq!(replay.tokens, a.tokens[..1]);
    drop(session);
    let fresh = Session::new(model, tok).generate_stream(&second, &params, |_| true)?;
    assert_eq!(b.tokens, fresh.tokens);
    assert_eq!(b.reason, fresh.reason);
    assert_eq!((fresh.reused, fresh.prefilled), (0, second.len()));
    println!("Chat turn 2: reused {prefix}, prefilled {}, cold prefilled {}, identical next IDs {:?}, {:?}",b.prefilled,fresh.prefilled,b.tokens,b.reason);
    Ok(())
}

// Pack whole matrices independently from the production loader's tiled joins.
fn reference_weights(
    f: &mut Safetensors,
    c: ModelConfig,
) -> Result<PackedLayerWeights, Box<dyn Error>> {
    let (h, q, kv, i) = (
        c.hidden_size,
        c.q_width(),
        c.kv_width(),
        c.intermediate_size,
    );
    let mut read = |part: &str, n| f.read_range(&format!("model.layers.0.{part}.weight"), 0, n);
    let mut qkv = read("self_attn.q_proj", q * h)?;
    qkv.extend(read("self_attn.k_proj", kv * h)?);
    qkv.extend(read("self_attn.v_proj", kv * h)?);
    Ok(PackedLayerWeights {
        qkv_bias: None,
        qkv_proj: quantize_q4s_qpn(&qkv, q + 2 * kv, h, 128)?,
        o_proj: quantize_q4s_qpn(&read("self_attn.o_proj", h * q)?, h, q, 128)?,
        gate_up: quantize_paired_gate_up(
            &read("mlp.gate_proj", i * h)?,
            &read("mlp.up_proj", i * h)?,
            i,
            h,
            128,
        )?,
        down_proj: quantize_q4s_qpn(&read("mlp.down_proj", h * i)?, h, i, 128)?,
        input_ln: read("input_layernorm", h)?,
        post_attn_ln: read("post_attention_layernorm", h)?,
        q_norm: Some(read("self_attn.q_norm", c.head_dim)?),
        k_norm: Some(read("self_attn.k_norm", c.head_dim)?),
    })
}
#[test]
fn live_checkpoint() -> Result<(), Box<dyn Error>> {
    let dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    let path = dir.join("model.safetensors");
    if !path.try_exists()? {
        println!("skip: {} does not exist", path.display());
        return Ok(());
    }
    let tok = Tokenizer::load(dir.join("tokenizer.json"))?;
    let prompts = ["The capital of France is", "2 + 2 ="];
    let p = prompts.map(|s| tok.encode(s));
    assert_eq!(p[0], [785, 6722, 315, 9625, 374]);
    assert_eq!(p[1], [17, 488, 220, 17, 284]);
    assert_eq!(tok.encode("e\u{301}"), tok.encode("é"));
    assert_eq!(tok.encode("<|im_end|>"), [151645]);
    let unicode = "今日は café 🙂\n<|im_start|>";
    assert_eq!(tok.decode(&tok.encode(unicode))?, unicode);
    let cfg = QwenConfig::from_json(dir.join("config.json"), 256)?;
    assert_eq!(
        (
            cfg.num_layers,
            cfg.layer.hidden_size,
            cfg.layer.q_width(),
            cfg.vocab_size
        ),
        (28, 1024, 2048, 151936)
    );
    assert!(cfg.tie_word_embeddings);
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    let ctx = driver.retain_primary(dev.ordinal)?;
    let before = ctx.memory_info()?.0;
    let mut m = load_model_from_safetensors(&path, cfg.clone(), ctx.clone())?;
    assert!(m.has_hmma_prefill());
    let after = ctx.memory_info()?.0;
    let tokens: Vec<u32> = tok
        .encode("The next sentence describes a small experiment in language modeling.")
        .into_iter()
        .cycle()
        .take(32)
        .map(|v| v as u32)
        .collect();
    let start = std::time::Instant::now();
    let serial = m.prefill_serial(&tokens)?;
    let st = start.elapsed().as_secs_f64();
    let reference = m.forward_token(tokens[31] as usize, 31)?;
    let start = std::time::Instant::now();
    let batched = m.prefill_tokens(&tokens)?;
    let bt = start.elapsed().as_secs_f64();
    let logits = m.prefill_logits(&tokens)?;
    let r = error_report(
        &reference.into_iter().map(f64::from).collect::<Vec<_>>(),
        &logits.into_iter().map(f64::from).collect::<Vec<_>>(),
    );
    println!("32-token serial {:.3}ms {:.2} tok/s, batch {:.3}ms {:.2} tok/s; ids {serial}/{batched}; {r:?}",st*1000.,32./st,bt*1000.,32./bt);
    assert_eq!(serial, batched);
    assert!(r.l2_rel <= 5e-4 && r.non_finite_count == 0);
    bilingual_chat(&mut m, &tok)?;
    println!(
        "{}: free VRAM before={before} after={after} delta={} bytes",
        dev.name,
        before - after
    );
    {
        let mut f = Safetensors::open(&path)?;
        let w = reference_weights(&mut f, cfg.layer)?;
        let mut cache = ReferenceCache::default();
        // Position 0 alone cannot detect wrong Q/K norm or RoPE: the single
        // attention weight is always one. Exercise a second real token as well.
        for (pos, &id) in p[0][..2].iter().enumerate() {
            let h = cfg.layer.hidden_size;
            let x = f
                .read_range("model.embed_tokens.weight", id * h, h)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            let reference = forward_reference(cfg.layer, &w, &mut cache, &x, pos);
            let gpu = m
                .probe_layer_zero(id, pos)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            let r = error_report(&reference, &gpu);
            println!("layer 0 pos={pos} id={id}: {r:?}");
            assert_eq!(r.non_finite_count, 0);
            assert!(r.l2_rel <= 5e-4);
        }
    }
    for ((text, ids), expected_start) in prompts.iter().zip(&p).zip([" Paris", " 4"]) {
        let (out, time) = m.generate(ids, 32)?;
        assert_eq!(out.len(), 32);
        let s = tok.decode(&out)?;
        assert!(
            s.starts_with(expected_start),
            "unexpected continuation {s:?}"
        );
        println!(
            "prompt={text:?}\ncontinuation={s:?}\n31 decode steps {:.6}s {:.3} tok/s",
            time.as_secs_f64(),
            31. / time.as_secs_f64()
        );
    }
    drop(m);
    // Equal, two-page capacity for cache accounting. Repeat both prompts after
    // warmup; compare exact graph vs eager IDs, not just decoded prefixes.
    let cfg = QwenConfig {
        max_seq_len: 256,
        ..cfg
    };
    let mut boundary_reference = vec![];
    for kv_format in [KvFormat::Fp32, KvFormat::Fp16, KvFormat::Int8] {
        let before = ctx.memory_info()?.0;
        let mut model = load_model_with_options(
            dir,
            cfg.clone(),
            ctx.clone(),
            DecodeOptions {
                kv_format,
                graph: false,
            },
        )?;
        let after = ctx.memory_info()?.0;
        println!(
            "{kv_format:?}: KV allocation={} bytes, total resident delta={} bytes",
            model.kv_cache_bytes(),
            before.saturating_sub(after)
        );
        let mut eager = [vec![], vec![]];
        for graph in [false, true] {
            model.set_graph(graph)?;
            for (idx, ids) in p.iter().enumerate() {
                for (pos, &id) in ids.iter().enumerate() {
                    let logits = model.forward_token(id, pos)?;
                    assert!(logits.iter().all(|x| x.is_finite()));
                    assert_eq!(
                        Some(model.forward_greedy(id, pos)?),
                        greedy_next_token(&logits)
                    );
                }
                let (out, _) = model.generate(ids, 32)?;
                let text = tok.decode(&out)?;
                assert!(
                    text.starts_with([" Paris", " 4"][idx]),
                    "{kv_format:?} {text}"
                );
                if graph {
                    assert_eq!(eager[idx], out)
                } else {
                    eager[idx] = out.clone()
                }
                let mut times = vec![];
                for _ in 0..3 {
                    let (replay, time) = model.generate(ids, 32)?;
                    assert_eq!(replay, out);
                    times.push(time);
                }
                times.sort();
                println!("{kv_format:?} graph={graph} {text:?}: median {:.3} tok/s (31 steps, seconds {:?})",31./times[1].as_secs_f64(), times.iter().map(|d|d.as_secs_f64()).collect::<Vec<_>>());
            }
        }
        // Exercise both sides of the physical page boundary. Reuse exactly the
        // same token stream to isolate cache error from autoregressive drift.
        for pos in 0..130 {
            let id = p[0][pos % 5];
            let y = model.probe_layer_zero(id, pos)?;
            if pos >= 127 {
                let cur = y.into_iter().map(f64::from).collect::<Vec<_>>();
                if kv_format == KvFormat::Fp32 {
                    boundary_reference.push(cur);
                } else {
                    let r = error_report(&boundary_reference[pos - 127], &cur);
                    assert_eq!(r.non_finite_count, 0);
                    println!("{kv_format:?} layer 0 vs FP32 KV pos={pos}: {r:?}");
                    if kv_format == KvFormat::Fp16 {
                        assert!(r.l2_rel < 0.001);
                    }
                    // The INT8 correctness oracle uses the dequantized cache,
                    // not unquantized keys/values: see real_g64_attention_at_page_boundary.
                }
            }
        }
    }
    Ok(())
}
