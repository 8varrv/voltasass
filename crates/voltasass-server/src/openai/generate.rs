use super::output_parser::{parse_tool_payload, ChatOutput, ChatOutputParser, Response};
use super::*;

const GGUF_EOS_TOKEN_IDS: [usize; 2] = [248046, 248044];

fn format_logprob_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn format_bytes_array(bytes: &[u8]) -> String {
    let mut out = String::from("[");
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push(']');
    out
}

fn format_chat_logprob_entry(lp: &TokenLogprob, tok: &dyn TokenBytes, top_k: usize) -> String {
    let bytes = tok.token_bytes(lp.token_id).unwrap_or(&[]);
    let token = String::from_utf8_lossy(bytes);
    let mut top = String::new();
    for (i, &(id, prob)) in lp.top_logprobs.iter().take(top_k).enumerate() {
        if i > 0 {
            top.push(',');
        }
        let tb = tok.token_bytes(id).unwrap_or(&[]);
        let ts = String::from_utf8_lossy(tb);
        top.push_str(&format!(
            r#"{{"token":{},"logprob":{},"bytes":{}}}"#,
            quote(&ts),
            format_logprob_f32(prob),
            format_bytes_array(tb)
        ));
    }
    format!(
        r#"{{"token":{},"logprob":{},"bytes":{},"top_logprobs":[{top}]}}"#,
        quote(&token),
        format_logprob_f32(lp.logprob),
        format_bytes_array(bytes)
    )
}

fn format_text_logprobs(entries: &[TokenLogprob], tok: &dyn TokenBytes, top_k: usize) -> String {
    let mut tokens = String::new();
    let mut probs = String::new();
    let mut tops = String::new();
    for (i, lp) in entries.iter().enumerate() {
        if i > 0 {
            tokens.push(',');
            probs.push(',');
            tops.push(',');
        }
        let bytes = tok.token_bytes(lp.token_id).unwrap_or(&[]);
        tokens.push_str(&quote(&String::from_utf8_lossy(bytes)));
        probs.push_str(&format_logprob_f32(lp.logprob));
        let mut map = String::from("{");
        for (j, &(id, prob)) in lp.top_logprobs.iter().take(top_k).enumerate() {
            if j > 0 {
                map.push(',');
            }
            let tb = tok.token_bytes(id).unwrap_or(&[]);
            map.push_str(&format!(
                "{}:{}",
                quote(&String::from_utf8_lossy(tb)),
                format_logprob_f32(prob)
            ));
        }
        map.push('}');
        tops.push_str(&map);
    }
    format!(r#","logprobs":{{"tokens":[{tokens}],"token_logprobs":[{probs}],"top_logprobs":[{tops}]}}"#)
}

fn first_stop_pos(bytes: &[u8], stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|s| bytes.windows(s.len()).position(|w| w == s.as_bytes()))
        .min()
}

#[allow(clippy::too_many_arguments)]
fn stream_multimodal(
    model: &mut QwenModel,
    tok: &dyn TokenBytes,
    ids: &[usize],
    visual_embeddings: &[Vec<f32>],
    params: &GenerateParams,
    options: GenerateOptions<'_>,
    emit: &mut impl FnMut(GenerationEvent<'_>) -> bool,
) -> Result<Generation, Box<dyn Error>> {
    let cfg = model.config();
    if ids.is_empty()
        || ids
            .len()
            .checked_add(params.max_tokens.saturating_sub(1))
            .is_none_or(|n| n > cfg.max_seq_len)
    {
        return Err("empty or oversized multimodal generation request".into());
    }
    if params.max_tokens == 0 {
        return Ok(Generation {
            tokens: Vec::new(),
            reason: StopReason::MaxTokens,
            reused: 0,
            prefilled: 0,
        });
    }
    let total_floats: usize = visual_embeddings.iter().map(Vec::len).sum();
    let mut flat_visual = Vec::with_capacity(total_floats);
    for emb in visual_embeddings {
        flat_visual.extend_from_slice(emb);
    }
    let special = VisionSpecialTokens::qwen_vl_default();
    let mut decoder = GenerationDecoder::new(
        tok,
        cfg.vocab_size,
        &cfg.eos_token_ids,
        ids,
        params,
        options,
    )?;
    let mut logits = model.prefill_with_visual_embeddings_logits(ids, &flat_visual, special)?;
    let mut tokens = Vec::with_capacity(params.max_tokens);
    let mut reason;
    loop {
        let (id, stop) = decoder.step(&mut logits, &mut *emit)?;
        if let Some(StopReason::Eos(eos_id)) = stop {
            reason = StopReason::Eos(eos_id);
            break;
        }
        tokens.push(id);
        if let Some(stop_reason) = stop {
            reason = stop_reason;
            break;
        }
        if tokens.len() >= params.max_tokens {
            reason = StopReason::MaxTokens;
            break;
        }
        let pos = ids.len() + tokens.len() - 1;
        logits = model.forward_token(id, pos)?;
    }
    if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
        if let Some(stop_reason) = decoder.finish(&mut *emit)? {
            reason = stop_reason;
        }
    }
    Ok(Generation {
        tokens,
        reason,
        reused: 0,
        prefilled: ids.len(),
    })
}

struct SpecRunSummary {
    reused: usize,
    proposed: usize,
    accepted: usize,
    steps: usize,
    decode: Duration,
}

fn stream_callback_tokens(
    tok: &dyn TokenBytes,
    ids: &[usize],
    params: &GenerateParams,
    emit: &mut impl FnMut(GenerationEvent<'_>) -> bool,
    drive: impl FnOnce(&mut dyn FnMut(usize) -> bool) -> Result<SpecRunSummary, Box<dyn Error>>,
) -> Result<(Generation, Option<SpeculativeStats>), Box<dyn Error>> {
    if params.max_tokens == 0 {
        return Ok((
            Generation {
                tokens: Vec::new(),
                reason: StopReason::MaxTokens,
                reused: 0,
                prefilled: 0,
            },
            None,
        ));
    }
    let mut tokens = Vec::with_capacity(params.max_tokens);
    let mut pending = Vec::new();
    let mut reason = StopReason::MaxTokens;
    let mut decode_err: Option<Box<dyn Error>> = None;
    let run = {
        let mut on_token = |id: usize| {
            if GGUF_EOS_TOKEN_IDS.contains(&id) || params.eos_token_ids.contains(&id) {
                reason = StopReason::Eos(id);
                return false;
            }
            tokens.push(id);
            let bytes = match tok.token_bytes(id) {
                Ok(b) => b,
                Err(e) => {
                    decode_err = Some(e);
                    return false;
                }
            };
            pending.extend_from_slice(bytes);
            if let Some(hit) = first_stop_pos(&pending, &params.stop_sequences) {
                if hit > 0
                    && !emit(GenerationEvent::Content(&String::from_utf8_lossy(
                        &pending[..hit],
                    )))
                {
                    reason = StopReason::Cancelled;
                } else {
                    reason = StopReason::StopSequence;
                }
                pending.clear();
                return false;
            }
            let hold = params
                .stop_sequences
                .iter()
                .filter_map(|s| {
                    (1..=pending.len().min(s.len().saturating_sub(1)))
                        .rev()
                        .find(|&n| pending.ends_with(&s.as_bytes()[..n]))
                })
                .max()
                .unwrap_or(0);
            let mut end = pending.len() - hold;
            let mut start = 0;
            while let Err(e) = std::str::from_utf8(&pending[start..end]) {
                start += e.valid_up_to();
                match e.error_len() {
                    Some(n) => start += n,
                    None => {
                        end = start;
                        break;
                    }
                }
            }
            if end > 0 {
                if !emit(GenerationEvent::Content(&String::from_utf8_lossy(
                    &pending[..end],
                ))) {
                    reason = StopReason::Cancelled;
                    return false;
                }
                pending.drain(..end);
            }
            true
        };
        drive(&mut on_token)?
    };
    if let Some(err) = decode_err {
        return Err(err);
    }
    if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) && !pending.is_empty() {
        if !emit(GenerationEvent::Content(&String::from_utf8_lossy(&pending))) {
            reason = StopReason::Cancelled;
        }
    }
    let stats = (run.proposed > 0).then(|| SpeculativeStats {
        draft_tokens: run.proposed,
        accepted_tokens: run.accepted,
        verify_steps: run.steps,
        generated_tokens: tokens.len(),
        acceptance_rate: run.accepted as f64 / run.proposed as f64,
        avg_tokens_per_step: if run.steps > 0 {
            tokens.len() as f64 / run.steps as f64
        } else {
            1.0
        },
        decode_tok_s: if run.decode.as_secs_f64() > 0. {
            tokens.len() as f64 / run.decode.as_secs_f64()
        } else {
            0.0
        },
    });
    Ok((
        Generation {
            tokens,
            reason,
            reused: run.reused,
            prefilled: ids.len().saturating_sub(run.reused),
        },
        stats,
    ))
}

pub fn generate(
    mut job: Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let result = generate_reply(&mut job, backend, ids, metrics, tok, name, serial);
    if result.is_err() && !job.ticket.timed_out() {
        job.ticket.cancel();
    }
    result
}

/// Drive a `CachedSession` with any `TokenBytes` implementation (used by tests
/// to validate HTTP/SSE framing, logprobs, and `stream_options` without GPU weights).
pub fn generate_cached_with_vocab(
    conn: &mut http::Connection,
    request: &mut Completion,
    session: &mut dyn CachedSession,
    ids: &[usize],
    tok: &dyn TokenBytes,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let metrics = Mutex::new(Metrics::default());
    let received = Instant::now();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = timestamp.as_secs();
    if let Some(seed) = request.explicit_seed {
        request.policy.sampler.seed = seed;
    } else {
        request.policy.sampler.seed = (timestamp.as_nanos() as u64) ^ serial;
    }
    generate_reply_inner(
        conn,
        request,
        Backend::Cached(session),
        ids,
        &metrics,
        tok,
        None,
        name,
        serial,
        received,
        created,
        || false,
    )
}

fn generate_reply(
    job: &mut Job,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &MeteredTokenizer,
    name: &str,
    serial: u64,
) -> io::Result<()> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = timestamp.as_secs();
    if let Some(seed) = job.request.explicit_seed {
        job.request.policy.sampler.seed = seed;
    } else {
        job.request.policy.sampler.seed = (timestamp.as_nanos() as u64) ^ serial;
    }
    tok.first.set(None);
    let ticket = &job.ticket;
    generate_reply_inner(
        &mut job.conn,
        &mut job.request,
        backend,
        ids,
        metrics,
        tok,
        Some(&tok.first),
        name,
        serial,
        job.received,
        created,
        || ticket.timed_out(),
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_reply_inner(
    conn: &mut http::Connection,
    q: &mut Completion,
    backend: Backend<'_>,
    ids: &[usize],
    metrics: &Mutex<Metrics>,
    tok: &dyn TokenBytes,
    tok_first: Option<&Cell<Option<Instant>>>,
    name: &str,
    serial: u64,
    received: Instant,
    created: u64,
    timed_out: impl Fn() -> bool,
) -> io::Result<()> {
    let n = ids.len();
    let is_anthropic = q.protocol == ApiProtocol::Anthropic;
    let is_tool_constraint = q
        .constraint
        .as_ref()
        .is_some_and(DecodeConstraint::is_tool_call);
    let object = match (q.chat, q.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let prefix = if is_anthropic {
        "msg"
    } else if q.chat {
        "chatcmpl"
    } else {
        "cmpl"
    };
    let message_id = format!("{prefix}-{created}-{serial}");
    let response = Response {
        metadata: format!(
            r#""id":{},"object":"{object}","created":{created},"model":{}"#,
            quote(&message_id),
            quote(name)
        ),
    };
    let mut anth_sse = (is_anthropic && q.stream)
        .then(|| AnthropicSseTranslator::new(&message_id, name, n as u32));
    if q.stream {
        http::begin_sse_with_headers(conn, &q.cors_headers)?;
        if q.chat && !is_anthropic {
            http::event(
                conn,
                &response.frame(r#""delta":{"role":"assistant","content":""}"#, "null", ""),
            )?;
        }
    }
    let mut text = String::new();
    let mut tool_json_buf = String::new();
    let mut constrained_tool_id = 0usize;
    let start = Instant::now();
    let mut parser = (q.chat && q.constraint.is_none()).then(ChatOutputParser::default);
    let mut output = ChatOutput::default();
    let mut first_visible = None;
    let mut wire = Vec::new();
    let mut chat_logprobs: Vec<String> = Vec::new();
    let mut pending_stream_logprobs: Vec<String> = Vec::new();
    let mut text_logprobs: Vec<TokenLogprob> = Vec::new();
    let want_logprobs = q.logprobs;
    let top_logprobs_k = q.requested_top_logprobs;

    let mut deliver = |event: ParsedEvent<'_>, pending_lp: &mut Vec<String>| {
        if let Some(translator) = anth_sse.as_mut() {
            let events = match event {
                ParsedEvent::Content(s) => translator.push(OpenAiStreamDelta::Text(s.to_owned())),
                ParsedEvent::Reasoning(s) => {
                    translator.push(OpenAiStreamDelta::Thinking(s.to_owned()))
                }
                ParsedEvent::ToolCall(call) => {
                    let index = output.num_calls;
                    output.num_calls += 1;
                    let mut evs = translator.push(OpenAiStreamDelta::ToolCallStart {
                        index,
                        id: call.id,
                        name: call.name,
                    });
                    evs.extend(translator.push(OpenAiStreamDelta::ToolCallArguments {
                        index,
                        partial_json: call.arguments_json,
                    }));
                    evs
                }
            };
            for ev in events {
                if http::raw_sse_frame(conn, &ev.to_wire_frame()).is_err() {
                    return false;
                }
            }
            return true;
        }
        let choice = if q.chat {
            output.accept(event, q.stream)
        } else if let ParsedEvent::Content(s) = event {
            if q.stream {
                Some(format!(r#""text":{}"#, quote(s)))
            } else {
                text.push_str(s);
                None
            }
        } else {
            None
        };
        choice.is_none_or(|mut choice| {
            if want_logprobs && q.chat && !pending_lp.is_empty() {
                choice.push_str(&format!(
                    r#","logprobs":{{"content":[{}]}}"#,
                    pending_lp.join(",")
                ));
                pending_lp.clear();
            }
            http::event_buffered(
                &mut conn.socket,
                &response.frame(&choice, "null", ""),
                conn.http11,
                &mut wire,
            )
            .is_ok()
        })
    };
    let mut emit_event = |ev: GenerationEvent<'_>| {
        if timed_out() {
            return false;
        }
        match ev {
            GenerationEvent::Logprobs(lp) => {
                if want_logprobs {
                    if q.chat {
                        let entry = format_chat_logprob_entry(&lp, tok, top_logprobs_k);
                        if q.stream {
                            pending_stream_logprobs.push(entry);
                        } else {
                            chat_logprobs.push(entry);
                        }
                    } else {
                        text_logprobs.push(lp);
                    }
                }
                true
            }
            GenerationEvent::Content(delta) => {
                first_visible.get_or_insert_with(Instant::now);
                if is_tool_constraint {
                    tool_json_buf.push_str(delta);
                    return true;
                }
                match &mut parser {
                    Some(p) => p.push(delta, |ev| deliver(ev, &mut pending_stream_logprobs)),
                    None => deliver(ParsedEvent::Content(delta), &mut pending_stream_logprobs),
                }
            }
            GenerationEvent::Reasoning(s) => {
                first_visible.get_or_insert_with(Instant::now);
                deliver(ParsedEvent::Reasoning(s), &mut pending_stream_logprobs)
            }
            GenerationEvent::ToolCall(call) => {
                first_visible.get_or_insert_with(Instant::now);
                deliver(ParsedEvent::ToolCall(call), &mut pending_stream_logprobs)
            }
        }
    };
    let mut spec_stats = None;
    let generated = match backend {
        Backend::Cached(session) => session.stream(
            ids,
            &q.policy,
            Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref()),
            &mut emit_event,
        ),
        Backend::Multimodal(model) => stream_multimodal(
            model,
            tok,
            ids,
            &q.visual_embeddings,
            &q.policy,
            Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref()),
            &mut emit_event,
        ),
        Backend::Ngram(model, k) => {
            generate_ngram_stream(model, tok, ids, &q.policy, k, |delta| {
                emit_event(GenerationEvent::Content(delta))
            })
            .map(|(generation, stats)| {
                spec_stats = Some(stats);
                generation
            })
        }
        Backend::Hybrid {
            model,
            dflash2,
            dflash2_use_selector,
        } => {
            let options =
                Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref());
            let greedy_unconstrained = q.policy.sampler.temperature == 0.0
                && q.policy.repetition_penalty == 1.0
                && !q.logprobs
                && options.advanced.is_none()
                && options.constraint.is_none();
            if let (true, Some(dflash)) = (greedy_unconstrained, dflash2) {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_dflash2_callback(
                        dflash,
                        ids,
                        q.policy.max_tokens,
                        dflash2_use_selector,
                        false,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: run.reused,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.verify_steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else {
                model.generate_stream(tok, ids, &q.policy, options, &mut emit_event)
            }
        }
        Backend::Qwen4 {
            model,
            spec_method,
            dflash2,
            dflash2_use_selector,
            dflash2_draft_tokens,
        } => {
            let options =
                Completion::generation_options(&mut q.advanced, q.logprobs, q.constraint.as_ref());
            let greedy_unconstrained = q.policy.sampler.temperature == 0.0
                && q.policy.repetition_penalty == 1.0
                && !q.logprobs
                && options.advanced.is_none()
                && options.constraint.is_none();
            if let (true, Some(dflash)) = (greedy_unconstrained, dflash2) {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_dflash2_callback(
                        dflash,
                        ids,
                        q.policy.max_tokens,
                        dflash2_draft_tokens,
                        dflash2_use_selector,
                        false,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: run.reused,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.verify_steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else if greedy_unconstrained && spec_method != SpeculativeMethod::None {
                stream_callback_tokens(tok, ids, &q.policy, &mut emit_event, |on_token| {
                    let run = model.generate_with_spec_callback(
                        ids,
                        q.policy.max_tokens,
                        spec_method,
                        on_token,
                    )?;
                    Ok(SpecRunSummary {
                        reused: 0,
                        proposed: run.proposed,
                        accepted: run.accepted,
                        steps: run.steps,
                        decode: run.decode,
                    })
                })
                .map(|(generation, stats)| {
                    spec_stats = stats;
                    generation
                })
            } else {
                model.generate_stream(tok, ids, &q.policy, options, &mut emit_event)
            }
        }
    };
    if generated
        .as_ref()
        .is_ok_and(|g| g.reason != StopReason::Cancelled)
        && !timed_out()
    {
        if is_tool_constraint && !tool_json_buf.is_empty() {
            let ok = if let Some(call) = parse_tool_payload(&tool_json_buf, &mut constrained_tool_id)
            {
                deliver(ParsedEvent::ToolCall(call), &mut pending_stream_logprobs)
            } else {
                deliver(
                    ParsedEvent::Content(&tool_json_buf),
                    &mut pending_stream_logprobs,
                )
            };
            if !ok {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                ));
            }
        } else if !parser
            .as_mut()
            .is_none_or(|p| p.finish(|ev| deliver(ev, &mut pending_stream_logprobs)))
        {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ));
        }
    }
    let end = Instant::now();
    let generated = match generated {
        Ok(g) => g,
        Err(e) => {
            eprintln!("inference: {e}");
            if q.stream {
                if is_anthropic {
                    let frame = format!(
                        "event: error\ndata: {}\n\n",
                        http::error_body("inference failed", "server_error")
                    );
                    http::raw_sse_frame(conn, &frame)?;
                    return http::finish_sse(conn);
                }
                http::event(conn, &http::error_body("inference failed", "server_error"))?;
                return http::done(conn);
            }
            return http::error_with_headers(
                conn,
                "500 Internal Server Error",
                "inference failed",
                &q.cors_headers,
            );
        }
    };
    let count =
        generated.tokens.len() + usize::from(matches!(generated.reason, StopReason::Eos(_)));
    let first = if q.constraint.is_some() || spec_stats.is_some() {
        first_visible
    } else {
        tok_first.and_then(Cell::get).or(first_visible)
    }
    .unwrap_or(end);
    let ttft = (first - received).as_secs_f64();
    let cached = generated.reused;
    {
        let mut m = metrics.lock().unwrap();
        m.generation(n, count, ttft, (end - first).as_secs_f64());
        if spec_stats.is_none() {
            m.record(n, cached, (first - start).as_secs_f64());
        }
    }
    if timed_out() {
        if q.stream {
            if is_anthropic {
                let frame = format!(
                    "event: error\ndata: {}\n\n",
                    http::error_body("inference deadline expired", "timeout")
                );
                http::raw_sse_frame(conn, &frame)?;
                return http::finish_sse(conn);
            }
            http::event(
                conn,
                &http::error_body("inference deadline expired", "timeout"),
            )?;
            return http::done(conn);
        }
        return http::error_with_headers(
            conn,
            "408 Request Timeout",
            "inference deadline expired",
            &q.cors_headers,
        );
    }
    let finish_raw = match generated.reason {
        StopReason::Cancelled => {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            ))
        }
        _ if output.num_calls > 0 => "tool_calls",
        StopReason::MaxTokens => "length",
        _ => "stop",
    };

    if is_anthropic {
        if let Some(mut translator) = anth_sse {
            let final_events = translator.push(OpenAiStreamDelta::Finish {
                finish_reason: finish_raw.to_owned(),
                stop_sequence: None,
                output_tokens: count as u32,
            });
            for ev in final_events {
                http::raw_sse_frame(conn, &ev.to_wire_frame())?;
            }
            return http::finish_sse(conn);
        }
        let oa_resp = OpenAiChatResponse {
            id: message_id,
            model: name.to_owned(),
            content: if output.content.is_empty() && !output.structured_calls.is_empty() {
                None
            } else {
                Some(output.content)
            },
            reasoning_content: (!output.reasoning.is_empty()).then_some(output.reasoning),
            tool_calls: output.structured_calls,
            finish_reason: finish_raw.to_owned(),
            stop_sequence: None,
            usage: OpenAiUsage {
                prompt_tokens: n as u32,
                completion_tokens: count as u32,
            },
        };
        let anth_resp = openai_to_anthropic_response(&oa_resp);
        return http::json(conn, "200 OK", &anth_resp.to_json_string(), &q.cors_headers);
    }

    let finish = match finish_raw {
        "tool_calls" => "\"tool_calls\"",
        "length" => "\"length\"",
        _ => "\"stop\"",
    };
    let rate = |tokens: usize, secs: f64| if secs > 0. { tokens as f64 / secs } else { 0. };
    let spec = if let Some(stats) = &spec_stats {
        format!(
            r#","spec_acceptance_rate":{},"avg_tokens_per_step":{}"#,
            stats.acceptance_rate, stats.avg_tokens_per_step
        )
    } else {
        String::new()
    };
    let usage_json = format!(
        r#","usage":{{"prompt_tokens":{n},"prompt_tokens_details":{{"cached_tokens":{cached}}},"completion_tokens":{count},"total_tokens":{}}}"#,
        n + count
    );
    let timings_json = format!(
        r#","timings":{{"ttft_ms":{},"prefill_tok_s":{},"decode_tok_s":{},"prefix_cached_tokens":{cached}{spec}}}"#,
        ttft * 1000.,
        rate(generated.prefilled, (first - start).as_secs_f64()),
        rate(count.saturating_sub(1), (end - first).as_secs_f64())
    );
    if q.stream {
        let mut choice = if q.chat {
            r#""delta":{}"#.to_owned()
        } else {
            r#""text":"""#.to_owned()
        };
        if want_logprobs && q.chat && !pending_stream_logprobs.is_empty() {
            choice.push_str(&format!(
                r#","logprobs":{{"content":[{}]}}"#,
                pending_stream_logprobs.join(",")
            ));
        }
        match q.stream_options {
            None => {
                let extra = format!("{usage_json}{timings_json}");
                http::event(conn, &response.frame(&choice, finish, &extra))?;
            }
            Some(StreamOptions {
                include_usage: false,
            }) => {
                http::event(conn, &response.frame(&choice, finish, &timings_json))?;
            }
            Some(StreamOptions {
                include_usage: true,
            }) => {
                http::event(conn, &response.frame(&choice, finish, &timings_json))?;
                let usage_chunk = format!(
                    r#"{{{},"choices":[]{usage_json}}}"#,
                    response.metadata
                );
                http::event(conn, &usage_chunk)?;
            }
        }
        http::done(conn)
    } else {
        let text = quote(&text);
        let mut choice = if q.chat {
            output.message()
        } else {
            format!(r#""text":{text}"#)
        };
        if want_logprobs {
            if q.chat {
                choice.push_str(&format!(
                    r#","logprobs":{{"content":[{}]}}"#,
                    chat_logprobs.join(",")
                ));
            } else {
                choice.push_str(&format_text_logprobs(&text_logprobs, tok, top_logprobs_k));
            }
        }
        let extra = format!("{usage_json}{timings_json}");
        http::json(
            conn,
            "200 OK",
            &response.frame(&choice, finish, &extra),
            &q.cors_headers,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_engine::generate::GenerationDecoder;

    struct Pieces;
    impl TokenBytes for Pieces {
        fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>> {
            Ok([b"7".as_slice(), b"{}", b"[]", b""][id])
        }
    }
    #[test]
    fn response_format_and_bias_drive_decoder() {
        for (format, expected) in [
            (r#"{"type":"json_object"}"#, 1),
            (
                r#"{"type":"json_schema","json_schema":{"name":"digits","strict":true,"schema":{"type":"integer","enum":[7]}}}"#,
                0,
            ),
            (r#"{"type":"text"}"#, 2),
        ] {
            let request =
                format!(r#"{{"prompt":"x","logit_bias":{{"2":50}},"response_format":{format}}}"#);
            let mut q = Completion::parse(&request, false, ModelType::Qwen3).unwrap();
            assert!(!q.use_speculative(true));
            let options = Completion::generation_options(
                &mut q.advanced,
                q.logprobs,
                q.constraint.as_ref(),
            );
            let mut decoder =
                GenerationDecoder::new(&Pieces, 4, &[3], &[0], &q.policy, options).unwrap();
            let mut text = String::new();
            let (id, _) = decoder
                .step(&mut [1., 2., 0., -100.], |e| {
                    if let GenerationEvent::Content(s) = e {
                        text.push_str(s);
                    }
                    true
                })
                .unwrap();
            assert_eq!(id, expected);
            decoder.finish(|_| true).unwrap();
            assert!(!text.is_empty());
        }
        for body in [
            r#"{"prompt":"x","logit_bias":{"1":101}}"#,
            r#"{"prompt":"x","response_format":{"type":"json_schema"}}"#,
        ] {
            assert!(Completion::parse(body, false, ModelType::Qwen3).is_err());
        }
    }
    #[test]
    fn chat_message_and_stream_split_tags() {
        for streaming in [true, false] {
            let mut parser = ChatOutputParser::default();
            let mut output = ChatOutput::default();
            let mut frames = Vec::new();
            let mut emit = |ev: voltasass_engine::structured::ParsedEvent<'_>| {
                if let Some(delta) = output.accept(ev, streaming) {
                    let response = Response {
                        metadata: r#""id":"chatcmpl-test""#.into(),
                    };
                    let frame = response.frame(&delta, "null", "");
                    frames.push(parse(&frame).unwrap());
                }
                true
            };
            let answer = r#"<think>why</think>yes<tool_call>{"name":"run","arguments":{"a":"\"</tool_call>\\</tool_call>"}}</tool_call>"#;
            for b in answer.as_bytes().chunks(1) {
                assert!(parser.push(std::str::from_utf8(b).unwrap(), &mut emit));
            }
            assert!(parser.finish(&mut emit));
            assert_eq!(output.num_calls, 1);
            if streaming {
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut calls = 0;
                for f in frames {
                    let d = f.object().unwrap()["choices"].array().unwrap()[0]
                        .object()
                        .unwrap()["delta"]
                        .object()
                        .unwrap();
                    if let Some(v) = d.get("reasoning_content") {
                        reasoning.push_str(v.text().unwrap());
                    }
                    if let Some(v) = d.get("content") {
                        content.push_str(v.text().unwrap());
                    }
                    if let Some(v) = d.get("tool_calls") {
                        calls += 1;
                        assert_eq!(
                            v.array().unwrap()[0].object().unwrap()["index"]
                                .number()
                                .unwrap(),
                            "0"
                        );
                    }
                }
                assert_eq!(
                    (reasoning.as_str(), content.as_str(), calls),
                    ("why", "yes", 1)
                );
            } else {
                let msg = parse(&format!("{{{}}}", output.message())).unwrap();
                let m = msg.object().unwrap()["message"].object().unwrap();
                assert_eq!(m["content"].text().unwrap(), "yes");
                assert_eq!(m["reasoning_content"].text().unwrap(), "why");
                let f = m["tool_calls"].array().unwrap()[0].object().unwrap()["function"]
                    .object()
                    .unwrap();
                assert_eq!(f["name"].text().unwrap(), "run");
                assert_eq!(
                    f["arguments"].text().unwrap(),
                    r#"{"a":"\"</tool_call>\\</tool_call>"}"#
                );
            }
        }
    }

    #[test]
    fn multiturn_tool_calls_and_xml_tool_parser() {
        let req = r#"{
            "model": "qwen3.8",
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_0", "content": "fn f() -> i32 { 1 }"}
            ],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        }"#;
        let parsed = Completion::parse(req, true, ModelType::Qwen3).unwrap();
        assert!(parsed.prompt.contains("<tool_call>"));
        assert!(parsed.prompt.contains("\"read_file\""));
        assert!(parsed.prompt.contains("<tool_response>\nfn f() -> i32 { 1 }\n</tool_response>"));

        let mut parser = ChatOutputParser::default();
        let mut calls = Vec::new();
        let xml_reply = "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=content>\npub fn hi() -> &'static str { \"hello\" }\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>";
        for chunk in xml_reply.as_bytes().chunks(3) {
            assert!(parser.push(std::str::from_utf8(chunk).unwrap(), |ev| {
                if let ParsedEvent::ToolCall(c) = ev {
                    calls.push(c);
                }
                true
            }));
        }
        assert!(parser.finish(|_| true));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let args = parse(&calls[0].arguments_json).unwrap();
        let obj = args.object().unwrap();
        assert_eq!(obj["path"].text().unwrap(), "src/lib.rs");
        assert_eq!(
            obj["content"].text().unwrap(),
            "pub fn hi() -> &'static str { \"hello\" }"
        );
        assert_eq!(obj["line"].number().unwrap(), "42");
    }
}
