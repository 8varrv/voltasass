//! Live Qwen3-8B-shape decoder benchmark.
use std::{error::Error, fmt::Write, path::Path};
use voltasass_engine::{
    fixture::{four_steps, signal, weights, QWEN},
    *,
};
use voltasass_runtime::{CudaDriver, CudaTimer, RuntimeError};

const WARMUP: usize = 5;
const SAMPLES: usize = 21;
fn median(mut x: [f64; SAMPLES]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    x[SAMPLES / 2]
}
struct ResultRow {
    stages: [f64; 12],
    total: f64,
    chain: f64,
}
fn sweep(
    e: &DecodeEngine,
    weights: &[PackedLayerWeights],
    seq: usize,
) -> Result<ResultRow, RuntimeError> {
    let c = QWEN;
    let mut layers = Vec::new();
    for (j, w) in weights.iter().enumerate() {
        let mut l = e.layer(c, w, seq)?;
        l.set_cache(
            &signal(seq * c.kv_width(), 13 + j as u64),
            &signal(seq * c.kv_width(), 29 + j as u64),
            seq - 1,
        )?;
        layers.push(l);
    }
    let input = signal(c.hidden_size, 19);
    let mut x = e.hidden(&input)?;
    let pos = seq - 1;
    let mut total = [0.; SAMPLES];
    let mut chain = [0.; SAMPLES];
    let mut stages = [[0.; SAMPLES]; 12];
    for rep in 0..WARMUP + SAMPLES {
        x.upload(&input)?;
        let t = CudaTimer::start(e.stream())?;
        for layer in &mut layers {
            forward_decode_layer(layer, &mut x, pos)?;
        }
        let chain_us = f64::from(t.elapsed_ms()?) * 1000.;
        x.upload(&input)?;
        let t = CudaTimer::start(e.stream())?;
        forward_decode_layer(&mut layers[0], &mut x, pos)?;
        let total_us = f64::from(t.elapsed_ms()?) * 1000.;
        x.upload(&input)?;
        let detail = profile_decode_layer(&mut layers[0], &mut x, pos)?;
        if let Some(j) = rep.checked_sub(WARMUP) {
            total[j] = total_us;
            chain[j] = chain_us;
            for (dst, us) in stages.iter_mut().zip(detail) {
                dst[j] = us;
            }
        }
    }
    // Check that both the composed and single-layer paths produce finite vectors.
    assert!(x.download()?.iter().all(|v| v.is_finite()));
    x.upload(&input)?;
    for layer in &mut layers {
        forward_decode_layer(layer, &mut x, pos)?;
    }
    assert!(x.download()?.iter().all(|v| v.is_finite()));
    Ok(ResultRow {
        stages: stages.map(median),
        total: median(total),
        chain: median(chain),
    })
}
fn main() -> Result<(), Box<dyn Error>> {
    let mut layers = 2;
    let mut save = false;
    let mut gguf = None;
    let mut options = DecodeOptions::default();
    let mut kv_selection = kv_policy::KvFormatSelection::Fixed(options.kv_format);
    let (mut save_cache, mut load_cache) = (None, None);
    let mut sampler = sampling::Sampler::default();
    let (mut model_dir, mut prompt, mut count) =
        (None, "The capital of France is".to_string(), 32usize);
    let mut spec_type = "none".to_string();
    let mut print_ids = false;
    let mut adaptive = false;
    let mut spec_draft_tokens_opt: Option<usize> = None;
    let mut ngram_min = 2usize;
    let mut ngram_max = 5usize;
    let (mut draft_model_dir, mut draft_vpack_dir) = (None, None);
    let mut dflash2_dir: Option<std::path::PathBuf> = None;
    let mut dflash2_no_selector = false;
    let (mut mmproj_path, mut image_path) = (None, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf"=>gguf=Some(std::path::PathBuf::from(args.next().ok_or("missing GGUF path")?)),
            "--model"=>model_dir=Some(std::path::PathBuf::from(args.next().ok_or("missing model directory")?)),
            "--mmproj"=>mmproj_path=Some(std::path::PathBuf::from(args.next().ok_or("missing mmproj GGUF path")?)),
            "--image"=>image_path=Some(std::path::PathBuf::from(args.next().ok_or("missing image path")?)),
            "--prompt"=>prompt=args.next().ok_or("missing prompt")?,
            "--max-tokens"=>count=args.next().ok_or("missing token count")?.parse()?,
            "--graph"=>options.graph=true,
            "--temperature"=>sampler.temperature=args.next().ok_or("missing temperature")?.parse()?,
            "--top-k"=>sampler.top_k=args.next().ok_or("missing top-k")?.parse()?,
            "--top-p"=>sampler.top_p=args.next().ok_or("missing top-p")?.parse()?,
            "--seed"=>sampler.seed=args.next().ok_or("missing seed")?.parse()?,
            "--save-vpack"=>save_cache=Some(std::path::PathBuf::from(args.next().ok_or("missing cache directory")?)),
            "--load-vpack"=>load_cache=Some(std::path::PathBuf::from(args.next().ok_or("missing cache directory")?)),
            "--kv-format" => {
                let val = args.next().ok_or("missing kv format")?;
                kv_selection = kv_policy::KvFormatSelection::parse(&val)
                    .ok_or("expected --kv-format auto|fp32|fp16|int8|q4")?;
                if let kv_policy::KvFormatSelection::Fixed(fmt) = kv_selection {
                    options.kv_format = fmt;
                }
            }
            "--print-token-ids"=>print_ids=true,
            "--spec-adaptive"=>adaptive=true,
            "--spec-type"=>spec_type=args.next().ok_or("missing spec type")?,
            "--spec-draft-tokens"=>spec_draft_tokens_opt=Some(args.next().ok_or("missing spec draft tokens")?.parse()?),
            "--ngram-min"=>ngram_min=args.next().ok_or("missing ngram min")?.parse()?,
            "--ngram-max"=>ngram_max=args.next().ok_or("missing ngram max")?.parse()?,
            "--draft-model"=>draft_model_dir=Some(std::path::PathBuf::from(args.next().ok_or("missing draft model directory")?)),
            "--draft-vpack"=>draft_vpack_dir=Some(std::path::PathBuf::from(args.next().ok_or("missing draft vpack directory")?)),
            "--dflash2"=>dflash2_dir=Some(std::path::PathBuf::from(args.next().ok_or("missing DFlash 2 directory")?)),
            "--dflash2-no-selector"=>dflash2_no_selector=true,
            "--layers" => {
                layers = args.next().ok_or("missing number of layers")?.parse()?;
                if layers == 0 {
                    return Err("expected at least one layer".into());
                }
            }
            "--write-results" => save = true,
            _ => return Err("usage: voltasass-engine (--gguf FILE [--save-vpack DIR | --load-vpack DIR] | --model DIR [--save-vpack DIR] [--mmproj FILE --image FILE] | --load-vpack DIR [--mmproj FILE --image FILE]) [--prompt TEXT] [--max-tokens N] [--kv-format auto|fp32|fp16|int8|q4] [--graph] [--temperature T] [--top-k K] [--top-p P] [--seed U64] [--spec-type none|ngram|draft|mtp|suffix|lookahead|dflash2] [--spec-draft-tokens K] [--spec-adaptive] [--print-token-ids] [--ngram-min N] [--ngram-max N] [--draft-model DIR | --draft-vpack DIR | --dflash2 DIR [--dflash2-no-selector]] | [--layers N] [--write-results]".into()),
        }
    }
    if image_path.is_some() && mmproj_path.is_none() {
        return Err("--image requires --mmproj <path>".into());
    }
    if mmproj_path.is_some() && image_path.is_none() {
        return Err("--mmproj requires --image <path>".into());
    }
    if gguf.is_some() && mmproj_path.is_some() {
        return Err("--mmproj/--image requires --model DIR or --load-vpack DIR".into());
    }
    if mmproj_path.is_some() && model_dir.is_none() && load_cache.is_none() {
        return Err("--mmproj/--image requires --model DIR or --load-vpack DIR".into());
    }
    let spec_draft_tokens = spec_draft_tokens_opt.unwrap_or(4);
    if dflash2_dir.is_some() && spec_type == "none" { spec_type = "dflash2".into(); }
    if adaptive && spec_type == "none" { spec_type = "ngram".into(); }
    if adaptive && spec_draft_tokens == 0 { return Err("adaptive draft maximum must be positive".into()); }
    enum CliSpecMode {
        Standard(SpeculativeMethod),
        Suffix,
        Lookahead,
        DFlash2,
    }
    let spec_mode = match spec_type.as_str() {
        "none" => CliSpecMode::Standard(SpeculativeMethod::None),
        "ngram" => CliSpecMode::Standard(SpeculativeMethod::Ngram {
            min_n: ngram_min,
            max_n: ngram_max,
            draft_tokens: spec_draft_tokens,
        }),
        "draft" => CliSpecMode::Standard(SpeculativeMethod::DraftModel {
            draft_tokens: spec_draft_tokens,
        }),
        "mtp" => CliSpecMode::Standard(SpeculativeMethod::Mtp {
            draft_tokens: spec_draft_tokens,
        }),
        "suffix" => CliSpecMode::Suffix,
        "lookahead" => CliSpecMode::Lookahead,
        "dflash2" => CliSpecMode::DFlash2,
        _ => return Err("expected --spec-type none|ngram|draft|mtp|suffix|lookahead|dflash2".into()),
    };
    if matches!(spec_mode, CliSpecMode::DFlash2) && dflash2_dir.is_none() {
        return Err("--spec-type dflash2 requires --dflash2 DIR".into());
    }
    if draft_model_dir.is_some() && draft_vpack_dir.is_some() {
        return Err("use either --draft-model DIR or --draft-vpack DIR, not both".into());
    }
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    sampler.validate()?;
    if let Some(path) = gguf {
        let is_dflash2 = matches!(spec_mode, CliSpecMode::DFlash2);
        let spec_method = match spec_mode {
            CliSpecMode::Standard(m) => m,
            CliSpecMode::DFlash2 => SpeculativeMethod::None,
            CliSpecMode::Suffix | CliSpecMode::Lookahead => {
                return Err("--gguf does not yet support --spec-type suffix|lookahead (HybridModel/Qwen4Model do not implement SpeculativeTarget; use none, ngram, mtp, or dflash2)".into());
            }
        };
        if model_dir.is_some() || sampler.temperature != 0.
            || options.kv_format != KvFormat::Fp32 || draft_model_dir.is_some()
            || draft_vpack_dir.is_some() || !matches!(spec_method, SpeculativeMethod::None | SpeculativeMethod::Ngram { .. } | SpeculativeMethod::Mtp { .. })
        {
            return Err("--gguf requires FP32 KV and greedy sampling with a supported speculative strategy".into());
        }
        if prompt.is_empty() || count == 0 {
            return Err("expected a nonempty prompt and positive token count".into());
        }
        let start = std::time::Instant::now();
        let metadata = voltasass_gguf::reader::Gguf::open(&path)?;
        let ids = tokenizer::Tokenizer::from_gguf(&metadata)?.encode(&prompt);
        let capacity = ids.len().checked_add(count - 1)
            .filter(|&n| !ids.is_empty() && n <= 262144)
            .ok_or("hybrid request exceeds token capacity or has an empty tokenized prompt")?;
        match metadata.metadata.get("general.architecture") {
            Some(voltasass_gguf::reader::Value::String(arch)) if arch == "qwen4exp" => {
                if adaptive || save_cache.is_some()
                    || load_cache.is_some()
                {
                    return Err("qwen4exp supports fixed-depth decoding directly from GGUF".into());
                }
                drop(metadata);
                let ctx = driver.retain_primary(dev.ordinal)?;
                let mut model = qwen4::Qwen4Model::load_with_mtp(
                    &path, ctx.clone(), capacity, matches!(spec_method, SpeculativeMethod::Mtp {..}),
                )?;
                model.set_graph(options.graph);
                if is_dflash2 {
                    let ddir = dflash2_dir.as_deref().ok_or("--spec-type dflash2 requires --dflash2 DIR")?;
                    let mut dflash = spec_arch::dflash2::DFlash2DraftModel::load(ddir, ctx)?;
                    let load = start.elapsed();
                    let run = model.generate_with_dflash2(
                        &mut dflash,
                        &ids,
                        count,
                        spec_draft_tokens,
                        !dflash2_no_selector,
                        false,
                    )?;
                    println!("{prompt}{}", model.tokenizer.decode(&run.tokens)?);
                    if print_ids {
                        println!("ids={:?}", run.tokens);
                    }
                    let rate = (count > 1).then(|| (count - 1) as f64 / run.decode.as_secs_f64());
                    println!(
                        "load_s={:.3} resident_bytes={} dflash_bytes={} host_ple_bytes={} ttft_ms={:.3} decode_tok_s={} proposed={} accepted={} verify_steps={} rollbacks={}",
                        load.as_secs_f64(),
                        model.resident_bytes,
                        dflash.resident_bytes(),
                        model.host_ple_bytes,
                        run.ttft.as_secs_f64() * 1000.,
                        rate.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
                        run.proposed,
                        run.accepted,
                        run.verify_steps,
                        run.rollbacks
                    );
                    return Ok(());
                }
                let load = start.elapsed();
                let run = model.generate_with_spec(&ids, count, spec_method)?;
                println!("{prompt}{}", model.tokenizer.decode(&run.tokens)?);
                if print_ids {
                    println!("ids={:?}", run.tokens);
                }
                let rate = (count > 1).then(|| (count - 1) as f64 / run.decode.as_secs_f64());
                println!("load_s={:.3} resident_bytes={} host_ple_bytes={} ttft_ms={:.3} decode_tok_s={} graph_launches={}",
                    load.as_secs_f64(), model.resident_bytes, model.host_ple_bytes,
                    run.ttft.as_secs_f64() * 1000., rate.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
                    run.graph_launches);
                if !matches!(spec_method, SpeculativeMethod::None) {
                    println!("proposed={} accepted={} verify_steps={} verify_ms={:.3} draft_ms={:.3} workspace_bytes={}",
                        run.proposed, run.accepted, run.steps, run.verify.as_secs_f64()*1000.,
                        run.draft.as_secs_f64()*1000., run.workspace_bytes);
                }
                return Ok(());
            }
            Some(voltasass_gguf::reader::Value::String(arch)) if arch == "qwen35" => {}
            other => return Err(format!("unsupported GGUF architecture {other:?}").into()),
        }
        drop(metadata);
        if matches!(spec_method, SpeculativeMethod::Mtp { .. }) { return Err("qwen35 GGUF has no MTP support".into()); }
        let ctx = driver.retain_primary(dev.ordinal)?;
        let mut model = hybrid::HybridModel::load_cached(
            &path, ctx.clone(), capacity,
            save_cache.as_deref(), load_cache.as_deref(),
        )?;
        model.set_graph(options.graph);
        if is_dflash2 {
            let ddir = dflash2_dir.as_deref().ok_or("--spec-type dflash2 requires --dflash2 DIR")?;
            let mut dflash = spec_arch::dflash2::DFlash2DraftModel::load(ddir, ctx)?;
            let load = start.elapsed();
            let r = model.generate_with_dflash2(&mut dflash, &ids, count, !dflash2_no_selector, false)?;
            println!("{prompt}{}", model.tokenizer.decode(&r.tokens)?);
            if print_ids {
                println!("ids={:?}", r.tokens);
            }
            let rate = (count > 1).then(|| (count - 1) as f64 / r.decode.as_secs_f64());
            println!(
                "load_s={:.3} resident_bytes={} dflash_bytes={} ttft_ms={:.2} decode_tok_s={} proposed={} accepted={} verify_steps={} rollbacks={}",
                load.as_secs_f64(),
                model.resident_bytes,
                dflash.resident_bytes(),
                r.ttft.as_secs_f64() * 1000.,
                rate.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
                r.proposed,
                r.accepted,
                r.verify_steps,
                r.rollbacks
            );
            return Ok(());
        }
        let load = start.elapsed();
        let r = model.generate(&ids, count, spec_method, adaptive, false)?;
        println!("{prompt}{}", model.tokenizer.decode(&r.tokens)?);
        if print_ids {
            println!("ids={:?}", r.tokens);
        }
        let rate = (count > 1).then(|| (count - 1) as f64 / r.decode.as_secs_f64());
        println!("load_s={:.3} resident_bytes={} ttft_ms={:.2} decode_tok_s={} proposed={} accepted={} rollbacks={}",
            load.as_secs_f64(), model.resident_bytes, r.ttft.as_secs_f64() * 1000.,
            rate.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
            r.proposed, r.accepted, r.rollbacks);
        return Ok(());
    }
    if load_cache.is_some() && (model_dir.is_some() || save_cache.is_some())
        || save_cache.is_some() && model_dir.is_none()
    {
        return Err("use --model DIR [--save-vpack DIR] or --load-vpack DIR".into());
    }
    if let Some(dir) = model_dir.or(load_cache.clone()) {
        let tok = if load_cache.is_some() {
            vpack_cache::load_tokenizer(&dir)?
        } else {
            tokenizer::Tokenizer::load(dir.join("tokenizer.json"))?
        };
        let ids = tok.encode(&prompt);
        if count == 0 || ids.is_empty() {
            return Err("expected prompt and positive generation length".into());
        }
        let ctx = driver.retain_primary(dev.ordinal)?;
        let multimodal = if let (Some(mm_path), Some(img_path)) = (mmproj_path, image_path) {
            if !matches!(spec_mode, CliSpecMode::Standard(SpeculativeMethod::None)) {
                return Err("--mmproj/--image does not support speculative decoding flags".into());
            }
            let mmproj = vlm::MmprojGguf::open(&mm_path)?;
            let vision = vlm::GpuVisionEncoder::from_mmproj_gguf(ctx.clone(), &mmproj)?;
            let encoded = vision.encode_image_file(&img_path)?;
            let special = vlm::VisionSpecialTokens::qwen_vl_default();
            let mm_ids = vlm::build_multimodal_prompt_tokens(&ids, encoded.num_tokens, special)?;
            Some((encoded, special, mm_ids))
        } else {
            None
        };
        let prompt_len = multimodal
            .as_ref()
            .map_or(ids.len(), |(_, _, mm_ids)| mm_ids.len());
        let mut capacity = prompt_len.checked_add(count - 1).ok_or("context overflow")?;
        if kv_selection == kv_policy::KvFormatSelection::Auto {
            let probe_cfg = if load_cache.is_some() {
                vpack_cache::load_config(&dir, capacity)?
            } else {
                QwenConfig::from_json_with_rotary_dim(dir.join("config.json"), capacity)?.0
            };
            let free_vram = kv_policy::query_free_vram_bytes(&ctx)?;
            let weight_bytes = kv_policy::estimate_dense_model_weight_bytes(&probe_cfg);
            let avail_after_weights = free_vram.saturating_sub(weight_bytes);
            let decision = kv_policy::select_kv_format_for_budget(
                kv_policy::KvGeometry::from_qwen_config(&probe_cfg),
                capacity,
                1,
                avail_after_weights,
                kv_policy::DEFAULT_HEADROOM_BYTES,
                false,
            );
            options.kv_format = decision.effective_format;
            if decision.effective_context_len < capacity {
                if decision.effective_context_len < prompt_len {
                    return Err(format!(
                        "insufficient VRAM for prompt ({prompt_len} tokens) even after KV policy clamp ({})",
                        decision.format_summary()
                    )
                    .into());
                }
                capacity = decision.effective_context_len;
                count = (capacity - prompt_len) + 1;
            }
            eprintln!("[kv-policy] {}", decision.format_summary());
        }
        let start = std::time::Instant::now();
        let mut model = if load_cache.is_some() {
            vpack_cache::load(&dir, capacity, ctx.clone(), options)?
        } else {
            let (cfg, rotary) = QwenConfig::from_json_with_rotary_dim(dir.join("config.json"), capacity)?;
            load_model_with_rotary_dim(&dir, cfg, ctx.clone(), options, rotary)?
        };
        if kv_selection == kv_policy::KvFormatSelection::Auto {
            if let Ok(post_free) = kv_policy::query_free_vram_bytes(&ctx) {
                eprintln!(
                    "[kv-policy] post-load free_vram_mib={:.1}",
                    post_free as f64 / (1024.0 * 1024.0)
                );
            }
        }
        let load_ms = start.elapsed().as_secs_f64() * 1000.;
        if let Some(path) = save_cache {
            vpack_cache::save(
                &model,
                &path,
                Some(&dir.join("tokenizer.json")),
                QwenModel::position_limit(dir.join("config.json"))?,
            )?;
        }
        let kv = match options.kv_format {
            KvFormat::Fp32 => "fp32",
            KvFormat::Fp16 => "fp16",
            KvFormat::Int8 => "int8",
            KvFormat::Q4 => "q4",
        };
        if let Some((encoded, special, mm_ids)) = multimodal {
            if model.config().layer.hidden_size != encoded.llm_hidden {
                return Err(format!(
                    "mmproj projection_dim ({}) does not match model hidden_size ({})",
                    encoded.llm_hidden,
                    model.config().layer.hidden_size
                )
                .into());
            }
            let mm_res = model.generate_multimodal(
                &mm_ids,
                &encoded.embeddings,
                special,
                count,
                sampler,
            )?;
            if print_ids {
                println!("ids={:?}", mm_res.tokens);
            }
            println!("{prompt}{}", tok.decode(&mm_res.tokens)?);
            let ttft = mm_res.ttft.as_secs_f64();
            let decode = if count == 1 {
                "null".to_owned()
            } else {
                format!("{:.3}", (count - 1) as f64 / mm_res.decode.as_secs_f64())
            };
            println!(
                r#"{{"gate":"VLM","prompt_tokens":{},"visual_tokens":{},"generated_tokens":{count},"vision_ms":{:.3},"ttft_ms":{:.3},"prefill_tok_s":{:.3},"decode_tok_s":{decode},"vram_bytes":{},"kv_format":"{kv}","graph_enabled":{},"load_ms":{load_ms:.3}}}"#,
                mm_res.prompt_tokens,
                mm_res.visual_tokens,
                encoded.elapsed_ms,
                ttft * 1000.,
                mm_res.prompt_tokens as f64 / ttft,
                model.resident_bytes(),
                options.graph
            );
            return Ok(());
        }
        let mut draft_model = if let Some(d_vpack) = draft_vpack_dir {
            Some(vpack_cache::load(&d_vpack, capacity, ctx.clone(), options)?)
        } else if let Some(d_dir) = draft_model_dir {
            let (cfg, rotary) = QwenConfig::from_json_with_rotary_dim(d_dir.join("config.json"), capacity)?;
            Some(load_model_with_rotary_dim(&d_dir, cfg, ctx.clone(), options, rotary)?)
        } else {
            None
        };
        let spec_res = match spec_mode {
            CliSpecMode::Standard(SpeculativeMethod::None) => None,
            CliSpecMode::Standard(spec_method) => {
                let mut controller =
                    adaptive.then(|| speculative::AdaptiveDraftController::new(spec_draft_tokens));
                Some(speculative::generate_speculative_with_controller(
                    &mut model,
                    draft_model.as_mut(),
                    &ids,
                    count,
                    spec_method,
                    sampler,
                    controller.as_mut(),
                )?)
            }
            CliSpecMode::Suffix => {
                let mut cfg = spec_arch::suffix::SuffixDecodingConfig::default();
                cfg.min_match_len = ngram_min;
                if let Some(k) = spec_draft_tokens_opt {
                    cfg.max_draft = k;
                }
                let mut cache = spec_arch::suffix::SuffixTreeCache::new(cfg.max_depth);
                Some(spec_arch::suffix::generate_suffix(
                    &mut model,
                    &ids,
                    count,
                    &mut cache,
                    &cfg,
                    sampler,
                )?)
            }
            CliSpecMode::DFlash2 => {
                return Err("--spec-type dflash2 is currently supported only with --gguf (Qwen3.5 Hybrid / Qwen4)".into());
            }
            CliSpecMode::Lookahead => {
                let mut cfg = spec_arch::suffix::LookaheadConfig::default();
                if let Some(k) = spec_draft_tokens_opt {
                    cfg.ngram_size = (k + 1).max(2);
                }
                Some(spec_arch::suffix::generate_lookahead(
                    &mut model,
                    &ids,
                    count,
                    &cfg,
                    sampler,
                )?)
            }
        };
        if let Some(res) = spec_res {
            if print_ids { println!("ids={:?}", res.tokens); }
            println!("{prompt}{}", tok.decode(&res.tokens)?);
            let ttft = res.ttft.as_secs_f64();
            let decode = if count == 1 {
                "null".to_owned()
            } else {
                format!("{:.3}", res.stats.decode_tok_s)
            };
            let vram = model.resident_bytes()
                + draft_model.as_ref().map_or(0, QwenModel::resident_bytes);
            println!(
                r#"{{"gate":"E","prompt_tokens":{},"generated_tokens":{count},"ttft_ms":{:.3},"prefill_tok_s":{:.3},"decode_tok_s":{decode},"vram_bytes":{vram},"kv_format":"{kv}","graph_enabled":{},"load_ms":{load_ms:.3},"spec_type":"{spec_type}","spec_draft_tokens":{},"spec_accepted_tokens":{},"spec_verify_steps":{},"spec_acceptance_rate":{:.4},"spec_avg_tokens_per_step":{:.3}}}"#,
                ids.len(),
                ttft * 1000.,
                ids.len() as f64 / ttft,
                options.graph,
                res.stats.draft_tokens,
                res.stats.accepted_tokens,
                res.stats.verify_steps,
                res.stats.acceptance_rate,
                res.stats.avg_tokens_per_step,
            );
            return Ok(());
        }
        let tokens = ids
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let start = std::time::Instant::now();
        let first = if sampler.temperature == 0. {
            model.prefill_tokens(&tokens)? as usize
        } else {
            sampler.sample(&model.prefill_logits(&tokens)?)?
        };
        let ttft = start.elapsed().as_secs_f64();
        let mut out = vec![first];
        let start = std::time::Instant::now();
        for pos in ids.len()..capacity {
            let id = *out.last().unwrap();
            out.push(if sampler.temperature == 0. {
                model.forward_greedy(id, pos)?
            } else {
                sampler.sample(&model.forward_token(id, pos)?)?
            });
        }
        let time = start.elapsed();
        if print_ids { println!("ids={out:?}"); }
        println!("{prompt}{}", tok.decode(&out)?);
        let decode = if count == 1 {
            "null".to_owned()
        } else {
            format!("{:.3}", (count - 1) as f64 / time.as_secs_f64())
        };
        println!(
            r#"{{"gate":"E","prompt_tokens":{},"generated_tokens":{count},"ttft_ms":{:.3},"prefill_tok_s":{:.3},"decode_tok_s":{decode},"vram_bytes":{},"kv_format":"{kv}","graph_enabled":{},"load_ms":{load_ms:.3}}}"#,
            ids.len(),
            ttft * 1000.,
            ids.len() as f64 / ttft,
            model.resident_bytes(),
            options.graph
        );
        return Ok(());
    }
    let e = DecodeEngine::new(driver.retain_primary(dev.ordinal)?)?;
    let mut text = String::new();
    writeln!(text,"# Native SM70 decoder — live V100 results\n\nDevice: {} (SM {}.{}, driver API version {}). CUDA Driver API and workspace-emitted SASS CUBINs only.",dev.name,dev.sm_major,dev.sm_minor,driver.version()?)?;
    writeln!(text,"\n## Four consecutive decode steps\n\nH=512, I=1024, Hq=8, Hkv=2, D=64. Each side feeds its own output into its next step and keeps its own KV history. Reference: FP64 using the same packed codes and FP16 scales.\n\n| Position | Relative L2 | Max absolute | RMS error | Non-finite |\n|---:|---:|---:|---:|---:|")?;
    for (pos, r) in four_steps(&e)?.iter().enumerate() {
        writeln!(
            text,
            "| {pos} | {:.16e} | {:.16e} | {:.16e} | {} |",
            r.l2_rel, r.max_abs, r.rms, r.non_finite_count
        )?;
        if r.non_finite_count != 0 || !(r.l2_rel <= 5e-4) {
            return Err("FP64 reference comparison failed".into());
        }
    }
    let weights: Vec<_> = (0..layers).map(|j| weights(QWEN, 71 + j as u64)).collect();
    let a = sweep(&e, &weights, 128)?;
    let b = sweep(&e, &weights, 4096)?;
    writeln!(text,"\n## Qwen3-8B layer shape\n\nH=4096, I=12288, Hq=32, Hkv=8, D=128. Deterministic synthetic G128 QPN weights, nonuniform norm weights and populated FP32 KV caches. S includes the newly appended token. Both benchmarks use 32-way Split-KV (stage 1 plus merge) at full capacity. During generation the same two kernels use the capacity as physical head stride and the live prefix as the split extent.")?;
    writeln!(text,"\nMedian of {SAMPLES} same-stream CUDA-event samples after {WARMUP} warmups. Stage events synchronize individually. Total layer and chained layers are independently timed without intermediate fences; stage medians need not sum to the total. Input reset, cache initialization, packing and uploads are outside the events.\n\n| Stage | S=128 (µs) | S=4096 (µs) | 36 × S=128 (ms) | 36 × S=4096 (ms) |\n|---|---:|---:|---:|---:|")?;
    for ((name, x), y) in STAGES
        .into_iter()
        .chain(["**Total layer**"])
        .zip(a.stages.into_iter().chain([a.total]))
        .zip(b.stages.into_iter().chain([b.total]))
    {
        writeln!(
            text,
            "| {name} | {x:.3} | {y:.3} | {:.4} | {:.4} |",
            x * 0.036,
            y * 0.036
        )?;
    }
    writeln!(text,"\n**Measured {layers}-layer chain:** {:.3} µs (S=128), {:.3} µs (S=4096), with separate resident weights and caches, and a shared in-place hidden vector. The 36-layer columns above are linear extrapolations, excluding embeddings, final norm, LM head and sampling.",a.chain,b.chain)?;
    writeln!(text,"\nAgainst the Wave 4 S=4096 unsplit result (2832.384 µs/layer), the measured layer speedup is {:.2}×. A 36-layer decoder-only extrapolation is {:.2} ms/token ({:.1} tokens/s).",2832.384/b.total,0.036*b.total,1e6/(36.*b.total))?;
    writeln!(text,"\nReproduce in PowerShell from the workspace root:\n\n```powershell\n$env:CARGO_TARGET_DIR = 'D:\\SASS\\target-engine-w5'\ncargo test --release -p voltasass-engine -- --nocapture\ncargo run --release -p voltasass-engine -- --layers {layers}\n```")?;
    if save {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("V100-results.md");
        // The independently run test suite owns the verification section.
        let mut report = text.clone();
        let marker = "\n## Safetensors model verification";
        match std::fs::read_to_string(&path) {
            Ok(previous) => {
                if let Some((_, section)) = previous.split_once(marker) {
                    report.push_str(marker);
                    report.push_str(section);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        std::fs::write(path, report)?;
    }
    print!("{text}");
    Ok(())
}
