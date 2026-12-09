//! V100 SM70 real-model E2E verification and decode speed benchmark for
//! `Qwen4-35B-A3B-IQ4_XS.gguf` (`Qwen4Model`) + `Qwen4-35B-A3B-DFlash2` (`DFlash2DraftModel`).
//!
//! Compares Baseline (`none`), N-gram (`K=4`), and DFlash 2 (`K=2, 3, 4` with Candidate Selector
//! and `K=4` argmax ablation) across the same 4 prompts as the 27B benchmark, with
//! 100% greedy token exact-match assertions and per-stage latency breakdown.

use std::{path::Path, time::Instant};
use voltasass_engine::{
    qwen4::{Qwen4DFlash2Tap, Qwen4Model},
    spec_arch::dflash2::DFlash2DraftModel,
    speculative::SpeculativeMethod,
};
use voltasass_runtime::CudaDriver;

const TARGET_GGUF: &str = r"D:\SASS\models\Qwen4-35B-A3B-IQ4_XS.gguf";
const DFLASH2_DIR: &str = r"D:\SASS\models\Qwen4-35B-A3B-DFlash2";

const BENCH_PROMPTS: [(&str, &str, usize); 4] = [
    ("Capital / France", "The capital of France is", 64),
    (
        "GPU",
        "Explain how a GPU works in one concise sentence:",
        64,
    ),
    (
        "YAML",
        "Repeat this exact YAML config and change only version from 1 to 2: name: voltasass, arch: sm70, gpu: Tesla V100-PCIE-32GB, version: 1, features: [pure-rust, sass-emitter, cuda-graph, paged-kv, speculative]. Output:",
        96,
    ),
    (
        "Code / Math",
        "Write a clean Rust function `fn fib(n: u64) -> u64` that computes the n-th Fibonacci number iteratively without recursion, followed by a brief usage example in `fn main()`:\n```rust\n",
        128,
    ),
];

#[test]
fn v100_qwen4_35b_dflash2_e2e_and_benchmark() {
    let target_path = Path::new(TARGET_GGUF);
    let dflash_dir = Path::new(DFLASH2_DIR);
    assert!(
        target_path.exists(),
        "Target GGUF model not found at {TARGET_GGUF}"
    );
    assert!(
        dflash_dir.join("model.safetensors").exists(),
        "DFlash 2 safetensors not found at {DFLASH2_DIR}"
    );

    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let capacity = 512usize;

    let (free_init, total_vram) = ctx.memory_info().unwrap();

    let t_target = Instant::now();
    let mut target = Qwen4Model::load(target_path, ctx.clone(), capacity).unwrap();
    target.set_graph(true);
    let target_load_s = t_target.elapsed().as_secs_f64();
    let (free_after_target, _) = ctx.memory_info().unwrap();

    let t_draft = Instant::now();
    let mut dflash = DFlash2DraftModel::load(dflash_dir, ctx.clone()).unwrap();
    let draft_load_s = t_draft.elapsed().as_secs_f64();
    let (free_after_draft, _) = ctx.memory_info().unwrap();

    let gib = 1024.0 * 1024.0 * 1024.0;
    let target_vram_gib = if target.resident_bytes > 0 {
        target.resident_bytes as f64 / gib
    } else {
        free_init.saturating_sub(free_after_target) as f64 / gib
    };
    let draft_vram_gib = if dflash.resident_bytes() > 0 {
        dflash.resident_bytes() as f64 / gib
    } else {
        free_after_target.saturating_sub(free_after_draft) as f64 / gib
    };
    let draft_host_mib = dflash.host_bytes() as f64 / (1024.0 * 1024.0);
    let total_used_gib = total_vram.saturating_sub(free_after_draft) as f64 / gib;
    let total_delta_gib = free_init.saturating_sub(free_after_draft) as f64 / gib;
    let total_load_s = target_load_s + draft_load_s;

    println!(
        "\n========================================================================================\n\
         [V100 SM70 E2E] Qwen4-35B-A3B-IQ4_XS + Qwen4-35B-A3B-DFlash2\n\
         Target load : {target_load_s:.2}s | VRAM delta: {target_vram_gib:.2} GiB\n\
         DFlash2 load: {draft_load_s:.2}s | VRAM delta: {draft_vram_gib:.2} GiB | Host codebooks: {draft_host_mib:.1} MiB\n\
         Total       : {total_load_s:.2}s | Delta VRAM: {total_delta_gib:.2} GiB | Total GPU Used: {total_used_gib:.2} / {:.2} GiB\n\
         DFlash2 cfg : H={} L={} Hq={} Hkv={} D={} B={} K_conv={} G={} is_causal={} mask={} layers={:?}\n\
         ========================================================================================",
        total_vram as f64 / gib,
        dflash.config().hidden_size,
        dflash.config().num_hidden_layers,
        dflash.config().num_attention_heads,
        dflash.config().num_key_value_heads,
        dflash.config().head_dim,
        dflash.config().block_size,
        dflash.config().conv_kernel_size,
        dflash.config().conv_group_size,
        dflash.config().is_causal,
        dflash.config().mask_token_id,
        dflash.config().target_layer_ids,
    );

    // Quick 4-stream HC tap-point & causal verification on a short prompt (32 tok, K=4)
    let probe_prompt = target.tokenizer.encode(BENCH_PROMPTS[0].1);
    let probe_base = target.generate(&probe_prompt, 32).unwrap();
    let tap_candidates = [
        ("AttnMix (id)", Qwen4DFlash2Tap::AttnMix),
        ("AttnMixNext (id+1)", Qwen4DFlash2Tap::AttnMixNext),
        ("AttnMixPrev (id-1)", Qwen4DFlash2Tap::AttnMixPrev),
        ("FfnMix (id)", Qwen4DFlash2Tap::FfnMix),
        ("Stream0After (id)", Qwen4DFlash2Tap::Stream0After),
        ("StreamSumAfter (id)", Qwen4DFlash2Tap::StreamSumAfter),
        ("StreamSumBefore (id-1)", Qwen4DFlash2Tap::StreamSumBefore),
    ];
    let mut best_tap = Qwen4DFlash2Tap::AttnMix;
    let mut best_tap_al = -1.0f64;
    println!("\n--- 4-stream HC Tap-Point Probe (Capital/France, 32 tok, K=4, is_causal=true) ---");
    for (name, tap) in tap_candidates {
        let r = target
            .generate_with_dflash2_tap(&mut dflash, &probe_prompt, 32, 4, true, false, tap)
            .unwrap();
        assert_eq!(r.tokens, probe_base.tokens, "Tap probe mismatch on {name}");
        let al = r.avg_acceptance_length();
        println!(
            "  {name:<24}: AL={al:.2} | acc={:2}/{:2} ({:5.1}%) | {:6.2} tok/s",
            r.accepted,
            r.proposed,
            r.acceptance_rate() * 100.0,
            r.decode_tok_s(),
        );
        if al > best_tap_al {
            best_tap_al = al;
            best_tap = tap;
        }
    }
    println!("  => Selected best tap: {best_tap:?} (AL={best_tap_al:.2}, is_causal={})", dflash.config().is_causal);

    let ngram_method = SpeculativeMethod::Ngram {
        min_n: 2,
        max_n: 5,
        draft_tokens: 4,
    };

    for (label, prompt_text, max_tokens) in BENCH_PROMPTS {
        let prompt = target.tokenizer.encode(prompt_text);

        // Warmup CUDA graphs on first prompt (already warmed by probe for K=4, baseline/ngram warmed once)
        // 1. Baseline (none, CUDA Graph enabled)
        let base = target.generate(&prompt, max_tokens).unwrap();
        let base_tps = (max_tokens - 1) as f64 / base.decode.as_secs_f64();

        // 2. N-gram (K=4)
        let ng = target
            .generate_with_spec(&prompt, max_tokens, ngram_method)
            .unwrap();
        assert_eq!(
            ng.tokens, base.tokens,
            "N-gram greedy mismatch on prompt '{label}'"
        );
        let ng_tps = (max_tokens - 1) as f64 / ng.decode.as_secs_f64();

        // 3. DFlash 2 for K = 2, 3, 4 (unprofiled peak throughput)
        let mut k_runs = Vec::new();
        for k in [2usize, 3, 4] {
            let r = target
                .generate_with_dflash2_tap(&mut dflash, &prompt, max_tokens, k, true, false, best_tap)
                .unwrap();
            assert_eq!(
                r.tokens, base.tokens,
                "DFlash 2 (K={k}, selector) greedy mismatch on prompt '{label}'"
            );
            k_runs.push((k, r));
        }

        // Pick best K by decode tok/s for profiled breakdown (and also profile K=4 if different)
        let best_k = k_runs
            .iter()
            .max_by(|a, b| a.1.decode_tok_s().total_cmp(&b.1.decode_tok_s()))
            .map(|(k, _)| *k)
            .unwrap();

        let df_prof_best = target
            .generate_with_dflash2_tap(&mut dflash, &prompt, max_tokens, best_k, true, true, best_tap)
            .unwrap();
        assert_eq!(
            df_prof_best.tokens, base.tokens,
            "DFlash 2 (K={best_k}, profiled) greedy mismatch on prompt '{label}'"
        );

        let df_prof_k4 = if best_k == 4 {
            df_prof_best.clone()
        } else {
            let r = target
                .generate_with_dflash2_tap(&mut dflash, &prompt, max_tokens, 4, true, true, best_tap)
                .unwrap();
            assert_eq!(
                r.tokens, base.tokens,
                "DFlash 2 (K=4, profiled) greedy mismatch on prompt '{label}'"
            );
            r
        };

        // 4. DFlash 2 ablation without Candidate Selector (K=4, argmax)
        let df_noselect = target
            .generate_with_dflash2_tap(&mut dflash, &prompt, max_tokens, 4, false, false, best_tap)
            .unwrap();
        assert_eq!(
            df_noselect.tokens, base.tokens,
            "DFlash 2 (K=4, argmax) greedy mismatch on prompt '{label}'"
        );

        let preview = target.tokenizer.decode(&base.tokens).unwrap_or_default();
        let preview_short: String = preview.chars().take(120).collect();

        println!(
            "\n--- Prompt: {label} (prompt_tok={}, gen_tok={max_tokens}, greedy_exact_match=100%) ---\n\
               Baseline (none)       : {:6.2} tok/s (1.00x) | ttft={:6.1}ms\n\
               N-gram   (K=4)        : {:6.2} tok/s ({:.2}x) | proposed={:3} accepted={:3}",
            prompt.len(),
            base_tps,
            base.ttft.as_secs_f64() * 1000.0,
            ng_tps,
            ng_tps / base_tps,
            ng.proposed,
            ng.accepted,
        );
        for (k, r) in &k_runs {
            let tps = r.decode_tok_s();
            let marker = if *k == best_k { " *" } else { "  " };
            println!(
                "  DFlash 2 (K={k}, sel){marker}: {:6.2} tok/s ({:.2}x) | AL={:.2} | steps={:2} | prop={:3} acc={:3} ({:5.1}%) | rollbacks={:2}",
                tps,
                tps / base_tps,
                r.avg_acceptance_length(),
                r.verify_steps,
                r.proposed,
                r.accepted,
                r.acceptance_rate() * 100.0,
                r.rollbacks,
            );
        }
        println!(
            "  DFlash 2 (K=4, argm)  : {:6.2} tok/s ({:.2}x) | AL={:.2} | steps={:2} | prop={:3} acc={:3} ({:5.1}%)",
            df_noselect.decode_tok_s(),
            df_noselect.decode_tok_s() / base_tps,
            df_noselect.avg_acceptance_length(),
            df_noselect.verify_steps,
            df_noselect.proposed,
            df_noselect.accepted,
            df_noselect.acceptance_rate() * 100.0,
        );
        for (tag, prof) in [("K=best", &df_prof_best), ("K=4", &df_prof_k4)] {
            let steps_f = prof.verify_steps.max(1) as f64;
            let t_ctx_ms = prof.timings.ctx_update.as_secs_f64() * 1000.0 / steps_f;
            let t_draft_ms = prof.timings.draft.as_secs_f64() * 1000.0 / steps_f;
            let t_head_ms = prof.timings.lm_head.as_secs_f64() * 1000.0 / steps_f;
            let t_sel_ms = prof.timings.selector.as_secs_f64() * 1000.0 / steps_f;
            let t_ver_ms = prof.timings.verify.as_secs_f64() * 1000.0 / steps_f;
            println!(
                "  Step breakdown ({tag:6}): T_ctx={t_ctx_ms:.2} | T_draft={t_draft_ms:.2} | T_lm_head={t_head_ms:.2} | T_sel={t_sel_ms:.2} | T_verify={t_ver_ms:.2} | Sum={:.2}ms",
                t_ctx_ms + t_draft_ms + t_head_ms + t_sel_ms + t_ver_ms,
            );
            if best_k == 4 {
                break;
            }
        }
        println!("  Output preview        : {preview_short:?}");
    }
}
