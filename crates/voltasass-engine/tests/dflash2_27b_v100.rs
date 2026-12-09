//! V100 SM70 real-model E2E verification and decode speed benchmark for
//! `Qwen3.8-27B-Uncensored-IQ4_XS.gguf` (`HybridModel`) + `Qwen3.8-27B-DFlash2` (`DFlash2DraftModel`).
//!
//! Compares Baseline (`none`), N-gram (`K=7`), DFlash 2 (`B=8, K=7`, with Candidate Selector),
//! and DFlash 2 (`B=8, K=7`, argmax without Candidate Selector) across 4 prompts with
//! 100% greedy token exact-match assertions and per-stage latency breakdown.

use std::{path::Path, time::Instant};
use voltasass_engine::{
    hybrid::HybridModel,
    spec_arch::dflash2::DFlash2DraftModel,
    speculative::SpeculativeMethod,
};
use voltasass_runtime::CudaDriver;

const TARGET_GGUF: &str = r"D:\SASS\models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf";
const DFLASH2_DIR: &str = r"D:\SASS\models\Qwen3.8-27B-DFlash2";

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
fn v100_qwen38_27b_dflash2_e2e_and_benchmark() {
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

    let t_target = Instant::now();
    let mut target = HybridModel::load(target_path, ctx.clone(), capacity).unwrap();
    target.set_graph(true);
    let target_load_s = t_target.elapsed().as_secs_f64();

    let t_draft = Instant::now();
    let mut dflash = DFlash2DraftModel::load(dflash_dir, ctx.clone()).unwrap();
    let draft_load_s = t_draft.elapsed().as_secs_f64();

    let target_vram_gib = target.resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let draft_vram_gib = dflash.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let draft_host_mib = dflash.host_bytes() as f64 / (1024.0 * 1024.0);
    let total_vram_gib = target_vram_gib + draft_vram_gib;
    let total_load_s = target_load_s + draft_load_s;

    println!(
        "\n========================================================================================\n\
         [V100 SM70 E2E] Qwen3.8-27B-Uncensored-IQ4_XS + Qwen3.8-27B-DFlash2\n\
         Target load : {target_load_s:.2}s | VRAM: {target_vram_gib:.2} GiB\n\
         DFlash2 load: {draft_load_s:.2}s | VRAM: {draft_vram_gib:.2} GiB | Host codebooks: {draft_host_mib:.1} MiB\n\
         Total       : {total_load_s:.2}s | Total VRAM: {total_vram_gib:.2} GiB (V100 32 GiB)\n\
         DFlash2 cfg : H={} L={} Hq={} Hkv={} D={} B={} K_conv={} G={} is_causal={} layers={:?}\n\
         ========================================================================================",
        dflash.config().hidden_size,
        dflash.config().num_hidden_layers,
        dflash.config().num_attention_heads,
        dflash.config().num_key_value_heads,
        dflash.config().head_dim,
        dflash.config().block_size,
        dflash.config().conv_kernel_size,
        dflash.config().conv_group_size,
        dflash.config().is_causal,
        dflash.config().target_layer_ids,
    );

    let ngram_method = SpeculativeMethod::Ngram {
        min_n: 2,
        max_n: 5,
        draft_tokens: 7,
    };

    for (label, prompt_text, max_tokens) in BENCH_PROMPTS {
        let prompt = target.tokenizer.encode(prompt_text);

        // 1. Baseline (none, CUDA Graph enabled)
        let base = target
            .generate(&prompt, max_tokens, SpeculativeMethod::None, false, false)
            .unwrap();
        let base_tps = (max_tokens - 1) as f64 / base.decode.as_secs_f64();

        // 2. N-gram (K=7)
        let ng = target
            .generate(&prompt, max_tokens, ngram_method, false, false)
            .unwrap();
        assert_eq!(
            ng.tokens, base.tokens,
            "N-gram greedy mismatch on prompt '{label}'"
        );
        let ng_tps = (max_tokens - 1) as f64 / ng.decode.as_secs_f64();

        // 3. DFlash 2 (B=8, K=7, with Candidate Selector, unprofiled for clean peak throughput)
        let df_fast = target
            .generate_with_dflash2(&mut dflash, &prompt, max_tokens, true, false)
            .unwrap();
        assert_eq!(
            df_fast.tokens, base.tokens,
            "DFlash 2 (selector) greedy mismatch on prompt '{label}'"
        );

        // 4. DFlash 2 (B=8, K=7, with Candidate Selector, profiled for per-stage breakdown)
        let df_prof = target
            .generate_with_dflash2(&mut dflash, &prompt, max_tokens, true, true)
            .unwrap();
        assert_eq!(
            df_prof.tokens, base.tokens,
            "DFlash 2 (profiled) greedy mismatch on prompt '{label}'"
        );

        // 5. DFlash 2 ablation without Candidate Selector (plain argmax)
        let df_noselect = target
            .generate_with_dflash2(&mut dflash, &prompt, max_tokens, false, false)
            .unwrap();
        assert_eq!(
            df_noselect.tokens, base.tokens,
            "DFlash 2 (no-selector argmax) greedy mismatch on prompt '{label}'"
        );

        let df_tps = df_fast.decode_tok_s();
        let df_al = df_fast.avg_acceptance_length();
        let df_nosel_al = df_noselect.avg_acceptance_length();
        let df_nosel_tps = df_noselect.decode_tok_s();

        let steps_f = df_prof.verify_steps.max(1) as f64;
        let t_ctx_ms = df_prof.timings.ctx_update.as_secs_f64() * 1000.0 / steps_f;
        let t_draft_ms = df_prof.timings.draft.as_secs_f64() * 1000.0 / steps_f;
        let t_head_ms = df_prof.timings.lm_head.as_secs_f64() * 1000.0 / steps_f;
        let t_sel_ms = df_prof.timings.selector.as_secs_f64() * 1000.0 / steps_f;
        let t_ver_ms = df_prof.timings.verify.as_secs_f64() * 1000.0 / steps_f;

        let preview = target.tokenizer.decode(&base.tokens).unwrap_or_default();
        let preview_short: String = preview.chars().take(120).collect();

        println!(
            "\n--- Prompt: {label} (prompt_tok={}, gen_tok={max_tokens}, greedy_exact_match=100%) ---\n\
               Baseline (none)       : {:6.2} tok/s (1.00x) | ttft={:6.1}ms\n\
               N-gram   (K=7)        : {:6.2} tok/s ({:.2}x) | proposed={:3} accepted={:3}\n\
               DFlash 2 (B=8, sel)   : {:6.2} tok/s ({:.2}x) | AL={:.2} | steps={:2} | prop={:3} acc={:3} ({:5.1}%) | rollbacks={:2}\n\
               DFlash 2 (B=8, argmax): {:6.2} tok/s ({:.2}x) | AL={:.2} | steps={:2} | prop={:3} acc={:3} ({:5.1}%)\n\
               Step breakdown (ms)   : T_ctx={:.2} | T_draft={:.2} | T_lm_head={:.2} | T_sel={:.2} | T_verify={:.2} | Sum={:.2}ms\n\
               Output preview        : {:?}",
            prompt.len(),
            base_tps,
            base.ttft.as_secs_f64() * 1000.0,
            ng_tps,
            ng_tps / base_tps,
            ng.proposed,
            ng.accepted,
            df_tps,
            df_tps / base_tps,
            df_al,
            df_fast.verify_steps,
            df_fast.proposed,
            df_fast.accepted,
            df_fast.acceptance_rate() * 100.0,
            df_fast.rollbacks,
            df_nosel_tps,
            df_nosel_tps / base_tps,
            df_nosel_al,
            df_noselect.verify_steps,
            df_noselect.proposed,
            df_noselect.accepted,
            df_noselect.acceptance_rate() * 100.0,
            t_ctx_ms,
            t_draft_ms,
            t_head_ms,
            t_sel_ms,
            t_ver_ms,
            t_ctx_ms + t_draft_ms + t_head_ms + t_sel_ms + t_ver_ms,
            preview_short,
        );
    }
}
