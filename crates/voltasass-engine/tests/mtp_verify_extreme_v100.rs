//! V100 (SM70) extreme MTP Verify & Draft benchmark for Qwen4-35B-A3B-IQ4_XS.gguf.
//!
//! Compares Baseline (`none`) vs `MTP k=1`, `MTP k=2`, and `Adaptive k in {0,1,2}`
//! across `France`, `GPU`, and `YAML` prompts (plus 3-prompt aggregate), verifying
//! 100% greedy exact token match.

use std::{path::Path, sync::Mutex, time::Instant};
use voltasass_engine::{
    qwen4::{Qwen4Model, Qwen4Run},
    speculative::SpeculativeMethod,
};
use voltasass_runtime::CudaDriver;

static GPU_LOCK: Mutex<()> = Mutex::new(());

const PROMPTS: [(&str, &str); 3] = [
    ("France", "The capital of France is"),
    (
        "GPU",
        "Explain concisely how NVIDIA Volta SM70 Tensor Cores accelerate FP16 matrix multiplication and why warp-level matrix fragments improve arithmetic intensity:",
    ),
    (
        "YAML",
        "Write a clean YAML configuration file for a Kubernetes deployment named \"voltasass-api\" with 3 replicas, container port 8080, readiness and liveness probes, resource limits, and environment variables:\n```yaml\n",
    ),
];

#[derive(Default, Clone)]
struct Agg {
    gen_tokens: usize,
    decode_s: f64,
    verify_s: f64,
    draft_s: f64,
    proposed: usize,
    accepted: usize,
    steps: usize,
}

impl Agg {
    fn add(&mut self, run: &Qwen4Run, gen_tokens: usize) {
        self.gen_tokens += gen_tokens;
        self.decode_s += run.decode.as_secs_f64();
        self.verify_s += run.verify.as_secs_f64();
        self.draft_s += run.draft.as_secs_f64();
        self.proposed += run.proposed;
        self.accepted += run.accepted;
        self.steps += run.steps;
    }

    fn tps(&self) -> f64 {
        if self.decode_s > 0.0 {
            self.gen_tokens as f64 / self.decode_s
        } else {
            0.0
        }
    }

    fn acc_pct(&self) -> f64 {
        if self.proposed > 0 {
            self.accepted as f64 / self.proposed as f64 * 100.0
        } else {
            0.0
        }
    }

    fn ms_per_step_verify(&self) -> f64 {
        if self.steps > 0 {
            self.verify_s * 1000.0 / self.steps as f64
        } else {
            0.0
        }
    }

    fn ms_per_step_draft(&self) -> f64 {
        if self.steps > 0 {
            self.draft_s * 1000.0 / self.steps as f64
        } else {
            0.0
        }
    }
}

#[test]
fn v100_qwen4_mtp_verify_extreme_bench() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var_os("QWEN4_GGUF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(r"D:\SASS\models\Qwen4-35B-A3B-IQ4_XS.gguf").to_path_buf());
    assert!(
        path.exists(),
        "Qwen4 GGUF model not found at {}",
        path.display()
    );

    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let t_load = Instant::now();
    let mut model = Qwen4Model::load_with_mtp(&path, ctx, 512, true).unwrap();
    model.set_graph(true);
    let load_s = t_load.elapsed().as_secs_f64();
    let vram_gib = model.resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let max_tokens = 64usize;
    let gen_tokens = max_tokens - 1;

    // Warm up CUDA graphs for baseline, MTP k=1, k=2, and adaptive k in {0,1,2}.
    let warm_ids = model.tokenizer.encode(PROMPTS[0].1);
    let _ = model
        .generate_with_spec(&warm_ids, 16, SpeculativeMethod::None)
        .unwrap();
    let _ = model
        .generate_with_spec(&warm_ids, 16, SpeculativeMethod::Mtp { draft_tokens: 1 })
        .unwrap();
    let _ = model
        .generate_with_spec(&warm_ids, 16, SpeculativeMethod::Mtp { draft_tokens: 2 })
        .unwrap();
    let _ = model.generate_with_adaptive_mtp(&warm_ids, 16, 2).unwrap();

    println!(
        "\n========================================================================================================\n\
         [V100 SM70] Qwen4-35B-A3B-IQ4_XS Extreme MTP Verify Benchmark | load={load_s:.2}s | VRAM={vram_gib:.2} GiB | gen={gen_tokens} tok\n\
         ========================================================================================================"
    );

    let mut agg_base = Agg::default();
    let mut agg_k1 = Agg::default();
    let mut agg_k2 = Agg::default();
    let mut agg_ad = Agg::default();

    for (label, text) in PROMPTS {
        let ids = model.tokenizer.encode(text);

        let base = model
            .generate_with_spec(&ids, max_tokens, SpeculativeMethod::None)
            .unwrap();
        let k1 = model
            .generate_with_spec(&ids, max_tokens, SpeculativeMethod::Mtp { draft_tokens: 1 })
            .unwrap();
        let k2 = model
            .generate_with_spec(&ids, max_tokens, SpeculativeMethod::Mtp { draft_tokens: 2 })
            .unwrap();
        let ad = model.generate_with_adaptive_mtp(&ids, max_tokens, 2).unwrap();

        assert_eq!(k1.tokens, base.tokens, "MTP k=1 mismatch on {label}");
        assert_eq!(k2.tokens, base.tokens, "MTP k=2 mismatch on {label}");
        assert_eq!(ad.tokens, base.tokens, "Adaptive MTP mismatch on {label}");

        agg_base.add(&base, gen_tokens);
        agg_k1.add(&k1, gen_tokens);
        agg_k2.add(&k2, gen_tokens);
        agg_ad.add(&ad, gen_tokens);

        let base_tps = gen_tokens as f64 / base.decode.as_secs_f64();
        let t_base_ms = base.decode.as_secs_f64() * 1000.0 / gen_tokens as f64;

        println!(
            "\n--- Prompt: {label} (prompt_tok={}, gen_tok={gen_tokens}, exact_match=100%) ---",
            ids.len()
        );
        println!(
            "  none        | {:6.2} tok/s (1.000x) | T_base={:6.2} ms/tok | steps={:2} | ws={:.1} MiB",
            base_tps,
            t_base_ms,
            base.steps,
            base.workspace_bytes as f64 / (1024.0 * 1024.0),
        );
        for (name, r) in [
            ("MTP k=1    ", &k1),
            ("MTP k=2    ", &k2),
            ("Adaptive   ", &ad),
        ] {
            let tps = gen_tokens as f64 / r.decode.as_secs_f64();
            let acc = if r.proposed > 0 {
                r.accepted as f64 / r.proposed as f64 * 100.0
            } else {
                0.0
            };
            let tv_ms = if r.steps > 0 {
                r.verify.as_secs_f64() * 1000.0 / r.steps as f64
            } else {
                0.0
            };
            let td_ms = if r.steps > 0 {
                r.draft.as_secs_f64() * 1000.0 / r.steps as f64
            } else {
                0.0
            };
            println!(
                "  {name} | {:6.2} tok/s ({:.3}x) | T_verify={:6.2} ms/step | T_draft={:5.2} ms/step | acc={:2}/{:2} ({:5.1}%) | steps={:2} | ws={:.1} MiB",
                tps,
                tps / base_tps,
                tv_ms,
                td_ms,
                r.accepted,
                r.proposed,
                acc,
                r.steps,
                r.workspace_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    let base_tps = agg_base.tps();
    let t_base_ms = agg_base.decode_s * 1000.0 / agg_base.gen_tokens as f64;
    println!("\n=== 3-Prompt Aggregate (France + GPU + YAML, total gen={} tok) ===", agg_base.gen_tokens);
    println!(
        "  none        | {:6.2} tok/s (1.000x) | T_base={:6.2} ms/tok",
        base_tps, t_base_ms
    );
    for (name, agg) in [
        ("MTP k=1    ", &agg_k1),
        ("MTP k=2    ", &agg_k2),
        ("Adaptive   ", &agg_ad),
    ] {
        println!(
            "  {name} | {:6.2} tok/s ({:.3}x) | T_verify={:6.2} ms/step | T_draft={:5.2} ms/step | acc={:3}/{:3} ({:5.1}%) | steps={:3}",
            agg.tps(),
            agg.tps() / base_tps,
            agg.ms_per_step_verify(),
            agg.ms_per_step_draft(),
            agg.accepted,
            agg.proposed,
            agg.acc_pct(),
            agg.steps,
        );
    }
}
