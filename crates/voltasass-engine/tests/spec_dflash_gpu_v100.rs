#[path = "../src/spec_arch/dflash_gpu.rs"]
mod dflash_gpu;

use std::sync::Mutex;

use dflash_gpu::{GpuDFlash2Drafter, GpuEagle3Drafter};
use voltasass_engine::spec_arch::dflash::{DFlashConfig, DFlashDrafter, DFlashVariant};
use voltasass_engine::spec_arch::eagle3::{Eagle3Config, l2_norm};
use voltasass_runtime::{CudaContext, CudaDriver, CudaStream};
use voltasass_verify::error_report;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn init_v100() -> (CudaContext, CudaStream) {
    let driver = CudaDriver::load().expect("CUDA driver load failed");
    let dev = driver
        .find_sm70_device()
        .expect("No SM70 (V100) GPU detected");
    let ctx = driver
        .retain_primary(dev.ordinal)
        .expect("retain_primary failed");
    let stream = ctx.create_stream().expect("create_stream failed");
    (ctx, stream)
}

fn synthetic_signal(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * 0.5);
    }
    out
}

// Fingerprint the original V100 output words in their returned order.
fn digest<'a>(xs: impl Iterator<Item = &'a f32>) -> u64 {
    xs.fold(0xcbf29ce484222325, |v, x| {
        (v ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)
    })
}
fn to_f64(xs: &[f32]) -> Vec<f64> {
    xs.iter().map(|&v| f64::from(v)).collect()
}

#[test]
fn dflash2_v100_accuracy_vs_cpu_h512() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();

    let cases = [
        // HMMA.884 uses FP16 activations (~2.5e-4 per matmul), so 6-12 chained matmuls
        // yield ~5e-4..7e-4 l2_rel against FP32 CPU on identical Q4S-G128 QPN weights.
        (DFlashVariant::V2, 1usize, 1e-3f64),
        (DFlashVariant::V1, 1usize, 1e-3f64),
        (DFlashVariant::V2, 2usize, 1e-3f64),
    ];

    for ((variant, num_layers, max_l2_rel), expected) in
        cases
            .into_iter()
            .zip([0x8e7c77ae0877670f, 0x109d9e6397cd246f, 0x314551a816086f38])
    {
        let cfg = DFlashConfig {
            variant,
            block_size: 8,
            mask_token_id: 255,
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers,
            num_heads: 8,
            head_dim: 64,
            vocab_size: 256,
            target_layer_ids: vec![2, 16, 30],
            rms_norm_eps: 1e-6,
            share_lm_head: false,
            max_context_window: 32,
            local_conv_kernel: 3,
            candidate_top_k: 4,
            coherence_weight: 0.35,
        };

        let cpu_fp32 = DFlashDrafter::new_synthetic(cfg.clone(), 0xDF1A_5402).unwrap();
        let cpu_qdeq = GpuDFlash2Drafter::dequantize_cpu_drafter(&cpu_fp32).unwrap();
        let mut gpu = GpuDFlash2Drafter::from_cpu_drafter(ctx.clone(), &stream, &cpu_fp32).unwrap();

        let ctx_len = 4usize;
        let target_multi = synthetic_signal(
            ctx_len * cfg.target_layer_ids.len() * cfg.hidden_size,
            0x1234_5678,
        );
        let last_token = 42usize;

        let ref_qdeq = cpu_qdeq.forward_block(last_token, &target_multi).unwrap();
        let gpu_out = gpu
            .forward_block(&stream, last_token, &target_multi)
            .unwrap();

        assert_eq!(
            digest(gpu_out.block_hidden.iter().chain(&gpu_out.logits)),
            expected
        );
        let replay = gpu
            .forward_block(&stream, last_token, &target_multi)
            .unwrap();
        assert_eq!(
            digest(replay.block_hidden.iter().chain(&replay.logits)),
            expected
        );
        // Change both staged values while reusing the same Replay Graph.
        let changed = synthetic_signal(target_multi.len(), 0xF123);
        let hit = gpu
            .forward_block(&stream, last_token + 1, &changed)
            .unwrap();
        gpu.forward_block(&stream, last_token, &[]).unwrap();
        let eager = gpu
            .forward_block(&stream, last_token + 1, &changed)
            .unwrap();
        assert_eq!(
            digest(hit.block_hidden.iter().chain(&hit.logits)),
            digest(eager.block_hidden.iter().chain(&eager.logits))
        );

        let err_hidden = error_report(
            &to_f64(&ref_qdeq.block_hidden),
            &to_f64(&gpu_out.block_hidden),
        );
        let err_logits = error_report(&to_f64(&ref_qdeq.logits), &to_f64(&gpu_out.logits));

        println!(
            "[DFlash {:?} L={} H=512 V=256 B=8] GPU vs Q4S-CPU: hidden l2_rel={:.6e} (non_finite={}), logits l2_rel={:.6e} (non_finite={})",
            variant,
            num_layers,
            err_hidden.l2_rel,
            err_hidden.non_finite_count,
            err_logits.l2_rel,
            err_logits.non_finite_count,
        );

        assert_eq!(err_hidden.non_finite_count, 0, "non-finite in block_hidden");
        assert_eq!(err_logits.non_finite_count, 0, "non-finite in logits");
        assert!(
            err_hidden.l2_rel <= max_l2_rel,
            "DFlash {:?} L={} hidden l2_rel too high: {:.6e} > {:.1e}",
            variant,
            num_layers,
            err_hidden.l2_rel,
            max_l2_rel
        );
        assert!(
            err_logits.l2_rel <= max_l2_rel,
            "DFlash {:?} L={} logits l2_rel too high: {:.6e} > {:.1e}",
            variant,
            num_layers,
            err_logits.l2_rel,
            max_l2_rel
        );
    }
}

#[test]
fn eagle31_v100_accuracy_vs_cpu_h512() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();

    for (fc_norm, norm_output) in [(true, true), (false, false)] {
        let cfg = Eagle3Config {
            hidden_size: 512,
            intermediate_size: 1024,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 512,
            draft_vocab_size: 256,
            d2t: (0..256).map(|i| i * 2).collect(),
            aux_layer_ids: vec![2, 16, 30],
            rms_eps: 1e-6,
            fc_norm,
            norm_output,
            draft_depth: 4,
            tree_top_k: 3,
            max_tree_nodes: 16,
        };

        let seed = 0xEA61_E310u64;
        let mut gpu =
            GpuEagle3Drafter::new_synthetic(ctx.clone(), &stream, cfg.clone(), seed).unwrap();

        let aux0 = synthetic_signal(cfg.hidden_size, 101);
        let aux1 = synthetic_signal(cfg.hidden_size, 202);
        let aux2 = synthetic_signal(cfg.hidden_size, 303);
        let aux_refs: Vec<&[f32]> = vec![&aux0, &aux1, &aux2];
        let token_id = 17usize;

        let (ref_fused, ref_fb, ref_logits) =
            GpuEagle3Drafter::dequantized_cpu_fuse_and_step(&cfg, seed, &aux_refs, token_id)
                .unwrap();

        let gpu_fused = gpu.fuse_aux_features(&stream, &aux_refs).unwrap();
        let (gpu_fb, gpu_logits) = gpu.step_and_logits(&stream, token_id, &gpu_fused).unwrap();

        assert_eq!(
            digest(gpu_fused.iter().chain(&gpu_fb).chain(&gpu_logits)),
            if fc_norm {
                0x63645f7017a2667b
            } else {
                0x2f1cc4af72b734ab
            }
        );
        let err_fused = error_report(&to_f64(&ref_fused), &to_f64(&gpu_fused));
        let err_fb = error_report(&to_f64(&ref_fb), &to_f64(&gpu_fb));
        let err_logits = error_report(&to_f64(&ref_logits), &to_f64(&gpu_logits));

        println!(
            "[EAGLE-3.1 fc_norm={} norm_out={} H=512 Vd=256] GPU vs Q4S-CPU: fused={:.6e}, fb={:.6e}, logits={:.6e}",
            fc_norm, norm_output, err_fused.l2_rel, err_fb.l2_rel, err_logits.l2_rel
        );

        assert_eq!(err_fused.non_finite_count, 0);
        assert_eq!(err_fb.non_finite_count, 0);
        assert_eq!(err_logits.non_finite_count, 0);
        assert!(
            err_fused.l2_rel <= 5e-4,
            "fused l2_rel={:.6e}",
            err_fused.l2_rel
        );
        assert!(
            err_fb.l2_rel <= 5e-4,
            "feedback l2_rel={:.6e}",
            err_fb.l2_rel
        );
        assert!(
            err_logits.l2_rel <= 5e-4,
            "logits l2_rel={:.6e}",
            err_logits.l2_rel
        );

        // Multi-step autoregressive chain & KV rollback check
        let mut cur_h = gpu_fb;
        for step in 1..4 {
            let (next_h, next_logits) = gpu
                .step_and_logits(&stream, token_id + step, &cur_h)
                .unwrap();
            assert!(next_h.iter().all(|v| v.is_finite()));
            assert!(next_logits.iter().all(|v| v.is_finite()));
            if norm_output {
                let n = l2_norm(&next_h);
                assert!(n > 10.0 && n < 40.0, "norm_output norm drifted: {n}");
            }
            cur_h = next_h;
        }
        assert_eq!(gpu.kv_len(), 4);
        gpu.truncate_kv(2);
        assert_eq!(gpu.kv_len(), 2);
        gpu.reset_kv();
        assert_eq!(gpu.kv_len(), 0);
        let (_, reset_logits) = gpu.step_and_logits(&stream, token_id, &gpu_fused).unwrap();
        assert_eq!(digest(reset_logits.iter()), digest(gpu_logits.iter()));
    }
}

#[test]
fn dflash2_v100_latency_benchmarks() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();

    let cases = [
        // (label, H, I, num_layers, num_heads, head_dim, vocab, block_size, ctx_len)
        (
            "2B-scale H=2048 B=4 L=1",
            2048,
            5504,
            1,
            16,
            128,
            32000,
            4,
            16,
        ),
        (
            "2B-scale H=2048 B=8 L=1",
            2048,
            5504,
            1,
            16,
            128,
            32000,
            8,
            16,
        ),
        (
            "8B-scale H=4096 B=8 L=1",
            4096,
            11008,
            1,
            32,
            128,
            32000,
            8,
            16,
        ),
        (
            "8B-scale H=4096 B=16 L=1",
            4096,
            11008,
            1,
            32,
            128,
            32000,
            16,
            16,
        ),
        (
            "8B-scale H=4096 B=16 L=2",
            4096,
            11008,
            2,
            32,
            128,
            32000,
            16,
            16,
        ),
    ];

    println!("\n=== V100 SM70 SASS GpuDFlash2Drafter Latency Benchmarks ===");
    for (label, h, inter, layers, nh, hd, vocab, b, ctx_len) in cases {
        let cfg = DFlashConfig {
            variant: DFlashVariant::V2,
            block_size: b,
            mask_token_id: vocab - 1,
            hidden_size: h,
            intermediate_size: inter,
            num_layers: layers,
            num_heads: nh,
            head_dim: hd,
            vocab_size: vocab,
            target_layer_ids: vec![2, 16, 30],
            rms_norm_eps: 1e-6,
            share_lm_head: false,
            max_context_window: 64,
            local_conv_kernel: 3,
            candidate_top_k: 4,
            coherence_weight: 0.35,
        };
        let cpu = DFlashDrafter::new_synthetic(cfg.clone(), 0xBEEF_0001).unwrap();
        let mut gpu = GpuDFlash2Drafter::from_cpu_drafter(ctx.clone(), &stream, &cpu).unwrap();
        let target_multi = synthetic_signal(ctx_len * 3 * h, 0xCAFE_1234);

        let rpt = gpu
            .benchmark_forward_block(&stream, 7, &target_multi, 5, 30)
            .unwrap();
        println!(
            "  {label:<26} | median={:7.1} us/block | {:6.1} us/tok ({} draft toks) | min={:7.1} us | p95={:7.1} us | VRAM={:.1} MiB",
            rpt.median_block_us,
            rpt.us_per_draft_token,
            rpt.draft_tokens,
            rpt.min_block_us,
            rpt.p95_block_us,
            rpt.vram_weight_bytes as f64 / (1024.0 * 1024.0),
        );
        assert!(rpt.median_block_us > 0.0 && rpt.median_block_us.is_finite());
    }
}

#[test]
fn eagle31_v100_latency_benchmarks() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();

    let cases = [
        // (label, H, I, nh, nkv, hd, vocab, draft_vocab, kv_prefix)
        (
            "2B-scale H=2048 Vd=32k",
            2048,
            5504,
            16,
            4,
            128,
            32000,
            32000,
            64,
        ),
        (
            "8B-scale H=4096 Vd=32k",
            4096,
            11008,
            32,
            8,
            128,
            32000,
            32000,
            64,
        ),
        (
            "8B-scale H=4096 Vd=16k",
            4096,
            11008,
            32,
            8,
            128,
            32000,
            16384,
            128,
        ),
    ];

    println!("\n=== V100 SM70 SASS GpuEagle3Drafter (EAGLE-3.1) Latency Benchmarks ===");
    for (label, h, inter, nh, nkv, hd, vocab, draft_vocab, kv_prefix) in cases {
        let cfg = Eagle3Config {
            hidden_size: h,
            intermediate_size: inter,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            vocab_size: vocab,
            draft_vocab_size: draft_vocab,
            d2t: if draft_vocab == vocab {
                Vec::new()
            } else {
                (0..draft_vocab).collect()
            },
            aux_layer_ids: vec![2, 16, 30],
            rms_eps: 1e-6,
            fc_norm: true,
            norm_output: true,
            draft_depth: 5,
            tree_top_k: 4,
            max_tree_nodes: 32,
        };
        let mut gpu =
            GpuEagle3Drafter::new_synthetic(ctx.clone(), &stream, cfg, 0xEA61_9999).unwrap();
        let a0 = synthetic_signal(h, 11);
        let a1 = synthetic_signal(h, 22);
        let a2 = synthetic_signal(h, 33);
        let aux_refs: Vec<&[f32]> = vec![&a0, &a1, &a2];

        let rpt = gpu
            .benchmark_step(&stream, &aux_refs, 5, kv_prefix, 5, 30)
            .unwrap();
        println!(
            "  {label:<24} | fuse={:6.1} us | step median={:7.1} us/step | min={:7.1} us | p95={:7.1} us | kv={} | VRAM={:.1} MiB",
            rpt.median_fuse_us,
            rpt.median_step_us,
            rpt.min_step_us,
            rpt.p95_step_us,
            rpt.kv_len,
            rpt.vram_weight_bytes as f64 / (1024.0 * 1024.0),
        );
        assert!(rpt.median_step_us > 0.0 && rpt.median_step_us.is_finite());
    }
}
