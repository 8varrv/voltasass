//! Tesla V100 (SM70) live integration & accuracy/latency verification for VoltaSASS VLM PoC.
//!
//! Run with:
//!   $env:CARGO_TARGET_DIR = "D:\SASS\target-sub-vlm"
//!   cargo test -p voltasass-engine --test vlm_v100 -- --nocapture

#[path = "../src/vlm.rs"]
mod vlm;

use std::{
    error::Error,
    path::Path,
    sync::{Mutex, MutexGuard},
};
use vlm::*;
use voltasass_engine::{
    forward_decode_layer, safetensors::Safetensors, DecodeEngine, ModelConfig, PackedLayerWeights,
    QwenConfig,
};
use voltasass_pack::{quantize_paired_gate_up, quantize_q4s_qpn};
use voltasass_runtime::CudaDriver;
use voltasass_verify::error_report;

static V100_LOCK: Mutex<()> = Mutex::new(());

fn make_test_image(w: usize, h: usize) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = (((x + y) * 127) / (w + h).max(1)) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::from_raw_rgb(w, h, data).unwrap()
}

fn retain_v100() -> Result<(MutexGuard<'static, ()>, voltasass_runtime::CudaContext), Box<dyn Error>>
{
    let guard = V100_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    Ok((guard, driver.retain_primary(dev.ordinal)?))
}

#[test]
fn test_image_preprocess_formats_and_patching() -> Result<(), Box<dyn Error>> {
    let img = make_test_image(37, 29);

    // 1. PPM P6 roundtrip
    let ppm_bytes = img.to_ppm_bytes();
    let from_ppm = RgbImage::from_bytes(&ppm_bytes)?;
    assert_eq!(from_ppm, img);

    // 2. PPM P3 ASCII
    let p3 = b"P3\n# comment\n2 1\n255\n10 20 30 200 150 100\n";
    let from_p3 = RgbImage::from_bytes(p3)?;
    assert_eq!(from_p3.width, 2);
    assert_eq!(from_p3.height, 1);
    assert_eq!(from_p3.data, vec![10, 20, 30, 200, 150, 100]);

    // 3. BMP 24-bit roundtrip
    let bmp_bytes = img.to_bmp_bytes();
    let from_bmp = RgbImage::from_bytes(&bmp_bytes)?;
    assert_eq!(from_bmp, img);

    // 4. Minimal uncompressed PNG roundtrip
    let png_bytes = img.to_uncompressed_png_bytes();
    let from_png = RgbImage::from_bytes(&png_bytes)?;
    assert_eq!(from_png, img);

    // 5. Bilinear resize + CLIP/Qwen-VL normalization + 2D patch extraction (merge=2)
    let cfg = PreprocessConfig::qwen_vl(224, 224);
    let pre = preprocess_image(&from_png, &cfg)?;
    assert_eq!(pre.grid_h, 16);
    assert_eq!(pre.grid_w, 16);
    assert_eq!(pre.num_patches, 256);
    assert_eq!(pre.patch_dim, 3 * 14 * 14);
    assert_eq!(pre.merged_grid_h, 8);
    assert_eq!(pre.merged_grid_w, 8);
    assert_eq!(pre.patches.len(), 256 * 588);
    assert!(pre.patches.iter().all(|v| v.is_finite()));

    // 6. SigLIP normalization
    let sig_cfg = PreprocessConfig::siglip(112, 14);
    let sig_pre = preprocess_image(&img, &sig_cfg)?;
    assert_eq!(sig_pre.num_patches, 64);
    assert!(sig_pre.patches.iter().all(|&v| (-1.01..=1.01).contains(&v)));

    println!(
        "[preprocess] PPM/BMP/PNG roundtrip OK | 224x224 -> {} patches (patch_dim={}) -> {}x{} merged tokens",
        pre.num_patches, pre.patch_dim, pre.merged_grid_h, pre.merged_grid_w
    );
    Ok(())
}

#[test]
fn test_vision_encoder_qwen_vl_v100_accuracy_and_latency() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let img = make_test_image(224, 224);
    let pre_cfg = PreprocessConfig::qwen_vl(224, 224);
    let pre = preprocess_image(&img, &pre_cfg)?;

    let cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 256,
        intermediate_size: 512,
        num_heads: 4,
        num_layers: 4,
        llm_hidden_size: 1024,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::RmsNorm,
        mlp_kind: VisionMlpKind::SwiGlu,
        pos_embed: VisionPosEmbedKind::VisionRope2D {
            rope_theta: 10_000.0,
        },
    };
    let weights = VisionEncoderWeights::synthetic(cfg, pre.num_patches, 42);
    let gpu = GpuVisionEncoder::new(ctx, &weights)?;

    // Warmup + timed runs on V100
    let _ = gpu.encode_image(&pre)?;
    let mut times = Vec::new();
    let mut gpu_out = Vec::new();
    for _ in 0..5 {
        let (out, ms) = gpu.encode_image(&pre)?;
        gpu_out = out;
        times.push(ms);
    }
    times.sort_by(f64::total_cmp);
    let median_ms = times[times.len() / 2];

    let ref_f64 = vision_encoder_reference_f64(&weights, &pre);
    let actual_f64: Vec<f64> = gpu_out.iter().map(|&v| f64::from(v)).collect();
    let rep = error_report(&ref_f64, &actual_f64);

    println!(
        "[V100 Qwen-VL VisionEncoder] patches={} -> merged={} (llm_dim=1024, 4L RMSNorm+2DRoPE+BidirAttn+SwiGLU) | l2_rel={:.3e}, max_abs={:.3e} | latency={:.3} ms/image",
        pre.num_patches,
        pre.merged_grid_h * pre.merged_grid_w,
        rep.l2_rel,
        rep.max_abs,
        median_ms
    );
    assert_eq!(rep.non_finite_count, 0);
    assert!(
        rep.l2_rel < 1e-4,
        "Qwen-VL VisionEncoder GPU vs FP64 CPU l2_rel too high: {:.3e}",
        rep.l2_rel
    );
    Ok(())
}

#[test]
fn test_vision_encoder_siglip_vit_v100_accuracy_and_latency() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let img = make_test_image(112, 112);
    let pre_cfg = PreprocessConfig::siglip(112, 14);
    let pre = preprocess_image(&img, &pre_cfg)?;

    let cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 1,
        hidden_size: 256,
        intermediate_size: 512,
        num_heads: 4,
        num_layers: 3,
        llm_hidden_size: 512,
        norm_eps: 1e-5,
        norm_kind: VisionNormKind::LayerNorm,
        mlp_kind: VisionMlpKind::Gelu,
        pos_embed: VisionPosEmbedKind::Learned2D,
    };
    let weights = VisionEncoderWeights::synthetic(cfg, pre.num_patches, 1337);
    let gpu = GpuVisionEncoder::new(ctx, &weights)?;

    let _ = gpu.encode_image(&pre)?;
    let mut times = Vec::new();
    let mut gpu_out = Vec::new();
    for _ in 0..5 {
        let (out, ms) = gpu.encode_image(&pre)?;
        gpu_out = out;
        times.push(ms);
    }
    times.sort_by(f64::total_cmp);
    let median_ms = times[times.len() / 2];

    let ref_f64 = vision_encoder_reference_f64(&weights, &pre);
    let actual_f64: Vec<f64> = gpu_out.iter().map(|&v| f64::from(v)).collect();
    let rep = error_report(&ref_f64, &actual_f64);

    println!(
        "[V100 SigLIP/ViT VisionEncoder] patches={} (llm_dim=512, 3L LayerNorm+Pos2D+BidirAttn+GELU) | l2_rel={:.3e}, max_abs={:.3e} | latency={:.3} ms/image",
        pre.num_patches, rep.l2_rel, rep.max_abs, median_ms
    );
    assert_eq!(rep.non_finite_count, 0);
    assert!(
        rep.l2_rel < 1e-4,
        "SigLIP/ViT VisionEncoder GPU vs FP64 CPU l2_rel too high: {:.3e}",
        rep.l2_rel
    );
    Ok(())
}

#[test]
fn test_vision_encoder_w4a16_hmma_projection_v100() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 128,
        intermediate_size: 256,
        num_heads: 4,
        num_layers: 1,
        llm_hidden_size: 1024,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::RmsNorm,
        mlp_kind: VisionMlpKind::Gelu,
        pos_embed: VisionPosEmbedKind::Learned2D,
    };
    let weights = VisionEncoderWeights::synthetic(cfg, 64, 77);
    let gpu = GpuVisionEncoder::new(ctx, &weights)?;

    // Test W4A16 QPN HMMA Tensor Core projection [M=64, K=512] x [N=1024, K=512]^T
    let (m, n, k) = (64usize, 1024usize, 512usize);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
        .collect();
    let w = &weights.projector.fc2_weight;
    let (out, ms) = gpu.run_w4a16_hmma_projection(&a, w, m, n, k)?;
    assert_eq!(out.len(), m * n);
    assert!(out.iter().all(|v| v.is_finite()));

    // Compare against unquantized FP64 matmul (Q4S quantization error ~ 5-8%)
    let mut ref_out = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for t in 0..k {
                acc += f64::from(a[r * k + t]) * f64::from(w[c * k + t]);
            }
            ref_out[r * n + c] = acc;
        }
    }
    let act_f64: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
    let rep = error_report(&ref_out, &act_f64);
    println!(
        "[V100 W4A16 QPN HMMA Projector] shape=({m}x{k})*({n}x{k})^T | l2_rel={:.3e} (4-bit quant) | latency={:.3} ms",
        rep.l2_rel, ms
    );
    assert_eq!(rep.non_finite_count, 0);
    assert!(rep.l2_rel < 0.12, "W4A16 HMMA l2_rel unexpectedly high: {:.3e}", rep.l2_rel);
    Ok(())
}

#[test]
fn test_mrope_3d_position_ids_and_gpu_accuracy() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let stream = ctx.create_stream()?;

    let segments = [
        MultimodalSegment::Text(3),
        MultimodalSegment::ImageGrid {
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
        },
        MultimodalSegment::Text(2),
    ];
    let pos_ids = build_mrope_position_ids(&segments);
    assert_eq!(pos_ids.len(), 3 + 16 + 2);
    // Text prefix: [0,0,0], [1,1,1], [2,2,2]
    assert_eq!(pos_ids[0], [0, 0, 0]);
    assert_eq!(pos_ids[2], [2, 2, 2]);
    // Image grid starts at base=3: (t=0,h=0,w=0) -> [3,3,3], (t=0,h=2,w=3) -> [3,5,6]
    assert_eq!(pos_ids[3], [3, 3, 3]);
    assert_eq!(pos_ids[3 + 2 * 4 + 3], [3, 5, 6]);
    // Post-image text starts at 3 + max(1, 4, 4) = 7
    assert_eq!(pos_ids[19], [7, 7, 7]);
    assert_eq!(pos_ids[20], [8, 8, 8]);

    let cfg = MRopeConfig::qwen2_vl_default(); // sections=[16, 24, 24], head_dim=128
    let num_heads = 8usize;
    let x: Vec<f32> = (0..pos_ids.len() * num_heads * cfg.head_dim)
        .map(|i| ((i % 131) as f32 - 65.0) * 0.03)
        .collect();

    let gpu_out = apply_mrope_gpu(&ctx, &stream, &x, &pos_ids, num_heads, &cfg)?;
    let ref_f64 = apply_mrope_cpu_f64(&x, &pos_ids, num_heads, &cfg)?;
    let act_f64: Vec<f64> = gpu_out.iter().map(|&v| f64::from(v)).collect();
    let rep = error_report(&ref_f64, &act_f64);

    println!(
        "[V100 M-RoPE 3D] seq_len={}, heads={}, head_dim={}, sections={:?} | l2_rel={:.3e}, max_abs={:.3e}",
        pos_ids.len(), num_heads, cfg.head_dim, cfg.sections, rep.l2_rel, rep.max_abs
    );
    assert_eq!(rep.non_finite_count, 0);
    assert!(
        rep.l2_rel < 1e-6,
        "M-RoPE GPU vs FP64 CPU l2_rel too high: {:.3e}",
        rep.l2_rel
    );
    Ok(())
}

#[test]
fn test_mmproj_gguf_roundtrip_and_v100_execution() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let img = make_test_image(56, 56);
    let pre = preprocess_image(&img, &PreprocessConfig::qwen_vl(56, 56))?;
    assert_eq!(pre.num_patches, 16);
    assert_eq!(pre.merged_grid_h * pre.merged_grid_w, 4);

    let cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 128,
        intermediate_size: 256,
        num_heads: 4,
        num_layers: 2,
        llm_hidden_size: 256,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::LayerNorm,
        mlp_kind: VisionMlpKind::Gelu,
        pos_embed: VisionPosEmbedKind::Learned2D,
    };
    let orig = VisionEncoderWeights::synthetic(cfg, pre.num_patches, 999);

    let gguf_path = std::env::temp_dir().join(format!(
        "voltasass_test_mmproj_{}.gguf",
        std::process::id()
    ));
    write_dummy_mmproj_gguf(&gguf_path, &orig, 56)?;

    let mut mm = MmprojGguf::open(&gguf_path)?;
    let _ = std::fs::remove_file(&gguf_path);

    assert_eq!(mm.metadata.projector_type, "qwen2vl_merger");
    assert!(mm.metadata.has_vision_encoder);
    assert_eq!(mm.metadata.embedding_length, 128);
    assert_eq!(mm.metadata.block_count, 2);
    assert_eq!(mm.metadata.head_count, 4);
    assert_eq!(mm.metadata.patch_size, 14);
    assert_eq!(mm.metadata.spatial_merge_size, 2);
    assert_eq!(mm.metadata.projection_dim, 256);
    assert_eq!(mm.metadata.image_size, 56);
    assert!((mm.metadata.image_mean[0] - ImageNormConfig::qwen_vl().mean[0]).abs() < 1e-6);
    assert!((mm.metadata.image_std[0] - ImageNormConfig::qwen_vl().std[0]).abs() < 1e-6);
    assert!(!mm.metadata.vision_tensors.is_empty());
    assert!(!mm.metadata.projector_tensors.is_empty());

    let loaded = mm.load_weights(
        VisionNormKind::LayerNorm,
        VisionMlpKind::Gelu,
        VisionPosEmbedKind::Learned2D,
    )?;

    let gpu_orig = GpuVisionEncoder::new(ctx.clone(), &orig)?;
    let gpu_loaded = GpuVisionEncoder::new(ctx, &loaded)?;
    let (out_orig, _) = gpu_orig.encode_image(&pre)?;
    let (out_loaded, ms) = gpu_loaded.encode_image(&pre)?;
    let a: Vec<f64> = out_orig.iter().map(|&v| f64::from(v)).collect();
    let b: Vec<f64> = out_loaded.iter().map(|&v| f64::from(v)).collect();
    let rep = error_report(&a, &b);

    println!(
        "[mmproj GGUF roundtrip] vision_tensors={}, projector_tensors={} | GPU parity l2_rel={:.3e} | latency={:.3} ms",
        mm.metadata.vision_tensors.len(),
        mm.metadata.projector_tensors.len(),
        rep.l2_rel,
        ms
    );
    assert_eq!(rep.non_finite_count, 0);
    assert_eq!(rep.l2_rel, 0.0);
    Ok(())
}

#[test]
fn test_visual_embedding_injection_with_real_qwen3_0_6b_layer_v100() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let model_dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    assert!(
        model_dir.exists(),
        "expected local Qwen3-0.6B model at {}",
        model_dir.display()
    );

    let qwen_cfg = QwenConfig::from_json(model_dir.join("config.json"), 128)?;
    let lc: ModelConfig = qwen_cfg.layer;
    let llm_hidden = lc.hidden_size; // 1024

    // 1. Encode a 56x56 image (16 patches -> 2x2 merged = 4 visual tokens) projected to llm_hidden=1024
    let img = make_test_image(56, 56);
    let pre = preprocess_image(&img, &PreprocessConfig::qwen_vl(56, 56))?;
    let num_visual = pre.merged_grid_h * pre.merged_grid_w; // 4
    let v_cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 128,
        intermediate_size: 256,
        num_heads: 4,
        num_layers: 2,
        llm_hidden_size: llm_hidden,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::RmsNorm,
        mlp_kind: VisionMlpKind::SwiGlu,
        pos_embed: VisionPosEmbedKind::VisionRope2D {
            rope_theta: 10_000.0,
        },
    };
    let v_weights = VisionEncoderWeights::synthetic(v_cfg, pre.num_patches, 2026);
    let vision = GpuVisionEncoder::new(ctx.clone(), &v_weights)?;
    let (visual_emb, vis_ms) = vision.encode_image(&pre)?;
    assert_eq!(visual_emb.len(), num_visual * llm_hidden);

    // 2. Open real Qwen3-0.6B safetensors and splice visual embeddings with real text embeddings
    let mut sf = Safetensors::open(model_dir.join("model.safetensors"))?;
    let special = VisionSpecialTokens::qwen_vl_default();
    let token_ids = vec![
        151644, // <|im_start|>
        872,    // user
        special.vision_start_id,
        special.image_pad_id,
        special.image_pad_id,
        special.image_pad_id,
        special.image_pad_id,
        special.vision_end_id,
        151645, // <|im_end|>
    ];

    let spliced = splice_visual_embeddings(
        &token_ids,
        |tid| {
            sf.read_range("model.embed_tokens.weight", tid * llm_hidden, llm_hidden)
                .map_err(|e| VlmError::InvalidInput(format!("embed lookup failed: {e}")))
        },
        &visual_emb,
        &[(pre.grid_t, pre.merged_grid_h, pre.merged_grid_w)],
        llm_hidden,
        special,
    )?;
    assert_eq!(spliced.seq_len, token_ids.len());
    assert_eq!(spliced.llm_hidden, llm_hidden);
    assert_eq!(spliced.visual_positions, vec![3, 4, 5, 6]);
    // Verify spliced visual slice matches vision encoder output exactly
    for (k, &pos) in spliced.visual_positions.iter().enumerate() {
        let got = &spliced.embeddings[pos * llm_hidden..(pos + 1) * llm_hidden];
        let exp = &visual_emb[k * llm_hidden..(k + 1) * llm_hidden];
        assert_eq!(got, exp);
    }

    // Build M-RoPE 3D positions from spliced segments
    let mrope_pos = build_mrope_position_ids(&spliced.segments);
    assert_eq!(mrope_pos.len(), spliced.seq_len);

    // 3. Load real Qwen3-0.6B layer 0 onto V100 and run all multimodal tokens through it
    let (h, q, kv, inter) = (lc.hidden_size, lc.q_width(), lc.kv_width(), lc.intermediate_size);
    let mut qkv = sf.read_range("model.layers.0.self_attn.q_proj.weight", 0, q * h)?;
    qkv.extend(sf.read_range("model.layers.0.self_attn.k_proj.weight", 0, kv * h)?);
    qkv.extend(sf.read_range("model.layers.0.self_attn.v_proj.weight", 0, kv * h)?);
    let packed = PackedLayerWeights {
        qkv_bias: None,
        qkv_proj: quantize_q4s_qpn(&qkv, q + 2 * kv, h, 128)?,
        o_proj: quantize_q4s_qpn(
            &sf.read_range("model.layers.0.self_attn.o_proj.weight", 0, h * q)?,
            h,
            q,
            128,
        )?,
        gate_up: quantize_paired_gate_up(
            &sf.read_range("model.layers.0.mlp.gate_proj.weight", 0, inter * h)?,
            &sf.read_range("model.layers.0.mlp.up_proj.weight", 0, inter * h)?,
            inter,
            h,
            128,
        )?,
        q_norm: Some(sf.read_range("model.layers.0.self_attn.q_norm.weight", 0, lc.head_dim)?),
        k_norm: Some(sf.read_range("model.layers.0.self_attn.k_norm.weight", 0, lc.head_dim)?),
        down_proj: quantize_q4s_qpn(
            &sf.read_range("model.layers.0.mlp.down_proj.weight", 0, h * inter)?,
            h,
            inter,
            128,
        )?,
        input_ln: sf.read_range("model.layers.0.input_layernorm.weight", 0, h)?,
        post_attn_ln: sf.read_range("model.layers.0.post_attention_layernorm.weight", 0, h)?,
    };

    let engine = DecodeEngine::new(ctx)?;
    let mut layer0 = engine.layer(lc, &packed, 64)?;
    let mut last_norm = 0.0f64;
    for pos in 0..spliced.seq_len {
        let tok_emb = &spliced.embeddings[pos * llm_hidden..(pos + 1) * llm_hidden];
        let mut hidden = engine.hidden(tok_emb)?;
        forward_decode_layer(&mut layer0, &mut hidden, pos)?;
        let out = hidden.download()?;
        assert!(out.iter().all(|v| v.is_finite()), "non-finite at pos {pos}");
        last_norm = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        assert!(last_norm > 0.0);
    }

    println!(
        "[V100 E2E Qwen3-0.6B Layer0 + Visual Injection] seq_len={} (visual_tokens={}) | vision_ms={:.3} ms | final_hidden_l2={:.4}",
        spliced.seq_len, num_visual, vis_ms, last_norm
    );
    Ok(())
}
