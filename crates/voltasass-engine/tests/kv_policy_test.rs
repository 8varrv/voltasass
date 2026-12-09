use voltasass_engine::{
    kv_policy::{
        query_free_vram_bytes, query_vram_info_bytes, select_kv_format_for_budget,
        KvFormatSelection, KvGeometry, KvPrecision, DEFAULT_HEADROOM_BYTES, DEFAULT_PAGE_SIZE,
    },
    KvFormat,
};
use voltasass_runtime::CudaDriver;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

// Model geometries:
// - Qwen3-8B: 36 dense attention layers, 8 KV heads, head_dim = 128
const QWEN3_8B: KvGeometry = KvGeometry::new(36, 8, 128, DEFAULT_PAGE_SIZE);
// - Qwen3.8-27B (Hybrid qwen35): 16 full-attention KV layers (of 64), 4 KV heads, head_dim = 256
const QWEN38_27B_HYBRID: KvGeometry = KvGeometry::new(16, 4, 256, DEFAULT_PAGE_SIZE);
// - Qwen3.8-27B (Dense equivalent): 64 KV layers, 8 KV heads, head_dim = 128
const QWEN38_27B_DENSE: KvGeometry = KvGeometry::new(64, 8, 128, DEFAULT_PAGE_SIZE);
// - Qwen4-35B-A3B: 10 QSA full-attention KV layers (of 40), 2 KV heads, head_dim = 256
const QWEN4_35B_A3B: KvGeometry = KvGeometry::new(10, 2, 256, DEFAULT_PAGE_SIZE);

#[test]
fn per_head_and_page_aligned_byte_formulas() {
    assert_eq!(KvPrecision::Fp32.bytes_per_head(128), 512);
    assert_eq!(KvPrecision::Fp16.bytes_per_head(128), 256);
    assert_eq!(KvPrecision::Int8.bytes_per_head(128), 132);
    assert_eq!(KvPrecision::Q4.bytes_per_head(128), 68);

    // Qwen3-8B per-token bytes (2 * 36 * 8 * bytes_per_head)
    assert_eq!(KvPrecision::Fp32.bytes_per_token(QWEN3_8B), 2 * 36 * 8 * 512);
    assert_eq!(KvPrecision::Fp16.bytes_per_token(QWEN3_8B), 2 * 36 * 8 * 256);
    assert_eq!(KvPrecision::Int8.bytes_per_token(QWEN3_8B), 2 * 36 * 8 * 132);
    assert_eq!(KvPrecision::Q4.bytes_per_token(QWEN3_8B), 2 * 36 * 8 * 68);

    // Page alignment: 1 token allocates 1 full 128-token page for paged formats, 1 token for Fp32
    assert_eq!(
        KvPrecision::Fp32.estimate_kv_bytes(QWEN3_8B, 1, 1),
        KvPrecision::Fp32.bytes_per_token(QWEN3_8B)
    );
    assert_eq!(
        KvPrecision::Fp16.estimate_kv_bytes(QWEN3_8B, 1, 1),
        KvPrecision::Fp16.bytes_per_token(QWEN3_8B) * 128
    );
    assert_eq!(
        KvPrecision::Int8.estimate_kv_bytes(QWEN3_8B, 129, 1),
        KvPrecision::Int8.bytes_per_token(QWEN3_8B) * 256
    );
    assert_eq!(
        KvPrecision::Q4.estimate_kv_bytes(QWEN3_8B, 128, 2),
        KvPrecision::Q4.bytes_per_token(QWEN3_8B) * 128 * 2
    );
}

#[test]
fn qwen3_8b_transitions_fp16_to_int8_to_q4_to_clamp() {
    let headroom = DEFAULT_HEADROOM_BYTES; // 512 MiB

    // 24 GiB free (23.5 GiB budget) -> even 128K fits in FP16 (~18.0 GiB)
    for &ctx in &[4096, 16384, 32768, 65536, 131072] {
        let d = select_kv_format_for_budget(QWEN3_8B, ctx, 1, 24 * GIB, headroom, false);
        assert_eq!(d.selected_precision, KvPrecision::Fp16, "24G ctx={ctx}");
        assert_eq!(d.effective_format, KvFormat::Fp16);
        assert!(!d.recommended_q4);
        assert!(!d.clamped);
        assert_eq!(d.clamped_context_len, ctx);
    }

    // 12 GiB free (11.5 GiB budget):
    // - 64K FP16 = 9.0 GiB -> FP16
    // - 128K FP16 = 18.0 GiB (too big), Int8 = 9.28 GiB -> Int8
    let d64 = select_kv_format_for_budget(QWEN3_8B, 65536, 1, 12 * GIB, headroom, false);
    assert_eq!(d64.selected_precision, KvPrecision::Fp16);
    assert!(!d64.clamped);

    let d128 = select_kv_format_for_budget(QWEN3_8B, 131072, 1, 12 * GIB, headroom, false);
    assert_eq!(d128.selected_precision, KvPrecision::Int8);
    assert_eq!(d128.effective_format, KvFormat::Int8);
    assert!(!d128.recommended_q4);
    assert!(!d128.clamped);

    // 4 GiB free (3.5 GiB budget):
    // - 16K: FP16 = 2.25 GiB -> FP16
    // - 32K: FP16 = 4.50 GiB, Int8 = 2.32 GiB -> Int8
    // - 64K: Int8 = 4.64 GiB, Q4 = 2.39 GiB -> Q4 (recommended_q4=true, safe fallback to Int8)
    // - 128K: Q4 = 4.78 GiB > 3.5 GiB -> Q4 + context clamp
    let d4_16k = select_kv_format_for_budget(QWEN3_8B, 16384, 1, 4 * GIB, headroom, false);
    assert_eq!(d4_16k.selected_precision, KvPrecision::Fp16);
    assert!(!d4_16k.clamped);

    let d4_32k = select_kv_format_for_budget(QWEN3_8B, 32768, 1, 4 * GIB, headroom, false);
    assert_eq!(d4_32k.selected_precision, KvPrecision::Int8);
    assert_eq!(d4_32k.effective_format, KvFormat::Int8);
    assert!(!d4_32k.clamped);

    let d4_64k = select_kv_format_for_budget(QWEN3_8B, 65536, 1, 4 * GIB, headroom, false);
    assert_eq!(d4_64k.selected_precision, KvPrecision::Q4);
    assert_eq!(d4_64k.effective_format, KvFormat::Q4);
    assert!(d4_64k.recommended_q4);
    assert!(!d4_64k.clamped);
    assert_eq!(d4_64k.clamped_context_len, 65536);
    assert_eq!(d4_64k.effective_context_len, 65536);
    assert!(d4_64k.effective_context_len > d4_64k.max_ctx_int8);
    assert_eq!(d4_64k.effective_kv_bytes, d4_64k.estimated_kv_bytes);
    assert!(d4_64k.effective_kv_bytes <= d4_64k.budget_bytes);

    let d4_128k = select_kv_format_for_budget(QWEN3_8B, 131072, 1, 4 * GIB, headroom, false);
    assert_eq!(d4_128k.selected_precision, KvPrecision::Q4);
    assert_eq!(d4_128k.effective_format, KvFormat::Q4);
    assert!(d4_128k.recommended_q4);
    assert!(d4_128k.clamped);
    assert_eq!(d4_128k.clamped_context_len, d4_128k.max_ctx_q4);
    assert_eq!(d4_128k.effective_context_len, d4_128k.max_ctx_q4);
    assert!(d4_128k.clamped_context_len > 65536 && d4_128k.clamped_context_len < 131072);
    assert_eq!(d4_128k.clamped_context_len % DEFAULT_PAGE_SIZE, 0);
    assert!(d4_128k.estimated_kv_bytes <= d4_128k.budget_bytes);

    // 1.5 GiB free (1.0 GiB budget):
    // - 4K: FP16 = 576 MiB -> FP16
    // - 16K: FP16 = 2.25 GiB, Int8 = 1.16 GiB, Q4 = 612 MiB -> Q4
    // - 32K: Q4 = 1.20 GiB > 1.0 GiB -> Q4 + clamp
    let vram_1p5 = 1536 * MIB;
    let d15_4k = select_kv_format_for_budget(QWEN3_8B, 4096, 1, vram_1p5, headroom, false);
    assert_eq!(d15_4k.selected_precision, KvPrecision::Fp16);

    let d15_16k = select_kv_format_for_budget(QWEN3_8B, 16384, 1, vram_1p5, headroom, false);
    assert_eq!(d15_16k.selected_precision, KvPrecision::Q4);
    assert!(!d15_16k.clamped);

    let d15_32k = select_kv_format_for_budget(QWEN3_8B, 32768, 1, vram_1p5, headroom, false);
    assert_eq!(d15_32k.selected_precision, KvPrecision::Q4);
    assert!(d15_32k.clamped);
    assert!(d15_32k.clamped_context_len >= 16384 && d15_32k.clamped_context_len < 32768);
}

#[test]
fn qwen38_27b_and_qwen4_35b_a3b_sweeps_and_invariants() {
    let headroom = DEFAULT_HEADROOM_BYTES;
    let vram_tiers = [24 * GIB, 12 * GIB, 4 * GIB, 1536 * MIB];
    let ctx_tiers = [4096, 16384, 32768, 65536, 131072];

    for (name, geom, seqs) in [
        ("Qwen3-8B", QWEN3_8B, 1usize),
        ("Qwen3.8-27B-hybrid", QWEN38_27B_HYBRID, 1usize),
        ("Qwen3.8-27B-dense", QWEN38_27B_DENSE, 1usize),
        ("Qwen4-35B-A3B-1seq", QWEN4_35B_A3B, 1usize),
        ("Qwen4-35B-A3B-8seq", QWEN4_35B_A3B, 8usize),
    ] {
        for &vram in &vram_tiers {
            let mut prev_rank = 0u8;
            for &ctx in &ctx_tiers {
                let d = select_kv_format_for_budget(geom, ctx, seqs, vram, headroom, false);
                assert!(
                    d.max_ctx_fp32 <= d.max_ctx_fp16
                        && d.max_ctx_fp16 <= d.max_ctx_int8
                        && d.max_ctx_int8 <= d.max_ctx_q4,
                    "{name} vram={vram} ctx={ctx}: non-monotonic max_ctx {:?}",
                    (d.max_ctx_fp32, d.max_ctx_fp16, d.max_ctx_int8, d.max_ctx_q4)
                );
                assert!(
                    d.estimated_kv_bytes <= d.budget_bytes,
                    "{name} vram={vram} ctx={ctx}: estimated {} > budget {}",
                    d.estimated_kv_bytes,
                    d.budget_bytes
                );
                assert!(
                    d.effective_kv_bytes <= d.budget_bytes,
                    "{name} vram={vram} ctx={ctx}: effective {} > budget {}",
                    d.effective_kv_bytes,
                    d.budget_bytes
                );
                // Precision tier must only stay equal or downgrade as context length increases
                let rank = match (d.selected_precision, d.clamped) {
                    (KvPrecision::Fp32, false) => 0,
                    (KvPrecision::Fp16, false) => 1,
                    (KvPrecision::Int8, false) => 2,
                    (KvPrecision::Q4, false) => 3,
                    (KvPrecision::Q4, true) => 4,
                    _ => unreachable!(),
                };
                assert!(
                    rank >= prev_rank,
                    "{name} vram={vram} ctx={ctx}: unexpected precision upgrade ({prev_rank} -> {rank})"
                );
                prev_rank = rank;
                assert!(!d.format_summary().is_empty());
            }
        }
    }

    // Specific Qwen3.8-27B (dense 64L) at 12 GiB free:
    // 16K -> FP16 (4.0 GiB), 32K -> FP16 (8.0 GiB), 64K -> Int8 (8.25 GiB), 128K -> Q4 (8.5 GiB)
    assert_eq!(
        select_kv_format_for_budget(QWEN38_27B_DENSE, 32768, 1, 12 * GIB, headroom, false)
            .selected_precision,
        KvPrecision::Fp16
    );
    assert_eq!(
        select_kv_format_for_budget(QWEN38_27B_DENSE, 65536, 1, 12 * GIB, headroom, false)
            .selected_precision,
        KvPrecision::Int8
    );
    let d_27b_128k =
        select_kv_format_for_budget(QWEN38_27B_DENSE, 131072, 1, 12 * GIB, headroom, false);
    assert_eq!(d_27b_128k.selected_precision, KvPrecision::Q4);
    assert!(!d_27b_128k.clamped);

    // Qwen4-35B-A3B with 8 concurrent sequences at 4 GiB free (3.5 GiB budget):
    // 32K -> Int8 (2.06 GiB), 64K -> Q4 (2.13 GiB), 128K -> Q4 + clamp
    let q4_32k = select_kv_format_for_budget(QWEN4_35B_A3B, 32768, 8, 4 * GIB, headroom, false);
    assert_eq!(q4_32k.selected_precision, KvPrecision::Int8);
    let q4_64k = select_kv_format_for_budget(QWEN4_35B_A3B, 65536, 8, 4 * GIB, headroom, false);
    assert_eq!(q4_64k.selected_precision, KvPrecision::Q4);
    assert!(!q4_64k.clamped);
    let q4_128k = select_kv_format_for_budget(QWEN4_35B_A3B, 131072, 8, 4 * GIB, headroom, false);
    assert_eq!(q4_128k.selected_precision, KvPrecision::Q4);
    assert!(q4_128k.clamped);
}

#[test]
fn allow_fp32_headroom_exhaustion_and_selection_parsing() {
    let d_fp32 = select_kv_format_for_budget(
        QWEN3_8B,
        16384,
        1,
        12 * GIB,
        DEFAULT_HEADROOM_BYTES,
        true,
    );
    assert_eq!(d_fp32.selected_precision, KvPrecision::Fp32);
    assert_eq!(d_fp32.effective_format, KvFormat::Fp32);
    assert!(!d_fp32.clamped);

    // Exhausted budget (available <= headroom) clamps cleanly to 0 without underflow
    let d_zero = select_kv_format_for_budget(QWEN3_8B, 4096, 1, 256 * MIB, 512 * MIB, false);
    assert_eq!(d_zero.budget_bytes, 0);
    assert!(d_zero.clamped);
    assert_eq!(d_zero.clamped_context_len, 0);
    assert_eq!(d_zero.effective_context_len, 0);

    assert_eq!(KvFormatSelection::parse("auto"), Some(KvFormatSelection::Auto));
    assert_eq!(
        KvFormatSelection::parse("fp16"),
        Some(KvFormatSelection::Fixed(KvFormat::Fp16))
    );
    assert_eq!(
        KvFormatSelection::parse("int8"),
        Some(KvFormatSelection::Fixed(KvFormat::Int8))
    );
    assert_eq!(
        KvFormatSelection::parse("fp32"),
        Some(KvFormatSelection::Fixed(KvFormat::Fp32))
    );
    assert_eq!(
        KvFormatSelection::parse("q4"),
        Some(KvFormatSelection::Fixed(KvFormat::Q4))
    );
    assert_eq!(KvFormatSelection::Fixed(KvFormat::Q4).as_str(), "q4");
    assert_eq!(KvPrecision::from_kv_format(KvFormat::Q4), KvPrecision::Q4);
    assert_eq!(KvPrecision::Q4.to_effective_format(), (KvFormat::Q4, true));
    assert_eq!(KvFormatSelection::parse("bogus"), None);
}

#[test]
fn live_v100_query_free_vram_and_plan() {
    let driver = CudaDriver::load().expect("CUDA driver should load on V100 host");
    let dev = driver
        .find_sm70_device()
        .expect("SM70 Tesla V100 device should be present");
    let ctx = driver
        .retain_primary(dev.ordinal)
        .expect("retain primary CUDA context");

    let free = query_free_vram_bytes(&ctx).expect("cuMemGetInfo_v2 free VRAM query");
    let (free2, total) = query_vram_info_bytes(&ctx).expect("cuMemGetInfo_v2 info query");

    assert!(free > 0, "free VRAM must be positive");
    assert!(total >= 30 * GIB, "expected 32GB V100 total VRAM, got {total}");
    assert!(free <= total && free2 <= total);

    // Verify dynamic planning against live V100 free VRAM
    let decision = select_kv_format_for_budget(
        QWEN3_8B,
        32768,
        1,
        free,
        DEFAULT_HEADROOM_BYTES,
        false,
    );
    assert_eq!(decision.selected_precision, KvPrecision::Fp16);
    assert!(!decision.clamped);
    println!(
        "Live {} (ordinal {}): free={:.2} GiB / total={:.2} GiB -> {}",
        dev.name,
        dev.ordinal,
        free as f64 / GIB as f64,
        total as f64 / GIB as f64,
        decision.format_summary()
    );
}

#[test]
fn live_v100_decode_engine_paged_q4_matches_fp32() {
    use voltasass_engine::{
        fixture, forward_decode_layer, DecodeEngine, DecodeOptions, ModelConfig,
    };

    let driver = CudaDriver::load().expect("CUDA driver should load on V100 host");
    let dev = driver
        .find_sm70_device()
        .expect("SM70 Tesla V100 device should be present");
    let ctx = driver
        .retain_primary(dev.ordinal)
        .expect("retain primary CUDA context");
    let engine = DecodeEngine::new(ctx).expect("create DecodeEngine");

    let cfg = ModelConfig {
        hidden_size: 512,
        intermediate_size: 1024,
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 128,
        rms_eps: 1e-6,
        rope_theta: 1_000_000.0,
    };
    let weights = fixture::weights(cfg, 42);
    let capacity = 256; // 2 pages of 128 tokens

    let mut layer_fp32 = engine
        .layer_with_options(
            cfg,
            &weights,
            capacity,
            DecodeOptions {
                kv_format: KvFormat::Fp32,
                graph: false,
            },
        )
        .expect("build FP32 layer");
    let mut layer_q4 = engine
        .layer_with_options(
            cfg,
            &weights,
            capacity,
            DecodeOptions {
                kv_format: KvFormat::Q4,
                graph: false,
            },
        )
        .expect("build Q4 paged layer");

    let steps = 135; // crosses the 128-token page boundary (2 splits)
    let mut worst_l2_rel = 0.0f64;
    let mut last_l2_rel = 0.0f64;
    for pos in 0..steps {
        let input = fixture::signal(cfg.hidden_size, 1000 + pos as u64);
        let mut x_fp32 = engine.hidden(&input).expect("upload fp32 hidden");
        let mut x_q4 = engine.hidden(&input).expect("upload q4 hidden");

        forward_decode_layer(&mut layer_fp32, &mut x_fp32, pos).expect("fp32 decode");
        forward_decode_layer(&mut layer_q4, &mut x_q4, pos).expect("q4 decode");

        if pos == 0 || pos == 63 || pos == 127 || pos == 128 || pos == steps - 1 {
            let y_fp32: Vec<f64> = x_fp32
                .download()
                .expect("dl fp32")
                .into_iter()
                .map(f64::from)
                .collect();
            let y_q4: Vec<f64> = x_q4
                .download()
                .expect("dl q4")
                .into_iter()
                .map(f64::from)
                .collect();
            let rep = voltasass_verify::error_report(&y_fp32, &y_q4);
            println!("  pos={pos:3}: l2_rel={:.6e}, max_abs={:.6e}", rep.l2_rel, rep.max_abs);
            assert_eq!(rep.non_finite_count, 0, "non-finite at pos={pos}");
            worst_l2_rel = worst_l2_rel.max(rep.l2_rel);
            last_l2_rel = rep.l2_rel;
        }
    }
    println!(
        "Live V100 DecodeEngine KvFormat::Q4 vs FP32 (steps={steps}, 2 pages): worst_l2_rel={worst_l2_rel:.6e}, last_l2_rel={last_l2_rel:.6e}"
    );
    assert!(
        worst_l2_rel < 1.5e-1,
        "Q4 decode error too high: worst_l2_rel={worst_l2_rel:.6e}"
    );
}
