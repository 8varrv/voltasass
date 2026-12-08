use voltasass_engine::arch_ext;

use std::process::Command;
use std::sync::Mutex;

use arch_ext::{
    build_lora_down_f32_cubin, build_lora_up_add_f32_cubin, build_softcap_f32_cubin, softcap_f32,
    softcap_f64_ref, GpuLoraRunner, GpuSoftcapRunner, KvQuantMode, KvQuantQ4G64, LongRopeScaling,
    LoraAdapter, MlaConfig, MlaKvCache, MlaLayer, MultiLoraRegistry, YarnRopeScaling,
    KV_Q4_GROUP_SIZE,
};
use voltasass_runtime::{CudaContext, CudaDriver, CudaStream};
use voltasass_verify::error_report;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn init_v100() -> (CudaContext, CudaStream) {
    let driver = CudaDriver::load().expect("CUDA driver load failed");
    let dev = driver
        .find_sm70_device()
        .expect("No SM70 (Tesla V100) GPU detected");
    let ctx = driver
        .retain_primary(dev.ordinal)
        .expect("retain_primary failed");
    let stream = ctx.create_stream().expect("create_stream failed");
    (ctx, stream)
}

fn synthetic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn to_f64(xs: &[f32]) -> Vec<f64> {
    xs.iter().map(|&v| f64::from(v)).collect()
}

#[test]
fn test_cuobjdump_clean_all_kernels() {
    let kernels = [
        (
            build_lora_down_f32_cubin(),
            &["lora_down_f32", "FFMA", "SHFL", "LDG", "STG", "EXIT"][..],
        ),
        (
            build_lora_up_add_f32_cubin(),
            &["lora_up_add_f32", "FFMA", "LDG", "STG", "EXIT"][..],
        ),
        (
            build_softcap_f32_cubin(),
            &[
                "softcap_f32",
                "MUFU.EX2",
                "MUFU.RCP",
                "FMNMX",
                "FFMA",
                "EXIT",
            ][..],
        ),
    ];

    let tmp_dir = std::env::temp_dir();
    for ((manifest, cubin), expected_tokens) in kernels {
        let path = tmp_dir.join(format!(
            "voltasass_arch_ext_{}_{}.cubin",
            manifest.name,
            std::process::id()
        ));
        std::fs::write(&path, &cubin).expect("failed to write temp cubin");

        let output = Command::new("cuobjdump")
            .args(["-elf", "-sass", "-res-usage"])
            .arg(&path)
            .output()
            .expect("failed to invoke cuobjdump");
        let _ = std::fs::remove_file(&path);

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "cuobjdump failed for {}:\nstderr={}",
            manifest.name,
            stderr
        );
        assert!(
            stderr.trim().is_empty() && !stdout.contains("???") && !stdout.contains("INVALID"),
            "cuobjdump reported unknown/invalid SASS in {}:\n{}",
            manifest.name,
            stdout
        );
        for &tok in expected_tokens {
            assert!(
                stdout.contains(tok),
                "expected token '{}' missing in cuobjdump output for {}:\n{}",
                tok,
                manifest.name,
                stdout
            );
        }
        assert!(
            stdout.contains("sm_70") && stdout.contains("STACK:0") && stdout.contains("LOCAL:0"),
            "{stdout}"
        );
        let asm = &stdout;
        assert!(!asm.contains(" LDL") && !asm.contains(" STL"), "{asm}");
        // Each opcode line is followed by the high control word. Check the
        // emitted store and its drain before the following EXIT.
        let lines: Vec<_> = stdout.lines().collect();
        let hi = |line: &str| {
            u64::from_str_radix(
                line.split("0x")
                    .nth(1)
                    .unwrap()
                    .split_whitespace()
                    .next()
                    .unwrap(),
                16,
            )
            .unwrap()
        };
        let stores: Vec<_> = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.contains("STG.") && l.contains("/*"))
            .collect();
        assert_eq!(stores.len(), 1);
        let i = stores[0].0;
        let barrier = (hi(lines[i + 1]) >> 49) & 7;
        assert!(barrier < 6);
        assert_ne!((hi(lines[i + 3]) >> 52) & (1 << barrier), 0);
        let insn_count = stdout
            .lines()
            .filter(|l| l.trim_start().starts_with("/*") && l.contains(";"))
            .count();
        println!(
            "[cuobjdump] {} ({} bytes): CLEAN ({} SASS instructions)",
            manifest.name,
            cubin.len(),
            insn_count
        );
    }
}

#[test]
fn test_v100_multi_lora_accuracy_and_latency() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();

    let rank = 16usize;
    let in_dim = 4096usize;
    let out_dim = 4096usize;

    let adapter_a = LoraAdapter::new(
        "adapter_code",
        rank,
        in_dim,
        out_dim,
        32.0,
        synthetic_vec(rank * in_dim, 0x101, 0.05),
        synthetic_vec(out_dim * rank, 0x102, 0.05),
    )
    .expect("valid adapter_a");

    let adapter_b = LoraAdapter::new(
        "adapter_math",
        rank,
        in_dim,
        out_dim,
        16.0,
        synthetic_vec(rank * in_dim, 0x201, 0.05),
        synthetic_vec(out_dim * rank, 0x202, 0.05),
    )
    .expect("valid adapter_b");

    let mut registry = MultiLoraRegistry::new();
    assert!(registry.is_empty());
    registry.register(adapter_a.clone());
    registry.register(adapter_b.clone());
    assert_eq!(registry.len(), 2);

    let x = synthetic_vec(in_dim, 0x303, 0.5);
    let y_base = synthetic_vec(out_dim, 0x404, 0.5);

    let mut runner = GpuLoraRunner::new(ctx).expect("GpuLoraRunner init failed");
    runner
        .upload_adapter(&adapter_a)
        .expect("upload adapter_a failed");
    runner
        .upload_adapter(&adapter_b)
        .expect("upload adapter_b failed");

    let mut outputs = Vec::new();
    for id in ["adapter_code", "adapter_math"] {
        registry.activate(id).expect("registry activate");
        runner.activate(id).expect("gpu activate");

        let ref_f64 = registry
            .apply_active_cpu_f64(&x, &y_base)
            .expect("cpu f64 ref");
        let (gpu_f32, avg_us) = runner
            .run_and_benchmark(&stream, &x, &y_base, 20, 200)
            .expect("gpu lora run");

        let rep = error_report(&ref_f64, &to_f64(&gpu_f32));
        println!(
            "[V100 Multi-LoRA id={} r={} in={} out={}] l2_rel={:.6e}, max_abs={:.6e}, non_finite={}, avg_latency={:.2} us",
            id, rank, in_dim, out_dim, rep.l2_rel, rep.max_abs, rep.non_finite_count, avg_us
        );
        assert_eq!(rep.non_finite_count, 0, "non-finite output for {id}");
        assert!(
            rep.l2_rel <= 5e-4,
            "LoRA {id} l2_rel too high: {:.6e}",
            rep.l2_rel
        );
        outputs.push(gpu_f32);
    }

    // Confirm hot-swapping actually changed output
    let diff = error_report(&to_f64(&outputs[0]), &to_f64(&outputs[1]));
    assert!(
        diff.l2_rel > 1e-2,
        "hot-swapped adapters produced unexpectedly close outputs: {:.6e}",
        diff.l2_rel
    );

    assert!(registry.unregister("adapter_code").is_some());
    assert_eq!(registry.len(), 1);
}

#[test]
fn test_v100_softcap_accuracy_and_latency() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();
    let runner = GpuSoftcapRunner::new(ctx).expect("GpuSoftcapRunner init failed");

    let n = 65_536usize;
    let mut input = synthetic_vec(n, 0x505, 80.0);
    // Inject boundary & extreme values to verify zero-NaN saturation
    input[0] = 0.0;
    input[1] = 1e4;
    input[2] = -1e4;
    input[3] = 30.0;
    input[4] = -30.0;
    input[5] = 1e-5;
    input[6] = -1e-5;

    for cap in [30.0f32, 50.0f32] {
        let ref_f64 = softcap_f64_ref(&input, cap);
        let ref_f32 = softcap_f32(&input, cap);
        let (gpu_f32, avg_us) = runner
            .run_and_benchmark(&stream, &input, cap, 20, 200)
            .expect("gpu softcap run");

        let rep_gpu = error_report(&ref_f64, &to_f64(&gpu_f32));
        let rep_cpu = error_report(&ref_f64, &to_f64(&ref_f32));
        println!(
            "[V100 Softcap n={} cap={:.1}] GPU vs FP64: l2_rel={:.6e}, max_abs={:.6e}, non_finite={}, avg_latency={:.2} us (CPU f32 l2_rel={:.6e})",
            n, cap, rep_gpu.l2_rel, rep_gpu.max_abs, rep_gpu.non_finite_count, avg_us, rep_cpu.l2_rel
        );
        assert_eq!(rep_gpu.non_finite_count, 0);
        assert!(
            rep_gpu.l2_rel <= 5e-4,
            "softcap cap={cap} l2_rel too high: {:.6e}",
            rep_gpu.l2_rel
        );
        assert_eq!(gpu_f32[0], 0.0, "softcap(0) must be 0");
        assert!(
            (gpu_f32[1] - cap).abs() < 1e-4,
            "softcap(+1e4) must saturate to +cap"
        );
        assert!(
            (gpu_f32[2] + cap).abs() < 1e-4,
            "softcap(-1e4) must saturate to -cap"
        );
    }
}

#[test]
fn test_mla_standard_vs_absorbed_and_compression() {
    let cfg = MlaConfig {
        d_model: 192,
        num_heads: 6,
        q_lora_rank: 64,
        kv_lora_rank: 48,
        qk_nope_head_dim: 24,
        qk_rope_head_dim: 16,
        v_head_dim: 24,
        rope_theta: 10000.0,
    };
    let layer = MlaLayer::new_synthetic(cfg.clone(), 0xD335_E303);
    let mut cache = MlaKvCache::new();
    assert!(cache.is_empty());

    let seq_len = 16usize;
    for pos in 0..seq_len {
        let tok = synthetic_vec(cfg.d_model, 0x900 + pos as u64, 0.5);
        layer.append_kv(&tok, pos, &mut cache).unwrap();
    }
    assert_eq!(cache.len(), seq_len);
    let mut decoder = arch_ext::MlaDecoder::new(layer.clone()).unwrap();
    let sample = synthetic_vec(cfg.d_model, 7, 0.5);
    let first = decoder.decode(&sample).unwrap();
    assert!(decoder.decode(&[]).is_err());
    assert_eq!(decoder.len(), 1);
    decoder.truncate(0);
    assert_eq!(decoder.decode(&sample).unwrap(), first);
    let mut corrupt = layer.clone();
    corrupt.w_o.pop();
    assert!(arch_ext::MlaDecoder::new(corrupt).is_err());

    let q_tok = synthetic_vec(cfg.d_model, 0x9FF, 0.5);
    let out_std = layer.forward_standard(&q_tok, seq_len - 1, &cache);
    let out_abs = layer.forward_absorbed(&q_tok, seq_len - 1, &cache);

    let rep = error_report(&to_f64(&out_std), &to_f64(&out_abs));
    println!(
        "[MLA Standard vs Absorbed] l2_rel={:.6e}, max_abs={:.6e}, non_finite={}, ratio_vs_mha={:.2}x, ratio_vs_gqa2={:.2}x",
        rep.l2_rel,
        rep.max_abs,
        rep.non_finite_count,
        cfg.kv_compression_ratio_vs_mha(),
        cfg.kv_compression_ratio_vs_gqa(2),
    );
    assert_eq!(rep.non_finite_count, 0);
    assert!(
        rep.l2_rel <= 1e-4,
        "MLA standard vs absorbed mismatch: l2_rel={:.6e}",
        rep.l2_rel
    );
    assert!(cfg.kv_compression_ratio_vs_mha() > 5.0);

    // DeepSeek-V3 production dimensions KV cache compression verification
    let dsv3 = MlaConfig {
        d_model: 7168,
        num_heads: 128,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        rope_theta: 10000.0,
    };
    let ratio_mha = dsv3.kv_compression_ratio_vs_mha();
    let ratio_gqa8 = dsv3.kv_compression_ratio_vs_gqa(8);
    println!(
        "[MLA DeepSeek-V3 spec] kv_elems/tok={} vs MHA={} ({:.2}x compression), vs GQA-8={} ({:.2}x compression)",
        dsv3.mla_kv_elements_per_token(),
        dsv3.mha_kv_elements_per_token(),
        ratio_mha,
        dsv3.gqa_kv_elements_per_token(8),
        ratio_gqa8,
    );
    assert!(ratio_mha > 70.0, "DeepSeek-V3 MLA should exceed 70x vs MHA");
    assert!(
        ratio_gqa8 > 4.0,
        "DeepSeek-V3 MLA should exceed 4x vs GQA-8"
    );
}

#[test]
fn test_yarn_and_longrope_scaling() {
    let yarn = YarnRopeScaling {
        head_dim: 128,
        rope_theta: 10000.0,
        factor: 4.0,
        original_max_pos: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: None,
    };
    let freqs = yarn.inv_freqs();
    assert_eq!(freqs.len(), 64);
    // High-frequency dim 0 should remain unscaled (~1.0), low-frequency dim 63 scaled by 1/factor
    assert!((freqs[0] - 1.0).abs() < 1e-6);
    let base_last = 10000.0f64.powf(-126.0 / 128.0) as f32;
    assert!((freqs[63] - base_last / 4.0).abs() / (base_last / 4.0) < 1e-5);

    let mscale = yarn.mscale();
    let expected_mscale = 0.1 * 4.0f32.ln() + 1.0;
    assert!((mscale - expected_mscale).abs() < 1e-6);

    let (cos, sin) = yarn.cos_sin_table(16).unwrap();
    assert_eq!(cos.len(), 16 * 64);
    assert_eq!(sin.len(), 16 * 64);
    for (&c, &s) in cos.iter().zip(sin.iter()) {
        let norm2 = c * c + s * s;
        assert!(
            (norm2 - mscale * mscale).abs() < 1e-4,
            "YaRN cos^2+sin^2={norm2} != mscale^2={}",
            mscale * mscale
        );
    }

    let yarn_custom = YarnRopeScaling {
        attention_factor: Some(1.25),
        ..yarn.clone()
    };
    assert!((yarn_custom.mscale() - 1.25).abs() < 1e-6);

    // LongRoPE short_factor vs long_factor switching
    let half = 64usize;
    let short_factor: Vec<f32> = (0..half).map(|i| 1.0 + 0.02 * (i as f32)).collect();
    let long_factor: Vec<f32> = (0..half).map(|i| 1.0 + 0.8 * (i as f32)).collect();
    let longrope = LongRopeScaling {
        head_dim: 128,
        rope_theta: 10000.0,
        original_max_pos: 4096,
        max_pos: 131_072,
        short_factor,
        long_factor,
    };
    let mut invalid = longrope.clone();
    invalid.short_factor[0] = f32::from_bits(1);
    assert!(invalid.cos_sin_table(1).is_err());
    let invalid = YarnRopeScaling {
        factor: f32::from_bits(1),
        original_max_pos: 1,
        ..yarn.clone()
    };
    assert!(invalid.cos_sin_table(1).is_err());
    let f_short = longrope.inv_freqs(2048);
    let f_long = longrope.inv_freqs(8192);
    assert!(
        f_long[32] < f_short[32],
        "long_factor should reduce freq more than short_factor"
    );

    let sf = longrope.scaling_factor();
    assert!(sf > 1.0 && sf < 1.5);
    let (lr_cos, lr_sin) = longrope.cos_sin_table(16).unwrap();
    assert_eq!(lr_cos.len(), 16 * half);
    for (&c, &s) in lr_cos.iter().zip(lr_sin.iter()) {
        assert!((c * c + s * s - sf * sf).abs() < 1e-4);
    }

    println!(
        "[YaRN & LongRoPE] YaRN mscale={:.4}, f0={:.4}, f63={:.6e} | LongRoPE sf={:.4}, f32_short={:.6e}, f32_long={:.6e}",
        mscale, freqs[0], freqs[63], sf, f_short[32], f_long[32]
    );
}

#[test]
fn test_kv_quant_q4_g64_compression_and_attention_accuracy() {
    assert_eq!(KV_Q4_GROUP_SIZE, 64);
    let seq_len = 1024usize;
    let head_dim = 128usize;

    let q = synthetic_vec(head_dim, 0xA01, 1.0);
    // Include realistic asymmetric channel bias in K/V to test both Q4_0-G64 and KIVI-G64
    let k: Vec<f32> = synthetic_vec(seq_len * head_dim, 0xA02, 0.8)
        .into_iter()
        .map(|v| v + 0.35)
        .collect();
    let v: Vec<f32> = synthetic_vec(seq_len * head_dim, 0xA03, 0.8)
        .into_iter()
        .map(|v| v - 0.25)
        .collect();

    let attn_ref = KvQuantQ4G64::attention_ref_f64(&q, &k, &v, seq_len, head_dim);

    let mut asym_err = 0.0f64;
    let mut sym_err = 0.0f64;
    for mode in [KvQuantMode::Symmetric, KvQuantMode::Asymmetric] {
        let k_q = KvQuantQ4G64::try_quantize(&k, mode).unwrap();
        let v_q = KvQuantQ4G64::quantize(&v, mode);

        let ratio_fp32 = k_q.compression_ratio_vs_fp32();
        let ratio_fp16 = k_q.compression_ratio_vs_fp16();
        let k_deq_rep = error_report(&to_f64(&k), &to_f64(&k_q.dequantize().unwrap()));
        let attn_q = KvQuantQ4G64::attention(&q, &k_q, &v_q).unwrap();
        let oracle = KvQuantQ4G64::attention_quant_f64(&q, &k_q, &v_q, seq_len, head_dim).unwrap();
        assert!(oracle
            .iter()
            .zip(&attn_q)
            .all(|(a, b)| (a - b).abs() < 1e-12));
        let attn_rep = error_report(&attn_ref, &attn_q);

        println!(
            "[KvQuantQ4G64 {:?} S={} D={}] bytes={} (vs FP32={:.2}x, vs FP16={:.2}x), K_deq l2_rel={:.4e}, Attn l2_rel={:.4e}, non_finite={}",
            mode,
            seq_len,
            head_dim,
            k_q.storage_bytes(),
            ratio_fp32,
            ratio_fp16,
            k_deq_rep.l2_rel,
            attn_rep.l2_rel,
            attn_rep.non_finite_count,
        );

        assert_eq!(attn_rep.non_finite_count, 0);
        match mode {
            KvQuantMode::Symmetric => {
                assert!(ratio_fp32 > 7.5 && ratio_fp32 < 7.6);
                assert!(ratio_fp16 > 3.7 && ratio_fp16 < 3.8);
                sym_err = attn_rep.l2_rel;
            }
            KvQuantMode::Asymmetric => {
                assert!(ratio_fp32 > 7.1 && ratio_fp32 < 7.2);
                assert!(ratio_fp16 > 3.5 && ratio_fp16 < 3.6);
                asym_err = attn_rep.l2_rel;
            }
        }
        assert!(
            attn_rep.l2_rel < 0.05,
            "4-bit KV attention l2_rel unexpectedly large: {:.4e}",
            attn_rep.l2_rel
        );
    }

    assert!(
        asym_err <= sym_err,
        "Asymmetric KIVI-G64 ({:.4e}) should match or outperform Symmetric Q4_0-G64 ({:.4e}) on biased KV",
        asym_err,
        sym_err
    );
}

#[test]
fn q4_partial_groups_and_invalid_metadata() {
    for mode in [KvQuantMode::Symmetric, KvQuantMode::Asymmetric] {
        for n in [0, 1, 63, 64, 65] {
            let packed = KvQuantQ4G64::try_quantize(&vec![2.; n], mode).unwrap();
            let decoded = packed.dequantize().unwrap();
            assert_eq!(decoded.len(), n);
            assert!(decoded.iter().all(|x| (x - 2.).abs() < 0.002));
        }
        assert!(KvQuantQ4G64::try_quantize(&[f32::INFINITY], mode).is_err());
        assert!(KvQuantQ4G64::try_quantize(&[f32::MAX], mode).is_err());
        let mut packed = KvQuantQ4G64::quantize(&[0.; 65], mode);
        packed.packed.pop();
        assert!(packed.dequantize().is_err());
        packed.packed.push(0);
        packed.scales_f16.pop();
        assert!(packed.dequantize().is_err());
        packed.scales_f16.push(0);
        if mode == KvQuantMode::Asymmetric {
            packed.zeros_f16.pop();
        } else {
            packed.zeros_f16.push(0);
        }
        assert!(packed.dequantize().is_err());
    }
}

#[test]
fn architecture_options_from_checkpoint() {
    use voltasass_engine::{model::ExtendedRope, QwenConfig};
    let path = std::env::temp_dir().join(format!("arch_ext_config_{}.json", std::process::id()));
    let load = |extra: &str| {
        let json = format!(
            r#"{{"model_type":"qwen3","hidden_size":128,"num_attention_heads":1,"num_key_value_heads":1,"intermediate_size":256,"rms_norm_eps":0.00001,"num_hidden_layers":1,"vocab_size":16,"max_position_embeddings":256,"rotary_dim":4,{extra}}}"#
        );
        std::fs::write(&path, json).unwrap();
        QwenConfig::from_json_with_architecture(&path, 128)
    };
    let (_, _, base) = load(r#""rope_scaling":null"#).unwrap();
    assert!(base.rope.is_none() && base.final_logit_softcap.is_none());
    let (_, width, arch) = load(r#""final_logit_softcapping":30,"rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":64}"#).unwrap();
    assert_eq!(arch.final_logit_softcap, Some(30.));
    assert!(
        matches!(arch.rope, Some(ExtendedRope::Yarn(y)) if y.head_dim == width && y.factor == 2.)
    );
    let (_, _, arch) = load(r#""original_max_position_embeddings":64,"rope_scaling":{"type":"longrope","short_factor":[1,1],"long_factor":[2,3]}"#).unwrap();
    assert!(
        matches!(arch.rope, Some(ExtendedRope::LongRope { scaling: l, attention_factor: None }) if l.inv_freqs(64)[0] == 1. && l.inv_freqs(65)[0] == 0.5)
    );
    assert!(load(r#""final_logit_softcap":0"#).is_err());
    assert!(load(r#""original_max_position_embeddings":64,"rope_scaling":{"type":"longrope","short_factor":[1],"long_factor":[1,1]}"#).is_err());
    for extra in [
        r#""final_logit_softcap":30"#,
        r#""rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":64}"#,
        r#""original_max_position_embeddings":64,"rope_scaling":{"type":"longrope","short_factor":[1,1],"long_factor":[2,3]}"#,
    ] {
        load(extra).unwrap();
        let err = QwenConfig::from_json_with_rotary_dim(&path, 128).unwrap_err();
        assert!(err.to_string().contains("from_json_with_architecture"));
    }
    load(r#""rope_scaling":null"#).unwrap();
    assert_eq!(
        QwenConfig::from_json_with_rotary_dim(&path, 128).unwrap().1,
        4
    );
    let max_cap = 1.0 / f32::MIN_POSITIVE;
    assert!(load(&format!(r#""final_logit_softcap":{max_cap}"#)).is_ok());
    assert!(load(&format!(r#""final_logit_softcap":{}"#, max_cap.next_up())).is_err());
    for (short, long) in [("1e-45", "1"), ("1", "1e-45")] {
        assert!(load(&format!(r#""original_max_position_embeddings":64,"rope_scaling":{{"type":"longrope","short_factor":[{short},1],"long_factor":[{long},1]}}"#)).is_err());
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn adapter_switch_and_detach_are_atomic() {
    let mut registry = MultiLoraRegistry::new();
    let make =
        |name, alpha| LoraAdapter::new(name, 1, 2, 1, alpha, vec![2., 1.], vec![3.]).unwrap();
    registry.register(make("a", 1.));
    registry.register(make("b", 2.));
    registry.activate("a").unwrap();
    assert!(registry.activate("missing").is_err());
    assert_eq!(
        registry.apply_active_cpu_f64(&[1., 2.], &[1.]).unwrap(),
        [13.]
    );
    registry.activate("b").unwrap();
    assert_eq!(
        registry.apply_active_cpu_f64(&[1., 2.], &[1.]).unwrap(),
        [25.]
    );
    registry.unregister("b").unwrap();
    assert!(registry.active().is_none());
    assert!(LoraAdapter::new("overflow", usize::MAX, 2, 1, 1., vec![], vec![]).is_err());
}

#[test]
fn mla_latent_norm_matches_two_token_reference_and_rolls_back_overflow() {
    let cfg = MlaConfig {
        d_model: 1,
        num_heads: 1,
        q_lora_rank: 1,
        kv_lora_rank: 1,
        qk_nope_head_dim: 1,
        qk_rope_head_dim: 2,
        v_head_dim: 1,
        rope_theta: 10000.,
    };
    let mut layer = MlaLayer::new_synthetic(cfg, 0);
    layer.w_dq = vec![1.];
    layer.w_dkv = vec![1.];
    layer.w_uq = vec![1.];
    layer.w_qr = vec![0., 0.];
    layer.w_kr = vec![0., 0.];
    layer.w_uk = vec![1.];
    layer.w_uv = vec![1.];
    layer.w_o = vec![1.];
    layer.latent_norm = Some(arch_ext::MlaLatentNorm {
        query: vec![2.],
        kv: vec![3.],
        epsilon: 1.,
    });
    let mut cache = MlaKvCache::new();
    let mut decoder = arch_ext::MlaDecoder::new(layer.clone()).unwrap();
    let k0 = 3.0 / 2.0f64.sqrt();
    let k1 = -6.0 / 5.0f64.sqrt();
    let q1 = -4.0 / 5.0f64.sqrt();
    let p0 = 1.0 / (1.0 + ((k1 - k0) * q1 / 3.0f64.sqrt()).exp());
    let expected = (p0 * k0 + (1.0 - p0) * k1) as f32;
    layer.append_kv(&[1.], 0, &mut cache).unwrap();
    layer.append_kv(&[-2.], 1, &mut cache).unwrap();
    assert!((cache.c_kv[1][0] - k1 as f32).abs() < 1e-6);
    assert!((layer.forward_standard(&[-2.], 1, &cache)[0] - expected).abs() < 1e-6);
    decoder.decode(&[1.]).unwrap();
    assert!((decoder.decode(&[-2.]).unwrap()[0] - expected).abs() < 1e-6);

    for projection in 0..3 {
        let mut invalid = layer.clone();
        match projection {
            0 => invalid.w_dkv[0] = f32::MAX,
            1 => invalid.w_kr[0] = f32::MAX,
            _ => invalid.w_o[0] = f32::MAX,
        }
        let mut decoder = arch_ext::MlaDecoder::new(invalid).unwrap();
        decoder.decode(&[0.]).unwrap();
        assert!(decoder.decode(&[2.]).is_err());
        assert_eq!(decoder.len(), 1);
        assert_eq!(decoder.decode(&[0.]).unwrap(), [0.]);
    }
    layer.latent_norm.as_mut().unwrap().query.clear();
    assert!(arch_ext::MlaDecoder::new(layer).is_err());
}

#[test]
fn lora_validates_weights_and_zero_scale_preserves_base() {
    let make = |a, b| LoraAdapter::new("test", 1, 1, 1, -0., vec![a], vec![b]);
    assert!(make(f32::INFINITY, 1.).is_err());
    assert!(make(1., f32::NAN).is_err());
    let adapter = make(f32::MAX, f32::MAX).unwrap();
    let out = adapter.apply_cpu_f64(&[f32::MAX], &[-0.]).unwrap();
    assert_eq!(out[0].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn test_v100_standalone_launches_reject_capture() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, stream) = init_v100();
    let mut lora = GpuLoraRunner::new(ctx.clone()).unwrap();
    let mut adapter = LoraAdapter::new("a", 1, 1, 1, 0., vec![f32::MAX], vec![1.]).unwrap();
    lora.upload_adapter(&adapter).unwrap();
    lora.activate("a").unwrap();
    adapter.a[0] = f32::NAN;
    assert!(lora.upload_adapter(&adapter).is_err());
    let (base, _) = lora
        .run_and_benchmark(&stream, &[f32::MAX], &[1.], 0, 1)
        .unwrap();
    assert_eq!(base, [1.]);
    let softcap = GpuSoftcapRunner::new(ctx.clone()).unwrap();
    let mut engine = voltasass_engine::layer::DecodeEngine::new(ctx.clone()).unwrap();
    let buffer = ctx.alloc(4).unwrap();
    let too_large = (1.0 / f32::MIN_POSITIVE).next_up();
    assert!(softcap
        .launch(&stream, &buffer, &buffer, 1, too_large)
        .is_err());
    assert!(engine.set_final_logit_softcap(Some(too_large)).is_err());
    engine.set_final_logit_softcap(Some(30.)).unwrap();
    stream.begin_capture().unwrap();
    assert!(lora.launch_active(&stream, &buffer, &buffer).is_err());
    assert!(softcap.launch(&stream, &buffer, &buffer, 1, 30.).is_err());
    stream.end_capture().unwrap();
    engine.stream().begin_capture().unwrap();
    assert!(engine.apply_final_logit_softcap(&buffer).is_err());
    engine.stream().end_capture().unwrap();
}
