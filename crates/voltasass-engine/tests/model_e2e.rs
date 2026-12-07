use std::collections::BTreeMap;
use voltasass_engine::{
    fixture::{signal, SMALL},
    ref_layer::{forward_reference, ReferenceCache},
    safetensors::{write_safetensors, TensorData},
    *,
};
use voltasass_pack::{quantize_q4s_qpn, Vpack};
use voltasass_runtime::CudaDriver;
use voltasass_verify::{error_report, rmsnorm_f64};

// Independent whole-matrix packing for the FP64 oracle. Only raw, unquantized
// source tensors ever go into the file read by the engine.
struct Source {
    tensors: BTreeMap<String, TensorData>,
    seed: u64,
}
impl Source {
    fn raw(&mut self, name: String, shape: Vec<usize>, factor: f32, bias: f32) -> Vec<f32> {
        self.seed += 1;
        let mut x = signal(shape.iter().product(), self.seed);
        for v in &mut x {
            *v = (*v) * factor + bias
        }
        self.tensors.insert(name, TensorData::f32(shape, &x));
        x
    }
    fn projection(&mut self, name: String, n: usize, k: usize) -> Vpack {
        quantize_q4s_qpn(
            &self.raw(name, vec![n, k], 1. / (k as f32).sqrt(), 0.),
            n,
            k,
            128,
        )
        .unwrap()
    }
    fn layer(&mut self, j: usize) -> PackedLayerWeights {
        let name = |s: &str| format!("model.layers.{j}.{s}.weight");
        let (h, i, kv) = (SMALL.hidden_size, SMALL.intermediate_size, SMALL.kv_width());
        let mut qkv = Vec::new();
        for (s, n) in [("q", h), ("k", kv), ("v", kv)] {
            qkv.extend(self.raw(
                name(&format!("self_attn.{s}_proj")),
                vec![n, h],
                1. / (h as f32).sqrt(),
                0.,
            ))
        }
        PackedLayerWeights {
            qkv_bias: Some(
                [("q", h), ("k", kv), ("v", kv)]
                    .into_iter()
                    .flat_map(|(s, n)| {
                        self.raw(
                            format!("model.layers.{j}.self_attn.{s}_proj.bias"),
                            vec![n],
                            0.3,
                            0.,
                        )
                    })
                    .collect(),
            ),
            qkv_proj: quantize_q4s_qpn(&qkv, h + 2 * kv, h, 128).unwrap(),
            o_proj: self.projection(name("self_attn.o_proj"), h, h),
            gate_up: voltasass_pack::quantize_paired_gate_up(
                &self.raw(
                    name("mlp.gate_proj"),
                    vec![i, h],
                    1. / (h as f32).sqrt(),
                    0.,
                ),
                &self.raw(name("mlp.up_proj"), vec![i, h], 1. / (h as f32).sqrt(), 0.),
                i,
                h,
                128,
            )
            .unwrap(),
            q_norm: None,
            k_norm: None,
            down_proj: self.projection(name("mlp.down_proj"), h, i),
            input_ln: self.raw(name("input_layernorm"), vec![h], 0.25, 1.),
            post_attn_ln: self.raw(name("post_attention_layernorm"), vec![h], 0.25, 1.),
        }
    }
}
#[test]
fn live_safetensors_eight_tokens() {
    let d = CudaDriver::load().unwrap();
    let dev = d.find_sm70_device().unwrap();
    let cfg = QwenConfig {
        model_type: model::ModelType::Qwen2,
        rope_scaling: None,
        sliding_window: None,
        eos_token_ids: vec![2],
        layer: SMALL,
        num_layers: 2,
        vocab_size: 256,
        max_seq_len: 8,
        tie_word_embeddings: false,
        num_nextn_predict_layers: 0,
    };
    let h = SMALL.hidden_size;
    let v = cfg.vocab_size;
    let mut src = Source {
        seed: 337,
        tensors: BTreeMap::new(),
    };
    let table = src.raw("model.embed_tokens.weight".into(), vec![v, h], 1., 0.);
    let gamma = src
        .raw("model.norm.weight".into(), vec![h], 0.25, 1.)
        .into_iter()
        .map(f64::from)
        .collect::<Vec<_>>();
    let head = src.projection("lm_head.weight".into(), v, h);
    let layers = [src.layer(0), src.layer(1)];
    let path =
        std::env::temp_dir().join(format!("voltasass-e2e-{}.safetensors", std::process::id()));
    write_safetensors(&path, &src.tensors).unwrap();
    drop(src);
    let mut model =
        load_model_from_safetensors(&path, cfg, d.retain_primary(dev.ordinal).unwrap()).unwrap();
    std::fs::remove_file(path).unwrap(); // Model no longer needs the source.
    let dir = std::env::temp_dir().join(format!("voltasass-cache-{}", std::process::id()));
    vpack_cache::save(&model, &dir, None, 8).unwrap();
    let ctx = d.retain_primary(dev.ordinal).unwrap();
    let mut cached = vpack_cache::load(&dir, 8, ctx.clone(), DecodeOptions::default()).unwrap();
    let prompt = [17, 31, 23, 57, 3];
    let a = model.prefill_logits(&prompt).unwrap();
    let b = cached.prefill_logits(&prompt).unwrap();
    assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(
        model.generate(&[17, 31, 23, 57, 3], 4).unwrap().0,
        cached.generate(&[17, 31, 23, 57, 3], 4).unwrap().0
    );
    std::fs::write(dir.join("norm.f32"), vec![0; 4 * h]).unwrap();
    assert!(vpack_cache::load(&dir, 8, ctx, DecodeOptions::default())
        .err()
        .unwrap()
        .to_string()
        .contains("SHA-256 mismatch"));
    std::fs::remove_dir_all(dir).unwrap();
    let mut caches = [ReferenceCache::default(), ReferenceCache::default()];
    let (mut token, mut oracle) = (17, 17);
    let mut fed = Vec::new();
    println!("{}: 2-layer safetensors decode", dev.name);
    for pos in 0..8 {
        fed.push(token as u32);
        let logits = model.forward_token(token, pos).unwrap();
        let restored = cached.forward_token(token, pos).unwrap();
        assert!(logits
            .iter()
            .zip(&restored)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let mut x = table[oracle * h..(oracle + 1) * h]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        for (w, c) in layers.iter().zip(&mut caches) {
            x = forward_reference(SMALL, w, c, &x, pos)
        }
        x = rmsnorm_f64(&x, &gamma, SMALL.rms_eps.into());
        let reference: Vec<f64> = (0..v)
            .map(|i| {
                x.iter()
                    .enumerate()
                    .map(|(k, x)| x * head.weight_f64(i, k))
                    .sum()
            })
            .collect();
        let r = error_report(
            &reference,
            &logits.iter().copied().map(f64::from).collect::<Vec<_>>(),
        );
        token = greedy_next_token(&logits).unwrap();
        oracle = (1..v).fold(0, |b, i| if reference[i] > reference[b] { i } else { b });
        println!(
            "step={pos} gpu={token} cpu={oracle} l2_rel={:.12e} non_finite={}",
            r.l2_rel, r.non_finite_count
        );
        assert_eq!(logits.len(), v);
        assert_eq!(r.non_finite_count, 0);
        assert!(r.l2_rel <= 5e-4);
        assert_eq!(token, oracle);
        if pos == 7 {
            let batch = cached.prefill_logits(&fed).unwrap();
            let metrics = error_report(
                &reference,
                &batch.into_iter().map(f64::from).collect::<Vec<_>>(),
            );
            println!("Biased D=64 batched prefill vs FP64: {metrics:?}");
            assert!(metrics.non_finite_count == 0 && metrics.l2_rel <= 5e-4);
        }
    }
}
#[test]
fn smallest_id_on_ties() {
    assert_eq!(greedy_next_token(&[f32::NAN, 1., 3., 3., -2.]), Some(2));
    assert_eq!(greedy_next_token(&[-0., 0.]), Some(0));
    assert_eq!(greedy_next_token(&[]), None);
}
