//! Reproducible synthetic weights/inputs; no model download is needed.
use crate::{ref_layer::*, *};
use voltasass_pack::{fp16::f64_to_f16, pack_q4s_qpn};
use voltasass_runtime::RuntimeError;
use voltasass_verify::{error_report, ErrorReport};

pub const SMALL: ModelConfig = ModelConfig {
    hidden_size: 512,
    intermediate_size: 1024,
    num_q_heads: 8,
    num_kv_heads: 2,
    head_dim: 64,
    rms_eps: 1e-6,
    rope_theta: 1_000_000.,
};
pub const QWEN: ModelConfig = ModelConfig {
    hidden_size: 4096,
    intermediate_size: 12288,
    num_q_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    ..SMALL
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16777216.
    }
}
pub fn signal(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| 2. * rng.unit() - 1.).collect()
}
pub fn weights(c: ModelConfig, seed: u64) -> PackedLayerWeights {
    c.validate().unwrap();
    let mut rng = Rng(seed);
    let mut matrix = |n: usize, k: usize| {
        let codes: Vec<_> = (0..n * k)
            .map(|_| {
                let v = (rng.next() >> 28) as u8;
                if v == 0 {
                    8
                } else {
                    v
                }
            })
            .collect();
        let sc = 1. / (4. * (k as f64).sqrt());
        let scales: Vec<_> = (0..n * k.div_ceil(128))
            .map(|_| f64_to_f16(sc * (0.75 + 0.5 * f64::from(rng.unit()))))
            .collect();
        pack_q4s_qpn(&codes, &scales, n, k, 128).unwrap()
    };
    let (h, i) = (c.hidden_size, c.intermediate_size);
    PackedLayerWeights {
        qkv_proj: matrix(c.q_width() + 2 * c.kv_width(), h),
        o_proj: matrix(h, c.q_width()),
        gate_up: {
            let inputs = |s| {
                signal(i * h, s)
                    .into_iter()
                    .map(|v| v / (h as f32).sqrt())
                    .collect::<Vec<_>>()
            };
            voltasass_pack::quantize_paired_gate_up(
                &inputs(seed + 10),
                &inputs(seed + 11),
                i,
                h,
                128,
            )
            .unwrap()
        },
        q_norm: None,
        qkv_bias: None,
        k_norm: None,
        down_proj: matrix(h, i),
        input_ln: (0..h).map(|_| 0.75 + 0.5 * rng.unit()).collect(),
        post_attn_ln: (0..h).map(|_| 0.75 + 0.5 * rng.unit()).collect(),
    }
}

/// Feed each side's own hidden output into its next step. Capacity four
/// exercises both shorter-prefix and full-cache attention addressing.
pub fn four_steps(engine: &DecodeEngine) -> Result<Vec<ErrorReport>, RuntimeError> {
    let c = SMALL;
    let w = weights(c, 71);
    let mut layer = engine.layer(c, &w, 4)?;
    let mut cache = ReferenceCache::default();
    let input = signal(c.hidden_size, 19);
    let mut x = engine.hidden(&input)?;
    let mut ref_x = input.into_iter().map(f64::from).collect::<Vec<_>>();
    let mut results = Vec::new();
    for pos in 0..4 {
        forward_decode_layer(&mut layer, &mut x, pos)?;
        ref_x = forward_reference(c, &w, &mut cache, &ref_x, pos);
        results.push(error_report(
            &ref_x,
            &x.download()?.into_iter().map(f64::from).collect::<Vec<_>>(),
        ));
    }
    Ok(results)
}
