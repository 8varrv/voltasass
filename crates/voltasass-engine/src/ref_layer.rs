//! FP64 decoder with an independent, time-major CPU KV cache.
use crate::{ModelConfig, PackedLayerWeights};
use voltasass_pack::Vpack;
use voltasass_verify::{
    causal_gqa_attention_f64, gemm_f64_from_vpack, rmsnorm_f64, rope_f64, swiglu_f64,
    AttentionShape,
};

fn project(x: &[f64], w: &Vpack) -> Vec<f64> {
    // The public oracle accepts FP32 operands. Split x = high + remainder
    // and include the remainder dot in FP64 rather than rounding away the
    // low bits at each projection boundary.
    let hi: Vec<_> = x.iter().map(|&x| x as f32).collect();
    let lo: Vec<_> = x.iter().zip(&hi).map(|(x, h)| x - f64::from(*h)).collect();
    let mut out = gemm_f64_from_vpack(&hi, w, 1);
    for (r, y) in out.iter_mut().enumerate() {
        *y += lo
            .iter()
            .enumerate()
            .map(|(i, x)| x * w.weight_f64(r, i))
            .sum::<f64>();
    }
    out
}
fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
#[derive(Default)]
pub struct ReferenceCache {
    k: Vec<f64>,
    v: Vec<f64>,
}
pub fn forward_reference(
    c: ModelConfig,
    w: &PackedLayerWeights,
    cache: &mut ReferenceCache,
    x: &[f64],
    pos: usize,
) -> Vec<f64> {
    let norm = |x: &[f64], gamma: &[f32]| {
        rmsnorm_f64(
            x,
            &gamma.iter().map(|&g| f64::from(g)).collect::<Vec<_>>(),
            c.rms_eps.into(),
        )
    };
    let mut qkv = project(&norm(x, &w.input_ln), &w.qkv_proj);
    if let Some(b) = &w.qkv_bias {
        for (v, b) in qkv.iter_mut().zip(b) {
            *v += f64::from(*b);
        }
    }
    let (q, kv) = qkv.split_at(c.q_width());
    let (k, v) = kv.split_at(c.kv_width());
    let rotate = |x: &[f64], gamma: &Option<Vec<f32>>| {
        let normalized;
        let x = if let Some(g) = gamma {
            normalized = x
                .chunks_exact(c.head_dim)
                .flat_map(|head| norm(head, g))
                .collect::<Vec<_>>();
            &normalized[..]
        } else {
            x
        };
        rope_f64(x, pos, c.head_dim, c.rope_theta)
    };
    let q = rotate(q, &w.q_norm);
    assert_eq!(cache.k.len(), pos * c.kv_width());
    cache.k.extend(rotate(k, &w.k_norm));
    cache.v.extend(v);
    let attn = causal_gqa_attention_f64(
        &q,
        &cache.k,
        &cache.v,
        AttentionShape {
            queries: 1,
            keys: pos + 1,
            query_heads: c.num_q_heads,
            kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            query_start: pos,
        },
        None,
    );
    let h1 = add(x, &project(&attn.output, &w.o_proj));
    let n = norm(&h1, &w.post_attn_ln);
    let gu = project(&n, &w.gate_up);
    let (gate, up): (Vec<_>, Vec<_>) = gu.chunks_exact(2).map(|p| (p[0], p[1])).unzip();
    let mid = swiglu_f64(&gate, &up);
    add(&h1, &project(&mid, &w.down_proj))
}
