//! Contiguous row-major CPU references. Shape mismatches are caller errors.
use voltasass_pack::{
    fp16::{f16_to_f64, f32_to_f16},
    Vpack,
};

fn size(dims: &[usize]) -> usize {
    dims.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .expect("shape overflow")
}
fn gemm(a: &[f32], m: usize, n: usize, k: usize, w: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    assert_eq!(a.len(), size(&[m, k]));
    let mut c = vec![0.; size(&[m, n])];
    for r in 0..m {
        for col in 0..n {
            c[r * n + col] = (0..k).map(|i| f64::from(a[r * k + i]) * w(col, i)).sum();
        }
    }
    c
}
pub fn gemm_f64_from_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    assert_eq!(w.len(), size(&[n, k]));
    gemm(a, m, n, k, |r, i| f64::from(w[r * k + i]))
}
pub fn gemm_f64_from_vpack(a: &[f32], vpack: &Vpack, m: usize) -> Vec<f64> {
    let [n, k] = vpack.manifest().logical_shape;
    gemm(a, m, n, k, |r, i| vpack.weight_f64(r, i))
}

/// Normalize one row, including epsilon inside the square root.
pub fn rmsnorm_f64(x: &[f64], gamma: &[f64], eps: f64) -> Vec<f64> {
    rmsnorm_f64_with_scaling(x, gamma, eps, true)
}
pub fn rmsnorm_f64_with_scaling(x: &[f64], gamma: &[f64], eps: f64, max_abs: bool) -> Vec<f64> {
    assert!(!x.is_empty() && x.len() == gamma.len() && eps >= 0. && eps.is_finite());
    let scale = if max_abs {
        x.iter().fold(eps.sqrt(), |s, v| s.max(v.abs()))
    } else {
        1.
    };
    let denom = ((x.iter().map(|v| (v / scale).powi(2)).sum::<f64>() / x.len() as f64)
        + (eps.sqrt() / scale).powi(2))
    .sqrt();
    x.iter()
        .zip(gamma)
        .map(|(v, g)| (v / scale) / denom * g)
        .collect()
}
/// Qwen split-half RoPE. Each contiguous head is at the same absolute position.
pub fn rope_f64(x: &[f64], pos: usize, head_dim: usize, theta: f64) -> Vec<f64> {
    assert!(
        head_dim > 0
            && head_dim.is_multiple_of(2)
            && x.len().is_multiple_of(head_dim)
            && theta.is_finite()
            && theta > 0.
    );
    let mut out = x.to_vec();
    let half = head_dim / 2;
    for head in out.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let angle = pos as f64 * theta.powf(-(i as f64) / half as f64);
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
    out
}
pub(crate) fn sigmoid(g: f64) -> f64 {
    if g >= 0. {
        1. / (1. + (-g).exp())
    } else {
        let e = g.exp();
        e / (1. + e)
    }
}
pub(crate) fn silu(g: f64) -> f64 {
    if g >= 0. {
        g / (1. + (-g).exp())
    } else {
        let e = g.exp();
        g * e / (1. + e)
    }
}
pub fn swiglu_f64(gate: &[f64], up: &[f64]) -> Vec<f64> {
    assert_eq!(gate.len(), up.len());
    gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
}
/// FP32 projection outputs rounded to FP16 in registers, as if stored and
/// reloaded, before the FP64 SiLU/multiply reference.
pub fn swiglu_fused_fp16(gate: &[f32], up: &[f32]) -> Vec<f64> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| silu(f16_to_f64(f32_to_f16(g))) * f16_to_f64(f32_to_f16(u)))
        .collect()
}
pub fn swiglu_unfused_fp16(gate: &[f32], up: &[f32]) -> Vec<f64> {
    let store = |x: &[f32]| -> Vec<u16> { x.iter().copied().map(f32_to_f16).collect() };
    let load = |x: Vec<u16>| -> Vec<f64> { x.into_iter().map(f16_to_f64).collect() };
    swiglu_f64(&load(store(gate)), &load(store(up)))
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub queries: usize,
    pub keys: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Absolute position of the first query. KV starts at position zero.
    pub query_start: usize,
}
#[derive(Debug)]
pub struct AttentionOutput {
    pub output: Vec<f64>,
    pub lse: Vec<f64>,
}
/// Single-request causal GQA: Q[M,Hq,D], K/V[S,Hkv,D], optional validity
/// mask [M,S] shared by heads. Natural-log LSE is [M,Hq].
pub fn causal_gqa_attention_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    shape: AttentionShape,
    mask: Option<&[bool]>,
) -> AttentionOutput {
    let AttentionShape {
        queries: m,
        keys: s,
        query_heads: hq,
        kv_heads: hk,
        head_dim: d,
        query_start,
    } = shape;
    assert!(hk > 0 && hq > 0 && hq.is_multiple_of(hk) && d > 0);
    assert_eq!(q.len(), size(&[m, hq, d]));
    assert_eq!(k.len(), size(&[s, hk, d]));
    assert_eq!(v.len(), k.len());
    if let Some(mask) = mask {
        assert_eq!(mask.len(), size(&[m, s]));
    }
    let mut out = vec![0.; q.len()];
    let mut lse = vec![f64::NEG_INFINITY; size(&[m, hq])];
    let scale = 1. / (d as f64).sqrt();
    for row in 0..m {
        let pos = query_start
            .checked_add(row)
            .expect("absolute query position overflow");
        for h in 0..hq {
            let qh = row * hq + h;
            let query = &q[qh * d..(qh + 1) * d];
            let acc = &mut out[qh * d..(qh + 1) * d];
            let mut maximum = f64::NEG_INFINITY;
            let mut sum = 0.;
            for key in 0..s.min(pos.saturating_add(1)) {
                if mask.is_some_and(|m| !m[row * s + key]) {
                    continue;
                }
                let kh = key * hk + h / (hq / hk);
                let score = query
                    .iter()
                    .zip(&k[kh * d..(kh + 1) * d])
                    .map(|(q, k)| q * k)
                    .sum::<f64>()
                    * scale;
                let new = maximum.max(score);
                let alpha = (maximum - new).exp();
                let p = (score - new).exp();
                for (o, value) in acc.iter_mut().zip(&v[kh * d..(kh + 1) * d]) {
                    *o = alpha * (*o) + p * value;
                }
                sum = alpha * sum + p;
                maximum = new;
            }
            // No valid positions: retain initial +0 and -inf without evaluating exp(-inf - -inf).
            if sum != 0. {
                for o in acc {
                    *o /= sum;
                }
                lse[qh] = maximum + sum.ln();
            }
        }
    }
    AttentionOutput { output: out, lse }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_pack::pack_q4s_qpn;
    #[test]
    fn one_hot_and_packed_gemm() {
        let a = [0., 1., 0., 1., 0., 0.];
        let w = [1., 2., 3., -8., 0., 7.];
        let c = gemm_f64_from_f32(&a, &w, 2, 2, 3);
        assert_eq!(c, [2., 0., 1., -8.]);
        let v = pack_q4s_qpn(&[9, 10, 11, 0, 8, 15], &[0x3c00; 2], 2, 3, 128).unwrap();
        assert_eq!(gemm_f64_from_vpack(&a, &v, 2), c);
        assert_eq!(
            gemm_f64_from_f32(&[1.; 3], &[16777216., 1., -16777216.], 1, 1, 3),
            [1.]
        );
    }
    #[test]
    fn norm_zero_constant_and_extreme_range() {
        assert_eq!(rmsnorm_f64(&[0.; 2], &[1.; 2], 1e-5), [0.; 2]);
        assert_eq!(
            rmsnorm_f64(&[f64::MAX, -f64::MAX], &[2.; 2], 1e-5),
            [2., -2.]
        );
        assert_eq!(rmsnorm_f64(&[3.; 2], &[1.; 2], 16.), [0.6; 2]);
        assert_eq!(
            rmsnorm_f64_with_scaling(&[3.; 2], &[1.; 2], 16., false),
            [0.6; 2]
        );
    }
    #[test]
    fn rope_pairing_identity_phase_and_norm() {
        let x = [1., 0., 0., 2.];
        assert_eq!(rope_f64(&x, 0, 4, 100.), x);
        let y = rope_f64(&x, 1, 4, 100.);
        assert_eq!(y[2], 1f64.sin());
        assert!((y[1] + 2. * 0.1f64.sin()).abs() < 1e-15);
        assert!((y.iter().map(|v| v * v).sum::<f64>() - 5.).abs() < 1e-14);
    }
    #[test]
    fn fused_and_stored_round_at_same_position() {
        let g = [1.0002, -0.25];
        let u = [1.0001, 0.5];
        let fused = swiglu_fused_fp16(&g, &u);
        assert_eq!(fused, swiglu_unfused_fp16(&g, &u));
        assert_eq!(fused[0], 1. / (1. + (-1f64).exp()));
        assert_ne!(fused[0], swiglu_f64(&[g[0] as f64], &[u[0] as f64])[0]);
    }
    #[test]
    fn attention_all_masked_gqa_and_causal_boundary() {
        let shape = AttentionShape {
            queries: 3,
            keys: 3,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 1,
            query_start: 0,
        };
        let out = causal_gqa_attention_f64(
            &[1.; 12],
            &[1000.; 6],
            &[1., 10., 3., 30., 5., 50.],
            shape,
            Some(&[true, true, true, false, false, false, true, true, true]),
        );
        assert_eq!(
            out.output,
            [1., 1., 10., 10., 0., 0., 0., 0., 3., 3., 30., 30.]
        );
        assert_eq!(out.lse[0], 1000.);
        assert_eq!(&out.lse[4..8], &[f64::NEG_INFINITY; 4]);
        assert_eq!(out.lse[11], 1000. + 3f64.ln());
    }
    #[test]
    fn decode_online_rescales_previous_sum() {
        let shape = AttentionShape {
            queries: 1,
            keys: 2,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 1,
            query_start: 1,
        };
        let r = causal_gqa_attention_f64(&[1.], &[1000., 1001.], &[0., 1.], shape, None);
        assert!((r.output[0] - 1. / (1. + (-1f64).exp())).abs() < 1e-15);
        assert_eq!(r.lse[0], 1001. + (-1f64).exp().ln_1p());
    }
}
