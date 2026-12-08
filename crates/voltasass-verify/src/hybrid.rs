//! Single-token FP64 references for gated delta networks and four-stream HC.
use crate::oracle::{rmsnorm_f64, sigmoid, silu};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Depthwise causal convolution followed by SiLU. Each channel stores the
/// three previous raw inputs, oldest first. Use zero history at sequence start.
pub fn gdn_conv4(input: &[f64], taps: &[[f64; 4]], history: &mut [[f64; 3]]) -> Vec<f64> {
    assert_eq!(input.len(), taps.len());
    assert_eq!(input.len(), history.len());
    input
        .iter()
        .zip(taps)
        .zip(history)
        .map(|((&x, w), h)| {
            let [a, b, c] = *h;
            *h = [b, c, x];
            silu(dot(&[a, b, c, x], w))
        })
        .collect()
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GdnGates {
    pub beta: f64,
    pub alpha: f64,
}

/// The checkpoint decay coefficient is already transformed to -exp(A_log).
pub fn gdn_gates(b: f64, a: f64, dt_bias: f64, decay_coefficient: f64) -> GdnGates {
    assert!(decay_coefficient.is_finite() && decay_coefficient <= 0.);
    let z = a + dt_bias;
    let softplus = z.max(0.) + (-z.abs()).exp().ln_1p();
    GdnGates {
        beta: sigmoid(b),
        alpha: (decay_coefficient * softplus).exp(),
    }
}

/// One value head. Supply post-convolution Q/K before L2 normalization and convolved V.
/// State is [value_dimension, key_dimension]. The result includes Q scaling.
pub fn gdn_delta_step(
    state: &mut [f64],
    q: &[f64],
    k: &[f64],
    v: &[f64],
    gates: GdnGates,
    eps: f64,
) -> Vec<f64> {
    assert!(!k.is_empty() && q.len() == k.len());
    assert_eq!(Some(state.len()), k.len().checked_mul(v.len()));
    assert!(eps.is_finite() && eps > 0.);
    let normalize = |x: &[f64]| {
        let norm = (dot(x, x) + eps).sqrt();
        x.iter().map(|a| a / norm).collect::<Vec<_>>()
    };
    let (key, query) = (normalize(k), normalize(q));
    let scale = (k.len() as f64).sqrt();
    state
        .chunks_exact_mut(k.len())
        .zip(v)
        .map(|(row, value)| {
            for s in &mut *row {
                *s *= gates.alpha;
            }
            let delta = gates.beta * (value - dot(row, &key));
            for (s, k) in row.iter_mut().zip(&key) {
                *s += delta * k;
            }
            dot(row, &query) / scale
        })
        .collect()
}

/// Four stream-major rows, each with its own elementwise RMSNorm scale.
pub fn hc_stream_norm(streams: &[f64], gamma: &[f64], eps: f64) -> Vec<f64> {
    assert!(!streams.is_empty() && streams.len().is_multiple_of(4));
    assert_eq!(streams.len(), gamma.len());
    let width = streams.len() / 4;
    streams
        .chunks_exact(width)
        .zip(gamma.chunks_exact(width))
        .flat_map(|(s, g)| rmsnorm_f64(s, g, eps))
        .collect()
}

#[derive(Debug, PartialEq)]
pub struct HcRead {
    pub collapsed: Vec<f64>,
    /// Four down-projection tail logits divided by four, for residual injection.
    pub injection: Option<[f64; 4]>,
}

/// Row-major down weights have rank or rank+4 rows of width normalized.len().
/// Up weights have one row per normalized element and rank columns.
pub fn hc_read(normalized: &[f64], down: &[f64], up: &[f64], rank: usize) -> HcRead {
    let total = normalized.len();
    assert!(total > 0 && total.is_multiple_of(4) && rank > 0);
    assert_eq!(Some(up.len()), total.checked_mul(rank));
    assert!(down.len().is_multiple_of(total));
    let tail = (down.len() / total).checked_sub(rank);
    assert!(matches!(tail, Some(0 | 4)));
    let mut projected = down
        .chunks_exact(total)
        .map(|row| dot(row, normalized) / 4.);
    let low: Vec<_> = projected.by_ref().take(rank).map(silu).collect();
    let injection = (tail == Some(4)).then(|| std::array::from_fn(|_| projected.next().unwrap()));
    let width = total / 4;
    let mut collapsed = vec![0.; width];
    for (i, row) in up.chunks_exact(rank).enumerate() {
        collapsed[i % width] += normalized[i] * sigmoid(dot(row, &low));
    }
    collapsed.iter_mut().for_each(|v| *v /= 4.);
    HcRead {
        collapsed,
        injection,
    }
}

/// Update the original residual streams using the logits returned by hc_read.
pub fn hc_inject(streams: &mut [f64], injection: [f64; 4], y: &[f64]) {
    assert!(!y.is_empty() && Some(streams.len()) == y.len().checked_mul(4));
    for (row, j) in streams.chunks_exact_mut(y.len()).zip(injection) {
        let gain = 2. * sigmoid(j);
        for (x, y) in row.iter_mut().zip(y) {
            *x += gain * y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(x: f64, expected: f64) {
        assert!((x - expected).abs() < 1e-13, "{x} vs {expected}");
    }

    #[test]
    fn causal_impulse_records_raw_inputs_for_four_steps() {
        let mut history = [[0.; 3]; 2];
        let taps = [[1., 2., 3., 4.], [0., 0., 0., -1.]];
        for (t, expected) in [4_f64, 3., 2., 1., 0.].into_iter().enumerate() {
            let x = [if t == 0 { 1. } else { 0. }, 2.];
            let y = gdn_conv4(&x, &taps, &mut history);
            close(y[0], expected / (1. + (-expected).exp()));
            close(y[1], -2. / (1. + 2f64.exp()));
        }
        assert_eq!(history, [[0.; 3], [2.; 3]]);
    }

    #[test]
    fn gate_bias_and_saturation() {
        let g = gdn_gates(3f64.ln(), 2., -2., -2.);
        close(g.beta, 0.75);
        close(g.alpha, 0.25);
        assert_eq!(
            gdn_gates(-1000., -1000., 0., -1.),
            GdnGates {
                beta: 0.,
                alpha: 1.
            }
        );
        assert_eq!(
            gdn_gates(1000., 1000., 0., -1.),
            GdnGates {
                beta: 1.,
                alpha: 0.
            }
        );
    }

    #[test]
    fn recurrence_uses_decayed_prediction_then_updated_state_for_readout() {
        let mut state = [4., 2., -4., 0.];
        // eps=3 makes normalized key [1/2,0], query [0,1/2].
        let y = gdn_delta_step(
            &mut state,
            &[0., 1.],
            &[1., 0.],
            &[5., 3.],
            GdnGates {
                alpha: 0.5,
                beta: 0.5,
            },
            3.,
        );
        assert_eq!(state, [3., 1., -1., 0.]);
        close(y[0], 0.5 / 2f64.sqrt());
        close(y[1], 0.);
        let mut replay = state;
        let advance = |s: &mut [f64]| {
            gdn_delta_step(
                s,
                &[1., 0.],
                &[1., 0.],
                &[0., 0.],
                GdnGates {
                    alpha: 1.,
                    beta: 1.,
                },
                3.,
            )
        };
        let out = advance(&mut state);
        assert_eq!(out, advance(&mut replay));
        assert_eq!(state, replay);
        close(out[0], 2.25 * 0.5 / 2f64.sqrt());
        assert_eq!(
            gdn_delta_step(
                &mut state,
                &[0.; 2],
                &[0.; 2],
                &[4.; 2],
                GdnGates {
                    alpha: 0.,
                    beta: 1.
                },
                1e-6
            ),
            [0.; 2]
        );
        assert_eq!(state, [0.; 4]);
    }

    #[test]
    fn independent_norm_scales_and_zero_stream() {
        let y = hc_stream_norm(
            &[1., 1., 0., 0., -2., 2., 3., 3.],
            &[1., 2., 1., 3., 4., 1., 2., 1.],
            1.,
        );
        for (a, b) in y.iter().zip([
            1. / 2f64.sqrt(),
            2. / 2f64.sqrt(),
            0.,
            0.,
            -8. / 5f64.sqrt(),
            2. / 5f64.sqrt(),
            6. / 10f64.sqrt(),
            3. / 10f64.sqrt(),
        ]) {
            close(*a, b);
        }
    }

    #[test]
    fn hc_low_rank_read_final_head_and_injection() {
        let x = [4., 1., 0., 2., 0., 3., 0., 4.];
        let mut down = vec![0.; 5 * 8];
        for (row, first) in down
            .chunks_exact_mut(8)
            .zip([1., 0., 3f64.ln(), -3f64.ln(), 0.])
        {
            row[0] = first;
        }
        let up = [1., 0., 0., 0., 0., 0., 0., 0.];
        let read = hc_read(&x, &down, &up, 1);
        close(
            read.collapsed[0],
            1. / (1. + (-1. / (1. + (-1f64).exp())).exp()),
        );
        close(read.collapsed[1], 1.25);
        let final_head = hc_read(&x, &down[..8], &up, 1);
        assert_eq!(final_head.collapsed, read.collapsed);
        assert_eq!(final_head.injection, None);
        let mut state = [1.; 8];
        hc_inject(&mut state, read.injection.unwrap(), &[2., -2.]);
        for (a, b) in state.into_iter().zip([3., -1., 4., -2., 2., 0., 3., -1.]) {
            close(a, b);
        }
        assert_eq!(hc_read(&[0.; 4], &[0.; 8], &[0.; 8], 2).collapsed, [0.]);
    }
}
