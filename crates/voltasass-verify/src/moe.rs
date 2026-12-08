//! FP64 expert routing and reduction in deterministic routing-slot order.
use crate::oracle::sigmoid;

/// Return (expert ID, selected-set probability) pairs. Rank all softmax
/// probabilities first, breaking ties (including underflow) by lower ID.
pub fn route(logits: &[f64], k: usize) -> Vec<(usize, f64)> {
    assert!(k <= logits.len() && logits.iter().all(|x| x.is_finite()));
    if k == 0 {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut experts: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(i, x)| (i, (x - max).exp()))
        .collect();
    let total: f64 = experts.iter().map(|x| x.1).sum();
    for (_, p) in &mut experts {
        *p /= total;
    }
    experts.sort_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    experts.truncate(k);
    let selected: f64 = experts.iter().map(|x| x.1).sum();
    for (_, p) in &mut experts {
        *p /= selected;
    }
    experts
}

pub fn shared_gate(input: &[f64], weight: &[f64]) -> f64 {
    assert_eq!(input.len(), weight.len());
    sigmoid(input.iter().zip(weight).map(|(x, w)| x * w).sum())
}

/// Each row of partials is a selected expert output in the same order as
/// weights. The optional shared expert contributes once after the routed sum.
pub fn weighted_reduce(
    width: usize,
    partials: &[f64],
    weights: &[f64],
    shared: Option<(f64, &[f64])>,
) -> Vec<f64> {
    assert!(width > 0 && Some(partials.len()) == width.checked_mul(weights.len()));
    let mut out = vec![0.; width];
    for (row, w) in partials.chunks_exact(width).zip(weights) {
        for (dst, x) in out.iter_mut().zip(row) {
            *dst += w * x;
        }
    }
    if let Some((gate, row)) = shared {
        assert_eq!(width, row.len());
        for (dst, x) in out.iter_mut().zip(row) {
            *dst += gate * x;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_ties_underflow_and_selected_mass() {
        assert_eq!(route(&[], 0), []);
        assert_eq!(route(&[0.; 3], 2), [(0, 0.5), (1, 0.5)]);
        assert_eq!(route(&[-2000., -1000., 1000.], 2), [(2, 1.), (0, 0.)]);
        let logits = [0., 2f64.ln(), 4f64.ln()];
        let selected = route(&logits, 2);
        assert_eq!(selected, route(&logits, 2));
        assert_eq!([selected[0].0, selected[1].0], [2, 1]);
        assert!((selected[0].1 - 2. / 3.).abs() < 1e-15);
        assert!((selected[1].1 - 1. / 3.).abs() < 1e-15);
    }

    #[test]
    fn shared_and_slot_order() {
        let gate = shared_gate(&[1., -2.], &[4., 2.]);
        assert_eq!(gate, 0.5);
        assert_eq!(shared_gate(&[1.], &[-1000.]), 0.);
        assert_eq!(shared_gate(&[1.], &[1000.]), 1.);
        assert_eq!(weighted_reduce(2, &[], &[], None), [0.; 2]);
        assert_eq!(
            weighted_reduce(
                2,
                &[4., 8., -4., 0.],
                &[0.25, 0.75],
                Some((gate, &[6., -2.]))
            ),
            [1., 1.]
        );
        // Cancellation makes both routing-slot order and the shared term's position observable.
        assert_eq!(
            weighted_reduce(1, &[1e16, -1e16, 1.], &[1.; 3], Some((1., &[1.]))),
            [2.]
        );
    }
}
