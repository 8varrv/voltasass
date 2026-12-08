//! Speculative verification decisions. Each target row is conditioned on the
//! supplied draft prefix. The returned pair is (accepted prefix, next token).
fn target_rows(draft: &[usize], len: usize, vocab: usize) {
    assert!(vocab > 0 && len.is_multiple_of(vocab));
    assert_eq!((len / vocab).checked_sub(1), Some(draft.len()));
    assert!(draft.iter().all(|&token| token < vocab));
}

/// First ID wins ties. Preserve serial FP32 logits through token selection.
pub fn verify_greedy(draft: &[usize], logits: &[f32], vocab: usize) -> (usize, usize) {
    target_rows(draft, logits.len(), vocab);
    for (i, row) in logits.chunks_exact(vocab).enumerate() {
        let mut best = row
            .iter()
            .position(|x| !x.is_nan())
            .expect("all-NaN logits");
        for j in best + 1..vocab {
            if row[j] > row[best] {
                best = j;
            }
        }
        if draft.get(i) != Some(&best) {
            return (i, best);
        }
    }
    unreachable!("target includes one bonus row")
}

fn sample(row: &[f64], mut draw: f64) -> usize {
    let mut last = 0;
    for (id, &p) in row.iter().enumerate() {
        if p > 0. {
            last = id;
            if draw < p {
                return id;
            }
            draw -= p;
        }
    }
    last
}

/// Exact rejection sampling over normalized FP64 target and proposal rows.
/// Supply one uniform variate per acceptance decision and one for the bonus.
/// A rejection consumes its bonus draw and ends verification.
pub fn verify_stochastic(
    draft: &[usize],
    target: &[f64],
    proposal: &[f64],
    vocab: usize,
    mut uniform: impl FnMut() -> f64,
) -> (usize, usize) {
    target_rows(draft, target.len(), vocab);
    assert_eq!(proposal.len(), target.len() - vocab);
    for row in target
        .chunks_exact(vocab)
        .chain(proposal.chunks_exact(vocab))
    {
        assert!(row.iter().all(|p| (0.0..=1.0).contains(p)));
        assert!(
            (row.iter().sum::<f64>() - 1.).abs() <= 1e-10,
            "expected normalized probabilities"
        );
    }
    let mut draw = || {
        let u = uniform();
        assert!((0.0..1.0).contains(&u));
        u
    };
    for (i, ((p, q), &token)) in target
        .chunks_exact(vocab)
        .zip(proposal.chunks_exact(vocab))
        .zip(draft)
        .enumerate()
    {
        let acceptance = if q[token] > 0. {
            (p[token] / q[token]).min(1.)
        } else {
            0.
        };
        if draw() < acceptance {
            continue;
        }
        let mut residual: Vec<_> = p.iter().zip(q).map(|(p, q)| (p - q).max(0.)).collect();
        let mass: f64 = residual.iter().sum();
        if mass == 0. {
            return (i, sample(p, draw()));
        }
        residual.iter_mut().for_each(|r| *r /= mass);
        return (i, sample(&residual, draw()));
    }
    (draft.len(), sample(&target[proposal.len()..], draw()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_pack::fp16::{f16_to_f64, f32_to_f16};

    #[test]
    fn greedy_prefix_correction_and_bonus() {
        let logits = [0., 2., 1., 1., 3., 4.];
        assert_eq!(verify_greedy(&[], &logits[..2], 2), (0, 1));
        assert_eq!(verify_greedy(&[0, 0], &logits, 2), (0, 1));
        assert_eq!(verify_greedy(&[1, 1], &logits, 2), (1, 0));
        assert_eq!(verify_greedy(&[1, 0], &logits, 2), (2, 1));
        assert_eq!(
            verify_greedy(&[], &[f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY], 3),
            (0, 1)
        );
    }

    #[test]
    fn fp16_activation_rounding_reverses_strict_serial_winner() {
        // Both projection rows have exactly representable weights: [0,1,1] and [1,0,0].
        let project = |x: [f32; 3]| [x[1] + x[2], x[0]];
        let activation = [1.0002, 1., 1. / 16384.];
        let exact = project(activation);
        let rounded = project(activation.map(|x| f16_to_f64(f32_to_f16(x)) as f32));
        assert!(exact[1] > exact[0] && rounded[1] < rounded[0]);
        let serial = [
            verify_greedy(&[], &exact, 2).1,
            verify_greedy(&[], &[2., 0.], 2).1,
        ];
        let verify = |row: [f32; 2]| verify_greedy(&[1], &[row[0], row[1], 2., 0.], 2);
        assert_eq!(serial, [1, 0]);
        assert_eq!(verify(exact), (1, serial[1]));
        assert_eq!(verify(rounded), (0, 0));
    }

    #[test]
    fn draw_order_acceptance_threshold_and_residual_cdf() {
        let target = [0.25, 0.25, 0.5, 0., 1., 0., 0.5, 0., 0.5];
        let q = [1., 0., 0., 0., 1., 0.];
        let verify = |draws: &[f64]| {
            let mut iter = draws.iter();
            let result = verify_stochastic(&[0, 1], &target, &q, 3, || *iter.next().unwrap());
            assert_eq!(iter.next(), None);
            result
        };
        assert_eq!(verify(&[0.24, 0.99, 0.5]), (2, 2));
        assert_eq!(verify(&[0.25, 0.]), (0, 1));
        assert_eq!(verify(&[0.25, 1. / 3.]), (0, 2));
        assert_eq!(
            verify_stochastic(
                &[0, 0],
                &[1., 0., 0., 1., 1., 0.],
                &[1., 0., 1., 0.],
                2,
                || 0.
            ),
            (1, 1)
        );
        assert_eq!(verify_stochastic(&[], &[0., 1.], &[], 2, || 0.), (0, 1));
        // Impossible candidate, identical rows: reject and draw from target.
        assert_eq!(
            verify_stochastic(&[0], &[0., 1., 1., 0.], &[0., 1.], 2, || 0.),
            (0, 1)
        );
    }

    #[test]
    fn exact_output_law_over_equiprobable_draws() {
        // q=(3/4,1/4), p=(1/4,3/4). Enumerate q and the three acceptance thirds.
        let mut count = [0; 2];
        for token in [0, 0, 0, 1] {
            for u in [1. / 6., 0.5, 5. / 6.] {
                let (accepted, bonus) =
                    verify_stochastic(&[token], &[0.25, 0.75, 1., 0.], &[0.75, 0.25], 2, || u);
                count[if accepted == 1 { token } else { bonus }] += 1;
            }
        }
        assert_eq!(count, [3, 9]);
    }
}
