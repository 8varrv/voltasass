//! Compare the implementation against a reference using FP64 reductions.
#[derive(Debug, Clone, Copy)]
pub struct ErrorReport {
    pub max_abs: f64,
    pub rms: f64,
    pub l2_rel: f64,
    /// Number of indices where either operand was non-finite, even if equal.
    pub non_finite_count: usize,
}
/// The first unexpected non-finite location. Contractual -inf LSE entries
/// should be matched separately before applying finite-output metrics.
pub fn check_finite(x: &[f64]) -> Result<(), usize> {
    x.iter().position(|v| !v.is_finite()).map_or(Ok(()), Err)
}
pub fn error_report(reference: &[f64], actual: &[f64]) -> ErrorReport {
    assert_eq!(reference.len(), actual.len());
    let non_finite_count = reference
        .iter()
        .zip(actual)
        .filter(|(r, a)| !r.is_finite() || !a.is_finite())
        .count();
    if non_finite_count > 0 {
        return ErrorReport {
            max_abs: f64::NAN,
            rms: f64::NAN,
            l2_rel: f64::NAN,
            non_finite_count,
        };
    }
    // Independent scales keep small errors observable alongside large references.
    let max_abs = reference
        .iter()
        .zip(actual)
        .map(|(r, a)| (r - a).abs())
        .fold(0., f64::max);
    let max_ref = reference.iter().map(|x| x.abs()).fold(0., f64::max);
    if max_abs == 0. {
        return ErrorReport {
            max_abs,
            rms: 0.,
            l2_rel: 0.,
            non_finite_count,
        };
    }
    // If subtraction overflows, form differences in units of half-range.
    let scale = if max_abs.is_finite() {
        max_abs
    } else {
        f64::MAX
    };
    let err2: f64 = reference
        .iter()
        .zip(actual)
        .map(|(r, a)| {
            let delta = r - a;
            (if delta.is_finite() {
                delta / scale
            } else {
                r / scale - a / scale
            })
            .powi(2)
        })
        .sum();
    let rms = scale * (err2 / reference.len() as f64).sqrt();
    let l2_rel = if max_ref == 0. {
        f64::INFINITY
    } else {
        let ref2: f64 = reference.iter().map(|x| (x / max_ref).powi(2)).sum();
        let norm = (err2 / ref2).sqrt();
        let ratio = scale / max_ref;
        // The normalized norms differ by at most 2 * sqrt(len). Shift by 64
        // exponent bits if division alone exhausts the available range.
        const SHIFT: f64 = (1u128 << 64) as f64;
        if ratio.is_infinite() {
            ((scale / SHIFT) / max_ref * norm) * SHIFT
        } else if ratio < f64::MIN_POSITIVE {
            ((scale * SHIFT) / max_ref * norm) / SHIFT
        } else {
            ratio * norm
        }
    };
    ErrorReport {
        max_abs,
        rms,
        l2_rel,
        non_finite_count,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn norms_and_zero_reference() {
        let e = error_report(&[3., 4.], &[0., 8.]);
        assert_eq!(e.max_abs, 4.);
        assert_eq!(e.rms, (25f64 / 2.).sqrt());
        assert_eq!(e.l2_rel, 1.);
        assert_eq!(error_report(&[0.], &[0.]).l2_rel, 0.);
        assert_eq!(error_report(&[0.], &[1.]).l2_rel, f64::INFINITY);
        assert_eq!(error_report(&[f64::MAX], &[-f64::MAX]).l2_rel, 2.);
    }
    #[test]
    fn representable_relative_error_at_exponent_limit() {
        let e = error_report(&[0.75; 4], &[f64::MAX, 0.75, 0.75, 0.75]);
        assert_eq!(e.l2_rel, f64::MAX / 1.5);

        let tiny = f64::from_bits(2);
        let e = error_report(&[4., 0., 0., 0., 0.], &[4., tiny, tiny, tiny, tiny]);
        assert_eq!(e.l2_rel, f64::from_bits(1));
    }
    #[test]
    fn nan_inf_never_silently_pass() {
        let e = error_report(&[1., f64::NEG_INFINITY], &[f64::NAN, f64::NEG_INFINITY]);
        assert_eq!(e.non_finite_count, 2);
        assert!(e.max_abs.is_nan() && e.l2_rel.is_nan() && e.rms.is_nan());
        assert_eq!(check_finite(&[1., f64::INFINITY]), Err(1));
    }
}
