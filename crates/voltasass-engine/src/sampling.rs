//! Seeded temperature / top-k / nucleus sampling. A zero temperature is
//! greedy; k=0 and p=1 disable their corresponding truncation.
use crate::structured::{AdvancedSamplerConfig, AdvancedSamplerState, TokenLogprob};

/// Optional filters for a request. The base sampler supplies temperature,
/// top-k, top-p and seed. Mirostat replaces all truncation filters.
pub type SamplingParams = AdvancedSamplerConfig;

impl AdvancedSamplerConfig {
    pub(crate) fn has_filters_or_metadata(&self) -> bool {
        !self.logit_bias.is_empty()
            || self.dry_multiplier != 0.0
            || self.min_p != 0.0
            || self.typical_p != 1.0
            || self.xtc_probability != 0.0
            || self.mirostat_v2
            || self.top_logprobs != 0
    }
}

/// Per-request advanced sampling state, including DRY history and Mirostat mu.
pub struct AdvancedSampler {
    base: Sampler,
    params: SamplingParams,
    state: AdvancedSamplerState,
}

impl Sampler {
    pub fn with_advanced(
        self,
        mut params: SamplingParams,
        prompt: &[usize],
    ) -> Result<AdvancedSampler, &'static str> {
        self.validate()?;
        params.temperature = self.temperature as f32;
        params.seed = self.seed;
        if !params.temperature.is_finite()
            || !(0.0..=1.0).contains(&params.min_p)
            || !(0.0..=1.0).contains(&params.typical_p)
            || !(0.0..=1.0).contains(&params.xtc_threshold)
            || !(0.0..=1.0).contains(&params.xtc_probability)
            || !params.dry_multiplier.is_finite()
            || params.dry_multiplier < 0.0
            || (params.dry_multiplier > 0.0
                && !(params.dry_base.is_finite() && params.dry_base >= 1.0))
            || (params.mirostat_v2
                && !(params.mirostat_tau.is_finite()
                    && params.mirostat_tau > 0.0
                    && params.mirostat_eta.is_finite()
                    && params.mirostat_eta > 0.0))
            || params
                .logit_bias
                .values()
                .any(|v| v.is_nan() || *v == f32::INFINITY)
        {
            return Err("invalid advanced sampling parameter");
        }
        let mut state = AdvancedSamplerState::new(&params);
        if params.dry_multiplier > 0.0 {
            state.history.extend_from_slice(
                &prompt[prompt.len().saturating_sub(params.dry_penalty_last_n)..],
            );
        }
        Ok(AdvancedSampler {
            base: self,
            params,
            state,
        })
    }
}
impl AdvancedSampler {
    pub fn sample(&mut self, logits: &[f32]) -> Result<TokenLogprob, &'static str> {
        let window = self.params.dry_penalty_last_n;
        if self.params.dry_multiplier == 0.0 || window == 0 {
            self.state.history.clear();
        } else if self.state.history.len() > window.saturating_mul(2) {
            self.state
                .history
                .drain(..self.state.history.len() - window);
        }
        self.state
            .sample_truncated(logits, &self.params, Some(&mut self.base))
    }
}
thread_local! {
    static ITEMS: std::cell::RefCell<Vec<(usize, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub seed: u64,
}
impl Default for Sampler {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_k: 0,
            top_p: 1.,
            seed: 0,
        }
    }
}
impl Sampler {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.temperature.is_finite()
            && self.temperature >= 0.
            && self.top_p > 0.
            && self.top_p <= 1.
        {
            Ok(())
        } else {
            Err("expected finite temperature >= 0 and top-p in (0,1]")
        }
    }
    /// Draw a uniform [0, 1) variate from the internal SplitMix64 generator.
    pub fn next_f64(&mut self) -> f64 {
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 11) as f64) * 2f64.powi(-53)
    }
    /// Compute the normalized probability distribution over the vocabulary
    /// after applying temperature, top-k, and top-p truncation.
    pub fn probabilities(&self, logits: &[f32]) -> Result<Vec<f64>, &'static str> {
        let mut probs = Vec::new();
        self.probabilities_into(logits, &mut probs)?;
        Ok(probs)
    }

    pub(crate) fn probabilities_into(
        &self,
        logits: &[f32],
        probs: &mut Vec<f64>,
    ) -> Result<(), &'static str> {
        self.validate()?;
        let vocab = logits.len();
        if vocab == 0 {
            return Err("no logits");
        }
        probs.clear();
        probs.resize(vocab, 0.);
        if self.temperature == 0. {
            let best = crate::greedy_next_token(logits).ok_or("no logits")?;
            probs[best] = 1.0;
            return Ok(());
        }
        ITEMS.with_borrow_mut(|items| {
            let mass = self.weights(logits, items)?;
            for &(id, w) in items.iter() {
                probs[id] = w / mass;
            }
            Ok(())
        })
    }
    fn weights(&self, logits: &[f32], items: &mut Vec<(usize, f64)>) -> Result<f64, &'static str> {
        items.clear();
        items.extend(
            logits
                .iter()
                .enumerate()
                .filter(|(_, x)| x.is_finite())
                .map(|(i, &x)| (i, f64::from(x))),
        );
        let rank =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if self.top_k > 0 && self.top_k < items.len() {
            items.select_nth_unstable_by(self.top_k, rank);
            items.truncate(self.top_k);
        }
        items.sort_unstable_by(rank);
        let max = items.first().ok_or("no finite logits")?.1;
        for (_, w) in items.iter_mut() {
            *w = ((*w - max) / self.temperature).exp();
        }
        items.truncate(items.partition_point(|x| x.1 > 0.0));
        let threshold = items.iter().map(|x| x.1).sum::<f64>() * self.top_p;
        let mut mass = 0.;
        let mut end = 0;
        for &(_, w) in items.iter() {
            mass += w;
            end += 1;
            if mass >= threshold {
                break;
            }
        }
        items.truncate(end);
        Ok(mass)
    }
    pub fn sample(&mut self, logits: &[f32]) -> Result<usize, &'static str> {
        self.validate()?;
        if self.temperature == 0. {
            return crate::greedy_next_token(logits).ok_or("no logits");
        }
        ITEMS.with_borrow_mut(|items| {
            let mass = self.weights(logits, items)?;
            let mut u = self.next_f64() * mass;
            for &(id, w) in items.iter() {
                if u < w {
                    return Ok(id);
                }
                u -= w;
            }
            Ok(items.last().unwrap().0)
        })
    }
}
#[test]
fn seeded_distribution() {
    let mut s = Sampler::default();
    assert_eq!(s.sample(&[0., 2., 2.]), Ok(1));
    s.temperature = 1.;
    s.top_k = 3;
    s.top_p = 0.85;
    let mut replay = s;
    let mut counts = [0; 4];
    let logits = [3f32.ln(), 2f32.ln(), 0., -1.];
    for _ in 0..10000 {
        let id = s.sample(&logits).unwrap();
        assert_eq!(Ok(id), replay.sample(&logits));
        counts[id] += 1;
    }
    assert_eq!(&counts[3..], &[0]);
    assert!((counts[0] as i32 - 5000).abs() < 200);
    s.top_p = 0.8;
    for _ in 0..100 {
        assert!(s.sample(&logits).unwrap() < 2);
    }
}
