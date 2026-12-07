//! FP32 reference state for a single gated DeltaNet layer. Q, K and V are
//! post-convolution vectors. The convolution history stores pre-convolution QKV.
#[derive(Debug, Clone, Copy)]
pub struct GdnConfig {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub conv_width: usize,
    pub eps: f32,
}
impl Default for GdnConfig {
    fn default() -> Self {
        Self {
            num_k_heads: 16,
            num_v_heads: 48,
            d_k: 128,
            d_v: 128,
            conv_width: 4,
            eps: 1e-6,
        }
    }
}

pub struct GdnInput<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub a: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub b: &'a [f32],
    pub conv_proj: &'a [f32],
}

struct Record {
    raw_k: Vec<f32>,
    raw_v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    conv_proj: Vec<f32>,
}

#[derive(Clone)]
pub struct GdnState {
    cfg: GdnConfig,
    state: Vec<f32>,
    history: Vec<f32>,
    channels: usize,
}
impl GdnState {
    pub fn new(cfg: GdnConfig) -> Result<Self, &'static str> {
        let c = cfg;
        if c.num_k_heads == 0
            || c.num_v_heads == 0
            || c.num_v_heads % c.num_k_heads != 0
            || c.d_k == 0
            || c.d_v == 0
            || c.conv_width == 0
            || !(c.eps.is_finite() && c.eps > 0.)
        {
            return Err("invalid GDN shape or epsilon");
        }
        let values = c
            .num_v_heads
            .checked_mul(c.d_v)
            .ok_or("value shape overflow")?;
        let channels = c
            .num_k_heads
            .checked_mul(c.d_k)
            .and_then(|k| k.checked_mul(2))
            .and_then(|qk| qk.checked_add(values))
            .ok_or("convolution shape overflow")?;
        let elements = |n: usize, w: usize| {
            n.checked_mul(w)
                .filter(|&len| len <= isize::MAX as usize / std::mem::size_of::<f32>())
                .ok_or("GDN allocation size overflow")
        };
        Ok(Self {
            cfg,
            channels,
            state: vec![0.; elements(values, c.d_k)?],
            history: vec![0.; elements(channels, c.conv_width - 1)?],
        })
    }
    pub fn recurrent_state(&self) -> &[f32] {
        &self.state
    }
    pub fn conv_history(&self) -> &[f32] {
        &self.history
    }
    fn record(&self, x: &GdnInput<'_>) -> Result<Record, &'static str> {
        let c = self.cfg;
        if x.q.len() != c.num_k_heads * c.d_k
            || x.k.len() != x.q.len()
            || x.v.len() != c.num_v_heads * c.d_v
            || x.conv_proj.len() != self.channels
            || [x.a, x.a_log, x.dt_bias, x.b]
                .iter()
                .any(|s| s.len() != c.num_v_heads)
        {
            return Err("GDN input shape mismatch");
        }
        let g = (0..c.num_v_heads)
            .map(|h| {
                let z = x.a[h] + x.dt_bias[h];
                -x.a_log[h].exp() * (z.max(0.) + (-z.abs()).exp().ln_1p())
            })
            .collect();
        let beta =
            x.b.iter()
                .map(|&b| {
                    let e = (-b.abs()).exp();
                    if b >= 0. {
                        1. / (1. + e)
                    } else {
                        e / (1. + e)
                    }
                })
                .collect();
        Ok(Record {
            raw_k: x.k.to_vec(),
            raw_v: x.v.to_vec(),
            g,
            beta,
            conv_proj: x.conv_proj.to_vec(),
        })
    }
    // Both paths use exactly the same reduction and FP32 update order.
    fn apply(&mut self, r: &Record) {
        let c = self.cfg;
        let keys = normalize(&r.raw_k, c.d_k, c.eps);
        for (h, state) in self.state.chunks_exact_mut(c.d_v * c.d_k).enumerate() {
            let kh = h / (c.num_v_heads / c.num_k_heads);
            let key = &keys[kh * c.d_k..(kh + 1) * c.d_k];
            let alpha = r.g[h].exp();
            for (v, row) in state.chunks_exact_mut(c.d_k).enumerate() {
                let pred = dot(row, key);
                let delta = r.beta[h] * (r.raw_v[h * c.d_v + v] - alpha * pred);
                for (s, k) in row.iter_mut().zip(key) {
                    *s = alpha * *s + delta * k;
                }
            }
        }
        let width = c.conv_width - 1;
        if width > 0 {
            for (hist, value) in self.history.chunks_exact_mut(width).zip(&r.conv_proj) {
                hist.copy_within(1.., 0);
                hist[width - 1] = *value;
            }
        }
    }
    fn output(&self, q: &[f32]) -> Vec<f32> {
        let c = self.cfg;
        let query = normalize(q, c.d_k, c.eps);
        self.state
            .chunks_exact(c.d_k)
            .enumerate()
            .map(|(i, row)| {
                let h = i / c.d_v / (c.num_v_heads / c.num_k_heads);
                dot(row, &query[h * c.d_k..(h + 1) * c.d_k]) / (c.d_k as f32).sqrt()
            })
            .collect()
    }
    pub fn step(&mut self, input: GdnInput<'_>) -> Result<Vec<f32>, &'static str> {
        let record = self.record(&input)?;
        self.apply(&record);
        Ok(self.output(input.q))
    }
    pub fn checkpoint(&mut self) -> ReplaySsm<'_> {
        ReplaySsm {
            committed: self,
            working: None,
            records: Vec::new(),
        }
    }
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn normalize(x: &[f32], d: usize, eps: f32) -> Vec<f32> {
    x.chunks_exact(d)
        .flat_map(|head| {
            let norm = (dot(head, head) + eps).sqrt();
            head.iter().map(move |v| v / norm)
        })
        .collect()
}

/// Dropping a verify transaction discards all candidates.
pub struct ReplaySsm<'a> {
    committed: &'a mut GdnState,
    working: Option<GdnState>,
    records: Vec<Record>,
}
impl ReplaySsm<'_> {
    /// History used to convolve the next candidate's QKV projection.
    pub fn conv_history(&self) -> &[f32] {
        self.working
            .as_ref()
            .unwrap_or(self.committed)
            .conv_history()
    }
    pub fn verify(&mut self, input: GdnInput<'_>) -> Result<Vec<f32>, &'static str> {
        let record = self.committed.record(&input)?;
        let state = self.working.get_or_insert_with(|| self.committed.clone());
        state.apply(&record);
        let output = state.output(input.q);
        self.records.push(record);
        Ok(output)
    }
    pub fn commit(self, accepted: usize) -> Result<(), &'static str> {
        if accepted == 0 {
            return Ok(());
        }
        let prefix = self
            .records
            .get(..accepted)
            .ok_or("acceptance exceeds verified inputs")?;
        for record in prefix {
            self.committed.apply(record);
        }
        Ok(())
    }
}

/// Per-layer recurrent state for a hybrid decoder. Full-attention layers own
/// their KV in the attention engine and occupy an empty slot here.
pub struct HybridGdnState {
    layers: Vec<Option<GdnState>>,
}
impl HybridGdnState {
    /// The 64 decoder blocks have a full-attention layer at every fourth position.
    pub fn qwen3_8_27b() -> Result<Self, &'static str> {
        let recurrent: [bool; 64] = std::array::from_fn(|idx| (idx + 1) % 4 != 0);
        Self::new(GdnConfig::default(), &recurrent)
    }

    /// Supply one flag per transformer layer in checkpoint order.
    pub fn new(cfg: GdnConfig, is_recurrent: &[bool]) -> Result<Self, &'static str> {
        let layers = is_recurrent
            .iter()
            .map(|&enabled| enabled.then(|| GdnState::new(cfg)).transpose())
            .collect::<Result<_, _>>()?;
        Ok(Self { layers })
    }
    pub fn layer_mut(&mut self, layer: usize) -> Option<&mut GdnState> {
        self.layers.get_mut(layer)?.as_mut()
    }
    pub fn checkpoint(&mut self) -> HybridReplaySsm<'_> {
        HybridReplaySsm {
            layers: self
                .layers
                .iter_mut()
                .map(|state| state.as_mut().map(GdnState::checkpoint))
                .collect(),
        }
    }
}

pub struct HybridReplaySsm<'a> {
    layers: Vec<Option<ReplaySsm<'a>>>,
}
impl HybridReplaySsm<'_> {
    pub fn conv_history(&self, layer: usize) -> Option<&[f32]> {
        Some(self.layers.get(layer)?.as_ref()?.conv_history())
    }
    pub fn verify(&mut self, layer: usize, input: GdnInput<'_>) -> Result<Vec<f32>, &'static str> {
        self.layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or("expected a GDN layer")?
            .verify(input)
    }
    /// Check every layer before publishing any part of the accepted prefix.
    pub fn commit(self, accepted_inputs: usize) -> Result<(), &'static str> {
        if accepted_inputs == 0 {
            return Ok(());
        }
        if self
            .layers
            .iter()
            .flatten()
            .any(|t| t.records.len() < accepted_inputs)
        {
            return Err("incomplete hybrid verify prefix");
        }
        for txn in self.layers.into_iter().flatten() {
            txn.commit(accepted_inputs)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_matches_direct_at_every_prefix() {
        let cfg = GdnConfig {
            num_k_heads: 1,
            num_v_heads: 2,
            d_k: 2,
            d_v: 1,
            conv_width: 4,
            eps: 1e-6,
        };
        let inputs = |t| GdnInput {
            q: &[1., -2.],
            k: if t % 2 == 0 { &[2., 1.] } else { &[1., -2.] },
            v: &[3., -4.],
            a: &[0., 1.],
            a_log: &[-1., -2.],
            dt_bias: &[1., 0.],
            b: &[2., -3.],
            conv_proj: if t % 2 == 0 {
                &[1., 2., 3., 4., 5., 6.]
            } else {
                &[6., 5., 4., 3., 2., 1.]
            },
        };
        let mut base = GdnState::new(cfg).unwrap();
        base.step(inputs(0)).unwrap();
        for m in 0..=5 {
            let mut expected = base.clone();
            let mut actual = base.clone();
            let mut txn = actual.checkpoint();
            for t in 1..=5 {
                let y = txn.verify(inputs(t)).unwrap();
                if t <= m {
                    assert_eq!(y, expected.step(inputs(t)).unwrap());
                }
            }
            txn.commit(m).unwrap();
            let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(actual.recurrent_state()),
                bits(expected.recurrent_state())
            );
            assert_eq!(bits(actual.conv_history()), bits(expected.conv_history()));
            for (ch, history) in actual.conv_history().chunks_exact(3).enumerate() {
                let mut direct_history = vec![0., 0., 0.];
                for t in 0..=m {
                    direct_history.push(inputs(t).conv_proj[ch]);
                }
                assert_eq!(history, &direct_history[direct_history.len() - 3..]);
            }
        }
    }
}
