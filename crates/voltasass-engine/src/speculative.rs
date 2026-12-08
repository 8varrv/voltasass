//! Unified speculative decoding engine supporting:
//! - N-gram / Prompt Lookup Decoding (model-free, zero extra VRAM)
//! - Draft-Model Speculative Decoding (e.g. Qwen3-0.6B draft -> Qwen3-8B target)
//! - Multi-Token Prediction (MTP) native speculative decoding
//!
//! Verification is 100% lossless for both greedy (`temperature == 0`) and
//! stochastic (`temperature > 0`, Leviathan et al. rejection sampling) modes.
use crate::{sampling::Sampler, QwenModel};
use std::{error::Error, time::Duration};

/// Sampling policy and reusable probability storage for one verification step.
pub enum VerificationMode<'a> {
    Greedy,
    Stochastic {
        sampler: &'a mut Sampler,
        /// None represents prompt lookup's point mass at each proposed token.
        draft_probabilities: Option<&'a [Vec<f64>]>,
        probabilities: &'a mut Vec<f64>,
    },
}

/// Target-side verification of a contiguous batch beginning with the last emitted token.
pub trait SpeculativeTarget {
    /// Width of one stochastic target-logit row.
    fn vocabulary_size(&self) -> usize;

    /// Produce one next-token prediction per input, optionally retaining logits and hidden rows.
    fn verify_rows(
        &mut self,
        tokens: &[usize],
        start: usize,
        logits: bool,
        hidden: bool,
        out: &mut crate::VerifyBatchOutput,
    ) -> Result<(), voltasass_runtime::RuntimeError>;

    /// Commit the first `keep` inputs of the most recently verified batch. Zero discards the batch.
    fn settle_rows(
        &mut self,
        start: usize,
        keep: usize,
        total: usize,
    ) -> Result<(), voltasass_runtime::RuntimeError>;

    /// Verify a proposal, sample its correction or bonus, and restore the accepted target prefix.
    fn verify_proposal(
        &mut self,
        inputs: &[usize],
        start: usize,
        hidden: bool,
        mode: VerificationMode<'_>,
        out: &mut crate::VerifyBatchOutput,
    ) -> Result<(usize, usize), Box<dyn Error>> {
        let (_, draft) = inputs.split_first().ok_or("empty verification batch")?;
        self.verify_rows(
            inputs,
            start,
            matches!(mode, VerificationMode::Stochastic { .. }),
            hidden,
            out,
        )?;
        let result = match mode {
            VerificationMode::Greedy if out.greedy_tokens.len() == inputs.len() => {
                Ok(verify_greedy(draft, &out.greedy_tokens))
            }
            VerificationMode::Greedy => Err("mismatched greedy verification shape"),
            VerificationMode::Stochastic {
                sampler,
                draft_probabilities,
                probabilities,
            } => out
                .logits
                .as_deref()
                .ok_or("missing verify logits")
                .and_then(|logits| {
                    verify_distributions(
                        draft,
                        draft_probabilities,
                        logits,
                        self.vocabulary_size(),
                        sampler,
                        probabilities,
                    )
                }),
        };
        self.settle_rows(
            start,
            result.as_ref().map_or(0, |(accepted, _)| accepted + 1),
            inputs.len(),
        )?;
        Ok(result?)
    }
}

impl SpeculativeTarget for QwenModel {
    fn vocabulary_size(&self) -> usize {
        self.config().vocab_size
    }

    fn verify_rows(
        &mut self,
        tokens: &[usize],
        start: usize,
        logits: bool,
        hidden: bool,
        out: &mut crate::VerifyBatchOutput,
    ) -> Result<(), voltasass_runtime::RuntimeError> {
        self.verify_into(tokens, start, logits, hidden, out)
    }
    fn settle_rows(
        &mut self,
        start: usize,
        keep: usize,
        total: usize,
    ) -> Result<(), voltasass_runtime::RuntimeError> {
        let end = start.checked_add(keep).filter(|_| keep <= total).ok_or(
            voltasass_runtime::RuntimeError::InvalidArg("invalid committed prefix"),
        )?;
        self.truncate_kv(end)
    }
}

/// Speculative decoding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeculativeMethod {
    #[default]
    None,
    /// Model-free N-gram / Prompt Lookup Decoding. Searches the prompt + generated
    /// token history for the longest matching suffix in `[min_n, max_n]` and
    /// proposes up to `draft_tokens` continuation tokens.
    Ngram {
        min_n: usize,
        max_n: usize,
        draft_tokens: usize,
    },
    /// Separate smaller draft `QwenModel` proposing `draft_tokens` per verify step.
    DraftModel { draft_tokens: usize },
    /// Built-in MTP (Multi-Token Prediction) modules proposing `draft_tokens` per verify step.
    Mtp { draft_tokens: usize },
}

/// Telemetry counters and throughput metrics for speculative decoding.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    pub draft_tokens: usize,
    pub accepted_tokens: usize,
    pub verify_steps: usize,
    pub generated_tokens: usize,
    pub acceptance_rate: f64,
    pub avg_tokens_per_step: f64,
    pub decode_tok_s: f64,
}

/// Complete output of `generate_speculative`.
#[derive(Debug, Clone)]
pub struct SpeculativeOutput {
    pub tokens: Vec<usize>,
    pub ttft: Duration,
    pub decode_time: Duration,
    pub stats: SpeculativeStats,
}

/// Model-free N-gram / Prompt Lookup proposer.
/// Scans `history` from longest suffix `max_n` down to `min_n` (most recent
/// match first) and returns up to `max_draft` continuation tokens.
pub fn ngram_propose(
    history: &[usize],
    min_n: usize,
    max_n: usize,
    max_draft: usize,
) -> Vec<usize> {
    ngram_continuation(history, min_n, max_n, max_draft).to_vec()
}

fn ngram_continuation(history: &[usize], min_n: usize, max_n: usize, max_draft: usize) -> &[usize] {
    if max_draft == 0 || min_n == 0 || max_n < min_n || history.len() <= min_n {
        return &[];
    }
    let upper = max_n.min(history.len() - 1);
    for n in (min_n..=upper).rev() {
        let pat = &history[history.len() - n..];
        // Scan backwards so the most recent matching context wins.
        for i in (0..history.len() - n).rev() {
            if &history[i..i + n] == pat {
                let start = i + n;
                let avail = history.len() - start;
                let take = avail.min(max_draft);
                if take > 0 {
                    return &history[start..start + take];
                }
            }
        }
    }
    &[]
}

/// Greedy lossless verification: accept the longest matching prefix between
/// `draft` (length `K`) and `target_greedy` (length `K + 1`), returning
/// `(accepted_count, bonus_token)`.
pub fn verify_greedy(draft: &[usize], target_greedy: &[usize]) -> (usize, usize) {
    debug_assert_eq!(target_greedy.len(), draft.len() + 1);
    let mut accepted = 0;
    while accepted < draft.len() && draft[accepted] == target_greedy[accepted] {
        accepted += 1;
    }
    (accepted, target_greedy[accepted])
}

fn sample_from_probs(probs: &[f64], sampler: &mut Sampler) -> usize {
    let mut u = sampler.next_f64();
    let mut last_nonzero = 0usize;
    for (id, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = id;
            if u < p {
                return id;
            }
            u -= p;
        }
    }
    last_nonzero
}

/// Exact Leviathan et al. (2023) lossless rejection sampling for `temperature > 0`.
///
/// - `draft`: `K` candidate tokens proposed by the drafter.
/// - `draft_probs`: `K` normalized probability distributions `q_j` (`[vocab]`).
/// - `target_logits`: `(K + 1) * vocab` logits from `forward_verify_batch_with_logits`.
///
/// Returns `(accepted_count, bonus_token)`.
pub fn verify_stochastic(
    draft: &[usize],
    draft_probs: &[Vec<f64>],
    target_logits: &[f32],
    vocab: usize,
    sampler: &mut Sampler,
) -> Result<(usize, usize), &'static str> {
    verify_distributions(draft, Some(draft_probs), target_logits, vocab, sampler, &mut Vec::new())
}

// A prompt-lookup draft is a point mass at its proposed token.
fn verify_distributions(
    draft: &[usize], distributions: Option<&[Vec<f64>]>, target_logits: &[f32],
    vocab: usize, sampler: &mut Sampler, probs: &mut Vec<f64>,
) -> Result<(usize, usize), &'static str> {
    let k = draft.len();
    if vocab == 0 || distributions.is_some_and(|q| q.len() != k)
        || (k + 1).checked_mul(vocab) != Some(target_logits.len()) {
        return Err("mismatched speculative verification shapes");
    }
    for j in 0..k {
        sampler.probabilities_into(&target_logits[j * vocab..(j + 1) * vocab], probs)?;
        let q = distributions.map(|q| q[j].as_slice());
        let tok = draft[j];
        let q_tok = q.map_or(f64::from(tok < vocab), |row| row.get(tok).copied().unwrap_or(0.));
        let p_tok = probs.get(tok).copied().unwrap_or(0.0);
        let accept_prob = if q_tok <= 0.0 {
            0.0
        } else {
            (p_tok / q_tok).min(1.0)
        };
        if sampler.next_f64() < accept_prob {
            continue;
        }
        // Rejected at position `j`: sample bonus token from norm(max(0, p - q)).
        if q.is_some_and(|row| row.len() < vocab) {
            return Err("short draft probability vector");
        }
        let residual = |v: usize, p: f64| {
            (p - q.map_or_else(|| f64::from(v == tok), |row| row[v])).max(0.)
        };
        let mass = probs.iter().enumerate().map(|(v, &p)| residual(v, p)).sum::<f64>();
        if mass > 0. {
            for (v, p) in probs.iter_mut().enumerate() {
                *p = residual(v, *p) / mass;
            }
        }
        let bonus = sample_from_probs(probs, sampler);
        return Ok((j, bonus));
    }
    // All `K` draft tokens accepted: sample bonus token from position `K`.
    let bonus = sampler.sample(&target_logits[k * vocab..(k + 1) * vocab])?;
    Ok((k, bonus))
}

/// Per-request controller. Power-of-two growth limits the number of verify shapes.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    max: usize,
    width: usize,
    acceptance: Option<f64>,
}
impl AdaptiveDraftController {
    pub fn new(max_draft: usize) -> Self {
        Self {
            max: max_draft.max(1),
            width: 1,
            acceptance: None,
        }
    }
    pub fn draft_tokens(&self) -> usize {
        self.width
    }
    pub fn observe(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let sample = accepted.min(proposed) as f64 / proposed as f64;
        let ema = self.acceptance.map_or(sample, |old| 0.5 * (old + sample));
        self.acceptance = Some(ema);
        if ema >= 0.75 {
            self.width = self.width.saturating_mul(2).min(self.max);
        } else if ema <= 0.35 {
            self.width = 1;
        }
    }
}
/// Run end-to-end speculative generation (prefill + speculative decode loop).
pub fn generate_speculative(
    target: &mut QwenModel,
    draft_model: Option<&mut QwenModel>,
    prompt: &[usize],
    max_tokens: usize,
    method: SpeculativeMethod,
    sampler: Sampler,
) -> Result<SpeculativeOutput, Box<dyn Error>> {
    generate_speculative_with_controller(target, draft_model, prompt, max_tokens, method, sampler, None)
}

pub fn generate_speculative_with_controller(
    target: &mut QwenModel,
    draft_model: Option<&mut QwenModel>,
    prompt: &[usize],
    max_tokens: usize,
    method: SpeculativeMethod,
    sampler: Sampler,
    controller: Option<&mut AdaptiveDraftController>,
) -> Result<SpeculativeOutput, Box<dyn Error>> {
    generate_with_callback(
        target,
        draft_model,
        prompt,
        max_tokens,
        method,
        sampler,
        controller,
        |_| Ok(true),
    )
}

pub(crate) fn generate_with_callback(
    target: &mut QwenModel,
    mut draft_model: Option<&mut QwenModel>,
    prompt: &[usize],
    max_tokens: usize,
    method: SpeculativeMethod,
    mut sampler: Sampler,
    mut controller: Option<&mut AdaptiveDraftController>,
    mut on_token: impl FnMut(usize) -> Result<bool, Box<dyn Error>>,
) -> Result<SpeculativeOutput, Box<dyn Error>> {
    sampler.validate()?;
    if prompt.is_empty()
        || max_tokens == 0
        || prompt
            .len()
            .checked_add(max_tokens - 1)
            .is_none_or(|n| n > target.config().max_seq_len)
    {
        return Err("empty prompt, zero max_tokens, or insufficient target KV capacity".into());
    }
    if let SpeculativeMethod::DraftModel { .. } = method {
        let dm = draft_model
            .as_deref()
            .ok_or("SpeculativeMethod::DraftModel requires a draft QwenModel")?;
        if prompt.len() + max_tokens - 1 > dm.config().max_seq_len {
            return Err("insufficient draft model KV capacity".into());
        }
        if dm.config().vocab_size != target.config().vocab_size {
            return Err("draft and target models must share vocabulary size".into());
        }
    }
    if matches!(method, SpeculativeMethod::Mtp { .. }) && target.num_mtp_layers() == 0 {
        return Err("SpeculativeMethod::Mtp requires a model with MTP modules".into());
    }

    let greedy = sampler.temperature == 0.0;
    let h = target.config().layer.hidden_size;
    let prompt_u32: Vec<u32> = prompt
        .iter()
        .copied()
        .map(u32::try_from)
        .collect::<Result<Vec<_>, _>>()?;

    // 1. Prefill target (and draft model if applicable).
    let t_prefill = std::time::Instant::now();
    let first = if greedy {
        target.prefill_tokens(&prompt_u32)? as usize
    } else {
        sampler.sample(&target.prefill_logits(&prompt_u32)?)?
    };
    let ttft = t_prefill.elapsed();

    let mut last_hidden = if matches!(method, SpeculativeMethod::Mtp { .. }) {
        target.reset_mtp_prefixes()?;
        target.current_hidden()?
    } else {
        Vec::new()
    };

    if let (SpeculativeMethod::DraftModel { .. }, Some(dm)) = (method, draft_model.as_deref_mut()) {
        let _ = dm.prefill_tokens(&prompt_u32)?;
    }

    let mut out = Vec::with_capacity(max_tokens);
    out.push(first);
    let mut history = Vec::new();
    if matches!(method, SpeculativeMethod::Ngram { .. }) {
        history.reserve(prompt.len() + max_tokens);
        history.extend_from_slice(prompt);
        history.push(first);
    }

    let mut pos = prompt.len();
    let mut stats = SpeculativeStats::default();
    let mut draft_needs_sync: Option<(usize, usize)> = None;

    let mut verify_in = Vec::new();
    let mut vout = crate::VerifyBatchOutput::default();
    let mut target_probs = Vec::new();
    let mut mtp_prefixes = Vec::new();
    // 2. Speculative decode loop.
    let t_decode = std::time::Instant::now();
    let mut delivered = 0;
    'decode: loop {
        while delivered < out.len() {
            let id = out[delivered];
            delivered += 1;
            if !on_token(id)? {
                if delivered < out.len() {
                    out.truncate(delivered);
                    target.truncate_kv(prompt.len() + delivered - 1)?;
                }
                break 'decode;
            }
        }
        if out.len() == max_tokens {
            break;
        }
        let remaining = max_tokens - out.len();
        let max_k = (remaining - 1).min(target.config().max_seq_len.saturating_sub(pos + 1));
        let max_k = controller.as_deref().map_or(max_k, |c| max_k.min(c.draft_tokens()));
        let last_token = *out.last().unwrap();

        if matches!(method, SpeculativeMethod::Mtp { .. }) {
            mtp_prefixes.clear();
            mtp_prefixes.extend((0..target.num_mtp_layers()).map(|i| target.mtp_kv_prefix(i)));
        }
        let (draft_tokens, draft_probs): (std::borrow::Cow<'_, [usize]>, Vec<Vec<f64>>) = if max_k == 0 {
            (std::borrow::Cow::Borrowed(&[][..]), Vec::new())
        } else {
            match method {
                SpeculativeMethod::None => (std::borrow::Cow::Borrowed(&[][..]), Vec::new()),
                SpeculativeMethod::Ngram {
                    min_n,
                    max_n,
                    draft_tokens: k,
                } => {
                    let proposed = ngram_continuation(&history, min_n, max_n, k.min(max_k));
                    (proposed.into(), Vec::new())
                }
                SpeculativeMethod::DraftModel { draft_tokens: k } => {
                    let dm = draft_model.as_deref_mut().unwrap();
                    if let Some((tok, sync_pos)) = draft_needs_sync.take() {
                        if greedy {
                            // Advance the pending draft token through its Replay Graph.
                            dm.forward_greedy(tok, sync_pos)?;
                        } else {
                            dm.forward_hidden(tok, sync_pos)?;
                        }
                    }
                    dm.truncate_kv(pos)?;
                    let steps = k.min(max_k);
                    let mut d_toks = Vec::with_capacity(steps);
                    let mut d_probs = Vec::with_capacity(if greedy { 0 } else { steps });
                    let mut cur = last_token;
                    for step in 0..steps {
                        if greedy {
                            let next = dm.forward_greedy(cur, pos + step)?;
                            d_toks.push(next);
                            cur = next;
                        } else {
                            let logits = dm.forward_token(cur, pos + step)?;
                            let q = sampler.probabilities(&logits)?;
                            let next = sample_from_probs(&q, &mut sampler);
                            d_toks.push(next);
                            d_probs.push(q);
                            cur = next;
                        }
                    }
                    (d_toks.into(), d_probs)
                }
                SpeculativeMethod::Mtp { draft_tokens: k } => {
                    let steps = k.min(max_k);
                    if greedy {
                        let d_toks = target.draft_mtp(&last_hidden, last_token, pos, steps)?;
                        (d_toks.into(), Vec::new())
                    } else {
                        let num_mtp = target.num_mtp_layers();
                        let mut d_toks = Vec::with_capacity(steps);
                        let mut d_probs = Vec::with_capacity(steps);
                        let mut cur_tok = last_token;
                        let mut cur_hidden = std::mem::take(&mut last_hidden);
                        for step in 0..steps {
                            let mtp_idx = step % num_mtp;
                            let mtp_pos = (pos + step).min(target.mtp_kv_prefix(mtp_idx));
                            if mtp_pos >= target.config().max_seq_len {
                                break;
                            }
                            let (next_h, logits) =
                                target.mtp_step_probe(mtp_idx, &cur_hidden, cur_tok, mtp_pos)?;
                            let q = sampler.probabilities(&logits)?;
                            let next_tok = sample_from_probs(&q, &mut sampler);
                            d_toks.push(next_tok);
                            d_probs.push(q);
                            cur_tok = next_tok;
                            cur_hidden = next_h;
                        }
                        (d_toks.into(), d_probs)
                    }
                }
            }
        };

        if draft_tokens.is_empty() {
            // Standard 1-token target step (preserves CUDA Graph fast path).
            let next = if greedy {
                target.forward_greedy(last_token, pos)?
            } else {
                sampler.sample(&target.forward_token(last_token, pos)?)?
            };
            if matches!(method, SpeculativeMethod::Mtp { .. }) {
                last_hidden = target.current_hidden()?;
            }
            out.push(next);
            if !history.is_empty() { history.push(next); }
            pos += 1;
            stats.verify_steps += 1;
            continue;
        }

        let k = draft_tokens.len();
        verify_in.clear();
        verify_in.reserve(k + 1);
        verify_in.push(last_token);
        verify_in.extend_from_slice(&draft_tokens);

        let distributions =
            (!matches!(method, SpeculativeMethod::Ngram { .. })).then_some(draft_probs.as_slice());
        let mode = if greedy {
            VerificationMode::Greedy
        } else {
            VerificationMode::Stochastic {
                sampler: &mut sampler,
                draft_probabilities: distributions,
                probabilities: &mut target_probs,
            }
        };
        let (accepted, bonus) = target.verify_proposal(
            &verify_in,
            pos,
            matches!(method, SpeculativeMethod::Mtp { .. }),
            mode,
            &mut vout,
        )?;
        let draft_tokens = &verify_in[1..];

        if let Some(c) = controller.as_deref_mut() { c.observe(accepted, k); }
        stats.draft_tokens += k;
        stats.accepted_tokens += accepted;
        stats.verify_steps += 1;

        for &tok in &draft_tokens[..accepted] {
            if out.len() < max_tokens {
                out.push(tok);
                if !history.is_empty() { history.push(tok); }
            }
        }
        if out.len() < max_tokens {
            out.push(bonus);
            if !history.is_empty() { history.push(bonus); }
        }

        let new_pos = pos + 1 + accepted;

        if matches!(method, SpeculativeMethod::Mtp { .. }) {
            target.settle_mtp(&mtp_prefixes, pos, (accepted+1).min(k))?;
            last_hidden.clear();
            last_hidden.extend_from_slice(&vout.hidden_states[accepted * h..(accepted + 1) * h]);
        }
        if let (SpeculativeMethod::DraftModel { .. }, Some(dm)) =
            (method, draft_model.as_deref_mut())
        {
            if accepted < k {
                dm.truncate_kv(new_pos)?;
            } else {
                // Draft fed `last_token` at `pos` and `draft_tokens[0..k-1]` at `pos+1..pos+k-1`.
                // `draft_tokens[k-1]` still needs to be fed at `pos + k` before the next step.
                draft_needs_sync = Some((draft_tokens[k - 1], pos + k));
            }
        }
        pos = new_pos;
    }
    let decode_time = t_decode.elapsed();

    let decoded_after_prefill = out.len().saturating_sub(1);
    stats.generated_tokens = out.len();
    stats.acceptance_rate = if stats.draft_tokens == 0 {
        0.0
    } else {
        stats.accepted_tokens as f64 / stats.draft_tokens as f64
    };
    stats.avg_tokens_per_step = if stats.verify_steps == 0 {
        0.0
    } else {
        decoded_after_prefill as f64 / stats.verify_steps as f64
    };
    stats.decode_tok_s = if decoded_after_prefill == 0 || decode_time.as_secs_f64() == 0.0 {
        0.0
    } else {
        decoded_after_prefill as f64 / decode_time.as_secs_f64()
    };

    Ok(SpeculativeOutput {
        tokens: out,
        ttft,
        decode_time,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_finds_longest_most_recent_match() {
        let hist = vec![1, 2, 3, 4, 5, 9, 1, 2, 3, 7, 8, 1, 2, 3];
        // Most recent match of [1, 2, 3] is at index 6 -> followed by [7, 8, 1, 2].
        assert_eq!(ngram_propose(&hist, 2, 5, 4), vec![7, 8, 1, 2]);
        assert_eq!(ngram_propose(&hist, 2, 5, 2), vec![7, 8]);
        assert_eq!(ngram_propose(&[10, 20, 30], 2, 4, 3), Vec::<usize>::new());
    }

    #[test]
    fn greedy_verify_all_cases() {
        assert_eq!(verify_greedy(&[5, 6, 7], &[5, 6, 7, 8]), (3, 8));
        assert_eq!(verify_greedy(&[5, 6, 7], &[5, 9, 7, 8]), (1, 9));
        assert_eq!(verify_greedy(&[5, 6, 7], &[4, 6, 7, 8]), (0, 4));
    }
}
