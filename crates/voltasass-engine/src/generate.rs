//! Stateful streaming generation. The exclusive model borrow prevents callers
//! from mutating KV behind the session's token ledger.
use crate::{sampling::Sampler, tokenizer::Tokenizer, QwenModel};
use std::{collections::HashSet, error::Error};
type R<T> = Result<T, Box<dyn Error>>;

/// Supply an external tokenizer's raw token vocabulary when a checkpoint
/// does not use the built-in byte-level BPE tokenizer.
pub trait TokenBytes {
    fn token_bytes(&self, id: usize) -> Result<&[u8], Box<dyn Error>>;
}
impl TokenBytes for Tokenizer {
    fn token_bytes(&self, id: usize) -> R<&[u8]> {
        Tokenizer::token_bytes(self, id)
    }
}

#[derive(Clone, Debug)]
pub struct GenerateParams {
    pub sampler: Sampler,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    /// Additional EOS IDs, unioned with config.json.
    pub eos_token_ids: Vec<usize>,
    pub stop_sequences: Vec<String>,
}
impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            sampler: Sampler::default(),
            repetition_penalty: 1.,
            max_tokens: 128,
            eos_token_ids: vec![],
            stop_sequences: vec![],
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum StopReason {
    Eos(usize),
    StopSequence,
    MaxTokens,
    Cancelled,
}
#[derive(Debug)]
pub struct Generation {
    /// Sampled IDs excluding EOS. A string stop can fall inside the final token.
    pub tokens: Vec<usize>,
    pub reason: StopReason,
    pub reused: usize,
    pub prefilled: usize,
}

fn penalize(logits: &mut [f32], seen: &HashSet<usize>, penalty: f32) {
    if penalty == 1. {
        return;
    }
    for &id in seen {
        let l = &mut logits[id];
        if *l < 0. {
            *l *= penalty;
        } else {
            *l /= penalty;
        }
    }
}
/// Keep only incomplete UTF-8 and a possible stop-sequence prefix. Lossy
/// replacement is applied only to definitively invalid bytes or at EOF.
#[derive(Default)]
struct TextStream {
    pending: Vec<u8>,
}
impl TextStream {
    fn verified_token(
        &mut self,
        tokenizer: &dyn TokenBytes,
        id: usize,
        eos: &[usize],
        stops: &[String],
        delta: &mut impl FnMut(&str) -> bool,
    ) -> R<Option<StopReason>> {
        if eos.contains(&id) {
            return Ok(Some(StopReason::Eos(id)));
        }
        Ok(self.emit(tokenizer.token_bytes(id)?, stops, false, delta))
    }

    fn emit(
        &mut self,
        bytes: &[u8],
        stops: &[String],
        eof: bool,
        cb: &mut impl FnMut(&str) -> bool,
    ) -> Option<StopReason> {
        self.pending.extend(bytes);
        let b = &self.pending;
        let hit = stops
            .iter()
            .filter_map(|s| b.windows(s.len()).position(|w| w == s.as_bytes()))
            .min();
        let mut end = hit.unwrap_or(b.len());
        if hit.is_none() && !eof {
            let hold = stops
                .iter()
                .map(|s| {
                    (1..=b.len().min(s.len() - 1))
                        .rev()
                        .find(|&n| b.ends_with(&s.as_bytes()[..n]))
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            end -= hold;
            // An invalid byte can precede an incomplete sequence. Walk all
            // errors rather than assuming the first UTF-8 error is the tail.
            let mut start = 0;
            while let Err(e) = std::str::from_utf8(&b[start..end]) {
                start += e.valid_up_to();
                match e.error_len() {
                    Some(n) => start += n,
                    None => {
                        end = start;
                        break;
                    }
                }
            }
        }
        if end > 0 && !cb(&String::from_utf8_lossy(&b[..end])) {
            return Some(StopReason::Cancelled);
        }
        self.pending.drain(..end);
        hit.map(|_| StopReason::StopSequence)
    }
}
/// Stream verified prompt-lookup tokens using the same UTF-8 and stop buffering as a session.
pub fn generate_ngram_stream(
    model: &mut QwenModel,
    tokenizer: &dyn TokenBytes,
    prompt: &[usize],
    params: &GenerateParams,
    draft_tokens: usize,
    mut delta: impl FnMut(&str) -> bool,
) -> R<(Generation, crate::SpeculativeStats)> {
    if params.stop_sequences.iter().any(String::is_empty) || params.repetition_penalty != 1. {
        return Err("invalid stop sequence or unsupported N-gram repetition penalty".into());
    }
    let mut eos = model.config().eos_token_ids.clone();
    eos.extend_from_slice(&params.eos_token_ids);
    let mut stream = TextStream::default();
    let mut reason = StopReason::MaxTokens;
    let mut out = crate::speculative::generate_with_callback(
        model,
        None,
        prompt,
        params.max_tokens,
        crate::SpeculativeMethod::Ngram {
            min_n: 1,
            max_n: 4,
            draft_tokens,
        },
        params.sampler,
        None,
        |id| {
            if let Some(stop) =
                stream.verified_token(tokenizer, id, &eos, &params.stop_sequences, &mut delta)?
            {
                reason = stop;
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if matches!(reason, StopReason::Eos(_)) {
        out.tokens.pop();
    }
    if matches!(reason, StopReason::Eos(_) | StopReason::MaxTokens) {
        if let Some(stop) = stream.emit(&[], &params.stop_sequences, true, &mut delta) {
            reason = stop;
        }
    }
    let generation = Generation {
        tokens: out.tokens,
        reason,
        reused: 0,
        prefilled: prompt.len(),
    };
    Ok((generation, out.stats))
}

pub struct Session<'a> {
    model: &'a mut QwenModel,
    tokenizer: &'a dyn TokenBytes,
    committed: Vec<usize>,
    // Offsets index packed host snapshots. A missing snapshot denotes a greedy
    // decode position whose hidden state can be restored by replaying that token.
    snapshots: Vec<Option<usize>>,
    residuals: Vec<f32>,
}
impl<'a> Session<'a> {
    pub fn new(model: &'a mut QwenModel, tokenizer: &'a dyn TokenBytes) -> Self {
        Self {
            model,
            tokenizer,
            committed: Vec::new(),
            snapshots: Vec::new(),
            residuals: Vec::new(),
        }
    }
    pub fn committed_tokens(&self) -> &[usize] {
        &self.committed
    }
    fn commit(&mut self, id: usize) -> R<()> {
        let h = self.model.config().layer.hidden_size;
        let n = self.committed.len();
        self.model.forward_hidden(id, n)?;
        let offset = self.residuals.len();
        self.residuals.resize(offset + h, 0.);
        if let Err(error) = self.model.copy_hidden(&mut self.residuals[offset..]) {
            self.residuals.truncate(offset);
            return Err(error.into());
        }
        self.snapshots.push(Some(offset));
        self.committed.push(id);
        Ok(())
    }
    /// Return false from the callback to cancel immediately. EOS and matched
    /// stop strings are never emitted. Only tokens actually forwarded appear
    /// in `committed_tokens`, not the final sampled prediction.
    pub fn generate_stream(
        &mut self,
        prompt_tokens: &[usize],
        params: &GenerateParams,
        mut delta: impl FnMut(&str) -> bool,
    ) -> R<Generation> {
        let cfg = self.model.config();
        params.sampler.validate()?;
        if !params.repetition_penalty.is_finite()
            || params.repetition_penalty < 1.
            || params.stop_sequences.iter().any(String::is_empty)
        {
            return Err("invalid repetition penalty or empty stop sequence".into());
        }
        if prompt_tokens.is_empty()
            || prompt_tokens
                .len()
                .checked_add(params.max_tokens.saturating_sub(1))
                .is_none_or(|n| n > cfg.max_seq_len)
            || prompt_tokens
                .iter()
                .chain(&params.eos_token_ids)
                .any(|&id| id >= cfg.vocab_size)
        {
            return Err("empty, out-of-vocabulary or oversized generation request".into());
        }
        let eos: HashSet<_> = cfg
            .eos_token_ids
            .iter()
            .chain(&params.eos_token_ids)
            .copied()
            .collect();
        let h = cfg.layer.hidden_size;
        let reused = self
            .committed
            .iter()
            .zip(prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        self.committed.truncate(reused);
        self.snapshots.truncate(reused);
        self.residuals.truncate(self.snapshots.iter().rev().flatten().next().map_or(0, |&off| off + h));
        let mut next_greedy = None;
        if reused == 0 {
            let ids = prompt_tokens
                .iter()
                .map(|&id| id as u32)
                .collect::<Vec<_>>();
            self.residuals.resize(ids.len() * h, 0.);
            self.model
                .prefill_history(&ids, Some(&mut self.residuals))?;
            self.snapshots.extend((0..ids.len()).map(|i| Some(i * h)));
            self.committed.extend_from_slice(prompt_tokens);
        } else {
            for &id in &prompt_tokens[reused..] {
                self.commit(id)?;
            }
            if reused == prompt_tokens.len() && params.max_tokens > 0 {
                if let Some(offset) = self.snapshots[reused - 1] {
                    self.model.restore_hidden(&self.residuals[offset..offset + h])?;
                } else {
                    let pos = reused - 1;
                    next_greedy = Some(self.model.forward_greedy(self.committed[pos], pos)?);
                }
            }
        }
        let mut sampler = params.sampler;
        let mut seen: HashSet<_> = prompt_tokens.iter().copied().collect();
        let mut result = Generation {
            tokens: vec![],
            reason: StopReason::MaxTokens,
            reused,
            prefilled: prompt_tokens.len() - reused,
        };
        let mut stream = TextStream::default();
        let greedy = sampler.temperature == 0. && params.repetition_penalty == 1.;
        for step in 0..params.max_tokens {
            let id = if greedy {
                match next_greedy.take() {
                    Some(id) => id,
                    None => self.model.select_greedy()?,
                }
            } else {
                let mut logits = self.model.current_logits()?;
                penalize(&mut logits, &seen, params.repetition_penalty);
                sampler.sample(&logits)?
            };
            if eos.contains(&id) {
                result.reason = StopReason::Eos(id);
                break;
            }
            result.tokens.push(id);
            if let Some(reason) = stream.emit(
                self.tokenizer.token_bytes(id)?,
                &params.stop_sequences,
                false,
                &mut delta,
            ) {
                result.reason = reason;
                return Ok(result);
            }
            if step + 1 < params.max_tokens {
                if greedy {
                    next_greedy = Some(self.model.forward_greedy(id, self.committed.len())?);
                    self.committed.push(id);
                    self.snapshots.push(None);
                } else {
                    self.commit(id)?;
                    seen.insert(id);
                }
            }
        }
        if let Some(reason) = stream.emit(&[], &params.stop_sequences, true, &mut delta) {
            result.reason = reason;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn japanese_byte_tokens_and_stop_trimming() {
        for stop in ["\nUser:", "<|im_end|>", "終了"] {
            let input = format!("日本語🍣 English{stop}ignored");
            for width in 1..=input.len() {
                let mut stream = TextStream::default();
                let mut text = String::new();
                let reason = input.as_bytes().chunks(width).find_map(|piece| {
                    stream.emit(piece, &[stop.into()], false, &mut |s| {
                        text.push_str(s);
                        true
                    })
                });
                assert_eq!(reason, Some(StopReason::StopSequence));
                assert_eq!(text, "日本語🍣 English");
            }
        }
    }
    #[test]
    fn verified_tokens_emit_before_stopping() {
        struct Pieces;
        impl TokenBytes for Pieces {
            fn token_bytes(&self, id: usize) -> R<&[u8]> {
                Ok([&b"go"[..], b"ST", b"OPtail"][id])
            }
        }
        for (ids, expected, reason) in [
            (vec![0, 3, 99], "go", StopReason::Eos(3)),
            (vec![0, 1, 2, 99], "go", StopReason::StopSequence),
        ] {
            let mut text = String::new();
            let mut stream = TextStream::default();
            let hit = ids.into_iter().find_map(|id| {
                let stop = stream
                    .verified_token(&Pieces, id, &[3], &["STOP".into()], &mut |s| {
                        text.push_str(s);
                        true
                    })
                    .unwrap();
                assert_eq!(text, expected);
                stop
            });
            assert_eq!(hit, Some(reason));
        }
        assert_eq!(
            TextStream::default()
                .verified_token(&Pieces, 0, &[], &[], &mut |_| false)
                .unwrap(),
            Some(StopReason::Cancelled)
        );
    }
    #[test]
    fn penalty_changes_sign_correctly() {
        let mut l = [2., -3., 1.5];
        penalize(&mut l, &HashSet::from([0, 1]), 2.);
        assert_eq!(l, [1., -6., 1.5]);
        assert_eq!(Sampler::default().sample(&l), Ok(2));
    }
}
