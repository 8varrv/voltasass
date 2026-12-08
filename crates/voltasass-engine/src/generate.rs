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
fn first_stop(b: &[u8], stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|s| b.windows(s.len()).position(|w| w == s.as_bytes()))
        .min()
}

fn stop_prefix_lengths<'a>(bytes: &'a [u8], stop: &'a str) -> impl Iterator<Item = usize> + 'a {
    (1..=bytes.len().min(stop.len() - 1))
        .rev()
        .filter(|&n| bytes.ends_with(&stop.as_bytes()[..n]))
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
        let hit = first_stop(b, stops);
        let mut end = hit.unwrap_or(b.len());
        if hit.is_none() && !eof {
            let hold = stops
                .iter()
                .filter_map(|s| stop_prefix_lengths(b, s).next())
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
        if hit.is_some() {
            self.pending.clear();
        } else {
            self.pending.drain(..end);
        }
        hit.map(|_| StopReason::StopSequence)
    }
}
/// Optional facilities for one generation. The base sampler in GenerateParams
/// supplies temperature and seed for both sampling paths.
#[derive(Default)]
pub struct GenerateOptions<'a> {
    pub advanced: Option<crate::sampling::SamplingParams>,
    /// Applies to the generated text before tag parsing. EOS requires a complete
    /// match. A length cap or string stop leaving an incomplete match returns an error.
    pub constraint: Option<&'a dyn crate::structured::LogitConstraint>,
    pub parse_reasoning: bool,
    pub parse_tool_calls: bool,
}

#[derive(Debug)]
pub enum GenerationEvent<'a> {
    Content(&'a str),
    Reasoning(&'a str),
    ToolCall(crate::structured::ParsedToolCall),
    /// Pre-truncation log probabilities after applying constraints and penalties.
    Logprobs(crate::structured::TokenLogprob),
}

fn options_parser(reasoning: bool, tools: bool) -> Option<crate::structured::TaggedStream> {
    (reasoning || tools).then(|| {
        crate::structured::TaggedStream::new(
            reasoning.then(|| ("<think>".into(), "</think>".into())),
            tools.then(|| ("<tool_call>".into(), "</tool_call>".into())),
        )
    })
}

struct ConstraintMask<'a> {
    rule: &'a dyn crate::structured::LogitConstraint,
    text: String,
    pending: Vec<u8>,
    tokens: Vec<&'a str>,
    pieces: Vec<Option<&'a [u8]>>,
    exceptional: Vec<usize>,
    saved: Vec<f32>,
    boundaries: Option<Vec<u32>>,
    scratch: Vec<u8>,
}

impl<'a> ConstraintMask<'a> {
    fn new(
        rule: &'a dyn crate::structured::LogitConstraint,
        tokenizer: &'a dyn TokenBytes,
        vocab: usize,
        eos: &HashSet<usize>,
        stops: &[String],
    ) -> Self {
        let mut mask = Self {
            rule,
            text: String::new(),
            pending: Vec::new(),
            tokens: Vec::with_capacity(vocab),
            pieces: Vec::with_capacity(vocab),
            exceptional: Vec::new(),
            saved: Vec::new(),
            scratch: Vec::new(),
            boundaries: rule.non_ascii_boundaries(),
        };
        if let Some(bounds) = &mut mask.boundaries {
            bounds.sort_unstable();
            bounds.dedup();
        }
        for id in 0..vocab {
            // Some checkpoints pad the logits beyond the tokenizer vocabulary.
            let piece = (!eos.contains(&id))
                .then(|| tokenizer.token_bytes(id).ok())
                .flatten();
            let token = piece
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("");
            // With no held bytes, a token needs stop-aware validation only if
            // it can contain or begin a stop marker.
            if token.is_empty()
                || stops
                    .iter()
                    .any(|stop| token.as_bytes().contains(&stop.as_bytes()[0]))
            {
                mask.exceptional.push(id);
            }
            mask.tokens.push(token);
            mask.pieces.push(piece);
        }
        mask
    }

    fn allows_bytes(&mut self, piece: &[u8]) -> bool {
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.pending);
        self.scratch.extend_from_slice(piece);
        let old_len = self.text.len();
        let valid = match std::str::from_utf8(&self.scratch) {
            Ok(s) => {
                self.text.push_str(s);
                self.rule.is_prefix_valid(&self.text)
            }
            Err(e) if e.error_len().is_none() => {
                let (head, tail) = self.scratch.split_at(e.valid_up_to());
                self.text.push_str(std::str::from_utf8(head).unwrap());
                let width = tail[0].leading_ones() as usize;
                let initial = u32::from(tail[0] & (0x7f >> width));
                let value = tail[1..]
                    .iter()
                    .fold(initial, |v, b| (v << 6) | u32::from(b & 63));
                let shift = 6 * (width - tail.len());
                let lo = (value << shift).max([0, 0, 0x80, 0x800, 0x10000][width]);
                let hi = (((value + 1) << shift) - 1).min(0x10ffff);
                let mut probe = |n| {
                    let Some(ch) = char::from_u32(n) else {
                        return false;
                    };
                    self.text.push(ch);
                    let ok = self.rule.is_prefix_valid(&self.text);
                    self.text.pop();
                    ok
                };
                if lo > hi {
                    false
                } else if let Some(bounds) = &self.boundaries {
                    // UTF-8 prefix ranges can straddle the surrogate gap.
                    probe(lo)
                        || (lo <= 0xe000 && 0xe000 <= hi && probe(0xe000))
                        || bounds[bounds.partition_point(|&x| x <= lo)..]
                            .iter()
                            .take_while(|&&x| x <= hi)
                            .any(|&x| probe(x))
                } else {
                    (lo..=hi).any(probe)
                }
            }
            Err(_) => false,
        };
        self.text.truncate(old_len);
        valid
    }

    fn complete_with_bytes(&mut self, bytes: &[u8]) -> bool {
        let Ok(tail) = std::str::from_utf8(bytes) else {
            return false;
        };
        let old_len = self.text.len();
        self.text.push_str(tail);
        let complete = self.rule.is_complete(&self.text);
        self.text.truncate(old_len);
        complete
    }

    fn allows_before_stop(&mut self, candidate: &[u8], stops: &[String]) -> bool {
        if let Some(end) = first_stop(candidate, stops) {
            return self.complete_with_bytes(&candidate[..end]);
        }
        self.allows_bytes(candidate)
            || stops.iter().any(|s| {
                stop_prefix_lengths(candidate, s)
                    .any(|n| self.complete_with_bytes(&candidate[..candidate.len() - n]))
            })
    }

    fn apply_with_stops(
        &mut self,
        pending: &[u8],
        stops: &[String],
        eos: &HashSet<usize>,
        logits: &mut [f32],
    ) {
        let mut candidate = pending.to_vec();
        let eos_allowed = self.complete_with_bytes(pending);
        for (id, logit) in logits.iter_mut().enumerate() {
            if !logit.is_finite() {
                continue;
            }
            let valid = if eos.contains(&id) {
                eos_allowed
            } else if let Some(piece) = self.pieces[id] {
                candidate.truncate(pending.len());
                candidate.extend_from_slice(piece);
                self.allows_before_stop(&candidate, stops)
            } else {
                false
            };
            if !valid {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn apply(&mut self, eos: &HashSet<usize>, stops: &[String], logits: &mut [f32]) {
        let complete = self.pending.is_empty() && self.rule.is_complete(&self.text);
        if self.pending.is_empty() {
            // Save exceptional logits, including EOS, from the text-only mask.
            self.saved.clear();
            self.saved
                .extend(self.exceptional.iter().map(|&id| logits[id]));
            self.rule.mask_logits(&self.text, &self.tokens, logits);
            for i in 0..self.exceptional.len() {
                let id = self.exceptional[i];
                logits[id] = self.saved[i];
                if logits[id].is_finite()
                    && !(if eos.contains(&id) {
                        complete
                    } else {
                        self.pieces[id].is_some_and(|b| self.allows_before_stop(b, stops))
                    })
                {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
        } else {
            for (id, l) in logits.iter_mut().enumerate() {
                if l.is_finite()
                    && !self.pieces[id].is_some_and(|b| {
                        b.is_empty()
                            || (matches!(b.first(), Some(0x80..=0xbf)) && self.allows_bytes(b))
                    })
                {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }

    fn accept(&mut self, id: usize) {
        let bytes = self.pieces[id].unwrap();
        if self.pending.is_empty() && !self.tokens[id].is_empty() {
            self.text.push_str(self.tokens[id]);
            return;
        }
        self.pending.extend_from_slice(bytes);
        let end = std::str::from_utf8(&self.pending).map_or_else(|e| e.valid_up_to(), str::len);
        self.text
            .push_str(std::str::from_utf8(&self.pending[..end]).unwrap());
        self.pending.drain(..end);
    }
}

/// Request-local logits-to-events decoder shared by Session and CPU model
/// backends. Call step once per prediction, then finish on EOS or a length cap.
/// A callback returning false ends the request immediately.
pub struct GenerationDecoder<'a> {
    tokenizer: &'a dyn TokenBytes,
    params: &'a GenerateParams,
    vocab: usize,
    eos: HashSet<usize>,
    sampler: Sampler,
    advanced: Option<crate::sampling::AdvancedSampler>,
    report_probs: bool,
    mask: Option<ConstraintMask<'a>>,
    seen: HashSet<usize>,
    stream: TextStream,
    parser: Option<crate::structured::TaggedStream>,
}

impl<'a> GenerationDecoder<'a> {
    pub fn new(
        tokenizer: &'a dyn TokenBytes,
        vocab: usize,
        model_eos: &[usize],
        prompt: &[usize],
        params: &'a GenerateParams,
        options: GenerateOptions<'a>,
    ) -> R<Self> {
        params.sampler.validate()?;
        if vocab == 0
            || prompt
                .iter()
                .chain(model_eos)
                .chain(&params.eos_token_ids)
                .any(|&id| id >= vocab)
            || !params.repetition_penalty.is_finite()
            || params.repetition_penalty < 1.
            || params.stop_sequences.iter().any(String::is_empty)
        {
            return Err("invalid decoder parameters".into());
        }
        let eos = model_eos
            .iter()
            .chain(&params.eos_token_ids)
            .copied()
            .collect();
        let report_probs = options
            .advanced
            .as_ref()
            .is_some_and(|a| a.top_logprobs > 0);
        let advanced = options
            .advanced
            .filter(|cfg| cfg.has_filters_or_metadata())
            .map(|cfg| params.sampler.with_advanced(cfg, prompt))
            .transpose()?;
        let mask = options
            .constraint
            .map(|rule| ConstraintMask::new(rule, tokenizer, vocab, &eos, &params.stop_sequences));
        let parser = options_parser(options.parse_reasoning, options.parse_tool_calls);
        Ok(Self {
            tokenizer,
            params,
            vocab,
            eos,
            sampler: params.sampler,
            advanced,
            report_probs,
            mask,
            seen: if params.repetition_penalty == 1. {
                HashSet::new()
            } else {
                prompt.iter().copied().collect()
            },
            stream: TextStream::default(),
            parser,
        })
    }

    /// Returns the sampled ID and any termination reason. The input logits are scratch.
    pub fn step(
        &mut self,
        logits: &mut [f32],
        mut event: impl FnMut(GenerationEvent<'_>) -> bool,
    ) -> R<(usize, Option<StopReason>)> {
        if logits.len() != self.vocab {
            return Err("logits length differs from vocabulary".into());
        }
        if let Some(mask) = &mut self.mask {
            if self.params.stop_sequences.is_empty() || self.stream.pending.is_empty() {
                mask.apply(&self.eos, &self.params.stop_sequences, logits);
            } else {
                mask.apply_with_stops(
                    &self.stream.pending,
                    &self.params.stop_sequences,
                    &self.eos,
                    logits,
                );
            }
            for l in logits.iter_mut() {
                if !l.is_finite() {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        penalize(logits, &self.seen, self.params.repetition_penalty);
        let id = if let Some(sampler) = &mut self.advanced {
            let sample = sampler.sample(logits)?;
            let id = sample.token_id;
            if self.report_probs && !event(GenerationEvent::Logprobs(sample)) {
                return Ok((id, Some(StopReason::Cancelled)));
            }
            id
        } else {
            let id = self.sampler.sample(logits)?;
            if self.mask.is_some() && !logits[id].is_finite() {
                return Err("constraint leaves no finite logits".into());
            }
            id
        };
        if self.eos.contains(&id) {
            return Ok((id, Some(StopReason::Eos(id))));
        }
        if let Some(mask) = &mut self.mask {
            if self.params.stop_sequences.is_empty() {
                mask.accept(id);
            }
        }
        if self.params.repetition_penalty != 1. {
            self.seen.insert(id);
        }
        let bytes = match &self.mask {
            Some(mask) => mask.pieces[id].expect("sampled token passed vocabulary mask"),
            None => self.tokenizer.token_bytes(id)?,
        };
        let reason = self.emit(bytes, false, &mut event);
        if reason == Some(StopReason::StopSequence) {
            self.check_complete()?;
            if !self.flush_tags(&mut event) {
                return Ok((id, Some(StopReason::Cancelled)));
            }
        }
        Ok((id, reason))
    }
    fn emit(
        &mut self,
        bytes: &[u8],
        eof: bool,
        event: &mut impl FnMut(GenerationEvent<'_>) -> bool,
    ) -> Option<StopReason> {
        self.stream
            .emit(bytes, &self.params.stop_sequences, eof, &mut |s| {
                if let Some(mask) = &mut self.mask {
                    if !self.params.stop_sequences.is_empty() {
                        mask.text.push_str(s);
                    }
                }
                match &mut self.parser {
                    Some(p) => p.push(s, |ev| event(ev.into())),
                    None => event(GenerationEvent::Content(s)),
                }
            })
    }
    fn flush_tags(&mut self, event: &mut impl FnMut(GenerationEvent<'_>) -> bool) -> bool {
        self.parser
            .as_mut()
            .is_none_or(|p| p.finish(|ev| event(ev.into())))
    }
    fn check_complete(&self) -> R<()> {
        if let Some(mask) = &self.mask {
            if !mask.pending.is_empty() || !mask.rule.is_complete(&mask.text) {
                return Err("generation stopped before constraint was complete".into());
            }
        }
        Ok(())
    }
    pub fn finish(
        &mut self,
        mut event: impl FnMut(GenerationEvent<'_>) -> bool,
    ) -> R<Option<StopReason>> {
        if self.mask.as_ref().is_some_and(|m| {
            !m.pending.is_empty() || std::str::from_utf8(&self.stream.pending).is_err()
        }) {
            return Err("generation stopped inside a constrained UTF-8 character".into());
        }
        let reason = self.emit(&[], true, &mut event);
        if reason == Some(StopReason::Cancelled) {
            return Ok(reason);
        }
        self.check_complete()?;
        Ok(if self.flush_tags(&mut event) {
            reason
        } else {
            Some(StopReason::Cancelled)
        })
    }
}

impl<'a> From<crate::structured::ParsedEvent<'a>> for GenerationEvent<'a> {
    fn from(ev: crate::structured::ParsedEvent<'a>) -> Self {
        use crate::structured::ParsedEvent;
        match ev {
            ParsedEvent::Reasoning(s) => Self::Reasoning(s),
            ParsedEvent::Content(s) => Self::Content(s),
            ParsedEvent::ToolCall(call) => Self::ToolCall(call),
        }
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
        self.generate_inner::<false>(prompt_tokens, params, None, |ev| match ev {
            GenerationEvent::Content(s) => delta(s),
            _ => unreachable!(),
        })
    }

    pub fn generate_stream_with_options(
        &mut self,
        prompt_tokens: &[usize],
        params: &GenerateParams,
        options: GenerateOptions<'_>,
        mut event: impl FnMut(GenerationEvent<'_>) -> bool,
    ) -> R<Generation> {
        if !options
            .advanced
            .as_ref()
            .is_some_and(|cfg| cfg.has_filters_or_metadata())
            && options.constraint.is_none()
        {
            if let Some(mut parser) =
                options_parser(options.parse_reasoning, options.parse_tool_calls)
            {
                let mut result = self.generate_stream(prompt_tokens, params, |s| {
                    parser.push(s, |ev| event(ev.into()))
                })?;
                if result.reason != StopReason::Cancelled && !parser.finish(|ev| event(ev.into())) {
                    result.reason = StopReason::Cancelled;
                }
                return Ok(result);
            }
            return self.generate_stream(prompt_tokens, params, |s| {
                event(GenerationEvent::Content(s))
            });
        }
        let cfg = self.model.config();
        let decoder = GenerationDecoder::new(
            self.tokenizer,
            cfg.vocab_size,
            &cfg.eos_token_ids,
            prompt_tokens,
            params,
            options,
        )?;
        self.generate_inner::<true>(prompt_tokens, params, Some(decoder), event)
    }

    fn generate_inner<const STRUCTURED: bool>(
        &mut self,
        prompt_tokens: &[usize],
        params: &GenerateParams,
        mut decoder: Option<GenerationDecoder<'_>>,
        mut event: impl FnMut(GenerationEvent<'_>) -> bool,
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
        let greedy =
            !STRUCTURED && params.sampler.temperature == 0. && params.repetition_penalty == 1.;
        let h = cfg.layer.hidden_size;
        let reused = self
            .committed
            .iter()
            .zip(prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        self.committed.truncate(reused);
        self.snapshots.truncate(reused);
        self.residuals.truncate(
            self.snapshots
                .iter()
                .rev()
                .flatten()
                .next()
                .map_or(0, |&off| off + h),
        );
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
                    self.model
                        .restore_hidden(&self.residuals[offset..offset + h])?;
                } else {
                    let pos = reused - 1;
                    if greedy {
                        next_greedy = Some(self.model.forward_greedy(self.committed[pos], pos)?);
                    } else {
                        self.model.forward_hidden(self.committed[pos], pos)?;
                    }
                }
            }
        }
        let mut sampler = params.sampler;
        let mut seen: HashSet<_> = if !STRUCTURED && params.repetition_penalty != 1. {
            prompt_tokens.iter().copied().collect()
        } else {
            HashSet::new()
        };
        let mut result = Generation {
            tokens: vec![],
            reason: StopReason::MaxTokens,
            reused,
            prefilled: prompt_tokens.len() - reused,
        };
        let mut stream = TextStream::default();

        for step in 0..params.max_tokens {
            let mut stop = None;
            let id = if STRUCTURED {
                let (id, reason) = decoder
                    .as_mut()
                    .unwrap()
                    .step(&mut self.model.current_logits()?, &mut event)?;
                stop = reason;
                id
            } else if greedy {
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
                result.reason = stop.unwrap_or(StopReason::Eos(id));
                break;
            }
            result.tokens.push(id);
            if !STRUCTURED {
                stop = stream.emit(
                    self.tokenizer.token_bytes(id)?,
                    &params.stop_sequences,
                    false,
                    &mut |s| event(GenerationEvent::Content(s)),
                );
            }
            if let Some(reason) = stop {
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
                    if !STRUCTURED && params.repetition_penalty != 1. {
                        seen.insert(id);
                    }
                }
            }
        }
        if result.reason == StopReason::Cancelled {
            return Ok(result);
        }
        let tail = if STRUCTURED {
            decoder.as_mut().unwrap().finish(&mut event)?
        } else {
            stream.emit(&[], &params.stop_sequences, true, &mut |s| {
                event(GenerationEvent::Content(s))
            })
        };
        if let Some(reason) = tail {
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
