//! Qwen3 NFC → isolated regex pieces → GPT-2 byte alphabet → ranked BPE.
use crate::{
    safetensors::{json_file, Value},
    unicode::{letter, nfc},
};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    error::Error,
    path::Path,
};
type R<T> = Result<T, Box<dyn Error>>;
pub struct Tokenizer {
    whole_pieces: Option<HashMap<Vec<u8>, usize>>,
    normalize_nfc: bool,
    include_marks: bool,
    number_group: usize,
    byte_ids: [usize; 256],
    decoded: HashMap<usize, Vec<u8>>,
    merges: HashMap<(usize, usize), (usize, usize)>,
    added: [Vec<(String, usize)>; 256],
}
#[derive(Default)]
struct PieceScratch {
    ids: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    heap: BinaryHeap<Reverse<(usize, usize, usize, usize, usize, usize)>>,
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_piece_priority_and_merge_fallback() {
        let mut tokenizer = Tokenizer {
            whole_pieces: Some(HashMap::from([(b" abc".to_vec(), 257)])),
            normalize_nfc: false,
            include_marks: true,
            number_group: 1,
            byte_ids: std::array::from_fn(|i| i),
            decoded: HashMap::new(),
            merges: HashMap::from([((b'a' as usize, b'b' as usize), (0, 256))]),
            added: std::array::from_fn(|_| Vec::new()),
        };
        assert_eq!(tokenizer.encode(" abc ab"), [257, 32, 256]);
        tokenizer.whole_pieces = None;
        assert_eq!(tokenizer.encode(" abc"), [32, 256, 99]);
    }

    #[test]
    fn qwen4_checkpoint_whole_pieces() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-IQ4_XS.gguf");
        if !path.exists() {
            return;
        }
        let gguf = voltasass_gguf::reader::Gguf::open(path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tokenizer.encode(" Kaffee"), [196502]);
        assert_eq!(tokenizer.encode(" terdapat"), [172420]);
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &voltasass_gguf::reader::Gguf) -> R<Self> {
        use voltasass_gguf::reader::Value as Meta;
        let t = g.tokenizer();
        let tokens = t.tokens.ok_or("missing embedded vocabulary")?;
        let merges = t.merges.ok_or("missing embedded merges")?;
        let Some(Meta::Array { values: types, .. }) = g.metadata.get("tokenizer.ggml.token_type")
        else {
            return Err("missing token types".into());
        };
        if types.len() != tokens.len()
            || !matches!((g.metadata.get("tokenizer.ggml.pre"), t.bos_token_id),
                (Some(Meta::String(pre)), bos) if pre == "qwen35" && bos == Some(248044)
                    || pre == "qwen4" && bos.is_none())
            || t.eos_token_id != Some(248046)
        {
            return Err("unsupported embedded Qwen tokenizer".into());
        }
        let mut vocab = std::collections::BTreeMap::new();
        let mut added = Vec::new();
        for (i, (s, kind)) in tokens.iter().zip(types).enumerate() {
            let id = Value::Scalar(i.to_string());
            if matches!(kind, Meta::I32(1) | Meta::U32(1)) {
                if vocab.insert(s.clone(), id).is_some() {
                    return Err("duplicate vocabulary token".into());
                }
            } else {
                added.push(Value::Obj(
                    [("id".into(), id), ("content".into(), Value::Str(s.clone()))].into(),
                ));
            }
        }
        let model = Value::Obj(
            [
                ("type".into(), Value::Str("BPE".into())),
                ("vocab".into(), Value::Obj(vocab)),
                (
                    "merges".into(),
                    Value::Arr(merges.iter().cloned().map(Value::Str).collect()),
                ),
            ]
            .into(),
        );
        let whole_pieces = matches!(g.metadata.get("tokenizer.ggml.pre"), Some(Meta::String(pre)) if pre == "qwen4");
        let mut tokenizer = Self::from_bpe(
            Value::Obj(
                [
                    ("model".into(), model),
                    ("added_tokens".into(), Value::Arr(added)),
                ]
                .into(),
            ),
            whole_pieces,
        )?;
        tokenizer.include_marks = true;
        Ok(tokenizer)
    }
    pub fn load(path: impl AsRef<Path>) -> R<Self> {
        let root = json_file(path)?;
        Self::from_value(root)
    }
    pub(crate) fn from_value(root: Value) -> R<Self> {
        Self::from_bpe(root, false)
    }

    fn from_bpe(root: Value, lookup_whole: bool) -> R<Self> {
        let model = root.get("model")?;
        if model.get("type")?.text()? != "BPE" {
            return Err("expected Qwen byte BPE".into());
        }
        let Value::Obj(raw) = model.get("vocab")? else {
            return Err("expected BPE vocabulary".into());
        };
        let mut alphabet = HashMap::with_capacity(256);
        let mut next = 256;
        let mut byte_ids = [0; 256];
        for b in 0..=255u8 {
            let n = if matches!(b,33..=126|161..=172|174..=255) {
                b as u32
            } else {
                next += 1;
                next - 1
            };
            let c = char::from_u32(n).unwrap();
            alphabet.insert(c, b);
            byte_ids[b as usize] = raw
                .get(&c.to_string())
                .ok_or("missing byte token")?
                .scalar()?
                .parse()?;
        }
        let mut decoded: HashMap<usize, Vec<u8>> = HashMap::with_capacity(raw.len());
        let mut ids = HashMap::with_capacity(raw.len());
        for (s, v) in raw {
            let id = v.scalar()?.parse()?;
            let bytes = s
                .chars()
                .map(|c| alphabet.get(&c).copied().ok_or("invalid byte alphabet"))
                .collect::<Result<_, _>>()?;
            if decoded.insert(id, bytes).is_some() {
                return Err("duplicate token id".into());
            }
            ids.insert(s.as_str(), id);
        }
        let entries = model.get("merges")?.arr()?;
        let mut merges = HashMap::with_capacity(entries.len());
        let mut merged = String::new();
        for (rank, v) in entries.iter().enumerate() {
            let (a, b) = match v {
                Value::Str(line) => line
                    .split_once(' ')
                    .ok_or("expected space-separated BPE merge")?,
                _ => {
                    let [a, b] = v.arr()? else {
                        return Err("expected two merge operands".into());
                    };
                    (a.text()?, b.text()?)
                }
            };
            let get = |s: &str| ids.get(s).copied().ok_or("missing merge vocabulary entry");
            merged.clear();
            merged.push_str(a);
            merged.push_str(b);
            merges.insert((get(a)?, get(b)?), (rank, get(&merged)?));
        }
        let whole_pieces = lookup_whole.then(|| {
            decoded
                .iter()
                .map(|(&id, bytes)| (bytes.clone(), id))
                .collect()
        });
        let mut added: [Vec<(String, usize)>; 256] = std::array::from_fn(|_| Vec::new());
        for v in root.get("added_tokens")?.arr()? {
            let s = v.get("content")?.text()?;
            if s.is_empty() {
                return Err("empty added token".into());
            }
            let id = v.get("id")?.scalar()?.parse()?;
            decoded.insert(id, s.as_bytes().to_vec());
            added[s.as_bytes()[0] as usize].push((s.into(), id));
        }
        let normalize_nfc = match root.get("normalizer") {
            Ok(v) if v.scalar().ok() == Some("null") => false,
            Ok(v) if v.get("type")?.text()? == "NFC" => true,
            Err(_) => false,
            _ => return Err("unsupported byte-BPE normalizer".into()),
        };
        let number_group = root
            .get("pre_tokenizer")
            .and_then(|v| v.get("pretokenizers"))
            .and_then(Value::arr)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|v| v.get("pattern").ok()?.get("Regex").ok()?.text().ok())
            .find(|s| s.contains(r"\p{N}{1,3}"))
            .map_or(1, |_| 3);
        Ok(Self {
            whole_pieces,
            include_marks: false,
            normalize_nfc,
            number_group,
            byte_ids,
            decoded,
            merges,
            added,
        })
    }
    pub fn decode(&self, ids: &[usize]) -> R<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for id in ids {
            bytes.extend_from_slice(
                self.decoded
                    .get(id)
                    .ok_or_else(|| format!("unknown token id {id}"))?,
            )
        }
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    /// Raw BPE bytes. A token need not be valid UTF-8 by itself.
    pub fn token_bytes(&self, id: usize) -> R<&[u8]> {
        Ok(self
            .decoded
            .get(&id)
            .ok_or_else(|| format!("unknown token id {id}"))?
            .as_slice())
    }
    /// Merge adjacent live symbols in rank order; stale heap entries are
    /// validated against the current pair. Ties go to the leftmost pair.
    fn piece(&self, s: &[u8], out: &mut Vec<usize>, scratch: &mut PieceScratch) {
        let n = s.len();
        if n == 1 {
            out.push(self.byte_ids[s[0] as usize]);
            return;
        }
        if let Some(id) = self.whole_pieces.as_ref().and_then(|vocab| vocab.get(s)) {
            out.push(*id);
            return;
        }
        let PieceScratch {
            ids,
            prev,
            next,
            heap,
        } = scratch;
        ids.clear();
        ids.extend(s.iter().map(|&b| self.byte_ids[b as usize]));
        prev.clear();
        prev.extend((0..n).map(|i| i.wrapping_sub(1)));
        next.clear();
        next.extend(1..=n);
        let push = |i: usize, j: usize, ids: &[usize], h: &mut BinaryHeap<_>| {
            if i < n && j < n {
                if let Some(&(rank, id)) = self.merges.get(&(ids[i], ids[j])) {
                    h.push(Reverse((rank, i, j, ids[i], ids[j], id)))
                }
            }
        };
        for i in 0..n - 1 {
            push(i, i + 1, ids, heap)
        }
        while let Some(Reverse((_, i, j, a, b, id))) = heap.pop() {
            if next[i] != j || ids[i] != a || ids[j] != b {
                continue;
            }
            ids[i] = id;
            next[i] = next[j];
            next[j] = n;
            ids[j] = usize::MAX;
            if next[i] < n {
                prev[next[i]] = i
            }
            push(prev[i], i, ids, heap);
            push(i, next[i], ids, heap)
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i]
        }
    }
    fn ordinary(&self, text: &str, out: &mut Vec<usize>, scratch: &mut PieceScratch) {
        let normalized;
        let text = if self.normalize_nfc {
            normalized = nfc(text);
            normalized.as_str()
        } else {
            text
        };
        let chars: Vec<_> = text.char_indices().collect();
        let mut i = 0;
        while i < chars.len() {
            let at = chars[i].0;
            let count = piece_len(
                &chars[i..],
                &text[at..],
                self.number_group,
                self.include_marks,
            );
            i += count;
            self.piece(
                &text.as_bytes()[at..chars.get(i).map_or(text.len(), |c| c.0)],
                out,
                scratch,
            );
        }
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len().div_ceil(4));
        let mut scratch = PieceScratch::default();
        let bytes = text.as_bytes();
        let mut start = 0;
        let mut pos = 0;
        while pos < bytes.len() {
            let best = self.added[bytes[pos] as usize]
                .iter()
                .filter(|(s, _)| bytes[pos..].starts_with(s.as_bytes()))
                .map(|(s, id)| (Reverse(s.len()), *id))
                .min();
            if let Some((Reverse(len), id)) = best {
                self.ordinary(&text[start..pos], &mut out, &mut scratch);
                out.push(id);
                pos += len;
                start = pos;
            } else {
                pos += 1;
            }
        }
        self.ordinary(&text[start..], &mut out, &mut scratch);
        out
    }
}
// Ordered alternatives of the checkpoint's Split regex; counts are in chars.
fn piece_len(
    chars: &[(usize, char)],
    text: &str,
    number_group: usize,
    include_marks: bool,
) -> usize {
    let c = chars[0].1;
    if c == '\'' {
        for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if text
                .get(..suffix.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(suffix))
            {
                return suffix.len();
            }
        }
    }
    let count =
        |start: usize, p: fn(char) -> bool| chars[start..].iter().take_while(|v| p(v.1)).count();
    let prefix = usize::from(!letter(c) && !c.is_numeric() && !matches!(c, '\r' | '\n'));
    let letter_class: fn(char) -> bool = if include_marks {
        crate::unicode::letter_or_mark
    } else {
        letter
    };
    let letters = count(prefix, letter_class);
    if letters == 0 && include_marks && prefix == 1 && letter_class(c) {
        return 1;
    }
    if letters > 0 {
        return prefix + letters;
    }
    if c.is_numeric() {
        return chars
            .iter()
            .take(number_group)
            .take_while(|(_, c)| c.is_numeric())
            .count();
    }
    let space = usize::from(c == ' ');
    let punct = chars[space..]
        .iter()
        .map(|p| p.1)
        .take_while(|&c| !c.is_whitespace() && !letter_class(c) && !c.is_numeric())
        .count();
    if punct > 0 {
        return space + punct + count(space + punct, |c| matches!(c, '\r' | '\n'));
    }
    let ws = count(0, char::is_whitespace);
    if let Some(last) = chars[..ws].iter().rposition(|v| matches!(v.1, '\r' | '\n')) {
        return last + 1;
    }
    if ws < chars.len() && ws > 1 {
        ws - 1
    } else {
        ws.max(1)
    }
}
