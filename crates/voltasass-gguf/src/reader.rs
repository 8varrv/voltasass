use crate::{dequant, invalid};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Strings(Vec<String>),
    Array {
        element_type: u32,
        values: Vec<Value>,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}
impl TensorInfo {
    pub fn byte_len(&self) -> io::Result<u64> {
        let (block, size) = dequant::layout(self.ggml_type)?;
        let (&k, rows) = self
            .dims
            .split_first()
            .ok_or_else(|| invalid("missing dimensions"))?;
        if k == 0 || !k.is_multiple_of(block as u64) {
            return Err(invalid("invalid GGML row width"));
        }
        rows.iter()
            .chain(std::iter::once(&(size as u64)))
            .try_fold(k / block as u64, |n, &v| {
                n.checked_mul(v)
                    .ok_or_else(|| invalid("tensor size overflow"))
            })
    }
}

pub struct Gguf {
    file: File,
    big_endian: bool,
    pub version: u32,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
}
struct Header {
    input: BufReader<File>,
    big: bool,
    remaining: u64,
}
impl Header {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.remaining = self
            .remaining
            .checked_sub(N as u64)
            .ok_or_else(|| invalid("truncated GGUF header"))?;
        self.input.read_exact(&mut b)?;
        Ok(b)
    }
    fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = self.bytes()?;
        if self.big {
            b.reverse()
        }
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.word()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > self.remaining {
            return Err(invalid("string exceeds file"));
        }
        let mut b = Vec::new();
        self.input.by_ref().take(n).read_to_end(&mut b)?;
        if b.len() as u64 != n {
            return Err(invalid("truncated string"));
        }
        self.remaining -= n;
        String::from_utf8(b).map_err(|_| invalid("invalid UTF-8"))
    }
    fn value(&mut self, t: u32, depth: usize) -> io::Result<Value> {
        Ok(match t {
            0 => Value::U8(self.bytes::<1>()?[0]),
            1 => Value::I8(self.bytes::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.word()?)),
            3 => Value::I16(i16::from_le_bytes(self.word()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.word()?)),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(match self.bytes::<1>()?[0] {
                0 => false,
                1 => true,
                _ => return Err(invalid("invalid GGUF boolean")),
            }),
            8 => Value::String(self.string()?),
            9 => {
                if depth >= 64 {
                    return Err(invalid("excessive array nesting"));
                }
                let element_type = self.u32()?;
                let count = self.u64()?;
                if element_type > 12 || count > self.remaining {
                    return Err(invalid("invalid array header"));
                }
                if element_type == 8 {
                    let mut items = Vec::new();
                    for _ in 0..count {
                        items.push(self.string()?)
                    }
                    Value::Strings(items)
                } else {
                    let mut values = Vec::new();
                    for _ in 0..count {
                        values.push(self.value(element_type, depth + 1)?)
                    }
                    Value::Array {
                        element_type,
                        values,
                    }
                }
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.word()?)),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => return Err(invalid("unknown GGUF value type")),
        })
    }
}

#[derive(Debug)]
pub struct Architecture<'a> {
    pub name: &'a str,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub head_dim: Option<u32>,
    pub rotary_dim: Option<u32>,
    pub rms_norm_eps: Option<f32>,
    pub rope_theta: Option<f32>,
    pub full_attention_interval: Option<u32>,
    pub ssm_conv_kernel: Option<u32>,
    pub ssm_state_size: Option<u32>,
    pub ssm_group_count: Option<u32>,
    pub ssm_time_step_rank: Option<u32>,
    pub ssm_inner_size: Option<u32>,
}
#[derive(Debug)]
pub struct Tokenizer<'a> {
    pub tokens: Option<&'a [String]>,
    pub merges: Option<&'a [String]>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}
impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut h = Header {
            input: BufReader::new(file),
            big: false,
            remaining: file_len,
        };
        if &h.bytes::<4>()? != b"GGUF" {
            return Err(invalid("invalid GGUF magic"));
        }
        let v = h.bytes()?;
        let version = match u32::from_le_bytes(v) {
            n @ (2 | 3) => n,
            _ if u32::from_be_bytes(v) == 3 => {
                h.big = true;
                3
            }
            _ => return Err(invalid("unsupported GGUF version")),
        };
        let nt = h.u64()?;
        let nk = h.u64()?;
        let mut metadata = BTreeMap::new();
        for _ in 0..nk {
            let key = h.string()?;
            let ty = h.u32()?;
            let value = h.value(ty, 0)?;
            if metadata.insert(key, value).is_some() {
                return Err(invalid("duplicate metadata key"));
            }
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::U32(v)) if v.is_power_of_two() => u64::from(*v),
            _ => return Err(invalid("invalid general.alignment")),
        };
        let mut tensors = Vec::new();
        let mut names = HashSet::new();
        for _ in 0..nt {
            let name = h.string()?;
            if !names.insert(name.clone()) {
                return Err(invalid("duplicate tensor name"));
            }
            let nd = h.u32()?;
            if !(1..=4).contains(&nd) {
                return Err(invalid("invalid tensor rank"));
            }
            let mut dims = Vec::new();
            for _ in 0..nd {
                let dim = h.u64()?;
                if dim == 0 {
                    return Err(invalid("zero tensor dimension"));
                }
                dims.push(dim)
            }
            let ggml_type = h.u32()?;
            let offset = h.u64()?;
            if offset % alignment != 0 {
                return Err(invalid("misaligned tensor"));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }
        let data_offset = h
            .input
            .stream_position()?
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| invalid("offset overflow"))?;
        let mut ordered: Vec<_> = tensors.iter().collect();
        ordered.sort_unstable_by_key(|t| t.offset);
        let mut end = 0;
        for t in ordered {
            if t.offset < end {
                return Err(invalid("overlapping tensor data"));
            }
            let size = match t.byte_len() {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Unsupported => 1,
                Err(e) => return Err(e),
            };
            end = t
                .offset
                .checked_add(size)
                .ok_or_else(|| invalid("tensor offset overflow"))?;
            let file_end = data_offset
                .checked_add(end)
                .ok_or_else(|| invalid("file offset overflow"))?;
            if file_end > file_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated tensor",
                ));
            }
        }
        Ok(Self {
            file: h.input.into_inner(),
            big_endian: h.big,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }
    /// Read only the requested tensor. Its block words are normalized to little endian.
    pub fn read_tensor(&mut self, name: &str) -> io::Result<Vec<u8>> {
        let index = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_owned()))?;
        let mut bytes = Vec::new();
        self.read_tensor_into(index, &mut bytes)?;
        Ok(bytes)
    }

    /// Read a directory entry into caller-owned storage.
    pub fn read_tensor_into(&mut self, index: usize, bytes: &mut Vec<u8>) -> io::Result<()> {
        let t = self
            .tensors
            .get(index)
            .ok_or_else(|| invalid("invalid tensor index"))?;
        let n = t.byte_len()?;
        let start = self
            .data_offset
            .checked_add(t.offset)
            .ok_or_else(|| invalid("tensor offset overflow"))?;
        let file_len = self.file.metadata()?.len();
        if start.checked_add(n).is_none_or(|end| end > file_len) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated tensor",
            ));
        }
        self.file.seek(SeekFrom::Start(start))?;
        bytes.resize(
            usize::try_from(n).map_err(|_| invalid("tensor too large"))?,
            0,
        );
        self.file.read_exact(bytes)?;
        if self.big_endian {
            dequant::normalize_big_endian(t.ggml_type, bytes)?
        }
        Ok(())
    }
    pub fn architecture(&self) -> Option<Architecture<'_>> {
        let Value::String(name) = self.metadata.get("general.architecture")? else {
            return None;
        };
        let key = |k: &str| format!("{name}.{k}");
        let int = |k: &str| self.uint(&key(k));
        let float = |k: &str| match self.metadata.get(&key(k)) {
            Some(Value::F32(v)) => Some(*v),
            _ => None,
        };
        let embedding_length = int("embedding_length");
        let head_count = int("attention.head_count");
        let head_dim =
            int("attention.key_length").or_else(|| embedding_length?.checked_div(head_count?));
        Some(Architecture {
            name,
            block_count: int("block_count"),
            embedding_length,
            head_count,
            head_count_kv: int("attention.head_count_kv"),
            head_dim,
            rotary_dim: int("rope.dimension_count").or(head_dim),
            rms_norm_eps: float("attention.layer_norm_rms_epsilon"),
            rope_theta: float("rope.freq_base"),
            full_attention_interval: int("full_attention_interval"),
            ssm_conv_kernel: int("ssm.conv_kernel"),
            ssm_state_size: int("ssm.state_size"),
            ssm_group_count: int("ssm.group_count"),
            ssm_time_step_rank: int("ssm.time_step_rank"),
            ssm_inner_size: int("ssm.inner_size"),
        })
    }
    fn uint(&self, k: &str) -> Option<u32> {
        match self.metadata.get(k)? {
            Value::U32(n) => Some(*n),
            _ => None,
        }
    }
    pub fn tokenizer(&self) -> Tokenizer<'_> {
        let strings = |k: &str| match self.metadata.get(k) {
            Some(Value::Strings(v)) => Some(v.as_slice()),
            _ => None,
        };
        Tokenizer {
            tokens: strings("tokenizer.ggml.tokens"),
            merges: strings("tokenizer.ggml.merges"),
            bos_token_id: self.uint("tokenizer.ggml.bos_token_id"),
            eos_token_id: self.uint("tokenizer.ggml.eos_token_id"),
        }
    }
}
