//! Safetensors directory reader. Only the checked JSON header is retained;
//! payload reads seek to the requested range of one tensor.
pub use crate::model::load_model_from_safetensors;
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
use voltasass_pack::fp16::f16_to_f64;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}
const MAX_HEADER: usize = 100_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}
impl Dtype {
    fn width(self) -> usize {
        if self == Self::F32 {
            4
        } else {
            2
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }
}
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
    shard: usize,
}
fn bytes(shape: &[usize], dt: Dtype) -> io::Result<usize> {
    shape
        .iter()
        .try_fold(dt.width(), |a, &b| a.checked_mul(b))
        .ok_or_else(|| bad("tensor shape overflows address space"))
}

// Schema-directed JSON reader: no recursive generic JSON values or allocations
// based on untrusted shape dimensions. Strings are UTF-8 plus JSON escapes.
struct Json<'a>(&'a str);
pub(crate) enum Value {
    Obj(BTreeMap<String, Self>),
    Arr(Vec<Self>),
    Str(String),
    Scalar(String),
}
impl Value {
    pub fn get(&self, key: &str) -> io::Result<&Self> {
        match self {
            Self::Obj(o) => o.get(key),
            _ => None,
        }
        .ok_or_else(|| bad(format!("missing JSON field {key}")))
    }
    pub fn text(&self) -> io::Result<&str> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err(bad("expected JSON string")),
        }
    }
    pub fn scalar(&self) -> io::Result<&str> {
        match self {
            Self::Scalar(s) => Ok(s),
            _ => Err(bad("expected JSON scalar")),
        }
    }
    pub fn arr(&self) -> io::Result<&[Self]> {
        match self {
            Self::Arr(a) => Ok(a),
            _ => Err(bad("expected JSON array")),
        }
    }
}
pub(crate) fn json_file(path: impl AsRef<Path>) -> io::Result<Value> {
    parse_json(&std::fs::read(path)?)
}
pub(crate) fn parse_json(bytes: &[u8]) -> io::Result<Value> {
    let mut j = Json(std::str::from_utf8(bytes).map_err(|_| bad("invalid UTF-8"))?);
    let v = j.value(0)?;
    j.ws();
    if !j.0.is_empty() {
        return Err(bad("trailing JSON data"));
    };
    Ok(v)
}
impl Json<'_> {
    fn value(&mut self, depth: usize) -> io::Result<Value> {
        if depth > 32 {
            return Err(bad("excessive JSON nesting"));
        }
        self.ws();
        Ok(match self.0.as_bytes().first() {
            Some(b'{') => {
                let mut o = BTreeMap::new();
                self.object(|j, k| {
                    o.insert(k, j.value(depth + 1)?);
                    Ok(())
                })?;
                Value::Obj(o)
            }
            Some(b'[') => {
                self.need('[')?;
                let mut a = vec![];
                if !self.eat(']') {
                    loop {
                        a.push(self.value(depth + 1)?);
                        if self.eat(']') {
                            break;
                        };
                        self.need(',')?;
                    }
                }
                Value::Arr(a)
            }
            Some(b'"') => Value::Str(self.string()?),
            _ => {
                let n = self
                    .0
                    .find([',', ']', '}', ' ', '\n', '\r', '\t'])
                    .unwrap_or(self.0.len());
                let (s, rest) = self.0.split_at(n);
                if !matches!(s, "true" | "false" | "null") && s.parse::<f64>().is_err() {
                    return Err(bad("invalid JSON scalar"));
                }
                self.0 = rest;
                Value::Scalar(s.into())
            }
        })
    }
    fn ws(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t'])
    }
    fn eat(&mut self, c: char) -> bool {
        self.ws();
        if let Some(s) = self.0.strip_prefix(c) {
            self.0 = s;
            true
        } else {
            false
        }
    }
    fn need(&mut self, c: char) -> io::Result<()> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(bad(format!("expected JSON '{c}'")))
        }
    }
    fn char(&mut self) -> io::Result<char> {
        let c = self
            .0
            .chars()
            .next()
            .ok_or_else(|| bad("truncated JSON string"))?;
        self.0 = &self.0[c.len_utf8()..];
        Ok(c)
    }
    fn hex(&mut self) -> io::Result<u32> {
        let mut u = 0;
        for _ in 0..4 {
            u = u * 16
                + self
                    .char()?
                    .to_digit(16)
                    .ok_or_else(|| bad("bad JSON unicode escape"))?;
        }
        Ok(u)
    }
    fn string(&mut self) -> io::Result<String> {
        self.need('"')?;
        let mut out = String::new();
        loop {
            let c = match self.char()? {
                '"' => return Ok(out),
                '\0'..='\x1f' => return Err(bad("unescaped JSON control character")),
                '\\' => match self.char()? {
                    c @ ('"' | '/' | '\\') => c,
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'f' => '\x0c',
                    'b' => '\x08',
                    'u' => {
                        let mut u = self.hex()?;
                        if (0xd800..=0xdbff).contains(&u) {
                            self.0 = self
                                .0
                                .strip_prefix("\\u")
                                .ok_or_else(|| bad("missing low surrogate"))?;
                            let v = self.hex()?;
                            if !(0xdc00..=0xdfff).contains(&v) {
                                return Err(bad("invalid surrogate pair"));
                            }
                            u = 0x10000 + (u - 0xd800) * 1024 + v - 0xdc00;
                        }
                        char::from_u32(u).ok_or_else(|| bad("invalid unicode scalar"))?
                    }
                    _ => return Err(bad("invalid JSON escape")),
                },
                c => c,
            };
            out.push(c);
        }
    }
    fn numbers(&mut self) -> io::Result<Vec<usize>> {
        self.need('[')?;
        let mut v = Vec::new();
        if self.eat(']') {
            return Ok(v);
        }
        loop {
            self.ws();
            let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
            let (s, rest) = self.0.split_at(n);
            if s.len() > 1 && s.starts_with('0') {
                return Err(bad("leading zero in JSON integer"));
            }
            v.push(
                s.parse()
                    .map_err(|_| bad("expected nonnegative address-sized integer"))?,
            );
            self.0 = rest;
            if self.eat(']') {
                return Ok(v);
            }
            self.need(',')?;
        }
    }
    fn object(
        &mut self,
        mut field: impl FnMut(&mut Self, String) -> io::Result<()>,
    ) -> io::Result<()> {
        self.need('{')?;
        if self.eat('}') {
            return Ok(());
        }
        let mut seen = std::collections::BTreeSet::new();
        loop {
            let k = self.string()?;
            if !seen.insert(k.clone()) {
                return Err(bad(format!("duplicate JSON key {k}")));
            }
            self.need(':')?;
            field(self, k)?;
            if self.eat('}') {
                return Ok(());
            }
            self.need(',')?;
        }
    }
    fn tensor(&mut self) -> io::Result<TensorInfo> {
        let (mut dtype, mut shape, mut offsets) = (None, None, None);
        self.object(|j, k| {
            match k.as_str() {
                "dtype" => {
                    dtype = Some(match j.string()?.as_str() {
                        "F32" => Dtype::F32,
                        "F16" => Dtype::F16,
                        "BF16" => Dtype::BF16,
                        s => return Err(bad(format!("unsupported dtype {s}"))),
                    })
                }
                "shape" => shape = Some(j.numbers()?),
                "data_offsets" => offsets = Some(j.numbers()?),
                _ => return Err(bad(format!("unknown tensor field {k}"))),
            }
            Ok(())
        })?;
        let [start, end] = offsets
            .as_deref()
            .ok_or_else(|| bad("missing data_offsets"))?
        else {
            return Err(bad("expected two data offsets"));
        };
        let dtype = dtype.ok_or_else(|| bad("missing dtype"))?;
        let shape = shape.ok_or_else(|| bad("missing shape"))?;
        if end.checked_sub(*start) != Some(bytes(&shape, dtype)?) {
            return Err(bad("data offsets do not match shape and dtype"));
        }
        Ok(TensorInfo {
            shape,
            dtype,
            start: *start,
            end: *end,
            shard: 0,
        })
    }
}
#[derive(Default)]
pub(crate) struct StripeScratch {
    pub raw: [Vec<u8>; 2],
    pub decoded: [Vec<f32>; 2],
}
pub struct Safetensors {
    pub(crate) stripes: Vec<StripeScratch>,
    file: Option<(usize, File)>,
    shards: Vec<(PathBuf, u64)>,
    entries: BTreeMap<String, TensorInfo>,
}
impl Safetensors {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut path = path.as_ref().to_owned();
        if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            path = if index.try_exists()? {
                index
            } else {
                path.join("model.safetensors")
            };
        }
        if !path.ends_with("model.safetensors.index.json") {
            let (file, base, entries) = Self::header(&path)?;
            return Ok(Self {
                stripes: Vec::new(),
                file: Some((0, file)),
                shards: vec![(path, base)],
                entries,
            });
        }
        if path.metadata()?.len() > MAX_HEADER as u64 {
            return Err(bad("oversized shard index"));
        }
        let index = json_file(&path)?;
        let Value::Obj(map) = index.get("weight_map")? else {
            return Err(bad("expected weight_map object"));
        };
        let mut routes = BTreeMap::<&str, Vec<&str>>::new();
        for (name, shard) in map {
            let shard = shard.text()?;
            if Path::new(shard).file_name().and_then(|n| n.to_str()) != Some(shard) {
                return Err(bad("expected a shard filename"));
            }
            routes.entry(shard).or_default().push(name);
        }
        if routes.is_empty() {
            return Err(bad("empty weight map"));
        }
        let mut entries = BTreeMap::new();
        let mut shards = vec![];
        for (filename, names) in routes {
            let p = path.with_file_name(filename);
            let (_, base, mut header) = Self::header(&p)?;
            for name in names {
                let mut info = header
                    .remove(name)
                    .ok_or_else(|| bad(format!("{filename}: missing indexed tensor {name}")))?;
                info.shard = shards.len();
                entries.insert(name.to_owned(), info);
            }
            shards.push((p, base));
        }
        Ok(Self {
            stripes: Vec::new(),
            file: None,
            shards,
            entries,
        })
    }
    fn header(path: &Path) -> io::Result<(File, u64, BTreeMap<String, TensorInfo>)> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)
            .map_err(|e| bad(format!("truncated header length: {e}")))?;
        let len = u64::from_le_bytes(prefix);
        if len > MAX_HEADER as u64 || len > file_len - 8 {
            return Err(bad("oversized or truncated safetensors header"));
        }
        let mut buf = vec![0; len as usize];
        file.read_exact(&mut buf)?;
        let mut json = Json(std::str::from_utf8(&buf).map_err(|_| bad("header is not UTF-8"))?);
        if !json.0.starts_with('{') {
            return Err(bad("header must start with '{'"));
        }
        let mut entries = BTreeMap::new();
        json.object(|j, name| {
            if name == "__metadata__" {
                j.object(|j, _| j.string().map(drop))
            } else {
                entries.insert(name, j.tensor()?);
                Ok(())
            }
        })?;
        json.ws();
        if !json.0.is_empty() {
            return Err(bad("trailing header content"));
        }
        let mut spans: Vec<_> = entries.values().map(|t| (t.start, t.end)).collect();
        spans.sort_unstable();
        let base = 8 + len;
        let mut cursor = 0;
        for (start, end) in spans {
            if start != cursor || end as u64 > file_len - base {
                return Err(bad("gapped, overlapping or out-of-bounds data offsets"));
            }
            cursor = end;
        }
        if cursor as u64 != file_len - base {
            return Err(bad("unindexed trailing tensor bytes"));
        }
        Ok((file, base, entries))
    }
    pub fn info(&self, name: &str) -> io::Result<&TensorInfo> {
        self.entries
            .get(name)
            .ok_or_else(|| bad(format!("missing tensor {name}")))
    }
    pub fn read_range(&mut self, name: &str, first: usize, count: usize) -> io::Result<Vec<f32>> {
        let mut raw = Vec::new();
        let dt = self.read_raw(name, first, count, &mut raw)?;
        let mut out = vec![0.; count];
        let workers = std::thread::available_parallelism().map_or(1, usize::from)
            .min(count.div_ceil(1024 * 1024)).max(1);
        if workers == 1 {
            dt.decode_into(&raw, &mut out);
        } else {
            let stride = count.div_ceil(workers);
            std::thread::scope(|scope| {
                for (src, dst) in raw.chunks(stride * dt.width()).zip(out.chunks_mut(stride)) {
                    scope.spawn(move || dt.decode_into(src, dst));
                }
            });
        }
        Ok(out)
    }
    pub(crate) fn read_raw(
        &mut self,
        name: &str,
        first: usize,
        count: usize,
        raw: &mut Vec<u8>,
    ) -> io::Result<Dtype> {
        let t = self.info(name)?;
        let dt = t.dtype;
        let w = dt.width();
        if first
            .checked_add(count)
            .is_none_or(|n| n > (t.end - t.start) / w)
        {
            return Err(bad(format!("read exceeds tensor {name}")));
        }
        let shard = t.shard;
        let (path, base) = &self.shards[shard];
        let offset = base + (t.start + first * w) as u64;
        if self.file.as_ref().is_none_or(|(s, _)| *s != shard) {
            self.file = None;
            self.file = Some((shard, File::open(path)?));
        }
        let file = &mut self.file.as_mut().unwrap().1;
        file.seek(SeekFrom::Start(offset))?;
        raw.resize(count * w, 0);
        file.read_exact(raw)?;
        Ok(dt)
    }
}
impl Dtype {
    pub(crate) fn decode_into(self, raw: &[u8], out: &mut [f32]) {
        for (dst, s) in out.iter_mut().zip(raw.chunks_exact(self.width())) {
            *dst = match self {
                Dtype::F32 => f32::from_le_bytes(s.try_into().unwrap()),
                Dtype::F16 => f16_to_f64(u16::from_le_bytes(s.try_into().unwrap())) as f32,
                Dtype::BF16 => {
                    f32::from_bits((u16::from_le_bytes(s.try_into().unwrap()) as u32) << 16)
                }
            };
        }
    }
}
/// Writer input: little-endian contiguous tensor bytes.
pub struct TensorData {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}
impl TensorData {
    pub fn f32(shape: Vec<usize>, values: &[f32]) -> Self {
        Self {
            dtype: Dtype::F32,
            shape,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
}
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}
pub fn write_safetensors(
    path: impl AsRef<Path>,
    entries: &BTreeMap<String, TensorData>,
) -> io::Result<()> {
    let mut header = String::from("{");
    let mut start = 0usize;
    for (i, (name, t)) in entries.iter().enumerate() {
        if name == "__metadata__" || bytes(&t.shape, t.dtype)? != t.data.len() {
            return Err(bad(format!("invalid writer tensor {name}")));
        }
        let end = start
            .checked_add(t.data.len())
            .ok_or_else(|| bad("file size overflow"))?;
        if i > 0 {
            header.push(',')
        }
        write!(
            header,
            "{}:{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{start},{end}]}}",
            quote(name),
            t.dtype.name(),
            t.shape
        )
        .unwrap();
        start = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ')
    }
    if header.len() > MAX_HEADER {
        return Err(bad("header too large"));
    }
    let mut file = io::BufWriter::new(File::create(path)?);
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for t in entries.values() {
        file.write_all(&t.data)?
    }
    file.flush()
}
