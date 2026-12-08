//! Qwen4 base decoder weights. The lexical table stays packed on the host.
//! Each routed expert occupies one independent K32 payload (codes followed by scales).
use crate::{
    layer::upload,
    qwen4_ops::{Lexicon, TokenHistory},
};
use std::{collections::BTreeMap, error::Error, io, path::Path, thread};
use voltasass_gguf::{
    dequant::{dequantize_into, row_bytes},
    reader::{Gguf, Value},
};
use voltasass_pack::{quantize_g128_planes, repack_k16_codes_to_k32};
use voltasass_runtime::{CudaContext, DeviceBuffer};
type ResultT<T> = Result<T, Box<dyn Error>>;
fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

const ROPE_BASE_KEY: &str = "qwen4exp.rope.freq_base";

fn rope_base(value: Option<&Value>) -> io::Result<f64> {
    let base = match value {
        None => return Ok(10_000_000.0),
        Some(Value::F32(x)) => f64::from(*x),
        Some(Value::F64(x)) => *x,
        _ => return Err(invalid(ROPE_BASE_KEY)),
    };
    if base.is_finite() && base > 0.0 && (base.powf(-31. / 32.) * 2047.).is_finite() {
        Ok(base)
    } else {
        Err(invalid(ROPE_BASE_KEY))
    }
}

fn integer(v: &Value) -> Option<u64> {
    match v {
        Value::U64(x) => Some(*x),
        Value::U32(x) => Some((*x).into()),
        Value::I64(x) => u64::try_from(*x).ok(),
        Value::I32(x) => u64::try_from(*x).ok(),
        Value::U16(x) => Some((*x).into()),
        Value::U8(x) => Some((*x).into()),
        _ => None,
    }
}
fn array<const N: usize>(g: &Gguf, key: &str, default: [u64; N]) -> io::Result<[u64; N]> {
    let Some(value) = g.metadata.get(&format!("qwen4exp.ple.{key}")) else {
        return Ok(default);
    };
    let Value::Array { values, .. } = value else {
        return Err(invalid(key));
    };
    if values.len() != N {
        return Err(invalid(key));
    }
    let mut out = [0; N];
    for (dst, v) in out.iter_mut().zip(values) {
        *dst = integer(v).ok_or_else(|| invalid(key))?;
    }
    Ok(out)
}
impl Lexicon {
    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let mut m = Self::default();
        m.multipliers = array(g, "layer_multipliers", m.multipliers)?;
        m.sizes = array(g, "head_vocab_sizes", m.sizes)?;
        m.offsets = array(g, "head_offsets", m.offsets)?;
        if let Some(v) = g.metadata.get("qwen4exp.ple.eos_token_id") {
            m.eos = integer(v)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| invalid("ple.eos_token_id"))?;
        }
        if array(g, "layers", [1])? != [1]
            || m.sizes
                .iter()
                .zip(m.offsets)
                .any(|(&n, o)| n == 0 || o.checked_add(n).is_none_or(|end| end > 160003584))
        {
            return Err(invalid("incompatible PLE layer or head row range"));
        }
        Ok(m)
    }
}
pub struct HostPle {
    pub config: Lexicon,
    packed: Vec<u8>,
}
impl HostPle {
    pub fn size_bytes(&self) -> usize {
        self.packed.len()
    }
    pub fn lookup(&self, history: &mut TokenHistory, token: Option<u32>, out: &mut [f32; 2048]) {
        for (row, dst) in self
            .config
            .rows(history, token)
            .into_iter()
            .zip(out.chunks_exact_mut(128))
        {
            let start = row as usize * 72;
            dequantize_into(20, &self.packed[start..start + 72], dst)
                .expect("validated four-block IQ4_NL row");
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    F32,
    K16,
    K32,
}
pub struct Weight {
    pub buffer: DeviceBuffer,
    pub layout: Layout,
    pub columns: usize,
    pub rows: usize,
    pub experts: usize,
    pub expert_stride_bytes: usize,
}
pub type Weights = BTreeMap<String, Weight>;
pub struct Qwen4Weights {
    pub rope_freq_base: f64,
    pub ple: HostPle,
    pub global: Weights,
    pub layers: Vec<Weights>,
    pub mtp: Option<Weights>,
}
struct Source {
    ty: u32,
    bytes: Vec<u8>,
}
fn read(g: &mut Gguf, name: &str, shape: &[usize]) -> io::Result<Source> {
    let i = g
        .tensors
        .iter()
        .position(|t| t.name == name)
        .ok_or_else(|| invalid(format!("missing {name}")))?;
    let t = &g.tensors[i];
    if t.dims.iter().copied().ne(shape.iter().map(|&x| x as u64)) {
        return Err(invalid(format!("wrong shape for {name}")));
    }
    let ty = t.ggml_type;
    let mut bytes = Vec::new();
    g.read_tensor_into(i, &mut bytes)?;
    Ok(Source { ty, bytes })
}
struct TilePack<'a> {
    left: &'a Source,
    right: Option<&'a Source>,
    cols: usize,
    rows: usize,
    k32: bool,
}
impl TilePack<'_> {
    // start counts logical source rows, including preceding experts. Tiles
    // cannot cross expert boundaries. Only the last dense tile needs padding.
    fn tiles(
        &self,
        start: usize,
        available: usize,
        codes: &mut [u8],
        scales: &mut [u8],
    ) -> io::Result<()> {
        let k = self.cols;
        let tile_rows = if self.right.is_some() { 16 } else { 32 };
        let mut left = vec![0.; tile_rows * k];
        let mut right = vec![
            0.;
            if self.right.is_some() {
                tile_rows * k
            } else {
                0
            }
        ];
        let mut k16 = vec![0; if self.k32 { 16 * k } else { 0 }];
        for (t, (code, scale)) in codes
            .chunks_exact_mut(16 * k)
            .zip(scales.chunks_exact_mut(k / 2))
            .enumerate()
        {
            let n = tile_rows.min(available - t * tile_rows);
            let first = start + t * tile_rows;
            let decode = |s: &Source, dst: &mut [f32]| -> io::Result<()> {
                let stride = row_bytes(s.ty, k)?;
                dequantize_into(
                    s.ty,
                    &s.bytes[first * stride..(first + n) * stride],
                    &mut dst[..n * k],
                )
            };
            decode(self.left, &mut left)?;
            if let Some(up) = self.right {
                decode(up, &mut right)?;
            }
            let up = self.right.map(|_| &right[..n * k]);
            if self.k32 {
                quantize_g128_planes(&left[..n * k], up, k, &mut k16, scale).map_err(invalid)?;
                repack_k16_codes_to_k32(&k16, code, 32, k);
            } else {
                quantize_g128_planes(&left[..n * k], up, k, code, scale).map_err(invalid)?;
            }
        }
        Ok(())
    }
    fn pack(&self, experts: usize) -> io::Result<(Vec<u8>, usize)> {
        let tile_rows = if self.right.is_some() { 16 } else { 32 };
        let tiles = self.rows.div_ceil(tile_rows);
        let code_bytes = tiles * 16 * self.cols;
        let stride = code_bytes + code_bytes / 32;
        let mut out = vec![0; stride * experts];
        let workers = thread::available_parallelism()?.get();
        thread::scope(|s| -> io::Result<()> {
            let mut jobs = Vec::new();
            if experts == 1 {
                let slab = tiles.div_ceil(workers);
                let (code, scale) = out.split_at_mut(code_bytes);
                for (j, (c, d)) in code
                    .chunks_mut(slab * 16 * self.cols)
                    .zip(scale.chunks_mut(slab * self.cols / 2))
                    .enumerate()
                {
                    let start = j * slab * tile_rows;
                    jobs.push(s.spawn(move || self.tiles(start, self.rows - start, c, d)));
                }
            } else {
                let batch = experts.div_ceil(workers);
                for (j, part) in out.chunks_mut(batch * stride).enumerate() {
                    jobs.push(s.spawn(move || {
                        for (e, payload) in part.chunks_exact_mut(stride).enumerate() {
                            let (c, d) = payload.split_at_mut(code_bytes);
                            self.tiles((j * batch + e) * self.rows, self.rows, c, d)?;
                        }
                        Ok(())
                    }));
                }
            }
            for job in jobs {
                job.join()
                    .map_err(|_| io::Error::other("Qwen4 repacking worker panicked"))??;
            }
            Ok(())
        })?;
        Ok((out, stride))
    }
}
struct Group<'a> {
    g: &'a mut Gguf,
    ctx: &'a CudaContext,
    prefix: String,
    weights: Weights,
}
impl Group<'_> {
    fn weight(
        &mut self,
        name: &str,
        shape: &[usize],
        layout: Layout,
        pair: Option<&str>,
    ) -> ResultT<()> {
        let left = read(self.g, &format!("{}{name}", self.prefix), shape)?;
        let k = shape[0];
        let rows = *shape.get(1).unwrap_or(&1);
        let experts = *shape.get(2).unwrap_or(&1);
        let (buffer, stride) = if layout == Layout::F32 {
            let mut data = vec![0.; shape.iter().product()];
            dequantize_into(left.ty, &left.bytes, &mut data)?;
            (upload(self.ctx, &data)?, data.len() * 4)
        } else {
            let right = pair
                .map(|name| read(self.g, &format!("{}{name}", self.prefix), shape))
                .transpose()?;
            let (bytes, stride) = TilePack {
                left: &left,
                right: right.as_ref(),
                cols: k,
                rows,
                k32: layout == Layout::K32,
            }
            .pack(experts)?;
            (upload(self.ctx, &bytes)?, stride)
        };
        self.weights.insert(
            name.into(),
            Weight {
                buffer,
                layout,
                columns: k,
                rows: rows * if pair.is_some() { 2 } else { 1 },
                experts,
                expert_stride_bytes: stride,
            },
        );
        Ok(())
    }
}
/// Keys are the GGUF suffixes including ".weight". Paired matrices are
/// indexed by the gate tensor name, with output rows alternating gate and up.
pub fn load(path: impl AsRef<Path>, ctx: &CudaContext) -> ResultT<Qwen4Weights> {
    load_with_mtp(path, ctx, false)
}

pub fn load_with_mtp(
    path: impl AsRef<Path>,
    ctx: &CudaContext,
    mtp: bool,
) -> ResultT<Qwen4Weights> {
    use Layout::*;
    let mut g = Gguf::open(path)?;
    if g.metadata.get("general.architecture") != Some(&Value::String("qwen4exp".into())) {
        return Err(invalid("expected qwen4exp architecture").into());
    }
    for (key, expected) in [
        ("block_count", 41),
        ("nextn_predict_layers", 1),
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("rope.dimension_count", 64),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
    ] {
        if g.metadata.get(&format!("qwen4exp.{key}")).and_then(integer) != Some(expected) {
            return Err(invalid(format!("incompatible qwen4exp.{key}")).into());
        }
    }
    let rope_freq_base = rope_base(g.metadata.get(ROPE_BASE_KEY))?;
    let config = Lexicon::from_gguf(&g)?;
    let table = read(&mut g, "per_layer_token_embd.weight", &[128, 160003584])?;
    if table.ty != 20 {
        return Err(invalid("PLE table must use IQ4_NL").into());
    }
    let ple = HostPle {
        config,
        packed: table.bytes,
    };
    let mut group = Group {
        g: &mut g,
        ctx,
        prefix: String::new(),
        weights: Weights::new(),
    };
    for (name, shape, layout) in [
        ("token_embd.weight", &[2048, 248320][..], K16),
        ("output.weight", &[2048, 248320], K32),
        ("output_hc_norm.weight", &[8192], F32),
        ("output_hc_down.weight", &[8192, 256], K32),
        ("output_hc_up.weight", &[256, 8192], K32),
    ] {
        group.weight(name, shape, layout, None)?;
    }
    let global = std::mem::take(&mut group.weights);
    let mut layers = Vec::with_capacity(40);
    for i in 0..(40 + usize::from(mtp)) {
        group.prefix = format!("blk.{i}.");
        for sub in ["attn", "ffn"] {
            for (op, shape, layout) in [
                ("down_inject", &[8192, 260][..], K32),
                ("norm", &[8192], F32),
                ("up", &[256, 8192], K32),
            ] {
                group.weight(&format!("hc_{sub}_{op}.weight"), shape, layout, None)?;
            }
        }
        group.weight(
            "ffn_gate_exps.weight",
            &[2048, 512, 256],
            K32,
            Some("ffn_up_exps.weight"),
        )?;
        group.weight("ffn_down_exps.weight", &[512, 2048, 256], K32, None)?;
        group.weight(
            "ffn_gate_shexp.weight",
            &[2048, 512],
            K32,
            Some("ffn_up_shexp.weight"),
        )?;
        group.weight("ffn_down_shexp.weight", &[512, 2048], K32, None)?;
        group.weight("ffn_gate_inp.weight", &[2048, 256], F32, None)?;
        group.weight("ffn_gate_inp_shexp.weight", &[2048], F32, None)?;
        let mixer: &[(&str, &[usize], Layout)] = if i % 4 == 3 || i == 40 {
            &[
                ("attn_q.weight", &[2048, 8192], K32),
                ("attn_k.weight", &[2048, 512], K32),
                ("attn_v.weight", &[2048, 512], K32),
                ("attn_q_norm.weight", &[256], F32),
                ("attn_k_norm.weight", &[256], F32),
                ("attn_output.weight", &[4096, 2048], K32),
                ("indexer.k_proj.weight", &[2048, 128], K32),
                ("indexer.q_proj.weight", &[2048, 512], K32),
                ("indexer.k_norm.weight", &[128], F32),
                ("indexer.q_norm.weight", &[128], F32),
            ]
        } else {
            &[
                ("attn_qkv_gate.weight", &[2048, 12288], K32),
                ("ssm_beta_alpha.weight", &[2048, 64], F32),
                ("ssm_norm.weight", &[128], F32),
                ("ssm_a", &[32], F32),
                ("ssm_dt.bias", &[32], F32),
                ("ssm_conv1d.weight", &[4, 8192], F32),
                ("ssm_out.weight", &[4096, 2048], K32),
            ]
        };
        for &(name, shape, layout) in mixer {
            group.weight(name, shape, layout, None)?;
        }
        if i == 1 {
            for (name, shape, layout) in [
                ("ple_key.weight", &[2048, 8192][..], K32),
                ("ple_value.weight", &[2048, 2048], K32),
                ("ple_norm_conv.weight", &[8192], F32),
                ("ple_norm_key.weight", &[8192], F32),
                ("ple_norm_query.weight", &[8192], F32),
                ("ple_conv1d.weight", &[4, 8192], F32),
            ] {
                group.weight(name, shape, layout, None)?;
            }
        }
        if i == 40 {
            for (name, shape, layout) in [
                ("nextn.enorm.weight", &[2048][..], F32),
                ("nextn.hnorm.weight", &[8192], F32),
                ("nextn.eh_proj.weight", &[4096, 2048], K32),
                ("nextn.hc_head_norm.weight", &[8192], F32),
                ("nextn.hc_head_down.weight", &[8192, 256], K32),
                ("nextn.hc_head_up.weight", &[256, 8192], K32),
            ] {
                group.weight(name, shape, layout, None)?;
            }
        }
        layers.push(std::mem::take(&mut group.weights));
    }
    Ok(Qwen4Weights {
        rope_freq_base,
        ple,
        global,
        mtp: if mtp { layers.pop() } else { None },
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use voltasass_pack::{quantize_paired_gate_up, quantize_q4s_qpn, repack_k16_to_k32};

    #[test]
    fn rope_metadata() {
        assert_eq!(rope_base(None).unwrap(), 1e7);
        for v in [Value::F32(1234.5), Value::F64(1234.5)] {
            let base = rope_base(Some(&v)).unwrap();
            let (cos, _) = crate::qwen4_ops::qsa_angles_with_base([2; 3], base);
            assert_eq!(cos[16], (2.0 / 1234.5_f64.sqrt()).cos() as f32);
        }
        for v in [
            Value::F32(0.),
            Value::F64(-1.),
            Value::F32(f32::NAN),
            Value::F64(f64::INFINITY),
            Value::F64(f64::from_bits(1)),
            Value::String("10000".into()),
        ] {
            assert!(rope_base(Some(&v)).is_err());
        }
    }

    #[test]
    fn packed_expert_strides_and_partial_tiles() {
        let k = 128;
        for (rows, experts, paired, k32) in [
            (260, 1, false, true),
            (51, 1, false, false),
            (32, 3, true, true),
            (32, 3, false, true),
        ] {
            let values = |seed: usize| {
                (0..rows * experts * k)
                    .map(|i| {
                        let v = (i * 17 + i / 19 * 31 + i / 257 * 11 + seed) % 97;
                        v as f32 / 33. - 1.
                    })
                    .collect::<Vec<_>>()
            };
            let a = values(0);
            let b = values(25);
            let source = |x: &[f32]| Source {
                ty: 0,
                bytes: x.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            let left = source(&a);
            let right = source(&b);
            let (packed, stride) = TilePack {
                left: &left,
                right: paired.then_some(&right),
                cols: k,
                rows,
                k32,
            }
            .pack(experts)
            .unwrap();
            assert_eq!(packed.len(), stride * experts);
            for e in 0..experts {
                let r = e * rows * k..(e + 1) * rows * k;
                let reference = if paired {
                    quantize_paired_gate_up(&a[r.clone()], &b[r], rows, k, 128)
                } else {
                    quantize_q4s_qpn(&a[r], rows, k, 128)
                }
                .unwrap();
                let reference = if k32 {
                    repack_k16_to_k32(&reference).unwrap()
                } else {
                    reference
                };
                assert_eq!(&packed[e * stride..(e + 1) * stride], reference.payload());
            }
        }
    }

    #[test]
    fn lexical_lookup_head_and_nibble_order() {
        let lex = Lexicon {
            sizes: [1; 16],
            offsets: std::array::from_fn(|h| (15 - h) as u64),
            ..Default::default()
        };
        let mut bytes = Vec::new();
        for row in 0..16 {
            for block in 0..4 {
                bytes.extend_from_slice(
                    &voltasass_pack::fp16::f32_to_f16((block + 1) as f32).to_le_bytes(),
                );
                bytes.extend(std::iter::repeat_n(row | ((15 - row) << 4), 16));
            }
        }
        let ple = HostPle {
            config: lex,
            packed: bytes,
        };
        let mut out = [0.; 2048];
        ple.lookup(&mut TokenHistory::default(), Some(37), &mut out);
        for (i, &v) in out.iter().enumerate() {
            let h = i / 128;
            let nibble = if i % 32 < 16 { 15 - h } else { h };
            assert_eq!(
                v,
                ((i % 128) / 32 + 1) as f32
                    * f32::from(voltasass_gguf::dequant::IQ4_VALUES[nibble])
            );
        }
    }
}
