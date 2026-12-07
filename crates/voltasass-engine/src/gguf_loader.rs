//! Tensor-at-a-time loading for the Qwen35 27B trunk. Each packing thread owns
//! whole N32 tiles, including both gate/up rows for the fused MLP.
use crate::vpack_cache::sha256_hex;
use crate::{
    layer::{upload, Matrix},
    tokenizer::Tokenizer,
};
use std::{
    error::Error,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    thread,
};
use voltasass_gguf::{
    dequant::{dequantize_into, row_bytes},
    reader::{Gguf, Value},
};
use voltasass_pack::{
    fp16::{f16_to_f64, f64_to_f16},
    qpn::{lane_to_n, PI},
};
use voltasass_runtime::{CudaContext, DeviceBuffer};
pub(crate) type R<T> = Result<T, Box<dyn Error>>;
pub(crate) const H: usize = 5120;
pub(crate) const I: usize = 17408;
pub(crate) const VOCAB: usize = 248320;
pub(crate) struct Weights {
    pub embedding: Vec<DeviceBuffer>,
    pub head: Matrix,
    pub final_norm: DeviceBuffer,
    pub layers: Vec<Block>,
}
pub(crate) struct Block {
    pub norm: DeviceBuffer,
    pub post: DeviceBuffer,
    pub gu: Matrix,
    pub down: Matrix,
    pub out: Matrix,
    pub mixer: Mixer,
}
pub(crate) enum Mixer {
    Gdn {
        input: Matrix,
        a: DeviceBuffer,
        dt: DeviceBuffer,
        conv: DeviceBuffer,
        norm: DeviceBuffer,
    },
    Full {
        input: Matrix,
        qn: DeviceBuffer,
        kn: DeviceBuffer,
    },
}
#[derive(Default)]
struct Source {
    ty: u32,
    data: Vec<u8>,
}
struct Loader<'a> {
    g: Gguf,
    ctx: &'a CudaContext,
    cache: Cache,
    sources: [Source; 2],
    payload: Vec<u8>,
    joined_payload: Vec<u8>,
}
// The GGUF remains the source of the tokenizer, embeddings and small tensors.
// The immutable stream contains the quantized projections in trunk traversal order.
const CACHE_VERSION: &[u8] = b"qwen35-27b-qpn-g128-tree256-v1\n";
// Fixed leaf boundaries keep the digest independent of thread count. Verify
// both GGUF inputs and packed payloads, including on a moved checkpoint.
fn cache_digest(data: &[u8]) -> String {
    const LEAF: usize = 1024 * 1024;
    let leaves = data.len().div_ceil(LEAF);
    if leaves <= 1 {
        return sha256_hex(data);
    }
    let mut hashes = vec![0u8; 64 * leaves];
    let jobs = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(leaves);
    let slab = leaves.div_ceil(jobs);
    thread::scope(|scope| {
        for (src, dst) in data.chunks(slab * LEAF).zip(hashes.chunks_mut(slab * 64)) {
            scope.spawn(move || {
                for (leaf, hash) in src.chunks(LEAF).zip(dst.chunks_exact_mut(64)) {
                    hash.copy_from_slice(sha256_hex(leaf).as_bytes());
                }
            });
        }
    });
    sha256_hex(&hashes)
}
struct Partial(PathBuf);
impl Drop for Partial {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
enum Cache {
    None,
    Read(File),
    Write(File, Partial, PathBuf),
}
impl Cache {
    fn open(save: Option<&Path>, load: Option<&Path>) -> R<Self> {
        match (save, load) {
            (None, None) => Ok(Self::None),
            (Some(dir), None) => {
                fs::create_dir_all(dir)?;
                let path = dir.join("hybrid.qpn");
                if path.exists() {
                    return Err("hybrid cache already exists".into());
                }
                let tmp = dir.join("hybrid.qpn.partial");
                let mut file = File::create_new(&tmp)?;
                let tmp = Partial(tmp);
                file.write_all(CACHE_VERSION)?;
                Ok(Self::Write(file, tmp, path))
            }
            (None, Some(dir)) => {
                let mut file = File::open(dir.join("hybrid.qpn"))?;
                let mut header = vec![0; CACHE_VERSION.len()];
                file.read_exact(&mut header)?;
                if header != CACHE_VERSION {
                    return Err("unknown hybrid cache format".into());
                }
                Ok(Self::Read(file))
            }
            _ => Err("select one hybrid cache mode".into()),
        }
    }
    fn finish(self) -> R<()> {
        match self {
            Self::Write(mut f, tmp, path) => {
                f.flush()?;
                drop(f);
                fs::hard_link(&tmp.0, path)?;
            }
            Self::Read(mut f) => {
                if f.read(&mut [0u8])? != 0 {
                    return Err("extra hybrid cache records".into());
                }
            }
            Self::None => {}
        }
        Ok(())
    }
}
// K32 interleaves the two eight-byte halves for each lane.
fn code_offset<const K32: bool>(group: usize, lane: usize) -> usize {
    if K32 {
        ((group / 2) * 32 + lane) * 16 + (group % 2) * 8
    } else {
        (group * 32 + lane) * 8
    }
}

#[inline(always)]
fn pack_row<const K32: bool>(
    row: &[f32],
    code: &mut [u8],
    scale: &mut [u8],
    lane: usize,
) -> std::io::Result<()> {
    for (g, group) in row.chunks_exact(128).enumerate() {
        let mut lo = 0f32;
        let mut hi = 0f32;
        for &v in group {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let s = (f64::from(-lo) / 8.).max(f64::from(hi) / 7.);
        let bits = if s == 0. { 0x3c00 } else { f64_to_f16(s) };
        if !(1..0x7c00).contains(&bits) {
            return Err(std::io::Error::other("unrepresentable Q4S scale"));
        }
        let ix = (g * 32 + lane) * 2;
        scale[ix..ix + 2].copy_from_slice(&bits.to_le_bytes());
        let divisor = f16_to_f64(bits);
        for (kk, v) in group.chunks_exact(16).enumerate() {
            let ix = code_offset::<K32>(g * 8 + kk, lane);
            for (pair, dst) in PI.chunks_exact(2).zip(&mut code[ix..ix + 8]) {
                let q = |p: usize| {
                    ((f64::from(v[p]) / divisor).round_ties_even().clamp(-8., 7.) as i8 + 8) as u8
                };
                *dst = q(pair[0]) | (q(pair[1]) << 4);
            }
        }
    }
    Ok(())
}

// Let LLVM use vector FP64 division and nearest-even rounding on capable hosts.
// Both paths compile the same quantizer, including binary16 scale selection.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pack_row_avx2<const K32: bool>(
    row: &[f32],
    code: &mut [u8],
    scale: &mut [u8],
    lane: usize,
) -> std::io::Result<()> {
    pack_row::<K32>(row, code, scale, lane)
}

impl Loader<'_> {
    fn source(g: &mut Gguf, name: &str, shape: &[usize], dst: &mut Source) -> R<()> {
        let index = g
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| format!("missing {name}"))?;
        let t = &g.tensors[index];
        if !t.dims.iter().copied().eq(shape.iter().map(|&v| v as u64)) {
            return Err(format!("{name} has shape {:?}", t.dims).into());
        }
        dst.ty = t.ggml_type;
        g.read_tensor_into(index, &mut dst.data)?;
        Ok(())
    }
    fn dense(&mut self, name: &str, shape: &[usize]) -> R<DeviceBuffer> {
        let mut src = Source::default();
        Self::source(&mut self.g, name, shape, &mut src)?;
        if src.ty != 0 {
            return Err(format!("expected F32 {name}").into());
        }
        Ok(upload(self.ctx, &src.data)?)
    }
    fn trunk_matrix(&mut self, name: &str, other: Option<&str>, n: usize, k: usize) -> R<Matrix> {
        let rows = if other.is_some() { 2 * n } else { n };
        let payload = if matches!(self.cache, Cache::None) {
            self.packed::<true>(name, other, n, k)?
        } else {
            let mut payload = self.packed::<false>(name, other, n, k)?;
            Self::convert_codes(rows, k, &mut payload);
            payload
        };
        let matrix = Matrix::from_tiles(self.ctx, rows, k, &payload)?;
        self.payload = payload;
        Ok(matrix)
    }

    // Cache records and joined-row assembly use K16. Convert only the codes
    // at upload, using one 512-byte buffer per worker.
    fn convert_codes(rows: usize, k: usize, payload: &mut [u8]) {
        let tile_bytes = 16 * k;
        let code_bytes = rows.div_ceil(32) * tile_bytes;
        // Each 512-byte K32 group is an independent shuffle of two K16 groups.
        let workers = thread::available_parallelism().map_or(1, usize::from);
        let slab = code_bytes
            .div_ceil(workers)
            .max(1024 * 1024)
            .next_multiple_of(512);
        thread::scope(|scope| {
            for chunk in payload[..code_bytes].chunks_mut(slab) {
                scope.spawn(move || {
                    let mut scratch = [0; 512];
                    for group in chunk.chunks_exact_mut(512) {
                        voltasass_pack::repack_k16_codes_to_k32(group, &mut scratch, 32, 32);
                        group.copy_from_slice(&scratch);
                    }
                });
            }
        });
    }

    // Preserve the existing on-disk tensor records. Only the joined matrix
    // is uploaded. Copy aligned tiles in bulk and remap the 48-row tails.
    fn joined(&mut self, parts: &[(String, usize)], k: usize) -> R<Matrix> {
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let tiles = rows.div_ceil(32);
        let mut joined = std::mem::take(&mut self.joined_payload);
        joined.resize(tiles * 32 * k / 128 * 66, 0);
        let (codes, scales) = joined.split_at_mut(tiles * 16 * k);
        if !rows.is_multiple_of(32) {
            codes[(tiles - 1) * 16 * k..].fill(0);
            scales[(tiles - 1) * k / 2..].fill(0);
        }
        let mut offset = 0;
        for (name, n) in parts {
            let part = self.packed::<false>(name, None, *n, k)?;
            let (pc, ps) = part.split_at(n.div_ceil(32) * 16 * k);
            for (src, dst, width, groups) in
                [(pc, &mut *codes, 8, k / 16), (ps, &mut *scales, 2, k / 128)]
            {
                let tile_bytes = 32 * width * groups;
                let whole = if offset % 32 == 0 { n / 32 } else { 0 };
                let start = offset / 32 * tile_bytes;
                dst[start..start + whole * tile_bytes].copy_from_slice(&src[..whole * tile_bytes]);
                for tile in whole..n.div_ceil(32) {
                    for lane in 0..32 {
                        let row = lane_to_n(lane, tile);
                        if row >= *n {
                            continue;
                        }
                        let out = offset + row;
                        let out_lane = (out & 3) | ((out & 4) << 2) | ((out & 24) >> 1);
                        for g in 0..groups {
                            let a = ((tile * groups + g) * 32 + lane) * width;
                            let b = ((out / 32 * groups + g) * 32 + out_lane) * width;
                            dst[b..b + width].copy_from_slice(&src[a..a + width]);
                        }
                    }
                }
            }
            self.payload = part;
            offset += n;
        }
        Self::convert_codes(rows, k, &mut joined);
        let matrix = Matrix::from_tiles(self.ctx, rows, k, &joined)?;
        self.joined_payload = joined;
        Ok(matrix)
    }

    fn packed<const K32: bool>(
        &mut self,
        name: &str,
        other: Option<&str>,
        n: usize,
        k: usize,
    ) -> R<Vec<u8>> {
        debug_assert!(!K32 || matches!(self.cache, Cache::None));
        let pack: fn(&[f32], &mut [u8], &mut [u8], usize) -> std::io::Result<()> = pack_row::<K32>;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let pack = if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the runtime feature check applies to every worker on this host.
            |row: &[f32], code: &mut [u8], scale: &mut [u8], lane| unsafe {
                pack_row_avx2::<K32>(row, code, scale, lane)
            }
        } else {
            pack
        };
        let [a, up] = &mut self.sources;
        Self::source(&mut self.g, name, &[k, n], a)?;
        let b = if let Some(other) = other {
            Self::source(&mut self.g, other, &[k, n], up)?;
            Some(&*up)
        } else {
            None
        };
        let a = &*a;
        let rows = if b.is_some() { 2 * n } else { n };
        let tiles = rows.div_ceil(32);
        let workers = thread::available_parallelism()?.get().min(tiles);
        let slab = tiles.div_ceil(workers);
        let mut payload = std::mem::take(&mut self.payload);
        payload.resize(tiles * 32 * k / 128 * 66, 0);
        let key = if matches!(self.cache, Cache::None) {
            String::new()
        } else {
            format!(
                "{name} {rows} {k} {} {} {}\n",
                a.ty,
                cache_digest(&a.data),
                b.as_ref()
                    .map(|b| format!("{} {}", b.ty, cache_digest(&b.data)))
                    .unwrap_or_default()
            )
        };
        if let Cache::Read(f) = &mut self.cache {
            let mut actual = vec![0; key.len()];
            f.read_exact(&mut actual)?;
            if actual != key.as_bytes() {
                return Err(format!("GGUF and hybrid cache differ at {name}").into());
            }
            let mut hash = [0; 64];
            f.read_exact(&mut hash)?;
            f.read_exact(&mut payload)?;
            if hash != cache_digest(&payload).as_bytes() {
                return Err(format!("corrupt cached {name}").into());
            }
            return Ok(payload);
        }
        let (codes, scales) = payload.split_at_mut(tiles * 16 * k);
        let strides = [
            row_bytes(a.ty, k)?,
            b.as_ref()
                .map(|x| row_bytes(x.ty, k))
                .transpose()?
                .unwrap_or(0),
        ];
        thread::scope(|scope| -> R<()> {
            let mut jobs = Vec::new();
            for (j, (codes, scales)) in codes
                .chunks_mut(slab * 16 * k)
                .zip(scales.chunks_mut(slab * k / 2))
                .enumerate()
            {
                jobs.push(scope.spawn(move || -> std::io::Result<()> {
                    let mut row = vec![0.; k];
                    for (tile, (code, scale)) in codes
                        .chunks_exact_mut(16 * k)
                        .zip(scales.chunks_exact_mut(k / 2))
                        .enumerate()
                    {
                        for lane in 0..32 {
                            let r = lane_to_n(lane, j * slab + tile);
                            let (src, r, stride) = match b {
                                Some(up) if r % 2 == 1 => (up, r / 2, strides[1]),
                                Some(_) => (a, r / 2, strides[0]),
                                None => (a, r, strides[0]),
                            };
                            if r >= n {
                                for group in 0..k / 128 {
                                    let ix = (group * 32 + lane) * 2;
                                    scale[ix..ix + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                                }
                                for group in 0..k / 16 {
                                    let ix = code_offset::<K32>(group, lane);
                                    code[ix..ix + 8].fill(0x88);
                                }
                                continue;
                            }
                            dequantize_into(
                                src.ty,
                                &src.data[r * stride..(r + 1) * stride],
                                &mut row,
                            )?;
                            pack(&row, code, scale, lane)?;
                        }
                    }
                    Ok(())
                }));
            }
            for job in jobs {
                job.join().map_err(|_| "GGUF repack worker panicked")??;
            }
            Ok(())
        })?;
        if let Cache::Write(f, ..) = &mut self.cache {
            f.write_all(key.as_bytes())?;
            f.write_all(cache_digest(&payload).as_bytes())?;
            f.write_all(&payload)?;
        }
        Ok(payload)
    }
}
pub(crate) fn load(
    path: &Path,
    ctx: &CudaContext,
    save: Option<&Path>,
    load: Option<&Path>,
) -> R<(Weights, Tokenizer)> {
    let g = Gguf::open(path)?;
    let arch = g.architecture().ok_or("missing architecture")?;
    if arch.name != "qwen35"
        || arch.block_count != Some(65)
        || arch.rope_theta != Some(1e7)
        || arch.rotary_dim != Some(64)
        || arch.rms_norm_eps != Some(1e-6)
        || arch.head_count != Some(24)
        || arch.ssm_group_count != Some(16)
        || arch.head_count_kv != Some(4)
        || arch.embedding_length != Some(H as u32)
        || arch.head_dim != Some(256)
        || arch.full_attention_interval != Some(4)
        || arch.ssm_conv_kernel != Some(4)
        || arch.ssm_state_size != Some(128)
        || arch.ssm_inner_size != Some(6144)
        || arch.ssm_time_step_rank != Some(48)
        || g.metadata.get("qwen35.nextn_predict_layers") != Some(&Value::U32(1))
    {
        return Err("expected qwen35 hybrid 27B geometry".into());
    }
    let tok = Tokenizer::from_gguf(&g)?;
    let mut l = Loader {
        g,
        ctx,
        cache: Cache::open(save, load)?,
        sources: Default::default(),
        payload: Vec::new(),
        joined_payload: Vec::new(),
    };
    let embedding = {
        let mut src = Source::default();
        Loader::source(&mut l.g, "token_embd.weight", &[H, VOCAB], &mut src)?;
        let stride = row_bytes(src.ty, H)?;
        let mut buffers = Vec::with_capacity(VOCAB.div_ceil(1024));
        let workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        let mut rows = vec![0.; workers * 1024 * H];
        for batch in src.data.chunks(workers * 1024 * stride) {
            let values = &mut rows[..batch.len() / stride * H];
            thread::scope(|scope| -> R<()> {
                let mut jobs = Vec::with_capacity(workers);
                for (slab, dst) in batch.chunks(1024 * stride).zip(values.chunks_mut(1024 * H)) {
                    jobs.push(scope.spawn(|| dequantize_into(src.ty, slab, dst)));
                }
                for job in jobs {
                    job.join()
                        .map_err(|_| "embedding decode worker panicked")??;
                }
                Ok(())
            })?;
            for slab in values.chunks(1024 * H) {
                buffers.push(upload(ctx, slab)?);
            }
        }
        buffers
    };
    let head = Matrix::from_tiles(
        ctx,
        VOCAB,
        H,
        &l.packed::<false>("output.weight", None, VOCAB, H)?,
    )?;
    // The vocabulary projection dwarfs every trunk input.
    l.sources[0] = Source::default();
    let final_norm = l.dense("output_norm.weight", &[H])?;
    let mut layers = Vec::with_capacity(64);
    for idx in 0..64 {
        let name = |s: &str| format!("blk.{idx}.{s}");
        let norm = l.dense(&name("attn_norm.weight"), &[H])?;
        let post = l.dense(&name("post_attention_norm.weight"), &[H])?;
        let gu = l.trunk_matrix(&name("ffn_gate.weight"), Some(&name("ffn_up.weight")), I, H)?;
        let down = l.trunk_matrix(&name("ffn_down.weight"), None, H, I)?;
        let (out, mixer) = if idx % 4 == 3 {
            (
                l.trunk_matrix(&name("attn_output.weight"), None, H, 6144)?,
                Mixer::Full {
                    input: l.joined(
                        &[
                            (name("attn_q.weight"), 12288),
                            (name("attn_k.weight"), 1024),
                            (name("attn_v.weight"), 1024),
                        ],
                        H,
                    )?,
                    qn: l.dense(&name("attn_q_norm.weight"), &[256])?,
                    kn: l.dense(&name("attn_k_norm.weight"), &[256])?,
                },
            )
        } else {
            (
                l.trunk_matrix(&name("ssm_out.weight"), None, H, 6144)?,
                Mixer::Gdn {
                    input: l.joined(
                        &[
                            (name("attn_qkv.weight"), 10240),
                            (name("attn_gate.weight"), 6144),
                            (name("ssm_alpha.weight"), 48),
                            (name("ssm_beta.weight"), 48),
                        ],
                        H,
                    )?,
                    a: l.dense(&name("ssm_a"), &[48])?,
                    dt: l.dense(&name("ssm_dt.bias"), &[48])?,
                    conv: l.dense(&name("ssm_conv1d.weight"), &[4, 10240])?,
                    norm: l.dense(&name("ssm_norm.weight"), &[128])?,
                },
            )
        };
        layers.push(Block {
            norm,
            post,
            gu,
            down,
            out,
            mixer,
        });
        if idx % 8 == 7 {
            eprintln!("uploaded {}/64 blocks", idx + 1);
        }
    }
    l.cache.finish()?;
    Ok((
        Weights {
            embedding,
            head,
            final_norm,
            layers,
        },
        tok,
    ))
}
