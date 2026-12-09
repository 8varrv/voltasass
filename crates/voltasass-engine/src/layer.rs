//! Resident, single-stream decoder. A hidden vector is updated in place, so
//! chaining layers requires neither copies nor host synchronization.
use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr, rc::Rc};
use voltasass_core::KernelManifest;
use voltasass_kernels_attn::{
    build_gqa_decode_attn_f32_cubin, build_gqa_decode_paged_fp16_gqa4_devpos_direct_cubin, build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin,
    build_gqa_decode_paged_fp16_gqa4_stage1_cubin, build_gqa_decode_paged_fp16_stage1_cubin,
    build_gqa_decode_paged_int8_gqa4_devpos_stage1_cubin,
    build_gqa_decode_paged_int8_gqa4_stage1_cubin, build_gqa_decode_paged_int8_stage1_cubin,
    build_gqa_decode_splitkv_merge_devpos_f32_cubin, build_gqa_decode_splitkv_merge_f32_cubin,
    build_gqa_decode_splitkv_stage1_f32_cubin,
    paged_q4::{build_gqa_decode_paged_q4_g64_stage1_cubin, build_paged_append_q4_g64_cubin},
    SplitKvDecode,
};
use voltasass_kernels_gemm::{
    build_w4a16_qpn_k32_gemv_add_cubin, build_w4a16_qpn_paired_swiglu_cubin,
    build_w4a16_qpn_paired_swiglu_n16_cubin, build_w4a16_splitk_cubin, build_w4a16_subtile_cubin,
    select_w4a16_qpn_k32_gemv_cubin, GemvLaunchConfig,
};
use voltasass_kernels_ops::*;
use voltasass_pack::{Vpack, PAIRED_LAYOUT, QPN_LAYOUT};
use voltasass_runtime::*;

type R<T> = Result<T, RuntimeError>;
fn require(ok: bool, msg: &'static str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(RuntimeError::InvalidArg(msg))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f64,
}
impl ModelConfig {
    pub fn validate(self) -> R<()> {
        require(
            matches!(self.head_dim, 64 | 128 | 256)
                && self.num_kv_heads > 0
                && self.num_q_heads > 0
                && self.num_q_heads % self.num_kv_heads == 0
                && self.num_q_heads <= u32::MAX as usize / 3 / self.head_dim
                && self.hidden_size > 0
                && self.hidden_size <= u32::MAX as usize / 3
                && self.intermediate_size <= u32::MAX as usize / 2
                && self.intermediate_size > 0
                && self.rms_eps.is_finite()
                && self.rms_eps > 0.
                && self.rope_theta.is_finite()
                && self.rope_theta > 0.,
            "invalid SM70 decoder shape or norm/RoPE parameters",
        )
    }
    pub fn kv_width(self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    pub fn q_width(self) -> usize {
        self.num_q_heads * self.head_dim
    }
}
pub struct PackedLayerWeights {
    pub qkv_bias: Option<Vec<f32>>,
    pub qkv_proj: Vpack,
    pub o_proj: Vpack,
    pub gate_up: Vpack,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub down_proj: Vpack,
    pub input_ln: Vec<f32>,
    pub post_attn_ln: Vec<f32>,
}

pub(crate) fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> R<DeviceBuffer> {
    let mut buf = ctx.alloc(std::mem::size_of_val(data))?;
    buf.copy_from(data)?;
    Ok(buf)
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Projection {
    Plain,
    Paired,
    Down,
}

struct K32Kernel {
    function: CudaFunction,
    config: GemvLaunchConfig,
}

pub(crate) struct Matrix {
    decode: Option<Rc<K32Kernel>>,
    pub(crate) data: DeviceBuffer,
    n: u32,
    k: u32,
    pk: u32,
    code_bytes: u32,
}
impl Matrix {
    /// Upload a projection assembled from consecutive N32 physical QPN tiles.
    pub(crate) fn from_tiles(ctx: &CudaContext, n: usize, k: usize, payload: &[u8]) -> R<Self> {
        let (n, k, pk, code_bytes) = Self::dimensions(n, k, payload.len())?;
        Ok(Self {
            n,
            k,
            pk,
            code_bytes,
            decode: None,
            data: upload(ctx, payload)?,
        })
    }

    fn dimensions(n: usize, k: usize, len: usize) -> R<(u32, u32, u32, u32)> {
        let abi = |v: usize| {
            u32::try_from(v).map_err(|_| RuntimeError::InvalidArg("matrix exceeds split-K ABI"))
        };
        let pk = k.next_multiple_of(128);
        let pn = n.next_multiple_of(32);
        let code_bytes = pn
            .checked_mul(pk)
            .ok_or(RuntimeError::InvalidArg("QPN shape overflow"))?
            / 2;
        require(
            len == code_bytes + code_bytes / 32,
            "QPN payload size mismatch",
        )?;
        Ok((abi(n)?, abi(k)?, abi(pk)?, abi(code_bytes)?))
    }

    /// Repack aligned trunk tiles in host staging memory before their single upload.
    pub(crate) fn from_trunk_tiles(
        e: &DecodeEngine,
        n: usize,
        k: usize,
        payload: &mut [u8],
        projection: Projection,
    ) -> R<Self> {
        if k == 0 || k % 128 != 0 {
            return Self::from_tiles(&e.ctx, n, k, payload);
        }
        let (rows, cols, pk, code_bytes) = Self::dimensions(n, k, payload.len())?;
        let kernel = e.k32_kernel(n, k, projection)?;
        let codes = &mut payload[..code_bytes as usize];
        let workers = std::thread::available_parallelism().map_or(1, usize::from)
            .min(codes.len().div_ceil(2 * 1024 * 1024)).max(1);
        let convert = |stripe: &mut [u8]| {
            let mut tile = [0; 512];
            for group in stripe.chunks_exact_mut(512) {
                voltasass_pack::repack_k16_codes_to_k32(group, &mut tile, 32, 32);
                group.copy_from_slice(&tile);
            }
        };
        if workers == 1 {
            convert(codes);
        } else {
            let stripe = (codes.len() / 512).div_ceil(workers) * 512;
            std::thread::scope(|scope| {
                for part in codes.chunks_mut(stripe) {
                    scope.spawn(move || convert(part));
                }
            });
        }
        Ok(Self {
            n: rows,
            k: cols,
            pk,
            code_bytes,
            decode: Some(kernel),
            data: upload(&e.ctx, payload)?,
        })
    }

    pub(crate) fn v1_payload(&self) -> R<Vec<u8>> {
        let mut bytes = vec![0u8; self.data.size_bytes()];
        self.data.copy_to(&mut bytes)?;
        if self.decode.is_some() {
            // Undo the K16-to-K32 interleave within each N32 x K32 code tile.
            for codes in bytes[..self.code_bytes as usize].chunks_exact_mut(512) {
                let mut tile = [0u8; 512];
                let (low, high) = tile.split_at_mut(256);
                for ((src, lo), hi) in codes.chunks_exact(16)
                    .zip(low.chunks_exact_mut(8))
                    .zip(high.chunks_exact_mut(8))
                {
                    lo.copy_from_slice(&src[..8]);
                    hi.copy_from_slice(&src[8..]);
                }
                codes.copy_from_slice(&tile);
            }
        }
        Ok(bytes)
    }

    fn new(e: &DecodeEngine, v: &Vpack, n: usize, k: usize, projection: Projection) -> R<Self> {
        let m = v.manifest();
        let layout = if projection == Projection::Paired {
            PAIRED_LAYOUT
        } else {
            QPN_LAYOUT
        };
        require(
            m.logical_shape == [n, k] && m.group_size == 128 && m.layout_id == layout,
            "expected shape-matched G128 QPN matrix",
        )?;
        Self::from_trunk_tiles(e, n, k, &mut v.payload().to_vec(), projection)
    }
}
pub struct GpuLayerWeights {
    pub(crate) qkv_bias: Option<DeviceBuffer>,
    pub(crate) qkv_proj: Matrix,
    pub(crate) o_proj: Matrix,
    pub(crate) gate_up: Matrix,
    pub(crate) q_norm: Option<DeviceBuffer>,
    pub(crate) k_norm: Option<DeviceBuffer>,
    pub(crate) down_proj: Matrix,
    pub(crate) input_ln: DeviceBuffer,
    pub(crate) post_attn_ln: DeviceBuffer,
}
// All users of this storage execute serially on the owning engine's stream.
pub struct SerialScratch {
    norm1: DeviceBuffer,
    qkv: DeviceBuffer,
    qk: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    attn: DeviceBuffer,
    lse: DeviceBuffer,
    o: DeviceBuffer,
    norm2: DeviceBuffer,
    mid: DeviceBuffer,
    paged_work: Option<Rc<DeviceBuffer>>,
    wide_upload: Option<RefCell<(PinnedUpload, PinnedUpload)>>,
}
impl SerialScratch {
    fn device_bytes(&self) -> usize {
        [&self.norm1, &self.qkv, &self.qk, &self.cos, &self.sin, &self.attn,
         &self.lse, &self.o, &self.norm2, &self.mid]
            .into_iter()
            .map(DeviceBuffer::size_bytes)
            .sum::<usize>() + self.paged_work.as_ref().map_or(0, |work| work.size_bytes())
    }
}

#[derive(PartialEq)]
struct ScratchShape {
    model: ModelConfig,
    capacity: usize,
    rotary_dim: usize,
    scaling: Option<crate::model::Llama3Scaling>,
    paged: bool,
}

pub struct GpuLayerScratch {
    serial: Rc<SerialScratch>,
    counts_serial: bool,
    paged: Option<Pages>,
    k: DeviceBuffer,
    v: DeviceBuffer,
    split_full: Option<SplitKvDecode>,
    split_work: Option<DeviceBuffer>,
    capacity: usize,
    prefix: usize,
}

impl std::ops::Deref for GpuLayerScratch {
    type Target = SerialScratch;
    fn deref(&self) -> &Self::Target { &self.serial }
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum KvFormat {
    #[default]
    Fp32,
    Fp16,
    Int8,
    Q4,
}
struct Pages {
    format: KvFormat,
    table: DeviceBuffer,
    scales: Option<(DeviceBuffer, DeviceBuffer)>,
    work: Rc<DeviceBuffer>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeOptions {
    pub kv_format: KvFormat,
    pub graph: bool,
}
pub struct GpuLayer<'a> {
    e: &'a DecodeEngine,
    state: ResidentLayer,
}
pub(crate) struct ResidentLayer {
    pub(crate) rotary_dim: usize,
    window: usize,
    graphs: Option<[Option<CudaGraphExec>; 2]>,
    c: ModelConfig,
    pub(crate) weights: GpuLayerWeights,
    s: GpuLayerScratch,
}
impl ResidentLayer {
    /// Compare paged attention to the FP64 CPU oracle on exactly the same
    /// dequantized cache, also checking quantization of the newly written row.
    #[cfg(test)]
    pub(crate) fn verify_g64_attention(&self, pos: usize) -> R<()> {
        let s = &self.s;
        if let Some((ks, vs)) = s.paged.as_ref().and_then(|p| p.scales.as_ref()) {
            let mut attn = vec![0f32; self.c.q_width()];
            s.attn.copy_to(&mut attn)?;
            let mut qk = vec![0.; s.qk.size_bytes() / 4];
            s.qk.copy_to(&mut qk)?;
            let mut qkv = vec![0.; s.qkv.size_bytes() / 4];
            s.qkv.copy_to(&mut qkv)?;
            let decode = |data: &DeviceBuffer, sc: &DeviceBuffer, raw: &[f32]| -> R<Vec<f64>> {
                let mut v = vec![0u8; data.size_bytes()];
                data.copy_to(&mut v)?;
                let mut scales = vec![0u16; sc.size_bytes() / 2];
                sc.copy_to(&mut scales)?;
                let mut out = vec![];
                for t in 0..=pos {
                    for h in 0..self.c.num_kv_heads {
                        let row = (t / 128 * self.c.num_kv_heads + h) * 128 + t % 128;
                        for i in 0..128 {
                            let scale = voltasass_pack::fp16::f16_to_f64(scales[row * 2 + i / 64]);
                            let code = v[row * 128 + i] as i8;
                            let got = scale * f64::from(code);
                            if t == pos {
                                let x = f64::from(raw[h * 128 + i]);
                                assert!(
                                    (x - got).abs() <= scale * 0.57 + 1e-6,
                                    "pos={pos} h={h} i={i} scale={scale} code={code} raw={x}"
                                );
                            }
                            out.push(got);
                        }
                    }
                }
                Ok(out)
            };
            let k = decode(&s.k, ks, &qk[self.c.q_width()..])?;
            let v = decode(&s.v, vs, &qkv[self.c.q_width() + self.c.kv_width()..])?;
            let q = qk[..self.c.q_width()]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>();
            let y = voltasass_verify::causal_gqa_attention_f64(
                &q,
                &k,
                &v,
                voltasass_verify::AttentionShape {
                    queries: 1,
                    keys: pos + 1,
                    query_heads: self.c.num_q_heads,
                    kv_heads: self.c.num_kv_heads,
                    head_dim: 128,
                    query_start: pos,
                },
                None,
            );
            let r = voltasass_verify::error_report(
                &y.output,
                &attn.into_iter().map(f64::from).collect::<Vec<_>>(),
            );
            println!("G64 attention vs dequantized FP64 pos={pos}: {r:?}");
            assert!(r.l2_rel < 1e-5 && r.non_finite_count == 0);
        }
        Ok(())
    }
    pub(crate) fn set_graph(&mut self, enabled: bool) {
        self.graphs = enabled.then_some([None, None]);
    }
    /// O(1) KV cache rollback: rewind valid prefix length without copying or clearing memory.
    pub(crate) fn truncate_kv(&mut self, new_prefix: usize) -> R<()> {
        require(
            new_prefix <= self.s.capacity,
            "truncate_kv exceeds cache capacity",
        )?;
        self.s.prefix = new_prefix;
        Ok(())
    }
    pub(crate) fn kv_prefix(&self) -> usize {
        self.s.prefix
    }
    pub(crate) fn kv_bytes(&self) -> usize {
        let s = &self.s;
        let mut bytes = s.k.size_bytes() + s.v.size_bytes();
        if let Some(pg) = &s.paged {
            bytes += pg.table.size_bytes();
            if let Some((k, v)) = &pg.scales {
                bytes += k.size_bytes() + v.size_bytes();
            }
        }
        bytes
    }
    pub(crate) fn resident_bytes(&self) -> usize {
        let (s, w) = (&self.s, &self.weights);
        self.kv_bytes()
            + [
                &w.qkv_proj.data,
                &w.o_proj.data,
                &w.gate_up.data,
                &w.down_proj.data,
                &w.input_ln,
                &w.post_attn_ln,
            ]
            .into_iter()
            .map(DeviceBuffer::size_bytes)
            .sum::<usize>()
            + if s.counts_serial { s.serial.device_bytes() } else { 0 }
            + [&w.q_norm, &w.k_norm, &w.qkv_bias, &s.split_work]
                .into_iter()
                .flatten()
                .map(DeviceBuffer::size_bytes)
                .sum::<usize>()
            + usize::from(s.split_full.is_some()) * self.c.num_q_heads * 32 * 528
    }
}
pub struct Hidden<'a> {
    e: &'a DecodeEngine,
    x: DeviceBuffer,
}
impl Hidden<'_> {
    pub fn upload(&mut self, x: &[f32]) -> R<()> {
        require(
            std::mem::size_of_val(x) == self.x.size_bytes(),
            "hidden shape mismatch",
        )?;
        self.e.stream.synchronize()?;
        self.x.copy_from(x)?;
        // Order default-stream pageable HtoD before the nonblocking decode stream.
        self.e.ctx.synchronize()
    }
    pub fn download(&self) -> R<Vec<f32>> {
        self.e.stream.synchronize()?;
        let mut x = vec![0.; self.x.size_bytes() / 4];
        self.x.copy_to(&mut x)?;
        Ok(x)
    }
}
pub const STAGES: [&str; 12] = [
    "RMSNorm",
    "QKV GEMV",
    "Q head RMSNorm",
    "K head RMSNorm",
    "RoPE (Q + K)",
    "KV append",
    "GQA attention",
    "O GEMV",
    "Residual + RMSNorm",
    "Paired gate/up + SwiGLU",
    "Down GEMV (includes K32 residual add)",
    "Residual add (K16 only)",
];
pub struct DecodeEngine {
    pub(crate) extended_rope: Option<crate::model::ExtendedRope>,
    pub(crate) softcap: Option<(crate::arch_ext::GpuSoftcapRunner, f32)>,
    scratch: RefCell<Option<(ScratchShape, std::rc::Weak<SerialScratch>)>>,
    k32: RefCell<HashMap<(usize, usize, Projection), Rc<K32Kernel>>>,
    batch: prefill::Kernels,
    arg_tiles: CudaFunction,
    arg_final: CudaFunction,
    append16: CudaFunction,
    append8: CudaFunction,
    append_q4: CudaFunction,
    append16_devpos: CudaFunction,
    eager_prep_norm: CudaFunction,
    eager_prep_plain: CudaFunction,
    qkv_prep_paged16_norm: CudaFunction,
    qkv_prep_paged16_plain: CudaFunction,
    vec4_norms: HashMap<u32, (CudaFunction, CudaFunction)>,
    append8_devpos: CudaFunction,
    paged16: CudaFunction,
    paged8: CudaFunction,
    paged_q4: CudaFunction,
    paged16_gqa4: CudaFunction,
    paged8_gqa4: CudaFunction,
    paged16_devpos: CudaFunction,
    paged16_devpos_direct: CudaFunction,
    paged8_devpos: CudaFunction,
    merge_devpos: CudaFunction,
    pub(crate) ctx: CudaContext,
    stream: CudaStream,
    norm: CudaFunction,
    fused: CudaFunction,
    rope: CudaFunction,
    rope_devpos: CudaFunction,
    embed_devid: CudaFunction,
    append: CudaFunction,
    attn: CudaFunction,
    split: CudaFunction,
    merge: CudaFunction,
    copy: CudaFunction,
    gem4: CudaFunction,
    gem8: CudaFunction,
    gem_n16: CudaFunction,
    swiglu: CudaFunction,
    swiglu_n16: CudaFunction,
    add: CudaFunction,
}
impl DecodeEngine {
    pub fn set_final_logit_softcap(&mut self, cap: Option<f32>) -> R<()> {
        match cap {
            None => self.softcap = None,
            Some(c) if crate::arch_ext::valid_softcap(c) => {
                if let Some((_, old)) = &mut self.softcap {
                    *old = c;
                } else {
                    self.softcap =
                        Some((crate::arch_ext::GpuSoftcapRunner::new(self.ctx.clone())?, c));
                }
            }
            Some(_) => return Err(RuntimeError::InvalidArg("invalid final logit softcap")),
        }
        Ok(())
    }

    pub fn apply_final_logit_softcap(&self, logits: &DeviceBuffer) -> R<()> {
        crate::arch_ext::reject_external_capture(&self.stream)?;
        self.apply_model_logit_softcap(logits)
    }

    pub(crate) fn apply_model_logit_softcap(&self, logits: &DeviceBuffer) -> R<()> {
        if let Some((runner, cap)) = &self.softcap {
            runner.launch_model_owned(&self.stream, logits, logits, logits.size_bytes() / 4, *cap)?;
        }
        Ok(())
    }

    fn k32_kernel(&self, n: usize, k: usize, projection: Projection) -> R<Rc<K32Kernel>> {
        let mut kernels = self.k32.borrow_mut();
        if let Some(kernel) = kernels.get(&(n, k, projection)) {
            return Ok(Rc::clone(kernel));
        }
        let (manifest, image, config) = match projection {
            Projection::Down => build_w4a16_qpn_k32_gemv_add_cubin(n, k),
            _ => select_w4a16_qpn_k32_gemv_cubin(n, k, projection == Projection::Paired),
        };
        // SAFETY: both builders emit trusted workspace cubins with the GEMV ABI.
        let function = unsafe { self.ctx.load_trusted_cubin(&image) }?.get_function(&manifest.name)?;
        let kernel = Rc::new(K32Kernel { function, config });
        kernels.insert((n, k, projection), Rc::clone(&kernel));
        Ok(kernel)
    }

    pub fn has_hmma_prefill(&self) -> bool {
        self.batch.flash_hmma.is_some()
    }
    pub fn new(ctx: CudaContext) -> R<Self> {
        let load = |(m, b): (KernelManifest, Vec<u8>)| {
            // SAFETY: each image is a complete ELF produced by a workspace emitter.
            unsafe { ctx.load_trusted_cubin(&b) }?.get_function(&m.name)
        };
        let qkv_prep = |with_norm| {
            let image = crate::paged_append::build_qkv_prep_paged_fp16_devpos_cubin(with_norm, 128);
            // SAFETY: the workspace emitter supplies the fixed D=128 devpos ABI.
            unsafe { ctx.load_trusted_cubin(&image) }?.get_function("qkv_prep_paged_fp16_devpos")
        };
        let eager_prep = |with_norm| {
            let image = crate::paged_append::qkv_prep_cubin(with_norm, 128, false);
            // SAFETY: workspace emitter uses the host-position D=128 ABI.
            unsafe { ctx.load_trusted_cubin(&image) }?.get_function("qkv_prep_paged_fp16")
        };
        let mut vec4_norms = HashMap::new();
        for width in [1024, 5120, 6144, 7168, 8192] {
            vec4_norms.insert(
                width as u32,
                (load(build_rmsnorm_f32_vec4_cubin(width))?,
                 load(build_residual_add_rmsnorm_f32_vec4_cubin(width))?),
            );
        }
        Ok(Self {
            extended_rope: None,
            softcap: None,
            qkv_prep_paged16_norm: qkv_prep(true)?,
            qkv_prep_paged16_plain: qkv_prep(false)?,
            eager_prep_norm: eager_prep(true)?,
            eager_prep_plain: eager_prep(false)?,
            scratch: RefCell::default(),
            vec4_norms,
            stream: ctx.create_stream()?,
            k32: RefCell::default(),
            batch: prefill::Kernels::new(load)?,
            norm: load(build_rmsnorm_f32_cubin())?,
            fused: load(build_residual_add_rmsnorm_f32_cubin())?,
            rope: load(build_rope_f32_cubin())?,
            rope_devpos: load(build_rope_f32_devpos_cubin())?,
            embed_devid: load(build_embed_lookup_devid_f32_cubin())?,
            append: load(crate::append::image())?,
            arg_tiles: load(crate::argmax::image(false))?,
            arg_final: load(crate::argmax::image(true))?,
            append16: load(crate::paged_append::image(false))?,
            append8: load(crate::paged_append::image(true))?,
            append_q4: load(build_paged_append_q4_g64_cubin())?,
            append16_devpos: load(crate::paged_append::devpos(false))?,
            append8_devpos: load(crate::paged_append::devpos(true))?,
            paged16: load(build_gqa_decode_paged_fp16_stage1_cubin())?,
            paged8: load(build_gqa_decode_paged_int8_stage1_cubin())?,
            paged_q4: load(build_gqa_decode_paged_q4_g64_stage1_cubin())?,
            paged16_gqa4: load(build_gqa_decode_paged_fp16_gqa4_stage1_cubin())?,
            paged8_gqa4: load(build_gqa_decode_paged_int8_gqa4_stage1_cubin())?,
            // SAFETY: workspace emitter with the fixed first-page FP16 ABI.
            paged16_devpos_direct: unsafe { ctx.load_trusted_cubin(&build_gqa_decode_paged_fp16_gqa4_devpos_direct_cubin()) }?
                .get_function("gqa_decode_paged_fp16_gqa4_devpos_direct")?,
            paged16_devpos: load(build_gqa_decode_paged_fp16_gqa4_devpos_stage1_cubin())?,
            paged8_devpos: load(build_gqa_decode_paged_int8_gqa4_devpos_stage1_cubin())?,
            merge_devpos: load(build_gqa_decode_splitkv_merge_devpos_f32_cubin())?,
            attn: load(build_gqa_decode_attn_f32_cubin())?,
            split: load(build_gqa_decode_splitkv_stage1_f32_cubin())?,
            merge: load(build_gqa_decode_splitkv_merge_f32_cubin())?,
            copy: load(voltasass_toolchain::build_vec_copy_f32_cubin())?,
            gem4: load(build_w4a16_splitk_cubin(4, 8))?,
            gem8: load(build_w4a16_splitk_cubin(8, 8))?,
            gem_n16: load(build_w4a16_subtile_cubin(4, 2, false))?,
            swiglu: load(build_w4a16_qpn_paired_swiglu_cubin())?,
            swiglu_n16: load(build_w4a16_qpn_paired_swiglu_n16_cubin())?,
            add: load(voltasass_toolchain::build_vec_add_f32_cubin())?,
            ctx,
        })
    }
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }
    pub fn hidden(&self, x: &[f32]) -> R<Hidden<'_>> {
        let x = upload(&self.ctx, x)?;
        self.ctx.synchronize()?;
        Ok(Hidden { e: self, x })
    }
    pub fn layer(
        &self,
        c: ModelConfig,
        w: &PackedLayerWeights,
        capacity: usize,
    ) -> R<GpuLayer<'_>> {
        self.layer_with_options(c, w, capacity, DecodeOptions::default())
    }
    pub fn layer_with_options(
        &self,
        c: ModelConfig,
        w: &PackedLayerWeights,
        capacity: usize,
        opts: DecodeOptions,
    ) -> R<GpuLayer<'_>> {
        c.validate()?;
        let (h, i, kv) = (c.hidden_size, c.intermediate_size, c.kv_width());
        require(
            capacity > 0 && capacity <= u32::MAX as usize / kv,
            "cache exceeds append ABI",
        )?;
        require(
            w.input_ln.len() == h && w.post_attn_ln.len() == h,
            "gamma shape mismatch",
        )?;
        let ctx = &self.ctx;
        let head_norm = |w: &Option<Vec<f32>>| {
            w.as_ref()
                .map(|g| {
                    require(g.len() == c.head_dim, "head norm shape mismatch")?;
                    upload(ctx, g)
                })
                .transpose()
        };
        let weights = GpuLayerWeights {
            qkv_bias: w
                .qkv_bias
                .as_ref()
                .map(|v| {
                    require(v.len() == c.q_width() + 2 * kv, "bad qkv bias shape")?;
                    upload(ctx, v)
                })
                .transpose()?,
            qkv_proj: Matrix::new(self, &w.qkv_proj, c.q_width() + 2 * kv, h, Projection::Plain)?,
            o_proj: Matrix::new(self, &w.o_proj, h, c.q_width(), Projection::Plain)?,
            gate_up: Matrix::new(self, &w.gate_up, 2 * i, h, Projection::Paired)?,
            q_norm: head_norm(&w.q_norm)?,
            k_norm: head_norm(&w.k_norm)?,
            down_proj: Matrix::new(self, &w.down_proj, h, i, Projection::Down)?,
            input_ln: upload(ctx, &w.input_ln)?,
            post_attn_ln: upload(ctx, &w.post_attn_ln)?,
        };
        Ok(GpuLayer {
            e: self,
            state: self.resident(c, weights, capacity, opts)?,
        })
    }
    pub(crate) fn resident(
        &self,
        c: ModelConfig,
        weights: GpuLayerWeights,
        capacity: usize,
        opts: DecodeOptions,
    ) -> R<ResidentLayer> {
        self.resident_arch(c, weights, capacity, opts, None, None, c.head_dim)
    }
    pub(crate) fn resident_arch(
        &self,
        c: ModelConfig,
        weights: GpuLayerWeights,
        capacity: usize,
        opts: DecodeOptions,
        window: Option<usize>,
        scaling: Option<crate::model::Llama3Scaling>,
        rotary_dim: usize,
    ) -> R<ResidentLayer> {
        let window = window.unwrap_or(capacity).min(capacity);
        require(
            window > 0 && (window == capacity || opts.kv_format == KvFormat::Fp32),
            "sliding window beyond one window requires FP32 KV",
        )?;
        let ctx = &self.ctx;
        let (h, i, kv) = (c.hidden_size, c.intermediate_size, c.kv_width());
        require(
            capacity > 0 && capacity <= u32::MAX as usize / kv,
            "invalid cache capacity",
        )?;
        let alloc = |n: usize| ctx.alloc(n * 4);
        // The split-K kernel reads full G128 groups. Zero-initialize tails
        // once; producers only overwrite their logical output rows.
        let padded = |n: usize| upload(ctx, &vec![0f32; n.next_multiple_of(128)]);
        let fp32 = opts.kv_format == KvFormat::Fp32;
        let pages = capacity.div_ceil(128);
        require(
            fp32 || (c.head_dim == 128 && pages <= 65535),
            "paged KV requires D=128 and at most 65535 pages",
        )?;
        let bytes = match opts.kv_format {
            KvFormat::Fp32 => capacity * kv * 4,
            KvFormat::Fp16 => pages * 128 * kv * 2,
            KvFormat::Int8 => pages * 128 * kv,
            KvFormat::Q4 => pages * 128 * c.num_kv_heads * 64,
        };
        let shape = ScratchShape { model: c, capacity, rotary_dim, scaling, paged: !fp32 };
        let cached = self.scratch.borrow().as_ref()
            .filter(|(key, _)| *key == shape)
            .and_then(|(_, weak)| weak.upgrade());
        let counts_serial = cached.is_none();
        let serial = if let Some(serial) = cached {
            serial
        } else {
            let (cos, sin) = match &self.extended_rope {
                Some(crate::model::ExtendedRope::Yarn(y)) => y.cos_sin_table(capacity).map_err(RuntimeError::InvalidArg)?,
                Some(crate::model::ExtendedRope::LongRope { scaling, attention_factor }) => {
                    scaling.table_with_scale(capacity, attention_factor.unwrap_or_else(|| scaling.scaling_factor())).map_err(RuntimeError::InvalidArg)?
                }
                None => {
                    let half = rotary_dim / 2;
                    let freq: Vec<_> = (0..half)
                        .map(|j| c.rope_theta.powf(-(j as f64) / half as f64))
                        .map(|f| scaling.map_or(f, |s| s.frequency(f)))
                        .collect();
                    let mut cos = Vec::with_capacity(capacity * half);
                    let mut sin = Vec::with_capacity(capacity * half);
                    for pos in 0..capacity {
                        for &f in &freq {
                            let (s, t) = (pos as f64 * f).sin_cos();
                            cos.push(t as f32);
                            sin.push(s as f32);
                        }
                    }
                    (cos, sin)
                }
            };
            let serial = Rc::new(SerialScratch {
                norm1: padded(h)?,
                qkv: alloc(c.q_width() + 2 * kv)?,
                qk: alloc(c.q_width() + kv)?,
                cos: upload(ctx, &cos)?,
                sin: upload(ctx, &sin)?,
                attn: padded(c.q_width())?,
                lse: alloc(c.num_q_heads)?,
                o: alloc(h)?,
                norm2: padded(h)?,
                mid: padded(i)?,
                wide_upload: if c.head_dim == 256 {
                    Some(RefCell::new((
                        PinnedUpload::new(ctx, c.num_q_heads * 4)?,
                        PinnedUpload::new(ctx, c.q_width() * 4)?,
                    )))
                } else {
                    None
                },
                paged_work: if fp32 { None } else { Some(Rc::new(ctx.alloc(c.num_q_heads * pages * 528)?)) },
            });
            *self.scratch.borrow_mut() = Some((shape, Rc::downgrade(&serial)));
            serial
        };
        let s = GpuLayerScratch {
            paged: if fp32 {
                None
            } else {
                Some(Pages {
                    format: opts.kv_format,
                    table: upload(ctx, &(0..pages as u32).collect::<Vec<_>>())?,
                    scales: if matches!(opts.kv_format, KvFormat::Int8 | KvFormat::Q4) {
                        let bytes = pages * 128 * c.num_kv_heads * 4;
                        Some((ctx.alloc(bytes)?, ctx.alloc(bytes)?))
                    } else {
                        None
                    },
                    work: serial.paged_work.as_ref().unwrap().clone(),
                })
            },
            k: ctx.alloc(bytes)?,
            v: ctx.alloc(bytes)?,
            split_full: if fp32 && c.head_dim == 128 && capacity >= 64 {
                Some(SplitKvDecode::new(
                    ctx,
                    c.num_q_heads as u32,
                    c.num_kv_heads as u32,
                    capacity as u32,
                    32,
                )?)
            } else {
                None
            },
            split_work: if fp32 && c.head_dim == 128 && capacity > 64 {
                Some(ctx.alloc(c.num_q_heads * 32 * 528)?)
            } else {
                None
            },
            serial,
            counts_serial,
            capacity,
            prefix: 0,
        };
        ctx.synchronize()?;
        Ok(ResidentLayer {
            rotary_dim,
            window,
            c,
            weights,
            s,
            graphs: opts.graph.then_some([None, None]),
        })
    }
}

impl GpuLayer<'_> {
    /// Upload a complete head-major cache image (including unused capacity).
    /// Only `prefix` leading positions in each head are considered valid.
    pub fn set_cache(&mut self, k: &[f32], v: &[f32], prefix: usize) -> R<()> {
        require(
            k.len() == self.state.s.capacity * self.state.c.kv_width()
                && v.len() == k.len()
                && prefix <= self.state.s.capacity,
            "invalid cache image",
        )?;
        self.e.stream.synchronize()?;
        self.state.s.k.copy_from(k)?;
        self.state.s.v.copy_from(v)?;
        // Order default-stream pageable HtoD before the nonblocking decode stream.
        self.e.ctx.synchronize()?;
        self.state.s.prefix = prefix;
        Ok(())
    }
}

// All arguments are typed scalars on the caller's stack until cuLaunchKernel
// copies them. The private launch sites below match the emitters' ABI exactly.
macro_rules! launch_grid { ($e:expr,$f:expr,$grid:expr,$block:expr; $($arg:expr),*) => {{
    unsafe { $f.launch($grid,[$block,1,1],0,$e.stream.as_raw(),&mut [$(ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),*]) }
}}}
macro_rules! launch { ($e:expr,$f:expr,$grid:expr,$block:expr; $($arg:expr),*) => {{
    launch_grid!($e,$f,[$grid,1,1],$block;$($arg),*)
}}}
impl K32Kernel {
    fn launch(&self, e: &DecodeEngine, w: &Matrix, x: u64, y: u64) -> R<()> {
        launch_grid!(e,self.function,self.config.grid,self.config.block[0];x,w.data.device_ptr(),y,w.n,w.k,w.code_bytes,w.pk)
    }
}

pub(crate) fn gem(e: &DecodeEngine, w: &Matrix, x: u64, y: u64) -> R<()> {
    if let Some(decode) = &w.decode {
        return decode.launch(e, w, x, y);
    }
    let n32 = w.n.div_ceil(32);
    if n32 <= 256 && w.k >= 4096 {
        return launch!(e,e.gem_n16,n32*2,128;x,w.data.device_ptr(),y,w.n,w.k,w.code_bytes,w.pk);
    }
    let four = (w.n, w.k) == (6144, 4096);
    let f = if four { &e.gem4 } else { &e.gem8 };
    launch!(e,f,n32,if four{128}else{256};x,w.data.device_ptr(),y,w.n,w.k,w.code_bytes,w.pk)
}
pub(crate) fn swiglu_gem(e: &DecodeEngine, gu: &Matrix, x: u64, y: u64) -> R<()> {
    if let Some(decode) = &gu.decode {
        return decode.launch(e, gu, x, y);
    }
    let n32 = gu.n.div_ceil(32);
    if n32 <= 1024 && gu.k >= 1024 {
        launch!(e,e.swiglu_n16,n32*2,128;x,gu.data.device_ptr(),y,gu.n,gu.k,gu.code_bytes,gu.pk)
    } else {
        launch!(e,e.swiglu,n32,256;x,gu.data.device_ptr(),y,gu.n,gu.k,gu.code_bytes,gu.pk)
    }
}
#[path = "prefill.rs"]
pub(crate) mod prefill;
#[path = "qwen4.rs"]
pub mod qwen4;
#[path = "hybrid.rs"]
pub mod hybrid;
#[path = "verify_batch.rs"]
pub(crate) mod verify_batch;
impl DecodeEngine {
    pub(crate) fn rmsnorm_ptr(
        &self,
        x: u64,
        gamma: u64,
        out: u64,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> R<()> {
        if rows == 1 && (x | gamma | out) % 16 == 0 {
            if let Some((plain, _)) = self.vec4_norms.get(&width) {
                return launch!(self,plain,1,NORM_VEC4_THREADS;x,gamma,out,rows,width,eps);
            }
        }
        launch!(self,self.norm,rows,NORM_THREADS;x,gamma,out,rows,width,eps)
    }
    fn residual_norm(&self, x: u64, residual: u64, gamma: u64, out: u64, width: u32, eps: f32) -> R<()> {
        // All four pointers are bases of resident device allocations.
        let (kernel, threads) = match self.vec4_norms.get(&width) {
            Some((_, fused)) => (fused, NORM_VEC4_THREADS),
            None => (&self.fused, NORM_THREADS),
        };
        launch!(self,kernel,1,threads;x,residual,gamma,residual,out,1u32,width,eps)
    }
    pub(crate) fn reduce(
        &self,
        logits: &DeviceBuffer,
        tmp: &DeviceBuffer,
        out: &DeviceBuffer,
    ) -> R<()> {
        let n = (logits.size_bytes() / 4) as u32;
        let blocks = crate::argmax::blocks(n);
        let stride = blocks * 32;
        launch!(self,self.arg_tiles,blocks,32;logits.device_ptr(),tmp.device_ptr(),n,stride,n.div_ceil(stride))?;
        launch!(self,self.arg_final,1,32;tmp.device_ptr(),out.device_ptr(),blocks,32u32,blocks.div_ceil(32))
    }
    pub(crate) fn embedding(&self, table: &DeviceBuffer, token: usize, x: &DeviceBuffer) -> R<()> {
        let h = (x.size_bytes() / 4) as u32;
        launch!(self,self.copy,h.div_ceil(128),128;table.device_ptr()+(token*x.size_bytes()) as u64,x.device_ptr(),h)
    }
    pub(crate) fn embedding_devid(
        &self,
        table: &DeviceBuffer,
        token_id_dev_ptr: u64,
        x: &DeviceBuffer,
    ) -> R<()> {
        let h = (x.size_bytes() / 4) as u32;
        launch!(self,self.embed_devid,h.div_ceil(512).max(1),128;table.device_ptr(),token_id_dev_ptr,x.device_ptr(),h)
    }
    pub(crate) fn final_norm(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        out: &DeviceBuffer,
        eps: f32,
    ) -> R<()> {
        self.rmsnorm_ptr(x.device_ptr(), gamma.device_ptr(), out.device_ptr(), 1, (x.size_bytes()/4) as u32, eps)
    }
}
/// Enqueue one layer, overwriting `x`. `pos` may append or rewind but not
/// skip uninitialized keys. No host/device allocations, copies or waits.
pub fn forward_decode_layer(layer: &mut GpuLayer<'_>, x: &mut Hidden<'_>, pos: usize) -> R<()> {
    run(layer, x, pos, None)
}
/// Benchmark-only path. Unlike normal decode, records/synchronizes CUDA
/// events at each stage boundary. Durations are in microseconds.
pub fn profile_decode_layer(
    layer: &mut GpuLayer<'_>,
    x: &mut Hidden<'_>,
    pos: usize,
) -> R<[f64; 12]> {
    let mut us = [0.; 12];
    run(layer, x, pos, Some(&mut us))?;
    Ok(us)
}
fn run(
    layer: &mut GpuLayer<'_>,
    x: &mut Hidden<'_>,
    pos: usize,
    profile: Option<&mut [f64; 12]>,
) -> R<()> {
    require(
        ptr::eq(layer.e, x.e),
        "hidden state belongs to another engine",
    )?;
    run_resident(layer.e, &mut layer.state, &x.x, pos, profile)
}
// Current SM70 attention images accept D=64/128. Use the host oracle for
// wide heads until a D=256 kernel is available. Gather only the live window.
fn wide_attention(
    e: &DecodeEngine,
    c: ModelConfig,
    s: &mut GpuLayerScratch,
    pos: usize,
    window: usize,
) -> R<()> {
    use voltasass_verify::{causal_gqa_attention_f64, AttentionShape};
    let keys = (pos + 1).min(window);
    let width = keys * c.kv_width();
    let tmp = e.ctx.alloc(width * 4)?;
    let gather = |buf: &DeviceBuffer| -> R<Vec<f64>> {
        let start = ((pos + 1 - keys) * c.head_dim * 4) as u64;
        for first in (0..keys).step_by(65535) {
            prefill::layout(
                e,
                &e.batch.copy,
                buf.device_ptr() + start + (first * c.head_dim * 4) as u64,
                tmp.device_ptr() + (first * c.kv_width() * 4) as u64,
                [0; 2],
                [
                    c.head_dim as u32,
                    (keys - first).min(65535) as u32,
                    c.num_kv_heads as u32,
                ],
                [c.head_dim as u32, (s.capacity * c.head_dim) as u32],
                [c.kv_width() as u32, c.head_dim as u32],
            )?;
        }
        e.stream.synchronize()?;
        let mut data = vec![0f32; width];
        tmp.copy_to(&mut data)?;
        Ok(data.into_iter().map(f64::from).collect())
    };
    let k = gather(&s.k)?;
    let v = gather(&s.v)?;
    let mut q = vec![0f32; c.q_width()];
    s.qk.copy_to(&mut q)?;
    let result = causal_gqa_attention_f64(
        &q.into_iter().map(f64::from).collect::<Vec<_>>(),
        &k,
        &v,
        AttentionShape {
            queries: 1,
            keys,
            query_heads: c.num_q_heads,
            kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            query_start: keys - 1,
        },
        None,
    );
    let lse: Vec<_> = result.lse.into_iter().map(|v| v as f32).collect();
    let attn: Vec<_> = result.output.into_iter().map(|v| v as f32).collect();
    let mut uploads = s.wide_upload.as_ref().expect("D=256 upload buffers").borrow_mut();
    // SAFETY: these private, disjoint staging areas are reused only after the
    // previous invocation drained this stream, including partial submissions.
    let submitted = unsafe {
        uploads.0.enqueue(&lse, &s.lse, &e.stream)
            .and_then(|()| uploads.1.enqueue(&attn, &s.attn, &e.stream))
    };
    e.stream.synchronize()?;
    submitted
}
pub(crate) fn run_resident(
    e: &DecodeEngine,
    layer: &mut ResidentLayer,
    x: &DeviceBuffer,
    pos: usize,
    mut profile: Option<&mut [f64; 12]>,
) -> R<()> {
    let ResidentLayer {
        rotary_dim,
        window,
        c,
        weights: w,
        s,
        graphs,
    } = layer;
    require(
        x.size_bytes() == 4 * c.hidden_size,
        "hidden state belongs to another stream or shape",
    )?;
    require(
        pos < s.capacity && pos <= s.prefix,
        "position exceeds cache or skips uninitialized prefix",
    )?;
    macro_rules! stage {
        ($idx:expr,$work:expr) => {{
            let t = if profile.is_some() {
                Some(CudaTimer::start(&e.stream)?)
            } else {
                None
            };
            $work?;
            if let (Some(t), Some(p)) = (t, profile.as_deref_mut()) {
                p[$idx] = f64::from(t.elapsed_ms()?) * 1000.;
            }
        }};
    }
    let p = DeviceBuffer::device_ptr;
    let (h, d, hq, hk) = (
        c.hidden_size as u32,
        c.head_dim as u32,
        c.num_q_heads as u32,
        c.num_kv_heads as u32,
    );
    let kv = hk * d;
    let seq = (pos + 1) as u32;
    let rot = (pos * *rotary_dim / 2 * 4) as u64;
    let token = (pos * c.head_dim * 4) as u64;
    let q = p(&s.qk);
    let k = q + 4 * u64::from(hq * d);
    let raw_k = p(&s.qkv) + 4 * u64::from(hq * d);
    let v = raw_k + 4 * u64::from(kv);
    let prep = if d == 128 && *rotary_dim == 128 && s.paged.as_ref().is_some_and(|pg| pg.scales.is_none()) {
        match (&w.q_norm, &w.k_norm) {
            (Some(qg), Some(kg)) => Some((&e.eager_prep_norm, p(qg), p(kg))),
            (None, None) => Some((&e.eager_prep_plain, 0, 0)),
            _ => None,
        }
    } else { None };
    let pre = || -> R<()> {
        stage!(
            0,
            e.rmsnorm_ptr(p(x), p(&w.input_ln), p(&s.norm1), 1, h, c.rms_eps)
        );
        stage!(1, gem(e, &w.qkv_proj, p(&s.norm1), p(&s.qkv)));
        if let Some(bias) = &w.qkv_bias {
            let width = hq * d + 2 * kv;
            launch!(e,e.add,width.div_ceil(128),128;p(&s.qkv),p(bias),p(&s.qkv),width)?;
        }
        if prep.is_some() { return Ok(()); }
        // RMSNorm reduces a complete row before writing; in-place is safe.
        if let Some(g) = &w.q_norm {
            stage!(
                2,
                launch!(e,e.norm,hq,NORM_THREADS;p(&s.qkv),p(g),p(&s.qkv),hq,d,c.rms_eps)
            );
        }
        if let Some(g) = &w.k_norm {
            stage!(
                3,
                launch!(e,e.norm,hk,NORM_THREADS;raw_k,p(g),raw_k,hk,d,c.rms_eps)
            );
        }
        Ok(())
    };
    segment(&e.stream, graphs.as_mut().map(|g| &mut g[0]), pre)?;
    if let Some((kernel, q_gamma, k_gamma)) = prep {
        stage!(4, launch!(e,kernel,hq+hk,64;p(&s.qkv),q_gamma,k_gamma,p(&s.cos),p(&s.sin),q,p(&s.k),p(&s.v),pos as u32,hq,hk,c.rms_eps));
    } else {
        stage!(
            4,
            if *rotary_dim == c.head_dim && d <= 128 {
                launch!(e,e.rope,hq+hk,64;p(&s.qkv),p(&s.cos)+rot,p(&s.sin)+rot,q,hq+hk,d)
            } else {
                let width = (hq+hk)*d;
                launch!(e,e.copy,width.div_ceil(128),128;p(&s.qkv),q,width)?;
                prefill::layout(e, &e.batch.rope, q, q, [p(&s.cos)+rot,p(&s.sin)+rot],
                    [*rotary_dim as u32 / 2, 1, hq+hk], [width,d], [width,d])
            }
        );
        if let Some(pg) = &s.paged {
            if pg.format == KvFormat::Q4 {
                let (ks, vs) = pg.scales.as_ref().expect("Q4 paged scales");
                stage!(
                    5,
                    launch!(
                        e, e.append_q4, hk, 32;
                        k, v, p(&s.k), p(&s.v), p(ks), p(vs), p(&pg.table), hk, pos as u32
                    )
                );
            } else {
                // Single-sequence identity page table, allocated once. Only slot and
                // physical-page base change; the head stride is always 128 tokens.
                let row = (pos / 128 * c.num_kv_heads * 128 + pos % 128) as u64;
                if let Some((ks, vs)) = &pg.scales {
                    stage!(
                        5,
                        launch!(e,e.append8,hk,32;k,v,p(&s.k)+row*128,p(&s.v)+row*128,p(ks)+row*4,p(vs)+row*4)
                    );
                } else {
                    stage!(
                        5,
                        launch!(e,e.append16,hk,32;k,v,p(&s.k)+row*256,p(&s.v)+row*256)
                    );
                }
            }
        } else if d == 256 {
            for (src, dst) in [(k,p(&s.k)),(v,p(&s.v))] {
                prefill::layout(e, &e.batch.copy, src, dst+token, [0;2], [d,1,hk],
                    [0,d],[0,(s.capacity*c.head_dim) as u32])?;
            }
        } else {
            stage!(
                5,
                launch!(e,e.append,hk,d;k,v,p(&s.k)+token,p(&s.v)+token,(s.capacity*c.head_dim) as u32)
            );
        }
    }
    // Stable GQA ABI assumes KV head stride = seq*D. At shorter
    // prefixes, slice each KV head independently rather than moving history.
    let groups = if pos + 1 == s.capacity { 1 } else { hk };
    let q_per = hq / groups;
    let mut attn = || -> R<()> {
        if d == 256 { return wide_attention(e, *c, s, pos, *window); }
        let scale = 1f32 / (d as f32).sqrt();
        if pos + 1 > *window {
            let visible = *window as u32;
            let group = hq / hk;
            for g in 0..hk {
                let qo = u64::from(g * group * d) * 4;
                let ko = (g as usize * s.capacity + pos + 1 - *window) as u64 * u64::from(d) * 4;
                launch!(e,e.attn,group,32;q+qo,p(&s.k)+ko,p(&s.v)+ko,p(&s.attn)+qo,p(&s.lse)+u64::from(g*group)*4,group,1u32,visible,d,scale)?;
            }
            return Ok(());
        }
        if let Some(pg) = &s.paged {
            let splits = seq.div_ceil(128);
            let tail = seq - (splits - 1) * 128;
            let group = hq / hk;
            if pg.format == KvFormat::Q4 {
                let (ks, vs) = pg.scales.as_ref().expect("Q4 paged scales");
                let gx = hk * group.div_ceil(4);
                launch_grid!(
                    e, e.paged_q4, [gx, splits, 1], 128;
                    q, p(&s.k), p(&s.v), p(&pg.table), p(ks), p(vs), p(&pg.work),
                    group, hk, splits, tail, scale
                )?;
            } else if group >= 2 {
                let gx = hk * group.div_ceil(4);
                if let Some((ks, vs)) = &pg.scales {
                    launch_grid!(e,e.paged8_gqa4,[gx,splits,1],128;q,p(&s.k),p(&s.v),p(&pg.table),p(ks),p(vs),p(&pg.work),group,hk,splits,tail,scale)?;
                } else {
                    launch_grid!(e,e.paged16_gqa4,[gx,splits,1],128;q,p(&s.k),p(&s.v),p(&pg.table),p(&pg.work),group,hk,splits,tail,scale)?;
                }
            } else if let Some((ks, vs)) = &pg.scales {
                launch_grid!(e,e.paged8,[hq,splits,1],32;q,p(&s.k),p(&s.v),p(&pg.table),p(ks),p(vs),p(&pg.work),group,hk,splits,tail,scale)?;
            } else {
                launch_grid!(e,e.paged16,[hq,splits,1],32;q,p(&s.k),p(&s.v),p(&pg.table),p(&pg.work),group,hk,splits,tail,scale)?;
            }
            return launch!(e,e.merge,hq,32;p(&pg.work),p(&s.attn),p(&s.lse),splits);
        }
        if let Some(runner) = s.split_full.as_ref().filter(|_| seq as usize == s.capacity) {
            // The resident contiguous KV images have exactly the shape used
            // to construct this runner; all buffers share its stream/context.
            return unsafe {
                runner.launch(&e.stream, q, p(&s.k), p(&s.v), p(&s.attn), p(&s.lse), scale)
            };
        }
        if let Some(work) = s.split_work.as_ref().filter(|_| seq >= 64) {
            // SplitKvDecode::new fixes seq_len at construction. Use its same
            // two cubins/ABI, with head stride = capacity and base/rem derived
            // from the *live* seq. This avoids per-step runners or cache copies.
            let splits = 32u32;
            let stride = s.capacity as u32;
            let group = hq / hk;
            let base = seq / splits;
            let rem = seq % splits;
            launch_grid!(e,e.split,[hq,splits,1],32;q,p(&s.k),p(&s.v),p(work),group,stride,splits,base,rem,scale)?;
            return launch!(e,e.merge,hq,32;p(work),p(&s.attn),p(&s.lse),splits);
        }
        for g in 0..groups {
            let qo = u64::from(g * q_per * d) * 4;
            let ko = g as u64 * s.capacity as u64 * u64::from(d) * 4;
            launch!(e,e.attn,q_per,32;q+qo,p(&s.k)+ko,p(&s.v)+ko,p(&s.attn)+qo,p(&s.lse)+u64::from(g*q_per)*4,q_per,hk/groups,seq,d,1f32/(d as f32).sqrt())?;
        }
        Ok(())
    };
    stage!(6, attn());
    let post = || -> R<()> {
        stage!(7, gem(e, &w.o_proj, p(&s.attn), p(&s.o)));
        stage!(
            8,
            e.residual_norm(p(&s.o), p(x), p(&w.post_attn_ln), p(&s.norm2), h, c.rms_eps)
        );
        let gu = &w.gate_up;
        stage!(9, swiglu_gem(e, gu, p(&s.norm2), p(&s.mid)));
        if let Some(decode) = &w.down_proj.decode {
            stage!(10, decode.launch(e, &w.down_proj, p(&s.mid), p(x)));
        } else {
            stage!(10, gem(e, &w.down_proj, p(&s.mid), p(&s.o)));
            stage!(11, launch!(e,e.add,h.div_ceil(128),128;p(&s.o),p(x),p(x),h));
        }
        Ok(())
    };
    segment(&e.stream, graphs.as_mut().map(|g| &mut g[1]), post)?;
    s.prefix = pos + 1;
    Ok(())
}
/// Position-independent full-layer enqueue for whole-model CUDA Graph capture.
/// Reads the current sequence position from `pos_dev_ptr` (`*const u32`) on GPU.
pub(crate) fn run_resident_devpos(
    e: &DecodeEngine,
    layer: &ResidentLayer,
    x: &DeviceBuffer,
    pos_dev_ptr: u64,
    max_splits: u32,
) -> R<()> {
    let ResidentLayer {
        c,
        weights: w,
        s,
        ..
    } = layer;
    let pg = s
        .paged
        .as_ref()
        .ok_or(RuntimeError::InvalidArg("devpos graph requires paged KV"))?;
    require(
        pg.format != KvFormat::Q4,
        "devpos graph does not support Q4 paged KV",
    )?;
    let p = DeviceBuffer::device_ptr;
    let (h, d, hq, hk) = (
        c.hidden_size as u32,
        c.head_dim as u32,
        c.num_q_heads as u32,
        c.num_kv_heads as u32,
    );
    let kv = hk * d;
    let group = hq / hk;
    let gx = hk * group.div_ceil(4);
    let scale = 1f32 / (d as f32).sqrt();
    let q = p(&s.qk);
    let k = q + 4 * u64::from(hq * d);
    let raw_k = p(&s.qkv) + 4 * u64::from(hq * d);
    let v = raw_k + 4 * u64::from(kv);

    e.rmsnorm_ptr(p(x), p(&w.input_ln), p(&s.norm1), 1, h, c.rms_eps)?;
    gem(e, &w.qkv_proj, p(&s.norm1), p(&s.qkv))?;
    if let Some(bias) = &w.qkv_bias {
        let width = hq * d + 2 * kv;
        launch!(e,e.add,width.div_ceil(128),128;p(&s.qkv),p(bias),p(&s.qkv),width)?;
    }
    let prep = match (&w.q_norm, &w.k_norm) {
        (Some(qg), Some(kg)) => Some((&e.qkv_prep_paged16_norm, p(qg), p(kg))),
        (None, None) => Some((&e.qkv_prep_paged16_plain, 0, 0)),
        _ => None,
    };
    if let Some((kernel, q_gamma, k_gamma)) = prep.filter(|_| d == 128 && pg.scales.is_none()) {
        launch!(e,kernel,hq+hk,64;p(&s.qkv),q_gamma,k_gamma,p(&s.cos),p(&s.sin),q,p(&s.k),p(&s.v),pos_dev_ptr,hq,hk,c.rms_eps)?;
    } else {
        if let Some(g) = &w.q_norm {
            launch!(e,e.norm,hq,NORM_THREADS;p(&s.qkv),p(g),p(&s.qkv),hq,d,c.rms_eps)?;
        }
        if let Some(g) = &w.k_norm {
            launch!(e,e.norm,hk,NORM_THREADS;raw_k,p(g),raw_k,hk,d,c.rms_eps)?;
        }
        launch!(e,e.rope_devpos,hq+hk,64;p(&s.qkv),p(&s.cos),p(&s.sin),q,pos_dev_ptr,hq+hk,d)?;
        if let Some((ks, vs)) = &pg.scales {
            launch!(e,e.append8_devpos,hk,32;k,v,p(&s.k),p(&s.v),p(ks),p(vs),pos_dev_ptr,hk)?;
        } else {
            launch!(e,e.append16_devpos,hk,32;k,v,p(&s.k),p(&s.v),pos_dev_ptr,hk)?;
        }
    }
    if d == 128 && pg.scales.is_none() && max_splits == 1 && group >= 2 {
        launch!(e,e.paged16_devpos_direct,gx,128;q,p(&s.k),p(&s.v),p(&pg.table),p(&s.attn),p(&s.lse),pos_dev_ptr,group,hk,scale)?;
    } else {
        if let Some((ks, vs)) = &pg.scales {
            launch_grid!(e,e.paged8_devpos,[gx,max_splits,1],128;q,p(&s.k),p(&s.v),p(&pg.table),p(ks),p(vs),p(&pg.work),pos_dev_ptr,group,hk,scale)?;
        } else {
            launch_grid!(e,e.paged16_devpos,[gx,max_splits,1],128;q,p(&s.k),p(&s.v),p(&pg.table),p(&pg.work),pos_dev_ptr,group,hk,scale)?;
        }
        launch!(e,e.merge_devpos,hq,32;p(&pg.work),p(&s.attn),p(&s.lse),pos_dev_ptr)?;
    }
    gem(e, &w.o_proj, p(&s.attn), p(&s.o))?;
    e.residual_norm(p(&s.o), p(x), p(&w.post_attn_ln), p(&s.norm2), h, c.rms_eps)?;
    swiglu_gem(e, &w.gate_up, p(&s.norm2), p(&s.mid))?;
    if let Some(decode) = &w.down_proj.decode {
        return decode.launch(e, &w.down_proj, p(&s.mid), p(x));
    }
    gem(e, &w.down_proj, p(&s.mid), p(&s.o))?;
    launch!(e,e.add,h.div_ceil(128),128;p(&s.o),p(x),p(x),h)
}
/// A cache slot is tied to one resident set of pointers; only position-
/// independent blocks are captured. Always end capture, even on launch error.
pub(crate) fn segment(
    stream: &CudaStream,
    slot: Option<&mut Option<CudaGraphExec>>,
    work: impl FnOnce() -> R<()>,
) -> R<()> {
    let Some(slot) = slot else { return work() };
    if slot.is_none() {
        stream.begin_capture()?;
        let result = work();
        let graph = stream.end_capture();
        result?;
        *slot = Some(graph?.instantiate()?);
    }
    slot.as_ref().unwrap().launch(stream)
}

#[test]
fn append_g64_codes_and_scales() -> R<()> {
    use voltasass_pack::fp16::f16_to_f64;
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let e = DecodeEngine::new(ctx.clone())?;
    let x: Vec<_> = (0..256)
        .map(|j| (((j * 17) % 127) as f32 - 60.) * (1 + j / 64) as f32 * 0.01)
        .collect();
    let k = upload(&ctx, &x)?;
    let a = ctx.alloc(2 * 128 * 128)?;
    let b = ctx.alloc(a.size_bytes())?;
    let s = ctx.alloc(2 * 128 * 4)?;
    let t = ctx.alloc(s.size_bytes())?;
    ctx.synchronize()?;
    launch!(&e,e.append8,2,32;k.device_ptr(),k.device_ptr(),a.device_ptr(),b.device_ptr(),s.device_ptr(),t.device_ptr())?;
    e.stream.synchronize()?;
    let mut codes = vec![0u8; a.size_bytes()];
    let mut scales = vec![0u16; s.size_bytes() / 2];
    a.copy_to(&mut codes)?;
    s.copy_to(&mut scales)?;
    for (j, chunk) in x.chunks_exact(64).enumerate() {
        let scale = chunk.iter().map(|x| x.abs()).fold(0f32, f32::max) / 127.;
        let stored = f16_to_f64(scales[j / 2 * 256 + j % 2]) as f32;
        assert!(
            (stored - scale).abs() < 0.001 * scale,
            "group {j}: {stored} vs {scale}"
        );
        for (i, &x) in chunk.iter().enumerate() {
            let q = codes[j / 2 * 128 * 128 + j % 2 * 64 + i] as i8;
            assert!(
                (f32::from(q) - x / scale).abs() <= 0.5001,
                "group {j} i={i} x={x} q={q} scale={scale}"
            );
        }
    }
    Ok(())
}
