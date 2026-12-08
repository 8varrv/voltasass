//! Model architecture extensions for Tesla V100 (SM70):
//! 1. Dynamic Multi-LoRA + native SM70 SASS kernels (`lora_down_f32`, `lora_up_add_f32`)
//! 2. MLA (Multi-Head Latent Attention — DeepSeek-V3 / Kimi) with standard & weight-absorbed paths
//! 3. Gemma 2/3/4 Logit Soft-Capping (CPU + native SM70 SASS `MUFU.EX2`/`MUFU.RCP`) & YaRN / LongRoPE
//! 4. 4-bit KV cache quantization (`KvQuantQ4G64`: Symmetric Q4_0-G64 & Asymmetric KIVI-G64)

use std::collections::HashMap;
use std::ffi::c_void;

use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};
use voltasass_pack::fp16::{f16_to_f32, f32_to_f16};
use voltasass_runtime::{
    CudaContext, CudaFunction, CudaModule, CudaStream, CudaTimer, DeviceBuffer, RuntimeError,
};
use voltasass_toolchain::{cubin::emit_cubin, isa::*};

// ============================================================================
// SM70 SASS Code Builder
// ============================================================================

struct SassBuilder {
    code: Vec<Instruction>,
}

impl SassBuilder {
    fn new() -> Self {
        Self { code: Vec::new() }
    }

    fn pc(&self) -> usize {
        self.code.len()
    }

    fn issue(&mut self, inst: Instruction, ctrl: ControlCode) -> usize {
        let idx = self.code.len();
        self.code
            .push(inst.control(ctrl).expect("valid SM70 control code"));
        idx
    }

    fn op(&mut self, inst: Instruction) -> usize {
        self.issue(inst, ControlCode::with_stall(15))
    }

    fn op_wait(&mut self, inst: Instruction, wait_mask: u8) -> usize {
        self.issue(
            inst,
            ControlCode {
                wait_mask,
                ..ControlCode::with_stall(15)
            },
        )
    }

    fn write_sb(&mut self, inst: Instruction, sb: u8) -> usize {
        self.issue(
            inst,
            ControlCode {
                write_sb: sb,
                ..ControlCode::with_stall(1)
            },
        )
    }

    fn result(&mut self, inst: Instruction) {
        self.issue(
            inst,
            ControlCode {
                write_sb: 0,
                ..ControlCode::with_stall(6)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 1,
                ..ControlCode::with_stall(6)
            },
        );
    }

    fn store(&mut self, inst: Instruction) {
        self.issue(
            inst,
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(6)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 2,
                ..ControlCode::with_stall(6)
            },
        );
    }

    fn load_params(&mut self, manifest: &KernelManifest, regs: &[u8]) {
        let (offsets, _) = layout_kernel_params(&manifest.params);
        assert_eq!(offsets.len(), regs.len());
        for ((off, size), &r) in offsets.into_iter().zip(regs) {
            let cb_off = (PARAM_CBANK_BASE + off) as u16;
            self.op(mov_cbank(r, cb_off));
            if size == 8 {
                self.op(mov_cbank(r + 1, cb_off + 4));
            }
        }
    }

    fn emit_back_branch(&mut self, target_idx: usize, pred: u8, neg: bool) {
        let branch_idx = self.code.len();
        let delta = ((target_idx as i64) - (branch_idx as i64 + 1)) * 16;
        self.issue(bra(delta).pred(pred, neg), ControlCode::with_stall(6));
    }

    fn finish(mut self, manifest: KernelManifest) -> (KernelManifest, Vec<u8>) {
        self.issue(exit(), ControlCode::with_stall(6));
        let cubin = emit_cubin(&manifest, &self.code);
        (manifest, cubin)
    }
}

// ============================================================================
// 1. Dynamic Multi-LoRA + Native SM70 SASS Kernels
// ============================================================================

/// Low-rank adapter holding `A: [rank, in_dim]` and `B: [out_dim, rank]` (FP32 row-major),
/// with effective scaling factor `alpha / rank`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub id: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraAdapter {
    pub fn new(
        id: impl Into<String>,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self, String> {
        let adapter = Self {
            id: id.into(),
            rank,
            in_dim,
            out_dim,
            alpha,
            a,
            b,
        };
        adapter.validate()?;
        Ok(adapter)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.id.is_empty()
            || !self.alpha.is_finite()
            || self.rank == 0
            || self.in_dim == 0
            || self.out_dim == 0
            || self.rank > i32::MAX as usize / 4
            || self.in_dim > i32::MAX as usize / 4
            || self.out_dim > i32::MAX as usize
            || self.rank.checked_mul(self.in_dim) != Some(self.a.len())
            || self.rank.checked_mul(self.out_dim) != Some(self.b.len())
        {
            return Err("invalid LoRA dimensions, identifier, or scale");
        }
        if !self.a.iter().chain(&self.b).all(|x| x.is_finite()) {
            return Err("non-finite LoRA matrix weight");
        }
        Ok(())
    }

    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// CPU FP64 reference: `y[o] = y_base[o] + scale * dot(B[o], A * x)`.
    pub fn apply_cpu_f64(&self, x: &[f32], y_base: &[f32]) -> Result<Vec<f64>, String> {
        self.validate()?;
        if x.len() != self.in_dim || y_base.len() != self.out_dim {
            return Err("input/output dimension mismatch".into());
        }
        if self.alpha == 0. {
            return Ok(y_base.iter().copied().map(f64::from).collect());
        }
        let mut tmp = vec![0.0f64; self.rank];
        for (r, tmp_r) in tmp.iter_mut().enumerate() {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f64;
            for (&av, &xv) in row.iter().zip(x.iter()) {
                acc += f64::from(av) * f64::from(xv);
            }
            *tmp_r = acc;
        }
        let scale = f64::from(self.scale());
        let mut out = Vec::with_capacity(self.out_dim);
        for (o, &yb) in y_base.iter().enumerate() {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f64;
            for (&bv, &tv) in row.iter().zip(tmp.iter()) {
                acc += f64::from(bv) * tv;
            }
            out.push(f64::from(yb) + scale * acc);
        }
        Ok(out)
    }
}

/// Registry managing multiple LoRA adapters with dynamic hot-swapping by adapter ID.
#[derive(Debug, Default)]
pub struct MultiLoraRegistry {
    adapters: HashMap<String, LoraAdapter>,
    active_id: Option<String>,
}

impl MultiLoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, adapter: LoraAdapter) {
        self.adapters.insert(adapter.id.clone(), adapter);
    }

    pub fn activate(&mut self, id: &str) -> Result<(), String> {
        if !self.adapters.contains_key(id) {
            return Err(format!("adapter '{id}' not registered"));
        }
        self.active_id = Some(id.to_owned());
        Ok(())
    }

    pub fn active(&self) -> Option<&LoraAdapter> {
        self.active_id
            .as_deref()
            .and_then(|id| self.adapters.get(id))
    }

    pub fn unregister(&mut self, id: &str) -> Option<LoraAdapter> {
        if self.active_id.as_deref() == Some(id) {
            self.active_id = None;
        }
        self.adapters.remove(id)
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn apply_active_cpu_f64(&self, x: &[f32], y_base: &[f32]) -> Result<Vec<f64>, String> {
        let adapter = self
            .active()
            .ok_or_else(|| "no active LoRA adapter".to_owned())?;
        adapter.apply_cpu_f64(x, y_base)
    }
}

/// Emit native SM70 SASS CUBIN for `tmp[r] = dot(A[r], x)`.
/// Launch config: `grid = [rank, 1, 1]`, `block = [32, 1, 1]`.
pub fn build_lora_down_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let manifest = KernelManifest {
        name: "lora_down_f32".into(),
        params: vec![
            KernelParam::ptr("a_ptr"),
            KernelParam::ptr("x_ptr"),
            KernelParam::ptr("tmp_ptr"),
            KernelParam::u32("in_dim"),
            KernelParam::u32("rank"),
        ],
        reg_count: 19 + 2, // R0..R18 plus the two SM70 ABI registers.
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };

    let mut b = SassBuilder::new();
    // R10:11 = a_ptr, R12:13 = x_ptr, R14:15 = tmp_ptr, R16 = in_dim, R17 = rank
    b.load_params(&manifest, &[10, 12, 14, 16, 17]);
    b.result(s2r(0, Special::TidX)); // R0 = lane (0..31)
    b.result(s2r(1, Special::CtaidX)); // R1 = row (0..rank-1)

    // if row >= rank: exit
    b.op(isetp_u32(0, Compare::Ge, 1, 17));
    b.op(exit().pred(0, false));

    b.op(mov32i(2, 4)); // R2 = 4 bytes
    b.op(imad(3, 16, 2, RZ)); // R3 = in_dim * 4
    b.op(mov32i(4, 0)); // Warp-uniform tile offset
    b.op(mov32i(5, 1)); // R5 = 1
    b.op(mov32i(6, 128)); // R6 = 32 * 4 bytes stride
    b.op(mov32i(7, 0)); // R7 = acc = 0.0f

    // Advance pointers to starting lane element
    b.op(imad_wide(10, 1, 3, 10)); // a_ptr += row * in_dim * 4
    b.op(imad_wide(10, 0, 2, 10)); // a_ptr += lane * 4
    b.op(imad_wide(12, 0, 2, 12)); // x_ptr += lane * 4

    // Predicate the tail so every lane reaches the reduction together.
    let loop_start = b.pc();
    b.op(iadd3(18, 4, 0, RZ));
    b.op(isetp_u32(0, Compare::Lt, 18, 16));
    b.write_sb(ldg(8, 10, Width::B32, Scope::Sys).pred(0, false), 0);
    b.write_sb(ldg(9, 12, Width::B32, Scope::Sys).pred(0, false), 1);
    b.op(iadd_imm(4, 4, 32));
    b.op(isetp_u32(1, Compare::Lt, 4, 16));
    b.op_wait(ffma(7, 8, 9, 7).pred(0, false), 0b11);
    b.op(imad_wide(10, 6, 5, 10));
    b.op(imad_wide(12, 6, 5, 12));
    b.emit_back_branch(loop_start, 1, false);

    // Warp butterfly reduction across 32 lanes
    for delta in [16u8, 8, 4, 2, 1] {
        b.write_sb(shfl_bfly(8, 7, delta), 0);
        b.op_wait(fadd(7, 7, 8), 0b01);
    }

    // Lane 0 writes tmp[row]
    b.op(isetp_u32(0, Compare::Eq, 0, RZ));
    b.op(imad_wide(14, 1, 2, 14));
    b.store(stg(14, 7, Width::B32, Scope::Sys).pred(0, false));

    b.finish(manifest)
}

/// Emit native SM70 SASS CUBIN for `y[o] += scale * dot(B[o], tmp)`.
/// Launch config: `grid = [out_dim.div_ceil(256), 1, 1]`, `block = [256, 1, 1]`.
pub fn build_lora_up_add_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let manifest = KernelManifest {
        name: "lora_up_add_f32".into(),
        params: vec![
            KernelParam::ptr("b_ptr"),
            KernelParam::ptr("tmp_ptr"),
            KernelParam::ptr("y_ptr"),
            KernelParam::u32("out_dim"),
            KernelParam::u32("rank"),
            KernelParam::f32("scale"),
        ],
        reg_count: 21 + 2, // R0..R20 plus the two SM70 ABI registers.
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 256,
    };

    let mut b = SassBuilder::new();
    // R10:11 = b_ptr, R12:13 = tmp_ptr, R14:15 = y_ptr, R16 = out_dim, R17 = rank, R18 = scale
    b.load_params(&manifest, &[10, 12, 14, 16, 17, 18]);
    b.result(s2r(0, Special::TidX));
    b.result(s2r(1, Special::CtaidX));
    b.op(mov32i(2, 256));
    b.op(imad(3, 1, 2, 0)); // R3 = o = blockIdx.x * blockDim.x + threadIdx.x

    // if o >= out_dim: exit
    b.op(isetp_u32(0, Compare::Ge, 3, 16));
    b.op(exit().pred(0, false));

    b.op(mov32i(4, 4)); // R4 = 4
    b.op(mov32i(5, 1)); // R5 = 1
    b.op(imad(6, 17, 4, RZ)); // R6 = rank * 4 bytes
    b.op(imad_wide(10, 3, 6, 10)); // b_ptr += o * rank * 4
    b.op(mov32i(7, 0)); // R7 = acc = 0.0f
    b.op(mov32i(20, 0)); // R20 = j = 0

    let loop_start = b.pc();
    b.write_sb(ldg(8, 10, Width::B32, Scope::Sys), 0);
    b.write_sb(
        ldg_hint(9, 12, Width::B32, Scope::Sys, 0, CacheHint::Constant),
        1,
    );
    b.op(iadd_imm(20, 20, 1));
    b.op(isetp_u32(1, Compare::Lt, 20, 17));
    b.op_wait(ffma(7, 8, 9, 7), 0b11);
    b.op(imad_wide(10, 4, 5, 10));
    b.op(imad_wide(12, 4, 5, 12));
    b.emit_back_branch(loop_start, 1, false);

    // y[o] = acc * scale + y[o]
    b.op(imad_wide(14, 3, 4, 14));
    b.write_sb(ldg(8, 14, Width::B32, Scope::Sys), 0);
    b.op_wait(ffma(8, 7, 18, 8), 0b01);
    b.store(stg(14, 8, Width::B32, Scope::Sys));

    b.finish(manifest)
}

struct GpuLoraWeights {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    d_a: DeviceBuffer,
    d_b: DeviceBuffer,
    d_tmp: DeviceBuffer,
}

/// Tesla V100 (SM70) native SASS Multi-LoRA runner supporting hot-swapping adapters on GPU.
pub struct GpuLoraRunner {
    ctx: CudaContext,
    _down_mod: CudaModule,
    down_fn: CudaFunction,
    _up_mod: CudaModule,
    up_fn: CudaFunction,
    adapters: HashMap<String, GpuLoraWeights>,
    active_id: Option<String>,
    scratch_stream: std::cell::Cell<Option<usize>>,
}

impl GpuLoraRunner {
    pub fn new(ctx: CudaContext) -> Result<Self, RuntimeError> {
        let (down_m, down_cubin) = build_lora_down_f32_cubin();
        let (up_m, up_cubin) = build_lora_up_add_f32_cubin();
        // SAFETY: these images were emitted above with the workspace SM70 ABI.
        let down_mod = unsafe { ctx.load_trusted_cubin(&down_cubin) }?;
        let down_fn = down_mod.get_function(&down_m.name)?;
        let up_mod = unsafe { ctx.load_trusted_cubin(&up_cubin) }?;
        let up_fn = up_mod.get_function(&up_m.name)?;
        Ok(Self {
            ctx,
            _down_mod: down_mod,
            down_fn,
            _up_mod: up_mod,
            up_fn,
            adapters: HashMap::new(),
            active_id: None,
            scratch_stream: Default::default(),
        })
    }

    pub fn upload_adapter(&mut self, adapter: &LoraAdapter) -> Result<(), RuntimeError> {
        adapter.validate().map_err(RuntimeError::InvalidArg)?;
        let mut d_a = self.ctx.alloc(adapter.a.len() * 4)?;
        d_a.copy_from(&adapter.a)?;
        let mut d_b = self.ctx.alloc(adapter.b.len() * 4)?;
        d_b.copy_from(&adapter.b)?;
        let d_tmp = self.ctx.alloc(adapter.rank * 4)?;
        // Publish only after pageable host uploads have completed on the default stream.
        self.ctx.synchronize()?;
        self.adapters.insert(
            adapter.id.clone(),
            GpuLoraWeights {
                rank: adapter.rank,
                in_dim: adapter.in_dim,
                out_dim: adapter.out_dim,
                scale: adapter.scale(),
                d_a,
                d_b,
                d_tmp,
            },
        );
        Ok(())
    }

    pub fn activate(&mut self, id: &str) -> Result<(), RuntimeError> {
        if !self.adapters.contains_key(id) {
            return Err(RuntimeError::InvalidArg("adapter not uploaded to GPU"));
        }
        self.active_id = Some(id.to_owned());
        Ok(())
    }

    pub fn launch_active(
        &self,
        stream: &CudaStream,
        d_x: &DeviceBuffer,
        d_y: &DeviceBuffer,
    ) -> Result<(), RuntimeError> {
        reject_external_capture(stream)?;
        let w = self.active_weights()?;
        if d_x.size_bytes() / 4 < w.in_dim || d_y.size_bytes() / 4 < w.out_dim {
            return Err(RuntimeError::InvalidArg("LoRA buffer too small"));
        }
        self.launch_ptr(stream, d_x.device_ptr(), d_y.device_ptr())
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.adapters
            .values()
            .map(|w| w.d_a.size_bytes() + w.d_b.size_bytes() + w.d_tmp.size_bytes())
            .sum()
    }

    pub fn active_id(&self) -> Option<&str> {
        self.active_id.as_deref()
    }

    pub fn deactivate(&mut self) {
        self.active_id = None;
    }

    pub fn detach(&mut self, id: &str) -> bool {
        if self.active_id() == Some(id) {
            self.deactivate();
        }
        self.adapters.remove(id).is_some()
    }

    fn active_weights(&self) -> Result<&GpuLoraWeights, RuntimeError> {
        self.active_id()
            .and_then(|id| self.adapters.get(id))
            .ok_or(RuntimeError::InvalidArg("no active GPU adapter"))
    }

    pub(crate) fn launch_ptr(
        &self,
        stream: &CudaStream,
        mut x_ptr: u64,
        mut y_ptr: u64,
    ) -> Result<(), RuntimeError> {
        let w = self.active_weights()?;
        if w.scale == 0. {
            return Ok(());
        }
        // Temporary rank vectors are shared by launches on the same ordered stream.
        let stream_id = stream.as_raw() as usize;
        if self
            .scratch_stream
            .get()
            .is_some_and(|prev| prev != stream_id)
        {
            return Err(RuntimeError::InvalidArg(
                "LoRA scratch belongs to a different stream",
            ));
        }
        self.scratch_stream.set(Some(stream_id));
        let mut a_ptr = w.d_a.device_ptr();
        let mut tmp_ptr = w.d_tmp.device_ptr();
        let mut in_dim = w.in_dim as u32;
        let mut rank = w.rank as u32;
        let mut down_args: [*mut c_void; 5] = [
            (&mut a_ptr as *mut u64).cast(),
            (&mut x_ptr as *mut u64).cast(),
            (&mut tmp_ptr as *mut u64).cast(),
            (&mut in_dim as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
        ];
        unsafe {
            self.down_fn
                .launch([rank, 1, 1], [32, 1, 1], 0, stream.as_raw(), &mut down_args)?;
        }

        let mut b_ptr = w.d_b.device_ptr();
        let mut out_dim = w.out_dim as u32;
        let mut scale = w.scale;
        let mut up_args: [*mut c_void; 6] = [
            (&mut b_ptr as *mut u64).cast(),
            (&mut tmp_ptr as *mut u64).cast(),
            (&mut y_ptr as *mut u64).cast(),
            (&mut out_dim as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        let grid_x = out_dim.div_ceil(256);
        unsafe {
            self.up_fn.launch(
                [grid_x, 1, 1],
                [256, 1, 1],
                0,
                stream.as_raw(),
                &mut up_args,
            )?;
        }
        Ok(())
    }

    /// Run active adapter once for verification, then benchmark `iters` iterations
    /// returning `(output_f32, avg_latency_us)`.
    pub fn run_and_benchmark(
        &self,
        stream: &CudaStream,
        x: &[f32],
        y_base: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, f64), RuntimeError> {
        let mut d_x = self.ctx.alloc(x.len() * 4)?;
        d_x.copy_from(x)?;
        let mut d_y = self.ctx.alloc(y_base.len() * 4)?;
        d_y.copy_from(y_base)?;
        self.ctx.synchronize()?;

        self.launch_active(stream, &d_x, &d_y)?;
        stream.synchronize()?;
        let mut out = vec![0.0f32; y_base.len()];
        d_y.copy_to(&mut out)?;

        for _ in 0..warmup {
            self.launch_active(stream, &d_x, &d_y)?;
        }
        stream.synchronize()?;

        let timer = CudaTimer::start(stream)?;
        for _ in 0..iters {
            self.launch_active(stream, &d_x, &d_y)?;
        }
        let elapsed_ms = timer.elapsed_ms()?;
        let avg_us = (f64::from(elapsed_ms) * 1000.0) / (iters.max(1) as f64);
        Ok((out, avg_us))
    }
}

// ============================================================================
// 2. MLA (Multi-Head Latent Attention — DeepSeek-V3 / Kimi Specification)
// ============================================================================

#[derive(Debug, Clone)]
pub struct MlaConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
}

impl MlaConfig {
    /// Compressed MLA KV cache elements stored per token: `kv_lora_rank + qk_rope_head_dim`.
    pub fn mla_kv_elements_per_token(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Standard MHA KV cache elements per token: `num_heads * (qk_nope + qk_rope + v_head_dim)`.
    pub fn mha_kv_elements_per_token(&self) -> usize {
        self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim)
    }

    /// Standard GQA KV cache elements per token for `num_kv_heads`.
    pub fn gqa_kv_elements_per_token(&self, num_kv_heads: usize) -> usize {
        num_kv_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim)
    }

    pub fn kv_compression_ratio_vs_mha(&self) -> f64 {
        (self.mha_kv_elements_per_token() as f64) / (self.mla_kv_elements_per_token() as f64)
    }

    pub fn kv_compression_ratio_vs_gqa(&self, num_kv_heads: usize) -> f64 {
        (self.gqa_kv_elements_per_token(num_kv_heads) as f64)
            / (self.mla_kv_elements_per_token() as f64)
    }
}

/// Compressed MLA KV cache storing `(c_kv, k_r)` per token position.
#[derive(Debug, Clone, Default)]
pub struct MlaKvCache {
    pub c_kv: Vec<Vec<f32>>,
    pub k_r: Vec<Vec<f32>>,
}

impl MlaKvCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.c_kv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.c_kv.is_empty()
    }
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for (&wv, &xv) in row.iter().zip(x.iter()) {
            acc += f64::from(wv) * f64::from(xv);
        }
        *out_r = acc as f32;
    }
    out
}

fn apply_decoupled_rope(v: &mut [f32], pos: usize, theta: f32) {
    let dim = v.len();
    assert!(dim.is_multiple_of(2), "RoPE dim must be even");
    let half = dim / 2;
    let p = pos as f64;
    let base = f64::from(theta);
    for i in 0..half {
        let freq = base.powf(-2.0 * (i as f64) / (dim as f64));
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let x0 = f64::from(v[2 * i]);
        let x1 = f64::from(v[2 * i + 1]);
        v[2 * i] = (x0 * c - x1 * s) as f32;
        v[2 * i + 1] = (x0 * s + x1 * c) as f32;
    }
}

fn det_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

/// Multi-Head Latent Attention layer implementing both standard (unabsorbed)
/// and weight-absorbed inference paths.
#[derive(Clone)]
pub struct MlaLayer {
    pub cfg: MlaConfig,
    /// Checkpoint latent RMSNorms. None selects linear-only MLA.
    pub latent_norm: Option<MlaLatentNorm>,
    /// `[q_lora_rank, d_model]`
    pub w_dq: Vec<f32>,
    /// `[num_heads * qk_nope_head_dim, q_lora_rank]`
    pub w_uq: Vec<f32>,
    /// `[num_heads * qk_rope_head_dim, q_lora_rank]`
    pub w_qr: Vec<f32>,
    /// `[kv_lora_rank, d_model]`
    pub w_dkv: Vec<f32>,
    /// `[num_heads * qk_nope_head_dim, kv_lora_rank]`
    pub w_uk: Vec<f32>,
    /// `[num_heads * v_head_dim, kv_lora_rank]`
    pub w_uv: Vec<f32>,
    /// `[qk_rope_head_dim, d_model]` (shared across all heads)
    pub w_kr: Vec<f32>,
    /// `[d_model, num_heads * v_head_dim]`
    pub w_o: Vec<f32>,
}

/// Stateful CPU MLA decode with validated checkpoint matrices and a private append-only cache.
pub struct MlaDecoder {
    layer: MlaLayer,
    cache: MlaKvCache,
}

/// Learned DeepSeek query and KV down-projection RMSNorm parameters.
#[derive(Debug, Clone)]
pub struct MlaLatentNorm {
    pub query: Vec<f32>,
    pub kv: Vec<f32>,
    pub epsilon: f32,
}

impl MlaLatentNorm {
    fn apply(&self, latent: &mut [f32], weights: &[f32]) {
        let mean_square =
            latent.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / latent.len() as f64;
        let rms = (mean_square + f64::from(self.epsilon)).sqrt();
        for (x, &w) in latent.iter_mut().zip(weights) {
            *x = (f64::from(*x) / rms * f64::from(w)) as f32;
        }
    }
}

impl MlaDecoder {
    pub fn new(layer: MlaLayer) -> Result<Self, &'static str> {
        let c = &layer.cfg;
        if c.qk_rope_head_dim % 2 != 0 || !c.rope_theta.is_finite() || c.rope_theta <= 0. {
            return Err("invalid MLA rotary settings");
        }
        if let Some(norm) = &layer.latent_norm {
            if norm.query.len() != c.q_lora_rank
                || norm.kv.len() != c.kv_lora_rank
                || !norm.epsilon.is_finite()
                || norm.epsilon <= 0.
                || !norm.query.iter().chain(&norm.kv).all(|w| w.is_finite())
            {
                return Err("invalid MLA latent RMSNorm");
            }
        }
        for (matrix, dims) in [
            (&layer.w_dq, [1, c.q_lora_rank, c.d_model]),
            (
                &layer.w_uq,
                [c.num_heads, c.qk_nope_head_dim, c.q_lora_rank],
            ),
            (
                &layer.w_qr,
                [c.num_heads, c.qk_rope_head_dim, c.q_lora_rank],
            ),
            (&layer.w_dkv, [1, c.kv_lora_rank, c.d_model]),
            (
                &layer.w_uk,
                [c.num_heads, c.qk_nope_head_dim, c.kv_lora_rank],
            ),
            (&layer.w_uv, [c.num_heads, c.v_head_dim, c.kv_lora_rank]),
            (&layer.w_kr, [1, c.qk_rope_head_dim, c.d_model]),
            (&layer.w_o, [c.d_model, c.num_heads, c.v_head_dim]),
        ] {
            if dims.contains(&0)
                || dims.into_iter().try_fold(1usize, usize::checked_mul) != Some(matrix.len())
                || matrix.iter().any(|x| !x.is_finite())
            {
                return Err("invalid MLA projection weights");
            }
        }
        Ok(Self {
            layer,
            cache: MlaKvCache::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn truncate(&mut self, len: usize) {
        self.cache.c_kv.truncate(len);
        self.cache.k_r.truncate(len);
    }

    pub fn decode(&mut self, x: &[f32]) -> Result<Vec<f32>, &'static str> {
        if x.len() != self.layer.cfg.d_model || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid MLA input");
        }
        let pos = self.len();
        self.layer.append_kv(x, pos, &mut self.cache)?;
        let output = self.layer.forward_absorbed(x, pos, &self.cache);
        if output.iter().any(|v| !v.is_finite()) {
            self.truncate(pos);
            return Err("non-finite MLA output");
        }
        Ok(output)
    }
}

impl MlaLayer {
    pub fn new_synthetic(cfg: MlaConfig, seed: u64) -> Self {
        let scale_in = 1.0 / (cfg.d_model as f32).sqrt();
        let scale_q = 1.0 / (cfg.q_lora_rank as f32).sqrt();
        let scale_kv = 1.0 / (cfg.kv_lora_rank as f32).sqrt();
        let scale_o = 1.0 / ((cfg.num_heads * cfg.v_head_dim) as f32).sqrt();

        Self {
            latent_norm: None,
            w_dq: det_weights(cfg.q_lora_rank * cfg.d_model, seed ^ 1, scale_in),
            w_uq: det_weights(
                cfg.num_heads * cfg.qk_nope_head_dim * cfg.q_lora_rank,
                seed ^ 2,
                scale_q,
            ),
            w_qr: det_weights(
                cfg.num_heads * cfg.qk_rope_head_dim * cfg.q_lora_rank,
                seed ^ 3,
                scale_q,
            ),
            w_dkv: det_weights(cfg.kv_lora_rank * cfg.d_model, seed ^ 4, scale_in),
            w_uk: det_weights(
                cfg.num_heads * cfg.qk_nope_head_dim * cfg.kv_lora_rank,
                seed ^ 5,
                scale_kv,
            ),
            w_uv: det_weights(
                cfg.num_heads * cfg.v_head_dim * cfg.kv_lora_rank,
                seed ^ 6,
                scale_kv,
            ),
            w_kr: det_weights(cfg.qk_rope_head_dim * cfg.d_model, seed ^ 7, scale_in),
            w_o: det_weights(
                cfg.d_model * cfg.num_heads * cfg.v_head_dim,
                seed ^ 8,
                scale_o,
            ),
            cfg,
        }
    }

    /// Compress token `x` at `pos` into `(c_KV, k_R)` and append to `cache`.
    pub fn append_kv(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut MlaKvCache,
    ) -> Result<(), &'static str> {
        let mut c_kv = matvec_f32(&self.w_dkv, self.cfg.kv_lora_rank, self.cfg.d_model, x);
        let mut k_r = matvec_f32(&self.w_kr, self.cfg.qk_rope_head_dim, self.cfg.d_model, x);
        apply_decoupled_rope(&mut k_r, pos, self.cfg.rope_theta);
        if let Some(norm) = &self.latent_norm {
            norm.apply(&mut c_kv, &norm.kv);
        }
        if !c_kv.iter().chain(&k_r).all(|x| x.is_finite()) {
            return Err("non-finite MLA cache projection");
        }
        cache.c_kv.push(c_kv);
        cache.k_r.push(k_r);
        Ok(())
    }

    fn query_latent(&self, x: &[f32]) -> Vec<f32> {
        let mut latent = matvec_f32(&self.w_dq, self.cfg.q_lora_rank, self.cfg.d_model, x);
        if let Some(norm) = &self.latent_norm {
            norm.apply(&mut latent, &norm.query);
        }
        latent
    }

    fn softmax_f64(scores: &[f64]) -> Vec<f64> {
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    }

    /// Standard (unabsorbed) MLA forward: explicitly materializes `k_C = W_UK c_KV`
    /// and `v_C = W_UV c_KV` for every cached token.
    pub fn forward_standard(&self, x: &[f32], pos: usize, cache: &MlaKvCache) -> Vec<f32> {
        let nh = self.cfg.num_heads;
        let dn = self.cfg.qk_nope_head_dim;
        let dr = self.cfg.qk_rope_head_dim;
        let dv = self.cfg.v_head_dim;
        let dc = self.cfg.kv_lora_rank;
        let seq_len = cache.len();
        let inv_sqrt_dk = 1.0 / ((dn + dr) as f64).sqrt();

        let c_q = self.query_latent(x);
        let q_c_all = matvec_f32(&self.w_uq, nh * dn, self.cfg.q_lora_rank, &c_q);
        let mut q_r_all = matvec_f32(&self.w_qr, nh * dr, self.cfg.q_lora_rank, &c_q);
        for h in 0..nh {
            apply_decoupled_rope(&mut q_r_all[h * dr..(h + 1) * dr], pos, self.cfg.rope_theta);
        }

        let mut concat_o = vec![0.0f32; nh * dv];
        for h in 0..nh {
            let q_c = &q_c_all[h * dn..(h + 1) * dn];
            let q_r = &q_r_all[h * dr..(h + 1) * dr];
            let w_uk_h = &self.w_uk[h * dn * dc..(h + 1) * dn * dc];
            let w_uv_h = &self.w_uv[h * dv * dc..(h + 1) * dv * dc];

            let mut scores = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let k_c = matvec_f32(w_uk_h, dn, dc, &cache.c_kv[t]);
                let k_r = &cache.k_r[t];
                let mut dot = 0.0f64;
                for i in 0..dn {
                    dot += f64::from(q_c[i]) * f64::from(k_c[i]);
                }
                for i in 0..dr {
                    dot += f64::from(q_r[i]) * f64::from(k_r[i]);
                }
                scores.push(dot * inv_sqrt_dk);
            }
            let probs = Self::softmax_f64(&scores);

            let mut o_h = vec![0.0f64; dv];
            for (t, &p) in probs.iter().enumerate() {
                let v_c = matvec_f32(w_uv_h, dv, dc, &cache.c_kv[t]);
                for j in 0..dv {
                    o_h[j] += p * f64::from(v_c[j]);
                }
            }
            for j in 0..dv {
                concat_o[h * dv + j] = o_h[j] as f32;
            }
        }

        matvec_f32(&self.w_o, self.cfg.d_model, nh * dv, &concat_o)
    }

    /// Weight-absorbed MLA forward:
    /// - Absorbs `W_UK^T` into query: `q_tilde_h = W_UK_h^T * q_C_h` (size `kv_lora_rank`),
    ///   scoring directly against compressed `c_KV` without materializing `k_C`.
    /// - Accumulates values in latent space, then applies W_UV and W_O once per head.
    pub fn forward_absorbed(&self, x: &[f32], pos: usize, cache: &MlaKvCache) -> Vec<f32> {
        let nh = self.cfg.num_heads;
        let dn = self.cfg.qk_nope_head_dim;
        let dr = self.cfg.qk_rope_head_dim;
        let dv = self.cfg.v_head_dim;
        let dc = self.cfg.kv_lora_rank;
        let dm = self.cfg.d_model;
        let seq_len = cache.len();
        let inv_sqrt_dk = 1.0 / ((dn + dr) as f64).sqrt();

        let c_q = self.query_latent(x);
        let q_c_all = matvec_f32(&self.w_uq, nh * dn, self.cfg.q_lora_rank, &c_q);
        let mut q_r_all = matvec_f32(&self.w_qr, nh * dr, self.cfg.q_lora_rank, &c_q);
        for h in 0..nh {
            apply_decoupled_rope(&mut q_r_all[h * dr..(h + 1) * dr], pos, self.cfg.rope_theta);
        }

        let mut y_out = vec![0.0f64; dm];
        for h in 0..nh {
            let q_c = &q_c_all[h * dn..(h + 1) * dn];
            let q_r = &q_r_all[h * dr..(h + 1) * dr];
            let w_uk_h = &self.w_uk[h * dn * dc..(h + 1) * dn * dc];
            let w_uv_h = &self.w_uv[h * dv * dc..(h + 1) * dv * dc];

            // Absorb W_UK_h^T into q_c: q_tilde[c] = sum_d W_UK_h[d, c] * q_c[d]
            let mut q_tilde = vec![0.0f64; dc];
            for d in 0..dn {
                let qd = f64::from(q_c[d]);
                let row = &w_uk_h[d * dc..(d + 1) * dc];
                for c in 0..dc {
                    q_tilde[c] += f64::from(row[c]) * qd;
                }
            }

            // Score directly in compressed latent space + decoupled RoPE space
            let mut scores = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let c_kv = &cache.c_kv[t];
                let k_r = &cache.k_r[t];
                let mut dot = 0.0f64;
                for c in 0..dc {
                    dot += q_tilde[c] * f64::from(c_kv[c]);
                }
                for i in 0..dr {
                    dot += f64::from(q_r[i]) * f64::from(k_r[i]);
                }
                scores.push(dot * inv_sqrt_dk);
            }
            let probs = Self::softmax_f64(&scores);

            // Accumulate weighted latent vector o_latent[dc]
            let mut o_latent = vec![0.0f64; dc];
            for (t, &p) in probs.iter().enumerate() {
                let c_kv = &cache.c_kv[t];
                for c in 0..dc {
                    o_latent[c] += p * f64::from(c_kv[c]);
                }
            }

            // Project the weighted latent once per head, then apply its output columns.
            let values: Vec<f64> = w_uv_h
                .chunks_exact(dc)
                .map(|row| {
                    row.iter()
                        .zip(&o_latent)
                        .map(|(&w, &v)| f64::from(w) * v)
                        .sum()
                })
                .collect();
            for (row, out) in self.w_o.chunks_exact(nh * dv).zip(&mut y_out) {
                *out += row[h * dv..(h + 1) * dv]
                    .iter()
                    .zip(&values)
                    .map(|(&w, &v)| f64::from(w) * v)
                    .sum::<f64>();
            }
        }

        y_out.into_iter().map(|v| v as f32).collect()
    }
}

// ============================================================================
// 3. Gemma 2/3/4 Logit Soft-Capping & YaRN / LongRoPE Scaling
// ============================================================================

/// CPU FP32 reference for Gemma logit soft-capping: `cap * tanh(x / cap)`.
pub fn softcap_f32(x: &[f32], cap: f32) -> Vec<f32> {
    assert!(cap > 0.0 && cap.is_finite(), "cap must be positive finite");
    x.iter().map(|&v| cap * (v / cap).tanh()).collect()
}

/// CPU FP64 high-precision oracle for Gemma logit soft-capping.
pub fn softcap_f64_ref(x: &[f32], cap: f32) -> Vec<f64> {
    assert!(cap > 0.0 && cap.is_finite(), "cap must be positive finite");
    let c = f64::from(cap);
    x.iter().map(|&v| c * (f64::from(v) / c).tanh()).collect()
}

/// Emit native SM70 SASS CUBIN for `out[i] = cap * tanh(in[i] / cap)` using
/// clamped `MUFU.EX2` + `MUFU.RCP` (`1 - 2 / (exp(2z) + 1)` with `z in [-10, 10]`).
/// Launch config: `grid = [n.div_ceil(256), 1, 1]`, `block = [256, 1, 1]`.
pub fn build_softcap_f32_cubin() -> (KernelManifest, Vec<u8>) {
    build_logit_softcap_f32_cubin()
}

pub fn build_logit_softcap_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let manifest = KernelManifest {
        name: "logit_softcap_f32".into(),
        params: vec![
            KernelParam::ptr("in_ptr"),
            KernelParam::ptr("out_ptr"),
            KernelParam::u32("n"),
            KernelParam::f32("cap"),
        ],
        reg_count: 18 + 2, // R0..R17 plus the two SM70 ABI registers.
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 256,
    };

    let mut b = SassBuilder::new();
    // R10:11 = in_ptr, R12:13 = out_ptr, R14 = n, R15 = cap
    b.load_params(&manifest, &[10, 12, 14, 15]);
    b.result(s2r(0, Special::TidX));
    b.result(s2r(1, Special::CtaidX));
    b.op(mov32i(2, 256));
    b.op(imad(3, 1, 2, 0)); // R3 = idx

    b.op(isetp_u32(0, Compare::Ge, 3, 14));
    b.op(exit().pred(0, false));

    b.op(mov32i(4, 4));
    b.op(imad_wide(10, 3, 4, 10));
    b.op(imad_wide(12, 3, 4, 12));

    // Issue LDG and 1/cap in parallel while loading immediates
    b.write_sb(ldg(5, 10, Width::B32, Scope::Sys), 0);
    b.write_sb(mufu(6, 15, Mufu::Rcp), 1);
    b.op(mov32i(7, 10.0f32.to_bits()));
    b.op(mov32i(8, (-10.0f32).to_bits()));
    b.op(mov32i(9, (2.0f32 * std::f32::consts::LOG2_E).to_bits()));
    b.op(mov32i(16, 1.0f32.to_bits()));
    b.op(mov32i(17, (-2.0f32).to_bits()));

    // z = clamp(x * (1 / cap), -10.0, 10.0)
    b.op(mov32i(1, 0x7fff_ffff));
    b.op(mov32i(2, (1.0f32 / 4096.0).to_bits()));
    b.op(mov32i(4, f32::INFINITY.to_bits()));
    b.op_wait(mov(0, 5), 0b01); // Preserve signed zero, tiny logits, and NaNs.
    b.op_wait(fmul(5, 0, 6), 0b10);
    b.op(lop3(3, 5, 1, RZ, 0xc0)); // abs(z) as unsigned IEEE bits
    b.op(isetp_u32(1, Compare::Lt, 3, 2));
    b.op(isetp_u32(2, Compare::Gt, 3, 4));
    b.op(fmnmx(5, 5, 7, false)); // min(z, 10.0)
    b.op(fmnmx(5, 5, 8, true)); // max(z, -10.0)

    // e = exp2(2 * z * log2(e))
    b.op(fmul(5, 5, 9));
    b.write_sb(mufu(5, 5, Mufu::Ex2), 0);

    // tanh(z) = 1.0 - 2.0 / (e + 1.0)
    b.op_wait(fadd(5, 5, 16), 0b01);
    b.write_sb(mufu(5, 5, Mufu::Rcp), 0);
    b.op_wait(ffma(5, 17, 5, 16), 0b01);

    // out = cap * tanh(z)
    b.op(fmul(5, 5, 15));
    b.op(sel(5, 0, 5, 1, false));
    b.op(sel(5, 0, 5, 2, false));
    b.store(stg(12, 5, Width::B32, Scope::Sys));

    b.finish(manifest)
}

/// Tesla V100 (SM70) native SASS Soft-Capping runner.
pub struct GpuSoftcapRunner {
    ctx: CudaContext,
    _module: CudaModule,
    func: CudaFunction,
}

pub(crate) fn reject_external_capture(stream: &CudaStream) -> Result<(), RuntimeError> {
    if stream.capture_status()? != voltasass_runtime::CaptureStatus::None {
        return Err(RuntimeError::InvalidArg(
            "standalone launch during stream capture",
        ));
    }
    Ok(())
}

pub(crate) fn valid_softcap(cap: f32) -> bool {
    // Both the cap and its reciprocal must survive SM70 flush-to-zero.
    cap.is_normal() && cap > 0. && cap <= 1.0 / f32::MIN_POSITIVE
}

impl GpuSoftcapRunner {
    pub fn new(ctx: CudaContext) -> Result<Self, RuntimeError> {
        let (m, cubin) = build_softcap_f32_cubin();
        // SAFETY: the softcap emitter owns the image and launch ABI.
        let module = unsafe { ctx.load_trusted_cubin(&cubin) }?;
        let func = module.get_function(&m.name)?;
        Ok(Self {
            ctx,
            _module: module,
            func,
        })
    }

    pub fn launch(
        &self,
        stream: &CudaStream,
        d_in: &DeviceBuffer,
        d_out: &DeviceBuffer,
        n: usize,
        cap: f32,
    ) -> Result<(), RuntimeError> {
        reject_external_capture(stream)?;
        self.launch_model_owned(stream, d_in, d_out, n, cap)
    }

    pub(crate) fn launch_model_owned(
        &self,
        stream: &CudaStream,
        d_in: &DeviceBuffer,
        d_out: &DeviceBuffer,
        n: usize,
        cap: f32,
    ) -> Result<(), RuntimeError> {
        if !valid_softcap(cap)
            || n > i32::MAX as usize
            || n > d_in.size_bytes() / 4
            || n > d_out.size_bytes() / 4
        {
            return Err(RuntimeError::InvalidArg("invalid softcap or buffer extent"));
        }
        if n == 0 {
            return Ok(());
        }
        let mut in_ptr = d_in.device_ptr();
        let mut out_ptr = d_out.device_ptr();
        let mut n_u32 = n as u32;
        let mut cap_f32 = cap;
        let mut args: [*mut c_void; 4] = [
            (&mut in_ptr as *mut u64).cast(),
            (&mut out_ptr as *mut u64).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut cap_f32 as *mut f32).cast(),
        ];
        let grid_x = n_u32.div_ceil(256);
        unsafe {
            self.func
                .launch([grid_x, 1, 1], [256, 1, 1], 0, stream.as_raw(), &mut args)
        }
    }

    pub fn run_and_benchmark(
        &self,
        stream: &CudaStream,
        input: &[f32],
        cap: f32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, f64), RuntimeError> {
        let mut d_in = self.ctx.alloc(input.len() * 4)?;
        d_in.copy_from(input)?;
        let d_out = self.ctx.alloc(input.len() * 4)?;
        self.ctx.synchronize()?;

        self.launch(stream, &d_in, &d_out, input.len(), cap)?;
        stream.synchronize()?;
        let mut out = vec![0.0f32; input.len()];
        d_out.copy_to(&mut out)?;

        for _ in 0..warmup {
            self.launch(stream, &d_in, &d_out, input.len(), cap)?;
        }
        stream.synchronize()?;

        let timer = CudaTimer::start(stream)?;
        for _ in 0..iters {
            self.launch(stream, &d_in, &d_out, input.len(), cap)?;
        }
        let elapsed_ms = timer.elapsed_ms()?;
        let avg_us = (f64::from(elapsed_ms) * 1000.0) / (iters.max(1) as f64);
        Ok((out, avg_us))
    }
}

/// YaRN (Yet another RoPE extensioN) frequency & cos/sin table generator.
#[derive(Debug, Clone)]
pub struct YarnRopeScaling {
    pub head_dim: usize,
    pub rope_theta: f32,
    pub factor: f32,
    pub original_max_pos: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub attention_factor: Option<f32>,
}

impl YarnRopeScaling {
    /// Effective attention temperature scaling `mscale`:
    /// uses `attention_factor` if provided, otherwise `0.1 * ln(factor) + 1.0` (for `factor > 1`).
    pub fn mscale(&self) -> f32 {
        if let Some(af) = self.attention_factor {
            return af;
        }
        if self.factor <= 1.0 {
            1.0
        } else {
            0.1 * self.factor.ln() + 1.0
        }
    }

    /// Compute YaRN-interpolated inverse frequencies of length `head_dim / 2`.
    pub fn inv_freqs(&self) -> Vec<f32> {
        assert!(self.head_dim.is_multiple_of(2) && self.head_dim > 0);
        assert!(self.factor > 0.0 && self.beta_fast > self.beta_slow);
        let half = self.head_dim / 2;
        let base = f64::from(self.rope_theta);
        let orig_max = self.original_max_pos as f64;
        let factor = f64::from(self.factor);
        let beta_fast = f64::from(self.beta_fast);
        let beta_slow = f64::from(self.beta_slow);

        let index = |beta: f64| {
            (self.head_dim as f64 / (2.0 * base.ln()))
                * (orig_max / (std::f64::consts::TAU * beta)).ln()
        };
        let low = index(beta_fast).floor().max(0.);
        let high = index(beta_slow).ceil().min(self.head_dim as f64 - 1.);
        let mut freqs = Vec::with_capacity(half);
        for i in 0..half {
            let base_freq = base.powf(-2.0 * (i as f64) / (self.head_dim as f64));
            let ramp = 1.0 - ((i as f64 - low) / (high - low).max(0.001)).clamp(0., 1.);
            let interp = (1.0 - ramp) * (base_freq / factor) + ramp * base_freq;
            freqs.push(interp as f32);
        }
        freqs
    }

    /// Generate `(cos, sin)` tables of shape `[seq_len, head_dim / 2]` scaled by `mscale`.
    pub fn cos_sin_table(&self, seq_len: usize) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        rope_table(&self.inv_freqs(), seq_len, self.mscale())
    }
}

/// LongRoPE frequency & cos/sin table generator (`short_factor` vs `long_factor`).
#[derive(Debug, Clone)]
pub struct LongRopeScaling {
    pub head_dim: usize,
    pub rope_theta: f32,
    pub original_max_pos: usize,
    pub max_pos: usize,
    pub short_factor: Vec<f32>,
    pub long_factor: Vec<f32>,
}

impl LongRopeScaling {
    /// Attention scaling factor: `sqrt(1 + ln(max_pos / original_max_pos) / ln(original_max_pos))`.
    pub fn scaling_factor(&self) -> f32 {
        let ratio = (self.max_pos as f64) / (self.original_max_pos as f64);
        if ratio <= 1.0 {
            1.0
        } else {
            (1.0 + ratio.ln() / (self.original_max_pos as f64).ln()).sqrt() as f32
        }
    }

    /// Compute inverse frequencies for `seq_len`: uses `short_factor` if
    /// `seq_len <= original_max_pos`, else `long_factor`.
    pub fn inv_freqs(&self, seq_len: usize) -> Vec<f32> {
        let half = self.head_dim / 2;
        assert!(self.head_dim.is_multiple_of(2) && half > 0);
        assert_eq!(self.short_factor.len(), half);
        assert_eq!(self.long_factor.len(), half);
        let factors = if seq_len <= self.original_max_pos {
            &self.short_factor
        } else {
            &self.long_factor
        };
        self.frequencies(factors).collect()
    }

    pub(crate) fn frequencies<'a>(&self, factors: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        let base = f64::from(self.rope_theta);
        let width = self.head_dim as f64;
        factors.iter().enumerate().map(move |(i, &factor)| {
            let base_freq = base.powf(-2.0 * (i as f64) / width);
            (base_freq / f64::from(factor)) as f32
        })
    }

    /// Generate `(cos, sin)` tables of shape `[seq_len, head_dim / 2]` scaled by `scaling_factor`.
    pub fn cos_sin_table(&self, seq_len: usize) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        self.table_with_scale(seq_len, self.scaling_factor())
    }

    pub(crate) fn table_with_scale(
        &self,
        seq_len: usize,
        scale: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        rope_table(&self.inv_freqs(seq_len), seq_len, scale)
    }
}

fn rope_table(
    freqs: &[f32],
    seq_len: usize,
    scale: f32,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    if !scale.is_finite() || !freqs.iter().all(|f| f.is_finite()) {
        return Err("non-finite RoPE scale or inverse frequency");
    }
    let len = seq_len
        .checked_mul(freqs.len())
        .ok_or("RoPE table too large")?;
    let mut cos = Vec::with_capacity(len);
    let mut sin = Vec::with_capacity(len);
    for pos in 0..seq_len {
        for &f in freqs {
            let (s, c) = (pos as f64 * f64::from(f)).sin_cos();
            cos.push((c * f64::from(scale)) as f32);
            sin.push((s * f64::from(scale)) as f32);
        }
    }
    Ok((cos, sin))
}

// ============================================================================
// 4. 4-bit KV Cache Quantization (`KvQuantQ4G64`: Q4_0-G64 & KIVI-G64)
// ============================================================================

pub const KV_Q4_GROUP_SIZE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    /// Symmetric 4-bit (Q4_0-G64): FP16 scale (2B) + 32 packed bytes = 34B / 64 elems (~7.53x vs FP32, ~3.76x vs FP16).
    Symmetric,
    /// Asymmetric 4-bit (KIVI-G64): FP16 scale (2B) + FP16 zero-point (2B) + 32 packed bytes = 36B / 64 elems (~7.11x vs FP32, ~3.56x vs FP16).
    Asymmetric,
}

/// Group-64 4-bit KV cache quantizer packing 2 nibbles per byte with FP16 metadata.
#[derive(Debug, Clone)]
pub struct KvQuantQ4G64 {
    pub mode: KvQuantMode,
    pub num_elems: usize,
    /// Packed 4-bit values (2 elements per byte: low nibble = even index, high nibble = odd index).
    pub packed: Vec<u8>,
    /// Per-group FP16 scale (`num_groups`).
    pub scales_f16: Vec<u16>,
    /// Per-group FP16 zero-point (empty for `Symmetric`, length `num_groups` for `Asymmetric`).
    pub zeros_f16: Vec<u16>,
}

impl KvQuantQ4G64 {
    /// Quantize finite activations and reject groups whose metadata overflows FP16.
    pub fn try_quantize(data: &[f32], mode: KvQuantMode) -> Result<Self, &'static str> {
        if data.iter().any(|v| !v.is_finite()) {
            return Err("non-finite Q4 input");
        }
        let q = Self::quantize(data, mode);
        q.validate()?;
        Ok(q)
    }

    /// Validate externally supplied packed data before using it.
    pub fn validate(&self) -> Result<(), &'static str> {
        let groups = self.num_elems.div_ceil(KV_Q4_GROUP_SIZE);
        let zeros = if self.mode == KvQuantMode::Asymmetric {
            groups
        } else {
            0
        };
        if self.packed.len() != groups * (KV_Q4_GROUP_SIZE / 2)
            || self.scales_f16.len() != groups
            || self.zeros_f16.len() != zeros
            || self.scales_f16.iter().any(|&s| {
                let s = f16_to_f32(s);
                !s.is_finite() || s < 0.
            })
            || self.zeros_f16.iter().any(|&z| !f16_to_f32(z).is_finite())
        {
            return Err("invalid Q4 group metadata or payload length");
        }
        Ok(())
    }

    fn element(&self, i: usize) -> f32 {
        let byte = self.packed[i / 2];
        let q = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
        let g = i / KV_Q4_GROUP_SIZE;
        let scale = f16_to_f32(self.scales_f16[g]);
        match self.mode {
            KvQuantMode::Symmetric => (f32::from(q) - 8.) * scale,
            KvQuantMode::Asymmetric => f16_to_f32(self.zeros_f16[g]) + f32::from(q) * scale,
        }
    }

    /// Stable online softmax with O(head_dim) scratch and direct reads from packed K/V.
    pub fn attention(q: &[f32], k: &Self, v: &Self) -> Result<Vec<f64>, &'static str> {
        k.validate()?;
        v.validate()?;
        if q.is_empty()
            || k.num_elems == 0
            || k.num_elems != v.num_elems
            || k.num_elems % q.len() != 0
            || q.iter().any(|x| !x.is_finite())
        {
            return Err("invalid Q4 attention shape or query");
        }
        let scale = 1. / (q.len() as f64).sqrt();
        let mut out = vec![0.; q.len()];
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.;
        for offset in (0..k.num_elems).step_by(q.len()) {
            let score = q
                .iter()
                .enumerate()
                .map(|(i, &x)| f64::from(x) * f64::from(k.element(offset + i)))
                .sum::<f64>()
                * scale;
            let next = max.max(score);
            let old_weight = (max - next).exp();
            let weight = (score - next).exp();
            sum = sum * old_weight + weight;
            for (i, x) in out.iter_mut().enumerate() {
                *x = *x * old_weight + weight * f64::from(v.element(offset + i));
            }
            max = next;
        }
        for x in &mut out {
            *x /= sum;
        }
        Ok(out)
    }

    pub fn quantize(data: &[f32], mode: KvQuantMode) -> Self {
        let num_elems = data.len();
        let num_groups = num_elems.div_ceil(KV_Q4_GROUP_SIZE);
        let mut packed = vec![0u8; num_groups * (KV_Q4_GROUP_SIZE / 2)];
        let mut scales_f16 = Vec::with_capacity(num_groups);
        let mut zeros_f16 = if mode == KvQuantMode::Asymmetric {
            Vec::with_capacity(num_groups)
        } else {
            Vec::new()
        };

        for g in 0..num_groups {
            let start = g * KV_Q4_GROUP_SIZE;
            let end = (start + KV_Q4_GROUP_SIZE).min(num_elems);
            let slice = &data[start..end];
            let pack_base = g * (KV_Q4_GROUP_SIZE / 2);

            match mode {
                KvQuantMode::Symmetric => {
                    let abs_max = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let s_f16 = f32_to_f16(abs_max / 7.0);
                    let s = f16_to_f32(s_f16);
                    scales_f16.push(s_f16);
                    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };

                    for (i, &v) in slice.iter().enumerate() {
                        let q = (v * inv_s).round().clamp(-8.0, 7.0) as i8;
                        let nib = (q + 8) as u8;
                        let byte_idx = pack_base + (i / 2);
                        if i % 2 == 0 {
                            packed[byte_idx] |= nib & 0x0f;
                        } else {
                            packed[byte_idx] |= (nib & 0x0f) << 4;
                        }
                    }
                    // Pad trailing elements (if any) to zero value (nibble = 8)
                    for i in slice.len()..KV_Q4_GROUP_SIZE {
                        let byte_idx = pack_base + (i / 2);
                        if i % 2 == 0 {
                            packed[byte_idx] |= 8;
                        } else {
                            packed[byte_idx] |= 8 << 4;
                        }
                    }
                }
                KvQuantMode::Asymmetric => {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    for &v in slice {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                    if !min_v.is_finite() {
                        min_v = 0.0;
                        max_v = 0.0;
                    }
                    let zp_f16 = f32_to_f16(min_v);
                    let zp = f16_to_f32(zp_f16);
                    let range = (max_v - zp).max(0.0);
                    let s_f16 = f32_to_f16(range / 15.0);
                    let s = f16_to_f32(s_f16);
                    scales_f16.push(s_f16);
                    zeros_f16.push(zp_f16);
                    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };

                    for (i, &v) in slice.iter().enumerate() {
                        let nib = ((v - zp) * inv_s).round().clamp(0.0, 15.0) as u8;
                        let byte_idx = pack_base + (i / 2);
                        if i % 2 == 0 {
                            packed[byte_idx] |= nib & 0x0f;
                        } else {
                            packed[byte_idx] |= (nib & 0x0f) << 4;
                        }
                    }
                }
            }
        }

        Self {
            mode,
            num_elems,
            packed,
            scales_f16,
            zeros_f16,
        }
    }

    pub fn dequantize(&self) -> Result<Vec<f32>, &'static str> {
        self.validate()?;
        Ok((0..self.num_elems).map(|i| self.element(i)).collect())
    }

    /// Total serialized storage footprint in bytes (packed nibbles + FP16 scales [+ FP16 zeros]).
    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.scales_f16.len() * 2 + self.zeros_f16.len() * 2
    }

    pub fn compression_ratio_vs_fp32(&self) -> f64 {
        ((self.num_elems * 4) as f64) / (self.storage_bytes() as f64)
    }

    pub fn compression_ratio_vs_fp16(&self) -> f64 {
        ((self.num_elems * 2) as f64) / (self.storage_bytes() as f64)
    }

    /// Single-head scaled dot-product attention FP64 oracle for `q: [head_dim]`,
    /// `k: [seq_len, head_dim]`, `v: [seq_len, head_dim]`.
    pub fn attention_ref_f64(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
        head_dim: usize,
    ) -> Vec<f64> {
        assert_eq!(q.len(), head_dim);
        assert_eq!(k.len(), seq_len * head_dim);
        assert_eq!(v.len(), seq_len * head_dim);
        let inv_sqrt_d = 1.0 / (head_dim as f64).sqrt();
        let mut scores = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let kt = &k[t * head_dim..(t + 1) * head_dim];
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += f64::from(q[d]) * f64::from(kt[d]);
            }
            scores.push(dot * inv_sqrt_d);
        }
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum: f64 = exps.iter().sum();

        let mut out = vec![0.0f64; head_dim];
        for (t, &e) in exps.iter().enumerate() {
            let p = e / sum;
            let vt = &v[t * head_dim..(t + 1) * head_dim];
            for d in 0..head_dim {
                out[d] += p * f64::from(vt[d]);
            }
        }
        out
    }

    /// Evaluate attention output using quantized K and V caches (dequantized on the fly).
    pub fn attention_quant_f64(
        q: &[f32],
        k_q: &KvQuantQ4G64,
        v_q: &KvQuantQ4G64,
        seq_len: usize,
        head_dim: usize,
    ) -> Result<Vec<f64>, &'static str> {
        if q.len() != head_dim
            || seq_len.checked_mul(head_dim) != Some(k_q.num_elems)
            || v_q.num_elems != k_q.num_elems
        {
            return Err("invalid attention dimensions");
        }
        let k_deq = k_q.dequantize()?;
        let v_deq = v_q.dequantize()?;
        Ok(Self::attention_ref_f64(
            q, &k_deq, &v_deq, seq_len, head_dim,
        ))
    }
}
