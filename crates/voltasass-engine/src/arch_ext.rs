//! Model architecture extensions for Tesla V100 (SM70):
//! 1. Dynamic Multi-LoRA + native SM70 SASS kernels (`lora_down_f32`, `lora_up_add_f32`)
//! 2. Gemma 2/3/4 Logit Soft-Capping (CPU + native SM70 SASS `MUFU.EX2`/`MUFU.RCP`) & YaRN / LongRoPE

use std::collections::HashMap;
use std::ffi::c_void;

use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam,
};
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
// 2. Gemma 2/3/4 Logit Soft-Capping & YaRN / LongRoPE Scaling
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
