//! Multi-Token Prediction (MTP) native module supporting DeepSeek-V3 /
//! Qwen3.5 / GLM-5 / Nemotron-3 specifications.
//!
//! Each MTP module combines the RMS-normalized embedding of the candidate next
//! token with the RMS-normalized previous hidden state via a `[H, 2*H]` QPN
//! projection (`eh_proj`), runs a dedicated `ResidentLayer` with an independent
//! KV cache, normalizes via `shared_head_norm`, and projects to vocabulary
//! logits using the main model's shared `lm_head`.
use crate::{
    layer::{gem, run_resident, upload, DecodeEngine, Matrix, ResidentLayer},
    ref_layer::{forward_reference, ReferenceCache},
    ModelConfig, PackedLayerWeights,
};
use voltasass_pack::Vpack;
use voltasass_runtime::{DeviceBuffer, RuntimeError};
use voltasass_verify::{gemm_f64_from_vpack, rmsnorm_f64};

type R<T> = Result<T, RuntimeError>;

/// Single resident MTP module on GPU (independent KV cache, shared `embeddings` and `lm_head`).
pub(crate) struct MtpModule {
    pub(crate) enorm: DeviceBuffer,
    pub(crate) hnorm: DeviceBuffer,
    pub(crate) eh_proj: Matrix,
    pub(crate) layer: ResidentLayer,
    pub(crate) shared_head_norm: DeviceBuffer,
    // Reusable per-step scratch buffers (zero allocation during drafting).
    emb: DeviceBuffer,
    eh_concat: DeviceBuffer,
    hidden: DeviceBuffer,
    prev_hidden: DeviceBuffer,
    norm: DeviceBuffer,
}

impl MtpModule {
    pub(crate) fn new(
        e: &DecodeEngine,
        h: usize,
        enorm: DeviceBuffer,
        hnorm: DeviceBuffer,
        eh_proj: Matrix,
        layer: ResidentLayer,
        shared_head_norm: DeviceBuffer,
    ) -> R<Self> {
        let ctx = &e.ctx;
        let emb = ctx.alloc(h * 4)?;
        let eh_concat = upload(ctx, &vec![0f32; (2 * h).next_multiple_of(128)])?;
        let hidden = ctx.alloc(h * 4)?;
        let prev_hidden = ctx.alloc(h * 4)?;
        let norm = upload(ctx, &vec![0f32; h.next_multiple_of(128)])?;
        ctx.synchronize()?;
        Ok(Self {
            enorm,
            hnorm,
            eh_proj,
            layer,
            shared_head_norm,
            emb,
            eh_concat,
            hidden,
            prev_hidden,
            norm,
        })
    }

    pub(crate) fn truncate_kv(&mut self, new_prefix: usize) -> R<()> {
        self.layer.truncate_kv(new_prefix)
    }

    pub(crate) fn kv_prefix(&self) -> usize {
        self.layer.kv_prefix()
    }

    pub(crate) fn set_graph(&mut self, enabled: bool) {
        self.layer.set_graph(enabled);
    }

    pub(crate) fn kv_bytes(&self) -> usize {
        self.layer.kv_bytes()
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.layer.resident_bytes()
            + [
                &self.enorm,
                &self.hnorm,
                &self.eh_proj.data,
                &self.shared_head_norm,
                &self.emb,
                &self.eh_concat,
                &self.hidden,
                &self.prev_hidden,
                &self.norm,
            ]
            .into_iter()
            .map(DeviceBuffer::size_bytes)
            .sum::<usize>()
    }

    /// Upload a host hidden state vector `[H]` into `self.prev_hidden` and
    /// execute one MTP forward step at `pos`, producing:
    /// - updated hidden state in `self.hidden`
    /// - normalized hidden state in `self.norm` (ready for shared `lm_head`).
    pub(crate) fn forward_step_host(
        &mut self,
        e: &DecodeEngine,
        embeddings: &DeviceBuffer,
        prev_hidden: &[f32],
        token_id: usize,
        pos: usize,
        eps: f32,
    ) -> R<()> {
        if prev_hidden.len() * 4 != self.prev_hidden.size_bytes() {
            return Err(RuntimeError::InvalidArg("MTP prev_hidden size mismatch"));
        }
        e.stream().synchronize()?;
        self.prev_hidden.copy_from(prev_hidden)?;
        // Wait for pageable HtoD to finish before the nonblocking stream reads it.
        e.ctx.synchronize()?;
        let prev_ptr = self.prev_hidden.device_ptr();
        self.forward_step_ptr(e, embeddings, prev_ptr, token_id, pos, eps)
    }

    /// Execute one MTP step reading previous hidden state directly from a device
    /// pointer (used when chaining recursively across steps without PCIe round-trips).
    pub(crate) fn forward_step_ptr(
        &mut self,
        e: &DecodeEngine,
        embeddings: &DeviceBuffer,
        prev_hidden_ptr: u64,
        token_id: usize,
        pos: usize,
        eps: f32,
    ) -> R<()> {
        let h = (self.hidden.size_bytes() / 4) as u32;
        // 1. Embed token_id from shared embeddings table.
        e.embedding(embeddings, token_id, &self.emb)?;
        // 2. Concatenate [enorm(embed(t)), hnorm(prev_hidden)] into `eh_concat[0..2*H]`.
        e.rmsnorm_ptr(
            self.emb.device_ptr(),
            self.enorm.device_ptr(),
            self.eh_concat.device_ptr(),
            1,
            h,
            eps,
        )?;
        e.rmsnorm_ptr(
            prev_hidden_ptr,
            self.hnorm.device_ptr(),
            self.eh_concat.device_ptr() + u64::from(h) * 4,
            1,
            h,
            eps,
        )?;
        // 3. Project [2*H] -> [H] via QPN `eh_proj`.
        gem(
            e,
            &self.eh_proj,
            self.eh_concat.device_ptr(),
            self.hidden.device_ptr(),
        )?;
        // 4. Dedicated Transformer layer with independent KV cache at `pos`.
        run_resident(e, &mut self.layer, &self.hidden, pos, None)?;
        // 5. Output RMSNorm before shared `lm_head`.
        e.final_norm(&self.hidden, &self.shared_head_norm, &self.norm, eps)
    }

    /// Device pointer to the output hidden state `[H]` produced by the last step.
    pub(crate) fn hidden_ptr(&self) -> u64 {
        self.hidden.device_ptr()
    }

    /// Device pointer to the normalized hidden state `[H]` ready for `lm_head`.
    pub(crate) fn norm_ptr(&self) -> u64 {
        self.norm.device_ptr()
    }

    /// Copy the current MTP output hidden state `[H]` to host.
    pub(crate) fn download_hidden(&self, e: &DecodeEngine) -> R<Vec<f32>> {
        e.stream().synchronize()?;
        let mut out = vec![0f32; self.hidden.size_bytes() / 4];
        self.hidden.copy_to(&mut out)?;
        Ok(out)
    }
}

/// Output of `QwenModel::draft_mtp`.
#[derive(Debug, Clone)]
pub struct MtpDraftOutput {
    /// Drafted candidate token IDs (up to `num_steps`).
    pub tokens: Vec<usize>,
    /// Optional per-step vocabulary logits (populated when requested for stochastic sampling).
    pub logits: Option<Vec<Vec<f32>>>,
}

/// FP64 CPU reference weights for validating a single MTP module on V100.
pub struct MtpReferenceWeights {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Vpack,
    pub layer: PackedLayerWeights,
    pub shared_head_norm: Vec<f32>,
}

fn project_f64(x: &[f64], w: &Vpack) -> Vec<f64> {
    let hi: Vec<_> = x.iter().map(|&v| v as f32).collect();
    let lo: Vec<_> = x.iter().zip(&hi).map(|(v, h)| v - f64::from(*h)).collect();
    let mut out = gemm_f64_from_vpack(&hi, w, 1);
    for (r, y) in out.iter_mut().enumerate() {
        *y += lo
            .iter()
            .enumerate()
            .map(|(i, v)| v * w.weight_f64(r, i))
            .sum::<f64>();
    }
    out
}

/// Exact FP64 CPU reference for one MTP module step. Returns `(hidden_f64, logits_f64)`.
pub fn forward_mtp_reference(
    c: ModelConfig,
    w: &MtpReferenceWeights,
    cache: &mut ReferenceCache,
    embeddings: &[f32],
    head: &Vpack,
    prev_hidden: &[f64],
    token_id: usize,
    pos: usize,
) -> (Vec<f64>, Vec<f64>) {
    let h = c.hidden_size;
    let eps = f64::from(c.rms_eps);
    let emb: Vec<f64> = embeddings[token_id * h..(token_id + 1) * h]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let enorm_g: Vec<f64> = w.enorm.iter().map(|&v| f64::from(v)).collect();
    let hnorm_g: Vec<f64> = w.hnorm.iter().map(|&v| f64::from(v)).collect();
    let head_g: Vec<f64> = w.shared_head_norm.iter().map(|&v| f64::from(v)).collect();

    let mut eh = rmsnorm_f64(&emb, &enorm_g, eps);
    eh.extend(rmsnorm_f64(prev_hidden, &hnorm_g, eps));
    let proj = project_f64(&eh, &w.eh_proj);
    let hidden = forward_reference(c, &w.layer, cache, &proj, pos);
    let normed = rmsnorm_f64(&hidden, &head_g, eps);
    let logits = project_f64(&normed, head);
    (hidden, logits)
}
