use std::error::Error;
use std::sync::{mpsc::SyncSender, Mutex};

type VisionReply = Result<(usize, Vec<f32>), String>;
type VisionRequest = (Vec<u8>, SyncSender<VisionReply>);

/// Loaded GPU vision encoder (`mmproj*.gguf`) running on a dedicated CUDA
/// worker thread so HTTP worker threads can safely encode `image_url` inputs
/// on V100 SM70 with proper CUDA context affinity.
pub struct VisionRuntime {
    tx: Mutex<SyncSender<VisionRequest>>,
}

impl VisionRuntime {
    /// Opens an `mmproj*.gguf` file on a dedicated CUDA worker thread and
    /// uploads its vision encoder + projector weights to the given SM70 device.
    pub fn load_mmproj(
        path: &std::path::Path,
        device_ordinal: i32,
    ) -> Result<Self, Box<dyn Error>> {
        use voltasass_engine::vlm::{
            GpuVisionEncoder, ImageNormConfig, MmprojGguf, PreprocessConfig, VisionMlpKind,
            VisionNormKind, VisionPosEmbedKind,
        };
        use voltasass_runtime::CudaDriver;

        let path = path.to_path_buf();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<VisionRequest>(16);

        std::thread::spawn(move || {
            let init = (|| -> Result<(GpuVisionEncoder, PreprocessConfig, usize), String> {
                let driver = CudaDriver::load().map_err(|e| e.to_string())?;
                let ctx = driver
                    .retain_primary(device_ordinal)
                    .map_err(|e| e.to_string())?;
                let mut mmproj = MmprojGguf::open(&path).map_err(|e| e.to_string())?;
                let md = mmproj.metadata.clone();
                let pos_embed = if md.vision_tensors.iter().any(|t| t == "v.position_embd.weight")
                {
                    VisionPosEmbedKind::Learned2D
                } else {
                    VisionPosEmbedKind::VisionRope2D {
                        rope_theta: 10_000.0,
                    }
                };
                let mlp_kind = if md.vision_tensors.iter().any(|t| t.contains("ffn_gate")) {
                    VisionMlpKind::SwiGlu
                } else {
                    VisionMlpKind::Gelu
                };
                let norm_kind = if md.projector_type.contains("qwen2.5")
                    || md.projector_type.contains("qwen3")
                {
                    VisionNormKind::RmsNorm
                } else {
                    VisionNormKind::LayerNorm
                };
                let weights = mmproj
                    .load_weights(norm_kind, mlp_kind, pos_embed)
                    .map_err(|e| e.to_string())?;
                let llm_hidden_size = weights.config.llm_hidden_size;
                let preprocess = PreprocessConfig {
                    target_width: md.image_size,
                    target_height: md.image_size,
                    patch_size: md.patch_size,
                    spatial_merge_size: md.spatial_merge_size,
                    norm: ImageNormConfig {
                        mean: md.image_mean,
                        std: md.image_std,
                    },
                };
                let encoder = GpuVisionEncoder::new(ctx, &weights).map_err(|e| e.to_string())?;
                Ok((encoder, preprocess, llm_hidden_size))
            })();

            let (encoder, preprocess, llm_hidden_size) = match init {
                Ok(state) => {
                    let _ = ready_tx.send(Ok(()));
                    state
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };

            for (bytes, reply_tx) in job_rx {
                let res = (|| -> VisionReply {
                    use voltasass_engine::vlm::{preprocess_image, RgbImage};
                    let rgb = RgbImage::from_bytes(&bytes)
                        .map_err(|e| format!("invalid image payload: {e}"))?;
                    let pre = preprocess_image(&rgb, &preprocess)
                        .map_err(|e| format!("image preprocess failed: {e}"))?;
                    let (embeddings, _ms) = encoder
                        .encode_image(&pre)
                        .map_err(|e| format!("vision encoder failed: {e}"))?;
                    if embeddings.is_empty() || !embeddings.iter().all(|v| v.is_finite()) {
                        return Err(
                            "vision encoder produced empty or non-finite embeddings".into()
                        );
                    }
                    if llm_hidden_size == 0 || !embeddings.len().is_multiple_of(llm_hidden_size) {
                        return Err("vision encoder output dimension mismatch".into());
                    }
                    let num_tokens = embeddings.len() / llm_hidden_size;
                    Ok((num_tokens, embeddings))
                })();
                let _ = reply_tx.send(res);
            }
        });

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Mutex::new(job_tx),
            }),
            Ok(Err(e)) => Err(e.into()),
            Err(_) => Err("vision encoder worker thread terminated during init".into()),
        }
    }

    /// Decodes an image buffer (PNG/BMP/PPM), preprocesses patches, runs the
    /// GPU vision encoder + projector, and validates finite projected embeddings.
    /// Returns `(num_visual_tokens, projected_embeddings)`.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<(usize, Vec<f32>), String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send((bytes.to_vec(), reply_tx))
            .map_err(|_| "vision encoder worker stopped".to_owned())?;
        reply_rx
            .recv()
            .map_err(|_| "vision encoder worker dropped response".to_owned())?
    }
}
