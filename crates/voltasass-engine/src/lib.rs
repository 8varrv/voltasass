//! End-to-end native SM70 SASS Transformer Decode Engine.
extern crate self as voltasass_engine;
mod append;
mod argmax;
mod attn_refine;
mod batch_ops;
pub mod chat;
pub mod gdn;
mod gguf_loader;
pub mod generate;
pub use generate::{GenerateParams, Generation, Session, StopReason};
pub mod fixture;
pub mod kv_policy;
pub mod layer;
pub mod model;
pub mod mtp;
pub use model::vpack_cache;
mod native;
mod paged_append;
pub mod ref_layer;
pub mod safetensors;
pub mod sampling;
pub mod spec_arch;
pub mod speculative;
pub mod tokenizer;
mod unicode;
pub use layer::verify_batch::VerifyBatchOutput;
pub use layer::*;
pub use model::{
    greedy_next_token, load_model_from_safetensors, load_model_with_options,
    load_model_with_rotary_dim, MultimodalGeneration, QwenConfig, QwenModel,
};
pub use speculative::{
    generate_speculative, generate_speculative_with_controller, ngram_propose,
    AdaptiveDraftController, SpeculativeMethod, SpeculativeOutput, SpeculativeStats,
};
pub mod qwen4_ops;
pub mod qwen4_loader;
pub mod serving;
pub mod structured;
pub mod arch_ext;
pub mod vlm;
pub mod gdn_chunked;
pub mod context_shift;
