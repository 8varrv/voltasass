//! Prototype & model-free speculative decoding architectures for VoltaSASS:
//! - [`dflash`]: DFlash & DFlash 2 (block diffusion parallel drafting + local 1D conv + Viterbi selector)
//! - [`eagle3`]: EAGLE-3 & EAGLE-3.1 (multi-layer feature fusion, `fc_norm`/`norm_output` drift fix, dynamic tree)
//! - [`suffix`]: SuffixDecoding (path-compressed suffix tree + adaptive length) & Lookahead Decoding (Jacobi N-gram pool)
//! - [`tree_heads`]: General `DraftTree` / Tree Attention verification + Medusa & Hydra multi-head drafters
pub mod dflash;
pub mod dflash_gpu;
pub mod eagle3;
pub mod suffix;
pub mod tree_heads;
pub mod tree_verify_gpu;
