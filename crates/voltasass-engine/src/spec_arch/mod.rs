//! Speculative decoding architectures for VoltaSASS:
//! - [`suffix`]: SuffixDecoding (path-compressed suffix tree + adaptive length) & Lookahead Decoding (Jacobi N-gram pool)
//! - [`dflash2`]: DFlash 2 block-diffusion speculative draft model (SM70 native SASS)
pub mod dflash2;
pub mod suffix;
