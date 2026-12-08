//! CPU FP64 numerical oracles, error metrics, and SM70 roofline calculator.
pub mod hybrid;
pub mod metrics;
pub mod moe;
pub mod oracle;
pub mod parity;
pub mod ple;
pub mod roofline;
pub use metrics::*;
pub use oracle::*;
pub use roofline::*;
