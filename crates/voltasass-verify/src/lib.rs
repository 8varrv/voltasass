//! CPU FP64 numerical oracles, error metrics, and SM70 roofline calculator.
pub mod metrics;
pub mod oracle;
pub mod roofline;
pub use metrics::*;
pub use oracle::*;
pub use roofline::*;
