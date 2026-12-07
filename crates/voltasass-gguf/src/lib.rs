//! Pure-Rust GGUF v2/v3 parser, IQ4_XS/K-quant decoder, and multi-threaded QPN vpack loader.
pub mod dequant;
pub mod parallel_pack;
pub mod reader;

fn invalid(message: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests;
