//! N32 tiles have independent codes and scales. Global source SHA-256 must consume rows in order.
use crate::{
    dequant::{dequantize_into, row_bytes},
    invalid,
};
use std::{io, sync::mpsc, thread};
use voltasass_pack::{
    quantize_paired_gate_up, quantize_q4s_qpn,
    sha256::{sha256_hex, Sha256},
    Vpack,
};

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub ggml_type: u32,
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}
impl Matrix<'_> {
    fn validate(self) -> io::Result<()> {
        let stride = row_bytes(self.ggml_type, self.cols)?;
        if self.rows == 0 || stride.checked_mul(self.rows) != Some(self.data.len()) {
            return Err(invalid("matrix length mismatch"));
        }
        Ok(())
    }
    fn decode(self, start: usize, end: usize) -> io::Result<Vec<f32>> {
        let stride = self.data.len() / self.rows;
        let mut w = vec![0.; (end - start) * self.cols];
        dequantize_into(
            self.ggml_type,
            &self.data[start * stride..end * stride],
            &mut w,
        )?;
        Ok(w)
    }
}
pub fn repack(matrix: Matrix<'_>) -> io::Result<Vpack> {
    repack_with_threads(matrix, None, available_workers())
}
pub fn repack_paired(gate: Matrix<'_>, up: Matrix<'_>) -> io::Result<Vpack> {
    repack_with_threads(gate, Some(up), available_workers())
}
pub fn available_workers() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

struct Slab {
    pack: Vpack,
    first: Vec<f32>,
    second: Option<Vec<f32>>,
}
fn slab(a: Matrix<'_>, b: Option<Matrix<'_>>, start: usize, end: usize) -> io::Result<Slab> {
    let first = a.decode(start, end)?;
    let second = b.map(|m| m.decode(start, end)).transpose()?;
    let pack = match &second {
        Some(up) => quantize_paired_gate_up(&first, up, end - start, a.cols, 128),
        None => quantize_q4s_qpn(&first, end - start, a.cols, 128),
    }
    .map_err(invalid)?;
    Ok(Slab {
        pack,
        first,
        second,
    })
}
fn hash_values(source: &mut Sha256, values: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        // f32 has no padding. The bytes borrow the initialized slice for this update.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values))
        };
        source.update(bytes);
    }
    #[cfg(target_endian = "big")]
    for value in values {
        source.update(&value.to_le_bytes());
    }
}

/// Set workers to one to invoke the canonical monolithic packer directly.
pub fn repack_with_threads(
    a: Matrix<'_>,
    b: Option<Matrix<'_>>,
    workers: usize,
) -> io::Result<Vpack> {
    a.validate()?;
    if let Some(b) = b {
        b.validate()?;
        if (a.rows, a.cols) != (b.rows, b.cols) {
            return Err(invalid("gate/up shape mismatch"));
        }
    }
    if workers == 0 {
        return Err(invalid("zero workers"));
    }
    let n = a
        .rows
        .checked_mul(if b.is_some() { 2 } else { 1 })
        .ok_or_else(|| invalid("row count overflow"))?;
    let pn = n
        .checked_next_multiple_of(32)
        .ok_or_else(|| invalid("padded row count overflow"))?;
    let pk = a
        .cols
        .checked_next_multiple_of(128)
        .ok_or_else(|| invalid("padded width overflow"))?;
    let total = pn
        .checked_mul(pk)
        .filter(|&v| v <= (isize::MAX as usize) / 4)
        .ok_or_else(|| invalid("matrix too large"))?;
    let tiles = pn / 32;
    let workers = workers.min(tiles);
    if workers == 1 {
        return Ok(slab(a, b, 0, a.rows)?.pack);
    }
    let rows_per_tile = if b.is_some() { 16 } else { 32 };
    let code_bytes = total / 2;
    let scale_bytes = total / 64;
    let mut payload = vec![0; code_bytes + scale_bytes];
    let mut source = Sha256::default();
    // Amortize packer setup while bounding each worker's decoded slab.
    let tiles_per_slab = (1024 * 1024 / (32 * pk * 4)).clamp(1, tiles.div_ceil(workers));
    let slabs = tiles.div_ceil(tiles_per_slab);
    thread::scope(|scope| {
        let mut streams = Vec::new();
        for worker in 0..workers.min(slabs) {
            // Rendezvous bounds decoded storage even when an earlier tile takes longer.
            let (tx, rx) = mpsc::sync_channel(0);
            streams.push(rx);
            thread::Builder::new().spawn_scoped(scope, move || {
                for index in (worker..slabs).step_by(workers) {
                    let start = index * tiles_per_slab * rows_per_tile;
                    if tx
                        .send(slab(
                            a,
                            b,
                            start,
                            (start + tiles_per_slab * rows_per_tile).min(a.rows),
                        ))
                        .is_err()
                    {
                        break;
                    }
                }
            })?;
        }
        let mut manifest = None;
        for index in 0..slabs {
            let tile = index * tiles_per_slab;
            let s = streams[index % workers]
                .recv()
                .map_err(|_| invalid("packing worker stopped"))??;
            let m = s.pack.manifest();
            let (codes, scales) = s.pack.payload().split_at(m.code_bytes);
            let i = tile * (code_bytes / tiles);
            payload[i..i + codes.len()].copy_from_slice(codes);
            let i = code_bytes + tile * (scale_bytes / tiles);
            payload[i..i + scales.len()].copy_from_slice(scales);
            if let Some(up) = &s.second {
                for (gate, up) in s.first.chunks_exact(a.cols).zip(up.chunks_exact(a.cols)) {
                    hash_values(&mut source, gate);
                    hash_values(&mut source, up);
                }
            } else {
                hash_values(&mut source, &s.first);
            }
            if manifest.is_none() {
                manifest = Some(m.clone())
            }
        }
        let mut m = manifest.unwrap();
        m.logical_shape = [n, a.cols];
        m.physical_shape = [pn, pk];
        m.code_bytes = code_bytes;
        m.scale_bytes = scale_bytes;
        m.padding_bytes = payload.len() - (n * a.cols).div_ceil(2) - 2 * n * a.cols.div_ceil(128);
        m.packed_sha256 = sha256_hex(&payload);
        m.source_tensor_sha256 = source.finish_hex();
        Vpack::from_parts(m, payload).map_err(invalid)
    })
}
