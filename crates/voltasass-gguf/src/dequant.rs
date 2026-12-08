//! GGML rows, with the contiguous dimension measured in elements.
use std::io;
use voltasass_pack::fp16::f16_to_f32;

pub const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        20 => "IQ4_NL",
        23 => "IQ4_XS",
        30 => "BF16",
        _ => "unknown",
    }
}

pub(crate) fn layout(ty: u32) -> io::Result<(usize, usize)> {
    Ok(match ty {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        2 | 20 => (32, 18),
        23 => (256, 136),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported GGML type {ty}"),
            ))
        }
    })
}

pub fn row_bytes(ty: u32, cols: usize) -> io::Result<usize> {
    let (n, b) = layout(ty)?;
    if cols == 0 || !cols.is_multiple_of(n) {
        return Err(crate::invalid("invalid GGML row width"));
    }
    (cols / n)
        .checked_mul(b)
        .ok_or_else(|| crate::invalid("row size overflow"))
}
fn word(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn half(b: &[u8], i: usize) -> f32 {
    f16_to_f32(word(b, i))
}

fn nonlinear(q: &[u8], d: f32, out: &mut [f32]) {
    for (i, &v) in q.iter().enumerate() {
        out[i] = d * f32::from(IQ4_VALUES[(v & 15) as usize]);
        out[i + 16] = d * f32::from(IQ4_VALUES[(v >> 4) as usize]);
    }
}

/// Decode complete blocks. Input words use little-endian order, as returned by the reader.
pub fn dequantize_into(ty: u32, bytes: &[u8], out: &mut [f32]) -> io::Result<()> {
    let (n, b) = layout(ty)?;
    if !out.len().is_multiple_of(n)
        || out.len() / n != bytes.len() / b
        || !bytes.len().is_multiple_of(b)
    {
        return Err(crate::invalid("dequantization length mismatch"));
    }
    for (block, y) in bytes.chunks_exact(b).zip(out.chunks_exact_mut(n)) {
        match ty {
            0 => y[0] = f32::from_le_bytes(block.try_into().unwrap()),
            1 => y[0] = half(block, 0),
            30 => y[0] = f32::from_bits(u32::from(word(block, 0)) << 16),
            8 => {
                let d = half(block, 0);
                for (v, &q) in y.iter_mut().zip(&block[2..]) {
                    *v = d * f32::from(q as i8)
                }
            }
            2 => {
                let d = half(block, 0);
                for (i, &q) in block[2..].iter().enumerate() {
                    y[i] = d * (f32::from(q & 15) - 8.);
                    y[i + 16] = d * (f32::from(q >> 4) - 8.);
                }
            }
            20 => nonlinear(&block[2..], half(block, 0), y),
            23 => {
                let d = half(block, 0);
                let high = word(block, 2);
                for (j, group) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let lo = (block[4 + j / 2] >> (4 * (j % 2))) & 15;
                    let scale = lo | ((((high >> (2 * j)) & 3) as u8) << 4);
                    nonlinear(
                        &block[8 + 16 * j..24 + 16 * j],
                        d * (i32::from(scale) - 32) as f32,
                        group,
                    );
                }
            }
            12 | 13 => {
                let d = half(block, 0);
                let dm = half(block, 2);
                let s = &block[4..16];
                let qs = &block[b - 128..];
                for (j, group) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let (sc, min) = if j < 4 {
                        (s[j] & 63, s[j + 4] & 63)
                    } else {
                        (
                            (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
                        )
                    };
                    let scale = d * f32::from(sc);
                    let bias = dm * f32::from(min);
                    for (i, v) in group.iter_mut().enumerate() {
                        let mut q = (qs[32 * (j / 2) + i] >> (4 * (j % 2))) & 15;
                        if ty == 13 {
                            q |= ((block[16 + i] >> j) & 1) << 4
                        }
                        *v = scale * f32::from(q) - bias;
                    }
                }
            }
            14 => {
                let d = half(block, 208);
                for (j, group) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let quarter = j % 4;
                    for (i, v) in group.iter_mut().enumerate() {
                        let low = (block[(j / 4) * 64 + (quarter % 2) * 32 + i]
                            >> (4 * (quarter / 2)))
                            & 15;
                        let hi = (block[128 + (j / 4) * 32 + i] >> (2 * quarter)) & 3;
                        let scale = block[192 + j * 2 + i / 16] as i8;
                        *v = (d * f32::from(scale)) * f32::from((low | (hi << 4)) as i8 - 32);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

// Convert numeric fields of big-endian v3 payloads. Packed bit planes are byte arrays.
pub(crate) fn normalize_big_endian(ty: u32, data: &mut [u8]) -> io::Result<()> {
    let (_, b) = layout(ty)?;
    for block in data.chunks_exact_mut(b) {
        match ty {
            0 => block.reverse(),
            14 => block[208..210].reverse(),
            12 | 13 | 23 => {
                block[..2].reverse();
                block[2..4].reverse()
            }
            _ => block[..2].reverse(),
        }
    }
    Ok(())
}
