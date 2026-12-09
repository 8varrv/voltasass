//! Multimodal / Vision-Language Model (VLM) PoC for VoltaSASS (Tesla V100 SM70).
//!
//! Provides:
//! 1. Pure-Rust image preprocessing (Raw RGB, PPM P3/P6, BMP 24/32-bit, uncompressed/minimal PNG,
//!    bilinear resize, CLIP/SigLIP/Qwen-VL normalization, 2D patch extraction with `spatial_merge_size`).
//! 2. Native SM70 SASS Vision Encoder execution on V100 GPU (Patch Embedding, 2D PosEmbed / 2D RoPE,
//!    LayerNorm & RMSNorm, Bidirectional Multi-Head Self-Attention, GELU & SwiGLU MLP,
//!    2x2 Spatial Patch Merger & Multimodal Projector, plus optional W4A16 QPN HMMA path).
//! 3. 3D Multimodal RoPE (M-RoPE) position-ID generator and GPU rotary application.
//! 4. `mmproj` GGUF metadata & tensor loader (`clip.vision.*`, `v.*`, `v.blk.*`, `mm.*`)
//!    with a structured GGUF v3 fixture writer for offline verification.
//! 5. Visual Embedding Injection (`<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`).

use std::{
    collections::BTreeMap,
    error::Error,
    ffi::c_void,
    fmt,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    ptr,
};
use voltasass_core::{
    layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, ControlCode, KernelManifest, KernelParam as P,
};
use voltasass_gguf::{
    dequant::dequantize_into,
    reader::{Gguf, Value},
};
use voltasass_kernels_gemm::run_w4a16_qpn_hmma_gemm;
use voltasass_kernels_ops::{build_rmsnorm_f32_cubin, NORM_THREADS};
use voltasass_pack::{fp16::f32_to_f16, quantize_q4s_qpn};
use voltasass_runtime::{
    CudaContext, CudaFunction, CudaStream, CudaTimer, DeviceBuffer, RuntimeError,
};
use voltasass_toolchain::{build_vec_add_f32_cubin, cubin::emit_cubin, isa::*};

// ============================================================================
// Error Type
// ============================================================================

#[derive(Debug)]
pub enum VlmError {
    InvalidInput(String),
    Io(io::Error),
    Runtime(RuntimeError),
}

impl fmt::Display for VlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "VLM invalid input: {msg}"),
            Self::Io(e) => write!(f, "VLM I/O error: {e}"),
            Self::Runtime(e) => write!(f, "VLM CUDA runtime error: {e}"),
        }
    }
}

impl Error for VlmError {}

impl From<io::Error> for VlmError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<RuntimeError> for VlmError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

pub type VlmResult<T> = Result<T, VlmError>;

// ============================================================================
// 1. Pure-Rust Image Preprocessor (Raw RGB / PPM / BMP / Minimal PNG)
// ============================================================================

/// Contiguous RGB8 image (`width * height * 3` bytes, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Construct from raw packed RGB8 bytes.
    pub fn from_raw_rgb(width: usize, height: usize, data: Vec<u8>) -> VlmResult<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| VlmError::InvalidInput("image dimensions overflow".into()))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(VlmError::InvalidInput(format!(
                "raw RGB length {} does not match {}x{}x3",
                data.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Auto-detect and decode PPM (P3/P6), BMP (24/32-bit uncompressed), or
    /// PNG (8-bit Gray/RGB/Indexed/GrayAlpha/RGBA, stored/fixed/dynamic DEFLATE).
    pub fn from_bytes(bytes: &[u8]) -> VlmResult<Self> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
            Self::from_png_bytes(bytes)
        } else if bytes.starts_with(b"BM") {
            Self::from_bmp_bytes(bytes)
        } else if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
            Self::from_ppm_bytes(bytes)
        } else {
            Err(VlmError::InvalidInput(
                "unsupported image format (expected PPM, BMP, or PNG)".into(),
            ))
        }
    }

    /// Read and decode an image file (PPM, BMP, or PNG) from disk.
    #[allow(dead_code)]
    pub fn from_file(path: impl AsRef<Path>) -> VlmResult<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Decode PPM (P6 binary or P3 ASCII).
    pub fn from_ppm_bytes(bytes: &[u8]) -> VlmResult<Self> {
        let mut pos = 0usize;
        let next_token = |buf: &[u8], idx: &mut usize| -> VlmResult<String> {
            loop {
                while *idx < buf.len() && buf[*idx].is_ascii_whitespace() {
                    *idx += 1;
                }
                if *idx < buf.len() && buf[*idx] == b'#' {
                    while *idx < buf.len() && buf[*idx] != b'\n' {
                        *idx += 1;
                    }
                } else {
                    break;
                }
            }
            let start = *idx;
            while *idx < buf.len() && !buf[*idx].is_ascii_whitespace() && buf[*idx] != b'#' {
                *idx += 1;
            }
            if start == *idx {
                return Err(VlmError::InvalidInput("unexpected EOF in PPM header".into()));
            }
            String::from_utf8(buf[start..*idx].to_vec())
                .map_err(|_| VlmError::InvalidInput("non-UTF8 token in PPM header".into()))
        };

        let magic = next_token(bytes, &mut pos)?;
        let width: usize = next_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| VlmError::InvalidInput("invalid PPM width".into()))?;
        let height: usize = next_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| VlmError::InvalidInput("invalid PPM height".into()))?;
        let maxval: usize = next_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| VlmError::InvalidInput("invalid PPM maxval".into()))?;
        if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
            return Err(VlmError::InvalidInput("invalid PPM dimensions/maxval".into()));
        }

        let num_samples = width * height * 3;
        match magic.as_str() {
            "P6" => {
                // Exactly one whitespace byte separates header from binary data.
                if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
                    return Err(VlmError::InvalidInput("missing PPM P6 data delimiter".into()));
                }
                pos += 1;
                let rem = &bytes[pos..];
                if maxval <= 255 {
                    if rem.len() < num_samples {
                        return Err(VlmError::InvalidInput("truncated PPM P6 payload".into()));
                    }
                    let data = if maxval == 255 {
                        rem[..num_samples].to_vec()
                    } else {
                        rem[..num_samples]
                            .iter()
                            .map(|&v| ((v as usize * 255 + maxval / 2) / maxval).min(255) as u8)
                            .collect()
                    };
                    Self::from_raw_rgb(width, height, data)
                } else {
                    if rem.len() < num_samples * 2 {
                        return Err(VlmError::InvalidInput("truncated 16-bit PPM P6".into()));
                    }
                    let mut data = Vec::with_capacity(num_samples);
                    for pair in rem[..num_samples * 2].chunks_exact(2) {
                        let v = u16::from_be_bytes([pair[0], pair[1]]) as usize;
                        data.push(((v * 255 + maxval / 2) / maxval).min(255) as u8);
                    }
                    Self::from_raw_rgb(width, height, data)
                }
            }
            "P3" => {
                let mut data = Vec::with_capacity(num_samples);
                for _ in 0..num_samples {
                    let v: usize = next_token(bytes, &mut pos)?
                        .parse()
                        .map_err(|_| VlmError::InvalidInput("invalid PPM P3 sample".into()))?;
                    data.push(((v * 255 + maxval / 2) / maxval).min(255) as u8);
                }
                Self::from_raw_rgb(width, height, data)
            }
            _ => Err(VlmError::InvalidInput(format!("unsupported PPM magic: {magic}"))),
        }
    }

    /// Encode as binary PPM (P6).
    pub fn to_ppm_bytes(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.data.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Decode uncompressed 24-bit or 32-bit BMP (bottom-up or top-down).
    pub fn from_bmp_bytes(bytes: &[u8]) -> VlmResult<Self> {
        if bytes.len() < 54 || &bytes[0..2] != b"BM" {
            return Err(VlmError::InvalidInput("invalid BMP header".into()));
        }
        let pixel_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let dib_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap());
        if dib_size < 40 {
            return Err(VlmError::InvalidInput("unsupported BMP DIB header".into()));
        }
        let width_i = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
        let height_i = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
        let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
        let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
        if width_i <= 0 || height_i == 0 || compression != 0 || !matches!(bpp, 24 | 32) {
            return Err(VlmError::InvalidInput(
                "only uncompressed 24/32-bit BMP is supported".into(),
            ));
        }
        let width = width_i as usize;
        let top_down = height_i < 0;
        let height = height_i.unsigned_abs() as usize;
        let bytes_per_pixel = (bpp / 8) as usize;
        let row_stride = (width * bytes_per_pixel).next_multiple_of(4);
        if pixel_offset + row_stride * height > bytes.len() {
            return Err(VlmError::InvalidInput("truncated BMP pixel buffer".into()));
        }
        let mut data = vec![0u8; width * height * 3];
        for y in 0..height {
            let src_y = if top_down { y } else { height - 1 - y };
            let src_row = &bytes[pixel_offset + src_y * row_stride..];
            let dst_row = &mut data[y * width * 3..(y + 1) * width * 3];
            for x in 0..width {
                let s = x * bytes_per_pixel;
                let d = x * 3;
                // BMP stores BGR(A)
                dst_row[d] = src_row[s + 2];
                dst_row[d + 1] = src_row[s + 1];
                dst_row[d + 2] = src_row[s];
            }
        }
        Self::from_raw_rgb(width, height, data)
    }

    /// Encode as uncompressed 24-bit bottom-up BMP.
    pub fn to_bmp_bytes(&self) -> Vec<u8> {
        let row_stride = (self.width * 3).next_multiple_of(4);
        let pixel_bytes = row_stride * self.height;
        let file_size = 54 + pixel_bytes;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(self.width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(self.height as i32).to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
        for y in 0..self.height {
            let dst_y = self.height - 1 - y;
            let src_row = &self.data[y * self.width * 3..(y + 1) * self.width * 3];
            let dst_row = &mut out[54 + dst_y * row_stride..54 + (dst_y + 1) * row_stride];
            for x in 0..self.width {
                dst_row[x * 3] = src_row[x * 3 + 2];
                dst_row[x * 3 + 1] = src_row[x * 3 + 1];
                dst_row[x * 3 + 2] = src_row[x * 3];
            }
        }
        out
    }

    /// Decode standard PNG (8-bit non-interlaced Grayscale/RGB/Indexed/GrayAlpha/RGBA,
    /// full zlib/DEFLATE stored + fixed Huffman + dynamic Huffman, PNG filter types 0..=4).
    pub fn from_png_bytes(bytes: &[u8]) -> VlmResult<Self> {
        const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        if bytes.len() < 33 || bytes[..8] != SIG {
            return Err(VlmError::InvalidInput("invalid PNG signature".into()));
        }
        let mut pos = 8usize;
        let mut width = 0usize;
        let mut height = 0usize;
        let mut color_type = 0u8;
        let mut palette: Vec<u8> = Vec::new();
        let mut idat = Vec::new();
        let mut seen_ihdr = false;

        while pos + 12 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &bytes[pos + 4..pos + 8];
            let data_start = pos + 8;
            let data_end = data_start.checked_add(len).ok_or_else(|| {
                VlmError::InvalidInput("PNG chunk length overflow".into())
            })?;
            if data_end + 4 > bytes.len() {
                return Err(VlmError::InvalidInput("truncated PNG chunk".into()));
            }
            let payload = &bytes[data_start..data_end];
            match ctype {
                b"IHDR" => {
                    if payload.len() != 13 {
                        return Err(VlmError::InvalidInput("invalid PNG IHDR length".into()));
                    }
                    width = u32::from_be_bytes(payload[0..4].try_into().unwrap()) as usize;
                    height = u32::from_be_bytes(payload[4..8].try_into().unwrap()) as usize;
                    let bit_depth = payload[8];
                    color_type = payload[9];
                    let compression = payload[10];
                    let filter = payload[11];
                    let interlace = payload[12];
                    if bit_depth != 8
                        || !matches!(color_type, 0 | 2 | 3 | 4 | 6)
                        || compression != 0
                        || filter != 0
                        || interlace != 0
                    {
                        return Err(VlmError::InvalidInput(
                            "PNG decoder supports 8-bit non-interlaced Gray/RGB/Indexed/GrayAlpha/RGBA"
                                .into(),
                        ));
                    }
                    seen_ihdr = true;
                }
                b"PLTE" => {
                    if !payload.len().is_multiple_of(3) {
                        return Err(VlmError::InvalidInput("invalid PNG PLTE length".into()));
                    }
                    palette.extend_from_slice(payload);
                }
                b"IDAT" => idat.extend_from_slice(payload),
                b"IEND" => break,
                _ => {}
            }
            pos = data_end + 4;
        }
        if !seen_ihdr || width == 0 || height == 0 {
            return Err(VlmError::InvalidInput("missing PNG IHDR".into()));
        }
        if color_type == 3 && palette.is_empty() {
            return Err(VlmError::InvalidInput(
                "indexed-color PNG missing PLTE chunk".into(),
            ));
        }

        let raw = inflate_zlib(&idat)?;

        let bpp = match color_type {
            0 | 3 => 1usize,
            4 => 2usize,
            2 => 3usize,
            6 => 4usize,
            _ => unreachable!(),
        };
        let stride = width
            .checked_mul(bpp)
            .ok_or_else(|| VlmError::InvalidInput("PNG stride overflow".into()))?;
        let expected_raw = height
            .checked_mul(stride + 1)
            .ok_or_else(|| VlmError::InvalidInput("PNG scanline buffer overflow".into()))?;
        if raw.len() < expected_raw {
            return Err(VlmError::InvalidInput("truncated PNG scanlines".into()));
        }

        // Unfilter scanlines (types 0..=4).
        let mut prev = vec![0u8; stride];
        let mut curr = vec![0u8; stride];
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            let row_start = y * (stride + 1);
            let ftype = raw[row_start];
            let src = &raw[row_start + 1..row_start + 1 + stride];
            for i in 0..stride {
                let left = if i >= bpp { curr[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                curr[i] = match ftype {
                    0 => src[i],
                    1 => src[i].wrapping_add(left),
                    2 => src[i].wrapping_add(up),
                    3 => src[i].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                    4 => src[i].wrapping_add(paeth_predictor(left, up, up_left)),
                    _ => {
                        return Err(VlmError::InvalidInput(format!(
                            "unsupported PNG filter type {ftype}"
                        )))
                    }
                };
            }
            match color_type {
                0 => {
                    for &g in &curr {
                        data.extend_from_slice(&[g, g, g]);
                    }
                }
                2 => data.extend_from_slice(&curr),
                3 => {
                    for &idx in &curr {
                        let off = usize::from(idx) * 3;
                        if off + 3 > palette.len() {
                            return Err(VlmError::InvalidInput(
                                "PNG palette index out of bounds".into(),
                            ));
                        }
                        data.extend_from_slice(&palette[off..off + 3]);
                    }
                }
                4 => {
                    for px in curr.chunks_exact(2) {
                        data.extend_from_slice(&[px[0], px[0], px[0]]);
                    }
                }
                6 => {
                    for px in curr.chunks_exact(4) {
                        data.extend_from_slice(&px[..3]);
                    }
                }
                _ => unreachable!(),
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        Self::from_raw_rgb(width, height, data)
    }

    /// Encode as a valid uncompressed (stored-deflate) 8-bit RGB PNG.
    pub fn to_uncompressed_png_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

        // IHDR
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        write_png_chunk(&mut out, b"IHDR", &ihdr);

        // Build raw scanlines with filter byte 0.
        let stride = self.width * 3;
        let mut raw = Vec::with_capacity(self.height * (stride + 1));
        for y in 0..self.height {
            raw.push(0);
            raw.extend_from_slice(&self.data[y * stride..(y + 1) * stride]);
        }

        // Wrap in zlib stored deflate blocks (max 65535 bytes per block).
        let mut z = Vec::new();
        z.extend_from_slice(&[0x78, 0x01]);
        let chunks: Vec<&[u8]> = if raw.is_empty() {
            vec![&[]]
        } else {
            raw.chunks(65535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal = u8::from(idx + 1 == chunks.len());
            z.push(bfinal);
            let len = chunk.len() as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(chunk);
        }
        let adler = adler32(&raw);
        z.extend_from_slice(&adler.to_be_bytes());
        write_png_chunk(&mut out, b"IDAT", &z);
        write_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Bilinear resize to `(dst_w, dst_h)` with half-pixel center alignment.
    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> VlmResult<Self> {
        if dst_w == 0 || dst_h == 0 {
            return Err(VlmError::InvalidInput("resize dimensions must be non-zero".into()));
        }
        if dst_w == self.width && dst_h == self.height {
            return Ok(self.clone());
        }
        let mut out = vec![0u8; dst_w * dst_h * 3];
        let scale_x = self.width as f64 / dst_w as f64;
        let scale_y = self.height as f64 / dst_h as f64;

        for y in 0..dst_h {
            let fy = ((y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (self.height - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - y0 as f64;
            let wy0 = 1.0 - wy;

            for x in 0..dst_w {
                let fx = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (self.width - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - x0 as f64;
                let wx0 = 1.0 - wx;

                let p00 = (y0 * self.width + x0) * 3;
                let p01 = (y0 * self.width + x1) * 3;
                let p10 = (y1 * self.width + x0) * 3;
                let p11 = (y1 * self.width + x1) * 3;
                let dst = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let top = self.data[p00 + c] as f64 * wx0 + self.data[p01 + c] as f64 * wx;
                    let bot = self.data[p10 + c] as f64 * wx0 + self.data[p11 + c] as f64 * wx;
                    out[dst + c] = (top * wy0 + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Ok(Self {
            width: dst_w,
            height: dst_h,
            data: out,
        })
    }
}

struct DeflateBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> DeflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn read_bits(&mut self, n: u32) -> VlmResult<u32> {
        if n == 0 {
            return Ok(0);
        }
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err(VlmError::InvalidInput(
                    "unexpected EOF in DEFLATE bitstream".into(),
                ));
            }
            self.bit_buf |= u32::from(self.data[self.pos]) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let discard = self.bit_cnt & 7;
        self.bit_buf >>= discard;
        self.bit_cnt -= discard;
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn read_aligned_slice(&mut self, len: usize) -> VlmResult<&'a [u8]> {
        self.align_byte();
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| VlmError::InvalidInput("DEFLATE slice length overflow".into()))?;
        if end > self.data.len() {
            return Err(VlmError::InvalidInput(
                "unexpected EOF in DEFLATE stored block".into(),
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn remaining_aligned(&mut self) -> &'a [u8] {
        self.align_byte();
        &self.data[self.pos..]
    }
}

struct HuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> VlmResult<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(VlmError::InvalidInput(
                    "DEFLATE Huffman code length exceeds 15".into(),
                ));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(VlmError::InvalidInput(
                    "oversubscribed DEFLATE Huffman tree".into(),
                ));
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for len in 1..=15 {
            offsets[len] = total;
            total += counts[len];
        }
        let mut symbols = vec![0u16; usize::from(total)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                offsets[usize::from(len)] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut DeflateBitReader<'_>) -> VlmResult<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(VlmError::InvalidInput(
            "invalid Huffman code in DEFLATE stream".into(),
        ))
    }
}

fn inflate_huffman_block(
    br: &mut DeflateBitReader<'_>,
    lit_table: &HuffmanTable,
    dist_table: &HuffmanTable,
    out: &mut Vec<u8>,
) -> VlmResult<()> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_table.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let lidx = usize::from(sym - 257);
            if lidx >= LEN_BASE.len() {
                return Err(VlmError::InvalidInput(format!(
                    "invalid DEFLATE length symbol {sym}"
                )));
            }
            let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
            let dsym = usize::from(dist_table.decode(br)?);
            if dsym >= DIST_BASE.len() {
                return Err(VlmError::InvalidInput(format!(
                    "invalid DEFLATE distance symbol {dsym}"
                )));
            }
            let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
            if dist == 0 || dist > out.len() {
                return Err(VlmError::InvalidInput(format!(
                    "DEFLATE back-reference distance {dist} exceeds output length {}",
                    out.len()
                )));
            }
            out.reserve(length);
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
}

/// Pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE: stored, fixed Huffman, dynamic Huffman) decoder.
pub fn inflate_zlib(idat: &[u8]) -> VlmResult<Vec<u8>> {
    if idat.len() < 6 {
        return Err(VlmError::InvalidInput("truncated zlib stream".into()));
    }
    let cmf = idat[0];
    let flg = idat[1];
    if (cmf & 0x0f) != 8 || ((u16::from(cmf) << 8 | u16::from(flg)) % 31) != 0 {
        return Err(VlmError::InvalidInput("invalid zlib header".into()));
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start > idat.len() {
        return Err(VlmError::InvalidInput("truncated zlib FDICT header".into()));
    }

    let mut br = DeflateBitReader::new(&idat[start..]);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bits(1)? != 0;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_slice(4)?;
                let blen = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (blen ^ 0xffff) != nlen {
                    return Err(VlmError::InvalidInput("corrupt DEFLATE stored block".into()));
                }
                let block = br.read_aligned_slice(blen)?;
                out.extend_from_slice(block);
            }
            1 => {
                let mut lit_lens = [0u8; 288];
                lit_lens[..144].fill(8);
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                lit_lens[280..288].fill(8);
                let dist_lens = [5u8; 32];
                let lit_table = HuffmanTable::from_lengths(&lit_lens)?;
                let dist_table = HuffmanTable::from_lengths(&dist_lens)?;
                inflate_huffman_block(&mut br, &lit_table, &dist_table, &mut out)?;
            }
            2 => {
                const CL_ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(VlmError::InvalidInput(
                        "invalid DEFLATE dynamic Huffman header counts".into(),
                    ));
                }
                let mut cl_lens = [0u8; 19];
                for &idx in &CL_ORDER[..hclen] {
                    cl_lens[idx] = br.read_bits(3)? as u8;
                }
                let cl_table = HuffmanTable::from_lengths(&cl_lens)?;
                let total = hlit + hdist;
                let mut lens = Vec::with_capacity(total);
                while lens.len() < total {
                    let sym = cl_table.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let prev = *lens.last().ok_or_else(|| {
                                VlmError::InvalidInput(
                                    "DEFLATE repeat code 16 with no previous length".into(),
                                )
                            })?;
                            let repeat = br.read_bits(2)? as usize + 3;
                            if lens.len() + repeat > total {
                                return Err(VlmError::InvalidInput(
                                    "DEFLATE code length repeat overflow".into(),
                                ));
                            }
                            lens.resize(lens.len() + repeat, prev);
                        }
                        17 => {
                            let repeat = br.read_bits(3)? as usize + 3;
                            if lens.len() + repeat > total {
                                return Err(VlmError::InvalidInput(
                                    "DEFLATE zero-repeat 17 overflow".into(),
                                ));
                            }
                            lens.resize(lens.len() + repeat, 0);
                        }
                        18 => {
                            let repeat = br.read_bits(7)? as usize + 11;
                            if lens.len() + repeat > total {
                                return Err(VlmError::InvalidInput(
                                    "DEFLATE zero-repeat 18 overflow".into(),
                                ));
                            }
                            lens.resize(lens.len() + repeat, 0);
                        }
                        _ => {
                            return Err(VlmError::InvalidInput(
                                "invalid DEFLATE code-length symbol".into(),
                            ))
                        }
                    }
                }
                let lit_table = HuffmanTable::from_lengths(&lens[..hlit])?;
                let dist_table = HuffmanTable::from_lengths(&lens[hlit..])?;
                inflate_huffman_block(&mut br, &lit_table, &dist_table, &mut out)?;
            }
            _ => {
                return Err(VlmError::InvalidInput(
                    "reserved DEFLATE block type 3".into(),
                ))
            }
        }
        if bfinal {
            break;
        }
    }

    let rem = br.remaining_aligned();
    if rem.len() >= 4 {
        let expected = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]);
        let actual = adler32(&out);
        if expected != actual {
            return Err(VlmError::InvalidInput(format!(
                "zlib Adler-32 mismatch: expected {expected:#010x}, got {actual:#010x}"
            )));
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn write_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Channel normalization parameters (applied after scaling RGB `[0, 255]` to `[0.0, 1.0]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageNormConfig {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ImageNormConfig {
    pub fn clip() -> Self {
        Self {
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.26130258, 0.27577711],
        }
    }
    pub fn siglip() -> Self {
        Self {
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }
    pub fn qwen_vl() -> Self {
        Self::clip()
    }
}

/// Image preprocessing and 2D patch-extraction configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreprocessConfig {
    pub target_width: usize,
    pub target_height: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub norm: ImageNormConfig,
}

impl PreprocessConfig {
    pub fn qwen_vl(width: usize, height: usize) -> Self {
        Self {
            target_width: width,
            target_height: height,
            patch_size: 14,
            spatial_merge_size: 2,
            norm: ImageNormConfig::qwen_vl(),
        }
    }
    pub fn siglip(size: usize, patch_size: usize) -> Self {
        Self {
            target_width: size,
            target_height: size,
            patch_size,
            spatial_merge_size: 1,
            norm: ImageNormConfig::siglip(),
        }
    }
}

/// Normalized, patchified image tensor ready for Vision Encoder input.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Row-major `[num_patches, patch_dim]` FP32 patch vectors (each patch is CHW `[3, P, P]`).
    /// When `spatial_merge_size > 1`, patches are ordered in `[merged_h, merged_w, merge, merge]`
    /// blocks so adjacent `merge*merge` patches are contiguous for zero-copy spatial merging.
    pub patches: Vec<f32>,
    pub num_patches: usize,
    pub patch_dim: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_grid_h: usize,
    pub merged_grid_w: usize,
    pub spatial_merge_size: usize,
}

/// Resize, normalize, and extract 2D patches (with optional `spatial_merge_size` block ordering).
pub fn preprocess_image(img: &RgbImage, cfg: &PreprocessConfig) -> VlmResult<PreprocessedImage> {
    if cfg.patch_size == 0 || cfg.spatial_merge_size == 0 {
        return Err(VlmError::InvalidInput(
            "patch_size and spatial_merge_size must be positive".into(),
        ));
    }
    let align = cfg.patch_size * cfg.spatial_merge_size;
    if !cfg.target_width.is_multiple_of(align) || !cfg.target_height.is_multiple_of(align) {
        return Err(VlmError::InvalidInput(format!(
            "target {}x{} must be multiples of patch_size*spatial_merge_size ({align})",
            cfg.target_width, cfg.target_height
        )));
    }
    let resized = img.resize_bilinear(cfg.target_width, cfg.target_height)?;
    let grid_h = cfg.target_height / cfg.patch_size;
    let grid_w = cfg.target_width / cfg.patch_size;
    let merge = cfg.spatial_merge_size;
    let merged_grid_h = grid_h / merge;
    let merged_grid_w = grid_w / merge;
    let num_patches = grid_h * grid_w;
    let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
    let mut patches = Vec::with_capacity(num_patches * patch_dim);

    let inv_std = [
        1.0 / cfg.norm.std[0],
        1.0 / cfg.norm.std[1],
        1.0 / cfg.norm.std[2],
    ];

    for mh in 0..merged_grid_h {
        for mw in 0..merged_grid_w {
            for bh in 0..merge {
                for bw in 0..merge {
                    let py = (mh * merge + bh) * cfg.patch_size;
                    let px = (mw * merge + bw) * cfg.patch_size;
                    for c in 0..3 {
                        let mean = cfg.norm.mean[c];
                        let istd = inv_std[c];
                        for dy in 0..cfg.patch_size {
                            let row_off = ((py + dy) * cfg.target_width + px) * 3 + c;
                            for dx in 0..cfg.patch_size {
                                let v = resized.data[row_off + dx * 3] as f32 / 255.0;
                                patches.push((v - mean) * istd);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        patches,
        num_patches,
        patch_dim,
        grid_t: 1,
        grid_h,
        grid_w,
        merged_grid_h,
        merged_grid_w,
        spatial_merge_size: merge,
    })
}

// ============================================================================
// 2. Native SM70 SASS Kernels for Vision Encoder & M-RoPE
// ============================================================================

struct SassCode(Vec<Instruction>);

impl SassCode {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn issue(&mut self, i: Instruction, ctrl: ControlCode) {
        self.0.push(i.control(ctrl).unwrap());
    }
    fn op(&mut self, i: Instruction) {
        self.issue(i, ControlCode::with_stall(15));
    }
    fn result(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                write_sb: 0,
                ..ControlCode::with_stall(15)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 1,
                ..ControlCode::with_stall(15)
            },
        );
    }
    fn store(&mut self, i: Instruction) {
        self.issue(
            i,
            ControlCode {
                read_sb: 1,
                ..ControlCode::with_stall(15)
            },
        );
        self.issue(
            nop(),
            ControlCode {
                wait_mask: 2,
                ..ControlCode::with_stall(15)
            },
        );
    }
    fn params(&mut self, m: &KernelManifest, regs: &[u8]) {
        for ((off, size), &r) in layout_kernel_params(&m.params)
            .0
            .into_iter()
            .zip(regs)
        {
            let cb = (PARAM_CBANK_BASE + off) as u16;
            self.op(mov_cbank(r, cb));
            if size == 8 {
                self.op(mov_cbank(r + 1, cb + 4));
            }
        }
    }
    fn branch_at(&mut self, from: usize, to: usize, pred: u8) {
        self.0[from] = bra((to as i64 - from as i64 - 1) * 16)
            .pred(pred, false)
            .control(ControlCode::with_stall(0))
            .unwrap();
    }
    fn branch_at_neg(&mut self, from: usize, to: usize, pred: u8) {
        self.0[from] = bra((to as i64 - from as i64 - 1) * 16)
            .pred(pred, true)
            .control(ControlCode::with_stall(0))
            .unwrap();
    }
    fn back(&mut self, to: usize, pred: u8) {
        let from = self.0.len();
        self.op(nop());
        self.branch_at(from, to, pred);
    }
    fn finish(mut self, m: KernelManifest) -> (KernelManifest, Vec<u8>) {
        self.op(exit());
        let bytes = emit_cubin(&m, &self.0);
        (m, bytes)
    }
}

fn sass_shfl_bfly(dst: u8, src: u8, delta: u8) -> Instruction {
    Instruction {
        lo: 0x0c00_1f00_0000_7f89 | (dst as u64) << 16 | (src as u64) << 24 | (delta as u64) << 53,
        hi: 0xe0000,
    }
}

fn sass_i2f_u32(dst: u8, src: u8) -> Instruction {
    Instruction {
        lo: 0x7306 | (dst as u64) << 16 | (src as u64) << 32,
        hi: 0x201000,
    }
}

fn sass_fmax(d: u8, a: u8, b: u8) -> Instruction {
    Instruction {
        lo: 0x7209 | (d as u64) << 16 | (a as u64) << 24 | (b as u64) << 32,
        hi: 0x0780_0000,
    }
}

fn sass_fsub(d: u8, a: u8, b: u8) -> Instruction {
    let mut i = fadd(d, a, b);
    i.lo |= 1 << 63;
    i
}

/// Emit `vlm_gemm_bias_f32`:
/// `C[row, col] = dot(A[row, :], W[col, :]) + (bias ? bias[col] : 0) + (res ? res[row, col] : 0)`
/// Launch: Grid `[n.div_ceil(32), m, 1]`, Block `[32, 1, 1]`.
pub fn build_vlm_gemm_bias_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_gemm_bias_f32".into(),
        params: vec![
            P::ptr("a"),
            P::ptr("w"),
            P::ptr("bias"),
            P::ptr("res"),
            P::ptr("c"),
            P::u32("m"),
            P::u32("n"),
            P::u32("k"),
        ],
        reg_count: 42,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = SassCode::new();
    // a: R10:R11, w: R12:R13, bias: R14:R15, res: R16:R17, c: R18:R19, m: R20, n: R21, k: R22
    c.params(&m, &[10, 12, 14, 16, 18, 20, 21, 22]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY)); // row
    c.op(mov32i(3, 32));
    c.op(imad(4, 1, 3, 0)); // col = ctaid.x * 32 + tid.x
    c.op(isetp_u32(0, Compare::Ge, 4, 21));
    c.op(exit().pred(0, false));
    c.op(isetp_u32(0, Compare::Ge, 2, 20));
    c.op(exit().pred(0, false));

    // a_ptr = a + row * k * 4
    c.op(mov32i(5, 4));
    c.op(imad(6, 2, 22, RZ)); // row * k
    c.op(imad_wide(10, 6, 5, 10));
    // w_ptr = w + col * k * 4
    c.op(imad(7, 4, 22, RZ)); // col * k
    c.op(imad_wide(12, 7, 5, 12));

    c.op(mov(24, RZ)); // acc = 0.0f
    c.op(mov(25, RZ)); // idx = 0
    c.op(mov32i(26, 1));
    c.op(isetp_u32(1, Compare::Lt, 25, 22));
    let skip_loop = c.0.len();
    c.op(nop());
    let loop_head = c.0.len();
    c.result(ldg(27, 10, Width::B32, Scope::Sys));
    c.result(ldg(28, 12, Width::B32, Scope::Sys));
    c.op(ffma(24, 27, 28, 24));
    c.op(imad_wide(10, 26, 5, 10));
    c.op(imad_wide(12, 26, 5, 12));
    c.op(iadd_imm(25, 25, 1));
    c.op(isetp_u32(1, Compare::Lt, 25, 22));
    c.back(loop_head, 1);
    c.branch_at_neg(skip_loop, c.0.len(), 1);

    // Optional bias: if (bias_lo | bias_hi) != 0
    c.op(lop3(29, 14, 15, RZ, 0xfc));
    c.op(isetp_u32(2, Compare::Ne, 29, RZ));
    let skip_bias = c.0.len();
    c.op(nop());
    c.op(imad_wide(14, 4, 5, 14));
    c.result(ldg(27, 14, Width::B32, Scope::Sys));
    c.op(fadd(24, 24, 27));
    c.branch_at_neg(skip_bias, c.0.len(), 2);

    // Output element index = row * n + col
    c.op(imad(8, 2, 21, 4));
    // Optional residual: if (res_lo | res_hi) != 0
    c.op(lop3(29, 16, 17, RZ, 0xfc));
    c.op(isetp_u32(2, Compare::Ne, 29, RZ));
    let skip_res = c.0.len();
    c.op(nop());
    c.op(imad_wide(16, 8, 5, 16));
    c.result(ldg(27, 16, Width::B32, Scope::Sys));
    c.op(fadd(24, 24, 27));
    c.branch_at_neg(skip_res, c.0.len(), 2);

    // Store C[row, col]
    c.op(imad_wide(18, 8, 5, 18));
    c.store(stg(18, 24, Width::B32, Scope::Sys));
    c.finish(m)
}

/// Emit `vlm_layernorm_f32`:
/// `out[r, d] = ((x[r, d] - mean) * rsqrt(var + eps)) * gamma[d] + (beta ? beta[d] : 0)`
/// Launch: Grid `[rows, 1, 1]`, Block `[32, 1, 1]` (1 warp per row, register-only warp reduction).
pub fn build_vlm_layernorm_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_layernorm_f32".into(),
        params: vec![
            P::ptr("x"),
            P::ptr("gamma"),
            P::ptr("beta"),
            P::ptr("out"),
            P::u32("rows"),
            P::u32("hidden"),
            P::f32("eps"),
        ],
        reg_count: 42,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = SassCode::new();
    // x: R10:R11, gamma: R12:R13, beta: R14:R15, out: R16:R17, rows: R18, hidden: R19, eps: R20
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX)); // row
    c.op(isetp_u32(0, Compare::Ge, 1, 18));
    c.op(exit().pred(0, false));

    c.op(mov32i(2, 4));
    c.op(imad(3, 1, 19, RZ)); // row * hidden
    c.op(imad_wide(10, 3, 2, 10)); // x_row
    c.op(imad_wide(16, 3, 2, 16)); // out_row

    // Pass 1: mean
    c.op(mov(21, RZ)); // sum = 0
    c.op(mov(4, 0)); // d = lane
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    let skip1 = c.0.len();
    c.op(nop());
    let loop1 = c.0.len();
    c.op(mov(22, 10));
    c.op(mov(23, 11));
    c.op(imad_wide(22, 4, 2, 22));
    c.result(ldg(24, 22, Width::B32, Scope::Sys));
    c.op(fadd(21, 21, 24));
    c.op(iadd_imm(4, 4, 32));
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    c.back(loop1, 1);
    c.branch_at_neg(skip1, c.0.len(), 1);

    for delta in [16u8, 8, 4, 2, 1] {
        c.result(sass_shfl_bfly(24, 21, delta));
        c.op(fadd(21, 21, 24));
    }
    c.result(sass_i2f_u32(25, 19)); // float(hidden)
    c.result(mufu(25, 25, Mufu::Rcp)); // inv_hidden
    c.op(fmul(26, 21, 25)); // mean in R26

    // Pass 2: variance
    c.op(mov(21, RZ)); // var_sum = 0
    c.op(mov(4, 0));
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    let skip2 = c.0.len();
    c.op(nop());
    let loop2 = c.0.len();
    c.op(mov(22, 10));
    c.op(mov(23, 11));
    c.op(imad_wide(22, 4, 2, 22));
    c.result(ldg(24, 22, Width::B32, Scope::Sys));
    c.op(sass_fsub(24, 24, 26));
    c.op(ffma(21, 24, 24, 21));
    c.op(iadd_imm(4, 4, 32));
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    c.back(loop2, 1);
    c.branch_at_neg(skip2, c.0.len(), 1);

    for delta in [16u8, 8, 4, 2, 1] {
        c.result(sass_shfl_bfly(24, 21, delta));
        c.op(fadd(21, 21, 24));
    }
    c.op(ffma(21, 21, 25, 20)); // var + eps
    c.result(mufu(27, 21, Mufu::Rsq)); // inv_std in R27

    // Check beta != 0 -> P2
    c.op(lop3(28, 14, 15, RZ, 0xfc));
    c.op(isetp_u32(2, Compare::Ne, 28, RZ));

    // Pass 3: normalize + affine
    c.op(mov(4, 0));
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    let skip3 = c.0.len();
    c.op(nop());
    let loop3 = c.0.len();
    c.op(mov(22, 10));
    c.op(mov(23, 11));
    c.op(imad_wide(22, 4, 2, 22));
    c.result(ldg(24, 22, Width::B32, Scope::Sys));
    c.op(sass_fsub(24, 24, 26));
    c.op(fmul(24, 24, 27));
    // gamma[d]
    c.op(mov(22, 12));
    c.op(mov(23, 13));
    c.op(imad_wide(22, 4, 2, 22));
    c.result(ldg(29, 22, Width::B32, Scope::Sys));
    c.op(fmul(24, 24, 29));
    // optional beta[d]
    let skip_b = c.0.len();
    c.op(nop());
    c.op(mov(22, 14));
    c.op(mov(23, 15));
    c.op(imad_wide(22, 4, 2, 22));
    c.result(ldg(29, 22, Width::B32, Scope::Sys));
    c.op(fadd(24, 24, 29));
    c.branch_at_neg(skip_b, c.0.len(), 2);
    // store out[row, d]
    c.op(mov(22, 16));
    c.op(mov(23, 17));
    c.op(imad_wide(22, 4, 2, 22));
    c.store(stg(22, 24, Width::B32, Scope::Sys));
    c.op(iadd_imm(4, 4, 32));
    c.op(isetp_u32(1, Compare::Lt, 4, 19));
    c.back(loop3, 1);
    c.branch_at_neg(skip3, c.0.len(), 1);
    c.finish(m)
}

/// Emit `vlm_rope_f32`:
/// Applies precomputed `(cos, sin)` tables `[seq_len, head_dim/2]` using NeoX rotate-half
/// on `[seq_len, num_heads, head_dim]` (supports arbitrary row stride `row_stride`).
/// Launch: Grid `[(head_dim/2).div_ceil(32), seq_len, num_heads]`, Block `[32, 1, 1]`.
pub fn build_vlm_rope_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_rope_f32".into(),
        params: vec![
            P::ptr("x"),
            P::ptr("cos"),
            P::ptr("sin"),
            P::ptr("out"),
            P::u32("seq_len"),
            P::u32("num_heads"),
            P::u32("head_dim"),
            P::u32("row_stride"),
        ],
        reg_count: 36,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = SassCode::new();
    // x: R10:R11, cos: R12:R13, sin: R14:R15, out: R16:R17
    // seq: R18, heads: R19, head_dim: R20, row_stride: R21
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20, 21]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.result(s2r(2, Special::CtaidY)); // t
    c.result(s2r(3, Special::CtaidZ)); // h
    c.op(mov32i(4, 32));
    c.op(imad(5, 1, 4, 0)); // i = ctaid.x * 32 + tid.x
    // half_dim = head_dim >> 1
    c.op(mov32i(6, 1));
    c.op(shf_r_hi(7, RZ, 6, 20)); // R7 = half_dim
    c.op(isetp_u32(0, Compare::Ge, 5, 7));
    c.op(exit().pred(0, false));
    c.op(isetp_u32(0, Compare::Ge, 2, 18));
    c.op(exit().pred(0, false));
    c.op(isetp_u32(0, Compare::Ge, 3, 19));
    c.op(exit().pred(0, false));

    c.op(mov32i(8, 4));
    // cs_idx = t * half_dim + i
    c.op(imad(9, 2, 7, 5));
    c.op(imad_wide(12, 9, 8, 12));
    c.op(imad_wide(14, 9, 8, 14));
    c.result(ldg(22, 12, Width::B32, Scope::Sys)); // cos
    c.result(ldg(23, 14, Width::B32, Scope::Sys)); // sin

    // elem_idx0 = t * row_stride + h * head_dim + i
    c.op(imad(9, 2, 21, 5));
    c.op(imad(9, 3, 20, 9));
    c.op(imad_wide(10, 9, 8, 10)); // &x[t, h, i]
    c.op(imad_wide(16, 9, 8, 16)); // &out[t, h, i]
    c.result(ldg(24, 10, Width::B32, Scope::Sys)); // x0
    c.op(imad_wide(10, 7, 8, 10)); // &x[t, h, i + half_dim]
    c.result(ldg(25, 10, Width::B32, Scope::Sys)); // x1

    // y0 = x0 * cos - x1 * sin
    c.op(fmul(26, 25, 23));
    c.op(mov32i(28, (-1.0f32).to_bits()));
    c.op(fmul(26, 26, 28));
    c.op(ffma(26, 24, 22, 26));
    // y1 = x0 * sin + x1 * cos
    c.op(fmul(27, 24, 23));
    c.op(ffma(27, 25, 22, 27));

    c.store(stg(16, 26, Width::B32, Scope::Sys));
    c.op(imad_wide(16, 7, 8, 16));
    c.store(stg(16, 27, Width::B32, Scope::Sys));
    c.finish(m)
}

/// Emit `vlm_bidir_attn_f32`:
/// Bidirectional (full, non-causal) Multi-Head Self-Attention with online softmax.
/// Q, K, V are token-major with stride `qkv_stride` (`[seq_len, qkv_stride]`, head `h` at
/// `h * head_dim`). Output is contiguous `[seq_len, num_heads * head_dim]`.
/// Supports `head_dim` in `{32, 64, 96, 128}` (up to 4 elements per warp lane).
/// Launch: Grid `[seq_len, num_heads, 1]`, Block `[32, 1, 1]`.
pub fn build_vlm_bidir_attn_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_bidir_attn_f32".into(),
        params: vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("out"),
            P::u32("seq_len"),
            P::u32("num_heads"),
            P::u32("head_dim"),
            P::u32("qkv_stride"),
            P::f32("scale"),
        ],
        reg_count: 64,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 32,
    };
    let mut c = SassCode::new();
    // q: R10:R11, k: R12:R13, v: R14:R15, out: R16:R17
    // seq_len: R18, num_heads: R19, head_dim: R20, qkv_stride: R21, scale: R22
    c.params(&m, &[10, 12, 14, 16, 18, 19, 20, 21, 22]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(1, Special::CtaidX)); // t_q
    c.result(s2r(2, Special::CtaidY)); // head
    c.op(isetp_u32(0, Compare::Ge, 1, 18));
    c.op(exit().pred(0, false));
    c.op(isetp_u32(0, Compare::Ge, 2, 19));
    c.op(exit().pred(0, false));

    c.op(mov32i(3, 4)); // sizeof(f32)
    c.op(mov32i(4, 32)); // 32 floats (32 * 4 = 128 byte step between chunks)
    c.op(imad(5, 2, 20, 0)); // head_offset + lane
    // q_ptr = q + (t_q * qkv_stride + head * head_dim + lane) * 4
    c.op(imad(6, 1, 21, 5));
    c.op(imad_wide(10, 6, 3, 10));
    // k_ptr = k + (head * head_dim + lane) * 4
    c.op(imad_wide(12, 5, 3, 12));
    // v_ptr = v + (head * head_dim + lane) * 4
    c.op(imad_wide(14, 5, 3, 14));
    // out_ptr = out + (t_q * (num_heads * head_dim) + head * head_dim + lane) * 4
    c.op(imad(7, 19, 20, RZ)); // hidden = num_heads * head_dim
    c.op(imad(8, 1, 7, 5));
    c.op(imad_wide(16, 8, 3, 16));

    // Predicates P1..P4 for chunks j=0..3: (lane + 32*j) < head_dim
    for j in 0..4u8 {
        c.op(iadd_imm(9, 0, i32::from(j) * 32));
        c.op(isetp_u32(1 + j, Compare::Lt, 9, 20));
    }

    // Load Q into R40..R43 and zero acc in R44..R47
    c.op(mov(24, 10));
    c.op(mov(25, 11));
    for j in 0..4u8 {
        c.op(mov(40 + j, RZ));
        c.op(mov(44 + j, RZ));
        c.result(ldg(40 + j, 24, Width::B32, Scope::Sys).pred(1 + j, false));
        c.op(imad_wide(24, 3, 4, 24)); // + 128 bytes
    }

    c.op(mov32i(30, f32::NEG_INFINITY.to_bits())); // m
    c.op(mov(31, RZ)); // l_sum
    c.op(mov32i(32, std::f32::consts::LOG2_E.to_bits()));
    c.op(mov(23, RZ)); // t_k = 0
    c.op(isetp_u32(5, Compare::Lt, 23, 18));
    let skip_k = c.0.len();
    c.op(nop());

    let k_loop = c.0.len();
    // Load K[t_k] and compute partial dot in R33
    c.op(mov(33, RZ));
    c.op(mov(24, 12));
    c.op(mov(25, 13));
    for j in 0..4u8 {
        c.op(mov(34, RZ));
        c.result(ldg(34, 24, Width::B32, Scope::Sys).pred(1 + j, false));
        c.op(ffma(33, 40 + j, 34, 33));
        c.op(imad_wide(24, 3, 4, 24));
    }
    // Warp butterfly sum of dot
    for delta in [16u8, 8, 4, 2, 1] {
        c.result(sass_shfl_bfly(34, 33, delta));
        c.op(fadd(33, 33, 34));
    }
    c.op(fmul(33, 33, 22)); // score = dot * scale

    // Online softmax update: m_new = max(m, score)
    c.op(sass_fmax(35, 30, 33)); // m_new in R35
    c.op(sass_fsub(36, 30, 35)); // m - m_new
    c.op(fmul(36, 36, 32));
    c.result(mufu(36, 36, Mufu::Ex2)); // alpha in R36
    c.op(sass_fsub(37, 33, 35)); // score - m_new
    c.op(fmul(37, 37, 32));
    c.result(mufu(37, 37, Mufu::Ex2)); // p in R37
    c.op(ffma(31, 31, 36, 37)); // l_sum = l_sum * alpha + p
    c.op(mov(30, 35)); // m = m_new

    // Accumulate V[t_k]: acc[j] = acc[j] * alpha + p * v[j]
    c.op(mov(24, 14));
    c.op(mov(25, 15));
    for j in 0..4u8 {
        c.op(mov(34, RZ));
        c.result(ldg(34, 24, Width::B32, Scope::Sys).pred(1 + j, false));
        c.op(fmul(44 + j, 44 + j, 36));
        c.op(ffma(44 + j, 37, 34, 44 + j));
        c.op(imad_wide(24, 3, 4, 24));
    }

    // Advance k_ptr, v_ptr by qkv_stride * 4 bytes
    c.op(imad_wide(12, 21, 3, 12));
    c.op(imad_wide(14, 21, 3, 14));
    c.op(iadd_imm(23, 23, 1));
    c.op(isetp_u32(5, Compare::Lt, 23, 18));
    c.back(k_loop, 5);
    c.branch_at_neg(skip_k, c.0.len(), 5);

    // Normalize and store out[t_q, head, :]
    c.result(mufu(31, 31, Mufu::Rcp)); // inv_l
    c.op(mov(24, 16));
    c.op(mov(25, 17));
    for j in 0..4u8 {
        c.op(fmul(44 + j, 44 + j, 31));
        c.store(stg(24, 44 + j, Width::B32, Scope::Sys).pred(1 + j, false));
        c.op(imad_wide(24, 3, 4, 24));
    }
    c.finish(m)
}

/// Emit `vlm_gelu_f32`:
/// Overflow-free tanh-approximation GELU:
/// `z = sqrt(2/pi) * (x + 0.044715 * x^3)`, `e = exp(-2*|z|)`,
/// `y = (z >= 0) ? x / (1 + e) : (x * e) / (1 + e)`.
/// Launch: Grid `[n.div_ceil(128), 1, 1]`, Block `[128, 1, 1]`.
pub fn build_vlm_gelu_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_gelu_f32".into(),
        params: vec![P::ptr("x"), P::ptr("out"), P::u32("n")],
        reg_count: 28,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 128,
    };
    let mut c = SassCode::new();
    // x: R10:R11, out: R12:R13, n: R14
    c.params(&m, &[10, 12, 14]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(mov32i(2, 128));
    c.op(imad(3, 1, 2, 0));
    c.op(isetp_u32(0, Compare::Ge, 3, 14));
    c.op(exit().pred(0, false));

    c.op(mov32i(4, 4));
    c.op(imad_wide(10, 3, 4, 10));
    c.op(imad_wide(12, 3, 4, 12));
    c.result(ldg(15, 10, Width::B32, Scope::Sys)); // x

    // z = 0.7978845608 * (x + 0.044715 * x^3)
    c.op(fmul(16, 15, 15)); // x^2
    c.op(fmul(16, 16, 15)); // x^3
    c.op(mov32i(17, 0.044715f32.to_bits()));
    c.op(ffma(16, 16, 17, 15)); // x + 0.044715 * x^3
    c.op(mov32i(17, 0.7978845608f32.to_bits())); // sqrt(2/pi)
    c.op(fmul(16, 16, 17)); // z in R16

    // Check z < 0 via sign bit (u32 > 0x7fffffff)
    c.op(mov32i(18, 0x7fff_ffff));
    c.op(isetp_u32(1, Compare::Gt, 16, 18)); // P1 = (z < 0)
    c.op(lop3(19, 16, 18, RZ, 0xc0)); // |z| in R19
    c.op(mov32i(17, (-2.0f32 * std::f32::consts::LOG2_E).to_bits()));
    c.op(fmul(19, 19, 17));
    c.result(mufu(19, 19, Mufu::Ex2)); // e = exp(-2*|z|) in R19
    c.op(mov32i(17, 1.0f32.to_bits()));
    c.op(fadd(20, 19, 17)); // 1 + e
    c.result(mufu(20, 20, Mufu::Rcp)); // 1 / (1 + e)
    c.op(fmul(15, 15, 19).pred(1, false)); // if z < 0: x *= e
    c.op(fmul(15, 15, 20)); // y = x * [e] / (1 + e)

    c.store(stg(12, 15, Width::B32, Scope::Sys));
    c.finish(m)
}

/// Emit `vlm_swiglu_f32`:
/// `out[i] = silu(gate[i]) * up[i]` (overflow-free `|g|` formulation).
/// Launch: Grid `[n.div_ceil(128), 1, 1]`, Block `[128, 1, 1]`.
pub fn build_vlm_swiglu_f32_cubin() -> (KernelManifest, Vec<u8>) {
    let m = KernelManifest {
        name: "vlm_swiglu_f32".into(),
        params: vec![P::ptr("gate"), P::ptr("up"), P::ptr("out"), P::u32("n")],
        reg_count: 28,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        named_barriers: 0,
        max_threads_per_block: 128,
    };
    let mut c = SassCode::new();
    // gate: R10:R11, up: R12:R13, out: R14:R15, n: R16
    c.params(&m, &[10, 12, 14, 16]);
    c.result(s2r(0, Special::TidX));
    c.result(s2r(1, Special::CtaidX));
    c.op(mov32i(2, 128));
    c.op(imad(3, 1, 2, 0));
    c.op(isetp_u32(0, Compare::Ge, 3, 16));
    c.op(exit().pred(0, false));

    c.op(mov32i(4, 4));
    c.op(imad_wide(10, 3, 4, 10));
    c.op(imad_wide(12, 3, 4, 12));
    c.op(imad_wide(14, 3, 4, 14));
    c.result(ldg(17, 10, Width::B32, Scope::Sys)); // gate
    c.result(ldg(18, 12, Width::B32, Scope::Sys)); // up

    c.op(mov32i(19, 0x7fff_ffff));
    c.op(isetp_u32(1, Compare::Gt, 17, 19)); // P1 = (gate < 0)
    c.op(lop3(20, 17, 19, RZ, 0xc0)); // |gate|
    c.op(mov32i(21, (-std::f32::consts::LOG2_E).to_bits()));
    c.op(fmul(20, 20, 21));
    c.result(mufu(20, 20, Mufu::Ex2)); // e = exp(-|gate|)
    c.op(mov32i(21, 1.0f32.to_bits()));
    c.op(fadd(22, 20, 21)); // 1 + e
    c.result(mufu(22, 22, Mufu::Rcp)); // 1 / (1 + e)
    c.op(fmul(17, 17, 20).pred(1, false)); // if gate < 0: gate *= e
    c.op(fmul(17, 17, 22)); // silu(gate)
    c.op(fmul(17, 17, 18)); // silu(gate) * up

    c.store(stg(14, 17, Width::B32, Scope::Sys));
    c.finish(m)
}

// ============================================================================
// 3. Vision Encoder (ViT / SigLIP / Qwen-VL) SM70 GPU Execution & FP64 Oracle
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionNormKind {
    LayerNorm,
    RmsNorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionMlpKind {
    Gelu,
    SwiGlu,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VisionPosEmbedKind {
    /// Additive learned 2D positional embedding `[num_patches, hidden_size]`.
    Learned2D,
    /// Qwen2-VL / Qwen2.5-VL style 2D rotary position embedding on Q/K.
    VisionRope2D { rope_theta: f64 },
}

#[derive(Clone, Debug)]
pub struct VisionEncoderConfig {
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub llm_hidden_size: usize,
    pub norm_eps: f32,
    pub norm_kind: VisionNormKind,
    pub mlp_kind: VisionMlpKind,
    pub pos_embed: VisionPosEmbedKind,
}

impl VisionEncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }
    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
    pub fn validate(&self) -> VlmResult<()> {
        if self.patch_size == 0
            || self.spatial_merge_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_heads == 0
            || self.num_layers == 0
            || self.llm_hidden_size == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
        {
            return Err(VlmError::InvalidInput("invalid VisionEncoderConfig".into()));
        }
        let hd = self.head_dim();
        if !matches!(hd, 32 | 64 | 96 | 128) {
            return Err(VlmError::InvalidInput(format!(
                "head_dim {hd} must be 32, 64, 96, or 128 for SM70 bidirectional attention"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct VisionBlockWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Option<Vec<f32>>,
    /// Combined QKV `[3 * hidden_size, hidden_size]`.
    pub qkv_weight: Vec<f32>,
    pub qkv_bias: Option<Vec<f32>>,
    /// Output projection `[hidden_size, hidden_size]`.
    pub proj_weight: Vec<f32>,
    pub proj_bias: Option<Vec<f32>>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Option<Vec<f32>>,
    /// For Gelu: `[intermediate_size, hidden_size]`. For SwiGlu: gate `[intermediate_size, hidden_size]`.
    pub mlp_fc1_weight: Vec<f32>,
    pub mlp_fc1_bias: Option<Vec<f32>>,
    /// Used only for SwiGlu: up `[intermediate_size, hidden_size]`.
    pub mlp_up_weight: Option<Vec<f32>>,
    pub mlp_up_bias: Option<Vec<f32>>,
    /// Down projection `[hidden_size, intermediate_size]`.
    pub mlp_fc2_weight: Vec<f32>,
    pub mlp_fc2_bias: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct VisionProjectorWeights {
    /// Post-encoder norm before spatial merge `[hidden_size]`.
    pub post_norm_weight: Vec<f32>,
    pub post_norm_bias: Option<Vec<f32>>,
    /// FC1 `[merged_dim, merged_dim]` (maps `hidden * merge^2 -> merged_dim`).
    pub fc1_weight: Vec<f32>,
    pub fc1_bias: Option<Vec<f32>>,
    /// FC2 `[llm_hidden_size, merged_dim]`.
    pub fc2_weight: Vec<f32>,
    pub fc2_bias: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct VisionEncoderWeights {
    pub config: VisionEncoderConfig,
    /// Patch embedding `[hidden_size, patch_dim]`.
    pub patch_embed_weight: Vec<f32>,
    pub patch_embed_bias: Option<Vec<f32>>,
    /// Learned 2D positional embedding `[num_patches, hidden_size]` when `Learned2D`.
    pub pos_embed: Option<Vec<f32>>,
    pub blocks: Vec<VisionBlockWeights>,
    pub projector: VisionProjectorWeights,
}

impl VisionEncoderWeights {
    /// Generate deterministic synthetic weights for testing/benchmarking.
    pub fn synthetic(config: VisionEncoderConfig, num_patches: usize, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        fn gen_vec(st: &mut u64, len: usize, scale: f32) -> Vec<f32> {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                *st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*st >> 33) as f32) / (u32::MAX as f32) - 0.5;
                out.push(u * 2.0 * scale);
            }
            out
        }
        fn gen_ones(st: &mut u64, len: usize) -> Vec<f32> {
            let mut v = gen_vec(st, len, 0.05);
            for x in &mut v {
                *x += 1.0;
            }
            v
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let pdim = config.patch_dim();
        let mdim = config.merged_dim();
        let lh = config.llm_hidden_size;
        let use_bias = config.norm_kind == VisionNormKind::LayerNorm;

        let patch_embed_weight = gen_vec(&mut st, h * pdim, (1.0 / pdim as f32).sqrt() * 0.5);
        let patch_embed_bias = use_bias.then(|| gen_vec(&mut st, h, 0.02));
        let pos_embed = matches!(config.pos_embed, VisionPosEmbedKind::Learned2D)
            .then(|| gen_vec(&mut st, num_patches * h, 0.05));

        let mut blocks = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            let w_scale = (1.0 / h as f32).sqrt() * 0.4;
            let down_scale = (1.0 / inter as f32).sqrt() * 0.4;
            blocks.push(VisionBlockWeights {
                norm1_weight: gen_ones(&mut st, h),
                norm1_bias: use_bias.then(|| gen_vec(&mut st, h, 0.02)),
                qkv_weight: gen_vec(&mut st, 3 * h * h, w_scale),
                qkv_bias: Some(gen_vec(&mut st, 3 * h, 0.02)),
                proj_weight: gen_vec(&mut st, h * h, w_scale),
                proj_bias: Some(gen_vec(&mut st, h, 0.02)),
                norm2_weight: gen_ones(&mut st, h),
                norm2_bias: use_bias.then(|| gen_vec(&mut st, h, 0.02)),
                mlp_fc1_weight: gen_vec(&mut st, inter * h, w_scale),
                mlp_fc1_bias: Some(gen_vec(&mut st, inter, 0.02)),
                mlp_up_weight: (config.mlp_kind == VisionMlpKind::SwiGlu)
                    .then(|| gen_vec(&mut st, inter * h, w_scale)),
                mlp_up_bias: (config.mlp_kind == VisionMlpKind::SwiGlu)
                    .then(|| gen_vec(&mut st, inter, 0.02)),
                mlp_fc2_weight: gen_vec(&mut st, h * inter, down_scale),
                mlp_fc2_bias: Some(gen_vec(&mut st, h, 0.02)),
            });
        }

        let projector = VisionProjectorWeights {
            post_norm_weight: gen_ones(&mut st, h),
            post_norm_bias: use_bias.then(|| gen_vec(&mut st, h, 0.02)),
            fc1_weight: gen_vec(&mut st, mdim * mdim, (1.0 / mdim as f32).sqrt() * 0.4),
            fc1_bias: Some(gen_vec(&mut st, mdim, 0.02)),
            fc2_weight: gen_vec(&mut st, lh * mdim, (1.0 / mdim as f32).sqrt() * 0.4),
            fc2_bias: Some(gen_vec(&mut st, lh, 0.02)),
        };

        Self {
            config,
            patch_embed_weight,
            patch_embed_bias,
            pos_embed,
            blocks,
            projector,
        }
    }
}

/// Build 2D Vision RoPE `(cos, sin)` tables `[num_patches, head_dim/2]` in spatial-merge order.
pub fn build_vision_rope_2d_cos_sin(
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let quarter = half / 2;
    let mh = grid_h / spatial_merge_size;
    let mw = grid_w / spatial_merge_size;
    let num_patches = grid_h * grid_w;
    let mut cos_out = Vec::with_capacity(num_patches * half);
    let mut sin_out = Vec::with_capacity(num_patches * half);

    let inv_freq: Vec<f64> = (0..quarter)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (half as f64)))
        .collect();

    for y_m in 0..mh {
        for x_m in 0..mw {
            for bh in 0..spatial_merge_size {
                for bw in 0..spatial_merge_size {
                    let h_pos = (y_m * spatial_merge_size + bh) as f64;
                    let w_pos = (x_m * spatial_merge_size + bw) as f64;
                    for &f in &inv_freq {
                        let a = h_pos * f;
                        cos_out.push(a.cos() as f32);
                        sin_out.push(a.sin() as f32);
                    }
                    for &f in &inv_freq {
                        let a = w_pos * f;
                        cos_out.push(a.cos() as f32);
                        sin_out.push(a.sin() as f32);
                    }
                }
            }
        }
    }
    (cos_out, sin_out)
}

fn upload_f32(ctx: &CudaContext, data: &[f32]) -> Result<DeviceBuffer, RuntimeError> {
    let mut buf = ctx.alloc(std::mem::size_of_val(data))?;
    buf.copy_from(data)?;
    Ok(buf)
}

fn upload_opt_f32(
    ctx: &CudaContext,
    data: &Option<Vec<f32>>,
) -> Result<Option<DeviceBuffer>, RuntimeError> {
    data.as_ref().map(|v| upload_f32(ctx, v)).transpose()
}

struct GpuVisionBlock {
    norm1_w: DeviceBuffer,
    norm1_b: Option<DeviceBuffer>,
    qkv_w: DeviceBuffer,
    qkv_b: Option<DeviceBuffer>,
    proj_w: DeviceBuffer,
    proj_b: Option<DeviceBuffer>,
    norm2_w: DeviceBuffer,
    norm2_b: Option<DeviceBuffer>,
    mlp_fc1_w: DeviceBuffer,
    mlp_fc1_b: Option<DeviceBuffer>,
    mlp_up_w: Option<DeviceBuffer>,
    mlp_up_b: Option<DeviceBuffer>,
    mlp_fc2_w: DeviceBuffer,
    mlp_fc2_b: Option<DeviceBuffer>,
}

/// Output of high-level GPU Vision Encoder inference (`[num_tokens, llm_hidden]` FP32).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct EncodedImage {
    /// Projected visual embeddings in row-major `[num_tokens, llm_hidden]` layout.
    pub embeddings: Vec<f32>,
    /// Number of visual tokens after spatial patch merging (`grid_t * grid_h * grid_w`).
    pub num_tokens: usize,
    /// LLM hidden dimension per visual token.
    pub llm_hidden: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// V100 GPU execution time in milliseconds.
    pub elapsed_ms: f64,
}

/// Device-resident SM70 Vision Encoder + 2x2 Spatial Merger + Multimodal Projector.
pub struct GpuVisionEncoder {
    ctx: CudaContext,
    stream: CudaStream,
    pub config: VisionEncoderConfig,
    #[allow(dead_code)]
    preprocess_config: PreprocessConfig,
    // Native SM70 SASS kernels
    gemm_bias: CudaFunction,
    layernorm: CudaFunction,
    rmsnorm: CudaFunction,
    rope: CudaFunction,
    bidir_attn: CudaFunction,
    gelu: CudaFunction,
    swiglu: CudaFunction,
    vec_add: CudaFunction,
    // Device-resident weights
    patch_w: DeviceBuffer,
    patch_b: Option<DeviceBuffer>,
    pos_embed: Option<DeviceBuffer>,
    blocks: Vec<GpuVisionBlock>,
    post_norm_w: DeviceBuffer,
    post_norm_b: Option<DeviceBuffer>,
    proj_fc1_w: DeviceBuffer,
    proj_fc1_b: Option<DeviceBuffer>,
    proj_fc2_w: DeviceBuffer,
    proj_fc2_b: Option<DeviceBuffer>,
}

fn default_preprocess_for_weights(weights: &VisionEncoderWeights) -> PreprocessConfig {
    let cfg = &weights.config;
    let align = (cfg.patch_size * cfg.spatial_merge_size).max(1);
    let side = if let Some(pos) = &weights.pos_embed {
        let num_patches = pos.len() / cfg.hidden_size.max(1);
        let grid = (num_patches as f64).sqrt().round() as usize;
        if grid * grid == num_patches && grid > 0 && (grid * cfg.patch_size).is_multiple_of(align) {
            grid * cfg.patch_size
        } else {
            224usize.div_ceil(align) * align
        }
    } else {
        224usize.div_ceil(align) * align
    };
    PreprocessConfig {
        target_width: side,
        target_height: side,
        patch_size: cfg.patch_size,
        spatial_merge_size: cfg.spatial_merge_size,
        norm: ImageNormConfig::qwen_vl(),
    }
}

impl GpuVisionEncoder {
    /// Load all Vision Encoder + Projector weights and SM70 CUBINs onto the V100 GPU.
    pub fn new(ctx: CudaContext, weights: &VisionEncoderWeights) -> VlmResult<Self> {
        weights.config.validate()?;
        let preprocess_config = default_preprocess_for_weights(weights);
        let stream = ctx.create_stream()?;
        let load = |(m, bytes): (KernelManifest, Vec<u8>)| -> Result<CudaFunction, RuntimeError> {
            // SAFETY: native SM70 CUBIN emitted by VoltaSASS toolchain with validated ABI.
            unsafe { ctx.load_trusted_cubin(&bytes) }?.get_function(&m.name)
        };

        let gemm_bias = load(build_vlm_gemm_bias_f32_cubin())?;
        let layernorm = load(build_vlm_layernorm_f32_cubin())?;
        let rmsnorm = load(build_rmsnorm_f32_cubin())?;
        let rope = load(build_vlm_rope_f32_cubin())?;
        let bidir_attn = load(build_vlm_bidir_attn_f32_cubin())?;
        let gelu = load(build_vlm_gelu_f32_cubin())?;
        let swiglu = load(build_vlm_swiglu_f32_cubin())?;
        let vec_add = load(build_vec_add_f32_cubin())?;

        let patch_w = upload_f32(&ctx, &weights.patch_embed_weight)?;
        let patch_b = upload_opt_f32(&ctx, &weights.patch_embed_bias)?;
        let pos_embed = upload_opt_f32(&ctx, &weights.pos_embed)?;

        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for b in &weights.blocks {
            blocks.push(GpuVisionBlock {
                norm1_w: upload_f32(&ctx, &b.norm1_weight)?,
                norm1_b: upload_opt_f32(&ctx, &b.norm1_bias)?,
                qkv_w: upload_f32(&ctx, &b.qkv_weight)?,
                qkv_b: upload_opt_f32(&ctx, &b.qkv_bias)?,
                proj_w: upload_f32(&ctx, &b.proj_weight)?,
                proj_b: upload_opt_f32(&ctx, &b.proj_bias)?,
                norm2_w: upload_f32(&ctx, &b.norm2_weight)?,
                norm2_b: upload_opt_f32(&ctx, &b.norm2_bias)?,
                mlp_fc1_w: upload_f32(&ctx, &b.mlp_fc1_weight)?,
                mlp_fc1_b: upload_opt_f32(&ctx, &b.mlp_fc1_bias)?,
                mlp_up_w: upload_opt_f32(&ctx, &b.mlp_up_weight)?,
                mlp_up_b: upload_opt_f32(&ctx, &b.mlp_up_bias)?,
                mlp_fc2_w: upload_f32(&ctx, &b.mlp_fc2_weight)?,
                mlp_fc2_b: upload_opt_f32(&ctx, &b.mlp_fc2_bias)?,
            });
        }

        let post_norm_w = upload_f32(&ctx, &weights.projector.post_norm_weight)?;
        let post_norm_b = upload_opt_f32(&ctx, &weights.projector.post_norm_bias)?;
        let proj_fc1_w = upload_f32(&ctx, &weights.projector.fc1_weight)?;
        let proj_fc1_b = upload_opt_f32(&ctx, &weights.projector.fc1_bias)?;
        let proj_fc2_w = upload_f32(&ctx, &weights.projector.fc2_weight)?;
        let proj_fc2_b = upload_opt_f32(&ctx, &weights.projector.fc2_bias)?;
        ctx.synchronize()?;

        Ok(Self {
            ctx,
            stream,
            config: weights.config.clone(),
            preprocess_config,
            gemm_bias,
            layernorm,
            rmsnorm,
            rope,
            bidir_attn,
            gelu,
            swiglu,
            vec_add,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            post_norm_w,
            post_norm_b,
            proj_fc1_w,
            proj_fc1_b,
            proj_fc2_w,
            proj_fc2_b,
        })
    }

    /// Construct a GPU-resident Vision Encoder directly from an opened `MmprojGguf`,
    /// automatically inferring norm/MLP/positional-encoding variants and preprocessing metadata.
    #[allow(dead_code)]
    pub fn from_mmproj_gguf(ctx: CudaContext, mmproj: &MmprojGguf) -> VlmResult<Self> {
        let mut reader = MmprojGguf::open(&mmproj.path)?;
        let (norm_kind, mlp_kind, pos_embed) = reader.infer_architecture();
        let weights = reader.load_weights(norm_kind, mlp_kind, pos_embed)?;
        let mut encoder = Self::new(ctx, &weights)?;
        encoder.preprocess_config = reader.preprocess_config();
        Ok(encoder)
    }

    /// Active preprocessing configuration used by `encode_image_file` / `encode_image_bytes`.
    #[allow(dead_code)]
    pub fn preprocess_config(&self) -> PreprocessConfig {
        self.preprocess_config
    }

    /// Override the default preprocessing configuration.
    #[allow(dead_code)]
    pub fn with_preprocess_config(mut self, cfg: PreprocessConfig) -> Self {
        self.preprocess_config = cfg;
        self
    }

    /// End-to-end single-call RGB image -> preprocess -> V100 GPU Vision Encoder -> `[N_vis, llm_hidden]`.
    #[allow(dead_code)]
    pub fn encode_rgb(&self, img: &RgbImage) -> VlmResult<EncodedImage> {
        let pre = preprocess_image(img, &self.preprocess_config)?;
        let (embeddings, elapsed_ms) = self.encode_image(&pre)?;
        let num_tokens = pre.grid_t * pre.merged_grid_h * pre.merged_grid_w;
        Ok(EncodedImage {
            embeddings,
            num_tokens,
            llm_hidden: self.config.llm_hidden_size,
            grid_t: pre.grid_t,
            grid_h: pre.merged_grid_h,
            grid_w: pre.merged_grid_w,
            elapsed_ms,
        })
    }

    /// End-to-end single-call encoded image bytes (PNG/BMP/PPM) -> preprocess -> V100 GPU Vision Encoder.
    #[allow(dead_code)]
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> VlmResult<EncodedImage> {
        let img = RgbImage::from_bytes(bytes)?;
        self.encode_rgb(&img)
    }

    /// End-to-end single-call image file path (PNG/BMP/PPM) -> preprocess -> V100 GPU Vision Encoder.
    #[allow(dead_code)]
    pub fn encode_image_file(&self, path: impl AsRef<Path>) -> VlmResult<EncodedImage> {
        let img = RgbImage::from_file(path)?;
        self.encode_rgb(&img)
    }

    fn launch_gemm(
        &self,
        a: u64,
        w: u64,
        bias: u64,
        res: u64,
        c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), RuntimeError> {
        let mut args = [
            ptr::from_ref(&a).cast_mut().cast::<c_void>(),
            ptr::from_ref(&w).cast_mut().cast(),
            ptr::from_ref(&bias).cast_mut().cast(),
            ptr::from_ref(&res).cast_mut().cast(),
            ptr::from_ref(&c).cast_mut().cast(),
            ptr::from_ref(&m).cast_mut().cast(),
            ptr::from_ref(&n).cast_mut().cast(),
            ptr::from_ref(&k).cast_mut().cast(),
        ];
        unsafe {
            self.gemm_bias.launch(
                [n.div_ceil(32), m, 1],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    fn launch_norm(
        &self,
        x: u64,
        gamma: u64,
        beta: u64,
        out: u64,
        rows: u32,
        hidden: u32,
    ) -> Result<(), RuntimeError> {
        let eps = self.config.norm_eps;
        match self.config.norm_kind {
            VisionNormKind::LayerNorm => {
                let mut args = [
                    ptr::from_ref(&x).cast_mut().cast::<c_void>(),
                    ptr::from_ref(&gamma).cast_mut().cast(),
                    ptr::from_ref(&beta).cast_mut().cast(),
                    ptr::from_ref(&out).cast_mut().cast(),
                    ptr::from_ref(&rows).cast_mut().cast(),
                    ptr::from_ref(&hidden).cast_mut().cast(),
                    ptr::from_ref(&eps).cast_mut().cast(),
                ];
                unsafe {
                    self.layernorm.launch(
                        [rows, 1, 1],
                        [32, 1, 1],
                        0,
                        self.stream.as_raw(),
                        &mut args,
                    )
                }
            }
            VisionNormKind::RmsNorm => {
                let mut args = [
                    ptr::from_ref(&x).cast_mut().cast::<c_void>(),
                    ptr::from_ref(&gamma).cast_mut().cast(),
                    ptr::from_ref(&out).cast_mut().cast(),
                    ptr::from_ref(&rows).cast_mut().cast(),
                    ptr::from_ref(&hidden).cast_mut().cast(),
                    ptr::from_ref(&eps).cast_mut().cast(),
                ];
                unsafe {
                    self.rmsnorm.launch(
                        [rows, 1, 1],
                        [NORM_THREADS, 1, 1],
                        0,
                        self.stream.as_raw(),
                        &mut args,
                    )
                }
            }
        }
    }

    fn launch_rope(
        &self,
        x: u64,
        cos: u64,
        sin: u64,
        out: u64,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        row_stride: u32,
    ) -> Result<(), RuntimeError> {
        let half = head_dim / 2;
        let mut args = [
            ptr::from_ref(&x).cast_mut().cast::<c_void>(),
            ptr::from_ref(&cos).cast_mut().cast(),
            ptr::from_ref(&sin).cast_mut().cast(),
            ptr::from_ref(&out).cast_mut().cast(),
            ptr::from_ref(&seq_len).cast_mut().cast(),
            ptr::from_ref(&num_heads).cast_mut().cast(),
            ptr::from_ref(&head_dim).cast_mut().cast(),
            ptr::from_ref(&row_stride).cast_mut().cast(),
        ];
        unsafe {
            self.rope.launch(
                [half.div_ceil(32), seq_len, num_heads],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    fn launch_bidir_attn(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        qkv_stride: u32,
    ) -> Result<(), RuntimeError> {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut args = [
            ptr::from_ref(&q).cast_mut().cast::<c_void>(),
            ptr::from_ref(&k).cast_mut().cast(),
            ptr::from_ref(&v).cast_mut().cast(),
            ptr::from_ref(&out).cast_mut().cast(),
            ptr::from_ref(&seq_len).cast_mut().cast(),
            ptr::from_ref(&num_heads).cast_mut().cast(),
            ptr::from_ref(&head_dim).cast_mut().cast(),
            ptr::from_ref(&qkv_stride).cast_mut().cast(),
            ptr::from_ref(&scale).cast_mut().cast(),
        ];
        unsafe {
            self.bidir_attn.launch(
                [seq_len, num_heads, 1],
                [32, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    fn launch_gelu(&self, x: u64, out: u64, n: u32) -> Result<(), RuntimeError> {
        let mut args = [
            ptr::from_ref(&x).cast_mut().cast::<c_void>(),
            ptr::from_ref(&out).cast_mut().cast(),
            ptr::from_ref(&n).cast_mut().cast(),
        ];
        unsafe {
            self.gelu.launch(
                [n.div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    fn launch_swiglu(&self, gate: u64, up: u64, out: u64, n: u32) -> Result<(), RuntimeError> {
        let mut args = [
            ptr::from_ref(&gate).cast_mut().cast::<c_void>(),
            ptr::from_ref(&up).cast_mut().cast(),
            ptr::from_ref(&out).cast_mut().cast(),
            ptr::from_ref(&n).cast_mut().cast(),
        ];
        unsafe {
            self.swiglu.launch(
                [n.div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    fn launch_vec_add(&self, a: u64, b: u64, out: u64, n: u32) -> Result<(), RuntimeError> {
        let mut args = [
            ptr::from_ref(&a).cast_mut().cast::<c_void>(),
            ptr::from_ref(&b).cast_mut().cast(),
            ptr::from_ref(&out).cast_mut().cast(),
            ptr::from_ref(&n).cast_mut().cast(),
        ];
        unsafe {
            self.vec_add.launch(
                [n.div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                self.stream.as_raw(),
                &mut args,
            )
        }
    }

    /// Execute full Vision Encoder + 2x2 Spatial Merger + Multimodal Projector on V100 GPU.
    /// Returns `(projected_embeddings [num_merged * llm_hidden], gpu_elapsed_ms)`.
    pub fn encode_image(&self, pre: &PreprocessedImage) -> VlmResult<(Vec<f32>, f64)> {
        if pre.patch_dim != self.config.patch_dim()
            || pre.spatial_merge_size != self.config.spatial_merge_size
        {
            return Err(VlmError::InvalidInput(
                "preprocessed image geometry does not match VisionEncoderConfig".into(),
            ));
        }
        let m = pre.num_patches;
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let heads = self.config.num_heads;
        let hd = self.config.head_dim();
        let pdim = self.config.patch_dim();
        let mdim = self.config.merged_dim();
        let lh = self.config.llm_hidden_size;
        let num_merged = pre.merged_grid_h * pre.merged_grid_w;

        let d_patches = upload_f32(&self.ctx, &pre.patches)?;
        let d_hidden = self.ctx.alloc(m * h * 4)?;
        let d_norm = self.ctx.alloc(m * h * 4)?;
        let d_qkv = self.ctx.alloc(m * 3 * h * 4)?;
        let d_attn = self.ctx.alloc(m * h * 4)?;
        let d_mlp1 = self.ctx.alloc(m * inter * 4)?;
        let d_mlp_up = self.ctx.alloc(m * inter * 4)?;
        let d_proj_mid = self.ctx.alloc(num_merged * mdim * 4)?;
        let d_out = self.ctx.alloc(num_merged * lh * 4)?;

        let rope_bufs = match self.config.pos_embed {
            VisionPosEmbedKind::VisionRope2D { rope_theta } => {
                let (c_tbl, s_tbl) = build_vision_rope_2d_cos_sin(
                    pre.grid_h,
                    pre.grid_w,
                    pre.spatial_merge_size,
                    hd,
                    rope_theta,
                );
                Some((upload_f32(&self.ctx, &c_tbl)?, upload_f32(&self.ctx, &s_tbl)?))
            }
            VisionPosEmbedKind::Learned2D => None,
        };
        self.ctx.synchronize()?;

        let opt_ptr = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0u64, DeviceBuffer::device_ptr);
        let timer = CudaTimer::start(&self.stream)?;

        // 1. Patch Embedding: [M, pdim] -> [M, H]
        self.launch_gemm(
            d_patches.device_ptr(),
            self.patch_w.device_ptr(),
            opt_ptr(&self.patch_b),
            0,
            d_hidden.device_ptr(),
            m as u32,
            h as u32,
            pdim as u32,
        )?;

        // 2. Optional additive 2D Learned Positional Embedding
        if let Some(pos) = &self.pos_embed {
            self.launch_vec_add(
                d_hidden.device_ptr(),
                pos.device_ptr(),
                d_hidden.device_ptr(),
                (m * h) as u32,
            )?;
        }

        // 3. Transformer Blocks
        for blk in &self.blocks {
            // Pre-Norm 1
            self.launch_norm(
                d_hidden.device_ptr(),
                blk.norm1_w.device_ptr(),
                opt_ptr(&blk.norm1_b),
                d_norm.device_ptr(),
                m as u32,
                h as u32,
            )?;

            // QKV Projection: [M, H] -> [M, 3*H]
            self.launch_gemm(
                d_norm.device_ptr(),
                blk.qkv_w.device_ptr(),
                opt_ptr(&blk.qkv_b),
                0,
                d_qkv.device_ptr(),
                m as u32,
                (3 * h) as u32,
                h as u32,
            )?;

            let q_ptr = d_qkv.device_ptr();
            let k_ptr = q_ptr + (h * 4) as u64;
            let v_ptr = q_ptr + (2 * h * 4) as u64;

            // Optional 2D Vision RoPE on Q and K in-place
            if let Some((d_cos, d_sin)) = &rope_bufs {
                self.launch_rope(
                    q_ptr,
                    d_cos.device_ptr(),
                    d_sin.device_ptr(),
                    q_ptr,
                    m as u32,
                    heads as u32,
                    hd as u32,
                    (3 * h) as u32,
                )?;
                self.launch_rope(
                    k_ptr,
                    d_cos.device_ptr(),
                    d_sin.device_ptr(),
                    k_ptr,
                    m as u32,
                    heads as u32,
                    hd as u32,
                    (3 * h) as u32,
                )?;
            }

            // Bidirectional Multi-Head Self-Attention
            self.launch_bidir_attn(
                q_ptr,
                k_ptr,
                v_ptr,
                d_attn.device_ptr(),
                m as u32,
                heads as u32,
                hd as u32,
                (3 * h) as u32,
            )?;

            // O_proj + Residual add: d_hidden = d_attn * W_o^T + b_o + d_hidden
            self.launch_gemm(
                d_attn.device_ptr(),
                blk.proj_w.device_ptr(),
                opt_ptr(&blk.proj_b),
                d_hidden.device_ptr(),
                d_hidden.device_ptr(),
                m as u32,
                h as u32,
                h as u32,
            )?;

            // Pre-Norm 2
            self.launch_norm(
                d_hidden.device_ptr(),
                blk.norm2_w.device_ptr(),
                opt_ptr(&blk.norm2_b),
                d_norm.device_ptr(),
                m as u32,
                h as u32,
            )?;

            // MLP (GELU or SwiGLU)
            self.launch_gemm(
                d_norm.device_ptr(),
                blk.mlp_fc1_w.device_ptr(),
                opt_ptr(&blk.mlp_fc1_b),
                0,
                d_mlp1.device_ptr(),
                m as u32,
                inter as u32,
                h as u32,
            )?;

            match self.config.mlp_kind {
                VisionMlpKind::Gelu => {
                    self.launch_gelu(d_mlp1.device_ptr(), d_mlp1.device_ptr(), (m * inter) as u32)?;
                }
                VisionMlpKind::SwiGlu => {
                    let up_w = blk.mlp_up_w.as_ref().ok_or_else(|| {
                        VlmError::InvalidInput("missing mlp_up_w for SwiGlu".into())
                    })?;
                    self.launch_gemm(
                        d_norm.device_ptr(),
                        up_w.device_ptr(),
                        opt_ptr(&blk.mlp_up_b),
                        0,
                        d_mlp_up.device_ptr(),
                        m as u32,
                        inter as u32,
                        h as u32,
                    )?;
                    self.launch_swiglu(
                        d_mlp1.device_ptr(),
                        d_mlp_up.device_ptr(),
                        d_mlp1.device_ptr(),
                        (m * inter) as u32,
                    )?;
                }
            }

            // Down proj + Residual add
            self.launch_gemm(
                d_mlp1.device_ptr(),
                blk.mlp_fc2_w.device_ptr(),
                opt_ptr(&blk.mlp_fc2_b),
                d_hidden.device_ptr(),
                d_hidden.device_ptr(),
                m as u32,
                h as u32,
                inter as u32,
            )?;
        }

        // 4. Post-Encoder Norm + Zero-Copy Spatial Patch Merger + 2-Layer Multimodal Projector
        // Since patches were extracted in `[merged_h, merged_w, merge, merge]` order,
        // `d_norm` `[m, h]` is already contiguous `[num_merged, h * merge^2]`.
        self.launch_norm(
            d_hidden.device_ptr(),
            self.post_norm_w.device_ptr(),
            opt_ptr(&self.post_norm_b),
            d_norm.device_ptr(),
            m as u32,
            h as u32,
        )?;

        self.launch_gemm(
            d_norm.device_ptr(),
            self.proj_fc1_w.device_ptr(),
            opt_ptr(&self.proj_fc1_b),
            0,
            d_proj_mid.device_ptr(),
            num_merged as u32,
            mdim as u32,
            mdim as u32,
        )?;
        self.launch_gelu(
            d_proj_mid.device_ptr(),
            d_proj_mid.device_ptr(),
            (num_merged * mdim) as u32,
        )?;
        self.launch_gemm(
            d_proj_mid.device_ptr(),
            self.proj_fc2_w.device_ptr(),
            opt_ptr(&self.proj_fc2_b),
            0,
            d_out.device_ptr(),
            num_merged as u32,
            lh as u32,
            mdim as u32,
        )?;

        let elapsed_ms = f64::from(timer.elapsed_ms()?);
        self.stream.synchronize()?;
        let mut out = vec![0f32; num_merged * lh];
        d_out.copy_to(&mut out)?;
        Ok((out, elapsed_ms))
    }

    /// Execute a quantized W4A16 QPN Tensor Core (HMMA.884) linear projection via
    /// `voltasass_kernels_gemm::run_w4a16_qpn_hmma_gemm` on V100 GPU.
    pub fn run_w4a16_hmma_projection(
        &self,
        activations_f32: &[f32],
        weight_f32: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> VlmResult<(Vec<f32>, f64)> {
        let vpack = quantize_q4s_qpn(weight_f32, n, k, 128)
            .map_err(|e| VlmError::InvalidInput(format!("Q4S QPN pack failed: {e}")))?;
        let a_f16: Vec<u16> = activations_f32.iter().map(|&x| f32_to_f16(x)).collect();
        let (out, us) = run_w4a16_qpn_hmma_gemm(&self.ctx, &self.stream, &vpack, &a_f16, m)?;
        Ok((out, us / 1000.0))
    }
}

// ============================================================================
// FP64 CPU Reference Oracle for Vision Encoder
// ============================================================================

fn cpu_gemm_f64(
    a: &[f64],
    w: &[f32],
    bias: Option<&[f32]>,
    res: Option<&[f64]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        for c in 0..n {
            let w_row = &w[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for t in 0..k {
                acc += a_row[t] * f64::from(w_row[t]);
            }
            if let Some(b) = bias {
                acc += f64::from(b[c]);
            }
            if let Some(rs) = res {
                acc += rs[r * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn cpu_norm_f64(
    x: &[f64],
    gamma: &[f32],
    beta: Option<&[f32]>,
    rows: usize,
    hidden: usize,
    eps: f64,
    kind: VisionNormKind,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * hidden];
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        match kind {
            VisionNormKind::LayerNorm => {
                let mean = row.iter().sum::<f64>() / hidden as f64;
                let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / hidden as f64;
                let inv_std = 1.0 / (var + eps).sqrt();
                for d in 0..hidden {
                    let mut v = (row[d] - mean) * inv_std * f64::from(gamma[d]);
                    if let Some(b) = beta {
                        v += f64::from(b[d]);
                    }
                    dst[d] = v;
                }
            }
            VisionNormKind::RmsNorm => {
                let ms = row.iter().map(|&v| v * v).sum::<f64>() / hidden as f64;
                let inv_rms = 1.0 / (ms + eps).sqrt();
                for d in 0..hidden {
                    dst[d] = row[d] * inv_rms * f64::from(gamma[d]);
                }
            }
        }
    }
    out
}

fn cpu_gelu_f64(x: f64) -> f64 {
    let c = (2.0f64 / std::f64::consts::PI).sqrt();
    let z = c * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + z.tanh())
}

fn cpu_silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Full FP64 CPU reference implementation of the Vision Encoder + Spatial Merger + Projector.
pub fn vision_encoder_reference_f64(
    weights: &VisionEncoderWeights,
    pre: &PreprocessedImage,
) -> Vec<f64> {
    let cfg = &weights.config;
    let m = pre.num_patches;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let heads = cfg.num_heads;
    let hd = cfg.head_dim();
    let pdim = cfg.patch_dim();
    let mdim = cfg.merged_dim();
    let lh = cfg.llm_hidden_size;
    let num_merged = pre.merged_grid_h * pre.merged_grid_w;

    let patches_f64: Vec<f64> = pre.patches.iter().map(|&v| f64::from(v)).collect();
    let mut hidden = cpu_gemm_f64(
        &patches_f64,
        &weights.patch_embed_weight,
        weights.patch_embed_bias.as_deref(),
        None,
        m,
        h,
        pdim,
    );

    if let Some(pos) = &weights.pos_embed {
        for (dst, &p) in hidden.iter_mut().zip(pos.iter()) {
            *dst += f64::from(p);
        }
    }

    let rope_tbl = match cfg.pos_embed {
        VisionPosEmbedKind::VisionRope2D { rope_theta } => Some(build_vision_rope_2d_cos_sin(
            pre.grid_h,
            pre.grid_w,
            pre.spatial_merge_size,
            hd,
            rope_theta,
        )),
        VisionPosEmbedKind::Learned2D => None,
    };

    for blk in &weights.blocks {
        let norm1 = cpu_norm_f64(
            &hidden,
            &blk.norm1_weight,
            blk.norm1_bias.as_deref(),
            m,
            h,
            f64::from(cfg.norm_eps),
            cfg.norm_kind,
        );
        let mut qkv = cpu_gemm_f64(
            &norm1,
            &blk.qkv_weight,
            blk.qkv_bias.as_deref(),
            None,
            m,
            3 * h,
            h,
        );

        if let Some((cos_t, sin_t)) = &rope_tbl {
            let half = hd / 2;
            for t in 0..m {
                for head in 0..heads {
                    for base_off in [0usize, h] {
                        let base = t * 3 * h + base_off + head * hd;
                        for i in 0..half {
                            let c = f64::from(cos_t[t * half + i]);
                            let s = f64::from(sin_t[t * half + i]);
                            let x0 = qkv[base + i];
                            let x1 = qkv[base + i + half];
                            qkv[base + i] = x0 * c - x1 * s;
                            qkv[base + i + half] = x0 * s + x1 * c;
                        }
                    }
                }
            }
        }

        // Bidirectional Multi-Head Self-Attention
        let scale = 1.0 / (hd as f64).sqrt();
        let mut attn = vec![0.0f64; m * h];
        for head in 0..heads {
            for tq in 0..m {
                let q_base = tq * 3 * h + head * hd;
                let mut scores = vec![0.0f64; m];
                let mut max_s = f64::NEG_INFINITY;
                for tk in 0..m {
                    let k_base = tk * 3 * h + h + head * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += qkv[q_base + d] * qkv[k_base + d];
                    }
                    let sc = dot * scale;
                    scores[tk] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let out_base = tq * h + head * hd;
                for tk in 0..m {
                    let w = scores[tk] / sum_e;
                    let v_base = tk * 3 * h + 2 * h + head * hd;
                    for d in 0..hd {
                        attn[out_base + d] += w * qkv[v_base + d];
                    }
                }
            }
        }

        hidden = cpu_gemm_f64(
            &attn,
            &blk.proj_weight,
            blk.proj_bias.as_deref(),
            Some(&hidden),
            m,
            h,
            h,
        );

        let norm2 = cpu_norm_f64(
            &hidden,
            &blk.norm2_weight,
            blk.norm2_bias.as_deref(),
            m,
            h,
            f64::from(cfg.norm_eps),
            cfg.norm_kind,
        );
        let mut mid = cpu_gemm_f64(
            &norm2,
            &blk.mlp_fc1_weight,
            blk.mlp_fc1_bias.as_deref(),
            None,
            m,
            inter,
            h,
        );
        match cfg.mlp_kind {
            VisionMlpKind::Gelu => {
                for v in &mut mid {
                    *v = cpu_gelu_f64(*v);
                }
            }
            VisionMlpKind::SwiGlu => {
                let up = cpu_gemm_f64(
                    &norm2,
                    blk.mlp_up_weight.as_deref().unwrap(),
                    blk.mlp_up_bias.as_deref(),
                    None,
                    m,
                    inter,
                    h,
                );
                for (g, u) in mid.iter_mut().zip(up.iter()) {
                    *g = cpu_silu_f64(*g) * *u;
                }
            }
        }
        hidden = cpu_gemm_f64(
            &mid,
            &blk.mlp_fc2_weight,
            blk.mlp_fc2_bias.as_deref(),
            Some(&hidden),
            m,
            h,
            inter,
        );
    }

    let post = cpu_norm_f64(
        &hidden,
        &weights.projector.post_norm_weight,
        weights.projector.post_norm_bias.as_deref(),
        m,
        h,
        f64::from(cfg.norm_eps),
        cfg.norm_kind,
    );
    let mut proj_mid = cpu_gemm_f64(
        &post,
        &weights.projector.fc1_weight,
        weights.projector.fc1_bias.as_deref(),
        None,
        num_merged,
        mdim,
        mdim,
    );
    for v in &mut proj_mid {
        *v = cpu_gelu_f64(*v);
    }
    cpu_gemm_f64(
        &proj_mid,
        &weights.projector.fc2_weight,
        weights.projector.fc2_bias.as_deref(),
        None,
        num_merged,
        lh,
        mdim,
    )
}

// ============================================================================
// 4. M-RoPE (3D Multimodal RoPE: [T, H, W] Position IDs + Section Split)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MRopeConfig {
    /// Section widths `[T, H, W]` summing to `head_dim / 2` (e.g. `[16, 24, 24]` for `head_dim = 128`).
    pub sections: [usize; 3],
    pub rope_theta: f64,
    pub head_dim: usize,
}

impl MRopeConfig {
    pub fn qwen2_vl_default() -> Self {
        Self {
            sections: [16, 24, 24],
            rope_theta: 1_000_000.0,
            head_dim: 128,
        }
    }
    pub fn validate(&self) -> VlmResult<()> {
        if !self.head_dim.is_multiple_of(2)
            || self.sections[0] + self.sections[1] + self.sections[2] != self.head_dim / 2
        {
            return Err(VlmError::InvalidInput(
                "M-RoPE sections must sum to head_dim / 2".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultimodalSegment {
    Text(usize),
    ImageGrid {
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    },
}

/// Generate `[T, H, W]` 3D position IDs for an interleaved text + image-grid sequence
/// (Qwen2-VL / Qwen2.5-VL M-RoPE convention).
pub fn build_mrope_position_ids(segments: &[MultimodalSegment]) -> Vec<[u32; 3]> {
    let mut out = Vec::new();
    let mut cursor = 0u32;
    for &seg in segments {
        match seg {
            MultimodalSegment::Text(n) => {
                for _ in 0..n {
                    out.push([cursor, cursor, cursor]);
                    cursor += 1;
                }
            }
            MultimodalSegment::ImageGrid {
                grid_t,
                grid_h,
                grid_w,
            } => {
                let base = cursor;
                for t in 0..grid_t {
                    for h in 0..grid_h {
                        for w in 0..grid_w {
                            out.push([base + t as u32, base + h as u32, base + w as u32]);
                        }
                    }
                }
                cursor = base + grid_t.max(grid_h).max(grid_w) as u32;
            }
        }
    }
    out
}

/// Precompute `[seq_len, head_dim/2]` `(cos, sin)` tables for 3D M-RoPE with section split.
pub fn build_mrope_cos_sin(
    positions: &[[u32; 3]],
    cfg: &MRopeConfig,
) -> VlmResult<(Vec<f32>, Vec<f32>)> {
    cfg.validate()?;
    let half = cfg.head_dim / 2;
    let [s0, s1, _s2] = cfg.sections;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64))
        .collect();
    let mut cos_out = Vec::with_capacity(positions.len() * half);
    let mut sin_out = Vec::with_capacity(positions.len() * half);
    for &[pt, ph, pw] in positions {
        for i in 0..half {
            let p = if i < s0 {
                f64::from(pt)
            } else if i < s0 + s1 {
                f64::from(ph)
            } else {
                f64::from(pw)
            };
            let angle = p * inv_freq[i];
            cos_out.push(angle.cos() as f32);
            sin_out.push(angle.sin() as f32);
        }
    }
    Ok((cos_out, sin_out))
}

/// Apply 3D M-RoPE on V100 GPU using the native SM70 `vlm_rope_f32` kernel.
pub fn apply_mrope_gpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    x: &[f32],
    positions: &[[u32; 3]],
    num_heads: usize,
    cfg: &MRopeConfig,
) -> VlmResult<Vec<f32>> {
    let seq_len = positions.len();
    let hd = cfg.head_dim;
    if x.len() != seq_len * num_heads * hd {
        return Err(VlmError::InvalidInput("M-RoPE input length mismatch".into()));
    }
    let (cos_tbl, sin_tbl) = build_mrope_cos_sin(positions, cfg)?;
    let (m, bytes) = build_vlm_rope_f32_cubin();
    let func = unsafe { ctx.load_trusted_cubin(&bytes) }?.get_function(&m.name)?;
    let d_x = upload_f32(ctx, x)?;
    let d_cos = upload_f32(ctx, &cos_tbl)?;
    let d_sin = upload_f32(ctx, &sin_tbl)?;
    let d_out = ctx.alloc(x.len() * 4)?;
    ctx.synchronize()?;

    let (xp, cp, sp, op) = (
        d_x.device_ptr(),
        d_cos.device_ptr(),
        d_sin.device_ptr(),
        d_out.device_ptr(),
    );
    let (seq32, nh32, hd32, stride32) = (
        seq_len as u32,
        num_heads as u32,
        hd as u32,
        (num_heads * hd) as u32,
    );
    let mut args = [
        ptr::from_ref(&xp).cast_mut().cast::<c_void>(),
        ptr::from_ref(&cp).cast_mut().cast(),
        ptr::from_ref(&sp).cast_mut().cast(),
        ptr::from_ref(&op).cast_mut().cast(),
        ptr::from_ref(&seq32).cast_mut().cast(),
        ptr::from_ref(&nh32).cast_mut().cast(),
        ptr::from_ref(&hd32).cast_mut().cast(),
        ptr::from_ref(&stride32).cast_mut().cast(),
    ];
    unsafe {
        func.launch(
            [(hd32 / 2).div_ceil(32), seq32, nh32],
            [32, 1, 1],
            0,
            stream.as_raw(),
            &mut args,
        )?;
    }
    stream.synchronize()?;
    let mut out = vec![0f32; x.len()];
    d_out.copy_to(&mut out)?;
    Ok(out)
}

/// FP64 CPU reference for 3D M-RoPE.
pub fn apply_mrope_cpu_f64(
    x: &[f32],
    positions: &[[u32; 3]],
    num_heads: usize,
    cfg: &MRopeConfig,
) -> VlmResult<Vec<f64>> {
    cfg.validate()?;
    let seq_len = positions.len();
    let hd = cfg.head_dim;
    let half = hd / 2;
    let [s0, s1, _] = cfg.sections;
    let mut out = vec![0.0f64; x.len()];
    for t in 0..seq_len {
        let [pt, ph, pw] = positions[t];
        for h in 0..num_heads {
            let base = (t * num_heads + h) * hd;
            for i in 0..half {
                let p = if i < s0 {
                    f64::from(pt)
                } else if i < s0 + s1 {
                    f64::from(ph)
                } else {
                    f64::from(pw)
                };
                let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / hd as f64);
                let (s, c) = (p * freq).sin_cos();
                let x0 = f64::from(x[base + i]);
                let x1 = f64::from(x[base + i + half]);
                out[base + i] = x0 * c - x1 * s;
                out[base + i + half] = x0 * s + x1 * c;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 5. `mmproj` GGUF Loader / Metadata Parser & Structured Fixture Writer
// ============================================================================

#[derive(Clone, Debug)]
pub struct MmprojMetadata {
    pub projector_type: String,
    pub has_vision_encoder: bool,
    pub embedding_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub feed_forward_length: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub projection_dim: usize,
    pub spatial_merge_size: usize,
    pub norm_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub vision_tensors: Vec<String>,
    pub projector_tensors: Vec<String>,
}

pub struct MmprojGguf {
    #[allow(dead_code)]
    path: PathBuf,
    gguf: Gguf,
    pub metadata: MmprojMetadata,
}

fn gguf_u32(map: &BTreeMap<String, Value>, key: &str) -> Option<usize> {
    match map.get(key) {
        Some(Value::U32(v)) => Some(*v as usize),
        Some(Value::I32(v)) if *v >= 0 => Some(*v as usize),
        Some(Value::U64(v)) => Some(*v as usize),
        _ => None,
    }
}

fn gguf_f32(map: &BTreeMap<String, Value>, key: &str) -> Option<f32> {
    match map.get(key) {
        Some(Value::F32(v)) => Some(*v),
        Some(Value::F64(v)) => Some(*v as f32),
        _ => None,
    }
}

fn gguf_f32_arr3(map: &BTreeMap<String, Value>, key: &str) -> Option<[f32; 3]> {
    if let Some(Value::Array { values, .. }) = map.get(key) {
        if values.len() == 3 {
            let mut out = [0.0f32; 3];
            for (dst, v) in out.iter_mut().zip(values.iter()) {
                *dst = match v {
                    Value::F32(x) => *x,
                    Value::F64(x) => *x as f32,
                    _ => return None,
                };
            }
            return Some(out);
        }
    }
    None
}

impl MmprojGguf {
    /// Open and parse an `mmproj*.gguf` file (`clip.vision.*`, `v.*`, `v.blk.*`, `mm.*`).
    pub fn open(path: impl AsRef<Path>) -> VlmResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let gguf = Gguf::open(&path_buf)?;
        let md = &gguf.metadata;

        let projector_type = match md.get("clip.projector_type") {
            Some(Value::String(s)) => s.clone(),
            _ => "mlp".to_owned(),
        };
        let has_vision_encoder = match md.get("clip.has_vision_encoder") {
            Some(Value::Bool(b)) => *b,
            _ => gguf.tensors.iter().any(|t| t.name.starts_with("v.")),
        };
        let embedding_length = gguf_u32(md, "clip.vision.embedding_length")
            .ok_or_else(|| VlmError::InvalidInput("missing clip.vision.embedding_length".into()))?;
        let block_count = gguf_u32(md, "clip.vision.block_count")
            .ok_or_else(|| VlmError::InvalidInput("missing clip.vision.block_count".into()))?;
        let head_count = gguf_u32(md, "clip.vision.attention.head_count")
            .ok_or_else(|| VlmError::InvalidInput("missing clip.vision.attention.head_count".into()))?;
        let feed_forward_length = gguf_u32(md, "clip.vision.feed_forward_length")
            .ok_or_else(|| VlmError::InvalidInput("missing clip.vision.feed_forward_length".into()))?;
        let image_size = gguf_u32(md, "clip.vision.image_size").unwrap_or(224);
        let patch_size = gguf_u32(md, "clip.vision.patch_size").unwrap_or(14);
        let projection_dim = gguf_u32(md, "clip.vision.projection_dim").unwrap_or(embedding_length);
        let spatial_merge_size = gguf_u32(md, "clip.vision.spatial_merge_size").unwrap_or(2);
        let norm_eps = gguf_f32(md, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let clip_def = ImageNormConfig::clip();
        let image_mean = gguf_f32_arr3(md, "clip.vision.image_mean").unwrap_or(clip_def.mean);
        let image_std = gguf_f32_arr3(md, "clip.vision.image_std").unwrap_or(clip_def.std);

        let mut vision_tensors = Vec::new();
        let mut projector_tensors = Vec::new();
        for t in &gguf.tensors {
            if t.name.starts_with("v.") {
                vision_tensors.push(t.name.clone());
            } else if t.name.starts_with("mm.") {
                projector_tensors.push(t.name.clone());
            }
        }

        Ok(Self {
            path: path_buf,
            gguf,
            metadata: MmprojMetadata {
                projector_type,
                has_vision_encoder,
                embedding_length,
                block_count,
                head_count,
                feed_forward_length,
                image_size,
                patch_size,
                projection_dim,
                spatial_merge_size,
                norm_eps,
                image_mean,
                image_std,
                vision_tensors,
                projector_tensors,
            },
        })
    }

    /// Infer vision encoder norm, MLP, and positional embedding variants from tensor inventory.
    #[allow(dead_code)]
    pub fn infer_architecture(&self) -> (VisionNormKind, VisionMlpKind, VisionPosEmbedKind) {
        let has_tensor = |name: &str| self.metadata.vision_tensors.iter().any(|t| t == name);
        let norm_kind = if has_tensor("v.blk.0.ln1.bias") || has_tensor("v.post_ln.bias") {
            VisionNormKind::LayerNorm
        } else {
            VisionNormKind::RmsNorm
        };
        let mlp_kind = if has_tensor("v.blk.0.ffn_gate.weight") {
            VisionMlpKind::SwiGlu
        } else {
            VisionMlpKind::Gelu
        };
        let pos_embed = if has_tensor("v.position_embd.weight") {
            VisionPosEmbedKind::Learned2D
        } else {
            VisionPosEmbedKind::VisionRope2D {
                rope_theta: 10_000.0,
            }
        };
        (norm_kind, mlp_kind, pos_embed)
    }

    /// Build a `PreprocessConfig` matching this `mmproj` GGUF's metadata.
    #[allow(dead_code)]
    pub fn preprocess_config(&self) -> PreprocessConfig {
        let md = &self.metadata;
        PreprocessConfig {
            target_width: md.image_size,
            target_height: md.image_size,
            patch_size: md.patch_size,
            spatial_merge_size: md.spatial_merge_size,
            norm: ImageNormConfig {
                mean: md.image_mean,
                std: md.image_std,
            },
        }
    }

    fn read_f32(&mut self, name: &str) -> VlmResult<Vec<f32>> {
        let info = self
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| VlmError::InvalidInput(format!("missing GGUF tensor: {name}")))?
            .clone();
        let raw = self.gguf.read_tensor(name)?;
        let count: usize = info.dims.iter().map(|&d| d as usize).product();
        let mut out = vec![0f32; count];
        dequantize_into(info.ggml_type, &raw, &mut out)?;
        Ok(out)
    }

    fn read_opt_f32(&mut self, name: &str) -> VlmResult<Option<Vec<f32>>> {
        if self.gguf.tensors.iter().any(|t| t.name == name) {
            Ok(Some(self.read_f32(name)?))
        } else {
            Ok(None)
        }
    }

    /// Decode all vision encoder & projector tensors into `VisionEncoderWeights`.
    pub fn load_weights(
        &mut self,
        norm_kind: VisionNormKind,
        mlp_kind: VisionMlpKind,
        pos_embed: VisionPosEmbedKind,
    ) -> VlmResult<VisionEncoderWeights> {
        let md = self.metadata.clone();
        let cfg = VisionEncoderConfig {
            patch_size: md.patch_size,
            spatial_merge_size: md.spatial_merge_size,
            hidden_size: md.embedding_length,
            intermediate_size: md.feed_forward_length,
            num_heads: md.head_count,
            num_layers: md.block_count,
            llm_hidden_size: md.projection_dim,
            norm_eps: md.norm_eps,
            norm_kind,
            mlp_kind,
            pos_embed,
        };
        cfg.validate()?;

        let patch_embed_weight = self.read_f32("v.patch_embd.weight")?;
        let patch_embed_bias = self.read_opt_f32("v.patch_embd.bias")?;
        let pos_embed_w = self.read_opt_f32("v.position_embd.weight")?;

        let mut blocks = Vec::with_capacity(md.block_count);
        for i in 0..md.block_count {
            let p = format!("v.blk.{i}");
            blocks.push(VisionBlockWeights {
                norm1_weight: self.read_f32(&format!("{p}.ln1.weight"))?,
                norm1_bias: self.read_opt_f32(&format!("{p}.ln1.bias"))?,
                qkv_weight: self.read_f32(&format!("{p}.attn_qkv.weight"))?,
                qkv_bias: self.read_opt_f32(&format!("{p}.attn_qkv.bias"))?,
                proj_weight: self.read_f32(&format!("{p}.attn_out.weight"))?,
                proj_bias: self.read_opt_f32(&format!("{p}.attn_out.bias"))?,
                norm2_weight: self.read_f32(&format!("{p}.ln2.weight"))?,
                norm2_bias: self.read_opt_f32(&format!("{p}.ln2.bias"))?,
                mlp_fc1_weight: self.read_f32(&format!("{p}.ffn_up.weight"))?,
                mlp_fc1_bias: self.read_opt_f32(&format!("{p}.ffn_up.bias"))?,
                mlp_up_weight: self.read_opt_f32(&format!("{p}.ffn_gate.weight"))?,
                mlp_up_bias: self.read_opt_f32(&format!("{p}.ffn_gate.bias"))?,
                mlp_fc2_weight: self.read_f32(&format!("{p}.ffn_down.weight"))?,
                mlp_fc2_bias: self.read_opt_f32(&format!("{p}.ffn_down.bias"))?,
            });
        }

        let projector = VisionProjectorWeights {
            post_norm_weight: self.read_f32("v.post_ln.weight")?,
            post_norm_bias: self.read_opt_f32("v.post_ln.bias")?,
            fc1_weight: self.read_f32("mm.0.weight")?,
            fc1_bias: self.read_opt_f32("mm.0.bias")?,
            fc2_weight: self.read_f32("mm.2.weight")?,
            fc2_bias: self.read_opt_f32("mm.2.bias")?,
        };

        Ok(VisionEncoderWeights {
            config: cfg,
            patch_embed_weight,
            patch_embed_bias,
            pos_embed: pos_embed_w,
            blocks,
            projector,
        })
    }
}

/// Write a valid GGUF v3 `mmproj` file from `VisionEncoderWeights` for offline end-to-end testing.
pub fn write_dummy_mmproj_gguf(
    path: impl AsRef<Path>,
    weights: &VisionEncoderWeights,
    image_size: usize,
) -> VlmResult<()> {
    let cfg = &weights.config;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pdim = cfg.patch_dim();
    let mdim = cfg.merged_dim();
    let lh = cfg.llm_hidden_size;

    let mut tensors: Vec<(String, Vec<u64>, &[f32])> = Vec::new();
    tensors.push((
        "v.patch_embd.weight".into(),
        vec![pdim as u64, h as u64],
        &weights.patch_embed_weight,
    ));
    if let Some(b) = &weights.patch_embed_bias {
        tensors.push(("v.patch_embd.bias".into(), vec![h as u64], b));
    }
    if let Some(pos) = &weights.pos_embed {
        let rows = pos.len() / h;
        tensors.push((
            "v.position_embd.weight".into(),
            vec![h as u64, rows as u64],
            pos,
        ));
    }
    for (i, blk) in weights.blocks.iter().enumerate() {
        let p = format!("v.blk.{i}");
        tensors.push((format!("{p}.ln1.weight"), vec![h as u64], &blk.norm1_weight));
        if let Some(b) = &blk.norm1_bias {
            tensors.push((format!("{p}.ln1.bias"), vec![h as u64], b));
        }
        tensors.push((
            format!("{p}.attn_qkv.weight"),
            vec![h as u64, (3 * h) as u64],
            &blk.qkv_weight,
        ));
        if let Some(b) = &blk.qkv_bias {
            tensors.push((format!("{p}.attn_qkv.bias"), vec![(3 * h) as u64], b));
        }
        tensors.push((
            format!("{p}.attn_out.weight"),
            vec![h as u64, h as u64],
            &blk.proj_weight,
        ));
        if let Some(b) = &blk.proj_bias {
            tensors.push((format!("{p}.attn_out.bias"), vec![h as u64], b));
        }
        tensors.push((format!("{p}.ln2.weight"), vec![h as u64], &blk.norm2_weight));
        if let Some(b) = &blk.norm2_bias {
            tensors.push((format!("{p}.ln2.bias"), vec![h as u64], b));
        }
        tensors.push((
            format!("{p}.ffn_up.weight"),
            vec![h as u64, inter as u64],
            &blk.mlp_fc1_weight,
        ));
        if let Some(b) = &blk.mlp_fc1_bias {
            tensors.push((format!("{p}.ffn_up.bias"), vec![inter as u64], b));
        }
        if let Some(up_w) = &blk.mlp_up_weight {
            tensors.push((format!("{p}.ffn_gate.weight"), vec![h as u64, inter as u64], up_w));
        }
        if let Some(up_b) = &blk.mlp_up_bias {
            tensors.push((format!("{p}.ffn_gate.bias"), vec![inter as u64], up_b));
        }
        tensors.push((
            format!("{p}.ffn_down.weight"),
            vec![inter as u64, h as u64],
            &blk.mlp_fc2_weight,
        ));
        if let Some(b) = &blk.mlp_fc2_bias {
            tensors.push((format!("{p}.ffn_down.bias"), vec![h as u64], b));
        }
    }
    tensors.push((
        "v.post_ln.weight".into(),
        vec![h as u64],
        &weights.projector.post_norm_weight,
    ));
    if let Some(b) = &weights.projector.post_norm_bias {
        tensors.push(("v.post_ln.bias".into(), vec![h as u64], b));
    }
    tensors.push((
        "mm.0.weight".into(),
        vec![mdim as u64, mdim as u64],
        &weights.projector.fc1_weight,
    ));
    if let Some(b) = &weights.projector.fc1_bias {
        tensors.push(("mm.0.bias".into(), vec![mdim as u64], b));
    }
    tensors.push((
        "mm.2.weight".into(),
        vec![mdim as u64, lh as u64],
        &weights.projector.fc2_weight,
    ));
    if let Some(b) = &weights.projector.fc2_bias {
        tensors.push(("mm.2.bias".into(), vec![lh as u64], b));
    }

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        write_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        write_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    };
    let kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        write_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    };
    let kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        write_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(buf, v);
    };
    let kv_f32_arr = |buf: &mut Vec<u8>, k: &str, vals: &[f32]| {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    };

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&13u64.to_le_bytes()); // metadata KV count

    let norm = ImageNormConfig::qwen_vl();
    kv_str(&mut hdr, "general.architecture", "clip");
    kv_str(&mut hdr, "clip.projector_type", "qwen2vl_merger");
    kv_bool(&mut hdr, "clip.has_vision_encoder", true);
    kv_u32(&mut hdr, "clip.vision.embedding_length", h as u32);
    kv_u32(&mut hdr, "clip.vision.block_count", cfg.num_layers as u32);
    kv_u32(&mut hdr, "clip.vision.attention.head_count", cfg.num_heads as u32);
    kv_u32(&mut hdr, "clip.vision.feed_forward_length", inter as u32);
    kv_u32(&mut hdr, "clip.vision.image_size", image_size as u32);
    kv_u32(&mut hdr, "clip.vision.patch_size", cfg.patch_size as u32);
    kv_u32(&mut hdr, "clip.vision.projection_dim", lh as u32);
    kv_u32(
        &mut hdr,
        "clip.vision.spatial_merge_size",
        cfg.spatial_merge_size as u32,
    );
    kv_f32(&mut hdr, "clip.vision.attention.layer_norm_epsilon", cfg.norm_eps);
    kv_f32_arr(&mut hdr, "clip.vision.image_mean", &norm.mean);

    // Tensor info directory (all F32, ggml_type = 0, 32-byte aligned)
    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, data) in &tensors {
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        hdr.extend_from_slice(&offset.to_le_bytes());
        offsets.push(offset);
        let byte_len = (data.len() * 4) as u64;
        offset = (offset + byte_len).next_multiple_of(32);
    }

    let aligned_hdr = hdr.len().next_multiple_of(32);
    hdr.resize(aligned_hdr, 0);

    let mut file = File::create(path)?;
    file.write_all(&hdr)?;
    let mut written = 0u64;
    for ((_, _, data), off) in tensors.iter().zip(offsets.iter()) {
        if *off > written {
            let pad = (*off - written) as usize;
            file.write_all(&vec![0u8; pad])?;
            written = *off;
        }
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in *data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        file.write_all(&raw)?;
        written += raw.len() as u64;
    }
    Ok(())
}

// ============================================================================
// 6. Visual Embedding Injection (<|vision_start|>, <|image_pad|>, <|vision_end|>)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSpecialTokens {
    pub vision_start_id: usize,
    pub image_pad_id: usize,
    pub vision_end_id: usize,
}

impl VisionSpecialTokens {
    /// Standard Qwen2-VL / Qwen2.5-VL special token IDs.
    pub fn qwen_vl_default() -> Self {
        Self {
            vision_start_id: 151652,
            image_pad_id: 151655,
            vision_end_id: 151653,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SplicedInputs {
    /// Contiguous `[seq_len, llm_hidden]` FP32 input embeddings with visual tokens spliced in.
    pub embeddings: Vec<f32>,
    pub seq_len: usize,
    pub llm_hidden: usize,
    /// Indices in `0..seq_len` where visual embeddings were injected.
    pub visual_positions: Vec<usize>,
    /// Multimodal segments for direct M-RoPE 3D position ID construction.
    pub segments: Vec<MultimodalSegment>,
}

/// Splice projected visual embeddings into the LLM input embedding sequence at every
/// `<|image_pad|>` token position, while looking up text/special token embeddings via
/// `text_embed_lookup`.
pub fn splice_visual_embeddings<F>(
    token_ids: &[usize],
    mut text_embed_lookup: F,
    visual_embeddings: &[f32],
    image_grids: &[(usize, usize, usize)], // (grid_t, merged_h, merged_w) per image
    llm_hidden: usize,
    special: VisionSpecialTokens,
) -> VlmResult<SplicedInputs>
where
    F: FnMut(usize) -> VlmResult<Vec<f32>>,
{
    let total_visual_expected: usize = image_grids.iter().map(|&(t, h, w)| t * h * w).sum();
    if visual_embeddings.len() != total_visual_expected * llm_hidden {
        return Err(VlmError::InvalidInput(format!(
            "visual_embeddings len {} != expected {} * {}",
            visual_embeddings.len(),
            total_visual_expected,
            llm_hidden
        )));
    }
    let pad_count = token_ids
        .iter()
        .filter(|&&id| id == special.image_pad_id)
        .count();
    if pad_count != total_visual_expected {
        return Err(VlmError::InvalidInput(format!(
            "token_ids contain {pad_count} <|image_pad|> tokens, expected {total_visual_expected}"
        )));
    }

    let mut embeddings = Vec::with_capacity(token_ids.len() * llm_hidden);
    let mut visual_positions = Vec::with_capacity(pad_count);
    let mut segments = Vec::new();
    let mut vis_cursor = 0usize;
    let mut img_idx = 0usize;
    let mut text_run = 0usize;
    let mut i = 0usize;

    while i < token_ids.len() {
        let tid = token_ids[i];
        if tid == special.image_pad_id {
            if text_run > 0 {
                segments.push(MultimodalSegment::Text(text_run));
                text_run = 0;
            }
            let (gt, gh, gw) = *image_grids
                .get(img_idx)
                .ok_or_else(|| VlmError::InvalidInput("more image spans than image_grids".into()))?;
            let span_len = gt * gh * gw;
            if i + span_len > token_ids.len()
                || !token_ids[i..i + span_len]
                    .iter()
                    .all(|&x| x == special.image_pad_id)
            {
                return Err(VlmError::InvalidInput(format!(
                    "image {img_idx} expected {span_len} contiguous <|image_pad|> tokens"
                )));
            }
            for _ in 0..span_len {
                let start = vis_cursor * llm_hidden;
                embeddings.extend_from_slice(&visual_embeddings[start..start + llm_hidden]);
                visual_positions.push(i);
                vis_cursor += 1;
                i += 1;
            }
            segments.push(MultimodalSegment::ImageGrid {
                grid_t: gt,
                grid_h: gh,
                grid_w: gw,
            });
            img_idx += 1;
        } else {
            let emb = text_embed_lookup(tid)?;
            if emb.len() != llm_hidden {
                return Err(VlmError::InvalidInput(format!(
                    "text embedding len {} != llm_hidden {llm_hidden}",
                    emb.len()
                )));
            }
            embeddings.extend_from_slice(&emb);
            text_run += 1;
            i += 1;
        }
    }
    if text_run > 0 {
        segments.push(MultimodalSegment::Text(text_run));
    }
    if img_idx != image_grids.len() {
        return Err(VlmError::InvalidInput(
            "unused image_grids remaining after splicing".into(),
        ));
    }

    Ok(SplicedInputs {
        embeddings,
        seq_len: token_ids.len(),
        llm_hidden,
        visual_positions,
        segments,
    })
}

/// Build a multimodal prompt token sequence by prepending
/// `<|vision_start|> <|image_pad|> * num_visual_tokens <|vision_end|>` to `text_tokens`
/// unless `text_tokens` already contains `<|image_pad|>` placeholders.
#[allow(dead_code)]
pub fn build_multimodal_prompt_tokens(
    text_tokens: &[usize],
    num_visual_tokens: usize,
    special: VisionSpecialTokens,
) -> VlmResult<Vec<usize>> {
    let existing = text_tokens
        .iter()
        .filter(|&&id| id == special.image_pad_id)
        .count();
    if existing > 0 {
        if existing != num_visual_tokens {
            return Err(VlmError::InvalidInput(format!(
                "prompt contains {existing} <|image_pad|> tokens, but image produced {num_visual_tokens}"
            )));
        }
        return Ok(text_tokens.to_vec());
    }
    let mut out = Vec::with_capacity(num_visual_tokens + text_tokens.len() + 2);
    out.push(special.vision_start_id);
    out.resize(out.len() + num_visual_tokens, special.image_pad_id);
    out.push(special.vision_end_id);
    out.extend_from_slice(text_tokens);
    Ok(out)
}
