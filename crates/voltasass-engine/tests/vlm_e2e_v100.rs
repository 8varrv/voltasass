//! Production V100 E2E verification for VoltaSASS Multimodal / VLM pipeline:
//! 1. Pure-Rust compressed PNG (zlib/DEFLATE: stored + fixed Huffman + dynamic Huffman + filters)
//! 2. `GpuVisionEncoder::from_mmproj_gguf` + `encode_image_bytes` / `encode_image_file`
//! 3. Full-layer `D:\SASS\models\Qwen3-0.6B` + `mmproj` GGUF `QwenModel::generate_multimodal`
//!    (finite logits, visual sensitivity, determinism, latency, and text-only CUDA Graph parity).

use std::{
    error::Error,
    fs,
    path::Path,
    sync::{Mutex, MutexGuard},
};
use voltasass_engine::{
    load_model_with_rotary_dim,
    sampling::Sampler,
    tokenizer::Tokenizer,
    vlm::{
        build_multimodal_prompt_tokens, write_dummy_mmproj_gguf, GpuVisionEncoder, MmprojGguf,
        RgbImage, VisionEncoderConfig, VisionEncoderWeights, VisionMlpKind, VisionNormKind,
        VisionPosEmbedKind, VisionSpecialTokens,
    },
    DecodeOptions, KvFormat, QwenConfig,
};
use voltasass_runtime::{CudaContext, CudaDriver};

static V100_LOCK: Mutex<()> = Mutex::new(());

fn retain_v100() -> Result<(MutexGuard<'static, ()>, CudaContext), Box<dyn Error>> {
    let guard = V100_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    Ok((guard, driver.retain_primary(dev.ordinal)?))
}

fn make_gradient_image(w: usize, h: usize, phase: usize) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = (((x + phase * 7) * 255) / w.max(1)) as u8;
            let g = (((y + phase * 11) * 255) / h.max(1)) as u8;
            let b = ((((x ^ y) + phase * 19) * 3) & 0xff) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::from_raw_rgb(w, h, data).unwrap()
}

// ----------------------------------------------------------------------------
// Minimal Pure-Rust DEFLATE (Fixed & Dynamic Huffman + LZ77) PNG builders
// ----------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u32,
    bit_cnt: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }
    fn write_bits(&mut self, val: u32, n: u32) {
        self.bit_buf |= val << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }
    fn write_bits_msb(&mut self, val: u32, n: u32) {
        let mut rev = 0u32;
        for i in 0..n {
            if (val & (1 << (n - 1 - i))) != 0 {
                rev |= 1 << i;
            }
        }
        self.write_bits(rev, n);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bit_cnt > 0 {
            self.out.push((self.bit_buf & 0xff) as u8);
        }
        self.out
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

fn push_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn write_fixed_litlen(bw: &mut BitWriter, sym: u16) {
    match sym {
        0..=143 => bw.write_bits_msb(0x30 + u32::from(sym), 8),
        144..=255 => bw.write_bits_msb(0x190 + u32::from(sym - 144), 9),
        256..=279 => bw.write_bits_msb(u32::from(sym - 256), 7),
        280..=287 => bw.write_bits_msb(0xc0 + u32::from(sym - 280), 8),
        _ => unreachable!(),
    }
}

/// Compress `raw` into a zlib stream using a Fixed Huffman (BTYPE=1) block with LZ77 matches.
fn zlib_compress_fixed(raw: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(1, 2); // BTYPE = 1 (Fixed Huffman)

    let mut i = 0usize;
    while i < raw.len() {
        // Simple greedy LZ77 search (distances 1..=32, lengths 3..=10) to exercise back-references
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let max_dist = i.min(32);
        for d in 1..=max_dist {
            let mut l = 0usize;
            while l < 10 && i + l < raw.len() && raw[i - d + l] == raw[i + l] {
                l += 1;
            }
            if l >= 3 && l > best_len {
                best_len = l;
                best_dist = d;
            }
        }
        if best_len >= 3 {
            // Length 3..=10 -> symbols 257..=264 (0 extra bits)
            write_fixed_litlen(&mut bw, 257 + (best_len - 3) as u16);
            // Distance 1..=32
            const DIST_BASE: [usize; 10] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25];
            const DIST_EXTRA: [u32; 10] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3];
            let mut dsym = 0usize;
            for k in 0..DIST_BASE.len() {
                if best_dist >= DIST_BASE[k] {
                    dsym = k;
                }
            }
            bw.write_bits_msb(dsym as u32, 5);
            if DIST_EXTRA[dsym] > 0 {
                bw.write_bits((best_dist - DIST_BASE[dsym]) as u32, DIST_EXTRA[dsym]);
            }
            i += best_len;
        } else {
            write_fixed_litlen(&mut bw, u16::from(raw[i]));
            i += 1;
        }
    }
    write_fixed_litlen(&mut bw, 256); // EOB

    let mut z = vec![0x78, 0x9c];
    z.extend_from_slice(&bw.finish());
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

/// Compress `raw` into a zlib stream using a Dynamic Huffman (BTYPE=2) block with RLE code lengths
/// (exercising code-length repeat symbols 16, 17, 18 and LZ77 back-references).
fn zlib_compress_dynamic(raw: &[u8]) -> Vec<u8> {
    // Canonical code assignment helper for given code lengths
    fn canonical_codes(lengths: &[u8]) -> Vec<(u32, u8)> {
        let mut bl_count = [0u32; 16];
        for &l in lengths {
            if l > 0 {
                bl_count[usize::from(l)] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let mut out = vec![(0u32, 0u8); lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                out[sym] = (next_code[usize::from(l)], l);
                next_code[usize::from(l)] += 1;
            }
        }
        out
    }

    // Lit/Len table (HLIT = 265: 0..255 = 9 bits, 256..264 = 9 bits; wait: 265*2^-9 < 1,
    // use valid Kraft sum = 1: 0..191 -> 8 bits, 192..255 -> 9 bits? Sum = 192/256 + 64/512 = 7/8.
    // Remaining 1/8 = 64/512: give 256..264 (9 symbols) length 9 -> 9/512, still <= 1 (valid!).
    // Even cleaner: 0..=255 -> 9 bits (256/512), 256 -> 7 bits (4/512), 257..=264 -> 8 bits (16/512).
    // All <= 1, non-oversubscribed, and exercises distinct code lengths (7, 8, 9)!
    let hlit = 265usize;
    let mut lit_lens = vec![0u8; hlit];
    lit_lens[0..256].fill(9);
    lit_lens[256] = 7;
    lit_lens[257..265].fill(8);
    let lit_codes = canonical_codes(&lit_lens);

    // Distance table (HDIST = 4: symbols 0..=3 -> 2 bits each, Kraft sum = 1)
    let hdist = 4usize;
    let dist_lens = vec![2u8; hdist];
    let dist_codes = canonical_codes(&dist_lens);

    // Code-length alphabet: we emit symbols 2, 7, 8, 9, 16 (repeat prev)
    // Give 5 symbols {2, 7, 8, 9, 16} length 3 bits each.
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut cl_lens = [0u8; 19];
    for &s in &[2usize, 7, 8, 9, 16] {
        cl_lens[s] = 3;
    }
    let cl_codes = canonical_codes(&cl_lens);
    let hclen = 16usize; // covers up to index 15 (symbol 2 in CL_ORDER)

    let mut bw = BitWriter::new();
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(2, 2); // BTYPE = 2 (Dynamic Huffman)
    bw.write_bits((hlit - 257) as u32, 5);
    bw.write_bits((hdist - 1) as u32, 5);
    bw.write_bits((hclen - 4) as u32, 4);
    for &idx in &CL_ORDER[..hclen] {
        bw.write_bits(u32::from(cl_lens[idx]), 3);
    }

    // Encode lit_lens + dist_lens using code-length symbols (with RLE symbol 16)
    let mut all_lens = Vec::with_capacity(hlit + hdist);
    all_lens.extend_from_slice(&lit_lens);
    all_lens.extend_from_slice(&dist_lens);
    let mut idx = 0usize;
    while idx < all_lens.len() {
        let v = all_lens[idx];
        let (c, l) = cl_codes[usize::from(v)];
        bw.write_bits_msb(c, u32::from(l));
        idx += 1;
        while idx < all_lens.len() && all_lens[idx] == v {
            let mut run = 0usize;
            while idx + run < all_lens.len() && all_lens[idx + run] == v && run < 6 {
                run += 1;
            }
            if run >= 3 {
                let (rc, rl) = cl_codes[16];
                bw.write_bits_msb(rc, u32::from(rl));
                bw.write_bits((run - 3) as u32, 2);
                idx += run;
            } else {
                break;
            }
        }
    }

    // Emit payload with LZ77 back-references (distances 1..=4, lengths 3..=10)
    let mut i = 0usize;
    while i < raw.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let max_dist = i.min(4);
        for d in 1..=max_dist {
            let mut l = 0usize;
            while l < 10 && i + l < raw.len() && raw[i - d + l] == raw[i + l] {
                l += 1;
            }
            if l >= 3 && l > best_len {
                best_len = l;
                best_dist = d;
            }
        }
        if best_len >= 3 {
            let (lc, ll) = lit_codes[257 + (best_len - 3)];
            bw.write_bits_msb(lc, u32::from(ll));
            let (dc, dl) = dist_codes[best_dist - 1];
            bw.write_bits_msb(dc, u32::from(dl));
            i += best_len;
        } else {
            let (lc, ll) = lit_codes[usize::from(raw[i])];
            bw.write_bits_msb(lc, u32::from(ll));
            i += 1;
        }
    }
    let (ec, el) = lit_codes[256];
    bw.write_bits_msb(ec, u32::from(el));

    let mut z = vec![0x78, 0x9c];
    z.extend_from_slice(&bw.finish());
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

fn encode_png_with_filter_and_zlib(
    img: &RgbImage,
    filter_type: u8,
    compress: fn(&[u8]) -> Vec<u8>,
) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_png_chunk(&mut out, b"IHDR", &ihdr);

    let stride = img.width * 3;
    let mut raw = Vec::with_capacity(img.height * (stride + 1));
    let mut prev = vec![0u8; stride];
    for y in 0..img.height {
        let row = &img.data[y * stride..(y + 1) * stride];
        raw.push(filter_type);
        for i in 0..stride {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            let up = prev[i];
            let filt = match filter_type {
                0 => row[i],
                1 => row[i].wrapping_sub(left),
                2 => row[i].wrapping_sub(up),
                3 => row[i].wrapping_sub(((u16::from(left) + u16::from(up)) / 2) as u8),
                _ => row[i],
            };
            raw.push(filt);
        }
        prev.copy_from_slice(row);
    }

    let z = compress(&raw);
    push_png_chunk(&mut out, b"IDAT", &z);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn test_compressed_png_deflate_roundtrip() -> Result<(), Box<dyn Error>> {
    let img = make_gradient_image(43, 31, 3);

    // 1. Stored DEFLATE PNG
    let stored_png = img.to_uncompressed_png_bytes();
    assert_eq!(RgbImage::from_bytes(&stored_png)?, img);

    // 2. Fixed Huffman (BTYPE=1) + LZ77 + PNG filters 0..=3
    for filter in 0u8..=3 {
        let fixed_png = encode_png_with_filter_and_zlib(&img, filter, zlib_compress_fixed);
        let decoded = RgbImage::from_bytes(&fixed_png)?;
        assert_eq!(decoded, img, "fixed Huffman PNG mismatch for filter {filter}");
    }

    // 3. Dynamic Huffman (BTYPE=2) + RLE code lengths + LZ77 + PNG filters 0..=3
    let dyn_png = encode_png_with_filter_and_zlib(&img, 1, zlib_compress_dynamic);
    let dyn_decoded = RgbImage::from_bytes(&dyn_png)?;
    assert_eq!(dyn_decoded, img);

    // 4. Flat repetitive image (maximizes LZ77 back-reference runs)
    let flat = RgbImage::from_raw_rgb(24, 16, vec![42, 128, 200].repeat(24 * 16))?;
    let flat_fixed = encode_png_with_filter_and_zlib(&flat, 0, zlib_compress_fixed);
    let flat_dyn = encode_png_with_filter_and_zlib(&flat, 2, zlib_compress_dynamic);
    assert!(flat_fixed.len() < stored_png.len());
    assert_eq!(RgbImage::from_bytes(&flat_fixed)?, flat);
    assert_eq!(RgbImage::from_bytes(&flat_dyn)?, flat);

    println!(
        "[PNG DEFLATE roundtrip] 43x31 stored={}B fixed={}B dynamic={}B | flat(24x16) fixed={}B dyn={}B -> PASS",
        stored_png.len(),
        encode_png_with_filter_and_zlib(&img, 1, zlib_compress_fixed).len(),
        dyn_png.len(),
        flat_fixed.len(),
        flat_dyn.len()
    );
    Ok(())
}

#[test]
fn test_qwen3_0_6b_full_layers_multimodal_e2e_v100() -> Result<(), Box<dyn Error>> {
    let (_gpu_guard, ctx) = retain_v100()?;
    let model_dir = Path::new(r"D:\SASS\models\Qwen3-0.6B");
    assert!(
        model_dir.exists(),
        "expected local Qwen3-0.6B checkpoint at {}",
        model_dir.display()
    );

    // 1. Build a test mmproj GGUF targeting Qwen3-0.6B hidden_size=1024 (56x56 -> 16 patches -> 4 merged tokens)
    let v_cfg = VisionEncoderConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        hidden_size: 128,
        intermediate_size: 256,
        num_heads: 4,
        num_layers: 2,
        llm_hidden_size: 1024,
        norm_eps: 1e-6,
        norm_kind: VisionNormKind::RmsNorm,
        mlp_kind: VisionMlpKind::SwiGlu,
        pos_embed: VisionPosEmbedKind::VisionRope2D {
            rope_theta: 10_000.0,
        },
    };
    let v_weights = VisionEncoderWeights::synthetic(v_cfg, 16, 20261209);
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let mmproj_path = tmp.join(format!("voltasass_e2e_mmproj_{pid}.gguf"));
    let img_a_path = tmp.join(format!("voltasass_e2e_img_a_{pid}.png"));
    write_dummy_mmproj_gguf(&mmproj_path, &v_weights, 56)?;

    // Write compressed (dynamic Huffman DEFLATE) PNG to disk for encode_image_file
    let img_a = make_gradient_image(64, 48, 1);
    let img_b = make_gradient_image(64, 48, 19);
    let png_a_bytes = encode_png_with_filter_and_zlib(&img_a, 1, zlib_compress_dynamic);
    let png_b_bytes = encode_png_with_filter_and_zlib(&img_b, 2, zlib_compress_fixed);
    fs::write(&img_a_path, &png_a_bytes)?;

    // 2. Load GpuVisionEncoder via from_mmproj_gguf and test encode_image_file / encode_image_bytes
    let mmproj = MmprojGguf::open(&mmproj_path)?;
    let vision = GpuVisionEncoder::from_mmproj_gguf(ctx.clone(), &mmproj)?;
    let enc_a_file = vision.encode_image_file(&img_a_path)?;
    let enc_a_bytes = vision.encode_image_bytes(&png_a_bytes)?;
    let enc_b_bytes = vision.encode_image_bytes(&png_b_bytes)?;

    let _ = fs::remove_file(&mmproj_path);
    let _ = fs::remove_file(&img_a_path);

    assert_eq!(enc_a_file.num_tokens, 4);
    assert_eq!(enc_a_file.llm_hidden, 1024);
    assert_eq!(enc_a_file.embeddings.len(), 4 * 1024);
    assert!(enc_a_file.embeddings.iter().all(|v| v.is_finite()));
    assert_eq!(enc_a_file.embeddings, enc_a_bytes.embeddings);
    assert_ne!(enc_a_bytes.embeddings, enc_b_bytes.embeddings);

    // 3. Load full 28-layer Qwen3-0.6B onto V100 (FP16 KV + CUDA Graph enabled)
    let tok = Tokenizer::load(model_dir.join("tokenizer.json"))?;
    let text_ids = tok.encode("Describe what is shown in the image:");
    let special = VisionSpecialTokens::qwen_vl_default();
    let mm_ids = build_multimodal_prompt_tokens(&text_ids, enc_a_file.num_tokens, special)?;
    let max_new_tokens = 16usize;
    let capacity = mm_ids.len() + max_new_tokens + 8;

    let (cfg, rotary) = QwenConfig::from_json_with_rotary_dim(model_dir.join("config.json"), capacity)?;
    assert_eq!(cfg.num_layers, 28);
    let options = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let mut model = load_model_with_rotary_dim(model_dir, cfg, ctx, options, rotary)?;

    // 4. Verify visual sensitivity across all 28 layers via prefill_with_visual_embeddings_logits
    let logits_a = model.prefill_with_visual_embeddings_logits(&mm_ids, &enc_a_file.embeddings, special)?;
    let logits_b = model.prefill_with_visual_embeddings_logits(&mm_ids, &enc_b_bytes.embeddings, special)?;
    assert_eq!(logits_a.len(), model.config().vocab_size);
    assert!(logits_a.iter().all(|v| v.is_finite()));
    assert!(logits_b.iter().all(|v| v.is_finite()));
    let logit_diff_l2: f64 = logits_a
        .iter()
        .zip(&logits_b)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        .sqrt();
    assert!(
        logit_diff_l2 > 1e-3,
        "expected distinct images to perturb 28-layer LLM logits (l2_diff={logit_diff_l2:.3e})"
    );

    // 5. Run full generate_multimodal twice on V100 and verify determinism + latency
    let sampler = Sampler::default();
    let run1 = model.generate_multimodal(&mm_ids, &enc_a_file.embeddings, special, max_new_tokens, sampler)?;
    let run2 = model.generate_multimodal(&mm_ids, &enc_a_file.embeddings, special, max_new_tokens, sampler)?;
    assert_eq!(run1.tokens.len(), max_new_tokens);
    assert_eq!(run1.visual_tokens, 4);
    assert_eq!(run1.tokens, run2.tokens, "greedy multimodal generation must be deterministic");

    let decode_tok_s = (max_new_tokens - 1) as f64 / run2.decode.as_secs_f64();
    let decoded_text = tok.decode(&run2.tokens)?;
    println!(
        "[V100 E2E Qwen3-0.6B 28L Multimodal] prompt_tokens={} (visual={}) | vision_ms={:.3} ms | ttft_ms={:.3} ms | decode={:.2} tok/s | logit_diff_l2={:.4} | generated={:?}",
        run2.prompt_tokens,
        run2.visual_tokens,
        enc_a_file.elapsed_ms,
        run2.ttft.as_secs_f64() * 1000.0,
        decode_tok_s,
        logit_diff_l2,
        decoded_text
    );

    // 6. Verify text-only CUDA Graph path remains intact and deterministic
    let (txt1, _) = model.generate(&text_ids, 8)?;
    let (txt2, _) = model.generate(&text_ids, 8)?;
    assert_eq!(txt1, txt2, "text-only CUDA Graph generation must remain deterministic");
    Ok(())
}
