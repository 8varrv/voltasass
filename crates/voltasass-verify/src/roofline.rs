//! Spec §3: decimal GB/s, 2 FLOPs per MAC. Rates are modelled ceilings
//! or design budgets, not measured performance.
pub fn compute_m_star(p_tflops: f64, b_gbs: f64, b_w: f64) -> f64 {
    assert!([p_tflops, b_gbs, b_w]
        .iter()
        .all(|x| x.is_finite() && *x > 0.));
    1000. * p_tflops * b_w / (2. * b_gbs)
}
#[derive(Debug, Clone, Copy)]
pub enum KvFormat {
    Fp16,
    Int8G64,
}
#[derive(Debug, Clone, Copy)]
pub struct DecodeBudget {
    pub body_weight_bytes: u64,
    pub lm_head_bytes: u64,
    pub norm_bytes: u64,
    pub embedding_row_bytes: u64,
    pub weight_read_bytes: u64,
    pub resident_weight_bytes: u64,
    pub kv_read_bytes: u64,
    pub kv_append_bytes: u64,
    pub bandwidth_900_tok_s: f64,
    pub bandwidth_720_tok_s: f64,
    pub target_tok_s: f64,
}
/// `seq_len` includes the new position; append is counted in addition to reading all S.
pub fn qwen3_8b_decode_budget(seq_len: u32, kv_format: KvFormat) -> DecodeBudget {
    assert!(seq_len > 0);
    let (layers, h, intermediate, hkv, d, vocab) = (36u64, 4096, 12288, 8, 128, 151936);
    let kv_width = hkv * d;
    let body = layers * (2 * h * h + 2 * h * kv_width + 3 * h * intermediate);
    let body_weight_bytes = body / 2 + body / 128 * 2;
    let lm_head_bytes = vocab * h * 2;
    let norm_bytes = (layers * (2 * h + 2 * d) + h) * 4;
    let embedding_row_bytes = h * 2;
    let weight_read_bytes = body_weight_bytes + lm_head_bytes + norm_bytes + embedding_row_bytes;
    let resident_weight_bytes =
        weight_read_bytes - embedding_row_bytes + vocab * embedding_row_bytes;
    let kv_elements = 2 * kv_width * layers;
    let kv_append_bytes = match kv_format {
        KvFormat::Fp16 => 2 * kv_elements,
        KvFormat::Int8G64 => kv_elements + 2 * (kv_elements / 64),
    };
    let kv_read_bytes = kv_append_bytes * u64::from(seq_len);
    let kv_total = kv_read_bytes + kv_append_bytes;
    let total = (weight_read_bytes + kv_total) as f64;
    DecodeBudget {
        body_weight_bytes,
        lm_head_bytes,
        norm_bytes,
        embedding_row_bytes,
        weight_read_bytes,
        resident_weight_bytes,
        kv_read_bytes,
        kv_append_bytes,
        bandwidth_900_tok_s: 900e9 / total,
        bandwidth_720_tok_s: 720e9 / total,
        target_tok_s: 1. / (weight_read_bytes as f64 / 720e9 + kv_total as f64 / 675e9 + 0.00050),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intersection_table() {
        for (bw, pcie, sxm2) in [
            (2., 124.44, 138.89),
            (1.03125, 64.17, 71.61),
            (0.5625, 35., 39.06),
            (0.515625, 32.08, 35.81),
        ] {
            assert!((compute_m_star(112., 900., bw) - pcie).abs() < 0.005);
            assert!((compute_m_star(125., 900., bw) - sxm2).abs() < 0.005);
        }
    }
    #[test]
    fn decode_tables() {
        use KvFormat::*;
        for (kv, s, b900, b720, target) in [
            (Fp16, 4096, 165.70, 132.56, 123.46),
            (Fp16, 32768, 93.17, 74.54, 69.62),
            (Fp16, 40960, 82.82, 66.25, 61.91),
            (Int8G64, 4096, 175.14, 140.11, 130.44),
            (Int8G64, 32768, 122.97, 98.38, 91.78),
            (Int8G64, 40960, 113.33, 90.66, 84.61),
        ] {
            let b = qwen3_8b_decode_budget(s, kv);
            assert_eq!(b.body_weight_bytes, 3_581_411_328);
            assert_eq!(b.weight_read_bytes, 4_827_312_128);
            assert_eq!(b.resident_weight_bytes, 6_071_963_648);
            assert!((b.bandwidth_900_tok_s - b900).abs() < 0.005);
            assert!((b.bandwidth_720_tok_s - b720).abs() < 0.005);
            assert!((b.target_tok_s - target).abs() < 0.005);
        }
    }
}
