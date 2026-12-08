//! v1 binary payload: physical QPN codes followed immediately by FP16 scales
//! in little-endian order. The JSON manifest is a separate sidecar.
use crate::fp16::{f16_to_f64, f64_to_f16};
use crate::qpn::{interleave_gate_up, lane_to_n, n_to_lane, PI};
use crate::sha256::{sha256_hex, Sha256};
use std::fmt::Write;

pub const QPN_LAYOUT: &str = "sm70.qpn.n32.k16";
pub const PAIRED_LAYOUT: &str = "sm70.qpn.n32.k16.paired_gate_up";
pub const QPN_K32_LAYOUT: &str = "sm70.qpn.n32.k32";
pub const PAIRED_K32_LAYOUT: &str = "sm70.qpn.n32.k32.paired_gate_up";
const ONE: u16 = 0x3c00;
pub type PackResult<T> = Result<T, &'static str>;

#[derive(Debug, Clone)]
pub struct VpackManifest {
    pub format_version: u32,
    pub source_model_revision: Option<String>,
    pub source_tensor_sha256: String,
    pub logical_shape: [usize; 2],
    pub physical_shape: [usize; 2],
    pub group_size: usize,
    pub layout_id: &'static str,
    pub layout_version: u32,
    pub code_bytes: usize,
    pub scale_bytes: usize,
    /// Subset of physical code + scale bytes in excess of tightly packed
    /// logical nibbles and one scale per non-empty row/group.
    pub padding_bytes: usize,
    pub packed_sha256: String,
    pub conversion: &'static str,
}
fn quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}
impl VpackManifest {
    fn is_k32(&self) -> bool {
        matches!(self.layout_id, QPN_K32_LAYOUT | PAIRED_K32_LAYOUT)
    }

    pub fn to_json(&self) -> String {
        let [n, k] = self.logical_shape;
        let [pn, pk] = self.physical_shape;
        let g = self.group_size;
        let code_pitch = if self.is_k32() {
            r#"{"lane": 16, "K32_group": 512}"#
        } else {
            r#"{"lane": 8, "K16_group": 256}"#
        };
        format!(
            r#"{{
  "format_version": {}, "source_model_revision": {}, "source_tensor_sha256": {},
  "logical_shape": [{n}, {k}], "physical_shape": [{pn}, {pk}],
  "code_pitch_bytes": {code_pitch},
  "scale_layout": "Ntile32.Kgroup{g}.lane32", "scale_pitch_bytes": {{"lane": 2, "Kgroup{g}": 64}},
  "scale_groups_per_N": {}, "tail_policy": "zero_code_and_predicated_store",
  "quant_kind": "Q4S", "group_axis": "K", "group_size": {g}, "scale_dtype": "FP16",
  "layout_id": {}, "layout_version": {}, "code_bytes": {}, "scale_bytes": {}, "padding_bytes": {},
  "packed_sha256": {}, "conversion": {}
}}"#,
            self.format_version,
            self.source_model_revision
                .as_deref()
                .map(quoted)
                .unwrap_or("null".into()),
            quoted(&self.source_tensor_sha256),
            pk / g,
            quoted(self.layout_id),
            self.layout_version,
            self.code_bytes,
            self.scale_bytes,
            self.padding_bytes,
            quoted(&self.packed_sha256),
            quoted(self.conversion)
        )
    }
}

fn physical(n: usize, k: usize, g: usize) -> PackResult<(usize, usize)> {
    if !matches!(g, 32 | 128) {
        return Err("expected K group size 32 or 128");
    }
    if n == 0 || k == 0 {
        return Err("empty weight shape");
    }
    let pn = n.checked_next_multiple_of(32).ok_or("shape overflow")?;
    let pk = k.checked_next_multiple_of(g).ok_or("shape overflow")?;
    pn.checked_mul(pk).ok_or("shape overflow")?;
    Ok((pn, pk))
}

#[derive(Debug, Clone)]
pub struct Vpack {
    manifest: VpackManifest,
    payload: Vec<u8>,
}
impl Vpack {
    /// Assemble a `Vpack` from a pre-built manifest and payload (e.g. parallel N32-slab packing).
    pub fn from_parts(manifest: VpackManifest, payload: Vec<u8>) -> PackResult<Self> {
        let [n, k] = manifest.logical_shape;
        if manifest.format_version != 1 || manifest.layout_version != 1 {
            return Err("unsupported Vpack version");
        }
        match manifest.layout_id {
            PAIRED_LAYOUT | PAIRED_K32_LAYOUT if n % 2 != 0 => return Err("expected paired rows"),
            QPN_LAYOUT | QPN_K32_LAYOUT | PAIRED_LAYOUT | PAIRED_K32_LAYOUT => {}
            _ => return Err("unsupported QPN layout"),
        }
        let (pn, pk) = physical(n, k, manifest.group_size)?;
        if manifest.physical_shape != [pn, pk] {
            return Err("physical shape mismatch");
        }
        let expected_code = pn * pk / 2;
        let expected_scale = pn * (pk / manifest.group_size) * 2;
        if manifest.code_bytes != expected_code || manifest.scale_bytes != expected_scale {
            return Err("manifest byte count mismatch");
        }
        if payload.len() != expected_code + expected_scale {
            return Err("payload length mismatch");
        }
        if !manifest.packed_sha256.eq_ignore_ascii_case(&sha256_hex(&payload)) {
            return Err("packed SHA-256 mismatch");
        }
        for pair in payload[expected_code..].chunks_exact(2) {
            if !(1..0x7c00).contains(&u16::from_le_bytes([pair[0], pair[1]])) {
                return Err("expected positive finite FP16 scale");
            }
        }
        Ok(Self { manifest, payload })
    }
    pub fn manifest(&self) -> &VpackManifest {
        &self.manifest
    }
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
    pub fn with_source_model_revision(mut self, revision: impl Into<String>) -> Self {
        self.manifest.source_model_revision = Some(revision.into());
        self
    }
    fn scale_bits(&self, row: usize, group: usize) -> u16 {
        let m = &self.manifest;
        let index = (row / 32 * (m.physical_shape[1] / m.group_size) + group) * 32 + n_to_lane(row);
        let i = m.code_bytes + 2 * index;
        u16::from_le_bytes([self.payload[i], self.payload[i + 1]])
    }
    fn code(&self, row: usize, col: usize) -> u8 {
        // Inverse of PI: within each octet, evens occupy slots 0..4.
        let slot = (col & 8) | ((col & 6) >> 1) | ((col & 1) << 2);
        let pk = self.manifest.physical_shape[1];
        let lane = n_to_lane(row);
        let offset = if self.manifest.is_k32() {
            let group = row / 32 * (pk / 32) + col / 32;
            (group * 32 + lane) * 16 + (col % 32 / 16) * 8
        } else {
            let group = row / 32 * (pk / 16) + col / 16;
            (group * 32 + lane) * 8
        };
        let byte = self.payload[offset + slot / 2];
        (byte >> (4 * (slot % 2))) & 15
    }
    /// Exact represented weight (no intermediate FP16 product rounding).
    pub fn weight_f64(&self, row: usize, col: usize) -> f64 {
        let m = &self.manifest;
        assert!(row < m.logical_shape[0] && col < m.logical_shape[1]);
        (f64::from(self.code(row, col)) - 8.) * f16_to_f64(self.scale_bits(row, col / m.group_size))
    }
}

/// Interleave two successive K16 groups into 16 contiguous bytes per lane.
/// Panics unless both physical dimensions are multiples of 32 and both code
/// slices contain exactly `pn * pk / 2` bytes.
pub fn repack_k16_codes_to_k32(src: &[u8], dst: &mut [u8], pn: usize, pk: usize) {
    assert!(pn % 32 == 0 && pk % 32 == 0);
    assert_eq!(pn.checked_mul(pk / 2), Some(src.len()));
    assert_eq!(dst.len(), src.len());
    for (source, target) in src.chunks_exact(512).zip(dst.chunks_exact_mut(512)) {
        let (low, high) = source.split_at(256);
        for (lane, out) in target.chunks_exact_mut(16).enumerate() {
            let start = lane * 8;
            out[..8].copy_from_slice(&low[start..start + 8]);
            out[8..].copy_from_slice(&high[start..start + 8]);
        }
    }
}

/// Convert a plain or paired K16 payload to K32 while preserving its scales.
pub fn repack_k16_to_k32(v: &Vpack) -> PackResult<Vpack> {
    let layout_id = match v.manifest.layout_id {
        QPN_LAYOUT => QPN_K32_LAYOUT,
        PAIRED_LAYOUT => PAIRED_K32_LAYOUT,
        _ => return Err("expected K16 QPN layout"),
    };
    let [pn, pk] = v.manifest.physical_shape;
    let (codes, scales) = v.payload.split_at(v.manifest.code_bytes);
    let mut payload = vec![0; v.payload.len()];
    let (out_codes, out_scales) = payload.split_at_mut(codes.len());
    repack_k16_codes_to_k32(codes, out_codes, pn, pk);
    out_scales.copy_from_slice(scales);
    let manifest = VpackManifest {
        layout_id,
        packed_sha256: sha256_hex(&payload),
        ..v.manifest.clone()
    };
    Ok(Vpack { manifest, payload })
}

/// Lossless repack of row-major codes (one u8 per nibble) and row-major
/// binary16 scale bits. Source hash is codes followed by little-endian scales.
pub fn pack_q4s_qpn(
    codes: &[u8],
    scales: &[u16],
    n: usize,
    k: usize,
    g: usize,
) -> PackResult<Vpack> {
    let mut source = Sha256::default();
    source.update(codes);
    for s in scales {
        source.update(&s.to_le_bytes());
    }
    pack(codes, scales, n, k, g, source.finish_hex(), "repack")
}
fn pack(
    codes: &[u8],
    scales: &[u16],
    n: usize,
    k: usize,
    g: usize,
    source: String,
    conversion: &'static str,
) -> PackResult<Vpack> {
    let (pn, pk) = physical(n, k, g)?;
    let groups = pk / g;
    if codes.len() != n * k || scales.len() != n * groups {
        return Err("weight buffer length mismatch");
    }
    if codes.iter().any(|&x| x > 15) {
        return Err("code outside INT4 nibble");
    }
    if scales.iter().any(|s| !(1..0x7c00).contains(s)) {
        return Err("expected positive finite FP16 scale");
    }
    let code_bytes = pn * pk / 2;
    let scale_bytes = pn * groups * 2;
    let mut payload = vec![0x88; code_bytes + scale_bytes];
    for t in 0..pn / 32 {
        for l in 0..32 {
            let row = lane_to_n(l, t);
            for group in 0..groups {
                let i = code_bytes + ((t * groups + group) * 32 + l) * 2;
                let s = if row < n {
                    scales[row * groups + group]
                } else {
                    ONE
                };
                payload[i..i + 2].copy_from_slice(&s.to_le_bytes());
            }
            if row >= n {
                continue;
            }
            let values = &codes[row * k..(row + 1) * k];
            for (group, chunk) in values.chunks(16).enumerate() {
                let i = ((t * (pk / 16) + group) * 32 + l) * 8;
                for j in 0..8 {
                    let lo = chunk.get(PI[2 * j]).copied().unwrap_or(8);
                    let hi = chunk.get(PI[2 * j + 1]).copied().unwrap_or(8);
                    payload[i + j] = lo | (hi << 4);
                }
            }
        }
    }
    let manifest = VpackManifest {
        format_version: 1,
        source_model_revision: None,
        source_tensor_sha256: source,
        logical_shape: [n, k],
        physical_shape: [pn, pk],
        group_size: g,
        layout_id: QPN_LAYOUT,
        layout_version: 1,
        code_bytes,
        scale_bytes,
        padding_bytes: payload.len() - (n * k).div_ceil(2) - 2 * scales.len(),
        packed_sha256: sha256_hex(&payload),
        conversion,
    };
    Ok(Vpack { manifest, payload })
}

fn group_scale(group: &[f32]) -> PackResult<u16> {
    let mut scale = 0f64;
    for &x in group {
        if !x.is_finite() {
            return Err("non-finite source weight");
        }
        let x = f64::from(x);
        scale = scale.max(if x < 0. { -x / 8. } else { x / 7. });
    }
    let s = if scale == 0. { ONE } else { f64_to_f16(scale) };
    if !(1..0x7c00).contains(&s) {
        return Err("scale outside positive finite FP16 range");
    }
    Ok(s)
}

#[inline]
fn quant_code(x: f32, scale: f64) -> u8 {
    ((f64::from(x) / scale).round_ties_even().clamp(-8., 7.) as i8 + 8) as u8
}

/// Write a G128 K16 code/scale stripe directly into resident-loader staging.
/// A second source interleaves gate and up rows before the physical lane permutation.
pub fn quantize_g128_planes(
    src: &[f32], up: Option<&[f32]>, k: usize, codes: &mut [u8], scales: &mut [u8],
) -> PackResult<()> {
    if k == 0 || src.len() % k != 0 || up.is_some_and(|u| u.len() != src.len()) {
        return Err("weight buffer length mismatch");
    }
    let sources = if up.is_some() { 2 } else { 1 };
    let rows = (src.len() / k).checked_mul(sources).ok_or("shape overflow")?;
    let (pn, pk) = physical(rows, k, 128)?;
    if codes.len() != pn * pk / 2 || scales.len() != codes.len() / 32 {
        return Err("invalid G128 output plane lengths");
    }
    for tile in 0..pn / 32 {
        for lane in 0..32 {
            let row = lane_to_n(lane, tile);
            let source = if sources == 2 && row % 2 == 1 { up.unwrap() } else { src };
            for g in 0..pk / 128 {
                let group = if row < rows {
                    let start = row / sources * k;
                    &source[start + g * 128..start + k.min((g + 1) * 128)]
                } else { &[] };
                let s = group_scale(group)?;
                let group_idx = tile * (pk / 128) + g;
                let off = (group_idx * 32 + lane) * 2;
                scales[off..off + 2].copy_from_slice(&s.to_le_bytes());
                let scale = f16_to_f64(s);
                let mut nibbles = [8; 128];
                for (out, &x) in nibbles.iter_mut().zip(group) {
                    *out = quant_code(x, scale);
                }
                for (j, chunk) in nibbles.chunks_exact(16).enumerate() {
                    let off = ((group_idx * 8 + j) * 32 + lane) * 8;
                    for (i, out) in codes[off..off + 8].iter_mut().enumerate() {
                        *out = chunk[PI[2*i]] | (chunk[PI[2*i+1]] << 4);
                    }
                }
            }
        }
    }
    Ok(())
}

/// v1 quantization: choose max(max_positive/7, -min_negative/8) in FP64,
/// round the scale to FP16 first, then round w/stored_scale to nearest even.
/// Reject unrepresentable scales. The source digest covers little-endian f32s.
pub fn quantize_q4s_qpn(w: &[f32], n: usize, k: usize, g: usize) -> PackResult<Vpack> {
    physical(n, k, g)?;
    if w.len() != n * k {
        return Err("weight buffer length mismatch");
    }
    let mut source = Sha256::default();
    let mut codes = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(n * k.div_ceil(g));
    for row in w.chunks_exact(k) {
        for group in row.chunks(g) {
            let s = group_scale(group)?;
            for x in group {
                source.update(&x.to_le_bytes());
            }
            scales.push(s);
            let scale = f16_to_f64(s);
            codes.extend(group.iter().map(|&x| quant_code(x, scale)));
        }
    }
    pack(
        &codes,
        &scales,
        n,
        k,
        g,
        source.finish_hex(),
        "quantize_f32",
    )
}
pub fn quantize_paired_gate_up(
    gate: &[f32],
    up: &[f32],
    n: usize,
    k: usize,
    g: usize,
) -> PackResult<Vpack> {
    let paired = n.checked_mul(2).ok_or("paired shape overflow")?;
    physical(paired, k, g)?;
    if gate.len() != n * k || up.len() != n * k {
        return Err("gate/up shape mismatch");
    }
    let mut packed = quantize_q4s_qpn(&interleave_gate_up(gate, up, k), paired, k, g)?;
    packed.manifest.layout_id = PAIRED_LAYOUT;
    Ok(packed)
}
pub fn unpack_q4s_qpn(v: &Vpack) -> (Vec<u8>, Vec<u16>) {
    let m = &v.manifest;
    let [n, k] = m.logical_shape;
    let mut codes = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n * k.div_ceil(m.group_size));
    for row in 0..n {
        codes.extend((0..k).map(|c| v.code(row, c)));
        scales.extend((0..k.div_ceil(m.group_size)).map(|g| v.scale_bits(row, g)));
    }
    (codes, scales)
}
pub fn dequantize_q4s_to_f64(v: &Vpack) -> Vec<f64> {
    let [n, k] = v.manifest.logical_shape;
    (0..n * k).map(|i| v.weight_f64(i / k, i % k)).collect()
}
pub fn dequantize_q4s_to_f32(v: &Vpack) -> Vec<f32> {
    let [n, k] = v.manifest.logical_shape;
    (0..n * k)
        .map(|i| v.weight_f64(i / k, i % k) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_k32(k16: &Vpack, expected_layout: &str) {
        let k32 = repack_k16_to_k32(k16).unwrap();
        let m = k32.manifest();
        assert_eq!(m.layout_id, expected_layout);
        assert_eq!(m.source_tensor_sha256, k16.manifest.source_tensor_sha256);
        assert_eq!(m.packed_sha256, sha256_hex(k32.payload()));
        assert!(m.to_json().contains(r#""lane": 16, "K32_group": 512"#));
        assert_eq!(k32.payload.len(), k16.payload.len());
        assert_eq!(k32.payload[m.code_bytes..], k16.payload[m.code_bytes..]);
        // Check the physical contract independently of the logical reader,
        // including the codes of padded rows and columns.
        let [pn, pk] = m.physical_shape;
        for tile in 0..pn / 32 {
            for group in 0..pk / 32 {
                for lane in 0..32 {
                    let dst = ((tile * (pk / 32) + group) * 32 + lane) * 16;
                    for half in 0..2 {
                        let src = ((tile * (pk / 16) + 2 * group + half) * 32 + lane) * 8;
                        let start = dst + 8 * half;
                        assert_eq!(k32.payload[start..start + 8], k16.payload[src..src + 8]);
                    }
                }
            }
        }
        assert_eq!(unpack_q4s_qpn(&k32), unpack_q4s_qpn(k16));
        let [n, k] = m.logical_shape;
        for row in 0..n {
            for col in 0..k {
                assert_eq!(
                    k32.weight_f64(row, col).to_bits(),
                    k16.weight_f64(row, col).to_bits(),
                    "weight at ({row}, {col})"
                );
            }
        }
        assert!(repack_k16_to_k32(&k32).is_err());
    }

    #[test]
    fn k32_lossless_across_shapes() {
        for (n, k, g) in [(33usize, 129usize, 128), (128, 256, 32), (5120, 17408, 128)] {
            let k16 = {
                let codes: Vec<_> = (0..n * k)
                    .map(|i| ((i ^ (i >> 4) ^ (i >> 9) ^ (i / k)) & 15) as u8)
                    .collect();
                let scales: Vec<_> = (0..n * k.div_ceil(g))
                    .map(|i| ONE + (i % 997) as u16)
                    .collect();
                pack_q4s_qpn(&codes, &scales, n, k, g).unwrap()
            };
            check_k32(&k16, QPN_K32_LAYOUT);
        }
    }

    #[test]
    fn k32_lossless_paired_gate_up() {
        for n in [32, 64] {
            let gate: Vec<_> = (0..n * 128).map(|i| (i % 37) as f32 - 15.).collect();
            let up: Vec<_> = (0..n * 128).map(|i| 11. - (i % 43) as f32).collect();
            let k16 = quantize_paired_gate_up(&gate, &up, n, 128, 128).unwrap();
            check_k32(&k16, PAIRED_K32_LAYOUT);
        }
    }

    #[test]
    fn bit_exact_repack_across_shapes() {
        for (n, k, g) in [
            (6144usize, 4096usize, 128usize),
            (33, 129, 128),
            (128, 256, 32),
        ] {
            let codes: Vec<_> = (0..n * k)
                .map(|i| ((i / k * 3 + i % k + i / 16) % 16) as u8)
                .collect();
            let scales: Vec<_> = (0..n * k.div_ceil(g))
                .map(|i| ONE + (i % 997) as u16)
                .collect();
            let v = pack_q4s_qpn(&codes, &scales, n, k, g).unwrap();
            if n == 6144 {
                assert_eq!(
                    (
                        v.manifest.code_bytes,
                        v.manifest.scale_bytes,
                        v.manifest.padding_bytes
                    ),
                    (12_582_912, 393_216, 0)
                );
            }
            let (c, s) = unpack_q4s_qpn(&v);
            assert_eq!(c, codes);
            assert_eq!(s, scales);
            let [pn, pk] = v.manifest.physical_shape;
            for r in 0..pn {
                for col in (if r < n { k } else { 0 })..pk {
                    assert_eq!(v.code(r, col), 8);
                }
                if r >= n {
                    assert_eq!(v.scale_bits(r, 0), ONE);
                }
            }
            assert_eq!(
                &v.payload()[0..8],
                &[0x20, 0x64, 0x31, 0x75, 0xa8, 0xec, 0xb9, 0xfd]
            );
        }
    }
    #[test]
    fn quantize_stored_scale_rounding_and_zero_group() {
        let mut w = vec![0.; 65];
        w[..7].copy_from_slice(&[-8., 7., 1.5, 2.5, -2.5, -3.5, 0.]);
        w[64] = 14.;
        let v = quantize_q4s_qpn(&w, 1, 65, 32)
            .unwrap()
            .with_source_model_revision("local\"\\\n");
        let (c, s) = unpack_q4s_qpn(&v);
        assert_eq!(&c[..7], &[0, 15, 10, 10, 6, 4, 8]);
        assert!(c[32..64].iter().all(|&x| x == 8));
        assert_eq!(s, [ONE, ONE, 0x4000]);
        assert_eq!(dequantize_q4s_to_f64(&v)[64], 14.);
        assert_eq!(dequantize_q4s_to_f32(&v)[5], -4.);
        assert!(v.manifest.to_json().contains(r#""local\"\\\u000a""#));
    }
    #[test]
    fn paired_artifact_uses_distinct_layout() {
        let v = quantize_paired_gate_up(&[7., 14.], &[-8., -16.], 2, 1, 128).unwrap();
        assert_eq!(v.manifest.layout_id, PAIRED_LAYOUT);
        assert_eq!(dequantize_q4s_to_f64(&v), [7., -8., 14., -16.]);
    }
    #[test]
    fn from_parts_validates_manifest_and_payload() {
        let v = quantize_q4s_qpn(&[1.0], 1, 1, 32).unwrap();
        let m = v.manifest();
        for invalid in [
            VpackManifest { format_version: 2, ..m.clone() },
            VpackManifest { layout_version: 0, ..m.clone() },
            VpackManifest { layout_id: "unknown", ..m.clone() },
            VpackManifest { layout_id: PAIRED_LAYOUT, ..m.clone() },
            VpackManifest { layout_id: PAIRED_K32_LAYOUT, ..m.clone() },
        ] {
            assert!(Vpack::from_parts(invalid, v.payload.clone()).is_err());
        }
        assert!(Vpack::from_parts(m.clone(), v.payload.clone()).is_ok());
        let mut corrupt = v.payload.clone();
        corrupt[0] ^= 1;
        assert!(Vpack::from_parts(m.clone(), corrupt).is_err());
        for bits in [0u16, 0x8000, 0xbc00, 0x7c00, 0x7e00] {
            let mut bytes = v.payload.clone();
            bytes[m.code_bytes..][..2].copy_from_slice(&bits.to_le_bytes());
            let manifest = VpackManifest { packed_sha256: sha256_hex(&bytes), ..m.clone() };
            assert!(Vpack::from_parts(manifest, bytes).is_err());
        }
    }

    #[test]
    fn invalid_shape_code_scale_and_weight_rejected() {
        for x in [f32::NAN, f32::INFINITY, f32::MAX, f32::MIN_POSITIVE] {
            assert!(quantize_q4s_qpn(&[x], 1, 1, 32).is_err());
        }
        assert!(pack_q4s_qpn(&[16], &[ONE], 1, 1, 32).is_err());
        assert!(pack_q4s_qpn(&[0], &[0], 1, 1, 32).is_err());
        assert!(pack_q4s_qpn(&[], &[], usize::MAX, 16, 32).is_err());
        assert!(quantize_q4s_qpn(&[], 1, 1, 16).is_err());
    }
}
