//! SHA-256 (FIPS 180-4) with streaming updates and optional x86_64 SHA-NI acceleration.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

fn compress_portable(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, bytes) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes(bytes.try_into().unwrap());
    }
    for i in 16..64 {
        let (x, y) = (w[i - 15], w[i - 2]);
        w[i] = w[i - 16]
            .wrapping_add(x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3))
            .wrapping_add(w[i - 7])
            .wrapping_add(y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10));
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut z] = *h;
    for i in 0..64 {
        let t1 = z
            .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
            .wrapping_add((e & f) ^ (!e & g))
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
            .wrapping_add((a & b) ^ (a & c) ^ (b & c));
        [a, b, c, d, e, f, g, z] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
    }
    for (v, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, z]) {
        *v = v.wrapping_add(delta);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3")]
unsafe fn accelerated_words(input: &[u8]) -> [u32; 8] {
    use std::arch::x86_64::*;

    let mut abef = _mm_set_epi32(
        INIT[0] as i32,
        INIT[1] as i32,
        INIT[4] as i32,
        INIT[5] as i32,
    );
    let mut cdgh = _mm_set_epi32(
        INIT[2] as i32,
        INIT[3] as i32,
        INIT[6] as i32,
        INIT[7] as i32,
    );
    let chunks = input.chunks_exact(64);
    let rem = chunks.remainder();
    let mut pad = [0u8; 128];
    let end = if rem.len() < 56 { 64 } else { 128 };
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;
    pad[end - 8..end].copy_from_slice(&(input.len() as u64 * 8).to_be_bytes());
    let swap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for block in chunks.chain(pad[..end].chunks_exact(64)) {
        let (saved_a, saved_c) = (abef, cdgh);
        let mut w = [_mm_setzero_si128(); 4];
        for (slot, part) in w.iter_mut().zip(block.chunks_exact(16)) {
            *slot = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(part.as_ptr().cast()) }, swap);
        }
        for group in 0..16 {
            let j = group % 4;
            if group >= 4 {
                let x = _mm_sha256msg1_epu32(w[j], w[(j + 1) % 4]);
                let y = _mm_alignr_epi8::<4>(w[(j + 3) % 4], w[(j + 2) % 4]);
                w[j] = _mm_sha256msg2_epu32(_mm_add_epi32(x, y), w[(j + 3) % 4]);
            }
            let msg = _mm_add_epi32(w[j], unsafe {
                _mm_loadu_si128(K[group * 4..].as_ptr().cast())
            });
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0e>(msg));
        }
        abef = _mm_add_epi32(abef, saved_a);
        cdgh = _mm_add_epi32(cdgh, saved_c);
    }
    let a: [u32; 4] = unsafe { std::mem::transmute(abef) };
    let c: [u32; 4] = unsafe { std::mem::transmute(cdgh) };
    [a[3], a[2], c[3], c[2], a[1], a[0], c[1], c[0]]
}

fn words_to_bytes(words: [u32; 8]) -> [u8; 32] {
    let mut digest = [0u8; 32];
    for (out, word) in digest.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_be_bytes());
    }
    digest
}

fn words_to_hex(words: [u32; 8]) -> String {
    words.iter().map(|v| format!("{v:08x}")).collect()
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: INIT,
            buf: [0; 64],
            len: 0,
        }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        let used = self.len as usize % 64;
        self.len = self
            .len
            .checked_add(input.len() as u64)
            .expect("message length overflow");
        if used > 0 {
            let n = (64 - used).min(input.len());
            self.buf[used..used + n].copy_from_slice(&input[..n]);
            if used + n < 64 {
                return;
            }
            compress_portable(&mut self.h, &self.buf);
            input = &input[n..];
        }
        let mut chunks = input.chunks_exact(64);
        for chunk in &mut chunks {
            compress_portable(&mut self.h, chunk);
        }
        self.buf[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    }

    fn finish_words(mut self) -> [u32; 8] {
        let used = self.len as usize % 64;
        self.buf[used..].fill(0);
        self.buf[used] = 128;
        if used >= 56 {
            compress_portable(&mut self.h, &self.buf);
            self.buf.fill(0);
        }
        self.buf[56..].copy_from_slice(
            &self
                .len
                .checked_mul(8)
                .expect("SHA-256 length overflow")
                .to_be_bytes(),
        );
        compress_portable(&mut self.h, &self.buf);
        self.h
    }

    pub fn finish(self) -> [u8; 32] {
        words_to_bytes(self.finish_words())
    }

    pub fn finish_hex(self) -> String {
        words_to_hex(self.finish_words())
    }
}

fn sha256_words(bytes: &[u8]) -> [u32; 8] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
        // SAFETY: both required target features were detected at runtime.
        return unsafe { accelerated_words(bytes) };
    }
    let mut s = Sha256::new();
    s.update(bytes);
    s.finish_words()
}

/// Compute raw 32-byte SHA-256 digest (uses x86_64 SHA-NI when available).
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    words_to_bytes(sha256_words(bytes))
}

/// Compute lowercase 64-char hex SHA-256 digest (uses x86_64 SHA-NI when available).
pub fn sha256_hex(bytes: &[u8]) -> String {
    words_to_hex(sha256_words(bytes))
}

/// Compute raw 32-byte SHA-256 digest over multiple slices without copying.
pub fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut s = Sha256::default();
        for b in b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq" {
            s.update(&[*b]);
        }
        assert_eq!(
            s.finish_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn accelerated_matches_portable() {
        let data: Vec<u8> = (0..9200).map(|i| (i * 37 + 11) as u8).collect();
        for len in (0..260).chain([9000, 9151, 9152, 9160]) {
            let mut s = Sha256::new();
            s.update(&data[..len]);
            assert_eq!(sha256(&data[..len]), s.finish());
        }
    }
}
