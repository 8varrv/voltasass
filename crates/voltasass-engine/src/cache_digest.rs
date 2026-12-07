//! Cache files can be several GiB. Use the CPU SHA-256 instructions when
//! available; the portable workspace SHA-256 remains the fallback and oracle.
pub(crate) fn digest(bytes: &[u8]) -> String {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
        // SAFETY: both required target features were detected at runtime.
        return unsafe { accelerated(bytes) }
            .iter()
            .map(|x| format!("{x:08x}"))
            .collect();
    }
    voltasass_pack::sha256::sha256_hex(bytes)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3")]
unsafe fn accelerated(input: &[u8]) -> [u32; 8] {
    use std::arch::x86_64::*;
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let init: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut abef = _mm_set_epi32(
        init[0] as i32,
        init[1] as i32,
        init[4] as i32,
        init[5] as i32,
    );
    let mut cdgh = _mm_set_epi32(
        init[2] as i32,
        init[3] as i32,
        init[6] as i32,
        init[7] as i32,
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
#[test]
fn same_as_portable() {
    let data: Vec<u8> = (0..9200).map(|i| (i * 37 + 11) as u8).collect();
    for len in (0..260).chain([9000, 9151, 9152, 9160]) {
        assert_eq!(
            digest(&data[..len]),
            voltasass_pack::sha256::sha256_hex(&data[..len])
        );
    }
}
