//! Spec §6: code, scale and accumulator coordinates for a Volta warp.
pub const PI: [usize; 16] = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15];

pub fn lane_to_n(lane: usize, tile: usize) -> usize {
    assert!(lane < 32);
    32 * tile + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4)
}
pub(crate) fn n_to_lane(n: usize) -> usize {
    (n & 3) | ((n & 4) << 2) | ((n & 24) >> 1)
}
pub fn fragment_coord(lane: usize, i: usize) -> (usize, usize) {
    assert!(lane < 32 && i < 8);
    (
        (i & 2) | ((lane & 16) >> 2) | (lane & 1),
        8 * ((lane >> 2) & 3) + ((i & 5) | (lane & 2)),
    )
}
pub fn verify_fragment_bijection() -> bool {
    let mut seen = [[false; 32]; 8];
    for l in 0..32 {
        for i in 0..8 {
            let (r, c) = fragment_coord(l, i);
            if r >= 8 || c >= 32 || seen[r][c] {
                return false;
            }
            seen[r][c] = true;
        }
    }
    seen.iter().flatten().all(|&v| v)
}
/// Interleave entire K-wide rows, not individual elements.
pub fn interleave_gate_up<T: Copy>(gate: &[T], up: &[T], k: usize) -> Vec<T> {
    assert!(k > 0 && gate.len().is_multiple_of(k) && gate.len() == up.len());
    let mut out = Vec::with_capacity(gate.len().checked_mul(2).expect("paired shape overflow"));
    for (g, u) in gate.chunks_exact(k).zip(up.chunks_exact(k)) {
        out.extend_from_slice(g);
        out.extend_from_slice(u);
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lanes_fragments_and_pairs() {
        assert!(verify_fragment_bijection());
        for l in 0..32 {
            assert_eq!(n_to_lane(lane_to_n(l, 3)), l);
            for i in (0..8).step_by(2) {
                let (r, c) = fragment_coord(l, i);
                assert_eq!(c % 2, 0);
                assert_eq!(fragment_coord(l, i + 1), (r, c + 1));
            }
        }
        assert_eq!(
            interleave_gate_up(&[1, 2, 3, 4], &[5, 6, 7, 8], 2),
            [1, 2, 5, 6, 3, 4, 7, 8]
        );
    }
}
