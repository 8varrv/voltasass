//! Qwen4 PLE row indices. Integer operations preserve checkpoint hash bits.
const STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

fn splitmix64(input: u64) -> u64 {
    let mut x = input.wrapping_add(STRIDE);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Derive three odd multipliers. layer_index counts PLE layers starting at zero.
pub fn ple_multipliers(seed: u64, layer_index: u64, vocab: u32) -> [u64; 3] {
    assert!(vocab > 0);
    let half = i64::MAX as u64 / u64::from(vocab) / 2;
    let base = seed.wrapping_add(layer_index.wrapping_mul(10007));
    std::array::from_fn(|i| {
        let input = base.wrapping_add(STRIDE.wrapping_mul(i as u64 + 1));
        2 * (splitmix64(input) % half) + 1
    })
}

pub struct PleLayout {
    pub multipliers: [u64; 3],
    pub sizes: [u64; 16],
    pub offsets: [u64; 16],
    pub eos: u32,
}

impl Default for PleLayout {
    fn default() -> Self {
        let sizes = [
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        let mut end = 0;
        let offsets = sizes.map(|size| {
            let start = end;
            end += size;
            start
        });
        Self {
            multipliers: ple_multipliers(1234, 0, 248320),
            sizes,
            offsets,
            eos: 248044,
        }
    }
}

/// Stateless lookup. Supply the immediately preceding token and its predecessor.
/// Missing history and masked tokens have EOS semantics.
impl PleLayout {
    pub fn rows(
        &self,
        current: Option<u32>,
        previous: Option<u32>,
        older: Option<u32>,
    ) -> [u64; 16] {
        let previous = previous.unwrap_or(self.eos);
        let older = if previous == self.eos {
            self.eos
        } else {
            older.unwrap_or(self.eos)
        };
        let mixed = |token, slot: usize| u64::from(token).wrapping_mul(self.multipliers[slot]);
        let bi = mixed(current.unwrap_or(self.eos), 0) ^ mixed(previous, 1);
        let tri = bi ^ mixed(older, 2);
        std::array::from_fn(|head| {
            let hash = if head < 8 { bi } else { tri };
            self.offsets[head]
                .checked_add(hash % self.sizes[head])
                .expect("PLE row overflow")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_constants_and_rows() {
        let p = PleLayout::default();
        assert_eq!(
            p.multipliers,
            [23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(
            ple_multipliers(u64::MAX, 1, 248320),
            ple_multipliers(10006, 0, 248320)
        );
        assert_eq!(
            p.rows(Some(p.eos), Some(91), Some(42)),
            [
                8691398, 10394857, 25642187, 36539435, 45546501, 56677656, 61912918, 74967937,
                86969643, 98935044, 100237611, 119141287, 124266023, 131258182, 144676274,
                158742430
            ]
        );
        assert_eq!(
            p.rows(Some(u32::MAX), Some(7), Some(p.eos)),
            [
                8886419, 18008229, 23111075, 39982347, 46604845, 51893267, 68199407, 75296088,
                80122674, 93054441, 106774846, 119657004, 122924582, 133227972, 149297261,
                153194405
            ]
        );
    }

    #[test]
    fn history_boundaries_and_head_partition() {
        let p = PleLayout::default();
        let first = p.rows(Some(7), None, None);
        assert_eq!(first, p.rows(Some(7), Some(p.eos), Some(42)));
        assert_eq!(first, p.rows(Some(7), None, Some(91)));
        assert_eq!(
            p.rows(None, Some(7), None),
            p.rows(Some(p.eos), Some(7), None)
        );
        let a = p.rows(Some(0), Some(2), Some(3));
        let b = p.rows(Some(0), Some(2), Some(4));
        assert_eq!(a[..8], b[..8]);
        assert!(a[8..].iter().zip(&b[8..]).all(|(x, y)| x != y));
        assert_eq!(p.rows(Some(0), Some(0), Some(0)), p.offsets);
    }
}
