//! Portable binary16 conversions. Narrowing quiets NaNs and preserves their sign.

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from(h >> 10 & 31);
    let frac = u32::from(h & 1023);
    let bits = match exp {
        0 if frac == 0 => 0,
        0 => {
            let shift = frac.leading_zeros() - 21;
            ((113 - shift) << 23) | (((frac << shift) & 1023) << 13)
        }
        31 => 0x7f80_0000 | (frac << 13),
        _ => ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(sign | bits)
}

pub fn f16_to_f64(h: u16) -> f64 {
    f64::from(f16_to_f32(h))
}
pub fn f32_to_f16(x: f32) -> u16 {
    f64_to_f16(f64::from(x))
}

pub fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 2047) as i32 - 1023;
    let frac = bits & ((1 << 52) - 1);
    let magnitude = match exp {
        1024 if frac != 0 => 0x7e00 | (frac >> 42) as u16,
        16.. => 0x7c00,
        ..=-26 => 0,
        _ => {
            let sig = (1 << 52) | frac;
            let shift = 42 + (-14 - exp).max(0);
            let half = 1 << (shift - 1);
            let base = sig >> shift;
            let rem = sig & (2 * half - 1);
            let rounded = base + u64::from(rem > half || (rem == half && base & 1 != 0));
            ((exp + 14).max(0) as u16 * 1024) + rounded as u16
        }
    };
    sign | magnitude
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_patterns_and_midpoints() {
        for h in 0..=65535u16 {
            let x = f16_to_f32(h);
            if h & 0x7fff > 0x7c00 {
                assert!(x.is_nan());
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h);
            }
        }
        assert_eq!(f16_to_f64(1), 2f64.powi(-24));
        for h in 0..0x7bffu16 {
            let midpoint = (f16_to_f32(h) + f16_to_f32(h + 1)) / 2.;
            assert_eq!(f32_to_f16(midpoint), h + (h & 1));
            assert_eq!(f32_to_f16(midpoint.next_up()), h + 1);
            assert_eq!(f32_to_f16(midpoint.next_down()), h);
        }
        assert_eq!(f32_to_f16(-65520.), 0xfc00);
        assert_eq!(f32_to_f16(65519.), 0x7bff);
    }
}
