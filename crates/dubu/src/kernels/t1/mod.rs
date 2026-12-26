//! Host-testable layout, loop-diet, and fused gate/up helpers for the `gfx1151` T1 GEMM family.

pub mod diet;
pub mod gate_up;
pub mod layout;

#[cfg(test)]
pub(super) mod f16_ref {
    // ---- IEEE f16 helpers (host only) ----

    pub(super) fn f32_to_f16_bits_rne(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32;
        let man = b & 0x007f_ffff;
        if exp == 0xff {
            return if man != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        let mut e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = man | 0x0080_0000;
            let shift = (14 - e) as u32;
            let half = 1u32 << (shift - 1);
            let mut rounded = m >> shift;
            let rem = m & ((1 << shift) - 1);
            if rem > half || (rem == half && (rounded & 1) == 1) {
                rounded += 1;
            }
            return sign | (rounded as u16);
        }
        let mut m = man >> 13;
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                m = 0;
                e += 1;
                if e >= 0x1f {
                    return sign | 0x7c00;
                }
            }
        }
        sign | ((e as u16) << 10) | (m as u16)
    }

    pub(super) fn f16_bits_to_f32(b: u16) -> f32 {
        let sign = ((b >> 15) & 1) as u32;
        let exp = ((b >> 10) & 0x1f) as u32;
        let man = (b & 0x3ff) as u32;
        let bits = if exp == 0 {
            if man == 0 {
                sign << 31
            } else {
                let mut m = man;
                let mut e = 127 - 15 + 1;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                (sign << 31) | ((e as u32) << 23) | (m << 13)
            }
        } else if exp == 0x1f {
            (sign << 31) | (0xff << 23) | (man << 13)
        } else {
            (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
        };
        f32::from_bits(bits)
    }

    pub(super) fn round_f16(x: f32) -> f32 {
        f16_bits_to_f32(f32_to_f16_bits_rne(x))
    }

}
