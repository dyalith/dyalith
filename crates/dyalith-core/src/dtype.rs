//! Pure scalar IEEE / OCP floating-point conversion helpers (`std`-only, zero deps).

/// Exact `float8_e8m0fnu` (`ue8m0`) -> FP32 (`2^(e - 127)` for `e ∈ 0..254`, `NaN` for `255`).
#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0xFF {
        f32::NAN
    } else if e == 0 {
        // 2^-127 = subnormal FP32 0x0040_0000
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Exact `float8_e4m3fn` -> FP32 (bias = 7, no Inf, `0x7F`/`0xFF` = NaN, subnormals exact).
#[inline]
pub fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b & 0x80) != 0;
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0x0F && man == 0x07 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        // Subnormal: (man / 8) * 2^(1 - 7) = man * 2^-9
        (man as f32) * (1.0f32 / 512.0f32)
    } else {
        let f_exp = ((exp as i32) - 7 + 127) as u32;
        f32::from_bits((f_exp << 23) | ((man as u32) << 20))
    };
    if sign { -val } else { val }
}

/// Exact `BF16` -> `FP32` (zero-cost shift by 16).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact `FP32` -> `BF16` (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact `FP16` -> `FP32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x03FF) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mut m = man;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (man << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (man << 13))
}

/// Exact `FP32` -> `FP16` (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (man | 0x0080_0000) >> (1 - new_exp);
        let round = (m >> 12) & 1;
        let sticky = if (m & 0x0FFF) != 0 { 1 } else { 0 };
        let res = (m >> 13) + (round & (sticky | ((m >> 13) & 1)));
        return sign | (res as u16);
    }
    let round_bit = (man >> 12) & 1;
    let sticky = if (man & 0x0FFF) != 0 { 1 } else { 0 };
    let lsb = (man >> 13) & 1;
    let mut frac = (man >> 13) + (round_bit & (sticky | lsb));
    let mut e = new_exp as u32;
    if frac == 0x0400 {
        frac = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((e as u16) << 10) | (frac as u16)
}
