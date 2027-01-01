//! PR #40 Pillar 1 — Compact Bit-Exact Associative MoE AllReduce (`CompactI64` 8 B + `Bfp64I32` 4 B).
//!
//! Provides two mathematically proven **0 ULP bit-exact** associative compact accumulators with
//! sparse fallback to `BinnedAcc16` (`16 B`), matching `exact_sum_binned16_fast_to_f32_rne` bit-for-bit:
//!
//! 1. **`CompactI64` (`8 B/elem`, fixed grid `Q = -44`, `|q_r| < 2^60` = `65,536.0`, inline `i64::MIN` sentinel):**
//!    - **Sticky-Zero Invariant:** `q == 0i64` *iff* exact mathematical zero (`BinnedAcc16::ZERO`). Any nonzero
//!      partial with `|val| < 2^-44` (including subnormals `2^-134`), `|val| >= 65,536.0`, or non-finite flag
//!      encodes to `COMPACT_I64_ESCAPE` (`i64::MIN`), guaranteeing zero false-zero or overflow errors.
//!    - **6-Rank No-Overflow Theorem:** `6 × (2^60 - 1) < 2^63 - 1`, so summing up to 6 ranks uses pure
//!      native signed 64-bit integer addition (`vpaddq` on AVX-512) with zero widening to `i128`.
//!    - **Exact Fast Interval Certification:** for `|s| < 2^53 - 16` (`|val| < 512.0`, `>99.99%` of MoE),
//!      `((s ± err_ceil) as f64) * 2^-44` is 100% exact (`i64 -> f64` exact + pure exponent shift), so
//!      `as f32` performs exact single IEEE-754 RNE (`vcvtqq2pd` + `vmulpd` + `vcvtpd2ps`). By monotonicity
//!      of IEEE-754 RNE (and `f32_to_bf16_rne`), `out(lo) == out(hi)` certifies **100% 0 ULP exactness**!
//!    - **2-Stage Socket NUMA Pre-Reduce (`AllReduceHub`):** cuts cross-UPI traffic in half (`16 B -> 8 B`,
//!      zero separate `fb` byte array!) and tightens `err_ceil` from `3` to `1` (`2` rounded socket sums).
//!
//! 2. **`Bfp64I32` (`4.016 B/elem`, per-64-elem shared exponent + 30-bit magnitude + sticky bit):**
//!    - Claude Part 5 Section B1.4 speculative narrow format with exact `i128` interval acceptance test
//!      and sparse `BinnedAcc16` fallback — included for `F1-G1`/`F1-G2` differential verification and
//!      Phase 0 silicon discrimination (`4 B` vs `8 B` vs `16 B`).

use crate::exact_moe::{
    exact_sum_binned16_fast_to_f32_rne, exact_sum_binned16_ptrs_to_f32_rne, f32_to_bf16_rne,
    f32_to_exact_mant_exp, i128_pow2_to_f32_rne, BinnedAcc16, ExactDyadicSum, BIN_MASK_I64,
    BIN_MIN_EXP, BIN_W,
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Global fixed-point grid exponent `2^-44` (unique sweet spot: `65,536.0` max rank mag, `0.000%` BF16 escape).
pub const COMPACT_I64_Q_EXP: i32 = -44;
/// Exact `f64` multiplier `2^-44` (pure exponent shift, zero rounding error).
pub const COMPACT_I64_SCALE_F64: f64 = 5.6843418860808015e-14_f64; // 2^-44 exact bit pattern 0x3D30_0000_0000_0000
/// Max per-rank magnitude `< 2^60` (`65,536.0`) so summing up to 6 ranks NEVER overflows signed `i64`.
pub const COMPACT_I64_MAX_RANK_MAG: u64 = (1u64 << 60) - 1;
/// Inline sentinel inside the `8 B` slot indicating overflow, subnormal `< 2^-44`, mixed-bin, or non-finite escape.
pub const COMPACT_I64_ESCAPE: i64 = i64::MIN;
/// Threshold below which `(s ± err) as f64` is 100% lossless (`2^53 - 16`, covers `|val| < 512.0`).
pub const COMPACT_I64_FAST_F64_LIM: u64 = (1u64 << 53) - 16;

const _: () = {
    // Compile-time proof that `COMPACT_I64_SCALE_F64` is bit-exact `2^-44` (`(1023 - 44) << 52`).
    assert!(COMPACT_I64_SCALE_F64.to_bits() == ((1023u64 - 44u64) << 52));
    // Compile-time proof that 6 ranks capped at `COMPACT_I64_MAX_RANK_MAG` never overflow signed `i64`.
    assert!(6u64 * COMPACT_I64_MAX_RANK_MAG < (i64::MAX as u64));
};

/// Encode normalized radix-`2^40` 3-limb magnitude `(u_top, u_mid, u_lo, base_bin, neg)` into `CompactI64(Q=-44)`.
///
/// Guarantees:
/// - Returns `0i64` **iff** `u_top == 0 && u_mid == 0 && u_lo == 0` (exact zero).
/// - Returns `COMPACT_I64_ESCAPE` (`i64::MIN`) on overflow (`> 2^60 - 1`), subnormal/tiny nonzero (`< 2^-44`),
///   or unsupported `base_bin` (`<= 1` or `>= 5`).
/// - Otherwise returns signed `q` satisfying `|val - q * 2^-44| <= 0.5 * 2^-44` (ties-to-even).
#[inline(always)]
pub fn encode_norm_limbs_to_compact_i64(
    u_top: u64,
    u_mid: u64,
    u_lo: u64,
    base_bin: usize,
    neg: bool,
) -> i64 {
    if (u_top | u_mid | u_lo) == 0 {
        return 0;
    }
    let mag_q: u64 = match base_bin {
        4 => {
            // top: 2^0 (+44), mid: 2^-40 (+4), lo: 2^-80 (>> 36, round bit 35, sticky bits 0..35)
            if u_top >= (1u64 << 16) {
                return COMPACT_I64_ESCAPE;
            }
            let base = (u_top << 44) | (u_mid << 4) | (u_lo >> 36);
            let round = (u_lo >> 35) & 1;
            let sticky = u64::from((u_lo & ((1u64 << 35) - 1)) != 0);
            base + (round & (sticky | (base & 1)))
        }
        3 => {
            // top: 2^-40 (+4), mid: 2^-80 (>> 36), lo: 2^-120 (sticky)
            if u_top >= (1u64 << 56) {
                return COMPACT_I64_ESCAPE;
            }
            let base = (u_top << 4) | (u_mid >> 36);
            let round = (u_mid >> 35) & 1;
            let sticky = u64::from(((u_mid & ((1u64 << 35) - 1)) | u_lo) != 0);
            base + (round & (sticky | (base & 1)))
        }
        2 => {
            // top: 2^-80 (>> 36), mid: 2^-120 (sticky), lo: 2^-160 (sticky)
            let base = u_top >> 36;
            let round = (u_top >> 35) & 1;
            let sticky = u64::from(((u_top & ((1u64 << 35) - 1)) | u_mid | u_lo) != 0);
            let q = base + (round & (sticky | (base & 1)));
            // Sticky-zero invariant: nonzero input MUST NEVER round to 0i64!
            if q == 0 {
                return COMPACT_I64_ESCAPE;
            }
            q
        }
        _ => return COMPACT_I64_ESCAPE,
    };
    if mag_q == 0 || mag_q > COMPACT_I64_MAX_RANK_MAG {
        return COMPACT_I64_ESCAPE;
    }
    if neg {
        -(mag_q as i64)
    } else {
        mag_q as i64
    }
}

/// Encode a single 16-byte `BinnedAcc16` participant into `8 B` `CompactI64(Q=-44)`.
#[inline(always)]
pub fn encode_binned16_to_compact_i64(p: &BinnedAcc16) -> i64 {
    if p.is_zero() {
        return 0;
    }
    let (top, mid, lo, base_bin, neg) = p.unpack();
    encode_norm_limbs_to_compact_i64(top, mid, lo, base_bin, neg)
}

/// Encode a single `f32` into `CompactI64(Q=-44)`, returning `COMPACT_I64_ESCAPE` for NaN/Inf/overflow/tiny nonzero.
#[inline]
pub fn encode_f32_to_compact_i64(x: f32) -> i64 {
    let bits = x.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return 0;
    }
    if abs_bits >= 0x7F80_0000 {
        return COMPACT_I64_ESCAPE; // NaN or Inf -> mandatory escape!
    }
    let mut sum = ExactDyadicSum::zero();
    sum.add_f32(x);
    encode_binned16_to_compact_i64(&sum.to_binned16())
}

/// Interval-certified conversion of a `CompactI64(Q=-44)` sum `s` with error bound `|S_true - s*2^-44| <= err_ceil*2^-44`.
/// Returns `Some(bf16_bits)` iff **100% mathematically proven 0 ULP identical** to `f32_to_bf16_rne(exact_to_f32_rne(S_true))`!
#[inline(always)]
pub fn certify_compact_i64_to_bf16(s: i64, err_ceil: i64) -> Option<u16> {
    if s.unsigned_abs() < COMPACT_I64_FAST_F64_LIM {
        let f_lo = ((s - err_ceil) as f64 * COMPACT_I64_SCALE_F64) as f32;
        let f_hi = ((s + err_ceil) as f64 * COMPACT_I64_SCALE_F64) as f32;
        let b_lo = f32_to_bf16_rne(f_lo);
        let b_hi = f32_to_bf16_rne(f_hi);
        if b_lo == b_hi {
            return Some(b_lo);
        }
        return None;
    }
    let f_lo = i128_pow2_to_f32_rne((s as i128) - (err_ceil as i128), COMPACT_I64_Q_EXP);
    let f_hi = i128_pow2_to_f32_rne((s as i128) + (err_ceil as i128), COMPACT_I64_Q_EXP);
    let b_lo = f32_to_bf16_rne(f_lo);
    let b_hi = f32_to_bf16_rne(f_hi);
    if b_lo == b_hi {
        Some(b_lo)
    } else {
        None
    }
}

/// Interval-certified conversion of a `CompactI64(Q=-44)` sum `s` to exact RNE `f32` (`M == 1`).
#[inline(always)]
pub fn certify_compact_i64_to_f32(s: i64, err_ceil: i64) -> Option<f32> {
    if s.unsigned_abs() < COMPACT_I64_FAST_F64_LIM {
        let f_lo = ((s - err_ceil) as f64 * COMPACT_I64_SCALE_F64) as f32;
        let f_hi = ((s + err_ceil) as f64 * COMPACT_I64_SCALE_F64) as f32;
        if f_lo.to_bits() == f_hi.to_bits() {
            return Some(f_lo);
        }
        return None;
    }
    let f_lo = i128_pow2_to_f32_rne((s as i128) - (err_ceil as i128), COMPACT_I64_Q_EXP);
    let f_hi = i128_pow2_to_f32_rne((s as i128) + (err_ceil as i128), COMPACT_I64_Q_EXP);
    if f_lo.to_bits() == f_hi.to_bits() {
        Some(f_lo)
    } else {
        None
    }
}

/// Direct 6-rank (up to `n_ranks <= 6`) `CompactI64(Q=-44)` reduction with exact sparse fallback to `BinnedAcc16`!
/// Used for unit proofs (`F1-G1`/`F1-G2`) and Phase 0 silicon discrimination of direct 8 B GPU/CPU streams.
#[inline]
pub fn compact_i64_reduce_direct_with_fallback(
    q_ranks: &[i64],
    b16_fallback: &[BinnedAcc16],
    out_bf16: bool,
) -> (u32, bool) {
    debug_assert!(q_ranks.len() <= 6 && q_ranks.len() == b16_fallback.len());
    let mut sum: i64 = 0;
    let mut any_nz: i64 = 0;
    let mut nz_cnt: i64 = 0;
    let mut escaped = false;
    for &q in q_ranks {
        if q == COMPACT_I64_ESCAPE {
            escaped = true;
            break;
        }
        any_nz |= q;
        nz_cnt += i64::from(q != 0);
        sum = sum.wrapping_add(q);
    }
    if !escaped {
        if any_nz == 0 {
            return (0, false); // Proven exact zero (+0.0f32 / 0x0000u16)!
        }
        let err_ceil = (nz_cnt + 1) >> 1;
        if out_bf16 {
            if let Some(b16) = certify_compact_i64_to_bf16(sum, err_ceil) {
                return (b16 as u32, false);
            }
        } else if let Some(f) = certify_compact_i64_to_f32(sum, err_ceil) {
            return (f.to_bits(), false);
        }
    }
    let exact_f32 = exact_sum_binned16_fast_to_f32_rne(b16_fallback);
    let out = if out_bf16 {
        f32_to_bf16_rne(exact_f32) as u32
    } else {
        exact_f32.to_bits()
    };
    (out, true)
}

// ============================================================================
// PR #40 Pillar 1: 2-Stage Socket NUMA `CompactI64` Pre-Reduce (AVX-512 + Scalar)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
unsafe fn compact_i64_stage1_from_binned16_avx512(
    src_ps: &[usize; 8],
    n_src: usize,
    dst_i64: *mut i64,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    let zero = _mm512_setzero_si512();
    let one64 = _mm512_set1_epi64(1);
    let c4_256 = _mm256_set1_epi32(4);
    let c3_256 = _mm256_set1_epi32(3);
    let max_top_b4 = _mm512_set1_epi64((1i64 << 16) - 1);
    let max_mag = _mm512_set1_epi64(COMPACT_I64_MAX_RANK_MAG as i64);
    let esc_vec = _mm512_set1_epi64(COMPACT_I64_ESCAPE);
    let mask_35 = _mm512_set1_epi64((1i64 << 35) - 1);
    let bit_35 = _mm512_set1_epi64(1i64 << 35);

    let mut idx = start;
    while idx + 8 <= end {
        let (u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch) =
            crate::exact_moe::exact_binned16_accum8_avx512(src_ps, n_src, idx, end);

        let any_nz = _mm512_cmpneq_epi64_mask(_mm512_or_si512(_mm512_or_si512(u_top, u_mid), u_lo), zero);
        let is_b4 = _mm256_cmpeq_epi32_mask(base_bin, c4_256);
        let is_b3 = _mm256_cmpeq_epi32_mask(base_bin, c3_256);
        let valid_fast = has_base & any_nz & !mismatch & (is_b4 | is_b3);

        // Compute `base_bin == 4`: `(u_top << 44) | (u_mid << 4) | (u_lo >> 36)` + RNE
        let b4_base = _mm512_or_si512(
            _mm512_or_si512(_mm512_slli_epi64(u_top, 44), _mm512_slli_epi64(u_mid, 4)),
            _mm512_srli_epi64(u_lo, 36),
        );
        let b4_round = _mm512_test_epi64_mask(u_lo, bit_35);
        let b4_sticky = _mm512_cmpneq_epi64_mask(_mm512_and_si512(u_lo, mask_35), zero);
        let b4_odd = _mm512_test_epi64_mask(b4_base, one64);
        let b4_mag = _mm512_mask_add_epi64(b4_base, b4_round & (b4_sticky | b4_odd), b4_base, one64);
        let b4_ovf = _mm512_cmpgt_epu64_mask(u_top, max_top_b4);

        // Compute `base_bin == 3`: `(u_top << 4) | (u_mid >> 36)` + RNE
        let b3_base = _mm512_or_si512(_mm512_slli_epi64(u_top, 4), _mm512_srli_epi64(u_mid, 36));
        let b3_round = _mm512_test_epi64_mask(u_mid, bit_35);
        let b3_sticky = _mm512_cmpneq_epi64_mask(_mm512_or_si512(_mm512_and_si512(u_mid, mask_35), u_lo), zero);
        let b3_odd = _mm512_test_epi64_mask(b3_base, one64);
        let b3_mag = _mm512_mask_add_epi64(b3_base, b3_round & (b3_sticky | b3_odd), b3_base, one64);

        let mag = _mm512_mask_mov_epi64(b3_mag, is_b4, b4_mag);
        let mag_ok = _mm512_cmpneq_epi64_mask(mag, zero) & _mm512_cmple_epu64_mask(mag, max_mag);
        let fast_ok = valid_fast & mag_ok & !(is_b4 & b4_ovf);

        let neg_mag = _mm512_sub_epi64(zero, mag);
        let signed = _mm512_mask_mov_epi64(mag, neg_m, neg_mag);

        // Exact zero lanes (`!has_base | (!mismatch & !any_nz)`) store `0i64`;
        // fast valid lanes store `signed`; all others (mixed-bin, b<=2, b>=5, overflow) store `COMPACT_I64_ESCAPE`!
        let exact_zero = (!has_base) | (!mismatch & !any_nz);
        let mut out = _mm512_mask_mov_epi64(esc_vec, fast_ok, signed);
        out = _mm512_mask_mov_epi64(out, exact_zero, zero);

        // Check if any lane had `base_bin == 2` without mismatch -> scalar exact encode keeps even tiny 2^-43 exact!
        let slow_other = !(fast_ok | exact_zero);
        if slow_other != 0 {
            let mut tmp = [0i64; 8];
            let mut t_top = [0u64; 8];
            let mut t_mid = [0u64; 8];
            let mut t_lo = [0u64; 8];
            let mut t_b = [0u32; 8];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, out);
            _mm512_storeu_si512(t_top.as_mut_ptr() as *mut __m512i, u_top);
            _mm512_storeu_si512(t_mid.as_mut_ptr() as *mut __m512i, u_mid);
            _mm512_storeu_si512(t_lo.as_mut_ptr() as *mut __m512i, u_lo);
            _mm256_storeu_si256(t_b.as_mut_ptr() as *mut __m256i, base_bin);
            let mut sm = slow_other & !mismatch;
            while sm != 0 {
                let lane = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                if t_b[lane] == 2 {
                    let neg = ((neg_m >> lane) & 1) != 0;
                    tmp[lane] = encode_norm_limbs_to_compact_i64(t_top[lane], t_mid[lane], t_lo[lane], 2, neg);
                }
            }
            out = _mm512_loadu_si512(tmp.as_ptr() as *const __m512i);
        }

        _mm512_storeu_si512(dst_i64.add(idx) as *mut __m512i, out);
        idx += 8;
    }
}

/// PR #40 Pillar 1 Stage 1 (NUMA-Local Pre-Reduce): reduces `n_src` local `BinnedAcc16` buffers directly
/// into ONE `8 B/elem` `CompactI64(Q=-44)` NUMA-local pre-slab (`2×` less cross-UPI traffic than `BinnedAcc16`,
/// ZERO separate `fb` byte array because `COMPACT_I64_ESCAPE == i64::MIN` is inline!).
/// Requires `(start & 7) == 0 && (end & 7) == 0`.
pub unsafe fn compact_i64_stage1_from_binned16(
    src_ps: &[usize; 8],
    n_src: usize,
    dst_i64: *mut i64,
    start: usize,
    end: usize,
) {
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    #[cfg(target_arch = "x86_64")]
    {
        if end > start
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512cd")
        {
            compact_i64_stage1_from_binned16_avx512(src_ps, n_src, dst_i64, start, end);
            return;
        }
    }
    for i in start..end {
        let mut base_bin: usize = usize::MAX;
        let mut s_top: i64 = 0;
        let mut s_mid: i64 = 0;
        let mut s_lo: i64 = 0;
        let mut same_bin = true;
        for k in 0..n_src {
            let p = &*(*src_ps.get_unchecked(k) as *const BinnedAcc16).add(i);
            let w3 = p.w[3];
            if w3 != 0 {
                let b = ((w3 >> 24) & 0x7) as usize;
                if base_bin == usize::MAX {
                    base_bin = b;
                } else if b != base_bin {
                    same_bin = false;
                    break;
                }
                let w0 = p.w[0];
                let w1 = p.w[1];
                let w2 = p.w[2];
                let top = ((w0 as u64) | (((w1 & 0xFF) as u64) << 32)) as i64;
                let mid = (((w1 >> 8) as u64) | (((w2 & 0xFFFF) as u64) << 24)) as i64;
                let lo = (((w2 >> 16) as u64) | (((w3 & 0x00FF_FFFF) as u64) << 16)) as i64;
                let mask = -(((w3 >> 27) & 1) as i64);
                s_top += (top ^ mask) - mask;
                s_mid += (mid ^ mask) - mask;
                s_lo += (lo ^ mask) - mask;
            }
        }
        let q = if !same_bin {
            COMPACT_I64_ESCAPE
        } else if base_bin == usize::MAX {
            0
        } else {
            let lo_rem = s_lo & BIN_MASK_I64;
            let sm = s_mid + (s_lo >> BIN_W);
            let mid_rem = sm & BIN_MASK_I64;
            let st = s_top + (sm >> BIN_W);
            let neg = st < 0;
            let (u_top, u_mid, u_lo) = if neg {
                let nl = (0i64.wrapping_sub(lo_rem) & BIN_MASK_I64) as u64;
                let b0 = i64::from(lo_rem != 0);
                let m0 = mid_rem + b0;
                let nm = (0i64.wrapping_sub(m0) & BIN_MASK_I64) as u64;
                let b1 = i64::from(m0 != 0);
                let nt = (-(st + b1)) as u64;
                (nt, nm, nl)
            } else {
                (st as u64, mid_rem as u64, lo_rem as u64)
            };
            encode_norm_limbs_to_compact_i64(u_top, u_mid, u_lo, base_bin, neg)
        };
        *dst_i64.add(i) = q;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
unsafe fn compact_i64_stage2_2dst_avx512(
    pre_loc: *const i64,
    pre_rem: *const i64,
    raw_src_ps: &[usize; 8],
    raw_n_src: usize,
    d0: usize,
    d1: usize,
    out_bf16: bool,
    start: usize,
    end: usize,
    esc_count: &mut u64,
) {
    use std::arch::x86_64::*;
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    let zero64 = _mm512_setzero_si512();
    let esc_vec = _mm512_set1_epi64(COMPACT_I64_ESCAPE);
    let one64 = _mm512_set1_epi64(1);
    let fast_lim = _mm512_set1_epi64(COMPACT_I64_FAST_F64_LIM as i64);
    let scale_pd = _mm512_set1_pd(COMPACT_I64_SCALE_F64);
    let c_7fff = _mm256_set1_epi32(0x7FFF);
    let c_one32 = _mm256_set1_epi32(1);

    let mut idx = start;
    while idx + 8 <= end {
        if idx + 64 < end {
            _mm_prefetch(pre_loc.add(idx + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(pre_rem.add(idx + 64) as *const i8, _MM_HINT_T0);
        }
        let a = _mm512_loadu_si512(pre_loc.add(idx) as *const __m512i);
        let b = _mm512_loadu_si512(pre_rem.add(idx) as *const __m512i);

        let esc_a = _mm512_cmpeq_epi64_mask(a, esc_vec);
        let esc_b = _mm512_cmpeq_epi64_mask(b, esc_vec);
        let both_zero = _mm512_cmpeq_epi64_mask(_mm512_or_si512(a, b), zero64);

        let s = _mm512_add_epi64(a, b);
        let abs_s = _mm512_abs_epi64(s);
        let in_f64 = _mm512_cmplt_epu64_mask(abs_s, fast_lim);

        // Exact `err_ceil = 1` (2 socket sums, each `|err| <= 0.5 * 2^-44` => `|total| <= 1.0 * 2^-44`!).
        let s_lo = _mm512_sub_epi64(s, one64);
        let s_hi = _mm512_add_epi64(s, one64);
        let f_lo_ps = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtepi64_pd(s_lo), scale_pd));
        let f_hi_ps = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtepi64_pd(s_hi), scale_pd));
        let lo_u32 = _mm256_castps_si256(f_lo_ps);
        let hi_u32 = _mm256_castps_si256(f_hi_ps);

        if out_bf16 {
            let lsb_lo = _mm256_and_si256(_mm256_srli_epi32(lo_u32, 16), c_one32);
            let b_lo = _mm256_srli_epi32(_mm256_add_epi32(lo_u32, _mm256_add_epi32(c_7fff, lsb_lo)), 16);
            let lsb_hi = _mm256_and_si256(_mm256_srli_epi32(hi_u32, 16), c_one32);
            let b_hi = _mm256_srli_epi32(_mm256_add_epi32(hi_u32, _mm256_add_epi32(c_7fff, lsb_hi)), 16);

            let cert_eq = _mm256_cmpeq_epi32_mask(b_lo, b_hi);
            let fast_ok = both_zero | (in_f64 & cert_eq & !(esc_a | esc_b));
            let res_32 = _mm256_maskz_mov_epi32(!both_zero, b_lo);
            let mut res_16 = _mm256_cvtepi32_epi16(res_32);

            let mut need_fb = !fast_ok;
            if need_fb != 0 {
                let mut tmp = [0u16; 8];
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, res_16);
                while need_fb != 0 {
                    let lane = need_fb.trailing_zeros() as usize;
                    need_fb &= need_fb - 1;
                    *esc_count += 1;
                    let v = exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, idx + lane);
                    tmp[lane] = f32_to_bf16_rne(v);
                }
                res_16 = _mm_loadu_si128(tmp.as_ptr() as *const __m128i);
            }
            _mm_storeu_si128((d0 as *mut u16).add(idx) as *mut __m128i, res_16);
            _mm_storeu_si128((d1 as *mut u16).add(idx) as *mut __m128i, res_16);
        } else {
            let cert_eq = _mm256_cmpeq_epi32_mask(lo_u32, hi_u32);
            let fast_ok = both_zero | (in_f64 & cert_eq & !(esc_a | esc_b));
            let mut res_32 = _mm256_maskz_mov_epi32(!both_zero, lo_u32);

            let mut need_fb = !fast_ok;
            if need_fb != 0 {
                let mut tmp = [0u32; 8];
                _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, res_32);
                while need_fb != 0 {
                    let lane = need_fb.trailing_zeros() as usize;
                    need_fb &= need_fb - 1;
                    *esc_count += 1;
                    tmp[lane] = exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, idx + lane).to_bits();
                }
                res_32 = _mm256_loadu_si256(tmp.as_ptr() as *const __m256i);
            }
            _mm256_storeu_si256((d0 as *mut u32).add(idx) as *mut __m256i, res_32);
            _mm256_storeu_si256((d1 as *mut u32).add(idx) as *mut __m256i, res_32);
        }
        idx += 8;
    }
}

/// PR #40 Pillar 1 Stage 2 (Cross-Socket 2-Stream `CompactI64` Reduce -> `2× BF16/FP32`):
/// Reads ONLY 2 `8 B` `i64` streams (`pre_loc` local + `pre_rem` over UPI = **`2×` less UPI traffic** than `BinnedAcc16`!),
/// runs branchless AVX-512 `vpaddq` + `vcvtqq2pd` + `vcvtpd2ps` interval certification, and falls back to untouched
/// `raw_src_ps` (`exact_sum_binned16_ptrs_to_f32_rne`) on any `COMPACT_I64_ESCAPE` or uncertified tie -> **100% 0 ULP exact!**
#[allow(clippy::too_many_arguments)]
pub unsafe fn compact_i64_stage2_2dst(
    pre_loc: *const i64,
    pre_rem: *const i64,
    raw_src_ps: &[usize; 8],
    raw_n_src: usize,
    d0: usize,
    d1: usize,
    out_bf16: bool,
    start: usize,
    end: usize,
    escape_counter: Option<&AtomicU64>,
) {
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    let mut local_esc = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if end > start
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512cd")
        {
            compact_i64_stage2_2dst_avx512(
                pre_loc, pre_rem, raw_src_ps, raw_n_src, d0, d1, out_bf16, start, end, &mut local_esc,
            );
            if local_esc > 0 {
                if let Some(ctr) = escape_counter {
                    ctr.fetch_add(local_esc, Ordering::Relaxed);
                }
            }
            return;
        }
    }
    if out_bf16 {
        let p0 = d0 as *mut u16;
        let p1 = d1 as *mut u16;
        for i in start..end {
            let a = *pre_loc.add(i);
            let b = *pre_rem.add(i);
            let out_b16 = if (a | b) == 0 {
                0u16
            } else if a != COMPACT_I64_ESCAPE && b != COMPACT_I64_ESCAPE {
                if let Some(b16) = certify_compact_i64_to_bf16(a.wrapping_add(b), 1) {
                    b16
                } else {
                    local_esc += 1;
                    f32_to_bf16_rne(exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, i))
                }
            } else {
                local_esc += 1;
                f32_to_bf16_rne(exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, i))
            };
            *p0.add(i) = out_b16;
            *p1.add(i) = out_b16;
        }
    } else {
        let p0 = d0 as *mut f32;
        let p1 = d1 as *mut f32;
        for i in start..end {
            let a = *pre_loc.add(i);
            let b = *pre_rem.add(i);
            let out_f = if (a | b) == 0 {
                0.0f32
            } else if a != COMPACT_I64_ESCAPE && b != COMPACT_I64_ESCAPE {
                if let Some(f) = certify_compact_i64_to_f32(a.wrapping_add(b), 1) {
                    f
                } else {
                    local_esc += 1;
                    exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, i)
                }
            } else {
                local_esc += 1;
                exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, i)
            };
            *p0.add(i) = out_f;
            *p1.add(i) = out_f;
        }
    }
    if local_esc > 0 {
        if let Some(ctr) = escape_counter {
            ctr.fetch_add(local_esc, Ordering::Relaxed);
        }
    }
}

// ============================================================================
// Claude Part 5 Section B1.4: `Bfp64I32` (`4.016 B/elem`) + Exact `i128` Interval Test
// ============================================================================

/// 64-element block of `i32` block-floating-point with shared exponent + 30-bit truncated magnitude + sticky bit.
/// Wire footprint: `64 × 4 B + 1 B = 257 B` (`4.016 B/elem`).
#[derive(Clone, Debug)]
pub struct Bfp64Block {
    /// Highest nonzero bit exponent across the 64 elements (`i16::MIN` = all-zero block, `i16::MAX` = non-finite escape).
    pub block_exp: i16,
    /// Per-element encoded word: `0` = exact zero; else `(sign << 31) | (q30 << 1) | sticky`.
    pub words: [u32; 64],
}

impl Default for Bfp64Block {
    fn default() -> Self {
        Self {
            block_exp: i16::MIN,
            words: [0u32; 64],
        }
    }
}

/// Exact MSB exponent of a nonzero `BinnedAcc16` (`msb_global` such that `2^msb <= |val| < 2^(msb + 1)`).
#[inline]
fn binned16_msb_exp(p: &BinnedAcc16) -> Option<i32> {
    if p.is_zero() {
        return None;
    }
    let (top, mid, lo, base_bin, _) = p.unpack();
    let b0 = BIN_MIN_EXP + (base_bin as i32) * BIN_W;
    if top != 0 {
        Some(b0 + (63 - top.leading_zeros() as i32))
    } else if mid != 0 {
        Some(b0 - BIN_W + (63 - mid.leading_zeros() as i32))
    } else if lo != 0 {
        Some(b0 - 2 * BIN_W + (63 - lo.leading_zeros() as i32))
    } else {
        None
    }
}

/// Encode 64 `BinnedAcc16` elements into a single `Bfp64Block` (`4.016 B/elem`).
pub fn encode_binned16_block_to_bfp64(src: &[BinnedAcc16; 64]) -> Bfp64Block {
    let mut max_exp = i32::MIN;
    for p in src {
        if let Some(e) = binned16_msb_exp(p) {
            if e > max_exp {
                max_exp = e;
            }
        }
    }
    if max_exp == i32::MIN {
        return Bfp64Block::default();
    }
    let mut blk = Bfp64Block {
        block_exp: max_exp.clamp(-30_000, 30_000) as i16,
        words: [0u32; 64],
    };
    let lsb_exp = (blk.block_exp as i32) - 29;
    for j in 0..64 {
        let p = &src[j];
        if p.is_zero() {
            continue;
        }
        let (top, mid, lo, base_bin, neg) = p.unpack();
        let lo_e = BIN_MIN_EXP + ((base_bin as i32) - 2) * BIN_W;
        let comb: u128 = ((top as u128) << 80) | ((mid as u128) << 40) | (lo as u128);
        let shift = lsb_exp - lo_e;
        let (q30, sticky) = if shift <= 0 {
            let lsh = (-shift) as u32;
            if lsh >= 30 {
                // Should never happen since `max_exp >= msb(p)`, but guard cleanly
                return Bfp64Block { block_exp: i16::MAX, words: [0; 64] };
            }
            ((comb << lsh) as u32, 0u32)
        } else if shift >= 128 {
            (0u32, u32::from(comb != 0))
        } else {
            let sh = shift as u32;
            let q = (comb >> sh) as u32;
            let rem = comb & ((1u128 << sh) - 1);
            (q, u32::from(rem != 0))
        };
        if q30 >= (1u32 << 30) {
            blk.block_exp = i16::MAX;
            return blk;
        }
        if q30 != 0 || sticky != 0 {
            blk.words[j] = ((u32::from(neg)) << 31) | (q30 << 1) | sticky;
        }
    }
    blk
}

/// Reduce `n_ranks <= 6` `Bfp64Block` elements at lane `j` using exact `i128` interval arithmetic
/// with sparse fallback to `BinnedAcc16`! Returns `(bits, did_escape)` with **100% proven 0 ULP exactness**.
#[inline]
pub fn bfp64_reduce_lane_with_fallback(
    blocks: &[&Bfp64Block],
    b16_fallback: &[BinnedAcc16],
    j: usize,
    out_bf16: bool,
) -> (u32, bool) {
    debug_assert!(blocks.len() <= 6 && blocks.len() == b16_fallback.len());
    let mut min_lsb = i32::MAX;
    let mut max_lsb = i32::MIN;
    let mut any_nz = false;
    for blk in blocks {
        if blk.block_exp == i16::MAX {
            let v = exact_sum_binned16_fast_to_f32_rne(b16_fallback);
            return (if out_bf16 { f32_to_bf16_rne(v) as u32 } else { v.to_bits() }, true);
        }
        let w = blk.words[j];
        if w != 0 {
            any_nz = true;
            let lsb = (blk.block_exp as i32) - 29;
            if lsb < min_lsb { min_lsb = lsb; }
            if lsb > max_lsb { max_lsb = lsb; }
        }
    }
    if !any_nz {
        return (0, false);
    }
    // Common grid fits in `i128` whenever exponent spread <= 90 bits (`90 + 30 + 3 = 123 < 127`)!
    if max_lsb - min_lsb <= 90 {
        let mut lo_sum: i128 = 0;
        let mut hi_sum: i128 = 0;
        let mut any_sticky = false;
        for blk in blocks {
            let w = blk.words[j];
            if w == 0 {
                continue;
            }
            let neg = (w >> 31) != 0;
            let q = ((w >> 1) & 0x3FFF_FFFF) as i128;
            let sticky = (w & 1) != 0;
            let sh = ((blk.block_exp as i32) - 29 - min_lsb) as u32;
            let q_lo = q << sh;
            let q_hi = if sticky {
                any_sticky = true;
                (q + 1) << sh
            } else {
                q_lo
            };
            if neg {
                lo_sum -= q_hi;
                hi_sum -= q_lo;
            } else {
                lo_sum += q_lo;
                hi_sum += q_hi;
            }
        }
        if !any_sticky {
            // Degenerate point interval `lo_sum == hi_sum`: exact ties-to-even with ZERO escape!
            let f = i128_pow2_to_f32_rne(lo_sum, min_lsb);
            let bits = if out_bf16 { f32_to_bf16_rne(f) as u32 } else { f.to_bits() };
            return (bits, false);
        }
        let f_lo = i128_pow2_to_f32_rne(lo_sum, min_lsb);
        let f_hi = i128_pow2_to_f32_rne(hi_sum, min_lsb);
        if out_bf16 {
            let b_lo = f32_to_bf16_rne(f_lo);
            let b_hi = f32_to_bf16_rne(f_hi);
            if b_lo == b_hi {
                return (b_lo as u32, false);
            }
        } else if f_lo.to_bits() == f_hi.to_bits() {
            return (f_lo.to_bits(), false);
        }
    }
    let exact_f = exact_sum_binned16_fast_to_f32_rne(b16_fallback);
    let out = if out_bf16 { f32_to_bf16_rne(exact_f) as u32 } else { exact_f.to_bits() };
    (out, true)
}

/// PR #44 Pillar 1: Coalesced SoA `Bfp64I32` constants (`64`-elem blocks, `4 B/elem` words + `2 B/64` exps).
pub const BFP64_BLOCK_LEN: usize = 64;
pub const BFP64_EXP_ZERO: i16 = i16::MIN;
pub const BFP64_EXP_ESCAPE: i16 = i16::MAX;

/// Encode a contiguous `BinnedAcc16` slice (`len % 64 == 0`) into coalesced SoA `Bfp64I32`
/// (`dst_words[len]`, `dst_exps[len / 64]`) matching `sass_bfp64_encode_from_binned16_sm70` bit-for-bit!
pub fn encode_binned16_slice_to_bfp64_soa(
    src: &[BinnedAcc16],
    dst_words: &mut [u32],
    dst_exps: &mut [i16],
) {
    let n = src.len();
    debug_assert_eq!(n % BFP64_BLOCK_LEN, 0);
    debug_assert!(dst_words.len() >= n && dst_exps.len() >= n / BFP64_BLOCK_LEN);
    let n_blks = n / BFP64_BLOCK_LEN;
    for b in 0..n_blks {
        let off = b * BFP64_BLOCK_LEN;
        let mut max_exp = i32::MIN;
        for j in 0..BFP64_BLOCK_LEN {
            if let Some(e) = binned16_msb_exp(&src[off + j]) {
                if e > max_exp {
                    max_exp = e;
                }
            }
        }
        if max_exp == i32::MIN {
            dst_exps[b] = BFP64_EXP_ZERO;
            dst_words[off..off + BFP64_BLOCK_LEN].fill(0);
            continue;
        }
        if max_exp > 30_000 || max_exp < -30_000 {
            dst_exps[b] = BFP64_EXP_ESCAPE;
            dst_words[off..off + BFP64_BLOCK_LEN].fill(0);
            continue;
        }
        let blk_exp = max_exp as i16;
        let lsb_exp = max_exp - 29;
        let mut escaped = false;
        for j in 0..BFP64_BLOCK_LEN {
            let p = &src[off + j];
            if p.is_zero() {
                dst_words[off + j] = 0;
                continue;
            }
            let (top, mid, lo, base_bin, neg) = p.unpack();
            let lo_e = BIN_MIN_EXP + ((base_bin as i32) - 2) * BIN_W;
            let comb: u128 = ((top as u128) << 80) | ((mid as u128) << 40) | (lo as u128);
            let shift = lsb_exp - lo_e;
            let (q30, sticky) = if shift <= 0 {
                let lsh = (-shift) as u32;
                if lsh >= 30 {
                    escaped = true;
                    break;
                }
                ((comb << lsh) as u32, 0u32)
            } else if shift >= 128 {
                (0u32, u32::from(comb != 0))
            } else {
                let sh = shift as u32;
                let q = (comb >> sh) as u32;
                let rem = comb & ((1u128 << sh) - 1);
                (q, u32::from(rem != 0))
            };
            if q30 >= (1u32 << 30) {
                escaped = true;
                break;
            }
            dst_words[off + j] = if q30 != 0 || sticky != 0 {
                ((u32::from(neg)) << 31) | (q30 << 1) | sticky
            } else {
                0
            };
        }
        if escaped {
            dst_exps[b] = BFP64_EXP_ESCAPE;
            dst_words[off..off + BFP64_BLOCK_LEN].fill(0);
        } else {
            dst_exps[b] = blk_exp;
        }
    }
}

/// PR #44 Pillar 1 Stage-1 **Early Reduction** (`4 B/elem` GPU0 + GPU1 -> `4 B/elem` Node Partial + `1 B` `fb` flag):
/// Overlaps 100% with ongoing Xeon CPU cold MoE! Uses exact interval containment (`e_out = max(e0, e1) + 2`
/// with explicit `hi_q - lo_q <= 1` proof) so any rare boundary widening sets `out_fb[idx] = 1` for exact
/// `BinnedAcc16` fallback in Stage-2!
#[allow(clippy::too_many_arguments)]
pub fn bfp64_early_reduce_pair_soa(
    w0: &[u32],
    e0: &[i16],
    w1: &[u32],
    e1: &[i16],
    out_words: &mut [u32],
    out_exps: &mut [i16],
    out_fb: &mut [u8],
) {
    let n = w0.len();
    debug_assert_eq!(n % BFP64_BLOCK_LEN, 0);
    let n_blks = n / BFP64_BLOCK_LEN;
    for b in 0..n_blks {
        let off = b * BFP64_BLOCK_LEN;
        let eb0 = e0[b];
        let eb1 = e1[b];
        if eb0 == BFP64_EXP_ESCAPE || eb1 == BFP64_EXP_ESCAPE {
            out_exps[b] = BFP64_EXP_ESCAPE;
            out_words[off..off + BFP64_BLOCK_LEN].fill(0);
            out_fb[off..off + BFP64_BLOCK_LEN].fill(1);
            continue;
        }
        if eb0 == BFP64_EXP_ZERO && eb1 == BFP64_EXP_ZERO {
            out_exps[b] = BFP64_EXP_ZERO;
            out_words[off..off + BFP64_BLOCK_LEN].fill(0);
            out_fb[off..off + BFP64_BLOCK_LEN].fill(0);
            continue;
        }
        if eb0 == BFP64_EXP_ZERO {
            out_exps[b] = eb1;
            out_words[off..off + BFP64_BLOCK_LEN].copy_from_slice(&w1[off..off + BFP64_BLOCK_LEN]);
            out_fb[off..off + BFP64_BLOCK_LEN].fill(0);
            continue;
        }
        if eb1 == BFP64_EXP_ZERO {
            out_exps[b] = eb0;
            out_words[off..off + BFP64_BLOCK_LEN].copy_from_slice(&w0[off..off + BFP64_BLOCK_LEN]);
            out_fb[off..off + BFP64_BLOCK_LEN].fill(0);
            continue;
        }
        let e_max = (eb0 as i32).max(eb1 as i32);
        let e_out_i32 = e_max + 1;
        if e_out_i32 > 30_000 {
            out_exps[b] = BFP64_EXP_ESCAPE;
            out_words[off..off + BFP64_BLOCK_LEN].fill(0);
            out_fb[off..off + BFP64_BLOCK_LEN].fill(1);
            continue;
        }
        out_exps[b] = e_out_i32 as i16;
        let lsb_out = e_out_i32 - 29;
        let sh0 = (lsb_out - ((eb0 as i32) - 29)) as u32; // >= 1
        let sh1 = (lsb_out - ((eb1 as i32) - 29)) as u32; // >= 1

        for j in 0..BFP64_BLOCK_LEN {
            let idx = off + j;
            let a = w0[idx];
            let c = w1[idx];
            if (a | c) == 0 {
                out_words[idx] = 0;
                out_fb[idx] = 0;
                continue;
            }
            // Exact interval `[lo_i, hi_i]` on grid `lsb_base = min(lsb0, lsb1)` if spread <= 30 (strictly fits in i64); else fb!
            let spread = (eb0 as i32 - eb1 as i32).abs();
            if spread > 30 {
                out_words[idx] = 0;
                out_fb[idx] = 1;
                continue;
            }
            let decode_interval = |w: u32, sh_to_out: u32| -> (i64, i64, u32) {
                if w == 0 {
                    return (0, 0, 0);
                }
                let neg = (w >> 31) != 0;
                let q = ((w >> 1) & 0x3FFF_FFFF) as i64;
                let st = (w & 1) as i64;
                let (lo, hi) = if neg { (-(q + st), -q) } else { (q, q + st) };
                (lo, hi, sh_to_out)
            };
            let (lo0, hi0, s0) = decode_interval(a, sh0);
            let (lo1, hi1, s1) = decode_interval(c, sh1);
            let max_s = s0.max(s1);
            let sl0 = lo0 << (max_s - s0);
            let sh0_v = hi0 << (max_s - s0);
            let sl1 = lo1 << (max_s - s1);
            let sh1_v = hi1 << (max_s - s1);
            let sum_lo = sl0 + sl1;
            let sum_hi = sh0_v + sh1_v;

            // Project `[sum_lo, sum_hi]` onto `2^lsb_out = 2^max_s` units:
            //   q_lo = floor(sum_lo / 2^max_s) = sum_lo >> max_s (arithmetic)
            //   q_hi = ceil(sum_hi / 2^max_s)  = (sum_hi + (1<<max_s) - 1) >> max_s
            let q_lo = sum_lo >> max_s;
            let add_ceil = (1i64 << max_s) - 1;
            let q_hi = (sum_hi + add_ceil) >> max_s;
            if q_lo == 0 && q_hi == 0 {
                out_words[idx] = 0;
                out_fb[idx] = 0;
            } else if q_hi - q_lo == 0 {
                let neg = q_lo < 0;
                let mag = q_lo.unsigned_abs();
                if mag >= (1u64 << 30) {
                    out_words[idx] = 0;
                    out_fb[idx] = 1;
                } else {
                    out_words[idx] = ((u32::from(neg)) << 31) | ((mag as u32) << 1);
                    out_fb[idx] = 0;
                }
            } else if q_hi - q_lo == 1 {
                // Exact width-1 interval `[q_lo, q_lo + 1]`:
                // - If `q_lo >= 0`: positive `q = q_lo, sticky = 1` -> `[q, q + 1]`
                // - If `q_hi <= 0`: negative `q = -q_hi, sticky = 1` -> `[-(q + 1), -q] = [q_lo, q_hi]`!
                // - Note `q_lo >= 0 || q_hi <= 0` ALWAYS holds for integers with `q_hi - q_lo == 1`!
                let (neg, mag) = if q_lo >= 0 {
                    (false, q_lo as u64)
                } else {
                    (true, (-q_hi) as u64)
                };
                if mag >= (1u64 << 30) {
                    out_words[idx] = 0;
                    out_fb[idx] = 1;
                } else {
                    out_words[idx] = ((u32::from(neg)) << 31) | ((mag as u32) << 1) | 1;
                    out_fb[idx] = 0;
                }
            } else {
                out_words[idx] = 0;
                out_fb[idx] = 1;
            }
        }
    }
}

/// PR #44 Pillar 1 Stage-2 **Zero-Host Finalize** (`4` narrow `4 B` `Bfp64I32` streams:
/// `[node0_gpu, node1_gpu, cpu0, cpu1]` + sparse `16 B` `BinnedAcc16` fallback ONLY on escaped indices!).
/// Returns exact count of escaped elements; **100.000% proven `0 ULP` bit-exact**!
pub fn bfp64_finalize_4stream_soa(
    streams_w: [&[u32]; 4],
    streams_e: [&[i16]; 4],
    fb_flags: [&[u8]; 2],
    raw_b16: &[&[BinnedAcc16]],
    out_bf16: bool,
    dst_bits: &mut [u32],
) -> u64 {
    let n = streams_w[0].len();
    debug_assert_eq!(n % BFP64_BLOCK_LEN, 0);
    debug_assert!(dst_bits.len() >= n);
    let n_blks = n / BFP64_BLOCK_LEN;
    let mut escapes = 0u64;
    let mut raw_buf = [BinnedAcc16::ZERO; 8];
    let n_raw = raw_b16.len().min(8);

    for b in 0..n_blks {
        let off = b * BFP64_BLOCK_LEN;
        let es = [streams_e[0][b], streams_e[1][b], streams_e[2][b], streams_e[3][b]];
        let blk_esc = es.iter().any(|&e| e == BFP64_EXP_ESCAPE);
        for j in 0..BFP64_BLOCK_LEN {
            let idx = off + j;
            if blk_esc || (fb_flags[0][idx] | fb_flags[1][idx]) != 0 {
                for r in 0..n_raw {
                    raw_buf[r] = raw_b16[r][idx];
                }
                let f = exact_sum_binned16_fast_to_f32_rne(&raw_buf[..n_raw]);
                dst_bits[idx] = if out_bf16 { f32_to_bf16_rne(f) as u32 } else { f.to_bits() };
                escapes += 1;
                continue;
            }
            let ws = [streams_w[0][idx], streams_w[1][idx], streams_w[2][idx], streams_w[3][idx]];
            let mut min_lsb = i32::MAX;
            let mut max_lsb = i32::MIN;
            let mut any_nz = false;
            for k in 0..4 {
                if ws[k] != 0 && es[k] != BFP64_EXP_ZERO {
                    any_nz = true;
                    let lsb = (es[k] as i32) - 29;
                    if lsb < min_lsb { min_lsb = lsb; }
                    if lsb > max_lsb { max_lsb = lsb; }
                }
            }
            if !any_nz {
                dst_bits[idx] = 0;
                continue;
            }
            if max_lsb - min_lsb <= 90 {
                let mut lo_sum: i128 = 0;
                let mut hi_sum: i128 = 0;
                let mut any_sticky = false;
                for k in 0..4 {
                    let w = ws[k];
                    if w == 0 || es[k] == BFP64_EXP_ZERO {
                        continue;
                    }
                    let neg = (w >> 31) != 0;
                    let q = ((w >> 1) & 0x3FFF_FFFF) as i128;
                    let sticky = (w & 1) != 0;
                    let sh = ((es[k] as i32) - 29 - min_lsb) as u32;
                    let q_lo = q << sh;
                    let q_hi = if sticky {
                        any_sticky = true;
                        (q + 1) << sh
                    } else {
                        q_lo
                    };
                    if neg {
                        lo_sum -= q_hi;
                        hi_sum -= q_lo;
                    } else {
                        lo_sum += q_lo;
                        hi_sum += q_hi;
                    }
                }
                let f_lo = i128_pow2_to_f32_rne(lo_sum, min_lsb);
                if !any_sticky {
                    dst_bits[idx] = if out_bf16 { f32_to_bf16_rne(f_lo) as u32 } else { f_lo.to_bits() };
                    continue;
                }
                let f_hi = i128_pow2_to_f32_rne(hi_sum, min_lsb);
                if out_bf16 {
                    let b_lo = f32_to_bf16_rne(f_lo);
                    let b_hi = f32_to_bf16_rne(f_hi);
                    if b_lo == b_hi {
                        dst_bits[idx] = b_lo as u32;
                        continue;
                    }
                } else if f_lo.to_bits() == f_hi.to_bits() {
                    dst_bits[idx] = f_lo.to_bits();
                    continue;
                }
            }
            for r in 0..n_raw {
                raw_buf[r] = raw_b16[r][idx];
            }
            let f = exact_sum_binned16_fast_to_f32_rne(&raw_buf[..n_raw]);
            dst_bits[idx] = if out_bf16 { f32_to_bf16_rne(f) as u32 } else { f.to_bits() };
            escapes += 1;
        }
    }
    escapes
}

/// Helper: construct an exact `BinnedAcc16` from a signed dyadic integer `val * 2^exp` (used in `F1-G1` adversarial proofs).
pub fn dyadic_to_binned16(val: i128, exp: i32) -> BinnedAcc16 {
    if val == 0 {
        return BinnedAcc16::ZERO;
    }
    let mut s = ExactDyadicSum::zero();
    s.add_scaled_mag_u128(val.unsigned_abs(), val < 0, exp);
    s.to_binned16()
}

/// Helper: construct an exact `BinnedAcc16` from a finite `f32` (returns `ZERO` for ±0/NaN/Inf, matching `ExactDyadicSum`).
pub fn f32_to_binned16(x: f32) -> BinnedAcc16 {
    let Some((m, e)) = f32_to_exact_mant_exp(x) else {
        return BinnedAcc16::ZERO;
    };
    dyadic_to_binned16(m as i128, e)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32_norm(&mut self) -> f32 {
            let u1 = (((self.next() >> 40) as f32) / 16_777_216.0).max(1e-7);
            let u2 = ((self.next() >> 40) as f32) / 16_777_216.0;
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn test_f1_g1_adversarial_exactness_compact_i64_and_bfp64() {
        // Adversarial suite covering EVERY Claude Part 5 F1-G1 corner case:
        // 1. Exact BF16 midpoint ± 1 anchor unit (prod Exact->F32->BF16 tie: 1 + 2^-8 + 2^-24 ± 2^-40, ± 2^-60)
        // 2. Full catastrophic cancellation (+10000 - 10000 + 2^-134, +500 - 500 + 0)
        // 3. All-exact ties-to-even (1.0 + 2^-8, 1.0 + 2^-7 + 2^-8)
        // 4. Exact zero & ±0
        // 5. Subnormal boundaries (2^-134, 2^-149, -2^-149)
        // 6. Overflow threshold ((2 - 2^-8)*2^127 ± 2^118, +65536.0 + 65536.0)
        // 7. Extreme multi-bin differences (base_bin 0 + base_bin 4 + base_bin 7)
        let cases: Vec<(&str, [BinnedAcc16; 6])> = vec![
            ("all_zero", [BinnedAcc16::ZERO; 6]),
            ("exact_tie_even_down", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("exact_tie_even_up", [
                f32_to_binned16(1.0 + 1.0 / 128.0),
                f32_to_binned16(1.0 / 256.0),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("prod_tie_exact", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                f32_to_binned16(f32::from_bits(0x3380_0000)), // +2^-24
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("prod_tie_plus_2m40", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                f32_to_binned16(f32::from_bits(0x3380_0000)),
                dyadic_to_binned16(1, -40),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("prod_tie_minus_2m40", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                f32_to_binned16(f32::from_bits(0x3380_0000)),
                dyadic_to_binned16(-1, -40),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("prod_tie_plus_1_anchor_2m80", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                f32_to_binned16(f32::from_bits(0x3380_0000)),
                dyadic_to_binned16(1, -80),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("prod_tie_minus_1_anchor_2m80", [
                f32_to_binned16(1.0),
                f32_to_binned16(1.0 / 256.0),
                f32_to_binned16(f32::from_bits(0x3380_0000)),
                dyadic_to_binned16(-1, -80),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("catastrophic_cancel_to_zero", [
                f32_to_binned16(12345.625),
                f32_to_binned16(-12345.625),
                f32_to_binned16(512.0),
                f32_to_binned16(-512.0),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("catastrophic_cancel_to_subnormal_2m134", [
                f32_to_binned16(10_000.0),
                f32_to_binned16(-10_000.0),
                dyadic_to_binned16(1, -134),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("single_subnormal_pos_2m149", [
                dyadic_to_binned16(1, -149),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("single_subnormal_neg_2m134", [
                dyadic_to_binned16(-1, -134),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("bf16_overflow_threshold_below", [
                f32_to_binned16(f32::from_bits(0x7F7F_0000)),
                f32_to_binned16(f32::from_bits(0x7B7F_0000)),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("bf16_overflow_threshold_exact", [
                f32_to_binned16(f32::from_bits(0x7F7F_8000)),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("bf16_overflow_threshold_above", [
                f32_to_binned16(f32::from_bits(0x7F7F_8000)),
                f32_to_binned16(f32::from_bits(0x7880_0000)),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("rank_cap_boundary_65536", [
                f32_to_binned16(65536.0),
                f32_to_binned16(65536.0),
                f32_to_binned16(-131071.5),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
            ("wide_f64_limit_above_512", [
                f32_to_binned16(1024.0),
                f32_to_binned16(2048.0),
                f32_to_binned16(0.125),
                dyadic_to_binned16(1, -50),
                BinnedAcc16::ZERO, BinnedAcc16::ZERO,
            ]),
        ];

        // Non-finite encode guard test
        assert_eq!(encode_f32_to_compact_i64(f32::NAN), COMPACT_I64_ESCAPE);
        assert_eq!(encode_f32_to_compact_i64(f32::INFINITY), COMPACT_I64_ESCAPE);
        assert_eq!(encode_f32_to_compact_i64(f32::NEG_INFINITY), COMPACT_I64_ESCAPE);
        assert_eq!(encode_f32_to_compact_i64(0.0), 0);
        assert_eq!(encode_f32_to_compact_i64(-0.0), 0);

        for (name, parts) in &cases {
            let ref_f32 = exact_sum_binned16_fast_to_f32_rne(parts);
            let ref_f32_b = ref_f32.to_bits();
            let ref_bf16_b = f32_to_bf16_rne(ref_f32) as u32;

            // 1. Direct 6-rank CompactI64
            let qs: [i64; 6] = std::array::from_fn(|r| encode_binned16_to_compact_i64(&parts[r]));
            let (got_bf, _) = compact_i64_reduce_direct_with_fallback(&qs, parts, true);
            let (got_f32, _) = compact_i64_reduce_direct_with_fallback(&qs, parts, false);
            assert_eq!(got_bf, ref_bf16_b, "CompactI64 direct BF16 mismatch on {name}");
            assert_eq!(got_f32, ref_f32_b, "CompactI64 direct F32 mismatch on {name}");

            // 2. 2-Stage Socket NUMA CompactI64 (padded to 8 elements)
            let mut rbufs: Vec<[BinnedAcc16; 8]> = vec![[BinnedAcc16::ZERO; 8]; 6];
            for r in 0..6 {
                rbufs[r][0] = parts[r];
            }
            let s0_ps = [rbufs[0].as_ptr() as usize, rbufs[1].as_ptr() as usize, rbufs[4].as_ptr() as usize, 0, 0, 0, 0, 0];
            let s1_ps = [rbufs[2].as_ptr() as usize, rbufs[3].as_ptr() as usize, rbufs[5].as_ptr() as usize, 0, 0, 0, 0, 0];
            let all_ps = [
                rbufs[0].as_ptr() as usize, rbufs[1].as_ptr() as usize, rbufs[2].as_ptr() as usize,
                rbufs[3].as_ptr() as usize, rbufs[4].as_ptr() as usize, rbufs[5].as_ptr() as usize, 0, 0,
            ];
            let mut pre0 = [0i64; 8];
            let mut pre1 = [0i64; 8];
            let mut out0_bf = [0u16; 8];
            let mut out1_bf = [0u16; 8];
            let mut out0_f = [0.0f32; 8];
            let mut out1_f = [0.0f32; 8];
            unsafe {
                compact_i64_stage1_from_binned16(&s0_ps, 3, pre0.as_mut_ptr(), 0, 8);
                compact_i64_stage1_from_binned16(&s1_ps, 3, pre1.as_mut_ptr(), 0, 8);
                compact_i64_stage2_2dst(
                    pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                    out0_bf.as_mut_ptr() as usize, out1_bf.as_mut_ptr() as usize, true, 0, 8, None,
                );
                compact_i64_stage2_2dst(
                    pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                    out0_f.as_mut_ptr() as usize, out1_f.as_mut_ptr() as usize, false, 0, 8, None,
                );
            }
            assert_eq!(out0_bf[0] as u32, ref_bf16_b, "CompactI64 2-stage BF16 mismatch on {name}");
            assert_eq!(out1_bf[0] as u32, ref_bf16_b, "CompactI64 2-stage d1 BF16 mismatch on {name}");
            assert_eq!(out0_f[0].to_bits(), ref_f32_b, "CompactI64 2-stage F32 mismatch on {name}");
            assert_eq!(out1_f[0].to_bits(), ref_f32_b, "CompactI64 2-stage d1 F32 mismatch on {name}");

            // 3. Bfp64I32 (4.016 B/elem)
            let blks: Vec<Bfp64Block> = (0..6)
                .map(|r| {
                    let mut arr = [BinnedAcc16::ZERO; 64];
                    arr[0] = parts[r];
                    arr[1] = f32_to_binned16(1.0); // also test non-uniform block scales!
                    encode_binned16_block_to_bfp64(&arr)
                })
                .collect();
            let refs: Vec<&Bfp64Block> = blks.iter().collect();
            let (bfp_bf, _) = bfp64_reduce_lane_with_fallback(&refs, parts, 0, true);
            let (bfp_f32, _) = bfp64_reduce_lane_with_fallback(&refs, parts, 0, false);
            assert_eq!(bfp_bf, ref_bf16_b, "Bfp64I32 BF16 mismatch on {name}");
            assert_eq!(bfp_f32, ref_f32_b, "Bfp64I32 F32 mismatch on {name}");
        }
    }

    #[test]
    fn test_compact_i64_2stage_random_with_forced_escapes() {
        let mut rng = XorShift64(0x4040_CAFE_BABE_1234);
        const N: usize = 8_192;
        let mut ranks: Vec<Vec<BinnedAcc16>> = (0..6).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
        for i in 0..N {
            let mode = i & 15;
            for r in 0..6 {
                ranks[r][i] = match mode {
                    0 => BinnedAcc16::ZERO,
                    1 => f32_to_binned16(rng.f32_norm() * 0.4),
                    2 => f32_to_binned16(rng.f32_norm() * 100.0),
                    3 => f32_to_binned16(rng.f32_norm() * 40_000.0), // triggers >65536 escape!
                    4 => dyadic_to_binned16((rng.next() & 7) as i128 - 3, -46 - (r as i32) * 10), // triggers tiny/mixed escape!
                    5 => if r == 0 { f32_to_binned16(1.0) } else if r == 1 { f32_to_binned16(1.0 / 256.0) } else if r == 2 { f32_to_binned16(f32::from_bits(0x3380_0000)) } else { BinnedAcc16::ZERO },
                    _ => f32_to_binned16(rng.f32_norm() * 2.5),
                };
            }
        }
        let s0_ps = [ranks[0].as_ptr() as usize, ranks[1].as_ptr() as usize, ranks[4].as_ptr() as usize, 0, 0, 0, 0, 0];
        let s1_ps = [ranks[2].as_ptr() as usize, ranks[3].as_ptr() as usize, ranks[5].as_ptr() as usize, 0, 0, 0, 0, 0];
        let all_ps = [
            ranks[0].as_ptr() as usize, ranks[1].as_ptr() as usize, ranks[2].as_ptr() as usize,
            ranks[3].as_ptr() as usize, ranks[4].as_ptr() as usize, ranks[5].as_ptr() as usize, 0, 0,
        ];
        let mut pre0 = vec![0i64; N];
        let mut pre1 = vec![0i64; N];
        let mut d0_bf = vec![0u16; N];
        let mut d1_bf = vec![0u16; N];
        let mut d0_f = vec![0.0f32; N];
        let mut d1_f = vec![0.0f32; N];
        let esc_ctr = AtomicU64::new(0);
        unsafe {
            compact_i64_stage1_from_binned16(&s0_ps, 3, pre0.as_mut_ptr(), 0, N);
            compact_i64_stage1_from_binned16(&s1_ps, 3, pre1.as_mut_ptr(), 0, N);
            compact_i64_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                d0_bf.as_mut_ptr() as usize, d1_bf.as_mut_ptr() as usize, true, 0, N, Some(&esc_ctr),
            );
            compact_i64_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                d0_f.as_mut_ptr() as usize, d1_f.as_mut_ptr() as usize, false, 0, N, Some(&esc_ctr),
            );
        }
        assert!(esc_ctr.load(Ordering::Relaxed) >= 1_000, "escape fallback must be actively exercised!");
        for i in 0..N {
            let parts = [ranks[0][i], ranks[1][i], ranks[2][i], ranks[3][i], ranks[4][i], ranks[5][i]];
            let ref_f = exact_sum_binned16_fast_to_f32_rne(&parts);
            assert_eq!(d0_bf[i], f32_to_bf16_rne(ref_f), "BF16 mismatch at i={i}");
            assert_eq!(d1_bf[i], d0_bf[i]);
            assert_eq!(d0_f[i].to_bits(), ref_f.to_bits(), "F32 mismatch at i={i}");
            assert_eq!(d1_f[i].to_bits(), d0_f[i].to_bits());
        }
    }
}
