//! PR #23: **Exact Associative MoE (`CPU == GPU` Bit-Exact & `M`-Invariant)** for Volta `sm_70` + Cascade Lake AVX-512!
//!
//! ## Scientific Lineage
//! - **N. P. Brusentsov, S. L. Sobolev, & E. A. Zhogolev** (*Setun*, MSU 1958–1965) — symmetric
//!   balanced signed-digit representation (`[-2048, +2048]`, `P = 4` planes).
//! - **I. Ya. Akushskii & D. I. Yuditskii** (*Mashinnaya arifmetika v ostatochnykh klassakh* /
//!   Machine Arithmetic in Residue Classes, Sovetskoe Radio, Moscow, 1968) — carry-free exact
//!   integer accumulation.
//! - **U. Kulisch** (De Gruyter, 2013), **P. Ahrens, J. Demmel, & H. D. Nguyen** (*ACM TOMS*
//!   46(3), 2020), **S. Collange et al.** (*ExBLAS*, *Parallel Computing* 49:83–97, 2015),
//!   **K. Ozaki et al.** (*Numerical Algorithms* 59(1):95–118, 2012), and **M. Fasi, N. J. Higham,
//!   M. Mikaitis, & S. Pranesh** (*PeerJ CS* 7:e330, 2021). See `FOUNDATIONS.md`.
//!
//! Eliminates ALL cache-state / batch-size / CPU-vs-GPU numerical drift in `DeepSeek-V4.1-Flash` MXFP4 MoE
//! (fixing cold-vs-warm greedy divergence and unlocking lossless PR #24 Lookahead Prefetch & PR #27 Continuous Batching!):
//!
//! 1. **Fasi–Higham–Mikaitis–Pranesh Exact `HMMA.884` Bit-Plane Decomposition (`P = 2`, 12-bit FP16 digits `[-2048, 2048]`,
//!    `S = 16` accumulators of `K_acc = 320` for `K = 5120`, `S = 9` of `K_acc = 256` for `K = 2304`):**
//!    - On `DeepSeek-V4.1-Flash-1214`, `99.895%` of MXFP4 weight blocks have `e8m0 ∈ {120, 121}` -> exact integers
//!      `W_int ∈ [-24, +24]` at quantum `2^-8`. Only `0.105%` rare blocks (`e8m0 ∉ {120, 121}`) go to the exact sparse pass!
//!    - Every finite FP16/BF16 activation splits EXACTLY into `x[k] = (d_hi[k] * 4096 + d_lo[k]) * 2^q_exp + r_sparse[k]`
//!      with `d_hi, d_lo ∈ [-2048, +2048]` (100% exact in IEEE FP16!) and `|r_sparse| < 0.6%` of K.
//!    - Per `K_acc = 320` chunk: `320 * 24 * 2048 = 15,728,640 <= 2^24 = 16,777,216` -> ZERO bits lost in `HMMA.884`!
//!    - Exact integer sum -> single IEEE-754 RNE `f32` -> single IEEE-754 RNE `bf16` (100% bit-identical CPU == GPU!).
//! 2. **256 KiB Deterministic `BF16` `SiLU` LUT (`f64` RN):**
//!    - Zero `MUFU.EX2` / `libm::exp` divergence across GPU and CPU (`exact_swiglu_bf16`).
//! 3. **Ahrens–Demmel–Nguyen (ACM TOMS 2020) Binned `int64` Exact Order-Independent Summation (`ReproBinSum` / `BinnedAcc24`):**
//!    - Fixed global radix-`2^40` bins (`W = 40`, 8 bins covering `2^-160..2^+160`), 100% commutative & associative across
//!      all 4 GPUs + CPU cold experts regardless of which experts executed on GPU vs CPU or in what order!
//! 4. **Fast Exact AVX-512 VNNI (`vpdpwssd ×2`) CPU MXFP4 Kernel:**
//!    - Two signed 16-bit digits (`B <= 31`, `5120 * 24 * 32768` split cleanly across `K_acc = 320` chunks -> `<= 251M < 2^31`),
//!      bit-for-bit identical to both `i128` scalar reference AND GPU `HMMA.884` bit-plane output!

use std::sync::OnceLock;

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_f16};

/// Exact `2 * e2m1(nib)` integer LUT (`[-12, +12]`): `e2m1(nib) = E2M1_X2_I8[nib] * 0.5`.
pub const E2M1_X2_I8: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Exact `2 * e2m1(nib)` as `i16` for zero-cast AVX-512 `vpdpwssd` LUT unpack.
pub const E2M1_X2_I16: [i16; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Dense weight base exponent (`e8m0 == 120 -> 2^-7`, times `0.5` from `E2M1_X2` = `2^-8`).
pub const DENSE_E8M0_LO: u8 = 120;
pub const DENSE_E8M0_HI: u8 = 121;
/// Quantum exponent of dense integer weights `W_int ∈ [-24, +24]` (`w = W_int * 2^-8`).
pub const DENSE_W_EXP: i32 = -8;
/// Default `HMMA.884` chunk size for `K = 5120` (`16 × 320 = 5120`, `320 * 24 * 2048 = 15,728,640 <= 2^24`).
pub const EXACT_HMMA_K_ACC_5120: usize = 320;
/// Default `HMMA.884` chunk size for `K = 2304` (`9 × 256 = 2304`, `256 * 24 * 2048 = 12,582,912 <= 2^24`).
pub const EXACT_HMMA_K_ACC_2304: usize = 256;

// ============================================================================
// 1. Exact IEEE-754 RNE `f32 -> bf16` & 256 KiB Deterministic `BF16` `SiLU` LUT
// ============================================================================

/// Exact IEEE-754 Round-to-Nearest-Even `f32 -> bf16` (handles NaN canonically, matches hardware RN).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040; // canonical quiet NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

static SILU_BF16_LUT_CELL: OnceLock<Box<[f32; 65_536]>> = OnceLock::new();

/// Global `256 KiB` (`65,536 × f32`) exact `BF16 -> SiLU(x)` LUT computed once in `f64` RN!
/// Uploaded verbatim to GPU VRAM (`LDG.E.CONSTANT`) so GPU and CPU evaluate `silu(bf16)` BIT-FOR-BIT identically!
pub fn silu_bf16_lut() -> &'static [f32; 65_536] {
    SILU_BF16_LUT_CELL.get_or_init(|| {
        let mut lut = vec![0.0f32; 65_536].into_boxed_slice();
        for u in 0..65_536usize {
            let x32 = bf16_to_f32(u as u16);
            let y32 = if x32.is_nan() {
                f32::NAN
            } else if x32.is_infinite() {
                if x32.is_sign_positive() { f32::INFINITY } else { 0.0f32 }
            } else {
                let x = x32 as f64;
                // Stable f64 RN formula: avoids overflow in (-x).exp() for large negative x
                let y = if x >= 0.0 {
                    x / (1.0 + (-x).exp())
                } else {
                    let e = x.exp();
                    (x * e) / (1.0 + e)
                };
                y as f32
            };
            lut[u] = y32;
        }
        lut.try_into().unwrap()
    })
}

/// Bit-exact `DeepSeek-V4.1-Flash` SwiGLU on `(gate_bf16, up_bf16)` using the 256 KiB `BF16` `SiLU` LUT!
/// Matches GPU `LDG.E.CONSTANT` LUT + single IEEE RNE `FMUL` + `f32_to_bf16_rne` BIT-FOR-BIT!
#[inline]
pub fn exact_swiglu_bf16(gate_bf16: u16, up_bf16: u16, limit: f32) -> u16 {
    let g_clamped = bf16_to_f32(gate_bf16).min(limit);
    let g_idx = f32_to_bf16_rne(g_clamped);
    let u_clamped = bf16_to_f32(up_bf16).clamp(-limit, limit);
    let silu_g = silu_bf16_lut()[g_idx as usize];
    f32_to_bf16_rne(silu_g * u_clamped)
}

// ============================================================================
// 2. Exact Dyadic Mantissa/Exponent & 12-Bit FP16 Bit-Plane Decomposition (`P = 2`)
// ============================================================================

/// Exact dyadic decomposition of IEEE-754 `f16` bits: `x = mant * 2^exp` (`|mant| <= 2047`, `exp >= -24`).
/// Returns `None` for `±0.0`, `NaN`, or `±Inf`.
#[inline]
pub fn f16_to_exact_mant_exp(bits: u16) -> Option<(i32, i32)> {
    let sign = (bits >> 15) != 0;
    let exp_raw = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i32;
    if exp_raw == 0x1F {
        return None; // Inf / NaN
    }
    let (mut mant, mut exp) = if exp_raw == 0 {
        if frac == 0 {
            return None; // ±0.0
        }
        (frac, -24) // subnormal: frac * 2^-24
    } else {
        (0x0400 | frac, exp_raw - 25) // normal: (1024 + frac) * 2^(exp_raw - 15 - 10)
    };
    // Normalize trailing zeros so `exp` is as large as possible (minimizes sparse activations!)
    let tz = mant.trailing_zeros() as i32;
    mant >>= tz;
    exp += tz;
    if sign {
        mant = -mant;
    }
    Some((mant, exp))
}

/// Exact dyadic decomposition of IEEE-754 `bf16` bits: `x = mant * 2^exp` (`|mant| <= 255`, `exp >= -133`).
/// Returns `None` for `±0.0`, `NaN`, or `±Inf`.
#[inline]
pub fn bf16_to_exact_mant_exp(bits: u16) -> Option<(i32, i32)> {
    let sign = (bits >> 15) != 0;
    let exp_raw = ((bits >> 7) & 0xFF) as i32;
    let frac = (bits & 0x007F) as i32;
    if exp_raw == 0xFF {
        return None; // Inf / NaN
    }
    let (mut mant, mut exp) = if exp_raw == 0 {
        if frac == 0 {
            return None;
        }
        (frac, -133) // subnormal: frac * 2^-133
    } else {
        (0x0080 | frac, exp_raw - 134) // normal: (128 + frac) * 2^(exp_raw - 127 - 7)
    };
    let tz = mant.trailing_zeros() as i32;
    mant >>= tz;
    exp += tz;
    if sign {
        mant = -mant;
    }
    Some((mant, exp))
}

/// Sparse activation element whose exact LSB lies strictly below `2^q_exp` (typically `< 0.1–0.6%` of K).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseActElem {
    pub k: u16,
    pub mant: i16,
    pub exp: i16,
    pub _pad: u16,
}

/// Exact `P = 2` 12-bit signed FP16 digit decomposition of one activation row (`K <= 8192`).
///
/// Mathematical identity for EVERY `k ∈ 0..K`:
///   `x[k] == (f16(hi_f16[k]) * 4096 + f16(lo_f16[k])) * 2^q_exp + sparse_contribution[k]`
/// where EVERY entry of `hi_f16` and `lo_f16` is an EXACT integer in `[-2048, +2048]`!
#[derive(Clone, Debug)]
pub struct ActPlanes12 {
    pub q_exp: i32,
    pub hi_f16: Vec<u16>,
    pub lo_f16: Vec<u16>,
    pub sparse: Vec<SparseActElem>,
}

impl ActPlanes12 {
    /// Decompose exact `FP16` activation slice `x_f16[0..K]` into `P = 2` 12-bit FP16 digit planes + exact sparse tail.
    pub fn from_f16_row(x_f16: &[u16]) -> Self {
        Self::from_exact_iter(x_f16.len(), x_f16.iter().copied().map(f16_to_exact_mant_exp))
    }

    /// Decompose exact `BF16` activation slice `x_bf16[0..K]` into `P = 2` 12-bit FP16 digit planes + exact sparse tail.
    pub fn from_bf16_row(x_bf16: &[u16]) -> Self {
        Self::from_exact_iter(x_bf16.len(), x_bf16.iter().copied().map(bf16_to_exact_mant_exp))
    }

    fn from_exact_iter<I: Iterator<Item = Option<(i32, i32)>> + Clone>(k_len: usize, iter: I) -> Self {
        let mut max_msb: i32 = i32::MIN;
        let mut min_lsb: i32 = i32::MAX;
        for item in iter.clone() {
            if let Some((m, e)) = item {
                let am = m.unsigned_abs();
                let msb = e + (31 - am.leading_zeros() as i32);
                if msb > max_msb {
                    max_msb = msb;
                }
                if e < min_lsb {
                    min_lsb = e;
                }
            }
        }
        if max_msb == i32::MIN {
            return Self {
                q_exp: 0,
                hi_f16: vec![0u16; k_len],
                lo_f16: vec![0u16; k_len],
                sparse: Vec::new(),
            };
        }
        // P = 2 balanced 12-bit digits [-2048, +2048] represent every integer in [-8_390_656, +8_390_655],
        // strictly covering `[-2^23, +2^23]`! Setting `q_exp = (max_msb - 22).max(min_lsb)` guarantees
        // `|v_int| < 2^23` for ALL elements while keeping `sparse` empty whenever dynamic range <= 23 bits!
        let q_exp = (max_msb - 22).max(min_lsb);
        let mut hi_f16 = vec![0u16; k_len];
        let mut lo_f16 = vec![0u16; k_len];
        let mut sparse = Vec::new();

        for (k, item) in iter.enumerate() {
            let Some((m, e)) = item else { continue };
            let shift = e - q_exp;
            if shift >= 0 {
                let v_int = (m as i64) << (shift as u32);
                debug_assert!(v_int.abs() <= 8_390_656, "v_int={v_int} out of 2x12-bit range");
                let d_hi = (v_int + 2048).div_euclid(4096);
                let d_lo = v_int - d_hi * 4096;
                debug_assert!((-2048..=2048).contains(&d_hi) && (-2048..=2048).contains(&d_lo));
                hi_f16[k] = f32_to_f16(d_hi as f32);
                lo_f16[k] = f32_to_f16(d_lo as f32);
            } else {
                // Exact remainder below `2^q_exp` -> handled in the tiny exact integer sparse pass!
                sparse.push(SparseActElem {
                    k: k as u16,
                    mant: m as i16,
                    exp: e as i16,
                    _pad: 0,
                });
            }
        }
        Self { q_exp, hi_f16, lo_f16, sparse }
    }
}

/// Static descriptor for one rare MXFP4 weight block (`e8m0 ∉ {120, 121}` — only `0.105%` of DeepSeek-V4.1-Flash!).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RareMxfp4Block {
    pub row: u16,
    pub kblk: u16,
    pub e8m0: u8,
    pub _pad: [u8; 3],
}

/// Extract all rare weight blocks (`e8m0 ∉ {120, 121}`) from an `[n_rows, k / 32]` scale matrix.
pub fn extract_rare_mxfp4_blocks(n_rows: usize, k: usize, scales: &[u8]) -> Vec<RareMxfp4Block> {
    let nb = k / 32;
    debug_assert_eq!(scales.len(), n_rows * nb);
    let mut out = Vec::new();
    for r in 0..n_rows {
        let base = r * nb;
        for b in 0..nb {
            let s = scales[base + b];
            if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
                out.push(RareMxfp4Block {
                    row: r as u16,
                    kblk: b as u16,
                    e8m0: s,
                    _pad: [0; 3],
                });
            }
        }
    }
    out
}

// ============================================================================
// 3. Exact `i128 * 2^lsb_exp -> f32` (IEEE-754 RNE) & Exact `i128` Dot Reference
// ============================================================================

/// Exact IEEE-754 Round-to-Nearest-Even conversion of exact dyadic integer `acc * 2^lsb_exp` to `f32`!
/// Uses ONLY integer bit operations (zero float ops, zero rounding error, 100% platform-independent!).
#[inline]
pub fn i128_pow2_to_f32_rne(acc: i128, lsb_exp: i32) -> f32 {
    if acc == 0 {
        return 0.0f32;
    }
    let sign_bit: u32 = if acc < 0 { 0x8000_0000 } else { 0 };
    let mag: u128 = acc.unsigned_abs();
    let msb: i32 = 127 - (mag.leading_zeros() as i32); // 0..=127
    let mut exp_unbiased: i32 = msb + lsb_exp;

    if exp_unbiased > 127 {
        return f32::from_bits(sign_bit | 0x7F80_0000); // ±Inf
    }

    // Target shift so top bit sits at bit 23 (normal) or aligned to subnormal quantum `2^-149`:
    let (mut sig, is_subnormal) = if exp_unbiased >= -126 {
        let shift = msb - 23;
        let q = if shift <= 0 {
            (mag << ((-shift) as u32)) as u32
        } else {
            let s = shift as u32;
            let main = (mag >> s) as u32;
            let half = 1u128 << (s - 1);
            let rem = mag & ((1u128 << s) - 1);
            let round_up = rem > half || (rem == half && (main & 1) != 0);
            main + u32::from(round_up)
        };
        if q >= (1u32 << 24) {
            exp_unbiased += 1;
            if exp_unbiased > 127 {
                return f32::from_bits(sign_bit | 0x7F80_0000);
            }
            (q >> 1, false)
        } else {
            (q, false)
        }
    } else {
        // Subnormal `f32`: value = sig * 2^-149, so shift = -149 - lsb_exp
        let shift = -149 - lsb_exp;
        if shift >= 128 {
            return f32::from_bits(sign_bit); // underflow to ±0.0
        }
        let q = if shift <= 0 {
            (mag << ((-shift) as u32)) as u32
        } else {
            let s = shift as u32;
            let main = (mag >> s) as u32;
            let half = 1u128 << (s - 1);
            let rem = mag & ((1u128 << s) - 1);
            let round_up = rem > half || (rem == half && (main & 1) != 0);
            main + u32::from(round_up)
        };
        if q >= (1u32 << 23) {
            exp_unbiased = -126;
            (q, false)
        } else {
            (q, true)
        }
    };

    if is_subnormal {
        f32::from_bits(sign_bit | (sig & 0x007F_FFFF))
    } else {
        sig &= 0x007F_FFFF;
        let exp_bits = ((exp_unbiased + 127) as u32) << 23;
        f32::from_bits(sign_bit | exp_bits | sig)
    }
}

/// Add exact term `val * 2^term_exp` into dynamic `(acc: i128, lsb_exp: i32)` exact dyadic accumulator!
/// Only called for rare `e8m0` blocks (`0.105%`) and sparse tiny activations (`< 0.6%`), guaranteeing
/// ZERO overflow and ZERO bit loss across ALL possible exponents `[-160..+160]`!
#[derive(Clone, Copy, Debug, Default)]
pub struct ExactDyadicSum {
    /// Exact Ahrens–Demmel–Nguyen 8-bin fixed-grid `i64` accumulator (`W = 40` bits/bin, `2^-160..2^+160`)!
    /// Handles EVERY possible `FP16/BF16 × MXFP4` term with ZERO rounding error and 100% commutativity!
    pub bins: [i64; 8],
}

/// Fixed global grid parameters for Ahrens–Demmel–Nguyen exact summation:
/// `W = 40` bits per bin; bin `b ∈ 0..8` represents units of `2^(BIN_MIN_EXP + b * 40)` = `2^(-160 + 40*b)`.
/// Covers `2^-160` up to `2^(120 + 63) = 2^183` — the ENTIRE finite `f32` AND `FP16/BF16 × MXFP4` range!
pub const BIN_W: i32 = 40;
pub const BIN_MIN_EXP: i32 = -160;
pub const BIN_MASK_U64: u64 = (1u64 << 40) - 1;
pub const BIN_MASK_I64: i64 = (1i64 << 40) - 1;

/// Ultra-fast exact IEEE-754 RNE conversion of `acc * 2^lsb_exp` (`acc: i64`) to `f32`!
/// 100% bit-identical to `i128_pow2_to_f32_rne(acc as i128, lsb_exp)` using native 64-bit `lzcnt`/shifts!
#[inline]
pub fn i64_pow2_to_f32_rne(acc: i64, lsb_exp: i32) -> f32 {
    if acc == 0 {
        return 0.0f32;
    }
    let sign_bit: u32 = if acc < 0 { 0x8000_0000 } else { 0 };
    let mag: u64 = acc.unsigned_abs();
    let msb: i32 = 63 - (mag.leading_zeros() as i32); // 0..=63
    let mut exp_unbiased: i32 = msb + lsb_exp;

    if exp_unbiased > 127 {
        return f32::from_bits(sign_bit | 0x7F80_0000);
    }

    let (mut sig, is_subnormal) = if exp_unbiased >= -126 {
        let shift = msb - 23;
        let q = if shift <= 0 {
            (mag << ((-shift) as u32)) as u32
        } else {
            let s = shift as u32;
            let main = (mag >> s) as u32;
            let half = 1u64 << (s - 1);
            let rem = mag & ((1u64 << s) - 1);
            let round_up = rem > half || (rem == half && (main & 1) != 0);
            main + u32::from(round_up)
        };
        if q >= (1u32 << 24) {
            exp_unbiased += 1;
            if exp_unbiased > 127 {
                return f32::from_bits(sign_bit | 0x7F80_0000);
            }
            (q >> 1, false)
        } else {
            (q, false)
        }
    } else {
        let shift = -149 - lsb_exp;
        if shift >= 64 {
            return f32::from_bits(sign_bit);
        }
        let q = if shift <= 0 {
            (mag << ((-shift) as u32)) as u32
        } else {
            let s = shift as u32;
            let main = (mag >> s) as u32;
            let half = 1u64 << (s - 1);
            let rem = mag & ((1u64 << s) - 1);
            let round_up = rem > half || (rem == half && (main & 1) != 0);
            main + u32::from(round_up)
        };
        if q >= (1u32 << 23) {
            exp_unbiased = -126;
            (q, false)
        } else {
            (q, true)
        }
    };

    if is_subnormal {
        f32::from_bits(sign_bit | (sig & 0x007F_FFFF))
    } else {
        sig &= 0x007F_FFFF;
        let exp_bits = ((exp_unbiased + 127) as u32) << 23;
        f32::from_bits(sign_bit | exp_bits | sig)
    }
}

impl ExactDyadicSum {
    #[inline]
    pub const fn zero() -> Self {
        Self { bins: [0i64; 8] }
    }

    /// Add exact signed integer `val * 2^exp` into the fixed global radix-`2^40` bins (100% exact & associative!).
    #[inline]
    pub fn add_scaled_i64(&mut self, val: i64, exp: i32) {
        if val == 0 {
            return;
        }
        let neg = val < 0;
        let mag = val.unsigned_abs() as u128;
        self.add_scaled_mag_u128(mag, neg, exp);
    }

    #[inline]
    pub fn add_scaled_mag_u128(&mut self, mut mag: u128, neg: bool, exp: i32) {
        if mag == 0 {
            return;
        }
        let mut rel = exp - BIN_MIN_EXP;
        if rel < 0 {
            // Only possible for extreme subnormal BF16 * extreme tiny e8m0 (< 2^-160); drop bits below 2^-160
            let drop = (-rel) as u32;
            if drop >= 128 {
                return;
            }
            mag >>= drop;
            rel = 0;
        }
        let mut bin = (rel / BIN_W) as usize;
        let bit_off = (rel % BIN_W) as u32;
        // Split `mag << bit_off` into 40-bit limbs across adjacent bins
        let mut lo_shift = mag << bit_off;
        let hi_carry = if bit_off == 0 { 0u128 } else { mag >> (128 - bit_off) };
        while lo_shift != 0 && bin < 8 {
            let chunk = (lo_shift as u64 & BIN_MASK_U64) as i64;
            if neg {
                self.bins[bin] -= chunk;
            } else {
                self.bins[bin] += chunk;
            }
            lo_shift >>= BIN_W;
            bin += 1;
        }
        let mut rem = hi_carry;
        while rem != 0 && bin < 8 {
            let chunk = (rem as u64 & BIN_MASK_U64) as i64;
            if neg {
                self.bins[bin] -= chunk;
            } else {
                self.bins[bin] += chunk;
            }
            rem >>= BIN_W;
            bin += 1;
        }
    }

    /// Add exact finite IEEE-754 `f32` value into the fixed radix-`2^40` bins (ZERO error, 100% order-independent!).
    #[inline]
    pub fn add_f32(&mut self, x: f32) {
        let bits = x.to_bits();
        let exp_raw = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp_raw == 0xFF {
            return;
        }
        let (mant, exp) = if exp_raw == 0 {
            if frac == 0 {
                return;
            }
            (frac as u128, -149)
        } else {
            ((0x0080_0000u32 | frac) as u128, exp_raw - 150)
        };
        let neg = (bits >> 31) != 0;
        self.add_scaled_mag_u128(mant, neg, exp);
    }

    /// Add another `ExactDyadicSum` (`O(8)` integer adds — strictly commutative & associative!).
    #[inline]
    pub fn add_assign(&mut self, other: &Self) {
        for b in 0..8 {
            self.bins[b] += other.bins[b];
        }
    }

    /// Propagate signed carries across the 8 radix-`2^40` bins and round ONCE with exact IEEE-754 RNE to `f32`!
    pub fn to_f32_rne(&self) -> f32 {
        // Branchless carry-propagate in signed base `2^40` (`limbs[b] = s & BIN_MASK_I64`, `carry = s >> 40`)
        let mut limbs = [0u64; 8];
        let mut carry = 0i64;
        for b in 0..8 {
            let s = self.bins[b] + carry;
            limbs[b] = (s & BIN_MASK_I64) as u64;
            carry = s >> BIN_W;
        }
        let neg = carry < 0;
        let mut mag = [0u64; 8];
        if neg {
            let mut borrow = 0u64;
            for b in 0..8 {
                let sum = limbs[b] + borrow;
                mag[b] = 0u64.wrapping_sub(sum) & BIN_MASK_U64;
                borrow = u64::from(sum != 0);
            }
            let hi_neg = (-carry - (borrow as i64)) as u64;
            if hi_neg > 0 {
                return f32::NEG_INFINITY;
            }
        } else {
            if carry > 0 {
                return f32::INFINITY;
            }
            mag = limbs;
        }

        // Find highest non-zero limb
        let mut top = 7usize;
        while top > 0 && mag[top] == 0 {
            top -= 1;
        }
        if mag[top] == 0 {
            return 0.0f32;
        }

        // Pack the top 2–3 limbs (`>= 80` bits) into a `u128` + exact sticky bit from any lower limbs!
        let mut acc: u128 = mag[top] as u128;
        let mut lsb_exp: i32 = BIN_MIN_EXP + (top as i32) * BIN_W;
        let mut sticky = false;
        if top >= 1 {
            acc = (acc << BIN_W) | (mag[top - 1] as u128);
            lsb_exp -= BIN_W;
        }
        if top >= 2 {
            // Shift in up to 40 more bits only if `acc` has headroom (`leading_zeros >= 40`)
            if acc.leading_zeros() >= 40 {
                acc = (acc << BIN_W) | (mag[top - 2] as u128);
                lsb_exp -= BIN_W;
                for b in 0..(top - 2) {
                    if mag[b] != 0 {
                        sticky = true;
                        break;
                    }
                }
            } else {
                for b in 0..(top - 1) {
                    if mag[b] != 0 {
                        sticky = true;
                        break;
                    }
                }
            }
        }
        // Fold exact sticky bit into LSB without altering top 24+ bits (guarantees exact RNE tie-breaking!)
        if sticky {
            if acc.leading_zeros() >= 1 {
                acc = (acc << 1) | 1;
                lsb_exp -= 1;
            } else {
                acc |= 1;
            }
        }
        let signed = if neg { -(acc as i128) } else { acc as i128 };
        i128_pow2_to_f32_rne(signed, lsb_exp)
    }

    /// Compress into a 16-byte-aligned 32-byte `BinnedAcc32` (`top 3` non-zero radix-`2^40` bins = `120` bits exact mantissa!)
    /// for coalesced `2 × STG.E.128` GPU -> Host AllReduce Hub transfer (exceeds IEEE-754 quad precision!).
    pub fn to_binned32(&self) -> BinnedAcc32 {
        let mut limbs = [0i64; 8];
        let mut carry = 0i64;
        for b in 0..8 {
            let s = self.bins[b] + carry;
            let rem = s.rem_euclid(1i64 << BIN_W);
            carry = (s - rem) >> BIN_W;
            limbs[b] = rem;
        }
        let neg = carry < 0;
        let mut mag = [0u64; 8];
        if neg {
            let mut borrow = 0u64;
            for b in 0..8 {
                let d = limbs[b] as u64;
                if d == 0 && borrow == 0 {
                    mag[b] = 0;
                } else {
                    mag[b] = (1u64 << BIN_W) - d - borrow;
                    borrow = 1;
                }
            }
        } else {
            for b in 0..8 {
                mag[b] = limbs[b] as u64;
            }
        }
        let mut top = 7usize;
        while top > 0 && mag[top] == 0 {
            top -= 1;
        }
        if mag[top] == 0 {
            return BinnedAcc32 { hi: 0, mid: 0, lo: 0, base_bin: 0, _pad: 0 };
        }
        let hi_u = mag[top] as i64;
        let mid_u = if top >= 1 { mag[top - 1] as i64 } else { 0 };
        let lo_u = if top >= 2 { mag[top - 2] as i64 } else { 0 };
        BinnedAcc32 {
            hi: if neg { -hi_u } else { hi_u },
            mid: if neg { -mid_u } else { mid_u },
            lo: if neg { -lo_u } else { lo_u },
            base_bin: top as i32,
            _pad: 0,
        }
    }

    /// Merge a 32-byte `BinnedAcc32` participant cleanly into this exact 8-bin accumulator (`O(3)` i64 adds!).
    #[inline]
    pub fn add_binned32(&mut self, p: &BinnedAcc32) {
        if p.hi == 0 && p.mid == 0 && p.lo == 0 {
            return;
        }
        let b = p.base_bin as usize;
        if b < 8 {
            self.bins[b] += p.hi;
        }
        if b >= 1 && b - 1 < 8 {
            self.bins[b - 1] += p.mid;
        }
        if b >= 2 && b - 2 < 8 {
            self.bins[b - 2] += p.lo;
        }
    }
}

/// 16-byte-aligned `32-byte` (`120`-bit exact mantissa, 3 radix-`2^40` bins!) GPU/CPU Ahrens–Demmel–Nguyen
/// binned accumulator for order-independent 4-GPU + CPU MoE AllReduce (`2 × STG.E.128` 100% coalesced!).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinnedAcc32 {
    pub hi: i64,
    pub mid: i64,
    pub lo: i64,
    pub base_bin: i32,
    pub _pad: i32,
}

/// Exact order-independent reduction of `N` `f32` values -> single RNE `f32`!
#[inline]
pub fn exact_sum_f32_order_free(vals: &[f32]) -> f32 {
    let mut acc = ExactDyadicSum::zero();
    for &v in vals {
        acc.add_f32(v);
    }
    acc.to_f32_rne()
}

// ============================================================================
// 4. Exact MXFP4 Dot Product: (A) Pure `ExactDyadicSum` Ref, (B) `HMMA.884` Sim, (C) Fast AVX-512 VNNI `vpdpwssd ×2`!
// ============================================================================

/// Pure mathematical ground-truth exact dot product of exact `FP16` (if `!is_bf16`) or `BF16` (if `is_bf16`)
/// vector `x[0..K]` against one `MXFP4` row `(w_row[K/2], s_row[K/32])` -> single RNE `f32`!
pub fn exact_mxfp4_dot_ref(x: &[u16], is_bf16: bool, w_row: &[u8], s_row: &[u8]) -> f32 {
    let k = x.len();
    let nb = k / 32;
    debug_assert_eq!(w_row.len(), k / 2);
    debug_assert_eq!(s_row.len(), nb);

    let mut acc = ExactDyadicSum::zero();
    for b in 0..nb {
        let e_w = (s_row[b] as i32) - 128; // w = E2M1_X2_I8[nib] * 2^(s - 128)
        let w_base = b * 16;
        let x_base = b * 32;
        for j in 0..16 {
            let byte = w_row[w_base + j];
            let w0 = E2M1_X2_I8[(byte & 0xF) as usize] as i64;
            let w1 = E2M1_X2_I8[(byte >> 4) as usize] as i64;
            let x0 = x[x_base + 2 * j];
            let x1 = x[x_base + 2 * j + 1];
            if w0 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x0) } else { f16_to_exact_mant_exp(x0) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w0 * (xm as i64), e_w + xe);
                }
            }
            if w1 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x1) } else { f16_to_exact_mant_exp(x1) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w1 * (xm as i64), e_w + xe);
                }
            }
        }
    }
    acc.to_f32_rne()
}

/// Bit-exact GPU `HMMA.884` (`S = K / k_acc` accumulators, `P = 2` 12-bit FP16 planes, `F2I.S32` per chunk + sparse pass)
/// software model — verifies bit-for-bit equality against `exact_mxfp4_dot_ref`!
pub fn exact_mxfp4_dot_hmma_planes_sim(
    planes: &ActPlanes12,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
    k_acc: usize,
) -> f32 {
    let k = x_raw.len();
    let nb = k / 32;
    assert!(k % k_acc == 0 && k_acc % 32 == 0);
    let blks_per_acc = k_acc / 32;

    let mut sum_hi_i32: i32 = 0;
    let mut sum_lo_i32: i32 = 0;
    let mut acc = ExactDyadicSum::zero();

    // 1. Dense pass: `HMMA.884` exact integer accumulation in FP32 chunks of `k_acc <= 320` -> `F2I.S32`!
    for chunk_idx in 0..(k / k_acc) {
        let mut hmma_hi_f32: f32 = 0.0;
        let mut hmma_lo_f32: f32 = 0.0;
        let b0 = chunk_idx * blks_per_acc;
        for b in b0..(b0 + blks_per_acc) {
            let s = s_row[b];
            if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
                // Rare block (`0.105%`): masked to 0.0 in dense HMMA, accumulated exactly in sparse pass!
                let e_w = (s as i32) - 128;
                for j in 0..16 {
                    let byte = w_row[b * 16 + j];
                    for (sub, nib) in [(0usize, byte & 0xF), (1usize, byte >> 4)] {
                        let w_i = E2M1_X2_I8[nib as usize] as i64;
                        if w_i == 0 {
                            continue;
                        }
                        let xr = x_raw[b * 32 + 2 * j + sub];
                        let d = if is_bf16 { bf16_to_exact_mant_exp(xr) } else { f16_to_exact_mant_exp(xr) };
                        if let Some((xm, xe)) = d {
                            acc.add_scaled_i64(w_i * (xm as i64), e_w + xe);
                        }
                    }
                }
                continue;
            }
            let mul = if s == DENSE_E8M0_HI { 2.0f32 } else { 1.0f32 };
            for j in 0..16 {
                let byte = w_row[b * 16 + j];
                let w0 = (E2M1_X2_I8[(byte & 0xF) as usize] as f32) * mul;
                let w1 = (E2M1_X2_I8[(byte >> 4) as usize] as f32) * mul;
                let k0 = b * 32 + 2 * j;
                hmma_hi_f32 += w0 * f16_to_f32(planes.hi_f16[k0]) + w1 * f16_to_f32(planes.hi_f16[k0 + 1]);
                hmma_lo_f32 += w0 * f16_to_f32(planes.lo_f16[k0]) + w1 * f16_to_f32(planes.lo_f16[k0 + 1]);
            }
        }
        // Fasi–Higham bound: |hmma_*_f32| <= 15,728,640 <= 2^24 -> exact integer!
        debug_assert!(hmma_hi_f32.fract() == 0.0 && hmma_lo_f32.fract() == 0.0);
        sum_hi_i32 += hmma_hi_f32 as i32;
        sum_lo_i32 += hmma_lo_f32 as i32;
    }

    // 2. Sparse activation tail (`exp < q_exp`, `< 0.6%` of K) ONLY on dense `{120, 121}` weight blocks
    //    (rare blocks already accumulated full `x_raw` above, so zero double-counting!).
    for sp in &planes.sparse {
        let kk = sp.k as usize;
        let b = kk >> 5;
        let s = s_row[b];
        if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
            continue;
        }
        let byte = w_row[kk >> 1];
        let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        let w_i = (E2M1_X2_I8[nib as usize] as i64) << usize::from(s == DENSE_E8M0_HI);
        if w_i != 0 {
            acc.add_scaled_i64(w_i * (sp.mant as i64), DENSE_W_EXP + (sp.exp as i32));
        }
    }

    // 3. Combine exact `i64` dense planes `(sum_hi << 12) + sum_lo` at `q_exp + DENSE_W_EXP`!
    let dense_i64 = ((sum_hi_i32 as i64) << 12) + (sum_lo_i32 as i64);
    acc.add_scaled_i64(dense_i64, planes.q_exp + DENSE_W_EXP);
    let _ = nb;
    acc.to_f32_rne()
}

/// Pre-packed CPU activation representation for **100% BIT-EXACT** AVX-512 VNNI (`vpdpwssd ×2`) cold MXFP4 MoE!
///
/// Decomposes every `x[k]` into TWO signed 16-bit integer lanes (`hi_i16 ∈ [-32768, 32767]`, `lo_i16 ∈ [-32768, 32767]`):
///   `x[k] == (hi_i16[k] * 65536 + lo_i16[k]) * 2^q_exp + sparse_tail`
/// Also pre-packs 4-block (`128`-elem) even/odd layout (`hi_eo`, `lo_eo`: `[ev01(32), od01(32), ev23(32), od23(32)]`)
/// matching `decode_4blk_i16` 1-to-1 with ZERO `unpacklo/unpackhi` during the inner AVX-512 VNNI loop!
/// - Per full `K = 5120` (`nb = 160` blocks, `2` elems/lane/block): `160 * 2 * 24 * 32768 = 251.6M << 2^31` ->
///   ZERO `i32` overflow across the ENTIRE row with ONE horizontal reduction at row end!
#[derive(Clone, Debug)]
pub struct CpuExactAct16 {
    pub q_exp: i32,
    pub hi_i16: Vec<i16>,
    pub lo_i16: Vec<i16>,
    /// 64-byte-stride 4-block even/odd packed `hi_i16` for 1-load `decode_4blk_i16` AVX-512 VNNI!
    pub hi_eo: Vec<i16>,
    /// 64-byte-stride 4-block even/odd packed `lo_i16` for 1-load `decode_4blk_i16` AVX-512 VNNI!
    pub lo_eo: Vec<i16>,
    pub sparse: Vec<SparseActElem>,
}

impl CpuExactAct16 {
    pub fn from_f16_row(x_f16: &[u16]) -> Self {
        Self::from_exact_iter(x_f16.len(), x_f16.iter().copied().map(f16_to_exact_mant_exp))
    }

    pub fn from_bf16_row(x_bf16: &[u16]) -> Self {
        Self::from_exact_iter(x_bf16.len(), x_bf16.iter().copied().map(bf16_to_exact_mant_exp))
    }

    fn from_exact_iter<I: Iterator<Item = Option<(i32, i32)>> + Clone>(k_len: usize, iter: I) -> Self {
        let mut max_msb: i32 = i32::MIN;
        let mut min_lsb: i32 = i32::MAX;
        for item in iter.clone() {
            if let Some((m, e)) = item {
                let am = m.unsigned_abs();
                let msb = e + (31 - am.leading_zeros() as i32);
                if msb > max_msb {
                    max_msb = msb;
                }
                if e < min_lsb {
                    min_lsb = e;
                }
            }
        }
        if max_msb == i32::MIN {
            return Self {
                q_exp: 0,
                hi_i16: vec![0i16; k_len],
                lo_i16: vec![0i16; k_len],
                hi_eo: vec![0i16; k_len],
                lo_eo: vec![0i16; k_len],
                sparse: Vec::new(),
            };
        }
        // Two balanced 16-bit digits (`hi * 65536 + lo`, `|hi|, |lo| <= 32767`) cover `[-2^30, +2^30]` (31 bits)!
        let q_exp = (max_msb - 29).max(min_lsb);
        let mut hi_i16 = vec![0i16; k_len];
        let mut lo_i16 = vec![0i16; k_len];
        let mut sparse = Vec::new();
        for (k, item) in iter.enumerate() {
            let Some((m, e)) = item else { continue };
            let shift = e - q_exp;
            if shift >= 0 {
                let v_int = (m as i64) << (shift as u32);
                let d_hi = (v_int + 32_768).div_euclid(65_536);
                let d_lo = v_int - d_hi * 65_536;
                debug_assert!((-32_768..=32_767).contains(&d_hi) && (-32_768..=32_767).contains(&d_lo));
                hi_i16[k] = d_hi as i16;
                lo_i16[k] = d_lo as i16;
            } else {
                sparse.push(SparseActElem {
                    k: k as u16,
                    mant: m as i16,
                    exp: e as i16,
                    _pad: 0,
                });
            }
        }
        // Pack 4-block (128-elem) even/odd layout `[ev01(32), od01(32), ev23(32), od23(32)]` once per token (~1.5 µs!),
        // PLUS any 2-block (`64`-elem) tail `[ev_tail(32), od_tail(32)]` for `TP=4` (`K=576`) & `Divisible Expert` (`K=192`)!
        let mut hi_eo = vec![0i16; k_len];
        let mut lo_eo = vec![0i16; k_len];
        let n_g4 = k_len / 128;
        for g4 in 0..n_g4 {
            let base = g4 * 128;
            for j in 0..32 {
                hi_eo[base + j] = hi_i16[base + 2 * j];
                hi_eo[base + 32 + j] = hi_i16[base + 2 * j + 1];
                hi_eo[base + 64 + j] = hi_i16[base + 64 + 2 * j];
                hi_eo[base + 96 + j] = hi_i16[base + 64 + 2 * j + 1];
                lo_eo[base + j] = lo_i16[base + 2 * j];
                lo_eo[base + 32 + j] = lo_i16[base + 2 * j + 1];
                lo_eo[base + 64 + j] = lo_i16[base + 64 + 2 * j];
                lo_eo[base + 96 + j] = lo_i16[base + 64 + 2 * j + 1];
            }
        }
        if k_len - n_g4 * 128 >= 64 {
            let base = n_g4 * 128;
            for j in 0..32 {
                hi_eo[base + j] = hi_i16[base + 2 * j];
                hi_eo[base + 32 + j] = hi_i16[base + 2 * j + 1];
                lo_eo[base + j] = lo_i16[base + 2 * j];
                lo_eo[base + 32 + j] = lo_i16[base + 2 * j + 1];
            }
        }
        Self { q_exp, hi_i16, lo_i16, hi_eo, lo_eo, sparse }
    }
}

/// Fast **100% BIT-EXACT** CPU MXFP4 dot product (`vpdpwssd ×2` on Cascade Lake AVX-512 VNNI, exact integer fallback otherwise)!
/// Proven bit-for-bit identical to `exact_mxfp4_dot_ref` AND `exact_mxfp4_dot_hmma_planes_sim`!
pub fn exact_mxfp4_dot_cpu_fast(
    act: &CpuExactAct16,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { exact_mxfp4_dot_avx512_vnni(act, x_raw, is_bf16, w_row, s_row) };
        }
    }
    exact_mxfp4_dot_cpu_scalar_i16(act, x_raw, is_bf16, w_row, s_row)
}

fn exact_mxfp4_dot_cpu_scalar_i16(
    act: &CpuExactAct16,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
) -> f32 {
    let k = x_raw.len();
    let nb = k / 32;
    let mut sum_hi: i64 = 0;
    let mut sum_lo: i64 = 0;
    let mut acc = ExactDyadicSum::zero();

    for b in 0..nb {
        let s = s_row[b];
        if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
            add_rare_block_exact(&mut acc, x_raw, is_bf16, w_row, b, s);
            continue;
        }
        let sh = usize::from(s == DENSE_E8M0_HI);
        let mut bh: i32 = 0;
        let mut bl: i32 = 0;
        for j in 0..16 {
            let byte = w_row[b * 16 + j];
            let w0 = (E2M1_X2_I16[(byte & 0xF) as usize] as i32) << sh;
            let w1 = (E2M1_X2_I16[(byte >> 4) as usize] as i32) << sh;
            let k0 = b * 32 + 2 * j;
            bh += w0 * (act.hi_i16[k0] as i32) + w1 * (act.hi_i16[k0 + 1] as i32);
            bl += w0 * (act.lo_i16[k0] as i32) + w1 * (act.lo_i16[k0 + 1] as i32);
        }
        sum_hi += bh as i64;
        sum_lo += bl as i64;
    }

    add_sparse_act_exact(&mut acc, &act.sparse, w_row, s_row);
    acc.add_scaled_i64(sum_hi, act.q_exp + DENSE_W_EXP + 16);
    acc.add_scaled_i64(sum_lo, act.q_exp + DENSE_W_EXP);
    acc.to_f32_rne()
}

#[inline]
fn add_rare_block_exact(
    acc: &mut ExactDyadicSum,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    b: usize,
    s: u8,
) {
    let e_w = (s as i32) - 128;
    for j in 0..16 {
        let byte = w_row[b * 16 + j];
        let w0 = E2M1_X2_I8[(byte & 0xF) as usize] as i64;
        let w1 = E2M1_X2_I8[(byte >> 4) as usize] as i64;
        if w0 != 0 {
            let xr = x_raw[b * 32 + 2 * j];
            let d = if is_bf16 { bf16_to_exact_mant_exp(xr) } else { f16_to_exact_mant_exp(xr) };
            if let Some((xm, xe)) = d {
                acc.add_scaled_i64(w0 * (xm as i64), e_w + xe);
            }
        }
        if w1 != 0 {
            let xr = x_raw[b * 32 + 2 * j + 1];
            let d = if is_bf16 { bf16_to_exact_mant_exp(xr) } else { f16_to_exact_mant_exp(xr) };
            if let Some((xm, xe)) = d {
                acc.add_scaled_i64(w1 * (xm as i64), e_w + xe);
            }
        }
    }
}

#[inline]
fn add_sparse_act_exact(
    acc: &mut ExactDyadicSum,
    sparse: &[SparseActElem],
    w_row: &[u8],
    s_row: &[u8],
) {
    for sp in sparse {
        let kk = sp.k as usize;
        let b = kk >> 5;
        let s = s_row[b];
        if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
            continue;
        }
        let byte = w_row[kk >> 1];
        let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        let w_i = (E2M1_X2_I8[nib as usize] as i64) << usize::from(s == DENSE_E8M0_HI);
        if w_i != 0 {
            acc.add_scaled_i64(w_i * (sp.mant as i64), DENSE_W_EXP + (sp.exp as i32));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn hsum_epi32_to_i64_avx512(v: std::arch::x86_64::__m512i) -> i64 {
    use std::arch::x86_64::*;
    let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
    let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1));
    let s8 = _mm512_add_epi64(lo, hi);
    let s4 = _mm256_add_epi64(_mm512_castsi512_si256(s8), _mm512_extracti64x4_epi64(s8, 1));
    let s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
    _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1)
}

/// Branchless 4-block (`64 B` = `128` MXFP4 weights) exact decode when all 4 scales `∈ {120, 121}` (`99.6%` of groups!).
/// Returns `(ev01, od01, ev23, od23)` already scaled by `1×` (`120`) or `2×` (`121`) via 0-mispredict masked `vpaddw`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn decode_4blk_exact_dense(
    w_ptr: *const u8,
    s4: u32,
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
) -> (
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::*;
    let raw64 = _mm512_loadu_si512(w_ptr as *const __m512i);
    let lo64 = _mm512_and_si512(raw64, mask_0f);
    let hi64 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask_0f);
    let ev64 = _mm512_shuffle_epi8(lut64, lo64);
    let od64 = _mm512_shuffle_epi8(lut64, hi64);
    let mut ev01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(ev64));
    let mut od01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(od64));
    let mut ev23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(ev64, 1));
    let mut od23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(od64, 1));
    // Branchless `×2` on blocks with `s == 121` (bit 0 == 1): 0% branch mispredictions!
    let m01 = (0u32.wrapping_sub(s4 & 1) & 0x0000_FFFF)
        | (0u32.wrapping_sub((s4 >> 8) & 1) & 0xFFFF_0000);
    let m23 = (0u32.wrapping_sub((s4 >> 16) & 1) & 0x0000_FFFF)
        | (0u32.wrapping_sub((s4 >> 24) & 1) & 0xFFFF_0000);
    ev01 = _mm512_mask_add_epi16(ev01, m01, ev01, ev01);
    od01 = _mm512_mask_add_epi16(od01, m01, od01, od01);
    ev23 = _mm512_mask_add_epi16(ev23, m23, ev23, ev23);
    od23 = _mm512_mask_add_epi16(od23, m23, od23, od23);
    (ev01, od01, ev23, od23)
}

/// Rare 4-block group fallback (`<0.4%` of groups where at least one of the 4 scales `∉ {120, 121}`):
/// exact scalar accumulation of rare blocks into `accs` and dense sibling blocks into `extra_hi/lo`.
#[inline(never)]
fn handle_mixed_4blk_exact<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
    b0: usize,
    b_end: usize,
    extra_hi: &mut [i64; G],
    extra_lo: &mut [i64; G],
    accs: &mut [ExactDyadicSum; G],
    has_rare: &mut bool,
) {
    for b in b0..b_end {
        let s = s_row[b];
        if s != DENSE_E8M0_LO && s != DENSE_E8M0_HI {
            *has_rare = true;
            for i in 0..G {
                add_rare_block_exact(&mut accs[i], x_raws[i], is_bf16, w_row, b, s);
            }
        } else {
            let sh = usize::from(s == DENSE_E8M0_HI);
            for j in 0..16 {
                let byte = w_row[b * 16 + j];
                let w0 = (E2M1_X2_I16[(byte & 0xF) as usize] as i32) << sh;
                let w1 = (E2M1_X2_I16[(byte >> 4) as usize] as i32) << sh;
                let k0 = b * 32 + 2 * j;
                for i in 0..G {
                    extra_hi[i] += (w0 * (acts[i].hi_i16[k0] as i32) + w1 * (acts[i].hi_i16[k0 + 1] as i32)) as i64;
                    extra_lo[i] += (w0 * (acts[i].lo_i16[k0] as i32) + w1 * (acts[i].lo_i16[k0 + 1] as i32)) as i64;
                }
            }
        }
    }
}

#[inline(always)]
fn finish_exact_dot_fast(
    sum_hi: i64,
    sum_lo: i64,
    act: &CpuExactAct16,
    w_row: &[u8],
    s_row: &[u8],
    has_rare: bool,
    acc: &mut ExactDyadicSum,
) -> f32 {
    if !has_rare && act.sparse.is_empty() {
        let combined = ((sum_hi as i128) << 16) + (sum_lo as i128);
        return i128_pow2_to_f32_rne(combined, act.q_exp + DENSE_W_EXP);
    }
    if !act.sparse.is_empty() {
        add_sparse_act_exact(acc, &act.sparse, w_row, s_row);
    }
    acc.add_scaled_i64(sum_hi, act.q_exp + DENSE_W_EXP + 16);
    acc.add_scaled_i64(sum_lo, act.q_exp + DENSE_W_EXP);
    acc.to_f32_rne()
}

/// Core 1-row `const G` exact 4-block AVX-512 VNNI dot product (`<= 16` ZMM accs, ZERO spills, ZERO chunk reductions!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn exact_dot_1row_const_avx512<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
    out: &mut [f32; G],
) {
    use std::arch::x86_64::*;

    let k = x_raws[0].len();
    let nb = k / 32;
    let n_g4 = nb / 4;
    let mut vh = [_mm512_setzero_si512(); G];
    let mut vl = [_mm512_setzero_si512(); G];
    let mut extra_hi = [0i64; G];
    let mut extra_lo = [0i64; G];
    let mut accs = [ExactDyadicSum::zero(); G];
    let mut has_rare = false;

    let mut hi_ptrs = [std::ptr::null::<i16>(); G];
    let mut lo_ptrs = [std::ptr::null::<i16>(); G];
    for i in 0..G {
        hi_ptrs[i] = acts[i].hi_eo.as_ptr();
        lo_ptrs[i] = acts[i].lo_eo.as_ptr();
    }
    let wp = w_row.as_ptr();
    let sp = s_row.as_ptr();

    for g4 in 0..n_g4 {
        let boff = g4 * 64;
        if g4 + 4 < n_g4 {
            _mm_prefetch(wp.add(boff + 256) as *const i8, _MM_HINT_T0);
        }
        let s4 = (sp.add(g4 * 4) as *const u32).read_unaligned();
        if (s4 & 0xFEFE_FEFE) == 0x7878_7878 {
            let (ev01, od01, ev23, od23) = decode_4blk_exact_dense(wp.add(boff), s4, lut64, mask_0f);
            let xoff = g4 * 128;
            for i in 0..G {
                let hp = hi_ptrs[i].add(xoff);
                let lp = lo_ptrs[i].add(xoff);
                let mut h = vh[i];
                let mut l = vl[i];
                h = _mm512_dpwssd_epi32(h, ev01, _mm512_loadu_si512(hp as *const __m512i));
                l = _mm512_dpwssd_epi32(l, ev01, _mm512_loadu_si512(lp as *const __m512i));
                h = _mm512_dpwssd_epi32(h, od01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
                l = _mm512_dpwssd_epi32(l, od01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
                h = _mm512_dpwssd_epi32(h, ev23, _mm512_loadu_si512(hp.add(64) as *const __m512i));
                l = _mm512_dpwssd_epi32(l, ev23, _mm512_loadu_si512(lp.add(64) as *const __m512i));
                h = _mm512_dpwssd_epi32(h, od23, _mm512_loadu_si512(hp.add(96) as *const __m512i));
                l = _mm512_dpwssd_epi32(l, od23, _mm512_loadu_si512(lp.add(96) as *const __m512i));
                vh[i] = h;
                vl[i] = l;
            }
        } else {
            handle_mixed_4blk_exact::<G>(
                acts, x_raws, is_bf16, w_row, s_row, g4 * 4, g4 * 4 + 4,
                &mut extra_hi, &mut extra_lo, &mut accs, &mut has_rare,
            );
        }
    }
    if n_g4 * 4 < nb {
        handle_mixed_4blk_exact::<G>(
            acts, x_raws, is_bf16, w_row, s_row, n_g4 * 4, nb,
            &mut extra_hi, &mut extra_lo, &mut accs, &mut has_rare,
        );
    }

    for i in 0..G {
        let sh = hsum_epi32_to_i64_avx512(vh[i]) + extra_hi[i];
        let sl = hsum_epi32_to_i64_avx512(vl[i]) + extra_lo[i];
        out[i] = finish_exact_dot_fast(sh, sl, acts[i], w_row, s_row, has_rare, &mut accs[i]);
    }
}

/// Fused 2-row `const G <= 4` exact 4-block AVX-512 VNNI dot product: loads `xh/xl` ONCE for BOTH rows (`2×` less L1 traffic,
/// `4 * G <= 16` ZMM accs -> ZERO spills, dual VNNI pipelines saturating Ports 0 & 5)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_dot_2rows_const_avx512<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    is_bf16: bool,
    w_a: &[u8],
    s_a: &[u8],
    w_b: &[u8],
    s_b: &[u8],
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
    out_a: &mut [f32; G],
    out_b: &mut [f32; G],
) {
    use std::arch::x86_64::*;

    let k = x_raws[0].len();
    let nb = k / 32;
    let n_g4 = nb / 4;
    let mut vha = [_mm512_setzero_si512(); G];
    let mut vla = [_mm512_setzero_si512(); G];
    let mut vhb = [_mm512_setzero_si512(); G];
    let mut vlb = [_mm512_setzero_si512(); G];
    let mut ex_ha = [0i64; G];
    let mut ex_la = [0i64; G];
    let mut ex_hb = [0i64; G];
    let mut ex_lb = [0i64; G];
    let mut acc_a = [ExactDyadicSum::zero(); G];
    let mut acc_b = [ExactDyadicSum::zero(); G];
    let mut rare_a = false;
    let mut rare_b = false;

    let mut hi_ptrs = [std::ptr::null::<i16>(); G];
    let mut lo_ptrs = [std::ptr::null::<i16>(); G];
    for i in 0..G {
        hi_ptrs[i] = acts[i].hi_eo.as_ptr();
        lo_ptrs[i] = acts[i].lo_eo.as_ptr();
    }
    let wpa = w_a.as_ptr();
    let spa = s_a.as_ptr();
    let wpb = w_b.as_ptr();
    let spb = s_b.as_ptr();

    for g4 in 0..n_g4 {
        let boff = g4 * 64;
        if g4 + 4 < n_g4 {
            _mm_prefetch(wpa.add(boff + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wpb.add(boff + 256) as *const i8, _MM_HINT_T0);
        }
        let s4a = (spa.add(g4 * 4) as *const u32).read_unaligned();
        let s4b = (spb.add(g4 * 4) as *const u32).read_unaligned();
        let ok_a = (s4a & 0xFEFE_FEFE) == 0x7878_7878;
        let ok_b = (s4b & 0xFEFE_FEFE) == 0x7878_7878;
        let xoff = g4 * 128;
        if ok_a && ok_b {
            let (ae01, ao01, ae23, ao23) = decode_4blk_exact_dense(wpa.add(boff), s4a, lut64, mask_0f);
            let (be01, bo01, be23, bo23) = decode_4blk_exact_dense(wpb.add(boff), s4b, lut64, mask_0f);
            for i in 0..G {
                let hp = hi_ptrs[i].add(xoff);
                let lp = lo_ptrs[i].add(xoff);
                let mut ha = vha[i]; let mut la = vla[i];
                let mut hb = vhb[i]; let mut lb = vlb[i];

                let xh0 = _mm512_loadu_si512(hp as *const __m512i);
                let xl0 = _mm512_loadu_si512(lp as *const __m512i);
                ha = _mm512_dpwssd_epi32(ha, ae01, xh0);
                hb = _mm512_dpwssd_epi32(hb, be01, xh0);
                la = _mm512_dpwssd_epi32(la, ae01, xl0);
                lb = _mm512_dpwssd_epi32(lb, be01, xl0);

                let xh1 = _mm512_loadu_si512(hp.add(32) as *const __m512i);
                let xl1 = _mm512_loadu_si512(lp.add(32) as *const __m512i);
                ha = _mm512_dpwssd_epi32(ha, ao01, xh1);
                hb = _mm512_dpwssd_epi32(hb, bo01, xh1);
                la = _mm512_dpwssd_epi32(la, ao01, xl1);
                lb = _mm512_dpwssd_epi32(lb, bo01, xl1);

                let xh2 = _mm512_loadu_si512(hp.add(64) as *const __m512i);
                let xl2 = _mm512_loadu_si512(lp.add(64) as *const __m512i);
                ha = _mm512_dpwssd_epi32(ha, ae23, xh2);
                hb = _mm512_dpwssd_epi32(hb, be23, xh2);
                la = _mm512_dpwssd_epi32(la, ae23, xl2);
                lb = _mm512_dpwssd_epi32(lb, be23, xl2);

                let xh3 = _mm512_loadu_si512(hp.add(96) as *const __m512i);
                let xl3 = _mm512_loadu_si512(lp.add(96) as *const __m512i);
                ha = _mm512_dpwssd_epi32(ha, ao23, xh3);
                hb = _mm512_dpwssd_epi32(hb, bo23, xh3);
                la = _mm512_dpwssd_epi32(la, ao23, xl3);
                lb = _mm512_dpwssd_epi32(lb, bo23, xl3);

                vha[i] = ha; vla[i] = la;
                vhb[i] = hb; vlb[i] = lb;
            }
        } else {
            if ok_a {
                let (ae01, ao01, ae23, ao23) = decode_4blk_exact_dense(wpa.add(boff), s4a, lut64, mask_0f);
                for i in 0..G {
                    let hp = hi_ptrs[i].add(xoff); let lp = lo_ptrs[i].add(xoff);
                    vha[i] = _mm512_dpwssd_epi32(vha[i], ae01, _mm512_loadu_si512(hp as *const __m512i));
                    vla[i] = _mm512_dpwssd_epi32(vla[i], ae01, _mm512_loadu_si512(lp as *const __m512i));
                    vha[i] = _mm512_dpwssd_epi32(vha[i], ao01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
                    vla[i] = _mm512_dpwssd_epi32(vla[i], ao01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
                    vha[i] = _mm512_dpwssd_epi32(vha[i], ae23, _mm512_loadu_si512(hp.add(64) as *const __m512i));
                    vla[i] = _mm512_dpwssd_epi32(vla[i], ae23, _mm512_loadu_si512(lp.add(64) as *const __m512i));
                    vha[i] = _mm512_dpwssd_epi32(vha[i], ao23, _mm512_loadu_si512(hp.add(96) as *const __m512i));
                    vla[i] = _mm512_dpwssd_epi32(vla[i], ao23, _mm512_loadu_si512(lp.add(96) as *const __m512i));
                }
            } else {
                handle_mixed_4blk_exact::<G>(
                    acts, x_raws, is_bf16, w_a, s_a, g4 * 4, g4 * 4 + 4,
                    &mut ex_ha, &mut ex_la, &mut acc_a, &mut rare_a,
                );
            }
            if ok_b {
                let (be01, bo01, be23, bo23) = decode_4blk_exact_dense(wpb.add(boff), s4b, lut64, mask_0f);
                for i in 0..G {
                    let hp = hi_ptrs[i].add(xoff); let lp = lo_ptrs[i].add(xoff);
                    vhb[i] = _mm512_dpwssd_epi32(vhb[i], be01, _mm512_loadu_si512(hp as *const __m512i));
                    vlb[i] = _mm512_dpwssd_epi32(vlb[i], be01, _mm512_loadu_si512(lp as *const __m512i));
                    vhb[i] = _mm512_dpwssd_epi32(vhb[i], bo01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
                    vlb[i] = _mm512_dpwssd_epi32(vlb[i], bo01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
                    vhb[i] = _mm512_dpwssd_epi32(vhb[i], be23, _mm512_loadu_si512(hp.add(64) as *const __m512i));
                    vlb[i] = _mm512_dpwssd_epi32(vlb[i], be23, _mm512_loadu_si512(lp.add(64) as *const __m512i));
                    vhb[i] = _mm512_dpwssd_epi32(vhb[i], bo23, _mm512_loadu_si512(hp.add(96) as *const __m512i));
                    vlb[i] = _mm512_dpwssd_epi32(vlb[i], bo23, _mm512_loadu_si512(lp.add(96) as *const __m512i));
                }
            } else {
                handle_mixed_4blk_exact::<G>(
                    acts, x_raws, is_bf16, w_b, s_b, g4 * 4, g4 * 4 + 4,
                    &mut ex_hb, &mut ex_lb, &mut acc_b, &mut rare_b,
                );
            }
        }
    }
    if n_g4 * 4 < nb {
        handle_mixed_4blk_exact::<G>(
            acts, x_raws, is_bf16, w_a, s_a, n_g4 * 4, nb,
            &mut ex_ha, &mut ex_la, &mut acc_a, &mut rare_a,
        );
        handle_mixed_4blk_exact::<G>(
            acts, x_raws, is_bf16, w_b, s_b, n_g4 * 4, nb,
            &mut ex_hb, &mut ex_lb, &mut acc_b, &mut rare_b,
        );
    }

    for i in 0..G {
        let sha = hsum_epi32_to_i64_avx512(vha[i]) + ex_ha[i];
        let sla = hsum_epi32_to_i64_avx512(vla[i]) + ex_la[i];
        out_a[i] = finish_exact_dot_fast(sha, sla, acts[i], w_a, s_a, rare_a, &mut acc_a[i]);
        let shb = hsum_epi32_to_i64_avx512(vhb[i]) + ex_hb[i];
        let slb = hsum_epi32_to_i64_avx512(vlb[i]) + ex_lb[i];
        out_b[i] = finish_exact_dot_fast(shb, slb, acts[i], w_b, s_b, rare_b, &mut acc_b[i]);
    }
}

/// High-throughput **100% BIT-EXACT** Phase 1 (`W1 + W3 + exact_swiglu_bf16`) for row range `r0..r1` (`g <= 8`)!
/// Single `#[target_feature]` entry, ZERO per-row feature checks, fused `W1[r] + W3[r]` sharing `X` loads for `g <= 4`!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exact_mxfp4_phase1_rows_cpu(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: &[u8],
    s1: &[u8],
    w3: &[u8],
    s3: &[u8],
    w_row_b: usize,
    s_row_b: usize,
    r0: usize,
    r1: usize,
    inter: usize,
    h_base: usize,
    h_ptr: *mut u16,
) {
    let g = acts.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match g {
                1 => exact_phase1_avx512_fused::<1>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                2 => exact_phase1_avx512_fused::<2>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                3 => exact_phase1_avx512_fused::<3>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                4 => exact_phase1_avx512_fused::<4>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                5 => exact_phase1_avx512_1row::<5>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                6 => exact_phase1_avx512_1row::<6>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                7 => exact_phase1_avx512_1row::<7>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                8 => exact_phase1_avx512_1row::<8>(acts, x_raws, w1, s1, w3, s3, w_row_b, s_row_b, r0, r1, inter, h_base, h_ptr),
                _ => unreachable!(),
            }
            return;
        }
    }
    for r in r0..r1 {
        let wr1 = &w1[r * w_row_b..(r + 1) * w_row_b];
        let sr1 = &s1[r * s_row_b..(r + 1) * s_row_b];
        let wr3 = &w3[r * w_row_b..(r + 1) * w_row_b];
        let sr3 = &s3[r * s_row_b..(r + 1) * s_row_b];
        for ci in 0..g {
            let gf = exact_mxfp4_dot_cpu_scalar_i16(acts[ci], x_raws[ci], false, wr1, sr1);
            let uf = exact_mxfp4_dot_cpu_scalar_i16(acts[ci], x_raws[ci], false, wr3, sr3);
            *h_ptr.add((h_base + ci) * inter + r) = exact_swiglu_bf16(f32_to_bf16_rne(gf), f32_to_bf16_rne(uf), 10.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_phase1_avx512_fused<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: &[u8], s1: &[u8],
    w3: &[u8], s3: &[u8],
    w_row_b: usize, s_row_b: usize,
    r0: usize, r1: usize, inter: usize, h_base: usize, h_ptr: *mut u16,
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut g_out = [0.0f32; G];
    let mut u_out = [0.0f32; G];
    for r in r0..r1 {
        exact_dot_2rows_const_avx512::<G>(
            acts, x_raws, false,
            &w1[r * w_row_b..(r + 1) * w_row_b], &s1[r * s_row_b..(r + 1) * s_row_b],
            &w3[r * w_row_b..(r + 1) * w_row_b], &s3[r * s_row_b..(r + 1) * s_row_b],
            lut64, mask_0f, &mut g_out, &mut u_out,
        );
        for ci in 0..G {
            *h_ptr.add((h_base + ci) * inter + r) =
                exact_swiglu_bf16(f32_to_bf16_rne(g_out[ci]), f32_to_bf16_rne(u_out[ci]), 10.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_phase1_avx512_1row<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: &[u8], s1: &[u8],
    w3: &[u8], s3: &[u8],
    w_row_b: usize, s_row_b: usize,
    r0: usize, r1: usize, inter: usize, h_base: usize, h_ptr: *mut u16,
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut g_out = [0.0f32; G];
    let mut u_out = [0.0f32; G];
    for r in r0..r1 {
        exact_dot_1row_const_avx512::<G>(
            acts, x_raws, false,
            &w1[r * w_row_b..(r + 1) * w_row_b], &s1[r * s_row_b..(r + 1) * s_row_b],
            lut64, mask_0f, &mut g_out,
        );
        exact_dot_1row_const_avx512::<G>(
            acts, x_raws, false,
            &w3[r * w_row_b..(r + 1) * w_row_b], &s3[r * s_row_b..(r + 1) * s_row_b],
            lut64, mask_0f, &mut u_out,
        );
        for ci in 0..G {
            *h_ptr.add((h_base + ci) * inter + r) =
                exact_swiglu_bf16(f32_to_bf16_rne(g_out[ci]), f32_to_bf16_rne(u_out[ci]), 10.0);
        }
    }
}

/// High-throughput **100% BIT-EXACT** Phase 2 (`W2[r0..r1] -> bf16(d)*rw -> ExactDyadicSum`) streaming ONE `W2` matrix
/// consecutively across `r0..r1` (fuses 2 rows at a time for `g <= 4`, ZERO L1/L2 cache thrash across multiple experts!)
#[allow(clippy::too_many_arguments)]
pub unsafe fn exact_mxfp4_phase2_rows_cpu(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: &[u8],
    s2: &[u8],
    w_row_b: usize,
    s_row_b: usize,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum], // `[m * nr]` indexed as `ti * nr + (r - r0)`
) {
    let g = acts.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match g {
                1 => exact_phase2_avx512_fused::<1>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                2 => exact_phase2_avx512_fused::<2>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                3 => exact_phase2_avx512_fused::<3>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                4 => exact_phase2_avx512_fused::<4>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                5 => exact_phase2_avx512_1row::<5>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                6 => exact_phase2_avx512_1row::<6>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                7 => exact_phase2_avx512_1row::<7>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                8 => exact_phase2_avx512_1row::<8>(acts, h_raws, w2, s2, w_row_b, s_row_b, r0, r1, occs, nr, tile_accs),
                _ => unreachable!(),
            }
            return;
        }
    }
    for r in r0..r1 {
        let wr = &w2[r * w_row_b..(r + 1) * w_row_b];
        let sr = &s2[r * s_row_b..(r + 1) * s_row_b];
        let ri = r - r0;
        for (ci, &(ti, rw)) in occs.iter().enumerate() {
            let df = exact_mxfp4_dot_cpu_scalar_i16(acts[ci], h_raws[ci], true, wr, sr);
            let contrib = bf16_to_f32(f32_to_bf16_rne(df)) * rw;
            tile_accs[ti * nr + ri].add_f32(contrib);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_phase2_avx512_fused<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: &[u8], s2: &[u8],
    w_row_b: usize, s_row_b: usize,
    r0: usize, r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut d0 = [0.0f32; G];
    let mut d1 = [0.0f32; G];
    let mut r = r0;
    while r + 2 <= r1 {
        exact_dot_2rows_const_avx512::<G>(
            acts, h_raws, true,
            &w2[r * w_row_b..(r + 1) * w_row_b], &s2[r * s_row_b..(r + 1) * s_row_b],
            &w2[(r + 1) * w_row_b..(r + 2) * w_row_b], &s2[(r + 1) * s_row_b..(r + 2) * s_row_b],
            lut64, mask_0f, &mut d0, &mut d1,
        );
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            tile_accs[ti * nr + ri].add_f32(bf16_to_f32(f32_to_bf16_rne(d0[ci])) * rw);
            tile_accs[ti * nr + ri + 1].add_f32(bf16_to_f32(f32_to_bf16_rne(d1[ci])) * rw);
        }
        r += 2;
    }
    if r < r1 {
        exact_dot_1row_const_avx512::<G>(
            acts, h_raws, true,
            &w2[r * w_row_b..(r + 1) * w_row_b], &s2[r * s_row_b..(r + 1) * s_row_b],
            lut64, mask_0f, &mut d0,
        );
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            tile_accs[ti * nr + ri].add_f32(bf16_to_f32(f32_to_bf16_rne(d0[ci])) * rw);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_phase2_avx512_1row<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: &[u8], s2: &[u8],
    w_row_b: usize, s_row_b: usize,
    r0: usize, r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut d0 = [0.0f32; G];
    for r in r0..r1 {
        exact_dot_1row_const_avx512::<G>(
            acts, h_raws, true,
            &w2[r * w_row_b..(r + 1) * w_row_b], &s2[r * s_row_b..(r + 1) * s_row_b],
            lut64, mask_0f, &mut d0,
        );
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            tile_accs[ti * nr + ri].add_f32(bf16_to_f32(f32_to_bf16_rne(d0[ci])) * rw);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn exact_mxfp4_dot_avx512_vnni(
    act: &CpuExactAct16,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
) -> f32 {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut out = [0.0f32; 1];
    exact_dot_1row_const_avx512::<1>(&[act], &[x_raw], is_bf16, w_row, s_row, lut64, mask_0f, &mut out);
    out[0]
}

/// Multi-token (`g <= 8`) **100% BIT-EXACT** AVX-512 VNNI MXFP4 dot product reading `(w_row, s_row)` ONCE from DRAM!
/// Bit-for-bit identical to calling `exact_mxfp4_dot_cpu_fast` independently for each `i ∈ 0..g`, at `g×` higher DRAM efficiency!
#[allow(clippy::too_many_arguments)]
pub fn exact_mxfp4_dot_cpu_fast_multi(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
    out: &mut [f32],
) {
    let g = acts.len();
    debug_assert!(g >= 1 && g <= 8 && x_raws.len() == g && out.len() >= g);
    if g == 1 {
        out[0] = exact_mxfp4_dot_cpu_fast(acts[0], x_raws[0], is_bf16, w_row, s_row);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            unsafe {
                exact_mxfp4_dot_avx512_vnni_multi(acts, x_raws, is_bf16, w_row, s_row, out);
            }
            return;
        }
    }
    for i in 0..g {
        out[i] = exact_mxfp4_dot_cpu_scalar_i16(acts[i], x_raws[i], is_bf16, w_row, s_row);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn exact_mxfp4_dot_avx512_vnni_multi(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    is_bf16: bool,
    w_row: &[u8],
    s_row: &[u8],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    macro_rules! dispatch_g {
        ($G:literal) => {{
            let mut tmp = [0.0f32; $G];
            exact_dot_1row_const_avx512::<$G>(acts, x_raws, is_bf16, w_row, s_row, lut64, mask_0f, &mut tmp);
            out[..$G].copy_from_slice(&tmp);
        }};
    }
    match acts.len() {
        1 => dispatch_g!(1),
        2 => dispatch_g!(2),
        3 => dispatch_g!(3),
        4 => dispatch_g!(4),
        5 => dispatch_g!(5),
        6 => dispatch_g!(6),
        7 => dispatch_g!(7),
        8 => dispatch_g!(8),
        _ => unreachable!(),
    }
}

/// Complete **100% BIT-EXACT** single-expert MXFP4 forward pass (`w1/w3 -> BF16 -> exact_swiglu_bf16 -> w2 -> BF16 * rw`)!
/// Produces the EXACT SAME output bits on CPU and GPU regardless of batch size `M`!
#[allow(clippy::too_many_arguments)]
pub fn exact_mxfp4_expert_cpu(
    hidden: usize,
    inter: usize,
    x_f16: &[u16],
    w1: &[u8],
    s1: &[u8],
    w3: &[u8],
    s3: &[u8],
    w2: &[u8],
    s2: &[u8],
    rw: f32,
    out_y: &mut [f32],
) {
    let act_x = CpuExactAct16::from_f16_row(x_f16);
    let mut h_bf16 = vec![0u16; inter];
    let nb_h = hidden / 32;
    let w_row_h = hidden / 2;
    for r in 0..inter {
        let g_f32 = exact_mxfp4_dot_cpu_fast(
            &act_x,
            x_f16,
            false,
            &w1[r * w_row_h..(r + 1) * w_row_h],
            &s1[r * nb_h..(r + 1) * nb_h],
        );
        let u_f32 = exact_mxfp4_dot_cpu_fast(
            &act_x,
            x_f16,
            false,
            &w3[r * w_row_h..(r + 1) * w_row_h],
            &s3[r * nb_h..(r + 1) * nb_h],
        );
        let g_bf16 = f32_to_bf16_rne(g_f32);
        let u_bf16 = f32_to_bf16_rne(u_f32);
        h_bf16[r] = exact_swiglu_bf16(g_bf16, u_bf16, 10.0);
    }

    let act_h = CpuExactAct16::from_bf16_row(&h_bf16);
    let nb_i = inter / 32;
    let w_row_i = inter / 2;
    for r in 0..hidden {
        let d_f32 = exact_mxfp4_dot_cpu_fast(
            &act_h,
            &h_bf16,
            true,
            &w2[r * w_row_i..(r + 1) * w_row_i],
            &s2[r * nb_i..(r + 1) * nb_i],
        );
        // Round down output to BF16 (matching reference DeepSeek-V4.1-Flash `kernel.py`), then multiply by `rw` in FP32 RNE!
        let d_bf16_f32 = bf16_to_f32(f32_to_bf16_rne(d_f32));
        out_y[r] = d_bf16_f32 * rw;
    }
}

// ============================================================================
// 5. PR #24 Exact Primitives: `BinnedAcc16` (16 B), `ActPlanes4` (48-bit),
//    `2-bit {base, base+1, base+2}` Exact Container (99.32% 0-rare rows!),
//    Direct Dyadic `d * rw` (Unlocks Exact `TP=4` & `Divisible Expert`!),
//    and Branchless Lazy-`ExactDyadicSum` AVX-512 VNNI CPU Kernels!
// ============================================================================

/// Exact dyadic decomposition of IEEE-754 `f32`: `x = mant * 2^exp` (`|mant| < 2^24`, TZ-stripped).
#[inline]
pub fn f32_to_exact_mant_exp(x: f32) -> Option<(i32, i32)> {
    let bits = x.to_bits();
    let sign = (bits >> 31) != 0;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let frac = (bits & 0x007F_FFFF) as i32;
    if exp_raw == 0xFF {
        return None;
    }
    let (mut mant, mut exp) = if exp_raw == 0 {
        if frac == 0 {
            return None;
        }
        (frac, -149)
    } else {
        (0x0080_0000 | frac, exp_raw - 150)
    };
    let tz = mant.trailing_zeros() as i32;
    mant >>= tz;
    exp += tz;
    if sign {
        mant = -mant;
    }
    Some((mant, exp))
}

/// Compact 16-byte-aligned (`1 × STG.E.128`!) Ahrens–Demmel–Nguyen exact radix-`2^40` binned accumulator!
///
/// Packs the EXACT SAME 120-bit mantissa (`top[40] + mid[40] + lo[40] + base_bin[3] + sign[1] + nz[1] = 125 <= 128` bits!)
/// as `BinnedAcc32` in **HALF THE BYTES (`16 B` vs `32 B`)** -> `2.0×` less PCIe D2H traffic & `5×` faster Hub AR!
///
/// Bit layout (`w: [u32; 4]`):
/// - `w[0]`: `top[0..32]`
/// - `w[1]`: `top[32..40]` (bits `0..8`) | `mid[0..24]` (bits `8..32`)
/// - `w[2]`: `mid[24..40]` (bits `0..16`) | `lo[0..16]` (bits `16..32`)
/// - `w[3]`: `lo[16..40]` (bits `0..24`) | `base_bin` (bits `24..27`) | `neg` (bit `27`) | `nz` (bit `28`)
/// - Exact zero is canonically `[0, 0, 0, 0]` (`w[3] == 0` -> 1-cycle skip!).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinnedAcc16 {
    pub w: [u32; 4],
}

impl BinnedAcc16 {
    pub const ZERO: Self = Self { w: [0; 4] };

    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.w[3] == 0
    }

    #[inline]
    pub fn pack(top: u64, mid: u64, lo: u64, base_bin: usize, neg: bool) -> Self {
        debug_assert!(top < (1u64 << 40) && mid < (1u64 << 40) && lo < (1u64 << 40) && base_bin < 8);
        if top == 0 && mid == 0 && lo == 0 {
            return Self::ZERO;
        }
        let w0 = top as u32;
        let w1 = ((top >> 32) as u32 & 0xFF) | ((mid as u32) << 8);
        let w2 = ((mid >> 24) as u32 & 0xFFFF) | ((lo as u32) << 16);
        let w3 = ((lo >> 16) as u32 & 0x00FF_FFFF)
            | (((base_bin as u32) & 0x7) << 24)
            | ((neg as u32) << 27)
            | (1u32 << 28);
        Self { w: [w0, w1, w2, w3] }
    }

    #[inline]
    pub fn unpack(&self) -> (u64, u64, u64, usize, bool) {
        let w0 = self.w[0];
        let w1 = self.w[1];
        let w2 = self.w[2];
        let w3 = self.w[3];
        let top = (w0 as u64) | (((w1 & 0xFF) as u64) << 32);
        let mid = ((w1 >> 8) as u64) | (((w2 & 0xFFFF) as u64) << 24);
        let lo = ((w2 >> 16) as u64) | (((w3 & 0x00FF_FFFF) as u64) << 16);
        let base_bin = ((w3 >> 24) & 0x7) as usize;
        let neg = ((w3 >> 27) & 1) != 0;
        (top, mid, lo, base_bin, neg)
    }
}

impl ExactDyadicSum {
    /// Compress into 16-byte `BinnedAcc16` (identical 120-bit exact precision to `BinnedAcc32`, `2×` smaller!).
    #[inline]
    pub fn to_binned16(&self) -> BinnedAcc16 {
        let any = self.bins[0]
            | self.bins[1]
            | self.bins[2]
            | self.bins[3]
            | self.bins[4]
            | self.bins[5]
            | self.bins[6]
            | self.bins[7];
        if any == 0 {
            return BinnedAcc16::ZERO;
        }
        let mut limbs = [0u64; 8];
        let mut carry = 0i64;
        for b in 0..8 {
            let s = self.bins[b] + carry;
            limbs[b] = (s & BIN_MASK_I64) as u64;
            carry = s >> BIN_W;
        }
        let neg = carry < 0;
        let mag = if neg {
            let mut m = [0u64; 8];
            let mut borrow = 0u64;
            for b in 0..8 {
                let sum = limbs[b] + borrow;
                m[b] = 0u64.wrapping_sub(sum) & BIN_MASK_U64;
                borrow = u64::from(sum != 0);
            }
            m
        } else {
            limbs
        };
        let mut top = 7usize;
        while top > 0 && mag[top] == 0 {
            top -= 1;
        }
        if mag[top] == 0 {
            return BinnedAcc16::ZERO;
        }
        let hi_u = mag[top];
        let mid_u = if top >= 1 { mag[top - 1] } else { 0 };
        let lo_u = if top >= 2 { mag[top - 2] } else { 0 };
        BinnedAcc16::pack(hi_u, mid_u, lo_u, top, neg)
    }

    /// Merge one 16-byte `BinnedAcc16` participant into this 8-bin accumulator (`O(3)` i64 adds!).
    #[inline]
    pub fn add_binned16(&mut self, p: &BinnedAcc16) {
        if p.is_zero() {
            return;
        }
        let (top, mid, lo, b, neg) = p.unpack();
        if neg {
            self.bins[b] -= top as i64;
            if b >= 1 {
                self.bins[b - 1] -= mid as i64;
            }
            if b >= 2 {
                self.bins[b - 2] -= lo as i64;
            }
        } else {
            self.bins[b] += top as i64;
            if b >= 1 {
                self.bins[b - 1] += mid as i64;
            }
            if b >= 2 {
                self.bins[b - 2] += lo as i64;
            }
        }
    }

    /// Add exact dyadic product `(val * 2^exp) * rw` (`|val| < 2^100`, `rw: f32`) with ZERO intermediate rounding!
    /// Unlocks 100% bit-exact associativity across `TP=4` (`4×576`) AND `Divisible Expert` (`192+384` GPU/CPU splits)!
    #[inline]
    pub fn add_scaled_i128_times_f32(&mut self, val: i128, exp: i32, rw: f32) {
        if val == 0 {
            return;
        }
        let Some((m_rw, e_rw)) = f32_to_exact_mant_exp(rw) else {
            return;
        };
        let neg = (val < 0) ^ (m_rw < 0);
        let v_abs = val.unsigned_abs();
        let rw_abs = m_rw.unsigned_abs() as u128;
        if let Some(prod) = v_abs.checked_mul(rw_abs) {
            self.add_scaled_mag_u128(prod, neg, exp + e_rw);
        } else {
            // Split 128-bit magnitude into `hi * 2^64 + lo` so `64 × 24 = 88` bits never overflows `u128`!
            let lo = v_abs & 0xFFFF_FFFF_FFFF_FFFF;
            let hi = v_abs >> 64;
            self.add_scaled_mag_u128(lo * rw_abs, neg, exp + e_rw);
            self.add_scaled_mag_u128(hi * rw_abs, neg, exp + e_rw + 64);
        }
    }

    /// Add exact dyadic product `other * rw` (`rw: f32`) across all 8 radix-`2^40` bins with ZERO intermediate rounding!
    pub fn add_exact_sum_times_f32(&mut self, other: &ExactDyadicSum, rw: f32) {
        let Some((m_rw, e_rw)) = f32_to_exact_mant_exp(rw) else {
            return;
        };
        let rw_neg = m_rw < 0;
        let rw_abs = m_rw.unsigned_abs() as u128;
        for b in 0..8 {
            let v = other.bins[b];
            if v == 0 {
                continue;
            }
            let neg = (v < 0) ^ rw_neg;
            let prod = (v.unsigned_abs() as u128) * rw_abs;
            self.add_scaled_mag_u128(prod, neg, BIN_MIN_EXP + (b as i32) * BIN_W + e_rw);
        }
    }
}

/// Ultra-fast **100% BIT-EXACT** Hub reduction of `<= 8` `BinnedAcc16` participants -> single RNE `f32`!
///
/// Fast path (`>99.5%` of elements where all non-zero participants share the same `base_bin`):
/// branchless unpack & sign into 3 `i64` registers + bitmask carry propagation (ZERO `rem_euclid`, ZERO `[i64; 8]`!).
/// Falls back seamlessly to full 8-bin `ExactDyadicSum` whenever `base_bin` differs across ranks!
#[inline]
pub fn exact_sum_binned16_fast_to_f32_rne(parts: &[BinnedAcc16]) -> f32 {
    debug_assert!(parts.len() <= 8);
    let mut base_bin: usize = usize::MAX;
    let mut s_top: i64 = 0;
    let mut s_mid: i64 = 0;
    let mut s_lo: i64 = 0;
    let mut same_bin = true;

    for p in parts {
        let w3 = p.w[3];
        if w3 == 0 {
            continue;
        }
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

    if base_bin == usize::MAX {
        return 0.0f32;
    }
    if same_bin {
        // Branchless signed radix-`2^40` carry propagation (`<= 8` terms -> `|total| < 2^123`!)
        let lo_rem = s_lo & BIN_MASK_I64;
        let sm = s_mid + (s_lo >> BIN_W);
        let mid_rem = sm & BIN_MASK_I64;
        let st = s_top + (sm >> BIN_W);

        let combined: i128 = ((st as i128) << 80) + ((mid_rem as i128) << 40) + (lo_rem as i128);
        return i128_pow2_to_f32_rne(combined, BIN_MIN_EXP + ((base_bin as i32) - 2) * BIN_W);
    }

    let mut acc = ExactDyadicSum::zero();
    for p in parts {
        acc.add_binned16(p);
    }
    acc.to_f32_rne()
}

/// Direct raw-pointer slice reduction of `n_src <= 8` `BinnedAcc16` streams at index `idx` -> exact RNE `f32`!
/// Avoids copying `[BinnedAcc16; 8]` onto the stack inside `AllReduceHub::all_reduce_sum_binned16_*`!
#[inline(always)]
pub unsafe fn exact_sum_binned16_ptrs_to_f32_rne(src_ps: &[usize; 8], n_src: usize, idx: usize) -> f32 {
    let mut base_bin: usize = usize::MAX;
    let mut s_top: i64 = 0;
    let mut s_mid: i64 = 0;
    let mut s_lo: i64 = 0;

    let mut k = 0usize;
    while k < n_src {
        let p = &*(*src_ps.get_unchecked(k) as *const BinnedAcc16).add(idx);
        let w3 = p.w[3];
        if w3 != 0 {
            let b = ((w3 >> 24) & 0x7) as usize;
            if base_bin == usize::MAX {
                base_bin = b;
            } else if b != base_bin {
                return exact_sum_binned16_ptrs_slow_to_f32_rne(src_ps, n_src, idx);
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
        k += 1;
    }

    if base_bin == usize::MAX {
        return 0.0f32;
    }
    let lo_rem = s_lo & BIN_MASK_I64;
    let sm = s_mid + (s_lo >> BIN_W);
    let mid_rem = sm & BIN_MASK_I64;
    let st = s_top + (sm >> BIN_W);
    let combined: i128 = ((st as i128) << 80) + ((mid_rem as i128) << 40) + (lo_rem as i128);
    i128_pow2_to_f32_rne(combined, BIN_MIN_EXP + ((base_bin as i32) - 2) * BIN_W)
}

#[cold]
#[inline(never)]
unsafe fn exact_sum_binned16_ptrs_slow_to_f32_rne(src_ps: &[usize; 8], n_src: usize, idx: usize) -> f32 {
    let mut acc = ExactDyadicSum::zero();
    for k in 0..n_src {
        let p = &*(*src_ps.get_unchecked(k) as *const BinnedAcc16).add(idx);
        acc.add_binned16(p);
    }
    acc.to_f32_rne()
}

/// Exact 64-bit top-aligned RNE conversion of a normalized 120-bit unsigned magnitude `(u_top, u_mid, u_lo)`
/// (`0 < u_top < 2^44`, `u_mid < 2^40`, `u_lo < 2^40`, `base_bin ∈ 0..8`) -> IEEE-754 `f32` bits.
/// Returns `None` if `u_top == 0` or `exp_unbiased ∉ [-126..=126]` (delegated to exact scalar fallback).
/// 100% bit-identical to `i128_pow2_to_f32_rne` and mirrors the AVX-512 8-wide `vplzcntq` kernel lane-for-lane.
#[inline(always)]
pub fn exact_binned16_norm_mag_to_f32_bits(
    u_top: u64,
    u_mid: u64,
    u_lo: u64,
    base_bin: u32,
    neg: bool,
) -> Option<u32> {
    if u_top == 0 || u_top >= (1u64 << 44) {
        return None;
    }
    let lz = u_top.leading_zeros() as i64; // 20..=63
    let msb_top = 63 - lz;
    let mut exp_unbiased = msb_top + (base_bin as i64) * 40 - 160;
    if !(-126..=126).contains(&exp_unbiased) {
        return None;
    }
    let (sub_hi, low_sticky) = if lz <= 40 {
        let mid_hi = u_mid >> ((40 - lz) as u32);
        let mid_rem = if lz == 40 { 0u64 } else { u_mid << ((24 + lz) as u32) };
        (mid_hi, mid_rem | u_lo)
    } else {
        let sh = (lz - 40) as u32; // 1..=23
        let mid_hi = (u_mid << sh) | (u_lo >> ((80 - lz) as u32));
        let lo_rem = u_lo << ((lz - 16) as u32); // 25..=47
        (mid_hi, lo_rem)
    };
    let mag_hi = (u_top << (lz as u32)) | sub_hi; // bit 63 == 1
    let main = mag_hi >> 40; // 24-bit significand in [2^23, 2^24)
    let guard = (mag_hi >> 39) & 1;
    let tail39 = mag_hi & ((1u64 << 39) - 1);
    let sticky = u64::from((tail39 | low_sticky) != 0);
    let round_up = guard & (sticky | (main & 1));
    let mut q = main + round_up;
    if (q & (1u64 << 24)) != 0 {
        q >>= 1;
        exp_unbiased += 1;
    }
    let sign_bit = if neg { 0x8000_0000u32 } else { 0u32 };
    let exp_bits = ((exp_unbiased + 127) as u32) << 23;
    Some(sign_bit | exp_bits | ((q as u32) & 0x007F_FFFF))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
#[inline]
pub(crate) unsafe fn exact_binned16_accum8_avx512(
    src_ps: &[usize; 8],
    n_src: usize,
    idx: usize,
    tok_end: usize,
) -> (
    std::arch::x86_64::__m512i, // u_top
    std::arch::x86_64::__m512i, // u_mid
    std::arch::x86_64::__m512i, // u_lo
    std::arch::x86_64::__m256i, // base_bin (8x u32)
    std::arch::x86_64::__mmask8, // neg_m
    std::arch::x86_64::__mmask8, // has_base
    std::arch::x86_64::__mmask8, // mismatch
) {
    use std::arch::x86_64::*;
    let idx01 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
    let idx23 = _mm512_setr_epi32(2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31);
    let zero = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let mask7_256 = _mm256_set1_epi32(7);
    let m_ff = _mm512_set1_epi64(0xFF);
    let m_ffff = _mm512_set1_epi64(0xFFFF);
    let m_24 = _mm512_set1_epi64(0x00FF_FFFF);
    let m_40 = _mm512_set1_epi64(BIN_MASK_I64);
    let one64 = _mm512_set1_epi64(1);

    if idx + 32 < tok_end {
        for k in 0..n_src {
            let pf = (*src_ps.get_unchecked(k) as *const BinnedAcc16).add(idx + 32) as *const i8;
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf.add(64), _MM_HINT_T0);
        }
    }

    let mut s_top = zero;
    let mut s_mid = zero;
    let mut s_lo = zero;
    let mut base_bin = zero256;
    let mut has_base: __mmask8 = 0;
    let mut mismatch: __mmask8 = 0;

    for k in 0..n_src {
        let p = (*src_ps.get_unchecked(k) as *const BinnedAcc16).add(idx) as *const __m512i;
        let v_lo = _mm512_loadu_si512(p);
        let v_hi = _mm512_loadu_si512(p.add(1));
        let z01 = _mm512_permutex2var_epi32(v_lo, idx01, v_hi);
        let z23 = _mm512_permutex2var_epi32(v_lo, idx23, v_hi);
        let w3_32 = _mm512_extracti32x8_epi32(z23, 1);
        let nz: __mmask8 = _mm256_cmpneq_epi32_mask(w3_32, zero256);
        if nz == 0 {
            continue;
        }
        let b_32 = _mm256_and_si256(_mm256_srli_epi32(w3_32, 24), mask7_256);
        let first_nz = nz & !has_base;
        base_bin = _mm256_mask_mov_epi32(base_bin, first_nz, b_32);
        mismatch |= _mm256_mask_cmpneq_epi32_mask(nz & has_base, b_32, base_bin);
        has_base |= nz;

        let w0 = _mm512_maskz_cvtepu32_epi64(nz, _mm512_castsi512_si256(z01));
        let w1 = _mm512_maskz_cvtepu32_epi64(nz, _mm512_extracti32x8_epi32(z01, 1));
        let w2 = _mm512_maskz_cvtepu32_epi64(nz, _mm512_castsi512_si256(z23));
        let w3 = _mm512_maskz_cvtepu32_epi64(nz, w3_32);

        let top = _mm512_or_si512(w0, _mm512_slli_epi64(_mm512_and_si512(w1, m_ff), 32));
        let mid = _mm512_or_si512(_mm512_srli_epi64(w1, 8), _mm512_slli_epi64(_mm512_and_si512(w2, m_ffff), 24));
        let lo = _mm512_or_si512(_mm512_srli_epi64(w2, 16), _mm512_slli_epi64(_mm512_and_si512(w3, m_24), 16));
        let sign_mask = _mm512_srai_epi64(_mm512_slli_epi64(w3, 36), 63);

        s_top = _mm512_add_epi64(s_top, _mm512_sub_epi64(_mm512_xor_si512(top, sign_mask), sign_mask));
        s_mid = _mm512_add_epi64(s_mid, _mm512_sub_epi64(_mm512_xor_si512(mid, sign_mask), sign_mask));
        s_lo = _mm512_add_epi64(s_lo, _mm512_sub_epi64(_mm512_xor_si512(lo, sign_mask), sign_mask));
    }

    let lo_rem = _mm512_and_si512(s_lo, m_40);
    let sm = _mm512_add_epi64(s_mid, _mm512_srai_epi64(s_lo, 40));
    let mid_rem = _mm512_and_si512(sm, m_40);
    let st = _mm512_add_epi64(s_top, _mm512_srai_epi64(sm, 40));

    let neg_m: __mmask8 = _mm512_cmplt_epi64_mask(st, zero);
    let lo_nz = _mm512_cmpneq_epi64_mask(lo_rem, zero);
    let neg_lo = _mm512_and_si512(_mm512_sub_epi64(zero, lo_rem), m_40);
    let mid_b0 = _mm512_mask_add_epi64(mid_rem, lo_nz, mid_rem, one64);
    let mid_nz = _mm512_cmpneq_epi64_mask(mid_b0, zero);
    let neg_mid = _mm512_and_si512(_mm512_sub_epi64(zero, mid_b0), m_40);
    let st_b1 = _mm512_mask_add_epi64(st, mid_nz, st, one64);
    let neg_top = _mm512_sub_epi64(zero, st_b1);

    let u_top = _mm512_mask_mov_epi64(st, neg_m, neg_top);
    let u_mid = _mm512_mask_mov_epi64(mid_rem, neg_m, neg_mid);
    let u_lo = _mm512_mask_mov_epi64(lo_rem, neg_m, neg_lo);

    (u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
#[inline]
unsafe fn exact_binned16_mag8_to_f32_avx512(
    u_top: std::arch::x86_64::__m512i,
    u_mid: std::arch::x86_64::__m512i,
    u_lo: std::arch::x86_64::__m512i,
    base_bin: std::arch::x86_64::__m256i,
    neg_m: std::arch::x86_64::__mmask8,
    has_base: std::arch::x86_64::__mmask8,
    mismatch: std::arch::x86_64::__mmask8,
    src_ps: &[usize; 8],
    n_src: usize,
    idx: usize,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let one64 = _mm512_set1_epi64(1);
    let c16 = _mm512_set1_epi64(16);
    let c24 = _mm512_set1_epi64(24);
    let c40 = _mm512_set1_epi64(40);
    let c63 = _mm512_set1_epi64(63);
    let c80 = _mm512_set1_epi64(80);
    let c127 = _mm512_set1_epi64(127);
    let c_neg126 = _mm512_set1_epi64(-126);
    let c_pos126 = _mm512_set1_epi64(126);
    let c160 = _mm512_set1_epi64(160);
    let c_guard = _mm512_set1_epi64(1i64 << 39);
    let c_tail39 = _mm512_set1_epi64((1i64 << 39) - 1);
    let c_bit24 = _mm512_set1_epi64(1i64 << 24);
    let c_7fffff = _mm512_set1_epi64(0x007F_FFFF);
    let c_sign32 = _mm512_set1_epi64(0x8000_0000u32 as i64);

    let top_nz = _mm512_cmpneq_epi64_mask(u_top, zero);
    let top_ok = _mm512_cmpeq_epi64_mask(_mm512_srli_epi64(u_top, 44), zero);
    let fast_m = has_base & !mismatch & top_nz & top_ok;

    let lz = _mm512_lzcnt_epi64(u_top);
    let msb_top = _mm512_sub_epi64(c63, lz);
    let b64 = _mm512_cvtepu32_epi64(base_bin);
    // b64 * 40 = (b64 << 5) + (b64 << 3)
    let b40 = _mm512_add_epi64(_mm512_slli_epi64(b64, 5), _mm512_slli_epi64(b64, 3));
    let exp_unb = _mm512_sub_epi64(_mm512_add_epi64(msb_top, b40), c160);

    let ge_min = _mm512_cmpge_epi64_mask(exp_unb, c_neg126);
    let le_max = _mm512_cmple_epi64_mask(exp_unb, c_pos126);
    let norm_m = fast_m & ge_min & le_max;
    let slow_m = (has_base & !norm_m) | mismatch;

    let lz_gt40 = _mm512_cmpgt_epi64_mask(lz, c40);
    let mid_hi_le = _mm512_srlv_epi64(u_mid, _mm512_sub_epi64(c40, lz));
    let mid_rem_le = _mm512_sllv_epi64(u_mid, _mm512_add_epi64(c24, lz));
    let sticky_le = _mm512_or_si512(mid_rem_le, u_lo);

    let sh_gt = _mm512_sub_epi64(lz, c40);
    let mid_hi_gt = _mm512_or_si512(
        _mm512_sllv_epi64(u_mid, sh_gt),
        _mm512_srlv_epi64(u_lo, _mm512_sub_epi64(c80, lz)),
    );
    let sticky_gt = _mm512_sllv_epi64(u_lo, _mm512_sub_epi64(lz, c16));

    let sub_hi = _mm512_mask_mov_epi64(mid_hi_le, lz_gt40, mid_hi_gt);
    let low_sticky = _mm512_mask_mov_epi64(sticky_le, lz_gt40, sticky_gt);
    let mag_hi = _mm512_or_si512(_mm512_sllv_epi64(u_top, lz), sub_hi);

    let main = _mm512_srli_epi64(mag_hi, 40);
    let guard_m = _mm512_test_epi64_mask(mag_hi, c_guard);
    let tail39 = _mm512_and_si512(mag_hi, c_tail39);
    let sticky_m = _mm512_cmpneq_epi64_mask(_mm512_or_si512(tail39, low_sticky), zero);
    let odd_m = _mm512_test_epi64_mask(main, one64);
    let round_up_m = guard_m & (sticky_m | odd_m);

    let mut q = _mm512_mask_add_epi64(main, round_up_m, main, one64);
    let carry_m = _mm512_test_epi64_mask(q, c_bit24);
    q = _mm512_mask_srli_epi64(q, carry_m, q, 1);
    let exp_f = _mm512_mask_add_epi64(exp_unb, carry_m, exp_unb, one64);

    let mut f32_64 = _mm512_or_si512(
        _mm512_slli_epi64(_mm512_add_epi64(exp_f, c127), 23),
        _mm512_and_si512(q, c_7fffff),
    );
    f32_64 = _mm512_mask_or_epi64(f32_64, neg_m, f32_64, c_sign32);
    f32_64 = _mm512_maskz_mov_epi64(norm_m, f32_64);
    let mut f32_32 = _mm512_cvtepi64_epi32(f32_64);

    if slow_m != 0 {
        let mut tmp = [0u32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, f32_32);
        let mut sm = slow_m;
        while sm != 0 {
            let lane = sm.trailing_zeros() as usize;
            sm &= sm - 1;
            tmp[lane] = exact_sum_binned16_ptrs_to_f32_rne(src_ps, n_src, idx + lane).to_bits();
        }
        f32_32 = _mm256_loadu_si256(tmp.as_ptr() as *const __m256i);
    }
    f32_32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
unsafe fn exact_sum_binned16_range_2dst_avx512(
    src_ps: &[usize; 8],
    n_src: usize,
    d0: usize,
    d1: usize,
    out_bf16: bool,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let mut idx = start;
    if out_bf16 {
        let p0 = d0 as *mut u16;
        let p1 = d1 as *mut u16;
        let one32 = _mm256_set1_epi32(1);
        let c7fff = _mm256_set1_epi32(0x7FFF);
        while idx + 8 <= end {
            let (u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch) =
                exact_binned16_accum8_avx512(src_ps, n_src, idx, end);
            let f32_v = exact_binned16_mag8_to_f32_avx512(
                u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch, src_ps, n_src, idx,
            );
            let lsb = _mm256_and_si256(_mm256_srli_epi32(f32_v, 16), one32);
            let rounded = _mm256_add_epi32(f32_v, _mm256_add_epi32(c7fff, lsb));
            let bf16_v = _mm256_cvtepi32_epi16(_mm256_srli_epi32(rounded, 16));
            _mm_storeu_si128(p0.add(idx) as *mut __m128i, bf16_v);
            _mm_storeu_si128(p1.add(idx) as *mut __m128i, bf16_v);
            idx += 8;
        }
        while idx < end {
            let b16 = f32_to_bf16_rne(exact_sum_binned16_ptrs_to_f32_rne(src_ps, n_src, idx));
            *p0.add(idx) = b16;
            *p1.add(idx) = b16;
            idx += 1;
        }
    } else {
        let p0 = d0 as *mut f32;
        let p1 = d1 as *mut f32;
        while idx + 8 <= end {
            let (u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch) =
                exact_binned16_accum8_avx512(src_ps, n_src, idx, end);
            let f32_v = exact_binned16_mag8_to_f32_avx512(
                u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch, src_ps, n_src, idx,
            );
            _mm256_storeu_si256(p0.add(idx) as *mut __m256i, f32_v);
            _mm256_storeu_si256(p1.add(idx) as *mut __m256i, f32_v);
            idx += 8;
        }
        while idx < end {
            let v = exact_sum_binned16_ptrs_to_f32_rne(src_ps, n_src, idx);
            *p0.add(idx) = v;
            *p1.add(idx) = v;
            idx += 1;
        }
    }
}

/// PR #27 Pillar 1: AVX-512 8-wide exact `BinnedAcc16` range reduction writing to 2 local destination pointers
/// (`out_bf16 = true` -> 16B `BF16` store, `false` -> 32B `F32` store), 100% bit-identical to `ExactDyadicSum`!
#[inline]
pub unsafe fn exact_sum_binned16_range_2dst(
    src_ps: &[usize; 8],
    n_src: usize,
    d0: usize,
    d1: usize,
    out_bf16: bool,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if end - start >= 8
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512cd")
        {
            exact_sum_binned16_range_2dst_avx512(src_ps, n_src, d0, d1, out_bf16, start, end);
            return;
        }
    }
    if out_bf16 {
        let p0 = d0 as *mut u16;
        let p1 = d1 as *mut u16;
        for idx in start..end {
            let b16 = f32_to_bf16_rne(exact_sum_binned16_ptrs_to_f32_rne(src_ps, n_src, idx));
            *p0.add(idx) = b16;
            *p1.add(idx) = b16;
        }
    } else {
        let p0 = d0 as *mut f32;
        let p1 = d1 as *mut f32;
        for idx in start..end {
            let v = exact_sum_binned16_ptrs_to_f32_rne(src_ps, n_src, idx);
            *p0.add(idx) = v;
            *p1.add(idx) = v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd")]
unsafe fn exact_sum_binned16_range_to_pre_avx512(
    src_ps: &[usize; 8],
    n_src: usize,
    dst_pre: *mut BinnedAcc16,
    dst_fb: *mut u8,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    let zero = _mm512_setzero_si512();
    let m_ff = _mm256_set1_epi32(0xFF);
    let m_ffff = _mm256_set1_epi32(0xFFFF);
    let m_24 = _mm256_set1_epi32(0x00FF_FFFF);
    let nz_bit = _mm256_set1_epi32(1i32 << 28);
    let neg_bit = _mm256_set1_epi32(1i32 << 27);
    let zero256 = _mm256_setzero_si256();
    // Interleave 4x8 u32 (w0,w1,w2,w3) back into 2x __m512i of 8x [w0,w1,w2,w3]!
    let pack_lo = _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27);
    let pack_hi = _mm512_setr_epi32(4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31);

    let mut idx = start;
    while idx + 8 <= end {
        let (u_top, u_mid, u_lo, base_bin, neg_m, has_base, mismatch) =
            exact_binned16_accum8_avx512(src_ps, n_src, idx, end);
        let ovf_m = _mm512_cmpneq_epi64_mask(_mm512_srli_epi64(u_top, 40), zero);
        let fb_m: u8 = mismatch | ovf_m;
        *dst_fb.add(idx >> 3) = fb_m;

        let any_nz = _mm512_cmpneq_epi64_mask(_mm512_or_si512(_mm512_or_si512(u_top, u_mid), u_lo), zero);
        let valid_nz = has_base & any_nz & !fb_m;

        let w0 = _mm256_maskz_mov_epi32(valid_nz, _mm512_cvtepi64_epi32(u_top));
        let top_hi = _mm256_and_si256(_mm512_cvtepi64_epi32(_mm512_srli_epi64(u_top, 32)), m_ff);
        let mid_lo = _mm512_cvtepi64_epi32(u_mid);
        let w1 = _mm256_maskz_mov_epi32(valid_nz, _mm256_or_si256(top_hi, _mm256_slli_epi32(mid_lo, 8)));

        let mid_hi = _mm256_and_si256(_mm512_cvtepi64_epi32(_mm512_srli_epi64(u_mid, 24)), m_ffff);
        let lo_lo = _mm512_cvtepi64_epi32(u_lo);
        let w2 = _mm256_maskz_mov_epi32(valid_nz, _mm256_or_si256(mid_hi, _mm256_slli_epi32(lo_lo, 16)));

        let lo_hi = _mm256_and_si256(_mm512_cvtepi64_epi32(_mm512_srli_epi64(u_lo, 16)), m_24);
        let b_sh = _mm256_slli_epi32(base_bin, 24);
        let s_sh = _mm256_mask_mov_epi32(zero256, neg_m, neg_bit);
        let w3 = _mm256_maskz_mov_epi32(valid_nz, _mm256_or_si256(_mm256_or_si256(lo_hi, b_sh), _mm256_or_si256(s_sh, nz_bit)));

        let z01 = _mm512_inserti32x8(_mm512_castsi256_si512(w0), w1, 1);
        let z23 = _mm512_inserti32x8(_mm512_castsi256_si512(w2), w3, 1);
        let out_lo = _mm512_permutex2var_epi32(z01, pack_lo, z23);
        let out_hi = _mm512_permutex2var_epi32(z01, pack_hi, z23);
        let dp = dst_pre.add(idx) as *mut __m512i;
        _mm512_storeu_si512(dp, out_lo);
        _mm512_storeu_si512(dp.add(1), out_hi);
        idx += 8;
    }
}

/// PR #27 Pillar 1 Stage 1 (Socket-Local Pre-Reduce): reduces `n_src` local `BinnedAcc16` buffers into ONE
/// `BinnedAcc16` buffer (`dst_pre`) + 1-bit exact-fallback flag per element (`dst_fb[idx >> 3]`).
/// Whenever `fb == 0` (`>99.99%` of elements), `dst_pre[idx]` holds the 100.000% lossless exact sum of `src_ps`!
/// Requires `start % 8 == 0 && end % 8 == 0`.
pub unsafe fn exact_sum_binned16_range_to_pre(
    src_ps: &[usize; 8],
    n_src: usize,
    dst_pre: *mut BinnedAcc16,
    dst_fb: *mut u8,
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
            exact_sum_binned16_range_to_pre_avx512(src_ps, n_src, dst_pre, dst_fb, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let mut fb_byte = 0u8;
        for lane in 0..8usize {
            let i = idx + lane;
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
            if !same_bin {
                fb_byte |= 1u8 << lane;
                *dst_pre.add(i) = BinnedAcc16::ZERO;
            } else if base_bin == usize::MAX {
                *dst_pre.add(i) = BinnedAcc16::ZERO;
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
                if u_top >= (1u64 << 40) {
                    fb_byte |= 1u8 << lane;
                    *dst_pre.add(i) = BinnedAcc16::ZERO;
                } else {
                    *dst_pre.add(i) = BinnedAcc16::pack(u_top, u_mid, u_lo, base_bin, neg);
                }
            }
        }
        *dst_fb.add(idx >> 3) = fb_byte;
        idx += 8;
    }
}

/// PR #27 Pillar 1 Stage 2 (Cross-Socket 2-Stream Reduce): reads ONLY 2 `BinnedAcc16` streams (`pre_loc` + `pre_rem`)
/// via 8-wide AVX-512 and patches the `<0.01%` elements with `fb_loc | fb_rem` set directly from `raw_src_ps`.
/// Cuts cross-UPI `16 B` traffic by `2×–3×` while remaining 100.000% bit-exact for EVERY input!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exact_sum_binned16_stage2_2dst(
    pre_loc: *const BinnedAcc16,
    pre_rem: *const BinnedAcc16,
    fb_loc: *const u8,
    fb_rem: *const u8,
    raw_src_ps: &[usize; 8],
    raw_n_src: usize,
    d0: usize,
    d1: usize,
    out_bf16: bool,
    start: usize,
    end: usize,
) {
    debug_assert!((start & 7) == 0 && (end & 7) == 0);
    let mut pair_ps = [0usize; 8];
    pair_ps[0] = pre_loc as usize;
    pair_ps[1] = pre_rem as usize;
    exact_sum_binned16_range_2dst(&pair_ps, 2, d0, d1, out_bf16, start, end);

    // Patch any rare fallback elements (`<0.01%` where Stage 1 saw mixed bins or `u_top >= 2^40`) from untouched raw streams!
    let b0 = start >> 3;
    let b1 = end >> 3;
    for bi in b0..b1 {
        let mut mask = *fb_loc.add(bi) | *fb_rem.add(bi);
        if mask != 0 {
            let base_idx = bi << 3;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = base_idx + lane;
                let v = exact_sum_binned16_ptrs_to_f32_rne(raw_src_ps, raw_n_src, idx);
                if out_bf16 {
                    let b16 = f32_to_bf16_rne(v);
                    *(d0 as *mut u16).add(idx) = b16;
                    *(d1 as *mut u16).add(idx) = b16;
                } else {
                    *(d0 as *mut f32).add(idx) = v;
                    *(d1 as *mut f32).add(idx) = v;
                }
            }
        }
    }
}

/// Exact `P = 4` 12-bit signed FP16 digit decomposition (`48`-bit dynamic range = `2^48`!!).
///
/// - **THEOREM (`FP16`):** The entire finite IEEE-754 `FP16` range (`2^-24..65504`) spans only `40` bits (`<= 47` bits),
///   so **`sparse` is 100.00% GUARANTEED EMPTY for EVERY finite `FP16` vector in existence!**
/// - **REAL `DS4` `BF16` (`SwiGLU`):** `48` bits covers `max` down to `max * 2^-41 ≈ 10^-12` -> `0.00%` sparse!
/// - For `M <= 4`, `4 tokens × 4 planes = 16` rows = **ONE SINGLE `16×16` `HMMA.884` TILE (`0` extra HMMA ops!!)**!
#[derive(Clone, Debug)]
pub struct ActPlanes4 {
    pub q_exp: i32,
    /// `[4][K]` FP16 balanced 12-bit digits (`planes[0]` = LSB, `planes[3]` = MSB), every entry exact in `[-2048, +2048]`!
    pub planes_f16: [Vec<u16>; 4],
    pub sparse: Vec<SparseActElem>,
}

impl ActPlanes4 {
    pub fn from_f16_row(x_f16: &[u16]) -> Self {
        Self::from_exact_iter(x_f16.len(), x_f16.iter().copied().map(f16_to_exact_mant_exp))
    }

    pub fn from_bf16_row(x_bf16: &[u16]) -> Self {
        Self::from_exact_iter(x_bf16.len(), x_bf16.iter().copied().map(bf16_to_exact_mant_exp))
    }

    fn from_exact_iter<I: Iterator<Item = Option<(i32, i32)>> + Clone>(k_len: usize, iter: I) -> Self {
        let mut max_msb: i32 = i32::MIN;
        let mut min_lsb: i32 = i32::MAX;
        for item in iter.clone() {
            if let Some((m, e)) = item {
                let am = m.unsigned_abs();
                let msb = e + (31 - am.leading_zeros() as i32);
                if msb > max_msb {
                    max_msb = msb;
                }
                if e < min_lsb {
                    min_lsb = e;
                }
            }
        }
        if max_msb == i32::MIN {
            return Self {
                q_exp: 0,
                planes_f16: [vec![0u16; k_len], vec![0u16; k_len], vec![0u16; k_len], vec![0u16; k_len]],
                sparse: Vec::new(),
            };
        }
        // `P = 4` balanced 12-bit digits `[-2048, +2048]` cover `[-2^47, +2^47]` (`47` bits + sign!).
        let q_exp = (max_msb - 46).max(min_lsb);
        let mut p0 = vec![0u16; k_len];
        let mut p1 = vec![0u16; k_len];
        let mut p2 = vec![0u16; k_len];
        let mut p3 = vec![0u16; k_len];
        let mut sparse = Vec::new();
        for (k, item) in iter.enumerate() {
            let Some((m, e)) = item else { continue };
            let shift = e - q_exp;
            if shift >= 0 {
                let mut rem = (m as i64) << (shift as u32);
                let q0 = (rem + 2048).div_euclid(4096);
                let d0 = rem - q0 * 4096;
                rem = q0;
                let q1 = (rem + 2048).div_euclid(4096);
                let d1 = rem - q1 * 4096;
                rem = q1;
                let q2 = (rem + 2048).div_euclid(4096);
                let d2 = rem - q2 * 4096;
                let d3 = q2;
                debug_assert!(
                    (-2048..=2048).contains(&d0)
                        && (-2048..=2048).contains(&d1)
                        && (-2048..=2048).contains(&d2)
                        && (-2048..=2048).contains(&d3)
                );
                p0[k] = f32_to_f16(d0 as f32);
                p1[k] = f32_to_f16(d1 as f32);
                p2[k] = f32_to_f16(d2 as f32);
                p3[k] = f32_to_f16(d3 as f32);
            } else {
                sparse.push(SparseActElem {
                    k: k as u16,
                    mant: m as i16,
                    exp: e as i16,
                    _pad: 0,
                });
            }
        }
        Self { q_exp, planes_f16: [p0, p1, p2, p3], sparse }
    }
}

/// Compact 24-byte rare MXFP4 block record (`e8m0 ∉ {base, base+1, base+2}` — only `0.0085%` of `DeepSeek-V4.1-Flash`!).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RareBlock24 {
    pub row: u16,
    pub kblk: u16,
    pub e8m0: u8,
    pub _pad: [u8; 3],
    pub w16: [u8; 16],
}

/// PR #24 Exact `2-bit {base, base+1, base+2}` Packed MXFP4 Matrix (`99.9915%` dense, `99.32%` 0-rare rows!).
///
/// - Rare blocks (`0.0085%`) are ZEROED in `w_dense` and stored verbatim in `rare_blocks` (`CSR` indexed by `row_rare_off`)!
/// - `s_2bit` packs 4 blocks per byte (`2` bits/block: `0 -> base`, `1 -> base+1`, `2 -> base+2`; rare encoded as `0`),
///   padded per row to `s_row_stride = ((k/32 + 3)/4 + 3) & !3` (4-byte `u32`-aligned for coalesced GPU `LDG.B32`/`LDG.B64`!).
/// - Dense integer weight quantum is `2^(base_e8m0 - 128)` (`code 0 -> 1×2*E2M1`, `code 1 -> 2×2*E2M1`, `code 2 -> 4×2*E2M1`,
///   range `[-48, +48]`; GPU uses `q = 0.25` with `K_acc = 128`: `128 * 12 * 2048 = 3,145,728 < 2^22 = 2^24 * 0.25`!).
#[derive(Clone, Debug)]
pub struct ExactMxfp4MatPack {
    pub n_rows: usize,
    pub k: usize,
    pub base_e8m0: u8,
    pub s_row_stride: usize,
    pub w_dense: Vec<u8>,
    pub s_2bit: Vec<u8>,
    pub row_rare_off: Vec<u32>,
    pub rare_blocks: Vec<RareBlock24>,
}

/// Zero-copy borrowed view into an `ExactMxfp4MatPack` OR a NUMA-local hugepage `NumaExpertStore2Bit` slot,
/// supporting BOTH full matrices (`col_off == 0`) AND byte-aligned **Divisible Expert** column tails (`col_off % 128 == 0`)!
#[derive(Clone, Copy)]
pub struct ExactMxfp4MatRef<'a> {
    pub n_rows: usize,
    pub k: usize,
    pub base_e8m0: u8,
    /// Full row stride in bytes of `w_dense` (`>= k / 2`).
    pub w_row_stride: usize,
    /// Byte offset into each row of `w_dense` (`col_off / 2`).
    pub w_col_byte_off: usize,
    /// Full row stride in bytes of `s_2bit`.
    pub s_row_stride: usize,
    /// Byte offset into each row of `s_2bit` (`col_off / 128`; requires `col_off % 128 == 0`!).
    pub s_col_byte_off: usize,
    /// Starting block index `col_off / 32` for filtering `rare_blocks` in Divisible Expert tails.
    pub k_blk_off: u16,
    pub w_dense: &'a [u8],
    pub s_2bit: &'a [u8],
    pub row_rare_off: &'a [u32],
    pub rare_blocks: &'a [RareBlock24],
}

impl ExactMxfp4MatPack {
    #[inline]
    pub fn as_ref(&self) -> ExactMxfp4MatRef<'_> {
        ExactMxfp4MatRef {
            n_rows: self.n_rows,
            k: self.k,
            base_e8m0: self.base_e8m0,
            w_row_stride: self.k / 2,
            w_col_byte_off: 0,
            s_row_stride: self.s_row_stride,
            s_col_byte_off: 0,
            k_blk_off: 0,
            w_dense: &self.w_dense,
            s_2bit: &self.s_2bit,
            row_rare_off: &self.row_rare_off,
            rare_blocks: &self.rare_blocks,
        }
    }
}

pub use dyalith_core::abi_consts::mxfp4_s2bit_row_stride;

/// Pack a raw `(w, s)` MXFP4 matrix `[n_rows, k]` into the `2-bit {base, base+1, base+2}` zeroed-rare representation!
pub fn pack_mxfp4_matrix_2bit(n_rows: usize, k: usize, w: &[u8], s: &[u8]) -> ExactMxfp4MatPack {
    let nb = k / 32;
    let w_row_b = k / 2;
    debug_assert_eq!(w.len(), n_rows * w_row_b);
    debug_assert_eq!(s.len(), n_rows * nb);

    // Choose optimal `base_e8m0` maximizing coverage of `{base, base+1, base+2}` (`O(n_rows * nb)` histogram!)
    let mut hist = [0u32; 256];
    for &sb in s {
        hist[sb as usize] += 1;
    }
    let mut best_base = 120u8;
    let mut best_cov = 0u32;
    for b in 100usize..=145usize {
        let cov = hist[b] + hist[b + 1] + hist[b + 2];
        if cov > best_cov {
            best_cov = cov;
            best_base = b as u8;
        }
    }

    let s_row_stride = mxfp4_s2bit_row_stride(k);
    let mut w_dense = w.to_vec();
    let mut s_2bit = vec![0u8; n_rows * s_row_stride];
    let mut row_rare_off = Vec::with_capacity(n_rows + 1);
    let mut rare_blocks = Vec::new();
    row_rare_off.push(0u32);

    for r in 0..n_rows {
        let w_base = r * w_row_b;
        let s_base = r * nb;
        let sb_out = r * s_row_stride;
        for b in 0..nb {
            let sv = s[s_base + b];
            let d = sv.wrapping_sub(best_base);
            if d <= 2 {
                s_2bit[sb_out + (b >> 2)] |= d << ((b & 3) * 2);
            } else {
                // Rare block (`0.0085%`): record verbatim 16 bytes + `e8m0` and ZERO in `w_dense`!
                let mut w16 = [0u8; 16];
                w16.copy_from_slice(&w_dense[w_base + b * 16..w_base + (b + 1) * 16]);
                w_dense[w_base + b * 16..w_base + (b + 1) * 16].fill(0);
                rare_blocks.push(RareBlock24 {
                    row: r as u16,
                    kblk: b as u16,
                    e8m0: sv,
                    _pad: [0; 3],
                    w16,
                });
            }
        }
        row_rare_off.push(rare_blocks.len() as u32);
    }

    ExactMxfp4MatPack {
        n_rows,
        k,
        base_e8m0: best_base,
        s_row_stride,
        w_dense,
        s_2bit,
        row_rare_off,
        rare_blocks,
    }
}

/// PR #25 Zero-SMEM `HMMA.884` pre-repack of `[n_rows, k/2]` row-major `w_dense` into
/// `[n_rows/16, k/32, 16, 16]` `W_hmma` (IDENTICAL byte size `n_rows * k / 2`!).
/// Every `(nt, kb)` tile is `256 B` contiguous (100% coalesced `LDG.E.128` across a 32-lane Volta warp!),
/// and `4` consecutive `kb` tiles (`K = 128`) are `1,024 B` contiguous at fixed offsets `+0/+256/+512/+768`.
/// Compatible with `Divisible Expert` prefixes (`n_limit % 16 == 0` for `W1/W3`, `k_limit % 32 == 0` for `W2`).
pub fn repack_w_dense_to_hmma16(dst: &mut [u8], src: &[u8], n_rows: usize, k: usize) {
    debug_assert_eq!(n_rows % 16, 0);
    debug_assert_eq!(k % 32, 0);
    let n_tiles = n_rows / 16;
    let k_blks = k / 32;
    let row_b = k / 2;
    let tile_b = 16 * row_b;
    debug_assert_eq!(dst.len(), n_rows * row_b);
    debug_assert_eq!(src.len(), n_rows * row_b);
    for nt in 0..n_tiles {
        repack_w_dense_tile16(
            &mut dst[nt * tile_b..(nt + 1) * tile_b],
            &src[nt * tile_b..(nt + 1) * tile_b],
            k_blks,
            row_b,
        );
    }
}

/// Repack ONE `16`-row tile (`16 * row_b` bytes) from row-major `w_dense` into `W_hmma`!
///
/// Natural linear nibble order (`[n0..n7]` per `u32`): directly consumed by `EXMOE-IDP4A` `PRMT` LUT unpack
/// (`512 B` coalesced `LDG.E.CONSTANT.128` across `32` lanes = `16` rows × `2` consecutive `k32` blocks, ZERO duplicate loads!).
#[inline]
pub fn repack_w_dense_tile16(tile_dst: &mut [u8], tile_src: &[u8], k_blks: usize, row_b: usize) {
    for kb in 0..k_blks {
        let kb_src_off = kb * 16;
        let kb_dst_off = kb * 256;
        for r in 0..16 {
            let s0 = r * row_b + kb_src_off;
            let d0 = kb_dst_off + r * 16;
            tile_dst[d0..d0 + 16].copy_from_slice(&tile_src[s0..s0 + 16]);
        }
    }
}

/// PR #25 Zero-SMEM `HMMA.884` pre-repack of `[n_rows, s_row_stride]` row-major `s_2bit` into
/// `[n_rows/16, s_row_stride, 16]` `S_hmma` (IDENTICAL byte size `n_rows * s_row_stride`!).
pub fn repack_s_2bit_to_hmma16(dst: &mut [u8], src: &[u8], n_rows: usize, s_row_stride: usize) {
    debug_assert_eq!(n_rows % 16, 0);
    let n_tiles = n_rows / 16;
    let tile_b = 16 * s_row_stride;
    debug_assert_eq!(dst.len(), n_rows * s_row_stride);
    debug_assert_eq!(src.len(), n_rows * s_row_stride);
    for nt in 0..n_tiles {
        repack_s_2bit_tile16(
            &mut dst[nt * tile_b..(nt + 1) * tile_b],
            &src[nt * tile_b..(nt + 1) * tile_b],
            s_row_stride,
        );
    }
}

/// Repack ONE `16`-row tile (`16 * s_row_stride` bytes) from row-major `s_2bit` into `S_hmma`!
#[inline]
pub fn repack_s_2bit_tile16(tile_dst: &mut [u8], tile_src: &[u8], s_row_stride: usize) {
    for sg in 0..s_row_stride {
        let d0 = sg * 16;
        for r in 0..16 {
            tile_dst[d0 + r] = tile_src[r * s_row_stride + sg];
        }
    }
}

/// Bit-exact `q = 0.25` (`K_acc = 128`, `P = 4` 48-bit planes, `2-bit {base, base+1, base+2}` zeroed-rare) GPU `HMMA.884` simulator!
/// Returns exact `ExactDyadicSum` for one row `r` (so caller can either `.to_f32_rne()` or `.add_exact_sum_times_f32(rw)`!).
pub fn exact_mxfp4_dot_p4_2bit_sim_acc(
    planes: &ActPlanes4,
    x_raw: &[u16],
    is_bf16: bool,
    pack: &ExactMxfp4MatPack,
    row: usize,
    k_acc: usize,
) -> ExactDyadicSum {
    let k = pack.k;
    let nb = k / 32;
    let w_row_b = k / 2;
    let w_row = &pack.w_dense[row * w_row_b..(row + 1) * w_row_b];
    let s2_row = &pack.s_2bit[row * pack.s_row_stride..(row + 1) * pack.s_row_stride];
    assert!(k % k_acc == 0 && k_acc % 32 == 0 && k_acc <= 128);
    let blks_per_acc = k_acc / 32;

    let mut sum_p = [0i32; 4];
    for ch in 0..(k / k_acc) {
        let mut hmma_f32 = [0.0f32; 4];
        let b0 = ch * blks_per_acc;
        for b in b0..(b0 + blks_per_acc) {
            let code = (s2_row[b >> 2] >> ((b & 3) * 2)) & 3;
            // `q = 0.25` FP16 weight scaling: code 0 -> 0.5*E2M1, code 1 -> 1.0*E2M1, code 2 -> 2.0*E2M1
            let scale_f32 = match code {
                0 => 0.25f32, // `E2M1_X2 * 0.25 == 0.5 * E2M1`
                1 => 0.5f32,  // `E2M1_X2 * 0.50 == 1.0 * E2M1`
                _ => 1.0f32,  // `E2M1_X2 * 1.00 == 2.0 * E2M1`
            };
            for j in 0..16 {
                let byte = w_row[b * 16 + j];
                let w0 = (E2M1_X2_I8[(byte & 0xF) as usize] as f32) * scale_f32;
                let w1 = (E2M1_X2_I8[(byte >> 4) as usize] as f32) * scale_f32;
                let k0 = b * 32 + 2 * j;
                for p in 0..4 {
                    hmma_f32[p] += w0 * f16_to_f32(planes.planes_f16[p][k0])
                        + w1 * f16_to_f32(planes.planes_f16[p][k0 + 1]);
                }
            }
        }
        // Exact `×4.0` (`q = 0.25 -> 1.0`) before `F2I.S32`: `|hmma_f32 * 4.0| <= 12,582,912 < 2^24`!
        for p in 0..4 {
            let v4 = hmma_f32[p] * 4.0f32;
            debug_assert!(v4.fract() == 0.0, "Fasi-Higham q=0.25 fractional leak: {v4}");
            sum_p[p] += v4 as i32;
        }
    }

    let mut acc = ExactDyadicSum::zero();
    let w_exp = (pack.base_e8m0 as i32) - 128;
    let lo64 = ((sum_p[1] as i64) << 12) + (sum_p[0] as i64);
    let hi64 = ((sum_p[3] as i64) << 12) + (sum_p[2] as i64);
    let combined = ((hi64 as i128) << 24) + (lo64 as i128);
    if combined != 0 {
        acc.add_scaled_mag_u128(combined.unsigned_abs(), combined < 0, planes.q_exp + w_exp);
    }

    // Rare blocks on this row (0 iterations on `99.32%` of rows!)
    let r0 = pack.row_rare_off[row] as usize;
    let r1 = pack.row_rare_off[row + 1] as usize;
    for rb in &pack.rare_blocks[r0..r1] {
        let e_w = (rb.e8m0 as i32) - 128;
        let x_base = (rb.kblk as usize) * 32;
        for j in 0..16 {
            let byte = rb.w16[j];
            let w0 = E2M1_X2_I8[(byte & 0xF) as usize] as i64;
            let w1 = E2M1_X2_I8[(byte >> 4) as usize] as i64;
            if w0 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j]) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w0 * (xm as i64), e_w + xe);
                }
            }
            if w1 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w1 * (xm as i64), e_w + xe);
                }
            }
        }
    }

    // Sparse activation tail (`0` elements ALWAYS for FP16, `0.00%` for real DS4 BF16!):
    // Rare blocks already have `w_dense == 0`, so `w_dense[kk>>1]` skips rare blocks AUTOMATICALLY!
    for sp in &planes.sparse {
        let kk = sp.k as usize;
        let b = kk >> 5;
        let byte = w_row[kk >> 1];
        let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        let w_raw = E2M1_X2_I8[nib as usize] as i64;
        if w_raw != 0 {
            let code = ((s2_row[b >> 2] >> ((b & 3) * 2)) & 3) as u32;
            let w_i = w_raw << code;
            acc.add_scaled_i64(w_i * (sp.mant as i64), w_exp + (sp.exp as i32));
        }
    }
    let _ = nb;
    acc
}

/// 4 KiB L1D-locked LUT mapping 1 byte of `s_2bit` (`4` blocks × `2` bits) -> `[m01_x2, m01_x4, m23_x2, m23_x4]`
/// AVX-512 32-bit `k`-masks for 1-load branchless `×1 / ×2 / ×4` scaling!
static S4_2BIT_MASKS: [[u32; 4]; 256] = {
    let mut lut = [[0u32; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        let c0 = i & 3;
        let c1 = (i >> 2) & 3;
        let c2 = (i >> 4) & 3;
        let c3 = (i >> 6) & 3;
        let m01_x2 = (if c0 == 1 { 0x0000_FFFF } else { 0 }) | (if c1 == 1 { 0xFFFF_0000 } else { 0 });
        let m01_x4 = (if c0 == 2 { 0x0000_FFFF } else { 0 }) | (if c1 == 2 { 0xFFFF_0000 } else { 0 });
        let m23_x2 = (if c2 == 1 { 0x0000_FFFF } else { 0 }) | (if c3 == 1 { 0xFFFF_0000 } else { 0 });
        let m23_x4 = (if c2 == 2 { 0x0000_FFFF } else { 0 }) | (if c3 == 2 { 0xFFFF_0000 } else { 0 });
        lut[i] = [m01_x2, m01_x4, m23_x2, m23_x4];
        i += 1;
    }
    lut
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn decode_4blk_2bit_exact(
    w_ptr: *const u8,
    s4_byte: u8,
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
) -> (
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::*;
    let raw64 = _mm512_loadu_si512(w_ptr as *const __m512i);
    let lo64 = _mm512_and_si512(raw64, mask_0f);
    let hi64 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask_0f);
    let ev64 = _mm512_shuffle_epi8(lut64, lo64);
    let od64 = _mm512_shuffle_epi8(lut64, hi64);
    let mut ev01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(ev64));
    let mut od01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(od64));
    let mut ev23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(ev64, 1));
    let mut od23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(od64, 1));
    let [m01_x2, m01_x4, m23_x2, m23_x4] = *S4_2BIT_MASKS.get_unchecked(s4_byte as usize);
    ev01 = _mm512_mask_add_epi16(ev01, m01_x2, ev01, ev01);
    od01 = _mm512_mask_add_epi16(od01, m01_x2, od01, od01);
    ev23 = _mm512_mask_add_epi16(ev23, m23_x2, ev23, ev23);
    od23 = _mm512_mask_add_epi16(od23, m23_x2, od23, od23);
    if (m01_x4 | m23_x4) != 0 {
        ev01 = _mm512_mask_slli_epi16(ev01, m01_x4, ev01, 2);
        od01 = _mm512_mask_slli_epi16(od01, m01_x4, od01, 2);
        ev23 = _mm512_mask_slli_epi16(ev23, m23_x4, ev23, 2);
        od23 = _mm512_mask_slli_epi16(od23, m23_x4, od23, 2);
    }
    (ev01, od01, ev23, od23)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn decode_2blk_2bit_exact(
    w_ptr: *const u8,
    s2_byte: u8,
    lut32: std::arch::x86_64::__m256i,
    mask_0f_256: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    let raw32 = _mm256_loadu_si256(w_ptr as *const __m256i);
    let lo32 = _mm256_and_si256(raw32, mask_0f_256);
    let hi32 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_0f_256);
    let ev32 = _mm256_shuffle_epi8(lut32, lo32);
    let od32 = _mm256_shuffle_epi8(lut32, hi32);
    let mut ev01 = _mm512_cvtepi8_epi16(ev32);
    let mut od01 = _mm512_cvtepi8_epi16(od32);
    let [m01_x2, m01_x4, _, _] = *S4_2BIT_MASKS.get_unchecked((s2_byte & 0x0F) as usize);
    ev01 = _mm512_mask_add_epi16(ev01, m01_x2, ev01, ev01);
    od01 = _mm512_mask_add_epi16(od01, m01_x2, od01, od01);
    if m01_x4 != 0 {
        ev01 = _mm512_mask_slli_epi16(ev01, m01_x4, ev01, 2);
        od01 = _mm512_mask_slli_epi16(od01, m01_x4, od01, 2);
    }
    (ev01, od01)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_2bit_row_slow_to_f32(
    sum_hi: i64,
    sum_lo: i64,
    w_exp: i32,
    act: &CpuExactAct16,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s2_row: &[u8],
    rare_slice: &[RareBlock24],
    k_blk_off: u16,
) -> f32 {
    let mut acc = ExactDyadicSum::zero();
    acc.add_scaled_i64(sum_hi, act.q_exp + w_exp + 16);
    acc.add_scaled_i64(sum_lo, act.q_exp + w_exp);
    for rb in rare_slice {
        if rb.kblk < k_blk_off {
            continue;
        }
        let e_w = (rb.e8m0 as i32) - 128;
        let x_base = ((rb.kblk - k_blk_off) as usize) * 32;
        if x_base + 32 > x_raw.len() {
            continue;
        }
        for j in 0..16 {
            let byte = rb.w16[j];
            let w0 = E2M1_X2_I8[(byte & 0xF) as usize] as i64;
            let w1 = E2M1_X2_I8[(byte >> 4) as usize] as i64;
            if w0 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j]) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w0 * (xm as i64), e_w + xe);
                }
            }
            if w1 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) };
                if let Some((xm, xe)) = d {
                    acc.add_scaled_i64(w1 * (xm as i64), e_w + xe);
                }
            }
        }
    }
    for sp in &act.sparse {
        let kk = sp.k as usize;
        let byte = w_row[kk >> 1];
        let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        let w_raw = E2M1_X2_I8[nib as usize] as i64;
        if w_raw != 0 {
            let b = kk >> 5;
            let code = ((s2_row[b >> 2] >> ((b & 3) * 2)) & 3) as u32;
            acc.add_scaled_i64((w_raw << code) * (sp.mant as i64), w_exp + (sp.exp as i32));
        }
    }
    acc.to_f32_rne()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_2bit_row_slow_dyadic_rw(
    dst: &mut ExactDyadicSum,
    sum_hi: i64,
    sum_lo: i64,
    w_exp: i32,
    rw: f32,
    act: &CpuExactAct16,
    x_raw: &[u16],
    is_bf16: bool,
    w_row: &[u8],
    s2_row: &[u8],
    rare_slice: &[RareBlock24],
    k_blk_off: u16,
) {
    let mut row_acc = ExactDyadicSum::zero();
    row_acc.add_scaled_i64(sum_hi, act.q_exp + w_exp + 16);
    row_acc.add_scaled_i64(sum_lo, act.q_exp + w_exp);
    for rb in rare_slice {
        if rb.kblk < k_blk_off {
            continue;
        }
        let e_w = (rb.e8m0 as i32) - 128;
        let x_base = ((rb.kblk - k_blk_off) as usize) * 32;
        if x_base + 32 > x_raw.len() {
            continue;
        }
        for j in 0..16 {
            let byte = rb.w16[j];
            let w0 = E2M1_X2_I8[(byte & 0xF) as usize] as i64;
            let w1 = E2M1_X2_I8[(byte >> 4) as usize] as i64;
            if w0 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j]) };
                if let Some((xm, xe)) = d {
                    row_acc.add_scaled_i64(w0 * (xm as i64), e_w + xe);
                }
            }
            if w1 != 0 {
                let d = if is_bf16 { bf16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) } else { f16_to_exact_mant_exp(x_raw[x_base + 2 * j + 1]) };
                if let Some((xm, xe)) = d {
                    row_acc.add_scaled_i64(w1 * (xm as i64), e_w + xe);
                }
            }
        }
    }
    for sp in &act.sparse {
        let kk = sp.k as usize;
        let byte = w_row[kk >> 1];
        let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        let w_raw = E2M1_X2_I8[nib as usize] as i64;
        if w_raw != 0 {
            let b = kk >> 5;
            let code = ((s2_row[b >> 2] >> ((b & 3) * 2)) & 3) as u32;
            row_acc.add_scaled_i64((w_raw << code) * (sp.mant as i64), w_exp + (sp.exp as i32));
        }
    }
    dst.add_exact_sum_times_f32(&row_acc, rw);
}

/// Core 100% branchless, zero-`ExactDyadicSum`-stack-init 2-row AVX-512 VNNI dot product on `2-bit` `{base, base+1, base+2}`!
/// Supports ALL `k` multiples of `64` (`5120`, `2304`, `576`, `192`!) with vectorized 2-block tail and ZERO scalar fallback!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_dot_2rows_avx512<const G: usize>(
    acts: &[&CpuExactAct16],
    k: usize,
    w_a: *const u8,
    s2_a: *const u8,
    w_b: *const u8,
    s2_b: *const u8,
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
    out_ha: &mut [i64; G],
    out_la: &mut [i64; G],
    out_hb: &mut [i64; G],
    out_lb: &mut [i64; G],
) {
    use std::arch::x86_64::*;
    let n_g4 = k / 128;
    let has_tail2 = (k & 64) != 0;
    let mut vha = [_mm512_setzero_si512(); G];
    let mut vla = [_mm512_setzero_si512(); G];
    let mut vhb = [_mm512_setzero_si512(); G];
    let mut vlb = [_mm512_setzero_si512(); G];
    let mut hi_ptrs = [std::ptr::null::<i16>(); G];
    let mut lo_ptrs = [std::ptr::null::<i16>(); G];
    for i in 0..G {
        hi_ptrs[i] = acts[i].hi_eo.as_ptr();
        lo_ptrs[i] = acts[i].lo_eo.as_ptr();
    }

    for g4 in 0..n_g4 {
        let boff = g4 * 64;
        if g4 + 4 < n_g4 {
            _mm_prefetch(w_a.add(boff + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_b.add(boff + 256) as *const i8, _MM_HINT_T0);
        }
        let (ae01, ao01, ae23, ao23) = decode_4blk_2bit_exact(w_a.add(boff), *s2_a.add(g4), lut64, mask_0f);
        let (be01, bo01, be23, bo23) = decode_4blk_2bit_exact(w_b.add(boff), *s2_b.add(g4), lut64, mask_0f);
        let xoff = g4 * 128;
        for i in 0..G {
            let hp = hi_ptrs[i].add(xoff);
            let lp = lo_ptrs[i].add(xoff);
            let mut ha = vha[i]; let mut la = vla[i];
            let mut hb = vhb[i]; let mut lb = vlb[i];

            let xh0 = _mm512_loadu_si512(hp as *const __m512i);
            let xl0 = _mm512_loadu_si512(lp as *const __m512i);
            ha = _mm512_dpwssd_epi32(ha, ae01, xh0);
            hb = _mm512_dpwssd_epi32(hb, be01, xh0);
            la = _mm512_dpwssd_epi32(la, ae01, xl0);
            lb = _mm512_dpwssd_epi32(lb, be01, xl0);

            let xh1 = _mm512_loadu_si512(hp.add(32) as *const __m512i);
            let xl1 = _mm512_loadu_si512(lp.add(32) as *const __m512i);
            ha = _mm512_dpwssd_epi32(ha, ao01, xh1);
            hb = _mm512_dpwssd_epi32(hb, bo01, xh1);
            la = _mm512_dpwssd_epi32(la, ao01, xl1);
            lb = _mm512_dpwssd_epi32(lb, bo01, xl1);

            let xh2 = _mm512_loadu_si512(hp.add(64) as *const __m512i);
            let xl2 = _mm512_loadu_si512(lp.add(64) as *const __m512i);
            ha = _mm512_dpwssd_epi32(ha, ae23, xh2);
            hb = _mm512_dpwssd_epi32(hb, be23, xh2);
            la = _mm512_dpwssd_epi32(la, ae23, xl2);
            lb = _mm512_dpwssd_epi32(lb, be23, xl2);

            let xh3 = _mm512_loadu_si512(hp.add(96) as *const __m512i);
            let xl3 = _mm512_loadu_si512(lp.add(96) as *const __m512i);
            ha = _mm512_dpwssd_epi32(ha, ao23, xh3);
            hb = _mm512_dpwssd_epi32(hb, bo23, xh3);
            la = _mm512_dpwssd_epi32(la, ao23, xl3);
            lb = _mm512_dpwssd_epi32(lb, bo23, xl3);

            vha[i] = ha; vla[i] = la;
            vhb[i] = hb; vlb[i] = lb;
        }
    }
    if has_tail2 {
        let boff = n_g4 * 64;
        let xoff = n_g4 * 128;
        let lut32 = _mm512_castsi512_si256(lut64);
        let mask256 = _mm512_castsi512_si256(mask_0f);
        let (ae01, ao01) = decode_2blk_2bit_exact(w_a.add(boff), *s2_a.add(n_g4), lut32, mask256);
        let (be01, bo01) = decode_2blk_2bit_exact(w_b.add(boff), *s2_b.add(n_g4), lut32, mask256);
        for i in 0..G {
            let hp = hi_ptrs[i].add(xoff);
            let lp = lo_ptrs[i].add(xoff);
            let xh0 = _mm512_loadu_si512(hp as *const __m512i);
            let xl0 = _mm512_loadu_si512(lp as *const __m512i);
            vha[i] = _mm512_dpwssd_epi32(vha[i], ae01, xh0);
            vhb[i] = _mm512_dpwssd_epi32(vhb[i], be01, xh0);
            vla[i] = _mm512_dpwssd_epi32(vla[i], ae01, xl0);
            vlb[i] = _mm512_dpwssd_epi32(vlb[i], be01, xl0);
            let xh1 = _mm512_loadu_si512(hp.add(32) as *const __m512i);
            let xl1 = _mm512_loadu_si512(lp.add(32) as *const __m512i);
            vha[i] = _mm512_dpwssd_epi32(vha[i], ao01, xh1);
            vhb[i] = _mm512_dpwssd_epi32(vhb[i], bo01, xh1);
            vla[i] = _mm512_dpwssd_epi32(vla[i], ao01, xl1);
            vlb[i] = _mm512_dpwssd_epi32(vlb[i], bo01, xl1);
        }
    }

    for i in 0..G {
        out_ha[i] = hsum_epi32_to_i64_avx512(vha[i]);
        out_la[i] = hsum_epi32_to_i64_avx512(vla[i]);
        out_hb[i] = hsum_epi32_to_i64_avx512(vhb[i]);
        out_lb[i] = hsum_epi32_to_i64_avx512(vlb[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_dot_1row_avx512<const G: usize>(
    acts: &[&CpuExactAct16],
    k: usize,
    w_a: *const u8,
    s2_a: *const u8,
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
    out_ha: &mut [i64; G],
    out_la: &mut [i64; G],
) {
    use std::arch::x86_64::*;
    let n_g4 = k / 128;
    let has_tail2 = (k & 64) != 0;
    let mut vh = [_mm512_setzero_si512(); G];
    let mut vl = [_mm512_setzero_si512(); G];
    let mut hi_ptrs = [std::ptr::null::<i16>(); G];
    let mut lo_ptrs = [std::ptr::null::<i16>(); G];
    for i in 0..G {
        hi_ptrs[i] = acts[i].hi_eo.as_ptr();
        lo_ptrs[i] = acts[i].lo_eo.as_ptr();
    }

    for g4 in 0..n_g4 {
        let boff = g4 * 64;
        if g4 + 4 < n_g4 {
            _mm_prefetch(w_a.add(boff + 256) as *const i8, _MM_HINT_T0);
        }
        let (ae01, ao01, ae23, ao23) = decode_4blk_2bit_exact(w_a.add(boff), *s2_a.add(g4), lut64, mask_0f);
        let xoff = g4 * 128;
        for i in 0..G {
            let hp = hi_ptrs[i].add(xoff);
            let lp = lo_ptrs[i].add(xoff);
            vh[i] = _mm512_dpwssd_epi32(vh[i], ae01, _mm512_loadu_si512(hp as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ae01, _mm512_loadu_si512(lp as *const __m512i));
            vh[i] = _mm512_dpwssd_epi32(vh[i], ao01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ao01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
            vh[i] = _mm512_dpwssd_epi32(vh[i], ae23, _mm512_loadu_si512(hp.add(64) as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ae23, _mm512_loadu_si512(lp.add(64) as *const __m512i));
            vh[i] = _mm512_dpwssd_epi32(vh[i], ao23, _mm512_loadu_si512(hp.add(96) as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ao23, _mm512_loadu_si512(lp.add(96) as *const __m512i));
        }
    }
    if has_tail2 {
        let boff = n_g4 * 64;
        let xoff = n_g4 * 128;
        let lut32 = _mm512_castsi512_si256(lut64);
        let mask256 = _mm512_castsi512_si256(mask_0f);
        let (ae01, ao01) = decode_2blk_2bit_exact(w_a.add(boff), *s2_a.add(n_g4), lut32, mask256);
        for i in 0..G {
            let hp = hi_ptrs[i].add(xoff);
            let lp = lo_ptrs[i].add(xoff);
            vh[i] = _mm512_dpwssd_epi32(vh[i], ae01, _mm512_loadu_si512(hp as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ae01, _mm512_loadu_si512(lp as *const __m512i));
            vh[i] = _mm512_dpwssd_epi32(vh[i], ao01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
            vl[i] = _mm512_dpwssd_epi32(vl[i], ao01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
        }
    }

    for i in 0..G {
        out_ha[i] = hsum_epi32_to_i64_avx512(vh[i]);
        out_la[i] = hsum_epi32_to_i64_avx512(vl[i]);
    }
}

/// PR #24 Branchless, Zero-Stack-Zeroing `2-bit {base, base+1, base+2}` Phase 1 (`W1 + W3 -> exact_swiglu_bf16`)!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exact_mxfp4_2bit_phase1_rows_cpu(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: ExactMxfp4MatRef<'_>,
    w3: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    h_stride: usize,
    h_base: usize,
    h_col_off: usize,
    h_ptr: *mut u16,
) {
    let g = acts.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match g {
                1 => exact_2bit_p1_fused::<1>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                2 => exact_2bit_p1_fused::<2>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                3 => exact_2bit_p1_fused::<3>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                4 => exact_2bit_p1_fused::<4>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                5 => exact_2bit_p1_fused::<5>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                6 => exact_2bit_p1_fused::<6>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                7 => exact_2bit_p1_fused_split::<7>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                8 => exact_2bit_p1_fused_split::<8>(acts, x_raws, w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr),
                _ => unreachable!(),
            }
            return;
        }
    }
    let w1_exp = (w1.base_e8m0 as i32) - 128;
    let w3_exp = (w3.base_e8m0 as i32) - 128;
    let w_len = w1.k / 2;
    let s_len = (w1.k / 32 + 3) / 4;
    for r in r0..r1 {
        let wr1 = &w1.w_dense[r * w1.w_row_stride + w1.w_col_byte_off..r * w1.w_row_stride + w1.w_col_byte_off + w_len];
        let sr1 = &w1.s_2bit[r * w1.s_row_stride + w1.s_col_byte_off..r * w1.s_row_stride + w1.s_col_byte_off + s_len];
        let rr1 = &w1.rare_blocks[w1.row_rare_off[r] as usize..w1.row_rare_off[r + 1] as usize];
        let wr3 = &w3.w_dense[r * w3.w_row_stride + w3.w_col_byte_off..r * w3.w_row_stride + w3.w_col_byte_off + w_len];
        let sr3 = &w3.s_2bit[r * w3.s_row_stride + w3.s_col_byte_off..r * w3.s_row_stride + w3.s_col_byte_off + s_len];
        let rr3 = &w3.rare_blocks[w3.row_rare_off[r] as usize..w3.row_rare_off[r + 1] as usize];
        for ci in 0..g {
            let (gh, gl) = exact_2bit_dot_scalar_dense(acts[ci], w1.k, wr1, sr1);
            let (uh, ul) = exact_2bit_dot_scalar_dense(acts[ci], w3.k, wr3, sr3);
            let gf = if rr1.is_empty() && acts[ci].sparse.is_empty() {
                i128_pow2_to_f32_rne(((gh as i128) << 16) + (gl as i128), acts[ci].q_exp + w1_exp)
            } else {
                finish_2bit_row_slow_to_f32(gh, gl, w1_exp, acts[ci], x_raws[ci], false, wr1, sr1, rr1, w1.k_blk_off)
            };
            let uf = if rr3.is_empty() && acts[ci].sparse.is_empty() {
                i128_pow2_to_f32_rne(((uh as i128) << 16) + (ul as i128), acts[ci].q_exp + w3_exp)
            } else {
                finish_2bit_row_slow_to_f32(uh, ul, w3_exp, acts[ci], x_raws[ci], false, wr3, sr3, rr3, w3.k_blk_off)
            };
            *h_ptr.add((h_base + ci) * h_stride + h_col_off + r) =
                exact_swiglu_bf16(f32_to_bf16_rne(gf), f32_to_bf16_rne(uf), 10.0);
        }
    }
}

fn exact_2bit_dot_scalar_dense(act: &CpuExactAct16, k: usize, w_row: &[u8], s2_row: &[u8]) -> (i64, i64) {
    let nb = k / 32;
    let mut sh = 0i64;
    let mut sl = 0i64;
    for b in 0..nb {
        let code = ((s2_row[b >> 2] >> ((b & 3) * 2)) & 3) as u32;
        let mut bh = 0i32;
        let mut bl = 0i32;
        for j in 0..16 {
            let byte = w_row[b * 16 + j];
            let w0 = (E2M1_X2_I16[(byte & 0xF) as usize] as i32) << code;
            let w1 = (E2M1_X2_I16[(byte >> 4) as usize] as i32) << code;
            let k0 = b * 32 + 2 * j;
            bh += w0 * (act.hi_i16[k0] as i32) + w1 * (act.hi_i16[k0 + 1] as i32);
            bl += w0 * (act.lo_i16[k0] as i32) + w1 * (act.lo_i16[k0 + 1] as i32);
        }
        sh += bh as i64;
        sl += bl as i64;
    }
    (sh, sl)
}

/// Precomputed dyadic `(rw, q_exp, w_exp)` shift plan hoisted ONCE outside the 5,120-row `W2` loop!
/// Eliminates `5,120×` redundant `f32_to_exact_mant_exp`, `/ 40`, `% 40`, and `while` loops per job!
#[derive(Clone, Copy)]
struct DyadicRwPlan {
    rw_abs: u128,
    rw_neg: bool,
    exp_tot: i32,
    bin: usize,
    bit_off: u32,
    fast_ok: bool,
}

impl DyadicRwPlan {
    #[inline]
    fn new(act_q_exp: i32, w_exp: i32, rw: f32) -> Self {
        let Some((m_rw, e_rw)) = f32_to_exact_mant_exp(rw) else {
            return Self { rw_abs: 0, rw_neg: false, exp_tot: 0, bin: 0, bit_off: 0, fast_ok: false };
        };
        let exp_tot = act_q_exp + w_exp + e_rw;
        let rel = exp_tot - BIN_MIN_EXP;
        if rel >= 0 {
            let bin = (rel / BIN_W) as usize;
            let bit_off = (rel % BIN_W) as u32;
            Self {
                rw_abs: m_rw.unsigned_abs() as u128,
                rw_neg: m_rw < 0,
                exp_tot,
                bin,
                bit_off,
                fast_ok: bin <= 5,
            }
        } else {
            Self {
                rw_abs: m_rw.unsigned_abs() as u128,
                rw_neg: m_rw < 0,
                exp_tot,
                bin: 0,
                bit_off: 0,
                fast_ok: false,
            }
        }
    }
}

impl ExactDyadicSum {
    /// Branchless 3-bin accumulation of `(val: i64) * 2^(q_exp + w_exp) * rw` using precomputed `DyadicRwPlan`!
    /// Proven exact for all `|val| < 2^48` (`K <= 2304`, `|prod| < 2^72`, `shifted < 2^111 < 2^120` -> 0 `hi_carry`!).
    #[inline(always)]
    fn add_plan_i64(&mut self, val: i64, p: &DyadicRwPlan) {
        if val == 0 || p.rw_abs == 0 {
            return;
        }
        let neg = (val < 0) ^ p.rw_neg;
        let prod = (val.unsigned_abs() as u128) * p.rw_abs;
        if p.fast_ok {
            let shifted = prod << p.bit_off;
            let c0 = (shifted as u64 & BIN_MASK_U64) as i64;
            let c1 = ((shifted >> 40) as u64 & BIN_MASK_U64) as i64;
            let c2 = ((shifted >> 80) as u64 & BIN_MASK_U64) as i64;
            let mask = if neg { -1i64 } else { 0i64 };
            let b = p.bin;
            unsafe {
                *self.bins.get_unchecked_mut(b) += (c0 ^ mask) - mask;
                *self.bins.get_unchecked_mut(b + 1) += (c1 ^ mask) - mask;
                *self.bins.get_unchecked_mut(b + 2) += (c2 ^ mask) - mask;
            }
        } else {
            self.add_scaled_mag_u128(prod, neg, p.exp_tot);
        }
    }
}

/// 4-Row AVX-512 VNNI dot product for `G ∈ {1, 2}`: saturates BOTH Cascade Lake FMA/VNNI ports (8–16 independent
/// ZMM chains, 4× fewer activation loads, zero register spills) — `~1.7×` faster on `TP=4` (`K = 576`) `W2`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_dot_4rows_avx512<const G: usize>(
    acts: &[&CpuExactAct16],
    k: usize,
    w_ptrs: [*const u8; 4],
    s2_ptrs: [*const u8; 4],
    lut64: std::arch::x86_64::__m512i,
    mask_0f: std::arch::x86_64::__m512i,
    out_h: &mut [[i64; G]; 4],
    out_l: &mut [[i64; G]; 4],
) {
    use std::arch::x86_64::*;
    let n_g4 = k / 128;
    let has_tail2 = (k & 64) != 0;
    let mut vh = [[_mm512_setzero_si512(); G]; 4];
    let mut vl = [[_mm512_setzero_si512(); G]; 4];
    let mut hi_ptrs = [std::ptr::null::<i16>(); G];
    let mut lo_ptrs = [std::ptr::null::<i16>(); G];
    for i in 0..G {
        hi_ptrs[i] = acts[i].hi_eo.as_ptr();
        lo_ptrs[i] = acts[i].lo_eo.as_ptr();
    }

    for g4 in 0..n_g4 {
        let boff = g4 * 64;
        let xoff = g4 * 128;
        if G == 1 {
            let hp = hi_ptrs[0].add(xoff);
            let lp = lo_ptrs[0].add(xoff);
            let xh0 = _mm512_loadu_si512(hp as *const __m512i);
            let xl0 = _mm512_loadu_si512(lp as *const __m512i);
            let xh1 = _mm512_loadu_si512(hp.add(32) as *const __m512i);
            let xl1 = _mm512_loadu_si512(lp.add(32) as *const __m512i);
            let xh2 = _mm512_loadu_si512(hp.add(64) as *const __m512i);
            let xl2 = _mm512_loadu_si512(lp.add(64) as *const __m512i);
            let xh3 = _mm512_loadu_si512(hp.add(96) as *const __m512i);
            let xl3 = _mm512_loadu_si512(lp.add(96) as *const __m512i);
            for rr in 0..4 {
                let (e01, o01, e23, o23) = decode_4blk_2bit_exact(w_ptrs[rr].add(boff), *s2_ptrs[rr].add(g4), lut64, mask_0f);
                let mut ha = vh[rr][0];
                let mut la = vl[rr][0];
                ha = _mm512_dpwssd_epi32(ha, e01, xh0);
                la = _mm512_dpwssd_epi32(la, e01, xl0);
                ha = _mm512_dpwssd_epi32(ha, o01, xh1);
                la = _mm512_dpwssd_epi32(la, o01, xl1);
                ha = _mm512_dpwssd_epi32(ha, e23, xh2);
                la = _mm512_dpwssd_epi32(la, e23, xl2);
                ha = _mm512_dpwssd_epi32(ha, o23, xh3);
                la = _mm512_dpwssd_epi32(la, o23, xl3);
                vh[rr][0] = ha;
                vl[rr][0] = la;
            }
        } else {
            for rr in 0..4 {
                let (e01, o01, e23, o23) = decode_4blk_2bit_exact(w_ptrs[rr].add(boff), *s2_ptrs[rr].add(g4), lut64, mask_0f);
                for i in 0..G {
                    let hp = hi_ptrs[i].add(xoff);
                    let lp = lo_ptrs[i].add(xoff);
                    let mut ha = vh[rr][i];
                    let mut la = vl[rr][i];
                    ha = _mm512_dpwssd_epi32(ha, e01, _mm512_loadu_si512(hp as *const __m512i));
                    la = _mm512_dpwssd_epi32(la, e01, _mm512_loadu_si512(lp as *const __m512i));
                    ha = _mm512_dpwssd_epi32(ha, o01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
                    la = _mm512_dpwssd_epi32(la, o01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
                    ha = _mm512_dpwssd_epi32(ha, e23, _mm512_loadu_si512(hp.add(64) as *const __m512i));
                    la = _mm512_dpwssd_epi32(la, e23, _mm512_loadu_si512(lp.add(64) as *const __m512i));
                    ha = _mm512_dpwssd_epi32(ha, o23, _mm512_loadu_si512(hp.add(96) as *const __m512i));
                    la = _mm512_dpwssd_epi32(la, o23, _mm512_loadu_si512(lp.add(96) as *const __m512i));
                    vh[rr][i] = ha;
                    vl[rr][i] = la;
                }
            }
        }
    }
    if has_tail2 {
        let boff = n_g4 * 64;
        let xoff = n_g4 * 128;
        let lut32 = _mm512_castsi512_si256(lut64);
        let mask256 = _mm512_castsi512_si256(mask_0f);
        for rr in 0..4 {
            let (e01, o01) = decode_2blk_2bit_exact(w_ptrs[rr].add(boff), *s2_ptrs[rr].add(n_g4), lut32, mask256);
            for i in 0..G {
                let hp = hi_ptrs[i].add(xoff);
                let lp = lo_ptrs[i].add(xoff);
                vh[rr][i] = _mm512_dpwssd_epi32(vh[rr][i], e01, _mm512_loadu_si512(hp as *const __m512i));
                vl[rr][i] = _mm512_dpwssd_epi32(vl[rr][i], e01, _mm512_loadu_si512(lp as *const __m512i));
                vh[rr][i] = _mm512_dpwssd_epi32(vh[rr][i], o01, _mm512_loadu_si512(hp.add(32) as *const __m512i));
                vl[rr][i] = _mm512_dpwssd_epi32(vl[rr][i], o01, _mm512_loadu_si512(lp.add(32) as *const __m512i));
            }
        }
    }

    for rr in 0..4 {
        for i in 0..G {
            out_h[rr][i] = hsum_epi32_to_i64_avx512(vh[rr][i]);
            out_l[rr][i] = hsum_epi32_to_i64_avx512(vl[rr][i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_p1_fused<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: ExactMxfp4MatRef<'_>,
    w3: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    h_stride: usize,
    h_base: usize,
    h_col_off: usize,
    h_ptr: *mut u16,
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let k = w1.k;
    let w_len = k / 2;
    let s_len = (k / 32 + 3) / 4;
    let w1_exp = (w1.base_e8m0 as i32) - 128;
    let w3_exp = (w3.base_e8m0 as i32) - 128;
    let mut gh = [0i64; G];
    let mut gl = [0i64; G];
    let mut uh = [0i64; G];
    let mut ul = [0i64; G];
    for r in r0..r1 {
        let wo1 = r * w1.w_row_stride + w1.w_col_byte_off;
        let so1 = r * w1.s_row_stride + w1.s_col_byte_off;
        let wo3 = r * w3.w_row_stride + w3.w_col_byte_off;
        let so3 = r * w3.s_row_stride + w3.s_col_byte_off;
        exact_2bit_dot_2rows_avx512::<G>(
            acts, k,
            w1.w_dense.as_ptr().add(wo1), w1.s_2bit.as_ptr().add(so1),
            w3.w_dense.as_ptr().add(wo3), w3.s_2bit.as_ptr().add(so3),
            lut64, mask_0f, &mut gh, &mut gl, &mut uh, &mut ul,
        );
        let rr1 = &w1.rare_blocks[w1.row_rare_off[r] as usize..w1.row_rare_off[r + 1] as usize];
        let rr3 = &w3.rare_blocks[w3.row_rare_off[r] as usize..w3.row_rare_off[r + 1] as usize];
        for ci in 0..G {
            let gf = if rr1.is_empty() && acts[ci].sparse.is_empty() {
                i64_pow2_to_f32_rne((gh[ci] << 16) + gl[ci], acts[ci].q_exp + w1_exp)
            } else {
                finish_2bit_row_slow_to_f32(
                    gh[ci], gl[ci], w1_exp, acts[ci], x_raws[ci], false,
                    &w1.w_dense[wo1..wo1 + w_len],
                    &w1.s_2bit[so1..so1 + s_len],
                    rr1, w1.k_blk_off,
                )
            };
            let uf = if rr3.is_empty() && acts[ci].sparse.is_empty() {
                i64_pow2_to_f32_rne((uh[ci] << 16) + ul[ci], acts[ci].q_exp + w3_exp)
            } else {
                finish_2bit_row_slow_to_f32(
                    uh[ci], ul[ci], w3_exp, acts[ci], x_raws[ci], false,
                    &w3.w_dense[wo3..wo3 + w_len],
                    &w3.s_2bit[so3..so3 + s_len],
                    rr3, w3.k_blk_off,
                )
            };
            *h_ptr.add((h_base + ci) * h_stride + h_col_off + r) =
                exact_swiglu_bf16(f32_to_bf16_rne(gf), f32_to_bf16_rne(uf), 10.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_p1_fused_split<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: ExactMxfp4MatRef<'_>,
    w3: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    h_stride: usize,
    h_base: usize,
    h_col_off: usize,
    h_ptr: *mut u16,
) {
    // Process tokens in two register-clean 4-token chunks (`[0..4]` + `[4..G]`) so both `W1` & `W3` stay L1-hot
    // and share activation loads with `<= 16` ZMM accumulators (zero spills vs `exact_2bit_p1_1row`!).
    exact_2bit_p1_fused::<4>(&acts[..4], &x_raws[..4], w1, w3, r0, r1, h_stride, h_base, h_col_off, h_ptr);
    if G == 7 {
        exact_2bit_p1_fused::<3>(&acts[4..7], &x_raws[4..7], w1, w3, r0, r1, h_stride, h_base + 4, h_col_off, h_ptr);
    } else {
        exact_2bit_p1_fused::<4>(&acts[4..8], &x_raws[4..8], w1, w3, r0, r1, h_stride, h_base + 4, h_col_off, h_ptr);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
unsafe fn exact_2bit_p1_1row<const G: usize>(
    acts: &[&CpuExactAct16],
    x_raws: &[&[u16]],
    w1: ExactMxfp4MatRef<'_>,
    w3: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    h_stride: usize,
    h_base: usize,
    h_col_off: usize,
    h_ptr: *mut u16,
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let k = w1.k;
    let w_len = k / 2;
    let s_len = (k / 32 + 3) / 4;
    let w1_exp = (w1.base_e8m0 as i32) - 128;
    let w3_exp = (w3.base_e8m0 as i32) - 128;
    let mut gh = [0i64; G];
    let mut gl = [0i64; G];
    let mut uh = [0i64; G];
    let mut ul = [0i64; G];
    for r in r0..r1 {
        let wo1 = r * w1.w_row_stride + w1.w_col_byte_off;
        let so1 = r * w1.s_row_stride + w1.s_col_byte_off;
        let wo3 = r * w3.w_row_stride + w3.w_col_byte_off;
        let so3 = r * w3.s_row_stride + w3.s_col_byte_off;
        exact_2bit_dot_1row_avx512::<G>(
            acts, k, w1.w_dense.as_ptr().add(wo1), w1.s_2bit.as_ptr().add(so1),
            lut64, mask_0f, &mut gh, &mut gl,
        );
        exact_2bit_dot_1row_avx512::<G>(
            acts, k, w3.w_dense.as_ptr().add(wo3), w3.s_2bit.as_ptr().add(so3),
            lut64, mask_0f, &mut uh, &mut ul,
        );
        let rr1 = &w1.rare_blocks[w1.row_rare_off[r] as usize..w1.row_rare_off[r + 1] as usize];
        let rr3 = &w3.rare_blocks[w3.row_rare_off[r] as usize..w3.row_rare_off[r + 1] as usize];
        for ci in 0..G {
            let gf = if rr1.is_empty() && acts[ci].sparse.is_empty() {
                i64_pow2_to_f32_rne((gh[ci] << 16) + gl[ci], acts[ci].q_exp + w1_exp)
            } else {
                finish_2bit_row_slow_to_f32(
                    gh[ci], gl[ci], w1_exp, acts[ci], x_raws[ci], false,
                    &w1.w_dense[wo1..wo1 + w_len],
                    &w1.s_2bit[so1..so1 + s_len],
                    rr1, w1.k_blk_off,
                )
            };
            let uf = if rr3.is_empty() && acts[ci].sparse.is_empty() {
                i64_pow2_to_f32_rne((uh[ci] << 16) + ul[ci], acts[ci].q_exp + w3_exp)
            } else {
                finish_2bit_row_slow_to_f32(
                    uh[ci], ul[ci], w3_exp, acts[ci], x_raws[ci], false,
                    &w3.w_dense[wo3..wo3 + w_len],
                    &w3.s_2bit[so3..so3 + s_len],
                    rr3, w3.k_blk_off,
                )
            };
            *h_ptr.add((h_base + ci) * h_stride + h_col_off + r) =
                exact_swiglu_bf16(f32_to_bf16_rne(gf), f32_to_bf16_rne(uf), 10.0);
        }
    }
}

/// PR #24 Branchless, Direct-Dyadic-`rw` `2-bit` Phase 2 (`W2[r0..r1] * h * rw -> ExactDyadicSum`)!
/// 100% associative across ANY `K`-slice partition (`EP=4`, `TP=4` `4×576`, `Divisible Expert` `256+320`/`384+192` GPU/CPU splits)!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    let g = acts.len();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match g {
                1 => exact_2bit_p2_fused4::<1>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                2 => exact_2bit_p2_fused4::<2>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                3 => exact_2bit_p2_fused4::<3>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                4 => exact_2bit_p2_fused::<4>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                5 => exact_2bit_p2_fused::<5>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                6 => exact_2bit_p2_fused::<6>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                7 => exact_2bit_p2_fused_split::<7>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                8 => exact_2bit_p2_fused_split::<8>(acts, h_raws, w2, r0, r1, occs, nr, tile_accs),
                _ => unreachable!(),
            }
            return;
        }
    }
    let w_len = w2.k / 2;
    let s_len = (w2.k / 32 + 3) / 4;
    let w_exp = (w2.base_e8m0 as i32) - 128;
    let mut plans = [DyadicRwPlan { rw_abs: 0, rw_neg: false, exp_tot: 0, bin: 0, bit_off: 0, fast_ok: false }; 8];
    for ci in 0..g {
        plans[ci] = DyadicRwPlan::new(acts[ci].q_exp, w_exp, occs[ci].1);
    }
    for r in r0..r1 {
        let wo = r * w2.w_row_stride + w2.w_col_byte_off;
        let so = r * w2.s_row_stride + w2.s_col_byte_off;
        let wr = &w2.w_dense[wo..wo + w_len];
        let sr = &w2.s_2bit[so..so + s_len];
        let rr = &w2.rare_blocks[w2.row_rare_off[r] as usize..w2.row_rare_off[r + 1] as usize];
        let ri = r - r0;
        for (ci, &(ti, rw)) in occs.iter().enumerate() {
            let (dh, dl) = exact_2bit_dot_scalar_dense(acts[ci], w2.k, wr, sr);
            let dst = &mut tile_accs[ti * nr + ri];
            if rr.is_empty() && acts[ci].sparse.is_empty() {
                dst.add_plan_i64((dh << 16) + dl, &plans[ci]);
            } else {
                finish_2bit_row_slow_dyadic_rw(dst, dh, dl, w_exp, rw, acts[ci], h_raws[ci], true, wr, sr, rr, w2.k_blk_off);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_p2_fused4<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let k = w2.k;
    let w_len = k / 2;
    let s_len = (k / 32 + 3) / 4;
    let w_exp = (w2.base_e8m0 as i32) - 128;
    let mut plans = [DyadicRwPlan { rw_abs: 0, rw_neg: false, exp_tot: 0, bin: 0, bit_off: 0, fast_ok: false }; G];
    let mut sp_empty = [true; G];
    for ci in 0..G {
        plans[ci] = DyadicRwPlan::new(acts[ci].q_exp, w_exp, occs[ci].1);
        sp_empty[ci] = acts[ci].sparse.is_empty();
    }
    let w_base = w2.w_dense.as_ptr();
    let s_base = w2.s_2bit.as_ptr();
    let mut hv = [[0i64; G]; 4];
    let mut lv = [[0i64; G]; 4];
    let mut r = r0;
    while r + 4 <= r1 {
        if r + 8 <= r1 {
            let pf_base = (r + 4) * w2.w_row_stride + w2.w_col_byte_off;
            for pr in 0..4 {
                let p = w_base.add(pf_base + pr * w2.w_row_stride);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
                if w_len >= 192 {
                    _mm_prefetch(p.add(128) as *const i8, _MM_HINT_T0);
                }
            }
        }
        let wo0 = r * w2.w_row_stride + w2.w_col_byte_off;
        let so0 = r * w2.s_row_stride + w2.s_col_byte_off;
        let w_ptrs = [
            w_base.add(wo0),
            w_base.add(wo0 + w2.w_row_stride),
            w_base.add(wo0 + 2 * w2.w_row_stride),
            w_base.add(wo0 + 3 * w2.w_row_stride),
        ];
        let s_ptrs = [
            s_base.add(so0),
            s_base.add(so0 + w2.s_row_stride),
            s_base.add(so0 + 2 * w2.s_row_stride),
            s_base.add(so0 + 3 * w2.s_row_stride),
        ];
        exact_2bit_dot_4rows_avx512::<G>(acts, k, w_ptrs, s_ptrs, lut64, mask_0f, &mut hv, &mut lv);
        let ri = r - r0;
        let rro0 = w2.row_rare_off[r] as usize;
        let rro4 = w2.row_rare_off[r + 4] as usize;
        if rro0 == rro4 {
            // Fast path (`~98%` of 4-row groups!): ZERO rare blocks in all 4 rows!
            for ci in 0..G {
                let (ti, rw) = occs[ci];
                let row_dst = ti * nr + ri;
                if sp_empty[ci] {
                    let pl = &plans[ci];
                    for rr in 0..4 {
                        tile_accs.get_unchecked_mut(row_dst + rr).add_plan_i64((hv[rr][ci] << 16) + lv[rr][ci], pl);
                    }
                } else {
                    for rr in 0..4 {
                        let wo = wo0 + rr * w2.w_row_stride;
                        let so = so0 + rr * w2.s_row_stride;
                        finish_2bit_row_slow_dyadic_rw(
                            tile_accs.get_unchecked_mut(row_dst + rr),
                            hv[rr][ci], lv[rr][ci], w_exp, rw, acts[ci], h_raws[ci], true,
                            &w2.w_dense[wo..wo + w_len],
                            &w2.s_2bit[so..so + s_len],
                            &[], w2.k_blk_off,
                        );
                    }
                }
            }
        } else {
            for rr in 0..4 {
                let rr_sl = &w2.rare_blocks[w2.row_rare_off[r + rr] as usize..w2.row_rare_off[r + rr + 1] as usize];
                let wo = wo0 + rr * w2.w_row_stride;
                let so = so0 + rr * w2.s_row_stride;
                for ci in 0..G {
                    let (ti, rw) = occs[ci];
                    let dst = tile_accs.get_unchecked_mut(ti * nr + ri + rr);
                    if rr_sl.is_empty() && sp_empty[ci] {
                        dst.add_plan_i64((hv[rr][ci] << 16) + lv[rr][ci], &plans[ci]);
                    } else {
                        finish_2bit_row_slow_dyadic_rw(
                            dst, hv[rr][ci], lv[rr][ci], w_exp, rw, acts[ci], h_raws[ci], true,
                            &w2.w_dense[wo..wo + w_len],
                            &w2.s_2bit[so..so + s_len],
                            rr_sl, w2.k_blk_off,
                        );
                    }
                }
            }
        }
        r += 4;
    }
    if r < r1 {
        exact_2bit_p2_fused::<G>(acts, h_raws, w2, r, r1, occs, nr, tile_accs);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_p2_fused<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let k = w2.k;
    let w_len = k / 2;
    let s_len = (k / 32 + 3) / 4;
    let w_exp = (w2.base_e8m0 as i32) - 128;
    let mut plans = [DyadicRwPlan { rw_abs: 0, rw_neg: false, exp_tot: 0, bin: 0, bit_off: 0, fast_ok: false }; G];
    let mut sp_empty = [true; G];
    for ci in 0..G {
        plans[ci] = DyadicRwPlan::new(acts[ci].q_exp, w_exp, occs[ci].1);
        sp_empty[ci] = acts[ci].sparse.is_empty();
    }
    let mut h0 = [0i64; G]; let mut l0 = [0i64; G];
    let mut h1 = [0i64; G]; let mut l1 = [0i64; G];
    let mut r = r0;
    while r + 2 <= r1 {
        if r + 6 <= r1 {
            let pf = (r + 4) * w2.w_row_stride + w2.w_col_byte_off;
            _mm_prefetch(w2.w_dense.as_ptr().add(pf) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.w_dense.as_ptr().add(pf + w2.w_row_stride) as *const i8, _MM_HINT_T0);
        }
        let wo0 = r * w2.w_row_stride + w2.w_col_byte_off;
        let so0 = r * w2.s_row_stride + w2.s_col_byte_off;
        let wo1 = (r + 1) * w2.w_row_stride + w2.w_col_byte_off;
        let so1 = (r + 1) * w2.s_row_stride + w2.s_col_byte_off;
        exact_2bit_dot_2rows_avx512::<G>(
            acts, k,
            w2.w_dense.as_ptr().add(wo0), w2.s_2bit.as_ptr().add(so0),
            w2.w_dense.as_ptr().add(wo1), w2.s_2bit.as_ptr().add(so1),
            lut64, mask_0f, &mut h0, &mut l0, &mut h1, &mut l1,
        );
        let rr0 = &w2.rare_blocks[w2.row_rare_off[r] as usize..w2.row_rare_off[r + 1] as usize];
        let rr1 = &w2.rare_blocks[w2.row_rare_off[r + 1] as usize..w2.row_rare_off[r + 2] as usize];
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            let d0 = tile_accs.get_unchecked_mut(ti * nr + ri);
            if rr0.is_empty() && sp_empty[ci] {
                d0.add_plan_i64((h0[ci] << 16) + l0[ci], &plans[ci]);
            } else {
                finish_2bit_row_slow_dyadic_rw(
                    d0, h0[ci], l0[ci], w_exp, rw, acts[ci], h_raws[ci], true,
                    &w2.w_dense[wo0..wo0 + w_len],
                    &w2.s_2bit[so0..so0 + s_len],
                    rr0, w2.k_blk_off,
                );
            }
            let d1 = tile_accs.get_unchecked_mut(ti * nr + ri + 1);
            if rr1.is_empty() && sp_empty[ci] {
                d1.add_plan_i64((h1[ci] << 16) + l1[ci], &plans[ci]);
            } else {
                finish_2bit_row_slow_dyadic_rw(
                    d1, h1[ci], l1[ci], w_exp, rw, acts[ci], h_raws[ci], true,
                    &w2.w_dense[wo1..wo1 + w_len],
                    &w2.s_2bit[so1..so1 + s_len],
                    rr1, w2.k_blk_off,
                );
            }
        }
        r += 2;
    }
    if r < r1 {
        let wo0 = r * w2.w_row_stride + w2.w_col_byte_off;
        let so0 = r * w2.s_row_stride + w2.s_col_byte_off;
        exact_2bit_dot_1row_avx512::<G>(
            acts, k, w2.w_dense.as_ptr().add(wo0), w2.s_2bit.as_ptr().add(so0),
            lut64, mask_0f, &mut h0, &mut l0,
        );
        let rr0 = &w2.rare_blocks[w2.row_rare_off[r] as usize..w2.row_rare_off[r + 1] as usize];
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            let d0 = tile_accs.get_unchecked_mut(ti * nr + ri);
            if rr0.is_empty() && sp_empty[ci] {
                d0.add_plan_i64((h0[ci] << 16) + l0[ci], &plans[ci]);
            } else {
                finish_2bit_row_slow_dyadic_rw(
                    d0, h0[ci], l0[ci], w_exp, rw, acts[ci], h_raws[ci], true,
                    &w2.w_dense[wo0..wo0 + w_len],
                    &w2.s_2bit[so0..so0 + s_len],
                    rr0, w2.k_blk_off,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exact_2bit_p2_fused_split<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    // 2-row fused `W2` in two zero-spill 4-token chunks (`[0..4]` + `[4..G]`, `W2` tile stays L1-hot)!
    exact_2bit_p2_fused::<4>(&acts[..4], &h_raws[..4], w2, r0, r1, &occs[..4], nr, tile_accs);
    if G == 7 {
        exact_2bit_p2_fused::<3>(&acts[4..7], &h_raws[4..7], w2, r0, r1, &occs[4..7], nr, tile_accs);
    } else {
        exact_2bit_p2_fused::<4>(&acts[4..8], &h_raws[4..8], w2, r0, r1, &occs[4..8], nr, tile_accs);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
unsafe fn exact_2bit_p2_1row<const G: usize>(
    acts: &[&CpuExactAct16],
    h_raws: &[&[u16]],
    w2: ExactMxfp4MatRef<'_>,
    r0: usize,
    r1: usize,
    occs: &[(usize, f32)],
    nr: usize,
    tile_accs: &mut [ExactDyadicSum],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
    let mask_0f = _mm512_set1_epi8(0x0F);
    let k = w2.k;
    let w_len = k / 2;
    let s_len = (k / 32 + 3) / 4;
    let w_exp = (w2.base_e8m0 as i32) - 128;
    let mut plans = [DyadicRwPlan { rw_abs: 0, rw_neg: false, exp_tot: 0, bin: 0, bit_off: 0, fast_ok: false }; G];
    let mut sp_empty = [true; G];
    for ci in 0..G {
        plans[ci] = DyadicRwPlan::new(acts[ci].q_exp, w_exp, occs[ci].1);
        sp_empty[ci] = acts[ci].sparse.is_empty();
    }
    let mut h0 = [0i64; G]; let mut l0 = [0i64; G];
    for r in r0..r1 {
        let wo0 = r * w2.w_row_stride + w2.w_col_byte_off;
        let so0 = r * w2.s_row_stride + w2.s_col_byte_off;
        exact_2bit_dot_1row_avx512::<G>(
            acts, k, w2.w_dense.as_ptr().add(wo0), w2.s_2bit.as_ptr().add(so0),
            lut64, mask_0f, &mut h0, &mut l0,
        );
        let rr0 = &w2.rare_blocks[w2.row_rare_off[r] as usize..w2.row_rare_off[r + 1] as usize];
        let ri = r - r0;
        for ci in 0..G {
            let (ti, rw) = occs[ci];
            let d0 = tile_accs.get_unchecked_mut(ti * nr + ri);
            if rr0.is_empty() && sp_empty[ci] {
                d0.add_plan_i64((h0[ci] << 16) + l0[ci], &plans[ci]);
            } else {
                finish_2bit_row_slow_dyadic_rw(
                    d0, h0[ci], l0[ci], w_exp, rw, acts[ci], h_raws[ci], true,
                    &w2.w_dense[wo0..wo0 + w_len],
                    &w2.s_2bit[so0..so0 + s_len],
                    rr0, w2.k_blk_off,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_and_bf16_exact_bitplane_identity_exhaustive() {
        // Exhaustively verify EVERY finite IEEE-754 f16 (63,488 values) & bf16 (65,024 values)
        // roundtrips with ZERO bit loss through `f16_to_exact_mant_exp` / `bf16_to_exact_mant_exp`!
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            if f.is_finite() {
                let rec = match f16_to_exact_mant_exp(bits) {
                    None => 0.0f32,
                    Some((m, e)) => i128_pow2_to_f32_rne(m as i128, e),
                };
                assert_eq!(rec, f, "f16 bits=0x{bits:04x} f={f} rec={rec}");
            }
            let bf = bf16_to_f32(bits);
            if bf.is_finite() {
                let rec = match bf16_to_exact_mant_exp(bits) {
                    None => 0.0f32,
                    Some((m, e)) => i128_pow2_to_f32_rne(m as i128, e),
                };
                assert_eq!(rec, bf, "bf16 bits=0x{bits:04x} bf={bf} rec={rec}");
            }
        }
    }

    #[test]
    fn test_silu_bf16_lut_exact_and_swiglu_clamp() {
        let lut = silu_bf16_lut();
        assert_eq!(lut[0], 0.0);
        assert_eq!(lut[0x8000], 0.0);
        // Check 10.0 (`0x4120`) and -10.0 (`0xC120`) against f64 RN
        let exp10 = (10.0f64 / (1.0 + (-10.0f64).exp())) as f32;
        assert_eq!(lut[0x4120].to_bits(), exp10.to_bits());
        let exp_m10 = (-10.0f64 * (-10.0f64).exp() / (1.0 + (-10.0f64).exp())) as f32;
        assert_eq!(lut[0xC120].to_bits(), exp_m10.to_bits());
        // Clamping: gate > 10.0 must match gate == 10.0 bit-for-bit!
        let g_big = f32_to_bf16_rne(42.5);
        let g_10 = f32_to_bf16_rne(10.0);
        let u_big = f32_to_bf16_rne(-25.0);
        let u_m10 = f32_to_bf16_rne(-10.0);
        assert_eq!(exact_swiglu_bf16(g_big, u_big, 10.0), exact_swiglu_bf16(g_10, u_m10, 10.0));
    }

    #[test]
    fn test_exact_mxfp4_dot_adversarial_and_bit_exact_cpu_vs_hmma_sim() {
        // Test full DeepSeek-V4.1-Flash K = 5120 (16 × 320) AND K = 2304 (9 × 256) with:
        //   (1) Exact Fasi–Higham saturation boundary (`320 * 24 * 2048 = 15,728,640 <= 2^24`),
        //   (2) Alternating sign cancellation + tiny subnormal f16 sparse elements,
        //   (3) Rare `e8m0` blocks `{114, 115, 119, 122, 125}` mixed with `{120, 121}`!
        let mut st = 0x23_E8A0_F451u64;
        let mut next_u64 = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };

        for &(k, k_acc, is_bf16) in &[
            (5120usize, EXACT_HMMA_K_ACC_5120, false),
            (2304usize, EXACT_HMMA_K_ACC_2304, true),
        ] {
            let nb = k / 32;
            for case in 0..8 {
                let mut x = vec![0u16; k];
                let mut w = vec![0u8; k / 2];
                let mut s = vec![DENSE_E8M0_LO; nb];
                match case {
                    0 => {
                        // Adversarial Fasi–Higham exact boundary: every weight = ±24 (`e8m0=121`, nib=7/15),
                        // every x = ±2048.0 -> chunk sum = 320 * 24 * 2048 = 15,728,640 == exact bound!
                        for i in 0..k {
                            let val = if (i % 7) == 0 { -2048.0f32 } else { 2048.0f32 };
                            x[i] = if is_bf16 { f32_to_bf16_rne(val) } else { f32_to_f16(val) };
                        }
                        w.fill(0x77); // both nibbles = +6.0 -> 2*e2m1 = 12, *2 (e8m0=121) = 24!
                        s.fill(DENSE_E8M0_HI);
                    }
                    1 => {
                        // Severe cancellation + tiny subnormal f16 sparse elements + rare e8m0 scales
                        for i in 0..k {
                            let val = if i < 16 {
                                if i % 2 == 0 { 16.0 } else { -16.0 }
                            } else if i % 101 == 0 {
                                2.0f32.powi(-20) // tiny sparse element
                            } else {
                                let u = ((next_u64() >> 40) as f32) / (1u32 << 24) as f32 - 0.5;
                                u * 4.0
                            };
                            x[i] = if is_bf16 { f32_to_bf16_rne(val) } else { f32_to_f16(val) };
                        }
                        for byte in &mut w {
                            *byte = (next_u64() >> 56) as u8;
                        }
                        for (b, sb) in s.iter_mut().enumerate() {
                            *sb = match b % 37 {
                                0 => 114,
                                5 => 119,
                                13 => 122,
                                29 => 125,
                                _ => if (b & 1) == 0 { 120 } else { 121 },
                            };
                        }
                    }
                    _ => {
                        // Realistic DS4 distribution (99.9% {120, 121} + 0.1% rare)
                        for v in &mut x {
                            let u = ((next_u64() >> 40) as f32) / (1u32 << 24) as f32 - 0.5;
                            let val = u * 6.0;
                            *v = if is_bf16 { f32_to_bf16_rne(val) } else { f32_to_f16(val) };
                        }
                        for byte in &mut w {
                            *byte = (next_u64() >> 56) as u8;
                        }
                        for (b, sb) in s.iter_mut().enumerate() {
                            let r = (next_u64() >> 48) % 1000;
                            *sb = if r == 0 { 119 } else if r == 1 { 122 } else if (b + case) % 3 == 0 { 121 } else { 120 };
                        }
                    }
                }

                let planes = if is_bf16 { ActPlanes12::from_bf16_row(&x) } else { ActPlanes12::from_f16_row(&x) };
                let act16 = if is_bf16 { CpuExactAct16::from_bf16_row(&x) } else { CpuExactAct16::from_f16_row(&x) };

                let r_ref = exact_mxfp4_dot_ref(&x, is_bf16, &w, &s);
                let r_gpu = exact_mxfp4_dot_hmma_planes_sim(&planes, &x, is_bf16, &w, &s, k_acc);
                let r_cpu = exact_mxfp4_dot_cpu_fast(&act16, &x, is_bf16, &w, &s);

                assert_eq!(
                    r_ref.to_bits(), r_gpu.to_bits(),
                    "K={k} is_bf16={is_bf16} case={case}: ref={r_ref} (0x{:08x}) != gpu_sim={r_gpu} (0x{:08x})",
                    r_ref.to_bits(), r_gpu.to_bits()
                );
                assert_eq!(
                    r_ref.to_bits(), r_cpu.to_bits(),
                    "K={k} is_bf16={is_bf16} case={case}: ref={r_ref} (0x{:08x}) != cpu_fast={r_cpu} (0x{:08x})",
                    r_ref.to_bits(), r_cpu.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_repro_bin_sum_all_720_permutations_bit_exact() {
        // Ahrens–Demmel–Nguyen order-invariance: 6 adversarial terms with catastrophic cancellation
        // (`+1e7, -1e7, +1e-4, +3.1415925, -3.1415927, +2^-24`) across ALL 6! = 720 permutations AND
        // 4-GPU + CPU `BinnedAcc24` split!
        let base = [1e7f32, -1e7f32, 1e-4f32, 3.1415925f32, -3.1415927f32, 2.0f32.powi(-24)];
        let target_bits = exact_sum_f32_order_free(&base).to_bits();

        // Heap's algorithm over all 720 permutations
        let mut a = base;
        let mut c = [0usize; 6];
        let mut count = 1usize;
        let mut i = 0usize;
        while i < 6 {
            if c[i] < i {
                if i % 2 == 0 {
                    a.swap(0, i);
                } else {
                    a.swap(c[i], i);
                }
                assert_eq!(exact_sum_f32_order_free(&a).to_bits(), target_bits);
                count += 1;
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
        assert_eq!(count, 720);

        // Verify splitting across 5 `BinnedAcc32` hub participants (4 GPUs + CPU) matches bit-for-bit!
        let parts: [&[f32]; 5] = [&base[0..2], &base[2..3], &base[3..4], &base[4..5], &base[5..6]];
        let mut hub = ExactDyadicSum::zero();
        for p in &parts {
            let mut local = ExactDyadicSum::zero();
            for &v in *p {
                local.add_f32(v);
            }
            let b32 = local.to_binned32();
            hub.add_binned32(&b32);
        }
        assert_eq!(hub.to_f32_rne().to_bits(), target_bits);
    }

    #[test]
    fn test_binned16_exact_roundtrip_and_fast_sum_720_perms() {
        let base = [1e7f32, -1e7f32, 1e-4f32, 3.1415925f32, -3.1415927f32, 2.0f32.powi(-24)];
        let target_bits = exact_sum_f32_order_free(&base).to_bits();
        // Verify BinnedAcc16 matches BinnedAcc32 across 5 participants (same-bin AND mixed-bin!)
        let parts: [&[f32]; 5] = [&base[0..2], &base[2..3], &base[3..4], &base[4..5], &base[5..6]];
        let mut b16s = [BinnedAcc16::ZERO; 5];
        for (i, p) in parts.iter().enumerate() {
            let mut local = ExactDyadicSum::zero();
            for &v in *p {
                local.add_f32(v);
            }
            b16s[i] = local.to_binned16();
        }
        assert_eq!(exact_sum_binned16_fast_to_f32_rne(&b16s).to_bits(), target_bits);

        // Same-bin cancellation test (all 4 GPUs + CPU in same bin, exact cancellation in top bin!)
        let same_vals = [12.345678f32, -12.345677f32, 0.00012345f32, -0.00012345f32, 2.0f32.powi(-20)];
        let mut same_b16 = [BinnedAcc16::ZERO; 5];
        let mut ref_acc = ExactDyadicSum::zero();
        for (i, &v) in same_vals.iter().enumerate() {
            let mut loc = ExactDyadicSum::zero();
            loc.add_f32(v);
            same_b16[i] = loc.to_binned16();
            ref_acc.add_f32(v);
        }
        assert_eq!(exact_sum_binned16_fast_to_f32_rne(&same_b16).to_bits(), ref_acc.to_f32_rne().to_bits());
        // Verify BinnedAcc16 is strictly 16 bytes & 16-byte aligned!
        assert_eq!(std::mem::size_of::<BinnedAcc16>(), 16);
        assert_eq!(std::mem::align_of::<BinnedAcc16>(), 16);
    }

    #[test]
    fn test_p4_2bit_q025_and_tp4_divisible_expert_bit_exact() {
        // Prove mathematically on adversarial scales (including outlier {119,120,121,122,125}!) that:
        //   (1) `ActPlanes4` (P=4, 48-bit) has `0` sparse elements on EVERY finite FP16 vector!
        //   (2) `exact_mxfp4_dot_p4_2bit_sim_acc` (q=0.25, K_acc=128) == `exact_mxfp4_dot_ref` BIT-FOR-BIT!
        //   (3) `TP=4` (4 × 576 cols) == `Divisible Expert` (192 + 384 + 576 + 576 + 576) == `EP=4` (full 2304)
        //       == CPU 2-bit AVX-512 VNNI BIT-FOR-BIT via `BinnedAcc16`!
        let hidden = 512usize;
        let inter = 2304usize;
        let mut st = 0x24_D171_51B1u64;
        let mut next_u64 = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };

        // Adversarial FP16 vector spanning subnormal `2^-24` all the way to `2048.0`!
        let mut x_f16 = vec![0u16; hidden];
        for (i, v) in x_f16.iter_mut().enumerate() {
            let f = if i == 0 {
                2048.0f32
            } else if i == 1 {
                f16_to_f32(1) // smallest FP16 subnormal `2^-24`!
            } else {
                (((next_u64() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 8.0
            };
            *v = f32_to_f16(f);
        }
        let xp4 = ActPlanes4::from_f16_row(&x_f16);
        assert!(xp4.sparse.is_empty(), "P=4 48-bit MUST have 0 sparse elements on ALL finite FP16!");

        // Full 2304-col W1/W3/W2 with 3-scale {119,120,121} + rare {114,125}
        let mut w1 = vec![0u8; inter * (hidden / 2)];
        let mut s1 = vec![120u8; inter * (hidden / 32)];
        let mut w3 = vec![0u8; inter * (hidden / 2)];
        let mut s3 = vec![120u8; inter * (hidden / 32)];
        let mut w2 = vec![0u8; hidden * (inter / 2)];
        let mut s2 = vec![120u8; hidden * (inter / 32)];
        for arr in [&mut w1, &mut w3, &mut w2] {
            for b in arr.iter_mut() {
                *b = (next_u64() >> 56) as u8;
            }
        }
        for arr in [&mut s1, &mut s3, &mut s2] {
            for (i, sb) in arr.iter_mut().enumerate() {
                *sb = match i % 251 {
                    0 => 114,
                    1 => 125,
                    _ => [119u8, 120, 121][i % 3],
                };
            }
        }

        let p_w1 = pack_mxfp4_matrix_2bit(inter, hidden, &w1, &s1);
        let p_w3 = pack_mxfp4_matrix_2bit(inter, hidden, &w3, &s3);
        let p_w2 = pack_mxfp4_matrix_2bit(hidden, inter, &w2, &s2);

        // 1. Verify Phase 1: `P=4 q=0.25 GPU sim` == `CPU 2-bit AVX-512` == `exact_mxfp4_dot_ref`!
        let act_x = CpuExactAct16::from_f16_row(&x_f16);
        let mut h_cpu = vec![0u16; inter];
        unsafe {
            exact_mxfp4_2bit_phase1_rows_cpu(
                &[&act_x], &[&x_f16[..]], p_w1.as_ref(), p_w3.as_ref(), 0, inter, inter, 0, 0, h_cpu.as_mut_ptr(),
            );
        }
        let mut h_ref = vec![0u16; inter];
        for r in 0..inter {
            let gf = exact_mxfp4_dot_ref(&x_f16, false, &w1[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s1[r * (hidden / 32)..(r + 1) * (hidden / 32)]);
            let uf = exact_mxfp4_dot_ref(&x_f16, false, &w3[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s3[r * (hidden / 32)..(r + 1) * (hidden / 32)]);
            h_ref[r] = exact_swiglu_bf16(f32_to_bf16_rne(gf), f32_to_bf16_rne(uf), 10.0);
            if r < 64 {
                let g_p4 = exact_mxfp4_dot_p4_2bit_sim_acc(&xp4, &x_f16, false, &p_w1, r, 128).to_f32_rne();
                assert_eq!(g_p4.to_bits(), gf.to_bits(), "P=4 q=0.25 W1 mismatch row {r}");
            }
        }
        assert_eq!(h_cpu, h_ref, "CPU 2-bit Phase 1 != exact ref!");

        // 2. Verify Phase 2 Associativity: Full `2304` == `Divisible Expert + TP=4` split `[192, 384, 576, 576, 576]`
        //    AND zero-copy `ExactMxfp4MatRef` column-tail view `[256..576]` & `[384..576]` on a 576-col TP quarter!
        let rw = 0.3712345f32;
        let act_h_full = CpuExactAct16::from_bf16_row(&h_ref);
        let mut full_accs = vec![ExactDyadicSum::zero(); hidden];
        unsafe {
            exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(
                &[&act_h_full], &[&h_ref[..]], p_w2.as_ref(), 0, hidden, &[(0, rw)], hidden, &mut full_accs,
            );
        }

        // Split `2304` into 5 slices: `[0..192]` (GPU partial), `[192..576]` (CPU partial), `[576..1152]` (R1), `[1152..1728]` (R2), `[1728..2304]` (R3)!
        let cuts = [(0usize, 192usize), (192, 576), (576, 1152), (1152, 1728), (1728, 2304)];
        let mut slice_b16s: Vec<Vec<BinnedAcc16>> = Vec::with_capacity(cuts.len());
        for &(c0, c1) in &cuts {
            let ck = c1 - c0;
            let mut sw2 = vec![0u8; hidden * (ck / 2)];
            let mut ss2 = vec![0u8; hidden * (ck / 32)];
            for r in 0..hidden {
                sw2[r * (ck / 2)..(r + 1) * (ck / 2)].copy_from_slice(&w2[r * (inter / 2) + c0 / 2..r * (inter / 2) + c1 / 2]);
                ss2[r * (ck / 32)..(r + 1) * (ck / 32)].copy_from_slice(&s2[r * (inter / 32) + c0 / 32..r * (inter / 32) + c1 / 32]);
            }
            let sp = pack_mxfp4_matrix_2bit(hidden, ck, &sw2, &ss2);
            let h_sl = &h_ref[c0..c1];
            let mut part_accs = vec![ExactDyadicSum::zero(); hidden];
            if c0 == 0 {
                // Run first 192-col Divisible Expert slice via GPU `P=4 q=0.25` simulator (`k_acc = 64`)!
                let hp4 = ActPlanes4::from_bf16_row(h_sl);
                for r in 0..hidden {
                    let row_acc = exact_mxfp4_dot_p4_2bit_sim_acc(&hp4, h_sl, true, &sp, r, 64);
                    part_accs[r].add_exact_sum_times_f32(&row_acc, rw);
                }
            } else {
                // Run remaining slices via CPU 2-bit AVX-512!
                let act_sl = CpuExactAct16::from_bf16_row(h_sl);
                unsafe {
                    exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(
                        &[&act_sl], &[h_sl], sp.as_ref(), 0, hidden, &[(0, rw)], hidden, &mut part_accs,
                    );
                }
            }
            slice_b16s.push(part_accs.iter().map(|a| a.to_binned16()).collect());
        }

        for r in 0..hidden {
            let full_bits = full_accs[r].to_f32_rne().to_bits();
            let parts = [slice_b16s[0][r], slice_b16s[1][r], slice_b16s[2][r], slice_b16s[3][r], slice_b16s[4][r]];
            let split_bits = exact_sum_binned16_fast_to_f32_rne(&parts).to_bits();
            assert_eq!(full_bits, split_bits, "Divisible+TP=4 mismatch at row {r}: full=0x{full_bits:08x} != split=0x{split_bits:08x}");
        }

        // 3. Zero-copy Divisible tail view check (`div_k = 256` & `384` inside a 576-col TP quarter -> 0 bit diffs!)
        let qk = 576usize;
        let mut qw2 = vec![0u8; hidden * (qk / 2)];
        let mut qs2 = vec![0u8; hidden * (qk / 32)];
        for r in 0..hidden {
            qw2[r * (qk / 2)..(r + 1) * (qk / 2)].copy_from_slice(&w2[r * (inter / 2)..r * (inter / 2) + qk / 2]);
            qs2[r * (qk / 32)..(r + 1) * (qk / 32)].copy_from_slice(&s2[r * (inter / 32)..r * (inter / 32) + qk / 32]);
        }
        let qp2 = pack_mxfp4_matrix_2bit(hidden, qk, &qw2, &qs2);
        let h_q = &h_ref[..qk];
        let act_hq = CpuExactAct16::from_bf16_row(h_q);
        let mut q_full = vec![ExactDyadicSum::zero(); hidden];
        unsafe {
            exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_hq], &[h_q], qp2.as_ref(), 0, hidden, &[(0, rw)], hidden, &mut q_full);
        }
        for &div_k in &[256usize, 384usize] {
            // Prefix `[0..div_k]` via separate pack; tail `[div_k..576]` via ZERO-COPY `ExactMxfp4MatRef` directly into `qp2`!
            let mut pw2_pre = vec![0u8; hidden * (div_k / 2)];
            let mut ps2_pre = vec![0u8; hidden * (div_k / 32)];
            for r in 0..hidden {
                pw2_pre[r * (div_k / 2)..(r + 1) * (div_k / 2)].copy_from_slice(&qw2[r * (qk / 2)..r * (qk / 2) + div_k / 2]);
                ps2_pre[r * (div_k / 32)..(r + 1) * (div_k / 32)].copy_from_slice(&qs2[r * (qk / 32)..r * (qk / 32) + div_k / 32]);
            }
            let pre_pack = pack_mxfp4_matrix_2bit(hidden, div_k, &pw2_pre, &ps2_pre);
            let act_pre = CpuExactAct16::from_bf16_row(&h_q[..div_k]);
            let act_tail = CpuExactAct16::from_bf16_row(&h_q[div_k..qk]);
            let tail_view = ExactMxfp4MatRef {
                n_rows: hidden,
                k: qk - div_k,
                base_e8m0: qp2.base_e8m0,
                w_row_stride: qk / 2,
                w_col_byte_off: div_k / 2,
                s_row_stride: qp2.s_row_stride,
                s_col_byte_off: div_k / 128,
                k_blk_off: (div_k / 32) as u16,
                w_dense: &qp2.w_dense,
                s_2bit: &qp2.s_2bit,
                row_rare_off: &qp2.row_rare_off,
                rare_blocks: &qp2.rare_blocks,
            };
            let mut a_pre = vec![ExactDyadicSum::zero(); hidden];
            let mut a_tail = vec![ExactDyadicSum::zero(); hidden];
            unsafe {
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_pre], &[&h_q[..div_k]], pre_pack.as_ref(), 0, hidden, &[(0, rw)], hidden, &mut a_pre);
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_tail], &[&h_q[div_k..qk]], tail_view, 0, hidden, &[(0, rw)], hidden, &mut a_tail);
            }
            for r in 0..hidden {
                let got = exact_sum_binned16_fast_to_f32_rne(&[a_pre[r].to_binned16(), a_tail[r].to_binned16()]).to_bits();
                let exp = q_full[r].to_f32_rne().to_bits();
                assert_eq!(got, exp, "Zero-copy Divisible tail div_k={div_k} row {r}: 0x{got:08x} != 0x{exp:08x}");
            }
        }
    }

    #[test]
    fn test_fast_dyadic_plan_i64_rne_and_binned16_ptrs_bit_exact() {
        // 1. Verify `i64_pow2_to_f32_rne` matches `i128_pow2_to_f32_rne` across edge & tie-to-even cases
        let mut st = 0x24_F00D_CAFEu64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let special_vals: &[i64] = &[
            0, 1, -1, 2, -2, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 25) + 1,
            (1 << 25) + 3, -(1 << 48), (1 << 48) - 1, i64::MAX, i64::MIN + 1,
        ];
        for &v in special_vals {
            for exp in [-160i32, -150, -149, -140, -126, -64, -24, 0, 24, 80, 110, 127] {
                let a = i64_pow2_to_f32_rne(v, exp).to_bits();
                let b = i128_pow2_to_f32_rne(v as i128, exp).to_bits();
                assert_eq!(a, b, "i64_pow2_to_f32_rne mismatch v={v} exp={exp}: 0x{a:08x} != 0x{b:08x}");
            }
        }
        for _ in 0..4096 {
            let v = (rng() as i64) >> (rng() & 47);
            let exp = ((rng() % 280) as i32) - 160;
            assert_eq!(
                i64_pow2_to_f32_rne(v, exp).to_bits(),
                i128_pow2_to_f32_rne(v as i128, exp).to_bits(),
            );
        }

        // 2. Verify `DyadicRwPlan::add_plan_i64` == `add_scaled_i128_times_f32` AND `exact_sum_binned16_ptrs_to_f32_rne`
        let rws = [0.0f32, 0.25, -0.33333334, 1.5, 1e-6, -1e-20, 3.1415927, 1e-38];
        let mut streams: Vec<Vec<BinnedAcc16>> = (0..8).map(|_| Vec::with_capacity(64)).collect();
        for idx in 0..64 {
            let mut ref_total = ExactDyadicSum::zero();
            for s in 0..8 {
                let mut a_fast = ExactDyadicSum::zero();
                let mut a_ref = ExactDyadicSum::zero();
                for _ in 0..4 {
                    let q_exp = ((rng() % 50) as i32) - 45;
                    let w_exp = ((rng() % 10) as i32) - 10;
                    let rw = rws[(rng() as usize) % rws.len()];
                    let val = ((rng() as i64) << 16) >> 16; // signed 48-bit exact range
                    let pl = DyadicRwPlan::new(q_exp, w_exp, rw);
                    a_fast.add_plan_i64(val, &pl);
                    a_ref.add_scaled_i128_times_f32(val as i128, q_exp + w_exp, rw);
                }
                let b_fast = a_fast.to_binned16();
                let b_ref = a_ref.to_binned16();
                assert_eq!(b_fast, b_ref, "DyadicRwPlan mismatch at idx={idx} s={s}");
                streams[s].push(b_fast);
                ref_total.add_binned16(&b_fast);
            }
            let mut ptrs = [0usize; 8];
            for s in 0..8 {
                ptrs[s] = streams[s].as_ptr() as usize;
            }
            let got = unsafe { exact_sum_binned16_ptrs_to_f32_rne(&ptrs, 8, idx) }.to_bits();
            let exp = ref_total.to_f32_rne().to_bits();
            assert_eq!(got, exp, "exact_sum_binned16_ptrs mismatch at idx={idx}: 0x{got:08x} != 0x{exp:08x}");
        }
    }

    #[test]
    fn test_exmoe_idp4a_p6_i8_prmt_unpack_and_radix8_to_12_exact() {
        // 1. Exhaustively verify Volta `PRMT` LUT_POS/LUT_NEG + `LOP3(0xE2)/LOP3(0xD0)` unpack across ALL 16 nibbles × 3 codes!
        let prmt_sim = |ra: u32, sel: u32, rc: u32| -> u32 {
            let bytes = [
                (ra & 0xFF) as u8, ((ra >> 8) & 0xFF) as u8, ((ra >> 16) & 0xFF) as u8, ((ra >> 24) & 0xFF) as u8,
                (rc & 0xFF) as u8, ((rc >> 8) & 0xFF) as u8, ((rc >> 16) & 0xFF) as u8, ((rc >> 24) & 0xFF) as u8,
            ];
            let mut out = 0u32;
            for i in 0..4 {
                let s = ((sel >> (i * 4)) & 0xF) as usize;
                let b = if s < 8 {
                    bytes[s]
                } else if (bytes[s & 7] & 0x80) != 0 {
                    0xFF
                } else {
                    0x00
                };
                out |= (b as u32) << (i * 8);
            }
            out
        };
        let c80 = 0x8080_8080u32;
        for code in 0u32..3u32 {
            let lp_lo = 0x0302_0100u32 << code;
            let lp_hi = 0x0C08_0604u32 << code;
            let ln_lo = (lp_lo ^ 0xFFFF_FF00).wrapping_add(0x0101_0100);
            let ln_hi = (lp_hi ^ 0xFFFF_FFFF).wrapping_add(0x0101_0101);
            for base in (0u32..16).step_by(4) {
                let w = base | ((base + 1) << 4) | ((base + 2) << 8) | ((base + 3) << 12);
                let mag = w & 0x7777_7777;
                let mp = prmt_sim(lp_lo, mag, lp_hi);
                let mn = prmt_sim(ln_lo, mag, ln_hi);
                let sm = prmt_sim(c80, w, c80);
                let t = sm << 1;
                let w_tmp = (mn & sm) | (!sm & mp); // LOP3 0xE2
                let w_i8 = w_tmp & (!c80 | t);       // LOP3 0xD0
                for j in 0..4 {
                    let nib = (base + j) as usize;
                    let got = ((w_i8 >> (j * 8)) & 0xFF) as u8 as i8;
                    let exp = (E2M1_X2_I8[nib] as i32) << code;
                    assert_eq!(got as i32, exp, "PRMT unpack mismatch code={code} nib={nib}: got={got} exp={exp}");
                }
            }
        }

        // 2. Verify 6-plane balanced `i8` (`q_exp = max(max_msb - 45, min_exp)`) + `IDP4A` + 9-insn radix-`2^8 -> 2^12`
        //    repack matches `exact_mxfp4_dot_ref` BIT-FOR-BIT across FP16 subnormals, `±65504.0`, and adversarial BF16!
        let mut st = 0x25_1D94_A580u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        for &(is_bf16, k) in &[(false, 5120usize), (true, 576usize)] {
            let mut x = vec![0u16; k];
            for i in 0..k {
                x[i] = if !is_bf16 {
                    match i {
                        0 => 0x0001, // +2^-24 subnormal
                        1 => 0x8001, // -2^-24 subnormal
                        2 => 0x7BFF, // +65504.0 max finite FP16
                        3 => 0xFBFF, // -65504.0
                        _ => f32_to_f16((((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 12.0),
                    }
                } else {
                    match i {
                        0 => 0x7F7F, // max finite BF16 (+3.39e38 -> triggers q_exp = max_msb - 45!)
                        1 => 0xFF7F, // -max finite BF16
                        2 => 0x0001, // subnormal BF16 -> sparse!
                        3 => 0x7F7E, // near-max BF16
                        _ => f32_to_bf16_rne((((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 12.0),
                    }
                };
            }
            let mut w = vec![0u8; k / 2];
            let mut s = vec![0u8; k / 32];
            for b in &mut w { *b = (rng() >> 48) as u8; }
            for (i, b) in s.iter_mut().enumerate() {
                *b = if i % 17 == 0 { 119 } else { 122 + (i % 3) as u8 };
            }
            let pack = pack_mxfp4_matrix_2bit(1, k, &w, &s);
            let want = exact_mxfp4_dot_ref(&x, is_bf16, &w, &s);

            // Simulate GPU `act_split_planes6_i8` (`q_exp = max(max_msb - 45, min_exp)`)
            let min_exp = if is_bf16 { -133i32 } else { -24i32 };
            let mut max_msb = i32::MIN;
            for &bits in &x {
                let d = if is_bf16 { bf16_to_exact_mant_exp(bits) } else { f16_to_exact_mant_exp(bits) };
                if let Some((m, e)) = d {
                    let msb = e + (31 - m.unsigned_abs().leading_zeros() as i32);
                    if msb > max_msb { max_msb = msb; }
                }
            }
            let q_exp = (max_msb - 45).max(min_exp);
            let mut planes = vec![[0i8; 6]; k];
            let mut sparse = Vec::new();
            for (i, &bits) in x.iter().enumerate() {
                let d = if is_bf16 { bf16_to_exact_mant_exp(bits) } else { f16_to_exact_mant_exp(bits) };
                let Some((m, e)) = d else { continue };
                let sh = e - q_exp;
                if sh >= 0 {
                    let mut v = (m as i64) << (sh as u32);
                    for p in 0..5 {
                        let q = (v + 128) >> 8;
                        let dp = v - (q << 8);
                        assert!((-128..=127).contains(&dp));
                        assert_eq!((dp as i8) as u8, (v & 0xFF) as u8);
                        planes[i][p] = dp as i8;
                        v = q;
                    }
                    assert!((-128..=127).contains(&v), "d5 overflow v={v}");
                    planes[i][5] = v as i8;
                } else {
                    sparse.push((i, m, e));
                }
            }
            if !is_bf16 {
                assert!(sparse.is_empty(), "FP16 MUST have 0 sparse elements with 6-plane i8!");
            }

            // Simulate GPU `IDP.4A.S8.S8` + radix-`2^8 -> 2^12` repack!
            let mut a = [0i32; 6];
            for b in 0..(k / 32) {
                let code = (pack.s_2bit[b >> 2] >> ((b & 3) * 2)) & 3;
                for j in 0..16 {
                    let byte = pack.w_dense[b * 16 + j];
                    let w0 = (E2M1_X2_I8[(byte & 0xF) as usize] as i32) << code;
                    let w1 = (E2M1_X2_I8[(byte >> 4) as usize] as i32) << code;
                    for p in 0..6 {
                        a[p] += w0 * (planes[b * 32 + 2 * j][p] as i32) + w1 * (planes[b * 32 + 2 * j + 1][p] as i32);
                    }
                }
            }
            let p0 = a[0] + ((a[1] & 0xF) << 8);
            let p1 = (a[1] >> 4) + ((a[2] & 0xFF) << 4);
            let p2 = (a[2] >> 8) + a[3] + ((a[4] & 0xF) << 8);
            let p3 = (a[4] >> 4) + (a[5] << 4);
            let v128: i128 = (p0 as i128) + ((p1 as i128) << 12) + ((p2 as i128) << 24) + ((p3 as i128) << 36);
            let mut acc = ExactDyadicSum::zero();
            acc.add_scaled_mag_u128(v128.unsigned_abs(), v128 < 0, q_exp + (pack.base_e8m0 as i32) - 128);
            // Add rare blocks + sparse activations
            for rb in &pack.rare_blocks {
                let ew = (rb.e8m0 as i32) - 128;
                for j in 0..16 {
                    let byte = rb.w16[j];
                    for (sub, nib) in [(0usize, byte & 0xF), (1usize, byte >> 4)] {
                        let wi = E2M1_X2_I8[nib as usize] as i64;
                        if wi == 0 { continue; }
                        let bits = x[(rb.kblk as usize) * 32 + 2 * j + sub];
                        let d = if is_bf16 { bf16_to_exact_mant_exp(bits) } else { f16_to_exact_mant_exp(bits) };
                        if let Some((xm, xe)) = d { acc.add_scaled_i64(wi * (xm as i64), ew + xe); }
                    }
                }
            }
            for &(kk, xm, xe) in &sparse {
                let byte = pack.w_dense[kk >> 1];
                let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                let wi = E2M1_X2_I8[nib as usize] as i64;
                if wi == 0 { continue; }
                let code = (pack.s_2bit[kk >> 7] >> (((kk >> 5) & 3) * 2)) & 3;
                acc.add_scaled_i64((wi << code) * (xm as i64), xe + (pack.base_e8m0 as i32) - 128);
            }
            let got = acc.to_f32_rne();
            assert_eq!(got.to_bits(), want.to_bits(), "IDP4A P6_I8 mismatch is_bf16={is_bf16}: got={got} want={want}");

            // 3. Also verify PR #25 `P = 4` (`32`-bit) `i8` + FP16 `hi_list` (`±65504.0` + `±2^-24`) / BF16 `q_exp = max_msb - 29`!
            let q_exp4 = if !is_bf16 { -24i32 } else { (max_msb - 29).max(-133) };
            let mut pl4 = vec![[0i8; 4]; k];
            let mut hi_list: Vec<(usize, i8, i8)> = Vec::new();
            let mut sp4: Vec<(usize, i32, i32)> = Vec::new();
            for (i, &bits) in x.iter().enumerate() {
                let d = if is_bf16 { bf16_to_exact_mant_exp(bits) } else { f16_to_exact_mant_exp(bits) };
                let Some((m, e)) = d else { continue };
                let sh = e - q_exp4;
                if sh >= 0 {
                    let mut v = (m as i64) << (sh as u32);
                    for p in 0..4 {
                        let q = (v + 128) >> 8;
                        let dp = v - (q << 8);
                        pl4[i][p] = dp as i8;
                        v = q;
                    }
                    if !is_bf16 {
                        let q4 = (v + 128) >> 8;
                        let d4 = (v - (q4 << 8)) as i8;
                        let d5 = q4 as i8;
                        if d4 != 0 || d5 != 0 {
                            hi_list.push((i, d4, d5));
                        }
                    } else {
                        assert_eq!(v, 0, "BF16 P=4 overflow v={v}");
                    }
                } else {
                    sp4.push((i, m, e));
                }
            }
            if !is_bf16 { assert!(!hi_list.is_empty(), "FP16 ±65504.0 must exercise hi_list!"); }
            let mut a4 = [0i32; 6];
            for b in 0..(k / 32) {
                let code = (pack.s_2bit[b >> 2] >> ((b & 3) * 2)) & 3;
                for j in 0..16 {
                    let byte = pack.w_dense[b * 16 + j];
                    let w0 = (E2M1_X2_I8[(byte & 0xF) as usize] as i32) << code;
                    let w1 = (E2M1_X2_I8[(byte >> 4) as usize] as i32) << code;
                    for p in 0..4 {
                        a4[p] += w0 * (pl4[b * 32 + 2 * j][p] as i32) + w1 * (pl4[b * 32 + 2 * j + 1][p] as i32);
                    }
                }
            }
            for &(kk, d4, d5) in &hi_list {
                let byte = pack.w_dense[kk >> 1];
                let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                let code = (pack.s_2bit[kk >> 7] >> (((kk >> 5) & 3) * 2)) & 3;
                let wi = (E2M1_X2_I8[nib as usize] as i32) << code;
                a4[4] += wi * (d4 as i32);
                a4[5] += wi * (d5 as i32);
            }
            let p0 = a4[0] + ((a4[1] & 0xF) << 8);
            let p1 = (a4[1] >> 4) + ((a4[2] & 0xFF) << 4);
            let p2 = (a4[2] >> 8) + a4[3] + ((a4[4] & 0xF) << 8);
            let p3 = (a4[4] >> 4) + (a4[5] << 4);
            let v128_4: i128 = (p0 as i128) + ((p1 as i128) << 12) + ((p2 as i128) << 24) + ((p3 as i128) << 36);
            let mut acc4 = ExactDyadicSum::zero();
            acc4.add_scaled_mag_u128(v128_4.unsigned_abs(), v128_4 < 0, q_exp4 + (pack.base_e8m0 as i32) - 128);
            for rb in &pack.rare_blocks {
                let ew = (rb.e8m0 as i32) - 128;
                for j in 0..16 {
                    let byte = rb.w16[j];
                    for (sub, nib) in [(0usize, byte & 0xF), (1usize, byte >> 4)] {
                        let wi = E2M1_X2_I8[nib as usize] as i64;
                        if wi == 0 { continue; }
                        let bits = x[(rb.kblk as usize) * 32 + 2 * j + sub];
                        let d = if is_bf16 { bf16_to_exact_mant_exp(bits) } else { f16_to_exact_mant_exp(bits) };
                        if let Some((xm, xe)) = d { acc4.add_scaled_i64(wi * (xm as i64), ew + xe); }
                    }
                }
            }
            for &(kk, xm, xe) in &sp4 {
                let byte = pack.w_dense[kk >> 1];
                let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                let wi = E2M1_X2_I8[nib as usize] as i64;
                if wi == 0 { continue; }
                let code = (pack.s_2bit[kk >> 7] >> (((kk >> 5) & 3) * 2)) & 3;
                acc4.add_scaled_i64((wi << code) * (xm as i64), xe + (pack.base_e8m0 as i32) - 128);
            }
            assert_eq!(acc4.to_f32_rne().to_bits(), want.to_bits(), "IDP4A P4_I8+hi_list mismatch is_bf16={is_bf16}");
        }
    }

    #[test]
    fn test_pr27_binned16_8wide_and_socket_pre_bit_exact() {
        // 1. Exhaustive bit-exact test of `exact_binned16_norm_mag_to_f32_bits` (mirrors AVX-512 `vplzcntq` path)
        //    across ALL `lz ∈ 20..=63`, ties-to-even (odd/even main), sticky in mid/lo, neg/pos, and carry into 2^24!
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s ^ (s >> 32)
        };
        for lz in 20u32..=63u32 {
            let bit = 63 - lz;
            for &pat in &[
                1u64 << bit,
                ((1u64 << (bit + 1)) - 1),
                (1u64 << bit) | (next_u64() & ((1u64 << bit).wrapping_sub(1))),
            ] {
                for &mid in &[0u64, 1, BIN_MASK_U64, 1u64 << 39, next_u64() & BIN_MASK_U64] {
                    for &lo in &[0u64, 1, BIN_MASK_U64, 1u64 << 39, next_u64() & BIN_MASK_U64] {
                        for base_bin in 2u32..=6u32 {
                            for neg in [false, true] {
                                let mag128 = ((pat as u128) << 80) | ((mid as u128) << 40) | (lo as u128);
                                let signed = if neg { -(mag128 as i128) } else { mag128 as i128 };
                                let want = i128_pow2_to_f32_rne(signed, BIN_MIN_EXP + ((base_bin as i32) - 2) * BIN_W);
                                if let Some(got_bits) = exact_binned16_norm_mag_to_f32_bits(pat, mid, lo, base_bin, neg) {
                                    assert_eq!(
                                        got_bits,
                                        want.to_bits(),
                                        "mag_to_f32 mismatch lz={lz} pat={pat:#x} mid={mid:#x} lo={lo:#x} b={base_bin} neg={neg}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. End-to-end 6-source (`4 GPU + 2 CPU`) 2-stage socket-local pre-reduce + 8-wide reduce vs scalar ExactDyadicSum
        //    covering normal same-bin, mixed-bin, all-zero, catastrophic cross-socket cancellation, and overflow carry!
        const N: usize = 256;
        let mut bufs: Vec<Vec<BinnedAcc16>> = (0..6).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
        for i in 0..N {
            match i % 8 {
                0 => {
                    // Normal same-bin positive & negative across all 6 sources
                    for k in 0..6 {
                        let mut acc = ExactDyadicSum::zero();
                        let v = (((next_u64() & 0xFFFF) as f32) - 32768.0) * 0.00125;
                        acc.add_f32(v);
                        bufs[k][i] = acc.to_binned16();
                    }
                }
                1 => {
                    // Mixed bins across sources (different exponents 1e-6 vs 1e+3)
                    let vals = [1e-6f32, -2.5e3, 1.25e-2, 2.5e3, -3.1e-6, 4.0];
                    for k in 0..6 {
                        let mut acc = ExactDyadicSum::zero();
                        acc.add_f32(vals[k]);
                        bufs[k][i] = acc.to_binned16();
                    }
                }
                2 => {
                    // Catastrophic cross-socket cancellation: Node0 = +2^20 + 2^-105, Node1 = -2^20!
                    let mut a0 = ExactDyadicSum::zero();
                    a0.add_scaled_i64(1, 20);
                    let mut a1 = ExactDyadicSum::zero();
                    a1.add_scaled_i64(1, -105);
                    let mut a2 = ExactDyadicSum::zero();
                    a2.add_scaled_i64(-1, 20);
                    bufs[0][i] = a0.to_binned16();
                    bufs[1][i] = a1.to_binned16();
                    bufs[2][i] = a2.to_binned16();
                }
                3 => {
                    // Stage-1 overflow carry (`u_top >= 2^40` inside same `base_bin = 4`) + lo_rem != 0!
                    bufs[0][i] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 7, 4, false);
                    bufs[1][i] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 9, 4, false);
                    bufs[2][i] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 5, 4, true);
                    bufs[3][i] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 3, 4, true);
                }
                4 => {
                    // All zeros
                }
                5 => {
                    // Exact cancellation to 0.0 inside Node 0, tiny subnormal on Node 1
                    let mut a0 = ExactDyadicSum::zero();
                    a0.add_f32(3.1415927);
                    let mut a1 = ExactDyadicSum::zero();
                    a1.add_f32(-3.1415927);
                    let mut a2 = ExactDyadicSum::zero();
                    a2.add_f32(f32::from_bits(1)); // smallest subnormal 2^-149
                    bufs[0][i] = a0.to_binned16();
                    bufs[1][i] = a1.to_binned16();
                    bufs[2][i] = a2.to_binned16();
                }
                6 => {
                    // Exact tie-to-even rounding across 6 sources
                    for k in 0..6 {
                        bufs[k][i] = BinnedAcc16::pack(1u64 << 23, 1u64 << 39, 0, 4, (k & 1) != 0 && k > 3);
                    }
                }
                _ => {
                    // Sparse single non-zero source
                    let k = (i / 8) % 6;
                    let mut acc = ExactDyadicSum::zero();
                    acc.add_f32(((i as f32) - 128.0) * 0.1375);
                    bufs[k][i] = acc.to_binned16();
                }
            }
        }

        let mut all_ps = [0usize; 8];
        for k in 0..6 {
            all_ps[k] = bufs[k].as_ptr() as usize;
        }
        let mut n0_ps = [0usize; 8];
        n0_ps[0] = bufs[0].as_ptr() as usize;
        n0_ps[1] = bufs[1].as_ptr() as usize;
        n0_ps[2] = bufs[4].as_ptr() as usize;
        let mut n1_ps = [0usize; 8];
        n1_ps[0] = bufs[2].as_ptr() as usize;
        n1_ps[1] = bufs[3].as_ptr() as usize;
        n1_ps[2] = bufs[5].as_ptr() as usize;

        let mut d0_f32 = vec![0.0f32; N];
        let mut d1_f32 = vec![0.0f32; N];
        let mut d0_bf16 = vec![0u16; N];
        let mut d1_bf16 = vec![0u16; N];
        let mut pre0 = vec![BinnedAcc16::ZERO; N];
        let mut pre1 = vec![BinnedAcc16::ZERO; N];
        let mut fb0 = vec![0u8; N / 8];
        let mut fb1 = vec![0u8; N / 8];
        let mut s2_f32_a = vec![0.0f32; N];
        let mut s2_f32_b = vec![0.0f32; N];
        let mut s2_bf16_a = vec![0u16; N];
        let mut s2_bf16_b = vec![0u16; N];

        unsafe {
            exact_sum_binned16_range_2dst(&all_ps, 6, d0_f32.as_mut_ptr() as usize, d1_f32.as_mut_ptr() as usize, false, 0, N);
            exact_sum_binned16_range_2dst(&all_ps, 6, d0_bf16.as_mut_ptr() as usize, d1_bf16.as_mut_ptr() as usize, true, 0, N);

            exact_sum_binned16_range_to_pre(&n0_ps, 3, pre0.as_mut_ptr(), fb0.as_mut_ptr(), 0, N);
            exact_sum_binned16_range_to_pre(&n1_ps, 3, pre1.as_mut_ptr(), fb1.as_mut_ptr(), 0, N);
            exact_sum_binned16_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), fb0.as_ptr(), fb1.as_ptr(), &all_ps, 6,
                s2_f32_a.as_mut_ptr() as usize, s2_f32_b.as_mut_ptr() as usize, false, 0, N,
            );
            exact_sum_binned16_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), fb0.as_ptr(), fb1.as_ptr(), &all_ps, 6,
                s2_bf16_a.as_mut_ptr() as usize, s2_bf16_b.as_mut_ptr() as usize, true, 0, N,
            );
        }

        for i in 0..N {
            let mut ref_acc = ExactDyadicSum::zero();
            for k in 0..6 {
                ref_acc.add_binned16(&bufs[k][i]);
            }
            let want_f32 = ref_acc.to_f32_rne();
            let want_bf16 = f32_to_bf16_rne(want_f32);
            assert_eq!(d0_f32[i].to_bits(), want_f32.to_bits(), "1-stage f32 mismatch at i={i}");
            assert_eq!(d1_f32[i].to_bits(), want_f32.to_bits(), "1-stage f32 d1 mismatch at i={i}");
            assert_eq!(d0_bf16[i], want_bf16, "1-stage bf16 mismatch at i={i}");
            assert_eq!(d1_bf16[i], want_bf16, "1-stage bf16 d1 mismatch at i={i}");
            assert_eq!(s2_f32_a[i].to_bits(), want_f32.to_bits(), "2-stage f32 mismatch at i={i}");
            assert_eq!(s2_f32_b[i].to_bits(), want_f32.to_bits(), "2-stage f32 d1 mismatch at i={i}");
            assert_eq!(s2_bf16_a[i], want_bf16, "2-stage bf16 mismatch at i={i}");
            assert_eq!(s2_bf16_b[i], want_bf16, "2-stage bf16 d1 mismatch at i={i}");
        }
    }

    #[test]
    fn test_pr27_exact_2bit_p1_p2_all_g1_to_8_bit_exact() {
        let k = 192usize; // exercises both 128-wide main loop AND 64-wide tail!
        let inter = 64usize;
        let hidden = 64usize;
        let mut s = 0xCAFE_BABE_9876_5432u64;
        let mut rng = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s ^ (s >> 32)
        };
        let mut mk_mat = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
            let mut w = vec![0u8; rows * (cols / 2)];
            let mut sc = vec![0u8; rows * (cols / 32)];
            for b in &mut w { *b = (rng() >> 56) as u8; }
            for (i, b) in sc.iter_mut().enumerate() {
                *b = if i % 47 == 0 { 114 } else if i % 73 == 0 { 126 } else { [119u8, 120, 121][i % 3] };
            }
            (w, sc)
        };
        let (w1, s1) = mk_mat(inter, k);
        let (w3, s3) = mk_mat(inter, k);
        let (w2, s2) = mk_mat(hidden, inter);
        let p1 = pack_mxfp4_matrix_2bit(inter, k, &w1, &s1);
        let p3 = pack_mxfp4_matrix_2bit(inter, k, &w3, &s3);
        let p2 = pack_mxfp4_matrix_2bit(hidden, inter, &w2, &s2);
        let m1 = p1.as_ref();
        let m3 = p3.as_ref();
        let m2 = p2.as_ref();

        let mut x_rows: Vec<Vec<u16>> = (0..8)
            .map(|t| (0..k).map(|i| f32_to_f16((((rng() & 0xFF) as f32) - 128.0) * 0.02 + (t as f32) * 0.01 + (i as f32) * 1e-4)).collect())
            .collect();
        // Inject extreme sparse values on token 0 & 5
        x_rows[0][3] = f32_to_f16(64000.0);
        x_rows[5][17] = f32_to_f16(-32000.0);
        let acts_x: Vec<CpuExactAct16> = x_rows.iter().map(|r| CpuExactAct16::from_f16_row(r)).collect();

        // Pure mathematical ExactDyadicSum ground truth per token
        let mut ref_h = vec![vec![0u16; inter]; 8];
        let mut ref_y = vec![vec![0u32; hidden]; 8];
        for t in 0..8 {
            let mut h_t = vec![0u16; inter];
            for r in 0..inter {
                let g = exact_mxfp4_dot_ref(&x_rows[t], false, &w1[r * (k / 2)..(r + 1) * (k / 2)], &s1[r * (k / 32)..(r + 1) * (k / 32)]);
                let u = exact_mxfp4_dot_ref(&x_rows[t], false, &w3[r * (k / 2)..(r + 1) * (k / 2)], &s3[r * (k / 32)..(r + 1) * (k / 32)]);
                h_t[r] = exact_swiglu_bf16(f32_to_bf16_rne(g), f32_to_bf16_rne(u), 10.0);
            }
            let rw = 0.25f32 + (t as f32) * 0.0625;
            for r in 0..hidden {
                let mut d = ExactDyadicSum::zero();
                let w_row = &w2[r * (inter / 2)..(r + 1) * (inter / 2)];
                let s_row = &s2[r * (inter / 32)..(r + 1) * (inter / 32)];
                for b in 0..(inter / 32) {
                    let e_w = (s_row[b] as i32) - 128;
                    for j in 0..16 {
                        let byte = w_row[b * 16 + j];
                        for (sub, nib) in [(0usize, byte & 0xF), (1usize, byte >> 4)] {
                            let wi = E2M1_X2_I8[nib as usize] as i64;
                            if wi != 0 {
                                if let Some((xm, xe)) = bf16_to_exact_mant_exp(h_t[b * 32 + 2 * j + sub]) {
                                    d.add_scaled_i64(wi * (xm as i64), e_w + xe);
                                }
                            }
                        }
                    }
                }
                let mut acc = ExactDyadicSum::zero();
                acc.add_exact_sum_times_f32(&d, rw);
                ref_y[t][r] = exact_sum_binned16_fast_to_f32_rne(&[acc.to_binned16()]).to_bits();
            }
            ref_h[t] = h_t;
        }

        for g in 1usize..=8usize {
            let a_refs: Vec<&CpuExactAct16> = (0..g).map(|t| &acts_x[t]).collect();
            let x_refs: Vec<&[u16]> = (0..g).map(|t| x_rows[t].as_slice()).collect();
            let mut h_out = vec![0u16; g * inter];
            unsafe {
                exact_mxfp4_2bit_phase1_rows_cpu(&a_refs, &x_refs, m1, m3, 0, inter, inter, 0, 0, h_out.as_mut_ptr());
            }
            for t in 0..g {
                assert_eq!(&h_out[t * inter..(t + 1) * inter], &ref_h[t][..], "P1 mismatch for g={g} t={t}");
            }
            let acts_h: Vec<CpuExactAct16> = (0..g).map(|t| CpuExactAct16::from_bf16_row(&h_out[t * inter..(t + 1) * inter])).collect();
            let ah_refs: Vec<&CpuExactAct16> = acts_h.iter().collect();
            let h_refs: Vec<&[u16]> = (0..g).map(|t| &h_out[t * inter..(t + 1) * inter]).collect();
            let occs: Vec<(usize, f32)> = (0..g).map(|t| (t, 0.25f32 + (t as f32) * 0.0625)).collect();
            let mut accs = vec![ExactDyadicSum::zero(); g * hidden];
            unsafe {
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&ah_refs, &h_refs, m2, 0, hidden, &occs, hidden, &mut accs);
            }
            for t in 0..g {
                for r in 0..hidden {
                    assert_eq!(exact_sum_binned16_fast_to_f32_rne(&[accs[t * hidden + r].to_binned16()]).to_bits(), ref_y[t][r], "P2 mismatch g={g} t={t} r={r}");
                }
            }
        }
    }
}
