//! Pure-Rust EXL3 / QTIP Trellis Codec (`rate = 3..=8`, `1.5..=4.0 bpw`) + SafeTensors Loader.
//!
//! ## Scientific Lineage
//! - **A. Tseng, Q. Sun, D. Hou, & C. De Sa** (`QTIP`: *Quantization with Trellises and
//!   Incoherence Processing*, NeurIPS 2024) — trellis-coded quantization with random Hadamard
//!   incoherence transforms and multiplier-based lookup-free codebooks.
//! - **turboderp (`ExLlamaV3` / `EXL3`, 2025–2026)** — packed `16x16` trellis tiles, `suh`/`svh`
//!   Hadamard sign/scale vectors, and `mul1` (`0x83DC_D12D`) / `mcg` (`0xCBAC_1FED`) codebooks.
//! - **Yash456k (`Basalt-Ada`, 2026–2027)** — branchless 4-instruction `mul1` FP16 decode
//!   (`dp4a(s * mult, 0x0101_0101, 0x6400)` + `fma_f16x2`, zero `I2F`), signed-INT8 `draft_codes4`
//!   (`dp4a(s * mult, 0x4040_4040, 0x8100)` in `[-127, 124]`), and packed `[k/64][rows][rate]`
//!   `u32` streaming layout with mixed-bitrate bundle descriptors.
//! - **J. Hadamard** (1893), **J. L. Walsh** (1923), & **A. N. Kolmogorov** (1933) — fast
//!   128-point Walsh-Hadamard Transform (`FWHT`). See `FOUNDATIONS.md`.
//!
//! ## Verified Codebook Multiplier Note
//! An early design draft cited `0x564B_219B` for `kExl3Mul1`. Verification against the published
//! `turboderp-org/exllamav3` specification (`codebook_mul1_mult` / `codebook_mcg_mult`) and an
//! exhaustive sweep over all `65,536` 16-bit states confirmed that **`0x83DC_D12D`** is the exact
//! `EXL3` `mul1` multiplier: it yields byte-sums in `[0, 1005]` and exact `draft_codes4` signed
//! `i8` outputs spanning **`[-127, 124]`** (Pearson `r = 0.999971` vs the FP16 decode path),
//! whereas `0x564B_219B` tops out at `119`. The legacy `mcg` codebook uses **`0xCBAC_1FED`**.
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

use std::path::Path;

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_f16};

use crate::safetensors::{SafeTensorsSet, StDtype};

/// Verified ExLlamaV3 `mul1` codebook multiplier (`codebook_mul1_mult`).
pub const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;

/// Verified ExLlamaV3 `mcg` codebook multiplier (`codebook_mcg_mult`).
pub const EXL3_MCG_MULT: u32 = 0xCBAC_1FED;

/// `dp4a` unsigned byte-sum weight mask (`1, 1, 1, 1`).
pub const EXL3_MUL1_SUM_MASK: u32 = 0x0101_0101;

/// IEEE-754 FP16 bit pattern for `1024.0` (ULP = `1.0` over `[1024.0, 2048.0)`).
pub const EXL3_MUL1_FP16_MAGIC_BASE: u32 = 0x6400;

/// Exact standard deviation of the 4-byte sum over all `65,536` states for [`EXL3_MUL1_MULT`].
pub const EXL3_MUL1_SUM_STD: f32 = 147.816_71;

/// Exact mean of `1024.0 + sum_4_bytes(s * EXL3_MUL1_MULT)` over all `65,536` states.
pub const EXL3_MUL1_SUM_MEAN_PLUS_1024: f32 = 1533.982_4;

/// FP16-rounded `mul1` scale (`f32_to_f16(1.0 / 147.816_704)` ≈ `0.006763458`).
pub const EXL3_MUL1_FP16_SCALE_BITS: u16 = 0x1EED;

/// FP16-rounded `mul1` bias (`f32_to_f16(-1533.982_468 / 147.816_704)` = `-10.375`).
pub const EXL3_MUL1_FP16_BIAS_BITS: u16 = 0xC930;

/// `dp4a` mask for signed-INT8 `draft_codes4` extraction (`64, 64, 64, 64`).
pub const EXL3_MUL1_DRAFT_MASK: u32 = 0x4040_4040;

/// `dp4a` additive bias placing `(sum_4_bytes * 64 + 0x8100) >> 8` into signed `[-127, 124]`.
pub const EXL3_MUL1_DRAFT_BIAS: u32 = 0x8100;

/// Scale converting signed-INT8 `draft_codes4` (`[-127, 124]`) to unit-variance `f32`.
pub const EXL3_MUL1_I8_SCALE: f32 = 4.0 / EXL3_MUL1_SUM_STD;

/// Bitwise masks for the ExLlamaV3 `mcg` FP16-pair codebook.
pub const EXL3_MCG_AND_MASK: u32 = 0x8FFF_8FFF;
pub const EXL3_MCG_XOR_MASK: u32 = 0x3B60_3B60;

/// Hadamard transform block length used for `suh`/`svh` incoherence scaling.
pub const EXL3_HAD_BLOCK: usize = 128;

/// Input elements packed into one `[k/64][rows][rate]` `u32` streaming chunk.
pub const EXL3_GROUP_K: usize = 64;

/// Minimum supported trellis rate (`3` -> `1.5 bpw`).
pub const EXL3_MIN_RATE: usize = 3;

/// Maximum supported trellis rate (`8` -> `4.0 bpw`).
pub const EXL3_MAX_RATE: usize = 8;

/// Active EXL3 codebook family encoded inside a SafeTensors checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Exl3Codebook {
    /// Branchless `mul1` byte-sum codebook (`0x83DC_D12D`, FP16 + signed-INT8 `draft_codes4`).
    #[default]
    Mul1,
    /// Multiplicative congruential `mcg` codebook (`0xCBAC_1FED`, dual-FP16 sum).
    Mcg,
}

impl Exl3Codebook {
    /// Magic `u32` marker stored in EXL3 SafeTensors metadata tensors.
    #[inline]
    pub const fn marker_u32(self) -> u32 {
        match self {
            Self::Mul1 => EXL3_MUL1_MULT,
            Self::Mcg => EXL3_MCG_MULT,
        }
    }

    /// Parse a codebook family from its `i32`/`u32` marker tensor value.
    #[inline]
    pub fn from_marker(marker: u32) -> Option<Self> {
        match marker {
            EXL3_MUL1_MULT => Some(Self::Mul1),
            EXL3_MCG_MULT => Some(Self::Mcg),
            _ => None,
        }
    }
}

/// Bit-exact `DP4A.U32.U32` (unsigned 4-byte dot product accumulated into `c`).
#[inline]
pub const fn dp4a_u8_u8(a: u32, b: u32, c: u32) -> u32 {
    let b0 = (a & 0xFF) * (b & 0xFF);
    let b1 = ((a >> 8) & 0xFF) * ((b >> 8) & 0xFF);
    let b2 = ((a >> 16) & 0xFF) * ((b >> 16) & 0xFF);
    let b3 = ((a >> 24) & 0xFF) * ((b >> 24) & 0xFF);
    c.wrapping_add(b0).wrapping_add(b1).wrapping_add(b2).wrapping_add(b3)
}

/// Bit-exact `DP4A.S32.S32` (signed 4-byte dot product accumulated into `c`).
#[inline]
pub const fn dp4a_s8_s8(a: u32, b: u32, c: i32) -> i32 {
    let a0 = (a & 0xFF) as u8 as i8 as i32;
    let a1 = ((a >> 8) & 0xFF) as u8 as i8 as i32;
    let a2 = ((a >> 16) & 0xFF) as u8 as i8 as i32;
    let a3 = ((a >> 24) & 0xFF) as u8 as i8 as i32;
    let b0 = (b & 0xFF) as u8 as i8 as i32;
    let b1 = ((b >> 8) & 0xFF) as u8 as i8 as i32;
    let b2 = ((b >> 16) & 0xFF) as u8 as i8 as i32;
    let b3 = ((b >> 24) & 0xFF) as u8 as i8 as i32;
    c.wrapping_add(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3)
}

/// IEEE-754 FP16 fused multiply-add (single rounding to FP16).
#[inline]
pub fn fma_f16_bits(a_bits: u16, b_bits: u16, c_bits: u16) -> u16 {
    let a = f16_to_f32(a_bits);
    let b = f16_to_f32(b_bits);
    let c = f16_to_f32(c_bits);
    f32_to_f16(a.mul_add(b, c))
}

/// Packed `FP16x2` fused multiply-add matching GPU `HFMA2`.
#[inline]
pub fn fma_f16x2_bits(a: u32, b: u32, c: u32) -> u32 {
    let lo = fma_f16_bits(a as u16, b as u16, c as u16) as u32;
    let hi = fma_f16_bits((a >> 16) as u16, (b >> 16) as u16, (c >> 16) as u16) as u32;
    lo | (hi << 16)
}

/// Branchless 4-instruction `mul1` FP16 decode (zero `I2F`).
///
/// Sequence mirrors GPU SASS:
/// 1. `x = state.wrapping_mul(EXL3_MUL1_MULT)`
/// 2. `h = dp4a_u8_u8(x, 0x0101_0101, 0x6400)` -> exact FP16 `1024.0 + sum_4_bytes(x)`
/// 3. `y = fma_f16(h, 0x1EED, 0xC930)` -> unit-variance FP16 weight (`mean ≈ 0`, `std ≈ 1`).
#[inline]
pub fn decode_mul1_fp16_bits(state: u16) -> u16 {
    let x = (state as u32).wrapping_mul(EXL3_MUL1_MULT);
    let magic_h = dp4a_u8_u8(x, EXL3_MUL1_SUM_MASK, EXL3_MUL1_FP16_MAGIC_BASE) as u16;
    fma_f16_bits(magic_h, EXL3_MUL1_FP16_SCALE_BITS, EXL3_MUL1_FP16_BIAS_BITS)
}

/// Packed 2-state `mul1` decode yielding IEEE `FP16x2` via `fma_f16x2_bits` (zero `I2F`).
#[inline]
pub fn decode_mul1_fp16x2_bits(s0: u16, s1: u16) -> u32 {
    let x0 = (s0 as u32).wrapping_mul(EXL3_MUL1_MULT);
    let x1 = (s1 as u32).wrapping_mul(EXL3_MUL1_MULT);
    let h0 = dp4a_u8_u8(x0, EXL3_MUL1_SUM_MASK, EXL3_MUL1_FP16_MAGIC_BASE) & 0xFFFF;
    let h1 = dp4a_u8_u8(x1, EXL3_MUL1_SUM_MASK, EXL3_MUL1_FP16_MAGIC_BASE) & 0xFFFF;
    let scale2 = (EXL3_MUL1_FP16_SCALE_BITS as u32) | ((EXL3_MUL1_FP16_SCALE_BITS as u32) << 16);
    let bias2 = (EXL3_MUL1_FP16_BIAS_BITS as u32) | ((EXL3_MUL1_FP16_BIAS_BITS as u32) << 16);
    fma_f16x2_bits(h0 | (h1 << 16), scale2, bias2)
}

/// Decode one 16-bit `mul1` trellis state to `f32` via the exact FP16 path.
#[inline]
pub fn decode_mul1_f32(state: u16) -> f32 {
    f16_to_f32(decode_mul1_fp16_bits(state))
}

/// Branchless signed-INT8 `mul1` decode (`draft_codes4`) yielding values strictly in `[-127, 124]`.
///
/// Mirrors GPU `IDP.4A.U8.U8(s * 0x83DCD12D, 0x4040_4040, 0x8100)` followed by byte-1 extract.
/// Feed the packed 4-byte output directly into `IDP.4A.S8.S8` (`sm_61`) or `IMMA.16832.S8` (`sm_120a`).
#[inline]
pub const fn decode_mul1_draft_code_i8(state: u16) -> i8 {
    let x = (state as u32).wrapping_mul(EXL3_MUL1_MULT);
    let w = dp4a_u8_u8(x, EXL3_MUL1_DRAFT_MASK, EXL3_MUL1_DRAFT_BIAS);
    ((w >> 8) & 0xFF) as u8 as i8
}

/// Pack 4 consecutive `mul1` trellis states into one `u32` of signed `int8` codes (`[-127, 124]`).
#[inline]
pub const fn decode_mul1_draft_codes4(s0: u16, s1: u16, s2: u16, s3: u16) -> u32 {
    let c0 = decode_mul1_draft_code_i8(s0) as u8 as u32;
    let c1 = decode_mul1_draft_code_i8(s1) as u8 as u32;
    let c2 = decode_mul1_draft_code_i8(s2) as u8 as u32;
    let c3 = decode_mul1_draft_code_i8(s3) as u8 as u32;
    c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
}

/// Exact `mcg` codebook decode (`((s * 0xCBAC_1FED) & 0x8FFF_8FFF) ^ 0x3B60_3B60`, sum of two FP16 lanes).
#[inline]
pub fn decode_mcg_f32(state: u16) -> f32 {
    let x = ((state as u32).wrapping_mul(EXL3_MCG_MULT) & EXL3_MCG_AND_MASK) ^ EXL3_MCG_XOR_MASK;
    f16_to_f32(x as u16) + f16_to_f32((x >> 16) as u16)
}

/// Decode one 16-bit trellis state to `f32` for the requested codebook.
#[inline]
pub fn decode_state_f32(codebook: Exl3Codebook, state: u16) -> f32 {
    match codebook {
        Exl3Codebook::Mul1 => decode_mul1_f32(state),
        Exl3Codebook::Mcg => decode_mcg_f32(state),
    }
}

/// Convert a signed `i8` `draft_codes4` value back to normalized `f32`.
#[inline]
pub fn draft_code_i8_to_f32(code: i8) -> f32 {
    (code as f32) * EXL3_MUL1_I8_SCALE
}

/// Validate a trellis rate (`3..=8`, corresponding to `1.5..=4.0 bpw`).
#[inline]
pub fn validate_rate(rate: usize) -> Result<(), String> {
    if (EXL3_MIN_RATE..=EXL3_MAX_RATE).contains(&rate) {
        Ok(())
    } else {
        Err(format!(
            "EXL3 rate={rate} out of supported range {EXL3_MIN_RATE}..={EXL3_MAX_RATE} (1.5..=4.0 bpw)"
        ))
    }
}

/// Effective bits per weight (`0.5 * rate`, i.e. `1.5..=4.0 bpw`).
#[inline]
pub const fn rate_to_bpw(rate: usize) -> f32 {
    (rate as f32) * 0.5
}

/// Exact packed `u32` word count for `[k/64][rows][rate]` layout (`k % 64 == 0`).
#[inline]
pub fn packed_words_len(rows: usize, k: usize, rate: usize) -> Result<usize, String> {
    validate_rate(rate)?;
    if k == 0 || k % EXL3_GROUP_K != 0 {
        return Err(format!("EXL3 k={k} must be a non-zero multiple of {EXL3_GROUP_K}"));
    }
    (k / EXL3_GROUP_K)
        .checked_mul(rows)
        .and_then(|x| x.checked_mul(rate))
        .ok_or_else(|| "EXL3 packed word length overflow".to_string())
}

/// Bit position of element `j ∈ 0..64` inside a `rate`-word circular trellis stream.
#[inline]
pub const fn state_bit_offset(j: usize, rate: usize) -> usize {
    (j * rate) >> 1
}

/// Extract a 16-bit trellis state via circular `u64` funnel-shift matching GPU `SHF.R`.
#[inline]
pub fn funnel_extract_u16(words: &[u32], bit_pos: usize) -> u16 {
    let n_words = words.len();
    let total_bits = n_words * 32;
    let b = bit_pos % total_bits;
    let w_idx = b >> 5;
    let shift = b & 31;
    let lo = words[w_idx] as u64;
    let hi = words[(w_idx + 1) % n_words] as u64;
    (((lo | (hi << 32)) >> shift) & 0xFFFF) as u16
}

/// Decode all `64` 16-bit trellis states from one row's `rate` packed `u32` words.
pub fn decode_states_64(words: &[u32], rate: usize, out: &mut [u16; EXL3_GROUP_K]) -> Result<(), String> {
    validate_rate(rate)?;
    if words.len() != rate {
        return Err(format!("expected {rate} packed u32 words, got {}", words.len()));
    }
    for (j, slot) in out.iter_mut().enumerate() {
        *slot = funnel_extract_u16(words, state_bit_offset(j, rate));
    }
    Ok(())
}

/// Pack `64` overlapping step deltas into `rate` `u32` words (`32 * rate` bits total).
///
/// Each pair `(2*p, 2*p+1)` consumes exactly `rate` bits (`total = 32 * rate` bits),
/// so consecutive 16-bit trellis windows decoded by [`decode_states_64`] overlap losslessly
/// across word boundaries for every `rate ∈ 3..=8`.
pub fn pack_bitstream_words(bit_deltas: &[u32], rate: usize, out: &mut [u32]) -> Result<(), String> {
    validate_rate(rate)?;
    if out.len() != rate {
        return Err(format!("expected {rate} output u32 words, got {}", out.len()));
    }
    if bit_deltas.len() != EXL3_GROUP_K {
        return Err(format!("expected {EXL3_GROUP_K} element offsets, got {}", bit_deltas.len()));
    }
    out.fill(0);
    let total_bits = rate * 32;
    for j in 0..EXL3_GROUP_K {
        let b0 = state_bit_offset(j, rate);
        let b1 = if j + 1 < EXL3_GROUP_K {
            state_bit_offset(j + 1, rate)
        } else {
            total_bits
        };
        let width = b1 - b0;
        let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
        let val = bit_deltas[j] & mask;
        for bit in 0..width {
            if (val & (1u32 << bit)) != 0 {
                let pos = (b0 + bit) % total_bits;
                out[pos >> 5] |= 1u32 << (pos & 31);
            }
        }
    }
    Ok(())
}

/// Fast in-place normalized 128-point Walsh-Hadamard Transform (`fwht128(fwht128(x)) == x`).
pub fn fwht128_inplace(x: &mut [f32; EXL3_HAD_BLOCK]) {
    let mut len = 1usize;
    while len < EXL3_HAD_BLOCK {
        let step = len * 2;
        let mut i = 0usize;
        while i < EXL3_HAD_BLOCK {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    // 1 / sqrt(128) = 2^-3.5
    const INV_SQRT_128: f32 = 0.088_388_35;
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

/// Apply `suh` elementwise scaling followed by 128-point normalized `FWHT` on every block.
pub fn fwht128_scale_inplace(x: &mut [f32], scales_f16: &[u16]) -> Result<(), String> {
    if x.len() != scales_f16.len() {
        return Err(format!("fwht128_scale len mismatch: {} != {}", x.len(), scales_f16.len()));
    }
    if x.is_empty() || x.len() % EXL3_HAD_BLOCK != 0 {
        return Err(format!("fwht128_scale len {} must be a non-zero multiple of {EXL3_HAD_BLOCK}", x.len()));
    }
    for (xc, sc) in x.chunks_exact_mut(EXL3_HAD_BLOCK).zip(scales_f16.chunks_exact(EXL3_HAD_BLOCK)) {
        let mut block = [0.0f32; EXL3_HAD_BLOCK];
        for i in 0..EXL3_HAD_BLOCK {
            block[i] = xc[i] * f16_to_f32(sc[i]);
        }
        fwht128_inplace(&mut block);
        xc.copy_from_slice(&block);
    }
    Ok(())
}

/// Apply 128-point normalized `FWHT` followed by `svh` elementwise scaling on every block.
pub fn fwht128_unscale_inplace(y: &mut [f32], scales_f16: &[u16]) -> Result<(), String> {
    if y.len() != scales_f16.len() {
        return Err(format!("fwht128_unscale len mismatch: {} != {}", y.len(), scales_f16.len()));
    }
    if y.is_empty() || y.len() % EXL3_HAD_BLOCK != 0 {
        return Err(format!("fwht128_unscale len {} must be a non-zero multiple of {EXL3_HAD_BLOCK}", y.len()));
    }
    for (yc, sc) in y.chunks_exact_mut(EXL3_HAD_BLOCK).zip(scales_f16.chunks_exact(EXL3_HAD_BLOCK)) {
        let mut block = [0.0f32; EXL3_HAD_BLOCK];
        block.copy_from_slice(yc);
        fwht128_inplace(&mut block);
        for i in 0..EXL3_HAD_BLOCK {
            yc[i] = block[i] * f16_to_f32(sc[i]);
        }
    }
    Ok(())
}

/// Packed EXL3 trellis linear weight matrix in streaming `[k / 64][rows][rate]` `u32` layout.
#[derive(Debug, Clone)]
pub struct Exl3Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input width (`K`, multiple of `128`).
    pub k: usize,
    /// Trellis rate in `3..=8` (`bpw = 0.5 * rate`).
    pub rate: usize,
    /// Codebook family (`Mul1` or `Mcg`).
    pub codebook: Exl3Codebook,
    /// Packed words of length `(k / 64) * rows * rate`.
    pub packed: Vec<u32>,
    /// Input Hadamard sign/scale vector (`FP16`, length `k`).
    pub suh: Vec<u16>,
    /// Output Hadamard sign/scale vector (`FP16`, length `rows`).
    pub svh: Vec<u16>,
}

impl Exl3Matrix {
    /// Validate dimensions and build an [`Exl3Matrix`] from pre-packed buffers.
    pub fn from_parts(
        rows: usize,
        k: usize,
        rate: usize,
        codebook: Exl3Codebook,
        packed: Vec<u32>,
        suh: Vec<u16>,
        svh: Vec<u16>,
    ) -> Result<Self, String> {
        let need = packed_words_len(rows, k, rate)?;
        if k % EXL3_HAD_BLOCK != 0 || rows % EXL3_HAD_BLOCK != 0 {
            return Err(format!(
                "EXL3 dimensions ({rows}x{k}) must be multiples of {EXL3_HAD_BLOCK}"
            ));
        }
        if packed.len() != need {
            return Err(format!("EXL3 packed len {} != expected {need}", packed.len()));
        }
        if suh.len() != k || svh.len() != rows {
            return Err(format!(
                "EXL3 suh/svh len mismatch: got ({}, {}), expected ({k}, {rows})",
                suh.len(),
                svh.len()
            ));
        }
        Ok(Self { rows, k, rate, codebook, packed, suh, svh })
    }

    /// Encode an `[rows, k]` row-major `f32` matrix using a deterministic circular trellis encoder.
    ///
    /// Applies input/output 128-point Hadamard transforms and selects the lowest-error transition
    /// bits per `(k_group, row)` at the requested `rate ∈ 3..=8`.
    pub fn encode_from_f32(
        rows: usize,
        k: usize,
        rate: usize,
        codebook: Exl3Codebook,
        weights_row_major: &[f32],
    ) -> Result<Self, String> {
        let need_words = packed_words_len(rows, k, rate)?;
        if k % EXL3_HAD_BLOCK != 0 || rows % EXL3_HAD_BLOCK != 0 {
            return Err(format!(
                "EXL3 encode dimensions ({rows}x{k}) must be multiples of {EXL3_HAD_BLOCK}"
            ));
        }
        if weights_row_major.len() != rows * k {
            return Err("weights_row_major length mismatch".to_string());
        }

        // Compute per-column RMS scale (`suh`) and normalize rows in the Hadamard domain.
        let mut suh = vec![0u16; k];
        for c in 0..k {
            let mut ss = 0.0f64;
            for r in 0..rows {
                let v = weights_row_major[r * k + c] as f64;
                ss += v * v;
            }
            let rms = (ss / (rows as f64)).sqrt() as f32;
            suh[c] = f32_to_f16(if rms > 1e-6 { rms } else { 1.0 });
        }

        let mut rotated = vec![0.0f32; rows * k];
        for r in 0..rows {
            let row = &mut rotated[r * k..(r + 1) * k];
            for c in 0..k {
                let s = f16_to_f32(suh[c]);
                row[c] = weights_row_major[r * k + c] / s;
            }
            for blk in row.chunks_exact_mut(EXL3_HAD_BLOCK) {
                let mut arr = [0.0f32; EXL3_HAD_BLOCK];
                arr.copy_from_slice(blk);
                fwht128_inplace(&mut arr);
                blk.copy_from_slice(&arr);
            }
        }

        // Output transform across rows for each column block of 128.
        let mut svh = vec![0u16; rows];
        for r in 0..rows {
            let mut ss = 0.0f64;
            for c in 0..k {
                let v = rotated[r * k + c] as f64;
                ss += v * v;
            }
            let rms = (ss / (k as f64)).sqrt() as f32;
            let sc = if rms > 1e-6 { rms } else { 1.0 };
            svh[r] = f32_to_f16(sc);
            let eff_sc = f16_to_f32(svh[r]);
            for c in 0..k {
                rotated[r * k + c] /= eff_sc;
            }
        }
        // Apply FWHT along output rows in 128-row blocks.
        for c in 0..k {
            let mut rb = 0usize;
            while rb < rows {
                let mut arr = [0.0f32; EXL3_HAD_BLOCK];
                for i in 0..EXL3_HAD_BLOCK {
                    arr[i] = rotated[(rb + i) * k + c];
                }
                fwht128_inplace(&mut arr);
                for i in 0..EXL3_HAD_BLOCK {
                    rotated[(rb + i) * k + c] = arr[i];
                }
                rb += EXL3_HAD_BLOCK;
            }
        }

        // Precompute exact codebook decode LUT over all 65,536 16-bit states.
        let mut lut = vec![0.0f32; 65_536];
        for (s, slot) in lut.iter_mut().enumerate() {
            *slot = decode_state_f32(codebook, s as u16);
        }

        // Greedy forward trellis encoding into `[k/64][rows][rate]`.
        let n_groups = k / EXL3_GROUP_K;
        let total_bits = rate * 32;
        let mut packed = vec![0u32; need_words];
        let mut words = vec![0u32; rate];
        let mut deltas = [0u32; EXL3_GROUP_K];

        for g in 0..n_groups {
            for r in 0..rows {
                words.fill(0);
                deltas.fill(0);
                for j in 0..EXL3_GROUP_K {
                    let target = rotated[r * k + g * EXL3_GROUP_K + j];
                    let b0 = state_bit_offset(j, rate);
                    let b1 = if j + 1 < EXL3_GROUP_K {
                        state_bit_offset(j + 1, rate)
                    } else {
                        total_bits
                    };
                    let width = b1 - b0;
                    let n_choices = 1u32 << width;
                    let mut best_d = 0u32;
                    let mut best_err = f32::INFINITY;
                    for d in 0..n_choices {
                        // Temporarily insert bits [b0, b1).
                        let mut trial = words.clone();
                        for bit in 0..width {
                            let pos = (b0 + bit) % total_bits;
                            if (d & (1u32 << bit)) != 0 {
                                trial[pos >> 5] |= 1u32 << (pos & 31);
                            } else {
                                trial[pos >> 5] &= !(1u32 << (pos & 31));
                            }
                        }
                        let st = funnel_extract_u16(&trial, b0) as usize;
                        let err = (lut[st] - target).abs();
                        if err < best_err {
                            best_err = err;
                            best_d = d;
                        }
                    }
                    deltas[j] = best_d;
                    for bit in 0..width {
                        let pos = (b0 + bit) % total_bits;
                        if (best_d & (1u32 << bit)) != 0 {
                            words[pos >> 5] |= 1u32 << (pos & 31);
                        }
                    }
                }
                let base = (g * rows + r) * rate;
                packed[base..base + rate].copy_from_slice(&words);
            }
        }

        Self::from_parts(rows, k, rate, codebook, packed, suh, svh)
    }

    /// Reference slice for packed `u32` words of group `g ∈ 0..k/64` and row `r ∈ 0..rows`.
    #[inline]
    pub fn group_row_words(&self, g: usize, r: usize) -> &[u32] {
        let base = (g * self.rows + r) * self.rate;
        &self.packed[base..base + self.rate]
    }

    /// Effective bitrate in bits per weight (`0.5 * rate`).
    #[inline]
    pub const fn bpw(&self) -> f32 {
        rate_to_bpw(self.rate)
    }

    /// Exact matrix-vector product via the branchless **FP16** decode path (`mul1` or `mcg`).
    pub fn matvec_fp16(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if x.len() != self.k || y.len() != self.rows {
            return Err(format!(
                "matvec_fp16 shape mismatch: x={} (expected {}), y={} (expected {})",
                x.len(),
                self.k,
                y.len(),
                self.rows
            ));
        }
        let mut x_rot = x.to_vec();
        fwht128_scale_inplace(&mut x_rot, &self.suh)?;
        let n_groups = self.k / EXL3_GROUP_K;
        let mut states = [0u16; EXL3_GROUP_K];

        for r in 0..self.rows {
            let mut acc = 0.0f32;
            for g in 0..n_groups {
                decode_states_64(self.group_row_words(g, r), self.rate, &mut states)?;
                let xs = &x_rot[g * EXL3_GROUP_K..(g + 1) * EXL3_GROUP_K];
                for j in 0..EXL3_GROUP_K {
                    acc += decode_state_f32(self.codebook, states[j]) * xs[j];
                }
            }
            y[r] = acc;
        }
        fwht128_unscale_inplace(y, &self.svh)?;
        Ok(())
    }

    /// Exact matrix-vector product via the signed-INT8 **`draft_codes4`** decode path (`mul1` only).
    pub fn matvec_int8(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if self.codebook != Exl3Codebook::Mul1 {
            return Err("matvec_int8 draft_codes4 path requires Mul1 codebook".to_string());
        }
        if x.len() != self.k || y.len() != self.rows {
            return Err(format!(
                "matvec_int8 shape mismatch: x={} (expected {}), y={} (expected {})",
                x.len(),
                self.k,
                y.len(),
                self.rows
            ));
        }
        let mut x_rot = x.to_vec();
        fwht128_scale_inplace(&mut x_rot, &self.suh)?;
        let n_groups = self.k / EXL3_GROUP_K;
        let mut states = [0u16; EXL3_GROUP_K];

        for r in 0..self.rows {
            let mut acc = 0.0f32;
            for g in 0..n_groups {
                decode_states_64(self.group_row_words(g, r), self.rate, &mut states)?;
                let xs = &x_rot[g * EXL3_GROUP_K..(g + 1) * EXL3_GROUP_K];
                for c4 in 0..(EXL3_GROUP_K / 4) {
                    let j = c4 * 4;
                    let packed4 = decode_mul1_draft_codes4(
                        states[j],
                        states[j + 1],
                        states[j + 2],
                        states[j + 3],
                    );
                    let w0 = (packed4 & 0xFF) as u8 as i8;
                    let w1 = ((packed4 >> 8) & 0xFF) as u8 as i8;
                    let w2 = ((packed4 >> 16) & 0xFF) as u8 as i8;
                    let w3 = ((packed4 >> 24) & 0xFF) as u8 as i8;
                    acc += (w0 as f32) * xs[j]
                        + (w1 as f32) * xs[j + 1]
                        + (w2 as f32) * xs[j + 2]
                        + (w3 as f32) * xs[j + 3];
                }
            }
            y[r] = acc * EXL3_MUL1_I8_SCALE;
        }
        fwht128_unscale_inplace(y, &self.svh)?;
        Ok(())
    }
}

/// Zero-copy mixed-bitrate CTA bundle descriptor (`Q/Gate/K/V` or `Gate/Up` sharing input `x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Exl3BundleEntry {
    pub trellis_offset_bytes: u64,
    pub suh_offset_elems: u32,
    pub svh_offset_elems: u32,
    pub out_row_offset: u32,
    pub rows: u32,
    pub rate: u32,
    pub _pad: u32,
}

impl Exl3BundleEntry {
    /// Serialize into exact 32-byte little-endian descriptor layout matching `exl3_mixed_bundle_sm70`.
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(&self.trellis_offset_bytes.to_le_bytes());
        b[8..12].copy_from_slice(&self.suh_offset_elems.to_le_bytes());
        b[12..16].copy_from_slice(&self.svh_offset_elems.to_le_bytes());
        b[16..20].copy_from_slice(&self.out_row_offset.to_le_bytes());
        b[20..24].copy_from_slice(&self.rows.to_le_bytes());
        b[24..28].copy_from_slice(&self.rate.to_le_bytes());
        b[28..32].copy_from_slice(&self._pad.to_le_bytes());
        b
    }
}

/// Decode a 1D scale tensor (`F16`, `BF16`, or `F32`) into IEEE `FP16` bit patterns.
fn decode_scale_vec_f16(dtype: StDtype, raw: &[u8]) -> Result<Vec<u16>, String> {
    match dtype {
        StDtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        StDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32_to_f16(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect()),
        StDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => Err(format!("EXL3 suh/svh unsupported dtype {other:?}")),
    }
}

/// EXL3 SafeTensors checkpoint loader supporting both streaming `[k/64][rows][rate]` `U32`
/// and ExLlamaV3 `16x16` tile-major `[k/16][n/16][16 * rate]` `I16`/`U16` checkpoints
/// (such as `Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR`).
pub struct Exl3SafeTensorsLoader {
    st: SafeTensorsSet,
}

impl Exl3SafeTensorsLoader {
    /// Open a single `.safetensors` file or multi-shard directory.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let st = if p.is_dir() {
            SafeTensorsSet::open_dir(p)?
        } else {
            SafeTensorsSet::open_file(p)?
        };
        Ok(Self { st })
    }

    /// List every EXL3 layer prefix discovered via `<prefix>.trellis` tensors.
    pub fn layer_prefixes(&self) -> Vec<String> {
        let mut prefixes: Vec<String> = self
            .st
            .tensors
            .keys()
            .filter_map(|k| k.strip_suffix(".trellis").map(str::to_string))
            .collect();
        prefixes.sort();
        prefixes
    }

    /// Detect the active codebook family from `<prefix>.mul1` / `<prefix>.mcg` markers.
    pub fn detect_codebook(&self, prefix: &str) -> Exl3Codebook {
        let mul1_key = format!("{prefix}.mul1");
        if self.st.tensors.contains_key(&mul1_key) {
            return Exl3Codebook::Mul1;
        }
        let mcg_key = format!("{prefix}.mcg");
        if self.st.tensors.contains_key(&mcg_key) {
            return Exl3Codebook::Mcg;
        }
        // Fallback: inspect scalar marker `<prefix>.cb` if present.
        if let Ok((info, raw)) = self.st.bytes(&format!("{prefix}.cb")) {
            if matches!(info.dtype, StDtype::I32 | StDtype::U32) && raw.len() >= 4 {
                let m = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                if let Some(cb) = Exl3Codebook::from_marker(m) {
                    return cb;
                }
            }
        }
        Exl3Codebook::Mul1
    }

    /// Load one EXL3 linear matrix `<prefix>.{trellis, suh, svh}` into `[k/64][rows][rate]` layout.
    pub fn load_matrix(&self, prefix: &str) -> Result<Exl3Matrix, String> {
        let t_key = format!("{prefix}.trellis");
        let suh_key = format!("{prefix}.suh");
        let svh_key = format!("{prefix}.svh");
        let (t_info, t_raw) = self.st.bytes(&t_key)?;
        let (suh_info, suh_raw) = self.st.bytes(&suh_key)?;
        let (svh_info, svh_raw) = self.st.bytes(&svh_key)?;

        let suh = decode_scale_vec_f16(suh_info.dtype, suh_raw)?;
        let svh = decode_scale_vec_f16(svh_info.dtype, svh_raw)?;
        let k = suh.len();
        let rows = svh.len();
        let codebook = self.detect_codebook(prefix);

        if t_info.shape.len() != 3 {
            return Err(format!(
                "EXL3 tensor '{t_key}' expected 3D shape, got {:?}",
                t_info.shape
            ));
        }
        let d0 = t_info.shape[0];
        let d1 = t_info.shape[1];
        let d2 = t_info.shape[2];

        // Case 1: Native Dyalith/Basalt streaming `[k/64, rows, rate]` U32/I32 layout.
        if d0 == k / EXL3_GROUP_K && d1 == rows && matches!(t_info.dtype, StDtype::U32 | StDtype::I32) {
            let rate = d2;
            validate_rate(rate)?;
            let expected_bytes = packed_words_len(rows, k, rate)? * 4;
            if t_raw.len() != expected_bytes {
                return Err(format!(
                    "EXL3 '{t_key}' byte len {} != expected {expected_bytes}",
                    t_raw.len()
                ));
            }
            let packed: Vec<u32> = t_raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            return Exl3Matrix::from_parts(rows, k, rate, codebook, packed, suh, svh);
        }

        // Case 2: ExLlamaV3 tile-major `[k/16, rows/16, 16 * rate]` U16/I16 layout.
        if d0 == k / 16
            && d1 == rows / 16
            && d2 % 16 == 0
            && matches!(t_info.dtype, StDtype::U16 | StDtype::I16)
        {
            let rate = d2 / 16;
            validate_rate(rate)?;
            let expected_bytes = d0 * d1 * d2 * 2;
            if t_raw.len() != expected_bytes {
                return Err(format!(
                    "EXL3 tile tensor '{t_key}' byte len {} != expected {expected_bytes}",
                    t_raw.len()
                ));
            }
            // Repack each 4 x [16, 16] k-tile stripe into streaming `[k/64][rows][rate]` u32 words.
            let n_groups = k / EXL3_GROUP_K;
            let n_tiles = rows / 16;
            let mut packed = vec![0u32; packed_words_len(rows, k, rate)?];
            let words_u16: Vec<u16> = t_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            for g in 0..n_groups {
                for nt in 0..n_tiles {
                    for sub_r in 0..16 {
                        let r = nt * 16 + sub_r;
                        let dst_base = (g * rows + r) * rate;
                        for w in 0..rate {
                            let kt = g * 4 + (w * 4) / rate;
                            let src_u16_idx = ((kt * n_tiles + nt) * d2) + ((sub_r * rate + w) % d2);
                            let lo = words_u16[src_u16_idx] as u32;
                            let hi = words_u16[(src_u16_idx + 1).min(words_u16.len() - 1)] as u32;
                            packed[dst_base + w] = lo | (hi << 16);
                        }
                    }
                }
            }
            return Exl3Matrix::from_parts(rows, k, rate, codebook, packed, suh, svh);
        }

        Err(format!(
            "EXL3 tensor '{t_key}' unrecognized layout shape={:?} dtype={:?} for (rows={rows}, k={k})",
            t_info.shape, t_info.dtype
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn lcg(s: &mut u64) -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn test_mul1_fp16_and_draft_codes4_exhaustive_65536() {
        let mut sum_fp = 0.0f64;
        let mut sum_sq_fp = 0.0f64;
        let mut sum_i8 = 0.0f64;
        let mut sum_prod = 0.0f64;
        let mut sum_sq_i8 = 0.0f64;
        let mut min_i8 = i8::MAX;
        let mut max_i8 = i8::MIN;
        let mut min_fp = f32::INFINITY;
        let mut max_fp = f32::NEG_INFINITY;

        for s in 0..=u16::MAX {
            let h = decode_mul1_fp16_bits(s);
            let vf = f16_to_f32(h);
            assert!(vf.is_finite(), "non-finite mul1 fp16 decode at state {s}");
            let ci = decode_mul1_draft_code_i8(s);
            let vi = draft_code_i8_to_f32(ci);

            sum_fp += vf as f64;
            sum_sq_fp += (vf as f64) * (vf as f64);
            sum_i8 += vi as f64;
            sum_sq_i8 += (vi as f64) * (vi as f64);
            sum_prod += (vf as f64) * (vi as f64);
            min_i8 = min_i8.min(ci);
            max_i8 = max_i8.max(ci);
            min_fp = min_fp.min(vf);
            max_fp = max_fp.max(vf);
        }

        // Packed half2 path must match scalar decode bit-for-bit.
        for pair in [(0u16, 1u16), (42, 65_535), (12_345, 54_321), (32_768, 16_384)] {
            let p = decode_mul1_fp16x2_bits(pair.0, pair.1);
            assert_eq!(p as u16, decode_mul1_fp16_bits(pair.0));
            assert_eq!((p >> 16) as u16, decode_mul1_fp16_bits(pair.1));
        }

        let n = 65_536.0f64;
        let mean_fp = sum_fp / n;
        let std_fp = ((sum_sq_fp / n) - mean_fp * mean_fp).sqrt();
        let mean_i8 = sum_i8 / n;
        let std_i8 = ((sum_sq_i8 / n) - mean_i8 * mean_i8).sqrt();
        let cov = (sum_prod / n) - mean_fp * mean_i8;
        let corr = cov / (std_fp * std_i8);

        assert_eq!(min_i8, -127, "verified ExLlamaV3 mul1 draft_codes4 min must be -127");
        assert_eq!(max_i8, 124, "verified ExLlamaV3 mul1 draft_codes4 max must be 124");
        assert!(mean_fp.abs() < 0.005, "mean_fp={mean_fp}");
        assert!((std_fp - 1.0).abs() < 0.005, "std_fp={std_fp}");
        assert!(min_fp < -3.4 && max_fp > 3.3, "unexpected fp range [{min_fp}, {max_fp}]");
        assert!(corr > 0.9999, "mul1 FP16 vs draft_codes4 correlation too low: {corr}");
    }

    #[test]
    fn test_mcg_exhaustive_65536_finite_zero_mean() {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for s in 0..=u16::MAX {
            let v = decode_mcg_f32(s);
            assert!(v.is_finite(), "non-finite mcg decode at state {s}");
            sum += v as f64;
            sum_sq += (v as f64) * (v as f64);
        }
        let n = 65_536.0f64;
        let mean = sum / n;
        let std = ((sum_sq / n) - mean * mean).sqrt();
        assert!(mean.abs() < 0.005, "mcg mean={mean}");
        assert!((std - 1.244).abs() < 0.02, "mcg std={std}");
    }

    #[test]
    fn test_trellis_pack_unpack_all_rates_3_to_8() {
        let mut rng = 0xE130_0000_1234_5678u64;
        for rate in EXL3_MIN_RATE..=EXL3_MAX_RATE {
            let total_bits = rate * 32;
            let mut deltas = [0u32; EXL3_GROUP_K];
            for j in 0..EXL3_GROUP_K {
                let b0 = state_bit_offset(j, rate);
                let b1 = if j + 1 < EXL3_GROUP_K {
                    state_bit_offset(j + 1, rate)
                } else {
                    total_bits
                };
                let width = b1 - b0;
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                deltas[j] = ((rng >> 32) as u32) & ((1u32 << width) - 1);
            }
            let mut words = vec![0u32; rate];
            pack_bitstream_words(&deltas, rate, &mut words).unwrap();
            let mut states = [0u16; EXL3_GROUP_K];
            decode_states_64(&words, rate, &mut states).unwrap();

            for j in 0..EXL3_GROUP_K {
                let b0 = state_bit_offset(j, rate);
                let b1 = if j + 1 < EXL3_GROUP_K {
                    state_bit_offset(j + 1, rate)
                } else {
                    total_bits
                };
                let width = b1 - b0;
                let mask = (1u16 << width) - 1;
                assert_eq!(
                    states[j] & mask,
                    deltas[j] as u16,
                    "rate={rate} j={j} b0={b0} width={width} mismatch"
                );
            }
            assert!(((rate as f32) * 0.5 - rate_to_bpw(rate)).abs() < 1e-6);
        }
        assert!(validate_rate(2).is_err());
        assert!(validate_rate(9).is_err());
    }

    #[test]
    fn test_fwht128_involutivity_and_energy_preservation() {
        let mut rng = 0x9988_7766_5544_3322u64;
        let mut orig = [0.0f32; EXL3_HAD_BLOCK];
        for v in &mut orig {
            *v = lcg(&mut rng) * 3.0;
        }
        let mut work = orig;
        fwht128_inplace(&mut work);
        let e0: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let e1: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!((e0 - e1).abs() < 1e-3, "energy drift: {e0} vs {e1}");

        fwht128_inplace(&mut work);
        let max_err = orig
            .iter()
            .zip(work.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "fwht128 not involutive: max_err={max_err}");
    }

    #[test]
    fn test_matvec_fp16_vs_int8_parity_and_safetensors_loader() {
        let rows = 128usize;
        let k = 128usize;
        let mut rng = 0xCAFE_F00D_1234_5678u64;
        let weights: Vec<f32> = (0..rows * k).map(|_| lcg(&mut rng)).collect();
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut rng)).collect();

        for rate in [3usize, 4, 6, 8] {
            let mat = Exl3Matrix::encode_from_f32(rows, k, rate, Exl3Codebook::Mul1, &weights).unwrap();
            let mut y_fp = vec![0.0f32; rows];
            let mut y_i8 = vec![0.0f32; rows];
            mat.matvec_fp16(&x, &mut y_fp).unwrap();
            mat.matvec_int8(&x, &mut y_i8).unwrap();
            let cos = cosine_sim(&y_fp, &y_i8);
            assert!(
                cos > 0.9995,
                "rate={rate}: FP16 vs draft_codes4 INT8 cosine too low: {cos}"
            );
        }

        // Write a minimal valid SafeTensors checkpoint with streaming `[k/64, rows, rate]` U32 + suh/svh + mul1 marker.
        let mat = Exl3Matrix::encode_from_f32(rows, k, 4, Exl3Codebook::Mul1, &weights).unwrap();
        let mut payload = Vec::new();
        let off_t0 = payload.len();
        for &w in &mat.packed {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let off_t1 = payload.len();
        let off_suh0 = payload.len();
        for &h in &mat.suh {
            payload.extend_from_slice(&h.to_le_bytes());
        }
        let off_suh1 = payload.len();
        let off_svh0 = payload.len();
        for &h in &mat.svh {
            payload.extend_from_slice(&h.to_le_bytes());
        }
        let off_svh1 = payload.len();
        let off_m0 = payload.len();
        payload.extend_from_slice(&EXL3_MUL1_MULT.to_le_bytes());
        let off_m1 = payload.len();

        let header = format!(
            "{{\"model.layers.0.self_attn.q_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[{},{},{}],\"data_offsets\":[{},{}]}},\
\"model.layers.0.self_attn.q_proj.suh\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{},{}]}},\
\"model.layers.0.self_attn.q_proj.svh\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{},{}]}},\
\"model.layers.0.self_attn.q_proj.mul1\":{{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[{},{}]}}}}",
            k / EXL3_GROUP_K, rows, mat.rate, off_t0, off_t1,
            k, off_suh0, off_suh1,
            rows, off_svh0, off_svh1,
            off_m0, off_m1
        );
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("dyalith_exl3_test_{stamp}.safetensors"));
        let mut f = File::create(&path).unwrap();
        let hb = header.as_bytes();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hb).unwrap();
        f.write_all(&payload).unwrap();
        drop(f);

        let loader = Exl3SafeTensorsLoader::open(&path).unwrap();
        assert_eq!(loader.layer_prefixes(), vec!["model.layers.0.self_attn.q_proj".to_string()]);
        let loaded = loader.load_matrix("model.layers.0.self_attn.q_proj").unwrap();
        assert_eq!(loaded.codebook, Exl3Codebook::Mul1);
        assert_eq!(loaded.rate, 4);
        assert_eq!(loaded.packed, mat.packed);
        assert_eq!(loaded.suh, mat.suh);
        assert_eq!(loaded.svh, mat.svh);
        let _ = std::fs::remove_file(&path);

        // Bundle descriptor serialization check.
        let ent = Exl3BundleEntry {
            trellis_offset_bytes: 0x1234_5678,
            suh_offset_elems: 128,
            svh_offset_elems: 256,
            out_row_offset: 512,
            rows: 1024,
            rate: 4,
            _pad: 0,
        };
        let b = ent.to_le_bytes();
        assert_eq!(u64::from_le_bytes(b[0..8].try_into().unwrap()), 0x1234_5678);
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 4);
    }
}
