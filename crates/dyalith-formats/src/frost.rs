//! Pure-Rust **FROST** Zero-Selector-Tax Dual-Codebook Quantization Codec.
//!
//! Keeps dense transformer layers in `Q8_0` (`8.500 bpw`) and packs routed MoE experts
//! in `3.75–4.625 bpw` target budgets using dual learned 1D codebooks (`Bank 0` / `Bank 1`).
//!
//! ## Zero-Selector-Tax Sign-Bit Encoding
//! Every block stores a single IEEE-754 `binary16` scale header (`2 bytes`):
//! - Bits `[14:0]` (`0x7FFF`): positive scale magnitude `|scale|` (always `>= 0.0`).
//! - Bit `[15]` (`0x8000`): 1-bit codebook bank selector (`0` = Bank 0, `1` = Bank 1).
//!
//! Encoding the selector in the unused sign bit of a positive block scale costs
//! **0 extra metadata bytes per block**. For 4-bit, 32-element blocks (`F4G32`),
//! this keeps block size identical to symmetric `Q4_0` (`18 bytes / 32 weights = 4.500 bpw`)
//! instead of paying `+0.250 bpw` (1 byte) or `+0.125 bpw` (1 nibble) for bank metadata.
//!
//! ## Supported Block Layouts
//! | Format | Elem/Blk | Code Bits | Block Bytes | Exact bpw | Selector Bytes |
//! |---|---:|---:|---:|---:|---:|
//! | [`FrostFormat::F4G32`] | 32 | 4 | 18 | 4.500 | 0 |
//! | [`FrostFormat::F4G64`] | 64 | 4 | 34 | 4.250 | 0 |
//! | [`FrostFormat::F3G16`] | 16 | 3 | 8 | 4.000 | 0 |
//! | [`FrostFormat::F3G32`] | 32 | 3 | 14 | 3.500 | 0 |
//!
//! Note: Mixed routed-expert projections (for example, `gate/up` in `F3G32` + `down` in `F4G32`
//! = `3.833 bpw`, or uniform `F4G64` = `4.250 bpw`, or uniform `F4G32` = `4.500 bpw`) span the
//! `3.75–4.625 bpw` MoE budget while keeping dense layers in `Q8_0`.
//!
//! ## Primary Scientific / Algorithmic Pioneers
//! - **S. P. Lloyd** (1957 Bell Labs memorandum; published 1982, *IEEE Trans. Inf. Theory* 28(2):129–137)
//!   & **J. Max** (1960, *IRE Trans. Inf. Theory* 6(1):7–12) — optimal 1D scalar quantization
//!   via alternating Voronoi assignment and centroid updates (Lloyd-Max algorithm).
//! - **Y. Linde, A. Buzo, & R. M. Gray** (1980, *IEEE Trans. Commun.* 28(1):84–95) —
//!   generalized vector/codebook quantization and empty-cell splitting (LBG algorithm).
//! - **IEEE Std 754-2008** — `binary16` floating-point representation (explicit sign bit `[15]`,
//!   5-bit exponent `[14:10]`, 10-bit significand `[9:0]`).
//! - **M. A. Kartsev** (1978, NIIVK Moscow) — reconfigurable multi-width vector arithmetic lineage.
//!
//! ## Modern Open-Source Engineering Inspiration / Adaptation
//! - **Alexey Fateev (`@superalesha`, Tundra v0.3.1)** — FROST engineering adaptation packing
//!   dual-codebook bank selection into the IEEE-754 FP16 block-scale sign bit with zero extra
//!   selector bytes, keeping dense layers in `Q8_0` and routed MoE experts in `3.75–4.625 bpw`.
//! - **Georgi Gerganov / `ggml` / `llama.cpp` contributors** — `Q8_0` (`34 B / 32 elems`) and
//!   symmetric `Q4_0` (`18 B / 32 elems`) reference block specifications.
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

/// Elements per canonical `F4G32` / `F3G32` FROST block.
pub const FROST_BLOCK_ELEMS: usize = 32;

/// Exact byte length of one `F4G32` block (`2 B` signed-selector FP16 scale + `16 B` packed 4-bit codes).
pub const FROST_F4G32_BLOCK_BYTES: usize = 18;

/// Exact byte length of one `F4G64` block (`2 B` signed-selector FP16 scale + `32 B` packed 4-bit codes).
pub const FROST_F4G64_BLOCK_BYTES: usize = 34;

/// Exact byte length of one `F3G32` block (`2 B` signed-selector FP16 scale + `12 B` packed 3-bit codes).
pub const FROST_F3G32_BLOCK_BYTES: usize = 14;

/// Exact byte length of one `F3G16` block (`2 B` signed-selector FP16 scale + `6 B` packed 3-bit codes).
pub const FROST_F3G16_BLOCK_BYTES: usize = 8;

/// IEEE-754 `binary16` sign bit mask (repurposed as 1-bit codebook bank selector).
pub const FROST_F16_SIGN_MASK: u16 = 0x8000;

/// IEEE-754 `binary16` magnitude mask (exponent + significand; always yields `scale >= 0.0`).
pub const FROST_F16_MAG_MASK: u16 = 0x7FFF;

/// Largest finite positive IEEE-754 `binary16` bit pattern (`65504.0`).
pub const FROST_F16_MAX_FINITE_BITS: u16 = 0x7BFF;

/// Elements per canonical GGML `Q8_0` block (used for dense layers).
pub const Q8_0_BLOCK_ELEMS: usize = 32;

/// Exact byte length of one GGML `Q8_0` block (`2 B` FP16 scale + `32 B` signed `i8`).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Supported FROST zero-selector-tax block geometries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrostFormat {
    /// 32 weights/block, 4-bit dual-codebook indices (16 centroids/bank), `18 B` (`4.500 bpw`).
    /// Wire-compatible with `gemv_frost_f32_sm70` and `gemv_frost_f32_sm61`.
    F4G32,
    /// 64 weights/block, 4-bit dual-codebook indices (16 centroids/bank), `34 B` (`4.250 bpw`).
    F4G64,
    /// 32 weights/block, 3-bit dual-codebook indices (8 centroids/bank), `14 B` (`3.500 bpw`).
    F3G32,
    /// 16 weights/block, 3-bit dual-codebook indices (8 centroids/bank), `8 B` (`4.000 bpw`).
    F3G16,
}

impl FrostFormat {
    /// Number of scalar weights packed in one block.
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F4G32 | Self::F3G32 => 32,
            Self::F4G64 => 64,
            Self::F3G16 => 16,
        }
    }

    /// Number of codebook index bits per weight (`3` or `4`).
    #[inline]
    pub const fn code_bits(self) -> u8 {
        match self {
            Self::F4G32 | Self::F4G64 => 4,
            Self::F3G32 | Self::F3G16 => 3,
        }
    }

    /// Number of centroids stored in each codebook bank (`8` for 3-bit, `16` for 4-bit).
    #[inline]
    pub const fn num_centroids(self) -> usize {
        1usize << self.code_bits()
    }

    /// Exact packed byte size of one block (including the 2-byte FP16 scale/bank header).
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F4G32 => FROST_F4G32_BLOCK_BYTES,
            Self::F4G64 => FROST_F4G64_BLOCK_BYTES,
            Self::F3G32 => FROST_F3G32_BLOCK_BYTES,
            Self::F3G16 => FROST_F3G16_BLOCK_BYTES,
        }
    }

    /// Extra selector metadata bytes per block (always `0` thanks to FP16 sign-bit packing).
    #[inline]
    pub const fn selector_overhead_bytes(self) -> usize {
        0
    }

    /// Exact amortized bits per weight (`block_bytes * 8 / block_elems`).
    #[inline]
    pub fn bits_per_weight(self) -> f32 {
        (self.block_bytes() * 8) as f32 / self.block_elems() as f32
    }

    /// Exact packed buffer size for `num_elems` weights (must be divisible by `block_elems()`).
    pub fn packed_nbytes(self, num_elems: usize) -> Result<usize, String> {
        let be = self.block_elems();
        if num_elems % be != 0 {
            return Err(format!(
                "FROST {self:?}: num_elems={num_elems} is not divisible by block_elems={be}"
            ));
        }
        Ok((num_elems / be) * self.block_bytes())
    }
}

/// Role classification for mixed-precision FROST MoE quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrostLayerRole {
    /// Attention, embeddings, norms, router, and shared expert layers — stay `Q8_0` (`8.500 bpw`).
    Dense,
    /// Routed sparse MoE expert projections — packed with dual-codebook FROST.
    RoutedExpert,
}

/// Precision policy mapping dense layers to `Q8_0` and routed MoE experts to FROST formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrostLayerPolicy {
    pub dense_keeps_q8_0: bool,
    pub expert_gate_up_format: FrostFormat,
    pub expert_down_format: FrostFormat,
}

impl FrostLayerPolicy {
    /// Uniform `F4G32` (`4.500 bpw`) routed experts, `Q8_0` dense layers.
    pub const fn uniform_f4g32() -> Self {
        Self {
            dense_keeps_q8_0: true,
            expert_gate_up_format: FrostFormat::F4G32,
            expert_down_format: FrostFormat::F4G32,
        }
    }

    /// Uniform `F4G64` (`4.250 bpw`) routed experts, `Q8_0` dense layers.
    pub const fn uniform_f4g64() -> Self {
        Self {
            dense_keeps_q8_0: true,
            expert_gate_up_format: FrostFormat::F4G64,
            expert_down_format: FrostFormat::F4G64,
        }
    }

    /// Balanced mixed MoE budget: `gate`/`up` in `F3G32` (`3.500 bpw`) + `down` in `F4G32` (`4.500 bpw`)
    /// = `3.833 bpw` across equal-sized SwiGLU expert matrices, `Q8_0` dense layers.
    pub const fn mixed_383_bpw() -> Self {
        Self {
            dense_keeps_q8_0: true,
            expert_gate_up_format: FrostFormat::F3G32,
            expert_down_format: FrostFormat::F4G32,
        }
    }

    /// High-quality mixed MoE budget: `gate`/`up` in `F3G16` (`4.000 bpw`) + `down` in `F4G32` (`4.500 bpw`)
    /// = `4.167 bpw` across equal-sized SwiGLU expert matrices, `Q8_0` dense layers.
    pub const fn mixed_417_bpw() -> Self {
        Self {
            dense_keeps_q8_0: true,
            expert_gate_up_format: FrostFormat::F3G16,
            expert_down_format: FrostFormat::F4G32,
        }
    }

    /// Effective amortized bits per weight of routed SwiGLU experts (`gate`, `up`, `down`).
    #[inline]
    pub fn avg_routed_expert_bpw(self) -> f32 {
        (2.0 * self.expert_gate_up_format.bits_per_weight()
            + self.expert_down_format.bits_per_weight())
            / 3.0
    }

    /// Returns `true` when dense layers remain `Q8_0` and routed experts lie in `3.75..=4.625 bpw`.
    #[inline]
    pub fn is_within_frost_budget(self) -> bool {
        let bpw = self.avg_routed_expert_bpw();
        self.dense_keeps_q8_0 && (3.75..=4.625).contains(&bpw)
    }

    /// Returns the `Q8_0` dense bitrate (`8.500 bpw`) for [`FrostLayerRole::Dense`] or expert avg bpw.
    #[inline]
    pub fn bpw_for_role(self, role: FrostLayerRole) -> f32 {
        match role {
            FrostLayerRole::Dense => (Q8_0_BLOCK_BYTES * 8) as f32 / Q8_0_BLOCK_ELEMS as f32,
            FrostLayerRole::RoutedExpert => self.avg_routed_expert_bpw(),
        }
    }
}

/// Dual learned 1D codebooks (`Bank 0` and `Bank 1`) selected via the FP16 scale sign bit.
#[derive(Debug, Clone, PartialEq)]
pub struct FrostCodebookPair {
    pub code_bits: u8,
    pub banks: [Vec<f32>; 2],
}

impl FrostCodebookPair {
    /// Construct and validate a dual codebook pair matching `code_bits` (`3` or `4`).
    pub fn new(code_bits: u8, bank0: Vec<f32>, bank1: Vec<f32>) -> Result<Self, String> {
        if code_bits != 3 && code_bits != 4 {
            return Err(format!("FROST code_bits must be 3 or 4, got {code_bits}"));
        }
        let expected = 1usize << code_bits;
        if bank0.len() != expected || bank1.len() != expected {
            return Err(format!(
                "FROST codebook bank lengths ({}, {}) must both equal {expected}",
                bank0.len(),
                bank1.len()
            ));
        }
        if bank0.iter().chain(bank1.iter()).any(|v| !v.is_finite()) {
            return Err("FROST codebook centroids must all be finite".to_string());
        }
        Ok(Self {
            code_bits,
            banks: [bank0, bank1],
        })
    }

    /// Default normalized dual 4-bit codebooks:
    /// - Bank 0: uniform-Gaussian balanced levels spanning `[-1, 1]`.
    /// - Bank 1: heavy-tailed / outlier-aware levels (dense core + wide ±1.0 tails).
    pub fn default_dual_4bit() -> Self {
        let bank0 = vec![
            -1.000, -0.785, -0.615, -0.470, -0.340, -0.225, -0.125, -0.040,
            0.040, 0.125, 0.225, 0.340, 0.470, 0.615, 0.785, 1.000,
        ];
        let bank1 = vec![
            -1.000, -0.580, -0.330, -0.210, -0.140, -0.090, -0.050, -0.015,
            0.015, 0.050, 0.090, 0.140, 0.210, 0.330, 0.580, 1.000,
        ];
        Self {
            code_bits: 4,
            banks: [bank0, bank1],
        }
    }

    /// Default normalized dual 3-bit codebooks (8 centroids per bank).
    pub fn default_dual_3bit() -> Self {
        let bank0 = vec![-1.000, -0.660, -0.380, -0.125, 0.125, 0.380, 0.660, 1.000];
        let bank1 = vec![-1.000, -0.380, -0.160, -0.045, 0.045, 0.160, 0.380, 1.000];
        Self {
            code_bits: 3,
            banks: [bank0, bank1],
        }
    }

    /// Convert a 4-bit dual codebook pair to the contiguous `[f32; 32]` GPU upload layout
    /// (`[0..16]` = Bank 0, `[16..32]` = Bank 1; 128 bytes total for `LDS` SMEM staging).
    pub fn to_array_f32_32(&self) -> Result<[f32; 32], String> {
        if self.code_bits != 4 || self.banks[0].len() != 16 || self.banks[1].len() != 16 {
            return Err("to_array_f32_32 requires a 4-bit (16-centroid) dual codebook".to_string());
        }
        let mut out = [0.0f32; 32];
        out[..16].copy_from_slice(&self.banks[0]);
        out[16..].copy_from_slice(&self.banks[1]);
        Ok(out)
    }

    /// Reconstruct a 4-bit dual codebook pair from the contiguous `[f32; 32]` GPU layout.
    pub fn from_array_f32_32(data: &[f32; 32]) -> Result<Self, String> {
        Self::new(4, data[..16].to_vec(), data[16..].to_vec())
    }
}

/// Unpacked canonical 32-element `Q8_0` activation/weight block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8Block32 {
    pub scale: f32,
    pub q: [i8; Q8_0_BLOCK_ELEMS],
}

/// Encode positive FP16 block scale magnitude and 1-bit bank selector into a single `u16`.
///
/// Sign bit `[15]` carries `bank & 1` (`0` = Bank 0, `1` = Bank 1). Bits `[14:0]` carry
/// the clamped finite non-negative IEEE-754 `binary16` magnitude `|scale|`.
#[inline]
pub fn encode_scale_and_bank(scale_abs: f32, bank: u8) -> u16 {
    let clamped = if scale_abs.is_finite() {
        scale_abs.abs()
    } else {
        0.0
    };
    let mut mag_bits = f32_to_f16(clamped) & FROST_F16_MAG_MASK;
    if mag_bits > FROST_F16_MAX_FINITE_BITS {
        mag_bits = FROST_F16_MAX_FINITE_BITS;
    }
    mag_bits | (((bank & 1) as u16) << 15)
}

/// Decode a zero-selector-tax FP16 header back into `(positive_scale_f32, bank_0_or_1)`.
#[inline]
pub fn decode_scale_and_bank(header: u16) -> (f32, u8) {
    let bank = ((header >> 15) & 1) as u8;
    let scale = f16_to_f32(header & FROST_F16_MAG_MASK);
    (scale, bank)
}

#[inline]
fn nearest_centroid(val: f32, codebook: &[f32]) -> (u8, f32) {
    let mut best_idx = 0usize;
    let mut best_val = codebook[0];
    let mut best_err = (val - best_val) * (val - best_val);
    for (idx, &c) in codebook.iter().enumerate().skip(1) {
        let d = val - c;
        let err = d * d;
        if err < best_err {
            best_err = err;
            best_idx = idx;
            best_val = c;
        }
    }
    (best_idx as u8, best_val)
}

/// Quantize a single block against one candidate codebook bank, returning `(scale_mag_bits, indices, sse)`.
fn fit_block_to_bank(src: &[f32], codebook: &[f32]) -> (u16, Vec<u8>, f64) {
    let mut absmax = 0.0f32;
    for &x in src {
        if x.is_finite() {
            let a = x.abs();
            if a > absmax {
                absmax = a;
            }
        }
    }
    if absmax == 0.0 {
        return (0, vec![0u8; src.len()], 0.0);
    }

    let cb_max = codebook
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max)
        .max(1e-12);
    let mut s = absmax / cb_max;
    let mut idxs = vec![0u8; src.len()];

    // 2 deterministic least-squares scale refinements (`s = sum(w*c) / sum(c*c)`).
    for _ in 0..2 {
        let inv_s = 1.0 / s.max(1e-30);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (i, &w) in src.iter().enumerate() {
            let w_f = if w.is_finite() { w } else { 0.0 };
            let (idx, c) = nearest_centroid(w_f * inv_s, codebook);
            idxs[i] = idx;
            num += (w_f as f64) * (c as f64);
            den += (c as f64) * (c as f64);
        }
        if den > 1e-24 && num > 0.0 {
            s = (num / den) as f32;
        }
    }

    // Re-assign against the exact FP16-rounded positive scale so packing matches unpacking identically.
    let mag_bits = encode_scale_and_bank(s, 0) & FROST_F16_MAG_MASK;
    let s_q = f16_to_f32(mag_bits);
    if s_q == 0.0 {
        let sse = src
            .iter()
            .map(|&w| {
                let wf = if w.is_finite() { w as f64 } else { 0.0 };
                wf * wf
            })
            .sum();
        return (0, vec![0u8; src.len()], sse);
    }

    let inv_sq = 1.0 / s_q;
    let mut sse = 0.0f64;
    for (i, &w) in src.iter().enumerate() {
        let w_f = if w.is_finite() { w } else { 0.0 };
        let (idx, c) = nearest_centroid(w_f * inv_sq, codebook);
        idxs[i] = idx;
        let recon = (s_q * c) as f64;
        let err = (w_f as f64) - recon;
        sse += err * err;
    }
    (mag_bits, idxs, sse)
}

#[inline]
fn pack_indices(indices: &[u8], code_bits: u8, out: &mut Vec<u8>) {
    match code_bits {
        4 => {
            debug_assert!(indices.len() % 2 == 0);
            for pair in indices.chunks_exact(2) {
                out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
            }
        }
        3 => {
            debug_assert!(indices.len() % 8 == 0);
            // Pack 8 x 3-bit indices into 3 little-endian bytes (24 bits).
            for oct in indices.chunks_exact(8) {
                let mut acc = 0u32;
                for (i, &code) in oct.iter().enumerate() {
                    acc |= ((code & 0x07) as u32) << (i * 3);
                }
                let b = acc.to_le_bytes();
                out.extend_from_slice(&b[..3]);
            }
        }
        _ => unreachable!("validated code_bits is 3 or 4"),
    }
}

#[inline]
fn unpack_indices(code_bytes: &[u8], code_bits: u8, out_len: usize, out: &mut [u8]) {
    match code_bits {
        4 => {
            for (j, &byte) in code_bytes.iter().enumerate() {
                out[2 * j] = byte & 0x0F;
                out[2 * j + 1] = byte >> 4;
            }
        }
        3 => {
            let mut dst = 0usize;
            for tri in code_bytes.chunks_exact(3) {
                let acc = (tri[0] as u32) | ((tri[1] as u32) << 8) | ((tri[2] as u32) << 16);
                for i in 0..8 {
                    if dst < out_len {
                        out[dst] = ((acc >> (i * 3)) & 0x07) as u8;
                        dst += 1;
                    }
                }
            }
        }
        _ => unreachable!("validated code_bits is 3 or 4"),
    }
}

/// Pack a single FROST block into `out` and return the chosen codebook bank (`0` or `1`).
pub fn pack_frost_block(
    src: &[f32],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
    out: &mut Vec<u8>,
) -> Result<u8, String> {
    if codebooks.code_bits != format.code_bits() {
        return Err(format!(
            "FROST codebook code_bits={} does not match format {:?} (needs {})",
            codebooks.code_bits,
            format,
            format.code_bits()
        ));
    }
    if src.len() != format.block_elems() {
        return Err(format!(
            "FROST block length {} does not match {:?} ({})",
            src.len(),
            format,
            format.block_elems()
        ));
    }

    let (mag0, idx0, sse0) = fit_block_to_bank(src, &codebooks.banks[0]);
    let (mag1, idx1, sse1) = fit_block_to_bank(src, &codebooks.banks[1]);

    let (bank, mag_bits, idxs) = if sse1 < sse0 {
        (1u8, mag1, idx1)
    } else {
        (0u8, mag0, idx0)
    };
    let header = mag_bits | ((bank as u16) << 15);
    out.extend_from_slice(&header.to_le_bytes());
    pack_indices(&idxs, format.code_bits(), out);
    Ok(bank)
}

/// Pack a contiguous slice of FP32 weights into FROST blocks (0 extra selector bytes/block).
pub fn pack_frost(
    weights: &[f32],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
) -> Result<Vec<u8>, String> {
    let expected_bytes = format.packed_nbytes(weights.len())?;
    let mut out = Vec::with_capacity(expected_bytes);
    for blk in weights.chunks_exact(format.block_elems()) {
        pack_frost_block(blk, format, codebooks, &mut out)?;
    }
    debug_assert_eq!(out.len(), expected_bytes);
    Ok(out)
}

/// Unpack a single FROST block into `out`, returning the bank index decoded from the FP16 sign bit.
pub fn unpack_frost_block(
    block: &[u8],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
    out: &mut [f32],
) -> Result<u8, String> {
    if codebooks.code_bits != format.code_bits() {
        return Err(format!(
            "FROST codebook code_bits={} does not match format {:?} (needs {})",
            codebooks.code_bits,
            format,
            format.code_bits()
        ));
    }
    if block.len() != format.block_bytes() {
        return Err(format!(
            "FROST block byte length {} does not match {:?} ({})",
            block.len(),
            format,
            format.block_bytes()
        ));
    }
    if out.len() != format.block_elems() {
        return Err(format!(
            "FROST output length {} does not match {:?} ({})",
            out.len(),
            format,
            format.block_elems()
        ));
    }

    let header = u16::from_le_bytes([block[0], block[1]]);
    let (scale, bank) = decode_scale_and_bank(header);
    let cb = &codebooks.banks[bank as usize];
    let mut idxs = [0u8; 64];
    let n = format.block_elems();
    unpack_indices(&block[2..], format.code_bits(), n, &mut idxs[..n]);
    for i in 0..n {
        out[i] = scale * cb[idxs[i] as usize];
    }
    Ok(bank)
}

/// Unpack a packed FROST tensor back into `num_elems` FP32 weights.
pub fn unpack_frost(
    packed: &[u8],
    num_elems: usize,
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
) -> Result<Vec<f32>, String> {
    let expected_bytes = format.packed_nbytes(num_elems)?;
    if packed.len() != expected_bytes {
        return Err(format!(
            "FROST packed len {} does not match expected {expected_bytes} for {num_elems} elems ({format:?})",
            packed.len()
        ));
    }
    let be = format.block_elems();
    let mut out = vec![0.0f32; num_elems];
    for (blk, dst) in packed
        .chunks_exact(format.block_bytes())
        .zip(out.chunks_exact_mut(be))
    {
        unpack_frost_block(blk, format, codebooks, dst)?;
    }
    Ok(out)
}

/// Quantize FP32 values into canonical `Q8_0` 32-element blocks (used for dense layers & dot tests).
pub fn quantize_q8_0_blocks(values: &[f32]) -> Result<Vec<Q8Block32>, String> {
    if values.len() % Q8_0_BLOCK_ELEMS != 0 {
        return Err(format!(
            "Q8_0 len {} is not divisible by {Q8_0_BLOCK_ELEMS}",
            values.len()
        ));
    }
    let mut blocks = Vec::with_capacity(values.len() / Q8_0_BLOCK_ELEMS);
    for chunk in values.chunks_exact(Q8_0_BLOCK_ELEMS) {
        let absmax = chunk
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let d_raw = absmax / 127.0;
        let d_bits = f32_to_f16(d_raw);
        let scale = f16_to_f32(d_bits);
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut q = [0i8; Q8_0_BLOCK_ELEMS];
        for (dst, &v) in q.iter_mut().zip(chunk.iter()) {
            let vf = if v.is_finite() { v } else { 0.0 };
            *dst = (vf * inv).round().clamp(-127.0, 127.0) as i8;
        }
        blocks.push(Q8Block32 { scale, q });
    }
    Ok(blocks)
}

/// Serialize `Q8_0` blocks into GGML binary layout (`34 bytes / 32 weights`).
pub fn pack_q8_0_bytes(blocks: &[Q8Block32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_BYTES);
    for blk in blocks {
        out.extend_from_slice(&f32_to_f16(blk.scale).to_le_bytes());
        for &q in &blk.q {
            out.push(q as u8);
        }
    }
    out
}

/// Deserialize GGML `Q8_0` bytes (`34 bytes / 32 weights`) into [`Q8Block32`] entries.
pub fn unpack_q8_0_bytes(raw: &[u8]) -> Result<Vec<Q8Block32>, String> {
    if raw.len() % Q8_0_BLOCK_BYTES != 0 {
        return Err(format!(
            "Q8_0 byte len {} is not divisible by {Q8_0_BLOCK_BYTES}",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / Q8_0_BLOCK_BYTES);
    for chunk in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
        let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let mut q = [0i8; Q8_0_BLOCK_ELEMS];
        for (dst, &b) in q.iter_mut().zip(&chunk[2..]) {
            *dst = b as i8;
        }
        out.push(Q8Block32 { scale, q });
    }
    Ok(out)
}

/// Exact reference dot product between a packed FROST vector and quantized `Q8_0` activation blocks.
pub fn dot_frost_q8(
    frost_packed: &[u8],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
    q8_blocks: &[Q8Block32],
) -> Result<f32, String> {
    let num_elems = q8_blocks.len() * Q8_0_BLOCK_ELEMS;
    let expected_bytes = format.packed_nbytes(num_elems)?;
    if frost_packed.len() != expected_bytes {
        return Err(format!(
            "dot_frost_q8: frost len {} != expected {expected_bytes} for {num_elems} elems ({format:?})",
            frost_packed.len()
        ));
    }
    if codebooks.code_bits != format.code_bits() {
        return Err(format!(
            "dot_frost_q8: codebook code_bits={} != format {:?} ({})",
            codebooks.code_bits,
            format,
            format.code_bits()
        ));
    }

    let be = format.block_elems();
    let bb = format.block_bytes();
    let mut idxs = [0u8; 64];
    let mut acc = 0.0f64;
    let mut elem_off = 0usize;

    for blk in frost_packed.chunks_exact(bb) {
        let header = u16::from_le_bytes([blk[0], blk[1]]);
        let (w_scale, bank) = decode_scale_and_bank(header);
        let cb = &codebooks.banks[bank as usize];
        unpack_indices(&blk[2..], format.code_bits(), be, &mut idxs[..be]);

        let mut i = 0usize;
        while i < be {
            let g_idx = (elem_off + i) / Q8_0_BLOCK_ELEMS;
            let g_off = (elem_off + i) % Q8_0_BLOCK_ELEMS;
            let take = (Q8_0_BLOCK_ELEMS - g_off).min(be - i);
            let qblk = &q8_blocks[g_idx];
            let mut sub = 0.0f64;
            for j in 0..take {
                sub += (cb[idxs[i + j] as usize] as f64) * (qblk.q[g_off + j] as f64);
            }
            acc += (w_scale as f64) * (qblk.scale as f64) * sub;
            i += take;
        }
        elem_off += be;
    }

    Ok(acc as f32)
}

/// Exact reference dot product between a packed FROST vector and raw GGML `Q8_0` bytes.
pub fn dot_frost_q8_bytes(
    frost_packed: &[u8],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
    q8_0_bytes: &[u8],
) -> Result<f32, String> {
    let q8_blocks = unpack_q8_0_bytes(q8_0_bytes)?;
    dot_frost_q8(frost_packed, format, codebooks, &q8_blocks)
}

/// Exact reference dot product between a packed FROST vector and FP32 activations
/// (matches `gemv_frost_f32_sm70` and `gemv_frost_f32_sm61` mathematically).
pub fn dot_frost_f32(
    frost_packed: &[u8],
    format: FrostFormat,
    codebooks: &FrostCodebookPair,
    x: &[f32],
) -> Result<f32, String> {
    let expected_bytes = format.packed_nbytes(x.len())?;
    if frost_packed.len() != expected_bytes {
        return Err(format!(
            "dot_frost_f32: frost len {} != expected {expected_bytes} for {} elems ({format:?})",
            frost_packed.len(),
            x.len()
        ));
    }
    if codebooks.code_bits != format.code_bits() {
        return Err(format!(
            "dot_frost_f32: codebook code_bits={} != format {:?} ({})",
            codebooks.code_bits,
            format,
            format.code_bits()
        ));
    }

    let be = format.block_elems();
    let mut idxs = [0u8; 64];
    let mut acc = 0.0f64;
    for (blk, x_blk) in frost_packed
        .chunks_exact(format.block_bytes())
        .zip(x.chunks_exact(be))
    {
        let header = u16::from_le_bytes([blk[0], blk[1]]);
        let (w_scale, bank) = decode_scale_and_bank(header);
        let cb = &codebooks.banks[bank as usize];
        unpack_indices(&blk[2..], format.code_bits(), be, &mut idxs[..be]);
        let mut blk_sum = 0.0f64;
        for i in 0..be {
            blk_sum += (cb[idxs[i] as usize] as f64) * (x_blk[i] as f64);
        }
        acc += (w_scale as f64) * blk_sum;
    }
    Ok(acc as f32)
}

/// Deterministic 1D Lloyd-Max / k-means-1D codebook calibrator (zero RNG).
///
/// Uses empirical quantile initialization (`samples[((2*i + 1) * n) / (2*k)]`),
/// Lloyd alternating assignment/update, and LBG max-error empty-cell splitting.
pub fn calibrate_codebook_1d(
    samples: &[f32],
    k: usize,
    max_iters: usize,
) -> Result<Vec<f32>, String> {
    if k == 0 {
        return Err("calibrate_codebook_1d: k must be >= 1".to_string());
    }
    let mut finite: Vec<f32> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return Err("calibrate_codebook_1d: no finite samples provided".to_string());
    }
    finite.sort_by(f32::total_cmp);

    let n = finite.len();
    let mut centroids = Vec::with_capacity(k);
    for i in 0..k {
        let pos = ((2 * i + 1) * n) / (2 * k);
        centroids.push(finite[pos.min(n - 1)]);
    }

    let mut sums = vec![0.0f64; k];
    let mut counts = vec![0usize; k];
    let mut worst_val = finite[0];

    for _ in 0..max_iters.max(1) {
        sums.fill(0.0);
        counts.fill(0);
        let mut worst_err = -1.0f64;

        for &x in &finite {
            let (idx, c) = nearest_centroid(x, &centroids);
            let ci = idx as usize;
            sums[ci] += x as f64;
            counts[ci] += 1;
            let d = (x as f64) - (c as f64);
            let e = d * d;
            if e > worst_err {
                worst_err = e;
                worst_val = x;
            }
        }

        let mut max_shift = 0.0f32;
        for i in 0..k {
            let next = if counts[i] > 0 {
                (sums[i] / counts[i] as f64) as f32
            } else {
                worst_val
            };
            let shift = (next - centroids[i]).abs();
            if shift > max_shift {
                max_shift = shift;
            }
            centroids[i] = next;
        }
        centroids.sort_by(f32::total_cmp);
        if max_shift <= 1e-7 {
            break;
        }
    }

    Ok(centroids)
}

/// Deterministically calibrate dual FROST codebooks (`Bank 0` / `Bank 1`) on representative weights.
///
/// Splits non-zero blocks by their crest factor (`absmax / rms`):
/// - Lower half (compact / Gaussian-like blocks) seeds **Bank 0**.
/// - Upper half (heavy-tailed / outlier-heavy blocks) seeds **Bank 1**.
///
/// Then performs `em_rounds` alternating reassignment + Lloyd-Max refit passes minimizing
/// actual post-FP16-scale reconstruction MSE.
pub fn calibrate_frost_dual_codebooks(
    weights: &[f32],
    format: FrostFormat,
    max_iters: usize,
    em_rounds: usize,
) -> Result<FrostCodebookPair, String> {
    let be = format.block_elems();
    if weights.len() < be * 2 || weights.len() % be != 0 {
        return Err(format!(
            "calibrate_frost_dual_codebooks needs at least 2 full {be}-elem blocks, got {}",
            weights.len()
        ));
    }

    let mut norm_blocks: Vec<(f32, Vec<f32>, &[f32])> = Vec::new();
    for blk in weights.chunks_exact(be) {
        let mut absmax = 0.0f32;
        let mut sum_sq = 0.0f64;
        for &w in blk {
            if w.is_finite() {
                let a = w.abs();
                if a > absmax {
                    absmax = a;
                }
                sum_sq += (w as f64) * (w as f64);
            }
        }
        if absmax == 0.0 {
            continue;
        }
        let rms = (sum_sq / be as f64).sqrt().max(1e-30) as f32;
        let crest = absmax / rms;
        let inv = 1.0 / absmax;
        let u: Vec<f32> = blk
            .iter()
            .map(|&w| if w.is_finite() { w * inv } else { 0.0 })
            .collect();
        norm_blocks.push((crest, u, blk));
    }

    let k = format.num_centroids();
    if norm_blocks.len() < 2 {
        return Ok(match format.code_bits() {
            3 => FrostCodebookPair::default_dual_3bit(),
            _ => FrostCodebookPair::default_dual_4bit(),
        });
    }

    norm_blocks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mid = norm_blocks.len() / 2;
    let mut bank0_samples = Vec::with_capacity(mid * be);
    let mut bank1_samples = Vec::with_capacity((norm_blocks.len() - mid) * be);
    for (_, u, _) in &norm_blocks[..mid] {
        bank0_samples.extend_from_slice(u);
    }
    for (_, u, _) in &norm_blocks[mid..] {
        bank1_samples.extend_from_slice(u);
    }

    let mut bank0 = calibrate_codebook_1d(&bank0_samples, k, max_iters)?;
    let mut bank1 = calibrate_codebook_1d(&bank1_samples, k, max_iters)?;

    // Alternating EM refinement against actual FP16-rounded block scales.
    for _ in 0..em_rounds {
        bank0_samples.clear();
        bank1_samples.clear();
        for (_, u, raw) in &norm_blocks {
            let (mag0, _, sse0) = fit_block_to_bank(raw, &bank0);
            let (mag1, _, sse1) = fit_block_to_bank(raw, &bank1);
            let use_bank1 = sse1 < sse0;
            let mag = if use_bank1 { mag1 } else { mag0 };
            let scale = f16_to_f32(mag);
            let dst = if use_bank1 {
                &mut bank1_samples
            } else {
                &mut bank0_samples
            };
            if scale > 0.0 {
                let inv = 1.0 / scale;
                for &w in *raw {
                    let wf = if w.is_finite() { w } else { 0.0 };
                    dst.push((wf * inv).clamp(-1.5, 1.5));
                }
            } else {
                dst.extend_from_slice(u);
            }
        }
        if bank0_samples.len() >= k {
            bank0 = calibrate_codebook_1d(&bank0_samples, k, max_iters)?;
        }
        if bank1_samples.len() >= k {
            bank1 = calibrate_codebook_1d(&bank1_samples, k, max_iters)?;
        }
    }

    FrostCodebookPair::new(format.code_bits(), bank0, bank1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64 PRNG (zero external crates).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32_01(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
        }
        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_f32_01().max(1e-6);
            let u2 = self.next_f32_01();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    /// Reference symmetric linear `Q4_0` (`18 B / 32 weights = 4.500 bpw`, codes `-8..=7`).
    fn roundtrip_sym_q4_0(weights: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(weights.len());
        for blk in weights.chunks_exact(32) {
            let absmax = blk.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let d = f16_to_f32(f32_to_f16(absmax / 7.0));
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            for &w in blk {
                let q = (w * inv).round().clamp(-8.0, 7.0);
                out.push(q * d);
            }
        }
        out
    }

    fn mse_and_sqnr(orig: &[f32], recon: &[f32]) -> (f64, f64) {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&a, &b) in orig.iter().zip(recon.iter()) {
            sig += (a as f64) * (a as f64);
            let d = (a as f64) - (b as f64);
            err += d * d;
        }
        let mse = err / orig.len() as f64;
        let sqnr_db = if err > 0.0 {
            10.0 * (sig / err).log10()
        } else {
            f64::INFINITY
        };
        (mse, sqnr_db)
    }

    fn synthetic_heavy_tailed_moe_weights(num_blocks: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        let mut w = Vec::with_capacity(num_blocks * 32);
        for b in 0..num_blocks {
            if b % 2 == 0 {
                // Compact Gaussian-like block.
                let s = 0.04 + 0.02 * rng.next_f32_01();
                for _ in 0..32 {
                    w.push(rng.next_normal() * s);
                }
            } else {
                // Heavy-tailed / outlier-heavy MoE routed-expert block (Laplace core + sparse spikes).
                let s = 0.025 + 0.015 * rng.next_f32_01();
                let outlier_pos = (rng.next_u64() as usize) % 32;
                let outlier_sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                for i in 0..32 {
                    if i == outlier_pos {
                        w.push(outlier_sign * s * (12.0 + 6.0 * rng.next_f32_01()));
                    } else {
                        let u = (rng.next_f32_01() - 0.5).clamp(-0.4999, 0.4999);
                        let lap = -u.signum() * (1.0 - 2.0 * u.abs()).ln();
                        w.push(lap * s * 0.65);
                    }
                }
            }
        }
        w
    }

    #[test]
    fn test_zero_selector_tax_sign_bit_roundtrip() {
        let cases = [0.0f32, 1e-5, 0.0039, 0.125, 1.0, 42.5, 65504.0, 1e9, f32::NAN];
        for &raw in &cases {
            for bank in [0u8, 1u8] {
                let hdr = encode_scale_and_bank(raw, bank);
                let (dec_s, dec_b) = decode_scale_and_bank(hdr);
                assert_eq!(dec_b, bank, "bank selector lost for raw={raw}");
                assert!(dec_s >= 0.0 && dec_s.is_finite(), "scale must be finite >= 0: {dec_s}");
                assert_eq!((hdr >> 15) as u8, bank);
            }
        }
        // Negative inputs only preserve magnitude; bank comes exclusively from the bank argument.
        let hdr_b0 = encode_scale_and_bank(-2.5, 0);
        let (s0, b0) = decode_scale_and_bank(hdr_b0);
        assert_eq!((s0, b0), (2.5, 0));
        let hdr_b1 = encode_scale_and_bank(-2.5, 1);
        let (s1, b1) = decode_scale_and_bank(hdr_b1);
        assert_eq!((s1, b1), (2.5, 1));
    }

    #[test]
    fn test_frost_format_metadata_and_layer_policy_budgets() {
        assert_eq!(FrostFormat::F4G32.block_bytes(), 18);
        assert_eq!(FrostFormat::F4G32.selector_overhead_bytes(), 0);
        assert!((FrostFormat::F4G32.bits_per_weight() - 4.500).abs() < 1e-6);

        assert_eq!(FrostFormat::F4G64.block_bytes(), 34);
        assert_eq!(FrostFormat::F4G64.selector_overhead_bytes(), 0);
        assert!((FrostFormat::F4G64.bits_per_weight() - 4.250).abs() < 1e-6);

        assert_eq!(FrostFormat::F3G16.block_bytes(), 8);
        assert_eq!(FrostFormat::F3G16.selector_overhead_bytes(), 0);
        assert!((FrostFormat::F3G16.bits_per_weight() - 4.000).abs() < 1e-6);

        assert_eq!(FrostFormat::F3G32.block_bytes(), 14);
        assert_eq!(FrostFormat::F3G32.selector_overhead_bytes(), 0);
        assert!((FrostFormat::F3G32.bits_per_weight() - 3.500).abs() < 1e-6);

        for policy in [
            FrostLayerPolicy::uniform_f4g32(),
            FrostLayerPolicy::uniform_f4g64(),
            FrostLayerPolicy::mixed_383_bpw(),
            FrostLayerPolicy::mixed_417_bpw(),
        ] {
            assert!(policy.is_within_frost_budget(), "policy out of 3.75..=4.625 bpw: {policy:?}");
            assert!((policy.bpw_for_role(FrostLayerRole::Dense) - 8.500).abs() < 1e-6);
        }
    }

    #[test]
    fn test_pack_unpack_all_formats_and_zero_overhead() {
        let weights = synthetic_heavy_tailed_moe_weights(16, 0xF057_C0DE);
        let cb4 = FrostCodebookPair::default_dual_4bit();
        let cb3 = FrostCodebookPair::default_dual_3bit();

        for (fmt, cb) in [
            (FrostFormat::F4G32, &cb4),
            (FrostFormat::F4G64, &cb4),
            (FrostFormat::F3G32, &cb3),
            (FrostFormat::F3G16, &cb3),
        ] {
            let packed = pack_frost(&weights, fmt, cb).unwrap();
            assert_eq!(packed.len(), (weights.len() / fmt.block_elems()) * fmt.block_bytes());
            let unpacked = unpack_frost(&packed, weights.len(), fmt, cb).unwrap();
            assert_eq!(unpacked.len(), weights.len());
            // Packing a second time must be bit-identical (deterministic).
            let packed2 = pack_frost(&weights, fmt, cb).unwrap();
            assert_eq!(packed, packed2);
            // At least confirm finite, non-trivial reconstruction.
            assert!(unpacked.iter().all(|v| v.is_finite()));
            let (_, sqnr) = mse_and_sqnr(&weights, &unpacked);
            assert!(sqnr > 12.0, "unexpectedly poor SQNR={sqnr:.2} dB for {fmt:?}");
        }

        // Verify 32-float GPU upload layout round-trip.
        let flat = cb4.to_array_f32_32().unwrap();
        let cb4_rt = FrostCodebookPair::from_array_f32_32(&flat).unwrap();
        assert_eq!(cb4_rt, cb4);
    }

    #[test]
    fn test_dot_frost_q8_matches_unpacked_reference() {
        let w = synthetic_heavy_tailed_moe_weights(32, 0x1234_5678);
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
        let x: Vec<f32> = (0..w.len()).map(|_| rng.next_normal() * 0.25).collect();
        let q8 = quantize_q8_0_blocks(&x).unwrap();
        let q8_raw = pack_q8_0_bytes(&q8);
        let x_q8_deq: Vec<f32> = q8
            .iter()
            .flat_map(|b| b.q.iter().map(move |&q| b.scale * (q as f32)))
            .collect();

        let cb4 = FrostCodebookPair::default_dual_4bit();
        let cb3 = FrostCodebookPair::default_dual_3bit();
        for (fmt, cb) in [
            (FrostFormat::F4G32, &cb4),
            (FrostFormat::F4G64, &cb4),
            (FrostFormat::F3G32, &cb3),
            (FrostFormat::F3G16, &cb3),
        ] {
            let packed = pack_frost(&w, fmt, cb).unwrap();
            let w_rec = unpack_frost(&packed, w.len(), fmt, cb).unwrap();
            let ref_q8_dot: f32 = w_rec
                .iter()
                .zip(x_q8_deq.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum::<f64>() as f32;
            let got_q8 = dot_frost_q8(&packed, fmt, cb, &q8).unwrap();
            let got_q8_bytes = dot_frost_q8_bytes(&packed, fmt, cb, &q8_raw).unwrap();
            assert!(
                (got_q8 - ref_q8_dot).abs() < 1e-4,
                "{fmt:?} dot_frost_q8 mismatch: got={got_q8} ref={ref_q8_dot}"
            );
            assert_eq!(got_q8.to_bits(), got_q8_bytes.to_bits());

            let ref_f32_dot: f32 = w_rec
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum::<f64>() as f32;
            let got_f32 = dot_frost_f32(&packed, fmt, cb, &x).unwrap();
            assert!(
                (got_f32 - ref_f32_dot).abs() < 1e-4,
                "{fmt:?} dot_frost_f32 mismatch: got={got_f32} ref={ref_f32_dot}"
            );
        }
    }

    #[test]
    fn test_frost_dual_codebook_beats_symmetric_q4_on_heavy_tailed_moe_weights() {
        let train = synthetic_heavy_tailed_moe_weights(256, 0xAAAA_5555);
        let test = synthetic_heavy_tailed_moe_weights(256, 0x9999_6666);

        let cb_a = calibrate_frost_dual_codebooks(&train, FrostFormat::F4G32, 24, 3).unwrap();
        let cb_b = calibrate_frost_dual_codebooks(&train, FrostFormat::F4G32, 24, 3).unwrap();
        assert_eq!(cb_a, cb_b, "Lloyd-Max calibration must be 100% deterministic");

        // Verify both banks are actually utilized on the held-out heavy-tailed MoE tensor!
        let packed = pack_frost(&test, FrostFormat::F4G32, &cb_a).unwrap();
        let mut bank_counts = [0usize; 2];
        for blk in packed.chunks_exact(FROST_F4G32_BLOCK_BYTES) {
            let hdr = u16::from_le_bytes([blk[0], blk[1]]);
            let (_, bank) = decode_scale_and_bank(hdr);
            bank_counts[bank as usize] += 1;
        }
        assert!(
            bank_counts[0] > 20 && bank_counts[1] > 20,
            "expected both Bank 0 and Bank 1 active, got {bank_counts:?}"
        );

        let frost_rec = unpack_frost(&packed, test.len(), FrostFormat::F4G32, &cb_a).unwrap();
        let sym_q4_rec = roundtrip_sym_q4_0(&test);
        let (frost_mse, frost_sqnr) = mse_and_sqnr(&test, &frost_rec);
        let (q4_mse, q4_sqnr) = mse_and_sqnr(&test, &sym_q4_rec);

        assert!(
            frost_mse < q4_mse * 0.70,
            "FROST (4.500 bpw, 0 selector B) must beat symmetric Q4_0 (4.500 bpw) substantially: \
             frost_mse={frost_mse:.6e} ({frost_sqnr:.2} dB) vs q4_mse={q4_mse:.6e} ({q4_sqnr:.2} dB)"
        );
        assert!(frost_sqnr > q4_sqnr + 1.5);
    }

    #[test]
    fn test_frost_rejects_misaligned_and_mismatched_inputs() {
        let cb4 = FrostCodebookPair::default_dual_4bit();
        let cb3 = FrostCodebookPair::default_dual_3bit();
        assert!(pack_frost(&[0.0; 31], FrostFormat::F4G32, &cb4).is_err());
        assert!(pack_frost(&[0.0; 32], FrostFormat::F4G32, &cb3).is_err());
        assert!(FrostCodebookPair::new(4, vec![0.0; 15], vec![0.0; 16]).is_err());
        assert!(FrostCodebookPair::new(5, vec![0.0; 32], vec![0.0; 32]).is_err());
        assert!(calibrate_codebook_1d(&[], 16, 10).is_err());
        assert!(calibrate_codebook_1d(&[f32::NAN], 16, 10).is_err());
    }
}
