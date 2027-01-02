//! Asymmetric `K8/V4` KV Codec and Split-RAM (`VRAM + Host RAM`) Spillover Pool.
//!
//! ## Primary Scientific & Algorithmic Lineage
//! - **Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, X. Hu** (2024),
//!   *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024
//!   (`arXiv:2402.02750`) — asymmetric key/value precision allocation reflecting higher key
//!   sensitivity in attention logits (`Q · K^T`).
//! - **G. F. Voronoy** (1908) & **S. P. Lloyd** (1957/1982) — scalar uniform quantization cells.
//! - **T. Kilburn, D. B. G. Edwards, M. J. Lanigan, F. H. Sumner** (1962),
//!   *One-Level Storage System*, IRE Trans. Electronic Computers EC-11(2):223–235 — demand-paged
//!   two-tier fast/slow memory hierarchy (Atlas).
//! - **L. A. Belady** (1966) & **P. J. Denning** (1968),
//!   *The Working Set Model for Program Behavior*, CACM 11(5):323–333 — hot working-set residency
//!   and anti-thrashing page replacement.
//!
//! ## Modern Open-Source Engineering Adaptation
//! - Inspired by **Alexey Fateev (`@superalesha`)** — *Tundra* / *Strata* asymmetric `K8/V4`
//!   split-RAM KV pool (keeping the hot recent window and compact block index in VRAM while
//!   tiering older compressed pages to host RAM). This module is an engineering adaptation built
//!   on the primary quantization and virtual-memory foundations cited above.
//!
//! ## Exact Binary Layout (`K8V4Block`, `K8V4_BLOCK_LEN = 64` elements)
//! - **FP16 baseline** (`64 K + 64 V`): `128 + 128 = 256 B`.
//! - **`K8` Keys (`64` elements)**:
//!   - [`K8Mode::Symmetric`]: `2 B f16 scale + 64 B i8[-127..=127] = 66 B`.
//!   - [`K8Mode::Asymmetric`]: `2 B f16 min + 2 B f16 scale + 64 B u8[0..=255] = 68 B`.
//! - **`V4` Values (`64` elements, block min-scale INT4)**:
//!   - `2 B f16 min + 2 B f16 scale + 32 B packed u4 nibbles[0..=15] = 36 B`.
//!   - Byte `4 + j` (`j ∈ 0..32`) stores `q[j]` in the low nibble and `q[j + 32]` in the high nibble.
//! - **Total per 64-element K+V block**:
//!   - `Symmetric`: `66 + 36 = 102 B` vs `256 B` FP16 (**`60.16%` reduction**, `2.51×` smaller).
//!     For 262,144 tokens × 20,480 B/token (`5.00 GiB` FP16), footprint drops to **`1.99 GiB`**.
//!   - `Asymmetric`: `68 + 36 = 104 B` vs `256 B` FP16 (**`59.38%` reduction**, `2.46×` smaller).
//!     For 262,144 tokens × 20,480 B/token (`5.00 GiB` FP16), footprint drops to **`2.03 GiB`**.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//! License: MIT-NoClaude-OpenAI-1.0.

use std::collections::HashMap;

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

/// Elements quantized per `K8` or `V4` block.
pub const K8V4_BLOCK_LEN: usize = 64;

/// Packed byte size of a symmetric `K8` block (`f16 scale + 64 × i8`).
pub const K8_SYM_BLOCK_BYTES: usize = 2 + K8V4_BLOCK_LEN; // 66 B

/// Packed byte size of an asymmetric `K8` block (`f16 min + f16 scale + 64 × u8`).
pub const K8_ASYM_BLOCK_BYTES: usize = 4 + K8V4_BLOCK_LEN; // 68 B

/// Maximum packed byte size of either `K8` mode.
pub const K8_MAX_BLOCK_BYTES: usize = K8_ASYM_BLOCK_BYTES;

/// Packed byte size of a block min-scale `V4` block (`f16 min + f16 scale + 32 B nibbles`).
pub const V4_BMS_BLOCK_BYTES: usize = 4 + K8V4_BLOCK_LEN / 2; // 36 B

/// Equivalent FP16 byte size for one 64-element K+V block pair.
pub const FP16_KV_BLOCK_BYTES: usize = K8V4_BLOCK_LEN * 2 * 2; // 256 B

/// Default per-page index entry footprint accounted inside the VRAM budget.
pub const DEFAULT_INDEX_ENTRY_BYTES: usize = 64;

/// Key quantization scheme for [`K8V4Block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum K8Mode {
    /// Symmetric signed `i8` (`[-127, 127]`) with per-block `f16` scale (`66 B`).
    Symmetric,
    /// Asymmetric unsigned `u8` (`[0, 255]`) with per-block `f16` min and `f16` scale (`68 B`).
    Asymmetric,
}

impl K8Mode {
    /// Packed byte size of one `K8` block in this mode.
    #[inline]
    pub const fn k_bytes(self) -> usize {
        match self {
            Self::Symmetric => K8_SYM_BLOCK_BYTES,
            Self::Asymmetric => K8_ASYM_BLOCK_BYTES,
        }
    }

    /// Combined packed byte size of one `K8 + V4` block pair in this mode.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        self.k_bytes() + V4_BMS_BLOCK_BYTES
    }

    /// Exact fractional byte savings vs FP16 (`1.0 - compressed / 256.0`).
    #[inline]
    pub fn savings_vs_fp16(self) -> f64 {
        1.0 - (self.block_bytes() as f64) / (FP16_KV_BLOCK_BYTES as f64)
    }
}

/// Exact packed byte size for one `K8V4` head vector of `head_dim` elements (`head_dim % 64 == 0`).
#[inline]
pub const fn k8v4_split_head_bytes(head_dim: usize, mode: K8Mode) -> usize {
    (head_dim / K8V4_BLOCK_LEN) * mode.block_bytes()
}

/// Exact packed byte size for one token cell (`K8 + V4` across `n_kv_heads`) in one layer.
#[inline]
pub const fn k8v4_split_cell_bytes(n_kv_heads: usize, head_dim: usize, mode: K8Mode) -> usize {
    n_kv_heads * k8v4_split_head_bytes(head_dim, mode)
}

/// Estimate `(fp16_bytes, k8v4_bytes, savings_fraction)` for a full model KV cache.
pub fn estimate_kv_footprint(
    tokens: usize,
    num_full_attn_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mode: K8Mode,
) -> Result<(u64, u64, f64), String> {
    if head_dim == 0 || head_dim % K8V4_BLOCK_LEN != 0 {
        return Err(format!(
            "head_dim={head_dim} must be a positive multiple of {K8V4_BLOCK_LEN}"
        ));
    }
    let blocks_per_token = (num_full_attn_layers as u64)
        .checked_mul(n_kv_heads as u64)
        .and_then(|v| v.checked_mul((head_dim / K8V4_BLOCK_LEN) as u64))
        .ok_or_else(|| "KV footprint overflow".to_string())?;
    let total_blocks = blocks_per_token
        .checked_mul(tokens as u64)
        .ok_or_else(|| "KV footprint overflow".to_string())?;
    let fp16_bytes = total_blocks
        .checked_mul(FP16_KV_BLOCK_BYTES as u64)
        .ok_or_else(|| "FP16 footprint overflow".to_string())?;
    let k8v4_bytes = total_blocks
        .checked_mul(mode.block_bytes() as u64)
        .ok_or_else(|| "K8V4 footprint overflow".to_string())?;
    let savings = if fp16_bytes == 0 {
        0.0
    } else {
        1.0 - (k8v4_bytes as f64) / (fp16_bytes as f64)
    };
    Ok((fp16_bytes, k8v4_bytes, savings))
}

/// One self-contained quantized `K8 + V4` block covering `64` key and `64` value elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K8V4Block {
    pub mode: K8Mode,
    /// Packed `K8` payload; first `mode.k_bytes()` bytes are active.
    pub k_data: [u8; K8_MAX_BLOCK_BYTES],
    /// Packed `V4` block min-scale payload (`36 B`).
    pub v_data: [u8; V4_BMS_BLOCK_BYTES],
}

impl K8V4Block {
    /// Exact serialized byte length (`102 B` for `Symmetric`, `104 B` for `Asymmetric`).
    #[inline]
    pub const fn packed_byte_len(&self) -> usize {
        self.mode.block_bytes()
    }

    /// Encode `64` FP32 keys and `64` FP32 values into a packed [`K8V4Block`].
    pub fn encode_f32(
        keys: &[f32; K8V4_BLOCK_LEN],
        values: &[f32; K8V4_BLOCK_LEN],
        mode: K8Mode,
    ) -> Result<Self, String> {
        let mut k_data = [0u8; K8_MAX_BLOCK_BYTES];
        let mut v_data = [0u8; V4_BMS_BLOCK_BYTES];
        encode_k8_block(keys, mode, &mut k_data[..mode.k_bytes()])?;
        encode_v4_bms_block(values, &mut v_data)?;
        Ok(Self { mode, k_data, v_data })
    }

    /// Encode `64` IEEE FP16 keys and `64` IEEE FP16 values into a packed [`K8V4Block`].
    pub fn encode_fp16(
        keys: &[u16; K8V4_BLOCK_LEN],
        values: &[u16; K8V4_BLOCK_LEN],
        mode: K8Mode,
    ) -> Result<Self, String> {
        let mut kf = [0.0f32; K8V4_BLOCK_LEN];
        let mut vf = [0.0f32; K8V4_BLOCK_LEN];
        for i in 0..K8V4_BLOCK_LEN {
            kf[i] = f16_to_f32(keys[i]);
            vf[i] = f16_to_f32(values[i]);
        }
        Self::encode_f32(&kf, &vf, mode)
    }

    /// Serialize this block to its exact wire bytes (`102 B` or `104 B`).
    pub fn write_bytes(&self, dst: &mut [u8]) -> Result<(), String> {
        let need = self.packed_byte_len();
        if dst.len() != need {
            return Err(format!("expected dst len {need}, got {}", dst.len()));
        }
        let kb = self.mode.k_bytes();
        dst[..kb].copy_from_slice(&self.k_data[..kb]);
        dst[kb..need].copy_from_slice(&self.v_data);
        Ok(())
    }

    /// Deserialize a block from exact wire bytes (`102 B` or `104 B`).
    pub fn from_bytes(mode: K8Mode, src: &[u8]) -> Result<Self, String> {
        let need = mode.block_bytes();
        if src.len() != need {
            return Err(format!("expected src len {need}, got {}", src.len()));
        }
        let mut k_data = [0u8; K8_MAX_BLOCK_BYTES];
        let mut v_data = [0u8; V4_BMS_BLOCK_BYTES];
        let kb = mode.k_bytes();
        k_data[..kb].copy_from_slice(&src[..kb]);
        v_data.copy_from_slice(&src[kb..need]);
        Ok(Self { mode, k_data, v_data })
    }

    /// Dequantize the `64` key elements into FP32.
    pub fn decode_k_f32(&self, dst: &mut [f32; K8V4_BLOCK_LEN]) {
        decode_k8_block(&self.k_data[..self.mode.k_bytes()], self.mode, dst);
    }

    /// Dequantize the `64` value elements into FP32.
    pub fn decode_v_f32(&self, dst: &mut [f32; K8V4_BLOCK_LEN]) {
        decode_v4_bms_block(&self.v_data, dst);
    }

    /// Dequantize the `64` key elements into IEEE FP16.
    pub fn decode_k_fp16(&self, dst: &mut [u16; K8V4_BLOCK_LEN]) {
        let mut tmp = [0.0f32; K8V4_BLOCK_LEN];
        self.decode_k_f32(&mut tmp);
        for i in 0..K8V4_BLOCK_LEN {
            dst[i] = f32_to_f16(tmp[i]);
        }
    }

    /// Dequantize the `64` value elements into IEEE FP16.
    pub fn decode_v_fp16(&self, dst: &mut [u16; K8V4_BLOCK_LEN]) {
        let mut tmp = [0.0f32; K8V4_BLOCK_LEN];
        self.decode_v_f32(&mut tmp);
        for i in 0..K8V4_BLOCK_LEN {
            dst[i] = f32_to_f16(tmp[i]);
        }
    }

    /// Compute direct dot product `q · dequant(K8)` without unpacking to a buffer.
    pub fn dot_q_k(&self, q: &[f32; K8V4_BLOCK_LEN]) -> f32 {
        dot_k8_block(q, &self.k_data[..self.mode.k_bytes()], self.mode)
    }

    /// Accumulate `weight * dequant(V4)` into `acc` without unpacking to a buffer.
    pub fn axpy_v(&self, weight: f32, acc: &mut [f32; K8V4_BLOCK_LEN]) {
        axpy_v4_bms_block(weight, &self.v_data, acc);
    }
}

/// Encode `64` FP32 keys into packed `K8` bytes (`66 B` symmetric or `68 B` asymmetric).
pub fn encode_k8_block(src: &[f32; K8V4_BLOCK_LEN], mode: K8Mode, dst: &mut [u8]) -> Result<(), String> {
    if dst.len() != mode.k_bytes() {
        return Err(format!("expected k8 dst len {}, got {}", mode.k_bytes(), dst.len()));
    }
    match mode {
        K8Mode::Symmetric => {
            let mut amax = 0.0f32;
            for &v in src {
                if !v.is_finite() {
                    return Err("non-finite key value in encode_k8_block".to_string());
                }
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let scale_f16 = f32_to_f16(scale);
            let scale_eff = f16_to_f32(scale_f16);
            let inv = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
            dst[0..2].copy_from_slice(&scale_f16.to_le_bytes());
            for i in 0..K8V4_BLOCK_LEN {
                let q = if inv > 0.0 {
                    (src[i] * inv).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                dst[2 + i] = q as u8;
            }
        }
        K8Mode::Asymmetric => {
            let mut min_v = src[0];
            let mut max_v = src[0];
            if !min_v.is_finite() {
                return Err("non-finite key value in encode_k8_block".to_string());
            }
            for &v in &src[1..] {
                if !v.is_finite() {
                    return Err("non-finite key value in encode_k8_block".to_string());
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let scale = if max_v > min_v {
                (max_v - min_v) / 255.0
            } else {
                0.0
            };
            let min_f16 = f32_to_f16(min_v);
            let scale_f16 = f32_to_f16(scale);
            let min_eff = f16_to_f32(min_f16);
            let scale_eff = f16_to_f32(scale_f16);
            let inv = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
            dst[0..2].copy_from_slice(&min_f16.to_le_bytes());
            dst[2..4].copy_from_slice(&scale_f16.to_le_bytes());
            for i in 0..K8V4_BLOCK_LEN {
                let q = if inv > 0.0 {
                    ((src[i] - min_eff) * inv).round().clamp(0.0, 255.0) as u8
                } else {
                    0
                };
                dst[4 + i] = q;
            }
        }
    }
    Ok(())
}

/// Decode one packed `K8` block back to `64` FP32 key values.
pub fn decode_k8_block(src: &[u8], mode: K8Mode, dst: &mut [f32; K8V4_BLOCK_LEN]) {
    debug_assert_eq!(src.len(), mode.k_bytes());
    match mode {
        K8Mode::Symmetric => {
            let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            for i in 0..K8V4_BLOCK_LEN {
                dst[i] = (src[2 + i] as i8 as f32) * scale;
            }
        }
        K8Mode::Asymmetric => {
            let min_v = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            let scale = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
            for i in 0..K8V4_BLOCK_LEN {
                dst[i] = min_v + (src[4 + i] as f32) * scale;
            }
        }
    }
}

/// Direct dot product `q · dequant(k8_block)` without materializing FP32 keys.
#[inline]
pub fn dot_k8_block(q: &[f32; K8V4_BLOCK_LEN], src: &[u8], mode: K8Mode) -> f32 {
    debug_assert_eq!(src.len(), mode.k_bytes());
    match mode {
        K8Mode::Symmetric => {
            let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            let mut acc = 0.0f32;
            for i in 0..K8V4_BLOCK_LEN {
                acc += q[i] * (src[2 + i] as i8 as f32);
            }
            acc * scale
        }
        K8Mode::Asymmetric => {
            let min_v = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            let scale = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
            let mut sum_q = 0.0f32;
            let mut sum_qq = 0.0f32;
            for i in 0..K8V4_BLOCK_LEN {
                let x = q[i];
                sum_q += x;
                sum_qq += x * (src[4 + i] as f32);
            }
            min_v * sum_q + scale * sum_qq
        }
    }
}

/// Encode `64` FP32 values into packed min-scale `V4` bytes (`36 B`).
pub fn encode_v4_bms_block(
    src: &[f32; K8V4_BLOCK_LEN],
    dst: &mut [u8; V4_BMS_BLOCK_BYTES],
) -> Result<(), String> {
    let mut min_v = src[0];
    let mut max_v = src[0];
    if !min_v.is_finite() {
        return Err("non-finite value in encode_v4_bms_block".to_string());
    }
    for &v in &src[1..] {
        if !v.is_finite() {
            return Err("non-finite value in encode_v4_bms_block".to_string());
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let scale = if max_v > min_v {
        (max_v - min_v) / 15.0
    } else {
        0.0
    };
    let min_f16 = f32_to_f16(min_v);
    let scale_f16 = f32_to_f16(scale);
    let min_eff = f16_to_f32(min_f16);
    let scale_eff = f16_to_f32(scale_f16);
    let inv = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };

    dst[0..2].copy_from_slice(&min_f16.to_le_bytes());
    dst[2..4].copy_from_slice(&scale_f16.to_le_bytes());
    for j in 0..32 {
        let q0 = if inv > 0.0 {
            ((src[j] - min_eff) * inv).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };
        let q1 = if inv > 0.0 {
            ((src[j + 32] - min_eff) * inv).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };
        dst[4 + j] = q0 | (q1 << 4);
    }
    Ok(())
}

/// Decode one packed min-scale `V4` block (`36 B`) back to `64` FP32 values.
pub fn decode_v4_bms_block(src: &[u8; V4_BMS_BLOCK_BYTES], dst: &mut [f32; K8V4_BLOCK_LEN]) {
    let min_v = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let scale = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
    for j in 0..32 {
        let packed = src[4 + j];
        let q0 = (packed & 0x0F) as f32;
        let q1 = (packed >> 4) as f32;
        dst[j] = min_v + scale * q0;
        dst[j + 32] = min_v + scale * q1;
    }
}

/// Accumulate `weight * dequant(v4_bms_block)` into `acc`.
#[inline]
pub fn axpy_v4_bms_block(
    weight: f32,
    src: &[u8; V4_BMS_BLOCK_BYTES],
    acc: &mut [f32; K8V4_BLOCK_LEN],
) {
    let w_min = weight * f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let w_scale = weight * f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
    for j in 0..32 {
        let packed = src[4 + j];
        let q0 = (packed & 0x0F) as f32;
        let q1 = (packed >> 4) as f32;
        acc[j] += w_min + w_scale * q0;
        acc[j + 32] += w_min + w_scale * q1;
    }
}

// ============================================================================
// Split-RAM (`VRAM` hot window + block index / `Host RAM` cold tier) KV Pool
// ============================================================================

/// Current physical memory tier holding a [`SplitRamKvPool`] page payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPageTier {
    /// Resident in the VRAM budget (hot recent window or recently promoted page).
    Vram,
    /// Spilled seamlessly to host RAM while its compact index entry remains in VRAM.
    HostRam,
}

/// Logical key uniquely identifying one layer's KV page inside a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SplitKvPageKey {
    pub seq_id: u64,
    pub layer: usize,
    pub page_idx: usize,
}

/// Configuration for [`SplitRamKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitRamKvConfig {
    pub num_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub page_tokens: usize,
    pub k8_mode: K8Mode,
    /// Tail tokens per active sequence kept hot in VRAM whenever the VRAM budget permits.
    pub hot_window_tokens: usize,
    /// Hard VRAM ceiling (bytes), covering both hot page payloads AND the resident block index.
    pub vram_budget_bytes: usize,
    /// Hard host-RAM ceiling (bytes) for cold tiered pages.
    pub ram_budget_bytes: usize,
    /// VRAM bytes charged per resident block-index entry.
    pub index_entry_bytes: usize,
}

impl SplitRamKvConfig {
    /// Validate invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.n_kv_heads == 0 || self.page_tokens == 0 {
            return Err("num_layers, n_kv_heads, and page_tokens must be > 0".to_string());
        }
        if self.head_dim == 0 || self.head_dim % K8V4_BLOCK_LEN != 0 {
            return Err(format!(
                "head_dim={} must be a positive multiple of {K8V4_BLOCK_LEN}",
                self.head_dim
            ));
        }
        if self.index_entry_bytes == 0 {
            return Err("index_entry_bytes must be > 0".to_string());
        }
        Ok(())
    }

    /// Serialized payload bytes per page (one layer × `page_tokens`).
    #[inline]
    pub const fn page_bytes(&self) -> usize {
        self.page_tokens * k8v4_split_cell_bytes(self.n_kv_heads, self.head_dim, self.k8_mode)
    }
}

/// Snapshot of tier occupancy, compression savings, and migration counters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitRamKvStats {
    pub total_pages: usize,
    pub vram_pages: usize,
    pub ram_pages: usize,
    pub vram_index_bytes: usize,
    pub vram_data_bytes: usize,
    pub vram_total_bytes: usize,
    pub vram_budget_bytes: usize,
    pub ram_data_bytes: usize,
    pub ram_budget_bytes: usize,
    pub fp16_equivalent_bytes: usize,
    pub savings_vs_fp16: f64,
    pub demotions_to_ram: u64,
    pub promotions_to_vram: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub eviction_thrash_drops: u64,
}

struct SplitKvPage {
    tier: KvPageTier,
    payload: Vec<u8>,
    last_access_tick: u64,
}

/// Two-tier split-RAM paged `K8/V4` KV store.
///
/// Keeps the hot recent window and block index inside `vram_budget_bytes` (sized for 8–12 GiB
/// GPUs or tight sub-budgets) while seamlessly spilling older pages to host RAM instead of
/// dropping and recomputing them. Cold scans read directly from host RAM unless explicitly
/// promoted, avoiding VRAM eviction thrashing on the hot window.
pub struct SplitRamKvPool {
    cfg: SplitRamKvConfig,
    pages: HashMap<SplitKvPageKey, SplitKvPage>,
    seq_lens: HashMap<u64, usize>,
    tick: u64,
    vram_data_bytes: usize,
    ram_data_bytes: usize,
    demotions_to_ram: u64,
    promotions_to_vram: u64,
    vram_hits: u64,
    ram_hits: u64,
    eviction_thrash_drops: u64,
}

impl SplitRamKvPool {
    /// Construct an empty [`SplitRamKvPool`].
    pub fn new(cfg: SplitRamKvConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            pages: HashMap::new(),
            seq_lens: HashMap::new(),
            tick: 0,
            vram_data_bytes: 0,
            ram_data_bytes: 0,
            demotions_to_ram: 0,
            promotions_to_vram: 0,
            vram_hits: 0,
            ram_hits: 0,
            eviction_thrash_drops: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &SplitRamKvConfig {
        &self.cfg
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    #[inline]
    fn vram_index_bytes(&self) -> usize {
        self.pages.len() * self.cfg.index_entry_bytes
    }

    #[inline]
    fn vram_total_bytes(&self) -> usize {
        self.vram_index_bytes() + self.vram_data_bytes
    }

    #[inline]
    fn is_hot_window(&self, key: SplitKvPageKey) -> bool {
        if self.cfg.hot_window_tokens == 0 {
            return false;
        }
        let seq_len = self.seq_lens.get(&key.seq_id).copied().unwrap_or(0);
        let hot_start = seq_len.saturating_sub(self.cfg.hot_window_tokens);
        let page_end = (key.page_idx + 1).saturating_mul(self.cfg.page_tokens);
        page_end > hot_start
    }

    /// Return the current tier hosting `key`, if allocated.
    pub fn page_tier(&self, key: SplitKvPageKey) -> Option<KvPageTier> {
        self.pages.get(&key).map(|p| p.tier)
    }

    /// Choose the best VRAM page to demote to host RAM: prefer oldest non-hot page; only fall
    /// back to oldest hot page if every resident page is inside the hot window.
    fn pick_demotion_candidate(&self, exclude: Option<SplitKvPageKey>) -> Option<SplitKvPageKey> {
        let mut best_cold: Option<(u64, SplitKvPageKey)> = None;
        let mut best_any: Option<(u64, SplitKvPageKey)> = None;
        for (&k, p) in &self.pages {
            if p.tier != KvPageTier::Vram || Some(k) == exclude {
                continue;
            }
            if best_any.map_or(true, |(t, _)| p.last_access_tick < t) {
                best_any = Some((p.last_access_tick, k));
            }
            if !self.is_hot_window(k) && best_cold.map_or(true, |(t, _)| p.last_access_tick < t) {
                best_cold = Some((p.last_access_tick, k));
            }
        }
        best_cold.or(best_any).map(|(_, k)| k)
    }

    /// Demote a single VRAM page into host RAM if RAM budget permits.
    pub fn demote_to_ram(&mut self, key: SplitKvPageKey) -> Result<bool, String> {
        let (tier, plen) = match self.pages.get(&key) {
            Some(p) => (p.tier, p.payload.len()),
            None => return Err(format!("page {key:?} not found")),
        };
        if tier == KvPageTier::HostRam {
            return Ok(false);
        }
        if self.ram_data_bytes.saturating_add(plen) > self.cfg.ram_budget_bytes {
            return Err(format!(
                "host RAM budget exceeded ({} + {plen} > {})",
                self.ram_data_bytes, self.cfg.ram_budget_bytes
            ));
        }
        let page = self.pages.get_mut(&key).unwrap();
        page.tier = KvPageTier::HostRam;
        self.vram_data_bytes -= plen;
        self.ram_data_bytes += plen;
        self.demotions_to_ram += 1;
        Ok(true)
    }

    /// Make room in VRAM for `extra_vram_bytes` by demoting cold pages to host RAM.
    fn make_vram_room(
        &mut self,
        extra_vram_bytes: usize,
        exclude: Option<SplitKvPageKey>,
    ) -> Result<bool, String> {
        while self.vram_total_bytes().saturating_add(extra_vram_bytes) > self.cfg.vram_budget_bytes {
            let Some(victim) = self.pick_demotion_candidate(exclude) else {
                return Ok(false);
            };
            self.demote_to_ram(victim)?;
        }
        Ok(true)
    }

    /// Promote a host-RAM page into VRAM, demoting cold non-hot pages to RAM as needed.
    pub fn promote_to_vram(&mut self, key: SplitKvPageKey) -> Result<bool, String> {
        let (tier, plen) = match self.pages.get(&key) {
            Some(p) => (p.tier, p.payload.len()),
            None => return Err(format!("page {key:?} not found")),
        };
        if tier == KvPageTier::Vram {
            let t = self.next_tick();
            self.pages.get_mut(&key).unwrap().last_access_tick = t;
            return Ok(false);
        }
        if self.vram_index_bytes().saturating_add(plen) > self.cfg.vram_budget_bytes {
            return Err("page payload plus block index exceeds vram_budget_bytes".to_string());
        }
        let ok = self.make_vram_room(plen, Some(key))?;
        if !ok {
            return Err("unable to free enough VRAM for promotion".to_string());
        }
        let t = self.next_tick();
        let page = self.pages.get_mut(&key).unwrap();
        page.tier = KvPageTier::Vram;
        page.last_access_tick = t;
        self.ram_data_bytes -= plen;
        self.vram_data_bytes += plen;
        self.promotions_to_vram += 1;
        Ok(true)
    }

    /// Ensure the page backing `(seq_id, layer, page_idx)` exists, allocating in VRAM when it fits
    /// (demoting cold pages to RAM) or directly in host RAM when VRAM cannot fit it.
    fn ensure_page(&mut self, key: SplitKvPageKey) -> Result<(), String> {
        if self.pages.contains_key(&key) {
            return Ok(());
        }
        let page_bytes = self.cfg.page_bytes();
        let idx_bytes = self.cfg.index_entry_bytes;
        let new_index_total = self.vram_index_bytes().saturating_add(idx_bytes);
        if new_index_total > self.cfg.vram_budget_bytes {
            return Err(format!(
                "VRAM block-index budget exhausted ({new_index_total} > {})",
                self.cfg.vram_budget_bytes
            ));
        }

        // Reserve space for the new index entry first by spilling cold pages if needed.
        let _ = self.make_vram_room(idx_bytes, None)?;

        let tier = if self
            .vram_total_bytes()
            .saturating_add(idx_bytes)
            .saturating_add(page_bytes)
            <= self.cfg.vram_budget_bytes
            || self.make_vram_room(idx_bytes.saturating_add(page_bytes), None)?
        {
            KvPageTier::Vram
        } else {
            if self.ram_data_bytes.saturating_add(page_bytes) > self.cfg.ram_budget_bytes {
                return Err(format!(
                    "both VRAM and host RAM budgets exhausted for page {key:?}"
                ));
            }
            KvPageTier::HostRam
        };

        let t = self.next_tick();
        if tier == KvPageTier::Vram {
            self.vram_data_bytes += page_bytes;
        } else {
            self.ram_data_bytes += page_bytes;
        }
        self.pages.insert(
            key,
            SplitKvPage {
                tier,
                payload: vec![0u8; page_bytes],
                last_access_tick: t,
            },
        );
        Ok(())
    }

    /// Write one token's FP32 `[n_kv_heads * head_dim]` K and V vectors at `(seq_id, layer, pos)`.
    pub fn write_kv(
        &mut self,
        seq_id: u64,
        layer: usize,
        token_pos: usize,
        k_flat: &[f32],
        v_flat: &[f32],
    ) -> Result<KvPageTier, String> {
        let h = self.cfg.n_kv_heads;
        let d = self.cfg.head_dim;
        if layer >= self.cfg.num_layers {
            return Err(format!("layer {layer} out of range {}", self.cfg.num_layers));
        }
        if k_flat.len() != h * d || v_flat.len() != h * d {
            return Err(format!(
                "expected k,v len {}, got {},{}",
                h * d,
                k_flat.len(),
                v_flat.len()
            ));
        }
        let cur_len = self.seq_lens.entry(seq_id).or_insert(0);
        if token_pos + 1 > *cur_len {
            *cur_len = token_pos + 1;
        }

        let key = SplitKvPageKey {
            seq_id,
            layer,
            page_idx: token_pos / self.cfg.page_tokens,
        };
        self.ensure_page(key)?;

        // Demote any pages that just rolled out of the hot window if VRAM is tight.
        if self.vram_total_bytes() > self.cfg.vram_budget_bytes {
            let _ = self.make_vram_room(0, Some(key))?;
        }

        let in_page = token_pos % self.cfg.page_tokens;
        let mode = self.cfg.k8_mode;
        let blocks_per_head = d / K8V4_BLOCK_LEN;
        let bb = mode.block_bytes();
        let cell_off = in_page * h * blocks_per_head * bb;

        let t = self.next_tick();
        let page = self.pages.get_mut(&key).unwrap();
        page.last_access_tick = t;
        for kh in 0..h {
            for b in 0..blocks_per_head {
                let s_off = kh * d + b * K8V4_BLOCK_LEN;
                let k_arr: &[f32; K8V4_BLOCK_LEN] = k_flat[s_off..s_off + K8V4_BLOCK_LEN]
                    .try_into()
                    .unwrap();
                let v_arr: &[f32; K8V4_BLOCK_LEN] = v_flat[s_off..s_off + K8V4_BLOCK_LEN]
                    .try_into()
                    .unwrap();
                let blk = K8V4Block::encode_f32(k_arr, v_arr, mode)?;
                let dst_off = cell_off + (kh * blocks_per_head + b) * bb;
                blk.write_bytes(&mut page.payload[dst_off..dst_off + bb])?;
            }
        }
        Ok(page.tier)
    }

    /// Read and dequantize one `(seq_id, layer, token_pos, kv_head)` K/V pair.
    ///
    /// When `promote_on_read` is `false`, host-RAM pages are read directly without evicting the
    /// hot recent window from VRAM (anti-thrashing sequential scan behavior).
    pub fn read_kv_head(
        &mut self,
        seq_id: u64,
        layer: usize,
        token_pos: usize,
        kv_head: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
        promote_on_read: bool,
    ) -> Result<KvPageTier, String> {
        let d = self.cfg.head_dim;
        if kv_head >= self.cfg.n_kv_heads {
            return Err(format!("kv_head {kv_head} out of range {}", self.cfg.n_kv_heads));
        }
        if k_out.len() != d || v_out.len() != d {
            return Err(format!("expected k_out,v_out len {d}"));
        }
        let key = SplitKvPageKey {
            seq_id,
            layer,
            page_idx: token_pos / self.cfg.page_tokens,
        };
        if !self.pages.contains_key(&key) {
            return Err(format!("unallocated page {key:?}"));
        }
        if promote_on_read && self.pages[&key].tier == KvPageTier::HostRam {
            let _ = self.promote_to_vram(key);
        }
        let t = self.next_tick();
        let tier = {
            let page = self.pages.get_mut(&key).unwrap();
            page.last_access_tick = t;
            page.tier
        };
        match tier {
            KvPageTier::Vram => self.vram_hits += 1,
            KvPageTier::HostRam => self.ram_hits += 1,
        }

        let mode = self.cfg.k8_mode;
        let blocks_per_head = d / K8V4_BLOCK_LEN;
        let bb = mode.block_bytes();
        let in_page = token_pos % self.cfg.page_tokens;
        let base = (in_page * self.cfg.n_kv_heads + kv_head) * blocks_per_head * bb;
        let payload = &self.pages[&key].payload;
        for b in 0..blocks_per_head {
            let blk = K8V4Block::from_bytes(mode, &payload[base + b * bb..base + (b + 1) * bb])?;
            let k_dst: &mut [f32; K8V4_BLOCK_LEN] = (&mut k_out[b * K8V4_BLOCK_LEN..(b + 1) * K8V4_BLOCK_LEN])
                .try_into()
                .unwrap();
            let v_dst: &mut [f32; K8V4_BLOCK_LEN] = (&mut v_out[b * K8V4_BLOCK_LEN..(b + 1) * K8V4_BLOCK_LEN])
                .try_into()
                .unwrap();
            blk.decode_k_f32(k_dst);
            blk.decode_v_f32(v_dst);
        }
        Ok(tier)
    }

    /// Release all pages (VRAM + host RAM) belonging to `seq_id`.
    pub fn release_sequence(&mut self, seq_id: u64) -> usize {
        let keys: Vec<SplitKvPageKey> = self
            .pages
            .keys()
            .copied()
            .filter(|k| k.seq_id == seq_id)
            .collect();
        let mut freed = 0usize;
        for k in keys {
            if let Some(p) = self.pages.remove(&k) {
                match p.tier {
                    KvPageTier::Vram => self.vram_data_bytes -= p.payload.len(),
                    KvPageTier::HostRam => self.ram_data_bytes -= p.payload.len(),
                }
                freed += 1;
            }
        }
        self.seq_lens.remove(&seq_id);
        freed
    }

    /// Return tier occupancy, memory savings, and promotion/demotion counters.
    pub fn stats(&self) -> SplitRamKvStats {
        let mut vram_pages = 0usize;
        let mut ram_pages = 0usize;
        for p in self.pages.values() {
            match p.tier {
                KvPageTier::Vram => vram_pages += 1,
                KvPageTier::HostRam => ram_pages += 1,
            }
        }
        let vram_index_bytes = self.vram_index_bytes();
        let compressed_bytes = self.vram_data_bytes + self.ram_data_bytes;
        let blocks_per_page =
            self.cfg.page_tokens * self.cfg.n_kv_heads * (self.cfg.head_dim / K8V4_BLOCK_LEN);
        let fp16_equivalent_bytes = self.pages.len() * blocks_per_page * FP16_KV_BLOCK_BYTES;
        let savings_vs_fp16 = if fp16_equivalent_bytes == 0 {
            0.0
        } else {
            1.0 - (compressed_bytes as f64) / (fp16_equivalent_bytes as f64)
        };
        SplitRamKvStats {
            total_pages: self.pages.len(),
            vram_pages,
            ram_pages,
            vram_index_bytes,
            vram_data_bytes: self.vram_data_bytes,
            vram_total_bytes: vram_index_bytes + self.vram_data_bytes,
            vram_budget_bytes: self.cfg.vram_budget_bytes,
            ram_data_bytes: self.ram_data_bytes,
            ram_budget_bytes: self.cfg.ram_budget_bytes,
            fp16_equivalent_bytes,
            savings_vs_fp16,
            demotions_to_ram: self.demotions_to_ram,
            promotions_to_vram: self.promotions_to_vram,
            vram_hits: self.vram_hits,
            ram_hits: self.ram_hits,
            eviction_thrash_drops: self.eviction_thrash_drops,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn rmse(a: &[f32], b: &[f32]) -> f32 {
        let se: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = (x as f64) - (y as f64);
                d * d
            })
            .sum();
        (se / (a.len() as f64)).sqrt() as f32
    }

    #[test]
    fn test_k8v4_exact_footprint_and_qwen4_262k_savings() {
        assert_eq!(K8Mode::Symmetric.block_bytes(), 102);
        assert_eq!(K8Mode::Asymmetric.block_bytes(), 104);
        assert_eq!(FP16_KV_BLOCK_BYTES, 256);

        // ~60% savings over FP16.
        assert!((K8Mode::Symmetric.savings_vs_fp16() - 0.601_562_5).abs() < 1e-9);
        assert!((K8Mode::Asymmetric.savings_vs_fp16() - 0.593_75).abs() < 1e-9);

        // Qwen4-like 262,144-token KV projection: 10 full-attn layers, 2 KV heads, head_dim=256.
        // FP16 = 262144 * 10 * 2 * 256 * 2 * 2 = 5.00 GiB -> ~1.99 GiB (sym) / ~2.03 GiB (asym).
        let (fp16_sym, k8v4_sym, sav_sym) =
            estimate_kv_footprint(262_144, 10, 2, 256, K8Mode::Symmetric).unwrap();
        let (_, k8v4_asym, sav_asym) =
            estimate_kv_footprint(262_144, 10, 2, 256, K8Mode::Asymmetric).unwrap();
        let gib = (1u64 << 30) as f64;
        assert!(((fp16_sym as f64) / gib - 5.0).abs() < 1e-6);
        assert!((k8v4_sym as f64) / gib < 2.05);
        assert!((k8v4_asym as f64) / gib < 2.05);
        assert!(sav_sym > 0.60);
        assert!(sav_asym > 0.59);
    }

    #[test]
    fn test_k8v4_reconstruction_bounds_keys_tighter_than_values() {
        let mut rng = 0x4B38_5634_2027_0001u64;
        for mode in [K8Mode::Symmetric, K8Mode::Asymmetric] {
            let mut k_se_max = 0.0f32;
            let mut v_se_max = 0.0f32;
            let mut max_dot_err = 0.0f32;

            for blk_i in 0..32usize {
                let mut k = [0.0f32; K8V4_BLOCK_LEN];
                let mut v = [0.0f32; K8V4_BLOCK_LEN];
                let mut q = [0.0f32; K8V4_BLOCK_LEN];
                // Offset bias tests asymmetric min-scale quantization directly.
                let bias = if blk_i % 2 == 0 { 0.0 } else { 3.5 };
                for i in 0..K8V4_BLOCK_LEN {
                    k[i] = bias + lcg(&mut rng) * 2.0;
                    v[i] = bias + lcg(&mut rng) * 2.0;
                    q[i] = lcg(&mut rng) * 1.5;
                }
                let blk = K8V4Block::encode_f32(&k, &v, mode).unwrap();
                assert_eq!(blk.packed_byte_len(), mode.block_bytes());

                // Verify exact wire round-trip.
                let mut wire = vec![0u8; blk.packed_byte_len()];
                blk.write_bytes(&mut wire).unwrap();
                let blk2 = K8V4Block::from_bytes(mode, &wire).unwrap();
                assert_eq!(blk, blk2);

                let mut kr = [0.0f32; K8V4_BLOCK_LEN];
                let mut vr = [0.0f32; K8V4_BLOCK_LEN];
                blk2.decode_k_f32(&mut kr);
                blk2.decode_v_f32(&mut vr);
                let ke = rmse(&k, &kr);
                let ve = rmse(&v, &vr);
                k_se_max = k_se_max.max(ke);
                v_se_max = v_se_max.max(ve);

                // Keys MUST reconstruct substantially tighter than 4-bit min-scale values.
                // On zero-centered blocks or in Asymmetric K8 mode, K8 has ~16x more levels than V4;
                // on biased blocks (`bias=3.5`), Symmetric K8 wastes negative codes yet still stays >4x tighter.
                let min_ratio = if mode == K8Mode::Asymmetric || blk_i % 2 == 0 {
                    8.0
                } else {
                    4.0
                };
                assert!(
                    ke * min_ratio < ve,
                    "{mode:?} blk {blk_i}: expected K8 RMSE ({ke:.5}) * {min_ratio} < V4 RMSE ({ve:.5})"
                );

                // Direct dot product must match unpacked dot product tightly.
                let d_ref: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
                let d_q = blk2.dot_q_k(&q);
                max_dot_err = max_dot_err.max((d_ref - d_q).abs());

                // Value axpy must match unpacked weighted sum tightly.
                let mut acc = [0.0f32; K8V4_BLOCK_LEN];
                blk2.axpy_v(0.75, &mut acc);
                for i in 0..K8V4_BLOCK_LEN {
                    assert!((acc[i] - 0.75 * vr[i]).abs() < 1e-5);
                }
            }
            assert!(k_se_max < 0.03, "{mode:?}: K8 max RMSE {k_se_max:.5}");
            assert!(v_se_max < 0.25, "{mode:?}: V4 max RMSE {v_se_max:.5}");
            assert!(max_dot_err < 0.25, "{mode:?}: dot error {max_dot_err:.5}");
        }
    }

    #[test]
    fn test_k8v4_fp16_roundtrip_and_non_finite_rejection() {
        let mut kf = [0u16; K8V4_BLOCK_LEN];
        let mut vf = [0u16; K8V4_BLOCK_LEN];
        for i in 0..K8V4_BLOCK_LEN {
            kf[i] = f32_to_f16(-2.0 + (i as f32) * 0.06);
            vf[i] = f32_to_f16(1.5 + (i as f32) * 0.04);
        }
        let blk = K8V4Block::encode_fp16(&kf, &vf, K8Mode::Asymmetric).unwrap();
        let mut ko = [0u16; K8V4_BLOCK_LEN];
        let mut vo = [0u16; K8V4_BLOCK_LEN];
        blk.decode_k_fp16(&mut ko);
        blk.decode_v_fp16(&mut vo);
        for i in 0..K8V4_BLOCK_LEN {
            assert!((f16_to_f32(kf[i]) - f16_to_f32(ko[i])).abs() < 0.02);
            assert!((f16_to_f32(vf[i]) - f16_to_f32(vo[i])).abs() < 0.25);
        }

        // Constant block & non-finite guard.
        let c = [2.5f32; K8V4_BLOCK_LEN];
        let cblk = K8V4Block::encode_f32(&c, &c, K8Mode::Asymmetric).unwrap();
        let mut cr = [0.0f32; K8V4_BLOCK_LEN];
        cblk.decode_k_f32(&mut cr);
        for &x in &cr {
            assert!((x - 2.5).abs() < 1e-3);
        }
        let mut bad = c;
        bad[7] = f32::NAN;
        assert!(K8V4Block::encode_f32(&bad, &c, K8Mode::Symmetric).is_err());
        assert!(K8V4Block::encode_f32(&c, &bad, K8Mode::Asymmetric).is_err());
    }

    #[test]
    fn test_split_ram_kv_pool_vram_hot_window_and_ram_tiering() {
        let cfg = SplitRamKvConfig {
            num_layers: 1,
            n_kv_heads: 2,
            head_dim: 128,
            page_tokens: 4,
            k8_mode: K8Mode::Symmetric,
            hot_window_tokens: 8, // last 2 pages stay hot
            // 1 page = 4 * 2 * 2 * 102 = 1632 B.
            // Index = 64 B/page. Allow ~3 pages of payload + 16 index entries in VRAM.
            vram_budget_bytes: 3 * 1632 + 16 * 64,
            ram_budget_bytes: 32 * 1632,
            index_entry_bytes: 64,
        };
        let mut pool = SplitRamKvPool::new(cfg).unwrap();
        let d_all = cfg.n_kv_heads * cfg.head_dim;

        // Write 32 tokens (8 pages) -> old pages spill seamlessly into host RAM!
        for pos in 0..32usize {
            let k: Vec<f32> = (0..d_all).map(|i| (pos as f32) * 0.1 + (i as f32) * 0.005).collect();
            let v: Vec<f32> = (0..d_all).map(|i| (pos as f32) * 0.05 - (i as f32) * 0.004).collect();
            pool.write_kv(1, 0, pos, &k, &v).unwrap();
            let st = pool.stats();
            assert!(
                st.vram_total_bytes <= st.vram_budget_bytes,
                "VRAM exceeded budget at pos={pos}: {} > {}",
                st.vram_total_bytes,
                st.vram_budget_bytes
            );
            assert!(st.ram_data_bytes <= st.ram_budget_bytes);
        }

        let st = pool.stats();
        assert_eq!(st.total_pages, 8);
        assert!(st.ram_pages >= 4, "expected older pages spilled to RAM, got {}", st.ram_pages);
        assert!(st.demotions_to_ram >= 4);
        assert_eq!(st.eviction_thrash_drops, 0);
        assert!(st.savings_vs_fp16 > 0.60);

        // Hot window pages (6 and 7) remain resident in VRAM.
        assert_eq!(
            pool.page_tier(SplitKvPageKey { seq_id: 1, layer: 0, page_idx: 6 }),
            Some(KvPageTier::Vram)
        );
        assert_eq!(
            pool.page_tier(SplitKvPageKey { seq_id: 1, layer: 0, page_idx: 7 }),
            Some(KvPageTier::Vram)
        );
        // Old page 0 spilled to Host RAM.
        let p0 = SplitKvPageKey { seq_id: 1, layer: 0, page_idx: 0 };
        assert_eq!(pool.page_tier(p0), Some(KvPageTier::HostRam));

        // Scanning cold page 0 with promote_on_read=false reads exact data WITHOUT thrashing hot window!
        let mut ko = vec![0.0f32; cfg.head_dim];
        let mut vo = vec![0.0f32; cfg.head_dim];
        let tier = pool.read_kv_head(1, 0, 2, 1, &mut ko, &mut vo, false).unwrap();
        assert_eq!(tier, KvPageTier::HostRam);
        for i in 0..cfg.head_dim {
            let idx = cfg.head_dim + i;
            let k_exp = 2.0 * 0.1 + (idx as f32) * 0.005;
            let v_exp = 2.0 * 0.05 - (idx as f32) * 0.004;
            assert!((ko[i] - k_exp).abs() < 0.02);
            assert!((vo[i] - v_exp).abs() < 0.15);
        }
        assert_eq!(
            pool.page_tier(SplitKvPageKey { seq_id: 1, layer: 0, page_idx: 7 }),
            Some(KvPageTier::Vram)
        );

        // Explicit promotion brings page 0 back to VRAM by demoting another non-hot page.
        assert!(pool.promote_to_vram(p0).unwrap());
        assert_eq!(pool.page_tier(p0), Some(KvPageTier::Vram));
        assert!(pool.stats().promotions_to_vram >= 1);
        assert!(pool.stats().vram_total_bytes <= cfg.vram_budget_bytes);

        // Explicit demotion moves page 0 back to RAM cleanly.
        assert!(pool.demote_to_ram(p0).unwrap());
        assert_eq!(pool.page_tier(p0), Some(KvPageTier::HostRam));

        // Releasing sequence frees both VRAM and RAM pages cleanly.
        assert_eq!(pool.release_sequence(1), 8);
        let st_after = pool.stats();
        assert_eq!(st_after.total_pages, 0);
        assert_eq!(st_after.vram_total_bytes, 0);
        assert_eq!(st_after.ram_data_bytes, 0);
    }
}
