//! Hybrid `K8V4` Quantized KV Cache and Paged `--kv-grow` Allocator (`DynamicKvPool`).
//!
//! ## Scientific Lineage
//! - **J. L. Walsh** (1923) & **J. Hadamard** (1893); **R. E. A. C. Paley** (1933) — orthogonal
//!   Walsh-Hadamard transform basis (`(1/sqrt(d)) H_d`), paired with **Soviet spectral/coding
//!   lineage** in `FOUNDATIONS.md`: **G. A. Kabatyanskii & V. I. Levenshtein** (*Problemy Peredachi
//!   Informatsii* 14(1):3–25, 1978) on sphere-packing bounds and **G. F. Voronoy** (1908) on
//!   lattice quantization cells.
//! - **TurboQuant** (`arXiv:2504.19874`, 2025) & **Strata** `K8V4` KV compression (2025–2026) —
//!   high-precision `INT8` keys paired with randomized Walsh-Hadamard rotated `Q4_0` values and
//!   on-demand page growth (`--kv-grow`). See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Exact Storage Layout
//! - **Keys (`K8`, group size = 64)**:
//!   Per group of 64 elements: `64 B` (`i8`) + `2 B` (`f16` scale) = `66 B`.
//!   - `d = 128`: `2 × 66 = 132 B/head`
//!   - `d = 256`: `4 × 66 = 264 B/head`
//! - **Values (`V4`, FWHT-rotated `Q4_0`, group size = 32)**:
//!   Per group of 32 elements: `16 B` (packed 4-bit nibbles, offset `-8..=+7`) + `2 B` (`f16` scale) = `18 B`.
//!   - `d = 128`: `4 × 18 = 72 B/head`
//!   - `d = 256`: `8 × 18 = 144 B/head`
//! - **Total per KV cell (`K + V`)**:
//!   - `d = 256`, `n_kv_heads = 2`: `2 × (264 + 144) = 816 B/cell` (`5.02×` smaller than `4096 B` FP32!).
//!   - `d = 256`, `n_kv_heads = 4`: `4 × (264 + 144) = 1632 B/cell` (`5.02×` smaller than `8192 B` FP32!).
//!   - `d = 128`, `n_kv_heads = 1`: `1 × (132 + 72) = 204 B/cell` (`5.02×` smaller than `1024 B` FP32!).
//!
//! ## Linearity Optimization
//! Because the randomized Walsh-Hadamard transform `R = (1/sqrt(d)) H D_s` is orthogonal,
//! attention applies `R⁻¹ = D_s (1/sqrt(d)) H` **once** after accumulating `Σ_t p_t · R(V_t)`
//! instead of once per KV position.

use std::collections::HashMap;

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

use crate::kv_store::wht_inplace_unnorm;

/// Group size (elements per FP16 scale) for `INT8` keys.
pub const K8_GROUP_SIZE: usize = 64;
/// Byte size of one `K8` group (`64 × i8 + f16`).
pub const K8_GROUP_BYTES: usize = K8_GROUP_SIZE + 2;

/// Group size (elements per FP16 scale) for rotated `Q4_0` values.
pub const V4_GROUP_SIZE: usize = 32;
/// Byte size of one `Q4_0` group (`16 B nibbles + f16`).
pub const V4_GROUP_BYTES: usize = V4_GROUP_SIZE / 2 + 2;

/// Fixed domain-separated seed for randomized Walsh-Hadamard rotation of `V`.
pub const K8V4_WHT_SEED: u64 = 0x4B38_5634_5748_5431;

/// Exact bytes per single `K8` head vector of dimension `head_dim`.
#[inline]
pub const fn k8_head_bytes(head_dim: usize) -> usize {
    (head_dim / K8_GROUP_SIZE) * K8_GROUP_BYTES
}

/// Exact bytes per single `V4` head vector of dimension `head_dim`.
#[inline]
pub const fn v4_head_bytes(head_dim: usize) -> usize {
    (head_dim / V4_GROUP_SIZE) * V4_GROUP_BYTES
}

/// Exact bytes per token cell (`K8 + V4` across `n_kv_heads`) for one layer.
#[inline]
pub const fn k8v4_cell_bytes(n_kv_heads: usize, head_dim: usize) -> usize {
    n_kv_heads * (k8_head_bytes(head_dim) + v4_head_bytes(head_dim))
}

/// Deterministic Rademacher sign `{-1.0, +1.0}` for coordinate `idx` (SplitMix64 mix).
#[inline]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut z = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) != 0 { 1.0 } else { -1.0 }
}

/// Forward orthonormal randomized FWHT: `x <- (1/sqrt(d)) * H * diag(s) * x`.
///
/// Reuses [`wht_inplace_unnorm`] (AVX-512F when present, scalar otherwise).
pub fn fwht_forward_inplace(x: &mut [f32], seed: u64) {
    let d = x.len();
    assert!(d.is_power_of_two() && d >= V4_GROUP_SIZE, "head_dim must be power of two >= 32");
    for (i, v) in x.iter_mut().enumerate() {
        *v *= rademacher_sign(seed, i);
    }
    wht_inplace_unnorm(x);
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt_d;
    }
}

/// Inverse orthonormal randomized FWHT: `x <- diag(s) * (1/sqrt(d)) * H * x`.
pub fn fwht_inverse_inplace(x: &mut [f32], seed: u64) {
    let d = x.len();
    assert!(d.is_power_of_two() && d >= V4_GROUP_SIZE, "head_dim must be power of two >= 32");
    wht_inplace_unnorm(x);
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v *= inv_sqrt_d * rademacher_sign(seed, i);
    }
}

/// Quantize one FP32 key head vector (`head_dim % 64 == 0`) into packed `K8` bytes.
pub fn quantize_k8_head(src: &[f32], dst: &mut [u8]) {
    let d = src.len();
    assert!(d % K8_GROUP_SIZE == 0 && d >= K8_GROUP_SIZE);
    assert_eq!(dst.len(), k8_head_bytes(d));

    for (src_g, dst_g) in src
        .chunks_exact(K8_GROUP_SIZE)
        .zip(dst.chunks_exact_mut(K8_GROUP_BYTES))
    {
        let mut amax = 0.0f32;
        for &v in src_g {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let scale_f16 = f32_to_f16(scale);
        let scale_eff = f16_to_f32(scale_f16);
        dst_g[0..2].copy_from_slice(&scale_f16.to_le_bytes());
        let inv = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
        for i in 0..K8_GROUP_SIZE {
            let q = (src_g[i] * inv).round().clamp(-127.0, 127.0) as i8;
            dst_g[2 + i] = q as u8;
        }
    }
}

/// Dequantize one packed `K8` key head vector back to FP32.
pub fn dequantize_k8_head(src: &[u8], dst: &mut [f32]) {
    let d = dst.len();
    assert!(d % K8_GROUP_SIZE == 0 && d >= K8_GROUP_SIZE);
    assert_eq!(src.len(), k8_head_bytes(d));

    for (src_g, dst_g) in src
        .chunks_exact(K8_GROUP_BYTES)
        .zip(dst.chunks_exact_mut(K8_GROUP_SIZE))
    {
        let scale = f16_to_f32(u16::from_le_bytes([src_g[0], src_g[1]]));
        for i in 0..K8_GROUP_SIZE {
            dst_g[i] = (src_g[2 + i] as i8 as f32) * scale;
        }
    }
}

/// Direct dot product between an FP32 query vector `q` and a packed `K8` key vector.
#[inline]
pub fn dot_f32_k8_head(q: &[f32], k_bytes: &[u8]) -> f32 {
    let d = q.len();
    debug_assert!(d % K8_GROUP_SIZE == 0);
    debug_assert_eq!(k_bytes.len(), k8_head_bytes(d));

    let mut total = 0.0f32;
    for (qg, kg) in q
        .chunks_exact(K8_GROUP_SIZE)
        .zip(k_bytes.chunks_exact(K8_GROUP_BYTES))
    {
        let scale = f16_to_f32(u16::from_le_bytes([kg[0], kg[1]]));
        let mut acc = 0.0f32;
        for i in 0..K8_GROUP_SIZE {
            acc += qg[i] * (kg[2 + i] as i8 as f32);
        }
        total += acc * scale;
    }
    total
}

/// Apply forward randomized FWHT to `src` and quantize into GGML-layout `Q4_0` bytes (`dst`).
pub fn quantize_v4_fwht_head(src: &[f32], dst: &mut [u8], seed: u64, scratch: &mut [f32]) {
    let d = src.len();
    assert!(d.is_power_of_two() && d >= V4_GROUP_SIZE);
    assert_eq!(scratch.len(), d);
    assert_eq!(dst.len(), v4_head_bytes(d));

    scratch.copy_from_slice(src);
    fwht_forward_inplace(scratch, seed);
    quantize_q4_0_raw(scratch, dst);
}

/// Quantize an already-rotated FP32 vector into GGML-layout `Q4_0` bytes (`2B f16 + 16B nibbles`).
pub fn quantize_q4_0_raw(src: &[f32], dst: &mut [u8]) {
    let d = src.len();
    assert!(d % V4_GROUP_SIZE == 0 && d >= V4_GROUP_SIZE);
    assert_eq!(dst.len(), v4_head_bytes(d));

    for (src_g, dst_g) in src
        .chunks_exact(V4_GROUP_SIZE)
        .zip(dst.chunks_exact_mut(V4_GROUP_BYTES))
    {
        let mut amax = 0.0f32;
        let mut vmax = 0.0f32;
        for &v in src_g {
            let av = v.abs();
            if av > amax {
                amax = av;
                vmax = v;
            }
        }
        let scale = vmax / -8.0;
        let scale_f16 = f32_to_f16(scale);
        let scale_eff = f16_to_f32(scale_f16);
        let id = if scale_eff != 0.0 { 1.0 / scale_eff } else { 0.0 };
        dst_g[0..2].copy_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let x0 = src_g[j] * id;
            let x1 = src_g[j + 16] * id;
            let xi0 = ((x0 + 8.5) as i32).clamp(0, 15) as u8;
            let xi1 = ((x1 + 8.5) as i32).clamp(0, 15) as u8;
            dst_g[2 + j] = xi0 | (xi1 << 4);
        }
    }
}

/// Accumulate `weight * dequant_q4_0(src_v4)` into `acc` in the rotated Walsh-Hadamard domain.
#[inline]
pub fn axpy_q4_0_raw(weight: f32, src_v4: &[u8], acc: &mut [f32]) {
    let d = acc.len();
    debug_assert!(d % V4_GROUP_SIZE == 0);
    debug_assert_eq!(src_v4.len(), v4_head_bytes(d));

    for (src_g, acc_g) in src_v4
        .chunks_exact(V4_GROUP_BYTES)
        .zip(acc.chunks_exact_mut(V4_GROUP_SIZE))
    {
        let scale = weight * f16_to_f32(u16::from_le_bytes([src_g[0], src_g[1]]));
        for j in 0..16 {
            let packed = src_g[2 + j];
            let q0 = (packed & 0x0F) as i32 - 8;
            let q1 = (packed >> 4) as i32 - 8;
            acc_g[j] += (q0 as f32) * scale;
            acc_g[j + 16] += (q1 as f32) * scale;
        }
    }
}

/// Dequantize a packed `Q4_0` vector directly into the rotated domain.
pub fn dequantize_q4_0_raw(src_v4: &[u8], dst: &mut [f32]) {
    dst.fill(0.0);
    axpy_q4_0_raw(1.0, src_v4, dst);
}

/// Dequantize a packed FWHT-rotated `Q4_0` value head back to the original basis.
pub fn dequantize_v4_fwht_head(src_v4: &[u8], dst: &mut [f32], seed: u64) {
    dequantize_q4_0_raw(src_v4, dst);
    fwht_inverse_inplace(dst, seed);
}

/// One dynamically allocated KV page storing `page_tokens` cells of `K8V4` for one layer.
struct K8V4Page {
    k_data: Vec<u8>,
    v_data: Vec<u8>,
}

impl K8V4Page {
    fn new(page_tokens: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            k_data: vec![0u8; page_tokens * n_kv_heads * k8_head_bytes(head_dim)],
            v_data: vec![0u8; page_tokens * n_kv_heads * v4_head_bytes(head_dim)],
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.k_data.len() + self.v_data.len()
    }
}

/// Configuration for [`DynamicKvPool`] (`--kv-grow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicKvConfig {
    pub num_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub page_tokens: usize,
    pub max_pages: usize,
    pub wht_seed: u64,
}

impl DynamicKvConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.n_kv_heads == 0 || self.page_tokens == 0 {
            return Err("num_layers, n_kv_heads, and page_tokens must be > 0".to_string());
        }
        if !self.head_dim.is_power_of_two() || self.head_dim < K8_GROUP_SIZE {
            return Err(format!(
                "head_dim={} must be a power of two >= {K8_GROUP_SIZE}",
                self.head_dim
            ));
        }
        if self.max_pages == 0 {
            return Err("max_pages must be > 0".to_string());
        }
        Ok(())
    }

    /// Bytes per allocated page across one layer.
    #[inline]
    pub const fn page_bytes(&self) -> usize {
        self.page_tokens * k8v4_cell_bytes(self.n_kv_heads, self.head_dim)
    }
}

/// Runtime telemetry for [`DynamicKvPool`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicKvStats {
    pub active_slots: usize,
    pub allocated_pages: usize,
    pub free_list_pages: usize,
    pub max_pages: usize,
    pub allocated_bytes: usize,
    pub max_possible_bytes: usize,
    pub grow_events: u64,
    pub release_events: u64,
    pub utilization_ratio: f64,
}

/// Paged `--kv-grow` dynamic allocator backing hybrid `K8V4` KV storage.
///
/// Pages are allocated lazily only when a sequence grows past its current page boundary, rather
/// than reserving `max_seq` upfront for all concurrent slots.
pub struct DynamicKvPool {
    cfg: DynamicKvConfig,
    pages: Vec<K8V4Page>,
    free_pages: Vec<usize>,
    /// `slot_tables[slot_id][layer] = Vec<page_id>`.
    slot_tables: HashMap<usize, Vec<Vec<usize>>>,
    slot_lens: HashMap<usize, usize>,
    grow_events: u64,
    release_events: u64,
    scratch: Vec<f32>,
}

impl DynamicKvPool {
    /// Create an empty `DynamicKvPool` with zero pre-allocated KV pages.
    pub fn new(cfg: DynamicKvConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            scratch: vec![0.0; cfg.head_dim],
            cfg,
            pages: Vec::new(),
            free_pages: Vec::new(),
            slot_tables: HashMap::new(),
            slot_lens: HashMap::new(),
            grow_events: 0,
            release_events: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &DynamicKvConfig {
        &self.cfg
    }

    fn alloc_page(&mut self) -> Result<usize, String> {
        if let Some(pid) = self.free_pages.pop() {
            return Ok(pid);
        }
        if self.pages.len() >= self.cfg.max_pages {
            return Err(format!(
                "DynamicKvPool exhausted max_pages={}",
                self.cfg.max_pages
            ));
        }
        let pid = self.pages.len();
        self.pages.push(K8V4Page::new(
            self.cfg.page_tokens,
            self.cfg.n_kv_heads,
            self.cfg.head_dim,
        ));
        self.grow_events += 1;
        Ok(pid)
    }

    /// Ensure `slot_id` has backing `K8V4` pages for at least `required_tokens` across all layers.
    pub fn ensure_slot_tokens(&mut self, slot_id: usize, required_tokens: usize) -> Result<(), String> {
        let needed_pages = if required_tokens == 0 {
            0
        } else {
            (required_tokens + self.cfg.page_tokens - 1) / self.cfg.page_tokens
        };
        let n_layers = self.cfg.num_layers;
        if !self.slot_tables.contains_key(&slot_id) {
            self.slot_tables.insert(slot_id, vec![Vec::new(); n_layers]);
            self.slot_lens.insert(slot_id, 0);
        }

        // Compute total additional pages needed before mutating so failure stays atomic.
        let extra: usize = self.slot_tables[&slot_id]
            .iter()
            .map(|tbl| needed_pages.saturating_sub(tbl.len()))
            .sum();
        if extra > self.free_pages.len() + self.cfg.max_pages.saturating_sub(self.pages.len()) {
            return Err(format!(
                "DynamicKvPool cannot grow slot {slot_id} to {required_tokens} tokens (need {extra} pages)"
            ));
        }

        let mut allocated: Vec<usize> = Vec::with_capacity(extra);
        for _ in 0..extra {
            allocated.push(self.alloc_page()?);
        }
        let mut iter = allocated.into_iter();
        let tables = self.slot_tables.get_mut(&slot_id).unwrap();
        for tbl in tables.iter_mut() {
            while tbl.len() < needed_pages {
                tbl.push(iter.next().unwrap());
            }
        }
        Ok(())
    }

    /// Write one token's `K` and `V` tensors (`[n_kv_heads * head_dim]`) into `slot_id` at `(layer, pos)`.
    pub fn write_kv(
        &mut self,
        slot_id: usize,
        layer: usize,
        token_pos: usize,
        k_flat: &[f32],
        v_flat: &[f32],
    ) -> Result<(), String> {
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
        self.ensure_slot_tokens(slot_id, token_pos + 1)?;
        let page_idx = token_pos / self.cfg.page_tokens;
        let in_page = token_pos % self.cfg.page_tokens;
        let pid = self.slot_tables[&slot_id][layer][page_idx];
        let k_hb = k8_head_bytes(d);
        let v_hb = v4_head_bytes(d);
        let k_cell_off = in_page * h * k_hb;
        let v_cell_off = in_page * h * v_hb;
        let seed = self.cfg.wht_seed;

        let page = &mut self.pages[pid];
        for kh in 0..h {
            let ko = k_cell_off + kh * k_hb;
            let vo = v_cell_off + kh * v_hb;
            quantize_k8_head(&k_flat[kh * d..(kh + 1) * d], &mut page.k_data[ko..ko + k_hb]);
            quantize_v4_fwht_head(
                &v_flat[kh * d..(kh + 1) * d],
                &mut page.v_data[vo..vo + v_hb],
                seed,
                &mut self.scratch,
            );
        }
        let cur = self.slot_lens.entry(slot_id).or_insert(0);
        if token_pos + 1 > *cur {
            *cur = token_pos + 1;
        }
        Ok(())
    }

    /// Read and dequantize one `(layer, token_pos, kv_head)` key vector into `out[0..head_dim]`.
    pub fn read_k_head(
        &self,
        slot_id: usize,
        layer: usize,
        token_pos: usize,
        kv_head: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let d = self.cfg.head_dim;
        let pid = self.slot_tables
            .get(&slot_id)
            .and_then(|t| t.get(layer))
            .and_then(|l| l.get(token_pos / self.cfg.page_tokens))
            .copied()
            .ok_or_else(|| format!("unallocated KV page for slot={slot_id} layer={layer} pos={token_pos}"))?;
        let in_page = token_pos % self.cfg.page_tokens;
        let k_hb = k8_head_bytes(d);
        let ko = (in_page * self.cfg.n_kv_heads + kv_head) * k_hb;
        dequantize_k8_head(&self.pages[pid].k_data[ko..ko + k_hb], out);
        Ok(())
    }

    /// Read and dequantize one `(layer, token_pos, kv_head)` value vector into `out[0..head_dim]`.
    pub fn read_v_head(
        &self,
        slot_id: usize,
        layer: usize,
        token_pos: usize,
        kv_head: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let d = self.cfg.head_dim;
        let pid = self.slot_tables
            .get(&slot_id)
            .and_then(|t| t.get(layer))
            .and_then(|l| l.get(token_pos / self.cfg.page_tokens))
            .copied()
            .ok_or_else(|| format!("unallocated KV page for slot={slot_id} layer={layer} pos={token_pos}"))?;
        let in_page = token_pos % self.cfg.page_tokens;
        let v_hb = v4_head_bytes(d);
        let vo = (in_page * self.cfg.n_kv_heads + kv_head) * v_hb;
        dequantize_v4_fwht_head(&self.pages[pid].v_data[vo..vo + v_hb], out, self.cfg.wht_seed);
        Ok(())
    }

    /// Compute exact single-head attention `softmax(q · Kᵀ * scale) · V` over `[0, seq_len)`
    /// with ONE inverse FWHT after accumulation.
    pub fn attend_head(
        &self,
        slot_id: usize,
        layer: usize,
        kv_head: usize,
        q: &[f32],
        seq_len: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let d = self.cfg.head_dim;
        let h = self.cfg.n_kv_heads;
        if q.len() != d || out.len() != d {
            return Err(format!("expected q,out len {d}"));
        }
        if seq_len == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let table = self
            .slot_tables
            .get(&slot_id)
            .and_then(|t| t.get(layer))
            .ok_or_else(|| format!("missing slot={slot_id} layer={layer}"))?;
        let k_hb = k8_head_bytes(d);
        let v_hb = v4_head_bytes(d);

        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for pos in 0..seq_len {
            let pid = table
                .get(pos / self.cfg.page_tokens)
                .copied()
                .ok_or_else(|| format!("missing page at pos={pos}"))?;
            let in_page = pos % self.cfg.page_tokens;
            let ko = (in_page * h + kv_head) * k_hb;
            let s = dot_f32_k8_head(q, &self.pages[pid].k_data[ko..ko + k_hb]) * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }

        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

        out.fill(0.0);
        for (pos, &w) in scores.iter().enumerate() {
            let pid = table[pos / self.cfg.page_tokens];
            let in_page = pos % self.cfg.page_tokens;
            let vo = (in_page * h + kv_head) * v_hb;
            axpy_q4_0_raw(w * inv_denom, &self.pages[pid].v_data[vo..vo + v_hb], out);
        }
        fwht_inverse_inplace(out, self.cfg.wht_seed);
        Ok(())
    }

    /// Shrink `slot_id` to `new_len` tokens and return surplus pages to the free-list.
    pub fn truncate_slot(&mut self, slot_id: usize, new_len: usize) -> usize {
        let keep_pages = if new_len == 0 {
            0
        } else {
            (new_len + self.cfg.page_tokens - 1) / self.cfg.page_tokens
        };
        let mut freed = 0usize;
        if let Some(tables) = self.slot_tables.get_mut(&slot_id) {
            for tbl in tables.iter_mut() {
                while tbl.len() > keep_pages {
                    if let Some(pid) = tbl.pop() {
                        self.free_pages.push(pid);
                        freed += 1;
                    }
                }
            }
            if let Some(cur) = self.slot_lens.get_mut(&slot_id) {
                *cur = (*cur).min(new_len);
            }
        }
        if freed > 0 {
            self.release_events += freed as u64;
        }
        freed
    }

    /// Free every page held by `slot_id` and remove its metadata.
    pub fn release_slot(&mut self, slot_id: usize) -> usize {
        let mut freed = 0usize;
        if let Some(tables) = self.slot_tables.remove(&slot_id) {
            for tbl in tables {
                for pid in tbl {
                    self.free_pages.push(pid);
                    freed += 1;
                }
            }
        }
        self.slot_lens.remove(&slot_id);
        if freed > 0 {
            self.release_events += freed as u64;
        }
        freed
    }

    /// Return current page growth and memory utilization statistics.
    pub fn stats(&self) -> DynamicKvStats {
        let page_bytes = self.cfg.page_bytes();
        let allocated_pages = self.pages.len();
        let free_list_pages = self.free_pages.len();
        let used_pages = allocated_pages - free_list_pages;
        let allocated_bytes = self.pages.iter().map(K8V4Page::byte_len).sum();
        let max_possible_bytes = self.cfg.max_pages * page_bytes;
        let utilization_ratio = if allocated_pages > 0 {
            used_pages as f64 / allocated_pages as f64
        } else {
            0.0
        };
        DynamicKvStats {
            active_slots: self.slot_tables.len(),
            allocated_pages,
            free_list_pages,
            max_pages: self.cfg.max_pages,
            allocated_bytes,
            max_possible_bytes,
            grow_events: self.grow_events,
            release_events: self.release_events,
            utilization_ratio,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    #[test]
    fn test_k8v4_byte_layout_and_5x_compression_ratio() {
        // Strata reference geometry: 2 KV heads x d=256 => 816 B/cell (5.02x vs 4096 B FP32).
        assert_eq!(k8v4_cell_bytes(2, 256), 816);
        let fp32_2x256 = 2 * 256 * 2 * 4;
        assert!((fp32_2x256 as f64 / k8v4_cell_bytes(2, 256) as f64) > 5.0);

        // Qwen3.5-9B geometry: 4 KV heads x d=256 => 1632 B/cell vs 8192 B FP32.
        assert_eq!(k8v4_cell_bytes(4, 256), 1632);
        // d=128 single head: 132 + 72 = 204 B vs 1024 B FP32.
        assert_eq!(k8v4_cell_bytes(1, 128), 204);
    }

    #[test]
    fn test_fwht_orthogonality_d128_and_d256() {
        for d in [128usize, 256] {
            let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ d as u64;
            let x: Vec<f32> = (0..d).map(|_| lcg(&mut rng) * 3.0).collect();
            let y: Vec<f32> = (0..d).map(|_| lcg(&mut rng) * 2.5).collect();

            let mut rx = x.clone();
            let mut ry = y.clone();
            fwht_forward_inplace(&mut rx, K8V4_WHT_SEED);
            fwht_forward_inplace(&mut ry, K8V4_WHT_SEED);

            // Inner-product & norm preservation.
            let dot_xy: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            let dot_rxy: f32 = rx.iter().zip(&ry).map(|(a, b)| a * b).sum();
            assert!(
                (dot_xy - dot_rxy).abs() < 1e-3,
                "d={d}: inner product drift {dot_xy} vs {dot_rxy}"
            );

            // Exact round-trip R^-1(R(x)) == x.
            fwht_inverse_inplace(&mut rx, K8V4_WHT_SEED);
            let max_err = x
                .iter()
                .zip(&rx)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "d={d}: FWHT inverse max_err={max_err}");
        }
    }

    #[test]
    fn test_k8_dot_product_and_v4_attention_rmse_d128_and_d256() {
        for d in [128usize, 256] {
            let seq_len = 48usize;
            let mut rng = 0xDEAD_BEEF_CAFE_0001u64 ^ d as u64;
            let scale = 1.0 / (d as f32).sqrt();

            let q: Vec<f32> = (0..d).map(|_| lcg(&mut rng) * 1.5).collect();
            let mut keys = Vec::with_capacity(seq_len);
            let mut vals = Vec::with_capacity(seq_len);
            let mut k_buf = vec![0u8; k8_head_bytes(d)];
            let mut v_buf = vec![0u8; v4_head_bytes(d)];
            let mut scratch = vec![0.0f32; d];

            let mut max_dot_rel_err = 0.0f32;
            let mut k_quant_all = Vec::with_capacity(seq_len);
            let mut v_quant_all = Vec::with_capacity(seq_len);

            for t in 0..seq_len {
                let k: Vec<f32> = (0..d).map(|_| lcg(&mut rng) * 1.2).collect();
                let mut v: Vec<f32> = (0..d).map(|_| lcg(&mut rng)).collect();
                // Inject an outlier channel to verify FWHT spreads energy across Q4_0 groups!
                v[t % d] = 6.0;
                quantize_k8_head(&k, &mut k_buf);
                quantize_v4_fwht_head(&v, &mut v_buf, K8V4_WHT_SEED, &mut scratch);

                let ref_dot: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
                let q_dot = dot_f32_k8_head(&q, &k_buf);
                let q_norm = q.iter().map(|v| v * v).sum::<f32>().sqrt();
                let k_norm = k.iter().map(|v| v * v).sum::<f32>().sqrt();
                let rel = (ref_dot - q_dot).abs() / (q_norm * k_norm).max(1.0);
                if rel > max_dot_rel_err {
                    max_dot_rel_err = rel;
                }
                keys.push(k);
                vals.push(v);
                k_quant_all.push(k_buf.clone());
                v_quant_all.push(v_buf.clone());
            }
            assert!(
                max_dot_rel_err < 0.01,
                "d={d}: K8 dot Cauchy-Schwarz error {max_dot_rel_err} too high"
            );

            // Reference FP32 softmax(Q K^T * scale) * V
            let mut ref_scores: Vec<f32> = keys
                .iter()
                .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let rm = ref_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let rden: f32 = ref_scores.iter().map(|s| (s - rm).exp()).sum();
            for s in &mut ref_scores {
                *s = (*s - rm).exp() / rden;
            }
            let mut ref_out = vec![0.0f32; d];
            for (t, &w) in ref_scores.iter().enumerate() {
                for i in 0..d {
                    ref_out[i] += w * vals[t][i];
                }
            }

            // K8V4 attention using single inverse FWHT after accumulation.
            let mut q_scores: Vec<f32> = k_quant_all
                .iter()
                .map(|kb| dot_f32_k8_head(&q, kb) * scale)
                .collect();
            let qm = q_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let qden: f32 = q_scores.iter().map(|s| (s - qm).exp()).sum();
            for s in &mut q_scores {
                *s = (*s - qm).exp() / qden;
            }
            let mut q_out = vec![0.0f32; d];
            for (t, &w) in q_scores.iter().enumerate() {
                axpy_q4_0_raw(w, &v_quant_all[t], &mut q_out);
            }
            fwht_inverse_inplace(&mut q_out, K8V4_WHT_SEED);

            let mse: f32 = ref_out
                .iter()
                .zip(&q_out)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / (d as f32);
            let rmse = mse.sqrt();
            assert!(rmse < 0.05, "d={d}: K8V4 attention RMSE={rmse:.5} exceeds 0.05");
        }
    }

    #[test]
    fn test_dynamic_kv_pool_grow_truncate_reuse_and_attend() {
        let cfg = DynamicKvConfig {
            num_layers: 2,
            n_kv_heads: 2,
            head_dim: 256,
            page_tokens: 16,
            max_pages: 16, // 4 pages/layer/slot max => 2 slots x 32 tokens
            wht_seed: K8V4_WHT_SEED,
        };
        let mut pool = DynamicKvPool::new(cfg).unwrap();
        assert_eq!(pool.stats().allocated_pages, 0);
        assert_eq!(pool.stats().allocated_bytes, 0);

        let mut rng = 42u64;
        for pos in 0..20usize {
            let k: Vec<f32> = (0..512).map(|_| lcg(&mut rng)).collect();
            let v: Vec<f32> = (0..512).map(|_| lcg(&mut rng)).collect();
            pool.write_kv(0, 0, pos, &k, &v).unwrap();
            pool.write_kv(0, 1, pos, &k, &v).unwrap();
        }
        // 20 tokens with page_tokens=16 => 2 pages x 2 layers = 4 pages allocated (not max 16!).
        let st = pool.stats();
        assert_eq!(st.allocated_pages, 4);
        assert_eq!(st.grow_events, 4);
        assert_eq!(st.allocated_bytes, 4 * 16 * 816);
        assert!(st.allocated_bytes < st.max_possible_bytes);

        let q: Vec<f32> = (0..256).map(|_| lcg(&mut rng)).collect();
        let mut out = vec![0.0f32; 256];
        pool.attend_head(0, 0, 1, &q, 20, 1.0 / 16.0, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));

        // Truncate from 20 -> 10 tokens frees 1 page per layer (2 total).
        let freed = pool.truncate_slot(0, 10);
        assert_eq!(freed, 2);
        assert_eq!(pool.stats().free_list_pages, 2);

        // Slot 1 reuses freed pages with zero new grow events!
        let k_zero = vec![0.1f32; 512];
        let v_zero = vec![0.2f32; 512];
        pool.write_kv(1, 0, 0, &k_zero, &v_zero).unwrap();
        assert_eq!(pool.stats().grow_events, 4);
        assert_eq!(pool.stats().free_list_pages, 0);

        // Release both slots -> all pages returned to free list.
        pool.release_slot(0);
        pool.release_slot(1);
        assert_eq!(pool.stats().active_slots, 0);
        assert_eq!(pool.stats().free_list_pages, 4);
    }
}
