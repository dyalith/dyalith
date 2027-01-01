//! `SealKV int4_bms`: Block-Min-Scale Asymmetric INT4 KV Cache (CPU reference).
//!
//! ## Scientific Lineage
//! - **`SealKV int4_bms`** (2025–2026) — per-32-element asymmetric block-min-scale 4-bit KV cache
//!   storing `(min_f16, scale_f16, 16 B packed u4 nibbles) = 20 B` per 32 elements (`5.0 bpw`).
//! - **Compression ratios** (exact per 32 elements):
//!   - vs `FP32` (`128 B`): **`6.40×`**
//!   - vs `FP16` (`64 B`): **`3.20×`**
//!   - vs `INT8` (`32 B` raw): **`1.60×`** (or `1.65×` vs `K8` per-64 `33 B` amortized)
//! - Companion Volta `sm_70` SASS kernels live in `dyalith-isa-sm70/src/sealkv_sm70.rs`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Exact Binary Layout (`20 B` per group of `32` elements)
//! - Bytes `0..2`: `min_f16` (little-endian IEEE FP16)
//! - Bytes `2..4`: `scale_f16` (little-endian IEEE FP16)
//! - Bytes `4..20`: `16` bytes of packed unsigned 4-bit codes `q[0..32]` in `[0, 15]`
//!   - Byte `4 + j` (`j ∈ 0..16`): low nibble = `q[j]`, high nibble = `q[j + 16]`
//! - Reconstruction: `x[i] = f16_to_f32(min_f16) + f16_to_f32(scale_f16) * (q[i] as f32)`.

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

/// Elements per `SealKV int4_bms` quantization group.
pub const SEALKV_GROUP_SIZE: usize = 32;

/// Exact byte size of one `int4_bms` group (`min_f16 + scale_f16 + 16 B nibbles`).
pub const SEALKV_GROUP_BYTES: usize = 20;

/// Exact packed byte size for one KV head vector of dimension `head_dim`.
#[inline]
pub const fn sealkv_head_bytes(head_dim: usize) -> usize {
    (head_dim / SEALKV_GROUP_SIZE) * SEALKV_GROUP_BYTES
}

/// Exact packed byte size for one token cell (`K + V`) across `n_kv_heads`.
#[inline]
pub const fn sealkv_cell_bytes(n_kv_heads: usize, head_dim: usize) -> usize {
    n_kv_heads * 2 * sealkv_head_bytes(head_dim)
}

/// Pack `src` FP32 values (`len % 32 == 0`) into `SealKV int4_bms` bytes.
pub fn pack_sealkv_int4_bms(src: &[f32], dst: &mut [u8]) -> Result<(), String> {
    if src.is_empty() || src.len() % SEALKV_GROUP_SIZE != 0 {
        return Err(format!(
            "src len {} must be a positive multiple of {SEALKV_GROUP_SIZE}",
            src.len()
        ));
    }
    let expected = sealkv_head_bytes(src.len());
    if dst.len() != expected {
        return Err(format!("expected dst len {expected}, got {}", dst.len()));
    }

    for (src_g, dst_g) in src
        .chunks_exact(SEALKV_GROUP_SIZE)
        .zip(dst.chunks_exact_mut(SEALKV_GROUP_BYTES))
    {
        let mut min_v = src_g[0];
        let mut max_v = src_g[0];
        if !min_v.is_finite() {
            return Err("non-finite value in pack_sealkv_int4_bms".to_string());
        }
        for &v in &src_g[1..] {
            if !v.is_finite() {
                return Err("non-finite value in pack_sealkv_int4_bms".to_string());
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

        dst_g[0..2].copy_from_slice(&min_f16.to_le_bytes());
        dst_g[2..4].copy_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = if inv > 0.0 {
                ((src_g[j] - min_eff) * inv).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q1 = if inv > 0.0 {
                ((src_g[j + 16] - min_eff) * inv).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            dst_g[4 + j] = q0 | (q1 << 4);
        }
    }
    Ok(())
}

/// Unpack `SealKV int4_bms` bytes back into FP32 values.
pub fn unpack_sealkv_int4_bms(src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    if dst.is_empty() || dst.len() % SEALKV_GROUP_SIZE != 0 {
        return Err(format!(
            "dst len {} must be a positive multiple of {SEALKV_GROUP_SIZE}",
            dst.len()
        ));
    }
    let expected = sealkv_head_bytes(dst.len());
    if src.len() != expected {
        return Err(format!("expected src len {expected}, got {}", src.len()));
    }

    for (src_g, dst_g) in src
        .chunks_exact(SEALKV_GROUP_BYTES)
        .zip(dst.chunks_exact_mut(SEALKV_GROUP_SIZE))
    {
        let min_v = f16_to_f32(u16::from_le_bytes([src_g[0], src_g[1]]));
        let scale_v = f16_to_f32(u16::from_le_bytes([src_g[2], src_g[3]]));
        for j in 0..16 {
            let packed = src_g[4 + j];
            let q0 = (packed & 0x0F) as f32;
            let q1 = (packed >> 4) as f32;
            dst_g[j] = min_v + scale_v * q0;
            dst_g[j + 16] = min_v + scale_v * q1;
        }
    }
    Ok(())
}

/// Direct dot product `q · dequant(kv_packed)` without allocating an unpacked FP32 vector.
pub fn dot_sealkv_int4_bms(q: &[f32], kv_packed: &[u8]) -> Result<f32, String> {
    if q.is_empty() || q.len() % SEALKV_GROUP_SIZE != 0 {
        return Err(format!(
            "q len {} must be a positive multiple of {SEALKV_GROUP_SIZE}",
            q.len()
        ));
    }
    let expected = sealkv_head_bytes(q.len());
    if kv_packed.len() != expected {
        return Err(format!(
            "expected kv_packed len {expected}, got {}",
            kv_packed.len()
        ));
    }

    let mut total = 0.0f32;
    for (qg, kg) in q
        .chunks_exact(SEALKV_GROUP_SIZE)
        .zip(kv_packed.chunks_exact(SEALKV_GROUP_BYTES))
    {
        let min_v = f16_to_f32(u16::from_le_bytes([kg[0], kg[1]]));
        let scale_v = f16_to_f32(u16::from_le_bytes([kg[2], kg[3]]));
        let mut sum_q = 0.0f32;
        let mut sum_qq = 0.0f32;
        for j in 0..16 {
            let packed = kg[4 + j];
            let q0 = (packed & 0x0F) as f32;
            let q1 = (packed >> 4) as f32;
            let x0 = qg[j];
            let x1 = qg[j + 16];
            sum_q += x0 + x1;
            sum_qq += x0 * q0 + x1 * q1;
        }
        total += min_v * sum_q + scale_v * sum_qq;
    }
    Ok(total)
}

/// Accumulate `weight * dequant(v_packed)` into `acc` without materializing FP32 in memory.
pub fn axpy_sealkv_int4_bms(weight: f32, v_packed: &[u8], acc: &mut [f32]) -> Result<(), String> {
    if acc.is_empty() || acc.len() % SEALKV_GROUP_SIZE != 0 {
        return Err(format!(
            "acc len {} must be a positive multiple of {SEALKV_GROUP_SIZE}",
            acc.len()
        ));
    }
    let expected = sealkv_head_bytes(acc.len());
    if v_packed.len() != expected {
        return Err(format!(
            "expected v_packed len {expected}, got {}",
            v_packed.len()
        ));
    }

    for (vg, ag) in v_packed
        .chunks_exact(SEALKV_GROUP_BYTES)
        .zip(acc.chunks_exact_mut(SEALKV_GROUP_SIZE))
    {
        let w_min = weight * f16_to_f32(u16::from_le_bytes([vg[0], vg[1]]));
        let w_scale = weight * f16_to_f32(u16::from_le_bytes([vg[2], vg[3]]));
        for j in 0..16 {
            let packed = vg[4 + j];
            let q0 = (packed & 0x0F) as f32;
            let q1 = (packed >> 4) as f32;
            ag[j] += w_min + w_scale * q0;
            ag[j + 16] += w_min + w_scale * q1;
        }
    }
    Ok(())
}

/// Single-head decode attention directly over packed `SealKV int4_bms` K/V buffers.
pub fn sealkv_attention_decode_ref(
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    seq_len: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<(), String> {
    if q.len() != head_dim || out.len() != head_dim {
        return Err(format!("expected q,out len {head_dim}"));
    }
    if head_dim == 0 || head_dim % SEALKV_GROUP_SIZE != 0 {
        return Err(format!("head_dim {head_dim} must be a positive multiple of 32"));
    }
    if seq_len == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let hb = sealkv_head_bytes(head_dim);
    if k_cache.len() < seq_len * hb || v_cache.len() < seq_len * hb {
        return Err("packed SealKV buffer shorter than seq_len * head_bytes".to_string());
    }

    let mut scores = Vec::with_capacity(seq_len);
    let mut max_s = f32::NEG_INFINITY;
    for t in 0..seq_len {
        let s = dot_sealkv_int4_bms(q, &k_cache[t * hb..(t + 1) * hb])? * scale;
        if s > max_s {
            max_s = s;
        }
        scores.push(s);
    }
    let mut denom = 0.0f32;
    for s in &mut scores {
        *s = (*s - max_s).exp();
        denom += *s;
    }
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    out.fill(0.0);
    for (t, &w) in scores.iter().enumerate() {
        axpy_sealkv_int4_bms(w * inv, &v_cache[t * hb..(t + 1) * hb], out)?;
    }
    Ok(())
}

/// Compact multi-head `SealKV int4_bms` cache for one layer.
#[derive(Debug, Clone)]
pub struct SealKvCache {
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
}

impl SealKvCache {
    /// Create an empty `SealKV` cache for one layer.
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Result<Self, String> {
        if n_kv_heads == 0 || head_dim == 0 || head_dim % SEALKV_GROUP_SIZE != 0 {
            return Err("n_kv_heads must be > 0 and head_dim a positive multiple of 32".to_string());
        }
        Ok(Self {
            n_kv_heads,
            head_dim,
            seq_len: 0,
            k_bytes: Vec::new(),
            v_bytes: Vec::new(),
        })
    }

    /// Append one token's `[n_kv_heads * head_dim]` FP32 K and V vectors directly into `int4_bms`.
    pub fn append(&mut self, k_flat: &[f32], v_flat: &[f32]) -> Result<(), String> {
        let expected = self.n_kv_heads * self.head_dim;
        if k_flat.len() != expected || v_flat.len() != expected {
            return Err(format!("expected k,v len {expected}"));
        }
        let hb = sealkv_head_bytes(self.head_dim);
        let row_bytes = self.n_kv_heads * hb;
        let k_start = self.k_bytes.len();
        let v_start = self.v_bytes.len();
        self.k_bytes.resize(k_start + row_bytes, 0);
        self.v_bytes.resize(v_start + row_bytes, 0);
        for h in 0..self.n_kv_heads {
            let kf = &k_flat[h * self.head_dim..(h + 1) * self.head_dim];
            let vf = &v_flat[h * self.head_dim..(h + 1) * self.head_dim];
            if let Err(e) = pack_sealkv_int4_bms(kf, &mut self.k_bytes[k_start + h * hb..k_start + (h + 1) * hb]) {
                self.k_bytes.truncate(k_start);
                self.v_bytes.truncate(v_start);
                return Err(e);
            }
            if let Err(e) = pack_sealkv_int4_bms(vf, &mut self.v_bytes[v_start + h * hb..v_start + (h + 1) * hb]) {
                self.k_bytes.truncate(k_start);
                self.v_bytes.truncate(v_start);
                return Err(e);
            }
        }
        self.seq_len += 1;
        Ok(())
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.k_bytes.len() + self.v_bytes.len()
    }

    #[inline]
    pub fn k_bytes(&self) -> &[u8] {
        &self.k_bytes
    }

    #[inline]
    pub fn v_bytes(&self) -> &[u8] {
        &self.v_bytes
    }

    /// Exact compression ratio compared to FP32 K+V storage.
    pub fn compression_vs_fp32(&self) -> f64 {
        let fp32 = self.seq_len * self.n_kv_heads * self.head_dim * 2 * 4;
        if self.byte_len() == 0 { 0.0 } else { (fp32 as f64) / (self.byte_len() as f64) }
    }

    /// Truncate cached KV length (used during speculative rollback).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq_len {
            let row_bytes = self.n_kv_heads * sealkv_head_bytes(self.head_dim);
            self.k_bytes.truncate(new_len * row_bytes);
            self.v_bytes.truncate(new_len * row_bytes);
            self.seq_len = new_len;
        }
    }

    /// Replace cache contents with validated raw packed `int4_bms` K and V byte slices.
    pub fn replace_raw(&mut self, seq_len: usize, k_raw: &[u8], v_raw: &[u8]) -> Result<(), String> {
        let expected = seq_len * self.n_kv_heads * sealkv_head_bytes(self.head_dim);
        if k_raw.len() != expected || v_raw.len() != expected {
            return Err(format!(
                "SealKvCache::replace_raw len mismatch: expected {expected} each, got k={} v={}",
                k_raw.len(),
                v_raw.len()
            ));
        }
        self.k_bytes.clear();
        self.v_bytes.clear();
        self.k_bytes.extend_from_slice(k_raw);
        self.v_bytes.extend_from_slice(v_raw);
        self.seq_len = seq_len;
        Ok(())
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_normalish(state: &mut u64) -> f32 {
        // Sum of 6 uniforms approximates N(0, 1) with zero external crates.
        let mut s = 0.0f32;
        for _ in 0..6 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        }
        (s - 3.0) * 1.4142135
    }

    fn rmse_and_cos(a: &[f32], b: &[f32]) -> (f32, f32) {
        let mut se = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xd = x as f64;
            let yd = y as f64;
            let d = xd - yd;
            se += d * d;
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        let rmse = (se / (a.len() as f64)).sqrt() as f32;
        let cos = (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32;
        (rmse, cos)
    }

    #[test]
    fn test_sealkv_layout_and_exact_compression_ratio() {
        assert_eq!(SEALKV_GROUP_BYTES, 20);
        assert_eq!(sealkv_head_bytes(256), 160);
        let fp32 = 256 * 4;
        assert!(((fp32 as f64) / (sealkv_head_bytes(256) as f64) - 6.4).abs() < 1e-9);
        assert_eq!(sealkv_cell_bytes(4, 256), 1280);
    }

    #[test]
    fn test_sealkv_rmse_and_cosine_on_normal_and_outlier_activations() {
        let d = 256usize;
        let mut rng = 0x5EA1_4B56_0000_0001u64;
        let normal: Vec<f32> = (0..d).map(|_| lcg_normalish(&mut rng)).collect();
        let mut outlier = normal.clone();
        // Inject sharp asymmetric channel outliers typical of LLM KV caches.
        outlier[3] = 10.5;
        outlier[67] = -9.2;
        outlier[199] = 12.0;

        for (label, vec_in) in [("normal", &normal), ("outlier", &outlier)] {
            let mut packed = vec![0u8; sealkv_head_bytes(d)];
            let mut recon = vec![0.0f32; d];
            pack_sealkv_int4_bms(vec_in, &mut packed).unwrap();
            unpack_sealkv_int4_bms(&packed, &mut recon).unwrap();
            let (rmse, cos) = rmse_and_cos(vec_in, &recon);
            assert!(cos > 0.995, "{label}: cosine_sim={cos:.6} <= 0.995 (rmse={rmse:.5})");
            assert!(rmse < 0.25, "{label}: rmse={rmse:.5} too high");

            // Direct dot product must match dot with unpacked vector to FP32 tolerance.
            let q: Vec<f32> = (0..d).map(|_| lcg_normalish(&mut rng)).collect();
            let dot_direct = dot_sealkv_int4_bms(&q, &packed).unwrap();
            let dot_ref: f32 = q.iter().zip(&recon).map(|(a, b)| a * b).sum();
            assert!(
                (dot_direct - dot_ref).abs() < 1e-3,
                "{label}: dot mismatch {dot_direct} vs {dot_ref}"
            );
        }
    }

    #[test]
    fn test_sealkv_constant_group_and_attention_cache() {
        let d = 64usize;
        let constant = vec![-3.25f32; d];
        let mut packed = vec![0u8; sealkv_head_bytes(d)];
        let mut out = vec![0.0f32; d];
        pack_sealkv_int4_bms(&constant, &mut packed).unwrap();
        unpack_sealkv_int4_bms(&packed, &mut out).unwrap();
        for &v in &out {
            assert!((v - (-3.25)).abs() < 1e-3);
        }

        let mut cache = SealKvCache::new(2, 128).unwrap();
        let mut rng = 0xABCD_EF01_2345_6789u64;
        for _ in 0..16 {
            let k: Vec<f32> = (0..256).map(|_| lcg_normalish(&mut rng)).collect();
            let v: Vec<f32> = (0..256).map(|_| lcg_normalish(&mut rng)).collect();
            cache.append(&k, &v).unwrap();
        }
        assert_eq!(cache.seq_len(), 16);
        assert!((cache.compression_vs_fp32() - 6.4).abs() < 1e-6);
        cache.truncate(10);
        assert_eq!(cache.seq_len(), 10);

        // Single-head attention reference check against unpacked K/V.
        let hd = 128usize;
        let seq = 12usize;
        let hb = sealkv_head_bytes(hd);
        let mut k_buf = vec![0u8; seq * hb];
        let mut v_buf = vec![0u8; seq * hb];
        let mut k_ref = Vec::new();
        let mut v_ref = Vec::new();
        for t in 0..seq {
            let k: Vec<f32> = (0..hd).map(|_| lcg_normalish(&mut rng)).collect();
            let v: Vec<f32> = (0..hd).map(|_| lcg_normalish(&mut rng)).collect();
            pack_sealkv_int4_bms(&k, &mut k_buf[t * hb..(t + 1) * hb]).unwrap();
            pack_sealkv_int4_bms(&v, &mut v_buf[t * hb..(t + 1) * hb]).unwrap();
            let mut ku = vec![0.0f32; hd];
            let mut vu = vec![0.0f32; hd];
            unpack_sealkv_int4_bms(&k_buf[t * hb..(t + 1) * hb], &mut ku).unwrap();
            unpack_sealkv_int4_bms(&v_buf[t * hb..(t + 1) * hb], &mut vu).unwrap();
            k_ref.push(ku);
            v_ref.push(vu);
        }
        let q: Vec<f32> = (0..hd).map(|_| lcg_normalish(&mut rng)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_q = vec![0.0f32; hd];
        sealkv_attention_decode_ref(&q, &k_buf, &v_buf, seq, hd, scale, &mut attn_q).unwrap();

        let scores: Vec<f32> = k_ref
            .iter()
            .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let den: f32 = scores.iter().map(|s| (s - m).exp()).sum();
        let mut attn_ref = vec![0.0f32; hd];
        for (t, &s) in scores.iter().enumerate() {
            let w = (s - m).exp() / den;
            for i in 0..hd {
                attn_ref[i] += w * v_ref[t][i];
            }
        }
        let (rmse, cos) = rmse_and_cos(&attn_ref, &attn_q);
        assert!(rmse < 1e-4 && cos > 0.99999, "rmse={rmse}, cos={cos}");
    }
}
