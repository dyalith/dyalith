//! Auto-TurboQuant KV Cache Policy (`--kv-mode auto|fp32|k8v4|sealkv4`) and
//! Compressed Host-Backed KV Layer Store (`SealKV int4_bms` & `K8V4 FWHT`).
//!
//! Automatically selects compressed KV caching (`SealKv4` `6.40x` or `K8v4` `5.02x` vs FP32)
//! on `<= 16 GiB` GPUs (GTX 1070 8 GB, P106-100 6 GB, P104-100 8 GB, GTX 980 Ti 6 GB,
//! GTX 1080 Ti 11 GB, Tesla P100 12/16 GB, RTX 5080 16 GB) and on larger GPUs whenever
//! uncompressed FP32 KV would exceed `60%` of post-weight VRAM headroom.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

pub use dyalith_spec::kv_layout::{EmbdMmapMode, KvCacheMode};

use crate::k8v4::{
    axpy_q4_0_raw, dot_f32_k8_head, fwht_inverse_inplace, k8_head_bytes, k8v4_cell_bytes,
    quantize_k8_head, quantize_v4_fwht_head, v4_head_bytes, K8_GROUP_SIZE, K8V4_WHT_SEED,
    V4_GROUP_SIZE,
};
use crate::sealkv::{
    axpy_sealkv_int4_bms, dot_sealkv_int4_bms, sealkv_cell_bytes, SealKvCache, SEALKV_GROUP_SIZE,
};

/// Inclusive VRAM threshold (`16 GiB`) at or below which `--kv-mode auto` always enables
/// compressed TurboQuant KV (`SealKV int4_bms` by default) to preserve precious VRAM for context.
pub const AUTO_TURBOQUANT_VRAM_LIMIT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Maximum share (`60%`) of post-weight remaining VRAM that `FP32` (or `K8v4`) KV is allowed to
/// consume on `> 16 GiB` cards before `--kv-mode auto` automatically escalates compression.
pub const FP32_VRAM_BUDGET_FRACTION_PCT: u64 = 60;

/// Inclusive VRAM threshold (`16 GiB`) at or below which `--embd-mmap auto` keeps embeddings
/// on disk via read-only `mmap`.
pub const AUTO_EMBD_MMAP_VRAM_LIMIT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Tight-headroom threshold (`85%` of usable VRAM) above which `--embd-mmap auto` offloads
/// embeddings to disk even on `> 16 GiB` cards.
pub const AUTO_EMBD_MMAP_PRESSURE_PCT: u64 = 85;

/// Deterministic zero-VRAM disk `mmap` embedding policy returned by [`resolve_embd_mmap_policy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEmbdPlan {
    pub enabled: bool,
    pub mode: EmbdMmapMode,
    pub saved_vram_bytes: u64,
    pub reason: String,
}

impl ResolvedEmbdPlan {
    /// Startup log summary matching project format, e.g.
    /// `Embd=disk-mmap (auto: saved 1.02 GiB VRAM)`.
    pub fn format_log_line(&self) -> String {
        let gib = (self.saved_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        if self.enabled {
            format!("Embd=disk-mmap ({}: saved {gib:.2} GiB VRAM)", self.reason)
        } else {
            format!("Embd=resident ({}, {gib:.2} GiB)", self.reason)
        }
    }
}

/// Resolve whether `token_embd.weight` should be kept on disk via POSIX `mmap` (`--embd-mmap auto|on|off`).
pub fn resolve_embd_mmap_policy(
    requested: EmbdMmapMode,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    non_embd_weights_bytes: u64,
    embd_bytes: u64,
    kv_budget_bytes: u64,
) -> ResolvedEmbdPlan {
    let base_vram = if free_vram_bytes > 0 {
        free_vram_bytes.min(total_vram_bytes)
    } else {
        total_vram_bytes
    };
    let pressure_cap = base_vram.saturating_mul(AUTO_EMBD_MMAP_PRESSURE_PCT) / 100;
    let total_need = non_embd_weights_bytes
        .saturating_add(embd_bytes)
        .saturating_add(kv_budget_bytes);

    match requested {
        EmbdMmapMode::On => ResolvedEmbdPlan {
            enabled: true,
            mode: EmbdMmapMode::On,
            saved_vram_bytes: embd_bytes,
            reason: "explicit --embd-mmap on".to_string(),
        },
        EmbdMmapMode::Off => ResolvedEmbdPlan {
            enabled: false,
            mode: EmbdMmapMode::Off,
            saved_vram_bytes: embd_bytes,
            reason: "explicit --embd-mmap off".to_string(),
        },
        EmbdMmapMode::Auto => {
            if total_vram_bytes <= AUTO_EMBD_MMAP_VRAM_LIMIT_BYTES {
                ResolvedEmbdPlan {
                    enabled: true,
                    mode: EmbdMmapMode::Auto,
                    saved_vram_bytes: embd_bytes,
                    reason: "auto".to_string(),
                }
            } else if total_need > pressure_cap {
                ResolvedEmbdPlan {
                    enabled: true,
                    mode: EmbdMmapMode::Auto,
                    saved_vram_bytes: embd_bytes,
                    reason: "auto: VRAM tight".to_string(),
                }
            } else {
                ResolvedEmbdPlan {
                    enabled: false,
                    mode: EmbdMmapMode::Auto,
                    saved_vram_bytes: embd_bytes,
                    reason: "auto: headroom ok".to_string(),
                }
            }
        }
    }
}

/// Deterministic KV cache allocation plan returned by [`resolve_kv_cache_mode`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedKvPlan {
    /// Effective concrete KV storage mode (never [`KvCacheMode::Auto`]).
    pub effective_mode: KvCacheMode,
    /// Human-readable reason explaining why this mode was chosen.
    pub reason: String,
    /// Exact bytes stored per logical token position per GPU across all full-attention layers.
    pub kv_bytes_per_token_per_gpu: usize,
    /// Maximum context length supported by post-weight VRAM headroom in `effective_mode`.
    pub max_supported_seq: usize,
    /// Compression factor versus uncompressed FP32 K/V (`1.0`, `~5.02`, or `6.40`).
    pub compression_ratio: f64,
}

impl ResolvedKvPlan {
    /// Total bytes required by this KV plan for `seq` tokens per GPU.
    #[inline]
    pub const fn kv_bytes_for_seq(&self, seq: usize) -> u64 {
        (seq as u64).saturating_mul(self.kv_bytes_per_token_per_gpu as u64)
    }

    /// Startup log summary, e.g.
    /// `KV=SealKV4-int4_bms (auto: 8.0 GiB card, 6.40x vs FP32, max_seq=131072)`.
    pub fn format_log_line(&self, total_vram_bytes: u64) -> String {
        let gib = (total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        format!(
            "KV={} ({}, {gib:.1} GiB card, {:.2}x vs FP32, max_seq={})",
            self.effective_mode.display_label(),
            self.reason,
            self.compression_ratio,
            self.max_supported_seq,
        )
    }
}

#[inline]
const fn fp32_cell_bytes(kv_heads_per_gpu: usize, head_dim: usize) -> usize {
    kv_heads_per_gpu * head_dim * 2 * 4
}

#[inline]
const fn supports_sealkv4(head_dim: usize) -> bool {
    head_dim >= SEALKV_GROUP_SIZE && head_dim % SEALKV_GROUP_SIZE == 0
}

#[inline]
const fn supports_k8v4(head_dim: usize) -> bool {
    head_dim >= K8_GROUP_SIZE
        && head_dim >= V4_GROUP_SIZE
        && head_dim % K8_GROUP_SIZE == 0
        && head_dim.is_power_of_two()
}

fn bytes_per_token_for_mode(
    mode: KvCacheMode,
    full_attn_layers: usize,
    kv_heads_per_gpu: usize,
    head_dim: usize,
) -> usize {
    let per_layer = match mode {
        KvCacheMode::Fp32 | KvCacheMode::Auto => fp32_cell_bytes(kv_heads_per_gpu, head_dim),
        KvCacheMode::K8v4 => k8v4_cell_bytes(kv_heads_per_gpu, head_dim),
        KvCacheMode::SealKv4 => sealkv_cell_bytes(kv_heads_per_gpu, head_dim),
    };
    full_attn_layers.saturating_mul(per_layer)
}

fn compute_reserve_bytes(total_vram_bytes: u64) -> u64 {
    let mib = 1024u64 * 1024;
    let nominal = if total_vram_bytes <= 8 * 1024 * mib {
        512 * mib
    } else if total_vram_bytes <= AUTO_TURBOQUANT_VRAM_LIMIT_BYTES {
        768 * mib
    } else {
        1024 * mib
    };
    nominal.min(total_vram_bytes / 10)
}

fn max_seq_for_budget(remaining_bytes: u64, bytes_per_tok: usize, requested_max_seq: usize) -> usize {
    if bytes_per_tok == 0 {
        return requested_max_seq.max(1);
    }
    let raw = (remaining_bytes / bytes_per_tok as u64) as usize;
    if raw >= 1024 {
        raw & !1023
    } else {
        raw
    }
}

/// Deterministically resolve the effective KV cache mode and supported sequence budget.
///
/// - When `requested == KvCacheMode::Auto`:
///   - `total_vram_bytes <= 16 GiB` → picks [`KvCacheMode::SealKv4`] (`6.40x` vs FP32, falls back to
///     [`KvCacheMode::K8v4`] or [`KvCacheMode::Fp32`] only if `head_dim` is not group-aligned).
///   - `total_vram_bytes > 16 GiB`:
///     - keeps [`KvCacheMode::Fp32`] when FP32 KV for `max_seq` uses `<= 60%` of post-weight VRAM;
///     - otherwise picks [`KvCacheMode::K8v4`] (`~5.02x`, INT8 keys) if it fits in `<= 60%`;
///     - otherwise picks [`KvCacheMode::SealKv4`] (`6.40x`).
/// - Explicit `Fp32`, `K8v4`, or `SealKv4` requests are always honored (falling back only if
///   `head_dim` fails alignment requirements).
#[allow(clippy::too_many_arguments)]
pub fn resolve_kv_cache_mode(
    requested: KvCacheMode,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    weights_bytes: u64,
    full_attn_layers: usize,
    kv_heads_per_gpu: usize,
    head_dim: usize,
    max_seq: usize,
) -> ResolvedKvPlan {
    let base_vram = if free_vram_bytes > 0 {
        free_vram_bytes.min(total_vram_bytes)
    } else {
        total_vram_bytes
    };
    let reserve_bytes = compute_reserve_bytes(total_vram_bytes);
    let remaining_bytes = base_vram
        .saturating_sub(weights_bytes)
        .saturating_sub(reserve_bytes);
    let budget_60 = remaining_bytes.saturating_mul(FP32_VRAM_BUDGET_FRACTION_PCT) / 100;

    let fp32_bpt = bytes_per_token_for_mode(KvCacheMode::Fp32, full_attn_layers, kv_heads_per_gpu, head_dim);
    let k8v4_bpt = if supports_k8v4(head_dim) {
        bytes_per_token_for_mode(KvCacheMode::K8v4, full_attn_layers, kv_heads_per_gpu, head_dim)
    } else {
        0
    };
    let seal_bpt = if supports_sealkv4(head_dim) {
        bytes_per_token_for_mode(KvCacheMode::SealKv4, full_attn_layers, kv_heads_per_gpu, head_dim)
    } else {
        0
    };

    let req_fp32_bytes = (max_seq as u64).saturating_mul(fp32_bpt as u64);
    let req_k8v4_bytes = (max_seq as u64).saturating_mul(k8v4_bpt as u64);

    let (effective_mode, reason) = match requested {
        KvCacheMode::Fp32 => (KvCacheMode::Fp32, "explicit --kv-mode fp32".to_string()),
        KvCacheMode::K8v4 => {
            if supports_k8v4(head_dim) {
                (KvCacheMode::K8v4, "explicit --kv-mode k8v4".to_string())
            } else if supports_sealkv4(head_dim) {
                (
                    KvCacheMode::SealKv4,
                    format!("explicit k8v4 unsupported for head_dim={head_dim}; fallback to sealkv4"),
                )
            } else {
                (
                    KvCacheMode::Fp32,
                    format!("explicit k8v4 unsupported for head_dim={head_dim}; fallback to fp32"),
                )
            }
        }
        KvCacheMode::SealKv4 => {
            if supports_sealkv4(head_dim) {
                (KvCacheMode::SealKv4, "explicit --kv-mode sealkv4".to_string())
            } else if supports_k8v4(head_dim) {
                (
                    KvCacheMode::K8v4,
                    format!("explicit sealkv4 unsupported for head_dim={head_dim}; fallback to k8v4"),
                )
            } else {
                (
                    KvCacheMode::Fp32,
                    format!("explicit sealkv4 unsupported for head_dim={head_dim}; fallback to fp32"),
                )
            }
        }
        KvCacheMode::Auto => {
            if total_vram_bytes <= AUTO_TURBOQUANT_VRAM_LIMIT_BYTES {
                if supports_sealkv4(head_dim) {
                    (
                        KvCacheMode::SealKv4,
                        "auto: <=16 GiB VRAM".to_string(),
                    )
                } else if supports_k8v4(head_dim) {
                    (
                        KvCacheMode::K8v4,
                        "auto: <=16 GiB VRAM (k8v4 fallback)".to_string(),
                    )
                } else {
                    (
                        KvCacheMode::Fp32,
                        format!("auto: head_dim={head_dim} not group-aligned for TurboQuant"),
                    )
                }
            } else if req_fp32_bytes <= budget_60 {
                (
                    KvCacheMode::Fp32,
                    "auto: FP32 KV fits <=60% of free VRAM".to_string(),
                )
            } else if supports_k8v4(head_dim) && req_k8v4_bytes <= budget_60 {
                (
                    KvCacheMode::K8v4,
                    "auto: FP32 >60% free VRAM, K8V4 fits <=60%".to_string(),
                )
            } else if supports_sealkv4(head_dim) {
                (
                    KvCacheMode::SealKv4,
                    "auto: FP32/K8V4 >60% free VRAM, escalated to SealKV4".to_string(),
                )
            } else {
                (
                    KvCacheMode::Fp32,
                    format!("auto: head_dim={head_dim} not group-aligned for TurboQuant"),
                )
            }
        }
    };

    let kv_bytes_per_token_per_gpu = match effective_mode {
        KvCacheMode::Fp32 | KvCacheMode::Auto => fp32_bpt,
        KvCacheMode::K8v4 => k8v4_bpt,
        KvCacheMode::SealKv4 => seal_bpt,
    };
    let compression_ratio = if kv_bytes_per_token_per_gpu > 0 {
        (fp32_bpt as f64) / (kv_bytes_per_token_per_gpu as f64)
    } else {
        1.0
    };
    let max_supported_seq = max_seq_for_budget(remaining_bytes, kv_bytes_per_token_per_gpu, max_seq);

    ResolvedKvPlan {
        effective_mode,
        reason,
        kv_bytes_per_token_per_gpu,
        max_supported_seq,
        compression_ratio,
    }
}

/// Real host-backed compressed KV cache for one full-attention layer (`SealKv4` or `K8v4`).
///
/// Used directly on Maxwell/Pascal (`qwen35_pascal.rs`) and non-`d=256`/Blackwell/`K8v4`
/// paths in `dense_gqa_engine.rs` so compressed KV genuinely eliminates gigabytes of FP32 KV
/// allocations from VRAM on small GPUs while maintaining exact group-quantized attention math.
#[derive(Debug, Clone)]
pub enum CompressedKvLayerStore {
    /// Asymmetric `SealKV int4_bms` (`20 B` per 32 elems, `6.40x` vs FP32).
    SealKv4(SealKvCache),
    /// TurboQuant `K8V4` (`INT8` per-64 keys + FWHT-rotated `Q4_0` per-32 values, `~5.02x` vs FP32).
    K8v4 {
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        wht_scratch: Vec<f32>,
    },
}

impl CompressedKvLayerStore {
    /// Construct an empty compressed KV store for one layer (`SealKv4` or `K8v4`).
    pub fn new(mode: KvCacheMode, n_kv_heads: usize, head_dim: usize) -> Result<Self, String> {
        match mode {
            KvCacheMode::SealKv4 => Ok(Self::SealKv4(SealKvCache::new(n_kv_heads, head_dim)?)),
            KvCacheMode::K8v4 => {
                if n_kv_heads == 0 || !supports_k8v4(head_dim) {
                    return Err(format!(
                        "K8v4 requires n_kv_heads > 0 and power-of-two head_dim >= 64 (got n_kv={n_kv_heads}, d={head_dim})"
                    ));
                }
                Ok(Self::K8v4 {
                    n_kv_heads,
                    head_dim,
                    seq_len: 0,
                    k_bytes: Vec::new(),
                    v_bytes: Vec::new(),
                    wht_scratch: vec![0.0f32; head_dim],
                })
            }
            other => Err(format!(
                "CompressedKvLayerStore requires SealKv4 or K8v4, got {:?}",
                other
            )),
        }
    }

    #[inline]
    pub fn mode(&self) -> KvCacheMode {
        match self {
            Self::SealKv4(_) => KvCacheMode::SealKv4,
            Self::K8v4 { .. } => KvCacheMode::K8v4,
        }
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        match self {
            Self::SealKv4(c) => c.seq_len(),
            Self::K8v4 { seq_len, .. } => *seq_len,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::SealKv4(c) => c.byte_len(),
            Self::K8v4 { k_bytes, v_bytes, .. } => k_bytes.len() + v_bytes.len(),
        }
    }

    pub fn compression_vs_fp32(&self) -> f64 {
        match self {
            Self::SealKv4(c) => c.compression_vs_fp32(),
            Self::K8v4 { n_kv_heads, head_dim, seq_len, .. } => {
                let fp32 = (*seq_len) * (*n_kv_heads) * (*head_dim) * 2 * 4;
                if self.byte_len() == 0 {
                    0.0
                } else {
                    (fp32 as f64) / (self.byte_len() as f64)
                }
            }
        }
    }

    /// Append one token's `[n_kv_heads * head_dim]` FP32 K and V vectors into compressed storage.
    pub fn append(&mut self, k_flat: &[f32], v_flat: &[f32]) -> Result<(), String> {
        match self {
            Self::SealKv4(c) => c.append(k_flat, v_flat),
            Self::K8v4 {
                n_kv_heads,
                head_dim,
                seq_len,
                k_bytes,
                v_bytes,
                wht_scratch,
            } => {
                let expected = (*n_kv_heads) * (*head_dim);
                if k_flat.len() != expected || v_flat.len() != expected {
                    return Err(format!("expected k,v len {expected}"));
                }
                let kb = k8_head_bytes(*head_dim);
                let vb = v4_head_bytes(*head_dim);
                let k_start = k_bytes.len();
                let v_start = v_bytes.len();
                k_bytes.resize(k_start + (*n_kv_heads) * kb, 0);
                v_bytes.resize(v_start + (*n_kv_heads) * vb, 0);
                for h in 0..*n_kv_heads {
                    let kf = &k_flat[h * (*head_dim)..(h + 1) * (*head_dim)];
                    let vf = &v_flat[h * (*head_dim)..(h + 1) * (*head_dim)];
                    quantize_k8_head(kf, &mut k_bytes[k_start + h * kb..k_start + (h + 1) * kb]);
                    quantize_v4_fwht_head(
                        vf,
                        &mut v_bytes[v_start + h * vb..v_start + (h + 1) * vb],
                        K8V4_WHT_SEED,
                        wht_scratch,
                    );
                }
                *seq_len += 1;
                Ok(())
            }
        }
    }

    /// Clear all stored tokens while retaining allocated capacity for reuse.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Truncate cached KV length (used on rollback or reset).
    pub fn truncate(&mut self, new_len: usize) {
        match self {
            Self::SealKv4(c) => c.truncate(new_len),
            Self::K8v4 {
                n_kv_heads,
                head_dim,
                seq_len,
                k_bytes,
                v_bytes,
                ..
            } => {
                if new_len < *seq_len {
                    k_bytes.truncate(new_len * (*n_kv_heads) * k8_head_bytes(*head_dim));
                    v_bytes.truncate(new_len * (*n_kv_heads) * v4_head_bytes(*head_dim));
                    *seq_len = new_len;
                }
            }
        }
    }

    /// Export raw packed `[K || V]` bytes for prefix-cache snapshots.
    pub fn export_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        match self {
            Self::SealKv4(c) => {
                out.extend_from_slice(c.k_bytes());
                out.extend_from_slice(c.v_bytes());
            }
            Self::K8v4 { k_bytes, v_bytes, .. } => {
                out.extend_from_slice(k_bytes);
                out.extend_from_slice(v_bytes);
            }
        }
        out
    }

    /// Import raw packed `[K || V]` bytes produced by [`Self::export_bytes`].
    pub fn import_bytes(&mut self, seq_len: usize, data: &[u8]) -> Result<(), String> {
        match self {
            Self::SealKv4(c) => {
                let half = seq_len
                    .checked_mul(c.n_kv_heads())
                    .and_then(|x| x.checked_mul(crate::sealkv::sealkv_head_bytes(c.head_dim())))
                    .ok_or_else(|| "SealKv4 import size overflow".to_string())?;
                if data.len() != half * 2 {
                    return Err(format!(
                        "SealKv4 import len mismatch: expected {}, got {}",
                        half * 2,
                        data.len()
                    ));
                }
                c.replace_raw(seq_len, &data[..half], &data[half..])
            }
            Self::K8v4 {
                n_kv_heads,
                head_dim,
                seq_len: sl,
                k_bytes,
                v_bytes,
                ..
            } => {
                let k_len = seq_len * (*n_kv_heads) * k8_head_bytes(*head_dim);
                let v_len = seq_len * (*n_kv_heads) * v4_head_bytes(*head_dim);
                if data.len() != k_len + v_len {
                    return Err(format!(
                        "K8v4 import len mismatch: expected {}, got {}",
                        k_len + v_len,
                        data.len()
                    ));
                }
                k_bytes.clear();
                v_bytes.clear();
                k_bytes.extend_from_slice(&data[..k_len]);
                v_bytes.extend_from_slice(&data[k_len..]);
                *sl = seq_len;
                Ok(())
            }
        }
    }

    /// Run single-token multi-head GQA decode attention directly over compressed storage.
    ///
    /// - `q_all`: `[n_q_heads * head_dim]` rotated/normed query heads.
    /// - `gate_interleaved`: optional `(q_full, stride)` where head `h`'s sigmoid gate lies at
    ///   `q_full[h * stride + head_dim .. h * stride + 2 * head_dim]` (Qwen3.5 gated GQA).
    /// - `out`: `[n_q_heads * head_dim]` output buffer.
    pub fn decode_attention_gqa(
        &self,
        q_all: &[f32],
        n_q_heads: usize,
        gqa_ratio: usize,
        scale: f32,
        gate_interleaved: Option<(&[f32], usize)>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (n_kv_heads, head_dim, seq_len) = match self {
            Self::SealKv4(c) => (c.n_kv_heads(), c.head_dim(), c.seq_len()),
            Self::K8v4 { n_kv_heads, head_dim, seq_len, .. } => (*n_kv_heads, *head_dim, *seq_len),
        };
        if n_q_heads == 0 || gqa_ratio == 0 || head_dim == 0 {
            return Err("invalid GQA geometry".to_string());
        }
        let q_len = n_q_heads * head_dim;
        if q_all.len() != q_len || out.len() != q_len {
            return Err(format!("expected q_all,out len {q_len}"));
        }
        if seq_len == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let mut scores = vec![0.0f32; seq_len];
        let mut head_acc = vec![0.0f32; head_dim];

        match self {
            Self::SealKv4(cache) => {
                let hb = crate::sealkv::sealkv_head_bytes(head_dim);
                let row_bytes = n_kv_heads * hb;
                let k_all = cache.k_bytes();
                let v_all = cache.v_bytes();
                if k_all.len() < seq_len * row_bytes || v_all.len() < seq_len * row_bytes {
                    return Err("SealKv4 cache shorter than expected".to_string());
                }
                for h in 0..n_q_heads {
                    let kvh = h / gqa_ratio;
                    if kvh >= n_kv_heads {
                        return Err(format!("kvh={kvh} >= n_kv_heads={n_kv_heads}"));
                    }
                    let q = &q_all[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let off = t * row_bytes + kvh * hb;
                        let s = dot_sealkv_int4_bms(q, &k_all[off..off + hb])? * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    head_acc.fill(0.0);
                    for (t, &w) in scores.iter().enumerate() {
                        let off = t * row_bytes + kvh * hb;
                        axpy_sealkv_int4_bms(w * inv, &v_all[off..off + hb], &mut head_acc)?;
                    }
                    apply_optional_gate(&mut head_acc, h, head_dim, gate_interleaved);
                    out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&head_acc);
                }
            }
            Self::K8v4 { k_bytes, v_bytes, .. } => {
                let kb = k8_head_bytes(head_dim);
                let vb = v4_head_bytes(head_dim);
                let k_row = n_kv_heads * kb;
                let v_row = n_kv_heads * vb;
                for h in 0..n_q_heads {
                    let kvh = h / gqa_ratio;
                    if kvh >= n_kv_heads {
                        return Err(format!("kvh={kvh} >= n_kv_heads={n_kv_heads}"));
                    }
                    let q = &q_all[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let off = t * k_row + kvh * kb;
                        let s = dot_f32_k8_head(q, &k_bytes[off..off + kb]) * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    head_acc.fill(0.0);
                    for (t, &w) in scores.iter().enumerate() {
                        let off = t * v_row + kvh * vb;
                        axpy_q4_0_raw(w * inv, &v_bytes[off..off + vb], &mut head_acc);
                    }
                    // Apply inverse FWHT ONCE after linear accumulation!
                    fwht_inverse_inplace(&mut head_acc, K8V4_WHT_SEED);
                    apply_optional_gate(&mut head_acc, h, head_dim, gate_interleaved);
                    out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&head_acc);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn apply_optional_gate(
    head_acc: &mut [f32],
    head_idx: usize,
    head_dim: usize,
    gate_interleaved: Option<(&[f32], usize)>,
) {
    if let Some((q_full, stride)) = gate_interleaved {
        let g_off = head_idx * stride + head_dim;
        if g_off + head_dim <= q_full.len() {
            for (o, &g) in head_acc.iter_mut().zip(&q_full[g_off..g_off + head_dim]) {
                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                *o *= sig;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn lcg_normalish(state: &mut u64) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..6 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        }
        (s - 3.0) * 1.4142135
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn test_cli_parse_kv_cache_mode() {
        assert_eq!(KvCacheMode::default(), KvCacheMode::Auto);
        assert_eq!(KvCacheMode::parse("auto").unwrap(), KvCacheMode::Auto);
        assert_eq!(KvCacheMode::parse("FP32").unwrap(), KvCacheMode::Fp32);
        assert_eq!(KvCacheMode::parse("f32").unwrap(), KvCacheMode::Fp32);
        assert_eq!(KvCacheMode::parse("k8v4").unwrap(), KvCacheMode::K8v4);
        assert_eq!(KvCacheMode::parse("k8v4-fwht").unwrap(), KvCacheMode::K8v4);
        assert_eq!(KvCacheMode::parse("sealkv4").unwrap(), KvCacheMode::SealKv4);
        assert_eq!(KvCacheMode::parse("int4_bms").unwrap(), KvCacheMode::SealKv4);
        assert!(KvCacheMode::parse("bogus").is_err());
    }

    #[test]
    fn test_gtx1070_8gb_qwen35_9b_auto_sealkv4_high_ctx() {
        // Qwen3.5-9B Q4_K_M (~5.4 GiB): 32 layers -> 8 full-attn, kv_heads=4, head_dim=256.
        let plan = resolve_kv_cache_mode(
            KvCacheMode::Auto,
            8 * GIB,
            8 * GIB,
            (5.4 * GIB as f64) as u64,
            8,
            4,
            256,
            131_072,
        );
        assert_eq!(plan.effective_mode, KvCacheMode::SealKv4);
        assert!((plan.compression_ratio - 6.4).abs() < 1e-6);
        assert_eq!(plan.kv_bytes_per_token_per_gpu, 10_240);
        assert!(plan.max_supported_seq >= 131_072, "got max_seq={}", plan.max_supported_seq);
        let log = plan.format_log_line(8 * GIB);
        assert!(log.contains("SealKV4-int4_bms") && log.contains("6.40x") && log.contains("8.0 GiB"));
    }

    #[test]
    fn test_gtx1070_8gb_dense_gqa_8b_fits_64k_for_hermes() {
        // Llama-3.1-8B / Dense GQA 8B Q4_K_M (~4.9 GiB): 32 full-attn, kv_heads=8, head_dim=128.
        let plan = resolve_kv_cache_mode(
            KvCacheMode::Auto,
            8 * GIB,
            8 * GIB,
            (4.9 * GIB as f64) as u64,
            32,
            8,
            128,
            65_536,
        );
        assert_eq!(plan.effective_mode, KvCacheMode::SealKv4);
        assert!((plan.compression_ratio - 6.4).abs() < 1e-6);
        assert!(
            plan.max_supported_seq >= 65_536,
            "Dense GQA 8B on GTX 1070 8 GB must fit >=64K for Hermes, got {}",
            plan.max_supported_seq
        );
    }

    #[test]
    fn test_all_sub_16gb_cards_auto_select_sealkv4() {
        let profiles = [
            ("Tesla P106-100 6GB + Qwen3.5-4B", 6 * GIB, (2.6 * GIB as f64) as u64, 8, 4, 256),
            ("GTX 980 Ti 6GB + Qwen3.5-4B", 6 * GIB, (2.6 * GIB as f64) as u64, 8, 4, 256),
            ("P104-100 8GB + Qwen3.5-9B", 8 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256),
            ("GTX 1080 Ti 11GB + Qwen3.5-9B", 11 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256),
            ("Tesla P100 12GB + Qwen3.5-9B", 12 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256),
            ("Tesla P100 16GB + Qwen3.5-9B", 16 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256),
            ("RTX 5080 16GB + Qwen3.5-9B", 16 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256),
        ];
        for (name, total, weights, layers, nkv, hd) in profiles {
            let plan = resolve_kv_cache_mode(KvCacheMode::Auto, total, total, weights, layers, nkv, hd, 32_768);
            assert_eq!(plan.effective_mode, KvCacheMode::SealKv4, "{name} should pick SealKv4");
            assert!((plan.compression_ratio - 6.4).abs() < 1e-6, "{name}");
            assert!(plan.max_supported_seq >= 65_536, "{name}: max_seq={}", plan.max_supported_seq);
        }
    }

    #[test]
    fn test_tesla_p40_m40_24gb_qwen38_27b_tiers() {
        // Qwen3.8-27B Q4_K_M (~16.5 GiB): 64 layers -> 16 full-attn, kv_heads=4, head_dim=256.
        // Remaining = 24 - 16.5 - 1.0 = 6.5 GiB, 60% = 3.9 GiB.
        let p_short = resolve_kv_cache_mode(
            KvCacheMode::Auto, 24 * GIB, 24 * GIB, (16.5 * GIB as f64) as u64, 16, 4, 256, 16_384,
        );
        assert_eq!(p_short.effective_mode, KvCacheMode::Fp32);

        let p_med = resolve_kv_cache_mode(
            KvCacheMode::Auto, 24 * GIB, 24 * GIB, (16.5 * GIB as f64) as u64, 16, 4, 256, 131_072,
        );
        assert_eq!(p_med.effective_mode, KvCacheMode::K8v4);
        assert!((p_med.compression_ratio - (2048.0 / 408.0)).abs() < 1e-6);

        let p_long = resolve_kv_cache_mode(
            KvCacheMode::Auto, 24 * GIB, 24 * GIB, (16.5 * GIB as f64) as u64, 16, 4, 256, 262_144,
        );
        assert_eq!(p_long.effective_mode, KvCacheMode::SealKv4);
        assert!((p_long.compression_ratio - 6.4).abs() < 1e-6);
    }

    #[test]
    fn test_1x_v100_32gb_and_4x_v100_128gb_profiles() {
        // 1x V100 32 GB + Qwen3.5-9B (5.4 GiB) -> FP32 at 32K, K8v4/SealKv4 at 1M!
        let v1_short = resolve_kv_cache_mode(
            KvCacheMode::Auto, 32 * GIB, 32 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256, 32_768,
        );
        assert_eq!(v1_short.effective_mode, KvCacheMode::Fp32);
        let v1_1m = resolve_kv_cache_mode(
            KvCacheMode::Auto, 32 * GIB, 32 * GIB, (5.4 * GIB as f64) as u64, 8, 4, 256, 1_048_576,
        );
        assert!(matches!(v1_1m.effective_mode, KvCacheMode::K8v4 | KvCacheMode::SealKv4));

        // 4x V100 128 GB (per-card 32 GiB, TP=4 -> kv_heads_per_gpu=1, weights/GPU ~3.6 GiB for 27B).
        let v4_256k = resolve_kv_cache_mode(
            KvCacheMode::Auto, 32 * GIB, 32 * GIB, (3.6 * GIB as f64) as u64, 16, 1, 256, 262_144,
        );
        assert_eq!(v4_256k.effective_mode, KvCacheMode::Fp32);
        // Aggregate 128 GiB check at 1M context on 4x V100.
        let v4_1m = resolve_kv_cache_mode(
            KvCacheMode::Auto, 128 * GIB, 128 * GIB, (14.4 * GIB as f64) as u64, 16, 4, 256, 1_048_576,
        );
        assert!(matches!(v4_1m.effective_mode, KvCacheMode::K8v4 | KvCacheMode::SealKv4));
    }

    #[test]
    fn test_explicit_overrides_and_unaligned_head_dim_fallback() {
        let forced_fp32 = resolve_kv_cache_mode(KvCacheMode::Fp32, 8 * GIB, 8 * GIB, 5 * GIB, 8, 4, 256, 8192);
        assert_eq!(forced_fp32.effective_mode, KvCacheMode::Fp32);
        let forced_k8v4 = resolve_kv_cache_mode(KvCacheMode::K8v4, 32 * GIB, 32 * GIB, 5 * GIB, 8, 4, 256, 8192);
        assert_eq!(forced_k8v4.effective_mode, KvCacheMode::K8v4);
        let forced_seal = resolve_kv_cache_mode(KvCacheMode::SealKv4, 32 * GIB, 32 * GIB, 5 * GIB, 8, 4, 256, 8192);
        assert_eq!(forced_seal.effective_mode, KvCacheMode::SealKv4);

        let odd = resolve_kv_cache_mode(KvCacheMode::Auto, 8 * GIB, 8 * GIB, 4 * GIB, 8, 4, 96, 8192);
        assert_eq!(odd.effective_mode, KvCacheMode::SealKv4); // 96 % 32 == 0
        let k8_odd = resolve_kv_cache_mode(KvCacheMode::K8v4, 8 * GIB, 8 * GIB, 4 * GIB, 8, 4, 96, 8192);
        assert_eq!(k8_odd.effective_mode, KvCacheMode::SealKv4); // falls back cleanly
        let unaligned = resolve_kv_cache_mode(KvCacheMode::Auto, 8 * GIB, 8 * GIB, 4 * GIB, 8, 4, 80, 8192);
        assert_eq!(unaligned.effective_mode, KvCacheMode::Fp32);
    }

    #[test]
    fn test_compressed_kv_layer_store_sealkv4_and_k8v4_attention_accuracy() {
        let n_kv = 2usize;
        let gqa = 2usize;
        let n_q = n_kv * gqa;
        let hd = 128usize;
        let seq = 16usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;

        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut seal_store = CompressedKvLayerStore::new(KvCacheMode::SealKv4, n_kv, hd).unwrap();
        let mut k8v4_store = CompressedKvLayerStore::new(KvCacheMode::K8v4, n_kv, hd).unwrap();
        for _ in 0..seq {
            let k: Vec<f32> = (0..n_kv * hd).map(|_| lcg_normalish(&mut rng)).collect();
            let v: Vec<f32> = (0..n_kv * hd).map(|_| lcg_normalish(&mut rng)).collect();
            seal_store.append(&k, &v).unwrap();
            k8v4_store.append(&k, &v).unwrap();
            ks.push(k);
            vs.push(v);
        }
        assert!((seal_store.compression_vs_fp32() - 6.4).abs() < 1e-6);
        assert!((k8v4_store.compression_vs_fp32() - (1024.0 / 204.0)).abs() < 1e-6);

        let q: Vec<f32> = (0..n_q * hd).map(|_| lcg_normalish(&mut rng)).collect();
        let mut q_full = vec![0.0f32; n_q * hd * 2];
        for h in 0..n_q {
            q_full[h * hd * 2..h * hd * 2 + hd].copy_from_slice(&q[h * hd..(h + 1) * hd]);
            for i in 0..hd {
                q_full[h * hd * 2 + hd + i] = lcg_normalish(&mut rng);
            }
        }

        // Exact FP32 gated GQA reference
        let mut ref_out = vec![0.0f32; n_q * hd];
        for h in 0..n_q {
            let kvh = h / gqa;
            let qh = &q[h * hd..(h + 1) * hd];
            let scores: Vec<f32> = ks
                .iter()
                .map(|k| {
                    let kh = &k[kvh * hd..(kvh + 1) * hd];
                    qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let den: f32 = scores.iter().map(|s| (s - m).exp()).sum();
            for (t, &s) in scores.iter().enumerate() {
                let w = (s - m).exp() / den;
                let vh = &vs[t][kvh * hd..(kvh + 1) * hd];
                for i in 0..hd {
                    ref_out[h * hd + i] += w * vh[i];
                }
            }
            for i in 0..hd {
                let g = q_full[h * hd * 2 + hd + i];
                ref_out[h * hd + i] *= 1.0 / (1.0 + (-g).exp());
            }
        }

        let mut seal_out = vec![0.0f32; n_q * hd];
        let mut k8v4_out = vec![0.0f32; n_q * hd];
        seal_store
            .decode_attention_gqa(&q, n_q, gqa, scale, Some((&q_full, hd * 2)), &mut seal_out)
            .unwrap();
        k8v4_store
            .decode_attention_gqa(&q, n_q, gqa, scale, Some((&q_full, hd * 2)), &mut k8v4_out)
            .unwrap();

        let cos_seal = cosine_sim(&ref_out, &seal_out);
        let cos_k8v4 = cosine_sim(&ref_out, &k8v4_out);
        assert!(cos_seal > 0.985, "SealKv4 cosine={cos_seal}");
        assert!(cos_k8v4 > 0.985, "K8v4 cosine={cos_k8v4}");

        // Truncate/clear & K8v4 export/import roundtrip
        let exported = k8v4_store.export_bytes();
        let mut k8v4_rt = CompressedKvLayerStore::new(KvCacheMode::K8v4, n_kv, hd).unwrap();
        k8v4_rt.import_bytes(seq, &exported).unwrap();
        assert_eq!(k8v4_rt.seq_len(), seq);
        let mut k8v4_out2 = vec![0.0f32; n_q * hd];
        k8v4_rt
            .decode_attention_gqa(&q, n_q, gqa, scale, Some((&q_full, hd * 2)), &mut k8v4_out2)
            .unwrap();
        assert_eq!(k8v4_out, k8v4_out2);

        let seal_exported = seal_store.export_bytes();
        let mut seal_rt = CompressedKvLayerStore::new(KvCacheMode::SealKv4, n_kv, hd).unwrap();
        seal_rt.import_bytes(seq, &seal_exported).unwrap();
        assert_eq!(seal_rt.seq_len(), seq);
        let mut seal_out2 = vec![0.0f32; n_q * hd];
        seal_rt
            .decode_attention_gqa(&q, n_q, gqa, scale, Some((&q_full, hd * 2)), &mut seal_out2)
            .unwrap();
        assert_eq!(seal_out, seal_out2);

        seal_store.truncate(4);
        assert_eq!(seal_store.seq_len(), 4);
        seal_store.clear();
        assert_eq!(seal_store.seq_len(), 0);
    }

    #[test]
    fn test_embd_mmap_policy_auto_on_off_and_log_line() {
        assert_eq!(EmbdMmapMode::default(), EmbdMmapMode::Auto);
        assert_eq!(EmbdMmapMode::parse("auto").unwrap(), EmbdMmapMode::Auto);
        assert_eq!(EmbdMmapMode::parse("on").unwrap(), EmbdMmapMode::On);
        assert_eq!(EmbdMmapMode::parse("off").unwrap(), EmbdMmapMode::Off);
        assert!(EmbdMmapMode::parse("weird").is_err());

        let embd = (1.02 * GIB as f64) as u64;
        // <= 16 GiB cards automatically enable disk-mmap.
        for card_gib in [6u64, 8, 11, 12, 16] {
            let p = resolve_embd_mmap_policy(
                EmbdMmapMode::Auto,
                card_gib * GIB,
                card_gib * GIB,
                4 * GIB,
                embd,
                GIB,
            );
            assert!(p.enabled, "{card_gib} GiB should auto-enable embd-mmap");
            assert_eq!(p.format_log_line(), "Embd=disk-mmap (auto: saved 1.02 GiB VRAM)");
        }
        // > 16 GiB card with comfortable headroom keeps resident.
        let p_big = resolve_embd_mmap_policy(EmbdMmapMode::Auto, 32 * GIB, 32 * GIB, 10 * GIB, embd, 4 * GIB);
        assert!(!p_big.enabled);
        // > 16 GiB card with tight weights + KV automatically enables disk-mmap.
        let p_tight = resolve_embd_mmap_policy(EmbdMmapMode::Auto, 32 * GIB, 32 * GIB, 24 * GIB, embd, 6 * GIB);
        assert!(p_tight.enabled);
        // Explicit overrides always win.
        assert!(resolve_embd_mmap_policy(EmbdMmapMode::On, 32 * GIB, 32 * GIB, 2 * GIB, embd, GIB).enabled);
        assert!(!resolve_embd_mmap_policy(EmbdMmapMode::Off, 6 * GIB, 6 * GIB, 5 * GIB, embd, GIB).enabled);
    }
}
