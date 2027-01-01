//! Shared KV-cache geometry, mode, and format contract for Dyalith.

/// Hard VRAM cap on precomputed GPU RoPE tables (`262,144` positions = `64 MiB` total for win+cmp).
/// Positions `>= ROPE_GPU_TABLE_CAP` (including `1M`, `2M`, `4M+` uncapped contexts!) are computed
/// on the fly with exact dynamic YaRN RoPE scaling without allocating gigabytes of VRAM!
pub const ROPE_GPU_TABLE_CAP: usize = 262_144;

pub const NUM_BACKBONE_LAYERS: usize = 40;
pub const NUM_MTP_LAYERS: usize = 3;
pub const TOTAL_LAYERS: usize = NUM_BACKBONE_LAYERS + NUM_MTP_LAYERS;

pub const HEAD_DIM: usize = 512;
pub const INDEX_HEAD_DIM: usize = 128;
pub const WINDOW_SIZE: usize = 128;
/// Physical sliding-window ring capacity (`1024` slots = `1024 KiB/layer`, `43 MiB/GPU` total).
/// Guarantees `WINDOW_SIZE - 1 + m <= 1024` (ZERO causal overwrite for prefill sub-chunks up to `m = 512`!).
pub const WINDOW_RING_CAP: usize = 1024;
/// Compact live sliding-window ring capacity for concurrent continuous-batch slots `1..4`
/// (`256` slots = `256 KiB/layer`, `10.75 MiB/extra slot` = `32.25 MiB` total for 3 extra slots ->
/// preserves `~6,333` exact MXFP4 expert slots/GPU on 4x 32 GiB `sre-1m` while remaining 100% causal for `m <= 128`!).
pub const WINDOW_RING_CAP_EXTRA: usize = 256;
/// Maximum concurrent active slots in one shared continuous-batching pass (`B <= 4`).
pub const CONT_BATCH_MAX_SLOTS: usize = 4;

pub const KV_SOURCE_RATIOS: [usize; 4] = [2, 2, 2, 1];

/// O(1) GPU VRAM exact-FP16 KV buffer capacity in `TurboQuant` mode (`65,536` logical tokens ->
/// `32,768` slots × 3 ratio-2 banks + `65,536` slots × 1 ratio-1 bank = `160 MiB` KV + `40 MiB` index_k = `200 MiB/GPU`).
/// Keeps 100% of everyday Hermes / SRE sessions up to `64K` tokens on bit-exact FP16 KV (identical to Maya!)
/// while staying strictly O(1) VRAM (`~421 MiB/GPU` at full `4,194,304` context) when spilling to `TurboQuant`.
pub const TQ_GPU_GATHER_SLOTS: usize = 65_536;
/// Extended Tier-1 direct exact-FP16 VRAM KV capacity for `Q2 Maya-S` (`IQ2_XXS`, 2.5% VRAM headroom):
/// `262,144` logical tokens (`131,072` × 3 ratio-2 + `262,144` × 1 ratio-1 = `800 MiB/GPU`), eliminating
/// the `64K -> 256K` TurboQuant gather cliff completely while leaving `~2,880` hot IQ2 expert slots/GPU!
pub const TQ_GPU_GATHER_SLOTS_IQ2: usize = 262_144;

/// Resolve Tier-1 direct exact-FP16 VRAM gather capacity for `KvFormat::TurboQuant`:
/// - `VOLTA_TQ_DIRECT_SLOTS` env override (clamped to `[8_192, ROPE_GPU_TABLE_CAP]`, 8-slot aligned).
/// - `is_iq2 == true` (`Q2 Maya-S`): scales up to `262,144` (`256K`) exact FP16 slots (`800 MiB/GPU`),
///   eliminating the `64K -> 256K` TurboQuant gather cliff with `< 2.5%` VRAM cost!
/// - `is_iq2 == false` (`Native MXFP4`): defaults to `65,536` (`200 MiB/GPU`) to maximize hot expert slots.
pub fn resolve_tq_direct_slots(max_context: usize, is_iq2: bool) -> usize {
    if let Ok(s) = std::env::var("VOLTA_TQ_DIRECT_SLOTS") {
        if let Ok(v) = s.trim().parse::<usize>() {
            return (v.clamp(8_192, ROPE_GPU_TABLE_CAP) + 7) & !7;
        }
    }
    if is_iq2 {
        (max_context.min(TQ_GPU_GATHER_SLOTS_IQ2).max(TQ_GPU_GATHER_SLOTS) + 7) & !7
    } else {
        TQ_GPU_GATHER_SLOTS
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// Keep compressed KV banks directly in GPU VRAM (fastest for `<= 256K` or `TurboQuant`).
    Resident,
    /// Keep sliding windows + hot VRAM working set on GPU, archive cold 8-token KV blocks in host RAM
    /// (enables `1M` / `2M+` contexts across multiple parallel slots inside 32 GiB Volta VRAM!).
    Streaming,
}

impl KvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streaming => "streaming",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "resident" | "gpu" | "vram" => Ok(Self::Resident),
            "streaming" | "stream" | "host" | "paged" => Ok(Self::Streaming),
            other => Err(format!("invalid kv_mode '{other}' (expected resident|streaming)")),
        }
    }
}

/// Auto-TurboQuant KV cache precision policy (`--kv-mode auto|fp32|k8v4|sealkv4`).
///
/// Separate from [`KvMode`] (`resident|streaming` for DeepSeek-V4.1-Flash) so `ds4_engine.rs`
/// remains untouched while modular engines (Maxwell/Pascal Qwen3.5, Dense GQA, Qwen3.5-MoE)
/// automatically select compressed KV on `<= 16 GiB` cards or oversized contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheMode {
    /// Automatically choose `SealKv4` on `<= 16 GiB` cards, or when FP32 exceeds `60%` of
    /// remaining VRAM after weights on `> 16 GiB` cards (`K8v4` if it fits in `<= 60%`, else `SealKv4`).
    #[default]
    Auto,
    /// Uncompressed FP32 K/V cache (`1.00x`).
    Fp32,
    /// TurboQuant `K8V4` (per-64 `INT8` keys + FWHT-rotated `Q4_0` values, `~5.02x` vs FP32).
    K8v4,
    /// `SealKV int4_bms` (per-32 asymmetric block-min-scale INT4 K/V, `6.40x` vs FP32).
    SealKv4,
}

impl KvCacheMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp32 => "fp32",
            Self::K8v4 => "k8v4",
            Self::SealKv4 => "sealkv4",
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Fp32 => "FP32",
            Self::K8v4 => "K8V4-FWHT",
            Self::SealKv4 => "SealKV4-int4_bms",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp32" | "f32" => Ok(Self::Fp32),
            "k8v4" | "k8v4-fwht" | "k8v4_fwht" | "turboquant" | "tq" => Ok(Self::K8v4),
            "sealkv4" | "sealkv" | "int4_bms" | "sealkv4-int4_bms" | "sealkv4_int4_bms" => {
                Ok(Self::SealKv4)
            }
            other => Err(format!(
                "invalid --kv-mode '{other}' (expected auto|fp32|k8v4|sealkv4)"
            )),
        }
    }
}

/// Zero-VRAM disk `mmap` embedding table policy (`--embd-mmap auto|on|off`, default `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbdMmapMode {
    /// Automatically keep `token_embd.weight` on disk via read-only `mmap` on `<= 16 GiB` GPUs
    /// or whenever resident weights + embeddings + KV budget exceed `85%` of usable VRAM.
    #[default]
    Auto,
    /// Always serve token embeddings from read-only disk `mmap` (with `pread` fallback).
    On,
    /// Keep embeddings resident in host/VRAM loading path (disable disk-mmap policy).
    Off,
}

impl EmbdMmapMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" | "mmap" => Ok(Self::On),
            "off" | "0" | "false" | "no" | "resident" => Ok(Self::Off),
            other => Err(format!(
                "invalid --embd-mmap '{other}' (expected auto|on|off)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    /// Native lossless FP16 (`2.0` bytes/elem).
    Fp16,
    /// Per-vector symmetric INT8 (`1.008` bytes/elem, ~2× smaller than FP16).
    Int8,
    /// Official `DeepSeek-V4.1-Flash` (`arXiv:2609.19969 §2.4.4`) native compressed KV:
    /// `E2M1` + per-16-channel `FP8 E4M3FN` scale (`288 B/slot` KV + `68 B/slot` MXFP4 `index_k` = **`890 B/tok`**!).
    /// 100% VRAM-resident with ZERO Tier-2 host spill & ZERO PCIe gather up to `4M` (`~256 MiB` at `256K`, `~829 MiB` at `1M`)!
    Fp4,
    /// TurboQuant (arXiv:2504.19874 / Stygvir PR #30): 3-bit Lloyd-Max + 1-bit WHT-QJL residual
    /// (`260 B/vec` for `D=512` KV = `3.94×` smaller than FP16; `68 B/vec` for `D=128` index_k = `3.76×` smaller!).
    /// Runs with ZERO growing FP16 KV table in VRAM (`O(1)` ~22 MiB/GPU gather buffer all the way to `4M` ctx!).
    TurboQuant,
}

impl KvFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Fp4 => "fp4",
            Self::TurboQuant => "turboquant",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "q8" | "q8_0" => Ok(Self::Int8),
            "fp4" | "fp4_e4m3" | "e2m1" | "official" | "native_fp4" => Ok(Self::Fp4),
            "turboquant" | "tq" | "tq3" | "tq4" | "wht3" | "wht4" => Ok(Self::TurboQuant),
            other => Err(format!("invalid kv_format '{other}' (expected fp16|int8|fp4|turboquant)")),
        }
    }
    /// Exact bytes stored per 512-dim compressed KV vector in this format.
    pub const fn bytes_per_kv_vec(self) -> usize {
        match self {
            Self::Fp16 => HEAD_DIM * 2,                          // 1024 B
            Self::Int8 => HEAD_DIM + 4,                          // 516 B (512 i8 + 1 f32 scale)
            Self::Fp4 => HEAD_DIM / 2 + HEAD_DIM / 16,           // 288 B (256 B E2M1 + 32 B E4M3FN/16)
            Self::TurboQuant => 4 + (HEAD_DIM * 3) / 8 + HEAD_DIM / 8, // 260 B (exact TurboQuantSlot<512>!)
        }
    }
    /// Exact bytes stored per 128-dim `index_k` vector in this format.
    pub const fn bytes_per_index_k_vec(self) -> usize {
        match self {
            Self::Fp16 => INDEX_HEAD_DIM * 2,                              // 256 B
            Self::Int8 => INDEX_HEAD_DIM + 4,                              // 132 B
            Self::Fp4 => INDEX_HEAD_DIM / 2 + INDEX_HEAD_DIM / 32,         // 68 B (64 B E2M1 + 4 B ue8m0/32)
            Self::TurboQuant => 4 + (INDEX_HEAD_DIM * 3) / 8 + INDEX_HEAD_DIM / 8, // 68 B (exact TurboQuantSlot<128>!)
        }
    }
}

