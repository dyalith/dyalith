//! Bare-metal multi-GPU (`TP = 1..N`), multi-architecture (`Volta sm_70` + `Blackwell sm_120a`)
//! hybrid **Qwen3.5** inference engine (`GGUF` + `SafeTensors`, zero CUDA, zero external crates).
//!
//! # Mandatory Multi-GPU Tensor Parallelism
//! Even when a model fits in a single GPU (e.g., `Qwen3.5-9B` 5.2 GiB or `Qwen3.8-27B` 14.35 GiB),
//! [`Qwen35Engine`] distributes weights and compute across ALL available GPUs (`TP = N_GPUS`, e.g.
//! `TP = 4` on `4× V100` `z8`) using Megatron-LM column/row-parallel sharding:
//! - **Gated DeltaNet layers**: Q/K heads sharded (`H_k / TP`), V/z/alpha/beta sharded (`H_v / TP`),
//!   canonical local tiled ordering (`local_kh = local_h % H_k_local`), local `conv_state` &
//!   `ssm_state`, row-parallel `w_ssm_out` → **1 Zero-Host AllReduce (`hidden_dim` f32)**.
//! - **Full Gated GQA layers**: Q+Gate sharded (`n_heads / TP`), K/V sharded (`n_kv_heads / TP`, or
//!   replicated cleanly when `n_kv_heads < TP`), local KV cache, row-parallel `w_o` → **1 Zero-Host
//!   AllReduce (`hidden_dim` f32)**.
//! - **SwiGLU FFN**: column-parallel `w_gate` & `w_up` (`inter_dim / TP`), local SwiGLU, row-parallel
//!   `w_down` → **1 Zero-Host AllReduce (`hidden_dim` f32)**.
//! - **LM Head (`output.weight` or tied `token_embd.weight`)**: **vocab-parallel** (`vocab / TP`
//!   rows/GPU) with zero-DMA 8-byte `(idx, val)` greedy reduction or parallel logit gather for
//!   stochastic sampling (`temperature`, `top_p`, `top_k`, `min_p`, repetition/presence/frequency).
//!
//! # Zero-Host AllReduce (`Volta sm_70`, `TP ∈ 2..=4`)
//! Reuses Dyalith's shared `< 40-bit` NUMA-local pinned sysmem GMMU mapping (`peer_export_sysmem` +
//! `map_peer_sysmem`), synchronized purely on GPU via `SysMembar -> SemRelease -> SemAcquireGeq ->
//! InvalidateL1 -> qwen35_gpu_ar_f32_reduce{tp}_add` directly into `va_x`. For `TP = 1`, collectives
//! are omitted with zero overhead. Falls back automatically to [`AllReduceHub`] if peer mapping is
//! unavailable or `VOLTA_GPU_AR=0`.

use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
#[cfg(feature = "nvidia-sm120")]
use dyalith_core::ir_contract::IsaBackend;
use dyalith_core::sharding::{split_blocks_uneven, split_deltanet_uneven, split_ffn_uneven, split_gqa_uneven};
use dyalith_formats::gguf::{build_iq3_u8x4_lut_bytes, GgufBpeTokenizer};
use dyalith_formats::qwen35_loader::{
    PackedMatrix, PackedQuantKind, Qwen35ArchConfig, Qwen35ModelSource,
};
use dyalith_hal_nvrm::volta_dev::{
    enumerate_cards, BatchOp, BatchStep, GpuArchKind, PeerSysmemHandle, VoltaDevice,
};
#[cfg(feature = "nvidia-sm120")]
use dyalith_isa_sm120::backend::Sm120Backend;
#[cfg(feature = "nvidia-sm120")]
use dyalith_isa_sm120::ops_sm120::{
    emit_gemv_bf16_f32_sm120, emit_kv_append_f32_sm120, emit_rmsnorm_f32_sm120,
    emit_swiglu_f32_sm120, emit_vec_add_f32_sm120,
};
#[cfg(feature = "nvidia-sm120")]
use dyalith_isa_sm120::qwen35_sm120::{
    emit_argmax_f32_stage1_sm120, emit_argmax_f32_stage2_val_sm120,
    emit_attention_decode_d256_gated_f32_sm120, emit_conv1d_silu_k4_f32_sm120,
    emit_deltanet_step_d128_param_f32_sm120, emit_gemv_q4g32_bf16_f32_sm120,
    emit_gemv_q5g32_bf16_f32_sm120, emit_gemv_q6g16_bf16_f32_sm120, emit_gemv_q8g32_f32_sm120,
    emit_qwen35_head_norm_rope_d256_sm120, emit_rmsnorm_gated_d128_f32_sm120,
};
#[cfg(feature = "nvidia-sm120")]
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::gemm_sm70::{
    choose_l2_swizzle_grid, emit_gemm_128x128x32_sm70, GeneratedKernel, SassGemmMode,
};
use dyalith_isa_sm70::ops_sm70::{emit_bf16_hmma_64x64x32_sm70, emit_f32_to_f16_sm70};
use dyalith_isa_sm70::qwen35_dp4a_sm70::{
    emit_dp4a_gemv_iq2g16_sm70, emit_dp4a_gemv_iq3_sm70, emit_dp4a_gemv_iq4xs_sm70,
    emit_dp4a_gemv_q3g16_sm70, emit_dp4a_gemv_q4g32_sm70, emit_dp4a_gemv_q5g32_sm70,
    emit_dp4a_gemv_q6g16_sm70, emit_quantize_f32_to_q8_1_sm70,
};
use dyalith_isa_sm70::qwen35_fused_sm70::{
    emit_fused_gqa_norm_rope_kv_sm70, emit_rmsnorm_gated_d128_q8_sm70,
    emit_turbo_fused_add_rmsnorm_sm70,
};
use dyalith_isa_sm70::qwen35_prefill_sm70::{
    emit_attn_prefill_d256_gated_sm70, emit_conv1d_silu_prefill_k4_sm70,
    emit_deltanet_prefill_d128_sm70, emit_dequant_bf16_f16_sm70, emit_dequant_iq2g16_f16_sm70,
    emit_dequant_iq3_f16_sm70, emit_dequant_iq4g32_f16_sm70, emit_dequant_iq4xs_f16_sm70,
    emit_dequant_q2g16_f16_sm70, emit_dequant_q3g16_f16_sm70, emit_dequant_q4g32_f16_sm70,
    emit_dequant_q5g32_f16_sm70, emit_dequant_q6g16_f16_sm70, emit_dequant_q8g32_f16_sm70,
    emit_gqa_norm_rope_kv_prefill_sm70, emit_pack_f32_to_bf16_128_sm70,
    emit_prefill_ar_bf16_rmsnorm_sm70, emit_rmsnorm_gated_prefill_d128_sm70,
};
use dyalith_isa_sm70::qwen35_sm70::{
    emit_argmax_f32_stage1_sm70, emit_argmax_f32_stage2_sm70,
    emit_attention_decode_d256_gated_f32_sm70, emit_conv1d_silu_k4_f32_sm70,
    emit_deltanet_step_d128_f32_sm70, emit_gpu_ar_f32_reduce_add_sm70, emit_kv_append_f32_sm70,
    emit_qwen35_head_norm_rope_d256_sm70, emit_rmsnorm_f32_sm70, emit_rmsnorm_gated_d128_f32_sm70,
    emit_swiglu_f32_sm70, emit_vec_add_f32_sm70,
};
use dyalith_isa_sm70::qwen35_turbo_sm70::{
    emit_turbo_gemv_bf16_sm70, emit_turbo_gemv_iq2g16_sm70, emit_turbo_gemv_iq3_sm70,
    emit_turbo_gemv_iq4g32_sm70, emit_turbo_gemv_iq4xs_sm70, emit_turbo_gemv_q2g16_sm70,
    emit_turbo_gemv_q3g16_sm70, emit_turbo_gemv_q4g32_sm70, emit_turbo_gemv_q5g32_sm70,
    emit_turbo_gemv_q6g16_sm70, emit_turbo_gemv_q8g32_smalln_sm70, emit_turbo_gemv_q8g32_sm70,
};
use dyalith_runtime::multi_volta::{AllReduceHub, SpinBarrier};
use dyalith_sampling::sampling::{build_target_distribution, sample_from_sparse_dist, Rng64};

#[cfg(feature = "nvidia-sm120")]
pub(crate) use crate::qwen35_sm120_engine::build_partial_rope_tables;
#[cfg(not(feature = "nvidia-sm120"))]
pub(crate) fn build_partial_rope_tables(max_seq: usize, rope_dim: usize, freq_base: f32) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut cos_tbl = vec![0.0f32; max_seq * half];
    let mut sin_tbl = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for j in 0..half {
            let freq = 1.0f64 / (freq_base as f64).powf((2 * j) as f64 / (rope_dim as f64));
            let ang = (pos as f64) * freq;
            cos_tbl[pos * half + j] = ang.cos() as f32;
            sin_tbl[pos * half + j] = ang.sin() as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

const AR_RING_SLOTS: usize = 8;
const PREFILL_CHUNK_M: usize = 512;
const PREFILL_MIN_BATCH: usize = 16;
const MAX_OPS_PER_CHUNK: usize = 920;
const MAX_DWORDS_PER_CHUNK: usize = 14_000;

/// Discover GPU minor IDs to use for Qwen3.5 TP inference.
/// By default selects ALL Volta GPUs on the host (e.g. `[0, 1, 2, 3]` on `z8`), or all Blackwell GPUs
/// if no Volta GPUs are present — enforcing multi-GPU TP even when the model fits on 1 GPU!
pub fn discover_qwen35_gpus(
    requested: Option<&[usize]>,
    cfg: &Qwen35ArchConfig,
) -> Result<Vec<usize>, String> {
    if let Some(req) = requested {
        if !req.is_empty() {
            if !cfg.supports_tp(req.len()) {
                return Err(format!(
                    "model '{}' does not support requested TP={} (H_k={}, H_v={}, n_heads={}, n_kv={}, inter={})",
                    cfg.model_name,
                    req.len(),
                    cfg.ssm_group_count,
                    cfg.ssm_time_step_rank,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.inter_dim
                ));
            }
            return Ok(req.to_vec());
        }
    }
    let cards = enumerate_cards()?;
    let mut voltas: Vec<usize> = cards
        .iter()
        .filter(|c| c.is_volta())
        .map(|c| c.minor as usize)
        .collect();
    voltas.sort_unstable();
    let mut blackwells: Vec<usize> = cards
        .iter()
        .filter(|c| c.is_blackwell())
        .map(|c| c.minor as usize)
        .collect();
    blackwells.sort_unstable();

    let mut pascals: Vec<usize> = cards
        .iter()
        .filter(|c| c.is_pascal())
        .map(|c| c.minor as usize)
        .collect();
    pascals.sort_unstable();

    let mut chosen = if !voltas.is_empty() {
        voltas
    } else if !blackwells.is_empty() {
        blackwells
    } else if !pascals.is_empty() {
        pascals
    } else {
        return Err("no supported Pascal sm_60/sm_61, Volta sm_70, or Blackwell sm_120a GPU found".to_string());
    };

    // Keep the maximum TP <= chosen.len() supported by the model architecture (never dropping to 1 if TP=N works!)
    while chosen.len() > 1 && !cfg.supports_tp(chosen.len()) {
        chosen.pop();
    }
    Ok(chosen)
}

/// Partition `[0..vocab_size)` into `tp` contiguous shards `[v_start, v_end)`
/// (32-aligned whenever `vocab_size % 32 == 0 && vocab_size / 32 >= tp`).
#[inline]
pub fn vocab_shard_range(vocab_size: usize, rank: usize, tp: usize) -> (usize, usize) {
    let align = if vocab_size % 32 == 0 && vocab_size / 32 >= tp { 32 } else { 1 };
    let (start, len) = split_blocks_uneven(vocab_size, align, rank, tp);
    (start, start + len)
}

/// Compute local Full-GQA KV head range `(kv_head_start, n_kv_local, gqa_ratio_local)` for `rank` of `tp`.
#[inline]
pub fn gqa_kv_shard_spec(
    n_heads: usize,
    n_kv_heads: usize,
    rank: usize,
    tp: usize,
) -> (usize, usize, usize) {
    let s = split_gqa_uneven(n_heads, n_kv_heads, rank, tp);
    (s.kv_start, s.kv_count, s.gqa_ratio)
}

#[derive(Clone, Copy)]
struct GpuMatrix {
    kind: PackedQuantKind,
    qs_va: u64,
    aux_va: u64,
    aux2_va: u64,
    n_rows: u32,
    k_dim: u32,
}

#[derive(Clone, Copy)]
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

/// Formats where Volta `sm_70` `Q8_1 + DP4A (IDP.4A.S8.S8)` beats FP32 turbo dequant.
/// (16-weights/lane DP4A hits 950-975 GB/s on Q4/Q5/Q6 and 833+ GB/s on IQ4_XS!)
#[inline]
fn kind_uses_dp4a(kind: PackedQuantKind) -> bool {
    matches!(
        kind,
        PackedQuantKind::Q4G32Bf16
            | PackedQuantKind::Q5G32Bf16
            | PackedQuantKind::Q6G16Bf16
            | PackedQuantKind::Iq4XsNative
            | PackedQuantKind::Iq3SNative
            | PackedQuantKind::Iq3XxsNative
            | PackedQuantKind::Q3G16F16
            | PackedQuantKind::Iq2G16F16
    )
}

#[derive(Clone, Copy)]
enum DeltaProjQkvz {
    Fused(GpuMatrix),
    Separate { w_qkv: GpuMatrix, w_gate: GpuMatrix },
}

#[derive(Clone, Copy)]
enum DeltaProjAb {
    Fused(GpuMatrix),
    Separate { w_alpha: GpuMatrix, w_beta: GpuMatrix },
}

#[derive(Clone, Copy)]
enum GqaProjQkv {
    FusedQkv(GpuMatrix),
    FusedQkAndV { w_qk: GpuMatrix, w_v: GpuMatrix },
    QAndFusedKv { w_q: GpuMatrix, w_kv: GpuMatrix },
    Separate { w_q: GpuMatrix, w_k: GpuMatrix, w_v: GpuMatrix },
}

impl DeltaProjQkvz {
    #[inline]
    fn needs_dp4a(&self) -> bool {
        match *self {
            Self::Fused(m) => kind_uses_dp4a(m.kind),
            Self::Separate { w_qkv, w_gate } => {
                kind_uses_dp4a(w_qkv.kind) || kind_uses_dp4a(w_gate.kind)
            }
        }
    }
}

impl DeltaProjAb {
    #[inline]
    fn needs_dp4a(&self) -> bool {
        match *self {
            Self::Fused(m) => kind_uses_dp4a(m.kind),
            Self::Separate { w_alpha, w_beta } => {
                kind_uses_dp4a(w_alpha.kind) || kind_uses_dp4a(w_beta.kind)
            }
        }
    }
}

impl GqaProjQkv {
    #[inline]
    fn needs_dp4a(&self) -> bool {
        match *self {
            Self::FusedQkv(m) => kind_uses_dp4a(m.kind),
            Self::FusedQkAndV { w_qk, w_v } => {
                kind_uses_dp4a(w_qk.kind) || kind_uses_dp4a(w_v.kind)
            }
            Self::QAndFusedKv { w_q, w_kv } => {
                kind_uses_dp4a(w_q.kind) || kind_uses_dp4a(w_kv.kind)
            }
            Self::Separate { w_q, w_k, w_v } => {
                kind_uses_dp4a(w_q.kind) || kind_uses_dp4a(w_k.kind) || kind_uses_dp4a(w_v.kind)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PrefillKernels {
    f32_to_f16: UploadedKernel,
    gemm_128x128x32_nt: UploadedKernel,
    bf16_hmma_64x64x32: UploadedKernel,
    dq_q4g32: UploadedKernel,
    dq_q5g32: UploadedKernel,
    dq_q6g16: UploadedKernel,
    dq_iq4xs: UploadedKernel,
    dq_iq4g32: UploadedKernel,
    dq_iq3s: UploadedKernel,
    dq_iq3xxs: UploadedKernel,
    dq_q3g16: UploadedKernel,
    dq_iq2g16: UploadedKernel,
    dq_q2g16: UploadedKernel,
    dq_q8g32: UploadedKernel,
    dq_bf16: UploadedKernel,
    conv1d_prefill: UploadedKernel,
    deltanet_prefill: UploadedKernel,
    rmsnorm_gated_prefill: UploadedKernel,
    gqa_norm_rope_kv_prefill: UploadedKernel,
    attn_prefill: UploadedKernel,
    pack_f32_to_bf16_128: UploadedKernel,
    ar_bf16_rmsnorm: Option<UploadedKernel>,
}

struct PrefillScratch {
    va_x: u64,
    va_x_norm: u64,
    va_a_f16: u64,
    va_buf0: u64,
    va_buf1: u64,
    va_buf2: u64,
    va_buf3: u64,
    va_ab: u64,
    va_ar_bf16: u64,
    va_w_f16: u64,
}

struct Qwen35Kernels {
    rmsnorm: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    gpu_ar_reduce_add: Option<UploadedKernel>,
    kv_append: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_iq4xs: Option<UploadedKernel>,
    gemv_iq4g32: Option<UploadedKernel>,
    gemv_iq3s: Option<UploadedKernel>,
    gemv_iq3xxs: Option<UploadedKernel>,
    gemv_q3g16: Option<UploadedKernel>,
    gemv_iq2g16: Option<UploadedKernel>,
    gemv_q2g16: Option<UploadedKernel>,
    gemv_q8g32: UploadedKernel,
    gemv_q8g32_smalln: Option<UploadedKernel>,
    gemv_bf16: UploadedKernel,
    swiglu_q4g32: Option<UploadedKernel>,
    swiglu_q5g32: Option<UploadedKernel>,
    swiglu_q6g16: Option<UploadedKernel>,
    swiglu_iq4xs: Option<UploadedKernel>,
    swiglu_iq4g32: Option<UploadedKernel>,
    swiglu_iq3s: Option<UploadedKernel>,
    swiglu_iq3xxs: Option<UploadedKernel>,
    swiglu_q3g16: Option<UploadedKernel>,
    swiglu_iq2g16: Option<UploadedKernel>,
    swiglu_q2g16: Option<UploadedKernel>,
    swiglu_q8g32: Option<UploadedKernel>,
    swiglu_bf16: Option<UploadedKernel>,
    // Volta sm_70 DP4A (`Q8_1` + `IDP.4A.S8.S8`) kernels
    quantize_q8_1: Option<UploadedKernel>,
    dp4a_gemv_q4g32: Option<UploadedKernel>,
    dp4a_gemv_q5g32: Option<UploadedKernel>,
    dp4a_gemv_q6g16: Option<UploadedKernel>,
    dp4a_gemv_iq4xs: Option<UploadedKernel>,
    dp4a_gemv_iq3s: Option<UploadedKernel>,
    dp4a_gemv_iq3xxs: Option<UploadedKernel>,
    dp4a_gemv_q3g16: Option<UploadedKernel>,
    dp4a_gemv_iq2g16: Option<UploadedKernel>,
    dp4a_swiglu_q4g32: Option<UploadedKernel>,
    dp4a_swiglu_q5g32: Option<UploadedKernel>,
    dp4a_swiglu_q6g16: Option<UploadedKernel>,
    dp4a_swiglu_iq4xs: Option<UploadedKernel>,
    dp4a_swiglu_iq3s: Option<UploadedKernel>,
    dp4a_swiglu_iq3xxs: Option<UploadedKernel>,
    dp4a_swiglu_q3g16: Option<UploadedKernel>,
    dp4a_swiglu_iq2g16: Option<UploadedKernel>,
    // Volta sm_70 Task 2B fused kernels
    fused_rmsnorm_m0: Option<UploadedKernel>,
    fused_rmsnorm_m0_q8: Option<UploadedKernel>,
    fused_add_rmsnorm_tp: Option<UploadedKernel>,
    fused_add_rmsnorm_tp_q8: Option<UploadedKernel>,
    rmsnorm_gated_q8: Option<UploadedKernel>,
    fused_gqa_norm_rope_kv: Option<UploadedKernel>,
    prefill: Option<PrefillKernels>,
    conv1d_silu: UploadedKernel,
    deltanet_step: UploadedKernel,
    rmsnorm_gated: UploadedKernel,
    head_norm_rope_d256: UploadedKernel,
    attn_d256_gated: UploadedKernel,
    argmax_s1: UploadedKernel,
    argmax_s2: UploadedKernel,
}

struct DeltaNetLayerGpu {
    attn_norm: u64,
    proj_qkvz: DeltaProjQkvz,
    proj_ab: DeltaProjAb,
    ssm_conv1d_w: u64,
    ssm_dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    w_ssm_out: GpuMatrix,
    post_attn_norm: u64,
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    conv_state: u64,
    ssm_state: u64,
}

struct FullGqaLayerGpu {
    attn_norm: u64,
    proj_qkv: GqaProjQkv,
    attn_q_norm: u64,
    attn_k_norm: u64,
    w_o: GpuMatrix,
    post_attn_norm: u64,
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    k_cache: u64,
    v_cache: u64,
}

impl Qwen35LayerGpu {
    #[inline]
    fn attn_norm_va(&self) -> u64 {
        match self {
            Self::DeltaNet(dn) => dn.attn_norm,
            Self::FullGqa(gqa) => gqa.attn_norm,
        }
    }
    #[inline]
    fn attn_needs_dp4a(&self) -> bool {
        match self {
            Self::DeltaNet(dn) => dn.proj_qkvz.needs_dp4a() || dn.proj_ab.needs_dp4a(),
            Self::FullGqa(gqa) => gqa.proj_qkv.needs_dp4a(),
        }
    }
}

enum Qwen35LayerGpu {
    DeltaNet(DeltaNetLayerGpu),
    FullGqa(FullGqaLayerGpu),
}

struct SlabBuilder {
    buf: Vec<u8>,
}

impl SlabBuilder {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn push(&mut self, bytes: &[u8]) -> usize {
        let off = (self.buf.len() + 255) & !255;
        self.buf.resize(off, 0);
        self.buf.extend_from_slice(bytes);
        off
    }
    fn push_f32(&mut self, vals: &[f32]) -> usize {
        let bytes =
            unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.push(bytes)
    }
    fn push_mat(&mut self, m: &PackedMatrix) -> (PackedQuantKind, usize, usize, usize, u32, u32) {
        let qs_off = self.push(&m.qs);
        let aux_off = if m.aux.is_empty() { 0 } else { self.push(&m.aux) };
        let aux2_off = if m.aux2.is_empty() { 0 } else { self.push(&m.aux2) };
        (m.kind, qs_off, aux_off, aux2_off, m.n_rows, m.k_dim)
    }
    fn finish(mut self) -> Vec<u8> {
        let len = (self.buf.len() + 255) & !255;
        self.buf.resize(len, 0);
        self.buf
    }
}

fn upload_chunked(dev: &mut VoltaDevice, stg_id: usize, dst_va: u64, src: &[u8]) -> Result<(), String> {
    let cap = dev.buf(stg_id).size;
    let stg_va = dev.buf(stg_id).gpu_va;
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(cap);
        dev.buf_mut(stg_id).as_mut_slice()[..len].copy_from_slice(&src[off..off + len]);
        dev.dma_copy(dst_va + off as u64, stg_va, len)?;
        off += len;
    }
    Ok(())
}

fn download_chunked(dev: &mut VoltaDevice, stg_id: usize, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
    let cap = dev.buf(stg_id).size;
    let stg_va = dev.buf(stg_id).gpu_va;
    let mut off = 0usize;
    while off < dst.len() {
        let len = (dst.len() - off).min(cap);
        dev.dma_copy(stg_va, src_va + off as u64, len)?;
        dst[off..off + len].copy_from_slice(&dev.buf(stg_id).as_slice()[..len]);
        off += len;
    }
    Ok(())
}

fn zero_vram_chunked(dev: &mut VoltaDevice, stg_id: usize, dst_va: u64, bytes: usize) -> Result<(), String> {
    let cap = dev.buf(stg_id).size;
    let stg_va = dev.buf(stg_id).gpu_va;
    dev.buf_mut(stg_id).as_mut_slice()[..bytes.min(cap)].fill(0);
    let mut off = 0usize;
    while off < bytes {
        let len = (bytes - off).min(cap);
        dev.dma_copy(dst_va + off as u64, stg_va, len)?;
        off += len;
    }
    Ok(())
}

fn upload_kernels_sm70(
    dev: &mut VoltaDevice,
    stg_id: usize,
    tp: usize,
) -> Result<Qwen35Kernels, String> {
    let mut raw: Vec<GeneratedKernel> = vec![
        emit_rmsnorm_f32_sm70(),             // 0
        emit_swiglu_f32_sm70(),              // 1
        emit_vec_add_f32_sm70(),             // 2
        emit_kv_append_f32_sm70(),           // 3
        emit_turbo_gemv_q4g32_sm70(false),   // 4
        emit_turbo_gemv_q5g32_sm70(false),   // 5
        emit_turbo_gemv_q6g16_sm70(false),   // 6
        emit_turbo_gemv_iq4xs_sm70(false),   // 7
        emit_turbo_gemv_iq4g32_sm70(false),  // 8
        emit_turbo_gemv_iq3_sm70(true, false),  // 9
        emit_turbo_gemv_iq3_sm70(false, false), // 10
        emit_turbo_gemv_q3g16_sm70(false),   // 11
        emit_turbo_gemv_iq2g16_sm70(false),  // 12
        emit_turbo_gemv_q2g16_sm70(false),   // 13
        emit_turbo_gemv_q8g32_sm70(false),   // 14
        emit_turbo_gemv_bf16_sm70(false),    // 15
        emit_turbo_gemv_q4g32_sm70(true),    // 16
        emit_turbo_gemv_q5g32_sm70(true),    // 17
        emit_turbo_gemv_q6g16_sm70(true),    // 18
        emit_turbo_gemv_iq4xs_sm70(true),    // 19
        emit_turbo_gemv_iq4g32_sm70(true),   // 20
        emit_turbo_gemv_iq3_sm70(true, true),   // 21
        emit_turbo_gemv_iq3_sm70(false, true),  // 22
        emit_turbo_gemv_q3g16_sm70(true),    // 23
        emit_turbo_gemv_iq2g16_sm70(true),   // 24
        emit_turbo_gemv_q2g16_sm70(true),    // 25
        emit_turbo_gemv_q8g32_sm70(true),    // 26
        emit_turbo_gemv_bf16_sm70(true),     // 27
        emit_conv1d_silu_k4_f32_sm70(),      // 28
        emit_deltanet_step_d128_f32_sm70(),  // 29
        emit_rmsnorm_gated_d128_f32_sm70(),  // 30
        emit_qwen35_head_norm_rope_d256_sm70(), // 31
        emit_attention_decode_d256_gated_f32_sm70(), // 32
        emit_argmax_f32_stage1_sm70(),       // 33
        emit_argmax_f32_stage2_sm70(),       // 34
        emit_turbo_gemv_q8g32_smalln_sm70(), // 35
        // DP4A (`Q8_1` + `IDP.4A.S8.S8`) kernels
        emit_quantize_f32_to_q8_1_sm70(),         // 36
        emit_dp4a_gemv_q4g32_sm70(false),         // 37
        emit_dp4a_gemv_q5g32_sm70(false),         // 38
        emit_dp4a_gemv_iq4xs_sm70(false),         // 39
        emit_dp4a_gemv_iq3_sm70(true, false),     // 40
        emit_dp4a_gemv_iq3_sm70(false, false),    // 41
        emit_dp4a_gemv_q4g32_sm70(true),          // 42
        emit_dp4a_gemv_q5g32_sm70(true),          // 43
        emit_dp4a_gemv_iq4xs_sm70(true),          // 44
        emit_dp4a_gemv_iq3_sm70(true, true),      // 45
        emit_dp4a_gemv_iq3_sm70(false, true),     // 46
        // Task 2B fused kernels
        emit_turbo_fused_add_rmsnorm_sm70(0, false), // 47
        emit_turbo_fused_add_rmsnorm_sm70(0, true),  // 48
        emit_rmsnorm_gated_d128_q8_sm70(),           // 49
        emit_fused_gqa_norm_rope_kv_sm70(),          // 50
        emit_dp4a_gemv_q6g16_sm70(false),            // 51
        emit_dp4a_gemv_q6g16_sm70(true),             // 52
        emit_dp4a_gemv_q3g16_sm70(false),            // 53
        emit_dp4a_gemv_q3g16_sm70(true),             // 54
        emit_dp4a_gemv_iq2g16_sm70(false),           // 55
        emit_dp4a_gemv_iq2g16_sm70(true),            // 56
        // Task 2C Batched Tensor-Core Prefill kernels (20 kernels)
        emit_f32_to_f16_sm70(),                      // 57
        emit_gemm_128x128x32_sm70(SassGemmMode::Nt), // 58
        emit_bf16_hmma_64x64x32_sm70(),              // 59
        emit_dequant_q4g32_f16_sm70(),               // 60
        emit_dequant_q5g32_f16_sm70(),               // 61
        emit_dequant_q6g16_f16_sm70(),               // 62
        emit_dequant_iq4xs_f16_sm70(),               // 63
        emit_dequant_iq4g32_f16_sm70(),              // 64
        emit_dequant_iq3_f16_sm70(true),             // 65
        emit_dequant_iq3_f16_sm70(false),            // 66
        emit_dequant_q3g16_f16_sm70(),               // 67
        emit_dequant_iq2g16_f16_sm70(),              // 68
        emit_dequant_q2g16_f16_sm70(),               // 69
        emit_dequant_q8g32_f16_sm70(),               // 70
        emit_dequant_bf16_f16_sm70(),                // 71
        emit_conv1d_silu_prefill_k4_sm70(),          // 72
        emit_deltanet_prefill_d128_sm70(),           // 73
        emit_rmsnorm_gated_prefill_d128_sm70(),      // 74
        emit_gqa_norm_rope_kv_prefill_sm70(),        // 75
        emit_attn_prefill_d256_gated_sm70(),         // 76
        emit_pack_f32_to_bf16_128_sm70(),            // 77
    ];
    let has_fused_tp = (1..=4).contains(&tp);
    let idx_fused_tp = if has_fused_tp {
        let i = raw.len();
        raw.push(emit_turbo_fused_add_rmsnorm_sm70(tp as u8, false));
        raw.push(emit_turbo_fused_add_rmsnorm_sm70(tp as u8, true));
        Some(i)
    } else {
        None
    };
    let has_ar = matches!(tp, 2 | 3 | 4);
    let idx_ar = if has_ar {
        let i = raw.len();
        raw.push(emit_gpu_ar_f32_reduce_add_sm70(tp as u8));
        raw.push(emit_prefill_ar_bf16_rmsnorm_sm70(tp as u8));
        Some(i)
    } else {
        None
    };
    let mut code_slab = Vec::new();
    let mut offs = Vec::with_capacity(raw.len());
    for k in &raw {
        let rep = audit_kernel(k);
        if !rep.ok() {
            return Err(format!("sm_70 audit failed for {}: {:?}", k.name, rep.violations));
        }
        let off = (code_slab.len() + 4095) & !4095;
        code_slab.resize(off, 0);
        offs.push(off);
        code_slab.extend_from_slice(&k.code);
        let end = ((code_slab.len() + 4095) & !4095) + 4096;
        code_slab.resize(end, 0);
    }
    let code_id = dev.alloc_vram(code_slab.len())?;
    let code_va = dev.buf(code_id).gpu_va;
    upload_chunked(dev, stg_id, code_va, &code_slab)?;
    let mk = |i: usize| UploadedKernel {
        va: code_va + offs[i] as u64,
        regs: raw[i].regs,
        barriers: raw[i].barriers,
        smem_bytes: raw[i].smem_bytes,
        block_x: raw[i].block_x as u16,
    };
    Ok(Qwen35Kernels {
        rmsnorm: mk(0),
        swiglu: mk(1),
        vec_add: mk(2),
        kv_append: mk(3),
        gemv_q4g32: mk(4),
        gemv_q5g32: mk(5),
        gemv_q6g16: mk(6),
        gemv_iq4xs: Some(mk(7)),
        gemv_iq4g32: Some(mk(8)),
        gemv_iq3s: Some(mk(9)),
        gemv_iq3xxs: Some(mk(10)),
        gemv_q3g16: Some(mk(11)),
        gemv_iq2g16: Some(mk(12)),
        gemv_q2g16: Some(mk(13)),
        gemv_q8g32: mk(14),
        gemv_q8g32_smalln: Some(mk(35)),
        gemv_bf16: mk(15),
        swiglu_q4g32: Some(mk(16)),
        swiglu_q5g32: Some(mk(17)),
        swiglu_q6g16: Some(mk(18)),
        swiglu_iq4xs: Some(mk(19)),
        swiglu_iq4g32: Some(mk(20)),
        swiglu_iq3s: Some(mk(21)),
        swiglu_iq3xxs: Some(mk(22)),
        swiglu_q3g16: Some(mk(23)),
        swiglu_iq2g16: Some(mk(24)),
        swiglu_q2g16: Some(mk(25)),
        swiglu_q8g32: Some(mk(26)),
        swiglu_bf16: Some(mk(27)),
        quantize_q8_1: Some(mk(36)),
        dp4a_gemv_q4g32: Some(mk(37)),
        dp4a_gemv_q5g32: Some(mk(38)),
        dp4a_gemv_q6g16: Some(mk(51)),
        dp4a_gemv_iq4xs: Some(mk(39)),
        dp4a_gemv_iq3s: Some(mk(40)),
        dp4a_gemv_iq3xxs: Some(mk(41)),
        dp4a_gemv_q3g16: Some(mk(53)),
        dp4a_gemv_iq2g16: Some(mk(55)),
        dp4a_swiglu_q4g32: Some(mk(42)),
        dp4a_swiglu_q5g32: Some(mk(43)),
        dp4a_swiglu_q6g16: Some(mk(52)),
        dp4a_swiglu_iq4xs: Some(mk(44)),
        dp4a_swiglu_iq3s: Some(mk(45)),
        dp4a_swiglu_iq3xxs: Some(mk(46)),
        dp4a_swiglu_q3g16: Some(mk(54)),
        dp4a_swiglu_iq2g16: Some(mk(56)),
        fused_rmsnorm_m0: Some(mk(47)),
        fused_rmsnorm_m0_q8: Some(mk(48)),
        fused_add_rmsnorm_tp: idx_fused_tp.map(mk),
        fused_add_rmsnorm_tp_q8: idx_fused_tp.map(|i| mk(i + 1)),
        rmsnorm_gated_q8: Some(mk(49)),
        fused_gqa_norm_rope_kv: Some(mk(50)),
        prefill: Some(PrefillKernels {
            f32_to_f16: mk(57),
            gemm_128x128x32_nt: mk(58),
            bf16_hmma_64x64x32: mk(59),
            dq_q4g32: mk(60),
            dq_q5g32: mk(61),
            dq_q6g16: mk(62),
            dq_iq4xs: mk(63),
            dq_iq4g32: mk(64),
            dq_iq3s: mk(65),
            dq_iq3xxs: mk(66),
            dq_q3g16: mk(67),
            dq_iq2g16: mk(68),
            dq_q2g16: mk(69),
            dq_q8g32: mk(70),
            dq_bf16: mk(71),
            conv1d_prefill: mk(72),
            deltanet_prefill: mk(73),
            rmsnorm_gated_prefill: mk(74),
            gqa_norm_rope_kv_prefill: mk(75),
            attn_prefill: mk(76),
            pack_f32_to_bf16_128: mk(77),
            ar_bf16_rmsnorm: idx_ar.map(|i| mk(i + 1)),
        }),
        conv1d_silu: mk(28),
        deltanet_step: mk(29),
        rmsnorm_gated: mk(30),
        head_norm_rope_d256: mk(31),
        attn_d256_gated: mk(32),
        argmax_s1: mk(33),
        argmax_s2: mk(34),
        gpu_ar_reduce_add: idx_ar.map(mk),
    })
}

#[cfg(feature = "nvidia-sm120")]
fn upload_kernels_sm120(dev: &mut VoltaDevice, stg_id: usize) -> Result<Qwen35Kernels, String> {
    let backend = Sm120Backend;
    let raw: [GeneratedKernelSm120; 16] = [
        emit_rmsnorm_f32_sm120(),
        emit_swiglu_f32_sm120(),
        emit_vec_add_f32_sm120(),
        emit_kv_append_f32_sm120(),
        emit_gemv_q4g32_bf16_f32_sm120(),
        emit_gemv_q5g32_bf16_f32_sm120(),
        emit_gemv_q6g16_bf16_f32_sm120(),
        emit_gemv_q8g32_f32_sm120(),
        emit_gemv_bf16_f32_sm120(),
        emit_conv1d_silu_k4_f32_sm120(),
        emit_deltanet_step_d128_param_f32_sm120(),
        emit_rmsnorm_gated_d128_f32_sm120(),
        emit_qwen35_head_norm_rope_d256_sm120(),
        emit_attention_decode_d256_gated_f32_sm120(),
        emit_argmax_f32_stage1_sm120(),
        emit_argmax_f32_stage2_val_sm120(),
    ];
    let mut code_slab = Vec::new();
    let mut offs = [0usize; 16];
    for (i, k) in raw.iter().enumerate() {
        backend
            .audit_kernel(k)
            .map_err(|vs| format!("sm_120a audit failed for {}: {vs:?}", k.name))?;
        let off = (code_slab.len() + 4095) & !4095;
        code_slab.resize(off, 0);
        offs[i] = off;
        code_slab.extend_from_slice(&k.code);
        let end = ((code_slab.len() + 4095) & !4095) + 4096;
        code_slab.resize(end, 0);
    }
    let code_id = dev.alloc_vram(code_slab.len())?;
    let code_va = dev.buf(code_id).gpu_va;
    upload_chunked(dev, stg_id, code_va, &code_slab)?;
    let mk = |i: usize| UploadedKernel {
        va: code_va + offs[i] as u64,
        regs: raw[i].regs,
        barriers: raw[i].barriers,
        smem_bytes: raw[i].smem_bytes,
        block_x: raw[i].block_x as u16,
    };
    Ok(Qwen35Kernels {
        rmsnorm: mk(0),
        swiglu: mk(1),
        vec_add: mk(2),
        gpu_ar_reduce_add: None,
        kv_append: mk(3),
        gemv_q4g32: mk(4),
        gemv_q5g32: mk(5),
        gemv_q6g16: mk(6),
        gemv_iq4xs: None,
        gemv_iq4g32: None,
        gemv_iq3s: None,
        gemv_iq3xxs: None,
        gemv_q3g16: None,
        gemv_iq2g16: None,
        gemv_q2g16: None,
        gemv_q8g32: mk(7),
        gemv_q8g32_smalln: None,
        gemv_bf16: mk(8),
        swiglu_q4g32: None,
        swiglu_q5g32: None,
        swiglu_q6g16: None,
        swiglu_iq4xs: None,
        swiglu_iq4g32: None,
        swiglu_iq3s: None,
        swiglu_iq3xxs: None,
        swiglu_q3g16: None,
        swiglu_iq2g16: None,
        swiglu_q2g16: None,
        swiglu_q8g32: None,
        swiglu_bf16: None,
        quantize_q8_1: None,
        dp4a_gemv_q4g32: None,
        dp4a_gemv_q5g32: None,
        dp4a_gemv_q6g16: None,
        dp4a_gemv_iq4xs: None,
        dp4a_gemv_iq3s: None,
        dp4a_gemv_iq3xxs: None,
        dp4a_gemv_q3g16: None,
        dp4a_gemv_iq2g16: None,
        dp4a_swiglu_q4g32: None,
        dp4a_swiglu_q5g32: None,
        dp4a_swiglu_q6g16: None,
        dp4a_swiglu_iq4xs: None,
        dp4a_swiglu_iq3s: None,
        dp4a_swiglu_iq3xxs: None,
        dp4a_swiglu_q3g16: None,
        dp4a_swiglu_iq2g16: None,
        fused_rmsnorm_m0: None,
        fused_rmsnorm_m0_q8: None,
        fused_add_rmsnorm_tp: None,
        fused_add_rmsnorm_tp_q8: None,
        rmsnorm_gated_q8: None,
        fused_gqa_norm_rope_kv: None,
        prefill: None,
        conv1d_silu: mk(9),
        deltanet_step: mk(10),
        rmsnorm_gated: mk(11),
        head_norm_rope_d256: mk(12),
        attn_d256_gated: mk(13),
        argmax_s1: mk(14),
        argmax_s2: mk(15),
    })
}

/// Compact Zero-Host GPU-Resident AllReduce mesh for `TP ∈ 2..=4` (decode + batched prefill rings).
struct Qwen35GpuArMesh {
    tp: usize,
    slot_bytes: usize,
    src_vas: [u64; 4],
    pf_slot_bytes: usize,
    pf_src_vas: [u64; 4],
    sig_vas: [u64; 4],
    seq: u32,
}

impl Qwen35GpuArMesh {
    #[inline]
    fn next_epoch(&mut self) -> (u32, usize) {
        self.seq = self.seq.wrapping_add(1).max(1);
        let slot = (self.seq as usize) & (AR_RING_SLOTS - 1);
        (self.seq, slot)
    }
    #[inline]
    fn src_va(&self, rank: usize, slot: usize) -> u64 {
        self.src_vas[rank] + (slot * self.slot_bytes) as u64
    }
    #[inline]
    fn pf_src_va(&self, rank: usize, seq: u32) -> u64 {
        self.pf_src_vas[rank] + (((seq as usize) & 1) * self.pf_slot_bytes) as u64
    }
}

struct GpuArRendezvous {
    ar_handles: [Option<PeerSysmemHandle>; 4],
    pf_ar_handles: [Option<PeerSysmemHandle>; 4],
    sig_handles: [Option<PeerSysmemHandle>; 4],
    map_ok: [bool; 4],
}

impl Default for GpuArRendezvous {
    fn default() -> Self {
        Self {
            ar_handles: [None; 4],
            pf_ar_handles: [None; 4],
            sig_handles: [None; 4],
            map_ok: [false; 4],
        }
    }
}

/// Bit-exact host snapshot of all active DeltaNet recurrent states & active `0..used_seq` GQA KV caches
/// across all `TP` GPU ranks, enabling millisecond prefix restoration across parallel multi-turn chats.
#[derive(Clone)]
pub struct Qwen35StateSnapshot {
    pub used_seq: usize,
    pub per_rank: Vec<Vec<u8>>,
}

impl Qwen35StateSnapshot {
    pub fn byte_len(&self) -> usize {
        self.per_rank.iter().map(|b| b.len()).sum()
    }
}

#[derive(Clone)]
enum WorkerCmd {
    None,
    ResetState,
    SaveState {
        used_seq: usize,
    },
    RestoreState {
        snapshot: Arc<Qwen35StateSnapshot>,
    },
    ForwardTokens {
        tokens: Vec<u32>,
        start_pos: u32,
        need_full_logits: bool,
        compute_last_logits: bool,
    },
    Shutdown,
}

struct WorkerInitInfo {
    arch: GpuArchKind,
    gpu_ar_enabled: bool,
    weight_bytes: usize,
    state_bytes: usize,
    ops_per_decode_token: usize,
}

struct SharedCoord {
    tp: usize,
    vocab_size: usize,
    mu: Mutex<CoordState>,
    cv_start: Condvar,
    cv_done: Condvar,
    bar1: SpinBarrier,
    bar2: SpinBarrier,
    ar_rendezvous: Mutex<GpuArRendezvous>,
    hub: Arc<AllReduceHub>,
    /// Per-rank greedy result `(global_token_id, max_logit)`.
    argmax_out: Mutex<Vec<(u32, f32)>>,
    /// Full gathered logits `[vocab_size]` written disjointly by ranks during stochastic sampling.
    logits_out: Mutex<Vec<f32>>,
    /// Per-rank saved state snapshot buffers written during `WorkerCmd::SaveState`.
    snapshot_out: Mutex<Vec<Vec<u8>>>,
    /// Initialization results from each worker.
    init_results: Mutex<Vec<Option<Result<WorkerInitInfo, String>>>>,
    done_workers: AtomicUsize,
}

struct CoordState {
    epoch: u64,
    cmd: WorkerCmd,
    first_err: Option<String>,
}

enum StepItem {
    Op {
        kernel: UploadedKernel,
        grid: (u32, u16, u16),
        params: [u8; 112],
        param_len: usize,
        wait_before: bool,
    },
    SysMembar,
    SemRelease { va: u64, val: u32 },
    SemAcquireGeq { va: u64, val: u32 },
    InvalidateL1,
    HostAllReduceAdd { n_elems: u32 },
}

struct RankWorker {
    rank: usize,
    tp: usize,
    dev: VoltaDevice,
    cfg: Qwen35ArchConfig,
    max_seq: usize,
    stg_id: usize,
    emb_sys_id: usize,
    emb_sys_va: u64,
    out_token_sys_id: usize,
    out_token_sys_va: u64,
    ar_out_sys_va: u64,
    ar_in_sys_va: u64,
    gpu_ar: Option<Qwen35GpuArMesh>,
    use_dp4a: bool,
    use_fused_norm: bool,
    use_batch_prefill: bool,
    prefill: Option<PrefillScratch>,
    kernels: Qwen35Kernels,
    layers: Vec<Qwen35LayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    // Sharded dimensions
    h_k_local: usize,
    h_v_local: usize,
    conv_channels_local: usize,
    n_heads_local: usize,
    n_kv_local: usize,
    gqa_ratio_local: usize,
    #[allow(dead_code)]
    inter_local: usize,
    v_start: usize,
    vocab_local: usize,
    // Scratch VRAM VAs (contiguous blocks for fused concat projections!)
    va_x: u64,
    va_x_norm: u64,
    va_xq: u64,
    va_xds: u64,
    va_qkv: u64,     // contiguous with va_z = va_qkv + conv_channels_local * 4
    va_conv_out: u64,
    va_z: u64,
    va_alpha: u64,   // contiguous with va_beta = va_alpha + h_v_local * 4
    va_beta: u64,
    va_gqa_q: u64,   // contiguous with va_k_tmp (+q_full_local*4) and va_v_tmp (+kv_local*4)
    va_attn_out: u64,
    va_o_gated: u64,
    va_k_tmp: u64,
    va_v_tmp: u64,
    va_k_normed: u64,
    va_ffn_gate: u64,
    va_ffn_up: u64,
    va_ffn_act: u64,
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_iq3s_lut: u64,
    va_iq3xxs_lut: u64,
    va_state_base: u64,
    state_slab_bytes: usize,
    emb_scratch: Vec<f32>,
    logits_shard_bytes: Vec<u8>,
}

impl RankWorker {
    fn init(
        rank: usize,
        gpu_id: usize,
        max_seq: usize,
        source: &Qwen35ModelSource,
        coord: &SharedCoord,
    ) -> Result<(Self, WorkerInitInfo), String> {
        let tp = coord.tp;
        let cfg = source.cfg.clone();
        let mut dev = VoltaDevice::open_any(Some(gpu_id))?;
        let arch = dev.arch();
        let allow_iq4 = matches!(
            arch,
            GpuArchKind::VoltaSm70 | GpuArchKind::PascalSm60 | GpuArchKind::PascalSm61
        );
        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;
        let emb_sys_id = dev.alloc_sysmem((cfg.hidden_dim * 4).max(4096))?;
        dev.buf_mut(emb_sys_id).as_mut_slice().fill(0);
        let emb_sys_va = dev.buf(emb_sys_id).gpu_va;
        let out_token_sys_id = dev.alloc_sysmem(4096)?;
        dev.buf_mut(out_token_sys_id).as_mut_slice()[..16].fill(0);
        let out_token_sys_va = dev.buf(out_token_sys_id).gpu_va;

        // Host AllReduce fallback sysmem buffers (tiny: 2 × hidden_dim * 4 B, e.g. 40 KiB)
        let ar_host_bytes = (cfg.hidden_dim * 4).max(4096);
        let ar_out_id = dev.alloc_sysmem(ar_host_bytes)?;
        let ar_in_id = dev.alloc_sysmem(ar_host_bytes)?;
        let ar_out_sys_va = dev.buf(ar_out_id).gpu_va;
        let ar_in_sys_va = dev.buf(ar_in_id).gpu_va;
        let ar_out_cpu = dev.buf(ar_out_id).cpu_ptr as *mut f32;
        let ar_in_cpu = dev.buf(ar_in_id).cpu_ptr as *mut f32;
        coord.hub.register_rank(rank, ar_out_cpu, ar_in_cpu);

        // Setup Zero-Host GPU-Resident AllReduce mesh on Volta TP ∈ 2..=4 (unless VOLTA_GPU_AR=0)
        let gpu_ar_pref = std::env::var("VOLTA_GPU_AR").unwrap_or_else(|_| "1".to_string());
        let want_gpu_ar = matches!(tp, 2 | 3 | 4)
            && arch == GpuArchKind::VoltaSm70
            && !matches!(
                gpu_ar_pref.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            );
        let gpu_ar = if want_gpu_ar {
            let slot_bytes = (cfg.hidden_dim * 4 + 4095) & !4095;
            let pf_slot_bytes = (PREFILL_CHUNK_M * cfg.hidden_dim * 2 + 4095) & !4095;
            let ar_ring_id = dev.alloc_sysmem(AR_RING_SLOTS * slot_bytes)?;
            let pf_ar_ring_id = dev.alloc_sysmem(2 * pf_slot_bytes)?;
            let sig_id = dev.alloc_sysmem(4096)?;
            dev.buf_mut(sig_id).as_mut_slice().fill(0);
            let my_ar_h = dev.peer_export_sysmem(ar_ring_id);
            let my_pf_ar_h = dev.peer_export_sysmem(pf_ar_ring_id);
            let my_sig_h = dev.peer_export_sysmem(sig_id);
            {
                let mut rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                rdv.ar_handles[rank] = Some(my_ar_h);
                rdv.pf_ar_handles[rank] = Some(my_pf_ar_h);
                rdv.sig_handles[rank] = Some(my_sig_h);
                rdv.map_ok[rank] = true;
            }
            coord.bar1.wait();
            let (ar_hs, pf_ar_hs, sig_hs) = {
                let rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                (rdv.ar_handles, rdv.pf_ar_handles, rdv.sig_handles)
            };
            let mut my_ok = true;
            for p in 0..tp {
                if p == rank {
                    continue;
                }
                if dev.map_peer_sysmem(ar_hs[p].unwrap()).is_err()
                    || dev.map_peer_sysmem(pf_ar_hs[p].unwrap()).is_err()
                    || dev.map_peer_sysmem(sig_hs[p].unwrap()).is_err()
                {
                    my_ok = false;
                    break;
                }
            }
            {
                let mut rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                rdv.map_ok[rank] = my_ok;
            }
            coord.bar2.wait();
            let all_ok = {
                let rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                (0..tp).all(|r| rdv.map_ok[r])
            };
            if all_ok {
                let mut src_vas = [0u64; 4];
                let mut pf_src_vas = [0u64; 4];
                let mut sig_vas = [0u64; 4];
                for r in 0..tp {
                    src_vas[r] = ar_hs[r].unwrap().gpu_va;
                    pf_src_vas[r] = pf_ar_hs[r].unwrap().gpu_va;
                    sig_vas[r] = sig_hs[r].unwrap().gpu_va;
                }
                Some(Qwen35GpuArMesh {
                    tp,
                    slot_bytes,
                    src_vas,
                    pf_slot_bytes,
                    pf_src_vas,
                    sig_vas,
                    seq: 0,
                })
            } else {
                None
            }
        } else {
            None
        };

        // 1. Upload architecture-specific audited SASS kernels
        let kernels = match arch {
            GpuArchKind::VoltaSm70 => upload_kernels_sm70(&mut dev, stg_id, tp)?,
            #[cfg(feature = "nvidia-sm120")]
            GpuArchKind::BlackwellSm120 => upload_kernels_sm120(&mut dev, stg_id)?,
            #[cfg(not(feature = "nvidia-sm120"))]
            GpuArchKind::BlackwellSm120 => {
                return Err("sm_120a support not compiled in; rebuild with --features nvidia-sm120".into());
            }
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchKind::PascalSm60 | GpuArchKind::PascalSm61 => {
                let s = crate::qwen35_pascal::upload_qwen35_kernel_slots_sm6x(&mut dev, stg_id, arch)?;
                let mk = |k: crate::qwen35_pascal::Sm6xKernelSlot| UploadedKernel {
                    va: k.va, regs: k.regs, barriers: k.barriers, smem_bytes: k.smem_bytes, block_x: k.block_x,
                };
                Qwen35Kernels {
                    rmsnorm: mk(s[0]), swiglu: mk(s[1]), vec_add: mk(s[2]), gpu_ar_reduce_add: None,
                    kv_append: mk(s[3]), gemv_q4g32: mk(s[4]), gemv_q5g32: mk(s[5]), gemv_q6g16: mk(s[6]),
                    gemv_iq4xs: None, gemv_iq4g32: Some(mk(s[7])), gemv_iq3s: None, gemv_iq3xxs: None,
                    gemv_q3g16: None, gemv_iq2g16: None, gemv_q2g16: None,
                    gemv_q8g32: mk(s[8]), gemv_q8g32_smalln: None, gemv_bf16: mk(s[9]),
                    swiglu_q4g32: None, swiglu_q5g32: None, swiglu_q6g16: None,
                    swiglu_iq4xs: None, swiglu_iq4g32: None, swiglu_iq3s: None, swiglu_iq3xxs: None,
                    swiglu_q3g16: None, swiglu_iq2g16: None, swiglu_q2g16: None,
                    swiglu_q8g32: None, swiglu_bf16: None,
                    quantize_q8_1: None,
                    dp4a_gemv_q4g32: None, dp4a_gemv_q5g32: None, dp4a_gemv_q6g16: None,
                    dp4a_gemv_iq4xs: None, dp4a_gemv_iq3s: None, dp4a_gemv_iq3xxs: None,
                    dp4a_gemv_q3g16: None, dp4a_gemv_iq2g16: None,
                    dp4a_swiglu_q4g32: None, dp4a_swiglu_q5g32: None, dp4a_swiglu_q6g16: None,
                    dp4a_swiglu_iq4xs: None, dp4a_swiglu_iq3s: None, dp4a_swiglu_iq3xxs: None,
                    dp4a_swiglu_q3g16: None, dp4a_swiglu_iq2g16: None,
                    fused_rmsnorm_m0: None, fused_rmsnorm_m0_q8: None,
                    fused_add_rmsnorm_tp: None, fused_add_rmsnorm_tp_q8: None,
                    rmsnorm_gated_q8: None, fused_gqa_norm_rope_kv: None,
                    prefill: None,
                    conv1d_silu: mk(s[10]), deltanet_step: mk(s[11]), rmsnorm_gated: mk(s[12]),
                    head_norm_rope_d256: mk(s[13]), attn_d256_gated: mk(s[14]),
                    argmax_s1: mk(s[15]), argmax_s2: mk(s[16]),
                }
            }
            #[cfg(not(feature = "nvidia-sm5x-sm6x"))]
            GpuArchKind::PascalSm60 | GpuArchKind::PascalSm61 => {
                return Err("sm_60/sm_61 support not compiled in; rebuild with --features nvidia-sm5x-sm6x".into());
            }
        };

        // 2. Compute exact local sharded dimensions (supports even and uneven 32-aligned TP!)
        let (_, h_k_local, _, h_v_local) =
            split_deltanet_uneven(cfg.ssm_group_count, cfg.ssm_time_step_rank, rank, tp);
        let ssm_inner_local = h_v_local * cfg.ssm_state_size;
        let conv_channels_local = 2 * h_k_local * cfg.ssm_state_size + ssm_inner_local;
        let gqa_shard = split_gqa_uneven(cfg.n_heads, cfg.n_kv_heads, rank, tp);
        let n_heads_local = gqa_shard.q_count;
        let kv_head_start = gqa_shard.kv_start;
        let n_kv_local = gqa_shard.kv_count;
        let gqa_ratio_local = gqa_shard.gqa_ratio;
        let q_local = n_heads_local * cfg.head_dim;
        let q_full_local = q_local * 2;
        let kv_local = n_kv_local * cfg.head_dim;
        let (ffn_start, inter_local) = split_ffn_uneven(cfg.inter_dim, rank, tp);
        let (v_start, v_end) = vocab_shard_range(cfg.vocab_size, rank, tp);
        let vocab_local = v_end - v_start;

        // 3. Allocate dynamic scratch activation + RoPE table VRAM slab
        // Keep `[va_qkv | va_z]`, `[va_alpha | va_beta]`, and `[va_gqa_q | va_k_tmp | va_v_tmp]`
        // strictly contiguous so concatenated projections write all slices in ONE GEMV launch!
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes.max(256);
            off
        };
        let o_x = slot(cfg.hidden_dim * 4);
        let o_xn = slot(cfg.hidden_dim * 4);
        let max_q8_k = cfg
            .hidden_dim
            .max(inter_local)
            .max(ssm_inner_local)
            .max(q_local);
        let o_xq = slot(max_q8_k);
        let o_xds = slot(((max_q8_k + 31) / 32) * 8);
        let o_qkv = slot((conv_channels_local + ssm_inner_local) * 4);
        let o_z = o_qkv + conv_channels_local * 4;
        let o_conv = slot(conv_channels_local * 4);
        let o_alpha = slot(2 * h_v_local * 4);
        let o_beta = o_alpha + h_v_local * 4;
        let o_gqa_q = slot((q_full_local + 2 * kv_local) * 4);
        let o_kt = o_gqa_q + q_full_local * 4;
        let o_vt = o_kt + kv_local * 4;
        let attn_buf_elems = q_local.max(ssm_inner_local).max(cfg.hidden_dim);
        let o_attn = slot(attn_buf_elems * 4);
        let o_og = slot(attn_buf_elems * 4);
        let o_kn = slot(kv_local * 4);
        let o_fg = slot(inter_local * 4);
        let o_fu = slot(inter_local * 4);
        let o_fa = slot(inter_local * 4);
        let o_logits = slot(vocab_local * 4);
        let o_av = slot(256 * 4);
        let o_ai = slot(256 * 4);
        let rope_bytes = max_seq * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let iq3_lut_bytes = build_iq3_u8x4_lut_bytes();
        let o_iq3_lut = slot(iq3_lut_bytes.len());
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_id = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_id).gpu_va;

        let (cos_tbl, sin_tbl) = build_partial_rope_tables(max_seq, cfg.rope_dim, cfg.rope_freq_base);
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(&mut dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(&mut dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;
        upload_chunked(&mut dev, stg_id, sb_va + o_iq3_lut as u64, &iq3_lut_bytes)?;

        // 4. Allocate zeroed state slab for THIS rank's local DeltaNet states + local KV caches
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes.max(256);
            off
        };
        let mut layer_state_offs = Vec::with_capacity(cfg.num_layers);
        let conv_state_bytes = (cfg.ssm_conv_kernel - 1) * conv_channels_local * 4;
        let ssm_state_bytes = h_v_local * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let kv_one_bytes = max_seq * kv_local * 4;
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn(l) {
                layer_state_offs.push((st_slot(kv_one_bytes), st_slot(kv_one_bytes)));
            } else {
                layer_state_offs.push((st_slot(conv_state_bytes), st_slot(ssm_state_bytes)));
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let fb_total_bytes = (dev.card.fb_mib as usize) * 1024 * 1024;
        if fb_total_bytes > 0 && state_slab_bytes + scratch_sz + 256 * 1024 * 1024 > fb_total_bytes {
            return Err(format!(
                "GPU {} has {:.2} GiB VRAM, insufficient for max_seq={} (KV+DeltaNet state={:.2} GiB + scratch={:.2} GiB)",
                gpu_id,
                fb_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                max_seq,
                state_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                scratch_sz as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        }
        let state_id = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_id).gpu_va;
        zero_vram_chunked(&mut dev, stg_id, va_state_base, state_slab_bytes)?;

        // 5. Pack & upload all layers sharded for THIS rank (parallelized across CPU threads!)
        type MatOff = (PackedQuantKind, usize, usize, usize, u32, u32);
        enum PackedDeltaQkvz {
            Fused(MatOff),
            Separate(MatOff, MatOff),
        }
        enum PackedDeltaAb {
            Fused(MatOff),
            Separate(MatOff, MatOff),
        }
        enum PackedGqaQkv {
            FusedQkv(MatOff),
            FusedQkAndV(MatOff, MatOff),
            QAndFusedKv(MatOff, MatOff),
            Separate(MatOff, MatOff, MatOff),
        }
        enum PackedLayer {
            Delta {
                slab: Vec<u8>,
                attn_norm: usize,
                proj_qkvz: PackedDeltaQkvz,
                proj_ab: PackedDeltaAb,
                ssm_conv1d_w: usize,
                ssm_dt_bias: usize,
                ssm_a: usize,
                ssm_norm: usize,
                w_ssm_out: MatOff,
                post_attn_norm: usize,
                w_ffn_gate: MatOff,
                w_ffn_up: MatOff,
                w_ffn_down: MatOff,
            },
            FullGqa {
                slab: Vec<u8>,
                attn_norm: usize,
                proj_qkv: PackedGqaQkv,
                attn_q_norm: usize,
                attn_k_norm: usize,
                w_o: MatOff,
                post_attn_norm: usize,
                w_ffn_gate: MatOff,
                w_ffn_up: MatOff,
                w_ffn_down: MatOff,
            },
        }

        let qkv_rows = source.deltanet_qkv_row_indices(rank, tp);
        let v_elem_rows = source.deltanet_v_elem_indices(rank, tp);
        let v_head_rows = source.deltanet_v_head_indices(rank, tp);
        let ssm_out_cols = source.deltanet_ssm_out_col_ranges(rank, tp);
        let q_row_start = gqa_shard.q_start * cfg.head_dim * 2;
        let q_row_end = q_row_start + q_full_local;
        let kv_row_start = kv_head_start * cfg.head_dim;
        let kv_row_end = kv_row_start + kv_local;
        let wo_col_start = gqa_shard.q_start * cfg.head_dim;
        let wo_col_end = wo_col_start + q_local;
        let ffn_end = ffn_start + inter_local;

        let total_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let n_threads = (total_cpus / tp.max(1)).clamp(2, 8);

        let packed_layers: Vec<Result<PackedLayer, String>> = std::thread::scope(|s| {
            let chunk = (cfg.num_layers + n_threads - 1) / n_threads;
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let l0 = t * chunk;
                let l1 = (l0 + chunk).min(cfg.num_layers);
                if l0 >= l1 {
                    continue;
                }
                let qkv_rows = &qkv_rows;
                let v_elem_rows = &v_elem_rows;
                let v_head_rows = &v_head_rows;
                let ssm_out_cols = &ssm_out_cols;
                let cfg_ref = &cfg;
                hs.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(l1 - l0);
                    for l in l0..l1 {
                        let gp = |suf: &str| format!("blk.{l}.{suf}");
                        let sp = |suf: &str| format!("layers.{l}.{suf}");
                        let res = if cfg_ref.is_full_attn(l) {
                            (|| -> Result<PackedLayer, String> {
                                let mut sb = SlabBuilder::new();
                                let attn_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("attn_norm.weight"),
                                    &sp("input_layernorm.weight"),
                                    false,
                                )?);
                                let m_q = source.pack_matrix_rows(
                                    &gp("attn_q.weight"),
                                    None,
                                    &sp("self_attn.q_proj.weight"),
                                    q_row_start,
                                    q_row_end,
                                    allow_iq4,
                                )?;
                                let m_k = source.pack_matrix_rows(
                                    &gp("attn_k.weight"),
                                    None,
                                    &sp("self_attn.k_proj.weight"),
                                    kv_row_start,
                                    kv_row_end,
                                    allow_iq4,
                                )?;
                                let m_v = source.pack_matrix_rows(
                                    &gp("attn_v.weight"),
                                    None,
                                    &sp("self_attn.v_proj.weight"),
                                    kv_row_start,
                                    kv_row_end,
                                    allow_iq4,
                                )?;
                                let proj_qkv = if let Some(m_qkv) =
                                    PackedMatrix::concat_rows(&[&m_q, &m_k, &m_v])
                                {
                                    PackedGqaQkv::FusedQkv(sb.push_mat(&m_qkv))
                                } else if let Some(m_qk) =
                                    PackedMatrix::concat_rows(&[&m_q, &m_k])
                                {
                                    PackedGqaQkv::FusedQkAndV(sb.push_mat(&m_qk), sb.push_mat(&m_v))
                                } else if let Some(m_kv) =
                                    PackedMatrix::concat_rows(&[&m_k, &m_v])
                                {
                                    PackedGqaQkv::QAndFusedKv(sb.push_mat(&m_q), sb.push_mat(&m_kv))
                                } else {
                                    PackedGqaQkv::Separate(
                                        sb.push_mat(&m_q),
                                        sb.push_mat(&m_k),
                                        sb.push_mat(&m_v),
                                    )
                                };
                                let attn_q_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("attn_q_norm.weight"),
                                    &sp("self_attn.q_norm.weight"),
                                    false,
                                )?);
                                let attn_k_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("attn_k_norm.weight"),
                                    &sp("self_attn.k_norm.weight"),
                                    false,
                                )?);
                                let w_o = sb.push_mat(&source.pack_matrix_cols(
                                    &gp("attn_output.weight"),
                                    &sp("self_attn.o_proj.weight"),
                                    wo_col_start,
                                    wo_col_end,
                                    allow_iq4,
                                )?);
                                let post_attn_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("post_attention_norm.weight"),
                                    &sp("post_attention_layernorm.weight"),
                                    false,
                                )?);
                                let w_ffn_gate = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ffn_gate.weight"),
                                    None,
                                    &sp("mlp.gate_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                let w_ffn_up = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ffn_up.weight"),
                                    None,
                                    &sp("mlp.up_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                let w_ffn_down = sb.push_mat(&source.pack_matrix_cols(
                                    &gp("ffn_down.weight"),
                                    &sp("mlp.down_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                Ok(PackedLayer::FullGqa {
                                    slab: sb.finish(),
                                    attn_norm,
                                    proj_qkv,
                                    attn_q_norm,
                                    attn_k_norm,
                                    w_o,
                                    post_attn_norm,
                                    w_ffn_gate,
                                    w_ffn_up,
                                    w_ffn_down,
                                })
                            })()
                        } else {
                            (|| -> Result<PackedLayer, String> {
                                let mut sb = SlabBuilder::new();
                                let attn_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("attn_norm.weight"),
                                    &sp("input_layernorm.weight"),
                                    false,
                                )?);
                                let m_qkv = source.pack_matrix_rows_gathered(
                                    &gp("attn_qkv.weight"),
                                    &sp("linear_attn.in_proj_qkv.weight"),
                                    qkv_rows,
                                    allow_iq4,
                                )?;
                                let m_gate = source.pack_matrix_rows_gathered(
                                    &gp("attn_gate.weight"),
                                    &sp("linear_attn.in_proj_z.weight"),
                                    v_elem_rows,
                                    allow_iq4,
                                )?;
                                let proj_qkvz = if let Some(m_qkvz) =
                                    PackedMatrix::concat_rows(&[&m_qkv, &m_gate])
                                {
                                    PackedDeltaQkvz::Fused(sb.push_mat(&m_qkvz))
                                } else {
                                    PackedDeltaQkvz::Separate(
                                        sb.push_mat(&m_qkv),
                                        sb.push_mat(&m_gate),
                                    )
                                };
                                let m_alpha = source.pack_matrix_rows_gathered(
                                    &gp("ssm_alpha.weight"),
                                    &sp("linear_attn.in_proj_a.weight"),
                                    v_head_rows,
                                    allow_iq4,
                                )?;
                                let m_beta = source.pack_matrix_rows_gathered(
                                    &gp("ssm_beta.weight"),
                                    &sp("linear_attn.in_proj_b.weight"),
                                    v_head_rows,
                                    allow_iq4,
                                )?;
                                let proj_ab = if let Some(m_ab) =
                                    PackedMatrix::concat_rows(&[&m_alpha, &m_beta])
                                {
                                    PackedDeltaAb::Fused(sb.push_mat(&m_ab))
                                } else {
                                    PackedDeltaAb::Separate(
                                        sb.push_mat(&m_alpha),
                                        sb.push_mat(&m_beta),
                                    )
                                };
                                let ssm_conv1d_w = sb.push_f32(&source.read_deltanet_conv1d_shard(l, rank, tp)?);
                                let ssm_dt_bias = sb.push_f32(&source.read_deltanet_dt_bias_shard(l, rank, tp)?);
                                let ssm_a = sb.push_f32(&source.read_deltanet_ssm_a_shard(l, rank, tp)?);
                                let ssm_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("ssm_norm.weight"),
                                    &sp("linear_attn.norm.weight"),
                                    true, // standard non-zero-centered weight even in SafeTensors!
                                )?);
                                let w_ssm_out = sb.push_mat(&source.pack_matrix_col_ranges(
                                    &gp("ssm_out.weight"),
                                    &sp("linear_attn.out_proj.weight"),
                                    ssm_out_cols,
                                    allow_iq4,
                                )?);
                                let post_attn_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("post_attention_norm.weight"),
                                    &sp("post_attention_layernorm.weight"),
                                    false,
                                )?);
                                let w_ffn_gate = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ffn_gate.weight"),
                                    None,
                                    &sp("mlp.gate_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                let w_ffn_up = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ffn_up.weight"),
                                    None,
                                    &sp("mlp.up_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                let w_ffn_down = sb.push_mat(&source.pack_matrix_cols(
                                    &gp("ffn_down.weight"),
                                    &sp("mlp.down_proj.weight"),
                                    ffn_start,
                                    ffn_end,
                                    allow_iq4,
                                )?);
                                Ok(PackedLayer::Delta {
                                    slab: sb.finish(),
                                    attn_norm,
                                    proj_qkvz,
                                    proj_ab,
                                    ssm_conv1d_w,
                                    ssm_dt_bias,
                                    ssm_a,
                                    ssm_norm,
                                    w_ssm_out,
                                    post_attn_norm,
                                    w_ffn_gate,
                                    w_ffn_up,
                                    w_ffn_down,
                                })
                            })()
                        };
                        out.push(res);
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(cfg.num_layers);
            for h in hs {
                all.extend(h.join().map_err(|_| "layer pack thread panicked").unwrap());
            }
            all
        });

        let to_mat = |base: u64, t: MatOff| GpuMatrix {
            kind: t.0,
            qs_va: base + t.1 as u64,
            aux_va: if t.2 == 0 { 0 } else { base + t.2 as u64 },
            aux2_va: if t.3 == 0 { 0 } else { base + t.3 as u64 },
            n_rows: t.4,
            k_dim: t.5,
        };
        let mut weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for (l, pl_res) in packed_layers.into_iter().enumerate() {
            let pl = pl_res?;
            let (st0, st1) = layer_state_offs[l];
            match pl {
                PackedLayer::Delta {
                    slab,
                    attn_norm,
                    proj_qkvz,
                    proj_ab,
                    ssm_conv1d_w,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    w_ssm_out,
                    post_attn_norm,
                    w_ffn_gate,
                    w_ffn_up,
                    w_ffn_down,
                } => {
                    let id = dev.alloc_vram(slab.len())?;
                    let base = dev.buf(id).gpu_va;
                    upload_chunked(&mut dev, stg_id, base, &slab)?;
                    weight_bytes += slab.len();
                    let proj_qkvz = match proj_qkvz {
                        PackedDeltaQkvz::Fused(m) => DeltaProjQkvz::Fused(to_mat(base, m)),
                        PackedDeltaQkvz::Separate(a, b) => DeltaProjQkvz::Separate {
                            w_qkv: to_mat(base, a),
                            w_gate: to_mat(base, b),
                        },
                    };
                    let proj_ab = match proj_ab {
                        PackedDeltaAb::Fused(m) => DeltaProjAb::Fused(to_mat(base, m)),
                        PackedDeltaAb::Separate(a, b) => DeltaProjAb::Separate {
                            w_alpha: to_mat(base, a),
                            w_beta: to_mat(base, b),
                        },
                    };
                    layers.push(Qwen35LayerGpu::DeltaNet(DeltaNetLayerGpu {
                        attn_norm: base + attn_norm as u64,
                        proj_qkvz,
                        proj_ab,
                        ssm_conv1d_w: base + ssm_conv1d_w as u64,
                        ssm_dt_bias: base + ssm_dt_bias as u64,
                        ssm_a: base + ssm_a as u64,
                        ssm_norm: base + ssm_norm as u64,
                        w_ssm_out: to_mat(base, w_ssm_out),
                        post_attn_norm: base + post_attn_norm as u64,
                        w_ffn_gate: to_mat(base, w_ffn_gate),
                        w_ffn_up: to_mat(base, w_ffn_up),
                        w_ffn_down: to_mat(base, w_ffn_down),
                        conv_state: va_state_base + st0 as u64,
                        ssm_state: va_state_base + st1 as u64,
                    }));
                }
                PackedLayer::FullGqa {
                    slab,
                    attn_norm,
                    proj_qkv,
                    attn_q_norm,
                    attn_k_norm,
                    w_o,
                    post_attn_norm,
                    w_ffn_gate,
                    w_ffn_up,
                    w_ffn_down,
                } => {
                    let id = dev.alloc_vram(slab.len())?;
                    let base = dev.buf(id).gpu_va;
                    upload_chunked(&mut dev, stg_id, base, &slab)?;
                    weight_bytes += slab.len();
                    let proj_qkv = match proj_qkv {
                        PackedGqaQkv::FusedQkv(m) => GqaProjQkv::FusedQkv(to_mat(base, m)),
                        PackedGqaQkv::FusedQkAndV(a, b) => GqaProjQkv::FusedQkAndV {
                            w_qk: to_mat(base, a),
                            w_v: to_mat(base, b),
                        },
                        PackedGqaQkv::QAndFusedKv(a, b) => GqaProjQkv::QAndFusedKv {
                            w_q: to_mat(base, a),
                            w_kv: to_mat(base, b),
                        },
                        PackedGqaQkv::Separate(a, b, c) => GqaProjQkv::Separate {
                            w_q: to_mat(base, a),
                            w_k: to_mat(base, b),
                            w_v: to_mat(base, c),
                        },
                    };
                    layers.push(Qwen35LayerGpu::FullGqa(FullGqaLayerGpu {
                        attn_norm: base + attn_norm as u64,
                        proj_qkv,
                        attn_q_norm: base + attn_q_norm as u64,
                        attn_k_norm: base + attn_k_norm as u64,
                        w_o: to_mat(base, w_o),
                        post_attn_norm: base + post_attn_norm as u64,
                        w_ffn_gate: to_mat(base, w_ffn_gate),
                        w_ffn_up: to_mat(base, w_ffn_up),
                        w_ffn_down: to_mat(base, w_ffn_down),
                        k_cache: va_state_base + st0 as u64,
                        v_cache: va_state_base + st1 as u64,
                    }));
                }
            }
        }

        // 6. Pack & upload output_norm + THIS rank's vocab-parallel LM head shard `[v_start..v_end)`
        let out_norm = source.read_norm_f32("output_norm.weight", "norm.weight", false)?;
        let out_mat = source.pack_lm_head_shard(v_start, v_end, allow_iq4, n_threads)?;
        let mut head_sb = SlabBuilder::new();
        let on_off = head_sb.push_f32(&out_norm);
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(&mut dev, stg_id, head_base, &head_slab)?;
        weight_bytes += head_slab.len();
        let va_output_norm = head_base + on_off as u64;
        let w_output = to_mat(head_base, ow_t);

        let gpu_ar_enabled = gpu_ar.is_some();
        let dp4a_env = std::env::var("DYALITH_DP4A").unwrap_or_else(|_| "1".to_string());
        let use_dp4a = arch == GpuArchKind::VoltaSm70
            && kernels.quantize_q8_1.is_some()
            && cfg.hidden_dim % 32 == 0
            && !matches!(
                dp4a_env.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            );
        let use_fused_norm = arch == GpuArchKind::VoltaSm70
            && kernels.fused_rmsnorm_m0.is_some()
            && kernels.fused_add_rmsnorm_tp.is_some()
            && cfg.hidden_dim <= 8192
            && cfg.hidden_dim % 32 == 0
            && (tp == 1 || gpu_ar_enabled);
        let pf_env = std::env::var("DYALITH_BATCH_PREFILL").unwrap_or_else(|_| "1".to_string());
        let want_batch_prefill = use_fused_norm
            && kernels.prefill.is_some()
            && cfg.head_dim == 256
            && cfg.rope_dim == 64
            && cfg.ssm_state_size == 128
            && cfg.ssm_conv_kernel == 4
            && !matches!(
                pf_env.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            );
        let prefill = if want_batch_prefill {
            let mut max_quant_nk = 0usize;
            let mut consider = |m: GpuMatrix| {
                if !(m.kind == PackedQuantKind::Bf16 && m.n_rows % 64 == 0) {
                    let n_pad = ((m.n_rows as usize) + 127) & !127;
                    max_quant_nk = max_quant_nk.max(n_pad * (m.k_dim as usize));
                }
            };
            for layer in &layers {
                match layer {
                    Qwen35LayerGpu::DeltaNet(dn) => {
                        match dn.proj_qkvz {
                            DeltaProjQkvz::Fused(m) => consider(m),
                            DeltaProjQkvz::Separate { w_qkv, w_gate } => {
                                consider(w_qkv);
                                consider(w_gate);
                            }
                        }
                        match dn.proj_ab {
                            DeltaProjAb::Fused(m) => consider(m),
                            DeltaProjAb::Separate { w_alpha, w_beta } => {
                                consider(w_alpha);
                                consider(w_beta);
                            }
                        }
                        consider(dn.w_ssm_out);
                        consider(dn.w_ffn_gate);
                        consider(dn.w_ffn_up);
                        consider(dn.w_ffn_down);
                    }
                    Qwen35LayerGpu::FullGqa(gqa) => {
                        match gqa.proj_qkv {
                            GqaProjQkv::FusedQkv(m) => consider(m),
                            GqaProjQkv::FusedQkAndV { w_qk, w_v } => {
                                consider(w_qk);
                                consider(w_v);
                            }
                            GqaProjQkv::QAndFusedKv { w_q, w_kv } => {
                                consider(w_q);
                                consider(w_kv);
                            }
                            GqaProjQkv::Separate { w_q, w_k, w_v } => {
                                consider(w_q);
                                consider(w_k);
                                consider(w_v);
                            }
                        }
                        consider(gqa.w_o);
                        consider(gqa.w_ffn_gate);
                        consider(gqa.w_ffn_up);
                        consider(gqa.w_ffn_down);
                    }
                }
            }
            let mut ps = 0usize;
            let mut pslot = |bytes: usize| -> usize {
                let off = (ps + 255) & !255;
                ps = off + bytes.max(256);
                off
            };
            let m_c = PREFILL_CHUNK_M;
            let po_x = pslot(m_c * cfg.hidden_dim * 4);
            let po_xn = pslot(m_c * cfg.hidden_dim * 4);
            let po_af16 = pslot(m_c * max_q8_k * 2);
            let po_b0 = pslot(m_c * (conv_channels_local + ssm_inner_local).max(q_full_local + 2 * kv_local).max(inter_local) * 4);
            let po_b1 = pslot(m_c * conv_channels_local.max(q_local).max(inter_local) * 4);
            let po_b2 = pslot(m_c * ssm_inner_local.max(q_local).max(inter_local).max(cfg.hidden_dim) * 4);
            let po_b3 = pslot(m_c * ssm_inner_local.max(kv_local * 2).max(cfg.hidden_dim) * 4);
            let po_ab = pslot(m_c * 256 * 4);
            let po_ar_bf16 = pslot(m_c * cfg.hidden_dim * 2);
            let po_wf16 = pslot(max_quant_nk * 2);
            let zero_bytes = po_wf16;
            let pf_total = ((ps + 4095) & !4095).max(4096);
            let pf_id = dev.alloc_vram(pf_total)?;
            let pf_base = dev.buf(pf_id).gpu_va;
            // Zero activation scratch once so tail-chunk padded rows m_real..m_pad are always finite!
            zero_vram_chunked(&mut dev, stg_id, pf_base, zero_bytes)?;
            Some(PrefillScratch {
                va_x: pf_base + po_x as u64,
                va_x_norm: pf_base + po_xn as u64,
                va_a_f16: pf_base + po_af16 as u64,
                va_buf0: pf_base + po_b0 as u64,
                va_buf1: pf_base + po_b1 as u64,
                va_buf2: pf_base + po_b2 as u64,
                va_buf3: pf_base + po_b3 as u64,
                va_ab: pf_base + po_ab as u64,
                va_ar_bf16: pf_base + po_ar_bf16 as u64,
                va_w_f16: pf_base + po_wf16 as u64,
            })
        } else {
            None
        };
        let use_batch_prefill = prefill.is_some();
        let mut worker = Self {
            rank,
            tp,
            dev,
            cfg: cfg.clone(),
            max_seq,
            stg_id,
            emb_sys_id,
            emb_sys_va,
            out_token_sys_id,
            out_token_sys_va,
            ar_out_sys_va,
            ar_in_sys_va,
            gpu_ar,
            use_dp4a,
            use_fused_norm,
            use_batch_prefill,
            prefill,
            kernels,
            layers,
            va_output_norm,
            w_output,
            h_k_local,
            h_v_local,
            conv_channels_local,
            n_heads_local,
            n_kv_local,
            gqa_ratio_local,
            inter_local,
            v_start,
            vocab_local,
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_xq: sb_va + o_xq as u64,
            va_xds: sb_va + o_xds as u64,
            va_qkv: sb_va + o_qkv as u64,
            va_conv_out: sb_va + o_conv as u64,
            va_z: sb_va + o_z as u64,
            va_alpha: sb_va + o_alpha as u64,
            va_beta: sb_va + o_beta as u64,
            va_gqa_q: sb_va + o_gqa_q as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_o_gated: sb_va + o_og as u64,
            va_k_tmp: sb_va + o_kt as u64,
            va_v_tmp: sb_va + o_vt as u64,
            va_k_normed: sb_va + o_kn as u64,
            va_ffn_gate: sb_va + o_fg as u64,
            va_ffn_up: sb_va + o_fu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_iq3s_lut: sb_va + o_iq3_lut as u64,
            va_iq3xxs_lut: sb_va + o_iq3_lut as u64 + 2048,
            va_state_base,
            state_slab_bytes,
            emb_scratch: vec![0.0f32; cfg.hidden_dim],
            logits_shard_bytes: Vec::new(),
        };

        let ops_per_decode_token = worker.count_ops_per_decode_token();
        let info = WorkerInitInfo {
            arch,
            gpu_ar_enabled,
            weight_bytes,
            state_bytes: state_slab_bytes,
            ops_per_decode_token,
        };
        Ok((worker, info))
    }

    fn reset_state(&mut self) -> Result<(), String> {
        zero_vram_chunked(&mut self.dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    fn save_state_snapshot(&mut self, used_seq: usize, coord: &SharedCoord) -> Result<(), String> {
        if used_seq > self.max_seq {
            return Err(format!("save_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * self.conv_channels_local * 4;
        let ssm_bytes = self.h_v_local * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        let kv_used_bytes = used_seq * self.n_kv_local * self.cfg.head_dim * 4;
        let mut total = 0usize;
        for layer in &self.layers {
            match layer {
                Qwen35LayerGpu::DeltaNet(_) => total += conv_bytes + ssm_bytes,
                Qwen35LayerGpu::FullGqa(_) => total += 2 * kv_used_bytes,
            }
        }
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        for layer in &self.layers {
            match layer {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    download_chunked(&mut self.dev, self.stg_id, dn.conv_state, &mut buf[off..off + conv_bytes])?;
                    off += conv_bytes;
                    download_chunked(&mut self.dev, self.stg_id, dn.ssm_state, &mut buf[off..off + ssm_bytes])?;
                    off += ssm_bytes;
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    if kv_used_bytes > 0 {
                        download_chunked(&mut self.dev, self.stg_id, gqa.k_cache, &mut buf[off..off + kv_used_bytes])?;
                        off += kv_used_bytes;
                        download_chunked(&mut self.dev, self.stg_id, gqa.v_cache, &mut buf[off..off + kv_used_bytes])?;
                        off += kv_used_bytes;
                    }
                }
            }
        }
        let mut out = coord.snapshot_out.lock().unwrap_or_else(|e| e.into_inner());
        out[self.rank] = buf;
        Ok(())
    }

    fn restore_state_snapshot(&mut self, snapshot: &Qwen35StateSnapshot) -> Result<(), String> {
        let used_seq = snapshot.used_seq;
        if used_seq > self.max_seq {
            return Err(format!("restore_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let src = snapshot
            .per_rank
            .get(self.rank)
            .ok_or_else(|| format!("missing snapshot payload for rank {}", self.rank))?;
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * self.conv_channels_local * 4;
        let ssm_bytes = self.h_v_local * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        let kv_used_bytes = used_seq * self.n_kv_local * self.cfg.head_dim * 4;
        let mut off = 0usize;
        for layer in &self.layers {
            match layer {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    if off + conv_bytes + ssm_bytes > src.len() {
                        return Err("truncated DeltaNet state snapshot".to_string());
                    }
                    upload_chunked(&mut self.dev, self.stg_id, dn.conv_state, &src[off..off + conv_bytes])?;
                    off += conv_bytes;
                    upload_chunked(&mut self.dev, self.stg_id, dn.ssm_state, &src[off..off + ssm_bytes])?;
                    off += ssm_bytes;
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    if kv_used_bytes > 0 {
                        if off + 2 * kv_used_bytes > src.len() {
                            return Err("truncated GQA KV snapshot".to_string());
                        }
                        upload_chunked(&mut self.dev, self.stg_id, gqa.k_cache, &src[off..off + kv_used_bytes])?;
                        off += kv_used_bytes;
                        upload_chunked(&mut self.dev, self.stg_id, gqa.v_cache, &src[off..off + kv_used_bytes])?;
                        off += kv_used_bytes;
                    }
                }
            }
        }
        Ok(())
    }

    fn count_ops_per_decode_token(&mut self) -> usize {
        // Compute ops/token without advancing GPU-AR sequence permanently
        let saved_seq = self.gpu_ar.as_ref().map(|g| g.seq).unwrap_or(0);
        let plan = self.build_token_steps(0, true, false);
        if let Some(ref mut g) = self.gpu_ar {
            g.seq = saved_seq;
        }
        plan.iter().filter(|s| matches!(s, StepItem::Op { .. })).count()
    }

    fn push_quantize_q8_1(
        plan: &mut Vec<StepItem>,
        k: UploadedKernel,
        p_x: u64,
        p_xq: u64,
        p_xds: u64,
        k_dim: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_xq.to_le_bytes());
        p[16..24].copy_from_slice(&p_xds.to_le_bytes());
        p[24..28].copy_from_slice(&k_dim.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: k,
            grid: ((k_dim + 127) / 128, 1, 1),
            params: p,
            param_len: 32,
            wait_before: wait,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_fused_rmsnorm_m0(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35Kernels,
        p_x_in: u64,
        p_w: u64,
        p_x_out: u64,
        p_y: u64,
        q8_dst: Option<(u64, u64)>,
        h: u32,
        eps: f32,
        rows: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_x_in.to_le_bytes());
        p[8..16].copy_from_slice(&p_w.to_le_bytes());
        p[16..24].copy_from_slice(&p_x_out.to_le_bytes());
        p[24..32].copy_from_slice(&p_y.to_le_bytes());
        let (kernel, param_len) = if let Some((p_yq, p_yds)) = q8_dst {
            p[32..40].copy_from_slice(&p_yq.to_le_bytes());
            p[40..48].copy_from_slice(&p_yds.to_le_bytes());
            p[48..52].copy_from_slice(&h.to_le_bytes());
            p[52..56].copy_from_slice(&eps.to_le_bytes());
            (ks.fused_rmsnorm_m0_q8.expect("fused_rmsnorm_m0_q8 missing"), 56)
        } else {
            p[32..36].copy_from_slice(&h.to_le_bytes());
            p[36..40].copy_from_slice(&eps.to_le_bytes());
            (ks.fused_rmsnorm_m0.expect("fused_rmsnorm_m0 missing"), 40)
        };
        plan.push(StepItem::Op {
            kernel,
            grid: (rows, 1, 1),
            params: p,
            param_len,
            wait_before: wait,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_fused_add_rmsnorm_tp(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35Kernels,
        tp: usize,
        p_x: u64,
        sources: &[u64],
        p_w: u64,
        p_y: u64,
        q8_dst: Option<(u64, u64)>,
        h: u32,
        eps: f32,
        rows: u32,
        wait: bool,
    ) {
        debug_assert!((1..=4).contains(&tp) && sources.len() == tp);
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        let mut off = 8usize;
        for &src in sources {
            p[off..off + 8].copy_from_slice(&src.to_le_bytes());
            off += 8;
        }
        p[off..off + 8].copy_from_slice(&p_w.to_le_bytes());
        off += 8;
        p[off..off + 8].copy_from_slice(&p_y.to_le_bytes());
        off += 8;
        let (kernel, param_len) = if let Some((p_yq, p_yds)) = q8_dst {
            p[off..off + 8].copy_from_slice(&p_yq.to_le_bytes());
            p[off + 8..off + 16].copy_from_slice(&p_yds.to_le_bytes());
            p[off + 16..off + 20].copy_from_slice(&h.to_le_bytes());
            p[off + 20..off + 24].copy_from_slice(&eps.to_le_bytes());
            (ks.fused_add_rmsnorm_tp_q8.expect("fused_add_rmsnorm_tp_q8 missing"), off + 24)
        } else {
            p[off..off + 4].copy_from_slice(&h.to_le_bytes());
            p[off + 4..off + 8].copy_from_slice(&eps.to_le_bytes());
            (ks.fused_add_rmsnorm_tp.expect("fused_add_rmsnorm_tp missing"), off + 8)
        };
        plan.push(StepItem::Op {
            kernel,
            grid: (rows, 1, 1),
            params: p,
            param_len,
            wait_before: wait,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gemv_auto(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35Kernels,
        iq3_luts: (u64, u64),
        m: GpuMatrix,
        p_x: u64,
        q8_in: Option<(u64, u64)>,
        p_y: u64,
        wait: bool,
    ) {
        if let Some((p_xq, p_xds)) = q8_in {
            if kind_uses_dp4a(m.kind) && m.k_dim % 32 == 0 {
                let mut p = [0u8; 112];
                let grid = ((m.n_rows + 7) / 8, 1, 1);
                match m.kind {
                    PackedQuantKind::Q4G32Bf16
                    | PackedQuantKind::Q5G32Bf16
                    | PackedQuantKind::Iq4XsNative => {
                        let kernel = match m.kind {
                            PackedQuantKind::Q4G32Bf16 => ks.dp4a_gemv_q4g32,
                            PackedQuantKind::Q5G32Bf16 => ks.dp4a_gemv_q5g32,
                            PackedQuantKind::Iq4XsNative => ks.dp4a_gemv_iq4xs,
                            _ => unreachable!(),
                        };
                        if let Some(kernel) = kernel {
                            p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                            p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                            p[16..24].copy_from_slice(&p_xq.to_le_bytes());
                            p[24..32].copy_from_slice(&p_xds.to_le_bytes());
                            p[32..40].copy_from_slice(&p_y.to_le_bytes());
                            p[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                            p[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel,
                                grid,
                                params: p,
                                param_len: 48,
                                wait_before: wait,
                            });
                            return;
                        }
                    }
                    PackedQuantKind::Q6G16Bf16
                    | PackedQuantKind::Q3G16F16
                    | PackedQuantKind::Iq2G16F16 => {
                        let kernel = match m.kind {
                            PackedQuantKind::Q6G16Bf16 => ks.dp4a_gemv_q6g16,
                            PackedQuantKind::Q3G16F16 => ks.dp4a_gemv_q3g16,
                            PackedQuantKind::Iq2G16F16 => ks.dp4a_gemv_iq2g16,
                            _ => unreachable!(),
                        };
                        if let Some(kernel) = kernel {
                            p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                            p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                            p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                            p[24..32].copy_from_slice(&p_xq.to_le_bytes());
                            p[32..40].copy_from_slice(&p_xds.to_le_bytes());
                            p[40..48].copy_from_slice(&p_y.to_le_bytes());
                            p[48..52].copy_from_slice(&m.n_rows.to_le_bytes());
                            p[52..56].copy_from_slice(&m.k_dim.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel,
                                grid,
                                params: p,
                                param_len: 56,
                                wait_before: wait,
                            });
                            return;
                        }
                    }
                    PackedQuantKind::Iq3SNative | PackedQuantKind::Iq3XxsNative => {
                        let (lut_va, kernel) = match m.kind {
                            PackedQuantKind::Iq3SNative => (iq3_luts.0, ks.dp4a_gemv_iq3s),
                            PackedQuantKind::Iq3XxsNative => (iq3_luts.1, ks.dp4a_gemv_iq3xxs),
                            _ => unreachable!(),
                        };
                        if let Some(kernel) = kernel {
                            p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                            p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                            p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                            p[24..32].copy_from_slice(&lut_va.to_le_bytes());
                            p[32..40].copy_from_slice(&p_xq.to_le_bytes());
                            p[40..48].copy_from_slice(&p_xds.to_le_bytes());
                            p[48..56].copy_from_slice(&p_y.to_le_bytes());
                            p[56..60].copy_from_slice(&m.n_rows.to_le_bytes());
                            p[60..64].copy_from_slice(&m.k_dim.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel,
                                grid,
                                params: p,
                                param_len: 64,
                                wait_before: wait,
                            });
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        Self::push_gemv(plan, ks, iq3_luts, m, p_x, p_y, wait);
    }

    fn push_rmsnorm(
        plan: &mut Vec<StepItem>,
        k: UploadedKernel,
        p_x: u64,
        p_w: u64,
        p_y: u64,
        h: u32,
        eps: f32,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_w.to_le_bytes());
        p[16..24].copy_from_slice(&p_y.to_le_bytes());
        p[24..28].copy_from_slice(&h.to_le_bytes());
        p[28..32].copy_from_slice(&eps.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: k,
            grid: (1, 1, 1),
            params: p,
            param_len: 32,
            wait_before: wait,
        });
    }

    fn push_gemv(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35Kernels,
        iq3_luts: (u64, u64),
        m: GpuMatrix,
        p_x: u64,
        p_y: u64,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        let grid = ((m.n_rows + 7) / 8, 1, 1);
        match m.kind {
            PackedQuantKind::Q6G16Bf16
            | PackedQuantKind::Q3G16F16
            | PackedQuantKind::Iq2G16F16 => {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&p_x.to_le_bytes());
                p[32..40].copy_from_slice(&p_y.to_le_bytes());
                p[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                let kernel = match m.kind {
                    PackedQuantKind::Q6G16Bf16 => ks.gemv_q6g16,
                    PackedQuantKind::Q3G16F16 => ks.gemv_q3g16.expect("Q3G16 kernel missing"),
                    PackedQuantKind::Iq2G16F16 => ks.gemv_iq2g16.expect("IQ2G16 kernel missing"),
                    _ => unreachable!(),
                };
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len: 48,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Iq3SNative | PackedQuantKind::Iq3XxsNative => {
                let (lut_va, kernel) = match m.kind {
                    PackedQuantKind::Iq3SNative => (iq3_luts.0, ks.gemv_iq3s.expect("IQ3_S kernel missing")),
                    PackedQuantKind::Iq3XxsNative => (iq3_luts.1, ks.gemv_iq3xxs.expect("IQ3_XXS kernel missing")),
                    _ => unreachable!(),
                };
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&lut_va.to_le_bytes());
                p[32..40].copy_from_slice(&p_x.to_le_bytes());
                p[40..48].copy_from_slice(&p_y.to_le_bytes());
                p[48..52].copy_from_slice(&m.n_rows.to_le_bytes());
                p[52..56].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len: 56,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Bf16 => {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&p_x.to_le_bytes());
                p[16..24].copy_from_slice(&p_y.to_le_bytes());
                p[24..28].copy_from_slice(&m.n_rows.to_le_bytes());
                p[28..32].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.gemv_bf16,
                    grid,
                    params: p,
                    param_len: 32,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Q4G32Bf16
            | PackedQuantKind::Q5G32Bf16
            | PackedQuantKind::Iq4XsNative
            | PackedQuantKind::Iq4G32F32
            | PackedQuantKind::Q2G16Bf16
            | PackedQuantKind::Q8G32F32 => {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&p_x.to_le_bytes());
                p[24..32].copy_from_slice(&p_y.to_le_bytes());
                p[32..36].copy_from_slice(&m.n_rows.to_le_bytes());
                p[36..40].copy_from_slice(&m.k_dim.to_le_bytes());
                let kernel = match m.kind {
                    PackedQuantKind::Q4G32Bf16 => ks.gemv_q4g32,
                    PackedQuantKind::Q5G32Bf16 => ks.gemv_q5g32,
                    PackedQuantKind::Iq4XsNative => ks.gemv_iq4xs.expect("IQ4_XS kernel missing"),
                    PackedQuantKind::Iq4G32F32 => ks.gemv_iq4g32.expect("IQ4 kernel missing"),
                    PackedQuantKind::Q2G16Bf16 => ks.gemv_q2g16.expect("Q2G16 kernel missing"),
                    PackedQuantKind::Q8G32F32 => {
                        if m.n_rows <= 256 {
                            if let Some(ks_sm) = ks.gemv_q8g32_smalln {
                                plan.push(StepItem::Op {
                                    kernel: ks_sm,
                                    grid: (m.n_rows, 1, 1),
                                    params: p,
                                    param_len: 40,
                                    wait_before: wait,
                                });
                                return;
                            }
                        }
                        ks.gemv_q8g32
                    }
                    _ => unreachable!(),
                };
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len: 40,
                    wait_before: wait,
                });
            }
        }
    }

    /// Emit fused `y = silu(W_gate * x) * (W_up * x)` in ONE launch (preferring DP4A when `q8_in`
    /// is available and format benefits from `IDP.4A.S8.S8`, else FP32 turbo fused-SwiGLU, else
    /// 3-launch fallback).
    #[allow(clippy::too_many_arguments)]
    fn push_ffn_gate_up_swiglu(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35Kernels,
        iq3_luts: (u64, u64),
        w_gate: GpuMatrix,
        w_up: GpuMatrix,
        p_x: u64,
        q8_in: Option<(u64, u64)>,
        p_gate_tmp: u64,
        p_up_tmp: u64,
        p_out: u64,
        wait: bool,
    ) {
        if w_gate.kind == w_up.kind && w_gate.n_rows == w_up.n_rows && w_gate.k_dim == w_up.k_dim {
            if let Some((p_xq, p_xds)) = q8_in {
                if kind_uses_dp4a(w_gate.kind) && w_gate.k_dim % 32 == 0 {
                    let dp4a_k = match w_gate.kind {
                        PackedQuantKind::Q4G32Bf16 => ks.dp4a_swiglu_q4g32,
                        PackedQuantKind::Q5G32Bf16 => ks.dp4a_swiglu_q5g32,
                        PackedQuantKind::Q6G16Bf16 => ks.dp4a_swiglu_q6g16,
                        PackedQuantKind::Iq4XsNative => ks.dp4a_swiglu_iq4xs,
                        PackedQuantKind::Iq3SNative => ks.dp4a_swiglu_iq3s,
                        PackedQuantKind::Iq3XxsNative => ks.dp4a_swiglu_iq3xxs,
                        PackedQuantKind::Q3G16F16 => ks.dp4a_swiglu_q3g16,
                        PackedQuantKind::Iq2G16F16 => ks.dp4a_swiglu_iq2g16,
                        _ => None,
                    };
                    if let Some(kernel) = dp4a_k {
                        let mut p = [0u8; 112];
                        let grid = ((w_gate.n_rows + 3) / 4, 1, 1);
                        let param_len = match w_gate.kind {
                            PackedQuantKind::Q4G32Bf16
                            | PackedQuantKind::Q5G32Bf16
                            | PackedQuantKind::Iq4XsNative => {
                                p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                                p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                                p[16..24].copy_from_slice(&w_up.qs_va.to_le_bytes());
                                p[24..32].copy_from_slice(&w_up.aux_va.to_le_bytes());
                                p[32..40].copy_from_slice(&p_xq.to_le_bytes());
                                p[40..48].copy_from_slice(&p_xds.to_le_bytes());
                                p[48..56].copy_from_slice(&p_out.to_le_bytes());
                                p[56..60].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                                p[60..64].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                                64
                            }
                            PackedQuantKind::Q6G16Bf16
                            | PackedQuantKind::Q3G16F16
                            | PackedQuantKind::Iq2G16F16 => {
                                p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                                p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                                p[16..24].copy_from_slice(&w_gate.aux2_va.to_le_bytes());
                                p[24..32].copy_from_slice(&w_up.qs_va.to_le_bytes());
                                p[32..40].copy_from_slice(&w_up.aux_va.to_le_bytes());
                                p[40..48].copy_from_slice(&w_up.aux2_va.to_le_bytes());
                                p[48..56].copy_from_slice(&p_xq.to_le_bytes());
                                p[56..64].copy_from_slice(&p_xds.to_le_bytes());
                                p[64..72].copy_from_slice(&p_out.to_le_bytes());
                                p[72..76].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                                p[76..80].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                                80
                            }
                            PackedQuantKind::Iq3SNative | PackedQuantKind::Iq3XxsNative => {
                                let lut_va = if w_gate.kind == PackedQuantKind::Iq3SNative {
                                    iq3_luts.0
                                } else {
                                    iq3_luts.1
                                };
                                p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                                p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                                p[16..24].copy_from_slice(&w_gate.aux2_va.to_le_bytes());
                                p[24..32].copy_from_slice(&w_up.qs_va.to_le_bytes());
                                p[32..40].copy_from_slice(&w_up.aux_va.to_le_bytes());
                                p[40..48].copy_from_slice(&w_up.aux2_va.to_le_bytes());
                                p[48..56].copy_from_slice(&lut_va.to_le_bytes());
                                p[56..64].copy_from_slice(&p_xq.to_le_bytes());
                                p[64..72].copy_from_slice(&p_xds.to_le_bytes());
                                p[72..80].copy_from_slice(&p_out.to_le_bytes());
                                p[80..84].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                                p[84..88].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                                88
                            }
                            _ => unreachable!(),
                        };
                        plan.push(StepItem::Op {
                            kernel,
                            grid,
                            params: p,
                            param_len,
                            wait_before: wait,
                        });
                        return;
                    }
                }
            }
            let fused_k = match w_gate.kind {
                PackedQuantKind::Q4G32Bf16 => ks.swiglu_q4g32,
                PackedQuantKind::Q5G32Bf16 => ks.swiglu_q5g32,
                PackedQuantKind::Q6G16Bf16 => ks.swiglu_q6g16,
                PackedQuantKind::Iq4XsNative => ks.swiglu_iq4xs,
                PackedQuantKind::Iq4G32F32 => ks.swiglu_iq4g32,
                PackedQuantKind::Iq3SNative => ks.swiglu_iq3s,
                PackedQuantKind::Iq3XxsNative => ks.swiglu_iq3xxs,
                PackedQuantKind::Q3G16F16 => ks.swiglu_q3g16,
                PackedQuantKind::Iq2G16F16 => ks.swiglu_iq2g16,
                PackedQuantKind::Q2G16Bf16 => ks.swiglu_q2g16,
                PackedQuantKind::Q8G32F32 => ks.swiglu_q8g32,
                PackedQuantKind::Bf16 => ks.swiglu_bf16,
            };
            if let Some(kernel) = fused_k {
                let mut p = [0u8; 112];
                let grid = ((w_gate.n_rows + 3) / 4, 1, 1);
                let param_len = match w_gate.kind {
                    PackedQuantKind::Bf16 => {
                        p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                        p[8..16].copy_from_slice(&w_up.qs_va.to_le_bytes());
                        p[16..24].copy_from_slice(&p_x.to_le_bytes());
                        p[24..32].copy_from_slice(&p_out.to_le_bytes());
                        p[32..36].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                        p[36..40].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                        40
                    }
                    PackedQuantKind::Q4G32Bf16
                    | PackedQuantKind::Q5G32Bf16
                    | PackedQuantKind::Iq4XsNative
                    | PackedQuantKind::Iq4G32F32
                    | PackedQuantKind::Q2G16Bf16
                    | PackedQuantKind::Q8G32F32 => {
                        p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                        p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                        p[16..24].copy_from_slice(&w_up.qs_va.to_le_bytes());
                        p[24..32].copy_from_slice(&w_up.aux_va.to_le_bytes());
                        p[32..40].copy_from_slice(&p_x.to_le_bytes());
                        p[40..48].copy_from_slice(&p_out.to_le_bytes());
                        p[48..52].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                        p[52..56].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                        56
                    }
                    PackedQuantKind::Q6G16Bf16
                    | PackedQuantKind::Q3G16F16
                    | PackedQuantKind::Iq2G16F16 => {
                        p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                        p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                        p[16..24].copy_from_slice(&w_gate.aux2_va.to_le_bytes());
                        p[24..32].copy_from_slice(&w_up.qs_va.to_le_bytes());
                        p[32..40].copy_from_slice(&w_up.aux_va.to_le_bytes());
                        p[40..48].copy_from_slice(&w_up.aux2_va.to_le_bytes());
                        p[48..56].copy_from_slice(&p_x.to_le_bytes());
                        p[56..64].copy_from_slice(&p_out.to_le_bytes());
                        p[64..68].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                        p[68..72].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                        72
                    }
                    PackedQuantKind::Iq3SNative | PackedQuantKind::Iq3XxsNative => {
                        let lut_va = if w_gate.kind == PackedQuantKind::Iq3SNative {
                            iq3_luts.0
                        } else {
                            iq3_luts.1
                        };
                        p[0..8].copy_from_slice(&w_gate.qs_va.to_le_bytes());
                        p[8..16].copy_from_slice(&w_gate.aux_va.to_le_bytes());
                        p[16..24].copy_from_slice(&w_gate.aux2_va.to_le_bytes());
                        p[24..32].copy_from_slice(&w_up.qs_va.to_le_bytes());
                        p[32..40].copy_from_slice(&w_up.aux_va.to_le_bytes());
                        p[40..48].copy_from_slice(&w_up.aux2_va.to_le_bytes());
                        p[48..56].copy_from_slice(&lut_va.to_le_bytes());
                        p[56..64].copy_from_slice(&p_x.to_le_bytes());
                        p[64..72].copy_from_slice(&p_out.to_le_bytes());
                        p[72..76].copy_from_slice(&w_gate.n_rows.to_le_bytes());
                        p[76..80].copy_from_slice(&w_gate.k_dim.to_le_bytes());
                        80
                    }
                };
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len,
                    wait_before: wait,
                });
                return;
            }
        }
        Self::push_gemv_auto(plan, ks, iq3_luts, w_gate, p_x, q8_in, p_gate_tmp, wait);
        Self::push_gemv_auto(plan, ks, iq3_luts, w_up, p_x, q8_in, p_up_tmp, false);
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_gate_tmp.to_le_bytes());
        p[8..16].copy_from_slice(&p_up_tmp.to_le_bytes());
        p[16..24].copy_from_slice(&p_out.to_le_bytes());
        p[24..28].copy_from_slice(&w_gate.n_rows.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: ks.swiglu,
            grid: ((w_gate.n_rows + 255) / 256, 1, 1),
            params: p,
            param_len: 28,
            wait_before: true,
        });
    }

    fn push_vec_add(
        plan: &mut Vec<StepItem>,
        k: UploadedKernel,
        p_a: u64,
        p_b: u64,
        p_out: u64,
        n: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&p_a.to_le_bytes());
        p[8..16].copy_from_slice(&p_b.to_le_bytes());
        p[16..24].copy_from_slice(&p_out.to_le_bytes());
        p[24..28].copy_from_slice(&n.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: k,
            grid: ((n + 255) / 256, 1, 1),
            params: p,
            param_len: 28,
            wait_before: wait,
        });
    }

    /// Emit a row-parallel projection (`w_ssm_out`, `w_o`, `w_ffn_down`) + TP AllReduce + residual
    /// add into `va_x`, optionally fusing the next `RMSNorm (+ Q8_1)` into the exact same launch!
    #[allow(clippy::too_many_arguments)]
    fn push_row_parallel_and_next(
        &mut self,
        plan: &mut Vec<StepItem>,
        w: GpuMatrix,
        p_in: u64,
        q8_in: Option<(u64, u64)>,
        local_tmp_va: u64,
        fused_next_norm: Option<(u64, bool)>,
    ) {
        let h = self.cfg.hidden_dim as u32;
        let eps = self.cfg.rms_norm_eps;
        let iq3_luts = (self.va_iq3s_lut, self.va_iq3xxs_lut);
        if self.tp == 1 {
            Self::push_gemv_auto(plan, &self.kernels, iq3_luts, w, p_in, q8_in, local_tmp_va, true);
            if let Some((p_w, emit_q8)) = fused_next_norm {
                let q8_dst = if emit_q8 { Some((self.va_xq, self.va_xds)) } else { None };
                Self::push_fused_add_rmsnorm_tp(
                    plan,
                    &self.kernels,
                    1,
                    self.va_x,
                    &[local_tmp_va],
                    p_w,
                    self.va_x_norm,
                    q8_dst,
                    h,
                    eps,
                    1,
                    true,
                );
            } else {
                Self::push_vec_add(plan, self.kernels.vec_add, self.va_x, local_tmp_va, self.va_x, h, true);
            }
        } else if let Some(ref mut ga) = self.gpu_ar {
            let (seq, slot) = ga.next_epoch();
            let my_src_va = ga.src_va(self.rank, slot);
            let s0 = ga.src_va(0, slot);
            let s1 = ga.src_va(1, slot);
            let s2 = if ga.tp >= 3 { ga.src_va(2, slot) } else { 0 };
            let s3 = if ga.tp == 4 { ga.src_va(3, slot) } else { 0 };
            let my_sig = ga.sig_vas[self.rank];
            let peer_sigs = ga.sig_vas;
            let ga_tp = ga.tp;

            // Row-parallel GEMV writes partial `[hidden_dim]` f32 directly into shared pinned sysmem slot!
            Self::push_gemv_auto(plan, &self.kernels, iq3_luts, w, p_in, q8_in, my_src_va, true);
            // Zero-Host PBDMA barrier + fused canonical AllReduce + Residual Add (+ next RMSNorm & Q8_1!)
            plan.push(StepItem::SysMembar);
            plan.push(StepItem::SemRelease { va: my_sig, val: seq });
            for p_rank in 0..ga_tp {
                if p_rank != self.rank {
                    plan.push(StepItem::SemAcquireGeq {
                        va: peer_sigs[p_rank],
                        val: seq,
                    });
                }
            }
            plan.push(StepItem::InvalidateL1);
            if let Some((p_w, emit_q8)) = fused_next_norm {
                let srcs = [s0, s1, s2, s3];
                let q8_dst = if emit_q8 { Some((self.va_xq, self.va_xds)) } else { None };
                Self::push_fused_add_rmsnorm_tp(
                    plan,
                    &self.kernels,
                    ga_tp,
                    self.va_x,
                    &srcs[..ga_tp],
                    p_w,
                    self.va_x_norm,
                    q8_dst,
                    h,
                    eps,
                    1,
                    false, // already synchronized by SysMembar + SemAcquireGeq + InvalidateL1!
                );
            } else {
                let n_vec4 = h / 4;
                let mut p = [0u8; 112];
                p[0..8].copy_from_slice(&self.va_x.to_le_bytes());
                p[8..16].copy_from_slice(&s0.to_le_bytes());
                p[16..24].copy_from_slice(&s1.to_le_bytes());
                p[24..32].copy_from_slice(&s2.to_le_bytes());
                p[32..40].copy_from_slice(&s3.to_le_bytes());
                p[40..44].copy_from_slice(&n_vec4.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.gpu_ar_reduce_add.expect("gpu_ar kernel missing"),
                    grid: ((n_vec4 + 255) / 256, 1, 1),
                    params: p,
                    param_len: 44,
                    wait_before: false,
                });
            }
        } else {
            // Host AllReduceHub fallback
            Self::push_gemv_auto(plan, &self.kernels, iq3_luts, w, p_in, q8_in, self.ar_out_sys_va, true);
            plan.push(StepItem::HostAllReduceAdd { n_elems: h });
        }
    }

    fn build_token_steps(
        &mut self,
        pos: u32,
        compute_logits: bool,
        need_full_logits: bool,
    ) -> Vec<StepItem> {
        let h = self.cfg.hidden_dim as u32;
        let nh_loc = self.n_heads_local as u32;
        let nkv_loc = self.n_kv_local as u32;
        let kv_dim_loc = (self.n_kv_local * self.cfg.head_dim) as u32;
        let gqa_ratio = self.gqa_ratio_local as u32;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let half_rope_bytes = ((self.cfg.rope_dim / 2) * 4) as u64;
        let cos_va = self.va_cos_tbl + (pos as u64) * half_rope_bytes;
        let sin_va = self.va_sin_tbl + (pos as u64) * half_rope_bytes;
        let seq_len = pos + 1;
        let conv_ch_loc = self.conv_channels_local as u32;
        let hk_loc = self.h_k_local as u32;
        let hv_loc = self.h_v_local as u32;
        let iq3_luts = (self.va_iq3s_lut, self.va_iq3xxs_lut);
        let q8_pair = (self.va_xq, self.va_xds);
        let use_dp4a = self.use_dp4a;
        let use_fused_norm = self.use_fused_norm;

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 14 + 8);
        let n_layers = self.layers.len();

        // Layer-0 entry: invalidate L1 (host CPU just wrote pinned sysmem embedding!), then
        // zero-DMA pinned-sysmem embedding read -> store `va_x` + `va_x_norm` (+ Q8_1)!
        if use_fused_norm && n_layers > 0 {
            let l0_w = self.layers[0].attn_norm_va();
            let l0_q8 = use_dp4a && self.layers[0].attn_needs_dp4a();
            plan.push(StepItem::InvalidateL1);
            Self::push_fused_rmsnorm_m0(
                &mut plan,
                &self.kernels,
                self.emb_sys_va,
                l0_w,
                self.va_x,
                self.va_x_norm,
                if l0_q8 { Some(q8_pair) } else { None },
                h,
                eps,
                1,
                false,
            );
        }

        for li in 0..n_layers {
            let next_after_ffn: Option<(u64, bool)> = if use_fused_norm {
                if li + 1 < n_layers {
                    Some((
                        self.layers[li + 1].attn_norm_va(),
                        use_dp4a && self.layers[li + 1].attn_needs_dp4a(),
                    ))
                } else if compute_logits {
                    Some((
                        self.va_output_norm,
                        use_dp4a && kind_uses_dp4a(self.w_output.kind),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            // Copy layer handles (all Copy u64/GpuMatrix) so we can call `&mut self` for GPU-AR epoch!
            match &self.layers[li] {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    let attn_norm = dn.attn_norm;
                    let proj_qkvz = dn.proj_qkvz;
                    let proj_ab = dn.proj_ab;
                    let ssm_conv1d_w = dn.ssm_conv1d_w;
                    let ssm_dt_bias = dn.ssm_dt_bias;
                    let ssm_a = dn.ssm_a;
                    let ssm_norm = dn.ssm_norm;
                    let w_ssm_out = dn.w_ssm_out;
                    let post_attn_norm = dn.post_attn_norm;
                    let w_ffn_gate = dn.w_ffn_gate;
                    let w_ffn_up = dn.w_ffn_up;
                    let w_ffn_down = dn.w_ffn_down;
                    let conv_state = dn.conv_state;
                    let ssm_state = dn.ssm_state;

                    let attn_q8_on = use_dp4a && (proj_qkvz.needs_dp4a() || proj_ab.needs_dp4a());
                    let attn_q8 = if attn_q8_on { Some(q8_pair) } else { None };
                    if !use_fused_norm {
                        Self::push_rmsnorm(
                            &mut plan,
                            self.kernels.rmsnorm,
                            self.va_x,
                            attn_norm,
                            self.va_x_norm,
                            h,
                            eps,
                            li > 0,
                        );
                        if attn_q8_on {
                            Self::push_quantize_q8_1(
                                &mut plan,
                                self.kernels.quantize_q8_1.unwrap(),
                                self.va_x_norm,
                                self.va_xq,
                                self.va_xds,
                                h,
                                true,
                            );
                        }
                    }

                    // Fused QKV+Z and fused Alpha+Beta projections (concurrent waves!)
                    match proj_qkvz {
                        DeltaProjQkvz::Fused(w_qkvz) => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_qkvz, self.va_x_norm, attn_q8, self.va_qkv, true);
                        }
                        DeltaProjQkvz::Separate { w_qkv, w_gate } => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_qkv, self.va_x_norm, attn_q8, self.va_qkv, true);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_gate, self.va_x_norm, attn_q8, self.va_z, false);
                        }
                    }
                    match proj_ab {
                        DeltaProjAb::Fused(w_ab) => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_ab, self.va_x_norm, attn_q8, self.va_alpha, false);
                        }
                        DeltaProjAb::Separate { w_alpha, w_beta } => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_alpha, self.va_x_norm, attn_q8, self.va_alpha, false);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_beta, self.va_x_norm, attn_q8, self.va_beta, false);
                        }
                    }

                    // Conv1D + rolling state shift + SiLU
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&conv_state.to_le_bytes());
                        p[16..24].copy_from_slice(&ssm_conv1d_w.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[32..36].copy_from_slice(&conv_ch_loc.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.conv1d_silu,
                            grid: ((conv_ch_loc + 255) / 256, 1, 1),
                            params: p,
                            param_len: 36,
                            wait_before: true,
                        });
                    }
                    // Parameterized Gated DeltaNet recurrence (exact rsqrt(sum + eps) & kh = h % hk_loc)
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_alpha.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_beta.to_le_bytes());
                        p[24..32].copy_from_slice(&ssm_dt_bias.to_le_bytes());
                        p[32..40].copy_from_slice(&ssm_a.to_le_bytes());
                        p[40..48].copy_from_slice(&ssm_state.to_le_bytes());
                        p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[56..60].copy_from_slice(&eps.to_le_bytes());
                        p[60..64].copy_from_slice(&hk_loc.to_le_bytes());
                        p[64..68].copy_from_slice(&hv_loc.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.deltanet_step,
                            grid: ((hv_loc * 128 + 7) / 8, 1, 1),
                            params: p,
                            param_len: 68,
                            wait_before: true,
                        });
                    }
                    // Fused per-head RMSNorm(o) * SiLU(z) (+ direct register-to-Q8_1 when w_ssm_out uses DP4A!)
                    let ssm_out_dp4a = use_dp4a
                        && kind_uses_dp4a(w_ssm_out.kind)
                        && w_ssm_out.k_dim % 32 == 0
                        && self.kernels.rmsnorm_gated_q8.is_some();
                    if ssm_out_dp4a {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_xq.to_le_bytes());
                        p[40..48].copy_from_slice(&self.va_xds.to_le_bytes());
                        p[48..52].copy_from_slice(&eps.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.rmsnorm_gated_q8.unwrap(),
                            grid: (hv_loc, 1, 1),
                            params: p,
                            param_len: 52,
                            wait_before: true,
                        });
                    } else {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.rmsnorm_gated,
                            grid: (hv_loc, 1, 1),
                            params: p,
                            param_len: 36,
                            wait_before: true,
                        });
                    }

                    let ffn_q8_on = use_dp4a
                        && (kind_uses_dp4a(w_ffn_gate.kind) || kind_uses_dp4a(w_ffn_up.kind));
                    let ffn_q8 = if ffn_q8_on { Some(q8_pair) } else { None };
                    self.push_row_parallel_and_next(
                        &mut plan,
                        w_ssm_out,
                        self.va_o_gated,
                        if ssm_out_dp4a { Some(q8_pair) } else { None },
                        self.va_attn_out,
                        if use_fused_norm { Some((post_attn_norm, ffn_q8_on)) } else { None },
                    );

                    // SwiGLU FFN
                    if !use_fused_norm {
                        Self::push_rmsnorm(
                            &mut plan,
                            self.kernels.rmsnorm,
                            self.va_x,
                            post_attn_norm,
                            self.va_x_norm,
                            h,
                            eps,
                            true,
                        );
                        if ffn_q8_on {
                            Self::push_quantize_q8_1(
                                &mut plan,
                                self.kernels.quantize_q8_1.unwrap(),
                                self.va_x_norm,
                                self.va_xq,
                                self.va_xds,
                                h,
                                true,
                            );
                        }
                    }
                    Self::push_ffn_gate_up_swiglu(
                        &mut plan,
                        &self.kernels,
                        iq3_luts,
                        w_ffn_gate,
                        w_ffn_up,
                        self.va_x_norm,
                        ffn_q8,
                        self.va_ffn_gate,
                        self.va_ffn_up,
                        self.va_ffn_act,
                        true,
                    );
                    let ffn_down_dp4a = use_dp4a
                        && kind_uses_dp4a(w_ffn_down.kind)
                        && w_ffn_down.k_dim % 32 == 0;
                    if ffn_down_dp4a {
                        Self::push_quantize_q8_1(
                            &mut plan,
                            self.kernels.quantize_q8_1.unwrap(),
                            self.va_ffn_act,
                            self.va_xq,
                            self.va_xds,
                            w_ffn_down.k_dim,
                            true,
                        );
                    }
                    self.push_row_parallel_and_next(
                        &mut plan,
                        w_ffn_down,
                        self.va_ffn_act,
                        if ffn_down_dp4a { Some(q8_pair) } else { None },
                        self.va_o_gated,
                        next_after_ffn,
                    );
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    let attn_norm = gqa.attn_norm;
                    let proj_qkv = gqa.proj_qkv;
                    let attn_q_norm = gqa.attn_q_norm;
                    let attn_k_norm = gqa.attn_k_norm;
                    let w_o = gqa.w_o;
                    let post_attn_norm = gqa.post_attn_norm;
                    let w_ffn_gate = gqa.w_ffn_gate;
                    let w_ffn_up = gqa.w_ffn_up;
                    let w_ffn_down = gqa.w_ffn_down;
                    let k_cache = gqa.k_cache;
                    let v_cache = gqa.v_cache;

                    let attn_q8_on = use_dp4a && proj_qkv.needs_dp4a();
                    let attn_q8 = if attn_q8_on { Some(q8_pair) } else { None };
                    if !use_fused_norm {
                        Self::push_rmsnorm(
                            &mut plan,
                            self.kernels.rmsnorm,
                            self.va_x,
                            attn_norm,
                            self.va_x_norm,
                            h,
                            eps,
                            li > 0,
                        );
                        if attn_q8_on {
                            Self::push_quantize_q8_1(
                                &mut plan,
                                self.kernels.quantize_q8_1.unwrap(),
                                self.va_x_norm,
                                self.va_xq,
                                self.va_xds,
                                h,
                                true,
                            );
                        }
                    }

                    // Fused Q/K/V projections into contiguous `[va_gqa_q | va_k_tmp | va_v_tmp]`
                    match proj_qkv {
                        GqaProjQkv::FusedQkv(w_qkv) => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_qkv, self.va_x_norm, attn_q8, self.va_gqa_q, true);
                        }
                        GqaProjQkv::FusedQkAndV { w_qk, w_v } => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_qk, self.va_x_norm, attn_q8, self.va_gqa_q, true);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_v, self.va_x_norm, attn_q8, self.va_v_tmp, false);
                        }
                        GqaProjQkv::QAndFusedKv { w_q, w_kv } => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_q, self.va_x_norm, attn_q8, self.va_gqa_q, true);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_kv, self.va_x_norm, attn_q8, self.va_k_tmp, false);
                        }
                        GqaProjQkv::Separate { w_q, w_k, w_v } => {
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_q, self.va_x_norm, attn_q8, self.va_gqa_q, true);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_k, self.va_x_norm, attn_q8, self.va_k_tmp, false);
                            Self::push_gemv_auto(&mut plan, &self.kernels, iq3_luts, w_v, self.va_x_norm, attn_q8, self.va_v_tmp, false);
                        }
                    }

                    // Fused Q-norm+RoPE + K-norm+RoPE + KV-append (1 launch on Volta, 3-launch fallback on sm_120a)
                    if let Some(fused_gqa) = self.kernels.fused_gqa_norm_rope_kv {
                        let kv_pos_off = (pos as u64) * (kv_dim_loc as u64) * 4;
                        let k_dst = k_cache + kv_pos_off;
                        let v_dst = v_cache + kv_pos_off;
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_gqa_q.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                        p[24..32].copy_from_slice(&attn_q_norm.to_le_bytes());
                        p[32..40].copy_from_slice(&attn_k_norm.to_le_bytes());
                        p[40..48].copy_from_slice(&cos_va.to_le_bytes());
                        p[48..56].copy_from_slice(&sin_va.to_le_bytes());
                        p[56..64].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[64..72].copy_from_slice(&k_dst.to_le_bytes());
                        p[72..80].copy_from_slice(&v_dst.to_le_bytes());
                        p[80..84].copy_from_slice(&nh_loc.to_le_bytes());
                        p[84..88].copy_from_slice(&eps.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: fused_gqa,
                            grid: (nh_loc + nkv_loc, 1, 1),
                            params: p,
                            param_len: 88,
                            wait_before: true,
                        });
                    } else {
                        // Concurrent Q-norm+RoPE (stride=512) and K-norm+RoPE (stride=256)
                        {
                            let mut p = [0u8; 112];
                            p[0..8].copy_from_slice(&self.va_gqa_q.to_le_bytes());
                            p[8..16].copy_from_slice(&attn_q_norm.to_le_bytes());
                            p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                            p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                            p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                            p[40..44].copy_from_slice(&512u32.to_le_bytes());
                            p[44..48].copy_from_slice(&eps.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel: self.kernels.head_norm_rope_d256,
                                grid: (nh_loc, 1, 1),
                                params: p,
                                param_len: 48,
                                wait_before: true,
                            });
                        }
                        {
                            let mut p = [0u8; 112];
                            p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                            p[8..16].copy_from_slice(&attn_k_norm.to_le_bytes());
                            p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                            p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                            p[32..40].copy_from_slice(&self.va_k_normed.to_le_bytes());
                            p[40..44].copy_from_slice(&256u32.to_le_bytes());
                            p[44..48].copy_from_slice(&eps.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel: self.kernels.head_norm_rope_d256,
                                grid: (nkv_loc, 1, 1),
                                params: p,
                                param_len: 48,
                                wait_before: false,
                            });
                        }
                        // KV append
                        {
                            let mut p = [0u8; 112];
                            p[0..8].copy_from_slice(&self.va_k_normed.to_le_bytes());
                            p[8..16].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                            p[16..24].copy_from_slice(&k_cache.to_le_bytes());
                            p[24..32].copy_from_slice(&v_cache.to_le_bytes());
                            p[32..36].copy_from_slice(&pos.to_le_bytes());
                            p[36..40].copy_from_slice(&kv_dim_loc.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel: self.kernels.kv_append,
                                grid: ((kv_dim_loc + 255) / 256, 1, 1),
                                params: p,
                                param_len: 40,
                                wait_before: true,
                            });
                        }
                    }
                    // Causal GQA FlashDecode d=256 + fused sigmoid(gate)
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_gqa_q.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[40..44].copy_from_slice(&seq_len.to_le_bytes());
                        p[44..48].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[48..52].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[52..56].copy_from_slice(&attn_scale.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.attn_d256_gated,
                            grid: (nh_loc, 1, 1),
                            params: p,
                            param_len: 56,
                            wait_before: true,
                        });
                    }
                    let wo_dp4a = use_dp4a && kind_uses_dp4a(w_o.kind) && w_o.k_dim % 32 == 0;
                    if wo_dp4a {
                        Self::push_quantize_q8_1(
                            &mut plan,
                            self.kernels.quantize_q8_1.unwrap(),
                            self.va_o_gated,
                            self.va_xq,
                            self.va_xds,
                            w_o.k_dim,
                            true,
                        );
                    }
                    let ffn_q8_on = use_dp4a
                        && (kind_uses_dp4a(w_ffn_gate.kind) || kind_uses_dp4a(w_ffn_up.kind));
                    let ffn_q8 = if ffn_q8_on { Some(q8_pair) } else { None };
                    self.push_row_parallel_and_next(
                        &mut plan,
                        w_o,
                        self.va_o_gated,
                        if wo_dp4a { Some(q8_pair) } else { None },
                        self.va_attn_out,
                        if use_fused_norm { Some((post_attn_norm, ffn_q8_on)) } else { None },
                    );

                    // SwiGLU FFN
                    if !use_fused_norm {
                        Self::push_rmsnorm(
                            &mut plan,
                            self.kernels.rmsnorm,
                            self.va_x,
                            post_attn_norm,
                            self.va_x_norm,
                            h,
                            eps,
                            true,
                        );
                        if ffn_q8_on {
                            Self::push_quantize_q8_1(
                                &mut plan,
                                self.kernels.quantize_q8_1.unwrap(),
                                self.va_x_norm,
                                self.va_xq,
                                self.va_xds,
                                h,
                                true,
                            );
                        }
                    }
                    Self::push_ffn_gate_up_swiglu(
                        &mut plan,
                        &self.kernels,
                        iq3_luts,
                        w_ffn_gate,
                        w_ffn_up,
                        self.va_x_norm,
                        ffn_q8,
                        self.va_ffn_gate,
                        self.va_ffn_up,
                        self.va_ffn_act,
                        true,
                    );
                    let ffn_down_dp4a = use_dp4a
                        && kind_uses_dp4a(w_ffn_down.kind)
                        && w_ffn_down.k_dim % 32 == 0;
                    if ffn_down_dp4a {
                        Self::push_quantize_q8_1(
                            &mut plan,
                            self.kernels.quantize_q8_1.unwrap(),
                            self.va_ffn_act,
                            self.va_xq,
                            self.va_xds,
                            w_ffn_down.k_dim,
                            true,
                        );
                    }
                    self.push_row_parallel_and_next(
                        &mut plan,
                        w_ffn_down,
                        self.va_ffn_act,
                        if ffn_down_dp4a { Some(q8_pair) } else { None },
                        self.va_o_gated,
                        next_after_ffn,
                    );
                }
            }
        }

        if compute_logits {
            let out_q8_on = use_dp4a && kind_uses_dp4a(self.w_output.kind);
            if !use_fused_norm {
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm,
                    self.va_x,
                    self.va_output_norm,
                    self.va_x_norm,
                    h,
                    eps,
                    true,
                );
                if out_q8_on {
                    Self::push_quantize_q8_1(
                        &mut plan,
                        self.kernels.quantize_q8_1.unwrap(),
                        self.va_x_norm,
                        self.va_xq,
                        self.va_xds,
                        h,
                        true,
                    );
                }
            }
            Self::push_gemv_auto(
                &mut plan,
                &self.kernels,
                iq3_luts,
                self.w_output,
                self.va_x_norm,
                if out_q8_on { Some(q8_pair) } else { None },
                self.va_logits,
                true,
            );
            if !need_full_logits {
                // 2-stage GPU argmax writing 8B `[local_idx: u32, local_val: f32]` directly to pinned sysmem!
                {
                    let mut p = [0u8; 112];
                    p[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[24..28].copy_from_slice(&(self.vocab_local as u32).to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.argmax_s1,
                        grid: (256, 1, 1),
                        params: p,
                        param_len: 28,
                        wait_before: true,
                    });
                }
                {
                    let mut p = [0u8; 112];
                    p[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[16..24].copy_from_slice(&self.out_token_sys_va.to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.argmax_s2,
                        grid: (1, 1, 1),
                        params: p,
                        param_len: 24,
                        wait_before: true,
                    });
                }
            }
        }
        plan
    }

    fn push_f32_to_f16(
        plan: &mut Vec<StepItem>,
        k: UploadedKernel,
        src_va: u64,
        dst_va: u64,
        n_elems: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 112];
        p[0..8].copy_from_slice(&src_va.to_le_bytes());
        p[8..16].copy_from_slice(&dst_va.to_le_bytes());
        p[16..20].copy_from_slice(&n_elems.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: k,
            grid: ((n_elems / 2 + 255) / 256, 1, 1),
            params: p,
            param_len: 20,
            wait_before: wait,
        });
    }

    /// Emit a batched Tensor-Core (`HMMA.884`) linear projection `C_f32[m_pad, n_stride] = A_f16 @ W^T`.
    /// Uses direct `bf16_hmma_64x64x32` when `W` is `BF16` and `N % 64 == 0` (zero scratch traffic!),
    /// else coalesced straight-line `dequant_<fmt>_f16` (auto zero-padded to `n_pad % 128 == 0`) +
    /// `gemm_128x128x32_nt`. Returns the actual row stride `n_stride` of `C_f32`!
    #[allow(clippy::too_many_arguments)]
    fn push_batched_linear(
        plan: &mut Vec<StepItem>,
        pfk: &PrefillKernels,
        iq3_luts: (u64, u64),
        va_w_f16: u64,
        m: GpuMatrix,
        p_a_f16: u64,
        p_c_f32: u64,
        m_pad: u32,
        wait: bool,
    ) -> u32 {
        if m.kind == PackedQuantKind::Bf16 && m.n_rows % 64 == 0 {
            let mut p = [0u8; 112];
            p[0..8].copy_from_slice(&p_a_f16.to_le_bytes());
            p[8..16].copy_from_slice(&m.qs_va.to_le_bytes());
            p[16..24].copy_from_slice(&p_c_f32.to_le_bytes());
            p[24..28].copy_from_slice(&m.n_rows.to_le_bytes());
            p[28..32].copy_from_slice(&m.k_dim.to_le_bytes());
            p[32..36].copy_from_slice(&1.0f32.to_le_bytes());
            p[36..40].copy_from_slice(&0.0f32.to_le_bytes());
            plan.push(StepItem::Op {
                kernel: pfk.bf16_hmma_64x64x32,
                grid: (m.n_rows / 64, (m_pad / 64) as u16, 1),
                params: p,
                param_len: 40,
                wait_before: wait,
            });
            return m.n_rows;
        }

        let n_pad = (m.n_rows + 127) & !127;
        let g_dq = (n_pad / 4, ((m.k_dim + 255) / 256) as u16, 1u16);
        let mut pdq = [0u8; 112];
        let (dq_k, pdq_len) = match m.kind {
            PackedQuantKind::Bf16 => {
                pdq[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                pdq[8..16].copy_from_slice(&va_w_f16.to_le_bytes());
                pdq[16..20].copy_from_slice(&m.n_rows.to_le_bytes());
                pdq[20..24].copy_from_slice(&m.k_dim.to_le_bytes());
                (pfk.dq_bf16, 24)
            }
            PackedQuantKind::Q4G32Bf16
            | PackedQuantKind::Q5G32Bf16
            | PackedQuantKind::Iq4XsNative
            | PackedQuantKind::Iq4G32F32
            | PackedQuantKind::Q2G16Bf16
            | PackedQuantKind::Q8G32F32 => {
                pdq[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                pdq[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                pdq[16..24].copy_from_slice(&va_w_f16.to_le_bytes());
                pdq[24..28].copy_from_slice(&m.n_rows.to_le_bytes());
                pdq[28..32].copy_from_slice(&m.k_dim.to_le_bytes());
                let k = match m.kind {
                    PackedQuantKind::Q4G32Bf16 => pfk.dq_q4g32,
                    PackedQuantKind::Q5G32Bf16 => pfk.dq_q5g32,
                    PackedQuantKind::Iq4XsNative => pfk.dq_iq4xs,
                    PackedQuantKind::Iq4G32F32 => pfk.dq_iq4g32,
                    PackedQuantKind::Q2G16Bf16 => pfk.dq_q2g16,
                    PackedQuantKind::Q8G32F32 => pfk.dq_q8g32,
                    _ => unreachable!(),
                };
                (k, 32)
            }
            PackedQuantKind::Q6G16Bf16 | PackedQuantKind::Q3G16F16 | PackedQuantKind::Iq2G16F16 => {
                pdq[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                pdq[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                pdq[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                pdq[24..32].copy_from_slice(&va_w_f16.to_le_bytes());
                pdq[32..36].copy_from_slice(&m.n_rows.to_le_bytes());
                pdq[36..40].copy_from_slice(&m.k_dim.to_le_bytes());
                let k = match m.kind {
                    PackedQuantKind::Q6G16Bf16 => pfk.dq_q6g16,
                    PackedQuantKind::Q3G16F16 => pfk.dq_q3g16,
                    PackedQuantKind::Iq2G16F16 => pfk.dq_iq2g16,
                    _ => unreachable!(),
                };
                (k, 40)
            }
            PackedQuantKind::Iq3SNative | PackedQuantKind::Iq3XxsNative => {
                let (lut, k) = if m.kind == PackedQuantKind::Iq3SNative {
                    (iq3_luts.0, pfk.dq_iq3s)
                } else {
                    (iq3_luts.1, pfk.dq_iq3xxs)
                };
                pdq[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                pdq[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                pdq[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                pdq[24..32].copy_from_slice(&lut.to_le_bytes());
                pdq[32..40].copy_from_slice(&va_w_f16.to_le_bytes());
                pdq[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                pdq[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                (k, 48)
            }
        };
        plan.push(StepItem::Op {
            kernel: dq_k,
            grid: g_dq,
            params: pdq,
            param_len: pdq_len,
            wait_before: wait,
        });

        let mut pg = [0u8; 112];
        pg[0..8].copy_from_slice(&p_a_f16.to_le_bytes());
        pg[8..16].copy_from_slice(&va_w_f16.to_le_bytes());
        pg[16..24].copy_from_slice(&p_c_f32.to_le_bytes());
        pg[24..28].copy_from_slice(&m_pad.to_le_bytes());
        pg[28..32].copy_from_slice(&n_pad.to_le_bytes());
        pg[32..36].copy_from_slice(&m.k_dim.to_le_bytes());
        pg[36..40].copy_from_slice(&1.0f32.to_le_bytes());
        pg[40..44].copy_from_slice(&0.0f32.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: pfk.gemm_128x128x32_nt,
            grid: choose_l2_swizzle_grid(n_pad / 128, (m_pad / 128) as u16, true),
            params: pg,
            param_len: 44,
            wait_before: true,
        });
        n_pad
    }

    #[allow(clippy::too_many_arguments)]
    fn push_prefill_row_parallel_and_next(
        &mut self,
        plan: &mut Vec<StepItem>,
        w: GpuMatrix,
        p_in_f32: u64,
        local_tmp_va: u64,
        m_real: u32,
        m_pad: u32,
        next_norm_w: Option<u64>,
    ) {
        let pfk = self.kernels.prefill.expect("prefill kernels missing");
        let pf = self.prefill.as_ref().expect("prefill scratch missing");
        let va_a_f16 = pf.va_a_f16;
        let va_w_f16 = pf.va_w_f16;
        let va_pf_x = pf.va_x;
        let va_pf_xn = pf.va_x_norm;
        let va_ar_bf16 = pf.va_ar_bf16;
        let h = self.cfg.hidden_dim as u32;
        let eps = self.cfg.rms_norm_eps;
        let iq3_luts = (self.va_iq3s_lut, self.va_iq3xxs_lut);

        Self::push_f32_to_f16(plan, pfk.f32_to_f16, p_in_f32, va_a_f16, m_real * w.k_dim, true);
        if self.tp == 1 {
            Self::push_batched_linear(plan, &pfk, iq3_luts, va_w_f16, w, va_a_f16, local_tmp_va, m_pad, true);
            if let Some(p_w) = next_norm_w {
                Self::push_fused_add_rmsnorm_tp(
                    plan,
                    &self.kernels,
                    1,
                    va_pf_x,
                    &[local_tmp_va],
                    p_w,
                    va_pf_xn,
                    None,
                    h,
                    eps,
                    m_real,
                    true,
                );
            } else {
                Self::push_vec_add(plan, self.kernels.vec_add, va_pf_x, local_tmp_va, va_pf_x, m_real * h, true);
            }
        } else {
            let ga = self.gpu_ar.as_mut().expect("prefill requires gpu_ar for TP>1");
            let (seq, _slot) = ga.next_epoch();
            let my_src_va = ga.pf_src_va(self.rank, seq);
            let mut srcs = [0u64; 4];
            for r in 0..ga.tp {
                // Own shard reads fast local HBM2 BF16 (`va_ar_bf16`) -> ZERO PCIe read of own data,
                // while staying 0-ULP bit-exact identical across all TP ranks!
                srcs[r] = if r == self.rank { va_ar_bf16 } else { ga.pf_src_va(r, seq) };
            }
            let my_sig = ga.sig_vas[self.rank];
            let peer_sigs = ga.sig_vas;
            let ga_tp = ga.tp;

            // 1. Write GEMM output to fast VRAM (`local_tmp_va`), NEVER scalar STG.E.32 into PCIe sysmem!
            Self::push_batched_linear(plan, &pfk, iq3_luts, va_w_f16, w, va_a_f16, local_tmp_va, m_pad, true);
            // 2. Coalesced STG.E.128 (512 B/warp!) RNE BF16 pack to sysmem + local VRAM copy!
            {
                let n_el = m_real * h;
                let mut pp = [0u8; 112];
                pp[0..8].copy_from_slice(&local_tmp_va.to_le_bytes());
                pp[8..16].copy_from_slice(&my_src_va.to_le_bytes());
                pp[16..24].copy_from_slice(&va_ar_bf16.to_le_bytes());
                pp[24..28].copy_from_slice(&n_el.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: pfk.pack_f32_to_bf16_128,
                    grid: (((n_el / 8) + 255) / 256, 1, 1),
                    params: pp,
                    param_len: 32,
                    wait_before: true,
                });
            }
            plan.push(StepItem::SysMembar);
            plan.push(StepItem::SemRelease { va: my_sig, val: seq });
            for p_rank in 0..ga_tp {
                if p_rank != self.rank {
                    plan.push(StepItem::SemAcquireGeq {
                        va: peer_sigs[p_rank],
                        val: seq,
                    });
                }
            }
            plan.push(StepItem::InvalidateL1);
            // 3. Coalesced BF16 3-peer AllReduce + Residual Add + optional RMSNorm (`p_w == 0` skips norm!)
            {
                let p_w_val = next_norm_w.unwrap_or(0);
                let inv_h = 1.0f32 / (h as f32);
                let mut p = [0u8; 112];
                p[0..8].copy_from_slice(&va_pf_x.to_le_bytes());
                p[8..16].copy_from_slice(&p_w_val.to_le_bytes());
                p[16..24].copy_from_slice(&va_pf_xn.to_le_bytes());
                for r in 0..ga_tp {
                    p[24 + r * 8..32 + r * 8].copy_from_slice(&srcs[r].to_le_bytes());
                }
                let off_h = 24 + ga_tp * 8;
                p[off_h..off_h + 4].copy_from_slice(&h.to_le_bytes());
                p[off_h + 4..off_h + 8].copy_from_slice(&inv_h.to_le_bytes());
                p[off_h + 8..off_h + 12].copy_from_slice(&eps.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: pfk.ar_bf16_rmsnorm.expect("ar_bf16_rmsnorm missing"),
                    grid: (m_real, 1, 1),
                    params: p,
                    param_len: off_h + 12,
                    wait_before: false,
                });
            }
        }
    }

    fn build_prefill_chunk_steps(
        &mut self,
        start_pos: u32,
        m_real: u32,
        compute_logits: bool,
        need_full_logits: bool,
    ) -> Vec<StepItem> {
        let pfk = self.kernels.prefill.expect("prefill kernels missing");
        let pf = self.prefill.as_ref().expect("prefill scratch missing");
        let (pf_x, pf_xn, pf_af16, pf_b0, pf_b1, pf_b2, pf_b3, pf_ab, pf_wf16) = (
            pf.va_x, pf.va_x_norm, pf.va_a_f16, pf.va_buf0, pf.va_buf1, pf.va_buf2, pf.va_buf3,
            pf.va_ab, pf.va_w_f16,
        );
        let m_pad = ((m_real + 127) & !127).min(PREFILL_CHUNK_M as u32);
        let h = self.cfg.hidden_dim as u32;
        let nh_loc = self.n_heads_local as u32;
        let nkv_loc = self.n_kv_local as u32;
        let gqa_ratio = self.gqa_ratio_local as u32;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let conv_ch_loc = self.conv_channels_local as u32;
        let hk_loc = self.h_k_local as u32;
        let hv_loc = self.h_v_local as u32;
        let ssm_inner_loc = hv_loc * (self.cfg.ssm_state_size as u32);
        let q_full_loc = nh_loc * (self.cfg.head_dim as u32) * 2;
        let kv_dim_loc = nkv_loc * (self.cfg.head_dim as u32);
        let inter_loc = self.inter_local as u32;
        let iq3_luts = (self.va_iq3s_lut, self.va_iq3xxs_lut);
        let stg_va = self.dev.buf(self.stg_id).gpu_va;
        let n_layers = self.layers.len();

        let mut plan = Vec::with_capacity(n_layers * 22 + 16);

        // Layer-0 entry: zero-DMA pinned sysmem read (`stg_va`) -> `pf_x` + `pf_xn` (`m_real` rows!)
        if n_layers > 0 {
            let l0_w = self.layers[0].attn_norm_va();
            plan.push(StepItem::InvalidateL1);
            Self::push_fused_rmsnorm_m0(
                &mut plan,
                &self.kernels,
                stg_va,
                l0_w,
                pf_x,
                pf_xn,
                None,
                h,
                eps,
                m_real,
                false,
            );
        }

        for li in 0..n_layers {
            let next_layer_norm = if li + 1 < n_layers {
                Some(self.layers[li + 1].attn_norm_va())
            } else {
                None
            };

            match &self.layers[li] {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    let proj_qkvz = dn.proj_qkvz;
                    let proj_ab = dn.proj_ab;
                    let ssm_conv1d_w = dn.ssm_conv1d_w;
                    let ssm_dt_bias = dn.ssm_dt_bias;
                    let ssm_a = dn.ssm_a;
                    let ssm_norm = dn.ssm_norm;
                    let w_ssm_out = dn.w_ssm_out;
                    let post_attn_norm = dn.post_attn_norm;
                    let w_ffn_gate = dn.w_ffn_gate;
                    let w_ffn_up = dn.w_ffn_up;
                    let w_ffn_down = dn.w_ffn_down;
                    let conv_state = dn.conv_state;
                    let ssm_state = dn.ssm_state;

                    // Convert `pf_xn[m_real, H]` -> FP16 once for QKVZ + AB projections!
                    Self::push_f32_to_f16(&mut plan, pfk.f32_to_f16, pf_xn, pf_af16, m_real * h, true);
                    let (qkv_stride, z_ptr, z_stride) = match proj_qkvz {
                        DeltaProjQkvz::Fused(w_qkvz) => {
                            let s = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_qkvz, pf_af16, pf_b0, m_pad, true,
                            );
                            (s, pf_b0 + (conv_ch_loc as u64) * 4, s)
                        }
                        DeltaProjQkvz::Separate { w_qkv, w_gate } => {
                            let sq = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_qkv, pf_af16, pf_b0, m_pad, true,
                            );
                            let sz = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_gate, pf_af16, pf_b3, m_pad, true,
                            );
                            (sq, pf_b3, sz)
                        }
                    };
                    let (alpha_ptr, beta_ptr, ab_stride) = match proj_ab {
                        DeltaProjAb::Fused(w_ab) => {
                            let s = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_ab, pf_af16, pf_ab, m_pad, true,
                            );
                            (pf_ab, pf_ab + (hv_loc as u64) * 4, s)
                        }
                        DeltaProjAb::Separate { w_alpha, w_beta } => {
                            let sa = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_alpha, pf_af16, pf_ab, m_pad, true,
                            );
                            let b_va = pf_ab + (PREFILL_CHUNK_M as u64) * 128 * 4;
                            let _sb = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_beta, pf_af16, b_va, m_pad, true,
                            );
                            (pf_ab, b_va, sa)
                        }
                    };

                    // Register-resident multi-token Conv1D + SiLU -> compact `pf_b1[m_real, conv_ch_loc]`
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b0.to_le_bytes());
                        p[8..16].copy_from_slice(&conv_state.to_le_bytes());
                        p[16..24].copy_from_slice(&ssm_conv1d_w.to_le_bytes());
                        p[24..32].copy_from_slice(&pf_b1.to_le_bytes());
                        p[32..36].copy_from_slice(&conv_ch_loc.to_le_bytes());
                        p[36..40].copy_from_slice(&qkv_stride.to_le_bytes());
                        p[40..44].copy_from_slice(&m_real.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: pfk.conv1d_prefill,
                            grid: ((conv_ch_loc + 255) / 256, 1, 1),
                            params: p,
                            param_len: 44,
                            wait_before: true,
                        });
                    }
                    // Register-resident multi-token Gated DeltaNet -> `pf_b2[m_real, ssm_inner_loc]`
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b1.to_le_bytes());
                        p[8..16].copy_from_slice(&alpha_ptr.to_le_bytes());
                        p[16..24].copy_from_slice(&beta_ptr.to_le_bytes());
                        p[24..32].copy_from_slice(&ssm_dt_bias.to_le_bytes());
                        p[32..40].copy_from_slice(&ssm_a.to_le_bytes());
                        p[40..48].copy_from_slice(&ssm_state.to_le_bytes());
                        p[48..56].copy_from_slice(&pf_b2.to_le_bytes());
                        p[56..60].copy_from_slice(&eps.to_le_bytes());
                        p[60..64].copy_from_slice(&hk_loc.to_le_bytes());
                        p[64..68].copy_from_slice(&hv_loc.to_le_bytes());
                        p[68..72].copy_from_slice(&ab_stride.to_le_bytes());
                        p[72..76].copy_from_slice(&m_real.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: pfk.deltanet_prefill,
                            grid: ((ssm_inner_loc + 7) / 8, 1, 1),
                            params: p,
                            param_len: 76,
                            wait_before: true,
                        });
                    }
                    // Multi-token per-head gated RMSNorm -> `pf_b1[m_real, ssm_inner_loc]` (pf_b1 now free!)
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b2.to_le_bytes());
                        p[8..16].copy_from_slice(&ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&z_ptr.to_le_bytes());
                        p[24..32].copy_from_slice(&pf_b1.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        p[36..40].copy_from_slice(&hv_loc.to_le_bytes());
                        p[40..44].copy_from_slice(&z_stride.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: pfk.rmsnorm_gated_prefill,
                            grid: (hv_loc, m_real as u16, 1),
                            params: p,
                            param_len: 44,
                            wait_before: true,
                        });
                    }
                    // Row-parallel `w_ssm_out` + AR/Add + `post_attn_norm`
                    self.push_prefill_row_parallel_and_next(
                        &mut plan,
                        w_ssm_out,
                        pf_b1,
                        pf_b2,
                        m_real,
                        m_pad,
                        Some(post_attn_norm),
                    );

                    // Batched SwiGLU FFN (`w_gate`, `w_up`, `swiglu`, `w_down` + AR/Add + next layer norm)
                    Self::push_f32_to_f16(&mut plan, pfk.f32_to_f16, pf_xn, pf_af16, m_real * h, true);
                    Self::push_batched_linear(&mut plan, &pfk, iq3_luts, pf_wf16, w_ffn_gate, pf_af16, pf_b0, m_pad, true);
                    Self::push_batched_linear(&mut plan, &pfk, iq3_luts, pf_wf16, w_ffn_up, pf_af16, pf_b1, m_pad, true);
                    {
                        let n_el = m_real * inter_loc;
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b0.to_le_bytes());
                        p[8..16].copy_from_slice(&pf_b1.to_le_bytes());
                        p[16..24].copy_from_slice(&pf_b2.to_le_bytes());
                        p[24..28].copy_from_slice(&n_el.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.swiglu,
                            grid: ((n_el + 255) / 256, 1, 1),
                            params: p,
                            param_len: 28,
                            wait_before: true,
                        });
                    }
                    self.push_prefill_row_parallel_and_next(
                        &mut plan,
                        w_ffn_down,
                        pf_b2,
                        pf_b3,
                        m_real,
                        m_pad,
                        next_layer_norm,
                    );
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    let proj_qkv = gqa.proj_qkv;
                    let attn_q_norm = gqa.attn_q_norm;
                    let attn_k_norm = gqa.attn_k_norm;
                    let w_o = gqa.w_o;
                    let post_attn_norm = gqa.post_attn_norm;
                    let w_ffn_gate = gqa.w_ffn_gate;
                    let w_ffn_up = gqa.w_ffn_up;
                    let w_ffn_down = gqa.w_ffn_down;
                    let k_cache = gqa.k_cache;
                    let v_cache = gqa.v_cache;

                    Self::push_f32_to_f16(&mut plan, pfk.f32_to_f16, pf_xn, pf_af16, m_real * h, true);
                    let (q_ptr, k_ptr, v_ptr, q_str, k_str, v_str) = match proj_qkv {
                        GqaProjQkv::FusedQkv(w_qkv) => {
                            let s = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_qkv, pf_af16, pf_b0, m_pad, true,
                            );
                            (
                                pf_b0,
                                pf_b0 + (q_full_loc as u64) * 4,
                                pf_b0 + ((q_full_loc + kv_dim_loc) as u64) * 4,
                                s, s, s,
                            )
                        }
                        GqaProjQkv::FusedQkAndV { w_qk, w_v } => {
                            let sqk = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_qk, pf_af16, pf_b0, m_pad, true,
                            );
                            let sv = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_v, pf_af16, pf_b3, m_pad, true,
                            );
                            (pf_b0, pf_b0 + (q_full_loc as u64) * 4, pf_b3, sqk, sqk, sv)
                        }
                        GqaProjQkv::QAndFusedKv { w_q, w_kv } => {
                            let sq = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_q, pf_af16, pf_b0, m_pad, true,
                            );
                            let skv = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_kv, pf_af16, pf_b3, m_pad, true,
                            );
                            (pf_b0, pf_b3, pf_b3 + (kv_dim_loc as u64) * 4, sq, skv, skv)
                        }
                        GqaProjQkv::Separate { w_q, w_k, w_v } => {
                            let sq = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_q, pf_af16, pf_b0, m_pad, true,
                            );
                            let sk = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_k, pf_af16, pf_b2, m_pad, true,
                            );
                            let sv = Self::push_batched_linear(
                                &mut plan, &pfk, iq3_luts, pf_wf16, w_v, pf_af16, pf_b3, m_pad, true,
                            );
                            (pf_b0, pf_b2, pf_b3, sq, sk, sv)
                        }
                    };

                    // Fused multi-token Q-norm+RoPE + K-norm+RoPE + KV-cache write (`pf_b1` holds Q_out)
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&q_ptr.to_le_bytes());
                        p[8..16].copy_from_slice(&k_ptr.to_le_bytes());
                        p[16..24].copy_from_slice(&v_ptr.to_le_bytes());
                        p[24..32].copy_from_slice(&attn_q_norm.to_le_bytes());
                        p[32..40].copy_from_slice(&attn_k_norm.to_le_bytes());
                        p[40..48].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[48..56].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[56..64].copy_from_slice(&pf_b1.to_le_bytes());
                        p[64..72].copy_from_slice(&k_cache.to_le_bytes());
                        p[72..80].copy_from_slice(&v_cache.to_le_bytes());
                        p[80..84].copy_from_slice(&nh_loc.to_le_bytes());
                        p[84..88].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[88..92].copy_from_slice(&q_str.to_le_bytes());
                        p[92..96].copy_from_slice(&k_str.to_le_bytes());
                        p[96..100].copy_from_slice(&v_str.to_le_bytes());
                        p[100..104].copy_from_slice(&start_pos.to_le_bytes());
                        p[104..108].copy_from_slice(&eps.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: pfk.gqa_norm_rope_kv_prefill,
                            grid: (nh_loc + nkv_loc, m_real as u16, 1),
                            params: p,
                            param_len: 108,
                            wait_before: true,
                        });
                    }
                    // Multi-token 8-warp causal FlashPrefill + sigmoid gate -> `pf_b2`
                    {
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b1.to_le_bytes());
                        p[8..16].copy_from_slice(&k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&q_ptr.to_le_bytes());
                        p[32..40].copy_from_slice(&pf_b2.to_le_bytes());
                        p[40..44].copy_from_slice(&start_pos.to_le_bytes());
                        p[44..48].copy_from_slice(&nh_loc.to_le_bytes());
                        p[48..52].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[52..56].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[56..60].copy_from_slice(&q_str.to_le_bytes());
                        p[60..64].copy_from_slice(&attn_scale.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: pfk.attn_prefill,
                            grid: (nh_loc, m_real as u16, 1),
                            params: p,
                            param_len: 64,
                            wait_before: true,
                        });
                    }
                    // Row-parallel `w_o` + AR/Add + `post_attn_norm`
                    self.push_prefill_row_parallel_and_next(
                        &mut plan,
                        w_o,
                        pf_b2,
                        pf_b3,
                        m_real,
                        m_pad,
                        Some(post_attn_norm),
                    );

                    // Batched SwiGLU FFN
                    Self::push_f32_to_f16(&mut plan, pfk.f32_to_f16, pf_xn, pf_af16, m_real * h, true);
                    Self::push_batched_linear(&mut plan, &pfk, iq3_luts, pf_wf16, w_ffn_gate, pf_af16, pf_b0, m_pad, true);
                    Self::push_batched_linear(&mut plan, &pfk, iq3_luts, pf_wf16, w_ffn_up, pf_af16, pf_b1, m_pad, true);
                    {
                        let n_el = m_real * inter_loc;
                        let mut p = [0u8; 112];
                        p[0..8].copy_from_slice(&pf_b0.to_le_bytes());
                        p[8..16].copy_from_slice(&pf_b1.to_le_bytes());
                        p[16..24].copy_from_slice(&pf_b2.to_le_bytes());
                        p[24..28].copy_from_slice(&n_el.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.swiglu,
                            grid: ((n_el + 255) / 256, 1, 1),
                            params: p,
                            param_len: 28,
                            wait_before: true,
                        });
                    }
                    self.push_prefill_row_parallel_and_next(
                        &mut plan,
                        w_ffn_down,
                        pf_b2,
                        pf_b3,
                        m_real,
                        m_pad,
                        next_layer_norm,
                    );
                }
            }
        }

        // Only normalize & project the FINAL token row (`m_real - 1`) through the vocab-parallel LM head!
        if compute_logits {
            let last_x_va = pf_x + ((m_real - 1) as u64) * (h as u64) * 4;
            let out_q8_on = self.use_dp4a && kind_uses_dp4a(self.w_output.kind);
            let q8_pair = (self.va_xq, self.va_xds);
            Self::push_fused_rmsnorm_m0(
                &mut plan,
                &self.kernels,
                last_x_va,
                self.va_output_norm,
                0, // p_x_out = 0 -> skip redundant copy!
                self.va_x_norm,
                if out_q8_on { Some(q8_pair) } else { None },
                h,
                eps,
                1,
                true,
            );
            Self::push_gemv_auto(
                &mut plan,
                &self.kernels,
                iq3_luts,
                self.w_output,
                self.va_x_norm,
                if out_q8_on { Some(q8_pair) } else { None },
                self.va_logits,
                true,
            );
            if !need_full_logits {
                {
                    let mut p = [0u8; 112];
                    p[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[24..28].copy_from_slice(&(self.vocab_local as u32).to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.argmax_s1,
                        grid: (256, 1, 1),
                        params: p,
                        param_len: 28,
                        wait_before: true,
                    });
                }
                {
                    let mut p = [0u8; 112];
                    p[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[16..24].copy_from_slice(&self.out_token_sys_va.to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.argmax_s2,
                        grid: (1, 1, 1),
                        params: p,
                        param_len: 24,
                        wait_before: true,
                    });
                }
            }
        }
        plan
    }

    /// Execute a `StepItem` stream cleanly respecting `BATCH_MAX_OPS (1024)` and `PB_RING_BYTES (64 KiB)`
    /// across all TP ranks in lock-step (NEVER splitting between a `SemRelease` and its `SemAcquireGeq`!).
    fn execute_steps(&mut self, plan: &[StepItem], hub: &AllReduceHub) -> Result<(), String> {
        if self.tp == 1 && std::env::var_os("DYALITH_PROFILE").is_some()
            && plan.iter().any(|s| matches!(s, StepItem::Op { kernel, .. } if kernel.va == self.kernels.argmax_s1.va))
        {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, Ordering::Relaxed) {
                let mut by_va: std::collections::BTreeMap<u64, (usize, u64)> = std::collections::BTreeMap::new();
                for st in plan {
                    if let StepItem::Op { kernel, grid, params, param_len, .. } = st {
                        let ns = self.dev.launch_compute(
                            kernel.va, None, kernel.regs, kernel.barriers, kernel.smem_bytes, 0,
                            *grid, (kernel.block_x, 1, 1), &params[..*param_len], 1,
                        )?;
                        let e = by_va.entry(kernel.va).or_insert((0, 0));
                        e.0 += 1;
                        e.1 += ns;
                    }
                }
                let name_of = |va: u64| -> &'static str {
                    let ks = &self.kernels;
                    if va == ks.rmsnorm.va { "rmsnorm" }
                    else if va == ks.swiglu.va { "swiglu" }
                    else if va == ks.vec_add.va { "vec_add" }
                    else if va == ks.kv_append.va { "kv_append" }
                    else if va == ks.gemv_q4g32.va { "gemv_q4g32" }
                    else if va == ks.gemv_q5g32.va { "gemv_q5g32" }
                    else if va == ks.gemv_q6g16.va { "gemv_q6g16" }
                    else if Some(va) == ks.gemv_iq4xs.map(|k| k.va) { "gemv_iq4xs" }
                    else if Some(va) == ks.gemv_iq4g32.map(|k| k.va) { "gemv_iq4g32" }
                    else if Some(va) == ks.gemv_iq3s.map(|k| k.va) { "gemv_iq3s" }
                    else if Some(va) == ks.gemv_iq3xxs.map(|k| k.va) { "gemv_iq3xxs" }
                    else if Some(va) == ks.gemv_q3g16.map(|k| k.va) { "gemv_q3g16" }
                    else if Some(va) == ks.gemv_iq2g16.map(|k| k.va) { "gemv_iq2g16" }
                    else if Some(va) == ks.gemv_q2g16.map(|k| k.va) { "gemv_q2g16" }
                    else if va == ks.gemv_q8g32.va { "gemv_q8g32" }
                    else if Some(va) == ks.gemv_q8g32_smalln.map(|k| k.va) { "gemv_q8g32_smalln" }
                    else if va == ks.gemv_bf16.va { "gemv_bf16" }
                    else if Some(va) == ks.swiglu_q4g32.map(|k| k.va) { "swiglu_q4g32" }
                    else if Some(va) == ks.swiglu_q5g32.map(|k| k.va) { "swiglu_q5g32" }
                    else if Some(va) == ks.swiglu_q6g16.map(|k| k.va) { "swiglu_q6g16" }
                    else if Some(va) == ks.swiglu_iq4xs.map(|k| k.va) { "swiglu_iq4xs" }
                    else if Some(va) == ks.swiglu_iq4g32.map(|k| k.va) { "swiglu_iq4g32" }
                    else if Some(va) == ks.swiglu_iq3s.map(|k| k.va) { "swiglu_iq3s" }
                    else if Some(va) == ks.swiglu_iq3xxs.map(|k| k.va) { "swiglu_iq3xxs" }
                    else if Some(va) == ks.swiglu_q3g16.map(|k| k.va) { "swiglu_q3g16" }
                    else if Some(va) == ks.swiglu_iq2g16.map(|k| k.va) { "swiglu_iq2g16" }
                    else if Some(va) == ks.swiglu_q2g16.map(|k| k.va) { "swiglu_q2g16" }
                    else if Some(va) == ks.swiglu_q8g32.map(|k| k.va) { "swiglu_q8g32" }
                    else if Some(va) == ks.swiglu_bf16.map(|k| k.va) { "swiglu_bf16" }
                    else if Some(va) == ks.quantize_q8_1.map(|k| k.va) { "quantize_q8_1" }
                    else if Some(va) == ks.dp4a_gemv_q4g32.map(|k| k.va) { "dp4a_gemv_q4g32" }
                    else if Some(va) == ks.dp4a_gemv_q5g32.map(|k| k.va) { "dp4a_gemv_q5g32" }
                    else if Some(va) == ks.dp4a_gemv_q6g16.map(|k| k.va) { "dp4a_gemv_q6g16" }
                    else if Some(va) == ks.dp4a_gemv_iq4xs.map(|k| k.va) { "dp4a_gemv_iq4xs" }
                    else if Some(va) == ks.dp4a_gemv_iq3s.map(|k| k.va) { "dp4a_gemv_iq3s" }
                    else if Some(va) == ks.dp4a_gemv_iq3xxs.map(|k| k.va) { "dp4a_gemv_iq3xxs" }
                    else if Some(va) == ks.dp4a_gemv_q3g16.map(|k| k.va) { "dp4a_gemv_q3g16" }
                    else if Some(va) == ks.dp4a_gemv_iq2g16.map(|k| k.va) { "dp4a_gemv_iq2g16" }
                    else if Some(va) == ks.dp4a_swiglu_q4g32.map(|k| k.va) { "dp4a_swiglu_q4g32" }
                    else if Some(va) == ks.dp4a_swiglu_q5g32.map(|k| k.va) { "dp4a_swiglu_q5g32" }
                    else if Some(va) == ks.dp4a_swiglu_q6g16.map(|k| k.va) { "dp4a_swiglu_q6g16" }
                    else if Some(va) == ks.dp4a_swiglu_iq4xs.map(|k| k.va) { "dp4a_swiglu_iq4xs" }
                    else if Some(va) == ks.dp4a_swiglu_iq3s.map(|k| k.va) { "dp4a_swiglu_iq3s" }
                    else if Some(va) == ks.dp4a_swiglu_iq3xxs.map(|k| k.va) { "dp4a_swiglu_iq3xxs" }
                    else if Some(va) == ks.dp4a_swiglu_q3g16.map(|k| k.va) { "dp4a_swiglu_q3g16" }
                    else if Some(va) == ks.dp4a_swiglu_iq2g16.map(|k| k.va) { "dp4a_swiglu_iq2g16" }
                    else if Some(va) == ks.fused_rmsnorm_m0.map(|k| k.va) { "fused_rmsnorm_m0" }
                    else if Some(va) == ks.fused_rmsnorm_m0_q8.map(|k| k.va) { "fused_rmsnorm_m0_q8" }
                    else if Some(va) == ks.fused_add_rmsnorm_tp.map(|k| k.va) { "fused_add_rmsnorm" }
                    else if Some(va) == ks.fused_add_rmsnorm_tp_q8.map(|k| k.va) { "fused_add_rmsnorm_q8" }
                    else if Some(va) == ks.rmsnorm_gated_q8.map(|k| k.va) { "rmsnorm_gated_q8" }
                    else if Some(va) == ks.fused_gqa_norm_rope_kv.map(|k| k.va) { "fused_gqa_norm_rope" }
                    else if va == ks.conv1d_silu.va { "conv1d_silu" }
                    else if va == ks.deltanet_step.va { "deltanet_step" }
                    else if va == ks.rmsnorm_gated.va { "rmsnorm_gated" }
                    else if va == ks.head_norm_rope_d256.va { "head_norm_rope" }
                    else if va == ks.attn_d256_gated.va { "attn_d256_gated" }
                    else if va == ks.argmax_s1.va { "argmax_s1" }
                    else if va == ks.argmax_s2.va { "argmax_s2" }
                    else { "unknown" }
                };
                let mut rows: Vec<(&'static str, usize, f64)> = by_va
                    .into_iter()
                    .map(|(va, (cnt, ns))| (name_of(va), cnt, ns as f64 / 1e6))
                    .collect();
                rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
                let tot_ms: f64 = rows.iter().map(|r| r.2).sum();
                let tot_ops: usize = rows.iter().map(|r| r.1).sum();
                eprintln!("\n=== [DYALITH_PROFILE] Hardware GPU Kernel Breakdown ({tot_ops} ops, GPU sum = {tot_ms:.2} ms) ===");
                for (nm, cnt, ms) in rows {
                    eprintln!("  {:20} | {:4} ops | {:6.2} ms ({:5.1}%) | {:6.1} us/op", nm, cnt, ms, 100.0 * ms / tot_ms, ms * 1e3 / cnt as f64);
                }
                return Ok(());
            }
        }
        let mut chunk: Vec<BatchStep<'_>> = Vec::with_capacity(MAX_OPS_PER_CHUNK + 128);
        let mut chunk_ops = 0usize;
        let mut chunk_dwords = 32usize;

        let flush = |dev: &mut VoltaDevice, chunk: &mut Vec<BatchStep<'_>>| -> Result<(), String> {
            if chunk.is_empty() {
                return Ok(());
            }
            dev.launch_steps_fast(chunk)?;
            chunk.clear();
            Ok(())
        };

        let mut i = 0usize;
        while i < plan.len() {
            match &plan[i] {
                StepItem::HostAllReduceAdd { n_elems } => {
                    flush(&mut self.dev, &mut chunk)?;
                    chunk_ops = 0;
                    chunk_dwords = 32;
                    hub.all_reduce_sum_f32(self.rank, *n_elems as usize);
                    // Emit vec_add(va_x, ar_in_sys_va, va_x, n_elems) in its own tiny launch
                    let mut p = [0u8; 28];
                    p[0..8].copy_from_slice(&self.va_x.to_le_bytes());
                    p[8..16].copy_from_slice(&self.ar_in_sys_va.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_x.to_le_bytes());
                    p[24..28].copy_from_slice(&n_elems.to_le_bytes());
                    let op = BatchStep::Op(BatchOp {
                        prog_va: self.kernels.vec_add.va,
                        const2_va: None,
                        regs: self.kernels.vec_add.regs,
                        barriers: self.kernels.vec_add.barriers,
                        smem_bytes: self.kernels.vec_add.smem_bytes,
                        slm_bytes: 0,
                        grid: ((*n_elems + 255) / 256, 1, 1),
                        block: (self.kernels.vec_add.block_x, 1, 1),
                        params: &p,
                        wait_before: false,
                    });
                    self.dev.launch_steps_fast(&[op])?;
                    i += 1;
                }
                StepItem::Op {
                    kernel,
                    grid,
                    params,
                    param_len,
                    wait_before,
                } => {
                    // Only split BEFORE a safe sequential boundary (`wait_before == true`) so we never
                    // split a concurrent wave or a SysMembar/SemRelease/SemAcquireGeq collective group!
                    if *wait_before
                        && !chunk.is_empty()
                        && (chunk_ops >= MAX_OPS_PER_CHUNK || chunk_dwords >= MAX_DWORDS_PER_CHUNK)
                    {
                        flush(&mut self.dev, &mut chunk)?;
                        chunk_ops = 0;
                        chunk_dwords = 32;
                    }
                    let wb = if chunk_ops == 0 { false } else { *wait_before };
                    chunk.push(BatchStep::Op(BatchOp {
                        prog_va: kernel.va,
                        const2_va: None,
                        regs: kernel.regs,
                        barriers: kernel.barriers,
                        smem_bytes: kernel.smem_bytes,
                        slm_bytes: 0,
                        grid: *grid,
                        block: (kernel.block_x, 1, 1),
                        params: &params[..*param_len],
                        wait_before: wb,
                    }));
                    chunk_ops += 1;
                    chunk_dwords += if wb { 10 } else { 6 };
                    i += 1;
                }
                StepItem::SysMembar => {
                    chunk.push(BatchStep::SysMembar);
                    chunk_dwords += 6;
                    i += 1;
                }
                StepItem::SemRelease { va, val } => {
                    chunk.push(BatchStep::SemRelease { va: *va, val: *val });
                    chunk_dwords += 8;
                    i += 1;
                }
                StepItem::SemAcquireGeq { va, val } => {
                    chunk.push(BatchStep::SemAcquireGeq { va: *va, val: *val });
                    chunk_dwords += 8;
                    i += 1;
                }
                StepItem::InvalidateL1 => {
                    chunk.push(BatchStep::InvalidateL1);
                    chunk_dwords += 4;
                    i += 1;
                }
            }
        }
        flush(&mut self.dev, &mut chunk)?;
        Ok(())
    }

    fn publish_last_logits(
        &mut self,
        coord: &SharedCoord,
        need_full_logits: bool,
    ) -> Result<(), String> {
        if !need_full_logits {
            // Zero-DMA 8-byte read directly from coherent pinned sysmem!
            let ptr = self.dev.buf(self.out_token_sys_id).cpu_ptr as *const u32;
            let local_idx = unsafe { ptr::read_volatile(ptr) };
            let local_val = f32::from_bits(unsafe { ptr::read_volatile(ptr.add(1)) });
            let global_id = self.v_start as u32 + local_idx;
            let mut out = coord.argmax_out.lock().unwrap_or_else(|e| e.into_inner());
            out[self.rank] = (global_id, local_val);
        } else {
            let n_bytes = self.vocab_local * 4;
            if self.logits_shard_bytes.len() != n_bytes {
                self.logits_shard_bytes.resize(n_bytes, 0);
            }
            download_chunked(
                &mut self.dev,
                self.stg_id,
                self.va_logits,
                &mut self.logits_shard_bytes,
            )?;
            let shard_f32: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    self.logits_shard_bytes.as_ptr() as *const f32,
                    self.vocab_local,
                )
            };
            let mut dst = coord.logits_out.lock().unwrap_or_else(|e| e.into_inner());
            if dst.len() != coord.vocab_size {
                dst.resize(coord.vocab_size, 0.0);
            }
            dst[self.v_start..self.v_start + self.vocab_local].copy_from_slice(shard_f32);
        }
        Ok(())
    }

    fn run_forward_tokens(
        &mut self,
        source: &Qwen35ModelSource,
        coord: &SharedCoord,
        tokens: &[u32],
        start_pos: u32,
        need_full_logits: bool,
        compute_last_logits: bool,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let end_pos = (start_pos as usize) + tokens.len();
        if end_pos > self.max_seq {
            return Err(format!(
                "sequence end position {} exceeds max_seq={}",
                end_pos - 1,
                self.max_seq
            ));
        }
        let h_bytes = self.cfg.hidden_dim * 4;
        let mut idx = 0usize;

        // Task 2C Chunked Tensor-Core (`HMMA.884`) Batched Prefill (`CHUNK_M = 128`)!
        while self.use_batch_prefill && (tokens.len() - idx) >= PREFILL_MIN_BATCH {
            let m_real = (tokens.len() - idx).min(PREFILL_CHUNK_M);
            let pos = start_pos + idx as u32;
            let is_final = compute_last_logits && (idx + m_real == tokens.len());

            // Copy `m_real` FP32 embeddings straight into pinned `stg_id` sysmem (zero DMA!)
            for t in 0..m_real {
                source.read_token_embedding(tokens[idx + t], &mut self.emb_scratch)?;
                let emb_bytes = unsafe {
                    std::slice::from_raw_parts(self.emb_scratch.as_ptr() as *const u8, h_bytes)
                };
                self.dev.buf_mut(self.stg_id).as_mut_slice()[t * h_bytes..(t + 1) * h_bytes]
                    .copy_from_slice(emb_bytes);
            }
            std::sync::atomic::fence(Ordering::Release);

            let steps = self.build_prefill_chunk_steps(pos, m_real as u32, is_final, need_full_logits);
            self.execute_steps(&steps, &coord.hub)?;
            if is_final {
                self.publish_last_logits(coord, need_full_logits)?;
            }
            idx += m_real;
        }

        // Single-token fast path (`M = 1` DP4A decode + short <16 token tails)
        while idx < tokens.len() {
            let tok = tokens[idx];
            let pos = start_pos + idx as u32;
            let is_last = compute_last_logits && (idx + 1 == tokens.len());

            // 1. Upload FP32 token embedding (zero-DMA direct pinned sysmem copy on fused Volta path!)
            source.read_token_embedding(tok, &mut self.emb_scratch)?;
            let emb_bytes = unsafe {
                std::slice::from_raw_parts(self.emb_scratch.as_ptr() as *const u8, h_bytes)
            };
            if self.use_fused_norm {
                self.dev.buf_mut(self.emb_sys_id).as_mut_slice()[..h_bytes].copy_from_slice(emb_bytes);
                std::sync::atomic::fence(Ordering::Release);
            } else {
                let stg_va = self.dev.buf(self.stg_id).gpu_va;
                self.dev.buf_mut(self.stg_id).as_mut_slice()[..h_bytes].copy_from_slice(emb_bytes);
                self.dev.dma_copy(self.va_x, stg_va, h_bytes)?;
            }

            // 2. Execute all layers (+ LM head on last token)
            let steps = self.build_token_steps(pos, is_last, need_full_logits);
            self.execute_steps(&steps, &coord.hub)?;

            // 3. Publish output on last token
            if is_last {
                self.publish_last_logits(coord, need_full_logits)?;
            }
            idx += 1;
        }
        Ok(())
    }
}

/// Generation timing & token telemetry returned by [`Qwen35Engine::generate_stream`].
#[derive(Clone, Debug)]
pub struct Qwen35GenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub generated_ids: Vec<u32>,
    pub finish_reason: &'static str,
}

impl Qwen35GenStats {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_s > 0.0 {
            self.prompt_tokens as f64 / self.prefill_s
        } else {
            0.0
        }
    }
    pub fn decode_tok_s(&self) -> f64 {
        // First token comes from prefill; remaining (completion_tokens - 1) are decode steps
        let decode_steps = self.completion_tokens.saturating_sub(1);
        if self.decode_s > 0.0 && decode_steps > 0 {
            decode_steps as f64 / self.decode_s
        } else {
            0.0
        }
    }
}

/// Unified bare-metal Multi-GPU (`TP = 1..N`) Qwen3.5 inference engine (`sm_70` Volta + `sm_120a` Blackwell).
pub struct Qwen35Engine {
    source: Arc<Qwen35ModelSource>,
    gpu_ids: Vec<usize>,
    arch: GpuArchKind,
    gpu_ar_enabled: bool,
    max_seq: usize,
    per_gpu_weight_bytes: Vec<usize>,
    total_state_bytes: usize,
    load_time_s: f64,
    ops_per_decode_token: usize,
    coord: Arc<SharedCoord>,
    workers: Vec<JoinHandle<()>>,
}

impl Qwen35Engine {
    /// Load a Qwen3.5 model (`.gguf`, multi-shard GGUF dir, or SafeTensors dir) across `TP` GPUs.
    /// When `requested_gpus` is `None` or empty, automatically shards across ALL Volta (or Blackwell) GPUs!
    pub fn load<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let source = Arc::new(Qwen35ModelSource::open(path.as_ref())?);
        let model_max_ctx = source.cfg.max_context_length.max(1024);
        let max_seq = max_seq.clamp(1024, model_max_ctx);
        let gpu_ids = discover_qwen35_gpus(requested_gpus, &source.cfg)?;
        let tp = gpu_ids.len();

        let coord = Arc::new(SharedCoord {
            tp,
            vocab_size: source.cfg.vocab_size,
            mu: Mutex::new(CoordState {
                epoch: 0,
                cmd: WorkerCmd::None,
                first_err: None,
            }),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
            bar1: SpinBarrier::new(tp),
            bar2: SpinBarrier::new(tp),
            ar_rendezvous: Mutex::new(GpuArRendezvous::default()),
            hub: AllReduceHub::new(tp),
            argmax_out: Mutex::new(vec![(0u32, f32::NEG_INFINITY); tp]),
            logits_out: Mutex::new(Vec::new()),
            snapshot_out: Mutex::new((0..tp).map(|_| Vec::new()).collect()),
            init_results: Mutex::new((0..tp).map(|_| None).collect()),
            done_workers: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(tp);
        for (rank, &gpu_id) in gpu_ids.iter().enumerate() {
            let src_c = Arc::clone(&source);
            let coord_c = Arc::clone(&coord);
            let handle = std::thread::Builder::new()
                .name(format!("qwen35-gpu{gpu_id}-r{rank}"))
                .spawn(move || {
                    let init_res = RankWorker::init(rank, gpu_id, max_seq, &src_c, &coord_c);
                    match init_res {
                        Ok((mut worker, info)) => {
                            {
                                let mut ir = coord_c.init_results.lock().unwrap_or_else(|e| e.into_inner());
                                ir[rank] = Some(Ok(info));
                            }
                            if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1 == coord_c.tp {
                                let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                coord_c.cv_done.notify_all();
                            }

                            let mut seen_epoch = 0u64;
                            loop {
                                let cmd = {
                                    let mut st = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    while st.epoch == seen_epoch {
                                        st = coord_c.cv_start.wait(st).unwrap_or_else(|e| e.into_inner());
                                    }
                                    seen_epoch = st.epoch;
                                    st.cmd.clone()
                                };

                                let res = match cmd {
                                    WorkerCmd::None => Ok(()),
                                    WorkerCmd::ResetState => worker.reset_state(),
                                    WorkerCmd::SaveState { used_seq } => {
                                        worker.save_state_snapshot(used_seq, &coord_c)
                                    }
                                    WorkerCmd::RestoreState { ref snapshot } => {
                                        worker.restore_state_snapshot(snapshot)
                                    }
                                    WorkerCmd::ForwardTokens {
                                        ref tokens,
                                        start_pos,
                                        need_full_logits,
                                        compute_last_logits,
                                    } => worker.run_forward_tokens(
                                        &src_c,
                                        &coord_c,
                                        tokens,
                                        start_pos,
                                        need_full_logits,
                                        compute_last_logits,
                                    ),
                                    WorkerCmd::Shutdown => break,
                                };

                                if let Err(e) = res {
                                    let mut st = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    if st.first_err.is_none() {
                                        st.first_err = Some(format!("rank {rank} (GPU {gpu_id}): {e}"));
                                    }
                                }
                                if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1 == coord_c.tp {
                                    let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    coord_c.cv_done.notify_all();
                                }
                            }
                        }
                        Err(e) => {
                            {
                                let mut ir = coord_c.init_results.lock().unwrap_or_else(|e| e.into_inner());
                                ir[rank] = Some(Err(format!("rank {rank} (GPU {gpu_id}): {e}")));
                            }
                            if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1 == coord_c.tp {
                                let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                coord_c.cv_done.notify_all();
                            }
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn worker thread for GPU {gpu_id}: {e}"))?;
            workers.push(handle);
        }

        // Wait for all TP workers to finish initialization
        {
            let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
            while coord.done_workers.load(Ordering::Acquire) < tp {
                st = coord.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }

        let mut init_infos = Vec::with_capacity(tp);
        let mut init_err = None;
        {
            let mut ir = coord.init_results.lock().unwrap_or_else(|e| e.into_inner());
            for slot in ir.iter_mut() {
                match slot.take() {
                    Some(Ok(info)) => init_infos.push(info),
                    Some(Err(e)) => {
                        if init_err.is_none() {
                            init_err = Some(e);
                        }
                    }
                    None => {
                        if init_err.is_none() {
                            init_err = Some("worker exited without init result".to_string());
                        }
                    }
                }
            }
        }
        if let Some(e) = init_err {
            // Shut down any live workers cleanly before returning error
            {
                let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.cmd = WorkerCmd::Shutdown;
                st.epoch += 1;
                coord.cv_start.notify_all();
            }
            for h in workers {
                let _ = h.join();
            }
            return Err(e);
        }

        let arch = init_infos[0].arch;
        let gpu_ar_enabled = init_infos.iter().all(|i| i.gpu_ar_enabled);
        let per_gpu_weight_bytes: Vec<usize> = init_infos.iter().map(|i| i.weight_bytes).collect();
        let total_state_bytes: usize = init_infos.iter().map(|i| i.state_bytes).sum();
        let ops_per_decode_token = init_infos[0].ops_per_decode_token;
        let load_time_s = t0.elapsed().as_secs_f64();

        Ok(Self {
            source,
            gpu_ids,
            arch,
            gpu_ar_enabled,
            max_seq,
            per_gpu_weight_bytes,
            total_state_bytes,
            load_time_s,
            ops_per_decode_token,
            coord,
            workers,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn cfg(&self) -> &Qwen35ArchConfig {
        &self.source.cfg
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.source.tokenizer
    }

    pub fn is_safetensors(&self) -> bool {
        self.source.is_safetensors()
    }

    pub fn gpu_ids(&self) -> &[usize] {
        &self.gpu_ids
    }

    pub fn tp(&self) -> usize {
        self.gpu_ids.len()
    }

    pub fn arch_label(&self) -> &'static str {
        match self.arch {
            GpuArchKind::PascalSm60 => "Pascal sm_60",
            GpuArchKind::PascalSm61 => "Pascal sm_61",
            GpuArchKind::VoltaSm70 => "Volta sm_70",
            GpuArchKind::BlackwellSm120 => "Blackwell sm_120a",
        }
    }

    pub fn ar_transport_label(&self) -> &'static str {
        if self.tp() <= 1 {
            "single-gpu"
        } else if self.gpu_ar_enabled {
            "zero-host-gpu-ar"
        } else {
            "host-allreduce-hub"
        }
    }

    pub fn per_gpu_weight_bytes(&self) -> &[usize] {
        &self.per_gpu_weight_bytes
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.per_gpu_weight_bytes.iter().sum()
    }

    pub fn total_state_bytes(&self) -> usize {
        self.total_state_bytes
    }

    pub fn load_time_s(&self) -> f64 {
        self.load_time_s
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.ops_per_decode_token
    }

    fn dispatch(&mut self, cmd: WorkerCmd) -> Result<(), String> {
        self.coord.done_workers.store(0, Ordering::Release);
        {
            let mut st = self.coord.mu.lock().unwrap_or_else(|e| e.into_inner());
            st.first_err = None;
            st.cmd = cmd;
            st.epoch += 1;
            self.coord.cv_start.notify_all();
        }
        let mut st = self.coord.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.coord.done_workers.load(Ordering::Acquire) < self.coord.tp {
            st = self.coord.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = st.first_err.take() {
            return Err(err);
        }
        Ok(())
    }

    /// Zero all DeltaNet recurrent states & GQA KV caches across all TP GPUs.
    pub fn reset_state(&mut self) -> Result<(), String> {
        self.dispatch(WorkerCmd::ResetState)
    }

    /// Snapshot live DeltaNet recurrent states & active `0..used_seq` GQA KV caches across all TP GPUs.
    pub fn save_state_snapshot(&mut self, used_seq: usize) -> Result<Arc<Qwen35StateSnapshot>, String> {
        self.dispatch(WorkerCmd::SaveState { used_seq })?;
        let mut out = self.coord.snapshot_out.lock().unwrap_or_else(|e| e.into_inner());
        let mut per_rank = Vec::with_capacity(out.len());
        for slot in out.iter_mut() {
            per_rank.push(std::mem::take(slot));
        }
        Ok(Arc::new(Qwen35StateSnapshot { used_seq, per_rank }))
    }

    /// Restore a previously saved bit-exact hybrid state snapshot across all TP GPUs.
    pub fn restore_state_snapshot(&mut self, snapshot: &Arc<Qwen35StateSnapshot>) -> Result<(), String> {
        self.dispatch(WorkerCmd::RestoreState {
            snapshot: Arc::clone(snapshot),
        })
    }

    /// Prefill `tokens` starting at `start_pos` without computing LM head logits on the final token.
    pub fn prefill_only(&mut self, tokens: &[u32], start_pos: u32) -> Result<f64, String> {
        if tokens.is_empty() {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        self.dispatch(WorkerCmd::ForwardTokens {
            tokens: tokens.to_vec(),
            start_pos,
            need_full_logits: false,
            compute_last_logits: false,
        })?;
        Ok(t0.elapsed().as_secs_f64())
    }

    fn pick_global_argmax(&self) -> u32 {
        let out = self.coord.argmax_out.lock().unwrap_or_else(|e| e.into_inner());
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for &(id, val) in out.iter() {
            if val > best_val || (val == best_val && id < best_id) {
                best_val = val;
                best_id = id;
            }
        }
        best_id
    }

    fn sample_gathered_logits(
        &self,
        params: &SamplingParams,
        rng: &mut Rng64,
        history: &[u32],
    ) -> u32 {
        let mut logits = self.coord.logits_out.lock().unwrap_or_else(|e| e.into_inner());
        let dist = build_target_distribution(&mut logits, params, history);
        sample_from_sparse_dist(&dist, rng)
    }

    /// Execute `tokens` starting at `start_pos`, returning `(next_token, elapsed_s)`.
    /// Uses zero-DMA 8-byte GPU argmax whenever greedy (`temperature <= 1e-6 && !has_penalties()`),
    /// and gathers full vocab-parallel logits for stochastic / penalized sampling!
    pub fn forward_and_sample(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        params: &SamplingParams,
        rng: &mut Rng64,
        history: &[u32],
    ) -> Result<(u32, f64), String> {
        if tokens.is_empty() {
            return Err("forward_and_sample requires at least 1 token".to_string());
        }
        let need_full_logits = params.temperature > 1e-6 || params.has_penalties();
        let t0 = Instant::now();
        self.dispatch(WorkerCmd::ForwardTokens {
            tokens: tokens.to_vec(),
            start_pos,
            need_full_logits,
            compute_last_logits: true,
        })?;
        let next_tok = if need_full_logits {
            self.sample_gathered_logits(params, rng, history)
        } else {
            self.pick_global_argmax()
        };
        Ok((next_tok, t0.elapsed().as_secs_f64()))
    }

    /// Reset state, run `prompt_tokens`, and return the full FP32 `[vocab_size]` logit vector.
    pub fn prefill_logits(&mut self, prompt_tokens: &[u32]) -> Result<(Vec<f32>, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("prefill_logits requires at least 1 token".to_string());
        }
        self.reset_state()?;
        let t0 = Instant::now();
        self.dispatch(WorkerCmd::ForwardTokens {
            tokens: prompt_tokens.to_vec(),
            start_pos: 0,
            need_full_logits: true,
            compute_last_logits: true,
        })?;
        let logits = self
            .coord
            .logits_out
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Ok((logits, t0.elapsed().as_secs_f64()))
    }

    /// Reset state, prefill `prompt_tokens`, and stream up to `max_new_tokens` generated tokens
    /// through `on_token(token_id, delta_text)` (return `false` from `on_token` to stop early).
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        on_token: F,
    ) -> Result<Qwen35GenStats, String>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.reset_state()?;
        let (stats, _fed) = self.generate_stream_from_cached(
            prompt_tokens,
            0,
            max_new_tokens,
            params,
            extra_stop_tokens,
            on_token,
        )?;
        Ok(stats)
    }

    /// Continue from an already-restored (or zeroed) GPU state at `cached_prefix_len < full_prompt_tokens.len()`,
    /// prefilling only `&full_prompt_tokens[cached_prefix_len..]`, and returning `(stats, fed_tokens)` where
    /// `fed_tokens` is the exact sequence currently folded into GPU DeltaNet+KV state (ready to snapshot!).
    pub fn generate_stream_from_cached<F>(
        &mut self,
        full_prompt_tokens: &[u32],
        cached_prefix_len: usize,
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<(Qwen35GenStats, Vec<u32>), String>
    where
        F: FnMut(u32, &str) -> bool,
    {
        if full_prompt_tokens.is_empty() {
            return Err("prompt_tokens cannot be empty".to_string());
        }
        if cached_prefix_len >= full_prompt_tokens.len() {
            return Err(format!(
                "cached_prefix_len ({cached_prefix_len}) must be < prompt_tokens.len() ({})",
                full_prompt_tokens.len()
            ));
        }
        let mut rng = Rng64::from_seed(params.seed.unwrap_or(42));
        let mut history: Vec<u32> = full_prompt_tokens.to_vec();
        let mut fed_tokens: Vec<u32> = full_prompt_tokens.to_vec();
        let eos_ids = self.cfg().eos_token_ids.clone();
        let is_stop = |tok: u32| eos_ids.contains(&tok) || extra_stop_tokens.contains(&tok);

        let delta_prompt = &full_prompt_tokens[cached_prefix_len..];
        let (mut cur_tok, prefill_s) = self.forward_and_sample(
            delta_prompt,
            cached_prefix_len as u32,
            params,
            &mut rng,
            &history,
        )?;
        let mut generated_ids = Vec::with_capacity(max_new_tokens.min(4096));
        let mut prev_decoded = String::new();
        let mut finish_reason = "length";

        let decode_t0 = Instant::now();
        let mut decode_s = 0.0f64;

        for step in 0..max_new_tokens {
            if is_stop(cur_tok) {
                finish_reason = "stop";
                break;
            }
            generated_ids.push(cur_tok);
            history.push(cur_tok);

            // Incremental UTF-8-safe BPE detokenization
            let full_decoded = self.tokenizer().decode(&generated_ids);
            let delta = if full_decoded.len() >= prev_decoded.len()
                && full_decoded.starts_with(&prev_decoded)
            {
                &full_decoded[prev_decoded.len()..]
            } else {
                ""
            };
            let keep_going = on_token(cur_tok, delta);
            if !delta.is_empty() {
                prev_decoded = full_decoded;
            }
            if !keep_going {
                finish_reason = "stop";
                break;
            }
            if step + 1 >= max_new_tokens {
                break;
            }
            let pos = (full_prompt_tokens.len() + step) as u32;
            let (next_tok, dt) =
                self.forward_and_sample(&[cur_tok], pos, params, &mut rng, &history)?;
            fed_tokens.push(cur_tok);
            cur_tok = next_tok;
            decode_s += dt;
        }
        if decode_s == 0.0 && generated_ids.len() > 1 {
            decode_s = decode_t0.elapsed().as_secs_f64();
        }

        Ok((
            Qwen35GenStats {
                prompt_tokens: full_prompt_tokens.len(),
                completion_tokens: generated_ids.len(),
                prefill_s,
                decode_s,
                generated_ids,
                finish_reason,
            },
            fed_tokens,
        ))
    }
}

impl Drop for Qwen35Engine {
    fn drop(&mut self) {
        {
            let mut st = self.coord.mu.lock().unwrap_or_else(|e| e.into_inner());
            st.cmd = WorkerCmd::Shutdown;
            st.epoch += 1;
            self.coord.cv_start.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Format an OpenAI-style `(role, content)` chat message list into Qwen3.5 ChatML prompt text.
pub fn format_qwen35_chat_prompt(messages: &[(String, String)], enable_thinking: bool) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vocab_shard_range_exact_partition() {
        for &vocab in &[248_320usize, 151_936, 100_003] {
            for tp in [1usize, 2, 3, 4] {
                let mut covered = 0usize;
                let mut prev_end = 0usize;
                for r in 0..tp {
                    let (s, e) = vocab_shard_range(vocab, r, tp);
                    assert_eq!(s, prev_end);
                    assert!(e > s);
                    covered += e - s;
                    prev_end = e;
                }
                assert_eq!(covered, vocab);
            }
        }
    }

    #[test]
    fn test_gqa_kv_shard_spec_sharded_and_replicated() {
        // 27B: 24 Q heads, 4 KV heads, TP=4 -> each rank gets 6 Q heads, 1 KV head, ratio 6
        for r in 0..4 {
            assert_eq!(gqa_kv_shard_spec(24, 4, r, 4), (r, 1, 6));
        }
        // 27B: 24 Q heads, 4 KV heads, TP=3 -> whole KV groups [2, 1, 1] -> [12Q, 6Q, 6Q]
        assert_eq!(gqa_kv_shard_spec(24, 4, 0, 3), (0, 2, 6));
        assert_eq!(gqa_kv_shard_spec(24, 4, 1, 3), (2, 1, 6));
        assert_eq!(gqa_kv_shard_spec(24, 4, 2, 3), (3, 1, 6));
        // 0.8B / 2B: 8 Q heads, 2 KV heads, TP=4 -> R0,R1 share KV 0; R2,R3 share KV 1
        assert_eq!(gqa_kv_shard_spec(8, 2, 0, 4), (0, 1, 2));
        assert_eq!(gqa_kv_shard_spec(8, 2, 1, 4), (0, 1, 2));
        assert_eq!(gqa_kv_shard_spec(8, 2, 2, 4), (1, 1, 2));
        assert_eq!(gqa_kv_shard_spec(8, 2, 3, 4), (1, 1, 2));
        // 0.8B TP=3 -> [2Q/kv0, 2Q/kv0, 4Q/kv1]
        assert_eq!(gqa_kv_shard_spec(8, 2, 0, 3), (0, 1, 2));
        assert_eq!(gqa_kv_shard_spec(8, 2, 1, 3), (0, 1, 2));
        assert_eq!(gqa_kv_shard_spec(8, 2, 2, 3), (1, 1, 4));
    }

    #[test]
    fn test_vocab_shard_range_32_aligned_tp3() {
        let sh: Vec<(usize, usize)> = (0..3).map(|r| vocab_shard_range(248_320, r, 3)).collect();
        assert_eq!(sh, vec![(0, 82_784), (82_784, 165_568), (165_568, 248_320)]);
        for (s, e) in sh {
            assert_eq!((e - s) % 32, 0);
        }
    }
}
