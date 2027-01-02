//! Bare-metal multi-GPU (`TP = 1..4`) **Qwen3.5-MoE**, **Qwen4Exp** (`Qwen4-35B-A3B`), and
//! **Qwen3-MoE** inference engine for NVIDIA Volta (`GV100` / `sm_70`).
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Architecture & Technical Lineage
//! - **Megatron-LM Tensor Parallelism** (Shoeybi et al., `arXiv:1909.08053`, 2019):
//!   - **MoE block**: Exact FP32 router GEMV + GPU softmax/top-k/renorm runs deterministically
//!     on every rank. Active experts are sharded by `expert_ffn_dim / tp` (column-parallel
//!     `gate`/`up` with fused SiLU, row-parallel weighted `down`), and the shared expert is
//!     sharded by `shared_expert_ffn_dim / tp` with scalar `sigmoid(dot(x, w_shexp_gate))`
//!     applied locally before **1 AllReduce per MoE block**.
//!   - **Gated DeltaNet layers**: Q/K heads sharded (`H_k / tp`), V/z/alpha/beta sharded
//!     (`H_v / tp`), local `conv_state` + `ssm_state`, row-parallel `ssm_out` -> 1 AllReduce.
//!     Uses `SiLU(z)` gate for `qwen35moe` and `sigmoid(z)` gate for `qwen4exp`.
//!   - **Full Attention layers**: Q (+ optional fused Gate) sharded (`n_heads / tp`), K/V
//!     sharded or cleanly replicated when `n_kv_heads < tp`, local KV cache, row-parallel
//!     `attn_output` -> 1 AllReduce.
//!   - **Hyper-Connections & PLE (`qwen4exp`)**: Replicated 4-stream residual state
//!     `R[hc, H]` with `gr_read` / `gr_write` (`hc_combine`), plus optional layer-1
//!     16-head n-gram Per-Layer Embedding (PLE) with 9-frame dilation-3 depthwise conv.
//!   - **Vocab-Parallel LM Head**: Each rank computes `[v_start..v_end)` logits with
//!     zero-DMA 8-byte `(idx, val)` greedy reduction or parallel gather for sampling.
//! - **Zero-Host BAR1/Pinned-Sysmem P2P GPU-AR** (`TP in 2..=4`) with automatic fallback to
//!   [`AllReduceHub`] (`VOLTA_GPU_AR=0` or peer mapping unavailable), plus a clean zero-AR
//!   fast-path for `TP = 1`.
//! - **Bit-Exact State Snapshots** (`Qwen35MoeStateSnapshot`): Captures DeltaNet states,
//!   active `0..used_seq` GQA KV caches, and `qwen4exp` PLE conv history + n-gram context
//!   tokens for millisecond prefix restoration under `HybridRadixCache`.

use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
use dyalith_core::sharding::{split_deltanet_uneven, split_ffn_uneven, split_gqa_uneven};
use dyalith_kv::kv_policy::{
    resolve_embd_mmap_policy, resolve_kv_cache_mode, EmbdMmapMode, KvCacheMode, ResolvedKvPlan,
};
use dyalith_formats::mmap_embd::MmapEmbdTable;
use dyalith_formats::qwen35moe_loader::Qwen35MoeSource;
use dyalith_formats::gguf::GgufBpeTokenizer;
use dyalith_formats::qwen35_loader::{PackedMatrix, PackedQuantKind};
use dyalith_formats::qwen35moe_loader::{
    PackedExpertBank, Qwen35MoeArchConfig, Qwen35MoeArchKind, Qwen35MoeModelSource,
};
use dyalith_hal_nvrm::volta_dev::{
    enumerate_cards, BatchOp, BatchStep, GpuArchKind, PeerSysmemHandle, VoltaDevice,
};
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::dense_gqa_sm70::{
    emit_dense_gqa_attention_decode_sm70, emit_dense_gqa_head_norm_rope_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::qwen35_sm70::{
    emit_argmax_f32_stage1_sm70, emit_argmax_f32_stage2_sm70,
    emit_attention_decode_d256_gated_f32_sm70, emit_conv1d_silu_k4_f32_sm70,
    emit_deltanet_step_d128_f32_sm70, emit_gemv_bf16_f32_sm70, emit_gemv_iq4g32_f32_sm70,
    emit_gemv_q4g32_bf16_f32_sm70, emit_gemv_q5g32_bf16_f32_sm70, emit_gemv_q6g16_bf16_f32_sm70,
    emit_gemv_q8g32_f32_sm70, emit_gpu_ar_f32_reduce_add_sm70, emit_kv_append_f32_sm70,
    emit_qwen35_head_norm_rope_d256_sm70, emit_rmsnorm_f32_sm70, emit_rmsnorm_gated_d128_f32_sm70,
    emit_swiglu_f32_sm70, emit_vec_add_f32_sm70,
};
use dyalith_isa_sm70::qwen35moe_sm70::{
    emit_gemv_f32_f32_sm70, emit_gpu_ar_f32_sum_sm70, emit_hc_combine_f32_sm70,
    emit_hc_mix_mean_sigmoid_f32_sm70, emit_hc_silu_scale_f32_sm70,
    emit_moe_expert_down_weighted_bf16_sm70, emit_moe_expert_down_weighted_iq4g32_sm70,
    emit_moe_expert_down_weighted_q4g32_sm70, emit_moe_expert_down_weighted_q5g32_sm70,
    emit_moe_expert_down_weighted_q6g16_sm70, emit_moe_expert_down_weighted_q8g32_sm70,
    emit_moe_expert_gate_up_swiglu_bf16_sm70, emit_moe_expert_gate_up_swiglu_iq4g32_sm70,
    emit_moe_expert_gate_up_swiglu_q4g32_sm70, emit_moe_expert_gate_up_swiglu_q5g32_sm70,
    emit_moe_expert_gate_up_swiglu_q6g16_sm70, emit_moe_expert_gate_up_swiglu_q8g32_sm70,
    emit_moe_router_topk_softmax_sm70, emit_moe_shared_expert_gate_add_sm70,
    emit_ple_conv_dilated3_silu_add_f32_sm70, emit_ple_gate_f32_sm70,
    emit_rmsnorm_gated_sigmoid_d128_f32_sm70, emit_rmsnorm_per_stream_f32_sm70,
};
use dyalith_runtime::multi_volta::{AllReduceHub, SpinBarrier};
use dyalith_sampling::sampling::{build_target_distribution, sample_from_sparse_dist, Rng64};

use crate::qwen35_engine::{build_partial_rope_tables, gqa_kv_shard_spec, vocab_shard_range};

const AR_RING_SLOTS: usize = 8;
const MAX_OPS_PER_CHUNK: usize = 880;
const MAX_DWORDS_PER_CHUNK: usize = 13_500;
const PLE_CONV_HIST_FRAMES: usize = 9;

/// Discover GPU minor IDs for Qwen3.5-MoE / Qwen4Exp TP inference.
///
/// Defaults to ALL available Volta GPUs (`TP = 4` on a 4x V100 host) even when the model
/// fits on fewer cards, trimming only if `cfg.supports_tp(n)` requires fewer ranks.
pub fn discover_qwen35moe_gpus(
    requested: Option<&[usize]>,
    cfg: &Qwen35MoeArchConfig,
) -> Result<Vec<usize>, String> {
    if let Some(req) = requested {
        if !req.is_empty() {
            if req.len() > 4 {
                return Err(format!("requested TP={} exceeds supported TP=1..4", req.len()));
            }
            if !cfg.supports_tp(req.len()) {
                return Err(format!(
                    "model '{}' does not support requested TP={} (n_heads={}, n_kv={}, expert_ff={}, shared_ff={}, H_k={}, H_v={})",
                    cfg.model_name,
                    req.len(),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.expert_ffn_dim,
                    cfg.shared_expert_ffn_dim,
                    cfg.ssm_group_count,
                    cfg.ssm_time_step_rank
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
    if voltas.is_empty() {
        return Err("no supported Volta sm_70 GPU found for Qwen3.5-MoE engine".to_string());
    }
    if voltas.len() > 4 {
        voltas.truncate(4);
    }
    while voltas.len() > 1 && !cfg.supports_tp(voltas.len()) {
        voltas.pop();
    }
    Ok(voltas)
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
struct GpuExpertBank {
    kind: PackedQuantKind,
    qs_va: u64,
    aux_va: u64,
    aux2_va: u64,
    n_rows: u32,
    k_dim: u32,
    qs_stride: u32,
    aux_stride: u32,
    aux2_stride: u32,
}

#[derive(Clone, Copy)]
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

struct Qwen35MoeKernels {
    rmsnorm: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    gpu_ar_reduce_add: Option<UploadedKernel>,
    gpu_ar_sum: Option<UploadedKernel>,
    kv_append: UploadedKernel,
    gemv_f32: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_iq4g32: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    gemv_bf16: UploadedKernel,
    conv1d_silu: UploadedKernel,
    deltanet_step: UploadedKernel,
    rmsnorm_gated_silu: UploadedKernel,
    rmsnorm_gated_sigmoid: UploadedKernel,
    head_norm_rope_d256: UploadedKernel,
    attn_d256_gated: UploadedKernel,
    dense_head_norm_rope: UploadedKernel,
    dense_attn_decode: UploadedKernel,
    argmax_s1: UploadedKernel,
    argmax_s2: UploadedKernel,
    moe_router_topk: UploadedKernel,
    moe_gate_up_q8g32: UploadedKernel,
    moe_gate_up_q4g32: UploadedKernel,
    moe_gate_up_q5g32: UploadedKernel,
    moe_gate_up_q6g16: UploadedKernel,
    moe_gate_up_iq4g32: UploadedKernel,
    moe_gate_up_bf16: UploadedKernel,
    moe_down_q8g32: UploadedKernel,
    moe_down_q4g32: UploadedKernel,
    moe_down_q5g32: UploadedKernel,
    moe_down_q6g16: UploadedKernel,
    moe_down_iq4g32: UploadedKernel,
    moe_down_bf16: UploadedKernel,
    moe_shared_gate_add: UploadedKernel,
    rmsnorm_per_stream: UploadedKernel,
    hc_silu_scale: UploadedKernel,
    hc_mix_mean_sigmoid: UploadedKernel,
    hc_combine: UploadedKernel,
    ple_gate: UploadedKernel,
    ple_conv_silu_add: UploadedKernel,
}

#[derive(Clone, Copy)]
struct HcBlockGpu {
    norm: u64,
    w_down: GpuMatrix,
    w_inject: GpuMatrix,
    w_up: GpuMatrix,
}

#[derive(Clone, Copy)]
struct HcOutputGpu {
    norm: u64,
    w_down: GpuMatrix,
    w_up: GpuMatrix,
}

#[derive(Clone, Copy)]
struct PleLayerGpu {
    w_key: GpuMatrix,
    w_value: GpuMatrix,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv1d_w: u64,
    conv_hist: u64,
}

#[derive(Clone, Copy)]
struct MoeFfnGpu {
    router_f32_va: u64,
    gate_exps: GpuExpertBank,
    up_exps: GpuExpertBank,
    down_exps: GpuExpertBank,
    shared_gate: Option<GpuMatrix>,
    shared_up: Option<GpuMatrix>,
    shared_down: Option<GpuMatrix>,
    shared_gate_inp_va: Option<u64>,
}

#[derive(Clone, Copy)]
enum AttnBlockGpu {
    DeltaNet {
        w_qkv: GpuMatrix,
        w_gate: GpuMatrix,
        w_alpha: GpuMatrix,
        w_beta: GpuMatrix,
        ssm_conv1d_w: u64,
        ssm_dt_bias: u64,
        ssm_a: u64,
        ssm_norm: u64,
        w_ssm_out: GpuMatrix,
        conv_state: u64,
        ssm_state: u64,
    },
    FullGqa {
        w_q: GpuMatrix,
        w_k: GpuMatrix,
        w_v: GpuMatrix,
        attn_q_norm: u64,
        attn_k_norm: u64,
        w_o: GpuMatrix,
        k_cache: u64,
        v_cache: u64,
    },
}

#[derive(Clone, Copy)]
struct Qwen35MoeLayerGpu {
    ple: Option<PleLayerGpu>,
    attn_norm: u64,
    hc_attn: Option<HcBlockGpu>,
    attn: AttnBlockGpu,
    post_attn_norm: u64,
    hc_ffn: Option<HcBlockGpu>,
    moe: MoeFfnGpu,
}

type MatOff = (PackedQuantKind, usize, usize, usize, u32, u32);
type BankOff = (PackedQuantKind, usize, usize, usize, u32, u32, u32, u32, u32);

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
    fn push_mat(&mut self, m: &PackedMatrix) -> MatOff {
        let qs_off = self.push(&m.qs);
        let aux_off = if m.aux.is_empty() { 0 } else { self.push(&m.aux) };
        let aux2_off = if m.aux2.is_empty() { 0 } else { self.push(&m.aux2) };
        (m.kind, qs_off, aux_off, aux2_off, m.n_rows, m.k_dim)
    }
    fn push_bank(&mut self, b: &PackedExpertBank) -> BankOff {
        let qs_off = self.push(&b.qs);
        let aux_off = if b.aux.is_empty() { 0 } else { self.push(&b.aux) };
        let aux2_off = if b.aux2.is_empty() { 0 } else { self.push(&b.aux2) };
        (
            b.kind,
            qs_off,
            aux_off,
            aux2_off,
            b.n_rows,
            b.k_dim,
            b.qs_expert_stride,
            b.aux_expert_stride,
            b.aux2_expert_stride,
        )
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
    head_dim: u32,
) -> Result<Qwen35MoeKernels, String> {
    let mut raw: Vec<GeneratedKernel> = vec![
        emit_rmsnorm_f32_sm70(),                          // 0
        emit_swiglu_f32_sm70(),                           // 1
        emit_vec_add_f32_sm70(),                          // 2
        emit_kv_append_f32_sm70(),                        // 3
        emit_gemv_f32_f32_sm70(),                         // 4
        emit_gemv_q4g32_bf16_f32_sm70(),                  // 5
        emit_gemv_q5g32_bf16_f32_sm70(),                  // 6
        emit_gemv_q6g16_bf16_f32_sm70(),                  // 7
        emit_gemv_iq4g32_f32_sm70(),                      // 8
        emit_gemv_q8g32_f32_sm70(),                       // 9
        emit_gemv_bf16_f32_sm70(),                        // 10
        emit_conv1d_silu_k4_f32_sm70(),                   // 11
        emit_deltanet_step_d128_f32_sm70(),               // 12
        emit_rmsnorm_gated_d128_f32_sm70(),               // 13
        emit_rmsnorm_gated_sigmoid_d128_f32_sm70(),       // 14
        emit_qwen35_head_norm_rope_d256_sm70(),           // 15
        emit_attention_decode_d256_gated_f32_sm70(),      // 16
        emit_dense_gqa_head_norm_rope_sm70(head_dim),     // 17
        emit_dense_gqa_attention_decode_sm70(head_dim),   // 18
        emit_argmax_f32_stage1_sm70(),                    // 19
        emit_argmax_f32_stage2_sm70(),                    // 20
        emit_moe_router_topk_softmax_sm70(),              // 21
        emit_moe_expert_gate_up_swiglu_q8g32_sm70(),      // 22
        emit_moe_expert_gate_up_swiglu_q4g32_sm70(),      // 23
        emit_moe_expert_gate_up_swiglu_q5g32_sm70(),      // 24
        emit_moe_expert_gate_up_swiglu_q6g16_sm70(),      // 25
        emit_moe_expert_gate_up_swiglu_iq4g32_sm70(),     // 26
        emit_moe_expert_gate_up_swiglu_bf16_sm70(),       // 27
        emit_moe_expert_down_weighted_q8g32_sm70(),       // 28
        emit_moe_expert_down_weighted_q4g32_sm70(),       // 29
        emit_moe_expert_down_weighted_q5g32_sm70(),       // 30
        emit_moe_expert_down_weighted_q6g16_sm70(),       // 31
        emit_moe_expert_down_weighted_iq4g32_sm70(),      // 32
        emit_moe_expert_down_weighted_bf16_sm70(),        // 33
        emit_moe_shared_expert_gate_add_sm70(),           // 34
        emit_rmsnorm_per_stream_f32_sm70(),               // 35
        emit_hc_silu_scale_f32_sm70(),                    // 36
        emit_hc_mix_mean_sigmoid_f32_sm70(),              // 37
        emit_hc_combine_f32_sm70(),                       // 38
        emit_ple_gate_f32_sm70(),                         // 39
        emit_ple_conv_dilated3_silu_add_f32_sm70(),       // 40
    ];
    let has_ar = matches!(tp, 2 | 3 | 4);
    if has_ar {
        raw.push(emit_gpu_ar_f32_reduce_add_sm70(tp as u8)); // 41
        raw.push(emit_gpu_ar_f32_sum_sm70(tp as u8));        // 42
    }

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
    Ok(Qwen35MoeKernels {
        rmsnorm: mk(0),
        swiglu: mk(1),
        vec_add: mk(2),
        kv_append: mk(3),
        gemv_f32: mk(4),
        gemv_q4g32: mk(5),
        gemv_q5g32: mk(6),
        gemv_q6g16: mk(7),
        gemv_iq4g32: mk(8),
        gemv_q8g32: mk(9),
        gemv_bf16: mk(10),
        conv1d_silu: mk(11),
        deltanet_step: mk(12),
        rmsnorm_gated_silu: mk(13),
        rmsnorm_gated_sigmoid: mk(14),
        head_norm_rope_d256: mk(15),
        attn_d256_gated: mk(16),
        dense_head_norm_rope: mk(17),
        dense_attn_decode: mk(18),
        argmax_s1: mk(19),
        argmax_s2: mk(20),
        moe_router_topk: mk(21),
        moe_gate_up_q8g32: mk(22),
        moe_gate_up_q4g32: mk(23),
        moe_gate_up_q5g32: mk(24),
        moe_gate_up_q6g16: mk(25),
        moe_gate_up_iq4g32: mk(26),
        moe_gate_up_bf16: mk(27),
        moe_down_q8g32: mk(28),
        moe_down_q4g32: mk(29),
        moe_down_q5g32: mk(30),
        moe_down_q6g16: mk(31),
        moe_down_iq4g32: mk(32),
        moe_down_bf16: mk(33),
        moe_shared_gate_add: mk(34),
        rmsnorm_per_stream: mk(35),
        hc_silu_scale: mk(36),
        hc_mix_mean_sigmoid: mk(37),
        hc_combine: mk(38),
        ple_gate: mk(39),
        ple_conv_silu_add: mk(40),
        gpu_ar_reduce_add: if has_ar { Some(mk(41)) } else { None },
        gpu_ar_sum: if has_ar { Some(mk(42)) } else { None },
    })
}

struct MoeGpuArMesh {
    tp: usize,
    slot_bytes: usize,
    src_vas: [u64; 4],
    sig_vas: [u64; 4],
    seq: u32,
}

impl MoeGpuArMesh {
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
}

#[derive(Default)]
struct GpuArRendezvous {
    ar_handles: [Option<PeerSysmemHandle>; 4],
    sig_handles: [Option<PeerSysmemHandle>; 4],
    map_ok: [bool; 4],
}

/// Bit-exact host snapshot of all active DeltaNet recurrent states, `0..used_seq` GQA KV caches,
/// and `qwen4exp` PLE conv history + predecessor tokens across all `TP` ranks.
#[derive(Clone)]
pub struct Qwen35MoeStateSnapshot {
    pub used_seq: usize,
    pub per_rank: Vec<Vec<u8>>,
    /// Predecessor tokens (oldest-first) for `qwen4exp` PLE n-gram hashing.
    pub ple_prev_tokens: Vec<i32>,
}

impl Qwen35MoeStateSnapshot {
    pub fn byte_len(&self) -> usize {
        self.per_rank.iter().map(|b| b.len()).sum::<usize>() + self.ple_prev_tokens.len() * 4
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
        snapshot: Arc<Qwen35MoeStateSnapshot>,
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
    kv_plan: ResolvedKvPlan,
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
    argmax_out: Mutex<Vec<(u32, f32)>>,
    logits_out: Mutex<Vec<f32>>,
    snapshot_out: Mutex<Vec<Vec<u8>>>,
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
        params: [u8; 96],
        param_len: usize,
        wait_before: bool,
    },
    SysMembar,
    SemRelease { va: u64, val: u32 },
    SemAcquireGeq { va: u64, val: u32 },
    InvalidateL1,
    HostAllReduceAdd { n_elems: u32 },
    HostAllReduceSumToHc {
        n_elems: u32,
        va_hc_r: u64,
        va_hc_inj: u64,
        hc: u32,
        inv_hc: f32,
    },
}

struct RankWorker {
    rank: usize,
    tp: usize,
    dev: VoltaDevice,
    cfg: Qwen35MoeArchConfig,
    max_seq: usize,
    stg_id: usize,
    out_token_sys_id: usize,
    out_token_sys_va: u64,
    ar_out_sys_va: u64,
    ar_in_sys_va: u64,
    gpu_ar: Option<MoeGpuArMesh>,
    kernels: Qwen35MoeKernels,
    layers: Vec<Qwen35MoeLayerGpu>,
    va_output_norm: u64,
    hc_output: Option<HcOutputGpu>,
    w_output: GpuMatrix,
    // Sharded dimensions
    h_k_local: usize,
    h_v_local: usize,
    conv_channels_local: usize,
    n_heads_local: usize,
    n_kv_local: usize,
    gqa_ratio_local: usize,
    shared_ff_local: usize,
    v_start: usize,
    vocab_local: usize,
    // Scratch VRAM VAs
    va_x: u64,
    va_x_norm: u64,
    va_qkv: u64,
    va_conv_out: u64,
    va_z: u64,
    va_alpha: u64,
    va_beta: u64,
    va_attn_out: u64,
    va_o_gated: u64,
    va_k_tmp: u64,
    va_v_tmp: u64,
    va_k_normed: u64,
    // MoE scratch
    va_router_logits: u64,
    va_moe_ids: u64,
    va_moe_weights: u64,
    va_moe_act: u64,
    va_moe_routed: u64,
    va_shexp_gate: u64,
    va_shexp_up: u64,
    va_shexp_act: u64,
    va_shexp_out: u64,
    va_moe_out: u64,
    // Hyper-Connections & PLE scratch (`qwen4exp`)
    va_hc_r: u64,
    va_hc_xn: u64,
    va_hc_lo: u64,
    va_hc_inj: u64,
    va_hc_up: u64,
    va_ar_sum: u64,
    va_ple_emb: u64,
    va_ple_k_raw: u64,
    va_ple_k_norm: u64,
    va_ple_q_norm: u64,
    va_ple_v: u64,
    va_ple_gated: u64,
    va_ple_conv_in: u64,
    // LM head + RoPE
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_state_base: u64,
    state_slab_bytes: usize,
    embd_mmap: Option<MmapEmbdTable>,
    emb_scratch: Vec<f32>,
    hc_emb_scratch: Vec<f32>,
    ple_emb_scratch: Vec<f32>,
    ple_prev_tokens: Vec<i32>,
    logits_shard_bytes: Vec<u8>,
}

impl RankWorker {
    fn init(
        rank: usize,
        gpu_id: usize,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
        est_weights_per_gpu: u64,
        source: &Qwen35MoeModelSource,
        coord: &SharedCoord,
    ) -> Result<(Self, WorkerInitInfo), String> {
        let tp = coord.tp;
        let cfg = source.cfg.clone();
        let mut dev = VoltaDevice::open(Some(gpu_id))?;
        let arch = dev.arch();
        if arch != GpuArchKind::VoltaSm70 {
            return Err(format!(
                "Qwen35MoeEngine requires Volta sm_70 GPU, got {:?}",
                arch
            ));
        }
        let fallback_vram = dev.card.fb_mib.saturating_mul(1024 * 1024);
        let (total_vram, free_vram) = dev
            .query_vram_bytes()
            .unwrap_or((fallback_vram, fallback_vram));
        let full_attn_layers = (0..cfg.num_layers).filter(|&l| cfg.is_full_attn(l)).count();
        let (_, n_kv_local_preview, _) =
            gqa_kv_shard_spec(cfg.n_heads, cfg.n_kv_heads, rank, tp);
        let kv_plan = resolve_kv_cache_mode(
            kv_mode,
            total_vram,
            free_vram,
            est_weights_per_gpu,
            full_attn_layers,
            n_kv_local_preview,
            cfg.head_dim,
            max_seq,
        );
        if rank == 0 {
            if kv_plan.effective_mode != KvCacheMode::Fp32 {
                println!(
                    "  {} [note: qwen35moe uses FP32 VRAM backing until compressed MoE KV kernels land]",
                    kv_plan.format_log_line(total_vram)
                );
            } else {
                println!("  {}", kv_plan.format_log_line(total_vram));
            }
        }
        let embd_bytes: u64 = match &source.source {
            Qwen35MoeSource::Gguf { gguf } => gguf
                .tensors
                .get("token_embd.weight")
                .map(|t| t.nbytes as u64)
                .unwrap_or(0),
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                st.tensors
                    .get(&name)
                    .map(|t| t.nbytes as u64)
                    .unwrap_or(0)
            }
        };
        let embd_plan = resolve_embd_mmap_policy(
            embd_mmap_mode,
            total_vram,
            free_vram,
            est_weights_per_gpu.saturating_sub(embd_bytes),
            embd_bytes,
            kv_plan.kv_bytes_for_seq(max_seq),
        );
        let embd_mmap = if embd_plan.enabled {
            match &source.source {
                Qwen35MoeSource::Gguf { gguf } => {
                    MmapEmbdTable::from_gguf(gguf, "token_embd.weight").ok()
                }
                Qwen35MoeSource::SafeTensors { st, prefix } => {
                    let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                    MmapEmbdTable::from_safetensors(st, &name).ok()
                }
            }
        } else {
            None
        };
        if rank == 0 {
            println!("  {}", embd_plan.format_log_line());
        }
        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;
        let out_token_sys_id = dev.alloc_sysmem(4096)?;
        dev.buf_mut(out_token_sys_id).as_mut_slice()[..16].fill(0);
        let out_token_sys_va = dev.buf(out_token_sys_id).gpu_va;

        let ar_host_bytes = (cfg.hidden_dim * 4).max(4096);
        let ar_out_id = dev.alloc_sysmem(ar_host_bytes)?;
        let ar_in_id = dev.alloc_sysmem(ar_host_bytes)?;
        let ar_out_sys_va = dev.buf(ar_out_id).gpu_va;
        let ar_in_sys_va = dev.buf(ar_in_id).gpu_va;
        coord.hub.register_rank(
            rank,
            dev.buf(ar_out_id).cpu_ptr as *mut f32,
            dev.buf(ar_in_id).cpu_ptr as *mut f32,
        );

        // Setup Zero-Host P2P GPU-AR mesh for TP in 2..=4 (unless VOLTA_GPU_AR=0)
        let gpu_ar_pref = std::env::var("VOLTA_GPU_AR").unwrap_or_else(|_| "1".to_string());
        let want_gpu_ar = matches!(tp, 2 | 3 | 4)
            && !matches!(
                gpu_ar_pref.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            );
        let gpu_ar = if want_gpu_ar {
            let slot_bytes = (cfg.hidden_dim * 4 + 4095) & !4095;
            let ar_ring_id = dev.alloc_sysmem(AR_RING_SLOTS * slot_bytes)?;
            let sig_id = dev.alloc_sysmem(4096)?;
            dev.buf_mut(sig_id).as_mut_slice().fill(0);
            let my_ar_h = dev.peer_export_sysmem(ar_ring_id);
            let my_sig_h = dev.peer_export_sysmem(sig_id);
            {
                let mut rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                rdv.ar_handles[rank] = Some(my_ar_h);
                rdv.sig_handles[rank] = Some(my_sig_h);
                rdv.map_ok[rank] = true;
            }
            coord.bar1.wait();
            let (ar_hs, sig_hs) = {
                let rdv = coord.ar_rendezvous.lock().unwrap_or_else(|e| e.into_inner());
                (rdv.ar_handles, rdv.sig_handles)
            };
            let mut my_ok = true;
            for p in 0..tp {
                if p == rank {
                    continue;
                }
                if dev.map_peer_sysmem(ar_hs[p].unwrap()).is_err()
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
                let mut sig_vas = [0u64; 4];
                for r in 0..tp {
                    src_vas[r] = ar_hs[r].unwrap().gpu_va;
                    sig_vas[r] = sig_hs[r].unwrap().gpu_va;
                }
                Some(MoeGpuArMesh {
                    tp,
                    slot_bytes,
                    src_vas,
                    sig_vas,
                    seq: 0,
                })
            } else {
                None
            }
        } else {
            None
        };

        // 1. Upload audited Volta sm_70 kernels
        let kernels = upload_kernels_sm70(&mut dev, stg_id, tp, cfg.head_dim as u32)?;

        // 2. Compute sharded local dimensions (supports even and uneven 32-aligned TP!)
        let has_dn = cfg.has_deltanet();
        let (_, h_k_local, _, h_v_local) = if has_dn {
            split_deltanet_uneven(cfg.ssm_group_count, cfg.ssm_time_step_rank, rank, tp)
        } else {
            (0, 0, 0, 0)
        };
        let ssm_inner_local = h_v_local * cfg.ssm_state_size;
        let conv_channels_local = 2 * h_k_local * cfg.ssm_state_size + ssm_inner_local;
        let gqa_shard = split_gqa_uneven(cfg.n_heads, cfg.n_kv_heads, rank, tp);
        let n_heads_local = gqa_shard.q_count;
        let kv_head_start = gqa_shard.kv_start;
        let n_kv_local = gqa_shard.kv_count;
        let gqa_ratio_local = gqa_shard.gqa_ratio;
        let q_local = n_heads_local * cfg.head_dim;
        let q_proj_mult = if cfg.has_attn_gate { 2 } else { 1 };
        let q_proj_local = q_local * q_proj_mult;
        let kv_local = n_kv_local * cfg.head_dim;
        let (_, expert_ff_local) = split_ffn_uneven(cfg.expert_ffn_dim, rank, tp);
        let (sh_start, shared_ff_local) = if cfg.has_shared_expert {
            split_ffn_uneven(cfg.shared_expert_ffn_dim, rank, tp)
        } else {
            (0, 0)
        };
        let (v_start, v_end) = vocab_shard_range(cfg.vocab_size, rank, tp);
        let vocab_local = v_end - v_start;
        let hc_dim = if cfg.has_hyper_connections() {
            cfg.hc_dim()
        } else {
            cfg.hidden_dim
        };
        let hc_lr = cfg.hc_low_rank.max(1);
        let ple_emb_dim = cfg.ple.as_ref().map(|p| p.emb_dim()).unwrap_or(0);

        // 3. Allocate scratch activation + RoPE table VRAM slab
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes.max(256);
            off
        };
        let o_x = slot(cfg.hidden_dim * 4);
        let o_xn = slot(cfg.hidden_dim * 4);
        let o_qkv = slot(conv_channels_local.max(q_proj_local) * 4);
        let o_conv = slot(conv_channels_local.max(1) * 4);
        let o_z = slot(ssm_inner_local.max(1) * 4);
        let o_alpha = slot(h_v_local.max(1) * 4);
        let o_beta = slot(h_v_local.max(1) * 4);
        let attn_buf_elems = q_local.max(ssm_inner_local).max(cfg.hidden_dim);
        let o_attn = slot(attn_buf_elems * 4);
        let o_og = slot(attn_buf_elems * 4);
        let o_kt = slot(kv_local * 4);
        let o_vt = slot(kv_local * 4);
        let o_kn = slot(kv_local * 4);

        let o_router_logits = slot(cfg.num_experts * 4);
        let o_moe_ids = slot(cfg.top_k * 4);
        let o_moe_weights = slot(cfg.top_k * 4);
        let o_moe_act = slot(cfg.top_k * expert_ff_local * 4);
        let o_moe_routed = slot(cfg.hidden_dim * 4);
        let o_sh_gate = slot(shared_ff_local.max(1) * 4);
        let o_sh_up = slot(shared_ff_local.max(1) * 4);
        let o_sh_act = slot(shared_ff_local.max(1) * 4);
        let o_sh_out = slot(cfg.hidden_dim * 4);
        let o_moe_out = slot(cfg.hidden_dim * 4);

        let o_hc_r = slot(hc_dim * 4);
        let o_hc_xn = slot(hc_dim * 4);
        let o_hc_lo = slot(hc_lr * 4);
        let o_hc_inj = slot(cfg.hc_count.max(1) * 4);
        let o_hc_up = slot(hc_dim * 4);
        let o_ar_sum = slot(cfg.hidden_dim * 4);

        let o_ple_emb = slot(ple_emb_dim.max(1) * 4);
        let o_ple_kr = slot(hc_dim * 4);
        let o_ple_kn = slot(hc_dim * 4);
        let o_ple_qn = slot(hc_dim * 4);
        let o_ple_v = slot(cfg.hidden_dim * 4);
        let o_ple_g = slot(hc_dim * 4);
        let o_ple_ci = slot(hc_dim * 4);

        let o_logits = slot(vocab_local * 4);
        let o_av = slot(256 * 4);
        let o_ai = slot(256 * 4);
        let rope_bytes = max_seq * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_id = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_id).gpu_va;

        let (cos_tbl, sin_tbl) = build_partial_rope_tables(max_seq, cfg.rope_dim, cfg.rope_freq_base);
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(&mut dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(&mut dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // 4. Allocate zeroed recurrent + KV + PLE conv history state slab
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes.max(256);
            off
        };
        let conv_state_bytes = if has_dn {
            (cfg.ssm_conv_kernel - 1) * conv_channels_local * 4
        } else {
            0
        };
        let ssm_state_bytes = if has_dn {
            h_v_local * cfg.ssm_state_size * cfg.ssm_state_size * 4
        } else {
            0
        };
        let kv_one_bytes = max_seq * kv_local * 4;
        let ple_hist_bytes = PLE_CONV_HIST_FRAMES * hc_dim * 4;

        let mut layer_state_offs = Vec::with_capacity(cfg.num_layers);
        let mut ple_hist_offs: Vec<Option<usize>> = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let has_ple_here = cfg
                .ple
                .as_ref()
                .map(|p| p.layers.contains(&l))
                .unwrap_or(false);
            ple_hist_offs.push(if has_ple_here {
                Some(st_slot(ple_hist_bytes))
            } else {
                None
            });
            if cfg.is_full_attn(l) {
                layer_state_offs.push((st_slot(kv_one_bytes), st_slot(kv_one_bytes)));
            } else {
                layer_state_offs.push((st_slot(conv_state_bytes), st_slot(ssm_state_bytes)));
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_id = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_id).gpu_va;
        zero_vram_chunked(&mut dev, stg_id, va_state_base, state_slab_bytes)?;

        // 5. Pack & upload all layers sharded for THIS rank (parallel CPU threads)
        struct PackedHcOff {
            norm: usize,
            w_down: MatOff,
            w_inject: MatOff,
            w_up: MatOff,
        }
        struct PackedPleOff {
            w_key: MatOff,
            w_value: MatOff,
            norm_key: usize,
            norm_query: usize,
            norm_conv: usize,
            conv1d_w: usize,
        }
        enum PackedAttnOff {
            Delta {
                w_qkv: MatOff,
                w_gate: MatOff,
                w_alpha: MatOff,
                w_beta: MatOff,
                ssm_conv1d_w: usize,
                ssm_dt_bias: usize,
                ssm_a: usize,
                ssm_norm: usize,
                w_ssm_out: MatOff,
            },
            Full {
                w_q: MatOff,
                w_k: MatOff,
                w_v: MatOff,
                attn_q_norm: usize,
                attn_k_norm: usize,
                w_o: MatOff,
            },
        }
        struct PackedLayer {
            slab: Vec<u8>,
            ple: Option<PackedPleOff>,
            attn_norm: usize,
            hc_attn: Option<PackedHcOff>,
            attn: PackedAttnOff,
            post_attn_norm: usize,
            hc_ffn: Option<PackedHcOff>,
            router_f32: usize,
            gate_exps: BankOff,
            up_exps: BankOff,
            down_exps: BankOff,
            shared_gate: Option<MatOff>,
            shared_up: Option<MatOff>,
            shared_down: Option<MatOff>,
            shared_gate_inp: Option<usize>,
        }

        let ssm_out_cols = if has_dn {
            source.deltanet_ssm_out_col_ranges(rank, tp)
        } else {
            Vec::new()
        };
        let q_row_start = gqa_shard.q_start * cfg.head_dim * q_proj_mult;
        let q_row_end = q_row_start + q_proj_local;
        let kv_row_start = kv_head_start * cfg.head_dim;
        let kv_row_end = kv_row_start + kv_local;
        let wo_col_start = gqa_shard.q_start * cfg.head_dim;
        let wo_col_end = wo_col_start + q_local;
        let sh_end = sh_start + shared_ff_local;

        let total_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let n_threads = (total_cpus / tp.max(1)).clamp(2, 8);
        let allow_iq4 = true;

        let packed_layers: Vec<Result<PackedLayer, String>> = std::thread::scope(|s| {
            let chunk = (cfg.num_layers + n_threads - 1) / n_threads;
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let l0 = t * chunk;
                let l1 = (l0 + chunk).min(cfg.num_layers);
                if l0 >= l1 {
                    continue;
                }
                let ssm_out_cols = &ssm_out_cols;
                let cfg_ref = &cfg;
                hs.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(l1 - l0);
                    for l in l0..l1 {
                        let gp = |suf: &str| format!("blk.{l}.{suf}");
                        let sp = |suf: &str| format!("layers.{l}.{suf}");
                        let res = (|| -> Result<PackedLayer, String> {
                            let mut sb = SlabBuilder::new();

                            let ple = if cfg_ref
                                .ple
                                .as_ref()
                                .map(|p| p.layers.contains(&l))
                                .unwrap_or(false)
                            {
                                let w_key = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ple_key.weight"),
                                    None,
                                    "",
                                    0,
                                    hc_dim,
                                    allow_iq4,
                                )?);
                                let w_value = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("ple_value.weight"),
                                    None,
                                    "",
                                    0,
                                    cfg_ref.hidden_dim,
                                    allow_iq4,
                                )?);
                                let norm_key = sb.push_f32(&source.read_norm_f32(
                                    &gp("ple_norm_key.weight"),
                                    "",
                                    true,
                                )?);
                                let norm_query = sb.push_f32(&source.read_norm_f32(
                                    &gp("ple_norm_query.weight"),
                                    "",
                                    true,
                                )?);
                                let norm_conv = sb.push_f32(&source.read_norm_f32(
                                    &gp("ple_norm_conv.weight"),
                                    "",
                                    true,
                                )?);
                                let conv1d_w = sb.push_f32(&source.read_norm_f32(
                                    &gp("ple_conv1d.weight"),
                                    "",
                                    true,
                                )?);
                                Some(PackedPleOff {
                                    w_key,
                                    w_value,
                                    norm_key,
                                    norm_query,
                                    norm_conv,
                                    conv1d_w,
                                })
                            } else {
                                None
                            };

                            let (attn_norm, hc_attn) = if cfg_ref.has_hyper_connections() {
                                let norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("hc_attn_norm.weight"),
                                    "",
                                    true,
                                )?);
                                let (wd, wi) =
                                    source.pack_hc_down_and_inject(l, "attn", allow_iq4)?;
                                let w_down = sb.push_mat(&wd);
                                let w_inject = sb.push_mat(&wi);
                                let w_up = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("hc_attn_up.weight"),
                                    None,
                                    "",
                                    0,
                                    hc_dim,
                                    allow_iq4,
                                )?);
                                (
                                    0,
                                    Some(PackedHcOff {
                                        norm,
                                        w_down,
                                        w_inject,
                                        w_up,
                                    }),
                                )
                            } else {
                                let an = sb.push_f32(&source.read_norm_f32(
                                    &gp("attn_norm.weight"),
                                    &sp("input_layernorm.weight"),
                                    false,
                                )?);
                                (an, None)
                            };

                            let attn = if cfg_ref.is_full_attn(l) {
                                let w_q = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("attn_q.weight"),
                                    None,
                                    &sp("self_attn.q_proj.weight"),
                                    q_row_start,
                                    q_row_end,
                                    allow_iq4,
                                )?);
                                let w_k = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("attn_k.weight"),
                                    None,
                                    &sp("self_attn.k_proj.weight"),
                                    kv_row_start,
                                    kv_row_end,
                                    allow_iq4,
                                )?);
                                let w_v = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("attn_v.weight"),
                                    None,
                                    &sp("self_attn.v_proj.weight"),
                                    kv_row_start,
                                    kv_row_end,
                                    allow_iq4,
                                )?);
                                let (attn_q_norm, attn_k_norm) = if cfg_ref.has_qk_norm {
                                    let qn = sb.push_f32(&source.read_norm_f32(
                                        &gp("attn_q_norm.weight"),
                                        &sp("self_attn.q_norm.weight"),
                                        false,
                                    )?);
                                    let kn = sb.push_f32(&source.read_norm_f32(
                                        &gp("attn_k_norm.weight"),
                                        &sp("self_attn.k_norm.weight"),
                                        false,
                                    )?);
                                    (qn, kn)
                                } else {
                                    (0, 0)
                                };
                                let w_o = sb.push_mat(&source.pack_matrix_cols(
                                    &gp("attn_output.weight"),
                                    &sp("self_attn.o_proj.weight"),
                                    wo_col_start,
                                    wo_col_end,
                                    allow_iq4,
                                )?);
                                PackedAttnOff::Full {
                                    w_q,
                                    w_k,
                                    w_v,
                                    attn_q_norm,
                                    attn_k_norm,
                                    w_o,
                                }
                            } else {
                                let (wqkv_m, wgate_m) =
                                    source.pack_deltanet_qkv_and_gate(l, rank, tp, allow_iq4)?;
                                let (wa_m, wb_m) =
                                    source.pack_deltanet_alpha_and_beta(l, rank, tp, allow_iq4)?;
                                let w_qkv = sb.push_mat(&wqkv_m);
                                let w_gate = sb.push_mat(&wgate_m);
                                let w_alpha = sb.push_mat(&wa_m);
                                let w_beta = sb.push_mat(&wb_m);
                                let ssm_conv1d_w =
                                    sb.push_f32(&source.read_deltanet_conv1d_shard(l, rank, tp)?);
                                let ssm_dt_bias =
                                    sb.push_f32(&source.read_deltanet_dt_bias_shard(l, rank, tp)?);
                                let ssm_a =
                                    sb.push_f32(&source.read_deltanet_ssm_a_shard(l, rank, tp)?);
                                let ssm_norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("ssm_norm.weight"),
                                    &sp("linear_attn.norm.weight"),
                                    true,
                                )?);
                                let w_ssm_out = sb.push_mat(&source.pack_matrix_col_ranges(
                                    &gp("ssm_out.weight"),
                                    &sp("linear_attn.out_proj.weight"),
                                    ssm_out_cols,
                                    allow_iq4,
                                )?);
                                PackedAttnOff::Delta {
                                    w_qkv,
                                    w_gate,
                                    w_alpha,
                                    w_beta,
                                    ssm_conv1d_w,
                                    ssm_dt_bias,
                                    ssm_a,
                                    ssm_norm,
                                    w_ssm_out,
                                }
                            };

                            let (post_attn_norm, hc_ffn) = if cfg_ref.has_hyper_connections() {
                                let norm = sb.push_f32(&source.read_norm_f32(
                                    &gp("hc_ffn_norm.weight"),
                                    "",
                                    true,
                                )?);
                                let (wd, wi) =
                                    source.pack_hc_down_and_inject(l, "ffn", allow_iq4)?;
                                let w_down = sb.push_mat(&wd);
                                let w_inject = sb.push_mat(&wi);
                                let w_up = sb.push_mat(&source.pack_matrix_rows(
                                    &gp("hc_ffn_up.weight"),
                                    None,
                                    "",
                                    0,
                                    hc_dim,
                                    allow_iq4,
                                )?);
                                (
                                    0,
                                    Some(PackedHcOff {
                                        norm,
                                        w_down,
                                        w_inject,
                                        w_up,
                                    }),
                                )
                            } else {
                                let pan = sb.push_f32(&source.read_norm_f32(
                                    &gp("post_attention_norm.weight"),
                                    &sp("post_attention_layernorm.weight"),
                                    false,
                                )?);
                                (pan, None)
                            };

                            let router_f32 = sb.push_f32(&source.read_router_weights_f32(l)?);
                            let gate_exps = sb.push_bank(&source.pack_expert_bank(
                                l, "gate", rank, tp, allow_iq4,
                            )?);
                            let up_exps = sb.push_bank(&source.pack_expert_bank(
                                l, "up", rank, tp, allow_iq4,
                            )?);
                            let down_exps = sb.push_bank(&source.pack_expert_bank(
                                l, "down", rank, tp, allow_iq4,
                            )?);

                            let (shared_gate, shared_up, shared_down, shared_gate_inp) =
                                if cfg_ref.has_shared_expert {
                                    let sg = sb.push_mat(&source.pack_matrix_rows(
                                        &gp("ffn_gate_shexp.weight"),
                                        None,
                                        &sp("mlp.shared_expert.gate_proj.weight"),
                                        sh_start,
                                        sh_end,
                                        allow_iq4,
                                    )?);
                                    let su = sb.push_mat(&source.pack_matrix_rows(
                                        &gp("ffn_up_shexp.weight"),
                                        None,
                                        &sp("mlp.shared_expert.up_proj.weight"),
                                        sh_start,
                                        sh_end,
                                        allow_iq4,
                                    )?);
                                    let sd = sb.push_mat(&source.pack_matrix_cols(
                                        &gp("ffn_down_shexp.weight"),
                                        &sp("mlp.shared_expert.down_proj.weight"),
                                        sh_start,
                                        sh_end,
                                        allow_iq4,
                                    )?);
                                    let sgi = if cfg_ref.has_shared_expert_gate {
                                        Some(sb.push_f32(&source.read_shared_expert_gate_f32(l)?))
                                    } else {
                                        None
                                    };
                                    (Some(sg), Some(su), Some(sd), sgi)
                                } else {
                                    (None, None, None, None)
                                };

                            Ok(PackedLayer {
                                slab: sb.finish(),
                                ple,
                                attn_norm,
                                hc_attn,
                                attn,
                                post_attn_norm,
                                hc_ffn,
                                router_f32,
                                gate_exps,
                                up_exps,
                                down_exps,
                                shared_gate,
                                shared_up,
                                shared_down,
                                shared_gate_inp,
                            })
                        })();
                        out.push(res);
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(cfg.num_layers);
            for h in hs {
                all.extend(h.join().map_err(|_| "MoE layer pack thread panicked").unwrap());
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
        let to_bank = |base: u64, b: BankOff| GpuExpertBank {
            kind: b.0,
            qs_va: base + b.1 as u64,
            aux_va: if b.2 == 0 { 0 } else { base + b.2 as u64 },
            aux2_va: if b.3 == 0 { 0 } else { base + b.3 as u64 },
            n_rows: b.4,
            k_dim: b.5,
            qs_stride: b.6,
            aux_stride: b.7,
            aux2_stride: b.8,
        };

        let mut weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for (l, pl_res) in packed_layers.into_iter().enumerate() {
            let pl = pl_res?;
            let id = dev.alloc_vram(pl.slab.len())?;
            let base = dev.buf(id).gpu_va;
            upload_chunked(&mut dev, stg_id, base, &pl.slab)?;
            weight_bytes += pl.slab.len();

            let (st0, st1) = layer_state_offs[l];
            let ple = pl.ple.map(|p| PleLayerGpu {
                w_key: to_mat(base, p.w_key),
                w_value: to_mat(base, p.w_value),
                norm_key: base + p.norm_key as u64,
                norm_query: base + p.norm_query as u64,
                norm_conv: base + p.norm_conv as u64,
                conv1d_w: base + p.conv1d_w as u64,
                conv_hist: va_state_base + ple_hist_offs[l].unwrap() as u64,
            });
            let hc_attn = pl.hc_attn.map(|h| HcBlockGpu {
                norm: base + h.norm as u64,
                w_down: to_mat(base, h.w_down),
                w_inject: to_mat(base, h.w_inject),
                w_up: to_mat(base, h.w_up),
            });
            let hc_ffn = pl.hc_ffn.map(|h| HcBlockGpu {
                norm: base + h.norm as u64,
                w_down: to_mat(base, h.w_down),
                w_inject: to_mat(base, h.w_inject),
                w_up: to_mat(base, h.w_up),
            });
            let attn = match pl.attn {
                PackedAttnOff::Delta {
                    w_qkv,
                    w_gate,
                    w_alpha,
                    w_beta,
                    ssm_conv1d_w,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    w_ssm_out,
                } => AttnBlockGpu::DeltaNet {
                    w_qkv: to_mat(base, w_qkv),
                    w_gate: to_mat(base, w_gate),
                    w_alpha: to_mat(base, w_alpha),
                    w_beta: to_mat(base, w_beta),
                    ssm_conv1d_w: base + ssm_conv1d_w as u64,
                    ssm_dt_bias: base + ssm_dt_bias as u64,
                    ssm_a: base + ssm_a as u64,
                    ssm_norm: base + ssm_norm as u64,
                    w_ssm_out: to_mat(base, w_ssm_out),
                    conv_state: va_state_base + st0 as u64,
                    ssm_state: va_state_base + st1 as u64,
                },
                PackedAttnOff::Full {
                    w_q,
                    w_k,
                    w_v,
                    attn_q_norm,
                    attn_k_norm,
                    w_o,
                } => AttnBlockGpu::FullGqa {
                    w_q: to_mat(base, w_q),
                    w_k: to_mat(base, w_k),
                    w_v: to_mat(base, w_v),
                    attn_q_norm: if attn_q_norm == 0 { 0 } else { base + attn_q_norm as u64 },
                    attn_k_norm: if attn_k_norm == 0 { 0 } else { base + attn_k_norm as u64 },
                    w_o: to_mat(base, w_o),
                    k_cache: va_state_base + st0 as u64,
                    v_cache: va_state_base + st1 as u64,
                },
            };
            let moe = MoeFfnGpu {
                router_f32_va: base + pl.router_f32 as u64,
                gate_exps: to_bank(base, pl.gate_exps),
                up_exps: to_bank(base, pl.up_exps),
                down_exps: to_bank(base, pl.down_exps),
                shared_gate: pl.shared_gate.map(|m| to_mat(base, m)),
                shared_up: pl.shared_up.map(|m| to_mat(base, m)),
                shared_down: pl.shared_down.map(|m| to_mat(base, m)),
                shared_gate_inp_va: pl.shared_gate_inp.map(|o| base + o as u64),
            };
            layers.push(Qwen35MoeLayerGpu {
                ple,
                attn_norm: if pl.attn_norm == 0 { 0 } else { base + pl.attn_norm as u64 },
                hc_attn,
                attn,
                post_attn_norm: if pl.post_attn_norm == 0 { 0 } else { base + pl.post_attn_norm as u64 },
                hc_ffn,
                moe,
            });
        }

        // 6. Pack & upload final output norm (or Hyper-Connections output readout) + vocab-parallel LM head
        let out_mat = source.pack_lm_head_shard(v_start, v_end, allow_iq4, n_threads)?;
        let mut head_sb = SlabBuilder::new();
        let (va_output_norm_off, hc_out_off) = if cfg.has_hyper_connections() {
            let norm = head_sb.push_f32(&source.read_norm_f32("output_hc_norm.weight", "", true)?);
            let w_down = head_sb.push_mat(&source.pack_matrix_rows(
                "output_hc_down.weight",
                None,
                "",
                0,
                cfg.hc_low_rank,
                allow_iq4,
            )?);
            let w_up = head_sb.push_mat(&source.pack_matrix_rows(
                "output_hc_up.weight",
                None,
                "",
                0,
                hc_dim,
                allow_iq4,
            )?);
            (0usize, Some((norm, w_down, w_up)))
        } else {
            let on = head_sb.push_f32(&source.read_norm_f32("output_norm.weight", "norm.weight", false)?);
            (on, None)
        };
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(&mut dev, stg_id, head_base, &head_slab)?;
        weight_bytes += head_slab.len();

        let va_output_norm = if va_output_norm_off == 0 {
            0
        } else {
            head_base + va_output_norm_off as u64
        };
        let hc_output = hc_out_off.map(|(n, wd, wu)| HcOutputGpu {
            norm: head_base + n as u64,
            w_down: to_mat(head_base, wd),
            w_up: to_mat(head_base, wu),
        });
        let w_output = to_mat(head_base, ow_t);

        let ple_prev_len = cfg
            .ple
            .as_ref()
            .map(|p| p.ngram_size.saturating_sub(1))
            .unwrap_or(0);
        let gpu_ar_enabled = gpu_ar.is_some();

        let mut worker = Self {
            rank,
            tp,
            dev,
            cfg: cfg.clone(),
            max_seq,
            stg_id,
            out_token_sys_id,
            out_token_sys_va,
            ar_out_sys_va,
            ar_in_sys_va,
            gpu_ar,
            kernels,
            layers,
            va_output_norm,
            hc_output,
            w_output,
            h_k_local,
            h_v_local,
            conv_channels_local,
            n_heads_local,
            n_kv_local,
            gqa_ratio_local,
            shared_ff_local,
            v_start,
            vocab_local,
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_qkv: sb_va + o_qkv as u64,
            va_conv_out: sb_va + o_conv as u64,
            va_z: sb_va + o_z as u64,
            va_alpha: sb_va + o_alpha as u64,
            va_beta: sb_va + o_beta as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_o_gated: sb_va + o_og as u64,
            va_k_tmp: sb_va + o_kt as u64,
            va_v_tmp: sb_va + o_vt as u64,
            va_k_normed: sb_va + o_kn as u64,
            va_router_logits: sb_va + o_router_logits as u64,
            va_moe_ids: sb_va + o_moe_ids as u64,
            va_moe_weights: sb_va + o_moe_weights as u64,
            va_moe_act: sb_va + o_moe_act as u64,
            va_moe_routed: sb_va + o_moe_routed as u64,
            va_shexp_gate: sb_va + o_sh_gate as u64,
            va_shexp_up: sb_va + o_sh_up as u64,
            va_shexp_act: sb_va + o_sh_act as u64,
            va_shexp_out: sb_va + o_sh_out as u64,
            va_moe_out: sb_va + o_moe_out as u64,
            va_hc_r: sb_va + o_hc_r as u64,
            va_hc_xn: sb_va + o_hc_xn as u64,
            va_hc_lo: sb_va + o_hc_lo as u64,
            va_hc_inj: sb_va + o_hc_inj as u64,
            va_hc_up: sb_va + o_hc_up as u64,
            va_ar_sum: sb_va + o_ar_sum as u64,
            va_ple_emb: sb_va + o_ple_emb as u64,
            va_ple_k_raw: sb_va + o_ple_kr as u64,
            va_ple_k_norm: sb_va + o_ple_kn as u64,
            va_ple_q_norm: sb_va + o_ple_qn as u64,
            va_ple_v: sb_va + o_ple_v as u64,
            va_ple_gated: sb_va + o_ple_g as u64,
            va_ple_conv_in: sb_va + o_ple_ci as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_state_base,
            state_slab_bytes,
            embd_mmap,
            emb_scratch: vec![0.0f32; cfg.hidden_dim],
            hc_emb_scratch: vec![0.0f32; hc_dim],
            ple_emb_scratch: vec![0.0f32; ple_emb_dim],
            ple_prev_tokens: vec![-1i32; ple_prev_len],
            logits_shard_bytes: Vec::new(),
        };

        let ops_per_decode_token = worker.count_ops_per_decode_token();
        let info = WorkerInitInfo {
            arch,
            gpu_ar_enabled,
            weight_bytes,
            state_bytes: state_slab_bytes,
            ops_per_decode_token,
            kv_plan,
        };
        Ok((worker, info))
    }

    fn reset_state(&mut self) -> Result<(), String> {
        self.ple_prev_tokens.fill(-1);
        zero_vram_chunked(&mut self.dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    fn save_state_snapshot(&mut self, used_seq: usize, coord: &SharedCoord) -> Result<(), String> {
        if used_seq > self.max_seq {
            return Err(format!(
                "save_state_snapshot: used_seq={used_seq} > max_seq={}",
                self.max_seq
            ));
        }
        let conv_bytes = if self.cfg.has_deltanet() {
            (self.cfg.ssm_conv_kernel - 1) * self.conv_channels_local * 4
        } else {
            0
        };
        let ssm_bytes = if self.cfg.has_deltanet() {
            self.h_v_local * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4
        } else {
            0
        };
        let kv_used_bytes = used_seq * self.n_kv_local * self.cfg.head_dim * 4;
        let ple_hist_bytes = PLE_CONV_HIST_FRAMES * self.cfg.hc_dim().max(self.cfg.hidden_dim) * 4;

        let mut total = 0usize;
        for layer in &self.layers {
            if layer.ple.is_some() {
                total += ple_hist_bytes;
            }
            match layer.attn {
                AttnBlockGpu::DeltaNet { .. } => total += conv_bytes + ssm_bytes,
                AttnBlockGpu::FullGqa { .. } => total += 2 * kv_used_bytes,
            }
        }
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        for layer in &self.layers {
            if let Some(ple) = layer.ple {
                download_chunked(
                    &mut self.dev,
                    self.stg_id,
                    ple.conv_hist,
                    &mut buf[off..off + ple_hist_bytes],
                )?;
                off += ple_hist_bytes;
            }
            match layer.attn {
                AttnBlockGpu::DeltaNet {
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    download_chunked(
                        &mut self.dev,
                        self.stg_id,
                        conv_state,
                        &mut buf[off..off + conv_bytes],
                    )?;
                    off += conv_bytes;
                    download_chunked(
                        &mut self.dev,
                        self.stg_id,
                        ssm_state,
                        &mut buf[off..off + ssm_bytes],
                    )?;
                    off += ssm_bytes;
                }
                AttnBlockGpu::FullGqa {
                    k_cache, v_cache, ..
                } => {
                    if kv_used_bytes > 0 {
                        download_chunked(
                            &mut self.dev,
                            self.stg_id,
                            k_cache,
                            &mut buf[off..off + kv_used_bytes],
                        )?;
                        off += kv_used_bytes;
                        download_chunked(
                            &mut self.dev,
                            self.stg_id,
                            v_cache,
                            &mut buf[off..off + kv_used_bytes],
                        )?;
                        off += kv_used_bytes;
                    }
                }
            }
        }
        let mut out = coord.snapshot_out.lock().unwrap_or_else(|e| e.into_inner());
        out[self.rank] = buf;
        Ok(())
    }

    fn restore_state_snapshot(&mut self, snapshot: &Qwen35MoeStateSnapshot) -> Result<(), String> {
        let used_seq = snapshot.used_seq;
        if used_seq > self.max_seq {
            return Err(format!(
                "restore_state_snapshot: used_seq={used_seq} > max_seq={}",
                self.max_seq
            ));
        }
        let src = snapshot
            .per_rank
            .get(self.rank)
            .ok_or_else(|| format!("missing snapshot payload for rank {}", self.rank))?;
        let conv_bytes = if self.cfg.has_deltanet() {
            (self.cfg.ssm_conv_kernel - 1) * self.conv_channels_local * 4
        } else {
            0
        };
        let ssm_bytes = if self.cfg.has_deltanet() {
            self.h_v_local * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4
        } else {
            0
        };
        let kv_used_bytes = used_seq * self.n_kv_local * self.cfg.head_dim * 4;
        let ple_hist_bytes = PLE_CONV_HIST_FRAMES * self.cfg.hc_dim().max(self.cfg.hidden_dim) * 4;

        let mut off = 0usize;
        for layer in &self.layers {
            if let Some(ple) = layer.ple {
                if off + ple_hist_bytes > src.len() {
                    return Err("truncated PLE conv history snapshot".to_string());
                }
                upload_chunked(
                    &mut self.dev,
                    self.stg_id,
                    ple.conv_hist,
                    &src[off..off + ple_hist_bytes],
                )?;
                off += ple_hist_bytes;
            }
            match layer.attn {
                AttnBlockGpu::DeltaNet {
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    if off + conv_bytes + ssm_bytes > src.len() {
                        return Err("truncated DeltaNet state snapshot".to_string());
                    }
                    upload_chunked(
                        &mut self.dev,
                        self.stg_id,
                        conv_state,
                        &src[off..off + conv_bytes],
                    )?;
                    off += conv_bytes;
                    upload_chunked(
                        &mut self.dev,
                        self.stg_id,
                        ssm_state,
                        &src[off..off + ssm_bytes],
                    )?;
                    off += ssm_bytes;
                }
                AttnBlockGpu::FullGqa {
                    k_cache, v_cache, ..
                } => {
                    if kv_used_bytes > 0 {
                        if off + 2 * kv_used_bytes > src.len() {
                            return Err("truncated GQA KV snapshot".to_string());
                        }
                        upload_chunked(
                            &mut self.dev,
                            self.stg_id,
                            k_cache,
                            &src[off..off + kv_used_bytes],
                        )?;
                        off += kv_used_bytes;
                        upload_chunked(
                            &mut self.dev,
                            self.stg_id,
                            v_cache,
                            &src[off..off + kv_used_bytes],
                        )?;
                        off += kv_used_bytes;
                    }
                }
            }
        }
        if self.ple_prev_tokens.len() == snapshot.ple_prev_tokens.len() {
            self.ple_prev_tokens
                .copy_from_slice(&snapshot.ple_prev_tokens);
        }
        Ok(())
    }

    fn count_ops_per_decode_token(&mut self) -> usize {
        let saved_seq = self.gpu_ar.as_ref().map(|g| g.seq).unwrap_or(0);
        let plan = self.build_token_steps(0, true, false);
        if let Some(ref mut g) = self.gpu_ar {
            g.seq = saved_seq;
        }
        plan.iter().filter(|s| matches!(s, StepItem::Op { .. })).count()
    }

    fn push_rmsnorm(
        plan: &mut Vec<StepItem>,
        k: UploadedKernel,
        p_x: u64,
        p_w: u64,
        p_y: u64,
        h: u32,
        eps: f32,
        grid_x: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_w.to_le_bytes());
        p[16..24].copy_from_slice(&p_y.to_le_bytes());
        p[24..28].copy_from_slice(&h.to_le_bytes());
        p[28..32].copy_from_slice(&eps.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: k,
            grid: (grid_x, 1, 1),
            params: p,
            param_len: 32,
            wait_before: wait,
        });
    }

    fn push_gemv(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35MoeKernels,
        m: GpuMatrix,
        p_x: u64,
        p_y: u64,
        wait: bool,
    ) {
        let mut p = [0u8; 96];
        let grid = ((m.n_rows + 7) / 8, 1, 1);
        match m.kind {
            PackedQuantKind::Q6G16Bf16 => {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&p_x.to_le_bytes());
                p[32..40].copy_from_slice(&p_y.to_le_bytes());
                p[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.gemv_q6g16,
                    grid,
                    params: p,
                    param_len: 48,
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
            | PackedQuantKind::Iq4G32F32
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
                    PackedQuantKind::Iq4G32F32 => ks.gemv_iq4g32,
                    PackedQuantKind::Q8G32F32 => ks.gemv_q8g32,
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
            other => panic!("unsupported PackedQuantKind {other:?} in qwen35moe_engine gemv"),
        }
    }

    fn push_moe_gate_up_swiglu(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35MoeKernels,
        gate: GpuExpertBank,
        up: GpuExpertBank,
        p_x: u64,
        p_ids: u64,
        p_act: u64,
        top_k: u16,
        wait: bool,
    ) {
        let mut p = [0u8; 96];
        let grid = ((gate.n_rows + 7) / 8, top_k, 1);
        match gate.kind {
            PackedQuantKind::Q6G16Bf16 => {
                p[0x00..0x08].copy_from_slice(&gate.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&gate.aux_va.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&gate.aux2_va.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&up.qs_va.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&up.aux_va.to_le_bytes());
                p[0x28..0x30].copy_from_slice(&up.aux2_va.to_le_bytes());
                p[0x30..0x38].copy_from_slice(&p_x.to_le_bytes());
                p[0x38..0x40].copy_from_slice(&p_ids.to_le_bytes());
                p[0x40..0x48].copy_from_slice(&p_act.to_le_bytes());
                p[0x48..0x4C].copy_from_slice(&gate.n_rows.to_le_bytes());
                p[0x4C..0x50].copy_from_slice(&gate.k_dim.to_le_bytes());
                p[0x50..0x54].copy_from_slice(&gate.qs_stride.to_le_bytes());
                p[0x54..0x58].copy_from_slice(&gate.aux_stride.to_le_bytes());
                p[0x58..0x5C].copy_from_slice(&gate.aux2_stride.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.moe_gate_up_q6g16,
                    grid,
                    params: p,
                    param_len: 92,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Bf16 => {
                p[0x00..0x08].copy_from_slice(&gate.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&up.qs_va.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&p_x.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&p_ids.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&p_act.to_le_bytes());
                p[0x28..0x2C].copy_from_slice(&gate.n_rows.to_le_bytes());
                p[0x2C..0x30].copy_from_slice(&gate.k_dim.to_le_bytes());
                p[0x30..0x34].copy_from_slice(&gate.qs_stride.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.moe_gate_up_bf16,
                    grid,
                    params: p,
                    param_len: 52,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Q8G32F32
            | PackedQuantKind::Q4G32Bf16
            | PackedQuantKind::Q5G32Bf16
            | PackedQuantKind::Iq4G32F32 => {
                p[0x00..0x08].copy_from_slice(&gate.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&gate.aux_va.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&up.qs_va.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&up.aux_va.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&p_x.to_le_bytes());
                p[0x28..0x30].copy_from_slice(&p_ids.to_le_bytes());
                p[0x30..0x38].copy_from_slice(&p_act.to_le_bytes());
                p[0x38..0x3C].copy_from_slice(&gate.n_rows.to_le_bytes());
                p[0x3C..0x40].copy_from_slice(&gate.k_dim.to_le_bytes());
                p[0x40..0x44].copy_from_slice(&gate.qs_stride.to_le_bytes());
                p[0x44..0x48].copy_from_slice(&gate.aux_stride.to_le_bytes());
                let kernel = match gate.kind {
                    PackedQuantKind::Q8G32F32 => ks.moe_gate_up_q8g32,
                    PackedQuantKind::Q4G32Bf16 => ks.moe_gate_up_q4g32,
                    PackedQuantKind::Q5G32Bf16 => ks.moe_gate_up_q5g32,
                    PackedQuantKind::Iq4G32F32 => ks.moe_gate_up_iq4g32,
                    _ => unreachable!(),
                };
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len: 72,
                    wait_before: wait,
                });
            }
            other => panic!("unsupported PackedQuantKind {other:?} in qwen35moe_engine moe_gate_up"),
        }
    }

    fn push_moe_down_weighted(
        plan: &mut Vec<StepItem>,
        ks: &Qwen35MoeKernels,
        down: GpuExpertBank,
        p_act: u64,
        p_ids: u64,
        p_weights: u64,
        p_out: u64,
        top_k: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 96];
        let grid = ((down.n_rows + 7) / 8, 1, 1);
        match down.kind {
            PackedQuantKind::Q6G16Bf16 => {
                p[0x00..0x08].copy_from_slice(&down.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&down.aux_va.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&down.aux2_va.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&p_act.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&p_ids.to_le_bytes());
                p[0x28..0x30].copy_from_slice(&p_weights.to_le_bytes());
                p[0x30..0x38].copy_from_slice(&p_out.to_le_bytes());
                p[0x38..0x3C].copy_from_slice(&down.n_rows.to_le_bytes());
                p[0x3C..0x40].copy_from_slice(&down.k_dim.to_le_bytes());
                p[0x40..0x44].copy_from_slice(&top_k.to_le_bytes());
                p[0x44..0x48].copy_from_slice(&down.qs_stride.to_le_bytes());
                p[0x48..0x4C].copy_from_slice(&down.aux_stride.to_le_bytes());
                p[0x4C..0x50].copy_from_slice(&down.aux2_stride.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.moe_down_q6g16,
                    grid,
                    params: p,
                    param_len: 80,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Bf16 => {
                p[0x00..0x08].copy_from_slice(&down.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&p_act.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&p_ids.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&p_weights.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&p_out.to_le_bytes());
                p[0x28..0x2C].copy_from_slice(&down.n_rows.to_le_bytes());
                p[0x2C..0x30].copy_from_slice(&down.k_dim.to_le_bytes());
                p[0x30..0x34].copy_from_slice(&top_k.to_le_bytes());
                p[0x34..0x38].copy_from_slice(&down.qs_stride.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: ks.moe_down_bf16,
                    grid,
                    params: p,
                    param_len: 56,
                    wait_before: wait,
                });
            }
            PackedQuantKind::Q8G32F32
            | PackedQuantKind::Q4G32Bf16
            | PackedQuantKind::Q5G32Bf16
            | PackedQuantKind::Iq4G32F32 => {
                p[0x00..0x08].copy_from_slice(&down.qs_va.to_le_bytes());
                p[0x08..0x10].copy_from_slice(&down.aux_va.to_le_bytes());
                p[0x10..0x18].copy_from_slice(&p_act.to_le_bytes());
                p[0x18..0x20].copy_from_slice(&p_ids.to_le_bytes());
                p[0x20..0x28].copy_from_slice(&p_weights.to_le_bytes());
                p[0x28..0x30].copy_from_slice(&p_out.to_le_bytes());
                p[0x30..0x34].copy_from_slice(&down.n_rows.to_le_bytes());
                p[0x34..0x38].copy_from_slice(&down.k_dim.to_le_bytes());
                p[0x38..0x3C].copy_from_slice(&top_k.to_le_bytes());
                p[0x3C..0x40].copy_from_slice(&down.qs_stride.to_le_bytes());
                p[0x40..0x44].copy_from_slice(&down.aux_stride.to_le_bytes());
                let kernel = match down.kind {
                    PackedQuantKind::Q8G32F32 => ks.moe_down_q8g32,
                    PackedQuantKind::Q4G32Bf16 => ks.moe_down_q4g32,
                    PackedQuantKind::Q5G32Bf16 => ks.moe_down_q5g32,
                    PackedQuantKind::Iq4G32F32 => ks.moe_down_iq4g32,
                    _ => unreachable!(),
                };
                plan.push(StepItem::Op {
                    kernel,
                    grid,
                    params: p,
                    param_len: 68,
                    wait_before: wait,
                });
            }
            other => panic!("unsupported PackedQuantKind {other:?} in qwen35moe_engine moe_down"),
        }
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
        let mut p = [0u8; 96];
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

    fn push_hc_gr_read(
        &self,
        plan: &mut Vec<StepItem>,
        norm_va: u64,
        w_down: GpuMatrix,
        w_inject: Option<GpuMatrix>,
        w_up: GpuMatrix,
        wait: bool,
    ) {
        let h = self.cfg.hidden_dim as u32;
        let hc = self.cfg.hc_count as u32;
        let lr = self.cfg.hc_low_rank as u32;
        let inv_hc = 1.0f32 / hc as f32;
        let eps = self.cfg.rms_norm_eps;

        Self::push_rmsnorm(
            plan,
            self.kernels.rmsnorm_per_stream,
            self.va_hc_r,
            norm_va,
            self.va_hc_xn,
            h,
            eps,
            hc,
            wait,
        );
        Self::push_gemv(plan, &self.kernels, w_down, self.va_hc_xn, self.va_hc_lo, true);
        if let Some(wi) = w_inject {
            Self::push_gemv(plan, &self.kernels, wi, self.va_hc_xn, self.va_hc_inj, false);
        }
        {
            let mut p = [0u8; 96];
            p[0..8].copy_from_slice(&self.va_hc_lo.to_le_bytes());
            p[8..12].copy_from_slice(&lr.to_le_bytes());
            p[12..16].copy_from_slice(&inv_hc.to_le_bytes());
            plan.push(StepItem::Op {
                kernel: self.kernels.hc_silu_scale,
                grid: ((lr + 255) / 256, 1, 1),
                params: p,
                param_len: 16,
                wait_before: true,
            });
        }
        Self::push_gemv(plan, &self.kernels, w_up, self.va_hc_lo, self.va_hc_up, true);
        {
            let mut p = [0u8; 96];
            p[0..8].copy_from_slice(&self.va_hc_xn.to_le_bytes());
            p[8..16].copy_from_slice(&self.va_hc_up.to_le_bytes());
            p[16..24].copy_from_slice(&self.va_x_norm.to_le_bytes());
            p[24..28].copy_from_slice(&h.to_le_bytes());
            p[28..32].copy_from_slice(&hc.to_le_bytes());
            p[32..36].copy_from_slice(&inv_hc.to_le_bytes());
            plan.push(StepItem::Op {
                kernel: self.kernels.hc_mix_mean_sigmoid,
                grid: ((h + 255) / 256, 1, 1),
                params: p,
                param_len: 36,
                wait_before: true,
            });
        }
    }

    fn push_hc_combine(&self, plan: &mut Vec<StepItem>, p_blk: u64, wait: bool) {
        let h = self.cfg.hidden_dim as u32;
        let hc = self.cfg.hc_count as u32;
        let inv_hc = 1.0f32 / hc as f32;
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&self.va_hc_r.to_le_bytes());
        p[8..16].copy_from_slice(&p_blk.to_le_bytes());
        p[16..24].copy_from_slice(&self.va_hc_inj.to_le_bytes());
        p[24..28].copy_from_slice(&h.to_le_bytes());
        p[28..32].copy_from_slice(&hc.to_le_bytes());
        p[32..36].copy_from_slice(&inv_hc.to_le_bytes());
        plan.push(StepItem::Op {
            kernel: self.kernels.hc_combine,
            grid: ((h + 255) / 256, hc as u16, 1),
            params: p,
            param_len: 36,
            wait_before: wait,
        });
    }

    /// Reserve the destination VA for a rank-local partial `[H]` output before AllReduce+Residual.
    fn begin_allreduce_dst(&mut self, local_tmp_va: u64) -> (u64, Option<(u32, usize)>) {
        if self.tp == 1 {
            (local_tmp_va, None)
        } else if let Some(ref mut ga) = self.gpu_ar {
            let (seq, slot) = ga.next_epoch();
            let my_src_va = ga.src_va(self.rank, slot);
            (my_src_va, Some((seq, slot)))
        } else {
            (self.ar_out_sys_va, None)
        }
    }

    /// Complete TP AllReduce + Residual Add (plain `va_x += sum` OR `qwen4exp` `hc_combine`).
    fn finish_allreduce_residual(
        &self,
        plan: &mut Vec<StepItem>,
        local_tmp_va: u64,
        gpu_ar_epoch: Option<(u32, usize)>,
        is_hc: bool,
    ) {
        let h = self.cfg.hidden_dim as u32;
        if self.tp == 1 {
            if is_hc {
                self.push_hc_combine(plan, local_tmp_va, true);
            } else {
                Self::push_vec_add(plan, self.kernels.vec_add, self.va_x, local_tmp_va, self.va_x, h, true);
            }
        } else if let (Some(ga), Some((seq, slot))) = (self.gpu_ar.as_ref(), gpu_ar_epoch) {
            let s0 = ga.src_va(0, slot);
            let s1 = ga.src_va(1, slot);
            let s2 = if ga.tp >= 3 { ga.src_va(2, slot) } else { 0 };
            let s3 = if ga.tp == 4 { ga.src_va(3, slot) } else { 0 };
            let my_sig = ga.sig_vas[self.rank];

            plan.push(StepItem::SysMembar);
            plan.push(StepItem::SemRelease { va: my_sig, val: seq });
            for p_rank in 0..ga.tp {
                if p_rank != self.rank {
                    plan.push(StepItem::SemAcquireGeq {
                        va: ga.sig_vas[p_rank],
                        val: seq,
                    });
                }
            }
            plan.push(StepItem::InvalidateL1);
            let n_vec4 = h / 4;
            let mut p = [0u8; 96];
            let dst_va = if is_hc { self.va_ar_sum } else { self.va_x };
            p[0..8].copy_from_slice(&dst_va.to_le_bytes());
            p[8..16].copy_from_slice(&s0.to_le_bytes());
            p[16..24].copy_from_slice(&s1.to_le_bytes());
            p[24..32].copy_from_slice(&s2.to_le_bytes());
            p[32..40].copy_from_slice(&s3.to_le_bytes());
            p[40..44].copy_from_slice(&n_vec4.to_le_bytes());
            let k = if is_hc {
                self.kernels.gpu_ar_sum.expect("gpu_ar_sum missing")
            } else {
                self.kernels.gpu_ar_reduce_add.expect("gpu_ar_reduce_add missing")
            };
            plan.push(StepItem::Op {
                kernel: k,
                grid: ((n_vec4 + 255) / 256, 1, 1),
                params: p,
                param_len: 44,
                wait_before: false,
            });
            if is_hc {
                self.push_hc_combine(plan, self.va_ar_sum, true);
            }
        } else if is_hc {
            let hc = self.cfg.hc_count as u32;
            plan.push(StepItem::HostAllReduceSumToHc {
                n_elems: h,
                va_hc_r: self.va_hc_r,
                va_hc_inj: self.va_hc_inj,
                hc,
                inv_hc: 1.0f32 / hc as f32,
            });
        } else {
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
        let hc = self.cfg.hc_count as u32;
        let hc_dim = (self.cfg.hc_dim().max(self.cfg.hidden_dim)) as u32;
        let is_hc = self.cfg.has_hyper_connections();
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
        let n_expert = self.cfg.num_experts as u32;
        let top_k = self.cfg.top_k as u32;
        let renorm = u32::from(self.cfg.norm_topk_prob);
        let sh_local = self.shared_ff_local as u32;
        let use_qwen35_gated_d256 = self.cfg.has_attn_gate
            && self.cfg.head_dim == 256
            && self.cfg.rope_dim == 64
            && self.cfg.has_qk_norm;

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 36 + 12);
        let n_layers = self.layers.len();

        for li in 0..n_layers {
            let layer = self.layers[li];

            // Optional Layer-1 PLE residual update (`qwen4exp`) BEFORE layer's gr_read
            if let Some(ple) = layer.ple {
                Self::push_gemv(
                    &mut plan,
                    &self.kernels,
                    ple.w_key,
                    self.va_ple_emb,
                    self.va_ple_k_raw,
                    li > 0,
                );
                Self::push_gemv(
                    &mut plan,
                    &self.kernels,
                    ple.w_value,
                    self.va_ple_emb,
                    self.va_ple_v,
                    false,
                );
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm_per_stream,
                    self.va_ple_k_raw,
                    ple.norm_key,
                    self.va_ple_k_norm,
                    h,
                    eps,
                    hc,
                    true,
                );
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm_per_stream,
                    self.va_hc_r,
                    ple.norm_query,
                    self.va_ple_q_norm,
                    h,
                    eps,
                    hc,
                    false,
                );
                {
                    let inv_sqrt_h = 1.0f32 / (self.cfg.hidden_dim as f32).sqrt();
                    let mut p = [0u8; 96];
                    p[0..8].copy_from_slice(&self.va_ple_k_norm.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_ple_q_norm.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_ple_v.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_ple_gated.to_le_bytes());
                    p[32..36].copy_from_slice(&h.to_le_bytes());
                    p[36..40].copy_from_slice(&inv_sqrt_h.to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.ple_gate,
                        grid: (hc, 1, 1),
                        params: p,
                        param_len: 40,
                        wait_before: true,
                    });
                }
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm_per_stream,
                    self.va_ple_gated,
                    ple.norm_conv,
                    self.va_ple_conv_in,
                    h,
                    eps,
                    hc,
                    true,
                );
                {
                    let mut p = [0u8; 96];
                    p[0..8].copy_from_slice(&self.va_ple_conv_in.to_le_bytes());
                    p[8..16].copy_from_slice(&ple.conv_hist.to_le_bytes());
                    p[16..24].copy_from_slice(&ple.conv1d_w.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_ple_gated.to_le_bytes());
                    p[32..40].copy_from_slice(&self.va_hc_r.to_le_bytes());
                    p[40..44].copy_from_slice(&hc_dim.to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.ple_conv_silu_add,
                        grid: ((hc_dim + 255) / 256, 1, 1),
                        params: p,
                        param_len: 44,
                        wait_before: true,
                    });
                }
            }

            // 1. Attention / DeltaNet pre-norm (or Hyper-Connections gr_read) -> va_x_norm
            let wait_pre = li > 0 || layer.ple.is_some();
            if let Some(hca) = layer.hc_attn {
                self.push_hc_gr_read(&mut plan, hca.norm, hca.w_down, Some(hca.w_inject), hca.w_up, wait_pre);
            } else {
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm,
                    self.va_x,
                    layer.attn_norm,
                    self.va_x_norm,
                    h,
                    eps,
                    1,
                    wait_pre,
                );
            }

            // 2. Attention or Gated DeltaNet block + 1 AllReduce + Residual/HC write-back
            match layer.attn {
                AttnBlockGpu::DeltaNet {
                    w_qkv,
                    w_gate,
                    w_alpha,
                    w_beta,
                    ssm_conv1d_w,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    w_ssm_out,
                    conv_state,
                    ssm_state,
                } => {
                    Self::push_gemv(&mut plan, &self.kernels, w_qkv, self.va_x_norm, self.va_qkv, true);
                    Self::push_gemv(&mut plan, &self.kernels, w_gate, self.va_x_norm, self.va_z, false);
                    Self::push_gemv(&mut plan, &self.kernels, w_alpha, self.va_x_norm, self.va_alpha, false);
                    Self::push_gemv(&mut plan, &self.kernels, w_beta, self.va_x_norm, self.va_beta, false);

                    {
                        let mut p = [0u8; 96];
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
                    {
                        let mut p = [0u8; 96];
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
                    {
                        let gdn_norm_k = if self.cfg.gdn_gate_is_sigmoid {
                            self.kernels.rmsnorm_gated_sigmoid
                        } else {
                            self.kernels.rmsnorm_gated_silu
                        };
                        let mut p = [0u8; 96];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: gdn_norm_k,
                            grid: (hv_loc, 1, 1),
                            params: p,
                            param_len: 36,
                            wait_before: true,
                        });
                    }
                    let (dst_va, epoch) = self.begin_allreduce_dst(self.va_attn_out);
                    Self::push_gemv(&mut plan, &self.kernels, w_ssm_out, self.va_o_gated, dst_va, true);
                    self.finish_allreduce_residual(&mut plan, self.va_attn_out, epoch, is_hc);
                }
                AttnBlockGpu::FullGqa {
                    w_q,
                    w_k,
                    w_v,
                    attn_q_norm,
                    attn_k_norm,
                    w_o,
                    k_cache,
                    v_cache,
                } => {
                    Self::push_gemv(&mut plan, &self.kernels, w_q, self.va_x_norm, self.va_qkv, true);
                    Self::push_gemv(&mut plan, &self.kernels, w_k, self.va_x_norm, self.va_k_tmp, false);
                    Self::push_gemv(&mut plan, &self.kernels, w_v, self.va_x_norm, self.va_v_tmp, false);

                    if use_qwen35_gated_d256 {
                        {
                            let mut p = [0u8; 96];
                            p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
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
                            let mut p = [0u8; 96];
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
                    } else {
                        let hd = self.cfg.head_dim as u32;
                        let rot = self.cfg.rope_dim as u32;
                        let q_stride = if self.cfg.has_attn_gate { hd * 2 } else { hd };
                        let flags = u32::from(self.cfg.has_qk_norm);
                        {
                            let mut p = [0u8; 96];
                            p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                            p[8..16].copy_from_slice(&attn_q_norm.to_le_bytes());
                            p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                            p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                            p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                            p[40..44].copy_from_slice(&q_stride.to_le_bytes());
                            p[44..48].copy_from_slice(&rot.to_le_bytes());
                            p[48..52].copy_from_slice(&eps.to_le_bytes());
                            p[52..56].copy_from_slice(&flags.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel: self.kernels.dense_head_norm_rope,
                                grid: (nh_loc, 1, 1),
                                params: p,
                                param_len: 56,
                                wait_before: true,
                            });
                        }
                        {
                            let mut p = [0u8; 96];
                            p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                            p[8..16].copy_from_slice(&attn_k_norm.to_le_bytes());
                            p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                            p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                            p[32..40].copy_from_slice(&self.va_k_normed.to_le_bytes());
                            p[40..44].copy_from_slice(&hd.to_le_bytes());
                            p[44..48].copy_from_slice(&rot.to_le_bytes());
                            p[48..52].copy_from_slice(&eps.to_le_bytes());
                            p[52..56].copy_from_slice(&flags.to_le_bytes());
                            plan.push(StepItem::Op {
                                kernel: self.kernels.dense_head_norm_rope,
                                grid: (nkv_loc, 1, 1),
                                params: p,
                                param_len: 56,
                                wait_before: false,
                            });
                        }
                    }

                    // Append K, V to KV cache
                    {
                        let mut p = [0u8; 96];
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

                    if self.cfg.has_attn_gate {
                        let mut p = [0u8; 96];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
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
                    } else {
                        let mut p = [0u8; 96];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&seq_len.to_le_bytes());
                        p[36..40].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[40..44].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[44..48].copy_from_slice(&attn_scale.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.dense_attn_decode,
                            grid: (nh_loc, 1, 1),
                            params: p,
                            param_len: 48,
                            wait_before: true,
                        });
                    }
                    let (dst_va, epoch) = self.begin_allreduce_dst(self.va_attn_out);
                    Self::push_gemv(&mut plan, &self.kernels, w_o, self.va_o_gated, dst_va, true);
                    self.finish_allreduce_residual(&mut plan, self.va_attn_out, epoch, is_hc);
                }
            }

            // 3. MoE pre-norm (or Hyper-Connections gr_read) -> va_x_norm
            if let Some(hcf) = layer.hc_ffn {
                self.push_hc_gr_read(&mut plan, hcf.norm, hcf.w_down, Some(hcf.w_inject), hcf.w_up, true);
            } else {
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm,
                    self.va_x,
                    layer.post_attn_norm,
                    self.va_x_norm,
                    h,
                    eps,
                    1,
                    true,
                );
            }

            // 4. MoE Block: exact FP32 router -> GPU top-k softmax/renorm -> indexed experts
            //    + optional shared expert sigmoid gate -> 1 AllReduce + Residual/HC write-back!
            let moe = layer.moe;
            {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&moe.router_f32_va.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_x_norm.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_router_logits.to_le_bytes());
                p[24..28].copy_from_slice(&n_expert.to_le_bytes());
                p[28..32].copy_from_slice(&h.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.gemv_f32,
                    grid: ((n_expert + 7) / 8, 1, 1),
                    params: p,
                    param_len: 32,
                    wait_before: true,
                });
            }
            // Launch shared expert gate & up concurrently with router GEMV if present!
            if let (Some(sg), Some(su)) = (moe.shared_gate, moe.shared_up) {
                Self::push_gemv(&mut plan, &self.kernels, sg, self.va_x_norm, self.va_shexp_gate, false);
                Self::push_gemv(&mut plan, &self.kernels, su, self.va_x_norm, self.va_shexp_up, false);
            }
            // Router softmax + top-k + optional renorm
            {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_router_logits.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_moe_ids.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_moe_weights.to_le_bytes());
                p[24..28].copy_from_slice(&n_expert.to_le_bytes());
                p[28..32].copy_from_slice(&top_k.to_le_bytes());
                p[32..36].copy_from_slice(&renorm.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.moe_router_topk,
                    grid: (1, 1, 1),
                    params: p,
                    param_len: 36,
                    wait_before: true,
                });
            }
            // Shared expert SwiGLU concurrently with router top-k!
            if moe.shared_gate.is_some() {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_shexp_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_shexp_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_shexp_act.to_le_bytes());
                p[24..28].copy_from_slice(&sh_local.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.swiglu,
                    grid: ((sh_local + 255) / 256, 1, 1),
                    params: p,
                    param_len: 28,
                    wait_before: false,
                });
            }

            // Indexed active-expert fused Gate + Up + SiLU
            Self::push_moe_gate_up_swiglu(
                &mut plan,
                &self.kernels,
                moe.gate_exps,
                moe.up_exps,
                self.va_x_norm,
                self.va_moe_ids,
                self.va_moe_act,
                top_k as u16,
                true,
            );
            // Shared expert Down projection concurrently with active-expert Gate+Up!
            if let Some(sd) = moe.shared_down {
                Self::push_gemv(&mut plan, &self.kernels, sd, self.va_shexp_act, self.va_shexp_out, false);
            }

            let (ar_dst_va, epoch) = self.begin_allreduce_dst(self.va_moe_out);
            if moe.shared_down.is_some() {
                // Active-expert weighted Down -> va_moe_routed, then fused sigmoid(gate)*shared + routed -> ar_dst_va
                Self::push_moe_down_weighted(
                    &mut plan,
                    &self.kernels,
                    moe.down_exps,
                    self.va_moe_act,
                    self.va_moe_ids,
                    self.va_moe_weights,
                    self.va_moe_routed,
                    top_k,
                    true,
                );
                {
                    let has_gate = u32::from(moe.shared_gate_inp_va.is_some());
                    let gate_va = moe.shared_gate_inp_va.unwrap_or(0);
                    let mut p = [0u8; 96];
                    p[0..8].copy_from_slice(&self.va_x_norm.to_le_bytes());
                    p[8..16].copy_from_slice(&gate_va.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_shexp_out.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_moe_routed.to_le_bytes());
                    p[32..40].copy_from_slice(&ar_dst_va.to_le_bytes());
                    p[40..44].copy_from_slice(&h.to_le_bytes());
                    p[44..48].copy_from_slice(&has_gate.to_le_bytes());
                    plan.push(StepItem::Op {
                        kernel: self.kernels.moe_shared_gate_add,
                        grid: (1, 1, 1),
                        params: p,
                        param_len: 48,
                        wait_before: true,
                    });
                }
            } else {
                // No shared expert (Qwen3-MoE): write weighted Down directly to ar_dst_va!
                Self::push_moe_down_weighted(
                    &mut plan,
                    &self.kernels,
                    moe.down_exps,
                    self.va_moe_act,
                    self.va_moe_ids,
                    self.va_moe_weights,
                    ar_dst_va,
                    top_k,
                    true,
                );
            }
            self.finish_allreduce_residual(&mut plan, self.va_moe_out, epoch, is_hc);
        }

        if compute_logits {
            if let Some(hco) = self.hc_output {
                self.push_hc_gr_read(&mut plan, hco.norm, hco.w_down, None, hco.w_up, true);
            } else {
                Self::push_rmsnorm(
                    &mut plan,
                    self.kernels.rmsnorm,
                    self.va_x,
                    self.va_output_norm,
                    self.va_x_norm,
                    h,
                    eps,
                    1,
                    true,
                );
            }
            Self::push_gemv(
                &mut plan,
                &self.kernels,
                self.w_output,
                self.va_x_norm,
                self.va_logits,
                true,
            );
            if !need_full_logits {
                {
                    let mut p = [0u8; 96];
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
                    let mut p = [0u8; 96];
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

    fn execute_steps(&mut self, plan: &[StepItem], hub: &AllReduceHub) -> Result<(), String> {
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

        for item in plan {
            match item {
                StepItem::HostAllReduceAdd { n_elems } => {
                    flush(&mut self.dev, &mut chunk)?;
                    chunk_ops = 0;
                    chunk_dwords = 32;
                    hub.all_reduce_sum_f32(self.rank, *n_elems as usize);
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
                }
                StepItem::HostAllReduceSumToHc {
                    n_elems,
                    va_hc_r,
                    va_hc_inj,
                    hc,
                    inv_hc,
                } => {
                    flush(&mut self.dev, &mut chunk)?;
                    chunk_ops = 0;
                    chunk_dwords = 32;
                    hub.all_reduce_sum_f32(self.rank, *n_elems as usize);
                    let mut p = [0u8; 36];
                    p[0..8].copy_from_slice(&va_hc_r.to_le_bytes());
                    p[8..16].copy_from_slice(&self.ar_in_sys_va.to_le_bytes());
                    p[16..24].copy_from_slice(&va_hc_inj.to_le_bytes());
                    p[24..28].copy_from_slice(&n_elems.to_le_bytes());
                    p[28..32].copy_from_slice(&hc.to_le_bytes());
                    p[32..36].copy_from_slice(&inv_hc.to_le_bytes());
                    let op = BatchStep::Op(BatchOp {
                        prog_va: self.kernels.hc_combine.va,
                        const2_va: None,
                        regs: self.kernels.hc_combine.regs,
                        barriers: self.kernels.hc_combine.barriers,
                        smem_bytes: self.kernels.hc_combine.smem_bytes,
                        slm_bytes: 0,
                        grid: ((*n_elems + 255) / 256, *hc as u16, 1),
                        block: (self.kernels.hc_combine.block_x, 1, 1),
                        params: &p,
                        wait_before: false,
                    });
                    self.dev.launch_steps_fast(&[op])?;
                }
                StepItem::Op {
                    kernel,
                    grid,
                    params,
                    param_len,
                    wait_before,
                } => {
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
                }
                StepItem::SysMembar => {
                    chunk.push(BatchStep::SysMembar);
                    chunk_dwords += 6;
                }
                StepItem::SemRelease { va, val } => {
                    chunk.push(BatchStep::SemRelease { va: *va, val: *val });
                    chunk_dwords += 8;
                }
                StepItem::SemAcquireGeq { va, val } => {
                    chunk.push(BatchStep::SemAcquireGeq { va: *va, val: *val });
                    chunk_dwords += 8;
                }
                StepItem::InvalidateL1 => {
                    chunk.push(BatchStep::InvalidateL1);
                    chunk_dwords += 4;
                }
            }
        }
        flush(&mut self.dev, &mut chunk)?;
        Ok(())
    }

    fn run_forward_tokens(
        &mut self,
        source: &Qwen35MoeModelSource,
        coord: &SharedCoord,
        tokens: &[u32],
        start_pos: u32,
        need_full_logits: bool,
        compute_last_logits: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_dim;
        let h_bytes = h * 4;
        let is_hc = self.cfg.has_hyper_connections();
        let hc_count = self.cfg.hc_count;
        let has_ple = self.cfg.ple.is_some();

        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + idx as u32;
            if (pos as usize) >= self.max_seq {
                return Err(format!(
                    "sequence position {pos} exceeds max_seq={}",
                    self.max_seq
                ));
            }
            let is_last = compute_last_logits && (idx + 1 == tokens.len());

            // 1. Upload token embedding (broadcast to all `hc` streams for `qwen4exp`)
            if let Some(ref tbl) = self.embd_mmap {
                tbl.gather_row_f32(tok, &mut self.emb_scratch)?;
            } else {
                source.read_token_embedding(tok, &mut self.emb_scratch)?;
            }
            let stg_va = self.dev.buf(self.stg_id).gpu_va;
            if is_hc {
                for c in 0..hc_count {
                    self.hc_emb_scratch[c * h..(c + 1) * h].copy_from_slice(&self.emb_scratch);
                }
                let hc_bytes = hc_count * h_bytes;
                let src_b = unsafe {
                    std::slice::from_raw_parts(self.hc_emb_scratch.as_ptr() as *const u8, hc_bytes)
                };
                self.dev.buf_mut(self.stg_id).as_mut_slice()[..hc_bytes].copy_from_slice(src_b);
                self.dev.dma_copy(self.va_hc_r, stg_va, hc_bytes)?;
            } else {
                let emb_bytes = unsafe {
                    std::slice::from_raw_parts(self.emb_scratch.as_ptr() as *const u8, h_bytes)
                };
                self.dev.buf_mut(self.stg_id).as_mut_slice()[..h_bytes].copy_from_slice(emb_bytes);
                self.dev.dma_copy(self.va_x, stg_va, h_bytes)?;
            }

            // 1b. Upload 16-head PLE n-gram embedding for `qwen4exp` and advance predecessor window
            if has_ple {
                source.read_ple_token_embedding(
                    tok,
                    &self.ple_prev_tokens,
                    &mut self.ple_emb_scratch,
                )?;
                let ple_bytes = self.ple_emb_scratch.len() * 4;
                let src_b = unsafe {
                    std::slice::from_raw_parts(
                        self.ple_emb_scratch.as_ptr() as *const u8,
                        ple_bytes,
                    )
                };
                self.dev.buf_mut(self.stg_id).as_mut_slice()[..ple_bytes].copy_from_slice(src_b);
                self.dev.dma_copy(self.va_ple_emb, stg_va, ple_bytes)?;
                if !self.ple_prev_tokens.is_empty() {
                    let n_prev = self.ple_prev_tokens.len();
                    for k in 0..n_prev - 1 {
                        self.ple_prev_tokens[k] = self.ple_prev_tokens[k + 1];
                    }
                    self.ple_prev_tokens[n_prev - 1] = tok as i32;
                }
            }

            // 2. Execute all layers (+ LM head on last token)
            let steps = self.build_token_steps(pos, is_last, need_full_logits);
            self.execute_steps(&steps, &coord.hub)?;

            // 3. Publish output on last token
            if is_last {
                if !need_full_logits {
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
            }
        }
        Ok(())
    }
}

/// Generation timing and token telemetry returned by [`Qwen35MoeEngine::generate_stream`].
#[derive(Clone, Debug)]
pub struct Qwen35MoeGenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub generated_ids: Vec<u32>,
    pub finish_reason: &'static str,
}

impl Qwen35MoeGenStats {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_s > 0.0 {
            self.prompt_tokens as f64 / self.prefill_s
        } else {
            0.0
        }
    }
    pub fn decode_tok_s(&self) -> f64 {
        let decode_steps = self.completion_tokens.saturating_sub(1);
        if self.decode_s > 0.0 && decode_steps > 0 {
            decode_steps as f64 / self.decode_s
        } else {
            0.0
        }
    }
}

/// Estimate raw model weight size on disk (single GGUF file or directory of shards).
pub(crate) fn estimate_path_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if meta.is_dir() {
        let mut total = 0u64;
        if let Ok(rd) = std::fs::read_dir(path) {
            for ent in rd.flatten() {
                let p = ent.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                if matches!(ext, "gguf" | "safetensors" | "bin") {
                    if let Ok(m) = ent.metadata() {
                        total = total.saturating_add(m.len());
                    }
                }
            }
        }
        return total;
    }
    0
}

/// Modular Multi-GPU (`TP = 1..4`) **Qwen3.5-MoE**, **Qwen4Exp**, and **Qwen3-MoE** engine.
pub struct Qwen35MoeEngine {
    source: Arc<Qwen35MoeModelSource>,
    gpu_ids: Vec<usize>,
    arch: GpuArchKind,
    gpu_ar_enabled: bool,
    per_gpu_weight_bytes: Vec<usize>,
    total_state_bytes: usize,
    load_time_s: f64,
    ops_per_decode_token: usize,
    kv_plan: ResolvedKvPlan,
    ple_prev_tokens: Vec<i32>,
    coord: Arc<SharedCoord>,
    workers: Vec<JoinHandle<()>>,
}

impl Qwen35MoeEngine {
    /// Load a Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE model across `TP = 1..4` Volta GPUs
    /// using the default Auto-TurboQuant KV policy ([`KvCacheMode::Auto`]).
    pub fn load<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
    ) -> Result<Self, String> {
        Self::load_with_kv_mode(path, requested_gpus, max_seq, KvCacheMode::Auto)
    }

    /// Load a Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE model across `TP = 1..4` Volta GPUs
    /// with an explicit [`KvCacheMode`] (`auto|fp32|k8v4|sealkv4`).
    pub fn load_with_kv_mode<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
        kv_mode: KvCacheMode,
    ) -> Result<Self, String> {
        Self::load_with_options(path, requested_gpus, max_seq, kv_mode, EmbdMmapMode::Auto)
    }

    /// Load a Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE model with explicit [`KvCacheMode`] and [`EmbdMmapMode`].
    pub fn load_with_options<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let est_total_bytes = estimate_path_bytes(path.as_ref());
        let source = Arc::new(Qwen35MoeModelSource::open(path.as_ref())?);
        let gpu_ids = discover_qwen35moe_gpus(requested_gpus, &source.cfg)?;
        let tp = gpu_ids.len();
        let est_weights_per_gpu = est_total_bytes / (tp.max(1) as u64);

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
                .name(format!("qwen35moe-gpu{gpu_id}-r{rank}"))
                .spawn(move || {
                    let init_res = RankWorker::init(
                        rank,
                        gpu_id,
                        max_seq,
                        kv_mode,
                        embd_mmap_mode,
                        est_weights_per_gpu,
                        &src_c,
                        &coord_c,
                    );
                    match init_res {
                        Ok((mut worker, info)) => {
                            {
                                let mut ir =
                                    coord_c.init_results.lock().unwrap_or_else(|e| e.into_inner());
                                ir[rank] = Some(Ok(info));
                            }
                            if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1 == coord_c.tp
                            {
                                let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                coord_c.cv_done.notify_all();
                            }

                            let mut seen_epoch = 0u64;
                            loop {
                                let cmd = {
                                    let mut st =
                                        coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    while st.epoch == seen_epoch {
                                        st = coord_c
                                            .cv_start
                                            .wait(st)
                                            .unwrap_or_else(|e| e.into_inner());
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
                                    let mut st =
                                        coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    if st.first_err.is_none() {
                                        st.first_err =
                                            Some(format!("rank {rank} (GPU {gpu_id}): {e}"));
                                    }
                                }
                                if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1
                                    == coord_c.tp
                                {
                                    let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                    coord_c.cv_done.notify_all();
                                }
                            }
                        }
                        Err(e) => {
                            {
                                let mut ir =
                                    coord_c.init_results.lock().unwrap_or_else(|e| e.into_inner());
                                ir[rank] = Some(Err(format!("rank {rank} (GPU {gpu_id}): {e}")));
                            }
                            if coord_c.done_workers.fetch_add(1, Ordering::AcqRel) + 1 == coord_c.tp
                            {
                                let _g = coord_c.mu.lock().unwrap_or_else(|e| e.into_inner());
                                coord_c.cv_done.notify_all();
                            }
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn worker thread for GPU {gpu_id}: {e}"))?;
            workers.push(handle);
        }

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
        let kv_plan = init_infos[0].kv_plan.clone();
        let ple_prev_len = source
            .cfg
            .ple
            .as_ref()
            .map(|p| p.ngram_size.saturating_sub(1))
            .unwrap_or(0);

        Ok(Self {
            source,
            gpu_ids,
            arch,
            gpu_ar_enabled,
            per_gpu_weight_bytes,
            total_state_bytes,
            load_time_s: t0.elapsed().as_secs_f64(),
            ops_per_decode_token,
            kv_plan,
            ple_prev_tokens: vec![-1i32; ple_prev_len],
            coord,
            workers,
        })
    }

    pub fn kv_plan(&self) -> &ResolvedKvPlan {
        &self.kv_plan
    }

    pub fn cfg(&self) -> &Qwen35MoeArchConfig {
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

    pub fn family_label(&self) -> &'static str {
        match self.cfg().arch_kind {
            Qwen35MoeArchKind::Qwen35Moe => "qwen35moe",
            Qwen35MoeArchKind::Qwen4Exp => "qwen4exp",
            Qwen35MoeArchKind::Qwen3Moe => "qwen3moe",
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

    fn advance_ple_prev(&mut self, tokens: &[u32]) {
        if self.ple_prev_tokens.is_empty() {
            return;
        }
        let n_prev = self.ple_prev_tokens.len();
        for &tok in tokens {
            for k in 0..n_prev - 1 {
                self.ple_prev_tokens[k] = self.ple_prev_tokens[k + 1];
            }
            self.ple_prev_tokens[n_prev - 1] = tok as i32;
        }
    }

    /// Zero all DeltaNet states, GQA KV caches, and `qwen4exp` PLE history across all TP ranks.
    pub fn reset_state(&mut self) -> Result<(), String> {
        self.ple_prev_tokens.fill(-1);
        self.dispatch(WorkerCmd::ResetState)
    }

    /// Snapshot live hybrid states across all TP GPUs for bit-exact `HybridRadixCache` restoration.
    pub fn save_state_snapshot(
        &mut self,
        used_seq: usize,
    ) -> Result<Arc<Qwen35MoeStateSnapshot>, String> {
        self.dispatch(WorkerCmd::SaveState { used_seq })?;
        let mut out = self
            .coord
            .snapshot_out
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut per_rank = Vec::with_capacity(out.len());
        for slot in out.iter_mut() {
            per_rank.push(std::mem::take(slot));
        }
        Ok(Arc::new(Qwen35MoeStateSnapshot {
            used_seq,
            per_rank,
            ple_prev_tokens: self.ple_prev_tokens.clone(),
        }))
    }

    /// Restore a previously saved bit-exact state snapshot across all TP GPUs.
    pub fn restore_state_snapshot(
        &mut self,
        snapshot: &Arc<Qwen35MoeStateSnapshot>,
    ) -> Result<(), String> {
        self.dispatch(WorkerCmd::RestoreState {
            snapshot: Arc::clone(snapshot),
        })?;
        if self.ple_prev_tokens.len() == snapshot.ple_prev_tokens.len() {
            self.ple_prev_tokens
                .copy_from_slice(&snapshot.ple_prev_tokens);
        }
        Ok(())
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
        self.advance_ple_prev(tokens);
        Ok(t0.elapsed().as_secs_f64())
    }

    fn pick_global_argmax(&self) -> u32 {
        let out = self
            .coord
            .argmax_out
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let mut logits = self
            .coord
            .logits_out
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dist = build_target_distribution(&mut logits, params, history);
        sample_from_sparse_dist(&dist, rng)
    }

    /// Execute `tokens` starting at `start_pos`, returning `(next_token, elapsed_s)`.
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
        self.advance_ple_prev(tokens);
        let next_tok = if need_full_logits {
            self.sample_gathered_logits(params, rng, history)
        } else {
            self.pick_global_argmax()
        };
        Ok((next_tok, t0.elapsed().as_secs_f64()))
    }

    /// Reset state, run `prompt_tokens`, and return the full FP32 `[vocab_size]` logits.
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
        self.advance_ple_prev(prompt_tokens);
        let logits = self
            .coord
            .logits_out
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Ok((logits, t0.elapsed().as_secs_f64()))
    }

    /// Reset state, prefill `prompt_tokens`, and stream up to `max_new_tokens`.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        on_token: F,
    ) -> Result<Qwen35MoeGenStats, String>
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

    /// Continue from an already-restored GPU state at `cached_prefix_len < full_prompt_tokens.len()`,
    /// prefilling only `&full_prompt_tokens[cached_prefix_len..]` and returning `(stats, fed_tokens)`.
    pub fn generate_stream_from_cached<F>(
        &mut self,
        full_prompt_tokens: &[u32],
        cached_prefix_len: usize,
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<(Qwen35MoeGenStats, Vec<u32>), String>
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
            Qwen35MoeGenStats {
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

impl Drop for Qwen35MoeEngine {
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

// ============================================================================
// Pure-Rust CPU Reference Operators (Unit Tests & Silicon Verification Oracle)
// ============================================================================

#[inline]
pub fn cpu_sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn cpu_silu_f32(x: f32) -> f32 {
    x * cpu_sigmoid_f32(x)
}

/// CPU FP32 reference for MoE router softmax + top-k selection (lower-index tie-breaking)
/// + optional renormalization with `2^-14 = 6.103515625e-5` lower clamp (matching Strata & `llama.cpp`).
pub fn cpu_moe_router_topk_softmax(
    logits: &[f32],
    top_k: usize,
    renorm: bool,
) -> (Vec<u32>, Vec<f32>) {
    assert!(!logits.is_empty() && top_k > 0 && top_k <= logits.len());
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let inv = 1.0 / sum;
    for p in &mut probs {
        *p *= inv;
    }

    let mut ids = Vec::with_capacity(top_k);
    let mut weights = Vec::with_capacity(top_k);
    let mut sel_sum = 0.0f32;
    for _ in 0..top_k {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = usize::MAX;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_v || (p == best_v && i < best_i) {
                best_v = p;
                best_i = i;
            }
        }
        probs[best_i] = f32::NEG_INFINITY;
        ids.push(best_i as u32);
        weights.push(best_v);
        sel_sum += best_v;
    }
    if renorm {
        let denom = sel_sum.max(6.103515625e-5f32);
        let inv_s = 1.0 / denom;
        for w in &mut weights {
            *w *= inv_s;
        }
    }
    (ids, weights)
}

/// CPU FP32 reference for fused shared expert sigmoid gate and combine:
/// `out[i] = routed[i] + (has_gate ? sigmoid(dot(x, w_gate)) : 1.0) * shared[i]`.
pub fn cpu_moe_shared_expert_gate_add(
    x: &[f32],
    w_gate: Option<&[f32]>,
    shared: &[f32],
    routed: &[f32],
) -> Vec<f32> {
    let g = match w_gate {
        Some(wg) => {
            let dot: f32 = x.iter().zip(wg).map(|(&a, &b)| a * b).sum();
            cpu_sigmoid_f32(dot)
        }
        None => 1.0f32,
    };
    routed
        .iter()
        .zip(shared)
        .map(|(&r, &s)| r + g * s)
        .collect()
}

/// CPU FP32 reference for indexed active-expert MoE forward (`Gate+Up+SiLU` -> weighted `Down`),
/// supporting column/row sharding `[ff_start..ff_end)` for exact `TP=1..4` parity testing.
pub fn cpu_moe_experts_forward_slice(
    x: &[f32],
    ids: &[u32],
    weights: &[f32],
    w_gate_exps: &[f32], // [E, FF, H]
    w_up_exps: &[f32],   // [E, FF, H]
    w_down_exps: &[f32], // [E, H, FF]
    h: usize,
    ff: usize,
    ff_start: usize,
    ff_end: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; h];
    for (k_slot, (&eid_u32, &wt)) in ids.iter().zip(weights).enumerate() {
        let e = eid_u32 as usize;
        let g_base = e * ff * h;
        let u_base = e * ff * h;
        let d_base = e * h * ff;
        let mut act = vec![0.0f32; ff_end - ff_start];
        for (li, j) in (ff_start..ff_end).enumerate() {
            let mut dg = 0.0f32;
            let mut du = 0.0f32;
            for c in 0..h {
                dg += w_gate_exps[g_base + j * h + c] * x[c];
                du += w_up_exps[u_base + j * h + c] * x[c];
            }
            act[li] = cpu_silu_f32(dg) * du;
        }
        for row in 0..h {
            let mut acc = 0.0f32;
            for (li, j) in (ff_start..ff_end).enumerate() {
                acc += w_down_exps[d_base + row * ff + j] * act[li];
            }
            if k_slot == 0 {
                out[row] = acc * wt;
            } else {
                out[row] = acc.mul_add(wt, out[row]);
            }
        }
    }
    out
}

/// CPU FP32 reference for `qwen4exp` Hyper-Connections `gr_read` + `gr_write`.
pub fn cpu_hc_gr_read(
    r_streams: &[f32], // [hc, H]
    hc_norm: &[f32],   // [hc, H]
    w_down: &[f32],    // [lr, hc*H]
    w_inject: &[f32],  // [hc, hc*H]
    w_up: &[f32],      // [hc*H, lr]
    hc: usize,
    h: usize,
    lr: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = hc * h;
    let inv_hc = 1.0f32 / hc as f32;
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let sl = &r_streams[c * h..(c + 1) * h];
        let ss: f32 = sl.iter().map(|&v| v * v).sum();
        let rstd = 1.0 / (ss / h as f32 + eps).sqrt();
        for d in 0..h {
            xn[c * h + d] = sl[d] * rstd * hc_norm[c * h + d];
        }
    }
    let mut lo = vec![0.0f32; lr];
    for i in 0..lr {
        let dot: f32 = (0..hc_dim).map(|j| w_down[i * hc_dim + j] * xn[j]).sum();
        lo[i] = cpu_silu_f32(dot * inv_hc);
    }
    let mut inject = vec![0.0f32; hc];
    for c in 0..hc {
        inject[c] = (0..hc_dim).map(|j| w_inject[c * hc_dim + j] * xn[j]).sum();
    }
    let mut up = vec![0.0f32; hc_dim];
    for i in 0..hc_dim {
        up[i] = (0..lr).map(|j| w_up[i * lr + j] * lo[j]).sum();
    }
    let mut mixed = vec![0.0f32; h];
    for d in 0..h {
        let mut s = 0.0f32;
        for c in 0..hc {
            s += xn[c * h + d] * cpu_sigmoid_f32(up[c * h + d]);
        }
        mixed[d] = s * inv_hc;
    }
    (mixed, inject)
}

pub fn cpu_hc_gr_write(r_streams: &mut [f32], block_out: &[f32], inject: &[f32], hc: usize, h: usize) {
    let inv_hc = 1.0f32 / hc as f32;
    for c in 0..hc {
        let scale = 2.0 * cpu_sigmoid_f32(inject[c] * inv_hc);
        for d in 0..h {
            r_streams[c * h + d] += block_out[d] * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_kv::radix_hybrid_cache::{
        CheckpointKind, DeltaNetLayerSnapshot, DeltaNetStateSnapshot, HybridCheckpoint,
        HybridRadixCache, HybridRadixConfig, KvBlockHandle, KvBlockRefs,
    };

    #[test]
    fn test_moe_router_topk_softmax_tiebreak_and_renorm_clamp() {
        // 1. Tie-breaking picks lower expert index when logits are identical.
        let mut logits = vec![-2.0f32; 256];
        logits[42] = 5.0;
        logits[7] = 5.0;
        logits[200] = 5.0;
        logits[12] = 4.0;
        let (ids, wts) = cpu_moe_router_topk_softmax(&logits, 4, true);
        assert_eq!(ids, vec![7, 42, 200, 12]);
        let sum: f32 = wts.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "renorm sum={sum}");
        assert!((wts[0] - wts[1]).abs() < 1e-6 && (wts[1] - wts[2]).abs() < 1e-6);
        assert!(wts[2] > wts[3]);

        // 2. Non-renorm returns raw softmax probabilities.
        let (ids_nr, wts_nr) = cpu_moe_router_topk_softmax(&logits, 8, false);
        assert_eq!(&ids_nr[..4], &[7, 42, 200, 12]);
        let raw_sum: f32 = wts_nr.iter().sum();
        assert!(raw_sum > 0.9 && raw_sum <= 1.0);

        // 3. Lower clamp 2^-14 prevents division-by-zero blowup on tiny selected mass.
        let tiny_logits = vec![-1000.0f32; 64];
        let (ids_t, wts_t) = cpu_moe_router_topk_softmax(&tiny_logits, 8, true);
        assert_eq!(ids_t, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(wts_t.iter().all(|w| w.is_finite() && *w > 0.0));
    }

    #[test]
    fn test_moe_indexed_experts_and_shared_gate_tp4_exact_parity() {
        let h = 64usize;
        let ff = 128usize; // TP=4 -> 32 per rank
        let sh_ff = 64usize; // TP=4 -> 16 per rank
        let n_exp = 16usize;
        let top_k = 4usize;

        let x: Vec<f32> = (0..h).map(|i| ((i * 19 + 3) % 31) as f32 * 0.04 - 0.5).collect();
        let router_w: Vec<f32> = (0..n_exp * h)
            .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.03)
            .collect();
        let router_logits: Vec<f32> = (0..n_exp)
            .map(|e| (0..h).map(|c| router_w[e * h + c] * x[c]).sum())
            .collect();
        let (ids, weights) = cpu_moe_router_topk_softmax(&router_logits, top_k, true);

        let w_gate: Vec<f32> = (0..n_exp * ff * h)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let w_up: Vec<f32> = (0..n_exp * ff * h)
            .map(|i| (((i * 23 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let w_down: Vec<f32> = (0..n_exp * h * ff)
            .map(|i| (((i * 31 + 13) % 43) as f32 - 21.0) * 0.02)
            .collect();

        let sh_gate_w: Vec<f32> = (0..sh_ff * h)
            .map(|i| (((i * 13 + 1) % 29) as f32 - 14.0) * 0.02)
            .collect();
        let sh_up_w: Vec<f32> = (0..sh_ff * h)
            .map(|i| (((i * 7 + 9) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let sh_down_w: Vec<f32> = (0..h * sh_ff)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.02)
            .collect();
        let sh_gate_inp: Vec<f32> = (0..h)
            .map(|i| (((i * 5 + 2) % 17) as f32 - 8.0) * 0.05)
            .collect();

        // TP=1 ground truth
        let routed_tp1 =
            cpu_moe_experts_forward_slice(&x, &ids, &weights, &w_gate, &w_up, &w_down, h, ff, 0, ff);
        let shared_tp1 = cpu_moe_experts_forward_slice(
            &x,
            &[0],
            &[1.0],
            &sh_gate_w,
            &sh_up_w,
            &sh_down_w,
            h,
            sh_ff,
            0,
            sh_ff,
        );
        let full_tp1 =
            cpu_moe_shared_expert_gate_add(&x, Some(&sh_gate_inp), &shared_tp1, &routed_tp1);

        // TP=4 sharded across 4 ranks with 1 AllReduce after local gated combine
        let mut partials = Vec::new();
        for r in 0..4usize {
            let routed_r = cpu_moe_experts_forward_slice(
                &x,
                &ids,
                &weights,
                &w_gate,
                &w_up,
                &w_down,
                h,
                ff,
                r * (ff / 4),
                (r + 1) * (ff / 4),
            );
            let shared_r = cpu_moe_experts_forward_slice(
                &x,
                &[0],
                &[1.0],
                &sh_gate_w,
                &sh_up_w,
                &sh_down_w,
                h,
                sh_ff,
                r * (sh_ff / 4),
                (r + 1) * (sh_ff / 4),
            );
            let local_out =
                cpu_moe_shared_expert_gate_add(&x, Some(&sh_gate_inp), &shared_r, &routed_r);
            partials.push(local_out);
        }
        // Canonical pairwise tree `(p0 + p1) + (p2 + p3)` matching `emit_gpu_ar_f32_sum_sm70(4)`!
        let mut full_tp4 = vec![0.0f32; h];
        for i in 0..h {
            full_tp4[i] = (partials[0][i] + partials[1][i]) + (partials[2][i] + partials[3][i]);
        }

        let max_err = full_tp1
            .iter()
            .zip(&full_tp4)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "TP=1 vs TP=4 MoE + shared expert parity failed: max_err={max_err:.3e}"
        );
    }

    #[test]
    fn test_qwen4exp_hyper_connections_read_write_invariants() {
        let hc = 4usize;
        let h = 32usize;
        let lr = 16usize;
        let emb: Vec<f32> = (0..h).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let mut r = vec![0.0f32; hc * h];
        for c in 0..hc {
            r[c * h..(c + 1) * h].copy_from_slice(&emb);
        }
        let hc_norm = vec![1.0f32; hc * h];
        let w_down: Vec<f32> = (0..lr * hc * h).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
        let w_inject = vec![0.0f32; hc * hc * h]; // inject=0 -> 2 * sigmoid(0) = 1.0!
        let w_up = vec![0.0f32; hc * h * lr]; // sigmoid(0) = 0.5 -> mixed = 0.5 * rmsnorm(emb)

        let (mixed, inject) = cpu_hc_gr_read(&r, &hc_norm, &w_down, &w_inject, &w_up, hc, h, lr, 1e-6);
        assert!(inject.iter().all(|&v| v.abs() < 1e-6));
        let ss: f32 = emb.iter().map(|&v| v * v).sum();
        let rstd = 1.0 / (ss / h as f32 + 1e-6).sqrt();
        for d in 0..h {
            let want = 0.5 * emb[d] * rstd;
            assert!((mixed[d] - want).abs() < 1e-5, "d={d} got={} want={want}", mixed[d]);
        }

        let blk = vec![1.5f32; h];
        cpu_hc_gr_write(&mut r, &blk, &inject, hc, h);
        for c in 0..hc {
            for d in 0..h {
                assert!((r[c * h + d] - (emb[d] + 1.5)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_qwen35moe_hybrid_radix_cache_checkpoint_and_restore() {
        let mut cache = HybridRadixCache::new(HybridRadixConfig {
            max_bytes: 64 * 1024 * 1024,
            checkpoint_interval: 16,
            max_checkpoints_per_branch: 4,
        });
        let sys_tokens: Vec<u32> = (100..132).collect();
        let dn = Arc::new(DeltaNetStateSnapshot::new(vec![DeltaNetLayerSnapshot::new(
            vec![1.0; 16],
            vec![2.0; 32],
        )]));
        let kv = KvBlockRefs::new(vec![Arc::new(KvBlockHandle::new(1, 32, 4096))]);
        let ckpt = HybridCheckpoint::new(
            sys_tokens.len(),
            CheckpointKind::PinnedRoot,
            true,
            dn,
            kv,
        );
        cache.insert_checkpoint(&sys_tokens, ckpt);

        let mut query = sys_tokens.clone();
        query.extend_from_slice(&[500, 501, 502]);
        let hit = cache.match_longest_restorable(&query);
        assert_eq!(hit.restored_tokens, 32);
        assert_eq!(hit.delta_tokens, 3);
        assert!(hit.checkpoint.is_some());
    }
}
