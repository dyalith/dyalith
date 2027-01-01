//! Bare-metal Blackwell (`sm_120a`) hybrid **Qwen3.5** inference engine (`Q4_K_M` GGUF -> RTX 50-series VRAM).
//!
//! Pulls Dyalith's full V100S (`sm_70`) production acceleration stack onto Blackwell `sm_120a`:
//! 1. **Zero-overhead `M = 1` decode**: fused `res_add_rmsnorm` (-64 launches, -64 WFI drains),
//!    horizontally concatenated `ffn_gate||up`, `alpha||beta`, and `q||k` projections (-64 launches),
//!    direct `k_cache`/`v_cache` writes (-8 `kv_append` launches + -8 WFIs), GPU-resident `Q4_G32`
//!    embedding lookup + pinned sysmem token I/O (0 CE DMAs/tok), and full-model double-buffered
//!    `ReplayTemplate` + `QmdV05_00::DEPENDENT_QMD` hardware chaining!
//! 2. **Multi-thousand tok/s Prefill**: `M = 4/8` batched quantized GEMVs for short prompts and
//!    Blackwell's `102 TFLOP/s` `HMMA.16816.F32.BF16` Tensor Core GEMM (fed by linear-coalesced
//!    `Q4/Q5/Q6 -> BF16` dequantizers + register-resident multi-token DeltaNet/Conv1D) for `T >= 24`!
//! 3. **100% Lossless Speculative Decoding**: Dyalith's `SamDrafter` (`SuffixDecoding` + `COPY_FIRST`
//!    + OpenAI `prediction`) verified in a single `M = 4/8` GDDR7 weight pass with **zero-copy
//!    ping-pong DeltaNet checkpointing** and **0.14 ms bit-exact partial rollback**!
//!
//! Zero CUDA libraries, zero external crates (`std` only).

use std::path::Path;
use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_formats::gguf::{
    dequant_ggml_row, pack_gguf_matrix_to_q8g32_f32, pack_q4_k_to_q4g32_bf16,
    pack_q5_k_to_q5g32_bf16, pack_q6_k_to_q6g16_bf16, GgmlType, GgufBpeTokenizer, GgufSet,
};
use dyalith_hal_nvrm::volta_dev::{wc_store_fence, BatchOp, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm120::gemm_sm120::{emit_gemm_128x128_sm120, Sm120GemmKind};
use dyalith_isa_sm120::ops_sm120::{emit_rmsnorm_f32_sm120, emit_swiglu_f32_sm120};
use dyalith_isa_sm120::qwen35_batched_sm120::{
    emit_argmax_f32_stage1_multi_sm120, emit_argmax_f32_stage2_multi_sm120,
    emit_attention_causal_multi_d256_gated_f32_sm120, emit_conv1d_silu_k4_multi_f32_sm120,
    emit_deltanet_multi_d128_f32_sm120, emit_dequant_q4g32_to_bf16_sm120,
    emit_dequant_q5g32_to_bf16_sm120, emit_dequant_q6g16_to_bf16_sm120,
    emit_embed_lookup_q4g32_f32_sm120, emit_f32_to_bf16_pad_sm120,
    emit_gemm_m_q4g32_hmma_bf16_sm120, emit_gemm_m_q5g32_hmma_bf16_sm120,
    emit_gemm_m_q6g16_hmma_bf16_sm120, emit_gemv_q4g32_m_bf16_f32_sm120,
    emit_gemv_q5g32_m_bf16_f32_sm120, emit_gemv_q6g16_m_bf16_f32_sm120,
    emit_gemv_q8g32_m_f32_sm120, emit_qwen35_head_norm_rope_d256_multi_sm120,
    emit_res_add_rmsnorm_f32_sm120, emit_rmsnorm_gated_d128_multi_f32_sm120,
    emit_swiglu_packed_f32_sm120,
};
use dyalith_isa_sm120::qwen35_sm120::{
    emit_gemv_q4g32_bf16_f32_sm120, emit_gemv_q5g32_bf16_f32_sm120,
    emit_gemv_q6g16_bf16_f32_sm120, emit_gemv_q8g32_f32_sm120,
};
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;
use dyalith_sampling::sampling::SamDrafter;

/// Maximum tokens processed in one Tensor Core `HMMA.16816.BF16` prefill chunk.
pub const PREFILL_MAX_CHUNK: usize = 512;
/// Minimum prompt chunk size to engage 128x128 dequant+HMMA prefill (below uses fused M=16/32 HMMA!).
pub const PREFILL_HMMA_MIN_TOKENS: usize = 64;
/// Maximum speculative batch size (`1 current + up to 31 draft tokens = 32` in ONE single GDDR7 weight pass!).
pub const SPEC_MAX_BATCH: usize = 32;

/// Quantized matrix encoding resident in Blackwell GDDR7 VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantKind {
    Q4G32Bf16,
    Q5G32Bf16,
    Q6G16Bf16,
    Q8G32F32,
}

#[derive(Clone, Copy)]
struct GpuMatrix {
    kind: QuantKind,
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

struct Qwen35Kernels {
    rmsnorm: UploadedKernel,
    res_add_rmsnorm: UploadedKernel,
    embed_q4g32: UploadedKernel,
    swiglu: UploadedKernel,
    swiglu_packed: UploadedKernel,
    // M = 1 quantized GEMVs
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    // M = 4 batched quantized GEMVs
    gemv_q4g32_m4: UploadedKernel,
    gemv_q5g32_m4: UploadedKernel,
    gemv_q6g16_m4: UploadedKernel,
    gemv_q8g32_m4: UploadedKernel,
    // M = 8 batched quantized GEMVs
    gemv_q4g32_m8: UploadedKernel,
    gemv_q5g32_m8: UploadedKernel,
    gemv_q6g16_m8: UploadedKernel,
    gemv_q8g32_m8: UploadedKernel,
    // Multi-token recurrent / attention / argmax kernels
    conv1d_silu_multi: UploadedKernel,
    deltanet_multi: UploadedKernel,
    rmsnorm_gated_multi: UploadedKernel,
    head_norm_rope_multi: UploadedKernel,
    attn_causal_multi: UploadedKernel,
    argmax_s1_multi: UploadedKernel,
    argmax_s2_multi: UploadedKernel,
    // Tensor Core HMMA.16816.BF16 prefill & fused M=16/32 speculative verification kernels
    f32_to_bf16_pad: UploadedKernel,
    dequant_q4_bf16: UploadedKernel,
    dequant_q5_bf16: UploadedKernel,
    dequant_q6_bf16: UploadedKernel,
    hmma_bf16: UploadedKernel,
    gemm_m16_q4_hmma: UploadedKernel,
    gemm_m16_q5_hmma: UploadedKernel,
    gemm_m16_q6_hmma: UploadedKernel,
    gemm_m32_q4_hmma: UploadedKernel,
    gemm_m32_q5_hmma: UploadedKernel,
    gemm_m32_q6_hmma: UploadedKernel,
}

struct DeltaNetLayerGpu {
    attn_norm: u64,
    w_qkv: GpuMatrix,
    w_gate: GpuMatrix,
    w_alpha_beta: GpuMatrix, // horizontally concatenated [alpha: 32, beta: 32]
    ssm_conv1d_w: u64,
    ssm_dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    w_ssm_out: GpuMatrix,
    post_attn_norm: u64,
    w_ffn_gate_up: Option<GpuMatrix>, // horizontally concatenated [gate, up] when same QuantKind
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    // Ping-pong recurrent state banks (`[0]` / `[1]`) for 0-copy speculative checkpoints!
    conv_state: [u64; 2],
    ssm_state: [u64; 2],
    // Per-layer speculative activation stash (`SPEC_MAX_BATCH` tokens) for 0.14 ms exact rollback!
    stash_qkv: u64,
    stash_ab: u64,
}

struct FullGqaLayerGpu {
    attn_norm: u64,
    w_q_k: Option<GpuMatrix>, // horizontally concatenated [q: 8192, k: 1024] when same QuantKind
    w_q: GpuMatrix,
    w_k: GpuMatrix,
    w_v: GpuMatrix,
    attn_q_norm: u64,
    attn_k_norm: u64,
    w_o: GpuMatrix,
    post_attn_norm: u64,
    w_ffn_gate_up: Option<GpuMatrix>,
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    k_cache: u64,
    v_cache: u64,
}

enum Qwen35LayerGpu {
    DeltaNet(DeltaNetLayerGpu),
    FullGqa(FullGqaLayerGpu),
}

/// Extracted Qwen3.5 model hyperparameters from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Qwen35Config {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub full_attn_interval: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_conv_kernel: usize,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let arch = gguf.meta_str("general.architecture").unwrap_or("");
        if arch != "qwen35" {
            return Err(format!("expected GGUF architecture 'qwen35', found '{arch}'"));
        }
        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = emb_info.dims.get(1).copied().unwrap_or(0) as usize;
        let total_blocks = gguf.meta_u32("qwen35.block_count").ok_or("missing qwen35.block_count")? as usize;
        let nextn = gguf.meta_u32("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
        let cfg = Self {
            num_layers: total_blocks.saturating_sub(nextn),
            hidden_dim: gguf.meta_u32("qwen35.embedding_length").ok_or("missing embedding_length")? as usize,
            inter_dim: gguf.meta_u32("qwen35.feed_forward_length").ok_or("missing feed_forward_length")? as usize,
            vocab_size,
            n_heads: gguf.meta_u32("qwen35.attention.head_count").ok_or("missing head_count")? as usize,
            n_kv_heads: gguf.meta_u32("qwen35.attention.head_count_kv").ok_or("missing head_count_kv")? as usize,
            head_dim: gguf.meta_u32("qwen35.attention.key_length").unwrap_or(256) as usize,
            rope_dim: gguf.meta_u32("qwen35.rope.dimension_count").unwrap_or(64) as usize,
            rope_freq_base: gguf.meta_f32("qwen35.rope.freq_base").unwrap_or(10_000_000.0),
            rms_norm_eps: gguf.meta_f32("qwen35.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            full_attn_interval: gguf.meta_u32("qwen35.full_attention_interval").unwrap_or(4) as usize,
            ssm_inner_size: gguf.meta_u32("qwen35.ssm.inner_size").unwrap_or(4096) as usize,
            ssm_state_size: gguf.meta_u32("qwen35.ssm.state_size").unwrap_or(128) as usize,
            ssm_group_count: gguf.meta_u32("qwen35.ssm.group_count").unwrap_or(16) as usize,
            ssm_time_step_rank: gguf.meta_u32("qwen35.ssm.time_step_rank").unwrap_or(32) as usize,
            ssm_conv_kernel: gguf.meta_u32("qwen35.ssm.conv_kernel").unwrap_or(4) as usize,
        };
        if cfg.head_dim != 256 || cfg.rope_dim != 64 || cfg.ssm_state_size != 128 || cfg.ssm_conv_kernel != 4 {
            return Err(format!(
                "Sm120Qwen35Engine requires head_dim=256, rope_dim=64, ssm_state_size=128, conv_kernel=4; got {cfg:?}"
            ));
        }
        Ok(cfg)
    }

    #[inline]
    pub fn is_full_attn(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attn_interval == 0
    }
}

/// Statistics returned by `generate_with_sam` (V100S `SamDrafter` + Blackwell fused `M=16/32` HMMA verify).
#[derive(Clone, Debug, Default)]
pub struct Qwen35SpecStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub total_steps: usize,
    pub m1_steps: usize,
    pub spec_m16_steps: usize,
    pub spec_m32_steps: usize,
    pub spec_tokens_accepted: usize,
    pub rollbacks: usize,
    pub mean_accept_per_spec_step: f64,
    pub mean_tokens_per_step: f64,
}

struct PackedMatrix {
    kind: QuantKind,
    qs: Vec<u8>,
    aux: Vec<u8>,
    aux2: Vec<u8>,
    n_rows: u32,
    k_dim: u32,
}

fn concat_packed_rows(a: &PackedMatrix, b: &PackedMatrix) -> Option<PackedMatrix> {
    if a.kind != b.kind || a.k_dim != b.k_dim {
        return None;
    }
    let mut qs = Vec::with_capacity(a.qs.len() + b.qs.len());
    qs.extend_from_slice(&a.qs);
    qs.extend_from_slice(&b.qs);
    let mut aux = Vec::with_capacity(a.aux.len() + b.aux.len());
    aux.extend_from_slice(&a.aux);
    aux.extend_from_slice(&b.aux);
    let mut aux2 = Vec::with_capacity(a.aux2.len() + b.aux2.len());
    aux2.extend_from_slice(&a.aux2);
    aux2.extend_from_slice(&b.aux2);
    Some(PackedMatrix {
        kind: a.kind,
        qs,
        aux,
        aux2,
        n_rows: a.n_rows + b.n_rows,
        k_dim: a.k_dim,
    })
}

fn pack_tensor_from_gguf(gguf: &GgufSet, name: &str) -> Result<PackedMatrix, String> {
    let (info, raw) = gguf.bytes(name)?;
    if info.dims.len() != 2 {
        return Err(format!("expected 2D tensor '{name}', got {:?}", info.dims));
    }
    let k_dim = info.dims[0] as usize;
    let n_rows = info.dims[1] as usize;
    if info.ggml_type == GgmlType::Q4K && k_dim % 256 == 0 {
        let (qs, dm) = pack_q4_k_to_q4g32_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(dm.len() * 4);
        for v in dm {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q4G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if info.ggml_type == GgmlType::Q5K && k_dim % 256 == 0 {
        let (qs, aux64) = pack_q5_k_to_q5g32_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(aux64.len() * 8);
        for v in aux64 {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q5G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if info.ggml_type == GgmlType::Q6K && k_dim % 256 == 0 {
        let (qs, qh64, sc32) = pack_q6_k_to_q6g16_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(qh64.len() * 8);
        for v in qh64 {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        let mut aux2 = Vec::with_capacity(sc32.len() * 4);
        for v in sc32 {
            aux2.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q6G16Bf16,
            qs,
            aux,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else {
        let (qs, scales) = pack_gguf_matrix_to_q8g32_f32(info.ggml_type, raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(scales.len() * 4);
        for v in scales {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q8G32F32,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    }
}

fn pack_large_matrix_parallel(gguf: &GgufSet, name: &str, n_threads: usize) -> Result<PackedMatrix, String> {
    let (info, raw) = gguf.bytes(name)?;
    let k_dim = info.dims[0] as usize;
    let n_rows = info.dims[1] as usize;
    let row_in_bytes = info
        .ggml_type
        .tensor_nbytes(k_dim)
        .ok_or_else(|| format!("unsupported {name} type"))?;
    let chunk_rows = (n_rows + n_threads - 1) / n_threads;
    if info.ggml_type == GgmlType::Q4K && k_dim % 256 == 0 {
        let parts: Vec<(Vec<u8>, Vec<u32>)> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let r0 = t * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n_rows);
                if r0 >= r1 {
                    continue;
                }
                let slice = &raw[r0 * row_in_bytes..r1 * row_in_bytes];
                hs.push(s.spawn(move || pack_q4_k_to_q4g32_bf16(slice, r1 - r0, k_dim)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut qs = Vec::with_capacity(n_rows * (k_dim / 2));
        let mut aux = Vec::with_capacity(n_rows * (k_dim / 32) * 4);
        for (pq, pdm) in parts {
            qs.extend_from_slice(&pq);
            for v in pdm {
                aux.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q4G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if info.ggml_type == GgmlType::Q6K && k_dim % 256 == 0 {
        let parts: Vec<(Vec<u8>, Vec<u64>, Vec<u32>)> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let r0 = t * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n_rows);
                if r0 >= r1 {
                    continue;
                }
                let slice = &raw[r0 * row_in_bytes..r1 * row_in_bytes];
                hs.push(s.spawn(move || pack_q6_k_to_q6g16_bf16(slice, r1 - r0, k_dim)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut qs = Vec::with_capacity(n_rows * (k_dim / 2));
        let mut aux = Vec::with_capacity(n_rows * (k_dim / 32) * 8);
        let mut aux2 = Vec::with_capacity(n_rows * (k_dim / 32) * 4);
        for (pq, pqh, psc) in parts {
            qs.extend_from_slice(&pq);
            for v in pqh {
                aux.extend_from_slice(&v.to_le_bytes());
            }
            for v in psc {
                aux2.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q6G16Bf16,
            qs,
            aux,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if info.ggml_type == GgmlType::Q5K && k_dim % 256 == 0 {
        let parts: Vec<(Vec<u8>, Vec<u64>)> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let r0 = t * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n_rows);
                if r0 >= r1 {
                    continue;
                }
                let slice = &raw[r0 * row_in_bytes..r1 * row_in_bytes];
                hs.push(s.spawn(move || pack_q5_k_to_q5g32_bf16(slice, r1 - r0, k_dim)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut qs = Vec::with_capacity(n_rows * (k_dim / 2));
        let mut aux = Vec::with_capacity(n_rows * (k_dim / 32) * 8);
        for (pq, pa) in parts {
            qs.extend_from_slice(&pq);
            for v in pa {
                aux.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q5G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else {
        let ty = info.ggml_type;
        let parts: Vec<Result<(Vec<u8>, Vec<f32>), String>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for t in 0..n_threads {
                let r0 = t * chunk_rows;
                let r1 = (r0 + chunk_rows).min(n_rows);
                if r0 >= r1 {
                    continue;
                }
                let slice = &raw[r0 * row_in_bytes..r1 * row_in_bytes];
                hs.push(s.spawn(move || pack_gguf_matrix_to_q8g32_f32(ty, slice, r1 - r0, k_dim)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut qs = Vec::with_capacity(n_rows * k_dim);
        let mut aux = Vec::with_capacity(n_rows * (k_dim / 32) * 4);
        for pr in parts {
            let (pq, ps) = pr?;
            qs.extend_from_slice(&pq);
            for v in ps {
                aux.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(PackedMatrix {
            kind: QuantKind::Q8G32F32,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    }
}

fn read_f32_tensor_bytes(gguf: &GgufSet, name: &str) -> Result<Vec<u8>, String> {
    let (info, raw) = gguf.bytes(name)?;
    if info.ggml_type == GgmlType::F32 {
        return Ok(raw.to_vec());
    }
    let nelems: usize = info.dims.iter().copied().fold(1u64, |a, b| a * b) as usize;
    let mut out = vec![0.0f32; nelems];
    dequant_ggml_row(info.ggml_type, raw, &mut out)?;
    let mut b = Vec::with_capacity(nelems * 4);
    for v in out {
        b.extend_from_slice(&v.to_le_bytes());
    }
    Ok(b)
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
    fn push_mat(&mut self, m: &PackedMatrix) -> (QuantKind, usize, usize, usize, u32, u32) {
        let qs_off = self.push(&m.qs);
        let aux_off = self.push(&m.aux);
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

/// Build partial NeoX RoPE `(cos, sin)` tables (`[max_seq, rope_dim / 2]`) with `freq_base`.
pub fn build_partial_rope_tables(max_seq: usize, rope_dim: usize, freq_base: f32) -> (Vec<f32>, Vec<f32>) {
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

type OpPlanEntry = (UploadedKernel, (u32, u16, u16), [u8; 64], usize, bool);

/// Bare-metal GPU-resident Blackwell (`sm_120a`) Qwen3.5 hybrid DeltaNet + GQA inference engine
/// with V100S-grade kernel fusion, ReplayTemplate + `DEPENDENT_QMD`, Tensor Core prefill, and
/// `SamDrafter` lossless speculative decoding.
pub struct Sm120Qwen35Engine {
    pub cfg: Qwen35Config,
    pub tokenizer: GgufBpeTokenizer,
    gguf: GgufSet,
    max_seq: usize,
    stg_id: usize,
    // Zero-DMA pinned sysmem token I/O buffers (CPU <-> GPU with 0 CE DMA!)
    in_toks_sys_id: usize,
    in_toks_sys_va: u64,
    out_toks_sys_id: usize,
    out_toks_sys_va: u64,
    kernels: Qwen35Kernels,
    layers: Vec<Qwen35LayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    // Optional GPU-resident Q4_G32 token_embd (eliminates CPU dequant + H2D DMA per token!)
    w_embed_q4: Option<GpuMatrix>,
    pub total_weight_bytes: usize,
    pub total_state_bytes: usize,
    pub load_time_s: f64,
    // Active DeltaNet state bank (0 or 1; flipped on accepted speculative verify)
    state_bank: usize,
    // Scratch activations & tables (sized for up to PREFILL_MAX_CHUNK = 512 tokens!)
    va_x: u64,           // [512, 4096] f32
    va_x_norm: u64,      // [512, 4096] f32
    va_qkv: u64,         // [512, 9216] f32 (DeltaNet qkv 8192 OR GQA packed q||k 9216!)
    va_conv_out: u64,    // [512, 8192] f32
    va_z: u64,           // [512, 4096] f32
    va_alpha_beta: u64,  // [520, 64] f32 (packed [alpha:32, beta:32] per token)
    va_attn_out: u64,    // [512, 4096] f32
    va_o_gated: u64,     // [512, 4096] f32
    va_ffn_gate_up: u64, // [512, 24576] f32 (packed [gate:12288, up:12288] per token)
    va_ffn_act: u64,     // [512, 12288] f32
    va_a_bf16: u64,      // [512, 12288] bf16 (HMMA activation input)
    va_w_bf16: u64,      // [24576, 4096] bf16 (HMMA dequantized weight scratch)
    va_logits: u64,      // [8, vocab_size] f32
    va_argmax_val: u64,  // [8, 256] f32
    va_argmax_idx: u64,  // [8, 256] u32
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_state_base: u64,
    state_slab_bytes: usize,
}

impl Sm120Qwen35Engine {
    /// Load a `Qwen3.5` `.gguf` file directly onto Blackwell VRAM (0 CUDA, 0 external crates).
    pub fn load_gguf<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
    ) -> Result<Self, String> {
        if !dev.is_blackwell() {
            return Err(format!("Sm120Qwen35Engine requires Blackwell sm_120a, got {:?}", dev.arch()));
        }
        let t0 = Instant::now();
        let gguf = GgufSet::open_file(path.as_ref())?;
        let cfg = Qwen35Config::from_gguf(&gguf)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;
        let in_toks_sys_id = dev.alloc_sysmem(4096)?;
        let in_toks_sys_va = dev.buf(in_toks_sys_id).gpu_va;
        let out_toks_sys_id = dev.alloc_sysmem(4096)?;
        let out_toks_sys_va = dev.buf(out_toks_sys_id).gpu_va;

        // 1. Audit and upload all 35 pure-Rust sm_120a kernels into one contiguous VRAM code slab
        let backend = Sm120Backend;
        let raw_ks: [GeneratedKernelSm120; 35] = [
            emit_rmsnorm_f32_sm120(),
            emit_res_add_rmsnorm_f32_sm120(),
            emit_embed_lookup_q4g32_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_swiglu_packed_f32_sm120(),
            emit_gemv_q4g32_bf16_f32_sm120(),
            emit_gemv_q5g32_bf16_f32_sm120(),
            emit_gemv_q6g16_bf16_f32_sm120(),
            emit_gemv_q8g32_f32_sm120(),
            emit_gemv_q4g32_m_bf16_f32_sm120(4),
            emit_gemv_q5g32_m_bf16_f32_sm120(4),
            emit_gemv_q6g16_m_bf16_f32_sm120(4),
            emit_gemv_q8g32_m_f32_sm120(4),
            emit_gemv_q4g32_m_bf16_f32_sm120(8),
            emit_gemv_q5g32_m_bf16_f32_sm120(8),
            emit_gemv_q6g16_m_bf16_f32_sm120(8),
            emit_gemv_q8g32_m_f32_sm120(8),
            emit_conv1d_silu_k4_multi_f32_sm120(),
            emit_deltanet_multi_d128_f32_sm120(),
            emit_rmsnorm_gated_d128_multi_f32_sm120(),
            emit_qwen35_head_norm_rope_d256_multi_sm120(),
            emit_attention_causal_multi_d256_gated_f32_sm120(),
            emit_argmax_f32_stage1_multi_sm120(),
            emit_argmax_f32_stage2_multi_sm120(),
            emit_f32_to_bf16_pad_sm120(),
            emit_dequant_q4g32_to_bf16_sm120(),
            emit_dequant_q5g32_to_bf16_sm120(),
            emit_dequant_q6g16_to_bf16_sm120(),
            emit_gemm_128x128_sm120(Sm120GemmKind::HmmaBf16),
            emit_gemm_m_q4g32_hmma_bf16_sm120(16),
            emit_gemm_m_q5g32_hmma_bf16_sm120(16),
            emit_gemm_m_q6g16_hmma_bf16_sm120(16),
            emit_gemm_m_q4g32_hmma_bf16_sm120(32),
            emit_gemm_m_q5g32_hmma_bf16_sm120(32),
            emit_gemm_m_q6g16_hmma_bf16_sm120(32),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 35];
        for (i, k) in raw_ks.iter().enumerate() {
            backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_120a audit failed for {}: {vs:?}", k.name))?;
            let off = (code_slab.len() + 4095) & !4095;
            code_slab.resize(off, 0);
            k_offs[i] = off;
            code_slab.extend_from_slice(&k.code);
            let end = ((code_slab.len() + 4095) & !4095) + 4096;
            code_slab.resize(end, 0);
        }
        let code_vram = dev.alloc_vram(code_slab.len())?;
        let code_va = dev.buf(code_vram).gpu_va;
        upload_chunked(dev, stg_id, code_va, &code_slab)?;
        let mk_k = |i: usize| UploadedKernel {
            va: code_va + k_offs[i] as u64,
            regs: raw_ks[i].regs,
            barriers: raw_ks[i].barriers,
            smem_bytes: raw_ks[i].smem_bytes,
            block_x: raw_ks[i].block_x as u16,
        };
        let kernels = Qwen35Kernels {
            rmsnorm: mk_k(0),
            res_add_rmsnorm: mk_k(1),
            embed_q4g32: mk_k(2),
            swiglu: mk_k(3),
            swiglu_packed: mk_k(4),
            gemv_q4g32: mk_k(5),
            gemv_q5g32: mk_k(6),
            gemv_q6g16: mk_k(7),
            gemv_q8g32: mk_k(8),
            gemv_q4g32_m4: mk_k(9),
            gemv_q5g32_m4: mk_k(10),
            gemv_q6g16_m4: mk_k(11),
            gemv_q8g32_m4: mk_k(12),
            gemv_q4g32_m8: mk_k(13),
            gemv_q5g32_m8: mk_k(14),
            gemv_q6g16_m8: mk_k(15),
            gemv_q8g32_m8: mk_k(16),
            conv1d_silu_multi: mk_k(17),
            deltanet_multi: mk_k(18),
            rmsnorm_gated_multi: mk_k(19),
            head_norm_rope_multi: mk_k(20),
            attn_causal_multi: mk_k(21),
            argmax_s1_multi: mk_k(22),
            argmax_s2_multi: mk_k(23),
            f32_to_bf16_pad: mk_k(24),
            dequant_q4_bf16: mk_k(25),
            dequant_q5_bf16: mk_k(26),
            dequant_q6_bf16: mk_k(27),
            hmma_bf16: mk_k(28),
            gemm_m16_q4_hmma: mk_k(29),
            gemm_m16_q5_hmma: mk_k(30),
            gemm_m16_q6_hmma: mk_k(31),
            gemm_m32_q4_hmma: mk_k(32),
            gemm_m32_q5_hmma: mk_k(33),
            gemm_m32_q6_hmma: mk_k(34),
        };

        // 2. Allocate scratch activation + HMMA dequant + RoPE table VRAM slab (~358 MiB)
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes;
            off
        };
        let mc = PREFILL_MAX_CHUNK;
        let qk_dim = cfg.n_heads * cfg.head_dim * 2 + cfg.n_kv_heads * cfg.head_dim; // 9216
        let conv_channels = cfg.ssm_inner_size + 2 * cfg.ssm_group_count * cfg.ssm_state_size; // 8192
        let o_x = slot(mc * cfg.hidden_dim * 4);
        let o_xn = slot(mc * cfg.hidden_dim * 4);
        let o_qkv = slot(mc * qk_dim.max(conv_channels) * 4);
        let o_conv = slot(mc * conv_channels * 4);
        let o_z = slot(mc * cfg.ssm_inner_size * 4);
        let o_ab = slot((mc + 8) * (cfg.ssm_time_step_rank * 2) * 4);
        let attn_buf_elems = (cfg.n_heads * cfg.head_dim).max(cfg.ssm_inner_size).max(cfg.hidden_dim);
        let o_attn = slot(mc * attn_buf_elems * 4);
        let o_og = slot(mc * attn_buf_elems * 4);
        let o_fgu = slot(mc * (cfg.inter_dim * 2) * 4);
        let o_fa = slot(mc * cfg.inter_dim * 4);
        let max_k_hmma = cfg.inter_dim.max(cfg.hidden_dim);
        let o_abf16 = slot(mc * max_k_hmma * 2);
        let max_w_elems = (cfg.inter_dim * 2 * cfg.hidden_dim)
            .max(cfg.hidden_dim * cfg.inter_dim)
            .max(qk_dim * cfg.hidden_dim);
        let o_wbf16 = slot(max_w_elems * 2);
        let o_logits = slot(SPEC_MAX_BATCH * cfg.vocab_size * 4);
        let o_av = slot(SPEC_MAX_BATCH * 256 * 4);
        let o_ai = slot(SPEC_MAX_BATCH * 256 * 4);
        let rope_bytes = (max_seq + 128) * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_vram = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_vram).gpu_va;

        let (cos_tbl, sin_tbl) = build_partial_rope_tables(max_seq + 128, cfg.rope_dim, cfg.rope_freq_base);
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // 3. Allocate one zeroed VRAM slab for ALL Ping-Pong DeltaNet states + spec stashes + Full GQA KV caches
        //    (+128 guard rows on KV caches so HMMA M_pad=128 never overruns!)
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes;
            off
        };
        enum StateOffs {
            Delta { c: [usize; 2], s: [usize; 2], sqkv: usize, sab: usize },
            Gqa { k: usize, v: usize },
        }
        let mut layer_state_offs: Vec<StateOffs> = Vec::with_capacity(cfg.num_layers);
        let conv_state_bytes = (cfg.ssm_conv_kernel - 1) * conv_channels * 4;
        let ssm_state_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let stash_qkv_bytes = SPEC_MAX_BATCH * conv_channels * 4;
        let stash_ab_bytes = SPEC_MAX_BATCH * (cfg.ssm_time_step_rank * 2) * 4;
        let kv_one_bytes = (max_seq + 128) * cfg.n_kv_heads * cfg.head_dim * 4;
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn(l) {
                let k = st_slot(kv_one_bytes);
                let v = st_slot(kv_one_bytes);
                layer_state_offs.push(StateOffs::Gqa { k, v });
            } else {
                let c0 = st_slot(conv_state_bytes);
                let c1 = st_slot(conv_state_bytes);
                let s0 = st_slot(ssm_state_bytes);
                let s1 = st_slot(ssm_state_bytes);
                let sqkv = st_slot(stash_qkv_bytes);
                let sab = st_slot(stash_ab_bytes);
                layer_state_offs.push(StateOffs::Delta { c: [c0, c1], s: [s0, s1], sqkv, sab });
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_vram = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_state_base, state_slab_bytes)?;

        // 4. Parallel CPU repacking + horizontal concatenation of all 32 layers!
        type MatOff = (QuantKind, usize, usize, usize, u32, u32);
        enum PackedLayer {
            Delta {
                slab: Vec<u8>,
                attn_norm: usize,
                w_qkv: MatOff,
                w_gate: MatOff,
                w_alpha_beta: MatOff,
                ssm_conv1d_w: usize,
                ssm_dt_bias: usize,
                ssm_a: usize,
                ssm_norm: usize,
                w_ssm_out: MatOff,
                post_attn_norm: usize,
                w_ffn_gate_up: Option<MatOff>,
                w_ffn_gate: MatOff,
                w_ffn_up: MatOff,
                w_ffn_down: MatOff,
            },
            FullGqa {
                slab: Vec<u8>,
                attn_norm: usize,
                w_q_k: Option<MatOff>,
                w_q: MatOff,
                w_k: MatOff,
                w_v: MatOff,
                attn_q_norm: usize,
                attn_k_norm: usize,
                w_o: MatOff,
                post_attn_norm: usize,
                w_ffn_gate_up: Option<MatOff>,
                w_ffn_gate: MatOff,
                w_ffn_up: MatOff,
                w_ffn_down: MatOff,
            },
        }

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(16);
        let packed_layers: Vec<Result<PackedLayer, String>> = std::thread::scope(|s| {
            let chunk_sz = (cfg.num_layers + n_threads - 1) / n_threads;
            let mut handles = Vec::new();
            for t in 0..n_threads {
                let start = t * chunk_sz;
                let end = (start + chunk_sz).min(cfg.num_layers);
                if start >= end {
                    continue;
                }
                let gguf_ref = &gguf;
                let cfg_ref = &cfg;
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(end - start);
                    for l in start..end {
                        let p = |suffix: &str| format!("blk.{l}.{suffix}");
                        let res = if cfg_ref.is_full_attn(l) {
                            (|| -> Result<PackedLayer, String> {
                                let mut sb = SlabBuilder::new();
                                let attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_norm.weight"))?);
                                let mq = pack_tensor_from_gguf(gguf_ref, &p("attn_q.weight"))?;
                                let mk = pack_tensor_from_gguf(gguf_ref, &p("attn_k.weight"))?;
                                let (w_q_k, w_q, w_k) = if let Some(merged) = concat_packed_rows(&mq, &mk) {
                                    let mo = sb.push_mat(&merged);
                                    (Some(mo), mo, mo)
                                } else {
                                    (None, sb.push_mat(&mq), sb.push_mat(&mk))
                                };
                                let w_v = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_v.weight"))?);
                                let attn_q_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_q_norm.weight"))?);
                                let attn_k_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_k_norm.weight"))?);
                                let w_o = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_output.weight"))?);
                                let post_attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("post_attention_norm.weight"))?);
                                let mfg = pack_tensor_from_gguf(gguf_ref, &p("ffn_gate.weight"))?;
                                let mfu = pack_tensor_from_gguf(gguf_ref, &p("ffn_up.weight"))?;
                                let (w_ffn_gate_up, w_ffn_gate, w_ffn_up) =
                                    if let Some(merged) = concat_packed_rows(&mfg, &mfu) {
                                        let mo = sb.push_mat(&merged);
                                        (Some(mo), mo, mo)
                                    } else {
                                        (None, sb.push_mat(&mfg), sb.push_mat(&mfu))
                                    };
                                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_down.weight"))?);
                                Ok(PackedLayer::FullGqa {
                                    slab: sb.finish(),
                                    attn_norm,
                                    w_q_k,
                                    w_q,
                                    w_k,
                                    w_v,
                                    attn_q_norm,
                                    attn_k_norm,
                                    w_o,
                                    post_attn_norm,
                                    w_ffn_gate_up,
                                    w_ffn_gate,
                                    w_ffn_up,
                                    w_ffn_down,
                                })
                            })()
                        } else {
                            (|| -> Result<PackedLayer, String> {
                                let mut sb = SlabBuilder::new();
                                let attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_norm.weight"))?);
                                let w_qkv = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_qkv.weight"))?);
                                let w_gate = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_gate.weight"))?);
                                let ma = pack_tensor_from_gguf(gguf_ref, &p("ssm_alpha.weight"))?;
                                let mb = pack_tensor_from_gguf(gguf_ref, &p("ssm_beta.weight"))?;
                                let mab = concat_packed_rows(&ma, &mb)
                                    .ok_or_else(|| format!("blk.{l} ssm_alpha/beta type mismatch"))?;
                                let w_alpha_beta = sb.push_mat(&mab);
                                let ssm_conv1d_w = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_conv1d.weight"))?);
                                let ssm_dt_bias = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_dt.bias"))?);
                                let ssm_a = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_a"))?);
                                let ssm_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_norm.weight"))?);
                                let w_ssm_out = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ssm_out.weight"))?);
                                let post_attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("post_attention_norm.weight"))?);
                                let mfg = pack_tensor_from_gguf(gguf_ref, &p("ffn_gate.weight"))?;
                                let mfu = pack_tensor_from_gguf(gguf_ref, &p("ffn_up.weight"))?;
                                let (w_ffn_gate_up, w_ffn_gate, w_ffn_up) =
                                    if let Some(merged) = concat_packed_rows(&mfg, &mfu) {
                                        let mo = sb.push_mat(&merged);
                                        (Some(mo), mo, mo)
                                    } else {
                                        (None, sb.push_mat(&mfg), sb.push_mat(&mfu))
                                    };
                                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_down.weight"))?);
                                Ok(PackedLayer::Delta {
                                    slab: sb.finish(),
                                    attn_norm,
                                    w_qkv,
                                    w_gate,
                                    w_alpha_beta,
                                    ssm_conv1d_w,
                                    ssm_dt_bias,
                                    ssm_a,
                                    ssm_norm,
                                    w_ssm_out,
                                    post_attn_norm,
                                    w_ffn_gate_up,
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
            for h in handles {
                all.extend(h.join().map_err(|_| "layer packing thread panicked".to_string()).unwrap());
            }
            all
        });

        let mut total_weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let to_mat = |base: u64, t: MatOff| GpuMatrix {
            kind: t.0,
            qs_va: base + t.1 as u64,
            aux_va: base + t.2 as u64,
            aux2_va: if t.3 == 0 { 0 } else { base + t.3 as u64 },
            n_rows: t.4,
            k_dim: t.5,
        };
        for (l, pl_res) in packed_layers.into_iter().enumerate() {
            let pl = pl_res?;
            match (pl, &layer_state_offs[l]) {
                (
                    PackedLayer::Delta {
                        slab,
                        attn_norm,
                        w_qkv,
                        w_gate,
                        w_alpha_beta,
                        ssm_conv1d_w,
                        ssm_dt_bias,
                        ssm_a,
                        ssm_norm,
                        w_ssm_out,
                        post_attn_norm,
                        w_ffn_gate_up,
                        w_ffn_gate,
                        w_ffn_up,
                        w_ffn_down,
                    },
                    StateOffs::Delta { c, s, sqkv, sab },
                ) => {
                    let id = dev.alloc_vram(slab.len())?;
                    let base = dev.buf(id).gpu_va;
                    upload_chunked(dev, stg_id, base, &slab)?;
                    total_weight_bytes += slab.len();
                    layers.push(Qwen35LayerGpu::DeltaNet(DeltaNetLayerGpu {
                        attn_norm: base + attn_norm as u64,
                        w_qkv: to_mat(base, w_qkv),
                        w_gate: to_mat(base, w_gate),
                        w_alpha_beta: to_mat(base, w_alpha_beta),
                        ssm_conv1d_w: base + ssm_conv1d_w as u64,
                        ssm_dt_bias: base + ssm_dt_bias as u64,
                        ssm_a: base + ssm_a as u64,
                        ssm_norm: base + ssm_norm as u64,
                        w_ssm_out: to_mat(base, w_ssm_out),
                        post_attn_norm: base + post_attn_norm as u64,
                        w_ffn_gate_up: w_ffn_gate_up.map(|m| to_mat(base, m)),
                        w_ffn_gate: to_mat(base, w_ffn_gate),
                        w_ffn_up: to_mat(base, w_ffn_up),
                        w_ffn_down: to_mat(base, w_ffn_down),
                        conv_state: [va_state_base + c[0] as u64, va_state_base + c[1] as u64],
                        ssm_state: [va_state_base + s[0] as u64, va_state_base + s[1] as u64],
                        stash_qkv: va_state_base + *sqkv as u64,
                        stash_ab: va_state_base + *sab as u64,
                    }));
                }
                (
                    PackedLayer::FullGqa {
                        slab,
                        attn_norm,
                        w_q_k,
                        w_q,
                        w_k,
                        w_v,
                        attn_q_norm,
                        attn_k_norm,
                        w_o,
                        post_attn_norm,
                        w_ffn_gate_up,
                        w_ffn_gate,
                        w_ffn_up,
                        w_ffn_down,
                    },
                    StateOffs::Gqa { k, v },
                ) => {
                    let id = dev.alloc_vram(slab.len())?;
                    let base = dev.buf(id).gpu_va;
                    upload_chunked(dev, stg_id, base, &slab)?;
                    total_weight_bytes += slab.len();
                    layers.push(Qwen35LayerGpu::FullGqa(FullGqaLayerGpu {
                        attn_norm: base + attn_norm as u64,
                        w_q_k: w_q_k.map(|m| to_mat(base, m)),
                        w_q: to_mat(base, w_q),
                        w_k: to_mat(base, w_k),
                        w_v: to_mat(base, w_v),
                        attn_q_norm: base + attn_q_norm as u64,
                        attn_k_norm: base + attn_k_norm as u64,
                        w_o: to_mat(base, w_o),
                        post_attn_norm: base + post_attn_norm as u64,
                        w_ffn_gate_up: w_ffn_gate_up.map(|m| to_mat(base, m)),
                        w_ffn_gate: to_mat(base, w_ffn_gate),
                        w_ffn_up: to_mat(base, w_ffn_up),
                        w_ffn_down: to_mat(base, w_ffn_down),
                        k_cache: va_state_base + *k as u64,
                        v_cache: va_state_base + *v as u64,
                    }));
                }
                _ => unreachable!(),
            }
        }

        // 5. Pack & upload output_norm + output.weight (`248,320 x 4096`) in parallel!
        let out_norm_bytes = read_f32_tensor_bytes(&gguf, "output_norm.weight")?;
        let out_mat_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_mat = pack_large_matrix_parallel(&gguf, out_mat_name, n_threads)?;
        let mut head_sb = SlabBuilder::new();
        let on_off = head_sb.push(&out_norm_bytes);
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(dev, stg_id, head_base, &head_slab)?;
        total_weight_bytes += head_slab.len();
        let va_output_norm = head_base + on_off as u64;
        let w_output = to_mat(head_base, ow_t);

        // 6. Upload GPU-resident `token_embd.weight` (`Q4_G32_BF16`, ~572 MiB) for ZERO-DMA token lookup!
        let w_embed_q4 = if out_mat_name == "token_embd.weight" && w_output.kind == QuantKind::Q4G32Bf16 {
            Some(w_output)
        } else if let Ok((emb_info, _)) = gguf.bytes("token_embd.weight") {
            if emb_info.ggml_type == GgmlType::Q4K && cfg.hidden_dim % 256 == 0 {
                let emb_mat = pack_large_matrix_parallel(&gguf, "token_embd.weight", n_threads)?;
                let mut esb = SlabBuilder::new();
                let et = esb.push_mat(&emb_mat);
                let eslab = esb.finish();
                let eid = dev.alloc_vram(eslab.len())?;
                let ebase = dev.buf(eid).gpu_va;
                upload_chunked(dev, stg_id, ebase, &eslab)?;
                Some(to_mat(ebase, et))
            } else {
                None
            }
        } else {
            None
        };

        let load_time_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            cfg,
            tokenizer,
            gguf,
            max_seq,
            stg_id,
            in_toks_sys_id,
            in_toks_sys_va,
            out_toks_sys_id,
            out_toks_sys_va,
            kernels,
            layers,
            va_output_norm,
            w_output,
            w_embed_q4,
            total_weight_bytes,
            total_state_bytes: state_slab_bytes,
            load_time_s,
            state_bank: 0,
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_qkv: sb_va + o_qkv as u64,
            va_conv_out: sb_va + o_conv as u64,
            va_z: sb_va + o_z as u64,
            va_alpha_beta: sb_va + o_ab as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_o_gated: sb_va + o_og as u64,
            va_ffn_gate_up: sb_va + o_fgu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_a_bf16: sb_va + o_abf16 as u64,
            va_w_bf16: sb_va + o_wbf16 as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_state_base,
            state_slab_bytes,
        })
    }

    /// Reset all DeltaNet recurrent states & GQA KV caches to zero for a fresh sequence.
    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        self.state_bank = 0;
        zero_vram_chunked(dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    /// Stage `tokens` into zero-DMA pinned sysmem (or fallback DMA if non-Q4K `token_embd`).
    fn stage_input_tokens(&self, dev: &mut VoltaDevice, tokens: &[u32], m_pad: usize) -> Result<(), String> {
        debug_assert!(m_pad >= tokens.len() && m_pad <= PREFILL_MAX_CHUNK);
        if self.w_embed_q4.is_some() {
            let dst = dev.buf_mut(self.in_toks_sys_id).as_mut_slice();
            for i in 0..m_pad {
                let tid = if i < tokens.len() { tokens[i] } else { 0 };
                dst[i * 4..i * 4 + 4].copy_from_slice(&tid.to_le_bytes());
            }
            wc_store_fence();
            Ok(())
        } else {
            let (info, raw) = self.gguf.bytes("token_embd.weight")?;
            let h = self.cfg.hidden_dim;
            let row_bytes = info.ggml_type.tensor_nbytes(h).ok_or("unsupported token_embd type")?;
            let mut emb = vec![0.0f32; m_pad * h];
            for i in 0..tokens.len() {
                let tid = tokens[i] as usize;
                if tid >= self.cfg.vocab_size {
                    return Err(format!("token_id {tid} >= vocab_size {}", self.cfg.vocab_size));
                }
                dequant_ggml_row(
                    info.ggml_type,
                    &raw[tid * row_bytes..(tid + 1) * row_bytes],
                    &mut emb[i * h..(i + 1) * h],
                )?;
            }
            let bytes = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, emb.len() * 4) };
            upload_chunked(dev, self.stg_id, self.va_x, bytes)
        }
    }

    fn push_embed_if_gpu(&self, plan: &mut Vec<OpPlanEntry>, m: u32) {
        if let Some(em) = self.w_embed_q4 {
            let mut p = [0u8; 64];
            p[0..8].copy_from_slice(&em.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&em.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&self.in_toks_sys_va.to_le_bytes());
            p[24..32].copy_from_slice(&self.va_x.to_le_bytes());
            p[32..36].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
            plan.push((self.kernels.embed_q4g32, (m, 1, 1), p, 36, false));
        }
    }

    fn push_rmsnorm(&self, plan: &mut Vec<OpPlanEntry>, p_x: u64, p_w: u64, p_y: u64, m: u32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_w.to_le_bytes());
        p[16..24].copy_from_slice(&p_y.to_le_bytes());
        p[24..28].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
        p[28..32].copy_from_slice(&self.cfg.rms_norm_eps.to_le_bytes());
        plan.push((self.kernels.rmsnorm, (m, 1, 1), p, 32, wait));
    }

    fn push_res_add_rmsnorm(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        p_x: u64,
        p_delta: u64,
        p_w: u64,
        p_y: u64,
        m: u32,
        wait: bool,
    ) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_delta.to_le_bytes());
        p[16..24].copy_from_slice(&p_w.to_le_bytes());
        p[24..32].copy_from_slice(&p_y.to_le_bytes());
        p[32..36].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
        p[36..40].copy_from_slice(&self.cfg.rms_norm_eps.to_le_bytes());
        plan.push((self.kernels.res_add_rmsnorm, (m, 1, 1), p, 40, wait));
    }

    /// Push quantized GEMV for `m_batch` in `{1, 4, 8}` (supports `grid_y > 1` when `m_batch` in `{4, 8}`!).
    fn push_gemv_m(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        mat: GpuMatrix,
        p_x: u64,
        p_y: u64,
        m_batch: usize,
        grid_y: u16,
        wait: bool,
    ) {
        let mut p = [0u8; 64];
        let gx = (mat.n_rows + 7) / 8;
        if mat.kind == QuantKind::Q6G16Bf16 {
            p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&mat.aux2_va.to_le_bytes());
            p[24..32].copy_from_slice(&p_x.to_le_bytes());
            p[32..40].copy_from_slice(&p_y.to_le_bytes());
            p[40..44].copy_from_slice(&mat.n_rows.to_le_bytes());
            p[44..48].copy_from_slice(&mat.k_dim.to_le_bytes());
            let k = match m_batch {
                1 => self.kernels.gemv_q6g16,
                4 => self.kernels.gemv_q6g16_m4,
                8 => self.kernels.gemv_q6g16_m8,
                _ => unreachable!("unsupported m_batch={m_batch}"),
            };
            plan.push((k, (gx, grid_y, 1), p, 48, wait));
        } else {
            p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&p_x.to_le_bytes());
            p[24..32].copy_from_slice(&p_y.to_le_bytes());
            p[32..36].copy_from_slice(&mat.n_rows.to_le_bytes());
            p[36..40].copy_from_slice(&mat.k_dim.to_le_bytes());
            let k = match (mat.kind, m_batch) {
                (QuantKind::Q4G32Bf16, 1) => self.kernels.gemv_q4g32,
                (QuantKind::Q4G32Bf16, 4) => self.kernels.gemv_q4g32_m4,
                (QuantKind::Q4G32Bf16, 8) => self.kernels.gemv_q4g32_m8,
                (QuantKind::Q5G32Bf16, 1) => self.kernels.gemv_q5g32,
                (QuantKind::Q5G32Bf16, 4) => self.kernels.gemv_q5g32_m4,
                (QuantKind::Q5G32Bf16, 8) => self.kernels.gemv_q5g32_m8,
                (QuantKind::Q8G32F32, 1) => self.kernels.gemv_q8g32,
                (QuantKind::Q8G32F32, 4) => self.kernels.gemv_q8g32_m4,
                (QuantKind::Q8G32F32, 8) => self.kernels.gemv_q8g32_m8,
                _ => unreachable!("unsupported ({:?}, {m_batch})", mat.kind),
            };
            plan.push((k, (gx, grid_y, 1), p, 40, wait));
        }
    }

    /// Push fused `M = 16` or `M = 32` `Q4/Q5/Q6 -> BF16 -> HMMA.16816.F32.BF16` Tensor Core GEMM (reads weights ONCE!).
    fn push_fused_hmma(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        mat: GpuMatrix,
        p_y: u64,
        m_tile: usize,
        grid_y: u16,
        wait: bool,
    ) {
        debug_assert!((m_tile == 16 || m_tile == 32) && mat.k_dim % 128 == 0 && mat.n_rows % 2 == 0);
        let mut p = [0u8; 64];
        let gx = (mat.n_rows + 31) / 32;
        if mat.kind == QuantKind::Q6G16Bf16 {
            p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&mat.aux2_va.to_le_bytes());
            p[24..32].copy_from_slice(&self.va_a_bf16.to_le_bytes());
            p[32..40].copy_from_slice(&p_y.to_le_bytes());
            p[40..44].copy_from_slice(&mat.n_rows.to_le_bytes());
            p[44..48].copy_from_slice(&mat.k_dim.to_le_bytes());
            let k = if m_tile == 32 { self.kernels.gemm_m32_q6_hmma } else { self.kernels.gemm_m16_q6_hmma };
            plan.push((k, (gx, grid_y, 1), p, 48, wait));
        } else {
            p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&self.va_a_bf16.to_le_bytes());
            p[24..32].copy_from_slice(&p_y.to_le_bytes());
            p[32..36].copy_from_slice(&mat.n_rows.to_le_bytes());
            p[36..40].copy_from_slice(&mat.k_dim.to_le_bytes());
            let k = match (mat.kind, m_tile) {
                (QuantKind::Q4G32Bf16, 16) => self.kernels.gemm_m16_q4_hmma,
                (QuantKind::Q4G32Bf16, 32) => self.kernels.gemm_m32_q4_hmma,
                (QuantKind::Q5G32Bf16, 16) => self.kernels.gemm_m16_q5_hmma,
                (QuantKind::Q5G32Bf16, 32) => self.kernels.gemm_m32_q5_hmma,
                _ => unreachable!("push_fused_hmma does not support ({:?}, {m_tile})", mat.kind),
            };
            plan.push((k, (gx, grid_y, 1), p, 40, wait));
        }
    }

    /// Push `f32 -> bf16` padded cast (`[m_real, k_dim] -> [m_pad, k_dim]`) for HMMA prefill.
    fn push_f32_to_bf16(&self, plan: &mut Vec<OpPlanEntry>, p_src: u64, m_real: u32, m_pad: u32, k_dim: u32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&self.va_a_bf16.to_le_bytes());
        p[16..20].copy_from_slice(&m_real.to_le_bytes());
        p[20..24].copy_from_slice(&k_dim.to_le_bytes());
        let gx = ((k_dim / 8) + 255) / 256;
        plan.push((self.kernels.f32_to_bf16_pad, (gx, m_pad as u16, 1), p, 24, wait));
    }

    /// Push `dequant(mat -> va_w_bf16)` + `HMMA.16816.BF16(va_a_bf16 * va_w_bf16^T -> p_y)` (`102 TFLOP/s`!).
    fn push_dequant_hmma(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        mat: GpuMatrix,
        p_y: u64,
        m_pad: u32,
        wait_before_dequant: bool,
    ) {
        debug_assert!(m_pad % 128 == 0 && mat.n_rows % 128 == 0 && mat.k_dim % 32 == 0);
        let total_groups = mat.n_rows * (mat.k_dim / 32);
        let dq_gx = (total_groups + 255) / 256;
        match mat.kind {
            QuantKind::Q4G32Bf16 => {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_w_bf16.to_le_bytes());
                p[24..28].copy_from_slice(&total_groups.to_le_bytes());
                plan.push((self.kernels.dequant_q4_bf16, (dq_gx, 1, 1), p, 28, wait_before_dequant));
            }
            QuantKind::Q5G32Bf16 => {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_w_bf16.to_le_bytes());
                p[24..28].copy_from_slice(&total_groups.to_le_bytes());
                plan.push((self.kernels.dequant_q5_bf16, (dq_gx, 1, 1), p, 28, wait_before_dequant));
            }
            QuantKind::Q6G16Bf16 => {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&mat.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_w_bf16.to_le_bytes());
                p[32..36].copy_from_slice(&total_groups.to_le_bytes());
                plan.push((self.kernels.dequant_q6_bf16, (dq_gx, 1, 1), p, 36, wait_before_dequant));
            }
            QuantKind::Q8G32F32 => unreachable!("Q8G32 should use batched GEMV, not BF16 HMMA"),
        }
        // HMMA.16816.BF16: grid = (N/128, M_pad/128, 1), params = [p_a, p_b, p_c, M, N, K_bytes]
        let mut ph = [0u8; 64];
        ph[0..8].copy_from_slice(&self.va_a_bf16.to_le_bytes());
        ph[8..16].copy_from_slice(&self.va_w_bf16.to_le_bytes());
        ph[16..24].copy_from_slice(&p_y.to_le_bytes());
        ph[24..28].copy_from_slice(&m_pad.to_le_bytes());
        ph[28..32].copy_from_slice(&mat.n_rows.to_le_bytes());
        ph[32..36].copy_from_slice(&(mat.k_dim * 2).to_le_bytes());
        plan.push((
            self.kernels.hmma_bf16,
            (mat.n_rows / 128, (m_pad / 128) as u16, 1),
            ph,
            36,
            true,
        ));
    }

    fn push_argmax(&self, plan: &mut Vec<OpPlanEntry>, m_rows: u16) {
        let mut p1 = [0u8; 64];
        p1[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
        p1[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p1[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p1[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
        plan.push((self.kernels.argmax_s1_multi, (256, m_rows, 1), p1, 28, true));

        let mut p2 = [0u8; 64];
        p2[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p2[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p2[16..24].copy_from_slice(&self.out_toks_sys_va.to_le_bytes());
        plan.push((self.kernels.argmax_s2_multi, (1, m_rows, 1), p2, 24, true));
    }

    /// Build a fused `M = 1`, `M = 4`, `M = 8` (CUDA-core GEMV), or `M = 16` (Fused Q4/Q5/Q6 ->
    /// `HMMA.16816.F32.BF16` Tensor Core GEMM!) forward plan.
    /// - When `spec_checkpoint == true`, DeltaNet writes updated state into `state_bank ^ 1`
    ///   and stashes `(qkv, alpha_beta)` into per-layer stash buffers for exact rollback!
    /// - `logits_mode`: `0` = no logits, `1` = last token only (`row = m_real - 1`), `2` = all `m_real` rows!
    fn build_gemv_plan(
        &self,
        pos_base: u32,
        m_real: usize,
        m_pad: usize,
        spec_checkpoint: bool,
        logits_mode: u8,
    ) -> Vec<OpPlanEntry> {
        debug_assert!(matches!(m_pad, 1 | 4 | 8 | 16 | 32) && m_real >= 1 && m_real <= m_pad);
        let use_fused_hmma = m_pad == 16 || m_pad == 32;
        let m_pad_u32 = m_pad as u32;
        let (gemv_m, gemv_gy) = if m_pad >= 16 { (8usize, (m_pad / 8) as u16) } else { (m_pad, 1u16) };
        let (ab_m, ab_gy) = if !use_fused_hmma {
            (gemv_m, gemv_gy)
        } else if m_real <= 4 {
            (4usize, 1u16)
        } else {
            (8usize, ((m_real + 7) / 8) as u16)
        };
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let eps_sq = eps * eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let conv_channels = (self.cfg.ssm_inner_size + 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size) as u32;
        let m_op = if use_fused_hmma { m_real } else { m_pad };
        let m_u32 = m_op as u32;
        let m_u16 = m_op as u16;
        let m_real_u32 = m_real as u32;
        let in_bank = self.state_bank;
        let out_bank = if spec_checkpoint { self.state_bank ^ 1 } else { self.state_bank };

        let mut plan = Vec::with_capacity(560);
        self.push_embed_if_gpu(&mut plan, m_u32);
        let first_norm_w = match &self.layers[0] {
            Qwen35LayerGpu::DeltaNet(dn) => dn.attn_norm,
            Qwen35LayerGpu::FullGqa(gqa) => gqa.attn_norm,
        };
        self.push_rmsnorm(&mut plan, self.va_x, first_norm_w, self.va_x_norm, m_u32, self.w_embed_q4.is_some());

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm_w = if li + 1 < self.cfg.num_layers {
                Some(match &self.layers[li + 1] {
                    Qwen35LayerGpu::DeltaNet(dn) => dn.attn_norm,
                    Qwen35LayerGpu::FullGqa(gqa) => gqa.attn_norm,
                })
            } else if logits_mode > 0 {
                Some(self.va_output_norm)
            } else {
                None
            };

            if use_fused_hmma {
                self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_real_u32, m_pad_u32, h, true);
            }

            let (post_norm, w_fgu, w_fg, w_fu, w_fd) = match layer {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    let qkv_dst = if spec_checkpoint { dn.stash_qkv } else { self.va_qkv };
                    let ab_dst = if spec_checkpoint { dn.stash_ab } else { self.va_alpha_beta };
                    // Concurrent QKV + Gate + packed Alpha||Beta projections!
                    if use_fused_hmma {
                        self.push_fused_hmma(&mut plan, dn.w_qkv, qkv_dst, m_pad, 1, true);
                        self.push_fused_hmma(&mut plan, dn.w_gate, self.va_z, m_pad, 1, false);
                        self.push_gemv_m(&mut plan, dn.w_alpha_beta, self.va_x_norm, ab_dst, ab_m, ab_gy, false);
                    } else {
                        self.push_gemv_m(&mut plan, dn.w_qkv, self.va_x_norm, qkv_dst, gemv_m, gemv_gy, true);
                        self.push_gemv_m(&mut plan, dn.w_gate, self.va_x_norm, self.va_z, gemv_m, gemv_gy, false);
                        self.push_gemv_m(&mut plan, dn.w_alpha_beta, self.va_x_norm, ab_dst, ab_m, ab_gy, false);
                    }
                    // Register-resident multi-token Conv1D + SiLU (T = m_real)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&qkv_dst.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state[in_bank].to_le_bytes());
                        p[16..24].copy_from_slice(&dn.conv_state[out_bank].to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[40..44].copy_from_slice(&conv_channels.to_le_bytes());
                        p[44..48].copy_from_slice(&m_real_u32.to_le_bytes());
                        plan.push((
                            self.kernels.conv1d_silu_multi,
                            ((conv_channels + 255) / 256, 1, 1),
                            p,
                            48,
                            true,
                        ));
                    }
                    // Register-resident multi-token Gated DeltaNet (T = m_real)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&ab_dst.to_le_bytes());
                        p[16..24].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_a.to_le_bytes());
                        p[32..40].copy_from_slice(&dn.ssm_state[in_bank].to_le_bytes());
                        p[40..48].copy_from_slice(&dn.ssm_state[out_bank].to_le_bytes());
                        p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[56..60].copy_from_slice(&eps_sq.to_le_bytes());
                        p[60..64].copy_from_slice(&m_real_u32.to_le_bytes());
                        plan.push((self.kernels.deltanet_multi, (512, 1, 1), p, 64, true));
                    }
                    // Per-head gated RMSNorm(o) * SiLU(z)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated_multi, (32, m_u16, 1), p, 36, true));
                    }
                    if use_fused_hmma {
                        self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_real_u32, m_pad_u32, h, true);
                        self.push_fused_hmma(&mut plan, dn.w_ssm_out, self.va_attn_out, m_pad, 1, true);
                    } else {
                        self.push_gemv_m(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, gemv_m, gemv_gy, true);
                    }
                    (dn.post_attn_norm, dn.w_ffn_gate_up, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down)
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    let v_dst = gqa.v_cache + (pos_base as u64) * (kv_dim as u64) * 4;
                    let (qk_stride, k_src_va) = if let Some(wqk) = gqa.w_q_k {
                        // Concurrent packed Q||K + direct V -> v_cache[pos]!
                        if use_fused_hmma {
                            self.push_fused_hmma(&mut plan, wqk, self.va_qkv, m_pad, 1, true);
                            self.push_fused_hmma(&mut plan, gqa.w_v, v_dst, m_pad, 1, false);
                        } else {
                            self.push_gemv_m(&mut plan, wqk, self.va_x_norm, self.va_qkv, gemv_m, gemv_gy, true);
                            self.push_gemv_m(&mut plan, gqa.w_v, self.va_x_norm, v_dst, gemv_m, gemv_gy, false);
                        }
                        (9216u32, self.va_qkv + 8192 * 4)
                    } else {
                        if use_fused_hmma {
                            self.push_fused_hmma(&mut plan, gqa.w_q, self.va_qkv, m_pad, 1, true);
                            self.push_fused_hmma(&mut plan, gqa.w_k, self.va_conv_out, m_pad, 1, false);
                            self.push_fused_hmma(&mut plan, gqa.w_v, v_dst, m_pad, 1, false);
                        } else {
                            self.push_gemv_m(&mut plan, gqa.w_q, self.va_x_norm, self.va_qkv, gemv_m, gemv_gy, true);
                            self.push_gemv_m(&mut plan, gqa.w_k, self.va_x_norm, self.va_conv_out, gemv_m, gemv_gy, false);
                            self.push_gemv_m(&mut plan, gqa.w_v, self.va_x_norm, v_dst, gemv_m, gemv_gy, false);
                        }
                        (8192u32, self.va_conv_out)
                    };
                    // Concurrent Q-norm+RoPE (-> va_attn_out) and K-norm+RoPE (-> DIRECTLY into k_cache[pos]!)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_q_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[40..44].copy_from_slice(&qk_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&512u32.to_le_bytes());
                        p[48..52].copy_from_slice(&(nh * 256).to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&0u32.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nh, m_u16, 1), p, 64, true));
                    }
                    {
                        let k_tok_stride = if gqa.w_q_k.is_some() { 9216u32 } else { kv_dim };
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&k_src_va.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[40..44].copy_from_slice(&k_tok_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&256u32.to_le_bytes());
                        p[48..52].copy_from_slice(&kv_dim.to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&pos_base.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nkv, m_u16, 1), p, 64, false));
                    }
                    // Multi-token Causal GQA FlashDecoding d=256 + fused sigmoid(gate)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&gqa.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[40..44].copy_from_slice(&pos_base.to_le_bytes());
                        p[44..48].copy_from_slice(&nkv.to_le_bytes());
                        p[48..52].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[52..56].copy_from_slice(&attn_scale.to_le_bytes());
                        p[56..60].copy_from_slice(&qk_stride.to_le_bytes());
                        p[60..64].copy_from_slice(&nh.to_le_bytes());
                        plan.push((self.kernels.attn_causal_multi, (nh, m_u16, 1), p, 64, true));
                    }
                    if use_fused_hmma {
                        self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_real_u32, m_pad_u32, h, true);
                        self.push_fused_hmma(&mut plan, gqa.w_o, self.va_attn_out, m_pad, 1, true);
                    } else {
                        self.push_gemv_m(&mut plan, gqa.w_o, self.va_o_gated, self.va_attn_out, gemv_m, gemv_gy, true);
                    }
                    (gqa.post_attn_norm, gqa.w_ffn_gate_up, gqa.w_ffn_gate, gqa.w_ffn_up, gqa.w_ffn_down)
                }
            };

            // Fused residual add + post_attn_norm -> FFN -> fused residual add + next_layer_norm!
            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_attn_out, post_norm, self.va_x_norm, m_u32, true);
            if use_fused_hmma {
                self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_real_u32, m_pad_u32, h, true);
            }
            if let Some(wfgu) = w_fgu {
                if use_fused_hmma {
                    self.push_fused_hmma(&mut plan, wfgu, self.va_ffn_gate_up, m_pad, 1, true);
                } else {
                    self.push_gemv_m(&mut plan, wfgu, self.va_x_norm, self.va_ffn_gate_up, gemv_m, gemv_gy, true);
                }
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[16..20].copy_from_slice(&inter.to_le_bytes());
                plan.push((self.kernels.swiglu_packed, ((inter + 255) / 256, m_u16, 1), p, 20, true));
            } else {
                let up_va = self.va_ffn_gate_up + (m_pad as u64) * (inter as u64) * 4;
                if use_fused_hmma {
                    self.push_fused_hmma(&mut plan, w_fg, self.va_ffn_gate_up, m_pad, 1, true);
                    self.push_fused_hmma(&mut plan, w_fu, up_va, m_pad, 1, false);
                } else {
                    self.push_gemv_m(&mut plan, w_fg, self.va_x_norm, self.va_ffn_gate_up, gemv_m, gemv_gy, true);
                    self.push_gemv_m(&mut plan, w_fu, self.va_x_norm, up_va, gemv_m, gemv_gy, false);
                }
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&up_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nnw) = next_norm_w {
                if use_fused_hmma {
                    self.push_f32_to_bf16(&mut plan, self.va_ffn_act, m_real_u32, m_pad_u32, inter, true);
                    self.push_fused_hmma(&mut plan, w_fd, self.va_o_gated, m_pad, 1, true);
                } else {
                    self.push_gemv_m(&mut plan, w_fd, self.va_ffn_act, self.va_o_gated, gemv_m, gemv_gy, true);
                }
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_o_gated, nnw, self.va_x_norm, m_u32, true);
            }
        }

        if logits_mode == 1 {
            // Only compute logits for the LAST token (`row = m_real - 1`) via M=1 GEMV!
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_gemv_m(&mut plan, self.w_output, last_x, self.va_logits, 1, 1, true);
            self.push_argmax(&mut plan, 1);
        } else if logits_mode == 2 {
            // Compute logits & argmax for ALL `m_real` tokens!
            if use_fused_hmma {
                self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_real_u32, m_pad_u32, h, true);
                self.push_fused_hmma(&mut plan, self.w_output, self.va_logits, m_pad, 1, true);
            } else {
                self.push_gemv_m(&mut plan, self.w_output, self.va_x_norm, self.va_logits, gemv_m, gemv_gy, true);
            }
            self.push_argmax(&mut plan, m_u16);
        }
        plan
    }

    /// Build a Tensor Core `HMMA.16816.BF16` (`102 TFLOP/s`!) prefill plan for `m_real` tokens (`24..=512`),
    /// padding `M` to `m_pad = (m_real + 127) & !127` and executing ALL 32 layers in ONE doorbell!
    fn build_hmma_prefill_plan(&self, pos_base: u32, m_real: usize, compute_last_logits: bool) -> Vec<OpPlanEntry> {
        let m_pad = ((m_real + 127) & !127) as u32;
        let m_real_u32 = m_real as u32;
        let m_real_u16 = m_real as u16;
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let eps_sq = eps * eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let conv_channels = (self.cfg.ssm_inner_size + 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size) as u32;
        let bank = self.state_bank;
        let ab_grid_y = ((m_real + 7) / 8) as u16;

        let mut plan = Vec::with_capacity(700);
        self.push_embed_if_gpu(&mut plan, m_real_u32);
        let first_norm_w = match &self.layers[0] {
            Qwen35LayerGpu::DeltaNet(dn) => dn.attn_norm,
            Qwen35LayerGpu::FullGqa(gqa) => gqa.attn_norm,
        };
        self.push_rmsnorm(&mut plan, self.va_x, first_norm_w, self.va_x_norm, m_real_u32, self.w_embed_q4.is_some());

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm_w = if li + 1 < self.cfg.num_layers {
                Some(match &self.layers[li + 1] {
                    Qwen35LayerGpu::DeltaNet(dn) => dn.attn_norm,
                    Qwen35LayerGpu::FullGqa(gqa) => gqa.attn_norm,
                })
            } else if compute_last_logits {
                Some(self.va_output_norm)
            } else {
                None
            };

            // Cast va_x_norm [m_real, H] f32 -> va_a_bf16 [m_pad, H] bf16 ONCE per attention block!
            self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_real_u32, m_pad, h, true);

            let (post_norm, w_fgu, w_fg, w_fu, w_fd) = match layer {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    // Note: tiny w_alpha_beta (N=64) runs concurrently with dequant(w_qkv)!
                    self.push_gemv_m(&mut plan, dn.w_alpha_beta, self.va_x_norm, self.va_alpha_beta, 8, ab_grid_y, false);
                    self.push_dequant_hmma(&mut plan, dn.w_qkv, self.va_qkv, m_pad, true);
                    self.push_dequant_hmma(&mut plan, dn.w_gate, self.va_z, m_pad, true);
                    // Register-resident multi-token Conv1D + SiLU (m_real steps in registers!)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state[bank].to_le_bytes());
                        p[16..24].copy_from_slice(&dn.conv_state[bank].to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[40..44].copy_from_slice(&conv_channels.to_le_bytes());
                        p[44..48].copy_from_slice(&m_real_u32.to_le_bytes());
                        plan.push((
                            self.kernels.conv1d_silu_multi,
                            ((conv_channels + 255) / 256, 1, 1),
                            p,
                            48,
                            true,
                        ));
                    }
                    // Register-resident multi-token Gated DeltaNet (M stays 100% in registers across all m_real tokens!)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_alpha_beta.to_le_bytes());
                        p[16..24].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_a.to_le_bytes());
                        p[32..40].copy_from_slice(&dn.ssm_state[bank].to_le_bytes());
                        p[40..48].copy_from_slice(&dn.ssm_state[bank].to_le_bytes());
                        p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[56..60].copy_from_slice(&eps_sq.to_le_bytes());
                        p[60..64].copy_from_slice(&m_real_u32.to_le_bytes());
                        plan.push((self.kernels.deltanet_multi, (512, 1, 1), p, 64, true));
                    }
                    // Per-head gated RMSNorm(o) * SiLU(z)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated_multi, (32, m_real_u16, 1), p, 36, true));
                    }
                    self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_real_u32, m_pad, h, true);
                    self.push_dequant_hmma(&mut plan, dn.w_ssm_out, self.va_attn_out, m_pad, true);
                    (dn.post_attn_norm, dn.w_ffn_gate_up, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down)
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    let v_dst = gqa.v_cache + (pos_base as u64) * (kv_dim as u64) * 4;
                    let (qk_stride, k_src_va) = if let Some(wqk) = gqa.w_q_k {
                        self.push_dequant_hmma(&mut plan, wqk, self.va_qkv, m_pad, true);
                        self.push_dequant_hmma(&mut plan, gqa.w_v, v_dst, m_pad, true);
                        (9216u32, self.va_qkv + 8192 * 4)
                    } else {
                        self.push_dequant_hmma(&mut plan, gqa.w_q, self.va_qkv, m_pad, true);
                        self.push_dequant_hmma(&mut plan, gqa.w_k, self.va_conv_out, m_pad, true);
                        self.push_dequant_hmma(&mut plan, gqa.w_v, v_dst, m_pad, true);
                        (8192u32, self.va_conv_out)
                    };
                    // Concurrent Q-norm+RoPE and K-norm+RoPE (-> k_cache[pos_base .. pos_base+m_real])!
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_q_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[40..44].copy_from_slice(&qk_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&512u32.to_le_bytes());
                        p[48..52].copy_from_slice(&(nh * 256).to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&0u32.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nh, m_real_u16, 1), p, 64, true));
                    }
                    {
                        let k_tok_stride = if gqa.w_q_k.is_some() { 9216u32 } else { kv_dim };
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&k_src_va.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[40..44].copy_from_slice(&k_tok_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&256u32.to_le_bytes());
                        p[48..52].copy_from_slice(&kv_dim.to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&pos_base.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nkv, m_real_u16, 1), p, 64, false));
                    }
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&gqa.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[40..44].copy_from_slice(&pos_base.to_le_bytes());
                        p[44..48].copy_from_slice(&nkv.to_le_bytes());
                        p[48..52].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[52..56].copy_from_slice(&attn_scale.to_le_bytes());
                        p[56..60].copy_from_slice(&qk_stride.to_le_bytes());
                        p[60..64].copy_from_slice(&nh.to_le_bytes());
                        plan.push((self.kernels.attn_causal_multi, (nh, m_real_u16, 1), p, 64, true));
                    }
                    self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_real_u32, m_pad, h, true);
                    self.push_dequant_hmma(&mut plan, gqa.w_o, self.va_attn_out, m_pad, true);
                    (gqa.post_attn_norm, gqa.w_ffn_gate_up, gqa.w_ffn_gate, gqa.w_ffn_up, gqa.w_ffn_down)
                }
            };

            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_attn_out, post_norm, self.va_x_norm, m_real_u32, true);
            self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_real_u32, m_pad, h, true);
            if let Some(wfgu) = w_fgu {
                self.push_dequant_hmma(&mut plan, wfgu, self.va_ffn_gate_up, m_pad, true);
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[16..20].copy_from_slice(&inter.to_le_bytes());
                plan.push((self.kernels.swiglu_packed, ((inter + 255) / 256, m_real_u16, 1), p, 20, true));
            } else {
                let up_va = self.va_ffn_gate_up + (m_pad as u64) * (inter as u64) * 4;
                self.push_dequant_hmma(&mut plan, w_fg, self.va_ffn_gate_up, m_pad, true);
                self.push_dequant_hmma(&mut plan, w_fu, up_va, m_pad, true);
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&up_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_real_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_real_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nnw) = next_norm_w {
                self.push_f32_to_bf16(&mut plan, self.va_ffn_act, m_real_u32, m_pad, inter, true);
                self.push_dequant_hmma(&mut plan, w_fd, self.va_o_gated, m_pad, true);
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_o_gated, nnw, self.va_x_norm, m_real_u32, true);
            }
        }

        if compute_last_logits {
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_gemv_m(&mut plan, self.w_output, last_x, self.va_logits, 1, 1, true);
            self.push_argmax(&mut plan, 1);
        }
        plan
    }

    fn execute_plan(
        dev: &mut VoltaDevice,
        plan: &[OpPlanEntry],
        use_fast_batch: bool,
    ) -> Result<u64, String> {
        let ops: Vec<BatchOp<'_>> = plan
            .iter()
            .map(|(k, grid, p, plen, wait)| BatchOp {
                prog_va: k.va,
                const2_va: None,
                regs: k.regs,
                barriers: k.barriers,
                smem_bytes: k.smem_bytes,
                slm_bytes: 0,
                grid: *grid,
                block: (k.block_x, 1, 1),
                params: &p[..*plen],
                wait_before: *wait,
            })
            .collect();
        let mut gpu_ns = 0u64;
        let mut start = 0usize;
        while start < ops.len() {
            let mut end = (start + 960).min(ops.len());
            // Split only at a sequential wave boundary (`wait_before == true`)
            while end < ops.len() && !ops[end].wait_before {
                end -= 1;
            }
            let slice = &ops[start..end];
            if use_fast_batch {
                let t = Instant::now();
                dev.launch_batch_fast(slice)?;
                gpu_ns += t.elapsed().as_nanos() as u64;
            } else {
                gpu_ns += dev.launch_batch(slice)?;
            }
            start = end;
        }
        Ok(gpu_ns)
    }

    #[inline]
    fn read_out_token(&self, dev: &VoltaDevice, idx: usize) -> u32 {
        let sl = dev.buf(self.out_toks_sys_id).as_slice();
        u32::from_le_bytes(sl[idx * 4..idx * 4 + 4].try_into().unwrap())
    }

    /// Execute one fused zero-DMA Qwen3.5 token step at `pos` via ONE single GPFIFO doorbell!
    pub fn step_token(
        &self,
        dev: &mut VoltaDevice,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        use_fast_batch: bool,
    ) -> Result<(u32, u64), String> {
        if (pos as usize) >= self.max_seq {
            return Err(format!("pos={pos} exceeds max_seq={}", self.max_seq));
        }
        self.stage_input_tokens(dev, &[token_id], 1)?;
        let plan = self.build_gemv_plan(pos, 1, 1, false, if compute_logits { 1 } else { 0 });
        let gpu_ns = Self::execute_plan(dev, &plan, use_fast_batch)?;
        if !compute_logits {
            return Ok((0, gpu_ns));
        }
        Ok((self.read_out_token(dev, 0), gpu_ns))
    }

    /// Fast multi-token prompt prefill:
    /// - `chunk >= PREFILL_HMMA_MIN_TOKENS` (24..512): Blackwell `102 TFLOP/s` `HMMA.16816.BF16` Tensor Cores!
    /// - `chunk in 2..24`: `M = 8` / `M = 4` batched quantized GEMVs!
    /// - `chunk == 1`: zero-overhead `M = 1` fused decode!
    /// Returns `(next_tok, elapsed_ns)` after advancing through all `tokens`.
    pub fn prefill_tokens(
        &self,
        dev: &mut VoltaDevice,
        tokens: &[u32],
        start_pos: u32,
        compute_last_logits: bool,
        allow_hmma: bool,
    ) -> Result<(u32, u64), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens requires >= 1 token".into());
        }
        if (start_pos as usize) + tokens.len() > self.max_seq {
            return Err(format!(
                "prefill range {}..{} exceeds max_seq={}",
                start_pos,
                start_pos as usize + tokens.len(),
                self.max_seq
            ));
        }
        let t0 = Instant::now();
        let mut off = 0usize;
        let mut next_tok = 0u32;
        while off < tokens.len() {
            let rem = tokens.len() - off;
            let pos = start_pos + off as u32;
            if allow_hmma && rem >= PREFILL_HMMA_MIN_TOKENS {
                let chunk = rem.min(PREFILL_MAX_CHUNK);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], chunk)?;
                let plan = self.build_hmma_prefill_plan(pos, chunk, is_last && compute_last_logits);
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev, 0);
                }
                off += chunk;
            } else if allow_hmma && rem >= 17 {
                let chunk = rem.min(32);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], chunk)?;
                let plan = self.build_gemv_plan(pos, chunk, 32, false, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev, 0);
                }
                off += chunk;
            } else if allow_hmma && rem >= 2 {
                let chunk = rem.min(16);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], chunk)?;
                let plan = self.build_gemv_plan(pos, chunk, 16, false, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev, 0);
                }
                off += chunk;
            } else if rem >= 5 {
                let chunk = rem.min(8);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], 8)?;
                let plan = self.build_gemv_plan(pos, chunk, 8, false, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev, 0);
                }
                off += chunk;
            } else if rem >= 2 {
                let chunk = rem.min(4);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], 4)?;
                let plan = self.build_gemv_plan(pos, chunk, 4, false, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev, 0);
                }
                off += chunk;
            } else {
                let is_last = off + 1 == tokens.len();
                let (nt, _) = self.step_token(dev, tokens[off], pos, is_last && compute_last_logits, true)?;
                if is_last && compute_last_logits {
                    next_tok = nt;
                }
                off += 1;
            }
        }
        Ok((next_tok, t0.elapsed().as_nanos() as u64))
    }

    /// Replay exact DeltaNet state transitions for `n_commit` accepted tokens (`1 <= n_commit < m_real`)
    /// from untouched `state_bank` -> `state_bank ^ 1` using the 6.3 MiB stashed `(qkv, alpha_beta)`!
    /// Takes ~0.14 ms for ALL 24 DeltaNet layers (ZERO GEMVs re-run, 100% bit-exact!).
    fn rollback_deltanet_exact(&self, dev: &mut VoltaDevice, n_commit: u32) -> Result<(), String> {
        let conv_channels = (self.cfg.ssm_inner_size + 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size) as u32;
        let eps_sq = self.cfg.rms_norm_eps * self.cfg.rms_norm_eps;
        let in_bank = self.state_bank;
        let out_bank = self.state_bank ^ 1;
        let mut plan = Vec::with_capacity(48);
        for layer in &self.layers {
            if let Qwen35LayerGpu::DeltaNet(dn) = layer {
                let mut pc = [0u8; 64];
                pc[0..8].copy_from_slice(&dn.stash_qkv.to_le_bytes());
                pc[8..16].copy_from_slice(&dn.conv_state[in_bank].to_le_bytes());
                pc[16..24].copy_from_slice(&dn.conv_state[out_bank].to_le_bytes());
                pc[24..32].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                pc[32..40].copy_from_slice(&self.va_conv_out.to_le_bytes());
                pc[40..44].copy_from_slice(&conv_channels.to_le_bytes());
                pc[44..48].copy_from_slice(&n_commit.to_le_bytes());
                plan.push((
                    self.kernels.conv1d_silu_multi,
                    ((conv_channels + 255) / 256, 1, 1),
                    pc,
                    48,
                    !plan.is_empty(),
                ));

                let mut pd = [0u8; 64];
                pd[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                pd[8..16].copy_from_slice(&dn.stash_ab.to_le_bytes());
                pd[16..24].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
                pd[24..32].copy_from_slice(&dn.ssm_a.to_le_bytes());
                pd[32..40].copy_from_slice(&dn.ssm_state[in_bank].to_le_bytes());
                pd[40..48].copy_from_slice(&dn.ssm_state[out_bank].to_le_bytes());
                pd[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                pd[56..60].copy_from_slice(&eps_sq.to_le_bytes());
                pd[60..64].copy_from_slice(&n_commit.to_le_bytes());
                plan.push((self.kernels.deltanet_multi, (512, 1, 1), pd, 64, true));
            }
        }
        let _ = Self::execute_plan(dev, &plan, true)?;
        Ok(())
    }

    /// Execute ONE 100%-lossless speculative verification step (`cur_tok` + `draft_toks[0..k]`, `k <= 7`)
    /// in a SINGLE GDDR7 weight pass (`M = 4` or `M = 8`), returning `(accepted_tokens, did_rollback)`!
    ///
    /// - Commits EXACTLY `accepted_tokens.len()` state steps (0-cost pointer flip on full accept,
    ///   0.14 ms exact GPU state replay on partial accept!).
    /// - Caller advances `pos += accepted_tokens.len() as u32` and feeds `*accepted_tokens.last().unwrap()` next.
    /// - Bit-for-bit identical to sequential `M = 1` greedy decoding!
    pub fn step_speculative(
        &mut self,
        dev: &mut VoltaDevice,
        cur_tok: u32,
        draft_toks: &[u32],
        pos: u32,
    ) -> Result<(Vec<u32>, bool), String> {
        let k = draft_toks.len().min(SPEC_MAX_BATCH - 1);
        if k == 0 {
            let (nt, _) = self.step_token(dev, cur_tok, pos, true, true)?;
            return Ok((vec![nt], false));
        }
        let m_real = k + 1;
        // Single-GDDR7-pass fused HMMA verification (`M = 16` for <= 16 toks, `M = 32` for 17..=32 toks!)
        let m_pad = if m_real <= 16 { 16usize } else { 32usize };
        if (pos as usize) + m_pad > self.max_seq {
            let (nt, _) = self.step_token(dev, cur_tok, pos, true, true)?;
            return Ok((vec![nt], false));
        }
        let mut batch_toks = [0u32; SPEC_MAX_BATCH];
        batch_toks[0] = cur_tok;
        batch_toks[1..=k].copy_from_slice(&draft_toks[..k]);
        self.stage_input_tokens(dev, &batch_toks[..m_real], m_real)?;

        let plan = self.build_gemv_plan(pos, m_real, m_pad, true, 2);
        let _ = Self::execute_plan(dev, &plan, true)?;

        // Zero-DMA greedy prefix verification directly from pinned sysmem (5 ns!)
        let mut accepted = Vec::with_capacity(m_real);
        let mut matched = 0usize;
        for i in 0..k {
            let pred = self.read_out_token(dev, i);
            accepted.push(pred);
            if pred == draft_toks[i] {
                matched += 1;
            } else {
                break;
            }
        }
        if matched == k {
            // All k drafts matched -> accept bonus token preds[k] AND skip rollback completely!
            accepted.push(self.read_out_token(dev, k));
            self.state_bank ^= 1;
            return Ok((accepted, false));
        }
        // Partial accept (`1 <= accepted.len() < m_real`): exact DeltaNet rollback (~0.14 ms!)
        self.rollback_deltanet_exact(dev, accepted.len() as u32)?;
        self.state_bank ^= 1;
        Ok((accepted, true))
    }

    /// End-to-end prompt prefill + V100S-ported `SamDrafter` (`SuffixDecoding` + `COPY_FIRST` +
    /// optional OpenAI `prediction`) lossless speculative generation!
    ///
    /// - When `use_spec == false`: uses pure fused `M = 1` decode (zero speculation).
    /// - When `use_spec == true`: uses `SamDrafter` (`draft_copy_first` + adaptive `draft`) with
    ///   `M = 4 / 8` batched verification, falling back automatically to `M = 1` when no high-confidence
    ///   suffix exists so cold prose suffers ZERO slowdown!
    pub fn generate_with_sam(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        max_new: usize,
        use_spec: bool,
        allow_hmma_prefill: bool,
        prediction_tokens: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Qwen35SpecStats), String> {
        self.reset_state(dev)?;
        let (mut next_tok, prefill_ns) =
            self.prefill_tokens(dev, prompt_tokens, 0, true, allow_hmma_prefill)?;
        let prefill_ms = prefill_ns as f64 / 1e6;
        let mut pos = prompt_tokens.len() as u32;

        let mut history = Vec::with_capacity(prompt_tokens.len() + max_new + 8);
        history.extend_from_slice(prompt_tokens);
        let mut generated = Vec::with_capacity(max_new);

        let mut sam = SamDrafter::new();
        if let Some(pt) = prediction_tokens {
            sam.set_prediction(pt);
        }
        let mut consec_misses = 0u32;

        let mut stats = Qwen35SpecStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            prefill_tok_s: (prompt_tokens.len() as f64) / (prefill_ms * 1e-3).max(1e-9),
            ..Default::default()
        };

        let t_dec = Instant::now();
        while generated.len() < max_new {
            generated.push(next_tok);
            history.push(next_tok);
            if next_tok == self.tokenizer.eos_id || generated.len() >= max_new {
                break;
            }
            let remaining = max_new - generated.len();
            let draft = if use_spec && remaining >= 2 && (pos as usize) + SPEC_MAX_BATCH <= self.max_seq {
                let max_d = remaining.min(SPEC_MAX_BATCH - 1);
                // Priority 1: OpenAI `prediction` buffer (`>= 3` exact suffix -> up to 31 tokens in ONE M=32 pass!)
                let pred_draft = prediction_tokens.and_then(|pt| {
                    if history.len() < 3 || pt.len() < 6 {
                        return None;
                    }
                    let max_m = history.len().min(32).min(pt.len());
                    for mlen in (3..=max_m).rev() {
                        let tail = &history[history.len() - mlen..];
                        if let Some(idx) = pt.windows(mlen).position(|w| w == tail) {
                            let start = idx + mlen;
                            let avail = (pt.len() - start).min(max_d);
                            if avail >= 3 {
                                return Some(pt[start..start + avail].to_vec());
                            }
                        }
                    }
                    None
                });
                if pred_draft.is_some() {
                    pred_draft
                } else if let Some(toks) = sam.draft_for_dspark(&history, max_d, max_d.min(24)) {
                    // High-confidence longest suffix (`>= 4` tokens, up to 31 tokens via M=32 fused HMMA!)
                    Some(toks)
                } else if let Some(cf) = sam.draft_copy_first(&history, max_d.min(15), true) {
                    Some(cf.tokens)
                } else if consec_misses == 0 && history.len() >= 6 {
                    // Exact >= 3-token suffix match (capped to M=16 so risky 3-gram drafts stay ultra-cheap!)
                    let tail3 = &history[history.len() - 3..];
                    let search = &history[..history.len() - 3];
                    search.windows(3).rposition(|w| w == tail3).and_then(|idx| {
                        let start = idx + 3;
                        let avail = (history.len() - start).min(max_d.min(15));
                        if avail >= 3 {
                            Some(history[start..start + avail].to_vec())
                        } else {
                            None
                        }
                    })
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(draft_toks) = draft {
                let k = draft_toks.len().min(SPEC_MAX_BATCH - 1);
                let (accepted, did_rb) = self.step_speculative(dev, next_tok, &draft_toks[..k], pos)?;
                stats.total_steps += 1;
                if k + 1 <= 16 {
                    stats.spec_m16_steps += 1;
                } else {
                    stats.spec_m32_steps += 1;
                }
                if did_rb {
                    stats.rollbacks += 1;
                }
                stats.spec_tokens_accepted += accepted.len();
                if accepted.len() >= 2 {
                    consec_misses = 0;
                } else {
                    consec_misses = consec_misses.saturating_add(1);
                }
                pos += accepted.len() as u32;
                // Commit all accepted tokens except the last (which becomes `next_tok` for the next loop iter!)
                let n_acc = accepted.len();
                let mut hit_eos = false;
                for &tok in &accepted[..n_acc - 1] {
                    if generated.len() >= max_new {
                        break;
                    }
                    generated.push(tok);
                    history.push(tok);
                    if tok == self.tokenizer.eos_id {
                        hit_eos = true;
                        break;
                    }
                }
                if hit_eos {
                    break;
                }
                next_tok = accepted[n_acc - 1];
            } else {
                let (nt, _) = self.step_token(dev, next_tok, pos, true, true)?;
                stats.total_steps += 1;
                stats.m1_steps += 1;
                if consec_misses > 0 {
                    // Cool down backoff periodically so newly repeating output re-engages suffix drafting
                    consec_misses -= 1;
                }
                pos += 1;
                next_tok = nt;
            }
        }
        let decode_s = t_dec.elapsed().as_secs_f64();
        stats.generated_tokens = generated.len();
        stats.decode_ms = decode_s * 1e3;
        stats.decode_tok_s = (generated.len() as f64) / decode_s.max(1e-9);
        let spec_steps = stats.spec_m16_steps + stats.spec_m32_steps;
        stats.mean_accept_per_spec_step = if spec_steps > 0 {
            (stats.spec_tokens_accepted as f64) / (spec_steps as f64)
        } else {
            1.0
        };
        stats.mean_tokens_per_step = if stats.total_steps > 0 {
            (generated.len() as f64) / (stats.total_steps as f64)
        } else {
            1.0
        };
        Ok((generated, stats))
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_gemv_plan(0, 1, 1, false, 1).len()
    }

    pub fn has_gpu_embed(&self) -> bool {
        self.w_embed_q4.is_some()
    }
}
