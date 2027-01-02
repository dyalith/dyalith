//! Bare-metal GPU-resident Blackwell (`sm_120a`, GB20x) **Dense GQA** GGUF Inference Engine
//! (**Qwen2.5**, **Qwen3**, **Llama-3**, **Mistral**) — ZERO CUDA libraries, ZERO external crates.
//!
//! Features:
//! - Unified `d = 128` GQA execution: Qwen2.5 QKV biases, Qwen3 per-head QK-RMSNorm,
//!   Llama-3 / Mistral interleaved RoPE + smooth Llama-3 RoPE frequency scaling.
//! - Fused `M = 1` decode: zero-DMA GPU `embed_q4g32`, fused `w_q || w_k`, fused single-launch
//!   `gemv_q4g32_swiglu` (`ffn_gate || ffn_up + SiLU*up`), cached in-place patched `ReplayTemplate`
//!   + `DEPENDENT_QMD` hardware chaining!
//! - Tensor Core prefill: `122.9 TFLOP/s` `IMMA.16832.S8.S8` `64×64×64` (`Q4/Q5/Q6/Q8 × Q8_1`)
//!   + SMEM-tiled `Br = 8` causal FlashAttention `d = 128`!

use std::cell::RefCell;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
use dyalith_core::ir_contract::IsaBackend;
use dyalith_formats::dense_gqa_loader::{DenseGqaArchConfig, Llama3RopeScaling};
use dyalith_formats::gguf::{
    dequant_ggml_row, pack_gguf_matrix_to_q8g32_f32, pack_q4_01_to_q4g32_bf16,
    pack_q4_k_to_q4g32_bf16, pack_q5_k_to_q5g32_bf16, pack_q6_k_to_q6g16_bf16, GgmlType,
    GgufBpeTokenizer, GgufSet,
};
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm120::native_models_sm120::{
    emit_attention_causal_br8_d128_f32_sm120, emit_attention_causal_q8_br8_d128_f32_sm120,
    emit_attention_causal_q8_splitk_d128_f32_sm120, emit_attention_causal_splitk_d128_f32_sm120,
    emit_head_rope_d128_multi_sm120, emit_quantize_kv_q8g32_d128_multi_sm120,
    emit_vec_add_bias_multi_f32_sm120,
};
use dyalith_isa_sm120::ops_sm120::{emit_rmsnorm_f32_sm120, emit_swiglu_f32_sm120};
use dyalith_isa_sm120::qwen35_batched_sm120::{
    emit_argmax_f32_stage1_multi_sm120, emit_argmax_f32_stage2_multi_sm120,
    emit_embed_lookup_q4g32_f32_sm120, emit_f32_to_q8_1_pad_sm120,
    emit_gemm_64x64x64_q4g32_imma_s8_sm120, emit_gemm_64x64x64_q5g32_imma_s8_sm120,
    emit_gemm_64x64x64_q6g16_imma_s8_sm120, emit_gemm_64x64x64_q8g32_imma_s8_sm120,
    emit_gemv_q4g32_m_bf16_f32_sm120, emit_gemv_q4g32_swiglu_f32_sm120,
    emit_gemv_q5g32_m_bf16_f32_sm120, emit_gemv_q6g16_m_bf16_f32_sm120,
    emit_gemv_q8g32_m_f32_sm120, emit_res_add_rmsnorm_f32_sm120, emit_swiglu_packed_f32_sm120,
};
use dyalith_isa_sm120::qwen35_sm120::{
    emit_gemv_q4g32_bf16_f32_sm120, emit_gemv_q5g32_bf16_f32_sm120,
    emit_gemv_q6g16_bf16_f32_sm120, emit_gemv_q8g32_f32_sm120,
};
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;
use dyalith_sampling::sampling::{sample_from_logits, Rng64, SamDrafter};

use crate::qwen35_sm120_engine::{Qwen35SpecStats, Sm120KvFormat, Sm120StateSnapshot};

const PREFILL_MAX_CHUNK: usize = 512;
const PREFILL_IMMA_MIN_TOKENS: usize = 24;
const SPEC_MAX_BATCH: usize = 8;

#[inline]
fn wc_store_fence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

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

struct PackedMatrix {
    kind: QuantKind,
    qs: Vec<u8>,
    aux: Vec<u8>,
    aux2: Vec<u8>,
    n_rows: u32,
    k_dim: u32,
}

impl PackedMatrix {
    fn concat_pair(a: &Self, b: &Self) -> Option<Self> {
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
        Some(Self {
            kind: a.kind,
            qs,
            aux,
            aux2,
            n_rows: a.n_rows + b.n_rows,
            k_dim: a.k_dim,
        })
    }
}

#[derive(Clone, Copy)]
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

struct DenseGqaKernels {
    rmsnorm: UploadedKernel,
    res_add_rmsnorm: UploadedKernel,
    embed_q4g32: UploadedKernel,
    swiglu: UploadedKernel,
    swiglu_packed: UploadedKernel,
    vec_add_bias: UploadedKernel,
    head_rope_d128: UploadedKernel,
    attn_splitk_d128: UploadedKernel,
    attn_br8_d128: UploadedKernel,
    quantize_kv_q8_d128: UploadedKernel,
    attn_q8_splitk_d128: UploadedKernel,
    attn_q8_br8_d128: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q4g32_swiglu: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    gemv_q4g32_m4: UploadedKernel,
    gemv_q5g32_m4: UploadedKernel,
    gemv_q6g16_m4: UploadedKernel,
    gemv_q8g32_m4: UploadedKernel,
    gemv_q4g32_m8: UploadedKernel,
    gemv_q5g32_m8: UploadedKernel,
    gemv_q6g16_m8: UploadedKernel,
    gemv_q8g32_m8: UploadedKernel,
    f32_to_q8_1_pad: UploadedKernel,
    imma_64x64x64_q4: UploadedKernel,
    imma_64x64x64_q5: UploadedKernel,
    imma_64x64x64_q6: UploadedKernel,
    imma_64x64x64_q8: UploadedKernel,
    argmax_s1_multi: UploadedKernel,
    argmax_s2_multi: UploadedKernel,
}

struct DenseGqaLayerGpu {
    attn_norm: u64,
    w_q_k: Option<GpuMatrix>,
    w_q: GpuMatrix,
    w_k: GpuMatrix,
    w_v: GpuMatrix,
    qk_bias: u64, // concatenated [q_bias; k_bias] if w_q_k is Some, else q_bias (0 if no bias)
    k_bias: u64,  // used when w_q_k is None
    v_bias: u64,
    q_norm: u64, // 0 if !has_qk_norm
    k_norm: u64,
    w_o: GpuMatrix,
    ffn_norm: u64,
    w_ffn_gate_up: Option<GpuMatrix>,
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    k_cache: u64,
    v_cache: u64,
    k_scale: u64,
    v_scale: u64,
}

type OpPlanEntry = (UploadedKernel, (u32, u16, u16), [u8; 96], usize, bool);

#[derive(Clone, Copy)]
struct LayerM1Patch {
    v_op_idx: Option<(usize, usize, u64)>,
    v_bias_idx: Option<usize>,
    q_rope_idx: usize,
    k_rope_idx: usize,
    quant_kv_idxs: Option<(usize, usize)>,
    attn_idx: usize,
    attn_pos_off: usize,
}

struct CachedM1Plan {
    compute_logits: bool,
    plan: Vec<OpPlanEntry>,
    patches: Vec<LayerM1Patch>,
}

/// Statistics for Dense GQA generation on Blackwell `sm_120a`.
#[derive(Clone, Debug, Default)]
pub struct DenseGqaSm120Stats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
}

fn pack_matrix_from_gguf(gguf: &GgufSet, name: &str) -> Result<PackedMatrix, String> {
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
    } else if matches!(info.ggml_type, GgmlType::Q4_0 | GgmlType::Q4_1) && k_dim % 32 == 0 {
        let (qs, dm) = pack_q4_01_to_q4g32_bf16(info.ggml_type, raw, n_rows, k_dim)?;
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
        let (qs, dm_qh) = pack_q5_k_to_q5g32_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(dm_qh.len() * 8);
        for v in dm_qh {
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
        let (qs, qh, sc) = pack_q6_k_to_q6g16_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(qh.len() * 8);
        for v in qh {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        let mut aux2 = Vec::with_capacity(sc.len() * 4);
        for v in sc {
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

fn pack_large_matrix_parallel(
    gguf: &GgufSet,
    name: &str,
    n_threads: usize,
) -> Result<PackedMatrix, String> {
    let (info, raw) = gguf.bytes(name)?;
    let k_dim = info.dims[0] as usize;
    let n_rows = info.dims[1] as usize;
    let row_in_bytes = info
        .ggml_type
        .tensor_nbytes(k_dim)
        .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
    let chunk_rows = ((n_rows + n_threads - 1) / n_threads).max(1);
    if info.ggml_type == GgmlType::Q6K && k_dim % 256 == 0 {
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
        for (pq, ph, ps) in parts {
            qs.extend_from_slice(&pq);
            for v in ph {
                aux.extend_from_slice(&v.to_le_bytes());
            }
            for v in ps {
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
    } else if info.ggml_type == GgmlType::Q4K && k_dim % 256 == 0 {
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
        for (pq, pd) in parts {
            qs.extend_from_slice(&pq);
            for v in pd {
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
    } else {
        pack_matrix_from_gguf(gguf, name)
    }
}

fn read_f32_bytes(gguf: &GgufSet, name: &str) -> Result<Vec<u8>, String> {
    let (info, raw) = gguf.bytes(name)?;
    if info.ggml_type == GgmlType::F32 {
        return Ok(raw.to_vec());
    }
    let n: usize = info.dims.iter().copied().fold(1u64, |a, b| a * b) as usize;
    let mut out = vec![0.0f32; n];
    dequant_ggml_row(info.ggml_type, raw, &mut out)?;
    let mut b = Vec::with_capacity(n * 4);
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
        let q = self.push(&m.qs);
        let a = self.push(&m.aux);
        let a2 = if m.aux2.is_empty() { 0 } else { self.push(&m.aux2) };
        (m.kind, q, a, a2, m.n_rows, m.k_dim)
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

/// Build full-dimension (`rope_dim = 128`) RoPE `(cos, sin)` tables with optional Llama-3 smooth scaling.
pub fn build_dense_rope_tables(
    max_seq: usize,
    rope_dim: usize,
    freq_base: f32,
    llama3_scaling: Option<Llama3RopeScaling>,
) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut inv_freqs = vec![0.0f64; half];
    for j in 0..half {
        let mut f = 1.0f64 / (freq_base as f64).powf((2 * j) as f64 / (rope_dim as f64));
        if let Some(ls) = llama3_scaling {
            let wavelen = 2.0 * std::f64::consts::PI / f;
            let low_wl = (ls.orig_ctx_len as f64) / (ls.low_freq_factor as f64);
            let high_wl = (ls.orig_ctx_len as f64) / (ls.high_freq_factor as f64);
            if wavelen > low_wl {
                f /= ls.factor as f64;
            } else if wavelen >= high_wl {
                let smooth = ((ls.orig_ctx_len as f64) / wavelen - (ls.low_freq_factor as f64))
                    / ((ls.high_freq_factor as f64) - (ls.low_freq_factor as f64));
                f = (1.0 - smooth) * f / (ls.factor as f64) + smooth * f;
            }
        }
        inv_freqs[j] = f;
    }
    let mut cos_tbl = vec![0.0f32; max_seq * half];
    let mut sin_tbl = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for j in 0..half {
            let angle = (pos as f64) * inv_freqs[j];
            cos_tbl[pos * half + j] = angle.cos() as f32;
            sin_tbl[pos * half + j] = angle.sin() as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

/// Bare-metal GPU-resident Blackwell (`sm_120a`) Dense GQA (`d = 128`) GGUF Inference Engine.
pub struct Sm120DenseGqaEngine {
    pub cfg: DenseGqaArchConfig,
    pub tokenizer: GgufBpeTokenizer,
    gguf: GgufSet,
    max_seq: usize,
    kv_format: Sm120KvFormat,
    stg_id: usize,
    in_toks_sys_id: usize,
    in_toks_sys_va: u64,
    out_toks_sys_id: usize,
    out_toks_sys_va: u64,
    kernels: DenseGqaKernels,
    layers: Vec<DenseGqaLayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    w_embed_q4: Option<GpuMatrix>,
    pub total_weight_bytes: usize,
    pub total_kv_bytes: usize,
    pub load_time_s: f64,
    m1_plan_cache: RefCell<Option<CachedM1Plan>>,
    va_x: u64,
    va_x_norm: u64,
    va_qkv: u64,
    va_k_tmp: u64,
    va_v_tmp: u64,
    va_q_rot: u64,
    va_attn_out: u64,
    va_proj_out: u64,
    va_ffn_gate_up: u64,
    va_ffn_act: u64,
    va_a_q8: u64,
    va_a_q8_ds: u64,
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_kv_base: u64,
}

impl Sm120DenseGqaEngine {
    /// Load a Dense GQA `.gguf` (`Qwen2.5`, `Qwen3`, `Llama-3`, `Mistral`) onto Blackwell `sm_120a`.
    pub fn load_gguf<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
    ) -> Result<Self, String> {
        if !dev.is_blackwell() {
            return Err(format!("Sm120DenseGqaEngine requires Blackwell sm_120a, got {:?}", dev.arch()));
        }
        let t0 = Instant::now();
        let gguf = GgufSet::open_file(path.as_ref())?;
        let mut cfg = DenseGqaArchConfig::from_gguf(&gguf)?;
        if cfg.head_dim != 128 || cfg.rope_dim != 128 {
            return Err(format!(
                "Sm120DenseGqaEngine currently requires head_dim=128, rope_dim=128 (got {}/{})",
                cfg.head_dim, cfg.rope_dim
            ));
        }
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        for sp in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
            if let Some(id) = tokenizer.piece_id(sp) {
                if !cfg.eos_token_ids.contains(&id) {
                    cfg.eos_token_ids.push(id);
                }
            }
        }

        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;
        let in_toks_sys_id = dev.alloc_sysmem(4096)?;
        let in_toks_sys_va = dev.buf(in_toks_sys_id).gpu_va;
        let out_toks_sys_id = dev.alloc_sysmem(4096)?;
        let out_toks_sys_va = dev.buf(out_toks_sys_id).gpu_va;

        let kv_format = match std::env::var("DYALITH_SM120_KV_FORMAT")
            .ok()
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("fp32") | Some("f32") => Sm120KvFormat::Fp32,
            Some("q8") | Some("q8_g32") | Some("q8g32") => Sm120KvFormat::Q8G32,
            _ => {
                if max_seq > 4096 {
                    Sm120KvFormat::Q8G32
                } else {
                    Sm120KvFormat::Fp32
                }
            }
        };

        // 1. Audit and upload all 32 pure-Rust sm_120a kernels
        let backend = Sm120Backend;
        let raw_ks: [GeneratedKernelSm120; 32] = [
            emit_rmsnorm_f32_sm120(),
            emit_res_add_rmsnorm_f32_sm120(),
            emit_embed_lookup_q4g32_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_swiglu_packed_f32_sm120(),
            emit_vec_add_bias_multi_f32_sm120(),
            emit_head_rope_d128_multi_sm120(),
            emit_attention_causal_splitk_d128_f32_sm120(),
            emit_attention_causal_br8_d128_f32_sm120(),
            emit_quantize_kv_q8g32_d128_multi_sm120(),
            emit_attention_causal_q8_splitk_d128_f32_sm120(),
            emit_attention_causal_q8_br8_d128_f32_sm120(),
            emit_gemv_q4g32_bf16_f32_sm120(),
            emit_gemv_q4g32_swiglu_f32_sm120(),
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
            emit_f32_to_q8_1_pad_sm120(),
            emit_gemm_64x64x64_q4g32_imma_s8_sm120(),
            emit_gemm_64x64x64_q5g32_imma_s8_sm120(),
            emit_gemm_64x64x64_q6g16_imma_s8_sm120(),
            emit_gemm_64x64x64_q8g32_imma_s8_sm120(),
            emit_argmax_f32_stage1_multi_sm120(),
            emit_argmax_f32_stage2_multi_sm120(),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 32];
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
        let kernels = DenseGqaKernels {
            rmsnorm: mk_k(0),
            res_add_rmsnorm: mk_k(1),
            embed_q4g32: mk_k(2),
            swiglu: mk_k(3),
            swiglu_packed: mk_k(4),
            vec_add_bias: mk_k(5),
            head_rope_d128: mk_k(6),
            attn_splitk_d128: mk_k(7),
            attn_br8_d128: mk_k(8),
            quantize_kv_q8_d128: mk_k(9),
            attn_q8_splitk_d128: mk_k(10),
            attn_q8_br8_d128: mk_k(11),
            gemv_q4g32: mk_k(12),
            gemv_q4g32_swiglu: mk_k(13),
            gemv_q5g32: mk_k(14),
            gemv_q6g16: mk_k(15),
            gemv_q8g32: mk_k(16),
            gemv_q4g32_m4: mk_k(17),
            gemv_q5g32_m4: mk_k(18),
            gemv_q6g16_m4: mk_k(19),
            gemv_q8g32_m4: mk_k(20),
            gemv_q4g32_m8: mk_k(21),
            gemv_q5g32_m8: mk_k(22),
            gemv_q6g16_m8: mk_k(23),
            gemv_q8g32_m8: mk_k(24),
            f32_to_q8_1_pad: mk_k(25),
            imma_64x64x64_q4: mk_k(26),
            imma_64x64x64_q5: mk_k(27),
            imma_64x64x64_q6: mk_k(28),
            imma_64x64x64_q8: mk_k(29),
            argmax_s1_multi: mk_k(30),
            argmax_s2_multi: mk_k(31),
        };

        // 2. Allocate scratch activation + RoPE VRAM slab
        let mc = PREFILL_MAX_CHUNK;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_k = cfg.inter_dim.max(cfg.hidden_dim).max(q_dim);
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes;
            off
        };
        let o_x = slot(mc * cfg.hidden_dim * 4);
        let o_xn = slot(mc * cfg.hidden_dim * 4);
        let o_qkv = slot(mc * (q_dim + kv_dim) * 4);
        let o_ktmp = slot(mc * kv_dim * 4);
        let o_vtmp = slot(mc * kv_dim * 4);
        let o_qrot = slot(mc * q_dim * 4);
        let o_attn = slot(mc * q_dim * 4);
        let o_proj = slot(mc * cfg.hidden_dim * 4);
        let o_fgu = slot(mc * cfg.inter_dim * 2 * 4);
        let o_fa = slot(mc * cfg.inter_dim * 4);
        let o_aq8 = slot(mc * max_k);
        let o_aq8_ds = slot(mc * (max_k / 32) * 8);
        let o_logits = slot(SPEC_MAX_BATCH * cfg.vocab_size * 4);
        let o_av = slot(SPEC_MAX_BATCH * 256 * 4);
        let o_ai = slot(SPEC_MAX_BATCH * 256 * 4);
        let rope_bytes = (max_seq + 128) * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_vram = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_vram).gpu_va;

        let (cos_tbl, sin_tbl) = build_dense_rope_tables(
            max_seq + 128,
            cfg.rope_dim,
            cfg.rope_freq_base,
            cfg.llama3_rope_scaling,
        );
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // 3. Allocate contiguous FP32 or Q8_G32 (3.56x smaller) KV cache slab across all `num_layers` (+128 padding rows)
        let (per_kv_bytes, per_sc_bytes) = match kv_format {
            Sm120KvFormat::Fp32 => ((max_seq + 128) * kv_dim * 4, 0usize),
            Sm120KvFormat::Q8G32 => ((max_seq + 128) * kv_dim, (max_seq + 128) * (kv_dim / 32) * 4),
        };
        let mut kvs = 0usize;
        let mut kv_offs = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let ko = (kvs + 255) & !255;
            kvs = ko + per_kv_bytes;
            let vo = (kvs + 255) & !255;
            kvs = vo + per_kv_bytes;
            let (kso, vso) = if per_sc_bytes > 0 {
                let kso = (kvs + 255) & !255;
                kvs = kso + per_sc_bytes;
                let vso = (kvs + 255) & !255;
                kvs = vso + per_sc_bytes;
                (kso, vso)
            } else {
                (0, 0)
            };
            kv_offs.push((ko, vo, kso, vso));
        }
        let total_kv_bytes = ((kvs + 4095) & !4095).max(4096);
        let kv_vram = dev.alloc_vram(total_kv_bytes)?;
        let va_kv_base = dev.buf(kv_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_kv_base, total_kv_bytes)?;

        // 4. Parallel pack all transformer layers on host CPU & upload to VRAM
        type MatOff = (QuantKind, usize, usize, usize, u32, u32);
        struct LayerSlab {
            slab: Vec<u8>,
            attn_norm: usize,
            w_q_k: Option<MatOff>,
            w_q: MatOff,
            w_k: MatOff,
            w_v: MatOff,
            qk_bias: usize,
            k_bias: usize,
            v_bias: usize,
            q_norm: usize,
            k_norm: usize,
            w_o: MatOff,
            ffn_norm: usize,
            w_fgu: Option<MatOff>,
            w_fg: MatOff,
            w_fu: MatOff,
            w_fd: MatOff,
        }

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(cfg.num_layers.max(1));
        let has_bias = cfg.has_qkv_bias;
        let has_qkn = cfg.has_qk_norm;
        let layer_results: Vec<Result<LayerSlab, String>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for li in 0..cfg.num_layers {
                let gg = &gguf;
                hs.push(s.spawn(move || -> Result<LayerSlab, String> {
                    let p = |k: &str| format!("blk.{li}.{k}");
                    let mut sb = SlabBuilder::new();
                    let attn_norm = sb.push(&read_f32_bytes(gg, &p("attn_norm.weight"))?);
                    let wq = pack_matrix_from_gguf(gg, &p("attn_q.weight"))?;
                    let wk = pack_matrix_from_gguf(gg, &p("attn_k.weight"))?;
                    let wv = pack_matrix_from_gguf(gg, &p("attn_v.weight"))?;
                    let (w_q_k, w_q, w_k) = if let Some(merged) = PackedMatrix::concat_pair(&wq, &wk) {
                        let m = sb.push_mat(&merged);
                        (Some(m), m, m)
                    } else {
                        (None, sb.push_mat(&wq), sb.push_mat(&wk))
                    };
                    let w_v = sb.push_mat(&wv);
                    let (qk_bias, k_bias, v_bias) = if has_bias {
                        let qb = read_f32_bytes(gg, &p("attn_q.bias"))?;
                        let kb = read_f32_bytes(gg, &p("attn_k.bias"))?;
                        let vb = read_f32_bytes(gg, &p("attn_v.bias"))?;
                        if w_q_k.is_some() {
                            let mut qkb = Vec::with_capacity(qb.len() + kb.len());
                            qkb.extend_from_slice(&qb);
                            qkb.extend_from_slice(&kb);
                            (sb.push(&qkb), 0, sb.push(&vb))
                        } else {
                            (sb.push(&qb), sb.push(&kb), sb.push(&vb))
                        }
                    } else {
                        (0, 0, 0)
                    };
                    let (q_norm, k_norm) = if has_qkn {
                        (
                            sb.push(&read_f32_bytes(gg, &p("attn_q_norm.weight"))?),
                            sb.push(&read_f32_bytes(gg, &p("attn_k_norm.weight"))?),
                        )
                    } else {
                        (0, 0)
                    };
                    let wo = pack_matrix_from_gguf(gg, &p("attn_output.weight"))?;
                    let w_o = sb.push_mat(&wo);
                    let ffn_norm = sb.push(&read_f32_bytes(gg, &p("ffn_norm.weight"))?);
                    let wfg = pack_matrix_from_gguf(gg, &p("ffn_gate.weight"))?;
                    let wfu = pack_matrix_from_gguf(gg, &p("ffn_up.weight"))?;
                    let (w_fgu, w_fg, w_fu) = if let Some(merged) = PackedMatrix::concat_pair(&wfg, &wfu) {
                        let m = sb.push_mat(&merged);
                        (Some(m), m, m)
                    } else {
                        (None, sb.push_mat(&wfg), sb.push_mat(&wfu))
                    };
                    let wfd = pack_matrix_from_gguf(gg, &p("ffn_down.weight"))?;
                    let w_fd = sb.push_mat(&wfd);
                    Ok(LayerSlab {
                        slab: sb.finish(),
                        attn_norm,
                        w_q_k,
                        w_q,
                        w_k,
                        w_v,
                        qk_bias,
                        k_bias,
                        v_bias,
                        q_norm,
                        k_norm,
                        w_o,
                        ffn_norm,
                        w_fgu,
                        w_fg,
                        w_fu,
                        w_fd,
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let to_mat = |base: u64, m: MatOff| GpuMatrix {
            kind: m.0,
            qs_va: base + m.1 as u64,
            aux_va: base + m.2 as u64,
            aux2_va: if m.3 == 0 { 0 } else { base + m.3 as u64 },
            n_rows: m.4,
            k_dim: m.5,
        };
        let mut total_weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for (li, res) in layer_results.into_iter().enumerate() {
            let ls = res?;
            let id = dev.alloc_vram(ls.slab.len())?;
            let base = dev.buf(id).gpu_va;
            upload_chunked(dev, stg_id, base, &ls.slab)?;
            total_weight_bytes += ls.slab.len();
            let (ko, vo, kso, vso) = kv_offs[li];
            layers.push(DenseGqaLayerGpu {
                attn_norm: base + ls.attn_norm as u64,
                w_q_k: ls.w_q_k.map(|m| to_mat(base, m)),
                w_q: to_mat(base, ls.w_q),
                w_k: to_mat(base, ls.w_k),
                w_v: to_mat(base, ls.w_v),
                qk_bias: if has_bias { base + ls.qk_bias as u64 } else { 0 },
                k_bias: if has_bias && ls.w_q_k.is_none() { base + ls.k_bias as u64 } else { 0 },
                v_bias: if has_bias { base + ls.v_bias as u64 } else { 0 },
                q_norm: if has_qkn { base + ls.q_norm as u64 } else { 0 },
                k_norm: if has_qkn { base + ls.k_norm as u64 } else { 0 },
                w_o: to_mat(base, ls.w_o),
                ffn_norm: base + ls.ffn_norm as u64,
                w_ffn_gate_up: ls.w_fgu.map(|m| to_mat(base, m)),
                w_ffn_gate: to_mat(base, ls.w_fg),
                w_ffn_up: to_mat(base, ls.w_fu),
                w_ffn_down: to_mat(base, ls.w_fd),
                k_cache: va_kv_base + ko as u64,
                v_cache: va_kv_base + vo as u64,
                k_scale: if per_sc_bytes > 0 { va_kv_base + kso as u64 } else { 0 },
                v_scale: if per_sc_bytes > 0 { va_kv_base + vso as u64 } else { 0 },
            });
        }

        // 5. Pack & upload output_norm + output.weight (+ GPU Q4 embed_tokens if Q4_K)
        let out_norm_bytes = read_f32_bytes(&gguf, "output_norm.weight")?;
        let out_mat_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_mat = pack_large_matrix_parallel(&gguf, out_mat_name, n_threads)?;
        let mut hsb = SlabBuilder::new();
        let on_off = hsb.push(&out_norm_bytes);
        let ow_t = hsb.push_mat(&out_mat);
        let head_slab = hsb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(dev, stg_id, head_base, &head_slab)?;
        total_weight_bytes += head_slab.len();
        let va_output_norm = head_base + on_off as u64;
        let w_output = to_mat(head_base, ow_t);

        let w_embed_q4 = if out_mat_name == "token_embd.weight" && w_output.kind == QuantKind::Q4G32Bf16 {
            Some(w_output)
        } else if let Ok((ei, _)) = gguf.bytes("token_embd.weight") {
            if ei.ggml_type == GgmlType::Q4K && cfg.hidden_dim % 256 == 0 {
                let em = pack_large_matrix_parallel(&gguf, "token_embd.weight", n_threads)?;
                let mut esb = SlabBuilder::new();
                let et = esb.push_mat(&em);
                let eslab = esb.finish();
                let eid = dev.alloc_vram(eslab.len())?;
                let ebase = dev.buf(eid).gpu_va;
                upload_chunked(dev, stg_id, ebase, &eslab)?;
                total_weight_bytes += eslab.len();
                Some(to_mat(ebase, et))
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            cfg,
            tokenizer,
            gguf,
            max_seq,
            kv_format,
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
            total_kv_bytes,
            load_time_s: t0.elapsed().as_secs_f64(),
            m1_plan_cache: RefCell::new(None),
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_qkv: sb_va + o_qkv as u64,
            va_k_tmp: sb_va + o_ktmp as u64,
            va_v_tmp: sb_va + o_vtmp as u64,
            va_q_rot: sb_va + o_qrot as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_proj_out: sb_va + o_proj as u64,
            va_ffn_gate_up: sb_va + o_fgu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_a_q8: sb_va + o_aq8 as u64,
            va_a_q8_ds: sb_va + o_aq8_ds as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_kv_base,
        })
    }

    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        zero_vram_chunked(dev, self.stg_id, self.va_kv_base, self.total_kv_bytes)
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn kv_format(&self) -> Sm120KvFormat {
        self.kv_format
    }

    pub fn kv_format_label(&self) -> &'static str {
        match self.kv_format {
            Sm120KvFormat::Fp32 => "fp32",
            Sm120KvFormat::Q8G32 => "q8_g32",
        }
    }

    pub fn has_gpu_embed(&self) -> bool {
        self.w_embed_q4.is_some()
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_gemv_plan(0, 1, 1, 1).len()
    }

    /// Capture a host-RAM prefix checkpoint of all Dense GQA KV caches up to `used_seq`.
    pub fn save_state_snapshot(
        &self,
        dev: &mut VoltaDevice,
        used_seq: usize,
    ) -> Result<Sm120StateSnapshot, String> {
        if used_seq > self.max_seq {
            return Err(format!("save_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let (kv_bytes, sc_bytes) = match self.kv_format {
            Sm120KvFormat::Fp32 => (used_seq * kv_dim * 4, 0usize),
            Sm120KvFormat::Q8G32 => (used_seq * kv_dim, used_seq * (kv_dim / 32) * 4),
        };
        let mut gqa_k = Vec::with_capacity(self.layers.len());
        let mut gqa_v = Vec::with_capacity(self.layers.len());
        let mut gqa_ks = Vec::new();
        let mut gqa_vs = Vec::new();
        for layer in &self.layers {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            if kv_bytes > 0 {
                download_chunked(dev, self.stg_id, layer.k_cache, &mut kb)?;
                download_chunked(dev, self.stg_id, layer.v_cache, &mut vb)?;
            }
            gqa_k.push(kb);
            gqa_v.push(vb);
            if sc_bytes > 0 {
                let mut ksb = vec![0u8; sc_bytes];
                let mut vsb = vec![0u8; sc_bytes];
                download_chunked(dev, self.stg_id, layer.k_scale, &mut ksb)?;
                download_chunked(dev, self.stg_id, layer.v_scale, &mut vsb)?;
                gqa_ks.push(ksb);
                gqa_vs.push(vsb);
            }
        }
        Ok(Sm120StateSnapshot {
            used_seq,
            kv_format: self.kv_format,
            delta_conv: Vec::new(),
            delta_ssm: Vec::new(),
            gqa_k,
            gqa_v,
            gqa_ks,
            gqa_vs,
        })
    }

    /// Restore a previously captured host-RAM prefix checkpoint directly into VRAM.
    pub fn restore_state_snapshot(
        &mut self,
        dev: &mut VoltaDevice,
        snap: &Sm120StateSnapshot,
    ) -> Result<(), String> {
        if snap.kv_format != self.kv_format {
            return Err(format!(
                "restore_state_snapshot: format mismatch {:?} vs {:?}",
                snap.kv_format, self.kv_format
            ));
        }
        if snap.used_seq > self.max_seq {
            return Err(format!(
                "restore_state_snapshot: used_seq={} > max_seq={}",
                snap.used_seq, self.max_seq
            ));
        }
        if snap.gqa_k.len() != self.layers.len() {
            return Err(format!(
                "restore_state_snapshot: layer mismatch {} vs {}",
                snap.gqa_k.len(),
                self.layers.len()
            ));
        }
        for (li, layer) in self.layers.iter().enumerate() {
            if !snap.gqa_k[li].is_empty() {
                upload_chunked(dev, self.stg_id, layer.k_cache, &snap.gqa_k[li])?;
                upload_chunked(dev, self.stg_id, layer.v_cache, &snap.gqa_v[li])?;
            }
            if !snap.gqa_ks.is_empty() && !snap.gqa_ks[li].is_empty() {
                upload_chunked(dev, self.stg_id, layer.k_scale, &snap.gqa_ks[li])?;
                upload_chunked(dev, self.stg_id, layer.v_scale, &snap.gqa_vs[li])?;
            }
        }
        Ok(())
    }

    fn stage_input_tokens(&self, dev: &mut VoltaDevice, tokens: &[u32], m_pad: usize) -> Result<(), String> {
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
            let rb = info.ggml_type.tensor_nbytes(h).ok_or("unsupported token_embd type")?;
            let mut emb = vec![0.0f32; m_pad * h];
            for (i, &t) in tokens.iter().enumerate() {
                let tid = t as usize;
                dequant_ggml_row(info.ggml_type, &raw[tid * rb..(tid + 1) * rb], &mut emb[i * h..(i + 1) * h])?;
            }
            let bytes = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, emb.len() * 4) };
            upload_chunked(dev, self.stg_id, self.va_x, bytes)
        }
    }

    fn push_embed_if_gpu(&self, plan: &mut Vec<OpPlanEntry>, m: u32) {
        if let Some(em) = self.w_embed_q4 {
            let mut p = [0u8; 96];
            p[0..8].copy_from_slice(&em.qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&em.aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&self.in_toks_sys_va.to_le_bytes());
            p[24..32].copy_from_slice(&self.va_x.to_le_bytes());
            p[32..36].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
            plan.push((self.kernels.embed_q4g32, (m, 1, 1), p, 36, false));
        }
    }

    fn push_rmsnorm(&self, plan: &mut Vec<OpPlanEntry>, p_x: u64, p_w: u64, p_y: u64, m: u32, wait: bool) {
        let mut p = [0u8; 96];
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
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_delta.to_le_bytes());
        p[16..24].copy_from_slice(&p_w.to_le_bytes());
        p[24..32].copy_from_slice(&p_y.to_le_bytes());
        p[32..36].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
        p[36..40].copy_from_slice(&self.cfg.rms_norm_eps.to_le_bytes());
        plan.push((self.kernels.res_add_rmsnorm, (m, 1, 1), p, 40, wait));
    }

    fn push_bias(&self, plan: &mut Vec<OpPlanEntry>, p_x: u64, p_bias: u64, dim: u32, m: u16, wait: bool) {
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_bias.to_le_bytes());
        p[16..20].copy_from_slice(&dim.to_le_bytes());
        plan.push((self.kernels.vec_add_bias, (((dim / 4) + 255) / 256, m, 1), p, 20, wait));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quantize_kv_q8(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        p_src: u64,
        p_dst_q: u64,
        p_dst_s: u64,
        pos_base: u32,
        src_tok_stride: u32,
        m_rows: u16,
        wait: bool,
    ) {
        let nkv = self.cfg.n_kv_heads as u32;
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&p_dst_q.to_le_bytes());
        p[16..24].copy_from_slice(&p_dst_s.to_le_bytes());
        p[24..28].copy_from_slice(&pos_base.to_le_bytes());
        p[28..32].copy_from_slice(&nkv.to_le_bytes());
        p[32..36].copy_from_slice(&src_tok_stride.to_le_bytes());
        plan.push((self.kernels.quantize_kv_q8_d128, (nkv, m_rows, 1), p, 36, wait));
    }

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
        let mut p = [0u8; 96];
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
                _ => unreachable!(),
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
                _ => unreachable!(),
            };
            plan.push((k, (gx, grid_y, 1), p, 40, wait));
        }
    }

    fn push_f32_to_q8_1(&self, plan: &mut Vec<OpPlanEntry>, p_src: u64, m_real: u32, m_pad: u32, k_dim: u32, wait: bool) {
        let mut p = [0u8; 96];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&self.va_a_q8.to_le_bytes());
        p[16..24].copy_from_slice(&self.va_a_q8_ds.to_le_bytes());
        p[24..28].copy_from_slice(&m_real.to_le_bytes());
        p[28..32].copy_from_slice(&k_dim.to_le_bytes());
        let gx = ((k_dim / 32) + 63) / 64;
        plan.push((self.kernels.f32_to_q8_1_pad, (gx, m_pad as u16, 1), p, 32, wait));
    }

    fn push_imma_or_gemv(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        mat: GpuMatrix,
        p_x_f32: u64,
        p_y: u64,
        m_pad: u32,
        wait: bool,
    ) {
        if m_pad % 64 == 0 && mat.n_rows % 64 == 0 && mat.k_dim % 64 == 0 {
            let grid = (m_pad / 64, (mat.n_rows / 64) as u16, 1);
            let mut p = [0u8; 96];
            if mat.kind == QuantKind::Q6G16Bf16 {
                p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&mat.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_a_q8.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_a_q8_ds.to_le_bytes());
                p[40..48].copy_from_slice(&p_y.to_le_bytes());
                p[48..52].copy_from_slice(&mat.n_rows.to_le_bytes());
                p[52..56].copy_from_slice(&mat.k_dim.to_le_bytes());
                plan.push((self.kernels.imma_64x64x64_q6, grid, p, 56, wait));
            } else {
                p[0..8].copy_from_slice(&mat.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&mat.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_a_q8.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_a_q8_ds.to_le_bytes());
                p[32..40].copy_from_slice(&p_y.to_le_bytes());
                p[40..44].copy_from_slice(&mat.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&mat.k_dim.to_le_bytes());
                let k = match mat.kind {
                    QuantKind::Q4G32Bf16 => self.kernels.imma_64x64x64_q4,
                    QuantKind::Q5G32Bf16 => self.kernels.imma_64x64x64_q5,
                    QuantKind::Q8G32F32 => self.kernels.imma_64x64x64_q8,
                    QuantKind::Q6G16Bf16 => unreachable!(),
                };
                plan.push((k, grid, p, 48, wait));
            }
        } else {
            self.push_gemv_m(plan, mat, p_x_f32, p_y, 8, ((m_pad + 7) / 8) as u16, wait);
        }
    }

    fn push_argmax_rows(&self, plan: &mut Vec<OpPlanEntry>, m_rows: u16) {
        let mut p1 = [0u8; 96];
        p1[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
        p1[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p1[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p1[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
        plan.push((self.kernels.argmax_s1_multi, (256, m_rows, 1), p1, 28, true));

        let mut p2 = [0u8; 96];
        p2[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p2[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p2[16..24].copy_from_slice(&self.out_toks_sys_va.to_le_bytes());
        plan.push((self.kernels.argmax_s2_multi, (1, m_rows, 1), p2, 24, true));
    }

    fn rope_flags(&self) -> u32 {
        (if self.cfg.has_qk_norm { 1u32 } else { 0u32 })
            | (if self.cfg.rope_interleaved { 2u32 } else { 0u32 })
    }

    /// Build a fused `M = 1`, `M = 4`, or `M = 8` forward plan.
    /// `logits_mode`: `0` = no logits, `1` = last token only (`m_real - 1`), `2` = all `m_real` rows (speculative verify!).
    fn build_gemv_plan(&self, pos_base: u32, m_real: usize, m_pad: usize, logits_mode: u8) -> Vec<OpPlanEntry> {
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let q_dim = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let eps = self.cfg.rms_norm_eps;
        let flags = self.rope_flags();
        let m_u32 = m_pad as u32;
        let m_u16 = m_pad as u16;
        let m_real_u16 = m_real as u16;
        let (gemv_m, gemv_gy) = if m_pad >= 8 { (8usize, (m_pad / 8) as u16) } else { (m_pad, 1u16) };
        let is_q8 = self.kv_format == Sm120KvFormat::Q8G32;

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 14 + 8);
        self.push_embed_if_gpu(&mut plan, m_u32);
        self.push_rmsnorm(&mut plan, self.va_x, self.layers[0].attn_norm, self.va_x_norm, m_u32, self.w_embed_q4.is_some());

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < self.cfg.num_layers {
                Some(self.layers[li + 1].attn_norm)
            } else if logits_mode > 0 {
                Some(self.va_output_norm)
            } else {
                None
            };
            let v_dst = if is_q8 {
                self.va_v_tmp
            } else {
                layer.v_cache + (pos_base as u64) * (kv_dim as u64) * 4
            };
            let (qk_stride, k_src_va) = if let Some(wqk) = layer.w_q_k {
                self.push_gemv_m(&mut plan, wqk, self.va_x_norm, self.va_qkv, gemv_m, gemv_gy, true);
                self.push_gemv_m(&mut plan, layer.w_v, self.va_x_norm, v_dst, gemv_m, gemv_gy, false);
                (q_dim + kv_dim, self.va_qkv + (q_dim as u64) * 4)
            } else {
                self.push_gemv_m(&mut plan, layer.w_q, self.va_x_norm, self.va_qkv, gemv_m, gemv_gy, true);
                self.push_gemv_m(&mut plan, layer.w_k, self.va_x_norm, self.va_k_tmp, gemv_m, gemv_gy, false);
                self.push_gemv_m(&mut plan, layer.w_v, self.va_x_norm, v_dst, gemv_m, gemv_gy, false);
                (q_dim, self.va_k_tmp)
            };
            if self.cfg.has_qkv_bias {
                if layer.w_q_k.is_some() {
                    self.push_bias(&mut plan, self.va_qkv, layer.qk_bias, q_dim + kv_dim, m_u16, true);
                    self.push_bias(&mut plan, v_dst, layer.v_bias, kv_dim, m_u16, false);
                } else {
                    self.push_bias(&mut plan, self.va_qkv, layer.qk_bias, q_dim, m_u16, true);
                    self.push_bias(&mut plan, self.va_k_tmp, layer.k_bias, kv_dim, m_u16, false);
                    self.push_bias(&mut plan, v_dst, layer.v_bias, kv_dim, m_u16, false);
                }
            }
            // Concurrent Q RoPE (+ optional Q-norm) -> va_q_rot & K RoPE (+ optional K-norm) -> k_cache[pos] (or va_k_tmp for Q8!)
            {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                p[8..16].copy_from_slice(&layer.q_norm.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[40..44].copy_from_slice(&qk_stride.to_le_bytes());
                p[44..48].copy_from_slice(&q_dim.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&0u32.to_le_bytes());
                p[56..60].copy_from_slice(&eps.to_le_bytes());
                p[60..64].copy_from_slice(&flags.to_le_bytes());
                plan.push((self.kernels.head_rope_d128, (nh, m_u16, 1), p, 64, true));
            }
            {
                let k_stride = if layer.w_q_k.is_some() { q_dim + kv_dim } else { kv_dim };
                let k_dst = if is_q8 { self.va_k_tmp } else { layer.k_cache };
                let k_dst_pos = if is_q8 { 0u32 } else { pos_base };
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&k_src_va.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_norm.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                p[32..40].copy_from_slice(&k_dst.to_le_bytes());
                p[40..44].copy_from_slice(&k_stride.to_le_bytes());
                p[44..48].copy_from_slice(&kv_dim.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&k_dst_pos.to_le_bytes());
                p[56..60].copy_from_slice(&eps.to_le_bytes());
                p[60..64].copy_from_slice(&flags.to_le_bytes());
                plan.push((self.kernels.head_rope_d128, (nkv, m_u16, 1), p, 64, false));
            }
            if is_q8 {
                self.push_quantize_kv_q8(&mut plan, self.va_k_tmp, layer.k_cache, layer.k_scale, pos_base, kv_dim, m_real_u16, true);
                self.push_quantize_kv_q8(&mut plan, self.va_v_tmp, layer.v_cache, layer.v_scale, pos_base, kv_dim, m_real_u16, false);
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_cache.to_le_bytes());
                p[16..24].copy_from_slice(&layer.k_scale.to_le_bytes());
                p[24..32].copy_from_slice(&layer.v_cache.to_le_bytes());
                p[32..40].copy_from_slice(&layer.v_scale.to_le_bytes());
                p[40..48].copy_from_slice(&self.va_attn_out.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&nkv.to_le_bytes());
                p[56..60].copy_from_slice(&gqa.to_le_bytes());
                p[60..64].copy_from_slice(&scale.to_le_bytes());
                p[64..68].copy_from_slice(&nh.to_le_bytes());
                plan.push((self.kernels.attn_q8_splitk_d128, (nh, m_real_u16, 1), p, 68, true));
            } else {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_cache.to_le_bytes());
                p[16..24].copy_from_slice(&layer.v_cache.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_attn_out.to_le_bytes());
                p[32..36].copy_from_slice(&pos_base.to_le_bytes());
                p[36..40].copy_from_slice(&nkv.to_le_bytes());
                p[40..44].copy_from_slice(&gqa.to_le_bytes());
                p[44..48].copy_from_slice(&scale.to_le_bytes());
                p[48..52].copy_from_slice(&nh.to_le_bytes());
                plan.push((self.kernels.attn_splitk_d128, (nh, m_u16, 1), p, 52, true));
            }
            self.push_gemv_m(&mut plan, layer.w_o, self.va_attn_out, self.va_proj_out, gemv_m, gemv_gy, true);
            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_proj_out, layer.ffn_norm, self.va_x_norm, m_u32, true);

            if let Some(wfgu) = layer.w_ffn_gate_up {
                if m_pad == 1 && wfgu.kind == QuantKind::Q4G32Bf16 {
                    let mut p = [0u8; 96];
                    p[0..8].copy_from_slice(&wfgu.qs_va.to_le_bytes());
                    p[8..16].copy_from_slice(&wfgu.aux_va.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_x_norm.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                    p[32..36].copy_from_slice(&inter.to_le_bytes());
                    p[36..40].copy_from_slice(&wfgu.k_dim.to_le_bytes());
                    plan.push((self.kernels.gemv_q4g32_swiglu, ((inter + 7) / 8, 1, 1), p, 40, true));
                } else {
                    self.push_gemv_m(&mut plan, wfgu, self.va_x_norm, self.va_ffn_gate_up, gemv_m, gemv_gy, true);
                    let mut p = [0u8; 96];
                    p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                    p[16..20].copy_from_slice(&inter.to_le_bytes());
                    plan.push((self.kernels.swiglu_packed, (((inter / 4) + 255) / 256, m_u16, 1), p, 20, true));
                }
            } else {
                let up_va = self.va_ffn_gate_up + (m_pad as u64) * (inter as u64) * 4;
                self.push_gemv_m(&mut plan, layer.w_ffn_gate, self.va_x_norm, self.va_ffn_gate_up, gemv_m, gemv_gy, true);
                self.push_gemv_m(&mut plan, layer.w_ffn_up, self.va_x_norm, up_va, gemv_m, gemv_gy, false);
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&up_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nn) = next_norm {
                self.push_gemv_m(&mut plan, layer.w_ffn_down, self.va_ffn_act, self.va_proj_out, gemv_m, gemv_gy, true);
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_proj_out, nn, self.va_x_norm, m_u32, true);
            }
        }
        if logits_mode == 1 {
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_gemv_m(&mut plan, self.w_output, last_x, self.va_logits, 1, 1, true);
            self.push_argmax_rows(&mut plan, 1);
        } else if logits_mode == 2 {
            self.push_gemv_m(&mut plan, self.w_output, self.va_x_norm, self.va_logits, gemv_m, gemv_gy, true);
            self.push_argmax_rows(&mut plan, m_real_u16);
        }
        plan
    }

    fn build_imma_prefill_plan(&self, pos_base: u32, m_real: usize, compute_last_logits: bool) -> Vec<OpPlanEntry> {
        let m_pad = ((m_real + 63) & !63) as u32;
        let m_real_u32 = m_real as u32;
        let m_real_u16 = m_real as u16;
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let q_dim = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let eps = self.cfg.rms_norm_eps;
        let flags = self.rope_flags();
        let is_q8 = self.kv_format == Sm120KvFormat::Q8G32;

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 18 + 8);
        self.push_embed_if_gpu(&mut plan, m_real_u32);
        self.push_rmsnorm(&mut plan, self.va_x, self.layers[0].attn_norm, self.va_x_norm, m_real_u32, self.w_embed_q4.is_some());

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < self.cfg.num_layers {
                Some(self.layers[li + 1].attn_norm)
            } else if compute_last_logits {
                Some(self.va_output_norm)
            } else {
                None
            };
            self.push_f32_to_q8_1(&mut plan, self.va_x_norm, m_real_u32, m_pad, h, true);
            let v_dst = if is_q8 {
                self.va_v_tmp
            } else {
                layer.v_cache + (pos_base as u64) * (kv_dim as u64) * 4
            };
            let (qk_stride, k_src_va) = if let Some(wqk) = layer.w_q_k {
                self.push_imma_or_gemv(&mut plan, wqk, self.va_x_norm, self.va_qkv, m_pad, true);
                self.push_imma_or_gemv(&mut plan, layer.w_v, self.va_x_norm, v_dst, m_pad, false);
                (q_dim + kv_dim, self.va_qkv + (q_dim as u64) * 4)
            } else {
                self.push_imma_or_gemv(&mut plan, layer.w_q, self.va_x_norm, self.va_qkv, m_pad, true);
                self.push_imma_or_gemv(&mut plan, layer.w_k, self.va_x_norm, self.va_k_tmp, m_pad, false);
                self.push_imma_or_gemv(&mut plan, layer.w_v, self.va_x_norm, v_dst, m_pad, false);
                (q_dim, self.va_k_tmp)
            };
            if self.cfg.has_qkv_bias {
                if layer.w_q_k.is_some() {
                    self.push_bias(&mut plan, self.va_qkv, layer.qk_bias, q_dim + kv_dim, m_real_u16, true);
                    self.push_bias(&mut plan, v_dst, layer.v_bias, kv_dim, m_real_u16, false);
                } else {
                    self.push_bias(&mut plan, self.va_qkv, layer.qk_bias, q_dim, m_real_u16, true);
                    self.push_bias(&mut plan, self.va_k_tmp, layer.k_bias, kv_dim, m_real_u16, false);
                    self.push_bias(&mut plan, v_dst, layer.v_bias, kv_dim, m_real_u16, false);
                }
            }
            {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                p[8..16].copy_from_slice(&layer.q_norm.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[40..44].copy_from_slice(&qk_stride.to_le_bytes());
                p[44..48].copy_from_slice(&q_dim.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&0u32.to_le_bytes());
                p[56..60].copy_from_slice(&eps.to_le_bytes());
                p[60..64].copy_from_slice(&flags.to_le_bytes());
                plan.push((self.kernels.head_rope_d128, (nh, m_real_u16, 1), p, 64, true));
            }
            {
                let k_stride = if layer.w_q_k.is_some() { q_dim + kv_dim } else { kv_dim };
                let k_dst = if is_q8 { self.va_k_tmp } else { layer.k_cache };
                let k_dst_pos = if is_q8 { 0u32 } else { pos_base };
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&k_src_va.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_norm.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                p[32..40].copy_from_slice(&k_dst.to_le_bytes());
                p[40..44].copy_from_slice(&k_stride.to_le_bytes());
                p[44..48].copy_from_slice(&kv_dim.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&k_dst_pos.to_le_bytes());
                p[56..60].copy_from_slice(&eps.to_le_bytes());
                p[60..64].copy_from_slice(&flags.to_le_bytes());
                plan.push((self.kernels.head_rope_d128, (nkv, m_real_u16, 1), p, 64, false));
            }
            if is_q8 {
                self.push_quantize_kv_q8(&mut plan, self.va_k_tmp, layer.k_cache, layer.k_scale, pos_base, kv_dim, m_real_u16, true);
                self.push_quantize_kv_q8(&mut plan, self.va_v_tmp, layer.v_cache, layer.v_scale, pos_base, kv_dim, m_real_u16, false);
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_cache.to_le_bytes());
                p[16..24].copy_from_slice(&layer.k_scale.to_le_bytes());
                p[24..32].copy_from_slice(&layer.v_cache.to_le_bytes());
                p[32..40].copy_from_slice(&layer.v_scale.to_le_bytes());
                p[40..48].copy_from_slice(&self.va_attn_out.to_le_bytes());
                p[48..52].copy_from_slice(&pos_base.to_le_bytes());
                p[52..56].copy_from_slice(&nkv.to_le_bytes());
                p[56..60].copy_from_slice(&gqa.to_le_bytes());
                p[60..64].copy_from_slice(&scale.to_le_bytes());
                p[64..68].copy_from_slice(&(nh | (m_real_u32 << 16)).to_le_bytes());
                plan.push((self.kernels.attn_q8_br8_d128, (nh, ((m_real + 7) / 8) as u16, 1), p, 68, true));
            } else {
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[8..16].copy_from_slice(&layer.k_cache.to_le_bytes());
                p[16..24].copy_from_slice(&layer.v_cache.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_attn_out.to_le_bytes());
                p[32..36].copy_from_slice(&pos_base.to_le_bytes());
                p[36..40].copy_from_slice(&nkv.to_le_bytes());
                p[40..44].copy_from_slice(&gqa.to_le_bytes());
                p[44..48].copy_from_slice(&scale.to_le_bytes());
                p[48..52].copy_from_slice(&(nh | (m_real_u32 << 16)).to_le_bytes());
                plan.push((self.kernels.attn_br8_d128, (nh, ((m_real + 7) / 8) as u16, 1), p, 52, true));
            }
            self.push_f32_to_q8_1(&mut plan, self.va_attn_out, m_real_u32, m_pad, q_dim, true);
            self.push_imma_or_gemv(&mut plan, layer.w_o, self.va_attn_out, self.va_proj_out, m_pad, true);
            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_proj_out, layer.ffn_norm, self.va_x_norm, m_real_u32, true);

            self.push_f32_to_q8_1(&mut plan, self.va_x_norm, m_real_u32, m_pad, h, true);
            if let Some(wfgu) = layer.w_ffn_gate_up {
                self.push_imma_or_gemv(&mut plan, wfgu, self.va_x_norm, self.va_ffn_gate_up, m_pad, true);
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[16..20].copy_from_slice(&inter.to_le_bytes());
                plan.push((self.kernels.swiglu_packed, (((inter / 4) + 255) / 256, m_real_u16, 1), p, 20, true));
            } else {
                let up_va = self.va_ffn_gate_up + (m_pad as u64) * (inter as u64) * 4;
                self.push_imma_or_gemv(&mut plan, layer.w_ffn_gate, self.va_x_norm, self.va_ffn_gate_up, m_pad, true);
                self.push_imma_or_gemv(&mut plan, layer.w_ffn_up, self.va_x_norm, up_va, m_pad, false);
                let mut p = [0u8; 96];
                p[0..8].copy_from_slice(&self.va_ffn_gate_up.to_le_bytes());
                p[8..16].copy_from_slice(&up_va.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_real_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_real_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nn) = next_norm {
                self.push_f32_to_q8_1(&mut plan, self.va_ffn_act, m_real_u32, m_pad, inter, true);
                self.push_imma_or_gemv(&mut plan, layer.w_ffn_down, self.va_ffn_act, self.va_proj_out, m_pad, true);
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_proj_out, nn, self.va_x_norm, m_real_u32, true);
            }
        }
        if compute_last_logits {
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_gemv_m(&mut plan, self.w_output, last_x, self.va_logits, 1, 1, true);
            self.push_argmax_rows(&mut plan, 1);
        }
        plan
    }

    fn execute_plan(dev: &mut VoltaDevice, plan: &[OpPlanEntry], use_fast: bool) -> Result<u64, String> {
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
            while end < ops.len() && !ops[end].wait_before {
                end -= 1;
            }
            let slice = &ops[start..end];
            if use_fast {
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

    fn index_m1_patches(&self, plan: &[OpPlanEntry]) -> Vec<LayerM1Patch> {
        let mut out = Vec::with_capacity(self.layers.len());
        let mut li = 0usize;
        for (i, op) in plan.iter().enumerate() {
            if op.0.va == self.kernels.attn_splitk_d128.va {
                let layer = &self.layers[li];
                li += 1;
                let q_rope_idx = i - 2;
                let k_rope_idx = i - 1;
                let (v_bias_idx, v_op_idx) = if self.cfg.has_qkv_bias {
                    let vbi = i - 3;
                    let mut j = vbi;
                    while j > 0 && plan[j].0.va == self.kernels.vec_add_bias.va {
                        j -= 1;
                    }
                    (Some(vbi), j)
                } else {
                    (None, i - 3)
                };
                let v_py_off = if layer.w_v.kind == QuantKind::Q6G16Bf16 { 32 } else { 24 };
                out.push(LayerM1Patch {
                    v_op_idx: Some((v_op_idx, v_py_off, layer.v_cache)),
                    v_bias_idx,
                    q_rope_idx,
                    k_rope_idx,
                    quant_kv_idxs: None,
                    attn_idx: i,
                    attn_pos_off: 32,
                });
            } else if op.0.va == self.kernels.attn_q8_splitk_d128.va {
                li += 1;
                out.push(LayerM1Patch {
                    v_op_idx: None,
                    v_bias_idx: None,
                    q_rope_idx: i - 4,
                    k_rope_idx: i - 3,
                    quant_kv_idxs: Some((i - 2, i - 1)),
                    attn_idx: i,
                    attn_pos_off: 48,
                });
            }
        }
        out
    }

    #[inline]
    fn read_out_token(&self, dev: &VoltaDevice) -> u32 {
        let sl = dev.buf(self.out_toks_sys_id).as_slice();
        u32::from_le_bytes(sl[0..4].try_into().unwrap())
    }

    #[inline]
    fn read_out_tokens(&self, dev: &VoltaDevice, n: usize) -> Vec<u32> {
        let sl = dev.buf(self.out_toks_sys_id).as_slice();
        (0..n)
            .map(|i| u32::from_le_bytes(sl[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }

    pub fn read_logits_f32(&self, dev: &mut VoltaDevice, dst: &mut [f32]) -> Result<(), String> {
        let v = self.cfg.vocab_size;
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, v * 4) };
        download_chunked(dev, self.stg_id, self.va_logits, bytes)
    }

    pub fn step_token(
        &self,
        dev: &mut VoltaDevice,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        use_fast: bool,
    ) -> Result<(u32, u64), String> {
        if (pos as usize) >= self.max_seq {
            return Err(format!("pos={pos} exceeds max_seq={}", self.max_seq));
        }
        self.stage_input_tokens(dev, &[token_id], 1)?;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u64;
        let mut cache = self.m1_plan_cache.borrow_mut();
        let rebuild = match cache.as_ref() {
            Some(c) => c.compute_logits != compute_logits,
            None => true,
        };
        if rebuild {
            let plan = self.build_gemv_plan(pos, 1, 1, if compute_logits { 1 } else { 0 });
            let patches = self.index_m1_patches(&plan);
            *cache = Some(CachedM1Plan {
                compute_logits,
                plan,
                patches,
            });
        } else {
            let c = cache.as_mut().unwrap();
            let pos_le = pos.to_le_bytes();
            let v_off = (pos as u64) * kv_dim * 4;
            for gp in &c.patches {
                if let Some((v_op_idx, v_py_off, v_cache_base)) = gp.v_op_idx {
                    let v_dst = (v_cache_base + v_off).to_le_bytes();
                    c.plan[v_op_idx].2[v_py_off..v_py_off + 8].copy_from_slice(&v_dst);
                    if let Some(vbi) = gp.v_bias_idx {
                        c.plan[vbi].2[0..8].copy_from_slice(&v_dst);
                    }
                }
                c.plan[gp.q_rope_idx].2[48..52].copy_from_slice(&pos_le);
                c.plan[gp.k_rope_idx].2[48..52].copy_from_slice(&pos_le);
                if let Some((qk_idx, qv_idx)) = gp.quant_kv_idxs {
                    c.plan[qk_idx].2[24..28].copy_from_slice(&pos_le);
                    c.plan[qv_idx].2[24..28].copy_from_slice(&pos_le);
                } else {
                    c.plan[gp.k_rope_idx].2[52..56].copy_from_slice(&pos_le);
                }
                c.plan[gp.attn_idx].2[gp.attn_pos_off..gp.attn_pos_off + 4].copy_from_slice(&pos_le);
            }
        }
        let gpu_ns = Self::execute_plan(dev, &cache.as_ref().unwrap().plan, use_fast)?;
        Ok((if compute_logits { self.read_out_token(dev) } else { 0 }, gpu_ns))
    }

    /// 100% lossless speculative verification for Dense GQA (`M = 4` or `M = 8` batched single weight read):
    /// verifies `[cur_tok, draft_toks[0..k]]` in ONE GDDR7 weight pass with **0.00 ms rollback**
    /// (causal attention only reads KV `< pos_new`, so rejected tail KV slots are naturally overwritten!).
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
        let m_pad = if m_real <= 4 { 4usize } else { 8usize };
        if (pos as usize) + m_pad > self.max_seq {
            let (nt, _) = self.step_token(dev, cur_tok, pos, true, true)?;
            return Ok((vec![nt], false));
        }
        let mut batch = Vec::with_capacity(m_real);
        batch.push(cur_tok);
        batch.extend_from_slice(&draft_toks[..k]);
        self.stage_input_tokens(dev, &batch, m_pad)?;
        let plan = self.build_gemv_plan(pos, m_real, m_pad, 2);
        Self::execute_plan(dev, &plan, true)?;
        let out_toks = self.read_out_tokens(dev, m_real);

        let mut accepted = Vec::with_capacity(m_real);
        let mut n_match = 0usize;
        while n_match < k && out_toks[n_match] == draft_toks[n_match] {
            accepted.push(draft_toks[n_match]);
            n_match += 1;
        }
        accepted.push(out_toks[n_match]);
        let did_rollback = n_match < k;
        Ok((accepted, did_rollback))
    }

    pub fn prefill_tokens(
        &mut self,
        dev: &mut VoltaDevice,
        tokens: &[u32],
        start_pos: u32,
        compute_last_logits: bool,
        allow_imma: bool,
    ) -> Result<(u32, u64), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens requires >= 1 token".into());
        }
        if (start_pos as usize) + tokens.len() > self.max_seq {
            return Err(format!("prefill exceeds max_seq={}", self.max_seq));
        }
        let t0 = Instant::now();
        let mut off = 0usize;
        let mut next_tok = 0u32;
        while off < tokens.len() {
            let rem = tokens.len() - off;
            let pos = start_pos + off as u32;
            if allow_imma && rem >= PREFILL_IMMA_MIN_TOKENS {
                let chunk = rem.min(PREFILL_MAX_CHUNK);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], chunk)?;
                let plan = self.build_imma_prefill_plan(pos, chunk, is_last && compute_last_logits);
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev);
                }
                off += chunk;
            } else if rem >= 5 {
                let chunk = rem.min(8);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], 8)?;
                let plan = self.build_gemv_plan(pos, chunk, 8, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev);
                }
                off += chunk;
            } else if rem >= 2 {
                let chunk = rem.min(4);
                let is_last = off + chunk == tokens.len();
                self.stage_input_tokens(dev, &tokens[off..off + chunk], 4)?;
                let plan = self.build_gemv_plan(pos, chunk, 4, if is_last && compute_last_logits { 1 } else { 0 });
                Self::execute_plan(dev, &plan, true)?;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev);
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

    pub fn generate_greedy(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        max_new: usize,
    ) -> Result<(Vec<u32>, DenseGqaSm120Stats), String> {
        self.reset_state(dev)?;
        let (mut next_tok, pf_ns) = self.prefill_tokens(dev, prompt_tokens, 0, true, true)?;
        let prefill_ms = pf_ns as f64 / 1e6;
        let mut pos = prompt_tokens.len() as u32;
        let mut gen = Vec::with_capacity(max_new);
        let t_dec = Instant::now();
        while gen.len() < max_new && (pos as usize) < self.max_seq {
            if self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            gen.push(next_tok);
            if gen.len() >= max_new || (pos as usize) + 1 >= self.max_seq {
                break;
            }
            let (nt, _) = self.step_token(dev, next_tok, pos, true, true)?;
            next_tok = nt;
            pos += 1;
        }
        let decode_s = t_dec.elapsed().as_secs_f64();
        let stats = DenseGqaSm120Stats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: gen.len(),
            prefill_ms,
            prefill_tok_s: (prompt_tokens.len() as f64) / (prefill_ms * 1e-3).max(1e-9),
            decode_ms: decode_s * 1e3,
            decode_tok_s: (gen.len() as f64) / decode_s.max(1e-9),
        };
        Ok((gen, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_sampled<F>(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        sampling: &SamplingParams,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> Result<(String, String, DenseGqaSm120Stats), String>
    where
        F: FnMut(&str),
    {
        let max_new = sampling.max_tokens.max(1);
        let greedy = sampling.temperature <= 1e-6 && !sampling.has_penalties();
        let mut rng = Rng64::from_seed(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15));
        let mut logits = if greedy { Vec::new() } else { vec![0.0f32; self.cfg.vocab_size] };
        self.reset_state(dev)?;
        let (mut next_tok, pf_ns) = self.prefill_tokens(dev, prompt_tokens, 0, true, true)?;
        let prefill_ms = pf_ns as f64 / 1e6;
        let mut history = prompt_tokens.to_vec();
        if !greedy {
            self.read_logits_f32(dev, &mut logits)?;
            next_tok = sample_from_logits(&mut logits, sampling, &history, &mut rng);
        }
        let mut pos = prompt_tokens.len() as u32;
        let mut gen = Vec::with_capacity(max_new.min(4096));
        let mut decoded_len = 0usize;
        let mut content = String::new();
        let mut finish_reason = "length".to_string();
        let t_dec = Instant::now();
        while gen.len() < max_new && (pos as usize) < self.max_seq {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled".to_string();
                break;
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                finish_reason = "stop".to_string();
                break;
            }
            gen.push(next_tok);
            history.push(next_tok);
            let full = self.tokenizer.decode(&gen);
            if full.len() > decoded_len {
                let mut end = full.len();
                while end > decoded_len && full[..end].ends_with('\u{FFFD}') {
                    end -= '\u{FFFD}'.len_utf8();
                }
                if end > decoded_len {
                    let piece = &full[decoded_len..end];
                    decoded_len = end;
                    content.push_str(piece);
                    on_delta(piece);
                }
            }
            if gen.len() >= max_new || (pos as usize) + 1 >= self.max_seq {
                break;
            }
            let (nt_arg, _) = self.step_token(dev, next_tok, pos, true, true)?;
            next_tok = if greedy {
                nt_arg
            } else {
                self.read_logits_f32(dev, &mut logits)?;
                sample_from_logits(&mut logits, sampling, &history, &mut rng)
            };
            pos += 1;
        }
        let decode_s = t_dec.elapsed().as_secs_f64();
        let stats = DenseGqaSm120Stats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: gen.len(),
            prefill_ms,
            prefill_tok_s: (prompt_tokens.len() as f64) / (prefill_ms * 1e-3).max(1e-9),
            decode_ms: decode_s * 1e3,
            decode_tok_s: (gen.len() as f64) / decode_s.max(1e-9),
        };
        Ok((finish_reason, content, stats))
    }

    /// Streaming OpenAI-ready generation resuming from a restored prefix snapshot at `prefix_matched`:
    /// supports lossless `SamDrafter` speculative decoding (`M = 4` / `M = 8` single-pass verify,
    /// 0.00 ms rollback), OpenAI `prediction`, `<think>...</think>` separation (Qwen3),
    /// full sampling (`temperature`/`top_k`/`top_p`/`min_p`/penalties/`seed`), `stop` strings, and cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_sampled_from_prefix<F>(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        prefix_matched: usize,
        sampling: &SamplingParams,
        use_spec: bool,
        start_in_think: bool,
        prediction_tokens: Option<&[u32]>,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> Result<(String, String, String, Qwen35SpecStats), String>
    where
        F: FnMut(&str, bool),
    {
        if prefix_matched >= prompt_tokens.len() {
            return Err(format!(
                "prefix_matched={prefix_matched} must be < prompt_tokens.len()={}",
                prompt_tokens.len()
            ));
        }
        let max_new = sampling.max_tokens.max(1);
        let greedy_fast = sampling.temperature <= 1e-6 && !sampling.has_penalties();
        let mut rng = Rng64::from_seed(sampling.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
        }));
        let mut logits_buf = if greedy_fast {
            Vec::new()
        } else {
            vec![0.0f32; self.cfg.vocab_size]
        };

        if prefix_matched == 0 {
            self.reset_state(dev)?;
        }
        let tail_tokens = &prompt_tokens[prefix_matched..];
        let (mut next_tok, pf_ns) =
            self.prefill_tokens(dev, tail_tokens, prefix_matched as u32, true, true)?;
        let prefill_ms = pf_ns as f64 / 1e6;
        let mut pos = prompt_tokens.len() as u32;

        let mut history = Vec::with_capacity(prompt_tokens.len() + max_new + 8);
        history.extend_from_slice(prompt_tokens);
        if !greedy_fast {
            self.read_logits_f32(dev, &mut logits_buf)?;
            next_tok = sample_from_logits(&mut logits_buf, sampling, &history, &mut rng);
        }

        let mut sam = SamDrafter::new();
        if let Some(pt) = prediction_tokens {
            sam.set_prediction(pt);
        }
        let mut consec_misses = 0u32;
        let mut generated: Vec<u32> = Vec::with_capacity(max_new.min(4096));
        let mut decoded_len = 0usize;
        let mut in_think = start_in_think;
        let mut pending_tag = String::new();
        let mut reasoning_text = String::new();
        let mut content_text = String::new();
        let mut finish_reason = "length".to_string();

        let mut stats = Qwen35SpecStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            prefill_tok_s: (tail_tokens.len() as f64) / (prefill_ms * 1e-3).max(1e-9),
            ..Default::default()
        };

        let emit_text = |chunk: &str,
                         in_think: &mut bool,
                         pending_tag: &mut String,
                         reasoning_text: &mut String,
                         content_text: &mut String,
                         on_delta: &mut F| {
            if chunk.is_empty() {
                return;
            }
            if !*in_think {
                content_text.push_str(chunk);
                on_delta(chunk, false);
                return;
            }
            pending_tag.push_str(chunk);
            if let Some(idx) = pending_tag.find("</think>") {
                let before = &pending_tag[..idx];
                if !before.is_empty() {
                    reasoning_text.push_str(before);
                    on_delta(before, true);
                }
                let after = pending_tag[idx + "</think>".len()..].trim_start_matches('\n').to_string();
                pending_tag.clear();
                *in_think = false;
                if !after.is_empty() {
                    content_text.push_str(&after);
                    on_delta(&after, false);
                }
            } else {
                let keep = (1..pending_tag.len().min("</think>".len()))
                    .rev()
                    .find(|&k| {
                        pending_tag.is_char_boundary(pending_tag.len() - k)
                            && "</think>".starts_with(&pending_tag[pending_tag.len() - k..])
                    })
                    .unwrap_or(0);
                let safe_end = pending_tag.len() - keep;
                if safe_end > 0 {
                    let out = pending_tag[..safe_end].to_string();
                    pending_tag.drain(..safe_end);
                    reasoning_text.push_str(&out);
                    on_delta(&out, true);
                }
            }
        };

        let flush_new_tokens = |tok: &GgufBpeTokenizer,
                                generated: &[u32],
                                decoded_len: &mut usize,
                                in_think: &mut bool,
                                pending_tag: &mut String,
                                reasoning_text: &mut String,
                                content_text: &mut String,
                                on_delta: &mut F|
         -> bool {
            let full = tok.decode(generated);
            if full.len() > *decoded_len {
                let mut end = full.len();
                while end > *decoded_len && full[..end].ends_with('\u{FFFD}') {
                    end -= '\u{FFFD}'.len_utf8();
                }
                if end > *decoded_len {
                    let piece = &full[*decoded_len..end];
                    *decoded_len = end;
                    emit_text(piece, in_think, pending_tag, reasoning_text, content_text, on_delta);
                }
            }
            if !sampling.stop.is_empty() {
                for s in &sampling.stop {
                    if !s.is_empty() && content_text.ends_with(s.as_str()) {
                        let new_len = content_text.len() - s.len();
                        content_text.truncate(new_len);
                        return true;
                    }
                }
            }
            false
        };

        let t_dec = Instant::now();
        while generated.len() < max_new && (pos as usize) < self.max_seq {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled".to_string();
                break;
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                finish_reason = "stop".to_string();
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            if flush_new_tokens(
                &self.tokenizer,
                &generated,
                &mut decoded_len,
                &mut in_think,
                &mut pending_tag,
                &mut reasoning_text,
                &mut content_text,
                &mut on_delta,
            ) {
                finish_reason = "stop".to_string();
                break;
            }
            if generated.len() >= max_new || (pos as usize) + 1 >= self.max_seq {
                break;
            }

            let remaining = max_new - generated.len();
            let draft = if greedy_fast
                && use_spec
                && remaining >= 2
                && (pos as usize) + SPEC_MAX_BATCH <= self.max_seq
            {
                let max_d = remaining.min(SPEC_MAX_BATCH - 1);
                let pred_draft = prediction_tokens.and_then(|pt| {
                    if history.len() < 3 || pt.len() < 4 {
                        return None;
                    }
                    let max_m = history.len().min(32).min(pt.len());
                    for mlen in (3..=max_m).rev() {
                        let tail = &history[history.len() - mlen..];
                        if let Some(idx) = pt.windows(mlen).position(|w| w == tail) {
                            let start = idx + mlen;
                            let avail = (pt.len() - start).min(max_d);
                            if avail >= 2 {
                                return Some(pt[start..start + avail].to_vec());
                            }
                        }
                    }
                    None
                });
                if pred_draft.is_some() {
                    pred_draft
                } else if let Some(toks) = sam.draft_for_dspark(&history, max_d, max_d) {
                    Some(toks)
                } else if let Some(cf) = sam.draft_copy_first(&history, max_d, true) {
                    Some(cf.tokens)
                } else if consec_misses == 0 && history.len() >= 6 {
                    let tail3 = &history[history.len() - 3..];
                    let search = &history[..history.len() - 3];
                    search.windows(3).rposition(|w| w == tail3).and_then(|idx| {
                        let start = idx + 3;
                        let avail = (history.len() - start).min(max_d);
                        if avail >= 2 {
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
                stats.spec_m16_steps += 1;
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
                let n_acc = accepted.len();
                let mut stopped = false;
                for &tok in &accepted[..n_acc - 1] {
                    if self.cfg.eos_token_ids.contains(&tok) {
                        finish_reason = "stop".to_string();
                        stopped = true;
                        break;
                    }
                    if generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                    generated.push(tok);
                    history.push(tok);
                }
                if flush_new_tokens(
                    &self.tokenizer,
                    &generated,
                    &mut decoded_len,
                    &mut in_think,
                    &mut pending_tag,
                    &mut reasoning_text,
                    &mut content_text,
                    &mut on_delta,
                ) {
                    finish_reason = "stop".to_string();
                    stopped = true;
                }
                if stopped {
                    break;
                }
                next_tok = accepted[n_acc - 1];
            } else {
                let (nt_arg, _) = self.step_token(dev, next_tok, pos, true, true)?;
                let nt = if greedy_fast {
                    nt_arg
                } else {
                    self.read_logits_f32(dev, &mut logits_buf)?;
                    sample_from_logits(&mut logits_buf, sampling, &history, &mut rng)
                };
                stats.total_steps += 1;
                stats.m1_steps += 1;
                if consec_misses > 0 {
                    consec_misses -= 1;
                }
                pos += 1;
                next_tok = nt;
            }
        }

        if !pending_tag.is_empty() {
            let rem = std::mem::take(&mut pending_tag);
            if in_think {
                reasoning_text.push_str(&rem);
                on_delta(&rem, true);
            } else {
                content_text.push_str(&rem);
                on_delta(&rem, false);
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
        Ok((finish_reason, reasoning_text, content_text, stats))
    }
}
