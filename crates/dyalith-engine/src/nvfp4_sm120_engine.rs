//! Bare-metal GPU-resident Blackwell (`sm_120a`, GB20x) Native **NVFP4 (`W4A16_NVFP4`) + FP8 (`F8_E4M3`)
//! + BF16 SafeTensors** Qwen3.5 Hybrid DeltaNet + GQA Inference Engine — ZERO CUDA, ZERO external crates.
//!
//! Designed for HuggingFace / ModelOpt NVFP4 + FP8 checkpoints such as `Ornith-1.5-9B-NVFP4`
//! (`Qwen3_5ForConditionalGeneration`):
//! - Keeps EVERY weight tensor in its **100% native SafeTensors format** (`U8` packed `E2M1x2` +
//!   `F8_E4M3` per-16 scale + `F32` `weight_scale_2` for MLPs & `lm_head`; `F8_E4M3` + `F32`
//!   `weight_scale` for DeltaNet & GQA attention; `BF16` for `embed_tokens`, `in_proj_a`/`in_proj_b`).
//! - Handles all HuggingFace Qwen3.5 conventions automatically: zero-centered `+1.0` RMSNorm
//!   weights (skipping `+1.0` on `linear_attn.norm`), `-exp(A_log)`, and grouped->tiled V-head permutation.
//! - `M = 1` decode: GDDR7-saturated native `gemv_nvfp4_e4m3_f32_sm120` & `gemv_fp8_e4m3_f32_sm120`
//!   (3 KiB `E2M1x2` + `FP8_E4M3` SMEM LUTs, 0.0 ULP decode) + cached `ReplayTemplate` + `DEPENDENT_QMD`!
//! - Prefill (`M >= 64`): `dequant_nvfp4_to_bf16` / `dequant_fp8_to_bf16` + **`102.7 TFLOP/s`
//!   `HMMA.16816.F32.BF16` (`128×128`) Tensor Cores** + `Br = 8` FlashAttention + split DeltaNet!

use std::cell::RefCell;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
use dyalith_core::ir_contract::IsaBackend;
use dyalith_formats::gguf::GgufBpeTokenizer;
use dyalith_formats::qwen35_loader::{Qwen35ArchConfig, Qwen35ModelSource, Qwen35Source};
use dyalith_formats::safetensors::{SafeTensorsSet, StDtype};
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm120::gemm_sm120::{
    emit_gemm_128x128_sm120, emit_omma_gemm_128x128x128_nvfp4_sm120, Sm120GemmKind,
};
use dyalith_isa_sm120::native_models_sm120::{
    build_nvfp4_fp8_lut_bytes, emit_dequant_fp8_to_bf16_sm120, emit_dequant_nvfp4_to_bf16_sm120,
    emit_embed_lookup_bf16_f32_sm120, emit_f32_to_fp8_e4m3_pad_sm120, emit_f32_to_nvfp4_pad_sm120,
    emit_gemv_bf16_multi_f32_sm120, emit_gemv_fp8_e4m3_f32_sm120, emit_gemv_nvfp4_e4m3_f32_sm120,
    emit_gemv_nvfp4_swiglu_f32_sm120,
};
use dyalith_isa_sm120::ops_sm120::{emit_rmsnorm_f32_sm120, emit_swiglu_f32_sm120};
use dyalith_isa_sm120::qwen35_batched_sm120::{
    emit_argmax_f32_stage1_multi_sm120, emit_argmax_f32_stage2_multi_sm120,
    emit_attention_causal_br8_d256_gated_f32_sm120,
    emit_attention_causal_multi_d256_gated_f32_sm120, emit_conv1d_silu_k4_multi_f32_sm120,
    emit_deltanet_multi_d128_f32_sm120, emit_deltanet_prep_multi_f32_sm120,
    emit_deltanet_slim_multi_d128_f32_sm120, emit_f32_to_bf16_pad_sm120,
    emit_qwen35_head_norm_rope_d256_multi_sm120, emit_res_add_rmsnorm_f32_sm120,
    emit_rmsnorm_gated_d128_multi_f32_sm120, emit_swiglu_packed_f32_sm120,
};
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;
use dyalith_sampling::sampling::{sample_from_logits, Rng64};

use crate::qwen35_sm120_engine::{
    build_partial_rope_tables, Qwen35SpecStats, Sm120KvFormat, Sm120StateSnapshot,
};

const PREFILL_MAX_CHUNK: usize = 512;
const PREFILL_HMMA_MIN_TOKENS: usize = 64;

#[inline]
fn wc_store_fence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[derive(Clone, Copy, Debug)]
enum NativeMatKind {
    Nvfp4 { scale_va: u64, global_scale: f32 },
    Fp8 { weight_scale: f32 },
    Bf16,
}

#[derive(Clone, Copy, Debug)]
struct NativeMatrix {
    w_va: u64,
    n_rows: u32,
    k_dim: u32,
    kind: NativeMatKind,
}

#[derive(Clone, Copy)]
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

struct Nvfp4Kernels {
    rmsnorm: UploadedKernel,
    res_add_rmsnorm: UploadedKernel,
    embed_bf16: UploadedKernel,
    swiglu: UploadedKernel,
    swiglu_packed: UploadedKernel,
    gemv_bf16_multi: UploadedKernel,
    gemv_nvfp4: UploadedKernel,
    gemv_nvfp4_swiglu: UploadedKernel,
    gemv_fp8: UploadedKernel,
    dequant_nvfp4_bf16: UploadedKernel,
    dequant_fp8_bf16: UploadedKernel,
    f32_to_bf16_pad: UploadedKernel,
    f32_to_nvfp4_pad: UploadedKernel,
    f32_to_fp8_pad: UploadedKernel,
    gemm_128x128_bf16: UploadedKernel,
    qmma_128x128_fp8: UploadedKernel,
    omma_128x128_nvfp4: UploadedKernel,
    conv1d_silu_multi: UploadedKernel,
    deltanet_multi: UploadedKernel,
    deltanet_prep_multi: UploadedKernel,
    deltanet_slim_multi: UploadedKernel,
    rmsnorm_gated_multi: UploadedKernel,
    head_norm_rope_multi: UploadedKernel,
    attn_causal_multi: UploadedKernel,
    attn_causal_br8: UploadedKernel,
    argmax_s1_multi: UploadedKernel,
    argmax_s2_multi: UploadedKernel,
}

struct DeltaNetLayerGpu {
    attn_norm: u64,
    w_qkv: NativeMatrix,
    w_gate: NativeMatrix,
    w_alpha_beta: NativeMatrix,
    ssm_conv1d_w: u64,
    ssm_dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    w_ssm_out: NativeMatrix,
    post_attn_norm: u64,
    ffn_gate_up_fused: bool,
    w_ffn_gate: NativeMatrix,
    w_ffn_up: NativeMatrix,
    w_ffn_down: NativeMatrix,
    conv_state: [u64; 2],
    ssm_state: [u64; 2],
}

struct FullGqaLayerGpu {
    attn_norm: u64,
    w_q: NativeMatrix,
    w_k: NativeMatrix,
    w_v: NativeMatrix,
    attn_q_norm: u64,
    attn_k_norm: u64,
    w_o: NativeMatrix,
    post_attn_norm: u64,
    ffn_gate_up_fused: bool,
    w_ffn_gate: NativeMatrix,
    w_ffn_up: NativeMatrix,
    w_ffn_down: NativeMatrix,
    k_cache: u64,
    v_cache: u64,
}

enum Nvfp4LayerGpu {
    DeltaNet(DeltaNetLayerGpu),
    FullGqa(FullGqaLayerGpu),
}

type OpPlanEntry = (UploadedKernel, (u32, u16, u16), [u8; 64], usize, bool);

#[derive(Clone, Copy)]
struct GqaM1Patch {
    v_op_idx: usize,
    v_py_off: usize,
    v_cache_base: u64,
    q_rope_idx: usize,
    k_rope_idx: usize,
    attn_idx: usize,
}

struct CachedM1Plan {
    state_bank: usize,
    compute_logits: bool,
    plan: Vec<OpPlanEntry>,
    patches: Vec<GqaM1Patch>,
}

/// Statistics for Native `NVFP4 + FP8` SafeTensors execution on Blackwell `sm_120a`.
#[derive(Clone, Debug, Default)]
pub struct Nvfp4Sm120Stats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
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

fn read_scalar_f32(st: &SafeTensorsSet, name: &str) -> Result<f32, String> {
    let (info, raw) = st.bytes(name)?;
    if info.dtype != StDtype::F32 || raw.len() < 4 {
        return Err(format!("expected F32 scalar for '{name}', got {:?}", info.dtype));
    }
    Ok(f32::from_le_bytes(raw[0..4].try_into().unwrap()))
}

enum CpuNativeMat {
    Nvfp4 {
        w: Vec<u8>,
        s: Vec<u8>,
        global_scale: f32,
        n_rows: u32,
        k_dim: u32,
    },
    Fp8 {
        w: Vec<u8>,
        weight_scale: f32,
        n_rows: u32,
        k_dim: u32,
    },
    Bf16 {
        w: Vec<u8>,
        n_rows: u32,
        k_dim: u32,
    },
}

impl CpuNativeMat {
    fn push_into(&self, sb: &mut SlabBuilder) -> (usize, usize, f32, u8, u32, u32) {
        match self {
            Self::Nvfp4 { w, s, global_scale, n_rows, k_dim } => {
                (sb.push(w), sb.push(s), *global_scale, 0, *n_rows, *k_dim)
            }
            Self::Fp8 { w, weight_scale, n_rows, k_dim } => {
                (sb.push(w), 0, *weight_scale, 1, *n_rows, *k_dim)
            }
            Self::Bf16 { w, n_rows, k_dim } => (sb.push(w), 0, 1.0, 2, *n_rows, *k_dim),
        }
    }
}

fn to_native_mat(base: u64, t: (usize, usize, f32, u8, u32, u32)) -> NativeMatrix {
    let kind = match t.3 {
        0 => NativeMatKind::Nvfp4 {
            scale_va: base + t.1 as u64,
            global_scale: t.2,
        },
        1 => NativeMatKind::Fp8 { weight_scale: t.2 },
        _ => NativeMatKind::Bf16,
    };
    NativeMatrix {
        w_va: base + t.0 as u64,
        n_rows: t.4,
        k_dim: t.5,
        kind,
    }
}

/// Load a native SafeTensors linear module (`NVFP4`, `FP8`, or `BF16`) with optional row/col permutation!
fn load_st_linear(
    st: &SafeTensorsSet,
    base_name: &str,
    row_perm: Option<&[usize]>,
    col_head_perm: Option<(&[usize], usize)>,
) -> Result<CpuNativeMat, String> {
    let w_name = format!("{base_name}.weight");
    let s_name = format!("{base_name}.weight_scale");
    let s2_name = format!("{base_name}.weight_scale_2");
    let (wi, wraw) = st.bytes(&w_name)?;
    if wi.shape.len() != 2 {
        return Err(format!("expected 2D tensor '{w_name}', got {:?}", wi.shape));
    }
    let n_src = wi.shape[0];
    let k_raw = wi.shape[1];

    // Case 1: W4A16_NVFP4 (`U8 [N, K/2]` + `F8_E4M3 [N, K/16]` + `F32 weight_scale_2`)
    if wi.dtype == StDtype::U8 && st.tensors.contains_key(&s2_name) {
        let k_dim = k_raw * 2;
        let (si, sraw) = st.bytes(&s_name)?;
        if si.dtype != StDtype::F8E4M3 {
            return Err(format!("expected F8_E4M3 for '{s_name}', got {:?}", si.dtype));
        }
        let global_scale = read_scalar_f32(st, &s2_name)?;
        if row_perm.is_some() || col_head_perm.is_some() {
            return Err(format!("row/col permutation not supported on NVFP4 '{base_name}'"));
        }
        return Ok(CpuNativeMat::Nvfp4 {
            w: wraw.to_vec(),
            s: sraw.to_vec(),
            global_scale,
            n_rows: n_src as u32,
            k_dim: k_dim as u32,
        });
    }

    // Case 2: FP8 (`F8_E4M3 [N, K]` + `F32 weight_scale`)
    if wi.dtype == StDtype::F8E4M3 {
        let ws = read_scalar_f32(st, &s_name)?;
        let k_dim = k_raw;
        let out_w = if let Some(rows) = row_perm {
            let mut buf = Vec::with_capacity(rows.len() * k_dim);
            for &r in rows {
                buf.extend_from_slice(&wraw[r * k_dim..(r + 1) * k_dim]);
            }
            buf
        } else if let Some((heads, hd)) = col_head_perm {
            let mut buf = Vec::with_capacity(n_src * k_dim);
            for r in 0..n_src {
                let row = &wraw[r * k_dim..(r + 1) * k_dim];
                for &gh in heads {
                    buf.extend_from_slice(&row[gh * hd..(gh + 1) * hd]);
                }
            }
            buf
        } else {
            wraw.to_vec()
        };
        let n_out = row_perm.map(|r| r.len()).unwrap_or(n_src);
        return Ok(CpuNativeMat::Fp8 {
            w: out_w,
            weight_scale: ws,
            n_rows: n_out as u32,
            k_dim: k_dim as u32,
        });
    }

    // Case 3: BF16 (`BF16 [N, K]`)
    if wi.dtype == StDtype::BF16 {
        let k_dim = k_raw;
        let rb = k_dim * 2;
        let out_w = if let Some(rows) = row_perm {
            let mut buf = Vec::with_capacity(rows.len() * rb);
            for &r in rows {
                buf.extend_from_slice(&wraw[r * rb..(r + 1) * rb]);
            }
            buf
        } else if let Some((heads, hd)) = col_head_perm {
            let mut buf = Vec::with_capacity(n_src * rb);
            for r in 0..n_src {
                let row = &wraw[r * rb..(r + 1) * rb];
                for &gh in heads {
                    buf.extend_from_slice(&row[gh * hd * 2..(gh + 1) * hd * 2]);
                }
            }
            buf
        } else {
            wraw.to_vec()
        };
        let n_out = row_perm.map(|r| r.len()).unwrap_or(n_src);
        return Ok(CpuNativeMat::Bf16 {
            w: out_w,
            n_rows: n_out as u32,
            k_dim: k_dim as u32,
        });
    }

    Err(format!("unsupported SafeTensors linear dtype {:?} for '{w_name}'", wi.dtype))
}

fn f32_vec_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Bare-metal GPU-resident Blackwell (`sm_120a`) Native `NVFP4 + FP8 + BF16` SafeTensors Qwen3.5 Engine.
pub struct Sm120Nvfp4Qwen35Engine {
    pub cfg: Qwen35ArchConfig,
    pub tokenizer: GgufBpeTokenizer,
    max_seq: usize,
    stg_id: usize,
    in_toks_sys_id: usize,
    in_toks_sys_va: u64,
    out_toks_sys_id: usize,
    out_toks_sys_va: u64,
    kernels: Nvfp4Kernels,
    layers: Vec<Nvfp4LayerGpu>,
    va_lut: u64,
    va_lut_fp8: u64,
    va_embed_bf16: u64,
    va_output_norm: u64,
    w_output: NativeMatrix,
    pub total_weight_bytes: usize,
    pub total_state_bytes: usize,
    pub nvfp4_tensors: usize,
    pub fp8_tensors: usize,
    pub load_time_s: f64,
    state_bank: usize,
    m1_plan_cache: RefCell<Option<CachedM1Plan>>,
    va_x: u64,
    va_x_norm: u64,
    va_qkv: u64,
    va_conv_out: u64,
    va_z: u64,
    va_alpha_beta: u64,
    va_attn_out: u64,
    va_o_gated: u64,
    va_ffn_gate: u64,
    va_ffn_up: u64,
    va_ffn_act: u64,
    va_a_bf16: u64,
    va_a_nvfp4: u64,
    va_a_nvfp4_s: u64,
    va_a_fp8: u64,
    va_w_bf16: u64,
    use_bf16_hmma_prefill: bool,
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_state_base: u64,
}

impl Sm120Nvfp4Qwen35Engine {
    /// Load a HuggingFace `Qwen3.5` SafeTensors directory (`W4A16_NVFP4` + `FP8_E4M3` + `BF16`) onto Blackwell `sm_120a`.
    pub fn load_safetensors_dir<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        dir: P,
        max_seq: usize,
    ) -> Result<Self, String> {
        if !dev.is_blackwell() {
            return Err(format!("Sm120Nvfp4Qwen35Engine requires Blackwell sm_120a, got {:?}", dev.arch()));
        }
        let t0 = Instant::now();
        let model = Qwen35ModelSource::open(dir.as_ref())?;
        let (st, prefix) = match &model.source {
            Qwen35Source::SafeTensors { st, prefix } => (st, prefix),
            Qwen35Source::Gguf { .. } => {
                return Err("Sm120Nvfp4Qwen35Engine requires a SafeTensors directory".into());
            }
        };
        let cfg = model.cfg.clone();
        let mp = &prefix.model_prefix;

        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;
        let in_toks_sys_id = dev.alloc_sysmem(4096)?;
        let in_toks_sys_va = dev.buf(in_toks_sys_id).gpu_va;
        let out_toks_sys_id = dev.alloc_sysmem(4096)?;
        let out_toks_sys_va = dev.buf(out_toks_sys_id).gpu_va;

        // 1. Audit & upload all 27 pure-Rust sm_120a kernels (including native FP4 OMMA + FP8 QMMA + fused NVFP4 SwiGLU!)
        let backend = Sm120Backend;
        let raw_ks: [GeneratedKernelSm120; 27] = [
            emit_rmsnorm_f32_sm120(),
            emit_res_add_rmsnorm_f32_sm120(),
            emit_embed_lookup_bf16_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_swiglu_packed_f32_sm120(),
            emit_gemv_bf16_multi_f32_sm120(),
            emit_gemv_nvfp4_e4m3_f32_sm120(),
            emit_gemv_nvfp4_swiglu_f32_sm120(),
            emit_gemv_fp8_e4m3_f32_sm120(),
            emit_dequant_nvfp4_to_bf16_sm120(),
            emit_dequant_fp8_to_bf16_sm120(),
            emit_f32_to_bf16_pad_sm120(),
            emit_f32_to_nvfp4_pad_sm120(),
            emit_f32_to_fp8_e4m3_pad_sm120(),
            emit_gemm_128x128_sm120(Sm120GemmKind::HmmaBf16),
            emit_gemm_128x128_sm120(Sm120GemmKind::QmmaFp8E4M3),
            emit_omma_gemm_128x128x128_nvfp4_sm120(),
            emit_conv1d_silu_k4_multi_f32_sm120(),
            emit_deltanet_multi_d128_f32_sm120(),
            emit_deltanet_prep_multi_f32_sm120(),
            emit_deltanet_slim_multi_d128_f32_sm120(),
            emit_rmsnorm_gated_d128_multi_f32_sm120(),
            emit_qwen35_head_norm_rope_d256_multi_sm120(),
            emit_attention_causal_multi_d256_gated_f32_sm120(),
            emit_attention_causal_br8_d256_gated_f32_sm120(),
            emit_argmax_f32_stage1_multi_sm120(),
            emit_argmax_f32_stage2_multi_sm120(),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 27];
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
        let kernels = Nvfp4Kernels {
            rmsnorm: mk_k(0),
            res_add_rmsnorm: mk_k(1),
            embed_bf16: mk_k(2),
            swiglu: mk_k(3),
            swiglu_packed: mk_k(4),
            gemv_bf16_multi: mk_k(5),
            gemv_nvfp4: mk_k(6),
            gemv_nvfp4_swiglu: mk_k(7),
            gemv_fp8: mk_k(8),
            dequant_nvfp4_bf16: mk_k(9),
            dequant_fp8_bf16: mk_k(10),
            f32_to_bf16_pad: mk_k(11),
            f32_to_nvfp4_pad: mk_k(12),
            f32_to_fp8_pad: mk_k(13),
            gemm_128x128_bf16: mk_k(14),
            qmma_128x128_fp8: mk_k(15),
            omma_128x128_nvfp4: mk_k(16),
            conv1d_silu_multi: mk_k(17),
            deltanet_multi: mk_k(18),
            deltanet_prep_multi: mk_k(19),
            deltanet_slim_multi: mk_k(20),
            rmsnorm_gated_multi: mk_k(21),
            head_norm_rope_multi: mk_k(22),
            attn_causal_multi: mk_k(23),
            attn_causal_br8: mk_k(24),
            argmax_s1_multi: mk_k(25),
            argmax_s2_multi: mk_k(26),
        };

        // 2. Allocate scratch activation + compact FP4/FP8 TC activation buffers (+ optional BF16 fallback)
        let use_bf16_hmma_prefill = std::env::var("DYALITH_SM120_NVFP4_BF16_PREFILL")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mc = PREFILL_MAX_CHUNK;
        let conv_ch = cfg.conv_channels();
        let qk_dim = cfg.n_heads * cfg.head_dim * 2;
        let max_k = cfg.inter_dim.max(cfg.hidden_dim).max(cfg.ssm_inner_size).max(cfg.n_heads * cfg.head_dim);
        let max_w_bf16 = if use_bf16_hmma_prefill {
            (cfg.inter_dim * cfg.hidden_dim * 2)
                .max(conv_ch * cfg.hidden_dim * 2)
                .max(qk_dim * cfg.hidden_dim * 2)
        } else {
            4096 // Native FP4 OMMA + FP8 QMMA need ZERO dequantized BF16 weight scratch (saves ~100 MiB VRAM!)
        };
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes;
            off
        };
        let o_lut = slot(4096);
        let o_x = slot(mc * cfg.hidden_dim * 4);
        let o_xn = slot(mc * cfg.hidden_dim * 4);
        let o_qkv = slot(mc * qk_dim.max(conv_ch) * 4);
        let o_conv = slot(mc * conv_ch * 4);
        let o_z = slot(mc * cfg.ssm_inner_size * 4);
        let o_ab = slot((mc + 8) * (cfg.ssm_time_step_rank * 2) * 4);
        let attn_elems = (cfg.n_heads * cfg.head_dim).max(cfg.ssm_inner_size).max(cfg.hidden_dim);
        let o_attn = slot(mc * attn_elems * 4);
        let o_og = slot(mc * attn_elems * 4);
        let o_fg = slot(mc * cfg.inter_dim * 4);
        let o_fu = slot(mc * cfg.inter_dim * 4);
        let o_fa = slot(mc * cfg.inter_dim * 4);
        let o_abf16 = slot(if use_bf16_hmma_prefill { mc * max_k * 2 } else { 4096 });
        let o_anvfp4 = slot(mc * (max_k / 2));
        let o_anvfp4_s = slot(mc * (max_k / 16));
        let o_afp8 = slot(mc * max_k);
        let o_wbf16 = slot(max_w_bf16);
        let o_logits = slot(cfg.vocab_size * 4);
        let o_av = slot(256 * 4);
        let o_ai = slot(256 * 4);
        let rope_bytes = (max_seq + 128) * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_vram = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_vram).gpu_va;

        let lut_bytes = build_nvfp4_fp8_lut_bytes();
        upload_chunked(dev, stg_id, sb_va + o_lut as u64, &lut_bytes)?;
        let (cos_tbl, sin_tbl) = build_partial_rope_tables(max_seq + 128, cfg.rope_dim, cfg.rope_freq_base);
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // 3. Allocate contiguous DeltaNet recurrent state + Full-GQA FP32 KV slab (+128 padding rows for 128x128 HMMA prefill!)
        let conv_bytes = (cfg.ssm_conv_kernel - 1) * conv_ch * 4;
        let ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let kv_bytes = (max_seq + 128) * cfg.n_kv_heads * cfg.head_dim * 4;
        let mut st_off = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let o = (st_off + 255) & !255;
            st_off = o + bytes;
            o
        };
        enum StateOff {
            Delta { conv: [usize; 2], ssm: [usize; 2] },
            Gqa { k: usize, v: usize },
        }
        let mut state_offs = Vec::with_capacity(cfg.num_layers);
        for li in 0..cfg.num_layers {
            if cfg.is_full_attn(li) {
                state_offs.push(StateOff::Gqa { k: st_slot(kv_bytes), v: st_slot(kv_bytes) });
            } else {
                state_offs.push(StateOff::Delta {
                    conv: [st_slot(conv_bytes), st_slot(conv_bytes)],
                    ssm: [st_slot(ssm_bytes), st_slot(ssm_bytes)],
                });
            }
        }
        let total_state_bytes = ((st_off + 4095) & !4095).max(4096);
        let state_vram = dev.alloc_vram(total_state_bytes)?;
        let va_state_base = dev.buf(state_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_state_base, total_state_bytes)?;

        // 4. Upload all 32 layers natively from SafeTensors (ZERO repacking of NVFP4/FP8!)
        let v_heads = model.deltanet_v_head_indices(0, 1);
        let qkv_rows = model.deltanet_qkv_row_indices(0, 1);
        let z_rows = model.deltanet_v_elem_indices(0, 1);
        let mut total_weight_bytes = 0usize;
        let mut nvfp4_tensors = 0usize;
        let mut fp8_tensors = 0usize;
        let mut count_mat = |m: &CpuNativeMat| match m {
            CpuNativeMat::Nvfp4 { .. } => nvfp4_tensors += 1,
            CpuNativeMat::Fp8 { .. } => fp8_tensors += 1,
            CpuNativeMat::Bf16 { .. } => {}
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for li in 0..cfg.num_layers {
            let mut sb = SlabBuilder::new();
            let attn_norm_v = model.read_norm_f32("", &format!("layers.{li}.input_layernorm.weight"), false)?;
            let post_norm_v = model.read_norm_f32("", &format!("layers.{li}.post_attention_layernorm.weight"), false)?;
            let attn_norm_o = sb.push(&f32_vec_bytes(&attn_norm_v));
            let post_norm_o = sb.push(&f32_vec_bytes(&post_norm_v));

            let fg = load_st_linear(st, &format!("{mp}layers.{li}.mlp.gate_proj"), None, None)?;
            let fu = load_st_linear(st, &format!("{mp}layers.{li}.mlp.up_proj"), None, None)?;
            let fd = load_st_linear(st, &format!("{mp}layers.{li}.mlp.down_proj"), None, None)?;
            count_mat(&fg);
            count_mat(&fu);
            count_mat(&fd);
            // Zero-extra-VRAM contiguous [gate || up] layout when both are NVFP4 so M=1 decode uses fused gemv_nvfp4_swiglu!
            let (ffn_gate_up_fused, fg_t, fu_t) = match (&fg, &fu) {
                (
                    CpuNativeMat::Nvfp4 { w: wg, s: sg, global_scale: gsg, n_rows: ng, k_dim: kg },
                    CpuNativeMat::Nvfp4 { w: wu, s: su, global_scale: gsu, n_rows: nu, k_dim: ku },
                ) if ng == nu && kg == ku && wg.len() % 256 == 0 && sg.len() % 256 == 0 => {
                    let mut w_cat = Vec::with_capacity(wg.len() + wu.len());
                    w_cat.extend_from_slice(wg);
                    w_cat.extend_from_slice(wu);
                    let mut s_cat = Vec::with_capacity(sg.len() + su.len());
                    s_cat.extend_from_slice(sg);
                    s_cat.extend_from_slice(su);
                    let w_off = sb.push(&w_cat);
                    let s_off = sb.push(&s_cat);
                    (
                        true,
                        (w_off, s_off, *gsg, 0, *ng, *kg),
                        (w_off + wg.len(), s_off + sg.len(), *gsu, 0, *nu, *ku),
                    )
                }
                _ => (false, fg.push_into(&mut sb), fu.push_into(&mut sb)),
            };
            let fd_t = fd.push_into(&mut sb);

            if !cfg.is_full_attn(li) {
                let wqkv = load_st_linear(st, &format!("{mp}layers.{li}.linear_attn.in_proj_qkv"), Some(&qkv_rows), None)?;
                let wz = load_st_linear(st, &format!("{mp}layers.{li}.linear_attn.in_proj_z"), Some(&z_rows), None)?;
                let wout = load_st_linear(st, &format!("{mp}layers.{li}.linear_attn.out_proj"), None, Some((&v_heads, cfg.ssm_state_size)))?;
                let wa = load_st_linear(st, &format!("{mp}layers.{li}.linear_attn.in_proj_a"), Some(&v_heads), None)?;
                let wb = load_st_linear(st, &format!("{mp}layers.{li}.linear_attn.in_proj_b"), Some(&v_heads), None)?;
                count_mat(&wqkv);
                count_mat(&wz);
                count_mat(&wout);
                let wab = match (wa, wb) {
                    (CpuNativeMat::Bf16 { w: a, n_rows: na, k_dim: ka }, CpuNativeMat::Bf16 { w: b, n_rows: nb, .. }) => {
                        let mut comb = Vec::with_capacity(a.len() + b.len());
                        comb.extend_from_slice(&a);
                        comb.extend_from_slice(&b);
                        CpuNativeMat::Bf16 { w: comb, n_rows: na + nb, k_dim: ka }
                    }
                    _ => return Err(format!("expected BF16 in_proj_a/b at layer {li}")),
                };
                let conv_w = model.read_deltanet_conv1d_shard(li, 0, 1)?;
                let dt_bias = model.read_deltanet_dt_bias_shard(li, 0, 1)?;
                let ssm_a = model.read_deltanet_ssm_a_shard(li, 0, 1)?;
                let ssm_norm = model.read_norm_f32("", &format!("layers.{li}.linear_attn.norm.weight"), true)?;

                let wqkv_t = wqkv.push_into(&mut sb);
                let wz_t = wz.push_into(&mut sb);
                let wab_t = wab.push_into(&mut sb);
                let wout_t = wout.push_into(&mut sb);
                let conv_o = sb.push(&f32_vec_bytes(&conv_w));
                let dt_o = sb.push(&f32_vec_bytes(&dt_bias));
                let a_o = sb.push(&f32_vec_bytes(&ssm_a));
                let sn_o = sb.push(&f32_vec_bytes(&ssm_norm));

                let slab = sb.finish();
                let id = dev.alloc_vram(slab.len())?;
                let base = dev.buf(id).gpu_va;
                upload_chunked(dev, stg_id, base, &slab)?;
                total_weight_bytes += slab.len();
                let StateOff::Delta { conv, ssm } = state_offs[li] else { unreachable!() };
                layers.push(Nvfp4LayerGpu::DeltaNet(DeltaNetLayerGpu {
                    attn_norm: base + attn_norm_o as u64,
                    w_qkv: to_native_mat(base, wqkv_t),
                    w_gate: to_native_mat(base, wz_t),
                    w_alpha_beta: to_native_mat(base, wab_t),
                    ssm_conv1d_w: base + conv_o as u64,
                    ssm_dt_bias: base + dt_o as u64,
                    ssm_a: base + a_o as u64,
                    ssm_norm: base + sn_o as u64,
                    w_ssm_out: to_native_mat(base, wout_t),
                    post_attn_norm: base + post_norm_o as u64,
                    ffn_gate_up_fused,
                    w_ffn_gate: to_native_mat(base, fg_t),
                    w_ffn_up: to_native_mat(base, fu_t),
                    w_ffn_down: to_native_mat(base, fd_t),
                    conv_state: [va_state_base + conv[0] as u64, va_state_base + conv[1] as u64],
                    ssm_state: [va_state_base + ssm[0] as u64, va_state_base + ssm[1] as u64],
                }));
            } else {
                let wq = load_st_linear(st, &format!("{mp}layers.{li}.self_attn.q_proj"), None, None)?;
                let wk = load_st_linear(st, &format!("{mp}layers.{li}.self_attn.k_proj"), None, None)?;
                let wv = load_st_linear(st, &format!("{mp}layers.{li}.self_attn.v_proj"), None, None)?;
                let wo = load_st_linear(st, &format!("{mp}layers.{li}.self_attn.o_proj"), None, None)?;
                count_mat(&wq);
                count_mat(&wk);
                count_mat(&wv);
                count_mat(&wo);
                let qn = model.read_norm_f32("", &format!("layers.{li}.self_attn.q_norm.weight"), false)?;
                let kn = model.read_norm_f32("", &format!("layers.{li}.self_attn.k_norm.weight"), false)?;

                let wq_t = wq.push_into(&mut sb);
                let wk_t = wk.push_into(&mut sb);
                let wv_t = wv.push_into(&mut sb);
                let wo_t = wo.push_into(&mut sb);
                let qn_o = sb.push(&f32_vec_bytes(&qn));
                let kn_o = sb.push(&f32_vec_bytes(&kn));

                let slab = sb.finish();
                let id = dev.alloc_vram(slab.len())?;
                let base = dev.buf(id).gpu_va;
                upload_chunked(dev, stg_id, base, &slab)?;
                total_weight_bytes += slab.len();
                let StateOff::Gqa { k, v } = state_offs[li] else { unreachable!() };
                layers.push(Nvfp4LayerGpu::FullGqa(FullGqaLayerGpu {
                    attn_norm: base + attn_norm_o as u64,
                    w_q: to_native_mat(base, wq_t),
                    w_k: to_native_mat(base, wk_t),
                    w_v: to_native_mat(base, wv_t),
                    attn_q_norm: base + qn_o as u64,
                    attn_k_norm: base + kn_o as u64,
                    w_o: to_native_mat(base, wo_t),
                    post_attn_norm: base + post_norm_o as u64,
                    ffn_gate_up_fused,
                    w_ffn_gate: to_native_mat(base, fg_t),
                    w_ffn_up: to_native_mat(base, fu_t),
                    w_ffn_down: to_native_mat(base, fd_t),
                    k_cache: va_state_base + k as u64,
                    v_cache: va_state_base + v as u64,
                }));
            }
        }

        // 5. Upload native BF16 `embed_tokens` + `norm` (+1.0) + native NVFP4 `lm_head`
        let emb_name = format!("{mp}embed_tokens.weight");
        let (ei, eraw) = st.bytes(&emb_name)?;
        if ei.dtype != StDtype::BF16 {
            return Err(format!("expected BF16 embed_tokens, got {:?}", ei.dtype));
        }
        let emb_id = dev.alloc_vram((eraw.len() + 4095) & !4095)?;
        let va_embed_bf16 = dev.buf(emb_id).gpu_va;
        upload_chunked(dev, stg_id, va_embed_bf16, eraw)?;
        total_weight_bytes += eraw.len();

        let out_norm = model.read_norm_f32("", "norm.weight", false)?;
        let lm_base = prefix
            .lm_head_key
            .as_deref()
            .and_then(|k| k.strip_suffix(".weight"))
            .unwrap_or("lm_head");
        let lm_mat = load_st_linear(st, lm_base, None, None)?;
        count_mat(&lm_mat);
        let mut hsb = SlabBuilder::new();
        let on_o = hsb.push(&f32_vec_bytes(&out_norm));
        let lm_t = lm_mat.push_into(&mut hsb);
        let head_slab = hsb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(dev, stg_id, head_base, &head_slab)?;
        total_weight_bytes += head_slab.len();

        Ok(Self {
            cfg,
            tokenizer: model.tokenizer,
            max_seq,
            stg_id,
            in_toks_sys_id,
            in_toks_sys_va,
            out_toks_sys_id,
            out_toks_sys_va,
            kernels,
            layers,
            va_lut: sb_va + o_lut as u64,
            va_lut_fp8: sb_va + o_lut as u64 + 2048,
            va_embed_bf16,
            va_output_norm: head_base + on_o as u64,
            w_output: to_native_mat(head_base, lm_t),
            total_weight_bytes,
            total_state_bytes,
            nvfp4_tensors,
            fp8_tensors,
            load_time_s: t0.elapsed().as_secs_f64(),
            state_bank: 0,
            m1_plan_cache: RefCell::new(None),
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_qkv: sb_va + o_qkv as u64,
            va_conv_out: sb_va + o_conv as u64,
            va_z: sb_va + o_z as u64,
            va_alpha_beta: sb_va + o_ab as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_o_gated: sb_va + o_og as u64,
            va_ffn_gate: sb_va + o_fg as u64,
            va_ffn_up: sb_va + o_fu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_a_bf16: sb_va + o_abf16 as u64,
            va_a_nvfp4: sb_va + o_anvfp4 as u64,
            va_a_nvfp4_s: sb_va + o_anvfp4_s as u64,
            va_a_fp8: sb_va + o_afp8 as u64,
            va_w_bf16: sb_va + o_wbf16 as u64,
            use_bf16_hmma_prefill,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_state_base,
        })
    }

    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        self.state_bank = 0;
        zero_vram_chunked(dev, self.stg_id, self.va_state_base, self.total_state_bytes)
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn kv_format_label(&self) -> &'static str {
        if self.use_bf16_hmma_prefill {
            "fp32+deltanet(nvfp4/hmma)"
        } else {
            "fp32+deltanet(nvfp4/omma)"
        }
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_gemv_plan(0, 1, true).len()
    }

    pub fn read_logits_f32(&self, dev: &mut VoltaDevice, dst: &mut [f32]) -> Result<(), String> {
        let v = self.cfg.vocab_size;
        if dst.len() < v {
            return Err(format!("read_logits_f32 buffer too small: {} < {v}", dst.len()));
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, v * 4) };
        download_chunked(dev, self.stg_id, self.va_logits, bytes)
    }

    /// Capture a host-RAM prefix checkpoint of all 24 DeltaNet states + 8 Full-GQA KV caches up to `used_seq`.
    pub fn save_state_snapshot(
        &self,
        dev: &mut VoltaDevice,
        used_seq: usize,
    ) -> Result<Sm120StateSnapshot, String> {
        if used_seq > self.max_seq {
            return Err(format!("save_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let conv_ch = self.cfg.conv_channels();
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * conv_ch * 4;
        let ssm_bytes = self.cfg.ssm_time_step_rank * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        let kv_bytes = used_seq * self.cfg.n_kv_heads * self.cfg.head_dim * 4;
        let bank = self.state_bank;
        let mut delta_conv = Vec::new();
        let mut delta_ssm = Vec::new();
        let mut gqa_k = Vec::new();
        let mut gqa_v = Vec::new();
        for layer in &self.layers {
            match layer {
                Nvfp4LayerGpu::DeltaNet(dn) => {
                    let mut c = vec![0u8; conv_bytes];
                    let mut s = vec![0u8; ssm_bytes];
                    download_chunked(dev, self.stg_id, dn.conv_state[bank], &mut c)?;
                    download_chunked(dev, self.stg_id, dn.ssm_state[bank], &mut s)?;
                    delta_conv.push(c);
                    delta_ssm.push(s);
                }
                Nvfp4LayerGpu::FullGqa(g) => {
                    let mut kb = vec![0u8; kv_bytes];
                    let mut vb = vec![0u8; kv_bytes];
                    if kv_bytes > 0 {
                        download_chunked(dev, self.stg_id, g.k_cache, &mut kb)?;
                        download_chunked(dev, self.stg_id, g.v_cache, &mut vb)?;
                    }
                    gqa_k.push(kb);
                    gqa_v.push(vb);
                }
            }
        }
        Ok(Sm120StateSnapshot {
            used_seq,
            kv_format: Sm120KvFormat::Fp32,
            delta_conv,
            delta_ssm,
            gqa_k,
            gqa_v,
            gqa_ks: Vec::new(),
            gqa_vs: Vec::new(),
        })
    }

    /// Restore a previously captured host-RAM prefix checkpoint directly into VRAM (bank 0).
    pub fn restore_state_snapshot(
        &mut self,
        dev: &mut VoltaDevice,
        snap: &Sm120StateSnapshot,
    ) -> Result<(), String> {
        if snap.kv_format != Sm120KvFormat::Fp32 {
            return Err(format!("restore_state_snapshot: expected Fp32, got {:?}", snap.kv_format));
        }
        if snap.used_seq > self.max_seq {
            return Err(format!(
                "restore_state_snapshot: used_seq={} > max_seq={}",
                snap.used_seq, self.max_seq
            ));
        }
        self.state_bank = 0;
        let mut d_idx = 0usize;
        let mut g_idx = 0usize;
        for layer in &self.layers {
            match layer {
                Nvfp4LayerGpu::DeltaNet(dn) => {
                    upload_chunked(dev, self.stg_id, dn.conv_state[0], &snap.delta_conv[d_idx])?;
                    upload_chunked(dev, self.stg_id, dn.ssm_state[0], &snap.delta_ssm[d_idx])?;
                    d_idx += 1;
                }
                Nvfp4LayerGpu::FullGqa(g) => {
                    if !snap.gqa_k[g_idx].is_empty() {
                        upload_chunked(dev, self.stg_id, g.k_cache, &snap.gqa_k[g_idx])?;
                        upload_chunked(dev, self.stg_id, g.v_cache, &snap.gqa_v[g_idx])?;
                    }
                    g_idx += 1;
                }
            }
        }
        Ok(())
    }

    fn stage_tokens(&self, dev: &mut VoltaDevice, tokens: &[u32]) {
        let dst = dev.buf_mut(self.in_toks_sys_id).as_mut_slice();
        for (i, &t) in tokens.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        wc_store_fence();
    }

    fn push_embed(&self, plan: &mut Vec<OpPlanEntry>, m: u32) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&self.va_embed_bf16.to_le_bytes());
        p[8..16].copy_from_slice(&self.in_toks_sys_va.to_le_bytes());
        p[16..24].copy_from_slice(&self.va_x.to_le_bytes());
        p[24..28].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
        plan.push((self.kernels.embed_bf16, (m, 1, 1), p, 28, false));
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

    fn push_res_add_rmsnorm(&self, plan: &mut Vec<OpPlanEntry>, p_x: u64, p_d: u64, p_w: u64, p_y: u64, m: u32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_x.to_le_bytes());
        p[8..16].copy_from_slice(&p_d.to_le_bytes());
        p[16..24].copy_from_slice(&p_w.to_le_bytes());
        p[24..32].copy_from_slice(&p_y.to_le_bytes());
        p[32..36].copy_from_slice(&(self.cfg.hidden_dim as u32).to_le_bytes());
        p[36..40].copy_from_slice(&self.cfg.rms_norm_eps.to_le_bytes());
        plan.push((self.kernels.res_add_rmsnorm, (m, 1, 1), p, 40, wait));
    }

    fn push_native_gemv(&self, plan: &mut Vec<OpPlanEntry>, mat: NativeMatrix, p_x: u64, p_y: u64, m: u16, wait: bool) {
        let gx = (mat.n_rows + 7) / 8;
        let mut p = [0u8; 64];
        match mat.kind {
            NativeMatKind::Nvfp4 { scale_va, global_scale } => {
                p[0..8].copy_from_slice(&mat.w_va.to_le_bytes());
                p[8..16].copy_from_slice(&scale_va.to_le_bytes());
                p[16..24].copy_from_slice(&p_x.to_le_bytes());
                p[24..32].copy_from_slice(&p_y.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_lut.to_le_bytes());
                p[40..44].copy_from_slice(&mat.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&mat.k_dim.to_le_bytes());
                p[48..52].copy_from_slice(&global_scale.to_le_bytes());
                plan.push((self.kernels.gemv_nvfp4, (gx, m, 1), p, 52, wait));
            }
            NativeMatKind::Fp8 { weight_scale } => {
                p[0..8].copy_from_slice(&mat.w_va.to_le_bytes());
                p[8..16].copy_from_slice(&p_x.to_le_bytes());
                p[16..24].copy_from_slice(&p_y.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_lut_fp8.to_le_bytes());
                p[32..36].copy_from_slice(&mat.n_rows.to_le_bytes());
                p[36..40].copy_from_slice(&mat.k_dim.to_le_bytes());
                p[40..44].copy_from_slice(&weight_scale.to_le_bytes());
                plan.push((self.kernels.gemv_fp8, (gx, m, 1), p, 44, wait));
            }
            NativeMatKind::Bf16 => {
                p[0..8].copy_from_slice(&mat.w_va.to_le_bytes());
                p[8..16].copy_from_slice(&p_x.to_le_bytes());
                p[16..24].copy_from_slice(&p_y.to_le_bytes());
                p[24..28].copy_from_slice(&mat.n_rows.to_le_bytes());
                p[28..32].copy_from_slice(&mat.k_dim.to_le_bytes());
                plan.push((self.kernels.gemv_bf16_multi, (gx, m, 1), p, 32, wait));
            }
        }
    }

    fn push_f32_to_bf16(&self, plan: &mut Vec<OpPlanEntry>, p_src: u64, m_real: u32, m_pad: u32, k_dim: u32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&self.va_a_bf16.to_le_bytes());
        p[16..20].copy_from_slice(&m_real.to_le_bytes());
        p[20..24].copy_from_slice(&k_dim.to_le_bytes());
        plan.push((self.kernels.f32_to_bf16_pad, (((k_dim / 8) + 255) / 256, m_pad as u16, 1), p, 24, wait));
    }

    fn push_f32_to_nvfp4(&self, plan: &mut Vec<OpPlanEntry>, p_src: u64, m_real: u32, m_pad: u32, k_dim: u32, pre_scale: f32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&self.va_a_nvfp4.to_le_bytes());
        p[16..24].copy_from_slice(&self.va_a_nvfp4_s.to_le_bytes());
        p[24..32].copy_from_slice(&self.va_lut_fp8.to_le_bytes());
        p[32..36].copy_from_slice(&m_real.to_le_bytes());
        p[36..40].copy_from_slice(&k_dim.to_le_bytes());
        p[40..44].copy_from_slice(&pre_scale.to_le_bytes());
        plan.push((self.kernels.f32_to_nvfp4_pad, (((k_dim / 64) + 255) / 256, m_pad as u16, 1), p, 44, wait));
    }

    fn push_f32_to_fp8(&self, plan: &mut Vec<OpPlanEntry>, p_src: u64, m_real: u32, m_pad: u32, k_dim: u32, pre_scale: f32, wait: bool) {
        let mut p = [0u8; 64];
        p[0..8].copy_from_slice(&p_src.to_le_bytes());
        p[8..16].copy_from_slice(&self.va_a_fp8.to_le_bytes());
        p[16..20].copy_from_slice(&m_real.to_le_bytes());
        p[20..24].copy_from_slice(&k_dim.to_le_bytes());
        p[24..28].copy_from_slice(&pre_scale.to_le_bytes());
        plan.push((self.kernels.f32_to_fp8_pad, (((k_dim / 8) + 255) / 256, m_pad as u16, 1), p, 28, wait));
    }

    /// Execute prefill matmul using native Blackwell **`OMMA.SF.16864` NVFP4 (~400+ TF)** or
    /// **`QMMA.16832` FP8 (~205+ TF)** directly on unmodified SafeTensors weights (or optional BF16 HMMA fallback)!
    #[allow(clippy::too_many_arguments)]
    fn push_tc_prefill_mat(
        &self,
        plan: &mut Vec<OpPlanEntry>,
        mat: NativeMatrix,
        p_x_f32: u64,
        p_y: u64,
        m_real: u16,
        m_pad: u32,
        a_pre_scale: f32,
        wait: bool,
    ) {
        if !self.use_bf16_hmma_prefill && m_pad % 128 == 0 && mat.n_rows % 128 == 0 {
            match mat.kind {
                NativeMatKind::Nvfp4 { scale_va, global_scale } if mat.k_dim % 128 == 0 => {
                    let alpha = global_scale / a_pre_scale;
                    let mut p = [0u8; 64];
                    p[0..8].copy_from_slice(&self.va_a_nvfp4.to_le_bytes());
                    p[8..16].copy_from_slice(&mat.w_va.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_a_nvfp4_s.to_le_bytes());
                    p[24..32].copy_from_slice(&scale_va.to_le_bytes());
                    p[32..40].copy_from_slice(&p_y.to_le_bytes());
                    p[40..44].copy_from_slice(&m_pad.to_le_bytes());
                    p[44..48].copy_from_slice(&mat.n_rows.to_le_bytes());
                    p[48..52].copy_from_slice(&(mat.k_dim / 2).to_le_bytes());
                    p[52..56].copy_from_slice(&alpha.to_le_bytes());
                    plan.push((
                        self.kernels.omma_128x128_nvfp4,
                        (mat.n_rows / 128, (m_pad / 128) as u16, 1),
                        p,
                        56,
                        wait,
                    ));
                    return;
                }
                NativeMatKind::Fp8 { weight_scale } if mat.k_dim % 64 == 0 => {
                    let alpha = weight_scale / a_pre_scale;
                    let mut p = [0u8; 64];
                    p[0..8].copy_from_slice(&self.va_a_fp8.to_le_bytes());
                    p[8..16].copy_from_slice(&mat.w_va.to_le_bytes());
                    p[16..24].copy_from_slice(&p_y.to_le_bytes());
                    p[24..28].copy_from_slice(&m_pad.to_le_bytes());
                    p[28..32].copy_from_slice(&mat.n_rows.to_le_bytes());
                    p[32..36].copy_from_slice(&mat.k_dim.to_le_bytes());
                    p[36..40].copy_from_slice(&alpha.to_le_bytes());
                    plan.push((
                        self.kernels.qmma_128x128_fp8,
                        (mat.n_rows / 128, (m_pad / 128) as u16, 1),
                        p,
                        40,
                        wait,
                    ));
                    return;
                }
                _ => {}
            }
        }
        if !self.use_bf16_hmma_prefill || m_pad % 128 != 0 || mat.n_rows % 128 != 0 || mat.k_dim % 32 != 0 {
            self.push_native_gemv(plan, mat, p_x_f32, p_y, m_real, wait);
            return;
        }
        let b_va = match mat.kind {
            NativeMatKind::Nvfp4 { scale_va, global_scale } => {
                let mut pd = [0u8; 64];
                pd[0..8].copy_from_slice(&mat.w_va.to_le_bytes());
                pd[8..16].copy_from_slice(&scale_va.to_le_bytes());
                pd[16..24].copy_from_slice(&self.va_w_bf16.to_le_bytes());
                pd[24..32].copy_from_slice(&self.va_lut.to_le_bytes());
                pd[32..36].copy_from_slice(&mat.n_rows.to_le_bytes());
                pd[36..40].copy_from_slice(&mat.k_dim.to_le_bytes());
                pd[40..44].copy_from_slice(&global_scale.to_le_bytes());
                plan.push((
                    self.kernels.dequant_nvfp4_bf16,
                    (((mat.k_dim / 16) + 255) / 256, ((mat.n_rows + 3) / 4) as u16, 1),
                    pd,
                    44,
                    wait,
                ));
                self.va_w_bf16
            }
            NativeMatKind::Fp8 { weight_scale } => {
                let mut pd = [0u8; 64];
                pd[0..8].copy_from_slice(&mat.w_va.to_le_bytes());
                pd[8..16].copy_from_slice(&self.va_w_bf16.to_le_bytes());
                pd[16..24].copy_from_slice(&self.va_lut_fp8.to_le_bytes());
                pd[24..28].copy_from_slice(&mat.n_rows.to_le_bytes());
                pd[28..32].copy_from_slice(&mat.k_dim.to_le_bytes());
                pd[32..36].copy_from_slice(&weight_scale.to_le_bytes());
                plan.push((
                    self.kernels.dequant_fp8_bf16,
                    (((mat.k_dim / 8) + 255) / 256, ((mat.n_rows + 3) / 4) as u16, 1),
                    pd,
                    36,
                    wait,
                ));
                self.va_w_bf16
            }
            NativeMatKind::Bf16 => mat.w_va,
        };
        let mut pg = [0u8; 64];
        pg[0..8].copy_from_slice(&self.va_a_bf16.to_le_bytes());
        pg[8..16].copy_from_slice(&b_va.to_le_bytes());
        pg[16..24].copy_from_slice(&p_y.to_le_bytes());
        pg[24..28].copy_from_slice(&m_pad.to_le_bytes());
        pg[28..32].copy_from_slice(&mat.n_rows.to_le_bytes());
        pg[32..36].copy_from_slice(&(mat.k_dim * 2).to_le_bytes());
        plan.push((
            self.kernels.gemm_128x128_bf16,
            (mat.n_rows / 128, (m_pad / 128) as u16, 1),
            pg,
            36,
            true,
        ));
    }

    fn push_deltanet(&self, plan: &mut Vec<OpPlanEntry>, dn: &DeltaNetLayerGpu, in_b: usize, out_b: usize, m: u32) {
        let eps_sq = self.cfg.rms_norm_eps * self.cfg.rms_norm_eps;
        if m == 1 {
            let mut p = [0u8; 64];
            p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
            p[8..16].copy_from_slice(&self.va_alpha_beta.to_le_bytes());
            p[16..24].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
            p[24..32].copy_from_slice(&dn.ssm_a.to_le_bytes());
            p[32..40].copy_from_slice(&dn.ssm_state[in_b].to_le_bytes());
            p[40..48].copy_from_slice(&dn.ssm_state[out_b].to_le_bytes());
            p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
            p[56..60].copy_from_slice(&eps_sq.to_le_bytes());
            p[60..64].copy_from_slice(&1u32.to_le_bytes());
            plan.push((self.kernels.deltanet_multi, (512, 1, 1), p, 64, true));
        } else {
            let mut pp = [0u8; 64];
            pp[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
            pp[8..16].copy_from_slice(&self.va_alpha_beta.to_le_bytes());
            pp[16..24].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
            pp[24..32].copy_from_slice(&dn.ssm_a.to_le_bytes());
            pp[32..40].copy_from_slice(&self.va_alpha_beta.to_le_bytes());
            pp[40..44].copy_from_slice(&eps_sq.to_le_bytes());
            plan.push((self.kernels.deltanet_prep_multi, (32, m as u16, 1), pp, 44, true));

            let mut ps = [0u8; 64];
            ps[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
            ps[8..16].copy_from_slice(&self.va_alpha_beta.to_le_bytes());
            ps[16..24].copy_from_slice(&dn.ssm_state[in_b].to_le_bytes());
            ps[24..32].copy_from_slice(&dn.ssm_state[out_b].to_le_bytes());
            ps[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
            ps[40..44].copy_from_slice(&m.to_le_bytes());
            plan.push((self.kernels.deltanet_slim_multi, (512, 1, 1), ps, 44, true));
        }
    }

    fn push_argmax(&self, plan: &mut Vec<OpPlanEntry>) {
        let mut p1 = [0u8; 64];
        p1[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
        p1[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p1[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p1[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
        plan.push((self.kernels.argmax_s1_multi, (256, 1, 1), p1, 28, true));

        let mut p2 = [0u8; 64];
        p2[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
        p2[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
        p2[16..24].copy_from_slice(&self.out_toks_sys_va.to_le_bytes());
        plan.push((self.kernels.argmax_s2_multi, (1, 1, 1), p2, 24, true));
    }

    fn build_gemv_plan(&self, pos_base: u32, m_real: usize, compute_last_logits: bool) -> Vec<OpPlanEntry> {
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let conv_ch = self.cfg.conv_channels() as u32;
        let m_u32 = m_real as u32;
        let m_u16 = m_real as u16;
        let in_b = self.state_bank;
        let out_b = if m_real > 16 { self.state_bank ^ 1 } else { self.state_bank };

        let mut plan = Vec::with_capacity(480);
        self.push_embed(&mut plan, m_u32);
        let first_norm = match &self.layers[0] {
            Nvfp4LayerGpu::DeltaNet(dn) => dn.attn_norm,
            Nvfp4LayerGpu::FullGqa(g) => g.attn_norm,
        };
        self.push_rmsnorm(&mut plan, self.va_x, first_norm, self.va_x_norm, m_u32, true);

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < self.cfg.num_layers {
                Some(match &self.layers[li + 1] {
                    Nvfp4LayerGpu::DeltaNet(dn) => dn.attn_norm,
                    Nvfp4LayerGpu::FullGqa(g) => g.attn_norm,
                })
            } else if compute_last_logits {
                Some(self.va_output_norm)
            } else {
                None
            };
            let (post_norm, fused_gu, w_fg, w_fu, w_fd) = match layer {
                Nvfp4LayerGpu::DeltaNet(dn) => {
                    self.push_native_gemv(&mut plan, dn.w_qkv, self.va_x_norm, self.va_qkv, m_u16, true);
                    self.push_native_gemv(&mut plan, dn.w_gate, self.va_x_norm, self.va_z, m_u16, false);
                    self.push_native_gemv(&mut plan, dn.w_alpha_beta, self.va_x_norm, self.va_alpha_beta, m_u16, false);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state[in_b].to_le_bytes());
                        p[16..24].copy_from_slice(&dn.conv_state[out_b].to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[40..44].copy_from_slice(&conv_ch.to_le_bytes());
                        p[44..48].copy_from_slice(&m_u32.to_le_bytes());
                        plan.push((self.kernels.conv1d_silu_multi, ((conv_ch + 255) / 256, ((m_real + 15) / 16) as u16, 1), p, 48, true));
                    }
                    self.push_deltanet(&mut plan, dn, in_b, out_b, m_u32);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated_multi, (32, m_u16, 1), p, 36, true));
                    }
                    self.push_native_gemv(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, m_u16, true);
                    (dn.post_attn_norm, dn.ffn_gate_up_fused, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down)
                }
                Nvfp4LayerGpu::FullGqa(g) => {
                    let q_stride = (self.cfg.n_heads * self.cfg.head_dim * 2) as u32;
                    let v_dst = g.v_cache + (pos_base as u64) * (kv_dim as u64) * 4;
                    self.push_native_gemv(&mut plan, g.w_q, self.va_x_norm, self.va_qkv, m_u16, true);
                    self.push_native_gemv(&mut plan, g.w_k, self.va_x_norm, self.va_conv_out, m_u16, false);
                    self.push_native_gemv(&mut plan, g.w_v, self.va_x_norm, v_dst, m_u16, false);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&g.attn_q_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[40..44].copy_from_slice(&q_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&512u32.to_le_bytes());
                        p[48..52].copy_from_slice(&(nh * 256).to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&0u32.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nh, m_u16, 1), p, 64, true));
                    }
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&g.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&g.k_cache.to_le_bytes());
                        p[40..44].copy_from_slice(&kv_dim.to_le_bytes());
                        p[44..48].copy_from_slice(&256u32.to_le_bytes());
                        p[48..52].copy_from_slice(&kv_dim.to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&pos_base.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nkv, m_u16, 1), p, 64, false));
                    }
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&g.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&g.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[40..44].copy_from_slice(&pos_base.to_le_bytes());
                        p[44..48].copy_from_slice(&nkv.to_le_bytes());
                        p[48..52].copy_from_slice(&gqa.to_le_bytes());
                        p[52..56].copy_from_slice(&scale.to_le_bytes());
                        p[56..60].copy_from_slice(&q_stride.to_le_bytes());
                        p[60..64].copy_from_slice(&nh.to_le_bytes());
                        plan.push((self.kernels.attn_causal_multi, (nh, m_u16, 1), p, 64, true));
                    }
                    self.push_native_gemv(&mut plan, g.w_o, self.va_o_gated, self.va_attn_out, m_u16, true);
                    (g.post_attn_norm, g.ffn_gate_up_fused, g.w_ffn_gate, g.w_ffn_up, g.w_ffn_down)
                }
            };
            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_attn_out, post_norm, self.va_x_norm, m_u32, true);
            if m_real == 1 && fused_gu {
                if let (
                    NativeMatKind::Nvfp4 { scale_va: s_gu, global_scale: gs_g },
                    NativeMatKind::Nvfp4 { global_scale: gs_u, .. },
                ) = (w_fg.kind, w_fu.kind)
                {
                    let mut p = [0u8; 64];
                    p[0..8].copy_from_slice(&w_fg.w_va.to_le_bytes());
                    p[8..16].copy_from_slice(&s_gu.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_x_norm.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                    p[32..40].copy_from_slice(&self.va_lut.to_le_bytes());
                    p[40..44].copy_from_slice(&inter.to_le_bytes());
                    p[44..48].copy_from_slice(&w_fg.k_dim.to_le_bytes());
                    p[48..52].copy_from_slice(&gs_g.to_le_bytes());
                    p[52..56].copy_from_slice(&gs_u.to_le_bytes());
                    plan.push((self.kernels.gemv_nvfp4_swiglu, ((inter + 7) / 8, 1, 1), p, 56, true));
                }
            } else {
                self.push_native_gemv(&mut plan, w_fg, self.va_x_norm, self.va_ffn_gate, m_u16, true);
                self.push_native_gemv(&mut plan, w_fu, self.va_x_norm, self.va_ffn_up, m_u16, false);
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nn) = next_norm {
                self.push_native_gemv(&mut plan, w_fd, self.va_ffn_act, self.va_o_gated, m_u16, true);
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_o_gated, nn, self.va_x_norm, m_u32, true);
            }
        }
        if compute_last_logits {
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_native_gemv(&mut plan, self.w_output, last_x, self.va_logits, 1, true);
            self.push_argmax(&mut plan);
        }
        plan
    }

    fn build_hmma_prefill_plan(&self, pos_base: u32, m_real: usize, compute_last_logits: bool) -> Vec<OpPlanEntry> {
        let m_pad = ((m_real + 127) & !127) as u32;
        let m_u32 = m_real as u32;
        let m_u16 = m_real as u16;
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let conv_ch = self.cfg.conv_channels() as u32;
        let in_b = self.state_bank;
        let out_b = self.state_bank ^ 1;

        let mut plan = Vec::with_capacity(640);
        self.push_embed(&mut plan, m_u32);
        let first_norm = match &self.layers[0] {
            Nvfp4LayerGpu::DeltaNet(dn) => dn.attn_norm,
            Nvfp4LayerGpu::FullGqa(g) => g.attn_norm,
        };
        self.push_rmsnorm(&mut plan, self.va_x, first_norm, self.va_x_norm, m_u32, true);

        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < self.cfg.num_layers {
                Some(match &self.layers[li + 1] {
                    Nvfp4LayerGpu::DeltaNet(dn) => dn.attn_norm,
                    Nvfp4LayerGpu::FullGqa(g) => g.attn_norm,
                })
            } else if compute_last_logits {
                Some(self.va_output_norm)
            } else {
                None
            };
            const FP8_PRE_SCALE: f32 = 8.0;
            const NVFP4_PRE_SCALE: f32 = 16.0;
            let (post_norm, w_fg, w_fu, w_fd) = match layer {
                Nvfp4LayerGpu::DeltaNet(dn) => {
                    if self.use_bf16_hmma_prefill {
                        self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_u32, m_pad, h, true);
                    } else if matches!(dn.w_qkv.kind, NativeMatKind::Nvfp4 { .. }) {
                        self.push_f32_to_nvfp4(&mut plan, self.va_x_norm, m_u32, m_pad, h, NVFP4_PRE_SCALE, true);
                    } else {
                        self.push_f32_to_fp8(&mut plan, self.va_x_norm, m_u32, m_pad, h, FP8_PRE_SCALE, true);
                    }
                    let attn_ps = if matches!(dn.w_qkv.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
                    let conc_wait = self.use_bf16_hmma_prefill;
                    self.push_tc_prefill_mat(&mut plan, dn.w_qkv, self.va_x_norm, self.va_qkv, m_u16, m_pad, attn_ps, true);
                    self.push_tc_prefill_mat(&mut plan, dn.w_gate, self.va_x_norm, self.va_z, m_u16, m_pad, attn_ps, conc_wait);
                    self.push_native_gemv(&mut plan, dn.w_alpha_beta, self.va_x_norm, self.va_alpha_beta, m_u16, false);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state[in_b].to_le_bytes());
                        p[16..24].copy_from_slice(&dn.conv_state[out_b].to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[40..44].copy_from_slice(&conv_ch.to_le_bytes());
                        p[44..48].copy_from_slice(&m_u32.to_le_bytes());
                        plan.push((self.kernels.conv1d_silu_multi, ((conv_ch + 255) / 256, ((m_real + 15) / 16) as u16, 1), p, 48, true));
                    }
                    self.push_deltanet(&mut plan, dn, in_b, out_b, m_u32);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated_multi, (32, m_u16, 1), p, 36, true));
                    }
                    let out_ps = if matches!(dn.w_ssm_out.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
                    if self.use_bf16_hmma_prefill {
                        self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_u32, m_pad, dn.w_ssm_out.k_dim, true);
                    } else if matches!(dn.w_ssm_out.kind, NativeMatKind::Nvfp4 { .. }) {
                        self.push_f32_to_nvfp4(&mut plan, self.va_o_gated, m_u32, m_pad, dn.w_ssm_out.k_dim, out_ps, true);
                    } else {
                        self.push_f32_to_fp8(&mut plan, self.va_o_gated, m_u32, m_pad, dn.w_ssm_out.k_dim, out_ps, true);
                    }
                    self.push_tc_prefill_mat(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, m_u16, m_pad, out_ps, true);
                    (dn.post_attn_norm, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down)
                }
                Nvfp4LayerGpu::FullGqa(g) => {
                    let q_stride = (self.cfg.n_heads * self.cfg.head_dim * 2) as u32;
                    let v_dst = g.v_cache + (pos_base as u64) * (kv_dim as u64) * 4;
                    let attn_ps = if matches!(g.w_q.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
                    if self.use_bf16_hmma_prefill {
                        self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_u32, m_pad, h, true);
                    } else if matches!(g.w_q.kind, NativeMatKind::Nvfp4 { .. }) {
                        self.push_f32_to_nvfp4(&mut plan, self.va_x_norm, m_u32, m_pad, h, attn_ps, true);
                    } else {
                        self.push_f32_to_fp8(&mut plan, self.va_x_norm, m_u32, m_pad, h, attn_ps, true);
                    }
                    let conc_wait = self.use_bf16_hmma_prefill;
                    self.push_tc_prefill_mat(&mut plan, g.w_q, self.va_x_norm, self.va_qkv, m_u16, m_pad, attn_ps, true);
                    self.push_tc_prefill_mat(&mut plan, g.w_k, self.va_x_norm, self.va_conv_out, m_u16, m_pad, attn_ps, conc_wait);
                    self.push_tc_prefill_mat(&mut plan, g.w_v, self.va_x_norm, v_dst, m_u16, m_pad, attn_ps, conc_wait);
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&g.attn_q_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[40..44].copy_from_slice(&q_stride.to_le_bytes());
                        p[44..48].copy_from_slice(&512u32.to_le_bytes());
                        p[48..52].copy_from_slice(&(nh * 256).to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&0u32.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nh, m_u16, 1), p, 64, true));
                    }
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&g.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_cos_tbl.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_sin_tbl.to_le_bytes());
                        p[32..40].copy_from_slice(&g.k_cache.to_le_bytes());
                        p[40..44].copy_from_slice(&kv_dim.to_le_bytes());
                        p[44..48].copy_from_slice(&256u32.to_le_bytes());
                        p[48..52].copy_from_slice(&kv_dim.to_le_bytes());
                        p[52..56].copy_from_slice(&pos_base.to_le_bytes());
                        p[56..60].copy_from_slice(&pos_base.to_le_bytes());
                        p[60..64].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_multi, (nkv, m_u16, 1), p, 64, false));
                    }
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&g.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&g.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[40..44].copy_from_slice(&pos_base.to_le_bytes());
                        p[44..48].copy_from_slice(&nkv.to_le_bytes());
                        p[48..52].copy_from_slice(&gqa.to_le_bytes());
                        p[52..56].copy_from_slice(&scale.to_le_bytes());
                        p[56..60].copy_from_slice(&q_stride.to_le_bytes());
                        p[60..64].copy_from_slice(&(nh | (m_u32 << 16)).to_le_bytes());
                        plan.push((self.kernels.attn_causal_br8, (nh, ((m_real + 7) / 8) as u16, 1), p, 64, true));
                    }
                    let o_ps = if matches!(g.w_o.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
                    if self.use_bf16_hmma_prefill {
                        self.push_f32_to_bf16(&mut plan, self.va_o_gated, m_u32, m_pad, g.w_o.k_dim, true);
                    } else if matches!(g.w_o.kind, NativeMatKind::Nvfp4 { .. }) {
                        self.push_f32_to_nvfp4(&mut plan, self.va_o_gated, m_u32, m_pad, g.w_o.k_dim, o_ps, true);
                    } else {
                        self.push_f32_to_fp8(&mut plan, self.va_o_gated, m_u32, m_pad, g.w_o.k_dim, o_ps, true);
                    }
                    self.push_tc_prefill_mat(&mut plan, g.w_o, self.va_o_gated, self.va_attn_out, m_u16, m_pad, o_ps, true);
                    (g.post_attn_norm, g.w_ffn_gate, g.w_ffn_up, g.w_ffn_down)
                }
            };
            self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_attn_out, post_norm, self.va_x_norm, m_u32, true);
            let ffn_ps = if matches!(w_fg.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
            if self.use_bf16_hmma_prefill {
                self.push_f32_to_bf16(&mut plan, self.va_x_norm, m_u32, m_pad, h, true);
            } else if matches!(w_fg.kind, NativeMatKind::Nvfp4 { .. }) {
                self.push_f32_to_nvfp4(&mut plan, self.va_x_norm, m_u32, m_pad, h, ffn_ps, true);
            } else {
                self.push_f32_to_fp8(&mut plan, self.va_x_norm, m_u32, m_pad, h, ffn_ps, true);
            }
            let conc_wait = self.use_bf16_hmma_prefill;
            self.push_tc_prefill_mat(&mut plan, w_fg, self.va_x_norm, self.va_ffn_gate, m_u16, m_pad, ffn_ps, true);
            self.push_tc_prefill_mat(&mut plan, w_fu, self.va_x_norm, self.va_ffn_up, m_u16, m_pad, ffn_ps, conc_wait);
            {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_ffn_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&(m_u32 * inter).to_le_bytes());
                plan.push((self.kernels.swiglu, ((m_u32 * inter + 255) / 256, 1, 1), p, 28, true));
            }
            if let Some(nn) = next_norm {
                let fd_ps = if matches!(w_fd.kind, NativeMatKind::Nvfp4 { .. }) { NVFP4_PRE_SCALE } else { FP8_PRE_SCALE };
                if self.use_bf16_hmma_prefill {
                    self.push_f32_to_bf16(&mut plan, self.va_ffn_act, m_u32, m_pad, inter, true);
                } else if matches!(w_fd.kind, NativeMatKind::Nvfp4 { .. }) {
                    self.push_f32_to_nvfp4(&mut plan, self.va_ffn_act, m_u32, m_pad, inter, fd_ps, true);
                } else {
                    self.push_f32_to_fp8(&mut plan, self.va_ffn_act, m_u32, m_pad, inter, fd_ps, true);
                }
                self.push_tc_prefill_mat(&mut plan, w_fd, self.va_ffn_act, self.va_o_gated, m_u16, m_pad, fd_ps, true);
                self.push_res_add_rmsnorm(&mut plan, self.va_x, self.va_o_gated, nn, self.va_x_norm, m_u32, true);
            }
        }
        if compute_last_logits {
            let last_x = self.va_x_norm + ((m_real - 1) as u64) * (h as u64) * 4;
            self.push_native_gemv(&mut plan, self.w_output, last_x, self.va_logits, 1, true);
            self.push_argmax(&mut plan);
        }
        let _ = self.kernels.swiglu_packed;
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

    fn index_m1_patches(&self, plan: &[OpPlanEntry]) -> Vec<GqaM1Patch> {
        let mut patches = Vec::new();
        let mut gqa_it = self.layers.iter().filter_map(|l| match l {
            Nvfp4LayerGpu::FullGqa(g) => Some(g),
            _ => None,
        });
        for (i, op) in plan.iter().enumerate() {
            if op.0.va == self.kernels.attn_causal_multi.va {
                let g = gqa_it.next().expect("FullGqa layer count");
                let v_py_off = match g.w_v.kind {
                    NativeMatKind::Nvfp4 { .. } => 24,
                    NativeMatKind::Fp8 { .. } | NativeMatKind::Bf16 => 16,
                };
                patches.push(GqaM1Patch {
                    v_op_idx: i - 3,
                    v_py_off,
                    v_cache_base: g.v_cache,
                    q_rope_idx: i - 2,
                    k_rope_idx: i - 1,
                    attn_idx: i,
                });
            }
        }
        patches
    }

    #[inline]
    fn read_out_token(&self, dev: &VoltaDevice) -> u32 {
        let sl = dev.buf(self.out_toks_sys_id).as_slice();
        u32::from_le_bytes(sl[0..4].try_into().unwrap())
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
        self.stage_tokens(dev, &[token_id]);
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u64;
        let mut cache = self.m1_plan_cache.borrow_mut();
        let rebuild = match cache.as_ref() {
            Some(c) => c.state_bank != self.state_bank || c.compute_logits != compute_logits,
            None => true,
        };
        if rebuild {
            let plan = self.build_gemv_plan(pos, 1, compute_logits);
            let patches = self.index_m1_patches(&plan);
            *cache = Some(CachedM1Plan {
                state_bank: self.state_bank,
                compute_logits,
                plan,
                patches,
            });
        } else {
            let c = cache.as_mut().unwrap();
            let pos_le = pos.to_le_bytes();
            let v_off = (pos as u64) * kv_dim * 4;
            for gp in &c.patches {
                let v_dst = (gp.v_cache_base + v_off).to_le_bytes();
                c.plan[gp.v_op_idx].2[gp.v_py_off..gp.v_py_off + 8].copy_from_slice(&v_dst);
                c.plan[gp.q_rope_idx].2[52..56].copy_from_slice(&pos_le);
                c.plan[gp.k_rope_idx].2[52..56].copy_from_slice(&pos_le);
                c.plan[gp.k_rope_idx].2[56..60].copy_from_slice(&pos_le);
                c.plan[gp.attn_idx].2[40..44].copy_from_slice(&pos_le);
            }
        }
        let gpu_ns = Self::execute_plan(dev, &cache.as_ref().unwrap().plan, use_fast)?;
        Ok((if compute_logits { self.read_out_token(dev) } else { 0 }, gpu_ns))
    }

    pub fn prefill_tokens(
        &mut self,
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
            return Err(format!("prefill exceeds max_seq={}", self.max_seq));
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
                self.stage_tokens(dev, &tokens[off..off + chunk]);
                let plan = self.build_hmma_prefill_plan(pos, chunk, is_last && compute_last_logits);
                Self::execute_plan(dev, &plan, true)?;
                self.state_bank ^= 1;
                if is_last && compute_last_logits {
                    next_tok = self.read_out_token(dev);
                }
                off += chunk;
            } else if rem >= 2 {
                let chunk = rem.min(32);
                let is_last = off + chunk == tokens.len();
                self.stage_tokens(dev, &tokens[off..off + chunk]);
                let plan = self.build_gemv_plan(pos, chunk, is_last && compute_last_logits);
                Self::execute_plan(dev, &plan, true)?;
                if chunk > 16 {
                    self.state_bank ^= 1;
                }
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
    ) -> Result<(Vec<u32>, Nvfp4Sm120Stats), String> {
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
        let stats = Nvfp4Sm120Stats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: gen.len(),
            prefill_ms,
            prefill_tok_s: (prompt_tokens.len() as f64) / (prefill_ms * 1e-3).max(1e-9),
            decode_ms: decode_s * 1e3,
            decode_tok_s: (gen.len() as f64) / decode_s.max(1e-9),
        };
        Ok((gen, stats))
    }

    /// Streaming OpenAI-ready generation resuming from a restored prefix snapshot at `prefix_matched`:
    /// supports native `OMMA.SF` FP4 + `QMMA` FP8 prefill, fused `M=1` NVFP4 SwiGLU decode,
    /// full sampling (`temperature`/`top_k`/`top_p`/`min_p`/penalties/`seed`), `<think>...</think>`
    /// separation, custom `stop` strings, and live `AtomicBool` disconnect cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_sampled_from_prefix<F>(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        prefix_matched: usize,
        sampling: &SamplingParams,
        start_in_think: bool,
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
            let full = self.tokenizer.decode(&generated);
            if full.len() > decoded_len {
                let mut end = full.len();
                while end > decoded_len && full[..end].ends_with('\u{FFFD}') {
                    end -= '\u{FFFD}'.len_utf8();
                }
                if end > decoded_len {
                    let piece = &full[decoded_len..end];
                    decoded_len = end;
                    emit_text(
                        piece,
                        &mut in_think,
                        &mut pending_tag,
                        &mut reasoning_text,
                        &mut content_text,
                        &mut on_delta,
                    );
                }
            }
            if !sampling.stop.is_empty() {
                let mut hit_stop = false;
                for s in &sampling.stop {
                    if !s.is_empty() && content_text.ends_with(s.as_str()) {
                        let new_len = content_text.len() - s.len();
                        content_text.truncate(new_len);
                        hit_stop = true;
                        break;
                    }
                }
                if hit_stop {
                    finish_reason = "stop".to_string();
                    break;
                }
            }
            if generated.len() >= max_new || (pos as usize) + 1 >= self.max_seq {
                break;
            }
            let (nt_arg, _) = self.step_token(dev, next_tok, pos, true, true)?;
            next_tok = if greedy_fast {
                nt_arg
            } else {
                self.read_logits_f32(dev, &mut logits_buf)?;
                sample_from_logits(&mut logits_buf, sampling, &history, &mut rng)
            };
            stats.total_steps += 1;
            stats.m1_steps += 1;
            pos += 1;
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
        stats.mean_accept_per_spec_step = 1.0;
        stats.mean_tokens_per_step = 1.0;
        Ok((finish_reason, reasoning_text, content_text, stats))
    }
}
