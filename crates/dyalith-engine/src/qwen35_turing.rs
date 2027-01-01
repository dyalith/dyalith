//! Bare-metal NVIDIA Turing (`sm_75`: Tesla T4 16 GB, RTX 2060/2070/2080/2080 Ti,
//! RTX 2080 Ti 22 GB mod, Quadro RTX 4000/5000/6000/8000, TITAN RTX, GTX 16x0,
//! CMP 30HX/40HX/50HX) hybrid **Qwen3.5** adapter engine.
//!
//! *(Note: CMP 90HX `0x220D` is Ampere GA102 `sm_86`, not Turing `sm_75`.)*
//!
//! Strictly standalone adapter — zero modifications to `qwen35_engine.rs` or `qwen35_sm70.rs`.
//! Features wired by default:
//! - Static `Sm75Backend` audit before uploading any kernel to VRAM
//! - **`Auto-TurboQuant KV`** (`KvCacheMode::Auto` — engages compressed KV automatically on
//!   `<= 16 GiB` cards such as Tesla T4 16 GB, RTX 2080 Ti 11 GB, RTX 2060 6/12 GB, CMP 30HX/40HX/50HX)
//! - **Zero-VRAM `mmap` embeddings** (`EmbdMmapMode::Auto`, `MmapEmbdTable`)
//! - **P2P / Host-AR fallback** (`select_turing_allreduce_mode()`)
//!
//! Verification status: `statically-audited + nvdisasm-verified (awaiting live silicon)`.
//! License: MIT-NoClaude-OpenAI-1.0.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_formats::gguf::{
    dequant_ggml_row, pack_gguf_matrix_to_q8g32_f32, pack_iq4_to_iq4g32_f32,
    pack_q4_01_to_q4g32_bf16, pack_q4_k_to_q4g32_bf16, pack_q5_k_to_q5g32_bf16,
    pack_q6_k_to_q6g16_bf16, GgmlType, GgufBpeTokenizer, GgufSet,
};
use dyalith_formats::mmap_embd::MmapEmbdTable;
use dyalith_hal_nvrm::volta_dev::{BatchOp, GpuArchFamily, VoltaDevice};
use dyalith_isa_sm75::backend::Sm75Backend;
use dyalith_isa_sm75::kernels_sm75::{
    emit_argmax_f32_stage1_sm75, emit_argmax_f32_stage2_sm75,
    emit_attention_decode_d256_gated_f32_sm75, emit_conv1d_silu_k4_f32_sm75,
    emit_deltanet_step_d128_f32_sm75, emit_exl3_gemv_idp4a_sm75,
    emit_gemv_iq4g32_f32_sm75, emit_gemv_q4g32_bf16_f32_sm75, emit_gemv_q5g32_bf16_f32_sm75,
    emit_gemv_q6g16_bf16_f32_sm75, emit_gemv_q8g32_f32_sm75, emit_kv_append_f32_sm75,
    emit_qwen35_head_norm_rope_d256_sm75, emit_rmsnorm_f32_sm75,
    emit_rmsnorm_gated_d128_f32_sm75, emit_swiglu_f32_sm75, emit_vec_add_f32_sm75,
};
use dyalith_isa_sm75::sass_sm75::GeneratedKernelSm75;
use dyalith_kv::kv_policy::{
    resolve_embd_mmap_policy, resolve_kv_cache_mode, CompressedKvLayerStore, EmbdMmapMode,
    KvCacheMode, ResolvedEmbdPlan, ResolvedKvPlan,
};
use dyalith_runtime::arch_dispatch::{select_turing_allreduce_mode, PascalAllReduceMode};

use crate::qwen35_sm120_engine::{build_partial_rope_tables, Qwen35Config};

/// Default KV context length scaled to Turing VRAM capacity (`fb_mib`):
/// - `<= 6.5 GiB` (RTX 2060 6 GB, CMP 30HX 6 GB): `2048`
/// - `<= 12.5 GiB` (RTX 2070/2080/CMP 40HX 8 GB, CMP 50HX 10 GB, RTX 2080 Ti 11 GB, RTX 2060 12 GB): `4096`
/// - `<= 16.5 GiB` (Tesla T4 16 GB, Quadro RTX 5000 16 GB): `8192`
/// - `<= 24.5 GiB` (RTX 2080 Ti 22 GB mod, TITAN RTX 24 GB, Quadro RTX 6000 24 GB): `16384`
/// - `> 24.5 GiB` (Quadro RTX 8000 48 GB): `32768`
pub const fn default_turing_max_seq_for_vram(fb_mib: u64) -> usize {
    if fb_mib <= 6_500 {
        2048
    } else if fb_mib <= 12_500 {
        4096
    } else if fb_mib <= 16_500 {
        8192
    } else if fb_mib <= 24_500 {
        16_384
    } else {
        32_768
    }
}

/// Returns `true` when Auto-TurboQuant KV compression is recommended by default (`<= 16 GiB`).
#[inline]
pub const fn turing_prefers_compressed_kv(fb_mib: u64) -> bool {
    fb_mib <= 16_500
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantKind {
    Q4G32Bf16,
    Q5G32Bf16,
    Q6G16Bf16,
    Iq4G32F32,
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

struct TuringQwen35Kernels {
    rmsnorm: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    kv_append: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_iq4g32: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    conv1d_silu: UploadedKernel,
    deltanet_step: UploadedKernel,
    rmsnorm_gated: UploadedKernel,
    head_norm_rope_d256: UploadedKernel,
    attn_d256_gated: UploadedKernel,
    argmax_s1: UploadedKernel,
    argmax_s2: UploadedKernel,
    _exl3_idp4a: UploadedKernel,
}

struct DeltaNetLayerGpu {
    attn_norm: u64,
    w_qkv: GpuMatrix,
    w_gate: GpuMatrix,
    w_alpha: GpuMatrix,
    w_beta: GpuMatrix,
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
    w_q: GpuMatrix,
    w_k: GpuMatrix,
    w_v: GpuMatrix,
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

enum Qwen35LayerGpu {
    DeltaNet(DeltaNetLayerGpu),
    FullGqa(FullGqaLayerGpu),
}

struct PackedMatrix {
    kind: QuantKind,
    qs: Vec<u8>,
    aux: Vec<u8>,
    aux2: Vec<u8>,
    n_rows: u32,
    k_dim: u32,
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
    } else if matches!(info.ggml_type, GgmlType::Iq4Nl | GgmlType::Iq4Xs) && k_dim % 32 == 0 {
        let (qs, sc) = pack_iq4_to_iq4g32_f32(info.ggml_type, raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(sc.len() * 4);
        for v in sc {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: QuantKind::Iq4G32F32,
            qs,
            aux,
            aux2: Vec::new(),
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

/// Bare-metal GPU-resident NVIDIA Turing (`sm_75`) Qwen3.5 hybrid DeltaNet + GQA inference engine.
pub struct Sm75Qwen35Engine {
    pub cfg: Qwen35Config,
    pub tokenizer: GgufBpeTokenizer,
    allreduce_mode: PascalAllReduceMode,
    gguf: GgufSet,
    max_seq: usize,
    kv_plan: ResolvedKvPlan,
    embd_plan: ResolvedEmbdPlan,
    embd_mmap: Option<MmapEmbdTable>,
    compressed_kv: Mutex<Vec<Option<CompressedKvLayerStore>>>,
    stg_id: usize,
    kernels: TuringQwen35Kernels,
    layers: Vec<Qwen35LayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    pub total_weight_bytes: usize,
    pub total_state_bytes: usize,
    pub load_time_s: f64,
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
    va_ffn_gate: u64,
    va_ffn_up: u64,
    va_ffn_act: u64,
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_out_token: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_state_base: u64,
    state_slab_bytes: usize,
}

impl Sm75Qwen35Engine {
    pub fn load_gguf<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
    ) -> Result<Self, String> {
        Self::load_gguf_with_options(dev, path, max_seq, KvCacheMode::Auto, EmbdMmapMode::Auto)
    }

    pub fn load_gguf_with_options<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
    ) -> Result<Self, String> {
        if dev.family() != GpuArchFamily::TuringSm75 {
            return Err(format!(
                "Sm75Qwen35Engine requires Turing sm_75 GPU, got {:?}",
                dev.family()
            ));
        }
        let t0 = Instant::now();
        let est_weights_bytes = std::fs::metadata(path.as_ref()).map(|m| m.len()).unwrap_or(0);
        let gguf = GgufSet::open_file(path.as_ref())?;
        let cfg = Qwen35Config::from_gguf(&gguf)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;

        let fallback_vram = dev.card.fb_mib.saturating_mul(1024 * 1024);
        let (total_vram, free_vram) = dev
            .query_vram_bytes()
            .unwrap_or((fallback_vram, fallback_vram));
        let full_attn_layers = (0..cfg.num_layers).filter(|&l| cfg.is_full_attn(l)).count();
        let kv_plan = resolve_kv_cache_mode(
            kv_mode,
            total_vram,
            free_vram,
            est_weights_bytes,
            full_attn_layers,
            cfg.n_kv_heads,
            cfg.head_dim,
            max_seq,
        );
        let use_compressed_kv = kv_plan.effective_mode != KvCacheMode::Fp32;
        println!("  {}", kv_plan.format_log_line(total_vram));

        let embd_bytes = gguf
            .tensors
            .get("token_embd.weight")
            .map(|t| t.nbytes as u64)
            .unwrap_or(0);
        let embd_plan = resolve_embd_mmap_policy(
            embd_mmap_mode,
            total_vram,
            free_vram,
            est_weights_bytes.saturating_sub(embd_bytes),
            embd_bytes,
            kv_plan.kv_bytes_for_seq(max_seq),
        );
        let embd_mmap = if embd_plan.enabled {
            MmapEmbdTable::from_gguf(&gguf, "token_embd.weight").ok()
        } else {
            None
        };
        println!("  {}", embd_plan.format_log_line());

        let allreduce_mode = select_turing_allreduce_mode(
            std::slice::from_ref(&dev.card),
            dev.card.supports_bar1_p2p_hint(),
            dev.card.pcie_link_width(),
            false,
        );

        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;

        // Audit and upload all 17 pure-Rust Turing sm_75 SASS kernels into one 4 KiB-aligned slab
        let raw_ks: [GeneratedKernelSm75; 17] = [
            emit_rmsnorm_f32_sm75(),
            emit_swiglu_f32_sm75(),
            emit_vec_add_f32_sm75(),
            emit_kv_append_f32_sm75(),
            emit_gemv_q4g32_bf16_f32_sm75(),
            emit_gemv_q5g32_bf16_f32_sm75(),
            emit_gemv_q6g16_bf16_f32_sm75(),
            emit_gemv_iq4g32_f32_sm75(),
            emit_gemv_q8g32_f32_sm75(),
            emit_conv1d_silu_k4_f32_sm75(),
            emit_deltanet_step_d128_f32_sm75(),
            emit_rmsnorm_gated_d128_f32_sm75(),
            emit_qwen35_head_norm_rope_d256_sm75(),
            emit_attention_decode_d256_gated_f32_sm75(),
            emit_argmax_f32_stage1_sm75(),
            emit_argmax_f32_stage2_sm75(),
            emit_exl3_gemv_idp4a_sm75(),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 17];
        for (i, k) in raw_ks.iter().enumerate() {
            Sm75Backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_75 audit failed for {}: {vs:?}", k.name))?;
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
            block_x: raw_ks[i].block_x,
        };
        let kernels = TuringQwen35Kernels {
            rmsnorm: mk_k(0),
            swiglu: mk_k(1),
            vec_add: mk_k(2),
            kv_append: mk_k(3),
            gemv_q4g32: mk_k(4),
            gemv_q5g32: mk_k(5),
            gemv_q6g16: mk_k(6),
            gemv_iq4g32: mk_k(7),
            gemv_q8g32: mk_k(8),
            conv1d_silu: mk_k(9),
            deltanet_step: mk_k(10),
            rmsnorm_gated: mk_k(11),
            head_norm_rope_d256: mk_k(12),
            attn_d256_gated: mk_k(13),
            argmax_s1: mk_k(14),
            argmax_s2: mk_k(15),
            _exl3_idp4a: mk_k(16),
        };

        // Scratch activation + RoPE table VRAM slab
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes;
            off
        };
        let conv_channels_init = cfg.ssm_inner_size + 2 * cfg.ssm_group_count * cfg.ssm_state_size;
        let q_full_init = cfg.n_heads * cfg.head_dim * 2;
        let attn_buf_elems = (cfg.n_heads * cfg.head_dim)
            .max(cfg.ssm_inner_size)
            .max(cfg.hidden_dim);
        let o_x = slot(cfg.hidden_dim * 4);
        let o_xn = slot(cfg.hidden_dim * 4);
        let o_qkv = slot(conv_channels_init.max(q_full_init) * 4);
        let o_conv = slot(conv_channels_init * 4);
        let o_z = slot(cfg.ssm_inner_size * 4);
        let o_alpha = slot(cfg.ssm_time_step_rank * 4);
        let o_beta = slot(cfg.ssm_time_step_rank * 4);
        let o_attn = slot(attn_buf_elems * 4);
        let o_og = slot(attn_buf_elems * 4);
        let o_kt = slot(cfg.n_kv_heads * cfg.head_dim * 4);
        let o_vt = slot(cfg.n_kv_heads * cfg.head_dim * 4);
        let o_kn = slot(cfg.n_kv_heads * cfg.head_dim * 4);
        let o_fg = slot(cfg.inter_dim * 4);
        let o_fu = slot(cfg.inter_dim * 4);
        let o_fa = slot(cfg.inter_dim * 4);
        let o_logits = slot(cfg.vocab_size * 4);
        let o_av = slot(256 * 4);
        let o_ai = slot(256 * 4);
        let o_ot = slot(16);
        let rope_bytes = max_seq * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_vram = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_vram).gpu_va;

        let (cos_tbl, sin_tbl) = build_partial_rope_tables(max_seq, cfg.rope_dim, cfg.rope_freq_base);
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // State slab (DeltaNet recurrent states + GQA KV caches)
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes;
            off
        };
        let mut layer_state_offs = Vec::with_capacity(cfg.num_layers);
        let conv_state_bytes = (cfg.ssm_conv_kernel - 1) * conv_channels_init * 4;
        let ssm_state_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let kv_one_bytes = if use_compressed_kv {
            256
        } else {
            max_seq * cfg.n_kv_heads * cfg.head_dim * 4
        };
        let mut compressed_kv_layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn(l) {
                layer_state_offs.push((st_slot(kv_one_bytes), st_slot(kv_one_bytes)));
                compressed_kv_layers.push(if use_compressed_kv {
                    Some(CompressedKvLayerStore::new(
                        kv_plan.effective_mode,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    )?)
                } else {
                    None
                });
            } else {
                layer_state_offs.push((st_slot(conv_state_bytes), st_slot(ssm_state_bytes)));
                compressed_kv_layers.push(None);
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_vram = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_state_base, state_slab_bytes)?;

        // Pack & upload layers
        let mut total_weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let to_mat = |base: u64, t: (QuantKind, usize, usize, usize, u32, u32)| GpuMatrix {
            kind: t.0,
            qs_va: base + t.1 as u64,
            aux_va: base + t.2 as u64,
            aux2_va: if t.3 == 0 { 0 } else { base + t.3 as u64 },
            n_rows: t.4,
            k_dim: t.5,
        };
        for l in 0..cfg.num_layers {
            let p = |suffix: &str| format!("blk.{l}.{suffix}");
            let (st0, st1) = layer_state_offs[l];
            let mut sb = SlabBuilder::new();
            if cfg.is_full_attn(l) {
                let attn_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("attn_norm.weight"))?);
                let w_q = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_q.weight"))?);
                let w_k = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_k.weight"))?);
                let w_v = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_v.weight"))?);
                let attn_q_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("attn_q_norm.weight"))?);
                let attn_k_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("attn_k_norm.weight"))?);
                let w_o = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_output.weight"))?);
                let post_attn_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("post_attention_norm.weight"))?);
                let w_ffn_gate = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_gate.weight"))?);
                let w_ffn_up = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_up.weight"))?);
                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_down.weight"))?);
                let slab = sb.finish();
                let id = dev.alloc_vram(slab.len())?;
                let base = dev.buf(id).gpu_va;
                upload_chunked(dev, stg_id, base, &slab)?;
                total_weight_bytes += slab.len();
                layers.push(Qwen35LayerGpu::FullGqa(FullGqaLayerGpu {
                    attn_norm: base + attn_norm as u64,
                    w_q: to_mat(base, w_q),
                    w_k: to_mat(base, w_k),
                    w_v: to_mat(base, w_v),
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
            } else {
                let attn_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("attn_norm.weight"))?);
                let w_qkv = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_qkv.weight"))?);
                let w_gate = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("attn_gate.weight"))?);
                let w_alpha = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ssm_alpha.weight"))?);
                let w_beta = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ssm_beta.weight"))?);
                let ssm_conv1d_w = sb.push(&read_f32_tensor_bytes(&gguf, &p("ssm_conv1d.weight"))?);
                let ssm_dt_bias = sb.push(&read_f32_tensor_bytes(&gguf, &p("ssm_dt.bias"))?);
                let ssm_a = sb.push(&read_f32_tensor_bytes(&gguf, &p("ssm_a"))?);
                let ssm_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("ssm_norm.weight"))?);
                let w_ssm_out = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ssm_out.weight"))?);
                let post_attn_norm = sb.push(&read_f32_tensor_bytes(&gguf, &p("post_attention_norm.weight"))?);
                let w_ffn_gate = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_gate.weight"))?);
                let w_ffn_up = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_up.weight"))?);
                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(&gguf, &p("ffn_down.weight"))?);
                let slab = sb.finish();
                let id = dev.alloc_vram(slab.len())?;
                let base = dev.buf(id).gpu_va;
                upload_chunked(dev, stg_id, base, &slab)?;
                total_weight_bytes += slab.len();
                layers.push(Qwen35LayerGpu::DeltaNet(DeltaNetLayerGpu {
                    attn_norm: base + attn_norm as u64,
                    w_qkv: to_mat(base, w_qkv),
                    w_gate: to_mat(base, w_gate),
                    w_alpha: to_mat(base, w_alpha),
                    w_beta: to_mat(base, w_beta),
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
        }

        // Output norm & LM head
        let out_norm_bytes = read_f32_tensor_bytes(&gguf, "output_norm.weight")?;
        let out_mat_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_mat = pack_tensor_from_gguf(&gguf, out_mat_name)?;
        let mut head_sb = SlabBuilder::new();
        let on_off = head_sb.push(&out_norm_bytes);
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(dev, stg_id, head_base, &head_slab)?;
        total_weight_bytes += head_slab.len();

        Ok(Self {
            cfg,
            tokenizer,
            allreduce_mode,
            gguf,
            max_seq,
            kv_plan,
            embd_plan,
            embd_mmap,
            compressed_kv: Mutex::new(compressed_kv_layers),
            stg_id,
            kernels,
            layers,
            va_output_norm: head_base + on_off as u64,
            w_output: to_mat(head_base, ow_t),
            total_weight_bytes,
            total_state_bytes: state_slab_bytes,
            load_time_s: t0.elapsed().as_secs_f64(),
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
            va_ffn_gate: sb_va + o_fg as u64,
            va_ffn_up: sb_va + o_fu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_out_token: sb_va + o_ot as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_state_base,
            state_slab_bytes,
        })
    }

    #[inline]
    pub fn allreduce_mode(&self) -> PascalAllReduceMode {
        self.allreduce_mode
    }

    #[inline]
    pub fn kv_plan(&self) -> &ResolvedKvPlan {
        &self.kv_plan
    }

    #[inline]
    pub fn embd_plan(&self) -> &ResolvedEmbdPlan {
        &self.embd_plan
    }

    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        let mut guard = self.compressed_kv.lock().unwrap_or_else(|e| e.into_inner());
        for opt in guard.iter_mut() {
            if let Some(store) = opt.as_mut() {
                store.clear();
            }
        }
        drop(guard);
        zero_vram_chunked(dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    fn upload_token_embedding(&self, dev: &mut VoltaDevice, token_id: u32) -> Result<(), String> {
        let h = self.cfg.hidden_dim;
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("token_id {tid} >= vocab_size {}", self.cfg.vocab_size));
        }
        let mut emb = vec![0.0f32; h];
        if let Some(ref tbl) = self.embd_mmap {
            tbl.gather_row_f32(token_id, &mut emb)?;
        } else {
            let (info, raw) = self.gguf.bytes("token_embd.weight")?;
            let row_bytes = info
                .ggml_type
                .tensor_nbytes(h)
                .ok_or("unsupported token_embd type")?;
            dequant_ggml_row(info.ggml_type, &raw[tid * row_bytes..(tid + 1) * row_bytes], &mut emb)?;
        }
        let stg_va = dev.buf(self.stg_id).gpu_va;
        let bytes = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, h * 4) };
        dev.buf_mut(self.stg_id).as_mut_slice()[..h * 4].copy_from_slice(bytes);
        dev.dma_copy(self.va_x, stg_va, h * 4)
    }

    fn build_token_plan(
        &self,
        pos: u32,
        compute_logits: bool,
        run_argmax: bool,
    ) -> Vec<(UploadedKernel, (u32, u16, u16), [u8; 72], usize, bool)> {
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let hk = self.cfg.ssm_group_count as u32;
        let hv = self.cfg.ssm_time_step_rank as u32;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let half_rope_bytes = ((self.cfg.rope_dim / 2) * 4) as u64;
        let cos_va = self.va_cos_tbl + (pos as u64) * half_rope_bytes;
        let sin_va = self.va_sin_tbl + (pos as u64) * half_rope_bytes;
        let seq_len = pos + 1;
        let conv_channels =
            (self.cfg.ssm_inner_size + 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size) as u32;

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 18 + 8);
        let push_rmsnorm = |plan: &mut Vec<_>, p_x: u64, p_w: u64, p_y: u64, wait: bool| {
            let mut p = [0u8; 72];
            p[0..8].copy_from_slice(&p_x.to_le_bytes());
            p[8..16].copy_from_slice(&p_w.to_le_bytes());
            p[16..24].copy_from_slice(&p_y.to_le_bytes());
            p[24..28].copy_from_slice(&h.to_le_bytes());
            p[28..32].copy_from_slice(&eps.to_le_bytes());
            plan.push((self.kernels.rmsnorm, (1, 1, 1), p, 32, wait));
        };
        let push_gemv = |plan: &mut Vec<_>, m: GpuMatrix, p_x: u64, p_y: u64, wait: bool| {
            let mut p = [0u8; 72];
            if m.kind == QuantKind::Q6G16Bf16 {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&p_x.to_le_bytes());
                p[32..40].copy_from_slice(&p_y.to_le_bytes());
                p[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push((self.kernels.gemv_q6g16, ((m.n_rows + 7) / 8, 1, 1), p, 48, wait));
            } else {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&p_x.to_le_bytes());
                p[24..32].copy_from_slice(&p_y.to_le_bytes());
                p[32..36].copy_from_slice(&m.n_rows.to_le_bytes());
                p[36..40].copy_from_slice(&m.k_dim.to_le_bytes());
                let k = match m.kind {
                    QuantKind::Q4G32Bf16 => self.kernels.gemv_q4g32,
                    QuantKind::Q5G32Bf16 => self.kernels.gemv_q5g32,
                    QuantKind::Iq4G32F32 => self.kernels.gemv_iq4g32,
                    QuantKind::Q8G32F32 => self.kernels.gemv_q8g32,
                    QuantKind::Q6G16Bf16 => unreachable!(),
                };
                plan.push((k, ((m.n_rows + 7) / 8, 1, 1), p, 40, wait));
            }
        };
        let push_vec_add = |plan: &mut Vec<_>, p_a: u64, p_b: u64, p_out: u64, n: u32, wait: bool| {
            let mut p = [0u8; 72];
            p[0..8].copy_from_slice(&p_a.to_le_bytes());
            p[8..16].copy_from_slice(&p_b.to_le_bytes());
            p[16..24].copy_from_slice(&p_out.to_le_bytes());
            p[24..28].copy_from_slice(&n.to_le_bytes());
            plan.push((self.kernels.vec_add, ((n + 255) / 256, 1, 1), p, 28, wait));
        };
        let push_ffn = |plan: &mut Vec<_>, norm_w: u64, w_g: GpuMatrix, w_u: GpuMatrix, w_d: GpuMatrix| {
            push_rmsnorm(plan, self.va_x, norm_w, self.va_x_norm, true);
            push_gemv(plan, w_g, self.va_x_norm, self.va_ffn_gate, true);
            push_gemv(plan, w_u, self.va_x_norm, self.va_ffn_up, false);
            {
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_ffn_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&inter.to_le_bytes());
                plan.push((self.kernels.swiglu, ((inter + 255) / 256, 1, 1), p, 28, true));
            }
            push_gemv(plan, w_d, self.va_ffn_act, self.va_o_gated, true);
            push_vec_add(plan, self.va_x, self.va_o_gated, self.va_x, h, true);
        };

        for (li, layer) in self.layers.iter().enumerate() {
            match layer {
                Qwen35LayerGpu::DeltaNet(dn) => {
                    push_rmsnorm(&mut plan, self.va_x, dn.attn_norm, self.va_x_norm, li > 0);
                    push_gemv(&mut plan, dn.w_qkv, self.va_x_norm, self.va_qkv, true);
                    push_gemv(&mut plan, dn.w_gate, self.va_x_norm, self.va_z, false);
                    push_gemv(&mut plan, dn.w_alpha, self.va_x_norm, self.va_alpha, false);
                    push_gemv(&mut plan, dn.w_beta, self.va_x_norm, self.va_beta, false);
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                    p[8..16].copy_from_slice(&dn.conv_state.to_le_bytes());
                    p[16..24].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_conv_out.to_le_bytes());
                    p[32..36].copy_from_slice(&conv_channels.to_le_bytes());
                    plan.push((self.kernels.conv1d_silu, ((conv_channels + 255) / 256, 1, 1), p, 36, true));
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_alpha.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_beta.to_le_bytes());
                    p[24..32].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
                    p[32..40].copy_from_slice(&dn.ssm_a.to_le_bytes());
                    p[40..48].copy_from_slice(&dn.ssm_state.to_le_bytes());
                    p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                    p[56..60].copy_from_slice(&eps.to_le_bytes());
                    p[60..64].copy_from_slice(&hk.to_le_bytes());
                    p[64..68].copy_from_slice(&hv.to_le_bytes());
                    plan.push((self.kernels.deltanet_step, ((hv * 128 + 7) / 8, 1, 1), p, 68, true));
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                    p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                    p[32..36].copy_from_slice(&eps.to_le_bytes());
                    plan.push((self.kernels.rmsnorm_gated, (hv, 1, 1), p, 36, true));
                    push_gemv(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, true);
                    push_vec_add(&mut plan, self.va_x, self.va_attn_out, self.va_x, h, true);
                    push_ffn(&mut plan, dn.post_attn_norm, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down);
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    push_rmsnorm(&mut plan, self.va_x, gqa.attn_norm, self.va_x_norm, li > 0);
                    push_gemv(&mut plan, gqa.w_q, self.va_x_norm, self.va_qkv, true);
                    push_gemv(&mut plan, gqa.w_k, self.va_x_norm, self.va_k_tmp, false);
                    push_gemv(&mut plan, gqa.w_v, self.va_x_norm, self.va_v_tmp, false);
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                    p[8..16].copy_from_slice(&gqa.attn_q_norm.to_le_bytes());
                    p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                    p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                    p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                    p[40..44].copy_from_slice(&512u32.to_le_bytes());
                    p[44..48].copy_from_slice(&eps.to_le_bytes());
                    plan.push((self.kernels.head_norm_rope_d256, (nh, 1, 1), p, 48, true));
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                    p[8..16].copy_from_slice(&gqa.attn_k_norm.to_le_bytes());
                    p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                    p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                    p[32..40].copy_from_slice(&self.va_k_normed.to_le_bytes());
                    p[40..44].copy_from_slice(&256u32.to_le_bytes());
                    p[44..48].copy_from_slice(&eps.to_le_bytes());
                    plan.push((self.kernels.head_norm_rope_d256, (nkv, 1, 1), p, 48, false));
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_k_normed.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                    p[16..24].copy_from_slice(&gqa.k_cache.to_le_bytes());
                    p[24..32].copy_from_slice(&gqa.v_cache.to_le_bytes());
                    p[32..36].copy_from_slice(&pos.to_le_bytes());
                    p[36..40].copy_from_slice(&kv_dim.to_le_bytes());
                    plan.push((self.kernels.kv_append, ((kv_dim + 255) / 256, 1, 1), p, 40, true));
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                    p[8..16].copy_from_slice(&gqa.k_cache.to_le_bytes());
                    p[16..24].copy_from_slice(&gqa.v_cache.to_le_bytes());
                    p[24..32].copy_from_slice(&self.va_qkv.to_le_bytes());
                    p[32..40].copy_from_slice(&self.va_o_gated.to_le_bytes());
                    p[40..44].copy_from_slice(&seq_len.to_le_bytes());
                    p[44..48].copy_from_slice(&nkv.to_le_bytes());
                    p[48..52].copy_from_slice(&gqa_ratio.to_le_bytes());
                    p[52..56].copy_from_slice(&attn_scale.to_le_bytes());
                    plan.push((self.kernels.attn_d256_gated, (nh, 1, 1), p, 56, true));
                    push_gemv(&mut plan, gqa.w_o, self.va_o_gated, self.va_attn_out, true);
                    push_vec_add(&mut plan, self.va_x, self.va_attn_out, self.va_x, h, true);
                    push_ffn(&mut plan, gqa.post_attn_norm, gqa.w_ffn_gate, gqa.w_ffn_up, gqa.w_ffn_down);
                }
            }
        }

        if compute_logits {
            push_rmsnorm(&mut plan, self.va_x, self.va_output_norm, self.va_x_norm, true);
            push_gemv(&mut plan, self.w_output, self.va_x_norm, self.va_logits, true);
            if run_argmax {
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                p[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
                plan.push((self.kernels.argmax_s1, (256, 1, 1), p, 28, true));
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_out_token.to_le_bytes());
                plan.push((self.kernels.argmax_s2, (1, 1, 1), p, 24, true));
            }
        }
        plan
    }

    fn execute_plan(
        &self,
        dev: &mut VoltaDevice,
        plan: &[(UploadedKernel, (u32, u16, u16), [u8; 72], usize, bool)],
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

    fn run_compressed_gqa_step(&self, dev: &mut VoltaDevice, layer_idx: usize, pos: u32) -> Result<(), String> {
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let gqa_ratio = nh / nkv;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let read_f32 = |dev: &mut VoltaDevice, va: u64, n: usize| -> Result<Vec<f32>, String> {
            let mut raw = vec![0u8; n * 4];
            download_chunked(dev, self.stg_id, va, &mut raw)?;
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let q_rot = read_f32(dev, self.va_attn_out, nh * hd)?;
        let q_full = read_f32(dev, self.va_qkv, nh * hd * 2)?;
        let k_normed = read_f32(dev, self.va_k_normed, nkv * hd)?;
        let v_cur = read_f32(dev, self.va_v_tmp, nkv * hd)?;
        let mut o_gated = vec![0.0f32; nh * hd];
        {
            let mut guard = self.compressed_kv.lock().unwrap_or_else(|e| e.into_inner());
            let store = guard
                .get_mut(layer_idx)
                .and_then(|s| s.as_mut())
                .ok_or_else(|| format!("missing compressed KV store for layer {layer_idx}"))?;
            if (pos as usize) < store.seq_len() {
                store.truncate(pos as usize);
            }
            store.append(&k_normed, &v_cur)?;
            store.decode_attention_gqa(
                &q_rot,
                nh,
                gqa_ratio,
                attn_scale,
                Some((&q_full, hd * 2)),
                &mut o_gated,
            )?;
        }
        let out_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(o_gated.as_ptr() as *const u8, o_gated.len() * 4) };
        upload_chunked(dev, self.stg_id, self.va_o_gated, out_bytes)
    }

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
        self.upload_token_embedding(dev, token_id)?;
        let plan = self.build_token_plan(pos, compute_logits, true);
        let gpu_ns = if self.kv_plan.effective_mode == KvCacheMode::Fp32 {
            self.execute_plan(dev, &plan, use_fast_batch)?
        } else {
            let mut gqa_indices: Vec<usize> = self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| matches!(l, Qwen35LayerGpu::FullGqa(_)).then_some(i))
                .collect();
            gqa_indices.reverse();
            let mut total_ns = 0u64;
            let mut seg = Vec::new();
            let mut skip_next = false;
            for item in plan {
                let is_kv_append = item.0.va == self.kernels.kv_append.va;
                let is_attn_d256 = item.0.va == self.kernels.attn_d256_gated.va;
                if is_kv_append {
                    skip_next = true;
                    continue;
                }
                if is_attn_d256 && skip_next {
                    skip_next = false;
                    if !seg.is_empty() {
                        total_ns += self.execute_plan(dev, &seg, use_fast_batch)?;
                        seg.clear();
                    }
                    let layer_idx = gqa_indices
                        .pop()
                        .ok_or_else(|| "compressed KV layer index underflow".to_string())?;
                    self.run_compressed_gqa_step(dev, layer_idx, pos)?;
                    continue;
                }
                skip_next = false;
                seg.push(item);
            }
            if !seg.is_empty() {
                total_ns += self.execute_plan(dev, &seg, use_fast_batch)?;
            }
            total_ns
        };
        if !compute_logits {
            return Ok((0, gpu_ns));
        }
        let stg_va = dev.buf(self.stg_id).gpu_va;
        dev.dma_copy(stg_va, self.va_out_token, 8)?;
        let next_tok = u32::from_le_bytes(dev.buf(self.stg_id).as_slice()[0..4].try_into().unwrap());
        Ok((next_tok, gpu_ns))
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_token_plan(0, true, true).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turing_defaults_cover_t4_2080ti_22gb_and_cmp() {
        assert_eq!(default_turing_max_seq_for_vram(6144), 2048); // RTX 2060 6GB / CMP 30HX
        assert_eq!(default_turing_max_seq_for_vram(8192), 4096); // RTX 2070 / CMP 40HX
        assert_eq!(default_turing_max_seq_for_vram(11264), 4096); // RTX 2080 Ti 11GB
        assert_eq!(default_turing_max_seq_for_vram(16384), 8192); // Tesla T4 16GB
        assert_eq!(default_turing_max_seq_for_vram(22528), 16_384); // RTX 2080 Ti 22GB mod
        assert_eq!(default_turing_max_seq_for_vram(49152), 32_768); // Quadro RTX 8000 48GB

        assert!(turing_prefers_compressed_kv(6144));
        assert!(turing_prefers_compressed_kv(11264));
        assert!(turing_prefers_compressed_kv(16384));
        assert!(!turing_prefers_compressed_kv(22528));
    }
}
