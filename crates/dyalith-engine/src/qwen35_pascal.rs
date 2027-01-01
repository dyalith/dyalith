//! Bare-metal NVIDIA Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) hybrid **Qwen3.5**
//! inference engine (`GGUF` -> Pascal HBM2/GDDR5/GDDR5X VRAM, ZERO CUDA, ZERO external crates).
//!
//! Supported Pascal hardware (via direct Linux `/dev/nvidiactl` + `/dev/nvidia<N>` + `/dev/nvidia-uvm`):
//! - `sm_60` (GP100): Tesla P100 12GB/16GB PCIe/SXM2/DGXS, Quadro GP100.
//! - `sm_61` (GP102/GP104/GP106): GTX 1070 8GB, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, TITAN X/Xp,
//!   Tesla P40 24GB, Tesla P4 8GB, and headless mining cards P102-100 / P104-100 / P106-100 / P106-090.
//!
//! Uses `TP=1` zero-AllReduce fast-path on single cards (fitting `Qwen3.5-9B-Q4_K_M.gguf` comfortably
//! inside 8 GiB GTX 1070 VRAM with ~2 GiB headroom) and pure-Rust 32-byte-bundle Pascal SASS
//! kernels verified with 0 static violations by `dyalith-isa-sm6x`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_kv::kv_policy::{
    resolve_embd_mmap_policy, resolve_kv_cache_mode, CompressedKvLayerStore, EmbdMmapMode,
    KvCacheMode, ResolvedEmbdPlan, ResolvedKvPlan,
};
use dyalith_formats::gguf::GgufBpeTokenizer;
use dyalith_formats::mmap_embd::MmapEmbdTable;
use dyalith_formats::qwen35_loader::{
    PackedMatrix, PackedQuantKind, Qwen35ModelSource, Qwen35Source,
};
use dyalith_hal_nvrm::volta_dev::{BatchOp, GpuArchFamily, GpuArchKind, VoltaDevice};
use dyalith_isa_sm6x::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
use dyalith_isa_sm6x::kernels_sm6x::{
    emit_argmax_stage1_sm6x, emit_argmax_stage2_sm6x, emit_attention_decode_d256_gated_sm6x,
    emit_conv1d_silu_k4_sm6x, emit_deltanet_step_d128_sm6x, emit_gemv_bf16_sm6x,
    emit_gemv_iq4g32_sm6x, emit_gemv_q4g32_sm6x, emit_gemv_q5g32_sm6x, emit_gemv_q6g16_sm6x,
    emit_gemv_q8g32_sm6x, emit_kv_append_f32_sm6x, emit_qwen35_head_norm_rope_d256_sm6x,
    emit_rmsnorm_f32_sm6x, emit_rmsnorm_gated_d128_sm6x, emit_swiglu_f32_sm6x,
    emit_vec_add_f32_sm6x,
};
use dyalith_isa_sm6x::sass_sm6x::{GeneratedKernelSm6x, PascalTarget};
use dyalith_runtime::arch_dispatch::PascalAllReduceMode;

use crate::qwen35_sm120_engine::{build_partial_rope_tables, Qwen35Config};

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

struct PascalQwen35Kernels {
    rmsnorm: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    kv_append: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_iq4g32: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    gemv_bf16: UploadedKernel,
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

fn estimate_model_weight_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut sum = 0u64;
    for ent in rd.flatten() {
        let p = ent.path();
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext == "gguf" || ext == "safetensors" {
            sum = sum.saturating_add(ent.metadata().map(|m| m.len()).unwrap_or(0));
        }
    }
    sum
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
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.push(bytes)
    }
    fn push_mat(&mut self, m: &PackedMatrix) -> (PackedQuantKind, usize, usize, usize, u32, u32) {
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

/// Choose a safe default `max_seq` KV cache size based on Pascal VRAM capacity (MiB),
/// so `Qwen3.5-9B-Q4_K_M.gguf` fits comfortably inside 8 GiB GTX 1070 / P104-100 VRAM.
pub const fn default_pascal_max_seq_for_vram(fb_mib: u64) -> usize {
    if fb_mib <= 8_500 {
        2048
    } else if fb_mib <= 13_000 {
        4096
    } else {
        8192
    }
}

/// Choose a safe default `max_seq` KV cache size for Maxwell (`sm_50`/`sm_52`) VRAM (MiB):
/// - `<= 5 GiB` (GTX 750 Ti / Tesla M4): `2048`
/// - `6..=8 GiB` (GTX 980 Ti / Tesla M60 per-GPU): `4096`
/// - `12 GiB` (GTX TITAN X Maxwell / Tesla M40 12 GB): `16_384`
/// - `>= 24 GiB` (Tesla M40 24 GB / Quadro M6000 24 GB): `32_768` (scales up to 64K via `--max-context`)
pub const fn default_maxwell_max_seq_for_vram(fb_mib: u64) -> usize {
    if fb_mib <= 5_000 {
        2048
    } else if fb_mib <= 8_500 {
        4096
    } else if fb_mib <= 13_000 {
        16_384
    } else {
        32_768
    }
}

/// Architecture-aware default `max_seq` for Maxwell (`sm_50`/`sm_52`) and Pascal (`sm_60`/`sm_61`).
pub const fn default_sm6x_max_seq_for_vram(family: GpuArchFamily, fb_mib: u64) -> usize {
    if family.is_maxwell() {
        default_maxwell_max_seq_for_vram(fb_mib)
    } else {
        default_pascal_max_seq_for_vram(fb_mib)
    }
}

/// Bare-metal GPU-resident NVIDIA Maxwell (`sm_50`/`sm_52`) & Pascal (`sm_60`/`sm_61`)
/// Qwen3.5 hybrid DeltaNet + GQA inference engine.
pub struct Sm6xQwen35Engine {
    pub cfg: Qwen35Config,
    pub tokenizer: GgufBpeTokenizer,
    target: PascalTarget,
    allreduce_mode: PascalAllReduceMode,
    source: Qwen35ModelSource,
    max_seq: usize,
    kv_plan: ResolvedKvPlan,
    embd_plan: ResolvedEmbdPlan,
    embd_mmap: Option<MmapEmbdTable>,
    compressed_kv: Mutex<Vec<Option<CompressedKvLayerStore>>>,
    stg_id: usize,
    kernels: PascalQwen35Kernels,
    layers: Vec<Qwen35LayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    pub total_weight_bytes: usize,
    pub total_state_bytes: usize,
    pub load_time_s: f64,
    // Scratch activations & tables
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

impl Sm6xQwen35Engine {
    /// Load a `Qwen3.5` `.gguf` file directly onto Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`) VRAM
    /// using the default Auto-TurboQuant KV policy ([`KvCacheMode::Auto`]).
    pub fn load_gguf<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
    ) -> Result<Self, String> {
        Self::load_gguf_with_kv_mode(dev, path, max_seq, KvCacheMode::Auto)
    }

    /// Load a `Qwen3.5` `.gguf` file directly onto Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`) VRAM
    /// with an explicit [`KvCacheMode`] (`auto|fp32|k8v4|sealkv4`).
    pub fn load_gguf_with_kv_mode<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
        kv_mode: KvCacheMode,
    ) -> Result<Self, String> {
        Self::load_gguf_with_options(dev, path, max_seq, kv_mode, EmbdMmapMode::Auto)
    }

    /// Load a `Qwen3.5` `.gguf` file, multi-shard GGUF directory, or HuggingFace SafeTensors BF16 directory
    /// with explicit [`KvCacheMode`] and [`EmbdMmapMode`].
    pub fn load_gguf_with_options<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
    ) -> Result<Self, String> {
        Self::load_model_with_options(dev, path, max_seq, kv_mode, embd_mmap_mode)
    }

    /// Load a `Qwen3.5` model (`.gguf` file, multi-shard GGUF dir, or SafeTensors BF16 dir)
    /// directly onto Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`) VRAM.
    pub fn load_model_with_options<P: AsRef<Path>>(
        dev: &mut VoltaDevice,
        path: P,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
    ) -> Result<Self, String> {
        let target = match dev.family() {
            GpuArchFamily::MaxwellSm50 => PascalTarget::Sm50,
            GpuArchFamily::MaxwellSm52 => PascalTarget::Sm52,
            GpuArchFamily::PascalSm60 => PascalTarget::Sm60,
            GpuArchFamily::PascalSm61 => PascalTarget::Sm61,
            other => {
                return Err(format!(
                    "Sm6xQwen35Engine requires Maxwell sm_50/sm_52 or Pascal sm_60/sm_61 GPU, got {other:?}"
                ));
            }
        };
        let t0 = Instant::now();
        let est_weights_bytes = estimate_model_weight_bytes(path.as_ref());
        let source = Qwen35ModelSource::open(path.as_ref())?;
        let ac = &source.cfg;
        let cfg = Qwen35Config {
            num_layers: ac.num_layers,
            hidden_dim: ac.hidden_dim,
            inter_dim: ac.inter_dim,
            vocab_size: ac.vocab_size,
            n_heads: ac.n_heads,
            n_kv_heads: ac.n_kv_heads,
            head_dim: ac.head_dim,
            rope_dim: ac.rope_dim,
            rope_freq_base: ac.rope_freq_base,
            rms_norm_eps: ac.rms_norm_eps,
            full_attn_interval: ac.full_attn_interval,
            ssm_inner_size: ac.ssm_inner_size,
            ssm_state_size: ac.ssm_state_size,
            ssm_group_count: ac.ssm_group_count,
            ssm_time_step_rank: ac.ssm_time_step_rank,
            ssm_conv_kernel: ac.ssm_conv_kernel,
        };
        let tokenizer = source.tokenizer.clone();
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
        let embd_bytes = match &source.source {
            Qwen35Source::Gguf { gguf } => gguf
                .tensors
                .get("token_embd.weight")
                .map(|t| t.nbytes as u64)
                .unwrap_or(0),
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                st.tensors.get(&name).map(|t| t.nbytes as u64).unwrap_or(0)
            }
        };
        let embd_plan = resolve_embd_mmap_policy(
            embd_mmap_mode,
            total_vram,
            free_vram,
            est_weights_bytes.saturating_sub(embd_bytes),
            embd_bytes,
            kv_plan.kv_bytes_for_seq(max_seq),
        );
        let embd_mmap = if embd_plan.enabled {
            match &source.source {
                Qwen35Source::Gguf { gguf } => {
                    MmapEmbdTable::from_gguf(gguf, "token_embd.weight").ok()
                }
                Qwen35Source::SafeTensors { st, prefix } => {
                    let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                    MmapEmbdTable::from_safetensors(st, &name).ok()
                }
            }
        } else {
            None
        };
        println!("  {}", embd_plan.format_log_line());
        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;

        // 1. Audit and upload all 17 pure-Rust Pascal SASS kernels (including BF16 GEMV) into one 4 KiB-aligned code slab
        let raw_ks: [GeneratedKernelSm6x; 17] = [
            emit_rmsnorm_f32_sm6x(target),
            emit_swiglu_f32_sm6x(target),
            emit_vec_add_f32_sm6x(target),
            emit_kv_append_f32_sm6x(target),
            emit_gemv_q4g32_sm6x(target),
            emit_gemv_q5g32_sm6x(target),
            emit_gemv_q6g16_sm6x(target),
            emit_gemv_iq4g32_sm6x(target),
            emit_gemv_q8g32_sm6x(target),
            emit_gemv_bf16_sm6x(target),
            emit_conv1d_silu_k4_sm6x(target),
            emit_deltanet_step_d128_sm6x(target),
            emit_rmsnorm_gated_d128_sm6x(target),
            emit_qwen35_head_norm_rope_d256_sm6x(target),
            emit_attention_decode_d256_gated_sm6x(target),
            emit_argmax_stage1_sm6x(target),
            emit_argmax_stage2_sm6x(target),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 17];
        for (i, k) in raw_ks.iter().enumerate() {
            match target {
                PascalTarget::Sm50 => Sm50Backend
                    .audit_kernel(k)
                    .map_err(|vs| format!("sm_50 audit failed for {}: {vs:?}", k.name))?,
                PascalTarget::Sm52 => Sm52Backend
                    .audit_kernel(k)
                    .map_err(|vs| format!("sm_52 audit failed for {}: {vs:?}", k.name))?,
                PascalTarget::Sm60 => Sm60Backend
                    .audit_kernel(k)
                    .map_err(|vs| format!("sm_60 audit failed for {}: {vs:?}", k.name))?,
                PascalTarget::Sm61 => Sm61Backend
                    .audit_kernel(k)
                    .map_err(|vs| format!("sm_61 audit failed for {}: {vs:?}", k.name))?,
            };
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
        let kernels = PascalQwen35Kernels {
            rmsnorm: mk_k(0),
            swiglu: mk_k(1),
            vec_add: mk_k(2),
            kv_append: mk_k(3),
            gemv_q4g32: mk_k(4),
            gemv_q5g32: mk_k(5),
            gemv_q6g16: mk_k(6),
            gemv_iq4g32: mk_k(7),
            gemv_q8g32: mk_k(8),
            gemv_bf16: mk_k(9),
            conv1d_silu: mk_k(10),
            deltanet_step: mk_k(11),
            rmsnorm_gated: mk_k(12),
            head_norm_rope_d256: mk_k(13),
            attn_d256_gated: mk_k(14),
            argmax_s1: mk_k(15),
            argmax_s2: mk_k(16),
        };

        // 2. Allocate scratch activation + RoPE table VRAM slab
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

        // 3. Allocate one zeroed VRAM slab for ALL DeltaNet states + ALL Full GQA KV caches
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes;
            off
        };
        let mut layer_state_offs: Vec<(usize, usize)> = Vec::with_capacity(cfg.num_layers);
        let conv_channels = cfg.ssm_inner_size + 2 * cfg.ssm_group_count * cfg.ssm_state_size;
        let conv_state_bytes = (cfg.ssm_conv_kernel - 1) * conv_channels * 4;
        let ssm_state_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let kv_one_bytes = if use_compressed_kv {
            // Host-backed SealKv4/K8v4 eliminates the growing FP32 KV allocation from VRAM!
            256
        } else {
            max_seq * cfg.n_kv_heads * cfg.head_dim * 4
        };
        let mut compressed_kv_layers: Vec<Option<CompressedKvLayerStore>> =
            Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn(l) {
                let k_off = st_slot(kv_one_bytes);
                let v_off = st_slot(kv_one_bytes);
                layer_state_offs.push((k_off, v_off));
                if use_compressed_kv {
                    compressed_kv_layers.push(Some(CompressedKvLayerStore::new(
                        kv_plan.effective_mode,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    )?));
                } else {
                    compressed_kv_layers.push(None);
                }
            } else {
                let c_off = st_slot(conv_state_bytes);
                let s_off = st_slot(ssm_state_bytes);
                layer_state_offs.push((c_off, s_off));
                compressed_kv_layers.push(None);
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_vram = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_state_base, state_slab_bytes)?;

        // 4. Parallel CPU repacking of all layers using std::thread::scope (GGUF + SafeTensors BF16)
        type MatOff = (PackedQuantKind, usize, usize, usize, u32, u32);
        enum PackedLayer {
            Delta {
                slab: Vec<u8>,
                attn_norm: usize,
                w_qkv: MatOff,
                w_gate: MatOff,
                w_alpha: MatOff,
                w_beta: MatOff,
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
                w_q: MatOff,
                w_k: MatOff,
                w_v: MatOff,
                attn_q_norm: usize,
                attn_k_norm: usize,
                w_o: MatOff,
                post_attn_norm: usize,
                w_ffn_gate: MatOff,
                w_ffn_up: MatOff,
                w_ffn_down: MatOff,
            },
        }

        let q_rows_total = cfg.n_heads * cfg.head_dim * 2;
        let kv_rows_total = cfg.n_kv_heads * cfg.head_dim;
        let wo_cols_total = cfg.n_heads * cfg.head_dim;
        let v_head_rows = source.deltanet_v_head_indices(0, 1);
        let qkv_rows = source.deltanet_qkv_row_indices(0, 1);
        let v_elem_rows = source.deltanet_v_elem_indices(0, 1);
        let ssm_out_cols = source.deltanet_ssm_out_col_ranges(0, 1);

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
                let src_ref = &source;
                let cfg_ref = &cfg;
                let qkv_rows_ref = &qkv_rows;
                let v_elem_ref = &v_elem_rows;
                let v_head_ref = &v_head_rows;
                let ssm_out_ref = &ssm_out_cols;
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(end - start);
                    for l in start..end {
                        let gp = |suffix: &str| format!("blk.{l}.{suffix}");
                        let sp = |suffix: &str| format!("layers.{l}.{suffix}");
                        let res = if cfg_ref.is_full_attn(l) {
                            (|| -> Result<PackedLayer, String> {
                                let mut sb = SlabBuilder::new();
                                let attn_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("attn_norm.weight"),
                                    &sp("input_layernorm.weight"),
                                    false,
                                )?);
                                let w_q = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("attn_q.weight"),
                                    None,
                                    &sp("self_attn.q_proj.weight"),
                                    0,
                                    q_rows_total,
                                    true,
                                )?);
                                let w_k = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("attn_k.weight"),
                                    None,
                                    &sp("self_attn.k_proj.weight"),
                                    0,
                                    kv_rows_total,
                                    true,
                                )?);
                                let w_v = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("attn_v.weight"),
                                    None,
                                    &sp("self_attn.v_proj.weight"),
                                    0,
                                    kv_rows_total,
                                    true,
                                )?);
                                let attn_q_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("attn_q_norm.weight"),
                                    &sp("self_attn.q_norm.weight"),
                                    false,
                                )?);
                                let attn_k_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("attn_k_norm.weight"),
                                    &sp("self_attn.k_norm.weight"),
                                    false,
                                )?);
                                let w_o = sb.push_mat(&src_ref.pack_matrix_cols(
                                    &gp("attn_output.weight"),
                                    &sp("self_attn.o_proj.weight"),
                                    0,
                                    wo_cols_total,
                                    true,
                                )?);
                                let post_attn_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("post_attention_norm.weight"),
                                    &sp("post_attention_layernorm.weight"),
                                    false,
                                )?);
                                let w_ffn_gate = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("ffn_gate.weight"),
                                    None,
                                    &sp("mlp.gate_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                let w_ffn_up = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("ffn_up.weight"),
                                    None,
                                    &sp("mlp.up_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                let w_ffn_down = sb.push_mat(&src_ref.pack_matrix_cols(
                                    &gp("ffn_down.weight"),
                                    &sp("mlp.down_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                Ok(PackedLayer::FullGqa {
                                    slab: sb.finish(),
                                    attn_norm,
                                    w_q,
                                    w_k,
                                    w_v,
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
                                let attn_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("attn_norm.weight"),
                                    &sp("input_layernorm.weight"),
                                    false,
                                )?);
                                let w_qkv = sb.push_mat(&src_ref.pack_matrix_rows_gathered(
                                    &gp("attn_qkv.weight"),
                                    &sp("linear_attn.in_proj_qkv.weight"),
                                    qkv_rows_ref,
                                    true,
                                )?);
                                let w_gate = sb.push_mat(&src_ref.pack_matrix_rows_gathered(
                                    &gp("attn_gate.weight"),
                                    &sp("linear_attn.in_proj_z.weight"),
                                    v_elem_ref,
                                    true,
                                )?);
                                let w_alpha = sb.push_mat(&src_ref.pack_matrix_rows_gathered(
                                    &gp("ssm_alpha.weight"),
                                    &sp("linear_attn.in_proj_a.weight"),
                                    v_head_ref,
                                    true,
                                )?);
                                let w_beta = sb.push_mat(&src_ref.pack_matrix_rows_gathered(
                                    &gp("ssm_beta.weight"),
                                    &sp("linear_attn.in_proj_b.weight"),
                                    v_head_ref,
                                    true,
                                )?);
                                let ssm_conv1d_w = sb.push_f32(&src_ref.read_deltanet_conv1d_shard(l, 0, 1)?);
                                let ssm_dt_bias = sb.push_f32(&src_ref.read_deltanet_dt_bias_shard(l, 0, 1)?);
                                let ssm_a = sb.push_f32(&src_ref.read_deltanet_ssm_a_shard(l, 0, 1)?);
                                let ssm_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("ssm_norm.weight"),
                                    &sp("linear_attn.norm.weight"),
                                    true,
                                )?);
                                let w_ssm_out = sb.push_mat(&src_ref.pack_matrix_col_ranges(
                                    &gp("ssm_out.weight"),
                                    &sp("linear_attn.out_proj.weight"),
                                    ssm_out_ref,
                                    true,
                                )?);
                                let post_attn_norm = sb.push_f32(&src_ref.read_norm_f32(
                                    &gp("post_attention_norm.weight"),
                                    &sp("post_attention_layernorm.weight"),
                                    false,
                                )?);
                                let w_ffn_gate = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("ffn_gate.weight"),
                                    None,
                                    &sp("mlp.gate_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                let w_ffn_up = sb.push_mat(&src_ref.pack_matrix_rows(
                                    &gp("ffn_up.weight"),
                                    None,
                                    &sp("mlp.up_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                let w_ffn_down = sb.push_mat(&src_ref.pack_matrix_cols(
                                    &gp("ffn_down.weight"),
                                    &sp("mlp.down_proj.weight"),
                                    0,
                                    cfg_ref.inter_dim,
                                    true,
                                )?);
                                Ok(PackedLayer::Delta {
                                    slab: sb.finish(),
                                    attn_norm,
                                    w_qkv,
                                    w_gate,
                                    w_alpha,
                                    w_beta,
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
            let (st0, st1) = layer_state_offs[l];
            match pl {
                PackedLayer::Delta {
                    slab,
                    attn_norm,
                    w_qkv,
                    w_gate,
                    w_alpha,
                    w_beta,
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
                PackedLayer::FullGqa {
                    slab,
                    attn_norm,
                    w_q,
                    w_k,
                    w_v,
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
                }
            }
        }

        // 5. Pack & upload output_norm + output.weight / tied embed_tokens.weight (parallel across vocab rows)
        let out_norm_vals = source.read_norm_f32("output_norm.weight", "norm.weight", false)?;
        let out_mat = source.pack_lm_head_shard(0, cfg.vocab_size, true, n_threads)?;

        let mut head_sb = SlabBuilder::new();
        let on_off = head_sb.push_f32(&out_norm_vals);
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(dev, stg_id, head_base, &head_slab)?;
        total_weight_bytes += head_slab.len();
        let va_output_norm = head_base + on_off as u64;
        let w_output = to_mat(head_base, ow_t);

        let load_time_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            cfg,
            tokenizer,
            target,
            allreduce_mode: PascalAllReduceMode::ZeroAllReduceTp1,
            source,
            max_seq,
            kv_plan,
            embd_plan,
            embd_mmap,
            compressed_kv: Mutex::new(compressed_kv_layers),
            stg_id,
            kernels,
            layers,
            va_output_norm,
            w_output,
            total_weight_bytes,
            total_state_bytes: state_slab_bytes,
            load_time_s,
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
    pub fn target(&self) -> PascalTarget {
        self.target
    }

    #[inline]
    pub fn allreduce_mode(&self) -> PascalAllReduceMode {
        self.allreduce_mode
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn is_eos(&self, token_id: u32) -> bool {
        token_id == self.tokenizer.eos_id || self.source.cfg.eos_token_ids.contains(&token_id)
    }

    #[inline]
    pub fn kv_plan(&self) -> &ResolvedKvPlan {
        &self.kv_plan
    }

    pub fn compressed_kv_bytes(&self) -> usize {
        let guard = self.compressed_kv.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter_map(|opt| opt.as_ref().map(|s| s.byte_len()))
            .sum()
    }

    /// Reset all DeltaNet recurrent states and GQA KV caches (VRAM and host-backed compressed KV).
    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        {
            let mut guard = self.compressed_kv.lock().unwrap_or_else(|e| e.into_inner());
            for opt in guard.iter_mut() {
                if let Some(store) = opt.as_mut() {
                    store.clear();
                }
            }
        }
        zero_vram_chunked(dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    pub fn embd_plan(&self) -> &ResolvedEmbdPlan {
        &self.embd_plan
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
            self.source.read_token_embedding(token_id, &mut emb)?;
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
            if m.kind == PackedQuantKind::Q6G16Bf16 {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&m.aux2_va.to_le_bytes());
                p[24..32].copy_from_slice(&p_x.to_le_bytes());
                p[32..40].copy_from_slice(&p_y.to_le_bytes());
                p[40..44].copy_from_slice(&m.n_rows.to_le_bytes());
                p[44..48].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push((self.kernels.gemv_q6g16, ((m.n_rows + 7) / 8, 1, 1), p, 48, wait));
            } else if m.kind == PackedQuantKind::Bf16 {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&p_x.to_le_bytes());
                p[16..24].copy_from_slice(&p_y.to_le_bytes());
                p[24..28].copy_from_slice(&m.n_rows.to_le_bytes());
                p[28..32].copy_from_slice(&m.k_dim.to_le_bytes());
                plan.push((self.kernels.gemv_bf16, ((m.n_rows + 7) / 8, 1, 1), p, 32, wait));
            } else {
                p[0..8].copy_from_slice(&m.qs_va.to_le_bytes());
                p[8..16].copy_from_slice(&m.aux_va.to_le_bytes());
                p[16..24].copy_from_slice(&p_x.to_le_bytes());
                p[24..32].copy_from_slice(&p_y.to_le_bytes());
                p[32..36].copy_from_slice(&m.n_rows.to_le_bytes());
                p[36..40].copy_from_slice(&m.k_dim.to_le_bytes());
                let k = match m.kind {
                    PackedQuantKind::Q4G32Bf16 => self.kernels.gemv_q4g32,
                    PackedQuantKind::Q5G32Bf16 => self.kernels.gemv_q5g32,
                    PackedQuantKind::Iq4G32F32 => self.kernels.gemv_iq4g32,
                    PackedQuantKind::Q8G32F32 => self.kernels.gemv_q8g32,
                    other => panic!("unsupported PackedQuantKind {other:?} in qwen35_pascal"),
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
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state.to_le_bytes());
                        p[16..24].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[32..36].copy_from_slice(&conv_channels.to_le_bytes());
                        plan.push((
                            self.kernels.conv1d_silu,
                            ((conv_channels + 255) / 256, 1, 1),
                            p,
                            36,
                            true,
                        ));
                    }
                    {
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
                        plan.push((
                            self.kernels.deltanet_step,
                            ((hv * 128 + 7) / 8, 1, 1),
                            p,
                            68,
                            true,
                        ));
                    }
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated, (hv, 1, 1), p, 36, true));
                    }
                    push_gemv(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, true);
                    push_vec_add(&mut plan, self.va_x, self.va_attn_out, self.va_x, h, true);
                    push_ffn(&mut plan, dn.post_attn_norm, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down);
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    push_rmsnorm(&mut plan, self.va_x, gqa.attn_norm, self.va_x_norm, li > 0);
                    push_gemv(&mut plan, gqa.w_q, self.va_x_norm, self.va_qkv, true);
                    push_gemv(&mut plan, gqa.w_k, self.va_x_norm, self.va_k_tmp, false);
                    push_gemv(&mut plan, gqa.w_v, self.va_x_norm, self.va_v_tmp, false);
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_q_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                        p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[40..44].copy_from_slice(&512u32.to_le_bytes());
                        p[44..48].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_d256, (nh, 1, 1), p, 48, true));
                    }
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                        p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_k_normed.to_le_bytes());
                        p[40..44].copy_from_slice(&256u32.to_le_bytes());
                        p[44..48].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_d256, (nkv, 1, 1), p, 48, false));
                    }
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_k_normed.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                        p[16..24].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&gqa.v_cache.to_le_bytes());
                        p[32..36].copy_from_slice(&pos.to_le_bytes());
                        p[36..40].copy_from_slice(&kv_dim.to_le_bytes());
                        plan.push((self.kernels.kv_append, ((kv_dim + 255) / 256, 1, 1), p, 40, true));
                    }
                    {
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
                    }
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
                {
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
                    plan.push((self.kernels.argmax_s1, (256, 1, 1), p, 28, true));
                }
                {
                    let mut p = [0u8; 72];
                    p[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                    p[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                    p[16..24].copy_from_slice(&self.va_out_token.to_le_bytes());
                    plan.push((self.kernels.argmax_s2, (1, 1, 1), p, 24, true));
                }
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

    fn run_compressed_gqa_step(
        &self,
        dev: &mut VoltaDevice,
        layer_idx: usize,
        pos: u32,
    ) -> Result<(), String> {
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let gqa_ratio = nh / nkv;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        let read_f32 = |dev: &mut VoltaDevice, va: u64, n: usize| -> Result<Vec<f32>, String> {
            let mut raw = vec![0u8; n * 4];
            download_chunked(dev, self.stg_id, va, &mut raw)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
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

    fn execute_token_steps(
        &self,
        dev: &mut VoltaDevice,
        pos: u32,
        compute_logits: bool,
        run_argmax: bool,
        use_fast_batch: bool,
    ) -> Result<u64, String> {
        if self.kv_plan.effective_mode == KvCacheMode::Fp32 {
            let plan = self.build_token_plan(pos, compute_logits, run_argmax);
            return self.execute_plan(dev, &plan, use_fast_batch);
        }
        // Compressed KV path: run GPU segments around each FullGqa layer and execute attention
        // over host-backed SealKv4/K8v4 without allocating FP32 KV cache in VRAM.
        let plan = self.build_token_plan(pos, compute_logits, run_argmax);
        let mut gqa_indices: Vec<usize> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l, Qwen35LayerGpu::FullGqa(_)).then_some(i))
            .collect();
        gqa_indices.reverse();
        let mut gpu_ns = 0u64;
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
                    gpu_ns += self.execute_plan(dev, &seg, use_fast_batch)?;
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
            gpu_ns += self.execute_plan(dev, &seg, use_fast_batch)?;
        }
        Ok(gpu_ns)
    }

    /// Execute one full Qwen3.5 token step on Pascal (`sm_60` or `sm_61`) using GPU argmax.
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
        let gpu_ns = self.execute_token_steps(dev, pos, compute_logits, true, use_fast_batch)?;
        if !compute_logits {
            return Ok((0, gpu_ns));
        }
        let stg_va = dev.buf(self.stg_id).gpu_va;
        dev.dma_copy(stg_va, self.va_out_token, 8)?;
        let next_tok = u32::from_le_bytes(dev.buf(self.stg_id).as_slice()[0..4].try_into().unwrap());
        Ok((next_tok, gpu_ns))
    }

    /// Execute one token step and download full FP32 vocabulary logits (for non-greedy sampling).
    pub fn step_token_logits(
        &self,
        dev: &mut VoltaDevice,
        token_id: u32,
        pos: u32,
    ) -> Result<Vec<f32>, String> {
        if (pos as usize) >= self.max_seq {
            return Err(format!("pos={pos} exceeds max_seq={}", self.max_seq));
        }
        self.upload_token_embedding(dev, token_id)?;
        let _ = self.execute_token_steps(dev, pos, true, false, true)?;
        let mut raw = vec![0u8; self.cfg.vocab_size * 4];
        download_chunked(dev, self.stg_id, self.va_logits, &mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(logits)
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_token_plan(0, true, true).len()
    }
}

/// Uploaded Pascal SASS kernel descriptor for adapter integration with multi-GPU `Qwen35Engine`.
#[derive(Clone, Copy)]
pub struct Sm6xKernelSlot {
    pub va: u64,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u16,
}

/// Audit and upload all 17 Pascal (`sm_60` or `sm_61`) Qwen3.5 kernels into a single VRAM slab
/// in the exact slot order expected by `qwen35_engine.rs`:
/// `[rmsnorm, swiglu, vec_add, kv_append, q4g32, q5g32, q6g16, iq4g32, q8g32, bf16, conv1d, deltanet, rmsnorm_gated, head_norm_rope, attn_d256, argmax_s1, argmax_s2]`.
pub fn upload_qwen35_kernel_slots_sm6x(
    dev: &mut VoltaDevice,
    stg_id: usize,
    arch: GpuArchKind,
) -> Result<[Sm6xKernelSlot; 17], String> {
    let target = match arch {
        GpuArchKind::PascalSm60 => PascalTarget::Sm60,
        GpuArchKind::PascalSm61 => PascalTarget::Sm61,
        other => return Err(format!("upload_qwen35_kernel_slots_sm6x called with non-Pascal {other:?}")),
    };
    let raw: [GeneratedKernelSm6x; 17] = [
        emit_rmsnorm_f32_sm6x(target),
        emit_swiglu_f32_sm6x(target),
        emit_vec_add_f32_sm6x(target),
        emit_kv_append_f32_sm6x(target),
        emit_gemv_q4g32_sm6x(target),
        emit_gemv_q5g32_sm6x(target),
        emit_gemv_q6g16_sm6x(target),
        emit_gemv_iq4g32_sm6x(target),
        emit_gemv_q8g32_sm6x(target),
        emit_gemv_bf16_sm6x(target),
        emit_conv1d_silu_k4_sm6x(target),
        emit_deltanet_step_d128_sm6x(target),
        emit_rmsnorm_gated_d128_sm6x(target),
        emit_qwen35_head_norm_rope_d256_sm6x(target),
        emit_attention_decode_d256_gated_sm6x(target),
        emit_argmax_stage1_sm6x(target),
        emit_argmax_stage2_sm6x(target),
    ];
    let mut code_slab = Vec::new();
    let mut offs = [0usize; 17];
    for (i, k) in raw.iter().enumerate() {
        match target {
            PascalTarget::Sm50 => Sm50Backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_50 audit failed for {}: {vs:?}", k.name))?,
            PascalTarget::Sm52 => Sm52Backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_52 audit failed for {}: {vs:?}", k.name))?,
            PascalTarget::Sm60 => Sm60Backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_60 audit failed for {}: {vs:?}", k.name))?,
            PascalTarget::Sm61 => Sm61Backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_61 audit failed for {}: {vs:?}", k.name))?,
        };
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
    let mut slots = [Sm6xKernelSlot { va: 0, regs: 0, barriers: 0, smem_bytes: 0, block_x: 0 }; 17];
    for i in 0..17 {
        slots[i] = Sm6xKernelSlot {
            va: code_va + offs[i] as u64,
            regs: raw[i].regs,
            barriers: raw[i].barriers,
            smem_bytes: raw[i].smem_bytes,
            block_x: raw[i].block_x,
        };
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_maxwell_max_seq_scales_for_980ti_and_tesla_m40() {
        assert_eq!(default_maxwell_max_seq_for_vram(4096), 2048); // Tesla M4 / GTX 750 Ti
        assert_eq!(default_maxwell_max_seq_for_vram(6144), 4096); // GTX 980 Ti 6GB
        assert_eq!(default_maxwell_max_seq_for_vram(8192), 4096); // Tesla M60 per-GPU 8GB
        assert_eq!(default_maxwell_max_seq_for_vram(12288), 16_384); // GTX TITAN X Maxwell / M40 12GB
        assert_eq!(default_maxwell_max_seq_for_vram(24576), 32_768); // Tesla M40 24GB / Quadro M6000 24GB
        assert_eq!(
            default_sm6x_max_seq_for_vram(GpuArchFamily::MaxwellSm52, 24576),
            32_768
        );
        assert_eq!(
            default_sm6x_max_seq_for_vram(GpuArchFamily::PascalSm61, 24576),
            8192
        );
    }

    #[test]
    fn default_pascal_max_seq_fits_8gb_gtx1070_and_scales_to_p40_p100() {
        assert_eq!(default_pascal_max_seq_for_vram(6144), 2048); // P106-100 6GB
        assert_eq!(default_pascal_max_seq_for_vram(8192), 2048); // GTX 1070 / P104-100 / P4 8GB
        assert_eq!(default_pascal_max_seq_for_vram(11264), 4096); // GTX 1080 Ti 11GB
        assert_eq!(default_pascal_max_seq_for_vram(12288), 4096); // P100 12GB / TITAN Xp 12GB
        assert_eq!(default_pascal_max_seq_for_vram(16384), 8192); // Tesla P100 16GB
        assert_eq!(default_pascal_max_seq_for_vram(24576), 8192); // Tesla P40 24GB
    }
}
