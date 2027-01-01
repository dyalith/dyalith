//! Bare-metal Blackwell (`sm_120a`) hybrid **Qwen3.5** inference engine (`Q4_K_M` GGUF -> RTX 50-series VRAM).
//!
//! Executes the full 32-layer `qwen35` architecture (24 Gated DeltaNet recurrent layers +
//! 8 Full Gated GQA layers with QK-Norm and partial NeoX RoPE + 248K vocab LM head + GPU argmax)
//! **100% GPU-resident** using pure-Rust `sm_120a` SASS kernels dispatched in a **single GPFIFO
//! pushbuffer + single MMIO `BAR0` doorbell per token**, with zero CUDA libraries and zero external crates.

use std::path::Path;
use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_formats::gguf::{
    dequant_ggml_row, pack_gguf_matrix_to_q8g32_f32, pack_q4_k_to_q4g32_bf16,
    pack_q5_k_to_q5g32_bf16, pack_q6_k_to_q6g16_bf16, GgmlType, GgufBpeTokenizer, GgufSet,
};
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm120::ops_sm120::{
    emit_kv_append_f32_sm120, emit_rmsnorm_f32_sm120, emit_swiglu_f32_sm120,
    emit_vec_add_f32_sm120,
};
use dyalith_isa_sm120::qwen35_sm120::{
    emit_argmax_f32_stage1_sm120, emit_argmax_f32_stage2_sm120,
    emit_attention_decode_d256_gated_f32_sm120, emit_conv1d_silu_k4_f32_sm120,
    emit_deltanet_step_d128_f32_sm120, emit_gemv_q4g32_bf16_f32_sm120,
    emit_gemv_q5g32_bf16_f32_sm120, emit_gemv_q6g16_bf16_f32_sm120, emit_gemv_q8g32_f32_sm120,
    emit_qwen35_head_norm_rope_d256_sm120, emit_rmsnorm_gated_d128_f32_sm120,
};
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;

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
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    kv_append: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_q8g32: UploadedKernel,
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
        let cfg = Self {
            num_layers: gguf.meta_u32("qwen35.block_count").ok_or("missing qwen35.block_count")? as usize,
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

/// Bare-metal GPU-resident Blackwell (`sm_120a`) Qwen3.5 hybrid DeltaNet + GQA inference engine.
pub struct Sm120Qwen35Engine {
    pub cfg: Qwen35Config,
    pub tokenizer: GgufBpeTokenizer,
    gguf: GgufSet,
    max_seq: usize,
    stg_id: usize,
    kernels: Qwen35Kernels,
    layers: Vec<Qwen35LayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    pub total_weight_bytes: usize,
    pub total_state_bytes: usize,
    pub load_time_s: f64,
    // Scratch activations & tables
    va_x: u64,
    va_x_norm: u64,
    va_qkv: u64,        // 8192 f32 (shared by DeltaNet qkv_in and GQA q_full)
    va_conv_out: u64,   // 8192 f32
    va_z: u64,          // 4096 f32 (DeltaNet gate z)
    va_alpha: u64,      // 32 f32
    va_beta: u64,       // 32 f32
    va_attn_out: u64,   // 4096 f32 (DeltaNet o / GQA attn_out / GQA q_normed)
    va_o_gated: u64,    // 4096 f32 (DeltaNet gated norm output / proj output)
    va_k_tmp: u64,      // 1024 f32 (GQA K raw)
    va_v_tmp: u64,      // 1024 f32 (GQA V raw)
    va_k_normed: u64,   // 1024 f32 (GQA K normed+roped)
    va_ffn_gate: u64,   // 12288 f32
    va_ffn_up: u64,     // 12288 f32
    va_ffn_act: u64,    // 12288 f32
    va_logits: u64,     // vocab_size f32
    va_argmax_val: u64, // 256 f32
    va_argmax_idx: u64, // 256 u32
    va_out_token: u64,  // 1 u32
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    // State slab base + size (for fast zero reset between prompts)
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

        // 1. Audit and upload all 15 pure-Rust sm_120a kernels into one code slab
        let backend = Sm120Backend;
        let raw_ks: [GeneratedKernelSm120; 15] = [
            emit_rmsnorm_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_vec_add_f32_sm120(),
            emit_kv_append_f32_sm120(),
            emit_gemv_q4g32_bf16_f32_sm120(),
            emit_gemv_q5g32_bf16_f32_sm120(),
            emit_gemv_q6g16_bf16_f32_sm120(),
            emit_gemv_q8g32_f32_sm120(),
            emit_conv1d_silu_k4_f32_sm120(),
            emit_deltanet_step_d128_f32_sm120(),
            emit_rmsnorm_gated_d128_f32_sm120(),
            emit_qwen35_head_norm_rope_d256_sm120(),
            emit_attention_decode_d256_gated_f32_sm120(),
            emit_argmax_f32_stage1_sm120(),
            emit_argmax_f32_stage2_sm120(),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 15];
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
            swiglu: mk_k(1),
            vec_add: mk_k(2),
            kv_append: mk_k(3),
            gemv_q4g32: mk_k(4),
            gemv_q5g32: mk_k(5),
            gemv_q6g16: mk_k(6),
            gemv_q8g32: mk_k(7),
            conv1d_silu: mk_k(8),
            deltanet_step: mk_k(9),
            rmsnorm_gated: mk_k(10),
            head_norm_rope_d256: mk_k(11),
            attn_d256_gated: mk_k(12),
            argmax_s1: mk_k(13),
            argmax_s2: mk_k(14),
        };

        // 2. Allocate scratch activation + RoPE table VRAM slab
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes;
            off
        };
        let o_x = slot(cfg.hidden_dim * 4);
        let o_xn = slot(cfg.hidden_dim * 4);
        let o_qkv = slot(8192 * 4);
        let o_conv = slot(8192 * 4);
        let o_z = slot(cfg.ssm_inner_size * 4);
        let o_alpha = slot(cfg.ssm_time_step_rank * 4);
        let o_beta = slot(cfg.ssm_time_step_rank * 4);
        let o_attn = slot((cfg.n_heads * cfg.head_dim).max(cfg.ssm_inner_size) * 4);
        let o_og = slot(cfg.hidden_dim * 4);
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
        let kv_one_bytes = max_seq * cfg.n_kv_heads * cfg.head_dim * 4;
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn(l) {
                let k_off = st_slot(kv_one_bytes);
                let v_off = st_slot(kv_one_bytes);
                layer_state_offs.push((k_off, v_off));
            } else {
                let c_off = st_slot(conv_state_bytes);
                let s_off = st_slot(ssm_state_bytes);
                layer_state_offs.push((c_off, s_off));
            }
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_vram = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_vram).gpu_va;
        zero_vram_chunked(dev, stg_id, va_state_base, state_slab_bytes)?;

        // 4. Parallel CPU repacking of all 32 layers + output.weight using std::thread::scope!
        type MatOff = (QuantKind, usize, usize, usize, u32, u32);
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
                                let w_q = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_q.weight"))?);
                                let w_k = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_k.weight"))?);
                                let w_v = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_v.weight"))?);
                                let attn_q_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_q_norm.weight"))?);
                                let attn_k_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_k_norm.weight"))?);
                                let w_o = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_output.weight"))?);
                                let post_attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("post_attention_norm.weight"))?);
                                let w_ffn_gate = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_gate.weight"))?);
                                let w_ffn_up = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_up.weight"))?);
                                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_down.weight"))?);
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
                                let attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("attn_norm.weight"))?);
                                let w_qkv = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_qkv.weight"))?);
                                let w_gate = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("attn_gate.weight"))?);
                                let w_alpha = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ssm_alpha.weight"))?);
                                let w_beta = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ssm_beta.weight"))?);
                                let ssm_conv1d_w = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_conv1d.weight"))?);
                                let ssm_dt_bias = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_dt.bias"))?);
                                let ssm_a = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_a"))?);
                                let ssm_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("ssm_norm.weight"))?);
                                let w_ssm_out = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ssm_out.weight"))?);
                                let post_attn_norm = sb.push(&read_f32_tensor_bytes(gguf_ref, &p("post_attention_norm.weight"))?);
                                let w_ffn_gate = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_gate.weight"))?);
                                let w_ffn_up = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_up.weight"))?);
                                let w_ffn_down = sb.push_mat(&pack_tensor_from_gguf(gguf_ref, &p("ffn_down.weight"))?);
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

        // 5. Pack & upload output_norm + output.weight (`248,320 x 4096`) in parallel across rows!
        let out_norm_bytes = read_f32_tensor_bytes(&gguf, "output_norm.weight")?;
        let out_mat_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (out_info, out_raw) = gguf.bytes(out_mat_name)?;
        let out_k = out_info.dims[0] as usize;
        let out_n = out_info.dims[1] as usize;
        let out_row_in_bytes = out_info
            .ggml_type
            .tensor_nbytes(out_k)
            .ok_or("unsupported output.weight type")?;
        let out_mat = if out_info.ggml_type == GgmlType::Q4K && out_k % 256 == 0 {
            let chunk_rows = (out_n + n_threads - 1) / n_threads;
            let parts: Vec<(Vec<u8>, Vec<u32>)> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..n_threads {
                    let r0 = t * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(out_n);
                    if r0 >= r1 {
                        continue;
                    }
                    let slice = &out_raw[r0 * out_row_in_bytes..r1 * out_row_in_bytes];
                    hs.push(s.spawn(move || pack_q4_k_to_q4g32_bf16(slice, r1 - r0, out_k)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut qs = Vec::with_capacity(out_n * (out_k / 2));
            let mut aux = Vec::with_capacity(out_n * (out_k / 32) * 4);
            for (pq, pdm) in parts {
                qs.extend_from_slice(&pq);
                for v in pdm {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
            }
            PackedMatrix { kind: QuantKind::Q4G32Bf16, qs, aux, aux2: Vec::new(), n_rows: out_n as u32, k_dim: out_k as u32 }
        } else if out_info.ggml_type == GgmlType::Q6K && out_k % 256 == 0 {
            let chunk_rows = (out_n + n_threads - 1) / n_threads;
            let parts: Vec<(Vec<u8>, Vec<u64>, Vec<u32>)> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..n_threads {
                    let r0 = t * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(out_n);
                    if r0 >= r1 {
                        continue;
                    }
                    let slice = &out_raw[r0 * out_row_in_bytes..r1 * out_row_in_bytes];
                    hs.push(s.spawn(move || pack_q6_k_to_q6g16_bf16(slice, r1 - r0, out_k)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut qs = Vec::with_capacity(out_n * (out_k / 2));
            let mut aux = Vec::with_capacity(out_n * (out_k / 32) * 8);
            let mut aux2 = Vec::with_capacity(out_n * (out_k / 32) * 4);
            for (pq, pqh, psc) in parts {
                qs.extend_from_slice(&pq);
                for v in pqh {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
                for v in psc {
                    aux2.extend_from_slice(&v.to_le_bytes());
                }
            }
            PackedMatrix { kind: QuantKind::Q6G16Bf16, qs, aux, aux2, n_rows: out_n as u32, k_dim: out_k as u32 }
        } else if out_info.ggml_type == GgmlType::Q5K && out_k % 256 == 0 {
            let chunk_rows = (out_n + n_threads - 1) / n_threads;
            let parts: Vec<(Vec<u8>, Vec<u64>)> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..n_threads {
                    let r0 = t * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(out_n);
                    if r0 >= r1 {
                        continue;
                    }
                    let slice = &out_raw[r0 * out_row_in_bytes..r1 * out_row_in_bytes];
                    hs.push(s.spawn(move || pack_q5_k_to_q5g32_bf16(slice, r1 - r0, out_k)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut qs = Vec::with_capacity(out_n * (out_k / 2));
            let mut aux = Vec::with_capacity(out_n * (out_k / 32) * 8);
            for (pq, pa) in parts {
                qs.extend_from_slice(&pq);
                for v in pa {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
            }
            PackedMatrix { kind: QuantKind::Q5G32Bf16, qs, aux, aux2: Vec::new(), n_rows: out_n as u32, k_dim: out_k as u32 }
        } else {
            let ty = out_info.ggml_type;
            let chunk_rows = (out_n + n_threads - 1) / n_threads;
            let parts: Vec<Result<(Vec<u8>, Vec<f32>), String>> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..n_threads {
                    let r0 = t * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(out_n);
                    if r0 >= r1 {
                        continue;
                    }
                    let slice = &out_raw[r0 * out_row_in_bytes..r1 * out_row_in_bytes];
                    hs.push(s.spawn(move || pack_gguf_matrix_to_q8g32_f32(ty, slice, r1 - r0, out_k)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut qs = Vec::with_capacity(out_n * out_k);
            let mut aux = Vec::with_capacity(out_n * (out_k / 32) * 4);
            for pr in parts {
                let (pq, ps) = pr?;
                qs.extend_from_slice(&pq);
                for v in ps {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
            }
            PackedMatrix { kind: QuantKind::Q8G32F32, qs, aux, aux2: Vec::new(), n_rows: out_n as u32, k_dim: out_k as u32 }
        };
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

        let load_time_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            cfg,
            tokenizer,
            gguf,
            max_seq,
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

    /// Reset all DeltaNet recurrent states & GQA KV caches to zero for a fresh sequence.
    pub fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        zero_vram_chunked(dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    fn upload_token_embedding(&self, dev: &mut VoltaDevice, token_id: u32) -> Result<(), String> {
        let (info, raw) = self.gguf.bytes("token_embd.weight")?;
        let h = self.cfg.hidden_dim;
        let row_bytes = info.ggml_type.tensor_nbytes(h).ok_or("unsupported token_embd type")?;
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("token_id {tid} >= vocab_size {}", self.cfg.vocab_size));
        }
        let mut emb = vec![0.0f32; h];
        dequant_ggml_row(info.ggml_type, &raw[tid * row_bytes..(tid + 1) * row_bytes], &mut emb)?;
        let stg_va = dev.buf(self.stg_id).gpu_va;
        let bytes = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, h * 4) };
        dev.buf_mut(self.stg_id).as_mut_slice()[..h * 4].copy_from_slice(bytes);
        dev.dma_copy(self.va_x, stg_va, h * 4)
    }

    fn build_token_plan(
        &self,
        pos: u32,
        compute_logits: bool,
    ) -> Vec<(UploadedKernel, (u32, u16, u16), [u8; 64], usize, bool)> {
        let h = self.cfg.hidden_dim as u32;
        let inter = self.cfg.inter_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let nkv = self.cfg.n_kv_heads as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let eps = self.cfg.rms_norm_eps;
        let eps_sq = eps * eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let half_rope_bytes = ((self.cfg.rope_dim / 2) * 4) as u64;
        let cos_va = self.va_cos_tbl + (pos as u64) * half_rope_bytes;
        let sin_va = self.va_sin_tbl + (pos as u64) * half_rope_bytes;
        let seq_len = pos + 1;
        let conv_channels = (self.cfg.ssm_inner_size + 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size) as u32;

        let mut plan = Vec::with_capacity(516);

        let push_rmsnorm = |plan: &mut Vec<_>, p_x: u64, p_w: u64, p_y: u64, wait: bool| {
            let mut p = [0u8; 64];
            p[0..8].copy_from_slice(&p_x.to_le_bytes());
            p[8..16].copy_from_slice(&p_w.to_le_bytes());
            p[16..24].copy_from_slice(&p_y.to_le_bytes());
            p[24..28].copy_from_slice(&h.to_le_bytes());
            p[28..32].copy_from_slice(&eps.to_le_bytes());
            plan.push((self.kernels.rmsnorm, (1, 1, 1), p, 32, wait));
        };

        let push_gemv = |plan: &mut Vec<_>, m: GpuMatrix, p_x: u64, p_y: u64, wait: bool| {
            let mut p = [0u8; 64];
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
                    QuantKind::Q8G32F32 => self.kernels.gemv_q8g32,
                    QuantKind::Q6G16Bf16 => unreachable!(),
                };
                plan.push((k, ((m.n_rows + 7) / 8, 1, 1), p, 40, wait));
            }
        };

        let push_vec_add = |plan: &mut Vec<_>, p_a: u64, p_b: u64, p_out: u64, n: u32, wait: bool| {
            let mut p = [0u8; 64];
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
                let mut p = [0u8; 64];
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
                    // Concurrent QKV + Gate + Alpha + Beta projections!
                    push_gemv(&mut plan, dn.w_qkv, self.va_x_norm, self.va_qkv, true);
                    push_gemv(&mut plan, dn.w_gate, self.va_x_norm, self.va_z, false);
                    push_gemv(&mut plan, dn.w_alpha, self.va_x_norm, self.va_alpha, false);
                    push_gemv(&mut plan, dn.w_beta, self.va_x_norm, self.va_beta, false);
                    // Causal Conv1D + state shift + SiLU
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_qkv.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.conv_state.to_le_bytes());
                        p[16..24].copy_from_slice(&dn.ssm_conv1d_w.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[32..36].copy_from_slice(&conv_channels.to_le_bytes());
                        plan.push((self.kernels.conv1d_silu, ((conv_channels + 255) / 256, 1, 1), p, 36, true));
                    }
                    // Fused Gated DeltaNet recurrence (4,096 warps = 512 CTAs)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_conv_out.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_alpha.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_beta.to_le_bytes());
                        p[24..32].copy_from_slice(&dn.ssm_dt_bias.to_le_bytes());
                        p[32..40].copy_from_slice(&dn.ssm_a.to_le_bytes());
                        p[40..48].copy_from_slice(&dn.ssm_state.to_le_bytes());
                        p[48..56].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[56..60].copy_from_slice(&eps_sq.to_le_bytes());
                        plan.push((self.kernels.deltanet_step, (512, 1, 1), p, 60, true));
                    }
                    // Fused per-head RMSNorm(o) * SiLU(z)
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[8..16].copy_from_slice(&dn.ssm_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&self.va_z.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_o_gated.to_le_bytes());
                        p[32..36].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.rmsnorm_gated, (32, 1, 1), p, 36, true));
                    }
                    push_gemv(&mut plan, dn.w_ssm_out, self.va_o_gated, self.va_attn_out, true);
                    push_vec_add(&mut plan, self.va_x, self.va_attn_out, self.va_x, h, true);
                    push_ffn(&mut plan, dn.post_attn_norm, dn.w_ffn_gate, dn.w_ffn_up, dn.w_ffn_down);
                }
                Qwen35LayerGpu::FullGqa(gqa) => {
                    push_rmsnorm(&mut plan, self.va_x, gqa.attn_norm, self.va_x_norm, li > 0);
                    // Concurrent Q+Gate, K, V projections!
                    push_gemv(&mut plan, gqa.w_q, self.va_x_norm, self.va_qkv, true);
                    push_gemv(&mut plan, gqa.w_k, self.va_x_norm, self.va_k_tmp, false);
                    push_gemv(&mut plan, gqa.w_v, self.va_x_norm, self.va_v_tmp, false);
                    // Concurrent Q-norm+RoPE (stride=512 -> va_attn_out) and K-norm+RoPE (stride=256 -> va_k_normed)
                    {
                        let mut p = [0u8; 64];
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
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                        p[8..16].copy_from_slice(&gqa.attn_k_norm.to_le_bytes());
                        p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                        p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                        p[32..40].copy_from_slice(&self.va_k_normed.to_le_bytes());
                        p[40..44].copy_from_slice(&256u32.to_le_bytes());
                        p[44..48].copy_from_slice(&eps.to_le_bytes());
                        plan.push((self.kernels.head_norm_rope_d256, (nkv, 1, 1), p, 48, false));
                    }
                    // GPU KV cache append (K_normed + V_tmp -> k_cache[pos], v_cache[pos])
                    {
                        let mut p = [0u8; 64];
                        p[0..8].copy_from_slice(&self.va_k_normed.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                        p[16..24].copy_from_slice(&gqa.k_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&gqa.v_cache.to_le_bytes());
                        p[32..36].copy_from_slice(&pos.to_le_bytes());
                        p[36..40].copy_from_slice(&kv_dim.to_le_bytes());
                        plan.push((self.kernels.kv_append, ((kv_dim + 255) / 256, 1, 1), p, 40, true));
                    }
                    // Causal GQA FlashDecoding d=256 + fused sigmoid(gate) -> va_o_gated
                    {
                        let mut p = [0u8; 64];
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
            // 2-stage GPU argmax -> single u32 winning token ID
            {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_logits.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                p[24..28].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
                plan.push((self.kernels.argmax_s1, (256, 1, 1), p, 28, true));
            }
            {
                let mut p = [0u8; 64];
                p[0..8].copy_from_slice(&self.va_argmax_val.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_argmax_idx.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_out_token.to_le_bytes());
                plan.push((self.kernels.argmax_s2, (1, 1, 1), p, 24, true));
            }
        }
        plan
    }

    /// Execute one full Qwen3.5 token step at `pos` via ONE single GPFIFO pushbuffer + ONE MMIO doorbell.
    /// When `use_fast_batch == false`, returns exact hardware GPU nanoseconds; otherwise uses the fast rotating path.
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
        let plan = self.build_token_plan(pos, compute_logits);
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
        let gpu_ns = if use_fast_batch {
            let t = Instant::now();
            dev.launch_batch_fast(&ops)?;
            t.elapsed().as_nanos() as u64
        } else {
            dev.launch_batch(&ops)?
        };
        if !compute_logits {
            return Ok((0, gpu_ns));
        }
        let stg_va = dev.buf(self.stg_id).gpu_va;
        dev.dma_copy(stg_va, self.va_out_token, 4)?;
        let next_tok = u32::from_le_bytes(dev.buf(self.stg_id).as_slice()[0..4].try_into().unwrap());
        Ok((next_tok, gpu_ns))
    }

    pub fn ops_per_decode_token(&self) -> usize {
        self.build_token_plan(0, true).len()
    }
}
