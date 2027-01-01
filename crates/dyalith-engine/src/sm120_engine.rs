//! Bare-metal Blackwell (`sm_120a`) dense GQA Transformer inference engine.
//!
//! Runs a full multi-layer Llama-3 / Qwen2.5 / Mistral-compatible Grouped-Query Attention
//! autoregressive decode step **100% GPU-resident on Blackwell VRAM** using hand-assembled
//! pure-Rust `sm_120a` SASS kernels (`RMSNorm`, `Q8`/`BF16` GDDR7 GEMV, half-split `RoPE`,
//! GPU-side `KVAppend`, register-resident online `FlashDecoding`, `SwiGLU`, and residual `VecAdd`),
//! dispatching all layers in a **single GPFIFO pushbuffer + single MMIO `BAR0` doorbell**
//! with zero CUDA libraries and zero external crates.

use dyalith_core::dtype::{bf16_to_f32, f32_to_bf16};
use dyalith_core::ir_contract::IsaBackend;
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm120::ops_sm120::{
    emit_attention_decode_d128_f32_sm120, emit_gemv_bf16_f32_sm120, emit_gemv_q8_f32_sm120,
    emit_kv_append_f32_sm120, emit_rmsnorm_f32_sm120, emit_rope_f32_sm120,
    emit_swiglu_f32_sm120, emit_vec_add_f32_sm120,
};
use dyalith_isa_sm120::sass_sm120::GeneratedKernelSm120;
use dyalith_spec::arch::DenseGqaArch;

/// Linear projection weight storage format executed natively by `sm_120a` SASS GEMV kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm120WeightFormat {
    /// Per-row signed INT8 weights `[N, K]` + per-row FP32 scales `[N]`.
    Q8Row,
    /// Row-major native BF16 weights `[N, K]`.
    Bf16,
}

impl Sm120WeightFormat {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Q8Row => "Q8_ROW",
            Self::Bf16 => "BF16",
        }
    }
}

/// Host-side per-layer weights in either `Q8Row` or `Bf16` representation.
#[derive(Clone)]
pub struct HostLinearWeight {
    pub n_rows: usize,
    pub k_dim: usize,
    /// Raw `i8` bytes (for `Q8Row`, len `n_rows * k_dim`) or `u16` LE bytes (for `Bf16`, len `n_rows * k_dim * 2`).
    pub data: Vec<u8>,
    /// Per-row FP32 scales (len `n_rows` for `Q8Row`, empty for `Bf16`).
    pub scales: Vec<f32>,
}

impl HostLinearWeight {
    /// Deterministically synthesize a well-conditioned `Q8Row` weight matrix (`[n_rows, k_dim]`).
    pub fn synthetic_q8(n_rows: usize, k_dim: usize, seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let inv_sqrt_k = 1.0f32 / (k_dim as f32).sqrt();
        let mut data = vec![0u8; n_rows * k_dim];
        // Fast xorshift64* fill in 8-byte chunks for multi-GiB 32-layer models
        let mut chunks = data.chunks_exact_mut(8);
        for c in chunks.by_ref() {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let b = r.to_le_bytes();
            // Clamp signed bytes into [-64, 63] so activations remain numerically stable across 32 layers
            for i in 0..8 {
                c[i] = ((b[i] as i8) >> 1) as u8;
            }
        }
        for rem in chunks.into_remainder() {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            *rem = (((s.wrapping_mul(0x2545_F491_4F6C_DD1D) & 0xFF) as i8) >> 1) as u8;
        }
        let mut scales = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let phase = ((r as u64).wrapping_mul(37).wrapping_add(seed) % 13) as f32;
            scales.push((0.008 + phase * 0.0007) * inv_sqrt_k);
        }
        Self { n_rows, k_dim, data, scales }
    }

    /// Deterministically synthesize a well-conditioned `Bf16` weight matrix (`[n_rows, k_dim]`).
    pub fn synthetic_bf16(n_rows: usize, k_dim: usize, seed: u64) -> Self {
        let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
        let scale = 0.25f32 / (k_dim as f32).sqrt();
        let mut data = vec![0u8; n_rows * k_dim * 2];
        for slot in data.chunks_exact_mut(2) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = (((s.wrapping_mul(0x2545_F491_4F6C_DD1D) & 0xFF) as i8) as f32) * (scale / 127.0);
            slot.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        Self { n_rows, k_dim, data, scales: Vec::new() }
    }
}

/// Complete host-side weights for one dense GQA Transformer layer.
#[derive(Clone)]
pub struct HostGqaLayer {
    pub attn_norm: Vec<f32>,
    pub w_q: HostLinearWeight,
    pub w_k: HostLinearWeight,
    pub w_v: HostLinearWeight,
    pub w_o: HostLinearWeight,
    pub ffn_norm: Vec<f32>,
    pub w_gate: HostLinearWeight,
    pub w_up: HostLinearWeight,
    pub w_down: HostLinearWeight,
}

impl HostGqaLayer {
    pub fn synthetic(arch: DenseGqaArch, fmt: Sm120WeightFormat, layer_idx: usize) -> Self {
        let h = arch.hidden_dim;
        let q = arch.q_dim();
        let kv = arch.kv_dim();
        let inter = arch.inter_dim;
        let base = ((layer_idx as u64) + 1).wrapping_mul(0x1000_0000_0001_0003);
        let mk = |n: usize, k: usize, tag: u64| match fmt {
            Sm120WeightFormat::Q8Row => HostLinearWeight::synthetic_q8(n, k, base ^ tag),
            Sm120WeightFormat::Bf16 => HostLinearWeight::synthetic_bf16(n, k, base ^ tag),
        };
        let attn_norm = (0..h).map(|i| 0.9 + ((i + layer_idx * 7) % 17) as f32 * 0.015).collect();
        let ffn_norm = (0..h).map(|i| 0.88 + ((i + layer_idx * 11) % 19) as f32 * 0.015).collect();
        Self {
            attn_norm,
            w_q: mk(q, h, 1),
            w_k: mk(kv, h, 2),
            w_v: mk(kv, h, 3),
            w_o: mk(h, q, 4),
            ffn_norm,
            w_gate: mk(inter, h, 5),
            w_up: mk(inter, h, 6),
            w_down: mk(h, inter, 7),
        }
    }

    /// Pack all tensors of this layer into a single 256-byte-aligned contiguous byte slab + relative offsets.
    fn pack_slab(&self) -> (Vec<u8>, LayerSlabOffsets) {
        let mut buf: Vec<u8> = Vec::new();
        let push_aligned = |buf: &mut Vec<u8>, bytes: &[u8]| -> usize {
            let aligned = (buf.len() + 255) & !255;
            buf.resize(aligned, 0);
            let off = buf.len();
            buf.extend_from_slice(bytes);
            off
        };
        let f32_bytes = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        let attn_norm = push_aligned(&mut buf, f32_bytes(&self.attn_norm));
        let w_q = push_aligned(&mut buf, &self.w_q.data);
        let s_q = push_aligned(&mut buf, f32_bytes(&self.w_q.scales));
        let w_k = push_aligned(&mut buf, &self.w_k.data);
        let s_k = push_aligned(&mut buf, f32_bytes(&self.w_k.scales));
        let w_v = push_aligned(&mut buf, &self.w_v.data);
        let s_v = push_aligned(&mut buf, f32_bytes(&self.w_v.scales));
        let w_o = push_aligned(&mut buf, &self.w_o.data);
        let s_o = push_aligned(&mut buf, f32_bytes(&self.w_o.scales));
        let ffn_norm = push_aligned(&mut buf, f32_bytes(&self.ffn_norm));
        let w_gate = push_aligned(&mut buf, &self.w_gate.data);
        let s_gate = push_aligned(&mut buf, f32_bytes(&self.w_gate.scales));
        let w_up = push_aligned(&mut buf, &self.w_up.data);
        let s_up = push_aligned(&mut buf, f32_bytes(&self.w_up.scales));
        let w_down = push_aligned(&mut buf, &self.w_down.data);
        let s_down = push_aligned(&mut buf, f32_bytes(&self.w_down.scales));
        let final_len = (buf.len() + 255) & !255;
        buf.resize(final_len, 0);
        (
            buf,
            LayerSlabOffsets {
                attn_norm,
                w_q,
                s_q,
                w_k,
                s_k,
                w_v,
                s_v,
                w_o,
                s_o,
                ffn_norm,
                w_gate,
                s_gate,
                w_up,
                s_up,
                w_down,
                s_down,
            },
        )
    }
}

#[derive(Clone, Copy)]
struct LayerSlabOffsets {
    attn_norm: usize,
    w_q: usize,
    s_q: usize,
    w_k: usize,
    s_k: usize,
    w_v: usize,
    s_v: usize,
    w_o: usize,
    s_o: usize,
    ffn_norm: usize,
    w_gate: usize,
    s_gate: usize,
    w_up: usize,
    s_up: usize,
    w_down: usize,
    s_down: usize,
}

#[derive(Clone, Copy)]
struct GpuLayerAddrs {
    attn_norm: u64,
    w_q: u64,
    s_q: u64,
    w_k: u64,
    s_k: u64,
    w_v: u64,
    s_v: u64,
    w_o: u64,
    s_o: u64,
    ffn_norm: u64,
    w_gate: u64,
    s_gate: u64,
    w_up: u64,
    s_up: u64,
    w_down: u64,
    s_down: u64,
    k_cache: u64,
    v_cache: u64,
    slab_bytes: usize,
}

#[derive(Clone, Copy)]
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

struct Sm120KernelTable {
    rmsnorm: UploadedKernel,
    gemv_q8: UploadedKernel,
    gemv_bf16: UploadedKernel,
    rope: UploadedKernel,
    kv_append: UploadedKernel,
    attn_d128: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
}

/// Precompute half-split RoPE `cos` and `sin` tables (`[max_seq, head_dim / 2]`).
pub fn build_rope_tables(max_seq: usize, head_dim: usize, rope_theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_tbl = vec![0.0f32; max_seq * half];
    let mut sin_tbl = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for j in 0..half {
            let freq = 1.0f64 / (rope_theta as f64).powf((2 * j) as f64 / (head_dim as f64));
            let angle = (pos as f64) * freq;
            cos_tbl[pos * half + j] = angle.cos() as f32;
            sin_tbl[pos * half + j] = angle.sin() as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

/// Pure-CPU FP32 reference state holding per-layer KV caches for bit-level verification against GPU.
pub struct CpuGqaReference {
    pub arch: DenseGqaArch,
    pub fmt: Sm120WeightFormat,
    pub max_seq: usize,
    pub layers: Vec<HostGqaLayer>,
    pub final_norm: Vec<f32>,
    pub cos_tbl: Vec<f32>,
    pub sin_tbl: Vec<f32>,
    k_caches: Vec<Vec<f32>>,
    v_caches: Vec<Vec<f32>>,
}

impl CpuGqaReference {
    pub fn new(
        arch: DenseGqaArch,
        fmt: Sm120WeightFormat,
        max_seq: usize,
        layers: Vec<HostGqaLayer>,
        final_norm: Vec<f32>,
    ) -> Self {
        let (cos_tbl, sin_tbl) = build_rope_tables(max_seq, arch.head_dim, arch.rope_theta);
        let kv_total = max_seq * arch.kv_dim();
        let k_caches = (0..layers.len()).map(|_| vec![0.0f32; kv_total]).collect();
        let v_caches = (0..layers.len()).map(|_| vec![0.0f32; kv_total]).collect();
        Self { arch, fmt, max_seq, layers, final_norm, cos_tbl, sin_tbl, k_caches, v_caches }
    }

    fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&xv, &wv)| xv * inv * wv).collect()
    }

    fn gemv(&self, w: &HostLinearWeight, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; w.n_rows];
        match self.fmt {
            Sm120WeightFormat::Q8Row => {
                for r in 0..w.n_rows {
                    let row = &w.data[r * w.k_dim..(r + 1) * w.k_dim];
                    let mut acc = 0.0f32;
                    for (j, &b) in row.iter().enumerate() {
                        acc += (b as i8 as f32) * x[j];
                    }
                    out[r] = acc * w.scales[r];
                }
            }
            Sm120WeightFormat::Bf16 => {
                for r in 0..w.n_rows {
                    let row = &w.data[r * w.k_dim * 2..(r + 1) * w.k_dim * 2];
                    let mut acc = 0.0f32;
                    for j in 0..w.k_dim {
                        let bits = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]);
                        acc += bf16_to_f32(bits) * x[j];
                    }
                    out[r] = acc;
                }
            }
        }
        out
    }

    fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
        let half = head_dim / 2;
        for h in 0..n_heads {
            let base = h * head_dim;
            for j in 0..half {
                let x0 = x[base + j];
                let x1 = x[base + j + half];
                let c = cos[j];
                let s = sin[j];
                x[base + j] = x0 * c - x1 * s;
                x[base + j + half] = x0 * s + x1 * c;
            }
        }
    }

    /// Execute one autoregressive decode step at sequence position `pos` on CPU FP32 reference.
    pub fn forward_token(&mut self, pos: usize, x_in: &[f32]) -> Vec<f32> {
        assert!(pos < self.max_seq);
        assert_eq!(x_in.len(), self.arch.hidden_dim);
        let h = self.arch.hidden_dim;
        let nh = self.arch.n_heads;
        let nkv = self.arch.n_kv_heads;
        let hd = self.arch.head_dim;
        let half = hd / 2;
        let gqa = self.arch.gqa_ratio();
        let kv_dim = self.arch.kv_dim();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cos = &self.cos_tbl[pos * half..(pos + 1) * half];
        let sin = &self.sin_tbl[pos * half..(pos + 1) * half];

        let mut x = x_in.to_vec();
        for l in 0..self.layers.len() {
            let xn = Self::rmsnorm(&x, &self.layers[l].attn_norm, self.arch.rms_norm_eps);
            let mut q = self.gemv(&self.layers[l].w_q, &xn);
            let mut k = self.gemv(&self.layers[l].w_k, &xn);
            let v = self.gemv(&self.layers[l].w_v, &xn);

            Self::apply_rope(&mut q, nh, hd, cos, sin);
            Self::apply_rope(&mut k, nkv, hd, cos, sin);

            // Append K, V to KV cache at slot `pos`
            self.k_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            self.v_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            // Causal GQA attention over 0..=pos
            let seq_len = pos + 1;
            let mut attn_out = vec![0.0f32; nh * hd];
            for head in 0..nh {
                let kvh = head / gqa;
                let mut scores = vec![0.0f32; seq_len];
                let mut m = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let mut dot = 0.0f32;
                    let k_off = (t * nkv + kvh) * hd;
                    for d in 0..hd {
                        dot += q[head * hd + d] * self.k_caches[l][k_off + d];
                    }
                    let s = dot * scale;
                    scores[t] = s;
                    m = m.max(s);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    sum_e += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for t in 0..seq_len {
                        acc += (scores[t] / sum_e) * self.v_caches[l][(t * nkv + kvh) * hd + d];
                    }
                    attn_out[head * hd + d] = acc;
                }
            }

            let o = self.gemv(&self.layers[l].w_o, &attn_out);
            for i in 0..h {
                x[i] += o[i];
            }

            let xn2 = Self::rmsnorm(&x, &self.layers[l].ffn_norm, self.arch.rms_norm_eps);
            let gate = self.gemv(&self.layers[l].w_gate, &xn2);
            let up = self.gemv(&self.layers[l].w_up, &xn2);
            let mut act = vec![0.0f32; self.arch.inter_dim];
            for i in 0..self.arch.inter_dim {
                let sig = 1.0f32 / (1.0f32 + (-gate[i]).exp());
                act[i] = (gate[i] * sig) * up[i];
            }
            let down = self.gemv(&self.layers[l].w_down, &act);
            for i in 0..h {
                x[i] += down[i];
            }
        }
        Self::rmsnorm(&x, &self.final_norm, self.arch.rms_norm_eps)
    }
}

/// Bare-metal GPU-resident Blackwell (`sm_120a`) dense GQA Transformer inference engine.
pub struct Sm120GqaEngine {
    arch: DenseGqaArch,
    fmt: Sm120WeightFormat,
    max_seq: usize,
    stg_id: usize,
    kernels: Sm120KernelTable,
    layers: Vec<GpuLayerAddrs>,
    total_weight_bytes: usize,
    kv_total_bytes: usize,
    // Single-slab activation & metadata VAs
    va_x: u64,
    va_x_norm: u64,
    va_q: u64,
    va_k: u64,
    va_v: u64,
    va_attn_out: u64,
    va_o: u64,
    va_gate: u64,
    va_up: u64,
    va_act: u64,
    va_final_norm: u64,
    va_x_out: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_kv_base: u64,
    kv_layer_stride: u64,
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

impl Sm120GqaEngine {
    /// Initialize a bare-metal Blackwell `sm_120a` GQA inference engine on `dev`.
    ///
    /// Statically audits all 8 emitted `sm_120a` SASS kernels through [`Sm120Backend`]
    /// before uploading a single instruction to silicon.
    pub fn new(
        dev: &mut VoltaDevice,
        arch: DenseGqaArch,
        fmt: Sm120WeightFormat,
        max_seq: usize,
        final_norm: &[f32],
    ) -> Result<Self, String> {
        if !dev.is_blackwell() {
            return Err(format!(
                "Sm120GqaEngine requires Blackwell sm_120a device, got {:?}",
                dev.arch()
            ));
        }
        if arch.head_dim != 128 {
            return Err(format!(
                "Sm120GqaEngine currently specializes head_dim=128, got {}",
                arch.head_dim
            ));
        }
        if arch.hidden_dim % 16 != 0 || arch.inter_dim % 16 != 0 || arch.kv_dim() % 16 != 0 {
            return Err("Sm120GqaEngine requires hidden/inter/kv dims divisible by 16".into());
        }
        if arch.num_layers * 16 + 1 > 1024 {
            return Err(format!(
                "Sm120GqaEngine single-doorbell batch supports up to 63 layers, got {}",
                arch.num_layers
            ));
        }
        if final_norm.len() != arch.hidden_dim {
            return Err("final_norm length mismatch".into());
        }

        let stg_id = dev.alloc_sysmem(16 * 1024 * 1024)?;

        // 1. Audit and upload all 8 pure-Rust sm_120a SASS kernels into one contiguous code slab
        let backend = Sm120Backend;
        let raw_kernels: [GeneratedKernelSm120; 8] = [
            emit_rmsnorm_f32_sm120(),
            emit_gemv_q8_f32_sm120(),
            emit_gemv_bf16_f32_sm120(),
            emit_rope_f32_sm120(),
            emit_kv_append_f32_sm120(),
            emit_attention_decode_d128_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_vec_add_f32_sm120(),
        ];
        let mut code_slab = Vec::new();
        let mut k_offs = [0usize; 8];
        for (i, k) in raw_kernels.iter().enumerate() {
            backend
                .audit_kernel(k)
                .map_err(|vs| format!("sm_120a static audit failed for {}: {vs:?}", k.name))?;
            let off = (code_slab.len() + 4095) & !4095;
            code_slab.resize(off, 0);
            k_offs[i] = off;
            code_slab.extend_from_slice(&k.code);
            // +4 KiB zeroed instruction-prefetch guard after every kernel
            let end = ((code_slab.len() + 4095) & !4095) + 4096;
            code_slab.resize(end, 0);
        }
        let code_vram = dev.alloc_vram(code_slab.len())?;
        let code_va = dev.buf(code_vram).gpu_va;
        upload_chunked(dev, stg_id, code_va, &code_slab)?;
        let mk_k = |i: usize| UploadedKernel {
            va: code_va + k_offs[i] as u64,
            regs: raw_kernels[i].regs,
            barriers: raw_kernels[i].barriers,
            smem_bytes: raw_kernels[i].smem_bytes,
            block_x: raw_kernels[i].block_x as u16,
        };
        let kernels = Sm120KernelTable {
            rmsnorm: mk_k(0),
            gemv_q8: mk_k(1),
            gemv_bf16: mk_k(2),
            rope: mk_k(3),
            kv_append: mk_k(4),
            attn_d128: mk_k(5),
            swiglu: mk_k(6),
            vec_add: mk_k(7),
        };

        // 2. Allocate single contiguous scratch + RoPE + final_norm VRAM slab
        let h_bytes = arch.hidden_dim * 4;
        let q_bytes = arch.q_dim() * 4;
        let kv_bytes = arch.kv_dim() * 4;
        let inter_bytes = arch.inter_dim * 4;
        let rope_bytes = max_seq * (arch.head_dim / 2) * 4;
        let mut cursor = 0usize;
        let mut alloc_slot = |sz: usize| -> usize {
            let off = (cursor + 255) & !255;
            cursor = off + sz;
            off
        };
        let o_x = alloc_slot(h_bytes);
        let o_x_norm = alloc_slot(h_bytes);
        let o_q = alloc_slot(q_bytes);
        let o_k = alloc_slot(kv_bytes);
        let o_v = alloc_slot(kv_bytes);
        let o_attn = alloc_slot(q_bytes);
        let o_o = alloc_slot(h_bytes);
        let o_gate = alloc_slot(inter_bytes);
        let o_up = alloc_slot(inter_bytes);
        let o_act = alloc_slot(inter_bytes);
        let o_fnorm = alloc_slot(h_bytes);
        let o_xout = alloc_slot(h_bytes);
        let o_cos = alloc_slot(rope_bytes);
        let o_sin = alloc_slot(rope_bytes);
        let scratch_sz = ((cursor + 4095) & !4095).max(4096);
        let scratch_id = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_id).gpu_va;

        // Upload final_norm + precomputed RoPE tables once
        let (cos_tbl, sin_tbl) = build_rope_tables(max_seq, arch.head_dim, arch.rope_theta);
        let f32_as_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(dev, stg_id, sb_va + o_fnorm as u64, f32_as_u8(final_norm))?;
        upload_chunked(dev, stg_id, sb_va + o_cos as u64, f32_as_u8(&cos_tbl))?;
        upload_chunked(dev, stg_id, sb_va + o_sin as u64, f32_as_u8(&sin_tbl))?;

        // 3. Allocate single contiguous per-layer KV cache VRAM slab
        let one_kv_bytes = ((max_seq * arch.kv_dim() * 4) + 255) & !255;
        let kv_layer_stride = (one_kv_bytes * 2) as u64;
        let kv_total_bytes = ((arch.num_layers * one_kv_bytes * 2) + 4095) & !4095;
        let kv_id = dev.alloc_vram(kv_total_bytes.max(4096))?;
        let va_kv_base = dev.buf(kv_id).gpu_va;

        Ok(Self {
            arch,
            fmt,
            max_seq,
            stg_id,
            kernels,
            layers: Vec::with_capacity(arch.num_layers),
            total_weight_bytes: 0,
            kv_total_bytes,
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_x_norm as u64,
            va_q: sb_va + o_q as u64,
            va_k: sb_va + o_k as u64,
            va_v: sb_va + o_v as u64,
            va_attn_out: sb_va + o_attn as u64,
            va_o: sb_va + o_o as u64,
            va_gate: sb_va + o_gate as u64,
            va_up: sb_va + o_up as u64,
            va_act: sb_va + o_act as u64,
            va_final_norm: sb_va + o_fnorm as u64,
            va_x_out: sb_va + o_xout as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_kv_base,
            kv_layer_stride,
        })
    }

    /// Upload one layer's weights into its own dedicated physical VRAM allocation.
    pub fn push_layer(&mut self, dev: &mut VoltaDevice, layer: &HostGqaLayer) -> Result<(), String> {
        let (slab, offs) = layer.pack_slab();
        self.push_packed_slab(dev, &slab, offs)
    }

    /// Upload `count` distinct physical VRAM layers from a small set of pre-packed host slabs
    /// (every layer occupies its own dedicated physical GDDR7 allocation so there is zero L2 aliasing).
    pub fn populate_layers_from_templates(
        &mut self,
        dev: &mut VoltaDevice,
        templates: &[HostGqaLayer],
        count: usize,
    ) -> Result<(), String> {
        if templates.is_empty() {
            return Err("templates must be non-empty".into());
        }
        let packed: Vec<(Vec<u8>, LayerSlabOffsets)> =
            templates.iter().map(|t| t.pack_slab()).collect();
        for l in 0..count {
            let (ref slab, offs) = packed[l % packed.len()];
            self.push_packed_slab(dev, slab, offs)?;
        }
        Ok(())
    }

    fn push_packed_slab(
        &mut self,
        dev: &mut VoltaDevice,
        slab: &[u8],
        offs: LayerSlabOffsets,
    ) -> Result<(), String> {
        let layer_idx = self.layers.len();
        if layer_idx >= self.arch.num_layers {
            return Err(format!(
                "layer count {} exceeds configured num_layers {}",
                layer_idx + 1,
                self.arch.num_layers
            ));
        }
        let vram_id = dev.alloc_vram(slab.len())?;
        let base = dev.buf(vram_id).gpu_va;
        upload_chunked(dev, self.stg_id, base, slab)?;
        let half_stride = self.kv_layer_stride / 2;
        let kv_base = self.va_kv_base + (layer_idx as u64) * self.kv_layer_stride;
        self.layers.push(GpuLayerAddrs {
            attn_norm: base + offs.attn_norm as u64,
            w_q: base + offs.w_q as u64,
            s_q: base + offs.s_q as u64,
            w_k: base + offs.w_k as u64,
            s_k: base + offs.s_k as u64,
            w_v: base + offs.w_v as u64,
            s_v: base + offs.s_v as u64,
            w_o: base + offs.w_o as u64,
            s_o: base + offs.s_o as u64,
            ffn_norm: base + offs.ffn_norm as u64,
            w_gate: base + offs.w_gate as u64,
            s_gate: base + offs.s_gate as u64,
            w_up: base + offs.w_up as u64,
            s_up: base + offs.s_up as u64,
            w_down: base + offs.w_down as u64,
            s_down: base + offs.s_down as u64,
            k_cache: kv_base,
            v_cache: kv_base + half_stride,
            slab_bytes: slab.len(),
        });
        self.total_weight_bytes += slab.len();
        Ok(())
    }

    #[inline]
    pub fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    #[inline]
    pub fn kv_total_bytes(&self) -> usize {
        self.kv_total_bytes
    }

    #[inline]
    pub fn num_loaded_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn ops_per_token(&self) -> usize {
        self.layers.len() * 16 + 1
    }

    /// Upload an initial FP32 hidden state `x_in[hidden_dim]` into GPU VRAM.
    pub fn upload_hidden(&mut self, dev: &mut VoltaDevice, x_in: &[f32]) -> Result<(), String> {
        if x_in.len() != self.arch.hidden_dim {
            return Err("x_in length mismatch".into());
        }
        let bytes = unsafe { std::slice::from_raw_parts(x_in.as_ptr() as *const u8, x_in.len() * 4) };
        upload_chunked(dev, self.stg_id, self.va_x, bytes)
    }

    /// Download the final normalized FP32 hidden state `x_out[hidden_dim]` from GPU VRAM.
    pub fn download_output(&mut self, dev: &mut VoltaDevice) -> Result<Vec<f32>, String> {
        let mut raw = vec![0u8; self.arch.hidden_dim * 4];
        download_chunked(dev, self.stg_id, self.va_x_out, &mut raw)?;
        let mut out = Vec::with_capacity(self.arch.hidden_dim);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Pack all `num_layers * 16 + 1` kernel parameter blocks for one decode token at `pos`.
    fn build_param_stream(&self, pos: u32) -> Vec<(UploadedKernel, (u32, u16, u16), [u8; 48], usize, bool)> {
        let h = self.arch.hidden_dim as u32;
        let q = self.arch.q_dim() as u32;
        let kv = self.arch.kv_dim() as u32;
        let inter = self.arch.inter_dim as u32;
        let nh = self.arch.n_heads as u32;
        let nkv = self.arch.n_kv_heads as u32;
        let hd = self.arch.head_dim as u32;
        let gqa = self.arch.gqa_ratio() as u32;
        let eps = self.arch.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let half_bytes = ((hd / 2) * 4) as u64;
        let cos_va = self.va_cos_tbl + (pos as u64) * half_bytes;
        let sin_va = self.va_sin_tbl + (pos as u64) * half_bytes;
        let seq_len = pos + 1;

        let mut plan = Vec::with_capacity(self.layers.len() * 16 + 1);

        let push_rmsnorm = |plan: &mut Vec<_>, p_x: u64, p_w: u64, p_y: u64, wait: bool| {
            let mut p = [0u8; 48];
            p[0..8].copy_from_slice(&p_x.to_le_bytes());
            p[8..16].copy_from_slice(&p_w.to_le_bytes());
            p[16..24].copy_from_slice(&p_y.to_le_bytes());
            p[24..28].copy_from_slice(&h.to_le_bytes());
            p[28..32].copy_from_slice(&eps.to_le_bytes());
            plan.push((self.kernels.rmsnorm, (1, 1, 1), p, 32, wait));
        };

        let push_gemv = |plan: &mut Vec<_>, p_w: u64, p_s: u64, p_x: u64, p_y: u64, n: u32, k: u32, wait: bool| {
            let mut p = [0u8; 48];
            let grid = ((n + 7) / 8, 1u16, 1u16);
            match self.fmt {
                Sm120WeightFormat::Q8Row => {
                    p[0..8].copy_from_slice(&p_w.to_le_bytes());
                    p[8..16].copy_from_slice(&p_s.to_le_bytes());
                    p[16..24].copy_from_slice(&p_x.to_le_bytes());
                    p[24..32].copy_from_slice(&p_y.to_le_bytes());
                    p[32..36].copy_from_slice(&n.to_le_bytes());
                    p[36..40].copy_from_slice(&k.to_le_bytes());
                    plan.push((self.kernels.gemv_q8, grid, p, 40, wait));
                }
                Sm120WeightFormat::Bf16 => {
                    p[0..8].copy_from_slice(&p_w.to_le_bytes());
                    p[8..16].copy_from_slice(&p_x.to_le_bytes());
                    p[16..24].copy_from_slice(&p_y.to_le_bytes());
                    p[24..28].copy_from_slice(&n.to_le_bytes());
                    p[28..32].copy_from_slice(&k.to_le_bytes());
                    plan.push((self.kernels.gemv_bf16, grid, p, 32, wait));
                }
            }
        };

        let push_rope = |plan: &mut Vec<_>, p_x: u64, n_heads: u32, wait: bool| {
            let mut p = [0u8; 48];
            p[0..8].copy_from_slice(&p_x.to_le_bytes());
            p[8..16].copy_from_slice(&cos_va.to_le_bytes());
            p[16..24].copy_from_slice(&sin_va.to_le_bytes());
            p[24..28].copy_from_slice(&hd.to_le_bytes());
            plan.push((self.kernels.rope, (n_heads, 1, 1), p, 28, wait));
        };

        let push_vec_add = |plan: &mut Vec<_>, p_a: u64, p_b: u64, p_out: u64, n: u32, wait: bool| {
            let mut p = [0u8; 48];
            p[0..8].copy_from_slice(&p_a.to_le_bytes());
            p[8..16].copy_from_slice(&p_b.to_le_bytes());
            p[16..24].copy_from_slice(&p_out.to_le_bytes());
            p[24..28].copy_from_slice(&n.to_le_bytes());
            plan.push((self.kernels.vec_add, ((n + 255) / 256, 1, 1), p, 28, wait));
        };

        for (li, lw) in self.layers.iter().enumerate() {
            // Wave 1: Attention RMSNorm
            push_rmsnorm(&mut plan, self.va_x, lw.attn_norm, self.va_x_norm, li > 0);
            // Wave 2: Q / K / V projections concurrently across all SMs
            push_gemv(&mut plan, lw.w_q, lw.s_q, self.va_x_norm, self.va_q, q, h, true);
            push_gemv(&mut plan, lw.w_k, lw.s_k, self.va_x_norm, self.va_k, kv, h, false);
            push_gemv(&mut plan, lw.w_v, lw.s_v, self.va_x_norm, self.va_v, kv, h, false);
            // Wave 3: RoPE(Q) and RoPE(K) concurrently
            push_rope(&mut plan, self.va_q, nh, true);
            push_rope(&mut plan, self.va_k, nkv, false);
            // Wave 4: GPU-resident KV cache append at `pos`
            {
                let mut p = [0u8; 48];
                p[0..8].copy_from_slice(&self.va_k.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_v.to_le_bytes());
                p[16..24].copy_from_slice(&lw.k_cache.to_le_bytes());
                p[24..32].copy_from_slice(&lw.v_cache.to_le_bytes());
                p[32..36].copy_from_slice(&pos.to_le_bytes());
                p[36..40].copy_from_slice(&kv.to_le_bytes());
                plan.push((self.kernels.kv_append, ((kv + 255) / 256, 1, 1), p, 40, true));
            }
            // Wave 5: Causal GQA FlashDecoding Attention over 0..=pos
            {
                let mut p = [0u8; 48];
                p[0..8].copy_from_slice(&self.va_q.to_le_bytes());
                p[8..16].copy_from_slice(&lw.k_cache.to_le_bytes());
                p[16..24].copy_from_slice(&lw.v_cache.to_le_bytes());
                p[24..32].copy_from_slice(&self.va_attn_out.to_le_bytes());
                p[32..36].copy_from_slice(&seq_len.to_le_bytes());
                p[36..40].copy_from_slice(&nkv.to_le_bytes());
                p[40..44].copy_from_slice(&gqa.to_le_bytes());
                p[44..48].copy_from_slice(&scale.to_le_bytes());
                plan.push((self.kernels.attn_d128, (nh, 1, 1), p, 48, true));
            }
            // Wave 6: O projection + Wave 7: Residual Add
            push_gemv(&mut plan, lw.w_o, lw.s_o, self.va_attn_out, self.va_o, h, q, true);
            push_vec_add(&mut plan, self.va_x, self.va_o, self.va_x, h, true);
            // Wave 8: FFN RMSNorm
            push_rmsnorm(&mut plan, self.va_x, lw.ffn_norm, self.va_x_norm, true);
            // Wave 9: Gate & Up projections concurrently
            push_gemv(&mut plan, lw.w_gate, lw.s_gate, self.va_x_norm, self.va_gate, inter, h, true);
            push_gemv(&mut plan, lw.w_up, lw.s_up, self.va_x_norm, self.va_up, inter, h, false);
            // Wave 10: Fused SwiGLU
            {
                let mut p = [0u8; 48];
                p[0..8].copy_from_slice(&self.va_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_act.to_le_bytes());
                p[24..28].copy_from_slice(&inter.to_le_bytes());
                plan.push((self.kernels.swiglu, ((inter + 255) / 256, 1, 1), p, 28, true));
            }
            // Wave 11: Down projection + Wave 12: Residual Add
            push_gemv(&mut plan, lw.w_down, lw.s_down, self.va_act, self.va_o, h, inter, true);
            push_vec_add(&mut plan, self.va_x, self.va_o, self.va_x, h, true);
        }

        // Final RMSNorm -> x_out
        push_rmsnorm(&mut plan, self.va_x, self.va_final_norm, self.va_x_out, true);
        plan
    }

    /// Execute one full GPU-resident decode token at position `pos` via **ONE single pushbuffer
    /// and ONE MMIO `BAR0` doorbell**, returning the exact hardware GPU execution time in nanoseconds.
    pub fn forward_token_gpu_resident_ns(&self, dev: &mut VoltaDevice, pos: u32) -> Result<u64, String> {
        if (pos as usize) >= self.max_seq {
            return Err(format!("pos={pos} exceeds max_seq={}", self.max_seq));
        }
        if self.layers.is_empty() {
            return Err("no layers loaded into Sm120GqaEngine".into());
        }
        let plan = self.build_param_stream(pos);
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
        dev.launch_batch(&ops)
    }

    /// Execute one full GPU-resident decode token via the ultra-low-latency fast rotating path.
    pub fn forward_token_gpu_resident_fast(&self, dev: &mut VoltaDevice, pos: u32) -> Result<(), String> {
        if (pos as usize) >= self.max_seq {
            return Err(format!("pos={pos} exceeds max_seq={}", self.max_seq));
        }
        if self.layers.is_empty() {
            return Err("no layers loaded into Sm120GqaEngine".into());
        }
        let plan = self.build_param_stream(pos);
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
        dev.launch_batch_fast(&ops)
    }

    /// Upload `x_in`, run all loaded layers + final RMSNorm on Blackwell in one single doorbell,
    /// download `x_out`, and return `(x_out, gpu_ns)`.
    pub fn forward_token(
        &mut self,
        dev: &mut VoltaDevice,
        pos: u32,
        x_in: &[f32],
    ) -> Result<(Vec<f32>, u64), String> {
        self.upload_hidden(dev, x_in)?;
        let ns = self.forward_token_gpu_resident_ns(dev, pos)?;
        let out = self.download_output(dev)?;
        Ok((out, ns))
    }

    /// Total bytes of layer weights actually loaded across all layers (used for effective GB/s calculation).
    pub fn effective_read_bytes_per_token(&self) -> usize {
        self.layers.iter().map(|l| l.slab_bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_gqa_reference_multistep_is_finite_and_deterministic() {
        // Tiny GQA model (H=64, inter=128, 4Q/2KV, d=16, 2L) to verify reference math offline on CPU
        let arch = DenseGqaArch {
            model_family: "tiny-gqa-test",
            num_layers: 2,
            hidden_dim: 64,
            inter_dim: 128,
            vocab_size: 256,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            special_tokens: DenseGqaArch::LLAMA3_8B.special_tokens,
        };
        for fmt in [Sm120WeightFormat::Q8Row, Sm120WeightFormat::Bf16] {
            let layers: Vec<HostGqaLayer> = (0..2).map(|l| HostGqaLayer::synthetic(arch, fmt, l)).collect();
            let final_norm = vec![1.0f32; arch.hidden_dim];
            let mut r1 = CpuGqaReference::new(arch, fmt, 8, layers.clone(), final_norm.clone());
            let mut r2 = CpuGqaReference::new(arch, fmt, 8, layers, final_norm);
            for pos in 0..4 {
                let x: Vec<f32> = (0..arch.hidden_dim)
                    .map(|i| (((i + pos * 13) % 19) as f32 - 9.0) * 0.1)
                    .collect();
                let y1 = r1.forward_token(pos, &x);
                let y2 = r2.forward_token(pos, &x);
                assert_eq!(y1, y2);
                assert!(y1.iter().all(|v| v.is_finite()));
                assert!(y1.iter().any(|&v| v.abs() > 1e-4));
            }
        }
    }

    #[test]
    fn all_sm120_engine_kernels_pass_static_audit_offline() {
        let backend = Sm120Backend;
        for k in [
            emit_rmsnorm_f32_sm120(),
            emit_gemv_q8_f32_sm120(),
            emit_gemv_bf16_f32_sm120(),
            emit_rope_f32_sm120(),
            emit_kv_append_f32_sm120(),
            emit_attention_decode_d128_f32_sm120(),
            emit_swiglu_f32_sm120(),
            emit_vec_add_f32_sm120(),
        ] {
            assert!(
                backend.audit_kernel(&k).is_ok(),
                "engine kernel {} failed sm_120a static audit",
                k.name
            );
        }
    }
}
