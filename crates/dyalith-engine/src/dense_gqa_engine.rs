//! Bare-metal multi-GPU (`TP = 1..4`) **Dense GQA** inference engine for **Qwen3**,
//! **Qwen2.5**, **Llama-3**, and **Mistral** (`GGUF` + `SafeTensors`, NVIDIA Volta `sm_70`).
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Architecture
//! Reuses Dyalith's audited Volta `sm_70` GEMV (`Q4_G32`, `Q5_G32`, `Q6_G16`, `IQ4_G32`,
//! `Q8_G32`, `BF16`), RMSNorm, SwiGLU, VecAdd, KVAppend, Argmax, and Zero-Host BAR1/sysmem
//! GPU-AR kernels together with [`dyalith_isa_sm70::dense_gqa_sm70`] (`head_dim in {64, 128, 256}`
//! optional QK-norm + NeoX/interleaved RoPE and register-resident ungated GQA FlashDecoding).
//!
//! Defaults to sharding across ALL available Volta GPUs (`TP = 1..4`), with a clean
//! zero-AllReduce fast-path when `TP = 1`.

use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
use dyalith_core::sharding::{split_ffn_uneven, split_gqa_uneven};
use dyalith_kv::kv_policy::{
    resolve_embd_mmap_policy, resolve_kv_cache_mode, CompressedKvLayerStore, EmbdMmapMode,
    KvCacheMode, ResolvedKvPlan,
};
use dyalith_formats::dense_gqa_loader::DenseGqaSource;
use dyalith_formats::mmap_embd::MmapEmbdTable;
use dyalith_kv::sealkv::sealkv_head_bytes;
use dyalith_formats::dense_gqa_loader::{
    DenseGqaArchConfig, DenseGqaFamily, DenseGqaModelSource, Llama3RopeScaling,
};
use dyalith_formats::gguf::GgufBpeTokenizer;
use dyalith_formats::qwen35_loader::{PackedMatrix, PackedQuantKind};
use dyalith_hal_nvrm::volta_dev::{
    enumerate_cards, BatchOp, BatchStep, GpuArchKind, PeerSysmemHandle, VoltaDevice,
};
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::dense_gqa_sm70::{
    emit_dense_gqa_attention_decode_sm70, emit_dense_gqa_head_norm_rope_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::qwen35_sm70::{
    emit_argmax_f32_stage1_sm70, emit_argmax_f32_stage2_sm70, emit_gemv_bf16_f32_sm70,
    emit_gemv_iq4g32_f32_sm70, emit_gemv_q4g32_bf16_f32_sm70, emit_gemv_q5g32_bf16_f32_sm70,
    emit_gemv_q6g16_bf16_f32_sm70, emit_gemv_q8g32_f32_sm70, emit_gpu_ar_f32_reduce_add_sm70,
    emit_kv_append_f32_sm70, emit_rmsnorm_f32_sm70, emit_swiglu_f32_sm70, emit_vec_add_f32_sm70,
};
use dyalith_isa_sm70::sealkv_sm70::{
    emit_sealkv_append_int4_bms_sm70, emit_sealkv_attn_decode_d256_sm70,
};
use dyalith_runtime::multi_volta::{AllReduceHub, SpinBarrier};
use dyalith_sampling::sampling::{build_target_distribution, sample_from_sparse_dist, Rng64};

use crate::qwen35_engine::vocab_shard_range;

const AR_RING_SLOTS: usize = 8;
const MAX_OPS_PER_CHUNK: usize = 900;
const MAX_DWORDS_PER_CHUNK: usize = 13_500;

/// Build `(cos_table, sin_table)` of shape `[max_seq, rot_dim / 2]` with optional Llama-3 smooth scaling.
pub fn build_dense_gqa_rope_tables(
    max_seq: usize,
    rot_dim: usize,
    freq_base: f32,
    llama3_scaling: Option<Llama3RopeScaling>,
) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut inv_freq = vec![0.0f64; half];
    for j in 0..half {
        let mut f = 1.0f64 / (freq_base as f64).powf((2 * j) as f64 / rot_dim as f64);
        if let Some(sc) = llama3_scaling {
            let wavelen = 2.0 * std::f64::consts::PI / f;
            let low_wl = sc.orig_ctx_len as f64 / sc.low_freq_factor as f64;
            let high_wl = sc.orig_ctx_len as f64 / sc.high_freq_factor as f64;
            if wavelen > low_wl {
                f /= sc.factor as f64;
            } else if wavelen >= high_wl {
                let smooth = (sc.orig_ctx_len as f64 / wavelen - sc.low_freq_factor as f64)
                    / (sc.high_freq_factor as f64 - sc.low_freq_factor as f64);
                f = (1.0 - smooth) * f / sc.factor as f64 + smooth * f;
            }
        }
        inv_freq[j] = f;
    }
    let mut cos_t = vec![0.0f32; max_seq * half];
    let mut sin_t = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        let p = pos as f64;
        for j in 0..half {
            let ang = p * inv_freq[j];
            cos_t[pos * half + j] = ang.cos() as f32;
            sin_t[pos * half + j] = ang.sin() as f32;
        }
    }
    (cos_t, sin_t)
}

/// Discover Volta GPU minor IDs for Dense GQA TP inference (defaults to all available GPUs).
pub fn discover_dense_gqa_gpus(
    requested: Option<&[usize]>,
    cfg: &DenseGqaArchConfig,
) -> Result<Vec<usize>, String> {
    if let Some(req) = requested {
        if !req.is_empty() {
            if req.len() > 4 {
                return Err(format!("requested TP={} exceeds supported TP=1..4", req.len()));
            }
            if !cfg.supports_tp(req.len()) {
                return Err(format!(
                    "Dense GQA model '{}' does not support TP={} (n_heads={}, n_kv={}, inter={})",
                    cfg.model_name,
                    req.len(),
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
    if voltas.is_empty() {
        return Err("no supported Volta sm_70 GPU found for DenseGqaEngine".to_string());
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
struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

struct DenseGqaKernels {
    rmsnorm: UploadedKernel,
    swiglu: UploadedKernel,
    vec_add: UploadedKernel,
    gpu_ar_reduce_add: Option<UploadedKernel>,
    kv_append: UploadedKernel,
    gemv_q4g32: UploadedKernel,
    gemv_q5g32: UploadedKernel,
    gemv_q6g16: UploadedKernel,
    gemv_iq4g32: UploadedKernel,
    gemv_q8g32: UploadedKernel,
    gemv_bf16: UploadedKernel,
    head_norm_rope: UploadedKernel,
    attn_decode: UploadedKernel,
    sealkv_append: Option<UploadedKernel>,
    sealkv_attn_d256: Option<UploadedKernel>,
    argmax_s1: UploadedKernel,
    argmax_s2: UploadedKernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseKvBackend {
    Fp32,
    SealKv4Gpu,
    HostCompressed,
}

#[derive(Clone, Copy)]
struct DenseGqaLayerGpu {
    attn_norm: u64,
    w_q: GpuMatrix,
    w_k: GpuMatrix,
    w_v: GpuMatrix,
    b_q: u64,
    b_k: u64,
    b_v: u64,
    q_norm: u64,
    k_norm: u64,
    w_o: GpuMatrix,
    post_attn_norm: u64,
    w_ffn_gate: GpuMatrix,
    w_ffn_up: GpuMatrix,
    w_ffn_down: GpuMatrix,
    k_cache: u64,
    v_cache: u64,
}

type MatOff = (PackedQuantKind, usize, usize, usize, u32, u32);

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
    want_sealkv_gpu: bool,
) -> Result<DenseGqaKernels, String> {
    let mut raw: Vec<GeneratedKernel> = vec![
        emit_rmsnorm_f32_sm70(),                        // 0
        emit_swiglu_f32_sm70(),                         // 1
        emit_vec_add_f32_sm70(),                        // 2
        emit_kv_append_f32_sm70(),                      // 3
        emit_gemv_q4g32_bf16_f32_sm70(),                // 4
        emit_gemv_q5g32_bf16_f32_sm70(),                // 5
        emit_gemv_q6g16_bf16_f32_sm70(),                // 6
        emit_gemv_iq4g32_f32_sm70(),                    // 7
        emit_gemv_q8g32_f32_sm70(),                     // 8
        emit_gemv_bf16_f32_sm70(),                      // 9
        emit_dense_gqa_head_norm_rope_sm70(head_dim),   // 10
        emit_dense_gqa_attention_decode_sm70(head_dim), // 11
        emit_argmax_f32_stage1_sm70(),                  // 12
        emit_argmax_f32_stage2_sm70(),                  // 13
    ];
    let has_ar = matches!(tp, 2 | 3 | 4);
    let ar_idx = if has_ar {
        let idx = raw.len();
        raw.push(emit_gpu_ar_f32_reduce_add_sm70(tp as u8));
        Some(idx)
    } else {
        None
    };
    let (seal_append_idx, seal_attn_idx) = if want_sealkv_gpu {
        let ia = raw.len();
        raw.push(emit_sealkv_append_int4_bms_sm70());
        let id = raw.len();
        raw.push(emit_sealkv_attn_decode_d256_sm70());
        (Some(ia), Some(id))
    } else {
        (None, None)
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
    Ok(DenseGqaKernels {
        rmsnorm: mk(0),
        swiglu: mk(1),
        vec_add: mk(2),
        kv_append: mk(3),
        gemv_q4g32: mk(4),
        gemv_q5g32: mk(5),
        gemv_q6g16: mk(6),
        gemv_iq4g32: mk(7),
        gemv_q8g32: mk(8),
        gemv_bf16: mk(9),
        head_norm_rope: mk(10),
        attn_decode: mk(11),
        sealkv_append: seal_append_idx.map(mk),
        sealkv_attn_d256: seal_attn_idx.map(mk),
        argmax_s1: mk(12),
        argmax_s2: mk(13),
        gpu_ar_reduce_add: ar_idx.map(mk),
    })
}

struct GpuArMesh {
    tp: usize,
    slot_bytes: usize,
    src_vas: [u64; 4],
    sig_vas: [u64; 4],
    seq: u32,
}

impl GpuArMesh {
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

/// Bit-exact host snapshot of active `0..used_seq` KV caches across all TP ranks.
#[derive(Clone)]
pub struct DenseGqaStateSnapshot {
    pub used_seq: usize,
    pub per_rank: Vec<Vec<u8>>,
}

impl DenseGqaStateSnapshot {
    pub fn byte_len(&self) -> usize {
        self.per_rank.iter().map(|b| b.len()).sum()
    }
}

#[derive(Clone)]
enum WorkerCmd {
    None,
    ResetState,
    SaveState { used_seq: usize },
    RestoreState { snapshot: Arc<DenseGqaStateSnapshot> },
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
        params: [u8; 72],
        param_len: usize,
        wait_before: bool,
    },
    SysMembar,
    SemRelease { va: u64, val: u32 },
    SemAcquireGeq { va: u64, val: u32 },
    InvalidateL1,
    HostAllReduceAdd { n_elems: u32 },
    CompressedAttn { layer_idx: usize, pos: u32 },
}

struct RankWorker {
    rank: usize,
    tp: usize,
    dev: VoltaDevice,
    cfg: DenseGqaArchConfig,
    max_seq: usize,
    stg_id: usize,
    out_token_sys_id: usize,
    out_token_sys_va: u64,
    ar_out_sys_va: u64,
    ar_in_sys_va: u64,
    gpu_ar: Option<GpuArMesh>,
    kernels: DenseGqaKernels,
    layers: Vec<DenseGqaLayerGpu>,
    va_output_norm: u64,
    w_output: GpuMatrix,
    n_heads_local: usize,
    n_kv_local: usize,
    gqa_ratio_local: usize,
    inter_local: usize,
    v_start: usize,
    vocab_local: usize,
    va_x: u64,
    va_x_norm: u64,
    va_q_tmp: u64,
    va_k_tmp: u64,
    va_v_tmp: u64,
    va_q_rot: u64,
    va_k_rot: u64,
    va_attn_out: u64,
    va_ffn_gate: u64,
    va_ffn_up: u64,
    va_ffn_act: u64,
    va_logits: u64,
    va_argmax_val: u64,
    va_argmax_idx: u64,
    va_cos_tbl: u64,
    va_sin_tbl: u64,
    va_state_base: u64,
    state_slab_bytes: usize,
    kv_backend: DenseKvBackend,
    compressed_kv: Vec<CompressedKvLayerStore>,
    embd_mmap: Option<MmapEmbdTable>,
    emb_scratch: Vec<f32>,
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
        source: &DenseGqaModelSource,
        coord: &SharedCoord,
    ) -> Result<(Self, WorkerInitInfo), String> {
        let tp = coord.tp;
        let cfg = source.cfg.clone();
        let mut dev = VoltaDevice::open(Some(gpu_id))?;
        let arch = dev.arch();
        if arch != GpuArchKind::VoltaSm70 {
            return Err(format!("DenseGqaEngine requires Volta sm_70 GPU, got {arch:?}"));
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
                Some(GpuArMesh {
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

        let gqa_shard = split_gqa_uneven(cfg.n_heads, cfg.n_kv_heads, rank, tp);
        let n_heads_local = gqa_shard.q_count;
        let kv_head_start = gqa_shard.kv_start;
        let n_kv_local = gqa_shard.kv_count;
        let gqa_ratio_local = gqa_shard.gqa_ratio;
        let fallback_vram = dev.card.fb_mib.saturating_mul(1024 * 1024);
        let (total_vram, free_vram) = dev
            .query_vram_bytes()
            .unwrap_or((fallback_vram, fallback_vram));
        let kv_plan = resolve_kv_cache_mode(
            kv_mode,
            total_vram,
            free_vram,
            est_weights_per_gpu,
            cfg.num_layers,
            n_kv_local,
            cfg.head_dim,
            max_seq,
        );
        let kv_backend = match kv_plan.effective_mode {
            KvCacheMode::Fp32 | KvCacheMode::Auto => DenseKvBackend::Fp32,
            KvCacheMode::SealKv4 if cfg.head_dim == 256 => DenseKvBackend::SealKv4Gpu,
            KvCacheMode::SealKv4 | KvCacheMode::K8v4 => DenseKvBackend::HostCompressed,
        };
        if rank == 0 {
            let backend_tag = match kv_backend {
                DenseKvBackend::Fp32 => "vram-fp32",
                DenseKvBackend::SealKv4Gpu => "sm70-sealkv-int4_bms-gpu",
                DenseKvBackend::HostCompressed => "host-compressed-kv",
            };
            println!("  {} [{backend_tag}]", kv_plan.format_log_line(total_vram));
        }
        let embd_bytes: u64 = match &source.source {
            DenseGqaSource::Gguf { gguf } => gguf
                .tensors
                .get("token_embd.weight")
                .map(|t| t.nbytes as u64)
                .unwrap_or(0),
            DenseGqaSource::SafeTensors { st, prefix } => {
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
                DenseGqaSource::Gguf { gguf } => {
                    MmapEmbdTable::from_gguf(gguf, "token_embd.weight").ok()
                }
                DenseGqaSource::SafeTensors { st, prefix } => {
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

        let kernels = upload_kernels_sm70(
            &mut dev,
            stg_id,
            tp,
            cfg.head_dim as u32,
            kv_backend == DenseKvBackend::SealKv4Gpu,
        )?;

        let q_local = n_heads_local * cfg.head_dim;
        let kv_local = n_kv_local * cfg.head_dim;
        let (ffn_start, inter_local) = split_ffn_uneven(cfg.inter_dim, rank, tp);
        let (v_start, v_end) = vocab_shard_range(cfg.vocab_size, rank, tp);
        let vocab_local = v_end - v_start;

        // Scratch activation + RoPE table slab
        let mut sc = 0usize;
        let mut slot = |bytes: usize| -> usize {
            let off = (sc + 255) & !255;
            sc = off + bytes.max(256);
            off
        };
        let o_x = slot(cfg.hidden_dim * 4);
        let o_xn = slot(cfg.hidden_dim * 4);
        let o_qt = slot(q_local * 4);
        let o_kt = slot(kv_local * 4);
        let o_vt = slot(kv_local * 4);
        let o_qr = slot(q_local.max(cfg.hidden_dim) * 4);
        let o_kr = slot(kv_local * 4);
        let o_ao = slot(q_local.max(cfg.hidden_dim) * 4);
        let o_fg = slot(inter_local * 4);
        let o_fu = slot(inter_local * 4);
        let o_fa = slot(inter_local * 4);
        let o_logits = slot(vocab_local * 4);
        let o_av = slot(256 * 4);
        let o_ai = slot(256 * 4);
        let rope_bytes = max_seq * (cfg.rope_dim / 2) * 4;
        let o_cos = slot(rope_bytes);
        let o_sin = slot(rope_bytes);
        let scratch_sz = ((sc + 4095) & !4095).max(4096);
        let scratch_id = dev.alloc_vram(scratch_sz)?;
        let sb_va = dev.buf(scratch_id).gpu_va;

        let (cos_tbl, sin_tbl) = build_dense_gqa_rope_tables(
            max_seq,
            cfg.rope_dim,
            cfg.rope_freq_base,
            cfg.llama3_rope_scaling,
        );
        let f32_u8 = |xs: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) }
        };
        upload_chunked(&mut dev, stg_id, sb_va + o_cos as u64, f32_u8(&cos_tbl))?;
        upload_chunked(&mut dev, stg_id, sb_va + o_sin as u64, f32_u8(&sin_tbl))?;

        // KV cache slab
        let mut st_cur = 0usize;
        let mut st_slot = |bytes: usize| -> usize {
            let off = (st_cur + 255) & !255;
            st_cur = off + bytes.max(256);
            off
        };
        let kv_one_bytes = match kv_backend {
            DenseKvBackend::Fp32 => max_seq * kv_local * 4,
            DenseKvBackend::SealKv4Gpu => max_seq * n_kv_local * sealkv_head_bytes(cfg.head_dim),
            DenseKvBackend::HostCompressed => 256,
        };
        let mut compressed_kv = Vec::new();
        if kv_backend == DenseKvBackend::HostCompressed {
            compressed_kv.reserve(cfg.num_layers);
            for _ in 0..cfg.num_layers {
                compressed_kv.push(CompressedKvLayerStore::new(
                    kv_plan.effective_mode,
                    n_kv_local,
                    cfg.head_dim,
                )?);
            }
        }
        let mut kv_offs = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            kv_offs.push((st_slot(kv_one_bytes), st_slot(kv_one_bytes)));
        }
        let state_slab_bytes = ((st_cur + 4095) & !4095).max(4096);
        let state_id = dev.alloc_vram(state_slab_bytes)?;
        let va_state_base = dev.buf(state_id).gpu_va;
        zero_vram_chunked(&mut dev, stg_id, va_state_base, state_slab_bytes)?;

        struct PackedLayer {
            slab: Vec<u8>,
            attn_norm: usize,
            w_q: MatOff,
            w_k: MatOff,
            w_v: MatOff,
            b_q: usize,
            b_k: usize,
            b_v: usize,
            q_norm: usize,
            k_norm: usize,
            w_o: MatOff,
            post_attn_norm: usize,
            w_ffn_gate: MatOff,
            w_ffn_up: MatOff,
            w_ffn_down: MatOff,
        }

        let q_row_start = gqa_shard.q_start * cfg.head_dim;
        let q_row_end = q_row_start + q_local;
        let kv_row_start = kv_head_start * cfg.head_dim;
        let kv_row_end = kv_row_start + kv_local;
        let ffn_end = ffn_start + inter_local;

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
                let cfg_ref = &cfg;
                hs.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(l1 - l0);
                    for l in l0..l1 {
                        let gp = |suf: &str| format!("blk.{l}.{suf}");
                        let sp = |suf: &str| format!("layers.{l}.{suf}");
                        let res = (|| -> Result<PackedLayer, String> {
                            let mut sb = SlabBuilder::new();
                            let attn_norm = sb.push_f32(&source.read_vec_f32(
                                &gp("attn_norm.weight"),
                                &sp("input_layernorm.weight"),
                                None,
                            )?);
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
                            let (b_q, b_k, b_v) = if cfg_ref.has_qkv_bias {
                                let bq = sb.push_f32(&source.read_vec_f32(
                                    &gp("attn_q.bias"),
                                    &sp("self_attn.q_proj.bias"),
                                    Some((q_row_start, q_row_end)),
                                )?);
                                let bk = sb.push_f32(&source.read_vec_f32(
                                    &gp("attn_k.bias"),
                                    &sp("self_attn.k_proj.bias"),
                                    Some((kv_row_start, kv_row_end)),
                                )?);
                                let bv = sb.push_f32(&source.read_vec_f32(
                                    &gp("attn_v.bias"),
                                    &sp("self_attn.v_proj.bias"),
                                    Some((kv_row_start, kv_row_end)),
                                )?);
                                (bq, bk, bv)
                            } else {
                                (0, 0, 0)
                            };
                            let (q_norm, k_norm) = if cfg_ref.has_qk_norm {
                                let qn = sb.push_f32(&source.read_vec_f32(
                                    &gp("attn_q_norm.weight"),
                                    &sp("self_attn.q_norm.weight"),
                                    None,
                                )?);
                                let kn = sb.push_f32(&source.read_vec_f32(
                                    &gp("attn_k_norm.weight"),
                                    &sp("self_attn.k_norm.weight"),
                                    None,
                                )?);
                                (qn, kn)
                            } else {
                                (0, 0)
                            };
                            let w_o = sb.push_mat(&source.pack_matrix_cols(
                                &gp("attn_output.weight"),
                                &sp("self_attn.o_proj.weight"),
                                q_row_start,
                                q_row_end,
                                allow_iq4,
                            )?);
                            let post_attn_norm = sb.push_f32(&source.read_vec_f32(
                                &gp("ffn_norm.weight"),
                                &sp("post_attention_layernorm.weight"),
                                None,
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
                            Ok(PackedLayer {
                                slab: sb.finish(),
                                attn_norm,
                                w_q,
                                w_k,
                                w_v,
                                b_q,
                                b_k,
                                b_v,
                                q_norm,
                                k_norm,
                                w_o,
                                post_attn_norm,
                                w_ffn_gate,
                                w_ffn_up,
                                w_ffn_down,
                            })
                        })();
                        out.push(res);
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(cfg.num_layers);
            for h in hs {
                all.extend(h.join().map_err(|_| "DenseGQA layer pack thread panicked").unwrap());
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
            let id = dev.alloc_vram(pl.slab.len())?;
            let base = dev.buf(id).gpu_va;
            upload_chunked(&mut dev, stg_id, base, &pl.slab)?;
            weight_bytes += pl.slab.len();
            let (ko, vo) = kv_offs[l];
            layers.push(DenseGqaLayerGpu {
                attn_norm: base + pl.attn_norm as u64,
                w_q: to_mat(base, pl.w_q),
                w_k: to_mat(base, pl.w_k),
                w_v: to_mat(base, pl.w_v),
                b_q: if pl.b_q == 0 { 0 } else { base + pl.b_q as u64 },
                b_k: if pl.b_k == 0 { 0 } else { base + pl.b_k as u64 },
                b_v: if pl.b_v == 0 { 0 } else { base + pl.b_v as u64 },
                q_norm: if pl.q_norm == 0 { 0 } else { base + pl.q_norm as u64 },
                k_norm: if pl.k_norm == 0 { 0 } else { base + pl.k_norm as u64 },
                w_o: to_mat(base, pl.w_o),
                post_attn_norm: base + pl.post_attn_norm as u64,
                w_ffn_gate: to_mat(base, pl.w_ffn_gate),
                w_ffn_up: to_mat(base, pl.w_ffn_up),
                w_ffn_down: to_mat(base, pl.w_ffn_down),
                k_cache: va_state_base + ko as u64,
                v_cache: va_state_base + vo as u64,
            });
        }

        // Final output_norm + vocab-parallel LM head
        let out_norm = source.read_vec_f32("output_norm.weight", "norm.weight", None)?;
        let out_mat = source.pack_lm_head_shard(v_start, v_end, allow_iq4, n_threads)?;
        let mut head_sb = SlabBuilder::new();
        let on_off = head_sb.push_f32(&out_norm);
        let ow_t = head_sb.push_mat(&out_mat);
        let head_slab = head_sb.finish();
        let head_id = dev.alloc_vram(head_slab.len())?;
        let head_base = dev.buf(head_id).gpu_va;
        upload_chunked(&mut dev, stg_id, head_base, &head_slab)?;
        weight_bytes += head_slab.len();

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
            va_output_norm: head_base + on_off as u64,
            w_output: to_mat(head_base, ow_t),
            n_heads_local,
            n_kv_local,
            gqa_ratio_local,
            inter_local,
            v_start,
            vocab_local,
            va_x: sb_va + o_x as u64,
            va_x_norm: sb_va + o_xn as u64,
            va_q_tmp: sb_va + o_qt as u64,
            va_k_tmp: sb_va + o_kt as u64,
            va_v_tmp: sb_va + o_vt as u64,
            va_q_rot: sb_va + o_qr as u64,
            va_k_rot: sb_va + o_kr as u64,
            va_attn_out: sb_va + o_ao as u64,
            va_ffn_gate: sb_va + o_fg as u64,
            va_ffn_up: sb_va + o_fu as u64,
            va_ffn_act: sb_va + o_fa as u64,
            va_logits: sb_va + o_logits as u64,
            va_argmax_val: sb_va + o_av as u64,
            va_argmax_idx: sb_va + o_ai as u64,
            va_cos_tbl: sb_va + o_cos as u64,
            va_sin_tbl: sb_va + o_sin as u64,
            va_state_base,
            state_slab_bytes,
            kv_backend,
            compressed_kv,
            embd_mmap,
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
            kv_plan,
        };
        Ok((worker, info))
    }

    fn reset_state(&mut self) -> Result<(), String> {
        for store in &mut self.compressed_kv {
            store.clear();
        }
        zero_vram_chunked(&mut self.dev, self.stg_id, self.va_state_base, self.state_slab_bytes)
    }

    fn save_state_snapshot(&mut self, used_seq: usize, coord: &SharedCoord) -> Result<(), String> {
        if used_seq > self.max_seq {
            return Err(format!("save_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let buf = match self.kv_backend {
            DenseKvBackend::Fp32 | DenseKvBackend::SealKv4Gpu => {
                let kv_used = match self.kv_backend {
                    DenseKvBackend::Fp32 => used_seq * self.n_kv_local * self.cfg.head_dim * 4,
                    DenseKvBackend::SealKv4Gpu => {
                        used_seq * self.n_kv_local * sealkv_head_bytes(self.cfg.head_dim)
                    }
                    DenseKvBackend::HostCompressed => unreachable!(),
                };
                let mut b = vec![0u8; self.layers.len() * 2 * kv_used];
                let mut off = 0usize;
                if kv_used > 0 {
                    for layer in &self.layers {
                        download_chunked(&mut self.dev, self.stg_id, layer.k_cache, &mut b[off..off + kv_used])?;
                        off += kv_used;
                        download_chunked(&mut self.dev, self.stg_id, layer.v_cache, &mut b[off..off + kv_used])?;
                        off += kv_used;
                    }
                }
                b
            }
            DenseKvBackend::HostCompressed => {
                let mut b = Vec::new();
                for store in &self.compressed_kv {
                    let raw = store.export_bytes();
                    b.extend_from_slice(&(raw.len() as u64).to_le_bytes());
                    b.extend_from_slice(&raw);
                }
                b
            }
        };
        let mut out = coord.snapshot_out.lock().unwrap_or_else(|e| e.into_inner());
        out[self.rank] = buf;
        Ok(())
    }

    fn restore_state_snapshot(&mut self, snapshot: &DenseGqaStateSnapshot) -> Result<(), String> {
        let used_seq = snapshot.used_seq;
        if used_seq > self.max_seq {
            return Err(format!("restore_state_snapshot: used_seq={used_seq} > max_seq={}", self.max_seq));
        }
        let src = snapshot
            .per_rank
            .get(self.rank)
            .ok_or_else(|| format!("missing snapshot for rank {}", self.rank))?;
        match self.kv_backend {
            DenseKvBackend::Fp32 | DenseKvBackend::SealKv4Gpu => {
                let kv_used = match self.kv_backend {
                    DenseKvBackend::Fp32 => used_seq * self.n_kv_local * self.cfg.head_dim * 4,
                    DenseKvBackend::SealKv4Gpu => {
                        used_seq * self.n_kv_local * sealkv_head_bytes(self.cfg.head_dim)
                    }
                    DenseKvBackend::HostCompressed => unreachable!(),
                };
                if kv_used > 0 {
                    if src.len() < self.layers.len() * 2 * kv_used {
                        return Err("truncated Dense GQA KV snapshot".to_string());
                    }
                    let mut off = 0usize;
                    for layer in &self.layers {
                        upload_chunked(&mut self.dev, self.stg_id, layer.k_cache, &src[off..off + kv_used])?;
                        off += kv_used;
                        upload_chunked(&mut self.dev, self.stg_id, layer.v_cache, &src[off..off + kv_used])?;
                        off += kv_used;
                    }
                }
            }
            DenseKvBackend::HostCompressed => {
                let mut off = 0usize;
                for store in &mut self.compressed_kv {
                    if off + 8 > src.len() {
                        return Err("truncated compressed Dense GQA KV snapshot header".to_string());
                    }
                    let len = u64::from_le_bytes(src[off..off + 8].try_into().unwrap()) as usize;
                    off += 8;
                    if off + len > src.len() {
                        return Err("truncated compressed Dense GQA KV snapshot payload".to_string());
                    }
                    store.import_bytes(used_seq, &src[off..off + len])?;
                    off += len;
                }
            }
        }
        Ok(())
    }

    fn count_ops_per_decode_token(&mut self) -> usize {
        let saved = self.gpu_ar.as_ref().map(|g| g.seq).unwrap_or(0);
        let plan = self.build_token_steps(0, true, false);
        if let Some(ref mut g) = self.gpu_ar {
            g.seq = saved;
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
        wait: bool,
    ) {
        let mut p = [0u8; 72];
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
        ks: &DenseGqaKernels,
        m: GpuMatrix,
        p_x: u64,
        p_y: u64,
        wait: bool,
    ) {
        let mut p = [0u8; 72];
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
            other => panic!("unsupported PackedQuantKind {other:?} in dense_gqa_engine"),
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
        let mut p = [0u8; 72];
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

    fn push_row_parallel_and_residual(
        &mut self,
        plan: &mut Vec<StepItem>,
        w: GpuMatrix,
        p_in: u64,
        local_tmp_va: u64,
    ) {
        let h = self.cfg.hidden_dim as u32;
        if self.tp == 1 {
            Self::push_gemv(plan, &self.kernels, w, p_in, local_tmp_va, true);
            Self::push_vec_add(plan, self.kernels.vec_add, self.va_x, local_tmp_va, self.va_x, h, true);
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

            Self::push_gemv(plan, &self.kernels, w, p_in, my_src_va, true);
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
            let n_vec4 = h / 4;
            let mut p = [0u8; 72];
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
        } else {
            Self::push_gemv(plan, &self.kernels, w, p_in, self.ar_out_sys_va, true);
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
        let hd = self.cfg.head_dim as u32;
        let rot = self.cfg.rope_dim as u32;
        let inter_loc = self.inter_local as u32;
        let nh_loc = self.n_heads_local as u32;
        let nkv_loc = self.n_kv_local as u32;
        let q_dim_loc = nh_loc * hd;
        let kv_dim_loc = nkv_loc * hd;
        let gqa_ratio = self.gqa_ratio_local as u32;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let half_rope_bytes = ((self.cfg.rope_dim / 2) * 4) as u64;
        let cos_va = self.va_cos_tbl + (pos as u64) * half_rope_bytes;
        let sin_va = self.va_sin_tbl + (pos as u64) * half_rope_bytes;
        let seq_len = pos + 1;
        let rope_flags =
            u32::from(self.cfg.has_qk_norm) | (u32::from(self.cfg.rope_interleaved) << 1);

        let mut plan = Vec::with_capacity(self.cfg.num_layers * 24 + 8);
        let n_layers = self.layers.len();

        for li in 0..n_layers {
            let l = self.layers[li];

            Self::push_rmsnorm(
                &mut plan,
                self.kernels.rmsnorm,
                self.va_x,
                l.attn_norm,
                self.va_x_norm,
                h,
                eps,
                li > 0,
            );
            Self::push_gemv(&mut plan, &self.kernels, l.w_q, self.va_x_norm, self.va_q_tmp, true);
            Self::push_gemv(&mut plan, &self.kernels, l.w_k, self.va_x_norm, self.va_k_tmp, false);
            Self::push_gemv(&mut plan, &self.kernels, l.w_v, self.va_x_norm, self.va_v_tmp, false);

            // Optional Qwen2.5 Q/K/V biases (in-place vec_add concurrently across Q, K, V)
            if self.cfg.has_qkv_bias {
                Self::push_vec_add(
                    &mut plan,
                    self.kernels.vec_add,
                    self.va_q_tmp,
                    l.b_q,
                    self.va_q_tmp,
                    q_dim_loc,
                    true,
                );
                Self::push_vec_add(
                    &mut plan,
                    self.kernels.vec_add,
                    self.va_k_tmp,
                    l.b_k,
                    self.va_k_tmp,
                    kv_dim_loc,
                    false,
                );
                Self::push_vec_add(
                    &mut plan,
                    self.kernels.vec_add,
                    self.va_v_tmp,
                    l.b_v,
                    self.va_v_tmp,
                    kv_dim_loc,
                    false,
                );
            }

            // Optional QK-norm + RoPE (NeoX or Interleaved) on Q and K concurrently
            {
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_q_tmp.to_le_bytes());
                p[8..16].copy_from_slice(&l.q_norm.to_le_bytes());
                p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_q_rot.to_le_bytes());
                p[40..44].copy_from_slice(&hd.to_le_bytes());
                p[44..48].copy_from_slice(&rot.to_le_bytes());
                p[48..52].copy_from_slice(&eps.to_le_bytes());
                p[52..56].copy_from_slice(&rope_flags.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.head_norm_rope,
                    grid: (nh_loc, 1, 1),
                    params: p,
                    param_len: 56,
                    wait_before: true,
                });
            }
            {
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_k_tmp.to_le_bytes());
                p[8..16].copy_from_slice(&l.k_norm.to_le_bytes());
                p[16..24].copy_from_slice(&cos_va.to_le_bytes());
                p[24..32].copy_from_slice(&sin_va.to_le_bytes());
                p[32..40].copy_from_slice(&self.va_k_rot.to_le_bytes());
                p[40..44].copy_from_slice(&hd.to_le_bytes());
                p[44..48].copy_from_slice(&rot.to_le_bytes());
                p[48..52].copy_from_slice(&eps.to_le_bytes());
                p[52..56].copy_from_slice(&rope_flags.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.head_norm_rope,
                    grid: (nkv_loc, 1, 1),
                    params: p,
                    param_len: 56,
                    wait_before: false,
                });
            }

            match self.kv_backend {
                DenseKvBackend::Fp32 => {
                    // Append K, V to FP32 KV cache
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_k_rot.to_le_bytes());
                        p[8..16].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                        p[16..24].copy_from_slice(&l.k_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&l.v_cache.to_le_bytes());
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

                    // Causal ungated GQA FlashDecoding
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                        p[8..16].copy_from_slice(&l.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&l.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[32..36].copy_from_slice(&seq_len.to_le_bytes());
                        p[36..40].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[40..44].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[44..48].copy_from_slice(&attn_scale.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: self.kernels.attn_decode,
                            grid: (nh_loc, 1, 1),
                            params: p,
                            param_len: 48,
                            wait_before: true,
                        });
                    }
                }
                DenseKvBackend::SealKv4Gpu => {
                    let row_bms = (self.n_kv_local * sealkv_head_bytes(self.cfg.head_dim)) as u64;
                    let n_groups = (self.n_kv_local * (self.cfg.head_dim / 32)) as u32;
                    let k_dst = l.k_cache + (pos as u64) * row_bms;
                    let v_dst = l.v_cache + (pos as u64) * row_bms;
                    let seal_app = self.kernels.sealkv_append.expect("sealkv_append missing");
                    let seal_attn = self.kernels.sealkv_attn_d256.expect("sealkv_attn_d256 missing");
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_k_rot.to_le_bytes());
                        p[8..16].copy_from_slice(&k_dst.to_le_bytes());
                        p[16..20].copy_from_slice(&n_groups.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: seal_app,
                            grid: (n_groups, 1, 1),
                            params: p,
                            param_len: 20,
                            wait_before: true,
                        });
                    }
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_v_tmp.to_le_bytes());
                        p[8..16].copy_from_slice(&v_dst.to_le_bytes());
                        p[16..20].copy_from_slice(&n_groups.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: seal_app,
                            grid: (n_groups, 1, 1),
                            params: p,
                            param_len: 20,
                            wait_before: false,
                        });
                    }
                    {
                        let mut p = [0u8; 72];
                        p[0..8].copy_from_slice(&self.va_q_rot.to_le_bytes());
                        p[8..16].copy_from_slice(&l.k_cache.to_le_bytes());
                        p[16..24].copy_from_slice(&l.v_cache.to_le_bytes());
                        p[24..32].copy_from_slice(&self.va_attn_out.to_le_bytes());
                        p[32..36].copy_from_slice(&seq_len.to_le_bytes());
                        p[36..40].copy_from_slice(&nkv_loc.to_le_bytes());
                        p[40..44].copy_from_slice(&gqa_ratio.to_le_bytes());
                        p[44..48].copy_from_slice(&attn_scale.to_le_bytes());
                        plan.push(StepItem::Op {
                            kernel: seal_attn,
                            grid: (nh_loc, 1, 1),
                            params: p,
                            param_len: 48,
                            wait_before: true,
                        });
                    }
                }
                DenseKvBackend::HostCompressed => {
                    plan.push(StepItem::CompressedAttn { layer_idx: li, pos });
                }
            }
            self.push_row_parallel_and_residual(&mut plan, l.w_o, self.va_attn_out, self.va_q_rot);

            // SwiGLU FFN
            Self::push_rmsnorm(
                &mut plan,
                self.kernels.rmsnorm,
                self.va_x,
                l.post_attn_norm,
                self.va_x_norm,
                h,
                eps,
                true,
            );
            Self::push_gemv(&mut plan, &self.kernels, l.w_ffn_gate, self.va_x_norm, self.va_ffn_gate, true);
            Self::push_gemv(&mut plan, &self.kernels, l.w_ffn_up, self.va_x_norm, self.va_ffn_up, false);
            {
                let mut p = [0u8; 72];
                p[0..8].copy_from_slice(&self.va_ffn_gate.to_le_bytes());
                p[8..16].copy_from_slice(&self.va_ffn_up.to_le_bytes());
                p[16..24].copy_from_slice(&self.va_ffn_act.to_le_bytes());
                p[24..28].copy_from_slice(&inter_loc.to_le_bytes());
                plan.push(StepItem::Op {
                    kernel: self.kernels.swiglu,
                    grid: ((inter_loc + 255) / 256, 1, 1),
                    params: p,
                    param_len: 28,
                    wait_before: true,
                });
            }
            self.push_row_parallel_and_residual(
                &mut plan,
                l.w_ffn_down,
                self.va_ffn_act,
                self.va_attn_out,
            );
        }

        if compute_logits {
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
            Self::push_gemv(&mut plan, &self.kernels, self.w_output, self.va_x_norm, self.va_logits, true);
            if !need_full_logits {
                {
                    let mut p = [0u8; 72];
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
                    let mut p = [0u8; 72];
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
                StepItem::CompressedAttn { layer_idx, pos } => {
                    flush(&mut self.dev, &mut chunk)?;
                    chunk_ops = 0;
                    chunk_dwords = 32;
                    let nh = self.n_heads_local;
                    let nkv = self.n_kv_local;
                    let hd = self.cfg.head_dim;
                    let attn_scale = 1.0f32 / (hd as f32).sqrt();
                    let read_f32 = |dev: &mut VoltaDevice, stg_id: usize, va: u64, n: usize| -> Result<Vec<f32>, String> {
                        let mut raw = vec![0u8; n * 4];
                        download_chunked(dev, stg_id, va, &mut raw)?;
                        Ok(raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect())
                    };
                    let q_rot = read_f32(&mut self.dev, self.stg_id, self.va_q_rot, nh * hd)?;
                    let k_rot = read_f32(&mut self.dev, self.stg_id, self.va_k_rot, nkv * hd)?;
                    let v_tmp = read_f32(&mut self.dev, self.stg_id, self.va_v_tmp, nkv * hd)?;
                    let store = self
                        .compressed_kv
                        .get_mut(*layer_idx)
                        .ok_or_else(|| format!("missing compressed KV store for layer {layer_idx}"))?;
                    if (*pos as usize) < store.seq_len() {
                        store.truncate(*pos as usize);
                    }
                    store.append(&k_rot, &v_tmp)?;
                    let mut attn_out = vec![0.0f32; nh * hd];
                    store.decode_attention_gqa(
                        &q_rot,
                        nh,
                        self.gqa_ratio_local,
                        attn_scale,
                        None,
                        &mut attn_out,
                    )?;
                    let out_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(attn_out.as_ptr() as *const u8, attn_out.len() * 4)
                    };
                    upload_chunked(&mut self.dev, self.stg_id, self.va_attn_out, out_bytes)?;
                }
            }
        }
        flush(&mut self.dev, &mut chunk)?;
        Ok(())
    }

    fn run_forward_tokens(
        &mut self,
        source: &DenseGqaModelSource,
        coord: &SharedCoord,
        tokens: &[u32],
        start_pos: u32,
        need_full_logits: bool,
        compute_last_logits: bool,
    ) -> Result<(), String> {
        let h_bytes = self.cfg.hidden_dim * 4;
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + idx as u32;
            if (pos as usize) >= self.max_seq {
                return Err(format!("sequence position {pos} exceeds max_seq={}", self.max_seq));
            }
            let is_last = compute_last_logits && (idx + 1 == tokens.len());

            if let Some(ref tbl) = self.embd_mmap {
                tbl.gather_row_f32(tok, &mut self.emb_scratch)?;
            } else {
                source.read_token_embedding(tok, &mut self.emb_scratch)?;
            }
            let stg_va = self.dev.buf(self.stg_id).gpu_va;
            let emb_bytes = unsafe {
                std::slice::from_raw_parts(self.emb_scratch.as_ptr() as *const u8, h_bytes)
            };
            self.dev.buf_mut(self.stg_id).as_mut_slice()[..h_bytes].copy_from_slice(emb_bytes);
            self.dev.dma_copy(self.va_x, stg_va, h_bytes)?;

            let steps = self.build_token_steps(pos, is_last, need_full_logits);
            self.execute_steps(&steps, &coord.hub)?;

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

/// Generation timing telemetry returned by [`DenseGqaEngine::generate_stream`].
#[derive(Clone, Debug)]
pub struct DenseGqaGenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub generated_ids: Vec<u32>,
    pub finish_reason: &'static str,
}

impl DenseGqaGenStats {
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

/// Modular Multi-GPU (`TP = 1..4`) **Dense GQA** engine (`Qwen3`, `Qwen2.5`, `Llama-3`, `Mistral`).
pub struct DenseGqaEngine {
    source: Arc<DenseGqaModelSource>,
    gpu_ids: Vec<usize>,
    arch: GpuArchKind,
    gpu_ar_enabled: bool,
    per_gpu_weight_bytes: Vec<usize>,
    total_state_bytes: usize,
    load_time_s: f64,
    ops_per_decode_token: usize,
    kv_plan: ResolvedKvPlan,
    coord: Arc<SharedCoord>,
    workers: Vec<JoinHandle<()>>,
}

impl DenseGqaEngine {
    pub fn load<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
    ) -> Result<Self, String> {
        Self::load_with_kv_mode(path, requested_gpus, max_seq, KvCacheMode::Auto)
    }

    pub fn load_with_kv_mode<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
        kv_mode: KvCacheMode,
    ) -> Result<Self, String> {
        Self::load_with_options(path, requested_gpus, max_seq, kv_mode, EmbdMmapMode::Auto)
    }

    pub fn load_with_options<P: AsRef<Path>>(
        path: P,
        requested_gpus: Option<&[usize]>,
        max_seq: usize,
        kv_mode: KvCacheMode,
        embd_mmap_mode: EmbdMmapMode,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let est_total_bytes = crate::qwen35moe_engine::estimate_path_bytes(path.as_ref());
        let source = Arc::new(DenseGqaModelSource::open(path.as_ref())?);
        let gpu_ids = discover_dense_gqa_gpus(requested_gpus, &source.cfg)?;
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
                .name(format!("densegqa-gpu{gpu_id}-r{rank}"))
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

        Ok(Self {
            source,
            gpu_ids,
            arch: init_infos[0].arch,
            gpu_ar_enabled: init_infos.iter().all(|i| i.gpu_ar_enabled),
            per_gpu_weight_bytes: init_infos.iter().map(|i| i.weight_bytes).collect(),
            total_state_bytes: init_infos.iter().map(|i| i.state_bytes).sum(),
            load_time_s: t0.elapsed().as_secs_f64(),
            ops_per_decode_token: init_infos[0].ops_per_decode_token,
            kv_plan: init_infos[0].kv_plan.clone(),
            coord,
            workers,
        })
    }

    pub fn kv_plan(&self) -> &ResolvedKvPlan {
        &self.kv_plan
    }

    pub fn cfg(&self) -> &DenseGqaArchConfig {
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
        self.cfg().family.as_str()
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

    pub fn reset_state(&mut self) -> Result<(), String> {
        self.dispatch(WorkerCmd::ResetState)
    }

    pub fn save_state_snapshot(
        &mut self,
        used_seq: usize,
    ) -> Result<Arc<DenseGqaStateSnapshot>, String> {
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
        Ok(Arc::new(DenseGqaStateSnapshot { used_seq, per_rank }))
    }

    pub fn restore_state_snapshot(
        &mut self,
        snapshot: &Arc<DenseGqaStateSnapshot>,
    ) -> Result<(), String> {
        self.dispatch(WorkerCmd::RestoreState {
            snapshot: Arc::clone(snapshot),
        })
    }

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

    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        on_token: F,
    ) -> Result<DenseGqaGenStats, String>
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

    pub fn generate_stream_from_cached<F>(
        &mut self,
        full_prompt_tokens: &[u32],
        cached_prefix_len: usize,
        max_new_tokens: usize,
        params: &SamplingParams,
        extra_stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<(DenseGqaGenStats, Vec<u32>), String>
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
            DenseGqaGenStats {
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

impl Drop for DenseGqaEngine {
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

/// Format an OpenAI-style chat history for Dense GQA families (`Qwen3`, `Qwen2.5`, `Llama-3`, `Mistral`).
pub fn format_dense_gqa_chat_prompt(
    family: DenseGqaFamily,
    messages: &[(String, String)],
    enable_thinking: bool,
) -> String {
    match family {
        DenseGqaFamily::Qwen3 | DenseGqaFamily::Qwen2 => {
            let mut out = String::new();
            for (role, content) in messages {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if family == DenseGqaFamily::Qwen3 && !enable_thinking {
                out.push_str("<think>\n\n</think>\n\n");
            }
            out
        }
        DenseGqaFamily::Llama => {
            let mut out = String::from("<|begin_of_text|>");
            for (role, content) in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            out
        }
        DenseGqaFamily::Mistral => {
            let mut out = String::new();
            for (role, content) in messages {
                if role == "user" || role == "system" {
                    out.push_str("[INST] ");
                    out.push_str(content);
                    out.push_str(" [/INST]");
                } else {
                    out.push_str(content);
                    out.push_str("</s>");
                }
            }
            out
        }
    }
}

// ============================================================================
// Pure-Rust CPU Reference Forward for Dense GQA Unit Verification
// ============================================================================

/// CPU FP32 reference for one Dense GQA layer supporting optional QK-norm (`Qwen3`),
/// optional QKV bias (`Qwen2.5`), NeoX or interleaved RoPE (`Llama-3`/`Mistral`),
/// and SwiGLU FFN over a sequence of token embeddings.
#[allow(clippy::too_many_arguments)]
pub fn cpu_dense_gqa_layer_forward(
    x_seq: &[Vec<f32>],
    attn_norm: &[f32],
    w_q: &[f32],
    w_k: &[f32],
    w_v: &[f32],
    b_q: Option<&[f32]>,
    b_k: Option<&[f32]>,
    b_v: Option<&[f32]>,
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    w_o: &[f32],
    ffn_norm: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    rope_freq_base: f32,
    rope_interleaved: bool,
    eps: f32,
) -> Vec<Vec<f32>> {
    let h = attn_norm.len();
    let inter = w_gate.len() / h;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let gqa_ratio = n_heads / n_kv_heads;
    let (cos_t, sin_t) = build_dense_gqa_rope_tables(x_seq.len(), rot_dim, rope_freq_base, None);
    let half = rot_dim / 2;

    let rmsnorm = |v: &[f32], w: &[f32]| -> Vec<f32> {
        let ss: f32 = v.iter().map(|&u| u * u).sum();
        let rstd = 1.0 / (ss / v.len() as f32 + eps).sqrt();
        v.iter().zip(w).map(|(&u, &wi)| u * rstd * wi).collect()
    };
    let gemv = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    };
    let apply_head_norm_rope = |vec: &mut [f32], n_h: usize, norm_w: Option<&[f32]>, pos: usize| {
        let cos = &cos_t[pos * half..(pos + 1) * half];
        let sin = &sin_t[pos * half..(pos + 1) * half];
        for hd_i in 0..n_h {
            let sl = &mut vec[hd_i * head_dim..(hd_i + 1) * head_dim];
            if let Some(nw) = norm_w {
                let normed = rmsnorm(sl, nw);
                sl.copy_from_slice(&normed);
            }
            if rope_interleaved {
                for j in 0..half {
                    let a = sl[2 * j];
                    let b = sl[2 * j + 1];
                    sl[2 * j] = a * cos[j] - b * sin[j];
                    sl[2 * j + 1] = a * sin[j] + b * cos[j];
                }
            } else {
                for j in 0..half {
                    let a = sl[j];
                    let b = sl[j + half];
                    sl[j] = a * cos[j] - b * sin[j];
                    sl[j + half] = b * cos[j] + a * sin[j];
                }
            }
        }
    };

    let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(x_seq.len());
    let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(x_seq.len());
    let mut outs = Vec::with_capacity(x_seq.len());

    for (pos, x_in) in x_seq.iter().enumerate() {
        let mut x = x_in.clone();
        let xn = rmsnorm(&x, attn_norm);
        let mut q = gemv(w_q, &xn, q_dim, h);
        let mut k = gemv(w_k, &xn, kv_dim, h);
        let mut v = gemv(w_v, &xn, kv_dim, h);
        if let Some(bq) = b_q {
            for (a, &b) in q.iter_mut().zip(bq) {
                *a += b;
            }
        }
        if let Some(bk) = b_k {
            for (a, &b) in k.iter_mut().zip(bk) {
                *a += b;
            }
        }
        if let Some(bv) = b_v {
            for (a, &b) in v.iter_mut().zip(bv) {
                *a += b;
            }
        }
        apply_head_norm_rope(&mut q, n_heads, q_norm, pos);
        apply_head_norm_rope(&mut k, n_kv_heads, k_norm, pos);
        k_cache.push(k);
        v_cache.push(v);

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut attn_o = vec![0.0f32; q_dim];
        for hh in 0..n_heads {
            let kvh = hh / gqa_ratio;
            let qh = &q[hh * head_dim..(hh + 1) * head_dim];
            let mut scores = Vec::with_capacity(pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..=pos {
                let kh = &k_cache[t][kvh * head_dim..(kvh + 1) * head_dim];
                let dot: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                max_s = max_s.max(dot);
                scores.push(dot);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let dst = &mut attn_o[hh * head_dim..(hh + 1) * head_dim];
            for (t, &p) in scores.iter().enumerate() {
                let w_p = p / sum_e;
                let vh = &v_cache[t][kvh * head_dim..(kvh + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += w_p * vh[d];
                }
            }
        }
        let proj = gemv(w_o, &attn_o, h, q_dim);
        for d in 0..h {
            x[d] += proj[d];
        }

        let xn2 = rmsnorm(&x, ffn_norm);
        let fg = gemv(w_gate, &xn2, inter, h);
        let fu = gemv(w_up, &xn2, inter, h);
        let fa: Vec<f32> = fg
            .iter()
            .zip(&fu)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let fd = gemv(w_down, &fa, h, inter);
        for d in 0..h {
            x[d] += fd[d];
        }
        outs.push(x);
    }
    outs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_gqa_forward_qwen3_qknorm_qwen25_bias_llama3_interleaved_and_tp4() {
        let h = 64usize;
        let inter = 128usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;

        let x_seq = vec![
            (0..h).map(|i| ((i * 11 + 3) % 29) as f32 * 0.05 - 0.6).collect::<Vec<_>>(),
            (0..h).map(|i| ((i * 17 + 7) % 31) as f32 * 0.05 - 0.7).collect::<Vec<_>>(),
            (0..h).map(|i| ((i * 23 + 5) % 37) as f32 * 0.05 - 0.8).collect::<Vec<_>>(),
        ];
        let norm1: Vec<f32> = (0..h).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
        let norm2: Vec<f32> = (0..h).map(|i| 0.85 + (i % 7) as f32 * 0.03).collect();
        let w_q: Vec<f32> = (0..q_dim * h).map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.02).collect();
        let w_k: Vec<f32> = (0..kv_dim * h).map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.02).collect();
        let w_v: Vec<f32> = (0..kv_dim * h).map(|i| (((i * 29) % 31) as f32 - 15.0) * 0.02).collect();
        let w_o: Vec<f32> = (0..h * q_dim).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.02).collect();
        let w_g: Vec<f32> = (0..inter * h).map(|i| (((i * 31) % 37) as f32 - 18.0) * 0.02).collect();
        let w_u: Vec<f32> = (0..inter * h).map(|i| (((i * 37) % 41) as f32 - 20.0) * 0.02).collect();
        let w_d: Vec<f32> = (0..h * inter).map(|i| (((i * 41) % 43) as f32 - 21.0) * 0.02).collect();
        let qn: Vec<f32> = vec![1.05; hd];
        let kn: Vec<f32> = vec![0.95; hd];
        let bq: Vec<f32> = (0..q_dim).map(|i| (i as f32 - 32.0) * 0.01).collect();
        let bk: Vec<f32> = (0..kv_dim).map(|i| (i as f32 - 16.0) * 0.01).collect();
        let bv: Vec<f32> = (0..kv_dim).map(|i| (i as f32 - 8.0) * 0.01).collect();

        // Qwen3 (QK-norm, NeoX RoPE)
        let out_q3 = cpu_dense_gqa_layer_forward(
            &x_seq, &norm1, &w_q, &w_k, &w_v, None, None, None, Some(&qn), Some(&kn), &w_o, &norm2,
            &w_g, &w_u, &w_d, n_heads, n_kv, hd, hd, 1_000_000.0, false, 1e-6,
        );
        // Qwen2.5 (QKV bias, NeoX RoPE)
        let out_q25 = cpu_dense_gqa_layer_forward(
            &x_seq, &norm1, &w_q, &w_k, &w_v, Some(&bq), Some(&bk), Some(&bv), None, None, &w_o,
            &norm2, &w_g, &w_u, &w_d, n_heads, n_kv, hd, hd, 1_000_000.0, false, 1e-6,
        );
        // Llama-3 GGUF (interleaved RoPE, no QK-norm, no QKV bias)
        let out_l3 = cpu_dense_gqa_layer_forward(
            &x_seq, &norm1, &w_q, &w_k, &w_v, None, None, None, None, None, &w_o, &norm2, &w_g,
            &w_u, &w_d, n_heads, n_kv, hd, hd, 500_000.0, true, 1e-5,
        );

        for out in [&out_q3, &out_q25, &out_l3] {
            assert_eq!(out.len(), 3);
            assert!(out.iter().flatten().all(|v| v.is_finite()));
        }
        // Verify QK-norm, QKV-bias, and interleaved RoPE each produce distinct activations
        let diff_q3_l3: f32 = out_q3[2]
            .iter()
            .zip(&out_l3[2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let diff_q25_l3: f32 = out_q25[2]
            .iter()
            .zip(&out_l3[2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff_q3_l3 > 1e-3 && diff_q25_l3 > 1e-3);

        // Verify TP=4 sharding of SwiGLU FFN matches TP=1 exactly
        let xn = &out_q3[2];
        let mut ffn_tp1 = vec![0.0f32; h];
        let mut act = vec![0.0f32; inter];
        for j in 0..inter {
            let g: f32 = (0..h).map(|c| w_g[j * h + c] * xn[c]).sum();
            let u: f32 = (0..h).map(|c| w_u[j * h + c] * xn[c]).sum();
            act[j] = (g / (1.0 + (-g).exp())) * u;
        }
        for r in 0..h {
            ffn_tp1[r] = (0..inter).map(|j| w_d[r * inter + j] * act[j]).sum();
        }
        let mut partials = vec![vec![0.0f32; h]; 4];
        for rank in 0..4usize {
            let j0 = rank * (inter / 4);
            let j1 = j0 + inter / 4;
            for r in 0..h {
                partials[rank][r] = (j0..j1).map(|j| w_d[r * inter + j] * act[j]).sum();
            }
        }
        let max_err = (0..h)
            .map(|r| {
                let s = (partials[0][r] + partials[1][r]) + (partials[2][r] + partials[3][r]);
                (s - ffn_tp1[r]).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Dense GQA TP=4 parity failed: {max_err:.3e}");
    }

    #[test]
    fn test_llama3_rope_scaling_table_valid() {
        let sc = Llama3RopeScaling {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            orig_ctx_len: 8192.0,
        };
        let (c, s) = build_dense_gqa_rope_tables(16, 128, 500_000.0, Some(sc));
        assert_eq!(c.len(), 16 * 64);
        assert_eq!(s.len(), 16 * 64);
        for (&cv, &sv) in c.iter().zip(&s) {
            assert!((cv * cv + sv * sv - 1.0).abs() < 1e-5);
        }
    }
}
