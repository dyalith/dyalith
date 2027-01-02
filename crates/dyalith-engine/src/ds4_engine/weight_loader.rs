use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use dyalith_brain::brain_store::{now_unix_secs, sha256_bytes, sha256_hex};
use dyalith_runtime::multi_volta::{
    AllReduceHub, EXP_IQ2_W_BYTES, EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES, UploadedKernel,
    VramArena, upload_vram_chunked,
};
use dyalith_config::maya_config::{resolve_dspark_q2_enabled, resolve_dspark_vram_experts_schedule};
use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
use dyalith_hal_nvrm::volta_dev::{BatchOp, BatchStep, VoltaDevice};
use dyalith_isa_sm70::mxfp4_sm70::quantize_mxfp4_matrix_to_q2;
use dyalith_kv::kv_store::{
    HEAD_DIM, INDEX_HEAD_DIM, NUM_BACKBONE_LAYERS, NUM_MTP_LAYERS, is_index_source_layer,
    is_kv_source_layer, layer_compress_ratio,
};
use dyalith_spec::expert_layout::{EXP_Q2_S1_BYTES, EXP_Q2_S2_BYTES, EXP_Q2_W1_BYTES, EXP_Q2_W2_BYTES};
use dyalith_tokenizer::ds4_tokenizer::{ENGRAM_HASH_COLS, ENGRAM_HEAD_DIM};
use dyalith_formats::gguf::{
    convert_f32_to_bf16, convert_q8_0_to_bf16, convert_q8_0_to_fp8_block32, dequant_q8_0_row,
};
use dyalith_formats::safetensors::{SafeTensorsSet, StDtype, bf16_to_f32, f32_to_bf16};

use super::constants::{
    ds4_dspark_expert_shard, ds4_engram_shard, ds4_group_shard, ds4_head_shard,
    ds4_index_head_shard, ds4_sh_inter_shard, ds4_vocab_shard,
    DSPARK_EXPERTS, DSPARK_MARKOV_RANK, DSPARK_TOP_K, HC_MULT, HIDDEN_DIM, MOE_INTER,
    N_ROUTED_EXPERTS, O_GROUPS, O_LORA_RANK, Q_LORA_RANK,
};

#[inline]
pub(super) fn pu64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
#[inline]
pub(super) fn pu32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
#[inline]
pub(super) fn pf32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}
#[inline]
pub(super) fn f32_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
#[inline]
pub(super) fn u32_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
#[inline]
pub(super) fn i32_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
#[inline]
pub(super) fn u16_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

/// Extract a RowParallel column slice `[N, K_loc]` from an FP8 `[N, K]` tensor + its `[N/32, K/32]` UE8M0 scales.
fn slice_fp8_cols(
    w: &[u8],
    s: &[u8],
    n: usize,
    k: usize,
    col_start: usize,
    col_len: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut w_out = vec![0u8; n * col_len];
    for r in 0..n {
        let src = &w[r * k + col_start..r * k + col_start + col_len];
        w_out[r * col_len..(r + 1) * col_len].copy_from_slice(src);
    }
    let sn = n / 32;
    let sk = k / 32;
    let sc0 = col_start / 32;
    let scl = col_len / 32;
    let mut s_out = vec![0u8; sn * scl];
    for r in 0..sn {
        let src = &s[r * sk + sc0..r * sk + sc0 + scl];
        s_out[r * scl..(r + 1) * scl].copy_from_slice(src);
    }
    (w_out, s_out)
}

/// Upload a byte slice into the GPU's single huge-page `VramArena` (`0` UVM ioctls per tensor!).
pub(super) fn alloc_up(arena: &mut VramArena, dev: &mut VoltaDevice, stg_id: usize, data: &[u8]) -> Result<u64, String> {
    arena.alloc_up(dev, stg_id, data)
}

/// Load a 1D or row-sliced 2D tensor as contiguous `BF16` bytes, transparently converting
/// `F32 -> BF16` or `Q8_0 -> BF16` (in parallel across `pool`!) when running `Maya-S` bundles.
pub(super) fn load_bf16_rows(
    set: &SafeTensorsSet,
    name: &str,
    row_start: usize,
    row_count: usize,
    k: usize,
    pool: &SharedCpuMoePool,
    rank: usize,
) -> Result<Vec<u8>, String> {
    let (info, raw) = set.bytes(name)?;
    match info.dtype {
        StDtype::BF16 => {
            let b0 = row_start * k * 2;
            let b1 = (row_start + row_count) * k * 2;
            Ok(raw[b0..b1].to_vec())
        }
        StDtype::F32 => {
            let b0 = row_start * k * 4;
            let b1 = (row_start + row_count) * k * 4;
            Ok(convert_f32_to_bf16(&raw[b0..b1]))
        }
        StDtype::Q8_0 => {
            let row_q8 = (k / 32) * 34;
            let src = &raw[row_start * row_q8..(row_start + row_count) * row_q8];
            if row_count >= 128 {
                let mut out = vec![0u8; row_count * k * 2];
                let src_addr = src.as_ptr() as usize;
                let dst_addr = out.as_mut_ptr() as usize;
                pool.parallel_for(rank, row_count, 64, |lo, hi| {
                    let s = unsafe { std::slice::from_raw_parts((src_addr as *const u8).add(lo * row_q8), (hi - lo) * row_q8) };
                    let conv = convert_q8_0_to_bf16(s, hi - lo, k);
                    unsafe {
                        std::ptr::copy_nonoverlapping(conv.as_ptr(), (dst_addr as *mut u8).add(lo * k * 2), conv.len());
                    }
                });
                Ok(out)
            } else {
                Ok(convert_q8_0_to_bf16(src, row_count, k))
            }
        }
        other => Err(format!("load_bf16_rows({name}): unsupported dtype {other:?}")),
    }
}

/// Load a row-sliced `[row_count, k]` matrix as native DeepSeek `FP8 E4M3FN + UE8M0 32×32`,
/// transparently converting `Maya-S` `Q8_0` blocks in parallel across `pool` on load!
fn load_fp8_rows(
    set: &SafeTensorsSet,
    weight_name: &str,
    row_start: usize,
    row_count: usize,
    k: usize,
    pool: &SharedCpuMoePool,
    rank: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let (info, raw) = set.bytes(weight_name)?;
    match info.dtype {
        StDtype::F8E4M3 => {
            let scale_name = weight_name
                .strip_suffix(".weight")
                .map(|p| format!("{p}.scale"))
                .ok_or_else(|| format!("expected .weight suffix on {weight_name}"))?;
            let s_all = set.bytes(&scale_name)?.1;
            let w_sl = raw[row_start * k..(row_start + row_count) * k].to_vec();
            let sk = k / 32;
            let s_sl = s_all[(row_start / 32) * sk..((row_start + row_count) / 32) * sk].to_vec();
            Ok((w_sl, s_sl))
        }
        StDtype::Q8_0 => {
            let row_q8 = (k / 32) * 34;
            let src = &raw[row_start * row_q8..(row_start + row_count) * row_q8];
            let nb = row_count / 32;
            let kb = k / 32;
            if nb >= 8 {
                let mut w_out = vec![0u8; row_count * k];
                let mut s_out = vec![0u8; nb * kb];
                let src_addr = src.as_ptr() as usize;
                let w_addr = w_out.as_mut_ptr() as usize;
                let s_addr = s_out.as_mut_ptr() as usize;
                pool.parallel_for(rank, nb, 2, |b0, b1| {
                    let r0 = b0 * 32;
                    let nr = (b1 - b0) * 32;
                    let sub = unsafe { std::slice::from_raw_parts((src_addr as *const u8).add(r0 * row_q8), nr * row_q8) };
                    let (cw, cs) = convert_q8_0_to_fp8_block32(sub, nr, k);
                    unsafe {
                        std::ptr::copy_nonoverlapping(cw.as_ptr(), (w_addr as *mut u8).add(r0 * k), cw.len());
                        std::ptr::copy_nonoverlapping(cs.as_ptr(), (s_addr as *mut u8).add(b0 * kb), cs.len());
                    }
                });
                Ok((w_out, s_out))
            } else {
                Ok(convert_q8_0_to_fp8_block32(src, row_count, k))
            }
        }
        other => Err(format!("load_fp8_rows({weight_name}): unsupported dtype {other:?}")),
    }
}

/// Load a column-sliced `[n, col_len]` RowParallel matrix as native DeepSeek `FP8 E4M3FN + UE8M0 32×32`,
/// converting ONLY this rank's `col_len` slice when running `Maya-S` `Q8_0`!
#[allow(clippy::too_many_arguments)]
fn load_fp8_cols(
    set: &SafeTensorsSet,
    weight_name: &str,
    n: usize,
    k_total: usize,
    col_start: usize,
    col_len: usize,
    pool: &SharedCpuMoePool,
    rank: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let (info, raw) = set.bytes(weight_name)?;
    match info.dtype {
        StDtype::F8E4M3 => {
            let scale_name = weight_name
                .strip_suffix(".weight")
                .map(|p| format!("{p}.scale"))
                .ok_or_else(|| format!("expected .weight suffix on {weight_name}"))?;
            let s_all = set.bytes(&scale_name)?.1;
            Ok(slice_fp8_cols(raw, s_all, n, k_total, col_start, col_len))
        }
        StDtype::Q8_0 => {
            let row_q8_full = (k_total / 32) * 34;
            let row_q8_loc = (col_len / 32) * 34;
            let col_b0 = (col_start / 32) * 34;
            let nb = n / 32;
            let kb = col_len / 32;
            let mut w_out = vec![0u8; n * col_len];
            let mut s_out = vec![0u8; nb * kb];
            let raw_addr = raw.as_ptr() as usize;
            let w_addr = w_out.as_mut_ptr() as usize;
            let s_addr = s_out.as_mut_ptr() as usize;
            pool.parallel_for(rank, nb, 2, |b0, b1| {
                let nr = (b1 - b0) * 32;
                let mut q8_chunk = vec![0u8; nr * row_q8_loc];
                for rr in 0..nr {
                    let g_row = b0 * 32 + rr;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (raw_addr as *const u8).add(g_row * row_q8_full + col_b0),
                            q8_chunk.as_mut_ptr().add(rr * row_q8_loc),
                            row_q8_loc,
                        );
                    }
                }
                let (cw, cs) = convert_q8_0_to_fp8_block32(&q8_chunk, nr, col_len);
                unsafe {
                    std::ptr::copy_nonoverlapping(cw.as_ptr(), (w_addr as *mut u8).add((b0 * 32) * col_len), cw.len());
                    std::ptr::copy_nonoverlapping(cs.as_ptr(), (s_addr as *mut u8).add(b0 * kb), cs.len());
                }
            });
            Ok((w_out, s_out))
        }
        other => Err(format!("load_fp8_cols({weight_name}): unsupported dtype {other:?}")),
    }
}

/// Extract `embed.weight[tid]` directly into `out_f32[0..HIDDEN_DIM]` (supports BOTH `BF16` and `Maya-S` `Q8_0`!).
#[inline]
pub(super) fn embed_row_to_f32(info: &dyalith_formats::safetensors::TensorInfo, emb_b: &[u8], tid: usize, out: &mut [f32]) {
    match info.dtype {
        StDtype::BF16 => {
            let row_off = tid * HIDDEN_DIM * 2;
            let row_bytes = &emb_b[row_off..row_off + HIDDEN_DIM * 2];
            for d in 0..HIDDEN_DIM {
                out[d] = bf16_to_f32(u16::from_le_bytes([row_bytes[d * 2], row_bytes[d * 2 + 1]]));
            }
        }
        StDtype::Q8_0 => {
            let row_bytes = (HIDDEN_DIM / 32) * 34;
            let row_off = tid * row_bytes;
            dequant_q8_0_row(&emb_b[row_off..row_off + row_bytes], out);
        }
        other => panic!("unsupported embed.weight dtype {other:?}"),
    }
}

/// Extract `embed.weight[tid]` into `out_bf16[0..HIDDEN_DIM*2]` bytes (parallel prefill path!).
#[inline]
pub(super) fn embed_row_to_bf16_bytes(dtype: StDtype, emb_b: &[u8], tid: usize, out_bytes: &mut [u8]) {
    match dtype {
        StDtype::BF16 => {
            let row_off = tid * HIDDEN_DIM * 2;
            out_bytes.copy_from_slice(&emb_b[row_off..row_off + HIDDEN_DIM * 2]);
        }
        StDtype::Q8_0 => {
            let row_bytes = (HIDDEN_DIM / 32) * 34;
            let row_off = tid * row_bytes;
            let mut tmp = [0.0f32; HIDDEN_DIM];
            dequant_q8_0_row(&emb_b[row_off..row_off + row_bytes], &mut tmp);
            for d in 0..HIDDEN_DIM {
                let bf = f32_to_bf16(tmp[d]).to_le_bytes();
                out_bytes[2 * d] = bf[0];
                out_bytes[2 * d + 1] = bf[1];
            }
        }
        other => panic!("unsupported embed.weight dtype {other:?}"),
    }
}

/// Command item inside `CmdList`: compute op or GPU-side hardware P2P sync step.
pub(super) enum CmdItem {
    Op(UploadedKernel, (u32, u16, u16), Vec<u8>, bool),
    SysMembar,
    SemRelease(u64, u32),
    SemAcquireGeq(u64, u32),
    InvalidateL1,
}

/// Batch command builder owning param buffers so `BatchOp`/`BatchStep` references stay valid until `exec()`.
pub(super) struct CmdList {
    pub(super) items: Vec<CmdItem>,
    pub(super) op_count: usize,
    has_sync: bool,
    pub total_launches: u64,
    pub total_wfis: u64,
    pub total_flushes: u64,
}

impl CmdList {
    pub(super) fn new() -> Self {
        Self {
            items: Vec::with_capacity(64),
            op_count: 0,
            has_sync: false,
            total_launches: 0,
            total_wfis: 0,
            total_flushes: 0,
        }
    }
    pub(super) fn reset_stats(&mut self) {
        self.total_launches = 0;
        self.total_wfis = 0;
        self.total_flushes = 0;
    }
    pub(super) fn clear(&mut self) {
        self.items.clear();
        self.op_count = 0;
        self.has_sync = false;
    }
    pub(super) fn push(&mut self, k: &UploadedKernel, grid: (u32, u16, u16), params: Vec<u8>, wait_before: bool) {
        self.items.push(CmdItem::Op(k.clone(), grid, params, wait_before));
        self.op_count += 1;
        self.total_launches += 1;
        if wait_before {
            self.total_wfis += 1;
        }
    }
    pub(super) fn push_sys_membar(&mut self) {
        self.items.push(CmdItem::SysMembar);
        self.has_sync = true;
    }
    pub(super) fn push_sem_release(&mut self, va: u64, val: u32) {
        self.items.push(CmdItem::SemRelease(va, val));
        self.has_sync = true;
    }
    pub(super) fn push_sem_acquire_geq(&mut self, va: u64, val: u32) {
        self.items.push(CmdItem::SemAcquireGeq(va, val));
        self.has_sync = true;
    }
    pub(super) fn push_invalidate_l1(&mut self) {
        self.items.push(CmdItem::InvalidateL1);
        self.has_sync = true;
    }
    fn build_steps(&self) -> Vec<BatchStep<'_>> {
        self.items
            .iter()
            .map(|it| match it {
                CmdItem::Op(k, g, p, wb) => BatchStep::Op(k.op(*g, p, *wb)),
                CmdItem::SysMembar => BatchStep::SysMembar,
                CmdItem::SemRelease(va, val) => BatchStep::SemRelease { va: *va, val: *val },
                CmdItem::SemAcquireGeq(va, val) => BatchStep::SemAcquireGeq { va: *va, val: *val },
                CmdItem::InvalidateL1 => BatchStep::InvalidateL1,
            })
            .collect()
    }
    pub(super) fn exec(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        if self.items.is_empty() {
            return Ok(());
        }
        self.total_flushes += 1;
        if self.has_sync {
            assert!(self.op_count <= 960, "P2P sync CmdList op_count={} > 960", self.op_count);
            let steps = self.build_steps();
            let res = dev.launch_steps_fast(&steps);
            self.clear();
            return res;
        }
        let trace = std::env::var_os("VOLTA_TRACE_SYNC").is_some();
        if trace {
            for (idx, it) in self.items.iter().enumerate() {
                if let CmdItem::Op(k, g, p, wb) = it {
                    let op = k.op(*g, p, true);
                    if let Err(e) = dev.launch_batch_fast(&[op]) {
                        return Err(format!(
                            "{e} [TRACE op={idx}/{} name={} grid={:?} plen={} wb={wb}]",
                            self.items.len(),
                            k.name,
                            g,
                            p.len(),
                        ));
                    }
                }
            }
            self.clear();
            return Ok(());
        }
        // Launch in chunks of <= 960 ops (VoltaDevice BATCH_MAX_OPS = 1024)
        for chunk in self.items.chunks(960) {
            let ops: Vec<BatchOp<'_>> = chunk
                .iter()
                .filter_map(|it| match it {
                    CmdItem::Op(k, g, p, wb) => Some(k.op(*g, p, *wb)),
                    _ => None,
                })
                .collect();
            if let Err(e) = dev.launch_batch_fast(&ops) {
                let summary: Vec<String> = chunk
                    .iter()
                    .enumerate()
                    .filter_map(|(i, it)| match it {
                        CmdItem::Op(k, g, p, wb) => Some(format!("{i}:{}({:?},p={},wb={})", k.name, g, p.len(), *wb as u8)),
                        _ => None,
                    })
                    .collect();
                return Err(format!("{e} | batch[{}]: {}", chunk.len(), summary.join(", ")));
            }
        }
        self.clear();
        Ok(())
    }

    /// Launch queued GPU ops asynchronously (returning completion token for `dev.compute_wait`)
    /// so the NUMA-pinned AVX-512 CPU cold-expert pool executes 100% CONCURRENTLY with the GPU!
    pub(super) fn kick_async(&mut self, dev: &mut VoltaDevice) -> Result<Option<u32>, String> {
        if self.items.is_empty() {
            return Ok(None);
        }
        self.total_flushes += 1;
        if self.has_sync {
            assert!(self.op_count <= 960, "P2P sync CmdList op_count={} > 960", self.op_count);
            let steps = self.build_steps();
            let sem = dev.launch_steps_fast_async(&steps);
            self.clear();
            return Ok(Some(sem));
        }
        if std::env::var_os("VOLTA_TRACE_SYNC").is_some() {
            let n_items = self.items.len();
            for (idx, it) in self.items.iter().enumerate() {
                if let CmdItem::Op(k, g, p, wb) = it {
                    let op = k.op(*g, p, true);
                    if let Err(e) = dev.launch_batch_fast(&[op]) {
                        let mut phex = String::new();
                        for off in (0..p.len()).step_by(8) {
                            if off + 8 <= p.len() {
                                let v = u64::from_le_bytes(p[off..off + 8].try_into().unwrap());
                                let tag = if v >= 0x10_0000_0000 {
                                    format!(" [{}]", dev.describe_va(v, 4))
                                } else {
                                    String::new()
                                };
                                phex.push_str(&format!(" +0x{:02x}=0x{:x}{tag}", 0x160 + off, v));
                            }
                        }
                        let msg = format!(
                            "{e} [TRACE-ASYNC op={idx}/{n_items} name={} grid={:?} plen={} wb={wb}{phex}]",
                            k.name,
                            g,
                            p.len(),
                        );
                        self.clear();
                        return Err(msg);
                    }
                }
            }
            self.clear();
            return Ok(None);
        }
        let n_chunks = (self.items.len() + 959) / 960;
        let mut last_sem = None;
        for (ci, chunk) in self.items.chunks(960).enumerate() {
            let ops: Vec<BatchOp<'_>> = chunk
                .iter()
                .filter_map(|it| match it {
                    CmdItem::Op(k, g, p, wb) => Some(k.op(*g, p, *wb)),
                    _ => None,
                })
                .collect();
            if ci + 1 < n_chunks {
                dev.launch_batch_fast(&ops)?;
            } else {
                last_sem = Some(dev.launch_batch_fast_async(&ops));
            }
        }
        self.clear();
        Ok(last_sem)
    }
}

// ============================================================================
// GPU-Resident Weight Descriptors (Per-Rank Sharded)
// ============================================================================

pub(super) struct CompressorWeightsGpu {
    pub(super) ratio: usize,
    pub(super) wkv: u64,          // BF16 [512, 5120]
    pub(super) wgate: Option<u64>, // BF16 [512, 5120] (ratio == 2 only)
    pub(super) norm: u64,         // BF16 [512]
}

pub(super) struct IndexerWeightsGpu {
    pub(super) wq_b_w: u64,     // FP8 [4096/tp, 1280]
    pub(super) wq_b_s: u64,     // UE8M0
    pub(super) weights_proj: u64, // BF16 [32/tp, 5120]
    pub(super) wk: Option<u64>,     // BF16 [128, 512] (kv_source_layers only)
    pub(super) k_norm: Option<u64>, // BF16 [128]
}

pub(super) struct EngramWeightsGpu {
    pub(super) engram_idx: usize, // 0 for layer 1, 1 for layer 14
    pub(super) wkv_w: u64,        // FP8 [25600/tp, 6144]
    pub(super) wkv_s: u64,        // UE8M0 [800/tp, 192]
    pub(super) q_weight: u64,     // BF16 [4, 5120]
    pub(super) k_weight: u64,     // BF16 [4, 5120]
}

pub(super) struct LayerWeightsGpu {
    pub(super) layer_id: usize,
    pub(super) hc_attn_fn: u64,
    pub(super) hc_attn_sc: u64,
    pub(super) hc_attn_bs: u64,
    pub(super) hc_ffn_fn: u64,
    pub(super) hc_ffn_sc: u64,
    pub(super) hc_ffn_bs: u64,
    pub(super) attn_norm: u64,
    pub(super) q_norm: u64,
    pub(super) kv_norm: u64,
    pub(super) ffn_norm: u64,
    pub(super) attn_sink: u64, // F32 [64/tp]
    pub(super) wq_a_w: u64,
    pub(super) wq_a_s: u64,
    pub(super) wq_b_w: u64, // FP8 [32768/tp, 1280]
    pub(super) wq_b_s: u64,
    pub(super) wkv_w: u64,
    pub(super) wkv_s: u64,
    pub(super) wo_a_w: u64, // FP8 [(8/tp)*1024, 4096]
    pub(super) wo_a_s: u64,
    pub(super) wo_b_w: u64, // FP8 [5120, 8192/tp]
    pub(super) wo_b_s: u64,
    pub(super) gate_w: u64, // BF16 [E, 5120]
    pub(super) gate_b: u64, // F32 [E]
    pub(super) sh_w1_w: u64, // FP8 [2304/tp, 5120]
    pub(super) sh_w1_s: u64,
    pub(super) sh_w3_w: u64, // FP8 [2304/tp, 5120]
    pub(super) sh_w3_s: u64,
    pub(super) sh_w2_w: u64, // FP8 [5120, 2304/tp]
    pub(super) sh_w2_s: u64,
    pub(super) compressor: Option<CompressorWeightsGpu>,
    pub(super) indexer: Option<IndexerWeightsGpu>,
    pub(super) engram: Option<EngramWeightsGpu>,
}

/// Pinned host-RAM copy of a cold `DSpark` (`mtp.0..2`) MXFP4 expert for 100% bit-exact AVX-512 execution
/// when `VOLTA_DSPARK_VRAM_EXPERTS < 128` (default `96/128` = `288/384` matching `PLI V-4` -> `+415 MiB/GPU = +96`
/// exact main-model expert slots/GPU with ZERO target or draft quality loss!).
pub(super) struct DSparkColdExpertRam {
    pub(super) w1: Vec<u8>,
    pub(super) s1: Vec<u8>,
    pub(super) w3: Vec<u8>,
    pub(super) s3: Vec<u8>,
    pub(super) w2: Vec<u8>,
    pub(super) s2: Vec<u8>,
}

/// Deterministic rank-local hot-subset selector for `DSpark` (`mtp.0..2`) experts using exact `gate.weight`
/// row L2 norm (`||W_gate[e]||_2` descending, lowest `eid` tie-break): returns `is_hot[loc_i]` with exactly
/// `hot_loc` `true` entries!
pub fn select_hot_dspark_local_experts(
    gate_w_bf16: &[u8],
    e_start: usize,
    e_loc: usize,
    hot_loc: usize,
) -> Vec<bool> {
    let mut is_hot = vec![false; e_loc];
    if hot_loc >= e_loc {
        is_hot.fill(true);
        return is_hot;
    }
    let row_bytes = HIDDEN_DIM * 2;
    let mut scored: Vec<(usize, f64)> = (0..e_loc)
        .map(|loc_i| {
            let eid = e_start + loc_i;
            let off = eid * row_bytes;
            let norm2 = if off + row_bytes <= gate_w_bf16.len() {
                let mut acc = 0.0f64;
                for c in 0..HIDDEN_DIM {
                    let b0 = gate_w_bf16[off + c * 2];
                    let b1 = gate_w_bf16[off + c * 2 + 1];
                    let v = bf16_to_f32(u16::from_le_bytes([b0, b1])) as f64;
                    acc += v * v;
                }
                acc
            } else {
                0.0
            };
            (loc_i, norm2)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(loc_i, _) in scored.iter().take(hot_loc) {
        is_hot[loc_i] = true;
    }
    is_hot
}

/// PR #34 Pillar 4 (`OBS-21`): Mask DSpark (`mtp.0..2`) router strictly to VRAM-resident `96/64/32` `Q2`
/// experts (`VOLTA_DSPARK_VRAM_ONLY=0` opt-out restores exact AVX-512 CPU fallback on cold DSpark experts).
/// Zero target quality loss (target model `L0..39` verifies 100% losslessly!) while eliminating `~4–6 ms/step`
/// of Xeon CPU draft latency AND saving `415 MiB/GPU` (`1.66 GiB`) of cold host RAM!
pub fn resolve_dspark_vram_only_enabled(is_iq2: bool) -> bool {
    !is_iq2 && std::env::var("VOLTA_DSPARK_VRAM_ONLY").map(|v| v != "0").unwrap_or(true)
}

/// Mask `mtp.{s}.ffn.gate.bias` (`[DSPARK_EXPERTS]` FP32) to `-1e9` for every global non-resident expert
/// so `gate_topk` naturally fills ALL `DSPARK_TOP_K` slots with VRAM-resident experts at `0.00 ms` extra cost!
pub fn mask_dspark_gate_bias_for_vram_only(bias_f32: &mut [f32], is_hot_global: &[bool]) {
    let n = bias_f32.len().min(is_hot_global.len());
    for i in 0..n {
        if !is_hot_global[i] {
            bias_f32[i] = -1.0e9f32;
        }
    }
}

/// PR #34 Pillar 4: Deterministic SHA-256 verified on-disk cache format `"VTQ2DSP1"` for pre-quantized
/// `Q2` DSpark experts (cuts `load_dspark_mtp` warm boot from `59.8 s` to `< 1.5 s`!).
pub const Q2_DSPARK_CACHE_MAGIC: &[u8; 8] = b"VTQ2DSP1";
pub const Q2_DSPARK_CACHE_VERSION: u32 = 1;
pub const Q2_DSPARK_CACHE_HEADER_BYTES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q2DsparkStageBlob {
    pub hot_eids: Vec<u16>,
    pub qw1: Vec<u8>,
    pub qs1: Vec<u8>,
    pub qw3: Vec<u8>,
    pub qs3: Vec<u8>,
    pub qw2: Vec<u8>,
    pub qs2: Vec<u8>,
}

/// Compute a deterministic SHA-256 cache filename key from sorted `(shard_name, file_len, mtime_secs)`,
/// rank/tp, `dspark_sched`, and `Q2` byte layout constants.
pub fn compute_q2_dspark_cache_key(
    mtp_shards: &[(String, u64, u64)],
    rank: usize,
    tp: usize,
    dspark_sched: [usize; NUM_MTP_LAYERS],
) -> String {
    let mut sorted = mtp_shards.to_vec();
    sorted.sort();
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(Q2_DSPARK_CACHE_MAGIC);
    buf.extend_from_slice(&Q2_DSPARK_CACHE_VERSION.to_le_bytes());
    buf.extend_from_slice(&(rank as u32).to_le_bytes());
    buf.extend_from_slice(&(tp as u32).to_le_bytes());
    for &s in &dspark_sched {
        buf.extend_from_slice(&(s as u32).to_le_bytes());
    }
    for &sz in &[EXP_Q2_W1_BYTES, EXP_Q2_S1_BYTES, EXP_Q2_W2_BYTES, EXP_Q2_S2_BYTES] {
        buf.extend_from_slice(&(sz as u64).to_le_bytes());
    }
    for (name, len, mtime) in &sorted {
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&mtime.to_le_bytes());
    }
    let hex = sha256_hex(&sha256_bytes(&buf));
    format!("q2_dspark_r{rank}_tp{tp}_{}.vtq2", &hex[..16])
}

pub fn encode_q2_dspark_cache(
    rank: usize,
    tp: usize,
    stages: &[Q2DsparkStageBlob; NUM_MTP_LAYERS],
) -> Vec<u8> {
    let payload_len: usize = stages
        .iter()
        .map(|st| {
            st.hot_eids.len() * 2
                + st.qw1.len()
                + st.qs1.len()
                + st.qw3.len()
                + st.qs3.len()
                + st.qw2.len()
                + st.qs2.len()
        })
        .sum();
    let mut out = Vec::with_capacity(Q2_DSPARK_CACHE_HEADER_BYTES + payload_len);
    out.resize(Q2_DSPARK_CACHE_HEADER_BYTES, 0u8);
    for st in stages {
        for &eid in &st.hot_eids {
            out.extend_from_slice(&eid.to_le_bytes());
        }
        out.extend_from_slice(&st.qw1);
        out.extend_from_slice(&st.qs1);
        out.extend_from_slice(&st.qw3);
        out.extend_from_slice(&st.qs3);
        out.extend_from_slice(&st.qw2);
        out.extend_from_slice(&st.qs2);
    }
    let digest = sha256_bytes(&out[Q2_DSPARK_CACHE_HEADER_BYTES..]);
    out[0..8].copy_from_slice(Q2_DSPARK_CACHE_MAGIC);
    out[8..12].copy_from_slice(&Q2_DSPARK_CACHE_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&(rank as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(tp as u32).to_le_bytes());
    for s in 0..NUM_MTP_LAYERS {
        out[20 + s * 4..24 + s * 4].copy_from_slice(&(stages[s].hot_eids.len() as u32).to_le_bytes());
    }
    out[32..64].copy_from_slice(&digest);
    out
}

pub fn decode_q2_dspark_cache_verified(
    bytes: &[u8],
    expected_rank: usize,
    expected_tp: usize,
    expected_hot_eids: &[Vec<u16>; NUM_MTP_LAYERS],
    w1_sz: usize,
    s1_sz: usize,
    w2_sz: usize,
    s2_sz: usize,
) -> Result<[Q2DsparkStageBlob; NUM_MTP_LAYERS], String> {
    if bytes.len() < Q2_DSPARK_CACHE_HEADER_BYTES {
        return Err("q2 cache truncated header".to_string());
    }
    if &bytes[0..8] != Q2_DSPARK_CACHE_MAGIC {
        return Err("q2 cache bad magic".to_string());
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if ver != Q2_DSPARK_CACHE_VERSION {
        return Err(format!("q2 cache unsupported version {ver}"));
    }
    let rank = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let tp = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    if rank != expected_rank || tp != expected_tp {
        return Err(format!(
            "q2 cache rank/tp mismatch: got ({rank},{tp}), expected ({expected_rank},{expected_tp})"
        ));
    }
    let mut expected_payload = 0usize;
    for s in 0..NUM_MTP_LAYERS {
        let cnt = u32::from_le_bytes(bytes[20 + s * 4..24 + s * 4].try_into().unwrap()) as usize;
        if cnt != expected_hot_eids[s].len() {
            return Err(format!(
                "q2 cache stage {s} hot_loc mismatch: got {cnt}, expected {}",
                expected_hot_eids[s].len()
            ));
        }
        expected_payload += cnt * (2 + 2 * w1_sz + 2 * s1_sz + w2_sz + s2_sz);
    }
    let payload = &bytes[Q2_DSPARK_CACHE_HEADER_BYTES..];
    if payload.len() != expected_payload {
        return Err(format!(
            "q2 cache payload length mismatch: got {}, expected {expected_payload}",
            payload.len()
        ));
    }
    let got_sha = sha256_bytes(payload);
    if got_sha[..] != bytes[32..64] {
        return Err("q2 cache SHA-256 checksum mismatch".to_string());
    }
    let mut off = 0usize;
    let mut out_vec: Vec<Q2DsparkStageBlob> = Vec::with_capacity(NUM_MTP_LAYERS);
    for s in 0..NUM_MTP_LAYERS {
        let cnt = expected_hot_eids[s].len();
        let mut hot_eids = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            hot_eids.push(u16::from_le_bytes([payload[off], payload[off + 1]]));
            off += 2;
        }
        if hot_eids != expected_hot_eids[s] {
            return Err(format!("q2 cache stage {s} hot_eids mismatch"));
        }
        let take = |off: &mut usize, n: usize| -> Vec<u8> {
            let v = payload[*off..*off + n].to_vec();
            *off += n;
            v
        };
        let qw1 = take(&mut off, cnt * w1_sz);
        let qs1 = take(&mut off, cnt * s1_sz);
        let qw3 = take(&mut off, cnt * w1_sz);
        let qs3 = take(&mut off, cnt * s1_sz);
        let qw2 = take(&mut off, cnt * w2_sz);
        let qs2 = take(&mut off, cnt * s2_sz);
        out_vec.push(Q2DsparkStageBlob {
            hot_eids,
            qw1,
            qs1,
            qw3,
            qs3,
            qw2,
            qs2,
        });
    }
    out_vec
        .try_into()
        .map_err(|_| "q2 cache stage count mismatch".to_string())
}

pub fn save_q2_dspark_cache_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all({}): {e}", parent.display()))?;
    }
    let tmp_name = format!(
        "{}.tmp.{}.{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("q2cache"),
        std::process::id(),
        now_unix_secs()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("create({}): {e}", tmp_path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("write({}): {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync({}): {e}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename({} -> {}): {e}", tmp_path.display(), path.display()))
}

fn resolve_q2_dspark_cache_path(
    set: &SafeTensorsSet,
    rank: usize,
    tp: usize,
    dspark_sched: [usize; NUM_MTP_LAYERS],
) -> Option<std::path::PathBuf> {
    let dir = match std::env::var("VOLTA_Q2_CACHE_DIR") {
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") {
                return None;
            }
            std::path::PathBuf::from(t)
        }
        Err(_) => {
            let home = std::env::var("HOME").ok()?;
            std::path::PathBuf::from(home).join(".cache").join("volta-tc-nocuda").join("q2_dspark")
        }
    };
    let mut shard_idxs: Vec<usize> = set
        .tensors
        .iter()
        .filter(|(k, _)| k.starts_with("mtp."))
        .map(|(_, info)| info.shard_idx)
        .collect();
    shard_idxs.sort_unstable();
    shard_idxs.dedup();
    let mut mtp_shards: Vec<(String, u64, u64)> = Vec::with_capacity(shard_idxs.len());
    for sidx in shard_idxs {
        let Some(sh) = set.shards.get(sidx) else {
            continue;
        };
        let canon = std::fs::canonicalize(&sh.path)
            .unwrap_or_else(|_| sh.path.clone())
            .to_string_lossy()
            .into_owned();
        let meta = std::fs::metadata(&sh.path).ok();
        let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        mtp_shards.push((canon, len, mtime));
    }
    if mtp_shards.is_empty() {
        return None;
    }
    let fname = compute_q2_dspark_cache_key(&mtp_shards, rank, tp, dspark_sched);
    Some(dir.join(fname))
}

pub(super) struct DSparkMtpGpu {
    pub(super) main_proj_w: u64, // FP8 [5120, 15360]
    pub(super) main_proj_s: u64,
    pub(super) main_norm: u64,   // BF16 [5120]
    pub(super) layers: Vec<LayerWeightsGpu>, // 3 MTP layers (`mtp.0..2`)
    /// PR #33 Pillar 2B: Asymmetric per-stage VRAM-resident local experts (`[24, 16, 8]` on `TP=4` = `96/64/32`!).
    pub(super) hot_loc: [usize; NUM_MTP_LAYERS],
    /// PR #33 Pillar 2B: Compact `Q2` (`2.5 bpw`, `10.55 MiB`/expert) VRAM storage for hot DSpark experts!
    pub(super) use_q2: bool,
    /// PR #34 Pillar 4 (`OBS-21`): VRAM-only masked DSpark router (0 cold Xeon CPU draft fallback!).
    pub(super) vram_only: bool,
    /// Permanent VRAM-resident hot experts for each MTP layer (`hot_loc[s]` local experts each!)
    pub(super) exp_w1: [u64; NUM_MTP_LAYERS],
    pub(super) exp_s1: [u64; NUM_MTP_LAYERS],
    pub(super) exp_w3: [u64; NUM_MTP_LAYERS],
    pub(super) exp_s3: [u64; NUM_MTP_LAYERS],
    pub(super) exp_w2: [u64; NUM_MTP_LAYERS],
    pub(super) exp_s2: [u64; NUM_MTP_LAYERS],
    /// Global expert ID (`0..128`) -> VRAM slot (`0..hot_loc`) or `u32::MAX` if pinned in cold host RAM!
    pub(super) vram_slot: [[u32; DSPARK_EXPERTS]; NUM_MTP_LAYERS],
    /// Global expert ID (`0..128`) -> index into `cold_ram[s]` or `u16::MAX` if VRAM-resident!
    pub(super) cold_ram_idx: [[u16; DSPARK_EXPERTS]; NUM_MTP_LAYERS],
    /// Pinned host-RAM cold DSpark experts (`<= 8/layer/GPU` = `415 MiB/GPU`, `0` decode disk faults!).
    pub(super) cold_ram: [Vec<DSparkColdExpertRam>; NUM_MTP_LAYERS],
    pub(super) final_norm: u64,       // BF16 [5120] (`mtp.2.norm.weight`)
    pub(super) markov_head_w: u64,    // BF16 [129280/tp, 256] (`mtp.2.markov_head.head.weight`)
}

impl DSparkMtpGpu {
    #[inline]
    pub(super) fn has_cold_ram(&self) -> bool {
        self.cold_ram.iter().any(|v| !v.is_empty())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_block_weights(
    arena: &mut VramArena,
    dev: &mut VoltaDevice,
    stg_id: usize,
    set: &SafeTensorsSet,
    prefix: &str,
    layer_id: usize,
    rank: usize,
    tp: usize,
    is_mtp: bool,
    pool: &SharedCpuMoePool,
) -> Result<LayerWeightsGpu, String> {
    // Queue sequential OS readahead for all dense tensors in this block!
    for suf in [
        "hc_attn_fn", "hc_ffn_fn", "attn.wq_a.weight", "attn.wq_b.weight",
        "attn.wkv.weight", "attn.wo_a.weight", "attn.wo_b.weight",
        "ffn.gate.weight", "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight",
        "engram.wkv.weight", "attn.indexer.wq_b.weight",
    ] {
        set.prefetch(&format!("{prefix}.{suf}"));
    }
    let get = |s: &str| -> Result<&[u8], String> { Ok(set.bytes(&format!("{prefix}.{s}"))?.1) };

    // Sharded slices (supports even TP=1/2/4 AND uneven block-aligned TP=3; Native FP8/BF16 & Maya-S Q8_0/F32!)
    let sink_all = get("attn.attn_sink")?;
    let (h_start, h_loc) = ds4_head_shard(rank, tp);
    let sink_slice = &sink_all[h_start * 4..(h_start + h_loc) * 4];

    let (wqa_w_v, wqa_s_v) = load_fp8_rows(set, &format!("{prefix}.attn.wq_a.weight"), 0, Q_LORA_RANK, HIDDEN_DIM, pool, rank)?;
    let wqb_start = h_start * HEAD_DIM;
    let wqb_rows = h_loc * HEAD_DIM;
    let (wqb_w_v, wqb_s_v) = load_fp8_rows(set, &format!("{prefix}.attn.wq_b.weight"), wqb_start, wqb_rows, Q_LORA_RANK, pool, rank)?;
    let (wkv_w_v, wkv_s_v) = load_fp8_rows(set, &format!("{prefix}.attn.wkv.weight"), 0, HEAD_DIM, HIDDEN_DIM, pool, rank)?;

    let (g_start, g_loc) = ds4_group_shard(rank, tp);
    let (woa_w_v, woa_s_v) = if set.info(&format!("{prefix}.attn.wo_a.weight")).is_some() {
        let woa_rows = g_loc * O_LORA_RANK;
        load_fp8_rows(set, &format!("{prefix}.attn.wo_a.weight"), g_start * O_LORA_RANK, woa_rows, 4096, pool, rank)?
    } else {
        // Maya-S stores `wo_a` as 8 separate `Q8_0 [1024, 4096]` slices: `wo_a.slice.{0..7}.weight`!
        let mut w_cat = Vec::with_capacity(g_loc * O_LORA_RANK * 4096);
        let mut s_cat = Vec::with_capacity(g_loc * (O_LORA_RANK / 32) * (4096 / 32));
        for g in 0..g_loc {
            let sl_name = format!("{prefix}.attn.wo_a.slice.{}.weight", g_start + g);
            let (gw, gs) = load_fp8_rows(set, &sl_name, 0, O_LORA_RANK, 4096, pool, rank)?;
            w_cat.extend_from_slice(&gw);
            s_cat.extend_from_slice(&gs);
        }
        (w_cat, s_cat)
    };

    let wob_k_start = g_start * O_LORA_RANK;
    let wob_k_loc = g_loc * O_LORA_RANK;
    let (wob_w_vec, wob_s_vec) = load_fp8_cols(
        set,
        &format!("{prefix}.attn.wo_b.weight"),
        HIDDEN_DIM,
        O_GROUPS * O_LORA_RANK,
        wob_k_start,
        wob_k_loc,
        pool,
        rank,
    )?;

    let (sh_start, sh_inter_loc) = ds4_sh_inter_shard(rank, tp);
    let (sh_w1_w_v, sh_w1_s_v) = load_fp8_rows(
        set,
        &format!("{prefix}.ffn.shared_experts.w1.weight"),
        sh_start,
        sh_inter_loc,
        HIDDEN_DIM,
        pool,
        rank,
    )?;
    let (sh_w3_w_v, sh_w3_s_v) = load_fp8_rows(
        set,
        &format!("{prefix}.ffn.shared_experts.w3.weight"),
        sh_start,
        sh_inter_loc,
        HIDDEN_DIM,
        pool,
        rank,
    )?;
    let (sh_w2_w_vec, sh_w2_s_vec) = load_fp8_cols(
        set,
        &format!("{prefix}.ffn.shared_experts.w2.weight"),
        HIDDEN_DIM,
        MOE_INTER,
        sh_start,
        sh_inter_loc,
        pool,
        rank,
    )?;

    let compressor = if !is_mtp && is_kv_source_layer(layer_id) {
        let ratio = layer_compress_ratio(layer_id);
        let wkv_b = load_bf16_rows(set, &format!("{prefix}.attn.compressor.wkv.weight"), 0, HEAD_DIM, HIDDEN_DIM, pool, rank)?;
        let norm_b = load_bf16_rows(set, &format!("{prefix}.attn.compressor.norm.weight"), 0, 1, HEAD_DIM, pool, rank)?;
        let wkv = alloc_up(arena, dev, stg_id, &wkv_b)?;
        let norm = alloc_up(arena, dev, stg_id, &norm_b)?;
        let wgate = if ratio > 1 {
            let wg_b = load_bf16_rows(set, &format!("{prefix}.attn.compressor.wgate.weight"), 0, HEAD_DIM, HIDDEN_DIM, pool, rank)?;
            Some(alloc_up(arena, dev, stg_id, &wg_b)?)
        } else {
            None
        };
        Some(CompressorWeightsGpu { ratio, wkv, wgate, norm })
    } else {
        None
    };

    let indexer = if !is_mtp && is_index_source_layer(layer_id) {
        let (ih_start, ih_loc) = ds4_index_head_shard(rank, tp);
        let rows = ih_loc * INDEX_HEAD_DIM;
        let (iwqb_wv, iwqb_sv) = load_fp8_rows(
            set,
            &format!("{prefix}.attn.indexer.wq_b.weight"),
            ih_start * INDEX_HEAD_DIM,
            rows,
            Q_LORA_RANK,
            pool,
            rank,
        )?;
        let iwqb_w = alloc_up(arena, dev, stg_id, &iwqb_wv)?;
        let iwqb_s = alloc_up(arena, dev, stg_id, &iwqb_sv)?;
        let wp_b = load_bf16_rows(
            set,
            &format!("{prefix}.attn.indexer.weights_proj.weight"),
            ih_start,
            ih_loc,
            HIDDEN_DIM,
            pool,
            rank,
        )?;
        let wp = alloc_up(arena, dev, stg_id, &wp_b)?;
        let (wk, k_norm) = if is_kv_source_layer(layer_id) {
            let wk_b = load_bf16_rows(set, &format!("{prefix}.attn.indexer.wk.weight"), 0, INDEX_HEAD_DIM, HEAD_DIM, pool, rank)?;
            let kn_b = load_bf16_rows(set, &format!("{prefix}.attn.indexer.k_norm.weight"), 0, 1, INDEX_HEAD_DIM, pool, rank)?;
            (
                Some(alloc_up(arena, dev, stg_id, &wk_b)?),
                Some(alloc_up(arena, dev, stg_id, &kn_b)?),
            )
        } else {
            (None, None)
        };
        Some(IndexerWeightsGpu { wq_b_w: iwqb_w, wq_b_s: iwqb_s, weights_proj: wp, wk, k_norm })
    } else {
        None
    };

    let engram = if !is_mtp && (layer_id == 1 || layer_id == 14) {
        let engram_idx = if layer_id == 1 { 0 } else { 1 };
        let (eng_start, rows) = ds4_engram_shard(rank, tp); // 64-aligned: 6400@TP=4, [8576,8512,8512]@TP=3
        let k_eng = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM; // 6144
        let (ewkv_wv, ewkv_sv) = load_fp8_rows(
            set,
            &format!("{prefix}.engram.wkv.weight"),
            eng_start,
            rows,
            k_eng,
            pool,
            rank,
        )?;
        let ewkv_w = alloc_up(arena, dev, stg_id, &ewkv_wv)?;
        let ewkv_s = alloc_up(arena, dev, stg_id, &ewkv_sv)?;
        let (q_weight, k_weight) = if set.info(&format!("{prefix}.engram.q_weight")).is_some() {
            let qb = load_bf16_rows(set, &format!("{prefix}.engram.q_weight"), 0, HC_MULT, HIDDEN_DIM, pool, rank)?;
            let kb = load_bf16_rows(set, &format!("{prefix}.engram.k_weight"), 0, HC_MULT, HIDDEN_DIM, pool, rank)?;
            (alloc_up(arena, dev, stg_id, &qb)?, alloc_up(arena, dev, stg_id, &kb)?)
        } else {
            // Maya-S folds `q_weight * k_weight` into `engram.gate.weight` (`F32 [4, 5120]`): pass `eqw = gate`, `ekw = 1.0`!
            let gb = load_bf16_rows(set, &format!("{prefix}.engram.gate.weight"), 0, HC_MULT, HIDDEN_DIM, pool, rank)?;
            let ones_u16 = vec![0x3F80u16; HC_MULT * HIDDEN_DIM]; // exact BF16 1.0!
            (alloc_up(arena, dev, stg_id, &gb)?, alloc_up(arena, dev, stg_id, u16_bytes(&ones_u16))?)
        };
        Some(EngramWeightsGpu { engram_idx, wkv_w: ewkv_w, wkv_s: ewkv_s, q_weight, k_weight })
    } else {
        None
    };

    let n_gate_rows = if is_mtp { DSPARK_EXPERTS } else { N_ROUTED_EXPERTS };
    let attn_norm_b = load_bf16_rows(set, &format!("{prefix}.attn_norm.weight"), 0, 1, HIDDEN_DIM, pool, rank)?;
    let q_norm_b = load_bf16_rows(set, &format!("{prefix}.attn.q_norm.weight"), 0, 1, Q_LORA_RANK, pool, rank)?;
    let kv_norm_b = load_bf16_rows(set, &format!("{prefix}.attn.kv_norm.weight"), 0, 1, HEAD_DIM, pool, rank)?;
    let ffn_norm_b = load_bf16_rows(set, &format!("{prefix}.ffn_norm.weight"), 0, 1, HIDDEN_DIM, pool, rank)?;
    let gate_w_b = load_bf16_rows(set, &format!("{prefix}.ffn.gate.weight"), 0, n_gate_rows, HIDDEN_DIM, pool, rank)?;

    // Contiguous load-time concatenation of `sh_w1 + sh_w3` (`2*sh_loc×5120`, 0 extra VRAM):
    // `--pr6-prof` proved `1152×5120 sk=8` (`15.2 µs`) beats separate `576×5120 × 2` (`20.6 µs`),
    // while `wq_a (1280×5120)` + `wkv (512×5120)` run faster concurrently (`20.6 || 10.3 = ~22 µs` vs fused `35.6 µs`)!
    let mut sh13_w_cat = Vec::with_capacity(sh_w1_w_v.len() + sh_w3_w_v.len());
    sh13_w_cat.extend_from_slice(&sh_w1_w_v);
    sh13_w_cat.extend_from_slice(&sh_w3_w_v);
    let mut sh13_s_cat = Vec::with_capacity(sh_w1_s_v.len() + sh_w3_s_v.len());
    sh13_s_cat.extend_from_slice(&sh_w1_s_v);
    sh13_s_cat.extend_from_slice(&sh_w3_s_v);
    let sh_w1_w = alloc_up(arena, dev, stg_id, &sh13_w_cat)?;
    let sh_w1_s = alloc_up(arena, dev, stg_id, &sh13_s_cat)?;
    let sh_w3_w = sh_w1_w + sh_w1_w_v.len() as u64;
    let sh_w3_s = sh_w1_s + sh_w1_s_v.len() as u64;

    Ok(LayerWeightsGpu {
        layer_id,
        hc_attn_fn: alloc_up(arena, dev, stg_id, get("hc_attn_fn")?)?,
        hc_attn_sc: alloc_up(arena, dev, stg_id, get("hc_attn_scale")?)?,
        hc_attn_bs: alloc_up(arena, dev, stg_id, get("hc_attn_base")?)?,
        hc_ffn_fn: alloc_up(arena, dev, stg_id, get("hc_ffn_fn")?)?,
        hc_ffn_sc: alloc_up(arena, dev, stg_id, get("hc_ffn_scale")?)?,
        hc_ffn_bs: alloc_up(arena, dev, stg_id, get("hc_ffn_base")?)?,
        attn_norm: alloc_up(arena, dev, stg_id, &attn_norm_b)?,
        q_norm: alloc_up(arena, dev, stg_id, &q_norm_b)?,
        kv_norm: alloc_up(arena, dev, stg_id, &kv_norm_b)?,
        ffn_norm: alloc_up(arena, dev, stg_id, &ffn_norm_b)?,
        attn_sink: alloc_up(arena, dev, stg_id, sink_slice)?,
        wq_a_w: alloc_up(arena, dev, stg_id, &wqa_w_v)?,
        wq_a_s: alloc_up(arena, dev, stg_id, &wqa_s_v)?,
        wq_b_w: alloc_up(arena, dev, stg_id, &wqb_w_v)?,
        wq_b_s: alloc_up(arena, dev, stg_id, &wqb_s_v)?,
        wkv_w: alloc_up(arena, dev, stg_id, &wkv_w_v)?,
        wkv_s: alloc_up(arena, dev, stg_id, &wkv_s_v)?,
        wo_a_w: alloc_up(arena, dev, stg_id, &woa_w_v)?,
        wo_a_s: alloc_up(arena, dev, stg_id, &woa_s_v)?,
        wo_b_w: alloc_up(arena, dev, stg_id, &wob_w_vec)?,
        wo_b_s: alloc_up(arena, dev, stg_id, &wob_s_vec)?,
        gate_w: alloc_up(arena, dev, stg_id, &gate_w_b)?,
        gate_b: alloc_up(arena, dev, stg_id, get("ffn.gate.bias")?)?,
        sh_w1_w,
        sh_w1_s,
        sh_w3_w,
        sh_w3_s,
        sh_w2_w: alloc_up(arena, dev, stg_id, &sh_w2_w_vec)?,
        sh_w2_s: alloc_up(arena, dev, stg_id, &sh_w2_s_vec)?,
        compressor,
        indexer,
        engram,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dspark_mtp(
    arena: &mut VramArena,
    dev: &mut VoltaDevice,
    stg_id: usize,
    set: &SafeTensorsSet,
    rank: usize,
    tp: usize,
    hub: &AllReduceHub,
    pool: &SharedCpuMoePool,
) -> Result<DSparkMtpGpu, String> {
    let (mp_w, mp_s) = load_fp8_rows(set, "mtp.0.main_proj.weight", 0, HIDDEN_DIM, 3 * HIDDEN_DIM, pool, rank)?;
    let main_proj_w = alloc_up(arena, dev, stg_id, &mp_w)?;
    let main_proj_s = alloc_up(arena, dev, stg_id, &mp_s)?;
    let mn_b = load_bf16_rows(set, "mtp.0.main_norm.weight", 0, 1, HIDDEN_DIM, pool, rank)?;
    let fn_b = load_bf16_rows(set, "mtp.2.norm.weight", 0, 1, HIDDEN_DIM, pool, rank)?;
    let main_norm = alloc_up(arena, dev, stg_id, &mn_b)?;
    let final_norm = alloc_up(arena, dev, stg_id, &fn_b)?;

    let (v_start, v_loc) = ds4_vocab_shard(rank, tp);
    let mh_b = load_bf16_rows(
        set,
        "mtp.2.markov_head.head.weight",
        v_start,
        v_loc,
        DSPARK_MARKOV_RANK,
        pool,
        rank,
    )?;
    let markov_head_w = alloc_up(arena, dev, stg_id, &mh_b)?;

    let mut layers = Vec::with_capacity(NUM_MTP_LAYERS);
    let mut exp_w1 = [0u64; NUM_MTP_LAYERS];
    let mut exp_s1 = [0u64; NUM_MTP_LAYERS];
    let mut exp_w3 = [0u64; NUM_MTP_LAYERS];
    let mut exp_s3 = [0u64; NUM_MTP_LAYERS];
    let mut exp_w2 = [0u64; NUM_MTP_LAYERS];
    let mut exp_s2 = [0u64; NUM_MTP_LAYERS];
    let mut vram_slot = [[u32::MAX; DSPARK_EXPERTS]; NUM_MTP_LAYERS];
    let mut cold_ram_idx = [[u16::MAX; DSPARK_EXPERTS]; NUM_MTP_LAYERS];
    let mut cold_ram: [Vec<DSparkColdExpertRam>; NUM_MTP_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];

    let is_iq2 = set.is_maya_iq2();
    let (e_start, e_loc) = ds4_dspark_expert_shard(rank, tp);
    let dspark_sched = resolve_dspark_vram_experts_schedule(tp, is_iq2);
    let use_q2 = resolve_dspark_q2_enabled(is_iq2);
    let vram_only = resolve_dspark_vram_only_enabled(is_iq2);
    // Guarantee `hot_loc * tp >= DSPARK_TOP_K` so `OBS-21` VRAM-only masking ALWAYS has >= K active experts!
    let min_hot_loc = ((DSPARK_TOP_K + tp - 1) / tp).max(1);
    let mut hot_loc_arr = [e_loc; NUM_MTP_LAYERS];
    let mut stage_is_hot: Vec<Vec<bool>> = Vec::with_capacity(NUM_MTP_LAYERS);
    let mut stage_hot_eids: [Vec<u16>; NUM_MTP_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];

    // Pass 1: Load dense MTP block weights, compute deterministic hot sets across all ranks,
    // and apply `OBS-21` VRAM-only router bias masking (`0.00 ms` runtime overhead!).
    for s in 0..NUM_MTP_LAYERS {
        let hot_loc = if is_iq2 {
            e_loc
        } else {
            (dspark_sched[s] / tp).clamp(min_hot_loc, e_loc)
        };
        hot_loc_arr[s] = hot_loc;
        let pfx = format!("mtp.{s}");
        let lw = load_block_weights(arena, dev, stg_id, set, &pfx, NUM_BACKBONE_LAYERS + s, rank, tp, true, pool)?;
        if !is_iq2 {
            let mut is_hot_global = vec![true; DSPARK_EXPERTS];
            if hot_loc < e_loc || (0..tp).any(|r| {
                let (_, rl) = ds4_dspark_expert_shard(r, tp);
                (dspark_sched[s] / tp).clamp(min_hot_loc, rl) < rl
            }) {
                let gate_w_b = load_bf16_rows(set, &format!("{pfx}.ffn.gate.weight"), 0, DSPARK_EXPERTS, HIDDEN_DIM, pool, rank)?;
                for r in 0..tp {
                    let (rs, rl) = ds4_dspark_expert_shard(r, tp);
                    let r_hot_loc = (dspark_sched[s] / tp).clamp(min_hot_loc, rl);
                    let r_hot = select_hot_dspark_local_experts(&gate_w_b, rs, rl, r_hot_loc);
                    is_hot_global[rs..rs + rl].copy_from_slice(&r_hot);
                }
            }
            if vram_only && hot_loc < e_loc {
                let raw_b = set.bytes(&format!("{pfx}.ffn.gate.bias"))?.1;
                let mut bias_f32: Vec<f32> = raw_b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                mask_dspark_gate_bias_for_vram_only(&mut bias_f32, &is_hot_global);
                upload_vram_chunked(dev, stg_id, lw.gate_b, f32_bytes(&bias_f32))?;
            }
            let local_hot = is_hot_global[e_start..e_start + e_loc].to_vec();
            let mut heids = Vec::with_capacity(hot_loc);
            for loc_i in 0..e_loc {
                if local_hot[loc_i] {
                    heids.push((e_start + loc_i) as u16);
                }
            }
            stage_hot_eids[s] = heids;
            stage_is_hot.push(local_hot);
        } else {
            stage_is_hot.push(vec![true; e_loc]);
        }
        layers.push(lw);
    }

    // Pass 2: Try fast SHA-256 verified `"VTQ2DSP1"` disk cache when `use_q2` is active!
    let q2_cache_path = if !is_iq2 && use_q2 {
        resolve_q2_dspark_cache_path(set, rank, tp, dspark_sched)
    } else {
        None
    };
    let mut cached_q2_stages: Option<[Q2DsparkStageBlob; NUM_MTP_LAYERS]> = None;
    if let Some(ref cpath) = q2_cache_path {
        if cpath.exists() {
            let t_ch = Instant::now();
            match std::fs::read(cpath).map_err(|e| e.to_string()).and_then(|raw| {
                decode_q2_dspark_cache_verified(
                    &raw,
                    rank,
                    tp,
                    &stage_hot_eids,
                    EXP_Q2_W1_BYTES,
                    EXP_Q2_S1_BYTES,
                    EXP_Q2_W2_BYTES,
                    EXP_Q2_S2_BYTES,
                )
            }) {
                Ok(blobs) => {
                    if rank == 0 {
                        println!(
                            "  [DSPARK-Q2-CACHE] HIT {} ({:.2}s read+SHA256, vram_only={})",
                            cpath.display(),
                            t_ch.elapsed().as_secs_f64(),
                            vram_only
                        );
                    }
                    cached_q2_stages = Some(blobs);
                }
                Err(e) => {
                    if rank == 0 {
                        eprintln!("  [DSPARK-Q2-CACHE] MISS/INVALID ({e}) -> rebuilding in parallel");
                    }
                }
            }
        }
    }
    let mut built_q2_stages: Vec<Q2DsparkStageBlob> = Vec::new();

    for s in 0..NUM_MTP_LAYERS {
        let hot_loc = hot_loc_arr[s];
        if is_iq2 {
            for loc_i in 0..e_loc {
                let eid = e_start + loc_i;
                let ep = format!("mtp.{s}.ffn.experts.{eid}");
                set.prefetch(&format!("{ep}.w1.weight"));
                set.prefetch(&format!("{ep}.w3.weight"));
                set.prefetch(&format!("{ep}.w2.weight"));
            }
            exp_w1[s] = arena.alloc(e_loc * EXP_IQ2_W_BYTES)?;
            exp_w3[s] = arena.alloc(e_loc * EXP_IQ2_W_BYTES)?;
            exp_w2[s] = arena.alloc(e_loc * EXP_IQ2_W_BYTES)?;
            let mut soa_tmp = vec![0u8; EXP_IQ2_W_BYTES];
            for loc_i in 0..e_loc {
                let eid = e_start + loc_i;
                vram_slot[s][eid] = loc_i as u32;
                let ep = format!("mtp.{s}.ffn.experts.{eid}");
                let li = loc_i as u64;
                let wb = EXP_IQ2_W_BYTES as u64;
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(set.bytes(&format!("{ep}.w1.weight"))?.1, &mut soa_tmp);
                upload_vram_chunked(dev, stg_id, exp_w1[s] + li * wb, &soa_tmp)?;
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(set.bytes(&format!("{ep}.w3.weight"))?.1, &mut soa_tmp);
                upload_vram_chunked(dev, stg_id, exp_w3[s] + li * wb, &soa_tmp)?;
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(set.bytes(&format!("{ep}.w2.weight"))?.1, &mut soa_tmp);
                upload_vram_chunked(dev, stg_id, exp_w2[s] + li * wb, &soa_tmp)?;
            }
        } else {
            let is_hot = &stage_is_hot[s];
            let (w1_sz, s1_sz, w2_sz, s2_sz) = if use_q2 {
                (EXP_Q2_W1_BYTES, EXP_Q2_S1_BYTES, EXP_Q2_W2_BYTES, EXP_Q2_S2_BYTES)
            } else {
                (EXP_W1_BYTES, EXP_S1_BYTES, EXP_W2_BYTES, EXP_S2_BYTES)
            };
            exp_w1[s] = arena.alloc(hot_loc * w1_sz)?;
            exp_s1[s] = arena.alloc(hot_loc * s1_sz)?;
            exp_w3[s] = arena.alloc(hot_loc * w1_sz)?;
            exp_s3[s] = arena.alloc(hot_loc * s1_sz)?;
            exp_w2[s] = arena.alloc(hot_loc * w2_sz)?;
            exp_s2[s] = arena.alloc(hot_loc * s2_sz)?;

            if use_q2 {
                let hot_eids = &stage_hot_eids[s];
                for (slot_i, &eid) in hot_eids.iter().enumerate() {
                    vram_slot[s][eid as usize] = slot_i as u32;
                }
                if let Some(ref cached) = cached_q2_stages {
                    let b = &cached[s];
                    upload_vram_chunked(dev, stg_id, exp_w1[s], &b.qw1)?;
                    upload_vram_chunked(dev, stg_id, exp_s1[s], &b.qs1)?;
                    upload_vram_chunked(dev, stg_id, exp_w3[s], &b.qw3)?;
                    upload_vram_chunked(dev, stg_id, exp_s3[s], &b.qs3)?;
                    upload_vram_chunked(dev, stg_id, exp_w2[s], &b.qw2)?;
                    upload_vram_chunked(dev, stg_id, exp_s2[s], &b.qs2)?;
                } else {
                    // Parallelized cold Q2 quantization across Xeon cores (~10x faster than serial loop!).
                    let mut raw_slices: Vec<(&[u8], &[u8], &[u8], &[u8], &[u8], &[u8])> =
                        Vec::with_capacity(hot_eids.len());
                    for &eid in hot_eids {
                        let ep = format!("mtp.{s}.ffn.experts.{eid}");
                        set.prefetch(&format!("{ep}.w1.weight"));
                        set.prefetch(&format!("{ep}.w3.weight"));
                        set.prefetch(&format!("{ep}.w2.weight"));
                        raw_slices.push((
                            set.bytes(&format!("{ep}.w1.weight"))?.1,
                            set.bytes(&format!("{ep}.w1.scale"))?.1,
                            set.bytes(&format!("{ep}.w3.weight"))?.1,
                            set.bytes(&format!("{ep}.w3.scale"))?.1,
                            set.bytes(&format!("{ep}.w2.weight"))?.1,
                            set.bytes(&format!("{ep}.w2.scale"))?.1,
                        ));
                    }
                    let mut qw1_all = vec![0u8; hot_loc * w1_sz];
                    let mut qs1_all = vec![0u8; hot_loc * s1_sz];
                    let mut qw3_all = vec![0u8; hot_loc * w1_sz];
                    let mut qs3_all = vec![0u8; hot_loc * s1_sz];
                    let mut qw2_all = vec![0u8; hot_loc * w2_sz];
                    let mut qs2_all = vec![0u8; hot_loc * s2_sz];
                    let raw_ptr = raw_slices.as_ptr() as usize;
                    let qw1_p = qw1_all.as_mut_ptr() as usize;
                    let qs1_p = qs1_all.as_mut_ptr() as usize;
                    let qw3_p = qw3_all.as_mut_ptr() as usize;
                    let qs3_p = qs3_all.as_mut_ptr() as usize;
                    let qw2_p = qw2_all.as_mut_ptr() as usize;
                    let qs2_p = qs2_all.as_mut_ptr() as usize;
                    pool.parallel_for(rank, hot_loc, 1, |lo, hi| unsafe {
                        let raws = std::slice::from_raw_parts(
                            raw_ptr as *const (&[u8], &[u8], &[u8], &[u8], &[u8], &[u8]),
                            hot_loc,
                        );
                        for idx in lo..hi {
                            let (w1_b, s1_b, w3_b, s3_b, w2_b, s2_b) = raws[idx];
                            let (qw1, qs1) = quantize_mxfp4_matrix_to_q2(w1_b, s1_b, MOE_INTER, HIDDEN_DIM);
                            let (qw3, qs3) = quantize_mxfp4_matrix_to_q2(w3_b, s3_b, MOE_INTER, HIDDEN_DIM);
                            let (qw2, qs2) = quantize_mxfp4_matrix_to_q2(w2_b, s2_b, HIDDEN_DIM, MOE_INTER);
                            std::ptr::copy_nonoverlapping(qw1.as_ptr(), (qw1_p as *mut u8).add(idx * w1_sz), w1_sz);
                            std::ptr::copy_nonoverlapping(qs1.as_ptr(), (qs1_p as *mut u8).add(idx * s1_sz), s1_sz);
                            std::ptr::copy_nonoverlapping(qw3.as_ptr(), (qw3_p as *mut u8).add(idx * w1_sz), w1_sz);
                            std::ptr::copy_nonoverlapping(qs3.as_ptr(), (qs3_p as *mut u8).add(idx * s1_sz), s1_sz);
                            std::ptr::copy_nonoverlapping(qw2.as_ptr(), (qw2_p as *mut u8).add(idx * w2_sz), w2_sz);
                            std::ptr::copy_nonoverlapping(qs2.as_ptr(), (qs2_p as *mut u8).add(idx * s2_sz), s2_sz);
                        }
                    });
                    upload_vram_chunked(dev, stg_id, exp_w1[s], &qw1_all)?;
                    upload_vram_chunked(dev, stg_id, exp_s1[s], &qs1_all)?;
                    upload_vram_chunked(dev, stg_id, exp_w3[s], &qw3_all)?;
                    upload_vram_chunked(dev, stg_id, exp_s3[s], &qs3_all)?;
                    upload_vram_chunked(dev, stg_id, exp_w2[s], &qw2_all)?;
                    upload_vram_chunked(dev, stg_id, exp_s2[s], &qs2_all)?;
                    if q2_cache_path.is_some() {
                        built_q2_stages.push(Q2DsparkStageBlob {
                            hot_eids: hot_eids.clone(),
                            qw1: qw1_all,
                            qs1: qs1_all,
                            qw3: qw3_all,
                            qs3: qs3_all,
                            qw2: qw2_all,
                            qs2: qs2_all,
                        });
                    }
                }
                if !vram_only {
                    cold_ram[s].reserve(e_loc - hot_loc);
                    for loc_i in 0..e_loc {
                        if !is_hot[loc_i] {
                            let eid = e_start + loc_i;
                            let ep = format!("mtp.{s}.ffn.experts.{eid}");
                            cold_ram_idx[s][eid] = cold_ram[s].len() as u16;
                            cold_ram[s].push(DSparkColdExpertRam {
                                w1: set.bytes(&format!("{ep}.w1.weight"))?.1.to_vec(),
                                s1: set.bytes(&format!("{ep}.w1.scale"))?.1.to_vec(),
                                w3: set.bytes(&format!("{ep}.w3.weight"))?.1.to_vec(),
                                s3: set.bytes(&format!("{ep}.w3.scale"))?.1.to_vec(),
                                w2: set.bytes(&format!("{ep}.w2.weight"))?.1.to_vec(),
                                s2: set.bytes(&format!("{ep}.w2.scale"))?.1.to_vec(),
                            });
                        }
                    }
                }
            } else {
                if !vram_only {
                    cold_ram[s].reserve(e_loc - hot_loc);
                }
                let mut next_vram_slot = 0usize;
                for loc_i in 0..e_loc {
                    let eid = e_start + loc_i;
                    if !is_hot[loc_i] && vram_only {
                        continue;
                    }
                    let ep = format!("mtp.{s}.ffn.experts.{eid}");
                    let w1_b = set.bytes(&format!("{ep}.w1.weight"))?.1;
                    let s1_b = set.bytes(&format!("{ep}.w1.scale"))?.1;
                    let w3_b = set.bytes(&format!("{ep}.w3.weight"))?.1;
                    let s3_b = set.bytes(&format!("{ep}.w3.scale"))?.1;
                    let w2_b = set.bytes(&format!("{ep}.w2.weight"))?.1;
                    let s2_b = set.bytes(&format!("{ep}.w2.scale"))?.1;
                    if is_hot[loc_i] {
                        let li = next_vram_slot as u64;
                        vram_slot[s][eid] = next_vram_slot as u32;
                        next_vram_slot += 1;
                        upload_vram_chunked(dev, stg_id, exp_w1[s] + li * w1_sz as u64, w1_b)?;
                        upload_vram_chunked(dev, stg_id, exp_s1[s] + li * s1_sz as u64, s1_b)?;
                        upload_vram_chunked(dev, stg_id, exp_w3[s] + li * w1_sz as u64, w3_b)?;
                        upload_vram_chunked(dev, stg_id, exp_s3[s] + li * s1_sz as u64, s3_b)?;
                        upload_vram_chunked(dev, stg_id, exp_w2[s] + li * w2_sz as u64, w2_b)?;
                        upload_vram_chunked(dev, stg_id, exp_s2[s] + li * s2_sz as u64, s2_b)?;
                    } else {
                        cold_ram_idx[s][eid] = cold_ram[s].len() as u16;
                        cold_ram[s].push(DSparkColdExpertRam {
                            w1: w1_b.to_vec(),
                            s1: s1_b.to_vec(),
                            w3: w3_b.to_vec(),
                            s3: s3_b.to_vec(),
                            w2: w2_b.to_vec(),
                            s2: s2_b.to_vec(),
                        });
                    }
                }
            }
        }
        hub.barrier();
    }

    if let (Some(ref cpath), true) = (&q2_cache_path, built_q2_stages.len() == NUM_MTP_LAYERS) {
        if let Ok(arr) = <[Q2DsparkStageBlob; NUM_MTP_LAYERS]>::try_from(built_q2_stages) {
            let wire = encode_q2_dspark_cache(rank, tp, &arr);
            match save_q2_dspark_cache_atomic(cpath, &wire) {
                Ok(()) => {
                    if rank == 0 {
                        println!(
                            "  [DSPARK-Q2-CACHE] SAVED {} ({:.1} MiB/rank, SHA-256 verified)",
                            cpath.display(),
                            wire.len() as f64 / 1048576.0
                        );
                    }
                }
                Err(e) => {
                    if rank == 0 {
                        eprintln!("  [DSPARK-Q2-CACHE] WARN: failed to save {}: {e}", cpath.display());
                    }
                }
            }
        }
    }

    Ok(DSparkMtpGpu {
        main_proj_w,
        main_proj_s,
        main_norm,
        layers,
        hot_loc: hot_loc_arr,
        use_q2,
        vram_only,
        exp_w1,
        exp_s1,
        exp_w3,
        exp_s3,
        exp_w2,
        exp_s2,
        vram_slot,
        cold_ram_idx,
        cold_ram,
        final_norm,
        markov_head_w,
    })
}
