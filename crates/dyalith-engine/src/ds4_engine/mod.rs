//! Complete 40-Layer Bare-Metal `DeepSeek-V4.1-Flash-1214` (`TP = 1..4`) + Built-In `DSpark` (`mtp.0..2`) Engine.
//!
//! ZERO CUDA userspace libraries (`libcuda.so`, `libcublas.so`, `libcudart.so`, `libnccl.so`),
//! ZERO `ptxas`, ZERO Python, ZERO external Rust crates (`std` only).
//!
//! Architecture highlights:
//! - Runs native lossless `DeepSeek-V4.1-Flash-1214` SafeTensors (`MXFP4` routed experts + `FP8` dense/shared
//!   + `BF16` embed/head/gates/norms + `FP8` host-RAM `Engram` 203 GB tables) directly on Volta `GV100` (`sm_70`).
//! - `TP = 4` across `4× Volta` (`GPUs 0, 1, 2, 3`, NUMA-pinned worker threads) OR `TP = 1` on a single GPU!
//! - Lock-free Zero-NCCL Direct-Sysmem One-Shot AllReduce (`~5–8 µs` across 4 PCIe GPUs).
//! - Global Dynamic LRU VRAM Expert Pool (`2 MiB` huge-page slabs, `~96 GiB` across 4 GPUs = `~5,300` hot experts)
//!   with zero-copy host RAM `SafeTensorsSet` cold store and async `VOLTA_DMA_COPY_A (0xC3B5)` streaming.
//! - Clean 8-token block `KvStore` (`Fp16BlockKvStore`) ready for Step 2.5 `TurboQuant` 256K–1M ctx drop-in.
//! - Built-in lossless `DSpark` speculative drafter (`mtp.0..2`, `block_size = 5`, `128` experts 100% VRAM-resident,
//!   `markov_head` rank-256, `M = 6` backbone verification with exact KV + Engram + compressor rollback!).

#![allow(dead_code)]

use dyalith_hal_nvrm::volta_dev::CardSummary;

mod constants;
mod planners;
mod os_audit;
mod spec_tree;
mod weight_loader;
mod scratch;
mod rank_ctx;
mod types;
mod cont_batch;
mod engine;
mod cli_compat;
pub mod turbo_spec;
#[cfg(test)]
mod tests;

pub use constants::{PF_MULTI_CHUNK_UNIT, PF_MULTI_MAX_C, GIANT_SLOT_PROTECTION_TOKENS};
pub use planners::{
    choose_topk512_slices, merge_sliced_topk512_rows, resolve_adaptive_dspark_limits,
    resolve_prefill_2bit_schedule, OBS23_WARM_DELTA_MIN_TOKENS, OBS23_WARM_DELTA_MAX_TOKENS,
    resolve_prefill_2bit_schedule_v2, snap_cold_coop_div_k, SHORT_FOLLOWUP_MAX_TOKENS,
    WARM_FOLLOWUP_SUPERCHUNK_MIN, resolve_short_followup_prefill_plan,
    resolve_short_followup_prefill_plan_max_c, plan_tail_borrowed_prefill, resolve_effective_pf_max_c,
    MED_DELTA_FAST_MIN_TOKENS, MED_DELTA_FAST_MAX_TOKENS, MED_DELTA_ZERO_BORROW_CHUNK,
    PrefillDispatchMode, resolve_med_delta_fast_enabled, resolve_helper_cache_freeze_enabled,
    is_short_helper_request, resolve_med_delta_prefill_plan,
    resolve_ced_prefill_bounds, resolve_pr38_warm_delta_flags, resolve_inline_ced_tail_start,
    WarmDeltaSplitPlan, plan_warm_delta_cpu_pcie_split, plan_sharded_indexer_batch,
    plan_wayb_indexer_batch_cm, validate_topk_indices_bounds, validate_topk_indices_bounds_ring, DecodeJitterStats,
};
pub use os_audit::{PcieGpuAudit, OsApplianceAudit};
pub use spec_tree::{SpecTreeMeta, merge_tree_compressed_topk};
pub use weight_loader::{
    select_hot_dspark_local_experts, resolve_dspark_vram_only_enabled,
    mask_dspark_gate_bias_for_vram_only, Q2_DSPARK_CACHE_MAGIC, Q2_DSPARK_CACHE_VERSION,
    Q2_DSPARK_CACHE_HEADER_BYTES, Q2DsparkStageBlob, compute_q2_dspark_cache_key, encode_q2_dspark_cache,
    decode_q2_dspark_cache_verified, save_q2_dspark_cache_atomic,
};
pub use scratch::PrefillBufGpu;
pub use types::{
    ChatToolCall, ChatMessage, PromptInput, GenerateRequest, BrainIngestRequest, BrainIngestResult,
    GenerateStats, StreamEvent, GpuTelemetry, probe_gpu_telemetry, RECENT_REQUESTS_CAP,
    RecentRequestEntry, push_recent_request, StateCheckpointReport, StateRestoreReport,
    EngineMetricsSnapshot,
};
pub use cont_batch::{
    CONT_TOPK_SLOT_BYTES, CONT_CTRL_TOPK_SLOT_BYTES, resolve_cont_batch_enabled, ContBatchSlotSlice,
    ContBatchAttnSpec, compute_cont_batch_row_budgets, ContInterleavePolicy, ContPlannerSlot,
    ContBatchStepPlan, ContBatchPlanner, PARTIAL_LCP_MIN_TOKENS, ANCHOR_PREFILL_STRIDE,
    ANCHOR_DECODE_STRIDE, KvRewindPlan, plan_exact_kv_rewind, plan_exact_kv_rewind_with_ced,
    SlotSelectMatch, select_cont_slot_for_prompt, select_slot_for_prompt_with_partial_lcp,
    select_slot_for_prompt_cost_aware, is_fatal_gpu_error,
};
pub use engine::Ds4Engine;
pub use cli_compat::{Ds4RunConfig, preload_engram_shards_to_ram, run_ds4_generate};
pub use turbo_spec::{
    DEFAULT_DS4_NVME_PREFIX_MAX_BYTES, DS4_NVME_BLOCK_ID, DS4_PINNED_SPECIAL_IDS,
    Ds4TurboFlags, Ds4TurboKvSummary, build_ds4_margin_protection,
    build_ds4_margin_protection_from_pieces, build_ds4_pruned_draft_vocab,
    compute_ds4_turbo_kv_summary, default_ds4_pruned_draft_vocab, ds4_brain_to_nvme_snapshot,
    ds4_nvme_snapshot_to_brain, ds4_zero_entropy_draft_sample, ds4_zero_entropy_verify_step,
    gather_pruned_logits, open_ds4_nvme_prefix_tier, verify_ds4_draft_block_b8,
    verify_ds4_tree_siblings_scalar_protected,
};
pub use dyalith_runtime::multi_volta::pin_thread_for_io;

/// Expert-parallel `(e_start, e_loc)` partition summing to `total_experts`:
/// - Default: uniform `total_experts / tp` (`[96, 96, 96, 96]` on 4 GPUs) so equal VRAM expert pools
///   have uniform hit rates across all ranks (no cold-expert imbalance on V100S!).
/// - Opt-in `VOLTA_HETERO_EP=1`: proportional 4-aligned SM-perf-weighted split (`[88, 104, 104, 88]`)
///   when VRAM slots are full (100% resident).
pub fn compute_expert_ranges(gpus: &[usize], cards: &[CardSummary], total_experts: usize) -> Vec<(usize, usize)> {
    compute_expert_ranges_inner(gpus, cards, total_experts, std::env::var_os("VOLTA_HETERO_EP").is_some())
}

fn compute_expert_ranges_inner(
    gpus: &[usize],
    cards: &[CardSummary],
    total_experts: usize,
    enable_hetero: bool,
) -> Vec<(usize, usize)> {
    let tp = gpus.len();
    if tp == 0 {
        return Vec::new();
    }
    let weights: Vec<u32> = gpus
        .iter()
        .map(|&gid| {
            cards
                .iter()
                .find(|c| c.minor as usize == gid)
                .map(|c| c.sm_perf_weight())
                .unwrap_or(138)
        })
        .collect();
    let uniform = !enable_hetero || weights.iter().all(|&w| w == weights[0]) || tp == 1;
    let counts: Vec<usize> = if uniform {
        let base = total_experts / tp;
        let rem = total_experts % tp;
        (0..tp).map(|r| base + usize::from(r < rem)).collect()
    } else {
        let sum_w: f64 = weights.iter().map(|&w| w as f64).sum();
        let step = if total_experts % (4 * tp) == 0 { 4usize } else { 1usize };
        let raw: Vec<f64> = weights.iter().map(|&w| (total_experts as f64) * (w as f64) / sum_w).collect();
        let mut cur: Vec<usize> = raw
            .iter()
            .map(|&r| (((r / step as f64).round() as usize) * step).max(step))
            .collect();
        let mut sum: usize = cur.iter().sum();
        while sum < total_experts {
            let best = (0..tp)
                .max_by(|&a, &b| (raw[a] - cur[a] as f64).total_cmp(&(raw[b] - cur[b] as f64)))
                .unwrap();
            cur[best] += step;
            sum += step;
        }
        while sum > total_experts {
            let best = (0..tp)
                .filter(|&i| cur[i] > step)
                .min_by(|&a, &b| (raw[a] - cur[a] as f64).total_cmp(&(raw[b] - cur[b] as f64)))
                .unwrap();
            cur[best] -= step;
            sum -= step;
        }
        cur
    };
    let mut out = Vec::with_capacity(tp);
    let mut off = 0usize;
    for c in counts {
        out.push((off, c));
        off += c;
    }
    debug_assert_eq!(off, total_experts);
    out
}
