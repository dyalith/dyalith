use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
use dyalith_brain::brain_store::{BrainContainer, KvShadowCache, SHADOW_MIN_TOKENS_DEFAULT, ShadowCheckpoint};
use dyalith_config::maya_config::{MayaConfig, ReasoningEffort, SamplingParams};
use dyalith_kv::kv_store::{
    CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, CONT_BATCH_MAX_M, CONT_BATCH_MAX_SLOTS,
    ContKvPartitioner, ContKvRegion, KvWindowAnchor, WINDOW_SIZE,
};
use dyalith_sampling::sampling::{
    AblationVector, FocusSteerVectors, TreeWaterFillPlan, compute_tree_theta_and_budgets,
    resolve_tree_spec_flags,
};
use dyalith_tokenizer::ds4_tokenizer::Ds4Tokenizer;
use dyalith_formats::safetensors::SafeTensorsSet;
use dyalith_shield::KvProvenanceTable;

use super::constants::{EXACT_MOE_MAX_M, GIANT_SLOT_PROTECTION_TOKENS};
use super::planners::{DecodeJitterStats, resolve_ced_prefill_bounds, resolve_pr38_warm_delta_flags};
use super::types::StreamEvent;

/// PR #54: Minimum completed prefill tokens worth preserving into host KV on client cancel/timeout
/// so an immediate retry resumes at ~99% prefix reuse instead of restarting an 800K prompt from 0.
pub const CONT_CANCEL_RESUME_MIN_TOKENS: usize = 16_384;

// ============================================================================
// PR #34 Pillar 1: True Continuous Batching (`B = 2..4` Shared-MoE + Interleaving)
// ============================================================================

/// Per-concurrent-slot disjoint slice inside `sc.topk_idxs` (`1.28 MiB` total -> `4 × 256 KiB`!).
pub const CONT_TOPK_SLOT_BYTES: usize = 256 * 1024;
/// Per-concurrent-slot disjoint slice inside `CTRL_TOPK_OFF` (`512 KiB` total -> `4 × 128 KiB`!).
pub const CONT_CTRL_TOPK_SLOT_BYTES: usize = 128 * 1024;

/// Opt-out gate for True Continuous Batching (`VOLTA_CONT_BATCH=0` reverts to legacy serialized queue; default ON!).
pub fn resolve_cont_batch_enabled() -> bool {
    std::env::var("VOLTA_CONT_BATCH").map(|v| v != "0").unwrap_or(true)
}

#[derive(Debug, Clone)]
pub struct ContBatchSlotSlice {
    pub slot_id: usize,
    pub live_ring_idx: usize,
    pub kv_base_pos: usize,
    pub start_pos: usize,
    pub row_off: usize,
    pub m_rows: usize,
    pub ablate_scale: Option<f32>,
    pub focus_scale: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct ContBatchAttnSpec {
    pub slices: Vec<ContBatchSlotSlice>,
    pub total_m: usize,
    pub row_positions: Vec<usize>,
}

/// Fair, bounded row-budget allocator for `B` concurrent decoding slots sharing ONE Exact Associative
/// `MXFP4` MoE pass (`sum(m_b) <= max_total_m <= CONT_BATCH_MAX_M = 24 <= EXACT_MOE_MAX_M = 32`).
/// Guarantees every slot gets at least `1` row (`cur_tok`), then allocates remaining budget round-robin
/// to slots with available `0`-FLOP copy/SAM drafts (up to `max_drafts_per_slot = 5`).
pub fn compute_cont_batch_row_budgets(draft_avails: &[usize], max_total_m: usize) -> Vec<usize> {
    let b = draft_avails.len();
    if b == 0 {
        return Vec::new();
    }
    let cap = max_total_m.max(b).min(EXACT_MOE_MAX_M);
    let mut rows = vec![1usize; b];
    let mut rem = cap.saturating_sub(b);
    // PR #40 (`OBS-27`/`OBS-29`): Allow `B=2` shared decode to use up to `12` rows/slot (`max_extra = 11`,
    // `12 + 12 = 24 == CONT_BATCH_MAX_M`) when multi-draft/tree tokens exist, while preserving exact fair
    // `[6]`, `[6,6]`, `[6,6,6,6]` allocations for `<= 5`-token drafts!
    let max_extra = (CONT_BATCH_MAX_M / 2).saturating_sub(1).max(5);
    let mut extra = vec![0usize; b];
    while rem > 0 {
        let mut progressed = false;
        for i in 0..b {
            if rem == 0 {
                break;
            }
            if extra[i] < draft_avails[i].min(max_extra) {
                extra[i] += 1;
                rows[i] += 1;
                rem -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    rows
}

/// Cadence policy for Prefill / Decode Chunk Interleaving & Sarathi piggybacking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContInterleavePolicy {
    /// Number of shared decode batches executed between interleaved prefill chunks (`2` default for <=16K prompts).
    pub decode_burst_len: usize,
    /// PR #54: Number of shared decode batches between giant (`> 16K`) CED prefill chunks (`8` default ->
    /// `4×` higher live decode throughput during 100K–813K prefills so decoding peers finish quickly!).
    pub decode_burst_len_giant: usize,
    /// Bounded prefill chunk size (`4,096` tokens) for full 40-layer interleaved chunks (`<= 16K` prompts).
    pub prefill_chunk_primary: usize,
    /// PR #54: Bounded `CED` (20-layer) interleaved chunk size (`16,384` tokens) for giant prompts (`> 16K`) —
    /// `4×` more tokens in the same wall time as a 4K 40-layer chunk!
    pub prefill_chunk_ced: usize,
    /// PR #54: Bounded `CED` (20-layer) solo chunk size (`32,768` tokens) when no decoding peer remains in `ContBatch`.
    pub prefill_chunk_solo_ced: usize,
    /// Prompt remaining-token threshold above which giant CED cadence activates (`16,384` tokens).
    pub prefill_giant_threshold: usize,
    /// Combined row cap when Sarathi-piggybacking small prefill deltas inside a shared decode MoE pass (`32`).
    pub prefill_piggyback_max_m: usize,
    /// PR #40 (`OBS-27`): Maximum remaining prefill tokens eligible for Sarathi piggyback inside decode (`256`).
    /// Prompts `> 256` tokens NEVER bloat concurrent decode steps to `M=32` (`194 ms`); instead they blast through
    /// bounded `4K–16K` `PrefillChunk`s at `1,000–2,500 tok/s` across ANY `live_ring_idx`!
    pub prefill_piggyback_only_le: usize,
}

impl Default for ContInterleavePolicy {
    fn default() -> Self {
        let piggy_only_le = std::env::var("VOLTA_PREFILL_PIGGYBACK_MAX_REM")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        let burst_giant = std::env::var("VOLTA_CONT_DECODE_BURST_GIANT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(2, 32);
        let ced_chunk = std::env::var("VOLTA_CONT_PREFILL_CED_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16_384)
            .clamp(4_096, 65_536);
        let solo_ced_chunk = std::env::var("VOLTA_CONT_PREFILL_SOLO_CED_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32_768)
            .clamp(8_192, 65_536);
        Self {
            decode_burst_len: 2,
            decode_burst_len_giant: burst_giant,
            prefill_chunk_primary: 4_096,
            prefill_chunk_ced: ced_chunk,
            prefill_chunk_solo_ced: solo_ced_chunk,
            prefill_giant_threshold: 16_384,
            prefill_piggyback_max_m: EXACT_MOE_MAX_M,
            prefill_piggyback_only_le: piggy_only_le,
        }
    }
}

/// PR #54: Compute exact `(c_m, ced_prefix_only)` for a `ContBatch` `PrefillChunk` starting at `pos0`.
/// Guarantees `pos0 + c_m <= total_p - CED_DECODER_TAIL_MIN` (`2,668`) and `c_m % 64 == 0` whenever
/// `ced_prefix_only == true` so `L20..39` SWA, `DSpark` states, and logits stay 100% `0 ULP` bit-exact!
pub fn plan_cont_prefill_chunk_ced(
    pos0: usize,
    total_p: usize,
    planned_chunk: usize,
    max_c: usize,
    ced_skip_on: bool,
    fast_prefill: bool,
    num_layers: usize,
) -> (usize, bool) {
    let rem_total = total_p.saturating_sub(pos0);
    let capped = planned_chunk.min(max_c).min(rem_total);
    if capped == 0 {
        return (0, false);
    }
    let (_, ced_end) = resolve_ced_prefill_bounds(
        pos0,
        0,
        total_p,
        CED_DECODER_TAIL_MIN,
        ced_skip_on,
        fast_prefill,
        max_c >= 64,
        num_layers,
    );
    if ced_end > pos0 {
        let avail_ced = ced_end - pos0;
        let ced_c = (capped.min(avail_ced) / 64) * 64;
        if ced_c >= 512 {
            return (ced_c, true);
        }
    }
    (capped, false)
}

/// PR #54: Decide whether a cancelled in-flight prefill has enough clean progress (`>= 16K` tokens)
/// to preserve into host RAM KV so a client timeout retry resumes immediately at ~99% prefix reuse.
#[inline]
pub fn should_preserve_cancelled_cont_prefill(
    is_cancelled: bool,
    prefill_done: bool,
    clean_anchor_pos: usize,
) -> bool {
    is_cancelled && !prefill_done && clean_anchor_pos >= CONT_CANCEL_RESUME_MIN_TOKENS
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContPlannerSlot {
    pub slot_id: usize,
    pub region: ContKvRegion,
    pub prompt_len: usize,
    pub pos: usize,
    pub max_new: usize,
    pub generated: usize,
    pub prefill_done: bool,
    pub cancelled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContBatchStepPlan {
    /// Shared MoE pass (`1 <= total_m <= 32`) covering all decoding slots PLUS optional Sarathi-piggybacked
    /// prefill rows from one prefilling slot (`0` decode freeze, `0` ExpertPool tail eviction!).
    SharedStep {
        decode_slots: Vec<(usize, usize)>, // (slot_id, m_rows)
        piggyback_prefill: Option<(usize, usize)>, // (slot_id, m_rows)
        total_m: usize,
    },
    /// Bounded prefill chunk on a single prefilling slot (`<= 4,096` on primary ring `0`, `<= 32` on extra ring).
    PrefillChunk {
        slot_id: usize,
        chunk_tokens: usize,
        yielded_from_decode: bool,
    },
    Idle,
}

/// Pure-Rust deterministic Continuous Batching scheduler state machine (tested exhaustively offline
/// and mirrored 1:1 inside `run_cont_batch_session_on_rank`!).
#[derive(Debug, Clone)]
pub struct ContBatchPlanner {
    pub partitioner: ContKvPartitioner,
    pub max_slots: usize,
    pub policy: ContInterleavePolicy,
    pub active: Vec<ContPlannerSlot>,
    live_ring_used: [bool; CONT_BATCH_MAX_SLOTS],
    decode_since_prefill: usize,
    pub interleaved_yields: u64,
}

impl ContBatchPlanner {
    pub fn new(total_kv_cap: usize, tp: usize, max_slots: usize, policy: ContInterleavePolicy) -> Self {
        Self {
            partitioner: ContKvPartitioner::new(total_kv_cap, tp),
            max_slots: max_slots.clamp(1, CONT_BATCH_MAX_SLOTS),
            policy,
            active: Vec::with_capacity(CONT_BATCH_MAX_SLOTS),
            live_ring_used: [false; CONT_BATCH_MAX_SLOTS],
            decode_since_prefill: 0,
            interleaved_yields: 0,
        }
    }

    fn alloc_free_ring(&mut self) -> Option<usize> {
        for r in 0..self.max_slots {
            if !self.live_ring_used[r] {
                self.live_ring_used[r] = true;
                return Some(r);
            }
        }
        None
    }

    /// Pin an already-running primary slot at `(live_ring=0, base_pos=0)` without moving a single byte of KV!
    pub fn pin_primary(
        &mut self,
        slot_id: usize,
        prompt_len: usize,
        cur_pos: usize,
        max_new: usize,
        prefill_done: bool,
    ) -> Result<ContKvRegion, String> {
        let min_need = prompt_len.max(cur_pos).saturating_add(max_new.min(4096)).saturating_add(256);
        // PR #53: Do NOT greedily hoard `total_cap / 2` (524K) on a smaller primary session!
        // Reserve `min_need + 16K` headroom (`grow_in_place` expands freely into the unfragmented middle!).
        let pref = min_need.saturating_add(16_384);
        let reg = self.partitioner.reserve_at_zero(slot_id, 0, min_need, pref)?;
        self.live_ring_used[0] = true;
        self.active.push(ContPlannerSlot {
            slot_id,
            region: reg,
            prompt_len,
            pos: cur_pos,
            max_new,
            generated: 0,
            prefill_done,
            cancelled: false,
        });
        Ok(reg)
    }

    /// PR #53: Minimum aligned KV capacity an active slot needs right now (`pos.max(prompt_len) + headroom`).
    #[inline]
    pub fn active_min_keep_cap(s: &ContPlannerSlot) -> usize {
        let base_need = s.prompt_len.max(s.pos);
        let gen_rem = s.max_new.saturating_sub(s.generated).min(4096);
        base_need.saturating_add(gen_rem).saturating_add(256)
    }

    /// PR #53: Non-mutating check whether `min_need` fits after trimming unused tail headroom on active slots.
    pub fn can_admit_after_shrink(&self, min_need: usize) -> bool {
        if self.active.len() >= self.max_slots {
            return false;
        }
        let need_a = self.partitioner.align_up(min_need);
        if self.partitioner.free_largest_gap() >= need_a {
            return true;
        }
        let mut sim = self.partitioner.clone();
        for s in &self.active {
            sim.shrink_to(s.slot_id, Self::active_min_keep_cap(s));
        }
        sim.free_largest_gap() >= need_a
    }

    /// PR #53: Trim unused tail headroom on active regions (`0` KV bytes moved!) and keep `self.active` synced.
    pub fn shrink_active_regions(&mut self) {
        for s in &mut self.active {
            let keep = Self::active_min_keep_cap(s);
            self.partitioner.shrink_to(s.slot_id, keep);
            if let Some(reg) = self.partitioner.region(s.slot_id) {
                s.region = reg;
            }
        }
    }

    /// Try to admit a new concurrent request onto a free live ring + disjoint KV slice.
    pub fn try_admit(
        &mut self,
        slot_id: usize,
        prompt_len: usize,
        max_new: usize,
    ) -> Result<ContKvRegion, String> {
        if self.active.len() >= self.max_slots {
            return Err("continuous batch full".to_string());
        }
        if self.active.iter().any(|s| s.slot_id == slot_id) {
            return Err(format!("slot {slot_id} already active in continuous batch"));
        }
        let min_need = prompt_len.saturating_add(max_new.min(2048)).saturating_add(256);
        let need_a = self.partitioner.align_up(min_need);
        if self.partitioner.free_largest_gap() < need_a {
            if !self.can_admit_after_shrink(min_need) {
                return Err(format!(
                    "ContKvPartitioner: no gap >= {need_a} in total_cap={} (active={})",
                    self.partitioner.total_cap(),
                    self.active.len()
                ));
            }
            self.shrink_active_regions();
        }
        let Some(ring_idx) = self.alloc_free_ring() else {
            return Err("no free live window ring".to_string());
        };
        // PR #53: Allocate secondary slots with realistic `max_new.min(16_384)` headroom via dual-end
        // `allocate_from_top` so small concurrent requests pack cleanly at the high end of the 1M bank
        // instead of fragmenting the middle when primary `base=0` retires!
        let pref = min_need.max(prompt_len.saturating_add(max_new.min(16_384)).saturating_add(256));
        match self.partitioner.allocate_from_top(slot_id, ring_idx, min_need, pref) {
            Ok(reg) => {
                self.active.push(ContPlannerSlot {
                    slot_id,
                    region: reg,
                    prompt_len,
                    pos: 0,
                    max_new,
                    generated: 0,
                    prefill_done: false,
                    cancelled: false,
                });
                Ok(reg)
            }
            Err(e) => {
                self.live_ring_used[ring_idx] = false;
                Err(e)
            }
        }
    }

    pub fn retire(&mut self, slot_id: usize) {
        if let Some(pos) = self.active.iter().position(|s| s.slot_id == slot_id) {
            let removed = self.active.remove(pos);
            self.live_ring_used[removed.region.live_ring_idx] = false;
        }
        // PR #53: Always release from partitioner unconditionally so KV regions can never leak!
        self.partitioner.release(slot_id);
    }

    /// PR #37: Derive adaptive stop-price `θ` & per-sequence tree budgets for the current active decoding batch `B`.
    pub fn active_tree_waterfill(
        &self,
        theta_override: Option<f32>,
        max_nodes_override: Option<usize>,
    ) -> TreeWaterFillPlan {
        let dec_b = self.active.iter().filter(|s| s.prefill_done && !s.cancelled).count().max(1);
        compute_tree_theta_and_budgets(dec_b, EXACT_MOE_MAX_M, theta_override, max_nodes_override)
    }

    /// Choose the next lockstep step (Shared Decode + Sarathi Piggyback OR Interleaved Bounded Prefill).
    /// PR #53: Never drops entries from `self.active` — `retire()` is the single owner of releasing
    /// `live_ring_used` and `ContKvPartitioner` slices!
    pub fn plan_next_step(&mut self, draft_avails_by_slot: &[(usize, usize)]) -> ContBatchStepPlan {
        let is_schedulable = |s: &ContPlannerSlot| !s.cancelled && (!s.prefill_done || s.generated < s.max_new);
        let dec_idxs: Vec<usize> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| is_schedulable(s) && s.prefill_done)
            .map(|(i, _)| i)
            .collect();
        let pf_idxs: Vec<usize> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| is_schedulable(s) && !s.prefill_done)
            .map(|(i, _)| i)
            .collect();
        if dec_idxs.is_empty() && pf_idxs.is_empty() {
            return ContBatchStepPlan::Idle;
        }

        if dec_idxs.is_empty() {
            let p_idx = pf_idxs[0];
            let sl = &self.active[p_idx];
            let rem = sl.prompt_len.saturating_sub(sl.pos);
            // PR #40 (`OBS-27`) + PR #54: Solo giant prompts (>16K) blast 32K CED superchunks (`2,000–2,650 tok/s`)!
            let max_c = if rem > self.policy.prefill_giant_threshold {
                self.policy.prefill_chunk_solo_ced
            } else {
                self.policy.prefill_chunk_primary
            };
            self.decode_since_prefill = 0;
            return ContBatchStepPlan::PrefillChunk {
                slot_id: sl.slot_id,
                chunk_tokens: rem.min(max_c).max(1),
                yielded_from_decode: false,
            };
        }

        // PR #40 (`OBS-27`) + PR #54: Interleave bounded prefill chunks with decode bursts.
        // Giant prompts (`> 16K`) run 8 decode bursts per 16K CED (20-layer) superchunk so BOTH decode
        // streaming AND 800K prefill throughput jump ~4×!
        if let Some(&p_idx) = pf_idxs.first() {
            let pf_sl = &self.active[p_idx];
            let pf_rem = pf_sl.prompt_len.saturating_sub(pf_sl.pos);
            let is_giant = pf_rem > self.policy.prefill_giant_threshold;
            let need_burst = if is_giant {
                self.policy.decode_burst_len_giant
            } else {
                self.policy.decode_burst_len
            };
            let max_c = if is_giant {
                self.policy.prefill_chunk_ced
            } else {
                self.policy.prefill_chunk_primary
            };
            if pf_rem > self.policy.prefill_piggyback_only_le && self.decode_since_prefill >= need_burst {
                self.decode_since_prefill = 0;
                self.interleaved_yields += 1;
                return ContBatchStepPlan::PrefillChunk {
                    slot_id: pf_sl.slot_id,
                    chunk_tokens: pf_rem.min(max_c),
                    yielded_from_decode: true,
                };
            }
        }

        // Shared decode batch across ALL decoding slots (`<= CONT_BATCH_MAX_M = 24`)!
        let avails: Vec<usize> = dec_idxs
            .iter()
            .map(|&i| {
                let sid = self.active[i].slot_id;
                draft_avails_by_slot
                    .iter()
                    .find(|&&(id, _)| id == sid)
                    .map(|&(_, a)| a)
                    .unwrap_or(0)
            })
            .collect();
        let budgets = compute_cont_batch_row_budgets(&avails, CONT_BATCH_MAX_M);
        let mut decode_slots = Vec::with_capacity(dec_idxs.len());
        let mut total_m = 0usize;
        for (&idx, &m_b) in dec_idxs.iter().zip(budgets.iter()) {
            decode_slots.push((self.active[idx].slot_id, m_b));
            total_m += m_b;
        }

        // PR #40 (`OBS-27`): Sarathi-style piggyback ONLY for small deltas (`pf_rem <= 256`) so large prompts
        // never drag concurrent decode into `194 ms/step` `M=32` micro-chunk crawls!
        let mut piggyback_prefill = None;
        if let Some(&p_idx) = pf_idxs.first() {
            let pf_sl = &self.active[p_idx];
            let pf_rem = pf_sl.prompt_len.saturating_sub(pf_sl.pos);
            let headroom = self.policy.prefill_piggyback_max_m.saturating_sub(total_m);
            if pf_rem > 0 && pf_rem <= self.policy.prefill_piggyback_only_le && headroom > 0 {
                let take = pf_rem.min(headroom);
                piggyback_prefill = Some((pf_sl.slot_id, take));
                total_m += take;
                self.interleaved_yields += 1;
            }
        }
        self.decode_since_prefill += 1;
        ContBatchStepPlan::SharedStep {
            decode_slots,
            piggyback_prefill,
            total_m,
        }
    }
}

pub(super) struct ContBatchCounters {
    pub(super) active_batch_size: AtomicUsize,
    pub(super) cont_batch_steps: AtomicU64,
    pub(super) cont_batch_tokens: AtomicU64,
    pub(super) interleaved_prefill_yields: AtomicU64,
    pub(super) tree_spec_steps: AtomicU64,
    pub(super) tree_spec_nodes_sum: AtomicU64,
    pub(super) tree_spec_accept_sum: AtomicU64,
    pub(super) warm_ced_inline_runs: AtomicU64,
    pub(super) warm_ced_skipped_toks: AtomicU64,
    pub(super) warm_cpu_split_experts: AtomicU64,
    /// Lock-free live in-flight prefill counters for `/api/metrics` & `dyatop` (0 hot-path overhead!).
    epoch: Instant,
    pub(super) active_prefill_done: AtomicU64,
    pub(super) active_prefill_base_done: AtomicU64,
    pub(super) active_prefill_total: AtomicU64,
    pub(super) active_prefill_start_ns: AtomicU64,
    pub(super) total_prefill_tokens: AtomicU64,
    decode_step_us_ring: Mutex<VecDeque<f64>>,
}

impl Default for ContBatchCounters {
    fn default() -> Self {
        Self {
            active_batch_size: AtomicUsize::new(0),
            cont_batch_steps: AtomicU64::new(0),
            cont_batch_tokens: AtomicU64::new(0),
            interleaved_prefill_yields: AtomicU64::new(0),
            tree_spec_steps: AtomicU64::new(0),
            tree_spec_nodes_sum: AtomicU64::new(0),
            tree_spec_accept_sum: AtomicU64::new(0),
            warm_ced_inline_runs: AtomicU64::new(0),
            warm_ced_skipped_toks: AtomicU64::new(0),
            warm_cpu_split_experts: AtomicU64::new(0),
            epoch: Instant::now(),
            active_prefill_done: AtomicU64::new(0),
            active_prefill_base_done: AtomicU64::new(0),
            active_prefill_total: AtomicU64::new(0),
            active_prefill_start_ns: AtomicU64::new(0),
            total_prefill_tokens: AtomicU64::new(0),
            decode_step_us_ring: Mutex::new(VecDeque::with_capacity(256)),
        }
    }
}

impl ContBatchCounters {
    #[inline]
    fn now_ns(&self) -> u64 {
        (self.epoch.elapsed().as_nanos() as u64).max(1)
    }

    /// Start tracking an in-flight prefill of `total_new` prompt delta tokens.
    pub(super) fn begin_prefill(&self, total_new: usize) {
        self.begin_prefill_resumed(0, total_new);
    }

    /// PR #54: Start/resume tracking an interleaved prefill chunk starting at `done_before / total_new`
    /// so `active_tok_s` divides ONLY newly processed tokens `(done - done_before)` by chunk elapsed time!
    pub(super) fn begin_prefill_resumed(&self, done_before: usize, total_new: usize) {
        if total_new == 0 {
            self.finish_prefill();
            return;
        }
        let d = (done_before.min(total_new)) as u64;
        self.active_prefill_base_done.store(d, Ordering::Relaxed);
        self.active_prefill_done.store(d, Ordering::Relaxed);
        self.active_prefill_start_ns.store(self.now_ns(), Ordering::Relaxed);
        self.active_prefill_total.store(total_new as u64, Ordering::Release);
    }

    /// Advance in-flight and lifetime prefill counters by `delta` newly processed tokens.
    #[inline]
    pub(super) fn advance_prefill(&self, delta: usize) {
        if delta > 0 {
            self.active_prefill_done.fetch_add(delta as u64, Ordering::Relaxed);
            self.total_prefill_tokens.fetch_add(delta as u64, Ordering::Relaxed);
        }
    }

    /// Clear in-flight prefill counters on completion, cancel, or handoff.
    pub(super) fn finish_prefill(&self) {
        self.active_prefill_total.store(0, Ordering::Release);
        self.active_prefill_done.store(0, Ordering::Relaxed);
        self.active_prefill_base_done.store(0, Ordering::Relaxed);
        self.active_prefill_start_ns.store(0, Ordering::Relaxed);
    }

    /// Lock-free snapshot `(active_done, active_total, active_tok_s, total_prefill_tokens)`.
    pub(super) fn live_prefill_snapshot(&self) -> (u64, u64, f64, u64) {
        let total = self.active_prefill_total.load(Ordering::Acquire);
        let cum = self.total_prefill_tokens.load(Ordering::Relaxed);
        if total == 0 {
            return (0, 0, 0.0, cum);
        }
        let done = self.active_prefill_done.load(Ordering::Relaxed).min(total);
        let base_done = self.active_prefill_base_done.load(Ordering::Relaxed).min(done);
        let delta_done = done.saturating_sub(base_done);
        let start_ns = self.active_prefill_start_ns.load(Ordering::Relaxed);
        let tok_s = if delta_done > 0 && start_ns > 0 {
            let elapsed_ns = self.now_ns().saturating_sub(start_ns).max(1_000);
            (delta_done as f64) / ((elapsed_ns as f64) * 1e-9)
        } else {
            0.0
        };
        (done, total, tok_s, cum)
    }

    pub(super) fn record_decode_step_us(&self, step_us: f64) {
        if !step_us.is_finite() || step_us < 0.0 {
            return;
        }
        if let Ok(mut g) = self.decode_step_us_ring.lock() {
            if g.len() >= 256 {
                g.pop_front();
            }
            g.push_back(step_us);
        }
    }

    pub(super) fn decode_jitter_stats(&self) -> DecodeJitterStats {
        let samples: Vec<f64> = self
            .decode_step_us_ring
            .lock()
            .map(|g| g.iter().copied().collect())
            .unwrap_or_default();
        DecodeJitterStats::from_samples_us(&samples)
    }
}

pub(super) struct ActivePrefillGuard<'a> {
    counters: Option<&'a ContBatchCounters>,
}

impl<'a> ActivePrefillGuard<'a> {
    pub(super) fn start(counters: Option<&'a ContBatchCounters>, total_new: usize) -> Self {
        Self::start_resumed(counters, 0, total_new)
    }

    pub(super) fn start_resumed(
        counters: Option<&'a ContBatchCounters>,
        done_before: usize,
        total_new: usize,
    ) -> Self {
        if let Some(c) = counters {
            if total_new > 0 {
                c.begin_prefill_resumed(done_before, total_new);
                return Self { counters: Some(c) };
            }
        }
        Self { counters: None }
    }
}

impl Drop for ActivePrefillGuard<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.counters {
            c.finish_prefill();
        }
    }
}

pub(super) struct ContBatchInbox {
    pub(super) pending: VecDeque<Arc<JobSharedMeta>>,
    pub(super) workers_busy: bool,
    pub(super) slot_in_flight: Vec<bool>,
}

pub(super) struct ContBatchShared {
    pub(super) enabled: bool,
    pub(super) tree_spec_enabled: bool,
    pub(super) warm_ced_skip_enabled: bool,
    pub(super) warm_cpu_split_enabled: bool,
    pub(super) counters: ContBatchCounters,
    pub(super) pending_count: AtomicUsize,
    pub(super) inbox: Mutex<ContBatchInbox>,
    pub(super) inbox_cv: Condvar,
    /// Rank-0-published lockstep admission batch cloned by all TP ranks right after `hub.barrier()`.
    pub(super) admitted_batch: Mutex<Vec<Arc<JobSharedMeta>>>,
}

impl ContBatchShared {
    pub(super) fn new(enabled: bool, n_slots: usize) -> Self {
        let (tree_spec_enabled, _, _) = resolve_tree_spec_flags();
        let (warm_ced_skip_enabled, warm_cpu_split_enabled, _) = resolve_pr38_warm_delta_flags();
        Self {
            enabled,
            tree_spec_enabled,
            warm_ced_skip_enabled,
            warm_cpu_split_enabled,
            counters: ContBatchCounters::default(),
            pending_count: AtomicUsize::new(0),
            inbox: Mutex::new(ContBatchInbox {
                pending: VecDeque::new(),
                workers_busy: false,
                slot_in_flight: vec![false; n_slots.max(1)],
            }),
            inbox_cv: Condvar::new(),
            admitted_batch: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn wait_workers_idle(&self) {
        let mut g = self.inbox.lock().unwrap();
        while g.workers_busy {
            g = self.inbox_cv.wait(g).unwrap();
        }
    }

    fn mark_workers_idle_and_notify(&self) {
        let mut g = self.inbox.lock().unwrap();
        g.workers_busy = false;
        self.counters.active_batch_size.store(0, Ordering::Relaxed);
        self.inbox_cv.notify_all();
    }

    pub(super) fn mark_slot_done(&self, slot_id: usize) {
        let mut g = self.inbox.lock().unwrap();
        if slot_id < g.slot_in_flight.len() {
            g.slot_in_flight[slot_id] = false;
        }
        self.inbox_cv.notify_all();
    }
}

pub(super) struct DispatchedJob {
    seq_id: u64,
    pub(super) prompt_ids: Vec<u32>,
    pub(super) sampling: SamplingParams,
    pub(super) reasoning_effort: ReasoningEffort,
    pub(super) ablate_scale: Option<f32>,
    pub(super) focus_scale: Option<f32>,
    pub(super) slot_id: usize,
    pub(super) use_dspark: bool,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) event_tx: Option<mpsc::Sender<StreamEvent>>,
}

#[derive(Clone)]
pub(super) enum WorkerOp {
    Generate(Arc<JobSharedMeta>),
    SaveBrain(Arc<SaveBrainOp>),
    LoadBrain(Arc<LoadBrainOp>),
    ResetSlot(Arc<ResetSlotOp>),
}

pub(super) struct SaveBrainOp {
    pub(super) slot_id: usize,
    pub(super) meta_json: String,
    pub(super) shared_ik: Arc<Mutex<Vec<Option<([Vec<u8>; 4], [Vec<u8>; 4])>>>>,
    pub(super) done_tx: Mutex<Option<mpsc::Sender<Result<(BrainContainer, Option<ShadowCheckpoint>), String>>>>,
}

pub(super) struct LoadBrainOp {
    pub(super) slot_id: usize,
    pub(super) container: Arc<BrainContainer>,
    pub(super) ckpt: Option<Arc<ShadowCheckpoint>>,
    pub(super) done_tx: Mutex<Option<mpsc::Sender<Result<(), String>>>>,
}

pub(super) struct ResetSlotOp {
    pub(super) slot_id: usize,
    pub(super) done_tx: Mutex<Option<mpsc::Sender<Result<(), String>>>>,
}

pub(super) struct WorkerBus {
    pub(super) seq: u64,
    pub(super) shutdown: bool,
    pub(super) job: Option<Arc<Mutex<Option<DispatchedJob>>>>,
    /// Cloned lockstep command shared with all ranks (`Generate` or `.brain` save/load/reset)!
    pub(super) op: Option<WorkerOp>,
}

pub(super) struct JobSharedMeta {
    pub(super) prompt_ids: Vec<u32>,
    /// PR #49: Exact token- and ratio-2-slot provenance table emitted with `0 BPE drift`.
    pub(super) prompt_provenance: KvProvenanceTable,
    pub(super) sampling: SamplingParams,
    pub(super) reasoning_effort: ReasoningEffort,
    pub(super) ablate_scale: Option<f32>,
    pub(super) focus_scale: Option<f32>,
    pub(super) slot_id: usize,
    pub(super) use_dspark: bool,
    pub(super) ingest_only: bool,
    /// PR #50: Optional Quarantined Q-LLM grammar & `DSML_TOKEN_ID = -inf` logit mask spec.
    pub(super) quarantine: Option<dyalith_shield::QuarantineSpec>,
    /// PR #33 Pillar 3: Tokenized OpenAI `"prediction"` content for highest-priority `COPY_FIRST` drafting!
    pub(super) prediction_ids: Vec<u32>,
    /// PR #30 Pillar 2 (`OBS-11`): Optional read-only leading `<｜System｜> + tools` prefix capture position.
    pub(super) sys_prefix_capture_pos: usize,
    pub(super) sys_prefix_capture_out: Arc<Mutex<Option<BrainContainer>>>,
    pub(super) sys_prefix_capture_ik: Arc<Mutex<Vec<Option<([Vec<u8>; 4], [Vec<u8>; 4])>>>>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) live_tokens_generated: Arc<AtomicU64>,
    pub(super) event_tx: Mutex<Option<mpsc::Sender<StreamEvent>>>,
}

pub(super) struct EngineRuntime {
    pub(super) cfg: MayaConfig,
    pub(super) tok: Arc<Ds4Tokenizer>,
    pub(super) weights: Arc<SafeTensorsSet>,
    pub(super) ablation: Option<Arc<AblationVector>>,
    pub(super) focus: Option<Arc<FocusSteerVectors>>,
    pub(super) bus: Arc<(Mutex<WorkerBus>, Condvar)>,
    pub(super) handles: Vec<thread::JoinHandle<Result<(), String>>>,
    pub(super) slot_prefixes: Vec<Vec<u32>>,
    /// PR #49: Per-slot provenance tables mirrored alongside `slot_prefixes` for `stateful: true` continuations.
    pub(super) slot_provenance: Vec<KvProvenanceTable>,
    pub(super) slot_prompt_lens: Vec<usize>,
    pub(super) slot_last_tick: Vec<u64>,
    pub(super) slot_brains: Vec<Option<String>>,
    /// PR #47: Per-slot API-key tenant hash (`0` = unoccupied or unscoped) preventing cross-tenant KV reuse.
    pub(super) slot_tenants: Vec<u64>,
    /// PR #34 Pillar 3: Quantized milli-scale (`0` = unsteered) per slot so Focus toggling NEVER pollutes unsteered KV caches!
    pub(super) slot_focus_milli: Vec<i32>,
    pub(super) slot_tick: u64,
    /// PR #29 Pillar 1: bounded in-RAM LRU shadow store preserving evicted `>= 16K`-token KV sessions.
    pub(super) shadow_cache: KvShadowCache,
    /// PR #30 Pillar 2 (`OBS-11`): bounded in-RAM read-only system+tools prefix cache (`>= 256` tokens).
    pub(super) sys_prefix_cache: KvShadowCache,
    /// Track 9: optional Tier-3 persistent NVMe prefix cache (`--prefix-cache-dir`, CRC32 + SHA-256).
    pub(super) nvme_prefix_tier: Option<dyalith_kv::nvme_prefix_tier::NvmePrefixTier>,
    pub(super) nvme_prefix_hits: u64,
    pub(super) nvme_prefix_saves: u64,
}

/// PR #31 (`OBS-16`): Minimum partial-LCP overlap eligible for compaction/branch/retry KV rewind
/// (`4,096` tokens, and always strictly exceeding `sys_boundary_len + 256` so unrelated sessions
/// sharing a system prompt cleanly use `SystemPrefixCache` without hijacking each other's live slot!).
pub const PARTIAL_LCP_MIN_TOKENS: usize = 4_096;
/// PR #31 (`OBS-15(b)` / `OBS-16`): Non-CED prefill stride for compact (`<= 5.5 MiB`) exact window anchors.
pub const ANCHOR_PREFILL_STRIDE: usize = 8_192;
/// PR #31 (`OBS-15(b)` / `OBS-16`): Long-decode stride for compact (`<= 5.5 MiB`) exact window anchors.
pub const ANCHOR_DECODE_STRIDE: usize = 2_048;

/// PR #31 (`OBS-15(b)` / `OBS-16`) + PR #34 (`OBS-20`): Exact 0-LSB KV rewind plan chosen by [`plan_exact_kv_rewind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRewindPlan {
    /// Exact full continuation (`lcp == cur_logical_pos`, 0 ms, 0 rollback).
    ExactFull(usize),
    /// Ring-intact even-aligned partial-LCP rewind (`0 ms`, `O(1)` compress/index_k truncation, 0 window upload!).
    RingIntact(usize),
    /// Restore saved exact full 43-layer `KvWindowAnchor` (`<= 5.5 MiB` upload + `O(1)` truncation, `< 0.7 ms`).
    AnchorRestore { anchor_idx: usize, pos: usize },
    /// PR #34 (`OBS-20`): Restore saved exact 20-layer (`L0..19`) `CED` encoder-only `KvWindowAnchor`
    /// (`<= 2.50 MiB` upload + `O(1)` truncation of compressed banks `0..3` & `index_k`, `< 0.3 ms`),
    /// mathematically `0 ULP` bit-exact to a fresh cold `CED` prefill whenever `total_p - pos >= CED_DECODER_TAIL_MIN`!
    CedEncoderAnchorRestore { anchor_idx: usize, pos: usize },
    /// Restore saved exact `ckpt_pos` (e.g. stripped `<think>` checkpoint, `< 0.7 ms`).
    PrefillCheckpoint(usize),
    /// No exact reusable prefix available — full reset to 0.
    ColdReset,
}

impl KvRewindPlan {
    pub fn target_pos(self) -> usize {
        match self {
            KvRewindPlan::ExactFull(p)
            | KvRewindPlan::RingIntact(p)
            | KvRewindPlan::AnchorRestore { pos: p, .. }
            | KvRewindPlan::CedEncoderAnchorRestore { pos: p, .. }
            | KvRewindPlan::PrefillCheckpoint(p) => p,
            KvRewindPlan::ColdReset => 0,
        }
    }
}

/// PR #31 (`OBS-15(b)` / `OBS-16`) + PR #34 (`OBS-20`): Pure, mathematically exact KV rewind planner (`0`-LSB drift!).
#[allow(clippy::too_many_arguments)]
pub fn plan_exact_kv_rewind(
    p_ids: &[u32],
    slot_token_ids: &[u32],
    cur_logical_pos: usize,
    window_ring_floor: usize,
    ckpt_pos: usize,
    ckpt_token_ids: &[u32],
    anchors: &[KvWindowAnchor],
    effective_ctx_cap: usize,
) -> (KvRewindPlan, usize) {
    plan_exact_kv_rewind_with_ced(
        p_ids,
        slot_token_ids,
        cur_logical_pos,
        window_ring_floor,
        ckpt_pos,
        ckpt_token_ids,
        anchors,
        effective_ctx_cap,
        true,
        CED_DECODER_TAIL_MIN,
    )
}

/// PR #34 (`OBS-20`): Full `CED`-aware exact KV rewind planner supporting both full 43-layer anchors
/// and 20-layer `L0..19` encoder-only anchors captured during cold `CED` prefills (`0 ULP` bit-exact!).
#[allow(clippy::too_many_arguments)]
pub fn plan_exact_kv_rewind_with_ced(
    p_ids: &[u32],
    slot_token_ids: &[u32],
    cur_logical_pos: usize,
    window_ring_floor: usize,
    ckpt_pos: usize,
    ckpt_token_ids: &[u32],
    anchors: &[KvWindowAnchor],
    effective_ctx_cap: usize,
    ced_skip_allowed: bool,
    ced_tail_min: usize,
) -> (KvRewindPlan, usize) {
    let total_p = p_ids.len();
    if total_p <= 1 || total_p >= effective_ctx_cap || cur_logical_pos == 0 {
        return (KvRewindPlan::ColdReset, 0);
    }
    let committed_prefix = &slot_token_ids[..slot_token_ids.len().min(cur_logical_pos)];
    let raw_lcp = p_ids
        .iter()
        .zip(committed_prefix.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let max_reuse = raw_lcp.min(total_p - 1).min(cur_logical_pos);

    // Tier 1: Exact full continuation (0 ms, 0 rollback)
    if !committed_prefix.is_empty()
        && committed_prefix.len() == cur_logical_pos
        && max_reuse == cur_logical_pos
    {
        return (KvRewindPlan::ExactFull(cur_logical_pos), raw_lcp);
    }

    let mut best = KvRewindPlan::ColdReset;

    // Tier 2: Ring-intact even-aligned partial-LCP rewind (0 ms, 0 window upload!)
    let r_even = max_reuse & !1;
    if r_even > 0
        && r_even < cur_logical_pos
        && r_even.saturating_sub(WINDOW_SIZE) >= window_ring_floor
    {
        best = KvRewindPlan::RingIntact(r_even);
    }

    // Tier 3A (Full 43L) & Tier 3C (OBS-20 CED 20L Encoder-Only): Saved exact multi-anchor checkpoints!
    // NOTE: An `EncoderOnly20` anchor is `0 ULP` bit-exact whenever `ced_skip_allowed`, `a.pos % 2 == 0`,
    // and `total_p - a.pos >= ced_tail_min` (guaranteeing full `L20..39` decoder SWA warmup before generation!).
    let ckpt_tail_end = if total_p >= 66 { total_p - 2 } else { total_p };
    for (idx, a) in anchors.iter().enumerate() {
        if a.pos <= best.target_pos() || a.pos > max_reuse || a.pos > cur_logical_pos || a.window_bytes.is_empty() {
            continue;
        }
        if a.is_full() {
            best = KvRewindPlan::AnchorRestore { anchor_idx: idx, pos: a.pos };
        } else if ced_skip_allowed
            && a.valid_layers as usize >= CED_DECODER_START_LAYER
            && a.pos % 2 == 0
            && ckpt_tail_end.saturating_sub(a.pos) >= ced_tail_min
        {
            best = KvRewindPlan::CedEncoderAnchorRestore { anchor_idx: idx, pos: a.pos };
        }
    }

    // Tier 3B: Saved exact stripped-`<think>` prefill checkpoint (`ckpt_pos`)
    if ckpt_pos > best.target_pos()
        && ckpt_pos < total_p
        && ckpt_pos <= cur_logical_pos
        && ckpt_token_ids.len() == ckpt_pos
        && p_ids[..ckpt_pos] == ckpt_token_ids[..]
    {
        best = KvRewindPlan::PrefillCheckpoint(ckpt_pos);
    }

    (best, raw_lcp)
}

/// PR #31 (`OBS-16`): Classification of how an incoming prompt maps onto the chosen GPU slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSelectMatch {
    /// True multi-turn continuation (`lcp >= prev_prompt_len - 4`).
    ExactContinuation,
    /// Compaction / branch / retry matching `lcp >= max(PARTIAL_LCP_MIN_TOKENS, sys_boundary_len + 256)`.
    PartialLcp { lcp: usize, spill_before_rewind: bool },
    /// Cold or victim slot (no reusable GPU prefix; eligible for `shadow_cache` / `sys_prefix_cache` restore).
    ColdOrEvict,
}

/// PR #31 (`OBS-16`): Smart slot selection combining Tier 1 exact continuation, Tier 2 protected
/// partial-LCP compaction/branch reuse, and Tier 3 PR #29 cost-aware giant-slot eviction protection!
///
/// Protection invariants:
/// - Never matches a shared system+tools prompt (`lcp <= sys_boundary_len + 256`) as a partial-LCP hit
///   (those requests cleanly take a free/cheap slot and hit `SystemPrefixCache` in `~4 ms`!).
/// - Never truncates a giant (`>= 64K`) active slot for a tiny (`< 25%` and `< 64K`) overlap when an empty
///   or small (`< 16K`) slot is available to serve the request without destroying the giant session!
/// - Whenever a `>= 16K` slot IS rewound in place by `>= 4K` tokens, sets `spill_before_rewind = true`
///   so the original longer branch is preserved intact in `KvShadowCache` before truncation!
pub fn select_slot_for_prompt_with_partial_lcp(
    prompt_ids: &[u32],
    sys_boundary_len: usize,
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
) -> (usize, SlotSelectMatch) {
    let unscoped = vec![0u64; slot_prefixes.len()];
    select_slot_for_prompt_with_partial_lcp_for_tenant(
        0,
        prompt_ids,
        sys_boundary_len,
        slot_prefixes,
        slot_prompt_lens,
        slot_last_tick,
        slot_brains,
        &unscoped,
    )
}

/// PR #47: Tenant-isolated variant of [`select_slot_for_prompt_with_partial_lcp`].
/// When `tenant_id != 0`, Tier 1 (`ExactContinuation`) and Tier 2 (`PartialLcp`) strictly match ONLY
/// slots owned by `tenant_id` (`slot_tenants[s] == tenant_id`), eliminating cross-tenant KV prefix reuse
/// and TTFT timing side-channels!
#[allow(clippy::too_many_arguments)]
pub fn select_slot_for_prompt_with_partial_lcp_for_tenant(
    tenant_id: u64,
    prompt_ids: &[u32],
    sys_boundary_len: usize,
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
    slot_tenants: &[u64],
) -> (usize, SlotSelectMatch) {
    let tenant_matches = |s: usize| -> bool {
        tenant_id == 0 || slot_tenants.get(s).copied().unwrap_or(0) == tenant_id
    };

    // Tier 1: Exact multi-turn continuation (strictly same tenant when isolated!)
    let mut best_exact: Option<(usize, usize)> = None;
    for (s, prev) in slot_prefixes.iter().enumerate() {
        if !tenant_matches(s) {
            continue;
        }
        let plen = slot_prompt_lens.get(s).copied().unwrap_or(prev.len());
        if let Some(lcp) = slot_continuation_lcp(prompt_ids, prev, plen) {
            if best_exact.map_or(true, |(_, bl)| lcp > bl) {
                best_exact = Some((s, lcp));
            }
        }
    }
    if let Some((s, _)) = best_exact {
        return (s, SlotSelectMatch::ExactContinuation);
    }

    // Tier 2 (OBS-16): High-value partial-LCP match (strictly same tenant + beating SystemPrefixCache!)
    let eff_min = PARTIAL_LCP_MIN_TOKENS.max(sys_boundary_len.saturating_add(256));
    let has_cheap_alt = slot_prefixes
        .iter()
        .enumerate()
        .any(|(s, p)| {
            p.is_empty()
                || (tenant_matches(s)
                    && p.len() < GIANT_SLOT_PROTECTION_TOKENS
                    && slot_brains.get(s).and_then(|b| b.as_ref()).is_none())
        });
    let max_lcp_cap = prompt_ids.len().saturating_sub(1);
    let mut best_partial: Option<(usize, usize, bool)> = None;
    for (s, prev) in slot_prefixes.iter().enumerate() {
        if !tenant_matches(s) || prev.len() < eff_min {
            continue;
        }
        let lcp = prompt_ids
            .iter()
            .zip(prev.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_lcp_cap);
        if lcp < eff_min {
            continue;
        }
        // Protect a giant (`>= 64K`) active slot from being truncated for a tiny overlap when a cheap slot exists!
        if prev.len() >= 65_536 && lcp.saturating_mul(4) < prev.len() && lcp < 65_536 && has_cheap_alt {
            continue;
        }
        let spill = prev.len() >= SHADOW_MIN_TOKENS_DEFAULT
            && prev.len().saturating_sub(lcp) >= PARTIAL_LCP_MIN_TOKENS;
        if best_partial.map_or(true, |(_, bl, _)| lcp > bl) {
            best_partial = Some((s, lcp, spill));
        }
    }
    if let Some((s, lcp, spill_before_rewind)) = best_partial {
        return (s, SlotSelectMatch::PartialLcp { lcp, spill_before_rewind });
    }

    // Tier 3: Empty slot or cost-aware victim selection (same-tenant cheap slots preferred over foreign slots!)
    let (victim, _) = select_slot_for_prompt_cost_aware_for_tenant(
        tenant_id,
        prompt_ids,
        slot_prefixes,
        slot_prompt_lens,
        slot_last_tick,
        slot_brains,
        slot_tenants,
    );
    (victim, SlotSelectMatch::ColdOrEvict)
}

/// Check whether `prompt_ids` is a true multi-turn continuation of slot `prev` (allowing stripped `<think>`).
#[inline]
pub(super) fn slot_continuation_lcp(prompt_ids: &[u32], prev: &[u32], prev_prompt_len: usize) -> Option<usize> {
    if prev.is_empty() {
        return None;
    }
    let lcp = prompt_ids
        .iter()
        .zip(prev.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let req_min = prev_prompt_len.saturating_sub(4);
    let is_cont = lcp >= req_min && (lcp >= 16 || lcp == prev.len());
    if is_cont {
        Some(lcp)
    } else {
        None
    }
}

/// PR #29 Pillar 1 Cost-Aware Victim Protection (`select_slot_for_prompt_cost_aware`):
/// - **Tier 1 (True conversation continuation):** slot with longest `lcp` matching past previous prompt -> `(s, true)`.
/// - **Tier 2 (New conversation -> empty slot first):** NEVER evicts any live slot while an empty slot exists -> `(s, false)`.
/// - **Tier 3 (All slots occupied -> Cost-Aware Protection):**
///   Strongly protects giant hot sessions (`>= 16K`, and especially `>= 64K`!) from eviction by short `1K–4K`
///   requests: always prefers evicting small unprotected slots (`< 16K`, no brain) -> small named brains ->
///   medium-long slots (`16K..64K`) -> giant slots (`>= 64K`), using LRU within each cost tier!
pub fn select_slot_for_prompt_cost_aware(
    prompt_ids: &[u32],
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
) -> (usize, bool) {
    let unscoped = vec![0u64; slot_prefixes.len()];
    select_slot_for_prompt_cost_aware_for_tenant(
        0,
        prompt_ids,
        slot_prefixes,
        slot_prompt_lens,
        slot_last_tick,
        slot_brains,
        &unscoped,
    )
}

/// PR #47: Tenant-isolated variant of [`select_slot_for_prompt_cost_aware`].
pub fn select_slot_for_prompt_cost_aware_for_tenant(
    tenant_id: u64,
    prompt_ids: &[u32],
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
    slot_tenants: &[u64],
) -> (usize, bool) {
    let tenant_matches = |s: usize| -> bool {
        tenant_id == 0 || slot_tenants.get(s).copied().unwrap_or(0) == tenant_id
    };
    let mut best_slot = None;
    let mut best_lcp = 0usize;
    for (s, prev) in slot_prefixes.iter().enumerate() {
        if !tenant_matches(s) {
            continue;
        }
        let plen = slot_prompt_lens.get(s).copied().unwrap_or(prev.len());
        if let Some(lcp) = slot_continuation_lcp(prompt_ids, prev, plen) {
            if lcp > best_lcp {
                best_lcp = lcp;
                best_slot = Some(s);
            }
        }
    }
    if let Some(s) = best_slot {
        return (s, true);
    }
    if let Some(empty_s) = slot_prefixes.iter().position(|p| p.is_empty()) {
        return (empty_s, false);
    }
    let victim = (0..slot_prefixes.len())
        .min_by_key(|&s| {
            let len = slot_prefixes[s].len();
            let has_brain = slot_brains.get(s).and_then(|b| b.as_ref()).is_some();
            let cost_tier: u8 = if len < GIANT_SLOT_PROTECTION_TOKENS {
                if has_brain { 1 } else { 0 }
            } else if len < 65_536 {
                2
            } else {
                3
            };
            let tick = slot_last_tick.get(s).copied().unwrap_or(0);
            (cost_tier, tick, len)
        })
        .unwrap_or(0);
    (victim, false)
}

/// PR #41 Pillar 0 (`OBS-31`): Prefix-continuation & cost-aware KV slot selector for concurrent
/// `ContBatch` (`B >= 2`) admission, restricted strictly to idle (`!slot_in_flight[s]`) slots!
pub fn select_cont_slot_for_prompt(
    req_slot: Option<usize>,
    prompt_ids: &[u32],
    sys_boundary_len: usize,
    slot_in_flight: &[bool],
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
) -> Option<usize> {
    let unscoped = vec![0u64; slot_prefixes.len()];
    select_cont_slot_for_prompt_for_tenant(
        0,
        req_slot,
        prompt_ids,
        sys_boundary_len,
        slot_in_flight,
        slot_prefixes,
        slot_prompt_lens,
        slot_last_tick,
        slot_brains,
        &unscoped,
    )
}

/// PR #47: Tenant-isolated concurrent `ContBatch` slot selector (never reuses another tenant's KV slot!).
#[allow(clippy::too_many_arguments)]
pub fn select_cont_slot_for_prompt_for_tenant(
    tenant_id: u64,
    req_slot: Option<usize>,
    prompt_ids: &[u32],
    sys_boundary_len: usize,
    slot_in_flight: &[bool],
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
    slot_brains: &[Option<String>],
    slot_tenants: &[u64],
) -> Option<usize> {
    let n_slots = slot_prefixes.len().min(slot_in_flight.len());
    if n_slots == 0 {
        return None;
    }
    let tenant_matches = |s: usize| -> bool {
        tenant_id == 0 || slot_tenants.get(s).copied().unwrap_or(0) == tenant_id
    };
    let free_slots: Vec<usize> = (0..n_slots).filter(|&s| !slot_in_flight[s]).collect();
    if free_slots.is_empty() {
        return None;
    }
    // Explicit user-requested slot honored if idle and owned (or empty).
    if let Some(req_s) = req_slot {
        let sm = req_s % n_slots;
        let slot_t = slot_tenants.get(sm).copied().unwrap_or(0);
        if !slot_in_flight[sm] && (tenant_id == 0 || slot_t == 0 || slot_t == tenant_id) {
            return Some(sm);
        }
    }

    // Tier 1: Exact multi-turn continuation among idle own-tenant slots.
    let mut best_exact: Option<(usize, usize)> = None;
    for &s in &free_slots {
        if !tenant_matches(s) {
            continue;
        }
        let prev = &slot_prefixes[s];
        let plen = slot_prompt_lens.get(s).copied().unwrap_or(prev.len());
        if let Some(lcp) = slot_continuation_lcp(prompt_ids, prev, plen) {
            if best_exact.map_or(true, |(_, bl)| lcp > bl) {
                best_exact = Some((s, lcp));
            }
        }
    }
    if let Some((s, _)) = best_exact {
        return Some(s);
    }

    // Tier 2: High-value partial-LCP match among idle own-tenant slots (strictly beating SystemPrefixCache).
    let eff_min = PARTIAL_LCP_MIN_TOKENS.max(sys_boundary_len.saturating_add(256));
    let has_cheap_alt = free_slots.iter().any(|&s| {
        let p = &slot_prefixes[s];
        p.is_empty()
            || (tenant_matches(s)
                && p.len() < GIANT_SLOT_PROTECTION_TOKENS
                && slot_brains.get(s).and_then(|b| b.as_ref()).is_none())
    });
    let max_lcp_cap = prompt_ids.len().saturating_sub(1);
    let mut best_partial: Option<(usize, usize)> = None;
    for &s in &free_slots {
        if !tenant_matches(s) {
            continue;
        }
        let prev = &slot_prefixes[s];
        if prev.len() < eff_min {
            continue;
        }
        let lcp = prompt_ids
            .iter()
            .zip(prev.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_lcp_cap);
        if lcp < eff_min {
            continue;
        }
        if prev.len() >= 65_536 && lcp.saturating_mul(4) < prev.len() && lcp < 65_536 && has_cheap_alt {
            continue;
        }
        if best_partial.map_or(true, |(_, bl)| lcp > bl) {
            best_partial = Some((s, lcp));
        }
    }
    if let Some((s, _)) = best_partial {
        return Some(s);
    }

    // Tier 3: Empty idle slot first (0 eviction!).
    if let Some(&empty_s) = free_slots.iter().find(|&&s| slot_prefixes[s].is_empty()) {
        return Some(empty_s);
    }

    // Tier 4: Cost-aware victim protection among idle slots (when tenant-isolated, NEVER pick a foreign-tenant
    // slot in `ContBatch` because `ContBatch` cannot invoke `dispatch_reset_slot_locked` while workers are busy!).
    let eligible: Vec<usize> = if tenant_id != 0 {
        free_slots
            .into_iter()
            .filter(|&s| {
                let st = slot_tenants.get(s).copied().unwrap_or(0);
                st == 0 || st == tenant_id
            })
            .collect()
    } else {
        free_slots
    };
    eligible
        .into_iter()
        .min_by_key(|&s| {
            let len = slot_prefixes[s].len();
            let has_brain = slot_brains.get(s).and_then(|b| b.as_ref()).is_some();
            let cost_tier: u8 = if len < GIANT_SLOT_PROTECTION_TOKENS {
                if has_brain { 1 } else { 0 }
            } else if len < 65_536 {
                2
            } else {
                3
            };
            let tick = slot_last_tick.get(s).copied().unwrap_or(0);
            (cost_tier, tick, len)
        })
}

/// Backward-compatible wrapper selecting the best KV slot for `prompt_ids`.
pub(super) fn select_slot_for_prompt(
    prompt_ids: &[u32],
    slot_prefixes: &[Vec<u32>],
    slot_prompt_lens: &[usize],
    slot_last_tick: &[u64],
) -> usize {
    let no_brains: Vec<Option<String>> = vec![None; slot_prefixes.len()];
    select_slot_for_prompt_cost_aware(
        prompt_ids,
        slot_prefixes,
        slot_prompt_lens,
        slot_last_tick,
        &no_brains,
    )
    .0
}

impl EngineRuntime {
    pub(super) fn shutdown_workers(&mut self) {
        {
            let (lock, cv) = &*self.bus;
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            g.seq += 1;
            cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for EngineRuntime {
    fn drop(&mut self) {
        self.shutdown_workers();
    }
}

/// OBS-14 P0 Classifier: Returns `true` for unrecoverable GPU hardware/channel/semaphore faults
/// that corrupt the Volta channel or desynchronize a multi-GPU TP lockstep group.
pub fn is_fatal_gpu_error(err: &str) -> bool {
    let lo = err.to_ascii_lowercase();
    lo.contains("gpu semaphore timeout")
        || lo.contains("xid")
        || lo.contains("mmu")
        || lo.contains("dma timeout")
        || lo.contains("dma wait")
        || lo.contains("compute_wait")
        || lo.contains("channel")
        || lo.contains("nvrm")
        || lo.contains("device lost")
        || lo.contains("ioctl")
}
