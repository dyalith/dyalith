//! Makespan-balanced heterogeneous GPU/PCIe/AVX-512 execution & Top-512 slicing planners.
//!
//! ## Scientific Lineage
//! - **L. V. Kantorovich** (*Mathematical Methods of Organizing and Planning Production*,
//!   Leningrad State Univ., 1939; *Uspekhi Mat. Nauk*, 1948) — optimal heterogeneous resource
//!   allocation and makespan-balanced scheduling under capacity constraints. See `FOUNDATIONS.md`.

use dyalith_runtime::multi_volta::{EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES};
use dyalith_kv::kv_store::{
    CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, INDEX_TOPK, WINDOW_RING_CAP, WINDOW_SIZE,
};

use super::constants::{
    DSPARK_BLOCK, HC_MULT, HIDDEN_DIM, MOE_INTER, PF_MAX_C, PF_MOE_MAX_BATCH, PF_MULTI_CHUNK_UNIT,
    PF_MULTI_MAX_C, TOP_K,
};

/// PR #29 Pillar 2: choose optimal concurrent GPU Top-512 slice count across Volta's 80 SMs
/// (`S = 1` when `loc_len <= 4,096` or `cm >= 80`; up to `32` slices for `250K–1M` decode!).
#[inline]
pub fn choose_topk512_slices(loc_len: usize, cm: usize) -> usize {
    const TARGET_CTAS: usize = 80;
    if loc_len <= 4_096 || cm == 0 || cm >= TARGET_CTAS {
        1
    } else {
        let by_len = (loc_len + 4_095) / 4_096;
        let by_sms = (TARGET_CTAS + cm - 1) / cm;
        by_len.min(by_sms).clamp(1, 32)
    }
}

/// PR #29 Pillar 2: bit-exact merge of `n_slices` GPU Top-512 outputs (each `cm * 512` `(gid_u32, score_f32)`
/// pairs laid out as `[s, ri, 0..512]`) into `[ri, 0..512]`, matching `f32::total_cmp` + ascending `gid`!
pub fn merge_sliced_topk512_rows(
    src_pairs: &[f32],
    dst_pairs: &mut [f32],
    cm: usize,
    n_slices: usize,
) {
    let pair_floats = INDEX_TOPK * 2;
    debug_assert!(src_pairs.len() >= n_slices * cm * pair_floats);
    debug_assert!(dst_pairs.len() >= cm * pair_floats);
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(n_slices * INDEX_TOPK);
    for ri in 0..cm {
        cands.clear();
        for s in 0..n_slices {
            let base = (s * cm + ri) * pair_floats;
            let sl = &src_pairs[base..base + pair_floats];
            for i in 0..INDEX_TOPK {
                let gid = sl[2 * i].to_bits();
                if gid != u32::MAX {
                    cands.push((gid, sl[2 * i + 1]));
                }
            }
        }
        if cands.len() > INDEX_TOPK {
            cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            cands.truncate(INDEX_TOPK);
        }
        let out = &mut dst_pairs[ri * pair_floats..(ri + 1) * pair_floats];
        for i in 0..INDEX_TOPK {
            if i < cands.len() {
                out[2 * i] = f32::from_bits(cands[i].0);
                out[2 * i + 1] = cands[i].1;
            } else {
                out[2 * i] = f32::from_bits(u32::MAX);
                out[2 * i + 1] = f32::NEG_INFINITY;
            }
        }
    }
}

/// PR #29 Pillar 2: smooth lossless adaptive `DSpark` draft depth clamping across acceptance regimes
/// (specifically preventing low-accept `200K+` / `temp > 0` turns at `ema_acc < 2.8` from wasting
/// `M = 4` verification + 250K Indexer latency on rejected tail drafts!).
/// Returns `(max_drafts, chain_ok, eff_r1_cut_prob)`.
pub fn resolve_adaptive_dspark_limits(
    ema_acc: f64,
    ema_gpu_hit: f64,
    dspark_adapt_thr: f64,
    max_rounds: usize,
    rem_budget: usize,
    ctx_headroom: usize,
    adaptive: bool,
    base_r1_cut_prob: f32,
) -> (usize, bool, f32) {
    let cap_rem = rem_budget.max(1);
    let cap_ctx = ctx_headroom.max(1);
    let (mut max_drafts, mut chain_ok) = if ema_gpu_hit >= 0.70 {
        (
            (DSPARK_BLOCK * max_rounds).min(cap_rem).min(cap_ctx),
            rem_budget > DSPARK_BLOCK && ema_gpu_hit >= 0.82,
        )
    } else if ema_gpu_hit >= 0.55 {
        (4usize.min(cap_rem).min(cap_ctx), false)
    } else {
        (3usize.min(cap_rem).min(cap_ctx), false)
    };
    let mut eff_cut = base_r1_cut_prob;
    if adaptive {
        if ema_acc < 2.15 {
            max_drafts = max_drafts.min(1);
            chain_ok = false;
            eff_cut = eff_cut.max(0.30);
        } else if ema_acc < 2.80 {
            max_drafts = max_drafts.min(2);
            chain_ok = false;
            eff_cut = eff_cut.max(0.25);
        } else if ema_acc < dspark_adapt_thr {
            max_drafts = max_drafts.min(3);
            chain_ok = false;
        }
    }
    (max_drafts, chain_ok, eff_cut)
}

/// PR #29 Pillar 3: unified medium/medium-long prefill 2-bit MoE schedule closing the `C = 1,537..8,192`
/// latency cliff while keeping `C <= 1,536` 100% identical to PR #27!
/// Returns `(pf_2bit_med_cpu, cpu_tok_limit, cpu_max_exp, cpu_tok_budget, eff_direct_max_n)`.
pub fn resolve_prefill_2bit_schedule(
    c_len: usize,
    is_warm_layer: bool,
    med_eligible: bool,
    base_direct_max_n: usize,
    direct_max_n_from_env: bool,
) -> (bool, usize, usize, usize, usize) {
    let pf_2bit_med_cpu = med_eligible && c_len <= 8_192;
    if pf_2bit_med_cpu && c_len <= 1_536 {
        (
            true,
            8,
            (c_len / 11).clamp(32, 110),
            (c_len / 3).clamp(112, 440),
            base_direct_max_n,
        )
    } else if pf_2bit_med_cpu {
        // Medium-long `C = 1,537..8,192`: keep socket-deduplicated smallest-first AVX-512 offload active
        // AND widen zero-unpack `W_hmma` direct cutoff (`48`) so `33..48`-tok experts skip 9.6 MB unpack + pad_m=64!
        let tok_lim = (c_len / 192).clamp(8, 24);
        let max_exp = (c_len / 16).clamp(80, 140);
        let tok_budget = (c_len / 4).clamp(440, 1_152);
        let eff_direct = if direct_max_n_from_env {
            base_direct_max_n
        } else {
            base_direct_max_n.max(48)
        };
        (true, tok_lim, max_exp, tok_budget, eff_direct)
    } else {
        let max_exp = if is_warm_layer { 20 } else { 24 };
        let tok_budget = if is_warm_layer { 240 } else { 320 };
        (false, 64, max_exp, tok_budget, base_direct_max_n)
    }
}

/// PR #35 (`OBS-23`): Warm-delta tail-borrowed prefill band (`2K..16K` tokens) keeping all `L0..39`
/// KV 100% bit-exact (NO CED skip) while eliminating the `#302` `8.3K` cliff and `W_hmma` pack/unpack double-work!
pub const OBS23_WARM_DELTA_MIN_TOKENS: usize = 2_048;
pub const OBS23_WARM_DELTA_MAX_TOKENS: usize = 16_384;

/// PR #35 (`OBS-23`): Extended prefill 2-bit MoE schedule covering `2K..16K` warm deltas seamlessly
/// when direct row-major raw-MXFP4 streaming (`has_raw_stream`) is active, while keeping `C <= 1,536`
/// and legacy callers of [`resolve_prefill_2bit_schedule`] 100% unchanged!
/// Returns `(pf_2bit_med_cpu, cpu_tok_limit, cpu_max_exp, cpu_tok_budget, eff_direct_max_n)`.
pub fn resolve_prefill_2bit_schedule_v2(
    c_len: usize,
    is_warm_layer: bool,
    med_eligible: bool,
    has_raw_stream: bool,
    base_direct_max_n: usize,
    direct_max_n_from_env: bool,
) -> (bool, usize, usize, usize, usize) {
    if !has_raw_stream || c_len <= 1_536 {
        return resolve_prefill_2bit_schedule(
            c_len,
            is_warm_layer,
            med_eligible,
            base_direct_max_n,
            direct_max_n_from_env,
        );
    }
    if med_eligible && c_len <= OBS23_WARM_DELTA_MAX_TOKENS {
        // OBS-23 (`1.5K..16K`): keep socket-deduplicated smallest-first AVX-512 offload active across the
        // entire 2K..16K warm-delta band (closing the 8.3K `#302` cliff!) while heavy streaming cold experts
        // (`n_val > eff_direct`) fly through zero-unpack direct raw-MXFP4 row-major `HMMA.884`!
        let tok_lim = (c_len / 192).clamp(8, 32);
        let max_exp = (c_len / 16).clamp(80, 160);
        let tok_budget = (c_len / 4).clamp(440, 1_600);
        let eff_direct = if direct_max_n_from_env {
            base_direct_max_n
        } else {
            base_direct_max_n.max(48)
        };
        (true, tok_lim, max_exp, tok_budget, eff_direct)
    } else {
        let max_exp = if is_warm_layer { 20 } else { 24 };
        let tok_budget = if is_warm_layer { 240 } else { 320 };
        (false, 64, max_exp, tok_budget, base_direct_max_n)
    }
}

/// Snap a `ColdCoopPlan` `32`-col split `div_k` to a valid `128`-col boundary (`s_2bit` packs 4 blocks/byte,
/// so `NumaExpertStore2Bit::expert_div_tail_view` requires `div_k % 128 == 0`, and GPU HMMA stays fast at `% 64 == 0`).
/// When `div_k + 64 >= inter_loc` (e.g. `>= 512` on `TP=4` `inter_loc = 576`), promote to full `inter_loc` on GPU
/// since the full expert is already uploaded to the VRAM streaming slot!
#[inline]
pub const fn snap_cold_coop_div_k(div_k: usize, inter_loc: usize) -> usize {
    if div_k == 0 || inter_loc == 0 {
        return 0;
    }
    if div_k + 64 >= inter_loc {
        return inter_loc;
    }
    let snapped = (div_k + 64) & !127;
    if snapped >= inter_loc {
        inter_loc
    } else {
        snapped
    }
}

/// PR #30 Pillar 3B: Warm short follow-up threshold (`RAM_KNOWN = 60` new tokens; extended to `80` when
/// `prefix_reused > 0` so short follow-ups avoid heavy `forward_prefill_superchunk` setup/drain!).
pub const SHORT_FOLLOWUP_MAX_TOKENS: usize = 60;
pub const WARM_FOLLOWUP_SUPERCHUNK_MIN: usize = 96;

/// PR #44 Pillar 2: Zero-borrow Medium-Delta Prefill fast path bounds (`M = 96..1024` when `prefix_reused > 0`).
/// Keeps ALL `6,332` decode expert slots intact (`0` tail-borrow, `0` LRU thrash) and processes warm tool-turn
/// deltas in `EXACT_MOE_MAX_M = 32`-token zero-borrow tiles with simultaneous GPU + 43-core AVX-512 cold MoE!
pub const MED_DELTA_FAST_MIN_TOKENS: usize = 96;
pub const MED_DELTA_FAST_MAX_TOKENS: usize = 1_024;
pub const MED_DELTA_ZERO_BORROW_CHUNK: usize = 32;

/// PR #44 Pillar 2: Runtime flag `VOLTA_MED_DELTA_FAST` (default ON `true`; set `=0` to force legacy superchunk).
pub fn resolve_med_delta_fast_enabled() -> bool {
    std::env::var("VOLTA_MED_DELTA_FAST")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true)
}

/// PR #44 Pillar 2: Runtime flag `VOLTA_HELPER_CACHE_FREEZE` (default ON `true`): freezes `Sess-EWMA`/`SeqMoE`
/// & SLRU evictions during short background helper calls (`temp == 0.0 && max_tokens <= 16`).
pub fn resolve_helper_cache_freeze_enabled() -> bool {
    std::env::var("VOLTA_HELPER_CACHE_FREEZE")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true)
}

/// PR #44 Pillar 2: True when a request is a short deterministic background helper/classifier call
/// (`temperature == 0.0 && max_tokens <= 16`) that MUST NOT pollute the main session's `Sess-EWMA`/`SeqMoE` state!
#[inline]
pub fn is_short_helper_request(temperature: f32, max_tokens: usize) -> bool {
    temperature == 0.0 && max_tokens <= 16
}

/// PR #44 Pillar 2: Unified prefill dispatch mode (`ShortBackbone`, `MedDeltaZeroBorrow`, `Superchunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillDispatchMode {
    ShortBackbone { chunk: usize },
    MedDeltaZeroBorrow { chunk: usize },
    Superchunk { chunk: usize },
}

/// PR #44 Pillar 2: Select between `ShortBackbone` (`< 96`), `MedDeltaZeroBorrow` (`96..=1024`, `prefix_reused > 0`,
/// `0` tail-borrow, `M = 32` tiles), and full `Superchunk` (`> 1024` or cold `prefix_reused == 0`)!
#[allow(clippy::too_many_arguments)]
pub fn resolve_med_delta_prefill_plan(
    rem_to_target: usize,
    total_new_tokens: usize,
    prefix_reused: usize,
    fast_prefill: bool,
    pf_max_c: usize,
    exact_moe: bool,
    prefill_max_chunk: usize,
    med_delta_fast: bool,
) -> PrefillDispatchMode {
    if med_delta_fast
        && prefix_reused > 0
        && total_new_tokens >= MED_DELTA_FAST_MIN_TOKENS
        && total_new_tokens <= MED_DELTA_FAST_MAX_TOKENS
    {
        return PrefillDispatchMode::MedDeltaZeroBorrow {
            chunk: rem_to_target.min(MED_DELTA_ZERO_BORROW_CHUNK).max(1),
        };
    }
    let (use_sc, chunk) = resolve_short_followup_prefill_plan_max_c(
        rem_to_target,
        total_new_tokens,
        prefix_reused,
        fast_prefill,
        pf_max_c,
        exact_moe,
        prefill_max_chunk,
    );
    if use_sc {
        PrefillDispatchMode::Superchunk { chunk }
    } else {
        PrefillDispatchMode::ShortBackbone { chunk }
    }
}

/// PR #30 Pillar 3B: Unified short-follow-up & superchunk selector returning `(use_superchunk, chunk_len)`.
///
/// - On our bare-metal `sm_70` SASS engine (`HMMA.884` `16×32×64` tile = `gy = 1` for ALL `m ∈ 1..=16`),
///   warm follow-ups (`<= 60`..`80` new tokens) stay on the low-overhead `forward_backbone` decode fast path
///   in `m <= 16` tiles (`3×` fewer 40-layer traversals & `3×` fewer 250K–393K Top-512 index scans than `m = 6`!),
///   NEVER incurring `forward_prefill_superchunk` setup/promo-drain overhead!
/// - Cold prompts (`prefix_reused == 0`) enter `forward_prefill_superchunk` at `rem >= 64` so medium prompts
///   NEVER thrash the decode SLRU pool.
pub fn resolve_short_followup_prefill_plan(
    rem_to_target: usize,
    total_new_tokens: usize,
    prefix_reused: usize,
    fast_prefill: bool,
    has_pf_buf: bool,
    exact_moe: bool,
    prefill_max_chunk: usize,
) -> (bool, usize) {
    resolve_short_followup_prefill_plan_max_c(
        rem_to_target,
        total_new_tokens,
        prefix_reused,
        fast_prefill,
        if has_pf_buf { PF_MAX_C } else { 0 },
        exact_moe,
        prefill_max_chunk,
    )
}

/// PR #32 Pillar 2: Generalized short-follow-up & multi-chunk super-batch selector (`pf_max_c <= 65,536`!).
#[allow(clippy::too_many_arguments)]
pub fn resolve_short_followup_prefill_plan_max_c(
    rem_to_target: usize,
    total_new_tokens: usize,
    prefix_reused: usize,
    fast_prefill: bool,
    pf_max_c: usize,
    exact_moe: bool,
    prefill_max_chunk: usize,
) -> (bool, usize) {
    let warm_short = prefix_reused > 0 && total_new_tokens < WARM_FOLLOWUP_SUPERCHUNK_MIN;
    let use_superchunk = fast_prefill && pf_max_c >= 64 && rem_to_target >= 64 && !warm_short;
    if use_superchunk {
        return (true, rem_to_target.min(pf_max_c));
    }
    let chunk = if !exact_moe && prefill_max_chunk >= 64 && rem_to_target >= 128 && !warm_short {
        128
    } else if !exact_moe && prefill_max_chunk >= 64 && rem_to_target >= 64 && !warm_short {
        64
    } else {
        rem_to_target.min(16)
    };
    (false, chunk)
}

/// PR #32 Pillar 2 & 3: Plan exact `(plan_max_c, n_borrow_slots, hc_split)` for borrowing contiguous
/// tail slots `[cap - n_borrow .. cap)` from `VramExpertPool2Bit` (`w1_va`, `w3_va`, `w2_va`) during
/// multi-chunk layer-by-layer prefill (`c_len <= 65,536` = `8 × 8,192` chunks matching `PLI V-4`!).
///
/// Guarantees:
/// - `hc_split` is ALWAYS a multiple of `512` (or `== max_c` when `max_c <= 512`), so NO Phase A1/A1.2/C/Engram
///   sub-chunk ever straddles `hc_x_lo` (`w1_tail`) and `hc_x_hi` (`w3_tail`)!
/// - All `w2_tail` allocations (`pre_in..topk_idxs + tmp_2bit`) fit strictly inside `n_borrow * w1_bytes_per_slot`.
/// - Leaves at least `min_keep = (cap_slots / 3).min(2048).max(6)` hot decode slots untouched in VRAM!
pub fn plan_tail_borrowed_prefill(
    c_len: usize,
    cap_slots: usize,
    w1_bytes_per_slot: usize,
    alloc_2bit_tmp: bool,
) -> Option<(usize, usize, usize)> {
    if c_len == 0 || cap_slots < 16 || w1_bytes_per_slot == 0 {
        return None;
    }
    let align256 = |n: usize| (n + 255) & !255;
    let max_c = c_len.clamp(64, PF_MULTI_MAX_C);
    let hc_split = if max_c <= 512 {
        max_c
    } else {
        ((((max_c + 1) / 2) + 511) & !511).min(max_c)
    };
    let hi_rows = max_c - hc_split;
    let hc_lo_bytes = align256(hc_split * HC_MULT * HIDDEN_DIM * 4);
    let hc_hi_bytes = align256(hi_rows * HC_MULT * HIDDEN_DIM * 4);
    let pad_c = max_c + 8;
    let tok_buf_cap = (max_c * TOP_K).max(PF_MOE_MAX_BATCH);
    let topk_cols_max = WINDOW_SIZE + INDEX_TOPK + 16;

    let mut w2_need = 0usize;
    w2_need += align256(max_c * HC_MULT * 4); // pre_in
    w2_need += align256(max_c * HC_MULT * 4); // ffn_pre
    w2_need += align256(max_c * HC_MULT * 4); // ffn_post
    w2_need += align256(max_c * 16 * 4);      // ffn_comb
    w2_need += align256(pad_c * HIDDEN_DIM * 2); // ffn_norm_f16
    w2_need += align256(pad_c * HIDDEN_DIM * 4); // ffn_out_f32
    w2_need += align256(PF_MOE_MAX_BATCH * HIDDEN_DIM * 2); // moe_x_f16
    w2_need += align256(PF_MOE_MAX_BATCH * MOE_INTER * 4);  // moe_g_f32
    w2_need += align256(PF_MOE_MAX_BATCH * MOE_INTER * 4);  // moe_u_f32
    w2_need += align256(PF_MOE_MAX_BATCH * MOE_INTER * 2);  // moe_h_f16
    w2_need += align256(PF_MOE_MAX_BATCH * HIDDEN_DIM * 4); // moe_y_f32
    w2_need += align256(tok_buf_cap * 4); // tok_idx
    w2_need += align256(tok_buf_cap * 4); // tok_rw
    w2_need += align256(max_c * topk_cols_max * 4); // topk_idxs
    if alloc_2bit_tmp {
        w2_need += align256(EXP_W1_BYTES) * 2
            + align256(EXP_S1_BYTES) * 2
            + align256(EXP_W2_BYTES)
            + align256(EXP_S2_BYTES);
        // PR #35 (`OBS-23`): Reserve `STREAM_POOL_SLOTS` raw row-major `u8` scale slots inside `w2_tail`
        // (`3 * (w1_bytes / 16)` per slot = `7.38 MiB` on TP=4; strictly < `hc_lo_bytes` for `c_len >= 2K` -> 0 extra slots!).
        if max_c >= OBS23_WARM_DELTA_MIN_TOKENS {
            let raw_s_stride = align256(3 * (w1_bytes_per_slot / 16));
            w2_need += align256(dyalith_runtime::multi_volta::STREAM_POOL_SLOTS * raw_s_stride);
        }
    }
    w2_need += 65_536;

    let slab_need = hc_lo_bytes.max(hc_hi_bytes).max(w2_need);
    let n_borrow = (slab_need + w1_bytes_per_slot - 1) / w1_bytes_per_slot;
    let min_keep = (cap_slots / 3).min(2048).max(6);
    if n_borrow == 0 || n_borrow + min_keep > cap_slots {
        return None;
    }
    Some((max_c, n_borrow, hc_split))
}

/// PR #32 Pillar 2: Resolve maximum multi-chunk prefill super-batch size (`<= 65,536` = `8 × 8,192` chunks!)
/// backed by dynamically tail-borrowed `VramExpertPool2Bit` (`VOLTA_PF_MAX_CHUNKS`, default `8` on `4× 32 GB`!).
pub fn resolve_effective_pf_max_c(
    fast_prefill: bool,
    is_2bit_pool: bool,
    cap_slots: usize,
    w1_bytes_per_slot: usize,
    has_static_pf_buf: bool,
) -> usize {
    if !fast_prefill {
        return 0;
    }
    if has_static_pf_buf {
        return PF_MAX_C;
    }
    if !is_2bit_pool {
        return 0;
    }
    let env_chunks = std::env::var("VOLTA_PF_MAX_CHUNKS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|k| k.clamp(1, 8))
        .unwrap_or(8);
    for &k in &[8usize, 6, 4, 2, 1] {
        if k > env_chunks {
            continue;
        }
        let cand = k * PF_MULTI_CHUNK_UNIT;
        if plan_tail_borrowed_prefill(cand, cap_slots, w1_bytes_per_slot, true).is_some() {
            return cand;
        }
    }
    // Small-pool fallback (`<= 4K` / `2K` / `1K`)
    for &cand in &[4096usize, 2048, 1024, 512] {
        if plan_tail_borrowed_prefill(cand, cap_slots, w1_bytes_per_slot, true).is_some() {
            return cand;
        }
    }
    0
}

/// PR #30 Pillar 2 + 3A: Exact lossless CED decoder-skip prefill range `(ced_start, ced_end)` across
/// multi-chunk `16K..512K` prefills that NEVER skips layers inside a pending `SystemPrefixCache` capture
/// `[0..sys_cap_pos)` (guaranteeing 100% exact `L0..39` + `MTP 40..42` windows in exported prefix snapshots!).
pub fn resolve_ced_prefill_bounds(
    prefix_reused: usize,
    sys_cap_pos: usize,
    ced_tail_end: usize,
    tail_min: usize,
    ced_skip_on: bool,
    fast_prefill: bool,
    has_pf_buf: bool,
    num_layers: usize,
) -> (usize, usize) {
    if !(ced_skip_on && fast_prefill && has_pf_buf && num_layers > CED_DECODER_START_LAYER) {
        return (0, 0);
    }
    let ced_start = if sys_cap_pos > prefix_reused {
        sys_cap_pos
    } else {
        prefix_reused
    };
    let raw_end = ced_tail_end.saturating_sub(tail_min);
    let prefix_new = raw_end.saturating_sub(ced_start);
    if prefix_new >= 64 {
        (ced_start, ced_start + (prefix_new / 64) * 64)
    } else {
        (0, 0)
    }
}

/// PR #38 runtime feature toggles (`0` CUDA, `0` external crates):
/// - `VOLTA_WARM_CED_SKIP` (default `1`): enables exact single-chunk inline CED decoder dead-code
///   elimination (`N > 2,668`, keeping `>= 2,668`-token `L20..39` tail `0 ULP` exact).
///   Setting `VOLTA_WARM_CED_SKIP=0` forces full 40-layer warm recompute for A/B exactness checks.
/// - `VOLTA_WARM_CPU_SPLIT` (default `1`): enables makespan-balanced per-expert CPU (40-core NUMA
///   Xeon AVX-512) vs PCIe raw-MXFP4 GPU routing (`n_tok < n*` on CPU, `n_tok >= n*` on GPU).
///   Setting `VOLTA_WARM_CPU_SPLIT=0` disables warm-delta CPU cold-expert offload for A/B checks.
/// - `VOLTA_WARM_SPLIT_NSTAR` (optional `usize`): overrides the per-expert token cutoff `n*`.
pub fn resolve_pr38_warm_delta_flags() -> (bool, bool, Option<usize>) {
    let warm_ced_skip = std::env::var("VOLTA_WARM_CED_SKIP")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let warm_cpu_split = std::env::var("VOLTA_WARM_CPU_SPLIT")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let nstar_override = std::env::var("VOLTA_WARM_SPLIT_NSTAR")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    (warm_ced_skip, warm_cpu_split, nstar_override)
}

/// PR #38 Pillar 1: Compute the `128`-aligned inline CED decoder start offset `tail_off` inside a
/// single superchunk `[chunk_start .. chunk_start + chunk_len)`.
///
/// Guarantees:
/// - `tail_off > 0 && tail_off % 128 == 0` (aligned for BF16 AR / `hc_split` sub-tiling)
/// - `chunk_len - tail_off >= CED_DECODER_TAIL_MIN (2,668)` so `L20..39` SWA (`20 × 127 + 128`),
///   trailing 128-token `window_kv[20..39]`, DSpark `H_37..39` seed, and final logits are `0 ULP` exact!
/// - `L0..19` execute ONCE over `[0..chunk_len)` (eliminating double encoder cold-expert streaming!);
///   at `L20`, `[0..tail_off)` projects ONLY `Compressor(20) + Indexer.wk(20)`, and `L20..39` run ONLY
///   on `[tail_off..chunk_len)`.
pub fn resolve_inline_ced_tail_start(
    chunk_start: usize,
    chunk_len: usize,
    ced_prefix_start: usize,
    ced_prefix_end: usize,
    ced_prefix_only: bool,
) -> Option<usize> {
    if ced_prefix_only
        || ced_prefix_end == 0
        || chunk_start < ced_prefix_start
        || chunk_start >= ced_prefix_end
        || chunk_len <= CED_DECODER_TAIL_MIN
    {
        return None;
    }
    let raw_tail_off = ced_prefix_end.saturating_sub(chunk_start);
    let tail_off = (raw_tail_off / 128) * 128;
    if tail_off > 0 && chunk_len.saturating_sub(tail_off) >= CED_DECODER_TAIL_MIN {
        Some(tail_off)
    } else {
        None
    }
}

/// PR #38 Pillar 2: Makespan-balanced per-expert CPU (Xeon AVX-512) vs PCIe raw-MXFP4 GPU routing result.
#[derive(Debug, Clone)]
pub struct WarmDeltaSplitPlan {
    pub picked_cpu: Vec<bool>,
    pub cpu_experts: usize,
    pub cpu_tokens: usize,
    pub gpu_experts: usize,
    pub est_gpu_only_us: f64,
    pub est_gpu_split_us: f64,
    pub est_cpu_split_us: f64,
    pub n_star: usize,
}

/// PR #38 Pillar 2: Makespan-balanced per-expert CPU vs PCIe cold-expert router for `active_c_len > 1,536`.
///
/// `cold_tok_counts_desc` MUST be sorted descending by token count (smallest-`n_tok` experts at the end).
/// Calibrated directly on live `z8` (`4× V100` PCIe Gen3 + `2× Xeon Gold 6148` 40-core AVX-512-VNNI):
/// - GPU resident MoE: `t_gpu_res = 100*R + 0.85*R_tok` µs (hides up to `STREAM_POOL_SLOTS = 28` cold DMAs).
/// - GPU cold streaming expert (raw-MXFP4): `480` µs PCIe+pack, `70 + 0.85*n` µs HMMA.
/// - Xeon AVX-512 exact-2bit (`BinnedAcc16`, `socket_mult = 2.0` on `TP=4` dedup): `socket_mult * (190 + 43*n)` µs.
/// Offloads smallest-`n_tok` cold experts (`n_tok < n*`) strictly underneath `78%` of remaining GPU+PCIe
/// wall time (`~0 ms` `cpu_wait_us` stall!), while heavier experts (`n_tok >= n*`) stream zero-unpack raw-MXFP4!
pub fn plan_warm_delta_cpu_pcie_split(
    cold_tok_counts_desc: &[usize],
    active_c_len: usize,
    resident_count: usize,
    resident_toks: usize,
    tp: usize,
    cpu_split_enabled: bool,
    nstar_override: Option<usize>,
) -> WarmDeltaSplitPlan {
    let n_cold = cold_tok_counts_desc.len();
    let default_n_star = if tp >= 4 {
        (active_c_len / 128).clamp(16, 40)
    } else {
        (active_c_len / 64).clamp(24, 64)
    };
    let n_star = nstar_override.unwrap_or(default_n_star);
    let t_gpu_res_us = (resident_count as f64) * 100.0 + (resident_toks as f64) * 0.85;
    let eval_gpu_wall = |k_gpu: usize, cold_comp_us: f64| -> f64 {
        let pre_k = k_gpu.min(dyalith_runtime::multi_volta::STREAM_POOL_SLOTS);
        let rem_k = k_gpu - pre_k;
        let pre_stage = t_gpu_res_us.max((pre_k as f64) * 480.0);
        let rem_stage = ((rem_k as f64) * 480.0).max(cold_comp_us);
        pre_stage + rem_stage
    };
    let mut cold_comp_us: f64 = cold_tok_counts_desc
        .iter()
        .map(|&n| 70.0 + 0.85 * (n as f64))
        .sum();
    let est_gpu_only_us = eval_gpu_wall(n_cold, cold_comp_us);

    let mut picked_cpu = vec![false; n_cold];
    if !cpu_split_enabled || n_cold == 0 || n_star == 0 {
        return WarmDeltaSplitPlan {
            picked_cpu,
            cpu_experts: 0,
            cpu_tokens: 0,
            gpu_experts: n_cold,
            est_gpu_only_us,
            est_gpu_split_us: est_gpu_only_us,
            est_cpu_split_us: 0.0,
            n_star,
        };
    }

    // On `TP=4` (`pf_tp4_cold_dedup`), 2 GPUs share one 20-core NUMA socket -> `socket_mult = 2.0`.
    let socket_mult = if tp >= 4 { 2.0f64 } else { 1.0f64 };
    let mut gpu_k = n_cold;
    let mut cpu_us = 220.0f64; // gather + D2H setup for `cpu_x_f16`
    let mut cpu_tokens = 0usize;
    let mut cpu_experts = 0usize;
    let cpu_tok_cap = (active_c_len / 4).clamp(400, 950);
    let cpu_exp_cap = 96usize;

    for idx in (0..n_cold).rev() {
        let n = cold_tok_counts_desc[idx];
        if n == 0 || n >= n_star {
            break;
        }
        if cpu_experts >= cpu_exp_cap || cpu_tokens + n > cpu_tok_cap {
            break;
        }
        let next_gpu_k = gpu_k - 1;
        let next_cold_comp = (cold_comp_us - (70.0 + 0.85 * (n as f64))).max(0.0);
        let next_gpu_wall = eval_gpu_wall(next_gpu_k, next_cold_comp);
        let next_cpu = cpu_us + socket_mult * (190.0 + 43.0 * (n as f64));
        if next_cpu <= 0.78 * next_gpu_wall {
            picked_cpu[idx] = true;
            gpu_k = next_gpu_k;
            cold_comp_us = next_cold_comp;
            cpu_us = next_cpu;
            cpu_tokens += n;
            cpu_experts += 1;
        } else {
            break;
        }
    }

    let est_gpu_split_us = eval_gpu_wall(gpu_k, cold_comp_us);
    WarmDeltaSplitPlan {
        picked_cpu,
        cpu_experts,
        cpu_tokens,
        gpu_experts: n_cold - cpu_experts,
        est_gpu_only_us,
        est_gpu_split_us,
        est_cpu_split_us: if cpu_experts > 0 { cpu_us } else { 0.0 },
        n_star,
    }
}

/// PR #39 (`OBS-24` P0 Hardening): Rank-invariant sharded indexer `(batch_cm, fast_path)` planner!
///
/// Historically, computing `batch_cm` and `fast_path` from rank-local `loc_len = ceil((new_clen - rank) / tp)`
/// caused `rank 0` (`loc_len = ceil(new_clen / tp)`) and `rank tp-1` (`loc_len - 1`) to diverge on quotient
/// step boundaries of `scores_cap / loc_len` whenever `new_clen > 32,768` and `new_clen % tp != 0`
/// (e.g., `new_clen = 34,662` -> R0/R1 `batch_cm = 483`, R2/R3 `batch_cm = 484`), desynchronizing
/// `all_gather_f32` lengths, leaking raw `f32` scores into `topk_idxs`, and firing `Xid 31 FAULT_PDE` inside
/// `sass_mla_prefill_hmma_fp4_sm70`!
///
/// Using the rank-invariant upper bound `max_loc_len = ceil(new_clen / tp)` guarantees:
/// 1. 100% identical `(batch_cm, fast_path)` across ALL `0..tp` ranks for every `(new_clen, m, tp)`.
/// 2. Strict buffer containment: `batch_cm * loc_len <= batch_cm * max_loc_len <= scores_cap`.
#[allow(clippy::too_many_arguments)]
pub fn plan_sharded_indexer_batch(
    new_clen: usize,
    tp: usize,
    m: usize,
    use_gpu_topk: bool,
    with_sliced_topk: bool,
    scores_cap: usize,
    blk_max_cap: usize,
    max_ar_floats: usize,
) -> (usize, bool) {
    let tp_safe = tp.max(1);
    let max_loc_len = (new_clen + tp_safe - 1) / tp_safe;
    let max_n_blks = (max_loc_len + 63) / 64;
    let pair_floats = INDEX_TOPK * 2;
    let est_slices = if use_gpu_topk && with_sliced_topk {
        choose_topk512_slices(max_loc_len, m)
    } else {
        1
    };
    let max_ag_cm = (max_ar_floats / (tp_safe.max(est_slices) * pair_floats)).max(1);
    let fast_path = max_loc_len <= 65_536;
    let batch_cm = if max_loc_len == 0 || m == 0 {
        m
    } else if use_gpu_topk {
        (scores_cap / max_loc_len).min(max_ag_cm).clamp(1, m)
    } else if fast_path {
        (scores_cap / max_loc_len)
            .min(max_ar_floats / max_loc_len)
            .min(max_ag_cm)
            .clamp(1, m)
    } else {
        (scores_cap / max_loc_len)
            .min(blk_max_cap / max_n_blks.max(1))
            .min(max_ar_floats / max_n_blks.max(1))
            .min(max_ag_cm)
            .clamp(1, m)
    };
    (batch_cm, fast_path)
}

/// PR #39 (`OBS-24` P0 Hardening): Rank-invariant Way-B FP16 32-head indexer `batch_cm` planner.
/// Uses `q_chunk = ceil(new_clen / tp)` (NEVER rank-local `q_cnt`) so all ranks enter `all_gather_f32`
/// with identical `cm` even when `new_clen % tp != 0` or `new_clen < tp`!
#[inline]
pub fn plan_wayb_indexer_batch_cm(
    new_clen: usize,
    tp: usize,
    idx_scratch_cap_floats: usize,
    max_ag_cm: usize,
    m: usize,
) -> usize {
    let q_chunk = (new_clen + tp.max(1) - 1) / tp.max(1);
    if q_chunk == 0 || m == 0 {
        m
    } else {
        (idx_scratch_cap_floats / q_chunk).min(max_ag_cm).clamp(1, m)
    }
}

/// Bounded query-row slice size `cm <= m` for direct FP16 indexer scoring (`sass_indexer_score_fp16_hmma_sm70`
/// and `sass_indexer_score_sm70`) in `block_fwd.rs` (both single-slot Med-Delta/decode and `ContBatch`).
///
/// Guarantees EVERY slice satisfies BOTH:
/// 1. `cm * new_clen <= q_f32_cap_elems` (fits in HBM2 VRAM `sc.q_f32` -> 900 GB/s writes + fast DMA, never slow PCIe STG!)
/// 2. `cm * new_clen * 4 <= safe_ar_elems * 4` (`<= ROUTER_SYSMEM_OFF = 22 MiB < 24 MiB ar_bytes`), preventing BOTH
///    silent corruption of `22..24 MiB` coherent control/router slots (`ctx = 176K..192K` at `M = 32`) AND
///    hard GPU MMU page faults / semaphore timeouts past `24 MiB` (`ctx > 196,608` at `M = 32`, e.g. IQ2_XXS `256K` direct VRAM)!
///
/// When `align4 == true` (`ih_loc == 8` `HMMA.884` 4-row tiles) and `4 <= raw < m`, rounds down to a multiple of `4`
/// so all non-final slices run full 4-row Tensor Core tiles with zero wasted lanes.
#[inline]
pub fn plan_fp16_indexer_slice_m(
    m: usize,
    new_clen: usize,
    q_f32_cap_elems: usize,
    safe_ar_elems: usize,
    align4: bool,
) -> usize {
    if m <= 1 || new_clen == 0 {
        return m.max(1);
    }
    let budget = q_f32_cap_elems.min(safe_ar_elems);
    let raw = (budget / new_clen).clamp(1, m);
    if align4 && raw >= 4 && raw < m {
        raw & !3
    } else {
        raw
    }
}

/// PR #39 (`OBS-24`) + PR #40 (`OBS-27`): Fast O(N) CPU validation of MLA `topk_idxs` before GPU launch.
/// Ensures every slot index is either `-1` (masked), `< ring_cap` (Bank 0), or strictly inside
/// `[ring_cap, ring_cap + cmp_cap)` (Bank 1), making garbage-index `Xid 31` impossible on ANY live ring!
pub fn validate_topk_indices_bounds_ring(
    scmb: &[i32],
    ratio: usize,
    ring_cap: usize,
    cmp_cap_opt: Option<usize>,
) -> Result<(), (usize, i32)> {
    let max_valid_i32 = match (ratio > 0, cmp_cap_opt) {
        (true, Some(cap)) => (ring_cap.saturating_add(cap)).min(i32::MAX as usize) as i32,
        (true, None) => i32::MAX,
        (false, _) => ring_cap as i32,
    };
    for (idx, &v) in scmb.iter().enumerate() {
        if v == -1 {
            continue;
        }
        if v < 0 || v >= max_valid_i32 {
            return Err((idx, v));
        }
    }
    Ok(())
}

pub fn validate_topk_indices_bounds(
    scmb: &[i32],
    ratio: usize,
    cmp_cap_opt: Option<usize>,
) -> Result<(), (usize, i32)> {
    validate_topk_indices_bounds_ring(scmb, ratio, WINDOW_RING_CAP, cmp_cap_opt)
}

/// PR #38 Pillar 3: Non-disruptive decode step jitter distribution (`p50 / p95 / p99 / p99_over_p50 / max`).
#[derive(Debug, Clone, Default)]
pub struct DecodeJitterStats {
    pub samples: usize,
    pub min_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
    pub mean_us: f64,
    pub p99_over_p50: f64,
}

impl DecodeJitterStats {
    pub fn from_samples_us(raw: &[f64]) -> Self {
        let mut vals: Vec<f64> = raw
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if vals.is_empty() {
            return Self::default();
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let n = vals.len();
        let pct = |q: f64| -> f64 {
            let idx = (((n - 1) as f64) * q).round() as usize;
            vals[idx.min(n - 1)]
        };
        let min_us = vals[0];
        let max_us = vals[n - 1];
        let mean_us = vals.iter().sum::<f64>() / (n as f64);
        let p50_us = pct(0.50);
        let p95_us = pct(0.95);
        let p99_us = pct(0.99);
        let p99_over_p50 = if p50_us > 0.0 { p99_us / p50_us } else { 0.0 };
        Self {
            samples: n,
            min_us,
            p50_us,
            p95_us,
            p99_us,
            max_us,
            mean_us,
            p99_over_p50,
        }
    }
}

/// PR #57: Compute the exclusive upper row bound for a contiguous `hc_x` slice starting at `off < limit`
/// without crossing `hc_split` OR exceeding `limit`.
///
/// Critical on `ExpertPoolKind::Legacy` (`IQ2_XXS` static `PrefillBufGpu` where `hc_split == max_c == 16_384`
/// while `c_len` may be `< 16_384`, e.g. `322`): prevents `engram_hashes` slice panics and over-range
/// attention/FFN kernel launches past `c_len`.
#[inline]
pub fn hc_split_chunk_bound(off: usize, limit: usize, hc_split: usize) -> usize {
    if off < hc_split {
        hc_split.min(limit)
    } else {
        limit
    }
}
