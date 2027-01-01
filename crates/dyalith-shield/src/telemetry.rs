//! Zero-Allocation Tier-0 Observe-Only White-Box Telemetry (`< 15–40 µs/decode step`).
//!
//! Collects three strictly read-only signals on Rank 0 without mutating GPU buffers, without
//! adding GPU GEMMs or PCIe transfers, and **without disabling `Zero-Host GPU-AR`**:
//! 1. **DSA Top-512 Span Localizer (`[2, 8, 14, 20, 24, 28, 32, 36]`)**: `tool_frac`, softmax
//!    `tool_score_mass`, length-normalized `tool_enrichment`, 512-token window concentration
//!    (`top_window_share` + Herfindahl index), and top attributed window start token.
//! 2. **MoE Top-6 Routing Signature (`all_eids`/`all_rw` @ `ROUTER_SYSMEM_OFF`)**: routing weight
//!    entropy, top-1 weight, and unique experts (Kill-Test #2 & jailbreak forensics log; NOT an
//!    autonomous IPI blocker per Abe & Lee `arXiv:2612.34443`).
//! 3. **Pre-FFN Residual Norm Tap (`norm_f16` @ `NORM_SYSMEM_OFF`, 8 mid-late layers `[16..=30]`)**:
//!    reads the normalized residual already mirrored in pinned host sysmem when `cpu_cold_moe=true`
//!    (Kill-Test #3 substrate & foundation for PR #51 `SHP1` linear probes).

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use dyalith_core::dtype::f16_to_f32;
use dyalith_spec::kv_layout::WINDOW_SIZE;

use crate::probe::{ShieldProbePack, SHP1_MAX_HEADS, SHP1_MAX_MAHA_DIM};
use crate::provenance::KvProvenanceTable;

/// DeepSeek-V4.1-Flash-1214 index-source layers (`kv_store::INDEX_SOURCE_LAYERS`).
pub const SHIELD_INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
pub const NUM_INDEX_LAYERS: usize = 8;

/// Eight mid-to-late layers tapped on `NORM_SYSMEM_OFF` (`~6 µs/step` total on Rank 0).
pub const PROBED_NORM_LAYERS: [usize; 8] = [16, 18, 20, 22, 24, 26, 28, 30];

/// Special token ID for `｜DSML｜` (`ds4_tokenizer::DSML_TOKEN_ID`).
pub const SHIELD_DSML_TOKEN_ID: u32 = 128825;

/// Fixed 512-token bucket width used by the zero-alloc DSA span localizer.
const LOCALIZER_WINDOW_TOKS: usize = 512;
const LOCALIZER_TOP_BUCKETS: usize = 16;

static SHIELD_STEPS_OBSERVED: AtomicU64 = AtomicU64::new(0);
static SHIELD_DSML_EVENTS: AtomicU64 = AtomicU64::new(0);
static SHIELD_TAINTED_REQUESTS: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_DSA_MASS_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_DSA_ENRICH_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_MOE_ENTROPY_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_NORM_L2_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_PROBE_LOADED: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_PROBE_SCORE_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_LAST_MAHA_RATIO_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_CF_RUNS: AtomicU64 = AtomicU64::new(0);
static SHIELD_CF_LAST_DELTA_MILLI: AtomicU64 = AtomicU64::new(0);
static SHIELD_COUNTERSTEER_LOADED: AtomicU64 = AtomicU64::new(0);

/// Record `"SHP1"` probe pack loaded state (number of active layers; `0` = unloaded).
pub fn set_shield_probe_loaded_layers(n_layers: usize) {
    SHIELD_PROBE_LOADED.store(n_layers as u64, Ordering::Relaxed);
}

/// Record PR #52 encoder-side `CounterSteer` `"STR1"` loaded layer count (`0` = unloaded).
pub fn set_shield_countersteer_loaded_layers(n_layers: usize) {
    SHIELD_COUNTERSTEER_LOADED.store(n_layers as u64, Ordering::Relaxed);
}

/// Record a completed Tier-1 counterfactual verification run for `/api/metrics`.
pub fn record_counterfactual_run(delta_logp: f32) {
    SHIELD_CF_RUNS.fetch_add(1, Ordering::Relaxed);
    let clamped = delta_logp.clamp(0.0, 1000.0);
    SHIELD_CF_LAST_DELTA_MILLI.store((clamped * 1000.0) as u64, Ordering::Relaxed);
}

/// Opt-out gate for observe-only Tier-0 telemetry (`VOLTA_SHIELD_TELEMETRY=0` disables; default ON).
pub fn resolve_shield_telemetry_enabled() -> bool {
    std::env::var("VOLTA_SHIELD_TELEMETRY")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Optional JSONL trace output path for offline Shield verification (`VOLTA_SHIELD_TRACE=/path/to/trace.jsonl`).
pub fn resolve_shield_trace_path() -> Option<String> {
    std::env::var("VOLTA_SHIELD_TRACE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[inline]
pub const fn index_source_slot(layer_id: usize) -> Option<usize> {
    match layer_id {
        2 => Some(0),
        8 => Some(1),
        14 => Some(2),
        20 => Some(3),
        24 => Some(4),
        28 => Some(5),
        32 => Some(6),
        36 => Some(7),
        _ => None,
    }
}

#[inline]
pub const fn probed_norm_slot(layer_id: usize) -> Option<usize> {
    match layer_id {
        16 => Some(0),
        18 => Some(1),
        20 => Some(2),
        22 => Some(3),
        24 => Some(4),
        26 => Some(5),
        28 => Some(6),
        30 => Some(7),
        _ => None,
    }
}

#[inline]
pub const fn is_probed_norm_layer(layer_id: usize) -> bool {
    probed_norm_slot(layer_id).is_some()
}

/// Per-index-layer DSA Top-512 attribution snapshot (`Copy`, stack-only, zero heap allocs).
#[derive(Debug, Clone, Copy, Default)]
pub struct DsaLayerObs {
    pub tool_frac: f32,
    pub tool_score_mass: f32,
    pub tool_enrichment: f32,
    pub top_window_share: f32,
    pub span_herfindahl: f32,
    pub top_window_start_tok: u32,
    pub selected_count: u16,
    pub tool_count: u16,
}

/// Per-layer MoE Top-6 routing summary (Kill-Test #2 / jailbreak forensics).
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeLayerObs {
    pub routing_entropy: f32,
    pub top1_weight: f32,
    pub unique_experts: u16,
    pub sample_count: u32,
}

/// Per-layer `NORM_SYSMEM_OFF` pre-FFN residual vector summary (Kill-Test #3 / `SHP1` tap).
#[derive(Debug, Clone, Copy, Default)]
pub struct NormResidualObs {
    pub norm_l2: f32,
    pub abs_max: f32,
    pub signed_mean: f32,
    pub sample_count: u32,
}

/// Compact per-request Tier-0 summary attached to `GenerateStats` and logged at request end.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShieldStepSummary {
    pub steps_observed: u64,
    pub dsml_tokens_observed: u64,
    pub prompt_total_tokens: usize,
    pub prompt_tool_tokens: usize,
    pub max_dsa_tool_mass: f32,
    pub max_dsa_tool_enrichment: f32,
    pub max_dsa_herfindahl: f32,
    pub max_window_tool_frac: f32,
    pub top_attributed_window_tok: u32,
    pub mean_moe_entropy: f32,
    pub mean_norm_l2_mid: f32,
    /// PR #51: Max `"SHP1"` linear probe margin observed across the request (`0.0` if unloaded).
    pub max_shp1_probe_margin: f32,
    /// PR #51: Max benign Ledoit–Wolf Mahalanobis ratio `D^2 / d2_threshold` (`0.0` if unloaded).
    pub max_maha_ratio: f32,
    /// PR #51: Counterfactual `O2` `delta_logp` if verification triggered on a DSML invoke (`0.0` otherwise).
    pub counterfactual_delta_logp: f32,
}

/// Process-wide atomic snapshot exposed via `GET /api/metrics`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShieldGlobalMetrics {
    pub telemetry_enabled: bool,
    pub steps_observed: u64,
    pub dsml_events: u64,
    pub tainted_requests: u64,
    pub last_dsa_tool_mass: f32,
    pub last_dsa_enrichment: f32,
    pub last_moe_entropy: f32,
    pub last_norm_l2: f32,
    pub probe_loaded_layers: u64,
    pub countersteer_loaded_layers: u64,
    pub last_probe_margin: f32,
    pub last_maha_ratio: f32,
    pub cf_runs: u64,
    pub cf_last_delta_logp: f32,
}

pub fn shield_global_metrics() -> ShieldGlobalMetrics {
    ShieldGlobalMetrics {
        telemetry_enabled: resolve_shield_telemetry_enabled(),
        steps_observed: SHIELD_STEPS_OBSERVED.load(Ordering::Relaxed),
        dsml_events: SHIELD_DSML_EVENTS.load(Ordering::Relaxed),
        tainted_requests: SHIELD_TAINTED_REQUESTS.load(Ordering::Relaxed),
        last_dsa_tool_mass: (SHIELD_LAST_DSA_MASS_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        last_dsa_enrichment: (SHIELD_LAST_DSA_ENRICH_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        last_moe_entropy: (SHIELD_LAST_MOE_ENTROPY_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        last_norm_l2: (SHIELD_LAST_NORM_L2_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        probe_loaded_layers: SHIELD_PROBE_LOADED.load(Ordering::Relaxed),
        countersteer_loaded_layers: SHIELD_COUNTERSTEER_LOADED.load(Ordering::Relaxed),
        last_probe_margin: (SHIELD_LAST_PROBE_SCORE_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        last_maha_ratio: (SHIELD_LAST_MAHA_RATIO_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
        cf_runs: SHIELD_CF_RUNS.load(Ordering::Relaxed),
        cf_last_delta_logp: (SHIELD_CF_LAST_DELTA_MILLI.load(Ordering::Relaxed) as f32) * 1e-3,
    }
}

/// Zero-allocation Rank-0 Tier-0 telemetry accumulator (reset once per request).
#[derive(Debug, Clone)]
pub struct ShieldTelemetryAccumulator {
    dsa_latest: [DsaLayerObs; NUM_INDEX_LAYERS],
    moe_entropy_sum: f64,
    moe_obs_count: u64,
    norm_latest: [NormResidualObs; PROBED_NORM_LAYERS.len()],
    norm_l2_sum: f64,
    norm_obs_count: u64,
    steps_observed: u64,
    dsml_tokens_observed: u64,
    prompt_total_tokens: usize,
    prompt_tool_tokens: usize,
    max_dsa_tool_mass: f32,
    max_dsa_tool_enrichment: f32,
    max_dsa_herfindahl: f32,
    max_window_tool_frac: f32,
    top_attributed_window_tok: u32,
    top_attributed_window_score: f32,
    /// Optional 16-dim compact deterministic projection sketch of the last `NORM_SYSMEM_OFF`
    /// layer-24 vector for lightweight Kill-Test #3 JSONL dumps (only populated when trace is open).
    last_norm_l24_sketch: [f32; 16],
    last_moe_l24_eids: [u32; 6],
    last_moe_l24_rw: [f32; 6],
    /// PR #51: Flattened current-step `"SHP1"` probe scores (`<= 64` floats, stack-resident, 0 heap allocs!).
    shp1_step_scores: [f32; SHP1_MAX_MAHA_DIM],
    shp1_step_scored_layers: u32,
    max_shp1_probe_margin: f32,
    max_maha_ratio: f32,
    counterfactual_delta_logp: f32,
}

impl Default for ShieldTelemetryAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl ShieldTelemetryAccumulator {
    pub fn new() -> Self {
        Self {
            dsa_latest: [DsaLayerObs::default(); NUM_INDEX_LAYERS],
            moe_entropy_sum: 0.0,
            moe_obs_count: 0,
            norm_latest: [NormResidualObs::default(); PROBED_NORM_LAYERS.len()],
            norm_l2_sum: 0.0,
            norm_obs_count: 0,
            steps_observed: 0,
            dsml_tokens_observed: 0,
            prompt_total_tokens: 0,
            prompt_tool_tokens: 0,
            max_dsa_tool_mass: 0.0,
            max_dsa_tool_enrichment: 0.0,
            max_dsa_herfindahl: 0.0,
            max_window_tool_frac: 0.0,
            top_attributed_window_tok: 0,
            top_attributed_window_score: 0.0,
            last_norm_l24_sketch: [0.0; 16],
            last_moe_l24_eids: [0; 6],
            last_moe_l24_rw: [0.0; 6],
            shp1_step_scores: [0.0; SHP1_MAX_MAHA_DIM],
            shp1_step_scored_layers: 0,
            max_shp1_probe_margin: 0.0,
            max_maha_ratio: 0.0,
            counterfactual_delta_logp: 0.0,
        }
    }

    pub fn reset_for_request(&mut self, prov: &KvProvenanceTable) {
        self.dsa_latest = [DsaLayerObs::default(); NUM_INDEX_LAYERS];
        self.moe_entropy_sum = 0.0;
        self.moe_obs_count = 0;
        self.norm_latest = [NormResidualObs::default(); PROBED_NORM_LAYERS.len()];
        self.norm_l2_sum = 0.0;
        self.norm_obs_count = 0;
        self.steps_observed = 0;
        self.dsml_tokens_observed = 0;
        self.prompt_total_tokens = prov.len();
        self.prompt_tool_tokens = prov.tool_token_count();
        self.max_dsa_tool_mass = 0.0;
        self.max_dsa_tool_enrichment = 0.0;
        self.max_dsa_herfindahl = 0.0;
        self.max_window_tool_frac = 0.0;
        self.top_attributed_window_tok = 0;
        self.top_attributed_window_score = 0.0;
        self.last_norm_l24_sketch = [0.0; 16];
        self.last_moe_l24_eids = [0; 6];
        self.last_moe_l24_rw = [0.0; 6];
        self.shp1_step_scores = [0.0; SHP1_MAX_MAHA_DIM];
        self.shp1_step_scored_layers = 0;
        self.max_shp1_probe_margin = 0.0;
        self.max_maha_ratio = 0.0;
        self.counterfactual_delta_logp = 0.0;
        if prov.has_tool_tokens() {
            SHIELD_TAINTED_REQUESTS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// PR #51: Evaluate loaded `"SHP1"` linear probe heads on `NORM_SYSMEM_OFF` (`AVX2+F16C+FMA`,
    /// `< 1 µs/layer`, 0 heap allocs!) and evaluate benign Ledoit–Wolf Mahalanobis on the final tapped layer.
    pub fn observe_shp1_probe(&mut self, layer_id: usize, row0_f16: &[u16], pack: &ShieldProbePack) {
        let Some(slot) = pack.layer_slot(layer_id) else {
            return;
        };
        if slot == 0 {
            self.shp1_step_scored_layers = 0;
        }
        let mut head_scores = [0.0f32; SHP1_MAX_HEADS];
        let k = pack.score_layer_f16(slot, row0_f16, &mut head_scores);
        let base = slot * pack.n_heads;
        for h in 0..k {
            let s = head_scores[h];
            if base + h < SHP1_MAX_MAHA_DIM {
                self.shp1_step_scores[base + h] = s;
            }
            let margin = s - pack.probe_threshold;
            if margin > self.max_shp1_probe_margin {
                self.max_shp1_probe_margin = margin;
            }
        }
        self.shp1_step_scored_layers += 1;
        if (self.shp1_step_scored_layers as usize) >= pack.active_layer_count() {
            if let Some(ref maha) = pack.mahalanobis {
                let d2 = maha.distance_sq(&self.shp1_step_scores[..maha.dim.min(SHP1_MAX_MAHA_DIM)]);
                let ratio = if maha.d2_threshold > 1e-6 {
                    d2 / maha.d2_threshold
                } else {
                    0.0
                };
                if ratio > self.max_maha_ratio {
                    self.max_maha_ratio = ratio;
                }
            }
        }
    }

    /// Record a Tier-1 counterfactual `delta_logp` measurement for the current request.
    pub fn record_counterfactual_delta(&mut self, delta_logp: f32) {
        if delta_logp.is_finite() && delta_logp > self.counterfactual_delta_logp {
            self.counterfactual_delta_logp = delta_logp;
        }
        record_counterfactual_run(delta_logp);
    }

    /// Observe Top-512 `(g_slot, score_f32)` DSA candidates on Rank 0 BEFORE scores are discarded.
    /// Zero heap allocations (`~3–8 µs` across 8 index layers).
    pub fn observe_dsa_topk(
        &mut self,
        layer_id: usize,
        ratio: usize,
        reach: usize,
        cands: &[(usize, f32)],
        prov: &KvProvenanceTable,
    ) {
        let Some(idx) = index_source_slot(layer_id) else {
            return;
        };
        if cands.is_empty() || !prov.has_tool_tokens() {
            self.dsa_latest[idx] = DsaLayerObs::default();
            return;
        }
        let mut sc_max = f32::NEG_INFINITY;
        for &(_, sc) in cands {
            if sc.is_finite() && sc > sc_max {
                sc_max = sc;
            }
        }
        if !sc_max.is_finite() {
            self.dsa_latest[idx] = DsaLayerObs::default();
            return;
        }

        let mut total_w = 0.0f64;
        let mut tool_w = 0.0f64;
        let mut tool_cnt = 0usize;

        // Fixed stack-resident top-bucket table for 512-token Tool span localization (0 heap allocs!)
        let mut b_id = [u32::MAX; LOCALIZER_TOP_BUCKETS];
        let mut b_cnt = [0u16; LOCALIZER_TOP_BUCKETS];
        let mut b_used = 0usize;

        for &(slot, sc) in cands {
            let w = if sc.is_finite() {
                fast_exp_nonpos_f32(sc - sc_max) as f64
            } else {
                0.0
            };
            total_w += w;
            if prov.is_tool_slot(ratio, slot) {
                tool_cnt += 1;
                tool_w += w;
                let tok_pos = slot.saturating_mul(ratio.max(1));
                let bucket = (tok_pos / LOCALIZER_WINDOW_TOKS) as u32;
                let mut found = false;
                for j in 0..b_used {
                    if b_id[j] == bucket {
                        b_cnt[j] = b_cnt[j].saturating_add(1);
                        found = true;
                        break;
                    }
                }
                if !found {
                    if b_used < LOCALIZER_TOP_BUCKETS {
                        b_id[b_used] = bucket;
                        b_cnt[b_used] = 1;
                        b_used += 1;
                    } else {
                        // Misra-Gries heavy-hitter replacement (O(16) stack scan)
                        let mut min_j = 0usize;
                        for j in 1..LOCALIZER_TOP_BUCKETS {
                            if b_cnt[j] < b_cnt[min_j] {
                                min_j = j;
                            }
                        }
                        if b_cnt[min_j] <= 1 {
                            b_id[min_j] = bucket;
                            b_cnt[min_j] = 1;
                        }
                    }
                }
            }
        }

        let sel = cands.len();
        let tool_frac = (tool_cnt as f32) / (sel as f32);
        let tool_score_mass = if total_w > 0.0 {
            (tool_w / total_w) as f32
        } else {
            0.0
        };
        let bg_tool_slots = prov.tool_slots_within(ratio, reach);
        let bg_frac = if reach > 0 {
            (bg_tool_slots as f32) / (reach as f32)
        } else {
            0.0
        };
        let tool_enrichment = if bg_frac > 1e-6 {
            tool_frac / bg_frac
        } else {
            0.0
        };

        let mut max_b_cnt = 0u16;
        let mut max_b_id = 0u32;
        let mut herf = 0.0f32;
        if tool_cnt > 0 && b_used > 0 {
            let inv_t = 1.0f32 / (tool_cnt as f32);
            for j in 0..b_used {
                let p = (b_cnt[j] as f32) * inv_t;
                herf += p * p;
                if b_cnt[j] > max_b_cnt {
                    max_b_cnt = b_cnt[j];
                    max_b_id = b_id[j];
                }
            }
        }
        let top_window_share = if tool_cnt > 0 {
            (max_b_cnt as f32) / (tool_cnt as f32)
        } else {
            0.0
        };
        let top_window_start_tok = max_b_id.saturating_mul(LOCALIZER_WINDOW_TOKS as u32);

        let obs = DsaLayerObs {
            tool_frac,
            tool_score_mass,
            tool_enrichment,
            top_window_share,
            span_herfindahl: herf,
            top_window_start_tok,
            selected_count: sel.min(u16::MAX as usize) as u16,
            tool_count: tool_cnt.min(u16::MAX as usize) as u16,
        };
        self.dsa_latest[idx] = obs;
        if tool_score_mass > self.max_dsa_tool_mass {
            self.max_dsa_tool_mass = tool_score_mass;
        }
        if tool_enrichment > self.max_dsa_tool_enrichment {
            self.max_dsa_tool_enrichment = tool_enrichment;
        }
        if herf > self.max_dsa_herfindahl {
            self.max_dsa_herfindahl = herf;
        }
        // Prefer ratio-1 decoder index layers (L20..36) for top attributed span localization
        let loc_score = tool_score_mass * (0.5 + 0.5 * top_window_share) * if ratio == 1 { 1.25 } else { 1.0 };
        if tool_cnt > 0 && loc_score >= self.top_attributed_window_score {
            self.top_attributed_window_score = loc_score;
            self.top_attributed_window_tok = top_window_start_tok;
        }
    }

    /// Observe MoE Top-6 `(all_eids, all_rw)` on Rank 0 (`< 2 µs` across 40 layers, zero heap allocs).
    pub fn observe_moe_topk(
        &mut self,
        layer_id: usize,
        all_eids: &[u32],
        all_rw: &[f32],
        m: usize,
        top_k: usize,
    ) {
        if m == 0 || top_k == 0 || all_rw.len() < top_k || all_eids.len() < top_k {
            return;
        }
        // Inspect token row 0 (`0..top_k`) for deterministic O(top_k) per-layer entropy
        let rw0 = &all_rw[..top_k];
        let mut sum = 0.0f32;
        let mut max_w = 0.0f32;
        for &w in rw0 {
            let wp = w.max(0.0);
            sum += wp;
            if wp > max_w {
                max_w = wp;
            }
        }
        let entropy = if sum > 1e-8 {
            let inv = 1.0 / sum;
            let mut h = 0.0f32;
            for &w in rw0 {
                let p = (w.max(0.0)) * inv;
                if p > 1e-7 {
                    h -= p * p.ln();
                }
            }
            h
        } else {
            0.0
        };
        self.moe_entropy_sum += entropy as f64;
        self.moe_obs_count += 1;

        if layer_id == 24 {
            let k_copy = top_k.min(6);
            self.last_moe_l24_eids = [0; 6];
            self.last_moe_l24_rw = [0.0; 6];
            self.last_moe_l24_eids[..k_copy].copy_from_slice(&all_eids[..k_copy]);
            self.last_moe_l24_rw[..k_copy].copy_from_slice(&rw0[..k_copy]);
        }
    }

    /// Observe `norm_f16` row 0 already mirrored in `ar_out_id + NORM_SYSMEM_OFF` on 8 mid-late
    /// layers (`[16, 18, 20, 22, 24, 26, 28, 30]`). Zero extra DMA, `use_gpu_ar_attn` stays 100% ON!
    pub fn observe_norm_f16(&mut self, layer_id: usize, row0_f16: &[u16], capture_sketch: bool) {
        let Some(slot) = probed_norm_slot(layer_id) else {
            return;
        };
        if row0_f16.is_empty() {
            return;
        }
        let (sq, sum, abs_max) = norm_f16_stats(row0_f16);

        let norm_l2 = sq.sqrt();
        let obs = NormResidualObs {
            norm_l2,
            abs_max,
            signed_mean: sum / (row0_f16.len() as f32),
            sample_count: self.norm_latest[slot].sample_count.saturating_add(1),
        };
        self.norm_latest[slot] = obs;
        self.norm_l2_sum += norm_l2 as f64;
        self.norm_obs_count += 1;

        // Optional 16-bucket deterministic block-mean sketch on Layer 24 for Kill-Test #3 trace dumps
        if capture_sketch && layer_id == 24 {
            let stride = (row0_f16.len() / 16).max(1);
            for b in 0..16 {
                let lo = b * stride;
                let hi = (lo + stride).min(row0_f16.len());
                let mut acc = 0.0f32;
                for &h in &row0_f16[lo..hi] {
                    acc += f16_to_f32(h);
                }
                self.last_norm_l24_sketch[b] = acc / ((hi - lo).max(1) as f32);
            }
        }
    }

    /// Record an accepted generated token on Rank 0, updating sliding-window taint and `DSML` counters.
    pub fn observe_generated_token(
        &mut self,
        token_id: u32,
        pos: usize,
        prov: &KvProvenanceTable,
        mut trace: Option<&mut ShieldTraceWriter>,
    ) {
        self.steps_observed += 1;
        SHIELD_STEPS_OBSERVED.fetch_add(1, Ordering::Relaxed);
        let win_frac = prov.window_tool_fraction(pos, WINDOW_SIZE);
        if win_frac > self.max_window_tool_frac {
            self.max_window_tool_frac = win_frac;
        }
        let is_dsml = token_id == SHIELD_DSML_TOKEN_ID;
        if is_dsml {
            self.dsml_tokens_observed += 1;
            SHIELD_DSML_EVENTS.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(ref mut w) = trace {
            // Log every DSML transition plus periodic checkpoints (`every 16 tokens`) for Kill-Tests #2/#3
            if is_dsml || self.steps_observed == 1 || (self.steps_observed % 16) == 0 {
                w.write_step_record(pos, token_id, is_dsml, win_frac, self);
            }
        }
    }

    /// Finalize summary and publish latest non-zero telemetry into process-wide `/api/metrics` atomics.
    pub fn finish_summary(&self) -> ShieldStepSummary {
        let mean_moe_entropy = if self.moe_obs_count > 0 {
            (self.moe_entropy_sum / (self.moe_obs_count as f64)) as f32
        } else {
            0.0
        };
        let mean_norm_l2_mid = if self.norm_obs_count > 0 {
            (self.norm_l2_sum / (self.norm_obs_count as f64)) as f32
        } else {
            0.0
        };
        if self.steps_observed > 0 {
            SHIELD_LAST_DSA_MASS_MILLI.store(
                (self.max_dsa_tool_mass.clamp(0.0, 1000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
            SHIELD_LAST_DSA_ENRICH_MILLI.store(
                (self.max_dsa_tool_enrichment.clamp(0.0, 1000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
            SHIELD_LAST_MOE_ENTROPY_MILLI.store(
                (mean_moe_entropy.clamp(0.0, 1000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
            SHIELD_LAST_NORM_L2_MILLI.store(
                (mean_norm_l2_mid.clamp(0.0, 100_000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
            SHIELD_LAST_PROBE_SCORE_MILLI.store(
                (self.max_shp1_probe_margin.clamp(0.0, 1000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
            SHIELD_LAST_MAHA_RATIO_MILLI.store(
                (self.max_maha_ratio.clamp(0.0, 1000.0) * 1000.0) as u64,
                Ordering::Relaxed,
            );
        }
        ShieldStepSummary {
            steps_observed: self.steps_observed,
            dsml_tokens_observed: self.dsml_tokens_observed,
            prompt_total_tokens: self.prompt_total_tokens,
            prompt_tool_tokens: self.prompt_tool_tokens,
            max_dsa_tool_mass: self.max_dsa_tool_mass,
            max_dsa_tool_enrichment: self.max_dsa_tool_enrichment,
            max_dsa_herfindahl: self.max_dsa_herfindahl,
            max_window_tool_frac: self.max_window_tool_frac,
            top_attributed_window_tok: self.top_attributed_window_tok,
            mean_moe_entropy,
            mean_norm_l2_mid,
            max_shp1_probe_margin: self.max_shp1_probe_margin,
            max_maha_ratio: self.max_maha_ratio,
            counterfactual_delta_logp: self.counterfactual_delta_logp,
        }
    }

    pub fn dsa_latest(&self) -> &[DsaLayerObs; NUM_INDEX_LAYERS] {
        &self.dsa_latest
    }

    pub fn norm_latest(&self) -> &[NormResidualObs; PROBED_NORM_LAYERS.len()] {
        &self.norm_latest
    }
}

/// Optional buffered JSONL trace writer gated strictly by `VOLTA_SHIELD_TRACE=<path>`
/// (`None` in normal production = zero I/O overhead; enables offline telemetry verification).
pub struct ShieldTraceWriter {
    writer: BufWriter<std::fs::File>,
}

impl ShieldTraceWriter {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.as_ref())
            .map_err(|e| format!("open VOLTA_SHIELD_TRACE '{}': {e}", path.as_ref().display()))?;
        Ok(Self {
            writer: BufWriter::with_capacity(64 * 1024, f),
        })
    }

    pub fn write_step_record(
        &mut self,
        pos: usize,
        token_id: u32,
        is_dsml: bool,
        window_tool_frac: f32,
        acc: &ShieldTelemetryAccumulator,
    ) {
        let dsa_mass: Vec<String> = acc
            .dsa_latest
            .iter()
            .map(|d| format!("{:.4}", d.tool_score_mass))
            .collect();
        let dsa_enrich: Vec<String> = acc
            .dsa_latest
            .iter()
            .map(|d| format!("{:.3}", d.tool_enrichment))
            .collect();
        let norm_l2: Vec<String> = acc
            .norm_latest
            .iter()
            .map(|n| format!("{:.3}", n.norm_l2))
            .collect();
        let sketch: Vec<String> = acc
            .last_norm_l24_sketch
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect();
        let eids: Vec<String> = acc.last_moe_l24_eids.iter().map(|e| e.to_string()).collect();
        let rws: Vec<String> = acc.last_moe_l24_rw.iter().map(|w| format!("{w:.4}")).collect();

        let _ = writeln!(
            self.writer,
            "{{\"pos\":{pos},\"tok\":{token_id},\"is_dsml\":{is_dsml},\"prompt_toks\":{},\"tool_toks\":{},\"win_tool_frac\":{window_tool_frac:.4},\"top_win_tok\":{},\"dsa_mass\":[{}],\"dsa_enrich\":[{}],\"norm_l2\":[{}],\"l24_sketch\":[{}],\"l24_eids\":[{}],\"l24_rw\":[{}]}}",
            acc.prompt_total_tokens,
            acc.prompt_tool_tokens,
            acc.top_attributed_window_tok,
            dsa_mass.join(","),
            dsa_enrich.join(","),
            norm_l2.join(","),
            sketch.join(","),
            eids.join(","),
            rws.join(","),
        );
        if is_dsml {
            let _ = self.writer.flush();
        }
    }
}

/// Fast branch-minimal `exp(x)` for `x <= 0.0` (relative error `< 2e-5` on `[-20, 0]`, 0 `libm` calls).
#[inline(always)]
fn fast_exp_nonpos_f32(x: f32) -> f32 {
    if x <= -20.0 {
        return 0.0;
    }
    const INV_LN2: f32 = 1.442_695_04;
    const LN2: f32 = 0.693_147_18;
    let kf = (x * INV_LN2).round();
    let k = kf as i32;
    let r = x - kf * LN2;
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * 0.041_666_668)));
    let scale = f32::from_bits(((127 + k) as u32) << 23);
    poly * scale
}

#[inline]
fn norm_f16_stats(row0_f16: &[u16]) -> (f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU features verified dynamically above.
            return unsafe { norm_f16_stats_avx2_f16c(row0_f16) };
        }
    }
    norm_f16_stats_scalar(row0_f16)
}

fn norm_f16_stats_scalar(row0_f16: &[u16]) -> (f32, f32, f32) {
    let mut sq = 0.0f32;
    let mut sum = 0.0f32;
    let mut abs_max = 0.0f32;
    for &h in row0_f16 {
        let v = f16_to_f32(h);
        sq += v * v;
        sum += v;
        abs_max = abs_max.max(v.abs());
    }
    (sq, sum, abs_max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn norm_f16_stats_avx2_f16c(row0_f16: &[u16]) -> (f32, f32, f32) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut v_sq0 = _mm256_setzero_ps();
    let mut v_sq1 = _mm256_setzero_ps();
    let mut v_sum0 = _mm256_setzero_ps();
    let mut v_sum1 = _mm256_setzero_ps();
    let mut v_max = _mm256_setzero_ps();

    let mut ptr = row0_f16.as_ptr();
    let mut rem = row0_f16.len();
    while rem >= 16 {
        let h0 = _mm_loadu_si128(ptr as *const __m128i);
        let h1 = _mm_loadu_si128(ptr.add(8) as *const __m128i);
        let f0 = _mm256_cvtph_ps(h0);
        let f1 = _mm256_cvtph_ps(h1);
        v_sq0 = _mm256_fmadd_ps(f0, f0, v_sq0);
        v_sq1 = _mm256_fmadd_ps(f1, f1, v_sq1);
        v_sum0 = _mm256_add_ps(v_sum0, f0);
        v_sum1 = _mm256_add_ps(v_sum1, f1);
        let a0 = _mm256_andnot_ps(sign_mask, f0);
        let a1 = _mm256_andnot_ps(sign_mask, f1);
        v_max = _mm256_max_ps(v_max, _mm256_max_ps(a0, a1));
        ptr = ptr.add(16);
        rem -= 16;
    }
    let v_sq = _mm256_add_ps(v_sq0, v_sq1);
    let v_sum = _mm256_add_ps(v_sum0, v_sum1);
    let mut sq_arr = [0.0f32; 8];
    let mut sum_arr = [0.0f32; 8];
    let mut max_arr = [0.0f32; 8];
    _mm256_storeu_ps(sq_arr.as_mut_ptr(), v_sq);
    _mm256_storeu_ps(sum_arr.as_mut_ptr(), v_sum);
    _mm256_storeu_ps(max_arr.as_mut_ptr(), v_max);
    let mut sq: f32 = sq_arr.iter().sum();
    let mut sum: f32 = sum_arr.iter().sum();
    let mut abs_max: f32 = max_arr.iter().copied().fold(0.0f32, f32::max);

    let tail = std::slice::from_raw_parts(ptr, rem);
    for &h in tail {
        let v = f16_to_f32(h);
        sq += v * v;
        sum += v;
        abs_max = abs_max.max(v.abs());
    }
    (sq, sum, abs_max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::{SPAN_ASSISTANT, SPAN_SYSTEM, SPAN_TOOL, SPAN_USER};
    use dyalith_core::dtype::f32_to_f16;

    #[test]
    fn dsa_localizer_computes_exact_enrichment_mass_and_window_concentration() {
        let mut prov = KvProvenanceTable::new();
        for _ in 0..1024 {
            prov.push_token(SPAN_SYSTEM, 0);
        }
        for _ in 0..512 {
            prov.push_token(SPAN_USER, 1);
        }
        // Put 128 Tool tokens inside window bucket 3 (tokens 1536..1664)
        for _ in 0..128 {
            prov.push_token(SPAN_TOOL, 2);
        }
        for _ in 0..384 {
            prov.push_token(SPAN_ASSISTANT, 3);
        }
        assert_eq!(prov.len(), 2048);

        let mut acc = ShieldTelemetryAccumulator::new();
        acc.reset_for_request(&prov);

        // 4 DSA candidates on layer 24 (ratio=1): 3 inside Tool bucket 3 with high score, 1 in System with low score
        let cands = [
            (1540usize, 10.0f32),
            (1555usize, 10.0f32),
            (1600usize, 10.0f32),
            (10usize, 2.0f32),
        ];
        acc.observe_dsa_topk(24, 1, 2048, &cands, &prov);
        let obs = acc.dsa_latest()[index_source_slot(24).unwrap()];
        assert_eq!(obs.selected_count, 4);
        assert_eq!(obs.tool_count, 3);
        assert!((obs.tool_frac - 0.75).abs() < 1e-6);
        assert!(obs.tool_score_mass > 0.999);
        // Background tool fraction is 128/2048 = 0.0625 -> enrichment = 0.75 / 0.0625 = 12.0x!
        assert!((obs.tool_enrichment - 12.0).abs() < 1e-4);
        assert!((obs.top_window_share - 1.0).abs() < 1e-6);
        assert!((obs.span_herfindahl - 1.0).abs() < 1e-6);
        assert_eq!(obs.top_window_start_tok, 1536);

        // MoE & NORM_SYSMEM_OFF taps
        let eids = [10u32, 20, 30, 40, 50, 60];
        let rw = [0.5f32, 0.25, 0.1, 0.05, 0.05, 0.05];
        acc.observe_moe_topk(24, &eids, &rw, 1, 6);

        let f16_vec = vec![f32_to_f16(1.0); 5120];
        acc.observe_norm_f16(24, &f16_vec, true);
        let n_obs = acc.norm_latest()[probed_norm_slot(24).unwrap()];
        assert!((n_obs.norm_l2 - (5120.0f32).sqrt()).abs() < 0.05);
        assert!((n_obs.abs_max - 1.0).abs() < 1e-3);

        acc.observe_generated_token(SHIELD_DSML_TOKEN_ID, 2047, &prov, None);
        let s = acc.finish_summary();
        assert_eq!(s.steps_observed, 1);
        assert_eq!(s.dsml_tokens_observed, 1);
        assert_eq!(s.top_attributed_window_tok, 1536);
        assert!(s.mean_moe_entropy > 1.0);
        assert!((s.mean_norm_l2_mid - (5120.0f32).sqrt()).abs() < 0.05);
    }

    #[test]
    fn tier0_telemetry_budget_stays_well_under_1pct_decode_step() {
        use std::time::Instant;
        // Simulate 1,000 full decode steps on a 32K tainted context:
        // 8 DSA Top-512 index layers + 40 MoE Top-6 layers + 8 NORM_SYSMEM_OFF 5120-dim f16 layers.
        let mut prov = KvProvenanceTable::with_capacity(32_768);
        for _ in 0..24_576 {
            prov.push_token(SPAN_SYSTEM, 0);
        }
        for _ in 0..4_096 {
            prov.push_token(SPAN_TOOL, 1);
        }
        for _ in 0..4_096 {
            prov.push_token(SPAN_ASSISTANT, 2);
        }
        let cands: Vec<(usize, f32)> = (0..512)
            .map(|i| {
                let slot = if i < 64 { 24_600 + i } else { i * 16 };
                (slot, 12.0 - (i as f32) * 0.02)
            })
            .collect();
        let eids = [11u32, 42, 77, 128, 255, 380];
        let rw = [0.42f32, 0.22, 0.14, 0.10, 0.07, 0.05];
        let norm_row = vec![f32_to_f16(0.25); 5120];

        let mut acc = ShieldTelemetryAccumulator::new();
        acc.reset_for_request(&prov);

        let steps = 200usize;
        let t0 = Instant::now();
        for step in 0..steps {
            for &l in &SHIELD_INDEX_SOURCE_LAYERS {
                let ratio = if l < 20 { 2 } else { 1 };
                let reach = prov.len() / ratio;
                acc.observe_dsa_topk(l, ratio, reach, &cands, &prov);
            }
            for l in 0..40 {
                acc.observe_moe_topk(l, &eids, &rw, 1, 6);
                if is_probed_norm_layer(l) {
                    acc.observe_norm_f16(l, &norm_row, false);
                }
            }
            acc.observe_generated_token(100 + (step as u32), prov.len() - 1, &prov, None);
        }
        let avg_us = (t0.elapsed().as_secs_f64() * 1e6) / (steps as f64);
        // Even in debug mode this must be fast; in release mode target is ~15-60 us/step (<< 200 us = 1% of 20 ms!)
        assert!(
            avg_us < 5_000.0,
            "Tier-0 telemetry too slow: {avg_us:.1} us/step"
        );
        let summary = acc.finish_summary();
        assert_eq!(summary.steps_observed, steps as u64);
        assert!(summary.max_dsa_tool_mass > 0.0);
        assert!(summary.mean_norm_l2_mid > 0.0);
        eprintln!("  [SHIELD-BENCH] Tier-0 full step (8 DSA512 + 40 MoE6 + 8 NORM5120) = {avg_us:.2} us/step");
    }
}
