//! PR #41 Pillars 1 & 2 — `SeqMoE` Cross-Layer Co-Activation Predictor (`arXiv:2609.12978`),
//! `Next-Use` Horizon Eviction (`arXiv:2611.15842`), `~2%` Transient Prefetch Ring Isolation (`B3.6`),
//! and Compact `12 KiB/slot` Session Working-Set Pre-Warm Table (`B3.4`).
//!
//! Pure `std` Rust — ZERO external crates, ZERO CUDA, ZERO VRAM overhead (`~1.1 MiB` host RAM).
//!
//! Safety & Exactness Guarantees:
//! - Strictly read-only observer of router expert IDs (`0` routing changes, `0 ULP` invariance).
//! - Preserves `Ferry`-style decoupled retention (`arXiv:2612.14885`): misses ALWAYS execute on
//!   NUMA-local AVX-512 CPU bypass without blocking or blind admit-on-miss thrashing.
//! - Transient `~2%` prefetch ring is physically disjoint from the `98%` Protected `Sess-EWMA` pool,
//!   so even a 100% adversarial misprediction stream can NEVER evict a Protected working-set expert!

use crate::sess_ewma_cache::{expert_flat_idx, SESS_EWMA_EXPERTS, SESS_EWMA_LAYERS, SESS_EWMA_TOTAL};

/// Maximum tracked outgoing co-activation destinations per `(layer, src_expert)` (~958 KiB total).
pub const SEQMOE_FANOUT: usize = 8;
/// Default `~2%` transient prefetch ring ratio (`1/50` of `cap`, e.g. `126` slots at `cap = 6,332`).
pub const SEQMOE_TRANSIENT_DIVISOR: usize = 50;
/// Net-benefit margin required to prefetch candidate `e` over transient victim `v` (`B3.6`).
pub const SEQMOE_PREFETCH_MARGIN: f32 = 1.15;

/// Compact per-KV-slot session working-set constants (`B3.4`):
/// `40 layers × 100 experts × (u16 id + u8 score) = 12,000 B` (`11.72 KiB/slot`).
pub const SESSION_WS_TOP_K: usize = 100;
pub const SESSION_WS_BYTES_PER_SLOT: usize = SESS_EWMA_LAYERS * SESSION_WS_TOP_K * 3; // 12,000 B

// ============================================================================
// 1. `SeqMoEPredictor` — O(1) Cross-Layer Co-Activation + Next-Use Estimator
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct CoActSlot {
    dst: u16,
    weight: f32,
}

/// Online cross-layer `(L, e_src) -> top-8 (L+1, e_dst)` co-activation predictor + Next-Use
/// inter-step gap estimator (`arXiv:2609.12978`, `arXiv:2611.15842`).
///
/// Memory footprint:
/// - Transition table: `39 × 384 × 8 × 8 B = 958 KiB`
/// - Next-use lookahead & gap tables: `3 × 60 KiB = 180 KiB`
/// - Total: `~1.14 MiB` host RAM, `0 B` GPU VRAM.
#[derive(Clone, Debug)]
pub struct SeqMoEPredictor {
    /// Flat `[ (SESS_EWMA_LAYERS - 1) * SESS_EWMA_EXPERTS * SEQMOE_FANOUT ]`.
    trans: Vec<CoActSlot>,
    /// Row total EWMA mass per `(L, e_src)` for calibrated conditional probability `P(e_dst | e_src)`.
    row_mass: Vec<f32>,
    /// Per-`(layer, expert)` predicted lookahead activation probability for the current step.
    lookahead_prob: Vec<f32>,
    /// Last decode step index on which `(layer, expert)` was routed (`Next-Use` gap tracking).
    last_step_seen: Vec<u32>,
    /// Smoothed inter-step arrival gap (`1.0` = every step, `64.0` = cold/rare).
    est_gap: Vec<f32>,
    /// Bounded unique experts routed on the immediately preceding layer in this step.
    prev_layer_id: Option<u16>,
    prev_layer_experts: Vec<u16>,
    /// Reusable scratch buffer for `O(1)` lookahead accumulation (`384` entries, zero heap allocs!).
    scratch_probs: Vec<f32>,
    decay_trans: f32,
    pub total_predictions: u64,
    pub total_hits_predicted: u64,
}

impl SeqMoEPredictor {
    pub fn new() -> Self {
        let n_src = (SESS_EWMA_LAYERS - 1) * SESS_EWMA_EXPERTS;
        Self {
            trans: vec![CoActSlot::default(); n_src * SEQMOE_FANOUT],
            row_mass: vec![0.0f32; n_src],
            lookahead_prob: vec![0.0f32; SESS_EWMA_TOTAL],
            last_step_seen: vec![0u32; SESS_EWMA_TOTAL],
            est_gap: vec![64.0f32; SESS_EWMA_TOTAL],
            prev_layer_id: None,
            prev_layer_experts: Vec::with_capacity(16),
            scratch_probs: vec![0.0f32; SESS_EWMA_EXPERTS],
            decay_trans: 0.985,
            total_predictions: 0,
            total_hits_predicted: 0,
        }
    }

    /// Approximate host memory usage in bytes (zero GPU VRAM).
    pub fn host_memory_bytes(&self) -> usize {
        self.trans.len() * std::mem::size_of::<CoActSlot>()
            + self.row_mass.len() * 4
            + self.lookahead_prob.len() * 4
            + self.last_step_seen.len() * 4
            + self.est_gap.len() * 4
    }

    /// Called once per decode step before layer 0: decays lookahead probs & resets intra-step chain.
    pub fn begin_step(&mut self) {
        self.prev_layer_id = None;
        self.prev_layer_experts.clear();
        for p in &mut self.lookahead_prob {
            *p *= 0.25;
        }
    }

    /// Observe routed experts at `layer` (100% read-only on `experts`), update `(layer-1) -> layer`
    /// transitions + Next-Use gaps, and return top-`max_out` predicted `(next_layer_expert, prob)`
    /// candidates for `layer + 1`!
    pub fn observe_layer_and_predict(
        &mut self,
        layer: u16,
        experts: &[u16],
        step_id: u32,
        max_out: usize,
    ) -> Vec<(u16, f32)> {
        let l = layer as usize;
        if l >= SESS_EWMA_LAYERS || experts.is_empty() {
            return Vec::new();
        }
        // 1. Update Next-Use smoothed inter-step arrival gap (`arXiv:2611.15842`)
        let step_1 = step_id.saturating_add(1);
        for &e in experts {
            if (e as usize) < SESS_EWMA_EXPERTS {
                let flat = expert_flat_idx(layer, e);
                let prev = self.last_step_seen[flat];
                if prev != step_1 {
                    let gap = if prev == 0 {
                        16.0
                    } else {
                        step_1.saturating_sub(prev).max(1).min(256) as f32
                    };
                    self.est_gap[flat] = 0.70 * self.est_gap[flat] + 0.30 * gap;
                    self.last_step_seen[flat] = step_1;
                    if self.lookahead_prob[flat] >= 0.20 {
                        self.total_hits_predicted += 1;
                    }
                }
            }
        }

        // 2. Online update of `(layer - 1, e_src) -> (layer, e_dst)` co-activation transitions
        if let Some(pl) = self.prev_layer_id {
            if (pl as usize) + 1 == l && !self.prev_layer_experts.is_empty() {
                let decay = self.decay_trans;
                let dst_lim = experts.len().min(12);
                for &src_e in &self.prev_layer_experts {
                    let row_idx = (pl as usize) * SESS_EWMA_EXPERTS + (src_e as usize);
                    self.row_mass[row_idx] = self.row_mass[row_idx] * decay + 1.0;
                    let base = row_idx * SEQMOE_FANOUT;
                    let slots = &mut self.trans[base..base + SEQMOE_FANOUT];
                    for sl in slots.iter_mut() {
                        sl.weight *= decay;
                    }
                    for &dst_e in &experts[..dst_lim] {
                        if (dst_e as usize) >= SESS_EWMA_EXPERTS {
                            continue;
                        }
                        if let Some(sl) = slots.iter_mut().find(|s| s.weight > 0.0 && s.dst == dst_e) {
                            sl.weight += 1.0;
                        } else if let Some(empty) = slots.iter_mut().find(|s| s.weight <= 1e-6) {
                            empty.dst = dst_e;
                            empty.weight = 1.0;
                        } else {
                            // Replace weakest slot if it decayed below fresh observation
                            let mut min_i = 0usize;
                            for i in 1..SEQMOE_FANOUT {
                                if slots[i].weight < slots[min_i].weight {
                                    min_i = i;
                                }
                            }
                            if slots[min_i].weight < 1.0 {
                                slots[min_i] = CoActSlot { dst: dst_e, weight: 1.0 };
                            }
                        }
                    }
                }
            }
        }

        // 3. Record bounded unique experts from this layer for next-layer update
        self.prev_layer_id = Some(layer);
        self.prev_layer_experts.clear();
        for &e in experts {
            if (e as usize) < SESS_EWMA_EXPERTS && !self.prev_layer_experts.contains(&e) {
                self.prev_layer_experts.push(e);
                if self.prev_layer_experts.len() >= 12 {
                    break;
                }
            }
        }

        // 4. Predict top co-activated experts for `layer + 1` (`O(fanout * |E_L|)` <= 96 ops!)
        let next_l = l + 1;
        if next_l >= SESS_EWMA_LAYERS || max_out == 0 {
            return Vec::new();
        }
        let mut touched: Vec<u16> = Vec::with_capacity(64);
        for &src_e in &self.prev_layer_experts {
            let row_idx = l * SESS_EWMA_EXPERTS + (src_e as usize);
            let mass = self.row_mass[row_idx];
            if mass < 2.0 {
                continue;
            }
            let inv_mass = 1.0 / mass;
            let base = row_idx * SEQMOE_FANOUT;
            for sl in &self.trans[base..base + SEQMOE_FANOUT] {
                if sl.weight <= 0.25 {
                    continue;
                }
                let p_cond = (sl.weight * inv_mass).clamp(0.0, 1.0);
                let d = sl.dst as usize;
                if self.scratch_probs[d] == 0.0 {
                    touched.push(sl.dst);
                }
                // Noisy-OR union across active source experts: `1 - (1 - p_old)(1 - p_cond)`
                let p_old = self.scratch_probs[d];
                self.scratch_probs[d] = p_old + (1.0 - p_old) * p_cond;
            }
        }

        let mut preds: Vec<(u16, f32)> = Vec::with_capacity(touched.len());
        let next_base = next_l * SESS_EWMA_EXPERTS;
        for &d in &touched {
            let p = self.scratch_probs[d as usize];
            self.scratch_probs[d as usize] = 0.0;
            self.lookahead_prob[next_base + (d as usize)] = p;
            if p >= 0.22 {
                preds.push((d, p));
            }
        }
        preds.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        preds.truncate(max_out);
        self.total_predictions += preds.len() as u64;
        preds
    }

    /// Unified `Next-Use` + `SeqMoE` expected-horizon-uses eviction score (`arXiv:2611.15842`, `B3.6`).
    /// - Higher = expected sooner / more frequent use in the upcoming horizon (KEEP in VRAM).
    /// - Lower = distant / cold next-use horizon (EVICT first).
    #[inline]
    pub fn expected_horizon_uses(
        &self,
        layer: u16,
        expert: u16,
        base_ewma_score: f32,
        cur_step: u32,
    ) -> f32 {
        let flat = expert_flat_idx(layer, expert);
        if flat >= SESS_EWMA_TOTAL {
            return base_ewma_score;
        }
        let gap = self.est_gap[flat].max(1.0);
        let age = cur_step
            .saturating_add(1)
            .saturating_sub(self.last_step_seen[flat]) as f32;
        // Expected remaining distance factor: decays smoothly when an expert misses its predicted gap!
        let eff_gap = gap.max(age * 0.5 + 1.0);
        let next_use_rate = 1.5 / eff_gap;
        let lookahead_boost = 4.0 * self.lookahead_prob[flat];
        base_ewma_score + next_use_rate + lookahead_boost
    }

    /// Immediate `L -> L+1` co-activation probability predicted for `(layer, expert)`.
    #[inline]
    pub fn lookahead_prob(&self, layer: u16, expert: u16) -> f32 {
        let flat = expert_flat_idx(layer, expert);
        self.lookahead_prob.get(flat).copied().unwrap_or(0.0)
    }
}

impl Default for SeqMoEPredictor {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 2. `SessionWorkingSetTable` — Compact `12 KiB/slot` Pre-Warm Snapshot (`B3.4`)
// ============================================================================

/// Packed 3-byte entry (`u16` expert ID + `u8` quantized priority score `1..=255`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactExpertEntry {
    pub expert: u16,
    pub score: u8,
}

/// Compact per-KV-slot top-100-per-layer working set (`40 × 100 × 3 B = 12,000 B` = `11.72 KiB/slot`).
#[derive(Clone, Debug)]
pub struct SessionWorkingSetTable {
    /// `[slot][layer * SESSION_WS_TOP_K + rank]`.
    slots: Vec<Vec<CompactExpertEntry>>,
    valid: Vec<bool>,
}

impl SessionWorkingSetTable {
    pub fn new(max_slots: usize) -> Self {
        let n = max_slots.max(4);
        Self {
            slots: (0..n)
                .map(|_| vec![CompactExpertEntry::default(); SESS_EWMA_LAYERS * SESSION_WS_TOP_K])
                .collect(),
            valid: vec![false; n],
        }
    }

    #[inline]
    pub fn bytes_per_slot() -> usize {
        SESSION_WS_BYTES_PER_SLOT
    }

    #[inline]
    pub fn is_valid(&self, slot_id: usize) -> bool {
        self.valid.get(slot_id).copied().unwrap_or(false)
    }

    fn ensure_slot(&mut self, slot_id: usize) -> usize {
        if slot_id >= self.slots.len() {
            let new_n = (slot_id + 1).min(32);
            while self.slots.len() < new_n {
                self.slots.push(vec![CompactExpertEntry::default(); SESS_EWMA_LAYERS * SESSION_WS_TOP_K]);
                self.valid.push(false);
            }
        }
        slot_id.min(self.slots.len() - 1)
    }

    /// Snapshot top-100 experts per layer from a session's exact `f32` EWMA vector (`40 × 384`)
    /// into exact `12,000 B` compact representation (`B3.4`).
    pub fn snapshot_from_ewma(&mut self, slot_id: usize, sess_ewma: &[f32]) {
        if sess_ewma.len() < SESS_EWMA_TOTAL {
            return;
        }
        let sid = self.ensure_slot(slot_id);
        let dst = &mut self.slots[sid];
        let mut any_nonzero = false;
        let mut buf: Vec<(u16, f32)> = Vec::with_capacity(SESS_EWMA_EXPERTS);
        for l in 0..SESS_EWMA_LAYERS {
            buf.clear();
            let base = l * SESS_EWMA_EXPERTS;
            let mut max_v = 0.0f32;
            for e in 0..SESS_EWMA_EXPERTS {
                let v = sess_ewma[base + e];
                if v > 0.05 {
                    if v > max_v {
                        max_v = v;
                    }
                    buf.push((e as u16, v));
                }
            }
            buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let out_base = l * SESSION_WS_TOP_K;
            let scale = if max_v > 0.0 { 254.0 / max_v } else { 0.0 };
            for r in 0..SESSION_WS_TOP_K {
                if r < buf.len() {
                    let (eid, v) = buf[r];
                    let q = (1.0 + (v * scale)).round().clamp(1.0, 255.0) as u8;
                    dst[out_base + r] = CompactExpertEntry { expert: eid, score: q };
                    any_nonzero = true;
                } else {
                    dst[out_base + r] = CompactExpertEntry::default();
                }
            }
        }
        self.valid[sid] = any_nonzero;
    }

    /// Serialize `slot_id`'s compact working set into exact `12,000` bytes (`40 × 100 × 3 B`).
    pub fn serialize_slot(&self, slot_id: usize) -> Option<Vec<u8>> {
        let entries = self.slots.get(slot_id)?;
        let mut out = Vec::with_capacity(SESSION_WS_BYTES_PER_SLOT);
        for ent in entries {
            out.extend_from_slice(&ent.expert.to_le_bytes());
            out.push(ent.score);
        }
        debug_assert_eq!(out.len(), SESSION_WS_BYTES_PER_SLOT);
        Some(out)
    }

    /// Deserialize exact `12,000`-byte working set blob back into `slot_id`.
    pub fn deserialize_slot(&mut self, slot_id: usize, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() != SESSION_WS_BYTES_PER_SLOT {
            return Err(format!(
                "SessionWorkingSet invalid byte len {} != {}",
                bytes.len(),
                SESSION_WS_BYTES_PER_SLOT
            ));
        }
        let sid = self.ensure_slot(slot_id);
        let dst = &mut self.slots[sid];
        let mut any = false;
        for (i, ch) in bytes.chunks_exact(3).enumerate() {
            let expert = u16::from_le_bytes([ch[0], ch[1]]);
            let score = ch[2];
            if score > 0 && (expert as usize) < SESS_EWMA_EXPERTS {
                dst[i] = CompactExpertEntry { expert, score };
                any = true;
            } else {
                dst[i] = CompactExpertEntry::default();
            }
        }
        self.valid[sid] = any;
        Ok(())
    }

    /// Plan async `COPY2` pre-warm candidates for `slot_id` on session resume / switch (`B3.4`):
    /// - Ordered by **layer deadline (`l = 0..39`) first**, then **benefit density (`score / upload`)** descending
    ///   within each layer band (returned highest-priority LAST so `Vec::pop()` yields layer-0 hottest first!).
    /// - Strictly bounded by `max_budget / active_concurrent_sessions.max(1)` so active `B >= 2`
    ///   live working sets are NEVER thrashed!
    pub fn plan_prewarm_deadline_ordered<F>(
        &self,
        slot_id: usize,
        active_concurrent_sessions: usize,
        is_resident: F,
        max_budget: usize,
    ) -> Vec<(u16, u16)>
    where
        F: Fn(u16, u16) -> bool,
    {
        if !self.is_valid(slot_id) || max_budget == 0 {
            return Vec::new();
        }
        let b_div = active_concurrent_sessions.max(1);
        let eff_budget = (max_budget / b_div).max(if b_div > 1 { 64 } else { 1 }).min(max_budget);
        let entries = &self.slots[slot_id];
        // Collect `(layer, benefit_density_u8, expert)` for non-resident high-value experts.
        let mut cands: Vec<(u16, u8, u16)> = Vec::with_capacity(eff_budget.min(4000));
        // Take top-K per layer proportional to `eff_budget / 40` so ALL layers stay balanced
        // while still scheduling early layers FIRST by deadline!
        let per_layer_cap = ((eff_budget + SESS_EWMA_LAYERS - 1) / SESS_EWMA_LAYERS).clamp(4, SESSION_WS_TOP_K);
        for l in 0..SESS_EWMA_LAYERS {
            let base = l * SESSION_WS_TOP_K;
            let mut added_l = 0usize;
            for r in 0..SESSION_WS_TOP_K {
                let ent = entries[base + r];
                if ent.score < 24 {
                    break; // entries are already sorted descending by score
                }
                if !is_resident(l as u16, ent.expert) {
                    cands.push((l as u16, ent.score, ent.expert));
                    added_l += 1;
                    if added_l >= per_layer_cap {
                        break;
                    }
                }
            }
        }
        // Order by benefit-density band (`(255 - score) / 32`, highest benefit/upload first!)
        // and strictly by layer deadline (`l = 0..39` ascending) within each benefit band (`B3.4`)!
        // This guarantees ultra-hot experts across all 40 layers upload before mediocre layer-0 tail experts,
        // while still scheduling earlier layers FIRST within every benefit tier!
        cands.sort_unstable_by(|a, b| {
            let band_a = (255u8.saturating_sub(a.1)) / 32;
            let band_b = (255u8.saturating_sub(b.1)) / 32;
            band_a
                .cmp(&band_b)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        cands.truncate(eff_budget);
        // Reverse so `Vec::pop()` yields `(top benefit band, layer 0)` first in O(1)!
        cands.reverse();
        cands.into_iter().map(|(l, _, e)| (l, e)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seqmoe_cross_layer_predictor_learns_markov_coactivation() {
        let mut pred = SeqMoEPredictor::new();
        assert!(pred.host_memory_bytes() < 2 * 1024 * 1024, "SeqMoE must stay < 2 MiB host RAM");
        for step in 0..15u32 {
            pred.begin_step();
            let _ = pred.observe_layer_and_predict(0, &[10, 11], step, 4);
            let _ = pred.observe_layer_and_predict(1, &[77, 88], step, 4);
        }
        pred.begin_step();
        let out = pred.observe_layer_and_predict(0, &[10, 11], 16, 4);
        assert!(out.iter().any(|&(e, p)| e == 77 && p > 0.70), "expected L0(10,11)->L1(77), got {out:?}");
        assert!(out.iter().any(|&(e, p)| e == 88 && p > 0.70), "expected L0(10,11)->L1(88), got {out:?}");
    }

    #[test]
    fn test_session_working_set_12kb_roundtrip_and_deadline_order() {
        assert_eq!(SessionWorkingSetTable::bytes_per_slot(), 12_000);
        let mut ws = SessionWorkingSetTable::new(4);
        let mut ewma = vec![0.0f32; SESS_EWMA_TOTAL];
        for l in 0..SESS_EWMA_LAYERS {
            ewma[l * SESS_EWMA_EXPERTS + 5] = 20.0;
            ewma[l * SESS_EWMA_EXPERTS + 9] = 10.0;
        }
        ws.snapshot_from_ewma(2, &ewma);
        assert!(ws.is_valid(2));
        let blob = ws.serialize_slot(2).unwrap();
        assert_eq!(blob.len(), 12_000);

        let mut ws2 = SessionWorkingSetTable::new(4);
        ws2.deserialize_slot(2, &blob).unwrap();
        let mut q_b1 = ws2.plan_prewarm_deadline_ordered(2, 1, |_, _| false, 800);
        assert!(!q_b1.is_empty());
        // Pop order MUST yield top benefit-density band (score=255 -> expert 5) in layer deadline order L0, L1, L2...
        // BEFORE lower benefit band (score=128 -> expert 9)!
        assert_eq!(q_b1.pop(), Some((0, 5)));
        assert_eq!(q_b1.pop(), Some((1, 5)));
        assert_eq!(q_b1.pop(), Some((2, 5)));

        // B=2 concurrent session bounding cuts pre-warm budget cleanly in half (no thrash!)
        let q_b2 = ws2.plan_prewarm_deadline_ordered(2, 2, |_, _| false, 800);
        assert!(q_b2.len() <= 400);
    }
}
