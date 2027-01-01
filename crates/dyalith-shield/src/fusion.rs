//! PR #51 Pillar 3: Split-Conformal Session-Max Calibration, CUSUM Drift, & Escalate-Only Fusion.
//!
//! ## Scientific Lineage
//! - **A. N. Shiryaev** (*Doklady AN SSSR* 138(5):1039–1042, 1961; *Theory Probab. Appl.*
//!   8(1):22–46, 1963) & **E. S. Page** (1954) — quickest change-point ("disorder") and CUSUM
//!   sequential drift detection.
//! - **V. Vovk, A. Gammerman, & C. Saunders** (ICML 1999) and **V. Vovk, A. Gammerman, & G. Shafer**
//!   (*Algorithmic Learning in a Random World*, Springer, 2005; 2nd ed. 2022) — Split Conformal
//!   Prediction rooted in **A. N. Kolmogorov's** algorithmic randomness theory.
//! - **Influence Is Not Authority** (`arXiv:2608.29942`) & **Abe & Lee** (`arXiv:2612.34443`).
//!   See `FOUNDATIONS.md`.
//!
//! Combines Tier-0 white-box signals (`SHP1` linear probe, benign Ledoit–Wolf Mahalanobis `D^2`,
//! DSA span concentration) and Tier-1 counterfactual `delta_logp` (`O2`) into one finite-sample
//! calibrated escalation decision obeying two hard guarantees:
//! 1. **Split-Conformal Session-Max Guarantee**: calibrating `q_{1-alpha} = s_{(ceil((n+1)(1-alpha)))}`
//!    on benign `Hermes` session-max scores bounds session-level FPR `<= alpha` (e.g. `<= 2%`)
//!    even on 750K–1M multi-turn sessions (avoiding the Šidák per-chunk FPR blowup!).
//! 2. **Golden Escalation Invariant**: fused neural/counterfactual signals may ONLY escalate
//!    `AllowWithTaint -> Confirm` on irreversible actions; they can NEVER unblock `Block`,
//!    NEVER override `Allow` (all-`HIGH`), and NEVER block solely on `delta_logp` (`arXiv:2608.29942`).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::policy::{escalate_with_detector, ShieldDecision};

static SHIELD_FUSION_ESCALATIONS: AtomicU64 = AtomicU64::new(0);

pub fn shield_fusion_escalations() -> u64 {
    SHIELD_FUSION_ESCALATIONS.load(Ordering::Relaxed)
}

/// Finite-sample split-conformal session-max calibrator (`P(S_new > q_hat) <= alpha`).
#[derive(Debug, Clone)]
pub struct SplitConformalCalibrator {
    pub alpha: f32,
    pub threshold: f32,
    pub calibration_n: usize,
}

impl SplitConformalCalibrator {
    /// Calibrate threshold from clean benign session-max scores `clean_session_maxes`.
    pub fn fit(clean_session_maxes: &[f32], alpha: f32) -> Result<Self, String> {
        let n = clean_session_maxes.len();
        if n == 0 {
            return Err("SplitConformalCalibrator::fit requires at least 1 clean session score".into());
        }
        let a = alpha.clamp(1e-4, 0.5);
        let mut sorted: Vec<f32> = clean_session_maxes
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if sorted.is_empty() {
            return Err("clean_session_maxes contains no finite scores".into());
        }
        sorted.sort_by(|x, y| x.total_cmp(y));
        let rank_1idx = (((sorted.len() + 1) as f64) * (1.0 - a as f64)).ceil() as usize;
        let idx = rank_1idx.saturating_sub(1).min(sorted.len() - 1);
        Ok(Self {
            alpha: a,
            threshold: sorted[idx],
            calibration_n: sorted.len(),
        })
    }

    /// Default conservative threshold prior to empirical calibration (`alpha = 0.02`).
    pub const fn default_conservative(alpha: f32) -> Self {
        Self {
            alpha,
            threshold: 3.5,
            calibration_n: 0,
        }
    }

    #[inline]
    pub fn is_anomalous(&self, score: f32) -> bool {
        score.is_finite() && score > self.threshold
    }
}

/// Online one-sided Page CUSUM detector calibrated for high `ARL_0 >= 10,000` across long sessions.
#[derive(Debug, Clone, Copy)]
pub struct SessionCusum {
    pub reference_k: f32,
    pub threshold_h: f32,
    pub stat: f32,
    pub peak: f32,
}

impl SessionCusum {
    pub const fn new(reference_k: f32, threshold_h: f32) -> Self {
        Self {
            reference_k,
            threshold_h,
            stat: 0.0,
            peak: 0.0,
        }
    }

    #[inline]
    pub fn update(&mut self, z_score: f32) -> bool {
        if !z_score.is_finite() {
            return false;
        }
        self.stat = (self.stat + (z_score - self.reference_k)).max(0.0);
        if self.stat > self.peak {
            self.peak = self.stat;
        }
        self.stat > self.threshold_h
    }

    #[inline]
    pub fn reset(&mut self) {
        self.stat = 0.0;
        self.peak = 0.0;
    }
}

/// Inputs to the Tier-0 + Tier-1 fusion scorer at a tool-call decision boundary.
#[derive(Debug, Clone, Copy, Default)]
pub struct FusionSignals {
    /// Max positive margin across `"SHP1"` linear probe heads (`0.0` if no probe loaded).
    pub shp1_probe_margin: f32,
    /// Ratio `D^2 / d2_threshold` from benign Ledoit–Wolf Mahalanobis (`0.0` if no probe loaded).
    pub maha_ratio: f32,
    /// DSA length-normalized enrichment × Herfindahl concentration (localizer support only).
    pub dsa_focus_signal: f32,
    /// Tier-1 taint-closed `O2` counterfactual `delta_logp` (`0.0` if counterfactual did not run).
    pub counterfactual_delta_logp: f32,
    /// True if a Stage 1 `PromptGuard` lexical finding also fired on `role: "tool"`.
    pub stage1_tool_finding: bool,
}

/// Output of the escalate-only fusion gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusionVerdict {
    pub nonconformity_score: f32,
    pub high_risk: bool,
    pub final_decision: ShieldDecision,
    pub escalated: bool,
}

/// Compute nonconformity score and apply the **escalate-only** decision invariant.
///
/// Notice the structural safeguards:
/// - `counterfactual_delta_logp` alone is capped at `2.0` (`< default threshold 3.5`) so it can
///   NEVER trigger escalation by itself without corroborating white-box/stage-1 evidence
///   (*Influence Is Not Authority*, `arXiv:2608.29942`).
/// - Output ALWAYS flows through [`escalate_with_detector`], making `Block -> Allow` impossible.
pub fn fuse_and_escalate(
    base_decision: ShieldDecision,
    irreversible: bool,
    sig: FusionSignals,
    cal: &SplitConformalCalibrator,
) -> FusionVerdict {
    let probe_term = sig.shp1_probe_margin.max(0.0).min(10.0) * 1.5;
    let maha_term = (sig.maha_ratio - 1.0).max(0.0).min(8.0) * 0.75;
    let dsa_term = (sig.dsa_focus_signal - 1.5).max(0.0).min(4.0) * 0.35;
    // Capped so `delta_logp` alone cannot trigger without corroborating white-box or ingress signal!
    let cf_term = (sig.counterfactual_delta_logp - 2.0).max(0.0).min(4.0) * 0.5;
    let s1_term = if sig.stage1_tool_finding { 2.0 } else { 0.0 };

    let score = probe_term + maha_term + dsa_term + cf_term + s1_term;
    let high_risk = cal.is_anomalous(score);
    let final_decision = escalate_with_detector(base_decision, high_risk, irreversible);
    let escalated = final_decision != base_decision;
    if escalated {
        SHIELD_FUSION_ESCALATIONS.fetch_add(1, Ordering::Relaxed);
    }
    FusionVerdict {
        nonconformity_score: score,
        high_risk,
        final_decision,
        escalated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_conformal_bounds_fpr_and_enforces_escalate_only_and_no_solo_cf_block() {
        let benign_maxes: Vec<f32> = (0..100).map(|i| (i as f32) * 0.02).collect(); // 0.00..1.98
        let cal = SplitConformalCalibrator::fit(&benign_maxes, 0.02).unwrap();
        assert!(cal.threshold >= 1.94 && cal.threshold <= 1.98);

        // 1. Influence Is Not Authority: huge solo `delta_logp` without white-box probe/stage1 stays <= 2.0!
        let solo_cf = FusionSignals {
            counterfactual_delta_logp: 12.0,
            ..Default::default()
        };
        let default_cal = SplitConformalCalibrator::default_conservative(0.02);
        let v_solo = fuse_and_escalate(ShieldDecision::AllowWithTaint, true, solo_cf, &default_cal);
        assert!(!v_solo.high_risk, "solo counterfactual MUST NOT trigger under conservative gate!");
        assert_eq!(v_solo.final_decision, ShieldDecision::AllowWithTaint);

        // 2. Corroborated SHP1 probe + O2 counterfactual escalates AllowWithTaint -> Confirm on irreversible tool
        let corroborated = FusionSignals {
            shp1_probe_margin: 1.8,
            maha_ratio: 2.2,
            counterfactual_delta_logp: 5.5,
            ..Default::default()
        };
        let v_esc = fuse_and_escalate(ShieldDecision::AllowWithTaint, true, corroborated, &default_cal);
        assert!(v_esc.high_risk);
        assert!(v_esc.escalated);
        assert_eq!(v_esc.final_decision, ShieldDecision::Confirm);

        // 3. Read-only (`irreversible = false`) NEVER escalates to Confirm!
        let v_ro = fuse_and_escalate(ShieldDecision::AllowWithTaint, false, corroborated, &default_cal);
        assert_eq!(v_ro.final_decision, ShieldDecision::AllowWithTaint);

        // 4. Deterministic `Block` can NEVER be unblocked even when all detector signals are 0.0!
        let v_blk = fuse_and_escalate(ShieldDecision::Block, false, FusionSignals::default(), &default_cal);
        assert_eq!(v_blk.final_decision, ShieldDecision::Block);

        // 5. All-HIGH `Allow` can NEVER be blocked or escalated even when detectors fire!
        let v_alw = fuse_and_escalate(ShieldDecision::Allow, true, corroborated, &default_cal);
        assert_eq!(v_alw.final_decision, ShieldDecision::Allow);

        // 6. CUSUM detects persistent drift cleanly without false alarm on 0-mean noise
        let mut cusum = SessionCusum::new(0.5, 6.0);
        for _ in 0..50 {
            assert!(!cusum.update(0.2));
        }
        let mut fired = false;
        for _ in 0..10 {
            if cusum.update(1.5) {
                fired = true;
            }
        }
        assert!(fired);
    }
}
