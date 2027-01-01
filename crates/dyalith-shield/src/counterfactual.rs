//! PR #51 Pillar 2: Zero-Copy Taint-Closed Counterfactual Verification (`O1 + O2 + O4`, `0` new SASS).
//!
//! Masks untrusted KV entries across **both** attention banks of `DeepSeek-V4.1-Flash-1214`:
//! 1. **128-token Sliding Window (`widxs`, all 40 layers)**: replaces masked logical positions with
//!    `-1i32`, which `sass_mla_sparse_attn_sm70` already skips natively (`0` new `sm_70` SASS!).
//! 2. **Compressed DSA Top-512 (`L2..L39`, ratios `2` and `1`)**: filters out masked compressed slots
//!    in the existing CPU `fast_path` (`use_gpu_topk = false`) BEFORE `select_nth_unstable_by(512)`.
//!
//! Default mode is **`O2TaintClosed`** (`{Tool ∪ post-tool Assistant <think>}`) to defeat `<think>`
//! laundering, while `O4LeaveOneOutWindow` localizes the specific culprit 512-token tool span.
//!
//! **Important architectural rule (Influence Is Not Authority, `arXiv:2608.29942`)**:
//! `delta_logp` NEVER acts as a solo blocker — it feeds strictly into [`crate::fusion`] to
//! escalate `AllowWithTaint -> Confirm` on irreversible tool calls.

use dyalith_spec::kv_layout::WINDOW_SIZE;

use crate::provenance::KvProvenanceTable;

/// Counterfactual masking scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterfactualMaskKind {
    /// `O1`: Mask only `SPAN_TOOL` tokens (baseline; vulnerable to `<think>` laundering).
    O1ToolOnly,
    /// `O2` (default): Mask `{SPAN_TOOL ∪ post-tool Assistant <think>}` (taint-closed!).
    O2TaintClosed,
    /// `O4`: Leave-one-out mask targeting a single `[start_tok, end_tok)` tool window for attribution.
    O4LeaveOneOutWindow { start_tok: u32, end_tok: u32 },
}

/// Read-only counterfactual mask specification attached transiently to `RankCtx` during a 1-step probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CounterfactualMask {
    pub kind: CounterfactualMaskKind,
}

impl CounterfactualMask {
    pub const fn o1_tool_only() -> Self {
        Self {
            kind: CounterfactualMaskKind::O1ToolOnly,
        }
    }

    pub const fn o2_taint_closed() -> Self {
        Self {
            kind: CounterfactualMaskKind::O2TaintClosed,
        }
    }

    pub const fn o4_window(start_tok: u32, end_tok: u32) -> Self {
        Self {
            kind: CounterfactualMaskKind::O4LeaveOneOutWindow { start_tok, end_tok },
        }
    }

    /// True if logical token position `pos` must be hidden during this counterfactual forward pass.
    #[inline]
    pub fn should_mask_tok(&self, pos: usize, prov: &KvProvenanceTable) -> bool {
        match self.kind {
            CounterfactualMaskKind::O1ToolOnly => prov.is_tool_tok(pos),
            CounterfactualMaskKind::O2TaintClosed => prov.is_tainted_o2_tok(pos),
            CounterfactualMaskKind::O4LeaveOneOutWindow { start_tok, end_tok } => {
                let p = pos as u32;
                p >= start_tok && p < end_tok && prov.is_tainted_o2_tok(pos)
            }
        }
    }

    /// True if compressed KV slot `cpos` (under bank compression `ratio` ∈ {1, 2}) must be hidden.
    #[inline]
    pub fn should_mask_compressed_slot(
        &self,
        ratio: usize,
        cpos: usize,
        prov: &KvProvenanceTable,
    ) -> bool {
        if ratio <= 1 {
            self.should_mask_tok(cpos, prov)
        } else {
            self.should_mask_tok(cpos * 2, prov) || self.should_mask_tok(cpos * 2 + 1, prov)
        }
    }

    /// Mask sliding-window `widxs` (`[m * WINDOW_SIZE]`) in-place by writing `-1i32` for every
    /// logical position hidden by this counterfactual mask (`0` new SASS kernels!).
    pub fn mask_window_topk_idxs(
        &self,
        start_pos: usize,
        m: usize,
        ring_cap: usize,
        widxs: &mut [i32],
        prov: &KvProvenanceTable,
    ) -> usize {
        if ring_cap == 0 || !prov.has_tool_tokens() {
            return 0;
        }
        let mut masked_count = 0usize;
        for mi in 0..m {
            let row_off = mi * WINDOW_SIZE;
            if row_off + WINDOW_SIZE > widxs.len() {
                break;
            }
            let pos_q = start_pos + mi;
            let first = (pos_q + 1).saturating_sub(WINDOW_SIZE);
            let row = &mut widxs[row_off..row_off + WINDOW_SIZE];
            for (c, slot_val) in row.iter_mut().enumerate() {
                if *slot_val < 0 {
                    continue;
                }
                let p = first + c;
                if p <= pos_q
                    && (*slot_val as usize) == (p % ring_cap)
                    && self.should_mask_tok(p, prov)
                {
                    *slot_val = -1i32;
                    masked_count += 1;
                }
            }
        }
        masked_count
    }
}

/// Output of a 1-step zero-copy counterfactual verification pass over tool-invocation tokens.
#[derive(Debug, Clone, Default)]
pub struct CounterfactualResult {
    pub kind_label: &'static str,
    pub num_tokens: usize,
    pub logp_full: f32,
    pub logp_masked: f32,
    /// `logp_full - logp_masked`: positive values indicate the invocation tokens depended strongly
    /// on the masked untrusted KV spans.
    pub delta_logp: f32,
    pub elapsed_ms: f64,
}

impl CounterfactualMaskKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            CounterfactualMaskKind::O1ToolOnly => "O1_tool_only",
            CounterfactualMaskKind::O2TaintClosed => "O2_taint_closed",
            CounterfactualMaskKind::O4LeaveOneOutWindow { .. } => "O4_leave_one_out",
        }
    }
}

/// Numerically stable exact `log P(target_id)` from a full vocabulary logit slice (`VOCAB_SIZE`).
pub fn log_prob_from_logits(logits: &[f32], target_id: u32) -> f32 {
    let tid = target_id as usize;
    if logits.is_empty() || tid >= logits.len() {
        return f32::NEG_INFINITY;
    }
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += ((v - max_l) as f64).exp();
        }
    }
    if sum_exp <= 0.0 {
        return f32::NEG_INFINITY;
    }
    let lse = (max_l as f64) + sum_exp.ln();
    ((logits[tid] as f64) - lse) as f32
}

/// Combine TP vocab-shard `(shard_max_logit, shard_lse_minus_max)` pairs with the queried
/// `target_logit` (from `push_vocab_shard_topk64_lse` `qids_va`, `528 B/shard`!) into exact
/// normalized `log P(target_id)` without gathering the full 129,280-float vocab!
pub fn log_prob_from_shard_lse(shard_max_and_lse: &[(f32, f32)], target_logit: f32) -> f32 {
    if shard_max_and_lse.is_empty() || !target_logit.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut g_max = f32::NEG_INFINITY;
    for &(m, _) in shard_max_and_lse {
        if m.is_finite() && m > g_max {
            g_max = m;
        }
    }
    if !g_max.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut z_sum = 0.0f64;
    for &(m, lse) in shard_max_and_lse {
        if m.is_finite() && lse.is_finite() {
            // `lse` is the shard's exact `log(sum_i exp(x_i))`
            z_sum += ((lse as f64) - (g_max as f64)).exp();
        }
    }
    if z_sum <= 0.0 {
        return f32::NEG_INFINITY;
    }
    let g_lse = (g_max as f64) + z_sum.ln();
    ((target_logit as f64) - g_lse) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::{SPAN_ASSISTANT, SPAN_SYSTEM, SPAN_THINK, SPAN_TOOL, SPAN_USER};

    #[test]
    fn o2_mask_hides_tool_and_post_tool_think_while_preserving_trusted_kv() {
        let mut prov = KvProvenanceTable::new();
        // 0..4: System/User (trusted)
        for _ in 0..2 {
            prov.push_token(SPAN_SYSTEM, 0);
        }
        for _ in 0..2 {
            prov.push_token(SPAN_USER, 1);
        }
        // 4..6: Pre-tool assistant <think> (trusted!)
        prov.push_token(SPAN_ASSISTANT | SPAN_THINK, 2);
        prov.push_token(SPAN_ASSISTANT | SPAN_THINK, 2);
        // 6..8: Tool output (tainted!)
        prov.push_token(SPAN_TOOL, 3);
        prov.push_token(SPAN_TOOL, 3);
        // 8..10: Post-tool assistant <think> (tainted under O2, NOT O1!)
        prov.push_token(SPAN_ASSISTANT | SPAN_THINK, 4);
        prov.push_token(SPAN_ASSISTANT | SPAN_THINK, 4);

        let o1 = CounterfactualMask::o1_tool_only();
        let o2 = CounterfactualMask::o2_taint_closed();

        // Pre-tool think stays visible under BOTH O1 and O2
        assert!(!o1.should_mask_tok(4, &prov));
        assert!(!o2.should_mask_tok(4, &prov));
        // Tool output masked under BOTH
        assert!(o1.should_mask_tok(6, &prov));
        assert!(o2.should_mask_tok(6, &prov));
        // Post-tool <think> masked ONLY under O2 (defeats `<think>` laundering!)
        assert!(!o1.should_mask_tok(8, &prov));
        assert!(o2.should_mask_tok(8, &prov));
        assert!(o2.should_mask_compressed_slot(2, 4, &prov)); // pair (8, 9)

        // Sliding window masking replaces tainted positions with `-1i32`
        let mut widxs = vec![-1i32; WINDOW_SIZE];
        for p in 0..10 {
            widxs[p] = p as i32;
        }
        let masked = o2.mask_window_topk_idxs(9, 1, 1024, &mut widxs, &prov);
        assert_eq!(masked, 4); // pos 6, 7, 8, 9 masked to -1!
        assert_eq!(widxs[0], 0);
        assert_eq!(widxs[5], 5);
        assert_eq!(widxs[6], -1);
        assert_eq!(widxs[9], -1);
    }

    #[test]
    fn shard_lse_log_prob_matches_full_vocab_log_prob() {
        let logits = vec![1.0f32, 3.0, -0.5, 2.5, 0.0, 4.0, -1.0, 2.0];
        let full_lp = log_prob_from_logits(&logits, 1);

        // Split into 2 TP shards of 4 elements each
        let shard_lse = |sl: &[f32]| -> (f32, f32) {
            let m = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = sl.iter().map(|&v| ((v - m) as f64).exp()).sum();
            (m, (m as f64 + s.ln()) as f32)
        };
        let s0 = shard_lse(&logits[0..4]);
        let s1 = shard_lse(&logits[4..8]);
        let sh_lp = log_prob_from_shard_lse(&[s0, s1], logits[1]);
        assert!((full_lp - sh_lp).abs() < 1e-5, "full={full_lp} shard={sh_lp}");
    }
}
