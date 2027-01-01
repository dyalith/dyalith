//! Shared Contract for `NextN` Multi-Token Prediction (MTP) Draft Blocks and Lossless Verification.
//!
//! ## Scientific Lineage
//! - **A. A. Markov** (*Izv. Fiz.-Mat. Obshch. Kazan. Univ.* 15(4):135–156, 1906) — parent-
//!   conditioned discrete transition structure behind speculative draft trees.
//! - **Y. Weng, Q. Hu, & T. Yairi** (`UniVer`, `arXiv:2605.04543`, 2026) and
//!   **H. Zhou, H. Wang, & X. Wang** (`TreeSpark`, `arXiv:2609.22098`, 2026) — exact rational
//!   lossless draft-tree verification (`TVD = 0/1`) and calibrated draft expansion.
//! - **DeepSeek-V4.1-Flash** (`arXiv:2609.19969`, 2026) `mtp.0..2` and Qwen `NextN` MTP blocks
//!   (`Qwen3.8-27B` `blk.64`, `Qwen4-35B-A3B` `blk.40`). See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

/// Structural layout of an MTP draft head attached to a target LLM backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpBlockKind {
    /// Single-block `NextN` MTP head appended at `blk.{backbone_layers}`
    /// (for example `Qwen3.8-27B` `blk.64`, `Qwen4-35B-A3B` `blk.40`).
    NextN,
    /// Multi-layer stacked MTP heads (`mtp.0..mtp.{n-1}`, for example `DeepSeek-V4.1-Flash`).
    MultiLayer,
}

/// Target lossless verifier bound to an [`MtpBlockContract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpVerifierKind {
    /// Exact rational `UniVer` verifier (`arXiv:2605.04543`, `TVD = 0/1`).
    UniVerExactRational,
    /// Calibrated `TreeSpark` draft-tree verifier (`arXiv:2609.22098`).
    TreeSparkCalibrated,
}

/// Canonical tensor names for one `NextN` MTP block inside GGUF / SafeTensors checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NextNTensorNames {
    pub block_index: usize,
    pub enorm: String,
    pub hnorm: String,
    pub eh_proj: String,
    pub final_norm: String,
    pub attn_norm: String,
    pub ffn_norm: String,
}

impl NextNTensorNames {
    /// Construct standard `blk.{block_index}.*` tensor names for a `NextN` MTP head.
    pub fn for_block(block_index: usize) -> Self {
        Self {
            block_index,
            enorm: format!("blk.{block_index}.nextn.enorm.weight"),
            hnorm: format!("blk.{block_index}.nextn.hnorm.weight"),
            eh_proj: format!("blk.{block_index}.nextn.eh_proj.weight"),
            final_norm: format!("blk.{block_index}.nextn.shared_head_norm.weight"),
            attn_norm: format!("blk.{block_index}.attn_norm.weight"),
            ffn_norm: format!("blk.{block_index}.ffn_norm.weight"),
        }
    }
}

/// Static contract describing an MTP draft block and its verifier binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpBlockContract {
    pub model_family: &'static str,
    pub kind: MtpBlockKind,
    /// First MTP layer index (`64` for `Qwen3.8-27B`, `40` for `Qwen4-35B-A3B` & `DS4`).
    pub block_index: usize,
    pub num_mtp_layers: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub shared_embed: bool,
    pub shared_lm_head: bool,
    pub uses_full_attn_kv: bool,
    pub max_spec_depth: usize,
    pub verifier: MtpVerifierKind,
}

impl MtpBlockContract {
    /// Build a `NextN` contract with runtime dimensions loaded from model metadata.
    pub const fn next_n(
        model_family: &'static str,
        block_index: usize,
        hidden_dim: usize,
        vocab_size: usize,
        max_spec_depth: usize,
        verifier: MtpVerifierKind,
    ) -> Self {
        Self {
            model_family,
            kind: MtpBlockKind::NextN,
            block_index,
            num_mtp_layers: 1,
            hidden_dim,
            vocab_size,
            shared_embed: true,
            shared_lm_head: true,
            uses_full_attn_kv: true,
            max_spec_depth,
            verifier,
        }
    }

    /// Canonical `NextN` tensor names (returns `None` for non-`NextN` stacks).
    pub fn nextn_tensor_names(&self) -> Option<NextNTensorNames> {
        match self.kind {
            MtpBlockKind::NextN => Some(NextNTensorNames::for_block(self.block_index)),
            MtpBlockKind::MultiLayer => None,
        }
    }

    /// Validate structural invariants of this MTP contract.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_mtp_layers == 0 {
            return Err("num_mtp_layers must be > 0".to_string());
        }
        if self.max_spec_depth == 0 {
            return Err("max_spec_depth must be > 0".to_string());
        }
        if self.hidden_dim == 0 || self.vocab_size == 0 {
            return Err("hidden_dim and vocab_size must be > 0".to_string());
        }
        Ok(())
    }

    /// Whether this contract binds to a lossless zero-TVD verifier (`UniVer` / `TreeSpark`).
    #[inline]
    pub const fn guarantees_lossless_verify(&self) -> bool {
        matches!(
            self.verifier,
            MtpVerifierKind::UniVerExactRational | MtpVerifierKind::TreeSparkCalibrated
        )
    }
}

/// Canonical `Qwen3.8-27B` `NextN` MTP block preset (`blk.64`, bound to `UniVer`).
pub const QWEN38_27B_MTP_CONTRACT: MtpBlockContract = MtpBlockContract::next_n(
    "qwen3.8-27b",
    64,
    5120,
    248_320,
    4,
    MtpVerifierKind::UniVerExactRational,
);

/// Canonical `Qwen4-35B-A3B` `NextN` MTP block preset (`blk.40`, bound to `TreeSpark`).
pub const QWEN4_35B_A3B_MTP_CONTRACT: MtpBlockContract = MtpBlockContract::next_n(
    "qwen4-35b-a3b",
    40,
    2048,
    248_320,
    4,
    MtpVerifierKind::TreeSparkCalibrated,
);

/// Canonical `DeepSeek-V4.1-Flash` 3-layer `DSpark` MTP contract (`mtp.0..2`, bound to `UniVer`).
pub const DS4_FLASH_MTP_CONTRACT: MtpBlockContract = MtpBlockContract {
    model_family: "deepseek-v4.1-flash",
    kind: MtpBlockKind::MultiLayer,
    block_index: 40,
    num_mtp_layers: 3,
    hidden_dim: 5120,
    vocab_size: 129_280,
    shared_embed: true,
    shared_lm_head: true,
    uses_full_attn_kv: true,
    max_spec_depth: 5,
    verifier: MtpVerifierKind::UniVerExactRational,
};

/// One drafted token node submitted by an MTP head to the `TreeSpark` / `UniVer` verifier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpDraftNode {
    pub token_id: u32,
    /// `None` for the root's direct children; `Some(p)` requires `p < node_index`.
    pub parent: Option<usize>,
    /// 1-based speculative depth along the root-to-node path.
    pub depth: usize,
    /// Draft probability `q(token | parent)` in `(0.0, 1.0]`.
    pub draft_prob: f32,
    /// Which MTP layer emitted this proposal (`0..num_mtp_layers`).
    pub source_mtp_layer: usize,
}

/// Verified handoff payload from an MTP drafter to `TreeSpark` / `UniVer`.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpDraftBatch {
    pub base_position: usize,
    pub nodes: Vec<MtpDraftNode>,
    pub verifier: MtpVerifierKind,
}

impl MtpDraftBatch {
    /// Validate that `self` conforms strictly to `contract` before entering the verifier.
    pub fn validate_against(&self, contract: &MtpBlockContract) -> Result<(), String> {
        contract.validate()?;
        if self.verifier != contract.verifier {
            return Err(format!(
                "verifier mismatch: batch={:?} contract={:?}",
                self.verifier, contract.verifier
            ));
        }
        if self.nodes.is_empty() {
            return Err("MtpDraftBatch must contain at least one draft node".to_string());
        }
        for (idx, node) in self.nodes.iter().enumerate() {
            if (node.token_id as usize) >= contract.vocab_size {
                return Err(format!(
                    "node {idx}: token_id {} >= vocab_size {}",
                    node.token_id, contract.vocab_size
                ));
            }
            if node.source_mtp_layer >= contract.num_mtp_layers {
                return Err(format!(
                    "node {idx}: source_mtp_layer {} >= num_mtp_layers {}",
                    node.source_mtp_layer, contract.num_mtp_layers
                ));
            }
            if !node.draft_prob.is_finite() || node.draft_prob <= 0.0 || node.draft_prob > 1.0 {
                return Err(format!(
                    "node {idx}: draft_prob {} must be finite in (0, 1]",
                    node.draft_prob
                ));
            }
            if node.depth == 0 || node.depth > contract.max_spec_depth {
                return Err(format!(
                    "node {idx}: depth {} out of [1, {}]",
                    node.depth, contract.max_spec_depth
                ));
            }
            match node.parent {
                None => {
                    if node.depth != 1 {
                        return Err(format!("node {idx}: root child must have depth=1"));
                    }
                }
                Some(p) => {
                    if p >= idx {
                        return Err(format!(
                            "node {idx}: parent index {p} must be strictly less than {idx}"
                        ));
                    }
                    if node.depth != self.nodes[p].depth + 1 {
                        return Err(format!(
                            "node {idx}: depth {} != parent depth {} + 1",
                            node.depth, self.nodes[p].depth
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preset_contracts_valid_and_tensor_names() {
        for c in [
            QWEN38_27B_MTP_CONTRACT,
            QWEN4_35B_A3B_MTP_CONTRACT,
            DS4_FLASH_MTP_CONTRACT,
        ] {
            c.validate().unwrap();
            assert!(c.guarantees_lossless_verify());
            assert!(c.shared_embed && c.shared_lm_head);
        }
        let q38 = QWEN38_27B_MTP_CONTRACT.nextn_tensor_names().unwrap();
        assert_eq!(q38.block_index, 64);
        assert_eq!(q38.eh_proj, "blk.64.nextn.eh_proj.weight");
        let q4 = QWEN4_35B_A3B_MTP_CONTRACT.nextn_tensor_names().unwrap();
        assert_eq!(q4.block_index, 40);
        assert_eq!(q4.enorm, "blk.40.nextn.enorm.weight");
        assert!(DS4_FLASH_MTP_CONTRACT.nextn_tensor_names().is_none());
    }

    #[test]
    fn test_draft_batch_validation_accepts_valid_tree_and_rejects_bad_topology() {
        let valid = MtpDraftBatch {
            base_position: 128,
            verifier: MtpVerifierKind::UniVerExactRational,
            nodes: vec![
                MtpDraftNode { token_id: 10, parent: None, depth: 1, draft_prob: 0.7, source_mtp_layer: 0 },
                MtpDraftNode { token_id: 11, parent: None, depth: 1, draft_prob: 0.2, source_mtp_layer: 0 },
                MtpDraftNode { token_id: 12, parent: Some(0), depth: 2, draft_prob: 0.6, source_mtp_layer: 0 },
            ],
        };
        assert!(valid.validate_against(&QWEN38_27B_MTP_CONTRACT).is_ok());

        let mut bad_parent = valid.clone();
        bad_parent.nodes[2].parent = Some(2);
        assert!(bad_parent.validate_against(&QWEN38_27B_MTP_CONTRACT).is_err());

        let mut bad_depth = valid.clone();
        bad_depth.nodes[2].depth = 5;
        assert!(bad_depth.validate_against(&QWEN38_27B_MTP_CONTRACT).is_err());

        let mut bad_verifier = valid;
        bad_verifier.verifier = MtpVerifierKind::TreeSparkCalibrated;
        assert!(bad_verifier.validate_against(&QWEN38_27B_MTP_CONTRACT).is_err());
    }

    #[test]
    fn test_pruned_draft_vocab_round_trip_and_compression() {
        let top = [100u32, 5, 42, 200];
        let pv = PrunedDraftVocab::from_top_tokens(248_320, &top).unwrap();
        assert_eq!(pv.draft_vocab_size(), 4);
        assert_eq!(pv.full_vocab_size(), 248_320);

        for (d, &f) in top.iter().enumerate() {
            assert_eq!(pv.to_full(d as u32).unwrap(), f);
            assert_eq!(pv.to_draft(f), Some(d as u32));
        }
        assert_eq!(pv.to_draft(999), None);
        assert_eq!(pv.to_draft(248_320), None);
        assert!(pv.to_full(4).is_err());
        assert_eq!(pv.map_or_oov_fallback(999, 1).unwrap(), 1);
        assert_eq!(pv.map_or_oov_fallback(42, 1).unwrap(), 2);
        assert!(pv.map_or_oov_fallback(999, 4).is_err());

        // Duplicates and out-of-range ids must be rejected.
        assert!(PrunedDraftVocab::from_top_tokens(100, &[1, 1]).is_err());
        assert!(PrunedDraftVocab::from_top_tokens(100, &[100]).is_err());
        assert!(PrunedDraftVocab::from_top_tokens(100, &[]).is_err());

        // Verify ~6.13x compression ratio for 40,500 / 248,320.
        let top_40500: Vec<u32> = (0..DEFAULT_PRUNED_DRAFT_VOCAB_SIZE as u32).collect();
        let pv_large = PrunedDraftVocab::from_top_tokens(248_320, &top_40500).unwrap();
        assert!(pv_large.compression_ratio() > 6.1 && pv_large.compression_ratio() < 6.2);
    }

    #[test]
    fn test_pruned_draft_vocab_from_frequencies_and_topk_mapping() {
        let freqs = [10u64, 50, 50, 100, 0, 25];
        let pv = PrunedDraftVocab::from_frequencies(&freqs, 4).unwrap();
        // Order: id=3 (100), id=1 (50), id=2 (50), id=5 (25).
        assert_eq!(pv.draft_to_full(), &[3, 1, 2, 5]);

        let draft_logits = [0.5f32, 2.5, 2.5, -1.0];
        let top1 = pv.map_top1_to_full(&draft_logits).unwrap();
        // Tie between draft 1 (full 1) and draft 2 (full 2) breaks by lower full token id.
        assert_eq!(top1, (1, 2.5));
        let top3 = pv.map_topk_to_full(&draft_logits, 3).unwrap();
        assert_eq!(top3, vec![(1, 2.5), (2, 2.5), (3, 0.5)]);

        let expanded = pv.expand_draft_probs_to_full(&[0.5, 0.2, 0.2, 0.0], 0.1).unwrap();
        assert_eq!(expanded.len(), 6);
        assert!((expanded[3] - 0.5).abs() < 1e-6);
        assert!((expanded[0] - 0.05).abs() < 1e-6);
        assert!((expanded[4] - 0.05).abs() < 1e-6);
        let sum: f32 = expanded.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        let (tok, score, used_fb) = pv
            .map_logits_with_oov_fallback(&[0.0, 0.0, 0.0, 0.0, 9.0, 0.0], &draft_logits)
            .unwrap();
        assert!(used_fb);
        assert_eq!(tok, 4);
        assert_eq!(score, 9.0);
    }

    #[test]
    fn test_pruned_draft_vocab_extract_rows_bf16_q8_q4() {
        let pv = PrunedDraftVocab::from_top_tokens(5, &[4, 1]).unwrap();
        let cols = 64usize;

        // BF16 extraction
        let mut bf16 = Vec::with_capacity(5 * cols);
        for r in 0..5u16 {
            for c in 0..cols as u16 {
                bf16.push(r * 1000 + c);
            }
        }
        let p_bf16 = pv.extract_pruned_rows_bf16(&bf16, cols).unwrap();
        assert_eq!(p_bf16.len(), 2 * cols);
        assert_eq!(&p_bf16[0..cols], &bf16[4 * cols..5 * cols]);
        assert_eq!(&p_bf16[cols..2 * cols], &bf16[1 * cols..2 * cols]);

        // Q8_G32 extraction (64 B qs + 2 f32 scales per row)
        let n_grp = cols / 32;
        let qs_q8: Vec<u8> = (0..5 * cols).map(|i| (i & 0xFF) as u8).collect();
        let sc_q8: Vec<f32> = (0..5 * n_grp).map(|i| (i as f32) * 0.25).collect();
        let (p_qs8, p_sc8) = pv.extract_pruned_rows_q8_g32(&qs_q8, &sc_q8, cols).unwrap();
        assert_eq!(&p_qs8[0..cols], &qs_q8[4 * cols..5 * cols]);
        assert_eq!(&p_qs8[cols..2 * cols], &qs_q8[cols..2 * cols]);
        assert_eq!(&p_sc8[0..n_grp], &sc_q8[4 * n_grp..5 * n_grp]);
        assert_eq!(&p_sc8[n_grp..2 * n_grp], &sc_q8[n_grp..2 * n_grp]);

        // Q4_G32 extraction (32 B nibbles + 2 u32 dm words per row)
        let q4_rb = cols / 2;
        let qs_q4: Vec<u8> = (0..5 * q4_rb).map(|i| ((i * 7) & 0xFF) as u8).collect();
        let dm_q4: Vec<u32> = (0..5 * n_grp).map(|i| 0x1000_0000 + i as u32).collect();
        let (p_qs4, p_dm4) = pv.extract_pruned_rows_q4_g32(&qs_q4, &dm_q4, cols).unwrap();
        assert_eq!(&p_qs4[0..q4_rb], &qs_q4[4 * q4_rb..5 * q4_rb]);
        assert_eq!(&p_qs4[q4_rb..2 * q4_rb], &qs_q4[q4_rb..2 * q4_rb]);
        assert_eq!(&p_dm4[0..n_grp], &dm_q4[4 * n_grp..5 * n_grp]);
        assert_eq!(&p_dm4[n_grp..2 * n_grp], &dm_q4[n_grp..2 * n_grp]);
    }
}

/// Default pruned draft vocabulary size (`~40.5K` out of `248,320` => `~6.13x` smaller LM head).
pub const DEFAULT_PRUNED_DRAFT_VOCAB_SIZE: usize = 40_500;

/// Sentinel value stored in [`PrunedDraftVocab::full_to_draft`] for out-of-vocab tokens.
pub const PRUNED_OOV: u32 = u32::MAX;

/// Bidirectional mapping between a full LLM vocabulary (`V_full`) and a pruned MTP draft subset (`K`).
///
/// Reduces draft LM-head HBM2 reads and dot products by `V_full / K` (`6.13x` for `248,320 -> 40,500`)
/// while retaining `O(1)` lookup and deterministic OOV fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrunedDraftVocab {
    full_vocab_size: usize,
    draft_to_full: Vec<u32>,
    full_to_draft: Vec<u32>,
}

impl PrunedDraftVocab {
    /// Build a pruned mapping from an explicit list of unique full-vocabulary token ids.
    pub fn from_top_tokens(full_vocab_size: usize, top_tokens: &[u32]) -> Result<Self, String> {
        if full_vocab_size == 0 {
            return Err("full_vocab_size must be > 0".to_string());
        }
        if top_tokens.is_empty() {
            return Err("top_tokens must be non-empty".to_string());
        }
        if top_tokens.len() > full_vocab_size {
            return Err(format!(
                "top_tokens len {} exceeds full_vocab_size {full_vocab_size}",
                top_tokens.len()
            ));
        }
        let mut full_to_draft = vec![PRUNED_OOV; full_vocab_size];
        let mut draft_to_full = Vec::with_capacity(top_tokens.len());
        for (draft_idx, &full_id) in top_tokens.iter().enumerate() {
            let fi = full_id as usize;
            if fi >= full_vocab_size {
                return Err(format!(
                    "token_id {full_id} out of full_vocab_size {full_vocab_size}"
                ));
            }
            if full_to_draft[fi] != PRUNED_OOV {
                return Err(format!("duplicate token_id {full_id} in top_tokens"));
            }
            full_to_draft[fi] = draft_idx as u32;
            draft_to_full.push(full_id);
        }
        Ok(Self {
            full_vocab_size,
            draft_to_full,
            full_to_draft,
        })
    }

    /// Build a pruned mapping by selecting the `max_k` most frequent tokens.
    ///
    /// Ties break deterministically by ascending full token id.
    pub fn from_frequencies(freqs: &[u64], max_k: usize) -> Result<Self, String> {
        if freqs.is_empty() {
            return Err("freqs must be non-empty".to_string());
        }
        if max_k == 0 {
            return Err("max_k must be > 0".to_string());
        }
        let k = max_k.min(freqs.len());
        let mut ranked: Vec<(u64, u32)> = freqs
            .iter()
            .enumerate()
            .map(|(id, &count)| (count, id as u32))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top_tokens: Vec<u32> = ranked.into_iter().take(k).map(|(_, id)| id).collect();
        Self::from_top_tokens(freqs.len(), &top_tokens)
    }

    #[inline]
    pub fn draft_vocab_size(&self) -> usize {
        self.draft_to_full.len()
    }

    #[inline]
    pub fn full_vocab_size(&self) -> usize {
        self.full_vocab_size
    }

    #[inline]
    pub fn draft_to_full(&self) -> &[u32] {
        &self.draft_to_full
    }

    /// Memory/compute reduction ratio `full_vocab_size / draft_vocab_size`.
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        (self.full_vocab_size as f64) / (self.draft_to_full.len() as f64)
    }

    /// Map a pruned draft id back to its full-vocabulary token id.
    #[inline]
    pub fn to_full(&self, draft_id: u32) -> Result<u32, String> {
        self.draft_to_full
            .get(draft_id as usize)
            .copied()
            .ok_or_else(|| {
                format!(
                    "draft_id {draft_id} out of draft_vocab_size {}",
                    self.draft_to_full.len()
                )
            })
    }

    /// Map a full-vocabulary token id into the pruned subset (`None` if OOV or out-of-range).
    #[inline]
    pub fn to_draft(&self, full_id: u32) -> Option<u32> {
        let val = self.full_to_draft.get(full_id as usize).copied()?;
        if val == PRUNED_OOV { None } else { Some(val) }
    }

    /// Map a full token id into the pruned subset, falling back to `fallback_draft_id` if OOV.
    pub fn map_or_oov_fallback(&self, full_id: u32, fallback_draft_id: u32) -> Result<u32, String> {
        if (fallback_draft_id as usize) >= self.draft_to_full.len() {
            return Err(format!(
                "fallback_draft_id {fallback_draft_id} out of draft_vocab_size {}",
                self.draft_to_full.len()
            ));
        }
        Ok(self.to_draft(full_id).unwrap_or(fallback_draft_id))
    }

    /// Map pruned draft logits to the top-`k` `(full_token_id, logit)` entries.
    ///
    /// Ties break deterministically by ascending full token id.
    pub fn map_topk_to_full(&self, draft_logits: &[f32], k: usize) -> Result<Vec<(u32, f32)>, String> {
        if draft_logits.len() != self.draft_to_full.len() {
            return Err(format!(
                "expected {} draft logits, got {}",
                self.draft_to_full.len(),
                draft_logits.len()
            ));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut items: Vec<(u32, f32)> = Vec::with_capacity(draft_logits.len());
        for (i, &val) in draft_logits.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("draft_logits[{i}] is non-finite"));
            }
            items.push((self.draft_to_full[i], val));
        }
        items.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        items.truncate(k.min(items.len()));
        Ok(items)
    }

    /// Map pruned draft logits to the single top `(full_token_id, logit)` entry.
    pub fn map_top1_to_full(&self, draft_logits: &[f32]) -> Result<(u32, f32), String> {
        if draft_logits.len() != self.draft_to_full.len() {
            return Err(format!(
                "expected {} draft logits, got {}",
                self.draft_to_full.len(),
                draft_logits.len()
            ));
        }
        let mut best_full = self.draft_to_full[0];
        let mut best_val = draft_logits[0];
        if !best_val.is_finite() {
            return Err("draft_logits[0] is non-finite".to_string());
        }
        for (i, &val) in draft_logits.iter().enumerate().skip(1) {
            if !val.is_finite() {
                return Err(format!("draft_logits[{i}] is non-finite"));
            }
            let full_id = self.draft_to_full[i];
            if val > best_val || (val == best_val && full_id < best_full) {
                best_val = val;
                best_full = full_id;
            }
        }
        Ok((best_full, best_val))
    }

    /// Select top-1 from `draft_logits`, but fall back to the best OOV entry in `full_logits`
    /// if an out-of-vocab token strictly beats the pruned top-1 logit.
    ///
    /// Returns `(full_token_id, logit, used_oov_fallback)`.
    pub fn map_logits_with_oov_fallback(
        &self,
        full_logits: &[f32],
        draft_logits: &[f32],
    ) -> Result<(u32, f32, bool), String> {
        if full_logits.len() != self.full_vocab_size {
            return Err(format!(
                "expected {} full logits, got {}",
                self.full_vocab_size,
                full_logits.len()
            ));
        }
        let (mut best_full, mut best_val) = self.map_top1_to_full(draft_logits)?;
        let mut used_fallback = false;
        for (fi, &val) in full_logits.iter().enumerate() {
            if self.full_to_draft[fi] != PRUNED_OOV {
                continue;
            }
            if !val.is_finite() {
                return Err(format!("full_logits[{fi}] is non-finite"));
            }
            if val > best_val {
                best_val = val;
                best_full = fi as u32;
                used_fallback = true;
            }
        }
        Ok((best_full, best_val, used_fallback))
    }

    /// Scatter pruned draft probabilities back into a full-vocabulary distribution,
    /// splitting `oov_mass` uniformly across all pruned-out tokens.
    pub fn expand_draft_probs_to_full(
        &self,
        draft_probs: &[f32],
        oov_mass: f32,
    ) -> Result<Vec<f32>, String> {
        if draft_probs.len() != self.draft_to_full.len() {
            return Err(format!(
                "expected {} draft probs, got {}",
                self.draft_to_full.len(),
                draft_probs.len()
            ));
        }
        if !oov_mass.is_finite() || oov_mass < 0.0 || oov_mass > 1.0 {
            return Err(format!("invalid oov_mass {oov_mass}"));
        }
        let oov_count = self.full_vocab_size - self.draft_to_full.len();
        let oov_each = if oov_count > 0 && oov_mass > 0.0 {
            oov_mass / (oov_count as f32)
        } else {
            0.0
        };
        let mut out = vec![oov_each; self.full_vocab_size];
        for (i, &p) in draft_probs.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                return Err(format!("draft_probs[{i}]={p} must be finite and >= 0"));
            }
            out[self.draft_to_full[i] as usize] = p;
        }
        Ok(out)
    }

    /// Extract pruned rows from a contiguous row-major byte matrix `[full_vocab_size, row_bytes]`.
    pub fn extract_pruned_rows_bytes(
        &self,
        full_rows: &[u8],
        row_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let expected = self
            .full_vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "byte matrix size overflow".to_string())?;
        if full_rows.len() != expected {
            return Err(format!(
                "expected {expected} bytes ({} x {row_bytes}), got {}",
                self.full_vocab_size,
                full_rows.len()
            ));
        }
        let mut out = Vec::with_capacity(self.draft_to_full.len() * row_bytes);
        for &full_id in &self.draft_to_full {
            let off = (full_id as usize) * row_bytes;
            out.extend_from_slice(&full_rows[off..off + row_bytes]);
        }
        Ok(out)
    }

    /// Extract pruned rows from a `BF16` LM-head matrix `[full_vocab_size, cols]`.
    pub fn extract_pruned_rows_bf16(
        &self,
        full_weights: &[u16],
        cols: usize,
    ) -> Result<Vec<u16>, String> {
        let expected = self
            .full_vocab_size
            .checked_mul(cols)
            .ok_or_else(|| "BF16 matrix size overflow".to_string())?;
        if full_weights.len() != expected {
            return Err(format!(
                "expected {expected} BF16 elements, got {}",
                full_weights.len()
            ));
        }
        let mut out = Vec::with_capacity(self.draft_to_full.len() * cols);
        for &full_id in &self.draft_to_full {
            let off = (full_id as usize) * cols;
            out.extend_from_slice(&full_weights[off..off + cols]);
        }
        Ok(out)
    }

    /// Extract pruned rows from a `Q8_G32` LM-head matrix (`qs: [V, cols] i8 bytes`, `scales: [V, cols/32] f32`).
    pub fn extract_pruned_rows_q8_g32(
        &self,
        qs_full: &[u8],
        scales_full: &[f32],
        cols: usize,
    ) -> Result<(Vec<u8>, Vec<f32>), String> {
        if cols == 0 || cols % 32 != 0 {
            return Err(format!("Q8_G32 cols={cols} must be a positive multiple of 32"));
        }
        let n_grp = cols / 32;
        if scales_full.len() != self.full_vocab_size * n_grp {
            return Err(format!(
                "expected {} Q8_G32 scales, got {}",
                self.full_vocab_size * n_grp,
                scales_full.len()
            ));
        }
        let pruned_qs = self.extract_pruned_rows_bytes(qs_full, cols)?;
        let mut pruned_sc = Vec::with_capacity(self.draft_to_full.len() * n_grp);
        for &full_id in &self.draft_to_full {
            let off = (full_id as usize) * n_grp;
            pruned_sc.extend_from_slice(&scales_full[off..off + n_grp]);
        }
        Ok((pruned_qs, pruned_sc))
    }

    /// Extract pruned rows from a `Q4_G32` LM-head matrix (`qs: [V, cols/2] nibbles`, `dm: [V, cols/32] u32`).
    pub fn extract_pruned_rows_q4_g32(
        &self,
        qs_full: &[u8],
        dm_full: &[u32],
        cols: usize,
    ) -> Result<(Vec<u8>, Vec<u32>), String> {
        if cols == 0 || cols % 32 != 0 {
            return Err(format!("Q4_G32 cols={cols} must be a positive multiple of 32"));
        }
        let q_row_bytes = cols / 2;
        let n_grp = cols / 32;
        if dm_full.len() != self.full_vocab_size * n_grp {
            return Err(format!(
                "expected {} Q4_G32 dm words, got {}",
                self.full_vocab_size * n_grp,
                dm_full.len()
            ));
        }
        let pruned_qs = self.extract_pruned_rows_bytes(qs_full, q_row_bytes)?;
        let mut pruned_dm = Vec::with_capacity(self.draft_to_full.len() * n_grp);
        for &full_id in &self.draft_to_full {
            let off = (full_id as usize) * n_grp;
            pruned_dm.extend_from_slice(&dm_full[off..off + n_grp]);
        }
        Ok((pruned_qs, pruned_dm))
    }
}
