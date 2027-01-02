//! Zero-Training Language-Targeted Draft Vocabulary Swap (`V_draft -> V_target`).
//!
//! Dynamically detects the active script/content regime (`Latin`, `Code`, `Cyrillic`, `Cjk`,
//! `Mixed`) from recent context tokens and builds a compact, strictly bijective subset projection
//! (`V_draft -> V_target`, e.g. `32K`–`64K` Cyrillic-heavy or Code-heavy active draft vocabulary)
//! **without retraining**, slicing draft LM-head rows/logits cleanly with `O(1)` ID mapping and
//! deterministic full-vocabulary fallback on out-of-subset tokens.
//!
//! ## Primary Scientific & Algorithmic Pioneers
//! - **C. E. Shannon** (USA, 1948) — *A Mathematical Theory of Communication* (*Bell System Tech. J.*
//!   27:379–423, 623–656), active symbol-support coding and source entropy.
//! - **G. K. Zipf** (USA, 1935 / 1949) — heavy-tailed empirical token rank skew motivating compact
//!   active vocabularies.
//! - **T. Kilburn, D. B. G. Edwards, M. J. Lanigan, & F. H. Sumner** (UK, 1962) — *One-Level
//!   Storage System* (*IRE Trans. Electron. Comput.* EC-11), demand-paged working sets.
//! - **Unicode Consortium** (International, 1991–) — standardized script block ranges (Latin,
//!   Cyrillic, CJK/Kana/Hangul).
//!
//! ## Modern Open-Source Engineering Inspiration / Adaptation
//! - **Alexey Fateev (`@superalesha`)** — *Tundra / Strata / `qwen4-opt`* zero-training
//!   Cyrillic-targeted draft vocabulary swap and pruned MTP draft LM-head slicing (engineering
//!   adaptation; complements [`dyalith_spec::mtp_draft::PrunedDraftVocab`]).
//!
//! Pure `std` Rust — zero external crates, zero unsafe code, zero runtime GPU linkage.

use std::cmp::Ordering;

use dyalith_spec::mtp_draft::{PrunedDraftVocab, PRUNED_OOV};

use crate::ds4_tokenizer::Ds4Tokenizer;

/// Sentinel stored in [`DraftVocabMap::target_to_draft`] for tokens outside the active subset.
pub const DRAFT_OOV: u32 = PRUNED_OOV;

/// Recommended compact draft subset sizes for common multilingual / code workloads.
pub const DEFAULT_DRAFT_VOCAB_32K: usize = 32_768;
pub const DEFAULT_DRAFT_VOCAB_64K: usize = 65_536;

/// Bitflags classifying the Unicode/syntax role of an individual vocabulary token.
pub const TOK_FLAG_SPECIAL: u8 = 1 << 0;
pub const TOK_FLAG_SINGLE_BYTE: u8 = 1 << 1;
pub const TOK_FLAG_LATIN: u8 = 1 << 2;
pub const TOK_FLAG_CODE: u8 = 1 << 3;
pub const TOK_FLAG_CYRILLIC: u8 = 1 << 4;
pub const TOK_FLAG_CJK: u8 = 1 << 5;
pub const TOK_FLAG_DIGIT: u8 = 1 << 6;
pub const TOK_FLAG_PUNCT_WS: u8 = 1 << 7;

/// Detected prompt/context script regime driving zero-training draft vocabulary selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScriptKind {
    Latin,
    Code,
    Cyrillic,
    Cjk,
    Mixed,
}

impl ScriptKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Latin => "latin",
            Self::Code => "code",
            Self::Cyrillic => "cyrillic",
            Self::Cjk => "cjk",
            Self::Mixed => "mixed",
        }
    }
}

/// Reason a draft-vocab step must safely fall back to the full target vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    OutOfSubsetToken,
    LowConfidence,
    TopLogitBelowThreshold,
    EmptyOrNonFinite,
}

/// Outcome of resolving a draft proposal through a compact [`DraftVocabMap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DraftProposalResult {
    InSubset {
        target_id: u32,
        draft_id: u32,
        logit: f32,
    },
    FallbackFullVocab {
        reason: FallbackReason,
    },
}

/// Detailed script breakdown produced by [`LanguageScriptDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScriptProfile {
    pub script: ScriptKind,
    pub confidence: f32,
    pub latin_chars: usize,
    pub cyrillic_chars: usize,
    pub cjk_chars: usize,
    pub code_symbols: usize,
    pub digit_chars: usize,
    pub keyword_hits: usize,
    pub total_chars: usize,
}

impl ScriptProfile {
    #[inline]
    pub fn latin_ratio(&self) -> f32 {
        let letters = self.latin_chars + self.cyrillic_chars + self.cjk_chars;
        if letters == 0 { 0.0 } else { self.latin_chars as f32 / letters as f32 }
    }

    #[inline]
    pub fn cyrillic_ratio(&self) -> f32 {
        let letters = self.latin_chars + self.cyrillic_chars + self.cjk_chars;
        if letters == 0 { 0.0 } else { self.cyrillic_chars as f32 / letters as f32 }
    }

    #[inline]
    pub fn cjk_ratio(&self) -> f32 {
        let letters = self.latin_chars + self.cyrillic_chars + self.cjk_chars;
        if letters == 0 { 0.0 } else { self.cjk_chars as f32 / letters as f32 }
    }

    #[inline]
    pub fn code_density(&self) -> f32 {
        if self.total_chars == 0 {
            0.0
        } else {
            (self.code_symbols as f32 + (self.keyword_hits as f32) * 3.0)
                / (self.total_chars as f32)
        }
    }
}

/// Configuration for [`LanguageScriptDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScriptDetectorConfig {
    /// Trailing context tokens inspected during runtime detection.
    pub window_tokens: usize,
    /// Minimum script share among letters for a natural script to dominate.
    pub dominant_script_ratio: f32,
    /// Minimum share for a second natural script to trigger [`ScriptKind::Mixed`].
    pub mixed_secondary_ratio: f32,
    /// Minimum code syntax density to classify ASCII/Latin-heavy input as [`ScriptKind::Code`].
    pub code_density_threshold: f32,
    /// Minimum confidence required before swapping away from the currently loaded subset.
    pub swap_confidence_threshold: f32,
}

impl Default for ScriptDetectorConfig {
    fn default() -> Self {
        Self {
            window_tokens: 256,
            dominant_script_ratio: 0.65,
            mixed_secondary_ratio: 0.20,
            code_density_threshold: 0.14,
            swap_confidence_threshold: 0.60,
        }
    }
}

#[inline]
fn is_cyrillic_char(c: char) -> bool {
    let u = c as u32;
    (0x0400..=0x04FF).contains(&u)
        || (0x0500..=0x052F).contains(&u)
        || (0x2DE0..=0x2DFF).contains(&u)
        || (0xA640..=0xA69F).contains(&u)
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0x3040..=0x309F).contains(&u)
        || (0x30A0..=0x30FF).contains(&u)
        || (0xAC00..=0xD7AF).contains(&u)
        || (0x1100..=0x11FF).contains(&u)
        || (0x3000..=0x303F).contains(&u)
        || (0xFF00..=0xFFEF).contains(&u)
}

#[inline]
fn is_code_syntax_char(c: char) -> bool {
    matches!(
        c,
        '{' | '}' | '[' | ']' | '(' | ')' | ';' | '<' | '>' | '=' | '+' | '*' | '/' | '\\'
            | '&' | '|' | '!' | '^' | '%' | '~' | '_' | '`' | '@' | '#' | '$' | ':'
    )
}

#[inline]
fn is_code_keyword(word: &str) -> bool {
    matches!(
        word,
        "fn" | "let" | "mut" | "pub" | "impl" | "struct" | "enum" | "match" | "trait" | "const"
            | "return" | "use" | "mod" | "async" | "await" | "where" | "def" | "class" | "import"
            | "from" | "elif" | "lambda" | "self" | "None" | "True" | "False" | "function"
            | "export" | "interface" | "var" | "switch" | "catch" | "try" | "sizeof"
            | "typedef" | "include" | "nullptr" | "usize" | "u32" | "u64" | "i32" | "f32" | "f64"
            | "Vec" | "Option" | "Result" | "Some" | "Err"
    )
}

/// Fast zero-allocation detector classifying recent prompt/context text or tokens into
/// [`ScriptKind`] (`Latin`, `Code`, `Cyrillic`, `Cjk`, `Mixed`).
#[derive(Debug, Clone, Copy)]
pub struct LanguageScriptDetector {
    pub config: ScriptDetectorConfig,
}

impl Default for LanguageScriptDetector {
    fn default() -> Self {
        Self::new(ScriptDetectorConfig::default())
    }
}

impl LanguageScriptDetector {
    pub const fn new(config: ScriptDetectorConfig) -> Self {
        Self { config }
    }

    /// Classify a UTF-8 text slice without allocating.
    pub fn detect_text(&self, text: &str) -> ScriptProfile {
        let mut latin = 0usize;
        let mut cyrillic = 0usize;
        let mut cjk = 0usize;
        let mut code_sym = 0usize;
        let mut digits = 0usize;
        let mut total = 0usize;
        let mut kw_hits = 0usize;
        let mut snake_or_camel = 0usize;
        let mut backtick_fence = false;

        let mut word_start: Option<usize> = None;
        let mut prev_ascii_lower = false;

        for (byte_idx, ch) in text.char_indices() {
            if !ch.is_whitespace() {
                total += 1;
            }
            if is_cyrillic_char(ch) {
                cyrillic += 1;
                prev_ascii_lower = false;
            } else if is_cjk_char(ch) {
                cjk += 1;
                prev_ascii_lower = false;
            } else if ch.is_ascii_alphabetic() {
                latin += 1;
                if prev_ascii_lower && ch.is_ascii_uppercase() {
                    snake_or_camel += 1;
                }
                prev_ascii_lower = ch.is_ascii_lowercase();
            } else if ch.is_ascii_digit() {
                digits += 1;
                prev_ascii_lower = false;
            } else {
                prev_ascii_lower = false;
                if is_code_syntax_char(ch) {
                    code_sym += 1;
                    if ch == '_' {
                        snake_or_camel += 1;
                    }
                    if ch == '`' {
                        backtick_fence = true;
                    }
                }
            }

            if ch.is_ascii_alphanumeric() {
                if word_start.is_none() {
                    word_start = Some(byte_idx);
                }
            } else if let Some(s) = word_start.take() {
                let w = &text[s..byte_idx];
                if is_code_keyword(w) {
                    kw_hits += 1;
                }
            }
        }
        if let Some(s) = word_start {
            if is_code_keyword(&text[s..]) {
                kw_hits += 1;
            }
        }
        // Subtle camel/snake/fence bonus encoded into code keyword hits cleanly.
        let effective_kw = kw_hits + usize::from(backtick_fence) + (snake_or_camel / 2).min(4);
        self.finalize_profile(latin, cyrillic, cjk, code_sym, digits, effective_kw, total)
    }

    /// Classify the trailing `config.window_tokens` tokens from a raw `id -> bytes` vocab table.
    pub fn detect_from_tokens(&self, token_ids: &[u32], vocab_bytes: &[Vec<u8>]) -> ScriptProfile {
        let start = token_ids.len().saturating_sub(self.config.window_tokens.max(1));
        let mut buf = Vec::with_capacity((token_ids.len() - start) * 4);
        for &tid in &token_ids[start..] {
            if let Some(bytes) = vocab_bytes.get(tid as usize) {
                buf.extend_from_slice(bytes);
            }
        }
        let text = String::from_utf8_lossy(&buf);
        self.detect_text(&text)
    }

    /// Classify the trailing `config.window_tokens` non-special tokens using a [`Ds4Tokenizer`].
    pub fn detect_from_tokenizer(&self, token_ids: &[u32], tok: &Ds4Tokenizer) -> ScriptProfile {
        let start = token_ids.len().saturating_sub(self.config.window_tokens.max(1));
        let vocab_bytes = tok.id_to_bytes();
        let is_special = tok.is_special();
        let mut buf = Vec::with_capacity((token_ids.len() - start) * 4);
        for &tid in &token_ids[start..] {
            let idx = tid as usize;
            if idx < vocab_bytes.len() && !is_special.get(idx).copied().unwrap_or(false) {
                buf.extend_from_slice(&vocab_bytes[idx]);
            }
        }
        let text = String::from_utf8_lossy(&buf);
        self.detect_text(&text)
    }

    /// Hysteresis check: return `true` only when `detected` differs from `current` and passes
    /// [`ScriptDetectorConfig::swap_confidence_threshold`].
    #[inline]
    pub fn should_swap(&self, current: ScriptKind, detected: &ScriptProfile) -> bool {
        detected.script != current
            && detected.total_chars >= 4
            && detected.confidence >= self.config.swap_confidence_threshold
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_profile(
        &self,
        latin_chars: usize,
        cyrillic_chars: usize,
        cjk_chars: usize,
        code_symbols: usize,
        digit_chars: usize,
        keyword_hits: usize,
        total_chars: usize,
    ) -> ScriptProfile {
        let letters = latin_chars + cyrillic_chars + cjk_chars;
        if total_chars == 0 {
            return ScriptProfile {
                script: ScriptKind::Latin,
                confidence: 0.0,
                latin_chars,
                cyrillic_chars,
                cjk_chars,
                code_symbols,
                digit_chars,
                keyword_hits,
                total_chars,
            };
        }

        let code_density =
            (code_symbols as f32 + (keyword_hits as f32) * 3.0) / (total_chars as f32);
        if letters == 0 {
            let script = if code_symbols >= 2 || code_density >= self.config.code_density_threshold
            {
                ScriptKind::Code
            } else {
                ScriptKind::Latin
            };
            let conf = if script == ScriptKind::Code {
                (code_density / self.config.code_density_threshold.max(0.01)).clamp(0.5, 1.0)
            } else {
                0.25
            };
            return ScriptProfile {
                script,
                confidence: conf,
                latin_chars,
                cyrillic_chars,
                cjk_chars,
                code_symbols,
                digit_chars,
                keyword_hits,
                total_chars,
            };
        }

        let l_r = latin_chars as f32 / letters as f32;
        let cy_r = cyrillic_chars as f32 / letters as f32;
        let cj_r = cjk_chars as f32 / letters as f32;

        let mut ratios = [l_r, cy_r, cj_r];
        ratios.sort_by(|a, b| b.total_cmp(a));
        let top1 = ratios[0];
        let top2 = ratios[1];

        let is_mixed_natural = top2 >= self.config.mixed_secondary_ratio;
        let (script, confidence) = if is_mixed_natural {
            // Two natural scripts carry substantial mass (e.g. bilingual RU/EN or CJK/EN).
            // If code syntax is also extremely strong alongside two scripts, still report Mixed
            // so the active draft subset keeps both natural scripts hot!
            let conf = (top2 / self.config.mixed_secondary_ratio.max(0.01) * 0.5 + 0.35)
                .clamp(0.5, 0.99);
            (ScriptKind::Mixed, conf)
        } else if cy_r >= self.config.dominant_script_ratio {
            (ScriptKind::Cyrillic, cy_r.clamp(0.0, 1.0))
        } else if cj_r >= self.config.dominant_script_ratio {
            (ScriptKind::Cjk, cj_r.clamp(0.0, 1.0))
        } else if l_r >= self.config.dominant_script_ratio {
            if code_density >= self.config.code_density_threshold
                && (code_symbols >= 3 || keyword_hits >= 2)
            {
                let conf = (0.55 + (code_density - self.config.code_density_threshold) * 2.0)
                    .clamp(0.60, 0.99);
                (ScriptKind::Code, conf)
            } else {
                (ScriptKind::Latin, l_r.clamp(0.0, 1.0))
            }
        } else if top1 == cy_r {
            (ScriptKind::Cyrillic, cy_r)
        } else if top1 == cj_r {
            (ScriptKind::Cjk, cj_r)
        } else {
            (ScriptKind::Mixed, 0.55)
        };

        ScriptProfile {
            script,
            confidence,
            latin_chars,
            cyrillic_chars,
            cjk_chars,
            code_symbols,
            digit_chars,
            keyword_hits,
            total_chars,
        }
    }
}

/// Strictly bijective `O(1)` projection between a compact active draft vocabulary (`V_draft`)
/// and the full target model vocabulary (`V_target`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocabMap {
    target_vocab_size: usize,
    script: ScriptKind,
    /// `draft_id -> target_id` (length `V_draft`, strictly unique values in `0..V_target`).
    draft_to_target: Vec<u32>,
    /// `target_id -> draft_id` (length `V_target`, `DRAFT_OOV` for excluded tokens).
    target_to_draft: Vec<u32>,
}

impl DraftVocabMap {
    /// Construct a validated bijective `V_draft -> V_target` map.
    /// Rejects empty maps, duplicates, or out-of-range target token IDs.
    pub fn new(
        target_vocab_size: usize,
        draft_to_target: Vec<u32>,
        script: ScriptKind,
    ) -> Result<Self, String> {
        if target_vocab_size == 0 {
            return Err("target_vocab_size must be > 0".to_string());
        }
        if draft_to_target.is_empty() {
            return Err("draft_to_target must be non-empty".to_string());
        }
        if draft_to_target.len() > target_vocab_size {
            return Err(format!(
                "draft_to_target len {} exceeds target_vocab_size {target_vocab_size}",
                draft_to_target.len()
            ));
        }
        let mut target_to_draft = vec![DRAFT_OOV; target_vocab_size];
        for (draft_idx, &tid) in draft_to_target.iter().enumerate() {
            let ti = tid as usize;
            if ti >= target_vocab_size {
                return Err(format!(
                    "target token_id {tid} out of range for target_vocab_size {target_vocab_size}"
                ));
            }
            if target_to_draft[ti] != DRAFT_OOV {
                return Err(format!("duplicate target token_id {tid} in draft_to_target"));
            }
            target_to_draft[ti] = draft_idx as u32;
        }
        Ok(Self {
            target_vocab_size,
            script,
            draft_to_target,
            target_to_draft,
        })
    }

    /// Convert from an existing [`PrunedDraftVocab`] contract.
    pub fn from_pruned_draft_vocab(
        pv: &PrunedDraftVocab,
        script: ScriptKind,
    ) -> Result<Self, String> {
        Self::new(pv.full_vocab_size(), pv.draft_to_full().to_vec(), script)
    }

    /// Convert into an existing [`PrunedDraftVocab`] contract for `dyalith-spec` consumers.
    pub fn to_pruned_draft_vocab(&self) -> Result<PrunedDraftVocab, String> {
        PrunedDraftVocab::from_top_tokens(self.target_vocab_size, &self.draft_to_target)
    }

    #[inline]
    pub fn script(&self) -> ScriptKind {
        self.script
    }

    #[inline]
    pub fn draft_vocab_size(&self) -> usize {
        self.draft_to_target.len()
    }

    #[inline]
    pub fn target_vocab_size(&self) -> usize {
        self.target_vocab_size
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        (self.target_vocab_size as f64) / (self.draft_to_target.len() as f64)
    }

    #[inline]
    pub fn draft_to_target_slice(&self) -> &[u32] {
        &self.draft_to_target
    }

    /// Strict `O(1)` lookup: draft subset ID -> full target token ID.
    #[inline]
    pub fn draft_to_target(&self, draft_id: u32) -> Option<u32> {
        self.draft_to_target.get(draft_id as usize).copied()
    }

    /// Strict `O(1)` lookup: full target token ID -> draft subset ID (`None` if out-of-subset).
    #[inline]
    pub fn target_to_draft(&self, target_id: u32) -> Option<u32> {
        let mapped = self.target_to_draft.get(target_id as usize).copied()?;
        if mapped == DRAFT_OOV {
            None
        } else {
            Some(mapped)
        }
    }

    /// Strict `O(1)` membership test.
    #[inline]
    pub fn contains_target(&self, target_id: u32) -> bool {
        self.target_to_draft(target_id).is_some()
    }

    /// Map a target token ID to draft space, returning [`FallbackReason::OutOfSubsetToken`]
    /// if the token is outside the active subset.
    #[inline]
    pub fn map_target_or_fallback(&self, target_id: u32) -> Result<u32, FallbackReason> {
        self.target_to_draft(target_id)
            .ok_or(FallbackReason::OutOfSubsetToken)
    }

    /// Gather compact draft logits (`len == V_draft`) from full target logits (`len == V_target`).
    pub fn slice_target_logits(
        &self,
        full_logits: &[f32],
        out_draft_logits: &mut [f32],
    ) -> Result<(), String> {
        if full_logits.len() != self.target_vocab_size {
            return Err(format!(
                "expected {} full logits, got {}",
                self.target_vocab_size,
                full_logits.len()
            ));
        }
        if out_draft_logits.len() != self.draft_to_target.len() {
            return Err(format!(
                "expected {} draft logits buffer, got {}",
                self.draft_to_target.len(),
                out_draft_logits.len()
            ));
        }
        for (dst, &tid) in out_draft_logits.iter_mut().zip(self.draft_to_target.iter()) {
            *dst = full_logits[tid as usize];
        }
        Ok(())
    }

    /// Scatter compact draft logits (`len == V_draft`) back into full target logit space
    /// (`len == V_target`), filling excluded tokens with `fill_value` (typically `f32::NEG_INFINITY`).
    pub fn remap_draft_logits_to_target(
        &self,
        draft_logits: &[f32],
        fill_value: f32,
        out_full_logits: &mut [f32],
    ) -> Result<(), String> {
        if draft_logits.len() != self.draft_to_target.len() {
            return Err(format!(
                "expected {} draft logits, got {}",
                self.draft_to_target.len(),
                draft_logits.len()
            ));
        }
        if out_full_logits.len() != self.target_vocab_size {
            return Err(format!(
                "expected {} full logits buffer, got {}",
                self.target_vocab_size,
                out_full_logits.len()
            ));
        }
        out_full_logits.fill(fill_value);
        for (&tid, &val) in self.draft_to_target.iter().zip(draft_logits.iter()) {
            out_full_logits[tid as usize] = val;
        }
        Ok(())
    }

    /// Zero-training `f32` LM-head row slicing `[V_target, hidden_dim] -> [V_draft, hidden_dim]`.
    pub fn slice_lm_head_rows_f32(
        &self,
        full_lm_head: &[f32],
        hidden_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let expected = self
            .target_vocab_size
            .checked_mul(hidden_dim)
            .ok_or_else(|| "LM-head f32 size overflow".to_string())?;
        if full_lm_head.len() != expected {
            return Err(format!(
                "expected {expected} f32 elements ({} x {hidden_dim}), got {}",
                self.target_vocab_size,
                full_lm_head.len()
            ));
        }
        let mut out = Vec::with_capacity(self.draft_to_target.len() * hidden_dim);
        for &tid in &self.draft_to_target {
            let off = (tid as usize) * hidden_dim;
            out.extend_from_slice(&full_lm_head[off..off + hidden_dim]);
        }
        Ok(out)
    }

    /// Zero-training byte-packed LM-head row slicing (`FP16`/`BF16`/`FP8`/`Q8`/`Q4`).
    pub fn slice_lm_head_rows_bytes(
        &self,
        full_rows: &[u8],
        row_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let expected = self
            .target_vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "LM-head byte size overflow".to_string())?;
        if full_rows.len() != expected {
            return Err(format!(
                "expected {expected} bytes ({} x {row_bytes}), got {}",
                self.target_vocab_size,
                full_rows.len()
            ));
        }
        let mut out = Vec::with_capacity(self.draft_to_target.len() * row_bytes);
        for &tid in &self.draft_to_target {
            let off = (tid as usize) * row_bytes;
            out.extend_from_slice(&full_rows[off..off + row_bytes]);
        }
        Ok(out)
    }

    /// Inspect compact `draft_logits` and signal safe fallback to full vocab if logits are empty,
    /// non-finite, weak (below `min_top_logit`), or if any recent context token is OOV.
    pub fn resolve_draft_top1_with_fallback(
        &self,
        draft_logits: &[f32],
        recent_context_target_ids: &[u32],
        min_top_logit: f32,
        require_context_in_subset: bool,
    ) -> DraftProposalResult {
        if draft_logits.is_empty() || draft_logits.len() != self.draft_to_target.len() {
            return DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::EmptyOrNonFinite,
            };
        }
        if require_context_in_subset
            && recent_context_target_ids
                .iter()
                .any(|&tid| !self.contains_target(tid))
        {
            return DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::OutOfSubsetToken,
            };
        }
        let mut best_d = 0usize;
        let mut best_v = draft_logits[0];
        if !best_v.is_finite() {
            return DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::EmptyOrNonFinite,
            };
        }
        for (i, &v) in draft_logits.iter().enumerate().skip(1) {
            if !v.is_finite() {
                return DraftProposalResult::FallbackFullVocab {
                    reason: FallbackReason::EmptyOrNonFinite,
                };
            }
            if v > best_v || (v == best_v && self.draft_to_target[i] < self.draft_to_target[best_d])
            {
                best_v = v;
                best_d = i;
            }
        }
        if best_v < min_top_logit {
            return DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::TopLogitBelowThreshold,
            };
        }
        DraftProposalResult::InSubset {
            target_id: self.draft_to_target[best_d],
            draft_id: best_d as u32,
            logit: best_v,
        }
    }

    /// Compare compact `draft_logits` against `full_logits` and fall back to the winning OOV
    /// target token if any excluded token strictly beats the active subset top-1 logit.
    /// Returns `(target_id, logit, used_full_fallback)`.
    pub fn remap_top1_with_full_fallback(
        &self,
        draft_logits: &[f32],
        full_logits: &[f32],
    ) -> Result<(u32, f32, bool), String> {
        if draft_logits.len() != self.draft_to_target.len() {
            return Err(format!(
                "expected {} draft logits, got {}",
                self.draft_to_target.len(),
                draft_logits.len()
            ));
        }
        if full_logits.len() != self.target_vocab_size {
            return Err(format!(
                "expected {} full logits, got {}",
                self.target_vocab_size,
                full_logits.len()
            ));
        }
        let mut best_target = self.draft_to_target[0];
        let mut best_val = draft_logits[0];
        if !best_val.is_finite() {
            return Err("draft_logits[0] is non-finite".to_string());
        }
        for (i, &v) in draft_logits.iter().enumerate().skip(1) {
            if !v.is_finite() {
                return Err(format!("draft_logits[{i}] is non-finite"));
            }
            let tid = self.draft_to_target[i];
            if v > best_val || (v == best_val && tid < best_target) {
                best_val = v;
                best_target = tid;
            }
        }
        let mut used_fallback = false;
        for (ti, &v) in full_logits.iter().enumerate() {
            if self.target_to_draft[ti] != DRAFT_OOV {
                continue;
            }
            if !v.is_finite() {
                return Err(format!("full_logits[{ti}] is non-finite"));
            }
            if v > best_val {
                best_val = v;
                best_target = ti as u32;
                used_fallback = true;
            }
        }
        Ok((best_target, best_val, used_fallback))
    }
}

/// Precomputed per-token script metadata enabling instant zero-training [`DraftVocabMap`]
/// construction for any target script regime (`Latin`, `Code`, `Cyrillic`, `Cjk`, `Mixed`).
#[derive(Debug, Clone)]
pub struct VocabScriptIndex {
    flags: Vec<u8>,
    /// Optional frequency prior; higher values are prioritized within each script tier.
    /// When absent, lower token IDs (earlier BPE merge rank) rank higher.
    freq_prior: Option<Vec<u64>>,
}

impl VocabScriptIndex {
    /// Build a zero-training script index directly from raw token bytes and special-token flags.
    pub fn from_vocab_bytes(
        vocab_bytes: &[Vec<u8>],
        is_special: &[bool],
        freq_prior: Option<Vec<u64>>,
    ) -> Result<Self, String> {
        if let Some(ref f) = freq_prior {
            if f.len() != vocab_bytes.len() {
                return Err(format!(
                    "freq_prior len {} != vocab len {}",
                    f.len(),
                    vocab_bytes.len()
                ));
            }
        }
        let mut flags = Vec::with_capacity(vocab_bytes.len());
        for (id, bytes) in vocab_bytes.iter().enumerate() {
            let mut f = 0u8;
            if is_special.get(id).copied().unwrap_or(false) {
                f |= TOK_FLAG_SPECIAL;
            }
            if bytes.len() == 1 {
                f |= TOK_FLAG_SINGLE_BYTE;
            }
            let text = String::from_utf8_lossy(bytes);
            for ch in text.chars() {
                if is_cyrillic_char(ch) {
                    f |= TOK_FLAG_CYRILLIC;
                } else if is_cjk_char(ch) {
                    f |= TOK_FLAG_CJK;
                } else if ch.is_ascii_alphabetic() {
                    f |= TOK_FLAG_LATIN;
                } else if ch.is_ascii_digit() {
                    f |= TOK_FLAG_DIGIT;
                } else if is_code_syntax_char(ch) {
                    f |= TOK_FLAG_CODE;
                } else if ch.is_whitespace() || ch.is_ascii_punctuation() {
                    f |= TOK_FLAG_PUNCT_WS;
                }
            }
            flags.push(f);
        }
        Ok(Self { flags, freq_prior })
    }

    /// Build a zero-training script index directly from a loaded [`Ds4Tokenizer`].
    pub fn from_tokenizer(tok: &Ds4Tokenizer, freq_prior: Option<Vec<u64>>) -> Result<Self, String> {
        Self::from_vocab_bytes(tok.id_to_bytes(), tok.is_special(), freq_prior)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.flags.len()
    }

    #[inline]
    pub fn token_flags(&self, token_id: u32) -> u8 {
        self.flags.get(token_id as usize).copied().unwrap_or(0)
    }

    #[inline]
    fn cmp_rank(&self, a: u32, b: u32) -> Ordering {
        if let Some(ref freq) = self.freq_prior {
            freq[b as usize]
                .cmp(&freq[a as usize])
                .then_with(|| a.cmp(&b))
        } else {
            a.cmp(&b)
        }
    }

    /// Dynamically build a compact zero-training [`DraftVocabMap`] targeted to `script`.
    ///
    /// Tier ordering guarantees:
    /// 1. Caller `pinned_ids` (e.g. BOS/EOS/EOT/PAD/chat delimiters).
    /// 2. Special tokens and single-byte fallback tokens (lossless UTF-8 coverage).
    /// 3. Script-matched tokens ordered by `freq_prior` (or BPE merge-rank ID ascending).
    /// 4. Shared punctuation/whitespace/digit tokens and secondary Latin/code glue reserve.
    /// 5. Deterministic backfill up to `target_draft_size.min(vocab_size)`.
    pub fn build_swap_map(
        &self,
        script: ScriptKind,
        target_draft_size: usize,
        pinned_ids: &[u32],
    ) -> Result<DraftVocabMap, String> {
        let v = self.flags.len();
        if v == 0 {
            return Err("VocabScriptIndex is empty".to_string());
        }
        if target_draft_size == 0 {
            return Err("target_draft_size must be > 0".to_string());
        }
        let budget = target_draft_size.min(v);
        let mut selected = vec![false; v];
        let mut chosen = Vec::with_capacity(budget);

        let push_if_room = |tid: u32, selected: &mut [bool], chosen: &mut Vec<u32>| {
            let idx = tid as usize;
            if idx < v && chosen.len() < budget && !selected[idx] {
                selected[idx] = true;
                chosen.push(tid);
            }
        };

        // Tier 1: Pinned control tokens
        for &tid in pinned_ids {
            if (tid as usize) < v {
                push_if_room(tid, &mut selected, &mut chosen);
            }
        }
        // Tier 2: Special + single-byte fallback tokens (ensures UTF-8 representability)
        for id in 0..v {
            if (self.flags[id] & (TOK_FLAG_SPECIAL | TOK_FLAG_SINGLE_BYTE)) != 0 {
                push_if_room(id as u32, &mut selected, &mut chosen);
            }
        }

        // Tier 3: Partition remaining tokens by script affinity and sort each bucket by rank
        let mut primary = Vec::new();
        let mut glue = Vec::new();
        let mut secondary = Vec::new();
        let mut rest = Vec::new();

        for id in 0..v {
            if selected[id] {
                continue;
            }
            let f = self.flags[id];
            let tid = id as u32;
            let has_cyr = (f & TOK_FLAG_CYRILLIC) != 0;
            let has_cjk = (f & TOK_FLAG_CJK) != 0;
            let has_code = (f & TOK_FLAG_CODE) != 0;
            let has_lat = (f & TOK_FLAG_LATIN) != 0;
            let has_glue = (f & (TOK_FLAG_DIGIT | TOK_FLAG_PUNCT_WS)) != 0;

            match script {
                ScriptKind::Cyrillic => {
                    if has_cyr {
                        primary.push(tid);
                    } else if has_glue {
                        glue.push(tid);
                    } else if has_lat || has_code {
                        secondary.push(tid);
                    } else {
                        rest.push(tid);
                    }
                }
                ScriptKind::Code => {
                    if has_code {
                        primary.push(tid);
                    } else if has_glue {
                        glue.push(tid);
                    } else if has_lat {
                        secondary.push(tid);
                    } else {
                        rest.push(tid);
                    }
                }
                ScriptKind::Cjk => {
                    if has_cjk {
                        primary.push(tid);
                    } else if has_glue {
                        glue.push(tid);
                    } else if has_lat || has_code {
                        secondary.push(tid);
                    } else {
                        rest.push(tid);
                    }
                }
                ScriptKind::Latin => {
                    if has_lat && !has_cyr && !has_cjk {
                        primary.push(tid);
                    } else if has_glue {
                        glue.push(tid);
                    } else if has_code {
                        secondary.push(tid);
                    } else {
                        rest.push(tid);
                    }
                }
                ScriptKind::Mixed => {
                    if has_cyr || has_cjk || has_code || has_lat {
                        primary.push(tid);
                    } else if has_glue {
                        glue.push(tid);
                    } else {
                        rest.push(tid);
                    }
                }
            }
        }

        primary.sort_unstable_by(|&a, &b| self.cmp_rank(a, b));
        glue.sort_unstable_by(|&a, &b| self.cmp_rank(a, b));
        secondary.sort_unstable_by(|&a, &b| self.cmp_rank(a, b));
        rest.sort_unstable_by(|&a, &b| self.cmp_rank(a, b));

        if script == ScriptKind::Mixed {
            // Balance Mixed subsets across Cyrillic, CJK, Code, and Latin rather than letting one
            // script crowd out the others solely by total vocab count.
            let mut cyr_b = Vec::new();
            let mut cjk_b = Vec::new();
            let mut code_b = Vec::new();
            let mut lat_b = Vec::new();
            for tid in primary {
                let f = self.flags[tid as usize];
                if (f & TOK_FLAG_CYRILLIC) != 0 {
                    cyr_b.push(tid);
                } else if (f & TOK_FLAG_CJK) != 0 {
                    cjk_b.push(tid);
                } else if (f & TOK_FLAG_CODE) != 0 {
                    code_b.push(tid);
                } else {
                    lat_b.push(tid);
                }
            }
            let max_len = cyr_b.len().max(cjk_b.len()).max(code_b.len()).max(lat_b.len());
            for i in 0..max_len {
                if chosen.len() >= budget {
                    break;
                }
                for bucket in [&cyr_b, &cjk_b, &code_b, &lat_b] {
                    if let Some(&tid) = bucket.get(i) {
                        push_if_room(tid, &mut selected, &mut chosen);
                    }
                }
            }
        } else {
            for tid in primary {
                if chosen.len() >= budget {
                    break;
                }
                push_if_room(tid, &mut selected, &mut chosen);
            }
        }

        // Allocate a compact slice of glue & secondary tokens before generic backfill.
        let glue_cap = (budget.saturating_sub(chosen.len()) / 2).max(glue.len().min(512));
        for tid in glue.iter().copied().take(glue_cap) {
            if chosen.len() >= budget {
                break;
            }
            push_if_room(tid, &mut selected, &mut chosen);
        }
        for tid in secondary {
            if chosen.len() >= budget {
                break;
            }
            push_if_room(tid, &mut selected, &mut chosen);
        }
        for tid in glue {
            if chosen.len() >= budget {
                break;
            }
            push_if_room(tid, &mut selected, &mut chosen);
        }
        for tid in rest {
            if chosen.len() >= budget {
                break;
            }
            push_if_room(tid, &mut selected, &mut chosen);
        }

        DraftVocabMap::new(v, chosen, script)
    }
}

/// Runtime controller managing language-targeted draft vocab swaps and safe OOV fallbacks.
#[derive(Debug, Clone)]
pub struct DraftVocabSwapper {
    detector: LanguageScriptDetector,
    index: VocabScriptIndex,
    target_draft_size: usize,
    pinned_ids: Vec<u32>,
    active_map: Option<DraftVocabMap>,
    active_script: ScriptKind,
    fallback_to_full: bool,
    consecutive_oov: usize,
    oov_fallback_streak: usize,
    swap_count: u64,
    oov_fallback_count: u64,
}

impl DraftVocabSwapper {
    pub fn new(
        detector: LanguageScriptDetector,
        index: VocabScriptIndex,
        target_draft_size: usize,
        pinned_ids: Vec<u32>,
        oov_fallback_streak: usize,
    ) -> Result<Self, String> {
        let initial_script = ScriptKind::Latin;
        let initial_map = index.build_swap_map(initial_script, target_draft_size, &pinned_ids)?;
        Ok(Self {
            detector,
            index,
            target_draft_size,
            pinned_ids,
            active_map: Some(initial_map),
            active_script: initial_script,
            fallback_to_full: false,
            consecutive_oov: 0,
            oov_fallback_streak: oov_fallback_streak.max(1),
            swap_count: 0,
            oov_fallback_count: 0,
        })
    }

    /// Observe recent context tokens and swap the compact draft vocab if script regime shifted.
    /// Returns `Some(new_script)` when a swap occurred.
    pub fn observe_context(
        &mut self,
        token_ids: &[u32],
        vocab_bytes: &[Vec<u8>],
    ) -> Result<Option<ScriptKind>, String> {
        let profile = self.detector.detect_from_tokens(token_ids, vocab_bytes);
        if self.detector.should_swap(self.active_script, &profile) {
            let map =
                self.index
                    .build_swap_map(profile.script, self.target_draft_size, &self.pinned_ids)?;
            self.active_script = profile.script;
            self.active_map = Some(map);
            self.fallback_to_full = false;
            self.consecutive_oov = 0;
            self.swap_count += 1;
            return Ok(Some(profile.script));
        }
        Ok(None)
    }

    /// Observe an emitted target token; if it falls outside the active draft subset for
    /// `oov_fallback_streak` consecutive steps, automatically fall back to the full vocabulary.
    pub fn observe_target_token(&mut self, target_id: u32) -> bool {
        let in_subset = self
            .active_map
            .as_ref()
            .is_some_and(|m| m.contains_target(target_id));
        if in_subset {
            self.consecutive_oov = 0;
            true
        } else {
            self.consecutive_oov += 1;
            if self.consecutive_oov >= self.oov_fallback_streak {
                self.fallback_to_full = true;
                self.oov_fallback_count += 1;
            }
            false
        }
    }

    /// Currently active compact draft map, or `None` when safely fallen back to full vocab.
    #[inline]
    pub fn active_map(&self) -> Option<&DraftVocabMap> {
        if self.fallback_to_full {
            None
        } else {
            self.active_map.as_ref()
        }
    }

    #[inline]
    pub fn active_script(&self) -> ScriptKind {
        self.active_script
    }

    #[inline]
    pub fn is_using_full_fallback(&self) -> bool {
        self.fallback_to_full
    }

    #[inline]
    pub fn swap_count(&self) -> u64 {
        self.swap_count
    }

    #[inline]
    pub fn oov_fallback_count(&self) -> u64 {
        self.oov_fallback_count
    }

    pub fn clear_fallback(&mut self) {
        self.fallback_to_full = false;
        self.consecutive_oov = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_multilingual_vocab(size: usize) -> (Vec<Vec<u8>>, Vec<bool>) {
        let mut vocab = Vec::with_capacity(size);
        let mut special = vec![false; size];
        // First 4 tokens: special
        vocab.push(b"<bos>".to_vec());
        vocab.push(b"<eos>".to_vec());
        vocab.push(b"<pad>".to_vec());
        vocab.push(b"<eot>".to_vec());
        special[0] = true;
        special[1] = true;
        special[2] = true;
        special[3] = true;
        // Next 256: single-byte fallback
        for b in 0u8..=255u8 {
            if vocab.len() >= size {
                break;
            }
            vocab.push(vec![b]);
        }
        // Remaining tokens cycle across Latin, Cyrillic, Code, CJK, and Digit/Punct
        let cyr_words = ["привет", "мир", "данные", "модель", "память", "поток"];
        let lat_words = ["hello", "world", "memory", "stream", "token", "layer"];
        let code_words = ["fn_map(", "->Result<", "impl{", "let_x=", "match::", "usize;"];
        let cjk_words = ["模型", "推理", "缓存", "算法", "矩阵", "量化"];
        let mut i = 0usize;
        while vocab.len() < size {
            let s = match i % 4 {
                0 => format!("{}{}", lat_words[(i / 4) % lat_words.len()], i % 17),
                1 => format!("{}{}", cyr_words[(i / 4) % cyr_words.len()], i % 17),
                2 => format!("{}{}", code_words[(i / 4) % code_words.len()], i % 17),
                _ => format!("{}{}", cjk_words[(i / 4) % cjk_words.len()], i % 17),
            };
            vocab.push(s.into_bytes());
            i += 1;
        }
        (vocab, special)
    }

    #[test]
    fn test_script_detector_latin_cyrillic_code_cjk_mixed() {
        let det = LanguageScriptDetector::default();

        let p_lat = det.detect_text("The quick brown fox jumps over the lazy dog while reading a calm paragraph about history.");
        assert_eq!(p_lat.script, ScriptKind::Latin);
        assert!(p_lat.confidence >= 0.9);

        let p_cyr = det.detect_text("Привет мир, это проверка быстрого переключения словаря для русского текста без дообучения модели.");
        assert_eq!(p_cyr.script, ScriptKind::Cyrillic);
        assert!(p_cyr.cyrillic_ratio() > 0.95);

        let p_code = det.detect_text("pub fn map_logits(src: &[f32], out: &mut [f32]) -> Result<usize, String> { let n = src.len(); return Ok(n); }");
        assert_eq!(p_code.script, ScriptKind::Code);
        assert!(p_code.confidence >= 0.60);

        let p_cjk = det.detect_text("这是一个用于测试中文日文韩文分词和词表动态切换的示例句子。");
        assert_eq!(p_cjk.script, ScriptKind::Cjk);
        assert!(p_cjk.cjk_ratio() > 0.95);

        let p_mix = det.detect_text("Привет world, запускаем inference engine для benchmark тестов на сервере.");
        assert_eq!(p_mix.script, ScriptKind::Mixed);
        assert!(p_mix.cyrillic_ratio() >= 0.2 && p_mix.latin_ratio() >= 0.2);

        assert!(det.should_swap(ScriptKind::Latin, &p_cyr));
        assert!(!det.should_swap(ScriptKind::Cyrillic, &p_cyr));
    }

    #[test]
    fn test_draft_vocab_map_lossless_round_trip_and_o1_lookup() {
        let full_v = 129_280usize;
        let draft_v = DEFAULT_DRAFT_VOCAB_32K;
        let (vocab, special) = synthetic_multilingual_vocab(full_v);
        let idx = VocabScriptIndex::from_vocab_bytes(&vocab, &special, None).unwrap();

        let cyr_map = idx.build_swap_map(ScriptKind::Cyrillic, draft_v, &[0, 1, 2, 3]).unwrap();
        assert_eq!(cyr_map.target_vocab_size(), full_v);
        assert_eq!(cyr_map.draft_vocab_size(), draft_v);
        assert_eq!(cyr_map.script(), ScriptKind::Cyrillic);
        assert!(cyr_map.compression_ratio() > 3.9);

        // 100% lossless bijection check across every draft ID and target ID!
        for d in 0..draft_v as u32 {
            let t = cyr_map.draft_to_target(d).expect("valid draft_id");
            assert_eq!(cyr_map.target_to_draft(t), Some(d));
            assert!(cyr_map.contains_target(t));
        }
        let mut in_subset_count = 0usize;
        for t in 0..full_v as u32 {
            if let Some(d) = cyr_map.target_to_draft(t) {
                assert_eq!(cyr_map.draft_to_target(d), Some(t));
                in_subset_count += 1;
            }
        }
        assert_eq!(in_subset_count, draft_v);

        // Verify pinned special tokens and single-byte tokens are retained!
        for tok in [0u32, 1, 2, 3, 4, 100, 259] {
            assert!(cyr_map.contains_target(tok), "missing pinned/byte token {tok}");
        }

        // Verify Cyrillic subset actually concentrates Cyrillic tokens over CJK/Latin!
        let count_flag = |m: &DraftVocabMap, flag: u8| -> usize {
            m.draft_to_target_slice()
                .iter()
                .filter(|&&tid| (idx.token_flags(tid) & flag) != 0)
                .count()
        };
        let cyr_in_cyr = count_flag(&cyr_map, TOK_FLAG_CYRILLIC);
        let code_map = idx
            .build_swap_map(ScriptKind::Code, DEFAULT_DRAFT_VOCAB_64K, &[0, 1, 2, 3])
            .unwrap();
        let code_in_code = count_flag(&code_map, TOK_FLAG_CODE);
        let lat_map = idx.build_swap_map(ScriptKind::Latin, draft_v, &[0, 1, 2, 3]).unwrap();
        let cyr_in_lat = count_flag(&lat_map, TOK_FLAG_CYRILLIC);
        assert!(
            cyr_in_cyr > cyr_in_lat * 5,
            "Cyrillic subset ({cyr_in_cyr}) must heavily dominate Cyrillic coverage vs Latin subset ({cyr_in_lat})"
        );
        assert!(
            code_in_code >= 30_000,
            "64K Code subset must pack dense code tokens (got {code_in_code})"
        );

        // Interop with dyalith-spec `PrunedDraftVocab`
        let pv = cyr_map.to_pruned_draft_vocab().unwrap();
        let rt = DraftVocabMap::from_pruned_draft_vocab(&pv, ScriptKind::Cyrillic).unwrap();
        assert_eq!(rt, cyr_map);
    }

    #[test]
    fn test_draft_vocab_rejects_duplicates_and_oob() {
        assert!(DraftVocabMap::new(10, vec![1, 1], ScriptKind::Latin).is_err());
        assert!(DraftVocabMap::new(10, vec![10], ScriptKind::Latin).is_err());
        assert!(DraftVocabMap::new(10, vec![], ScriptKind::Latin).is_err());
        assert!(DraftVocabMap::new(0, vec![0], ScriptKind::Latin).is_err());
    }

    #[test]
    fn test_logit_slicing_remapping_lm_head_and_oov_fallback() {
        let map = DraftVocabMap::new(8, vec![2, 5, 0], ScriptKind::Code).unwrap();
        let full_logits = [1.0f32, 9.5, 4.0, -2.0, 0.0, 6.0, 0.5, -1.0];
        let mut draft_logits = [0.0f32; 3];
        map.slice_target_logits(&full_logits, &mut draft_logits).unwrap();
        assert_eq!(draft_logits, [4.0, 6.0, 1.0]);

        let mut remapped = [0.0f32; 8];
        map.remap_draft_logits_to_target(&draft_logits, f32::NEG_INFINITY, &mut remapped)
            .unwrap();
        assert_eq!(remapped[0], 1.0);
        assert_eq!(remapped[2], 4.0);
        assert_eq!(remapped[5], 6.0);
        assert_eq!(remapped[1], f32::NEG_INFINITY);

        // OOV token (id=1, logit=9.5) strictly beats in-subset max (id=5, logit=6.0) -> fallback!
        let (best_id, best_val, used_fb) =
            map.remap_top1_with_full_fallback(&draft_logits, &full_logits).unwrap();
        assert_eq!((best_id, best_val, used_fb), (1, 9.5, true));

        // Context OOV triggers DraftProposalResult::FallbackFullVocab
        assert_eq!(
            map.resolve_draft_top1_with_fallback(&draft_logits, &[2, 7], 0.0, true),
            DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::OutOfSubsetToken
            }
        );
        // Non-finite draft logit triggers safe fallback
        assert_eq!(
            map.resolve_draft_top1_with_fallback(&[f32::NAN, 1.0, 2.0], &[2], 0.0, true),
            DraftProposalResult::FallbackFullVocab {
                reason: FallbackReason::EmptyOrNonFinite
            }
        );
        // Valid in-subset hit
        assert_eq!(
            map.resolve_draft_top1_with_fallback(&draft_logits, &[2, 5], 1.0, true),
            DraftProposalResult::InSubset {
                target_id: 5,
                draft_id: 1,
                logit: 6.0
            }
        );

        // Zero-training f32 LM-head row slicing: [8, 2] -> [3, 2]
        let full_head: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let sliced = map.slice_lm_head_rows_f32(&full_head, 2).unwrap();
        assert_eq!(sliced, vec![4.0, 5.0, 10.0, 11.0, 0.0, 1.0]);
    }

    #[test]
    fn test_swapper_runtime_script_switch_and_safe_oov_fallback() {
        let (vocab, special) = synthetic_multilingual_vocab(2048);
        let idx = VocabScriptIndex::from_vocab_bytes(&vocab, &special, None).unwrap();
        let det = LanguageScriptDetector::default();
        let mut swapper = DraftVocabSwapper::new(det, idx, 512, vec![0, 1, 2, 3], 1).unwrap();
        assert_eq!(swapper.active_script(), ScriptKind::Latin);
        assert!(swapper.active_map().is_some());

        // Feed Cyrillic tokens -> triggers zero-training swap to Cyrillic!
        let cyr_toks: Vec<u32> = (260..2048)
            .filter(|&id| {
                let s = String::from_utf8_lossy(&vocab[id as usize]);
                s.chars().any(is_cyrillic_char)
            })
            .take(32)
            .collect();
        let swapped = swapper.observe_context(&cyr_toks, &vocab).unwrap();
        assert_eq!(swapped, Some(ScriptKind::Cyrillic));
        assert_eq!(swapper.swap_count(), 1);
        assert!(swapper.active_map().unwrap().contains_target(cyr_toks[0]));

        // Find an excluded token and confirm safe fallback to full vocab!
        let active = swapper.active_map().unwrap();
        let oov_tok = (0..2048u32).find(|&id| !active.contains_target(id)).unwrap();
        assert!(!swapper.observe_target_token(oov_tok));
        assert!(swapper.is_using_full_fallback());
        assert!(swapper.active_map().is_none());
        assert_eq!(swapper.oov_fallback_count(), 1);

        swapper.clear_fallback();
        assert!(swapper.active_map().is_some());
    }
}
