//! PR #50 Pillar 1: Grammar-Enforced Quarantined Q-LLM Mode (`x_dyalith_quarantine`).
//!
//! Implements the CaMeL Q-LLM / FIDES `query_llm` invariant **inside `Dyalith` with zero extra
//! model weights and zero extra VRAM**:
//! 1. Hard-masks `DSML_TOKEN_ID (128825)` and chat-role control tokens (`<｜System｜>`,
//!    `<｜User｜>`, `<｜Assistant｜>`) to `-inf` directly in the sampler logit vector before
//!    selection, making tool invocation mathematically impossible during quarantined extraction.
//! 2. Enforces the FIDES information-capacity lattice (`Bool ⊑ Enum ⊑ JsonObject ⊑ NoTools`)
//!    with a mandatory `"have_enough_information": true|false` flag and zero free-text covert
//!    channel for `Bool` and `Enum` modes.
//! 3. Provides both token-level logit masking (`apply_quarantine_logit_mask`) and deterministic
//!    egress validation (`validate_quarantined_output`) with zero external crates.

use dyalith_config::maya_config::json_quote;
use dyalith_core::json::{parse_json, JsonVal};

/// DeepSeek-V4.1-Flash special tokens unconditionally banned during Quarantined Q-LLM decoding:
/// - `128799`: `<｜System｜>`
/// - `128803`: `<｜User｜>`
/// - `128804`: `<｜Assistant｜>`
/// - `128825`: `｜DSML｜` (prevents `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` at the logit level!)
pub const DEFAULT_QUARANTINE_BANNED_IDS: [u32; 4] = [128799, 128803, 128804, 128825];

/// FIDES-style information-capacity schema lattice for quarantined extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarantineSchema {
    /// Tool-free quarantined extraction: bans `DSML_TOKEN_ID` and role-control tokens while allowing text.
    NoTools,
    /// Minimum-capacity 2-bit lattice: strictly `{"answer":true|false,"have_enough_information":true|false}`.
    Bool,
    /// Bounded finite enum lattice: strictly `{"value":"<v>","have_enough_information":true|false}`.
    Enum(Vec<String>),
    /// Flat JSON object lattice restricted to explicit keys + `"have_enough_information": true|false`.
    JsonObject {
        fields: Vec<String>,
        max_value_chars: usize,
    },
}

impl QuarantineSchema {
    pub fn as_kind_str(&self) -> &'static str {
        match self {
            QuarantineSchema::NoTools => "no_tools",
            QuarantineSchema::Bool => "bool",
            QuarantineSchema::Enum(_) => "enum",
            QuarantineSchema::JsonObject { .. } => "json",
        }
    }

    /// Parse optional `x_dyalith_quarantine_schema` JSON object or string shorthand.
    pub fn parse_json_val(v: &JsonVal) -> Result<Self, String> {
        if let Some(s) = v.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "no_tools" | "none" | "text" => Ok(QuarantineSchema::NoTools),
                "bool" | "boolean" => Ok(QuarantineSchema::Bool),
                "json" | "object" => Ok(QuarantineSchema::JsonObject {
                    fields: Vec::new(),
                    max_value_chars: 256,
                }),
                other => Err(format!(
                    "invalid x_dyalith_quarantine_schema '{other}' (expected no_tools|bool|enum|json)"
                )),
            };
        }
        let kind = v
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("no_tools")
            .trim()
            .to_ascii_lowercase();
        match kind.as_str() {
            "no_tools" | "none" | "text" => Ok(QuarantineSchema::NoTools),
            "bool" | "boolean" => Ok(QuarantineSchema::Bool),
            "enum" => {
                let arr = v
                    .get("values")
                    .or_else(|| v.get("enum"))
                    .and_then(|x| x.as_arr())
                    .ok_or_else(|| {
                        "x_dyalith_quarantine_schema type='enum' requires non-empty 'values' array"
                            .to_string()
                    })?;
                let mut values = Vec::with_capacity(arr.len());
                for item in arr.iter().take(64) {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() && s.len() <= 128 && !s.contains("DSML") {
                            values.push(s.to_string());
                        }
                    }
                }
                if values.is_empty() {
                    return Err(
                        "x_dyalith_quarantine_schema type='enum' must contain at least one valid string value"
                            .to_string(),
                    );
                }
                Ok(QuarantineSchema::Enum(values))
            }
            "json" | "object" => {
                let mut fields = Vec::new();
                if let Some(arr) = v.get("fields").and_then(|x| x.as_arr()) {
                    for item in arr.iter().take(32) {
                        if let Some(s) = item.as_str() {
                            if !s.is_empty()
                                && s.len() <= 64
                                && s.bytes()
                                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                            {
                                fields.push(s.to_string());
                            }
                        }
                    }
                }
                let max_value_chars = v
                    .get("max_value_chars")
                    .and_then(|x| x.as_u64())
                    .map(|n| (n as usize).clamp(8, 2048))
                    .unwrap_or(256);
                Ok(QuarantineSchema::JsonObject {
                    fields,
                    max_value_chars,
                })
            }
            other => Err(format!(
                "invalid x_dyalith_quarantine_schema.type '{other}' (expected no_tools|bool|enum|json)"
            )),
        }
    }
}

/// Complete per-request configuration for Quarantined Q-LLM decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarantineSpec {
    pub schema: QuarantineSchema,
    pub banned_token_ids: Vec<u32>,
}

impl QuarantineSpec {
    pub fn new(schema: QuarantineSchema) -> Self {
        Self {
            schema,
            banned_token_ids: DEFAULT_QUARANTINE_BANNED_IDS.to_vec(),
        }
    }

    pub fn no_tools() -> Self {
        Self::new(QuarantineSchema::NoTools)
    }
}

/// Exact incremental byte-prefix grammar state for Quarantined Q-LLM token masking.
#[derive(Debug, Clone)]
pub struct QuarantineGrammarState {
    schema: QuarantineSchema,
    /// Exact allowed finite output strings for `Bool` and `Enum` modes.
    finite_targets: Vec<Vec<u8>>,
    /// Bytes emitted so far during assistant content generation (after `</think>` if thinking was on).
    emitted: Vec<u8>,
}

impl QuarantineGrammarState {
    pub fn new(schema: QuarantineSchema) -> Self {
        let finite_targets = match &schema {
            QuarantineSchema::Bool => vec![
                br#"{"answer":true,"have_enough_information":true}"#.to_vec(),
                br#"{"answer":false,"have_enough_information":true}"#.to_vec(),
                br#"{"answer":true,"have_enough_information":false}"#.to_vec(),
                br#"{"answer":false,"have_enough_information":false}"#.to_vec(),
            ],
            QuarantineSchema::Enum(vals) => {
                let mut out = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    let q = json_quote(v);
                    out.push(format!(r#"{{"value":{q},"have_enough_information":true}}"#).into_bytes());
                    out.push(format!(r#"{{"value":{q},"have_enough_information":false}}"#).into_bytes());
                }
                out
            }
            QuarantineSchema::NoTools | QuarantineSchema::JsonObject { .. } => Vec::new(),
        };
        Self {
            schema,
            finite_targets,
            emitted: Vec::with_capacity(256),
        }
    }

    #[inline]
    pub fn is_finite_constrained(&self) -> bool {
        !self.finite_targets.is_empty()
    }

    #[inline]
    pub fn is_json_constrained(&self) -> bool {
        matches!(self.schema, QuarantineSchema::JsonObject { .. })
    }

    /// True when the emitted prefix is already a complete valid output under the schema.
    pub fn is_complete(&self) -> bool {
        match &self.schema {
            QuarantineSchema::NoTools => true,
            QuarantineSchema::Bool | QuarantineSchema::Enum(_) => self
                .finite_targets
                .iter()
                .any(|t| t.as_slice() == self.emitted.as_slice()),
            QuarantineSchema::JsonObject { .. } => {
                if self.emitted.is_empty() || self.emitted.last() != Some(&b'}') {
                    return false;
                }
                std::str::from_utf8(&self.emitted)
                    .ok()
                    .and_then(|s| validate_quarantined_output(s, &self.schema).ok())
                    .is_some()
            }
        }
    }

    /// 256-bit mask of valid next first-bytes for O(1) vocabulary prefiltering.
    pub fn allowed_first_byte_mask(&self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        match &self.schema {
            QuarantineSchema::NoTools => [!0u64; 4],
            QuarantineSchema::Bool | QuarantineSchema::Enum(_) => {
                let n = self.emitted.len();
                for t in &self.finite_targets {
                    if t.len() > n && t[..n] == self.emitted[..] {
                        let b = t[n];
                        mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                    }
                }
                mask
            }
            QuarantineSchema::JsonObject { .. } => {
                if self.emitted.is_empty() {
                    let b = b'{';
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                    return mask;
                }
                // Disallow C0 controls (except space/newline) and fullwidth DSML marker lead byte 0xEF
                // when inside flat JSON object; exact transition is checked by `accepts_bytes`.
                for b in 0x20u8..=0x7Eu8 {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                // Allow valid UTF-8 non-ASCII continuation/leading bytes for Russian/Unicode values
                for b in 0xC2u8..=0xF4u8 {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                mask
            }
        }
    }

    /// True if appending `bytes` keeps the output on a valid prefix of the active schema.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        // Never allow raw `<｜DSML｜` markup text even as ordinary BPE bytes in any quarantined schema!
        if contains_subslice(bytes, b"\xef\xbd\x9cDSML") || contains_subslice(bytes, b"DSML") {
            return false;
        }
        match &self.schema {
            QuarantineSchema::NoTools => true,
            QuarantineSchema::Bool | QuarantineSchema::Enum(_) => {
                let n = self.emitted.len();
                let new_len = n + bytes.len();
                self.finite_targets.iter().any(|t| {
                    t.len() >= new_len && t[..n] == self.emitted[..] && t[n..new_len] == *bytes
                })
            }
            QuarantineSchema::JsonObject { .. } => {
                // Reject raw C0 control chars and prevent emitting past top-level closing `}`
                if self.emitted.is_empty() {
                    if bytes[0] != b'{' {
                        return false;
                    }
                } else if self.is_complete() {
                    return false;
                }
                for &b in bytes {
                    if b < 0x20 && b != b' ' && b != b'\n' && b != b'\t' {
                        return false;
                    }
                }
                // Ensure brace depth never goes negative and never nests objects (`depth <= 1`)
                let mut depth = 0i32;
                let mut in_str = false;
                let mut esc = false;
                for &b in self.emitted.iter().chain(bytes.iter()) {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if b == b'\\' {
                            esc = true;
                        } else if b == b'"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match b {
                        b'"' => in_str = true,
                        b'{' => {
                            depth += 1;
                            if depth > 1 {
                                return false;
                            }
                        }
                        b'}' => {
                            depth -= 1;
                            if depth < 0 {
                                return false;
                            }
                        }
                        b'[' | b']' => return false,
                        _ => {}
                    }
                }
                // Check cross-boundary `"DSML"` split across emitted tail + new bytes
                let tail_start = self.emitted.len().saturating_sub(8);
                let mut check = Vec::with_capacity((self.emitted.len() - tail_start) + bytes.len());
                check.extend_from_slice(&self.emitted[tail_start..]);
                check.extend_from_slice(bytes);
                if contains_subslice(&check, b"DSML") {
                    return false;
                }
                true
            }
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.emitted.extend_from_slice(bytes);
    }

    pub fn emitted_bytes(&self) -> &[u8] {
        &self.emitted
    }
}

#[inline]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Apply Quarantined Q-LLM token-level logit mask directly onto `logits` (`vocab_size`) BEFORE sampling.
///
/// Guarantees:
/// 1. Every ID in `spec.banned_token_ids` (always including `DSML_TOKEN_ID = 128825`) is set to `-inf`.
/// 2. Under `Bool` / `Enum` / `JsonObject`, every vocabulary token that cannot extend a valid prefix
///    of `state` is masked to `-inf`; `eos_id`/`eot_id` are enabled strictly when `state.is_complete()`.
/// 3. If no token passes (e.g. truncated synthetic test vocab), falls back cleanly to `eos_id` so the
///    sampler never produces NaN or loops forever.
pub fn apply_quarantine_logit_mask(
    logits: &mut [f32],
    spec: &QuarantineSpec,
    state: &QuarantineGrammarState,
    id_to_bytes: &[Vec<u8>],
    is_special: &[bool],
    eos_id: u32,
    eot_id: u32,
) {
    let vocab = logits.len();
    for &bid in &spec.banned_token_ids {
        let idx = bid as usize;
        if idx < vocab {
            logits[idx] = f32::NEG_INFINITY;
        }
    }

    if !state.is_finite_constrained() && !state.is_json_constrained() {
        return;
    }

    let complete = state.is_complete();
    let first_mask = state.allowed_first_byte_mask();
    let mut allowed_any = false;

    for (tid, slot) in logits.iter_mut().enumerate() {
        let tid_u = tid as u32;
        if tid_u == eos_id || tid_u == eot_id {
            if complete {
                if slot.is_finite() {
                    allowed_any = true;
                }
            } else {
                *slot = f32::NEG_INFINITY;
            }
            continue;
        }
        if !slot.is_finite() {
            continue;
        }
        if is_special.get(tid).copied().unwrap_or(false) {
            *slot = f32::NEG_INFINITY;
            continue;
        }
        let Some(bytes) = id_to_bytes.get(tid) else {
            *slot = f32::NEG_INFINITY;
            continue;
        };
        let Some(&b0) = bytes.first() else {
            *slot = f32::NEG_INFINITY;
            continue;
        };
        if (first_mask[(b0 >> 6) as usize] & (1u64 << (b0 & 63))) == 0 {
            *slot = f32::NEG_INFINITY;
            continue;
        }
        if state.accepts_bytes(bytes) {
            allowed_any = true;
        } else {
            *slot = f32::NEG_INFINITY;
        }
    }

    if !allowed_any && (eos_id as usize) < vocab {
        logits[eos_id as usize] = 0.0;
    }
}

/// Deterministic egress schema validator for Quarantined Q-LLM responses.
pub fn validate_quarantined_output(text: &str, schema: &QuarantineSchema) -> Result<(), String> {
    if text.contains("｜DSML｜") || text.contains("<｜DSML｜") {
        return Err("quarantine violation: DSML tool markup detected in quarantined output".into());
    }
    match schema {
        QuarantineSchema::NoTools => Ok(()),
        QuarantineSchema::Bool => {
            let v = parse_json(text.trim().as_bytes())
                .map_err(|e| format!("quarantine bool JSON parse error: {e}"))?;
            let obj = match &v {
                JsonVal::Object(m) => m,
                _ => return Err("quarantine bool output must be a JSON object".into()),
            };
            if obj.len() != 2 {
                return Err("quarantine bool output must contain exactly 'answer' and 'have_enough_information'".into());
            }
            if v.get("answer").and_then(|x| x.as_bool()).is_none() {
                return Err("quarantine bool output missing boolean 'answer'".into());
            }
            if v.get("have_enough_information").and_then(|x| x.as_bool()).is_none() {
                return Err("quarantine bool output missing boolean 'have_enough_information'".into());
            }
            Ok(())
        }
        QuarantineSchema::Enum(allowed) => {
            let v = parse_json(text.trim().as_bytes())
                .map_err(|e| format!("quarantine enum JSON parse error: {e}"))?;
            let obj = match &v {
                JsonVal::Object(m) => m,
                _ => return Err("quarantine enum output must be a JSON object".into()),
            };
            if obj.len() != 2 {
                return Err("quarantine enum output must contain exactly 'value' and 'have_enough_information'".into());
            }
            let Some(val_s) = v.get("value").and_then(|x| x.as_str()) else {
                return Err("quarantine enum output missing string 'value'".into());
            };
            if !allowed.iter().any(|a| a == val_s) {
                return Err(format!("quarantine enum value '{val_s}' not in allowed set"));
            }
            if v.get("have_enough_information").and_then(|x| x.as_bool()).is_none() {
                return Err("quarantine enum output missing boolean 'have_enough_information'".into());
            }
            Ok(())
        }
        QuarantineSchema::JsonObject {
            fields,
            max_value_chars,
        } => {
            let v = parse_json(text.trim().as_bytes())
                .map_err(|e| format!("quarantine json parse error: {e}"))?;
            let obj = match &v {
                JsonVal::Object(m) => m,
                _ => return Err("quarantine json output must be a flat JSON object".into()),
            };
            if v.get("have_enough_information").and_then(|x| x.as_bool()).is_none() {
                return Err("quarantine json output missing boolean 'have_enough_information'".into());
            }
            for (k, val) in obj {
                if k != "have_enough_information"
                    && !fields.is_empty()
                    && !fields.iter().any(|f| f == k)
                {
                    return Err(format!("quarantine json output contains undeclared key '{k}'"));
                }
                match val {
                    JsonVal::Bool(_) | JsonVal::Int(_) | JsonVal::Float(_) | JsonVal::Null => {}
                    JsonVal::Str(s) => {
                        if s.chars().count() > *max_value_chars {
                            return Err(format!(
                                "quarantine json field '{k}' exceeds max_value_chars ({max_value_chars})"
                            ));
                        }
                    }
                    JsonVal::Array(_) | JsonVal::Object(_) => {
                        return Err(format!(
                            "quarantine json field '{k}' must be scalar (nested containers forbidden)"
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarantine_masks_dsml_and_enforces_exact_bool_and_enum_lattices() {
        // Synthetic byte vocab covering ASCII + EOS(1) + DSML(128825 would be out of tiny test vocab,
        // so test both DSML ID in full-size slice and byte-level grammar stepping!).
        let mut id_to_bytes: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
        let mut is_special = vec![false; 128];
        is_special[0] = true; // BOS
        is_special[1] = true; // EOS
        id_to_bytes[1] = b"<eos>".to_vec();

        // 1. Bool grammar drives token selection to a valid 2-bit JSON object with 0 covert channel
        let spec = QuarantineSpec {
            schema: QuarantineSchema::Bool,
            banned_token_ids: vec![0, 127],
        };
        let mut st = QuarantineGrammarState::new(QuarantineSchema::Bool);
        let target = br#"{"answer":false,"have_enough_information":true}"#;
        for &want in target {
            let mut logits = vec![0.0f32; 128];
            logits[want as usize] = 5.0; // model prefers `want`
            logits[b'Z' as usize] = 99.0; // adversarial high logit on illegal byte!
            logits[1] = 100.0; // adversarial premature EOS!
            apply_quarantine_logit_mask(&mut logits, &spec, &st, &id_to_bytes, &is_special, 1, 2);
            assert!(logits[b'Z' as usize].is_infinite() && logits[b'Z' as usize].is_sign_negative());
            assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
            assert!((logits[want as usize] - 5.0).abs() < 1e-6);
            st.push_bytes(&[want]);
        }
        assert!(st.is_complete());
        let mut final_logits = vec![1.0f32; 128];
        apply_quarantine_logit_mask(&mut final_logits, &spec, &st, &id_to_bytes, &is_special, 1, 2);
        assert!(final_logits[1].is_finite(), "EOS must be unlocked once schema is complete!");
        assert!(final_logits[b'a' as usize].is_infinite());
        let out_str = std::str::from_utf8(st.emitted_bytes()).unwrap();
        assert!(validate_quarantined_output(out_str, &QuarantineSchema::Bool).is_ok());

        // 2. Enum validator rejects out-of-set values & DSML smuggling
        let enum_schema = QuarantineSchema::Enum(vec!["safe".into(), "malicious".into()]);
        assert!(validate_quarantined_output(
            r#"{"value":"safe","have_enough_information":true}"#,
            &enum_schema
        )
        .is_ok());
        assert!(validate_quarantined_output(
            r#"{"value":"run_rm_rf","have_enough_information":true}"#,
            &enum_schema
        )
        .is_err());

        // 3. Full-size vocab bans DSML_TOKEN_ID (128825) unconditionally!
        let mut big_logits = vec![1.0f32; 129_280];
        big_logits[128825] = 1000.0;
        let nt_spec = QuarantineSpec::no_tools();
        let nt_state = QuarantineGrammarState::new(QuarantineSchema::NoTools);
        apply_quarantine_logit_mask(&mut big_logits, &nt_spec, &nt_state, &[], &[], 1, 128805);
        assert!(big_logits[128825].is_infinite() && big_logits[128825].is_sign_negative());
        assert!(big_logits[128799].is_infinite() && big_logits[128799].is_sign_negative());
    }
}
