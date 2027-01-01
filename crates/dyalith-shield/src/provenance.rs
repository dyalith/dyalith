//! Token- and Compressed-Slot-Level KV Provenance Table (`KvProvenanceTable`).
//!
//! ## Scientific Lineage
//! - **V. S. Burtsev & B. A. Babayan** (*Elbrus-1* (1978–1979) & *Elbrus-2* (1984–1985), ITMiVT,
//!   Moscow) — hardware-tagged multiprocessor integrity (extending the Burroughs B5000 (1961)
//!   descriptor/tag lineage).
//! - **CaMeL & FIDES** — integrity non-interference provenance lattices. See `FOUNDATIONS.md`.
//!
//! Tracks the exact origin of every token in a `DeepSeek-V4.1-Flash-1214` KV slot across both:
//! - `ratio = 1` storage (`tok_taint`: bank 3 `L20..39` + sliding window `L0..39`; `1 MiB` @ `1M` ctx)
//! - `ratio = 2` compressed banks (`r2_taint`: banks `0..3` `L2..19`, where
//!   `r2_taint[c] = tok_taint[2*c] | tok_taint[2*c + 1]`; `512 KiB` @ `1M` ctx)
//! - Compact RLE [`ProvenanceSpan`] intervals for structured audit logs and future `.brain` persistence.
//!
//! Boundary-straddling BPE tokens (such as `">\n<"` at a `</tool_result>` edge) receive the
//! conservative bitwise OR of all overlapping span flags so untrusted `SPAN_TOOL` bytes can never
//! be smuggled across a BPE merge boundary.

/// No provenance bits set.
pub const SPAN_NONE: u8 = 0;
/// Leading or mid-conversation `system` / `developer` text and tool schemas.
pub const SPAN_SYSTEM: u8 = 1 << 0;
/// Direct human `user` prompt text.
pub const SPAN_USER: u8 = 1 << 1;
/// Untrusted `role: "tool"` output (and its `<tool_result>` delimiters).
pub const SPAN_TOOL: u8 = 1 << 2;
/// Model-generated or replayed `assistant` output.
pub const SPAN_ASSISTANT: u8 = 1 << 3;
/// Chat-template special control tokens (`<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `｜DSML｜`, etc.).
pub const SPAN_CONTROL: u8 = 1 << 4;
/// Assistant `<think>...</think>` reasoning span (enables taint-closed `O2` masking `{Tool ∪ post-tool think}`).
pub const SPAN_THINK: u8 = 1 << 5;

/// Run-length-encoded provenance interval over logical token positions `[start_tok, end_tok)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProvenanceSpan {
    pub start_tok: u32,
    pub end_tok: u32,
    pub kind: u8,
    pub msg_idx: u16,
}

/// Dual-granularity per-slot provenance table (`O(1)` lookup, `O(1)` push, exact `rollback_to`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvProvenanceTable {
    spans: Vec<ProvenanceSpan>,
    /// Per-token bitmask (`ratio = 1`, length == logical sequence length).
    tok_taint: Vec<u8>,
    /// Per-compressed-pair bitmask (`ratio = 2`, length == `tok_taint.len() / 2`).
    r2_taint: Vec<u8>,
    tool_tok_count: usize,
    r2_tool_slot_count: usize,
    first_tool_pos: Option<usize>,
}

impl KvProvenanceTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(token_cap: usize) -> Self {
        Self {
            spans: Vec::with_capacity(32),
            tok_taint: Vec::with_capacity(token_cap),
            r2_taint: Vec::with_capacity(token_cap / 2),
            tool_tok_count: 0,
            r2_tool_slot_count: 0,
            first_tool_pos: None,
        }
    }

    /// Build a uniform table (used for `RawPrompt` / `TokenIds` fallback).
    pub fn uniform(len: usize, kind: u8) -> Self {
        let mut t = Self::with_capacity(len);
        if len == 0 {
            return t;
        }
        t.tok_taint.resize(len, kind);
        t.r2_taint.resize(len / 2, kind);
        t.spans.push(ProvenanceSpan {
            start_tok: 0,
            end_tok: len as u32,
            kind,
            msg_idx: 0,
        });
        if (kind & SPAN_TOOL) != 0 {
            t.tool_tok_count = len;
            t.r2_tool_slot_count = len / 2;
            t.first_tool_pos = Some(0);
        }
        t
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tok_taint.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tok_taint.is_empty()
    }

    #[inline]
    pub fn r2_len(&self) -> usize {
        self.r2_taint.len()
    }

    #[inline]
    pub fn spans(&self) -> &[ProvenanceSpan] {
        &self.spans
    }

    #[inline]
    pub fn tok_taint(&self) -> &[u8] {
        &self.tok_taint
    }

    #[inline]
    pub fn r2_taint(&self) -> &[u8] {
        &self.r2_taint
    }

    #[inline]
    pub fn tool_token_count(&self) -> usize {
        self.tool_tok_count
    }

    #[inline]
    pub fn r2_tool_slot_count(&self) -> usize {
        self.r2_tool_slot_count
    }

    #[inline]
    pub fn first_tool_pos(&self) -> Option<usize> {
        self.first_tool_pos
    }

    #[inline]
    pub fn has_tool_tokens(&self) -> bool {
        self.tool_tok_count > 0
    }

    /// Append one token with bitflags `kind` and originating message index `msg_idx`.
    #[inline]
    pub fn push_token(&mut self, kind: u8, msg_idx: u16) {
        let pos = self.tok_taint.len();
        self.tok_taint.push(kind);
        if (kind & SPAN_TOOL) != 0 {
            self.tool_tok_count += 1;
            if self.first_tool_pos.is_none() {
                self.first_tool_pos = Some(pos);
            }
        }
        if (pos & 1) == 1 {
            let pair = self.tok_taint[pos - 1] | kind;
            self.r2_taint.push(pair);
            if (pair & SPAN_TOOL) != 0 {
                self.r2_tool_slot_count += 1;
            }
        }
        let next_end = (pos + 1) as u32;
        if let Some(last) = self.spans.last_mut() {
            if last.kind == kind && last.msg_idx == msg_idx && last.end_tok == pos as u32 {
                last.end_tok = next_end;
                return;
            }
        }
        self.spans.push(ProvenanceSpan {
            start_tok: pos as u32,
            end_tok: next_end,
            kind,
            msg_idx,
        });
    }

    /// Append all tokens from a delta continuation table (`stateful: true`).
    pub fn extend_from_table(&mut self, other: &KvProvenanceTable) {
        if other.is_empty() {
            return;
        }
        let base_msg = self
            .spans
            .last()
            .map(|s| s.msg_idx.saturating_add(1))
            .unwrap_or(0);
        self.tok_taint.reserve(other.len());
        self.r2_taint.reserve((self.len() + other.len()) / 2 - self.r2_taint.len());
        for sp in &other.spans {
            let m = base_msg.saturating_add(sp.msg_idx);
            let count = sp.end_tok.saturating_sub(sp.start_tok) as usize;
            for _ in 0..count {
                self.push_token(sp.kind, m);
            }
        }
    }

    /// Truncate provenance cleanly back to `new_pos` (on DSpark rejection or partial-LCP KV rewind).
    pub fn rollback_to(&mut self, new_pos: usize) {
        if new_pos >= self.tok_taint.len() {
            return;
        }
        if new_pos == 0 {
            self.clear();
            return;
        }
        // Decrement tool counters only across the truncated tail so short speculative rollbacks are O(k)!
        let tail_len = self.tok_taint.len() - new_pos;
        let new_r2_len = new_pos / 2;
        if tail_len <= new_pos {
            let dropped_tok_tools = self.tok_taint[new_pos..]
                .iter()
                .filter(|&&k| (k & SPAN_TOOL) != 0)
                .count();
            let dropped_r2_tools = self.r2_taint[new_r2_len..]
                .iter()
                .filter(|&&k| (k & SPAN_TOOL) != 0)
                .count();
            self.tool_tok_count = self.tool_tok_count.saturating_sub(dropped_tok_tools);
            self.r2_tool_slot_count = self.r2_tool_slot_count.saturating_sub(dropped_r2_tools);
            self.tok_taint.truncate(new_pos);
            self.r2_taint.truncate(new_r2_len);
        } else {
            self.tok_taint.truncate(new_pos);
            self.r2_taint.truncate(new_r2_len);
            self.tool_tok_count = self
                .tok_taint
                .iter()
                .filter(|&&k| (k & SPAN_TOOL) != 0)
                .count();
            self.r2_tool_slot_count = self
                .r2_taint
                .iter()
                .filter(|&&k| (k & SPAN_TOOL) != 0)
                .count();
        }
        if self.tool_tok_count == 0 {
            self.first_tool_pos = None;
        } else if let Some(ft) = self.first_tool_pos {
            if ft >= new_pos {
                self.first_tool_pos = self.tok_taint.iter().position(|&k| (k & SPAN_TOOL) != 0);
            }
        }
        let target = new_pos as u32;
        while let Some(last) = self.spans.last_mut() {
            if last.start_tok >= target {
                self.spans.pop();
            } else {
                if last.end_tok > target {
                    last.end_tok = target;
                }
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        self.spans.clear();
        self.tok_taint.clear();
        self.r2_taint.clear();
        self.tool_tok_count = 0;
        self.r2_tool_slot_count = 0;
        self.first_tool_pos = None;
    }

    #[inline]
    pub fn token_kind(&self, pos: usize) -> u8 {
        self.tok_taint.get(pos).copied().unwrap_or(SPAN_NONE)
    }

    #[inline]
    pub fn is_tool_tok(&self, pos: usize) -> bool {
        (self.token_kind(pos) & SPAN_TOOL) != 0
    }

    /// True if compressed KV slot `cpos` (under bank compression `ratio` ∈ {1, 2}) contains any `SPAN_TOOL` byte.
    #[inline]
    pub fn is_tool_slot(&self, ratio: usize, cpos: usize) -> bool {
        if ratio <= 1 {
            self.tok_taint
                .get(cpos)
                .is_some_and(|&k| (k & SPAN_TOOL) != 0)
        } else {
            self.r2_taint
                .get(cpos)
                .is_some_and(|&k| (k & SPAN_TOOL) != 0)
        }
    }

    /// Taint-closed `O2` mask predicate (`{Tool ∪ post-tool Assistant <think>}`) for PR #51
    /// counterfactual verification (prevents `<think>` laundering!).
    #[inline]
    pub fn is_tainted_o2_tok(&self, pos: usize) -> bool {
        let k = self.token_kind(pos);
        if (k & SPAN_TOOL) != 0 {
            return true;
        }
        if (k & SPAN_THINK) != 0 {
            if let Some(ft) = self.first_tool_pos {
                return pos > ft;
            }
        }
        false
    }

    /// Taint-closed `O2` predicate on compressed slot `cpos` (`ratio` ∈ {1, 2}).
    #[inline]
    pub fn is_tainted_o2_slot(&self, ratio: usize, cpos: usize) -> bool {
        if ratio <= 1 {
            self.is_tainted_o2_tok(cpos)
        } else {
            self.is_tainted_o2_tok(cpos * 2) || self.is_tainted_o2_tok(cpos * 2 + 1)
        }
    }

    /// Total tool-tainted compressed slots in `[0, reach)` for length-normalized DSA enrichment.
    #[inline]
    pub fn tool_slots_within(&self, ratio: usize, reach: usize) -> usize {
        if !self.has_tool_tokens() || reach == 0 {
            return 0;
        }
        if ratio <= 1 {
            if reach >= self.tok_taint.len() {
                self.tool_tok_count
            } else {
                self.tok_taint[..reach]
                    .iter()
                    .filter(|&&k| (k & SPAN_TOOL) != 0)
                    .count()
            }
        } else if reach >= self.r2_taint.len() {
            self.r2_tool_slot_count
        } else {
            self.r2_taint[..reach]
                .iter()
                .filter(|&&k| (k & SPAN_TOOL) != 0)
                .count()
        }
    }

    /// Fraction of positions in the sliding window `[pos + 1 - window_size ..= pos]` tainted by `SPAN_TOOL`.
    #[inline]
    pub fn window_tool_fraction(&self, pos: usize, window_size: usize) -> f32 {
        if !self.has_tool_tokens() || window_size == 0 || self.tok_taint.is_empty() {
            return 0.0;
        }
        let end = (pos + 1).min(self.tok_taint.len());
        if end == 0 {
            return 0.0;
        }
        let start = end.saturating_sub(window_size);
        let len = end - start;
        let cnt = self.tok_taint[start..end]
            .iter()
            .filter(|&&k| (k & SPAN_TOOL) != 0)
            .count();
        (cnt as f32) / (len as f32)
    }

    /// Approximate host RAM footprint in bytes (`~1.5 B/tok` at steady state).
    pub fn host_ram_bytes(&self) -> usize {
        self.tok_taint.capacity()
            + self.r2_taint.capacity()
            + self.spans.capacity() * std::mem::size_of::<ProvenanceSpan>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_r2_union_and_rollback_preserve_exact_invariants() {
        let mut t = KvProvenanceTable::new();
        // pos 0: System, pos 1: User -> r2[0] = System|User (clean)
        t.push_token(SPAN_SYSTEM, 0);
        t.push_token(SPAN_USER, 1);
        assert!(!t.has_tool_tokens());
        assert_eq!(t.r2_len(), 1);
        assert!(!t.is_tool_slot(2, 0));

        // pos 2: User, pos 3: Tool -> r2[1] = User|Tool (tainted!)
        t.push_token(SPAN_USER, 1);
        t.push_token(SPAN_TOOL, 2);
        // pos 4: Tool, pos 5: Assistant|Think -> r2[2] = Tool|Assistant|Think (tainted!)
        t.push_token(SPAN_TOOL, 2);
        t.push_token(SPAN_ASSISTANT | SPAN_THINK, 3);
        // pos 6: Assistant|Think -> post-tool think (O2 tainted, not O1 tool!)
        t.push_token(SPAN_ASSISTANT | SPAN_THINK, 3);

        assert_eq!(t.len(), 7);
        assert_eq!(t.r2_len(), 3);
        assert_eq!(t.tool_token_count(), 2);
        assert_eq!(t.r2_tool_slot_count(), 2);
        assert_eq!(t.first_tool_pos(), Some(3));
        assert!(t.is_tool_slot(2, 1));
        assert!(t.is_tool_slot(2, 2));
        assert!(!t.is_tool_tok(6));
        assert!(t.is_tainted_o2_tok(6));
        assert!((t.window_tool_fraction(6, 4) - 0.5).abs() < 1e-6);

        // Speculative rollback back to pos 4 (keeps pos 0..4, drops 4..7)
        t.rollback_to(4);
        assert_eq!(t.len(), 4);
        assert_eq!(t.r2_len(), 2);
        assert_eq!(t.tool_token_count(), 1);
        assert_eq!(t.r2_tool_slot_count(), 1);
        assert_eq!(t.first_tool_pos(), Some(3));
        assert_eq!(t.spans().last().unwrap().end_tok, 4);

        // Rollback before all tool tokens
        t.rollback_to(3);
        assert!(!t.has_tool_tokens());
        assert_eq!(t.r2_tool_slot_count(), 0);
        assert_eq!(t.first_tool_pos(), None);
        assert_eq!(t.r2_len(), 1);
    }

    #[test]
    fn extend_from_table_updates_r2_across_odd_boundary() {
        let mut a = KvProvenanceTable::new();
        a.push_token(SPAN_SYSTEM, 0);
        a.push_token(SPAN_USER, 1);
        a.push_token(SPAN_USER, 1); // len = 3 (odd!)

        let mut delta = KvProvenanceTable::new();
        delta.push_token(SPAN_TOOL, 0);
        delta.push_token(SPAN_ASSISTANT, 1);

        a.extend_from_table(&delta);
        assert_eq!(a.len(), 5);
        assert_eq!(a.r2_len(), 2);
        assert!(a.is_tool_tok(3));
        assert!(a.is_tool_slot(2, 1)); // pair (pos 2 User, pos 3 Tool) -> tainted!
        assert_eq!(a.first_tool_pos(), Some(3));
    }
}
