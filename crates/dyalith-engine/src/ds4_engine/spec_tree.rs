/// Exact lossless Speculative Tree topology (`m <= 32` nodes verified in ONE `HMMA.884` pass).
/// Encodes per-node RoPE depth `depth[i]` (siblings share RoPE position) AND a compact `u32`
/// ancestor bitmask `ancestor_mask[i]` (bit `j` set iff `j` is an ancestor of `i` or `j == i`)!
#[derive(Debug, Clone)]
pub struct SpecTreeMeta {
    /// Parent node index for each node `0..m` (`parent[0] = -1`, `0 <= parent[i] < i`).
    pub parent: Vec<i16>,
    /// Logical depth offset from `start_pos` (`depth[0] = 0`, `depth[i] = depth[parent[i]] + 1`).
    pub depth: Vec<usize>,
    /// PR #37: Compact `u32` ancestor bitmask (`K <= 32`): bit `j` is `1` iff `j ∈ ancestors(i) ∪ {i}`!
    pub ancestor_mask: Vec<u32>,
    /// For ratio-2 compressed KV (`layers 2, 8, 14`), maps odd-positioned node `mi`
    /// (`(start_pos + depth[mi]) % 2 == 1`) to temporary pair slot offset `0..r2_n_pairs`.
    pub r2_pair_idx: Vec<Option<usize>>,
    /// Total newly formed ratio-2 pairs across all tree nodes (`<= m`).
    pub r2_n_pairs: usize,
}

impl SpecTreeMeta {
    pub fn new(start_pos: usize, parent: Vec<i16>) -> Self {
        let m = parent.len();
        debug_assert!(m >= 1 && m <= 32 && parent[0] == -1);
        let mut depth = vec![0usize; m];
        let mut ancestor_mask = vec![0u32; m];
        let mut r2_pair_idx = vec![None; m];
        let mut r2_n_pairs = 0usize;
        for i in 0..m {
            if i == 0 {
                ancestor_mask[0] = 1u32;
            } else {
                let p = parent[i] as usize;
                debug_assert!(p < i, "SpecTree parent[{i}] = {p} must be topological");
                depth[i] = depth[p] + 1;
                ancestor_mask[i] = ancestor_mask[p] | (1u32 << i);
            }
            if (start_pos + depth[i]) % 2 == 1 {
                r2_pair_idx[i] = Some(r2_n_pairs);
                r2_n_pairs += 1;
            }
        }
        Self { parent, depth, ancestor_mask, r2_pair_idx, r2_n_pairs }
    }

    /// O(1) bitmask test: returns `true` iff `anc ∈ ancestors(node) ∪ {node}` (siblings/cousins -> `false`!).
    #[inline]
    pub fn is_ancestor(&self, anc: usize, node: usize) -> bool {
        anc < 32 && ((self.ancestor_mask[node] >> anc) & 1) != 0
    }

    /// Return ancestor node indices `[0, ..., q]` in ascending root-to-node order.
    pub fn ancestors_of(&self, q: usize) -> Vec<usize> {
        let mut chain = Vec::with_capacity(self.depth[q] + 1);
        let mut cur = q as i32;
        while cur >= 0 {
            chain.push(cur as usize);
            cur = self.parent[cur as usize] as i32;
        }
        chain.reverse();
        chain
    }

    /// Return the exact ascending compressed-KV scratch slot indices (`>= base_cpos`) visible to node `q`
    /// for `ratio ∈ {1, 2}` — strictly excluding all sibling & cousin slots!
    pub fn anc_compressed_slots(&self, base_cpos: usize, ratio: usize, q: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.depth[q] + 1);
        for anc in self.ancestors_of(q) {
            if ratio == 1 {
                out.push(base_cpos + anc);
            } else if let Some(pidx) = self.r2_pair_idx[anc] {
                out.push(base_cpos + pidx);
            }
        }
        out
    }

    /// Exact lossless greedy walk through the verified tree:
    /// returns `(win_nodes, accepted_draft_toks, next_cur_tok)` where `win_nodes` is strictly increasing
    /// starting at `0` (`win_nodes[d] >= d` for every `d` -> overwrite-safe in-place KV compaction!).
    pub fn walk_greedy(&self, node_toks: &[u32], targets: &[u32]) -> (Vec<usize>, Vec<u32>, u32) {
        let m = self.parent.len();
        debug_assert_eq!(node_toks.len(), m);
        debug_assert_eq!(targets.len(), m);
        let mut cur = 0usize;
        let mut win_nodes = Vec::with_capacity(m);
        let mut accepted = Vec::with_capacity(m);
        win_nodes.push(0);
        loop {
            let pred = targets[cur];
            let mut matched = None;
            for c in (cur + 1)..m {
                if self.parent[c] == cur as i16 && node_toks[c] == pred {
                    matched = Some(c);
                    break;
                }
            }
            if let Some(c) = matched {
                win_nodes.push(c);
                accepted.push(pred);
                cur = c;
            } else {
                return (win_nodes, accepted, pred);
            }
        }
    }
}

/// PR #37 exact sibling-free Top-K merge for compressed-KV tree indexing (`new_clen > INDEX_TOPK`):
/// combines committed candidates (`slot < base_cpos`) with ONLY node `node_idx`'s own exact
/// `anc_compressed_slots(base_cpos, ratio, node_idx)` using exact `(score DESC, slot ASC)` selection
/// and ascending logical-position output order (`0 ULP` bit-identical to sequential decode at 1M context!).
pub fn merge_tree_compressed_topk(
    base_cpos: usize,
    ratio: usize,
    tm: &SpecTreeMeta,
    node_idx: usize,
    committed_cands: &[(usize, f32)],
    spec_scores: &[f32],
    topk: usize,
) -> Vec<usize> {
    let anc_slots = tm.anc_compressed_slots(base_cpos, ratio, node_idx);
    let mut all: Vec<(usize, f32)> = Vec::with_capacity(committed_cands.len() + anc_slots.len());
    for &(slot, sc) in committed_cands {
        if slot < base_cpos {
            all.push((slot, sc));
        }
    }
    for &slot in &anc_slots {
        let rel = slot.saturating_sub(base_cpos);
        if let Some(&sc) = spec_scores.get(rel) {
            all.push((slot, sc));
        }
    }
    if all.len() > topk {
        all.select_nth_unstable_by(topk, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(topk);
    }
    let mut top: Vec<usize> = all.into_iter().map(|(s, _)| s).collect();
    top.sort_unstable();
    top
}

/// Bit-exact L1-resident 2-pass 256-bucket histogram top-K selector for BF16 scores (`lim <= u32::MAX`).
/// Produces the EXACT SAME ascending index list as `select_nth_unstable_by` on
/// `((ord << 32) | ((!t) & 0xFFFF_FFFF))` (largest BF16 score first, smallest index `t` on ties),
/// with ZERO branch mispredictions in the `O(lim)` scan!
pub(super) fn select_topk_bf16_hist(
    row: &[u16],
    topk: usize,
    ords: &mut Vec<u16>,
    eq_hi: &mut Vec<(u16, u32)>,
    top: &mut Vec<usize>,
) {
    let lim = row.len();
    top.clear();
    if lim <= topk {
        for t in 0..lim {
            top.push(t);
        }
        return;
    }
    ords.clear();
    if ords.capacity() < lim {
        ords.reserve(lim - ords.len());
    }
    let mut hist_hi = [0u32; 256];
    for &raw_b in row {
        let b = if raw_b == 0x8000 { 0x0000 } else { raw_b };
        let ord: u16 = if (b & 0x8000) != 0 { !b } else { b ^ 0x8000 };
        ords.push(ord);
        hist_hi[(ord >> 8) as usize] += 1;
    }
    let mut above_hi = 0usize;
    let mut thresh_hi = 0u16;
    for h in (0..256usize).rev() {
        let c = hist_hi[h] as usize;
        if above_hi + c >= topk {
            thresh_hi = h as u16;
            break;
        }
        above_hi += c;
    }
    eq_hi.clear();
    let mut hist_lo = [0u32; 256];
    for (t, &ord) in ords.iter().enumerate() {
        let hi = ord >> 8;
        if hi > thresh_hi {
            top.push(t);
        } else if hi == thresh_hi {
            let lo = ord & 0xFF;
            hist_lo[lo as usize] += 1;
            eq_hi.push((lo, t as u32));
        }
    }
    let need = topk - top.len();
    if need > 0 {
        let mut above_lo = 0usize;
        let mut thresh_lo = 0u16;
        for l in (0..256usize).rev() {
            let c = hist_lo[l] as usize;
            if above_lo + c >= need {
                thresh_lo = l as u16;
                break;
            }
            above_lo += c;
        }
        for &(lo, t) in eq_hi.iter() {
            if lo > thresh_lo {
                top.push(t as usize);
            }
        }
        let mut ties_left = topk - top.len();
        if ties_left > 0 {
            for &(lo, t) in eq_hi.iter() {
                if lo == thresh_lo {
                    top.push(t as usize);
                    ties_left -= 1;
                    if ties_left == 0 {
                        break;
                    }
                }
            }
        }
    }
    top.sort_unstable();
}
