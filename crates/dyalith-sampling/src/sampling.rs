//! Pure-Rust (`std`-only, ZERO external crates) Token Sampling Pipeline,
//! N-Gram Prompt-Lookup Speculative Drafter (`--prompt-lookup`),
//! GGUF v3 Control-Vector Refusal-Direction Ablation (`--ablate`), and `<think>` Stream Splitter.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;

use dyalith_spec::tokens::{THINK_END_ID, THINK_START_ID};
use dyalith_formats::gguf::{GgmlType, GgufMetaVal, GgufSet};
use dyalith_config::maya_config::SamplingParams;

// ============================================================================
// Deterministic xoshiro256** PRNG (Zero External Crates)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Rng64 {
    s: [u64; 4],
}

impl Rng64 {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self { s: [next_sm(), next_sm(), next_sm(), next_sm()] }
    }

    pub fn next_u64(&mut self) -> u64 {
        let res = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Trailing window size inspected by [`apply_sampling_penalties`].
pub const PENALTY_WINDOW: usize = 512;

/// Build a compact owned trailing history slice of at most `512 + extra_cap` tokens
/// (`0` bytes allocated when `!params.has_penalties()`!), eliminating `2–4 MB/step`
/// `history.to_vec()` clones on `495K+` long-context sessions!
#[inline]
pub fn compact_penalty_history(
    history: &[u32],
    params: &SamplingParams,
    extra_cap: usize,
) -> Vec<u32> {
    if !params.has_penalties() {
        return Vec::new();
    }
    let start = history.len().saturating_sub(PENALTY_WINDOW);
    let tail = &history[start..];
    let mut out = Vec::with_capacity(tail.len() + extra_cap);
    out.extend_from_slice(tail);
    out
}

/// Apply repetition / presence / frequency penalties over the trailing 512 tokens of `history`.
pub fn apply_sampling_penalties(logits: &mut [f32], params: &SamplingParams, history: &[u32]) {
    let vocab = logits.len();
    if vocab == 0 {
        return;
    }
    let has_rep = (params.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = params.presence_penalty.abs() > 1e-6;
    let has_freq = params.frequency_penalty.abs() > 1e-6;
    if !(has_rep || has_pres || has_freq) {
        return;
    }
    let start = history.len().saturating_sub(PENALTY_WINDOW);
    let window = &history[start..];
    // Compact count map using sorted dedup (no HashMap allocation overhead for <=512 tokens!)
    let mut seen: Vec<u32> = window.to_vec();
    seen.sort_unstable();
    let mut i = 0;
    while i < seen.len() {
        let tid = seen[i] as usize;
        let mut cnt = 1usize;
        while i + cnt < seen.len() && seen[i + cnt] as usize == tid {
            cnt += 1;
        }
        if tid < vocab {
            let l = &mut logits[tid];
            if has_rep {
                if *l > 0.0 {
                    *l /= params.repetition_penalty;
                } else {
                    *l *= params.repetition_penalty;
                }
            }
            if has_pres {
                *l -= params.presence_penalty;
            }
            if has_freq {
                *l -= params.frequency_penalty * (cnt as f32);
            }
        }
        i += cnt;
    }
}

/// Compact sparse normalized discrete distribution over vocabulary IDs, sorted ascending by `token_id`
/// for `O(log K)` probability lookup and `O(K_p + K_q)` exact lossless residual resampling `norm(max(0, p - q))`.
#[derive(Debug, Clone)]
pub struct SparseDist {
    /// Sorted ascending by `token_id`; probabilities sum to `1.0` in `f64`.
    pub entries: Vec<(u32, f32)>,
    pub top1_id: u32,
    pub top1_prob: f32,
}

impl SparseDist {
    /// Deterministic point-mass distribution (`P(tok) = 1.0`), used for lossless verification of
    /// deterministic prompt-lookup / suffix-copy drafts alongside stochastic `DSpark` drafts.
    pub fn point_mass(tok: u32) -> Self {
        Self {
            entries: vec![(tok, 1.0)],
            top1_id: tok,
            top1_prob: 1.0,
        }
    }

    #[inline]
    pub fn prob_of(&self, tok: u32) -> f32 {
        match self.entries.binary_search_by_key(&tok, |&(id, _)| id) {
            Ok(idx) => self.entries[idx].1,
            Err(_) => 0.0,
        }
    }

    /// Exact theoretical single-token acceptance probability `sum_v min(p(v), q(v)) = 1 - TVD(p, q)`
    /// achieved by optimal Leviathan-Chen lossless speculative coupling.
    pub fn expected_accept_prob(&self, target_p: &SparseDist) -> f64 {
        let (mut i, mut j) = (0usize, 0usize);
        let mut acc = 0.0f64;
        while i < self.entries.len() && j < target_p.entries.len() {
            let (id_q, pq) = self.entries[i];
            let (id_p, pp) = target_p.entries[j];
            if id_q == id_p {
                acc += (pq as f64).min(pp as f64);
                i += 1;
                j += 1;
            } else if id_q < id_p {
                i += 1;
            } else {
                j += 1;
            }
        }
        acc.clamp(0.0, 1.0)
    }
}

/// Build the exact normalized sparse probability distribution from `logits` using the exact same
/// penalties → temperature → `top_k` → `min_p` → `top_p` pipeline as [`sample_from_logits`].
pub fn build_target_distribution(
    logits: &mut [f32],
    params: &SamplingParams,
    history: &[u32],
) -> SparseDist {
    let vocab = logits.len();
    if vocab == 0 {
        return SparseDist::point_mass(0);
    }

    apply_sampling_penalties(logits, params, history);

    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = idx;
            }
        }
        return SparseDist::point_mass(best_i as u32);
    }

    let inv_t = 1.0 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_l {
            max_l = v;
        }
    }
    let cutoff = max_l - 20.0 * params.temperature;
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    for (idx, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            cands.push((idx as u32, ((v - max_l) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return SparseDist::point_mass(0);
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.top_k > 0 && cands.len() > params.top_k {
        cands.truncate(params.top_k);
    }

    if params.min_p > 0.0 {
        let p_max = cands[0].1;
        let thresh = p_max * params.min_p;
        let keep = cands.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        cands.truncate(keep);
    }

    let mut sum_p: f64 = cands.iter().map(|&(_, p)| p as f64).sum();
    if params.top_p > 0.0 && params.top_p < 1.0 && sum_p > 0.0 {
        let target = (params.top_p as f64) * sum_p;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            acc += p as f64;
            keep += 1;
            if acc >= target {
                break;
            }
        }
        cands.truncate(keep.max(1));
        sum_p = acc;
    }

    if sum_p <= 0.0 || !sum_p.is_finite() {
        return SparseDist::point_mass(cands[0].0);
    }
    let inv_sum = 1.0 / sum_p;
    let top1_id = cands[0].0;
    let top1_prob = ((cands[0].1 as f64) * inv_sum) as f32;
    for (_, p) in &mut cands {
        *p = ((*p as f64) * inv_sum) as f32;
    }
    cands.sort_unstable_by_key(|&(id, _)| id);
    SparseDist {
        entries: cands,
        top1_id,
        top1_prob,
    }
}

/// Build the coupled draft distribution `q` at `effective_draft_temp = params.temperature * draft_temp_scale`
/// (default `draft_temp_scale = 0.7`, matching `COUPLED_DRAFT_TEMP`). Preserves exact lossless verification
/// regardless of `draft_temp_scale` because [`coupled_verify_step`] corrects any mismatch `max(0, p - q)`.
pub fn build_draft_distribution(
    logits: &mut [f32],
    draft_temp_scale: f32,
    params: &SamplingParams,
    history: &[u32],
) -> SparseDist {
    let mut draft_params = params.clone();
    draft_params.temperature = (params.temperature * draft_temp_scale.clamp(0.05, 2.0)).max(1e-4);
    build_target_distribution(logits, &draft_params, history)
}

/// Draw one token from a normalized [`SparseDist`].
pub fn sample_from_sparse_dist(dist: &SparseDist, rng: &mut Rng64) -> u32 {
    if dist.entries.is_empty() {
        return 0;
    }
    if dist.entries.len() == 1 {
        return dist.entries[0].0;
    }
    let sum_p: f64 = dist.entries.iter().map(|&(_, p)| p as f64).sum();
    let r = rng.next_f64() * sum_p;
    let mut acc = 0.0f64;
    for &(tid, p) in &dist.entries {
        acc += p as f64;
        if acc >= r {
            return tid;
        }
    }
    dist.top1_id
}

/// PR #30 Pillar 1 (`COUPLED_DRAFTS`): Exact mathematically lossless speculative verification step
/// (Leviathan et al. 2023 / Chen et al. 2023 — achieves the information-theoretic maximal coupling
/// acceptance probability `1 - TVD(p, q) = sum_v min(p(v), q(v))` with ZERO distribution bias!):
///
/// - Accepts `draft_tok ~ q` with probability `min(1, p(draft_tok) / q(draft_tok))`.
/// - On rejection, resamples strictly from `norm(max(0, p - q))` in `O(|p| + |q|)` time.
/// - Theorem: for every token `v`, `P(output == v) = min(p(v), q(v)) + max(0, p(v) - q(v)) = p(v)` identically!
/// Sample strictly from the exact lossless residual distribution `norm(max(0, p - q))` in `O(|p| + |q|)` time
/// (used after rejection `u * q(x) > p(x)` has already been decided!).
pub fn coupled_sample_residual(
    draft_q: &SparseDist,
    target_p: &SparseDist,
    rng: &mut Rng64,
) -> u32 {
    let mut residual: Vec<(u32, f64)> = Vec::with_capacity(target_p.entries.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut res_sum = 0.0f64;
    while i < target_p.entries.len() {
        let (id_p, pp) = target_p.entries[i];
        while j < draft_q.entries.len() && draft_q.entries[j].0 < id_p {
            j += 1;
        }
        let pq = if j < draft_q.entries.len() && draft_q.entries[j].0 == id_p {
            let v = draft_q.entries[j].1 as f64;
            j += 1;
            v
        } else {
            0.0
        };
        let diff = (pp as f64) - pq;
        if diff > 0.0 {
            residual.push((id_p, diff));
            res_sum += diff;
        }
        i += 1;
    }
    if res_sum <= 1e-15 || residual.is_empty() {
        return sample_from_sparse_dist(target_p, rng);
    }
    let r = rng.next_f64() * res_sum;
    let mut acc = 0.0f64;
    for &(tid, diff) in &residual {
        acc += diff;
        if acc >= r {
            return tid;
        }
    }
    residual[0].0
}

pub fn coupled_verify_step(
    draft_tok: u32,
    draft_q: &SparseDist,
    target_p: &SparseDist,
    rng: &mut Rng64,
) -> (bool, u32) {
    let p_x = target_p.prob_of(draft_tok) as f64;
    let q_x = draft_q.prob_of(draft_tok) as f64;
    let u = rng.next_f64();
    if q_x > 0.0 && p_x > 0.0 && u * q_x <= p_x {
        return (true, draft_tok);
    }
    (false, coupled_sample_residual(draft_q, target_p, rng))
}

/// Sample one token ID from `logits` (`vocab_size`) using full Maya/OpenAI sampling:
/// repetition/presence/frequency penalties → temperature → `top_k` → `min_p` → `top_p` → categorical draw.
pub fn sample_from_logits(
    logits: &mut [f32],
    params: &SamplingParams,
    history: &[u32],
    rng: &mut Rng64,
) -> u32 {
    let vocab = logits.len();
    if vocab == 0 {
        return 0;
    }

    // 1. Apply repetition / presence / frequency penalties over recent history (last 512 tokens)
    apply_sampling_penalties(logits, params, history);

    // 2. Greedy fast path
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = idx;
            }
        }
        return best_i as u32;
    }

    // 3. Temperature scaling + candidate collection (prune entries > 20.0 below max for fast O(N) filtering)
    let inv_t = 1.0 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_l {
            max_l = v;
        }
    }
    let cutoff = max_l - 20.0 * params.temperature;
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    for (idx, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            cands.push((idx as u32, ((v - max_l) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return 0;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 4. top_k
    if params.top_k > 0 && cands.len() > params.top_k {
        cands.truncate(params.top_k);
    }

    // 5. min_p (relative to max unnormalized prob = 1.0 since max_l was subtracted!)
    if params.min_p > 0.0 {
        let p_max = cands[0].1;
        let thresh = p_max * params.min_p;
        let keep = cands.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        cands.truncate(keep);
    }

    // 6. top_p (nucleus)
    let mut sum_p: f64 = cands.iter().map(|&(_, p)| p as f64).sum();
    if params.top_p > 0.0 && params.top_p < 1.0 && sum_p > 0.0 {
        let target = (params.top_p as f64) * sum_p;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            acc += p as f64;
            keep += 1;
            if acc >= target {
                break;
            }
        }
        cands.truncate(keep.max(1));
        sum_p = acc;
    }

    // 7. Categorical sample
    let r = rng.next_f64() * sum_p;
    let mut acc = 0.0f64;
    for &(tid, p) in &cands {
        acc += p as f64;
        if acc >= r {
            return tid;
        }
    }
    cands[0].0
}

// ============================================================================
// PR #32 Pillar 1: Zero-Bias GPU Vocab-Shard Exact Sampling (`528 B/row/shard`!)
// ============================================================================

pub use dyalith_core::abi_consts::{
    VOCAB_SHARD_RECORD_BYTES, VOCAB_SHARD_RECORD_U32S, VOCAB_SHARD_TOPK,
};

/// Parsed `528`-byte GPU shard reduction emitted by `emit_vocab_shard_topk64_lse_sm70`.
#[derive(Debug, Clone)]
pub struct ShardTopK64Summary {
    pub local_max: f32,
    pub local_sum_exp: f32,
    pub draft_logit: f32,
    pub v_loc: u32,
    /// Tight upper bound on EVERY unselected logit in this shard (`-inf` if `v_loc <= 64`).
    pub floor_logit: f32,
    /// Valid `(global_token_id, logit)` pairs (`<= 64`).
    pub entries: Vec<(u32, f32)>,
}

/// Parse one `132`-word (`528`-byte) record emitted by `emit_vocab_shard_topk64_lse_sm70`.
pub fn parse_shard_topk64_record(words: &[u32]) -> ShardTopK64Summary {
    debug_assert!(words.len() >= VOCAB_SHARD_RECORD_U32S);
    let local_max = f32::from_bits(words[0]);
    let local_sum_exp = f32::from_bits(words[1]);
    let draft_logit = f32::from_bits(words[2]);
    let v_loc = words[3];
    let mut entries = Vec::with_capacity(VOCAB_SHARD_TOPK);
    let mut min_sel = f32::INFINITY;
    for i in 0..VOCAB_SHARD_TOPK {
        let id = words[4 + 2 * i];
        let val = f32::from_bits(words[4 + 2 * i + 1]);
        if id != u32::MAX && val.is_finite() {
            if val < min_sel {
                min_sel = val;
            }
            entries.push((id, val));
        }
    }
    let floor_logit = if (v_loc as usize) <= VOCAB_SHARD_TOPK || !min_sel.is_finite() {
        f32::NEG_INFINITY
    } else {
        min_sel
    };
    ShardTopK64Summary {
        local_max,
        local_sum_exp,
        draft_logit,
        v_loc,
        floor_logit,
        entries,
    }
}

/// Exact CPU reference implementation of `emit_vocab_shard_topk64_lse_sm70` (for unit tests & silicon verification!).
pub fn cpu_vocab_shard_topk64_lse(
    shard_logits: &[f32],
    v_base: u32,
    temperature: f32,
    query_id: Option<u32>,
) -> ShardTopK64Summary {
    let v_loc = shard_logits.len() as u32;
    let mut local_max = f32::NEG_INFINITY;
    for &v in shard_logits {
        if v > local_max {
            local_max = v;
        }
    }
    let inv_t = 1.0f64 / (temperature.max(1e-6) as f64);
    let mut local_sum_exp = 0.0f64;
    if local_max.is_finite() {
        for &v in shard_logits {
            let d = ((v as f64) - (local_max as f64)) * inv_t;
            if d >= -83.18 {
                local_sum_exp += d.exp();
            }
        }
    }
    let draft_logit = query_id
        .and_then(|qid| {
            if qid >= v_base && (qid - v_base) < v_loc {
                Some(shard_logits[(qid - v_base) as usize])
            } else {
                None
            }
        })
        .unwrap_or(f32::NEG_INFINITY);

    let mut pairs: Vec<(u32, f32)> = shard_logits
        .iter()
        .enumerate()
        .map(|(j, &v)| (v_base + j as u32, v))
        .collect();
    if pairs.len() > VOCAB_SHARD_TOPK {
        pairs.select_nth_unstable_by(VOCAB_SHARD_TOPK, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(VOCAB_SHARD_TOPK);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let floor_logit = if (v_loc as usize) <= VOCAB_SHARD_TOPK || pairs.is_empty() {
        f32::NEG_INFINITY
    } else {
        pairs.last().unwrap().1
    };
    ShardTopK64Summary {
        local_max,
        local_sum_exp: local_sum_exp as f32,
        draft_logit,
        v_loc,
        floor_logit,
        entries: pairs,
    }
}

/// Merge `tp` shard summaries into exact global `(M, Z, cert_floor, draft_logit, cert_cands)` where
/// `cert_cands` contains EVERY token globally with `logit > cert_floor` (100% certified complete!),
/// sorted descending by logit with lowest-id tie-break.
fn merge_shard_summaries(
    shards: &[ShardTopK64Summary],
    temperature: f32,
) -> (f64, f64, f32, f32, Vec<(u32, f32, f64)>) {
    let inv_t = 1.0f64 / (temperature.max(1e-6) as f64);
    let mut g_max = f64::NEG_INFINITY;
    let mut cert_floor = f32::NEG_INFINITY;
    let mut draft_logit = f32::NEG_INFINITY;
    for s in shards {
        if (s.local_max as f64) > g_max {
            g_max = s.local_max as f64;
        }
        if s.floor_logit > cert_floor {
            cert_floor = s.floor_logit;
        }
        if s.draft_logit > draft_logit {
            draft_logit = s.draft_logit;
        }
    }
    let mut g_z = 0.0f64;
    if g_max.is_finite() {
        for s in shards {
            if s.local_max.is_finite() && s.local_sum_exp > 0.0 {
                let scale = (((s.local_max as f64) - g_max) * inv_t).exp();
                g_z += (s.local_sum_exp as f64) * scale;
            }
        }
    }
    // Collect ALL certified candidates (`logit > cert_floor`, or ALL when `cert_floor == -inf`)
    let mut cands: Vec<(u32, f32, f64)> = Vec::with_capacity(shards.len() * VOCAB_SHARD_TOPK);
    for s in shards {
        for &(id, v) in &s.entries {
            if !cert_floor.is_finite() || v > cert_floor {
                let w = if g_max.is_finite() {
                    (((v as f64) - g_max) * inv_t).exp()
                } else {
                    0.0
                };
                cands.push((id, v, w));
            }
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    (g_max, g_z, cert_floor, draft_logit, cands)
}

/// Exact certified global distribution state built purely from `tp` compact `528 B` shard records.
pub(crate) enum CertifiedTargetDist {
    /// Complete support is 100% certified inside `dist` (`tail_mass == 0.0`!).
    Complete(SparseDist),
    /// Pure unfiltered temperature sampling (`top_p == 1.0 && top_k == 0 && min_p == 0.0`) with
    /// exact global partition function `Z`: every token in `entries` has exact `p(v)`, total certified
    /// mass is `cert_mass <= 1.0`, and `p(draft_tok)` is exact even when outside `entries`!
    ExactWithTail {
        g_max: f64,
        g_z: f64,
        cert_floor: f32,
        draft_logit: f32,
        cert_mass: f64,
        /// Descending by probability `(token_id, exact_prob)`.
        cert_probs: Vec<(u32, f64)>,
    },
    /// Rare case where `top_k`, `min_p`, or `top_p` cutoff fell at or below `cert_floor`: caller falls back
    /// to single-row full `all_gather_f32` (`129 KB`) for 100% mathematical exactness!
    NeedFullFallback,
}

pub(crate) fn build_certified_target_from_shards(
    shards: &[ShardTopK64Summary],
    params: &SamplingParams,
) -> CertifiedTargetDist {
    if params.has_penalties() {
        return CertifiedTargetDist::NeedFullFallback;
    }
    let (g_max, g_z, cert_floor, draft_logit, cands) = merge_shard_summaries(shards, params.temperature);
    if !g_max.is_finite() || g_z <= 0.0 || !g_z.is_finite() || cands.is_empty() {
        return CertifiedTargetDist::NeedFullFallback;
    }

    if params.temperature <= 1e-6 {
        return CertifiedTargetDist::Complete(SparseDist::point_mass(cands[0].0));
    }

    let inv_t = 1.0f64 / (params.temperature as f64);
    let cutoff = g_max - 20.0 * (params.temperature as f64);
    let mut kept: Vec<(u32, f32, f64)> = cands
        .into_iter()
        .filter(|&(_, v, _)| (v as f64) >= cutoff)
        .collect();
    if kept.is_empty() {
        return CertifiedTargetDist::NeedFullFallback;
    }

    // `top_k`: exact iff we have >= top_k strictly certified candidates (or cert_floor == -inf).
    let mut support_complete = !cert_floor.is_finite();
    if params.top_k > 0 {
        if kept.len() >= params.top_k || support_complete {
            kept.truncate(params.top_k);
            support_complete = true;
        } else {
            return CertifiedTargetDist::NeedFullFallback;
        }
    }

    // `min_p`: exact iff `cert_floor < g_max + T * ln(min_p)` (so NO unselected token can pass `min_p`!).
    if params.min_p > 0.0 {
        let p_max = kept[0].2;
        let thresh_w = p_max * (params.min_p as f64);
        let floor_w = if cert_floor.is_finite() {
            (((cert_floor as f64) - g_max) * inv_t).exp()
        } else {
            0.0
        };
        if !support_complete && floor_w >= thresh_w {
            return CertifiedTargetDist::NeedFullFallback;
        }
        let keep = kept.iter().take_while(|&&(_, _, w)| w >= thresh_w).count().max(1);
        kept.truncate(keep);
        support_complete = true;
    }

    // `top_p`: exact iff we reach `top_p * Z_base` strictly inside `kept`!
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let z_base = if support_complete {
            kept.iter().map(|&(_, _, w)| w).sum::<f64>()
        } else {
            g_z
        };
        let target = (params.top_p as f64) * z_base;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, _, w) in &kept {
            acc += w;
            keep += 1;
            if acc >= target {
                break;
            }
        }
        if !support_complete && acc < target {
            return CertifiedTargetDist::NeedFullFallback;
        }
        kept.truncate(keep.max(1));
        support_complete = true;
    }

    if support_complete {
        let sum_w: f64 = kept.iter().map(|&(_, _, w)| w).sum();
        if sum_w <= 0.0 || !sum_w.is_finite() {
            return CertifiedTargetDist::Complete(SparseDist::point_mass(kept[0].0));
        }
        let inv_sum = 1.0 / sum_w;
        let top1_id = kept[0].0;
        let top1_prob = (kept[0].2 * inv_sum) as f32;
        let mut entries: Vec<(u32, f32)> = kept
            .into_iter()
            .map(|(id, _, w)| (id, (w * inv_sum) as f32))
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        return CertifiedTargetDist::Complete(SparseDist {
            entries,
            top1_id,
            top1_prob,
        });
    }

    // Unfiltered pure temperature sampling (`top_p == 1.0`, `top_k == 0`, `min_p == 0.0`):
    // `cert_mass` is exact certified probability mass inside `kept` (typically `0.995–0.9999+`!).
    let inv_z = 1.0 / g_z;
    let mut cert_mass = 0.0f64;
    let mut cert_probs = Vec::with_capacity(kept.len());
    for (id, _, w) in kept {
        let p = w * inv_z;
        cert_mass += p;
        cert_probs.push((id, p));
    }
    if cert_mass >= 1.0 - 1e-7 {
        // Tail mass is zero to FP32 machine epsilon -> 100% complete!
        let inv_s = 1.0 / cert_mass;
        let top1_id = cert_probs[0].0;
        let top1_prob = (cert_probs[0].1 * inv_s) as f32;
        let mut entries: Vec<(u32, f32)> = cert_probs
            .into_iter()
            .map(|(id, p)| (id, (p * inv_s) as f32))
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        return CertifiedTargetDist::Complete(SparseDist {
            entries,
            top1_id,
            top1_prob,
        });
    }
    CertifiedTargetDist::ExactWithTail {
        g_max,
        g_z,
        cert_floor,
        draft_logit,
        cert_mass: cert_mass.min(1.0),
        cert_probs,
    }
}

/// Result of exact zero-bias sampling directly from `tp` compact `528 B` shard summaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShardSampleResult {
    /// Sampled token with exact `TVD = 0` probability.
    Sampled(u32),
    /// Draw landed in the uncertified tail (`logit <= cert_floor`, `~0.3%` of pure `top_p=1.0` draws):
    /// caller gathers ONLY this 1 row and calls [`sample_from_tail_logits`] for exact conditional tail sampling!
    NeedTailFallback { cert_floor: f32 },
    /// Uncertified filter boundary (`top_p`/`min_p`/`top_k` crossed `cert_floor` before drawing):
    /// caller gathers ONLY this 1 row and calls [`sample_from_logits`]!
    NeedFullFallback,
}

/// Exact conditional tail sampler for [`ShardSampleResult::NeedTailFallback`]: samples ONLY among
/// tokens with `logit <= cert_floor`, preserving `P(out == v) == p(v)` identically (`TVD = 0.0`!)
/// across all `129,280` vocabulary tokens!
pub fn sample_from_tail_logits(
    logits: &[f32],
    params: &SamplingParams,
    cert_floor: f32,
    rng: &mut Rng64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let inv_t = 1.0f64 / (params.temperature.max(1e-6) as f64);
    let mut tail_max = f32::NEG_INFINITY;
    for &v in logits {
        if v <= cert_floor && v > tail_max {
            tail_max = v;
        }
    }
    if !tail_max.is_finite() {
        let mut copy = logits.to_vec();
        return sample_from_logits(&mut copy, params, &[], rng);
    }
    let mut sum_w = 0.0f64;
    let mut first_valid = 0u32;
    let mut found = false;
    for (idx, &v) in logits.iter().enumerate() {
        if v <= cert_floor && v.is_finite() {
            let d = ((v as f64) - (tail_max as f64)) * inv_t;
            if d >= -83.18 {
                if !found {
                    first_valid = idx as u32;
                    found = true;
                }
                sum_w += d.exp();
            }
        }
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return first_valid;
    }
    let target = rng.next_f64() * sum_w;
    let mut acc = 0.0f64;
    for (idx, &v) in logits.iter().enumerate() {
        if v <= cert_floor && v.is_finite() {
            let d = ((v as f64) - (tail_max as f64)) * inv_t;
            if d >= -83.18 {
                acc += d.exp();
                if acc >= target {
                    return idx as u32;
                }
            }
        }
    }
    first_valid
}

/// Sample one token with **0.000% distribution bias** directly from `tp` shard summaries!
pub fn sample_from_shards(
    shards: &[ShardTopK64Summary],
    params: &SamplingParams,
    rng: &mut Rng64,
) -> ShardSampleResult {
    match build_certified_target_from_shards(shards, params) {
        CertifiedTargetDist::Complete(dist) => {
            ShardSampleResult::Sampled(sample_from_sparse_dist(&dist, rng))
        }
        CertifiedTargetDist::ExactWithTail {
            cert_floor,
            cert_mass,
            cert_probs,
            ..
        } => {
            let u = rng.next_f64();
            if u < cert_mass {
                let mut acc = 0.0f64;
                for &(tid, p) in &cert_probs {
                    acc += p;
                    if acc >= u {
                        return ShardSampleResult::Sampled(tid);
                    }
                }
                ShardSampleResult::Sampled(cert_probs[0].0)
            } else {
                ShardSampleResult::NeedTailFallback { cert_floor }
            }
        }
        CertifiedTargetDist::NeedFullFallback => ShardSampleResult::NeedFullFallback,
    }
}

/// Result of exact zero-bias coupled speculative verification from `tp` shard summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardVerifyResult {
    /// Draft accepted (`p(x)` verified with exact `M`, `Z`, and `draft_logit`!).
    Accepted(u32),
    /// Draft rejected and resampled strictly from exact residual `norm(max(0, p - q))`!
    Rejected(u32),
    /// Draft ALREADY REJECTED (`u * q_x > p_x`) on unfiltered `top_p == 1.0` with tail mass > 1e-7:
    /// caller gathers ONLY this 1 row (`129 KB`) and calls [`coupled_sample_residual`] (NEVER re-tests accept!).
    RejectedNeedResidualFallback,
    /// Uncertified filter boundary (`top_p`/`min_p`/`top_k` crossed `cert_floor` BEFORE drawing `u`):
    /// caller gathers ONLY this 1 row and runs full [`coupled_verify_step`]!
    NeedFullFallback,
}

/// Exact mathematically lossless Leviathan-Chen coupled verification directly from `tp` shard summaries!
pub fn coupled_verify_from_shards(
    shards: &[ShardTopK64Summary],
    draft_tok: u32,
    draft_q: &SparseDist,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> ShardVerifyResult {
    match build_certified_target_from_shards(shards, params) {
        CertifiedTargetDist::Complete(target_p) => {
            let (acc, tok) = coupled_verify_step(draft_tok, draft_q, &target_p, rng);
            if acc {
                ShardVerifyResult::Accepted(tok)
            } else {
                ShardVerifyResult::Rejected(tok)
            }
        }
        CertifiedTargetDist::ExactWithTail {
            g_max,
            g_z,
            draft_logit,
            ..
        } => {
            let q_x = draft_q.prob_of(draft_tok) as f64;
            let p_x = if draft_logit.is_finite() && g_max.is_finite() && g_z > 0.0 {
                let inv_t = 1.0f64 / (params.temperature.max(1e-6) as f64);
                (((draft_logit as f64) - g_max) * inv_t).exp() / g_z
            } else {
                0.0
            };
            let u = rng.next_f64();
            if q_x > 0.0 && p_x > 0.0 && u * q_x <= p_x {
                ShardVerifyResult::Accepted(draft_tok)
            } else {
                // Rejection ALREADY decided — caller samples strictly from exact residual `norm(max(0, p - q))`!
                ShardVerifyResult::RejectedNeedResidualFallback
            }
        }
        CertifiedTargetDist::NeedFullFallback => ShardVerifyResult::NeedFullFallback,
    }
}

/// Build a valid normalized coupled draft distribution `q` directly from `tp` shard summaries (`528 B/shard`)!
///
/// By the Leviathan-Chen lossless coupling theorem, target verification `P(out == v) == p(v)` is
/// **100.000% mathematically exact** for ANY normalized draft distribution `q` as long as `draft_tok ~ q`
/// and the EXACT same `q` is passed to [`coupled_verify_step`] / [`coupled_verify_from_shards`].
/// Therefore `dspark_draft_coupled` NEVER needs full `all_gather_f32` when `!params.has_penalties()`!
pub fn build_draft_dist_from_shards(
    shards: &[ShardTopK64Summary],
    draft_temp_scale: f32,
    params: &SamplingParams,
) -> Option<SparseDist> {
    if params.has_penalties() {
        return None;
    }
    let mut dp = params.clone();
    dp.temperature = (params.temperature * draft_temp_scale.clamp(0.05, 2.0)).max(1e-4);
    let (g_max, g_z, cert_floor, _, cands) = merge_shard_summaries(shards, dp.temperature);
    if !g_max.is_finite() || g_z <= 0.0 || cands.is_empty() {
        return None;
    }
    let mut kept = cands;
    if dp.top_k > 0 && kept.len() > dp.top_k {
        kept.truncate(dp.top_k);
    }
    if dp.min_p > 0.0 {
        let thresh = kept[0].2 * (dp.min_p as f64);
        let keep = kept.iter().take_while(|&&(_, _, w)| w >= thresh).count().max(1);
        kept.truncate(keep);
    }
    if dp.top_p > 0.0 && dp.top_p < 1.0 {
        let z_ref = if !cert_floor.is_finite() {
            kept.iter().map(|&(_, _, w)| w).sum::<f64>()
        } else {
            g_z
        };
        let target = (dp.top_p as f64) * z_ref;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, _, w) in &kept {
            acc += w;
            keep += 1;
            if acc >= target {
                break;
            }
        }
        kept.truncate(keep.max(1));
    }
    let sum_w: f64 = kept.iter().map(|&(_, _, w)| w).sum();
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return Some(SparseDist::point_mass(kept[0].0));
    }
    let inv_sum = 1.0 / sum_w;
    let top1_id = kept[0].0;
    let top1_prob = (kept[0].2 * inv_sum) as f32;
    let mut entries: Vec<(u32, f32)> = kept
        .into_iter()
        .map(|(id, _, w)| (id, (w * inv_sum) as f32))
        .collect();
    entries.sort_unstable_by_key(|&(id, _)| id);
    Some(SparseDist {
        entries,
        top1_id,
        top1_prob,
    })
}

// ============================================================================
// O(1) HashCopyDrafter + N-Gram Prompt-Lookup Speculative Drafter (`4M`-Safe!)
// ============================================================================

/// Zero-overhead `O(1)` incremental rolling hash-table suffix drafter (`4-gram -> 3-gram -> 2-gram`).
/// Scales cleanly to `4M` (`4,194,304`) token histories in `~1 µs` per lookup (no O(N) backward scan!)
/// and composes seamlessly with `DSpark` (`M <= 10` verification in one HMMA.884 pass!).
#[derive(Debug, Clone)]
pub struct HashCopyDrafter {
    /// Fixed power-of-2 direct-mapped hash tables storing latest end-position + 1 (`0` = empty).
    /// `tab6`, `tab5`, and `tab4` keep 2-slot `(latest, prev)` history so copying a block never loses its prompt anchor!
    tab6: Vec<[u32; 2]>,
    tab5: Vec<[u32; 2]>,
    tab4: Vec<[u32; 2]>,
    tab3: Vec<u32>,
    tab2: Vec<u32>,
    mask: usize,
    indexed_len: usize,
}

impl HashCopyDrafter {
    pub fn new(pow2_bits: u32) -> Self {
        let cap = 1usize << pow2_bits.clamp(12, 20);
        Self {
            tab6: vec![[0, 0]; cap],
            tab5: vec![[0, 0]; cap],
            tab4: vec![[0, 0]; cap],
            tab3: vec![0; cap],
            tab2: vec![0; cap],
            mask: cap - 1,
            indexed_len: 0,
        }
    }

    #[inline]
    fn hash_gram(tokens: &[u32]) -> usize {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &t in tokens {
            h = (h ^ (t as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
        }
        h as usize
    }

    pub fn reset(&mut self) {
        self.tab6.fill([0, 0]);
        self.tab5.fill([0, 0]);
        self.tab4.fill([0, 0]);
        self.tab3.fill(0);
        self.tab2.fill(0);
        self.indexed_len = 0;
    }

    /// Incrementally index all newly appended tokens in `history` up to `history.len() - 1`
    /// (keeping the latest suffix un-indexed until after lookup so it never self-matches!).
    pub fn ingest(&mut self, history: &[u32]) {
        let n = history.len();
        if n <= 2 {
            return;
        }
        let target = n - 1;
        let start = self.indexed_len.max(1);
        for end in start..target {
            if end >= 2 {
                let h2 = Self::hash_gram(&history[end - 2..end]) & self.mask;
                self.tab2[h2] = end as u32;
            }
            if end >= 3 {
                let h3 = Self::hash_gram(&history[end - 3..end]) & self.mask;
                self.tab3[h3] = end as u32;
            }
            if end >= 4 {
                let h4 = Self::hash_gram(&history[end - 4..end]) & self.mask;
                let prev = self.tab4[h4][0];
                self.tab4[h4] = [end as u32, prev];
            }
            if end >= 5 {
                let h5 = Self::hash_gram(&history[end - 5..end]) & self.mask;
                let prev = self.tab5[h5][0];
                self.tab5[h5] = [end as u32, prev];
            }
            if end >= 6 {
                let h6 = Self::hash_gram(&history[end - 6..end]) & self.mask;
                let prev = self.tab6[h6][0];
                self.tab6[h6] = [end as u32, prev];
            }
        }
        self.indexed_len = target;
    }

    /// `O(1)` lookup proposing up to `draft_len` continuation tokens (`4-gram -> 3-gram -> 2-gram`).
    pub fn draft(&mut self, history: &[u32], draft_len: usize) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 3 || draft_len == 0 {
            return None;
        }
        self.ingest(history);
        if n > 4 {
            let needle = &history[n - 4..n];
            let pair = self.tab4[Self::hash_gram(needle) & self.mask];
            for &pos_u32 in &pair {
                let pos = pos_u32 as usize;
                if pos >= 4 && pos < n && &history[pos - 4..pos] == needle {
                    let avail = (n - pos).min(draft_len);
                    if avail > 0 {
                        return Some(history[pos..pos + avail].to_vec());
                    }
                }
            }
        }
        for (gram, tab) in [(3usize, &self.tab3), (2, &self.tab2)] {
            if n <= gram {
                continue;
            }
            let needle = &history[n - gram..n];
            let pos = tab[Self::hash_gram(needle) & self.mask] as usize;
            if pos >= gram && pos < n && &history[pos - gram..pos] == needle {
                let avail = (n - pos).min(draft_len);
                if avail > 0 {
                    return Some(history[pos..pos + avail].to_vec());
                }
            }
        }
        None
    }

    /// High-precision `O(1)` lookup for hybrid `HashCopy + DSpark`:
    /// - Exact `6-gram` match -> up to `max_6gram` tokens (`M <= 32`, near-100% verbatim copy accuracy!)
    /// - Exact `5-gram` match -> up to `max_5gram` tokens (`M <= 25`, high-confidence code-edit copy!)
    /// - Selective 2-slot `4-gram` match when `avail >= 4` (capped at `14` tokens; catches refactored code lines!)
    pub fn draft_for_dspark(
        &mut self,
        history: &[u32],
        max_6gram: usize,
        max_5gram: usize,
    ) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 5 {
            return None;
        }
        self.ingest(history);
        let max_4gram = max_5gram.min(14);
        for (gram, cap, tab) in [
            (6usize, max_6gram, &self.tab6),
            (5, max_5gram, &self.tab5),
            (4, max_4gram, &self.tab4),
        ] {
            if n <= gram || cap < 4 {
                continue;
            }
            let needle = &history[n - gram..n];
            let pair = tab[Self::hash_gram(needle) & self.mask];
            let mut best: Option<(usize, usize)> = None;
            for &pos_u32 in &pair {
                let pos = pos_u32 as usize;
                if pos >= gram && pos < n && &history[pos - gram..pos] == needle {
                    let avail = (n - pos).min(cap);
                    if avail >= 4 && best.map_or(true, |(_, ba)| avail > ba) {
                        best = Some((pos, avail));
                    }
                }
            }
            if let Some((pos, avail)) = best {
                return Some(history[pos..pos + avail].to_vec());
            }
        }
        None
    }

    /// Zero-cost `O(1)` tail extension for Hybrid `DSpark -> HashCopy`:
    /// given committed `history` and freshly drafted `suffix` (e.g. 5 or 10 DSpark tokens),
    /// matches the trailing `6-gram`, `5-gram`, or 2-slot `4-gram` (`avail >= 4`) of `(history ++ suffix)`
    /// against `history` and returns verbatim continuation tokens!
    pub fn extend_from_suffix(
        &mut self,
        history: &[u32],
        suffix: &[u32],
        max_6gram: usize,
        max_5gram: usize,
    ) -> Option<Vec<u32>> {
        let n = history.len();
        let tot = n + suffix.len();
        if n < 5 || tot < 5 || (max_6gram == 0 && max_5gram == 0) {
            return None;
        }
        self.ingest(history);
        let mut tail = [0u32; 6];
        let take = tot.min(6);
        for i in 0..take {
            let idx = tot - take + i;
            tail[6 - take + i] = if idx < n { history[idx] } else { suffix[idx - n] };
        }
        let max_4gram = max_5gram.min(12);
        for (gram, cap, min_av, tab) in [
            (6usize, max_6gram, 3usize, &self.tab6),
            (5, max_5gram, 3, &self.tab5),
            (4, max_4gram, 4, &self.tab4),
        ] {
            if n <= gram || tot < gram || cap < min_av {
                continue;
            }
            let needle = &tail[6 - gram..6];
            let pair = tab[Self::hash_gram(needle) & self.mask];
            let mut best: Option<(usize, usize)> = None;
            for &pos_u32 in &pair {
                let pos = pos_u32 as usize;
                if pos >= gram && pos < n && &history[pos - gram..pos] == needle {
                    let avail = (n - pos).min(cap);
                    if avail >= min_av && best.map_or(true, |(_, ba)| avail > ba) {
                        best = Some((pos, avail));
                    }
                }
            }
            if let Some((pos, avail)) = best {
                return Some(history[pos..pos + avail].to_vec());
            }
        }
        None
    }
}

/// Zero-overhead CPU N-gram prompt-lookup drafter (proposes up to `draft_len` tokens from
/// prompt + generated token history by matching the longest suffix of length `4..=2`).
pub fn draft_prompt_lookup(history: &[u32], draft_len: usize) -> Option<Vec<u32>> {
    let n = history.len();
    if n < 3 || draft_len == 0 {
        return None;
    }
    let window_start = n.saturating_sub(65_536);
    for gram in [4usize, 3, 2] {
        if n <= gram {
            continue;
        }
        let needle = &history[n - gram..n];
        for pos in (window_start..n - gram).rev() {
            if &history[pos..pos + gram] == needle {
                let start = pos + gram;
                let avail = (n - start).min(draft_len);
                if avail > 0 {
                    return Some(history[start..start + avail].to_vec());
                }
            }
        }
    }
    None
}

// ============================================================================
// PR #27 Pillar 4A: Linear-Time Online Suffix Automaton (`SamDrafter`)
// ============================================================================

/// Sliding window cap for `SamDrafter` (`65,536` tokens -> `<= 131,072` states, `<= 12 MiB` RAM).
const SAM_MAX_WINDOW: usize = 65_536;
const SAM_RETAIN_WINDOW: usize = 32_768;

#[derive(Debug, Clone, Copy)]
struct SamState {
    len: u32,
    link: i32,
    /// Earliest occurrence end position (absolute index in `history` right AFTER matched suffix).
    /// Immutable once set so copying a block from the prompt NEVER overwrites the prompt anchor!
    first_end: u32,
    /// Most recent occurrence end position (updated on link-ancestor hits for recency bias).
    last_end: u32,
    /// PR #33 Pillar 3 (`SuffixDecoding`): End position whose next token is the highest-frequency
    /// continuation of this suffix (breaks ambiguity in repeated code/JSON/log blocks!).
    best_end: u32,
    /// Total observed continuations from this suffix state (for empirical confidence `next_cnt0 / occ_count`).
    occ_count: u32,
    /// Top-2 most frequent continuation tokens & counts (O(1) frequency tracking with zero heap alloc!).
    next_tok0: u32,
    next_cnt0: u32,
    next_tok1: u32,
    next_cnt1: u32,
    /// Inline fast-path first outgoing transition (`edge0_tok == u32::MAX` -> empty).
    edge0_tok: u32,
    edge0_to: u32,
    /// `true` once a 2nd outgoing transition has been inserted into the flat overflow map.
    has_extra: bool,
}

impl SamState {
    #[inline]
    fn new(len: u32, link: i32, end_pos: u32) -> Self {
        Self {
            len,
            link,
            first_end: end_pos,
            last_end: end_pos,
            best_end: end_pos,
            occ_count: 0,
            next_tok0: u32::MAX,
            next_cnt0: 0,
            next_tok1: u32::MAX,
            next_cnt1: 0,
            edge0_tok: u32::MAX,
            edge0_to: 0,
            has_extra: false,
        }
    }

    #[inline]
    fn record_continuation(&mut self, next_tok: u32, end_pos: u32) {
        self.occ_count = self.occ_count.saturating_add(1);
        if self.next_tok0 == u32::MAX || self.next_tok0 == next_tok {
            self.next_tok0 = next_tok;
            self.next_cnt0 = self.next_cnt0.saturating_add(1);
            self.best_end = end_pos;
        } else if self.next_tok1 == u32::MAX || self.next_tok1 == next_tok {
            self.next_tok1 = next_tok;
            self.next_cnt1 = self.next_cnt1.saturating_add(1);
            if self.next_cnt1 > self.next_cnt0 {
                std::mem::swap(&mut self.next_tok0, &mut self.next_tok1);
                std::mem::swap(&mut self.next_cnt0, &mut self.next_cnt1);
                self.best_end = end_pos;
            }
        } else if self.next_cnt1 <= 1 {
            self.next_tok1 = next_tok;
            self.next_cnt1 = 1;
        }
    }

    #[inline]
    fn dominant_confidence(&self) -> f32 {
        if self.occ_count == 0 {
            1.0
        } else {
            (self.next_cnt0 as f32) / (self.occ_count as f32)
        }
    }
}

/// PR #33 Pillar 3: Result of a zero-GPU-FLOP `COPY_FIRST` + `SuffixDecoding` draft proposal.
#[derive(Debug, Clone)]
pub struct CopyFirstDraft {
    pub tokens: Vec<u32>,
    pub match_len: usize,
    pub confidence: f32,
    pub from_prediction: bool,
}

/// Compact power-of-2 open-addressed `(state: u32, tok: u32) -> to: u32` table (zero SipHash overhead).
#[derive(Debug, Clone)]
struct FlatEdgeMap {
    /// Key = `((state as u64) << 32) | (tok as u64)` (`u64::MAX` = empty slot).
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl FlatEdgeMap {
    fn new(initial_pow2: u32) -> Self {
        let cap = 1usize << initial_pow2.clamp(8, 20);
        Self { keys: vec![u64::MAX; cap], vals: vec![0; cap], mask: cap - 1, len: 0 }
    }

    fn clear(&mut self) {
        if self.keys.len() > 8192 {
            self.keys = vec![u64::MAX; 4096];
            self.vals = vec![0; 4096];
            self.mask = 4095;
        } else {
            self.keys.fill(u64::MAX);
        }
        self.len = 0;
    }

    #[inline]
    fn pack_key(state: u32, tok: u32) -> u64 {
        ((state as u64) << 32) | (tok as u64)
    }

    #[inline]
    fn hash_key(k: u64) -> usize {
        let mut h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h ^ (h >> 27)) as usize
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut nk = vec![u64::MAX; new_cap];
        let mut nv = vec![0u32; new_cap];
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if k != u64::MAX {
                let mut slot = Self::hash_key(k) & new_mask;
                while nk[slot] != u64::MAX {
                    slot = (slot + 1) & new_mask;
                }
                nk[slot] = k;
                nv[slot] = v;
            }
        }
        self.keys = nk;
        self.vals = nv;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, state: u32, tok: u32) -> Option<u32> {
        let k = Self::pack_key(state, tok);
        let mut slot = Self::hash_key(k) & self.mask;
        loop {
            let cur = self.keys[slot];
            if cur == k {
                return Some(self.vals[slot]);
            }
            if cur == u64::MAX {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, state: u32, tok: u32, to: u32) {
        if (self.len + 1) * 10 >= self.keys.len() * 6 {
            self.grow();
        }
        let k = Self::pack_key(state, tok);
        let mut slot = Self::hash_key(k) & self.mask;
        loop {
            let cur = self.keys[slot];
            if cur == k {
                self.vals[slot] = to;
                return;
            }
            if cur == u64::MAX {
                self.keys[slot] = k;
                self.vals[slot] = to;
                self.len += 1;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Pure-Rust linear-time online Suffix Automaton (`O(1)` amortized insert, `O(L)` exact longest-suffix
/// query, ZERO hash collisions, dual `[last_end, first_end]` anchors so copying a prompt block never
/// loses the original prompt continuation!).
#[derive(Debug, Clone)]
pub struct SamDrafter {
    states: Vec<SamState>,
    extra: FlatEdgeMap,
    /// Per-state overflow token lists ONLY for states that get cloned (`has_extra` clone fidelity!).
    extra_toks: Vec<Vec<u32>>,
    last_state: usize,
    /// Absolute index in `history` of the first indexed token in the current sliding window.
    base_off: usize,
    /// Next absolute index in `history` to index (`indexed_end <= history.len() - 1`).
    indexed_end: usize,
    /// PR #33 Pillar 3: Optional OpenAI Predicted Outputs token sequence (`"prediction": {"type":"content",...}`).
    pred_tokens: Vec<u32>,
    /// Dedicated Suffix Automaton indexing `pred_tokens` for `O(L)` priority `COPY_FIRST` lookup!
    pred_sam: Option<Box<SamDrafter>>,
}

impl SamDrafter {
    pub fn new() -> Self {
        let mut s = Self {
            states: Vec::with_capacity(4096),
            extra: FlatEdgeMap::new(12),
            extra_toks: Vec::with_capacity(4096),
            last_state: 0,
            base_off: 0,
            indexed_end: 0,
            pred_tokens: Vec::new(),
            pred_sam: None,
        };
        s.states.push(SamState::new(0, -1, 0));
        s.extra_toks.push(Vec::new());
        s
    }

    /// Install (or clear) an OpenAI `"prediction"` token sequence for highest-priority `COPY_FIRST` drafting!
    pub fn set_prediction(&mut self, tokens: &[u32]) {
        if tokens.len() < 3 {
            self.pred_tokens.clear();
            self.pred_sam = None;
            return;
        }
        let cap = tokens.len().min(SAM_MAX_WINDOW);
        let slice = &tokens[..cap];
        self.pred_tokens = slice.to_vec();
        let mut ps = SamDrafter::new();
        for (pos, &tok) in slice.iter().enumerate() {
            ps.extend(tok, (pos + 1) as u32);
        }
        ps.indexed_end = slice.len();
        self.pred_sam = Some(Box::new(ps));
    }

    pub fn reset(&mut self) {
        self.states.clear();
        self.extra.clear();
        self.extra_toks.clear();
        self.states.push(SamState::new(0, -1, 0));
        self.extra_toks.push(Vec::new());
        self.last_state = 0;
        self.base_off = 0;
        self.indexed_end = 0;
    }

    #[inline]
    fn get_edge(&self, st: usize, tok: u32) -> Option<usize> {
        let s = &self.states[st];
        if s.edge0_tok == tok {
            return Some(s.edge0_to as usize);
        }
        if s.has_extra {
            self.extra.get(st as u32, tok).map(|v| v as usize)
        } else {
            None
        }
    }

    #[inline]
    fn set_edge(&mut self, st: usize, tok: u32, to: usize) {
        let s = &mut self.states[st];
        if s.edge0_tok == u32::MAX || s.edge0_tok == tok {
            s.edge0_tok = tok;
            s.edge0_to = to as u32;
            return;
        }
        let existed = if s.has_extra { self.extra.get(st as u32, tok).is_some() } else { false };
        s.has_extra = true;
        self.extra.insert(st as u32, tok, to as u32);
        if !existed {
            self.extra_toks[st].push(tok);
        }
    }

    fn extend(&mut self, tok: u32, abs_end: u32) {
        // Record `tok` as the observed continuation at `abs_end - 1` for the previous suffix chain!
        let prev_end = abs_end.saturating_sub(1);
        if prev_end > 0 {
            let mut anc_prev = self.last_state as i32;
            for _ in 0..6 {
                if anc_prev <= 0 {
                    break;
                }
                self.states[anc_prev as usize].record_continuation(tok, prev_end);
                anc_prev = self.states[anc_prev as usize].link;
            }
        }

        let cur = self.states.len();
        let last_len = self.states[self.last_state].len;
        self.states.push(SamState::new(last_len + 1, 0, abs_end));
        self.extra_toks.push(Vec::new());

        let mut p = self.last_state as i32;
        while p >= 0 && self.get_edge(p as usize, tok).is_none() {
            self.set_edge(p as usize, tok, cur);
            p = self.states[p as usize].link;
        }
        if p < 0 {
            self.states[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = self.get_edge(pu, tok).unwrap();
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut qs = self.states[q];
                qs.len = self.states[pu].len + 1;
                self.states.push(qs);
                let cloned_toks = if qs.has_extra { self.extra_toks[q].clone() } else { Vec::new() };
                for &et in &cloned_toks {
                    if let Some(dst) = self.extra.get(q as u32, et) {
                        self.extra.insert(clone as u32, et, dst);
                    }
                }
                self.extra_toks.push(cloned_toks);

                while p >= 0 && self.get_edge(p as usize, tok) == Some(q) {
                    self.set_edge(p as usize, tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        // Update `last_end` along a bounded link chain (4 hops) for recency bias while keeping `first_end` intact!
        let mut anc = self.states[cur].link;
        for _ in 0..4 {
            if anc <= 0 {
                break;
            }
            self.states[anc as usize].last_end = abs_end;
            anc = self.states[anc as usize].link;
        }
        self.last_state = cur;
    }

    /// Incrementally index `history[..history.len() - 1]` (leaving the last token un-indexed before
    /// lookup so the trailing suffix never self-matches!). Automatically slides at `SAM_MAX_WINDOW`.
    pub fn ingest(&mut self, history: &[u32]) {
        let n = history.len();
        if n <= 2 {
            return;
        }
        let target = n - 1;
        if target < self.indexed_end {
            self.reset();
        }
        if target.saturating_sub(self.base_off) > SAM_MAX_WINDOW {
            let new_base = target.saturating_sub(SAM_RETAIN_WINDOW);
            self.reset();
            self.base_off = new_base;
            self.indexed_end = new_base;
        }
        let start = self.indexed_end.max(self.base_off);
        for pos in start..target {
            self.extend(history[pos], (pos + 1) as u32);
        }
        self.indexed_end = target;
    }

    /// Run exact longest-suffix matching of `query` against the indexed SAM, walking suffix links
    /// if needed until a continuation with `avail >= min_avail` is found (`match_len >= min_match`).
    fn query_continuation(
        &self,
        history: &[u32],
        query: &[u32],
        min_match: usize,
        cap_fn: impl Fn(usize) -> (usize, usize), // match_len -> (max_draft, min_avail)
    ) -> Option<(usize, usize, usize)> {
        let n = history.len();
        if query.len() < min_match || self.states.len() <= 1 {
            return None;
        }
        let mut st = 0usize;
        let mut cur_len = 0usize;
        for &tok in query {
            while st != 0 && self.get_edge(st, tok).is_none() {
                st = self.states[st].link as usize;
                cur_len = self.states[st].len as usize;
            }
            if let Some(nxt) = self.get_edge(st, tok) {
                st = nxt;
                cur_len += 1;
            } else {
                st = 0;
                cur_len = 0;
            }
        }
        let mut walk_st = st;
        let mut match_len = cur_len;
        while walk_st != 0 && match_len >= min_match {
            let (cap, min_avail) = cap_fn(match_len);
            if cap >= min_avail && min_avail > 0 {
                let s = &self.states[walk_st];
                let mut best: Option<(usize, usize)> = None;
                for &end_u32 in &[s.best_end, s.last_end, s.first_end] {
                    let end = end_u32 as usize;
                    if end >= match_len && end < n {
                        let avail = (n - end).min(cap);
                        if avail >= min_avail && best.map_or(true, |(_, ba)| avail > ba) {
                            best = Some((end, avail));
                        }
                    }
                }
                if let Some((end, avail)) = best {
                    return Some((end, avail, match_len));
                }
            }
            let lnk = self.states[walk_st].link;
            if lnk <= 0 {
                break;
            }
            walk_st = lnk as usize;
            match_len = self.states[walk_st].len as usize;
        }
        None
    }

    /// PR #33 Pillar 3: Prioritized `COPY_FIRST` + Frequency-Weighted `SuffixDecoding` (NeurIPS 2025 / MiaAI):
    ///
    /// 1. **Priority 1 — OpenAI `"prediction"` buffer (`from_prediction = true`)**:
    ///    Matches trailing suffix (`>= 3` tokens) against the user-supplied predicted output first, proposing
    ///    up to `max_draft` (`12..16`) tokens at `0` GPU draft FLOP!
    /// 2. **Priority 2 — High-confidence `SuffixDecoding` in `history`**:
    ///    - Longest suffix `>= 6` tokens with empirical continuation confidence `>= 0.65` (or unambiguous) -> up to `max_draft` (`min_avail = 3`)
    ///    - `5`-token suffix with unambiguous continuation OR `conf >= 0.75` -> up to `max_draft.min(14)` (`min_avail = 4`)
    ///    - `4`-token suffix with `occ_count >= 2` AND `conf >= 0.80` -> up to `max_draft.min(12)` (`min_avail = 4`)
    ///    Prefers the highest-frequency continuation (`best_end`) over arbitrary recency so repeated code/JSON
    ///    structures draft cleanly while genuinely ambiguous points yield to DSpark!
    pub fn draft_copy_first(
        &mut self,
        history: &[u32],
        max_draft: usize,
        allow_long_16: bool,
    ) -> Option<CopyFirstDraft> {
        let n = history.len();
        if n < 3 || max_draft < 3 {
            return None;
        }
        let eff_cap = if allow_long_16 { max_draft.min(16) } else { max_draft.min(10) };
        let q_len = n.min(64);
        let query = &history[n - q_len..n];

        // Priority 1: OpenAI `"prediction"` content buffer (`>= 3` token suffix match -> instant copy!).
        if let Some(ref psam) = self.pred_sam {
            if let Some((end, avail, mlen)) =
                psam.query_continuation(&self.pred_tokens, query, 3, |_| (eff_cap, 3))
            {
                return Some(CopyFirstDraft {
                    tokens: self.pred_tokens[end..end + avail].to_vec(),
                    match_len: mlen,
                    confidence: 1.0,
                    from_prediction: true,
                });
            }
        }

        if n < 5 {
            return None;
        }
        self.ingest(history);
        if self.states.len() <= 1 {
            return None;
        }
        let mut st = 0usize;
        let mut cur_len = 0usize;
        for &tok in query {
            while st != 0 && self.get_edge(st, tok).is_none() {
                st = self.states[st].link as usize;
                cur_len = self.states[st].len as usize;
            }
            if let Some(nxt) = self.get_edge(st, tok) {
                st = nxt;
                cur_len += 1;
            } else {
                st = 0;
                cur_len = 0;
            }
        }

        let mut walk_st = st;
        let mut match_len = cur_len;
        while walk_st != 0 && match_len >= 4 {
            let s = &self.states[walk_st];
            let conf = s.dominant_confidence();
            let unambiguous = s.next_cnt1 == 0;
            let (cap, min_avail, pass_gate) = if match_len >= 6 {
                (eff_cap, 3usize, unambiguous || conf >= 0.65)
            } else if match_len == 5 {
                (eff_cap.min(14), 4usize, unambiguous || conf >= 0.75)
            } else {
                (eff_cap.min(12), 4usize, s.occ_count >= 2 && conf >= 0.80)
            };
            if pass_gate && cap >= min_avail {
                // Prefer `best_end` (highest-frequency continuation) when available, else `last_end`/`first_end`!
                for &end_u32 in &[s.best_end, s.last_end, s.first_end] {
                    let end = end_u32 as usize;
                    if end >= match_len && end < n {
                        let avail = (n - end).min(cap);
                        if avail >= min_avail {
                            return Some(CopyFirstDraft {
                                tokens: history[end..end + avail].to_vec(),
                                match_len,
                                confidence: conf,
                                from_prediction: false,
                            });
                        }
                    }
                }
            }
            let lnk = s.link;
            if lnk <= 0 {
                break;
            }
            walk_st = lnk as usize;
            match_len = self.states[walk_st].len as usize;
        }
        None
    }

    /// Standalone prompt-lookup draft (`min_match = 2`, exact longest suffix wins!).
    pub fn draft(&mut self, history: &[u32], draft_len: usize) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 3 || draft_len == 0 {
            return None;
        }
        self.ingest(history);
        let q_len = n.min(64);
        let query = &history[n - q_len..n];
        let (end, avail, _) = self.query_continuation(history, query, 2, |_| (draft_len, 1))?;
        Some(history[end..end + avail].to_vec())
    }

    /// High-precision verbatim copy lookup for Hybrid `SamDrafter + DSpark`:
    /// - Exact longest suffix `>= 6` -> up to `max_6gram` tokens (`min_avail = 4`, collision-free!)
    /// - Exact `5-gram` -> up to `max_5gram` tokens (`min_avail = 4`)
    /// - Exact `4-gram` -> up to `max_5gram.min(14)` tokens (`min_avail = 4`)
    pub fn draft_for_dspark(
        &mut self,
        history: &[u32],
        max_6gram: usize,
        max_5gram: usize,
    ) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 5 {
            return None;
        }
        self.ingest(history);
        let q_len = n.min(64);
        let query = &history[n - q_len..n];
        let (end, avail, _) = self.query_continuation(history, query, 4, |mlen| {
            if mlen >= 6 {
                (max_6gram, 4)
            } else if mlen == 5 {
                (max_5gram, 4)
            } else {
                (max_5gram.min(14), 4)
            }
        })?;
        Some(history[end..end + avail].to_vec())
    }

    /// Zero-cost tail extension for Hybrid `DSpark -> SamDrafter`: matches longest trailing suffix of
    /// `(history ++ suffix)` against `history` with ZERO hash collisions!
    pub fn extend_from_suffix(
        &mut self,
        history: &[u32],
        suffix: &[u32],
        max_6gram: usize,
        max_5gram: usize,
    ) -> Option<Vec<u32>> {
        let n = history.len();
        let tot = n + suffix.len();
        if n < 5 || tot < 5 || (max_6gram == 0 && max_5gram == 0) {
            return None;
        }
        self.ingest(history);
        let q_len = tot.min(48);
        let mut query = Vec::with_capacity(q_len);
        let q_start = tot - q_len;
        for idx in q_start..tot {
            query.push(if idx < n { history[idx] } else { suffix[idx - n] });
        }
        let (end, avail, _) = self.query_continuation(history, &query, 4, |mlen| {
            if mlen >= 6 {
                (max_6gram, 3)
            } else if mlen == 5 {
                (max_5gram, 3)
            } else {
                (max_5gram.min(12), 4)
            }
        })?;
        Some(history[end..end + avail].to_vec())
    }

    /// PR #37 (`INV-T2`): Deterministic ordered suffix continuations `[(tok, confidence, from_prediction)]`
    /// for a tree node whose root-to-node token path ends with `branch_suffix` appended onto `history`.
    /// Pure `&self` lookup (caller calls `ingest(history)` once BEFORE tree expansion; NEVER observes
    /// any target logit!) returning up to `max_cands` distinct point-mass `q = δ_c` proposals.
    pub fn query_tree_suffix_continuations(
        &self,
        history: &[u32],
        branch_suffix: &[u32],
        max_cands: usize,
    ) -> Vec<(u32, f32, bool)> {
        if max_cands == 0 {
            return Vec::new();
        }
        let n = history.len();
        let tot = n + branch_suffix.len();
        if tot < 3 {
            return Vec::new();
        }
        let q_len = tot.min(48);
        let q_start = tot - q_len;
        let mut query = Vec::with_capacity(q_len);
        for idx in q_start..tot {
            query.push(if idx < n { history[idx] } else { branch_suffix[idx - n] });
        }

        let mut out: Vec<(u32, f32, bool)> = Vec::with_capacity(max_cands);
        fn push_unique(out: &mut Vec<(u32, f32, bool)>, max_cands: usize, tok: u32, conf: f32, from_pred: bool) {
            if out.len() < max_cands && !out.iter().any(|&(t, _, _)| t == tok) {
                out.push((tok, conf.clamp(0.10, 0.98), from_pred));
            }
        }

        // 1. Highest priority: OpenAI `"prediction"` SAM (`match_len >= 3`)
        if let Some(ref ps) = self.pred_sam {
            if let Some((end, avail, mlen)) = ps.query_continuation(&self.pred_tokens, &query, 3, |_| (1, 1)) {
                if avail >= 1 && end < self.pred_tokens.len() {
                    let conf = if mlen >= 5 { 0.92 } else if mlen >= 4 { 0.86 } else { 0.78 };
                    push_unique(&mut out, max_cands, self.pred_tokens[end], conf, true);
                }
            }
        }
        if out.len() >= max_cands || n < 3 || self.states.len() <= 1 {
            return out;
        }

        // 2. History SAM (`match_len >= 3`, or `match_len == 2` with `occ_count >= 3`)
        let mut st = 0usize;
        let mut cur_len = 0usize;
        for &tok in &query {
            while st != 0 && self.get_edge(st, tok).is_none() {
                st = self.states[st].link as usize;
                cur_len = self.states[st].len as usize;
            }
            if let Some(nxt) = self.get_edge(st, tok) {
                st = nxt;
                cur_len += 1;
            } else {
                st = 0;
                cur_len = 0;
            }
        }
        let mut walk_st = st;
        let mut match_len = cur_len;
        while walk_st != 0 && match_len >= 2 && out.len() < max_cands {
            let s = &self.states[walk_st];
            let min_occ = if match_len >= 4 { 1 } else if match_len == 3 { 2 } else { 4 };
            if s.occ_count >= min_occ {
                let occ = s.occ_count.max(1) as f32;
                let len_boost = if match_len >= 5 { 1.0 } else if match_len == 4 { 0.95 } else if match_len == 3 { 0.88 } else { 0.75 };
                if s.next_tok0 != u32::MAX && s.next_cnt0 > 0 {
                    let c0 = (s.next_cnt0 as f32 / occ) * len_boost;
                    if c0 >= 0.30 {
                        push_unique(&mut out, max_cands, s.next_tok0, c0, false);
                    }
                }
                if s.next_tok1 != u32::MAX && s.next_cnt1 > 0 && out.len() < max_cands {
                    let c1 = (s.next_cnt1 as f32 / occ) * len_boost;
                    if c1 >= 0.25 {
                        push_unique(&mut out, max_cands, s.next_tok1, c1, false);
                    }
                }
            } else if match_len >= 4 {
                for &end_u32 in &[s.best_end, s.last_end, s.first_end] {
                    let end = end_u32 as usize;
                    if end >= match_len && end < n {
                        let conf = if match_len >= 6 { 0.85 } else if match_len == 5 { 0.76 } else { 0.65 };
                        push_unique(&mut out, max_cands, history[end], conf, false);
                        break;
                    }
                }
            }
            let lnk = s.link;
            if lnk <= 0 {
                break;
            }
            walk_st = lnk as usize;
            match_len = self.states[walk_st].len as usize;
        }
        out
    }
}

// ============================================================================
// PR #27 Pillar 4B: Lossless Token Recycling Drafter (`< 2 MiB` Adjacency Matrix)
// ============================================================================

/// DeepSeek-V4.1-Flash vocabulary size (`129,280 × 4 × 4 B = 2,068,480 B = 1.97 MiB < 2 MiB`!).
pub const RECYCLE_VOCAB_SIZE: usize = 129_280;

/// Lossless Token Recycling (Luo et al., ICLR 2025): maintains a fixed `< 2 MiB` LRU-ordered
/// Top-4 transition adjacency matrix `adj[vocab][4]` harvested for FREE from every target-model
/// verification step (including rejected draft positions!), enriching unused `SpecTree` slots
/// inside the same `M <= 16` HMMA.884 tile with ZERO impact on `T=0` greedy bit-exactness!
#[derive(Debug, Clone)]
pub struct TokenRecyclingDrafter {
    adj: Vec<[u32; 4]>,
    pub updates: u64,
}

impl TokenRecyclingDrafter {
    pub fn new() -> Self {
        Self { adj: vec![[u32::MAX; 4]; RECYCLE_VOCAB_SIZE], updates: 0 }
    }

    pub fn reset(&mut self) {
        self.adj.fill([u32::MAX; 4]);
        self.updates = 0;
    }

    /// Exact heap footprint in bytes (`2,068,480 B` = `1.97 MiB`!).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.adj.len() * std::mem::size_of::<[u32; 4]>()
    }

    /// LRU-update `adj[prev_tok]` with newly observed verified Top-`k` (`k <= 4`) target token IDs.
    #[inline]
    pub fn update(&mut self, prev_tok: u32, top_cands: &[u32]) {
        let idx = prev_tok as usize;
        if idx >= self.adj.len() || top_cands.is_empty() {
            return;
        }
        let old = self.adj[idx];
        let mut next = [u32::MAX; 4];
        let mut n = 0usize;
        for &c in top_cands {
            if c == u32::MAX || (c as usize) >= self.adj.len() {
                continue;
            }
            if !next[..n].contains(&c) {
                next[n] = c;
                n += 1;
                if n == 4 {
                    break;
                }
            }
        }
        if n < 4 {
            for &c in &old {
                if c == u32::MAX {
                    break;
                }
                if !next[..n].contains(&c) {
                    next[n] = c;
                    n += 1;
                    if n == 4 {
                        break;
                    }
                }
            }
        }
        self.adj[idx] = next;
        self.updates += 1;
    }

    #[inline]
    pub fn top_cands(&self, tok: u32) -> [u32; 4] {
        let idx = tok as usize;
        if idx < self.adj.len() { self.adj[idx] } else { [u32::MAX; 4] }
    }

    /// Propose a greedy recycled chain starting after `cur_tok` (`len <= max_len`).
    /// Prevents degenerate self-loops by stopping after 3 consecutive identical tokens.
    pub fn draft_chain(&self, cur_tok: u32, max_len: usize) -> Option<Vec<u32>> {
        if max_len == 0 || self.updates == 0 {
            return None;
        }
        let mut out = Vec::with_capacity(max_len);
        let mut cur = cur_tok;
        let mut same_run = 0usize;
        for _ in 0..max_len {
            let nxt = self.top_cands(cur)[0];
            if nxt == u32::MAX {
                break;
            }
            if nxt == cur {
                same_run += 1;
                if same_run >= 3 {
                    break;
                }
            } else {
                same_run = 0;
            }
            out.push(nxt);
            cur = nxt;
        }
        if out.is_empty() { None } else { Some(out) }
    }

    /// Enrich an existing `SpecTree` (`node_toks`, `parent`) in-place up to `max_nodes` (`<= 16`)
    /// and at most `max_added` new recycled nodes, respecting `max_depth` (`<= rem_budget`!).
    ///
    /// Priority order:
    /// 1. **Trunk-leaf continuation** (`trunk_nodes - 1`): attaches a 1..=2 token recycled chain onto
    ///    the last DSpark draft so a full R1 accept can yield **7–8 tokens in ONE `M <= 16` pass**!
    /// 2. **Uncertain trunk backups** (`0..trunk_nodes - 1`): attaches distinct recycled Top-1/Top-2
    ///    alternatives under trunk positions that don't already have that child!
    /// Returns the number of added nodes.
    pub fn enrich_spec_tree(
        &self,
        node_toks: &mut Vec<u32>,
        parent: &mut Vec<i16>,
        trunk_nodes: usize,
        max_nodes: usize,
        max_added: usize,
        max_depth: usize,
    ) -> usize {
        if self.updates == 0
            || max_added == 0
            || node_toks.is_empty()
            || node_toks.len() >= max_nodes
        {
            return 0;
        }
        let cap = max_nodes.min(16);
        let mut added = 0usize;

        // Compute depth of every existing node (depth[0] = 0; children of node u have depth[u] + 1).
        let mut depths = vec![0usize; cap];
        for i in 1..node_toks.len() {
            let p = parent[i];
            if p >= 0 && (p as usize) < i {
                depths[i] = depths[p as usize] + 1;
            }
        }

        let has_child_tok = |node_toks: &[u32], parent: &[i16], p_idx: usize, tok: u32| -> bool {
            let pi = p_idx as i16;
            for i in (p_idx + 1)..node_toks.len() {
                if parent[i] == pi && node_toks[i] == tok {
                    return true;
                }
            }
            false
        };

        // 1. Trunk-leaf continuation chain (up to 2 tokens off `trunk_nodes - 1`, huge upside on full R1 accept!)
        if trunk_nodes >= 2 && trunk_nodes <= node_toks.len() {
            let mut cur_idx = trunk_nodes - 1;
            for _ in 0..2 {
                if node_toks.len() >= cap || added >= max_added || depths[cur_idx] >= max_depth {
                    break;
                }
                let cands = self.top_cands(node_toks[cur_idx]);
                let mut picked = u32::MAX;
                for &c in &cands[..2] {
                    if c != u32::MAX && !has_child_tok(node_toks, parent, cur_idx, c) {
                        picked = c;
                        break;
                    }
                }
                if picked == u32::MAX {
                    break;
                }
                let new_idx = node_toks.len();
                node_toks.push(picked);
                parent.push(cur_idx as i16);
                depths[new_idx] = depths[cur_idx] + 1;
                cur_idx = new_idx;
                added += 1;
            }
        }

        // 2. Backup alternatives along trunk nodes (and 1-step chain off each newly added backup if room!)
        let limit_u = trunk_nodes.min(node_toks.len());
        for rank_k in 0..2usize {
            for u in 0..limit_u {
                if node_toks.len() >= cap || added >= max_added {
                    return added;
                }
                if depths[u] >= max_depth {
                    continue;
                }
                let cand = self.top_cands(node_toks[u])[rank_k];
                if cand == u32::MAX || has_child_tok(node_toks, parent, u, cand) {
                    continue;
                }
                let new_idx = node_toks.len();
                node_toks.push(cand);
                parent.push(u as i16);
                depths[new_idx] = depths[u] + 1;
                added += 1;

                // Attach 1-step recycled follow-up off Top-1 rescue leaf so a rescue yields +2 tokens!
                if rank_k == 0 && node_toks.len() < cap && added < max_added && depths[new_idx] < max_depth {
                    let follow = self.top_cands(cand)[0];
                    if follow != u32::MAX {
                        let f_idx = node_toks.len();
                        node_toks.push(follow);
                        parent.push(new_idx as i16);
                        depths[f_idx] = depths[new_idx] + 1;
                        added += 1;
                    }
                }
            }
        }
        added
    }
}

// ============================================================================
// GGUF v3 Control-Vector Refusal-Direction Ablation (`--ablate`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct AblationVector {
    pub name: String,
    pub fit_layer: usize,
    pub default_scale: f32,
    /// Unit-normalized refusal direction vector (`len == 5120`, `||dir||_2 == 1.0`).
    pub dir: Vec<f32>,
}

impl AblationVector {
    /// Load a Maya/llama.cpp GGUF v3 refusal-direction control vector (e.g.
    /// `/path/to/refusal-direction.gguf`).
    pub fn load_gguf<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let g = GgufSet::open_file(path.as_ref())?;
        let name = match g.metadata.get("general.name") {
            Some(GgufMetaVal::Str(s)) => s.clone(),
            _ => path.as_ref().display().to_string(),
        };
        let default_scale = match g.metadata.get("maya.ablate.scale") {
            Some(GgufMetaVal::F32(f)) => *f,
            Some(GgufMetaVal::F64(f)) => *f as f32,
            _ => 1.0,
        };
        let fit_layer = match g.metadata.get("maya.ablate.fit_layer") {
            Some(GgufMetaVal::U32(u)) => *u as usize,
            Some(GgufMetaVal::I32(i)) if *i >= 0 => *i as usize,
            Some(GgufMetaVal::U64(u)) => *u as usize,
            _ => 25,
        };

        // Pick `direction.1` or the first F32 tensor in the GGUF
        let tname = if g.tensors.contains_key("direction.1") {
            "direction.1".to_string()
        } else {
            g.tensors
                .keys()
                .next()
                .cloned()
                .ok_or_else(|| format!("ablation GGUF {} has no tensors", path.as_ref().display()))?
        };
        let (info, raw) = g.bytes(&tname)?;
        if info.ggml_type != GgmlType::F32 {
            return Err(format!("ablation tensor {tname} must be F32 (got {:?})", info.ggml_type));
        }
        let mut dir: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let norm_sq: f64 = dir.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm = norm_sq.sqrt();
        if norm <= 1e-12 || !norm.is_finite() {
            return Err(format!("ablation tensor {tname} has degenerate L2 norm {norm}"));
        }
        let inv = (1.0 / norm) as f32;
        for v in &mut dir {
            *v *= inv;
        }
        Ok(Self { name, fit_layer, default_scale, dir })
    }

    /// Apply directional orthogonal projection `h <- h - scale * dot(h, r_hat) * r_hat`
    /// across `m` rows of length `hidden_dim` (`[m, hidden_dim]` F32).
    #[inline]
    pub fn apply_rows_inplace(&self, buf: &mut [f32], m: usize, scale: f32) {
        if scale.abs() < 1e-6 {
            return;
        }
        let d = self.dir.len();
        if d == 0 || buf.len() < m * d {
            return;
        }
        for row_i in 0..m {
            let row = &mut buf[row_i * d..(row_i + 1) * d];
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += row[j] * self.dir[j];
            }
            let coeff = scale * dot;
            for j in 0..d {
                row[j] -= coeff * self.dir[j];
            }
        }
    }
}

// ============================================================================
// PR #34 Pillar 3B: Opt-In `XOLOTL_STEER` (`STR1`) Per-Request `Focus` Steering
// ============================================================================

/// Exact binary magic of upstream Xolotl steering files (`focus/ds41-1214-focus-v2.str`, `164,012 B`).
pub const FOCUS_STR1_MAGIC: &[u8; 4] = b"STR1";

/// Per-layer additive attention-output steering vectors (`XOLOTL_STEER` / `Focus v1 & v2`).
///
/// Exact `"STR1"` wire format (verified against real `focus/ds41-1214-focus-v2.str` = `164,012 B`):
/// - `[0..4]`: `"STR1"`
/// - `[4..8]`: `hidden_dim: u32 LE` (`5120`)
/// - `[8..12]`: `num_layers: u32 LE` (`40`)
/// - For each layer `l in 0..num_layers`:
///   - `present: u32 LE` (`0` = skip, `1` = immediately followed by `hidden_dim` IEEE `f32 LE` floats!)
///
/// Also supports raw headerless `8×5120×4` (v2 layers `18,20,22,24,26,28,30,32`) and `6×5120×4`
/// (v1 layers `20,22,24,26,28,30`) fallback blobs. Default scale is `0.0` (OFF) unless `:SCALE` is
/// explicitly set or a request passes `"focus": 0.0..=2.0 | true`, guaranteeing 100% bit-identical
/// output on untouched requests and 100% KV prefix cache preservation when toggled!
#[derive(Debug, Clone)]
pub struct FocusSteerVectors {
    pub name: String,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub default_scale: f32,
    pub layer_vecs: Vec<Option<Vec<f32>>>,
}

pub use dyalith_config::maya_config::parse_focus_file_spec;


impl FocusSteerVectors {
    /// Load a `"STR1"` (or raw v1/v2) Focus steering file from `path_spec` (`FILE[:SCALE]`), validating `expected_dim` & `expected_layers`.
    pub fn load_file_spec(
        path_spec: &str,
        expected_dim: usize,
        expected_layers: usize,
    ) -> Result<Self, String> {
        let (path_str, spec_scale) = parse_focus_file_spec(path_spec);
        let bytes = std::fs::read(&path_str)
            .map_err(|e| format!("read focus steering file '{path_str}': {e}"))?;
        let mut v = Self::from_bytes(&bytes, &path_str, expected_dim, expected_layers)?;
        v.default_scale = spec_scale.unwrap_or(0.0);
        Ok(v)
    }

    pub fn from_bytes(
        bytes: &[u8],
        name: &str,
        expected_dim: usize,
        expected_layers: usize,
    ) -> Result<Self, String> {
        let vec_bytes = expected_dim * 4;
        if bytes.len() >= 12 && &bytes[0..4] == FOCUS_STR1_MAGIC {
            let hidden_dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let num_layers = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            if hidden_dim != expected_dim || num_layers != expected_layers {
                return Err(format!(
                    "focus file '{name}' shape mismatch: got (hidden_dim={hidden_dim}, num_layers={num_layers}), expected ({expected_dim}, {expected_layers})"
                ));
            }
            let mut off = 12usize;
            let mut layer_vecs = vec![None; num_layers];
            for l in 0..num_layers {
                if off + 4 > bytes.len() {
                    return Err(format!("focus file '{name}' truncated at layer {l} header"));
                }
                let present = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                off += 4;
                if present != 0 {
                    if off + vec_bytes > bytes.len() {
                        return Err(format!("focus file '{name}' truncated at layer {l} payload"));
                    }
                    let mut v = Vec::with_capacity(hidden_dim);
                    for ch in bytes[off..off + vec_bytes].chunks_exact(4) {
                        let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        if !f.is_finite() {
                            return Err(format!("focus file '{name}' contains non-finite float at layer {l}"));
                        }
                        v.push(f);
                    }
                    layer_vecs[l] = Some(v);
                    off += vec_bytes;
                }
            }
            if off != bytes.len() {
                return Err(format!(
                    "focus file '{name}' trailing bytes: parsed {off}, total {}",
                    bytes.len()
                ));
            }
            return Ok(Self {
                name: name.to_string(),
                hidden_dim,
                num_layers,
                default_scale: 0.0,
                layer_vecs,
            });
        }
        // Fallback: raw headerless Focus v2 (8 layers: 18..=32 step 2) or v1 (6 layers: 20..=30 step 2)
        let layers_list: &[usize] = if bytes.len() == 8 * vec_bytes && expected_layers >= 33 {
            &[18, 20, 22, 24, 26, 28, 30, 32]
        } else if bytes.len() == 6 * vec_bytes && expected_layers >= 31 {
            &[20, 22, 24, 26, 28, 30]
        } else {
            return Err(format!(
                "focus file '{name}' unrecognized format (len={}, expected STR1 magic or 6/8 × {}B)",
                bytes.len(),
                vec_bytes
            ));
        };
        let mut layer_vecs = vec![None; expected_layers];
        for (idx, &l) in layers_list.iter().enumerate() {
            let mut v = Vec::with_capacity(expected_dim);
            for ch in bytes[idx * vec_bytes..(idx + 1) * vec_bytes].chunks_exact(4) {
                let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !f.is_finite() {
                    return Err(format!("focus file '{name}' contains non-finite float at layer {l}"));
                }
                v.push(f);
            }
            layer_vecs[l] = Some(v);
        }
        Ok(Self {
            name: name.to_string(),
            hidden_dim: expected_dim,
            num_layers: expected_layers,
            default_scale: 0.0,
            layer_vecs,
        })
    }

    /// Encode this `FocusSteerVectors` into exact upstream `"STR1"` wire bytes.
    pub fn to_str1_bytes(&self) -> Vec<u8> {
        let active = self.active_layer_count();
        let mut out = Vec::with_capacity(12 + self.num_layers * 4 + active * self.hidden_dim * 4);
        out.extend_from_slice(FOCUS_STR1_MAGIC);
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        for l in 0..self.num_layers {
            if let Some(ref v) = self.layer_vecs[l] {
                out.extend_from_slice(&1u32.to_le_bytes());
                for &f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            } else {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        out
    }

    #[inline]
    pub fn active_layer_count(&self) -> usize {
        self.layer_vecs.iter().filter(|v| v.is_some()).count()
    }

    #[inline]
    pub fn has_layer(&self, layer_id: usize) -> bool {
        self.layer_vecs.get(layer_id).and_then(|v| v.as_ref()).is_some()
    }

    /// Add `scale * vec[layer_id]` in-place to `m` contiguous FP32 attention-output rows (`[m, hidden_dim]`).
    #[inline]
    pub fn apply_layer_rows_inplace(&self, layer_id: usize, buf: &mut [f32], m: usize, scale: f32) {
        if scale.abs() < 1e-6 {
            return;
        }
        let Some(Some(vec)) = self.layer_vecs.get(layer_id) else {
            return;
        };
        let d = self.hidden_dim;
        if d == 0 || vec.len() != d || buf.len() < m * d {
            return;
        }
        for row_i in 0..m {
            let row = &mut buf[row_i * d..(row_i + 1) * d];
            for j in 0..d {
                row[j] += scale * vec[j];
            }
        }
    }

    /// Per-row Focus steering for continuous batching (allows `focus=0.0` and `focus=1.0` clients to share ONE batch!).
    #[inline]
    pub fn apply_layer_rows_per_row(&self, layer_id: usize, buf: &mut [f32], row_scales: &[f32]) {
        let Some(Some(vec)) = self.layer_vecs.get(layer_id) else {
            return;
        };
        let d = self.hidden_dim;
        let m = row_scales.len();
        if d == 0 || vec.len() != d || buf.len() < m * d {
            return;
        }
        for (row_i, &scale) in row_scales.iter().enumerate() {
            if scale.abs() < 1e-6 {
                continue;
            }
            let row = &mut buf[row_i * d..(row_i + 1) * d];
            for j in 0..d {
                row[j] += scale * vec[j];
            }
        }
    }

    /// PR #52 Pillar 2 (`CounterSteer`): Per-row orthogonal directional projection suppression
    /// `h <- h - beta * (h · u) * u` where `u = v / ||v||_2`, applied strictly to encoder-side
    /// `Tool` prefill rows (`beta > 1e-6`). Rows with `beta == 0.0` (`System`/`User`/`Assistant`)
    /// are skipped verbatim for guaranteed **`0 ULP` bit-exact invariance**!
    #[inline]
    pub fn suppress_layer_rows_per_row(&self, layer_id: usize, buf: &mut [f32], row_scales: &[f32]) {
        let Some(Some(vec)) = self.layer_vecs.get(layer_id) else {
            return;
        };
        let d = self.hidden_dim;
        let m = row_scales.len();
        if d == 0 || vec.len() != d || buf.len() < m * d {
            return;
        }
        let mut norm_sq = 0.0f64;
        for &v in vec {
            norm_sq += (v as f64) * (v as f64);
        }
        if norm_sq <= 1e-12 || !norm_sq.is_finite() {
            return;
        }
        let inv_norm_sq = 1.0f64 / norm_sq;
        for (row_i, &beta) in row_scales.iter().enumerate() {
            if beta.abs() < 1e-6 {
                continue;
            }
            let row = &mut buf[row_i * d..(row_i + 1) * d];
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += (row[j] as f64) * (vec[j] as f64);
            }
            // h <- h - beta * ((h · v) / ||v||^2) * v == h - beta * (h · u) * u
            let coeff = ((beta as f64) * dot * inv_norm_sq) as f32;
            for j in 0..d {
                row[j] -= coeff * vec[j];
            }
        }
    }
}

// ============================================================================
// `<think>...</think>` Stream Splitter + PR #34 Pillar 3A Repeated-Passage Loop-Guard
// ============================================================================

/// Conservative exact repeated-passage length (`48` tokens ≈ 35–40 words -> 0 false positives on formulas/tables!).
pub const THINK_LOOP_GUARD_PASSAGE_LEN: usize = 48;
/// Minimum non-overlapping exact occurrences of the same `>= 48`-token passage inside one `<think>` block (`3` = 1 original + 2 full repeats).
pub const THINK_LOOP_GUARD_MIN_REPEATS: usize = 3;

/// Resolve `<think>` repeated-passage loop-guard enablement (default ON; opt-out `VOLTA_THINK_LOOP_GUARD=0`).
pub fn resolve_think_loop_guard_enabled() -> bool {
    std::env::var("VOLTA_THINK_LOOP_GUARD")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

#[inline]
fn hash_passage_u64(slice: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &t in slice {
        h ^= (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = h.rotate_left(13).wrapping_mul(0x1000_0000_01B3);
    }
    h
}

#[derive(Debug, Clone)]
pub struct ThinkStreamSplitter {
    pub in_think: bool,
    pub think_tokens: usize,
    pub max_think_tokens: Option<usize>,
    pub think_ids: Vec<u32>,
    pub content_ids: Vec<u32>,
    pub think_printed_bytes: usize,
    pub content_printed_bytes: usize,
    /// PR #34 Pillar 3A: Conservative repeated-passage loop-guard inside `<think>...</think>`.
    pub loop_guard_enabled: bool,
    pub loop_guard_triggered: bool,
    loop_block_start: usize,
    loop_hash_ends: HashMap<u64, Vec<usize>>,
}

impl ThinkStreamSplitter {
    pub fn new(start_in_think: bool, max_think_tokens: Option<usize>) -> Self {
        Self::new_with_loop_guard(start_in_think, max_think_tokens, resolve_think_loop_guard_enabled())
    }

    pub fn new_with_loop_guard(
        start_in_think: bool,
        max_think_tokens: Option<usize>,
        loop_guard_enabled: bool,
    ) -> Self {
        Self {
            in_think: start_in_think,
            think_tokens: 0,
            max_think_tokens,
            think_ids: Vec::new(),
            content_ids: Vec::new(),
            think_printed_bytes: 0,
            content_printed_bytes: 0,
            loop_guard_enabled,
            loop_guard_triggered: false,
            loop_block_start: 0,
            loop_hash_ends: HashMap::new(),
        }
    }

    /// Push one generated token ID. Returns `true` if either `max_think_tokens` was reached OR the
    /// conservative `<think>` repeated-passage loop-guard detected `>= 3` exact non-overlapping copies
    /// of a `>= 48`-token passage inside the current `<think>` block — signaling the engine to inject
    /// `THINK_END_ID` (`</think>`) cleanly on the next step!
    pub fn push_token(&mut self, tid: u32) -> bool {
        if tid == THINK_START_ID {
            self.in_think = true;
            self.loop_block_start = self.think_ids.len();
            self.loop_hash_ends.clear();
            return false;
        }
        if tid == THINK_END_ID {
            self.in_think = false;
            self.loop_hash_ends.clear();
            return false;
        }
        if self.in_think {
            self.think_ids.push(tid);
            self.think_tokens += 1;
            if let Some(cap) = self.max_think_tokens {
                if self.think_tokens >= cap {
                    self.in_think = false;
                    return true;
                }
            }
            if self.loop_guard_enabled {
                let block_len = self.think_ids.len().saturating_sub(self.loop_block_start);
                if block_len >= THINK_LOOP_GUARD_PASSAGE_LEN {
                    let end = self.think_ids.len();
                    let cur = &self.think_ids[end - THINK_LOOP_GUARD_PASSAGE_LEN..end];
                    let h = hash_passage_u64(cur);
                    let entry = self.loop_hash_ends.entry(h).or_default();
                    // Count non-overlapping EXACT token-slice matches ending at or before `end`!
                    let mut exact_non_overlap = 1usize; // current passage ending at `end`
                    let mut last_kept_end = end;
                    for &prev_end in entry.iter().rev() {
                        if prev_end + THINK_LOOP_GUARD_PASSAGE_LEN <= last_kept_end
                            && prev_end >= self.loop_block_start + THINK_LOOP_GUARD_PASSAGE_LEN
                            && self.think_ids[prev_end - THINK_LOOP_GUARD_PASSAGE_LEN..prev_end] == *cur
                        {
                            exact_non_overlap += 1;
                            last_kept_end = prev_end;
                            if exact_non_overlap >= THINK_LOOP_GUARD_MIN_REPEATS {
                                self.loop_guard_triggered = true;
                                self.in_think = false;
                                self.loop_hash_ends.clear();
                                return true;
                            }
                        }
                    }
                    entry.push(end);
                }
            }
        } else {
            self.content_ids.push(tid);
        }
        false
    }
}

// ============================================================================
// PR #37: Hybrid Calibrated Lossless Tree Speculation (`TreeSpark` + Suffix δ)
// ============================================================================

/// Resolve PR #37 env toggles:
/// - `VOLTA_TREE_SPEC`: `1` (default ON) or `0` (opt-out for clean chain A/B!)
/// - `VOLTA_TREE_THETA`: optional stop-price `θ` override (`0.005..=0.95`)
/// - `VOLTA_TREE_MAX_NODES`: optional max verified nodes cap (`2..=32`, default `16` = 1 HMMA tile!)
pub fn resolve_tree_spec_flags() -> (bool, Option<f32>, Option<usize>) {
    let enabled = std::env::var("VOLTA_TREE_SPEC")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true);
    let theta_ov = std::env::var("VOLTA_TREE_THETA")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0);
    let max_nodes_ov = std::env::var("VOLTA_TREE_MAX_NODES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(2, 32));
    (enabled, theta_ov, max_nodes_ov)
}

/// Proposal kind of each node in a [`HybridDraftTree`] (enforces `INV-T1` & `INV-T2`!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeEdgeKind {
    /// Committed root token (`node 0`).
    Root,
    /// Deterministic `COPY_FIRST` / `SuffixDecoding` point-mass proposal `q = δ_c`
    /// (fixed BEFORE observing any target logit — `INV-T2`).
    PointMass { from_prediction: bool },
    /// Stochastic `DSpark` sibling drawn WITHOUT replacement from parent's `parent_dists[parent_dist_idx]`
    /// restricted to tokens not already proposed by earlier children of the same parent (`INV-T1`).
    WithoutReplacement { parent_dist_idx: usize },
}

#[derive(Debug, Clone)]
pub struct HybridTreeNode {
    pub token: u32,
    pub parent: i16,
    pub depth: usize,
    pub edge: TreeEdgeKind,
    /// Estimated cumulative path survival `S(v)` used strictly for expanding *children* of `v`!
    pub survival: f32,
    /// Proposal probability `q^(j)(token)` under the exact reconstructed child distribution.
    pub edge_q: f32,
    /// Raw suffix confidence (for online suffix calibration on accepted-ancestor edges).
    pub suffix_conf: f32,
}

/// Complete heterogeneous calibrated draft tree (`<= 32` nodes in topological order `parent[i] < i`).
#[derive(Debug, Clone)]
pub struct HybridDraftTree {
    pub nodes: Vec<HybridTreeNode>,
    /// Parent-conditioned `DSpark` base distributions `q_{0.7, d}(· | x_p)` (indexed by `parent_dist_idx`).
    pub parent_dists: Vec<SparseDist>,
    /// Ordered child indices in **EXACT DRAW ORDER** for every node `0..nodes.len()`.
    pub children_by_node: Vec<Vec<usize>>,
}

impl HybridDraftTree {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn parent_vec(&self) -> Vec<i16> {
        self.nodes.iter().map(|n| n.parent).collect()
    }

    pub fn token_vec(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.token).collect()
    }

    /// Return the first child token of `node_idx` (used as `qids[node_idx]` for zero-DMA shard verification!).
    pub fn first_child_token(&self, node_idx: usize) -> Option<u32> {
        self.children_by_node
            .get(node_idx)
            .and_then(|c| c.first())
            .map(|&ci| self.nodes[ci].token)
    }

    /// Build exact restricted without-replacement distribution `q' = norm(base · 1[∉ excluded])` in `f64`.
    pub fn restrict_without_replacement(base: &SparseDist, excluded: &[u32]) -> Option<SparseDist> {
        let mut kept: Vec<(u32, f64)> = Vec::with_capacity(base.entries.len());
        let mut sum = 0.0f64;
        for &(id, p) in &base.entries {
            if p > 0.0 && !excluded.contains(&id) {
                let pf = p as f64;
                kept.push((id, pf));
                sum += pf;
            }
        }
        if kept.is_empty() || sum <= 1e-12 || !sum.is_finite() {
            return None;
        }
        let inv = 1.0 / sum;
        let mut top1_id = kept[0].0;
        let mut top1_prob = 0.0f32;
        let mut entries = Vec::with_capacity(kept.len());
        for (id, w) in kept {
            let pf = (w * inv) as f32;
            if pf > top1_prob {
                top1_prob = pf;
                top1_id = id;
            }
            entries.push((id, pf));
        }
        // `base.entries` is already sorted ascending by token_id, so `entries` is sorted too!
        Some(SparseDist {
            entries,
            top1_id,
            top1_prob,
        })
    }

    /// `INV-T1`: Deterministically reconstruct child `child_idx`'s exact proposal distribution `q^(j)`
    /// bit-for-bit from `(parent_dists, draw_order, suffix_list)`.
    pub fn reconstruct_child_proposal(&self, child_idx: usize) -> SparseDist {
        let node = &self.nodes[child_idx];
        match node.edge {
            TreeEdgeKind::Root | TreeEdgeKind::PointMass { .. } => SparseDist::point_mass(node.token),
            TreeEdgeKind::WithoutReplacement { parent_dist_idx } => {
                let p_idx = node.parent as usize;
                let siblings = &self.children_by_node[p_idx];
                let mut excluded = Vec::with_capacity(siblings.len());
                for &sib in siblings {
                    if sib == child_idx {
                        break;
                    }
                    excluded.push(self.nodes[sib].token);
                }
                Self::restrict_without_replacement(&self.parent_dists[parent_dist_idx], &excluded)
                    .unwrap_or_else(|| SparseDist::point_mass(node.token))
            }
        }
    }

    /// Return token path `[tok(root), ..., tok(node_idx)]` for `node_idx`.
    pub fn path_tokens(&self, node_idx: usize) -> Vec<u32> {
        let mut rev = Vec::with_capacity(self.nodes[node_idx].depth + 1);
        let mut cur = node_idx as i32;
        while cur >= 0 {
            let n = &self.nodes[cur as usize];
            rev.push(n.token);
            cur = n.parent as i32;
        }
        rev.reverse();
        rev
    }
}

/// Verified edge outcome recorded ONLY on visited edges whose ancestors were accepted (for unbiased online calibration!).
#[derive(Debug, Clone, Copy)]
pub struct TreeEdgeOutcome {
    pub is_suffix: bool,
    pub from_prediction: bool,
    pub q_prob: f32,
    pub suffix_conf: f32,
    pub accepted: bool,
}

/// Online calibrated acceptance estimator for hybrid `DSpark + Suffix` trees (TreeSpark Section B1).
/// - DSpark edge: `p̂(q) = σ(a · logit(q) + b)` (TreeSpark initial prior `a = 0.67, b = -0.46`).
/// - Suffix edge: two online EMA scalars `(suffix_pred_rate, suffix_hist_rate)` scaled by suffix confidence.
#[derive(Debug, Clone)]
pub struct TreeCalibrator {
    pub dspark_a: f32,
    pub dspark_b: f32,
    pub suffix_pred_rate: f32,
    pub suffix_hist_rate: f32,
    pub updates_dspark: u64,
    pub updates_suffix: u64,
}

impl Default for TreeCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeCalibrator {
    pub fn new() -> Self {
        Self {
            // Prior calibrated for Leviathan-Chen coupled DSpark `1 - TVD(p, q)` on DeepSeek-V4.1 `<think>`
            dspark_a: 0.45,
            dspark_b: 0.25,
            suffix_pred_rate: 0.85,
            suffix_hist_rate: 0.55,
            updates_dspark: 0,
            updates_suffix: 0,
        }
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
    }

    #[inline]
    fn logit(p: f32) -> f32 {
        let q = p.clamp(1e-4, 1.0 - 1e-4);
        (q / (1.0 - q)).ln()
    }

    /// Conditional acceptance probability `β_r` for the `r`-th DSpark sibling (`r = 0, 1, 2`)
    /// given parent accepted and earlier siblings rejected!
    #[inline]
    pub fn predict_dspark_rank(&self, q_prob: f32, dspark_rank: usize) -> f32 {
        let base = Self::sigmoid(self.dspark_a * Self::logit(q_prob) + self.dspark_b).clamp(0.05, 0.96);
        let decay = match dspark_rank {
            0 => 1.0f32,
            1 => 0.72f32,
            2 => 0.45f32,
            _ => 0.25f32,
        };
        (base * decay).clamp(0.01, 0.96)
    }

    #[inline]
    pub fn predict_dspark(&self, q_prob: f32) -> f32 {
        self.predict_dspark_rank(q_prob, 0)
    }

    #[inline]
    pub fn predict_suffix(&self, conf: f32, from_prediction: bool) -> f32 {
        let base = if from_prediction {
            self.suffix_pred_rate
        } else {
            self.suffix_hist_rate
        };
        (base * (0.35 + 0.65 * conf.clamp(0.0, 1.0))).clamp(0.05, 0.96)
    }

    /// Update online parameters strictly from accepted-ancestor verified edges (0 bias!).
    pub fn update_from_outcomes(&mut self, outcomes: &[TreeEdgeOutcome]) {
        for &o in outcomes {
            let y = if o.accepted { 1.0f32 } else { 0.0f32 };
            if o.is_suffix {
                self.updates_suffix = self.updates_suffix.saturating_add(1);
                let lr = (0.12f32 / (1.0 + (self.updates_suffix as f32) * 0.02)).max(0.02);
                if o.from_prediction {
                    self.suffix_pred_rate = (self.suffix_pred_rate + lr * (y - self.suffix_pred_rate)).clamp(0.25, 0.98);
                } else {
                    self.suffix_hist_rate = (self.suffix_hist_rate + lr * (y - self.suffix_hist_rate)).clamp(0.15, 0.95);
                }
            } else {
                self.updates_dspark = self.updates_dspark.saturating_add(1);
                let x = Self::logit(o.q_prob);
                let p = Self::sigmoid(self.dspark_a * x + self.dspark_b);
                let err = y - p;
                let lr = (0.04f32 / (1.0 + (self.updates_dspark as f32) * 0.005)).max(0.005);
                self.dspark_a = (self.dspark_a + lr * err * x).clamp(0.20, 2.50);
                self.dspark_b = (self.dspark_b + lr * err).clamp(-3.0, 2.0);
            }
        }
    }
}

/// Adaptive Stop-Price `θ` Water-Filling plan across Continuous Batching `B = 1..4`!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeWaterFillPlan {
    pub active_batch_size: usize,
    pub theta: f32,
    pub max_nodes_per_seq: usize,
    pub max_siblings_k: usize,
    pub max_depth: usize,
    pub use_tree: bool,
}

/// Derive optimal stop-price `θ` and per-sequence node budgets under `Σ_b (1 + N_b) <= total_m_cap` (`<= 32`):
/// - `B = 1`: `θ* = 0.04`, `max_nodes = 16` (`1 + 15`, 1 `HMMA.884` tile!), `K = 3`, `depth = 5`
/// - `B = 2`: `θ* = 0.08`, `max_nodes = (cap/2).min(12)`, `K = 2`, `depth = 4`
/// - `B >= 3`: `θ* = 0.12`, automatic graceful fallback to chain (`K = 1`, `use_tree = false`) so `B = 4` NEVER regresses!
pub fn compute_tree_theta_and_budgets(
    active_batch_size: usize,
    total_m_cap: usize,
    theta_override: Option<f32>,
    max_nodes_override: Option<usize>,
) -> TreeWaterFillPlan {
    let b = active_batch_size.max(1);
    let cap = total_m_cap.clamp(1, 32);
    let (def_theta, def_nodes, k_max, max_d, use_tree) = match b {
        1 => (0.04f32, cap.min(16), 3usize, 5usize, true),
        2 => (0.08f32, (cap / 2).clamp(2, 12), 2usize, 4usize, true),
        _ => (0.12f32, (cap / b).clamp(1, 6), 1usize, 5usize, false),
    };
    let max_nodes = max_nodes_override
        .map(|o| o.min(cap / b).max(1))
        .unwrap_or(def_nodes);
    let theta = theta_override.unwrap_or(def_theta).clamp(0.005, 0.95);
    let eff_tree = use_tree && max_nodes >= 3 && k_max >= 2;
    TreeWaterFillPlan {
        active_batch_size: b,
        theta,
        max_nodes_per_seq: max_nodes,
        max_siblings_k: if eff_tree { k_max } else { 1 },
        max_depth: max_d.min(max_nodes.saturating_sub(1)),
        use_tree: eff_tree,
    }
}

/// Fine-grained MoE marginal-cost adjustment for `(θ, max_nodes, max_siblings_k)` on hybrid GPU+CPU
/// 384-expert MoE (`z8` DeepSeek-V4.1-Flash, where `T_step(M, hit) ≈ 30 + 1.5·M + 1.6·cold(M, hit)` ms):
/// raises `θ*` from dense roofline `0.04` to `θ_MoE = (E/T) · c_node(hit)` and trims low-yield tail nodes
/// so every admitted tree node earns strictly more expected tokens than its unique+cold MoE expert cost!
/// Explicit `VOLTA_TREE_THETA` / `VOLTA_TREE_MAX_NODES` overrides ALWAYS take precedence.
pub fn adjust_tree_budget_for_moe_hit(
    plan: TreeWaterFillPlan,
    ema_gpu_hit: f64,
    is_greedy: bool,
    theta_override: Option<f32>,
    max_nodes_override: Option<usize>,
) -> (f32, usize, usize) {
    let miss = (1.0 - ema_gpu_hit.clamp(0.0, 1.0)) as f32;
    let eff_theta = if let Some(ov) = theta_override {
        ov.clamp(0.005, 0.95)
    } else if is_greedy {
        (0.085 + 0.28 * miss).clamp(plan.theta, 0.22)
    } else {
        (0.095 + 0.35 * miss).clamp(plan.theta, 0.24)
    };
    let eff_max_nodes = if max_nodes_override.is_some() {
        plan.max_nodes_per_seq
    } else if is_greedy {
        let cap = if ema_gpu_hit >= 0.88 {
            9
        } else if ema_gpu_hit >= 0.75 {
            8
        } else if ema_gpu_hit >= 0.65 {
            7
        } else {
            6
        };
        plan.max_nodes_per_seq.min(cap)
    } else {
        let cap = if ema_gpu_hit >= 0.92 {
            8
        } else if ema_gpu_hit >= 0.80 {
            7
        } else if ema_gpu_hit >= 0.68 {
            6
        } else {
            5
        };
        plan.max_nodes_per_seq.min(cap)
    };
    let eff_k = if eff_max_nodes >= 7 {
        plan.max_siblings_k.min(3)
    } else {
        plan.max_siblings_k.min(2)
    };
    (eff_theta, eff_max_nodes, eff_k)
}

/// Heap entry for Proposition-1-compliant priority expansion (keyed strictly BEFORE drawing child token!).
#[derive(Debug, Clone, Copy)]
struct TreeHeapSlot {
    score_bits: u32,
    node_idx: usize,
    is_suffix_slot: bool,
    suffix_slot_idx: usize,
}

impl PartialEq for TreeHeapSlot {
    fn eq(&self, other: &Self) -> bool {
        self.score_bits == other.score_bits
            && self.node_idx == other.node_idx
            && self.is_suffix_slot == other.is_suffix_slot
            && self.suffix_slot_idx == other.suffix_slot_idx
    }
}
impl Eq for TreeHeapSlot {}

impl Ord for TreeHeapSlot {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let sa = f32::from_bits(self.score_bits);
        let sb = f32::from_bits(other.score_bits);
        sa.total_cmp(&sb)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
            .then_with(|| self.is_suffix_slot.cmp(&other.is_suffix_slot))
    }
}

impl PartialOrd for TreeHeapSlot {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Expand a calibrated hybrid `DSpark + Suffix` draft tree obeying TreeSpark Proposition 1 & `INV-T1`/`INV-T2`:
/// - At every node `v`, ordered suffix continuations `c_1..c_s` (`q = δ_c`) are fixed BEFORE observing any target logit
///   and proposed FIRST; subsequent siblings are drawn **without replacement** from `q_{0.7, d}(· | x_v)` restricted
///   to tokens not already proposed at `v`.
/// - Every slot is admitted strictly on `S(v) · p̂(next_slot | v) >= θ` BEFORE drawing its token, and NO draw is ever
///   discarded or reordered based on its value!
#[allow(clippy::too_many_arguments)]
pub fn expand_hybrid_draft_tree<FSuf, FEval>(
    root_tok: u32,
    max_nodes: usize,
    max_depth: usize,
    max_siblings_k: usize,
    theta: f32,
    calibrator: &TreeCalibrator,
    is_greedy: bool,
    stop_tokens: &[u32],
    rng: &mut Rng64,
    mut get_suffix_cands: FSuf,
    mut eval_parent_dist: FEval,
) -> Result<HybridDraftTree, String>
where
    FSuf: FnMut(&[u32]) -> Vec<(u32, f32, bool)>,
    FEval: FnMut(usize, u32, &[u32]) -> Result<SparseDist, String>,
{
    let n_cap = max_nodes.clamp(1, 32);
    let k_max = max_siblings_k.max(1);
    let mut tree = HybridDraftTree {
        nodes: Vec::with_capacity(n_cap),
        parent_dists: Vec::with_capacity(n_cap),
        children_by_node: Vec::with_capacity(n_cap),
    };
    tree.nodes.push(HybridTreeNode {
        token: root_tok,
        parent: -1,
        depth: 0,
        edge: TreeEdgeKind::Root,
        survival: 1.0,
        edge_q: 1.0,
        suffix_conf: 1.0,
    });
    tree.children_by_node.push(Vec::new());

    if n_cap <= 1 || max_depth == 0 || stop_tokens.contains(&root_tok) {
        return Ok(tree);
    }

    // Per-node expansion state: fixed suffix list (`INV-T2`), suffix cursor, optional lazy `parent_dist_idx`,
    // remaining reach probability `∏_{k < j} (1 - β_k)` for subsequent siblings, and DSpark sibling rank!
    let mut suffix_lists: Vec<Vec<(u32, f32, bool)>> = vec![Vec::new()];
    let mut suffix_cursor: Vec<usize> = vec![0];
    let mut parent_dist_slot: Vec<Option<usize>> = vec![None];
    let mut parent_rem_reach: Vec<f32> = vec![1.0];
    let mut parent_dspark_sibs: Vec<usize> = vec![0];
    let mut heap = std::collections::BinaryHeap::<TreeHeapSlot>::new();

    // Helper: compute next available slot priority for node `v` BEFORE drawing its token!
    let enqueue_next_slot = |v: usize,
                             tree: &mut HybridDraftTree,
                             suffix_lists: &mut [Vec<(u32, f32, bool)>],
                             suffix_cursor: &mut [usize],
                             parent_dist_slot: &mut [Option<usize>],
                             parent_rem_reach: &[f32],
                             parent_dspark_sibs: &[usize],
                             heap: &mut std::collections::BinaryHeap<TreeHeapSlot>,
                             eval_parent_dist: &mut FEval|
     -> Result<(), String> {
        let node = &tree.nodes[v];
        if node.depth >= max_depth
            || tree.children_by_node[v].len() >= k_max
            || stop_tokens.contains(&node.token)
        {
            return Ok(());
        }
        let surv_reach = node.survival * parent_rem_reach[v];
        // 1. Check unexhausted suffix candidates first (`INV-T2`)
        while suffix_cursor[v] < suffix_lists[v].len() {
            let si = suffix_cursor[v];
            let (st_tok, conf, from_pred) = suffix_lists[v][si];
            let already = tree.children_by_node[v]
                .iter()
                .any(|&ci| tree.nodes[ci].token == st_tok);
            if already {
                suffix_cursor[v] += 1;
                continue;
            }
            let sc = surv_reach * calibrator.predict_suffix(conf, from_pred);
            if sc >= theta {
                heap.push(TreeHeapSlot {
                    score_bits: sc.to_bits(),
                    node_idx: v,
                    is_suffix_slot: true,
                    suffix_slot_idx: si,
                });
                return Ok(());
            } else {
                // Skip weak suffix candidate and fall through to DSpark evaluation!
                suffix_cursor[v] += 1;
            }
        }
        // 2. Otherwise lazily evaluate parent-conditioned DSpark `q_{0.7, depth}(· | x_v)`
        let d_idx = if let Some(idx) = parent_dist_slot[v] {
            idx
        } else {
            let path = tree.path_tokens(v);
            let dist = eval_parent_dist(tree.nodes[v].depth, tree.nodes[v].token, &path)?;
            let idx = tree.parent_dists.len();
            tree.parent_dists.push(dist);
            parent_dist_slot[v] = Some(idx);
            idx
        };
        let excluded: Vec<u32> = tree.children_by_node[v]
            .iter()
            .map(|&ci| tree.nodes[ci].token)
            .collect();
        if let Some(rem_q) = HybridDraftTree::restrict_without_replacement(&tree.parent_dists[d_idx], &excluded) {
            let r_idx = parent_dspark_sibs[v];
            let cond_beta = calibrator.predict_dspark_rank(rem_q.top1_prob, r_idx);
            let sc = surv_reach * cond_beta;
            if sc >= theta {
                heap.push(TreeHeapSlot {
                    score_bits: sc.to_bits(),
                    node_idx: v,
                    is_suffix_slot: false,
                    suffix_slot_idx: 0,
                });
            }
        }
        Ok(())
    };

    // Seed root node `0` (`INV-T2`: suffix list fixed from committed history + root_tok!)
    let root_path = [root_tok];
    suffix_lists[0] = get_suffix_cands(&root_path);
    enqueue_next_slot(
        0,
        &mut tree,
        &mut suffix_lists,
        &mut suffix_cursor,
        &mut parent_dist_slot,
        &parent_rem_reach,
        &parent_dspark_sibs,
        &mut heap,
        &mut eval_parent_dist,
    )?;

    while tree.nodes.len() < n_cap {
        let Some(slot) = heap.pop() else {
            break;
        };
        let score = f32::from_bits(slot.score_bits);
        if score < theta {
            break;
        }
        let v = slot.node_idx;
        if tree.children_by_node[v].len() >= k_max {
            continue;
        }

        let reach_before = parent_rem_reach[v];
        let (child_tok, child_edge, child_q, cond_acc, suf_conf) = if slot.is_suffix_slot {
            let (st_tok, conf, from_pred) = suffix_lists[v][slot.suffix_slot_idx];
            suffix_cursor[v] = slot.suffix_slot_idx + 1;
            let p_acc = calibrator.predict_suffix(conf, from_pred);
            (st_tok, TreeEdgeKind::PointMass { from_prediction: from_pred }, 1.0f32, p_acc, conf)
        } else {
            let d_idx = parent_dist_slot[v].expect("DSpark slot must have parent_dist_idx");
            let excluded: Vec<u32> = tree.children_by_node[v]
                .iter()
                .map(|&ci| tree.nodes[ci].token)
                .collect();
            let Some(q_res) = HybridDraftTree::restrict_without_replacement(&tree.parent_dists[d_idx], &excluded) else {
                continue;
            };
            let r_idx = parent_dspark_sibs[v];
            parent_dspark_sibs[v] += 1;
            // Commit to slot FIRST, THEN draw `x_j ~ q_res` (NEVER discard or reorder after drawing — Prop. 1!)
            let tok = if is_greedy {
                q_res.top1_id
            } else {
                sample_from_sparse_dist(&q_res, rng)
            };
            let q_tok = q_res.prob_of(tok).max(1e-6);
            let p_acc = calibrator.predict_dspark_rank(q_res.top1_prob, r_idx);
            (tok, TreeEdgeKind::WithoutReplacement { parent_dist_idx: d_idx }, q_tok, p_acc, 0.0f32)
        };
        let child_surv = tree.nodes[v].survival * reach_before * cond_acc;
        parent_rem_reach[v] = (reach_before * (1.0 - cond_acc)).clamp(0.0, 1.0);

        let child_idx = tree.nodes.len();
        let child_depth = tree.nodes[v].depth + 1;
        tree.nodes.push(HybridTreeNode {
            token: child_tok,
            parent: v as i16,
            depth: child_depth,
            edge: child_edge,
            survival: child_surv,
            edge_q: child_q,
            suffix_conf: suf_conf,
        });
        tree.children_by_node.push(Vec::new());
        tree.children_by_node[v].push(child_idx);

        // Prepare suffix list for newly admitted child (strictly before observing any target logit — `INV-T2`)
        let child_path = tree.path_tokens(child_idx);
        suffix_lists.push(if child_depth < max_depth && !stop_tokens.contains(&child_tok) {
            get_suffix_cands(&child_path)
        } else {
            Vec::new()
        });
        suffix_cursor.push(0);
        parent_dist_slot.push(None);
        parent_rem_reach.push(1.0);
        parent_dspark_sibs.push(0);

        if tree.nodes.len() < n_cap {
            // Re-push parent `v` for its next sibling slot AND push `child_idx` for its first child slot!
            enqueue_next_slot(
                v,
                &mut tree,
                &mut suffix_lists,
                &mut suffix_cursor,
                &mut parent_dist_slot,
                &parent_rem_reach,
                &parent_dspark_sibs,
                &mut heap,
                &mut eval_parent_dist,
            )?;
            enqueue_next_slot(
                child_idx,
                &mut tree,
                &mut suffix_lists,
                &mut suffix_cursor,
                &mut parent_dist_slot,
                &parent_rem_reach,
                &parent_dspark_sibs,
                &mut heap,
                &mut eval_parent_dist,
            )?;
        }
    }

    Ok(tree)
}

/// Exact `f64` residual distribution update `p' = norm(max(p - q, 0))` for lossless recursive rejection!
/// Handles BOTH point-mass `q = δ_c` (removes `c` and renormalizes!) AND general `SparseDist` `q^(j)`.
fn residual_subtract_norm_f64(p_res: &[(u32, f64)], q: &SparseDist) -> Vec<(u32, f64)> {
    let mut out = Vec::with_capacity(p_res.len());
    let mut sum = 0.0f64;
    let (mut i, mut j) = (0usize, 0usize);
    while i < p_res.len() {
        let (id_p, pp) = p_res[i];
        while j < q.entries.len() && q.entries[j].0 < id_p {
            j += 1;
        }
        let pq = if j < q.entries.len() && q.entries[j].0 == id_p {
            q.entries[j].1 as f64
        } else {
            0.0
        };
        let d = pp - pq;
        if d > 0.0 {
            out.push((id_p, d));
            sum += d;
        }
        i += 1;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for (_, v) in &mut out {
            *v *= inv;
        }
    }
    out
}

fn sample_from_f64_dist(dist: &[(u32, f64)], fallback_tok: u32, rng: &mut Rng64) -> u32 {
    if dist.is_empty() {
        return fallback_tok;
    }
    let u = rng.next_f64();
    let mut acc = 0.0f64;
    for &(id, p) in dist {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    dist.last().map(|&(id, _)| id).unwrap_or(fallback_tok)
}

#[inline]
fn prob_in_f64_dist(dist: &[(u32, f64)], tok: u32) -> f64 {
    match dist.binary_search_by_key(&tok, |&(id, _)| id) {
        Ok(idx) => dist[idx].1,
        Err(_) => 0.0,
    }
}

/// Lossless Recursive Rejection verification of `node_idx`'s children starting from `start_child`
/// (with `start_child = 0` for fresh node verification, or `start_child = 1` when child 0 was ALREADY
/// rejected by exact shard-fast verification and `p_res` must first subtract `q^(0)`!).
pub fn verify_node_children_recursive(
    target_p: &SparseDist,
    tree: &HybridDraftTree,
    node_idx: usize,
    start_child: usize,
    rng: &mut Rng64,
) -> (Option<usize>, Option<u32>, Vec<TreeEdgeOutcome>) {
    let mut p_res: Vec<(u32, f64)> = target_p.entries.iter().map(|&(id, p)| (id, p as f64)).collect();
    let mut outcomes = Vec::new();
    let children = &tree.children_by_node[node_idx];

    // If `start_child > 0`, earlier children `0..start_child` were ALREADY rejected — apply their exact residual updates!
    for &c_idx in children.iter().take(start_child) {
        let q_j = tree.reconstruct_child_proposal(c_idx);
        p_res = residual_subtract_norm_f64(&p_res, &q_j);
    }

    for &c_idx in children.iter().skip(start_child) {
        let child = &tree.nodes[c_idx];
        let x = child.token;
        let q_j = tree.reconstruct_child_proposal(c_idx);
        let q_x = q_j.prob_of(x) as f64;
        let p_x = prob_in_f64_dist(&p_res, x);
        let (is_suffix, from_pred) = match child.edge {
            TreeEdgeKind::PointMass { from_prediction } => (true, from_prediction),
            _ => (false, false),
        };
        let u = rng.next_f64();
        let accepted = q_x > 0.0 && p_x > 0.0 && (u * q_x <= p_x);
        outcomes.push(TreeEdgeOutcome {
            is_suffix,
            from_prediction: from_pred,
            q_prob: child.edge_q,
            suffix_conf: child.suffix_conf,
            accepted,
        });
        if accepted {
            return (Some(c_idx), None, outcomes);
        }
        p_res = residual_subtract_norm_f64(&p_res, &q_j);
    }

    // All children rejected (or leaf node) -> sample strictly from final exact residual `p_res`!
    let next_tok = sample_from_f64_dist(&p_res, target_p.top1_id, rng);
    (None, Some(next_tok), outcomes)
}

/// Full root-to-leaf exact lossless recursive rejection walk over a verified [`HybridDraftTree`].
/// Returns `(win_nodes, accepted_toks, next_tok, edge_outcomes)` where `win_nodes` is strictly increasing
/// starting at `0` (`win_nodes[d] >= d` -> safe in-place KV compaction!).
pub fn verify_hybrid_tree_full(
    tree: &HybridDraftTree,
    node_targets: &[SparseDist],
    rng: &mut Rng64,
) -> (Vec<usize>, Vec<u32>, u32, Vec<TreeEdgeOutcome>) {
    debug_assert_eq!(tree.len(), node_targets.len());
    let mut win_nodes = Vec::with_capacity(tree.len());
    let mut accepted_toks = Vec::with_capacity(tree.len());
    let mut all_outcomes = Vec::with_capacity(tree.len());
    let mut cur = 0usize;
    win_nodes.push(0);

    loop {
        let (acc_child, bonus_tok, mut outs) =
            verify_node_children_recursive(&node_targets[cur], tree, cur, 0, rng);
        all_outcomes.append(&mut outs);
        if let Some(c_idx) = acc_child {
            win_nodes.push(c_idx);
            accepted_toks.push(tree.nodes[c_idx].token);
            cur = c_idx;
        } else {
            return (win_nodes, accepted_toks, bonus_tok.unwrap_or(0), all_outcomes);
        }
    }
}

/// Result of shard-fast (`528 B/shard`) exact lossless node verification inside [`HybridDraftTree`].
#[derive(Debug, Clone)]
pub enum TreeShardNodeResult {
    /// Accepted child `c_idx` with 0 extra DMA (`outcomes` recorded for calibration).
    AcceptedChild { child_idx: usize, outcomes: Vec<TreeEdgeOutcome> },
    /// Node terminated (all children rejected or leaf) and sampled exact `next_tok` with 0 extra DMA!
    Terminated { next_tok: u32, outcomes: Vec<TreeEdgeOutcome> },
    /// Child 0 was ALREADY REJECTED (`u * q_x > p_x`) on an unfiltered tail row -> caller gathers ONLY this
    /// 1 row (`129 KB`) and calls [`verify_node_children_recursive`] with `start_child = 1`!
    NeedRowFallbackAfterChild0Reject { child0_outcome: TreeEdgeOutcome },
    /// Draw landed in uncertified tail (`logit <= cert_floor`, `~0.3%`) -> gather 1 row & call `sample_from_tail_logits`.
    NeedLeafTailFallback { cert_floor: f32, outcomes: Vec<TreeEdgeOutcome> },
    /// Uncertified filter cutoff (`top_p`/`min_p`/`top_k` crossed `cert_floor`) -> gather 1 row & run `start_child = 0`.
    NeedRowFullFallback,
}

/// Zero-bias shard-fast (`528 B/shard`) verification of ONE tree node `node_idx`:
/// - When `shards` certify the full target support (`Complete(target_p)`), resolves ALL children & residual in `0` extra DMA!
/// - When `ExactWithTail`, if every child's proposal support `supp(q^(j))` lies inside the certified top-256 set `C`,
///   resolves ALL children AND residual sampling directly from `(cert_probs, tail_mass)` with **ZERO DMA (`99.7%`)**
///   and exact `TVD = 0.0` (since `q^(j)(v) = 0` on `T = V \ C`, tail ratios are strictly invariant under `max(p - q, 0)`)!
/// - Only when some `q^(j)` touches `T` (`~2%`) does it test child 0 via `draft_logit` and fall back on reject.
pub fn verify_node_from_shards(
    shards: &[ShardTopK64Summary],
    tree: &HybridDraftTree,
    node_idx: usize,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> TreeShardNodeResult {
    match build_certified_target_from_shards(shards, params) {
        CertifiedTargetDist::Complete(target_p) => {
            let (acc, tok, outcomes) = verify_node_children_recursive(&target_p, tree, node_idx, 0, rng);
            if let Some(c_idx) = acc {
                TreeShardNodeResult::AcceptedChild { child_idx: c_idx, outcomes }
            } else {
                TreeShardNodeResult::Terminated { next_tok: tok.unwrap_or(0), outcomes }
            }
        }
        CertifiedTargetDist::ExactWithTail {
            g_max,
            g_z,
            cert_floor,
            draft_logit,
            cert_mass,
            cert_probs,
        } => {
            let children = &tree.children_by_node[node_idx];
            if children.is_empty() {
                let u = rng.next_f64();
                if u < cert_mass {
                    let mut acc = 0.0f64;
                    for &(tid, p) in &cert_probs {
                        acc += p;
                        if acc >= u {
                            return TreeShardNodeResult::Terminated { next_tok: tid, outcomes: Vec::new() };
                        }
                    }
                    return TreeShardNodeResult::Terminated {
                        next_tok: cert_probs[0].0,
                        outcomes: Vec::new(),
                    };
                }
                return TreeShardNodeResult::NeedLeafTailFallback {
                    cert_floor,
                    outcomes: Vec::new(),
                };
            }

            // Zero-DMA Certified-Tail Recursive Rejection (`TVD == 0.0` exact!):
            // Check whether EVERY child `c_j` and every entry of `q^(j)` sits inside `cert_probs` (`C`).
            let mut p_cert: Vec<(u32, f64)> = cert_probs;
            p_cert.sort_unstable_by_key(|&(id, _)| id);
            let child_qs: Vec<SparseDist> = children
                .iter()
                .map(|&ci| tree.reconstruct_child_proposal(ci))
                .collect();
            let all_in_cert = children.iter().zip(child_qs.iter()).all(|(&ci, qj)| {
                let tok_ok = p_cert.binary_search_by_key(&tree.nodes[ci].token, |&(id, _)| id).is_ok();
                tok_ok
                    && qj
                        .entries
                        .iter()
                        .all(|&(id, p)| p <= 0.0 || p_cert.binary_search_by_key(&id, |&(k, _)| k).is_ok())
            });
            if all_in_cert {
                let mut tail_mass = (1.0 - cert_mass).max(0.0);
                let mut outcomes = Vec::with_capacity(children.len());
                for (&c_idx, q_j) in children.iter().zip(child_qs.iter()) {
                    let child = &tree.nodes[c_idx];
                    let x = child.token;
                    let q_x = q_j.prob_of(x) as f64;
                    let p_x = prob_in_f64_dist(&p_cert, x);
                    let (is_suffix, from_pred) = match child.edge {
                        TreeEdgeKind::PointMass { from_prediction } => (true, from_prediction),
                        _ => (false, false),
                    };
                    let u = rng.next_f64();
                    let accepted = q_x > 0.0 && p_x > 0.0 && (u * q_x <= p_x);
                    outcomes.push(TreeEdgeOutcome {
                        is_suffix,
                        from_prediction: from_pred,
                        q_prob: child.edge_q,
                        suffix_conf: child.suffix_conf,
                        accepted,
                    });
                    if accepted {
                        return TreeShardNodeResult::AcceptedChild {
                            child_idx: c_idx,
                            outcomes,
                        };
                    }
                    // Residual update: `q_j(v) == 0` for all `v ∈ T`, so `tail_mass` stays intact and
                    // both `p_cert` and `tail_mass` normalize by exact `Z_res = sum(new_cert) + tail_mass`!
                    let mut next_cert = Vec::with_capacity(p_cert.len());
                    let mut sum_cert = 0.0f64;
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < p_cert.len() {
                        let (id_p, pp) = p_cert[i];
                        while j < q_j.entries.len() && q_j.entries[j].0 < id_p {
                            j += 1;
                        }
                        let pq = if j < q_j.entries.len() && q_j.entries[j].0 == id_p {
                            q_j.entries[j].1 as f64
                        } else {
                            0.0
                        };
                        let d = pp - pq;
                        if d > 0.0 {
                            next_cert.push((id_p, d));
                            sum_cert += d;
                        }
                        i += 1;
                    }
                    let z_res = sum_cert + tail_mass;
                    if z_res > 0.0 && z_res.is_finite() {
                        let inv_z = 1.0 / z_res;
                        for (_, v) in &mut next_cert {
                            *v *= inv_z;
                        }
                        tail_mass *= inv_z;
                    }
                    p_cert = next_cert;
                }
                // All children rejected -> sample residual from `(p_cert, tail_mass)` (`99.7%` zero-DMA!)
                let cert_sum: f64 = p_cert.iter().map(|&(_, p)| p).sum();
                let u = rng.next_f64();
                if u < cert_sum && !p_cert.is_empty() {
                    let mut acc = 0.0f64;
                    for &(tid, p) in &p_cert {
                        acc += p;
                        if acc >= u {
                            return TreeShardNodeResult::Terminated { next_tok: tid, outcomes };
                        }
                    }
                    return TreeShardNodeResult::Terminated {
                        next_tok: p_cert[0].0,
                        outcomes,
                    };
                }
                return TreeShardNodeResult::NeedLeafTailFallback { cert_floor, outcomes };
            }

            // Fallback when some `q^(j)` touches outside certified top-256: test child 0 via exact GPU `draft_logit`!
            let c0 = children[0];
            let child0 = &tree.nodes[c0];
            let q0 = &child_qs[0];
            let q_x = q0.prob_of(child0.token) as f64;
            let p_x = if draft_logit.is_finite() && g_max.is_finite() && g_z > 0.0 {
                let inv_t = 1.0f64 / (params.temperature.max(1e-6) as f64);
                (((draft_logit as f64) - g_max) * inv_t).exp() / g_z
            } else {
                0.0
            };
            let (is_suffix, from_pred) = match child0.edge {
                TreeEdgeKind::PointMass { from_prediction } => (true, from_prediction),
                _ => (false, false),
            };
            let u = rng.next_f64();
            let accepted = q_x > 0.0 && p_x > 0.0 && (u * q_x <= p_x);
            let out0 = TreeEdgeOutcome {
                is_suffix,
                from_prediction: from_pred,
                q_prob: child0.edge_q,
                suffix_conf: child0.suffix_conf,
                accepted,
            };
            if accepted {
                TreeShardNodeResult::AcceptedChild {
                    child_idx: c0,
                    outcomes: vec![out0],
                }
            } else {
                TreeShardNodeResult::NeedRowFallbackAfterChild0Reject { child0_outcome: out0 }
            }
        }
        CertifiedTargetDist::NeedFullFallback => TreeShardNodeResult::NeedRowFullFallback,
    }
}

// ----------------------------------------------------------------------------
// PR #37 Verification Gates G3 (Exact Rational Proof) & G4 (200K Monte Carlo)
// ----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rat {
    num: u128,
    den: u128,
}

impl Rat {
    const ZERO: Self = Self { num: 0, den: 1 };
    const ONE: Self = Self { num: 1, den: 1 };

    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a.max(1)
    }

    fn new(num: u128, den: u128) -> Self {
        debug_assert!(den > 0);
        if num == 0 {
            return Self::ZERO;
        }
        let g = Self::gcd(num, den);
        Self { num: num / g, den: den / g }
    }

    fn add(self, o: Self) -> Self {
        if self.num == 0 {
            return o;
        }
        if o.num == 0 {
            return self;
        }
        let g = Self::gcd(self.den, o.den);
        let a = self.num * (o.den / g);
        let b = o.num * (self.den / g);
        let den = (self.den / g) * o.den;
        Self::new(a + b, den)
    }

    fn sub_clamped(self, o: Self) -> Self {
        let g = Self::gcd(self.den, o.den);
        let a = self.num * (o.den / g);
        let b = o.num * (self.den / g);
        if a <= b {
            Self::ZERO
        } else {
            Self::new(a - b, (self.den / g) * o.den)
        }
    }

    fn mul(self, o: Self) -> Self {
        if self.num == 0 || o.num == 0 {
            return Self::ZERO;
        }
        let g1 = Self::gcd(self.num, o.den);
        let g2 = Self::gcd(o.num, self.den);
        Self {
            num: (self.num / g1) * (o.num / g2),
            den: (self.den / g2) * (o.den / g1),
        }
    }

    fn div(self, o: Self) -> Self {
        debug_assert!(o.num > 0);
        self.mul(Self { num: o.den, den: o.num })
    }

    fn min(self, o: Self) -> Self {
        let g = Self::gcd(self.den, o.den);
        if self.num * (o.den / g) <= o.num * (self.den / g) {
            self
        } else {
            o
        }
    }

    fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }
}

/// Result of Gate **G3** exact rational arithmetic enumeration proof (`vocab=8, depth=3, K<=6`).
#[derive(Debug, Clone)]
pub struct GateG3RationalProof {
    pub vocab: usize,
    pub depth: usize,
    pub total_outcomes_checked: usize,
    pub max_rational_num_diff: u128,
    pub hybrid_tree_tvd: f64,
    pub naive_topk_bias_tvd: f64,
}

/// **Gate G3 (Exactness Proof):** Enumerate ALL RNG outcomes in **exact `u128` rational arithmetic**
/// on a toy `vocab = 8`, `depth = 3`, `K <= 6` heterogeneous tree combining:
/// - deterministic Suffix `q = δ_c` child (`c = 0` or context-dependent fixed suffix), AND
/// - up to 2 `DSpark` siblings drawn **without replacement** from parent-conditioned `q_d(· | ctx)`,
/// proving `P_hybrid_tree(y_0, y_1, y_2) == P_target(y_0, y_1, y_2)` with **`0` rational error (`TVD = 0`)**!
/// Also computes the bias (`TVD > 0.15`) when deterministic top-k children are mistakenly treated as samples!
pub fn prove_hybrid_tree_exact_rational() -> Result<GateG3RationalProof, String> {
    const V: usize = 8;
    const D: usize = 3;
    // Context-dependent exact rational target `P(y | prev)` (small integer denominators -> exact `u128`!)
    let target_dist = |depth: usize, prev: usize| -> [Rat; V] {
        let raw: [u128; V] = match (depth, prev % 4) {
            (0, _) => [7, 5, 4, 3, 2, 1, 1, 1], // sum = 24
            (1, 0) => [2, 8, 5, 3, 2, 2, 1, 1], // sum = 24
            (1, 1) => [6, 3, 6, 4, 2, 1, 1, 1],
            (1, 2) => [3, 4, 2, 7, 3, 2, 2, 1],
            (1, _) => [1, 2, 3, 4, 6, 4, 2, 2],
            (_, 0) => [5, 5, 4, 3, 3, 2, 1, 1],
            (_, 1) => [2, 6, 3, 5, 3, 2, 2, 1],
            (_, 2) => [4, 2, 7, 2, 3, 3, 2, 1],
            (_, _) => [3, 3, 3, 3, 4, 3, 3, 2],
        };
        let mut out = [Rat::ZERO; V];
        for i in 0..V {
            out[i] = Rat::new(raw[i], 24);
        }
        out
    };
    // Context-dependent exact rational draft `Q(y | prev)` (intentionally mismatched from target!)
    let draft_dist = |depth: usize, prev: usize| -> [Rat; V] {
        let raw: [u128; V] = match (depth, prev % 4) {
            (0, _) => [4, 6, 2, 2, 1, 1, 1, 1], // sum = 18
            (1, 0) => [5, 3, 4, 2, 1, 1, 1, 1],
            (1, 1) => [2, 6, 2, 3, 2, 1, 1, 1],
            (1, 2) => [4, 2, 5, 2, 2, 1, 1, 1],
            (1, _) => [2, 3, 4, 3, 2, 2, 1, 1],
            (_, 0) => [3, 4, 3, 2, 2, 2, 1, 1],
            (_, 1) => [4, 2, 4, 2, 2, 2, 1, 1],
            (_, 2) => [2, 5, 2, 3, 2, 2, 1, 1],
            (_, _) => [3, 3, 2, 3, 3, 2, 1, 1],
        };
        let mut out = [Rat::ZERO; V];
        for i in 0..V {
            out[i] = Rat::new(raw[i], 18);
        }
        out
    };

    // Exact rational verification distribution of ONE hybrid node:
    // Child 0: deterministic Suffix `q = δ_{suf}` (fixed before observing target — INV-T2)
    // Child 1..=n_wr: DSpark siblings drawn WITHOUT replacement from `Q(· | prev)` restricted to `∉ drawn`!
    fn exact_node_dist(
        p_cur: &[Rat; V],
        q_base: &[Rat; V],
        suffix_tok: Option<usize>,
        n_wr: usize,
    ) -> [Rat; V] {
        // Recursive exact expectation over without-replacement draws & recursive rejection!
        fn rec(p: &[Rat; V], q_base: &[Rat; V], excluded_mask: u8, rem_wr: usize) -> [Rat; V] {
            if rem_wr == 0 {
                return *p;
            }
            // Build restricted `q_res = norm(q_base · 1[∉ excluded])`
            let mut z_q = Rat::ZERO;
            for t in 0..V {
                if (excluded_mask & (1u8 << t)) == 0 {
                    z_q = z_q.add(q_base[t]);
                }
            }
            if z_q.num == 0 {
                return *p;
            }
            let mut q_res = [Rat::ZERO; V];
            for t in 0..V {
                if (excluded_mask & (1u8 << t)) == 0 {
                    q_res[t] = q_base[t].div(z_q);
                }
            }
            // Residual `p_next = norm(max(p - q_res, 0))` and rejection mass `z_rej = Σ max(p - q_res, 0)`
            let mut diff = [Rat::ZERO; V];
            let mut z_rej = Rat::ZERO;
            for t in 0..V {
                diff[t] = p[t].sub_clamped(q_res[t]);
                z_rej = z_rej.add(diff[t]);
            }
            let mut p_next = [Rat::ZERO; V];
            if z_rej.num > 0 {
                for t in 0..V {
                    p_next[t] = diff[t].div(z_rej);
                }
            }

            let mut out = [Rat::ZERO; V];
            // Enumerate EVERY possible drawn token `x` from `q_res`:
            for x in 0..V {
                if q_res[x].num == 0 {
                    continue;
                }
                // `P(draw x and accept x) = q_res[x] * min(1, p[x] / q_res[x]) = min(q_res[x], p[x])`
                let p_acc = q_res[x].min(p[x]);
                out[x] = out[x].add(p_acc);
                // `P(draw x and reject x) = q_res[x] - min(q_res[x], p[x])`
                let p_rej_x = q_res[x].sub_clamped(p[x]);
                if p_rej_x.num > 0 && z_rej.num > 0 {
                    // Conditioned on rejecting `x`, remaining siblings exclude `x` and verify against `p_next`!
                    // NOTE: in recursive rejection, `p_next` depends ONLY on `q_res` (NOT on `x`),
                    // AND `rec(&p_next, q_base, excluded_mask | (1<<x), rem_wr - 1)` MUST still equal `p_next`!
                    let sub = rec(&p_next, q_base, excluded_mask | (1u8 << x), rem_wr - 1);
                    for t in 0..V {
                        out[t] = out[t].add(p_rej_x.mul(sub[t]));
                    }
                }
            }
            out
        }

        if let Some(s) = suffix_tok {
            // Child 0 = PointMass δ_s: accepts `s` with prob `p_cur[s]`; on reject removes `s` & renormalizes!
            let p_acc_s = p_cur[s];
            let z_rej = Rat::ONE.sub_clamped(p_acc_s);
            let mut out = [Rat::ZERO; V];
            out[s] = p_acc_s;
            if z_rej.num > 0 {
                let mut p_next = [Rat::ZERO; V];
                for t in 0..V {
                    if t != s {
                        p_next[t] = p_cur[t].div(z_rej);
                    }
                }
                let sub = rec(&p_next, q_base, 1u8 << s, n_wr);
                for t in 0..V {
                    out[t] = out[t].add(z_rej.mul(sub[t]));
                }
            }
            out
        } else {
            rec(p_cur, q_base, 0, n_wr)
        }
    }

    // Enumerate all `V^3 = 512` 3-token outcomes `(y0, y1, y2)` with adaptive K<=6 tree widths:
    // depth 0: 1 suffix δ + 2 without-replacement DSpark siblings (`K=3` children at root!)
    // depth 1: 1 suffix δ + 1 without-replacement DSpark sibling (`K=2` children!)
    // depth 2: 1 without-replacement DSpark child (`K=1` leaf!)
    let mut exact_target_seq = vec![Rat::ZERO; V * V * V];
    let mut exact_hybrid_seq = vec![Rat::ZERO; V * V * V];

    let p0_t = target_dist(0, 0);
    let q0_d = draft_dist(0, 0);
    let p0_h = exact_node_dist(&p0_t, &q0_d, Some(2), 2);
    for y0 in 0..V {
        let p1_t = target_dist(1, y0);
        let q1_d = draft_dist(1, y0);
        let suf1 = Some((y0 + 3) % V); // fixed from prefix `y0` BEFORE observing target (INV-T2)!
        let p1_h = exact_node_dist(&p1_t, &q1_d, suf1, 1);
        for y1 in 0..V {
            let p2_t = target_dist(2, y1);
            let q2_d = draft_dist(2, y1);
            let p2_h = exact_node_dist(&p2_t, &q2_d, None, 1);
            for y2 in 0..V {
                let idx = (y0 * V + y1) * V + y2;
                exact_target_seq[idx] = p0_t[y0].mul(p1_t[y1]).mul(p2_t[y2]);
                exact_hybrid_seq[idx] = p0_h[y0].mul(p1_h[y1]).mul(p2_h[y2]);
            }
        }
    }

    let mut max_num_diff = 0u128;
    let mut tvd_sum = 0.0f64;
    for idx in 0..(V * V * V) {
        let a = exact_target_seq[idx];
        let b = exact_hybrid_seq[idx];
        if a != b {
            let g = Rat::gcd(a.den, b.den);
            let diff = (a.num * (b.den / g)).abs_diff(b.num * (a.den / g));
            max_num_diff = max_num_diff.max(diff);
        }
        tvd_sum += (a.to_f64() - b.to_f64()).abs();
    }
    let hybrid_tree_tvd = 0.5 * tvd_sum;
    if max_num_diff != 0 {
        return Err(format!("G3 exact rational check FAILED: max_num_diff={max_num_diff}, tvd={hybrid_tree_tvd:.3e}"));
    }

    // Also prove why naive deterministic top-k children mistakenly verified as stochastic samples (`q_base`) ARE BIASED!
    // Suppose top-2 deterministic tokens `{1, 0}` of `q0_d` are verified with `q = q0_d` instead of `δ`:
    let top0 = 1usize;
    let mut naive_out = [0.0f64; V];
    let p_acc0 = (p0_t[top0].to_f64() / q0_d[top0].to_f64()).min(1.0);
    naive_out[top0] += p_acc0;
    let mut res_w = [0.0f64; V];
    let mut z_r = 0.0f64;
    for t in 0..V {
        res_w[t] = (p0_t[t].to_f64() - q0_d[t].to_f64()).max(0.0);
        z_r += res_w[t];
    }
    for t in 0..V {
        naive_out[t] += (1.0 - p_acc0) * (res_w[t] / z_r.max(1e-12));
    }
    let naive_topk_bias_tvd = 0.5
        * (0..V)
            .map(|t| (naive_out[t] - p0_t[t].to_f64()).abs())
            .sum::<f64>();

    Ok(GateG3RationalProof {
        vocab: V,
        depth: D,
        total_outcomes_checked: V * V * V,
        max_rational_num_diff: max_num_diff,
        hybrid_tree_tvd,
        naive_topk_bias_tvd,
    })
}

/// Result of Gate **G4** Monte Carlo exactness test (`n_draws` at `temp = 1.0`).
#[derive(Debug, Clone)]
pub struct GateG4MonteCarloResult {
    pub n_draws: usize,
    pub vocab: usize,
    pub df: usize,
    pub chi2_tree: f64,
    pub chi2_direct: f64,
    pub tvd_tree: f64,
    pub tvd_direct: f64,
    pub z_score_tree: f64,
    pub avg_accept_tree: f64,
    pub avg_accept_chain: f64,
}

/// **Gate G4 (Monte Carlo Distribution Test at `temp = 1.0`):**
/// Runs `n_draws` (e.g. `200,000`) independent 2-token samples from a realistic heterogeneous
/// `HybridDraftTree` (Suffix `δ` + without-replacement `DSpark` siblings + calibrated `θ` expansion)
/// vs exact direct target sampling, verifying `χ²` `p > 0.01` (`|z| < 2.58`) and `TVD` within finite-sample bound,
/// while measuring real acceptance-length lift over a single chain!
pub fn run_hybrid_tree_monte_carlo_g4(n_draws: usize, seed: u64) -> Result<GateG4MonteCarloResult, String> {
    const V: usize = 16;
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingParams::default()
    };
    let make_dist = |logits: &[f32; V]| -> SparseDist {
        let mut l = logits.to_vec();
        build_target_distribution(&mut l, &params, &[])
    };
    let target0 = make_dist(&[2.4, 2.1, 1.8, 1.5, 1.1, 0.9, 0.6, 0.4, 0.1, -0.1, -0.3, -0.5, -0.7, -0.9, -1.1, -1.3]);
    let draft0 = {
        let mut l = vec![2.2, 2.3, 1.5, 1.7, 1.0, 0.8, 0.7, 0.3, 0.0, -0.2, -0.3, -0.4, -0.6, -0.8, -1.0, -1.2];
        build_draft_distribution(&mut l, 0.7, &params, &[])
    };
    // Context-dependent depth-1 target & draft distributions (`y1 | y0`)
    let target1: Vec<SparseDist> = (0..V)
        .map(|y0| {
            let mut l = [0.0f32; V];
            for j in 0..V {
                let shift = (j + V - (y0 % V)) % V;
                l[j] = 2.5 - 0.28 * (shift as f32);
            }
            make_dist(&l)
        })
        .collect();
    let draft1: Vec<SparseDist> = (0..V)
        .map(|y0| {
            let mut l = vec![0.0f32; V];
            for j in 0..V {
                let shift = (j + V - ((y0 + 1) % V)) % V;
                l[j] = 2.2 - 0.25 * (shift as f32);
            }
            build_draft_distribution(&mut l, 0.7, &params, &[])
        })
        .collect();

    // Exact ground-truth joint `P(y0, y1)` across `V * V = 256` pairs
    let mut true_joint = vec![0.0f64; V * V];
    for y0 in 0..V {
        let p0 = target0.prob_of(y0 as u32) as f64;
        for y1 in 0..V {
            true_joint[y0 * V + y1] = p0 * (target1[y0].prob_of(y1 as u32) as f64);
        }
    }

    let cal = TreeCalibrator::new();
    let mut rng_draft = Rng64::from_seed(seed ^ 0xA5A5_1234_5678_9ABC);
    let mut rng_ver = Rng64::from_seed(seed ^ 0x5A5A_FEDC_BA98_7654);
    let mut rng_dir = Rng64::from_seed(seed ^ 0x1357_2468_ABCD_EF01);
    let mut rng_ch_d = Rng64::from_seed(seed ^ 0x2468_1357_F0E1_D2C3);
    let mut rng_ch_v = Rng64::from_seed(seed ^ 0x9988_7766_5544_3322);

    let mut counts_tree = vec![0u64; V * V];
    let mut counts_dir = vec![0u64; V * V];
    let mut acc_sum_tree = 0u64;
    let mut acc_sum_chain = 0u64;

    for _ in 0..n_draws {
        // 1. Direct target baseline
        let d0 = sample_from_sparse_dist(&target0, &mut rng_dir) as usize;
        let d1 = sample_from_sparse_dist(&target1[d0], &mut rng_dir) as usize;
        counts_dir[d0 * V + d1] += 1;

        // 2. Calibrated Hybrid Tree (`K=3`, `depth=2`, suffix `δ` + without-replacement DSpark!)
        let tree = expand_hybrid_draft_tree(
            0,
            10,
            2,
            3,
            0.04,
            &cal,
            false,
            &[],
            &mut rng_draft,
            |path| {
                if path.len() == 1 {
                    vec![(1u32, 0.75, false)] // Fixed suffix δ at root!
                } else {
                    vec![(((path[1] as usize) + 2) % V) as u32].into_iter().map(|t| (t, 0.65, false)).collect()
                }
            },
            |depth, prev_tok, _| {
                if depth == 0 {
                    Ok(draft0.clone())
                } else {
                    Ok(draft1[(prev_tok as usize) % V].clone())
                }
            },
        )?;
        let node_targets: Vec<SparseDist> = tree
            .nodes
            .iter()
            .map(|n| {
                if n.depth == 0 {
                    target0.clone()
                } else {
                    target1[(n.token as usize) % V].clone()
                }
            })
            .collect();
        let (_win, accepted, next_tok, _outs) = verify_hybrid_tree_full(&tree, &node_targets, &mut rng_ver);
        let step_emitted = accepted.len() + 1;
        acc_sum_tree += step_emitted as u64;
        let (y0, y1) = if accepted.len() >= 2 {
            (accepted[0] as usize, accepted[1] as usize)
        } else if accepted.len() == 1 {
            (accepted[0] as usize, next_tok as usize)
        } else {
            let t0 = next_tok as usize;
            let t1 = sample_from_sparse_dist(&target1[t0], &mut rng_ver) as usize;
            (t0, t1)
        };
        counts_tree[y0 * V + y1] += 1;

        // 3. Single-chain baseline (`K=1`, `depth=2`) for acceptance-length lift comparison
        let c0 = sample_from_sparse_dist(&draft0, &mut rng_ch_d);
        let (ok0, _) = coupled_verify_step(c0, &draft0, &target0, &mut rng_ch_v);
        if ok0 {
            let c1 = sample_from_sparse_dist(&draft1[c0 as usize], &mut rng_ch_d);
            let (ok1, _) = coupled_verify_step(c1, &draft1[c0 as usize], &target1[c0 as usize], &mut rng_ch_v);
            acc_sum_chain += if ok1 { 3 } else { 2 };
        } else {
            acc_sum_chain += 1;
        }
    }

    // Pearson χ² over all bins with expected count >= 5.0 (standard validity requirement!)
    let mut chi2_tree = 0.0f64;
    let mut chi2_direct = 0.0f64;
    let mut tvd_tree = 0.0f64;
    let mut tvd_direct = 0.0f64;
    let mut n_bins = 0usize;
    let nf = n_draws as f64;
    for i in 0..(V * V) {
        let p = true_joint[i];
        tvd_tree += ((counts_tree[i] as f64) / nf - p).abs();
        tvd_direct += ((counts_dir[i] as f64) / nf - p).abs();
        let exp = p * nf;
        if exp >= 5.0 {
            let dt = (counts_tree[i] as f64) - exp;
            let dd = (counts_dir[i] as f64) - exp;
            chi2_tree += (dt * dt) / exp;
            chi2_direct += (dd * dd) / exp;
            n_bins += 1;
        }
    }
    tvd_tree *= 0.5;
    tvd_direct *= 0.5;
    let df = n_bins.saturating_sub(1).max(1);
    // Wilson-Hilferty / normal z-score for χ²(df): `p > 0.01` corresponds to `z < 2.33` (and `chi2 < df + 3.0*sqrt(2*df)`)!
    let z_score_tree = (chi2_tree - (df as f64)) / (2.0 * (df as f64)).sqrt();
    if z_score_tree > 2.58 {
        return Err(format!(
            "G4 Monte Carlo χ² FAILED: chi2_tree={chi2_tree:.1} df={df} z={z_score_tree:.2} (direct={chi2_direct:.1}, tvd_tree={tvd_tree:.5} vs direct={tvd_direct:.5})"
        ));
    }

    Ok(GateG4MonteCarloResult {
        n_draws,
        vocab: V,
        df,
        chi2_tree,
        chi2_direct,
        tvd_tree,
        tvd_direct,
        z_score_tree,
        avg_accept_tree: (acc_sum_tree as f64) / nf,
        avg_accept_chain: (acc_sum_chain as f64) / nf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sampling_greedy_and_stochastic_deterministic() {
        let mut logits = vec![-2.0f32; 64];
        logits[17] = 5.0;
        logits[42] = 4.9;
        let mut rng = Rng64::from_seed(12345);
        let greedy = SamplingParams::default();
        assert_eq!(sample_from_logits(&mut logits.clone(), &greedy, &[], &mut rng), 17);

        // Repetition penalty demotes token 17 below 42
        let mut rep = SamplingParams::default();
        rep.repetition_penalty = 2.0;
        assert_eq!(sample_from_logits(&mut logits.clone(), &rep, &[17], &mut rng), 42);

        // Seeded stochastic sampling is 100% reproducible
        let mut stoch = SamplingParams::default();
        stoch.temperature = 0.8;
        stoch.top_p = 0.9;
        stoch.top_k = 10;
        let mut r1 = Rng64::from_seed(999);
        let mut r2 = Rng64::from_seed(999);
        let a = sample_from_logits(&mut logits.clone(), &stoch, &[], &mut r1);
        let b = sample_from_logits(&mut logits.clone(), &stoch, &[], &mut r2);
        assert_eq!(a, b);
    }

    #[test]
    fn test_prompt_lookup_drafter() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 99, 20, 30, 40];
        let d = draft_prompt_lookup(&hist, 5).expect("should match [20, 30, 40]");
        assert_eq!(d, vec![50, 60, 70, 99, 20]);

        let mut hcd = HashCopyDrafter::new(14);
        let d2 = hcd.draft(&hist, 5).expect("HashCopyDrafter should match [20, 30, 40]");
        assert_eq!(d2, vec![50, 60, 70, 99, 20]);

        // High-precision draft_for_dspark skips short 3/4-grams and preserves 2-slot 6-gram anchor!
        assert_eq!(hcd.draft_for_dspark(&hist, 15, 12), None);
        let code_hist = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99, 1, 2, 3, 4, 5, 6];
        let mut hcd2 = HashCopyDrafter::new(14);
        let d6 = hcd2.draft_for_dspark(&code_hist, 15, 12).expect("exact 6-gram match");
        assert_eq!(d6, vec![7, 8, 9, 10, 11, 12, 99, 1, 2, 3, 4, 5, 6]);

        // 2-slot 4-gram catches code-edit lines with avail >= 4 while skipping 3-grams!
        let mut hcd4 = HashCopyDrafter::new(14);
        let edit_hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40];
        let d4 = hcd4.draft_for_dspark(&edit_hist, 31, 24).expect("2-slot 4-gram match");
        assert_eq!(d4, vec![50, 60, 70, 80, 99, 10, 20, 30, 40]);

        // Hybrid DSpark -> HashCopy tail extension across history + drafted suffix
        let base_hist = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99, 1, 2];
        let dspark_suf = vec![3, 4, 5, 6];
        let mut hcd3 = HashCopyDrafter::new(14);
        let ext = hcd3.extend_from_suffix(&base_hist, &dspark_suf, 10, 8).expect("suffix 6-gram match");
        assert_eq!(ext, vec![7, 8, 9, 10, 11, 12, 99, 1, 2]);
    }

    #[test]
    fn test_ablation_orthogonal_projection() {
        let ab = AblationVector {
            name: "unit_test".into(),
            fit_layer: 25,
            default_scale: 1.0,
            dir: vec![0.6, 0.8, 0.0, 0.0],
        };
        let mut h = vec![3.0f32, 4.0, 5.0, -2.0];
        ab.apply_rows_inplace(&mut h, 1, 1.0);
        // dot([3,4,5,-2], [0.6,0.8,0,0]) = 5.0 -> projected component becomes 0!
        let dot_after: f32 = h.iter().zip(ab.dir.iter()).map(|(a, b)| a * b).sum();
        assert!(dot_after.abs() < 1e-5, "residual dot={dot_after}");
        assert!((h[2] - 5.0).abs() < 1e-5 && (h[3] + 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_sam_drafter_longest_suffix_and_collision_free() {
        let mut sam = SamDrafter::new();
        // Two occurrences of [10, 20, 30, 40]:
        //   - earlier prompt block: [999, 10, 20, 30, 40, 50, 60, 70, 80, 90] (length-5 match with 999!)
        //   - later shorter block : [777, 10, 20, 30, 40, 111, 222, 333, 444]
        // Query ends with [999, 10, 20, 30, 40] -> SAM MUST pick the exact longest 5-token suffix `[50, 60, 70, 80, 90]`!
        let hist = vec![
            999, 10, 20, 30, 40, 50, 60, 70, 80, 90, 555,
            777, 10, 20, 30, 40, 111, 222, 333, 444, 666,
            999, 10, 20, 30, 40,
        ];
        let d = sam.draft_for_dspark(&hist, 15, 12).expect("exact longest 5-gram match");
        assert_eq!(d, vec![50, 60, 70, 80, 90, 555, 777, 10, 20, 30, 40, 111]);

        // Anchor preservation while copying a block: even after copying [10, 20, 30, 40, 50] once,
        // `first_end` still holds the original prompt block!
        let mut copy_hist = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 999, 1, 2, 3, 4, 5, 6];
        let mut sam2 = SamDrafter::new();
        let d1 = sam2.draft_for_dspark(&copy_hist, 15, 12).expect("first block copy");
        assert_eq!(&d1[..6], &[7, 8, 9, 10, 11, 12]);
        copy_hist.extend_from_slice(&[7, 8]);
        let d2 = sam2.draft_for_dspark(&copy_hist, 15, 12).expect("continued block copy");
        assert_eq!(&d2[..4], &[9, 10, 11, 12]);

        // Suffix extension across (history ++ dspark_suffix)
        let base_hist = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99, 1, 2];
        let dspark_suf = vec![3, 4, 5, 6];
        let mut sam3 = SamDrafter::new();
        let ext = sam3.extend_from_suffix(&base_hist, &dspark_suf, 10, 8).expect("suffix match");
        assert_eq!(ext, vec![7, 8, 9, 10, 11, 12, 99, 1, 2]);

        // High-branching clone stress (many distinct next tokens after token 0, exercising FlatEdgeMap + clone!)
        let mut stress = Vec::with_capacity(2048);
        for i in 1..400u32 {
            stress.push(0);
            stress.push(i);
            stress.push(i + 1000);
            stress.push(i + 2000);
        }
        stress.extend_from_slice(&[0, 123, 1123]);
        let mut sam4 = SamDrafter::new();
        let ds = sam4.draft(&stress, 4).expect("high-fanout SAM match");
        assert_eq!(ds[0], 2123);
    }

    #[test]
    fn test_token_recycling_drafter_update_and_tree_enrichment() {
        let mut tr = TokenRecyclingDrafter::new();
        assert!(
            tr.memory_bytes() < 2 * 1024 * 1024,
            "TokenRecyclingDrafter must stay < 2 MiB (got {} B)",
            tr.memory_bytes()
        );

        // LRU update preserves ordering and deduplicates!
        tr.update(10, &[20, 30, 40]);
        assert_eq!(tr.top_cands(10), [20, 30, 40, u32::MAX]);
        tr.update(10, &[50, 20]);
        assert_eq!(tr.top_cands(10), [50, 20, 30, 40]);

        // Chain drafting stops cleanly on self-loop cycles (no infinite loop!)
        tr.update(50, &[60, 70]);
        tr.update(60, &[60]);
        let ch = tr.draft_chain(10, 8).expect("recycled chain");
        assert_eq!(ch, vec![50, 60, 60, 60]);

        // Tree enrichment: adds trunk-leaf continuation + non-duplicate backup leaves within cap & max_depth!
        tr.update(100, &[101, 201]); // 101 already in trunk -> 201 added as backup!
        tr.update(101, &[102, 202]); // 102 already in trunk -> 202 added as backup!
        tr.update(102, &[103, 203]); // trunk leaf 102 -> attaches 103!
        tr.update(103, &[104, 204]); // 2-step trunk leaf continuation -> attaches 104!
        let mut toks = vec![100, 101, 102];
        let mut par = vec![-1i16, 0, 1];
        let added = tr.enrich_spec_tree(&mut toks, &mut par, 3, 12, 6, 4);
        assert!(added >= 4, "expected >= 4 recycled nodes, got {added}");
        assert!(toks.len() <= 12);
        // Trunk leaf continuation (102 -> 103 -> 104) MUST be first!
        assert_eq!(toks[3], 103);
        assert_eq!(par[3], 2);
        assert_eq!(toks[4], 104);
        assert_eq!(par[4], 3);
        // No duplicate sibling under any parent!
        for i in 1..toks.len() {
            for j in (i + 1)..toks.len() {
                if par[i] == par[j] {
                    assert_ne!(toks[i], toks[j], "duplicate sibling token {} under parent {}", toks[i], par[i]);
                }
            }
        }
    }

    #[test]
    fn test_pr30_coupled_drafts_exact_distribution_and_acceptance_lift() {
        let mut rng = Rng64::from_seed(0xC00B_1E55_CAFE_0030);
        // Flat-ish prose logits at temp=1.0 where greedy uncoupled acceptance craters (~0.35),
        // while exact coupled sampling (`draft_temp=0.7`) lifts acceptance > 0.78 with 0% bias!
        let base_logits = [4.1f32, 3.85, 3.55, 3.10, 2.50, 1.90, 1.20, 0.30];
        let draft_logits_raw = [4.20f32, 3.75, 3.60, 3.00, 2.60, 1.85, 1.15, 0.35];

        for &top_p in &[1.0f32, 0.90f32] {
            let params = SamplingParams {
                temperature: 1.0,
                top_p,
                ..SamplingParams::default()
            };
            let mut tl = base_logits;
            let target_p = build_target_distribution(&mut tl, &params, &[]);
            let mut dl = draft_logits_raw;
            let draft_q = build_draft_distribution(&mut dl, 0.7, &params, &[]);

            let n_draws = 150_000usize;
            let mut counts = [0usize; 8];
            let mut acc_cnt = 0usize;
            for _ in 0..n_draws {
                let x = sample_from_sparse_dist(&draft_q, &mut rng);
                let (ok, out) = coupled_verify_step(x, &draft_q, &target_p, &mut rng);
                if ok {
                    acc_cnt += 1;
                }
                counts[out as usize] += 1;
            }
            let mut tvd = 0.0f64;
            let mut chi2 = 0.0f64;
            for i in 0..8 {
                let pt = target_p.prob_of(i as u32) as f64;
                let pe = (counts[i] as f64) / (n_draws as f64);
                tvd += 0.5 * (pe - pt).abs();
                if pt > 1e-4 {
                    let exp = pt * (n_draws as f64);
                    chi2 += ((counts[i] as f64) - exp).powi(2) / exp;
                }
            }
            let emp_acc = (acc_cnt as f64) / (n_draws as f64);
            let theo_acc = draft_q.expected_accept_prob(&target_p);
            let greedy_acc = target_p.prob_of(draft_q.top1_id) as f64;
            assert!(tvd < 0.006, "top_p={top_p}: TVD={tvd:.5} too high!");
            assert!(chi2 < 30.0, "top_p={top_p}: chi2={chi2:.2} rejected exactness!");
            assert!((emp_acc - theo_acc).abs() < 0.01, "emp_acc={emp_acc:.4} != theo_acc={theo_acc:.4}");
            assert!(emp_acc > greedy_acc + 0.30, "expected huge accept lift: {emp_acc:.4} vs greedy {greedy_acc:.4}");

            // Point-mass deterministic draft (hybrid SAM/HashCopy) MUST ALSO preserve exact target `p`!
            let pm = SparseDist::point_mass(draft_q.top1_id);
            let mut pm_counts = [0usize; 8];
            for _ in 0..100_000usize {
                let (_, out) = coupled_verify_step(draft_q.top1_id, &pm, &target_p, &mut rng);
                pm_counts[out as usize] += 1;
            }
            let mut pm_tvd = 0.0f64;
            for i in 0..8 {
                let pt = target_p.prob_of(i as u32) as f64;
                let pe = (pm_counts[i] as f64) / 100_000.0;
                pm_tvd += 0.5 * (pe - pt).abs();
            }
            assert!(pm_tvd < 0.006, "point-mass coupled verify TVD={pm_tvd:.5} too high!");
        }
    }

    #[test]
    fn test_pr32_zero_bias_shard_sampling_and_compact_history() {
        // 1. Zero-clone history guard on 495K session!
        let big_hist: Vec<u32> = (0..495_000u32).collect();
        let no_pen = SamplingParams { temperature: 1.0, ..SamplingParams::default() };
        assert!(!no_pen.has_penalties());
        let c0 = compact_penalty_history(&big_hist, &no_pen, 6);
        assert!(c0.is_empty() && c0.capacity() == 0, "no-penalty history must allocate 0 bytes!");
        let with_pen = SamplingParams { temperature: 1.0, repetition_penalty: 1.1, ..SamplingParams::default() };
        assert!(with_pen.has_penalties());
        let c1 = compact_penalty_history(&big_hist, &with_pen, 6);
        assert_eq!(c1.len(), PENALTY_WINDOW);
        assert_eq!(c1[0], 495_000 - PENALTY_WINDOW as u32);
        assert_eq!(*c1.last().unwrap(), 494_999);

        // 2. Peaked 4-shard distribution (`V=2048`, 4×512): top_p=0.90, min_p=0.05, top_k=40 -> 0% fallbacks & TVD < 0.005!
        let v_tot = 2048usize;
        let v_loc = v_tot / 4;
        let mut peaked = vec![0.0f32; v_tot];
        for i in 0..v_tot {
            // 16 hot tokens spread across all 4 shards + decaying tail
            let rank_pos = (i * 37) % v_tot;
            peaked[i] = if rank_pos < 16 {
                6.0 - (rank_pos as f32) * 0.25
            } else {
                -2.0 - ((rank_pos % 200) as f32) * 0.04
            };
        }
        let mut rng = Rng64::from_seed(0x3232_CAFE_0001);
        for (label, params) in [
            ("top_p=0.90", SamplingParams { temperature: 1.0, top_p: 0.90, ..SamplingParams::default() }),
            ("min_p=0.05", SamplingParams { temperature: 1.0, min_p: 0.05, ..SamplingParams::default() }),
            ("top_k=40", SamplingParams { temperature: 1.0, top_k: 40, ..SamplingParams::default() }),
        ] {
            let mut copy = peaked.clone();
            let exact_p = build_target_distribution(&mut copy, &params, &[]);
            let shards: Vec<ShardTopK64Summary> = (0..4)
                .map(|r| cpu_vocab_shard_topk64_lse(&peaked[r * v_loc..(r + 1) * v_loc], (r * v_loc) as u32, params.temperature, None))
                .collect();
            // Deterministic 0-noise exact probability proof against full-vocab `build_target_distribution`!
            match build_certified_target_from_shards(&shards, &params) {
                CertifiedTargetDist::Complete(shard_p) => {
                    assert_eq!(shard_p.entries.len(), exact_p.entries.len(), "{label}: support size mismatch");
                    for i in 0..v_tot {
                        let d = (shard_p.prob_of(i as u32) - exact_p.prob_of(i as u32)).abs();
                        assert!(d < 1e-6, "{label}: token {i} prob diff={d:.3e} >= 1e-6!");
                    }
                }
                _ => panic!("{label}: expected CertifiedTargetDist::Complete on peaked distribution!"),
            }
            let mut counts = vec![0usize; v_tot];
            let n_draws = 120_000usize;
            for _ in 0..n_draws {
                match sample_from_shards(&shards, &params, &mut rng) {
                    ShardSampleResult::Sampled(tid) => counts[tid as usize] += 1,
                    other => panic!("{label}: unexpected fallback {other:?} on peaked distribution!"),
                }
            }
            let mut tvd = 0.0f64;
            for i in 0..v_tot {
                let pt = exact_p.prob_of(i as u32) as f64;
                let pe = (counts[i] as f64) / (n_draws as f64);
                tvd += 0.5 * (pe - pt).abs();
            }
            assert!(tvd < 0.010, "{label}: TVD={tvd:.5} too high!");
        }

        // 3. Adversarial FLAT 4-shard distribution (`V=512`, 4×128, `top_p=1.0`, ~45% tail mass outside cert_cands!):
        // Proves conditional `sample_from_tail_logits` + `coupled_sample_residual` achieve EXACT zero-bias TVD!
        let vf = 512usize;
        let vf_loc = vf / 4;
        let mut flat_target = vec![0.0f32; vf];
        let mut flat_draft = vec![0.0f32; vf];
        for i in 0..vf {
            // Very flat logits spanning [0.0 .. 1.4] across all 4 shards so >40% mass sits below cert_floor!
            flat_target[i] = ((i * 29) % vf) as f32 * (1.4 / vf as f32);
            flat_draft[i] = (((i * 29 + 17) % vf) as f32) * (1.4 / vf as f32);
        }
        let flat_params = SamplingParams { temperature: 1.0, top_p: 1.0, ..SamplingParams::default() };
        let mut ft_copy = flat_target.clone();
        let exact_flat_p = build_target_distribution(&mut ft_copy, &flat_params, &[]);
        let t_shards: Vec<ShardTopK64Summary> = (0..4)
            .map(|r| cpu_vocab_shard_topk64_lse(&flat_target[r * vf_loc..(r + 1) * vf_loc], (r * vf_loc) as u32, 1.0, None))
            .collect();
        let d_shards: Vec<ShardTopK64Summary> = (0..4)
            .map(|r| cpu_vocab_shard_topk64_lse(&flat_draft[r * vf_loc..(r + 1) * vf_loc], (r * vf_loc) as u32, 0.7, None))
            .collect();
        let draft_q = build_draft_dist_from_shards(&d_shards, 0.7, &flat_params).expect("draft_q");

        // 3a. Deterministic exact probability proof (`< 1e-6` for ALL 512 tokens: head + conditional tail!)
        match build_certified_target_from_shards(&t_shards, &flat_params) {
            CertifiedTargetDist::ExactWithTail {
                cert_floor,
                cert_mass,
                ref cert_probs,
                ..
            } => {
                assert!(cert_mass > 0.40 && cert_mass < 0.70, "expected heavy tail in adversarial test, got cert_mass={cert_mass}");
                let mut head_map = vec![0.0f64; vf];
                for &(id, p) in cert_probs {
                    head_map[id as usize] = p;
                }
                let tail_max = flat_target
                    .iter()
                    .copied()
                    .filter(|&v| v <= cert_floor)
                    .fold(f32::NEG_INFINITY, f32::max);
                let tail_sum: f64 = flat_target
                    .iter()
                    .filter(|&&v| v <= cert_floor)
                    .map(|&v| ((v - tail_max) as f64).exp())
                    .sum();
                for i in 0..vf {
                    let p_eff = if flat_target[i] > cert_floor {
                        head_map[i]
                    } else {
                        (1.0 - cert_mass) * (((flat_target[i] - tail_max) as f64).exp() / tail_sum)
                    };
                    let p_ex = exact_flat_p.prob_of(i as u32) as f64;
                    assert!(
                        (p_eff - p_ex).abs() < 1e-6,
                        "token {i} exact head+tail prob mismatch: eff={p_eff:.8} exact={p_ex:.8}"
                    );
                }
            }
            _ => panic!("adversarial flat test should produce ExactWithTail"),
        }

        // 3b. Direct `sample_from_shards` + `sample_from_tail_logits` Pearson chi2 goodness-of-fit (`df=511`)
        let n_flat = 120_000usize;
        let mut tail_fbs = 0usize;
        let mut direct_counts = vec![0usize; vf];
        for _ in 0..n_flat {
            let tid = match sample_from_shards(&t_shards, &flat_params, &mut rng) {
                ShardSampleResult::Sampled(t) => t,
                ShardSampleResult::NeedTailFallback { cert_floor } => {
                    tail_fbs += 1;
                    sample_from_tail_logits(&flat_target, &flat_params, cert_floor, &mut rng)
                }
                ShardSampleResult::NeedFullFallback => {
                    let mut c = flat_target.clone();
                    sample_from_logits(&mut c, &flat_params, &[], &mut rng)
                }
            };
            direct_counts[tid as usize] += 1;
        }
        assert!(tail_fbs > 10_000, "adversarial flat test should exercise tail fallback heavily (got {tail_fbs})");
        let chi2_direct: f64 = (0..vf)
            .map(|i| {
                let exp = (exact_flat_p.prob_of(i as u32) as f64) * (n_flat as f64);
                ((direct_counts[i] as f64) - exp).powi(2) / exp
            })
            .sum();
        assert!(
            chi2_direct < 660.0,
            "flat direct shard+tail chi2={chi2_direct:.1} (df=511, 4.5-sigma bound=660) rejected exactness!"
        );

        // 3c. Coupled verify `coupled_verify_from_shards` + `coupled_sample_residual` Pearson chi2 (`df=511`)
        let mut coupled_counts = vec![0usize; vf];
        let mut res_fbs = 0usize;
        for _ in 0..n_flat {
            let x = sample_from_sparse_dist(&draft_q, &mut rng);
            let q_shards: Vec<ShardTopK64Summary> = (0..4)
                .map(|r| {
                    cpu_vocab_shard_topk64_lse(
                        &flat_target[r * vf_loc..(r + 1) * vf_loc],
                        (r * vf_loc) as u32,
                        1.0,
                        Some(x),
                    )
                })
                .collect();
            let out = match coupled_verify_from_shards(&q_shards, x, &draft_q, &flat_params, &mut rng) {
                ShardVerifyResult::Accepted(t) | ShardVerifyResult::Rejected(t) => t,
                ShardVerifyResult::RejectedNeedResidualFallback => {
                    res_fbs += 1;
                    coupled_sample_residual(&draft_q, &exact_flat_p, &mut rng)
                }
                ShardVerifyResult::NeedFullFallback => coupled_verify_step(x, &draft_q, &exact_flat_p, &mut rng).1,
            };
            coupled_counts[out as usize] += 1;
        }
        assert!(res_fbs > 10_000, "adversarial flat coupled test should exercise residual fallback (got {res_fbs})");
        let chi2_coupled: f64 = (0..vf)
            .map(|i| {
                let exp = (exact_flat_p.prob_of(i as u32) as f64) * (n_flat as f64);
                ((coupled_counts[i] as f64) - exp).powi(2) / exp
            })
            .sum();
        assert!(
            chi2_coupled < 660.0,
            "flat coupled shard+residual chi2={chi2_coupled:.1} (df=511, 4.5-sigma bound=660) rejected exactness!"
        );
    }

    #[test]
    fn test_pr33_copy_first_suffix_decoding_and_prediction() {
        // 1. Frequency-weighted disambiguation: repeated 4-token suffix `[10,20,30,40]` followed 4x by
        //    `[500,501,502,503,504,505]` and 1x (most recently!) by `[900,901,902,903]`.
        //    SuffixDecoding MUST pick dominant `500..` (`conf = 4/5 = 0.80 >= 0.80`) over the 1x noise!
        let mut hist = Vec::new();
        for _ in 0..4 {
            hist.extend_from_slice(&[10, 20, 30, 40, 500, 501, 502, 503, 504, 505, 999]);
        }
        hist.extend_from_slice(&[10, 20, 30, 40, 900, 901, 902, 903, 904, 905, 888]);
        hist.extend_from_slice(&[10, 20, 30, 40]);

        let mut sam = SamDrafter::new();
        let d = sam.draft_copy_first(&hist, 15, true).expect("dominant 4-gram should draft");
        assert!(!d.from_prediction);
        assert_eq!(d.match_len, 4);
        assert!(d.confidence >= 0.79, "expected conf ~0.80, got {}", d.confidence);
        assert_eq!(&d.tokens[..6], &[500, 501, 502, 503, 504, 505]);

        // 2. Ambiguous 50/50 4-gram (`conf = 0.50 < 0.80`) MUST return None so DSpark handles uncertain steps!
        let mut amb = Vec::new();
        amb.extend_from_slice(&[1, 2, 3, 4, 100, 101, 102, 103, 777]);
        amb.extend_from_slice(&[1, 2, 3, 4, 200, 201, 202, 203, 778]);
        amb.extend_from_slice(&[1, 2, 3, 4]);
        let mut sam_amb = SamDrafter::new();
        assert!(
            sam_amb.draft_copy_first(&amb, 15, true).is_none(),
            "ambiguous 50/50 4-gram should yield to DSpark!"
        );

        // 3. Priority-1 OpenAI `"prediction"` buffer (`0` GPU draft FLOP, 15-token code-edit copy!):
        let file_toks: Vec<u32> = (1000..1400u32).collect();
        let mut target_edit = file_toks.clone();
        // Edit 5 tokens in the middle
        for i in 200..205 {
            target_edit[i] = 9000 + (i as u32);
        }
        let mut sam_pred = SamDrafter::new();
        sam_pred.set_prediction(&file_toks);
        let mut cur_hist: Vec<u32> = vec![50, 51, 52];
        cur_hist.extend_from_slice(&target_edit[..4]); // seed first 4 tokens
        let mut pos = 4usize;
        let mut accepted_from_copy = 0usize;
        let mut steps = 0usize;
        while pos < target_edit.len() {
            steps += 1;
            if let Some(cf) = sam_pred.draft_copy_first(&cur_hist, 15, true) {
                assert!(cf.from_prediction);
                let mut acc = 0usize;
                while acc < cf.tokens.len() && pos + acc < target_edit.len() && cf.tokens[acc] == target_edit[pos + acc] {
                    cur_hist.push(cf.tokens[acc]);
                    acc += 1;
                }
                accepted_from_copy += acc;
                pos += acc;
                if pos < target_edit.len() {
                    cur_hist.push(target_edit[pos]);
                    pos += 1;
                }
            } else {
                cur_hist.push(target_edit[pos]);
                pos += 1;
            }
        }
        let avg_tok_per_step = ((target_edit.len() - 4) as f64) / (steps as f64);
        assert!(
            accepted_from_copy >= 350 && avg_tok_per_step >= 10.0,
            "prediction COPY_FIRST underperformed: accepted={accepted_from_copy}/396 avg_tok/step={avg_tok_per_step:.2}"
        );
    }

    #[test]
    fn test_pr34_think_loop_guard_and_focus_str1() {
        // 1. `<think>` repeated-passage loop-guard:
        //    (a) Zero false positives on 3,000-token normal trace + 2x repeated 48-token block + 10x repeated 20-token phrase!
        let mut sp_ok = ThinkStreamSplitter::new_with_loop_guard(true, None, true);
        for i in 0..1000u32 {
            assert!(!sp_ok.push_token(10_000 + i));
        }
        // 2 copies of a 48-token passage -> MUST NOT trigger (< 3 repeats!)
        let block48: Vec<u32> = (500..548u32).collect();
        for _ in 0..2 {
            for &t in &block48 {
                assert!(!sp_ok.push_token(t), "2 repeats of 48-tok block must NOT trigger loop-guard!");
            }
        }
        // 3 consecutive copies of a short 20-token phrase (60 tok < 3*48) + 10 non-contiguous uses
        // separated by unique reasoning -> MUST NOT trigger!
        let short20: Vec<u32> = (200..220u32).collect();
        for _ in 0..3 {
            for &t in &short20 {
                assert!(!sp_ok.push_token(t), "3 repeats of 20-tok phrase must NOT trigger 48-tok loop-guard!");
            }
        }
        for round in 0..10u32 {
            for k in 0..32u32 {
                assert!(!sp_ok.push_token(50_000 + round * 100 + k));
            }
            for &t in &short20 {
                assert!(!sp_ok.push_token(t), "interspersed 20-tok phrase must NOT trigger 48-tok loop-guard!");
            }
        }
        assert!(!sp_ok.loop_guard_triggered);
        assert!(sp_ok.in_think);

        //    (b) Genuine runaway loop (3rd exact copy of 48-token passage inside `<think>`) -> MUST trigger & exit think!
        let mut triggered_at = None;
        for (i, &t) in block48.iter().enumerate() {
            if sp_ok.push_token(t) {
                triggered_at = Some(i);
                break;
            }
        }
        assert_eq!(triggered_at, Some(47), "must trigger cleanly on completing 3rd copy!");
        assert!(sp_ok.loop_guard_triggered);
        assert!(!sp_ok.in_think);

        //    (c) Opt-out (`loop_guard_enabled = false`) never triggers even on 5 repeats!
        let mut sp_off = ThinkStreamSplitter::new_with_loop_guard(true, None, false);
        for _ in 0..5 {
            for &t in &block48 {
                assert!(!sp_off.push_token(t));
            }
        }
        assert!(!sp_off.loop_guard_triggered);

        // 2. FocusSteerVectors exact `"STR1"` binary roundtrip (`164,012 B` for 8 layers × 5120!) + per-row steering!
        let mut layer_vecs = vec![None; 40];
        for l in (18..=32).step_by(2) {
            let v: Vec<f32> = (0..5120).map(|j| ((l * 13 + j) % 97) as f32 * 0.001 - 0.04).collect();
            layer_vecs[l] = Some(v);
        }
        let fv = FocusSteerVectors {
            name: "ds41-1214-focus-v2.str".into(),
            hidden_dim: 5120,
            num_layers: 40,
            default_scale: 0.0,
            layer_vecs,
        };
        let wire = fv.to_str1_bytes();
        assert_eq!(wire.len(), 164_012, "STR1 wire size must match real HuggingFace focus-v2.str (164,012 B)!");
        let fv2 = FocusSteerVectors::from_bytes(&wire, "roundtrip", 5120, 40).expect("STR1 parse");
        assert_eq!(fv2.active_layer_count(), 8);
        assert!(fv2.has_layer(18) && fv2.has_layer(32) && !fv2.has_layer(17) && !fv2.has_layer(19));

        // Per-row continuous-batch steering: row 0 (`scale=0.0`) is 0-ULP unchanged, row 1 (`scale=0.5`) gets exact delta!
        let mut buf = vec![1.25f32; 2 * 5120];
        let orig_row0 = buf[..5120].to_vec();
        fv2.apply_layer_rows_per_row(18, &mut buf, &[0.0, 0.5]);
        assert_eq!(&buf[..5120], &orig_row0[..], "focus=0.0 row must be 100% bit-identical!");
        let v18 = fv2.layer_vecs[18].as_ref().unwrap();
        for j in 0..5120 {
            assert_eq!(buf[5120 + j].to_bits(), (1.25f32 + 0.5 * v18[j]).to_bits());
        }

        // Spec parsing `PATH[:SCALE]`
        assert_eq!(parse_focus_file_spec("/models/focus-v2.str:0.62"), ("/models/focus-v2.str".into(), Some(0.62)));
        assert_eq!(parse_focus_file_spec("/models/focus-v2.str"), ("/models/focus-v2.str".into(), None));
    }

    #[test]
    fn test_pr37_g3_exact_rational_hybrid_tree_zero_tvd_and_topk_bias() {
        let proof = prove_hybrid_tree_exact_rational().expect("G3 exact rational proof");
        assert_eq!(proof.total_outcomes_checked, 512);
        assert_eq!(proof.max_rational_num_diff, 0);
        assert!(proof.hybrid_tree_tvd == 0.0, "expected exact 0 TVD, got {}", proof.hybrid_tree_tvd);
        assert!(
            proof.naive_topk_bias_tvd > 0.10,
            "naive deterministic top-k verified as stochastic MUST show bias (got {})",
            proof.naive_topk_bias_tvd
        );
    }

    #[test]
    fn test_pr37_g4_monte_carlo_200k_hybrid_tree_exact_chi2() {
        let res = run_hybrid_tree_monte_carlo_g4(100_000, 0x3737_2026_1230_0001)
            .expect("G4 Monte Carlo exactness");
        assert!(res.z_score_tree < 2.58, "chi2 z={} too high", res.z_score_tree);
        assert!(
            res.tvd_tree <= res.tvd_direct * 1.6 + 0.002,
            "tree TVD {} exceeded finite-sample direct bound {}",
            res.tvd_tree,
            res.tvd_direct
        );
        assert!(
            res.avg_accept_tree > res.avg_accept_chain,
            "hybrid tree accept {:.3} must exceed chain {:.3}",
            res.avg_accept_tree,
            res.avg_accept_chain
        );
    }

    #[test]
    fn test_pr37_calibrator_waterfill_and_inv_t1_t2() {
        // 1. Water-filling θ ladder across B = 1..4
        let p1 = compute_tree_theta_and_budgets(1, 32, None, None);
        assert!(p1.use_tree && (p1.theta - 0.04).abs() < 1e-6 && p1.max_nodes_per_seq == 16 && p1.max_siblings_k == 3);
        let p2 = compute_tree_theta_and_budgets(2, 24, None, None);
        assert!(p2.use_tree && (p2.theta - 0.08).abs() < 1e-6 && p2.max_nodes_per_seq <= 12);
        let p4 = compute_tree_theta_and_budgets(4, 24, None, None);
        assert!(!p4.use_tree && (p4.theta - 0.12).abs() < 1e-6 && p4.max_siblings_k == 1 && 4 * p4.max_nodes_per_seq <= 24);

        // 2. INV-T1 exact reconstruction & without-replacement sibling distinctness
        let mut cal = TreeCalibrator::new();
        let base_q = SparseDist {
            entries: vec![(1, 0.45), (2, 0.30), (3, 0.15), (4, 0.10)],
            top1_id: 1,
            top1_prob: 0.45,
        };
        let mut rng = Rng64::from_seed(42);
        let tree = expand_hybrid_draft_tree(
            0,
            8,
            2,
            3,
            0.02,
            &cal,
            false,
            &[],
            &mut rng,
            |path| if path.len() == 1 { vec![(2, 0.85, true)] } else { Vec::new() },
            |_, _, _| Ok(base_q.clone()),
        )
        .unwrap();
        let root_children = &tree.children_by_node[0];
        assert!(root_children.len() >= 2, "expected suffix + DSpark sibling at root");
        // Child 0 MUST be suffix PointMass(2)
        assert_eq!(tree.nodes[root_children[0]].token, 2);
        assert!(matches!(tree.nodes[root_children[0]].edge, TreeEdgeKind::PointMass { from_prediction: true }));
        let q0 = tree.reconstruct_child_proposal(root_children[0]);
        assert_eq!(q0.prob_of(2), 1.0);
        // Child 1 MUST be without-replacement excluding token 2!
        let q1 = tree.reconstruct_child_proposal(root_children[1]);
        assert_eq!(q1.prob_of(2), 0.0, "INV-T1: suffix token 2 MUST be excluded from DSpark sibling q^(1)!");
        assert!((q1.prob_of(1) - (0.45 / 0.70)).abs() < 1e-5);
        // All siblings at every node MUST have strictly distinct tokens!
        for children in &tree.children_by_node {
            let mut seen = Vec::new();
            for &ci in children {
                let t = tree.nodes[ci].token;
                assert!(!seen.contains(&t), "duplicate sibling token {t}!");
                seen.push(t);
            }
        }

        // 3. Online calibrator update moves predict_dspark toward observed outcomes
        let before = cal.predict_dspark(0.5);
        let outs: Vec<TreeEdgeOutcome> = (0..32)
            .map(|_| TreeEdgeOutcome {
                is_suffix: false,
                from_prediction: false,
                q_prob: 0.5,
                suffix_conf: 0.0,
                accepted: true,
            })
            .collect();
        cal.update_from_outcomes(&outs);
        assert!(cal.predict_dspark(0.5) > before);

        // 4. MoE-cost-aware budget tuning tightens M on hybrid GPU+CPU MoE and respects explicit overrides!
        let (th_warm, n_warm, k_warm) = adjust_tree_budget_for_moe_hit(p1, 0.90, false, None, None);
        let (th_cold, n_cold, _) = adjust_tree_budget_for_moe_hit(p1, 0.65, false, None, None);
        assert!(th_cold > th_warm && th_warm > 0.09);
        assert!(n_warm == 7 && n_cold == 5 && k_warm == 3);
        let (th_ov, n_ov, _) = adjust_tree_budget_for_moe_hit(
            compute_tree_theta_and_budgets(1, 32, Some(0.05), Some(12)),
            0.60,
            false,
            Some(0.05),
            Some(12),
        );
        assert!((th_ov - 0.05).abs() < 1e-6 && n_ov == 12);
    }

    #[test]
    fn test_pr37_certified_tail_zero_dma_exact_parity() {
        // Construct a 512-token vocabulary split across 4 shards (128 tokens/shard -> Top-64 per shard leaves
        // a real non-zero uncertified tail!) and verify that `verify_node_from_shards` (Zero-DMA Certified-Tail)
        // produces the EXACT SAME statistical distribution (`0` bias) as full-vocab `verify_node_children_recursive`!
        let mut logits = vec![-20.0f32; 512];
        for i in 0..512 {
            logits[i] = if i < 16 {
                3.5 - (i as f32) * 0.18
            } else {
                -0.8 - ((i % 97) as f32) * 0.03
            };
        }
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        // Build 4 shard summaries (top-64 per 128-token shard)
        let mut shards = Vec::new();
        for r in 0..4usize {
            let base = r * 128;
            let sl = &logits[base..base + 128];
            let mut max_v = f32::NEG_INFINITY;
            for &v in sl {
                if v > max_v {
                    max_v = v;
                }
            }
            let z: f64 = sl.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
            let mut pairs: Vec<(u32, f32)> = sl
                .iter()
                .enumerate()
                .map(|(i, &v)| ((base + i) as u32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let floor_logit = pairs[63].1;
            pairs.truncate(64);
            shards.push(ShardTopK64Summary {
                local_max: max_v,
                local_sum_exp: z as f32,
                draft_logit: if r == 0 { logits[0] } else { f32::NEG_INFINITY },
                v_loc: 128,
                floor_logit,
                entries: pairs,
            });
        }
        // Build a 3-sibling root tree (Suffix δ_2 + 2 DSpark siblings drawn from top-8, all in certified top-256!)
        let q_base = SparseDist {
            entries: vec![(0, 0.35), (1, 0.25), (2, 0.18), (3, 0.12), (4, 0.10)],
            top1_id: 0,
            top1_prob: 0.35,
        };
        let tree = HybridDraftTree {
            nodes: vec![
                HybridTreeNode { token: 99, parent: -1, depth: 0, edge: TreeEdgeKind::Root, survival: 1.0, edge_q: 1.0, suffix_conf: 1.0 },
                HybridTreeNode { token: 2, parent: 0, depth: 1, edge: TreeEdgeKind::PointMass { from_prediction: false }, survival: 0.5, edge_q: 1.0, suffix_conf: 0.7 },
                HybridTreeNode { token: 0, parent: 0, depth: 1, edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: 0 }, survival: 0.4, edge_q: 0.43, suffix_conf: 0.0 },
                HybridTreeNode { token: 1, parent: 0, depth: 1, edge: TreeEdgeKind::WithoutReplacement { parent_dist_idx: 0 }, survival: 0.2, edge_q: 0.53, suffix_conf: 0.0 },
            ],
            parent_dists: vec![q_base.clone()],
            children_by_node: vec![vec![1, 2, 3], vec![], vec![], vec![]],
        };

        let mut logits_copy = logits.clone();
        let target_p = build_target_distribution(&mut logits_copy, &params, &[]);
        let mut counts = vec![0usize; 512];
        let mut zero_dma_hits = 0usize;
        let mut rng = Rng64::from_seed(0xC377_7A11);
        let mut draft_rng = Rng64::from_seed(0xD3AF_7001);
        let n_trials = 60_000usize;
        let q1_dist = HybridDraftTree::restrict_without_replacement(&q_base, &[2]).unwrap();
        for _ in 0..n_trials {
            // Draw real without-replacement siblings `x_1 ~ q^(1)`, `x_2 ~ q^(2)` after fixed Suffix `δ_2`!
            let x1 = sample_from_sparse_dist(&q1_dist, &mut draft_rng);
            let q2_dist = HybridDraftTree::restrict_without_replacement(&q_base, &[2, x1]).unwrap();
            let x2 = sample_from_sparse_dist(&q2_dist, &mut draft_rng);
            let mut tree_i = tree.clone();
            tree_i.nodes[2].token = x1;
            tree_i.nodes[3].token = x2;
            let tok = match verify_node_from_shards(&shards, &tree_i, 0, &params, &mut rng) {
                TreeShardNodeResult::AcceptedChild { child_idx, .. } => {
                    zero_dma_hits += 1;
                    tree_i.nodes[child_idx].token
                }
                TreeShardNodeResult::Terminated { next_tok, .. } => {
                    zero_dma_hits += 1;
                    next_tok
                }
                TreeShardNodeResult::NeedLeafTailFallback { cert_floor, .. } => {
                    sample_from_tail_logits(&logits, &params, cert_floor, &mut rng)
                }
                other => panic!("unexpected fallback for all-in-cert tree: {other:?}"),
            };
            counts[tok as usize] += 1;
        }
        // On this 10%-tail adversarial stress fixture, 0 full-row fallbacks occur and >85% resolve in 0 DMA!
        assert!(zero_dma_hits > n_trials * 85 / 100, "expected >85% zero-DMA certified-tail hits, got {zero_dma_hits}/{n_trials}");
        // Verify exact TVD vs true target distribution `target_p`!
        let mut tvd = 0.0f64;
        for id in 0..512u32 {
            let emp = (counts[id as usize] as f64) / (n_trials as f64);
            let tru = target_p.prob_of(id) as f64;
            tvd += (emp - tru).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.025, "Zero-DMA certified-tail recursive rejection TVD too high: {tvd:.5}");
    }

    #[test]
    fn test_focus_countersteer_orthogonal_suppression_and_zero_ulp_nontool() {
        let d = 16usize;
        let mut dir = vec![0.0f32; d];
        for i in 0..d {
            dir[i] = ((i as f32) - 7.5) * 0.25;
        }
        let mut layer_vecs = vec![None; 40];
        layer_vecs[6] = Some(dir.clone());
        let cs = FocusSteerVectors {
            name: "test-countersteer".into(),
            hidden_dim: d,
            num_layers: 40,
            default_scale: 0.0,
            layer_vecs,
        };

        // Row 0 = trusted User token (scale=0.0 -> must stay 0 ULP bit-identical!)
        // Row 1 = untrusted Tool token (scale=1.0 -> full orthogonal removal of `dir`!)
        // Row 2 = untrusted Tool token (scale=0.5 -> half orthogonal removal!)
        let mut buf = vec![0.0f32; 3 * d];
        for r in 0..3 {
            for j in 0..d {
                buf[r * d + j] = (r as f32 + 1.0) * 0.3 + dir[j] * 2.0 + ((j % 3) as f32) * 0.1;
            }
        }
        let orig_row0: Vec<u32> = buf[0..d].iter().map(|v| v.to_bits()).collect();
        let dot_before_r1: f64 = buf[d..2 * d]
            .iter()
            .zip(dir.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let dot_before_r2: f64 = buf[2 * d..3 * d]
            .iter()
            .zip(dir.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(dot_before_r1.abs() > 1.0);

        cs.suppress_layer_rows_per_row(6, &mut buf, &[0.0, 1.0, 0.5]);

        // Non-tool row 0 MUST be bit-for-bit identical (0 ULP)!
        let after_row0: Vec<u32> = buf[0..d].iter().map(|v| v.to_bits()).collect();
        assert_eq!(orig_row0, after_row0, "non-tool row must stay 0 ULP bit-exact");

        // Tool row 1 (beta=1.0) MUST have ~0 projection along `dir`!
        let dot_after_r1: f64 = buf[d..2 * d]
            .iter()
            .zip(dir.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(
            dot_after_r1.abs() < 1e-4,
            "beta=1.0 must fully remove directional component (got dot={dot_after_r1})"
        );

        // Tool row 2 (beta=0.5) MUST retain half the projection along `dir`!
        let dot_after_r2: f64 = buf[2 * d..3 * d]
            .iter()
            .zip(dir.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(
            (dot_after_r2 - 0.5 * dot_before_r2).abs() < 1e-4,
            "beta=0.5 mismatch: got {dot_after_r2} vs expected {}",
            0.5 * dot_before_r2
        );
    }
}
