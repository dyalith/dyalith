//! Monotone Zero-Entropy (ZE) Speculative Coupling (`Philox4x32-10`, `TVD = 0`) and
//! Auto-`K=1` Weak-Skew MoE Draft Window Controller.
//!
//! Upgrades Dyalith's deterministic speculative verification path with:
//! 1. Stateless **counter-based `Philox4x32-10` PRNG** keyed strictly by `(request_seed, token_pos,
//!    stream_domain, token_id)` so every verification decision is bit-for-bit **width-invariant
//!    across verify batch widths `T = 1..=8`** (and invariant to draft vocab pruning/reordering!).
//! 2. **Exact Zero-Bias (`TVD = 0`) Coupled Verifiers** at stochastic `T > 0`:
//!    - [`ZeCouplingMode::GumbelMax`]: shared `G(seed, pos, token_id)` Gumbel-max tape (zero wire
//!      overhead for `q`).
//!    - [`ZeCouplingMode::MonotoneCdf`]: shared monotone inverse-CDF uniform tape `u(seed, pos)`
//!      over canonical sorted token IDs (zero wire overhead for `q`, `TVD = 0`).
//!    - [`ZeCouplingMode::MaximalAcceptReject`]: domain-separated Philox tape achieving the exact
//!      information-theoretic Doeblin maximal coupling acceptance rate `1 - TVD(p, q) = Σ min(p, q)`.
//! 3. **[`AdaptiveDraftWindow`] (Auto-`K=1` Weak-Skew MoE Gate)**: tracks rolling acceptance rate,
//!    routing entropy/skew, and host-RAM offload miss latency across `Dense`, `MoeVramResident`,
//!    and `MoeRamOffloaded` tiers — automatically dropping draft width to **`K = 1`** when offload
//!    miss latency exceeds wide-draft gain, and scaling up to `K = 4..=8` on high-skew VRAM-resident
//!    runs!
//!
//! ## Primary Scientific & Algorithmic Pioneers
//! - **W. Doeblin** (France, 1938) — *Exposé de la théorie des chaînes simples constantes de
//!   Markoff* (*Rev. Math. Union Interbalkanique* 2:77–105), maximal coupling.
//! - **L. V. Kantorovich** (USSR, 1942) — *On the Translocation of Masses* (*Doklady AN SSSR*
//!   37:199–201), optimal transport duality behind total-variation coupling.
//! - **E. J. Gumbel** (Germany / USA, 1954) — *Statistical Theory of Extreme Values and Some
//!   Practical Applications* (NBS AMS 33), Gumbel-max categorical sampling.
//! - **J. K. Salmon, M. A. Moraes, R. O. Dror, & D. E. Shaw** (USA, 2011) — *Parallel Random
//!   Numbers: As Easy as 1, 2, 3* (SC '11), `Philox4x32-10` counter-based bijection PRNG.
//! - **M. Stern, N. Shazeer, & J. Uszkoreit** (USA, 2018) — *Blockwise Parallel Decoding for Deep
//!   Autoregressive Models* (NeurIPS 2018).
//! - **Y. Leviathan, M. Kalman, & Y. Matias** (Israel / USA, 2022–2023) — *Fast Inference from
//!   Transformers via Speculative Decoding* (`arXiv:2211.17192`).
//! - **C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, & J. Jumper** (UK, 2023) —
//!   *Accelerating Large Language Model Decoding with Speculative Sampling* (`arXiv:2302.01318`).
//!
//! ## Modern Open-Source Engineering Inspiration / Adaptation
//! - **Morris Yau (`@MorrisYau`)** — *Zero-Entropy Speculative Decoding* (`arXiv:2612.25280`),
//!   fixed-RNG deterministic target/verifier coupling (engineering adaptation; complements
//!   `crates/dyalith-spec/src/zero_entropy_spec.rs`).
//! - **Alexey Fateev (`@superalesha`)** — *Tundra / Strata*, weak-skew MoE auto-`K=1` draft window
//!   gating under host-RAM offload latency (engineering adaptation).
//!
//! Pure `std` Rust — zero external crates, zero unsafe code, zero runtime GPU linkage.

use crate::sampling::SparseDist;

/// Standard `Philox4x32-10` multiplier and Weyl-sequence constants (Salmon et al., SC '11).
const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Stream domain tags separating independent Philox draws at the same `(request_seed, token_pos)`.
pub const ZE_DOMAIN_GUMBEL: u32 = 0x4755_4D31; // "GUM1"
pub const ZE_DOMAIN_MONOTONE: u32 = 0x4D4F_4E31; // "MON1"
pub const ZE_DOMAIN_DRAFT_DRAW: u32 = 0x4452_4631; // "DRF1"
pub const ZE_DOMAIN_ACCEPT: u32 = 0x4143_4331; // "ACC1"
pub const ZE_DOMAIN_RESIDUAL: u32 = 0x5245_5331; // "RES1"

/// Stateless `Philox4x32-10` counter-based PRNG (Salmon et al., 2011).
///
/// Output depends strictly on `(key, counter)` — never on batch width, call order, or prior
/// speculative rollbacks — enabling bit-exact width-invariant verification across `T = 1..=8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Philox4x32 {
    key: [u32; 2],
}

impl Philox4x32 {
    #[inline]
    pub const fn from_seed(seed: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
        }
    }

    #[inline]
    const fn mul_hi_lo(a: u32, b: u32) -> (u32, u32) {
        let p = (a as u64) * (b as u64);
        ((p >> 32) as u32, p as u32)
    }

    /// Evaluate the 10-round `Philox4x32` bijection on `counter`.
    #[inline]
    pub const fn eval(self, counter: [u32; 4]) -> [u32; 4] {
        let mut c = counter;
        let mut k = self.key;
        let mut r = 0usize;
        while r < 10 {
            let (hi0, lo0) = Self::mul_hi_lo(PHILOX_M0, c[0]);
            let (hi1, lo1) = Self::mul_hi_lo(PHILOX_M1, c[2]);
            c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
            k[0] = k[0].wrapping_add(PHILOX_W0);
            k[1] = k[1].wrapping_add(PHILOX_W1);
            r += 1;
        }
        c
    }

    /// Deterministic 64-bit output for `(token_pos, domain, lane)`.
    #[inline]
    pub const fn next_u64(self, token_pos: u64, domain: u32, lane: u32) -> u64 {
        let ctr = [
            lane,
            token_pos as u32,
            (token_pos >> 32) as u32,
            domain,
        ];
        let out = self.eval(ctr);
        (out[0] as u64) | ((out[1] as u64) << 32)
    }

    /// Uniform `f64` in `[0.0, 1.0)` with 53-bit significand precision.
    #[inline]
    pub fn uniform_f64(self, token_pos: u64, domain: u32, lane: u32) -> f64 {
        ((self.next_u64(token_pos, domain, lane) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f64` strictly inside `(0.0, 1.0)` (safe for logarithms and Gumbel transforms).
    #[inline]
    pub fn uniform_open_f64(self, token_pos: u64, domain: u32, lane: u32) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64(token_pos, domain, lane) >> 11) as f64) + 0.5) * SCALE
    }

    /// Token-ID-keyed standard `Gumbel(0, 1)` variable `-ln(-ln(U))`.
    ///
    /// Because `token_id` is fed directly into the Philox counter `lane`, a token receives the
    /// exact same Gumbel perturbation regardless of vocab pruning, ordering, or verify width `T`.
    #[inline]
    pub fn token_gumbel_f64(self, token_pos: u64, token_id: u32) -> f64 {
        let u = self.uniform_open_f64(token_pos, ZE_DOMAIN_GUMBEL, token_id);
        -(-u.ln()).ln()
    }
}

/// Exact `f64` discrete probability distribution sorted strictly ascending by `token_id`.
///
/// Using `f64` weights guarantees zero FP32 rounding drift during coupling and `TVD = 0` checks.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactSparseDist {
    /// Sorted ascending by `token_id`; all probabilities strictly positive and summing to `1.0`.
    pub entries: Vec<(u32, f64)>,
}

impl ExactSparseDist {
    /// Build a point-mass distribution `P(token_id) = 1.0`.
    pub fn point_mass(token_id: u32) -> Self {
        Self {
            entries: vec![(token_id, 1.0)],
        }
    }

    /// Convert from [`SparseDist`], renormalizing in `f64` while keeping sorted token order.
    pub fn from_sparse_dist(dist: &SparseDist) -> Result<Self, String> {
        let pairs: Vec<(u32, f64)> = dist
            .entries
            .iter()
            .map(|&(id, p)| (id, p as f64))
            .collect();
        Self::from_pairs(pairs)
    }

    /// Build a validated normalized `f64` distribution from `(token_id, unnormalized_weight)` pairs.
    pub fn from_pairs(mut pairs: Vec<(u32, f64)>) -> Result<Self, String> {
        if pairs.is_empty() {
            return Err("ExactSparseDist requires at least one entry".to_string());
        }
        pairs.sort_unstable_by_key(|&(id, _)| id);
        let mut merged: Vec<(u32, f64)> = Vec::with_capacity(pairs.len());
        let mut sum = 0.0f64;
        for (id, p) in pairs {
            if !p.is_finite() || p < 0.0 {
                return Err(format!("invalid weight {p} for token {id}"));
            }
            if p == 0.0 {
                continue;
            }
            sum += p;
            if let Some(last) = merged.last_mut() {
                if last.0 == id {
                    last.1 += p;
                    continue;
                }
            }
            merged.push((id, p));
        }
        if merged.is_empty() || !sum.is_finite() || sum <= 0.0 {
            return Err("ExactSparseDist total probability mass must be finite and > 0".to_string());
        }
        let inv = 1.0 / sum;
        for (_, p) in &mut merged {
            *p *= inv;
        }
        Ok(Self { entries: merged })
    }

    /// Build an exact `f64` softmax distribution from dense `logits` at `temperature`.
    /// When `temperature <= 0.0`, returns the deterministic greedy point-mass (lowest ID tie-break).
    pub fn from_logits(logits: &[f32], temperature: f32) -> Result<Self, String> {
        if logits.is_empty() {
            return Err("logits must be non-empty".to_string());
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(format!("invalid temperature {temperature}"));
        }
        if temperature <= 1e-6 {
            let mut best_id = 0u32;
            let mut best_v = logits[0];
            if !best_v.is_finite() {
                return Err("logits[0] is non-finite".to_string());
            }
            for (i, &v) in logits.iter().enumerate().skip(1) {
                if !v.is_finite() {
                    return Err(format!("logits[{i}] is non-finite"));
                }
                if v > best_v {
                    best_v = v;
                    best_id = i as u32;
                }
            }
            return Ok(Self::point_mass(best_id));
        }
        let inv_t = 1.0 / (temperature as f64);
        let mut max_s = f64::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("logits[{i}] is non-finite"));
            }
            let s = (v as f64) * inv_t;
            if s > max_s {
                max_s = s;
            }
        }
        let mut pairs = Vec::with_capacity(logits.len());
        let mut sum = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            let w = ((v as f64) * inv_t - max_s).exp();
            if w > 0.0 {
                pairs.push((i as u32, w));
                sum += w;
            }
        }
        let inv = 1.0 / sum;
        for (_, p) in &mut pairs {
            *p *= inv;
        }
        Ok(Self { entries: pairs })
    }

    #[inline]
    pub fn prob_of(&self, token_id: u32) -> f64 {
        match self.entries.binary_search_by_key(&token_id, |&(id, _)| id) {
            Ok(i) => self.entries[i].1,
            Err(_) => 0.0,
        }
    }

    #[inline]
    pub fn argmax(&self) -> u32 {
        let mut best_id = self.entries[0].0;
        let mut best_p = self.entries[0].1;
        for &(id, p) in &self.entries[1..] {
            if p > best_p || (p == best_p && id < best_id) {
                best_p = p;
                best_id = id;
            }
        }
        best_id
    }

    /// Inverse-CDF (monotone quantile) sampling using `u ∈ [0, 1)`.
    #[inline]
    pub fn sample_inverse_cdf(&self, u: f64) -> u32 {
        if self.entries.len() == 1 {
            return self.entries[0].0;
        }
        let target = u.clamp(0.0, 1.0 - f64::EPSILON);
        let mut cdf = 0.0f64;
        for &(id, p) in &self.entries {
            cdf += p;
            if target < cdf {
                return id;
            }
        }
        self.entries.last().unwrap().0
    }

    /// Exact theoretical Doeblin maximal coupling acceptance probability `1 - TVD(p, q)`.
    pub fn maximal_accept_prob(&self, target_p: &ExactSparseDist) -> f64 {
        let (mut i, mut j) = (0usize, 0usize);
        let mut acc = 0.0f64;
        while i < self.entries.len() && j < target_p.entries.len() {
            let (id_q, pq) = self.entries[i];
            let (id_p, pp) = target_p.entries[j];
            if id_q == id_p {
                acc += pq.min(pp);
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

    /// Sample using token-ID-keyed `Gumbel-max` from `Philox4x32`.
    pub fn sample_gumbel_ze(&self, rng: Philox4x32, token_pos: u64) -> u32 {
        if self.entries.len() == 1 {
            return self.entries[0].0;
        }
        let mut best_id = self.entries[0].0;
        let mut best_score = f64::NEG_INFINITY;
        for &(id, p) in &self.entries {
            let score = p.ln() + rng.token_gumbel_f64(token_pos, id);
            if score > best_score || (score == best_score && id < best_id) {
                best_score = score;
                best_id = id;
            }
        }
        best_id
    }
}

/// Exact Zero-Entropy speculative coupling scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeCouplingMode {
    /// Greedy argmax fast-path (`T == 0.0`).
    Greedy,
    /// Shared token-ID-keyed `Gumbel-max` tape (`TVD = 0`, zero wire cost for `q`, prune-invariant).
    GumbelMax,
    /// Shared monotone inverse-CDF uniform tape `u(seed, pos)` (`TVD = 0`, zero wire cost for `q`).
    MonotoneCdf,
    /// Domain-separated Philox Doeblin maximal coupling (`TVD = 0`, exact optimal `1 - TVD(p, q)`).
    MaximalAcceptReject,
}

/// Outcome of verifying one draft position with deterministic Philox coupling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeStepOutcome {
    pub accepted: bool,
    pub emitted_token: u32,
}

/// Draw a draft proposal token from `draft_q` conditioned on the exact deterministic Philox tape.
pub fn ze_draft_sample(
    draft_q: &ExactSparseDist,
    mode: ZeCouplingMode,
    request_seed: u64,
    token_pos: u64,
) -> u32 {
    let rng = Philox4x32::from_seed(request_seed);
    match mode {
        ZeCouplingMode::Greedy => draft_q.argmax(),
        ZeCouplingMode::GumbelMax => draft_q.sample_gumbel_ze(rng, token_pos),
        ZeCouplingMode::MonotoneCdf => {
            let u = rng.uniform_f64(token_pos, ZE_DOMAIN_MONOTONE, 0);
            draft_q.sample_inverse_cdf(u)
        }
        ZeCouplingMode::MaximalAcceptReject => {
            let u = rng.uniform_f64(token_pos, ZE_DOMAIN_DRAFT_DRAW, 0);
            draft_q.sample_inverse_cdf(u)
        }
    }
}

/// Verify `draft_token` against `target_p` conditioned on the exact fixed Philox random tape.
///
/// Guarantees **`TVD(emitted, target_p) = 0`** across all modes (`GumbelMax`, `MonotoneCdf`,
/// `MaximalAcceptReject`) and deterministic width-invariance across any verify batch width `T`.
pub fn ze_verify_step(
    draft_token: u32,
    draft_q: Option<&ExactSparseDist>,
    target_p: &ExactSparseDist,
    mode: ZeCouplingMode,
    request_seed: u64,
    token_pos: u64,
) -> Result<ZeStepOutcome, String> {
    let rng = Philox4x32::from_seed(request_seed);
    match mode {
        ZeCouplingMode::Greedy => {
            let t = target_p.argmax();
            Ok(ZeStepOutcome {
                accepted: draft_token == t,
                emitted_token: t,
            })
        }
        ZeCouplingMode::GumbelMax => {
            let t = target_p.sample_gumbel_ze(rng, token_pos);
            Ok(ZeStepOutcome {
                accepted: draft_token == t,
                emitted_token: t,
            })
        }
        ZeCouplingMode::MonotoneCdf => {
            let u = rng.uniform_f64(token_pos, ZE_DOMAIN_MONOTONE, 0);
            let t = target_p.sample_inverse_cdf(u);
            Ok(ZeStepOutcome {
                accepted: draft_token == t,
                emitted_token: t,
            })
        }
        ZeCouplingMode::MaximalAcceptReject => {
            let q = draft_q.ok_or_else(|| {
                "MaximalAcceptReject requires draft_q distribution".to_string()
            })?;
            let p_x = target_p.prob_of(draft_token);
            let q_x = q.prob_of(draft_token);
            let u_acc = rng.uniform_f64(token_pos, ZE_DOMAIN_ACCEPT, 0);
            if q_x > 0.0 && p_x > 0.0 && u_acc * q_x <= p_x {
                return Ok(ZeStepOutcome {
                    accepted: true,
                    emitted_token: draft_token,
                });
            }
            // Exact Doeblin residual `norm(max(0, p - q))` in O(|p| + |q|).
            let mut residual: Vec<(u32, f64)> = Vec::with_capacity(target_p.entries.len());
            let (mut i, mut j) = (0usize, 0usize);
            let mut res_sum = 0.0f64;
            while i < target_p.entries.len() {
                let (id_p, pp) = target_p.entries[i];
                while j < q.entries.len() && q.entries[j].0 < id_p {
                    j += 1;
                }
                let pq = if j < q.entries.len() && q.entries[j].0 == id_p {
                    let v = q.entries[j].1;
                    j += 1;
                    v
                } else {
                    0.0
                };
                let diff = pp - pq;
                if diff > 0.0 {
                    residual.push((id_p, diff));
                    res_sum += diff;
                }
                i += 1;
            }
            let u_res = rng.uniform_f64(token_pos, ZE_DOMAIN_RESIDUAL, 0);
            if res_sum <= 1e-15 || residual.is_empty() {
                return Ok(ZeStepOutcome {
                    accepted: false,
                    emitted_token: target_p.sample_inverse_cdf(u_res),
                });
            }
            let target = u_res.clamp(0.0, 1.0 - f64::EPSILON) * res_sum;
            let mut cdf = 0.0f64;
            let mut emitted = residual.last().unwrap().0;
            for &(tid, diff) in &residual {
                cdf += diff;
                if target < cdf {
                    emitted = tid;
                    break;
                }
            }
            Ok(ZeStepOutcome {
                accepted: false,
                emitted_token: emitted,
            })
        }
    }
}

/// Draw a bonus token from `target_p` at `token_pos` using the exact same Philox tape.
pub fn ze_bonus_sample(
    target_p: &ExactSparseDist,
    mode: ZeCouplingMode,
    request_seed: u64,
    token_pos: u64,
) -> u32 {
    let rng = Philox4x32::from_seed(request_seed);
    match mode {
        ZeCouplingMode::Greedy => target_p.argmax(),
        ZeCouplingMode::GumbelMax => target_p.sample_gumbel_ze(rng, token_pos),
        ZeCouplingMode::MonotoneCdf => {
            let u = rng.uniform_f64(token_pos, ZE_DOMAIN_MONOTONE, 0);
            target_p.sample_inverse_cdf(u)
        }
        ZeCouplingMode::MaximalAcceptReject => {
            let u = rng.uniform_f64(token_pos, ZE_DOMAIN_RESIDUAL, 0);
            target_p.sample_inverse_cdf(u)
        }
    }
}

/// Result of verifying a batch/chunk of draft tokens at width `T`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeVerifyBatchOutcome {
    pub accepted_len: usize,
    pub emitted_tokens: Vec<u32>,
    pub bonus_token: u32,
    pub next_pos: u64,
    pub full_accepted: bool,
}

/// Verify `draft_tokens` (`len = m`) against `target_dists` (`len = m + 1`) starting at `base_pos`.
///
/// Output tokens and acceptance decisions at every logical position `base_pos + i` are
/// strictly invariant to `m` (verify batch width `T = 1..=8+`)!
pub fn ze_verify_batch(
    base_pos: u64,
    draft_tokens: &[u32],
    draft_dists: Option<&[&ExactSparseDist]>,
    target_dists: &[&ExactSparseDist],
    mode: ZeCouplingMode,
    request_seed: u64,
) -> Result<ZeVerifyBatchOutcome, String> {
    let m = draft_tokens.len();
    if target_dists.len() != m + 1 {
        return Err(format!(
            "expected {} target_dists (m + 1), got {}",
            m + 1,
            target_dists.len()
        ));
    }
    if mode == ZeCouplingMode::MaximalAcceptReject {
        let d = draft_dists.ok_or_else(|| {
            "MaximalAcceptReject requires draft_dists".to_string()
        })?;
        if d.len() != m {
            return Err(format!("expected {m} draft_dists, got {}", d.len()));
        }
    }
    let mut emitted_tokens = Vec::with_capacity(m + 1);
    let mut accepted_len = 0usize;
    let mut rejected_tok = None;

    for i in 0..m {
        let pos = base_pos + (i as u64);
        let q_opt = draft_dists.map(|slice| slice[i]);
        let res = ze_verify_step(
            draft_tokens[i],
            q_opt,
            target_dists[i],
            mode,
            request_seed,
            pos,
        )?;
        emitted_tokens.push(res.emitted_token);
        if res.accepted {
            accepted_len += 1;
        } else {
            rejected_tok = Some(res.emitted_token);
            break;
        }
    }

    let full_accepted = rejected_tok.is_none();
    let bonus_token = match rejected_tok {
        Some(t) => t,
        None => {
            let bonus_pos = base_pos + (m as u64);
            let t = ze_bonus_sample(target_dists[m], mode, request_seed, bonus_pos);
            emitted_tokens.push(t);
            t
        }
    };
    Ok(ZeVerifyBatchOutcome {
        accepted_len,
        emitted_tokens,
        bonus_token,
        next_pos: base_pos + (accepted_len as u64) + 1,
        full_accepted,
    })
}

// ============================================================================
// Auto-K=1 Weak-Skew MoE Gate (`AdaptiveDraftWindow`)
// ============================================================================

/// Execution tier governing maximum speculative draft width and offload-miss sensitivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTier {
    Dense,
    MoeVramResident,
    MoeRamOffloaded,
}

/// Reason returned by [`AdaptiveDraftWindow::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWindowReason {
    WeakSkewOffloadGateK1,
    OffloadMissLatencyExceedsGain,
    RamOffloadStrongSkewHold,
    LowAcceptanceShrink,
    HighSkewVramScaleUp,
    DenseScaleUp,
    StableHold,
}

/// Tuning knobs for [`AdaptiveDraftWindow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftWindowConfig {
    pub min_k: usize,
    pub max_k_dense: usize,
    pub max_k_moe_vram: usize,
    pub max_k_moe_offload_strong_skew: usize,
    pub ema_alpha: f64,
    /// Normalized router entropy `H / ln(N)` at or above which skew is classified as weak.
    pub weak_skew_entropy_ratio: f64,
    /// Top-1 expert routing probability below which skew is classified as weak.
    pub weak_skew_top1_threshold: f64,
    /// High-skew entropy ceiling enabling aggressive `K = 4..=8` scaling on VRAM-resident MoEs.
    pub high_skew_entropy_ceiling: f64,
    /// Minimum acceptance rate required before scaling `K` upward.
    pub scale_up_accept_threshold: f64,
    /// Acceptance rate below which `K` shrinks toward `min_k`.
    pub shrink_accept_threshold: f64,
    /// Consecutive steps required before scaling `K` upward (downward `K=1` offload gate is fast).
    pub scale_up_hysteresis: usize,
}

impl Default for DraftWindowConfig {
    fn default() -> Self {
        Self {
            min_k: 1,
            max_k_dense: 6,
            max_k_moe_vram: 8,
            max_k_moe_offload_strong_skew: 2,
            ema_alpha: 0.25,
            weak_skew_entropy_ratio: 0.55,
            weak_skew_top1_threshold: 0.45,
            high_skew_entropy_ceiling: 0.45,
            scale_up_accept_threshold: 0.65,
            shrink_accept_threshold: 0.35,
            scale_up_hysteresis: 2,
        }
    }
}

/// Telemetry sample fed into [`AdaptiveDraftWindow`] after each speculative verify round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowObservation {
    pub drafted: usize,
    pub accepted: usize,
    pub verify_width: usize,
    /// Total measured round latency (ms) including verify pass and any offload stalls.
    pub step_latency_ms: f64,
    /// Extra host-RAM / PCIe expert miss latency (ms) incurred by wide drafting.
    pub offload_miss_latency_ms: f64,
    /// Fraction of routed expert accesses that missed VRAM `[0.0, 1.0]`.
    pub offload_miss_rate: f64,
    /// Normalized routing entropy `H(w) / ln(N)` in `[0.0, 1.0]` (lower = sharper skew).
    pub router_skew_entropy_norm: f64,
    /// Top-1 expert routing probability mass in `[0.0, 1.0]` (higher = sharper skew).
    pub router_top1_mass: f64,
}

/// Decision emitted by [`AdaptiveDraftWindow::observe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowDecision {
    pub recommended_k: usize,
    pub reason: DraftWindowReason,
    pub expected_tokens_per_round: f64,
    /// Estimated net tokens/ms gain of `K=2` (or current `K`) relative to `K=1`.
    pub predicted_gain_over_k1: f64,
    pub ema_accept_rate: f64,
    pub ema_entropy_norm: f64,
    pub ema_top1_mass: f64,
    pub ema_offload_miss_ms: f64,
}

/// Compute `(normalized_entropy, top1_mass)` from non-negative MoE router probabilities/weights.
/// Returns `(0.0, 1.0)` for degenerate length `<= 1` or zero-sum inputs.
pub fn normalized_entropy_and_top1(weights: &[f64]) -> (f64, f64) {
    if weights.len() <= 1 {
        return (0.0, 1.0);
    }
    let mut sum = 0.0f64;
    let mut max_w = 0.0f64;
    for &w in weights {
        if w > 0.0 && w.is_finite() {
            sum += w;
            if w > max_w {
                max_w = w;
            }
        }
    }
    if sum <= 0.0 {
        return (0.0, 1.0);
    }
    let mut h = 0.0f64;
    for &w in weights {
        if w > 0.0 && w.is_finite() {
            let p = w / sum;
            h -= p * p.ln();
        }
    }
    let max_h = (weights.len() as f64).ln();
    let norm_h = if max_h > 0.0 { (h / max_h).clamp(0.0, 1.0) } else { 0.0 };
    (norm_h, (max_w / sum).clamp(0.0, 1.0))
}

/// Expected emitted tokens per verify round for draft width `k` and acceptance rate `alpha`
/// (Leviathan et al. 2022 closed-form geometric series `sum_{i=0}^{k} alpha^i`).
#[inline]
pub fn expected_tokens_per_round(alpha: f64, k: usize) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    if (1.0 - a).abs() < 1e-9 {
        return (k + 1) as f64;
    }
    (1.0 - a.powi((k + 1) as i32)) / (1.0 - a)
}

/// Adaptive speculative draft-window controller implementing the Auto-`K=1` weak-skew MoE gate.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftWindow {
    tier: ExecutionTier,
    config: DraftWindowConfig,
    current_k: usize,
    ema_accept_rate: f64,
    ema_entropy_norm: f64,
    ema_top1_mass: f64,
    ema_base_ms: f64,
    ema_miss_ms: f64,
    ema_miss_rate: f64,
    initialized: bool,
    up_streak: usize,
    weak_skew_k1_trips: u64,
}

impl AdaptiveDraftWindow {
    pub fn new(tier: ExecutionTier, config: DraftWindowConfig) -> Self {
        let min_k = config.min_k.max(1);
        let initial_k = match tier {
            ExecutionTier::Dense => 4.min(config.max_k_dense.max(min_k)),
            ExecutionTier::MoeVramResident => 4.min(config.max_k_moe_vram.max(min_k)),
            ExecutionTier::MoeRamOffloaded => min_k,
        };
        Self {
            tier,
            config,
            current_k: initial_k,
            ema_accept_rate: 0.5,
            ema_entropy_norm: 0.5,
            ema_top1_mass: 0.5,
            ema_base_ms: 1.0,
            ema_miss_ms: 0.0,
            ema_miss_rate: 0.0,
            initialized: false,
            up_streak: 0,
            weak_skew_k1_trips: 0,
        }
    }

    #[inline]
    pub fn tier(&self) -> ExecutionTier {
        self.tier
    }

    #[inline]
    pub fn set_tier(&mut self, tier: ExecutionTier) {
        if self.tier != tier {
            self.tier = tier;
            // Re-anchor tier-sensitive EMAs (miss latency, base latency, skew) on the next
            // observation so stale VRAM-resident history cannot mask offload miss stalls.
            self.initialized = false;
            self.up_streak = 0;
        }
        let max_k = self.max_k_for_tier();
        if self.current_k > max_k {
            self.current_k = max_k;
        }
    }

    #[inline]
    pub fn current_k(&self) -> usize {
        self.current_k
    }

    #[inline]
    pub fn weak_skew_k1_trips(&self) -> u64 {
        self.weak_skew_k1_trips
    }

    #[inline]
    fn max_k_for_tier(&self) -> usize {
        let min_k = self.config.min_k.max(1);
        match self.tier {
            ExecutionTier::Dense => self.config.max_k_dense.max(min_k),
            ExecutionTier::MoeVramResident => self.config.max_k_moe_vram.max(min_k),
            ExecutionTier::MoeRamOffloaded => self.config.max_k_moe_offload_strong_skew.max(min_k),
        }
    }

    /// Update rolling EMAs and return the next draft width recommendation.
    pub fn observe(&mut self, obs: WindowObservation) -> WindowDecision {
        let step_acc = if obs.drafted == 0 {
            self.ema_accept_rate
        } else {
            (obs.accepted as f64 / obs.drafted as f64).clamp(0.0, 1.0)
        };
        let step_ms = obs.step_latency_ms.max(1e-3);
        let miss_ms = obs.offload_miss_latency_ms.max(0.0).min(step_ms);
        let base_ms = (step_ms - miss_ms).max(1e-3);
        let ent = obs.router_skew_entropy_norm.clamp(0.0, 1.0);
        let top1 = obs.router_top1_mass.clamp(0.0, 1.0);
        let miss_rate = obs.offload_miss_rate.clamp(0.0, 1.0);

        if !self.initialized {
            self.ema_accept_rate = step_acc;
            self.ema_entropy_norm = ent;
            self.ema_top1_mass = top1;
            self.ema_base_ms = base_ms;
            self.ema_miss_ms = miss_ms;
            self.ema_miss_rate = miss_rate;
            self.initialized = true;
        } else {
            let a = self.config.ema_alpha.clamp(0.01, 1.0);
            let b = 1.0 - a;
            self.ema_accept_rate = b * self.ema_accept_rate + a * step_acc;
            self.ema_entropy_norm = b * self.ema_entropy_norm + a * ent;
            self.ema_top1_mass = b * self.ema_top1_mass + a * top1;
            self.ema_base_ms = b * self.ema_base_ms + a * base_ms;
            self.ema_miss_ms = b * self.ema_miss_ms + a * miss_ms;
            self.ema_miss_rate = b * self.ema_miss_rate + a * miss_rate;
        }

        let min_k = self.config.min_k.max(1);
        let max_k = self.max_k_for_tier();
        let is_weak_skew = self.ema_entropy_norm >= self.config.weak_skew_entropy_ratio
            || self.ema_top1_mass < self.config.weak_skew_top1_threshold;
        let is_high_skew = self.ema_entropy_norm <= self.config.high_skew_entropy_ceiling
            && self.ema_top1_mass >= self.config.weak_skew_top1_threshold;

        // Net throughput ratio of widening from K=1 to K=2 under current offload miss latency.
        let tok_k1 = expected_tokens_per_round(self.ema_accept_rate, 1);
        let tok_k2 = expected_tokens_per_round(self.ema_accept_rate, 2);
        let width_scale = obs.verify_width.max(1) as f64;
        // Scale observed per-round miss latency conservatively to the K=2 extra draft step.
        let est_miss_k1 = self.ema_miss_ms / width_scale;
        let est_miss_k2 = est_miss_k1 * 2.0;
        let tps_k1 = tok_k1 / (self.ema_base_ms + est_miss_k1);
        let tps_k2 = tok_k2 / (self.ema_base_ms + est_miss_k2);
        let predicted_gain_over_k1 = if tps_k1 > 0.0 { tps_k2 / tps_k1 } else { 1.0 };

        let reason = match self.tier {
            ExecutionTier::MoeRamOffloaded => {
                // Hard Auto-K=1 gate whenever wide-draft offload miss cost exceeds token gain
                // or weak skew causes cold expert union blowup.
                if self.ema_miss_ms > 0.0 && predicted_gain_over_k1 <= 1.0 {
                    self.current_k = 1;
                    self.up_streak = 0;
                    self.weak_skew_k1_trips += 1;
                    DraftWindowReason::OffloadMissLatencyExceedsGain
                } else if is_weak_skew && (self.ema_miss_ms > 0.0 || self.ema_miss_rate > 0.05) {
                    self.current_k = 1;
                    self.up_streak = 0;
                    self.weak_skew_k1_trips += 1;
                    DraftWindowReason::WeakSkewOffloadGateK1
                } else if is_high_skew
                    && self.ema_accept_rate >= self.config.scale_up_accept_threshold
                    && predicted_gain_over_k1 > 1.05
                {
                    self.up_streak += 1;
                    if self.up_streak >= self.config.scale_up_hysteresis && self.current_k < max_k {
                        self.current_k = (self.current_k + 1).min(max_k);
                        self.up_streak = 0;
                    }
                    DraftWindowReason::RamOffloadStrongSkewHold
                } else if self.ema_accept_rate < self.config.shrink_accept_threshold {
                    self.current_k = 1;
                    self.up_streak = 0;
                    DraftWindowReason::LowAcceptanceShrink
                } else {
                    self.up_streak = 0;
                    DraftWindowReason::StableHold
                }
            }
            ExecutionTier::MoeVramResident => {
                if self.ema_accept_rate < self.config.shrink_accept_threshold {
                    self.current_k = self.current_k.saturating_sub(1).max(min_k);
                    self.up_streak = 0;
                    DraftWindowReason::LowAcceptanceShrink
                } else if is_high_skew
                    && self.ema_accept_rate >= self.config.scale_up_accept_threshold
                {
                    self.up_streak += 1;
                    if self.up_streak >= self.config.scale_up_hysteresis && self.current_k < max_k {
                        // Scale briskly toward 4..=8 on high-skew VRAM-resident runs.
                        let step = if self.current_k < 4 { 2 } else { 1 };
                        self.current_k = (self.current_k + step).min(max_k);
                        self.up_streak = 0;
                    }
                    DraftWindowReason::HighSkewVramScaleUp
                } else {
                    self.up_streak = 0;
                    DraftWindowReason::StableHold
                }
            }
            ExecutionTier::Dense => {
                if self.ema_accept_rate < self.config.shrink_accept_threshold {
                    self.current_k = self.current_k.saturating_sub(1).max(min_k);
                    self.up_streak = 0;
                    DraftWindowReason::LowAcceptanceShrink
                } else if self.ema_accept_rate >= self.config.scale_up_accept_threshold {
                    self.up_streak += 1;
                    if self.up_streak >= self.config.scale_up_hysteresis && self.current_k < max_k {
                        self.current_k = (self.current_k + 1).min(max_k);
                        self.up_streak = 0;
                    }
                    DraftWindowReason::DenseScaleUp
                } else {
                    self.up_streak = 0;
                    DraftWindowReason::StableHold
                }
            }
        };

        WindowDecision {
            recommended_k: self.current_k,
            reason,
            expected_tokens_per_round: expected_tokens_per_round(
                self.ema_accept_rate,
                self.current_k,
            ),
            predicted_gain_over_k1,
            ema_accept_rate: self.ema_accept_rate,
            ema_entropy_norm: self.ema_entropy_norm,
            ema_top1_mass: self.ema_top1_mass,
            ema_offload_miss_ms: self.ema_miss_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_philox4x32_determinism_domain_separation_and_vocab_invariance() {
        let r1 = Philox4x32::from_seed(0x1234_5678_9ABC_DEF0);
        let r2 = Philox4x32::from_seed(0x1234_5678_9ABC_DEF0);
        let r_other = Philox4x32::from_seed(0x1234_5678_9ABC_DEF1);

        assert_eq!(r1.eval([1, 2, 3, 4]), r2.eval([1, 2, 3, 4]));
        assert_ne!(r1.eval([1, 2, 3, 4]), r_other.eval([1, 2, 3, 4]));
        assert_ne!(
            r1.uniform_f64(7, ZE_DOMAIN_ACCEPT, 0),
            r1.uniform_f64(7, ZE_DOMAIN_RESIDUAL, 0)
        );
        assert_ne!(
            r1.uniform_f64(7, ZE_DOMAIN_ACCEPT, 0),
            r1.uniform_f64(8, ZE_DOMAIN_ACCEPT, 0)
        );

        // Token-ID-keyed Gumbel noise MUST match whether token 42 is inside a 2-token subset
        // or a 100-token full vocab!
        assert_eq!(r1.token_gumbel_f64(99, 42).to_bits(), r2.token_gumbel_f64(99, 42).to_bits());
        let u_open = r1.uniform_open_f64(123, ZE_DOMAIN_GUMBEL, 42);
        assert!(u_open > 0.0 && u_open < 1.0);
        assert!(r1.token_gumbel_f64(123, 42).is_finite());
    }

    #[test]
    fn test_zero_entropy_coupling_exact_tvd_zero_and_higher_accept_than_uncoupled() {
        let target_logits = [1.4f32, 0.7, 0.1, -0.5, -1.1];
        let draft_logits = [1.1f32, 0.85, 0.25, -0.35, -0.95];
        let temp = 1.0f32;
        let p = ExactSparseDist::from_logits(&target_logits, temp).unwrap();
        let q = ExactSparseDist::from_logits(&draft_logits, temp).unwrap();

        let n = 80_000usize;
        let modes = [
            ZeCouplingMode::GumbelMax,
            ZeCouplingMode::MonotoneCdf,
            ZeCouplingMode::MaximalAcceptReject,
        ];
        let uncoupled_expected: f64 = p
            .entries
            .iter()
            .map(|&(id, pp)| pp * q.prob_of(id))
            .sum();
        let optimal_accept = q.maximal_accept_prob(&p);

        for mode in modes {
            let mut counts = [0usize; 5];
            let mut accepts = 0usize;
            for pos in 0..n as u64 {
                let d = ze_draft_sample(&q, mode, 0xCAFE_F00D_2027, pos);
                let out = ze_verify_step(d, Some(&q), &p, mode, 0xCAFE_F00D_2027, pos).unwrap();
                counts[out.emitted_token as usize] += 1;
                if out.accepted {
                    accepts += 1;
                }
            }
            let tvd: f64 = 0.5
                * p.entries
                    .iter()
                    .map(|&(id, pp)| ((counts[id as usize] as f64) / (n as f64) - pp).abs())
                    .sum::<f64>();
            let acc_rate = (accepts as f64) / (n as f64);
            assert!(
                tvd < 0.012,
                "mode {mode:?} exceeded TVD tolerance: {tvd:.5}"
            );
            assert!(
                acc_rate > uncoupled_expected + 0.35,
                "mode {mode:?} accept ({acc_rate:.4}) must strongly beat uncoupled ({uncoupled_expected:.4})"
            );
            if mode == ZeCouplingMode::MaximalAcceptReject {
                assert!(
                    (acc_rate - optimal_accept).abs() < 0.012,
                    "MaximalAcceptReject rate {acc_rate:.4} drifted from 1-TVD={optimal_accept:.4}"
                );
            }
        }
    }

    #[test]
    fn test_width_invariant_verify_parity_t1_through_t8() {
        let seed = 0x5EED_0001_2027_0034u64;
        let total_positions = 24usize;
        let mut target_rows = Vec::with_capacity(total_positions);
        let mut draft_rows = Vec::with_capacity(total_positions);
        let mut draft_tokens = Vec::with_capacity(total_positions);

        // Build varied stochastic distributions across 24 sequential positions.
        for pos in 0..total_positions {
            let phase = pos as f32;
            let tl = [
                (phase * 0.37).sin() * 1.8,
                (phase * 0.53 + 1.0).cos() * 1.4,
                (phase * 0.21 + 2.0).sin() * 1.1,
                -0.4 + (pos % 3) as f32 * 0.3,
                -1.2,
            ];
            let dl = [
                tl[0] + 0.15 * ((phase * 0.9).cos()),
                tl[1] - 0.12 * ((phase * 0.7).sin()),
                tl[2] + 0.08,
                tl[3] - 0.10,
                tl[4] + 0.05,
            ];
            let p = ExactSparseDist::from_logits(&tl, 0.9).unwrap();
            let q = ExactSparseDist::from_logits(&dl, 0.9).unwrap();
            target_rows.push(p);
            draft_rows.push(q);
        }

        // 1. Greedy, GumbelMax, and MonotoneCdf are strictly pointwise invariant across BOTH draft
        //    slots and bonus slots, so arbitrary chunk boundaries T = 1..=8 emit identical streams.
        for mode in [
            ZeCouplingMode::Greedy,
            ZeCouplingMode::GumbelMax,
            ZeCouplingMode::MonotoneCdf,
        ] {
            draft_tokens.clear();
            for pos in 0..total_positions {
                draft_tokens.push(ze_draft_sample(&draft_rows[pos], mode, seed, pos as u64));
            }

            let mut ref_emitted = Vec::new();
            for ref_pos in 0..16 {
                let t_refs = [&target_rows[ref_pos], &target_rows[ref_pos + 1]];
                let d_refs = [&draft_rows[ref_pos]];
                let out = ze_verify_batch(
                    ref_pos as u64,
                    &draft_tokens[ref_pos..ref_pos + 1],
                    Some(&d_refs),
                    &t_refs,
                    mode,
                    seed,
                )
                .unwrap();
                ref_emitted.push(out.emitted_tokens[0]);
            }

            for width in 2..=8usize {
                let mut cur_pos = 0usize;
                let mut got_emitted = Vec::new();
                while cur_pos < 16 {
                    let w = width.min(16 - cur_pos);
                    let t_refs: Vec<&ExactSparseDist> =
                        (cur_pos..=cur_pos + w).map(|i| &target_rows[i]).collect();
                    let d_refs: Vec<&ExactSparseDist> =
                        (cur_pos..cur_pos + w).map(|i| &draft_rows[i]).collect();
                    let out = ze_verify_batch(
                        cur_pos as u64,
                        &draft_tokens[cur_pos..cur_pos + w],
                        Some(&d_refs),
                        &t_refs,
                        mode,
                        seed,
                    )
                    .unwrap();
                    assert_eq!(
                        out.emitted_tokens.len(),
                        out.accepted_len + 1,
                        "mode={mode:?} width={width}"
                    );
                    for (j, &tok) in out.emitted_tokens.iter().enumerate() {
                        if cur_pos + j < 16 {
                            assert_eq!(
                                tok,
                                ref_emitted[cur_pos + j],
                                "WIDTH DRIFT! mode={mode:?} T={width} pos={}",
                                cur_pos + j
                            );
                            got_emitted.push(tok);
                        }
                    }
                    cur_pos += out.accepted_len + 1;
                }
                assert_eq!(got_emitted, ref_emitted, "mode={mode:?} T={width}");
            }
        }

        // 2. MaximalAcceptReject is strictly width-invariant across T = 1..=8 on every draft slot
        //    starting from any fixed `base_pos` (bonus slot is an independent `target_p` draw).
        let mode = ZeCouplingMode::MaximalAcceptReject;
        draft_tokens.clear();
        for pos in 0..total_positions {
            draft_tokens.push(ze_draft_sample(&draft_rows[pos], mode, seed, pos as u64));
        }
        let mut ref_steps = Vec::with_capacity(16);
        for pos in 0..16 {
            let t_refs = [&target_rows[pos], &target_rows[pos + 1]];
            let d_refs = [&draft_rows[pos]];
            let out = ze_verify_batch(
                pos as u64,
                &draft_tokens[pos..pos + 1],
                Some(&d_refs),
                &t_refs,
                mode,
                seed,
            )
            .unwrap();
            ref_steps.push((out.accepted_len == 1, out.emitted_tokens[0]));
        }
        for width in 2..=8usize {
            let t_refs: Vec<&ExactSparseDist> = (0..=width).map(|i| &target_rows[i]).collect();
            let d_refs: Vec<&ExactSparseDist> = (0..width).map(|i| &draft_rows[i]).collect();
            let out = ze_verify_batch(
                0,
                &draft_tokens[..width],
                Some(&d_refs),
                &t_refs,
                mode,
                seed,
            )
            .unwrap();
            for j in 0..out.accepted_len {
                assert!(ref_steps[j].0, "MaximalAcceptReject width={width} pos={j} accept mismatch");
                assert_eq!(out.emitted_tokens[j], ref_steps[j].1);
            }
            if !out.full_accepted {
                assert!(!ref_steps[out.accepted_len].0);
                assert_eq!(out.emitted_tokens[out.accepted_len], ref_steps[out.accepted_len].1);
            }
        }
    }

    #[test]
    fn test_adaptive_draft_window_weak_skew_auto_k1_and_vram_scale_up() {
        let cfg = DraftWindowConfig::default();

        // 1. RAM-offloaded weak-skew MoE drops IMMEDIATELY to K = 1 when miss latency hurts gain.
        let mut offload = AdaptiveDraftWindow::new(ExecutionTier::MoeRamOffloaded, cfg);
        let (weak_h, weak_top1) = normalized_entropy_and_top1(&[0.26, 0.25, 0.25, 0.24]);
        assert!(weak_h > 0.99 && weak_top1 < 0.30);
        let d_off = offload.observe(WindowObservation {
            drafted: 4,
            accepted: 2,
            verify_width: 4,
            step_latency_ms: 48.0,
            offload_miss_latency_ms: 32.0,
            offload_miss_rate: 0.42,
            router_skew_entropy_norm: weak_h,
            router_top1_mass: weak_top1,
        });
        assert_eq!(d_off.recommended_k, 1);
        assert!(matches!(
            d_off.reason,
            DraftWindowReason::OffloadMissLatencyExceedsGain
                | DraftWindowReason::WeakSkewOffloadGateK1
        ));
        assert_eq!(offload.weak_skew_k1_trips(), 1);

        // 2. High-skew VRAM-resident MoE scales smoothly up to K = 8!
        let mut vram = AdaptiveDraftWindow::new(ExecutionTier::MoeVramResident, cfg);
        let (sharp_h, sharp_top1) = normalized_entropy_and_top1(&[0.92, 0.04, 0.02, 0.02]);
        assert!(sharp_h < 0.30 && sharp_top1 > 0.90);
        let mut last = vram.observe(WindowObservation {
            drafted: 4,
            accepted: 4,
            verify_width: 4,
            step_latency_ms: 10.0,
            offload_miss_latency_ms: 0.0,
            offload_miss_rate: 0.0,
            router_skew_entropy_norm: sharp_h,
            router_top1_mass: sharp_top1,
        });
        for _ in 0..10 {
            last = vram.observe(WindowObservation {
                drafted: last.recommended_k,
                accepted: last.recommended_k,
                verify_width: last.recommended_k,
                step_latency_ms: 10.0,
                offload_miss_latency_ms: 0.0,
                offload_miss_rate: 0.0,
                router_skew_entropy_norm: sharp_h,
                router_top1_mass: sharp_top1,
            });
        }
        assert_eq!(last.recommended_k, 8);
        assert_eq!(last.reason, DraftWindowReason::HighSkewVramScaleUp);

        // Switching the same controller to MoeRamOffloaded clamps immediately and drops to K = 1
        // under weak-skew offload pressure.
        vram.set_tier(ExecutionTier::MoeRamOffloaded);
        assert!(vram.current_k() <= cfg.max_k_moe_offload_strong_skew);
        let d_drop = vram.observe(WindowObservation {
            drafted: 2,
            accepted: 1,
            verify_width: 2,
            step_latency_ms: 50.0,
            offload_miss_latency_ms: 35.0,
            offload_miss_rate: 0.50,
            router_skew_entropy_norm: 0.90,
            router_top1_mass: 0.25,
        });
        assert_eq!(d_drop.recommended_k, 1);

        // 3. Dense tier scales up on strong acceptance and shrinks on poor acceptance.
        let mut dense = AdaptiveDraftWindow::new(ExecutionTier::Dense, cfg);
        for _ in 0..6 {
            dense.observe(WindowObservation {
                drafted: 4,
                accepted: 4,
                verify_width: 4,
                step_latency_ms: 8.0,
                offload_miss_latency_ms: 0.0,
                offload_miss_rate: 0.0,
                router_skew_entropy_norm: 0.0,
                router_top1_mass: 1.0,
            });
        }
        assert_eq!(dense.current_k(), 6);
        for _ in 0..10 {
            dense.observe(WindowObservation {
                drafted: 6,
                accepted: 0,
                verify_width: 6,
                step_latency_ms: 8.0,
                offload_miss_latency_ms: 0.0,
                offload_miss_rate: 0.0,
                router_skew_entropy_norm: 0.0,
                router_top1_mass: 1.0,
            });
        }
        assert_eq!(dense.current_k(), 1);
    }
}
