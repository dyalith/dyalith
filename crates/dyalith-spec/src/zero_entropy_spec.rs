//! Zero-Entropy Deterministic Speculative Verifier and `DFlash-2` Block-Verify Scheduler.
//!
//! ## Scientific Lineage
//! - **Zero-Entropy Speculative Decoding** (`arXiv:2612.25280`, 2026) — couples drafter and target
//!   sampling via a deterministic RNG stream keyed by `(request_seed, token_pos)` so verification
//!   remains strictly lossless (zero distribution drift), avoids sending full `q` logits over the
//!   wire in Gumbel-coupled mode, and greatly exceeds uncoupled exact-match acceptance (`Σ p_i q_i`)
//!   while `u_pos` accept/reject attains the single-step coupling bound `1 - TVD(p, q)`.
//! - **`DFlash-2` / `Plasm` Single-Read Block Verification** (2026) — verifies a block of
//!   `B ∈ {4, 8, 16}` draft tokens in one weight pass (`B = 8` default) and supports both native
//!   `NextN` MTP heads and external 5-layer `DFlash-2` drafters.
//! - **A. A. Markov** (1906), **Y. Weng, Q. Hu, & T. Yairi** (`UniVer`, `arXiv:2605.04543`, 2026),
//!   and **H. Zhou, H. Wang, & X. Wang** (`TreeSpark`, `arXiv:2609.22098`, 2026). See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

/// Default `DFlash-2` block verification size (`B = 8`).
pub const DEFAULT_DFLASH2_BLOCK_SIZE: usize = 8;

/// Default depth of an external `DFlash-2` drafter backbone.
pub const DEFAULT_DFLASH2_DRAFTER_LAYERS: usize = 5;

/// Domain separators so independent RNG draws at the same `(request_seed, token_pos)` never alias.
const DOMAIN_GUMBEL: u64 = 0x4755_4D42_454C_5F31;
const DOMAIN_ACCEPT: u64 = 0x4143_4345_5054_5F31;
const DOMAIN_RESIDUAL: u64 = 0x5245_5349_4455_5F31;
const DOMAIN_DIRECT: u64 = 0x4449_5245_4354_5F31;

/// One step of the `SplitMix64` bijective mixer (Steele et al., 2014).
#[inline]
pub const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic PRNG (`xoshiro256**`) seeded by `(request_seed, token_pos, domain)` via `SplitMix64`.
///
/// The target model and speculative drafter construct identical instances for any `(request_seed,
/// token_pos)` pair, independent of batch order or prior speculative rollbacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroEntropyRng {
    s: [u64; 4],
}

impl ZeroEntropyRng {
    /// Construct a deterministic stream for `(request_seed, token_pos)`.
    pub fn new(request_seed: u64, token_pos: usize) -> Self {
        Self::with_domain(request_seed, token_pos, DOMAIN_DIRECT)
    }

    /// Construct a domain-separated deterministic stream for `(request_seed, token_pos, domain)`.
    pub fn with_domain(request_seed: u64, token_pos: usize, domain: u64) -> Self {
        let mut seed = request_seed ^ (token_pos as u64).rotate_left(17) ^ domain;
        let s0 = splitmix64_next(&mut seed);
        let s1 = splitmix64_next(&mut seed);
        let s2 = splitmix64_next(&mut seed);
        let s3 = splitmix64_next(&mut seed);
        // `xoshiro256**` must never enter the all-zero state.
        let s = if (s0 | s1 | s2 | s3) == 0 {
            [0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, 1]
        } else {
            [s0, s1, s2, s3]
        };
        Self { s }
    }

    /// Generate the next 64-bit output (`xoshiro256**`, Blackman & Vigna).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0.0, 1.0)` with full 53-bit IEEE significand precision.
    #[inline]
    pub fn next_uniform_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f64` strictly inside `(0.0, 1.0)` (safe for logarithms and Gumbel transforms).
    #[inline]
    pub fn next_uniform_open_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Standard `Gumbel(0, 1)` sample `-ln(-ln(u))`.
    #[inline]
    pub fn next_gumbel_f64(&mut self) -> f64 {
        let u = self.next_uniform_open_f64();
        -(-u.ln()).ln()
    }
}

/// Shared uniform threshold `u_pos ∈ [0.0, 1.0)` for `(request_seed, token_pos)`.
#[inline]
pub fn uniform_for_accept(request_seed: u64, token_pos: usize) -> f64 {
    ZeroEntropyRng::with_domain(request_seed, token_pos, DOMAIN_ACCEPT).next_uniform_f64()
}

/// Deterministic argmax over `logits` (lowest index breaks ties).
pub fn argmax_logits(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() {
        return Err("logits must be non-empty".to_string());
    }
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    if !best_val.is_finite() {
        return Err("logits[0] is non-finite".to_string());
    }
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if !v.is_finite() {
            return Err(format!("logits[{i}] is non-finite"));
        }
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Ok(best_idx as u32)
}

/// Convert `logits` into normalized `f64` probabilities via numerically stable softmax.
pub fn softmax_f64(logits: &[f32], temperature: f32) -> Result<Vec<f64>, String> {
    if logits.is_empty() {
        return Err("logits must be non-empty".to_string());
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!("invalid temperature {temperature}"));
    }
    if temperature == 0.0 {
        let idx = argmax_logits(logits)? as usize;
        let mut out = vec![0.0f64; logits.len()];
        out[idx] = 1.0;
        return Ok(out);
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
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let p = ((v as f64) * inv_t - max_s).exp();
        probs.push(p);
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err("softmax denominator is invalid".to_string());
    }
    let inv_sum = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }
    Ok(probs)
}

/// Sample one token index from a non-negative probability vector using `u ∈ [0, 1)`.
pub fn sample_from_probs_f64(probs: &[f64], u: f64) -> Result<u32, String> {
    if probs.is_empty() {
        return Err("probs must be non-empty".to_string());
    }
    let sum: f64 = probs.iter().copied().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err("probs sum must be finite and > 0".to_string());
    }
    let target = u.clamp(0.0, 1.0 - f64::EPSILON) * sum;
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p < 0.0 || !p.is_finite() {
            return Err(format!("probs[{i}]={p} must be finite and >= 0"));
        }
        if p > 0.0 {
            last_nonzero = i;
        }
        cdf += p;
        if target < cdf {
            return Ok(i as u32);
        }
    }
    Ok(last_nonzero as u32)
}

/// Sample a token via deterministic `Gumbel-max` keyed by `(request_seed, token_pos)`.
///
/// Uses the greedy fast-path when `temperature == 0.0`. For `temperature > 0.0`,
/// `argmax_i (logits[i] / T + G_i)` produces an exact categorical sample from `softmax(logits / T)`.
pub fn gumbel_max_sample(
    logits: &[f32],
    temperature: f32,
    request_seed: u64,
    token_pos: usize,
) -> Result<u32, String> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!("invalid temperature {temperature}"));
    }
    if temperature == 0.0 {
        return argmax_logits(logits);
    }
    if logits.is_empty() {
        return Err("logits must be non-empty".to_string());
    }
    let inv_t = 1.0 / (temperature as f64);
    let mut rng = ZeroEntropyRng::with_domain(request_seed, token_pos, DOMAIN_GUMBEL);
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("logits[{i}] is non-finite"));
        }
        let score = (v as f64) * inv_t + rng.next_gumbel_f64();
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    Ok(best_idx as u32)
}

/// Outcome of verifying one speculative draft position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepVerifyDecision {
    /// Draft token matched the exact target draw; advance to the next draft position.
    Accept(u32),
    /// Draft token was rejected; emit this exact replacement token and roll back the tail.
    Reject { replacement: u32 },
}

/// Exact lossless verification at one position via shared-seed `Gumbel-max` coupling.
///
/// Both drafter and verifier draw the identical Gumbel noise vector from `(request_seed, token_pos)`.
/// The target distribution marginal is exact (`P(output = k) = softmax(target_logits / T)[k]`).
pub fn verify_step_gumbel_coupled(
    draft_token: u32,
    target_logits: &[f32],
    temperature: f32,
    request_seed: u64,
    token_pos: usize,
) -> Result<StepVerifyDecision, String> {
    let target_token = gumbel_max_sample(target_logits, temperature, request_seed, token_pos)?;
    if draft_token == target_token {
        Ok(StepVerifyDecision::Accept(draft_token))
    } else {
        Ok(StepVerifyDecision::Reject { replacement: target_token })
    }
}

/// Exact lossless acceptance/rejection sampling at one position using deterministic `u_pos`.
///
/// Accepts `draft_token` iff `u_pos < min(1, p[draft] / q[draft])`. On rejection, samples from the
/// normalized residual distribution `max(0, p[i] - q[i])` using the deterministic residual stream.
/// When `temperature == 0.0`, runs the greedy fast-path.
pub fn verify_step_accept_reject(
    draft_token: u32,
    draft_probs: &[f64],
    target_probs: &[f64],
    temperature: f32,
    request_seed: u64,
    token_pos: usize,
) -> Result<StepVerifyDecision, String> {
    if draft_probs.len() != target_probs.len() || target_probs.is_empty() {
        return Err("draft_probs and target_probs must be non-empty and equal length".to_string());
    }
    let d_idx = draft_token as usize;
    if d_idx >= target_probs.len() {
        return Err(format!(
            "draft_token {draft_token} out of vocab range {}",
            target_probs.len()
        ));
    }
    if temperature == 0.0 {
        let mut best_idx = 0usize;
        let mut best_p = target_probs[0];
        for (i, &p) in target_probs.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
        }
        return if d_idx == best_idx {
            Ok(StepVerifyDecision::Accept(draft_token))
        } else {
            Ok(StepVerifyDecision::Reject { replacement: best_idx as u32 })
        };
    }

    let p_d = target_probs[d_idx];
    let q_d = draft_probs[d_idx];
    if !p_d.is_finite() || !q_d.is_finite() || p_d < 0.0 || q_d < 0.0 {
        return Err("probabilities must be finite and non-negative".to_string());
    }

    let accept_prob = if q_d == 0.0 {
        if p_d == 0.0 { 0.0 } else { 1.0 }
    } else {
        (p_d / q_d).min(1.0)
    };
    let u_pos = uniform_for_accept(request_seed, token_pos);
    if u_pos < accept_prob {
        return Ok(StepVerifyDecision::Accept(draft_token));
    }

    let mut residual = Vec::with_capacity(target_probs.len());
    let mut res_sum = 0.0f64;
    for (&p, &q) in target_probs.iter().zip(draft_probs.iter()) {
        let r = (p - q).max(0.0);
        residual.push(r);
        res_sum += r;
    }
    let u_res = ZeroEntropyRng::with_domain(request_seed, token_pos, DOMAIN_RESIDUAL).next_uniform_f64();
    let replacement = if res_sum > 0.0 {
        sample_from_probs_f64(&residual, u_res)?
    } else {
        // Numerical tie guard when p and q are identical up to rounding.
        sample_from_probs_f64(target_probs, u_res)?
    };
    Ok(StepVerifyDecision::Reject { replacement })
}

/// Supported `DFlash-2` block-verify batch widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2BlockSize {
    B4 = 4,
    B8 = 8,
    B16 = 16,
}

impl DFlash2BlockSize {
    #[inline]
    pub const fn len(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        false
    }
}

impl Default for DFlash2BlockSize {
    fn default() -> Self {
        Self::B8
    }
}

/// Drafter backend attached to [`DFlash2BlockVerifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    /// Native `NextN` MTP head inside the backbone checkpoint.
    NativeNextN { mtp_layer: usize },
    /// External `DFlash-2` drafter model (default 5 layers).
    DFlash2External { num_layers: usize },
}

impl Default for DrafterKind {
    fn default() -> Self {
        Self::DFlash2External { num_layers: DEFAULT_DFLASH2_DRAFTER_LAYERS }
    }
}

/// Verification sampling mode for [`DFlash2BlockVerifier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZeroEntropyMode {
    /// Greedy argmax fast-path (`T == 0.0`).
    Greedy,
    /// Shared-seed `Gumbel-max` coupling (`arXiv:2612.25280`).
    GumbelCoupled { temperature: f32 },
    /// Deterministic `u_pos` residual accept/reject sampling.
    SharedUniformAcceptReject { temperature: f32 },
}

impl ZeroEntropyMode {
    #[inline]
    pub fn temperature(self) -> f32 {
        match self {
            Self::Greedy => 0.0,
            Self::GumbelCoupled { temperature } | Self::SharedUniformAcceptReject { temperature } => {
                temperature
            }
        }
    }
}

/// Exact rollback state produced after verifying one draft block on a hybrid model
/// (Gated DeltaNet recurrent state + Full Attention KV cache).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockVerifyOutcome {
    /// Number of accepted draft tokens in `0..=draft_tokens.len()`.
    pub accepted_len: usize,
    /// Committed token stream for this round (`draft[..accepted_len]` + `bonus_token`).
    pub committed_tokens: Vec<u32>,
    /// Replacement token on rejection, or bonus token from row `len` when all drafts match.
    pub bonus_token: u32,
    /// KV cache length to retain before feeding `bonus_token` (`base_pos + accepted_len`).
    pub kv_rollback_to: usize,
    /// Index of the DeltaNet recurrent snapshot to restore (`0` = pre-block base snapshot,
    /// `k` = snapshot after draft token `k - 1`).
    pub deltanet_snapshot_idx: usize,
    /// Sequence position assigned to `bonus_token` (`base_pos + accepted_len`).
    pub bonus_token_pos: usize,
    /// Total sequence length after `bonus_token` is appended (`base_pos + accepted_len + 1`).
    pub next_seq_len: usize,
    /// True when every draft token in the block was accepted.
    pub full_block_accepted: bool,
}

/// Telemetry counters for [`DFlash2BlockVerifier`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifierStats {
    pub blocks_verified: u64,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_emitted: u64,
}

impl VerifierStats {
    /// Fraction of drafted tokens accepted in `[0.0, 1.0]`.
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafts == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafts as f64)
        }
    }

    /// Mean accepted drafts per verification block.
    pub fn mean_accept_len(&self) -> f64 {
        if self.blocks_verified == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.blocks_verified as f64)
        }
    }
}

/// State machine verifying a block of `B ∈ {4, 8, 16}` draft tokens in one weight pass.
#[derive(Debug, Clone)]
pub struct DFlash2BlockVerifier {
    request_seed: u64,
    block_size: DFlash2BlockSize,
    drafter: DrafterKind,
    mode: ZeroEntropyMode,
    stats: VerifierStats,
}

impl DFlash2BlockVerifier {
    /// Construct a new verifier bound to `request_seed`.
    pub fn new(
        request_seed: u64,
        block_size: DFlash2BlockSize,
        drafter: DrafterKind,
        mode: ZeroEntropyMode,
    ) -> Result<Self, String> {
        let t = mode.temperature();
        if !t.is_finite() || t < 0.0 {
            return Err(format!("invalid verifier temperature {t}"));
        }
        if let DrafterKind::DFlash2External { num_layers } = drafter {
            if num_layers == 0 {
                return Err("DFlash2External num_layers must be > 0".to_string());
            }
        }
        Ok(Self {
            request_seed,
            block_size,
            drafter,
            mode,
            stats: VerifierStats::default(),
        })
    }

    #[inline]
    pub const fn request_seed(&self) -> u64 {
        self.request_seed
    }

    #[inline]
    pub const fn block_size(&self) -> DFlash2BlockSize {
        self.block_size
    }

    #[inline]
    pub const fn drafter(&self) -> DrafterKind {
        self.drafter
    }

    #[inline]
    pub const fn mode(&self) -> ZeroEntropyMode {
        self.mode
    }

    #[inline]
    pub const fn stats(&self) -> VerifierStats {
        self.stats
    }

    /// Verify `draft_tokens` (`len <= B`) against `target_logits` (`len == draft_tokens.len() + 1`).
    ///
    /// Row `i` of `target_logits` verifies `draft_tokens[i]` at position `base_pos + i`.
    /// Row `draft_tokens.len()` supplies the bonus token when all drafts are accepted.
    ///
    /// When `mode` is [`ZeroEntropyMode::SharedUniformAcceptReject`], `draft_probs` must contain
    /// one normalized probability slice per draft token (matching `target_logits[i].len()`).
    /// When `deltanet_snapshot_slots` is provided, it must have length `draft_tokens.len() + 1`
    /// where index `0` is the pre-draft snapshot slot and index `k` is the snapshot slot after
    /// draft token `k - 1`.
    pub fn verify_block(
        &mut self,
        base_pos: usize,
        draft_tokens: &[u32],
        target_logits: &[&[f32]],
        draft_probs: Option<&[&[f64]]>,
        deltanet_snapshot_slots: Option<&[usize]>,
    ) -> Result<BlockVerifyOutcome, String> {
        let m = draft_tokens.len();
        if m > self.block_size.len() {
            return Err(format!(
                "draft block len {m} exceeds configured block_size {}",
                self.block_size.len()
            ));
        }
        if target_logits.len() != m + 1 {
            return Err(format!(
                "expected {} target logit rows (m + 1), got {}",
                m + 1,
                target_logits.len()
            ));
        }
        if let Some(slots) = deltanet_snapshot_slots {
            if slots.len() != m + 1 {
                return Err(format!(
                    "expected {} DeltaNet snapshot slots (m + 1), got {}",
                    m + 1,
                    slots.len()
                ));
            }
        }
        if matches!(self.mode, ZeroEntropyMode::SharedUniformAcceptReject { .. }) {
            let dp = draft_probs.ok_or_else(|| {
                "SharedUniformAcceptReject mode requires draft_probs".to_string()
            })?;
            if dp.len() != m {
                return Err(format!("expected {m} draft_probs rows, got {}", dp.len()));
            }
        }

        let mut accepted_len = 0usize;
        let mut committed_tokens = Vec::with_capacity(m + 1);
        let mut bonus_token_opt: Option<u32> = None;

        for i in 0..m {
            let pos = base_pos + i;
            let draft_tok = draft_tokens[i];
            let decision = match self.mode {
                ZeroEntropyMode::Greedy => {
                    verify_step_gumbel_coupled(draft_tok, target_logits[i], 0.0, self.request_seed, pos)?
                }
                ZeroEntropyMode::GumbelCoupled { temperature } => {
                    verify_step_gumbel_coupled(
                        draft_tok,
                        target_logits[i],
                        temperature,
                        self.request_seed,
                        pos,
                    )?
                }
                ZeroEntropyMode::SharedUniformAcceptReject { temperature } => {
                    let target_probs = softmax_f64(target_logits[i], temperature)?;
                    let dp = draft_probs.unwrap()[i];
                    verify_step_accept_reject(
                        draft_tok,
                        dp,
                        &target_probs,
                        temperature,
                        self.request_seed,
                        pos,
                    )?
                }
            };

            match decision {
                StepVerifyDecision::Accept(tok) => {
                    committed_tokens.push(tok);
                    accepted_len += 1;
                }
                StepVerifyDecision::Reject { replacement } => {
                    committed_tokens.push(replacement);
                    bonus_token_opt = Some(replacement);
                    break;
                }
            }
        }

        let full_block_accepted = bonus_token_opt.is_none();
        let bonus_token = match bonus_token_opt {
            Some(tok) => tok,
            None => {
                let bonus_pos = base_pos + m;
                let tok = match self.mode {
                    ZeroEntropyMode::Greedy => argmax_logits(target_logits[m])?,
                    ZeroEntropyMode::GumbelCoupled { temperature } => {
                        gumbel_max_sample(target_logits[m], temperature, self.request_seed, bonus_pos)?
                    }
                    ZeroEntropyMode::SharedUniformAcceptReject { temperature } => {
                        if temperature == 0.0 {
                            argmax_logits(target_logits[m])?
                        } else {
                            let target_probs = softmax_f64(target_logits[m], temperature)?;
                            let u = ZeroEntropyRng::with_domain(
                                self.request_seed,
                                bonus_pos,
                                DOMAIN_RESIDUAL,
                            )
                            .next_uniform_f64();
                            sample_from_probs_f64(&target_probs, u)?
                        }
                    }
                };
                committed_tokens.push(tok);
                tok
            }
        };

        let kv_rollback_to = base_pos + accepted_len;
        let deltanet_snapshot_idx = match deltanet_snapshot_slots {
            Some(slots) => slots[accepted_len],
            None => accepted_len,
        };

        self.stats.blocks_verified += 1;
        self.stats.total_drafts += m as u64;
        self.stats.total_accepted += accepted_len as u64;
        self.stats.total_emitted += committed_tokens.len() as u64;

        Ok(BlockVerifyOutcome {
            accepted_len,
            committed_tokens,
            bonus_token,
            kv_rollback_to,
            deltanet_snapshot_idx,
            bonus_token_pos: kv_rollback_to,
            next_seq_len: kv_rollback_to + 1,
            full_block_accepted,
        })
    }
}

/// Outcome of testing one tree sibling with scalar residual tracking without replacement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarSiblingOutcome {
    /// True when the sibling token is accepted.
    pub accepted: bool,
    /// Exact acceptance probability used (`min(1, rem_p_norm / draft_p_norm)`).
    pub accept_prob: f64,
    /// Effective unnormalized residual probability `max(0, target_j - residual_scale * draft_j)`.
    pub rem_prob_j: f64,
    /// Updated scalar residual multiplier after the step (unchanged on accept, incremented on reject).
    pub new_residual_scale: f64,
}

/// Token protection policy forbidding near-tie speculative relaxation on structural tokens
/// such as Markdown code fences and XML/tool/thinking delimiters.
#[derive(Debug, Clone, Default)]
pub struct MarginProtection {
    protected_tokens: Vec<u32>,
}

impl MarginProtection {
    /// Default structural delimiter strings protected against near-tie relaxation.
    pub const DEFAULT_PROTECTED_STRINGS: &'static [&'static str] = &[
        "```",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    ];

    /// Construct an empty protection set.
    pub fn empty() -> Self {
        Self { protected_tokens: Vec::new() }
    }

    /// Construct a protection set directly from token IDs (sorted and deduplicated).
    pub fn from_token_ids(mut ids: Vec<u32>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        Self { protected_tokens: ids }
    }

    /// Populate protected token IDs by matching substrings from [`Self::DEFAULT_PROTECTED_STRINGS`].
    pub fn from_vocab_entries(entries: &[(u32, &str)]) -> Self {
        let mut ids = Vec::new();
        for &(id, piece) in entries {
            if Self::DEFAULT_PROTECTED_STRINGS
                .iter()
                .any(|pat| piece.contains(pat))
            {
                ids.push(id);
            }
        }
        Self::from_token_ids(ids)
    }

    /// Check whether `token_id` is protected against near-tie relaxation.
    #[inline]
    pub fn is_protected(&self, token_id: u32) -> bool {
        self.protected_tokens.binary_search(&token_id).is_ok()
    }

    /// Return `true` only when `token_id` is NOT protected and `|target_p - runner_up_p| <= margin_eps`.
    #[inline]
    pub fn should_relax_near_tie(
        &self,
        token_id: u32,
        target_p: f64,
        runner_up_p: f64,
        margin_eps: f64,
    ) -> bool {
        if self.is_protected(token_id) || margin_eps <= 0.0 {
            return false;
        }
        (target_p - runner_up_p).abs() <= margin_eps
    }

    /// Number of protected token IDs registered.
    #[inline]
    pub fn len(&self) -> usize {
        self.protected_tokens.len()
    }

    /// True if no token IDs are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.protected_tokens.is_empty()
    }
}

/// O(1)-state scalar residual tracker for Basalt-style speculative tree verification without
/// replacement.
///
/// Replaces `O(k)` `left[]` / `removed[]` arrays using the exact telescoping identity:
/// `max(0, max(0, p[j] - c1 * q[j]) - c2 * q[j]) == max(0, p[j] - (c1 + c2) * q[j])`.
/// A single `residual_scale` tracks the cumulative subtracted draft multiple across rejected
/// siblings while automatically zeroing every rejected token (since rejection implies
/// `p_t[s] < q_t[s]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarResidualState {
    pub residual_scale: f64,
    pub remaining_draft_mass: f64,
}

impl Default for ScalarResidualState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScalarResidualState {
    #[inline]
    pub const fn new() -> Self {
        Self { residual_scale: 0.0, remaining_draft_mass: 1.0 }
    }

    /// Effective unnormalized residual probability `max(0, target_j - residual_scale * draft_j)`.
    #[inline]
    pub fn rem_prob(&self, target_j: f64, draft_j: f64) -> f64 {
        (target_j - self.residual_scale * draft_j).max(0.0)
    }

    /// Sum of remaining unnormalized residual mass across `target` and `draft`.
    pub fn residual_mass(&self, target: &[f64], draft: &[f64]) -> f64 {
        target
            .iter()
            .zip(draft.iter())
            .map(|(&p, &q)| self.rem_prob(p, q))
            .sum()
    }
}

/// Verify one distinct tree sibling using **O(1) scalar residual tracking** without replacement.
///
/// Given unnormalized residual state `state`, total current residual mass `rem_mass`,
/// candidate sibling `(target_j, draft_j)`, and uniform draw `u ∈ [0.0, 1.0)`:
/// - Computes `rem_prob_j = max(0, target_j - state.residual_scale * draft_j)`.
/// - Computes `accept_prob = min(1.0, (rem_prob_j / rem_mass) / (draft_j / state.remaining_draft_mass))`.
/// - On acceptance (`u < accept_prob`), leaves `state` unchanged.
/// - On rejection, updates `state.residual_scale += rem_mass / state.remaining_draft_mass` and
///   `state.remaining_draft_mass = (state.remaining_draft_mass - draft_j).max(0.0)` in **O(1)**.
pub fn accept_tree_sibling_scalar(
    state: &mut ScalarResidualState,
    rem_mass: f64,
    target_j: f64,
    draft_j: f64,
    u: f64,
) -> Result<ScalarSiblingOutcome, String> {
    if !target_j.is_finite()
        || !draft_j.is_finite()
        || !rem_mass.is_finite()
        || !u.is_finite()
        || target_j < 0.0
        || draft_j < 0.0
        || rem_mass < 0.0
    {
        return Err("accept_tree_sibling_scalar received invalid negative or non-finite input".to_string());
    }
    let rem_prob_j = state.rem_prob(target_j, draft_j);
    if rem_mass == 0.0 || draft_j == 0.0 || state.remaining_draft_mass <= 0.0 {
        return Ok(ScalarSiblingOutcome {
            accepted: false,
            accept_prob: 0.0,
            rem_prob_j,
            new_residual_scale: state.residual_scale,
        });
    }
    let p_norm = rem_prob_j / rem_mass;
    let q_norm = draft_j / state.remaining_draft_mass;
    let accept_prob = (p_norm / q_norm).min(1.0);
    let accepted = u < accept_prob;
    if !accepted {
        state.residual_scale += rem_mass / state.remaining_draft_mass;
        state.remaining_draft_mass = (state.remaining_draft_mass - draft_j).max(0.0);
    }
    Ok(ScalarSiblingOutcome {
        accepted,
        accept_prob,
        rem_prob_j,
        new_residual_scale: state.residual_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_entropy_rng_bit_exact_determinism() {
        let mut r1 = ZeroEntropyRng::new(0xDEAD_BEEF_1234_5678, 42);
        let mut r2 = ZeroEntropyRng::new(0xDEAD_BEEF_1234_5678, 42);
        let mut r_other_pos = ZeroEntropyRng::new(0xDEAD_BEEF_1234_5678, 43);
        let mut r_other_seed = ZeroEntropyRng::new(0xDEAD_BEEF_1234_5679, 42);

        for _ in 0..32 {
            let a = r1.next_u64();
            let b = r2.next_u64();
            assert_eq!(a, b);
            assert_ne!(a, r_other_pos.next_u64());
            assert_ne!(a, r_other_seed.next_u64());
        }

        let logits = [0.2f32, 1.5, -0.3, 1.4, 0.0];
        let g0 = gumbel_max_sample(&logits, 0.8, 99, 7).unwrap();
        let g1 = gumbel_max_sample(&logits, 0.8, 99, 7).unwrap();
        assert_eq!(g0, g1);
        assert_eq!(gumbel_max_sample(&logits, 0.0, 99, 7).unwrap(), 1);
    }

    #[test]
    fn test_exact_target_distribution_zero_drift_and_gumbel_accept_gain() {
        // Target distribution p and imperfect draft distribution q over 4 tokens.
        let target_logits = [1.2f32, 0.4, -0.2, -0.8];
        let draft_logits = [0.8f32, 0.7, 0.1, -0.6];
        let temp = 1.0f32;
        let p = softmax_f64(&target_logits, temp).unwrap();
        let q = softmax_f64(&draft_logits, temp).unwrap();

        let n = 50_000usize;
        let mut counts_gumbel = [0usize; 4];
        let mut counts_ar = [0usize; 4];
        let mut acc_gumbel = 0usize;
        let mut acc_ar = 0usize;
        let mut acc_uncoupled_exact = 0usize;

        for pos in 0..n {
            // Coupled draft & target share `(seed, pos)` for Gumbel-max (Zero-Entropy!).
            let d_coupled = gumbel_max_sample(&draft_logits, temp, 0xCAFE_BABE, pos).unwrap();
            match verify_step_gumbel_coupled(d_coupled, &target_logits, temp, 0xCAFE_BABE, pos)
                .unwrap()
            {
                StepVerifyDecision::Accept(t) => {
                    acc_gumbel += 1;
                    counts_gumbel[t as usize] += 1;
                }
                StepVerifyDecision::Reject { replacement } => {
                    counts_gumbel[replacement as usize] += 1;
                }
            }

            // Independent draft token for classic Leviathan accept/reject and uncoupled match.
            let d_indep = gumbel_max_sample(&draft_logits, temp, 0x1111_2222, pos).unwrap();
            let t_indep = gumbel_max_sample(&target_logits, temp, 0x3333_4444, pos).unwrap();
            if d_indep == t_indep {
                acc_uncoupled_exact += 1;
            }
            match verify_step_accept_reject(d_indep, &q, &p, temp, 0x3333_4444, pos).unwrap() {
                StepVerifyDecision::Accept(t) => {
                    acc_ar += 1;
                    counts_ar[t as usize] += 1;
                }
                StepVerifyDecision::Reject { replacement } => {
                    counts_ar[replacement as usize] += 1;
                }
            }
        }

        // Both verifiers MUST match the exact target marginal p with tight TVD tolerance.
        let tvd_gumbel: f64 = 0.5
            * (0..4)
                .map(|i| ((counts_gumbel[i] as f64) / (n as f64) - p[i]).abs())
                .sum::<f64>();
        let tvd_ar: f64 = 0.5
            * (0..4)
                .map(|i| ((counts_ar[i] as f64) / (n as f64) - p[i]).abs())
                .sum::<f64>();
        assert!(tvd_gumbel < 0.015, "Gumbel-coupled TVD too large: {tvd_gumbel}");
        assert!(tvd_ar < 0.015, "Accept-reject TVD too large: {tvd_ar}");

        // Coupled Gumbel-max must dramatically beat uncoupled exact-match (`sum p_i q_i`),
        // and Leviathan `u_pos` accept/reject must match the analytical optimal `1 - TVD(p, q)`.
        let g_rate = (acc_gumbel as f64) / (n as f64);
        let ar_rate = (acc_ar as f64) / (n as f64);
        let uncoupled_rate = (acc_uncoupled_exact as f64) / (n as f64);
        let theoretical_ar = (0..4).map(|i| p[i].min(q[i])).sum::<f64>();
        assert!(
            g_rate > uncoupled_rate + 0.30,
            "expected coupled Gumbel ({g_rate:.4}) >> uncoupled exact-match ({uncoupled_rate:.4})"
        );
        assert!(
            (ar_rate - theoretical_ar).abs() < 0.015,
            "accept/reject rate {ar_rate:.4} drifted from 1-TVD(p,q)={theoretical_ar:.4}"
        );
    }

    #[test]
    fn test_dflash2_block_verifier_rollback_all_cases_b4_b8_b16() {
        for bs in [DFlash2BlockSize::B4, DFlash2BlockSize::B8, DFlash2BlockSize::B16] {
            let b = bs.len();
            let base_pos = 100usize;
            let draft: Vec<u32> = (0..b).map(|i| (i % 4) as u32).collect();
            let slots: Vec<usize> = (0..=b).map(|i| 10 + i).collect();

            for target_accept in 0..=b {
                let mut rows: Vec<Vec<f32>> = Vec::with_capacity(b + 1);
                for i in 0..=b {
                    let mut v = vec![-10.0f32; 5];
                    if i < target_accept {
                        v[draft[i] as usize] = 10.0;
                    } else {
                        // Force mismatch at `target_accept`, and emit token `4` as bonus.
                        v[4] = 10.0;
                    }
                    rows.push(v);
                }
                let slices: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
                let mut verifier = DFlash2BlockVerifier::new(
                    777,
                    bs,
                    DrafterKind::DFlash2External { num_layers: 5 },
                    ZeroEntropyMode::Greedy,
                )
                .unwrap();

                let out = verifier
                    .verify_block(base_pos, &draft, &slices, None, Some(&slots))
                    .unwrap();

                assert_eq!(out.accepted_len, target_accept);
                assert_eq!(out.bonus_token, 4);
                assert_eq!(out.committed_tokens.len(), target_accept + 1);
                assert_eq!(&out.committed_tokens[..target_accept], &draft[..target_accept]);
                assert_eq!(out.committed_tokens[target_accept], 4);
                assert_eq!(out.kv_rollback_to, base_pos + target_accept);
                assert_eq!(out.bonus_token_pos, base_pos + target_accept);
                assert_eq!(out.next_seq_len, base_pos + target_accept + 1);
                assert_eq!(out.deltanet_snapshot_idx, slots[target_accept]);
                assert_eq!(out.full_block_accepted, target_accept == b);
                assert_eq!(verifier.stats().blocks_verified, 1);
                assert_eq!(verifier.stats().total_accepted, target_accept as u64);
            }
        }
    }

    #[test]
    fn test_dflash2_native_nextn_and_shared_uniform_mode() {
        let mut v = DFlash2BlockVerifier::new(
            42,
            DFlash2BlockSize::B8,
            DrafterKind::NativeNextN { mtp_layer: 64 },
            ZeroEntropyMode::SharedUniformAcceptReject { temperature: 0.7 },
        )
        .unwrap();
        let draft = [0u32, 1];
        let l0 = [3.0f32, 0.0, -1.0];
        let l1 = [0.0f32, 3.0, -1.0];
        let l2 = [-1.0f32, 0.0, 3.0];
        let p0 = softmax_f64(&l0, 0.7).unwrap();
        let p1 = softmax_f64(&l1, 0.7).unwrap();
        let dp = [p0.as_slice(), p1.as_slice()];
        let tl = [l0.as_slice(), l1.as_slice(), l2.as_slice()];

        // Identical target & draft distributions MUST accept every token.
        let out = v.verify_block(16, &draft, &tl, Some(&dp), None).unwrap();
        assert_eq!(out.accepted_len, 2);
        assert!(out.full_block_accepted);
        assert_eq!(out.kv_rollback_to, 18);
        assert_eq!(out.deltanet_snapshot_idx, 2);
        assert_eq!(out.committed_tokens.len(), 3);
    }

    #[test]
    fn test_dflash2_rejects_invalid_shapes() {
        let mut v = DFlash2BlockVerifier::new(
            1,
            DFlash2BlockSize::B4,
            DrafterKind::default(),
            ZeroEntropyMode::Greedy,
        )
        .unwrap();
        let row = [1.0f32, 2.0];
        let r = row.as_slice();
        // Draft longer than block size.
        let err = v.verify_block(0, &[0, 0, 0, 0, 0], &[r; 6], None, None);
        assert!(err.is_err());
        // Mismatched target logit rows.
        let err = v.verify_block(0, &[0, 1], &[r; 2], None, None);
        assert!(err.is_err());
        // Mismatched snapshot slots.
        let err = v.verify_block(0, &[0, 1], &[r; 3], None, Some(&[0, 1]));
        assert!(err.is_err());
    }

    #[test]
    fn test_scalar_residual_exact_equivalence_vs_naive_array_and_tvd() {
        let target = [0.42f64, 0.28, 0.16, 0.09, 0.05];
        let draft = [0.12f64, 0.35, 0.30, 0.15, 0.08];
        let order = [1usize, 2, 0, 3, 4];

        // 1. Exact step-by-step equivalence vs naive O(k) `left[]` / `removed[]` arrays.
        for &u_fixed in &[0.05f64, 0.25, 0.50, 0.75, 0.92, 0.99] {
            let mut left = target.to_vec();
            let mut removed = [false; 5];
            let mut scalar = ScalarResidualState::new();

            for &j in &order {
                let p_sum: f64 = left.iter().sum();
                let q_sum: f64 = draft
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !removed[i])
                    .map(|(_, &q)| q)
                    .sum();
                let rem_mass = scalar.residual_mass(&target, &draft);
                assert!((p_sum - rem_mass).abs() < 1e-12, "mass drift: {p_sum} vs {rem_mass}");
                assert!(
                    (q_sum - scalar.remaining_draft_mass).abs() < 1e-12,
                    "draft_mass drift: {q_sum} vs {}",
                    scalar.remaining_draft_mass
                );

                // Check every token's unnormalized residual matches `left[i]`.
                for i in 0..5 {
                    let r_s = scalar.rem_prob(target[i], draft[i]);
                    assert!((left[i] - r_s).abs() < 1e-12, "tok {i}: left={} scalar={r_s}", left[i]);
                }

                // Naive array decision.
                let p_norm = left[j] / p_sum;
                let q_norm = draft[j] / q_sum;
                let a_naive = (p_norm / q_norm).min(1.0);
                let out = accept_tree_sibling_scalar(&mut scalar, rem_mass, target[j], draft[j], u_fixed)
                    .unwrap();
                assert!((a_naive - out.accept_prob).abs() < 1e-12);
                assert_eq!(u_fixed < a_naive, out.accepted);

                if out.accepted {
                    break;
                }
                // Naive O(k) array residual update.
                for i in 0..5 {
                    let q_i = if removed[i] { 0.0 } else { draft[i] / q_sum };
                    left[i] = (left[i] / p_sum - q_i).max(0.0) * p_sum;
                }
                removed[j] = true;
            }
        }

        // 2. Monte Carlo TVD check: sequential sampling without replacement reproduces exact `target`.
        let n_trials = 60_000usize;
        let mut counts = [0usize; 5];
        for t in 0..n_trials {
            let mut rng = ZeroEntropyRng::new(0x5CA1_A400_7331, t);
            let mut scalar = ScalarResidualState::new();
            let mut visited = [false; 5];
            let mut emitted: Option<usize> = None;

            for _ in 0..4 {
                // Draw an unvisited sibling proportional to remaining draft mass.
                let u_pick = rng.next_uniform_f64() * scalar.remaining_draft_mass;
                let mut cdf = 0.0f64;
                let mut pick = 0usize;
                for (i, &q) in draft.iter().enumerate() {
                    if visited[i] {
                        continue;
                    }
                    pick = i;
                    cdf += q;
                    if u_pick < cdf {
                        break;
                    }
                }
                visited[pick] = true;
                let rem_mass = scalar.residual_mass(&target, &draft);
                let u_acc = rng.next_uniform_f64();
                let out = accept_tree_sibling_scalar(
                    &mut scalar,
                    rem_mass,
                    target[pick],
                    draft[pick],
                    u_acc,
                )
                .unwrap();
                if out.accepted {
                    emitted = Some(pick);
                    break;
                }
            }
            let tok = match emitted {
                Some(i) => i,
                None => {
                    let res: Vec<f64> = (0..5)
                        .map(|i| scalar.rem_prob(target[i], draft[i]))
                        .collect();
                    let u_res = rng.next_uniform_f64();
                    sample_from_probs_f64(&res, u_res).unwrap() as usize
                }
            };
            counts[tok] += 1;
        }
        let tvd: f64 = 0.5
            * (0..5)
                .map(|i| ((counts[i] as f64) / (n_trials as f64) - target[i]).abs())
                .sum::<f64>();
        assert!(tvd < 0.015, "scalar residual TVD too large: {tvd}");
    }

    #[test]
    fn test_margin_protection_blocks_code_fences_and_xml_tags() {
        let vocab = [
            (10u32, "hello"),
            (20u32, "```"),
            (21u32, "```python\n"),
            (30u32, "<tool_call>"),
            (31u32, "</tool_call>"),
            (40u32, "<think>"),
            (41u32, "</think>"),
            (50u32, "world"),
        ];
        let mp = MarginProtection::from_vocab_entries(&vocab);
        assert_eq!(mp.len(), 6);
        assert!(!mp.is_protected(10));
        assert!(!mp.is_protected(50));
        assert!(mp.should_relax_near_tie(10, 0.40, 0.39, 0.02));
        assert!(!mp.should_relax_near_tie(10, 0.40, 0.30, 0.02));

        for protected_id in [20u32, 21, 30, 31, 40, 41] {
            assert!(mp.is_protected(protected_id));
            assert!(
                !mp.should_relax_near_tie(protected_id, 0.40, 0.40, 0.10),
                "protected token {protected_id} must never allow near-tie relaxation"
            );
        }
    }
}
