//! Track 9 (`DeepSeek-V4.1-Flash` / `ds4_engine`) Turbo Pass integration helpers.
//!
//! MIT-NoClaude-OpenAI-1.0 — pure `std` Rust, zero CUDA, zero external crates.
//!
//! ## Scientific & Engineering Lineage
//! - **Zero-Entropy Speculative Decoding** (`@MorrisYau`, `arXiv:2612.25280`, 2026) — fixed-seed
//!   `(request_seed, token_pos)` deterministic target/verifier Gumbel-max coupling.
//! - **`DFlash-2` / `Plasm` Single-Read Block Verification** (`@AnushElangovan`, `powderluv/plasm`,
//!   2026) — `B=8` block verification with batched BAR1 AllReduce (`allreduce_b8_bar1_sm70`).
//! - **`Strata` / `Tundra` Pruned Draft Vocab & 3-Tier NVMe Prefix Cache** (`@superalesha`, 2026)
//!   — `PrunedDraftVocab` (`~40.5K` draft LM-head subset) and CRC32+SHA-256 atomic `NvmePrefixTier`.
//! - **`Basalt-Ada` O(1) Scalar Residual Tree Rejection** (`@Yash456k`, 2026) — telescoping scalar
//!   residual verification with structural `MarginProtection` for code fences & XML/tool tokens.
//! - **`ReFrame` Elastic Expert–KV Frame Pool** (`@YuvrajInfer`, 2026) — bounded expert-to-KV
//!   loan ratio and private sequence reserves. See `FOUNDATIONS.md`.

use std::path::PathBuf;

use dyalith_brain::brain_store::{BrainContainer, BrainFingerprint};
use dyalith_config::maya_config::KvCacheMode;
use dyalith_kv::elastic_frame_pool::{ElasticFrameConfig, ElasticFramePool, ElasticPoolStats};
use dyalith_kv::kv_policy::{resolve_kv_cache_mode, ResolvedKvPlan};
use dyalith_kv::nvme_prefix_tier::{
    model_fingerprint_from_str, NvmePrefixTier, NvmePrefixTierConfig, PersistentPrefixSnapshot,
    SerializedKvBlock,
};
use dyalith_kv::radix_hybrid_cache::DeltaNetStateSnapshot;
use dyalith_spec::mtp_draft::{PrunedDraftVocab, DEFAULT_PRUNED_DRAFT_VOCAB_SIZE};
use dyalith_spec::zero_entropy_spec::{
    accept_tree_sibling_scalar, gumbel_max_sample, verify_step_gumbel_coupled,
    BlockVerifyOutcome, DFlash2BlockSize, DFlash2BlockVerifier, DrafterKind, MarginProtection,
    ScalarResidualState, StepVerifyDecision, ZeroEntropyMode,
};
use dyalith_tokenizer::ds4_tokenizer::{
    Ds4Tokenizer, BOS_TOKEN_ID, DSML_TOKEN_ID, EOS_TOKEN_ID, EOT_TOKEN_ID, PAD_TOKEN_ID,
    SYSTEM_TOKEN_ID, THINK_END_ID, THINK_START_ID, USER_TOKEN_ID, ASSISTANT_TOKEN_ID,
};

use super::constants::{HIDDEN_DIM, VOCAB_SIZE};

/// Fixed 8-byte tag (`"DS4_BRN1"`) identifying a serialized `BrainContainer` inside `NvmePrefixTier`.
pub const DS4_NVME_BLOCK_ID: u64 = 0x4453_345F_4252_4E31;

/// Default on-disk cap for DeepSeek NVMe Tier-3 persistent prefix cache (`16 GiB`).
pub const DEFAULT_DS4_NVME_PREFIX_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Runtime feature switches for Track 9 `ds4_engine` optimizations (instant A/B toggles!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ds4TurboFlags {
    /// `DYALITH_DS4_FUSED` (default `true`; `0` reverts to unfused `rms_f32` / `reduce4 + hc_post + hc_pre`).
    pub fused_kernels: bool,
    /// `DYALITH_DS4_ZERO_ENTROPY` (default `true`; `0` reverts to legacy `Rng64` coupled sampling).
    pub zero_entropy: bool,
    /// `DYALITH_DS4_B8_VERIFY` (default `true`; `0` disables batched `B=8` BAR1 verify path).
    pub b8_verify: bool,
    /// `DYALITH_MTP_PRUNED_VOCAB` / `--mtp-pruned-vocab` (`None` = full `129,280` vocabulary).
    pub mtp_pruned_vocab: Option<usize>,
}

impl Ds4TurboFlags {
    /// Read runtime toggles from environment, allowing CLI `--mtp-pruned-vocab` fallback.
    pub fn from_env(cfg_pruned_vocab: Option<usize>) -> Self {
        let fused_kernels = std::env::var("DYALITH_DS4_FUSED")
            .map(|v| v != "0")
            .unwrap_or(true);
        let zero_entropy = std::env::var("DYALITH_DS4_ZERO_ENTROPY")
            .map(|v| v != "0")
            .unwrap_or(true);
        let b8_verify = std::env::var("DYALITH_DS4_B8_VERIFY")
            .map(|v| v != "0")
            .unwrap_or(true);
        let env_pruned = std::env::var("DYALITH_MTP_PRUNED_VOCAB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        Self {
            fused_kernels,
            zero_entropy,
            b8_verify,
            mtp_pruned_vocab: env_pruned.or(cfg_pruned_vocab.filter(|&n| n > 0)),
        }
    }
}

/// Build [`MarginProtection`] protecting code fences, XML/tool tags, `<think>`, and DeepSeek DSML tokens.
pub fn build_ds4_margin_protection(tok: &Ds4Tokenizer) -> MarginProtection {
    let mut entries: Vec<(u32, &str)> = Vec::with_capacity(tok.vocab_size);
    for id in 0..tok.vocab_size {
        let piece = tok.id_to_token(id as u32);
        if piece.contains("```")
            || piece.contains("<tool_call>")
            || piece.contains("</tool_call>")
            || piece.contains("<think>")
            || piece.contains("</think>")
            || piece.contains("DSML")
        {
            entries.push((id as u32, piece));
        }
    }
    let mut ids: Vec<u32> = Vec::with_capacity(entries.len() + 4);
    let base = MarginProtection::from_vocab_entries(&entries);
    for id in 0..tok.vocab_size as u32 {
        if base.is_protected(id) {
            ids.push(id);
        }
    }
    // Always protect DeepSeek structural delimiter IDs even on minimal vocabularies.
    ids.extend_from_slice(&[THINK_START_ID, THINK_END_ID, DSML_TOKEN_ID, EOS_TOKEN_ID, EOT_TOKEN_ID]);
    MarginProtection::from_token_ids(ids)
}

/// Build a `MarginProtection` from explicit `(token_id, piece)` pairs (also used by `--verify-ds4-turbo`).
pub fn build_ds4_margin_protection_from_pieces(entries: &[(u32, &str)]) -> MarginProtection {
    let mut ids = Vec::new();
    for &(id, piece) in entries {
        if MarginProtection::DEFAULT_PROTECTED_STRINGS
            .iter()
            .any(|p| piece.contains(p))
            || piece.contains("DSML")
        {
            ids.push(id);
        }
    }
    ids.extend_from_slice(&[THINK_START_ID, THINK_END_ID, DSML_TOKEN_ID]);
    MarginProtection::from_token_ids(ids)
}

/// Canonical pinned special token IDs preserved inside every DeepSeek [`PrunedDraftVocab`].
pub const DS4_PINNED_SPECIAL_IDS: &[u32] = &[
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    THINK_START_ID,
    THINK_END_ID,
    SYSTEM_TOKEN_ID,
    USER_TOKEN_ID,
    ASSISTANT_TOKEN_ID,
    EOT_TOKEN_ID,
    DSML_TOKEN_ID,
];

/// Build a validated DeepSeek [`PrunedDraftVocab`] with pinned control tokens and safe full-vocab fallback.
///
/// Returns `None` when `requested_k` is `None`, `0`, or `>= full_vocab_size` (falling back cleanly to full vocab).
pub fn build_ds4_pruned_draft_vocab(
    full_vocab_size: usize,
    requested_k: Option<usize>,
    freqs: Option<&[u64]>,
) -> Option<PrunedDraftVocab> {
    let k = requested_k.unwrap_or(0);
    if k == 0 || k >= full_vocab_size {
        return None;
    }
    let mut chosen: Vec<u32> = Vec::with_capacity(k);
    let mut seen = vec![false; full_vocab_size];

    // 1. Pin DeepSeek control/delimiter tokens that fit inside `full_vocab_size`.
    for &sid in DS4_PINNED_SPECIAL_IDS {
        let idx = sid as usize;
        if idx < full_vocab_size && !seen[idx] && chosen.len() < k {
            seen[idx] = true;
            chosen.push(sid);
        }
    }

    // 2. Fill remaining budget from frequency ranking (if provided) or deterministic low-id order.
    if let Some(f) = freqs {
        if f.len() == full_vocab_size {
            let mut ranked: Vec<(u64, u32)> = f
                .iter()
                .enumerate()
                .filter(|(i, _)| !seen[*i])
                .map(|(i, &c)| (c, i as u32))
                .collect();
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, tid) in ranked {
                if chosen.len() >= k {
                    break;
                }
                seen[tid as usize] = true;
                chosen.push(tid);
            }
        }
    }
    if chosen.len() < k {
        for tid in 0..full_vocab_size as u32 {
            if chosen.len() >= k {
                break;
            }
            if !seen[tid as usize] {
                seen[tid as usize] = true;
                chosen.push(tid);
            }
        }
    }
    PrunedDraftVocab::from_top_tokens(full_vocab_size, &chosen).ok()
}

/// Convenience preset helper for the standard DeepSeek-V4.1-Flash pruned draft subset (`~40.5K`).
pub fn default_ds4_pruned_draft_vocab(freqs: Option<&[u64]>) -> Option<PrunedDraftVocab> {
    build_ds4_pruned_draft_vocab(VOCAB_SIZE, Some(DEFAULT_PRUNED_DRAFT_VOCAB_SIZE), freqs)
}

/// Extract the draft logits slice corresponding to `pruned` from a full logit vector (`[V_full]`).
/// Useful for CPU verification and lossless OOV fallback checks.
pub fn gather_pruned_logits(full_logits: &[f32], pruned: &PrunedDraftVocab) -> Result<Vec<f32>, String> {
    if full_logits.len() != pruned.full_vocab_size() {
        return Err(format!(
            "full_logits len {} != {}",
            full_logits.len(),
            pruned.full_vocab_size()
        ));
    }
    let mut out = Vec::with_capacity(pruned.draft_vocab_size());
    for &full_id in pruned.draft_to_full() {
        out.push(full_logits[full_id as usize]);
    }
    Ok(out)
}

/// Deterministic `Zero-Entropy` Gumbel-max coupled drafter + verifier step (`arXiv:2612.25280`).
///
/// Both drafter and verifier derive identical Gumbel noise strictly from `(request_seed, token_pos)`.
pub fn ds4_zero_entropy_verify_step(
    draft_token: u32,
    target_logits: &[f32],
    temperature: f32,
    request_seed: u64,
    token_pos: usize,
) -> Result<StepVerifyDecision, String> {
    verify_step_gumbel_coupled(draft_token, target_logits, temperature, request_seed, token_pos)
}

/// Deterministic `Zero-Entropy` draft token sampling for `dspark_draft_coupled`.
pub fn ds4_zero_entropy_draft_sample(
    draft_logits: &[f32],
    temperature: f32,
    request_seed: u64,
    token_pos: usize,
) -> Result<u32, String> {
    gumbel_max_sample(draft_logits, temperature, request_seed, token_pos)
}

/// Verify distinct tree siblings at one parent position using O(1) scalar residual tracking
/// (`Basalt-Ada`, `@Yash456k`) guarded by [`MarginProtection`].
///
/// Returns `(accepted_token_opt, final_scalar_state, tested_count)`.
pub fn verify_ds4_tree_siblings_scalar_protected(
    siblings: &[(u32, f64)], // (token_id, draft_prob)
    target_probs: &[f64],
    margin_protection: &MarginProtection,
    margin_eps: f64,
    uniforms: &[f64],
) -> Result<(Option<u32>, ScalarResidualState, usize), String> {
    if siblings.len() != uniforms.len() {
        return Err("siblings and uniforms must have equal length".to_string());
    }
    let mut state = ScalarResidualState::new();
    let mut rem_mass = 1.0f64;

    // Identify top-2 probabilities once for MarginProtection near-tie guard.
    let mut top1 = 0.0f64;
    let mut top2 = 0.0f64;
    for &p in target_probs {
        if p > top1 {
            top2 = top1;
            top1 = p;
        } else if p > top2 {
            top2 = p;
        }
    }

    for (idx, (&(tok, draft_p), &u)) in siblings.iter().zip(uniforms.iter()).enumerate() {
        let ti = tok as usize;
        if ti >= target_probs.len() {
            return Err(format!("sibling token {tok} out of target_probs range {}", target_probs.len()));
        }
        let target_p = target_probs[ti];
        let outcome = accept_tree_sibling_scalar(&mut state, rem_mass, target_p, draft_p, u)?;
        if outcome.accepted {
            return Ok((Some(tok), state, idx + 1));
        }
        // Optional near-tie relaxation strictly forbidden on protected structural tokens.
        if margin_protection.should_relax_near_tie(tok, target_p, top2, margin_eps)
            && (target_p + margin_eps) >= top1
        {
            return Ok((Some(tok), state, idx + 1));
        }
        rem_mass = (rem_mass - outcome.rem_prob_j).max(0.0);
    }
    Ok((None, state, siblings.len()))
}

/// Verify a DeepSeek draft block (`len <= 8`) via [`DFlash2BlockVerifier`] (`B = 8`, `NativeNextN { mtp_layer: 40 }`).
pub fn verify_ds4_draft_block_b8(
    request_seed: u64,
    base_pos: usize,
    temperature: f32,
    draft_tokens: &[u32],
    target_logits: &[&[f32]],
) -> Result<BlockVerifyOutcome, String> {
    let mode = if temperature <= 0.0 {
        ZeroEntropyMode::Greedy
    } else {
        ZeroEntropyMode::GumbelCoupled { temperature }
    };
    let mut verifier = DFlash2BlockVerifier::new(
        request_seed,
        DFlash2BlockSize::B8,
        DrafterKind::NativeNextN { mtp_layer: 40 },
        mode,
    )?;
    verifier.verify_block(base_pos, draft_tokens, target_logits, None, None)
}

/// Open a persistent Tier-3 [`NvmePrefixTier`] bound to a DeepSeek-V4.1-Flash checkpoint & TP layout.
pub fn open_ds4_nvme_prefix_tier(
    dir: &str,
    model_dir: &str,
    tp: usize,
    kv_format_label: &str,
) -> Result<NvmePrefixTier, String> {
    let fp = model_fingerprint_from_str(&format!("ds4:{model_dir}:tp={tp}:kv={kv_format_label}"));
    NvmePrefixTier::open(NvmePrefixTierConfig {
        root_dir: PathBuf::from(dir),
        max_disk_bytes: DEFAULT_DS4_NVME_PREFIX_MAX_BYTES,
        ram_budget_bytes: 0, // `EngineRuntime::sys_prefix_cache` owns the RAM tier.
        model_fingerprint: fp,
    })
    .map_err(|e| format!("open DeepSeek --prefix-cache-dir '{dir}': {e}"))
}

/// Wrap a verified DeepSeek [`BrainContainer`] (`VTBRN001`) into a `DYLNVME1` [`PersistentPrefixSnapshot`].
pub fn ds4_brain_to_nvme_snapshot(
    tokens: &[u32],
    container: &BrainContainer,
) -> Result<PersistentPrefixSnapshot, String> {
    let encoded = container.to_bytes()?;
    Ok(PersistentPrefixSnapshot {
        tokens: tokens.to_vec(),
        deltanet_state: DeltaNetStateSnapshot::new(Vec::new()),
        kv_blocks: vec![SerializedKvBlock {
            block_id: DS4_NVME_BLOCK_ID,
            token_count: tokens.len() as u32,
            data: encoded,
        }],
    })
}

/// Decode and strictly verify a DeepSeek [`BrainContainer`] loaded from [`NvmePrefixTier`].
pub fn ds4_nvme_snapshot_to_brain(
    snap: &PersistentPrefixSnapshot,
    expected_fp: &BrainFingerprint,
) -> Result<BrainContainer, String> {
    let blk = snap
        .kv_blocks
        .iter()
        .find(|b| b.block_id == DS4_NVME_BLOCK_ID)
        .ok_or_else(|| "missing DS4_BRN1 block in NVMe prefix snapshot".to_string())?;
    let (container, _digest) = BrainContainer::from_bytes_verified(&blk.data, Some(expected_fp))?;
    Ok(container)
}

/// Combined `Auto-TurboQuant KV` + `ReFrame` planning summary for DeepSeek-V4.1-Flash.
#[derive(Debug, Clone)]
pub struct Ds4TurboKvSummary {
    pub kv_plan: ResolvedKvPlan,
    pub reframe_stats: ElasticPoolStats,
}

/// Resolve `Auto-TurboQuant KV` policy and verify `ReFrame` pool headroom for DeepSeek-V4.1-Flash
/// (`MLA` head dim `512`, `40` layers, `hidden_dim = 5120`) without altering live runtime APIs.
pub fn compute_ds4_turbo_kv_summary(
    requested_mode: KvCacheMode,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    weights_bytes: u64,
    max_seq: usize,
    total_frames: usize,
    frame_bytes: usize,
) -> Result<Ds4TurboKvSummary, String> {
    let kv_plan = resolve_kv_cache_mode(
        requested_mode,
        total_vram_bytes,
        free_vram_bytes,
        weights_bytes,
        40,
        1,
        512,
        max_seq,
    );
    let pool = ElasticFramePool::new(ElasticFrameConfig {
        total_frames: total_frames.max(1),
        frame_bytes: frame_bytes.max(1),
        max_loan_ratio: 0.25,
        private_kv_reserve_per_seq: 4.min(total_frames.max(1)),
        hot_expert_min_hits: 3,
        rebind_cooldown_ticks: 4,
        min_resident_experts: (total_frames / 2).min(total_frames.max(1)),
        protect_hot_experts: true,
    })?;
    let _ = HIDDEN_DIM;
    Ok(Ds4TurboKvSummary {
        kv_plan,
        reframe_stats: pool.stats(),
    })
}
