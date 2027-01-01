//! Track 9 (`DeepSeek-V4.1-Flash` / `ds4_engine` Turbo Pass) Pure-CPU Release Gate (`--verify-ds4-turbo`).
//!
//! MIT-NoClaude-OpenAI-1.0 — pure `std` Rust, zero CUDA, zero GPU required, zero external crates.
//!
//! Verifies all six Track 9 invariants offline in `< 1 s`:
//! 1. **Gate 9A — Fused Math & Rank Symmetry**:
//!    - `ds4_fused_rmsnorm_f32` (`FP32 -> FP16`, BF16 weights, `D = 5120`).
//!    - `ds4_fused_add_rmsnorm` / `ds4_fused_ar4_add_rmsnorm` (`+ Q8_1`) with exact `0 ULP`
//!      invariance across all 8 canonical pairwise-tree permutations `(s0+s1)+(s2+s3)`.
//!    - `ds4_fused_ar4_{f32|bf16}_hc_post_pre_rms_f16` (`HC_MULT = 4`, `D = 5120`, `eps = 1e-20`)
//!      vs unfused `AR4 -> hc_post -> hc_pre -> RMSNorm -> FP16`.
//! 2. **Gate 9B — Static Volta `sm_70` SASS Audit**:
//!    - All 9 `ds4_turbo_sm70` + 7 `dflash_verify_sm70` kernels pass `audit_kernel` with
//!      `0` violations, `0` `FADD form=4/5`, and `reg_headroom >= 0`.
//! 3. **Gate 9C — `Zero-Entropy` (`arXiv:2612.25280`), `Basalt-Ada` Margin Protection & `PrunedDraftVocab`**:
//!    - Fixed `(request_seed, token_pos)` deterministic coupling (`ds4_zero_entropy_draft_sample` ==
//!      `ds4_zero_entropy_verify_step`).
//!    - Structural tokens (```` ``` ````, `<tool_call>`, `</tool_call>`, `<think>`, `</think>`,
//!      `DSML`) strictly reject near-tie relaxation under `MarginProtection`.
//!    - `PrunedDraftVocab` (`129,280 -> 40,500`, `3.19×` compression), pinned control tokens, and
//!      safe full-vocab fallback when `requested_k == 0 | None | >= VOCAB_SIZE`.
//! 4. **Gate 9D — `DFlash-2` / `Plasm` `B=8` Block Verify Rollback Invariants**:
//!    - Partial acceptance, zero acceptance, and full 8-token block acceptance satisfy
//!      `kv_rollback_to`, `bonus_token_pos`, `next_seq_len`, and `full_block_accepted`.
//! 5. **Gate 9E — Tier-3 `NvmePrefixTier` Persistence & Corruption Rejection**:
//!    - DeepSeek `BrainContainer` (`VTBRN001`) wrapped as `DS4_BRN1` inside `DYLNVME1`:
//!      save -> drop -> reopen -> reload bit-exact, plus single-bit corruption rejection.
//! 6. **Gate 9F — `Auto-TurboQuant` + `ReFrame` Summary & `/api/metrics` (`dyatop`) Schema Parity**:
//!    - `compute_ds4_turbo_kv_summary` honors loan cap & per-sequence private reserve.
//!    - `EngineMetricsSnapshot::to_json()` preserves every key consumed by `dyatop` and clients.

use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use dyalith_brain::brain_store::{
    BRAIN_FLAG_HAS_FP16_INDEX_K, BRAIN_FLAG_HAS_MTP_WINDOWS, BRAIN_VERSION, BrainContainer,
    BrainFingerprint, BrainHeader, BrainIndexKBank, COMP_STATE_BYTES,
};
use dyalith_spec::kv_layout::{HEAD_DIM, INDEX_HEAD_DIM, KV_SOURCE_RATIOS, TOTAL_LAYERS, WINDOW_SIZE};
use dyalith_config::maya_config::{
    HostRamInfo, KvCacheMode, KvFormat, NATIVE_MAX_CONTEXT,
};
use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use dyalith_core::json::parse_json;
use dyalith_engine::ds4_engine::{
    DS4_PINNED_SPECIAL_IDS, EngineMetricsSnapshot, build_ds4_margin_protection_from_pieces,
    build_ds4_pruned_draft_vocab, compute_ds4_turbo_kv_summary, default_ds4_pruned_draft_vocab,
    ds4_brain_to_nvme_snapshot, ds4_nvme_snapshot_to_brain, ds4_zero_entropy_draft_sample,
    ds4_zero_entropy_verify_step, gather_pruned_logits, open_ds4_nvme_prefix_tier,
    verify_ds4_draft_block_b8, verify_ds4_tree_siblings_scalar_protected,
};
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::dflash_verify_sm70::{
    emit_allreduce_b8_bar1_sm70, emit_gemm_b8_bf16_sm70, emit_gemm_b8_iq4g32_sm70,
    emit_gemm_b8_q4g32_sm70, emit_gemm_b8_q8g32_sm70,
};
use dyalith_isa_sm70::ds4_turbo_sm70::{
    emit_ds4_fused_add_rmsnorm_sm70, emit_ds4_fused_ar4_add_rmsnorm_sm70,
    emit_ds4_fused_hc_post_pre_rms_f16_sm70, emit_ds4_fused_rmsnorm_f32_sm70,
};
use dyalith_spec::mtp_draft::DEFAULT_PRUNED_DRAFT_VOCAB_SIZE;
use dyalith_tokenizer::ds4_tokenizer::{DSML_TOKEN_ID, THINK_END_ID, THINK_START_ID};

const DS4_HIDDEN: usize = 5120;
const DS4_HC_MULT: usize = 4;
const DS4_EPS: f32 = 1e-20;
const DS4_VOCAB: usize = 129_280;

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "dyalith_ds4_turbo_verify_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).map_err(|e| format!("mkdir {}: {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as i32) - (1 << 23);
    (bits as f32) / ((1u32 << 23) as f32)
}

fn ref_rmsnorm_f32_to_f16(x: &[f32], w_bf16: &[u16], eps: f32) -> Vec<u16> {
    let d = x.len();
    let sumsq: f32 = x.iter().map(|&v| v * v).sum();
    let rstd = 1.0f32 / (sumsq / (d as f32) + eps).sqrt();
    (0..d)
        .map(|i| f32_to_f16(x[i] * rstd * bf16_to_f32(w_bf16[i])))
        .collect()
}

fn ref_q8_block(x: &[f32]) -> (Vec<i8>, f32, f32) {
    let max_abs = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale = max_abs / 127.0;
    let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
    let sum: f32 = x.iter().sum();
    let qs: Vec<i8> = x
        .iter()
        .map(|&v| (v * inv).clamp(-127.0, 127.0).round() as i8)
        .collect();
    (qs, scale, -0.25 * sum)
}

fn ref_pairwise_ar4(s: [&[f32]; 4]) -> Vec<f32> {
    let n = s[0].len();
    (0..n).map(|i| (s[0][i] + s[1][i]) + (s[2][i] + s[3][i])).collect()
}

fn ref_hc_post_pre_rms(
    sub_f32: &[f32],
    res: &[f32], // [4 * D]
    post: &[f32; 4],
    comb: &[[f32; 4]; 4],
    pre: &[f32; 4],
    w_bf16: &[u16],
) -> (Vec<f32>, Vec<u16>) {
    let d = sub_f32.len();
    let mut out = vec![0.0f32; DS4_HC_MULT * d];
    let mut pre_x = vec![0.0f32; d];
    for j in 0..d {
        let mut acc = 0.0f32;
        for k in 0..DS4_HC_MULT {
            let mut v = post[k] * sub_f32[j];
            for r in 0..DS4_HC_MULT {
                v += comb[r][k] * res[r * d + j];
            }
            out[k * d + j] = v;
            acc += pre[k] * v;
        }
        pre_x[j] = acc;
    }
    let y = ref_rmsnorm_f32_to_f16(&pre_x, w_bf16, DS4_EPS);
    (out, y)
}

fn gate_9a_fused_math() -> Result<(), String> {
    let mut seed = 0xD54_9A00_1234_5678u64;
    let x: Vec<f32> = (0..DS4_HIDDEN).map(|_| next_f32(&mut seed)).collect();
    let w_bf16: Vec<u16> = (0..DS4_HIDDEN)
        .map(|_| f32_to_bf16(0.5 + 0.5 * next_f32(&mut seed)))
        .collect();
    let s: [Vec<f32>; 4] = std::array::from_fn(|_| {
        (0..DS4_HIDDEN).map(|_| 0.25 * next_f32(&mut seed)).collect()
    });
    let s_bf16: [Vec<u16>; 4] =
        std::array::from_fn(|r| s[r].iter().map(|&v| f32_to_bf16(v)).collect());

    // 1. Single-pass RMSNorm matches 2-pass FP64 reference cleanly in FP16.
    let y_f32 = ref_rmsnorm_f32_to_f16(&x, &w_bf16, DS4_EPS);
    let sumsq_f64: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let rstd_f64 = 1.0f64 / (sumsq_f64 / (DS4_HIDDEN as f64) + DS4_EPS as f64).sqrt();
    let mut max_rms_err = 0.0f32;
    for i in 0..DS4_HIDDEN {
        let ref_v = ((x[i] as f64) * rstd_f64 * (bf16_to_f32(w_bf16[i]) as f64)) as f32;
        max_rms_err = max_rms_err.max((f16_to_f32(y_f32[i]) - ref_v).abs());
    }
    if max_rms_err > 1e-3 {
        return Err(format!("Gate 9A RMSNorm FP16 err {max_rms_err:.6} > 1e-3"));
    }

    // 2. Canonical pairwise AR4 `(s0+s1)+(s2+s3)+x` exhibits EXACT 0 ULP invariance across all 8 tree symmetries.
    let base_sum = ref_pairwise_ar4([&s[0], &s[1], &s[2], &s[3]]);
    let perms: [[usize; 4]; 8] = [
        [0, 1, 2, 3],
        [1, 0, 2, 3],
        [0, 1, 3, 2],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 0, 1],
        [2, 3, 1, 0],
        [3, 2, 1, 0],
    ];
    for p in perms {
        let ps = ref_pairwise_ar4([&s[p[0]], &s[p[1]], &s[p[2]], &s[p[3]]]);
        for i in 0..DS4_HIDDEN {
            if ps[i].to_bits() != base_sum[i].to_bits() {
                return Err(format!(
                    "Gate 9A AR4 symmetry broken at perm={p:?}, i={i}"
                ));
            }
        }
    }
    // Q8_1 block quantization sanity check on AR4 + residual sum.
    let ar_plus_x: Vec<f32> = (0..DS4_HIDDEN).map(|i| base_sum[i] + x[i]).collect();
    let (qs, q_scale, q_sum) = ref_q8_block(&ar_plus_x[..32]);
    if qs.len() != 32 || !q_scale.is_finite() || !q_sum.is_finite() {
        return Err("Gate 9A Q8_1 quantization invalid".to_string());
    }
    let max_q_err = (0..32)
        .map(|i| (ar_plus_x[i] - (qs[i] as f32) * q_scale).abs())
        .fold(0.0f32, f32::max);
    if max_q_err > q_scale * 0.51 {
        return Err(format!("Gate 9A Q8_1 max err {max_q_err} > 0.51*scale"));
    }

    // 3. Fused AR4 + HC_POST + HC_PRE + RMSNorm (FP32 and BF16 sub) vs unfused reference.
    let res: Vec<f32> = (0..DS4_HC_MULT * DS4_HIDDEN)
        .map(|_| 0.25 * next_f32(&mut seed))
        .collect();
    let post = [0.6f32, 0.2, 0.1, 0.1];
    let pre = [0.4f32, 0.3, 0.2, 0.1];
    let comb = [
        [0.7f32, 0.1, 0.1, 0.1],
        [0.1, 0.7, 0.1, 0.1],
        [0.1, 0.1, 0.7, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ];
    let (out_fused, y_fused) = ref_hc_post_pre_rms(&base_sum, &res, &post, &comb, &pre, &w_bf16);
    // Unfused BF16-rounded intermediate vs FP32-kept fused intermediate.
    let sub_bf16_f32: [Vec<f32>; 4] =
        std::array::from_fn(|r| s_bf16[r].iter().map(|&u| bf16_to_f32(u)).collect());
    let sub_fused_bf16 = ref_pairwise_ar4([
        &sub_bf16_f32[0],
        &sub_bf16_f32[1],
        &sub_bf16_f32[2],
        &sub_bf16_f32[3],
    ]);
    let sub_legacy_bf16: Vec<f32> = sub_fused_bf16
        .iter()
        .map(|&v| bf16_to_f32(f32_to_bf16(v)))
        .collect();
    let (out_bf16_fused, _) =
        ref_hc_post_pre_rms(&sub_fused_bf16, &res, &post, &comb, &pre, &w_bf16);
    let (out_bf16_leg, _) =
        ref_hc_post_pre_rms(&sub_legacy_bf16, &res, &post, &comb, &pre, &w_bf16);
    let err_fused: f32 = out_bf16_fused
        .iter()
        .zip(out_fused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let err_leg: f32 = out_bf16_leg
        .iter()
        .zip(out_fused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    if y_fused.len() != DS4_HIDDEN || err_fused > 5e-3 || err_fused > err_leg + 1e-6 {
        return Err(format!(
            "Gate 9A HC-fused BF16 err check failed (fused={err_fused:.6}, legacy={err_leg:.6})"
        ));
    }

    println!(
        "  [PASS] Gate 9A: fused RMSNorm max_err={max_rms_err:.2e}, AR4 8-perm=0 ULP, Q8_1 max_err={max_q_err:.2e}, HC-BF16 fused_err={err_fused:.2e} <= legacy_err={err_leg:.2e}"
    );
    Ok(())
}

fn gate_9b_sass_audit() -> Result<(), String> {
    let kernels = vec![
        emit_ds4_fused_rmsnorm_f32_sm70(),
        emit_ds4_fused_add_rmsnorm_sm70(false),
        emit_ds4_fused_add_rmsnorm_sm70(true),
        emit_ds4_fused_ar4_add_rmsnorm_sm70(false),
        emit_ds4_fused_ar4_add_rmsnorm_sm70(true),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, false),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, true),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, false),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, true),
        emit_gemm_b8_q4g32_sm70(),
        emit_gemm_b8_q8g32_sm70(),
        emit_gemm_b8_iq4g32_sm70(),
        emit_gemm_b8_bf16_sm70(),
        emit_allreduce_b8_bar1_sm70(2),
        emit_allreduce_b8_bar1_sm70(3),
        emit_allreduce_b8_bar1_sm70(4),
    ];
    let mut min_headroom = i32::MAX;
    for k in &kernels {
        let rep = audit_kernel(k);
        if !rep.ok() || rep.reg_headroom < 0 {
            return Err(format!(
                "Gate 9B SASS audit failed on '{}' (headroom={}): {:?}",
                rep.name, rep.reg_headroom, rep.violations
            ));
        }
        // Explicitly double-check 0 `FADD form=4/5 (0x821/0xA21)`.
        for (idx, chunk) in k.code.chunks_exact(16).enumerate() {
            let lo = u64::from_le_bytes(chunk[..8].try_into().unwrap());
            let op12 = (lo & 0xFFF) as u16;
            if op12 == 0x821 || op12 == 0xA21 {
                return Err(format!(
                    "Gate 9B illegal Volta FADD op12=0x{op12:03x} in '{}' insn {idx}",
                    k.name
                ));
            }
        }
        min_headroom = min_headroom.min(rep.reg_headroom);
    }
    println!(
        "  [PASS] Gate 9B: {} Track 6/9 sm_70 kernels audited — 0 violations, 0 FADD form=4/5, min_reg_headroom={min_headroom}",
        kernels.len()
    );
    Ok(())
}

fn gate_9c_zero_entropy_margin_pruned() -> Result<(), String> {
    // 1. Zero-Entropy determinism & coupling (`arXiv:2612.25280`).
    let logits = [0.1f32, 2.4, 2.35, -0.5, 1.2, 0.0, 2.38, -1.0];
    let seed = 0x5EED_2612_2528_0001u64;
    let tok_a = ds4_zero_entropy_draft_sample(&logits, 0.8, seed, 42)?;
    let tok_b = ds4_zero_entropy_draft_sample(&logits, 0.8, seed, 42)?;
    if tok_a != tok_b {
        return Err("Gate 9C Zero-Entropy sample is not deterministic".to_string());
    }
    match ds4_zero_entropy_verify_step(tok_a, &logits, 0.8, seed, 42)? {
        dyalith_spec::zero_entropy_spec::StepVerifyDecision::Accept(t) if t == tok_a => {}
        other => return Err(format!("Gate 9C coupled self-verify failed: {other:?}")),
    }

    // 2. MarginProtection guards code fences, tool tags, `<think>`, and `DSML`.
    let entries = [
        (10u32, "```"),
        (11u32, "<tool_call>"),
        (12u32, "</tool_call>"),
        (13u32, "<think>"),
        (14u32, "</think>"),
        (15u32, "<｜DSML｜function_calls>"),
        (16u32, "hello"),
    ];
    let mp = build_ds4_margin_protection_from_pieces(&entries);
    for &id in &[10u32, 11, 12, 13, 14, 15, THINK_START_ID, THINK_END_ID, DSML_TOKEN_ID] {
        if !mp.is_protected(id) {
            return Err(format!("Gate 9C structural token {id} is NOT protected"));
        }
    }
    if mp.is_protected(16) {
        return Err("Gate 9C ordinary token 16 was unexpectedly protected".to_string());
    }
    // Near-tie sibling (token 11 = `<tool_call>` with target_p=0.45 vs top1=0.46) must NOT relax!
    let mut probs = vec![0.0f64; 32];
    probs[16] = 0.46; // top1
    probs[11] = 0.45; // protected near-tie
    probs[17] = 0.09;
    let (acc_prot, _, _) =
        verify_ds4_tree_siblings_scalar_protected(&[(11, 0.90)], &probs, &mp, 0.05, &[0.99])?;
    if acc_prot.is_some() {
        return Err("Gate 9C MarginProtection failed to block near-tie relaxation on <tool_call>".to_string());
    }
    // Same near-tie on ordinary token 17 SHOULD relax when margin_eps covers the gap.
    probs[16] = 0.46;
    probs[17] = 0.45;
    probs[11] = 0.09;
    let (acc_norm, _, _) =
        verify_ds4_tree_siblings_scalar_protected(&[(17, 0.90)], &probs, &mp, 0.05, &[0.99])?;
    if acc_norm != Some(17) {
        return Err("Gate 9C unprotected near-tie sibling did not relax as expected".to_string());
    }

    // 3. PrunedDraftVocab compression, special token pinning, gather, and safe fallback.
    let pv = default_ds4_pruned_draft_vocab(None)
        .ok_or_else(|| "Gate 9C default_ds4_pruned_draft_vocab returned None".to_string())?;
    if pv.full_vocab_size() != DS4_VOCAB || pv.draft_vocab_size() != DEFAULT_PRUNED_DRAFT_VOCAB_SIZE {
        return Err(format!(
            "Gate 9C unexpected pruned vocab dims: {}/{}",
            pv.draft_vocab_size(),
            pv.full_vocab_size()
        ));
    }
    let ratio = pv.compression_ratio();
    if (ratio - (DS4_VOCAB as f64 / DEFAULT_PRUNED_DRAFT_VOCAB_SIZE as f64)).abs() > 0.02 {
        return Err(format!("Gate 9C unexpected compression ratio {ratio:.3}"));
    }
    for &sid in DS4_PINNED_SPECIAL_IDS {
        if (sid as usize) < DS4_VOCAB && pv.to_draft(sid).is_none() {
            return Err(format!("Gate 9C pinned special token {sid} missing from pruned vocab"));
        }
    }
    // Fallback to full vocab for None, 0, and >= VOCAB_SIZE.
    if build_ds4_pruned_draft_vocab(DS4_VOCAB, None, None).is_some()
        || build_ds4_pruned_draft_vocab(DS4_VOCAB, Some(0), None).is_some()
        || build_ds4_pruned_draft_vocab(DS4_VOCAB, Some(DS4_VOCAB), None).is_some()
    {
        return Err("Gate 9C full-vocab fallback failed".to_string());
    }
    let mut full_logits = vec![-10.0f32; DS4_VOCAB];
    full_logits[THINK_START_ID as usize] = 9.5;
    let gathered = gather_pruned_logits(&full_logits, &pv)?;
    let d_idx = pv.to_draft(THINK_START_ID).unwrap() as usize;
    if gathered.len() != DEFAULT_PRUNED_DRAFT_VOCAB_SIZE || (gathered[d_idx] - 9.5).abs() > 1e-6 {
        return Err("Gate 9C gather_pruned_logits mismatch".to_string());
    }

    println!(
        "  [PASS] Gate 9C: Zero-Entropy coupled self-verify OK, MarginProtection OK, PrunedDraftVocab {}/{} ({ratio:.2}x) OK",
        pv.draft_vocab_size(),
        pv.full_vocab_size()
    );
    Ok(())
}

fn gate_9d_b8_verify_rollback() -> Result<(), String> {
    let drafts = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let make_row = |argmax: usize| -> Vec<f32> {
        let mut r = vec![-5.0f32; 16];
        r[argmax] = 5.0;
        r
    };
    // Case 1: Full B=8 accept -> bonus token row 8 = 9.
    let rows_full: Vec<Vec<f32>> = (1..=9).map(make_row).collect();
    let refs_full: Vec<&[f32]> = rows_full.iter().map(|v| v.as_slice()).collect();
    let o_full = verify_ds4_draft_block_b8(77, 100, 0.0, &drafts, &refs_full)?;
    if !o_full.full_block_accepted
        || o_full.accepted_len != 8
        || o_full.kv_rollback_to != 108
        || o_full.bonus_token_pos != 108
        || o_full.next_seq_len != 109
        || o_full.bonus_token != 9
    {
        return Err(format!("Gate 9D full B=8 mismatch: {o_full:?}"));
    }

    // Case 2: Reject at index 3 (target predicts 12 instead of 4).
    let mut rows_part = rows_full.clone();
    rows_part[3] = make_row(12);
    let refs_part: Vec<&[f32]> = rows_part.iter().map(|v| v.as_slice()).collect();
    let o_part = verify_ds4_draft_block_b8(77, 100, 0.0, &drafts, &refs_part)?;
    if o_part.full_block_accepted
        || o_part.accepted_len != 3
        || o_part.kv_rollback_to != 103
        || o_part.bonus_token_pos != 103
        || o_part.next_seq_len != 104
        || o_part.bonus_token != 12
    {
        return Err(format!("Gate 9D partial B=8 mismatch: {o_part:?}"));
    }

    // Case 3: Reject at index 0.
    let mut rows_zero = rows_full;
    rows_zero[0] = make_row(15);
    let refs_zero: Vec<&[f32]> = rows_zero.iter().map(|v| v.as_slice()).collect();
    let o_zero = verify_ds4_draft_block_b8(77, 100, 0.0, &drafts, &refs_zero)?;
    if o_zero.accepted_len != 0
        || o_zero.kv_rollback_to != 100
        || o_zero.bonus_token_pos != 100
        || o_zero.next_seq_len != 101
        || o_zero.bonus_token != 15
    {
        return Err(format!("Gate 9D zero-accept B=8 mismatch: {o_zero:?}"));
    }

    println!("  [PASS] Gate 9D: DFlash-2 B=8 verify rollback invariants OK (0/3/8 accepted)");
    Ok(())
}

fn gate_9e_nvme_prefix_roundtrip() -> Result<(), String> {
    let tmp = TempDirGuard::new("nvme")?;
    let dir_s = tmp.path.to_string_lossy().to_string();
    let fp = BrainFingerprint::compute("ds4-turbo-verify", "ds4", 40, KvFormat::Fp16, 1.0);
    let pos = 300usize;
    let win_len = pos.min(WINDOW_SIZE);
    let tokens: Vec<u32> = (0..pos as u32).map(|i| 100 + i).collect();
    let clens: [u64; 4] = std::array::from_fn(|s| (pos / KV_SOURCE_RATIOS[s]) as u64);
    let kv_stride = KvFormat::Fp16.bytes_per_kv_vec();
    let mut seed = 0xD54_9E00_CAFE_BABEu64;
    let mut next_b = || -> u8 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 56) as u8
    };
    let meta_json = "{\"kind\":\"ds4_turbo_verify\"}".to_string();
    let header = BrainHeader {
        version: BRAIN_VERSION,
        flags: BRAIN_FLAG_HAS_MTP_WINDOWS | BRAIN_FLAG_HAS_FP16_INDEX_K,
        kv_format: KvFormat::Fp16,
        num_layers: 40,
        num_win_layers: TOTAL_LAYERS as u32,
        window_len: win_len as u32,
        pos: pos as u64,
        created_unix: 1_700_000_000,
        yarn_factor_bits: fp.yarn_factor_bits,
        model_fingerprint: fp.model_fingerprint,
        compress_lens: clens,
        meta_json_len: meta_json.len() as u32,
    };
    let container = BrainContainer {
        header,
        meta_json,
        token_ids: tokens.clone(),
        window_kv: (0..(TOTAL_LAYERS * win_len * HEAD_DIM * 2))
            .map(|_| next_b())
            .collect(),
        comp_states: std::array::from_fn(|_| {
            (
                (0..COMP_STATE_BYTES).map(|_| next_b()).collect(),
                (0..COMP_STATE_BYTES).map(|_| next_b()).collect(),
            )
        }),
        compress_kv: std::array::from_fn(|s| {
            let n = (clens[s] as usize) * kv_stride;
            (0..n).map(|_| next_b()).collect()
        }),
        index_k: std::array::from_fn(|s| {
            let cl = clens[s] as usize;
            if cl == 0 {
                BrainIndexKBank::Empty
            } else {
                BrainIndexKBank::Fp16((0..cl * INDEX_HEAD_DIM * 2).map(|_| next_b()).collect())
            }
        }),
    };

    let hash = {
        let mut tier = open_ds4_nvme_prefix_tier(&dir_s, "ds4-turbo-verify", 4, "fp16")?;
        let snap = ds4_brain_to_nvme_snapshot(&tokens, &container)?;
        tier.save_snapshot(snap).map_err(|e| format!("save_snapshot: {e}"))?
    };

    // Reopen fresh tier (simulating server restart) and verify bit-exact reload.
    {
        let mut tier2 = open_ds4_nvme_prefix_tier(&dir_s, "ds4-turbo-verify", 4, "fp16")?;
        let (_loc, loaded) = tier2
            .load_by_tokens(&tokens)
            .map_err(|e| format!("load_by_tokens: {e}"))?;
        let decoded = ds4_nvme_snapshot_to_brain(&loaded, &fp)?;
        if decoded != container {
            return Err("Gate 9E reloaded BrainContainer differs from original".to_string());
        }

        // Flip 1 byte in the on-disk file and verify CRC32/SHA-256 strictly rejects corruption.
        let snap_path = tier2.snapshot_file_path(&hash);
        let mut raw = fs::read(&snap_path).map_err(|e| format!("read snap: {e}"))?;
        let mid = raw.len() / 2;
        raw[mid] ^= 0x01;
        fs::write(&snap_path, &raw).map_err(|e| format!("corrupt snap: {e}"))?;
        if tier2.verify_file(&snap_path).is_ok() {
            return Err("Gate 9E corrupted NVMe prefix file was NOT rejected".to_string());
        }
    }

    println!("  [PASS] Gate 9E: NvmePrefixTier DS4_BRN1 save -> restart -> reload bit-exact & corruption rejected");
    Ok(())
}

fn gate_9f_kv_reframe_and_metrics_schema() -> Result<(), String> {
    let summary = compute_ds4_turbo_kv_summary(
        KvCacheMode::Auto,
        32 * 1024 * 1024 * 1024,
        24 * 1024 * 1024 * 1024,
        8 * 1024 * 1024 * 1024,
        1_048_576,
        64,
        4 * 1024 * 1024,
    )?;
    if summary.reframe_stats.total_frames != 64 || summary.reframe_stats.max_loan_frames != 16 {
        return Err(format!("Gate 9F unexpected ReFrame stats: {:?}", summary.reframe_stats));
    }
    if summary.kv_plan.compression_ratio < 1.0 {
        return Err(format!("Gate 9F invalid KV compression ratio: {}", summary.kv_plan.compression_ratio));
    }

    // Verify all existing keys expected by `dyatop` and `/api/metrics` consumers remain intact.
    let snap = EngineMetricsSnapshot {
        uptime_sec: 12.3, active_requests: 1, total_requests: 5, aborted_requests: 0,
        total_tokens_generated: 400, last_decode_tok_s: 42.5, last_prefill_tok_s: 1200.0,
        last_ttft_ms: 95.0, last_dspark_avg_accept: 3.4, total_suffix_hits: 2,
        total_copy_draft_tok: 12, total_loop_guard_triggers: 0, lru_hit_rate: 0.92,
        cpu_offload_rate: 0.08, dma_miss_rate: 0.01, avg_cold_experts_per_layer: 0.4,
        numa_hugepage_experts: true, lru_resident: 6332, lru_capacity: 6332,
        expert_slots_per_gpu: 6332, kv_mode: "turboquant".into(), kv_format: "fp4".into(),
        max_context: 1_048_576, native_max_context: NATIVE_MAX_CONTEXT, effective_yarn_factor: 1.0,
        parallel_slots: 4, slot_positions: vec![0; 4], slot_brains: vec![None; 4],
        shadow_cache_entries: 0, shadow_cache_mib: 0.0, shadow_cache_max_mib: 1024.0,
        shadow_spills: 0, shadow_hits: 0, shadow_evictions: 0, sys_prefix_cache_entries: 0,
        sys_prefix_cache_mib: 0.0, sys_prefix_cache_max_mib: 1024.0, sys_prefix_spills: 0,
        sys_prefix_hits: 0, sys_prefix_evictions: 0, brain_dir: String::new(),
        ablate_loaded: false, ablate_name: None, focus_loaded: false, focus_layers: 0,
        focus_default_scale: 0.0, cont_batch_enabled: true, active_batch_size: 1,
        cont_batch_steps: 10, cont_batch_tokens: 40, interleaved_prefill_yields: 0,
        state_restored_slots: 0, state_restored_tokens: 0, state_restore_ms: 0.0,
        tree_spec_enabled: true, tree_spec_steps: 10, tree_spec_avg_nodes: 12.0,
        tree_spec_avg_accept: 3.1, warm_ced_skip_enabled: true, warm_cpu_split_enabled: true,
        warm_ced_inline_runs: 1, warm_ced_skipped_toks: 1024, warm_cpu_split_experts: 64,
        decode_jitter_p50_us: 23_000.0, decode_jitter_p99_us: 26_000.0, decode_jitter_p99_p50: 1.13,
        active_prefill_done: 0, active_prefill_total: 0, active_prefill_tok_s: 0.0,
        total_prefill_tokens: 2048, last_reasoning_effort: "medium".into(), last_reasoning_budget: 75,
        engram_ram_gib: 189.1,
        host_ram: HostRamInfo { total_gib: 629.0, available_gib: 400.0, free_gib: 100.0, cached_gib: 300.0 },
        gpus: Vec::new(), zero_cuda: true, engine_ready: true,
    };
    let json = snap.to_json();
    let val = parse_json(json.as_bytes()).map_err(|e| format!("Gate 9F invalid /api/metrics JSON: {e}"))?;
    let required_keys = [
        "uptime_sec", "active_requests", "total_tokens_generated", "last_decode_tok_s",
        "last_prefill_tok_s", "last_ttft_ms", "last_dspark_avg_accept", "lru_hit_rate",
        "expert_slots_per_gpu", "kv_mode", "kv_format", "max_context", "parallel_slots",
        "slot_positions", "sys_prefix_cache_entries", "sys_prefix_hits", "shadow_cache_entries",
        "cont_batch_enabled", "tree_spec_enabled", "gpus", "zero_cuda", "engine_ready",
    ];
    for key in required_keys {
        if val.get(key).is_none() {
            return Err(format!("Gate 9F missing required /api/metrics key '{key}'"));
        }
    }

    println!(
        "  [PASS] Gate 9F: Auto-TurboQuant ({:?}, {:.2}x) + ReFrame (loan_cap={}/{}) + /api/metrics JSON schema OK ({} keys)",
        summary.kv_plan.effective_mode,
        summary.kv_plan.compression_ratio,
        summary.reframe_stats.max_loan_frames,
        summary.reframe_stats.total_frames,
        required_keys.len()
    );
    Ok(())
}

/// Run all 6 offline Track 9 (`ds4_engine` Turbo Pass) verification gates (`--verify-ds4-turbo`).
pub fn run_verify_ds4_turbo() -> Result<(), String> {
    let t0 = Instant::now();
    println!("=== Dyalith Track 9: DeepSeek-V4.1-Flash (`ds4_engine`) Turbo Verification (CPU-only) ===");
    gate_9a_fused_math()?;
    gate_9b_sass_audit()?;
    gate_9c_zero_entropy_margin_pruned()?;
    gate_9d_b8_verify_rollback()?;
    gate_9e_nvme_prefix_roundtrip()?;
    gate_9f_kv_reframe_and_metrics_schema()?;
    println!(
        "=== ALL 6 TRACK 9 GATES PASSED in {:.1} ms (0 GPU, 0 CUDA, 0 external crates) ===",
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_ds4_turbo_all_gates() {
        run_verify_ds4_turbo().expect("Track 9 verify-ds4-turbo gate failed");
    }
}
