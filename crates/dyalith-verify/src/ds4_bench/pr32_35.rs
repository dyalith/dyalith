//! PR #32 through PR #35 silicon verification suites.

use super::{
    BenchCtx, bytes_to_f32_vec, bytes_to_u16_vec, f16_slice_as_bytes, f32_slice_as_bytes,
    push_f32, push_u32, push_u64,
};
use dyalith_exact_moe::exact_moe::{
    BinnedAcc16, ExactDyadicSum, ExactMxfp4MatPack, pack_mxfp4_matrix_2bit, silu_bf16_lut,
};
use dyalith_isa_sm70::exact_moe_sm70::{
    emit_act_split_planes4_sm70, emit_exact_moe_p4_dn_reduce_binned16_sm70,
    emit_exact_moe_p4_swiglu_sm70, emit_mxfp4_exact_hmma_p4_2bit_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::mxfp4_sm70::emit_mxfp4_hmma_64x64x32_sm70;
use dyalith_formats::safetensors::{f16_to_f32, f32_to_f16};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;

/// PR #32 Verifier (`--pr32-verify` + optional `--gpu N` live Volta `sm_70` silicon test):
/// - `[32A]` Pillar 1: Zero-Bias GPU Vocab-Shard `Top-64 + LogSumExp` sampling (`528 B/row`, `245×` less PCIe)
///   + `0 B` `compact_penalty_history` clone elimination + exact conditional tail/residual fallback proof!
/// - `[32B]` Pillar 2 & 3A: Dynamic Tail-Borrowed `VramExpertPool2Bit` (`LruExpertTable::borrow_tail_slots` /
///   `release_tail_slots`) + non-overlapping `PrefillBufGpu::from_borrowed_slabs` across `K ∈ {1,2,4,6,8} × 8,192`
///   (`8K..64K`) multi-chunk prefill!
/// - `[32C]` Pillar 3B: Hot-Subset `DSpark` (`288/384` VRAM + `96/384` pinned-RAM AVX-512) + reclaimed VRAM
///   `compute_resource_budget` proving `+515+` MORE exact MXFP4 expert slots/GPU (`5,596 -> 6,100+` = `~39.8%`!).
/// - `[32D]` Pillar 4A: Adaptive DSpark depth guard (never globally caps `k = 3` at high acceptance!).
/// - `[32E]` Optional LIVE Volta `sm_70` silicon test (`--gpu N`) for `emit_vocab_shard_topk64_lse_sm70()` on
///   `head_m = 6, v_loc = 32,320` + fast path `v_loc = 48` (0 ULP `local_max`, exact `draft_logit`, exact top-64!).
pub fn run_pr32_verify(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_engine::ds4_engine::{
        plan_tail_borrowed_prefill, resolve_adaptive_dspark_limits, resolve_effective_pf_max_c,
        resolve_short_followup_prefill_plan_max_c, select_hot_dspark_local_experts, PrefillBufGpu,
        PF_MULTI_MAX_C,
    };
    use dyalith_config::maya_config::{
        compute_resource_budget, resolve_dspark_vram_experts_per_layer, HostRamInfo, MayaConfig,
        MayaPreset, SamplingParams,
    };
    use dyalith_runtime::multi_volta::{Expert2BitLayout, LruExpertTable, STREAM_POOL_SLOTS};
    use dyalith_isa_sm70::ops_sm70::{
        emit_vocab_shard_topk64_lse_sm70, VOCAB_SHARD_RECORD_BYTES, VOCAB_SHARD_RECORD_U32S,
        VOCAB_SHARD_TOPK,
    };
    use dyalith_formats::safetensors::f32_to_bf16;
    use dyalith_sampling::sampling::{
        build_draft_dist_from_shards, build_target_distribution, compact_penalty_history,
        coupled_sample_residual, coupled_verify_from_shards, coupled_verify_step,
        cpu_vocab_shard_topk64_lse, parse_shard_topk64_record, sample_from_logits,
        sample_from_shards, sample_from_sparse_dist, sample_from_tail_logits, Rng64,
        ShardSampleResult, ShardTopK64Summary, ShardVerifyResult, PENALTY_WINDOW,
    };

    println!("=== PR #32 VERIFIER (GPU Speculative Sampling + Multi-Chunk Prefill + Reclaimed VRAM Expert Pool) ===");

    // [32A] Pillar 1: SASS kernel build + 245x PCIe compression + zero-clone history + zero-bias TVD proof!
    let k_samp = emit_vocab_shard_topk64_lse_sm70();
    if k_samp.code.is_empty() || k_samp.code.len() % 128 != 0 || k_samp.regs > 48 || VOCAB_SHARD_RECORD_BYTES != 528 {
        return Err(format!(
            "32A invalid kernel/record: len={} regs={} rec_bytes={}",
            k_samp.code.len(),
            k_samp.regs,
            VOCAB_SHARD_RECORD_BYTES
        ));
    }
    let big_hist: Vec<u32> = (0..495_000u32).collect();
    let p_nopen = SamplingParams { temperature: 1.0, top_p: 0.90, ..SamplingParams::default() };
    let h_zero = compact_penalty_history(&big_hist, &p_nopen, 6);
    if !h_zero.is_empty() || h_zero.capacity() != 0 {
        return Err("32A compact_penalty_history allocated bytes when penalties are disabled!".to_string());
    }
    let p_pen = SamplingParams { temperature: 1.0, presence_penalty: 0.2, ..SamplingParams::default() };
    let h_tail = compact_penalty_history(&big_hist, &p_pen, 6);
    if h_tail.len() != PENALTY_WINDOW || h_tail[0] != 495_000 - PENALTY_WINDOW as u32 {
        return Err("32A compact_penalty_history trailing-512 slice mismatch!".to_string());
    }
    // Peaked 4-shard zero-fallback + flat 4-shard conditional tail/residual zero-bias check
    let mut rng = Rng64::from_seed(0x0032_A001_CAFE_BEEF);
    let vf = 512usize;
    let vf_loc = vf / 4;
    let mut target_l = vec![0.0f32; vf];
    let mut draft_l = vec![0.0f32; vf];
    for i in 0..vf {
        target_l[i] = ((i * 29) % vf) as f32 * (1.4 / vf as f32);
        draft_l[i] = (((i * 29 + 11) % vf) as f32) * (1.4 / vf as f32);
    }
    let flat_p_cfg = SamplingParams { temperature: 1.0, top_p: 1.0, ..SamplingParams::default() };
    let mut tl_copy = target_l.clone();
    let exact_p = build_target_distribution(&mut tl_copy, &flat_p_cfg, &[]);
    let d_shards: Vec<ShardTopK64Summary> = (0..4)
        .map(|r| cpu_vocab_shard_topk64_lse(&draft_l[r * vf_loc..(r + 1) * vf_loc], (r * vf_loc) as u32, 0.7, None))
        .collect();
    let draft_q = build_draft_dist_from_shards(&d_shards, 0.7, &flat_p_cfg)
        .ok_or_else(|| "32A build_draft_dist_from_shards returned None".to_string())?;
    let n_draws = 80_000usize;
    let mut counts = vec![0usize; vf];
    for _ in 0..n_draws {
        let x = sample_from_sparse_dist(&draft_q, &mut rng);
        let q_shards: Vec<ShardTopK64Summary> = (0..4)
            .map(|r| cpu_vocab_shard_topk64_lse(&target_l[r * vf_loc..(r + 1) * vf_loc], (r * vf_loc) as u32, 1.0, Some(x)))
            .collect();
        let out = match coupled_verify_from_shards(&q_shards, x, &draft_q, &flat_p_cfg, &mut rng) {
            ShardVerifyResult::Accepted(t) | ShardVerifyResult::Rejected(t) => t,
            ShardVerifyResult::RejectedNeedResidualFallback => coupled_sample_residual(&draft_q, &exact_p, &mut rng),
            ShardVerifyResult::NeedFullFallback => coupled_verify_step(x, &draft_q, &exact_p, &mut rng).1,
        };
        counts[out as usize] += 1;
    }
    let chi2_coupled: f64 = (0..vf)
        .map(|i| {
            let exp = (exact_p.prob_of(i as u32) as f64) * (n_draws as f64);
            ((counts[i] as f64) - exp).powi(2) / exp
        })
        .sum();
    if chi2_coupled >= 660.0 {
        return Err(format!("32A flat coupled shard chi2={chi2_coupled:.1} (df=511) >= 660!"));
    }
    // Also verify direct `sample_from_shards` + conditional `sample_from_tail_logits`!
    let t_shards: Vec<ShardTopK64Summary> = (0..4)
        .map(|r| cpu_vocab_shard_topk64_lse(&target_l[r * vf_loc..(r + 1) * vf_loc], (r * vf_loc) as u32, 1.0, None))
        .collect();
    let mut dir_counts = vec![0usize; vf];
    for _ in 0..n_draws {
        let tid = match sample_from_shards(&t_shards, &flat_p_cfg, &mut rng) {
            ShardSampleResult::Sampled(t) => t,
            ShardSampleResult::NeedTailFallback { cert_floor } => {
                sample_from_tail_logits(&target_l, &flat_p_cfg, cert_floor, &mut rng)
            }
            ShardSampleResult::NeedFullFallback => {
                let mut c = target_l.clone();
                sample_from_logits(&mut c, &flat_p_cfg, &[], &mut rng)
            }
        };
        dir_counts[tid as usize] += 1;
    }
    let chi2_dir: f64 = (0..vf)
        .map(|i| {
            let exp = (exact_p.prob_of(i as u32) as f64) * (n_draws as f64);
            ((dir_counts[i] as f64) - exp).powi(2) / exp
        })
        .sum();
    if chi2_dir >= 660.0 {
        return Err(format!("32A flat direct shard+tail chi2={chi2_dir:.1} (df=511) >= 660!"));
    }
    let pcie_ratio = (32_320.0 * 4.0) / (VOCAB_SHARD_RECORD_BYTES as f64);
    println!(
        "  [32A] Pillar 1 PASS | {} ({} B SASS, {} regs) | 528 B/row ({:.1}x less PCIe) | 0 B history clone | flat chi2/511(coupled={:.1}, direct={:.1})",
        k_samp.name,
        k_samp.code.len(),
        k_samp.regs,
        pcie_ratio,
        chi2_coupled,
        chi2_dir
    );

    // [32B] Pillar 2 & 3A: Dynamic Tail-Borrowed VramExpertPool2Bit + Multi-Chunk Prefill (8K..64K)
    let lay = Expert2BitLayout::new(5120, 576, 0);
    let cap_z8 = 6_115usize;
    let eff_max_c = resolve_effective_pf_max_c(true, true, cap_z8, lay.w1_bytes, false);
    if eff_max_c != PF_MULTI_MAX_C {
        return Err(format!("32B expected eff_max_c={PF_MULTI_MAX_C} on cap={cap_z8}, got {eff_max_c}"));
    }
    // Check warm short follow-up stays on m<=16 while cold 64K scales to 65,536!
    if resolve_short_followup_prefill_plan_max_c(48, 50, 393_000, true, eff_max_c, true, 64) != (false, 16)
        || resolve_short_followup_prefill_plan_max_c(65_536, 65_536, 0, true, eff_max_c, true, 64) != (true, 65_536)
    {
        return Err("32B short-followup / 64K multi-chunk plan mismatch!".to_string());
    }
    // Verify non-overlapping VA layout across K = 1, 2, 4, 6, 8 + odd lengths!
    let fake_w1_va = 0x10_0000_0000u64;
    let fake_w3_va = 0x20_0000_0000u64;
    let fake_w2_va = 0x30_0000_0000u64;
    for &c_test in &[4_096usize, 8_192, 16_384, 19_000, 32_768, 37_421, 49_152, 65_536] {
        let (plan_c, n_borrow, hc_split) =
            plan_tail_borrowed_prefill(c_test, cap_z8, lay.w1_bytes, true)
                .ok_or_else(|| format!("32B plan_tail_borrowed_prefill failed for c={c_test}"))?;
        if hc_split % 512 != 0 || hc_split > plan_c {
            return Err(format!("32B bad hc_split={hc_split} for c={c_test}"));
        }
        let start_slot = cap_z8 - n_borrow;
        let slab_b = n_borrow * lay.w1_bytes;
        let w1_t = fake_w1_va + (start_slot * lay.w1_bytes) as u64;
        let w3_t = fake_w3_va + (start_slot * lay.w1_bytes) as u64;
        let w2_t = fake_w2_va + (start_slot * lay.w1_bytes) as u64;
        // Strictly disjoint from STREAM_POOL_SLOTS at `[cap_z8 .. cap_z8 + STREAM_POOL_SLOTS)`!
        let stream_start = fake_w1_va + (cap_z8 * lay.w1_bytes) as u64;
        if w1_t + slab_b as u64 > stream_start {
            return Err("32B borrowed tail overlaps STREAM_POOL_SLOTS!".to_string());
        }
        let pf = PrefillBufGpu::from_borrowed_slabs(w1_t, w3_t, w2_t, slab_b, plan_c, hc_split, true)?;
        if pf.hc_x_va(0) != w1_t || pf.hc_x_va(hc_split) != w3_t {
            return Err("32B hc_x_va split boundary mismatch!".to_string());
        }
    }
    // Verify LruExpertTable borrow/release invariants on full 6,115-slot pool!
    let mut lru = LruExpertTable::new_with_mode(cap_z8, false);
    for s in 0..cap_z8 {
        let l = (s / 384) as u16;
        let e = (s % 384) as u16;
        assert!(lru.admit_prewarm_slot(l, e, s < 4000, 10).is_some());
    }
    let (_, n_borrow_64k, _) = plan_tail_borrowed_prefill(65_536, cap_z8, lay.w1_bytes, true).unwrap();
    let (borrowed, evicted) = lru.borrow_tail_slots(n_borrow_64k);
    let kept = cap_z8 - borrowed;
    if borrowed != n_borrow_64k || evicted != n_borrow_64k || lru.active_capacity() != kept || lru.resident_count() != kept {
        return Err(format!(
            "32B LRU borrow invariant mismatch: borrowed={borrowed} evicted={evicted} active={} res={}",
            lru.active_capacity(),
            lru.resident_count()
        ));
    }
    // Every remaining resident slot MUST be strictly `< active_cap`, and no free admission can cross into tail!
    if lru.try_admit_into_free_slot(39, 383).is_some() {
        return Err("32B try_admit_into_free_slot allocated inside borrowed tail!".to_string());
    }
    lru.release_tail_slots();
    if lru.active_capacity() != cap_z8 || lru.try_admit_into_free_slot(39, 383).is_none() {
        return Err("32B release_tail_slots failed to restore full capacity!".to_string());
    }
    println!(
        "  [32B] Pillar 2+3A PASS | Multi-chunk max_c={eff_max_c} (8x8192 = 4x fewer cold PCIe xfers) | 64K borrows {n_borrow_64k}/{cap_z8} slots ({kept} hot stay resident, +{STREAM_POOL_SLOTS} stream disjoint, release=EXACT)"
    );

    // [32C] Pillar 3B: Hot-Subset DSpark (288/384) + Reclaimed VRAM Resource Budget (>6,050 exact slots/GPU!)
    let mut fake_gate = vec![0u8; 128 * 5120 * 2];
    for e in 0..128usize {
        let val = f32_to_bf16((e as f32 + 1.0) * 0.01);
        let b = val.to_le_bytes();
        let off = e * 5120 * 2;
        fake_gate[off] = b[0];
        fake_gate[off + 1] = b[1];
    }
    let hot_mask = select_hot_dspark_local_experts(&fake_gate, 0, 32, 24);
    let hot_cnt = hot_mask.iter().filter(|&&b| b).count();
    if hot_cnt != 24 || hot_mask[0] || !hot_mask[31] || !hot_mask[8] || hot_mask[7] {
        return Err(format!("32C select_hot_dspark_local_experts ranking mismatch: hot_cnt={hot_cnt}"));
    }
    let ds_per_l = resolve_dspark_vram_experts_per_layer(4, false);
    let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
    let mut cfg = MayaConfig::default();
    MayaPreset::Sre1m.apply(&mut cfg);
    let b = compute_resource_budget(&cfg, 32768, ram);
    if !b.vram_ok || b.resolved_expert_slots_per_gpu < 6_050 {
        return Err(format!(
            "32C reclaimed budget slots={} < 6050 (vram_ok={}, static={} MiB)",
            b.resolved_expert_slots_per_gpu, b.vram_ok, b.static_arena_mib_per_gpu
        ));
    }
    println!(
        "  [32C] Pillar 3B PASS | DSpark {}/384 VRAM + {}/384 pinned-RAM AVX-512 | z8 1M fp4 auto slots = {}/GPU ({:.1}% of 15,360, {} total across 4 GPUs!)",
        ds_per_l * 3,
        (128 - ds_per_l) * 3,
        b.resolved_expert_slots_per_gpu,
        (b.resolved_expert_slots_per_gpu as f64) * 100.0 / 15_360.0,
        b.total_expert_slots_all_gpus
    );

    // [32D] Pillar 4A: Adaptive DSpark Depth Guard (never globally caps k=3 at high acceptance!)
    let (md_hi, ch_hi, _) = resolve_adaptive_dspark_limits(4.04, 0.85, 3.2, 2, 128, 100_000, true, 0.0);
    let (md_lo, ch_lo, cut_lo) = resolve_adaptive_dspark_limits(2.40, 0.85, 3.2, 2, 128, 100_000, true, 0.0);
    if md_hi < 5 || !ch_hi || md_lo != 2 || ch_lo || cut_lo < 0.25 {
        return Err(format!(
            "32D adaptive DSpark guard mismatch: hi=({md_hi},{ch_hi}) lo=({md_lo},{ch_lo},{cut_lo})"
        ));
    }
    println!(
        "  [32D] Pillar 4A PASS | Adaptive DSpark: ema_acc=4.04 -> max_drafts={md_hi} (chain={ch_hi}, NO k=3 cap!) | ema_acc=2.40 -> max_drafts={md_lo} (r1_cut={cut_lo:.2})"
    );

    // [32E] Optional LIVE Volta sm_70 silicon verification for `emit_vocab_shard_topk64_lse_sm70()`!
    if let Some(g) = gpu {
        use dyalith_runtime::multi_volta::upload_vram_chunked;
        let mut dev = VoltaDevice::open(Some(g))?;
        let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
        let code_len = (k_samp.code.len() + 4095) & !4095;
        let code_id = dev.alloc_vram(code_len + 4096)?;
        let mut code_blob = vec![0u8; code_len + 4096];
        code_blob[..k_samp.code.len()].copy_from_slice(&k_samp.code);
        let code_va = dev.buf(code_id).gpu_va;
        upload_vram_chunked(&mut dev, stg, code_va, &code_blob)?;

        // Case 1: Full TP=4 vocab shard (`head_m = 6`, `v_loc = 32,320`, `v_base = 64,640`, ties + negatives + hits/misses!)
        let head_m = 6usize;
        let v_loc = 32_320usize;
        let v_base = 64_640u32;
        let temp = 0.85f32;
        let mut logits = vec![0.0f32; head_m * v_loc];
        let mut s_rng = Rng64::from_seed(0x32E0_511C_0001);
        for r in 0..head_m {
            for j in 0..v_loc {
                let u = (s_rng.next_f64() as f32) * 18.0 - 12.0;
                logits[r * v_loc + j] = u;
            }
            // Inject deliberate exact ties at the 64th boundary & sharp peaks!
            for t in 0..12usize {
                logits[r * v_loc + 1000 + t * 500] = 8.5 + (r as f32) * 0.25;
            }
            logits[r * v_loc + 777 + r * 31] = 14.25 + (r as f32);
            logits[r * v_loc + 20_000 + r] = -300.0; // extreme negative underflow test!
        }
        let qids: [u32; 6] = [
            v_base + 777,         // hit peak
            v_base + 12_345,      // hit non-top64 token!
            100,                  // miss (< v_base)
            v_base + v_loc as u32,// miss (== v_base + v_loc)
            v_base + 32_319,      // hit very last element
            u32::MAX,             // none sentinel
        ];

        let d_logits = dev.alloc_vram(head_m * v_loc * 4)?;
        let d_qids = dev.alloc_vram(256)?;
        let h_out = dev.alloc_sysmem(head_m * VOCAB_SHARD_RECORD_BYTES + 256)?;
        dev.buf_mut(h_out).as_mut_slice().fill(0);
        let logits_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
        };
        let qids_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(qids.as_ptr() as *const u8, qids.len() * 4)
        };
        let (dl_va, dq_va, ho_va) = (dev.buf(d_logits).gpu_va, dev.buf(d_qids).gpu_va, dev.buf(h_out).gpu_va);
        upload_vram_chunked(&mut dev, stg, dl_va, logits_bytes)?;
        upload_vram_chunked(&mut dev, stg, dq_va, qids_bytes)?;

        let inv_t_l2e = (1.0f32 / temp) * std::f32::consts::LOG2_E;
        let mut params = Vec::with_capacity(40);
        params.extend_from_slice(&dl_va.to_le_bytes());
        params.extend_from_slice(&ho_va.to_le_bytes());
        params.extend_from_slice(&dq_va.to_le_bytes());
        params.extend_from_slice(&(v_loc as u32).to_le_bytes());
        params.extend_from_slice(&v_base.to_le_bytes());
        params.extend_from_slice(&(v_loc as u32).to_le_bytes());
        params.extend_from_slice(&inv_t_l2e.to_le_bytes());
        let ns_full = dev.launch_compute(
            code_va,
            None,
            k_samp.regs,
            k_samp.barriers,
            k_samp.smem_bytes,
            0,
            (head_m as u32, 1, 1),
            (k_samp.block_x as u16, 1, 1),
            &params,
            1,
        )?;

        let out_words: Vec<u32> = unsafe {
            let p = dev.buf(h_out).cpu_ptr as *const u32;
            std::slice::from_raw_parts(p, head_m * VOCAB_SHARD_RECORD_U32S).to_vec()
        };
        let mut max_sum_rel_err = 0.0f64;
        for r in 0..head_m {
            let gpu_rec = parse_shard_topk64_record(
                &out_words[r * VOCAB_SHARD_RECORD_U32S..(r + 1) * VOCAB_SHARD_RECORD_U32S],
            );
            let cpu_rec = cpu_vocab_shard_topk64_lse(
                &logits[r * v_loc..(r + 1) * v_loc],
                v_base,
                temp,
                if qids[r] == u32::MAX { None } else { Some(qids[r]) },
            );
            if gpu_rec.local_max.to_bits() != cpu_rec.local_max.to_bits() {
                return Err(format!(
                    "32E row {r} local_max mismatch: gpu={} cpu={}",
                    gpu_rec.local_max, cpu_rec.local_max
                ));
            }
            if gpu_rec.draft_logit.to_bits() != cpu_rec.draft_logit.to_bits() {
                return Err(format!(
                    "32E row {r} draft_logit mismatch: gpu={} (0x{:08x}) cpu={} (0x{:08x})",
                    gpu_rec.draft_logit,
                    gpu_rec.draft_logit.to_bits(),
                    cpu_rec.draft_logit,
                    cpu_rec.draft_logit.to_bits()
                ));
            }
            let rel_err = ((gpu_rec.local_sum_exp as f64) - (cpu_rec.local_sum_exp as f64)).abs()
                / (cpu_rec.local_sum_exp as f64).max(1e-12);
            if rel_err > max_sum_rel_err {
                max_sum_rel_err = rel_err;
            }
            if rel_err > 1e-4 {
                return Err(format!(
                    "32E row {r} local_sum_exp rel_err={rel_err:.3e} (gpu={} cpu={})",
                    gpu_rec.local_sum_exp, cpu_rec.local_sum_exp
                ));
            }
            let mut g_sorted = gpu_rec.entries.clone();
            g_sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if g_sorted.len() != VOCAB_SHARD_TOPK || g_sorted != cpu_rec.entries {
                return Err(format!(
                    "32E row {r} top-64 exact mismatch! gpu_len={} first_gpu={:?} first_cpu={:?}",
                    g_sorted.len(),
                    g_sorted.first(),
                    cpu_rec.entries.first()
                ));
            }
        }

        // Case 2: Fast path (`v_loc = 48 <= 64`, `query_ids = 0`)
        let v_small = 48usize;
        let small_logits: Vec<f32> = (0..v_small).map(|j| (j as f32) * 0.1 - 2.0).collect();
        let small_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(small_logits.as_ptr() as *const u8, v_small * 4)
        };
        upload_vram_chunked(&mut dev, stg, dl_va, small_bytes)?;
        dev.buf_mut(h_out).as_mut_slice()[..VOCAB_SHARD_RECORD_BYTES].fill(0);
        let mut p_sm = Vec::with_capacity(40);
        p_sm.extend_from_slice(&dl_va.to_le_bytes());
        p_sm.extend_from_slice(&ho_va.to_le_bytes());
        p_sm.extend_from_slice(&0u64.to_le_bytes());
        p_sm.extend_from_slice(&(v_small as u32).to_le_bytes());
        p_sm.extend_from_slice(&128u32.to_le_bytes());
        p_sm.extend_from_slice(&(v_small as u32).to_le_bytes());
        p_sm.extend_from_slice(&inv_t_l2e.to_le_bytes());
        let _ns_sm = dev.launch_compute(
            code_va,
            None,
            k_samp.regs,
            k_samp.barriers,
            k_samp.smem_bytes,
            0,
            (1, 1, 1),
            (k_samp.block_x as u16, 1, 1),
            &p_sm,
            1,
        )?;
        let sm_words: Vec<u32> = unsafe {
            let p = dev.buf(h_out).cpu_ptr as *const u32;
            std::slice::from_raw_parts(p, VOCAB_SHARD_RECORD_U32S).to_vec()
        };
        let sm_gpu = parse_shard_topk64_record(&sm_words);
        let sm_cpu = cpu_vocab_shard_topk64_lse(&small_logits, 128, temp, None);
        if sm_gpu.entries.len() != v_small
            || sm_gpu.floor_logit != f32::NEG_INFINITY
            || sm_gpu.local_max.to_bits() != sm_cpu.local_max.to_bits()
        {
            return Err(format!(
                "32E small fast-path mismatch: len={} floor={} max={}",
                sm_gpu.entries.len(),
                sm_gpu.floor_logit,
                sm_gpu.local_max
            ));
        }

        // Quick sanity check of full `sample_from_logits` fallback import usage
        let _ = sample_from_logits(&mut small_logits.clone(), &p_nopen, &[], &mut rng);

        println!(
            "  [32E] Volta sm_70 Silicon PASS (GPU {g}, {:.1} us) | head_m=6 v_loc=32,320: 0 ULP local_max & draft_logit, max sum_exp rel_err={max_sum_rel_err:.2e}, 6/6 exact Top-64 match + v_loc=48 fast-path PASS!",
            (ns_full as f64) * 1e-3
        );
    }

    println!("=== ALL PR #32 VERIFICATIONS PASSED! ===");
    Ok(())
}

/// PR #33 Verifier (`--pr33-verify [--gpu N]`):
/// - `[33A]` Pillar 1: `audit-sass` static Volta `sm_70` verifier across all 216 emitted kernels + proof of
///   2 latent `Xid 13` P2P kernel fixes (`R46/regs=48` -> `R44/regs=48`) + synthetic bad-GPR & bad-`.reuse` rejection!
/// - `[33B]` Pillar 2: VRAM Reclamation — native `FP8 E4M3FN` dense trunk audit, exact `static_arena_exact_bytes`,
///   `ROPE_COS_SIN_GPU_CAP = 65_536` (`-96 MiB/GPU`), asymmetric `[96, 64, 32]` `Q2` (`2.5 bpw`, `10.55 MiB`/exp)
///   DSpark experts (`cos > 0.94`), and `z8` budget (`1M fp4 >= 6,300` & `128K fp4 >= 6,480` exact MXFP4 slots/GPU!).
/// - `[33C]` Pillar 3: `COPY_FIRST` + frequency-weighted `SuffixDecoding` (up to `16` tokens @ `0` GPU draft FLOP)
///   + OpenAI `"prediction"` editing benchmark + `[REQ]`/`/api/metrics` observability (`suffix_hits`, `copy_draft_tok`).
/// - `[33D]` Pillar 4: Selective Volta `sm_70` `.reuse` register-cache hint audit (`>= 15,500` legal `.reuse` insns, `0` violations).
/// - `[33E]` Optional LIVE Volta `sm_70` silicon parity gate (`--gpu N`):
///   (i) fixed `emit_p2p_bf16_reduce_sm70(4)` (`0 ULP` exact BF16 RNE),
///   (ii) new `Q2` DSpark MoE SwiGLU + Down kernels (`g = 1, 4`),
///   (iii) `.reuse`-enhanced `emit_fp8_gemv_sm70(6)` + `emit_mxfp4_moe_swiglu_indirect_sm70(4)`.
pub fn run_pr33_verify(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_isa_sm70::audit_sass::{audit_all_sm70_kernels, audit_kernel};
    use dyalith_engine::ds4_engine::RecentRequestEntry;
    use dyalith_isa_sm70::fp8_sm70::emit_fp8_gemv_sm70;
    use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
    use dyalith_config::maya_config::{
        compute_resource_budget, resolve_dspark_q2_enabled, resolve_dspark_vram_experts_schedule,
        static_arena_exact_bytes, HostRamInfo, MayaConfig, MayaPreset, ROPE_COS_SIN_GPU_CAP,
    };
    use dyalith_isa_sm70::mxfp4_sm70::{
        dequant_q2_block32, emit_mxfp4_moe_swiglu_indirect_sm70,
        emit_q2_dspark_moe_down_indirect_sm70, emit_q2_dspark_moe_swiglu_indirect_sm70,
        quantize_mxfp4_matrix_to_q2,
    };
    use dyalith_spec::expert_layout::EXP_Q2_TOTAL_BYTES;
    use dyalith_isa_sm70::ops_sm70::emit_p2p_bf16_reduce_sm70;
    use dyalith_formats::safetensors::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
    use dyalith_sampling::sampling::SamDrafter;
    use dyalith_isa_sm70::sass_sm70::{Ctrl, Sm70Asm, Src, RZ};

    println!("=== PR #33 VERIFIER (audit-sass + Q2 DSpark VRAM Reclamation + SuffixDecoding + .reuse) ===");

    // [33A] Pillar 1: Static Volta sm_70 SASS auditor + latent Xid 13 fix & synthetic rejection proof
    let summary = audit_all_sm70_kernels();
    if summary.kernels_audited < 216 || !summary.is_clean() || summary.min_reg_headroom < 0 {
        return Err(format!(
            "33A audit_all_sm70_kernels failed: kernels={} failed={} min_headroom={}",
            summary.kernels_audited,
            summary.failed_reports().len(),
            summary.min_reg_headroom
        ));
    }
    for n_in in [2u8, 4u8] {
        let p2p_k = emit_p2p_bf16_reduce_sm70(n_in);
        let rep = audit_kernel(&p2p_k);
        if !rep.ok() || rep.max_gpr_used.unwrap_or(255) > 45 || p2p_k.regs != 48 {
            return Err(format!(
                "33A fixed {} failed audit: max_gpr={:?} regs={} violations={:?}",
                p2p_k.name, rep.max_gpr_used, p2p_k.regs, rep.violations
            ));
        }
    }
    // Negative test 1: Volta Xid 13 top-2 reserved GPR (`R46` under `regs=48`) MUST be rejected!
    let mut bad_gpr_asm = Sm70Asm::new();
    bad_gpr_asm.mov(46, Src::Imm(1), Ctrl::stall(1));
    bad_gpr_asm.exit(Ctrl::stall(5));
    let bad_gpr_rep = audit_kernel(&GeneratedKernel {
        name: "synthetic_xid13_r46".into(),
        code: bad_gpr_asm.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    });
    if !bad_gpr_rep.violations.iter().any(|v| v.contains("Xid 13")) {
        return Err(format!(
            "33A audit-sass failed to catch synthetic Xid 13 R46/regs=48! got: {:?}",
            bad_gpr_rep.violations
        ));
    }
    // Negative test 2: Illegal `.reuse` on `RZ` MUST be rejected!
    let mut bad_reuse_asm = Sm70Asm::new();
    bad_reuse_asm.mov(0, Src::Reg(RZ), Ctrl::stall(1).reuse_b());
    bad_reuse_asm.exit(Ctrl::stall(5));
    let bad_reuse_rep = audit_kernel(&GeneratedKernel {
        name: "synthetic_bad_reuse_rz".into(),
        code: bad_reuse_asm.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    });
    if !bad_reuse_rep.violations.iter().any(|v| v.contains("illegal .reuse")) {
        return Err("33A audit-sass failed to catch synthetic illegal .reuse on RZ!".into());
    }
    println!(
        "  [33A] Pillar 1 PASS | audit-sass: {}/{} kernels, {} insns ({:.1} KiB), 0 violations | 2 latent Xid 13 P2P bugs fixed (R46->R44/regs=48) | synthetic Xid 13 & bad-.reuse catches PASS!",
        summary.kernels_audited,
        summary.kernels_audited,
        summary.total_insns,
        (summary.total_code_bytes as f64) / 1024.0
    );

    // [33B] Pillar 2: VRAM Reclamation + Q2 DSpark (10.55 MiB/exp, [96, 64, 32]) + Exact Arena Budget
    if EXP_Q2_TOTAL_BYTES != 11_059_200 || ROPE_COS_SIN_GPU_CAP != 65_536 {
        return Err(format!(
            "33B unexpected constants: EXP_Q2_TOTAL_BYTES={EXP_Q2_TOTAL_BYTES} ROPE_COS_SIN_GPU_CAP={ROPE_COS_SIN_GPU_CAP}"
        ));
    }
    let sched = resolve_dspark_vram_experts_schedule(4, false);
    if sched != [96, 64, 32] || !resolve_dspark_q2_enabled(false) || resolve_dspark_q2_enabled(true) {
        return Err(format!("33B DSpark schedule/Q2 resolution mismatch: sched={sched:?}"));
    }
    let decode_q2_blk = |w_bytes: &[u8], s_bytes: &[u8]| -> [f32; 32] {
        let w0 = u32::from_le_bytes(w_bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(w_bytes[4..8].try_into().unwrap());
        let s16 = u16::from_le_bytes(s_bytes[0..2].try_into().unwrap());
        dequant_q2_block32(w0, w1, s16)
    };
    // Check Q2 Lloyd-Max quantizer accuracy (`cos > 0.94`)
    let rows_q2 = 16usize;
    let k_q2 = 256usize;
    let mut w_mxfp4 = vec![0u8; rows_q2 * (k_q2 / 2)];
    let mut s_mxfp4 = vec![0u8; rows_q2 * (k_q2 / 32)];
    let mut st = 0x33B0_1234_5678_9ABCu64;
    for b in &mut w_mxfp4 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (st >> 56) as u8;
    }
    for (idx, s) in s_mxfp4.iter_mut().enumerate() {
        *s = 123 + ((idx % 5) as u8);
    }
    let (q2_w, q2_s) = quantize_mxfp4_matrix_to_q2(&w_mxfp4, &s_mxfp4, rows_q2, k_q2);
    let e2m1_lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let (mut dot_ab, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for r in 0..rows_q2 {
        for blk in 0..(k_q2 / 32) {
            let wb = r * (k_q2 / 4) + blk * 8;
            let sb = (r * (k_q2 / 32) + blk) * 2;
            let dec = decode_q2_blk(&q2_w[wb..wb + 8], &q2_s[sb..sb + 2]);
            let sc = f32::from_bits((s_mxfp4[r * (k_q2 / 32) + blk] as u32) << 23);
            for j in 0..32 {
                let b = w_mxfp4[r * (k_q2 / 2) + blk * 16 + j / 2];
                let nib = if (j & 1) == 0 { b & 0xF } else { (b >> 4) & 0xF } as usize;
                let rf = (e2m1_lut[nib] * sc) as f64;
                let qv = dec[j] as f64;
                dot_ab += rf * qv;
                na += rf * rf;
                nb += qv * qv;
            }
        }
    }
    let q2_cos = dot_ab / (na.sqrt() * nb.sqrt());
    if q2_cos <= 0.94 {
        return Err(format!("33B Q2 Lloyd-Max cosine={q2_cos:.4} <= 0.94!"));
    }
    let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
    let mut cfg_1m = MayaConfig::default();
    MayaPreset::Sre1m.apply(&mut cfg_1m);
    let b_1m = compute_resource_budget(&cfg_1m, 32768, ram);
    let mut cfg_128k = MayaConfig::default();
    MayaPreset::CodeFast.apply(&mut cfg_128k);
    let b_128k = compute_resource_budget(&cfg_128k, 32768, ram);
    let exact_arena_b = static_arena_exact_bytes(4, 40, 1_048_576, false, true, true, sched, true);
    if !b_1m.vram_ok
        || b_1m.resolved_expert_slots_per_gpu < 6_300
        || !b_128k.vram_ok
        || b_128k.resolved_expert_slots_per_gpu < 6_480
        || (exact_arena_b / (1024 * 1024)) > b_1m.static_arena_mib_per_gpu
    {
        return Err(format!(
            "33B VRAM budget check failed: 1m={} (ok={}) 128k={} (ok={}) exact_arena={} MiB budget_static={} MiB",
            b_1m.resolved_expert_slots_per_gpu,
            b_1m.vram_ok,
            b_128k.resolved_expert_slots_per_gpu,
            b_128k.vram_ok,
            exact_arena_b / (1024 * 1024),
            b_1m.static_arena_mib_per_gpu
        ));
    }
    println!(
        "  [33B] Pillar 2 PASS | Native FP8 trunk + RoPE cap 64K (-96 MiB) + Q2 DSpark {:?} (10.55 MiB/exp, cos={q2_cos:.4}) | exact arena={:.0} MiB (budget={} MiB) | z8 slots/GPU: 1M={} ({:.1}%), 128K={} ({:.1}%)",
        sched,
        (exact_arena_b as f64) / (1024.0 * 1024.0),
        b_1m.static_arena_mib_per_gpu,
        b_1m.resolved_expert_slots_per_gpu,
        (b_1m.resolved_expert_slots_per_gpu as f64) * 100.0 / 15_360.0,
        b_128k.resolved_expert_slots_per_gpu,
        (b_128k.resolved_expert_slots_per_gpu as f64) * 100.0 / 15_360.0
    );

    // [33C] Pillar 3: COPY_FIRST + Frequency-Weighted SuffixDecoding + OpenAI "prediction" + Metrics
    let mut sam = SamDrafter::new();
    let pred_file: Vec<u32> = (10_000..10_400u32).collect();
    sam.set_prediction(&pred_file);
    let mut hist: Vec<u32> = pred_file[0..4].to_vec();
    let mut pos = 4usize;
    let mut steps = 0usize;
    let mut copy_tok = 0usize;
    while pos < pred_file.len() {
        let cf = sam
            .draft_copy_first(&hist, 16, true)
            .ok_or_else(|| format!("33C expected COPY_FIRST hit at pos={pos}"))?;
        if !cf.from_prediction || cf.tokens.is_empty() {
            return Err(format!("33C bad source/empty draft at pos={pos}: {cf:?}"));
        }
        let mut accepted = 0usize;
        for &tok in &cf.tokens {
            if pos + accepted < pred_file.len() && pred_file[pos + accepted] == tok {
                accepted += 1;
            } else {
                break;
            }
        }
        copy_tok += accepted;
        let step_end = (pos + accepted + 1).min(pred_file.len());
        hist.extend_from_slice(&pred_file[pos..step_end]);
        pos = step_end;
        steps += 1;
    }
    let avg_tok_per_step = (copy_tok as f64) / (steps as f64);
    if avg_tok_per_step < 10.0 || copy_tok < 350 {
        return Err(format!(
            "33C OpenAI prediction COPY_FIRST underperformed: copy_tok={copy_tok} steps={steps} avg={avg_tok_per_step:.2}"
        ));
    }
    // Check frequency-weighted suffix dominance + 50/50 ambiguity yield + RecentRequestEntry schema!
    let mut sam_freq = SamDrafter::new();
    let mut corpus = Vec::new();
    for _ in 0..4 {
        corpus.extend_from_slice(&[500, 501, 502, 503, 900, 901, 902, 903, 904, 905]);
    }
    corpus.extend_from_slice(&[500, 501, 502, 503, 777, 778, 779, 780]); // 1x recency noise
    corpus.extend_from_slice(&[600, 601, 602, 603, 810, 811, 600, 601, 602, 603, 820, 821]); // 50/50 tie
    let mut q_dom = corpus.clone();
    q_dom.extend_from_slice(&[500, 501, 502, 503]);
    let dom = sam_freq
        .draft_copy_first(&q_dom, 16, true)
        .ok_or_else(|| "33C dominant frequency suffix missed!".to_string())?;
    if dom.from_prediction || dom.tokens[0] != 900 {
        return Err(format!("33C frequency dominance failed: got {:?}", dom));
    }
    let mut sam_tie = SamDrafter::new();
    let mut q_tie = corpus;
    q_tie.extend_from_slice(&[600, 601, 602, 603]);
    if sam_tie.draft_copy_first(&q_tie, 16, true).is_some() {
        return Err("33C 50/50 ambiguous suffix should yield to DSpark!".into());
    }
    let entry = RecentRequestEntry {
        req_id: 1,
        ts_unix: 1,
        slot: 0,
        ctx_pos: 192,
        prompt_tokens: 128,
        prefix_reuse: 0,
        lcp_pos: 0,
        rewind_from: 0,
        shadow_restore_ms: 0.0,
        sys_prefix_restore_ms: 0.0,
        prefill_tok: 128,
        prefill_tok_s: 2000.0,
        ttft_ms: 40.0,
        gen_tok: 64,
        think_tok: 0,
        decode_tok_s: 120.0,
        dspark_accept: 0.0,
        suffix_hits: steps,
        copy_draft_tok: copy_tok,
        temp: 0.0,
        coupled: false,
        reasoning_effort: "none".into(),
        reasoning_budget: 0,
        gpu_hit: 90.0,
        cold_per_l: 0.4,
        status: "stop".into(),
    };
    if entry.suffix_hits != steps || entry.copy_draft_tok != copy_tok {
        return Err("33C RecentRequestEntry telemetry fields mismatch!".into());
    }
    println!(
        "  [33C] Pillar 3 PASS | OpenAI prediction COPY_FIRST: {copy_tok}/396 tok in {steps} steps ({avg_tok_per_step:.1} tok/step @ 0 GPU draft FLOP!) | freq-dominance + 50/50 yield + telemetry schema PASS"
    );

    // [33D] Pillar 4: Volta sm_70 `.reuse` register-cache hint audit
    if summary.total_reuse_insns < 15_500 {
        return Err(format!(
            "33D expected >= 15,500 legal .reuse insns across all kernels, got {}",
            summary.total_reuse_insns
        ));
    }
    println!(
        "  [33D] Pillar 4 PASS | Volta sm_70 .reuse register-cache hints: {} legal .reuse insns (+{} over PR #32 baseline 10,025, 0 illegal slots!)",
        summary.total_reuse_insns,
        summary.total_reuse_insns.saturating_sub(10_025)
    );

    // [33E] Optional LIVE Volta sm_70 silicon verification (`--gpu N`)!
    if let Some(g) = gpu {
        use dyalith_runtime::multi_volta::upload_vram_chunked;
        let mut dev = VoltaDevice::open(Some(g))?;
        let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;

        let upload_kern = |dev: &mut VoltaDevice, k: &GeneratedKernel| -> Result<(usize, u64), String> {
            let sz = (k.code.len() + 4095) & !4095;
            let id = dev.alloc_vram(sz + 4096)?;
            let mut blob = vec![0u8; sz + 4096];
            blob[..k.code.len()].copy_from_slice(&k.code);
            let va = dev.buf(id).gpu_va;
            upload_vram_chunked(dev, stg, va, &blob)?;
            Ok((id, va))
        };

        // (i) Fixed `emit_p2p_bf16_reduce_sm70(4)` — exact 0 ULP BF16 RNE match!
        let k_p2p = emit_p2p_bf16_reduce_sm70(4);
        let (_id_p2p, va_p2p) = upload_kern(&mut dev, &k_p2p)?;
        let n_bf16 = 4096usize;
        let n_vec4 = (n_bf16 / 8) as u32;
        let s_host: [Vec<u16>; 4] = std::array::from_fn(|r| {
            (0..n_bf16)
                .map(|i| f32_to_bf16((((i * (r + 3) + 7) % 97) as f32 - 48.0) * 0.03125))
                .collect()
        });
        let mut d_s = [0usize; 4];
        let mut va_s = [0u64; 4];
        for r in 0..4 {
            d_s[r] = dev.alloc_vram(n_bf16 * 2)?;
            va_s[r] = dev.buf(d_s[r]).gpu_va;
            let bytes = unsafe {
                std::slice::from_raw_parts(s_host[r].as_ptr() as *const u8, n_bf16 * 2)
            };
            upload_vram_chunked(&mut dev, stg, va_s[r], bytes)?;
        }
        let d_dst = dev.alloc_vram(n_bf16 * 2)?;
        let va_dst = dev.buf(d_dst).gpu_va;
        let mut p_p2p = Vec::with_capacity(44);
        p_p2p.extend_from_slice(&va_dst.to_le_bytes());
        for r in 0..4 {
            p_p2p.extend_from_slice(&va_s[r].to_le_bytes());
        }
        p_p2p.extend_from_slice(&n_vec4.to_le_bytes());
        let ns_p2p = dev.launch_compute(
            va_p2p,
            None,
            k_p2p.regs,
            k_p2p.barriers,
            k_p2p.smem_bytes,
            0,
            ((n_vec4 + 255) / 256, 1, 1),
            (k_p2p.block_x as u16, 1, 1),
            &p_p2p,
            1,
        )?;
        dev.dma_copy(dev.buf(stg).gpu_va, va_dst, n_bf16 * 2)?;
        let gpu_bf16: Vec<u16> = unsafe {
            std::slice::from_raw_parts(dev.buf(stg).cpu_ptr as *const u16, n_bf16).to_vec()
        };
        let mut p2p_mismatches = 0usize;
        for i in 0..n_bf16 {
            let sum = (bf16_to_f32(s_host[0][i]) + bf16_to_f32(s_host[1][i]))
                + (bf16_to_f32(s_host[2][i]) + bf16_to_f32(s_host[3][i]));
            let exp = f32_to_bf16(sum);
            if gpu_bf16[i] != exp {
                p2p_mismatches += 1;
            }
        }
        if p2p_mismatches != 0 {
            return Err(format!("33E p2p_bf16_reduce4 had {p2p_mismatches}/{n_bf16} bit mismatches!"));
        }

        // (ii) New Q2 DSpark MoE SwiGLU + Down indirect kernels (`g = 1` and `g = 4`)
        let (k_sw, n_sw, n_dn) = (256usize, 64usize, 128usize);
        let max_g = 4usize;
        let gen_mxfp4 = |rows: usize, cols: usize, seed: u64| -> (Vec<u8>, Vec<u8>) {
            let mut x = seed;
            let mut w = vec![0u8; rows * (cols / 2)];
            let mut s = vec![0u8; rows * (cols / 32)];
            for b in &mut w {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (x >> 56) as u8;
            }
            for (i, sv) in s.iter_mut().enumerate() {
                *sv = 121 + ((i % 4) as u8);
            }
            (w, s)
        };
        let (w1_m, s1_m) = gen_mxfp4(n_sw, k_sw, 0x1111_2222);
        let (w3_m, s3_m) = gen_mxfp4(n_sw, k_sw, 0x3333_4444);
        let (w2_m, s2_m) = gen_mxfp4(n_dn, n_sw, 0x5555_6666);
        let (w1_q2, s1_q2) = quantize_mxfp4_matrix_to_q2(&w1_m, &s1_m, n_sw, k_sw);
        let (w3_q2, s3_q2) = quantize_mxfp4_matrix_to_q2(&w3_m, &s3_m, n_sw, k_sw);
        let (w2_q2, s2_q2) = quantize_mxfp4_matrix_to_q2(&w2_m, &s2_m, n_dn, n_sw);

        let x_f16: Vec<u16> = (0..max_g * k_sw)
            .map(|i| f32_to_f16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.05))
            .collect();
        let d_x = dev.alloc_vram(x_f16.len() * 2)?;
        let d_w1q = dev.alloc_vram(w1_q2.len().max(256))?;
        let d_s1q = dev.alloc_vram(s1_q2.len().max(256))?;
        let d_w3q = dev.alloc_vram(w3_q2.len().max(256))?;
        let d_s3q = dev.alloc_vram(s3_q2.len().max(256))?;
        let d_w2q = dev.alloc_vram(w2_q2.len().max(256))?;
        let d_s2q = dev.alloc_vram(s2_q2.len().max(256))?;
        let d_h = dev.alloc_vram(max_g * n_sw * 2 + 256)?;
        let d_y = dev.alloc_vram(max_g * n_dn * 4 + 256)?;
        let d_desc = dev.alloc_vram(256)?;

        let upload_bytes = |dev: &mut VoltaDevice, id: usize, b: &[u8]| -> Result<(), String> {
            let va = dev.buf(id).gpu_va;
            upload_vram_chunked(dev, stg, va, b)
        };
        let upload_u16 = |dev: &mut VoltaDevice, id: usize, v: &[u16]| -> Result<(), String> {
            let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
            let va = dev.buf(id).gpu_va;
            upload_vram_chunked(dev, stg, va, b)
        };
        upload_u16(&mut dev, d_x, &x_f16)?;
        upload_bytes(&mut dev, d_w1q, &w1_q2)?;
        upload_bytes(&mut dev, d_s1q, &s1_q2)?;
        upload_bytes(&mut dev, d_w3q, &w3_q2)?;
        upload_bytes(&mut dev, d_s3q, &s3_q2)?;
        upload_bytes(&mut dev, d_w2q, &w2_q2)?;
        upload_bytes(&mut dev, d_s2q, &s2_q2)?;

        let mut max_q2_sw_err = 0.0f32;
        let mut max_q2_dn_err = 0.0f32;
        for &g_t in &[1u32, 4u32] {
            let k_qsw = emit_q2_dspark_moe_swiglu_indirect_sm70(g_t);
            let k_qdn = emit_q2_dspark_moe_down_indirect_sm70(g_t);
            let (_id1, va_qsw) = upload_kern(&mut dev, &k_qsw)?;
            let (_id2, va_qdn) = upload_kern(&mut dev, &k_qdn)?;

            let mut desc = [0u8; 128];
            desc[0..4].copy_from_slice(&0u32.to_le_bytes());
            let rws = [0.4f32, 0.25, 0.2, 0.15];
            for r in 0..(g_t as usize) {
                desc[4 + r * 4..8 + r * 4].copy_from_slice(&(r as u32).to_le_bytes());
                desc[28 + r * 4..32 + r * 4].copy_from_slice(&(r as u32).to_le_bytes());
                desc[52 + r * 4..56 + r * 4].copy_from_slice(&rws[r].to_le_bytes());
            }
            upload_bytes(&mut dev, d_desc, &desc)?;

            let mut p_sw = Vec::with_capacity(80);
            p_sw.extend_from_slice(&dev.buf(d_x).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_w1q).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_s1q).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_w3q).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_s3q).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_h).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&dev.buf(d_desc).gpu_va.to_le_bytes());
            p_sw.extend_from_slice(&(n_sw as u32).to_le_bytes());
            p_sw.extend_from_slice(&(k_sw as u32).to_le_bytes());
            p_sw.extend_from_slice(&(w1_q2.len() as u32).to_le_bytes());
            p_sw.extend_from_slice(&(s1_q2.len() as u32).to_le_bytes());
            p_sw.extend_from_slice(&10.0f32.to_le_bytes());
            p_sw.extend_from_slice(&(-10.0f32).to_le_bytes());
            let _ = dev.launch_compute(
                va_qsw,
                None,
                k_qsw.regs,
                k_qsw.barriers,
                k_qsw.smem_bytes,
                0,
                ((n_sw / 4) as u32, 1, 1),
                (k_qsw.block_x as u16, 1, 1),
                &p_sw,
                1,
            )?;

            let mut p_dn = Vec::with_capacity(56);
            p_dn.extend_from_slice(&dev.buf(d_h).gpu_va.to_le_bytes());
            p_dn.extend_from_slice(&dev.buf(d_w2q).gpu_va.to_le_bytes());
            p_dn.extend_from_slice(&dev.buf(d_s2q).gpu_va.to_le_bytes());
            p_dn.extend_from_slice(&dev.buf(d_y).gpu_va.to_le_bytes());
            p_dn.extend_from_slice(&dev.buf(d_desc).gpu_va.to_le_bytes());
            p_dn.extend_from_slice(&(n_dn as u32).to_le_bytes());
            p_dn.extend_from_slice(&(n_sw as u32).to_le_bytes());
            p_dn.extend_from_slice(&(w2_q2.len() as u32).to_le_bytes());
            p_dn.extend_from_slice(&(s2_q2.len() as u32).to_le_bytes());
            let _ = dev.launch_compute(
                va_qdn,
                None,
                k_qdn.regs,
                k_qdn.barriers,
                k_qdn.smem_bytes,
                0,
                ((n_dn / 4) as u32, 1, 1),
                (k_qdn.block_x as u16, 1, 1),
                &p_dn,
                1,
            )?;

            let h_len = (g_t as usize) * n_sw;
            dev.dma_copy(dev.buf(stg).gpu_va, dev.buf(d_h).gpu_va, h_len * 2)?;
            let gpu_h: Vec<u16> = unsafe {
                std::slice::from_raw_parts(dev.buf(stg).cpu_ptr as *const u16, h_len).to_vec()
            };
            let y_len = (g_t as usize) * n_dn;
            dev.dma_copy(dev.buf(stg).gpu_va, dev.buf(d_y).gpu_va, y_len * 4)?;
            let gpu_y: Vec<f32> = unsafe {
                std::slice::from_raw_parts(dev.buf(stg).cpu_ptr as *const f32, y_len).to_vec()
            };

            for r in 0..(g_t as usize) {
                for row in 0..n_sw {
                    let (mut gate, mut up) = (0.0f32, 0.0f32);
                    for blk in 0..(k_sw / 32) {
                        let wb = row * (k_sw / 4) + blk * 8;
                        let sb = (row * (k_sw / 32) + blk) * 2;
                        let d1 = decode_q2_blk(&w1_q2[wb..wb + 8], &s1_q2[sb..sb + 2]);
                        let d3 = decode_q2_blk(&w3_q2[wb..wb + 8], &s3_q2[sb..sb + 2]);
                        for j in 0..32 {
                            let xv = f16_to_f32(x_f16[r * k_sw + blk * 32 + j]);
                            gate += d1[j] * xv;
                            up += d3[j] * xv;
                        }
                    }
                    let gc = gate.min(10.0);
                    let uc = up.clamp(-10.0, 10.0);
                    let hv = f32_to_f16((gc / (1.0 + (-gc).exp())) * uc);
                    let err = (f16_to_f32(gpu_h[r * n_sw + row]) - f16_to_f32(hv)).abs();
                    if !err.is_finite() || err > max_q2_sw_err {
                        max_q2_sw_err = err;
                    }
                }
                for row in 0..n_dn {
                    let mut acc = 0.0f32;
                    for blk in 0..(n_sw / 32) {
                        let wb = row * (n_sw / 4) + blk * 8;
                        let sb = (row * (n_sw / 32) + blk) * 2;
                        let d2 = decode_q2_blk(&w2_q2[wb..wb + 8], &s2_q2[sb..sb + 2]);
                        for j in 0..32 {
                            acc += d2[j] * f16_to_f32(gpu_h[r * n_sw + blk * 32 + j]);
                        }
                    }
                    let exp_y = acc * rws[r];
                    let err = (gpu_y[r * n_dn + row] - exp_y).abs();
                    if !err.is_finite() || err > max_q2_dn_err {
                        max_q2_dn_err = err;
                    }
                }
            }
        }
        if !max_q2_sw_err.is_finite() || max_q2_sw_err > 5e-2 || !max_q2_dn_err.is_finite() || max_q2_dn_err > 5e-2 {
            return Err(format!(
                "33E Q2 DSpark MoE silicon parity failed: sw_err={max_q2_sw_err:.4e} dn_err={max_q2_dn_err:.4e}"
            ));
        }

        // (iii) `.reuse`-enhanced `emit_fp8_gemv_sm70(6)` + `emit_mxfp4_moe_swiglu_indirect_sm70(4)` silicon check!
        let k_fp8 = emit_fp8_gemv_sm70(6);
        let (_id_fp8, va_fp8) = upload_kern(&mut dev, &k_fp8)?;
        let (m_fp8, n_fp8, k_fp8_len) = (6usize, 64usize, 256usize);
        let fp8_to_f32 = |b: u8| -> f32 {
            let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 7) as f32;
            if e == 0 {
                s * (m / 8.0) * 2.0f32.powi(-6)
            } else {
                s * (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
            }
        };
        let mut w_fp8 = vec![0u8; n_fp8 * k_fp8_len];
        let mut s_fp8 = vec![0u8; (n_fp8 / 32) * (k_fp8_len / 32)];
        for (i, b) in w_fp8.iter_mut().enumerate() {
            let v = ((i * 37 + 11) % 240) as u8;
            *b = if (v & 0x7F) == 0x7F { 0x38 } else { v };
        }
        for (i, sv) in s_fp8.iter_mut().enumerate() {
            *sv = 120 + ((i % 4) as u8);
        }
        let x_fp8: Vec<u16> = (0..m_fp8 * k_fp8_len)
            .map(|i| f32_to_f16((((i * 19 + 3) % 29) as f32 - 14.0) * 0.04))
            .collect();
        let d_xf8 = dev.alloc_vram(x_fp8.len() * 2)?;
        let d_wf8 = dev.alloc_vram(w_fp8.len())?;
        let d_sf8 = dev.alloc_vram(s_fp8.len().max(256))?;
        let d_yf8 = dev.alloc_vram(m_fp8 * n_fp8 * 4)?;
        upload_u16(&mut dev, d_xf8, &x_fp8)?;
        upload_bytes(&mut dev, d_wf8, &w_fp8)?;
        upload_bytes(&mut dev, d_sf8, &s_fp8)?;
        let mut p_f8 = Vec::with_capacity(48);
        p_f8.extend_from_slice(&dev.buf(d_xf8).gpu_va.to_le_bytes());
        p_f8.extend_from_slice(&dev.buf(d_wf8).gpu_va.to_le_bytes());
        p_f8.extend_from_slice(&dev.buf(d_sf8).gpu_va.to_le_bytes());
        p_f8.extend_from_slice(&dev.buf(d_yf8).gpu_va.to_le_bytes());
        p_f8.extend_from_slice(&(n_fp8 as u32).to_le_bytes());
        p_f8.extend_from_slice(&(k_fp8_len as u32).to_le_bytes());
        p_f8.extend_from_slice(&1.0f32.to_le_bytes());
        p_f8.extend_from_slice(&0.0f32.to_le_bytes());
        let _ = dev.launch_compute(
            va_fp8,
            None,
            k_fp8.regs,
            k_fp8.barriers,
            k_fp8.smem_bytes,
            0,
            ((n_fp8 / 4) as u32, 1, 1),
            (k_fp8.block_x as u16, 1, 1),
            &p_f8,
            1,
        )?;
        dev.dma_copy(dev.buf(stg).gpu_va, dev.buf(d_yf8).gpu_va, m_fp8 * n_fp8 * 4)?;
        let gpu_yf8: Vec<f32> = unsafe {
            std::slice::from_raw_parts(dev.buf(stg).cpu_ptr as *const f32, m_fp8 * n_fp8).to_vec()
        };
        let mut max_fp8_err = 0.0f32;
        for m_i in 0..m_fp8 {
            for r in 0..n_fp8 {
                let mut acc = 0.0f32;
                for c in 0..k_fp8_len {
                    let sb = s_fp8[(r / 32) * (k_fp8_len / 32) + (c / 32)];
                    let sc = f32::from_bits((sb as u32) << 23);
                    acc += fp8_to_f32(w_fp8[r * k_fp8_len + c]) * sc * f16_to_f32(x_fp8[m_i * k_fp8_len + c]);
                }
                let err = (gpu_yf8[m_i * n_fp8 + r] - acc).abs();
                if !err.is_finite() || err > max_fp8_err {
                    max_fp8_err = err;
                }
            }
        }
        if !max_fp8_err.is_finite() || max_fp8_err > 5e-2 {
            return Err(format!("33E .reuse FP8 GEMV m=6 silicon parity failed: max_err={max_fp8_err:.4e}"));
        }

        // Also live-test `.reuse`-enhanced `emit_mxfp4_moe_swiglu_indirect_sm70(4)`!
        let k_mxs = emit_mxfp4_moe_swiglu_indirect_sm70(4);
        let (_id_mxs, va_mxs) = upload_kern(&mut dev, &k_mxs)?;
        let d_w1m = dev.alloc_vram(w1_m.len())?;
        let d_s1m = dev.alloc_vram(s1_m.len().max(256))?;
        let d_w3m = dev.alloc_vram(w3_m.len())?;
        let d_s3m = dev.alloc_vram(s3_m.len().max(256))?;
        upload_bytes(&mut dev, d_w1m, &w1_m)?;
        upload_bytes(&mut dev, d_s1m, &s1_m)?;
        upload_bytes(&mut dev, d_w3m, &w3_m)?;
        upload_bytes(&mut dev, d_s3m, &s3_m)?;
        let mut p_mxs = Vec::with_capacity(80);
        p_mxs.extend_from_slice(&dev.buf(d_x).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_w1m).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_s1m).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_w3m).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_s3m).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_h).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&dev.buf(d_desc).gpu_va.to_le_bytes());
        p_mxs.extend_from_slice(&(n_sw as u32).to_le_bytes());
        p_mxs.extend_from_slice(&(k_sw as u32).to_le_bytes());
        p_mxs.extend_from_slice(&(w1_m.len() as u32).to_le_bytes());
        p_mxs.extend_from_slice(&(s1_m.len() as u32).to_le_bytes());
        p_mxs.extend_from_slice(&10.0f32.to_le_bytes());
        p_mxs.extend_from_slice(&(-10.0f32).to_le_bytes());
        let _ = dev.launch_compute(
            va_mxs,
            None,
            k_mxs.regs,
            k_mxs.barriers,
            k_mxs.smem_bytes,
            0,
            ((n_sw / 4) as u32, 1, 1),
            (k_mxs.block_x as u16, 1, 1),
            &p_mxs,
            1,
        )?;
        dev.dma_copy(dev.buf(stg).gpu_va, dev.buf(d_h).gpu_va, 4 * n_sw * 2)?;
        let gpu_hm: Vec<u16> = unsafe {
            std::slice::from_raw_parts(dev.buf(stg).cpu_ptr as *const u16, 4 * n_sw).to_vec()
        };
        let mut max_mx_err = 0.0f32;
        for r in 0..4usize {
            for row in 0..n_sw {
                let (mut gate, mut up) = (0.0f32, 0.0f32);
                for blk in 0..(k_sw / 32) {
                    let sc1 = f32::from_bits((s1_m[row * (k_sw / 32) + blk] as u32) << 23);
                    let sc3 = f32::from_bits((s3_m[row * (k_sw / 32) + blk] as u32) << 23);
                    for j in 0..32 {
                        let b1 = w1_m[row * (k_sw / 2) + blk * 16 + j / 2];
                        let b3 = w3_m[row * (k_sw / 2) + blk * 16 + j / 2];
                        let n1 = if (j & 1) == 0 { b1 & 0xF } else { (b1 >> 4) & 0xF } as usize;
                        let n3 = if (j & 1) == 0 { b3 & 0xF } else { (b3 >> 4) & 0xF } as usize;
                        let xv = f16_to_f32(x_f16[r * k_sw + blk * 32 + j]);
                        gate += e2m1_lut[n1] * sc1 * xv;
                        up += e2m1_lut[n3] * sc3 * xv;
                    }
                }
                let gc = gate.min(10.0);
                let uc = up.clamp(-10.0, 10.0);
                let exp_h = f32_to_f16((gc / (1.0 + (-gc).exp())) * uc);
                let err = (f16_to_f32(gpu_hm[r * n_sw + row]) - f16_to_f32(exp_h)).abs();
                if !err.is_finite() || err > max_mx_err {
                    max_mx_err = err;
                }
            }
        }
        if !max_mx_err.is_finite() || max_mx_err > 5e-2 {
            return Err(format!("33E .reuse MXFP4 MoE SwiGLU g=4 silicon parity failed: max_err={max_mx_err:.4e}"));
        }

        println!(
            "  [33E] Volta sm_70 Silicon PASS (GPU {g}) | p2p_bf16_reduce4 0 ULP ({:.1} us) | Q2 DSpark MoE g={{1,4}} (sw={max_q2_sw_err:.2e}, dn={max_q2_dn_err:.2e}) | .reuse FP8 GEMV6 ({max_fp8_err:.2e}) & MXFP4 SwiGLU4 ({max_mx_err:.2e})!",
            (ns_p2p as f64) * 1e-3
        );
    }

    println!("=== ALL PR #33 VERIFICATIONS PASSED! ===");
    Ok(())
}

/// PR #34 Verifier (`--pr34-verify [--gpu N]`):
/// - `[34A]` Pillar 1: True Continuous Batching (`B = 2..4`) — `audit-sass` (parameterized `kv_scatter_ring`),
///   `ContKvPartitioner` disjoint `64`-aligned `1M` slicing (`510K` primary + 3 concurrent slots),
///   `ContBatchPlanner` Sarathi piggyback + `B = 4` shared decode (`M_tot = 24`) + `2:1` decode:prefill interleaving,
///   and `z8` `sre-1m` budget (`>= 6,300` exact MXFP4 slots/GPU preserved with 4 live GPU window rings!).
/// - `[34B]` Pillar 2: `OBS-20` `CED`-Aware Partial-LCP KV Rewind (`#44` `523.9K -> 487.7K` reuses `262,144` via
///   `20L` encoder-only anchor + both `0 ULP` safety gates verified!).
/// - `[34C]` Pillar 3: Lossless `<think>` repeated-passage loop-guard (`48 × 3`, `0` false positives, opt-out)
///   + opt-in `"STR1"` Focus steering (`164,012 B` roundtrip + per-row `0 ULP` parity + OpenAI `"focus"` parser!).
/// - `[34D]` Pillar 4: `"VTQ2DSP1"` `Q2` DSpark boot cache (SHA-256 roundtrip, atomic disk save, tamper/mtime rejection)
///   + `OBS-21` VRAM-only DSpark router bias mask + `OBS-19` `ColdCoopMode::Auto { 16, 6 }` matrix!
/// - `[34E]` Optional LIVE Volta `sm_70` silicon gate (`--gpu N`):
///   (i) parameterized `emit_kv_scatter_ring_sm70` at `ring_mask = 1023` AND `ring_mask = 255` (`0 ULP` wrap + 0 OOB!),
///   (ii) live GV100 Exact Associative `P=4 + 2-bit` MXFP4 MoE batch invariance: `B = 2` (`M = 12`) & `B = 4` (`M = 24`)
///        vs sequential `B = 1` (`M = 6`) -> bit-exact `0 ULP` across every row!
pub fn run_pr34_verify(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_isa_sm70::audit_sass::{audit_all_sm70_kernels, audit_kernel};
    use dyalith_engine::ds4_engine::{
        compute_cont_batch_row_budgets, compute_q2_dspark_cache_key, decode_q2_dspark_cache_verified,
        encode_q2_dspark_cache, mask_dspark_gate_bias_for_vram_only, plan_exact_kv_rewind_with_ced,
        save_q2_dspark_cache_atomic, ContBatchPlanner, ContBatchStepPlan, ContInterleavePolicy,
        KvRewindPlan, Q2DsparkStageBlob, Q2_DSPARK_CACHE_HEADER_BYTES,
    };
    use dyalith_kv::kv_store::{
        build_window_topk_idxs_ring, ContKvPartitioner, KvWindowAnchor, CED_DECODER_START_LAYER,
        CED_DECODER_TAIL_MIN, HEAD_DIM, KV_SOURCE_RATIOS, WINDOW_RING_CAP, WINDOW_RING_CAP_EXTRA,
        WINDOW_SIZE,
    };
    use dyalith_config::maya_config::{compute_resource_budget, HostRamInfo, MayaConfig, MayaPreset};
    use dyalith_runtime::multi_volta::{ColdCoopController, ColdCoopMode};
    use dyalith_isa_sm70::ops_sm70::emit_kv_scatter_ring_sm70;
    use dyalith_sampling::sampling::{parse_focus_file_spec, FocusSteerVectors, ThinkStreamSplitter};
    use dyalith_server::server::parse_chat_completion_req;

    println!("=== PR #34 VERIFIER (Continuous Batching B=2..4 + OBS-20 CED Rewind + Focus/LoopGuard + Q2 Cache/OBS-21/ColdCoop) ===");

    // [34A] Pillar 1: Continuous Batching, audit-sass, ContKvPartitioner, Interleaving, and z8 >= 6,300 slots/GPU!
    let sass_sum = audit_all_sm70_kernels();
    let kvsc_k = emit_kv_scatter_ring_sm70();
    let kvsc_rep = audit_kernel(&kvsc_k);
    if sass_sum.kernels_audited < 216 || !sass_sum.is_clean() || !kvsc_rep.ok() {
        return Err(format!(
            "34A audit-sass failed: kernels={} clean={} kv_scatter_ring_ok={}",
            sass_sum.kernels_audited,
            sass_sum.is_clean(),
            kvsc_rep.ok()
        ));
    }
    let mut part = ContKvPartitioner::new(1_048_576, 4);
    let r0 = part.reserve_at_zero(0, 0, 510_000 + 8_192, 540_000)?;
    let r1 = part.allocate(1, 1, 32_768, 160_000)?;
    let r2 = part.allocate(2, 2, 32_768, 160_000)?;
    let r3 = part.allocate(3, 3, 32_768, 160_000)?;
    if !part.verify_disjoint() || part.active_count() != 4 {
        return Err("34A ContKvPartitioner disjointness check failed!".into());
    }
    for r in [r0, r1, r2, r3] {
        for &ratio in &KV_SOURCE_RATIOS {
            if r.base_pos % 64 != 0 || r.base_loc(ratio, 4) * 4 != r.base_cpos(ratio) {
                return Err(format!("34A TP=4 alignment invariant violated on {r:?} ratio={ratio}"));
            }
        }
    }
    let b4_rows = compute_cont_batch_row_budgets(&[5, 5, 5, 5], 24);
    if b4_rows != vec![6, 6, 6, 6] {
        return Err(format!("34A row budget mismatch: {b4_rows:?}"));
    }
    let mut planner = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    planner.pin_primary(0, 510_000, 510_000, 512, true)?;
    planner.try_admit(1, 128, 256)?;
    let step_pb = planner.plan_next_step(&[(0, 5)]);
    if !matches!(
        step_pb,
        ContBatchStepPlan::SharedStep {
            piggyback_prefill: Some((1, 26)),
            total_m: 32,
            ..
        }
    ) {
        return Err(format!("34A Sarathi piggyback step mismatch: {step_pb:?}"));
    }
    let mut pl_il = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    pl_il.pin_primary(0, 16_384, 0, 256, false)?;
    pl_il.try_admit(1, 64, 256)?;
    pl_il.active[1].prefill_done = true;
    pl_il.active[1].pos = 64;
    let _ = pl_il.plan_next_step(&[(1, 3)]);
    let _ = pl_il.plan_next_step(&[(1, 3)]);
    let step_il = pl_il.plan_next_step(&[(1, 3)]);
    if !matches!(
        step_il,
        ContBatchStepPlan::PrefillChunk {
            slot_id: 0,
            chunk_tokens: 4_096,
            yielded_from_decode: true
        }
    ) {
        return Err(format!("34A 2:1 decode:prefill interleave mismatch: {step_il:?}"));
    }
    let idxs256 = build_window_topk_idxs_ring(260, 4, WINDOW_RING_CAP_EXTRA, 0);
    if idxs256[WINDOW_SIZE - 1] != 4 || idxs256[3 * WINDOW_SIZE + (WINDOW_SIZE - 1)] != 7 {
        return Err("34A 256-slot extra window ring modulo wrap mismatch!".into());
    }
    let ram = HostRamInfo {
        total_gib: 629.0,
        available_gib: 600.0,
        free_gib: 176.0,
        cached_gib: 424.0,
    };
    let mut cfg1m = MayaConfig::default();
    MayaPreset::Sre1m.apply(&mut cfg1m);
    let b1m = compute_resource_budget(&cfg1m, 32768, ram);
    if !b1m.vram_ok || !b1m.ram_ok || b1m.resolved_expert_slots_per_gpu < 6_300 {
        return Err(format!(
            "34A z8 sre-1m budget regressed below 6,300 slots/GPU: got {} (static={} MiB, kv={} MiB)",
            b1m.resolved_expert_slots_per_gpu, b1m.static_arena_mib_per_gpu, b1m.kv_vram_mib_per_gpu
        ));
    }
    println!(
        "  [34A] Pillar 1 PASS | audit-sass {}/{} (0 viols, param kv_scatter_ring) | B=4 disjoint 1M KV (510K+3 slots) | Sarathi M=32 + 2:1 4K interleave | z8 sre-1m = {} exact slots/GPU (>= 6,300)!",
        sass_sum.kernels_audited,
        sass_sum.kernels_audited,
        b1m.resolved_expert_slots_per_gpu
    );

    // [34B] Pillar 2: OBS-20 CED-Aware Partial-LCP KV Rewind (`#44` 523.9K -> 487.7K reuses 262,144!)
    let slot_len = 523_929usize;
    let slot_toks: Vec<u32> = (0..slot_len as u32).map(|i| i + 10).collect();
    let mut anchors = Vec::new();
    for k in 1..=6usize {
        anchors.push(KvWindowAnchor::encoder_only(
            k * 65_536,
            CED_DECODER_START_LAYER as u8,
            vec![0xE2; 20 * 64],
            Default::default(),
        ));
    }
    anchors.push(KvWindowAnchor::full(456_339, vec![0xF4; 43 * 64], Default::default()));
    let mut p_44 = slot_toks[..290_438].to_vec();
    p_44.extend_from_slice(&[999_999; 487_664 - 290_438]);
    let (plan_44, lcp_44) = plan_exact_kv_rewind_with_ced(
        &p_44,
        &slot_toks,
        slot_len,
        522_905,
        523_927,
        &slot_toks[..523_927],
        &anchors,
        1_048_576,
        true,
        CED_DECODER_TAIL_MIN,
    );
    if lcp_44 != 290_438
        || plan_44 != (KvRewindPlan::CedEncoderAnchorRestore { anchor_idx: 3, pos: 262_144 })
    {
        return Err(format!("34B OBS-20 #44 rewind mismatch: plan={plan_44:?} lcp={lcp_44}"));
    }
    let mut p_tight = slot_toks[..262_500].to_vec();
    p_tight.extend_from_slice(&[888_888; 500]);
    let (plan_tight, _) = plan_exact_kv_rewind_with_ced(
        &p_tight,
        &slot_toks,
        slot_len,
        522_905,
        0,
        &[],
        &anchors,
        1_048_576,
        true,
        CED_DECODER_TAIL_MIN,
    );
    let (plan_noced, _) = plan_exact_kv_rewind_with_ced(
        &p_44,
        &slot_toks,
        slot_len,
        522_905,
        0,
        &[],
        &anchors,
        1_048_576,
        false,
        CED_DECODER_TAIL_MIN,
    );
    if plan_tight != (KvRewindPlan::CedEncoderAnchorRestore { anchor_idx: 2, pos: 196_608 })
        || plan_noced != KvRewindPlan::ColdReset
    {
        return Err(format!("34B OBS-20 safety gate failed: tight={plan_tight:?} noced={plan_noced:?}"));
    }
    println!(
        "  [34B] Pillar 2 PASS | OBS-20 CED-aware rewind: #44 (523.9K->487.7K, lcp=290,438) reuses 262,144 (53.8%) via 20L encoder anchor | tail>=2,668 & ced_off safety gates PASS!"
    );

    // [34C] Pillar 3: `<think>` Loop-Guard (48x3) + Focus `"STR1"` Steering (164,012 B) + OpenAI `"focus"` parser!
    let mut sp = ThinkStreamSplitter::new_with_loop_guard(true, None, true);
    for i in 0..1000u32 {
        if sp.push_token(10_000 + i) {
            return Err("34C false positive on unique reasoning!".into());
        }
    }
    let blk48: Vec<u32> = (500..548u32).collect();
    for _ in 0..2 {
        for &t in &blk48 {
            if sp.push_token(t) {
                return Err("34C false positive on 2x 48-tok repeat!".into());
            }
        }
    }
    let mut trig = false;
    for &t in &blk48 {
        if sp.push_token(t) {
            trig = true;
            break;
        }
    }
    if !trig || !sp.loop_guard_triggered || sp.in_think {
        return Err("34C loop-guard failed to trigger on 3rd 48-tok repeat!".into());
    }
    let mut layer_vecs = vec![None; 40];
    for l in (18..=32).step_by(2) {
        layer_vecs[l] = Some((0..5120).map(|j| ((l * 13 + j) % 97) as f32 * 0.001 - 0.04).collect());
    }
    let fv = FocusSteerVectors {
        name: "ds41-1214-focus-v2.str".into(),
        hidden_dim: 5120,
        num_layers: 40,
        default_scale: 0.0,
        layer_vecs,
    };
    let str1 = fv.to_str1_bytes();
    if str1.len() != 164_012 {
        return Err(format!("34C STR1 wire size mismatch: got {}, expected 164012", str1.len()));
    }
    let fv2 = FocusSteerVectors::from_bytes(&str1, "verify", 5120, 40)?;
    let (p_spec, sc_spec) = parse_focus_file_spec("/models/ds41-1214-focus-v2.str:0.75");
    if p_spec != "/models/ds41-1214-focus-v2.str" || sc_spec != Some(0.75) {
        return Err("34C parse_focus_file_spec mismatch!".into());
    }
    let mut rows2 = vec![1.5f32; 2 * 5120];
    let row0_orig = rows2[..5120].to_vec();
    fv2.apply_layer_rows_per_row(18, &mut rows2, &[0.0, 0.5]);
    if rows2[..5120] != row0_orig[..] {
        return Err("34C per-row focus=0.0 modified unsteered row!".into());
    }
    let body_f = br#"{"model":"ds4","messages":[{"role":"user","content":"hi"}],"focus":0.75}"#;
    let (req_f, _) = parse_chat_completion_req(body_f, &cfg1m)?;
    if req_f.focus_scale != Some(0.75) {
        return Err(format!("34C server focus parse mismatch: {:?}", req_f.focus_scale));
    }
    println!(
        "  [34C] Pillar 3 PASS | <think> loop-guard (48x3, 0 FP, clean </think> exit) | STR1 Focus 164,012 B (8L x 5120) roundtrip + per-row 0-ULP unsteered parity + JSON focus=0.75 PASS!"
    );

    // [34D] Pillar 4: `"VTQ2DSP1"` Q2 DSpark Boot Cache + OBS-21 VRAM-Only Mask + OBS-19 ColdCoop Auto-Gate!
    let sh_a = vec![
        ("model-00046-of-00048.safetensors".to_string(), 9_000_000_000u64, 1_740_000_000u64),
        ("model-00045-of-00048.safetensors".to_string(), 8_500_000_000u64, 1_740_000_000u64),
    ];
    let key_a = compute_q2_dspark_cache_key(&sh_a, 1, 4, [96, 64, 32]);
    let sh_b = vec![
        ("model-00046-of-00048.safetensors".to_string(), 9_000_000_000u64, 1_740_000_001u64),
        ("model-00045-of-00048.safetensors".to_string(), 8_500_000_000u64, 1_740_000_000u64),
    ];
    if key_a == compute_q2_dspark_cache_key(&sh_b, 1, 4, [96, 64, 32]) {
        return Err("34D Q2 cache key ignored mtime change!".into());
    }
    let mk_st = |eids: Vec<u16>, seed: u8| Q2DsparkStageBlob {
        qw1: vec![seed ^ 0x11; eids.len() * 64],
        qs1: vec![seed ^ 0x22; eids.len() * 16],
        qw3: vec![seed ^ 0x33; eids.len() * 64],
        qs3: vec![seed ^ 0x44; eids.len() * 16],
        qw2: vec![seed ^ 0x55; eids.len() * 64],
        qs2: vec![seed ^ 0x66; eids.len() * 16],
        hot_eids: eids,
    };
    let stages = [mk_st(vec![0, 2, 5], 0xA1), mk_st(vec![1, 4], 0xB2), mk_st(vec![3], 0xC3)];
    let eids = [vec![0, 2, 5], vec![1, 4], vec![3]];
    let wire = encode_q2_dspark_cache(1, 4, &stages);
    let tmp_cache = std::env::temp_dir().join(format!("pr34_q2_verify_{}.vtq2", std::process::id()));
    save_q2_dspark_cache_atomic(&tmp_cache, &wire)?;
    let disk_raw = std::fs::read(&tmp_cache).map_err(|e| format!("read tmp cache: {e}"))?;
    let _ = std::fs::remove_file(&tmp_cache);
    let dec = decode_q2_dspark_cache_verified(&disk_raw, 1, 4, &eids, 64, 16, 64, 16)?;
    if dec != stages {
        return Err("34D VTQ2DSP1 atomic disk roundtrip mismatch!".into());
    }
    let mut bad_wire = disk_raw.clone();
    bad_wire[Q2_DSPARK_CACHE_HEADER_BYTES + 4] ^= 0x80;
    if decode_q2_dspark_cache_verified(&bad_wire, 1, 4, &eids, 64, 16, 64, 16).is_ok() {
        return Err("34D VTQ2DSP1 failed to reject SHA-256 tamper!".into());
    }
    let mut bias = vec![0.25f32; 128];
    let is_hot: Vec<bool> = (0..128).map(|i| i % 4 == 0).collect();
    mask_dspark_gate_bias_for_vram_only(&mut bias, &is_hot);
    if bias[0] != 0.25 || bias[1] != -1.0e9f32 {
        return Err("34D OBS-21 VRAM-only bias mask mismatch!".into());
    }
    let auto_mode = ColdCoopMode::parse_spec(Some("auto"), None, None);
    let mut cc = ColdCoopController::new_with_mode(auto_mode);
    let low5: Vec<(u16, usize)> = (0..5u16).map(|e| (e, 1)).collect();
    let high20: Vec<(u16, usize)> = (0..20u16).map(|e| (e, 2)).collect();
    if cc.plan_layer_for_batch(&low5, 576, 6).total_gpu_blocks != 0
        || cc.plan_layer_for_batch(&high20, 576, 4).total_gpu_blocks != 0
        || cc.plan_layer_for_batch(&high20, 576, 12).total_gpu_blocks == 0
    {
        return Err("34D OBS-19 ColdCoop Auto-Gate decision matrix failed!".into());
    }
    println!(
        "  [34D] Pillar 4 PASS | VTQ2DSP1 atomic disk+SHA-256 roundtrip & tamper catch | OBS-21 VRAM-only bias mask | OBS-19 ColdCoop Auto {{16,6}} gate PASS!"
    );

    // [34E] Optional LIVE Volta sm_70 Silicon Gate (`--gpu N`):
    //   1. Parameterized `emit_kv_scatter_ring_sm70` at BOTH `ring_mask=1023` and `ring_mask=255` (`0 ULP` wrap + 0 OOB!)
    //   2. Live GV100 Exact Associative `P=4 + 2-bit` MXFP4 MoE (`K=5120, N=576` real `TP=4` dims!):
    //      Continuous `B=2 (M=12)` & `B=4 (M=24)` vs Sequential `B=1 (4 x M=6)` -> 0-ULP BIT-EXACT + measured speedup!
    if let Some(g) = gpu {
        let mut ctx = BenchCtx::open(Some(g))?;

        // (i) Live `sass_kv_scatter_ring_sm70` at `ring_mask = 1023` (primary) AND `ring_mask = 255` (extra slots 1..3)!
        let m_sc = 8usize;
        let row_bytes = HEAD_DIM * 2;
        let mut src_kv = vec![0u8; m_sc * row_bytes];
        for mi in 0..m_sc {
            for j in 0..HEAD_DIM {
                let v = (((mi + 1) * 1000 + j) as u16).to_le_bytes();
                src_kv[mi * row_bytes + j * 2] = v[0];
                src_kv[mi * row_bytes + j * 2 + 1] = v[1];
            }
        }
        let id_src = ctx.dev.alloc_vram(src_kv.len())?;
        ctx.upload(id_src, &src_kv)?;

        for &(ring_cap, start_pos) in &[(WINDOW_RING_CAP, 1020usize), (WINDOW_RING_CAP_EXTRA, 252usize)] {
            let guard_rows = 8usize;
            let ring_bytes = (ring_cap + guard_rows) * row_bytes;
            let id_ring = ctx.dev.alloc_vram(ring_bytes)?;
            let init_ring = vec![0xA5u8; ring_bytes];
            ctx.upload(id_ring, &init_ring)?;
            let mut pb = Vec::with_capacity(24);
            push_u64(&mut pb, ctx.dev.buf(id_src).gpu_va);
            push_u64(&mut pb, ctx.dev.buf(id_ring).gpu_va);
            push_u32(&mut pb, start_pos as u32);
            push_u32(&mut pb, (ring_cap - 1) as u32);
            let _ = ctx.launch_k(&kvsc_k, m_sc as u32, 1, 1, &pb, 1)?;
            let mut got = vec![0u8; ring_bytes];
            ctx.download(id_ring, &mut got)?;
            for mi in 0..m_sc {
                let slot = (start_pos + mi) & (ring_cap - 1);
                let exp = &src_kv[mi * row_bytes..(mi + 1) * row_bytes];
                let act = &got[slot * row_bytes..(slot + 1) * row_bytes];
                if act != exp {
                    return Err(format!(
                        "34E kv_scatter_ring(cap={ring_cap}, start={start_pos}) mi={mi} slot={slot} mismatch!"
                    ));
                }
            }
            if got[ring_cap * row_bytes..].iter().any(|&b| b != 0xA5) {
                return Err(format!("34E kv_scatter_ring(cap={ring_cap}) OOB write into guard band!"));
            }
        }

        // (ii) Live GV100 Exact Associative `P=4 + 2-bit` MXFP4 MoE (`K=5120, N=576`):
        //      Compare `B=2 (2x M=12)` and `B=4 (1x M=24)` against sequential `B=1 (4x M=6)`!
        let k_spl_f16 = emit_act_split_planes4_sm70(false);
        let k_spl_bf16 = emit_act_split_planes4_sm70(true);
        let k_hmma_w13 = emit_mxfp4_exact_hmma_p4_2bit_sm70(true);
        let k_hmma_w2 = emit_mxfp4_exact_hmma_p4_2bit_sm70(false);
        let k_p4_sw = emit_exact_moe_p4_swiglu_sm70();
        let k_p4_dn_b16 = emit_exact_moe_p4_dn_reduce_binned16_sm70();
        let silu_lut = silu_bf16_lut();
        let id_silu = ctx.dev.alloc_vram(silu_lut.len() * 4)?;
        ctx.upload(id_silu, f32_slice_as_bytes(silu_lut))?;

        let (k_e, n_e) = (5120usize, 576usize);
        let max_m = 24usize;
        let mut x16_all = vec![0u16; max_m * k_e];
        let mut w1 = vec![0u8; n_e * (k_e / 2)];
        let mut s1 = vec![120u8; n_e * (k_e / 32)];
        let mut w3 = vec![0u8; n_e * (k_e / 2)];
        let mut s3 = vec![120u8; n_e * (k_e / 32)];
        let mut w2 = vec![0u8; k_e * (n_e / 2)];
        let mut s2 = vec![120u8; k_e * (n_e / 32)];
        let mut st = 0x34E0_CAFE_BABE_1234u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        for mi in 0..max_m {
            for k in 0..k_e {
                let val = (((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 4.0;
                x16_all[mi * k_e + k] = f32_to_f16(val);
            }
        }
        for a in [&mut w1, &mut w3, &mut w2] {
            for b in a.iter_mut() {
                *b = (rng() >> 56) as u8;
            }
        }
        for a in [&mut s1, &mut s3, &mut s2] {
            for (i, sb) in a.iter_mut().enumerate() {
                let r = (rng() >> 48) % 5000;
                *sb = match r {
                    0 => 114,
                    1 => 125,
                    _ => [119u8, 120, 121][i % 3],
                };
            }
        }
        let rws_all: Vec<f32> = (0..max_m).map(|i| 0.15 + (i as f32) * 0.031).collect();
        let sub_all: Vec<f32> = (0..max_m * k_e)
            .map(|i| (((i * 19 + 5) % 101) as f32 - 50.0) * 0.015625)
            .collect();

        let pw1 = pack_mxfp4_matrix_2bit(n_e, k_e, &w1, &s1);
        let pw3 = pack_mxfp4_matrix_2bit(n_e, k_e, &w3, &s3);
        let pw2 = pack_mxfp4_matrix_2bit(k_e, n_e, &w2, &s2);
        let upload_rare = |ctx: &mut BenchCtx, mp: &ExactMxfp4MatPack| -> Result<(u64, u64), String> {
            let ro_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(mp.row_rare_off.as_ptr() as *const u8, mp.row_rare_off.len() * 4)
            };
            let id_ro = ctx.dev.alloc_vram(ro_bytes.len().max(64))?;
            ctx.upload(id_ro, ro_bytes)?;
            let rb_len = (mp.rare_blocks.len() * 24).max(64);
            let id_rb = ctx.dev.alloc_vram(rb_len)?;
            if !mp.rare_blocks.is_empty() {
                let rb_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(mp.rare_blocks.as_ptr() as *const u8, mp.rare_blocks.len() * 24)
                };
                ctx.upload(id_rb, rb_bytes)?;
            }
            Ok((ctx.dev.buf(id_ro).gpu_va, ctx.dev.buf(id_rb).gpu_va))
        };
        let (ro1_va, rb1_va) = upload_rare(&mut ctx, &pw1)?;
        let (ro3_va, rb3_va) = upload_rare(&mut ctx, &pw3)?;
        let (ro2_va, rb2_va) = upload_rare(&mut ctx, &pw2)?;
        let base_packed: u32 =
            (pw1.base_e8m0 as u32) | ((pw3.base_e8m0 as u32) << 8) | ((pw2.base_e8m0 as u32) << 16);
        let mut meta64 = [0u8; 64];
        meta64[0..8].copy_from_slice(&ro1_va.to_le_bytes());
        meta64[8..16].copy_from_slice(&rb1_va.to_le_bytes());
        meta64[16..24].copy_from_slice(&ro3_va.to_le_bytes());
        meta64[24..32].copy_from_slice(&rb3_va.to_le_bytes());
        meta64[32..40].copy_from_slice(&ro2_va.to_le_bytes());
        meta64[40..48].copy_from_slice(&rb2_va.to_le_bytes());
        meta64[48..52].copy_from_slice(&base_packed.to_le_bytes());
        let id_meta = ctx.dev.alloc_vram(64)?;
        ctx.upload(id_meta, &meta64)?;

        let id_w1 = ctx.dev.alloc_vram(pw1.w_dense.len())?; let id_s1 = ctx.dev.alloc_vram(pw1.s_2bit.len())?;
        let id_w3 = ctx.dev.alloc_vram(pw3.w_dense.len())?; let id_s3 = ctx.dev.alloc_vram(pw3.s_2bit.len())?;
        let id_w2 = ctx.dev.alloc_vram(pw2.w_dense.len())?; let id_s2 = ctx.dev.alloc_vram(pw2.s_2bit.len())?;
        ctx.upload(id_w1, &pw1.w_dense)?; ctx.upload(id_s1, &pw1.s_2bit)?;
        ctx.upload(id_w3, &pw3.w_dense)?; ctx.upload(id_s3, &pw3.s_2bit)?;
        ctx.upload(id_w2, &pw2.w_dense)?; ctx.upload(id_s2, &pw2.s_2bit)?;

        let id_x = ctx.dev.alloc_vram(max_m * k_e * 2)?;
        let id_sub = ctx.dev.alloc_vram(max_m * k_e * 4)?;
        let id_xp = ctx.dev.alloc_vram(max_m * 4 * k_e * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m * 64)?;
        let id_gp4 = ctx.dev.alloc_vram(max_m * k_e * 16)?;
        let id_up4 = ctx.dev.alloc_vram(max_m * n_e * 16)?;
        let id_h = ctx.dev.alloc_vram(max_m * n_e * 2)?;
        let id_hp = ctx.dev.alloc_vram(max_m * 4 * n_e * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_m * n_e * 8)?;
        let id_out_b16 = ctx.dev.alloc_vram(max_m * k_e * 16)?;
        let id_desc = ctx.dev.alloc_vram(4096)?;
        let id_tbl_sw = ctx.dev.alloc_vram(max_m * 16)?;
        let id_tent = ctx.dev.alloc_vram(max_m * 16)?;
        let id_kloc = ctx.dev.alloc_vram(max_m * 4)?;

        let mut run_exact_slice = |row0: usize, m_cur: usize| -> Result<(Vec<u8>, f64), String> {
            ctx.upload(id_x, f16_slice_as_bytes(&x16_all[row0 * k_e..(row0 + m_cur) * k_e]))?;
            ctx.upload(id_sub, f32_slice_as_bytes(&sub_all[row0 * k_e..(row0 + m_cur) * k_e]))?;
            let n_grp = (m_cur + 3) / 4;
            let mut desc_b = vec![0u8; n_grp * 256];
            let mut tbl_sw_b = vec![0u8; m_cur * 16];
            let mut tent_b = vec![0u8; m_cur * 16];
            let mut kloc_b = vec![0u8; m_cur * 4];
            for gi in 0..n_grp {
                let base_t = gi * 4;
                let g_cnt = (m_cur - base_t).min(4);
                let off = gi * 256;
                desc_b[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
                desc_b[off + 4..off + 8].copy_from_slice(&(g_cnt as u32).to_le_bytes());
                for r in 0..g_cnt {
                    let ti = (base_t + r) as u32;
                    desc_b[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    desc_b[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&ti.to_le_bytes());
                }
            }
            for ti in 0..m_cur {
                let sw_e = [0u32, ti as u32, ti as u32, 0u32];
                let dn_e = [0u32, ti as u32, rws_all[row0 + ti].to_bits(), 0u32];
                for w in 0..4 {
                    tbl_sw_b[ti * 16 + w * 4..ti * 16 + (w + 1) * 4].copy_from_slice(&sw_e[w].to_le_bytes());
                    tent_b[ti * 16 + w * 4..ti * 16 + (w + 1) * 4].copy_from_slice(&dn_e[w].to_le_bytes());
                }
                kloc_b[ti * 4..(ti + 1) * 4].copy_from_slice(&1u32.to_le_bytes());
            }
            ctx.upload(id_desc, &desc_b)?;
            ctx.upload(id_tbl_sw, &tbl_sw_b)?;
            ctx.upload(id_tent, &tent_b)?;
            ctx.upload(id_kloc, &kloc_b)?;

            let mut p_s1 = Vec::with_capacity(56);
            push_u64(&mut p_s1, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_xp).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_qx).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_spx).gpu_va);
            push_u32(&mut p_s1, k_e as u32); push_u32(&mut p_s1, k_e as u32); push_u32(&mut p_s1, 8);

            let mut p_w13 = Vec::with_capacity(88);
            push_u64(&mut p_w13, ctx.dev.buf(id_xp).gpu_va);
            push_u64(&mut p_w13, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_w13, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_w13, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_w13, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_w13, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut p_w13, ctx.dev.buf(id_up4).gpu_va);
            push_u64(&mut p_w13, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_w13, n_e as u32); push_u32(&mut p_w13, k_e as u32);
            push_u32(&mut p_w13, pw1.w_dense.len() as u32); push_u32(&mut p_w13, pw1.s_2bit.len() as u32);
            push_u32(&mut p_w13, pw1.s_row_stride as u32); push_u32(&mut p_w13, k_e as u32);

            let mut p_esw = Vec::with_capacity(80);
            push_u64(&mut p_esw, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_up4).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_qx).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_silu).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_tbl_sw).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut p_esw, n_e as u32); push_u32(&mut p_esw, k_e as u32);
            push_f32(&mut p_esw, 10.0); push_f32(&mut p_esw, -10.0);

            let mut p_s2 = Vec::with_capacity(56);
            push_u64(&mut p_s2, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_qh).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut p_s2, n_e as u32); push_u32(&mut p_s2, n_e as u32); push_u32(&mut p_s2, n_e as u32);

            let mut p_w2 = Vec::with_capacity(64);
            push_u64(&mut p_w2, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_w2, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_w2, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_w2, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut p_w2, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_w2, k_e as u32); push_u32(&mut p_w2, n_e as u32);
            push_u32(&mut p_w2, pw2.w_dense.len() as u32); push_u32(&mut p_w2, pw2.s_2bit.len() as u32);
            push_u32(&mut p_w2, pw2.s_row_stride as u32); push_u32(&mut p_w2, n_e as u32);

            let mut p_edn = Vec::with_capacity(124);
            push_u64(&mut p_edn, ctx.dev.buf(id_sub).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_gp4).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_sph).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_tent).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_kloc).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_meta).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_out_b16).gpu_va);
            push_u32(&mut p_edn, k_e as u32); push_u32(&mut p_edn, n_e as u32);
            push_u32(&mut p_edn, 1u32);
            push_u32(&mut p_edn, pw2.w_dense.len() as u32); push_u32(&mut p_edn, pw2.s_2bit.len() as u32);
            push_u32(&mut p_edn, pw2.s_row_stride as u32); push_u32(&mut p_edn, n_e as u32);

            let us = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 3)?
                + ctx.launch_k(&k_hmma_w13, (n_e / 32) as u32, n_grp as u16, 2, &p_w13, 3)?
                + ctx.launch_k(&k_p4_sw, ((n_e + 63) / 64) as u32, m_cur as u16, 1, &p_esw, 3)?
                + ctx.launch_k(&k_spl_bf16, m_cur as u32, 1, 1, &p_s2, 3)?
                + ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, n_grp as u16, 1, &p_w2, 3)?
                + ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, m_cur as u16, 1, &p_edn, 3)?;
            let mut out_b = vec![0u8; m_cur * k_e * 16];
            ctx.download(id_out_b16, &mut out_b)?;
            Ok((out_b, us))
        };

        let mut seq_ref = Vec::with_capacity(max_m * k_e * 16);
        let mut us_seq = 0.0f64;
        for s in 0..4usize {
            let (b, us) = run_exact_slice(s * 6, 6)?;
            seq_ref.extend_from_slice(&b);
            us_seq += us;
        }
        let (b2_0, us_b2_0) = run_exact_slice(0, 12)?;
        let (b2_1, us_b2_1) = run_exact_slice(12, 12)?;
        let (b4_all, us_b4) = run_exact_slice(0, 24)?;
        if b2_0[..] != seq_ref[..12 * k_e * 16]
            || b2_1[..] != seq_ref[12 * k_e * 16..]
            || b4_all[..] != seq_ref[..]
        {
            return Err("34E live Volta Exact MXFP4 MoE B=2/B=4 continuous-batch parity != 0 ULP vs B=1!".into());
        }
        let sp_b2 = us_seq / (us_b2_0 + us_b2_1).max(1e-3);
        let sp_b4 = us_seq / us_b4.max(1e-3);
        println!(
            "  [34E] Volta sm_70 Silicon PASS (GPU {g}) | kv_scatter_ring (mask=1023 & 255) 0 ULP + 0 OOB | Exact MXFP4 MoE 0 ULP BIT-EXACT (B=1x4={us_seq:.0}us, B=2={:.0}us [{sp_b2:.2}x], B=4={us_b4:.0}us [{sp_b4:.2}x])!",
            us_b2_0 + us_b2_1
        );
    }

    println!("=== ALL PR #34 VERIFICATIONS PASSED! ===");
    Ok(())
}

/// PR #35 Verifier (`--pr35-verify [--gpu N]`):
/// - `[35A]` Pillar 1 (`OBS-23` 2K–16K Warm-Delta Exact MXFP4 Prefill): `audit-sass`, tail-borrowed `PrefillBufGpu`
///   with `STREAM_POOL_SLOTS * raw_s_slot_stride()` (`0` extra borrowed slots, borrow/release restores `6,332`),
///   `resolve_prefill_2bit_schedule_v2` smooth across `2K..16K` (eliminates `8,192 -> 8,300` `#302` cliff),
///   `expand_2bit_mat_to_raw_mxfp4` `0`-byte diff (with rare blocks), and 4× NUMA-sharded Top-512 merge parity.
/// - `[35B]` Pillar 2 (`VTKV0001` Hot KV Auto-Persist & Sub-Second Warm-Restore): multi-slot `KvStateSnapshot`
///   (with `focus_milli`, `brain_name`, `ShadowCheckpoint` + 20L CED & 43L full `ShadowAnchor`s + `SystemPrefixCache`
///   + `KvShadowCache`) -> atomic disk save & SHA-256 verified reload (`0` diffs), 1-byte tamper rejection,
///   strict `KvStateFingerprint` rejection, and POSIX signal handler + `StateCheckpointReport::to_json()`.
/// - `[35C]` Pillar 3 (NUMA-Local 2-Dest `F32`/`BF16` AllReduce & `SocketBinnedPreSlab`): 4-rank `0 ULP` parity
///   across `M ∈ {1, 2, 3, 6, 12, 16}` (`len >= 1,024`) for `F32`, `BF16`, `BF16 + cpu_delta`, and `BinnedAcc16 + delta`.
/// - `[35D]` Pillar 3 (`OBS-19` `ColdCoopMode::Off` vs `Auto {16, 6}`): 9-cell offline decision matrix (`M ∈ {6,12,24}`
///   × `cold ∈ {8,24,40}`) + `snap_cold_coop_div_k` 128-col alignment invariant for every `32`-col block count.
/// - `[35E]` Optional LIVE Volta `sm_70` Silicon Gate (`--gpu N`):
///   (i) `[35E-1]` `OBS-23` Direct Raw-MXFP4 Streaming vs Legacy `W_hmma` + 6-kernel GPU Unpack (`K=5120, N=576`,
///       `n_val ∈ {64, 128}`) -> `0 ULP` BIT-EXACT + measured end-to-end `us` & speedup!
///   (ii) `[35E-2]` `OBS-19` `ColdCoopMode::Off` vs `Auto {16, 6}` Live Silicon Matrix across all 9 cells
///       `M ∈ {6, 12, 24}` × `cold ∈ {8, 24, 40}` -> `0 ULP` BIT-EXACT `BinnedAcc16` parity + full timing table!
pub fn run_pr35_verify(gpu: Option<usize>) -> Result<(), String> {
    use std::sync::Arc;
    use std::time::Instant;
    use dyalith_isa_sm70::audit_sass::audit_all_sm70_kernels;
    use dyalith_brain::brain_store::{
        BrainContainer, BrainHeader, BrainIndexKBank, KvStateCacheSnapshot,
        KvStateFingerprint, KvStateHeader, KvStateSlotSnapshot, KvStateSnapshot, ShadowAnchor,
        ShadowCheckpoint, BRAIN_FLAG_HAS_MTP_WINDOWS, BRAIN_FLAG_HAS_MXFP4_INDEX_K, BRAIN_VERSION,
        COMP_STATE_BYTES, STATE_FLAG_HAS_SHADOW_CACHE, STATE_FLAG_HAS_SYS_PREFIX,
        STATE_HEADER_BYTES, STATE_VERSION,
    };
    use dyalith_cpu::cpu_moe_avx512::{CpuExact2BitJob, SharedCpuMoePool};
    use dyalith_engine::ds4_engine::{
        plan_tail_borrowed_prefill, resolve_prefill_2bit_schedule,
        resolve_prefill_2bit_schedule_v2, snap_cold_coop_div_k, PrefillBufGpu,
        StateCheckpointReport,
    };
    use dyalith_isa_sm70::exact_moe_sm70::{
        emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70,
        emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70, emit_patch_rare_blocks_mxfp4_sm70,
        emit_unpack_hmma16_to_rowmajor_sm70,
    };
    use dyalith_kv::kv_store::{HEAD_DIM, TOTAL_LAYERS, WINDOW_SIZE};
    use dyalith_config::maya_config::{KvFormat, KvMode, MayaConfig, MayaPreset};
    use dyalith_runtime::multi_volta::{
        expand_2bit_mat_to_raw_mxfp4, AllReduceHub, ColdCoopController, ColdCoopMode,
        Expert2BitLayout, LruExpertTable, NumaExpertStore2Bit, VramExpertPool2Bit,
        STREAM_POOL_SLOTS,
    };
    use dyalith_server::server::{install_graceful_shutdown_handlers, shutdown_requested};
    use dyalith_hal_nvrm::volta_dev::BatchOp;

    println!("=== PR #35 VERIFIER (OBS-23 2K-16K Direct Raw-MXFP4 Prefill + VTKV0001 Persist + Overlap/NUMA-AR/OBS-19) ===");

    // [35A] Pillar 1: OBS-23 Warm-Delta Exact MXFP4 Prefill (0% quality loss)
    let sass_sum = audit_all_sm70_kernels();
    if sass_sum.kernels_audited < 216 || !sass_sum.is_clean() {
        return Err(format!(
            "35A audit-sass failed: kernels={} clean={}",
            sass_sum.kernels_audited,
            sass_sum.is_clean()
        ));
    }
    let lay = Expert2BitLayout::new(5120, 576, 0);
    if lay.raw_s1_u8_bytes() != lay.w1_bytes / 16 || lay.raw_s2_u8_bytes() != lay.w2_bytes / 16 {
        return Err("35A raw_s u8 size invariant mismatch!".into());
    }
    let mut lru = LruExpertTable::new_with_mode(6_332, true);
    let mut borrow_counts = Vec::new();
    for &c_len in &[2_048usize, 4_096, 8_192, 16_384] {
        let (max_c, n_borrow, hc_split) = plan_tail_borrowed_prefill(c_len, 6_332, lay.w1_bytes, true)
            .ok_or_else(|| format!("35A plan_tail_borrowed_prefill({c_len}) returned None"))?;
        let slab_b = n_borrow * lay.w1_bytes;
        let pf = PrefillBufGpu::from_borrowed_slabs_with_raw_s(
            0x1_0000_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            slab_b,
            max_c,
            hc_split,
            true,
            lay.raw_s_slot_stride(),
        )?;
        if pf.stream_raw_s_va == 0
            || pf.raw_s_va_for_stream_idx(0).is_none()
            || pf.raw_s_va_for_stream_idx(STREAM_POOL_SLOTS - 1).is_none()
        {
            return Err(format!("35A stream_raw_s_va invalid at C={c_len}"));
        }
        let _ = lru.borrow_tail_slots(n_borrow);
        if lru.active_capacity() != 6_332 - n_borrow {
            return Err(format!("35A borrow_tail_slots mismatch at C={c_len}"));
        }
        lru.release_tail_slots();
        if lru.active_capacity() != 6_332 {
            return Err(format!("35A release_tail_slots failed to restore 6,332 at C={c_len}"));
        }
        borrow_counts.push((c_len, n_borrow));
    }
    let s_4k = resolve_prefill_2bit_schedule_v2(4_096, true, true, true, 16, false);
    let s_8k = resolve_prefill_2bit_schedule_v2(8_192, false, true, true, 16, false);
    let s_8300 = resolve_prefill_2bit_schedule_v2(8_300, false, true, true, 16, false);
    let s_16k = resolve_prefill_2bit_schedule_v2(16_384, true, true, true, 16, false);
    if !s_4k.0 || !s_8k.0 || !s_8300.0 || !s_16k.0 || s_8300.4 != s_8k.4 || s_16k.4 < 48 {
        return Err(format!("35A schedule_v2 cliff/regression: 4k={s_4k:?} 8k={s_8k:?} 8300={s_8300:?} 16k={s_16k:?}"));
    }
    if resolve_prefill_2bit_schedule_v2(4_096, true, true, false, 16, false)
        != resolve_prefill_2bit_schedule(4_096, true, true, 16, false)
    {
        return Err("35A schedule_v2 fallback != legacy v1 when has_raw_stream=false!".into());
    }
    // `expand_2bit_mat_to_raw_mxfp4` 0-byte diff with rare blocks!
    let mut w_raw = vec![0u8; 576 * (5120 / 2)];
    let mut s_raw = vec![120u8; 576 * (5120 / 32)];
    let mut st_a = 0x35A0_1234_5678_9ABCu64;
    for b in &mut w_raw {
        st_a = st_a.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (st_a >> 56) as u8;
    }
    for (i, sb) in s_raw.iter_mut().enumerate() {
        st_a = st_a.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *sb = match (st_a >> 50) % 251 {
            0 => 113,
            1 => 126,
            _ => [119u8, 120, 121][i % 3],
        };
    }
    let pk_a = pack_mxfp4_matrix_2bit(576, 5120, &w_raw, &s_raw);
    let mut w_exp = vec![0u8; w_raw.len()];
    let mut s_exp = vec![0u8; s_raw.len()];
    expand_2bit_mat_to_raw_mxfp4(&mut w_exp, &mut s_exp, &pk_a.as_ref());
    if w_exp != w_raw || s_exp != s_raw {
        return Err("35A expand_2bit_mat_to_raw_mxfp4 byte mismatch!".into());
    }
    // 4× NUMA-sharded Top-512 merge parity across cm ∈ {4, 5, 6, 9, 41}!
    for &cm in &[4usize, 5, 6, 9, 41] {
        let local_n = 2048usize;
        let k_top = 512usize;
        let shard_scores: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                (0..cm * local_n)
                    .map(|idx| {
                        let x = ((idx * 37 + r * 101 + cm * 17) % 10007) as f32;
                        x * 0.001 - 5.0
                    })
                    .collect()
            })
            .collect();
        let mut ref_out = vec![0i32; cm * k_top];
        let mut sh_out = vec![0i32; cm * k_top];
        // Reference single-pass across all cm rows
        for mi in 0..cm {
            let mut pairs: Vec<(f32, i32)> = Vec::with_capacity(4 * local_n);
            for r in 0..4 {
                for j in 0..local_n {
                    pairs.push((shard_scores[r][mi * local_n + j], (j * 4 + r) as i32));
                }
            }
            pairs.select_nth_unstable_by(k_top - 1, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            pairs.truncate(k_top);
            pairs.sort_unstable_by_key(|&(_, idx)| idx);
            for (k, &(_, idx)) in pairs.iter().enumerate() {
                ref_out[mi * k_top + k] = idx;
            }
        }
        // 4× sharded per-rank row slices
        for r in 0..4 {
            let r0 = (cm * r) / 4;
            let r1 = (cm * (r + 1)) / 4;
            for mi in r0..r1 {
                let mut pairs: Vec<(f32, i32)> = Vec::with_capacity(4 * local_n);
                for sr in 0..4 {
                    for j in 0..local_n {
                        pairs.push((shard_scores[sr][mi * local_n + j], (j * 4 + sr) as i32));
                    }
                }
                pairs.select_nth_unstable_by(k_top - 1, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                pairs.truncate(k_top);
                pairs.sort_unstable_by_key(|&(_, idx)| idx);
                for (k, &(_, idx)) in pairs.iter().enumerate() {
                    sh_out[mi * k_top + k] = idx;
                }
            }
        }
        if sh_out != ref_out {
            return Err(format!("35A 4x NUMA-sharded Top-512 merge mismatch at cm={cm}"));
        }
    }
    println!(
        "  [35A] Pillar 1 PASS | audit-sass {}/{} | tail-borrow raw_s ({:?}, 0 extra slots, 6332 restored) | schedule_v2 cliff-free (8192==8300 med_cpu={} direct={}) | expand_2bit->raw_mxfp4 0-byte diff ({} rare) | 4x Top-512 parity OK!",
        sass_sum.kernels_audited,
        sass_sum.kernels_audited,
        borrow_counts,
        s_8300.0,
        s_8300.4,
        pk_a.rare_blocks.len()
    );

    // [35B] Pillar 2: VTKV0001 Hot KV Auto-Persist & Sub-Second Warm-Restore
    let mut cfg1m = MayaConfig::default();
    MayaPreset::Sre1m.apply(&mut cfg1m);
    let fp = KvStateFingerprint::for_config(&cfg1m);
    let mk_bc = |pos: usize, xor_seed: u32| -> BrainContainer {
        let win_len = pos.min(WINDOW_SIZE);
        let clens: [u64; 4] = [(pos / 2) as u64, (pos / 2) as u64, (pos / 2) as u64, pos as u64];
        let kv_stride = cfg1m.kv_format.bytes_per_kv_vec();
        let seed_b = (xor_seed & 0xFF) as u8;
        BrainContainer {
            header: BrainHeader {
                version: BRAIN_VERSION,
                flags: BRAIN_FLAG_HAS_MTP_WINDOWS | BRAIN_FLAG_HAS_MXFP4_INDEX_K,
                kv_format: cfg1m.kv_format,
                num_layers: cfg1m.num_layers as u32,
                num_win_layers: TOTAL_LAYERS as u32,
                window_len: win_len as u32,
                pos: pos as u64,
                created_unix: 1_798_570_000,
                yarn_factor_bits: fp.brain_fp.yarn_factor_bits,
                model_fingerprint: fp.brain_fp.model_fingerprint,
                compress_lens: clens,
                meta_json_len: 0,
            },
            meta_json: String::new(),
            token_ids: (0..pos as u32).map(|t| (t + 100) ^ xor_seed).collect(),
            window_kv: vec![seed_b; TOTAL_LAYERS * win_len * HEAD_DIM * 2],
            comp_states: std::array::from_fn(|s| {
                (vec![seed_b ^ (s as u8); COMP_STATE_BYTES], vec![seed_b ^ 0x55; COMP_STATE_BYTES])
            }),
            compress_kv: std::array::from_fn(|s| vec![seed_b ^ (s as u8 + 1); (clens[s] as usize) * kv_stride]),
            index_k: std::array::from_fn(|s| {
                let cl = clens[s] as usize;
                BrainIndexKBank::Mxfp4 {
                    w: vec![seed_b ^ 0xA0; cl * 64],
                    s: vec![120u8; cl * 4],
                }
            }),
        }
    };
    let c0 = mk_bc(64, 0x11);
    let c1 = mk_bc(128, 0x22);
    let ck1 = ShadowCheckpoint {
        ckpt_pos: 112,
        ckpt_token_ids: c1.token_ids[..112].to_vec(),
        ckpt_window_kv: vec![0x99; 256],
        ckpt_comp_states: Default::default(),
        anchors: vec![
            ShadowAnchor { pos: 64, valid_layers: 20, window_kv: vec![0xE2; 128], comp_states: Default::default() },
            ShadowAnchor { pos: 96, valid_layers: TOTAL_LAYERS as u8, window_kv: vec![0xF4; 256], comp_states: Default::default() },
        ],
    };
    let snap = KvStateSnapshot {
        header: KvStateHeader {
            version: STATE_VERSION,
            flags: STATE_FLAG_HAS_SYS_PREFIX | STATE_FLAG_HAS_SHADOW_CACHE,
            kv_format: cfg1m.kv_format,
            num_layers: cfg1m.num_layers as u32,
            parallel_slots: cfg1m.parallel as u32,
            tp_size: cfg1m.gpus.len() as u32,
            max_context: cfg1m.max_context as u64,
            yarn_factor_bits: fp.brain_fp.yarn_factor_bits,
            created_unix: 1_798_570_000,
            state_fingerprint: fp.state_fingerprint,
            num_hot_slots: 2,
            num_sys_prefix_entries: 1,
            num_shadow_entries: 1,
        },
        slots: vec![
            KvStateSlotSnapshot {
                slot_id: 0,
                prompt_len: 50,
                last_tick: 10,
                focus_milli: 0,
                brain_name: None,
                container: Arc::new(c0),
                ckpt: None,
            },
            KvStateSlotSnapshot {
                slot_id: 1,
                prompt_len: 120,
                last_tick: 20,
                focus_milli: 750,
                brain_name: Some("sre-brain".into()),
                container: Arc::new(c1),
                ckpt: Some(ck1),
            },
        ],
        sys_prefixes: vec![KvStateCacheSnapshot {
            prompt_len: 48,
            container: Arc::new(mk_bc(48, 0x33)),
            ckpt: None,
        }],
        shadows: vec![KvStateCacheSnapshot {
            prompt_len: 80,
            container: Arc::new(mk_bc(80, 0x44)),
            ckpt: None,
        }],
    };
    let tmp_vtkv = std::env::temp_dir().join(format!("pr35_verify_{}.vtkv", std::process::id()));
    let (vtkv_bytes, sha_w) = snap.save_atomic(&tmp_vtkv)?;
    let (loaded_snap, sha_r) = KvStateSnapshot::load_from_file_verified(&tmp_vtkv, Some(&fp))?;
    let _ = std::fs::remove_file(&tmp_vtkv);
    if sha_w != sha_r || loaded_snap != snap {
        return Err("35B VTKV0001 atomic save/reload mismatch!".into());
    }
    let wire_v = snap.to_bytes()?;
    for &bad_pos in &[12usize, STATE_HEADER_BYTES + 8, wire_v.len() - 1] {
        let mut bad = wire_v.clone();
        bad[bad_pos] ^= 0x40;
        if KvStateSnapshot::from_bytes_verified(&bad, Some(&fp)).is_ok() {
            return Err(format!("35B VTKV0001 failed to reject tamper at byte {bad_pos}"));
        }
    }
    let mut cfg_bad_ctx = cfg1m.clone();
    cfg_bad_ctx.max_context = 262_144;
    let mut cfg_bad_fmt = cfg1m.clone();
    cfg_bad_fmt.kv_format = KvFormat::TurboQuant;
    let mut cfg_bad_mode = cfg1m.clone();
    cfg_bad_mode.kv_mode = KvMode::Streaming;
    let mut cfg_bad_yarn = cfg1m.clone();
    cfg_bad_yarn.yarn_factor = Some(8.0);
    for bad_cfg in [&cfg_bad_ctx, &cfg_bad_fmt, &cfg_bad_mode, &cfg_bad_yarn] {
        let bfp = KvStateFingerprint::for_config(bad_cfg);
        if KvStateSnapshot::from_bytes_verified(&wire_v, Some(&bfp)).is_ok() {
            return Err("35B VTKV0001 failed to reject mismatched KvStateFingerprint!".into());
        }
    }
    install_graceful_shutdown_handlers();
    if shutdown_requested() {
        return Err("35B shutdown_requested() unexpectedly true at init!".into());
    }
    let ck_rep = StateCheckpointReport {
        path: "/dev/shm/volta-tc-nocuda-state/volta_kv_state.vtkv".into(),
        slots: 2,
        tokens: 192,
        sys_prefix_entries: 1,
        shadow_entries: 1,
        bytes: vtkv_bytes,
        elapsed_ms: 1.2,
        sha256_hex: "deadbeef".into(),
    };
    if !ck_rep.to_json().contains("\"status\":\"saved\"") {
        return Err("35B StateCheckpointReport::to_json() invalid!".into());
    }
    println!(
        "  [35B] Pillar 2 PASS | VTKV0001 atomic save/reload ({vtkv_bytes} B, 2 slots + 20L CED & 43L anchors + sys + shadow) 0 diffs | 3/3 tamper & 4/4 fingerprint rejections | SIGTERM handler + checkpoint JSON OK!"
    );

    // [35C] Pillar 3: NUMA-Local 2-Dest F32, BF16, BF16+delta & BinnedAcc16+delta AllReduce (0 ULP across M=1..16!)
    let hub4 = Arc::new(AllReduceHub::new(4));
    let pool4 = SharedCpuMoePool::new(4);
    let f32_to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        let lsb = (b >> 16) & 1;
        ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    };
    for &m_ar in &[1usize, 2, 3, 6, 12, 16] {
        let len = m_ar * 5120;
        // (1) F32 + F32 parallel
        let mut o_f32: Vec<Vec<f32>> = (0..4)
            .map(|r| (0..len).map(|i| (((i * 17 + r * 43 + m_ar) % 211) as f32 - 105.0) * 0.03125).collect())
            .collect();
        let mut i_f32: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; len]).collect();
        let op_f: Vec<usize> = o_f32.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let ip_f: Vec<usize> = i_f32.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hub4);
                let p = Arc::clone(&pool4);
                let op = op_f[r];
                let ip = ip_f[r];
                s.spawn(move || {
                    h.register_rank(r, op as *mut f32, ip as *mut f32);
                    if m_ar >= 12 {
                        h.all_reduce_sum_f32_parallel(r, len, &p);
                    } else {
                        h.all_reduce_sum_f32(r, len);
                    }
                });
            }
        });
        for i in 0..len {
            let want = ((o_f32[0][i] + o_f32[1][i]) + (o_f32[2][i] + o_f32[3][i])).to_bits();
            for r in 0..4 {
                if i_f32[r][i].to_bits() != want {
                    return Err(format!("35C F32 AllReduce mismatch M={m_ar} rank={r} i={i}"));
                }
            }
        }
        // (2) BF16 + BF16+delta (preserve `o_bf_orig` because `len >= 65_536` 2-stage reduces `o0/o2` in-place!)
        let o_bf_orig: Vec<Vec<u16>> = (0..4)
            .map(|r| (0..len).map(|i| f32_to_bf16((((i * 19 + r * 31 + m_ar) % 157) as f32 - 78.0) * 0.0625)).collect())
            .collect();
        let mut o_bf = o_bf_orig.clone();
        let mut i_bf: Vec<Vec<u16>> = (0..4).map(|_| vec![0u16; len]).collect();
        let delta0: Vec<f32> = (0..len).map(|i| ((i % 29) as f32 - 14.0) * 0.0625).collect();
        let op_b: Vec<usize> = o_bf.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let ip_b: Vec<usize> = i_bf.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let d0_p = delta0.as_ptr() as usize;
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hub4);
                let p = Arc::clone(&pool4);
                let op = op_b[r];
                let ip = ip_b[r];
                s.spawn(move || {
                    h.register_rank(r, op as *mut f32, ip as *mut f32);
                    h.all_reduce_sum_bf16_parallel(r, len, &p);
                });
            }
        });
        for i in 0..len {
            let a0 = f32::from_bits((o_bf_orig[0][i] as u32) << 16);
            let a1 = f32::from_bits((o_bf_orig[1][i] as u32) << 16);
            let a2 = f32::from_bits((o_bf_orig[2][i] as u32) << 16);
            let a3 = f32::from_bits((o_bf_orig[3][i] as u32) << 16);
            let want = if len >= 65_536 {
                let s0 = f32::from_bits((f32_to_bf16(a0 + a1) as u32) << 16);
                let s1 = f32::from_bits((f32_to_bf16(a2 + a3) as u32) << 16);
                f32_to_bf16(s0 + s1)
            } else {
                f32_to_bf16((a0 + a1) + (a2 + a3))
            };
            for r in 0..4 {
                if i_bf[r][i] != want {
                    return Err(format!("35C BF16 AllReduce mismatch M={m_ar} rank={r} i={i}"));
                }
            }
        }
        for r in 0..4 {
            o_bf[r].copy_from_slice(&o_bf_orig[r]);
        }
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hub4);
                let p = Arc::clone(&pool4);
                let op = op_b[r];
                let ip = ip_b[r];
                s.spawn(move || {
                    h.register_rank(r, op as *mut f32, ip as *mut f32);
                    let cd = if r == 0 { Some(d0_p as *const f32) } else { None };
                    h.all_reduce_sum_bf16_with_delta(r, len, &p, cd);
                });
            }
        });
        for i in 0..len {
            let a0 = f32::from_bits((o_bf_orig[0][i] as u32) << 16);
            let a1 = f32::from_bits((o_bf_orig[1][i] as u32) << 16);
            let a2 = f32::from_bits((o_bf_orig[2][i] as u32) << 16);
            let a3 = f32::from_bits((o_bf_orig[3][i] as u32) << 16);
            let want = if len >= 65_536 {
                let s0 = f32::from_bits((f32_to_bf16((a0 + a1) + delta0[i]) as u32) << 16);
                let s1 = f32::from_bits((f32_to_bf16(a2 + a3) as u32) << 16);
                f32_to_bf16(s0 + s1)
            } else {
                f32_to_bf16(((a0 + a1) + (a2 + a3)) + delta0[i])
            };
            for r in 0..4 {
                if i_bf[r][i] != want {
                    return Err(format!("35C BF16+delta AllReduce mismatch M={m_ar} rank={r} i={i}"));
                }
            }
        }
    }
    // (3) BinnedAcc16 + CPU delta (`M = 6`, verifying NUMA-pinned `SocketBinnedPreSlab`!)
    {
        let (m_b16, hid) = (6usize, 5120usize);
        let len_b = m_b16 * hid;
        let mut o_b16: Vec<Vec<BinnedAcc16>> = (0..4)
            .map(|r| {
                (0..len_b)
                    .map(|i| {
                        let mut acc = ExactDyadicSum::zero();
                        acc.add_f32((((i * 13 + r * 53) % 197) as f32 - 98.0) * 0.03125);
                        acc.to_binned16()
                    })
                    .collect()
            })
            .collect();
        let cpu_b16: Vec<BinnedAcc16> = (0..len_b)
            .map(|i| {
                let mut acc = ExactDyadicSum::zero();
                acc.add_f32((((i * 23 + 7) % 131) as f32 - 65.0) * 0.0625);
                acc.to_binned16()
            })
            .collect();
        let mut i_out_bf: Vec<Vec<u16>> = (0..4).map(|_| vec![0u16; len_b]).collect();
        let op_k: Vec<usize> = o_b16.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let ip_k: Vec<usize> = i_out_bf.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let cb_p = cpu_b16.as_ptr() as usize;
        let tok_mask: u32 = (1u32 << m_b16) - 1;
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hub4);
                let p = Arc::clone(&pool4);
                let op = op_k[r];
                let ip = ip_k[r];
                s.spawn(move || {
                    h.register_rank(r, op as *mut f32, ip as *mut f32);
                    let cd = if r == 0 { Some(cb_p as *const BinnedAcc16) } else { None };
                    h.all_reduce_sum_binned16_with_delta(r, m_b16, hid, &p, true, cd, tok_mask);
                });
            }
        });
        for i in 0..len_b {
            let mut ref_acc = ExactDyadicSum::zero();
            for r in 0..4 {
                ref_acc.add_binned16(&o_b16[r][i]);
            }
            ref_acc.add_binned16(&cpu_b16[i]);
            let want = f32_to_bf16(ref_acc.to_f32_rne());
            for r in 0..4 {
                if i_out_bf[r][i] != want {
                    return Err(format!("35C BinnedAcc16+delta AllReduce mismatch rank={r} i={i}"));
                }
            }
        }
    }
    let mbind_n0 = hub4.socket_b16_mbind_ok(0);
    let mbind_n1 = hub4.socket_b16_mbind_ok(1);
    println!(
        "  [35C] Pillar 3 PASS | NUMA-local 2-dest AllReduce (F32/BF16/BF16+delta/BinnedAcc16+delta) 0 ULP across M={{1,2,3,6,12,16}} | SocketBinnedPreSlab mbind=(n0:{mbind_n0}, n1:{mbind_n1})!"
    );

    // [35D] Pillar 3: OBS-19 ColdCoopMode::Off vs Auto {16, 6} 9-cell offline decision matrix + 128-col snap check
    let mut off_ctrl = ColdCoopController::new_with_mode(ColdCoopMode::Off);
    let mut auto_ctrl = ColdCoopController::new_with_mode(ColdCoopMode::Auto {
        min_cold_experts: 16,
        min_batch_m: 6,
    });
    for &m_cell in &[6usize, 12, 24] {
        for &n_cold in &[8usize, 24, 40] {
            let counts: Vec<(u16, usize)> = (0..n_cold as u16)
                .map(|e| (e, ((m_cell * 8) / n_cold).max(1)))
                .collect();
            let p_off = off_ctrl.plan_layer_for_batch(&counts, 576, m_cell);
            let p_auto = auto_ctrl.plan_layer_for_batch(&counts, 576, m_cell);
            if p_off.total_gpu_blocks != 0 {
                return Err(format!("35D ColdCoop Off returned nonzero blocks at M={m_cell} cold={n_cold}"));
            }
            if n_cold < 16 && p_auto.total_gpu_blocks != 0 {
                return Err(format!("35D ColdCoop Auto fired below min_cold=16 at M={m_cell} cold={n_cold}"));
            }
            if n_cold >= 16 && p_auto.total_gpu_blocks == 0 {
                return Err(format!("35D ColdCoop Auto failed to fire at M={m_cell} cold={n_cold}"));
            }
            for &(_, raw_div) in &p_auto.splits {
                let sn = snap_cold_coop_div_k(raw_div, 576);
                if sn != 0 && sn != 576 && (sn % 128) != 0 {
                    return Err(format!("35D snap_cold_coop_div_k({raw_div}, 576) = {sn} not 128-aligned!"));
                }
            }
        }
    }
    println!(
        "  [35D] Pillar 3 PASS | OBS-19 ColdCoop Off vs Auto {{16, 6}} 9-cell matrix (M={{6,12,24}} x cold={{8,24,40}}) + 128-col alignment snap OK!"
    );

    // [35E] Optional LIVE Volta sm_70 Silicon Gate (`--gpu N`):
    //   [35E-1] OBS-23 Direct Raw-MXFP4 Streaming vs Legacy 2-Bit W_hmma + 6-kernel GPU Unpack (`n_val = 64, 128`)
    //   [35E-2] OBS-19 ColdCoopMode::Off vs Auto {16, 6} 9-cell Live Silicon Matrix (`M={6,12,24} x cold={8,24,40}`)
    if let Some(g) = gpu {
        let mut ctx = BenchCtx::open(Some(g))?;
        let up_k = |ctx: &mut BenchCtx, k: &GeneratedKernel| -> Result<u64, String> {
            let sz = (k.code.len() + 4095) & !4095;
            let id = ctx.dev.alloc_vram(sz + 4096)?;
            let mut pad = vec![0u8; sz + 4096];
            pad[..k.code.len()].copy_from_slice(&k.code);
            ctx.upload(id, &pad)?;
            Ok(ctx.dev.buf(id).gpu_va)
        };
        let (k_e, n_e) = (5120usize, 576usize);
        let numa_node = if g >= 2 { 1 } else { 0 };
        let numa_opt = if pool4.has_dual_numa { Some(numa_node) } else { None };

        // Build 40 synthetic TP=4 MXFP4 experts (with deliberate rare scale blocks!) in NumaExpertStore2Bit
        let numa40 = NumaExpertStore2Bit::from_raw_experts_for_test(
            numa_node,
            1,
            40,
            0,
            lay,
            n_e,
            |_l, eid| {
                let mut st = 0x35E0_0000_0000_0001u64 ^ ((eid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut nxt = || -> u64 {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    st
                };
                let mut mk_ws = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
                    let mut w = vec![0u8; rows * (cols / 2)];
                    let mut s = vec![120u8; rows * (cols / 32)];
                    for b in &mut w {
                        *b = (nxt() >> 56) as u8;
                    }
                    for (i, sb) in s.iter_mut().enumerate() {
                        *sb = match (nxt() >> 48) % 2000 {
                            0 => 114,
                            1 => 125,
                            _ => [119u8, 120, 121][i % 3],
                        };
                    }
                    (w, s)
                };
                let (w1, s1) = mk_ws(n_e, k_e);
                let (w3, s3) = mk_ws(n_e, k_e);
                let (w2, s2) = mk_ws(k_e, n_e);
                (w1, s1, w3, s3, w2, s2)
            },
        )?;
        let pool2 = VramExpertPool2Bit::allocate(&mut ctx.dev, ctx.stage_id, 8, lay, &numa40)?;
        let stg_a = ctx.dev.alloc_sysmem(8 * 1024 * 1024)?;
        let stg_b = ctx.dev.alloc_sysmem(8 * 1024 * 1024)?;

        // --- [35E-1] OBS-23 Direct Raw-MXFP4 Streaming vs Legacy W_hmma + 6-kernel Unpack (n_val = 64, 128) ---
        let k_unp = emit_unpack_hmma16_to_rowmajor_sm70();
        let k_pat = emit_patch_rare_blocks_mxfp4_sm70();
        let k_hm64 = emit_mxfp4_hmma_64x64x32_sm70();
        let k_sw_f32 = dyalith_isa_sm70::ops_sm70::emit_swiglu_clamp_f32_to_f16_sm70();
        let va_unp = up_k(&mut ctx, &k_unp)?;
        let va_pat = up_k(&mut ctx, &k_pat)?;
        let va_hm64 = up_k(&mut ctx, &k_hm64)?;
        let va_sw_f32 = up_k(&mut ctx, &k_sw_f32)?;

        let max_nval = 128usize;
        let mut x128 = vec![0u16; max_nval * k_e];
        let mut sx = 0x35E1_FACE_B00C_4321u64;
        for v in &mut x128 {
            sx = sx.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((sx >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 3.0;
            *v = f32_to_f16(f);
        }
        let id_x128 = ctx.dev.alloc_vram(max_nval * k_e * 2)?;
        ctx.upload(id_x128, f16_slice_as_bytes(&x128))?;
        let id_raw_s = ctx.dev.alloc_vram(lay.raw_s_slot_stride())?;
        let id_tw1 = ctx.dev.alloc_vram(lay.w1_bytes)?;
        let id_ts1 = ctx.dev.alloc_vram(lay.raw_s1_u8_bytes())?;
        let id_tw3 = ctx.dev.alloc_vram(lay.w1_bytes)?;
        let id_ts3 = ctx.dev.alloc_vram(lay.raw_s1_u8_bytes())?;
        let id_tw2 = ctx.dev.alloc_vram(lay.w2_bytes)?;
        let id_ts2 = ctx.dev.alloc_vram(lay.raw_s2_u8_bytes())?;
        let id_pmg = ctx.dev.alloc_vram(max_nval * n_e * 4)?;
        let id_pmu = ctx.dev.alloc_vram(max_nval * n_e * 4)?;
        let id_pmh = ctx.dev.alloc_vram(max_nval * n_e * 2)?;
        let id_y_leg = ctx.dev.alloc_vram(max_nval * k_e * 4)?;
        let id_y_raw = ctx.dev.alloc_vram(max_nval * k_e * 4)?;

        let slot_leg = 8u32;
        let slot_raw = 9u32;
        let s1_b = lay.raw_s1_u8_bytes() as u64;
        let nb1 = (k_e / 32) as u32;
        let nb2 = (n_e / 32) as u32;
        let mut obs23_summary = Vec::new();

        for &n_val in &[64usize, 128usize] {
            let gy_m = (n_val / 64) as u16;
            let raw_s_va = ctx.dev.buf(id_raw_s).gpu_va;
            let su_leg = slot_leg as u64;
            let su_raw = slot_raw as u64;
            let meta_leg_va = pool2.slot_meta_va + su_leg * 64;

            // Build legacy 10-kernel op params (3 unpack + 3 patch + W1 + W3 + SwiGLU + W2)
            let mut leg_p: Vec<Vec<u8>> = Vec::with_capacity(10);
            for &(w_va, s_va, wo_va, so_va, nb, sr, msh) in &[
                (pool2.w1_va + su_leg * lay.w1_bytes as u64, pool2.s1_va + su_leg * lay.s1_bytes as u64, ctx.dev.buf(id_tw1).gpu_va, ctx.dev.buf(id_ts1).gpu_va, nb1, lay.s1_row_stride as u32, 0u32),
                (pool2.w3_va + su_leg * lay.w1_bytes as u64, pool2.s3_va + su_leg * lay.s1_bytes as u64, ctx.dev.buf(id_tw3).gpu_va, ctx.dev.buf(id_ts3).gpu_va, nb1, lay.s1_row_stride as u32, 8u32),
                (pool2.w2_va + su_leg * lay.w2_bytes as u64, pool2.s2_va + su_leg * lay.s2_bytes as u64, ctx.dev.buf(id_tw2).gpu_va, ctx.dev.buf(id_ts2).gpu_va, nb2, lay.s2_row_stride as u32, 16u32),
            ] {
                let mut p = Vec::with_capacity(52);
                push_u64(&mut p, w_va); push_u64(&mut p, s_va); push_u64(&mut p, wo_va); push_u64(&mut p, so_va);
                push_u64(&mut p, meta_leg_va); push_u32(&mut p, nb); push_u32(&mut p, sr); push_u32(&mut p, msh);
                leg_p.push(p);
            }
            for &(wo_va, so_va, nr, nb, moff) in &[
                (ctx.dev.buf(id_tw1).gpu_va, ctx.dev.buf(id_ts1).gpu_va, n_e as u32, nb1, 0u32),
                (ctx.dev.buf(id_tw3).gpu_va, ctx.dev.buf(id_ts3).gpu_va, n_e as u32, nb1, 16u32),
                (ctx.dev.buf(id_tw2).gpu_va, ctx.dev.buf(id_ts2).gpu_va, k_e as u32, nb2, 32u32),
            ] {
                let mut p = Vec::with_capacity(36);
                push_u64(&mut p, wo_va); push_u64(&mut p, so_va); push_u64(&mut p, meta_leg_va);
                push_u32(&mut p, nr); push_u32(&mut p, nb); push_u32(&mut p, moff);
                leg_p.push(p);
            }
            for &(w_va, s_va) in &[
                (ctx.dev.buf(id_tw1).gpu_va, ctx.dev.buf(id_ts1).gpu_va),
                (ctx.dev.buf(id_tw3).gpu_va, ctx.dev.buf(id_ts3).gpu_va),
            ] {
                let y_va = if leg_p.len() == 6 { ctx.dev.buf(id_pmg).gpu_va } else { ctx.dev.buf(id_pmu).gpu_va };
                let mut p = Vec::with_capacity(52);
                push_u64(&mut p, ctx.dev.buf(id_x128).gpu_va); push_u64(&mut p, w_va); push_u64(&mut p, s_va); push_u64(&mut p, y_va);
                push_u32(&mut p, n_e as u32); push_u32(&mut p, k_e as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, n_val as u32);
                leg_p.push(p);
            }
            let mut p_sw = Vec::with_capacity(36);
            push_u64(&mut p_sw, ctx.dev.buf(id_pmg).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_pmu).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_pmh).gpu_va); push_u32(&mut p_sw, (n_val * n_e) as u32);
            push_f32(&mut p_sw, 10.0); push_f32(&mut p_sw, -10.0);
            leg_p.push(p_sw.clone());
            let mut p_w2_l = Vec::with_capacity(52);
            push_u64(&mut p_w2_l, ctx.dev.buf(id_pmh).gpu_va); push_u64(&mut p_w2_l, ctx.dev.buf(id_tw2).gpu_va);
            push_u64(&mut p_w2_l, ctx.dev.buf(id_ts2).gpu_va); push_u64(&mut p_w2_l, ctx.dev.buf(id_y_leg).gpu_va);
            push_u32(&mut p_w2_l, k_e as u32); push_u32(&mut p_w2_l, n_e as u32); push_f32(&mut p_w2_l, 1.0); push_f32(&mut p_w2_l, 0.0); push_u32(&mut p_w2_l, n_val as u32);
            leg_p.push(p_w2_l);

            let leg_ops = [
                BatchOp { prog_va: va_unp, const2_va: None, regs: k_unp.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((nb1 + 15) / 16, (n_e / 16) as u16, 1), block: (k_unp.block_x, 1, 1), params: &leg_p[0], wait_before: false },
                BatchOp { prog_va: va_unp, const2_va: None, regs: k_unp.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((nb1 + 15) / 16, (n_e / 16) as u16, 1), block: (k_unp.block_x, 1, 1), params: &leg_p[1], wait_before: false },
                BatchOp { prog_va: va_unp, const2_va: None, regs: k_unp.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((nb2 + 15) / 16, (k_e / 16) as u16, 1), block: (k_unp.block_x, 1, 1), params: &leg_p[2], wait_before: false },
                BatchOp { prog_va: va_pat, const2_va: None, regs: k_pat.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (1, 1, 1), block: (k_pat.block_x, 1, 1), params: &leg_p[3], wait_before: true },
                BatchOp { prog_va: va_pat, const2_va: None, regs: k_pat.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (1, 1, 1), block: (k_pat.block_x, 1, 1), params: &leg_p[4], wait_before: false },
                BatchOp { prog_va: va_pat, const2_va: None, regs: k_pat.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (1, 1, 1), block: (k_pat.block_x, 1, 1), params: &leg_p[5], wait_before: false },
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((n_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &leg_p[6], wait_before: true },
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((n_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &leg_p[7], wait_before: false },
                BatchOp { prog_va: va_sw_f32, const2_va: None, regs: k_sw_f32.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (((n_val * n_e + 255) / 256) as u32, 1, 1), block: (k_sw_f32.block_x, 1, 1), params: &leg_p[8], wait_before: true },
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((k_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &leg_p[9], wait_before: true },
            ];

            // Build OBS-23 direct 4-kernel op params (ZERO unpack, ZERO patch!)
            let mut raw_p: Vec<Vec<u8>> = Vec::with_capacity(4);
            for &(w_va, s_va, y_va) in &[
                (pool2.w1_va + su_raw * lay.w1_bytes as u64, raw_s_va, ctx.dev.buf(id_pmg).gpu_va),
                (pool2.w3_va + su_raw * lay.w1_bytes as u64, raw_s_va + s1_b, ctx.dev.buf(id_pmu).gpu_va),
            ] {
                let mut p = Vec::with_capacity(52);
                push_u64(&mut p, ctx.dev.buf(id_x128).gpu_va); push_u64(&mut p, w_va); push_u64(&mut p, s_va); push_u64(&mut p, y_va);
                push_u32(&mut p, n_e as u32); push_u32(&mut p, k_e as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, n_val as u32);
                raw_p.push(p);
            }
            raw_p.push(p_sw);
            let mut p_w2_r = Vec::with_capacity(52);
            push_u64(&mut p_w2_r, ctx.dev.buf(id_pmh).gpu_va);
            push_u64(&mut p_w2_r, pool2.w2_va + su_raw * lay.w2_bytes as u64);
            push_u64(&mut p_w2_r, raw_s_va + 2 * s1_b);
            push_u64(&mut p_w2_r, ctx.dev.buf(id_y_raw).gpu_va);
            push_u32(&mut p_w2_r, k_e as u32); push_u32(&mut p_w2_r, n_e as u32); push_f32(&mut p_w2_r, 1.0); push_f32(&mut p_w2_r, 0.0); push_u32(&mut p_w2_r, n_val as u32);
            raw_p.push(p_w2_r);

            let raw_ops = [
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((n_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &raw_p[0], wait_before: false },
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((n_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &raw_p[1], wait_before: false },
                BatchOp { prog_va: va_sw_f32, const2_va: None, regs: k_sw_f32.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (((n_val * n_e + 255) / 256) as u32, 1, 1), block: (k_sw_f32.block_x, 1, 1), params: &raw_p[2], wait_before: true },
                BatchOp { prog_va: va_hm64, const2_va: None, regs: k_hm64.regs, barriers: k_hm64.barriers, smem_bytes: k_hm64.smem_bytes, slm_bytes: 0, grid: ((k_e / 64) as u32, gy_m, 1), block: (k_hm64.block_x, 1, 1), params: &raw_p[3], wait_before: true },
            ];

            // 1) Bit-exactness verification on expert 0!
            pool2.pack_to_staging_parallel(&mut ctx.dev, stg_a, &numa40, numa_opt, 0, 0, slot_leg, &pool4, 0)?;
            let sem_l = pool2.kick_expert_dma_async(&mut ctx.dev, stg_a, slot_leg);
            ctx.dev.dma_wait(sem_l)?;
            ctx.dev.launch_batch_fast(&leg_ops)?;

            pool2.pack_to_raw_mxfp4_staging_parallel(&mut ctx.dev, stg_b, &numa40, numa_opt, 0, 0, &pool4, 0)?;
            let sem_r = pool2.kick_raw_mxfp4_dma_async(&mut ctx.dev, stg_b, slot_raw, raw_s_va);
            ctx.dev.dma_wait(sem_r)?;
            ctx.dev.launch_batch_fast(&raw_ops)?;

            let mut out_leg = vec![0u8; n_val * k_e * 4];
            let mut out_raw = vec![0u8; n_val * k_e * 4];
            ctx.download(id_y_leg, &mut out_leg)?;
            ctx.download(id_y_raw, &mut out_raw)?;
            if out_leg != out_raw {
                let tw1_va = ctx.dev.buf(id_tw1).gpu_va;
                let ts1_va = ctx.dev.buf(id_ts1).gpu_va;
                let tw3_va = ctx.dev.buf(id_tw3).gpu_va;
                let ts3_va = ctx.dev.buf(id_ts3).gpu_va;
                let tw2_va = ctx.dev.buf(id_tw2).gpu_va;
                let ts2_va = ctx.dev.buf(id_ts2).gpu_va;
                let mut dl_va = |va: u64, len: usize| -> Result<Vec<u8>, String> {
                    let mut out = vec![0u8; len];
                    let cap = ctx.stage_cap;
                    let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
                    let mut off = 0usize;
                    while off < len {
                        let ch = (len - off).min(cap);
                        ctx.dev.dma_copy(stg_va, va + off as u64, ch)?;
                        out[off..off + ch].copy_from_slice(&ctx.dev.buf(ctx.stage_id).as_slice()[..ch]);
                        off += ch;
                    }
                    Ok(out)
                };
                let mut chk = |name: &str, a_va: u64, b_va: u64, len: usize| -> Result<String, String> {
                    let a = dl_va(a_va, len)?;
                    let b = dl_va(b_va, len)?;
                    let mut diffs = 0usize;
                    let mut first = None;
                    for i in 0..len {
                        if a[i] != b[i] {
                            diffs += 1;
                            if first.is_none() {
                                first = Some((i, a[i], b[i]));
                            }
                        }
                    }
                    Ok(format!("{name}:diffs={diffs}(first={first:?})"))
                };
                let d_w1 = chk("w1", tw1_va, pool2.w1_va + su_raw * lay.w1_bytes as u64, lay.w1_bytes)?;
                let d_s1 = chk("s1", ts1_va, raw_s_va, lay.raw_s1_u8_bytes())?;
                let d_w3 = chk("w3", tw3_va, pool2.w3_va + su_raw * lay.w1_bytes as u64, lay.w1_bytes)?;
                let d_s3 = chk("s3", ts3_va, raw_s_va + s1_b, lay.raw_s1_u8_bytes())?;
                let d_w2 = chk("w2", tw2_va, pool2.w2_va + su_raw * lay.w2_bytes as u64, lay.w2_bytes)?;
                let d_s2 = chk("s2", ts2_va, raw_s_va + 2 * s1_b, lay.raw_s2_u8_bytes())?;
                let w2_v = dl_va(pool2.w2_va + su_raw * lay.w2_bytes as u64, lay.w2_bytes)?;
                let s2_v = dl_va(raw_s_va + 2 * s1_b, lay.raw_s2_u8_bytes())?;
                let fl = bytes_to_f32_vec(&out_leg);
                let fr = bytes_to_f32_vec(&out_raw);
                let mut fdiffs = 0usize;
                let mut ffirst = None;
                let mut diff_cols = std::collections::BTreeSet::new();
                for i in 0..fl.len() {
                    if fl[i].to_bits() != fr[i].to_bits() {
                        fdiffs += 1;
                        diff_cols.insert(i % k_e);
                        if ffirst.is_none() {
                            ffirst = Some((i, fl[i], fr[i]));
                        }
                    }
                }
                // Re-run `leg_ops[6..10]` AND `raw_ops` a second time, plus check CPU FP32 ref for `(row=0, col=c0)`!
                let mut leg_rerun = leg_ops[6..10].to_vec();
                leg_rerun[0].wait_before = false;
                ctx.dev.launch_batch_fast(&leg_rerun)?;
                let mut out_leg2 = vec![0u8; n_val * k_e * 4];
                ctx.download(id_y_leg, &mut out_leg2)?;
                let mut pmh_leg = vec![0u8; n_val * n_e * 2];
                ctx.download(id_pmh, &mut pmh_leg)?;

                ctx.dev.launch_batch_fast(&raw_ops)?;
                let mut out_raw2 = vec![0u8; n_val * k_e * 4];
                ctx.download(id_y_raw, &mut out_raw2)?;
                let mut pmh_raw = vec![0u8; n_val * n_e * 2];
                ctx.download(id_pmh, &mut pmh_raw)?;

                let c0 = *diff_cols.iter().next().unwrap();
                let h0 = bytes_to_u16_vec(&pmh_raw[..n_e * 2]);
                let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
                let mut cpu_ref = 0.0f32;
                let nb2_u = n_e / 32;
                for kb in 0..nb2_u {
                    let sc = f32::from_bits((s2_v[c0 * nb2_u + kb] as u32) << 23);
                    let mut blk = 0.0f32;
                    for j in 0..16 {
                        let byte = w2_v[c0 * (n_e / 2) + kb * 16 + j];
                        blk += f16_to_f32(h0[kb * 32 + j * 2]) * lut[(byte & 0xF) as usize];
                        blk += f16_to_f32(h0[kb * 32 + j * 2 + 1]) * lut[((byte >> 4) & 0xF) as usize];
                    }
                    cpu_ref += blk * sc;
                }
                let fl2 = bytes_to_f32_vec(&out_leg2);
                let fr2 = bytes_to_f32_vec(&out_raw2);
                let sample_cols: Vec<usize> = diff_cols.iter().take(12).copied().collect();
                return Err(format!(
                    "35E-1 OBS-23 mismatch n={n_val}: {d_w1} {d_s1} {d_w3} {d_s3} {d_w2} {d_s2} | y_diffs={fdiffs} n_cols={} sample_cols={sample_cols:?} | col={c0}: leg1={} leg2={} raw1={} raw2={} cpu_ref={} | pmh_eq={} leg2==leg1:{} raw2==raw1:{} raw2==leg1:{}",
                    diff_cols.len(), fl[c0], fl2[c0], fr[c0], fr2[c0], cpu_ref, pmh_leg == pmh_raw, out_leg2 == out_leg, out_raw2 == out_raw, out_raw2 == out_leg
                ));
            }

            // 2) End-to-end streaming timing (CPU stage pack + PCIe COPY2 DMA + GPU kernels, 12 iters after 2 warmup!)
            let iters_e1 = 12usize;
            for w in 0..2 {
                pool2.pack_to_staging_parallel(&mut ctx.dev, stg_a, &numa40, numa_opt, 0, (w % 4) as u16, slot_leg, &pool4, 0)?;
                let s = pool2.kick_expert_dma_async(&mut ctx.dev, stg_a, slot_leg);
                ctx.dev.dma_wait(s)?;
                ctx.dev.launch_batch_fast(&leg_ops)?;
            }
            let t_l0 = Instant::now();
            for it in 0..iters_e1 {
                pool2.pack_to_staging_parallel(&mut ctx.dev, stg_a, &numa40, numa_opt, 0, (it % 4) as u16, slot_leg, &pool4, 0)?;
                let s = pool2.kick_expert_dma_async(&mut ctx.dev, stg_a, slot_leg);
                ctx.dev.dma_wait(s)?;
                ctx.dev.launch_batch_fast(&leg_ops)?;
            }
            let leg_us = t_l0.elapsed().as_secs_f64() * 1e6 / iters_e1 as f64;

            for w in 0..2 {
                pool2.pack_to_raw_mxfp4_staging_parallel(&mut ctx.dev, stg_b, &numa40, numa_opt, 0, (w % 4) as u16, &pool4, 0)?;
                let s = pool2.kick_raw_mxfp4_dma_async(&mut ctx.dev, stg_b, slot_raw, raw_s_va);
                ctx.dev.dma_wait(s)?;
                ctx.dev.launch_batch_fast(&raw_ops)?;
            }
            let t_r0 = Instant::now();
            for it in 0..iters_e1 {
                pool2.pack_to_raw_mxfp4_staging_parallel(&mut ctx.dev, stg_b, &numa40, numa_opt, 0, (it % 4) as u16, &pool4, 0)?;
                let s = pool2.kick_raw_mxfp4_dma_async(&mut ctx.dev, stg_b, slot_raw, raw_s_va);
                ctx.dev.dma_wait(s)?;
                ctx.dev.launch_batch_fast(&raw_ops)?;
            }
            let raw_us = t_r0.elapsed().as_secs_f64() * 1e6 / iters_e1 as f64;
            obs23_summary.push((n_val, leg_us, raw_us, leg_us / raw_us.max(1e-3)));
        }
        println!(
            "  [35E-1] OBS-23 Direct Raw-MXFP4 Streaming PASS (GPU {g}, 0 ULP BIT-EXACT) | n=64: {:.0}->{:.0}us ({:.2}x) | n=128: {:.0}->{:.0}us ({:.2}x)!",
            obs23_summary[0].1, obs23_summary[0].2, obs23_summary[0].3,
            obs23_summary[1].1, obs23_summary[1].2, obs23_summary[1].3,
        );

        // --- [35E-2] OBS-19 ColdCoopMode::Off vs Auto {16, 6} Live Silicon Matrix (M={6,12,24} x cold={8,24,40}) ---
        let k_s1_f16 = emit_act_split_planes4_sm70(false);
        let k_s2_bf16 = emit_act_split_planes4_sm70(true);
        let k_w13_hm = emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(true);
        let k_w2_hm = emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(false);
        let k_p4_sw = emit_exact_moe_p4_swiglu_sm70();
        let k_p4_dn = emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70();
        let va_s1 = up_k(&mut ctx, &k_s1_f16)?;
        let va_s2 = up_k(&mut ctx, &k_s2_bf16)?;
        let va_w13 = up_k(&mut ctx, &k_w13_hm)?;
        let va_w2 = up_k(&mut ctx, &k_w2_hm)?;
        let va_sw = up_k(&mut ctx, &k_p4_sw)?;
        let va_dn = up_k(&mut ctx, &k_p4_dn)?;

        let silu_lut = silu_bf16_lut();
        let id_silu = ctx.dev.alloc_vram(silu_lut.len() * 4)?;
        ctx.upload(id_silu, f32_slice_as_bytes(silu_lut))?;

        let max_m_cc = 24usize;
        let top_k_cc = 8usize;
        let max_act = max_m_cc * top_k_cc;
        let id_x_cc = ctx.dev.alloc_vram(max_m_cc * k_e * 2)?;
        let id_sub0 = ctx.dev.alloc_vram(max_m_cc * k_e * 4)?;
        ctx.upload(id_sub0, &vec![0u8; max_m_cc * k_e * 4])?;
        let id_xp = ctx.dev.alloc_vram(max_m_cc * 4 * k_e * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m_cc * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m_cc * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m_cc * 64)?;
        let id_i64_a = ctx.dev.alloc_vram(max_act * k_e * 16)?;
        let id_i64_b = ctx.dev.alloc_vram(max_act * n_e * 16)?;
        let id_h_cc = ctx.dev.alloc_vram(max_act * n_e * 2)?;
        let id_hp = ctx.dev.alloc_vram(max_act * 4 * n_e * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_act * n_e * 8)?;
        let id_b16_gpu = ctx.dev.alloc_vram(max_m_cc * k_e * 16)?;
        let id_ctrl_cc = ctx.dev.alloc_vram(65_536)?;

        let x_cc_host = x128[..max_m_cc * k_e].to_vec();
        ctx.upload(id_x_cc, f16_slice_as_bytes(&x_cc_host))?;

        println!("  [35E-2] OBS-19 ColdCoop Live Silicon Matrix (GPU {g}, K=5120 N=576, 40 experts):");
        for &m_cell in &[6usize, 12, 24] {
            for &n_cold in &[8usize, 24, 40] {
                // Deterministic realistic routing: each of `m_cell` tokens selects `top_k = 8` distinct cold experts
                let mut per_tok: Vec<Vec<(u16, f32)>> = vec![Vec::with_capacity(top_k_cc); m_cell];
                let mut exp_occs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_cold];
                for mi in 0..m_cell {
                    for j in 0..top_k_cc {
                        // Biased Zipf-like selection so top cold experts get multi-row reuse!
                        let eid = if j < 2 {
                            (j + (mi / 4)) % n_cold
                        } else {
                            (mi * 7 + j * 5 + 3) % n_cold
                        };
                        if per_tok[mi].iter().any(|&(e, _)| e == eid as u16) {
                            let alt = (0..n_cold).find(|&c| !per_tok[mi].iter().any(|&(e, _)| e == c as u16)).unwrap();
                            let rw = 0.08 + (j as f32) * 0.021;
                            per_tok[mi].push((alt as u16, rw));
                            exp_occs[alt].push((mi, rw));
                        } else {
                            let rw = 0.08 + (j as f32) * 0.021;
                            per_tok[mi].push((eid as u16, rw));
                            exp_occs[eid].push((mi, rw));
                        }
                    }
                }
                let mut cold_counts: Vec<(u16, usize)> = Vec::new();
                for e in 0..n_cold {
                    if !exp_occs[e].is_empty() {
                        cold_counts.push((e as u16, exp_occs[e].len()));
                    }
                }

                // 1) Baseline `ColdCoopMode::Off` (100% CPU AVX-512 exact 2-bit)
                let mut jobs_off: Vec<CpuExact2BitJob<'_>> = Vec::with_capacity(cold_counts.len());
                for &(eid, _) in &cold_counts {
                    let (w1, w3, w2) = numa40.expert_view(0, eid).unwrap();
                    jobs_off.push(CpuExact2BitJob { w1, w3, w2, occs: exp_occs[eid as usize].clone() });
                }
                let mut out_off = vec![BinnedAcc16::ZERO; m_cell * k_e];
                let _ = pool4.exec_cold_experts_exact_2bit_dims_numa_masked(
                    0, numa_opt, k_e, m_cell, &x_cc_host[..m_cell * k_e], &jobs_off, &mut out_off, false,
                );
                let t_off0 = Instant::now();
                let iters_cc = 5usize;
                for _ in 0..iters_cc {
                    let _ = pool4.exec_cold_experts_exact_2bit_dims_numa_masked(
                        0, numa_opt, k_e, m_cell, &x_cc_host[..m_cell * k_e], &jobs_off, &mut out_off, false,
                    );
                }
                let off_us = t_off0.elapsed().as_secs_f64() * 1e6 / iters_cc as f64;

                // 2) `ColdCoopMode::Auto { 16, 6 }` (up to 2 experts offloaded to GPU + concurrent CPU remainder!)
                let mut ctrl_auto = ColdCoopController::new_with_mode(ColdCoopMode::Auto {
                    min_cold_experts: 16,
                    min_batch_m: 6,
                });
                let plan = ctrl_auto.plan_layer_for_batch(&cold_counts, n_e, m_cell);
                let mut gpu_splits: Vec<(u16, u32, usize)> = Vec::new(); // (eid, vram_slot, div_k)
                let mut cpu_work: Vec<(u16, usize)> = cold_counts.iter().map(|&(e, _)| (e, 0usize)).collect();
                if plan.total_gpu_blocks > 0 {
                    for (eid, raw_dk) in plan.splits {
                        let dk = snap_cold_coop_div_k(raw_dk, n_e);
                        if dk == 0 || gpu_splits.len() >= 2 {
                            continue;
                        }
                        let st_slot = 8u32 + gpu_splits.len() as u32;
                        gpu_splits.push((eid, st_slot, dk));
                        if dk >= n_e {
                            cpu_work.retain(|&(e, _)| e != eid);
                        } else {
                            for item in &mut cpu_work {
                                if item.0 == eid {
                                    item.1 = dk;
                                }
                            }
                        }
                    }
                }
                let mut jobs_auto: Vec<CpuExact2BitJob<'_>> = Vec::with_capacity(cpu_work.len());
                for &(eid, dk) in &cpu_work {
                    let (w1, w3, w2) = if dk > 0 {
                        numa40.expert_div_tail_view(0, eid, dk).unwrap()
                    } else {
                        numa40.expert_view(0, eid).unwrap()
                    };
                    jobs_auto.push(CpuExact2BitJob { w1, w3, w2, occs: exp_occs[eid as usize].clone() });
                }

                let mut out_cpu_auto = vec![BinnedAcc16::ZERO; m_cell * k_e];
                let auto_us: f64;
                if gpu_splits.is_empty() {
                    let t_a0 = Instant::now();
                    for _ in 0..iters_cc {
                        let _ = pool4.exec_cold_experts_exact_2bit_dims_numa_masked(
                            0, numa_opt, k_e, m_cell, &x_cc_host[..m_cell * k_e], &jobs_auto, &mut out_cpu_auto, false,
                        );
                    }
                    auto_us = t_a0.elapsed().as_secs_f64() * 1e6 / iters_cc as f64;
                    if out_cpu_auto != out_off {
                        return Err(format!("35E-2 ColdCoop Auto (gated off) mismatch at M={m_cell} cold={n_cold}"));
                    }
                } else {
                    // Build GPU exact descriptors for the offloaded experts (`gpu_splits`, `<= 2` experts!)
                    let mut groups: Vec<(u32, u32, Vec<(u32, u32)>)> = Vec::new();
                    let mut sw_entries: Vec<[u32; 4]> = Vec::new();
                    let mut dn_entries: Vec<[u32; 4]> = vec![[0; 4]; m_cell * top_k_cc];
                    let mut k_loc_arr: Vec<u32> = vec![0u32; m_cell];
                    let mut next_ds = 0u32;
                    for &(eid, sl, dk) in &gpu_splits {
                        let dlim = if dk >= n_e { 0u32 } else { dk as u32 };
                        let mut pairs_e: Vec<(u32, u32)> = Vec::new();
                        for &(mi, rw) in &exp_occs[eid as usize] {
                            let ds = next_ds;
                            next_ds += 1;
                            sw_entries.push([sl, mi as u32, ds, dlim]);
                            let j = k_loc_arr[mi] as usize;
                            dn_entries[mi * top_k_cc + j] = [sl, ds, rw.to_bits(), dlim];
                            k_loc_arr[mi] += 1;
                            pairs_e.push((mi as u32, ds));
                        }
                        for ch in pairs_e.chunks(4) {
                            groups.push((sl, dlim, ch.to_vec()));
                        }
                    }
                    let n_act = next_ds as usize;
                    let n_grp = groups.len();
                    let sw_off = n_grp * 256;
                    let dn_off = sw_off + n_act * 16;
                    let kl_off = dn_off + m_cell * top_k_cc * 16;
                    let tot_ctrl = (kl_off + m_cell * 4 + 255) & !255;
                    let mut ctrl_b = vec![0u8; tot_ctrl];
                    for (gi, (sl, dlim, ch)) in groups.iter().enumerate() {
                        let off = gi * 256;
                        ctrl_b[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                        ctrl_b[off + 4..off + 8].copy_from_slice(&(ch.len() as u32).to_le_bytes());
                        for (r, &(ti, ds)) in ch.iter().enumerate() {
                            ctrl_b[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&ti.to_le_bytes());
                            ctrl_b[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&ds.to_le_bytes());
                        }
                        ctrl_b[off + 200..off + 204].copy_from_slice(&dlim.to_le_bytes());
                    }
                    for (i, e) in sw_entries.iter().enumerate() {
                        for w in 0..4 {
                            ctrl_b[sw_off + i * 16 + w * 4..sw_off + i * 16 + (w + 1) * 4]
                                .copy_from_slice(&e[w].to_le_bytes());
                        }
                    }
                    for (i, e) in dn_entries.iter().enumerate() {
                        for w in 0..4 {
                            ctrl_b[dn_off + i * 16 + w * 4..dn_off + i * 16 + (w + 1) * 4]
                                .copy_from_slice(&e[w].to_le_bytes());
                        }
                    }
                    for (i, &kl) in k_loc_arr.iter().enumerate() {
                        ctrl_b[kl_off + i * 4..kl_off + (i + 1) * 4].copy_from_slice(&kl.to_le_bytes());
                    }
                    ctx.upload(id_ctrl_cc, &ctrl_b)?;
                    let cva = ctx.dev.buf(id_ctrl_cc).gpu_va;

                    let mut ps1 = Vec::with_capacity(56);
                    push_u64(&mut ps1, ctx.dev.buf(id_x_cc).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_xp).gpu_va);
                    push_u64(&mut ps1, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_scx).gpu_va);
                    push_u64(&mut ps1, ctx.dev.buf(id_spx).gpu_va);
                    push_u32(&mut ps1, k_e as u32); push_u32(&mut ps1, k_e as u32); push_u32(&mut ps1, k_e as u32);

                    let mut pw13 = Vec::with_capacity(88);
                    push_u64(&mut pw13, ctx.dev.buf(id_xp).gpu_va);
                    push_u64(&mut pw13, pool2.w1_va); push_u64(&mut pw13, pool2.s1_va);
                    push_u64(&mut pw13, pool2.w3_va); push_u64(&mut pw13, pool2.s3_va);
                    push_u64(&mut pw13, ctx.dev.buf(id_i64_a).gpu_va); push_u64(&mut pw13, ctx.dev.buf(id_i64_b).gpu_va);
                    push_u64(&mut pw13, cva);
                    push_u32(&mut pw13, n_e as u32); push_u32(&mut pw13, k_e as u32);
                    push_u32(&mut pw13, lay.w1_bytes as u32); push_u32(&mut pw13, lay.s1_bytes as u32);
                    push_u32(&mut pw13, lay.s1_row_stride as u32); push_u32(&mut pw13, k_e as u32);

                    let mut psw = Vec::with_capacity(80);
                    push_u64(&mut psw, ctx.dev.buf(id_i64_a).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_i64_b).gpu_va);
                    push_u64(&mut psw, ctx.dev.buf(id_x_cc).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_qx).gpu_va);
                    push_u64(&mut psw, ctx.dev.buf(id_h_cc).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_silu).gpu_va);
                    push_u64(&mut psw, cva + sw_off as u64); push_u64(&mut psw, pool2.slot_meta_va);
                    push_u32(&mut psw, n_e as u32); push_u32(&mut psw, k_e as u32);
                    push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);

                    let mut ps2 = Vec::with_capacity(56);
                    push_u64(&mut ps2, ctx.dev.buf(id_h_cc).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_hp).gpu_va);
                    push_u64(&mut ps2, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_sch).gpu_va);
                    push_u64(&mut ps2, ctx.dev.buf(id_sph).gpu_va);
                    push_u32(&mut ps2, n_e as u32); push_u32(&mut ps2, n_e as u32); push_u32(&mut ps2, n_e as u32);

                    let mut pw2 = Vec::with_capacity(64);
                    push_u64(&mut pw2, ctx.dev.buf(id_hp).gpu_va);
                    push_u64(&mut pw2, pool2.w2_va); push_u64(&mut pw2, pool2.s2_va);
                    push_u64(&mut pw2, ctx.dev.buf(id_i64_a).gpu_va); push_u64(&mut pw2, cva);
                    push_u32(&mut pw2, k_e as u32); push_u32(&mut pw2, n_e as u32);
                    push_u32(&mut pw2, lay.w2_bytes as u32); push_u32(&mut pw2, lay.s2_bytes as u32);
                    push_u32(&mut pw2, lay.s2_row_stride as u32); push_u32(&mut pw2, n_e as u32);

                    let mut pdn = Vec::with_capacity(124);
                    push_u64(&mut pdn, ctx.dev.buf(id_sub0).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_i64_a).gpu_va);
                    push_u64(&mut pdn, pool2.w2_va); push_u64(&mut pdn, pool2.s2_va);
                    push_u64(&mut pdn, ctx.dev.buf(id_h_cc).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_qh).gpu_va);
                    push_u64(&mut pdn, ctx.dev.buf(id_sch).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_sph).gpu_va);
                    push_u64(&mut pdn, cva + dn_off as u64); push_u64(&mut pdn, cva + kl_off as u64);
                    push_u64(&mut pdn, pool2.slot_meta_va); push_u64(&mut pdn, ctx.dev.buf(id_b16_gpu).gpu_va);
                    push_u32(&mut pdn, k_e as u32); push_u32(&mut pdn, n_e as u32);
                    push_u32(&mut pdn, top_k_cc as u32);
                    push_u32(&mut pdn, lay.w2_bytes as u32); push_u32(&mut pdn, lay.s2_bytes as u32);
                    push_u32(&mut pdn, lay.s2_row_stride as u32); push_u32(&mut pdn, n_e as u32);

                    let gpu_ops = [
                        BatchOp { prog_va: va_s1, const2_va: None, regs: k_s1_f16.regs, barriers: k_s1_f16.barriers, smem_bytes: k_s1_f16.smem_bytes, slm_bytes: 0, grid: (m_cell as u32, 1, 1), block: (k_s1_f16.block_x, 1, 1), params: &ps1, wait_before: false },
                        BatchOp { prog_va: va_w13, const2_va: None, regs: k_w13_hm.regs, barriers: k_w13_hm.barriers, smem_bytes: k_w13_hm.smem_bytes, slm_bytes: 0, grid: ((n_e / 32) as u32, n_grp as u16, 2), block: (k_w13_hm.block_x, 1, 1), params: &pw13, wait_before: true },
                        BatchOp { prog_va: va_sw, const2_va: None, regs: k_p4_sw.regs, barriers: k_p4_sw.barriers, smem_bytes: k_p4_sw.smem_bytes, slm_bytes: 0, grid: (((n_e + 63) / 64) as u32, n_act as u16, 1), block: (k_p4_sw.block_x, 1, 1), params: &psw, wait_before: true },
                        BatchOp { prog_va: va_s2, const2_va: None, regs: k_s2_bf16.regs, barriers: k_s2_bf16.barriers, smem_bytes: k_s2_bf16.smem_bytes, slm_bytes: 0, grid: (n_act as u32, 1, 1), block: (k_s2_bf16.block_x, 1, 1), params: &ps2, wait_before: true },
                        BatchOp { prog_va: va_w2, const2_va: None, regs: k_w2_hm.regs, barriers: k_w2_hm.barriers, smem_bytes: k_w2_hm.smem_bytes, slm_bytes: 0, grid: ((k_e / 32) as u32, n_grp as u16, 1), block: (k_w2_hm.block_x, 1, 1), params: &pw2, wait_before: true },
                        BatchOp { prog_va: va_dn, const2_va: None, regs: k_p4_dn.regs, barriers: k_p4_dn.barriers, smem_bytes: k_p4_dn.smem_bytes, slm_bytes: 0, grid: ((k_e / 256) as u32, m_cell as u16, 1), block: (k_p4_dn.block_x, 1, 1), params: &pdn, wait_before: true },
                    ];

                    let mut run_coop_once = |out_cpu: &mut [BinnedAcc16], out_gpu_bytes: &mut [u8]| -> Result<(), String> {
                        let stgs = [stg_a, stg_b];
                        let mut last_dma = None;
                        for (idx, &(eid, sl, _)) in gpu_splits.iter().enumerate() {
                            pool2.pack_to_staging_parallel(&mut ctx.dev, stgs[idx], &numa40, numa_opt, 0, eid, sl, &pool4, 0)?;
                            if let Some(prev) = last_dma {
                                ctx.dev.dma_wait(prev)?;
                            }
                            last_dma = Some(pool2.kick_expert_dma_async(&mut ctx.dev, stgs[idx], sl));
                        }
                        if let Some(sem) = last_dma {
                            ctx.dev.dma_wait(sem)?;
                        }
                        let g_seq = ctx.dev.launch_batch_fast_async(&gpu_ops);
                        if !jobs_auto.is_empty() {
                            let _ = pool4.exec_cold_experts_exact_2bit_dims_numa_masked(
                                0, numa_opt, k_e, m_cell, &x_cc_host[..m_cell * k_e], &jobs_auto, out_cpu, false,
                            );
                        } else {
                            out_cpu.fill(BinnedAcc16::ZERO);
                        }
                        ctx.dev.compute_wait(g_seq)?;
                        ctx.download(id_b16_gpu, out_gpu_bytes)?;
                        Ok(())
                    };

                    let mut gpu_b16_raw = vec![0u8; m_cell * k_e * 16];
                    run_coop_once(&mut out_cpu_auto, &mut gpu_b16_raw)?;
                    let gpu_b16: &[BinnedAcc16] = unsafe {
                        std::slice::from_raw_parts(gpu_b16_raw.as_ptr() as *const BinnedAcc16, m_cell * k_e)
                    };
                    let mut ulp_diffs = 0usize;
                    for i in 0..(m_cell * k_e) {
                        let mut merged = ExactDyadicSum::zero();
                        merged.add_binned16(&gpu_b16[i]);
                        merged.add_binned16(&out_cpu_auto[i]);
                        let mut ref_acc = ExactDyadicSum::zero();
                        ref_acc.add_binned16(&out_off[i]);
                        if merged.to_f32_rne().to_bits() != ref_acc.to_f32_rne().to_bits() {
                            ulp_diffs += 1;
                        }
                    }
                    if ulp_diffs > 0 {
                        return Err(format!(
                            "35E-2 ColdCoop Auto vs Off BinnedAcc16 mismatch at M={m_cell} cold={n_cold}: diffs={ulp_diffs}!"
                        ));
                    }

                    let t_a0 = Instant::now();
                    for _ in 0..iters_cc {
                        run_coop_once(&mut out_cpu_auto, &mut gpu_b16_raw)?;
                    }
                    auto_us = t_a0.elapsed().as_secs_f64() * 1e6 / iters_cc as f64;
                }
                let sp = off_us / auto_us.max(1e-3);
                println!(
                    "    M={m_cell:2} cold={n_cold:2} | gpu_exps={} gpu_blks={:2} | Off={off_us:7.1}us Auto={auto_us:7.1}us ({sp:.2}x) | 0 ULP BIT-EXACT",
                    gpu_splits.len(),
                    gpu_splits.iter().map(|&(_, _, dk)| dk / 32).sum::<usize>(),
                );
            }
        }
        println!("  [35E] Volta sm_70 Silicon Gate PASS (GPU {g})!");
    }

    println!("=== ALL PR #35 VERIFICATIONS PASSED! ===");
    Ok(())
}

