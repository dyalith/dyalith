use super::*;
use std::collections::VecDeque;
use super::constants::{DSPARK_EXPERTS, EXACT_MOE_MAX_M, HIDDEN_DIM};
use super::cont_batch::{
    select_cont_slot_for_prompt_for_tenant, select_slot_for_prompt,
    select_slot_for_prompt_with_partial_lcp_for_tenant,
};
use super::rank_ctx::RankCtx;
use super::spec_tree::select_topk_bf16_hist;
use super::types::MetricsCounters;
use dyalith_config::maya_config::{HostRamInfo, MayaConfig, NATIVE_MAX_CONTEXT, ReasoningEffort, compute_resource_budget};
use dyalith_hal_nvrm::volta_dev::CardSummary;
use dyalith_kv::kv_store::{
    CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, CONT_BATCH_MAX_M, HEAD_DIM, INDEX_TOPK, KvWindowAnchor,
    MAX_SLOT_ANCHORS, WINDOW_RING_CAP, WINDOW_SIZE, push_window_anchor_bounded,
};


#[test]
fn test_select_topk_bf16_hist_matches_select_nth() {
    let mut s = 0x5EED_C0DE_1234_5678u64;
    let mut next_u16 = || -> u16 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 48) as u16
    };
    let mut ords = Vec::new();
    let mut eq_hi = Vec::new();
    let mut got = Vec::new();
    let cases: [(usize, usize, usize); 7] = [
        (300, 512, 0),      // lim <= topk
        (4096, 512, 0),     // random full BF16 range
        (8192, 512, 1),     // heavy ties across threshold
        (16384, 512, 2),    // -0.0 / +0.0 / subnormals / infs
        (65536, 512, 0),    // exact 64K boundary
        (131072, 512, 0),   // 128K (>65,536, previously fell back to Quickselect!)
        (131072, 512, 1),   // 128K heavy ties across u16 boundary!
    ];
    for (lim, topk, mode) in cases {
        let row: Vec<u16> = (0..lim)
            .map(|i| match mode {
                1 => 0x3F80 + ((next_u16() & 7) << 2),
                2 => match i % 7 {
                    0 => 0x8000, // -0.0
                    1 => 0x0000, // +0.0
                    2 => 0x7F80, // +inf
                    3 => 0xFF80, // -inf
                    _ => next_u16() & 0xBF80,
                },
                _ => next_u16(),
            })
            .collect();
        select_topk_bf16_hist(&row, topk, &mut ords, &mut eq_hi, &mut got);

        let mut keys: Vec<u64> = row
            .iter()
            .enumerate()
            .map(|(t, &raw_b)| {
                let b = if raw_b == 0x8000 { 0x0000 } else { raw_b };
                let ord: u16 = if (b & 0x8000) != 0 { !b } else { b ^ 0x8000 };
                ((ord as u64) << 32) | ((!(t as u64)) & 0xFFFF_FFFF)
            })
            .collect();
        if keys.len() > topk {
            keys.select_nth_unstable_by(topk, |a, b| b.cmp(a));
            keys.truncate(topk);
        }
        let mut want: Vec<usize> = keys.iter().map(|&k| ((!k) & 0xFFFF_FFFF) as usize).collect();
        want.sort_unstable();
        assert_eq!(got, want, "mismatch on lim={lim} mode={mode}");
    }
}

#[test]
fn test_compute_expert_ranges_homogeneous_and_heterogeneous() {
    let mk = |minor: u32, dev_id: u16| CardSummary {
        index: minor as usize,
        minor,
        gpu_id: minor,
        vendor_id: 0x10de,
        device_id: dev_id,
        pci_bus: 0,
        pci_slot: 0,
        fb_mib: 32768,
    };
    // Homogeneous 4x V100S -> exact [96, 96, 96, 96]
    let hom = vec![mk(0, 0x1DF6), mk(1, 0x1DF6), mk(2, 0x1DF6), mk(3, 0x1DF6)];
    let rh = compute_expert_ranges(&[0, 1, 2, 3], &hom, 384);
    assert_eq!(rh, vec![(0, 96), (96, 96), (192, 96), (288, 96)]);

    // Default uniform [96, 96, 96, 96] even on mixed fleet (so equal VRAM pools have balanced hit rates!)
    let het = vec![mk(0, 0x1DF0), mk(1, 0x1DF6), mk(2, 0x1DF6), mk(3, 0x1DF0)];
    let r_def = compute_expert_ranges_inner(&[0, 1, 2, 3], &het, 384, false);
    assert_eq!(r_def, vec![(0, 96), (96, 96), (192, 96), (288, 96)]);

    // Opt-in VOLTA_HETERO_EP=1 on mixed z8 fleet: GPU 0,3 = PG500-216 (1380 MHz), GPU 1,2 = V100S (1597 MHz) -> [88, 104, 104, 88]
    let r_het = compute_expert_ranges_inner(&[0, 1, 2, 3], &het, 384, true);
    assert_eq!(r_het, vec![(0, 88), (88, 104), (192, 104), (296, 88)]);
    assert_eq!(r_het.iter().map(|&(_, l)| l).sum::<usize>(), 384);
}

#[test]
fn test_spec_tree_meta_and_greedy_walk() {
    // Tree: root 0 -> trunk 1 -> 2 -> 3; alt branch off 1: 4 -> 5 -> 6; backup leaf off 0: 7
    // start_pos = 10 (even): depth 0=10(E), 1=11(O:p0), 2=12(E), 3=13(O:p1), 4=12(E), 5=13(O:p2), 6=14(E), 7=11(O:p3)
    let parent = vec![-1, 0, 1, 2, 1, 4, 5, 0];
    let tm = SpecTreeMeta::new(10, parent);
    assert_eq!(tm.depth, vec![0, 1, 2, 3, 2, 3, 4, 1]);
    assert_eq!(tm.r2_pair_idx, vec![None, Some(0), None, Some(1), None, Some(2), None, Some(3)]);
    assert_eq!(tm.r2_n_pairs, 4);
    assert_eq!(tm.ancestors_of(6), vec![0, 1, 4, 5, 6]);
    assert_eq!(tm.ancestors_of(7), vec![0, 7]);

    // Node tokens: 0=A, trunk=(1=B, 2=C, 3=D), alt=(4=X, 5=Y, 6=Z), leaf=(7=Q)
    let toks = vec![10, 20, 30, 40, 200, 210, 220, 77];
    // Backbone agrees with 0->1(20), then prefers alt 4(200)->5(210)->6(220)->next(999)!
    let targets = vec![20, 200, 99, 99, 210, 220, 999, 88];
    let (win, acc, nxt) = tm.walk_greedy(&toks, &targets);
    assert_eq!(win, vec![0, 1, 4, 5, 6]);
    assert_eq!(acc, vec![20, 200, 210, 220]);
    assert_eq!(nxt, 999);
    // Verify overwrite-safety invariant: win[d] >= d and r2_pair_idx[win[d]] >= k!
    let mut k = 0usize;
    for (d, &wn) in win.iter().enumerate() {
        assert!(wn >= d);
        if (10 + d) % 2 == 1 {
            assert!(tm.r2_pair_idx[wn].unwrap() >= k);
            k += 1;
        }
    }
    // Also test leaf win off root (0->7(77)->next(88))
    let targets2 = vec![77, 0, 0, 0, 0, 0, 0, 88];
    let (win2, acc2, nxt2) = tm.walk_greedy(&toks, &targets2);
    assert_eq!(win2, vec![0, 7]);
    assert_eq!(acc2, vec![77]);
    assert_eq!(nxt2, 88);
}

#[test]
fn test_select_slot_for_prompt_shared_system_prompt_no_thrash() {
    // Two parallel Hermes agents share a 12,000-token system+tools prefix, then diverge at user prompt!
    let sys: Vec<u32> = (100..12_100).collect();
    let mut agent_a_t0 = sys.clone();
    agent_a_t0.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]); // prompt_len = 12_010
    let mut agent_a_full = agent_a_t0.clone();
    agent_a_full.extend_from_slice(&[500, 501, 502, 503]); // generated reply

    let mut agent_b_t0 = sys.clone();
    agent_b_t0.extend_from_slice(&[91, 92, 93, 94, 95, 96, 97, 98, 99, 100]); // diverges at 12_000!

    // Slot 0 holds Agent A; Slot 1 is EMPTY -> Agent B MUST take empty Slot 1 (NEVER evict Slot 0!)
    let prefixes = vec![agent_a_full.clone(), Vec::new()];
    let plens = vec![agent_a_t0.len(), 0];
    let ticks = vec![1, 0];
    assert_eq!(select_slot_for_prompt(&agent_b_t0, &prefixes, &plens, &ticks), 1);

    // Now Slot 0 = Agent A, Slot 1 = Agent B -> Agent A Turn 1 continuation MUST stay on Slot 0,
    // and Agent B Turn 1 continuation MUST stay on Slot 1!
    let mut agent_b_full = agent_b_t0.clone();
    agent_b_full.extend_from_slice(&[600, 601, 602]);
    let prefixes2 = vec![agent_a_full.clone(), agent_b_full.clone()];
    let plens2 = vec![agent_a_t0.len(), agent_b_t0.len()];
    let ticks2 = vec![1, 2];

    let mut agent_a_t1 = agent_a_full.clone();
    agent_a_t1.extend_from_slice(&[700, 701]);
    assert_eq!(select_slot_for_prompt(&agent_a_t1, &prefixes2, &plens2, &ticks2), 0);

    // Even if Agent B stripped its `<think>` block (matching `agent_b_t0.len() - 1`), it STILL routes to Slot 1!
    let mut agent_b_t1_stripped = agent_b_t0[..agent_b_t0.len() - 1].to_vec();
    agent_b_t1_stripped.extend_from_slice(&[800, 801]);
    assert_eq!(select_slot_for_prompt(&agent_b_t1_stripped, &prefixes2, &plens2, &ticks2), 1);

    // Third unrelated conversation when both slots are full -> evicts LRU (Slot 0, tick=1 < tick=2)
    let mut agent_c_t0 = sys.clone();
    agent_c_t0.extend_from_slice(&[42, 43, 44, 45, 46, 47, 48, 49]);
    assert_eq!(select_slot_for_prompt(&agent_c_t0, &prefixes2, &plens2, &ticks2), 0);
}

#[test]
fn test_pr29_cost_aware_giant_slot_protection() {
    // Slot 0 holds a giant 280K Hermes session (oldest tick=1!);
    // Slots 1, 2, 3 hold small 2K–4K requests (ticks=2, 3, 4).
    let giant: Vec<u32> = (1..=280_000).collect();
    let small1: Vec<u32> = (1_000_000..1_002_000).collect();
    let small2: Vec<u32> = (2_000_000..2_004_000).collect();
    let small3: Vec<u32> = (3_000_000..3_003_000).collect();
    let prefixes = vec![giant.clone(), small1, small2, small3];
    let plens = vec![279_900, 1_900, 3_900, 2_900];
    let ticks = vec![1, 2, 3, 4];
    let brains = vec![None, None, None, None];

    // Incoming unrelated tiny 1.5K request MUST NEVER evict the 280K Slot 0 (even though tick=1 is oldest!);
    // it MUST evict oldest small Slot 1 (tick=2)!
    let incoming: Vec<u32> = (9_000_000..9_001_500).collect();
    let (sid, is_cont) = select_slot_for_prompt_cost_aware(&incoming, &prefixes, &plens, &ticks, &brains);
    assert!(!is_cont);
    assert_eq!(sid, 1, "cost-aware protection must evict small Slot 1 instead of giant 280K Slot 0");

    // If Slot 1 is a named brain and Slot 2 is unnamed small -> evict unnamed small Slot 2 first!
    let brains2 = vec![None, Some("ops".to_string()), None, None];
    let (sid2, _) = select_slot_for_prompt_cost_aware(&incoming, &prefixes, &plens, &ticks, &brains2);
    assert_eq!(sid2, 2);

    // If all 4 slots are >= 16K (Slot 0 = 280K tick=1, Slots 1..3 = 20K ticks=2..4) ->
    // evict medium-long Slot 1 (20K, tier 2) BEFORE ever touching giant 280K Slot 0 (tier 3)!
    let med1: Vec<u32> = (4_000_000..4_020_000).collect();
    let med2: Vec<u32> = (5_000_000..5_020_000).collect();
    let med3: Vec<u32> = (6_000_000..6_020_000).collect();
    let prefixes_med = vec![giant.clone(), med1, med2, med3];
    let plens_med = vec![279_900, 19_900, 19_900, 19_900];
    let (sid3, _) = select_slot_for_prompt_cost_aware(&incoming, &prefixes_med, &plens_med, &ticks, &brains);
    assert_eq!(sid3, 1, "must protect >=64K giant Slot 0 over 20K Slot 1");

    // Continuation of the 280K Hermes session ALWAYS pins to Slot 0!
    let mut giant_cont = giant;
    giant_cont.extend_from_slice(&[999_991, 999_992]);
    let (sid_cont, is_c) = select_slot_for_prompt_cost_aware(&giant_cont, &prefixes, &plens, &ticks, &brains);
    assert!(is_c);
    assert_eq!(sid_cont, 0);
}

#[test]
fn test_pr29_sliced_topk512_merge_bit_exact_250k() {
    // Verify choose_topk512_slices + merge_sliced_topk512_rows produces 100.000% bit-exact Top-512
    // across adversarial ties, -0.0/+0.0, causal reach masks, and 250K-scale loc_len=62,500!
    assert_eq!(choose_topk512_slices(4_096, 4), 1);
    assert_eq!(choose_topk512_slices(62_500, 4), 16);
    assert_eq!(choose_topk512_slices(262_144, 4), 20);
    assert_eq!(choose_topk512_slices(62_500, 128), 1);

    let cm = 3usize;
    let loc_len = 62_500usize;
    let tp = 4usize;
    let rank = 2usize;
    let start_pos = 249_995usize;
    let ratio = 1usize;
    let n_slices = choose_topk512_slices(loc_len, cm);
    let slice_len = (loc_len + n_slices - 1) / n_slices;

    let mut rng = 0x2929_DEAD_BEEF_CAFEu64;
    let mut next_u32 = || -> u32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    let mut scores = vec![0.0f32; cm * loc_len];
    for ri in 0..cm {
        for j in 0..loc_len {
            scores[ri * loc_len + j] = match (ri + j) % 19 {
                0 => -0.0f32,
                1 => 0.0f32,
                2 => 1.5f32, // heavy ties!
                _ => ((next_u32() as i32) as f32) * 1e-9,
            };
        }
    }

    // Reference single-pass Top-512 per row
    let mut ref_top: Vec<Vec<(u32, u32)>> = Vec::new();
    for ri in 0..cm {
        let reach = (start_pos + ri + 1) / ratio;
        let mut cands: Vec<(u32, f32)> = (0..loc_len)
            .filter_map(|j| {
                let g = (j * tp + rank) as u32;
                if (g as usize) < reach { Some((g, scores[ri * loc_len + j])) } else { None }
            })
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(INDEX_TOPK);
        let mut sorted_ids: Vec<(u32, u32)> = cands.into_iter().map(|(g, s)| (g, s.to_bits())).collect();
        sorted_ids.sort_unstable();
        ref_top.push(sorted_ids);
    }

    // Simulate `n_slices` GPU Top-512 slices -> merge_sliced_topk512_rows
    let pair_floats = INDEX_TOPK * 2;
    let mut sliced_out = vec![0.0f32; n_slices * cm * pair_floats];
    for s in 0..n_slices {
        let j0 = s * slice_len;
        let len_s = (loc_len - j0).min(slice_len);
        for ri in 0..cm {
            let reach = (start_pos + ri + 1) / ratio;
            let mut cands: Vec<(u32, f32)> = (0..len_s)
                .filter_map(|jr| {
                    let g = ((j0 + jr) * tp + rank) as u32;
                    if (g as usize) < reach { Some((g, scores[ri * loc_len + j0 + jr])) } else { None }
                })
                .collect();
            if cands.len() > INDEX_TOPK {
                cands.select_nth_unstable_by(INDEX_TOPK, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                cands.truncate(INDEX_TOPK);
            }
            let base = (s * cm + ri) * pair_floats;
            for i in 0..INDEX_TOPK {
                if i < cands.len() {
                    sliced_out[base + 2 * i] = f32::from_bits(cands[i].0);
                    sliced_out[base + 2 * i + 1] = cands[i].1;
                } else {
                    sliced_out[base + 2 * i] = f32::from_bits(u32::MAX);
                    sliced_out[base + 2 * i + 1] = f32::NEG_INFINITY;
                }
            }
        }
    }
    let mut merged = vec![0.0f32; cm * pair_floats];
    merge_sliced_topk512_rows(&sliced_out, &mut merged, cm, n_slices);

    for ri in 0..cm {
        let mut got: Vec<(u32, u32)> = (0..INDEX_TOPK)
            .filter_map(|i| {
                let g = merged[ri * pair_floats + 2 * i].to_bits();
                if g != u32::MAX {
                    Some((g, merged[ri * pair_floats + 2 * i + 1].to_bits()))
                } else {
                    None
                }
            })
            .collect();
        got.sort_unstable();
        assert_eq!(got, ref_top[ri], "sliced Top-512 mismatch on row {ri}!");
    }
}

#[test]
fn test_pr29_adaptive_dspark_clamping_and_prefill_schedule() {
    // 1. Adaptive DSpark clamping across acceptance regimes
    let (d_low, ch_low, cut_low) = resolve_adaptive_dspark_limits(2.0, 0.88, 3.35, 3, 200, 1000, true, 0.0);
    assert_eq!(d_low, 1);
    assert!(!ch_low);
    assert!(cut_low >= 0.30);

    let (d_200k, ch_200k, cut_200k) = resolve_adaptive_dspark_limits(2.48, 0.88, 3.35, 3, 200, 1000, true, 0.0);
    assert_eq!(d_200k, 2, "200K+ ema_acc=2.48 must clamp max_drafts=2 (M=3)");
    assert!(!ch_200k);
    assert!(cut_200k >= 0.25);

    let (d_mid, ch_mid, cut_mid) = resolve_adaptive_dspark_limits(3.10, 0.88, 3.35, 3, 200, 1000, true, 0.0);
    assert_eq!(d_mid, 3);
    assert!(!ch_mid);
    assert_eq!(cut_mid, 0.0);

    let (d_hi, ch_hi, cut_hi) = resolve_adaptive_dspark_limits(4.40, 0.88, 3.35, 3, 200, 1000, true, 0.0);
    assert_eq!(d_hi, 15);
    assert!(ch_hi);
    assert_eq!(cut_hi, 0.0);

    // 2. Medium-long prefill schedule (`1.6K..8K` gap closed, `<= 1,536` untouched!)
    let (m1, tl1, me1, tb1, dn1) = resolve_prefill_2bit_schedule(1_024, false, true, 32, false);
    assert!(m1 && tl1 == 8 && me1 == 93 && tb1 == 341 && dn1 == 32);

    for &c in &[2_100usize, 3_500, 5_800, 8_192] {
        let (m2, tl2, me2, tb2, dn2) = resolve_prefill_2bit_schedule(c, false, true, 32, false);
        assert!(m2, "C={c} must keep pf_2bit_med_cpu active!");
        assert!((8..=24).contains(&tl2));
        assert!((80..=140).contains(&me2));
        assert!((440..=1_152).contains(&tb2));
        assert_eq!(dn2, 48, "C={c} must widen default direct_max_n to 48");
    }
    // Explicit env override respected!
    let (_, _, _, _, dn_env) = resolve_prefill_2bit_schedule(4_096, false, true, 24, true);
    assert_eq!(dn_env, 24);
    // Above 8,192 -> large prefill HMMA mode
    let (m_big, tl_big, _, _, _) = resolve_prefill_2bit_schedule(12_288, false, true, 32, false);
    assert!(!m_big && tl_big == 64);
}

#[test]
fn test_pr29_abort_metrics_protection_and_recent_requests_ring_buffer() {
    let mut mc = MetricsCounters::default();
    mc.slot_positions = vec![0; 4];
    mc.active_requests = 1;
    let good = GenerateStats {
        prompt_tokens: 2048,
        completion_tokens: 120,
        reasoning_tokens: 40,
        prefill_ms: 1500.0,
        decode_ms: 2000.0,
        ttft_ms: 1510.0,
        prefill_tok_s: 1365.3,
        decode_tok_s: 60.0,
        dspark_steps: 28,
        dspark_avg_accept: 4.29,
        prompt_lookup_hits: 0,
        suffix_hits: 0,
        copy_draft_tok: 0,
        lru_hit_rate: 0.91,
        cpu_offload_rate: 0.09,
        dma_miss_rate: 0.0,
        avg_cold_experts_per_layer: 1.8,
        numa_hugepage_experts: true,
        lru_resident: 5596,
        lru_capacity: 5596,
        expert_dma_ms_per_tok: 0.0,
        engram_ms_per_tok: 0.1,
        allreduce_ms_per_tok: 0.2,
        attn_ms_per_step: 5.0,
        moe_ms_per_step: 20.0,
        head_ms_per_step: 1.0,
        draft_ms_per_step: 2.0,
        seed_ms_per_step: 0.5,
        finish_reason: "stop".to_string(),
        reasoning_text: "secret thought".to_string(),
        content_text: "secret answer".to_string(),
        full_text: "secret".to_string(),
        generated_ids: vec![1; 120],
        slot_id: 2,
        ablate_active: false,
        focus_active: false,
        think_loop_guard_triggered: false,
        prefix_reused_tokens: 0,
        shadow_restore_ms: 82.5,
        sys_prefix_restore_ms: 2.8,
        lcp_pos: 0,
        rewind_from: 0,
        committed_len: 2168,
        temperature: 1.0,
        coupled: true,
        reasoning_effort: ReasoningEffort::Low,
        shield_summary: Default::default(),
    };
    mc.record_completion(Ok(&good));
    assert_eq!(mc.aborted_requests, 0);
    assert!((mc.last_decode_tok_s - 60.0).abs() < 1e-6);
    assert!((mc.last_prefill_tok_s - 1365.3).abs() < 1e-6);
    assert!((mc.last_dspark_avg_accept - 4.29).abs() < 1e-6);
    assert_eq!(mc.slot_positions[2], 2168);

    // Cancelled 0-token request MUST increment `aborted_requests` and NEVER clobber `last_*`!
    mc.active_requests = 1;
    let mut aborted = good.clone();
    aborted.completion_tokens = 0;
    aborted.decode_tok_s = 0.0;
    aborted.prefill_tok_s = 0.0;
    aborted.ttft_ms = 50.0;
    aborted.dspark_steps = 0;
    aborted.dspark_avg_accept = 0.0;
    aborted.avg_cold_experts_per_layer = 0.0;
    aborted.finish_reason = "cancelled".to_string();
    mc.record_completion(Ok(&aborted));
    assert_eq!(mc.aborted_requests, 1);
    assert!((mc.last_decode_tok_s - 60.0).abs() < 1e-6, "abort clobbered last_decode_tok_s!");
    assert!((mc.last_prefill_tok_s - 1365.3).abs() < 1e-6, "abort clobbered last_prefill_tok_s!");
    assert!((mc.last_ttft_ms - 1510.0).abs() < 1e-6, "abort clobbered last_ttft_ms!");
    assert!((mc.last_dspark_avg_accept - 4.29).abs() < 1e-6, "abort clobbered last_dspark_avg_accept!");
    assert!((mc.avg_cold_experts_per_layer - 1.8).abs() < 1e-6, "abort clobbered avg_cold!");

    // RecentRequestEntry ring buffer: strictly capped at 64 entries, ZERO prompt/response text!
    let mut ring = VecDeque::new();
    for i in 1..=80u64 {
        let e = RecentRequestEntry::from_stats(i, &good);
        let j = e.to_json();
        assert!(!j.contains("secret"), "recent_requests JSON must NEVER leak prompt/output text!");
        assert!(j.contains("\"shadow_restore_ms\":82.50"));
        assert!(j.contains("\"think_tok\":40"));
        assert!(j.contains("\"reasoning_effort\":\"low\""));
        assert!(j.contains("\"reasoning_budget\":50"));
        let log_l = e.format_log_line();
        assert!(log_l.contains("think_tok=40"), "missing think_tok in {log_l}");
        assert!(log_l.contains("effort=low(50)"), "missing effort in {log_l}");
        push_recent_request(&mut ring, e);
    }
    assert_eq!(ring.len(), RECENT_REQUESTS_CAP);
    assert_eq!(ring.front().unwrap().req_id, 17);
    assert_eq!(ring.back().unwrap().req_id, 80);
}

#[test]
fn test_pr30_p0_fatal_classifier_and_prefill_short_followup_ced_bounds() {
    // OBS-14 fatal GPU error classifier
    assert!(is_fatal_gpu_error("GPU semaphore timeout (off=0xa0, expected=5638285, got=5638284)"));
    assert!(is_fatal_gpu_error("NVRM: Xid (PCI:0000:99:00): 31, MMU Fault"));
    assert!(is_fatal_gpu_error("compute_wait L42 R3 m=10 exact=false"));
    assert!(!is_fatal_gpu_error("prompt (9999999 tokens) exceeds active GPU KV bank capacity"));
    assert!(!is_fatal_gpu_error("empty prompt"));

    // Pillar 3B short follow-up schedule: warm <=60..80 avoids superchunk, uses m<=16!
    assert_eq!(resolve_short_followup_prefill_plan(48, 50, 393_000, true, true, true, 64), (false, 16));
    assert_eq!(resolve_short_followup_prefill_plan(72, 74, 393_000, true, true, true, 64), (false, 16));
    assert_eq!(resolve_short_followup_prefill_plan(128, 130, 393_000, true, true, true, 64), (true, 128));
    assert_eq!(resolve_short_followup_prefill_plan(80, 80, 0, true, true, true, 64), (true, 80));

    // Pillar 2 + 3A CED bounds: NEVER skip layers before pending `sys_cap_pos`!
    let (cs, ce) = resolve_ced_prefill_bounds(0, 2_400, 65_534, CED_DECODER_TAIL_MIN, true, true, true, 40);
    assert_eq!(cs, 2_400);
    assert!(ce > cs && (ce - cs) % 64 == 0);
    assert!(65_534 - ce >= CED_DECODER_TAIL_MIN);
    // Short prompt with sys_cap -> no CED skip
    assert_eq!(resolve_ced_prefill_bounds(0, 2_400, 4_000, CED_DECODER_TAIL_MIN, true, true, true, 40), (0, 0));
}

#[test]
fn test_pr31_exact_kv_rewind_planner_and_obs16_slot_protection() {
    let mk_anchor = |p: usize| KvWindowAnchor::full(p, vec![0xAA; 16], Default::default());
    // 1. Bounded uniform anchor thinning (`60` turns -> capped at `MAX_SLOT_ANCHORS = 32`, keeps first & last!)
    let mut anchors: Vec<KvWindowAnchor> = Vec::new();
    for t in 1..=60usize {
        push_window_anchor_bounded(&mut anchors, mk_anchor(t * 8_192), MAX_SLOT_ANCHORS);
    }
    assert_eq!(anchors.len(), MAX_SLOT_ANCHORS);
    assert_eq!(anchors.first().unwrap().pos, 8_192);
    assert_eq!(anchors.last().unwrap().pos, 60 * 8_192);
    assert!(anchors.windows(2).all(|w| w[0].pos < w[1].pos));

    // 2. 3-tier exact KV rewind planner (`OBS-15(b)` + `OBS-16`):
    let slot_len = 475_422usize;
    let slot_toks: Vec<u32> = (0..slot_len as u32).map(|i| i + 100).collect();
    let ring_floor = slot_len - WINDOW_RING_CAP; // 474_398

    // (a) Exact full continuation (`475,422 + 121` tool result) -> `ExactFull(475_422)`!
    let mut p_full = slot_toks.clone();
    p_full.extend_from_slice(&[999_001; 121]);
    let (plan, lcp) = plan_exact_kv_rewind(&p_full, &slot_toks, slot_len, ring_floor, 468_250, &slot_toks[..468_250], &anchors, 1_048_576);
    assert_eq!(plan, KvRewindPlan::ExactFull(slot_len));
    assert_eq!(lcp, slot_len);

    // (b) Tail diverges by 31 tokens (`lcp = 475,391`) -> even-aligned `RingIntact(475_390)` (0 ms, 0 upload!)
    let mut p_tail = slot_toks[..475_391].to_vec();
    p_tail.extend_from_slice(&[888_001; 64]);
    let (plan_r, lcp_r) = plan_exact_kv_rewind(&p_tail, &slot_toks, slot_len, ring_floor, 468_250, &slot_toks[..468_250], &anchors, 1_048_576);
    assert_eq!(plan_r, KvRewindPlan::RingIntact(475_390));
    assert_eq!(plan_r.target_pos() % 2, 0);
    assert_eq!(lcp_r, 475_391);

    // (c) Ring-floor CED protection: if `window_ring_floor` is `475_350`, `475_390 - 128 < 475_350` -> MUST NOT use RingIntact!
    let (plan_ced, _) = plan_exact_kv_rewind(&p_tail, &slot_toks, slot_len, 475_350, 468_250, &slot_toks[..468_250], &anchors, 1_048_576);
    assert!(matches!(plan_ced, KvRewindPlan::AnchorRestore { .. } | KvRewindPlan::PrefillCheckpoint(468_250)));
    assert!(plan_ced.target_pos() >= 468_250);

    // (d) Deep compaction (`#75 495K -> #76 441K`, `lcp = 438_000`) -> `AnchorRestore` near 438K!
    let mut p_cmp = slot_toks[..438_000].to_vec();
    p_cmp.extend_from_slice(&[777_001; 3_558]);
    let (plan_c, lcp_c) = plan_exact_kv_rewind(&p_cmp, &slot_toks, slot_len, ring_floor, 468_250, &slot_toks[..468_250], &anchors, 1_048_576);
    assert_eq!(lcp_c, 438_000);
    match plan_c {
        KvRewindPlan::AnchorRestore { pos, .. } => assert!(pos >= 400_000 && pos <= 438_000, "unexpected anchor pos={pos}"),
        other => panic!("expected AnchorRestore for 438K compaction, got {other:?}"),
    }

    // 3. OBS-16 slot selection + giant-slot protection + spill-before-rewind:
    let giant: Vec<u32> = (0..495_305u32).map(|i| i + 10).collect();
    let prefixes = vec![giant.clone(), Vec::new(), Vec::new(), Vec::new()];
    let plens = vec![495_000, 0, 0, 0];
    let ticks = vec![10, 0, 0, 0];
    let brains: Vec<Option<String>> = vec![None; 4];

    // (a) Compaction `495K -> 441K` (`lcp = 438K`, `sys_boundary = 737`) -> reuses slot 0 + spills 495K first!
    let mut q_comp = giant[..438_000].to_vec();
    q_comp.extend_from_slice(&[555_555; 3_558]);
    let (s_cmp, m_cmp) = select_slot_for_prompt_with_partial_lcp(&q_comp, 737, &prefixes, &plens, &ticks, &brains);
    assert_eq!(s_cmp, 0);
    assert_eq!(m_cmp, SlotSelectMatch::PartialLcp { lcp: 438_000, spill_before_rewind: true });

    // (b) Independent session sharing `5,000`-token `system + tools` header (`sys_boundary = 5,000`) -> MUST NOT hijack slot 0!
    let mut q_sys = giant[..5_000].to_vec();
    q_sys.extend_from_slice(&[666_666; 500]);
    let (s_sys, m_sys) = select_slot_for_prompt_with_partial_lcp(&q_sys, 5_000, &prefixes, &plens, &ticks, &brains);
    assert_eq!(s_sys, 1, "shared system header must use empty slot 1 + SystemPrefixCache, NOT hijack 495K slot 0!");
    assert_eq!(m_sys, SlotSelectMatch::ColdOrEvict);

    // (c) Tiny `6,000`-token branch on `495K` giant slot (`6K < 495K/4`) when empty slot 1 exists -> protects slot 0!
    let mut q_tiny = giant[..6_000].to_vec();
    q_tiny.extend_from_slice(&[444_444; 200]);
    let (s_tiny, m_tiny) = select_slot_for_prompt_with_partial_lcp(&q_tiny, 737, &prefixes, &plens, &ticks, &brains);
    assert_eq!(s_tiny, 1, "tiny 6K overlap must NOT truncate 495K slot 0 while empty slot 1 exists!");
    assert_eq!(m_tiny, SlotSelectMatch::ColdOrEvict);
}

#[test]
fn test_pr34_obs20_ced_aware_partial_lcp_rewind() {
    // Exact live z8 #44 scenario: slot 2 had cold CED prefill `[0..453K)` + decode up to `523,929`.
    // During `#4` cold CED prefill, `EncoderOnly20` anchors (`2.50 MiB` each) were saved every `65,536` tokens
    // across `[0..453K)`, while full 43L anchors only exist at `>= 456K`.
    let slot_len = 523_929usize;
    let slot_toks: Vec<u32> = (0..slot_len as u32).map(|i| i + 10).collect();
    let mut anchors = Vec::new();
    for k in 1..=6usize {
        anchors.push(KvWindowAnchor::encoder_only(
            k * 65_536,
            CED_DECODER_START_LAYER as u8,
            vec![0xE2; 20 * WINDOW_SIZE * HEAD_DIM * 2],
            Default::default(),
        ));
    }
    anchors.push(KvWindowAnchor::full(456_339, vec![0xF4; 43 * 64], Default::default()));
    anchors.push(KvWindowAnchor::full(512_000, vec![0xF4; 43 * 64], Default::default()));

    // Compaction `#44`: `487,664` tokens sharing `lcp = 290,438`!
    let mut p_44 = slot_toks[..290_438].to_vec();
    p_44.extend_from_slice(&[999_999; 487_664 - 290_438]);
    let (plan, lcp) = plan_exact_kv_rewind_with_ced(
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
    assert_eq!(lcp, 290_438);
    assert_eq!(
        plan,
        KvRewindPlan::CedEncoderAnchorRestore { anchor_idx: 3, pos: 262_144 },
        "OBS-20 must reuse 262,144 (53.8% of 487K!) via 20L encoder anchor instead of ColdReset!"
    );

    // Safety gate 1: if `total_p - pos < CED_DECODER_TAIL_MIN`, MUST NOT pick the 262,144 encoder anchor
    // (must step down to 196,608 so full 2,668-token L20..39 SWA warmup runs bit-exactly!).
    let mut p_tight = slot_toks[..262_500].to_vec();
    p_tight.extend_from_slice(&[888_888; 500]); // total_p = 263,000 -> only 856 tok after 262,144 (< 2,668!)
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
    assert_eq!(
        plan_tight,
        KvRewindPlan::CedEncoderAnchorRestore { anchor_idx: 2, pos: 196_608 }
    );

    // Safety gate 2: if `ced_skip_allowed == false`, MUST NOT pick an `EncoderOnly20` anchor!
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
    assert_eq!(plan_noced, KvRewindPlan::ColdReset);
}

#[test]
fn test_pr34_q2_dspark_cache_and_obs21_vram_only_mask() {
    // 1. `"VTQ2DSP1"` deterministic cache key + encode/decode roundtrip + tamper/mtime rejection!
    let sh_a = vec![
        ("model-00046-of-00048.safetensors".to_string(), 9_000_000_000, 1_740_000_000),
        ("model-00045-of-00048.safetensors".to_string(), 8_500_000_000, 1_740_000_000),
    ];
    let sh_a_rev = vec![sh_a[1].clone(), sh_a[0].clone()];
    let k1 = compute_q2_dspark_cache_key(&sh_a, 1, 4, [96, 64, 32]);
    let k2 = compute_q2_dspark_cache_key(&sh_a_rev, 1, 4, [96, 64, 32]);
    assert_eq!(k1, k2, "cache key must be shard-order invariant");
    let sh_mtime_changed = vec![
        ("model-00046-of-00048.safetensors".to_string(), 9_000_000_000, 1_740_000_001),
        ("model-00045-of-00048.safetensors".to_string(), 8_500_000_000, 1_740_000_000),
    ];
    assert_ne!(k1, compute_q2_dspark_cache_key(&sh_mtime_changed, 1, 4, [96, 64, 32]));
    assert_ne!(k1, compute_q2_dspark_cache_key(&sh_a, 2, 4, [96, 64, 32]));
    assert_ne!(k1, compute_q2_dspark_cache_key(&sh_a, 1, 4, [128, 128, 128]));

    let (w1, s1, w2, s2) = (64usize, 16usize, 64usize, 16usize);
    let mk_stage = |eids: Vec<u16>, seed: u8| Q2DsparkStageBlob {
        qw1: vec![seed ^ 0x11; eids.len() * w1],
        qs1: vec![seed ^ 0x22; eids.len() * s1],
        qw3: vec![seed ^ 0x33; eids.len() * w1],
        qs3: vec![seed ^ 0x44; eids.len() * s1],
        qw2: vec![seed ^ 0x55; eids.len() * w2],
        qs2: vec![seed ^ 0x66; eids.len() * s2],
        hot_eids: eids,
    };
    let stages = [
        mk_stage(vec![0, 2, 5], 0xA1),
        mk_stage(vec![1, 4], 0xB2),
        mk_stage(vec![3], 0xC3),
    ];
    let expected_eids = [vec![0, 2, 5], vec![1, 4], vec![3]];
    let wire = encode_q2_dspark_cache(1, 4, &stages);
    let dec = decode_q2_dspark_cache_verified(&wire, 1, 4, &expected_eids, w1, s1, w2, s2)
        .expect("valid VTQ2DSP1 decode");
    assert_eq!(dec, stages);

    // Single-bit payload corruption -> SHA-256 mismatch!
    let mut tampered = wire.clone();
    tampered[Q2_DSPARK_CACHE_HEADER_BYTES + 10] ^= 0x01;
    assert!(decode_q2_dspark_cache_verified(&tampered, 1, 4, &expected_eids, w1, s1, w2, s2).is_err());

    // Rank mismatch -> rejected!
    assert!(decode_q2_dspark_cache_verified(&wire, 0, 4, &expected_eids, w1, s1, w2, s2).is_err());

    // Hot-EID mismatch -> rejected!
    let bad_eids = [vec![0, 2, 6], vec![1, 4], vec![3]];
    assert!(decode_q2_dspark_cache_verified(&wire, 1, 4, &bad_eids, w1, s1, w2, s2).is_err());

    // 2. OBS-21 VRAM-only router bias mask: non-resident experts get `-1e9`, resident stay 0-ULP intact!
    let mut bias = vec![0.125f32; DSPARK_EXPERTS];
    let mut is_hot = vec![false; DSPARK_EXPERTS];
    for i in (0..DSPARK_EXPERTS).step_by(4) {
        is_hot[i] = true; // 32 resident experts (matches stage-2 schedule!)
    }
    mask_dspark_gate_bias_for_vram_only(&mut bias, &is_hot);
    for i in 0..DSPARK_EXPERTS {
        if is_hot[i] {
            assert_eq!(bias[i].to_bits(), 0.125f32.to_bits());
        } else {
            assert_eq!(bias[i], -1.0e9f32);
        }
    }
}

#[test]
fn test_pr34_cont_batch_planner_interleaving_and_z8_budget() {
    // 1. Fair bounded row budgets across B=1..4 (`sum <= CONT_BATCH_MAX_M = 24 <= EXACT_MOE_MAX_M = 32`)!
    assert_eq!(compute_cont_batch_row_budgets(&[5], 24), vec![6]);
    assert_eq!(compute_cont_batch_row_budgets(&[5, 5], 24), vec![6, 6]);
    let b4 = compute_cont_batch_row_budgets(&[5, 5, 5, 5], 24);
    assert_eq!(b4, vec![6, 6, 6, 6]);
    assert!(b4.iter().sum::<usize>() <= EXACT_MOE_MAX_M);
    let b4_tight = compute_cont_batch_row_budgets(&[5, 5, 5, 5], 12);
    assert_eq!(b4_tight, vec![3, 3, 3, 3]);

    // 2. Live continuous-batch scheduler: pin 510K primary slot 0, admit 3 concurrent slots (B=4!),
    //    verify disjoint aligned KV regions, Sarathi piggyback prefill (0 decode freeze!), and 2:1 interleaving!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    let r0 = pl.pin_primary(0, 510_000, 510_000, 512, true).expect("pin slot 0");
    assert_eq!((r0.live_ring_idx, r0.base_pos), (0, 0));
    let r1 = pl.try_admit(1, 128, 256).expect("admit slot 1");
    let r2 = pl.try_admit(2, 64, 256).expect("admit slot 2");
    let r3 = pl.try_admit(3, 96, 256).expect("admit slot 3");
    assert_eq!((r1.live_ring_idx, r2.live_ring_idx, r3.live_ring_idx), (1, 2, 3));
    assert!(pl.partitioner.verify_disjoint());
    assert_eq!(pl.active.len(), 4);

    // Slot 0 is decoding while Slot 1..3 are prefilling -> Sarathi piggybacks Slot 1's prefill inside
    // the VERY SAME shared MoE pass (`total_m <= 32`) with ZERO decode stall for Slot 0!
    match pl.plan_next_step(&[(0, 5)]) {
        ContBatchStepPlan::SharedStep {
            decode_slots,
            piggyback_prefill,
            total_m,
        } => {
            assert_eq!(decode_slots, vec![(0, 6)]);
            assert_eq!(piggyback_prefill, Some((1, 26))); // 6 + 26 = 32 == EXACT_MOE_MAX_M!
            assert_eq!(total_m, EXACT_MOE_MAX_M);
        }
        other => panic!("expected SharedStep with Sarathi piggyback, got {other:?}"),
    }

    // Now mark Slot 1..3 prefill done -> ALL 4 slots share ONE 24-row decode MoE pass!
    for s in &mut pl.active {
        s.prefill_done = true;
        s.pos = s.prompt_len;
    }
    match pl.plan_next_step(&[(0, 5), (1, 5), (2, 5), (3, 5)]) {
        ContBatchStepPlan::SharedStep {
            decode_slots,
            piggyback_prefill,
            total_m,
        } => {
            assert_eq!(decode_slots.len(), 4);
            assert!(piggyback_prefill.is_none());
            assert_eq!(total_m, 24);
        }
        other => panic!("expected 4-slot SharedStep, got {other:?}"),
    }

    // Retire Slot 2 -> remaining 3 stay uninterrupted & ring 2 becomes reusable!
    pl.retire(2);
    assert_eq!(pl.active.len(), 3);
    let r_reused = pl.try_admit(2, 200, 128).expect("reuse freed slot 2");
    assert_eq!(r_reused.live_ring_idx, 2);
    assert!(pl.partitioner.verify_disjoint());

    // Verify `2:1` decode:prefill interleaving when primary ring 0 has a large 16K prefill while Slot 1 decodes!
    let mut pl2 = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    pl2.pin_primary(0, 16_384, 0, 256, false).expect("pin prefilling primary");
    pl2.try_admit(1, 64, 256).expect("admit decoding slot 1");
    pl2.active[1].prefill_done = true;
    pl2.active[1].pos = 64;
    assert!(matches!(pl2.plan_next_step(&[(1, 3)]), ContBatchStepPlan::SharedStep { .. }));
    assert!(matches!(pl2.plan_next_step(&[(1, 3)]), ContBatchStepPlan::SharedStep { .. }));
    match pl2.plan_next_step(&[(1, 3)]) {
        ContBatchStepPlan::PrefillChunk {
            slot_id,
            chunk_tokens,
            yielded_from_decode,
        } => {
            assert_eq!(slot_id, 0);
            assert_eq!(chunk_tokens, 4_096);
            assert!(yielded_from_decode);
        }
        other => panic!("expected 2:1 interleaved 4K PrefillChunk, got {other:?}"),
    }
    assert!(pl2.interleaved_yields >= 1);

    // 3. `z8` `sre-1m` (`4× V100S 32GB`, `parallel = 4` with 4 live GPU window rings!) preserves >= 6,300 exact slots/GPU!
    let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
    let mut cfg = MayaConfig::default();
    dyalith_config::maya_config::MayaPreset::Sre1m.apply(&mut cfg);
    assert_eq!(cfg.parallel, 4);
    let b = compute_resource_budget(&cfg, 32768, ram);
    assert!(b.vram_ok && b.ram_ok);
    assert!(
        b.resolved_expert_slots_per_gpu >= 6_300,
        "PR #34 B=4 live rings must preserve >= 6,300 exact MXFP4 slots/GPU on z8 sre-1m (got {})",
        b.resolved_expert_slots_per_gpu
    );
}

#[test]
fn test_pr40_obs27_obs28_obs29_cont_batch_secondary_prefill_and_ring_runs() {
    // 1. `OBS-27`: Secondary slot (`live_ring_idx = 1`, `base_pos > 0`) with large prompt `8,192` tokens
    //    alongside decoding `320K` slot 0 MUST NOT bloat decode with `piggyback_prefill` AND MUST yield
    //    bounded `4,096`-token `PrefillChunk`s (NOT 500x `31`-token micro-chunks)!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    let r0 = pl.pin_primary(2, 320_000, 320_000, 512, true).expect("pin primary slot 2");
    assert_eq!((r0.live_ring_idx, r0.base_pos), (0, 0));
    let r1 = pl.try_admit(0, 8_192, 512).expect("admit secondary slot 0");
    assert_eq!(r1.live_ring_idx, 1);
    assert!(r1.base_pos >= 320_000);

    // Two clean decode bursts with ZERO piggyback bloat (because 8,192 > 256!)
    for _ in 0..2 {
        match pl.plan_next_step(&[(2, 5)]) {
            ContBatchStepPlan::SharedStep { decode_slots, piggyback_prefill, total_m } => {
                assert_eq!(decode_slots, vec![(2, 6)]);
                assert!(piggyback_prefill.is_none(), "large prompt (>256) must NOT bloat decode via piggyback!");
                assert_eq!(total_m, 6);
            }
            other => panic!("expected clean SharedStep without piggyback, got {other:?}"),
        }
    }
    // Third step yields ONE bounded 4,096-token PrefillChunk on secondary slot 0 (`live_ring_idx = 1`)!
    match pl.plan_next_step(&[(2, 5)]) {
        ContBatchStepPlan::PrefillChunk { slot_id, chunk_tokens, yielded_from_decode } => {
            assert_eq!(slot_id, 0);
            assert_eq!(chunk_tokens, 4_096);
            assert!(yielded_from_decode);
        }
        other => panic!("OBS-27 FAILED: expected 4,096 PrefillChunk for secondary live_ring_idx=1, got {other:?}"),
    }

    // 2. Small delta (`pf_rem = 192 <= 256`) on secondary slot DOES use zero-freeze Sarathi piggyback!
    pl.active[1].pos = 8_000;
    match pl.plan_next_step(&[(2, 5)]) {
        ContBatchStepPlan::SharedStep { decode_slots, piggyback_prefill, total_m } => {
            assert_eq!(decode_slots, vec![(2, 6)]);
            assert_eq!(piggyback_prefill, Some((0, 26)));
            assert_eq!(total_m, EXACT_MOE_MAX_M);
        }
        other => panic!("expected Sarathi piggyback for small 192-tok delta, got {other:?}"),
    }

    // 3. Lone secondary slot (`dec_idxs.is_empty()`) also gets full 4,096 PrefillChunk (NOT 32!)
    pl.retire(2);
    pl.active[0].pos = 0;
    match pl.plan_next_step(&[]) {
        ContBatchStepPlan::PrefillChunk { slot_id, chunk_tokens, yielded_from_decode } => {
            assert_eq!(slot_id, 0);
            assert_eq!(chunk_tokens, 4_096);
            assert!(!yielded_from_decode);
        }
        other => panic!("expected 4,096 PrefillChunk for lone secondary slot, got {other:?}"),
    }

    // 4. `OBS-29` `B=2` shared decode utilizes full `CONT_BATCH_MAX_M = 24` (`[12, 12]`) with 11+ drafts!
    assert_eq!(compute_cont_batch_row_budgets(&[11, 11], CONT_BATCH_MAX_M), vec![12, 12]);
    assert_eq!(compute_cont_batch_row_budgets(&[5, 5], CONT_BATCH_MAX_M), vec![6, 6]);

    // 5. `OBS-28` canonical chronological ring runs map identically between 1024-ring and 256-ring!
    for &pos in &[1usize, 64, 128, 255, 256, 260, 1024, 1030, 21_102] {
        let mut seq_1024 = Vec::new();
        for &(st, cnt) in &RankCtx::live_window_ring_runs_cap(pos, 1024) {
            for off in 0..cnt { seq_1024.push((st + off) % 1024); }
        }
        let mut seq_256 = Vec::new();
        for &(st, cnt) in &RankCtx::live_window_ring_runs_cap(pos, 256) {
            for off in 0..cnt { seq_256.push((st + off) % 256); }
        }
        let win_len = pos.min(WINDOW_SIZE);
        let first = pos - win_len;
        assert_eq!(seq_1024.len(), win_len);
        assert_eq!(seq_256.len(), win_len);
        for i in 0..win_len {
            assert_eq!(seq_1024[i], (first + i) % 1024);
            assert_eq!(seq_256[i], (first + i) % 256);
        }
    }

    // 6. `OBS-27` + `PR #39` ring-aware topk bounds guard (`ring_cap = 256`)!
    assert!(validate_topk_indices_bounds_ring(&[0, 255, -1, 256, 511], 2, 256, Some(256)).is_ok());
    assert!(validate_topk_indices_bounds_ring(&[0, 256], 0, 256, None).is_err());
    assert!(validate_topk_indices_bounds_ring(&[0, 512], 2, 256, Some(256)).is_err());

    // 7. `OBS-30`: `ContBatch` abort/retire token reconstruction & non-fatal `save_brain` classification!
    assert!(!is_fatal_gpu_error("brain export slot 1 inconsistent token_ids len 0 != pos 211617"));
    let rec_mid_pf = super::engine::reconstruct_cont_committed_tokens(&[], &[10, 20, 30, 40], &[], 3);
    assert_eq!(rec_mid_pf, vec![10, 20, 30]);
    let rec_dec = super::engine::reconstruct_cont_committed_tokens(&[], &[10, 20], &[99, 100], 4);
    assert_eq!(rec_dec, vec![10, 20, 99, 100]);
    let rec_clamped = super::engine::reconstruct_cont_committed_tokens(&[], &[10, 20], &[], 50);
    assert_eq!(rec_clamped.len(), 2); // never leaves `token_ids.len() != pos`!
}

#[test]
fn test_pr41_obs31_cont_batch_slot_selection_protects_warm_hermes_slots() {
    // Reproduces exact live 13:38 EST incident:
    // - slot 1 (`316K` Hermes #1) is IN FLIGHT (`slot_in_flight[1] == true`)
    // - slot 0 (`38.9K` Hermes #2) is IDLE and warm
    // - slot 2 (`137` tok) & slot 3 (`122` tok) are IDLE and cheap (<16K unprotected!)
    let mut s0: Vec<u32> = (10_000..48_900).collect(); // 38,900 tok
    let s1: Vec<u32> = (200_000..516_000).collect();   // 316,000 tok (in flight)
    let s2: Vec<u32> = (1..=137).collect();
    let s3: Vec<u32> = (501..=622).collect();
    let prefixes = vec![s0.clone(), s1, s2, s3];
    let prompt_lens = vec![38_800, 315_900, 130, 115];
    let ticks = vec![100u64, 105, 90, 95];
    let brains: Vec<Option<String>> = vec![None, None, None, None];
    let in_flight = [false, true, false, false];

    // 1. Short 360-tok unrelated helper call MUST pick slot 2 (oldest cheap <16K slot), NEVER slot 0 (38.9K)!
    let helper_prompt: Vec<u32> = (900_000..900_360).collect();
    let chosen_helper = select_cont_slot_for_prompt(
        None,
        &helper_prompt,
        0,
        &in_flight,
        &prefixes,
        &prompt_lens,
        &ticks,
        &brains,
    );
    assert_eq!(
        chosen_helper,
        Some(2),
        "OBS-31: short 360-tok helper call MUST NOT clobber 38.9K slot 0 when cheap slot 2/3 exist!"
    );

    // 2. Hermes #2 follow-up turn extending slot 0 (`38.9K` -> `39.2K`) MUST match slot 0 directly!
    s0.extend(50_000..50_300);
    let chosen_h2 = select_cont_slot_for_prompt(
        None,
        &s0,
        2_000,
        &in_flight,
        &prefixes,
        &prompt_lens,
        &ticks,
        &brains,
    );
    assert_eq!(
        chosen_h2,
        Some(0),
        "OBS-31: Hermes #2 continuation MUST still hit warm slot 0!"
    );

    // 3. When all slots are in flight, returns None cleanly.
    assert_eq!(
        select_cont_slot_for_prompt(
            None,
            &helper_prompt,
            0,
            &[true, true, true, true],
            &prefixes,
            &prompt_lens,
            &ticks,
            &brains,
        ),
        None
    );
}

#[test]
fn test_pr35_obs23_warm_delta_schedule_tail_borrow_and_state_report() {
    use dyalith_runtime::multi_volta::{Expert2BitLayout, LruExpertTable, STREAM_POOL_SLOTS};

    let lay = Expert2BitLayout::new(HIDDEN_DIM, 576, 0);
    // 1. Tail-borrowed prefill slabs across `2K..16K` carve `STREAM_POOL_SLOTS * raw_s_slot_stride()`
    //    with ZERO extra borrowed slots relative to legacy `from_borrowed_slabs`!
    let mut lru = LruExpertTable::new_with_mode(6_332, true);
    for &c_len in &[2_048usize, 4_096, 8_192, 16_384] {
        let (max_c, n_borrow, hc_split) =
            plan_tail_borrowed_prefill(c_len, 6_332, lay.w1_bytes, true)
                .expect("tail borrow plan must succeed");
        assert!(max_c >= c_len);
        let slab_bytes = n_borrow * lay.w1_bytes;
        let pf = PrefillBufGpu::from_borrowed_slabs_with_raw_s(
            0x1_0000_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            slab_bytes,
            max_c,
            hc_split,
            true,
            lay.raw_s_slot_stride(),
        )
        .expect("from_borrowed_slabs_with_raw_s must fit");
        assert_ne!(pf.stream_raw_s_va, 0);
        assert_eq!(pf.stream_raw_s_stride, lay.raw_s_slot_stride());
        assert!(pf.raw_s_va_for_stream_idx(0).is_some());
        assert!(pf.raw_s_va_for_stream_idx(STREAM_POOL_SLOTS - 1).is_some());
        assert!(pf.raw_s_va_for_stream_idx(STREAM_POOL_SLOTS).is_none());
        // Borrow & release must restore exact `6,332` capacity
        let _ = lru.borrow_tail_slots(n_borrow);
        assert_eq!(lru.active_capacity(), 6_332 - n_borrow);
        lru.release_tail_slots();
        assert_eq!(lru.active_capacity(), 6_332);
    }

    // 2. `resolve_prefill_2bit_schedule_v2` eliminates the `8,192 -> 8,300` (`#302`) cliff!
    let s_8192 = resolve_prefill_2bit_schedule_v2(8_192, false, true, true, 16, false);
    let s_8300 = resolve_prefill_2bit_schedule_v2(8_300, false, true, true, 16, false);
    let s_4096_warm = resolve_prefill_2bit_schedule_v2(4_096, true, true, true, 16, false);
    let s_16384 = resolve_prefill_2bit_schedule_v2(16_384, true, true, true, 16, false);
    assert!(s_4096_warm.0 && s_8192.0 && s_8300.0 && s_16384.0, "OBS-23 med-cpu must stay smooth through 16K!");
    assert!(s_4096_warm.4 >= 48 && s_8192.4 >= 48 && s_8300.4 == s_8192.4 && s_16384.4 >= 48);
    assert!(!resolve_prefill_2bit_schedule(8_300, false, true, 16, false).0, "v1 legacy must stay unchanged");
    // Legacy fallback when `has_raw_stream == false` matches v1 identically!
    assert_eq!(
        resolve_prefill_2bit_schedule_v2(4_096, true, true, false, 16, false),
        resolve_prefill_2bit_schedule(4_096, true, true, 16, false)
    );

    // 3. `snap_cold_coop_div_k` enforces 128-col alignment for every 32-col ColdCoop block split!
    for blks in 0..=18usize {
        let s = snap_cold_coop_div_k(blks * 32, 576);
        assert!(
            s == 0 || s == 576 || s % 128 == 0,
            "unaligned ColdCoop split blks={blks} -> {s}"
        );
    }

    // 4. `StateCheckpointReport::to_json()` renders valid structured JSON!
    let rep = StateCheckpointReport {
        path: "/dev/shm/volta-tc-nocuda-state/volta_kv_state.vtkv".into(),
        slots: 2,
        tokens: 12_345,
        sys_prefix_entries: 1,
        shadow_entries: 3,
        bytes: 98_765_432,
        elapsed_ms: 42.5,
        sha256_hex: "0123456789abcdef".into(),
    };
    let js = rep.to_json();
    assert!(js.contains("\"status\":\"saved\""));
    assert!(js.contains("\"slots\":2"));
    assert!(js.contains("\"tokens\":12345"));
}

#[test]
fn test_pr37_tree_bitmask_longctx_topk_isolation_and_waterfill() {
    // 1. Verify `SpecTreeMeta` `u32` ancestor bitmasks & sibling isolation on a 16-node `(3,2,2,1,1)` tree!
    // Root 0 -> children 1, 2, 3 (depth 1); 1 -> 4, 5; 2 -> 6, 7; 3 -> 8; 4 -> 9, 10; 5 -> 11; 6 -> 12; 9 -> 13, 14; 13 -> 15
    let parent = vec![-1i16, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 9, 13];
    let start_pos = 311_296usize; // > 300K context!
    let tm = SpecTreeMeta::new(start_pos, parent);
    assert_eq!(tm.ancestor_mask[0], 1u32);
    // Siblings 1, 2, 3 must NOT be ancestors of each other!
    assert!(!tm.is_ancestor(1, 2) && !tm.is_ancestor(2, 1) && !tm.is_ancestor(1, 3));
    // Deepest node 15 has exact ancestor chain {0, 1, 4, 9, 13, 15}
    let exp_mask = (1u32 << 0) | (1u32 << 1) | (1u32 << 4) | (1u32 << 9) | (1u32 << 13) | (1u32 << 15);
    assert_eq!(tm.ancestor_mask[15], exp_mask);
    for j in 0..16 {
        assert_eq!(tm.is_ancestor(j, 15), (exp_mask >> j) & 1 == 1);
    }

    // 2. Verify `merge_tree_compressed_topk` strictly isolates siblings at 311K / 400K context!
    for &ctx_pos in &[32_768usize, 311_296, 400_000] {
        for &ratio in &[1usize, 2] {
            let tm_c = SpecTreeMeta::new(ctx_pos, tm.parent.clone());
            let base_cpos = ctx_pos / ratio;
            let n_spec = if ratio == 1 { 16 } else { tm_c.r2_n_pairs };
            // Give sibling slots HUGE poison score `9999.0` -> node 15 must NEVER see sibling slots!
            let mut spec_scores = vec![9999.0f32; n_spec];
            let anc15 = tm_c.anc_compressed_slots(base_cpos, ratio, 15);
            for &slot in &anc15 {
                spec_scores[slot - base_cpos] = 500.0;
            }
            let comm_cands: Vec<(usize, f32)> = (0..600).map(|i| (base_cpos - 600 + i, i as f32)).collect();
            let top = merge_tree_compressed_topk(base_cpos, ratio, &tm_c, 15, &comm_cands, &spec_scores, INDEX_TOPK);
            assert_eq!(top.len(), INDEX_TOPK);
            assert!(top.windows(2).all(|w| w[0] < w[1]), "output must be strictly sorted ascending");
            for &slot in &top {
                if slot >= base_cpos {
                    assert!(anc15.contains(&slot), "sibling/cousin slot {slot} leaked into node 15 at ctx={ctx_pos} r={ratio}!");
                }
            }
            for &slot in &anc15 {
                assert!(top.contains(&slot), "high-scoring ancestor slot {slot} missing at ctx={ctx_pos} r={ratio}!");
            }
        }
    }

    // 3. Verify `ContBatchPlanner::active_tree_waterfill` matches adaptive `B=1..4` `θ` schedule!
    let mut pl = ContBatchPlanner::new(131_072, 4, 4, ContInterleavePolicy::default());
    pl.pin_primary(0, 128, 128, 256, true).unwrap();
    let w1 = pl.active_tree_waterfill(None, None);
    assert!(w1.use_tree && (w1.theta - 0.04).abs() < 1e-6 && w1.max_nodes_per_seq == 16);
    pl.try_admit(1, 128, 256).unwrap();
    pl.active[1].prefill_done = true;
    let w2 = pl.active_tree_waterfill(None, None);
    assert!(w2.use_tree && (w2.theta - 0.08).abs() < 1e-6 && w2.max_nodes_per_seq <= 12);
    pl.try_admit(2, 128, 256).unwrap();
    pl.active[2].prefill_done = true;
    pl.try_admit(3, 128, 256).unwrap();
    pl.active[3].prefill_done = true;
    let w4 = pl.active_tree_waterfill(None, None);
    assert!(!w4.use_tree && (w4.theta - 0.12).abs() < 1e-6 && w4.max_siblings_k == 1);
    assert!(4 * w4.max_nodes_per_seq <= EXACT_MOE_MAX_M);

    // 4. Verify `EngineMetricsSnapshot::to_json()` includes all 4 PR #37 telemetry fields!
    let snap = EngineMetricsSnapshot {
        uptime_sec: 1.0, active_requests: 0, total_requests: 1, aborted_requests: 0,
        total_tokens_generated: 100, last_decode_tok_s: 40.0, last_prefill_tok_s: 1000.0,
        last_ttft_ms: 80.0, last_dspark_avg_accept: 3.1, total_suffix_hits: 0,
        total_copy_draft_tok: 0, total_loop_guard_triggers: 0, lru_hit_rate: 0.9,
        cpu_offload_rate: 0.1, dma_miss_rate: 0.0, avg_cold_experts_per_layer: 0.5,
        numa_hugepage_experts: true, lru_resident: 6332, lru_capacity: 6332,
        expert_slots_per_gpu: 6332, kv_mode: "fp4".into(), kv_format: "fp4".into(),
        max_context: 1_000_000, native_max_context: NATIVE_MAX_CONTEXT, effective_yarn_factor: 1.0,
        parallel_slots: 4, slot_positions: vec![0; 4], slot_brains: vec![None; 4],
        shadow_cache_entries: 0, shadow_cache_mib: 0.0, shadow_cache_max_mib: 1024.0,
        shadow_spills: 0, shadow_hits: 0, shadow_evictions: 0, sys_prefix_cache_entries: 0,
        sys_prefix_cache_mib: 0.0, sys_prefix_cache_max_mib: 1024.0, sys_prefix_spills: 0,
        sys_prefix_hits: 0, sys_prefix_evictions: 0, brain_dir: String::new(),
        ablate_loaded: false, ablate_name: None, focus_loaded: false, focus_layers: 0,
        focus_default_scale: 0.0, cont_batch_enabled: true, active_batch_size: 1,
        cont_batch_steps: 0, cont_batch_tokens: 0, interleaved_prefill_yields: 0,
        state_restored_slots: 0, state_restored_tokens: 0, state_restore_ms: 0.0,
        tree_spec_enabled: true, tree_spec_steps: 42, tree_spec_avg_nodes: 14.5,
        tree_spec_avg_accept: 3.25,
        warm_ced_skip_enabled: true, warm_cpu_split_enabled: true, warm_ced_inline_runs: 3,
        warm_ced_skipped_toks: 19_200, warm_cpu_split_experts: 240,
        decode_jitter_p50_us: 48_500.0, decode_jitter_p99_us: 56_200.0, decode_jitter_p99_p50: 1.159,
        active_prefill_done: 16_384, active_prefill_total: 631_000, active_prefill_tok_s: 2150.25,
        total_prefill_tokens: 1_250_000,
        last_reasoning_effort: "low".into(), last_reasoning_budget: 50,
        engram_ram_gib: 189.1,
        host_ram: HostRamInfo { total_gib: 629.0, available_gib: 400.0, free_gib: 100.0, cached_gib: 300.0 },
        gpus: Vec::new(), zero_cuda: true, engine_ready: true,
    };
    let mjs = snap.to_json();
    assert!(mjs.contains("\"tree_spec_enabled\":true"));
    assert!(mjs.contains("\"tree_spec_steps\":42"));
    assert!(mjs.contains("\"tree_spec_avg_nodes\":14.50"));
    assert!(mjs.contains("\"tree_spec_avg_accept\":3.25"));
    assert!(mjs.contains("\"warm_ced_skip_enabled\":true"));
    assert!(mjs.contains("\"warm_cpu_split_enabled\":true"));
    assert!(mjs.contains("\"warm_ced_inline_runs\":3"));
    assert!(mjs.contains("\"warm_ced_skipped_toks\":19200"));
    assert!(mjs.contains("\"warm_cpu_split_experts\":240"));
    assert!(mjs.contains("\"decode_jitter_p99_p50\":1.159"));
    assert!(mjs.contains("\"active_prefill_done\":16384"));
    assert!(mjs.contains("\"active_prefill_total\":631000"));
    assert!(mjs.contains("\"active_prefill_tok_s\":2150.25"));
    assert!(mjs.contains("\"total_prefill_tokens\":1250000"));
    assert!(mjs.contains("\"last_reasoning_effort\":\"low\""));
    assert!(mjs.contains("\"last_reasoning_budget\":50"));
}

#[test]
fn test_pr38_inline_ced_whole_delta_cpu_pcie_split_and_jitter() {
    // 1. Exact inline CED tail start across warm deltas `N ∈ {2K, 4K, 8K, 16K, 64K}` at `400K` context!
    let ctx_pos = 400_000usize;
    for &n_delta in &[2_048usize, 4_096, 8_192, 16_384, 65_536] {
        let total_end = ctx_pos + n_delta;
        let (cs, ce) = resolve_ced_prefill_bounds(
            ctx_pos,
            0,
            total_end,
            CED_DECODER_TAIL_MIN,
            true,
            true,
            true,
            40,
        );
        let inline = resolve_inline_ced_tail_start(ctx_pos, n_delta, cs, ce, false);
        if n_delta <= CED_DECODER_TAIL_MIN {
            assert_eq!((cs, ce), (0, 0));
            assert_eq!(inline, None);
        } else {
            let toff = inline.expect("inline CED must activate for N > 2,668");
            assert_eq!(toff % 128, 0, "tail_off must be 128-aligned for hc_split/AR safety");
            assert!(
                n_delta - toff >= CED_DECODER_TAIL_MIN,
                "L20..39 receptive field violated: tail={} < {}",
                n_delta - toff,
                CED_DECODER_TAIL_MIN
            );
            assert!(
                n_delta - toff < CED_DECODER_TAIL_MIN + 192,
                "tail should stay tight around CED_DECODER_TAIL_MIN (got {})",
                n_delta - toff
            );
            // Must NEVER trigger when `ced_prefix_only == true`!
            assert_eq!(resolve_inline_ced_tail_start(ctx_pos, n_delta, cs, ce, true), None);
        }
    }
    // When `VOLTA_WARM_CED_SKIP=0` disables warm CED (`ced_skip_on = false`), full 40L runs:
    assert_eq!(
        resolve_ced_prefill_bounds(ctx_pos, 0, ctx_pos + 16_384, CED_DECODER_TAIL_MIN, false, true, true, 40),
        (0, 0)
    );

    // 2. Makespan-balanced per-expert CPU vs PCIe split (`plan_warm_delta_cpu_pcie_split`):
    // Simulate realistic 226-cold-expert Zipf distribution at `active_c_len = 2,688` (L20..39 tail)
    // and `8,192` / `16,384` (L0..19 whole delta), sorted descending!
    let make_zipf_cold = |active_c: usize, n_cold: usize| -> Vec<usize> {
        let mut v: Vec<usize> = (0..n_cold)
            .map(|i| {
                let frac = 1.0 - (i as f64) / (n_cold as f64);
                let base = ((active_c as f64) * 0.025 * frac * frac).round() as usize;
                base.max(1)
            })
            .collect();
        v.sort_by(|a, b| b.cmp(a));
        v
    };
    for &active_c in &[2_688usize, 8_192, 16_384] {
        let cold = make_zipf_cold(active_c, 224);
        let p_on = plan_warm_delta_cpu_pcie_split(&cold, active_c, 160, active_c * 5, 4, true, None);
        let p_off = plan_warm_delta_cpu_pcie_split(&cold, active_c, 160, active_c * 5, 4, false, None);
        assert_eq!(p_off.cpu_experts, 0);
        assert_eq!(p_off.gpu_experts, cold.len());
        assert!(p_on.cpu_experts > 10, "expected CPU offload on active_c={active_c}, got {}", p_on.cpu_experts);
        assert!(
            p_on.est_cpu_split_us <= 0.901 * p_on.est_gpu_split_us,
            "CPU must hide strictly underneath GPU+PCIe wall time (cpu={:.1} gpu={:.1})",
            p_on.est_cpu_split_us,
            p_on.est_gpu_split_us
        );
        assert!(
            p_on.est_gpu_split_us < p_on.est_gpu_only_us,
            "CPU/PCIe split must strictly reduce GPU+PCIe makespan ({:.1} < {:.1})",
            p_on.est_gpu_split_us,
            p_on.est_gpu_only_us
        );
        // Verify strict `n_tok < n*` monotonicity!
        for (i, &is_cpu) in p_on.picked_cpu.iter().enumerate() {
            if is_cpu {
                assert!(cold[i] < p_on.n_star, "expert {i} with n={} >= n*={} sent to CPU!", cold[i], p_on.n_star);
            }
        }
        // Verify `nstar_override = Some(0)` cleanly disables CPU offload and `Some(12)` bounds cutoff!
        let p_zero = plan_warm_delta_cpu_pcie_split(&cold, active_c, 160, active_c * 5, 4, true, Some(0));
        assert_eq!(p_zero.cpu_experts, 0);
        let p_12 = plan_warm_delta_cpu_pcie_split(&cold, active_c, 160, active_c * 5, 4, true, Some(12));
        for (i, &is_cpu) in p_12.picked_cpu.iter().enumerate() {
            if is_cpu {
                assert!(cold[i] < 12);
            }
        }
    }

    // 3. `DecodeJitterStats` percentile accuracy & `OsApplianceAudit::probe()` read-only safety:
    let mut samples = vec![48_000.0f64; 95];
    samples.extend_from_slice(&[52_000.0, 53_000.0, 54_000.0, 55_000.0, 90_000.0]);
    let js = DecodeJitterStats::from_samples_us(&samples);
    assert_eq!(js.samples, 100);
    assert!((js.p50_us - 48_000.0).abs() < 1e-6);
    assert!(js.p95_us >= 48_000.0 && js.p99_us >= 54_000.0);
    assert!((js.max_us - 90_000.0).abs() < 1e-6);
    assert!(js.p99_over_p50 > 1.10);

    let audit = OsApplianceAudit::probe();
    let sum = audit.format_summary();
    assert!(sum.contains("numa_balancing=") && sum.contains("cmdline("));
    assert!(audit.optional_grub_recommendation().contains("NOT applied"));
}

#[test]
fn test_pr39_obs24_rank_invariant_indexer_and_gt16k_bounds_matrix() {
    let scores_cap = 4 * 1024 * 1024usize;
    let blk_max_cap = 65_536usize;
    let max_ar_floats = (15 * 1024 * 1024) / 4;

    // 1. Reproduce exact OBS-24 live z8 Xid 31 trigger (`L=20, new_clen = 34,662, tp = 4, m = 512`):
    //    Under old per-rank `loc_len`: R0/R1 had 8666 -> 483, R2/R3 had 8665 -> 484!
    let legacy_r0 = scores_cap / ((34_662 - 0 + 3) / 4);
    let legacy_r3 = scores_cap / ((34_662 - 3 + 3) / 4);
    assert_eq!((legacy_r0, legacy_r3), (483, 484));
    assert_ne!(legacy_r0, legacy_r3, "old per-rank formula diverged at 34,662!");

    // Fixed rank-invariant planner MUST return identical (483, true) for all ranks & all critical sizes!
    let (b_34662, fp_34662) =
        plan_sharded_indexer_batch(34_662, 4, 512, true, false, scores_cap, blk_max_cap, max_ar_floats);
    assert_eq!((b_34662, fp_34662), (483, true));
    assert!(b_34662 * ((34_662 + 3) / 4) <= scores_cap);

    // Sweep every `new_clen` across `[0..=70_000]` + boundary neighborhoods around 131K/262K/524K!
    let mut critical_clens: Vec<usize> = (0..=66_000usize).step_by(17).collect();
    for &center in &[32_768usize, 34_662, 60_132, 60_494, 60_652, 65_536, 131_072, 262_144, 488_000, 524_288] {
        for d in 0..=8usize {
            critical_clens.push(center.saturating_sub(4) + d);
        }
    }
    for &tp in &[1usize, 2, 4, 8] {
        for &m in &[1usize, 16, 64, 512] {
            for &use_gpu in &[false, true] {
                for &sliced in &[false, true] {
                    for &clen in &critical_clens {
                        let (bcm, fp) = plan_sharded_indexer_batch(
                            clen,
                            tp,
                            m,
                            use_gpu,
                            sliced,
                            scores_cap,
                            blk_max_cap,
                            max_ar_floats,
                        );
                        let max_loc = (clen + tp - 1) / tp;
                        if max_loc > 0 {
                            assert!(bcm >= 1 && bcm <= m);
                            assert!(bcm * max_loc <= scores_cap, "scores_cap overflow clen={clen} tp={tp} bcm={bcm}");
                            assert_eq!(fp, max_loc <= 65_536);
                        }
                        // Verify Way-B FP16 32-head planner is also strictly within scratch & rank-invariant:
                        let wb_cap = (32_768 * HIDDEN_DIM * 2) / 4;
                        let wb_cm = plan_wayb_indexer_batch_cm(clen, tp, wb_cap, 960, m);
                        let q_chunk = (clen + tp - 1) / tp;
                        if q_chunk > 0 {
                            assert!(wb_cm >= 1 && wb_cm <= m);
                            assert!(wb_cm * q_chunk <= wb_cap);
                        }
                    }
                }
            }
        }
    }

    // 2. Verify `validate_topk_indices_bounds` accepts valid indices and rejects exact corrupted score `0x3FBC_68DB`:
    let valid = vec![-1i32, 0, 127, 1023, 1024, 1024 + 60_651];
    assert!(validate_topk_indices_bounds(&valid, 1, Some(1_048_576)).is_ok());
    let mut corrupt = valid.clone();
    corrupt[5] = 1_069_308_123i32; // exact captured score 0x3FBC_68DB from z8!
    assert_eq!(validate_topk_indices_bounds(&corrupt, 1, Some(1_048_576)), Err((5, 1_069_308_123)));
    assert_eq!(validate_topk_indices_bounds(&[-2i32], 1, Some(1_048_576)), Err((0, -2)));
    assert_eq!(validate_topk_indices_bounds(&[1024i32], 0, None), Err((0, 1024)));

    // 3. Exhaustive `(pf × ctx_pos × CED × SPLIT)` tail-borrow & superchunk matrix (`2K..256K` at `0..488K` ctx):
    let w1_b = 576 * (HIDDEN_DIM / 2); // 1,474,560 B (TP=4 MXFP4-2bit)
    let cap_slots = 6_332usize;
    let raw_s_stride = ((3 * (w1_b / 16)) + 255) & !255;
    let eff_max_c = resolve_effective_pf_max_c(true, true, cap_slots, w1_b, false);
    assert_eq!(eff_max_c, PF_MULTI_MAX_C);
    for &pf in &[2_048usize, 8_192, 16_384, 32_102, 32_768, 32_950, 65_536, 262_144] {
        for &ctx_pos in &[0usize, 28_047, 28_534, 256_000, 488_000] {
            for &ced_on in &[false, true] {
                for &split_on in &[false, true] {
                    let total_end = ctx_pos + pf;
                    let (cs, ce) = resolve_ced_prefill_bounds(
                        ctx_pos,
                        0,
                        total_end,
                        CED_DECODER_TAIL_MIN,
                        ced_on,
                        true,
                        true,
                        40,
                    );
                    let mut pos = ctx_pos;
                    while pos < total_end {
                        let rem = total_end - pos;
                        let chunk = rem.min(eff_max_c);
                        let (plan_c, n_borrow, hc_split) =
                            plan_tail_borrowed_prefill(chunk, cap_slots, w1_b, true)
                                .expect("tail borrow must succeed for every chunk <= 65,536");
                        assert_eq!(plan_c, chunk);
                        assert!(hc_split == plan_c || hc_split % 512 == 0);
                        let slab_b = n_borrow * w1_b;
                        let buf = PrefillBufGpu::from_borrowed_slabs_with_raw_s(
                            0x10_0000_0000,
                            0x20_0000_0000,
                            0x30_0000_0000,
                            slab_b,
                            plan_c,
                            hc_split,
                            true,
                            raw_s_stride,
                        )
                        .expect("borrowed slab packing must never overflow");
                        assert_eq!(buf.max_c, chunk);
                        if let Some(toff) = resolve_inline_ced_tail_start(pos, chunk, cs, ce, false) {
                            assert!(ced_on);
                            assert_eq!(toff % 128, 0);
                            assert!(chunk - toff >= CED_DECODER_TAIL_MIN);
                        }
                        let cold = vec![64usize, 32, 16, 8, 4, 2, 1];
                        let sp = plan_warm_delta_cpu_pcie_split(&cold, chunk, 160, chunk * 4, 4, split_on, None);
                        if !split_on {
                            assert_eq!(sp.cpu_experts, 0);
                        }
                        pos += chunk;
                    }
                }
            }
        }
    }
}

#[test]
fn test_pr47_slot_selection_cross_tenant_isolation() {
    let base: Vec<u32> = (1..=8192u32).collect();
    let mut cont = base.clone();
    cont.extend_from_slice(&[90001, 90002, 90003]);

    let slot_prefixes = vec![base.clone(), Vec::new(), Vec::new(), Vec::new()];
    let slot_prompt_lens = vec![base.len(), 0, 0, 0];
    let slot_last_tick = vec![10, 0, 0, 0];
    let slot_brains = vec![None, None, None, None];
    let slot_tenants = vec![0x1111u64, 0, 0, 0];

    // Same tenant (0x1111) gets exact continuation on slot 0!
    let (sid_a, mk_a) = select_slot_for_prompt_with_partial_lcp_for_tenant(
        0x1111,
        &cont,
        128,
        &slot_prefixes,
        &slot_prompt_lens,
        &slot_last_tick,
        &slot_brains,
        &slot_tenants,
    );
    assert_eq!(sid_a, 0);
    assert_eq!(mk_a, SlotSelectMatch::ExactContinuation);

    // Different tenant (0x2222) with identical prompt MUST NOT reuse slot 0 — must take cold empty slot 1!
    let (sid_b, mk_b) = select_slot_for_prompt_with_partial_lcp_for_tenant(
        0x2222,
        &cont,
        128,
        &slot_prefixes,
        &slot_prompt_lens,
        &slot_last_tick,
        &slot_brains,
        &slot_tenants,
    );
    assert_eq!(sid_b, 1);
    assert_eq!(mk_b, SlotSelectMatch::ColdOrEvict);

    // ContBatch selector also blocks foreign-tenant slot reuse!
    let in_flight = vec![false, false, false, false];
    let c_a = select_cont_slot_for_prompt_for_tenant(
        0x1111,
        None,
        &cont,
        128,
        &in_flight,
        &slot_prefixes,
        &slot_prompt_lens,
        &slot_last_tick,
        &slot_brains,
        &slot_tenants,
    );
    let c_b = select_cont_slot_for_prompt_for_tenant(
        0x2222,
        None,
        &cont,
        128,
        &in_flight,
        &slot_prefixes,
        &slot_prompt_lens,
        &slot_last_tick,
        &slot_brains,
        &slot_tenants,
    );
    assert_eq!(c_a, Some(0));
    assert_eq!(c_b, Some(1));
}

#[test]
fn test_pr53_plan_next_step_does_not_leak_live_ring_or_kv_region() {
    // Reproduces live z8 Bug #2: `plan_next_step` previously ran `self.active.retain(...)`,
    // silently dropping finished/cancelled slots WITHOUT releasing `live_ring_used` or
    // `ContKvPartitioner` regions, so a subsequent `retire(slot_id)` became a no-op!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    let r0 = pl.pin_primary(0, 143_359, 143_359, 512, true).expect("pin slot 0");
    assert_eq!((r0.live_ring_idx, r0.base_pos), (0, 0));
    let r1 = pl.try_admit(1, 4_096, 512).expect("admit slot 1");
    assert_eq!(r1.live_ring_idx, 1);

    // Mark slot 0 finished/cancelled BEFORE `retire(0)` runs, then invoke `plan_next_step`.
    pl.active[0].cancelled = true;
    let _step = pl.plan_next_step(&[(1, 3)]);

    // Now retire slot 0 — MUST free BOTH `live_ring_used[0]` AND `partitioner.region(0)`!
    pl.retire(0);
    assert!(
        pl.partitioner.region(0).is_none(),
        "Bug #2: retire(0) leaked slot 0 KV region after plan_next_step!"
    );

    // An arriving 813K slot 3 MUST reuse freed ring 0 and base_pos 0 (NOT leak ring 0 -> ring 2)!
    let r3 = pl
        .try_admit(3, 813_245, 2_048)
        .expect("Bug #2: 813K slot 3 must fit after slot 0 retired!");
    assert_eq!(
        r3.live_ring_idx, 0,
        "Bug #2: live_ring 0 was permanently leaked (slot 3 forced onto ring {})!",
        r3.live_ring_idx
    );
    assert_eq!(
        r3.base_pos, 0,
        "Bug #2: base_pos=0 KV slice was permanently leaked (slot 3 forced to base {})!",
        r3.base_pos
    );
    assert!(pl.partitioner.verify_disjoint());
}

#[test]
fn test_pr53_shrink_primary_for_giant_dual_session_143k_plus_813k() {
    // Reproduces live z8 Bug #4 (`req_id=93 status=error`):
    // Slot 0 (143K) pinned 524,288 tokens greedily, starving arriving Slot 3 (813K) even though
    // `147.7K + 815.6K = 963.3K <= 1,048,576` fits with 85K tokens to spare!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    let r0 = pl.pin_primary(0, 143_359, 143_359, 16_384, true).expect("pin slot 0");
    assert_eq!(r0.base_pos, 0);

    // Admitting 813K slot 3 MUST trim unused tail headroom on slot 0 (0 KV bytes moved!) and succeed!
    let r3 = pl
        .try_admit(3, 813_245, 16_384)
        .expect("Bug #4: 813K slot 3 must fit alongside 143K slot 0 after shrinking primary headroom");
    assert_eq!(r3.live_ring_idx, 1);
    assert!(pl.partitioner.verify_disjoint());
    let r0_after = pl.partitioner.region(0).expect("slot 0 must remain active");
    assert!(
        r0_after.cap_pos < 200_000,
        "slot 0 should shrink from 524K down to ~147.7K, got {}",
        r0_after.cap_pos
    );
    assert_eq!(
        pl.active[0].region, r0_after,
        "planner.active[0].region must stay synced with shrunk partitioner region"
    );
    assert!(r3.base_pos >= r0_after.end_pos());

    // Duplicate admission of already-active slot 3 MUST fail cleanly WITHOUT corrupting its live region!
    assert!(
        pl.try_admit(3, 1_024, 256).is_err(),
        "duplicate try_admit of active slot_id must be rejected"
    );
    assert_eq!(pl.partitioner.region(3), Some(r3));
    assert_eq!(pl.active.len(), 2);

    // Explicit shrink-trigger case: 200K primary gets `200K + 4K + 256 + 16K = 220.7K` leaving `827.8K`,
    // then 840K secondary needs `842.3K` -> MUST shrink primary down to `~204.3K` so `844.2K >= 842.3K` fits!
    let mut pl_tight = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    let rt0 = pl_tight.pin_primary(0, 200_000, 200_000, 16_384, true).expect("pin 200K");
    assert!(rt0.cap_pos > 215_000);
    let rt3 = pl_tight.try_admit(3, 840_000, 16_384).expect("840K must fit after shrinking 200K primary");
    let rt0_shrunk = pl_tight.partitioner.region(0).expect("slot 0 active");
    assert!(rt0_shrunk.cap_pos < rt0.cap_pos, "primary cap must shrink on tight arrival");
    assert_eq!(pl_tight.active[0].region, rt0_shrunk);
    assert!(rt3.base_pos >= rt0_shrunk.end_pos());
    assert!(pl_tight.partitioner.verify_disjoint());
}

#[test]
fn test_pr53_multi_admit_sim_planner_prevents_gap_race_and_oversubscribe_leak() {
    // Two 400K pending requests arriving while 400K slot 0 is active:
    // First 400K fits after shrinking slot 0 from 524K -> ~402.3K; second 400K must cleanly
    // return Err (staying queued in pending) WITHOUT leaking a live ring or corrupting state!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    pl.pin_primary(0, 400_000, 400_000, 2_048, true).expect("pin 400K slot 0");
    let mut sim = pl.clone();
    let r1 = sim
        .try_admit(1, 400_000, 2_048)
        .expect("first 400K must admit after shrinking 400K primary");
    assert_eq!(r1.live_ring_idx, 1);
    assert!(sim.try_admit(2, 400_000, 2_048).is_err(), "second 400K exceeds 1M and must wait");
    assert!(sim.partitioner.verify_disjoint());

    // Failed oversubscribed admission (700K + 700K > 1M) must NOT leak ring 1!
    let mut pl2 = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    pl2.pin_primary(0, 700_000, 700_000, 2_048, true).expect("pin 700K slot 0");
    assert!(pl2.try_admit(1, 700_000, 2_048).is_err());
    let r_small = pl2.try_admit(2, 100_000, 512).expect("small 100K slot fits alongside 700K");
    assert_eq!(r_small.live_ring_idx, 1, "failed try_admit must not leak live_ring 1");
    assert!(pl2.partitioner.verify_disjoint());
}

#[test]
fn test_pr53_lockstep_cancel_stop_code_and_reused_pos_consensus() {
    // Bug #1A: Rank-0-broadcast stop/cancel code produces identical `finish_reason` across all TP ranks.
    assert_eq!(super::engine::decode_cont_stop_code(0), None);
    assert_eq!(super::engine::decode_cont_stop_code(1), Some("stop"));
    assert_eq!(super::engine::decode_cont_stop_code(2), Some("cancelled"));
    assert_eq!(super::engine::decode_cont_stop_code(99), None);

    // Bug #1B: Any rank mismatch in `restore_slot_into_cont_region` forces lockstep fallback to 0!
    assert_eq!(super::engine::resolve_cont_reused_pos_consensus(143_198, false), 143_198);
    assert_eq!(super::engine::resolve_cont_reused_pos_consensus(143_198, true), 0);
    assert_eq!(super::engine::resolve_cont_reused_pos_consensus(0, false), 0);
}

#[test]
fn test_pr54_giant_prefill_uses_16k_ced_chunks_32k_solo_and_8_decode_bursts() {
    // Reproduces live z8 dual-Hermes bottleneck (`145.6K` decoding + `813.2K` prefilling):
    // - Previously: 2 decode steps per 4K 40-layer chunk (~0.3 tok/s decode, ~512 tok/s prefill -> 15m client timeout loop!).
    // - PR #54: 8 decode steps per 16K CED chunk when interleaved, and 32K CED chunks once solo!
    let mut pl = ContBatchPlanner::new(1_048_576, 4, 4, ContInterleavePolicy::default());
    pl.pin_primary(0, 145_610, 145_610, 16_384, true).expect("pin 145K primary");
    pl.try_admit(1, 813_206, 16_384).expect("admit 813K secondary");

    // 8 clean decode bursts MUST run before yielding to a giant (>16K) prefill chunk!
    for step_i in 0..8 {
        match pl.plan_next_step(&[(0, 5)]) {
            ContBatchStepPlan::SharedStep { decode_slots, piggyback_prefill, .. } => {
                assert_eq!(decode_slots, vec![(0, 6)], "step {step_i}: slot 0 must decode uninterrupted");
                assert!(piggyback_prefill.is_none(), "giant 813K prompt must never piggyback onto decode");
            }
            other => panic!("PR #54: expected SharedStep on burst {step_i}/8, got {other:?}"),
        }
    }
    // 9th step yields ONE 16,384-token CED chunk on secondary slot 1!
    match pl.plan_next_step(&[(0, 5)]) {
        ContBatchStepPlan::PrefillChunk { slot_id, chunk_tokens, yielded_from_decode } => {
            assert_eq!(slot_id, 1);
            assert_eq!(chunk_tokens, 16_384, "PR #54: giant interleaved prefill must use 16K CED chunks");
            assert!(yielded_from_decode);
        }
        other => panic!("PR #54: expected 16K PrefillChunk after 8 decode bursts, got {other:?}"),
    }

    // Once primary slot 0 finishes and retires, lone 813K slot 1 MUST accelerate to 32K solo CED chunks!
    pl.retire(0);
    match pl.plan_next_step(&[]) {
        ContBatchStepPlan::PrefillChunk { slot_id, chunk_tokens, yielded_from_decode } => {
            assert_eq!(slot_id, 1);
            assert_eq!(chunk_tokens, 32_768, "PR #54: lone giant slot in ContBatch must use 32K solo CED chunks");
            assert!(!yielded_from_decode);
        }
        other => panic!("PR #54: expected 32K solo PrefillChunk, got {other:?}"),
    }
}

#[test]
fn test_pr54_cont_prefill_ced_chunk_planner_cancel_resume_and_resumed_tok_s() {
    use super::cont_batch::{
        CONT_CANCEL_RESUME_MIN_TOKENS, ContBatchCounters, plan_cont_prefill_chunk_ced,
        should_preserve_cancelled_cont_prefill,
    };

    // 1. Exact CED chunk planning across an 813,206-token prompt (`CED_DECODER_TAIL_MIN = 2,668`):
    let total_p = 813_206usize;
    let (c0, ced0) = plan_cont_prefill_chunk_ced(0, total_p, 16_384, 65_536, true, true, 40);
    assert_eq!((c0, ced0), (16_384, true));
    assert_eq!(c0 % 64, 0);

    // Near boundary (`pos0 = 800_000`): MUST stop cleanly before `total_p - 2_668 = 810_538` on 64-alignment!
    let (cb, cedb) = plan_cont_prefill_chunk_ced(800_000, total_p, 16_384, 65_536, true, true, 40);
    assert!(cedb, "must still run CED prefix up to tail boundary");
    assert_eq!(cb % 64, 0);
    assert!(total_p - (800_000 + cb) >= CED_DECODER_TAIL_MIN);
    assert!(total_p - (800_000 + cb) < CED_DECODER_TAIL_MIN + 64);

    // Final tail (`pos0 = 800_000 + cb`): MUST run full 40-layer chunk (`ced_prefix_only = false`) covering >= 2,668 tok!
    let tail_start = 800_000 + cb;
    let (ct, cedt) = plan_cont_prefill_chunk_ced(tail_start, total_p, 4_096, 65_536, true, true, 40);
    assert!(!cedt, "final tail must run full 40 layers for 0 ULP exactness");
    assert_eq!(tail_start + ct, total_p);
    assert!(ct >= CED_DECODER_TAIL_MIN);

    // When `ced_skip_on = false`, never skips decoder layers:
    assert_eq!(
        plan_cont_prefill_chunk_ced(0, total_p, 16_384, 65_536, false, true, 40),
        (16_384, false)
    );

    // 2. Partial prefill cancel-resume gate:
    assert!(!should_preserve_cancelled_cont_prefill(false, false, 500_000));
    assert!(!should_preserve_cancelled_cont_prefill(true, true, 500_000));
    assert!(!should_preserve_cancelled_cont_prefill(true, false, CONT_CANCEL_RESUME_MIN_TOKENS - 1));
    assert!(should_preserve_cancelled_cont_prefill(true, false, CONT_CANCEL_RESUME_MIN_TOKENS));
    assert!(should_preserve_cancelled_cont_prefill(true, false, 500_000));

    // 3. Resumed prefill `active_tok_s` MUST NOT include `done_before` (prevents 228,000 tok/s spikes!):
    let c = ContBatchCounters::default();
    c.begin_prefill_resumed(484_000, 813_206);
    let (done0, tot0, tps0, _) = c.live_prefill_snapshot();
    assert_eq!((done0, tot0), (484_000, 813_206));
    assert_eq!(tps0, 0.0, "zero newly processed tokens must report 0.0 tok/s, not 484K / 1us!");
}

#[test]
fn test_pr55_cont_batch_exits_immediately_when_sessions_empty_after_retire() {
    // Reproduces live z8 PR #55 ping-pong bug (`887K + 161K > 1M`):
    // When the last active session retires in Step 3 (`sessions_empty == true`), `run_cont_batch_session_on_rank`
    // MUST exit immediately BEFORE wrapping back to Step 1 (`Admission`), so any queued oversubscribed request
    // goes through `worker_loop -> execute_job_on_rank -> switch_to_slot` (archiving `base=0` cleanly to host RAM
    // and restoring the queued slot with 99.9% KV reuse + full `B=1` DSpark/TreeSpark!).
    assert!(
        super::engine::should_exit_cont_batch_after_retire(true, false, 1),
        "PR #55: MUST exit ContBatch immediately when last active session retired!"
    );
    assert!(super::engine::should_exit_cont_batch_after_retire(true, true, 0));
    assert!(super::engine::should_exit_cont_batch_after_retire(false, true, 0));
    assert!(
        !super::engine::should_exit_cont_batch_after_retire(false, false, 1),
        "Must stay in ContBatch while other active sessions remain!"
    );
    assert!(!super::engine::should_exit_cont_batch_after_retire(false, false, 0));
}

#[test]
fn test_pr57_iq2_static_prefill_hc_split_chunk_bound_never_exceeds_c_len() {
    use super::planners::hc_split_chunk_bound;
    // Reproduces live z8 IQ2_XXS crash (`prefill.rs:1357:51: range end index 384 out of range for slice of length 322`):
    // Static `PrefillBufGpu` allocates `hc_split == max_c == 16_384`, so any prompt with `c_len < 16_384`
    // MUST clamp the upper bound to `c_len` (and never cross `hc_split` when `hc_split < c_len`).
    for &hc_split in &[0usize, 512, 4_096, 8_192, 16_384] {
        for &c_len in &[1usize, 15, 16, 64, 322, 512, 1_024, 2_047, 4_096, 9_000, 16_384] {
            for &tok_start in &[0usize, c_len / 2] {
                if tok_start >= c_len {
                    continue;
                }
                let mut off = tok_start;
                let mut total = 0usize;
                while off < c_len {
                    let bound = hc_split_chunk_bound(off, c_len, hc_split);
                    assert!(bound > off, "stalled at off={off}, c_len={c_len}, hc_split={hc_split}");
                    assert!(bound <= c_len, "exceeded c_len: bound={bound} > {c_len} (hc_split={hc_split})");
                    if off < hc_split {
                        assert!(bound <= hc_split, "crossed hc_split: off={off} bound={bound} hc_split={hc_split}");
                    }
                    let rem = bound - off;
                    let step = if rem >= 384 {
                        384
                    } else if rem >= 256 {
                        256
                    } else if rem >= 128 {
                        128
                    } else if rem >= 64 {
                        64
                    } else {
                        rem.min(16)
                    };
                    assert!(off + step <= c_len, "engram slice [{off}..{}] out of bounds for len {c_len}!", off + step);
                    off += step;
                    total += step;
                }
                assert_eq!(total, c_len - tok_start);
            }
        }
    }
}

#[test]
fn test_fp16_indexer_slice_m_prevents_ar_out_oob_and_preserves_control_slots() {
    use dyalith_kv::kv_store::HEAD_DIM;
    use super::constants::{MAX_BATCH_M, N_HEADS, ROUTER_SYSMEM_OFF};
    use super::planners::plan_fp16_indexer_slice_m;

    let safe_ar_elems = ROUTER_SYSMEM_OFF / 4; // 22 MiB = 5,767,168 f32s (strictly below 22..24 MiB control/router slots & 24 MiB ar_bytes!)
    let tp4_q_cap = MAX_BATCH_M * (N_HEADS / 4) * HEAD_DIM; // 4,194,304 f32s (16 MiB)

    // 1. Exact reproduction of the 3 live z8 IQ2_XXS + TurboQuant (256K direct VRAM) Layer-20 crashes:
    //    Med-Delta M=32 at new_clen = 198,174 / 206,436 / 208,238 previously wrote 24.19..25.42 MiB into 24 MiB ar_out_va!
    //    And 180,225..196,608 (req_id=86/87) silently overlapped ROUTER_SYSMEM_OFF (22..24 MiB)!
    for &(label, clen, want_cm) in &[
        ("z8_req87_22mib_overlap", 195_108usize, 20usize),
        ("z8_crash1_198k", 198_174, 20),
        ("z8_crash2_206k", 206_436, 20),
        ("z8_crash3_208k", 208_238, 20),
        ("z8_iq2_max_256k", 262_144, 16),
    ] {
        let cm = plan_fp16_indexer_slice_m(32, clen, tp4_q_cap, safe_ar_elems, true);
        assert_eq!(cm, want_cm, "{label}: unexpected slice cm");
        assert!(cm * clen <= tp4_q_cap, "{label}: must fit in HBM2 sc.q_f32 (16 MiB)");
        assert!(cm * clen * 4 <= ROUTER_SYSMEM_OFF, "{label}: must stay strictly below ROUTER_SYSMEM_OFF (22 MiB)");
        assert_eq!(cm % 4, 0, "{label}: non-final HMMA slice must align to 4 query rows");
    }

    // 2. Zero extra slices below 128K (M=32) or during decode (M<=8 up to 256K):
    assert_eq!(plan_fp16_indexer_slice_m(32, 131_072, tp4_q_cap, safe_ar_elems, true), 32);
    assert_eq!(plan_fp16_indexer_slice_m(8, 262_144, tp4_q_cap, safe_ar_elems, true), 8);
    assert_eq!(plan_fp16_indexer_slice_m(1, 262_144, tp4_q_cap, safe_ar_elems, true), 1);

    // 3. Exhaustive sweep across TP=1/2/4/8, M=1..128 (incl. ContBatch), and direct VRAM clen up to 262,144:
    for &tp in &[1usize, 2, 4, 8] {
        let q_cap = MAX_BATCH_M * (N_HEADS / tp) * HEAD_DIM;
        let align4 = (32 / tp) == 8;
        for &m in &[1usize, 2, 4, 6, 8, 16, 24, 32, 64, 128] {
            for &clen in &[513usize, 16_384, 65_536, 131_072, 131_073, 180_225, 196_608, 196_609, 208_256, 262_144] {
                let cm = plan_fp16_indexer_slice_m(m, clen, q_cap, safe_ar_elems, align4);
                assert!((1..=m).contains(&cm), "tp={tp} m={m} clen={clen} cm={cm}");
                assert!(cm * clen <= q_cap, "VRAM sc.q_f32 overflow: tp={tp} m={m} clen={clen} cm={cm}");
                assert!(cm * clen * 4 <= ROUTER_SYSMEM_OFF, "ar_out control-slot/OOB overflow: tp={tp} m={m} clen={clen} cm={cm}");
                if align4 && cm >= 4 && cm < m {
                    assert_eq!(cm % 4, 0, "unaligned HMMA slice: tp={tp} m={m} clen={clen} cm={cm}");
                }
                // Verify slicing loop covers 0..m completely with exact final-slice boundary
                let mut im0 = 0usize;
                let mut n_slices = 0usize;
                let mut saw_first = false;
                let mut saw_last = false;
                while im0 < m {
                    let cur = (m - im0).min(cm);
                    assert!(cur >= 1 && cur * clen <= q_cap && cur * clen * 4 <= ROUTER_SYSMEM_OFF);
                    if im0 == 0 { saw_first = true; }
                    if im0 + cur == m { saw_last = true; }
                    im0 += cur;
                    n_slices += 1;
                }
                assert_eq!(im0, m);
                assert!(saw_first && saw_last && n_slices >= 1);
            }
        }
    }
}

#[test]
fn test_ds4_tp3_uneven_sharding_exact_partition_and_parity() {
    use super::constants::{
        ds4_dspark_expert_shard, ds4_engram_max, ds4_engram_shard, ds4_group_shard,
        ds4_head_shard, ds4_index_head_max, ds4_index_head_shard, ds4_sh_inter_shard,
        ds4_supports_tp, ds4_vocab_max, ds4_vocab_shard, DSPARK_EXPERTS, HIDDEN_DIM, MOE_INTER,
        N_HEADS, N_INDEX_HEADS, O_GROUPS, O_LORA_RANK, VOCAB_SIZE,
    };
    use dyalith_config::maya_config::{resolve_dspark_vram_experts_schedule, static_arena_exact_bytes};

    assert!(ds4_supports_tp(1));
    assert!(ds4_supports_tp(2));
    assert!(ds4_supports_tp(3));
    assert!(ds4_supports_tp(4));
    assert!(!ds4_supports_tp(0));
    assert!(!ds4_supports_tp(9));

    // Exact TP=3 partitions
    let groups: Vec<_> = (0..3).map(|r| ds4_group_shard(r, 3)).collect();
    assert_eq!(groups, vec![(0, 3), (3, 3), (6, 2)]);
    let heads: Vec<_> = (0..3).map(|r| ds4_head_shard(r, 3)).collect();
    assert_eq!(heads, vec![(0, 24), (24, 24), (48, 16)]);
    assert!(heads.iter().all(|&(_, h)| h % 8 == 0));

    let iheads: Vec<_> = (0..3).map(|r| ds4_index_head_shard(r, 3)).collect();
    assert_eq!(iheads, vec![(0, 11), (11, 11), (22, 10)]);
    assert_eq!(ds4_index_head_max(3), 11);

    let shs: Vec<_> = (0..3).map(|r| ds4_sh_inter_shard(r, 3)).collect();
    assert_eq!(shs, vec![(0, 768), (768, 768), (1536, 768)]);

    let engs: Vec<_> = (0..3).map(|r| ds4_engram_shard(r, 3)).collect();
    assert_eq!(engs, vec![(0, 8576), (8576, 8512), (17088, 8512)]);
    assert_eq!(ds4_engram_max(3), 8576);
    assert!(engs.iter().all(|&(_, n)| n % 64 == 0));

    let vocs: Vec<_> = (0..3).map(|r| ds4_vocab_shard(r, 3)).collect();
    assert_eq!(vocs, vec![(0, 43_136), (43_136, 43_072), (86_208, 43_072)]);
    assert_eq!(ds4_vocab_max(3), 43_136);
    assert!(vocs.iter().all(|&(_, v)| v % 64 == 0));
    assert_eq!(vocs.iter().map(|&(_, v)| v).sum::<usize>(), VOCAB_SIZE);

    let exps: Vec<_> = (0..3).map(|r| ds4_dspark_expert_shard(r, 3)).collect();
    assert_eq!(exps, vec![(0, 43), (43, 43), (86, 42)]);
    assert_eq!(exps.iter().map(|&(_, e)| e).sum::<usize>(), DSPARK_EXPERTS);

    // TP=1,2,4 unchanged from uniform division
    for tp in [1usize, 2, 4] {
        for r in 0..tp {
            assert_eq!(ds4_group_shard(r, tp), (r * (O_GROUPS / tp), O_GROUPS / tp));
            assert_eq!(ds4_head_shard(r, tp), (r * (N_HEADS / tp), N_HEADS / tp));
            assert_eq!(ds4_index_head_shard(r, tp), (r * (N_INDEX_HEADS / tp), N_INDEX_HEADS / tp));
            assert_eq!(ds4_sh_inter_shard(r, tp), (r * (MOE_INTER / tp), MOE_INTER / tp));
            assert_eq!(ds4_engram_shard(r, tp), (r * (5 * HIDDEN_DIM / tp), 5 * HIDDEN_DIM / tp));
            assert_eq!(ds4_vocab_shard(r, tp), (r * (VOCAB_SIZE / tp), VOCAB_SIZE / tp));
            assert_eq!(ds4_dspark_expert_shard(r, tp), (r * (DSPARK_EXPERTS / tp), DSPARK_EXPERTS / tp));
        }
    }

    // Verify padded vocab batch AllGather unpack reproduces exact [m, VOCAB_SIZE] matrix on TP=3!
    let m = 3usize;
    let v_stride = ds4_vocab_max(3);
    let mut flat = vec![-999.0f32; 3 * m * v_stride];
    for r in 0..3 {
        let (rs, rl) = ds4_vocab_shard(r, 3);
        for mi in 0..m {
            for j in 0..rl {
                flat[(r * m + mi) * v_stride + j] = ((mi * VOCAB_SIZE + rs + j) as f32) * 0.001;
            }
        }
    }
    let mut row = vec![0.0f32; VOCAB_SIZE];
    for mi in 0..m {
        for r in 0..3 {
            let (rs, rl) = ds4_vocab_shard(r, 3);
            let s_off = (r * m + mi) * v_stride;
            row[rs..rs + rl].copy_from_slice(&flat[s_off..s_off + rl]);
        }
        for j in 0..VOCAB_SIZE {
            assert_eq!(row[j], ((mi * VOCAB_SIZE + j) as f32) * 0.001);
        }
    }

    // Verify `wo_b` K-dim split `[3072, 3072, 2048]` sums exactly to full `O_GROUPS * O_LORA_RANK = 8192`.
    let total_k = O_GROUPS * O_LORA_RANK;
    let mut k_sum = 0usize;
    for r in 0..3 {
        let (gs, gl) = ds4_group_shard(r, 3);
        assert_eq!(gs * O_LORA_RANK, k_sum);
        k_sum += gl * O_LORA_RANK;
    }
    assert_eq!(k_sum, total_k);

    // Verify Rank-0 arena sizing grows safely for uneven TP=3 (`3/8` attn + `1/3` FFN + `43` DSpark experts).
    let sched3_mxfp4 = resolve_dspark_vram_experts_schedule(3, false);
    let arena3_mxfp4 = static_arena_exact_bytes(3, 40, 65_536, false, true, true, sched3_mxfp4, true);
    let arena4_mxfp4 = static_arena_exact_bytes(
        4,
        40,
        65_536,
        false,
        true,
        true,
        resolve_dspark_vram_experts_schedule(4, false),
        true,
    );
    assert!(arena3_mxfp4 > arena4_mxfp4, "TP=3 arena ({arena3_mxfp4}) must exceed TP=4 ({arena4_mxfp4})");
    assert_eq!(arena3_mxfp4 % (2 * 1024 * 1024), 0);
    let arena3_iq2 = static_arena_exact_bytes(
        3,
        40,
        65_536,
        true,
        false,
        true,
        resolve_dspark_vram_experts_schedule(3, true),
        false,
    );
    assert!(arena3_iq2 > arena4_mxfp4);
}
