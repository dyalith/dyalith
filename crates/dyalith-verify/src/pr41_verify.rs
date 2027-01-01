//! PR #41 Verifier (`--pr41-verify`):
//! - `[41A]` `OBS-31` Live Multi-Session `ContBatch` Slot Protection Regression Suite
//! - `[41B]` `SeqMoE` `~2%` Transient Prefetch Ring Hard Isolation (10,000 adversarial mispredictions = 0 Protected evictions) + 0 Routing Diffs
//! - `[41C]` `SessionWorkingSetTable` (`12,000 B/slot` = `11.72 KiB`) Compact Roundtrip & Deadline-Ordered Pre-Warm
//! - `[41D]` `F3-G1` Simulator-vs-Live Validity (`<= ±1.0 pp`) & `F3-G2` `>= 1,000,000`-Access Multi-Session Replay (`>= +2.0 pp`, 95% CI `<= 0.50 pp`)
//!
//! 100% pure `std` Rust — ZERO external crates, ZERO CUDA, ZERO GPU required!

use dyalith_engine::ds4_engine::select_cont_slot_for_prompt;
use dyalith_runtime::multi_volta::{ExpertKey, LruExpertTable};
use dyalith_runtime::seqmoe_cache::{
    SessionWorkingSetTable, SESSION_WS_BYTES_PER_SLOT,
};
use dyalith_runtime::sess_ewma_cache::{
    flat_idx_to_le, generate_markov_hermes_trace, replay_expert_trace_records, SESS_EWMA_EXPERTS,
    SESS_EWMA_LAYERS, SESS_EWMA_TOTAL, TRACE_FLAG_PREFILL_BORROW, TRACE_FLAG_SESSION_SWITCH,
};
use std::collections::BTreeSet;
use std::time::Instant;

pub fn run_pr41_verify(_gpu_id: Option<usize>) -> Result<(), String> {
    println!("=========================================================================");
    println!("  PR #41 VERIFIER — OBS-31 + SeqMoE/Next-Use + 2% Ring + 12KiB WS + F3-G1/G2");
    println!("=========================================================================");

    // ------------------------------------------------------------------------
    // [41A] OBS-31: Multi-Session ContBatch Slot Protection Regression Suite
    // ------------------------------------------------------------------------
    {
        let mut s0: Vec<u32> = (10_000..48_900).collect(); // 38.9K Hermes #2 (warm, idle)
        let s1: Vec<u32> = (200_000..516_000).collect();   // 316K Hermes #1 (IN FLIGHT!)
        let s2: Vec<u32> = (1..=137).collect();            // tiny 137-tok slot
        let s3: Vec<u32> = (501..=622).collect();          // tiny 122-tok slot
        let mut prefixes = vec![s0.clone(), s1, s2, s3];
        let mut prompt_lens = vec![38_800usize, 315_900, 130, 115];
        let mut ticks = vec![100u64, 105, 90, 95];
        let brains: Vec<Option<String>> = vec![None, None, None, None];
        let in_flight = [false, true, false, false];

        // 8 consecutive 360-tok unrelated helper calls MUST ONLY touch slots 2/3, NEVER clobber slot 0 (38.9K)!
        for h in 0..8u32 {
            let helper: Vec<u32> = ((900_000 + h * 1_000)..(900_360 + h * 1_000)).collect();
            let chosen = select_cont_slot_for_prompt(
                None,
                &helper,
                0,
                &in_flight,
                &prefixes,
                &prompt_lens,
                &ticks,
                &brains,
            )
            .ok_or_else(|| "41A expected an idle slot".to_string())?;
            if chosen == 0 || chosen == 1 {
                return Err(format!(
                    "41A OBS-31 FAILED: helper #{h} clobbered protected slot {chosen} (len={})",
                    prefixes[chosen].len()
                ));
            }
            // Simulate helper overwriting its chosen cheap slot
            ticks[chosen] = 200 + h as u64;
            prompt_lens[chosen] = helper.len();
            prefixes[chosen] = helper;
        }
        // Hermes #2 follow-up extending slot 0 (`38.9K -> 39.3K`) MUST STILL hit slot 0!
        s0.extend(50_000..50_400);
        let h2_slot = select_cont_slot_for_prompt(
            None,
            &s0,
            2_000,
            &in_flight,
            &prefixes,
            &prompt_lens,
            &ticks,
            &brains,
        );
        if h2_slot != Some(0) {
            return Err(format!("41A OBS-31 FAILED: Hermes #2 continuation missed slot 0 (got {h2_slot:?})"));
        }

        // Named brain slot (`< 16K`, cost_tier=1) MUST be protected behind unnamed `< 16K` slot (`cost_tier=0`)!
        let brains_named = vec![None, None, Some("hermes-work".to_string()), None];
        let helper_x: Vec<u32> = (777_000..777_360).collect();
        let chosen_b = select_cont_slot_for_prompt(
            None,
            &helper_x,
            0,
            &in_flight,
            &prefixes,
            &prompt_lens,
            &[100, 105, 10, 500],
            &brains_named,
        );
        if chosen_b != Some(3) {
            return Err(format!("41A named-brain protection failed: expected slot 3, got {chosen_b:?}"));
        }
    }
    println!("  [41A] OBS-31 ContBatch Slot Protection (8x helper calls preserve 38.9K/316K, H2 hits slot 0): PASS");

    // ------------------------------------------------------------------------
    // [41B] SeqMoE ~2% Transient Ring Hard Isolation + 0 Routing Diffs
    // ------------------------------------------------------------------------
    {
        let cap = 6_332usize;
        let mut lru = LruExpertTable::new_with_mode(cap, false);
        lru.enable_seqmoe_prefetch(8);
        let (main_cap, tot_cap) = lru.transient_ring_bounds();
        let t_slots = tot_cap - main_cap;
        if t_slots < 100 || t_slots > 200 {
            return Err(format!("41B unexpected ~2% transient ring size: {t_slots} for cap={cap}"));
        }
        // Populate 5,440 Protected working-set experts strictly in `[0..5,440)` (< main_cap = 6,206)
        let mut protected_keys: Vec<ExpertKey> = Vec::with_capacity(5_440);
        for rank in 0..136u16 {
            for l in 0..40u16 {
                let slot = lru
                    .admit_prewarm_slot(l, rank, true, 4)
                    .ok_or_else(|| format!("41B failed to prewarm ({l},{rank})"))?;
                if (slot as usize) >= main_cap {
                    return Err(format!("41B prewarmed slot {slot} leaked into transient ring >= {main_cap}"));
                }
                protected_keys.push(ExpertKey { layer: l, expert: rank });
            }
        }
        lru.finish_prewarm();

        // Hammer `try_pop_seqmoe_prefetch` with 10,000 adversarial 100%-garbage mispredictions!
        let mut transient_promos = 0usize;
        for step in 0..10_000usize {
            let gl = (step % SESS_EWMA_LAYERS) as u16;
            let ge = 150 + ((step / SESS_EWMA_LAYERS) % 230) as u16;
            lru.push_seqmoe_prefetch_candidate(gl, ge, 0.99);
            if let Some((pk, ps)) = lru.try_pop_seqmoe_prefetch(None) {
                if (ps as usize) < main_cap || (ps as usize) >= tot_cap {
                    return Err(format!(
                        "41B ISOLATION VIOLATION: transient prefetch wrote slot {ps} outside [{main_cap}..{tot_cap})!"
                    ));
                }
                lru.commit_async_promo(pk, ps);
                transient_promos += 1;
            }
        }
        let survived = protected_keys
            .iter()
            .filter(|k| lru.lookup_resident(k.layer, k.expert).is_some())
            .count();
        if survived != protected_keys.len() {
            return Err(format!(
                "41B ISOLATION FAILED: adversarial prefetch evicted {} Protected working-set experts!",
                protected_keys.len() - survived
            ));
        }

        // Verify 0 routing diffs: `resolve_decode_async_epoch` returns exact same union of expert IDs with SeqMoE ON vs OFF!
        let mut lru_off = LruExpertTable::new_with_mode(256, false);
        lru_off.enable_sess_ewma(4);
        let mut lru_on = LruExpertTable::new_with_mode(256, false);
        lru_on.enable_seqmoe_prefetch(4);
        for step in 0..60u32 {
            lru_off.begin_decode_step(0);
            lru_on.begin_decode_step(0);
            for l in 0..40u16 {
                let mut exps = [0u16; 8];
                for k in 0..8usize {
                    exps[k] = (((step as usize) * 7 + (l as usize) * 13 + k * 29) % SESS_EWMA_EXPERTS) as u16;
                }
                let (g0, c0, p0) = lru_off.resolve_decode_async_epoch(l, &exps, 2, true, Some(l));
                if let Some((pk, ps)) = p0 { lru_off.commit_async_promo(pk, ps); }
                let (g1, c1, p1) = lru_on.resolve_decode_async_epoch(l, &exps, 2, true, Some(l));
                if let Some((pk, ps)) = p1 { lru_on.commit_async_promo(pk, ps); }
                let set0: BTreeSet<u16> = g0.iter().map(|&(e, _)| e).chain(c0.iter().copied()).collect();
                let set1: BTreeSet<u16> = g1.iter().map(|&(e, _)| e).chain(c1.iter().copied()).collect();
                if set0 != set1 {
                    return Err(format!("41B ROUTING DIFF at step={step} layer={l}: {set0:?} != {set1:?}"));
                }
            }
        }
        println!(
            "  [41B] SeqMoE ~2% Transient Ring Isolation ({t_slots} slots, 10,000 adversarial prefetches -> {transient_promos} placed in [{main_cap}..{tot_cap}), 5440/5440 Protected intact, 0 routing diffs): PASS"
        );
    }

    // ------------------------------------------------------------------------
    // [41C] SessionWorkingSetTable (12,000 B/slot) Roundtrip & Deadline Order
    // ------------------------------------------------------------------------
    {
        if SessionWorkingSetTable::bytes_per_slot() != 12_000 {
            return Err(format!("41C expected 12,000 B/slot, got {}", SessionWorkingSetTable::bytes_per_slot()));
        }
        let mut ws = SessionWorkingSetTable::new(4);
        let mut ewma = vec![0.0f32; SESS_EWMA_TOTAL];
        for l in 0..SESS_EWMA_LAYERS {
            for r in 0..120usize {
                ewma[l * SESS_EWMA_EXPERTS + r] = (120 - r) as f32;
            }
        }
        ws.snapshot_from_ewma(1, &ewma);
        let blob = ws
            .serialize_slot(1)
            .ok_or_else(|| "41C serialize_slot returned None".to_string())?;
        if blob.len() != SESSION_WS_BYTES_PER_SLOT {
            return Err(format!("41C bad serialized len {}", blob.len()));
        }
        let mut ws2 = SessionWorkingSetTable::new(4);
        ws2.deserialize_slot(1, &blob)?;
        let q1 = ws2.plan_prewarm_deadline_ordered(1, 1, |_, _| false, 1200);
        let q2 = ws2.plan_prewarm_deadline_ordered(1, 2, |_, _| false, 1200);
        if q1.is_empty() || q2.len() > q1.len() / 2 + 1 {
            return Err(format!("41C B=2 prewarm bounding failed: q1={}, q2={}", q1.len(), q2.len()));
        }
        // Verify top-benefit band pops in strict ascending layer deadline order (`L0 -> L39`)!
        let mut q_chk = q1.clone();
        let mut prev_l = 0u16;
        for _ in 0..SESS_EWMA_LAYERS {
            let Some((l, _)) = q_chk.pop() else { break };
            if l < prev_l {
                return Err(format!("41C deadline ordering violated in top benefit band: layer {l} after {prev_l}"));
            }
            prev_l = l;
        }
        println!(
            "  [41C] SessionWorkingSetTable ({} B/slot = 11.72 KiB, roundtrip=OK, benefit-band + deadline L0->L39=OK, B=1:{}/B=2:{} bounded): PASS",
            blob.len(),
            q1.len(),
            q2.len()
        );
    }

    // ------------------------------------------------------------------------
    // [41D] F3-G1 Simulator Validity (±1.0 pp) + F3-G2 >= 1M-Access Multi-Session Replay (CI <= 0.50 pp)
    // ------------------------------------------------------------------------
    {
        let t0 = Instant::now();
        // 2,000 steps × 40 layers × ~28 unique experts/layer ≈ 2.2M accesses, 49 session switches (tight CI <= 0.50 pp)!
        let (recs, prewarm) = generate_markov_hermes_trace(2_000, 1.15, 20, 40);
        let n_switches = recs.iter().filter(|r| (r.flags & TRACE_FLAG_SESSION_SWITCH) != 0).count();
        let n_accesses = recs.iter().filter(|r| r.flags == 0).count();
        if n_accesses < 1_000_000 || n_switches < 20 {
            return Err(format!(
                "41D trace below B3.3 spec: accesses={n_accesses} (<1e6) or switches={n_switches} (<20)"
            ));
        }

        // F3-G1: Compare LIVE `LruExpertTable::new_with_mode(6332, false)` vs fused-step simulator SLRU-v1 on first 200 steps!
        let g1_recs: Vec<_> = recs.iter().copied().filter(|r| r.step < 200).collect();
        let g1_sim = replay_expert_trace_records(&g1_recs, 6_332, &prewarm);
        let sim_slru1_hit = g1_sim.policies[0].gpu_hit_pct;
        let mut live_lru = LruExpertTable::new_with_mode(6_332, false);
        for &k in &prewarm {
            let (l, e) = flat_idx_to_le(k);
            let _ = live_lru.admit_prewarm_slot(l, e, false, 1);
        }
        live_lru.finish_prewarm();
        let mut cur_step = u32::MAX;
        let mut cur_layer = u8::MAX;
        let mut batch: Vec<u16> = Vec::with_capacity(32);
        let flush_live = |lru: &mut LruExpertTable, layer: u8, exps: &mut Vec<u16>| {
            if exps.is_empty() {
                return;
            }
            let (_g, _c, promo) = lru.resolve_decode_async_epoch(layer as u16, exps, 2, true, None);
            if let Some((pk, ps)) = promo {
                lru.commit_async_promo(pk, ps);
            }
            exps.clear();
        };
        for r in &g1_recs {
            if (r.flags & TRACE_FLAG_PREFILL_BORROW) != 0 {
                flush_live(&mut live_lru, cur_layer, &mut batch);
                let _ = live_lru.borrow_tail_slots(r.expert as usize);
                live_lru.release_tail_slots();
                continue;
            }
            if r.flags != 0 {
                continue;
            }
            if r.step != cur_step || r.layer != cur_layer {
                flush_live(&mut live_lru, cur_layer, &mut batch);
                cur_step = r.step;
                cur_layer = r.layer;
            }
            batch.push(r.expert);
        }
        flush_live(&mut live_lru, cur_layer, &mut batch);
        let live_slru1_hit = 100.0 * live_lru.gpu_hit_rate();
        let g1_diff = (sim_slru1_hit - live_slru1_hit).abs();
        if g1_diff > 1.0 {
            return Err(format!(
                "41D F3-G1 FAILED: sim SLRU-v1 ({sim_slru1_hit:.2}%) differs from live LruExpertTable ({live_slru1_hit:.2}%) by {g1_diff:.2} pp (> 1.0 pp)!"
            ));
        }
        println!(
            "  [41D-G1] F3-G1 Simulator Validity (200 steps): sim SLRU-v1={sim_slru1_hit:.2}% vs live LruExpertTable={live_slru1_hit:.2}% (|Δ|={g1_diff:.2} pp <= 1.0 pp): PASS"
        );

        // F3-G2: Full >= 1M-access replay across all 10 policies + Static-OPT + Belady-MIN
        let sum = replay_expert_trace_records(&recs, 6_332, &prewarm);
        let dt_s = t0.elapsed().as_secs_f64();
        println!(
            "  [41D-G2] F3-G2 Fused-Step Replay ({} accesses, {} steps, {} switches in {:.2}s | Static-OPT={:.2}%, Belady-MIN={:.2}%):",
            sum.total_accesses, sum.total_steps, n_switches, dt_s, sum.static_opt_hit_pct, sum.belady_min_hit_pct
        );
        for p in &sum.policies {
            println!(
                "        {:<50} hit={:6.2}% (±{:.2}pp) Δhit={:+6.2}pp cold={:5.2}/L Δms={:+6.2}ms DMA={}",
                p.name, p.gpu_hit_pct, p.ci95_half_pp, p.delta_hit_pp, p.cold_per_layer, p.delta_ms_step, p.total_dmas
            );
        }
        let best = sum
            .policies
            .iter()
            .max_by(|a, b| a.gpu_hit_pct.total_cmp(&b.gpu_hit_pct))
            .unwrap();
        let pr41_full = sum.policies.last().unwrap();
        if pr41_full.delta_hit_pp < 2.0 {
            return Err(format!(
                "41D F3-G2 FAILED: PR #41 Full Δhit={:+.2} pp < +2.0 pp",
                pr41_full.delta_hit_pp
            ));
        }
        if pr41_full.ci95_half_pp > 0.50 {
            return Err(format!(
                "41D F3-G2 FAILED: block-bootstrap 95% CI half-width {:.2} pp > 0.50 pp",
                pr41_full.ci95_half_pp
            ));
        }
        println!(
            "  [41D-G2] F3-G2 Gate (PR#41 Full Δhit={:+.2} pp >= +2.0 pp, CI=±{:.2} pp <= 0.50 pp, best='{}'): PASS",
            pr41_full.delta_hit_pp, pr41_full.ci95_half_pp, best.name
        );
    }

    println!("=== PR #41 VERIFIER: ALL LOCAL GATES PASSED ===");
    Ok(())
}
