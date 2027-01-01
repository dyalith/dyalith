use super::*;
use std::thread;
use std::sync::Arc;
use dyalith_exact_moe::exact_moe::{f32_to_bf16_rne, BinnedAcc16, ExactDyadicSum};

#[test]
fn test_lru_expert_table_pinning_and_eviction() {
    let mut lru = LruExpertTable::new(8);
    let (s1, m1) = lru.resolve_batch(0, &[10, 20, 30, 40, 50, 60]);
    assert_eq!(m1.len(), 6);
    assert_eq!(s1, vec![0, 1, 2, 3, 4, 5]);
    // Second call hits all 6!
    let (s2, m2) = lru.resolve_batch(0, &[10, 20, 30, 40, 50, 60]);
    assert!(m2.is_empty());
    assert_eq!(s2, s1);
    // Third call with 4 new + 2 pinned (10, 20): must fill 6,7 then evict 30,40 — NEVER evict 10 or 20!
    let (s3, m3) = lru.resolve_batch(0, &[10, 20, 70, 80, 90, 100]);
    assert_eq!(m3.len(), 4);
    assert_eq!(s3[0], 0);
    assert_eq!(s3[1], 1);
    // All 6 slots in batch must be distinct!
    let uniq: std::collections::HashSet<u32> = s3.iter().copied().collect();
    assert_eq!(uniq.len(), 6);
}

#[test]
fn test_lru_2hit_admission_cpu_offload() {
    let mut lru = LruExpertTable::new(6);
    // Seed 6 hot experts via standard resolve_batch
    let (_, _) = lru.resolve_batch(0, &[1, 2, 3, 4, 5, 6]);
    // 1st cold miss on expert 99 -> MUST offload to AVX-512 CPU (0 VRAM eviction, 0 DMA!)
    let (gpu1, cpu1, up1) = lru.resolve_batch_with_admission(0, &[1, 99], 2);
    assert_eq!(gpu1.len(), 1);
    assert_eq!(cpu1, vec![99]);
    assert!(up1.is_empty());
    assert_eq!(lru.lookup_resident(0, 99), None);
    assert_eq!(lru.resident_count(), 6);
    // 2nd hit on expert 99 -> NOW promoted into VRAM (seen=2 > victim_freq=1)!
    let (gpu2, cpu2, up2) = lru.resolve_batch_with_admission(0, &[1, 99], 2);
    assert_eq!(gpu2.len(), 2);
    assert!(cpu2.is_empty());
    assert_eq!(up2.len(), 1);
    assert!(lru.lookup_resident(0, 99).is_some());
}

#[test]
fn test_tinylfu_zero_thrash_oversubscribed() {
    // Working set of 10 experts on a 6-slot cache: plain LRU collapses to 0% hit rate;
    // W-TinyLFU frequency-guarded eviction MUST keep the 6 resident slots pinned with 0 thrashing!
    let mut lru = LruExpertTable::new(6);
    for _ in 0..4 {
        for e in 0..6u16 {
            let _ = lru.resolve_batch_with_admission(0, &[e], 2);
        }
    }
    let misses_before = lru.misses;
    let mut hits = 0usize;
    let mut total = 0usize;
    for _pass in 0..3 {
        for e in 0..10u16 {
            let (gpu, cpu, up) = lru.resolve_batch_with_admission(0, &[e], 2);
            assert!(up.is_empty(), "cold/equal-freq expert {e} must NOT thrash hotter resident slots!");
            if !gpu.is_empty() {
                hits += 1;
            } else {
                assert_eq!(cpu, vec![e]);
            }
            total += 1;
        }
    }
    assert_eq!(lru.misses, misses_before, "ZERO DMA evictions allowed when cache holds hotter experts!");
    assert_eq!(hits, 18); // exact optimal 6/10 * 30 = 18!
    assert_eq!(total, 30);
}

#[test]
fn test_slru_honest_hit_rate_topic_switch_and_async_promo() {
    let mut lru = LruExpertTable::new(16);
    // Warm topic A (experts 0..16) twice so Protected fills (12 slots) + Probation (4 slots)
    for _ in 0..3 {
        for e in 0..16u16 {
            let _ = lru.resolve_batch_with_admission(0, &[e], 2);
        }
    }
    lru.reset_stats();
    // Verify honest hit rate includes cpu_offloads in denominator!
    let (gpu1, cpu1, promo1) = lru.resolve_decode_async(0, &[0, 100, 101], 2, true);
    assert_eq!(gpu1.len(), 1);
    assert_eq!(cpu1, vec![100, 101]);
    assert!(promo1.is_none()); // seen=1 < admit_hits=2 and cache full
    assert!((lru.gpu_hit_rate() - (1.0 / 3.0)).abs() < 1e-6, "honest gpu_hit_rate must be 1/3, got {}", lru.gpu_hit_rate());
    assert!((lru.cpu_offload_rate() - (2.0 / 3.0)).abs() < 1e-6);
    assert_eq!(lru.dma_miss_rate(), 0.0);

    // Advance >= 64 ticks on a new topic B (experts 200..210) so old Probation slots go stale!
    for step in 0..80u16 {
        let e = 200 + (step % 8);
        let (_, _, promo) = lru.resolve_decode_async(0, &[e], 2, true);
        if let Some((key, slot)) = promo {
            // While in flight, slot must NOT be visible in map yet!
            assert_eq!(lru.lookup_resident(key.layer, key.expert), None);
            lru.commit_async_promo(key, slot);
            assert_eq!(lru.lookup_resident(key.layer, key.expert), Some(slot));
        }
    }
    // All 8 new topic-B experts must have smoothly migrated into VRAM SLRU!
    let mut resident_b = 0usize;
    for e in 200..208u16 {
        if lru.lookup_resident(0, e).is_some() {
            resident_b += 1;
        }
    }
    assert_eq!(resident_b, 8, "SLRU must adapt completely to new topic B without fossilizing!");
}

#[test]
fn test_slru_v2_prewarm_protection_and_topic_switch() {
    // Simulate MXFP4-like 1,360-slot profile-prewarmed pool (40 layers × 34 experts/layer)
    let mut lru = LruExpertTable::new_with_mode(1360, true);
    for l in 0..40u16 {
        for r in 0..34u16 {
            let protect = r < 25;
            let prior = if r < 11 { 4 } else if protect { 3 } else { 2 };
            assert!(lru.admit_prewarm_slot(l, r, protect, prior).is_some());
        }
    }
    lru.finish_prewarm();

    // Step 1..5: random 2-hit cold noise in Layer 0 MUST NOT evict Layer 0's hottest prewarmed expert (0)!
    for _ in 0..2 {
        let (_, _, promo) = lru.resolve_decode_async(0, &[200, 201], 2, true);
        assert!(promo.is_none(), "2-hit noise must NOT evict fresh profile-prewarmed SLRU v2 experts!");
    }
    assert!(lru.lookup_resident(0, 0).is_some(), "Layer 0 hottest profile expert must stay resident!");

    // Repeated truly-hot new-topic expert (seen=6 > 4+1) MUST cleanly promote!
    let mut promoted_hot = false;
    for _ in 0..6 {
        let (_, _, promo) = lru.resolve_decode_async(0, &[250], 3, true);
        if let Some((key, slot)) = promo {
            assert_eq!(key.expert, 250);
            lru.commit_async_promo(key, slot);
            promoted_hot = true;
            break;
        }
    }
    assert!(promoted_hot, "genuinely hot new-topic expert (seen>=3 > Probation prior=2) must promote!");
    assert!(lru.lookup_resident(0, 0).is_some(), "Protected Zipf head must survive Probation replacement!");
}

#[test]
fn test_numa_expert_store_allocate_and_slices() {
    let st = NumaExpertStore::allocate(0, 1, 2, 10, EXP_TOTAL_BYTES, EXP_PACKED_STRIDE).unwrap();
    assert_eq!(st.packed_bytes(0, 9).is_none(), true);
    assert_eq!(st.packed_bytes(0, 10).unwrap().len(), EXP_TOTAL_BYTES);
    let (w1, s1, w3, s3, w2, s2) = st.mxfp4_slices(0, 11).unwrap();
    assert_eq!(w1.len(), EXP_W1_BYTES);
    assert_eq!(s1.len(), EXP_S1_BYTES);
    assert_eq!(w3.len(), EXP_W1_BYTES);
    assert_eq!(s3.len(), EXP_S1_BYTES);
    assert_eq!(w2.len(), EXP_W2_BYTES);
    assert_eq!(s2.len(), EXP_S2_BYTES);
    assert_eq!(st.packed_bytes(0, 12).is_none(), true);
}

#[test]
fn test_numa_expert_store_2bit_tp4_and_divisible_views() {
    use dyalith_exact_moe::exact_moe::{exact_mxfp4_2bit_phase1_rows_cpu, exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw, CpuExactAct16};
    use dyalith_core::dtype::f32_to_f16;

    let hidden = 256usize;
    let full_inter = 2304usize;
    let inter_loc = 576usize;
    let mut st = 0x2401_BEEF_CAFEu64;
    let mut rng = || -> u64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st
    };
    let mut w1 = vec![0u8; full_inter * (hidden / 2)];
    let mut s1 = vec![120u8; full_inter * (hidden / 32)];
    let mut w3 = vec![0u8; full_inter * (hidden / 2)];
    let mut s3 = vec![120u8; full_inter * (hidden / 32)];
    let mut w2 = vec![0u8; hidden * (full_inter / 2)];
    let mut s2 = vec![120u8; hidden * (full_inter / 32)];
    for arr in [&mut w1, &mut w3, &mut w2] {
        for b in arr.iter_mut() { *b = (rng() >> 56) as u8; }
    }
    for arr in [&mut s1, &mut s3, &mut s2] {
        for (i, sb) in arr.iter_mut().enumerate() {
            *sb = if i % 113 == 0 { 115 } else if i % 157 == 0 { 125 } else { [119u8, 120, 121][i % 3] };
        }
    }
    let layout_ep = Expert2BitLayout::new(hidden, full_inter, 0);
    let store_ep = NumaExpertStore2Bit::from_raw_experts_for_test(0, 1, 1, 0, layout_ep, full_inter, |_, _| {
        (w1.clone(), s1.clone(), w3.clone(), s3.clone(), w2.clone(), s2.clone())
    }).unwrap();

    let stores_tp: Vec<NumaExpertStore2Bit> = (0..4)
        .map(|r| {
            let lay = Expert2BitLayout::new(hidden, inter_loc, r * inter_loc);
            NumaExpertStore2Bit::from_raw_experts_for_test(0, 1, 1, 0, lay, full_inter, |_, _| {
                (w1.clone(), s1.clone(), w3.clone(), s3.clone(), w2.clone(), s2.clone())
            }).unwrap()
        })
        .collect();

    let x_f16: Vec<u16> = (0..hidden).map(|i| f32_to_f16((((i as i32 * 37) % 101 - 50) as f32) * 0.05)).collect();
    let act_x = CpuExactAct16::from_f16_row(&x_f16);
    let rw = 0.43125f32;

    // Full EP=4 via NumaExpertStore2Bit
    let (ep1, ep3, ep2) = store_ep.expert_view(0, 0).unwrap();
    let mut h_ep = vec![0u16; full_inter];
    unsafe {
        exact_mxfp4_2bit_phase1_rows_cpu(&[&act_x], &[&x_f16[..]], ep1, ep3, 0, full_inter, full_inter, 0, 0, h_ep.as_mut_ptr());
    }
    let act_hep = CpuExactAct16::from_bf16_row(&h_ep);
    let mut y_ep = vec![ExactDyadicSum::zero(); hidden];
    unsafe {
        exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_hep], &[&h_ep[..]], ep2, 0, hidden, &[(0, rw)], hidden, &mut y_ep);
    }

    // TP=4 (4×576) with Rank 0 split via Divisible Expert `[0..256]` + zero-copy tail `[256..576]`!
    let mut rank_b16: Vec<Vec<BinnedAcc16>> = Vec::new();
    for r in 0..4 {
        let (t1, t3, t2) = stores_tp[r].expert_view(0, 0).unwrap();
        let mut h_tp = vec![0u16; inter_loc];
        unsafe {
            exact_mxfp4_2bit_phase1_rows_cpu(&[&act_x], &[&x_f16[..]], t1, t3, 0, inter_loc, inter_loc, 0, 0, h_tp.as_mut_ptr());
        }
        assert_eq!(&h_tp[..], &h_ep[r * inter_loc..(r + 1) * inter_loc], "TP=4 rank {r} Phase 1 != EP!");
        if r == 0 {
            // Split rank 0 at div_k = 256: prefix `[0..256]` + zero-copy `expert_div_tail_view(0, 0, 256)`!
            let div_k = 256usize;
            let (d1, d3, d2) = stores_tp[0].expert_div_tail_view(0, 0, div_k).unwrap();
            let mut h_tail = vec![0u16; inter_loc - div_k];
            unsafe {
                exact_mxfp4_2bit_phase1_rows_cpu(&[&act_x], &[&x_f16[..]], d1, d3, 0, inter_loc - div_k, inter_loc - div_k, 0, 0, h_tail.as_mut_ptr());
            }
            assert_eq!(&h_tail[..], &h_tp[div_k..], "Divisible tail Phase 1 != full quarter!");
            let act_tail = CpuExactAct16::from_bf16_row(&h_tail);
            let mut y_tail = vec![ExactDyadicSum::zero(); hidden];
            unsafe {
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_tail], &[&h_tail[..]], d2, 0, hidden, &[(0, rw)], hidden, &mut y_tail);
            }
            // Prefix `[0..256]` using `t2` with `k = 256`, filtering rare blocks `< 8`:
            let mut w2_pre = vec![0u8; hidden * (div_k / 2)];
            let mut s2_pre = vec![0u8; hidden * (div_k / 32)];
            for row in 0..hidden {
                w2_pre[row * (div_k / 2)..(row + 1) * (div_k / 2)].copy_from_slice(&w2[row * (full_inter / 2)..row * (full_inter / 2) + div_k / 2]);
                s2_pre[row * (div_k / 32)..(row + 1) * (div_k / 32)].copy_from_slice(&s2[row * (full_inter / 32)..row * (full_inter / 32) + div_k / 32]);
            }
            let p_pre = dyalith_exact_moe::exact_moe::pack_mxfp4_matrix_2bit(hidden, div_k, &w2_pre, &s2_pre);
            let act_pre = CpuExactAct16::from_bf16_row(&h_tp[..div_k]);
            let mut y_pre = vec![ExactDyadicSum::zero(); hidden];
            unsafe {
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_pre], &[&h_tp[..div_k]], p_pre.as_ref(), 0, hidden, &[(0, rw)], hidden, &mut y_pre);
            }
            rank_b16.push(y_pre.iter().map(|a| a.to_binned16()).collect());
            rank_b16.push(y_tail.iter().map(|a| a.to_binned16()).collect());
        } else {
            let act_tp = CpuExactAct16::from_bf16_row(&h_tp);
            let mut y_tp = vec![ExactDyadicSum::zero(); hidden];
            unsafe {
                exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(&[&act_tp], &[&h_tp[..]], t2, 0, hidden, &[(0, rw)], hidden, &mut y_tp);
            }
            rank_b16.push(y_tp.iter().map(|a| a.to_binned16()).collect());
        }
    }
    for row in 0..hidden {
        let parts = [rank_b16[0][row], rank_b16[1][row], rank_b16[2][row], rank_b16[3][row], rank_b16[4][row]];
        use dyalith_exact_moe::exact_moe::exact_sum_binned16_fast_to_f32_rne;
    let got = exact_sum_binned16_fast_to_f32_rne(&parts).to_bits();
        let exp = y_ep[row].to_f32_rne().to_bits();
        assert_eq!(got, exp, "NumaExpertStore2Bit TP=4+Divisible row {row}: 0x{got:08x} != 0x{exp:08x}");
    }
}

#[test]
fn test_staging_ring_invariants_and_divisible_slices() {
    let mut ring = PreemptibleStagingRing::new(1365, 3);
    ring.begin_step();
    let k1 = ExpertKey { layer: 4, expert: 77 };
    let k2 = ExpertKey { layer: 2, expert: 12 };
    ring.enqueue_prefetch(k1, 4, 100);
    ring.enqueue_prefetch(k2, 2, 50);

    // EDF pops earlier deadline (`layer 2`) first!
    let (idx0, pop0, dl0) = ring.pop_next_prefetch_for_layer(0).unwrap();
    assert_eq!((pop0, dl0), (k2, 2));
    assert!(ring.slots[idx0].vram_slot >= 1365, "Invariant I1: staging slot strictly outside SLRU!");

    // Divisible Expert: 1/3 slice ready -> immediately usable on GPU (partial hit!)
    assert!(ring.lookup_and_pin(k2).is_none());
    ring.mark_slice_ready(idx0);
    let (vslot, rdy, tot) = ring.lookup_and_pin(k2).unwrap();
    assert_eq!((vslot, rdy, tot), (1365 + idx0 as u32, 1, 3));
    assert_eq!(ring.prefetch_hits_partial, 1);

    // Invariant I2: while pinned (`ref_cnt > 0`), slot cannot be recycled even after deadline passes!
    ring.mark_slice_ready(idx0);
    ring.mark_slice_ready(idx0);
    ring.release_layer(2);
    // After layer 2 released & cur_layer = 3 > deadline 2, slot is cleanly recyclable!
    let (idx1, pop1, _) = ring.pop_next_prefetch_for_layer(3).unwrap();
    assert_eq!(pop1, k1);
    assert_ne!(idx1, idx0); // empty free slot still preferred first!
}

#[test]
fn test_allreduce_hub_4_threads() {
    let hub = AllReduceHub::new(4);
    let mut handles = Vec::new();
    for r in 0..4usize {
        let h = Arc::clone(&hub);
        handles.push(thread::spawn(move || {
            let mut out = vec![0.0f32; 5120];
            let mut inp = vec![0.0f32; 5120];
            h.register_rank(r, out.as_mut_ptr(), inp.as_mut_ptr());
            for iter in 0..50usize {
                for i in 0..5120 {
                    out[i] = ((r + 1) as f32) * 0.5 + (iter as f32) + (i as f32) * 1e-3;
                }
                h.all_reduce_sum_f32(r, 5120);
                let expect0 = (0.5 + 1.0 + 1.5 + 2.0) + 4.0 * (iter as f32);
                assert!((inp[0] - expect0).abs() < 1e-4, "iter {iter}: {} vs {expect0}", inp[0]);
                let expect_last = expect0 + 4.0 * 5.119;
                assert!((inp[5119] - expect_last).abs() < 1e-3);
            }
            // Also test AllGather (6400 floats -> 25600)
            let mut ag_out = vec![(r + 10) as f32; 128];
            let mut ag_in = vec![0.0f32; 512];
            h.register_rank(r, ag_out.as_mut_ptr(), ag_in.as_mut_ptr());
            h.all_gather_f32(r, 128);
            for p in 0..4 {
                assert_eq!(ag_in[p * 128], (p + 10) as f32);
                assert_eq!(ag_in[p * 128 + 127], (p + 10) as f32);
            }
            // Test argmax & argmax2
            let (bv, bid) = h.all_reduce_argmax(r, (r as f32) * 3.0 + 1.0, (r * 32320 + 77) as u32);
            assert_eq!(bv, 10.0);
            assert_eq!(bid, 3 * 32320 + 77);
            let (bv2, bid2, sv2, sid2) = h.all_reduce_argmax2(
                r,
                (r as f32) * 3.0 + 1.0,
                (r * 32320 + 77) as u32,
                if r == 3 { 8.5 } else { 0.0 },
                (r * 32320 + 99) as u32,
            );
            assert_eq!(bv2, 10.0);
            assert_eq!(bid2, 3 * 32320 + 77);
            assert_eq!(sv2, 8.5);
            assert_eq!(sid2, 3 * 32320 + 99);
            // Cross-rank top-2 + exact tie check (rank 1 = 9.0@id10, rank 2 = 9.0@id20 -> top1=id10, top2=id20!)
            let (tbv, tbid, tsv, tsid) = h.all_reduce_argmax2(
                r,
                if r == 1 || r == 2 { 9.0 } else { 5.0 },
                (r * 100 + 10) as u32,
                1.0,
                (r * 100 + 50) as u32,
            );
            assert_eq!(tbv, 9.0);
            assert_eq!(tbid, 110);
            assert_eq!(tsv, 9.0);
            assert_eq!(tsid, 210);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_allreduce_hub_bf16_offset_and_fused_ag_transpose() {
    let hub = AllReduceHub::new(4);
    let pool = dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool::new(4);
    let mut handles = Vec::new();
    for r in 0..4usize {
        let h = Arc::clone(&hub);
        let p = Arc::clone(&pool);
        handles.push(thread::spawn(move || {
            // 2 ping-pong slots of 4096 BF16 elements (8192 bytes stride)
            let mut out_u16 = vec![0u16; 8192];
            let mut in_u16 = vec![0u16; 8192];
            h.register_rank(r, out_u16.as_mut_ptr() as *mut f32, in_u16.as_mut_ptr() as *mut f32);
            for slot in 0..2usize {
                let off_u16 = slot * 4096;
                for i in 0..4096 {
                    let v = ((r + 1) as f32) * (1.0 + slot as f32) + ((i % 7) as f32) * 0.25;
                    out_u16[off_u16 + i] = (v.to_bits() >> 16) as u16;
                }
                h.all_reduce_sum_bf16_offset(r, off_u16 * 2, 4096, &p);
                for i in [0usize, 13, 1024, 4095] {
                    let got = f32::from_bits((in_u16[off_u16 + i] as u32) << 16);
                    let exp = 10.0 * (1.0 + slot as f32) + 4.0 * ((i % 7) as f32) * 0.25;
                    assert!((got - exp).abs() < 0.05, "slot {slot} i={i}: {got} vs {exp}");
                }
            }
            // Fused AllGather + Transpose: m=16, n_loc=32 -> [16, 128]
            for mi in 0..16 {
                for c in 0..32 {
                    out_u16[mi * 32 + c] = ((r * 1000 + mi * 32 + c) & 0xFFFF) as u16;
                }
            }
            h.all_gather_transpose_bf16_parallel(r, 16, 32, &p);
            for mi in 0..16 {
                for rr in 0..4 {
                    for c in 0..32 {
                        assert_eq!(in_u16[mi * 128 + rr * 32 + c], ((rr * 1000 + mi * 32 + c) & 0xFFFF) as u16);
                    }
                }
            }
            // Also verify NUMA-local 2-dest path (`len = 32_768` inline + `len = 80_000` parallel_for)!
            for &big_len in &[32_768usize, 80_000usize] {
                let mut out_big = vec![0u16; big_len];
                let mut in_big = vec![0u16; big_len];
                for i in 0..big_len {
                    let v = ((r + 1) as f32) * 0.5 + ((i % 11) as f32) * 0.25;
                    out_big[i] = (v.to_bits() >> 16) as u16;
                }
                h.register_rank(r, out_big.as_mut_ptr() as *mut f32, in_big.as_mut_ptr() as *mut f32);
                h.all_reduce_sum_bf16_offset(r, 0, big_len, &p);
                for i in [0usize, 17, big_len / 2 - 1, big_len / 2, big_len - 1] {
                    let got = f32::from_bits((in_big[i] as u32) << 16);
                    let exp = 5.0 + 4.0 * ((i % 11) as f32) * 0.25;
                    assert!((got - exp).abs() < 0.05, "big_len={big_len} r={r} i={i}: {got} vs {exp}");
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_p2p_mode_resolution_and_any_rank_flag() {
    assert_eq!(resolve_p2p_ar_mode("off", true, true), P2pArMode::Off);
    assert_eq!(resolve_p2p_ar_mode("0", true, true), P2pArMode::Off);
    assert_eq!(resolve_p2p_ar_mode("auto", true, true), P2pArMode::Full4Gpu);
    assert_eq!(resolve_p2p_ar_mode("auto", true, false), P2pArMode::IntraSocket);
    assert_eq!(resolve_p2p_ar_mode("auto", false, false), P2pArMode::Off);
    assert_eq!(resolve_p2p_ar_mode("intra", true, true), P2pArMode::IntraSocket);
    assert_eq!(resolve_p2p_ar_mode("full", true, false), P2pArMode::Off);
    assert_eq!(resolve_p2p_ar_mode("full", true, true), P2pArMode::Full4Gpu);

    let hub = AllReduceHub::new(4);
    let mut hs = Vec::new();
    for r in 0..4 {
        let h = Arc::clone(&hub);
        hs.push(thread::spawn(move || {
            // Round 1: all false -> false
            assert!(!h.any_rank_flag(r, false));
            // Round 2: only rank 2 true -> true on all ranks
            assert!(h.any_rank_flag(r, r == 2));
            // Round 3: back to all false -> false (proves zero stale flag!)
            assert!(!h.any_rank_flag(r, false));
            // Round 4: rank 0 & 3 true -> true
            assert!(h.any_rank_flag(r, r == 0 || r == 3));
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
}

#[test]
fn test_slru_epoch_protected_victim_filter() {
    // Capacity 6 (LruExpertTable minimum): fill all 6 slots across layers 0, 5, 10, 15, 20, 25 (all Probation, seen=1).
    let mut lru = LruExpertTable::new(6);
    assert_eq!(lru.try_admit_into_free_slot(0, 10), Some(0));
    assert_eq!(lru.try_admit_into_free_slot(5, 20), Some(1));
    assert_eq!(lru.try_admit_into_free_slot(10, 30), Some(2));
    assert_eq!(lru.try_admit_into_free_slot(15, 40), Some(3));
    assert_eq!(lru.try_admit_into_free_slot(20, 50), Some(4));
    assert_eq!(lru.try_admit_into_free_slot(25, 60), Some(5));

    // Verify `fill_gpu_slot_table` accurately mirrors all 6 resident experts.
    let mut tbl = vec![0u32; 40 * 384];
    lru.fill_gpu_slot_table(40, 384, 0, 96, &mut tbl);
    assert_eq!(tbl[0 * 384 + 10], 0);
    assert_eq!(tbl[5 * 384 + 20], 1);
    assert_eq!(tbl[10 * 384 + 30], 2);
    assert_eq!(tbl[25 * 384 + 60], 5);
    assert_eq!(tbl[5 * 384 + 21], u32::MAX);

    // At layer 0 with `protect_from_layer = Some(0)`: even a hot candidate (seen=2 > 1) MUST NOT evict any slot!
    let _ = lru.resolve_decode_async_epoch(0, &[11], 1, true, Some(0));
    let (gpu0, cold0, promo0) = lru.resolve_decode_async_epoch(0, &[11], 1, true, Some(0));
    assert!(gpu0.is_empty());
    assert_eq!(cold0, vec![11]);
    assert!(promo0.is_none(), "layer 0 must NEVER evict any slot owned by layer >= 0");

    // At layer 5 with `protect_from_layer = Some(5)`: a hot candidate (seen=2 > 1) evicts ONLY layer 0 (slot 0)!
    let _ = lru.resolve_decode_async_epoch(5, &[21], 1, true, Some(5));
    let (_gpu5, _cold5, promo5) = lru.resolve_decode_async_epoch(5, &[21], 1, true, Some(5));
    assert_eq!(promo5, Some((ExpertKey { layer: 5, expert: 21 }, 0)));
    // Layer 5..25 slots (1..5) remain untouched, while evicted (0, 10) is immediately removed from `map`!
    assert_eq!(lru.lookup_resident(0, 10), None);
    assert_eq!(lru.lookup_resident(5, 20), Some(1));
    assert_eq!(lru.lookup_resident(10, 30), Some(2));
    assert_eq!(lru.lookup_resident(25, 60), Some(5));

    // After snapshot rebuild before commit, slot 0 is absent from `tbl` (safe while COPY2 writes slot 0!).
    lru.fill_gpu_slot_table(40, 384, 0, 96, &mut tbl);
    assert_eq!(tbl[0 * 384 + 10], u32::MAX);
    assert_eq!(tbl[5 * 384 + 21], u32::MAX);
    assert_eq!(tbl[5 * 384 + 20], 1);
    assert_eq!(tbl[10 * 384 + 30], 2);

    // Commit async promo -> (5, 21) now owns slot 0; next snapshot publishes it!
    lru.commit_async_promo(ExpertKey { layer: 5, expert: 21 }, 0);
    lru.fill_gpu_slot_table(40, 384, 0, 96, &mut tbl);
    assert_eq!(tbl[5 * 384 + 21], 0);
}

#[test]
fn test_pr27_hub_binned16_socket_pre_and_cold_handoff() {
    use std::thread;
    use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
    let hub = AllReduceHub::new(4);
    let pool = Arc::new(SharedCpuMoePool::new(4));

    // 4 tokens x 2560 hidden = 10,240 elems -> triggers 2-stage socket-local pre-reduce (`len >= 10240`)!
    let m = 4usize;
    let hidden = 2560usize;
    let len = m * hidden;
    let mut gpu_bufs: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
    let mut cpu_bufs: Vec<Vec<BinnedAcc16>> = (0..2).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
    let mut s = 0x5EED_CAFE_1234_9999u64;
    let mut next_u64 = || -> u64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s ^ (s >> 32)
    };
    for i in 0..len {
        for r in 0..4 {
            let mut acc = ExactDyadicSum::zero();
            let v = (((next_u64() & 0x3FFF) as f32) - 8192.0) * 0.0025;
            acc.add_f32(v);
            gpu_bufs[r][i] = acc.to_binned16();
        }
        if i / hidden == 0 || i / hidden == 2 {
            for c in 0..2 {
                let mut acc = ExactDyadicSum::zero();
                let v = (((next_u64() & 0x3FFF) as f32) - 8192.0) * 0.00125;
                acc.add_f32(v);
                cpu_bufs[c][i] = acc.to_binned16();
            }
        }
    }
    // Inject catastrophic cancellation & overflow carry at indices 17 and 5123!
    let mut a0 = ExactDyadicSum::zero(); a0.add_scaled_i64(1, 20);
    let mut a1 = ExactDyadicSum::zero(); a1.add_scaled_i64(1, -105);
    let mut a2 = ExactDyadicSum::zero(); a2.add_scaled_i64(-1, 20);
    gpu_bufs[0][17] = a0.to_binned16();
    gpu_bufs[1][17] = a1.to_binned16();
    gpu_bufs[2][17] = a2.to_binned16();
    gpu_bufs[3][17] = BinnedAcc16::ZERO;
    cpu_bufs[0][17] = BinnedAcc16::ZERO;
    cpu_bufs[1][17] = BinnedAcc16::ZERO;

    gpu_bufs[0][5123] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 7, 4, false);
    gpu_bufs[1][5123] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 9, 4, false);
    gpu_bufs[2][5123] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 5, 4, true);
    gpu_bufs[3][5123] = BinnedAcc16::pack((1u64 << 40) - 1, (1u64 << 40) - 1, 3, 4, true);

    let mut expected = vec![0u16; len];
    for i in 0..len {
        let mut acc = ExactDyadicSum::zero();
        for r in 0..4 { acc.add_binned16(&gpu_bufs[r][i]); }
        let ti = i / hidden;
        if ti == 0 || ti == 2 {
            acc.add_binned16(&cpu_bufs[0][i]);
            acc.add_binned16(&cpu_bufs[1][i]);
        }
        expected[i] = f32_to_bf16_rne(acc.to_f32_rne());
    }

    let gpu_ptrs: Vec<usize> = gpu_bufs.iter().map(|b| b.as_ptr() as usize).collect();
    let cpu_ptrs: [usize; 4] = [cpu_bufs[0].as_ptr() as usize, 0, cpu_bufs[1].as_ptr() as usize, 0];
    let mut out_bf16: Vec<Vec<u16>> = (0..4).map(|_| vec![0u16; len]).collect();
    let out_ptrs: Vec<usize> = out_bf16.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();

    let mut hs = Vec::new();
    for r in 0..4 {
        let h = Arc::clone(&hub);
        let p = Arc::clone(&pool);
        let gp = gpu_ptrs[r];
        let op = out_ptrs[r];
        let cp = cpu_ptrs[r];
        hs.push(thread::spawn(move || {
            h.register_rank(r, gp as *mut f32, op as *mut f32);
            let mask = if cp != 0 { 0b0101u32 } else { 0u32 };
            let _ = h.all_reduce_sum_binned16_timed_with_delta(
                r, m, hidden, &p, cp != 0, true,
                if cp != 0 { Some(cp as *const BinnedAcc16) } else { None },
                mask,
            );
            // Verify lock-free socket cold handoff R1->R0 and R3->R2
            if (r & 1) == 1 {
                let list = if r == 1 { vec![11u16, 42, 300] } else { vec![7u16, 99] };
                h.handoff_socket_cold_send(r, 1, &list);
            } else {
                let mut got = Vec::new();
                h.handoff_socket_cold_recv(r, 1, &mut got);
                if r == 0 { assert_eq!(got, vec![11, 42, 300]); }
                else { assert_eq!(got, vec![7, 99]); }
            }
            // Verify global Top-4 gather from per-rank Top-2
            let (v1, id1, v2, id2) = match r {
                0 => (9.5f32, 100u32, 7.0f32, 101u32),
                1 => (12.0f32, 200u32, 8.5f32, 201u32),
                2 => (10.5f32, 300u32, 4.0f32, 301u32),
                _ => (6.0f32, 400u32, 5.0f32, 401u32),
            };
            let (best, top4, n) = h.all_reduce_top4_from_top2(r, v1, id1, v2, id2);
            assert_eq!(best, 200);
            assert_eq!(n, 4);
            assert_eq!(top4, [200, 300, 100, 201]);
        }));
    }
    for h in hs { h.join().unwrap(); }
    for r in 0..4 {
        assert_eq!(out_bf16[r], expected, "rank {r} 2-stage socket-pre BinnedAcc16 AR mismatch!");
    }
}
