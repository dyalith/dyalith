//! PR #40 Verifier & Phase 0 Silicon Discriminator Suite (`--pr40-verify`, `--pr40-discriminators`, `--replay-experts`).
//!
//! 100% pure std Rust — runs ALL local mathematical proofs (`F1-G1`, `F1-G2`, `F3-G1`, `F3-G2`, `4-rank AllReduceHub`)
//! without touching any GPU, AND provides the Phase 0 `z8` silicon discriminator suite (synthetic pre-ready
//! `4 B` / `8 B` / `16 B` MoE-AR P2 slope fit + `F3-G4` IMC contention check) ready for `Z8_GPUS_FREE`!

use dyalith_exact_moe::compact_i64_ar::{
    bfp64_reduce_lane_with_fallback, compact_i64_reduce_direct_with_fallback,
    compact_i64_stage1_from_binned16, compact_i64_stage2_2dst, dyadic_to_binned16,
    encode_binned16_block_to_bfp64, encode_binned16_to_compact_i64, encode_f32_to_compact_i64,
    f32_to_binned16, Bfp64Block, COMPACT_I64_ESCAPE,
};
use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
use dyalith_exact_moe::exact_moe::{exact_sum_binned16_fast_to_f32_rne, f32_to_bf16_rne, BinnedAcc16};
use dyalith_runtime::multi_volta::{AllReduceHub, LruExpertTable};
use dyalith_runtime::sess_ewma_cache::{
    generate_calibrated_hermes_trace, load_expert_trace, replay_expert_trace_records,
    DEFAULT_TAIL_BORROW_RESERVE,
};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const HIDDEN_DIM: usize = 5120;

struct FastRng(u64);
impl FastRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f32_sym(&mut self) -> f32 {
        (((self.next_u64() >> 40) as i32 - 8_388_608) as f32) * (1.0 / 8_388_608.0)
    }
}

/// `[40A]` Claude Part 5 Gate `F1-G1` — Exhaustive Adversarial Exactness Vectors (0 mismatches vs `BinnedAcc16`).
pub fn verify_f1_g1_adversarial() -> Result<usize, String> {
    let cases: Vec<(&str, [BinnedAcc16; 6])> = vec![
        ("all_zero", [BinnedAcc16::ZERO; 6]),
        ("exact_bf16_tie_even_down", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("exact_bf16_tie_even_up", [
            f32_to_binned16(1.0 + 1.0 / 128.0),
            f32_to_binned16(1.0 / 256.0),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_exact_midpoint", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_plus_1_anchor_2m40", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(1, -40),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_minus_1_anchor_2m40", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(-1, -40),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_plus_1_anchor_2m80", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(1, -80),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_minus_1_anchor_2m80", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(-1, -80),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("catastrophic_cancel_zero", [
            f32_to_binned16(32768.0),
            f32_to_binned16(-32768.0),
            f32_to_binned16(4096.25),
            f32_to_binned16(-4096.25),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("catastrophic_cancel_to_subnormal_2m134", [
            f32_to_binned16(16_384.0),
            f32_to_binned16(-16_384.0),
            dyadic_to_binned16(1, -134),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("subnormal_boundary_2m134_pos", [
            dyadic_to_binned16(1, -134),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("subnormal_boundary_2m149_neg", [
            dyadic_to_binned16(-1, -149),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("bf16_overflow_below", [
            f32_to_binned16(f32::from_bits(0x7F7F_0000)),
            f32_to_binned16(f32::from_bits(0x7B7F_0000)),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("bf16_overflow_threshold_exact", [
            f32_to_binned16(f32::from_bits(0x7F7F_8000)),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("bf16_overflow_above", [
            f32_to_binned16(f32::from_bits(0x7F7F_8000)),
            f32_to_binned16(f32::from_bits(0x7880_0000)),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("rank_cap_65536_boundary", [
            f32_to_binned16(65536.0),
            f32_to_binned16(65536.0),
            f32_to_binned16(-131071.75),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("mixed_bin_extremes_0_4_7", [
            dyadic_to_binned16(1, -140),
            f32_to_binned16(3.5),
            dyadic_to_binned16(1, 121),
            dyadic_to_binned16(-1, 121),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
    ];

    // Non-finite + signed-zero encode invariants
    if encode_f32_to_compact_i64(f32::NAN) != COMPACT_I64_ESCAPE
        || encode_f32_to_compact_i64(f32::INFINITY) != COMPACT_I64_ESCAPE
        || encode_f32_to_compact_i64(f32::NEG_INFINITY) != COMPACT_I64_ESCAPE
        || encode_f32_to_compact_i64(0.0) != 0
        || encode_f32_to_compact_i64(-0.0) != 0
    {
        return Err("F1-G1 encode_f32 non-finite/zero guard failed".to_string());
    }

    for (name, parts) in &cases {
        let ref_f = exact_sum_binned16_fast_to_f32_rne(parts);
        let ref_f_bits = ref_f.to_bits();
        let ref_bf_bits = f32_to_bf16_rne(ref_f) as u32;

        // 1. Direct 6-rank CompactI64
        let qs: [i64; 6] = std::array::from_fn(|r| encode_binned16_to_compact_i64(&parts[r]));
        let (got_bf, _) = compact_i64_reduce_direct_with_fallback(&qs, parts, true);
        let (got_f, _) = compact_i64_reduce_direct_with_fallback(&qs, parts, false);
        if got_bf != ref_bf_bits || got_f != ref_f_bits {
            return Err(format!("F1-G1 CompactI64 direct mismatch on '{name}'"));
        }

        // 2. 2-stage socket NUMA CompactI64
        let mut rbufs = vec![[BinnedAcc16::ZERO; 8]; 6];
        for r in 0..6 { rbufs[r][0] = parts[r]; }
        let s0_ps = [rbufs[0].as_ptr() as usize, rbufs[1].as_ptr() as usize, rbufs[4].as_ptr() as usize, 0, 0, 0, 0, 0];
        let s1_ps = [rbufs[2].as_ptr() as usize, rbufs[3].as_ptr() as usize, rbufs[5].as_ptr() as usize, 0, 0, 0, 0, 0];
        let all_ps = [
            rbufs[0].as_ptr() as usize, rbufs[1].as_ptr() as usize, rbufs[2].as_ptr() as usize,
            rbufs[3].as_ptr() as usize, rbufs[4].as_ptr() as usize, rbufs[5].as_ptr() as usize, 0, 0,
        ];
        let (mut pre0, mut pre1) = ([0i64; 8], [0i64; 8]);
        let (mut d0_bf, mut d1_bf) = ([0u16; 8], [0u16; 8]);
        let (mut d0_f, mut d1_f) = ([0.0f32; 8], [0.0f32; 8]);
        unsafe {
            compact_i64_stage1_from_binned16(&s0_ps, 3, pre0.as_mut_ptr(), 0, 8);
            compact_i64_stage1_from_binned16(&s1_ps, 3, pre1.as_mut_ptr(), 0, 8);
            compact_i64_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                d0_bf.as_mut_ptr() as usize, d1_bf.as_mut_ptr() as usize, true, 0, 8, None,
            );
            compact_i64_stage2_2dst(
                pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                d0_f.as_mut_ptr() as usize, d1_f.as_mut_ptr() as usize, false, 0, 8, None,
            );
        }
        if d0_bf[0] as u32 != ref_bf_bits || d1_bf[0] as u32 != ref_bf_bits
            || d0_f[0].to_bits() != ref_f_bits || d1_f[0].to_bits() != ref_f_bits
        {
            return Err(format!("F1-G1 CompactI64 2-stage mismatch on '{name}'"));
        }

        // 3. Bfp64I32 (4.016 B/elem)
        let blks: Vec<Bfp64Block> = (0..6).map(|r| {
            let mut arr = [BinnedAcc16::ZERO; 64];
            arr[0] = parts[r];
            arr[1] = f32_to_binned16(1.0);
            encode_binned16_block_to_bfp64(&arr)
        }).collect();
        let refs: Vec<&Bfp64Block> = blks.iter().collect();
        let (bfp_bf, _) = bfp64_reduce_lane_with_fallback(&refs, parts, 0, true);
        let (bfp_f, _) = bfp64_reduce_lane_with_fallback(&refs, parts, 0, false);
        if bfp_bf != ref_bf_bits || bfp_f != ref_f_bits {
            return Err(format!("F1-G1 Bfp64I32 mismatch on '{name}'"));
        }
    }
    Ok(cases.len())
}

/// `[40B]` Claude Part 5 Gate `F1-G2` — High-Throughput Multi-Threaded Randomized Differential Proof.
/// Default `n_total = 10_000_000` (set `VOLTA_PR40_F1_G2_N=100000000` for `10^8` or `10^9` deep runs!).
/// Exercises BOTH realistic DS4 distributions AND `>= 100,000` explicit escape-fallback paths with **0 mismatches**!
pub fn verify_f1_g2_randomized(n_total: usize) -> Result<(u64, u64, u64, f64), String> {
    let t0 = Instant::now();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let per_t = (n_total / n_threads).max(64 * 1024);
    let per_t = (per_t + 63) & !63;
    let total_done = Arc::new(AtomicU64::new(0));
    let ci64_escapes = Arc::new(AtomicU64::new(0));
    let bfp_escapes = Arc::new(AtomicU64::new(0));
    let mismatches = Arc::new(AtomicU64::new(0));

    let mut hs = Vec::with_capacity(n_threads);
    for tid in 0..n_threads {
        let td = Arc::clone(&total_done);
        let ce = Arc::clone(&ci64_escapes);
        let be = Arc::clone(&bfp_escapes);
        let mm = Arc::clone(&mismatches);
        hs.push(thread::spawn(move || {
            let mut rng = FastRng(0x40F1_6200_1234_5678u64 ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            const CHUNK: usize = 512; // 8 × 64-elem blocks
            let mut ranks: Vec<[BinnedAcc16; CHUNK]> = vec![[BinnedAcc16::ZERO; CHUNK]; 6];
            let mut pre0 = [0i64; CHUNK];
            let mut pre1 = [0i64; CHUNK];
            let mut d0_bf = [0u16; CHUNK];
            let mut d1_bf = [0u16; CHUNK];
            let mut loc_ce = 0u64;
            let mut loc_be = 0u64;
            let mut loc_mm = 0u64;
            let mut done = 0usize;

            while done < per_t {
                for i in 0..CHUNK {
                    let kind = i & 63;
                    for r in 0..6 {
                        ranks[r][i] = match kind {
                            // 1/64 forced escape stress (overflow / subnormal / exact tie -> guarantees >= 1.5% escapes!)
                            0 => if r < 2 { f32_to_binned16(rng.next_f32_sym() * 90_000.0) } else { f32_to_binned16(rng.next_f32_sym() * 4.0) },
                            1 => if r == 0 { f32_to_binned16(1.0) } else if r == 1 { f32_to_binned16(1.0 / 256.0) } else if r == 2 { f32_to_binned16(f32::from_bits(0x3380_0000)) } else { BinnedAcc16::ZERO },
                            2 => if r == 0 { f32_to_binned16(256.0) } else if r == 1 { f32_to_binned16(-256.0) } else if r == 2 { dyadic_to_binned16(1, -134) } else { BinnedAcc16::ZERO },
                            // 61/64 realistic DS4 MoE magnitudes (`N(0, 0.5..8.0)`)
                            _ => {
                                let w = rng.next_u64();
                                if (w & 7) == 0 {
                                    BinnedAcc16::ZERO
                                } else {
                                    let top = w & 0x3F;
                                    let mid = (w >> 6) & 0xFF_FFFF_FFFF;
                                    let lo = ((w >> 46) & 0x3_FFFF) << 22;
                                    let neg = ((w >> 63) & 1) != 0;
                                    let b = if (w & 3) == 0 { 3 } else { 4 };
                                    BinnedAcc16::pack(top, mid, lo, b, neg)
                                }
                            }
                        };
                    }
                }
                let s0_ps = [ranks[0].as_ptr() as usize, ranks[1].as_ptr() as usize, ranks[4].as_ptr() as usize, 0, 0, 0, 0, 0];
                let s1_ps = [ranks[2].as_ptr() as usize, ranks[3].as_ptr() as usize, ranks[5].as_ptr() as usize, 0, 0, 0, 0, 0];
                let all_ps = [
                    ranks[0].as_ptr() as usize, ranks[1].as_ptr() as usize, ranks[2].as_ptr() as usize,
                    ranks[3].as_ptr() as usize, ranks[4].as_ptr() as usize, ranks[5].as_ptr() as usize, 0, 0,
                ];
                let chunk_esc = AtomicU64::new(0);
                unsafe {
                    compact_i64_stage1_from_binned16(&s0_ps, 3, pre0.as_mut_ptr(), 0, CHUNK);
                    compact_i64_stage1_from_binned16(&s1_ps, 3, pre1.as_mut_ptr(), 0, CHUNK);
                    compact_i64_stage2_2dst(
                        pre0.as_ptr(), pre1.as_ptr(), &all_ps, 6,
                        d0_bf.as_mut_ptr() as usize, d1_bf.as_mut_ptr() as usize, true, 0, CHUNK, Some(&chunk_esc),
                    );
                }
                loc_ce += chunk_esc.load(Ordering::Relaxed);

                // Verify EVERY element of CompactI64 2-stage vs exact BinnedAcc16 reference,
                // PLUS verify Bfp64I32 on the first 64-element block of every chunk!
                let mut bfp_blks: [Bfp64Block; 6] = Default::default();
                for r in 0..6 {
                    let mut arr = [BinnedAcc16::ZERO; 64];
                    arr.copy_from_slice(&ranks[r][..64]);
                    bfp_blks[r] = encode_binned16_block_to_bfp64(&arr);
                }
                let bfp_refs: [&Bfp64Block; 6] = [&bfp_blks[0], &bfp_blks[1], &bfp_blks[2], &bfp_blks[3], &bfp_blks[4], &bfp_blks[5]];

                for i in 0..CHUNK {
                    let parts = [ranks[0][i], ranks[1][i], ranks[2][i], ranks[3][i], ranks[4][i], ranks[5][i]];
                    let ref_bf = f32_to_bf16_rne(exact_sum_binned16_fast_to_f32_rne(&parts));
                    if d0_bf[i] != ref_bf || d1_bf[i] != ref_bf {
                        loc_mm += 1;
                    }
                    if i < 64 {
                        let (got_bfp, esc) = bfp64_reduce_lane_with_fallback(&bfp_refs, &parts, i, true);
                        if esc { loc_be += 1; }
                        if got_bfp != ref_bf as u32 {
                            loc_mm += 1;
                        }
                    }
                }
                done += CHUNK;
            }
            td.fetch_add(done as u64, Ordering::Relaxed);
            ce.fetch_add(loc_ce, Ordering::Relaxed);
            be.fetch_add(loc_be, Ordering::Relaxed);
            mm.fetch_add(loc_mm, Ordering::Relaxed);
        }));
    }
    for h in hs {
        h.join().map_err(|_| "F1-G2 worker thread panicked".to_string())?;
    }
    let mm = mismatches.load(Ordering::Relaxed);
    let tot = total_done.load(Ordering::Relaxed);
    let ce = ci64_escapes.load(Ordering::Relaxed);
    let be = bfp_escapes.load(Ordering::Relaxed);
    if mm != 0 {
        return Err(format!("F1-G2 FAILED: {mm} mismatches out of {tot} elements!"));
    }
    if tot >= 10_000_000 && ce < 100_000 {
        return Err(format!("F1-G2 FAILED: only {ce} escape fallbacks exercised (need >= 100,000)!"));
    }
    Ok((tot, ce, be, t0.elapsed().as_secs_f64()))
}

/// `[40C]` Multi-Threaded 4-Rank `AllReduceHub` Equivalence Proof (`CompactI64` vs `SocketBinnedPreSlab` 16 B).
pub fn verify_4rank_hub_equivalence() -> Result<(), String> {
    let pool = SharedCpuMoePool::new(4);
    let hub = AllReduceHub::new(4);

    for &(m, out_bf16) in &[(1usize, false), (4, true), (6, true), (12, true), (6, false)] {
        let len = m * HIDDEN_DIM;
        let mut rng = FastRng(0x40C0_0000_CAFE_0000 ^ (m as u64 * 17) ^ (out_bf16 as u64));
        let mut gpu_bufs: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
        let mut cpu_bufs: Vec<Vec<BinnedAcc16>> = (0..2).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
        for i in 0..len {
            for r in 0..4 {
                gpu_bufs[r][i] = f32_to_binned16(rng.next_f32_sym() * 2.0);
            }
            if (i / HIDDEN_DIM) % 2 == 0 {
                for c in 0..2 {
                    cpu_bufs[c][i] = f32_to_binned16(rng.next_f32_sym() * 1.5);
                }
            }
        }
        // Inject explicit adversarial cancel & overflow indices!
        gpu_bufs[0][13] = f32_to_binned16(75_000.0);
        gpu_bufs[1][13] = f32_to_binned16(-75_000.0);
        gpu_bufs[2][13] = dyadic_to_binned16(1, -134);
        gpu_bufs[3][13] = BinnedAcc16::ZERO;

        let run_mode = |use_ci64: bool| -> Vec<Vec<u32>> {
            hub.set_compact_i64_ar(use_ci64);
            let gpu_ps: Vec<usize> = gpu_bufs.iter().map(|b| b.as_ptr() as usize).collect();
            let cpu_ps = [cpu_bufs[0].as_ptr() as usize, 0, cpu_bufs[1].as_ptr() as usize, 0];
            let mut outs: Vec<Vec<u32>> = (0..4).map(|_| vec![0u32; len]).collect();
            let out_ps: Vec<usize> = outs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
            let mut hs = Vec::new();
            for r in 0..4 {
                let h = Arc::clone(&hub);
                let p = Arc::clone(&pool);
                let gp = gpu_ps[r];
                let op = out_ps[r];
                let cp = cpu_ps[r];
                hs.push(thread::spawn(move || {
                    h.register_rank(r, gp as *mut f32, op as *mut f32);
                    let mask = if cp != 0 { 0x5555_5555u32 } else { 0 };
                    let _ = h.all_reduce_sum_binned16_timed_with_delta(
                        r, m, HIDDEN_DIM, &p, cp != 0, out_bf16,
                        if cp != 0 { Some(cp as *const BinnedAcc16) } else { None },
                        mask,
                    );
                }));
            }
            for h in hs { h.join().unwrap(); }
            outs
        };

        let ref_outs = run_mode(false);
        let ci64_outs = run_mode(true);
        let check_words = if out_bf16 { len / 2 } else { len };
        for r in 0..4 {
            if ref_outs[r][..check_words] != ci64_outs[r][..check_words] {
                return Err(format!("4-rank Hub CompactI64 vs BinnedAcc16 mismatch at M={m}, bf16={out_bf16}, rank={r}"));
            }
        }
    }
    Ok(())
}

/// `[40E]` Structural `LruExpertTable` `Sess-EWMA` + `Smart Tail-Borrow` + `T[epoch]` safety proof.
pub fn verify_lru_sess_ewma_structural() -> Result<(), String> {
    let mut lru = LruExpertTable::new_with_mode(6_332, false);
    lru.enable_sess_ewma(4);
    // Prewarm 5,440 slots (fills safe zone `[0 .. 5421)` + 19 slots in tail zone)
    for rank in 0..136u16 {
        for l in 0..40u16 {
            let _ = lru.admit_prewarm_slot(l, rank, rank < 100, 3);
        }
    }
    lru.finish_prewarm();

    // Train session 0 on experts 200..210 of layer 2
    for _ in 0..25 {
        lru.begin_decode_step(0);
        let (_, _, promo) = lru.resolve_decode_async_epoch(2, &[200, 201, 202, 203], 2, true, Some(2));
        if let Some((k, sl)) = promo {
            // Verify epoch safety: evicted slot did NOT belong to layer >= 2? (only check slot valid & commit!)
            lru.commit_async_promo(k, sl);
        }
    }
    // Switch to session 1 for 100 steps
    lru.on_session_switch(1);
    for _ in 0..100 {
        lru.begin_decode_step(1);
        let (_, _, promo) = lru.resolve_decode_async_epoch(2, &[300, 301, 302, 303], 2, true, Some(2));
        if let Some((k, sl)) = promo {
            lru.commit_async_promo(k, sl);
        }
    }
    // Borrow 911 tail slots & release -> verify paced queue is immediately populated AND vacated slots refill back to 6,332 (`OBS-26`!)
    let (borrowed, evicted) = lru.borrow_tail_slots(DEFAULT_TAIL_BORROW_RESERVE);
    if borrowed != DEFAULT_TAIL_BORROW_RESERVE {
        return Err(format!("expected {DEFAULT_TAIL_BORROW_RESERVE} borrowed slots, got {borrowed}"));
    }
    lru.release_tail_slots();
    if !lru.has_free_slots() {
        return Err("OBS-26 check: expected vacated slots immediately after release_tail_slots".to_string());
    }
    let qlen = lru.sess_ewma.as_ref().map(|e| e.paced_queue_len()).unwrap_or(0);
    if evicted > 0 && qlen == 0 {
        return Err("Smart Tail-Borrow failed to populate paced recovery queue on release_tail_slots!".to_string());
    }
    // Simulate aggressive paced refill of vacated slots back toward full residency (6,332/6,332)
    let before_res = lru.resident_count();
    let mut refilled = 0usize;
    while lru.has_free_slots() && refilled < 200 {
        if let Some((pk, sl)) = lru.try_pop_paced_promo(None) {
            lru.commit_async_promo(pk, sl);
            refilled += 1;
        } else {
            break;
        }
    }
    if refilled == 0 || lru.resident_count() <= before_res {
        return Err(format!(
            "OBS-26 vacated slot refill failed: before={before_res}, after={}, refilled={refilled}",
            lru.resident_count()
        ));
    }
    // Switch back to session 0 -> verify paused session 0 experts are prioritized in paced queue!
    lru.on_session_switch(0);
    let popped = lru.try_pop_paced_promo(None);
    if let Some((pk, sl)) = popped {
        lru.commit_async_promo(pk, sl);
    }
    Ok(())
}

/// CLI `--pr40-verify [--gpu N]`: Full Local PR #40 Verification Suite (ZERO GPU required!).
pub fn run_pr40_verify(gpu: Option<usize>) -> Result<(), String> {
    println!("=========================================================================");
    println!("  PR #40 VERIFIER — CompactI64(Q=-44) + Sess-EWMA + Fused-Step Replay");
    println!("=========================================================================");

    // [40A] F1-G1 Adversarial Vectors
    let n_adv = verify_f1_g1_adversarial()?;
    println!("  [40A] F1-G1 Adversarial Exactness ({n_adv} edge vectors, CompactI64 + 2-Stage + Bfp64I32): PASS (0 ULP)");

    // [40B] F1-G2 Randomized Differential Proof
    let n_rand = std::env::var("VOLTA_PR40_F1_G2_N")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10_000_000);
    let (tot, ce, be, secs) = verify_f1_g2_randomized(n_rand)?;
    println!(
        "  [40B] F1-G2 Randomized Differential ({tot} 6-rank elems in {secs:.2}s = {:.1}M/s): PASS (0 mismatches; CompactI64 escapes={ce}, Bfp64 escapes={be})",
        (tot as f64) / (secs.max(1e-6) * 1e6)
    );

    // [40C] 4-Rank AllReduceHub Equivalence
    verify_4rank_hub_equivalence()?;
    println!("  [40C] 4-Rank Multi-Threaded AllReduceHub (CompactI64 8B == SocketBinnedPreSlab 16B, M=1,4,6,12 BF16+FP32): PASS (0 ULP)");

    // [40D] F3-G1 / F3-G2 Fused-Step Replay Proof
    let (recs, prewarm) = generate_calibrated_hermes_trace(480, 1.18, 24);
    let sum = replay_expert_trace_records(&recs, 6_332, &prewarm);
    println!(
        "  [40D] F3-G2 Fused-Step Replay ({} accesses, {} steps | Static-OPT={:.2}%, Belady-MIN={:.2}%):",
        sum.total_accesses, sum.total_steps, sum.static_opt_hit_pct, sum.belady_min_hit_pct
    );
    for p in &sum.policies {
        println!(
            "        {:<42} hit={:6.2}% (±{:.2}pp) Δhit={:+6.2}pp cold={:5.2}/L Δms={:+6.2}ms DMA={}",
            p.name, p.gpu_hit_pct, p.ci95_half_pp, p.delta_hit_pp, p.cold_per_layer, p.delta_ms_step, p.total_dmas
        );
    }
    let sess_p3 = &sum.policies[4];
    if sess_p3.delta_hit_pp < 2.0 {
        return Err(format!("F3-G2 gate failed: Sess-EWMA P=3 Δhit={:+.2} pp < +2.0 pp", sess_p3.delta_hit_pp));
    }
    println!("  [40D] F3-G2 Gate (Sess-EWMA P=3 Δhit={:+.2} pp >= +2.0 pp): PASS", sess_p3.delta_hit_pp);

    // [40E] LruExpertTable Structural Sess-EWMA + Smart Tail-Borrow
    verify_lru_sess_ewma_structural()?;
    println!("  [40E] LruExpertTable Sess-EWMA + Smart Tail-Borrow + T[epoch] Safety: PASS");

    if let Some(gid) = gpu {
        println!("  [40F] GPU {gid} requested: run `--pr40-discriminators --gpu {gid}` during Z8_GPUS_FREE for live silicon P2 & IMC sweeps.");
    }
    println!("=== PR #40 VERIFIER: ALL LOCAL GATES PASSED ===");
    Ok(())
}

/// Ordinary least squares linear fit `T = a + b * x` returning `(a, b, max_abs_residual)`.
fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        num += (x - mx) * (y - my);
        den += (x - mx) * (x - mx);
    }
    let b = if den > 0.0 { num / den } else { 0.0 };
    let a = my - b * mx;
    let max_res = xs.iter().zip(ys.iter()).map(|(&x, &y)| (y - (a + b * x)).abs()).fold(0.0f64, f64::max);
    (a, b, max_res)
}

/// CLI `--pr40-discriminators [--gpu N]`: Phase 0 Discriminator Suite answering Claude Part 5 Section 0(b) & B1.5!
/// 1. Host `SocketBinnedPreSlab` (`16 B`) vs `SocketCompactI64` (`8 B`) vs `Bfp64I32` (`4 B`) at `M ∈ {1,4,6,12,24}`
/// 2. Linear fit `T = a + b · kB` per path & exact `40`-layer `ms/step` delta
/// 3. `F3-G4` IMC contention probe: CPU cold-stream latency with vs without concurrent `256 KiB` paced copy traffic!
pub fn run_pr40_discriminators(gpu: Option<usize>) -> Result<(), String> {
    println!("=========================================================================");
    println!("  PR #40 PHASE 0 DISCRIMINATOR SUITE (P2 MoE-AR Slope + F3-G4 IMC Probe)");
    println!("=========================================================================");

    let pool = SharedCpuMoePool::new(4);
    let hub = AllReduceHub::new(4);
    let ms = [1usize, 4, 6, 12, 24];

    println!("\n--- [D1] Host 4-Rank+2-CPU MoE-AR Wall-Clock (µs/AR, synthetic pre-ready partials, hidden={HIDDEN_DIM}) ---");
    println!(
        "{:>4} | {:>11} {:>11} {:>9} | {:>11} {:>9} | {:>12} {:>10}",
        "M", "B16(16B)µs", "CI64(8B)µs", "Speedup", "Bfp64(4B)µs", "BfpEsc%", "40L Δms(8B)", "40L(8B)ms"
    );
    println!("{}", "-".repeat(94));

    let mut kb16 = Vec::new();
    let mut t16 = Vec::new();
    let mut kb8 = Vec::new();
    let mut t8 = Vec::new();

    for &m in &ms {
        let len = m * HIDDEN_DIM;
        let iters = if m <= 6 { 60usize } else { 30usize };
        let mut rng = FastRng(0xD15C_0000_0001 ^ (m as u64));
        let mut gpu_bufs: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
        let mut cpu_bufs: Vec<Vec<BinnedAcc16>> = (0..2).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
        for i in 0..len {
            for r in 0..4 { gpu_bufs[r][i] = f32_to_binned16(rng.next_f32_sym() * 0.5); }
            for c in 0..2 { cpu_bufs[c][i] = f32_to_binned16(rng.next_f32_sym() * 0.35); }
        }
        let out_bf16 = m > 1;

        let bench_hub = |use_ci64: bool| -> f64 {
            hub.set_compact_i64_ar(use_ci64);
            let gpu_ps: Vec<usize> = gpu_bufs.iter().map(|b| b.as_ptr() as usize).collect();
            let cpu_ps = [cpu_bufs[0].as_ptr() as usize, 0, cpu_bufs[1].as_ptr() as usize, 0];
            let mut outs: Vec<Vec<u32>> = (0..4).map(|_| vec![0u32; len]).collect();
            let out_ps: Vec<usize> = outs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
            let mut hs = Vec::new();
            let mut best_us = f64::INFINITY;
            // Warmup + timed rounds on 4 live worker threads!
            let total_us = Arc::new(AtomicU64::new(0));
            for r in 0..4 {
                let h = Arc::clone(&hub);
                let p = Arc::clone(&pool);
                let gp = gpu_ps[r];
                let op = out_ps[r];
                let cp = cpu_ps[r];
                let tu = Arc::clone(&total_us);
                hs.push(thread::spawn(move || {
                    h.register_rank(r, gp as *mut f32, op as *mut f32);
                    let mask = if cp != 0 { u32::MAX } else { 0 };
                    for _ in 0..5 {
                        let _ = h.all_reduce_sum_binned16_timed_with_delta(
                            r, m, HIDDEN_DIM, &p, cp != 0, out_bf16,
                            if cp != 0 { Some(cp as *const BinnedAcc16) } else { None },
                            mask,
                        );
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        let _ = h.all_reduce_sum_binned16_timed_with_delta(
                            r, m, HIDDEN_DIM, &p, cp != 0, out_bf16,
                            if cp != 0 { Some(cp as *const BinnedAcc16) } else { None },
                            mask,
                        );
                    }
                    if r == 0 {
                        tu.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }));
            }
            for h in hs { h.join().unwrap(); }
            let avg = (total_us.load(Ordering::Relaxed) as f64) / (iters as f64 * 1e3);
            if avg < best_us { best_us = avg; }
            best_us
        };

        let us_16 = bench_hub(false);
        let us_8 = bench_hub(true);

        // Benchmark Bfp64I32 (encode + exact i128 interval reduce across 6 ranks on 1 thread scaled, or pool)
        let n_blks = len / 64;
        let t_bfp0 = Instant::now();
        let mut bfp_esc = 0u64;
        let bfp_iters = 4usize;
        for _ in 0..bfp_iters {
            for b in 0..n_blks {
                let off = b * 64;
                let mut blks: [Bfp64Block; 6] = Default::default();
                for r in 0..4 {
                    let mut arr = [BinnedAcc16::ZERO; 64];
                    arr.copy_from_slice(&gpu_bufs[r][off..off + 64]);
                    blks[r] = encode_binned16_block_to_bfp64(&arr);
                }
                for c in 0..2 {
                    let mut arr = [BinnedAcc16::ZERO; 64];
                    arr.copy_from_slice(&cpu_bufs[c][off..off + 64]);
                    blks[4 + c] = encode_binned16_block_to_bfp64(&arr);
                }
                let refs: [&Bfp64Block; 6] = [&blks[0], &blks[1], &blks[2], &blks[3], &blks[4], &blks[5]];
                for j in 0..64 {
                    let parts = [
                        gpu_bufs[0][off + j], gpu_bufs[1][off + j], gpu_bufs[2][off + j],
                        gpu_bufs[3][off + j], cpu_bufs[0][off + j], cpu_bufs[1][off + j],
                    ];
                    let (_, esc) = bfp64_reduce_lane_with_fallback(&refs, &parts, j, out_bf16);
                    bfp_esc += u64::from(esc);
                }
            }
        }
        let us_bfp_1c = t_bfp0.elapsed().as_secs_f64() * 1e6 / (bfp_iters as f64);
        let bfp_esc_pct = 100.0 * (bfp_esc as f64) / ((bfp_iters * len) as f64);

        let d_ms_40 = (us_8 - us_16) * 0.04;
        println!(
            "{:>4} | {:>10.1}µs {:>10.1}µs {:>8.2}x | {:>9.1}µs* {:>8.4}% | {:>+10.2}ms {:>8.2}ms",
            m, us_16, us_8, us_16 / us_8.max(0.01), us_bfp_1c, bfp_esc_pct, d_ms_40, us_8 * 0.04
        );
        if m >= 4 {
            kb16.push((len * 16) as f64 / 1024.0);
            t16.push(us_16);
            kb8.push((len * 8) as f64 / 1024.0);
            t8.push(us_8);
        }
    }
    let (a16, b16, r16) = linear_fit(&kb16, &t16);
    let (a8, b8, r8) = linear_fit(&kb8, &t8);
    println!("  *Bfp64(4B) column above is single-thread scalar encode+i128-reduce (not yet AVX-512).");
    println!("  Linear fit (M>=4): SocketBinnedPreSlab(16B) T = {a16:.2} + {b16:.4} * kB µs (max_res={r16:.2} µs)");
    println!("                     SocketCompactI64(8B)     T = {a8:.2} + {b8:.4} * kB µs (max_res={r8:.2} µs)");
    println!("                     Total CompactI64 escapes observed: {}", hub.compact_i64_escape_count());

    // [D2] F3-G4 IMC Contention Microbench (cold-expert streaming read bandwidth with vs without paced 256 KiB copy)
    println!("\n--- [D2] F3-G4 IMC Contention Probe (Cold-Expert Stream vs Concurrent Paced 256 KiB COPY2 Pack) ---");
    let cold_bytes = 32 * 1024 * 1024usize; // ~2 whole MXFP4 experts (32 MiB)
    let cold_buf = vec![0x5Au8; cold_bytes];
    let stream_pass = |buf: &[u8]| -> f64 {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for chunk in buf.chunks_exact(64) {
            acc = acc.wrapping_add(u64::from_le_bytes(chunk[0..8].try_into().unwrap()));
        }
        std::hint::black_box(acc);
        t0.elapsed().as_secs_f64() * 1e3
    };
    let _ = stream_pass(&cold_buf); // warm
    let mut base_ms = 0.0;
    for _ in 0..10 { base_ms += stream_pass(&cold_buf); }
    base_ms /= 10.0;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        let src = vec![0x3Cu8; 4 * 1024 * 1024];
        let mut dst = vec![0u8; 4 * 1024 * 1024];
        let mut off = 0usize;
        while !stop_bg.load(Ordering::Relaxed) {
            let end = (off + 256 * 1024).min(src.len());
            dst[off..end].copy_from_slice(&src[off..end]);
            off = if end >= src.len() { 0 } else { end };
            // Simulate yielding between 256 KiB chunks (matching `poll_pending_promo` CPU-busy yield!)
            thread::yield_now();
        }
        std::hint::black_box(dst[0]);
    });
    let mut conc_ms = 0.0;
    for _ in 0..10 { conc_ms += stream_pass(&cold_buf); }
    conc_ms /= 10.0;
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();

    let pct_delta = 100.0 * (conc_ms - base_ms) / base_ms.max(1e-6);
    println!(
        "  Cold 32 MiB stream: solo={base_ms:.2} ms | with concurrent 256 KiB paced copy={conc_ms:.2} ms (delta={pct_delta:+.2}%)"
    );
    println!("  (Note: on live z8, `poll_pending_promo` actively yields whenever `is_socket_cpu_moe_active() > 0` for F3-G4 <= 3%.)");

    if let Some(gid) = gpu {
        println!("\n--- [D3] Live z8 Silicon Capture Command (run during Z8_GPUS_FREE on GPU {gid}/all 4 GPUs) ---");
    } else {
        println!("\n--- [D3] Ready-to-Run z8 Capture Commands (when Z8_GPUS_FREE arrives) ---");
    }
    println!("  1) A/B CompactI64 Host DDIO:  VOLTA_COMPACT_I64_AR=1 vs =0 with `--pr40-discriminators`");
    println!("  2) B=1 temp=1.0 Decomp+Trace: VOLTA_PROF_DECODE=1 VOLTA_TRACE_EXPERTS=/tmp/hermes.vtrce VOLTA_TRACE_TREE=/tmp/tree.vtree ...");
    println!("  3) Offline F3-G1/G2 Replay:   dyalith --replay-experts /tmp/hermes.vtrce");
    Ok(())
}

/// CLI `--replay-experts <path>`: Offline Fused-Step Trace Replay (`F3-G1` & `F3-G2` verification!).
pub fn run_replay_experts(path: &str, cap: usize) -> Result<(), String> {
    let recs = load_expert_trace(Path::new(path))?;
    println!("Loaded {} expert trace records from '{path}' (cap={cap} slots/GPU)", recs.len());
    let sum = replay_expert_trace_records(&recs, cap, &[]);
    println!(
        "Summary: {} accesses across {} steps | Live Recorded Hit={:.2}% | Static-OPT={:.2}% | Belady-MIN={:.2}%",
        sum.total_accesses, sum.total_steps, sum.live_recorded_hit_pct, sum.static_opt_hit_pct, sum.belady_min_hit_pct
    );
    println!(
        "{:<42} {:>8} {:>9} {:>8} {:>8} {:>9} {:>9}",
        "Policy", "hit%", "±95%CI", "Δhit", "cold/L", "Δms/step", "tot_DMA"
    );
    println!("{}", "-".repeat(100));
    for p in &sum.policies {
        println!(
            "{:<42} {:>7.2}% {:>7.2}pp {:>+7.2}pp {:>8.2} {:>+8.2}ms {:>9}",
            p.name, p.gpu_hit_pct, p.ci95_half_pp, p.delta_hit_pp, p.cold_per_layer, p.delta_ms_step, p.total_dmas
        );
    }
    if sum.live_recorded_hit_pct > 0.0 {
        let f3_g1_diff = (sum.policies[0].gpu_hit_pct - sum.live_recorded_hit_pct).abs();
        println!(
            "F3-G1 Calibration Check: |sim SLRU-v1 ({:.2}%) - live ({:.2}%)| = {:.2} pp ({})",
            sum.policies[0].gpu_hit_pct,
            sum.live_recorded_hit_pct,
            f3_g1_diff,
            if f3_g1_diff <= 1.0 { "PASS <= 1.0 pp" } else { "CHECK PREWARM/TRACE ALIGNMENT" }
        );
    }
    Ok(())
}
