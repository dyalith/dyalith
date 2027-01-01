//! PR #44 Verifier (`--pr44-verify`):
//! 1. `[44A]` Audited `sm_70` `Bfp64I32` Early-Reduction SASS kernels (`0` violations) & `3.97×` PCIe compression.
//! 2. `[44B]` Adversarial `F1-G1` + High-Volume Randomized `Bfp64I32` Early-Reduction + 4-Stream Finalize (`0 ULP`).
//! 3. `[44C]` Medium-Delta Prefill Fast Path (`M=96..1024`, `0` tail-borrow), `>= 128`-tok `SystemPrefixCache`,
//!    and Helper `Sess-EWMA`/`SeqMoE` Cache Freeze (`temp==0.0 && max_tokens<=16`).

use std::time::Instant;

use dyalith_brain::brain_store::SYS_PREFIX_MIN_TOKENS_DEFAULT;
use dyalith_engine::ds4_engine::{
    MED_DELTA_FAST_MAX_TOKENS, MED_DELTA_FAST_MIN_TOKENS, MED_DELTA_ZERO_BORROW_CHUNK,
    PrefillDispatchMode, is_short_helper_request, resolve_med_delta_prefill_plan,
};
use dyalith_exact_moe::compact_i64_ar::{
    BFP64_BLOCK_LEN, bfp64_early_reduce_pair_soa, bfp64_finalize_4stream_soa, dyadic_to_binned16,
    encode_binned16_slice_to_bfp64_soa, f32_to_binned16,
};
use dyalith_exact_moe::exact_moe::{BinnedAcc16, exact_sum_binned16_fast_to_f32_rne, f32_to_bf16_rne};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_isa_sm70::audit_sass::audit_all_sm70_kernels;
use dyalith_isa_sm70::exact_moe_sm70::{
    emit_bfp64_encode_from_binned16_sm70, emit_gpu_ar_bfp64_early_stage1_sm70,
    emit_gpu_ar_bfp64_finalize_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_runtime::multi_volta::{
    GPU_AR_MOE_B16_SLOT_BYTES, GPU_AR_MOE_BFP_SLOT_BYTES, LruExpertTable,
};

struct XorShift64(u64);
impl XorShift64 {
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn f32_gauss(&mut self) -> f32 {
        let u1 = (((self.next() >> 40) as f32) / 16_777_216.0).max(1e-7);
        let u2 = ((self.next() >> 40) as f32) / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn verify_44a_sass_and_compression() -> Result<(), String> {
    let rep = audit_all_sm70_kernels();
    let failed = rep.failed_reports();
    if !failed.is_empty() {
        return Err(format!(
            "44A --audit-sass found {} failing kernels (first: {}: {:?})",
            failed.len(),
            failed[0].name,
            failed[0].violations
        ));
    }
    let ks = [
        emit_bfp64_encode_from_binned16_sm70(),
        emit_gpu_ar_bfp64_early_stage1_sm70(),
        emit_gpu_ar_bfp64_finalize_sm70(true),
        emit_gpu_ar_bfp64_finalize_sm70(false),
    ];
    for k in &ks {
        if k.code.is_empty() || k.code.len() % 16 != 0 {
            return Err(format!("44A kernel {} invalid code size {}", k.name, k.code.len()));
        }
        if k.regs > 64 {
            return Err(format!("44A kernel {} regs={} > 64", k.name, k.regs));
        }
    }
    let b16_bytes_per_blk = BFP64_BLOCK_LEN * 16; // 1024 B
    let bfp_bytes_per_blk = BFP64_BLOCK_LEN * 4 + 2; // 258 B
    let ratio = (b16_bytes_per_blk as f64) / (bfp_bytes_per_blk as f64);
    if ratio < 3.9 || GPU_AR_MOE_BFP_SLOT_BYTES * 3 >= GPU_AR_MOE_B16_SLOT_BYTES {
        return Err(format!("44A compression ratio {ratio:.2}x below target"));
    }
    println!(
        "[44A] Audited sm_70 Bfp64I32 Early-Reduction Kernels: 4 new kernels ({}/{}/{}/{} insns) | total={}/{} 0 violations | payload {:.2}x smaller (4.03 B vs 16 B): PASS",
        ks[0].code.len() / 16,
        ks[1].code.len() / 16,
        ks[2].code.len() / 16,
        ks[3].code.len() / 16,
        rep.kernels_audited,
        rep.kernels_audited,
        ratio
    );
    Ok(())
}

fn verify_44b_bfp64_exactness() -> Result<(), String> {
    // 1. Exhaustive F1-G1 adversarial corner cases through FULL 6-rank Early-Reduction -> 4-Stream Finalize!
    let adv_cases: Vec<(&str, [BinnedAcc16; 6])> = vec![
        ("all_zero", [BinnedAcc16::ZERO; 6]),
        ("exact_tie_even_down", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("exact_tie_even_up", [
            f32_to_binned16(1.0 + 1.0 / 128.0),
            f32_to_binned16(1.0 / 256.0),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_plus_2m80", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(1, -80),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("prod_tie_minus_2m80", [
            f32_to_binned16(1.0),
            f32_to_binned16(1.0 / 256.0),
            f32_to_binned16(f32::from_bits(0x3380_0000)),
            dyadic_to_binned16(-1, -80),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("catastrophic_cancel_subnormal", [
            f32_to_binned16(10_000.0),
            f32_to_binned16(-10_000.0),
            dyadic_to_binned16(1, -134),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("subnormal_2m149", [
            dyadic_to_binned16(1, -149),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("bf16_overflow_threshold", [
            f32_to_binned16(f32::from_bits(0x7F7F_8000)),
            f32_to_binned16(f32::from_bits(0x7880_0000)),
            BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO, BinnedAcc16::ZERO,
        ]),
        ("wide_spread_gt60", [
            f32_to_binned16(65536.0),
            dyadic_to_binned16(1, -50),
            f32_to_binned16(-65536.0),
            dyadic_to_binned16(3, -50),
            f32_to_binned16(0.25),
            f32_to_binned16(-0.25),
        ]),
    ];

    for (name, parts) in &adv_cases {
        let mut r_b16: Vec<[BinnedAcc16; 64]> = vec![[BinnedAcc16::ZERO; 64]; 6];
        for r in 0..6 {
            r_b16[r][0] = parts[r];
            r_b16[r][1] = f32_to_binned16(if r % 2 == 0 { 1.5 } else { -0.75 });
        }
        let mut ws = [[0u32; 64]; 6];
        let mut es = [[0i16; 1]; 6];
        for r in 0..6 {
            encode_binned16_slice_to_bfp64_soa(&r_b16[r], &mut ws[r], &mut es[r]);
        }
        let (mut n0_w, mut n0_e, mut n0_fb) = ([0u32; 64], [0i16; 1], [0u8; 64]);
        let (mut n1_w, mut n1_e, mut n1_fb) = ([0u32; 64], [0i16; 1], [0u8; 64]);
        bfp64_early_reduce_pair_soa(&ws[0], &es[0], &ws[1], &es[1], &mut n0_w, &mut n0_e, &mut n0_fb);
        bfp64_early_reduce_pair_soa(&ws[2], &es[2], &ws[3], &es[3], &mut n1_w, &mut n1_e, &mut n1_fb);

        let raw_refs: Vec<&[BinnedAcc16]> = r_b16.iter().map(|a| a.as_slice()).collect();
        let mut out_bf = [0u32; 64];
        let mut out_f = [0u32; 64];
        bfp64_finalize_4stream_soa(
            [&n0_w, &n1_w, &ws[4], &ws[5]],
            [&n0_e, &n1_e, &es[4], &es[5]],
            [&n0_fb, &n1_fb],
            &raw_refs,
            true,
            &mut out_bf,
        );
        bfp64_finalize_4stream_soa(
            [&n0_w, &n1_w, &ws[4], &ws[5]],
            [&n0_e, &n1_e, &es[4], &es[5]],
            [&n0_fb, &n1_fb],
            &raw_refs,
            false,
            &mut out_f,
        );
        let ref_f = exact_sum_binned16_fast_to_f32_rne(parts);
        let ref_bf = f32_to_bf16_rne(ref_f) as u32;
        if out_bf[0] != ref_bf || out_f[0] != ref_f.to_bits() {
            return Err(format!(
                "44B adversarial {name} mismatch: got_bf={:#x} ref_bf={:#x}, got_f={:#x} ref_f={:#x}",
                out_bf[0], ref_bf, out_f[0], ref_f.to_bits()
            ));
        }
    }

    // 2. Multi-threaded randomized stress (default 10,000,000 elems; override via VOLTA_PR44_ELEMS=100000000!)
    //    87.5% realistic Gaussian MoE blocks (measures real BF16/F32 escape rate) + 12.5% adversarial outlier/cancel blocks!
    let total_elems: usize = std::env::var("VOLTA_PR44_ELEMS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(10_000_000)
        .max(65_536);
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let total_blks = (total_elems + BFP64_BLOCK_LEN - 1) / BFP64_BLOCK_LEN;
    let blks_per_thr = (total_blks + n_threads - 1) / n_threads;

    let (tot_checked, real_checked, real_esc_bf, real_esc_f32, adv_esc_bf) = std::thread::scope(
        |s| -> Result<(u64, u64, u64, u64, u64), String> {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let b_start = tid * blks_per_thr;
            let b_end = ((tid + 1) * blks_per_thr).min(total_blks);
            handles.push(s.spawn(move || -> Result<(u64, u64, u64, u64, u64), String> {
                let mut rng = XorShift64(0x4444_BF64_4001u64.wrapping_add((tid as u64) * 0x9E37_79B9_7F4A_7C15));
                const CHUNK_BLKS: usize = 64; // 4,096 elems per L2-hot chunk
                const CHUNK_N: usize = CHUNK_BLKS * BFP64_BLOCK_LEN;
                let mut ranks: Vec<Vec<BinnedAcc16>> = (0..6).map(|_| vec![BinnedAcc16::ZERO; CHUNK_N]).collect();
                let mut ws: Vec<Vec<u32>> = (0..6).map(|_| vec![0u32; CHUNK_N]).collect();
                let mut es: Vec<Vec<i16>> = (0..6).map(|_| vec![0i16; CHUNK_BLKS]).collect();
                let mut n0_w = vec![0u32; CHUNK_N];
                let mut n0_e = vec![0i16; CHUNK_BLKS];
                let mut n0_fb = vec![0u8; CHUNK_N];
                let mut n1_w = vec![0u32; CHUNK_N];
                let mut n1_e = vec![0i16; CHUNK_BLKS];
                let mut n1_fb = vec![0u8; CHUNK_N];
                let mut out_bf = vec![0u32; CHUNK_N];
                let mut out_f = vec![0u32; CHUNK_N];
                let mut checked = 0u64;
                let mut real_n = 0u64;
                let mut r_esc_bf = 0u64;
                let mut r_esc_f = 0u64;
                let mut a_esc_bf = 0u64;

                let mut b = b_start;
                while b < b_end {
                    let cur_blks = (b_end - b).min(CHUNK_BLKS);
                    let cur_n = cur_blks * BFP64_BLOCK_LEN;
                    let is_adv_chunk = ((b / CHUNK_BLKS) & 7) == 7;
                    for i in 0..cur_n {
                        if !is_adv_chunk {
                            for r in 0..6 {
                                ranks[r][i] = f32_to_binned16(rng.f32_gauss() * 1.5);
                            }
                        } else {
                            let pat = (b + i) & 63;
                            for r in 0..6 {
                                ranks[r][i] = match pat {
                                    0 => BinnedAcc16::ZERO,
                                    1 => f32_to_binned16(rng.f32_gauss() * 128.0),
                                    2 if r < 2 => f32_to_binned16(if r == 0 { 1024.0 } else { -1024.0 }),
                                    3 => dyadic_to_binned16(((rng.next() & 15) as i128) - 7, -30 - (r as i32) * 8),
                                    _ => f32_to_binned16(rng.f32_gauss() * 1.5),
                                };
                            }
                        }
                    }
                    for r in 0..6 {
                        encode_binned16_slice_to_bfp64_soa(
                            &ranks[r][..cur_n],
                            &mut ws[r][..cur_n],
                            &mut es[r][..cur_blks],
                        );
                    }
                    bfp64_early_reduce_pair_soa(
                        &ws[0][..cur_n], &es[0][..cur_blks],
                        &ws[1][..cur_n], &es[1][..cur_blks],
                        &mut n0_w[..cur_n], &mut n0_e[..cur_blks], &mut n0_fb[..cur_n],
                    );
                    bfp64_early_reduce_pair_soa(
                        &ws[2][..cur_n], &es[2][..cur_blks],
                        &ws[3][..cur_n], &es[3][..cur_blks],
                        &mut n1_w[..cur_n], &mut n1_e[..cur_blks], &mut n1_fb[..cur_n],
                    );
                    let raw_refs: [&[BinnedAcc16]; 6] = [
                        &ranks[0][..cur_n], &ranks[1][..cur_n], &ranks[2][..cur_n],
                        &ranks[3][..cur_n], &ranks[4][..cur_n], &ranks[5][..cur_n],
                    ];
                    let e_bf = bfp64_finalize_4stream_soa(
                        [&n0_w[..cur_n], &n1_w[..cur_n], &ws[4][..cur_n], &ws[5][..cur_n]],
                        [&n0_e[..cur_blks], &n1_e[..cur_blks], &es[4][..cur_blks], &es[5][..cur_blks]],
                        [&n0_fb[..cur_n], &n1_fb[..cur_n]],
                        &raw_refs,
                        true,
                        &mut out_bf[..cur_n],
                    );
                    let e_f = bfp64_finalize_4stream_soa(
                        [&n0_w[..cur_n], &n1_w[..cur_n], &ws[4][..cur_n], &ws[5][..cur_n]],
                        [&n0_e[..cur_blks], &n1_e[..cur_blks], &es[4][..cur_blks], &es[5][..cur_blks]],
                        [&n0_fb[..cur_n], &n1_fb[..cur_n]],
                        &raw_refs,
                        false,
                        &mut out_f[..cur_n],
                    );
                    if !is_adv_chunk {
                        real_n += cur_n as u64;
                        r_esc_bf += e_bf;
                        r_esc_f += e_f;
                    } else {
                        a_esc_bf += e_bf;
                    }
                    for i in 0..cur_n {
                        let parts = [
                            ranks[0][i], ranks[1][i], ranks[2][i],
                            ranks[3][i], ranks[4][i], ranks[5][i],
                        ];
                        let ref_f = exact_sum_binned16_fast_to_f32_rne(&parts);
                        let ref_bf = f32_to_bf16_rne(ref_f) as u32;
                        if out_bf[i] != ref_bf || out_f[i] != ref_f.to_bits() {
                            return Err(format!(
                                "44B randomized mismatch at blk={} i={}: bf={:#x}/{:#x} f32={:#x}/{:#x}",
                                b, i, out_bf[i], ref_bf, out_f[i], ref_f.to_bits()
                            ));
                        }
                    }
                    checked += cur_n as u64;
                    b += cur_blks;
                }
                Ok((checked, real_n, r_esc_bf, r_esc_f, a_esc_bf))
            }));
        }
        let (mut c_all, mut rn, mut rbf, mut rf, mut abf) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for h in handles {
            let (c, r, b, f, a) = h.join().map_err(|_| "44B worker panicked".to_string())??;
            c_all += c;
            rn += r;
            rbf += b;
            rf += f;
            abf += a;
        }
        Ok((c_all, rn, rbf, rf, abf))
    })?;

    let real_bf_pct = (real_esc_bf as f64) * 100.0 / (real_checked.max(1) as f64);
    let real_f32_pct = (real_esc_f32 as f64) * 100.0 / (real_checked.max(1) as f64);
    if real_bf_pct > 0.2 {
        return Err(format!("44B realistic BF16 escape rate {real_bf_pct:.5}% exceeds 0.2% gate"));
    }
    println!(
        "[44B] F1-G1 Adversarial ({} cases) + {tot_checked} Randomized 6-Rank Early-Reduction -> 4-Stream Finalize: 0 ULP (0 diffs) | realistic esc BF16={real_bf_pct:.5}% F32={real_f32_pct:.4}% (adv_esc_bf={adv_esc_bf}): PASS",
        adv_cases.len(),
    );
    Ok(())
}

fn verify_44c_med_delta_and_helper_freeze() -> Result<(), String> {
    // 1. Medium-Delta Prefill Fast Path (`M = 96..1024`, `prefix_reused > 0`, `0` tail-borrow!)
    let p_short = resolve_med_delta_prefill_plan(48, 50, 100_000, true, 65_536, true, 64, true);
    let p_med_lo = resolve_med_delta_prefill_plan(
        MED_DELTA_FAST_MIN_TOKENS, MED_DELTA_FAST_MIN_TOKENS, 128, true, 65_536, true, 64, true,
    );
    let p_med_mid = resolve_med_delta_prefill_plan(384, 384, 150_000, true, 65_536, true, 64, true);
    let p_med_hi = resolve_med_delta_prefill_plan(
        MED_DELTA_FAST_MAX_TOKENS, MED_DELTA_FAST_MAX_TOKENS, 200_000, true, 65_536, true, 64, true,
    );
    let p_large = resolve_med_delta_prefill_plan(2_048, 2_048, 200_000, true, 65_536, true, 64, true);
    let p_cold = resolve_med_delta_prefill_plan(384, 384, 0, true, 65_536, true, 64, true);
    let p_off = resolve_med_delta_prefill_plan(384, 384, 150_000, true, 65_536, true, 64, false);

    if p_short != (PrefillDispatchMode::ShortBackbone { chunk: 16 })
        || p_med_lo != (PrefillDispatchMode::MedDeltaZeroBorrow { chunk: MED_DELTA_ZERO_BORROW_CHUNK })
        || p_med_mid != (PrefillDispatchMode::MedDeltaZeroBorrow { chunk: MED_DELTA_ZERO_BORROW_CHUNK })
        || p_med_hi != (PrefillDispatchMode::MedDeltaZeroBorrow { chunk: MED_DELTA_ZERO_BORROW_CHUNK })
        || p_large != (PrefillDispatchMode::Superchunk { chunk: 2_048 })
        || p_cold != (PrefillDispatchMode::Superchunk { chunk: 384 })
        || p_off != (PrefillDispatchMode::Superchunk { chunk: 384 })
    {
        return Err(format!(
            "44C med-delta dispatch mismatch: short={p_short:?} med_lo={p_med_lo:?} med_mid={p_med_mid:?} med_hi={p_med_hi:?} large={p_large:?} cold={p_cold:?} off={p_off:?}"
        ));
    }

    // 2. SystemPrefixCache floor lowered to 128 tokens
    if SYS_PREFIX_MIN_TOKENS_DEFAULT != 128 {
        return Err(format!(
            "44C SYS_PREFIX_MIN_TOKENS_DEFAULT={} != 128",
            SYS_PREFIX_MIN_TOKENS_DEFAULT
        ));
    }

    // 3. Helper classifier & read-only Sess-EWMA / SeqMoE / SLRU cache freeze!
    if !is_short_helper_request(0.0, 16)
        || !is_short_helper_request(0.0, 1)
        || is_short_helper_request(0.0, 17)
        || is_short_helper_request(0.7, 8)
    {
        return Err("44C is_short_helper_request boundary check failed".into());
    }

    let mut lru = LruExpertTable::new_with_mode(64, true);
    lru.enable_sess_ewma(4);
    lru.enable_seqmoe_prefetch(4);
    for e in 0u16..48 {
        lru.admit_prewarm_slot(0, e, true, 4);
    }
    lru.finish_prewarm();
    // Warm up Session 0 on experts `0..8`
    for _ in 0..8 {
        lru.begin_decode_step(0);
        let _ = lru.resolve_decode_async(0, &[0, 1, 2, 3, 4, 5, 6, 7], 2, true);
    }
    let ew_before: Vec<f32> = (0u16..8)
        .map(|e| lru.sess_ewma.as_ref().unwrap().score(0, e))
        .collect();
    let promos_before = lru.async_promos;
    let res_before = lru.resident_count();

    // Freeze for short helper call hammering unrelated cold experts `100..220` + slot switch!
    lru.set_cache_updates_frozen(true);
    lru.on_session_switch(1);
    let mut helper_hits = 0usize;
    for step in 0..10u16 {
        lru.begin_decode_step(1);
        let batch = [0u16, 1, 100 + step * 4, 101 + step * 4, 102 + step * 4, 103 + step * 4];
        let (gpu_p, cpu_o, promo) = lru.resolve_decode_async(0, &batch, 1, true);
        helper_hits += gpu_p.len();
        if promo.is_some() || gpu_p.len() != 2 || cpu_o.len() != 4 {
            return Err(format!(
                "44C frozen helper mutated cache: hits={} misses={} promo={:?}",
                gpu_p.len(), cpu_o.len(), promo
            ));
        }
    }
    let ew_after: Vec<f32> = (0u16..8)
        .map(|e| lru.sess_ewma.as_ref().unwrap().score(0, e))
        .collect();
    let promos_after = lru.async_promos;
    let res_after = lru.resident_count();
    lru.set_cache_updates_frozen(false);

    if ew_before != ew_after || promos_before != promos_after || res_before != res_after || helper_hits != 20 {
        return Err(format!(
            "44C helper freeze violated invariants: ew_match={} promos={}/{} res={}/{} helper_hits={}",
            ew_before == ew_after, promos_before, promos_after, res_before, res_after, helper_hits
        ));
    }

    println!(
        "[44C] Med-Delta Prefill (M=96..1024 -> 0-borrow M=32) | SysPrefix floor=128 | Helper Cache Freeze (0 evictions, 0 EWMA drift, 20/20 hits served): PASS"
    );
    Ok(())
}

fn verify_44d_volta_gpu_silicon(gpu_id: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(Some(gpu_id))?;
    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let stg_va = dev.buf(stg).gpu_va;

    let upload_buf = |dev: &mut VoltaDevice, dst_va: u64, data: &[u8]| -> Result<(), String> {
        dev.buf_mut(stg).as_mut_slice()[..data.len()].copy_from_slice(data);
        dev.dma_copy(dst_va, stg_va, data.len())
    };
    let download_buf = |dev: &mut VoltaDevice, src_va: u64, out: &mut [u8]| -> Result<(), String> {
        dev.dma_copy(stg_va, src_va, out.len())?;
        out.copy_from_slice(&dev.buf(stg).as_slice()[..out.len()]);
        Ok(())
    };
    let upload_k = |dev: &mut VoltaDevice, k: &GeneratedKernel| -> Result<u64, String> {
        let id = dev.alloc_vram(((k.code.len() + 4095) & !4095) + 4096)?;
        let va = dev.buf(id).gpu_va;
        upload_buf(dev, va, &k.code)?;
        Ok(va)
    };

    const D: usize = 5_120;
    const M: usize = 4;
    const N: usize = M * D; // 20,480 elements across 4 tokens (80 blocks/token)!
    const N_BLKS: usize = N / BFP64_BLOCK_LEN;

    // 4 GPU ranks + 4 CPU ranks (rank 2 & 3 inactive on even tokens, active on odd tokens -> tests cpu_mask!)
    let mut rng = XorShift64(0x44D0_511C_0001u64);
    let mut gpu_b16: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
    let mut cpu_b16: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
    let cpu_masks: [u32; 4] = [0b1111, 0b1010, 0b0101, 0b0011];

    for tok in 0..M {
        for col in 0..D {
            let idx = tok * D + col;
            let pat = col & 63;
            for r in 0..4 {
                gpu_b16[r][idx] = match pat {
                    0 => BinnedAcc16::ZERO,
                    1 if r == 0 => f32_to_binned16(1.0),
                    1 if r == 1 => f32_to_binned16(1.0 / 256.0),
                    2 if r < 2 => f32_to_binned16(if r == 0 { 16384.0 } else { -16384.0 }),
                    3 => dyadic_to_binned16(((rng.next() & 15) as i128) - 7, -36 - (r as i32) * 8),
                    _ => f32_to_binned16(rng.f32_gauss() * 1.5),
                };
                if ((cpu_masks[r] >> tok) & 1) != 0 {
                    cpu_b16[r][idx] = match pat {
                        2 if r == 0 => dyadic_to_binned16(1, -134),
                        _ => f32_to_binned16(rng.f32_gauss() * 0.9),
                    };
                }
            }
        }
    }

    // Upload 4 GPU + 4 CPU raw BinnedAcc16 buffers, encode CPU ranks on host matching `encode_and_publish_cpu_cold_bfp64`
    let mut gpu_raw_vas = [0u64; 4];
    let mut gpu_w_vas = [0u64; 4];
    let mut gpu_e_vas = [0u64; 4];
    let mut cpu_raw_vas = [0u64; 4];
    let mut cpu_w_vas = [0u64; 4];
    let mut cpu_e_vas = [0u64; 4];
    let mut mask_vas = [0u64; 4];
    for r in 0..4 {
        let g_raw_id = dev.alloc_vram(N * 16)?;
        gpu_raw_vas[r] = dev.buf(g_raw_id).gpu_va;
        let g_bytes = unsafe { std::slice::from_raw_parts(gpu_b16[r].as_ptr() as *const u8, N * 16) };
        upload_buf(&mut dev, gpu_raw_vas[r], g_bytes)?;

        let gw_id = dev.alloc_vram(N * 4)?;
        let ge_id = dev.alloc_vram(N_BLKS * 2)?;
        gpu_w_vas[r] = dev.buf(gw_id).gpu_va;
        gpu_e_vas[r] = dev.buf(ge_id).gpu_va;

        let c_raw_id = dev.alloc_vram(N * 16)?;
        cpu_raw_vas[r] = dev.buf(c_raw_id).gpu_va;
        let c_bytes = unsafe { std::slice::from_raw_parts(cpu_b16[r].as_ptr() as *const u8, N * 16) };
        upload_buf(&mut dev, cpu_raw_vas[r], c_bytes)?;

        let mut cw = vec![0u32; N];
        let mut ce = vec![0i16; N_BLKS];
        encode_binned16_slice_to_bfp64_soa(&cpu_b16[r], &mut cw, &mut ce);
        let cw_id = dev.alloc_vram(N * 4)?;
        let ce_id = dev.alloc_vram(N_BLKS * 2)?;
        cpu_w_vas[r] = dev.buf(cw_id).gpu_va;
        cpu_e_vas[r] = dev.buf(ce_id).gpu_va;
        upload_buf(&mut dev, cpu_w_vas[r], unsafe { std::slice::from_raw_parts(cw.as_ptr() as *const u8, N * 4) })?;
        upload_buf(&mut dev, cpu_e_vas[r], unsafe { std::slice::from_raw_parts(ce.as_ptr() as *const u8, N_BLKS * 2) })?;

        let m_id = dev.alloc_vram(64)?;
        mask_vas[r] = dev.buf(m_id).gpu_va;
        upload_buf(&mut dev, mask_vas[r], &cpu_masks[r].to_le_bytes())?;
    }

    let alloc_va = |dev: &mut VoltaDevice, sz: usize| -> Result<u64, String> {
        let id = dev.alloc_vram(sz)?;
        Ok(dev.buf(id).gpu_va)
    };
    let mut pre_w_vas = [0u64; 2];
    let mut pre_e_vas = [0u64; 2];
    let mut fb_vas = [0u64; 2];
    for nd in 0..2 {
        pre_w_vas[nd] = alloc_va(&mut dev, N * 4)?;
        pre_e_vas[nd] = alloc_va(&mut dev, N_BLKS * 2)?;
        fb_vas[nd] = alloc_va(&mut dev, N)?;
    }
    let out_bf_va = alloc_va(&mut dev, N * 2)?;
    let out_f32_va = alloc_va(&mut dev, N * 4)?;

    // Build exact 128B `bfp_desc` and 96B `raw_desc` matching `allreduce.rs`
    let mut bfp_desc = [0u8; 128];
    let w_streams = [pre_w_vas[0], pre_w_vas[1], cpu_w_vas[0], cpu_w_vas[1], cpu_w_vas[2], cpu_w_vas[3]];
    let e_streams = [pre_e_vas[0], pre_e_vas[1], cpu_e_vas[0], cpu_e_vas[1], cpu_e_vas[2], cpu_e_vas[3]];
    for k in 0..6 {
        bfp_desc[k * 8..(k + 1) * 8].copy_from_slice(&w_streams[k].to_le_bytes());
        bfp_desc[48 + k * 8..48 + (k + 1) * 8].copy_from_slice(&e_streams[k].to_le_bytes());
    }
    for r in 0..4 {
        bfp_desc[96 + r * 8..96 + (r + 1) * 8].copy_from_slice(&mask_vas[r].to_le_bytes());
    }
    let bfp_desc_va = alloc_va(&mut dev, 256)?;
    upload_buf(&mut dev, bfp_desc_va, &bfp_desc)?;

    let mut raw_desc = [0u8; 96];
    for r in 0..4 {
        raw_desc[r * 8..(r + 1) * 8].copy_from_slice(&gpu_raw_vas[r].to_le_bytes());
        raw_desc[32 + r * 8..32 + (r + 1) * 8].copy_from_slice(&cpu_raw_vas[r].to_le_bytes());
        raw_desc[64 + r * 8..64 + (r + 1) * 8].copy_from_slice(&mask_vas[r].to_le_bytes());
    }
    let raw_desc_va = alloc_va(&mut dev, 256)?;
    upload_buf(&mut dev, raw_desc_va, &raw_desc)?;

    let k_enc = emit_bfp64_encode_from_binned16_sm70();
    let k_s1 = emit_gpu_ar_bfp64_early_stage1_sm70();
    let k_f_bf = emit_gpu_ar_bfp64_finalize_sm70(true);
    let k_f_f32 = emit_gpu_ar_bfp64_finalize_sm70(false);
    let va_enc = upload_k(&mut dev, &k_enc)?;
    let va_s1 = upload_k(&mut dev, &k_s1)?;
    let va_f_bf = upload_k(&mut dev, &k_f_bf)?;
    let va_f_f32 = upload_k(&mut dev, &k_f_f32)?;

    let gx = (D / 64) as u32;
    let gy = M as u16;
    // 1. Launch `sass_bfp64_encode_from_binned16_sm70` for all 4 GPU ranks
    for r in 0..4 {
        let mut pe = Vec::with_capacity(28);
        pe.extend_from_slice(&gpu_raw_vas[r].to_le_bytes());
        pe.extend_from_slice(&gpu_w_vas[r].to_le_bytes());
        pe.extend_from_slice(&gpu_e_vas[r].to_le_bytes());
        pe.extend_from_slice(&(D as u32).to_le_bytes());
        dev.launch_compute(va_enc, None, k_enc.regs, k_enc.barriers, k_enc.smem_bytes, 0, (gx, gy, 1), (k_enc.block_x, 1, 1), &pe, 1)?;
    }
    // 2. Launch `sass_gpu_ar_bfp64_early_stage1_sm70` for node 0 (g0+g1) and node 1 (g2+g3)
    for nd in 0..2 {
        let (r0, r1) = (nd * 2, nd * 2 + 1);
        let mut ps1 = Vec::with_capacity(60);
        ps1.extend_from_slice(&gpu_w_vas[r0].to_le_bytes());
        ps1.extend_from_slice(&gpu_e_vas[r0].to_le_bytes());
        ps1.extend_from_slice(&gpu_w_vas[r1].to_le_bytes());
        ps1.extend_from_slice(&gpu_e_vas[r1].to_le_bytes());
        ps1.extend_from_slice(&pre_w_vas[nd].to_le_bytes());
        ps1.extend_from_slice(&pre_e_vas[nd].to_le_bytes());
        ps1.extend_from_slice(&fb_vas[nd].to_le_bytes());
        ps1.extend_from_slice(&(D as u32).to_le_bytes());
        dev.launch_compute(va_s1, None, k_s1.regs, k_s1.barriers, k_s1.smem_bytes, 0, (gx, gy, 1), (k_s1.block_x, 1, 1), &ps1, 1)?;
    }
    // 3. Launch `sass_gpu_ar_bfp64_finalize_{bf16,f32}_sm70`
    let mut ps2_bf = Vec::with_capacity(44);
    ps2_bf.extend_from_slice(&bfp_desc_va.to_le_bytes());
    ps2_bf.extend_from_slice(&fb_vas[0].to_le_bytes());
    ps2_bf.extend_from_slice(&fb_vas[1].to_le_bytes());
    ps2_bf.extend_from_slice(&out_bf_va.to_le_bytes());
    ps2_bf.extend_from_slice(&raw_desc_va.to_le_bytes());
    ps2_bf.extend_from_slice(&(D as u32).to_le_bytes());
    let ns_bf = dev.launch_compute(va_f_bf, None, k_f_bf.regs, k_f_bf.barriers, k_f_bf.smem_bytes, 0, (gx, gy, 1), (k_f_bf.block_x, 1, 1), &ps2_bf, 1)?;

    let mut ps2_f32 = Vec::with_capacity(44);
    ps2_f32.extend_from_slice(&bfp_desc_va.to_le_bytes());
    ps2_f32.extend_from_slice(&fb_vas[0].to_le_bytes());
    ps2_f32.extend_from_slice(&fb_vas[1].to_le_bytes());
    ps2_f32.extend_from_slice(&out_f32_va.to_le_bytes());
    ps2_f32.extend_from_slice(&raw_desc_va.to_le_bytes());
    ps2_f32.extend_from_slice(&(D as u32).to_le_bytes());
    let ns_f32 = dev.launch_compute(va_f_f32, None, k_f_f32.regs, k_f_f32.barriers, k_f_f32.smem_bytes, 0, (gx, gy, 1), (k_f_f32.block_x, 1, 1), &ps2_f32, 1)?;

    // Stage-by-stage GPU vs CPU bit-exact verification (encode -> early_stage1 -> finalize)!
    let mut cpu_gw = vec![vec![0u32; N]; 4];
    let mut cpu_ge = vec![vec![0i16; N_BLKS]; 4];
    for r in 0..4 {
        encode_binned16_slice_to_bfp64_soa(&gpu_b16[r], &mut cpu_gw[r], &mut cpu_ge[r]);
        let mut gw_b = vec![0u8; N * 4];
        let mut ge_b = vec![0u8; N_BLKS * 2];
        download_buf(&mut dev, gpu_w_vas[r], &mut gw_b)?;
        download_buf(&mut dev, gpu_e_vas[r], &mut ge_b)?;
        for b in 0..N_BLKS {
            let g_e = i16::from_le_bytes([ge_b[2 * b], ge_b[2 * b + 1]]);
            if g_e != cpu_ge[r][b] {
                return Err(format!("44D Stage-0 encode exp diff rank={r} blk={b}: gpu={g_e} != cpu={}", cpu_ge[r][b]));
            }
        }
        for i in 0..N {
            let g_w = u32::from_le_bytes([gw_b[4 * i], gw_b[4 * i + 1], gw_b[4 * i + 2], gw_b[4 * i + 3]]);
            if g_w != cpu_gw[r][i] {
                return Err(format!("44D Stage-0 encode word diff rank={r} idx={i}: gpu={g_w:#010x} != cpu={:#010x}", cpu_gw[r][i]));
            }
        }
    }
    for nd in 0..2 {
        let mut c_pw = vec![0u32; N];
        let mut c_pe = vec![0i16; N_BLKS];
        let mut c_fb = vec![0u8; N];
        bfp64_early_reduce_pair_soa(&cpu_gw[nd * 2], &cpu_ge[nd * 2], &cpu_gw[nd * 2 + 1], &cpu_ge[nd * 2 + 1], &mut c_pw, &mut c_pe, &mut c_fb);
        let mut pw_b = vec![0u8; N * 4];
        let mut pe_b = vec![0u8; N_BLKS * 2];
        let mut fb_b = vec![0u8; N];
        download_buf(&mut dev, pre_w_vas[nd], &mut pw_b)?;
        download_buf(&mut dev, pre_e_vas[nd], &mut pe_b)?;
        download_buf(&mut dev, fb_vas[nd], &mut fb_b)?;
        for b in 0..N_BLKS {
            let g_e = i16::from_le_bytes([pe_b[2 * b], pe_b[2 * b + 1]]);
            if g_e != c_pe[b] {
                return Err(format!("44D Stage-1 early_reduce exp diff node={nd} blk={b}: gpu={g_e} != cpu={}", c_pe[b]));
            }
        }
        for i in 0..N {
            let g_w = u32::from_le_bytes([pw_b[4 * i], pw_b[4 * i + 1], pw_b[4 * i + 2], pw_b[4 * i + 3]]);
            if g_w != c_pw[i] || fb_b[i] != c_fb[i] {
                return Err(format!("44D Stage-1 early_reduce diff node={nd} idx={i}: gpu=({g_w:#010x}, fb={}) != cpu=({:#010x}, fb={})", fb_b[i], c_pw[i], c_fb[i]));
            }
        }
    }

    let mut got_bf_bytes = vec![0u8; N * 2];
    let mut got_f32_bytes = vec![0u8; N * 4];
    download_buf(&mut dev, out_bf_va, &mut got_bf_bytes)?;
    download_buf(&mut dev, out_f32_va, &mut got_f32_bytes)?;

    let mut bf_diffs = 0usize;
    let mut f32_diffs = 0usize;
    let mut first_err: Option<String> = None;
    for tok in 0..M {
        for col in 0..D {
            let i = tok * D + col;
            let mut parts = Vec::with_capacity(8);
            for r in 0..4 {
                parts.push(gpu_b16[r][i]);
            }
            for r in 0..4 {
                if ((cpu_masks[r] >> tok) & 1) != 0 {
                    parts.push(cpu_b16[r][i]);
                }
            }
            let ref_f = exact_sum_binned16_fast_to_f32_rne(&parts);
            let ref_bf = f32_to_bf16_rne(ref_f);
            let got_bf = u16::from_le_bytes([got_bf_bytes[2 * i], got_bf_bytes[2 * i + 1]]);
            let got_f = u32::from_le_bytes([
                got_f32_bytes[4 * i], got_f32_bytes[4 * i + 1], got_f32_bytes[4 * i + 2], got_f32_bytes[4 * i + 3],
            ]);
            if got_bf != ref_bf {
                if first_err.is_none() {
                    first_err = Some(format!(
                        "44D Stage-2 Finalize BF16 diff at tok={tok} col={col}: got_bf={got_bf:#06x} ref_bf={ref_bf:#06x} got_f={got_f:#010x} ref_f={:#010x}",
                        ref_f.to_bits()
                    ));
                }
                bf_diffs += 1;
            }
            if got_f != ref_f.to_bits() {
                if first_err.is_none() {
                    first_err = Some(format!(
                        "44D Stage-2 Finalize F32 diff at tok={tok} col={col}: got_f={got_f:#010x} ref_f={:#010x}",
                        ref_f.to_bits()
                    ));
                }
                f32_diffs += 1;
            }
        }
    }
    if let Some(err) = first_err {
        return Err(format!("{err} (tot bf_diffs={bf_diffs}/{N}, f32_diffs={f32_diffs}/{N})"));
    }
    println!(
        "[44D] REAL VOLTA GPU{gpu_id} SILICON (4x GPU + 4x CPU, M={M}x{D}={N} elems, 4 SASS kernels): 0 ULP (bf16_diffs={bf_diffs}, f32_diffs={f32_diffs}) | finalize bf16={:.1}us f32={:.1}us: PASS",
        (ns_bf as f64) / 1e3,
        (ns_f32 as f64) / 1e3
    );
    Ok(())
}

pub fn run_pr44_verify(gpu_id: Option<usize>) -> Result<(), String> {
    let t0 = Instant::now();
    println!("=========================================================================");
    println!("  PR #44 VERIFIER — Early Reduction + Bfp64I32 (4B) + Med-Delta Prefill");
    println!("=========================================================================");
    verify_44a_sass_and_compression()?;
    verify_44b_bfp64_exactness()?;
    verify_44c_med_delta_and_helper_freeze()?;
    if let Some(gid) = gpu_id {
        verify_44d_volta_gpu_silicon(gid)?;
    }
    println!("=========================================================================");
    println!(
        "  PR #44 VERIFIER: ALL {} GATES PASSED (Early-Reduction Bfp64I32 + Med-Delta + Helper Freeze) in {:.2}s!",
        if gpu_id.is_some() { "LOCAL + VOLTA SILICON" } else { "LOCAL" },
        t0.elapsed().as_secs_f64()
    );
    println!("=========================================================================");
    Ok(())
}

#[cfg(test)]
mod sm70_sass_emu_tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Flat virtual-address memory map for raw Volta `sm_70` 128-bit SASS emulation.
    struct EmuMem {
        regions: BTreeMap<u64, Vec<u8>>,
        next_va: u64,
    }
    impl EmuMem {
        fn new() -> Self {
            Self { regions: BTreeMap::new(), next_va: 0x0001_0000_0000u64 }
        }
        fn alloc(&mut self, bytes: usize) -> u64 {
            let va = self.next_va;
            let sz = (bytes + 4095) & !4095;
            self.regions.insert(va, vec![0u8; sz.max(4096)]);
            self.next_va += (sz.max(4096) + 4096) as u64;
            va
        }
        fn write_bytes(&mut self, va: u64, data: &[u8]) {
            let (&base, buf) = self.regions.range_mut(..=va).next_back().expect("unmapped VA write");
            let off = (va - base) as usize;
            buf[off..off + data.len()].copy_from_slice(data);
        }
        fn read_bytes(&self, va: u64, len: usize) -> &[u8] {
            let (&base, buf) = self.regions.range(..=va).next_back().expect("unmapped VA read");
            let off = (va - base) as usize;
            &buf[off..off + len]
        }
        fn read_u32(&self, va: u64) -> u32 {
            u32::from_le_bytes(self.read_bytes(va, 4).try_into().unwrap())
        }
        fn read_u16(&self, va: u64) -> u16 {
            u16::from_le_bytes(self.read_bytes(va, 2).try_into().unwrap())
        }
        fn read_u8(&self, va: u64) -> u8 {
            self.read_bytes(va, 1)[0]
        }
    }

    #[derive(Clone)]
    struct ThreadState {
        r: [u32; 256],
        p: [bool; 8],
        pc: usize,
        exited: bool,
        at_bar: bool,
        bar_gen: u32,
        steps: usize,
        cycle: u64,
        reg_ready: [u64; 256],
        pred_ready: [u64; 8],
        /// Scoreboard bitmask pending on each register (bit `b` set if written by var-lat `wr=b` and not yet waited!)
        reg_sb: [u8; 256],
    }
    impl ThreadState {
        fn new() -> Self {
            let mut p = [false; 8];
            p[7] = true; // PT
            Self {
                r: [0u32; 256],
                p,
                pc: 0,
                exited: false,
                at_bar: false,
                bar_gen: 0,
                steps: 0,
                cycle: 0,
                reg_ready: [0u64; 256],
                pred_ready: [0u64; 8],
                reg_sb: [0u8; 256],
            }
        }
        #[inline]
        fn apply_wait(&mut self, wait_mask: u8) {
            if wait_mask == 0 { return; }
            for sb in &mut self.reg_sb {
                *sb &= !wait_mask;
            }
        }
        #[inline]
        fn check_read_reg(&self, kname: &str, pc: usize, idx: u8) {
            if idx == 255 { return; }
            assert_eq!(
                self.reg_sb[idx as usize], 0,
                "{kname}: SCOREBOARD RAW HAZARD at pc={pc} reading R{idx} (pending sb mask={:#04x})!",
                self.reg_sb[idx as usize]
            );
            assert!(
                self.cycle >= self.reg_ready[idx as usize],
                "{kname}: FIXED-LATENCY RAW HAZARD at pc={pc} reading R{idx} at cyc={} < ready={}!",
                self.cycle, self.reg_ready[idx as usize]
            );
        }
        #[inline]
        fn check_read_pred(&self, kname: &str, pc: usize, code4: u8, is_bra: bool) {
            let idx = (code4 & 7) as usize;
            if idx == 7 { return; }
            let extra = if is_bra { 7u64 } else { 0u64 }; // Volta ISETP -> BRA = 13 cyc, ISETP -> SEL/IADD3.X = 6 cyc
            assert!(
                self.cycle >= self.pred_ready[idx] + extra,
                "{kname}: PREDICATE RAW HAZARD at pc={pc} reading P{idx} (bra={is_bra}) at cyc={} < ready={}!",
                self.cycle, self.pred_ready[idx] + extra
            );
        }
        #[inline]
        fn reg(&self, idx: u8) -> u32 {
            if idx == 255 { 0 } else { self.r[idx as usize] }
        }
        #[inline]
        fn set_reg_lat(&mut self, idx: u8, v: u32, lat: u64, wr_sb: u8) {
            if idx != 255 {
                self.r[idx as usize] = v;
                self.reg_ready[idx as usize] = self.cycle + lat;
                self.reg_sb[idx as usize] = if wr_sb < 6 { 1u8 << wr_sb } else { 0 };
            }
        }
        #[inline]
        fn set_reg(&mut self, idx: u8, v: u32) {
            self.set_reg_lat(idx, v, 4, 7); // Volta sm_70 INT32 ALU bypass = 4 cycles!
        }
        #[inline]
        fn pred(&self, code4: u8) -> bool {
            let idx = (code4 & 7) as usize;
            let neg = (code4 & 8) != 0;
            let v = if idx == 7 { true } else { self.p[idx] };
            if neg { !v } else { v }
        }
        #[inline]
        fn set_pred(&mut self, idx: u8, v: bool) {
            if (idx & 7) != 7 {
                self.p[(idx & 7) as usize] = v;
                // Volta ISETP -> consumer latency: 13 cycles for BRA/guarded, 6 cycles for SEL/IADD3.X
                self.pred_ready[(idx & 7) as usize] = self.cycle + 6;
            }
        }
    }

    fn read_cbuf(params: &[u8], bank: u8, off: u16) -> u32 {
        assert_eq!(bank, 0, "unexpected cbuf bank {bank}");
        assert!(off >= 0x160, "unexpected cbuf off {off:#x}");
        let idx = (off - 0x160) as usize;
        u32::from_le_bytes(params[idx..idx + 4].try_into().unwrap())
    }

    fn read_cbuf64(params: &[u8], bank: u8, off: u16) -> u64 {
        let lo = read_cbuf(params, bank, off) as u64;
        let hi = read_cbuf(params, bank, off + 4) as u64;
        lo | (hi << 32)
    }

    /// Execute a raw 128-bit Volta `sm_70` SASS kernel with ITS warp-convergence enforcement!
    fn emu_launch(
        k: &GeneratedKernel,
        grid: (u32, u32),
        params: &[u8],
        mem: &mut EmuMem,
    ) {
        let n_insns = k.code.len() / 16;
        let mut insns = Vec::with_capacity(n_insns);
        for i in 0..n_insns {
            let lo = u64::from_le_bytes(k.code[i * 16..i * 16 + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(k.code[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            insns.push((lo, hi));
        }
        let bx_n = k.block_x as usize;
        assert!(bx_n % 32 == 0);
        let n_warps = bx_n / 32;

        for cy in 0..grid.1 {
            for cx in 0..grid.0 {
                let mut smem = vec![0u8; (k.smem_bytes as usize).max(64)];
                let mut ts: Vec<ThreadState> = (0..bx_n).map(|_| ThreadState::new()).collect();
                let mut warp_diverged = vec![false; n_warps];

                // Step warps in lockstep while converged; detect any divergent BRA before SHFL!
                loop {
                    if ts.iter().all(|t| t.exited) {
                        break;
                    }
                    // Release CTA barrier once every non-exited thread arrived (must be ALL threads!)
                    if ts.iter().all(|t| t.at_bar || t.exited) {
                        assert!(ts.iter().all(|t| t.at_bar), "{}: partial CTA reached BAR.SYNC!", k.name);
                        for t in &mut ts {
                            t.at_bar = false;
                            t.bar_gen += 1;
                        }
                    }

                    for w in 0..n_warps {
                        let base = w * 32;
                        // Find active PCs in this warp (for non-exited, non-barrier threads)
                        let mut min_pc = usize::MAX;
                        for l in 0..32 {
                            let t = &ts[base + l];
                            if !t.exited && !t.at_bar && t.pc < min_pc {
                                min_pc = t.pc;
                            }
                        }
                        if min_pc == usize::MAX {
                            continue;
                        }
                        let (lo, hi) = insns[min_pc];
                        let op12 = (lo & 0xFFF) as u16;
                        let op9 = (lo & 0x1FF) as u16;
                        let form = ((lo >> 9) & 0x7) as u8;
                        let guard = ((lo >> 12) & 0xF) as u8;
                        let stall_cyc = ((hi >> 41) & 0xF) as u64;
                        let wr_sb = ((hi >> 46) & 0x7) as u8;
                        let wait_mask = ((hi >> 52) & 0x3F) as u8;

                        // Active lanes currently at `min_pc`
                        let mut at_pc_mask = 0u32;
                        for l in 0..32 {
                            let t = &ts[base + l];
                            if !t.exited && !t.at_bar && t.pc == min_pc {
                                at_pc_mask |= 1u32 << l;
                            }
                        }

                        // Special case: SHFL.BFLY (`0x0f89` / `0x0389` shfl_war)
                        if op12 == 0x0389 || op12 == 0x0f89 {
                            if guard == 0xF {
                                // `@!PT SHFL` Volta HW WAR -> no-op
                                for l in 0..32 {
                                    if (at_pc_mask >> l) & 1 != 0 {
                                        ts[base + l].apply_wait(wait_mask);
                                        ts[base + l].cycle += stall_cyc.max(1);
                                        ts[base + l].pc += 1;
                                    }
                                }
                                continue;
                            }
                            assert!(
                                !warp_diverged[w] && at_pc_mask == u32::MAX,
                                "{}: Volta sm_70 ITS VIOLATION! SHFL at pc={} executed with diverged warp (diverged={}, mask={:#010x})!",
                                k.name, min_pc, warp_diverged[w], at_pc_mask
                            );
                            let rd = ((lo >> 16) & 0xFF) as u8;
                            let ra = ((lo >> 24) & 0xFF) as u8;
                            let mask = ((lo >> 53) & 0x1F) as usize;
                            let mode = ((lo >> 58) & 0x3) as u8;
                            assert_eq!(mode, 3, "only SHFL.BFLY supported in emu");
                            for l in 0..32 {
                                ts[base + l].apply_wait(wait_mask);
                                ts[base + l].check_read_reg(&k.name, min_pc, ra);
                            }
                            let vals: [u32; 32] = std::array::from_fn(|l| ts[base + l].reg(ra));
                            for l in 0..32 {
                                let t = &mut ts[base + l];
                                if t.pred(guard) {
                                    t.set_reg_lat(rd, vals[l ^ mask], 0, wr_sb);
                                }
                                t.cycle += stall_cyc.max(1);
                                t.pc += 1;
                            }
                            continue;
                        }

                        // Track divergent BRA within a warp
                        let mut bra_taken = 0u32;
                        let mut bra_not_taken = 0u32;

                        for l in 0..32 {
                            if (at_pc_mask >> l) & 1 == 0 {
                                continue;
                            }
                            let tid = base + l;
                            let t = &mut ts[tid];
                            t.steps += 1;
                            assert!(t.steps < 50_000, "{}: infinite loop at pc={}", k.name, min_pc);
                            t.apply_wait(wait_mask);
                            t.check_read_pred(&k.name, min_pc, guard, op12 == 0x0947);

                            if !t.pred(guard) {
                                if op12 == 0x0947 {
                                    bra_not_taken += 1;
                                }
                                t.cycle += stall_cyc.max(1);
                                t.pc += 1;
                                continue;
                            }

                            match op12 {
                                0x0918 => { t.pc += 1; } // NOP
                                0x094d => { t.exited = true; } // EXIT
                                0x0b1d => { t.at_bar = true; t.pc += 1; } // BAR.SYNC
                                0x0947 => { // BRA
                                    bra_taken += 1;
                                    // Signed 48-bit byte offset in `lo[63:16]` (actually bits 63:32 + hi[15:0])
                                    let off_lo = (lo >> 32) as u32;
                                    let off_hi = (hi & 0xFFFF) as u32;
                                    let raw48 = (off_lo as u64) | ((off_hi as u64) << 32);
                                    let rel_bytes = ((raw48 << 16) as i64) >> 16;
                                    assert_eq!(rel_bytes % 16, 0);
                                    let next_pc = ((min_pc as i64) + 1 + (rel_bytes / 16)) as usize;
                                    t.pc = next_pc;
                                }
                                0x0919 => { // S2R
                                    let rd = ((lo >> 16) & 0xFF) as u8;
                                    let sr = ((hi >> 8) & 0xFF) as u8;
                                    let v = match sr {
                                        0x00 => (tid & 31) as u32,
                                        0x21 => tid as u32,
                                        0x25 => cx,
                                        0x26 => cy,
                                        _ => panic!("{}: unhandled SR {sr:#x}", k.name),
                                    };
                                    t.set_reg_lat(rd, v, 0, wr_sb);
                                    t.pc += 1;
                                }
                                0x0805 => { // CS2R.64
                                    let rd = ((lo >> 16) & 0xFF) as u8;
                                    let sr = ((hi >> 8) & 0xFF) as u8;
                                    assert_eq!(sr, 0xFF, "only SRZ CS2R.64 supported");
                                    t.set_reg_lat(rd, 0, 1, 7);
                                    t.set_reg_lat(rd + 1, 0, 1, 7);
                                    t.pc += 1;
                                }
                                0x0381 => { // LDG.E
                                    let rd = ((lo >> 16) & 0xFF) as u8;
                                    let ra = ((lo >> 24) & 0xFF) as u8;
                                    t.check_read_reg(&k.name, min_pc, ra);
                                    t.check_read_reg(&k.name, min_pc, ra + 1);
                                    let imm24 = (((lo >> 40) & 0xFFFFFF) as i32) << 8 >> 8;
                                    let sz = ((hi >> 9) & 0x7) as u8;
                                    let addr = ((t.reg(ra) as u64) | ((t.reg(ra + 1) as u64) << 32)).wrapping_add(imm24 as i64 as u64);
                                    match sz {
                                        0 => t.set_reg_lat(rd, mem.read_u8(addr) as u32, 0, wr_sb), // B8
                                        2 => t.set_reg_lat(rd, mem.read_u16(addr) as u32, 0, wr_sb), // B16
                                        4 => t.set_reg_lat(rd, mem.read_u32(addr), 0, wr_sb), // B32
                                        5 => { // B64
                                            t.set_reg_lat(rd, mem.read_u32(addr), 0, wr_sb);
                                            t.set_reg_lat(rd + 1, mem.read_u32(addr + 4), 0, wr_sb);
                                        }
                                        6 => { // B128
                                            for k4 in 0..4u8 {
                                                t.set_reg_lat(rd + k4, mem.read_u32(addr + (k4 as u64) * 4), 0, wr_sb);
                                            }
                                        }
                                        _ => panic!("{}: unhandled LDG size {sz}", k.name),
                                    }
                                    t.pc += 1;
                                }
                                0x0386 => { // STG.E
                                    let ra = ((lo >> 24) & 0xFF) as u8;
                                    let rb = ((lo >> 32) & 0xFF) as u8;
                                    t.check_read_reg(&k.name, min_pc, ra);
                                    t.check_read_reg(&k.name, min_pc, ra + 1);
                                    t.check_read_reg(&k.name, min_pc, rb);
                                    let imm24 = (((lo >> 40) & 0xFFFFFF) as i32) << 8 >> 8;
                                    let sz = ((hi >> 9) & 0x7) as u8;
                                    let addr = ((t.reg(ra) as u64) | ((t.reg(ra + 1) as u64) << 32)).wrapping_add(imm24 as i64 as u64);
                                    match sz {
                                        0 => mem.write_bytes(addr, &[t.reg(rb) as u8]),
                                        2 => mem.write_bytes(addr, &(t.reg(rb) as u16).to_le_bytes()),
                                        4 => mem.write_bytes(addr, &t.reg(rb).to_le_bytes()),
                                        _ => panic!("{}: unhandled STG size {sz}", k.name),
                                    }
                                    t.pc += 1;
                                }
                                0x0984 => { // LDS
                                    let rd = ((lo >> 16) & 0xFF) as u8;
                                    let ra = ((lo >> 24) & 0xFF) as u8;
                                    t.check_read_reg(&k.name, min_pc, ra);
                                    let imm24 = (((lo >> 40) & 0xFFFFFF) as i32) << 8 >> 8;
                                    let sz = ((hi >> 9) & 0x7) as u8;
                                    assert_eq!(sz, 4);
                                    let off = (t.reg(ra) as i32 + imm24) as usize;
                                    t.set_reg_lat(rd, u32::from_le_bytes(smem[off..off + 4].try_into().unwrap()), 0, wr_sb);
                                    t.pc += 1;
                                }
                                0x0388 => { // STS
                                    let ra = ((lo >> 24) & 0xFF) as u8;
                                    let rb = ((lo >> 32) & 0xFF) as u8;
                                    t.check_read_reg(&k.name, min_pc, ra);
                                    t.check_read_reg(&k.name, min_pc, rb);
                                    let imm24 = (((lo >> 40) & 0xFFFFFF) as i32) << 8 >> 8;
                                    let sz = ((hi >> 9) & 0x7) as u8;
                                    assert_eq!(sz, 4);
                                    let off = (t.reg(ra) as i32 + imm24) as usize;
                                    smem[off..off + 4].copy_from_slice(&t.reg(rb).to_le_bytes());
                                    t.pc += 1;
                                }
                                _ => {
                                    // Generic 3-operand ALU (`op9` + `form`)
                                    let rd = ((lo >> 16) & 0xFF) as u8;
                                    let ra = ((lo >> 24) & 0xFF) as u8;
                                    let uses_ra = !matches!(op9, 0x002 | 0x100);
                                    if uses_ra {
                                        t.check_read_reg(&k.name, min_pc, ra);
                                    }
                                    let uses_sc = matches!(op9, 0x010 | 0x011 | 0x012 | 0x019 | 0x024 | 0x025);
                                    let (sb_val, sc_val, sc64_val) = match form {
                                        1 => {
                                            let r1 = ((lo >> 32) & 0xFF) as u8;
                                            let r2 = (hi & 0xFF) as u8;
                                            t.check_read_reg(&k.name, min_pc, r1);
                                            if uses_sc {
                                                t.check_read_reg(&k.name, min_pc, r2);
                                                if op9 == 0x025 && r2 != 255 {
                                                    t.check_read_reg(&k.name, min_pc, r2 + 1);
                                                }
                                            }
                                            let v64 = (t.reg(r2) as u64) | ((t.reg(r2.wrapping_add(1)) as u64) << 32);
                                            (t.reg(r1), t.reg(r2), v64)
                                        }
                                        2 => {
                                            let imm2 = (lo >> 32) as u32;
                                            let r1 = (hi & 0xFF) as u8;
                                            t.check_read_reg(&k.name, min_pc, r1);
                                            (t.reg(r1), imm2, imm2 as u64)
                                        }
                                        3 => {
                                            let off = ((lo >> 38) & 0xFFFF) as u16;
                                            let bank = ((lo >> 54) & 0x1F) as u8;
                                            let r1 = (hi & 0xFF) as u8;
                                            t.check_read_reg(&k.name, min_pc, r1);
                                            (t.reg(r1), read_cbuf(params, bank, off), read_cbuf64(params, bank, off))
                                        }
                                        4 => {
                                            let imm1 = (lo >> 32) as u32;
                                            let r2 = (hi & 0xFF) as u8;
                                            if uses_sc {
                                                t.check_read_reg(&k.name, min_pc, r2);
                                                if op9 == 0x025 && r2 != 255 {
                                                    t.check_read_reg(&k.name, min_pc, r2 + 1);
                                                }
                                            }
                                            let v64 = (t.reg(r2) as u64) | ((t.reg(r2.wrapping_add(1)) as u64) << 32);
                                            (imm1, t.reg(r2), v64)
                                        }
                                        5 => {
                                            let off = ((lo >> 38) & 0xFFFF) as u16;
                                            let bank = ((lo >> 54) & 0x1F) as u8;
                                            let r2 = (hi & 0xFF) as u8;
                                            if uses_sc {
                                                t.check_read_reg(&k.name, min_pc, r2);
                                                if op9 == 0x025 && r2 != 255 {
                                                    t.check_read_reg(&k.name, min_pc, r2 + 1);
                                                }
                                            }
                                            let v64 = (t.reg(r2) as u64) | ((t.reg(r2.wrapping_add(1)) as u64) << 32);
                                            (read_cbuf(params, bank, off), t.reg(r2), v64)
                                        }
                                        _ => panic!("{}: unhandled ALU form {form} op9={op9:#x}", k.name),
                                    };
                                    let va = t.reg(ra);

                                    match op9 {
                                        0x002 => t.set_reg(rd, sb_val), // MOV
                                        0x007 => { // SEL
                                            let ps = ((hi >> 23) & 0xF) as u8;
                                            t.check_read_pred(&k.name, min_pc, ps, false);
                                            t.set_reg(rd, if t.pred(ps) { va } else { sb_val });
                                        }
                                        0x00c => { // ISETP
                                            let signed = ((hi >> 9) & 1) != 0;
                                            let sop = ((hi >> 10) & 3) as u8;
                                            let cmp = ((hi >> 12) & 7) as u8;
                                            let pd = ((hi >> 17) & 7) as u8;
                                            let acc = ((hi >> 23) & 0xF) as u8;
                                            t.check_read_pred(&k.name, min_pc, acc, false);
                                            let c = if signed {
                                                let a = va as i32;
                                                let b = sb_val as i32;
                                                match cmp { 1 => a < b, 2 => a == b, 3 => a <= b, 4 => a > b, 5 => a != b, 6 => a >= b, _ => panic!() }
                                            } else {
                                                match cmp { 1 => va < sb_val, 2 => va == sb_val, 3 => va <= sb_val, 4 => va > sb_val, 5 => va != sb_val, 6 => va >= sb_val, _ => panic!() }
                                            };
                                            let av = t.pred(acc);
                                            let res = match sop { 0 => c && av, 1 => c || av, 2 => c ^ av, _ => panic!() };
                                            t.set_pred(pd, res);
                                        }
                                        0x010 => { // IADD3 / IADD3.X
                                            let is_x = ((hi >> 10) & 1) != 0;
                                            let ov0 = ((hi >> 17) & 7) as u8;
                                            let cin_p = ((hi >> 23) & 0xF) as u8;
                                            if is_x { t.check_read_pred(&k.name, min_pc, cin_p, false); }
                                            let cin = if is_x { u64::from(t.pred(cin_p)) } else { 0 };
                                            let sum = (va as u64) + (sb_val as u64) + (sc_val as u64) + cin;
                                            t.set_reg(rd, sum as u32);
                                            if ov0 != 7 {
                                                t.p[ov0 as usize] = (sum >> 32) != 0;
                                                t.pred_ready[ov0 as usize] = t.cycle + 4; // Volta IADD3 carry -> IADD3.X = 4 cyc
                                            }
                                        }
                                        0x011 => { // LEA / LEA.HI.X
                                            let is_x = ((hi >> 10) & 1) != 0;
                                            let sh = ((hi >> 11) & 0x1F) as u32;
                                            let is_hi = ((hi >> 16) & 1) != 0;
                                            let ov = ((hi >> 17) & 7) as u8;
                                            if !is_hi {
                                                let sum = ((va as u64) << sh) + (sb_val as u64);
                                                t.set_reg(rd, sum as u32);
                                                if ov != 7 {
                                                    t.p[ov as usize] = (sum >> 32) != 0;
                                                    t.pred_ready[ov as usize] = t.cycle + 4;
                                                }
                                            } else {
                                                let cin_p = ((hi >> 23) & 0xF) as u8;
                                                if is_x { t.check_read_pred(&k.name, min_pc, cin_p, false); }
                                                let cin = if is_x { u64::from(t.pred(cin_p)) } else { 0 };
                                                let shifted_hi = (((sc_val as u64) << 32) | (va as u64)) << sh >> 32;
                                                let sum = (shifted_hi as u32 as u64) + (sb_val as u64) + cin;
                                                t.set_reg(rd, sum as u32);
                                            }
                                        }
                                        0x012 => { // LOP3.LUT
                                            let lut = ((hi >> 8) & 0xFF) as u8;
                                            let mut out = 0u32;
                                            for bit in 0..32u32 {
                                                let a = (va >> bit) & 1;
                                                let b = (sb_val >> bit) & 1;
                                                let c = (sc_val >> bit) & 1;
                                                let idx = (a << 2) | (b << 1) | c;
                                                if ((lut >> idx) & 1) != 0 {
                                                    out |= 1u32 << bit;
                                                }
                                            }
                                            t.set_reg(rd, out);
                                        }
                                        0x019 => { // SHF
                                            let dtype = ((hi >> 9) & 3) as u8; // 2=S32, 3=U32
                                            let right = ((hi >> 12) & 1) != 0;
                                            let dst_hi = ((hi >> 16) & 1) != 0;
                                            let sh = sb_val.min(32);
                                            let out = if !right {
                                                let comb = ((sc_val as u64) << 32) | (va as u64);
                                                let shifted = if sh == 32 { comb << 32 } else { comb << sh };
                                                if dst_hi { (shifted >> 32) as u32 } else { shifted as u32 }
                                            } else if dst_hi {
                                                if dtype == 2 {
                                                    if sh == 32 { (sc_val as i32 >> 31) as u32 } else { ((sc_val as i32) >> sh) as u32 }
                                                } else if sh == 32 {
                                                    0
                                                } else {
                                                    sc_val >> sh
                                                }
                                            } else {
                                                let comb = ((sc_val as u64) << 32) | (va as u64);
                                                (comb >> sh) as u32
                                            };
                                            t.set_reg(rd, out);
                                        }
                                        0x024 => { // IMAD
                                            let signed = ((hi >> 9) & 1) != 0;
                                            let res = if signed {
                                                (va as i32).wrapping_mul(sb_val as i32).wrapping_add(sc_val as i32) as u32
                                            } else {
                                                va.wrapping_mul(sb_val).wrapping_add(sc_val)
                                            };
                                            t.set_reg(rd, res);
                                        }
                                        0x025 => { // IMAD.WIDE (6-cycle writeback to 64-bit pair!)
                                            let signed = ((hi >> 9) & 1) != 0;
                                            let prod: u64 = if signed {
                                                ((va as i32 as i64).wrapping_mul(sb_val as i32 as i64) as u64).wrapping_add(sc64_val)
                                            } else {
                                                ((va as u64).wrapping_mul(sb_val as u64)).wrapping_add(sc64_val)
                                            };
                                            t.set_reg_lat(rd, prod as u32, 6, 7);
                                            t.set_reg_lat(rd + 1, (prod >> 32) as u32, 6, 7);
                                        }
                                        0x100 => { // FLO.U32 -> msb index (0..31), or -1 if 0 (XU var-latency!)
                                            let res = if sb_val == 0 { u32::MAX } else { 31 - sb_val.leading_zeros() };
                                            t.set_reg_lat(rd, res, 0, wr_sb);
                                        }
                                        _ => panic!("{}: unhandled ALU op9={op9:#x} lo={lo:#018x} hi={hi:#018x}", k.name),
                                    }
                                    t.pc += 1;
                                }
                            }
                            t.cycle += stall_cyc.max(1);
                        }
                        if bra_taken > 0 && bra_not_taken > 0 {
                            warp_diverged[w] = true;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_pr44_all_4_sass_kernels_bitexact_on_sm70_emu() {
        // Test exact 4 GPU + 4 CPU pipeline (including zeros, 16384/-16384 + 2^-134 rescue, spread>30 fallback,
        // extreme bins, ties-to-even, subnormals, and multi-token cpu_masks) on ACTUAL emitted 128-bit sm_70 SASS!
        const D: usize = 256; // 4 blocks/token (256 elems/tok * 4 toks = 1,024 elems)
        const M: usize = 4;
        const N: usize = M * D;
        const N_BLKS: usize = N / BFP64_BLOCK_LEN;

        let mut rng = XorShift64(0x44D0_511C_0001u64);
        let mut gpu_b16: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
        let mut cpu_b16: Vec<Vec<BinnedAcc16>> = (0..4).map(|_| vec![BinnedAcc16::ZERO; N]).collect();
        let cpu_masks: [u32; 4] = [0b1111, 0b1010, 0b0101, 0b0011];

        for tok in 0..M {
            for col in 0..D {
                let idx = tok * D + col;
                let blk = col / 64;
                let pat = col & 63;
                for r in 0..4 {
                    gpu_b16[r][idx] = if blk == 3 && tok == 0 {
                        // Block 3 tok 0: ALL ZERO on r=0, active on r=1, spread>30 on r=2 vs r=3, plus F1-G1 ties!
                        match r {
                            0 => BinnedAcc16::ZERO,
                            1 if pat == 5 => f32_to_binned16(-3.25),
                            2 if pat == 0 => f32_to_binned16(16384.0),
                            3 if pat == 0 => dyadic_to_binned16(1, -25),
                            2 if pat == 1 => dyadic_to_binned16(1, 0),            // exact BF16 tie: 1.0
                            3 if pat == 1 => dyadic_to_binned16(1, -8),           // + 2^-8 (midpoint!)
                            2 if pat == 2 => dyadic_to_binned16(1, 0),            // 1.0 + 2^-8 + 2^-60 (ties-up!)
                            3 if pat == 2 => dyadic_to_binned16((1i128 << 52) + 1, -60),
                            2 if pat == 3 => dyadic_to_binned16(1, -135),         // subnormal shift<=0 path!
                            3 if pat == 3 => dyadic_to_binned16(-1, -136),
                            _ => BinnedAcc16::ZERO,
                        }
                    } else if blk == 3 && tok == 1 {
                        // Block 3 tok 1: ALL 4 GPU RANKS ZERO (tests Stage-1 both-zero + Stage-2 zero skip!)
                        BinnedAcc16::ZERO
                    } else {
                        match pat {
                            0 => BinnedAcc16::ZERO,
                            1 if r == 0 => f32_to_binned16(1.0),
                            1 if r == 1 => f32_to_binned16(1.0 / 256.0),
                            2 if r < 2 => f32_to_binned16(if r == 0 { 16384.0 } else { -16384.0 }),
                            3 => dyadic_to_binned16(((rng.next() & 15) as i128) - 7, -36 - (r as i32) * 8),
                            4 if r == 0 => dyadic_to_binned16(1, -149), // exact f32 min subnormal!
                            _ => f32_to_binned16(rng.f32_gauss() * 1.5),
                        }
                    };
                    if ((cpu_masks[r] >> tok) & 1) != 0 {
                        cpu_b16[r][idx] = match pat {
                            2 if r == 0 => dyadic_to_binned16(1, -134),
                            _ => f32_to_binned16(rng.f32_gauss() * 0.9),
                        };
                    }
                }
            }
        }

        let mut mem = EmuMem::new();
        let mut gpu_raw_vas = [0u64; 4];
        let mut gpu_w_vas = [0u64; 4];
        let mut gpu_e_vas = [0u64; 4];
        let mut cpu_raw_vas = [0u64; 4];
        let mut cpu_w_vas = [0u64; 4];
        let mut cpu_e_vas = [0u64; 4];
        let mut mask_vas = [0u64; 4];

        for r in 0..4 {
            gpu_raw_vas[r] = mem.alloc(N * 16);
            let mut raw_b = Vec::with_capacity(N * 16);
            for b in &gpu_b16[r] {
                for w in b.w { raw_b.extend_from_slice(&w.to_le_bytes()); }
            }
            mem.write_bytes(gpu_raw_vas[r], &raw_b);
            gpu_w_vas[r] = mem.alloc(N * 4);
            gpu_e_vas[r] = mem.alloc(N_BLKS * 2);

            cpu_raw_vas[r] = mem.alloc(N * 16);
            let mut craw_b = Vec::with_capacity(N * 16);
            for b in &cpu_b16[r] {
                for w in b.w { craw_b.extend_from_slice(&w.to_le_bytes()); }
            }
            mem.write_bytes(cpu_raw_vas[r], &craw_b);

            let mut cw = vec![0u32; N];
            let mut ce = vec![0i16; N_BLKS];
            encode_binned16_slice_to_bfp64_soa(&cpu_b16[r], &mut cw, &mut ce);
            cpu_w_vas[r] = mem.alloc(N * 4);
            cpu_e_vas[r] = mem.alloc(N_BLKS * 2);
            let cw_b: Vec<u8> = cw.iter().flat_map(|w| w.to_le_bytes()).collect();
            let ce_b: Vec<u8> = ce.iter().flat_map(|e| e.to_le_bytes()).collect();
            mem.write_bytes(cpu_w_vas[r], &cw_b);
            mem.write_bytes(cpu_e_vas[r], &ce_b);

            mask_vas[r] = mem.alloc(64);
            mem.write_bytes(mask_vas[r], &cpu_masks[r].to_le_bytes());
        }

        let mut pre_w_vas = [0u64; 2];
        let mut pre_e_vas = [0u64; 2];
        let mut fb_vas = [0u64; 2];
        for nd in 0..2 {
            pre_w_vas[nd] = mem.alloc(N * 4);
            pre_e_vas[nd] = mem.alloc(N_BLKS * 2);
            fb_vas[nd] = mem.alloc(N);
        }
        let out_bf_va = mem.alloc(N * 2);
        let out_f32_va = mem.alloc(N * 4);

        let mut bfp_desc = [0u8; 128];
        let w_streams = [pre_w_vas[0], pre_w_vas[1], cpu_w_vas[0], cpu_w_vas[1], cpu_w_vas[2], cpu_w_vas[3]];
        let e_streams = [pre_e_vas[0], pre_e_vas[1], cpu_e_vas[0], cpu_e_vas[1], cpu_e_vas[2], cpu_e_vas[3]];
        for k in 0..6 {
            bfp_desc[k * 8..(k + 1) * 8].copy_from_slice(&w_streams[k].to_le_bytes());
            bfp_desc[48 + k * 8..48 + (k + 1) * 8].copy_from_slice(&e_streams[k].to_le_bytes());
        }
        for r in 0..4 {
            bfp_desc[96 + r * 8..96 + (r + 1) * 8].copy_from_slice(&mask_vas[r].to_le_bytes());
        }
        let bfp_desc_va = mem.alloc(256);
        mem.write_bytes(bfp_desc_va, &bfp_desc);

        let mut raw_desc = [0u8; 96];
        for r in 0..4 {
            raw_desc[r * 8..(r + 1) * 8].copy_from_slice(&gpu_raw_vas[r].to_le_bytes());
            raw_desc[32 + r * 8..32 + (r + 1) * 8].copy_from_slice(&cpu_raw_vas[r].to_le_bytes());
            raw_desc[64 + r * 8..64 + (r + 1) * 8].copy_from_slice(&mask_vas[r].to_le_bytes());
        }
        let raw_desc_va = mem.alloc(256);
        mem.write_bytes(raw_desc_va, &raw_desc);

        let k_enc = emit_bfp64_encode_from_binned16_sm70();
        let k_s1 = emit_gpu_ar_bfp64_early_stage1_sm70();
        let k_f_bf = emit_gpu_ar_bfp64_finalize_sm70(true);
        let k_f_f32 = emit_gpu_ar_bfp64_finalize_sm70(false);
        let grid = ((D / 64) as u32, M as u32);

        // Stage 0: Encode all 4 GPU ranks & assert 0 diffs vs CPU!
        let mut cpu_gw = vec![vec![0u32; N]; 4];
        let mut cpu_ge = vec![vec![0i16; N_BLKS]; 4];
        for r in 0..4 {
            let mut pe = Vec::with_capacity(28);
            pe.extend_from_slice(&gpu_raw_vas[r].to_le_bytes());
            pe.extend_from_slice(&gpu_w_vas[r].to_le_bytes());
            pe.extend_from_slice(&gpu_e_vas[r].to_le_bytes());
            pe.extend_from_slice(&(D as u32).to_le_bytes());
            emu_launch(&k_enc, grid, &pe, &mut mem);
            encode_binned16_slice_to_bfp64_soa(&gpu_b16[r], &mut cpu_gw[r], &mut cpu_ge[r]);
            for b in 0..N_BLKS {
                let ge = mem.read_u16(gpu_e_vas[r] + (b as u64) * 2) as i16;
                assert_eq!(ge, cpu_ge[r][b], "Stage-0 exp mismatch rank={r} blk={b}");
            }
            for i in 0..N {
                let gw = mem.read_u32(gpu_w_vas[r] + (i as u64) * 4);
                assert_eq!(gw, cpu_gw[r][i], "Stage-0 word mismatch rank={r} idx={i}");
            }
        }

        // Stage 1: Early Reduction on both sockets & assert 0 diffs vs CPU!
        for nd in 0..2 {
            let (r0, r1) = (nd * 2, nd * 2 + 1);
            let mut ps1 = Vec::with_capacity(60);
            ps1.extend_from_slice(&gpu_w_vas[r0].to_le_bytes());
            ps1.extend_from_slice(&gpu_e_vas[r0].to_le_bytes());
            ps1.extend_from_slice(&gpu_w_vas[r1].to_le_bytes());
            ps1.extend_from_slice(&gpu_e_vas[r1].to_le_bytes());
            ps1.extend_from_slice(&pre_w_vas[nd].to_le_bytes());
            ps1.extend_from_slice(&pre_e_vas[nd].to_le_bytes());
            ps1.extend_from_slice(&fb_vas[nd].to_le_bytes());
            ps1.extend_from_slice(&(D as u32).to_le_bytes());
            emu_launch(&k_s1, grid, &ps1, &mut mem);

            let mut c_pw = vec![0u32; N];
            let mut c_pe = vec![0i16; N_BLKS];
            let mut c_fb = vec![0u8; N];
            bfp64_early_reduce_pair_soa(&cpu_gw[r0], &cpu_ge[r0], &cpu_gw[r1], &cpu_ge[r1], &mut c_pw, &mut c_pe, &mut c_fb);
            for b in 0..N_BLKS {
                let ge = mem.read_u16(pre_e_vas[nd] + (b as u64) * 2) as i16;
                assert_eq!(ge, c_pe[b], "Stage-1 exp mismatch nd={nd} blk={b}");
            }
            for i in 0..N {
                let gw = mem.read_u32(pre_w_vas[nd] + (i as u64) * 4);
                let gfb = mem.read_u8(fb_vas[nd] + (i as u64));
                assert_eq!((gw, gfb), (c_pw[i], c_fb[i]), "Stage-1 lane mismatch nd={nd} idx={i}");
            }
        }

        // Stage 2: Finalize BF16 & F32 -> assert 0 ULP across ALL 1,024 elements!
        let mut ps2_bf = Vec::with_capacity(44);
        ps2_bf.extend_from_slice(&bfp_desc_va.to_le_bytes());
        ps2_bf.extend_from_slice(&fb_vas[0].to_le_bytes());
        ps2_bf.extend_from_slice(&fb_vas[1].to_le_bytes());
        ps2_bf.extend_from_slice(&out_bf_va.to_le_bytes());
        ps2_bf.extend_from_slice(&raw_desc_va.to_le_bytes());
        ps2_bf.extend_from_slice(&(D as u32).to_le_bytes());
        emu_launch(&k_f_bf, grid, &ps2_bf, &mut mem);

        let mut ps2_f32 = Vec::with_capacity(44);
        ps2_f32.extend_from_slice(&bfp_desc_va.to_le_bytes());
        ps2_f32.extend_from_slice(&fb_vas[0].to_le_bytes());
        ps2_f32.extend_from_slice(&fb_vas[1].to_le_bytes());
        ps2_f32.extend_from_slice(&out_f32_va.to_le_bytes());
        ps2_f32.extend_from_slice(&raw_desc_va.to_le_bytes());
        ps2_f32.extend_from_slice(&(D as u32).to_le_bytes());
        emu_launch(&k_f_f32, grid, &ps2_f32, &mut mem);

        for tok in 0..M {
            for col in 0..D {
                let i = tok * D + col;
                let mut parts = Vec::with_capacity(8);
                for r in 0..4 { parts.push(gpu_b16[r][i]); }
                for r in 0..4 {
                    if ((cpu_masks[r] >> tok) & 1) != 0 { parts.push(cpu_b16[r][i]); }
                }
                let ref_f = exact_sum_binned16_fast_to_f32_rne(&parts);
                let ref_bf = f32_to_bf16_rne(ref_f);
                let got_bf = mem.read_u16(out_bf_va + (i as u64) * 2);
                let got_f = mem.read_u32(out_f32_va + (i as u64) * 4);
                assert_eq!(got_bf, ref_bf, "Stage-2 BF16 mismatch tok={tok} col={col}");
                assert_eq!(got_f, ref_f.to_bits(), "Stage-2 F32 mismatch tok={tok} col={col}");
            }
        }
    }
}
