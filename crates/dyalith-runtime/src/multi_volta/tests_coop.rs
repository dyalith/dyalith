use super::*;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[test]
fn test_pr30_paced_dma_chunks_exact_coverage_and_256kib_bound() {
    let lay = Expert2BitLayout::new(5120, 576, 0);
    let segs = [
        (0x1000_0000u64, 0x2000_0000u64, lay.w1_bytes),
        (0x1100_0000u64, 0x2100_0000u64, lay.s1_bytes),
        (0x1200_0000u64, 0x2200_0000u64, lay.w1_bytes),
        (0x1300_0000u64, 0x2300_0000u64, lay.s1_bytes),
        (0x1400_0000u64, 0x2400_0000u64, lay.w2_bytes),
        (0x1500_0000u64, 0x2500_0000u64, lay.s2_bytes),
        (0x1600_0000u64, 0x2600_0000u64, lay.ro_slot_bytes),
        (0x1700_0000u64, 0x2700_0000u64, 64usize),
    ];
    let total_expected: usize = segs.iter().map(|s| s.2).sum();
    let chunk_b = DEFAULT_PROMO_CHUNK_KIB * 1024;
    let chunks = plan_paced_dma_chunks(&segs, chunk_b);
    assert!(chunks.len() >= 16 && chunks.len() <= 24, "unexpected chunk count {}", chunks.len());
    let mut reconstructed: Vec<(u64, u64, usize)> = Vec::new();
    let mut total_got = 0usize;
    for ch in &chunks {
        let cb: usize = ch.iter().map(|s| s.2).sum();
        assert!(cb > 0 && cb <= chunk_b, "chunk bytes {cb} out of (0, {chunk_b}]");
        total_got += cb;
        for &(d, s, l) in ch {
            if let Some(last) = reconstructed.last_mut() {
                if last.0 + last.2 as u64 == d && last.1 + last.2 as u64 == s {
                    last.2 += l;
                    continue;
                }
            }
            reconstructed.push((d, s, l));
        }
    }
    assert_eq!(total_got, total_expected);
    assert_eq!(reconstructed.as_slice(), &segs[..]);

    // `max_chunk_bytes == 0` -> exact legacy 1-shot single batch
    let oneshot = plan_paced_dma_chunks(&segs, 0);
    assert_eq!(oneshot.len(), 1);
    assert_eq!(oneshot[0].as_slice(), &segs[..]);
}

#[test]
fn test_pr30_cold_coop_share_h_ordering_and_feedback_controller() {
    assert_eq!(cold_coop_kind_of(1, 1), 0);
    assert_eq!(cold_coop_kind_of(4, 4), 3);
    assert_eq!(cold_coop_kind_of(6, 6), 4);
    assert_eq!(cold_coop_kind_of(7, 7), 5);
    assert_eq!(cold_coop_kind_of(3, 5), 8); // multi-row shifts by +6!
    assert_eq!(cold_coop_blocks_of_all(5, 3), 4); // (15 + 1) / 4 = 4
    assert_eq!(cold_coop_blocks_of(22, 0), 18);
    assert_eq!(cold_coop_blocks_of(22, 1), 4);
    assert_eq!(cold_coop_blocks_of(22, 2), 0);

    let model = ColdCoopZ8CostModel::z8_volta_xeon();
    let (b_1row, cpu1, coop1) = model.optimal_split(3, 1);
    let (b_4row, cpu4, coop4) = model.optimal_split(3, 4);
    assert!(b_4row > b_1row, "multi-row must offload more GPU blocks than 1-row: {b_4row} vs {b_1row}");
    assert!(coop4 < cpu4 && coop1 <= cpu1);

    let mut ctrl = ColdCoopController::new(true);
    // Most-rows-first: eid 42 (4 rows) MUST get GPU blocks before eid 7 (1 row)!
    let plan = ctrl.plan_layer(&[(7, 1), (42, 4), (19, 2)], 576);
    assert_eq!(plan.kind, cold_coop_kind_of(3, 7));
    assert_eq!(plan.splits[0].0, 42);
    assert_eq!(plan.splits[1].0, 19);
    assert_eq!(plan.splits[2].0, 7);
    assert!(plan.splits[0].1 >= plan.splits[1].1 && plan.splits[1].1 >= plan.splits[2].1);

    let q0 = ctrl.table.quarters[plan.kind];
    ctrl.observe_wait(plan.kind, 120.0, 260.0); // CPU waited -> increase GPU share
    assert_eq!(ctrl.table.quarters[plan.kind], q0 + 1);
    ctrl.observe_wait(plan.kind, 260.0, 120.0); // GPU waited -> decrease GPU share
    assert_eq!(ctrl.table.quarters[plan.kind], q0);
}

#[test]
fn test_pr34_cold_coop_auto_gate() {
    assert_eq!(ColdCoopMode::parse_spec(None, None, None), ColdCoopMode::Off);
    assert_eq!(ColdCoopMode::parse_spec(Some("0"), None, None), ColdCoopMode::Off);
    assert_eq!(ColdCoopMode::parse_spec(Some("1"), None, None), ColdCoopMode::Always);
    let auto = ColdCoopMode::parse_spec(Some("auto"), None, None);
    assert_eq!(
        auto,
        ColdCoopMode::Auto {
            min_cold_experts: 16,
            min_batch_m: 6,
        }
    );

    let mut ctrl = ColdCoopController::new_with_mode(auto);
    // Single-request typical cold pressure (5 cold experts, M=6) -> MUST stay gated OFF!
    let low_cold: Vec<(u16, usize)> = (0..5u16).map(|e| (e, 1)).collect();
    let p_low = ctrl.plan_layer_for_batch(&low_cold, 576, 6);
    assert_eq!(p_low.total_gpu_blocks, 0);
    assert_eq!(ctrl.layers_gated_off, 1);
    assert_eq!(ctrl.layers_planned, 0);

    // High cold count at M=4 -> MUST stay gated OFF (below min_batch_m=6)!
    let high_cold: Vec<(u16, usize)> = (0..20u16).map(|e| (e, 2)).collect();
    let p_small_m = ctrl.plan_layer_for_batch(&high_cold, 576, 4);
    assert_eq!(p_small_m.total_gpu_blocks, 0);
    assert_eq!(ctrl.layers_gated_off, 2);

    // Continuous batching B=2..4 burst (20 cold experts, M=12 >= 6) -> MUST fire!
    let p_burst = ctrl.plan_layer_for_batch(&high_cold, 576, 12);
    assert!(p_burst.total_gpu_blocks > 0);
    assert_eq!(ctrl.layers_planned, 1);
}

#[test]
fn test_pr35_obs23_raw_mxfp4_expand_and_numa_2dst_allreduce() {
    use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
    use dyalith_exact_moe::exact_moe::pack_mxfp4_matrix_2bit;

    // 1. `expand_2bit_mat_to_raw_mxfp4` exact roundtrip WITH deliberate rare blocks (0-byte diff!)
    let (n_rows, k_cols) = (576usize, 5120usize);
    let mut w_raw = vec![0u8; n_rows * (k_cols / 2)];
    let mut s_raw = vec![120u8; n_rows * (k_cols / 32)];
    let mut st = 0x3501_ABCD_EF01_2345u64;
    for b in &mut w_raw {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (st >> 56) as u8;
    }
    for (i, sb) in s_raw.iter_mut().enumerate() {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *sb = match (st >> 50) % 257 {
            0 => 112,
            1 => 127,
            _ => [119u8, 120, 121][i % 3],
        };
    }
    let packed = pack_mxfp4_matrix_2bit(n_rows, k_cols, &w_raw, &s_raw);
    assert!(!packed.rare_blocks.is_empty(), "must exercise rare blocks");
    let mut w_out = vec![0xAAu8; w_raw.len()];
    let mut s_out = vec![0x55u8; s_raw.len()];
    expand_2bit_mat_to_raw_mxfp4(&mut w_out, &mut s_out, &packed.as_ref());
    assert_eq!(w_out, w_raw, "raw-MXFP4 weights must be 0-byte identical!");
    assert_eq!(s_out, s_raw, "raw-MXFP4 e8m0 scales must be 0-byte identical (including rare blocks)!");

    let lay = Expert2BitLayout::new(5120, 576, 0);
    assert_eq!(lay.raw_s1_u8_bytes(), lay.w1_bytes / 16);
    assert_eq!(lay.raw_s2_u8_bytes(), lay.w2_bytes / 16);

    // 2. 4-rank NUMA-local 2-dest `F32` & `BF16` AllReduce (`len >= 1_024`, `M=1..12`, 0 ULP exact!)
    let hub = Arc::new(AllReduceHub::new(4));
    let pool = SharedCpuMoePool::new(4);
    let max_len = 6 * 5120;
    let mut outs_f32: Vec<Vec<f32>> = (0..4)
        .map(|r| {
            (0..max_len)
                .map(|i| (((i * 13 + r * 37) % 199) as f32 - 99.0) * 0.03125)
                .collect()
        })
        .collect();
    let mut ins_f32: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; max_len]).collect();
    let f32_out_ptrs: Vec<usize> = outs_f32.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let f32_in_ptrs: Vec<usize> = ins_f32.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();

    std::thread::scope(|s| {
        for r in 0..4usize {
            let h = Arc::clone(&hub);
            let op = f32_out_ptrs[r];
            let ip = f32_in_ptrs[r];
            s.spawn(move || {
                h.register_rank(r, op as *mut f32, ip as *mut f32);
                h.all_reduce_sum_f32(r, 5120);
                h.all_reduce_sum_f32(r, 6 * 5120);
            });
        }
    });
    for i in 0..(6 * 5120) {
        let ref_v = (outs_f32[0][i] + outs_f32[1][i]) + (outs_f32[2][i] + outs_f32[3][i]);
        for r in 0..4 {
            assert_eq!(
                ins_f32[r][i].to_bits(),
                ref_v.to_bits(),
                "NUMA 2-dest F32 AllReduce mismatch rank={r} i={i}"
            );
        }
    }

    // Now verify `BF16` + `cpu_delta` 2-dest NUMA AllReduce (`len = 2 * 5120 = 10,240`)!
    let bf_len = 2 * 5120;
    let f32_to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        let lsb = (b >> 16) & 1;
        ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    };
    let mut outs_bf: Vec<Vec<u16>> = (0..4)
        .map(|r| {
            (0..bf_len)
                .map(|i| f32_to_bf16((((i * 11 + r * 29) % 131) as f32 - 65.0) * 0.0625))
                .collect()
        })
        .collect();
    let mut ins_bf: Vec<Vec<u16>> = (0..4).map(|_| vec![0u16; bf_len]).collect();
    let cpu_d0: Vec<f32> = (0..bf_len).map(|i| ((i % 23) as f32 - 11.0) * 0.125).collect();
    let bf_out_ptrs: Vec<usize> = outs_bf.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let bf_in_ptrs: Vec<usize> = ins_bf.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let cd0_ptr = cpu_d0.as_ptr() as usize;

    std::thread::scope(|s| {
        for r in 0..4usize {
            let h = Arc::clone(&hub);
            let p = Arc::clone(&pool);
            let op = bf_out_ptrs[r];
            let ip = bf_in_ptrs[r];
            s.spawn(move || {
                h.register_rank(r, op as *mut f32, ip as *mut f32);
                let cd = if r == 0 { Some(cd0_ptr as *const f32) } else { None };
                h.all_reduce_sum_bf16_with_delta(r, bf_len, &p, cd);
            });
        }
    });
    for i in 0..bf_len {
        let s0 = f32::from_bits((outs_bf[0][i] as u32) << 16) + f32::from_bits((outs_bf[1][i] as u32) << 16);
        let s1 = f32::from_bits((outs_bf[2][i] as u32) << 16) + f32::from_bits((outs_bf[3][i] as u32) << 16);
        let ref_bf = f32_to_bf16((s0 + s1) + cpu_d0[i]);
        for r in 0..4 {
            assert_eq!(ins_bf[r][i], ref_bf, "NUMA 2-dest BF16+delta mismatch rank={r} i={i}");
        }
    }
}

#[test]
fn test_pr36_gpu_ar_transport_and_circular_sem_wrap() {
    assert_eq!(resolve_gpu_ar_transport("0", true, true), GpuArTransport::Off);
    assert_eq!(resolve_gpu_ar_transport("off", true, true), GpuArTransport::Off);
    assert_eq!(resolve_gpu_ar_transport("1", false, false), GpuArTransport::Off);
    assert_eq!(resolve_gpu_ar_transport("1", true, false), GpuArTransport::ZeroCopySysmem);
    assert_eq!(resolve_gpu_ar_transport("1", true, true), GpuArTransport::NodeP2pPlusSysmem);
    assert_eq!(resolve_gpu_ar_transport("sysmem", true, true), GpuArTransport::ZeroCopySysmem);
    assert_eq!(resolve_gpu_ar_transport("p2p", true, false), GpuArTransport::ZeroCopySysmem);
    assert_eq!(resolve_gpu_ar_transport("p2p", true, true), GpuArTransport::NodeP2pPlusSysmem);

    // Circular 32-bit hardware semaphore wrap-around across u32::MAX -> 0 -> 1!
    let mut seq = u32::MAX - 2;
    let mut prev = seq;
    for _ in 0..8 {
        seq = seq.wrapping_add(1);
        assert!(!sem_geq_circ(prev, seq), "prev={prev:#x} must be < next={seq:#x}");
        assert!(sem_geq_circ(seq, seq), "seq={seq:#x} must be >= itself");
        assert!(sem_geq_circ(seq.wrapping_add(1), seq), "seq+1 must be >= seq");
        prev = seq;
    }
}

#[test]
fn test_pr39_all_gather_f32_rank_agreement_guard() {
    // 1. Matching chunk_len across 4 threads succeeds cleanly with exact output.
    let hub = AllReduceHub::new(4);
    let mut outs: Vec<Vec<f32>> = (0..4)
        .map(|r| (0..64).map(|i| (r * 1000 + i) as f32).collect())
        .collect();
    let mut ins: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; 256]).collect();
    let op: Vec<usize> = outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let ip: Vec<usize> = ins.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    std::thread::scope(|s| {
        for r in 0..4usize {
            let h = Arc::clone(&hub);
            let o = op[r];
            let i = ip[r];
            s.spawn(move || {
                h.register_rank(r, o as *mut f32, i as *mut f32);
                h.all_gather_f32(r, 64);
            });
        }
    });
    for r in 0..4 {
        for p in 0..4 {
            for k in 0..64 {
                assert_eq!(ins[r][p * 64 + k], (p * 1000 + k) as f32);
            }
        }
    }

    // 2. Divergent chunk_len (reproducing OBS-24 `483` vs `484`) MUST trip the collective guard!
    let hub2 = AllReduceHub::new(4);
    let mut outs2: Vec<Vec<f32>> = (0..4).map(|_| vec![1.0f32; 64]).collect();
    let mut ins2: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; 256]).collect();
    let op2: Vec<usize> = outs2.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let ip2: Vec<usize> = ins2.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let panicked = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for r in 0..4usize {
            let h = Arc::clone(&hub2);
            let o = op2[r];
            let i = ip2[r];
            let cnt = &panicked;
            s.spawn(move || {
                h.register_rank(r, o as *mut f32, i as *mut f32);
                let len = if r < 2 { 48 } else { 49 };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    h.all_gather_f32(r, len);
                }))
                .is_err()
                {
                    cnt.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    assert_eq!(panicked.load(Ordering::Relaxed), 4, "all 4 ranks must fail loud on divergent chunk_len");
}
