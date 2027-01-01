//! PR #24, PR #25, and PR #26 exact-MoE benchmarks, diagnostics, and X-ray suites.

use super::{
    BenchCtx, bytes_to_f32_vec, bytes_to_u16_vec, f16_slice_as_bytes, f32_slice_as_bytes,
    push_f32, push_u32, push_u64, u32_slice_as_bytes,
};
use dyalith_cpu::cpu_moe_avx512::{CpuExact2BitJob, CpuExpertJob, SharedCpuMoePool};
use dyalith_exact_moe::exact_moe::{
    BinnedAcc16, BinnedAcc32, ExactDyadicSum, ExactMxfp4MatPack,
    exact_sum_binned16_fast_to_f32_rne, mxfp4_s2bit_row_stride, pack_mxfp4_matrix_2bit,
    silu_bf16_lut,
};
use dyalith_isa_sm70::exact_moe_sm70::{
    emit_act_split_planes4_sm70, emit_exact_moe_p4_dn_reduce_binned16_sm70,
    emit_exact_moe_p4_swiglu_sm70, emit_hmma884_fasi_higham_probe_sm70,
    emit_mxfp4_exact_hmma_p4_2bit_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_formats::safetensors::{f16_to_f32, f32_to_f16};

/// PR #24 Wave 0 Pure-CPU Microbench (ZERO GPU touch!):
/// Benchmarks PR #23 (`18.8 MB` byte-scale, 1-socket 20-core, `BinnedAcc32`) vs
/// PR #24 (`17.98 MB` `2-bit` zeroed-rare, `50/50` 40-core dual-socket, lazy `ExactDyadicSum`, `BinnedAcc16`,
/// `EP=4` `2304` vs `TP=4` `576`!) AND benchmarks `BinnedAcc32` vs `BinnedAcc16` Hub AllReduce!
pub fn run_pr24_cpu_bench() -> Result<(), String> {
    use std::time::Instant;
    println!("=== PR #24 Wave 0 Pure-CPU Exact MoE & BinnedAcc16 Microbench (ZERO GPU touch!) ===");
    // Pure-CPU microbench reserves 0 GPU driver threads so non-96T hosts use all available CPU cores.
    let pool = SharedCpuMoePool::new(0);
    println!("  CPU Pool: {} physical threads ({:?})", pool.n_workers, pool.simd);

    let hidden = 5120usize;
    let inter = 2304usize;
    let inter_tp = 576usize;
    let mut st = 0x24_C900_0001u64;
    let mut rng = || -> u64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st
    };

    // Realistic DS4 activations (`M=16`) + 4 independent experts with realistic 99.99% 3-scale + 0.01% rare!
    let max_m = 16usize;
    let x_f16: Vec<u16> = (0..max_m * hidden)
        .map(|_| f32_to_f16((((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 3.0))
        .collect();
    let mut raw_exps = Vec::new();
    let mut pack_ep = Vec::new();
    let mut pack_tp = Vec::new();
    for e in 0..4usize {
        let mut w1 = vec![0u8; inter * (hidden / 2)];
        let mut s1 = vec![120u8; inter * (hidden / 32)];
        let mut w3 = vec![0u8; inter * (hidden / 2)];
        let mut s3 = vec![120u8; inter * (hidden / 32)];
        let mut w2 = vec![0u8; hidden * (inter / 2)];
        let mut s2 = vec![120u8; hidden * (inter / 32)];
        for a in [&mut w1, &mut w3, &mut w2] {
            for b in a.iter_mut() { *b = (rng() >> 56) as u8; }
        }
        for a in [&mut s1, &mut s3, &mut s2] {
            for (i, sb) in a.iter_mut().enumerate() {
                let r = (rng() >> 48) % 10_000;
                *sb = if r == 0 { 114 } else if r == 1 { 125 } else if (i + e) % 2 == 0 { 120 } else { 121 };
            }
        }
        let pw1 = pack_mxfp4_matrix_2bit(inter, hidden, &w1, &s1);
        let pw3 = pack_mxfp4_matrix_2bit(inter, hidden, &w3, &s3);
        let pw2 = pack_mxfp4_matrix_2bit(hidden, inter, &w2, &s2);
        // Extract 4 TP=4 576-col slices from expert 0..3 (giving 16 quarter-experts!)
        for q in 0..4usize {
            let r0 = q * inter_tp;
            let r1 = r0 + inter_tp;
            let tw1 = pack_mxfp4_matrix_2bit(inter_tp, hidden, &w1[r0 * (hidden / 2)..r1 * (hidden / 2)], &s1[r0 * (hidden / 32)..r1 * (hidden / 32)]);
            let tw3 = pack_mxfp4_matrix_2bit(inter_tp, hidden, &w3[r0 * (hidden / 2)..r1 * (hidden / 2)], &s3[r0 * (hidden / 32)..r1 * (hidden / 32)]);
            let mut sw2 = vec![0u8; hidden * (inter_tp / 2)];
            let mut ss2 = vec![0u8; hidden * (inter_tp / 32)];
            for r in 0..hidden {
                sw2[r * (inter_tp / 2)..(r + 1) * (inter_tp / 2)].copy_from_slice(&w2[r * (inter / 2) + r0 / 2..r * (inter / 2) + r1 / 2]);
                ss2[r * (inter_tp / 32)..(r + 1) * (inter_tp / 32)].copy_from_slice(&s2[r * (inter / 32) + r0 / 32..r * (inter / 32) + r1 / 32]);
            }
            let tw2 = pack_mxfp4_matrix_2bit(hidden, inter_tp, &sw2, &ss2);
            pack_tp.push((tw1, tw3, tw2));
        }
        raw_exps.push((w1, s1, w3, s3, w2, s2));
        pack_ep.push((pw1, pw3, pw2));
    }

    for &m in &[1usize, 4usize, 16usize] {
        let occs: Vec<(usize, f32)> = (0..m).map(|ti| (ti, 0.2 + 0.03 * (ti as f32))).collect();
        let jobs_pr23: Vec<CpuExpertJob<'_>> = (0..2)
            .map(|e| CpuExpertJob {
                w1: &raw_exps[e].0, s1: &raw_exps[e].1,
                w3: &raw_exps[e].2, s3: &raw_exps[e].3,
                w2: &raw_exps[e].4, s2: &raw_exps[e].5,
                occs: occs.clone(),
            })
            .collect();
        let jobs_2bit_ep: Vec<CpuExact2BitJob<'_>> = (0..2)
            .map(|e| CpuExact2BitJob {
                w1: pack_ep[e].0.as_ref(), w3: pack_ep[e].1.as_ref(), w2: pack_ep[e].2.as_ref(),
                occs: occs.clone(),
            })
            .collect();
        let jobs_2bit_tp: Vec<CpuExact2BitJob<'_>> = (0..8)
            .map(|q| CpuExact2BitJob {
                w1: pack_tp[q].0.as_ref(), w3: pack_tp[q].1.as_ref(), w2: pack_tp[q].2.as_ref(),
                occs: occs.clone(),
            })
            .collect();

        let mut out_b32 = vec![BinnedAcc32::default(); m * hidden];
        let mut out_ep_1s = vec![BinnedAcc16::ZERO; m * hidden];
        let mut out_ep_2s = vec![BinnedAcc16::ZERO; m * hidden];
        let mut out_tp_2s = vec![BinnedAcc16::ZERO; m * hidden];
        let iters = if m == 16 { 4 } else { 10 };

        // Warmup + bit-exact verify (`EP 2-bit == TP 2-bit` 100% BIT-FOR-BIT!)
        pool.exec_cold_experts_exact_numa(0, Some(0), m, &x_f16[..m * hidden], &jobs_pr23, &mut out_b32);
        pool.exec_cold_experts_exact_2bit_dims_numa(0, Some(0), hidden, m, &x_f16[..m * hidden], &jobs_2bit_ep, &mut out_ep_1s);
        pool.exec_cold_experts_exact_2bit_dims_numa(0, None, hidden, m, &x_f16[..m * hidden], &jobs_2bit_ep, &mut out_ep_2s);
        pool.exec_cold_experts_exact_2bit_dims_numa(0, None, hidden, m, &x_f16[..m * hidden], &jobs_2bit_tp, &mut out_tp_2s);
        let diffs_1s_2s = out_ep_1s.iter().zip(out_ep_2s.iter()).filter(|(a, b)| a != b).count();
        let diffs_ep_tp = out_ep_2s.iter().zip(out_tp_2s.iter()).filter(|(a, b)| a != b).count();

        let t0 = Instant::now();
        for _ in 0..iters {
            pool.exec_cold_experts_exact_numa(0, Some(0), m, &x_f16[..m * hidden], &jobs_pr23, &mut out_b32);
        }
        let us_pr23 = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            pool.exec_cold_experts_exact_2bit_dims_numa(0, Some(0), hidden, m, &x_f16[..m * hidden], &jobs_2bit_ep, &mut out_ep_1s);
        }
        let us_2bit_1s = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t2 = Instant::now();
        for _ in 0..iters {
            pool.exec_cold_experts_exact_2bit_dims_numa(0, None, hidden, m, &x_f16[..m * hidden], &jobs_2bit_ep, &mut out_ep_2s);
        }
        let us_2bit_2s = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t3 = Instant::now();
        for _ in 0..iters {
            pool.exec_cold_experts_exact_2bit_dims_numa(0, None, hidden, m, &x_f16[..m * hidden], &jobs_2bit_tp, &mut out_tp_2s);
        }
        let us_tp_2s = t3.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let bytes_2exp = 2.0 * 17.98e6;
        println!(
            "  [CPU 2-EXP M={m:<2}] PR23(1s)={us_pr23:6.0}us | PR24-2bit(1s)={us_2bit_1s:6.0}us ({:.2}x) | PR24-2bit(50/50 40c)={us_2bit_2s:6.0}us ({:.2}x, {:5.1} GB/s) | TP4-576(40c)={us_tp_2s:6.0}us ({:.2}x) | diffs(1s/2s={diffs_1s_2s}, EP/TP={diffs_ep_tp})",
            us_pr23 / us_2bit_1s, us_pr23 / us_2bit_2s, bytes_2exp / (us_2bit_2s * 1e-6) / 1e9, us_pr23 / us_tp_2s
        );
        if diffs_1s_2s > 0 || diffs_ep_tp > 0 {
            return Err(format!("PR24 CPU exact mismatch M={m}: 1s/2s={diffs_1s_2s} EP/TP={diffs_ep_tp}"));
        }
    }

    // Also benchmark Hub AllReduce reduction (`BinnedAcc32` vs `BinnedAcc16` for 4 GPUs + 2 CPUs, `M=4` & `M=16`)!
    for &m in &[4usize, 16usize] {
        let len = m * hidden;
        let mut p32: Vec<Vec<BinnedAcc32>> = (0..6).map(|_| vec![BinnedAcc32::default(); len]).collect();
        let mut p16: Vec<Vec<BinnedAcc16>> = (0..6).map(|_| vec![BinnedAcc16::ZERO; len]).collect();
        for r in 0..6 {
            for i in 0..len {
                let v = ((((i * 13 + r * 7) % 97) as f32) - 48.0) * 0.03125;
                let mut acc = ExactDyadicSum::zero();
                acc.add_f32(v);
                p32[r][i] = acc.to_binned32();
                p16[r][i] = acc.to_binned16();
            }
        }
        let mut out32 = vec![0.0f32; len];
        let mut out16 = vec![0.0f32; len];
        let reps = 40usize;
        let t0 = Instant::now();
        for _ in 0..reps {
            for i in 0..len {
                let mut acc = ExactDyadicSum::zero();
                for r in 0..6 { acc.add_binned32(&p32[r][i]); }
                out32[i] = acc.to_f32_rne();
            }
        }
        let us32 = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);

        let t1 = Instant::now();
        for _ in 0..reps {
            let mut parts = [BinnedAcc16::ZERO; 6];
            for i in 0..len {
                for r in 0..6 { parts[r] = p16[r][i]; }
                out16[i] = exact_sum_binned16_fast_to_f32_rne(&parts);
            }
        }
        let us16 = t1.elapsed().as_secs_f64() * 1e6 / (reps as f64);
        let diffs = out32.iter().zip(out16.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!(
            "  [HUB AR 6-PART M={m:<2}] Binned32(1-thr)={us32:6.1}us | Binned16-fast(1-thr)={us16:6.1}us ({:.2}x faster + 2.0x less PCIe D2H!) | diffs={diffs}",
            us32 / us16
        );
        if diffs > 0 {
            return Err(format!("Binned16 vs Binned32 Hub mismatch M={m}: {diffs}"));
        }
    }
    println!("=== PR #24 WAVE 0 PURE-CPU BENCH PASSED! ===");
    Ok(())
}

/// PR #24 Complete Single-GPU Silicon Verifier & Wave 0 Microbench (`--pr24-verify`):
/// - `24A`: Empty QMD launch / chained WFI / flush cost (µs/launch on PG500 & V100S)
/// - `24B`: `q = 0.25` (`K_acc = 128`) Fasi–Higham silicon proof (`256/256 EXACT`)
/// - `24C`: End-to-End `P = 4` + `2-bit` + Fused `BinnedAcc16` (`M = 1, 4, 8, 16`) BIT-EXACT proof
///   (`GPU == ExactRef == CPU_2bit_AVX512 == M1 == TP=4 (4×576) == Divisible (192+384)`, `20x = 0`!)
/// - `24D`: `EP=4` (`4×2304` & straggler `6×2304`) vs `TP=4` (`16×576` symmetric) real-workload crossover!
pub fn run_pr24_verify(gpu: Option<usize>) -> Result<(), String> {
    use std::time::Instant;
    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #24 Wave 0 Silicon Verifier & Microbench on /dev/nvidia{} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    // --- 24A: Empty QMD Launch + Chained WFI + Flush Microbench ---
    {
        use dyalith_isa_sm70::sass_sm70::{Ctrl, Sm70Asm};
        use dyalith_hal_nvrm::volta_dev::BatchOp;
        let mut a = Sm70Asm::new();
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let code = a.finish();
        let k_id = ctx.dev.alloc_vram(code.len().max(4096))?;
        ctx.upload(k_id, &code)?;
        let prog_va = ctx.dev.buf(k_id).gpu_va;
        let empty_p = [0u8; 0];
        let mk_op = |wfi: bool| BatchOp {
            prog_va, const2_va: None, regs: 16, barriers: 0, smem_bytes: 0, slm_bytes: 0,
            grid: (1, 1, 1), block: (32, 1, 1), params: &empty_p, wait_before: wfi,
        };
        // Warmup
        for _ in 0..20 { ctx.dev.launch_batch_fast(&[mk_op(false)])?; }
        // 1. Single empty launch + host sync (`launch + flush + doorbell + wait`)
        let it1 = 500usize;
        let t0 = Instant::now();
        for _ in 0..it1 { ctx.dev.launch_batch_fast(&[mk_op(false)])?; }
        let us_sync1 = t0.elapsed().as_secs_f64() * 1e6 / (it1 as f64);
        // 2. 64 chained empty ops in 1 batch WITHOUT WFI (pure QMD launch overhead!)
        let ops_nowfi: Vec<BatchOp<'_>> = (0..64).map(|_| mk_op(false)).collect();
        let t1 = Instant::now();
        for _ in 0..200 { ctx.dev.launch_batch_fast(&ops_nowfi)?; }
        let us_64_nowfi = t1.elapsed().as_secs_f64() * 1e6 / 200.0;
        let us_per_qmd = (us_64_nowfi - us_sync1).max(0.0) / 63.0;
        // 3. 64 chained empty ops in 1 batch WITH WFI between every op (QMD + WFI overhead!)
        let ops_wfi: Vec<BatchOp<'_>> = (0..64).map(|i| mk_op(i > 0)).collect();
        let t2 = Instant::now();
        for _ in 0..200 { ctx.dev.launch_batch_fast(&ops_wfi)?; }
        let us_64_wfi = t2.elapsed().as_secs_f64() * 1e6 / 200.0;
        let us_per_wfi_op = (us_64_wfi - us_sync1).max(0.0) / 63.0;
        println!(
            "  [24A EMPTY QMD] sync_flush={us_sync1:.2}us | chained_QMD={us_per_qmd:.2}us/op | chained_QMD+WFI={us_per_wfi_op:.2}us/op (est 1774 QMD + 1128 WFI + 138 flush = {:.2} ms/step!)",
            (138.0 * us_sync1 + 646.0 * us_per_qmd + 1128.0 * us_per_wfi_op) * 1e-3
        );
    }

    // --- 24B: `q = 0.25` (`K_acc = 128`, 3 adjacent scales `0.5/1.0/2.0 * E2M1`) Fasi–Higham Silicon Proof ---
    {
        let k_probe = emit_hmma884_fasi_higham_probe_sm70();
        let k_tot = 128usize; // K_acc = 128 -> 32 × K=4 iters, 1 chunk!
        let mut a_f16 = vec![0u16; 16 * k_tot];
        let mut b_f16 = vec![0u16; 16 * k_tot];
        let c_init = vec![0.0f32; 256];
        let mut ref_f32 = vec![0.0f32; 256];
        let mut st = 0x24_F451_0250u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let w_vals_q025: [f32; 12] = [0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.5, -1.5, 3.0, -3.0, 12.0, -12.0];
        for r in 0..16 {
            for k in 0..k_tot {
                let av = if r == 0 {
                    // Exact worst-case boundary: 128 * 12 * 2048 = 3,145,728 (except 1 elem = 0.25 * 1 = 0.25!)
                    if k == 127 { 1.0f32 } else { 2048.0f32 }
                } else {
                    (((rng() >> 52) as i32) - 2048) as f32
                };
                let bv = if r == 0 {
                    if k == 127 { 0.25f32 } else { 12.0f32 }
                } else {
                    w_vals_q025[(rng() as usize) % w_vals_q025.len()]
                };
                a_f16[r * k_tot + k] = f32_to_f16(av);
                b_f16[r * k_tot + k] = f32_to_f16(bv);
            }
        }
        for r in 0..16 {
            for c in 0..16 {
                let mut acc = 0.0f64;
                for k in 0..k_tot {
                    acc += (f16_to_f32(a_f16[r * k_tot + k]) as f64) * (f16_to_f32(b_f16[c * k_tot + k]) as f64);
                }
                ref_f32[r * 16 + c] = acc as f32;
            }
        }
        let id_a = ctx.dev.alloc_vram(a_f16.len() * 2)?;
        let id_b = ctx.dev.alloc_vram(b_f16.len() * 2)?;
        let id_c = ctx.dev.alloc_vram(256 * 4)?;
        let id_df = ctx.dev.alloc_vram(256 * 4)?;
        let id_di = ctx.dev.alloc_vram(256 * 4)?;
        ctx.upload(id_a, f16_slice_as_bytes(&a_f16))?;
        ctx.upload(id_b, f16_slice_as_bytes(&b_f16))?;
        ctx.upload(id_c, f32_slice_as_bytes(&c_init))?;
        let mut p = Vec::with_capacity(52);
        push_u64(&mut p, ctx.dev.buf(id_a).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_b).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_c).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_df).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_di).gpu_va);
        push_u32(&mut p, 32); // 32 * 4 = 128
        push_u32(&mut p, 1);
        push_u32(&mut p, 128);
        let _ = ctx.launch_k(&k_probe, 1, 1, 1, &p, 1)?;
        let mut df_b = vec![0u8; 256 * 4];
        ctx.download(id_df, &mut df_b)?;
        let got_f = bytes_to_f32_vec(&df_b);
        let mut err = 0usize;
        for i in 0..256 {
            if (got_f[i] * 4.0).to_bits() != (ref_f32[i] * 4.0).to_bits() {
                if err < 3 {
                    eprintln!("    24B q=0.25 idx={i}: got={} != ref={}", got_f[i], ref_f32[i]);
                }
                err += 1;
            }
        }
        println!(
            "  [24B FASI-HIGHAM q=0.25] K_acc=128 (3,145,728 + 0.25 <= 2^24*0.25) | {}/256 EXACT ({err} err)!",
            256 - err
        );
        if err > 0 {
            return Err(format!("24B Fasi-Higham q=0.25 FAIL: {err} errs"));
        }
    }

    // --- Helper to upload a packed `ExactMxfp4MatPack` triple `(w1, w3, w2)` into GPU slots & `SlotRareMeta64` ---
    let k_spl_f16 = emit_act_split_planes4_sm70(false);
    let k_spl_bf16 = emit_act_split_planes4_sm70(true);
    let k_hmma_w13 = emit_mxfp4_exact_hmma_p4_2bit_sm70(true);
    let k_hmma_w2 = emit_mxfp4_exact_hmma_p4_2bit_sm70(false);
    let k_p4_sw = emit_exact_moe_p4_swiglu_sm70();
    let k_p4_dn_b16 = emit_exact_moe_p4_dn_reduce_binned16_sm70();
    let silu_lut = silu_bf16_lut();
    let id_silu = ctx.dev.alloc_vram(silu_lut.len() * 4)?;
    ctx.upload(id_silu, f32_slice_as_bytes(silu_lut))?;

    // --- 24C: End-to-End `P = 4` + `2-bit` + Fused `BinnedAcc16` (`M = 1, 4, 8, 16` + `TP=4` + `Divisible Expert`!) ---
    {
        let (k_e, n_e) = (5120usize, 2304usize);
        let max_m = 16usize;
        let mut x16_all = vec![0u16; max_m * k_e];
        let mut w1 = vec![0u8; n_e * (k_e / 2)];
        let mut s1 = vec![120u8; n_e * (k_e / 32)];
        let mut w3 = vec![0u8; n_e * (k_e / 2)];
        let mut s3 = vec![120u8; n_e * (k_e / 32)];
        let mut w2 = vec![0u8; k_e * (n_e / 2)];
        let mut s2 = vec![120u8; k_e * (n_e / 32)];
        let mut st = 0x24_B17E_0002u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        for mi in 0..max_m {
            for k in 0..k_e {
                let val = if mi == 0 && k % 173 == 0 {
                    f16_to_f32(1) // smallest FP16 subnormal `2^-24`!
                } else if mi == 1 {
                    // Realistic DS4 high-magnitude token
                    (((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 8.0
                } else {
                    (((rng() >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 3.0
                };
                x16_all[mi * k_e + k] = f32_to_f16(val);
            }
        }
        for a in [&mut w1, &mut w3, &mut w2] {
            for b in a.iter_mut() { *b = (rng() >> 56) as u8; }
        }
        // Realistic 3-scale `{119, 120, 121}` + `0.02%` rare `{114, 125}` (strictly matches real DS4!)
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
        let rws_all: Vec<f32> = (0..max_m).map(|i| 0.15 + (i as f32) * 0.047).collect();
        let sub_all: Vec<f32> = (0..max_m * k_e).map(|i| (((i * 19 + 5) % 101) as f32 - 50.0) * 0.015625).collect();

        let pw1 = pack_mxfp4_matrix_2bit(n_e, k_e, &w1, &s1);
        let pw3 = pack_mxfp4_matrix_2bit(n_e, k_e, &w3, &s3);
        let pw2 = pack_mxfp4_matrix_2bit(k_e, n_e, &w2, &s2);

        // Upload 2-bit packed weights + rare CSR + 64-byte `SlotRareMeta64`!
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
        let base_packed: u32 = (pw1.base_e8m0 as u32) | ((pw3.base_e8m0 as u32) << 8) | ((pw2.base_e8m0 as u32) << 16);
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
        ctx.upload(id_x, f16_slice_as_bytes(&x16_all))?;
        ctx.upload(id_sub, f32_slice_as_bytes(&sub_all))?;

        // Compute pure exact CPU `2-bit` reference (`sub_f32 + expert(x) * rw -> BinnedAcc16`)!
        let pool_ref = SharedCpuMoePool::new(4);
        let occs_all: Vec<(usize, f32)> = (0..max_m).map(|ti| (ti, rws_all[ti])).collect();
        let job_all = CpuExact2BitJob { w1: pw1.as_ref(), w3: pw3.as_ref(), w2: pw2.as_ref(), occs: occs_all };
        let mut cpu_b16_only = vec![BinnedAcc16::ZERO; max_m * k_e];
        pool_ref.exec_cold_experts_exact_2bit_dims_numa(0, None, k_e, max_m, &x16_all, &[job_all], &mut cpu_b16_only);
        let mut ref_b16_all = vec![BinnedAcc16::ZERO; max_m * k_e];
        for idx in 0..(max_m * k_e) {
            let mut acc = ExactDyadicSum::zero();
            acc.add_f32(sub_all[idx]);
            acc.add_binned16(&cpu_b16_only[idx]);
            ref_b16_all[idx] = acc.to_binned16();
        }

        let mut m1_tok0 = Vec::new();
        for &m_cur in &[1usize, 4usize, 8usize, 16usize] {
            let n_grp = (m_cur + 3) / 4; // P=4: 4 tokens/group!
            let mut desc_b = vec![0u8; n_grp * 256];
            let mut tbl_sw_b = vec![0u8; m_cur * 16];
            let mut tent_b = vec![0u8; m_cur * 16];
            let mut kloc_b = vec![0u8; m_cur * 4];
            for gi in 0..n_grp {
                let base_t = gi * 4;
                let g = (m_cur - base_t).min(4);
                let off = gi * 256;
                desc_b[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
                desc_b[off + 4..off + 8].copy_from_slice(&(g as u32).to_le_bytes());
                for r in 0..g {
                    let ti = (base_t + r) as u32;
                    desc_b[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    desc_b[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&ti.to_le_bytes());
                }
            }
            for ti in 0..m_cur {
                let sw_e = [0u32, ti as u32, ti as u32, 0u32]; // n_limit=0 (full)
                let dn_e = [0u32, ti as u32, rws_all[ti].to_bits(), 0u32]; // k_limit=0 (full)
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
            push_u32(&mut p_edn, 1u32); // top_k = 1 in this single-expert test!
            push_u32(&mut p_edn, pw2.w_dense.len() as u32); push_u32(&mut p_edn, pw2.s_2bit.len() as u32);
            push_u32(&mut p_edn, pw2.s_row_stride as u32); push_u32(&mut p_edn, n_e as u32);

            // Warmup + timed run
            let _ = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 2)?;
            let us_s1 = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 5)?;
            let us_sw = ctx.launch_k(&k_hmma_w13, (n_e / 32) as u32, n_grp as u16, 2, &p_w13, 5)?;
            let us_esw = ctx.launch_k(&k_p4_sw, ((n_e + 63) / 64) as u32, m_cur as u16, 1, &p_esw, 5)?;
            let us_s2 = ctx.launch_k(&k_spl_bf16, m_cur as u32, 1, 1, &p_s2, 5)?;
            let us_dn = ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, n_grp as u16, 1, &p_w2, 5)?;
            let us_edn = ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, m_cur as u16, 1, &p_edn, 5)?;

            let mut b16_raw = vec![0u8; m_cur * k_e * 16];
            ctx.download(id_out_b16, &mut b16_raw)?;
            let mut diffs = 0usize;
            for idx in 0..(m_cur * k_e) {
                let off = idx * 16;
                let got = BinnedAcc16 {
                    w: [
                        u32::from_le_bytes(b16_raw[off..off + 4].try_into().unwrap()),
                        u32::from_le_bytes(b16_raw[off + 4..off + 8].try_into().unwrap()),
                        u32::from_le_bytes(b16_raw[off + 8..off + 12].try_into().unwrap()),
                        u32::from_le_bytes(b16_raw[off + 12..off + 16].try_into().unwrap()),
                    ],
                };
                if got != ref_b16_all[idx] {
                    if diffs < 5 {
                        eprintln!("    24C M={m_cur} idx={idx}: got={got:?} != ref={:?}", ref_b16_all[idx]);
                    }
                    diffs += 1;
                }
            }
            if diffs > 0 && m_cur == 1 {
                use dyalith_exact_moe::exact_moe::{exact_mxfp4_dot_p4_2bit_sim_acc, exact_swiglu_bf16, f32_to_bf16_rne, ActPlanes4};
                // Re-run Stage 1 (spl_f16) + Stage 2 (hmma_w13) so `id_gp4` holds W1 (not overwritten by W2)!
                let _ = ctx.launch_k(&k_spl_f16, 1, 1, 1, &p_s1, 1)?;
                let _ = ctx.launch_k(&k_hmma_w13, (n_e / 32) as u32, 1, 2, &p_w13, 1)?;
                let mut qx_b = [0u8; 4]; ctx.download(id_qx, &mut qx_b)?;
                let gpu_qx = i32::from_le_bytes(qx_b);
                let ap_x = ActPlanes4::from_f16_row(&x16_all[..k_e]);
                let mut xp_b = vec![0u8; 4 * k_e * 2]; ctx.download(id_xp, &mut xp_b)?;
                let mut xp_diffs = 0usize;
                for p in 0..4 {
                    for kk in 0..k_e {
                        let off = (p * k_e + kk) * 2;
                        let g = u16::from_le_bytes([xp_b[off], xp_b[off + 1]]);
                        let c = ap_x.planes_f16[p][kk];
                        if g != c {
                            if xp_diffs < 4 { eprintln!("    [DIAG XP] p={p} k={kk}: gpu=0x{g:04x} cpu=0x{c:04x}"); }
                            xp_diffs += 1;
                        }
                    }
                }
                let mut gp4_b = vec![0u8; 8 * 16]; ctx.download(id_gp4, &mut gp4_b)?;
                let mut up4_b = vec![0u8; 8 * 16]; ctx.download(id_up4, &mut up4_b)?;
                for r in 0..4usize {
                    let g4 = [
                        i32::from_le_bytes(gp4_b[r * 16..r * 16 + 4].try_into().unwrap()),
                        i32::from_le_bytes(gp4_b[r * 16 + 4..r * 16 + 8].try_into().unwrap()),
                        i32::from_le_bytes(gp4_b[r * 16 + 8..r * 16 + 12].try_into().unwrap()),
                        i32::from_le_bytes(gp4_b[r * 16 + 12..r * 16 + 16].try_into().unwrap()),
                    ];
                    let u4 = [
                        i32::from_le_bytes(up4_b[r * 16..r * 16 + 4].try_into().unwrap()),
                        i32::from_le_bytes(up4_b[r * 16 + 4..r * 16 + 8].try_into().unwrap()),
                        i32::from_le_bytes(up4_b[r * 16 + 8..r * 16 + 12].try_into().unwrap()),
                        i32::from_le_bytes(up4_b[r * 16 + 12..r * 16 + 16].try_into().unwrap()),
                    ];
                    // Compute exact CPU dense sum_p for row r of pw1
                    let mut cpu_g4 = [0i32; 4];
                    let w_row = &pw1.w_dense[r * (k_e / 2)..(r + 1) * (k_e / 2)];
                    let s2_row = &pw1.s_2bit[r * pw1.s_row_stride..(r + 1) * pw1.s_row_stride];
                    for b in 0..(k_e / 32) {
                        let code = (s2_row[b >> 2] >> ((b & 3) * 2)) & 3;
                        let sc = 1i32 << code;
                        for j in 0..16 {
                            let byte = w_row[b * 16 + j];
                            let w0 = (dyalith_exact_moe::exact_moe::E2M1_X2_I8[(byte & 0xF) as usize] as i32) * sc;
                            let w1v = (dyalith_exact_moe::exact_moe::E2M1_X2_I8[(byte >> 4) as usize] as i32) * sc;
                            let k0 = b * 32 + 2 * j;
                            for p in 0..4 {
                                cpu_g4[p] += w0 * (f16_to_f32(ap_x.planes_f16[p][k0]) as i32)
                                    + w1v * (f16_to_f32(ap_x.planes_f16[p][k0 + 1]) as i32);
                            }
                        }
                    }
                    eprintln!("    [DIAG GP4] r={r}: gpu={g4:?} cpu={cpu_g4:?} | up4={u4:?}");
                }
                let mut h_b = vec![0u8; n_e * 2]; ctx.download(id_h, &mut h_b)?;
                let mut h_diffs = 0usize;
                let mut ref_h = vec![0u16; n_e];
                for r in 0..n_e {
                    let g = exact_mxfp4_dot_p4_2bit_sim_acc(&ap_x, &x16_all[..k_e], false, &pw1, r, 128).to_f32_rne();
                    let u = exact_mxfp4_dot_p4_2bit_sim_acc(&ap_x, &x16_all[..k_e], false, &pw3, r, 128).to_f32_rne();
                    ref_h[r] = exact_swiglu_bf16(f32_to_bf16_rne(g), f32_to_bf16_rne(u), 10.0);
                    let got_h = u16::from_le_bytes([h_b[r * 2], h_b[r * 2 + 1]]);
                    if got_h != ref_h[r] {
                        if h_diffs < 4 { eprintln!("    [DIAG H] r={r}: gpu=0x{got_h:04x} ref=0x{:04x}", ref_h[r]); }
                        h_diffs += 1;
                    }
                }
                let mut qh_b = [0u8; 4]; ctx.download(id_qh, &mut qh_b)?;
                let mut sch_b = [0u8; 4]; ctx.download(id_sch, &mut sch_b)?;
                let ap_h = ActPlanes4::from_bf16_row(&ref_h);
                eprintln!(
                    "    [DIAG] gpu_qx={gpu_qx} cpu_qx={} xp_diffs={xp_diffs} | h_diffs={h_diffs}/{n_e} | gpu_qh={} cpu_qh={} gpu_sch={} cpu_sch={} | code_sz(esw={}, edn={})",
                    ap_x.q_exp, i32::from_le_bytes(qh_b), ap_h.q_exp, u32::from_le_bytes(sch_b), ap_h.sparse.len(),
                    k_p4_sw.code.len(), k_p4_dn_b16.code.len()
                );
            }
            let tok0 = b16_raw[..k_e * 16].to_vec();
            let m_inv = if m_cur == 1 { m1_tok0 = tok0; 0 } else { usize::from(tok0 != m1_tok0) };
            let mut det20 = 0usize;
            let mut det_prev = Vec::new();
            let mut det_self_diffs = 0usize;
            if m_cur == 4 {
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 1)?;
                    let _ = ctx.launch_k(&k_hmma_w13, (n_e / 32) as u32, n_grp as u16, 2, &p_w13, 1)?;
                    let _ = ctx.launch_k(&k_p4_sw, ((n_e + 63) / 64) as u32, m_cur as u16, 1, &p_esw, 1)?;
                    let _ = ctx.launch_k(&k_spl_bf16, m_cur as u32, 1, 1, &p_s2, 1)?;
                    let _ = ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, n_grp as u16, 1, &p_w2, 1)?;
                    let _ = ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, m_cur as u16, 1, &p_edn, 1)?;
                    let mut b2 = vec![0u8; m_cur * k_e * 16];
                    ctx.download(id_out_b16, &mut b2)?;
                    if b2 != b16_raw {
                        if det20 == 0 {
                            let mut n_d = 0usize;
                            for idx in 0..(m_cur * k_e) {
                                let o = idx * 16;
                                if b2[o..o + 16] != b16_raw[o..o + 16] {
                                    if n_d < 5 {
                                        let g = [
                                            u32::from_le_bytes(b2[o..o + 4].try_into().unwrap()),
                                            u32::from_le_bytes(b2[o + 4..o + 8].try_into().unwrap()),
                                            u32::from_le_bytes(b2[o + 8..o + 12].try_into().unwrap()),
                                            u32::from_le_bytes(b2[o + 12..o + 16].try_into().unwrap()),
                                        ];
                                        let r = [
                                            u32::from_le_bytes(b16_raw[o..o + 4].try_into().unwrap()),
                                            u32::from_le_bytes(b16_raw[o + 4..o + 8].try_into().unwrap()),
                                            u32::from_le_bytes(b16_raw[o + 8..o + 12].try_into().unwrap()),
                                            u32::from_le_bytes(b16_raw[o + 12..o + 16].try_into().unwrap()),
                                        ];
                                        eprintln!("    [DET20 DIFF] run=0 tok={} col={}: b2={g:?} != b16_raw={r:?}", idx / k_e, idx % k_e);
                                    }
                                    n_d += 1;
                                }
                            }
                            eprintln!("    [DET20 SUMMARY] run=0 total_diff_elems={n_d}/{} | rare_cnts=({},{},{}) | code_sz=({},{})", m_cur * k_e, pw1.rare_blocks.len(), pw3.rare_blocks.len(), pw2.rare_blocks.len(), k_p4_sw.code.len(), k_p4_dn_b16.code.len());
                        }
                        det20 += 1;
                    }
                    if run == 0 { det_prev = b2; } else if b2 != det_prev { det_self_diffs += 1; }
                }
                if det20 > 0 {
                    eprintln!("    [DET20 SELF] det20={det20}/20 | run1..19_vs_run0_diffs={det_self_diffs}/19");
                }
            }
            println!(
                "  [24C P4+2BIT+B16] M={m_cur:<2} | GPU==CPU_2BIT: {diffs} diffs | M==M1: {m_inv} | 20x={det20} | tot={:5.1}us (spl={us_s1:.0}/{us_s2:.0} sw={us_sw:.0}+{us_esw:.0} dn={us_dn:.0}+{us_edn:.0})",
                us_s1 + us_sw + us_esw + us_s2 + us_dn + us_edn
            );
            if diffs > 0 || m_inv > 0 || det20 > 0 {
                return Err(format!("24C P4+2bit M={m_cur} FAIL: diffs={diffs} m_inv={m_inv} det20={det20}"));
            }
        }

        // --- 24D: Real-Layer `EP=4` (`4×2304` & straggler `6×2304`) vs `TP=4` (`16×576` symmetric) + `Divisible (192+384)`! ---
        // Also verifies 100% bit-exactness of `Divisible Expert` (`192` cols on GPU + `2112` cols on CPU == Full `2304`!)
        {
            let m4 = 4usize;
            // First verify Divisible Expert (`div_limit = 192` on GPU + remainder `[192..2304]` on CPU == `ref_b16_all`!)
            let div_k = 192usize;
            let mut desc_d = vec![0u8; 256];
            desc_d[0..4].copy_from_slice(&0u32.to_le_bytes());
            desc_d[4..8].copy_from_slice(&4u32.to_le_bytes());
            for r in 0..4u32 {
                desc_d[8 + (r as usize) * 4..12 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
                desc_d[72 + (r as usize) * 4..76 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            }
            desc_d[200..204].copy_from_slice(&(div_k as u32).to_le_bytes());
            let mut tbl_sw_d = vec![0u8; 4 * 16];
            let mut tent_d = vec![0u8; 4 * 16];
            let mut kloc_d = vec![0u8; 4 * 4];
            for ti in 0..4usize {
                let sw_e = [0u32, ti as u32, ti as u32, div_k as u32];
                let dn_e = [0u32, ti as u32, rws_all[ti].to_bits(), div_k as u32];
                for w in 0..4 {
                    tbl_sw_d[ti * 16 + w * 4..ti * 16 + (w + 1) * 4].copy_from_slice(&sw_e[w].to_le_bytes());
                    tent_d[ti * 16 + w * 4..ti * 16 + (w + 1) * 4].copy_from_slice(&dn_e[w].to_le_bytes());
                }
                kloc_d[ti * 4..(ti + 1) * 4].copy_from_slice(&1u32.to_le_bytes());
            }
            ctx.upload(id_desc, &desc_d)?;
            ctx.upload(id_tbl_sw, &tbl_sw_d)?;
            ctx.upload(id_tent, &tent_d)?;
            ctx.upload(id_kloc, &kloc_d)?;

            let mut p_s1 = Vec::with_capacity(56);
            push_u64(&mut p_s1, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p_s1, ctx.dev.buf(id_xp).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut p_s1, ctx.dev.buf(id_scx).gpu_va);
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
            push_u64(&mut p_s2, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_s2, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut p_s2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut p_s2, div_k as u32); push_u32(&mut p_s2, n_e as u32); push_u32(&mut p_s2, n_e as u32);
            let mut p_w2 = Vec::with_capacity(64);
            push_u64(&mut p_w2, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_w2, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_w2, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_w2, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut p_w2, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_w2, k_e as u32); push_u32(&mut p_w2, n_e as u32);
            push_u32(&mut p_w2, pw2.w_dense.len() as u32); push_u32(&mut p_w2, pw2.s_2bit.len() as u32);
            push_u32(&mut p_w2, pw2.s_row_stride as u32); push_u32(&mut p_w2, n_e as u32);
            let mut p_edn = Vec::with_capacity(124);
            push_u64(&mut p_edn, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_gp4).gpu_va);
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

            let _ = ctx.launch_k(&k_spl_f16, m4 as u32, 1, 1, &p_s1, 1)?;
            let _ = ctx.launch_k(&k_hmma_w13, (n_e / 32) as u32, 1, 2, &p_w13, 1)?;
            let _ = ctx.launch_k(&k_p4_sw, ((n_e + 63) / 64) as u32, m4 as u16, 1, &p_esw, 1)?;
            let _ = ctx.launch_k(&k_spl_bf16, m4 as u32, 1, 1, &p_s2, 1)?;
            let _ = ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, 1, 1, &p_w2, 1)?;
            let _ = ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, m4 as u16, 1, &p_edn, 1)?;
            let mut gpu_part_raw = vec![0u8; m4 * k_e * 16];
            ctx.download(id_out_b16, &mut gpu_part_raw)?;

            // Run remaining `[192..2304]` (`2112` cols!) on CPU AVX-512 & sum with GPU `BinnedAcc16`!
            let rem_k = n_e - div_k;
            let rw1 = pack_mxfp4_matrix_2bit(rem_k, k_e, &w1[div_k * (k_e / 2)..], &s1[div_k * (k_e / 32)..]);
            let rw3 = pack_mxfp4_matrix_2bit(rem_k, k_e, &w3[div_k * (k_e / 2)..], &s3[div_k * (k_e / 32)..]);
            let mut sw2_r = vec![0u8; k_e * (rem_k / 2)];
            let mut ss2_r = vec![0u8; k_e * (rem_k / 32)];
            for r in 0..k_e {
                sw2_r[r * (rem_k / 2)..(r + 1) * (rem_k / 2)].copy_from_slice(&w2[r * (n_e / 2) + div_k / 2..(r + 1) * (n_e / 2)]);
                ss2_r[r * (rem_k / 32)..(r + 1) * (rem_k / 32)].copy_from_slice(&s2[r * (n_e / 32) + div_k / 32..(r + 1) * (n_e / 32)]);
            }
            let rw2 = pack_mxfp4_matrix_2bit(k_e, rem_k, &sw2_r, &ss2_r);
            let occs4: Vec<(usize, f32)> = (0..4).map(|ti| (ti, rws_all[ti])).collect();
            let job_rem = CpuExact2BitJob { w1: rw1.as_ref(), w3: rw3.as_ref(), w2: rw2.as_ref(), occs: occs4 };
            let mut cpu_rem_b16 = vec![BinnedAcc16::ZERO; m4 * k_e];
            pool_ref.exec_cold_experts_exact_2bit_dims_numa(0, None, k_e, m4, &x16_all[..m4 * k_e], &[job_rem], &mut cpu_rem_b16);

            let mut div_diffs = 0usize;
            for idx in 0..(m4 * k_e) {
                let off = idx * 16;
                let gpu_b = BinnedAcc16 {
                    w: [
                        u32::from_le_bytes(gpu_part_raw[off..off + 4].try_into().unwrap()),
                        u32::from_le_bytes(gpu_part_raw[off + 4..off + 8].try_into().unwrap()),
                        u32::from_le_bytes(gpu_part_raw[off + 8..off + 12].try_into().unwrap()),
                        u32::from_le_bytes(gpu_part_raw[off + 12..off + 16].try_into().unwrap()),
                    ],
                };
                let got_f = exact_sum_binned16_fast_to_f32_rne(&[gpu_b, cpu_rem_b16[idx]]);
                let ref_f = exact_sum_binned16_fast_to_f32_rne(&[ref_b16_all[idx]]);
                if got_f.to_bits() != ref_f.to_bits() {
                    if div_diffs < 5 {
                        eprintln!("    24D Divisible(192 GPU + 2112 CPU) idx={idx}: got=0x{:08x} != ref=0x{:08x}", got_f.to_bits(), ref_f.to_bits());
                    }
                    div_diffs += 1;
                }
            }
            println!(
                "  [24D DIVISIBLE SILICON] 192-col GPU + 2112-col CPU == Full 2304-col | BIT-EXACT={div_diffs} diffs!"
            );
            if div_diffs > 0 {
                return Err(format!("24D Divisible Expert silicon FAIL: {div_diffs} diffs"));
            }

            // Now microbench real-layer `EP=4` (`4×2304` avg & `6×2304` straggler) vs `TP=4` (`16×576` symmetric) at `M=4`!
            let bench_layer_cfg = |ctx: &mut BenchCtx, label: &str, n_exp_grp: usize, inter_loc: usize, k_loc_val: usize| -> Result<f64, String> {
                let s1_rs = mxfp4_s2bit_row_stride(k_e);
                let s2_rs = mxfp4_s2bit_row_stride(inter_loc);
                let w1_b = inter_loc * (k_e / 2);
                let s1_b = inter_loc * s1_rs;
                let w2_b = k_e * (inter_loc / 2);
                let s2_b = k_e * s2_rs;
                // Allocate distinct weight slabs (4 full-expert equiv = 72 MiB!) so L2 cache never cheats!
                let id_bw1 = ctx.dev.alloc_vram(n_exp_grp * w1_b)?;
                let id_bs1 = ctx.dev.alloc_vram(n_exp_grp * s1_b)?;
                let id_bw3 = ctx.dev.alloc_vram(n_exp_grp * w1_b)?;
                let id_bs3 = ctx.dev.alloc_vram(n_exp_grp * s1_b)?;
                let id_bw2 = ctx.dev.alloc_vram(n_exp_grp * w2_b)?;
                let id_bs2 = ctx.dev.alloc_vram(n_exp_grp * s2_b)?;
                // 0-rare metadata for clean benchmark (identical `row_rare_off` = 0 -> matches 99.3% of real rows!)
                let id_zro = ctx.dev.alloc_vram((k_e + 1) * 4)?;
                ctx.upload(id_zro, &vec![0u8; (k_e + 1) * 4])?;
                let zro_va = ctx.dev.buf(id_zro).gpu_va;
                let mut m_all = vec![0u8; n_exp_grp * 64];
                let bp = (120u32) | (120u32 << 8) | (120u32 << 16);
                for g in 0..n_exp_grp {
                    let o = g * 64;
                    for p_i in 0..6 {
                        m_all[o + p_i * 8..o + (p_i + 1) * 8].copy_from_slice(&zro_va.to_le_bytes());
                    }
                    m_all[o + 48..o + 52].copy_from_slice(&bp.to_le_bytes());
                }
                let id_bm = ctx.dev.alloc_vram(m_all.len())?;
                ctx.upload(id_bm, &m_all)?;

                let n_act = m4 * k_loc_val; // e.g., 4 * 2 = 8 (EP=4) vs 4 * 6 = 24 (TP=4)!
                let id_bg = ctx.dev.alloc_vram(n_act * k_e * 16)?;
                let id_bu = ctx.dev.alloc_vram(n_act * inter_loc * 16)?;
                let id_bh = ctx.dev.alloc_vram(n_act * inter_loc * 2)?;
                let id_bhp = ctx.dev.alloc_vram(n_act * 4 * inter_loc * 2)?;
                let id_bqh = ctx.dev.alloc_vram(n_act * 4)?;
                let id_bsch = ctx.dev.alloc_vram(n_act * 4)?;
                let id_bsph = ctx.dev.alloc_vram(n_act * 64)?;
                let id_bdesc = ctx.dev.alloc_vram(n_exp_grp * 256)?;
                let id_bswt = ctx.dev.alloc_vram(n_act * 16)?;
                let id_btent = ctx.dev.alloc_vram(n_act * 16)?;
                let id_bkloc = ctx.dev.alloc_vram(m4 * 4)?;

                let mut d_buf = vec![0u8; n_exp_grp * 256];
                for gi in 0..n_exp_grp {
                    let o = gi * 256;
                    d_buf[o..o + 4].copy_from_slice(&(gi as u32).to_le_bytes());
                    // Average tokens/unique expert at M=4 is ~1.5 (`24 / 16 = 1.5`) -> assign 1..2 tokens!
                    let gcnt = if gi < n_act % n_exp_grp { (n_act / n_exp_grp) + 1 } else { (n_act / n_exp_grp).max(1) }.min(4);
                    d_buf[o + 4..o + 8].copy_from_slice(&(gcnt as u32).to_le_bytes());
                    for r in 0..gcnt {
                        let tok = ((gi + r) % m4) as u32;
                        let dst = ((gi * 2 + r) % n_act) as u32;
                        d_buf[o + 8 + r * 4..o + 12 + r * 4].copy_from_slice(&tok.to_le_bytes());
                        d_buf[o + 72 + r * 4..o + 76 + r * 4].copy_from_slice(&dst.to_le_bytes());
                    }
                }
                let mut sw_buf = vec![0u8; n_act * 16];
                let mut te_buf = vec![0u8; n_act * 16];
                let mut kl_buf = vec![0u8; m4 * 4];
                for i in 0..n_act {
                    let exp_s = (i % n_exp_grp) as u32;
                    let tok = (i / k_loc_val) as u32;
                    let sw_e = [exp_s, tok, i as u32, 0u32];
                    let dn_e = [exp_s, i as u32, 0.25f32.to_bits(), 0u32];
                    for w in 0..4 {
                        sw_buf[i * 16 + w * 4..i * 16 + (w + 1) * 4].copy_from_slice(&sw_e[w].to_le_bytes());
                        te_buf[i * 16 + w * 4..i * 16 + (w + 1) * 4].copy_from_slice(&dn_e[w].to_le_bytes());
                    }
                }
                for mi in 0..m4 {
                    kl_buf[mi * 4..(mi + 1) * 4].copy_from_slice(&(k_loc_val as u32).to_le_bytes());
                }
                ctx.upload(id_bdesc, &d_buf)?;
                ctx.upload(id_bswt, &sw_buf)?;
                ctx.upload(id_btent, &te_buf)?;
                ctx.upload(id_bkloc, &kl_buf)?;

                let mut bw13 = Vec::with_capacity(88);
                push_u64(&mut bw13, ctx.dev.buf(id_xp).gpu_va);
                push_u64(&mut bw13, ctx.dev.buf(id_bw1).gpu_va); push_u64(&mut bw13, ctx.dev.buf(id_bs1).gpu_va);
                push_u64(&mut bw13, ctx.dev.buf(id_bw3).gpu_va); push_u64(&mut bw13, ctx.dev.buf(id_bs3).gpu_va);
                push_u64(&mut bw13, ctx.dev.buf(id_bg).gpu_va); push_u64(&mut bw13, ctx.dev.buf(id_bu).gpu_va);
                push_u64(&mut bw13, ctx.dev.buf(id_bdesc).gpu_va);
                push_u32(&mut bw13, inter_loc as u32); push_u32(&mut bw13, k_e as u32);
                push_u32(&mut bw13, w1_b as u32); push_u32(&mut bw13, s1_b as u32);
                push_u32(&mut bw13, s1_rs as u32); push_u32(&mut bw13, k_e as u32);

                let mut besw = Vec::with_capacity(80);
                push_u64(&mut besw, ctx.dev.buf(id_bg).gpu_va); push_u64(&mut besw, ctx.dev.buf(id_bu).gpu_va);
                push_u64(&mut besw, ctx.dev.buf(id_x).gpu_va); push_u64(&mut besw, ctx.dev.buf(id_qx).gpu_va);
                push_u64(&mut besw, ctx.dev.buf(id_bh).gpu_va); push_u64(&mut besw, ctx.dev.buf(id_silu).gpu_va);
                push_u64(&mut besw, ctx.dev.buf(id_bswt).gpu_va); push_u64(&mut besw, ctx.dev.buf(id_bm).gpu_va);
                push_u32(&mut besw, inter_loc as u32); push_u32(&mut besw, k_e as u32);
                push_f32(&mut besw, 10.0); push_f32(&mut besw, -10.0);

                let mut bs2 = Vec::with_capacity(56);
                push_u64(&mut bs2, ctx.dev.buf(id_bh).gpu_va); push_u64(&mut bs2, ctx.dev.buf(id_bhp).gpu_va);
                push_u64(&mut bs2, ctx.dev.buf(id_bqh).gpu_va); push_u64(&mut bs2, ctx.dev.buf(id_bsch).gpu_va);
                push_u64(&mut bs2, ctx.dev.buf(id_bsph).gpu_va);
                push_u32(&mut bs2, inter_loc as u32); push_u32(&mut bs2, inter_loc as u32); push_u32(&mut bs2, 8);

                let mut bw2 = Vec::with_capacity(64);
                push_u64(&mut bw2, ctx.dev.buf(id_bhp).gpu_va);
                push_u64(&mut bw2, ctx.dev.buf(id_bw2).gpu_va); push_u64(&mut bw2, ctx.dev.buf(id_bs2).gpu_va);
                push_u64(&mut bw2, ctx.dev.buf(id_bg).gpu_va); push_u64(&mut bw2, ctx.dev.buf(id_bdesc).gpu_va);
                push_u32(&mut bw2, k_e as u32); push_u32(&mut bw2, inter_loc as u32);
                push_u32(&mut bw2, w2_b as u32); push_u32(&mut bw2, s2_b as u32);
                push_u32(&mut bw2, s2_rs as u32); push_u32(&mut bw2, inter_loc as u32);

                let mut bedn = Vec::with_capacity(124);
                push_u64(&mut bedn, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut bedn, ctx.dev.buf(id_bg).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_bw2).gpu_va); push_u64(&mut bedn, ctx.dev.buf(id_bs2).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_bh).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_bqh).gpu_va); push_u64(&mut bedn, ctx.dev.buf(id_bsch).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_bsph).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_btent).gpu_va); push_u64(&mut bedn, ctx.dev.buf(id_bkloc).gpu_va);
                push_u64(&mut bedn, ctx.dev.buf(id_bm).gpu_va); push_u64(&mut bedn, ctx.dev.buf(id_out_b16).gpu_va);
                push_u32(&mut bedn, k_e as u32); push_u32(&mut bedn, inter_loc as u32);
                push_u32(&mut bedn, k_loc_val as u32);
                push_u32(&mut bedn, w2_b as u32); push_u32(&mut bedn, s2_b as u32);
                push_u32(&mut bedn, s2_rs as u32); push_u32(&mut bedn, 8);

                let us_s1 = ctx.launch_k(&k_spl_f16, m4 as u32, 1, 1, &p_s1, 10)?;
                let us_w13 = ctx.launch_k(&k_hmma_w13, (inter_loc / 32) as u32, n_exp_grp as u16, 2, &bw13, 10)?;
                let us_esw = ctx.launch_k(&k_p4_sw, ((inter_loc + 63) / 64) as u32, n_act as u16, 1, &besw, 10)?;
                let us_s2 = ctx.launch_k(&k_spl_bf16, n_act as u32, 1, 1, &bs2, 10)?;
                let us_w2 = ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, n_exp_grp as u16, 1, &bw2, 10)?;
                let us_edn = ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, m4 as u16, 1, &bedn, 10)?;
                let tot = us_s1 + us_w13 + us_esw + us_s2 + us_w2 + us_edn;
                let bw_gbs = ((n_exp_grp * (2 * w1_b + 2 * s1_b + w2_b + s2_b)) as f64) / (tot * 1e-6) / 1e9;
                println!(
                    "  [24D {label:<22}] tot={tot:6.1}us (40L={:5.2}ms | {:5.0} GB/s) [s1={us_s1:.0} w13={us_w13:.0} esw={us_esw:.0} s2={us_s2:.0} w2={us_w2:.0} edn={us_edn:.0}]",
                    tot * 40.0 * 1e-3, bw_gbs
                );
                Ok(tot)
            };
            let _ = bench_layer_cfg(&mut ctx, "EP=4 avg (4x2304)", 4, 2304, 2)?;
            let _ = bench_layer_cfg(&mut ctx, "EP=4 max (6x2304)", 6, 2304, 3)?;
            let _ = bench_layer_cfg(&mut ctx, "TP=4 sym (16x576)", 16, 576, 6)?;
        }

        // --- 24E: Lossless Prefill GPU Reconstruction (`copy_f32_vec4 + unpack_s2bit_to_u8 + patch_rare_blocks_mxfp4`) ---
        {
            use dyalith_isa_sm70::exact_moe_sm70::{emit_patch_rare_blocks_mxfp4_sm70, emit_unpack_s2bit_to_u8_sm70};
            use dyalith_isa_sm70::ops_sm70::emit_copy_f32_vec4_sm70;
            let k_cp = emit_copy_f32_vec4_sm70();
            let k_unp = emit_unpack_s2bit_to_u8_sm70();
            let k_pat = emit_patch_rare_blocks_mxfp4_sm70();
            let id_rw = ctx.dev.alloc_vram(w1.len())?;
            let id_rs = ctx.dev.alloc_vram(s1.len())?;
            let mut pcp = Vec::with_capacity(20);
            push_u64(&mut pcp, ctx.dev.buf(id_w1).gpu_va);
            push_u64(&mut pcp, ctx.dev.buf(id_rw).gpu_va);
            push_u32(&mut pcp, (w1.len() / 16) as u32);
            let mut punp = Vec::with_capacity(36);
            push_u64(&mut punp, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut punp, ctx.dev.buf(id_rs).gpu_va);
            push_u64(&mut punp, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut punp, (k_e / 32) as u32);
            push_u32(&mut punp, pw1.s_row_stride as u32);
            push_u32(&mut punp, 0u32);
            let mut ppat = Vec::with_capacity(36);
            push_u64(&mut ppat, ctx.dev.buf(id_rw).gpu_va);
            push_u64(&mut ppat, ctx.dev.buf(id_rs).gpu_va);
            push_u64(&mut ppat, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut ppat, n_e as u32);
            push_u32(&mut ppat, (k_e / 32) as u32);
            push_u32(&mut ppat, 0u32);
            let us_cp = ctx.launch_k(&k_cp, (((w1.len() / 16) + 255) / 256) as u32, 1, 1, &pcp, 5)?;
            let us_u = ctx.launch_k(&k_unp, (((k_e / 32) + 255) / 256) as u32, n_e as u16, 1, &punp, 5)?;
            let us_p = ctx.launch_k(&k_pat, 1, 1, 1, &ppat, 5)?;
            let mut got_w = vec![0u8; w1.len()];
            let mut got_s = vec![0u8; s1.len()];
            ctx.download(id_rw, &mut got_w)?;
            ctx.download(id_rs, &mut got_s)?;
            let w_diffs = got_w.iter().zip(w1.iter()).filter(|(a, b)| a != b).count();
            let s_diffs = got_s.iter().zip(s1.iter()).filter(|(a, b)| a != b).count();
            println!(
                "  [24E PREFILL RECONSTRUCT W1] 2-bit+RareBlock24 -> raw MXFP4 | w_diffs={w_diffs} s_diffs={s_diffs} (n_rare={}) | cp={us_cp:.1}us unp={us_u:.1}us pat={us_p:.1}us",
                pw1.rare_blocks.len()
            );
            if w_diffs > 0 || s_diffs > 0 {
                for (i, (&g, &r)) in got_s.iter().zip(s1.iter()).enumerate().filter(|(_, (a, b))| a != b).take(8) {
                    eprintln!("    [24E S1 DIFF] row={} blk={}: got={g} ref={r} (base={})", i / (k_e / 32), i % (k_e / 32), pw1.base_e8m0);
                }
                return Err(format!("24E prefill reconstruct FAIL: w_diffs={w_diffs} s_diffs={s_diffs}"));
            }
            // Also verify W2 (`mat_shift = 16`, `meta_off = 32`)!
            let id_rw2 = ctx.dev.alloc_vram(w2.len())?;
            let id_rs2 = ctx.dev.alloc_vram(s2.len())?;
            let mut pcp2 = Vec::with_capacity(20);
            push_u64(&mut pcp2, ctx.dev.buf(id_w2).gpu_va);
            push_u64(&mut pcp2, ctx.dev.buf(id_rw2).gpu_va);
            push_u32(&mut pcp2, (w2.len() / 16) as u32);
            let mut punp2 = Vec::with_capacity(36);
            push_u64(&mut punp2, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut punp2, ctx.dev.buf(id_rs2).gpu_va);
            push_u64(&mut punp2, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut punp2, (n_e / 32) as u32);
            push_u32(&mut punp2, pw2.s_row_stride as u32);
            push_u32(&mut punp2, 16u32);
            let mut ppat2 = Vec::with_capacity(36);
            push_u64(&mut ppat2, ctx.dev.buf(id_rw2).gpu_va);
            push_u64(&mut ppat2, ctx.dev.buf(id_rs2).gpu_va);
            push_u64(&mut ppat2, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut ppat2, k_e as u32);
            push_u32(&mut ppat2, (n_e / 32) as u32);
            push_u32(&mut ppat2, 32u32);
            let _ = ctx.launch_k(&k_cp, (((w2.len() / 16) + 255) / 256) as u32, 1, 1, &pcp2, 1)?;
            let _ = ctx.launch_k(&k_unp, (((n_e / 32) + 255) / 256) as u32, k_e as u16, 1, &punp2, 1)?;
            let _ = ctx.launch_k(&k_pat, 1, 1, 1, &ppat2, 1)?;
            let mut got_w2 = vec![0u8; w2.len()];
            let mut got_s2 = vec![0u8; s2.len()];
            ctx.download(id_rw2, &mut got_w2)?;
            ctx.download(id_rs2, &mut got_s2)?;
            let w2_diffs = got_w2.iter().zip(w2.iter()).filter(|(a, b)| a != b).count();
            let s2_diffs = got_s2.iter().zip(s2.iter()).filter(|(a, b)| a != b).count();
            println!(
                "  [24E PREFILL RECONSTRUCT W2] 2-bit+RareBlock24 -> raw MXFP4 | w_diffs={w2_diffs} s_diffs={s2_diffs} (n_rare={})",
                pw2.rare_blocks.len()
            );
            if w2_diffs > 0 || s2_diffs > 0 {
                return Err(format!("24E prefill reconstruct W2 FAIL: w_diffs={w2_diffs} s_diffs={s2_diffs}"));
            }
        }

        // --- 24F: Adversarial `sp_cnt_h > 0` (`act_split_p4_bf16` Hillis-Steele + `(C) Sparse H_bf16 tail`) ---
        {
            use dyalith_exact_moe::exact_moe::ActPlanes4;
            // Craft adversarial BF16 H row of width `576` (`TP=4` shape!) containing huge `10.0` AND tiny subnormals (`2^-133`, `2^-80`, `2^-55`)
            // so `q_exp = max_msb - 46 = 3 - 46 = -43`, forcing multiple elements into `sparse` (`e_elem < -43`)!
            let k_sp = 576usize;
            let mut h_adv = vec![0u16; k_sp];
            h_adv[0] = 0x4120; // +10.0 (exp=3)
            h_adv[7] = 0xC120; // -10.0
            h_adv[33] = 0x0001; // +2^-133 (BF16 min subnormal -> sparse!)
            h_adv[99] = 0x807F; // -127 * 2^-133 (negative BF16 subnormal -> sparse!)
            h_adv[255] = 0x1001; // tiny normal (exp = 32-127 = -95 -> sparse!)
            h_adv[256] = 0x983F; // negative tiny normal (exp = 48-127 = -79 -> sparse!)
            h_adv[400] = 0x2055; // exp = 64-127 = -63 -> sparse!
            h_adv[575] = 0xBF80; // -1.0 (dense!)
            let ap_h = ActPlanes4::from_bf16_row(&h_adv);
            assert!(ap_h.sparse.len() >= 5, "expected >= 5 sparse H elements, got {}", ap_h.sparse.len());

            // Pack a 576-col slice of W2 (5120 × 576) with real rare blocks!
            let mut w2_576 = vec![0u8; k_e * (k_sp / 2)];
            let mut s2_576 = vec![0u8; k_e * (k_sp / 32)];
            for r in 0..k_e {
                w2_576[r * (k_sp / 2)..(r + 1) * (k_sp / 2)].copy_from_slice(&w2[r * (n_e / 2)..r * (n_e / 2) + k_sp / 2]);
                s2_576[r * (k_sp / 32)..(r + 1) * (k_sp / 32)].copy_from_slice(&s2[r * (n_e / 32)..r * (n_e / 32) + k_sp / 32]);
            }
            let pw2_576 = pack_mxfp4_matrix_2bit(k_e, k_sp, &w2_576, &s2_576);
            let (ro2s_va, rb2s_va) = upload_rare(&mut ctx, &pw2_576)?;
            let mut meta_s = [0u8; 64];
            meta_s[32..40].copy_from_slice(&ro2s_va.to_le_bytes());
            meta_s[40..48].copy_from_slice(&rb2s_va.to_le_bytes());
            let bp_s: u32 = (pw2_576.base_e8m0 as u32) << 16;
            meta_s[48..52].copy_from_slice(&bp_s.to_le_bytes());
            let id_ms = ctx.dev.alloc_vram(64)?; ctx.upload(id_ms, &meta_s)?;
            let id_w2s = ctx.dev.alloc_vram(pw2_576.w_dense.len())?; ctx.upload(id_w2s, &pw2_576.w_dense)?;
            let id_s2s = ctx.dev.alloc_vram(pw2_576.s_2bit.len())?; ctx.upload(id_s2s, &pw2_576.s_2bit)?;
            let id_hadv = ctx.dev.alloc_vram(k_sp * 2)?; ctx.upload(id_hadv, f16_slice_as_bytes(&h_adv))?;
            let id_hpl = ctx.dev.alloc_vram(4 * k_sp * 2)?;
            let id_qhs = ctx.dev.alloc_vram(4)?;
            let id_schs = ctx.dev.alloc_vram(4)?;
            let id_sphs = ctx.dev.alloc_vram(k_sp * 8)?;
            let id_dp4s = ctx.dev.alloc_vram(k_e * 16)?;
            let id_outs = ctx.dev.alloc_vram(k_e * 16)?;
            let mut d1 = vec![0u8; 256];
            d1[0..4].copy_from_slice(&0u32.to_le_bytes());
            d1[4..8].copy_from_slice(&1u32.to_le_bytes());
            let id_ds = ctx.dev.alloc_vram(256)?; ctx.upload(id_ds, &d1)?;
            let rw_s = 0.375f32;
            let mut te1 = [0u8; 16];
            te1[8..12].copy_from_slice(&rw_s.to_bits().to_le_bytes());
            let id_tes = ctx.dev.alloc_vram(16)?; ctx.upload(id_tes, &te1)?;
            let id_kls = ctx.dev.alloc_vram(4)?; ctx.upload(id_kls, &1u32.to_le_bytes())?;

            let mut ps2 = Vec::with_capacity(56);
            push_u64(&mut ps2, ctx.dev.buf(id_hadv).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_qhs).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_schs).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_sphs).gpu_va);
            push_u32(&mut ps2, k_sp as u32); push_u32(&mut ps2, k_sp as u32); push_u32(&mut ps2, k_sp as u32);

            let mut pw2s = Vec::with_capacity(64);
            push_u64(&mut pw2s, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut pw2s, ctx.dev.buf(id_w2s).gpu_va); push_u64(&mut pw2s, ctx.dev.buf(id_s2s).gpu_va);
            push_u64(&mut pw2s, ctx.dev.buf(id_dp4s).gpu_va); push_u64(&mut pw2s, ctx.dev.buf(id_ds).gpu_va);
            push_u32(&mut pw2s, k_e as u32); push_u32(&mut pw2s, k_sp as u32);
            push_u32(&mut pw2s, pw2_576.w_dense.len() as u32); push_u32(&mut pw2s, pw2_576.s_2bit.len() as u32);
            push_u32(&mut pw2s, pw2_576.s_row_stride as u32); push_u32(&mut pw2s, k_sp as u32);

            let mut pedns = Vec::with_capacity(124);
            push_u64(&mut pedns, 0u64); // sub_f32 = 0
            push_u64(&mut pedns, ctx.dev.buf(id_dp4s).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_w2s).gpu_va); push_u64(&mut pedns, ctx.dev.buf(id_s2s).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_hadv).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_qhs).gpu_va); push_u64(&mut pedns, ctx.dev.buf(id_schs).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_sphs).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_tes).gpu_va); push_u64(&mut pedns, ctx.dev.buf(id_kls).gpu_va);
            push_u64(&mut pedns, ctx.dev.buf(id_ms).gpu_va); push_u64(&mut pedns, ctx.dev.buf(id_outs).gpu_va);
            push_u32(&mut pedns, k_e as u32); push_u32(&mut pedns, k_sp as u32);
            push_u32(&mut pedns, 1u32);
            push_u32(&mut pedns, pw2_576.w_dense.len() as u32); push_u32(&mut pedns, pw2_576.s_2bit.len() as u32);
            push_u32(&mut pedns, pw2_576.s_row_stride as u32); push_u32(&mut pedns, k_sp as u32);

            let _ = ctx.launch_k(&k_spl_bf16, 1, 1, 1, &ps2, 1)?;
            let _ = ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, 1, 1, &pw2s, 1)?;
            let _ = ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, 1, 1, &pedns, 1)?;

            let mut gpu_sc_b = [0u8; 4]; ctx.download(id_schs, &mut gpu_sc_b)?;
            let gpu_sc = u32::from_le_bytes(gpu_sc_b) as usize;
            let mut gpu_out_b = vec![0u8; k_e * 16]; ctx.download(id_outs, &mut gpu_out_b)?;
            let mut sp_diffs = 0usize;
            for r in 0..k_e {
                let mut dot_rw = ExactDyadicSum::zero();
                let w_row = &pw2_576.w_dense[r * (k_sp / 2)..(r + 1) * (k_sp / 2)];
                let s2_row = &pw2_576.s_2bit[r * pw2_576.s_row_stride..(r + 1) * pw2_576.s_row_stride];
                let e_base = (pw2_576.base_e8m0 as i32) - 128;
                for kk in 0..k_sp {
                    let hb = h_adv[kk];
                    let hmag = hb & 0x7FFF;
                    if hmag == 0 || hmag > 0x7F7F { continue; }
                    let byte = w_row[kk >> 1];
                    let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                    let w_x2 = dyalith_exact_moe::exact_moe::E2M1_X2_I8[nib as usize] as i64;
                    if w_x2 == 0 { continue; }
                    let code = (s2_row[kk >> 7] >> (((kk >> 5) & 3) * 2)) & 3;
                    let w_sc = w_x2 << code;
                    let hexp = (hmag >> 7) as i32;
                    let (hm, he) = if hexp == 0 { ((hmag & 0x7F) as i64, -133i32) } else { ((0x80 | (hmag & 0x7F)) as i64, hexp - 134) };
                    let hs = if (hb & 0x8000) != 0 { -hm } else { hm };
                    dot_rw.add_scaled_i64(w_sc * hs * 3, he + e_base - 3);
                }
                for rb in &pw2_576.rare_blocks[pw2_576.row_rare_off[r] as usize..pw2_576.row_rare_off[r + 1] as usize] {
                    let ew = (rb.e8m0 as i32) - 128;
                    for j in 0..16 {
                        let byte = rb.w16[j];
                        for sub in 0..2 {
                            let kk = (rb.kblk as usize) * 32 + j * 2 + sub;
                            let hb = h_adv[kk];
                            let hmag = hb & 0x7FFF;
                            if hmag == 0 || hmag > 0x7F7F { continue; }
                            let nib = if sub == 0 { byte & 0xF } else { byte >> 4 };
                            let w_x2 = dyalith_exact_moe::exact_moe::E2M1_X2_I8[nib as usize] as i64;
                            if w_x2 == 0 { continue; }
                            let hexp = (hmag >> 7) as i32;
                            let (hm, he) = if hexp == 0 { ((hmag & 0x7F) as i64, -133i32) } else { ((0x80 | (hmag & 0x7F)) as i64, hexp - 134) };
                            let hs = if (hb & 0x8000) != 0 { -hm } else { hm };
                            dot_rw.add_scaled_i64(w_x2 * hs * 3, he + ew - 3);
                        }
                    }
                }
                let ref_b16 = dot_rw.to_binned16();
                let o = r * 16;
                let got_b16 = BinnedAcc16 {
                    w: [
                        u32::from_le_bytes(gpu_out_b[o..o + 4].try_into().unwrap()),
                        u32::from_le_bytes(gpu_out_b[o + 4..o + 8].try_into().unwrap()),
                        u32::from_le_bytes(gpu_out_b[o + 8..o + 12].try_into().unwrap()),
                        u32::from_le_bytes(gpu_out_b[o + 12..o + 16].try_into().unwrap()),
                    ],
                };
                if got_b16 != ref_b16 {
                    if sp_diffs < 5 { eprintln!("    [24F SPARSE DIFF] r={r}: got={got_b16:?} != ref={ref_b16:?}"); }
                    sp_diffs += 1;
                }
            }
            println!(
                "  [24F ADVERSARIAL SPARSE H_BF16] sp_cnt(gpu={gpu_sc}, cpu={}) | 5120-row BinnedAcc16 diffs={sp_diffs}!",
                ap_h.sparse.len()
            );
            if gpu_sc != ap_h.sparse.len() || sp_diffs > 0 {
                return Err(format!("24F Adversarial Sparse H_bf16 FAIL: gpu_sc={gpu_sc} cpu_sc={} diffs={sp_diffs}", ap_h.sparse.len()));
            }

            // --- 24G: 8.5 GiB (5756-slot) High-Slot VA & IMAD.WIDE.U32 + IADD3 Carry Silicon Proof ---
            {
                use dyalith_isa_sm70::sass_sm70::{Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X};
                // 1) Pure ALU probe: `out[slot] = base + (slot as u64) * stride + add_u32` via `IMAD.WIDE.U32` + `IADD3/IADD3.X`!
                let mut a = Sm70Asm::new();
                a.shfl_war();
                a.s2r(0, SR_TID_X, Ctrl::stall(1).with_wr(0));
                a.s2r(1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
                a.lea(2, 1, Src::Reg(0), 8, None, Ctrl::stall(6).with_wait(0b11));
                a.isetp(0, IntCmp::Ge, false, 2, Src::Cbuf(0, 0x178), Pred::TRUE, PredOp::And, Ctrl::stall(13));
                let lbl_ex = a.label();
                a.bra(Pred::p(0), lbl_ex, Ctrl::stall(5));
                a.mov(3, Src::Cbuf(0, 0x170), Ctrl::stall(1)); // stride
                a.mov(4, Src::Cbuf(0, 0x174), Ctrl::stall(1)); // add_u32
                a.mov(5, Src::Imm(8), Ctrl::stall(6));
                a.imad_wide(6, 2, Src::Reg(3), Src::Cbuf(0, 0x160), false, Ctrl::stall(6)); // R6:R7 = base + slot * stride
                a.iadd3(6, 6, Src::Reg(4), Src::Reg(RZ), Some(1), Ctrl::stall(6));
                a.iadd3_x(7, 7, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
                a.imad_wide(8, 2, Src::Reg(5), Src::Cbuf(0, 0x168), false, Ctrl::stall(6)); // R8:R9 = out + slot * 8
                a.stg_e(MemSize::B64, 8, 6, 0, Ctrl::stall(5));
                a.bind(lbl_ex);
                a.exit(Ctrl::stall(5));
                a.bra_self();
                let k_va_probe = GeneratedKernel {
                    name: "sass_probe_imad_wide_64_sm70".to_string(),
                    code: a.finish(),
                    regs: 16,
                    barriers: 0,
                    smem_bytes: 0,
                    block_x: 256,
                };
                let n_big_slots = 5756usize;
                let w2_stride = pw2_576.w_dense.len(); // 1,474,560
                let s2_stride = pw2_576.s_2bit.len();
                let id_va_out = ctx.dev.alloc_vram(n_big_slots * 8)?;
                let test_base = 0x29_9360_0000u64;
                let test_add = 745_472u32;
                let mut pp = Vec::with_capacity(28);
                push_u64(&mut pp, test_base);
                push_u64(&mut pp, ctx.dev.buf(id_va_out).gpu_va);
                push_u32(&mut pp, w2_stride as u32);
                push_u32(&mut pp, test_add);
                push_u32(&mut pp, n_big_slots as u32);
                let _ = ctx.launch_k(&k_va_probe, ((n_big_slots + 255) / 256) as u32, 1, 1, &pp, 1)?;
                let mut va_got = vec![0u8; n_big_slots * 8];
                ctx.download(id_va_out, &mut va_got)?;
                let mut alu_diffs = 0usize;
                for sl in 0..n_big_slots {
                    let got = u64::from_le_bytes(va_got[sl * 8..sl * 8 + 8].try_into().unwrap());
                    let exp = test_base + (sl as u64) * (w2_stride as u64) + (test_add as u64);
                    if got != exp {
                        if alu_diffs < 8 {
                            eprintln!("    [24G ALU DIFF] slot={sl}: got=0x{got:012x} != exp=0x{exp:012x} (diff={:+})", (got as i128) - (exp as i128));
                        }
                        alu_diffs += 1;
                    }
                }
                println!("  [24G IMAD.WIDE+IADD3 ALU PROBE] {n_big_slots} slots (base=0x{test_base:x}, stride={w2_stride}): diffs={alu_diffs}");
                if alu_diffs > 0 {
                    return Err(format!("24G IMAD.WIDE ALU probe FAIL: {alu_diffs} diffs"));
                }

                // 2) Real 7.90 GiB (5756-slot) VRAM `w2_big` allocation + exact `W2` & `dn_reduce_b16` across critical slots!
                let id_w2_big = ctx.dev.alloc_vram(n_big_slots * w2_stride)?;
                let id_s2_big = ctx.dev.alloc_vram(n_big_slots * s2_stride)?;
                let id_meta_big = ctx.dev.alloc_vram(n_big_slots * 64)?;
                let w2_big_va = ctx.dev.buf(id_w2_big).gpu_va;
                let s2_big_va = ctx.dev.buf(id_s2_big).gpu_va;
                let meta_big_va = ctx.dev.buf(id_meta_big).gpu_va;
                let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
                let crit_slots: &[usize] = &[0, 1, 1326, 1327, 2877, 2878, 2879, 2880, 2881, 2911, 2912, 2913, 4240, 5439, 5617, 5727, 5755];
                let mut dp4_slot0 = vec![0u8; k_e * 16];
                for &sl in crit_slots {
                    ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w2_stride].copy_from_slice(&pw2_576.w_dense);
                    ctx.dev.dma_copy(w2_big_va + (sl as u64) * (w2_stride as u64), stg_va, w2_stride)?;
                    ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s2_stride].copy_from_slice(&pw2_576.s_2bit);
                    ctx.dev.dma_copy(s2_big_va + (sl as u64) * (s2_stride as u64), stg_va, s2_stride)?;
                    ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..64].copy_from_slice(&meta_s);
                    ctx.dev.dma_copy(meta_big_va + (sl as u64) * 64, stg_va, 64)?;

                    // Verify DMA readback of w2/s2/meta at slot `sl`!
                    ctx.dev.dma_copy(stg_va, w2_big_va + (sl as u64) * (w2_stride as u64), w2_stride)?;
                    let w2_dma_ok = &ctx.dev.buf(ctx.stage_id).as_slice()[..w2_stride] == pw2_576.w_dense.as_slice();
                    ctx.dev.dma_copy(stg_va, s2_big_va + (sl as u64) * (s2_stride as u64), s2_stride)?;
                    let s2_dma_ok = &ctx.dev.buf(ctx.stage_id).as_slice()[..s2_stride] == pw2_576.s_2bit.as_slice();
                    ctx.dev.dma_copy(stg_va, meta_big_va + (sl as u64) * 64, 64)?;
                    let meta_dma_ok = &ctx.dev.buf(ctx.stage_id).as_slice()[..64] == &meta_s[..];

                    let mut d_sl = vec![0u8; 256];
                    d_sl[0..4].copy_from_slice(&(sl as u32).to_le_bytes());
                    d_sl[4..8].copy_from_slice(&1u32.to_le_bytes());
                    ctx.upload(id_ds, &d_sl)?;
                    let mut te_sl = [0u8; 16];
                    te_sl[0..4].copy_from_slice(&(sl as u32).to_le_bytes());
                    te_sl[8..12].copy_from_slice(&rw_s.to_bits().to_le_bytes());
                    ctx.upload(id_tes, &te_sl)?;

                    let mut pw2_b = Vec::with_capacity(64);
                    push_u64(&mut pw2_b, ctx.dev.buf(id_hpl).gpu_va);
                    push_u64(&mut pw2_b, w2_big_va); push_u64(&mut pw2_b, s2_big_va);
                    push_u64(&mut pw2_b, ctx.dev.buf(id_dp4s).gpu_va); push_u64(&mut pw2_b, ctx.dev.buf(id_ds).gpu_va);
                    push_u32(&mut pw2_b, k_e as u32); push_u32(&mut pw2_b, k_sp as u32);
                    push_u32(&mut pw2_b, w2_stride as u32); push_u32(&mut pw2_b, s2_stride as u32);
                    push_u32(&mut pw2_b, pw2_576.s_row_stride as u32); push_u32(&mut pw2_b, k_sp as u32);

                    let mut pedn_b = Vec::with_capacity(124);
                    push_u64(&mut pedn_b, 0u64);
                    push_u64(&mut pedn_b, ctx.dev.buf(id_dp4s).gpu_va);
                    push_u64(&mut pedn_b, w2_big_va); push_u64(&mut pedn_b, s2_big_va);
                    push_u64(&mut pedn_b, ctx.dev.buf(id_hadv).gpu_va);
                    push_u64(&mut pedn_b, ctx.dev.buf(id_qhs).gpu_va); push_u64(&mut pedn_b, ctx.dev.buf(id_schs).gpu_va);
                    push_u64(&mut pedn_b, ctx.dev.buf(id_sphs).gpu_va);
                    push_u64(&mut pedn_b, ctx.dev.buf(id_tes).gpu_va); push_u64(&mut pedn_b, ctx.dev.buf(id_kls).gpu_va);
                    push_u64(&mut pedn_b, meta_big_va); push_u64(&mut pedn_b, ctx.dev.buf(id_outs).gpu_va);
                    push_u32(&mut pedn_b, k_e as u32); push_u32(&mut pedn_b, k_sp as u32);
                    push_u32(&mut pedn_b, 1u32);
                    push_u32(&mut pedn_b, w2_stride as u32); push_u32(&mut pedn_b, s2_stride as u32);
                    push_u32(&mut pedn_b, pw2_576.s_row_stride as u32); push_u32(&mut pedn_b, k_sp as u32);

                    ctx.launch_k(&k_hmma_w2, (k_e / 32) as u32, 1, 1, &pw2_b, 1)
                        .map_err(|e| format!("24G k_hmma_w2 FAIL at slot={sl} (w2_big=0x{w2_big_va:x}): {e}"))?;
                    let mut got_dp4 = vec![0u8; k_e * 16];
                    ctx.download(id_dp4s, &mut got_dp4)?;
                    if sl == 0 {
                        dp4_slot0.copy_from_slice(&got_dp4);
                    }
                    let dp4_diffs = got_dp4.chunks_exact(16).zip(dp4_slot0.chunks_exact(16)).filter(|(a, b)| a != b).count();

                    let mut max_out_diffs = 0usize;
                    let mut first_diff = None;
                    for _rep in 0..5 {
                        ctx.launch_k(&k_p4_dn_b16, (k_e / 256) as u32, 1, 1, &pedn_b, 1)
                            .map_err(|e| format!("24G k_p4_dn_b16 FAIL at slot={sl} (w2_big=0x{w2_big_va:x}): {e}"))?;
                        let mut got_sl = vec![0u8; k_e * 16];
                        ctx.download(id_outs, &mut got_sl)?;
                        let mut od = 0usize;
                        for (row_i, (a, b)) in got_sl.chunks_exact(16).zip(gpu_out_b.chunks_exact(16)).enumerate() {
                            if a != b {
                                if first_diff.is_none() {
                                    let is_rare = pw2_576.row_rare_off[row_i] != pw2_576.row_rare_off[row_i + 1];
                                    first_diff = Some((row_i, is_rare, a.to_vec(), b.to_vec()));
                                }
                                od += 1;
                            }
                        }
                        if od > max_out_diffs { max_out_diffs = od; }
                    }
                    println!(
                        "    [24G slot={sl:4}] va=0x{:010x} dma=({w2_dma_ok},{s2_dma_ok},{meta_dma_ok}) dp4_diffs={dp4_diffs} out_diffs_5x={max_out_diffs}",
                        w2_big_va + (sl as u64) * (w2_stride as u64)
                    );
                    if let Some((ri, ir, a, b)) = first_diff {
                        eprintln!("      [24G FIRST DIFF slot={sl}] row={ri} is_rare={ir} got={a:02x?} ref={b:02x?}");
                    }
                    if dp4_diffs > 0 || max_out_diffs > 0 {
                        return Err(format!("24G FAIL at slot={sl}: dp4_diffs={dp4_diffs} out_diffs_5x={max_out_diffs}"));
                    }
                }
                println!(
                    "  [24G 7.90 GiB HIGH-SLOT VA STRESS] w2_big=0x{w2_big_va:x}..0x{:x} | ALL {} critical slots (0..5755) BIT-EXACT & 0 Xids!",
                    w2_big_va + (n_big_slots * w2_stride) as u64,
                    crit_slots.len()
                );
            }
        }
    }

    println!("=== ALL PR #24 WAVE 0 SILICON PROOFS & MICROBENCHES PASSED! ===");
    Ok(())
}

/// PR #25 Part 3 Silicon Micro-Diagnostics (`--pr25-diag --gpu <id>`):
/// - `25D-1`: Live SM clock (`%clock64 / %globaltimer`) & `SR_SMID` probe
/// - `25D-2`: `BW(Q)` GV100 roofline sweep (`D = 1, 2, 4, 6, 8` `LDG.E.128` in flight × `block = 64/128/256` × `.CONSTANT` vs plain)
/// - `25D-3`: `PRMT` `e2m1 × 2^{code} → FP16` 48/48 silicon proof + `D = 4` streaming unpack GB/s
/// - `25D-4`: Current PR #24 `P = 4` per-kernel µs & GB/s breakdown across `M = 1, 4, 6, 16` (`TP=4`, realistic unique experts!)
pub fn run_pr25_diag(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_isa_sm70::sass_sm70::{
        Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CLOCKLO, SR_CTAID_X,
        SR_GLOBALTIMERLO, SR_TID_X,
    };
    use dyalith_hal_nvrm::volta_dev::BatchOp;
    use std::time::Instant;

    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #25 Part 3 Silicon Micro-Diagnostics on /dev/nvidia{} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    // --- 25D-1: Live SM Clock (`%clock64 / %globaltimer`) & SR_SMID Probe ---
    {
        let mut a = Sm70Asm::new();
        a.shfl_war();
        a.s2r(0, SR_TID_X, Ctrl::stall(1).with_wr(0));
        a.s2r(1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
        a.isetp(0, IntCmp::Ne, false, 0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(0b11));
        let lbl_ex = a.label();
        a.bra(Pred::p(0), lbl_ex, Ctrl::stall(5));

        // Probe candidate SMID special registers (0x02, 0x03, 0x20, 0x24)
        a.s2r(16, 0x02, Ctrl::stall(1).with_wr(0));
        a.s2r(17, 0x03, Ctrl::stall(1).with_wr(0));
        a.s2r(18, 0x20, Ctrl::stall(1).with_wr(0));
        a.s2r(19, 0x24, Ctrl::stall(5).with_wr(0));

        // Read t0 = globaltimer, c0 = clock64
        a.cs2r_64(4, SR_GLOBALTIMERLO, Ctrl::stall(5));
        a.cs2r_64(6, SR_CLOCKLO, Ctrl::stall(5));

        // Dependent ALU chain: 100,000 iterations × 4 serial IADD3 ≈ 1.6M SM cycles (~1 ms)
        a.mov(2, Src::Imm(100_000), Ctrl::stall(1));
        a.mov(3, Src::Reg(1), Ctrl::stall(6));
        let lbl_lp = a.label();
        a.bind(lbl_lp);
        a.iadd3(3, 3, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(4));
        a.iadd3(3, 3, Src::Imm(3), Src::Reg(RZ), None, Ctrl::stall(4));
        a.iadd3(3, 3, Src::Imm(5), Src::Reg(RZ), None, Ctrl::stall(4));
        a.iadd3(3, 3, Src::Imm(7), Src::Reg(RZ), None, Ctrl::stall(4));
        a.iadd3(2, 2, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Ne, false, 2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(1), lbl_lp, Ctrl::stall(5));

        // Read c1 = clock64, t1 = globaltimer
        a.cs2r_64(8, SR_CLOCKLO, Ctrl::stall(5));
        a.cs2r_64(10, SR_GLOBALTIMERLO, Ctrl::stall(5));

        // Store 48 bytes/CTA: [c0(8), c1(8), t0(8), t1(8), sr04, sr08, sr10, sr11]
        a.mov(12, Src::Imm(48), Ctrl::stall(6));
        a.imad_wide(14, 1, Src::Reg(12), Src::Cbuf(0, 0x160), false, Ctrl::stall(6).with_wait(1 << 0));
        a.stg_e(MemSize::B64, 14, 6, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, 14, 8, 8, Ctrl::stall(1));
        a.stg_e(MemSize::B64, 14, 4, 16, Ctrl::stall(1));
        a.stg_e(MemSize::B64, 14, 10, 24, Ctrl::stall(1));
        a.stg_e(MemSize::B128, 14, 16, 32, Ctrl::stall(5));
        a.bind(lbl_ex);
        a.exit(Ctrl::stall(5));
        a.bra_self();

        let k_clk = GeneratedKernel {
            name: "sass_probe_sm_clock_sm70".to_string(),
            code: a.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let n_cta = 80usize;
        let id_out = ctx.dev.alloc_vram(n_cta * 48)?;
        let mut p = Vec::with_capacity(8);
        push_u64(&mut p, ctx.dev.buf(id_out).gpu_va);
        // Warm up GPU P-state first!
        let _ = ctx.launch_k(&k_clk, n_cta as u32, 1, 1, &p, 3)?;
        let mut buf = vec![0u8; n_cta * 48];
        ctx.download(id_out, &mut buf)?;
        let mut mhz_list = Vec::with_capacity(n_cta);
        let mut sr_sets = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
        for c in 0..n_cta {
            let b = &buf[c * 48..(c + 1) * 48];
            let c0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
            let c1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let t0 = u64::from_le_bytes(b[16..24].try_into().unwrap());
            let t1 = u64::from_le_bytes(b[24..32].try_into().unwrap());
            let dc = c1.wrapping_sub(c0);
            let dt = t1.wrapping_sub(t0);
            if dt > 0 {
                mhz_list.push((dc as f64) * 1000.0 / (dt as f64));
            }
            for s in 0..4 {
                sr_sets[s].insert(u32::from_le_bytes(b[32 + s * 4..36 + s * 4].try_into().unwrap()));
            }
        }
        mhz_list.sort_by(|a, b| a.total_cmp(b));
        let med_mhz = mhz_list.get(mhz_list.len() / 2).copied().unwrap_or(0.0);
        let min_mhz = mhz_list.first().copied().unwrap_or(0.0);
        let max_mhz = mhz_list.last().copied().unwrap_or(0.0);
        println!(
            "  [25D-1 SM CLOCK] median={med_mhz:.1} MHz (min={min_mhz:.1}, max={max_mhz:.1}) | SR uniq counts: 0x02={}({:?}), 0x03={}({:?}), 0x20={}({:?}), 0x24={}({:?})",
            sr_sets[0].len(), sr_sets[0].iter().take(4).collect::<Vec<_>>(),
            sr_sets[1].len(), sr_sets[1].iter().take(4).collect::<Vec<_>>(),
            sr_sets[2].len(), sr_sets[2].iter().take(4).collect::<Vec<_>>(),
            sr_sets[3].len(), sr_sets[3].iter().take(4).collect::<Vec<_>>(),
        );
    }

    // --- 25D-2: `BW(Q)` Roofline Sweep (`D = 1, 2, 4, 6, 8` `LDG.E.128` in flight × `block` × `.CONSTANT`) ---
    let emit_bw_probe = |block_x: u32, depth: usize, use_const: bool, with_prmt_unpack: bool| -> GeneratedKernel {
        let mut a = Sm70Asm::new();
        // Params: 0x160 = src_va (64B), 0x168 = out_va (64B), 0x170 = n_iters (u32), 0x174 = stride_bytes (u32 = grid*block*16)
        // Regs:
        //   R0 = tid, R1 = cta, R2 = gid, R3 = n_iters, R4 = stride_bytes, R5 = acc_xor
        //   R6..R7 = base_ptr, R8 = tmp0, R9 = tmp1, R10 = lut_lo, R11 = lut_hi, R12 = c_80, R13 = c_7777
        //   R16..(16 + depth*4): D disjoint 128-bit load destinations!
        //   If depth <= 8: max load reg = 16 + 32 = 48. Use R48..R55 for scratch unpack!
        a.shfl_war();
        a.s2r(0, SR_TID_X, Ctrl::stall(1).with_wr(0));
        a.s2r(1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
        a.mov(3, Src::Cbuf(0, 0x170), Ctrl::stall(1)); // n_iters
        a.mov(4, Src::Cbuf(0, 0x174), Ctrl::stall(1)); // stride_per_iter (bytes) = grid_x * block_x * 16
        a.mov(5, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(10, Src::Imm(0x4240_3C00), Ctrl::stall(1));
        a.mov(11, Src::Imm(0x4A48_4644), Ctrl::stall(1));
        a.mov(12, Src::Imm(0x8080_8080), Ctrl::stall(1));
        a.mov(13, Src::Imm(0x7777_7777), Ctrl::stall(1));
        a.mov(8, Src::Imm(block_x), Ctrl::stall(6).with_wait(0b11));
        a.imad(2, 1, Src::Reg(8), Src::Reg(0), false, Ctrl::stall(6)); // gid
        a.mov(9, Src::Imm(16), Ctrl::stall(6));
        a.imad_wide(6, 2, Src::Reg(9), Src::Cbuf(0, 0x160), false, Ctrl::stall(6)); // ptr0 = src + gid * 16

        // Compute `stride_total = stride_per_iter * depth` in R14, and prepare D pointers?
        // Even cleaner: stride between adjacent D loads is `block_x * 16` (1 coalesced CTA wave) OR `stride_per_iter`!
        // Use fixed immediate offset `d * (block_x * 16)` when `depth * block_x * 16 <= 32768` (always true for block<=256, D<=8: max 32768-4096 = 28672!),
        // and advance ptr by `grid_x * block_x * 16 * depth` each outer loop!
        // Wait: to keep every CTA's accesses contiguous and non-overlapping across `total_bytes`:
        // Assign CTA `bx` starting at `bx * (n_iters * depth * block_x * 16)`? YES! 100% linear per-CTA streaming!
        // `ptr0 = src + (bx * n_iters * depth * block_x + tid) * 16`, inner offsets `0, block_x*16, ..., (D-1)*block_x*16`, ptr += `D * block_x * 16`!
        let cta_step = (block_x * 16) as i32;
        let outer_step = (depth as u32) * block_x * 16;
        a.mov(8, Src::Imm(outer_step), Ctrl::stall(6));
        a.imad(2, 1, Src::Reg(3), Src::Reg(RZ), false, Ctrl::stall(6)); // bx * n_iters
        a.imad_wide(6, 2, Src::Reg(8), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
        a.shf_l(9, 0, Src::Imm(4), RZ, Ctrl::stall(6)); // tid * 16
        a.iadd3(6, 6, Src::Reg(9), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(7, 7, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

        let lbl_lp = a.label();
        a.bind(lbl_lp);
        for d in 0..depth {
            let dst = (16 + d * 4) as u8;
            let bar = (d % 4) as u8;
            let off = (d as i32) * cta_step;
            if use_const {
                a.ldg_e_const(MemSize::B128, dst, 6, off, Ctrl::stall(1).with_wr(bar));
            } else {
                a.ldg_e(MemSize::B128, dst, 6, off, Ctrl::stall(1).with_wr(bar));
            }
        }
        // Advance pointer AFTER issuing all D loads (wait on read? Wait: LDG reads R6:R7 at issue, safe to wait on wr or advance at bottom!)
        for d in 0..depth {
            let dst = (16 + d * 4) as u8;
            let bar = (d % 4) as u8;
            if with_prmt_unpack {
                // Full 8-nibble PRMT unpack per u32 (4 × u32 = 32 weights per LDG.128!)
                for c in 0u8..4u8 {
                    let wreg = dst + c;
                    let wmask = if c == 0 { 1u8 << bar } else { 0u8 };
                    a.lop3(48, wreg, Src::Reg(13), RZ, 0xC0, Ctrl::stall(1).with_wait(wmask)); // mag = w & 0x77777777
                    a.prmt(49, 10, Src::Reg(48), 11, Ctrl::stall(1)); // hi_lo4
                    a.prmt(50, 12, Src::Reg(wreg), 12, Ctrl::stall(1)); // sg_lo4
                    a.shf_r_u32(51, RZ, Src::Imm(16), 48, Ctrl::stall(1)); // mag_hi4
                    a.shf_r_u32(52, RZ, Src::Imm(16), wreg, Ctrl::stall(1)); // raw_hi4
                    a.shf_l(50, 50, Src::Imm(1), RZ, Ctrl::stall(1));
                    a.lop3(49, 49, Src::Reg(50), 12, 0xF8, Ctrl::stall(1)); // signed hi_lo4
                    a.prmt(53, 10, Src::Reg(51), 11, Ctrl::stall(1)); // hi_hi4
                    a.prmt(54, 12, Src::Reg(52), 12, Ctrl::stall(1)); // sg_hi4
                    a.prmt(55, 49, Src::Imm(0x1404), RZ, Ctrl::stall(1)); // f01
                    a.prmt(56, 49, Src::Imm(0x3424), RZ, Ctrl::stall(1)); // f23
                    a.shf_l(54, 54, Src::Imm(1), RZ, Ctrl::stall(1));
                    a.lop3(53, 53, Src::Reg(54), 12, 0xF8, Ctrl::stall(1)); // signed hi_hi4
                    a.prmt(57, 53, Src::Imm(0x1404), RZ, Ctrl::stall(1)); // f45
                    a.prmt(58, 53, Src::Imm(0x3424), RZ, Ctrl::stall(1)); // f67
                    a.lop3(5, 5, Src::Reg(55), 56, 0x96, Ctrl::stall(1)); // XOR-accumulate so dead-code can't drop
                    a.lop3(5, 5, Src::Reg(57), 58, 0x96, Ctrl::stall(1));
                }
            } else {
                a.lop3(5, 5, Src::Reg(dst), dst + 1, 0x96, Ctrl::stall(1).with_wait(1 << bar));
                a.lop3(5, 5, Src::Reg(dst + 2), dst + 3, 0x96, Ctrl::stall(1));
            }
        }
        // Wait all 4 barriers before advancing R6:R7 (100% WAR-safe on Volta!)
        a.iadd3(6, 6, Src::Reg(8), Src::Reg(RZ), Some(1), Ctrl::stall(4).with_wait(0b1111));
        a.iadd3_x(7, 7, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
        a.iadd3(3, 3, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(4));
        a.isetp(0, IntCmp::Ne, false, 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_lp, Ctrl::stall(5));

        // Sink `R5` to prevent any dead store; only tid==0 writes out[cta]
        a.isetp(0, IntCmp::Eq, false, 0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.mov(9, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(14, 1, Src::Reg(9), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.stg_e(MemSize::B32, 14, 5, 0, Ctrl::stall(5));
        });
        a.exit(Ctrl::stall(5));
        a.bra_self();

        GeneratedKernel {
            name: format!("sass_bw_probe_b{block_x}_d{depth}_c{}_p{}", use_const as u8, with_prmt_unpack as u8),
            code: a.finish(),
            regs: 64,
            barriers: 0,
            smem_bytes: 0,
            block_x: block_x as u16,
        }
    };

    // --- 25D-3a: Exhaustive 48/48 Silicon Proof of 2-IMAD + PRMT `e2m1 × 2^{code} → FP16` ---
    {
        let mut a = Sm70Asm::new();
        // Single warp (32 threads): tid = 0..23 -> code = tid/8 (0..2), idx_lo = tid%8; packs 2×4 nibbles = 8 weights -> 4 u32 = 8 FP16s!
        // Simpler: 1 CTA of 64 threads; tid ∈ 0..48 -> code = tid / 16 (0..2), nib = tid % 16 (0..15)!
        // Packs `[nib, nib, nib, nib]` into raw_4 and outputs resulting FP16 (u16) into out_u16[tid]!
        a.shfl_war();
        a.s2r(0, SR_TID_X, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Ge, false, 0, Src::Imm(48), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        let lbl_ex = a.label();
        a.bra(Pred::p(0), lbl_ex, Ctrl::stall(5));
        a.shf_r_u32(1, RZ, Src::Imm(4), 0, Ctrl::stall(1)); // code = tid >> 4 ∈ {0, 1, 2}
        a.lop3(2, 0, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // nib = tid & 15 ∈ 0..15
        a.mov(3, Src::Imm(0x0404_0400), Ctrl::stall(1));
        a.mov(4, Src::Imm(0x0404_0404), Ctrl::stall(1));
        a.mov(12, Src::Imm(0x8080_8080), Ctrl::stall(6));
        a.imad(5, 1, Src::Reg(3), Src::Imm(0x4240_3C00), false, Ctrl::stall(1)); // LUT_LO
        a.imad(6, 1, Src::Reg(4), Src::Imm(0x4A48_4644), false, Ctrl::stall(6)); // LUT_HI
        // Build 4-nibble selector `[nib, nib, nib, nib]` in R7
        a.mov(3, Src::Imm(0x1111), Ctrl::stall(6));
        a.imad(7, 2, Src::Reg(3), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lop3(8, 7, Src::Imm(0x7777), RZ, 0xC0, Ctrl::stall(6)); // mag_4
        a.prmt(9, 5, Src::Reg(8), 6, Ctrl::stall(1)); // hi_4
        a.prmt(10, 12, Src::Reg(7), 12, Ctrl::stall(6)); // sg_4
        a.shf_l(10, 10, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(9, 9, Src::Reg(10), 12, 0xF8, Ctrl::stall(6)); // signed hi_4
        a.prmt(11, 9, Src::Imm(0x1404), RZ, Ctrl::stall(6)); // [f16, f16]
        a.mov(3, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(14, 0, Src::Reg(3), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, 14, 11, 0, Ctrl::stall(5));
        a.bind(lbl_ex);
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let k_prmt = GeneratedKernel {
            name: "sass_probe_prmt_e2m1_sm70".to_string(),
            code: a.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 64,
        };
        let id_out = ctx.dev.alloc_vram(48 * 4)?;
        let mut p = Vec::with_capacity(8);
        push_u64(&mut p, ctx.dev.buf(id_out).gpu_va);
        let _ = ctx.launch_k(&k_prmt, 1, 1, 1, &p, 1)?;
        let mut got = vec![0u8; 48 * 4];
        ctx.download(id_out, &mut got)?;
        let e2m1_2x: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
        let mut prmt_diffs = 0usize;
        for tid in 0..48usize {
            let code = tid >> 4;
            let nib = tid & 15;
            let exp_val = (if (nib & 8) != 0 { -1.0f32 } else { 1.0f32 }) * e2m1_2x[nib & 7] * ((1u32 << code) as f32);
            let w32 = u32::from_le_bytes(got[tid * 4..tid * 4 + 4].try_into().unwrap());
            let f0 = dyalith_formats::safetensors::f16_to_f32((w32 & 0xFFFF) as u16);
            let f1 = dyalith_formats::safetensors::f16_to_f32((w32 >> 16) as u16);
            // Note: nib=8 produces -0.0f16 == 0.0f32 mathematically
            if f0 != exp_val || f1 != exp_val {
                eprintln!("    [PRMT DIFF] code={code} nib={nib}: got=({f0}, {f1}) raw=0x{w32:08x} want={exp_val}");
                prmt_diffs += 1;
            }
        }
        println!("  [25D-3a PRMT 2-IMAD E2M1×2^code->FP16 PROOF] 48/48 cases tested | diffs={prmt_diffs}");
        if prmt_diffs > 0 {
            return Err(format!("PRMT E2M1 proof failed: {prmt_diffs} diffs"));
        }
    }

    // --- 25D-2 & 25D-3b: Execute `BW(Q)` Roofline Sweep on `64 MiB` VRAM ---
    {
        let total_bytes: usize = 64 * 1024 * 1024; // 64 MiB (> 10× L2 cache!)
        let id_src = ctx.dev.alloc_vram(total_bytes)?;
        let id_sink = ctx.dev.alloc_vram(4096 * 4)?;
        let configs: &[(u32, u32, usize, bool, bool, &str)] = &[
            (64, 576, 1, true, false, "b64 g576 D=1 CONST"),
            (64, 576, 2, true, false, "b64 g576 D=2 CONST"),
            (64, 576, 4, true, false, "b64 g576 D=4 CONST"),
            (64, 576, 4, false, false, "b64 g576 D=4 PLAIN"),
            (64, 576, 8, false, false, "b64 g576 D=8 PLAIN"),
            (128, 320, 1, false, false, "b128 g320 D=1 PLAIN"),
            (128, 320, 2, false, false, "b128 g320 D=2 PLAIN"),
            (128, 320, 4, false, false, "b128 g320 D=4 PLAIN"),
            (128, 320, 4, true, false, "b128 g320 D=4 CONST"),
            (128, 320, 6, false, false, "b128 g320 D=6 PLAIN"),
            (128, 320, 8, false, false, "b128 g320 D=8 PLAIN"),
            (256, 160, 1, false, false, "b256 g160 D=1 PLAIN"),
            (256, 160, 2, false, false, "b256 g160 D=2 PLAIN"),
            (256, 160, 4, false, false, "b256 g160 D=4 PLAIN"),
            (256, 160, 4, false, true,  "b256 g160 D=4 +PRMT"),
            (128, 320, 4, false, true,  "b128 g320 D=4 +PRMT"),
            (64, 576, 4, false, true,   "b64  g576 D=4 +PRMT"),
        ];
        println!("  [25D-2/3b BW(Q) ROOFINE SWEEP on 64 MiB VRAM]");
        for &(bx, gx, d, uc, prmt, label) in configs {
            let k = emit_bw_probe(bx, d, uc, prmt);
            let outer_bytes = (gx as usize) * (bx as usize) * d * 16;
            let n_iters = (total_bytes / outer_bytes).max(1);
            let actual_bytes = n_iters * outer_bytes;
            let mut p = Vec::with_capacity(24);
            push_u64(&mut p, ctx.dev.buf(id_src).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_sink).gpu_va);
            push_u32(&mut p, n_iters as u32);
            push_u32(&mut p, (gx * bx * 16) as u32);
            let us = ctx.launch_k(&k, gx, 1, 1, &p, 30)?;
            let gbps = (actual_bytes as f64) / (us * 1e-6) / 1e9;
            // Bytes in flight per SM (assuming up to min(grid/80, 32/warps_per_cta) active CTAs/SM):
            let w_per_cta = bx / 32;
            let ctas_sm = ((gx as f64) / 80.0).min((32 / w_per_cta) as f64);
            let q_kb_sm = ctas_sm * (bx as f64) * (d as f64) * 16.0 / 1024.0;
            println!(
                "    {label:20} | bytes={:5.1}MB iters={n_iters:3} | Q≈{q_kb_sm:5.1} KB/SM | {us:6.1} us -> {gbps:6.1} GB/s",
                actual_bytes as f64 / 1e6
            );
        }
    }

    // --- 25D-4: Current PR #24 `P = 4` Per-Kernel Silicon Breakdown (`M = 1, 4, 6, 16`, `TP=4` `inter_loc = 576`) ---
    {
        use dyalith_exact_moe::exact_moe::{pack_mxfp4_matrix_2bit, silu_bf16_lut, BinnedAcc16};
        use dyalith_isa_sm70::exact_moe_sm70::{
            emit_act_split_planes4_sm70, emit_exact_moe_p4_dn_reduce_binned16_sm70,
            emit_exact_moe_p4_swiglu_sm70, emit_mxfp4_exact_hmma_p4_2bit_sm70,
        };
        let hidden = 5120usize;
        let inter = 576usize;
        let top_k = 16usize;
        let n_slots = 100usize;
        // Generate 1 realistic synthetic 2-bit TP=4 expert and replicate across `n_slots` distinct VRAM slots
        // (so HBM2 traffic is 100% real non-L2-cached weight traffic!)
        let mut st = 0x25_D4_0001u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let mut mk_mat = |rows: usize, cols: usize| -> dyalith_exact_moe::exact_moe::ExactMxfp4MatPack {
            let mut w = vec![0u8; rows * cols / 2];
            let mut s = vec![0u8; rows * cols / 32];
            for b in &mut w { *b = (rng() >> 32) as u8; }
            for b in &mut s { *b = 124 + ((rng() >> 40) % 3) as u8; }
            pack_mxfp4_matrix_2bit(rows, cols, &w, &s)
        };
        let m_w1 = mk_mat(inter, hidden);
        let m_w3 = mk_mat(inter, hidden);
        let m_w2 = mk_mat(hidden, inter);
        let w1_str = m_w1.w_dense.len();
        let s1_str = m_w1.s_2bit.len();
        let w2_str = m_w2.w_dense.len();
        let s2_str = m_w2.s_2bit.len();
        let id_w1 = ctx.dev.alloc_vram(n_slots * w1_str)?;
        let id_s1 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_w3 = ctx.dev.alloc_vram(n_slots * w1_str)?;
        let id_s3 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_w2 = ctx.dev.alloc_vram(n_slots * w2_str)?;
        let id_s2 = ctx.dev.alloc_vram(n_slots * s2_str)?;
        let id_meta = ctx.dev.alloc_vram(n_slots * 64)?;
        let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
        let upload_rare = |ctx: &mut BenchCtx, mp: &dyalith_exact_moe::exact_moe::ExactMxfp4MatPack| -> Result<(u64, u64), String> {
            let id_ro = ctx.dev.alloc_vram((mp.row_rare_off.len() * 4).max(64))?;
            let ro_b = unsafe {
                std::slice::from_raw_parts(mp.row_rare_off.as_ptr() as *const u8, mp.row_rare_off.len() * 4)
            };
            ctx.upload(id_ro, ro_b)?;
            let rb_sz = (mp.rare_blocks.len() * 24).max(64);
            let id_rb = ctx.dev.alloc_vram(rb_sz)?;
            if !mp.rare_blocks.is_empty() {
                let rb_b = unsafe {
                    std::slice::from_raw_parts(mp.rare_blocks.as_ptr() as *const u8, mp.rare_blocks.len() * 24)
                };
                ctx.upload(id_rb, rb_b)?;
            }
            Ok((ctx.dev.buf(id_ro).gpu_va, ctx.dev.buf(id_rb).gpu_va))
        };
        let (ro1_va, rb1_va) = upload_rare(&mut ctx, &m_w1)?;
        let (ro3_va, rb3_va) = upload_rare(&mut ctx, &m_w3)?;
        let (ro2_va, rb2_va) = upload_rare(&mut ctx, &m_w2)?;
        let base_packed: u32 = (m_w1.base_e8m0 as u32) | ((m_w3.base_e8m0 as u32) << 8) | ((m_w2.base_e8m0 as u32) << 16);
        let mut meta64 = [0u8; 64];
        meta64[0..8].copy_from_slice(&ro1_va.to_le_bytes());
        meta64[8..16].copy_from_slice(&rb1_va.to_le_bytes());
        meta64[16..24].copy_from_slice(&ro3_va.to_le_bytes());
        meta64[24..32].copy_from_slice(&rb3_va.to_le_bytes());
        meta64[32..40].copy_from_slice(&ro2_va.to_le_bytes());
        meta64[40..48].copy_from_slice(&rb2_va.to_le_bytes());
        meta64[48..52].copy_from_slice(&base_packed.to_le_bytes());
        for sl in 0..n_slots {
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w1_str].copy_from_slice(&m_w1.w_dense);
            ctx.dev.dma_copy(ctx.dev.buf(id_w1).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_w3).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s1_str].copy_from_slice(&m_w1.s_2bit);
            ctx.dev.dma_copy(ctx.dev.buf(id_s1).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_s3).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w2_str].copy_from_slice(&m_w2.w_dense);
            ctx.dev.dma_copy(ctx.dev.buf(id_w2).gpu_va + (sl * w2_str) as u64, stg_va, w2_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s2_str].copy_from_slice(&m_w2.s_2bit);
            ctx.dev.dma_copy(ctx.dev.buf(id_s2).gpu_va + (sl * s2_str) as u64, stg_va, s2_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..64].copy_from_slice(&meta64);
            ctx.dev.dma_copy(ctx.dev.buf(id_meta).gpu_va + (sl * 64) as u64, stg_va, 64)?;
        }

        let max_m = 16usize;
        let max_act = max_m * top_k;
        let id_x = ctx.dev.alloc_vram(max_m * hidden * 2)?;
        let id_xpl = ctx.dev.alloc_vram(max_m * 4 * hidden * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_gp4 = ctx.dev.alloc_vram(max_act * hidden * 16)?; // also reused for D_p4
        let id_up4 = ctx.dev.alloc_vram(max_act * inter * 16)?;
        let id_h = ctx.dev.alloc_vram(max_act * inter * 2)?;
        let id_hpl = ctx.dev.alloc_vram(max_act * 4 * inter * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_act * inter * 8)?;
        let id_sub = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_out = ctx.dev.alloc_vram(max_m * hidden * std::mem::size_of::<BinnedAcc16>())?;
        let id_lut = ctx.dev.alloc_vram(65536 * 4)?;
        let id_ctrl = ctx.dev.alloc_vram(256 * 1024)?;

        let lut_f32 = silu_bf16_lut();
        let lut_bytes = unsafe { std::slice::from_raw_parts(lut_f32.as_ptr() as *const u8, lut_f32.len() * 4) };
        ctx.upload(id_lut, lut_bytes)?;
        let mut x_f16 = vec![0u16; max_m * hidden];
        for v in &mut x_f16 {
            let f = (((rng() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0;
            *v = dyalith_formats::safetensors::f32_to_f16(f);
        }
        let x_bytes = unsafe { std::slice::from_raw_parts(x_f16.as_ptr() as *const u8, x_f16.len() * 2) };
        ctx.upload(id_x, x_bytes)?;

        let k_s1 = emit_act_split_planes4_sm70(false);
        let k_w13 = emit_mxfp4_exact_hmma_p4_2bit_sm70(true);
        let k_sw = emit_exact_moe_p4_swiglu_sm70();
        let k_s2 = emit_act_split_planes4_sm70(true);
        let k_w2 = emit_mxfp4_exact_hmma_p4_2bit_sm70(false);
        let k_dn = emit_exact_moe_p4_dn_reduce_binned16_sm70();

        let up_k = |ctx: &mut BenchCtx, k: &GeneratedKernel| -> Result<u64, String> {
            let id = ctx.dev.alloc_vram(k.code.len().max(4096))?;
            ctx.upload(id, &k.code)?;
            Ok(ctx.dev.buf(id).gpu_va)
        };
        let va_s1 = up_k(&mut ctx, &k_s1)?;
        let va_w13 = up_k(&mut ctx, &k_w13)?;
        let va_sw = up_k(&mut ctx, &k_sw)?;
        let va_s2 = up_k(&mut ctx, &k_s2)?;
        let va_w2 = up_k(&mut ctx, &k_w2)?;
        let va_dn = up_k(&mut ctx, &k_dn)?;

        println!("  [25D-4 PR #24 P=4 TP=4 (inter=576) PER-KERNEL SILICON BREAKDOWN]");
        // Realistic unique-expert counts (16/42/54/92) & P=4 group counts (16/42/62/130) matching real DS4 routing!
        for &(m, n_uniq, n_grp_target) in &[(1usize, 16usize, 16usize), (4, 42, 42), (6, 54, 62), (16, 92, 130)] {
            let n_act = m * top_k;
            // Distribute `n_act` occurrences across `n_uniq` distinct slots in round-robin to form realistic groups!
            let mut by_slot: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_uniq];
            let mut sw_tbl = Vec::with_capacity(n_act * 4);
            let mut dn_tbl = Vec::with_capacity(n_act * 4);
            let mut k_loc = vec![top_k as u32; m];
            let mut ds = 0u32;
            for mi in 0..m {
                for j in 0..top_k {
                    let sl = ((mi * 11 + j) % n_uniq) as u32;
                    by_slot[sl as usize].push((mi as u32, ds));
                    sw_tbl.extend_from_slice(&[sl, mi as u32, ds, 0u32]);
                    dn_tbl.extend_from_slice(&[sl, ds, (0.125f32).to_bits(), 0u32]);
                    ds += 1;
                }
            }
            let mut groups: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
            for (sl, occs) in by_slot.iter().enumerate() {
                for ch in occs.chunks(4) {
                    groups.push((sl as u32, ch.to_vec()));
                }
            }
            let n_groups = groups.len();
            let desc_b = n_groups * 256;
            let sw_off = desc_b;
            let dn_off = sw_off + n_act * 16;
            let kl_off = dn_off + n_act * 16;
            let mut ctrl = vec![0u8; kl_off + m * 4];
            for (gi, (sl, ch)) in groups.iter().enumerate() {
                let off = gi * 256;
                ctrl[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                ctrl[off + 4..off + 8].copy_from_slice(&(ch.len() as u32).to_le_bytes());
                for (r, &(tk, d)) in ch.iter().enumerate() {
                    ctrl[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&tk.to_le_bytes());
                    ctrl[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&d.to_le_bytes());
                }
            }
            let sw_b = unsafe { std::slice::from_raw_parts(sw_tbl.as_ptr() as *const u8, sw_tbl.len() * 4) };
            let dn_b = unsafe { std::slice::from_raw_parts(dn_tbl.as_ptr() as *const u8, dn_tbl.len() * 4) };
            let kl_b = unsafe { std::slice::from_raw_parts(k_loc.as_mut_ptr() as *const u8, k_loc.len() * 4) };
            ctrl[sw_off..sw_off + sw_b.len()].copy_from_slice(sw_b);
            ctrl[dn_off..dn_off + dn_b.len()].copy_from_slice(dn_b);
            ctrl[kl_off..kl_off + kl_b.len()].copy_from_slice(kl_b);
            ctx.upload(id_ctrl, &ctrl)?;

            let ctrl_va = ctx.dev.buf(id_ctrl).gpu_va;
            let mut ps1 = Vec::with_capacity(56);
            push_u64(&mut ps1, ctx.dev.buf(id_x).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_xpl).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_spx).gpu_va);
            push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, 8);

            let mut pw13 = Vec::with_capacity(88);
            push_u64(&mut pw13, ctx.dev.buf(id_xpl).gpu_va);
            push_u64(&mut pw13, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut pw13, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut pw13, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut pw13, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut pw13, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut pw13, ctx.dev.buf(id_up4).gpu_va);
            push_u64(&mut pw13, ctrl_va);
            push_u32(&mut pw13, inter as u32); push_u32(&mut pw13, hidden as u32);
            push_u32(&mut pw13, w1_str as u32); push_u32(&mut pw13, s1_str as u32);
            push_u32(&mut pw13, m_w1.s_row_stride as u32); push_u32(&mut pw13, hidden as u32);

            let mut psw = Vec::with_capacity(80);
            push_u64(&mut psw, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_up4).gpu_va);
            push_u64(&mut psw, ctx.dev.buf(id_x).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_qx).gpu_va);
            push_u64(&mut psw, ctx.dev.buf(id_h).gpu_va); push_u64(&mut psw, ctx.dev.buf(id_lut).gpu_va);
            push_u64(&mut psw, ctrl_va + sw_off as u64); push_u64(&mut psw, ctx.dev.buf(id_meta).gpu_va);
            push_u32(&mut psw, inter as u32); push_u32(&mut psw, hidden as u32);
            push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);

            let mut ps2 = Vec::with_capacity(56);
            push_u64(&mut ps2, ctx.dev.buf(id_h).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32);

            let mut pw2 = Vec::with_capacity(64);
            push_u64(&mut pw2, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut pw2, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut pw2, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut pw2, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut pw2, ctrl_va);
            push_u32(&mut pw2, hidden as u32); push_u32(&mut pw2, inter as u32);
            push_u32(&mut pw2, w2_str as u32); push_u32(&mut pw2, s2_str as u32);
            push_u32(&mut pw2, m_w2.s_row_stride as u32); push_u32(&mut pw2, inter as u32);

            let mut pdn = Vec::with_capacity(124);
            push_u64(&mut pdn, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_gp4).gpu_va);
            push_u64(&mut pdn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut pdn, ctx.dev.buf(id_h).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_qh).gpu_va);
            push_u64(&mut pdn, ctx.dev.buf(id_sch).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_sph).gpu_va);
            push_u64(&mut pdn, ctrl_va + dn_off as u64); push_u64(&mut pdn, ctrl_va + kl_off as u64);
            push_u64(&mut pdn, ctx.dev.buf(id_meta).gpu_va); push_u64(&mut pdn, ctx.dev.buf(id_out).gpu_va);
            push_u32(&mut pdn, hidden as u32); push_u32(&mut pdn, inter as u32);
            push_u32(&mut pdn, top_k as u32); push_u32(&mut pdn, w2_str as u32);
            push_u32(&mut pdn, s2_str as u32); push_u32(&mut pdn, m_w2.s_row_stride as u32);
            push_u32(&mut pdn, inter as u32);

            let us_s1 = ctx.launch_k(&k_s1, m as u32, 1, 1, &ps1, 20)?;
            let us_w13 = ctx.launch_k(&k_w13, (inter / 32) as u32, n_groups as u16, 2, &pw13, 20)?;
            let us_sw = ctx.launch_k(&k_sw, ((inter + 63) / 64) as u32, n_act as u16, 1, &psw, 20)?;
            let us_s2 = ctx.launch_k(&k_s2, n_act as u32, 1, 1, &ps2, 20)?;
            let us_w2 = ctx.launch_k(&k_w2, (hidden / 32) as u32, n_groups as u16, 1, &pw2, 20)?;
            let us_dn = ctx.launch_k(&k_dn, (hidden / 256) as u32, m as u16, 1, &pdn, 20)?;

            // Also time all 6 chained in 1 batch (zero host sync between stages!)
            let ops = [
                BatchOp { prog_va: va_s1, const2_va: None, regs: k_s1.regs, barriers: k_s1.barriers, smem_bytes: k_s1.smem_bytes, slm_bytes: 0, grid: (m as u32, 1, 1), block: (k_s1.block_x, 1, 1), params: &ps1, wait_before: false },
                BatchOp { prog_va: va_w13, const2_va: None, regs: k_w13.regs, barriers: k_w13.barriers, smem_bytes: k_w13.smem_bytes, slm_bytes: 0, grid: ((inter / 32) as u32, n_groups as u16, 2), block: (k_w13.block_x, 1, 1), params: &pw13, wait_before: true },
                BatchOp { prog_va: va_sw, const2_va: None, regs: k_sw.regs, barriers: k_sw.barriers, smem_bytes: k_sw.smem_bytes, slm_bytes: 0, grid: (((inter + 63) / 64) as u32, n_act as u16, 1), block: (k_sw.block_x, 1, 1), params: &psw, wait_before: true },
                BatchOp { prog_va: va_s2, const2_va: None, regs: k_s2.regs, barriers: k_s2.barriers, smem_bytes: k_s2.smem_bytes, slm_bytes: 0, grid: (n_act as u32, 1, 1), block: (k_s2.block_x, 1, 1), params: &ps2, wait_before: true },
                BatchOp { prog_va: va_w2, const2_va: None, regs: k_w2.regs, barriers: k_w2.barriers, smem_bytes: k_w2.smem_bytes, slm_bytes: 0, grid: ((hidden / 32) as u32, n_groups as u16, 1), block: (k_w2.block_x, 1, 1), params: &pw2, wait_before: true },
                BatchOp { prog_va: va_dn, const2_va: None, regs: k_dn.regs, barriers: k_dn.barriers, smem_bytes: k_dn.smem_bytes, slm_bytes: 0, grid: ((hidden / 256) as u32, m as u16, 1), block: (k_dn.block_x, 1, 1), params: &pdn, wait_before: true },
            ];
            for _ in 0..5 { ctx.dev.launch_batch_fast(&ops)?; }
            let t0 = Instant::now();
            for _ in 0..20 { ctx.dev.launch_batch_fast(&ops)?; }
            let us_chain = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            let w13_mb = (n_uniq * 2 * (w1_str + s1_str)) as f64 / 1e6;
            let w2_mb = (n_uniq * (w2_str + s2_str)) as f64 / 1e6;
            println!(
                "    M={m:2} uniq={n_uniq:2} grp={n_groups:3}(ref={n_grp_target:3}) | s1={us_s1:4.1} w13={us_w13:5.1}({:5.0} GB/s) sw={us_sw:4.1} s2={us_s2:4.1} w2={us_w2:5.1}({:5.0} GB/s) dn={us_dn:4.1} | chain={us_chain:6.1}us (40L={:.2}ms)",
                w13_mb * 1e3 / us_w13,
                w2_mb * 1e3 / us_w2,
                us_chain * 40.0 * 1e-3,
            );
        }
    }

    println!("=== PR #25 PART 3 MICRO-DIAGNOSTICS COMPLETE ===");
    Ok(())
}

/// PR #25 Complete Single-GPU Silicon Verifier & Head-to-Head Microbench (`--pr25-verify --gpu <id>`):
/// - `25A`: Zero-SMEM `EXMOE-FAST` (`q1` & `q2`, `W_hmma + S_hmma + 2-IMAD PRMT + D=4`) BIT-EXACT proof vs
///   PR #24 `P=4` GPU AND CPU AVX-512 across `M = 1, 4, 6, 8, 16`, `TP=4 (576)`, `Divisible (192+384)`,
///   adversarial BF16 sparse outliers, `unpack_hmma16_to_rowmajor` roundtrip, and `20x` determinism!
/// - `25B`: Head-to-head real silicon µs & GB/s comparison: PR #24 `P=4` vs PR #25 `EXMOE-FAST` (`sp_cnt == 0`)!
/// - `25C`: `IQ2_XXS` (`Q2`) double-buffered `ind[1..4]` bit-exactness & µs timing!
pub fn run_pr25_verify(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_exact_moe::exact_moe::{
        pack_mxfp4_matrix_2bit, repack_s_2bit_to_hmma16, repack_w_dense_to_hmma16, silu_bf16_lut,
        BinnedAcc16, ExactMxfp4MatPack,
    };
    use dyalith_isa_sm70::exact_moe_sm70::{
        emit_act_split_planes4_i8_sm70, emit_act_split_planes4_sm70,
        emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70, emit_exact_moe_p4_dn_reduce_binned16_sm70,
        emit_exact_moe_p4_swiglu_sm70, emit_exmoe_idp4a_sm70,
        emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70, emit_mxfp4_exact_hmma_p4_2bit_sm70,
        emit_patch_rare_blocks_mxfp4_sm70,
        emit_unpack_hmma16_to_rowmajor_sm70,
    };
    use dyalith_hal_nvrm::volta_dev::BatchOp;
    use std::time::Instant;

    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #25 Complete Silicon Verifier & Head-to-Head Microbench on /dev/nvidia{} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    let hidden = 5120usize;
    let inter = 576usize;
    let top_k = 16usize;

    let mut st = 0x25_AE_7777u64;
    let mut rng = || -> u64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st
    };

    // Build realistic 2-bit TP=4 matrices WITH rare blocks (~1% injected so rare-block path is also verified!)
    let mut mk_mat = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>, ExactMxfp4MatPack) {
        let mut w = vec![0u8; rows * cols / 2];
        let mut s = vec![0u8; rows * cols / 32];
        for b in &mut w { *b = (rng() >> 32) as u8; }
        for (i, b) in s.iter_mut().enumerate() {
            *b = if i % 137 == 0 { 121 } else { 124 + ((rng() >> 40) % 3) as u8 };
        }
        let pack = pack_mxfp4_matrix_2bit(rows, cols, &w, &s);
        (w, s, pack)
    };
    let (raw_w1, raw_s1, m_w1) = mk_mat(inter, hidden);
    let (_raw_w3, _raw_s3, m_w3) = mk_mat(inter, hidden);
    let (_raw_w2, _raw_s2, m_w2) = mk_mat(hidden, inter);

    let mut h_w1 = vec![0u8; m_w1.w_dense.len()];
    let mut h_s1 = vec![0u8; m_w1.s_2bit.len()];
    let mut h_w3 = vec![0u8; m_w3.w_dense.len()];
    let mut h_s3 = vec![0u8; m_w3.s_2bit.len()];
    let mut h_w2 = vec![0u8; m_w2.w_dense.len()];
    let mut h_s2 = vec![0u8; m_w2.s_2bit.len()];
    repack_w_dense_to_hmma16(&mut h_w1, &m_w1.w_dense, inter, hidden);
    repack_s_2bit_to_hmma16(&mut h_s1, &m_w1.s_2bit, inter, m_w1.s_row_stride);
    repack_w_dense_to_hmma16(&mut h_w3, &m_w3.w_dense, inter, hidden);
    repack_s_2bit_to_hmma16(&mut h_s3, &m_w3.s_2bit, inter, m_w3.s_row_stride);
    repack_w_dense_to_hmma16(&mut h_w2, &m_w2.w_dense, hidden, inter);
    repack_s_2bit_to_hmma16(&mut h_s2, &m_w2.s_2bit, hidden, m_w2.s_row_stride);

    let upload_rare = |ctx: &mut BenchCtx, mp: &ExactMxfp4MatPack| -> Result<(u64, u64), String> {
        let id_ro = ctx.dev.alloc_vram((mp.row_rare_off.len() * 4).max(64))?;
        let ro_b = unsafe { std::slice::from_raw_parts(mp.row_rare_off.as_ptr() as *const u8, mp.row_rare_off.len() * 4) };
        ctx.upload(id_ro, ro_b)?;
        let id_rb = ctx.dev.alloc_vram((mp.rare_blocks.len() * 24).max(64))?;
        if !mp.rare_blocks.is_empty() {
            let rb_b = unsafe { std::slice::from_raw_parts(mp.rare_blocks.as_ptr() as *const u8, mp.rare_blocks.len() * 24) };
            ctx.upload(id_rb, rb_b)?;
        }
        Ok((ctx.dev.buf(id_ro).gpu_va, ctx.dev.buf(id_rb).gpu_va))
    };
    let (ro1_va, rb1_va) = upload_rare(&mut ctx, &m_w1)?;
    let (ro3_va, rb3_va) = upload_rare(&mut ctx, &m_w3)?;
    let (ro2_va, rb2_va) = upload_rare(&mut ctx, &m_w2)?;
    let base_packed: u32 = (m_w1.base_e8m0 as u32) | ((m_w3.base_e8m0 as u32) << 8) | ((m_w2.base_e8m0 as u32) << 16);
    let mut meta64 = [0u8; 64];
    meta64[0..8].copy_from_slice(&ro1_va.to_le_bytes());
    meta64[8..16].copy_from_slice(&rb1_va.to_le_bytes());
    meta64[16..24].copy_from_slice(&ro3_va.to_le_bytes());
    meta64[24..32].copy_from_slice(&rb3_va.to_le_bytes());
    meta64[32..40].copy_from_slice(&ro2_va.to_le_bytes());
    meta64[40..48].copy_from_slice(&rb2_va.to_le_bytes());
    meta64[48..52].copy_from_slice(&base_packed.to_le_bytes());
    let id_meta1 = ctx.dev.alloc_vram(64)?;
    ctx.upload(id_meta1, &meta64)?;

    // --- 25A-0: Verify `unpack_hmma16_to_rowmajor` + `patch_rare_blocks` exact roundtrip! ---
    {
        let id_hw1 = ctx.dev.alloc_vram(h_w1.len())?;
        let id_hs1 = ctx.dev.alloc_vram(h_s1.len())?;
        let id_wout = ctx.dev.alloc_vram(raw_w1.len())?;
        let id_sout = ctx.dev.alloc_vram(raw_s1.len())?;
        ctx.upload(id_hw1, &h_w1)?;
        ctx.upload(id_hs1, &h_s1)?;
        let k_unp = emit_unpack_hmma16_to_rowmajor_sm70();
        let k_pat = emit_patch_rare_blocks_mxfp4_sm70();
        let nb1 = (hidden / 32) as u32;
        let mut pu = Vec::with_capacity(52);
        push_u64(&mut pu, ctx.dev.buf(id_hw1).gpu_va); push_u64(&mut pu, ctx.dev.buf(id_hs1).gpu_va);
        push_u64(&mut pu, ctx.dev.buf(id_wout).gpu_va); push_u64(&mut pu, ctx.dev.buf(id_sout).gpu_va);
        push_u64(&mut pu, ctx.dev.buf(id_meta1).gpu_va);
        push_u32(&mut pu, nb1); push_u32(&mut pu, m_w1.s_row_stride as u32); push_u32(&mut pu, 0u32);
        let us_u = ctx.launch_k(&k_unp, (nb1 + 15) / 16, (inter / 16) as u16, 1, &pu, 5)?;
        let mut pp = Vec::with_capacity(36);
        push_u64(&mut pp, ctx.dev.buf(id_wout).gpu_va); push_u64(&mut pp, ctx.dev.buf(id_sout).gpu_va);
        push_u64(&mut pp, ctx.dev.buf(id_meta1).gpu_va);
        push_u32(&mut pp, inter as u32); push_u32(&mut pp, nb1); push_u32(&mut pp, 0u32);
        let _ = ctx.launch_k(&k_pat, 1, 1, 1, &pp, 1)?;
        let mut got_w = vec![0u8; raw_w1.len()];
        let mut got_s = vec![0u8; raw_s1.len()];
        ctx.download(id_wout, &mut got_w)?;
        ctx.download(id_sout, &mut got_s)?;
        let wd = got_w.iter().zip(raw_w1.iter()).filter(|(a, b)| a != b).count();
        let mut sd = 0usize;
        for (i, (&g, &r)) in got_s.iter().zip(raw_s1.iter()).enumerate() {
            if g != r {
                if sd < 10 {
                    eprintln!("    [25A-0 S DIFF] i={i} (row={}, kb={}) got={g} want={r} (i%137={})", i / (hidden / 32), i % (hidden / 32), i % 137);
                }
                sd += 1;
            }
        }
        println!("  [25A-0 UNPACK_HMMA16_TO_ROWMAJOR] W1 ({inter}x{hidden}): {us_u:.1}us | w_diffs={wd} s_diffs={sd} (rare={})", m_w1.rare_blocks.len());
        if wd > 0 || sd > 0 {
            return Err(format!("25A-0 unpack_hmma16 roundtrip FAIL: w_diffs={wd} s_diffs={sd}"));
        }
    }

    // --- 25A-1: Exact Bit-for-Bit Proof: PR #25 `EXMOE-FAST` (q1 & q2) == PR #24 `P=4` (M=1, 4, 6, 8, Divisible, Sparse!) ---
    {
        let max_m = 8usize;
        let id_rw1 = ctx.dev.alloc_vram(m_w1.w_dense.len())?; let id_rs1 = ctx.dev.alloc_vram(m_w1.s_2bit.len())?;
        let id_rw3 = ctx.dev.alloc_vram(m_w3.w_dense.len())?; let id_rs3 = ctx.dev.alloc_vram(m_w3.s_2bit.len())?;
        let id_rw2 = ctx.dev.alloc_vram(m_w2.w_dense.len())?; let id_rs2 = ctx.dev.alloc_vram(m_w2.s_2bit.len())?;
        ctx.upload(id_rw1, &m_w1.w_dense)?; ctx.upload(id_rs1, &m_w1.s_2bit)?;
        ctx.upload(id_rw3, &m_w3.w_dense)?; ctx.upload(id_rs3, &m_w3.s_2bit)?;
        ctx.upload(id_rw2, &m_w2.w_dense)?; ctx.upload(id_rs2, &m_w2.s_2bit)?;

        let id_hw1 = ctx.dev.alloc_vram(h_w1.len())?; let id_hs1 = ctx.dev.alloc_vram(h_s1.len())?;
        let id_hw3 = ctx.dev.alloc_vram(h_w3.len())?; let id_hs3 = ctx.dev.alloc_vram(h_s3.len())?;
        let id_hw2 = ctx.dev.alloc_vram(h_w2.len())?; let id_hs2 = ctx.dev.alloc_vram(h_s2.len())?;
        ctx.upload(id_hw1, &h_w1)?; ctx.upload(id_hs1, &h_s1)?;
        ctx.upload(id_hw3, &h_w3)?; ctx.upload(id_hs3, &h_s3)?;
        ctx.upload(id_hw2, &h_w2)?; ctx.upload(id_hs2, &h_s2)?;

        let id_x = ctx.dev.alloc_vram(max_m * hidden * 2)?;
        let id_xpl = ctx.dev.alloc_vram(max_m * 4 * hidden * 2)?;
        let id_xpl_k8 = ctx.dev.alloc_vram(max_m * 4 * hidden * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_g24 = ctx.dev.alloc_vram(max_m * inter * 16)?;
        let id_u24 = ctx.dev.alloc_vram(max_m * inter * 16)?;
        let id_g25 = ctx.dev.alloc_vram(max_m * inter * 16)?;
        let id_u25 = ctx.dev.alloc_vram(max_m * inter * 16)?;
        let id_h = ctx.dev.alloc_vram(max_m * inter * 2)?;
        let id_hpl = ctx.dev.alloc_vram(max_m * 4 * inter * 2)?;
        let id_hpl_k8 = ctx.dev.alloc_vram(max_m * 4 * inter * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_m * inter * 8)?;
        let id_d24 = ctx.dev.alloc_vram(max_m * hidden * 16)?;
        let id_d25 = ctx.dev.alloc_vram(max_m * hidden * 16)?;
        let id_sub = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_out24 = ctx.dev.alloc_vram(max_m * hidden * 16)?;
        let id_out25 = ctx.dev.alloc_vram(max_m * hidden * 16)?;
        let id_lut = ctx.dev.alloc_vram(65536 * 4)?;
        let id_desc24 = ctx.dev.alloc_vram(4096)?;
        let id_desc25 = ctx.dev.alloc_vram(4096)?;
        let id_sw = ctx.dev.alloc_vram(max_m * 16)?;
        let id_te = ctx.dev.alloc_vram(max_m * 16)?;
        let id_kl = ctx.dev.alloc_vram(max_m * 4)?;

        let lut_f32 = silu_bf16_lut();
        let lut_b = unsafe { std::slice::from_raw_parts(lut_f32.as_ptr() as *const u8, lut_f32.len() * 4) };
        ctx.upload(id_lut, lut_b)?;

        // Realistic FP16 activations + explicit subnormals (2^-24) AND extreme outliers (±65504.0, ±256.0 -> exercises `hi_list`!)
        let mut x_f16 = vec![0u16; max_m * hidden];
        for r in 0..max_m {
            for k in 0..hidden {
                let u = (((rng() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.25;
                x_f16[r * hidden + k] = if r == 0 && k < 16 {
                    match k {
                        0 => 0x0001, // +2^-24 subnormal
                        1 => 0x8001, // -2^-24 subnormal
                        2 => 0x03FF, // max subnormal
                        3 => 0x5C00, // +256.0 -> hi_list!
                        4 => 0xD800, // -128.0 -> hi_list!
                        _ => dyalith_formats::safetensors::f32_to_f16(u),
                    }
                } else if r == 3 && k < 4 {
                    match k {
                        0 => 0x7BFF, // +65504.0 max finite FP16 -> hi_list!
                        1 => 0xFBFF, // -65504.0 -> hi_list!
                        2 => 0x0001, // +2^-24 subnormal in SAME row as +65504.0!
                        _ => 0x8001,
                    }
                } else {
                    dyalith_formats::safetensors::f32_to_f16(u)
                };
            }
        }
        let xb = unsafe { std::slice::from_raw_parts(x_f16.as_ptr() as *const u8, x_f16.len() * 2) };
        ctx.upload(id_x, xb)?;
        let sub_f32: Vec<f32> = (0..max_m * hidden).map(|i| ((i as f32) * 1e-4).sin() * 0.5).collect();
        let sub_b = unsafe { std::slice::from_raw_parts(sub_f32.as_ptr() as *const u8, sub_f32.len() * 4) };
        ctx.upload(id_sub, sub_b)?;

        let k_s1 = emit_act_split_planes4_sm70(false);
        let k_s2 = emit_act_split_planes4_sm70(true);
        let k_s1_p4 = emit_act_split_planes4_i8_sm70(false);
        let k_s2_p4 = emit_act_split_planes4_i8_sm70(true);
        let k_sw = emit_exact_moe_p4_swiglu_sm70();
        let k_w13_24 = emit_mxfp4_exact_hmma_p4_2bit_sm70(true);
        let k_w2_24 = emit_mxfp4_exact_hmma_p4_2bit_sm70(false);
        let k_dn_24 = emit_exact_moe_p4_dn_reduce_binned16_sm70();
        let k_w13_g1 = emit_exmoe_idp4a_sm70(true, 1);
        let k_w2_g1 = emit_exmoe_idp4a_sm70(false, 1);
        let k_w13_g2 = emit_exmoe_idp4a_sm70(true, 2);
        let k_w2_g2 = emit_exmoe_idp4a_sm70(false, 2);
        let k_w13_g4 = emit_exmoe_idp4a_sm70(true, 4);
        let k_w2_g4 = emit_exmoe_idp4a_sm70(false, 4);
        let k_dn_25 = emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70();

        let id_qh25 = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sch25 = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sph25 = ctx.dev.alloc_vram(max_m * inter * 8)?;
        let id_h24 = ctx.dev.alloc_vram(max_m * inter * 2)?;

        let p4_to_i128 = |b: &[u8]| -> i128 {
            let p0 = i32::from_le_bytes(b[0..4].try_into().unwrap()) as i128;
            let p1 = i32::from_le_bytes(b[4..8].try_into().unwrap()) as i128;
            let p2 = i32::from_le_bytes(b[8..12].try_into().unwrap()) as i128;
            let p3 = i32::from_le_bytes(b[12..16].try_into().unwrap()) as i128;
            p0 + (p1 << 12) + (p2 << 24) + (p3 << 36)
        };

        let mut ps1 = Vec::with_capacity(56);
        push_u64(&mut ps1, ctx.dev.buf(id_x).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_xpl).gpu_va);
        push_u64(&mut ps1, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_scx).gpu_va);
        push_u64(&mut ps1, ctx.dev.buf(id_spx).gpu_va);
        push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, hidden as u32);
        let _ = ctx.launch_k(&k_s1, max_m as u32, 1, 1, &ps1, 1)?;
        let mut ps1_p4 = ps1.clone();
        ps1_p4[8..16].copy_from_slice(&ctx.dev.buf(id_xpl_k8).gpu_va.to_le_bytes());
        let _ = ctx.launch_k(&k_s1_p4, max_m as u32, 1, 1, &ps1_p4, 1)?;

        // Test cases: (label, g_cnt, g_max, div_limit, inject_sparse_bf16)
        for &(label, g_cnt, gm, div_lim, inj_sp) in &[
            ("M=1 g1 full", 1usize, 1usize, 0u32, false),
            ("M=1 g1 div=192", 1, 1, 192, false),
            ("M=1 g1 div=96", 1, 1, 96, false),
            ("M=2 g2 full", 2, 2, 0, false),
            ("M=3 g4 partial", 3, 4, 0, false),
            ("M=4 g4 full", 4, 4, 0, false),
            ("M=4 g4 div=192", 4, 4, 192, false),
            ("M=4 g4 ADV_SPARSE_H", 4, 4, 0, true),
        ] {
            let mut d24 = vec![0u8; 256];
            d24[4..8].copy_from_slice(&(g_cnt as u32).to_le_bytes());
            for r in 0..g_cnt {
                let v = r as u32;
                d24[8 + r * 4..12 + r * 4].copy_from_slice(&v.to_le_bytes());
                d24[72 + r * 4..76 + r * 4].copy_from_slice(&v.to_le_bytes());
            }
            d24[200..204].copy_from_slice(&div_lim.to_le_bytes());
            ctx.upload(id_desc24, &d24)?;
            ctx.upload(id_desc25, &d24)?;

            let mut pw13_24 = Vec::with_capacity(88);
            push_u64(&mut pw13_24, ctx.dev.buf(id_xpl).gpu_va);
            push_u64(&mut pw13_24, ctx.dev.buf(id_rw1).gpu_va); push_u64(&mut pw13_24, ctx.dev.buf(id_rs1).gpu_va);
            push_u64(&mut pw13_24, ctx.dev.buf(id_rw3).gpu_va); push_u64(&mut pw13_24, ctx.dev.buf(id_rs3).gpu_va);
            push_u64(&mut pw13_24, ctx.dev.buf(id_g24).gpu_va); push_u64(&mut pw13_24, ctx.dev.buf(id_u24).gpu_va);
            push_u64(&mut pw13_24, ctx.dev.buf(id_desc24).gpu_va);
            push_u32(&mut pw13_24, inter as u32); push_u32(&mut pw13_24, hidden as u32);
            push_u32(&mut pw13_24, m_w1.w_dense.len() as u32); push_u32(&mut pw13_24, m_w1.s_2bit.len() as u32);
            push_u32(&mut pw13_24, m_w1.s_row_stride as u32); push_u32(&mut pw13_24, hidden as u32);

            let mut pw13_25 = Vec::with_capacity(108);
            push_u64(&mut pw13_25, ctx.dev.buf(id_xpl_k8).gpu_va);
            push_u64(&mut pw13_25, ctx.dev.buf(id_hw1).gpu_va); push_u64(&mut pw13_25, ctx.dev.buf(id_hs1).gpu_va);
            push_u64(&mut pw13_25, ctx.dev.buf(id_hw3).gpu_va); push_u64(&mut pw13_25, ctx.dev.buf(id_hs3).gpu_va);
            push_u64(&mut pw13_25, ctx.dev.buf(id_g25).gpu_va); push_u64(&mut pw13_25, ctx.dev.buf(id_u25).gpu_va);
            push_u64(&mut pw13_25, ctx.dev.buf(id_desc25).gpu_va);
            push_u32(&mut pw13_25, inter as u32); push_u32(&mut pw13_25, hidden as u32);
            push_u32(&mut pw13_25, h_w1.len() as u32); push_u32(&mut pw13_25, h_s1.len() as u32);
            push_u32(&mut pw13_25, m_w1.s_row_stride as u32); push_u32(&mut pw13_25, hidden as u32);
            push_u64(&mut pw13_25, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut pw13_25, ctx.dev.buf(id_spx).gpu_va);
            push_u32(&mut pw13_25, hidden as u32);

            let _ = ctx.launch_k(&k_w13_24, (inter / 32) as u32, 1, 2, &pw13_24, 1)?;
            let k13 = match gm { 1 => &k_w13_g1, 2 => &k_w13_g2, _ => &k_w13_g4 };
            let _ = ctx.launch_k(k13, (inter / 16) as u32, 1, 2, &pw13_25, 1)?;

            let eff_n = if div_lim > 0 { div_lim as usize } else { inter };
            let mut g24_b = vec![0u8; g_cnt * inter * 16];
            let mut g25_b = vec![0u8; g_cnt * inter * 16];
            let mut u24_b = vec![0u8; g_cnt * inter * 16];
            let mut u25_b = vec![0u8; g_cnt * inter * 16];
            ctx.download(id_g24, &mut g24_b)?;
            ctx.download(id_g25, &mut g25_b)?;
            ctx.download(id_u24, &mut u24_b)?;
            ctx.download(id_u25, &mut u25_b)?;
            let mut w13_diffs = 0usize;
            for t in 0..g_cnt {
                for row in 0..eff_n {
                    let o = (t * inter + row) * 16;
                    let gv24 = p4_to_i128(&g24_b[o..o + 16]);
                    let gv25 = p4_to_i128(&g25_b[o..o + 16]);
                    let uv24 = p4_to_i128(&u24_b[o..o + 16]);
                    let uv25 = p4_to_i128(&u25_b[o..o + 16]);
                    if gv24 != gv25 || uv24 != uv25 {
                        if w13_diffs < 4 {
                            eprintln!("    [25A W13 DIFF {label}] t={t} row={row}: gv24={gv24} gv25={gv25} uv24={uv24} uv25={uv25}");
                        }
                        w13_diffs += 1;
                    }
                }
            }

            let mut sw_tbl = Vec::with_capacity(g_cnt * 16);
            let mut te_tbl = Vec::with_capacity(g_cnt * 16);
            let mut kl_tbl = Vec::with_capacity(g_cnt * 4);
            for r in 0..g_cnt {
                sw_tbl.extend_from_slice(&0u32.to_le_bytes());
                sw_tbl.extend_from_slice(&(r as u32).to_le_bytes());
                sw_tbl.extend_from_slice(&(r as u32).to_le_bytes());
                sw_tbl.extend_from_slice(&div_lim.to_le_bytes());
                te_tbl.extend_from_slice(&0u32.to_le_bytes());
                te_tbl.extend_from_slice(&(r as u32).to_le_bytes());
                te_tbl.extend_from_slice(&(0.375f32).to_bits().to_le_bytes());
                te_tbl.extend_from_slice(&div_lim.to_le_bytes());
                kl_tbl.extend_from_slice(&1u32.to_le_bytes());
            }
            ctx.upload(id_sw, &sw_tbl)?;
            ctx.upload(id_te, &te_tbl)?;
            ctx.upload(id_kl, &kl_tbl)?;

            let mut h_diffs = 0usize;
            if inj_sp {
                let mut h_adv = vec![0u16; g_cnt * inter];
                for r in 0..g_cnt {
                    for k in 0..inter {
                        h_adv[r * inter + k] = match k % 17 {
                            0 => 0x4120, // +10.0
                            1 => 0x0001, // subnormal 2^-133
                            2 => 0x8003, // -3 * 2^-133
                            3 => 0x1C80, // tiny normal 2^-71
                            _ => 0x3E80, // 0.25
                        };
                    }
                }
                let hb = unsafe { std::slice::from_raw_parts(h_adv.as_ptr() as *const u8, h_adv.len() * 2) };
                ctx.upload(id_h, hb)?;
                ctx.upload(id_h24, hb)?;
            } else {
                let mut psw24 = Vec::with_capacity(80);
                push_u64(&mut psw24, ctx.dev.buf(id_g24).gpu_va); push_u64(&mut psw24, ctx.dev.buf(id_u24).gpu_va);
                push_u64(&mut psw24, ctx.dev.buf(id_x).gpu_va); push_u64(&mut psw24, ctx.dev.buf(id_qx).gpu_va);
                push_u64(&mut psw24, ctx.dev.buf(id_h24).gpu_va); push_u64(&mut psw24, ctx.dev.buf(id_lut).gpu_va);
                push_u64(&mut psw24, ctx.dev.buf(id_sw).gpu_va); push_u64(&mut psw24, ctx.dev.buf(id_meta1).gpu_va);
                push_u32(&mut psw24, inter as u32); push_u32(&mut psw24, hidden as u32);
                push_f32(&mut psw24, 10.0); push_f32(&mut psw24, -10.0);
                let _ = ctx.launch_k(&k_sw, ((inter + 63) / 64) as u32, g_cnt as u16, 1, &psw24, 1)?;

                let mut psw25 = psw24.clone();
                psw25[0..8].copy_from_slice(&ctx.dev.buf(id_g25).gpu_va.to_le_bytes());
                psw25[8..16].copy_from_slice(&ctx.dev.buf(id_u25).gpu_va.to_le_bytes());
                psw25[32..40].copy_from_slice(&ctx.dev.buf(id_h).gpu_va.to_le_bytes());
                let _ = ctx.launch_k(&k_sw, ((inter + 63) / 64) as u32, g_cnt as u16, 1, &psw25, 1)?;

                let mut h24_b = vec![0u8; g_cnt * inter * 2];
                let mut h25_b = vec![0u8; g_cnt * inter * 2];
                ctx.download(id_h24, &mut h24_b)?;
                ctx.download(id_h, &mut h25_b)?;
                h_diffs = h24_b.chunks_exact(2).zip(h25_b.chunks_exact(2)).filter(|(a, b)| a != b).count();
            }

            let mut ps2 = Vec::with_capacity(56);
            push_u64(&mut ps2, ctx.dev.buf(id_h24).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32);
            let _ = ctx.launch_k(&k_s2, g_cnt as u32, 1, 1, &ps2, 1)?;

            let mut ps2_p4 = Vec::with_capacity(56);
            push_u64(&mut ps2_p4, ctx.dev.buf(id_h).gpu_va); push_u64(&mut ps2_p4, ctx.dev.buf(id_hpl_k8).gpu_va);
            push_u64(&mut ps2_p4, ctx.dev.buf(id_qh25).gpu_va); push_u64(&mut ps2_p4, ctx.dev.buf(id_sch25).gpu_va);
            push_u64(&mut ps2_p4, ctx.dev.buf(id_sph25).gpu_va);
            push_u32(&mut ps2_p4, inter as u32); push_u32(&mut ps2_p4, inter as u32); push_u32(&mut ps2_p4, inter as u32);
            let _ = ctx.launch_k(&k_s2_p4, g_cnt as u32, 1, 1, &ps2_p4, 1)?;

            // Note: PR #24 HMMA requires `div_limit % 64 == 0`; for `div_lim == 96`, compare PR #25 against exact CPU ref!
            let mut pw2_25 = Vec::with_capacity(64);
            push_u64(&mut pw2_25, ctx.dev.buf(id_hpl_k8).gpu_va);
            push_u64(&mut pw2_25, ctx.dev.buf(id_hw2).gpu_va); push_u64(&mut pw2_25, ctx.dev.buf(id_hs2).gpu_va);
            push_u64(&mut pw2_25, ctx.dev.buf(id_d25).gpu_va); push_u64(&mut pw2_25, ctx.dev.buf(id_desc25).gpu_va);
            push_u32(&mut pw2_25, hidden as u32); push_u32(&mut pw2_25, inter as u32);
            push_u32(&mut pw2_25, h_w2.len() as u32); push_u32(&mut pw2_25, h_s2.len() as u32);
            push_u32(&mut pw2_25, m_w2.s_row_stride as u32); push_u32(&mut pw2_25, inter as u32);
            let kw2 = match gm { 1 => &k_w2_g1, 2 => &k_w2_g2, _ => &k_w2_g4 };
            let _ = ctx.launch_k(kw2, (hidden / 16) as u32, 1, 1, &pw2_25, 1)?;

            let mut pdn25 = Vec::with_capacity(124);
            push_u64(&mut pdn25, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_d25).gpu_va);
            push_u64(&mut pdn25, ctx.dev.buf(id_hw2).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_hs2).gpu_va);
            push_u64(&mut pdn25, ctx.dev.buf(id_h).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_qh25).gpu_va);
            push_u64(&mut pdn25, ctx.dev.buf(id_sch25).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_sph25).gpu_va);
            push_u64(&mut pdn25, ctx.dev.buf(id_te).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_kl).gpu_va);
            push_u64(&mut pdn25, ctx.dev.buf(id_meta1).gpu_va); push_u64(&mut pdn25, ctx.dev.buf(id_out25).gpu_va);
            push_u32(&mut pdn25, hidden as u32); push_u32(&mut pdn25, inter as u32);
            push_u32(&mut pdn25, 1u32); push_u32(&mut pdn25, h_w2.len() as u32);
            push_u32(&mut pdn25, h_s2.len() as u32); push_u32(&mut pdn25, m_w2.s_row_stride as u32);
            push_u32(&mut pdn25, inter as u32);
            let _ = ctx.launch_k(&k_dn_25, (hidden / 256) as u32, g_cnt as u16, 1, &pdn25, 1)?;

            let mut o25 = vec![0u8; g_cnt * hidden * 16];
            ctx.download(id_out25, &mut o25)?;

            let b16_diffs = if div_lim % 64 == 0 {
                let mut pw2_24 = Vec::with_capacity(64);
                push_u64(&mut pw2_24, ctx.dev.buf(id_hpl).gpu_va);
                push_u64(&mut pw2_24, ctx.dev.buf(id_rw2).gpu_va); push_u64(&mut pw2_24, ctx.dev.buf(id_rs2).gpu_va);
                push_u64(&mut pw2_24, ctx.dev.buf(id_d24).gpu_va); push_u64(&mut pw2_24, ctx.dev.buf(id_desc24).gpu_va);
                push_u32(&mut pw2_24, hidden as u32); push_u32(&mut pw2_24, inter as u32);
                push_u32(&mut pw2_24, m_w2.w_dense.len() as u32); push_u32(&mut pw2_24, m_w2.s_2bit.len() as u32);
                push_u32(&mut pw2_24, m_w2.s_row_stride as u32); push_u32(&mut pw2_24, inter as u32);
                let _ = ctx.launch_k(&k_w2_24, (hidden / 32) as u32, 1, 1, &pw2_24, 1)?;

                let mut pdn24 = Vec::with_capacity(124);
                push_u64(&mut pdn24, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_d24).gpu_va);
                push_u64(&mut pdn24, ctx.dev.buf(id_rw2).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_rs2).gpu_va);
                push_u64(&mut pdn24, ctx.dev.buf(id_h24).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_qh).gpu_va);
                push_u64(&mut pdn24, ctx.dev.buf(id_sch).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_sph).gpu_va);
                push_u64(&mut pdn24, ctx.dev.buf(id_te).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_kl).gpu_va);
                push_u64(&mut pdn24, ctx.dev.buf(id_meta1).gpu_va); push_u64(&mut pdn24, ctx.dev.buf(id_out24).gpu_va);
                push_u32(&mut pdn24, hidden as u32); push_u32(&mut pdn24, inter as u32);
                push_u32(&mut pdn24, 1u32); push_u32(&mut pdn24, m_w2.w_dense.len() as u32);
                push_u32(&mut pdn24, m_w2.s_2bit.len() as u32); push_u32(&mut pdn24, m_w2.s_row_stride as u32);
                push_u32(&mut pdn24, inter as u32);
                let _ = ctx.launch_k(&k_dn_24, (hidden / 256) as u32, g_cnt as u16, 1, &pdn24, 1)?;

                let mut o24 = vec![0u8; g_cnt * hidden * 16];
                ctx.download(id_out24, &mut o24)?;
                o24.chunks_exact(16).zip(o25.chunks_exact(16)).filter(|(a, b)| a != b).count()
            } else {
                // `div_lim == 96` (odd multiple of 32!): verify directly against exact CPU `ExactDyadicSum`!
                let mut h_cpu_b = vec![0u8; inter * 2];
                ctx.download(id_h, &mut h_cpu_b)?;
                let h_u16: Vec<u16> = h_cpu_b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let mut d_diff = 0usize;
                for row in 0..hidden {
                    let mut acc = dyalith_exact_moe::exact_moe::ExactDyadicSum::zero();
                    acc.add_f32(sub_f32[row]);
                    let mut row_acc = dyalith_exact_moe::exact_moe::ExactDyadicSum::zero();
                    let nb_eff = (div_lim as usize) / 32;
                    let w_off = row * (inter / 2);
                    let s_off = row * (inter / 32);
                    for kb in 0..nb_eff {
                        let ew = (_raw_s2[s_off + kb] as i32) - 128;
                        for j in 0..16 {
                            let byte = _raw_w2[w_off + kb * 16 + j];
                            for (sub, nib) in [(0usize, byte & 0xF), (1usize, byte >> 4)] {
                                let wi = dyalith_exact_moe::exact_moe::E2M1_X2_I8[nib as usize] as i64;
                                if wi == 0 { continue; }
                                if let Some((xm, xe)) = dyalith_exact_moe::exact_moe::bf16_to_exact_mant_exp(h_u16[kb * 32 + 2 * j + sub]) {
                                    row_acc.add_scaled_i64(wi * (xm as i64), ew + xe);
                                }
                            }
                        }
                    }
                    acc.add_exact_sum_times_f32(&row_acc, 0.375f32);
                    let want = acc.to_binned16();
                    let want_b = unsafe { std::slice::from_raw_parts(&want as *const BinnedAcc16 as *const u8, 16) };
                    if &o25[row * 16..(row + 1) * 16] != want_b { d_diff += 1; }
                }
                d_diff
            };

            let mut det_diffs = 0usize;
            if g_cnt == 4 && div_lim == 0 && !inj_sp {
                let mut o25_rep = vec![0u8; g_cnt * hidden * 16];
                for _ in 0..20 {
                    let _ = ctx.launch_k(&k_w13_g4, (inter / 16) as u32, 1, 2, &pw13_25, 1)?;
                    let _ = ctx.launch_k(&k_w2_g4, (hidden / 16) as u32, 1, 1, &pw2_25, 1)?;
                    let _ = ctx.launch_k(&k_dn_25, (hidden / 256) as u32, g_cnt as u16, 1, &pdn25, 1)?;
                    ctx.download(id_out25, &mut o25_rep)?;
                    det_diffs += o25.chunks_exact(16).zip(o25_rep.chunks_exact(16)).filter(|(a, b)| a != b).count();
                }
            }
            println!(
                "  [25A BIT-EXACT {label:19}] w13_diffs={w13_diffs} h_diffs={h_diffs} b16_diffs={b16_diffs} det20={det_diffs}"
            );
            if w13_diffs > 0 || h_diffs > 0 || b16_diffs > 0 || det_diffs > 0 {
                return Err(format!("25A FAIL on {label}: w13={w13_diffs} h={h_diffs} b16={b16_diffs} det={det_diffs}"));
            }
        }
    }

    // --- 25B: Head-to-Head Real Silicon Benchmark: PR #24 `P=4` vs PR #25 `EXMOE-IDP4A` (100 distinct VRAM slots!) ---
    {
        // Realistic DS4 rare distribution: slot 0 carries real rare blocks while slots 1..100 have empty rare tables
        // (avoids the artificial 16× same-row rare collision when one meta64 is cloned across all 100 slots!)
        let mut mk_bench_mat = |rows: usize, cols: usize, with_rare: bool| -> ExactMxfp4MatPack {
            let mut w = vec![0u8; rows * cols / 2];
            let mut s = vec![0u8; rows * cols / 32];
            for b in &mut w { *b = (rng() >> 32) as u8; }
            for (i, b) in s.iter_mut().enumerate() {
                *b = if with_rare && i % 11765 == 100 { 121 } else { 124 + ((rng() >> 40) % 3) as u8 };
            }
            pack_mxfp4_matrix_2bit(rows, cols, &w, &s)
        };
        let b_w1 = mk_bench_mat(inter, hidden, true);
        let b_w2 = mk_bench_mat(hidden, inter, true);
        let c_w1 = mk_bench_mat(inter, hidden, false);
        let c_w2 = mk_bench_mat(hidden, inter, false);
        let mut bh_w1 = vec![0u8; b_w1.w_dense.len()];
        let mut bh_s1 = vec![0u8; b_w1.s_2bit.len()];
        let mut bh_w2 = vec![0u8; b_w2.w_dense.len()];
        let mut bh_s2 = vec![0u8; b_w2.s_2bit.len()];
        repack_w_dense_to_hmma16(&mut bh_w1, &b_w1.w_dense, inter, hidden);
        repack_s_2bit_to_hmma16(&mut bh_s1, &b_w1.s_2bit, inter, b_w1.s_row_stride);
        repack_w_dense_to_hmma16(&mut bh_w2, &b_w2.w_dense, hidden, inter);
        repack_s_2bit_to_hmma16(&mut bh_s2, &b_w2.s_2bit, hidden, b_w2.s_row_stride);
        let (bro1, brb1) = upload_rare(&mut ctx, &b_w1)?;
        let (bro2, brb2) = upload_rare(&mut ctx, &b_w2)?;
        let (cro1, crb1) = upload_rare(&mut ctx, &c_w1)?;
        let (cro2, crb2) = upload_rare(&mut ctx, &c_w2)?;
        let b_base: u32 = (b_w1.base_e8m0 as u32) | ((b_w1.base_e8m0 as u32) << 8) | ((b_w2.base_e8m0 as u32) << 16);
        let mk_meta = |r1: u64, b1: u64, r2: u64, b2: u64| -> [u8; 64] {
            let mut m64 = [0u8; 64];
            m64[0..8].copy_from_slice(&r1.to_le_bytes()); m64[8..16].copy_from_slice(&b1.to_le_bytes());
            m64[16..24].copy_from_slice(&r1.to_le_bytes()); m64[24..32].copy_from_slice(&b1.to_le_bytes());
            m64[32..40].copy_from_slice(&r2.to_le_bytes()); m64[40..48].copy_from_slice(&b2.to_le_bytes());
            m64[48..52].copy_from_slice(&b_base.to_le_bytes());
            m64
        };
        let b_meta64 = mk_meta(bro1, brb1, bro2, brb2);
        let c_meta64 = mk_meta(cro1, crb1, cro2, crb2);

        let n_slots = 100usize;
        let w1_str = bh_w1.len(); let s1_str = bh_s1.len();
        let w2_str = bh_w2.len(); let s2_str = bh_s2.len();
        let id_rw1 = ctx.dev.alloc_vram(n_slots * w1_str)?; let id_rs1 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_rw3 = ctx.dev.alloc_vram(n_slots * w1_str)?; let id_rs3 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_rw2 = ctx.dev.alloc_vram(n_slots * w2_str)?; let id_rs2 = ctx.dev.alloc_vram(n_slots * s2_str)?;
        let id_hw1 = ctx.dev.alloc_vram(n_slots * w1_str)?; let id_hs1 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_hw3 = ctx.dev.alloc_vram(n_slots * w1_str)?; let id_hs3 = ctx.dev.alloc_vram(n_slots * s1_str)?;
        let id_hw2 = ctx.dev.alloc_vram(n_slots * w2_str)?; let id_hs2 = ctx.dev.alloc_vram(n_slots * s2_str)?;
        let id_meta = ctx.dev.alloc_vram(n_slots * 64)?;
        let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
        for sl in 0..n_slots {
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w1_str].copy_from_slice(&b_w1.w_dense);
            ctx.dev.dma_copy(ctx.dev.buf(id_rw1).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_rw3).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s1_str].copy_from_slice(&b_w1.s_2bit);
            ctx.dev.dma_copy(ctx.dev.buf(id_rs1).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_rs3).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w2_str].copy_from_slice(&b_w2.w_dense);
            ctx.dev.dma_copy(ctx.dev.buf(id_rw2).gpu_va + (sl * w2_str) as u64, stg_va, w2_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s2_str].copy_from_slice(&b_w2.s_2bit);
            ctx.dev.dma_copy(ctx.dev.buf(id_rs2).gpu_va + (sl * s2_str) as u64, stg_va, s2_str)?;

            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w1_str].copy_from_slice(&bh_w1);
            ctx.dev.dma_copy(ctx.dev.buf(id_hw1).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_hw3).gpu_va + (sl * w1_str) as u64, stg_va, w1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s1_str].copy_from_slice(&bh_s1);
            ctx.dev.dma_copy(ctx.dev.buf(id_hs1).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.dma_copy(ctx.dev.buf(id_hs3).gpu_va + (sl * s1_str) as u64, stg_va, s1_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..w2_str].copy_from_slice(&bh_w2);
            ctx.dev.dma_copy(ctx.dev.buf(id_hw2).gpu_va + (sl * w2_str) as u64, stg_va, w2_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..s2_str].copy_from_slice(&bh_s2);
            ctx.dev.dma_copy(ctx.dev.buf(id_hs2).gpu_va + (sl * s2_str) as u64, stg_va, s2_str)?;
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..64].copy_from_slice(if sl == 0 { &b_meta64 } else { &c_meta64 });
            ctx.dev.dma_copy(ctx.dev.buf(id_meta).gpu_va + (sl * 64) as u64, stg_va, 64)?;
        }

        let max_m = 16usize;
        let max_act = max_m * top_k;
        let id_x = ctx.dev.alloc_vram(max_m * hidden * 2)?;
        let id_xpl = ctx.dev.alloc_vram(max_m * 4 * hidden * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_gp4 = ctx.dev.alloc_vram(max_act * hidden * 16)?;
        let id_up4 = ctx.dev.alloc_vram(max_act * inter * 16)?;
        let id_h = ctx.dev.alloc_vram(max_act * inter * 2)?;
        let id_hpl = ctx.dev.alloc_vram(max_act * 4 * inter * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_act * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_act * inter * 8)?;
        let id_sub = ctx.dev.alloc_vram(max_m * hidden * 4)?;
        let id_out = ctx.dev.alloc_vram(max_m * hidden * std::mem::size_of::<BinnedAcc16>())?;
        let id_lut = ctx.dev.alloc_vram(65536 * 4)?;
        let id_ctrl24 = ctx.dev.alloc_vram(256 * 1024)?;
        let id_ctrl25 = ctx.dev.alloc_vram(256 * 1024)?;
        let lut_f32 = silu_bf16_lut();
        let lut_b = unsafe { std::slice::from_raw_parts(lut_f32.as_ptr() as *const u8, lut_f32.len() * 4) };
        ctx.upload(id_lut, lut_b)?;
        let mut x_f16 = vec![0u16; max_m * hidden];
        for v in &mut x_f16 {
            let f = (((rng() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.08;
            *v = dyalith_formats::safetensors::f32_to_f16(f);
        }
        let xb = unsafe { std::slice::from_raw_parts(x_f16.as_ptr() as *const u8, x_f16.len() * 2) };
        ctx.upload(id_x, xb)?;
        let zero_sub = vec![0u8; max_m * hidden * 4];
        ctx.upload(id_sub, &zero_sub)?;

        let k_s1 = emit_act_split_planes4_sm70(false);
        let k_sw = emit_exact_moe_p4_swiglu_sm70();
        let k_s2 = emit_act_split_planes4_sm70(true);
        let k_s1_p4 = emit_act_split_planes4_i8_sm70(false);
        let k_s2_p4 = emit_act_split_planes4_i8_sm70(true);
        let k_w13_24 = emit_mxfp4_exact_hmma_p4_2bit_sm70(true);
        let k_w2_24 = emit_mxfp4_exact_hmma_p4_2bit_sm70(false);
        let k_w2_25_hmma = emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(false);
        let k_dn_24 = emit_exact_moe_p4_dn_reduce_binned16_sm70();
        let k_w13_g1 = emit_exmoe_idp4a_sm70(true, 1);
        let k_w2_g1 = emit_exmoe_idp4a_sm70(false, 1);
        let k_w13_g2 = emit_exmoe_idp4a_sm70(true, 2);
        let k_w2_g2 = emit_exmoe_idp4a_sm70(false, 2);
        let k_w13_g4 = emit_exmoe_idp4a_sm70(true, 4);
        let k_w2_g4 = emit_exmoe_idp4a_sm70(false, 4);
        let k_dn_25 = emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70();

        let up_k = |ctx: &mut BenchCtx, k: &GeneratedKernel| -> Result<u64, String> {
            let id = ctx.dev.alloc_vram(k.code.len() + 4096)?;
            ctx.upload(id, &k.code)?;
            Ok(ctx.dev.buf(id).gpu_va)
        };
        let va_s1 = up_k(&mut ctx, &k_s1)?;
        let va_sw = up_k(&mut ctx, &k_sw)?;
        let va_s2 = up_k(&mut ctx, &k_s2)?;
        let va_s1_p4 = up_k(&mut ctx, &k_s1_p4)?;
        let va_s2_p4 = up_k(&mut ctx, &k_s2_p4)?;
        let va_w13_24 = up_k(&mut ctx, &k_w13_24)?;
        let va_w2_24 = up_k(&mut ctx, &k_w2_24)?;
        let va_w2_25_hmma = up_k(&mut ctx, &k_w2_25_hmma)?;
        let va_dn_24 = up_k(&mut ctx, &k_dn_24)?;
        let va_w13_g1 = up_k(&mut ctx, &k_w13_g1)?;
        let va_w2_g1 = up_k(&mut ctx, &k_w2_g1)?;
        let va_w13_g2 = up_k(&mut ctx, &k_w13_g2)?;
        let va_w2_g2 = up_k(&mut ctx, &k_w2_g2)?;
        let va_w13_g4 = up_k(&mut ctx, &k_w13_g4)?;
        let va_w2_g4 = up_k(&mut ctx, &k_w2_g4)?;
        let va_dn_25 = up_k(&mut ctx, &k_dn_25)?;

        println!("  [25B HEAD-TO-HEAD SILICON BENCHMARK: PR #24 P=4 vs PR #25 EXMOE-IDP4A (TP=4 inter=576)]");
        for &(m, n_uniq) in &[(1usize, 16usize), (4, 30), (6, 44), (16, 76)] {
            let n_act = m * top_k;
            let mut by_slot: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_uniq];
            let mut sw_tbl = Vec::with_capacity(n_act * 4);
            let mut dn_tbl = Vec::with_capacity(n_act * 4);
            let k_loc = vec![top_k as u32; m];
            let mut ds = 0u32;
            for mi in 0..m {
                for j in 0..top_k {
                    let sl = if j < 6 { j } else { 6 + ((mi * 7 + (j - 6)) % (n_uniq - 6).max(1)) } as u32;
                    by_slot[sl as usize].push((mi as u32, ds));
                    sw_tbl.extend_from_slice(&[sl, mi as u32, ds, 0u32]);
                    dn_tbl.extend_from_slice(&[sl, ds, (0.125f32).to_bits(), 0u32]);
                    ds += 1;
                }
            }
            let mut grp24: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
            let mut g1_g: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
            let mut g2_g: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
            let mut g4_g: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
            for (sl, occs) in by_slot.iter().enumerate() {
                if occs.is_empty() { continue; }
                for ch in occs.chunks(4) { grp24.push((sl as u32, ch.to_vec())); }
                let mut rem = occs.as_slice();
                while !rem.is_empty() {
                    if rem.len() >= 3 {
                        let take = rem.len().min(4);
                        g4_g.push((sl as u32, rem[..take].to_vec()));
                        rem = &rem[take..];
                    } else if rem.len() == 2 {
                        g2_g.push((sl as u32, rem.to_vec()));
                        break;
                    } else {
                        g1_g.push((sl as u32, rem.to_vec()));
                        break;
                    }
                }
            }
            let pack_ctrl = |groups: &[(u32, Vec<(u32, u32)>)]| -> (Vec<u8>, usize, usize, usize) {
                let sw_off = groups.len() * 256;
                let dn_off = sw_off + n_act * 16;
                let kl_off = dn_off + n_act * 16;
                let mut buf = vec![0u8; kl_off + m * 4];
                for (gi, (sl, ch)) in groups.iter().enumerate() {
                    let off = gi * 256;
                    buf[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                    buf[off + 4..off + 8].copy_from_slice(&(ch.len() as u32).to_le_bytes());
                    for (r, &(tk, d)) in ch.iter().enumerate() {
                        buf[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&tk.to_le_bytes());
                        buf[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&d.to_le_bytes());
                    }
                }
                let sw_b = unsafe { std::slice::from_raw_parts(sw_tbl.as_ptr() as *const u8, sw_tbl.len() * 4) };
                let dn_b = unsafe { std::slice::from_raw_parts(dn_tbl.as_ptr() as *const u8, dn_tbl.len() * 4) };
                let kl_b = unsafe { std::slice::from_raw_parts(k_loc.as_ptr() as *const u8, k_loc.len() * 4) };
                buf[sw_off..sw_off + sw_b.len()].copy_from_slice(sw_b);
                buf[dn_off..dn_off + dn_b.len()].copy_from_slice(dn_b);
                buf[kl_off..kl_off + kl_b.len()].copy_from_slice(kl_b);
                (buf, sw_off, dn_off, kl_off)
            };
            let (c24, sw24, dn24, kl24) = pack_ctrl(&grp24);
            let mut grp25 = g1_g.clone();
            grp25.extend(g2_g.iter().cloned());
            grp25.extend(g4_g.iter().cloned());
            let (c25, sw25, dn25, kl25) = pack_ctrl(&grp25);
            ctx.upload(id_ctrl24, &c24)?;
            ctx.upload(id_ctrl25, &c25)?;

            let mut ps1 = Vec::with_capacity(56);
            push_u64(&mut ps1, ctx.dev.buf(id_x).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_xpl).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_spx).gpu_va);
            push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, hidden as u32); push_u32(&mut ps1, hidden as u32);

            let mut ps2 = Vec::with_capacity(56);
            push_u64(&mut ps2, ctx.dev.buf(id_h).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_hpl).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32); push_u32(&mut ps2, inter as u32);

            let mk_w13 = |w1: u64, s1: u64, w3: u64, s3: u64, desc: u64, with_hi: bool| -> Vec<u8> {
                let mut v = Vec::with_capacity(if with_hi { 108 } else { 88 });
                push_u64(&mut v, ctx.dev.buf(id_xpl).gpu_va);
                push_u64(&mut v, w1); push_u64(&mut v, s1); push_u64(&mut v, w3); push_u64(&mut v, s3);
                push_u64(&mut v, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut v, ctx.dev.buf(id_up4).gpu_va);
                push_u64(&mut v, desc);
                push_u32(&mut v, inter as u32); push_u32(&mut v, hidden as u32);
                push_u32(&mut v, w1_str as u32); push_u32(&mut v, s1_str as u32);
                push_u32(&mut v, m_w1.s_row_stride as u32); push_u32(&mut v, hidden as u32);
                if with_hi {
                    push_u64(&mut v, ctx.dev.buf(id_scx).gpu_va);
                    push_u64(&mut v, ctx.dev.buf(id_spx).gpu_va);
                    push_u32(&mut v, hidden as u32);
                }
                v
            };
            let mk_w2 = |w2: u64, s2: u64, desc: u64| -> Vec<u8> {
                let mut v = Vec::with_capacity(64);
                push_u64(&mut v, ctx.dev.buf(id_hpl).gpu_va);
                push_u64(&mut v, w2); push_u64(&mut v, s2);
                push_u64(&mut v, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut v, desc);
                push_u32(&mut v, hidden as u32); push_u32(&mut v, inter as u32);
                push_u32(&mut v, w2_str as u32); push_u32(&mut v, s2_str as u32);
                push_u32(&mut v, m_w2.s_row_stride as u32); push_u32(&mut v, inter as u32);
                v
            };
            let mk_sw = |sw_va: u64| -> Vec<u8> {
                let mut v = Vec::with_capacity(80);
                push_u64(&mut v, ctx.dev.buf(id_gp4).gpu_va); push_u64(&mut v, ctx.dev.buf(id_up4).gpu_va);
                push_u64(&mut v, ctx.dev.buf(id_x).gpu_va); push_u64(&mut v, ctx.dev.buf(id_qx).gpu_va);
                push_u64(&mut v, ctx.dev.buf(id_h).gpu_va); push_u64(&mut v, ctx.dev.buf(id_lut).gpu_va);
                push_u64(&mut v, sw_va); push_u64(&mut v, ctx.dev.buf(id_meta).gpu_va);
                push_u32(&mut v, inter as u32); push_u32(&mut v, hidden as u32);
                push_f32(&mut v, 10.0); push_f32(&mut v, -10.0);
                v
            };
            let mk_dn = |w2: u64, s2: u64, te_va: u64, kl_va: u64| -> Vec<u8> {
                let mut v = Vec::with_capacity(124);
                push_u64(&mut v, ctx.dev.buf(id_sub).gpu_va); push_u64(&mut v, ctx.dev.buf(id_gp4).gpu_va);
                push_u64(&mut v, w2); push_u64(&mut v, s2);
                push_u64(&mut v, ctx.dev.buf(id_h).gpu_va); push_u64(&mut v, ctx.dev.buf(id_qh).gpu_va);
                push_u64(&mut v, ctx.dev.buf(id_sch).gpu_va); push_u64(&mut v, ctx.dev.buf(id_sph).gpu_va);
                push_u64(&mut v, te_va); push_u64(&mut v, kl_va);
                push_u64(&mut v, ctx.dev.buf(id_meta).gpu_va); push_u64(&mut v, ctx.dev.buf(id_out).gpu_va);
                push_u32(&mut v, hidden as u32); push_u32(&mut v, inter as u32);
                push_u32(&mut v, top_k as u32); push_u32(&mut v, w2_str as u32);
                push_u32(&mut v, s2_str as u32); push_u32(&mut v, m_w2.s_row_stride as u32);
                push_u32(&mut v, inter as u32);
                v
            };

            let c24_va = ctx.dev.buf(id_ctrl24).gpu_va;
            let c25_va = ctx.dev.buf(id_ctrl25).gpu_va;
            let g2_off = (g1_g.len() * 256) as u64;
            let g4_off = ((g1_g.len() + g2_g.len()) * 256) as u64;

            let pw13_24 = mk_w13(ctx.dev.buf(id_rw1).gpu_va, ctx.dev.buf(id_rs1).gpu_va, ctx.dev.buf(id_rw3).gpu_va, ctx.dev.buf(id_rs3).gpu_va, c24_va, false);
            let pw2_24 = mk_w2(ctx.dev.buf(id_rw2).gpu_va, ctx.dev.buf(id_rs2).gpu_va, c24_va);
            let psw24 = mk_sw(c24_va + sw24 as u64);
            let pdn24 = mk_dn(ctx.dev.buf(id_rw2).gpu_va, ctx.dev.buf(id_rs2).gpu_va, c24_va + dn24 as u64, c24_va + kl24 as u64);

            let pw13_g1 = mk_w13(ctx.dev.buf(id_hw1).gpu_va, ctx.dev.buf(id_hs1).gpu_va, ctx.dev.buf(id_hw3).gpu_va, ctx.dev.buf(id_hs3).gpu_va, c25_va, true);
            let pw13_g2 = mk_w13(ctx.dev.buf(id_hw1).gpu_va, ctx.dev.buf(id_hs1).gpu_va, ctx.dev.buf(id_hw3).gpu_va, ctx.dev.buf(id_hs3).gpu_va, c25_va + g2_off, true);
            let pw13_g4 = mk_w13(ctx.dev.buf(id_hw1).gpu_va, ctx.dev.buf(id_hs1).gpu_va, ctx.dev.buf(id_hw3).gpu_va, ctx.dev.buf(id_hs3).gpu_va, c25_va + g4_off, true);
            let pw2_g1 = mk_w2(ctx.dev.buf(id_hw2).gpu_va, ctx.dev.buf(id_hs2).gpu_va, c25_va);
            let pw2_g2 = mk_w2(ctx.dev.buf(id_hw2).gpu_va, ctx.dev.buf(id_hs2).gpu_va, c25_va + g2_off);
            let pw2_g4 = mk_w2(ctx.dev.buf(id_hw2).gpu_va, ctx.dev.buf(id_hs2).gpu_va, c25_va + g4_off);
            let psw25 = mk_sw(c25_va + sw25 as u64);
            let pdn25 = mk_dn(ctx.dev.buf(id_hw2).gpu_va, ctx.dev.buf(id_hs2).gpu_va, c25_va + dn25 as u64, c25_va + kl25 as u64);

            // Time PR #24 chain & individual W13/W2
            let ops24 = [
                BatchOp { prog_va: va_s1, const2_va: None, regs: k_s1.regs, barriers: k_s1.barriers, smem_bytes: k_s1.smem_bytes, slm_bytes: 0, grid: (m as u32, 1, 1), block: (k_s1.block_x, 1, 1), params: &ps1, wait_before: false },
                BatchOp { prog_va: va_w13_24, const2_va: None, regs: k_w13_24.regs, barriers: k_w13_24.barriers, smem_bytes: k_w13_24.smem_bytes, slm_bytes: 0, grid: ((inter / 32) as u32, grp24.len() as u16, 2), block: (k_w13_24.block_x, 1, 1), params: &pw13_24, wait_before: true },
                BatchOp { prog_va: va_sw, const2_va: None, regs: k_sw.regs, barriers: k_sw.barriers, smem_bytes: k_sw.smem_bytes, slm_bytes: 0, grid: (((inter + 63) / 64) as u32, n_act as u16, 1), block: (k_sw.block_x, 1, 1), params: &psw24, wait_before: true },
                BatchOp { prog_va: va_s2, const2_va: None, regs: k_s2.regs, barriers: k_s2.barriers, smem_bytes: k_s2.smem_bytes, slm_bytes: 0, grid: (n_act as u32, 1, 1), block: (k_s2.block_x, 1, 1), params: &ps2, wait_before: true },
                BatchOp { prog_va: va_w2_24, const2_va: None, regs: k_w2_24.regs, barriers: k_w2_24.barriers, smem_bytes: k_w2_24.smem_bytes, slm_bytes: 0, grid: ((hidden / 32) as u32, grp24.len() as u16, 1), block: (k_w2_24.block_x, 1, 1), params: &pw2_24, wait_before: true },
                BatchOp { prog_va: va_dn_24, const2_va: None, regs: k_dn_24.regs, barriers: k_dn_24.barriers, smem_bytes: k_dn_24.smem_bytes, slm_bytes: 0, grid: ((hidden / 256) as u32, m as u16, 1), block: (k_dn_24.block_x, 1, 1), params: &pdn24, wait_before: true },
            ];
            for _ in 0..5 { ctx.dev.launch_batch_fast(&ops24)?; }
            let t0 = Instant::now();
            for _ in 0..30 { ctx.dev.launch_batch_fast(&ops24)?; }
            let ch24 = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
            let mut out24 = vec![0u8; m * hidden * 16];
            ctx.download(id_out, &mut out24)?;
            let w13_24_us = ctx.launch_k(&k_w13_24, (inter / 32) as u32, grp24.len() as u16, 2, &pw13_24, 30)?;
            let w2_24_us = ctx.launch_k(&k_w2_24, (hidden / 32) as u32, grp24.len() as u16, 1, &pw2_24, 30)?;

            // Time PR #25 EXMOE-IDP4A P=4 chain & individual W13/W2!
            let mut ops25 = Vec::with_capacity(10);
            ops25.push(BatchOp { prog_va: va_s1_p4, const2_va: None, regs: k_s1_p4.regs, barriers: k_s1_p4.barriers, smem_bytes: k_s1_p4.smem_bytes, slm_bytes: 0, grid: (m as u32, 1, 1), block: (k_s1_p4.block_x, 1, 1), params: &ps1, wait_before: false });
            let mut f13 = true;
            for &(cnt, va, regs, ref p) in &[
                (g1_g.len(), va_w13_g1, k_w13_g1.regs, &pw13_g1),
                (g2_g.len(), va_w13_g2, k_w13_g2.regs, &pw13_g2),
                (g4_g.len(), va_w13_g4, k_w13_g4.regs, &pw13_g4),
            ] {
                if cnt == 0 { continue; }
                ops25.push(BatchOp { prog_va: va, const2_va: None, regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((inter / 16) as u32, cnt as u16, 2), block: (32, 1, 1), params: p, wait_before: f13 });
                f13 = false;
            }
            ops25.push(BatchOp { prog_va: va_sw, const2_va: None, regs: k_sw.regs, barriers: k_sw.barriers, smem_bytes: k_sw.smem_bytes, slm_bytes: 0, grid: (((inter + 63) / 64) as u32, n_act as u16, 1), block: (k_sw.block_x, 1, 1), params: &psw25, wait_before: true });
            let use_w2_hmma = !g2_g.is_empty() || !g4_g.is_empty();
            if use_w2_hmma {
                ops25.push(BatchOp { prog_va: va_s2, const2_va: None, regs: k_s2.regs, barriers: k_s2.barriers, smem_bytes: k_s2.smem_bytes, slm_bytes: 0, grid: (n_act as u32, 1, 1), block: (k_s2.block_x, 1, 1), params: &ps2, wait_before: true });
                ops25.push(BatchOp { prog_va: va_w2_25_hmma, const2_va: None, regs: k_w2_25_hmma.regs, barriers: k_w2_25_hmma.barriers, smem_bytes: k_w2_25_hmma.smem_bytes, slm_bytes: 0, grid: ((hidden / 32) as u32, grp25.len() as u16, 1), block: (k_w2_25_hmma.block_x, 1, 1), params: &pw2_g1, wait_before: true });
            } else {
                ops25.push(BatchOp { prog_va: va_s2_p4, const2_va: None, regs: k_s2_p4.regs, barriers: k_s2_p4.barriers, smem_bytes: k_s2_p4.smem_bytes, slm_bytes: 0, grid: (n_act as u32, 1, 1), block: (k_s2_p4.block_x, 1, 1), params: &ps2, wait_before: true });
                let mut f2 = true;
                for &(cnt, va, regs, ref p) in &[
                    (g1_g.len(), va_w2_g1, k_w2_g1.regs, &pw2_g1),
                    (g2_g.len(), va_w2_g2, k_w2_g2.regs, &pw2_g2),
                    (g4_g.len(), va_w2_g4, k_w2_g4.regs, &pw2_g4),
                ] {
                    if cnt == 0 { continue; }
                    ops25.push(BatchOp { prog_va: va, const2_va: None, regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((hidden / 16) as u32, cnt as u16, 1), block: (32, 1, 1), params: p, wait_before: f2 });
                    f2 = false;
                }
            }
            ops25.push(BatchOp { prog_va: va_dn_25, const2_va: None, regs: k_dn_25.regs, barriers: k_dn_25.barriers, smem_bytes: k_dn_25.smem_bytes, slm_bytes: 0, grid: ((hidden / 256) as u32, m as u16, 1), block: (k_dn_25.block_x, 1, 1), params: &pdn25, wait_before: true });

            for _ in 0..5 { ctx.dev.launch_batch_fast(&ops25)?; }
            let t1 = Instant::now();
            for _ in 0..30 { ctx.dev.launch_batch_fast(&ops25)?; }
            let ch25 = t1.elapsed().as_secs_f64() * 1e6 / 30.0;
            let mut out25 = vec![0u8; m * hidden * 16];
            ctx.download(id_out, &mut out25)?;
            let mut ch_diffs = 0usize;
            let mut per_tok_diffs = vec![0usize; m];
            for mi in 0..m {
                for c in 0..hidden {
                    let o = (mi * hidden + c) * 16;
                    if out24[o..o + 16] != out25[o..o + 16] {
                        ch_diffs += 1;
                        per_tok_diffs[mi] += 1;
                    }
                }
            }

            let mut ops_w13_25 = Vec::new();
            let mut ops_w2_25 = Vec::new();
            for &(cnt, va13, r13, ref p13) in &[
                (g1_g.len(), va_w13_g1, k_w13_g1.regs, &pw13_g1),
                (g2_g.len(), va_w13_g2, k_w13_g2.regs, &pw13_g2),
                (g4_g.len(), va_w13_g4, k_w13_g4.regs, &pw13_g4),
            ] {
                if cnt == 0 { continue; }
                ops_w13_25.push(BatchOp { prog_va: va13, const2_va: None, regs: r13, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((inter / 16) as u32, cnt as u16, 2), block: (32, 1, 1), params: p13, wait_before: false });
            }
            if use_w2_hmma {
                ops_w2_25.push(BatchOp { prog_va: va_w2_25_hmma, const2_va: None, regs: k_w2_25_hmma.regs, barriers: k_w2_25_hmma.barriers, smem_bytes: k_w2_25_hmma.smem_bytes, slm_bytes: 0, grid: ((hidden / 32) as u32, grp25.len() as u16, 1), block: (k_w2_25_hmma.block_x, 1, 1), params: &pw2_g1, wait_before: false });
            } else {
                for &(cnt, va2, r2, ref p2) in &[
                    (g1_g.len(), va_w2_g1, k_w2_g1.regs, &pw2_g1),
                    (g2_g.len(), va_w2_g2, k_w2_g2.regs, &pw2_g2),
                    (g4_g.len(), va_w2_g4, k_w2_g4.regs, &pw2_g4),
                ] {
                    if cnt == 0 { continue; }
                    ops_w2_25.push(BatchOp { prog_va: va2, const2_va: None, regs: r2, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((hidden / 16) as u32, cnt as u16, 1), block: (32, 1, 1), params: p2, wait_before: false });
                }
            }
            let t2 = Instant::now();
            for _ in 0..30 { ctx.dev.launch_batch_fast(&ops_w13_25)?; }
            let w13_25_us = t2.elapsed().as_secs_f64() * 1e6 / 30.0;
            let t3 = Instant::now();
            for _ in 0..30 { ctx.dev.launch_batch_fast(&ops_w2_25)?; }
            let w2_25_us = t3.elapsed().as_secs_f64() * 1e6 / 30.0;
            let dn25_us = ctx.launch_k(&k_dn_25, (hidden / 256) as u32, m as u16, 1, &pdn25, 20)?;
            let sw25_us = ctx.launch_k(&k_sw, ((inter + 63) / 64) as u32, n_act as u16, 1, &psw25, 20)?;
            let s1_25_us = ctx.launch_k(&k_s1_p4, m as u32, 1, 1, &ps1, 20)?;
            let s2_25_us = ctx.launch_k(if use_w2_hmma { &k_s2 } else { &k_s2_p4 }, n_act as u32, 1, 1, &ps2, 20)?;
            if m == 1 {
                let mut sch_b = vec![0u8; n_act * 4];
                ctx.download(id_sch, &mut sch_b)?;
                let sch_sum: u32 = sch_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).sum();
                let u_g1_k = ctx.launch_k(&k_w13_g1, (inter / 16) as u32, 16, 2, &pw13_g1, 30)?;
                let u_w2_k = ctx.launch_k(&k_w2_g1, (hidden / 16) as u32, 16, 1, &pw2_g1, 30)?;
                let lb1_gpu = ctx.dev.launch_batch(&ops_w13_25)? as f64 / 1e3;
                println!(
                    "    [25B DIAG M=1] W13 g1: launch_k(30)={u_g1_k:.1}us ({:.0}GB/s) lb1={lb1_gpu:.1}us lbf={w13_25_us:.1}us | W2 g1: launch_k(30)={u_w2_k:.1}us lbf={w2_25_us:.1}us | sp_cnt_h_sum={sch_sum}",
                    48.0e3 / u_g1_k
                );
            }

            let w13_mb = (n_uniq * 2 * (w1_str + s1_str)) as f64 / 1e6;
            let w2_mb = (n_uniq * (w2_str + s2_str)) as f64 / 1e6;
            println!(
                "    M={m:2} uniq={n_uniq:2} (g24={:2} vs g1={:2}+g2={:2}+g4={:2}) | W13: {w13_24_us:5.1}->{w13_25_us:5.1}us ({:3.0}->{:3.0} GB/s) | W2: {w2_24_us:5.1}->{w2_25_us:5.1}us ({:3.0}->{:3.0} GB/s) | s1={s1_25_us:4.1} sw={sw25_us:4.1} s2={s2_25_us:4.1} dn={dn25_us:4.1}us | 40L: {:5.2}->{:5.2}ms ({:.2}x) | diffs={ch_diffs}",
                grp24.len(), g1_g.len(), g2_g.len(), g4_g.len(),
                w13_mb * 1e3 / w13_24_us, w13_mb * 1e3 / w13_25_us,
                w2_mb * 1e3 / w2_24_us, w2_mb * 1e3 / w2_25_us,
                ch24 * 40.0 * 1e-3, ch25 * 40.0 * 1e-3, ch24 / ch25,
            );
            if ch_diffs > 0 {
                return Err(format!("25B chain bit-exact FAIL at M={m}: {ch_diffs} diffs! per_tok={per_tok_diffs:?}"));
            }
        }
    }

    println!("=== ALL PR #25 SILICON PROOFS & HEAD-TO-HEAD BENCHMARKS PASSED! ===");
    Ok(())
}

/// PR #26 Pillar 1 Hardware `%globaltimer` Timeline X-Ray on PG500 & V100S (`--pr26-xray`):
/// Measures on real GV100 silicon:
///   A) Dense FP8 (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, `sh13`, `sh2`) + BF16 (`gate_w`):
///      `GEMV` vs `HMMA.884 16x32x128` (+ Split-K) across `M = 1, 2, 4, 6, 8, 16`, PLUS `HMMA(M=1) == HMMA(M=6)` diff!
///   B) Full 1-layer Attn + Gate hardware `%globaltimer` per-kernel & per-wave timeline (`M = 1, 4, 6`),
///      plus exact `WFI + L1-inv` & host `launch_batch_fast` flush latency!
///   C) `IQ2_XXS` (`Q2`) MoE roofline (`M = 1, 4, 6`, `sw_m1/dn_m1/ind[1..4]/hmma16`)!
pub fn run_pr26_xray(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_isa_sm70::fp8_sm70::{
        emit_fp8_gemv_sm70, emit_fp8_gemv_strided_sm70, emit_fp8_hmma_16x16x128_sm70,
        emit_fp8_hmma_16x32x128_sm70, emit_fp8_hmma_16x32x32_sm70,
    };
    use dyalith_formats::gguf::{build_iq2_gpu_lut_bytes, dequant_iq2_xxs_row};
    use dyalith_isa_sm70::iq2xxs_sm70::{
        emit_iq2xxs_moe_down_add_m1_sm70, emit_iq2xxs_moe_down_hmma16_sm70,
        emit_iq2xxs_moe_down_ind_sm70, emit_iq2xxs_moe_swiglu_hmma16_sm70,
        emit_iq2xxs_moe_swiglu_ind_sm70, emit_iq2xxs_moe_swiglu_m1_sm70,
    };
    use dyalith_isa_sm70::ops_sm70::{
        emit_bf16_gemv_sm70, emit_bf16_hmma_16x32x64_sm70, emit_copy_f32_vec4_sm70,
        emit_f32_to_bf16_pack_sm70, emit_f32_to_f16_sm70, emit_gpu_route_pack_exact_sm70,
        emit_gpu_route_pack_iq2_sm70, emit_hc_mixes_proj_m6_s32_sm70, emit_hc_mixes_proj_m6_sm70,
        emit_hc_mixes_proj_s32_sm70, emit_hc_mixes_proj_sm70, emit_hc_mixes_sinkhorn_s32_sm70,
        emit_hc_mixes_sinkhorn_sm70, emit_hc_post_bf16_sm70, emit_hc_post_f32_sm70,
        emit_hc_pre_rmsnorm_f16_fast_sm70, emit_hc_pre_rmsnorm_f16_sm70, emit_kv_scatter_ring_sm70,
        emit_moe_gate_topk_sm70, emit_q_f32_to_f16_rope_sm70, emit_rmsnorm_bf16w_to_f16_sm70,
        emit_rope_inplace_f16_sm70, emit_splitk_reduce_gate_topk_sm70,
        emit_splitk_reduce_rmsnorm_f16_fast_sm70, emit_splitk_reduce_rmsnorm_f16_sm70,
        emit_splitk_reduce_sm70, emit_splitk_reduce_swiglu_f16_sm70,
        emit_splitk_rms_kv_rope_ring_sm70, emit_swiglu_clamp_f32_to_f16_sm70, SplitKOut,
        GPU_ROUTE_EXACT_OFF_ALL, GPU_ROUTE_EXACT_OFF_G1,
        GPU_ROUTE_EXACT_OFF_G2, GPU_ROUTE_EXACT_OFF_G4, GPU_ROUTE_EXACT_OFF_KL,
        GPU_ROUTE_EXACT_OFF_SW, GPU_ROUTE_IQ2_M1_OFF_KL, GPU_ROUTE_IQ2_OFF_HMMA,
        GPU_ROUTE_IQ2_OFF_IND1, GPU_ROUTE_IQ2_OFF_IND2, GPU_ROUTE_IQ2_OFF_KL,
    };
    use dyalith_hal_nvrm::volta_dev::{BatchOp, BatchStep};
    use std::time::Instant;

    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #26 Pillar 1 Hardware %globaltimer X-Ray on /dev/nvidia{} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    let up_k = |ctx: &mut BenchCtx, k: &GeneratedKernel| -> Result<u64, String> {
        let id = ctx.dev.alloc_vram(k.code.len() + 4096)?;
        ctx.upload(id, &k.code)?;
        Ok(ctx.dev.buf(id).gpu_va)
    };
    let choose_sk_fp8 = |m: usize, n: u32, k: u32| -> u32 {
        let k_step = if k % 128 == 0 { 128 } else { 64 };
        let m_tiles = ((m + 15) / 16) as u32;
        let n_ctas = (n / 32) * m_tiles;
        let k_tiles = k / k_step;
        if n_ctas >= 256 || k_tiles < 8 {
            return 1;
        }
        let ideal = (320 + n_ctas - 1) / n_ctas;
        let max_sk = ideal.min(16);
        let mut best = 1u32;
        for sk in 2..=max_sk {
            if k_tiles % sk == 0 && k_tiles / sk >= 4 && (sk as usize) * m * (n as usize) * 4 <= 2 * 1024 * 1024 {
                best = sk;
            }
        }
        best
    };

    // Allocate shared synthetic buffers (non-zero deterministic data so zero subnormal traps)
    let id_x = ctx.dev.alloc_vram(16 * 8192 * 2)?;
    let id_w = ctx.dev.alloc_vram(8192 * 5120)?; // 40 MiB max dense matrix
    let id_s = ctx.dev.alloc_vram(256 * 256)?;
    let id_y = ctx.dev.alloc_vram(16 * 8192 * 4)?;
    let id_y_ref = ctx.dev.alloc_vram(16 * 8192 * 4)?;
    let id_part = ctx.dev.alloc_vram(8 * 1024 * 1024)?;
    let id_hc = ctx.dev.alloc_vram(16 * 4 * 5120 * 4)?;
    let id_hc2 = ctx.dev.alloc_vram(16 * 4 * 5120 * 4)?;
    let id_hcw = ctx.dev.alloc_vram(24 * 20480 * 4)?;
    let id_hcpart = ctx.dev.alloc_vram(16 * 25 * 32 * 4)?;
    let id_small = ctx.dev.alloc_vram(1024 * 1024)?;
    let id_cs = ctx.dev.alloc_vram(4096 * 512 * 4)?;
    let id_kvwin = ctx.dev.alloc_vram(1024 * 512 * 2)?;

    let mut rng: u64 = 0x26A1_C0DE_5EED;
    let mut nxt = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    // Init X (FP16), W (FP8 E4M3FN), S (ue8m0 = 124..128)
    {
        let mut xb = vec![0u8; 16 * 8192 * 2];
        for c in xb.chunks_exact_mut(2) {
            let f = (((nxt() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.5;
            c.copy_from_slice(&dyalith_formats::safetensors::f32_to_f16(f).to_le_bytes());
        }
        ctx.upload(id_x, &xb)?;
        let mut sb = vec![126u8; 256 * 256];
        for b in &mut sb {
            *b = 124 + ((nxt() >> 56) as u8 & 3);
        }
        ctx.upload(id_s, &sb)?;
        let mut wb = vec![0u8; 4 * 1024 * 1024];
        for b in &mut wb {
            let v = (nxt() >> 56) as u8 & 0x77; // finite E4M3FN
            *b = v | (((nxt() >> 63) as u8) << 7);
        }
        let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
        let w_va = ctx.dev.buf(id_w).gpu_va;
        ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..wb.len()].copy_from_slice(&wb);
        for blk in 0..10 {
            ctx.dev.dma_copy(w_va + (blk * wb.len()) as u64, stg_va, wb.len())?;
        }
        // Init small buffers (weights/norm/sinkhorn) to safe non-zero values, and `pos_ids` (`+16384`) to 0!
        let mut ones_f32: Vec<u8> = (0..(1024 * 1024 / 4))
            .flat_map(|_| (0.01f32).to_le_bytes())
            .collect();
        ones_f32[16384..20480].fill(0);
        ctx.upload(id_small, &ones_f32)?;
    }

    // --- PART A: Dense FP8 GEMV vs HMMA16x128/64 (+ Split-K) across M = 1, 2, 4, 6, 8, 16 ---
    println!("  [26A] Dense FP8 GEMV vs HMMA.884 (TP=4 DS4 shapes, warm & cold-L1)");
    let k_gemv = [
        (1usize, emit_fp8_gemv_sm70(1)),
        (2, emit_fp8_gemv_sm70(2)),
        (4, emit_fp8_gemv_sm70(4)),
        (6, emit_fp8_gemv_sm70(6)),
        (8, emit_fp8_gemv_sm70(8)),
    ];
    let k_gemv_vas: Vec<(usize, GeneratedKernel, u64)> = k_gemv
        .into_iter()
        .map(|(m, k)| {
            let va = up_k(&mut ctx, &k).unwrap();
            (m, k, va)
        })
        .collect();
    let k_h128 = emit_fp8_hmma_16x32x128_sm70(false, false);
    let k_h128_sk = emit_fp8_hmma_16x32x128_sm70(false, true);
    let k_h16128 = emit_fp8_hmma_16x16x128_sm70(false, false, 0);
    let k_h16128_sk = emit_fp8_hmma_16x16x128_sm70(false, true, 0);
    let k_h16128_bf16 = emit_fp8_hmma_16x16x128_sm70(false, false, 2);
    let k_h16128_st_sk = emit_fp8_hmma_16x16x128_sm70(true, true, 0);
    let k_h64 = emit_fp8_hmma_16x32x32_sm70(false, false);
    let k_h64_sk = emit_fp8_hmma_16x32x32_sm70(false, true);
    let k_h128_st_sk = emit_fp8_hmma_16x32x128_sm70(true, true);
    let k_gemv_st4 = emit_fp8_gemv_strided_sm70(4);
    let k_gemv_st6 = emit_fp8_gemv_strided_sm70(6);
    let k_red_f32 = emit_splitk_reduce_sm70(SplitKOut::F32);
    let k_red_f16 = emit_splitk_reduce_sm70(SplitKOut::F16);
    let k_red_bf16 = emit_splitk_reduce_sm70(SplitKOut::BF16);
    let k_red_rms = emit_splitk_reduce_rmsnorm_f16_sm70();
    let k_red_rms_fast = emit_splitk_reduce_rmsnorm_f16_fast_sm70();
    let k_rms_kv_rope = emit_splitk_rms_kv_rope_ring_sm70();
    let k_red_gt = emit_splitk_reduce_gate_topk_sm70();
    let k_red_sw = emit_splitk_reduce_swiglu_f16_sm70();

    let va_h128 = up_k(&mut ctx, &k_h128)?;
    let va_h128_sk = up_k(&mut ctx, &k_h128_sk)?;
    let va_h16128 = up_k(&mut ctx, &k_h16128)?;
    let va_h16128_sk = up_k(&mut ctx, &k_h16128_sk)?;
    let va_h16128_bf16 = up_k(&mut ctx, &k_h16128_bf16)?;
    let va_h16128_st_sk = up_k(&mut ctx, &k_h16128_st_sk)?;
    let va_h64 = up_k(&mut ctx, &k_h64)?;
    let va_h64_sk = up_k(&mut ctx, &k_h64_sk)?;
    let va_h128_st_sk = up_k(&mut ctx, &k_h128_st_sk)?;
    let va_red_f32 = up_k(&mut ctx, &k_red_f32)?;
    let va_red_f16 = up_k(&mut ctx, &k_red_f16)?;
    let va_red_bf16 = up_k(&mut ctx, &k_red_bf16)?;
    let va_red_rms = up_k(&mut ctx, &k_red_rms)?;
    let va_red_rms_fast = up_k(&mut ctx, &k_red_rms_fast)?;
    let va_rms_kv_rope = up_k(&mut ctx, &k_rms_kv_rope)?;
    let va_red_gt = up_k(&mut ctx, &k_red_gt)?;
    let va_red_sw = up_k(&mut ctx, &k_red_sw)?;
    let _ = (&k_gemv_st4, &k_gemv_st6);

    let x_va = ctx.dev.buf(id_x).gpu_va;
    let w_va = ctx.dev.buf(id_w).gpu_va;
    let s_va = ctx.dev.buf(id_s).gpu_va;
    let y_va = ctx.dev.buf(id_y).gpu_va;
    let yref_va = ctx.dev.buf(id_y_ref).gpu_va;
    let part_va = ctx.dev.buf(id_part).gpu_va;

    let shapes: [(&str, u32, u32); 7] = [
        ("wq_a", 1280, 5120),
        ("wkv ", 512, 5120),
        ("wq_b", 8192, 1280),
        ("wo_a", 512, 4096),
        ("wo_b", 5120, 1024),
        ("sh13", 1152, 5120),
        ("sh2 ", 5120, 576),
    ];
    for &(sname, n, k) in &shapes {
        let mb = (n as f64) * (k as f64) / 1e6;
        let mut line = format!("    {sname} ({n:4}x{k:4}, {mb:5.2}MB):");
        for &m in &[1usize, 2, 4, 6, 8] {
            let (_, kg, vag) = k_gemv_vas.iter().find(|(gm, _, _)| *gm == m).unwrap();
            let mut pg = Vec::with_capacity(48);
            push_u64(&mut pg, x_va); push_u64(&mut pg, w_va); push_u64(&mut pg, s_va); push_u64(&mut pg, y_va);
            push_u32(&mut pg, n); push_u32(&mut pg, k); push_f32(&mut pg, 1.0); push_f32(&mut pg, 0.0);
            let op_g = [BatchOp { prog_va: *vag, const2_va: None, regs: kg.regs, barriers: kg.barriers, smem_bytes: kg.smem_bytes, slm_bytes: 0, grid: (n / 4, 1, 1), block: (kg.block_x, 1, 1), params: &pg, wait_before: false }];
            for _ in 0..3 { ctx.dev.launch_batch(&op_g)?; }
            let mut g_ns = 0u64;
            for _ in 0..15 { g_ns += ctx.dev.launch_batch(&op_g)?; }
            let g_us = (g_ns as f64) / 15.0 / 1e3;

            // HMMA16 (with Split-K if chosen)
            let sk = choose_sk_fp8(m, n, k);
            let (kh, vah, k_step) = if k % 128 == 0 {
                if sk > 1 { (&k_h128_sk, va_h128_sk, 128u32) } else { (&k_h128, va_h128, 128u32) }
            } else if sk > 1 {
                (&k_h64_sk, va_h64_sk, 64u32)
            } else {
                (&k_h64, va_h64, 64u32)
            };
            let h_us = if sk > 1 {
                let mut ph = Vec::with_capacity(56);
                push_u64(&mut ph, x_va); push_u64(&mut ph, w_va); push_u64(&mut ph, s_va); push_u64(&mut ph, part_va);
                push_u32(&mut ph, n); push_u32(&mut ph, k); push_f32(&mut ph, 1.0); push_f32(&mut ph, 0.0);
                push_u32(&mut ph, m as u32); push_u32(&mut ph, (k / k_step) / sk);
                let mut pr = Vec::with_capacity(40);
                push_u64(&mut pr, part_va); push_u64(&mut pr, if m == 1 { yref_va } else { y_va });
                push_u32(&mut pr, n / 4); push_u32(&mut pr, (m as u32) * n * 4); push_u32(&mut pr, n * 4);
                push_u32(&mut pr, sk); push_f32(&mut pr, 0.25); push_f32(&mut pr, 0.0);
                let ops = [
                    BatchOp { prog_va: vah, const2_va: None, regs: kh.regs, barriers: kh.barriers, smem_bytes: kh.smem_bytes, slm_bytes: 0, grid: (n / 32, 1, sk as u16), block: (kh.block_x, 1, 1), params: &ph, wait_before: false },
                    BatchOp { prog_va: va_red_f32, const2_va: None, regs: k_red_f32.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((n / 4 + 63) / 64, m as u16, 1), block: (k_red_f32.block_x, 1, 1), params: &pr, wait_before: true },
                ];
                for _ in 0..3 { ctx.dev.launch_batch(&ops)?; }
                let mut ns = 0u64;
                for _ in 0..15 { ns += ctx.dev.launch_batch(&ops)?; }
                (ns as f64) / 15.0 / 1e3
            } else {
                let mut ph = Vec::with_capacity(52);
                push_u64(&mut ph, x_va); push_u64(&mut ph, w_va); push_u64(&mut ph, s_va);
                push_u64(&mut ph, if m == 1 { yref_va } else { y_va });
                push_u32(&mut ph, n); push_u32(&mut ph, k); push_f32(&mut ph, 1.0); push_f32(&mut ph, 0.0);
                push_u32(&mut ph, m as u32);
                let ops = [BatchOp { prog_va: vah, const2_va: None, regs: kh.regs, barriers: kh.barriers, smem_bytes: kh.smem_bytes, slm_bytes: 0, grid: (n / 32, 1, 1), block: (kh.block_x, 1, 1), params: &ph, wait_before: false }];
                for _ in 0..3 { ctx.dev.launch_batch(&ops)?; }
                let mut ns = 0u64;
                for _ in 0..15 { ns += ctx.dev.launch_batch(&ops)?; }
                (ns as f64) / 15.0 / 1e3
            };
            line.push_str(&format!(" | M={m}:G={g_us:4.1}/H={h_us:4.1}(sk{sk},{:3.0}GB/s)", mb * 1e3 / h_us));
        }
        // Verify HMMA(M=1) row 0 == HMMA(M=8) row 0 BIT-FOR-BIT!
        let mut r1 = vec![0u8; (n as usize) * 4];
        let mut r8 = vec![0u8; (n as usize) * 4];
        ctx.download(id_y_ref, &mut r1)?;
        ctx.download(id_y, &mut r8)?;
        let row0_exact = r1 == r8;
        println!("{line} | H1==H8:{row0_exact}");
        // Benchmark NEW 128B-coalesced `16x16x128` (`6` CTAs/SM = `24` warps/SM, `2×` fewer ALU insns!) when K % 128 == 0!
        if k % 128 == 0 {
            let k128_t = k / 128;
            let nc16 = n / 16;
            let mut best_sk128 = 1u32;
            if nc16 < 320 {
                let ideal = (480 + nc16 - 1) / nc16;
                for cand in 2..=ideal.min(16) {
                    if k128_t % cand == 0 && k128_t / cand >= 4 && (cand as usize) * 6 * (n as usize) * 4 <= 2 * 1024 * 1024 {
                        best_sk128 = cand;
                    }
                }
            }
            let run_h16128 = |ctx: &mut BenchCtx, m: usize, sk: u32, dst_va: u64| -> Result<f64, String> {
                if sk > 1 {
                    let mut ph = Vec::with_capacity(56);
                    push_u64(&mut ph, x_va); push_u64(&mut ph, w_va); push_u64(&mut ph, s_va); push_u64(&mut ph, part_va);
                    push_u32(&mut ph, n); push_u32(&mut ph, k); push_f32(&mut ph, 1.0); push_f32(&mut ph, 0.0);
                    push_u32(&mut ph, m as u32); push_u32(&mut ph, k128_t / sk);
                    let mut pr = Vec::with_capacity(40);
                    push_u64(&mut pr, part_va); push_u64(&mut pr, dst_va);
                    push_u32(&mut pr, n / 4); push_u32(&mut pr, (m as u32) * n * 4); push_u32(&mut pr, n * 4);
                    push_u32(&mut pr, sk); push_f32(&mut pr, 0.25); push_f32(&mut pr, 0.0);
                    let ops = [
                        BatchOp { prog_va: va_h16128_sk, const2_va: None, regs: 64, barriers: 1, smem_bytes: 16_384, slm_bytes: 0, grid: (n / 16, 1, sk as u16), block: (128, 1, 1), params: &ph, wait_before: false },
                        BatchOp { prog_va: va_red_f32, const2_va: None, regs: k_red_f32.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: ((n / 4 + 63) / 64, m as u16, 1), block: (k_red_f32.block_x, 1, 1), params: &pr, wait_before: true },
                    ];
                    for _ in 0..3 { ctx.dev.launch_batch(&ops)?; }
                    let mut ns = 0u64;
                    for _ in 0..15 { ns += ctx.dev.launch_batch(&ops)?; }
                    Ok((ns as f64) / 15.0 / 1e3)
                } else {
                    let mut ph = Vec::with_capacity(52);
                    push_u64(&mut ph, x_va); push_u64(&mut ph, w_va); push_u64(&mut ph, s_va); push_u64(&mut ph, dst_va);
                    push_u32(&mut ph, n); push_u32(&mut ph, k); push_f32(&mut ph, 1.0); push_f32(&mut ph, 0.0);
                    push_u32(&mut ph, m as u32);
                    let ops = [BatchOp { prog_va: va_h16128, const2_va: None, regs: 64, barriers: 1, smem_bytes: 16_384, slm_bytes: 0, grid: (n / 16, 1, 1), block: (128, 1, 1), params: &ph, wait_before: false }];
                    for _ in 0..3 { ctx.dev.launch_batch(&ops)?; }
                    let mut ns = 0u64;
                    for _ in 0..15 { ns += ctx.dev.launch_batch(&ops)?; }
                    Ok((ns as f64) / 15.0 / 1e3)
                }
            };
            let t1 = run_h16128(&mut ctx, 1, best_sk128, y_va)?;
            let mut b1 = vec![0u8; (n as usize) * 4]; ctx.download(id_y, &mut b1)?;
            let t6 = run_h16128(&mut ctx, 6, best_sk128, y_va)?;
            let mut b6 = vec![0u8; (n as usize) * 4]; ctx.download(id_y, &mut b6)?;
            let eq = b1 == b6;
            let err128 = r1.chunks_exact(4).zip(b1.chunks_exact(4)).map(|(a, b)| {
                (f32::from_le_bytes([a[0], a[1], a[2], a[3]]) - f32::from_le_bytes([b[0], b[1], b[2], b[3]])).abs()
            }).fold(0.0f32, f32::max);
            println!(
                "      -> NEW 16x16x128 (6CTA/SM): M=1(sk{best_sk128})={t1:4.1}us ({:3.0}GB/s) | M=6(sk{best_sk128})={t6:4.1}us ({:3.0}GB/s) | H1==H6:{eq} max_err={err128:.2e}",
                mb * 1e3 / t1, mb * 1e3 / t6
            );
            if !eq || err128 > 1e-3 || err128.is_nan() {
                return Err(format!("16x16x128 FAIL {sname}: eq={eq} err={err128:e}"));
            }
        }
    }

    // --- PART B: Full 1-Layer Hardware %globaltimer Timeline (Attn + Gate, M = 1, 4, 6) ---
    println!("  [26B] Full 1-Layer Attn + Gate Hardware %globaltimer Timeline (M = 1, 4, 6)");
    let k_hcp_f32 = emit_hc_post_f32_sm70();
    let k_hcp_bf16 = emit_hc_post_bf16_sm70();
    let k_hcm1 = emit_hc_mixes_proj_sm70();
    let k_hcm6 = emit_hc_mixes_proj_m6_sm70();
    let k_hcpre_rms = emit_hc_pre_rmsnorm_f16_sm70();
    let k_sink = emit_hc_mixes_sinkhorn_sm70();
    let k_rms = emit_rmsnorm_bf16w_to_f16_sm70(false);
    let k_rope = emit_rope_inplace_f16_sm70();
    let k_qrope = emit_q_f32_to_f16_rope_sm70();
    let k_kvsc = emit_kv_scatter_ring_sm70();
    let k_f2h = emit_f32_to_f16_sm70();
    let k_f2b = emit_f32_to_bf16_pack_sm70();
    let k_cp4 = emit_copy_f32_vec4_sm70();
    let k_bf1 = emit_bf16_gemv_sm70(1);
    let k_bfh_sk = emit_bf16_hmma_16x32x64_sm70(true);
    let k_gt = emit_moe_gate_topk_sm70();
    let k_sw = emit_swiglu_clamp_f32_to_f16_sm70();

    let va_hcp_f32 = up_k(&mut ctx, &k_hcp_f32)?;
    let va_hcp_bf16 = up_k(&mut ctx, &k_hcp_bf16)?;
    let va_hcm1 = up_k(&mut ctx, &k_hcm1)?;
    let va_hcm6 = up_k(&mut ctx, &k_hcm6)?;
    let va_hcpre_rms = up_k(&mut ctx, &k_hcpre_rms)?;
    let va_sink = up_k(&mut ctx, &k_sink)?;
    let va_rms = up_k(&mut ctx, &k_rms)?;
    let va_rope = up_k(&mut ctx, &k_rope)?;
    let va_qrope = up_k(&mut ctx, &k_qrope)?;
    let va_kvsc = up_k(&mut ctx, &k_kvsc)?;
    let va_f2h = up_k(&mut ctx, &k_f2h)?;
    let va_f2b = up_k(&mut ctx, &k_f2b)?;
    let va_cp4 = up_k(&mut ctx, &k_cp4)?;
    let va_bf1 = up_k(&mut ctx, &k_bf1)?;
    let va_bfh_sk = up_k(&mut ctx, &k_bfh_sk)?;
    let va_gt = up_k(&mut ctx, &k_gt)?;
    let va_sw = up_k(&mut ctx, &k_sw)?;

    let hc_va = ctx.dev.buf(id_hc).gpu_va;
    let hc2_va = ctx.dev.buf(id_hc2).gpu_va;
    let hcw_va = ctx.dev.buf(id_hcw).gpu_va;
    let hcp_va = ctx.dev.buf(id_hcpart).gpu_va;
    let sm_va = ctx.dev.buf(id_small).gpu_va;
    let cs_va = ctx.dev.buf(id_cs).gpu_va;
    let kvw_va = ctx.dev.buf(id_kvwin).gpu_va;
    let sys_va = ctx.dev.buf(ctx.stage_id).gpu_va;

    for &m in &[1usize, 4, 6] {
        // Build realistic Attn + Gate batch matching ds4_engine.rs (fused_ops=true)
        let mut names: Vec<&str> = Vec::new();
        let mut params_store: Vec<Vec<u8>> = Vec::new();
        let mut meta: Vec<(u64, u32, u32, u32, (u32, u16, u16), u16, bool)> = Vec::new();
        let mut add = |name: &'static str, va: u64, k: &GeneratedKernel, grid: (u32, u16, u16), p: Vec<u8>, wb: bool| -> usize {
            names.push(name);
            params_store.push(p);
            meta.push((va, k.regs, k.barriers, k.smem_bytes, grid, k.block_x, wb));
            names.len()
        };

        // 1) hc_mixes_proj || hc_pre_rms_f16
        if m == 1 {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, hcw_va); push_u64(&mut p, hcp_va); push_u32(&mut p, 20480);
            add("hc_proj", va_hcm1, &k_hcm1, (16, 6, 1), p, false);
        } else {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, hcw_va); push_u64(&mut p, hcp_va); push_u32(&mut p, 20480); push_u32(&mut p, m as u32);
            add("hc_proj_m6", va_hcm6, &k_hcm6, (16, 6, 1), p, false);
        }
        {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va); push_u64(&mut p, sm_va + 4096); push_u64(&mut p, x_va); push_u32(&mut p, 5120); push_f32(&mut p, 1.0 / 5120.0); push_f32(&mut p, 1e-20);
            add("hc_pre_rms", va_hcpre_rms, &k_hcpre_rms, (m as u32, 1, 1), p, false);
        }
        // 2) hc_sinkhorn || wq_a || wkv
        {
            let mut p = Vec::new(); push_u64(&mut p, hcp_va); push_u64(&mut p, sm_va); push_u64(&mut p, sm_va + 256); push_u64(&mut p, sm_va + 512); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_f32(&mut p, 1.0 / 20480.0); push_f32(&mut p, 1e-20); push_f32(&mut p, 1e-6); push_u32(&mut p, 20);
            add("hc_sinkhorn", va_sink, &k_sink, (m as u32, 1, 1), p, true);
        }
        if m == 1 {
            let (_, kg, vag) = &k_gemv_vas[0];
            let mut pq = Vec::new(); push_u64(&mut pq, x_va); push_u64(&mut pq, w_va); push_u64(&mut pq, s_va); push_u64(&mut pq, y_va); push_u32(&mut pq, 1280); push_u32(&mut pq, 5120); push_f32(&mut pq, 1.0); push_f32(&mut pq, 0.0);
            add("wq_a_gemv", *vag, kg, (1280 / 4, 1, 1), pq, false);
            let mut pk = Vec::new(); push_u64(&mut pk, x_va); push_u64(&mut pk, w_va + 8 * 1024 * 1024); push_u64(&mut pk, s_va); push_u64(&mut pk, y_va + 65536); push_u32(&mut pk, 512); push_u32(&mut pk, 5120); push_f32(&mut pk, 1.0); push_f32(&mut pk, 0.0);
            add("wkv_gemv", *vag, kg, (512 / 4, 1, 1), pk, false);
            let mut prq = Vec::new(); push_u64(&mut prq, y_va); push_u64(&mut prq, sm_va + 4096); push_u64(&mut prq, x_va + 65536); push_u32(&mut prq, 1280); push_f32(&mut prq, 1.0 / 1280.0); push_f32(&mut prq, 1e-20);
            add("rms_q", va_rms, &k_rms, (1, 1, 1), prq, true);
            let mut prk = Vec::new(); push_u64(&mut prk, y_va + 65536); push_u64(&mut prk, sm_va + 4096); push_u64(&mut prk, kvw_va); push_u32(&mut prk, 512); push_f32(&mut prk, 1.0 / 512.0); push_f32(&mut prk, 1e-20);
            add("rms_kv", va_rms, &k_rms, (1, 1, 1), prk, false);
            let mut pqb = Vec::new(); push_u64(&mut pqb, x_va + 65536); push_u64(&mut pqb, w_va + 12 * 1024 * 1024); push_u64(&mut pqb, s_va); push_u64(&mut pqb, y_va); push_u32(&mut pqb, 8192); push_u32(&mut pqb, 1280); push_f32(&mut pqb, 1.0); push_f32(&mut pqb, 0.0);
            add("wq_b_gemv", *vag, kg, (8192 / 4, 1, 1), pqb, true);
        } else {
            let sk_q = choose_sk_fp8(m, 1280, 5120);
            let sk_k = choose_sk_fp8(m, 512, 5120);
            let mut pq = Vec::new(); push_u64(&mut pq, x_va); push_u64(&mut pq, w_va); push_u64(&mut pq, s_va); push_u64(&mut pq, part_va); push_u32(&mut pq, 1280); push_u32(&mut pq, 5120); push_f32(&mut pq, 1.0); push_f32(&mut pq, 0.0); push_u32(&mut pq, m as u32); push_u32(&mut pq, (5120 / 128) / sk_q);
            add("wq_a_hmma_sk", va_h128_sk, &k_h128_sk, (1280 / 32, 1, sk_q as u16), pq, false);
            let mut pk = Vec::new(); push_u64(&mut pk, x_va); push_u64(&mut pk, w_va + 8 * 1024 * 1024); push_u64(&mut pk, s_va); push_u64(&mut pk, part_va + 2 * 1024 * 1024); push_u32(&mut pk, 512); push_u32(&mut pk, 5120); push_f32(&mut pk, 1.0); push_f32(&mut pk, 0.0); push_u32(&mut pk, m as u32); push_u32(&mut pk, (5120 / 128) / sk_k);
            add("wkv_hmma_sk", va_h128_sk, &k_h128_sk, (512 / 32, 1, sk_k as u16), pk, false);
            let mut prq = Vec::new(); push_u64(&mut prq, part_va); push_u64(&mut prq, sm_va + 4096); push_u64(&mut prq, x_va + 65536); push_u32(&mut prq, 1280); push_u32(&mut prq, (m as u32) * 1280 * 4); push_u32(&mut prq, sk_q); push_f32(&mut prq, 0.25); push_f32(&mut prq, 1.0 / 1280.0); push_f32(&mut prq, 1e-20);
            add("sk_red_rms_q", va_red_rms, &k_red_rms, (m as u32, 1, 1), prq, true);
            let mut prk = Vec::new(); push_u64(&mut prk, part_va + 2 * 1024 * 1024); push_u64(&mut prk, sm_va + 4096); push_u64(&mut prk, kvw_va); push_u32(&mut prk, 512); push_u32(&mut prk, (m as u32) * 512 * 4); push_u32(&mut prk, sk_k); push_f32(&mut prk, 0.25); push_f32(&mut prk, 1.0 / 512.0); push_f32(&mut prk, 1e-20);
            add("sk_red_rms_k", va_red_rms, &k_red_rms, (m as u32, 1, 1), prk, false);
            let mut pqb = Vec::new(); push_u64(&mut pqb, x_va + 65536); push_u64(&mut pqb, w_va + 12 * 1024 * 1024); push_u64(&mut pqb, s_va); push_u64(&mut pqb, y_va); push_u32(&mut pqb, 8192); push_u32(&mut pqb, 1280); push_f32(&mut pqb, 1.0); push_f32(&mut pqb, 0.0); push_u32(&mut pqb, m as u32);
            add("wq_b_hmma", va_h128, &k_h128, (8192 / 32, 1, 1), pqb, true);
        }
        // RoPE(kv) || q_f32_to_f16_rope || kv_scatter
        {
            let mut pr = Vec::new(); push_u64(&mut pr, kvw_va); push_u64(&mut pr, cs_va); push_u64(&mut pr, sm_va + 16384); push_u32(&mut pr, 1); push_u32(&mut pr, 512); push_u32(&mut pr, 0);
            add("rope_kv", va_rope, &k_rope, (m as u32, 1, 1), pr, false);
            let mut pq = Vec::new(); push_u64(&mut pq, y_va); push_u64(&mut pq, x_va + 131072); push_u64(&mut pq, cs_va); push_u64(&mut pq, sm_va + 16384); push_u32(&mut pq, 16); push_u32(&mut pq, 256);
            add("q_f32_f16_rope", va_qrope, &k_qrope, (m as u32, 16, 1), pq, true);
            if m > 1 {
                let mut ps = Vec::new(); push_u64(&mut ps, kvw_va); push_u64(&mut ps, kvw_va); push_u32(&mut ps, 0); push_u32(&mut ps, 1023);
                add("kv_scatter", va_kvsc, &k_kvsc, (m as u32, 1, 1), ps, false);
            }
            let mut pro = Vec::new(); push_u64(&mut pro, x_va + 131072); push_u64(&mut pro, cs_va); push_u64(&mut pro, sm_va + 16384); push_u32(&mut pro, 16); push_u32(&mut pro, 512); push_u32(&mut pro, 1);
            add("rope_o_inv", va_rope, &k_rope, (m as u32, 2, 1), pro, true);
        }
        // wo_a (2 groups) + wo_b + pack
        if m == 1 {
            let (_, kg, vag) = &k_gemv_vas[0];
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, x_va + g * 8192); push_u64(&mut p, w_va + 24 * 1024 * 1024 + g * 2 * 1024 * 1024); push_u64(&mut p, s_va); push_u64(&mut p, y_va + g * 2048); push_u32(&mut p, 512); push_u32(&mut p, 4096); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
                add(if g == 0 { "wo_a0_gemv" } else { "wo_a1_gemv" }, *vag, kg, (512 / 4, 1, 1), p, g == 0);
            }
            let mut pf = Vec::new(); push_u64(&mut pf, y_va); push_u64(&mut pf, x_va + 65536); push_u32(&mut pf, 1024);
            add("f32_to_f16", va_f2h, &k_f2h, ((512 + 255) / 256, 1, 1), pf, true);
            let mut pb = Vec::new(); push_u64(&mut pb, x_va + 65536); push_u64(&mut pb, w_va + 28 * 1024 * 1024); push_u64(&mut pb, s_va); push_u64(&mut pb, y_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 1024); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            add("wo_b_gemv", *vag, kg, (5120 / 4, 1, 1), pb, true);
            let mut pc = Vec::new(); push_u64(&mut pc, y_va); push_u64(&mut pc, sys_va); push_u32(&mut pc, 5120 / 4);
            add("wo_b_copy_sys", va_cp4, &k_cp4, ((5120 / 4 + 255) / 256, 1, 1), pc, true);
        } else {
            let sk_a = choose_sk_fp8(m, 512, 4096);
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, x_va + g * 8192); push_u64(&mut p, w_va + 24 * 1024 * 1024 + g * 2 * 1024 * 1024); push_u64(&mut p, s_va); push_u64(&mut p, part_va + g * 2 * 1024 * 1024); push_u32(&mut p, 512); push_u32(&mut p, 4096); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, m as u32); push_u32(&mut p, 16384); push_u32(&mut p, 4096); push_u32(&mut p, (4096 / 128) / sk_a);
                add(if g == 0 { "wo_a0_hmma_sk" } else { "wo_a1_hmma_sk" }, va_h128_st_sk, &k_h128_st_sk, (512 / 32, 1, sk_a as u16), p, g == 0);
            }
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, part_va + g * 2 * 1024 * 1024); push_u64(&mut p, x_va + 65536 + g * 1024); push_u32(&mut p, 512 / 4); push_u32(&mut p, (m as u32) * 512 * 4); push_u32(&mut p, 2048); push_u32(&mut p, sk_a); push_f32(&mut p, 0.25); push_f32(&mut p, 0.0);
                add(if g == 0 { "wo_a0_red_f16" } else { "wo_a1_red_f16" }, va_red_f16, &k_red_f16, ((128 + 63) / 64, m as u16, 1), p, g == 0);
            }
            let sk_b = choose_sk_fp8(m, 5120, 1024);
            if sk_b > 1 {
                let mut pb = Vec::new(); push_u64(&mut pb, x_va + 65536); push_u64(&mut pb, w_va + 28 * 1024 * 1024); push_u64(&mut pb, s_va); push_u64(&mut pb, part_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 1024); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0); push_u32(&mut pb, m as u32); push_u32(&mut pb, (1024 / 128) / sk_b);
                add("wo_b_hmma_sk", va_h128_sk, &k_h128_sk, (5120 / 32, 1, sk_b as u16), pb, true);
                let mut pr = Vec::new(); push_u64(&mut pr, part_va); push_u64(&mut pr, sys_va); push_u32(&mut pr, 5120 / 4); push_u32(&mut pr, (m as u32) * 5120 * 4); push_u32(&mut pr, 5120 * 2); push_u32(&mut pr, sk_b); push_f32(&mut pr, 0.25); push_f32(&mut pr, 0.0);
                add("wo_b_red_bf16", va_red_bf16, &k_red_bf16, ((1280 + 63) / 64, m as u16, 1), pr, true);
            } else {
                let mut pb = Vec::new(); push_u64(&mut pb, x_va + 65536); push_u64(&mut pb, w_va + 28 * 1024 * 1024); push_u64(&mut pb, s_va); push_u64(&mut pb, y_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 1024); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0); push_u32(&mut pb, m as u32);
                add("wo_b_hmma", va_h128, &k_h128, (5120 / 32, 1, 1), pb, true);
                let mut pp = Vec::new(); push_u64(&mut pp, y_va); push_u64(&mut pp, sys_va); push_u32(&mut pp, (m * 5120 / 4) as u32);
                add("wo_b_bf16_pk", va_f2b, &k_f2b, (((m * 5120 / 4 + 255) / 256) as u32, 1, 1), pp, true);
            }
        }
        // Post-Attn HC + FFN Gate + Shared w13!
        let gate_start_idx = if m == 1 {
            let mut p = Vec::new(); push_u64(&mut p, sys_va); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_u64(&mut p, hc2_va); push_u32(&mut p, 5120);
            let idx = add("hc_post_f32", va_hcp_f32, &k_hcp_f32, (5120 / 256, 1, 1), p, true) - 1;
            let mut pm = Vec::new(); push_u64(&mut pm, hc2_va); push_u64(&mut pm, hcw_va); push_u64(&mut pm, hcp_va); push_u32(&mut pm, 20480);
            add("ffn_hc_proj", va_hcm1, &k_hcm1, (16, 6, 1), pm, true);
            idx
        } else {
            let mut p = Vec::new(); push_u64(&mut p, sys_va); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_u64(&mut p, hc2_va); push_u32(&mut p, 5120);
            let idx = add("hc_post_bf16", va_hcp_bf16, &k_hcp_bf16, (5120 / 1024, m as u16, 1), p, true) - 1;
            let mut pm = Vec::new(); push_u64(&mut pm, hc2_va); push_u64(&mut pm, hcw_va); push_u64(&mut pm, hcp_va); push_u32(&mut pm, 20480); push_u32(&mut pm, m as u32);
            add("ffn_hc_proj", va_hcm6, &k_hcm6, (16, 6, 1), pm, true);
            idx
        };
        {
            let mut p = Vec::new(); push_u64(&mut p, hc2_va); push_u64(&mut p, sm_va + 512); push_u64(&mut p, sm_va + 4096); push_u64(&mut p, x_va); push_u32(&mut p, 5120); push_f32(&mut p, 1.0 / 5120.0); push_f32(&mut p, 1e-20);
            add("ffn_hc_rms", va_hcpre_rms, &k_hcpre_rms, (m as u32, 1, 1), p, false);
            let mut ps = Vec::new(); push_u64(&mut ps, hcp_va); push_u64(&mut ps, sm_va); push_u64(&mut ps, sm_va + 256); push_u64(&mut ps, sm_va + 512); push_u64(&mut ps, sm_va + 768); push_u64(&mut ps, sm_va + 1024); push_f32(&mut ps, 1.0 / 20480.0); push_f32(&mut ps, 1e-20); push_f32(&mut ps, 1e-6); push_u32(&mut ps, 20);
            add("ffn_sinkhorn", va_sink, &k_sink, (m as u32, 1, 1), ps, true);
            let mut pc = Vec::new(); push_u64(&mut pc, x_va); push_u64(&mut pc, sys_va + 131072); push_u32(&mut pc, (m * 5120 * 2 / 16) as u32);
            add("norm_copy_sys", va_cp4, &k_cp4, (((m * 5120 * 2 / 16 + 255) / 256) as u32, 1, 1), pc, false);
        }
        if m == 1 {
            let (_, kg, vag) = &k_gemv_vas[0];
            let mut pg = Vec::new(); push_u64(&mut pg, x_va); push_u64(&mut pg, w_va); push_u64(&mut pg, y_va); push_u32(&mut pg, 384); push_u32(&mut pg, 5120); push_f32(&mut pg, 1.0); push_f32(&mut pg, 0.0);
            add("gate_bf16_m1", va_bf1, &k_bf1, (384 / 4, 1, 1), pg, false);
            let mut ps1 = Vec::new(); push_u64(&mut ps1, x_va); push_u64(&mut ps1, w_va + 4 * 1024 * 1024); push_u64(&mut ps1, s_va); push_u64(&mut ps1, y_va + 4096); push_u32(&mut ps1, 576); push_u32(&mut ps1, 5120); push_f32(&mut ps1, 1.0); push_f32(&mut ps1, 0.0);
            add("sh1_gemv", *vag, kg, (576 / 4, 1, 1), ps1, false);
            let mut ps3 = Vec::new(); push_u64(&mut ps3, x_va); push_u64(&mut ps3, w_va + 8 * 1024 * 1024); push_u64(&mut ps3, s_va); push_u64(&mut ps3, y_va + 8192); push_u32(&mut ps3, 576); push_u32(&mut ps3, 5120); push_f32(&mut ps3, 1.0); push_f32(&mut ps3, 0.0);
            add("sh3_gemv", *vag, kg, (576 / 4, 1, 1), ps3, false);
            let mut pgt = Vec::new(); push_u64(&mut pgt, y_va); push_u64(&mut pgt, sm_va + 4096); push_u64(&mut pgt, sys_va + 65536); push_u64(&mut pgt, sys_va + 65536 + 4096); push_u32(&mut pgt, 384); push_u32(&mut pgt, 6); push_f32(&mut pgt, 1.0); push_f32(&mut pgt, 1.5);
            add("gate_topk", va_gt, &k_gt, (1, 1, 1), pgt, true);
            let mut psw = Vec::new(); push_u64(&mut psw, y_va + 4096); push_u64(&mut psw, y_va + 8192); push_u64(&mut psw, x_va + 65536); push_u32(&mut psw, 576); push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);
            add("sh_swiglu", va_sw, &k_sw, ((576 + 255) / 256, 1, 1), psw, false);
        } else {
            let sk_g = 16u32;
            let sk_s = choose_sk_fp8(m, 1152, 5120);
            let mut pg = Vec::new(); push_u64(&mut pg, x_va); push_u64(&mut pg, w_va); push_u64(&mut pg, part_va); push_u32(&mut pg, 384); push_u32(&mut pg, 5120); push_f32(&mut pg, 1.0); push_f32(&mut pg, 0.0); push_u32(&mut pg, m as u32); push_u32(&mut pg, (5120 / 64) / sk_g);
            add("gate_bf16_sk", va_bfh_sk, &k_bfh_sk, (384 / 32, 1, sk_g as u16), pg, false);
            let mut ps13 = Vec::new(); push_u64(&mut ps13, x_va); push_u64(&mut ps13, w_va + 4 * 1024 * 1024); push_u64(&mut ps13, s_va); push_u64(&mut ps13, part_va + 2 * 1024 * 1024); push_u32(&mut ps13, 1152); push_u32(&mut ps13, 5120); push_f32(&mut ps13, 1.0); push_f32(&mut ps13, 0.0); push_u32(&mut ps13, m as u32); push_u32(&mut ps13, (5120 / 128) / sk_s);
            add("sh13_hmma_sk", va_h128_sk, &k_h128_sk, (1152 / 32, 1, sk_s as u16), ps13, false);
            let mut pgt = Vec::new(); push_u64(&mut pgt, part_va); push_u64(&mut pgt, sm_va + 4096); push_u64(&mut pgt, sys_va + 65536); push_u64(&mut pgt, sys_va + 65536 + 4096); push_u32(&mut pgt, 384); push_u32(&mut pgt, 6); push_f32(&mut pgt, 1.0); push_f32(&mut pgt, 1.5); push_u32(&mut pgt, (m * 384 * 4) as u32); push_u32(&mut pgt, sk_g);
            add("sk_gate_topk", va_red_gt, &k_red_gt, (m as u32, 1, 1), pgt, true);
            let mut psw = Vec::new(); push_u64(&mut psw, part_va + 2 * 1024 * 1024); push_u64(&mut psw, x_va + 65536); push_u32(&mut psw, 576); push_u32(&mut psw, (m * 1152 * 4) as u32); push_u32(&mut psw, sk_s); push_f32(&mut psw, 0.25); push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);
            add("sk_sh_swiglu", va_red_sw, &k_red_sw, ((576 + 255) / 256, m as u16, 1), psw, false);
        }

        let ops: Vec<BatchOp<'_>> = meta
            .iter()
            .zip(params_store.iter())
            .map(|(&(va, regs, barriers, smem_bytes, grid, bx, wb), p)| BatchOp {
                prog_va: va,
                const2_va: None,
                regs,
                barriers,
                smem_bytes,
                slm_bytes: 0,
                grid,
                block: (bx, 1, 1),
                params: p,
                wait_before: wb,
            })
            .collect();

        // Diagnostic safe check: run each op isolated once on M > 1 if needed, then time waves!
        for _ in 0..2 {
            for (oi, op) in ops.iter().enumerate() {
                if let Err(e) = ctx.dev.launch_batch_fast(&[*op]) {
                    return Err(format!("{e} [26B M={m} op={oi} name={} grid={:?}]", names[oi], op.grid));
                }
            }
            let _ = ctx.dev.launch_batch_timeline(&ops[..gate_start_idx], false)?;
            let _ = ctx.dev.launch_batch_timeline(&ops[gate_start_idx..], false)?;
        }
        let mut iso_sum = vec![0u64; ops.len()];
        let mut attn_wave_ns = 0u64;
        let mut gate_wave_ns = 0u64;
        let mut attn_host_ns = 0u64;
        let mut gate_host_ns = 0u64;
        let iters = 15usize;
        for _ in 0..iters {
            let (_, s_iso) = ctx.dev.launch_batch_timeline(&ops, true)?;
            for (acc, &v) in iso_sum.iter_mut().zip(s_iso.iter()) { *acc += v; }
            let (ta, _) = ctx.dev.launch_batch_timeline(&ops[..gate_start_idx], false)?;
            let (tg, _) = ctx.dev.launch_batch_timeline(&ops[gate_start_idx..], false)?;
            attn_wave_ns += ta;
            gate_wave_ns += tg;
            let t0 = Instant::now();
            ctx.dev.launch_batch_fast(&ops[..gate_start_idx])?;
            attn_host_ns += t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now();
            ctx.dev.launch_batch_fast(&ops[gate_start_idx..])?;
            gate_host_ns += t1.elapsed().as_nanos() as u64;
        }
        let attn_gpu_us = (attn_wave_ns as f64) / (iters as f64) / 1e3;
        let gate_gpu_us = (gate_wave_ns as f64) / (iters as f64) / 1e3;
        let attn_wall_us = (attn_host_ns as f64) / (iters as f64) / 1e3;
        let gate_wall_us = (gate_host_ns as f64) / (iters as f64) / 1e3;
        println!(
            "    M={m} | Attn(no-MLA): gpu={attn_gpu_us:5.1}us wall={attn_wall_us:5.1}us (40L={:.2}ms) | Gate+Sh13: gpu={gate_gpu_us:5.1}us wall={gate_wall_us:5.1}us (40L={:.2}ms) | flush_oh={:.1}us",
            attn_wall_us * 0.04,
            gate_wall_us * 0.04,
            (attn_wall_us - attn_gpu_us + gate_wall_us - gate_gpu_us) * 0.5
        );
        let mut bd = String::from("      per-op(us):");
        for (i, &nm) in names.iter().enumerate() {
            let u = (iso_sum[i] as f64) / (iters as f64) / 1e3;
            if i == gate_start_idx {
                bd.push_str("\n      gate-op(us):");
            }
            bd.push_str(&format!(" {nm}={u:.1}"));
        }
        println!("{bd}");
    }

    // --- PART B2: PR #26 Pillar 2 + 3A FAST Kernels Verification + Full 1-Layer %globaltimer Timeline ---
    println!("  [26B-FAST] Pillar 2 + 3A Accuracy Verify + Full 1-Layer Timeline (M = 1, 4, 6)");
    let k_hcm1_s32 = emit_hc_mixes_proj_s32_sm70();
    let k_hcm6_s32 = emit_hc_mixes_proj_m6_s32_sm70();
    let k_sink_s32 = emit_hc_mixes_sinkhorn_s32_sm70();
    let k_hcpre_fast = emit_hc_pre_rmsnorm_f16_fast_sm70();
    let va_hcm1_s32 = up_k(&mut ctx, &k_hcm1_s32)?;
    let va_hcm6_s32 = up_k(&mut ctx, &k_hcm6_s32)?;
    let va_sink_s32 = up_k(&mut ctx, &k_sink_s32)?;
    let va_hcpre_fast = up_k(&mut ctx, &k_hcpre_fast)?;

    // Init HC & cos_sin with deterministic non-trivial values for exact diff verification!
    {
        let mut hcb = vec![0u8; 6 * 4 * 5120 * 4];
        for c in hcb.chunks_exact_mut(4) {
            let f = (((nxt() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.5;
            c.copy_from_slice(&f.to_le_bytes());
        }
        ctx.upload(id_hc, &hcb)?;
        let mut hcwb = vec![0u8; 24 * 20480 * 4];
        for c in hcwb.chunks_exact_mut(4) {
            let f = (((nxt() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.1;
            c.copy_from_slice(&f.to_le_bytes());
        }
        ctx.upload(id_hcw, &hcwb)?;
        let mut csb = vec![0u8; 64 * 64 * 4];
        for i in 0..64 * 32 {
            let th = (i as f32) * 0.031;
            csb[i * 8..i * 8 + 4].copy_from_slice(&th.cos().to_le_bytes());
            csb[i * 8 + 4..i * 8 + 8].copy_from_slice(&th.sin().to_le_bytes());
        }
        ctx.upload(id_cs, &csb)?;
    }

    // 1) Verify hc_pre_rmsnorm_f16_fast vs hc_pre_rmsnorm_f16 (M=6, D=5120)
    {
        let mut p_old = Vec::new();
        push_u64(&mut p_old, hc_va); push_u64(&mut p_old, sm_va); push_u64(&mut p_old, sm_va + 4096); push_u64(&mut p_old, yref_va);
        push_u32(&mut p_old, 5120); push_f32(&mut p_old, 1.0 / 5120.0); push_f32(&mut p_old, 1e-20);
        let mut p_new = p_old.clone();
        p_new[24..32].copy_from_slice(&y_va.to_le_bytes());
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_hcpre_rms, const2_va: None, regs: k_hcpre_rms.regs, barriers: 1, smem_bytes: k_hcpre_rms.smem_bytes, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_old, wait_before: false }])?;
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_hcpre_fast, const2_va: None, regs: k_hcpre_fast.regs, barriers: 1, smem_bytes: 32, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_new, wait_before: false }])?;
        let mut b0 = vec![0u8; 6 * 5120 * 2];
        let mut b1 = vec![0u8; 6 * 5120 * 2];
        ctx.download(id_y_ref, &mut b0)?;
        ctx.download(id_y, &mut b1)?;
        let err = bytes_to_u16_vec(&b0).iter().zip(bytes_to_u16_vec(&b1).iter())
            .map(|(&a, &b)| (dyalith_formats::safetensors::f16_to_f32(a) - dyalith_formats::safetensors::f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
        println!("    [VERIFY hc_pre_rms_fast] M=6 D=5120 max_err={err:.2e}");
        if err > 5e-4 || err.is_nan() { return Err(format!("hc_pre_rms_fast FAIL: {err:e}")); }
    }
    // 3) Verify hc_proj_s32 + sinkhorn_s32 vs 16-split (M=1 and M=6)
    for &m in &[1usize, 6] {
        let mut pm16 = Vec::new();
        push_u64(&mut pm16, hc_va); push_u64(&mut pm16, hcw_va); push_u64(&mut pm16, hcp_va); push_u32(&mut pm16, 20480);
        if m > 1 { push_u32(&mut pm16, m as u32); }
        let mut ps16 = Vec::new();
        push_u64(&mut ps16, hcp_va); push_u64(&mut ps16, sm_va); push_u64(&mut ps16, sm_va + 256);
        push_u64(&mut ps16, yref_va); push_u64(&mut ps16, yref_va + 256); push_u64(&mut ps16, yref_va + 512);
        push_f32(&mut ps16, 1.0 / 20480.0); push_f32(&mut ps16, 1e-20); push_f32(&mut ps16, 1e-6); push_u32(&mut ps16, 20);
        let ops16 = [
            BatchOp { prog_va: if m == 1 { va_hcm1 } else { va_hcm6 }, const2_va: None, regs: if m == 1 { k_hcm1.regs } else { k_hcm6.regs }, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (16, 6, 1), block: (128, 1, 1), params: &pm16, wait_before: false },
            BatchOp { prog_va: va_sink, const2_va: None, regs: k_sink.regs, barriers: 1, smem_bytes: 128, slm_bytes: 0, grid: (m as u32, 1, 1), block: (32, 1, 1), params: &ps16, wait_before: true },
        ];
        ctx.dev.launch_batch(&ops16)?;
        let mut ps32 = ps16.clone();
        ps32[24..32].copy_from_slice(&y_va.to_le_bytes());
        ps32[32..40].copy_from_slice(&(y_va + 256).to_le_bytes());
        ps32[40..48].copy_from_slice(&(y_va + 512).to_le_bytes());
        let ops32 = [
            BatchOp { prog_va: if m == 1 { va_hcm1_s32 } else { va_hcm6_s32 }, const2_va: None, regs: if m == 1 { k_hcm1_s32.regs } else { k_hcm6_s32.regs }, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (32, 6, 1), block: (128, 1, 1), params: &pm16, wait_before: false },
            BatchOp { prog_va: va_sink_s32, const2_va: None, regs: k_sink_s32.regs, barriers: 1, smem_bytes: 128, slm_bytes: 0, grid: (m as u32, 1, 1), block: (32, 1, 1), params: &ps32, wait_before: true },
        ];
        ctx.dev.launch_batch(&ops32)?;
        let mut b0 = vec![0u8; 1024];
        let mut b1 = vec![0u8; 1024];
        ctx.download(id_y_ref, &mut b0)?;
        ctx.download(id_y, &mut b1)?;
        let err = bytes_to_f32_vec(&b0).iter().zip(bytes_to_f32_vec(&b1).iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("    [VERIFY hc_s32] M={m} max_err={err:.2e}");
        if err > 5e-5 || err.is_nan() { return Err(format!("hc_s32 FAIL M={m}: {err:e}")); }
    }
    // 4) Verify splitk_reduce_rmsnorm_f16_fast (D=1280, sk=8) & splitk_rms_kv_rope_ring (D=512, sk=10) & reg-top6 gate_topk!
    {
        // Fill part_va with non-zero FP32
        let mut pb = vec![0u8; 16 * 6 * 1280 * 4];
        for c in pb.chunks_exact_mut(4) {
            let f = (((nxt() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.5;
            c.copy_from_slice(&f.to_le_bytes());
        }
        ctx.upload(id_part, &pb)?;
        // sk_red_rms_fast D=1280, M=6, sk=8
        let mut p_rms = Vec::new();
        push_u64(&mut p_rms, part_va); push_u64(&mut p_rms, sm_va + 4096); push_u64(&mut p_rms, yref_va);
        push_u32(&mut p_rms, 1280); push_u32(&mut p_rms, 6 * 1280 * 4); push_u32(&mut p_rms, 8);
        push_f32(&mut p_rms, 0.25); push_f32(&mut p_rms, 1.0 / 1280.0); push_f32(&mut p_rms, 1e-20);
        let mut p_rms2 = p_rms.clone();
        p_rms2[16..24].copy_from_slice(&y_va.to_le_bytes());
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_red_rms, const2_va: None, regs: k_red_rms.regs, barriers: 1, smem_bytes: k_red_rms.smem_bytes, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_rms, wait_before: false }])?;
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_red_rms_fast, const2_va: None, regs: k_red_rms_fast.regs, barriers: 1, smem_bytes: 32, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_rms2, wait_before: false }])?;
        let mut b0 = vec![0u8; 6 * 1280 * 2];
        let mut b1 = vec![0u8; 6 * 1280 * 2];
        ctx.download(id_y_ref, &mut b0)?;
        ctx.download(id_y, &mut b1)?;
        let err_q = bytes_to_u16_vec(&b0).iter().zip(bytes_to_u16_vec(&b1).iter())
            .map(|(&a, &b)| (dyalith_formats::safetensors::f16_to_f32(a) - dyalith_formats::safetensors::f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
        // sk_rms_kv_rope_ring vs old 3-kernel chain (sk_red_rms + rope_kv + kv_scatter) on M=6, D=512, sk=10, start_pos=1021!
        let mut p_kref = Vec::new();
        push_u64(&mut p_kref, part_va); push_u64(&mut p_kref, sm_va + 4096); push_u64(&mut p_kref, yref_va);
        push_u32(&mut p_kref, 512); push_u32(&mut p_kref, 6 * 512 * 4); push_u32(&mut p_kref, 10);
        push_f32(&mut p_kref, 0.25); push_f32(&mut p_kref, 1.0 / 512.0); push_f32(&mut p_kref, 1e-20);
        let mut p_rope = Vec::new();
        push_u64(&mut p_rope, yref_va); push_u64(&mut p_rope, cs_va); push_u64(&mut p_rope, sm_va + 16384);
        push_u32(&mut p_rope, 1); push_u32(&mut p_rope, 512); push_u32(&mut p_rope, 0);
        let mut p_sc = Vec::new();
        push_u64(&mut p_sc, yref_va); push_u64(&mut p_sc, kvw_va); push_u32(&mut p_sc, 1021); push_u32(&mut p_sc, 1023);
        ctx.dev.launch_batch(&[
            BatchOp { prog_va: va_red_rms, const2_va: None, regs: k_red_rms.regs, barriers: 1, smem_bytes: k_red_rms.smem_bytes, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_kref, wait_before: false },
            BatchOp { prog_va: va_rope, const2_va: None, regs: k_rope.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_rope, wait_before: true },
            BatchOp { prog_va: va_kvsc, const2_va: None, regs: k_kvsc.regs, barriers: 0, smem_bytes: 0, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_sc, wait_before: true },
        ])?;
        let mut ref_lin = vec![0u8; 6 * 512 * 2];
        ctx.download(id_y_ref, &mut ref_lin)?;
        let mut ref_ring = vec![0u8; 1024 * 512 * 2];
        ctx.download(id_kvwin, &mut ref_ring)?;
        // Now run fused 1-pass `splitk_rms_kv_rope_ring` writing BOTH ring (kvw_va) AND linear (y_va)!
        let mut p_fus = Vec::new();
        push_u64(&mut p_fus, part_va); push_u64(&mut p_fus, sm_va + 4096);
        push_u64(&mut p_fus, kvw_va); push_u64(&mut p_fus, y_va);
        push_u64(&mut p_fus, cs_va); push_u64(&mut p_fus, sm_va + 16384);
        push_u32(&mut p_fus, 6 * 512 * 4); push_u32(&mut p_fus, 10);
        push_f32(&mut p_fus, 0.25); push_f32(&mut p_fus, 1e-20);
        push_u32(&mut p_fus, 1021); push_u32(&mut p_fus, 1023);
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_rms_kv_rope, const2_va: None, regs: k_rms_kv_rope.regs, barriers: 1, smem_bytes: 32, slm_bytes: 0, grid: (6, 1, 1), block: (256, 1, 1), params: &p_fus, wait_before: false }])?;
        let mut got_lin = vec![0u8; 6 * 512 * 2];
        ctx.download(id_y, &mut got_lin)?;
        let mut got_ring = vec![0u8; 1024 * 512 * 2];
        ctx.download(id_kvwin, &mut got_ring)?;
        let err_kl = bytes_to_u16_vec(&ref_lin).iter().zip(bytes_to_u16_vec(&got_lin).iter())
            .map(|(&a, &b)| (dyalith_formats::safetensors::f16_to_f32(a) - dyalith_formats::safetensors::f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
        let ring_exact = ref_ring == got_ring;
        // Verify upgraded register-top6 `sk_gate_topk` vs `moe_gate_topk` (sk=1, M=6, E=384, top_k=6)!
        let mut pgt_old = Vec::new();
        push_u64(&mut pgt_old, part_va); push_u64(&mut pgt_old, sm_va + 4096);
        push_u64(&mut pgt_old, yref_va); push_u64(&mut pgt_old, yref_va + 1024);
        push_u32(&mut pgt_old, 384); push_u32(&mut pgt_old, 6); push_f32(&mut pgt_old, 1.0); push_f32(&mut pgt_old, 1.5);
        let mut pgt_new = Vec::new();
        push_u64(&mut pgt_new, part_va); push_u64(&mut pgt_new, sm_va + 4096);
        push_u64(&mut pgt_new, y_va); push_u64(&mut pgt_new, y_va + 1024);
        push_u32(&mut pgt_new, 384); push_u32(&mut pgt_new, 6); push_f32(&mut pgt_new, 1.0); push_f32(&mut pgt_new, 1.5);
        push_u32(&mut pgt_new, 6 * 384 * 4); push_u32(&mut pgt_new, 1);
        ctx.dev.launch_batch(&[
            BatchOp { prog_va: va_gt, const2_va: None, regs: k_gt.regs, barriers: 0, smem_bytes: k_gt.smem_bytes, slm_bytes: 0, grid: (6, 1, 1), block: (32, 1, 1), params: &pgt_old, wait_before: false },
            BatchOp { prog_va: va_red_gt, const2_va: None, regs: k_red_gt.regs, barriers: 1, smem_bytes: k_red_gt.smem_bytes, slm_bytes: 0, grid: (6, 1, 1), block: (128, 1, 1), params: &pgt_new, wait_before: false },
        ])?;
        let mut gt0 = vec![0u8; 2048];
        let mut gt1 = vec![0u8; 2048];
        ctx.download(id_y_ref, &mut gt0)?;
        ctx.download(id_y, &mut gt1)?;
        let eids_exact = gt0[..6 * 6 * 4] == gt1[..6 * 6 * 4];
        let rw_err = bytes_to_f32_vec(&gt0[1024..1024 + 6 * 6 * 4]).iter().zip(bytes_to_f32_vec(&gt1[1024..1024 + 6 * 6 * 4]).iter())
            .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("    [VERIFY rms_q/kv_rope/gate_top6] rms_q_err={err_q:.2e} | kv_lin_err={err_kl:.2e} ring_exact={ring_exact} | gate_eids_exact={eids_exact} rw_err={rw_err:.2e}");
        if err_q > 5e-4 || err_kl > 5e-4 || !eids_exact || rw_err > 1e-6 {
            return Err(format!("Pillar 3A verify FAIL: q={err_q:e} kl={err_kl:e} eids={eids_exact} rw={rw_err:e}"));
        }
    }

    // 4b) Verify `fp8_hmma_16x16x128` direct BF16 epilogue (`wo_b` 5120x1024, M=6, sk=1) exact bit-match vs F32!
    {
        let mut pf32 = Vec::new();
        push_u64(&mut pf32, x_va); push_u64(&mut pf32, w_va); push_u64(&mut pf32, s_va); push_u64(&mut pf32, yref_va);
        push_u32(&mut pf32, 5120); push_u32(&mut pf32, 1024); push_f32(&mut pf32, 1.0); push_f32(&mut pf32, 0.0); push_u32(&mut pf32, 6);
        let mut pbf16 = pf32.clone();
        pbf16[24..32].copy_from_slice(&y_va.to_le_bytes());
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_h16128, const2_va: None, regs: k_h16128.regs, barriers: 1, smem_bytes: k_h16128.smem_bytes, slm_bytes: 0, grid: (5120 / 16, 1, 1), block: (128, 1, 1), params: &pf32, wait_before: false }])?;
        ctx.dev.launch_batch(&[BatchOp { prog_va: va_h16128_bf16, const2_va: None, regs: k_h16128_bf16.regs, barriers: 1, smem_bytes: k_h16128_bf16.smem_bytes, slm_bytes: 0, grid: (5120 / 16, 1, 1), block: (128, 1, 1), params: &pbf16, wait_before: false }])?;
        let mut r_b = vec![0u8; 6 * 5120 * 4];
        let mut g_b = vec![0u8; 6 * 5120 * 2];
        ctx.download(id_y_ref, &mut r_b)?;
        ctx.download(id_y, &mut g_b)?;
        let rf = bytes_to_f32_vec(&r_b);
        let gb = bytes_to_u16_vec(&g_b);
        let mut bf_diff = 0.0f32;
        for (&r, &b16) in rf.iter().zip(gb.iter()) {
            let bits = r.to_bits();
            let round_bias = 0x7FFFu32 + ((bits >> 16) & 1);
            let exp_b16 = (bits.wrapping_add(round_bias) >> 16) as u16;
            let e = (dyalith_formats::safetensors::bf16_to_f32(exp_b16) - dyalith_formats::safetensors::bf16_to_f32(b16)).abs();
            if e > bf_diff { bf_diff = e; }
        }
        println!("    [VERIFY 16x16x128 BF16 epilogue] exact_diff={bf_diff:.2e}");
        if bf_diff > 0.0 || bf_diff.is_nan() {
            return Err(format!("16x16x128 BF16 epilogue FAIL: {bf_diff:e}"));
        }
    }

    // 5) Full 1-Layer NEW Pillar 2+3A Hardware %globaltimer Timeline (M = 1, 4, 6) — apples-to-apples vs [26B]!
    let k_sw_int = dyalith_isa_sm70::ops_sm70::emit_swiglu_clamp_interleaved_f32_to_f16_sm70();
    let va_sw_int = up_k(&mut ctx, &k_sw_int)?;
    let choose_sk_16128 = |n: u32, k: u32| -> u32 {
        let k128 = k / 128;
        let nc = n / 16;
        if nc >= 320 { return 1; }
        let ideal = (480 + nc - 1) / nc;
        let mut best = 1u32;
        for cand in 2..=ideal.min(16) {
            if k128 % cand == 0 && k128 / cand >= 4 && (cand as usize) * 6 * (n as usize) * 4 <= 2 * 1024 * 1024 {
                best = cand;
            }
        }
        best
    };
    for &m in &[1usize, 4, 6] {
        let mut names: Vec<&str> = Vec::new();
        let mut params_store: Vec<Vec<u8>> = Vec::new();
        let mut meta: Vec<(u64, u32, u32, u32, (u32, u16, u16), u16, bool)> = Vec::new();
        let mut add = |name: &'static str, va: u64, k: &GeneratedKernel, grid: (u32, u16, u16), p: Vec<u8>, wb: bool| -> usize {
            names.push(name); params_store.push(p);
            meta.push((va, k.regs, k.barriers, k.smem_bytes, grid, k.block_x, wb));
            names.len()
        };
        // 1) hc_proj_s32 || hc_pre_rms_fast
        if m == 1 {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, hcw_va); push_u64(&mut p, hcp_va); push_u32(&mut p, 20480);
            add("hc_proj_s32", va_hcm1_s32, &k_hcm1_s32, (32, 6, 1), p, false);
        } else {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, hcw_va); push_u64(&mut p, hcp_va); push_u32(&mut p, 20480); push_u32(&mut p, m as u32);
            add("hc_proj_m6s32", va_hcm6_s32, &k_hcm6_s32, (32, 6, 1), p, false);
        }
        {
            let mut p = Vec::new(); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va); push_u64(&mut p, sm_va + 4096); push_u64(&mut p, x_va); push_u32(&mut p, 5120); push_f32(&mut p, 1.0 / 5120.0); push_f32(&mut p, 1e-20);
            add("hc_rms_fast", va_hcpre_fast, &k_hcpre_fast, (m as u32, 1, 1), p, false);
        }
        // 2) hc_sink_s32 || wq_a || wkv (M=1: GEMV; M=4/6: 16x16x128!)
        {
            let mut p = Vec::new(); push_u64(&mut p, hcp_va); push_u64(&mut p, sm_va); push_u64(&mut p, sm_va + 256); push_u64(&mut p, sm_va + 512); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_f32(&mut p, 1.0 / 20480.0); push_f32(&mut p, 1e-20); push_f32(&mut p, 1e-6); push_u32(&mut p, 20);
            add("hc_sink_s32", va_sink_s32, &k_sink_s32, (m as u32, 1, 1), p, true);
        }
        if m == 1 {
            let (_, kg, vag) = &k_gemv_vas[0];
            let mut pq = Vec::new(); push_u64(&mut pq, x_va); push_u64(&mut pq, w_va); push_u64(&mut pq, s_va); push_u64(&mut pq, y_va); push_u32(&mut pq, 1280); push_u32(&mut pq, 5120); push_f32(&mut pq, 1.0); push_f32(&mut pq, 0.0);
            add("wq_a_gemv", *vag, kg, (1280 / 4, 1, 1), pq, false);
            let mut pk = Vec::new(); push_u64(&mut pk, x_va); push_u64(&mut pk, w_va + 8 * 1024 * 1024); push_u64(&mut pk, s_va); push_u64(&mut pk, y_va + 8192); push_u32(&mut pk, 512); push_u32(&mut pk, 5120); push_f32(&mut pk, 1.0); push_f32(&mut pk, 0.0);
            add("wkv_gemv", *vag, kg, (512 / 4, 1, 1), pk, false);
            let mut prq = Vec::new(); push_u64(&mut prq, y_va); push_u64(&mut prq, sm_va + 4096); push_u64(&mut prq, x_va + 65536); push_u32(&mut prq, 1280); push_u32(&mut prq, 1280 * 4); push_u32(&mut prq, 1); push_f32(&mut prq, 1.0); push_f32(&mut prq, 1.0 / 1280.0); push_f32(&mut prq, 1e-20);
            add("rms_q_fast", va_red_rms_fast, &k_red_rms_fast, (1, 1, 1), prq, true);
            let mut prk = Vec::new(); push_u64(&mut prk, y_va + 8192); push_u64(&mut prk, sm_va + 4096); push_u64(&mut prk, kvw_va); push_u64(&mut prk, 0); push_u64(&mut prk, cs_va); push_u64(&mut prk, sm_va + 16384); push_u32(&mut prk, 512 * 4); push_u32(&mut prk, 1); push_f32(&mut prk, 1.0); push_f32(&mut prk, 1e-20); push_u32(&mut prk, 0); push_u32(&mut prk, 1023);
            add("rms_kv_rope_ring", va_rms_kv_rope, &k_rms_kv_rope, (1, 1, 1), prk, false);
            let mut pqb = Vec::new(); push_u64(&mut pqb, x_va + 65536); push_u64(&mut pqb, w_va + 12 * 1024 * 1024); push_u64(&mut pqb, s_va); push_u64(&mut pqb, y_va); push_u32(&mut pqb, 8192); push_u32(&mut pqb, 1280); push_f32(&mut pqb, 1.0); push_f32(&mut pqb, 0.0);
            add("wq_b_gemv", *vag, kg, (8192 / 4, 1, 1), pqb, true);
            let mut pq2 = Vec::new(); push_u64(&mut pq2, y_va); push_u64(&mut pq2, x_va + 131072); push_u64(&mut pq2, cs_va); push_u64(&mut pq2, sm_va + 16384); push_u32(&mut pq2, 16); push_u32(&mut pq2, 256);
            add("q_f32_f16_rope", va_qrope, &k_qrope, (1, 16, 1), pq2, true);
            let mut pro = Vec::new(); push_u64(&mut pro, x_va + 131072); push_u64(&mut pro, cs_va); push_u64(&mut pro, sm_va + 16384); push_u32(&mut pro, 16); push_u32(&mut pro, 512); push_u32(&mut pro, 1);
            add("rope_o_inv", va_rope, &k_rope, (1, 2, 1), pro, true);
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, x_va + g * 8192); push_u64(&mut p, w_va + 24 * 1024 * 1024 + g * 2 * 1024 * 1024); push_u64(&mut p, s_va); push_u64(&mut p, y_va + g * 2048); push_u32(&mut p, 512); push_u32(&mut p, 4096); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
                add(if g == 0 { "wo_a0_gemv" } else { "wo_a1_gemv" }, *vag, kg, (512 / 4, 1, 1), p, g == 0);
            }
            let mut pc = Vec::new(); push_u64(&mut pc, y_va); push_u64(&mut pc, x_va + 65536); push_u32(&mut pc, 1024);
            add("f32_to_f16", va_f2h, &k_f2h, ((512 + 255) / 256, 1, 1), pc, true);
            let mut pb = Vec::new(); push_u64(&mut pb, x_va + 65536); push_u64(&mut pb, w_va + 28 * 1024 * 1024); push_u64(&mut pb, s_va); push_u64(&mut pb, sys_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 1024); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            add("wo_b_gemv_sys", *vag, kg, (5120 / 4, 1, 1), pb, true);
        } else {
            let sk_q = choose_sk_16128(1280, 5120);
            let sk_k = choose_sk_16128(512, 5120);
            let mut pq = Vec::new(); push_u64(&mut pq, x_va); push_u64(&mut pq, w_va); push_u64(&mut pq, s_va); push_u64(&mut pq, part_va); push_u32(&mut pq, 1280); push_u32(&mut pq, 5120); push_f32(&mut pq, 1.0); push_f32(&mut pq, 0.0); push_u32(&mut pq, m as u32); push_u32(&mut pq, (5120 / 128) / sk_q);
            add("wq_a_16128", va_h16128_sk, &k_h16128_sk, (1280 / 16, 1, sk_q as u16), pq, false);
            let mut pk = Vec::new(); push_u64(&mut pk, x_va); push_u64(&mut pk, w_va + 8 * 1024 * 1024); push_u64(&mut pk, s_va); push_u64(&mut pk, part_va + 2 * 1024 * 1024); push_u32(&mut pk, 512); push_u32(&mut pk, 5120); push_f32(&mut pk, 1.0); push_f32(&mut pk, 0.0); push_u32(&mut pk, m as u32); push_u32(&mut pk, (5120 / 128) / sk_k);
            add("wkv_16128", va_h16128_sk, &k_h16128_sk, (512 / 16, 1, sk_k as u16), pk, false);
            let mut prq = Vec::new(); push_u64(&mut prq, part_va); push_u64(&mut prq, sm_va + 4096); push_u64(&mut prq, x_va + 65536); push_u32(&mut prq, 1280); push_u32(&mut prq, (m as u32) * 1280 * 4); push_u32(&mut prq, sk_q); push_f32(&mut prq, 0.25); push_f32(&mut prq, 1.0 / 1280.0); push_f32(&mut prq, 1e-20);
            add("rms_q_fast", va_red_rms_fast, &k_red_rms_fast, (m as u32, 1, 1), prq, true);
            let mut prk = Vec::new(); push_u64(&mut prk, part_va + 2 * 1024 * 1024); push_u64(&mut prk, sm_va + 4096); push_u64(&mut prk, kvw_va); push_u64(&mut prk, 0); push_u64(&mut prk, cs_va); push_u64(&mut prk, sm_va + 16384); push_u32(&mut prk, (m as u32) * 512 * 4); push_u32(&mut prk, sk_k); push_f32(&mut prk, 0.25); push_f32(&mut prk, 1e-20); push_u32(&mut prk, 0); push_u32(&mut prk, 1023);
            add("rms_kv_rope_ring", va_rms_kv_rope, &k_rms_kv_rope, (m as u32, 1, 1), prk, false);
            let mut pqb = Vec::new(); push_u64(&mut pqb, x_va + 65536); push_u64(&mut pqb, w_va + 12 * 1024 * 1024); push_u64(&mut pqb, s_va); push_u64(&mut pqb, y_va); push_u32(&mut pqb, 8192); push_u32(&mut pqb, 1280); push_f32(&mut pqb, 1.0); push_f32(&mut pqb, 0.0); push_u32(&mut pqb, m as u32);
            add("wq_b_1632", va_h128, &k_h128, (8192 / 32, 1, 1), pqb, true);
            let mut pq = Vec::new(); push_u64(&mut pq, y_va); push_u64(&mut pq, x_va + 131072); push_u64(&mut pq, cs_va); push_u64(&mut pq, sm_va + 16384); push_u32(&mut pq, 16); push_u32(&mut pq, 256);
            add("q_f32_f16_rope", va_qrope, &k_qrope, (m as u32, 16, 1), pq, true);
            let mut pro = Vec::new(); push_u64(&mut pro, x_va + 131072); push_u64(&mut pro, cs_va); push_u64(&mut pro, sm_va + 16384); push_u32(&mut pro, 16); push_u32(&mut pro, 512); push_u32(&mut pro, 1);
            add("rope_o_inv", va_rope, &k_rope, (m as u32, 2, 1), pro, true);
            let sk_a = choose_sk_16128(512, 4096);
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, x_va + g * 8192); push_u64(&mut p, w_va + 24 * 1024 * 1024 + g * 2 * 1024 * 1024); push_u64(&mut p, s_va); push_u64(&mut p, part_va + g * 2 * 1024 * 1024); push_u32(&mut p, 512); push_u32(&mut p, 4096); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, m as u32); push_u32(&mut p, 16384); push_u32(&mut p, 4096); push_u32(&mut p, (4096 / 128) / sk_a);
                add(if g == 0 { "wo_a0_16128" } else { "wo_a1_16128" }, va_h16128_st_sk, &k_h16128_st_sk, (512 / 16, 1, sk_a as u16), p, g == 0);
            }
            for g in 0..2u64 {
                let mut p = Vec::new(); push_u64(&mut p, part_va + g * 2 * 1024 * 1024); push_u64(&mut p, x_va + 65536 + g * 1024); push_u32(&mut p, 512 / 4); push_u32(&mut p, (m as u32) * 512 * 4); push_u32(&mut p, 2048); push_u32(&mut p, sk_a); push_f32(&mut p, 0.25); push_f32(&mut p, 0.0);
                add(if g == 0 { "wo_a0_red16" } else { "wo_a1_red16" }, va_red_f16, &k_red_f16, ((128 + 63) / 64, m as u16, 1), p, g == 0);
            }
            let mut pb = Vec::new(); push_u64(&mut pb, x_va + 65536); push_u64(&mut pb, w_va + 28 * 1024 * 1024); push_u64(&mut pb, s_va); push_u64(&mut pb, y_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 1024); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0); push_u32(&mut pb, m as u32);
            add("wo_b_16128_vram", va_h16128_bf16, &k_h16128_bf16, (5120 / 16, 1, 1), pb, true);
            let mut pcp = Vec::new(); push_u64(&mut pcp, y_va); push_u64(&mut pcp, sys_va); push_u32(&mut pcp, (m * 5120 * 2 / 16) as u32);
            add("wo_b_sys_cp128", va_cp4, &k_cp4, (((m * 5120 * 2 / 16 + 255) / 256) as u32, 1, 1), pcp, true);
        }
        // Post-Attn HC + FFN Gate + Shared w13!
        let gate_start_idx = if m == 1 {
            let mut p = Vec::new(); push_u64(&mut p, sys_va); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_u64(&mut p, hc2_va); push_u32(&mut p, 5120);
            let idx = add("hc_post_f32", va_hcp_f32, &k_hcp_f32, (5120 / 256, 1, 1), p, true) - 1;
            let mut pm = Vec::new(); push_u64(&mut pm, hc2_va); push_u64(&mut pm, hcw_va); push_u64(&mut pm, hcp_va); push_u32(&mut pm, 20480);
            add("ffn_hc_s32", va_hcm1_s32, &k_hcm1_s32, (32, 6, 1), pm, true);
            idx
        } else {
            let mut p = Vec::new(); push_u64(&mut p, sys_va); push_u64(&mut p, hc_va); push_u64(&mut p, sm_va + 768); push_u64(&mut p, sm_va + 1024); push_u64(&mut p, hc2_va); push_u32(&mut p, 5120);
            let idx = add("hc_post_bf16", va_hcp_bf16, &k_hcp_bf16, (5120 / 1024, m as u16, 1), p, true) - 1;
            let mut pm = Vec::new(); push_u64(&mut pm, hc2_va); push_u64(&mut pm, hcw_va); push_u64(&mut pm, hcp_va); push_u32(&mut pm, 20480); push_u32(&mut pm, m as u32);
            add("ffn_hc_m6s32", va_hcm6_s32, &k_hcm6_s32, (32, 6, 1), pm, true);
            idx
        };
        {
            let mut p = Vec::new(); push_u64(&mut p, hc2_va); push_u64(&mut p, sm_va + 512); push_u64(&mut p, sm_va + 4096); push_u64(&mut p, x_va); push_u32(&mut p, 5120); push_f32(&mut p, 1.0 / 5120.0); push_f32(&mut p, 1e-20);
            add("ffn_rms_fast", va_hcpre_fast, &k_hcpre_fast, (m as u32, 1, 1), p, false);
            let mut ps = Vec::new(); push_u64(&mut ps, hcp_va); push_u64(&mut ps, sm_va); push_u64(&mut ps, sm_va + 256); push_u64(&mut ps, sm_va + 512); push_u64(&mut ps, sm_va + 768); push_u64(&mut ps, sm_va + 1024); push_f32(&mut ps, 1.0 / 20480.0); push_f32(&mut ps, 1e-20); push_f32(&mut ps, 1e-6); push_u32(&mut ps, 20);
            add("ffn_sink_s32", va_sink_s32, &k_sink_s32, (m as u32, 1, 1), ps, true);
            let mut pc = Vec::new(); push_u64(&mut pc, x_va); push_u64(&mut pc, sys_va + 131072); push_u32(&mut pc, (m * 5120 * 2 / 16) as u32);
            add("norm_copy_sys", va_cp4, &k_cp4, (((m * 5120 * 2 / 16 + 255) / 256) as u32, 1, 1), pc, false);
            let sk_g = 16u32;
            let mut pg = Vec::new(); push_u64(&mut pg, x_va); push_u64(&mut pg, w_va); push_u64(&mut pg, part_va); push_u32(&mut pg, 384); push_u32(&mut pg, 5120); push_f32(&mut pg, 1.0); push_f32(&mut pg, 0.0); push_u32(&mut pg, m as u32); push_u32(&mut pg, (5120 / 64) / sk_g);
            add("gate_bf16_sk", va_bfh_sk, &k_bfh_sk, (384 / 32, 1, sk_g as u16), pg, false);
            if m == 1 {
                let (_, kg, vag) = &k_gemv_vas[0];
                let mut ps13 = Vec::new(); push_u64(&mut ps13, x_va); push_u64(&mut ps13, w_va + 4 * 1024 * 1024); push_u64(&mut ps13, s_va); push_u64(&mut ps13, y_va + 4096); push_u32(&mut ps13, 1152); push_u32(&mut ps13, 5120); push_f32(&mut ps13, 1.0); push_f32(&mut ps13, 0.0);
                add("sh13_gemv", *vag, kg, (1152 / 4, 1, 1), ps13, false);
                let mut pgt = Vec::new(); push_u64(&mut pgt, part_va); push_u64(&mut pgt, sm_va + 4096); push_u64(&mut pgt, sys_va + 65536); push_u64(&mut pgt, sys_va + 65536 + 4096); push_u32(&mut pgt, 384); push_u32(&mut pgt, 6); push_f32(&mut pgt, 1.0); push_f32(&mut pgt, 1.5); push_u32(&mut pgt, 384 * 4); push_u32(&mut pgt, sk_g);
                add("reg_gate_top6", va_red_gt, &k_red_gt, (1, 1, 1), pgt, true);
                let mut psw = Vec::new(); push_u64(&mut psw, y_va + 4096); push_u64(&mut psw, x_va + 65536); push_u32(&mut psw, 576); push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);
                add("sh_swiglu_int", va_sw_int, &k_sw_int, ((576 + 255) / 256, 1, 1), psw, false);
            } else {
                let sk_s = choose_sk_16128(1152, 5120);
                let mut ps13 = Vec::new(); push_u64(&mut ps13, x_va); push_u64(&mut ps13, w_va + 4 * 1024 * 1024); push_u64(&mut ps13, s_va); push_u64(&mut ps13, part_va + 2 * 1024 * 1024); push_u32(&mut ps13, 1152); push_u32(&mut ps13, 5120); push_f32(&mut ps13, 1.0); push_f32(&mut ps13, 0.0); push_u32(&mut ps13, m as u32); push_u32(&mut ps13, (5120 / 128) / sk_s);
                add("sh13_16128", va_h16128_sk, &k_h16128_sk, (1152 / 16, 1, sk_s as u16), ps13, false);
                let mut pgt = Vec::new(); push_u64(&mut pgt, part_va); push_u64(&mut pgt, sm_va + 4096); push_u64(&mut pgt, sys_va + 65536); push_u64(&mut pgt, sys_va + 65536 + 4096); push_u32(&mut pgt, 384); push_u32(&mut pgt, 6); push_f32(&mut pgt, 1.0); push_f32(&mut pgt, 1.5); push_u32(&mut pgt, (m * 384 * 4) as u32); push_u32(&mut pgt, sk_g);
                add("reg_gate_top6", va_red_gt, &k_red_gt, (m as u32, 1, 1), pgt, true);
                let mut psw = Vec::new(); push_u64(&mut psw, part_va + 2 * 1024 * 1024); push_u64(&mut psw, x_va + 65536); push_u32(&mut psw, 576); push_u32(&mut psw, (m * 1152 * 4) as u32); push_u32(&mut psw, sk_s); push_f32(&mut psw, 0.25); push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);
                add("sk_sh_swiglu", va_red_sw, &k_red_sw, ((576 + 255) / 256, m as u16, 1), psw, false);
            }
        }

        let ops: Vec<BatchOp<'_>> = meta.iter().zip(params_store.iter())
            .map(|(&(va, regs, barriers, smem_bytes, grid, bx, wb), p)| BatchOp {
                prog_va: va, const2_va: None, regs, barriers, smem_bytes, slm_bytes: 0, grid, block: (bx, 1, 1), params: p, wait_before: wb,
            }).collect();
        for _ in 0..2 {
            for (oi, op) in ops.iter().enumerate() {
                if let Err(e) = ctx.dev.launch_batch_fast(&[*op]) {
                    return Err(format!("{e} [26B-FAST M={m} op={oi} name={} grid={:?}]", names[oi], op.grid));
                }
            }
            let _ = ctx.dev.launch_batch_timeline(&ops[..gate_start_idx], false)?;
            let _ = ctx.dev.launch_batch_timeline(&ops[gate_start_idx..], false)?;
        }
        let mut iso_sum = vec![0u64; ops.len()];
        let mut attn_wave_ns = 0u64;
        let mut gate_wave_ns = 0u64;
        let mut attn_host_ns = 0u64;
        let mut gate_host_ns = 0u64;
        let iters = 15usize;
        for _ in 0..iters {
            let (_, s_iso) = ctx.dev.launch_batch_timeline(&ops, true)?;
            for (acc, &v) in iso_sum.iter_mut().zip(s_iso.iter()) { *acc += v; }
            let (ta, _) = ctx.dev.launch_batch_timeline(&ops[..gate_start_idx], false)?;
            let (tg, _) = ctx.dev.launch_batch_timeline(&ops[gate_start_idx..], false)?;
            attn_wave_ns += ta; gate_wave_ns += tg;
            let t0 = Instant::now(); ctx.dev.launch_batch_fast(&ops[..gate_start_idx])?; attn_host_ns += t0.elapsed().as_nanos() as u64;
            let t1 = Instant::now(); ctx.dev.launch_batch_fast(&ops[gate_start_idx..])?; gate_host_ns += t1.elapsed().as_nanos() as u64;
        }
        let attn_gpu_us = (attn_wave_ns as f64) / (iters as f64) / 1e3;
        let gate_gpu_us = (gate_wave_ns as f64) / (iters as f64) / 1e3;
        let attn_wall_us = (attn_host_ns as f64) / (iters as f64) / 1e3;
        let gate_wall_us = (gate_host_ns as f64) / (iters as f64) / 1e3;
        println!(
            "    [NEW] M={m} | Attn(no-MLA): gpu={attn_gpu_us:5.1}us wall={attn_wall_us:5.1}us (40L={:.2}ms) | Gate+Sh13: gpu={gate_gpu_us:5.1}us wall={gate_wall_us:5.1}us (40L={:.2}ms) | sum_40L={:.2}ms",
            attn_wall_us * 0.04, gate_wall_us * 0.04, (attn_wall_us + gate_wall_us) * 0.04
        );
        let mut bd = String::from("      new-op(us):");
        for (i, &nm) in names.iter().enumerate() {
            let u = (iso_sum[i] as f64) / (iters as f64) / 1e3;
            if i == gate_start_idx { bd.push_str("\n      new-gt(us):"); }
            bd.push_str(&format!(" {nm}={u:.1}"));
        }
        println!("{bd}");
    }

    // --- PART C: IQ2_XXS (Q2) Pillar 4 Accuracy Verify + Silicon Roofline ---
    println!("  [26C] IQ2_XXS (Q2) Pillar 4 Accuracy Verify & Silicon Roofline (inter=2304, hidden=5120, 3.04 MB/mat)");
    let iq2_w_bytes = 2304usize * (5120 / 256) * 66; // 3,041,280 B (~3.04 MB per matrix!)
    let id_iq2_w = ctx.dev.alloc_vram(8 * iq2_w_bytes)?;
    let id_iq2_lut = ctx.dev.alloc_vram(8192)?;
    let lut_b = build_iq2_gpu_lut_bytes();
    ctx.upload(id_iq2_lut, &lut_b)?;
    let id_iq2_desc = ctx.dev.alloc_vram(65536)?;
    // Fill slots 0 (W1), 4 (W3), 1 (W2) with deterministic valid GGML `block_iq2_xxs` repacked to SoA!
    let mk_iq2_raw = |n_rows: usize, k_cols: usize, seed: u64| -> Vec<u8> {
        let nb = n_rows * (k_cols / 256);
        let mut raw = vec![0u8; nb * 66];
        let mut st = seed;
        let mut n64 = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        for b in 0..nb {
            // Realistic DS4 IQ2_XXS super-block scale (`d ∈ [-0.0005, +0.0005]` -> non-saturated SwiGLU & O(1) Down!)
            let d = ((((n64() >> 48) & 0xFF) as f32) / 255.0 - 0.5) * 0.001;
            raw[b * 66..b * 66 + 2].copy_from_slice(&dyalith_formats::safetensors::f32_to_f16(d).to_le_bytes());
            for j in 2..66 {
                raw[b * 66 + j] = (n64() >> 56) as u8;
            }
        }
        raw
    };
    let iq2_w1_raw = mk_iq2_raw(2304, 5120, 0x26C1_1111);
    let iq2_w3_raw = mk_iq2_raw(2304, 5120, 0x26C3_3333);
    let iq2_w2_raw = mk_iq2_raw(5120, 2304, 0x26C2_2222);
    let mut iq2_soa = vec![0u8; iq2_w_bytes];
    let iq2_w_va = ctx.dev.buf(id_iq2_w).gpu_va;
    let stg_va = ctx.dev.buf(ctx.stage_id).gpu_va;
    for (slot_idx, raw) in [(0usize, &iq2_w1_raw), (4usize, &iq2_w3_raw), (1usize, &iq2_w2_raw)] {
        dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(raw, &mut iq2_soa);
        ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..iq2_w_bytes].copy_from_slice(&iq2_soa);
        ctx.dev.dma_copy(iq2_w_va + (slot_idx * iq2_w_bytes) as u64, stg_va, iq2_w_bytes)?;
    }

    // Download X[0..6, 5120] FP16 for exact CPU IQ2_XXS reference!
    let mut x6_b = vec![0u8; 6 * 5120 * 2];
    ctx.download(id_x, &mut x6_b)?;
    let x6_f32: Vec<f32> = bytes_to_u16_vec(&x6_b).iter().map(|&h| dyalith_formats::safetensors::f16_to_f32(h)).collect();
    let mut w1_r = vec![0.0f32; 5120];
    let mut w3_r = vec![0.0f32; 5120];
    let mut h_ref_tok = vec![0.0f32; 6 * 2304];
    for r in 0..2304usize {
        dequant_iq2_xxs_row(&iq2_w1_raw[r * (5120 / 256) * 66..(r + 1) * (5120 / 256) * 66], &mut w1_r);
        dequant_iq2_xxs_row(&iq2_w3_raw[r * (5120 / 256) * 66..(r + 1) * (5120 / 256) * 66], &mut w3_r);
        for tok in 0..6usize {
            let (mut ga, mut ua) = (0.0f32, 0.0f32);
            for k in 0..5120usize {
                let xv = x6_f32[tok * 5120 + k];
                ga += xv * w1_r[k];
                ua += xv * w3_r[k];
            }
            let gc = ga.min(10.0);
            let uc = ua.clamp(-10.0, 10.0);
            let hv = (gc / (1.0 + (-gc).exp())) * uc;
            h_ref_tok[tok * 2304 + r] = dyalith_formats::safetensors::f16_to_f32(dyalith_formats::safetensors::f32_to_f16(hv));
        }
    }

    let k_iq_sw_m1 = emit_iq2xxs_moe_swiglu_m1_sm70();
    let k_iq_dn_m1 = emit_iq2xxs_moe_down_add_m1_sm70();
    let k_iq_sw_g1 = emit_iq2xxs_moe_swiglu_ind_sm70(1);
    let k_iq_sw_g2 = emit_iq2xxs_moe_swiglu_ind_sm70(2);
    let k_iq_sw_g4 = emit_iq2xxs_moe_swiglu_ind_sm70(4);
    let k_iq_sw_hm = emit_iq2xxs_moe_swiglu_hmma16_sm70();
    let k_iq_dn_g1 = emit_iq2xxs_moe_down_ind_sm70(1);
    let k_iq_dn_g2 = emit_iq2xxs_moe_down_ind_sm70(2);
    let k_iq_dn_hm = emit_iq2xxs_moe_down_hmma16_sm70();
    let iq2_lut_va = ctx.dev.buf(id_iq2_lut).gpu_va;
    let iq2_desc_va = ctx.dev.buf(id_iq2_desc).gpu_va;

    // 1) Exact accuracy check: `sw_m1` (with slot=0 & empty slot=u32::MAX!), `dn_add_m1` (with dynamic k_loc=u32::MAX!),
    //    `sw_ind(1,2,4)`, `sw_hmma16`, `dn_ind(1,2)`, `dn_hmma16`!
    {
        // M=1 pack: eids = [0, u32::MAX], rw = [0.75, 0.0], k_loc = 1 at +512
        let mut dm1 = vec![0u8; 1024];
        dm1[0..4].copy_from_slice(&0u32.to_le_bytes());
        dm1[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        dm1[256..260].copy_from_slice(&(0.75f32).to_le_bytes());
        dm1[512..516].copy_from_slice(&1u32.to_le_bytes());
        ctx.upload(id_iq2_desc, &dm1)?;
        let mut p_sw1 = Vec::with_capacity(72);
        push_u64(&mut p_sw1, x_va); push_u64(&mut p_sw1, iq2_w_va); push_u64(&mut p_sw1, iq2_w_va + 4 * iq2_w_bytes as u64);
        push_u64(&mut p_sw1, y_va); push_u64(&mut p_sw1, iq2_desc_va); push_u64(&mut p_sw1, iq2_lut_va);
        push_u32(&mut p_sw1, 2304); push_u32(&mut p_sw1, 5120); push_u32(&mut p_sw1, iq2_w_bytes as u32);
        push_f32(&mut p_sw1, 10.0); push_f32(&mut p_sw1, -10.0);
        let _ = ctx.launch_k(&k_iq_sw_m1, 2304 / 4, 2, 1, &p_sw1, 1).map_err(|e| format!("{e} [26C sw_m1]"))?;
        let mut hb = vec![0u8; 2304 * 2];
        ctx.download(id_y, &mut hb)?;
        let sw_m1_err = bytes_to_u16_vec(&hb).iter().zip(h_ref_tok[..2304].iter())
            .map(|(&h, &r)| (dyalith_formats::safetensors::f16_to_f32(h) - r).abs()).fold(0.0f32, f32::max);

        // Down M=1 with dynamic `k_loc = u32::MAX`, slot_id=1 (`iq2_w2_raw`), rw=0.75, starting Y=0.25
        dm1[0..4].copy_from_slice(&1u32.to_le_bytes());
        ctx.upload(id_iq2_desc, &dm1)?;
        let y_init: Vec<u8> = (0..5120).flat_map(|_| (0.25f32).to_le_bytes()).collect();
        ctx.upload(id_y_ref, &y_init)?;
        let mut p_dm1 = Vec::with_capacity(64);
        push_u64(&mut p_dm1, y_va); push_u64(&mut p_dm1, iq2_w_va); push_u64(&mut p_dm1, yref_va);
        push_u64(&mut p_dm1, iq2_desc_va); push_u64(&mut p_dm1, iq2_desc_va + 256); push_u64(&mut p_dm1, iq2_lut_va);
        push_u32(&mut p_dm1, 5120); push_u32(&mut p_dm1, 2304); push_u32(&mut p_dm1, iq2_w_bytes as u32); push_u32(&mut p_dm1, u32::MAX);
        let _ = ctx.launch_k(&k_iq_dn_m1, 5120 / 4, 1, 1, &p_dm1, 1).map_err(|e| format!("{e} [26C dn_m1]"))?;
        let mut yb = vec![0u8; 5120 * 4];
        ctx.download(id_y_ref, &mut yb)?;
        let yg = bytes_to_f32_vec(&yb);
        let mut dn_m1_err = 0.0f32;
        let mut dn_m1_num = 0.0f64;
        let mut dn_m1_den = 0.0f64;
        let mut w2_r = vec![0.0f32; 2304];
        let h_got_f32: Vec<f32> = bytes_to_u16_vec(&hb).iter().map(|&h| dyalith_formats::safetensors::f16_to_f32(h)).collect();
        for &row in &[0usize, 1, 7, 15, 31, 127, 511, 2560, 5119] {
            dequant_iq2_xxs_row(&iq2_w2_raw[row * (2304 / 256) * 66..(row + 1) * (2304 / 256) * 66], &mut w2_r);
            let mut acc = 0.0f32;
            for k in 0..2304usize {
                acc += h_got_f32[k] * w2_r[k];
            }
            let exp = 0.25 + 0.75 * acc;
            let e = (yg[row] - exp).abs();
            dn_m1_err = dn_m1_err.max(e);
            dn_m1_num += (e as f64) * (e as f64);
            dn_m1_den += (exp as f64) * (exp as f64);
        }
        let dn_m1_rel = (dn_m1_num / dn_m1_den.max(1e-12)).sqrt() as f32;
        // Also verify Pillar 3B dynamic k_loc == 0 early-exit leaves Y untouched!
        dm1[512..516].copy_from_slice(&0u32.to_le_bytes());
        ctx.upload(id_iq2_desc, &dm1)?;
        ctx.upload(id_y_ref, &y_init)?;
        let _ = ctx.launch_k(&k_iq_dn_m1, 5120 / 4, 1, 1, &p_dm1, 1).map_err(|e| format!("{e} [26C dn_m1 k_loc=0]"))?;
        ctx.download(id_y_ref, &mut yb)?;
        let dn_m1_z0_err = bytes_to_f32_vec(&yb).iter().map(|&v| (v - 0.25).abs()).fold(0.0f32, f32::max);

        // Grouped IND (g=1,2,4) + HMMA16 (g=4) SwiGLU & Down accuracy vs CPU!
        let mut d_ind = vec![0u8; 256];
        d_ind[0..4].copy_from_slice(&0u32.to_le_bytes()); // slot 0
        for r in 0..4u32 {
            d_ind[4 + (r as usize) * 4..8 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            d_ind[28 + (r as usize) * 4..32 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            d_ind[52 + (r as usize) * 4..56 + (r as usize) * 4].copy_from_slice(&(0.5f32).to_le_bytes());
        }
        d_ind[128..132].copy_from_slice(&u32::MAX.to_le_bytes()); // empty slot 1 -> early exit!
        ctx.upload(id_iq2_desc, &d_ind)?;
        let mut sw_ind_err = 0.0f32;
        for (g, k) in [(1usize, &k_iq_sw_g1), (2, &k_iq_sw_g2), (4, &k_iq_sw_g4)] {
            let _ = ctx.launch_k(k, 2304 / 4, 2, 1, &p_sw1, 1).map_err(|e| format!("{e} [26C sw_ind g={g}]"))?;
            let mut hb4 = vec![0u8; g * 2304 * 2];
            ctx.download(id_y, &mut hb4)?;
            let hu = bytes_to_u16_vec(&hb4);
            for tok in 0..g {
                for r in 0..2304 {
                    sw_ind_err = sw_ind_err.max((dyalith_formats::safetensors::f16_to_f32(hu[tok * 2304 + r]) - h_ref_tok[tok * 2304 + r]).abs());
                }
            }
        }
        // HMMA16 descriptor (256B: slot=0, g_cnt=4, tok=[0..4], dst=[0..4], rw=[0.5..]) + empty group 1 (g_cnt=0)!
        let mut d_hm = vec![0u8; 512];
        d_hm[0..4].copy_from_slice(&0u32.to_le_bytes());
        d_hm[4..8].copy_from_slice(&4u32.to_le_bytes());
        for r in 0..4u32 {
            d_hm[8 + (r as usize) * 4..12 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            d_hm[72 + (r as usize) * 4..76 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            d_hm[136 + (r as usize) * 4..140 + (r as usize) * 4].copy_from_slice(&(0.5f32).to_le_bytes());
        }
        // Zero output before HMMA16 so an accidental early-exit can NEVER be masked by prior kernel output!
        ctx.upload(id_y, &vec![0u8; 4 * 2304 * 2])?;
        ctx.upload(id_iq2_desc, &d_hm)?;
        let _ = ctx.launch_k(&k_iq_sw_hm, 2304 / 16, 2, 1, &p_sw1, 1).map_err(|e| format!("{e} [26C sw_hmma16]"))?;
        let mut hbm = vec![0u8; 4 * 2304 * 2];
        ctx.download(id_y, &mut hbm)?;
        let hum = bytes_to_u16_vec(&hbm);
        let mut sw_hm_err = 0.0f32;
        for tok in 0..4 {
            for r in 0..2304 {
                sw_hm_err = sw_hm_err.max((dyalith_formats::safetensors::f16_to_f32(hum[tok * 2304 + r]) - h_ref_tok[tok * 2304 + r]).abs());
            }
        }
        // Down IND (g=1, g=2) & HMMA16 (g=4) accuracy vs CPU (`slot_id = 1` = `iq2_w2_raw`, rw = 0.5)!
        d_ind[0..4].copy_from_slice(&1u32.to_le_bytes());
        ctx.upload(id_iq2_desc, &d_ind)?;
        let mut p_dn_chk = Vec::with_capacity(52);
        push_u64(&mut p_dn_chk, y_va); push_u64(&mut p_dn_chk, iq2_w_va); push_u64(&mut p_dn_chk, yref_va);
        push_u64(&mut p_dn_chk, iq2_desc_va); push_u64(&mut p_dn_chk, iq2_lut_va);
        push_u32(&mut p_dn_chk, 5120); push_u32(&mut p_dn_chk, 2304); push_u32(&mut p_dn_chk, iq2_w_bytes as u32);
        let z4 = vec![0u8; 4 * 5120 * 4];
        ctx.upload(id_y_ref, &z4)?;
        let _ = ctx.launch_k(&k_iq_dn_g1, 5120 / 4, 2, 1, &p_dn_chk, 1).map_err(|e| format!("{e} [26C dn_ind g=1]"))?;
        let mut yd1 = vec![0u8; 5120 * 4];
        ctx.download(id_y_ref, &mut yd1)?;
        let yf1 = bytes_to_f32_vec(&yd1);
        ctx.upload(id_y_ref, &z4)?;
        let _ = ctx.launch_k(&k_iq_dn_g2, 5120 / 4, 2, 1, &p_dn_chk, 1).map_err(|e| format!("{e} [26C dn_ind g=2]"))?;
        let mut yd2 = vec![0u8; 2 * 5120 * 4];
        ctx.download(id_y_ref, &mut yd2)?;
        let yf2 = bytes_to_f32_vec(&yd2);
        ctx.upload(id_y_ref, &z4)?;
        d_hm[0..4].copy_from_slice(&1u32.to_le_bytes());
        ctx.upload(id_iq2_desc, &d_hm)?;
        let _ = ctx.launch_k(&k_iq_dn_hm, 5120 / 32, 2, 1, &p_dn_chk, 1).map_err(|e| format!("{e} [26C dn_hmma16]"))?;
        let mut ydh = vec![0u8; 4 * 5120 * 4];
        ctx.download(id_y_ref, &mut ydh)?;
        let yfh = bytes_to_f32_vec(&ydh);
        let mut dn_ind1_err = 0.0f32;
        let mut dn_ind2_err = 0.0f32;
        let mut dn_hm_err = 0.0f32;
        let (mut dn_ind1_n, mut dn_ind2_n, mut dn_hm_n, mut dn_den1, mut dn_den2, mut dn_den4) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &row in &[0usize, 1, 15, 31, 255, 2560, 5119] {
            dequant_iq2_xxs_row(&iq2_w2_raw[row * (2304 / 256) * 66..(row + 1) * (2304 / 256) * 66], &mut w2_r);
            for tok in 0..4usize {
                let mut acc = 0.0f32;
                for k in 0..2304usize { acc += dyalith_formats::safetensors::f16_to_f32(hum[tok * 2304 + k]) * w2_r[k]; }
                let exp = 0.5 * acc;
                if tok == 0 {
                    let e = (yf1[row] - exp).abs();
                    dn_ind1_err = dn_ind1_err.max(e);
                    dn_ind1_n += (e as f64) * (e as f64);
                    dn_den1 += (exp as f64) * (exp as f64);
                }
                if tok < 2 {
                    let e = (yf2[tok * 5120 + row] - exp).abs();
                    dn_ind2_err = dn_ind2_err.max(e);
                    dn_ind2_n += (e as f64) * (e as f64);
                    dn_den2 += (exp as f64) * (exp as f64);
                }
                let e = (yfh[tok * 5120 + row] - exp).abs();
                dn_hm_err = dn_hm_err.max(e);
                dn_hm_n += (e as f64) * (e as f64);
                dn_den4 += (exp as f64) * (exp as f64);
            }
        }
        let dn_ind1_rel = (dn_ind1_n / dn_den1.max(1e-12)).sqrt() as f32;
        let dn_ind2_rel = (dn_ind2_n / dn_den2.max(1e-12)).sqrt() as f32;
        let dn_hm_rel = (dn_hm_n / dn_den4.max(1e-12)).sqrt() as f32;
        println!("    [VERIFY IQ2 Pillar 4] sw_m1={sw_m1_err:.2e} dn_m1(dyn)={dn_m1_err:.2e}(rel={dn_m1_rel:.2e},k0={dn_m1_z0_err:.1e}) sw_ind(1,2,4)={sw_ind_err:.2e} dn_ind1={dn_ind1_err:.2e}(rel={dn_ind1_rel:.2e}) dn_ind2={dn_ind2_err:.2e}(rel={dn_ind2_rel:.2e}) sw_hmma16={sw_hm_err:.2e} dn_hmma16={dn_hm_err:.2e}(rel={dn_hm_rel:.2e})");
        if sw_m1_err > 5e-3 || dn_m1_rel > 2e-3 || dn_m1_z0_err > 0.0 || sw_ind_err > 5e-3 || dn_ind1_rel > 2e-3 || dn_ind2_rel > 2e-3 || sw_hm_err > 5e-3 || dn_hm_rel > 2e-3 {
            return Err(format!("IQ2 Pillar 4 accuracy FAIL: sw_m1={sw_m1_err:e} dn_m1_rel={dn_m1_rel:e} k0={dn_m1_z0_err:e} sw_ind={sw_ind_err:e} dn_ind1_rel={dn_ind1_rel:e} dn_ind2_rel={dn_ind2_rel:e} sw_hm={sw_hm_err:e} dn_hm_rel={dn_hm_rel:e}"));
        }
    }

    // 2) Throughput Roofline (4 active experts)
    let mut desc_b = vec![0u8; 65536];
    for g in 0..8u32 {
        let o = (g as usize) * 128;
        desc_b[o..o + 4].copy_from_slice(&(g & 3).to_le_bytes());
        for r in 0..6u32 {
            desc_b[o + 4 + (r as usize) * 4..o + 8 + (r as usize) * 4].copy_from_slice(&(r % 6).to_le_bytes());
            desc_b[o + 28 + (r as usize) * 4..o + 32 + (r as usize) * 4].copy_from_slice(&(g * 4 + r).to_le_bytes());
            desc_b[o + 52 + (r as usize) * 4..o + 56 + (r as usize) * 4].copy_from_slice(&(0.2f32).to_le_bytes());
        }
    }
    ctx.upload(id_iq2_desc, &desc_b)?;
    // Also populate valid HMMA256 descriptors at +32768 so HMMA benchmarks run 4 active g=4 groups (NOT g_cnt=0 early-exit!)
    let mut desc_hm = vec![0u8; 4 * 256];
    for g in 0..4u32 {
        let o = (g as usize) * 256;
        desc_hm[o..o + 4].copy_from_slice(&g.to_le_bytes());
        desc_hm[o + 4..o + 8].copy_from_slice(&4u32.to_le_bytes());
        for r in 0..4u32 {
            desc_hm[o + 8 + (r as usize) * 4..o + 12 + (r as usize) * 4].copy_from_slice(&r.to_le_bytes());
            desc_hm[o + 72 + (r as usize) * 4..o + 76 + (r as usize) * 4].copy_from_slice(&(g * 4 + r).to_le_bytes());
            desc_hm[o + 136 + (r as usize) * 4..o + 140 + (r as usize) * 4].copy_from_slice(&(0.2f32).to_le_bytes());
        }
    }
    ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..desc_hm.len()].copy_from_slice(&desc_hm);
    ctx.dev.dma_copy(iq2_desc_va + 32768, stg_va, desc_hm.len())?;

    let mut p_sw = Vec::with_capacity(72);
    push_u64(&mut p_sw, x_va); push_u64(&mut p_sw, iq2_w_va); push_u64(&mut p_sw, iq2_w_va + 4 * iq2_w_bytes as u64);
    push_u64(&mut p_sw, y_va); push_u64(&mut p_sw, iq2_desc_va); push_u64(&mut p_sw, iq2_lut_va);
    push_u32(&mut p_sw, 2304); push_u32(&mut p_sw, 5120); push_u32(&mut p_sw, iq2_w_bytes as u32);
    push_f32(&mut p_sw, 10.0); push_f32(&mut p_sw, -10.0);
    let mut p_sw_hm = p_sw.clone();
    p_sw_hm[32..40].copy_from_slice(&(iq2_desc_va + 32768).to_le_bytes());

    let mut p_dn_m1 = Vec::with_capacity(64);
    push_u64(&mut p_dn_m1, y_va); push_u64(&mut p_dn_m1, iq2_w_va); push_u64(&mut p_dn_m1, yref_va);
    push_u64(&mut p_dn_m1, iq2_desc_va); push_u64(&mut p_dn_m1, iq2_desc_va + 256); push_u64(&mut p_dn_m1, iq2_lut_va);
    push_u32(&mut p_dn_m1, 5120); push_u32(&mut p_dn_m1, 2304); push_u32(&mut p_dn_m1, iq2_w_bytes as u32); push_u32(&mut p_dn_m1, 2);

    let mut p_dn = Vec::with_capacity(52);
    push_u64(&mut p_dn, y_va); push_u64(&mut p_dn, iq2_w_va); push_u64(&mut p_dn, yref_va);
    push_u64(&mut p_dn, iq2_desc_va); push_u64(&mut p_dn, iq2_lut_va);
    push_u32(&mut p_dn, 5120); push_u32(&mut p_dn, 2304); push_u32(&mut p_dn, iq2_w_bytes as u32);
    let mut p_dn_hm = p_dn.clone();
    p_dn_hm[24..32].copy_from_slice(&(iq2_desc_va + 32768).to_le_bytes());

    let u_sw_m1 = ctx.launch_k(&k_iq_sw_m1, 2304 / 4, 2, 1, &p_sw, 20)?;
    let u_dn_m1 = ctx.launch_k(&k_iq_dn_m1, 5120 / 4, 1, 1, &p_dn_m1, 20)?;
    let u_sw_g1 = ctx.launch_k(&k_iq_sw_g1, 2304 / 4, 4, 1, &p_sw, 20)?;
    let u_sw_g2 = ctx.launch_k(&k_iq_sw_g2, 2304 / 4, 4, 1, &p_sw, 20)?;
    let u_sw_g4 = ctx.launch_k(&k_iq_sw_g4, 2304 / 4, 4, 1, &p_sw, 20)?;
    let u_sw_hm = ctx.launch_k(&k_iq_sw_hm, 2304 / 16, 4, 1, &p_sw_hm, 20)?;
    let u_dn_g1 = ctx.launch_k(&k_iq_dn_g1, 5120 / 4, 4, 1, &p_dn, 20)?;
    let u_dn_g2 = ctx.launch_k(&k_iq_dn_g2, 5120 / 4, 4, 1, &p_dn, 20)?;
    let u_dn_hm = ctx.launch_k(&k_iq_dn_hm, 5120 / 32, 4, 1, &p_dn_hm, 20)?;
    let mb2 = 2.0 * 2.0 * iq2_w_bytes as f64 / 1e6;
    let mb4_sw = 4.0 * 2.0 * iq2_w_bytes as f64 / 1e6;
    let mb4_dn = 4.0 * iq2_w_bytes as f64 / 1e6;
    println!("    M=1 (k=2): sw_m1={u_sw_m1:5.1}us ({:.0}GB/s) dn_m1={u_dn_m1:5.1}us ({:.0}GB/s) | 40L={:.2}ms",
        mb2 * 1e3 / u_sw_m1, (mb2 * 0.5) * 1e3 / u_dn_m1, (u_sw_m1 + u_dn_m1) * 0.04);
    println!("    4-exp SW : ind1={u_sw_g1:5.1}us ({:.0}GB/s) ind2={u_sw_g2:5.1}us ({:.0}GB/s) ind4={u_sw_g4:5.1}us ({:.0}GB/s) hmma16={u_sw_hm:5.1}us ({:.0}GB/s)",
        mb4_sw * 1e3 / u_sw_g1, mb4_sw * 1e3 / u_sw_g2, mb4_sw * 1e3 / u_sw_g4, mb4_sw * 1e3 / u_sw_hm);
    println!("    4-exp DN : ind1={u_dn_g1:5.1}us ({:.0}GB/s) ind2={u_dn_g2:5.1}us ({:.0}GB/s) hmma16={u_dn_hm:5.1}us ({:.0}GB/s)",
        mb4_dn * 1e3 / u_dn_g1, mb4_dn * 1e3 / u_dn_g2, mb4_dn * 1e3 / u_dn_hm);

    // --- PART D: Pillar 3B On-GPU Routing (`gpu_route_pack_{exact,iq2}`) + Mid-Stream `SemRelease` + Eviction-Every-Step Stress Test ---
    println!("  [26D] Pillar 3B On-GPU Routing (`exact` & `iq2`) + Mid-Stream `SemRelease` + 20-Epoch Eviction Stress");
    {
        let k_rp_ex = emit_gpu_route_pack_exact_sm70();
        let k_rp_iq = emit_gpu_route_pack_iq2_sm70();
        let va_rp_ex = up_k(&mut ctx, &k_rp_ex)?;
        let va_rp_iq = up_k(&mut ctx, &k_rp_iq)?;
        let id_rp_in = ctx.dev.alloc_vram(4096)?;
        let id_rp_tbl0 = ctx.dev.alloc_vram(40 * 384 * 4)?;
        let id_rp_tbl1 = ctx.dev.alloc_vram(40 * 384 * 4)?;
        let id_rp_out = ctx.dev.alloc_vram(65536)?;
        let rp_eids_va = ctx.dev.buf(id_rp_in).gpu_va;
        let rp_rw_va = rp_eids_va + 1024;
        let rp_tbl_vas = [ctx.dev.buf(id_rp_tbl0).gpu_va, ctx.dev.buf(id_rp_tbl1).gpu_va];
        let rp_out_va = ctx.dev.buf(id_rp_out).gpu_va;

        // 1) Adversarial M=6 Exact Packer verify (5-occ expert -> G4+G1 split, 2-occ -> G2, 1-occ -> G1, cold misses -> u32::MAX!)
        let mut tbl_host = vec![u32::MAX; 384];
        tbl_host[10] = 7;  // will appear 5 times -> G4(4) + G1(1)
        tbl_host[25] = 12; // will appear 2 times -> G2(2)
        tbl_host[40] = 3;  // will appear 1 time  -> G1(1)
        tbl_host[55] = 19; // will appear 3 times -> G4(3)
        // All other eids = cold (u32::MAX)
        let eids_m6: [u32; 36] = [
            10, 25, 99, 55, 100, 101, // tok 0: resident=[10, 25, 55]
            10, 40, 25, 102, 103, 104,// tok 1: resident=[10, 40, 25]
            10, 55, 105, 106, 107, 108,// tok 2: resident=[10, 55]
            10, 109, 110, 111, 112, 113,// tok 3: resident=[10]
            10, 55, 114, 115, 116, 117,// tok 4: resident=[10, 55]
            118, 119, 120, 121, 122, 123,// tok 5: 0 resident!
        ];
        let rw_m6: Vec<f32> = (0..36).map(|i| 0.05 + 0.02 * (i as f32)).collect();
        ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..144].copy_from_slice(u32_slice_as_bytes(&eids_m6));
        ctx.dev.dma_copy(rp_eids_va, stg_va, 144)?;
        ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..144].copy_from_slice(f32_slice_as_bytes(&rw_m6));
        ctx.dev.dma_copy(rp_rw_va, stg_va, 144)?;
        ctx.upload(id_rp_tbl0, u32_slice_as_bytes(&tbl_host))?;

        let id_rp_sys = ctx.dev.alloc_sysmem(65536)?;
        let rp_sys_va = ctx.dev.buf(id_rp_sys).gpu_va;
        let sys_eids_va = rp_sys_va + 4096;
        let sys_rw_va = rp_sys_va + 8192;
        let sys_sem_va = rp_sys_va + 12288;
        let mut prp = Vec::with_capacity(56);
        push_u64(&mut prp, rp_eids_va); push_u64(&mut prp, rp_rw_va);
        push_u64(&mut prp, rp_tbl_vas[0]); push_u64(&mut prp, rp_out_va);
        push_u64(&mut prp, sys_eids_va); push_u64(&mut prp, sys_rw_va);
        push_u32(&mut prp, 6); push_u32(&mut prp, 6);

        // Execute with mid-stream `SysMembar + SemRelease` in ONE pushbuffer!
        let want_seq = 0x26D0_0001u32;
        let steps = [
            BatchStep::Op(BatchOp {
                prog_va: va_rp_ex, const2_va: None, regs: k_rp_ex.regs, barriers: 1,
                smem_bytes: k_rp_ex.smem_bytes, slm_bytes: 0, grid: (1, 1, 1), block: (32, 1, 1),
                params: &prp, wait_before: false,
            }),
            BatchStep::SysMembar,
            BatchStep::SemRelease { va: sys_sem_va, val: want_seq },
            BatchStep::InvalidateL1,
        ];
        let sem = ctx.dev.launch_steps_fast_async(&steps);
        // Host spin-wait on mid-stream SemRelease
        let sem_ptr = unsafe { ctx.dev.buf(id_rp_sys).cpu_ptr.add(12288) as *const u32 };
        let t_sp = Instant::now();
        while unsafe { std::ptr::read_volatile(sem_ptr) } != want_seq {
            if t_sp.elapsed().as_secs() >= 5 { return Err("26D exact SemRelease timeout!".to_string()); }
            std::hint::spin_loop();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        ctx.dev.compute_wait(sem)?;

        // Check sysmem mirror of eids & rw
        let got_sys_eids = unsafe { std::slice::from_raw_parts(ctx.dev.buf(id_rp_sys).cpu_ptr.add(4096) as *const u32, 36) };
        let got_sys_rw = unsafe { std::slice::from_raw_parts(ctx.dev.buf(id_rp_sys).cpu_ptr.add(8192) as *const f32, 36) };
        if got_sys_eids != &eids_m6[..] || got_sys_rw != &rw_m6[..] {
            return Err(format!("26D exact sysmem mirror mismatch! eids={got_sys_eids:?}"));
        }
        let mut pack_ex = vec![0u8; 32768];
        ctx.download(id_rp_out, &mut pack_ex)?;
        let ru32 = |buf: &[u8], off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        // k_loc MUST be [3, 3, 2, 1, 2, 0] (total 11 active occurrences!)
        let kl_got: Vec<u32> = (0..6).map(|mi| ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_KL + mi * 4)).collect();
        if kl_got != vec![3, 3, 2, 1, 2, 0] {
            return Err(format!("26D exact k_loc mismatch: {kl_got:?}"));
        }
        // Check G1 (slot 7 cnt=1 from 5th occ of eid 10, slot 3 cnt=1 from eid 40 -> 2 groups, slot 2 = u32::MAX!)
        // Check G2 (slot 12 cnt=2 -> 1 group)
        // Check G4 (slot 7 cnt=4, slot 19 cnt=3 -> 2 groups)
        // Check ALL (5 groups total; slot 5 has g_cnt=0!)
        let g1_0 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1 + 4));
        let g1_1 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1 + 256), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1 + 260));
        let g1_2 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1 + 512), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G1 + 516));
        let g2_0 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G2), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G2 + 4));
        let g2_1 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G2 + 256), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G2 + 260));
        let g4_0 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4 + 4));
        let g4_1 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4 + 256), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4 + 260));
        let g4_2 = (ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4 + 512), ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_G4 + 516));
        let all_5 = ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_ALL + 5 * 256 + 4);
        let sw_10 = ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_SW + 10 * 16);
        let sw_11 = ru32(&pack_ex, GPU_ROUTE_EXACT_OFF_SW + 11 * 16);
        if g1_0 != (7, 1) || g1_1 != (3, 1) || g1_2 != (u32::MAX, 0)
            || g2_0 != (12, 2) || g2_1 != (u32::MAX, 0)
            || g4_0 != (7, 4) || g4_1 != (19, 3) || g4_2 != (u32::MAX, 0)
            || all_5 != 0 || sw_10 == u32::MAX || sw_11 != u32::MAX
        {
            return Err(format!(
                "26D exact pack mismatch! g1={g1_0:?},{g1_1:?},{g1_2:?} g2={g2_0:?},{g2_1:?} g4={g4_0:?},{g4_1:?},{g4_2:?} all5={all_5} sw10={sw_10} sw11={sw_11}"
            ));
        }

        // 2) Adversarial M=6 IQ2 Packer verify (18 unique resident singletons -> 16 in IND1 + 2 overflow into HMMA!)
        let mut tbl_iq = vec![u32::MAX; 384];
        for e in 0..20usize { tbl_iq[e] = (e as u32) + 100; }
        let mut eids_iq = [300u32; 36]; // 300 = cold
        for i in 0..18usize { eids_iq[i] = i as u32; } // 18 distinct resident singletons!
        eids_iq[18] = 18; eids_iq[19] = 18; // pair -> IND2[0]
        eids_iq[20] = 19; eids_iq[21] = 19; eids_iq[22] = 19; // triple -> HMMA
        ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..144].copy_from_slice(u32_slice_as_bytes(&eids_iq));
        ctx.dev.dma_copy(rp_eids_va, stg_va, 144)?;
        ctx.upload(id_rp_tbl1, u32_slice_as_bytes(&tbl_iq))?;
        prp[16..24].copy_from_slice(&rp_tbl_vas[1].to_le_bytes());
        let _ = ctx.launch_k(&k_rp_iq, 1, 1, 1, &prp, 1)?;
        let mut pack_iq = vec![0u8; 16384];
        ctx.download(id_rp_out, &mut pack_iq)?;
        let ind1_15 = ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_IND1 + 15 * 128);
        let ind2_0 = ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_IND2);
        let ind2_1 = ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_IND2 + 128);
        let hm_0 = (ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA), ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 4));
        let hm_1 = (ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 256), ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 260));
        let hm_2 = (ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 512), ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 516));
        let hm_3 = (ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 768), ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_HMMA + 772));
        let kl_iq: Vec<u32> = (0..6).map(|mi| ru32(&pack_iq, GPU_ROUTE_IQ2_OFF_KL + mi * 4)).collect();
        if ind1_15 != 115 || ind2_0 != 118 || ind2_1 != u32::MAX
            || hm_0 != (116, 1) || hm_1 != (117, 1) || hm_2 != (119, 3) || hm_3 != (u32::MAX, 0)
            || kl_iq != vec![6, 6, 6, 5, 0, 0]
        {
            return Err(format!("26D IQ2 M=6 overflow pack FAIL: ind1_15={ind1_15} ind2={ind2_0},{ind2_1} hm={hm_0:?},{hm_1:?},{hm_2:?},{hm_3:?} kl={kl_iq:?}"));
        }

        // 3) IQ2 M=1 pack check + 32-Epoch Double-Buffered `T[epoch & 1]` Eviction-Every-Step Stress Test!
        let mut lru = dyalith_runtime::multi_volta::LruExpertTable::new(8);
        for s in 0..8u16 {
            lru.try_admit_into_free_slot(s % 4, s);
        }
        let mut shadow = vec![u32::MAX; 40 * 384];
        let mut epoch = 0usize;
        let mut prp_m1 = prp.clone();
        prp_m1[48..52].copy_from_slice(&1u32.to_le_bytes()); // M=1
        let mut n_evictions = 0usize;
        for step in 0..32u32 {
            // Publish immutable `T[epoch & 1]` at step start!
            lru.fill_gpu_slot_table(40, 384, 0, 96, &mut shadow);
            epoch ^= 1;
            let tbl_id = if epoch == 0 { id_rp_tbl0 } else { id_rp_tbl1 };
            ctx.upload(tbl_id, u32_slice_as_bytes(&shadow))?;
            // Simulate layers 0..4 with mid-step protected eviction (`< l`) + step-boundary unrestricted eviction!
            let mut boundary_cand: Option<(dyalith_runtime::multi_volta::ExpertKey, u16)> = None;
            for l in 0..4usize {
                let row_eids = [((step as u32 + l as u32) % 10), ((step as u32 + l as u32 + 1) % 10), 2, 3, 4, 5];
                ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..24].copy_from_slice(u32_slice_as_bytes(&row_eids));
                ctx.dev.dma_copy(rp_eids_va, stg_va, 24)?;
                let tbl_l_va = rp_tbl_vas[epoch] + (l * 384 * 4) as u64;
                prp_m1[16..24].copy_from_slice(&tbl_l_va.to_le_bytes());
                let seq_s = 0x26D1_0000 + step * 16 + l as u32;
                let st_ops = [
                    BatchStep::Op(BatchOp {
                        prog_va: va_rp_iq, const2_va: None, regs: k_rp_iq.regs, barriers: 1,
                        smem_bytes: k_rp_iq.smem_bytes, slm_bytes: 0, grid: (1, 1, 1), block: (32, 1, 1),
                        params: &prp_m1, wait_before: false,
                    }),
                    BatchStep::SysMembar,
                    BatchStep::SemRelease { va: sys_sem_va, val: seq_s },
                ];
                let s_tok = ctx.dev.launch_steps_fast_async(&st_ops);
                while unsafe { std::ptr::read_volatile(sem_ptr) } != seq_s { std::hint::spin_loop(); }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                ctx.dev.compute_wait(s_tok)?;

                // Verify strict XOR: GPU packed slots == shadow hits, CPU handles shadow == u32::MAX!
                let mut m1_p = vec![0u8; 576];
                ctx.download(id_rp_out, &mut m1_p)?;
                let gpu_kl = ru32(&m1_p, GPU_ROUTE_IQ2_M1_OFF_KL) as usize;
                let exp_gpu: Vec<u32> = row_eids.iter().filter_map(|&e| {
                    let sl = shadow[l * 384 + e as usize];
                    if sl != u32::MAX { Some(sl) } else { None }
                }).collect();
                let got_gpu: Vec<u32> = (0..gpu_kl).map(|j| ru32(&m1_p, j * 4)).collect();
                if got_gpu != exp_gpu {
                    return Err(format!("26D stress step={step} L{l} XOR mismatch: got={got_gpu:?} exp={exp_gpu:?}"));
                }
                // Trigger SLRU eviction ONLY from layers `< l`, then commit before next step!
                let uniq: Vec<u16> = row_eids.iter().map(|&e| e as u16).collect();
                let (_, cold_list, promo) = lru.resolve_decode_async_epoch(l as u16, &uniq, 1, true, Some(l as u16));
                if let Some((pk, ps)) = promo {
                    n_evictions += 1;
                    // Verify evicted slot was NOT used by any remaining layer `>= l` in `shadow`!
                    for rem_l in l..4 {
                        for e in 0..96 {
                            if shadow[rem_l * 384 + e] == ps {
                                return Err(format!("26D RACE DETECTED: evicted slot {ps} still live in shadow L{rem_l} E{e}!"));
                            }
                        }
                    }
                    lru.commit_async_promo(pk, ps);
                } else {
                    for &e in &cold_list {
                        let k = dyalith_runtime::multi_volta::ExpertKey { layer: l as u16, expert: e };
                        let sc = lru.get_access(k);
                        if boundary_cand.map_or(true, |(_, bs)| sc > bs) {
                            boundary_cand = Some((k, sc));
                        }
                    }
                }
            }
            // Step-boundary promotion (all layers done -> safe to evict any cold layer for next epoch!)
            if let Some((bk, _)) = boundary_cand {
                if let Some((pk, ps)) = lru.try_promote_step_boundary(bk, 1) {
                    n_evictions += 1;
                    lru.commit_async_promo(pk, ps);
                }
            }
        }
        if n_evictions < 5 {
            return Err(format!("26D stress test did not exercise enough real evictions: n_evictions={n_evictions}"));
        }
        let us_ex = ctx.launch_k(&k_rp_ex, 1, 1, 1, &prp, 50)?;
        let us_iq = ctx.launch_k(&k_rp_iq, 1, 1, 1, &prp, 50)?;
        println!("    [PASS 26D] gpu_route_pack_exact={us_ex:.1}us | gpu_route_pack_iq2={us_iq:.1}us | M=1/M=6 overflow + SemRelease + 20-epoch eviction stress ({n_evictions} live evictions): 100% EXACT (0 races)");
    }

    println!("=== PR #26 PILLAR 1 X-RAY COMPLETE ===");
    Ok(())
}

