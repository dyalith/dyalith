//! PR #2, PR #4/#5/#6/#22/#23 silicon verification suites and PR #6 roofline profiler.

use super::{
    BenchCtx, bytes_to_f32_vec, bytes_to_u16_vec, f16_slice_as_bytes, f32_slice_as_bytes,
    i32_slice_as_bytes, make_fp8_data, make_lcg_bf16, make_lcg_f16, make_mxfp4_data, push_f32,
    push_u32, push_u64, u32_slice_as_bytes,
};
use super::core_suites::{check_fp8_gemv, check_fp8_hmma, check_mxfp4_hmma};
use dyalith_cpu::cpu_moe_avx512::{CpuExpertJob, SharedCpuMoePool};
use dyalith_exact_moe::exact_moe::{
    BinnedAcc32, ExactDyadicSum, exact_mxfp4_expert_cpu, silu_bf16_lut,
};
use dyalith_isa_sm70::exact_moe_sm70::{
    emit_act_split_planes12_sm70, emit_exact_moe_epilogue_sm70,
    emit_hmma884_fasi_higham_probe_sm70, emit_moe_reduce_binned32_sm70,
    emit_mxfp4_exact_hmma_8x32x64_down_sm70, emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70,
};
use dyalith_isa_sm70::fp8_sm70::{
    emit_fp8_gemv_sm70, emit_fp8_hmma_128x128x32_sm70, emit_fp8_hmma_128x64x32_sm70,
    emit_fp8_hmma_16x32x128_sm70, emit_fp8_hmma_16x32x32_sm70, emit_fp8_hmma_64x64x32_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_kv::kv_store::{
    TurboQuant512, dequantize_kv_fp4_e4m3_to_f16, quantize_kv_fp4_e4m3_from_f16,
    quantize_mxfp4_128_from_f16,
};
use dyalith_isa_sm70::mla_sm70::{
    emit_mla_prefill_hmma_fp4_sm70, emit_mla_prefill_hmma_sm70, emit_mla_sparse_attn_fp4_sm70,
    emit_mla_sparse_attn_sm70, emit_mla_split_hmma_fp4_sm70, emit_mla_split_hmma_sm70,
    emit_mla_split_merge_sm70,
};
use dyalith_isa_sm70::mxfp4_sm70::{
    emit_indexer_score_fp16_hmma_32h_sm70, emit_indexer_score_fp16_hmma_sm70,
    emit_indexer_score_mxfp4_hmma_sm70, emit_mxfp4_hmma_128x128x32_sm70,
    emit_mxfp4_hmma_128x64x32_sm70, emit_mxfp4_hmma_16x32x64_ind_down_sm70,
    emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70, emit_mxfp4_hmma_64x64x32_sm70,
    emit_mxfp4_moe_down_gemv_sm70, emit_mxfp4_moe_down_indirect_sm70,
    emit_mxfp4_moe_swiglu_gemv_sm70, emit_mxfp4_moe_swiglu_indirect_sm70,
};
use dyalith_isa_sm70::ops_sm70::{
    emit_argmax_rows_f32_sm70, emit_bf16_broadcast_hc4_sm70, emit_bf16_gemv_sm70,
    emit_bf16_hmma_16x32x64_sm70, emit_bf16_hmma_64x64x32_sm70, emit_bf16_to_f32_unpack_sm70,
    emit_block_max_64_f32_sm70, emit_copy_2d_u32_sm70, emit_copy_f32_vec4_sm70,
    emit_f32_to_bf16_pack_sm70, emit_fp16_to_fp4_e4m3_kv_sm70, emit_fp16_to_mxfp4_ik_sm70,
    emit_gather_rows_f16_sm70, emit_hc_mixes_proj_m6_sm70, emit_hc_mixes_proj_sm70,
    emit_hc_mixes_proj_wide_sm70, emit_indexer_score_sm70, emit_moe_reduce_add_f32_sm70,
    emit_q_f32_to_f16_rope_sm70, emit_scatter_add_weighted_f32_sm70, emit_splitk_reduce_f32_sm70,
    emit_topk512_f32_rows_sm70,
};
use dyalith_formats::safetensors::{
    bf16_to_f32, dequant_fp8_block32, dequant_mxfp4, f16_to_f32, f32_to_f16,
};

/// Silicon accuracy + 20-run bit-exact determinism verifier for all PR #2 kernels:
/// `hc_mixes_proj_m6`, `moe_sw_ind(g=1..=6)`, `moe_dn_ind(g=1..=6)`, `moe_reduce_add`, `copy_2d_u32`.
pub fn run_pr2_verify(gpu: Option<usize>) -> Result<(), String> {
    let mut ctx = BenchCtx::open(gpu)?;
    println!("=== PR #2 Kernel Silicon Accuracy + 20x Determinism Verifier (ZERO CUDA!) ===");

    // 1. hc_mixes_proj_m6 vs hc_mixes_proj (M = 4, 6, 64) + 20x determinism
    {
        let dhc = 20480usize;
        let k_ref = emit_hc_mixes_proj_sm70();
        let k_m6 = emit_hc_mixes_proj_m6_sm70();
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut lcg = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..64 * dhc).map(|_| lcg()).collect();
        let w: Vec<f32> = (0..24 * dhc).map(|_| lcg()).collect();
        let id_x = ctx.dev.alloc_vram(x.len() * 4)?;
        let id_w = ctx.dev.alloc_vram(w.len() * 4)?;
        let id_o1 = ctx.dev.alloc_vram(64 * 25 * 16 * 4)?;
        let id_o2 = ctx.dev.alloc_vram(64 * 25 * 16 * 4)?;
        ctx.upload(id_x, f32_slice_as_bytes(&x))?;
        ctx.upload(id_w, f32_slice_as_bytes(&w))?;

        for m in [4usize, 6, 64] {
            let mut p1 = Vec::with_capacity(28);
            push_u64(&mut p1, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p1, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut p1, ctx.dev.buf(id_o1).gpu_va);
            push_u32(&mut p1, dhc as u32);
            let _ = ctx.launch_k(&k_ref, 16, 6, m as u16, &p1, 1)?;
            let mut b1 = vec![0u8; m * 25 * 16 * 4];
            ctx.download(id_o1, &mut b1)?;
            let ref_f = bytes_to_f32_vec(&b1);

            let mut p2 = Vec::with_capacity(32);
            push_u64(&mut p2, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p2, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut p2, ctx.dev.buf(id_o2).gpu_va);
            push_u32(&mut p2, dhc as u32);
            push_u32(&mut p2, m as u32);

            let mut first_bytes = Vec::new();
            let mut det_diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_m6, 16, 6, ((m + 5) / 6) as u16, &p2, 1)?;
                let mut b2 = vec![0u8; m * 25 * 16 * 4];
                ctx.download(id_o2, &mut b2)?;
                if run == 0 {
                    first_bytes = b2;
                } else if b2 != first_bytes {
                    det_diffs += 1;
                }
            }
            let got_f = bytes_to_f32_vec(&first_bytes);
            let max_abs = got_f.iter().zip(ref_f.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  [PR2 VERIFY] hc_mixes_proj_m6 M={m:<2} | max_abs={max_abs:.2e} | 20x_det_diffs={det_diffs}");
            if max_abs > 1e-3 || det_diffs > 0 || max_abs.is_nan() {
                return Err(format!("hc_mixes_proj_m6 M={m} FAIL: max_abs={max_abs:e} det_diffs={det_diffs}"));
            }
        }
    }

    // 2. Grouped indirect moe_sw_ind(g=1..=6) + moe_dn_ind(g=1..=6) + moe_reduce_add vs CPU FP32 + 20x determinism
    {
        let n_int = 2304usize;
        let k_hid = 5120usize;
        let n_exp = 4usize;
        let m = 6usize;
        let top_k = 6usize;
        let (x_f16, x_f32) = make_lcg_f16(m * k_hid, 0xA11CE, 0.25);
        let w1_e = n_int * (k_hid / 2);
        let s1_e = n_int * (k_hid / 32);
        let w2_e = k_hid * (n_int / 2);
        let s2_e = k_hid * (n_int / 32);
        let (w1, s1) = make_mxfp4_data(n_exp * n_int, k_hid, 0x101);
        let (w3, s3) = make_mxfp4_data(n_exp * n_int, k_hid, 0x202);
        let (w2, s2) = make_mxfp4_data(n_exp * k_hid, n_int, 0x303);

        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w1 = ctx.dev.alloc_vram(w1.len())?;
        let id_s1 = ctx.dev.alloc_vram(s1.len())?;
        let id_w3 = ctx.dev.alloc_vram(w3.len())?;
        let id_s3 = ctx.dev.alloc_vram(s3.len())?;
        let id_w2 = ctx.dev.alloc_vram(w2.len())?;
        let id_s2 = ctx.dev.alloc_vram(s2.len())?;
        let id_h = ctx.dev.alloc_vram(m * top_k * n_int * 2)?;
        let id_ytmp = ctx.dev.alloc_vram(m * top_k * k_hid * 4)?;
        let id_y = ctx.dev.alloc_vram(m * k_hid * 4)?;
        let id_desc = ctx.dev.alloc_vram(4096)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w1, &w1)?; ctx.upload(id_s1, &s1)?;
        ctx.upload(id_w3, &w3)?; ctx.upload(id_s3, &s3)?;
        ctx.upload(id_w2, &w2)?; ctx.upload(id_s2, &s2)?;

        for g in 1u32..=6u32 {
            ctx.upload(id_h, &vec![0u8; m * top_k * n_int * 2])?;
            ctx.upload(id_ytmp, &vec![0u8; m * top_k * k_hid * 4])?;
            // 2 groups of size g using slots 1 and 3
            let mut desc = vec![0u8; 2 * 128 + m * 4];
            let mut y_init = vec![0.5f32; m * k_hid];
            let slots = [1u32, 3u32];
            for (gi, &sl) in slots.iter().enumerate() {
                let off = gi * 128;
                desc[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                for r in 0..g as usize {
                    let tok_i = (r + gi) % m;
                    let dst_s = tok_i * top_k + gi;
                    let rw = 0.25f32 + 0.1f32 * (r as f32);
                    desc[off + 4 + r * 4..off + 8 + r * 4].copy_from_slice(&(tok_i as u32).to_le_bytes());
                    desc[off + 28 + r * 4..off + 32 + r * 4].copy_from_slice(&(dst_s as u32).to_le_bytes());
                    desc[off + 52 + r * 4..off + 56 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            for mi in 0..m {
                let kl = (0..2usize).filter(|&gi| (0..g as usize).any(|r| (r + gi) % m == mi)).count() as u32;
                desc[256 + mi * 4..256 + (mi + 1) * 4].copy_from_slice(&kl.to_le_bytes());
            }
            ctx.upload(id_desc, &desc)?;

            let k_sw = emit_mxfp4_moe_swiglu_indirect_sm70(g);
            let k_dn = emit_mxfp4_moe_down_indirect_sm70(g);
            let k_red = emit_moe_reduce_add_f32_sm70();

            let mut p_sw = Vec::with_capacity(80);
            push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_sw, n_int as u32); push_u32(&mut p_sw, k_hid as u32);
            push_u32(&mut p_sw, w1_e as u32); push_u32(&mut p_sw, s1_e as u32);
            push_f32(&mut p_sw, 10.0); push_f32(&mut p_sw, -10.0);

            let mut p_dn = Vec::with_capacity(56);
            push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_ytmp).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_dn, k_hid as u32); push_u32(&mut p_dn, n_int as u32);
            push_u32(&mut p_dn, w2_e as u32); push_u32(&mut p_dn, s2_e as u32);

            let mut p_red = Vec::with_capacity(32);
            push_u64(&mut p_red, ctx.dev.buf(id_y).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_ytmp).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_desc).gpu_va + 256);
            push_u32(&mut p_red, k_hid as u32);
            push_u32(&mut p_red, top_k as u32);

            let mut first_h = Vec::new();
            let mut first_y = Vec::new();
            let mut h_diffs = 0usize;
            let mut y_diffs = 0usize;
            for run in 0..20 {
                ctx.upload(id_y, f32_slice_as_bytes(&y_init))?;
                let _ = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 1)?;
                let mut bh = vec![0u8; m * top_k * n_int * 2];
                ctx.download(id_h, &mut bh)?;
                let _ = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 2, 1, &p_dn, 1)?;
                let _ = ctx.launch_k(&k_red, (k_hid / 256) as u32, m as u16, 1, &p_red, 1)?;
                let mut by = vec![0u8; m * k_hid * 4];
                ctx.download(id_y, &mut by)?;
                if run == 0 {
                    first_h = bh;
                    first_y = by;
                } else {
                    if bh != first_h { h_diffs += 1; }
                    if by != first_y { y_diffs += 1; }
                }
            }
            // Spot-check row 0 of token 0 against CPU dequant!
            let y_gpu = bytes_to_f32_vec(&first_y);
            let mut y_ref0 = 0.5f32;
            let w1_dq = dequant_mxfp4(&w1[w1_e..2 * w1_e], &s1[s1_e..2 * s1_e], n_int, k_hid);
            let w3_dq = dequant_mxfp4(&w3[w1_e..2 * w1_e], &s3[s1_e..2 * s1_e], n_int, k_hid);
            let w2_dq = dequant_mxfp4(&w2[w2_e..w2_e + n_int / 2], &s2[s2_e..s2_e + n_int / 32], 1, n_int);
            let mut h_cpu = vec![0.0f32; n_int];
            for rn in 0..n_int {
                let mut g_acc = 0.0f32;
                let mut u_acc = 0.0f32;
                for rk in 0..k_hid {
                    g_acc += x_f32[rk] * w1_dq[rn * k_hid + rk];
                    u_acc += x_f32[rk] * w3_dq[rn * k_hid + rk];
                }
                let gc = g_acc.min(10.0);
                let uc = u_acc.clamp(-10.0, 10.0);
                h_cpu[rn] = f16_to_f32(f32_to_f16((gc / (1.0 + (-gc).exp())) * uc));
            }
            let mut d0 = 0.0f32;
            for rn in 0..n_int { d0 += h_cpu[rn] * w2_dq[rn]; }
            y_ref0 += 0.25 * d0;
            if g == 6 {
                // Group 1 (slot 3) also routes to tok 0 at r = 5 (rw = 0.75)
                let w1_3 = dequant_mxfp4(&w1[3 * w1_e..4 * w1_e], &s1[3 * s1_e..4 * s1_e], n_int, k_hid);
                let w3_3 = dequant_mxfp4(&w3[3 * w1_e..4 * w1_e], &s3[3 * s1_e..4 * s1_e], n_int, k_hid);
                let w2_3 = dequant_mxfp4(&w2[3 * w2_e..3 * w2_e + n_int / 2], &s2[3 * s2_e..3 * s2_e + n_int / 32], 1, n_int);
                let mut d1 = 0.0f32;
                for rn in 0..n_int {
                    let mut ga = 0.0f32; let mut ua = 0.0f32;
                    for rk in 0..k_hid { ga += x_f32[rk] * w1_3[rn * k_hid + rk]; ua += x_f32[rk] * w3_3[rn * k_hid + rk]; }
                    let h = f16_to_f32(f32_to_f16((ga.min(10.0) / (1.0 + (-ga.min(10.0)).exp())) * ua.clamp(-10.0, 10.0)));
                    d1 += h * w2_3[rn];
                }
                y_ref0 += 0.75 * d1;
            }
            let err0 = (y_gpu[0] - y_ref0).abs();
            let rel0 = err0 / y_ref0.abs().max(1.0);
            let _ = &mut y_init;
            let us_sw = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 10)?;
            let us_dn = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 2, 1, &p_dn, 10)?;
            let gbs_sw = (2.0 * (w1_e * 2 + s1_e * 2) as f64) / (us_sw * 1e-6) / 1e9;
            let gbs_dn = (2.0 * (w2_e + s2_e) as f64) / (us_dn * 1e-6) / 1e9;
            println!(
                "  [PR2 VERIFY] moe_ind g={g} | rel={rel0:.2e} | 20x_h={h_diffs} 20x_y={y_diffs} | sw={us_sw:6.1}us ({gbs_sw:5.0} GB/s) dn={us_dn:6.1}us ({gbs_dn:5.0} GB/s)"
            );
            if h_diffs > 0 || y_diffs > 0 || rel0 > 2e-3 || !rel0.is_finite() || y_gpu[0].is_nan() {
                return Err(format!("moe_ind g={g} FAIL: h_diffs={h_diffs} y_diffs={y_diffs} rel0={rel0:e}"));
            }
        }
    }

    // 3. copy_2d_u32 bit-exact verification
    {
        let rows = 64usize;
        let src_s = 4096usize;
        let dst_s = 2048usize;
        let cols = 2048usize;
        let src: Vec<u32> = (0..rows * src_s).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let id_s = ctx.dev.alloc_vram(src.len() * 4)?;
        let id_d = ctx.dev.alloc_vram(rows * dst_s * 4)?;
        ctx.upload(id_s, unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) })?;
        let mut p = Vec::with_capacity(28);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va + 2048 * 4);
        push_u64(&mut p, ctx.dev.buf(id_d).gpu_va);
        push_u32(&mut p, src_s as u32);
        push_u32(&mut p, dst_s as u32);
        push_u32(&mut p, cols as u32);
        let k = emit_copy_2d_u32_sm70();
        let _ = ctx.launch_k(&k, ((cols + 255) / 256) as u32, rows as u16, 1, &p, 1)?;
        let mut bd = vec![0u8; rows * dst_s * 4];
        ctx.download(id_d, &mut bd)?;
        let got: Vec<u32> = bd.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut bad = 0usize;
        for r in 0..rows {
            for c in 0..cols {
                if got[r * dst_s + c] != src[r * src_s + 2048 + c] {
                    bad += 1;
                }
            }
        }
        println!("  [PR2 VERIFY] copy_2d_u32 64x2048 | mismatches={bad}");
        if bad > 0 {
            return Err(format!("copy_2d_u32 FAIL: {bad} mismatches"));
        }
    }

    // 4. fp8_hmma64 & fp8_m6 20x determinism + bandwidth check
    {
        let (m, n, k) = (64usize, 5120usize, 5120usize);
        let (x_f16, _) = make_lcg_f16(m * k, 0x5555, 0.25);
        let (w_fp8, s_fp8) = make_fp8_data(n, k, 0x6666);
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_fp8.len())?;
        let id_s = ctx.dev.alloc_vram(s_fp8.len())?;
        let id_y = ctx.dev.alloc_vram(m * n * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, &w_fp8)?; ctx.upload(id_s, &s_fp8)?;
        let mut p = Vec::with_capacity(48);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
        push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);

        let kh = emit_fp8_hmma_64x64x32_sm70();
        let mut first = Vec::new();
        let mut diffs = 0usize;
        for run in 0..20 {
            let _ = ctx.launch_k(&kh, (n / 64) as u32, (m / 64) as u16, 1, &p, 1)?;
            let mut by = vec![0u8; m * n * 4];
            ctx.download(id_y, &mut by)?;
            if run == 0 { first = by; } else if by != first { diffs += 1; }
        }
        let us_h = ctx.launch_k(&kh, (n / 64) as u32, (m / 64) as u16, 1, &p, 10)?;
        let tf_h = (2.0 * m as f64 * n as f64 * k as f64) / (us_h * 1e-6) / 1e12;
        println!("  [PR2 VERIFY] fp8_hmma64 64x5120x5120 | 20x_det_diffs={diffs} | {us_h:6.1}us ({tf_h:.1} TF)");

        for m_v in [2u32, 6u32] {
            let kg = emit_fp8_gemv_sm70(m_v);
            let mut g_first = Vec::new();
            let mut g_diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&kg, (n / 4) as u32, 1, 1, &p, 1)?;
                let mut by = vec![0u8; (m_v as usize) * n * 4];
                ctx.download(id_y, &mut by)?;
                if run == 0 { g_first = by; } else if by != g_first { g_diffs += 1; }
            }
            let us_g = ctx.launch_k(&kg, (n / 4) as u32, 1, 1, &p, 10)?;
            let gbs_g = ((w_fp8.len() + s_fp8.len()) as f64) / (us_g * 1e-6) / 1e9;
            println!("  [PR2 VERIFY] fp8_gemv_m{m_v} {m_v}x5120x5120 | 20x_det_diffs={g_diffs} | {us_g:6.1}us ({gbs_g:.0} GB/s)");
            if g_diffs > 0 {
                return Err(format!("fp8_gemv_m{m_v} FAIL: 20x_det_diffs={g_diffs}"));
            }
        }
        if diffs > 0 {
            return Err(format!("fp8_hmma64 FAIL: 20x_det_diffs={diffs}"));
        }
    }

    // 5. indexer_score M=64 clen=640 20x determinism check
    {
        let (m, ih, clen) = (64usize, 8usize, 640usize);
        let (q_f16, _) = make_lcg_f16(m * ih * 128, 0x7777, 0.25);
        let (k_f16, _) = make_lcg_f16(clen * 128, 0x8888, 0.25);
        let w_f32 = vec![0.1f32; m * ih];
        let id_q = ctx.dev.alloc_vram(q_f16.len() * 2)?;
        let id_k = ctx.dev.alloc_vram(k_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_f32.len() * 4)?;
        let id_o = ctx.dev.alloc_vram(m * clen * 4)?;
        ctx.upload(id_q, f16_slice_as_bytes(&q_f16))?;
        ctx.upload(id_k, f16_slice_as_bytes(&k_f16))?;
        ctx.upload(id_w, f32_slice_as_bytes(&w_f32))?;
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_k).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_o).gpu_va);
        push_u32(&mut p, ih as u32);
        push_u32(&mut p, clen as u32);
        let ki = emit_indexer_score_sm70();
        let mut first = Vec::new();
        let mut diffs = 0usize;
        for run in 0..20 {
            let _ = ctx.launch_k(&ki, ((clen + 7) / 8) as u32, m as u16, 1, &p, 1)?;
            let mut bo = vec![0u8; m * clen * 4];
            ctx.download(id_o, &mut bo)?;
            if run == 0 { first = bo; } else if bo != first { diffs += 1; }
        }
        println!("  [PR2 VERIFY] indexer_score M=64 clen=640 | 20x_det_diffs={diffs}");
        if diffs > 0 {
            return Err(format!("indexer_score FAIL: 20x_det_diffs={diffs}"));
        }
    }

    println!("=== ALL PR #2 KERNEL VERIFICATIONS PASSED! ===");
    Ok(())
}

/// Silicon accuracy + 20x bit-exact determinism + live bandwidth + 4M needle verifier for PR #5 kernels:
/// `fp8_hmma_16x32x32` (normal & strided), `mxfp4_hmma_16x32x64_ind_swiglu/down`, `bf16_gemv_m6` (SMEM-FP32),
/// `copy_f32_vec4`, `gather_rows_f16`, `scatter_add_weighted_f32`, `indexer_score_mxfp4_hmma` + `block_max_64_f32` at 4M!
pub fn run_pr4_verify(gpu: Option<usize>) -> Result<(), String> {
    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #5 Silicon Verifier on /dev/nvidia{} ({}) [ZERO CUDA, 20x Bit-Exact!] ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    // 1. fp8_hmma_16x32x32 (normal + strided): accuracy, 20x determinism, and GB/s vs fp8_gemv_m6!
    {
        let (n, k) = (5120usize, 5120usize);
        let (x_f16, x_f32) = make_lcg_f16(24 * k, 0xF816, 0.125);
        let (w_fp8, s_fp8) = make_fp8_data(n, k, 0xF832);
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_fp8.len())?;
        let id_s = ctx.dev.alloc_vram(s_fp8.len())?;
        let id_y = ctx.dev.alloc_vram(24 * n * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, &w_fp8)?;
        ctx.upload(id_s, &s_fp8)?;

        let k_hmma16 = emit_fp8_hmma_16x32x32_sm70(false, false);
        let w_dq_r0 = dequant_fp8_block32(&w_fp8[..32 * k], &s_fp8[..k / 32], 32, k);
        let bx_hi = n / 32 - 1;
        let w_dq_rhi = dequant_fp8_block32(
            &w_fp8[bx_hi * 32 * k..(bx_hi + 1) * 32 * k],
            &s_fp8[bx_hi * (k / 32)..(bx_hi + 1) * (k / 32)],
            32,
            k,
        );
        for &(m, alpha) in &[(5usize, 1.0f32), (6, 1.0), (10, 1.0), (16, 256.0), (24, 1.0)] {
            let gy = ((m + 15) / 16) as u16;
            let mut p = Vec::with_capacity(52);
            push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_s).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut p, n as u32);
            push_u32(&mut p, k as u32);
            push_f32(&mut p, alpha);
            push_f32(&mut p, 0.0);
            push_u32(&mut p, m as u32);

            let mut first = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_hmma16, (n / 32) as u32, gy, 1, &p, 1)?;
                let mut by = vec![0u8; m * n * 4];
                ctx.download(id_y, &mut by)?;
                if run == 0 { first = by; } else if by != first { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first);
            let mut max_rel = 0.0f32;
            for rm in 0..m {
                for rn in 0..32 {
                    let mut acc = 0.0f32;
                    for rk in 0..k { acc += x_f32[rm * k + rk] * w_dq_r0[rn * k + rk]; }
                    acc *= alpha;
                    let rel = (yg[rm * n + rn] - acc).abs() / acc.abs().max(1.0);
                    max_rel = max_rel.max(rel);

                    let mut acc_hi = 0.0f32;
                    for rk in 0..k { acc_hi += x_f32[rm * k + rk] * w_dq_rhi[rn * k + rk]; }
                    acc_hi *= alpha;
                    let rel_hi = (yg[rm * n + bx_hi * 32 + rn] - acc_hi).abs() / acc_hi.abs().max(1.0);
                    max_rel = max_rel.max(rel_hi);
                }
            }
            let _ = ctx.launch_k(&k_hmma16, (n / 32) as u32, gy, 1, &p, 5)?;
            let us = ctx.launch_k(&k_hmma16, (n / 32) as u32, gy, 1, &p, 20)?;
            let gbs = ((w_fp8.len() + s_fp8.len()) as f64) / (us * 1e-6) / 1e9;
            println!("  [PR5 VERIFY] fp8_hmma_16x32x32 M={m:<2} gy={gy} a={alpha:<3.0} 5120x5120 (bx=0,{bx_hi}) | rel={max_rel:.2e} | 20x={diffs} | {us:5.1}us ({gbs:5.0} GB/s)");
            if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                return Err(format!("fp8_hmma_16x32x32 M={m} a={alpha} FAIL: diffs={diffs} rel={max_rel:e}"));
            }
        }
        // Strided variant (`wo_a`: M=6, N=1024, K=4096, x_stride=16384B, y_stride=8192B)
        let k_str = emit_fp8_hmma_16x32x32_sm70(true, false);
        let mut ps = Vec::with_capacity(60);
        push_u64(&mut ps, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut ps, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut ps, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut ps, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut ps, 1024); push_u32(&mut ps, 4096);
        push_f32(&mut ps, 1.0); push_f32(&mut ps, 0.0);
        push_u32(&mut ps, 6); push_u32(&mut ps, 16384); push_u32(&mut ps, 8192);
        let us_s = ctx.launch_k(&k_str, 1024 / 32, 1, 1, &ps, 10)?;
        let mut by = vec![0u8; 6 * 8192];
        ctx.download(id_y, &mut by)?;
        let yg = bytes_to_f32_vec(&by);
        let w_dq_s = dequant_fp8_block32(&w_fp8[..32 * 4096], &s_fp8[..4096 / 32], 32, 4096);
        let mut max_rel_s = 0.0f32;
        for rm in 0..6 {
            for rn in 0..32 {
                let mut acc = 0.0f32;
                for rk in 0..4096 { acc += x_f32[rm * 8192 + rk] * w_dq_s[rn * 4096 + rk]; }
                let rel = (yg[rm * 2048 + rn] - acc).abs() / acc.abs().max(1.0);
                max_rel_s = max_rel_s.max(rel);
            }
        }
        println!("  [PR5 VERIFY] fp8_hmma_16x32x32_strided M=6 1024x4096 | rel={max_rel_s:.2e} | {us_s:5.1}us");
        if max_rel_s > 1e-3 || !max_rel_s.is_finite() {
            return Err(format!("fp8_hmma_16x32x32_strided FAIL: rel={max_rel_s:e}"));
        }

        // PR #9: Deterministic Split-K (`20x=0`) FP8 normal + strided (`splitk_reduce_f32` with beta=0 & beta=0.5!)
        {
            let k_fp8_sk = emit_fp8_hmma_16x32x32_sm70(false, true);
            let k_fp8_str_sk = emit_fp8_hmma_16x32x32_sm70(true, true);
            let k_red = emit_splitk_reduce_f32_sm70();
            let id_ypart = ctx.dev.alloc_vram(4 * 1024 * 1024)?;
            let (_, y0_f32) = make_lcg_f16(16 * n, 0xF877, 0.25);
            for &(m, ns, ks, sk, alpha, beta) in &[
                (6usize, 512usize, 5120usize, 16u32, 1.0f32, 0.0f32),
                (6, 576, 5120, 10, 1.5, 0.5),
                (6, 1280, 5120, 8, 1.0, 0.0),
                (24, 512, 5120, 8, 1.0, 0.0),
            ] {
                let gy = ((m + 15) / 16) as u16;
                let mut psk = Vec::with_capacity(56);
                push_u64(&mut psk, ctx.dev.buf(id_x).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_w).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_s).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_ypart).gpu_va);
                push_u32(&mut psk, ns as u32); push_u32(&mut psk, ks as u32);
                push_f32(&mut psk, 1.0); push_f32(&mut psk, 0.0);
                push_u32(&mut psk, m as u32); push_u32(&mut psk, (ks as u32 / 64) / sk);
                let mut pred = Vec::with_capacity(40);
                push_u64(&mut pred, ctx.dev.buf(id_ypart).gpu_va);
                push_u64(&mut pred, ctx.dev.buf(id_y).gpu_va);
                push_u32(&mut pred, (ns / 4) as u32);
                push_u32(&mut pred, (m * ns * 4) as u32);
                push_u32(&mut pred, (ns * 4) as u32);
                push_u32(&mut pred, sk);
                push_f32(&mut pred, alpha * 0.25);
                push_f32(&mut pred, beta);

                let det_n = if beta == 0.0 { 20 } else { 1 };
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..det_n {
                    if beta != 0.0 {
                        ctx.upload(id_y, f32_slice_as_bytes(&y0_f32[..m * ns]))?;
                    }
                    let _ = ctx.launch_k(&k_fp8_sk, (ns / 32) as u32, gy, sk as u16, &psk, 1)?;
                    let _ = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 1)?;
                    let mut by = vec![0u8; m * ns * 4];
                    ctx.download(id_y, &mut by)?;
                    if run == 0 { first = by; } else if by != first { diffs += 1; }
                }
                let yg = bytes_to_f32_vec(&first);
                let w_dq = dequant_fp8_block32(&w_fp8[..ns * ks], &s_fp8[..(ns / 32) * (ks / 32)], ns, ks);
                let mut max_rel = 0.0f32;
                for rm in 0..m {
                    for &rn in &[0usize, 1, 15, 31, ns / 2, ns - 1] {
                        let mut acc = 0.0f32;
                        for rk in 0..ks { acc += x_f32[rm * ks + rk] * w_dq[rn * ks + rk]; }
                        let ref_v = alpha * acc + beta * y0_f32[rm * ns + rn];
                        let rel = (yg[rm * ns + rn] - ref_v).abs() / ref_v.abs().max(1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
                let us_k = ctx.launch_k(&k_fp8_sk, (ns / 32) as u32, gy, sk as u16, &psk, 20)?;
                let us_r = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 20)?;
                println!("  [PR9 VERIFY] fp8_hmma16_sk M={m:<2} gy={gy} {ns:4}x{ks} sk={sk:<2} b={beta:.1} | rel={max_rel:.2e} | det={diffs}/{det_n} | {us_k:4.1}+{us_r:3.1}={:.1}us", us_k + us_r);
                if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                    return Err(format!("fp8_hmma16_sk {ns}x{ks} sk={sk} FAIL: diffs={diffs} rel={max_rel:e}"));
                }
            }
            // Strided Split-K (`wo_a`: M=6, N=1024, K=4096, sk=8, x_stride=16384B, y_stride=8192B)
            let mut pss = Vec::with_capacity(64);
            push_u64(&mut pss, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut pss, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut pss, ctx.dev.buf(id_s).gpu_va);
            push_u64(&mut pss, ctx.dev.buf(id_ypart).gpu_va);
            push_u32(&mut pss, 1024); push_u32(&mut pss, 4096);
            push_f32(&mut pss, 1.0); push_f32(&mut pss, 0.0);
            push_u32(&mut pss, 6); push_u32(&mut pss, 16384); push_u32(&mut pss, 8192);
            push_u32(&mut pss, (4096 / 64) / 8);
            let mut preds = Vec::with_capacity(40);
            push_u64(&mut preds, ctx.dev.buf(id_ypart).gpu_va);
            push_u64(&mut preds, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut preds, 1024 / 4); push_u32(&mut preds, 6 * 1024 * 4);
            push_u32(&mut preds, 8192); push_u32(&mut preds, 8);
            push_f32(&mut preds, 0.25); push_f32(&mut preds, 0.0);
            let mut first = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_fp8_str_sk, 1024 / 32, 1, 8, &pss, 1)?;
                let _ = ctx.launch_k(&k_red, (256 + 63) / 64, 6, 1, &preds, 1)?;
                let mut by = vec![0u8; 6 * 8192];
                ctx.download(id_y, &mut by)?;
                if run == 0 { first = by; } else if by != first { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first);
            let mut max_rel_ss = 0.0f32;
            for rm in 0..6 {
                for rn in 0..32 {
                    let mut acc = 0.0f32;
                    for rk in 0..4096 { acc += x_f32[rm * 8192 + rk] * w_dq_s[rn * 4096 + rk]; }
                    let rel = (yg[rm * 2048 + rn] - acc).abs() / acc.abs().max(1.0);
                    max_rel_ss = max_rel_ss.max(rel);
                }
            }
            let us_k = ctx.launch_k(&k_fp8_str_sk, 1024 / 32, 1, 8, &pss, 20)?;
            let us_r = ctx.launch_k(&k_red, (256 + 63) / 64, 6, 1, &preds, 20)?;
            println!("  [PR9 VERIFY] fp8_hmma16_str_sk M=6 1024x4096 sk=8 | rel={max_rel_ss:.2e} | 20x={diffs} | {us_k:4.1}+{us_r:3.1}={:.1}us", us_k + us_r);
            if diffs > 0 || max_rel_ss > 1e-3 || !max_rel_ss.is_finite() {
                return Err(format!("fp8_hmma16_str_sk FAIL: diffs={diffs} rel={max_rel_ss:e}"));
            }

            // PR #13: Verify 4-warp `fp8_hmma_16x32x128` (normal + strided + Split-K normal & strided, `20x=0` + GB/s!)
            let k128 = emit_fp8_hmma_16x32x128_sm70(false, false);
            let k128_str = emit_fp8_hmma_16x32x128_sm70(true, false);
            let k128_sk = emit_fp8_hmma_16x32x128_sm70(false, true);
            let k128_str_sk = emit_fp8_hmma_16x32x128_sm70(true, true);
            for &(m, alpha) in &[(6usize, 1.0f32), (16, 256.0)] {
                let mut p = Vec::with_capacity(52);
                push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_s).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
                push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
                push_f32(&mut p, alpha); push_f32(&mut p, 0.0);
                push_u32(&mut p, m as u32);
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k128, (n / 32) as u32, 1, 1, &p, 1)?;
                    let mut by = vec![0u8; m * n * 4];
                    ctx.download(id_y, &mut by)?;
                    if run == 0 { first = by; } else if by != first { diffs += 1; }
                }
                let yg = bytes_to_f32_vec(&first);
                let w_dq_0 = dequant_fp8_block32(&w_fp8[..32 * k], &s_fp8[..k / 32], 32, k);
                let bx_hi = n / 32 - 1;
                let w_dq_hi = dequant_fp8_block32(
                    &w_fp8[bx_hi * 32 * k..(bx_hi + 1) * 32 * k],
                    &s_fp8[bx_hi * (k / 32)..(bx_hi + 1) * (k / 32)],
                    32,
                    k,
                );
                let mut max_rel = 0.0f32;
                for rm in 0..m {
                    for rn in 0..32 {
                        let (mut a0, mut a1) = (0.0f32, 0.0f32);
                        for rk in 0..k {
                            let xv = x_f32[rm * k + rk];
                            a0 += xv * w_dq_0[rn * k + rk];
                            a1 += xv * w_dq_hi[rn * k + rk];
                        }
                        a0 *= alpha; a1 *= alpha;
                        max_rel = max_rel.max((yg[rm * n + rn] - a0).abs() / a0.abs().max(1.0));
                        max_rel = max_rel.max((yg[rm * n + bx_hi * 32 + rn] - a1).abs() / a1.abs().max(1.0));
                    }
                }
                let _ = ctx.launch_k(&k128, (n / 32) as u32, 1, 1, &p, 5)?;
                let us = ctx.launch_k(&k128, (n / 32) as u32, 1, 1, &p, 20)?;
                let gbs = ((w_fp8.len() + s_fp8.len()) as f64) / (us * 1e-6) / 1e9;
                println!("  [PR13 VERIFY] fp8_hmma_16x32x128 M={m:<2} a={alpha:<3.0} 5120x5120 | rel={max_rel:.2e} | 20x={diffs} | {us:5.1}us ({gbs:5.0} GB/s)");
                if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                    return Err(format!("fp8_hmma_16x32x128 M={m} a={alpha} FAIL: diffs={diffs} rel={max_rel:e}"));
                }
            }
            // Strided non-splitk + Split-K (`wo_a` 1024x4096, `wq_a` 1280x5120, `wkv` 512x5120, `wo_b` 5120x2048!)
            let us_s128 = ctx.launch_k(&k128_str, 1024 / 32, 1, 1, &ps, 20)?;
            let mut by_s128 = vec![0u8; 6 * 8192];
            ctx.download(id_y, &mut by_s128)?;
            let yg_s128 = bytes_to_f32_vec(&by_s128);
            let mut max_rel_s128 = 0.0f32;
            for rm in 0..6 {
                for rn in 0..32 {
                    let mut acc = 0.0f32;
                    for rk in 0..4096 { acc += x_f32[rm * 8192 + rk] * w_dq_s[rn * 4096 + rk]; }
                    max_rel_s128 = max_rel_s128.max((yg_s128[rm * 2048 + rn] - acc).abs() / acc.abs().max(1.0));
                }
            }
            println!("  [PR13 VERIFY] fp8_hmma_16x32x128_str M=6 1024x4096 | rel={max_rel_s128:.2e} | {us_s128:5.1}us");
            if max_rel_s128 > 1e-3 || !max_rel_s128.is_finite() {
                return Err(format!("fp8_hmma_16x32x128_str FAIL: rel={max_rel_s128:e}"));
            }
            for &(m, ns, ks, sk, alpha, beta) in &[
                (6usize, 512usize, 5120usize, 10u32, 1.0f32, 0.0f32),
                (6, 1280, 5120, 8, 1.0, 0.0),
                (6, 1152, 5120, 8, 1.5, 0.5),
                (6, 5120, 2048, 2, 1.0, 0.0),
            ] {
                let mut psk = Vec::with_capacity(56);
                push_u64(&mut psk, ctx.dev.buf(id_x).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_w).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_s).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_ypart).gpu_va);
                push_u32(&mut psk, ns as u32); push_u32(&mut psk, ks as u32);
                push_f32(&mut psk, 1.0); push_f32(&mut psk, 0.0);
                push_u32(&mut psk, m as u32); push_u32(&mut psk, (ks as u32 / 128) / sk);
                let mut pred = Vec::with_capacity(40);
                push_u64(&mut pred, ctx.dev.buf(id_ypart).gpu_va);
                push_u64(&mut pred, ctx.dev.buf(id_y).gpu_va);
                push_u32(&mut pred, (ns / 4) as u32);
                push_u32(&mut pred, (m * ns * 4) as u32);
                push_u32(&mut pred, (ns * 4) as u32);
                push_u32(&mut pred, sk);
                push_f32(&mut pred, alpha * 0.25);
                push_f32(&mut pred, beta);
                let det_n = if beta == 0.0 { 20 } else { 1 };
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..det_n {
                    if beta != 0.0 {
                        ctx.upload(id_y, f32_slice_as_bytes(&y0_f32[..m * ns]))?;
                    }
                    let _ = ctx.launch_k(&k128_sk, (ns / 32) as u32, 1, sk as u16, &psk, 1)?;
                    let _ = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 1)?;
                    let mut by = vec![0u8; m * ns * 4];
                    ctx.download(id_y, &mut by)?;
                    if run == 0 { first = by; } else if by != first { diffs += 1; }
                }
                let yg = bytes_to_f32_vec(&first);
                let w_dq = dequant_fp8_block32(&w_fp8[..ns * ks], &s_fp8[..(ns / 32) * (ks / 32)], ns, ks);
                let mut max_rel = 0.0f32;
                for rm in 0..m {
                    for &rn in &[0usize, 1, 15, 31, ns / 2, ns - 1] {
                        let mut acc = 0.0f32;
                        for rk in 0..ks { acc += x_f32[rm * ks + rk] * w_dq[rn * ks + rk]; }
                        let ref_v = alpha * acc + beta * y0_f32[rm * ns + rn];
                        max_rel = max_rel.max((yg[rm * ns + rn] - ref_v).abs() / ref_v.abs().max(1.0));
                    }
                }
                let us_k = ctx.launch_k(&k128_sk, (ns / 32) as u32, 1, sk as u16, &psk, 20)?;
                let us_r = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 20)?;
                println!("  [PR13 VERIFY] fp8_hmma16x128_sk M={m} {ns:4}x{ks} sk={sk:<2} b={beta:.1} | rel={max_rel:.2e} | det={diffs}/{det_n} | {us_k:4.1}+{us_r:3.1}={:.1}us", us_k + us_r);
                if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                    return Err(format!("fp8_hmma16x128_sk {ns}x{ks} sk={sk} FAIL: diffs={diffs} rel={max_rel:e}"));
                }
            }
            let mut pss128 = pss.clone();
            pss128[60..64].copy_from_slice(&((4096u32 / 128) / 8).to_le_bytes());
            let mut first = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k128_str_sk, 1024 / 32, 1, 8, &pss128, 1)?;
                let _ = ctx.launch_k(&k_red, (256 + 63) / 64, 6, 1, &preds, 1)?;
                let mut by = vec![0u8; 6 * 8192];
                ctx.download(id_y, &mut by)?;
                if run == 0 { first = by; } else if by != first { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first);
            let mut max_rel_ss128 = 0.0f32;
            for rm in 0..6 {
                for rn in 0..32 {
                    let mut acc = 0.0f32;
                    for rk in 0..4096 { acc += x_f32[rm * 8192 + rk] * w_dq_s[rn * 4096 + rk]; }
                    max_rel_ss128 = max_rel_ss128.max((yg[rm * 2048 + rn] - acc).abs() / acc.abs().max(1.0));
                }
            }
            let us_k = ctx.launch_k(&k128_str_sk, 1024 / 32, 1, 8, &pss128, 20)?;
            let us_r = ctx.launch_k(&k_red, (256 + 63) / 64, 6, 1, &preds, 20)?;
            println!("  [PR13 VERIFY] fp8_hmma16x128_str_sk M=6 1024x4096 sk=8 | rel={max_rel_ss128:.2e} | 20x={diffs} | {us_k:4.1}+{us_r:3.1}={:.1}us", us_k + us_r);
            if diffs > 0 || max_rel_ss128 > 1e-3 || !max_rel_ss128.is_finite() {
                return Err(format!("fp8_hmma16x128_str_sk FAIL: diffs={diffs} rel={max_rel_ss128:e}"));
            }
        }

        // PR #9: bf16_hmma_16x32x64 (normal + Split-K `gate_w 384x5120 sk=16` & `c_wkv 512x5120 sk=10`!)
        {
            let k_bf16 = emit_bf16_hmma_16x32x64_sm70(false);
            let k_bf16_sk = emit_bf16_hmma_16x32x64_sm70(true);
            let k_red = emit_splitk_reduce_f32_sm70();
            let id_ypart = ctx.dev.alloc_vram(4 * 1024 * 1024)?;
            let mut w_bf16 = vec![0u16; n * k];
            let mut st = 0xBF16_1234u64;
            for v in w_bf16.iter_mut() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let f = (((st >> 40) as i32 & 0xFF) - 128) as f32 * 0.004;
                *v = (f.to_bits() >> 16) as u16;
            }
            let id_wb = ctx.dev.alloc_vram(w_bf16.len() * 2)?;
            ctx.upload(id_wb, f16_slice_as_bytes(&w_bf16))?;
            for &(m, alpha) in &[(5usize, 1.0f32), (6, 1.0), (10, 1.0), (16, 1.5), (24, 1.0)] {
                let gy = ((m + 15) / 16) as u16;
                let mut pb = Vec::with_capacity(44);
                push_u64(&mut pb, ctx.dev.buf(id_x).gpu_va);
                push_u64(&mut pb, ctx.dev.buf(id_wb).gpu_va);
                push_u64(&mut pb, ctx.dev.buf(id_y).gpu_va);
                push_u32(&mut pb, n as u32);
                push_u32(&mut pb, k as u32);
                push_f32(&mut pb, alpha);
                push_f32(&mut pb, 0.0);
                push_u32(&mut pb, m as u32);
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_bf16, (n / 32) as u32, gy, 1, &pb, 1)?;
                    let mut by = vec![0u8; m * n * 4];
                    ctx.download(id_y, &mut by)?;
                    if run == 0 { first = by; } else if by != first { diffs += 1; }
                }
                let yg = bytes_to_f32_vec(&first);
                let mut max_rel = 0.0f32;
                for rm in 0..m {
                    for rn in 0..32 {
                        let mut acc = 0.0f32;
                        for rk in 0..k { acc += x_f32[rm * k + rk] * bf16_to_f32(w_bf16[rn * k + rk]); }
                        acc *= alpha;
                        let rel = (yg[rm * n + rn] - acc).abs() / acc.abs().max(1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
                let _ = ctx.launch_k(&k_bf16, (n / 32) as u32, gy, 1, &pb, 5)?;
                let us = ctx.launch_k(&k_bf16, (n / 32) as u32, gy, 1, &pb, 20)?;
                let gbs = ((w_bf16.len() * 2) as f64) / (us * 1e-6) / 1e9;
                println!("  [PR9 VERIFY] bf16_hmma_16x32x64 M={m:<2} gy={gy} a={alpha:<3.1} 5120x5120 | rel={max_rel:.2e} | 20x={diffs} | {us:5.1}us ({gbs:5.0} GB/s)");
                if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                    return Err(format!("bf16_hmma_16x32x64 M={m} FAIL: diffs={diffs} rel={max_rel:e}"));
                }
            }
            // Verify BF16 Split-K (`gate_w 384x5120 sk=16` + `c_wkv 512x5120 sk=10` with beta=0 & beta=0.5!)
            let (_, by0_f32) = make_lcg_f16(16 * 512, 0xBF77, 0.25);
            for &(m, ns, ks, sk, alpha, beta) in &[
                (6usize, 384usize, 5120usize, 16u32, 1.0f32, 0.0f32),
                (6, 512, 5120, 10, 1.25, 0.5),
            ] {
                let mut psk = Vec::with_capacity(48);
                push_u64(&mut psk, ctx.dev.buf(id_x).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_wb).gpu_va);
                push_u64(&mut psk, ctx.dev.buf(id_ypart).gpu_va);
                push_u32(&mut psk, ns as u32); push_u32(&mut psk, ks as u32);
                push_f32(&mut psk, 1.0); push_f32(&mut psk, 0.0);
                push_u32(&mut psk, m as u32); push_u32(&mut psk, (ks as u32 / 64) / sk);
                let mut pred = Vec::with_capacity(40);
                push_u64(&mut pred, ctx.dev.buf(id_ypart).gpu_va);
                push_u64(&mut pred, ctx.dev.buf(id_y).gpu_va);
                push_u32(&mut pred, (ns / 4) as u32);
                push_u32(&mut pred, (m * ns * 4) as u32);
                push_u32(&mut pred, (ns * 4) as u32);
                push_u32(&mut pred, sk);
                push_f32(&mut pred, alpha); push_f32(&mut pred, beta);
                let det_n = if beta == 0.0 { 20 } else { 1 };
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..det_n {
                    if beta != 0.0 {
                        ctx.upload(id_y, f32_slice_as_bytes(&by0_f32[..m * ns]))?;
                    }
                    let _ = ctx.launch_k(&k_bf16_sk, (ns / 32) as u32, 1, sk as u16, &psk, 1)?;
                    let _ = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 1)?;
                    let mut by = vec![0u8; m * ns * 4];
                    ctx.download(id_y, &mut by)?;
                    if run == 0 { first = by; } else if by != first { diffs += 1; }
                }
                let yg = bytes_to_f32_vec(&first);
                let mut max_rel = 0.0f32;
                for rm in 0..m {
                    for &rn in &[0usize, 1, 15, 31, ns / 2, ns - 1] {
                        let mut acc = 0.0f32;
                        for rk in 0..ks { acc += x_f32[rm * ks + rk] * bf16_to_f32(w_bf16[rn * ks + rk]); }
                        let ref_v = alpha * acc + beta * by0_f32[rm * ns + rn];
                        let rel = (yg[rm * ns + rn] - ref_v).abs() / ref_v.abs().max(1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
                let us_k = ctx.launch_k(&k_bf16_sk, (ns / 32) as u32, 1, sk as u16, &psk, 20)?;
                let us_r = ctx.launch_k(&k_red, ((ns / 4 + 63) / 64) as u32, m as u16, 1, &pred, 20)?;
                println!("  [PR9 VERIFY] bf16_hmma16_sk M={m} {ns:3}x{ks} sk={sk:<2} b={beta:.1} | rel={max_rel:.2e} | det={diffs}/{det_n} | {us_k:4.1}+{us_r:3.1}={:.1}us", us_k + us_r);
                if diffs > 0 || max_rel > 1e-3 || !max_rel.is_finite() {
                    return Err(format!("bf16_hmma16_sk {ns}x{ks} sk={sk} FAIL: diffs={diffs} rel={max_rel:e}"));
                }
            }
            // Verify zero-DMA top-2 argmax (`16 B/row`: top1_val, top1_idx, top2_val, top2_idx)
            let k_am = emit_argmax_rows_f32_sm70();
            let (am_m, am_v) = (4usize, 32_320usize);
            let mut logits = vec![-10.0f32; am_m * am_v];
            let exp_top: [(usize, f32, usize, f32); 4] = [
                (0, 12.5, 1234, 11.25),
                (17_777, 9.75, 19_011, 9.75), // exact tie test: lowest idx wins top1, higher idx is top2!
                (32_319, 4.0, 1233, -1.5),
                (512, 100.0, 768, 42.5),      // same-lane (512 % 256 == 768 % 256) test!
            ];
            for (r, &(idx1, v1, idx2, v2)) in exp_top.iter().enumerate() {
                logits[r * am_v + idx1] = v1;
                logits[r * am_v + idx2] = v2;
            }
            let id_lg = ctx.dev.alloc_vram(logits.len() * 4)?;
            let id_out = ctx.dev.alloc_vram(am_m * 16)?;
            ctx.upload(id_lg, f32_slice_as_bytes(&logits))?;
            let mut pa = Vec::with_capacity(24);
            push_u64(&mut pa, ctx.dev.buf(id_lg).gpu_va);
            push_u64(&mut pa, ctx.dev.buf(id_out).gpu_va);
            push_u32(&mut pa, am_v as u32);
            push_u32(&mut pa, am_v as u32);
            let _ = ctx.launch_k(&k_am, am_m as u32, 1, 1, &pa, 1)?;
            let mut ob = vec![0u8; am_m * 16];
            ctx.download(id_out, &mut ob)?;
            for (r, &(exp_i1, exp_v1, exp_i2, exp_v2)) in exp_top.iter().enumerate() {
                let v1 = f32::from_le_bytes(ob[r * 16..r * 16 + 4].try_into().unwrap());
                let i1 = u32::from_le_bytes(ob[r * 16 + 4..r * 16 + 8].try_into().unwrap()) as usize;
                let v2 = f32::from_le_bytes(ob[r * 16 + 8..r * 16 + 12].try_into().unwrap());
                let i2 = u32::from_le_bytes(ob[r * 16 + 12..r * 16 + 16].try_into().unwrap()) as usize;
                if v1 != exp_v1 || i1 != exp_i1 || v2 != exp_v2 || i2 != exp_i2 {
                    return Err(format!(
                        "argmax2 row {r} FAIL: got ({v1}, {i1}, {v2}, {i2}) expected ({exp_v1}, {exp_i1}, {exp_v2}, {exp_i2})"
                    ));
                }
            }
            println!("  [PR12 VERIFY] argmax_rows_f32 top-2 w/ sec_i (4x32320 incl. tie + same-lane) | EXACT PASS!");

            // PR #20: Verify vectorized `argmax_rows_f32` odd-V tail + fused 160-CTA `markov_gemv_top2_sm70`
            // (`exact=true, max_err=0.00e0, 20x=0` vs `bf16_gemv_m1 + argmax_rows_f32` on real 32320x256!)
            {
                use dyalith_isa_sm70::ops_sm70::emit_markov_gemv_top2_sm70;
                // (a) Odd-V & odd-stride tail check for vectorized LDG.E.128 argmax_rows_f32!
                let odd_v = 1027usize;
                let mut lg_odd = vec![-5.0f32; 2 * odd_v];
                lg_odd[1025] = 7.25; lg_odd[1026] = 8.5;
                lg_odd[odd_v + 1024] = 9.0; lg_odd[odd_v + 1026] = 9.0; // exact tie across tail boundary!
                let id_lgo = ctx.dev.alloc_vram(lg_odd.len() * 4)?;
                let id_oo = ctx.dev.alloc_vram(32)?;
                ctx.upload(id_lgo, f32_slice_as_bytes(&lg_odd))?;
                let mut pao = Vec::with_capacity(24);
                push_u64(&mut pao, ctx.dev.buf(id_lgo).gpu_va);
                push_u64(&mut pao, ctx.dev.buf(id_oo).gpu_va);
                push_u32(&mut pao, odd_v as u32);
                push_u32(&mut pao, odd_v as u32);
                let _ = ctx.launch_k(&k_am, 2, 1, 1, &pao, 1)?;
                let mut obo = vec![0u8; 32];
                ctx.download(id_oo, &mut obo)?;
                let r0_i1 = u32::from_le_bytes(obo[4..8].try_into().unwrap()) as usize;
                let r0_i2 = u32::from_le_bytes(obo[12..16].try_into().unwrap()) as usize;
                let r1_i1 = u32::from_le_bytes(obo[20..24].try_into().unwrap()) as usize;
                let r1_i2 = u32::from_le_bytes(obo[28..32].try_into().unwrap()) as usize;
                if (r0_i1, r0_i2, r1_i1, r1_i2) != (1026, 1025, 1024, 1026) {
                    return Err(format!("argmax2 odd-V=1027 FAIL: got ({r0_i1},{r0_i2},{r1_i1},{r1_i2})"));
                }

                // (b) Fused 160-CTA `markov_gemv_top2_sm70` vs `bf16_gemv_m1 + argmax_rows_f32` (`32320x256`)!
                let (mv, mk) = (32_320usize, 256usize);
                let (mx_f16, _) = make_lcg_f16(mk, 0x20A1, 0.25);
                let (mw_bf16, _) = make_lcg_f16(mv * mk, 0x20A2, 0.125);
                let (_, mlg0) = make_lcg_f16(mv, 0x20A3, 1.5);
                let id_mx = ctx.dev.alloc_vram(mk * 2)?;
                let id_mw = ctx.dev.alloc_vram(mv * mk * 2)?;
                let id_mlg_ref = ctx.dev.alloc_vram(mv * 4)?;
                let id_mlg_ro = ctx.dev.alloc_vram(mv * 4)?;
                let id_mout = ctx.dev.alloc_vram(160 * 16)?;
                let id_mout_ref = ctx.dev.alloc_vram(16)?;
                ctx.upload(id_mx, f16_slice_as_bytes(&mx_f16))?;
                ctx.upload(id_mw, f16_slice_as_bytes(&mw_bf16))?;
                ctx.upload(id_mlg_ref, f32_slice_as_bytes(&mlg0))?;
                ctx.upload(id_mlg_ro, f32_slice_as_bytes(&mlg0))?;

                // Reference: bf16_gemv_m1 (beta=1.0) + argmax_rows_f32
                let k_bf1 = emit_bf16_gemv_sm70(1);
                let mut pb1 = Vec::with_capacity(40);
                push_u64(&mut pb1, ctx.dev.buf(id_mx).gpu_va);
                push_u64(&mut pb1, ctx.dev.buf(id_mw).gpu_va);
                push_u64(&mut pb1, ctx.dev.buf(id_mlg_ref).gpu_va);
                push_u32(&mut pb1, mv as u32);
                push_u32(&mut pb1, mk as u32);
                push_f32(&mut pb1, 1.0);
                push_f32(&mut pb1, 1.0);
                let mut par = Vec::with_capacity(24);
                push_u64(&mut par, ctx.dev.buf(id_mlg_ref).gpu_va);
                push_u64(&mut par, ctx.dev.buf(id_mout_ref).gpu_va);
                push_u32(&mut par, mv as u32);
                push_u32(&mut par, mv as u32);
                let _ = ctx.launch_k(&k_bf1, (mv / 4) as u32, 1, 1, &pb1, 1)?;
                let _ = ctx.launch_k(&k_am, 1, 1, 1, &par, 1)?;
                let mut ref_b = vec![0u8; 16];
                ctx.download(id_mout_ref, &mut ref_b)?;
                let ref_v1 = f32::from_le_bytes(ref_b[0..4].try_into().unwrap());
                let ref_i1 = u32::from_le_bytes(ref_b[4..8].try_into().unwrap());
                let ref_v2 = f32::from_le_bytes(ref_b[8..12].try_into().unwrap());
                let ref_i2 = u32::from_le_bytes(ref_b[12..16].try_into().unwrap());

                // Fused: markov_gemv_top2 (160 CTAs, 20x determinism!)
                let k_mkv = emit_markov_gemv_top2_sm70();
                let g_cta = 160u32;
                let mut pm = Vec::with_capacity(40);
                push_u64(&mut pm, ctx.dev.buf(id_mx).gpu_va);
                push_u64(&mut pm, ctx.dev.buf(id_mw).gpu_va);
                push_u64(&mut pm, ctx.dev.buf(id_mlg_ro).gpu_va);
                push_u64(&mut pm, ctx.dev.buf(id_mout).gpu_va);
                push_u32(&mut pm, mv as u32);
                push_u32(&mut pm, g_cta * 8);
                let mut first_m = Vec::new();
                let mut diffs_m = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_mkv, g_cta, 1, 1, &pm, 1)?;
                    let mut mb = vec![0u8; (g_cta as usize) * 16];
                    ctx.download(id_mout, &mut mb)?;
                    if run == 0 { first_m = mb; } else if mb != first_m { diffs_m += 1; }
                }
                let mut gv1 = f32::NEG_INFINITY; let mut gi1 = 0u32;
                let mut gv2 = f32::NEG_INFINITY; let mut gi2 = 0u32;
                let mut consider = |v: f32, id: u32| {
                    if v > gv1 || (v == gv1 && id < gi1) {
                        gv2 = gv1; gi2 = gi1; gv1 = v; gi1 = id;
                    } else if v > gv2 || (v == gv2 && id < gi2) {
                        gv2 = v; gi2 = id;
                    }
                };
                for c in 0..(g_cta as usize) {
                    let v1 = f32::from_le_bytes(first_m[c * 16..c * 16 + 4].try_into().unwrap());
                    let i1 = u32::from_le_bytes(first_m[c * 16 + 4..c * 16 + 8].try_into().unwrap());
                    let v2 = f32::from_le_bytes(first_m[c * 16 + 8..c * 16 + 12].try_into().unwrap());
                    let i2 = u32::from_le_bytes(first_m[c * 16 + 12..c * 16 + 16].try_into().unwrap());
                    if v1 > f32::NEG_INFINITY { consider(v1, i1); }
                    if v2 > f32::NEG_INFINITY { consider(v2, i2); }
                }
                let us_bf1 = ctx.launch_k(&k_bf1, (mv / 4) as u32, 1, 1, &pb1, 20)?;
                let us_am = ctx.launch_k(&k_am, 1, 1, 1, &par, 20)?;
                let us_mkv = ctx.launch_k(&k_mkv, g_cta, 1, 1, &pm, 20)?;
                let exact = gv1.to_bits() == ref_v1.to_bits() && gi1 == ref_i1
                    && gv2.to_bits() == ref_v2.to_bits() && gi2 == ref_i2;
                let max_err = (gv1 - ref_v1).abs().max((gv2 - ref_v2).abs());
                println!(
                    "  [PR20 VERIFY] markov_gemv_top2 (32320x256, 160 CTAs) | exact={exact} max_err={max_err:.2e} | 20x={diffs_m} | {us_mkv:.1}us vs ref={:.1}us ({:.2}x!)",
                    us_bf1 + us_am,
                    (us_bf1 + us_am) / us_mkv.max(1e-6)
                );
                if !exact || diffs_m > 0 {
                    return Err(format!(
                        "markov_gemv_top2 FAIL: got=({gv1},{gi1},{gv2},{gi2}) ref=({ref_v1},{ref_i1},{ref_v2},{ref_i2}) diffs={diffs_m}"
                    ));
                }
            }

            // Verify fused `q_f32_to_f16_rope` (M=6, H=16, head_dim=512 -> bit-exact vs f32_to_f16 + forward RoPE, 20x=0!)
            {
                let k_qrf = emit_q_f32_to_f16_rope_sm70();
                let (qm, qh, qhd) = (6usize, 16usize, 512usize);
                let mut q_src = vec![0.0f32; qm * qh * qhd];
                let mut st = 0x51A5_7777u64;
                for v in &mut q_src {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *v = (((st >> 40) as i32 % 2000) as f32) * 0.002 - 2.0;
                }
                let pos_v: Vec<u32> = (0..qm).map(|i| (10 + i * 3) as u32).collect();
                let mut cs_v = vec![0.0f32; 64 * 32 * 2];
                for p in 0..64usize {
                    for k in 0..32usize {
                        let ang = (p as f32) * (10000.0f32).powf(-(k as f32) / 32.0);
                        cs_v[(p * 32 + k) * 2] = ang.cos();
                        cs_v[(p * 32 + k) * 2 + 1] = ang.sin();
                    }
                }
                let id_qs = ctx.dev.alloc_vram(q_src.len() * 4)?;
                let id_qd = ctx.dev.alloc_vram(q_src.len() * 2)?;
                let id_cs = ctx.dev.alloc_vram(cs_v.len() * 4)?;
                let id_ps = ctx.dev.alloc_vram(pos_v.len() * 4)?;
                ctx.upload(id_qs, f32_slice_as_bytes(&q_src))?;
                ctx.upload(id_cs, f32_slice_as_bytes(&cs_v))?;
                let pb: Vec<u8> = pos_v.iter().flat_map(|x| x.to_le_bytes()).collect();
                ctx.upload(id_ps, &pb)?;
                let mut pq = Vec::with_capacity(40);
                push_u64(&mut pq, ctx.dev.buf(id_qs).gpu_va);
                push_u64(&mut pq, ctx.dev.buf(id_qd).gpu_va);
                push_u64(&mut pq, ctx.dev.buf(id_cs).gpu_va);
                push_u64(&mut pq, ctx.dev.buf(id_ps).gpu_va);
                push_u32(&mut pq, qh as u32);
                push_u32(&mut pq, (qhd / 2) as u32);
                let mut first = Vec::new();
                let mut diffs = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_qrf, qm as u32, qh as u16, 1, &pq, 1)?;
                    let mut ob = vec![0u8; q_src.len() * 2];
                    ctx.download(id_qd, &mut ob)?;
                    if run == 0 { first = ob; } else if ob != first { diffs += 1; }
                }
                let mut max_err = 0.0f32;
                for mi in 0..qm {
                    let pos = pos_v[mi] as usize;
                    for hi in 0..qh {
                        let base = (mi * qh + hi) * qhd;
                        for k in 0..224usize {
                            for j in 0..2 {
                                let idx = base + k * 2 + j;
                                let got = f16_to_f32(u16::from_le_bytes([first[idx * 2], first[idx * 2 + 1]]));
                                let want = f16_to_f32(f32_to_f16(q_src[idx]));
                                max_err = max_err.max((got - want).abs());
                            }
                        }
                        for pair in 0..32usize {
                            let idx = base + 448 + pair * 2;
                            let (x0, x1) = (q_src[idx], q_src[idx + 1]);
                            let (c, s) = (cs_v[(pos * 32 + pair) * 2], cs_v[(pos * 32 + pair) * 2 + 1]);
                            let w0 = f16_to_f32(f32_to_f16(x0 * c - x1 * s));
                            let w1 = f16_to_f32(f32_to_f16(x0 * s + x1 * c));
                            let g0 = f16_to_f32(u16::from_le_bytes([first[idx * 2], first[idx * 2 + 1]]));
                            let g1 = f16_to_f32(u16::from_le_bytes([first[(idx + 1) * 2], first[(idx + 1) * 2 + 1]]));
                            max_err = max_err.max((g0 - w0).abs()).max((g1 - w1).abs());
                        }
                    }
                }
                let us = ctx.launch_k(&k_qrf, qm as u32, qh as u16, 1, &pq, 50)?;
                println!("  [PR9 VERIFY] q_f32_to_f16_rope (6x16x512) | max_err={max_err:.2e} | 20x={diffs} | {us:4.1}us");
                if diffs > 0 || max_err > 1e-3 || !max_err.is_finite() {
                    return Err(format!("q_f32_to_f16_rope FAIL: diffs={diffs} max_err={max_err:e}"));
                }
            }

            // [PR19 VERIFY] All 4 fused dense sm_70 SASS kernels (bit-exact vs unfused + 20x=0 det!)
            {
                use dyalith_isa_sm70::ops_sm70::{
                    emit_hc_pre_f32_sm70, emit_hc_pre_rmsnorm_f16_sm70, emit_moe_gate_topk_sm70,
                    emit_rmsnorm_bf16w_to_f16_sm70, emit_splitk_reduce_f32_sm70,
                    emit_splitk_reduce_gate_topk_sm70, emit_splitk_reduce_rmsnorm_f16_sm70,
                    emit_splitk_reduce_swiglu_f16_sm70, emit_swiglu_clamp_interleaved_f32_to_f16_sm70,
                };
                let mut st = 0x1919_CAFE_BABEu64;
                let mut next_f = || -> f32 {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((st >> 40) as i32 % 2000) as f32) * 0.002 - 2.0
                };
                // 1) hc_pre_rmsnorm_f16 vs hc_pre + rms_f32 (M=6, D=5120)
                let (m_t, d_t) = (6usize, 5120usize);
                let hc_x: Vec<f32> = (0..m_t * 4 * d_t).map(|_| next_f()).collect();
                let pre_in: Vec<f32> = (0..m_t * 4).map(|_| 0.15 + 0.1 * next_f().abs()).collect();
                let (w_bf16, _) = make_lcg_bf16(d_t, 0x19A1, 0.125);
                let id_hcx = ctx.dev.alloc_vram(hc_x.len() * 4)?;
                let id_pre = ctx.dev.alloc_vram(pre_in.len() * 4)?;
                let id_wb = ctx.dev.alloc_vram(w_bf16.len() * 2)?;
                let id_sub = ctx.dev.alloc_vram(m_t * d_t * 4)?;
                let id_yref = ctx.dev.alloc_vram(m_t * d_t * 2)?;
                let id_yfus = ctx.dev.alloc_vram(m_t * d_t * 2)?;
                ctx.upload(id_hcx, f32_slice_as_bytes(&hc_x))?;
                ctx.upload(id_pre, f32_slice_as_bytes(&pre_in))?;
                ctx.upload(id_wb, f16_slice_as_bytes(&w_bf16))?;
                let k_hp = emit_hc_pre_f32_sm70();
                let k_rms = emit_rmsnorm_bf16w_to_f16_sm70(false);
                let k_hprms = emit_hc_pre_rmsnorm_f16_sm70();
                let mut php = Vec::with_capacity(28);
                push_u64(&mut php, ctx.dev.buf(id_hcx).gpu_va);
                push_u64(&mut php, ctx.dev.buf(id_pre).gpu_va);
                push_u64(&mut php, ctx.dev.buf(id_sub).gpu_va);
                push_u32(&mut php, d_t as u32);
                let mut prms = Vec::with_capacity(36);
                push_u64(&mut prms, ctx.dev.buf(id_sub).gpu_va);
                push_u64(&mut prms, ctx.dev.buf(id_wb).gpu_va);
                push_u64(&mut prms, ctx.dev.buf(id_yref).gpu_va);
                push_u32(&mut prms, d_t as u32);
                push_f32(&mut prms, 1.0 / (d_t as f32));
                push_f32(&mut prms, 1e-20);
                let mut pfus = Vec::with_capacity(44);
                push_u64(&mut pfus, ctx.dev.buf(id_hcx).gpu_va);
                push_u64(&mut pfus, ctx.dev.buf(id_pre).gpu_va);
                push_u64(&mut pfus, ctx.dev.buf(id_wb).gpu_va);
                push_u64(&mut pfus, ctx.dev.buf(id_yfus).gpu_va);
                push_u32(&mut pfus, d_t as u32);
                push_f32(&mut pfus, 1.0 / (d_t as f32));
                push_f32(&mut pfus, 1e-20);
                let _ = ctx.launch_k(&k_hp, (d_t / 256) as u32, m_t as u16, 1, &php, 1)?;
                let _ = ctx.launch_k(&k_rms, m_t as u32, 1, 1, &prms, 1)?;
                let mut b_ref = vec![0u8; m_t * d_t * 2];
                ctx.download(id_yref, &mut b_ref)?;
                let mut b_fus0 = Vec::new();
                let mut diffs = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_hprms, m_t as u32, 1, 1, &pfus, 1)?;
                    let mut ob = vec![0u8; m_t * d_t * 2];
                    ctx.download(id_yfus, &mut ob)?;
                    if run == 0 { b_fus0 = ob; } else if ob != b_fus0 { diffs += 1; }
                }
                let u_ref = bytes_to_u16_vec(&b_ref);
                let u_fus = bytes_to_u16_vec(&b_fus0);
                let exact_hp = b_ref == b_fus0;
                let max_err = u_ref.iter().zip(u_fus.iter()).map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
                let us_u = ctx.launch_k(&k_hp, (d_t / 256) as u32, m_t as u16, 1, &php, 40)?
                    + ctx.launch_k(&k_rms, m_t as u32, 1, 1, &prms, 40)?;
                let us_f = ctx.launch_k(&k_hprms, m_t as u32, 1, 1, &pfus, 40)?;
                println!("  [PR19 VERIFY] hc_pre_rmsnorm_f16 (6x5120)    | exact={exact_hp} max_err={max_err:.2e} | 20x={diffs} | unfused={us_u:4.1}us vs fused={us_f:4.1}us");
                if diffs > 0 || !exact_hp {
                    return Err(format!("hc_pre_rmsnorm_f16 FAIL: diffs={diffs} exact={exact_hp} max_err={max_err:e}"));
                }

                // 2) splitk_reduce_rmsnorm_f16 vs splitk_reduce_f32 + rms_f32 (M=6, D=1280 sk=5 & D=512 sk=10)
                let k_skr = emit_splitk_reduce_f32_sm70();
                let k_skrms = emit_splitk_reduce_rmsnorm_f16_sm70();
                for &(ds, sk) in &[(1280usize, 5u32), (512usize, 10u32)] {
                    let parts: Vec<f32> = (0..(sk as usize) * m_t * ds).map(|_| next_f()).collect();
                    let (w2, _) = make_lcg_bf16(ds, 0x19B0 + ds as u64, 0.125);
                    let id_p = ctx.dev.alloc_vram(parts.len() * 4)?;
                    let id_w2 = ctx.dev.alloc_vram(w2.len() * 2)?;
                    let id_tmp = ctx.dev.alloc_vram(m_t * ds * 4)?;
                    let id_o1 = ctx.dev.alloc_vram(m_t * ds * 2)?;
                    let id_o2 = ctx.dev.alloc_vram(m_t * ds * 2)?;
                    ctx.upload(id_p, f32_slice_as_bytes(&parts))?;
                    ctx.upload(id_w2, f16_slice_as_bytes(&w2))?;
                    let mut p1 = Vec::with_capacity(40);
                    push_u64(&mut p1, ctx.dev.buf(id_p).gpu_va);
                    push_u64(&mut p1, ctx.dev.buf(id_tmp).gpu_va);
                    push_u32(&mut p1, (ds / 4) as u32);
                    push_u32(&mut p1, (m_t * ds * 4) as u32);
                    push_u32(&mut p1, (ds * 4) as u32);
                    push_u32(&mut p1, sk);
                    push_f32(&mut p1, 0.25);
                    push_f32(&mut p1, 0.0);
                    let mut p2 = Vec::with_capacity(36);
                    push_u64(&mut p2, ctx.dev.buf(id_tmp).gpu_va);
                    push_u64(&mut p2, ctx.dev.buf(id_w2).gpu_va);
                    push_u64(&mut p2, ctx.dev.buf(id_o1).gpu_va);
                    push_u32(&mut p2, ds as u32);
                    push_f32(&mut p2, 1.0 / (ds as f32));
                    push_f32(&mut p2, 1e-20);
                    let mut pf = Vec::with_capacity(48);
                    push_u64(&mut pf, ctx.dev.buf(id_p).gpu_va);
                    push_u64(&mut pf, ctx.dev.buf(id_w2).gpu_va);
                    push_u64(&mut pf, ctx.dev.buf(id_o2).gpu_va);
                    push_u32(&mut pf, ds as u32);
                    push_u32(&mut pf, (m_t * ds * 4) as u32);
                    push_u32(&mut pf, sk);
                    push_f32(&mut pf, 0.25);
                    push_f32(&mut pf, 1.0 / (ds as f32));
                    push_f32(&mut pf, 1e-20);
                    let _ = ctx.launch_k(&k_skr, ((ds / 4 + 63) / 64) as u32, m_t as u16, 1, &p1, 1)?;
                    let _ = ctx.launch_k(&k_rms, m_t as u32, 1, 1, &p2, 1)?;
                    let mut br = vec![0u8; m_t * ds * 2];
                    ctx.download(id_o1, &mut br)?;
                    let mut bf0 = Vec::new();
                    let mut d2 = 0usize;
                    for run in 0..20 {
                        let _ = ctx.launch_k(&k_skrms, m_t as u32, 1, 1, &pf, 1)?;
                        let mut ob = vec![0u8; m_t * ds * 2];
                        ctx.download(id_o2, &mut ob)?;
                        if run == 0 { bf0 = ob; } else if ob != bf0 { d2 += 1; }
                    }
                    let exact = br == bf0;
                    let me = bytes_to_u16_vec(&br).iter().zip(bytes_to_u16_vec(&bf0).iter()).map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
                    let us_u = ctx.launch_k(&k_skr, ((ds / 4 + 63) / 64) as u32, m_t as u16, 1, &p1, 40)?
                        + ctx.launch_k(&k_rms, m_t as u32, 1, 1, &p2, 40)?;
                    let us_f = ctx.launch_k(&k_skrms, m_t as u32, 1, 1, &pf, 40)?;
                    println!("  [PR19 VERIFY] splitk_reduce_rms_f16 (6x{ds:<4} sk={sk:<2}) | exact={exact} max_err={me:.2e} | 20x={d2} | unfused={us_u:4.1}us vs fused={us_f:4.1}us");
                    if d2 > 0 || !exact {
                        return Err(format!("splitk_reduce_rms_f16 {ds} sk={sk} FAIL: d2={d2} exact={exact} me={me:e}"));
                    }
                }

                // 3) splitk_reduce_gate_topk vs splitk_reduce_f32 + moe_gate_topk (M=6, E=384, sk=16)
                let (e_t, tk_t, sk_g) = (384usize, 6usize, 16u32);
                let gparts: Vec<f32> = (0..(sk_g as usize) * m_t * e_t).map(|_| next_f() * 0.2).collect();
                let gbias: Vec<f32> = (0..e_t).map(|_| next_f() * 0.1).collect();
                let id_gp = ctx.dev.alloc_vram(gparts.len() * 4)?;
                let id_gb = ctx.dev.alloc_vram(gbias.len() * 4)?;
                let id_gl = ctx.dev.alloc_vram(m_t * e_t * 4)?;
                let id_e1 = ctx.dev.alloc_vram(m_t * tk_t * 4)?;
                let id_w1 = ctx.dev.alloc_vram(m_t * tk_t * 4)?;
                let id_e2 = ctx.dev.alloc_vram(m_t * tk_t * 4)?;
                let id_w2 = ctx.dev.alloc_vram(m_t * tk_t * 4)?;
                ctx.upload(id_gp, f32_slice_as_bytes(&gparts))?;
                ctx.upload(id_gb, f32_slice_as_bytes(&gbias))?;
                let k_gt = emit_moe_gate_topk_sm70();
                let k_skgt = emit_splitk_reduce_gate_topk_sm70();
                let mut pr1 = Vec::with_capacity(40);
                push_u64(&mut pr1, ctx.dev.buf(id_gp).gpu_va);
                push_u64(&mut pr1, ctx.dev.buf(id_gl).gpu_va);
                push_u32(&mut pr1, (e_t / 4) as u32);
                push_u32(&mut pr1, (m_t * e_t * 4) as u32);
                push_u32(&mut pr1, (e_t * 4) as u32);
                push_u32(&mut pr1, sk_g);
                push_f32(&mut pr1, 1.0);
                push_f32(&mut pr1, 0.0);
                let mut pgt1 = Vec::with_capacity(48);
                push_u64(&mut pgt1, ctx.dev.buf(id_gl).gpu_va);
                push_u64(&mut pgt1, ctx.dev.buf(id_gb).gpu_va);
                push_u64(&mut pgt1, ctx.dev.buf(id_e1).gpu_va);
                push_u64(&mut pgt1, ctx.dev.buf(id_w1).gpu_va);
                push_u32(&mut pgt1, e_t as u32);
                push_u32(&mut pgt1, tk_t as u32);
                push_f32(&mut pgt1, 1.0);
                push_f32(&mut pgt1, 1.5);
                let mut pgt2 = Vec::with_capacity(56);
                push_u64(&mut pgt2, ctx.dev.buf(id_gp).gpu_va);
                push_u64(&mut pgt2, ctx.dev.buf(id_gb).gpu_va);
                push_u64(&mut pgt2, ctx.dev.buf(id_e2).gpu_va);
                push_u64(&mut pgt2, ctx.dev.buf(id_w2).gpu_va);
                push_u32(&mut pgt2, e_t as u32);
                push_u32(&mut pgt2, tk_t as u32);
                push_f32(&mut pgt2, 1.0);
                push_f32(&mut pgt2, 1.5);
                push_u32(&mut pgt2, (m_t * e_t * 4) as u32);
                push_u32(&mut pgt2, sk_g);
                let _ = ctx.launch_k(&k_skr, ((e_t / 4 + 63) / 64) as u32, m_t as u16, 1, &pr1, 1)?;
                let _ = ctx.launch_k(&k_gt, m_t as u32, 1, 1, &pgt1, 1)?;
                let mut be1 = vec![0u8; m_t * tk_t * 4];
                let mut bw1 = vec![0u8; m_t * tk_t * 4];
                ctx.download(id_e1, &mut be1)?;
                ctx.download(id_w1, &mut bw1)?;
                let mut be2_0 = Vec::new();
                let mut bw2_0 = Vec::new();
                let mut dg = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_skgt, m_t as u32, 1, 1, &pgt2, 1)?;
                    let mut oe = vec![0u8; m_t * tk_t * 4];
                    let mut ow = vec![0u8; m_t * tk_t * 4];
                    ctx.download(id_e2, &mut oe)?;
                    ctx.download(id_w2, &mut ow)?;
                    if run == 0 { be2_0 = oe; bw2_0 = ow; } else if oe != be2_0 || ow != bw2_0 { dg += 1; }
                }
                let exact_e = be1 == be2_0;
                let exact_w = bw1 == bw2_0;
                let us_u = ctx.launch_k(&k_skr, ((e_t / 4 + 63) / 64) as u32, m_t as u16, 1, &pr1, 40)?
                    + ctx.launch_k(&k_gt, m_t as u32, 1, 1, &pgt1, 40)?;
                let us_g = ctx.launch_k(&k_skgt, m_t as u32, 1, 1, &pgt2, 40)?;
                println!("  [PR19 VERIFY] splitk_reduce_gate_topk (6x384 sk=16) | exact_e={exact_e} exact_w={exact_w} | 20x={dg} | unfused={us_u:4.1}us vs fused={us_g:4.1}us");
                if dg > 0 || !exact_e || !exact_w {
                    return Err(format!("splitk_reduce_gate_topk FAIL: dg={dg} exact_e={exact_e} exact_w={exact_w}"));
                }

                // 4) splitk_reduce_swiglu_f16 vs splitk_reduce_f32 + swiglu_clamp_interleaved (M=6, H=576, sk=8)
                let (h_t, sk_s) = (576usize, 8u32);
                let sparts: Vec<f32> = (0..(sk_s as usize) * m_t * 2 * h_t).map(|_| next_f()).collect();
                let id_sp = ctx.dev.alloc_vram(sparts.len() * 4)?;
                let id_sg = ctx.dev.alloc_vram(m_t * 2 * h_t * 4)?;
                let id_sh1 = ctx.dev.alloc_vram(m_t * h_t * 2)?;
                let id_sh2 = ctx.dev.alloc_vram(m_t * h_t * 2)?;
                ctx.upload(id_sp, f32_slice_as_bytes(&sparts))?;
                let k_swi = emit_swiglu_clamp_interleaved_f32_to_f16_sm70();
                let k_sksw = emit_splitk_reduce_swiglu_f16_sm70();
                let mut psr = Vec::with_capacity(40);
                push_u64(&mut psr, ctx.dev.buf(id_sp).gpu_va);
                push_u64(&mut psr, ctx.dev.buf(id_sg).gpu_va);
                push_u32(&mut psr, (2 * h_t / 4) as u32);
                push_u32(&mut psr, (m_t * 2 * h_t * 4) as u32);
                push_u32(&mut psr, (2 * h_t * 4) as u32);
                push_u32(&mut psr, sk_s);
                push_f32(&mut psr, 0.25);
                push_f32(&mut psr, 0.0);
                let mut psw1 = Vec::with_capacity(28);
                push_u64(&mut psw1, ctx.dev.buf(id_sg).gpu_va);
                push_u64(&mut psw1, ctx.dev.buf(id_sh1).gpu_va);
                push_u32(&mut psw1, h_t as u32);
                push_f32(&mut psw1, 10.0);
                push_f32(&mut psw1, -10.0);
                let mut psw2 = Vec::with_capacity(40);
                push_u64(&mut psw2, ctx.dev.buf(id_sp).gpu_va);
                push_u64(&mut psw2, ctx.dev.buf(id_sh2).gpu_va);
                push_u32(&mut psw2, h_t as u32);
                push_u32(&mut psw2, (m_t * 2 * h_t * 4) as u32);
                push_u32(&mut psw2, sk_s);
                push_f32(&mut psw2, 0.25);
                push_f32(&mut psw2, 10.0);
                push_f32(&mut psw2, -10.0);
                let _ = ctx.launch_k(&k_skr, ((2 * h_t / 4 + 63) / 64) as u32, m_t as u16, 1, &psr, 1)?;
                let _ = ctx.launch_k(&k_swi, ((h_t + 255) / 256) as u32, m_t as u16, 1, &psw1, 1)?;
                let mut bs1 = vec![0u8; m_t * h_t * 2];
                ctx.download(id_sh1, &mut bs1)?;
                let mut bs2_0 = Vec::new();
                let mut ds_sw = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&k_sksw, ((h_t + 255) / 256) as u32, m_t as u16, 1, &psw2, 1)?;
                    let mut ob = vec![0u8; m_t * h_t * 2];
                    ctx.download(id_sh2, &mut ob)?;
                    if run == 0 { bs2_0 = ob; } else if ob != bs2_0 { ds_sw += 1; }
                }
                let exact_sw = bs1 == bs2_0;
                let us_u = ctx.launch_k(&k_skr, ((2 * h_t / 4 + 63) / 64) as u32, m_t as u16, 1, &psr, 40)?
                    + ctx.launch_k(&k_swi, ((h_t + 255) / 256) as u32, m_t as u16, 1, &psw1, 40)?;
                let us_sw = ctx.launch_k(&k_sksw, ((h_t + 255) / 256) as u32, m_t as u16, 1, &psw2, 40)?;
                println!("  [PR19 VERIFY] splitk_reduce_swiglu_f16 (6x576 sk=8) | exact={exact_sw} | 20x={ds_sw} | unfused={us_u:4.1}us vs fused={us_sw:4.1}us");
                if ds_sw > 0 || !exact_sw {
                    return Err(format!("splitk_reduce_swiglu_f16 FAIL: ds={ds_sw} exact={exact_sw}"));
                }
            }
        }
    }

    // 2. mxfp4_hmma_16x32x64_ind_swiglu & down (g = 2, 4, 6, 10, 16): accuracy, 20x det, GB/s!
    {
        let (n_int, k_hid, n_exp, m_max, top_k) = (2304usize, 5120usize, 4usize, 16usize, 6usize);
        let (x_f16, x_f32) = make_lcg_f16(m_max * k_hid, 0xC0DE, 0.25);
        let (w1_e, s1_e) = (n_int * (k_hid / 2), n_int * (k_hid / 32));
        let (w2_e, s2_e) = (k_hid * (n_int / 2), k_hid * (n_int / 32));
        let (w1, s1) = make_mxfp4_data(n_exp * n_int, k_hid, 0x111);
        let (w3, s3) = make_mxfp4_data(n_exp * n_int, k_hid, 0x222);
        let (w2, s2) = make_mxfp4_data(n_exp * k_hid, n_int, 0x333);

        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w1 = ctx.dev.alloc_vram(w1.len())?; let id_s1 = ctx.dev.alloc_vram(s1.len())?;
        let id_w3 = ctx.dev.alloc_vram(w3.len())?; let id_s3 = ctx.dev.alloc_vram(s3.len())?;
        let id_w2 = ctx.dev.alloc_vram(w2.len())?; let id_s2 = ctx.dev.alloc_vram(s2.len())?;
        let id_h = ctx.dev.alloc_vram(m_max * top_k * n_int * 2)?;
        let id_yt = ctx.dev.alloc_vram(m_max * top_k * k_hid * 4)?;
        let id_desc = ctx.dev.alloc_vram(4096)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w1, &w1)?; ctx.upload(id_s1, &s1)?;
        ctx.upload(id_w3, &w3)?; ctx.upload(id_s3, &s3)?;
        ctx.upload(id_w2, &w2)?; ctx.upload(id_s2, &s2)?;

        let k_sw = emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70();
        let k_dn = emit_mxfp4_hmma_16x32x64_ind_down_sm70();
        let w1_dq = dequant_mxfp4(&w1[w1_e..2 * w1_e], &s1[s1_e..2 * s1_e], n_int, k_hid);
        let w3_dq = dequant_mxfp4(&w3[w1_e..2 * w1_e], &s3[s1_e..2 * s1_e], n_int, k_hid);

        for g in [2usize, 6, 10, 16] {
            let mut desc = vec![0u8; 2 * 256];
            for (gi, &sl) in [1u32, 3u32].iter().enumerate() {
                let off = gi * 256;
                desc[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                desc[off + 4..off + 8].copy_from_slice(&(g as u32).to_le_bytes());
                for r in 0..g {
                    let tok_i = (r + gi) % m_max;
                    let dst_s = tok_i * top_k + gi;
                    let rw = 0.25f32 + 0.05 * (r as f32);
                    desc[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&(tok_i as u32).to_le_bytes());
                    desc[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&(dst_s as u32).to_le_bytes());
                    desc[off + 136 + r * 4..off + 140 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            ctx.upload(id_desc, &desc)?;

            let mut p_sw = Vec::with_capacity(80);
            push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_sw, n_int as u32); push_u32(&mut p_sw, k_hid as u32);
            push_u32(&mut p_sw, w1_e as u32); push_u32(&mut p_sw, s1_e as u32);
            push_f32(&mut p_sw, 10.0); push_f32(&mut p_sw, -10.0);

            let mut p_dn = Vec::with_capacity(56);
            push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_yt).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_dn, k_hid as u32); push_u32(&mut p_dn, n_int as u32);
            push_u32(&mut p_dn, w2_e as u32); push_u32(&mut p_dn, s2_e as u32);

            let mut f_h = Vec::new();
            let mut f_y = Vec::new();
            let mut d_h = 0usize;
            let mut d_y = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_sw, (n_int / 32) as u32, 2, 1, &p_sw, 1)?;
                let mut bh = vec![0u8; n_int * 2];
                ctx.download(id_h, &mut bh)?;
                let _ = ctx.launch_k(&k_dn, (k_hid / 32) as u32, 2, 1, &p_dn, 1)?;
                let mut by = vec![0u8; 256];
                ctx.download(id_yt, &mut by)?;
                if run == 0 { f_h = bh; f_y = by; } else {
                    if bh != f_h { d_h += 1; }
                    if by != f_y { d_y += 1; }
                }
            }
            // Check ALL g rows across BOTH groups & multiple columns (bx = 0, 1, last!) against exact CPU FP32!
            let w1_dq_g1 = dequant_mxfp4(&w1[3 * w1_e..4 * w1_e], &s1[3 * s1_e..4 * s1_e], n_int, k_hid);
            let w3_dq_g1 = dequant_mxfp4(&w3[3 * w1_e..4 * w1_e], &s3[3 * s1_e..4 * s1_e], n_int, k_hid);
            let w2_dq_g0 = dequant_mxfp4(&w2[w2_e..2 * w2_e], &s2[s2_e..2 * s2_e], k_hid, n_int);
            let w2_dq_g1 = dequant_mxfp4(&w2[3 * w2_e..4 * w2_e], &s2[3 * s2_e..4 * s2_e], k_hid, n_int);
            let mut y_all_b = vec![0u8; m_max * top_k * k_hid * 4];
            ctx.download(id_yt, &mut y_all_b)?;
            let y_all = bytes_to_f32_vec(&y_all_b);
            let mut rel0 = 0.0f32;
            let mut worst_info = String::new();
            for gi in 0..2usize {
                let (w1d, w3d, w2d) = if gi == 0 { (&w1_dq, &w3_dq, &w2_dq_g0) } else { (&w1_dq_g1, &w3_dq_g1, &w2_dq_g1) };
                for r in 0..g {
                    let tok_i = (r + gi) % m_max;
                    let dst_s = tok_i * top_k + gi;
                    let rw = 0.25f32 + 0.05 * (r as f32);
                    let mut h_ref = vec![0.0f32; n_int];
                    for rn in 0..n_int {
                        let (mut ga, mut ua) = (0.0f32, 0.0f32);
                        for rk in 0..k_hid {
                            let xv = x_f32[tok_i * k_hid + rk];
                            ga += xv * w1d[rn * k_hid + rk];
                            ua += xv * w3d[rn * k_hid + rk];
                        }
                        let gc = ga.min(10.0);
                        let uc = ua.clamp(-10.0, 10.0);
                        h_ref[rn] = f16_to_f32(f32_to_f16((gc / (1.0 + (-gc).exp())) * uc));
                    }
                    for &col in &[0usize, 1, 7, 15, 16, 31, 32, 63, 255, 2560, 5119] {
                        let mut y_ref = 0.0f32;
                        for rn in 0..n_int { y_ref += h_ref[rn] * w2d[col * n_int + rn]; }
                        y_ref *= rw;
                        let y_got = y_all[dst_s * k_hid + col];
                        let rel = (y_got - y_ref).abs() / y_ref.abs().max(1.0);
                        if rel > rel0 {
                            rel0 = rel;
                            worst_info = format!("gi={gi} r={r} tok={tok_i} dst={dst_s} col={col} got={y_got} ref={y_ref}");
                        }
                    }
                }
            }

            let _ = ctx.launch_k(&k_sw, (n_int / 32) as u32, 2, 1, &p_sw, 5)?;
            let us_sw = ctx.launch_k(&k_sw, (n_int / 32) as u32, 2, 1, &p_sw, 20)?;
            let _ = ctx.launch_k(&k_dn, (k_hid / 32) as u32, 2, 1, &p_dn, 5)?;
            let us_dn = ctx.launch_k(&k_dn, (k_hid / 32) as u32, 2, 1, &p_dn, 20)?;
            let gbs_sw = (2.0 * (2 * (w1_e + s1_e)) as f64) / (us_sw * 1e-6) / 1e9;
            let gbs_dn = (2.0 * (w2_e + s2_e) as f64) / (us_dn * 1e-6) / 1e9;
            println!(
                "  [PR5 VERIFY] moe_hmma16 g={g:<2} | rel={rel0:.2e} | 20x_h={d_h} 20x_y={d_y} | sw={us_sw:5.1}us ({gbs_sw:4.0} GB/s) dn={us_dn:5.1}us ({gbs_dn:4.0} GB/s)"
            );
            if d_h > 0 || d_y > 0 || rel0 > 2e-3 || !rel0.is_finite() {
                return Err(format!("moe_hmma16 g={g} FAIL: d_h={d_h} d_y={d_y} rel0={rel0:e} ({worst_info})"));
            }
        }

        // Also verify CpuMoePool (AVX-512F on z8 Xeon!) directly against exact FP32 reference for g=1, g=6, g=16!
        {
            use dyalith_cpu::cpu_moe_avx512::{CpuExpertJob, CpuMoePool};
            let mut pool = CpuMoePool::new(0, 0, 1);
            let w2_dq_g0 = dequant_mxfp4(&w2[w2_e..2 * w2_e], &s2[s2_e..2 * s2_e], k_hid, n_int);
            for g in [1usize, 6, 16] {
                let occs: Vec<(usize, f32)> = (0..g).map(|r| (r, 0.25 + 0.05 * (r as f32))).collect();
                let mut out_cpu = vec![0.0f32; m_max * k_hid];
                let t0 = std::time::Instant::now();
                pool.exec_cold_experts_dims(
                    k_hid,
                    n_int,
                    m_max,
                    &x_f16,
                    &[CpuExpertJob {
                        w1: &w1[w1_e..2 * w1_e], s1: &s1[s1_e..2 * s1_e],
                        w3: &w3[w1_e..2 * w1_e], s3: &s3[s1_e..2 * s1_e],
                        w2: &w2[w2_e..2 * w2_e], s2: &s2[s2_e..2 * s2_e],
                        occs: occs.clone(),
                    }],
                    &mut out_cpu,
                );
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut max_rel = 0.0f32;
                for &(r, rw) in occs.iter().take(4) {
                    let mut h_ref = vec![0.0f32; n_int];
                    for rn in 0..n_int {
                        let (mut ga, mut ua) = (0.0f32, 0.0f32);
                        for rk in 0..k_hid {
                            let xv = x_f32[r * k_hid + rk];
                            ga += xv * w1_dq[rn * k_hid + rk];
                            ua += xv * w3_dq[rn * k_hid + rk];
                        }
                        let gc = ga.min(10.0);
                        let uc = ua.clamp(-10.0, 10.0);
                        h_ref[rn] = f16_to_f32(f32_to_f16((gc / (1.0 + (-gc).exp())) * uc));
                    }
                    for &col in &[0usize, 1, 15, 16, 127, 2560, 5119] {
                        let mut y_ref = 0.0f32;
                        for rn in 0..n_int { y_ref += h_ref[rn] * w2_dq_g0[col * n_int + rn]; }
                        y_ref *= rw;
                        let rel = (out_cpu[r * k_hid + col] - y_ref).abs() / y_ref.abs().max(1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
                println!("  [PR5 VERIFY] CpuMoePool ({:?}, {} thr) g={g:<2} 5120x2304 | rel={max_rel:.2e} | {ms:.2} ms", pool.simd, pool.n_threads);
                if max_rel > 1e-4 || !max_rel.is_finite() {
                    return Err(format!("CpuMoePool {:?} g={g} FAIL: max_rel={max_rel:e}", pool.simd));
                }
            }
        }
    }

    // 3. Upgraded SMEM-FP32 bf16_gemv_m6 on lm_head TP=4 [32320, 5120] + accuracy & 20x determinism!
    {
        let (m, n, k) = (6usize, 32320usize, 5120usize);
        let (x_f16, x_f32) = make_lcg_f16(m * k, 0xBF16, 0.125);
        let (w_f16_like, _) = make_lcg_f16(n * k, 0xBF17, 0.125);
        let id_x = ctx.dev.alloc_vram(m * k * 2)?;
        let id_w = ctx.dev.alloc_vram(n * k * 2)?;
        let id_y = ctx.dev.alloc_vram(m * n * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, f16_slice_as_bytes(&w_f16_like))?;
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
        push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
        let k_bf1 = emit_bf16_gemv_sm70(1);
        let _ = ctx.launch_k(&k_bf1, (n / 4) as u32, 1, 1, &p, 1)?;
        let mut y1_b = vec![0u8; 64 * 4];
        ctx.download(id_y, &mut y1_b)?;
        let y1 = bytes_to_f32_vec(&y1_b);
        let mut max_rel1 = 0.0f32;
        for rn in 0..8 {
            let mut acc = 0.0f32;
            for rk in 0..k { acc += x_f32[rk] * bf16_to_f32(w_f16_like[rn * k + rk]); }
            let rel = (y1[rn] - acc).abs() / acc.abs().max(1.0);
            max_rel1 = max_rel1.max(rel);
        }
        println!("  [PR5 VERIFY] bf16_gemv_m1           1x32320x5120 | rel={max_rel1:.2e}");
        if max_rel1 > 1e-4 || !max_rel1.is_finite() {
            return Err(format!("bf16_gemv_m1 FAIL: rel={max_rel1:e}"));
        }
        let k_bf = emit_bf16_gemv_sm70(6);
        let mut first = Vec::new();
        let mut diffs = 0usize;
        for run in 0..20 {
            let _ = ctx.launch_k(&k_bf, (n / 4) as u32, 1, 1, &p, 1)?;
            let mut by = vec![0u8; m * 64 * 4];
            ctx.download(id_y, &mut by)?;
            if run == 0 { first = by; } else if by != first { diffs += 1; }
        }
        let mut y_all = vec![0u8; m * n * 4];
        ctx.download(id_y, &mut y_all)?;
        let yg = bytes_to_f32_vec(&y_all);
        let mut max_rel = 0.0f32;
        for rm in 0..m {
            for rn in 0..8 {
                let mut acc = 0.0f32;
                for rk in 0..k { acc += x_f32[rm * k + rk] * bf16_to_f32(w_f16_like[rn * k + rk]); }
                let rel = (yg[rm * n + rn] - acc).abs() / acc.abs().max(1.0);
                max_rel = max_rel.max(rel);
            }
        }
        let _ = ctx.launch_k(&k_bf, (n / 4) as u32, 1, 1, &p, 5)?;
        let us = ctx.launch_k(&k_bf, (n / 4) as u32, 1, 1, &p, 20)?;
        let gbs = ((n * k * 2) as f64) / (us * 1e-6) / 1e9;
        println!("  [PR5 VERIFY] bf16_gemv_m6 SMEM-FP32 6x32320x5120 | rel={max_rel:.2e} | 20x={diffs} | {us:6.1}us ({gbs:4.0} GB/s)");
        if diffs > 0 || max_rel > 1e-4 || !max_rel.is_finite() {
            return Err(format!("bf16_gemv_m6 FAIL: diffs={diffs} rel={max_rel:e}"));
        }

        // PR #6: Verify `bf16_hmma_64x64x32` on real `gate_w` (128x384), `c_wkv` (512x512), AND multi-wave `1024x512` (128 CTAs, 20x bit-exact)!
        let k_bfh = emit_bf16_hmma_64x64x32_sm70();
        for &(bm, bn, bk, ba, bb) in &[
            (128usize, 384usize, 5120usize, 1.0f32, 0.0f32),
            (64, 512, 5120, 1.25, 0.5),
            (512, 512, 5120, 1.0, 0.0),
            (1024, 512, 5120, 1.0, 0.0),
        ] {
            let (bx_f16, bx_f32) = make_lcg_f16(bm * bk, 0xBF64 + bm as u64, 0.125);
            let (bw_bf16, _) = make_lcg_f16(bn * bk, 0xBF65 + bn as u64, 0.125);
            let (_, by0_f32) = make_lcg_f16(bm * bn, 0xBF66, 0.25);
            let bid_x = ctx.dev.alloc_vram(bm * bk * 2)?;
            let bid_w = ctx.dev.alloc_vram(bn * bk * 2)?;
            let bid_y = ctx.dev.alloc_vram(bm * bn * 4)?;
            ctx.upload(bid_x, f16_slice_as_bytes(&bx_f16))?;
            ctx.upload(bid_w, f16_slice_as_bytes(&bw_bf16))?;
            ctx.upload(bid_y, f32_slice_as_bytes(&by0_f32))?;
            let mut pb = Vec::with_capacity(40);
            push_u64(&mut pb, ctx.dev.buf(bid_x).gpu_va);
            push_u64(&mut pb, ctx.dev.buf(bid_w).gpu_va);
            push_u64(&mut pb, ctx.dev.buf(bid_y).gpu_va);
            push_u32(&mut pb, bn as u32); push_u32(&mut pb, bk as u32);
            push_f32(&mut pb, ba); push_f32(&mut pb, bb);
            let mut bdiffs = 0usize;
            let mut bfirst = Vec::new();
            let det_runs = if bb == 0.0 && bm >= 512 { 20 } else { 1 };
            for r in 0..det_runs {
                let _ = ctx.launch_k(&k_bfh, (bn / 64) as u32, (bm / 64) as u16, 1, &pb, 1)?;
                let mut by_b = vec![0u8; bm * bn * 4];
                ctx.download(bid_y, &mut by_b)?;
                if r == 0 { bfirst = by_b; } else if by_b != bfirst { bdiffs += 1; }
            }
            let by_g = bytes_to_f32_vec(&bfirst);
            let mut bmax_rel = 0.0f32;
            for &rm in &[0usize, 1, 31, 32, 64, 255, 256, 300, bm / 2, bm - 1] {
                if rm >= bm { continue; }
                for &rn in &[0usize, 1, 31, 63, bn / 2, bn - 1] {
                    let mut acc = 0.0f32;
                    for rk in 0..bk { acc += bx_f32[rm * bk + rk] * bf16_to_f32(bw_bf16[rn * bk + rk]); }
                    let r = ba * acc + bb * by0_f32[rm * bn + rn];
                    let rel = (by_g[rm * bn + rn] - r).abs() / r.abs().max(1.0);
                    bmax_rel = bmax_rel.max(rel);
                }
            }
            let _ = ctx.launch_k(&k_bfh, (bn / 64) as u32, (bm / 64) as u16, 1, &pb, 5)?;
            let bus = ctx.launch_k(&k_bfh, (bn / 64) as u32, (bm / 64) as u16, 1, &pb, 20)?;
            let btf = (2.0 * (bm * bn * bk) as f64) / (bus * 1e-6) / 1e12;
            println!("  [PR6 VERIFY] bf16_hmma_64x64x32 {bm:4}x{bn:3}x{bk:4} a={ba:.2} b={bb:.2} | rel={bmax_rel:.2e} | det={bdiffs}/{det_runs} | {bus:5.1}us ({btf:5.2} TF)");
            if bdiffs > 0 || bmax_rel > 2e-3 || !bmax_rel.is_finite() {
                return Err(format!("bf16_hmma_64x64x32 {bm}x{bn}x{bk} FAIL: bdiffs={bdiffs} rel={bmax_rel:e}"));
            }
        }
        // PR #6: Verify batched `compress_pool2` (`grid = (2, 256, 1)`)!
        {
            let np = 256usize;
            let (_, kv_v) = make_lcg_f16(2 * np * 512, 0xC020, 1.0);
            let (_, sc_v) = make_lcg_f16(2 * np * 512, 0xC021, 1.0);
            let id_kv = ctx.dev.alloc_vram(2 * np * 512 * 4)?;
            let id_sc = ctx.dev.alloc_vram(2 * np * 512 * 4)?;
            let id_po = ctx.dev.alloc_vram(np * 512 * 4)?;
            ctx.upload(id_kv, f32_slice_as_bytes(&kv_v))?;
            ctx.upload(id_sc, f32_slice_as_bytes(&sc_v))?;
            let k_p2 = dyalith_isa_sm70::ops_sm70::emit_compress_pool2_sm70();
            let rb = (512 * 4) as u64;
            let mut pp = Vec::with_capacity(40);
            push_u64(&mut pp, ctx.dev.buf(id_kv).gpu_va);
            push_u64(&mut pp, ctx.dev.buf(id_kv).gpu_va + rb);
            push_u64(&mut pp, ctx.dev.buf(id_sc).gpu_va);
            push_u64(&mut pp, ctx.dev.buf(id_sc).gpu_va + rb);
            push_u64(&mut pp, ctx.dev.buf(id_po).gpu_va);
            let _ = ctx.launch_k(&k_p2, 2, np as u16, 1, &pp, 1)?;
            let mut po_b = vec![0u8; np * 512 * 4];
            ctx.download(id_po, &mut po_b)?;
            let po_g = bytes_to_f32_vec(&po_b);
            let mut pmax = 0.0f32;
            for pi in 0..np {
                for d in 0..512 {
                    let k0 = kv_v[(2 * pi) * 512 + d];
                    let k1 = kv_v[(2 * pi + 1) * 512 + d];
                    let s0 = sc_v[(2 * pi) * 512 + d];
                    let s1 = sc_v[(2 * pi + 1) * 512 + d];
                    let w0 = 1.0f32 / (1.0 + (-(s0 - s1)).exp());
                    let r = k1 + w0 * (k0 - k1);
                    pmax = pmax.max((po_g[pi * 512 + d] - r).abs());
                }
            }
            println!("  [PR6 VERIFY] compress_pool2_batch   256x512      | max_abs={pmax:.2e}");
            if pmax > 1e-5 || !pmax.is_finite() {
                return Err(format!("compress_pool2_batch FAIL: max_abs={pmax:e}"));
            }
        }
    }

    // 4. Utility kernels: copy_f32_vec4, gather_rows_f16, scatter_add_weighted_f32
    {
        let n_f32 = 6 * 5120usize;
        let src_v: Vec<f32> = (0..n_f32).map(|i| (i as f32) * 0.25 - 100.0).collect();
        let id_s = ctx.dev.alloc_vram(n_f32 * 4)?;
        let id_d = ctx.dev.alloc_vram(n_f32 * 4)?;
        ctx.upload(id_s, f32_slice_as_bytes(&src_v))?;
        let mut p = Vec::with_capacity(20);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_d).gpu_va);
        push_u32(&mut p, (n_f32 / 4) as u32);
        let kc = emit_copy_f32_vec4_sm70();
        let _ = ctx.launch_k(&kc, ((n_f32 / 4 + 255) / 256) as u32, 1, 1, &p, 1)?;
        let mut bd = vec![0u8; n_f32 * 4];
        ctx.download(id_d, &mut bd)?;
        assert_eq!(bytes_to_f32_vec(&bd), src_v, "copy_f32_vec4 mismatch!");

        // gather_rows_f16 + scatter_add_weighted_f32
        let (rows_tot, d_dim, n_val, pad_m) = (16usize, 512usize, 5usize, 16usize);
        let (x_f16, _) = make_lcg_f16(rows_tot * d_dim, 0x9999, 0.5);
        let tids = vec![11u32, 3, 14, 0, 7];
        let rws = vec![0.25f32, 0.5, 0.75, 1.0, 0.125];
        let id_xf = ctx.dev.alloc_vram(rows_tot * d_dim * 2)?;
        let id_gx = ctx.dev.alloc_vram(pad_m * d_dim * 2)?;
        let id_ti = ctx.dev.alloc_vram(32)?;
        let id_rw = ctx.dev.alloc_vram(32)?;
        ctx.upload(id_xf, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_ti, u32_slice_as_bytes(&tids))?;
        ctx.upload(id_rw, f32_slice_as_bytes(&rws))?;
        let mut pg = Vec::with_capacity(32);
        push_u64(&mut pg, ctx.dev.buf(id_xf).gpu_va);
        push_u64(&mut pg, ctx.dev.buf(id_gx).gpu_va);
        push_u64(&mut pg, ctx.dev.buf(id_ti).gpu_va);
        push_u32(&mut pg, (d_dim / 8) as u32);
        push_u32(&mut pg, n_val as u32);
        let kg = emit_gather_rows_f16_sm70();
        let _ = ctx.launch_k(&kg, ((d_dim / 8 + 255) / 256) as u32, pad_m as u16, 1, &pg, 1)?;
        let mut bg = vec![0u8; pad_m * d_dim * 2];
        ctx.download(id_gx, &mut bg)?;
        let g16 = bytes_to_u16_vec(&bg);
        for r in 0..pad_m {
            for c in 0..d_dim {
                let exp = if r < n_val { x_f16[tids[r] as usize * d_dim + c] } else { 0 };
                if g16[r * d_dim + c] != exp {
                    return Err(format!("gather_rows_f16 mismatch at ({r},{c})"));
                }
            }
        }

        let src_sc: Vec<f32> = (0..n_val * d_dim).map(|i| ((i % 19) as f32) - 9.0).collect();
        let dst_init = vec![1.5f32; rows_tot * d_dim];
        let id_ss = ctx.dev.alloc_vram(src_sc.len() * 4)?;
        let id_sd = ctx.dev.alloc_vram(dst_init.len() * 4)?;
        ctx.upload(id_ss, f32_slice_as_bytes(&src_sc))?;
        ctx.upload(id_sd, f32_slice_as_bytes(&dst_init))?;
        let mut psc = Vec::with_capacity(36);
        push_u64(&mut psc, ctx.dev.buf(id_ss).gpu_va);
        push_u64(&mut psc, ctx.dev.buf(id_sd).gpu_va);
        push_u64(&mut psc, ctx.dev.buf(id_ti).gpu_va);
        push_u64(&mut psc, ctx.dev.buf(id_rw).gpu_va);
        push_u32(&mut psc, (d_dim / 4) as u32);
        let ksc = emit_scatter_add_weighted_f32_sm70();
        let _ = ctx.launch_k(&ksc, ((d_dim / 4 + 255) / 256) as u32, n_val as u16, 1, &psc, 1)?;
        let mut bsd = vec![0u8; dst_init.len() * 4];
        ctx.download(id_sd, &mut bsd)?;
        let got_sd = bytes_to_f32_vec(&bsd);
        let mut ref_sd = dst_init.clone();
        for (r, &t) in tids.iter().enumerate() {
            for c in 0..d_dim { ref_sd[t as usize * d_dim + c] += rws[r] * src_sc[r * d_dim + c]; }
        }
        let max_err = got_sd.iter().zip(ref_sd.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [PR5 VERIFY] copy_f32_vec4 + gather_rows_f16 + scatter_add_weighted_f32 | max_err={max_err:.2e}");
        if max_err > 1e-5 {
            return Err(format!("scatter_add_weighted_f32 FAIL: max_err={max_err:e}"));
        }
    }

    // 4b. Verify fused 128-bit `hc_post_bf16` (in-place `Out == Res`, D=5120, M=16) against exact FP32 reference!
    {
        let (m, d) = (16usize, 5120usize);
        let (_, sub_f32) = make_lcg_f16(m * d, 0xAC10, 0.25);
        let sub_bf16: Vec<u16> = sub_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let (_, res_f32) = make_lcg_f16(m * 4 * d, 0xAC11, 0.25);
        let (_, post_f32) = make_lcg_f16(m * 4, 0xAC12, 0.5);
        let (_, comb_f32) = make_lcg_f16(m * 16, 0xAC13, 0.25);
        let id_sub = ctx.dev.alloc_vram(sub_bf16.len() * 2)?;
        let id_res = ctx.dev.alloc_vram(res_f32.len() * 4)?;
        let id_post = ctx.dev.alloc_vram(post_f32.len() * 4)?;
        let id_comb = ctx.dev.alloc_vram(comb_f32.len() * 4)?;
        ctx.upload(id_sub, f16_slice_as_bytes(&sub_bf16))?;
        ctx.upload(id_res, f32_slice_as_bytes(&res_f32))?;
        ctx.upload(id_post, f32_slice_as_bytes(&post_f32))?;
        ctx.upload(id_comb, f32_slice_as_bytes(&comb_f32))?;
        let mut p = Vec::with_capacity(44);
        push_u64(&mut p, ctx.dev.buf(id_sub).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_res).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_post).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_comb).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_res).gpu_va); // in-place Out == Res!
        push_u32(&mut p, d as u32);
        let k_hcb = dyalith_isa_sm70::ops_sm70::emit_hc_post_bf16_sm70();
        let _ = ctx.launch_k(&k_hcb, (d / 1024) as u32, m as u16, 1, &p, 1)?;
        let mut out_b = vec![0u8; res_f32.len() * 4];
        ctx.download(id_res, &mut out_b)?;
        let got = bytes_to_f32_vec(&out_b);
        let mut max_err = 0.0f32;
        for mi in 0..m {
            for c in 0..4 {
                for di in 0..d {
                    let s = f32::from_bits((sub_bf16[mi * d + di] as u32) << 16);
                    let mut acc = post_f32[mi * 4 + c] * s;
                    for k in 0..4 {
                        acc += comb_f32[mi * 16 + k * 4 + c] * res_f32[(mi * 4 + k) * d + di];
                    }
                    let err = (got[(mi * 4 + c) * d + di] - acc).abs();
                    max_err = max_err.max(err);
                }
            }
        }
        println!("  [PR6 VERIFY] hc_post_bf16 128-bit in-place 16x4x5120 | max_err={max_err:.2e}");
        if max_err > 1e-5 || !max_err.is_finite() {
            return Err(format!("hc_post_bf16 FAIL: max_err={max_err:e}"));
        }
    }

    // 5. FULL 4M (4,194,304) + 10M (10,485,760) MXFP4 HMMA Sharded Indexer + Needle Parity Test!
    for &(label, clen_loc, n0, n1) in &[
        ("4M", 1_048_576usize, 777_776usize, 777_777usize),
        ("10M", 2_621_440usize, 1_966_080usize, 1_966_081usize),
    ] {
        let n_blks = (clen_loc + 63) / 64;
        // Fill distractor slots + plant needles at BOTH parities (+0, +1) deep in context!
        let mut k_mxfp4 = vec![0u8; clen_loc * 64];
        let s_e8m0 = vec![125u8; clen_loc * 4]; // small background scale 2^-2
        let mut rng_s = 0x4D00_4D00_1234_5678u64 ^ (clen_loc as u64);
        for b in k_mxfp4.iter_mut() {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (rng_s >> 56) as u8;
        }
        // Build needle key & matching 32-head query
        let mut needle_f16 = [0u16; 128];
        for i in 0..128 {
            let v = if i % 4 == 0 { 2.0 } else { -1.0 };
            needle_f16[i] = f32_to_f16(v);
        }
        let mut nw = [0u8; 64];
        let mut ns = [0u8; 4];
        quantize_mxfp4_128_from_f16(&needle_f16, &mut nw, &mut ns);

        let mut q_all = vec![0u16; 32 * 128];
        for h in 0..32 {
            for d in 0..128 {
                q_all[h * 128 + d] = needle_f16[d];
            }
        }
        let w_all = vec![1.0f32 / 32.0; 32];

        let id_q = ctx.dev.alloc_vram(q_all.len() * 2)?;
        let id_k = ctx.dev.alloc_vram(k_mxfp4.len())?;
        let id_s = ctx.dev.alloc_vram(s_e8m0.len())?;
        let id_w = ctx.dev.alloc_vram(w_all.len() * 4)?;
        let id_out = ctx.dev.alloc_vram(clen_loc * 4)?;
        let id_bm = ctx.dev.alloc_vram(n_blks * 4)?;
        ctx.upload(id_q, f16_slice_as_bytes(&q_all))?;
        ctx.upload(id_w, f32_slice_as_bytes(&w_all))?;

        let k_idx = emit_indexer_score_mxfp4_hmma_sm70();
        let k_bm = emit_block_max_64_f32_sm70();
        let mut pi = Vec::with_capacity(44);
        push_u64(&mut pi, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut pi, ctx.dev.buf(id_k).gpu_va);
        push_u64(&mut pi, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut pi, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut pi, ctx.dev.buf(id_out).gpu_va);
        push_u32(&mut pi, clen_loc as u32);

        let mut pb = Vec::with_capacity(24);
        push_u64(&mut pb, ctx.dev.buf(id_out).gpu_va);
        push_u64(&mut pb, ctx.dev.buf(id_bm).gpu_va);
        push_u32(&mut pb, clen_loc as u32);
        push_u32(&mut pb, n_blks as u32);

        for &(parity, needle_slot) in &[(0usize, n0), (1usize, n1)] {
            // Reset previous needle & plant current parity needle
            let mut k_test = k_mxfp4.clone();
            let mut s_test = s_e8m0.clone();
            k_test[needle_slot * 64..(needle_slot + 1) * 64].copy_from_slice(&nw);
            s_test[needle_slot * 4..(needle_slot + 1) * 4].copy_from_slice(&ns);
            ctx.upload(id_k, &k_test)?;
            ctx.upload(id_s, &s_test)?;

            let _ = ctx.launch_k(&k_idx, (clen_loc / 64) as u32, 1, 1, &pi, 2)?;
            let us_idx = ctx.launch_k(&k_idx, (clen_loc / 64) as u32, 1, 1, &pi, 10)?;
            let us_bm = ctx.launch_k(&k_bm, ((n_blks + 7) / 8) as u32, 1, 1, &pb, 10)?;

            let mut bm_bytes = vec![0u8; n_blks * 4];
            ctx.download(id_bm, &mut bm_bytes)?;
            let bmax = bytes_to_f32_vec(&bm_bytes);
            let best_blk = bmax.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let mut blk_sc_b = vec![0u8; 64 * 4];
            let s0 = best_blk * 64;
            let src_va = ctx.dev.buf(id_out).gpu_va + (s0 * 4) as u64;
            let dst_va = ctx.dev.buf(ctx.stage_id).gpu_va;
            ctx.dev.dma_copy(dst_va, src_va, 64 * 4)?;
            blk_sc_b.copy_from_slice(&ctx.dev.buf(ctx.stage_id).as_slice()[..64 * 4]);
            let blk_sc = bytes_to_f32_vec(&blk_sc_b);
            let best_in_blk = blk_sc.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let found_slot = s0 + best_in_blk;
            let found_score = blk_sc[best_in_blk];
            // Also verify CPU FP32 reference for the needle slot!
            let nw_dq = dequant_mxfp4(&nw, &ns, 1, 128);
            let mut ref_score = 0.0f32;
            for d in 0..128 { ref_score += f16_to_f32(needle_f16[d]) * nw_dq[d]; }
            let rel_s = (found_score - ref_score).abs() / ref_score.abs().max(1.0);
            println!(
                "  [PR21 {label} NEEDLE] parity=+{parity} | {clen_loc} slots/GPU ({label} total) | found={found_slot} (expect {needle_slot}) | score={found_score:.2} (ref {ref_score:.2}, rel={rel_s:.2e}) | scan={us_idx:.1}us + blkmax={us_bm:.1}us = {:.1}us!",
                us_idx + us_bm
            );
            if found_slot != needle_slot || rel_s > 1e-3 {
                return Err(format!("{label} needle parity=+{parity} FAIL: found={found_slot} expect={needle_slot} rel={rel_s:e}"));
            }
        }
        // Quick TurboQuant512 roundtrip sanity
        let mut tq = TurboQuant512::default();
        let (v512, _) = make_lcg_f16(512, 0x512, 0.5);
        let arr: &[u16; 512] = v512.as_slice().try_into().unwrap();
        tq.encode_from_f16(arr);
        assert_eq!(std::mem::size_of_val(&tq), 260);
    }

    // 6. Verify `mla_prefill_hmma` (HMMA.884 FlashMLA) against exact `mla_dir` reference (dual-bank + sink + -1 mask!)
    {
        let (m_t, h_t, topk_t, win_off) = (16usize, 16usize, 640usize, 1024u32);
        let (q_f16, _) = make_lcg_f16(m_t * h_t * 512, 0xA11A, 0.25);
        let (kv_win, _) = make_lcg_f16(1024 * 512, 0xB22B, 0.25);
        let (kv_cmp, _) = make_lcg_f16(1024 * 512, 0xC33C, 0.25);
        let sink: Vec<f32> = (0..h_t).map(|h| -1.5 + (h as f32) * 0.2).collect();
        let mut idxs = vec![-1i32; m_t * topk_t];
        for qi in 0..m_t {
            for s in 0..100 {
                idxs[qi * topk_t + s] = ((qi * 7 + s) % 1024) as i32;
            }
            for s in 0..480 {
                idxs[qi * topk_t + 128 + s] = (win_off as i32) + ((qi * 13 + s) % 1024) as i32;
            }
        }
        let id_q = ctx.dev.alloc_vram(q_f16.len() * 2)?;
        let id_kw = ctx.dev.alloc_vram(kv_win.len() * 2)?;
        let id_kc = ctx.dev.alloc_vram(kv_cmp.len() * 2)?;
        let id_sk = ctx.dev.alloc_vram(h_t * 4)?;
        let id_ix = ctx.dev.alloc_vram(idxs.len() * 4)?;
        let id_o_ref = ctx.dev.alloc_vram(m_t * h_t * 512 * 2)?;
        let id_o_hm = ctx.dev.alloc_vram(m_t * h_t * 512 * 2)?;
        ctx.upload(id_q, f16_slice_as_bytes(&q_f16))?;
        ctx.upload(id_kw, f16_slice_as_bytes(&kv_win))?;
        ctx.upload(id_kc, f16_slice_as_bytes(&kv_cmp))?;
        ctx.upload(id_sk, f32_slice_as_bytes(&sink))?;
        ctx.upload(id_ix, i32_slice_as_bytes(&idxs))?;

        let scale = (512.0f32).powf(-0.5);
        let mut p_ref = Vec::with_capacity(80);
        push_u64(&mut p_ref, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut p_ref, ctx.dev.buf(id_kw).gpu_va);
        push_u64(&mut p_ref, ctx.dev.buf(id_o_ref).gpu_va);
        push_u64(&mut p_ref, ctx.dev.buf(id_sk).gpu_va);
        push_u64(&mut p_ref, ctx.dev.buf(id_ix).gpu_va);
        push_u64(&mut p_ref, 0);
        push_u32(&mut p_ref, h_t as u32); push_u32(&mut p_ref, topk_t as u32);
        push_f32(&mut p_ref, scale); push_u32(&mut p_ref, m_t as u32);
        push_u32(&mut p_ref, topk_t as u32); push_u32(&mut p_ref, win_off);
        push_u64(&mut p_ref, ctx.dev.buf(id_kc).gpu_va);
        let mut p_hm = p_ref.clone();
        p_hm[16..24].copy_from_slice(&ctx.dev.buf(id_o_hm).gpu_va.to_le_bytes());

        let k_dir = emit_mla_sparse_attn_sm70(false);
        let k_hm = emit_mla_prefill_hmma_sm70();
        let us_dir = ctx.launch_k(&k_dir, m_t as u32, (h_t / 8) as u16, 1, &p_ref, 5)?;
        let us_hm = ctx.launch_k(&k_hm, m_t as u32, 1, 1, &p_hm, 5)?;
        let mut b_ref = vec![0u8; m_t * h_t * 512 * 2];
        let mut b_hm = vec![0u8; m_t * h_t * 512 * 2];
        ctx.download(id_o_ref, &mut b_ref)?;
        ctx.download(id_o_hm, &mut b_hm)?;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..(m_t * h_t * 512) {
            let a = f16_to_f32(u16::from_le_bytes([b_ref[2 * i], b_ref[2 * i + 1]])) as f64;
            let b = f16_to_f32(u16::from_le_bytes([b_hm[2 * i], b_hm[2 * i + 1]])) as f64;
            num += (a - b) * (a - b);
            den += a * a;
        }
        let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
        println!(
            "  [PR6 VERIFY] mla_prefill_hmma M={m_t} H=16 topk={topk_t} | rel={rel:.2e} | dir={us_dir:.1}us vs hmma={us_hm:.1}us ({:.1}x faster!)",
            us_dir / us_hm
        );
        if rel > 3e-3 || rel.is_nan() {
            return Err(format!("mla_prefill_hmma FAIL: rel={rel:e}"));
        }

        // PR #13: Verify Split-KV `mla_split_hmma` + `mla_merge` against exact `mla_dir` (dual-bank + sink + -1 mask + empty splits + 20x=0!)
        let k_spl_sc = emit_mla_sparse_attn_sm70(true);
        let k_spl_hm = emit_mla_split_hmma_sm70();
        let k_mrg = emit_mla_split_merge_sm70();
        let id_op = ctx.dev.alloc_vram(512 * h_t * 512 * 4)?;
        let id_ml = ctx.dev.alloc_vram(512 * h_t * 8)?;
        for &(md, ns_hm, ns_sc) in &[(1usize, 20u32, 16u32), (6, 20, 8), (11, 14, 8), (16, 10, 8)] {
            let kv_sp_hm = (((topk_t as u32 + ns_hm - 1) / ns_hm + 15) / 16) * 16;
            let kv_sp_sc = (((topk_t as u32 + ns_sc - 1) / ns_sc + 7) / 8) * 8;
            let mut p_sh = Vec::with_capacity(80);
            push_u64(&mut p_sh, ctx.dev.buf(id_q).gpu_va);
            push_u64(&mut p_sh, ctx.dev.buf(id_kw).gpu_va);
            push_u64(&mut p_sh, ctx.dev.buf(id_op).gpu_va);
            push_u64(&mut p_sh, ctx.dev.buf(id_sk).gpu_va);
            push_u64(&mut p_sh, ctx.dev.buf(id_ix).gpu_va);
            push_u64(&mut p_sh, ctx.dev.buf(id_ml).gpu_va);
            push_u32(&mut p_sh, h_t as u32); push_u32(&mut p_sh, topk_t as u32);
            push_f32(&mut p_sh, scale); push_u32(&mut p_sh, md as u32);
            push_u32(&mut p_sh, kv_sp_hm); push_u32(&mut p_sh, win_off);
            push_u64(&mut p_sh, ctx.dev.buf(id_kc).gpu_va);
            let mut p_mrg_h = Vec::with_capacity(44);
            push_u64(&mut p_mrg_h, ctx.dev.buf(id_op).gpu_va);
            push_u64(&mut p_mrg_h, ctx.dev.buf(id_ml).gpu_va);
            push_u64(&mut p_mrg_h, ctx.dev.buf(id_sk).gpu_va);
            push_u64(&mut p_mrg_h, ctx.dev.buf(id_o_hm).gpu_va);
            push_u32(&mut p_mrg_h, md as u32); push_u32(&mut p_mrg_h, h_t as u32); push_u32(&mut p_mrg_h, ns_hm);

            let mut first = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_spl_hm, md as u32, 1, ns_hm as u16, &p_sh, 1)?;
                let _ = ctx.launch_k(&k_mrg, md as u32, h_t as u16, 1, &p_mrg_h, 1)?;
                let mut ob = vec![0u8; md * h_t * 512 * 2];
                ctx.download(id_o_hm, &mut ob)?;
                if run == 0 { first = ob; } else if ob != first { diffs += 1; }
            }
            let (mut num_s, mut den_s) = (0.0f64, 0.0f64);
            for i in 0..(md * h_t * 512) {
                let a = f16_to_f32(u16::from_le_bytes([b_ref[2 * i], b_ref[2 * i + 1]])) as f64;
                let b = f16_to_f32(u16::from_le_bytes([first[2 * i], first[2 * i + 1]])) as f64;
                num_s += (a - b) * (a - b);
                den_s += a * a;
            }
            let rel_s = (num_s.sqrt() / den_s.sqrt().max(1e-12)) as f32;

            let mut p_sc = p_sh.clone();
            p_sc[64..68].copy_from_slice(&kv_sp_sc.to_le_bytes());
            let mut p_mrg_s = p_mrg_h.clone();
            p_mrg_s[40..44].copy_from_slice(&ns_sc.to_le_bytes());
            let us_sc1 = ctx.launch_k(&k_spl_sc, md as u32, 2, ns_sc as u16, &p_sc, 20)?;
            let us_sc2 = ctx.launch_k(&k_mrg, md as u32, h_t as u16, 1, &p_mrg_s, 20)?;
            let us_hm1 = ctx.launch_k(&k_spl_hm, md as u32, 1, ns_hm as u16, &p_sh, 20)?;
            let us_hm2 = ctx.launch_k(&k_mrg, md as u32, h_t as u16, 1, &p_mrg_h, 20)?;
            println!(
                "  [PR13 VERIFY] mla_split_hmma M={md:<2} topk={topk_t} ns={ns_hm:<2} | rel={rel_s:.2e} | 20x={diffs} | scalar={us_sc1:4.1}+{us_sc2:3.1}={:5.1}us vs HMMA={us_hm1:4.1}+{us_hm2:3.1}={:5.1}us ({:.2}x faster!)",
                us_sc1 + us_sc2,
                us_hm1 + us_hm2,
                (us_sc1 + us_sc2) / (us_hm1 + us_hm2)
            );
            if diffs > 0 || rel_s > 3e-3 || rel_s.is_nan() {
                return Err(format!("mla_split_hmma M={md} ns={ns_hm} FAIL: diffs={diffs} rel={rel_s:e}"));
            }
        }
    }

    // 7. Verify `indexer_fp16_hmma` against exact scalar `indexer_score` (including non-multiple-of-4 M=13, clen=317!)
    {
        let (m_i, h_i, clen_i) = (13usize, 8usize, 317usize);
        let (q_f16, _) = make_lcg_f16(m_i * h_i * 128, 0xD44D, 0.3);
        let (k_f16, _) = make_lcg_f16(clen_i * 128, 0xE55E, 0.3);
        let w_f32: Vec<f32> = (0..m_i * h_i).map(|i| 0.05 + ((i % 7) as f32) * 0.03).collect();
        let id_q = ctx.dev.alloc_vram(q_f16.len() * 2)?;
        let id_k = ctx.dev.alloc_vram(k_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_f32.len() * 4)?;
        let id_o1 = ctx.dev.alloc_vram(m_i * clen_i * 4)?;
        let id_o2 = ctx.dev.alloc_vram(m_i * clen_i * 4)?;
        ctx.upload(id_q, f16_slice_as_bytes(&q_f16))?;
        ctx.upload(id_k, f16_slice_as_bytes(&k_f16))?;
        ctx.upload(id_w, f32_slice_as_bytes(&w_f32))?;

        let k_ref = emit_indexer_score_sm70();
        let k_hm = emit_indexer_score_fp16_hmma_sm70();
        let mut p1 = Vec::with_capacity(40);
        push_u64(&mut p1, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_k).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_o1).gpu_va);
        push_u32(&mut p1, h_i as u32);
        push_u32(&mut p1, clen_i as u32);
        let us1 = ctx.launch_k(&k_ref, ((clen_i + 7) / 8) as u32, m_i as u16, 1, &p1, 5)?;

        let mut p2 = Vec::with_capacity(40);
        push_u64(&mut p2, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_k).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_o2).gpu_va);
        push_u32(&mut p2, clen_i as u32);
        push_u32(&mut p2, m_i as u32);
        let us2 = ctx.launch_k(&k_hm, ((clen_i + 63) / 64) as u32, ((m_i + 3) / 4) as u16, 1, &p2, 5)?;

        let mut b1 = vec![0u8; m_i * clen_i * 4];
        let mut b2 = vec![0u8; m_i * clen_i * 4];
        ctx.download(id_o1, &mut b1)?;
        ctx.download(id_o2, &mut b2)?;
        let v1 = bytes_to_f32_vec(&b1);
        let v2 = bytes_to_f32_vec(&b2);
        let num: f64 = v1.iter().zip(v2.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = v1.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
        println!(
            "  [PR6 VERIFY] indexer_fp16_hmma M={m_i} clen={clen_i} | rel={rel:.2e} | scalar={us1:.1}us vs hmma={us2:.1}us ({:.1}x faster!)",
            us1 / us2
        );
        if rel > 5e-3 || rel.is_nan() {
            return Err(format!("indexer_fp16_hmma FAIL: rel={rel:e}"));
        }
    }

    // 8. Verify `f32_to_bf16_pack`, `bf16_to_f32_unpack`, and `bf16_broadcast_hc4`
    {
        let n_el = 4 * 5120usize;
        let src: Vec<f32> = (0..n_el).map(|i| ((i as f32) * 0.13).sin() * 1234.5).collect();
        let id_f = ctx.dev.alloc_vram(n_el * 4)?;
        let id_b = ctx.dev.alloc_vram(n_el * 2)?;
        let id_o = ctx.dev.alloc_vram(n_el * 4)?;
        let id_hc = ctx.dev.alloc_vram(4 * 4 * 5120 * 4)?;
        ctx.upload(id_f, f32_slice_as_bytes(&src))?;

        let k_pk = emit_f32_to_bf16_pack_sm70();
        let k_up = emit_bf16_to_f32_unpack_sm70();
        let k_bc = emit_bf16_broadcast_hc4_sm70();
        let mut pp = Vec::with_capacity(20);
        push_u64(&mut pp, ctx.dev.buf(id_f).gpu_va); push_u64(&mut pp, ctx.dev.buf(id_b).gpu_va); push_u32(&mut pp, (n_el / 4) as u32);
        let _ = ctx.launch_k(&k_pk, ((n_el / 4 + 255) / 256) as u32, 1, 1, &pp, 1)?;
        let mut pu = Vec::with_capacity(20);
        push_u64(&mut pu, ctx.dev.buf(id_b).gpu_va); push_u64(&mut pu, ctx.dev.buf(id_o).gpu_va); push_u32(&mut pu, (n_el / 4) as u32);
        let _ = ctx.launch_k(&k_up, ((n_el / 4 + 255) / 256) as u32, 1, 1, &pu, 1)?;
        let mut pb = Vec::with_capacity(20);
        push_u64(&mut pb, ctx.dev.buf(id_b).gpu_va); push_u64(&mut pb, ctx.dev.buf(id_hc).gpu_va); push_u32(&mut pb, (5120 / 4) as u32);
        let _ = ctx.launch_k(&k_bc, ((5120 / 4 + 255) / 256) as u32, 4, 1, &pb, 1)?;

        let mut bo = vec![0u8; n_el * 4];
        let mut bhc = vec![0u8; 4 * 4 * 5120 * 4];
        ctx.download(id_o, &mut bo)?;
        ctx.download(id_hc, &mut bhc)?;
        let vo = bytes_to_f32_vec(&bo);
        let vhc = bytes_to_f32_vec(&bhc);
        let mut max_rel = 0.0f32;
        for i in 0..n_el {
            let r = (vo[i] - src[i]).abs() / src[i].abs().max(1.0);
            if r > max_rel { max_rel = r; }
        }
        let mut max_hc = 0.0f32;
        for tok in 0..4 {
            for c in 0..4 {
                for d in 0..5120 {
                    let diff = (vhc[(tok * 4 + c) * 5120 + d] - vo[tok * 5120 + d]).abs();
                    if diff > max_hc { max_hc = diff; }
                }
            }
        }
        println!("  [PR6 VERIFY] f32<->bf16 pack/unpack + bf16_broadcast_hc4 | bf16_rel={max_rel:.2e} | hc4_diff={max_hc:.2e}");
        if max_rel > 8e-3 || max_hc > 0.0 {
            return Err(format!("bf16 pack/hc4 FAIL: max_rel={max_rel:e} max_hc={max_hc:e}"));
        }
    }

    // 9. Verify `mxfp4_hmma64/128/128x128`, `fp8_hmma64/128/128x128`, `fp8_gemv_m2/m4/m6`, and `bf16_m6 grid.y`!
    check_mxfp4_hmma(&mut ctx, 256, 256, 256, 1.0, 0.0)?;
    check_mxfp4_hmma(&mut ctx, 256, 256, 256, 1.25, 0.5)?;
    check_fp8_hmma(&mut ctx, 256, 256, 256, 1.0, 0.0)?;
    check_fp8_hmma(&mut ctx, 256, 256, 256, 1.25, 0.5)?;
    check_fp8_gemv(&mut ctx, 2, 128, 512, 1.0, 0.0)?;
    check_fp8_gemv(&mut ctx, 4, 128, 512, 1.0, 0.0)?;
    {
        // Verify `bf16_m6` single-launch `grid.y = ceil(M/6)` on real `512x8x5120` `weights_proj` shape!
        let (mb, nb, kb) = (512usize, 8usize, 512usize);
        let (xf16, xf32) = make_lcg_f16((mb + 6) * kb, 0xB601, 0.2);
        let mut w_bf16 = vec![0u16; nb * kb];
        let mut w_f32 = vec![0.0f32; nb * kb];
        let mut st = 0xB602u64;
        for i in 0..nb * kb {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((st >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 0.5;
            let b = (f.to_bits() >> 16) as u16;
            w_bf16[i] = b;
            w_f32[i] = bf16_to_f32(b);
        }
        let id_x = ctx.dev.alloc_vram((mb + 6) * kb * 2)?;
        let id_w = ctx.dev.alloc_vram(nb * kb * 2)?;
        let id_y = ctx.dev.alloc_vram((mb + 6) * nb * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&xf16))?;
        ctx.upload(id_w, f16_slice_as_bytes(&w_bf16))?;
        let k_bf6 = emit_bf16_gemv_sm70(6);
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, nb as u32);
        push_u32(&mut p, kb as u32);
        push_f32(&mut p, 0.75);
        push_f32(&mut p, 0.0);
        let us = ctx.launch_k(&k_bf6, (nb / 4) as u32, ((mb + 5) / 6) as u16, 1, &p, 1)?;
        let mut yb = vec![0u8; mb * nb * 4];
        ctx.download(id_y, &mut yb)?;
        let yg = bytes_to_f32_vec(&yb);
        let mut max_rel = 0.0f32;
        for rm in 0..mb {
            for rn in 0..nb {
                let mut acc = 0.0f32;
                for rk in 0..kb { acc += xf32[rm * kb + rk] * w_f32[rn * kb + rk]; }
                let r = 0.75 * acc;
                let rel = (yg[rm * nb + rn] - r).abs() / r.abs().max(1.0);
                if rel > max_rel { max_rel = rel; }
            }
        }
        println!("  [PR6 VERIFY] bf16_gemv_m6 grid.y=86 ({mb}x{nb}x{kb}) | {us:.1}us | max_rel={max_rel:.2e}");
        if max_rel > 1e-4 || max_rel.is_nan() {
            return Err(format!("bf16_gemv_m6 grid.y FAIL: max_rel={max_rel:e}"));
        }
    }

    // 10. Verify `hc_mixes_proj_m6` at `M=512` (`grid.z = 86 > 63`!) & `260`-op `launch_batch_fast` (catches `m=512` prefill bug!)
    {
        let m_hc = 512usize;
        let dhc = 20_480usize;
        let x_f32: Vec<f32> = (0..m_hc * dhc).map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.01).collect();
        let w_f32: Vec<f32> = (0..24 * dhc).map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.01).collect();
        let id_x = ctx.dev.alloc_vram(m_hc * dhc * 4)?;
        let id_w = ctx.dev.alloc_vram(24 * dhc * 4)?;
        let id_p = ctx.dev.alloc_vram(m_hc * 25 * 16 * 4)?;
        ctx.upload(id_x, f32_slice_as_bytes(&x_f32))?;
        ctx.upload(id_w, f32_slice_as_bytes(&w_f32))?;
        let zeros_p = vec![0u8; m_hc * 25 * 16 * 4];
        ctx.upload(id_p, &zeros_p)?;
        let k_hc = emit_hc_mixes_proj_m6_sm70();
        let mut p = Vec::with_capacity(32);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_p).gpu_va);
        push_u32(&mut p, dhc as u32);
        push_u32(&mut p, m_hc as u32);
        let us_m6 = ctx.launch_k(&k_hc, 16, 6, ((m_hc + 5) / 6) as u16, &p, 5)?;
        let mut pb = vec![0u8; m_hc * 25 * 16 * 4];
        ctx.download(id_p, &mut pb)?;
        let pv = bytes_to_f32_vec(&pb);
        let mut max_err = 0.0f32;
        let mut bad_m = None;
        for &rm in &[0usize, 127, 255, 377, 378, 384, 511] {
            let mut got_dot = 0.0f32;
            let mut got_sq = 0.0f32;
            for sp in 0..16 {
                got_dot += pv[(rm * 25 + 0) * 16 + sp];
                got_sq += pv[(rm * 25 + 24) * 16 + sp];
            }
            let mut ref_dot = 0.0f32;
            let mut ref_sq = 0.0f32;
            for d in 0..dhc {
                let xv = x_f32[rm * dhc + d];
                ref_dot += xv * w_f32[d];
                ref_sq += xv * xv;
            }
            let e1 = (got_dot - ref_dot).abs() / ref_dot.abs().max(1.0);
            let e2 = (got_sq - ref_sq).abs() / ref_sq.abs().max(1.0);
            let em = e1.max(e2);
            if em > max_err { max_err = em; }
            if em > 1e-3 && bad_m.is_none() {
                bad_m = Some((rm, got_dot, ref_dot, got_sq, ref_sq));
            }
        }
        println!("  [PR6 VERIFY] hc_mixes_proj_m6 M=512 (grid.z=86) | {us_m6:.1}us | max_rel={max_err:.2e} | bad={bad_m:?}");
        if let Some(b) = bad_m {
            return Err(format!("hc_mixes_proj_m6 M=512 FAIL: {b:?}"));
        }

        // Verify PR #8 `hc_mixes_proj_wide` (1× HBM2 read of X!) on BOTH `M=512` (with 20x determinism!) AND `M=13` (non-multiple of 4!)
        let k_wide = emit_hc_mixes_proj_wide_sm70();
        let mut wide_first = Vec::new();
        let mut wide_det = 0usize;
        for run in 0..20 {
            ctx.upload(id_p, &zeros_p)?;
            let _ = ctx.launch_k(&k_wide, 16, ((m_hc + 3) / 4) as u16, 1, &p, 1)?;
            ctx.download(id_p, &mut pb)?;
            if run == 0 {
                wide_first = pb.clone();
            } else if pb != wide_first {
                wide_det += 1;
            }
        }
        let us_wide = ctx.launch_k(&k_wide, 16, ((m_hc + 3) / 4) as u16, 1, &p, 5)?;
        let pv_w = bytes_to_f32_vec(&wide_first);
        let mut max_w_err = 0.0f32;
        for rm in 0..m_hc {
            for row in 0..25usize {
                let mut s_ref = 0.0f32;
                let mut s_got = 0.0f32;
                for sp in 0..16 {
                    s_ref += pv[(rm * 25 + row) * 16 + sp];
                    s_got += pv_w[(rm * 25 + row) * 16 + sp];
                }
                let e = (s_got - s_ref).abs() / s_ref.abs().max(1.0);
                if e > max_w_err { max_w_err = e; }
            }
        }
        // Also test non-multiple-of-4 `M = 13` tail guard!
        let m13 = 13usize;
        let mut p13 = p.clone();
        p13[28..32].copy_from_slice(&(m13 as u32).to_le_bytes());
        ctx.upload(id_p, &zeros_p)?;
        let _ = ctx.launch_k(&k_wide, 16, ((m13 + 3) / 4) as u16, 1, &p13, 1)?;
        ctx.download(id_p, &mut pb)?;
        let pv13 = bytes_to_f32_vec(&pb);
        let mut m13_err = 0.0f32;
        for rm in 0..m13 {
            for row in 0..25usize {
                let mut s_ref = 0.0f32;
                let mut s_got = 0.0f32;
                for sp in 0..16 {
                    s_ref += pv[(rm * 25 + row) * 16 + sp];
                    s_got += pv13[(rm * 25 + row) * 16 + sp];
                }
                let e = (s_got - s_ref).abs() / s_ref.abs().max(1.0);
                if e > m13_err { m13_err = e; }
            }
        }
        let oob_nonzero = pv13[m13 * 25 * 16..].iter().any(|&v| v != 0.0);
        println!(
            "  [PR8 VERIFY] hc_mixes_proj_wide M=512 | {us_wide:.1}us vs m6={us_m6:.1}us ({:.2}x!) | max_rel={max_w_err:.2e} | m13_rel={m13_err:.2e} oob={oob_nonzero} | 20x={wide_det}",
            us_m6 / us_wide.max(1e-6)
        );
        if max_w_err > 1e-4 || m13_err > 1e-4 || oob_nonzero || wide_det > 0 {
            return Err(format!("hc_mixes_proj_wide FAIL: err={max_w_err:e} m13={m13_err:e} oob={oob_nonzero} 20x={wide_det}"));
        }
    }

    // 11. Verify Dual Async Copy Engine (`COPY2` D2H || `COPY3` H2D) full-duplex PCIe bandwidth + bit-exactness!
    {
        let sz = 16usize * 1024 * 1024;
        let id_v_tx = ctx.dev.alloc_vram(sz)?;
        let id_v_rx = ctx.dev.alloc_vram(sz)?;
        let id_s_tx = ctx.dev.alloc_sysmem(sz)?;
        let id_s_rx = ctx.dev.alloc_sysmem(sz)?;
        let pat_a: Vec<u8> = (0..sz).map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xFF) as u8).collect();
        let pat_b: Vec<u8> = (0..sz).map(|i| ((i.wrapping_mul(197).wrapping_add(53)) & 0xFF) as u8).collect();
        ctx.dev.buf_mut(id_s_tx).as_mut_slice().copy_from_slice(&pat_a);
        ctx.dev.buf_mut(id_s_rx).as_mut_slice().copy_from_slice(&pat_b);
        let v_tx = ctx.dev.buf(id_v_tx).gpu_va;
        let v_rx = ctx.dev.buf(id_v_rx).gpu_va;
        let s_tx = ctx.dev.buf(id_s_tx).gpu_va;
        let s_rx = ctx.dev.buf(id_s_rx).gpu_va;
        ctx.dev.dma_copy(v_tx, s_rx, sz)?;
        ctx.dev.buf_mut(id_s_rx).as_mut_slice().fill(0);

        // Warmup + Unidirectional H2D (`COPY3`) & D2H (`COPY2`)
        let t_h2d = std::time::Instant::now();
        for _ in 0..10 {
            let s2 = ctx.dev.dma_copy_async_ch2(v_rx, s_tx, sz);
            ctx.dev.dma2_wait(s2)?;
        }
        let h2d_gbs = (10.0 * sz as f64) / t_h2d.elapsed().as_secs_f64() / 1e9;

        let t_d2h = std::time::Instant::now();
        for _ in 0..10 {
            let s1 = ctx.dev.dma_copy_async(s_rx, v_tx, sz);
            ctx.dev.dma_wait(s1)?;
        }
        let d2h_gbs = (10.0 * sz as f64) / t_d2h.elapsed().as_secs_f64() / 1e9;

        // Simultaneous Bidirectional Full-Duplex (`COPY2` D2H || `COPY3` H2D)
        ctx.dev.buf_mut(id_s_rx).as_mut_slice().fill(0);
        let t_bi = std::time::Instant::now();
        for _ in 0..10 {
            let s1 = ctx.dev.dma_copy_async(s_rx, v_tx, sz);
            let s2 = ctx.dev.dma_copy_async_ch2(v_rx, s_tx, sz);
            ctx.dev.dma_wait(s1)?;
            ctx.dev.dma2_wait(s2)?;
        }
        let bi_gbs = (20.0 * sz as f64) / t_bi.elapsed().as_secs_f64() / 1e9;

        let d2h_ok = ctx.dev.buf(id_s_rx).as_slice() == pat_b.as_slice();
        ctx.dev.dma_copy(s_rx, v_rx, sz)?;
        let h2d_ok = ctx.dev.buf(id_s_rx).as_slice() == pat_a.as_slice();
        println!(
            "  [PR6 VERIFY] Dual-CE (dual={}) 16MB | D2H={d2h_gbs:.2} GB/s | H2D={h2d_gbs:.2} GB/s | BIDIR={bi_gbs:.2} GB/s | exact=({d2h_ok},{h2d_ok})",
            ctx.dev.has_dual_ce()
        );
        if !d2h_ok || !h2d_ok {
            return Err(format!("Dual-CE verify FAIL: d2h_ok={d2h_ok} h2d_ok={h2d_ok}"));
        }
    }

    // 12. PR #9 Wave 4 Fused Kernels: splitk_reduce_{f16,bf16}, moe_reduce_add_bf16 (k=0 & k>0),
    //     swiglu_clamp_interleaved, rmsnorm_strided_f32_to_f16 (20x=0 bit-exact!)
    {
        use dyalith_isa_sm70::ops_sm70::{
            emit_moe_reduce_add_bf16_sm70, emit_rmsnorm_strided_f32_to_f16_sm70,
            emit_splitk_reduce_sm70, emit_swiglu_clamp_interleaved_f32_to_f16_sm70, SplitKOut,
        };
        let (m, n, sk) = (6usize, 1024usize, 4u32);
        let (_, parts_f32) = make_lcg_f16((sk as usize) * m * n, 0x9F16, 1.0);
        let id_part = ctx.dev.alloc_vram(parts_f32.len() * 4)?;
        let id_dst = ctx.dev.alloc_vram(m * 2 * n * 2)?;
        ctx.upload(id_part, f32_slice_as_bytes(&parts_f32))?;
        let mut pr = Vec::with_capacity(40);
        push_u64(&mut pr, ctx.dev.buf(id_part).gpu_va);
        push_u64(&mut pr, ctx.dev.buf(id_dst).gpu_va);
        push_u32(&mut pr, (n / 4) as u32);
        push_u32(&mut pr, (m * n * 4) as u32);
        push_u32(&mut pr, (2 * n * 2) as u32); // strided F16/BF16 row stride!
        push_u32(&mut pr, sk);
        push_f32(&mut pr, 0.25);
        push_f32(&mut pr, 0.0);

        let k_f16 = emit_splitk_reduce_sm70(SplitKOut::F16);
        let k_bf16 = emit_splitk_reduce_sm70(SplitKOut::BF16);
        let mut first_f16 = Vec::new();
        let mut det_f16 = 0usize;
        for r in 0..20 {
            let _ = ctx.launch_k(&k_f16, ((n / 4 + 63) / 64) as u32, m as u16, 1, &pr, 1)?;
            let mut b = vec![0u8; m * 2 * n * 2];
            ctx.download(id_dst, &mut b)?;
            if r == 0 { first_f16 = b; } else if b != first_f16 { det_f16 += 1; }
        }
        let g_f16 = bytes_to_u16_vec(&first_f16);
        let mut err_f16 = 0.0f32;
        for rm in 0..m {
            for rn in 0..n {
                let mut acc = 0.0f32;
                for s in 0..sk as usize { acc += parts_f32[(s * m + rm) * n + rn]; }
                let rf = f16_to_f32(f32_to_f16((acc * 0.25).clamp(-65504.0, 65504.0)));
                err_f16 = err_f16.max((f16_to_f32(g_f16[rm * 2 * n + rn]) - rf).abs());
            }
        }
        let mut first_bf16 = Vec::new();
        let mut det_bf16 = 0usize;
        for r in 0..20 {
            let _ = ctx.launch_k(&k_bf16, ((n / 4 + 63) / 64) as u32, m as u16, 1, &pr, 1)?;
            let mut b = vec![0u8; m * 2 * n * 2];
            ctx.download(id_dst, &mut b)?;
            if r == 0 { first_bf16 = b; } else if b != first_bf16 { det_bf16 += 1; }
        }
        let g_bf16 = bytes_to_u16_vec(&first_bf16);
        let mut err_bf16 = 0.0f32;
        for rm in 0..m {
            for rn in 0..n {
                let mut acc = 0.0f32;
                for s in 0..sk as usize { acc += parts_f32[(s * m + rm) * n + rn]; }
                let rf = bf16_to_f32(((acc * 0.25).to_bits().wrapping_add(0x7FFF) >> 16) as u16);
                err_bf16 = err_bf16.max((bf16_to_f32(g_bf16[rm * 2 * n + rn]) - rf).abs());
            }
        }

        // moe_reduce_add_bf16 (k_loc = [0, 1, 2, 3, 0, 2])
        let (m_r, n_r, topk_r) = (6usize, 5120usize, 6usize);
        let (_, sub_v) = make_lcg_f16(m_r * n_r, 0x9B01, 0.5);
        let (_, tmp_v) = make_lcg_f16(m_r * topk_r * n_r, 0x9B02, 0.25);
        let klocs: [u32; 6] = [0, 1, 2, 3, 0, 2];
        let id_sub = ctx.dev.alloc_vram(sub_v.len() * 4)?;
        let id_tmp = ctx.dev.alloc_vram(tmp_v.len() * 4)?;
        let id_kl = ctx.dev.alloc_vram(klocs.len() * 4)?;
        let id_out_b = ctx.dev.alloc_vram(m_r * n_r * 2)?;
        ctx.upload(id_sub, f32_slice_as_bytes(&sub_v))?;
        ctx.upload(id_tmp, f32_slice_as_bytes(&tmp_v))?;
        let kl_bytes: Vec<u8> = klocs.iter().flat_map(|v| v.to_le_bytes()).collect();
        ctx.upload(id_kl, &kl_bytes)?;
        let k_mrb = emit_moe_reduce_add_bf16_sm70();
        let mut pmr = Vec::with_capacity(40);
        push_u64(&mut pmr, ctx.dev.buf(id_sub).gpu_va);
        push_u64(&mut pmr, ctx.dev.buf(id_tmp).gpu_va);
        push_u64(&mut pmr, ctx.dev.buf(id_kl).gpu_va);
        push_u64(&mut pmr, ctx.dev.buf(id_out_b).gpu_va);
        push_u32(&mut pmr, (n_r / 4) as u32);
        push_u32(&mut pmr, topk_r as u32);
        let mut first_mrb = Vec::new();
        let mut det_mrb = 0usize;
        for r in 0..20 {
            let _ = ctx.launch_k(&k_mrb, ((n_r / 4 + 255) / 256) as u32, m_r as u16, 1, &pmr, 1)?;
            let mut b = vec![0u8; m_r * n_r * 2];
            ctx.download(id_out_b, &mut b)?;
            if r == 0 { first_mrb = b; } else if b != first_mrb { det_mrb += 1; }
        }
        let g_mrb = bytes_to_u16_vec(&first_mrb);
        let mut err_mrb = 0.0f32;
        for rm in 0..m_r {
            for rn in 0..n_r {
                let mut acc = sub_v[rm * n_r + rn];
                for kk in 0..klocs[rm] as usize { acc += tmp_v[(rm * topk_r + kk) * n_r + rn]; }
                let rf = bf16_to_f32((acc.to_bits().wrapping_add(0x7FFF) >> 16) as u16);
                err_mrb = err_mrb.max((bf16_to_f32(g_mrb[rm * n_r + rn]) - rf).abs());
            }
        }

        // swiglu_clamp_interleaved (m=6, H=576) + rmsnorm_strided_f32_to_f16 (m=6, D=512, stride=1792)
        let h_sw = 576usize;
        let (_, gu_v) = make_lcg_f16(m * 2 * h_sw, 0x9C01, 2.0);
        let id_gu = ctx.dev.alloc_vram(gu_v.len() * 4)?;
        let id_sho = ctx.dev.alloc_vram(m * h_sw * 2)?;
        ctx.upload(id_gu, f32_slice_as_bytes(&gu_v))?;
        let k_swi = emit_swiglu_clamp_interleaved_f32_to_f16_sm70();
        let mut psw = Vec::with_capacity(28);
        push_u64(&mut psw, ctx.dev.buf(id_gu).gpu_va);
        push_u64(&mut psw, ctx.dev.buf(id_sho).gpu_va);
        push_u32(&mut psw, h_sw as u32); push_f32(&mut psw, 10.0); push_f32(&mut psw, -10.0);
        let _ = ctx.launch_k(&k_swi, ((h_sw + 255) / 256) as u32, m as u16, 1, &psw, 1)?;
        let mut b_sho = vec![0u8; m * h_sw * 2];
        ctx.download(id_sho, &mut b_sho)?;
        let g_sho = bytes_to_u16_vec(&b_sho);
        let mut err_swi = 0.0f32;
        for rm in 0..m {
            for c in 0..h_sw {
                let gv = gu_v[rm * 2 * h_sw + c].min(10.0);
                let uv = gu_v[rm * 2 * h_sw + h_sw + c].clamp(-10.0, 10.0);
                let rf = f16_to_f32(f32_to_f16((gv / (1.0 + (-gv).exp())) * uv));
                err_swi = err_swi.max((f16_to_f32(g_sho[rm * h_sw + c]) - rf).abs());
            }
        }

        let (d_rm, str_rm) = (512usize, 1792usize);
        let (_, x_rm) = make_lcg_f16(m * str_rm, 0x9D01, 0.5);
        let (w_rm_u16, _) = make_lcg_f16(d_rm, 0x9D02, 0.5);
        let id_xrm = ctx.dev.alloc_vram(x_rm.len() * 4)?;
        let id_wrm = ctx.dev.alloc_vram(d_rm * 2)?;
        let id_yrm = ctx.dev.alloc_vram(m * d_rm * 2)?;
        ctx.upload(id_xrm, f32_slice_as_bytes(&x_rm))?;
        ctx.upload(id_wrm, f16_slice_as_bytes(&w_rm_u16))?;
        let k_rms = emit_rmsnorm_strided_f32_to_f16_sm70();
        let mut prm = Vec::with_capacity(40);
        push_u64(&mut prm, ctx.dev.buf(id_xrm).gpu_va + (1280 * 4) as u64);
        push_u64(&mut prm, ctx.dev.buf(id_wrm).gpu_va);
        push_u64(&mut prm, ctx.dev.buf(id_yrm).gpu_va);
        push_u32(&mut prm, d_rm as u32); push_f32(&mut prm, 1.0 / (d_rm as f32)); push_f32(&mut prm, 1e-20);
        push_u32(&mut prm, str_rm as u32);
        let _ = ctx.launch_k(&k_rms, m as u32, 1, 1, &prm, 1)?;
        let mut b_yrm = vec![0u8; m * d_rm * 2];
        ctx.download(id_yrm, &mut b_yrm)?;
        let g_yrm = bytes_to_u16_vec(&b_yrm);
        let mut err_rms = 0.0f32;
        for rm in 0..m {
            let row = &x_rm[rm * str_rm + 1280..rm * str_rm + 1280 + d_rm];
            let ssq: f32 = row.iter().map(|&v| v * v).sum();
            let rstd = (ssq / (d_rm as f32) + 1e-20).sqrt().recip();
            for c in 0..d_rm {
                let rf = f16_to_f32(f32_to_f16(row[c] * rstd * bf16_to_f32(w_rm_u16[c])));
                err_rms = err_rms.max((f16_to_f32(g_yrm[rm * d_rm + c]) - rf).abs());
            }
        }
        println!(
            "  [PR9 VERIFY] Wave4 fused | sk_f16={err_f16:.2e}(20x={det_f16}) sk_bf16={err_bf16:.2e}(20x={det_bf16}) moe_red_bf16={err_mrb:.2e}(20x={det_mrb}) swiglu_int={err_swi:.2e} rms_str={err_rms:.2e}"
        );
        if det_f16 > 0 || det_bf16 > 0 || det_mrb > 0 || err_f16 > 1e-3 || err_bf16 > 1e-2 || err_mrb > 1e-2 || err_swi > 5e-3 || err_rms > 5e-3 {
            return Err(format!("PR9 Wave4 fused verify FAIL: f16={err_f16:e} bf16={err_bf16:e} mrb={err_mrb:e} swi={err_swi:e} rms={err_rms:e}"));
        }
    }

    // 13. [PR22 VERIFY] GPU Radix Top-512, 32h Exact-FP16 Indexer, Official 288B FP4 KV (encode + PRMT decode + MLA),
    //     plus Deep Research #2 (STREAM Copy HBM2), #3 (<=4 MiB L2 vs 32 MiB HBM2 BW), #4 (CPU vs GPU MXFP4 parity)!
    {
        // 13A. Bit-Exact `sass_topk512_f32_rows_sm70` (adversarial ties, -0.0/+0.0, all-equal, valid_j=0 & <512, 65K!)
        let k_tk = emit_topk512_f32_rows_sm70();
        let loc_len = 65_536usize;
        let m_rows = 6usize;
        let mut scores = vec![0.0f32; m_rows * loc_len];
        let mut st = 0x22_5120_C0DEu64;
        for ri in 0..m_rows {
            for j in 0..loc_len {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = match ri {
                    0 => (((st >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 20.0, // random signed FP32
                    1 => if j % 3 == 0 { 1.5f32 } else if j % 3 == 1 { -0.0f32 } else { 0.0f32 }, // heavy ties + -0.0/+0.0!
                    2 => 0.0f32, // ALL equal (`gt_total == 0, eq_take == 512`)!
                    3 => if j < 512 { 10.0f32 } else { -2.0f32 }, // exact Case A early-exit on Pass 0!
                    4 => ((j % 997) as f32 - 498.0) * 0.25, // periodic threshold ties
                    _ => if j % 17 == 0 { f32::from_bits(0x3F80_0000 + ((j & 7) as u32)) } else { -100.0 },
                };
                scores[ri * loc_len + j] = v;
            }
        }
        let id_sc = ctx.dev.alloc_vram(scores.len() * 4)?;
        let id_out = ctx.dev.alloc_vram(m_rows * 1024 * 4)?;
        ctx.upload(id_sc, f32_slice_as_bytes(&scores))?;

        for &(label, base_pos, ratio_sh, slot_sh, slot_add) in &[
            ("interleaved_tp4_r3", 262_140u32, 0u32, 2u32, 3u32),
            ("contiguous_wayB", 200_000u32, 0u32, 0u32, 131_072u32),
            ("fast_path_small_and_zero", 10u32, 1u32, 2u32, 3u32),
        ] {
            let mut pt = Vec::with_capacity(40);
            push_u64(&mut pt, ctx.dev.buf(id_sc).gpu_va);
            push_u64(&mut pt, ctx.dev.buf(id_out).gpu_va);
            push_u32(&mut pt, loc_len as u32);
            push_u32(&mut pt, base_pos);
            push_u32(&mut pt, ratio_sh);
            push_u32(&mut pt, slot_sh);
            push_u32(&mut pt, slot_add);
            push_u32(&mut pt, loc_len as u32);

            let mut first_b = Vec::new();
            let mut det_diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(&k_tk, m_rows as u32, 1, 1, &pt, 1)?;
                let mut ob = vec![0u8; m_rows * 1024 * 4];
                ctx.download(id_out, &mut ob)?;
                if run == 0 { first_b = ob; } else if ob != first_b { det_diffs += 1; }
            }
            let us_tk = ctx.launch_k(&k_tk, m_rows as u32, 1, 1, &pt, 10)?;
            let out_u32: Vec<u32> = first_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            for ri in 0..m_rows {
                let reach = ((base_pos as usize) + ri + 1) >> (ratio_sh as usize);
                let mut want: Vec<(u32, f32)> = Vec::new();
                for j in 0..loc_len {
                    let g = (j << (slot_sh as usize)) + (slot_add as usize);
                    if g < reach {
                        want.push((g as u32, scores[ri * loc_len + j]));
                    }
                }
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                want.truncate(512);
                want.sort_by_key(|&(g, _)| g);

                let mut got: Vec<(u32, f32)> = Vec::new();
                for k in 0..512 {
                    let gid = out_u32[ri * 1024 + 2 * k];
                    let sc = f32::from_bits(out_u32[ri * 1024 + 2 * k + 1]);
                    if gid != u32::MAX {
                        got.push((gid, sc));
                    } else if sc != f32::NEG_INFINITY {
                        return Err(format!("topk512 {label} ri={ri} bad pad score={sc}"));
                    }
                }
                got.sort_by_key(|&(g, _)| g);
                let exact = got.len() == want.len()
                    && got.iter().zip(want.iter()).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
                if !exact || det_diffs > 0 {
                    return Err(format!(
                        "topk512 {label} ri={ri} FAIL: got_len={} want_len={} det={det_diffs} got0={:?} want0={:?}",
                        got.len(), want.len(), got.first(), want.first()
                    ));
                }
            }
            println!(
                "  [PR22 VERIFY] topk512_f32_rows {label:<24} (M={m_rows} L={loc_len}) | EXACT=true | 20x={det_diffs} | {us_tk:6.1}us ({:.1}us/row)",
                us_tk / (m_rows as f64)
            );
        }

        // 13A-2. High-CTA M=512 L=192 LSU-saturation fast-path stress test (exact prefill batch[2] reproduction!)
        {
            let (m_s, l_s) = (512usize, 192usize);
            let mut sc_s = vec![0.0f32; m_s * l_s];
            let mut st_s = 0x512_0192u64;
            for v in &mut sc_s {
                st_s = st_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = (((st_s >> 40) as i32) - 8_388_608) as f32 * 1e-5;
            }
            let id_sc_s = ctx.dev.alloc_vram(sc_s.len() * 4)?;
            let id_out_s = ctx.dev.alloc_vram(m_s * 512 * 8)?;
            ctx.upload(id_sc_s, f32_slice_as_bytes(&sc_s))?;
            let mut p = Vec::with_capacity(40);
            push_u64(&mut p, ctx.dev.buf(id_sc_s).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_out_s).gpu_va);
            push_u32(&mut p, l_s as u32);
            push_u32(&mut p, 1024u32);
            push_u32(&mut p, 1u32);
            push_u32(&mut p, 2u32);
            push_u32(&mut p, 3u32);
            push_u32(&mut p, l_s as u32);
            let mut first_b = Vec::new();
            let mut det_diffs = 0usize;
            for it in 0..20 {
                let _ = ctx.launch_k(&k_tk, m_s as u32, 1, 1, &p, 1)?;
                let mut rb = vec![0u8; m_s * 512 * 8];
                ctx.download(id_out_s, &mut rb)?;
                if it == 0 { first_b = rb; } else if rb != first_b { det_diffs += 1; }
            }
            let out_u32: Vec<u32> = first_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            for ri in 0..m_s {
                let reach = (1024 + ri + 1) >> 1;
                let valid_j = if reach > 3 { (((reach - 4) >> 2) + 1).min(l_s) } else { 0 };
                for j in 0..512 {
                    let gid = out_u32[ri * 1024 + 2 * j];
                    let sc = f32::from_bits(out_u32[ri * 1024 + 2 * j + 1]);
                    if j < valid_j {
                        let exp_g = (j * 4 + 3) as u32;
                        let exp_s = sc_s[ri * l_s + j];
                        if gid != exp_g || sc.to_bits() != exp_s.to_bits() {
                            return Err(format!("topk512 M=512 L=192 ri={ri} j={j} mismatch"));
                        }
                    } else if gid != u32::MAX || sc != f32::NEG_INFINITY {
                        return Err(format!("topk512 M=512 L=192 ri={ri} j={j} bad pad"));
                    }
                }
            }
            if det_diffs > 0 {
                return Err(format!("topk512 M=512 L=192 det_diffs={det_diffs}"));
            }
            println!("  [PR22 VERIFY] topk512_f32_rows fast_M512_L192_r3        (M=512 L=192) | EXACT=true | 20x=0");
        }

        // 13B. Verify `indexer_fp16_hmma_32h` (`M=13, H=32, clen=317`, exact vs scalar `indexer_score` + `20x=0`!)
        {
            let (m_i, h_i, clen_i) = (13usize, 32usize, 317usize);
            let (q_f16, _) = make_lcg_f16(m_i * h_i * 128, 0x2232, 0.25);
            let (k_f16, _) = make_lcg_f16(clen_i * 128, 0x2233, 0.25);
            let w_f32: Vec<f32> = (0..m_i * h_i).map(|i| 0.04 + ((i % 11) as f32) * 0.02).collect();
            let id_q = ctx.dev.alloc_vram(q_f16.len() * 2)?;
            let id_k = ctx.dev.alloc_vram(k_f16.len() * 2)?;
            let id_w = ctx.dev.alloc_vram(w_f32.len() * 4)?;
            let id_o1 = ctx.dev.alloc_vram(m_i * clen_i * 4)?;
            let id_o2 = ctx.dev.alloc_vram(m_i * clen_i * 4)?;
            ctx.upload(id_q, f16_slice_as_bytes(&q_f16))?;
            ctx.upload(id_k, f16_slice_as_bytes(&k_f16))?;
            ctx.upload(id_w, f32_slice_as_bytes(&w_f32))?;
            let k_ref = emit_indexer_score_sm70();
            let k_h32 = emit_indexer_score_fp16_hmma_32h_sm70();
            let mut p1 = Vec::with_capacity(40);
            push_u64(&mut p1, ctx.dev.buf(id_q).gpu_va); push_u64(&mut p1, ctx.dev.buf(id_k).gpu_va);
            push_u64(&mut p1, ctx.dev.buf(id_w).gpu_va); push_u64(&mut p1, ctx.dev.buf(id_o1).gpu_va);
            push_u32(&mut p1, h_i as u32); push_u32(&mut p1, clen_i as u32);
            let us1 = ctx.launch_k(&k_ref, ((clen_i + 7) / 8) as u32, m_i as u16, 1, &p1, 5)?;
            let mut p2 = Vec::with_capacity(36);
            push_u64(&mut p2, ctx.dev.buf(id_q).gpu_va); push_u64(&mut p2, ctx.dev.buf(id_k).gpu_va);
            push_u64(&mut p2, ctx.dev.buf(id_w).gpu_va); push_u64(&mut p2, ctx.dev.buf(id_o2).gpu_va);
            push_u32(&mut p2, clen_i as u32);
            let mut first = Vec::new();
            let mut det = 0usize;
            for r in 0..20 {
                let _ = ctx.launch_k(&k_h32, ((clen_i + 63) / 64) as u32, m_i as u16, 1, &p2, 1)?;
                let mut b2 = vec![0u8; m_i * clen_i * 4];
                ctx.download(id_o2, &mut b2)?;
                if r == 0 { first = b2; } else if b2 != first { det += 1; }
            }
            let us2 = ctx.launch_k(&k_h32, ((clen_i + 63) / 64) as u32, m_i as u16, 1, &p2, 10)?;
            let mut b1 = vec![0u8; m_i * clen_i * 4];
            ctx.download(id_o1, &mut b1)?;
            let v1 = bytes_to_f32_vec(&b1);
            let v2 = bytes_to_f32_vec(&first);
            let num: f64 = v1.iter().zip(v2.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = v1.iter().map(|&a| (a as f64).powi(2)).sum();
            let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
            println!(
                "  [PR22 VERIFY] indexer_fp16_hmma_32h (M={m_i} H=32 L={clen_i}) | rel={rel:.2e} | 20x={det} | scalar={us1:.1}us vs hmma32={us2:.1}us ({:.1}x!)",
                us1 / us2
            );
            if rel > 5e-3 || det > 0 || rel.is_nan() {
                return Err(format!("indexer_fp16_hmma_32h FAIL: rel={rel:e} det={det}"));
            }
        }

        // 13C. Official `288 B/slot` (`E2M1 + E4M3FN/16`) In-VRAM Quantizers + PRMT In-Register FlashMLA Kernels!
        {
            let n_sl = 64usize;
            let (mut kv_f16, _) = make_lcg_f16(n_sl * 512, 0x22F4, 2.5);
            // Inject subnormal-scale block (`amax ~ 0.02`, s_raw ~ 0.0033 < 2^-6) + zero block + outlier block!
            for c in 0..16 { kv_f16[c] = f32_to_f16((c as f32 - 7.5) * 0.0025); }
            for c in 16..32 { kv_f16[c] = 0; }
            for c in 32..48 { kv_f16[c] = f32_to_f16((c as f32 - 39.5) * 40.0); }
            let (ik_f16, _) = make_lcg_f16(n_sl * 128, 0x22F5, 1.8);

            let id_kv_src = ctx.dev.alloc_vram(kv_f16.len() * 2)?;
            let id_kv_q = ctx.dev.alloc_vram(n_sl * 256)?;
            let id_kv_s = ctx.dev.alloc_vram(n_sl * 32)?;
            let id_ik_src = ctx.dev.alloc_vram(ik_f16.len() * 2)?;
            let id_ik_w = ctx.dev.alloc_vram(n_sl * 64)?;
            let id_ik_s = ctx.dev.alloc_vram(n_sl * 4)?;
            ctx.upload(id_kv_src, f16_slice_as_bytes(&kv_f16))?;
            ctx.upload(id_ik_src, f16_slice_as_bytes(&ik_f16))?;

            let k_qkv = emit_fp16_to_fp4_e4m3_kv_sm70();
            let mut pk = Vec::with_capacity(32);
            push_u64(&mut pk, ctx.dev.buf(id_kv_src).gpu_va);
            push_u64(&mut pk, ctx.dev.buf(id_kv_q).gpu_va);
            push_u64(&mut pk, ctx.dev.buf(id_kv_s).gpu_va);
            push_u32(&mut pk, n_sl as u32);
            let us_qkv = ctx.launch_k(&k_qkv, ((n_sl + 7) / 8) as u32, 1, 1, &pk, 10)?;

            let mut got_q = vec![0u8; n_sl * 256];
            let mut got_s = vec![0u8; n_sl * 32];
            ctx.download(id_kv_q, &mut got_q)?;
            ctx.download(id_kv_s, &mut got_s)?;
            let mut ref_q = vec![0u8; n_sl * 256];
            let mut ref_s = vec![0u8; n_sl * 32];
            let mut dec_ref_f16 = vec![0u16; n_sl * 512];
            for sl in 0..n_sl {
                quantize_kv_fp4_e4m3_from_f16(
                    &kv_f16[sl * 512..(sl + 1) * 512],
                    &mut ref_q[sl * 256..(sl + 1) * 256],
                    &mut ref_s[sl * 32..(sl + 1) * 32],
                );
                dequantize_kv_fp4_e4m3_to_f16(
                    &ref_q[sl * 256..(sl + 1) * 256],
                    &ref_s[sl * 32..(sl + 1) * 32],
                    &mut dec_ref_f16[sl * 512..(sl + 1) * 512],
                );
            }
            let s_diffs = got_s.iter().zip(ref_s.iter()).filter(|(a, b)| a != b).count();
            let q_diffs = got_q.iter().zip(ref_q.iter()).filter(|(a, b)| a != b).count();
            println!("  [PR22 VERIFY] fp16_to_fp4_e4m3_kv (N={n_sl}) | s_diffs={s_diffs} q_diffs={q_diffs} | {us_qkv:.1}us");
            if s_diffs > 0 || q_diffs > 0 {
                return Err(format!("fp16_to_fp4_e4m3_kv FAIL: s_diffs={s_diffs} q_diffs={q_diffs}"));
            }

            // Test sharded `fp16_to_mxfp4_ik` (`cpos_base=10, tp=4 (shift=2, mask=3), rank=2`)
            let k_qik = emit_fp16_to_mxfp4_ik_sm70();
            let mut pi = Vec::with_capacity(44);
            push_u64(&mut pi, ctx.dev.buf(id_ik_src).gpu_va);
            push_u64(&mut pi, ctx.dev.buf(id_ik_w).gpu_va);
            push_u64(&mut pi, ctx.dev.buf(id_ik_s).gpu_va);
            push_u32(&mut pi, n_sl as u32);
            push_u32(&mut pi, 10); // cpos_base
            push_u32(&mut pi, 2);  // tp_shift (tp=4)
            push_u32(&mut pi, 3);  // tp_mask
            push_u32(&mut pi, 2);  // rank=2
            let us_qik = ctx.launch_k(&k_qik, ((n_sl + 63) / 64) as u32, 1, 1, &pi, 10)?;
            let mut got_ik_w = vec![0u8; n_sl * 64];
            let mut got_ik_s = vec![0u8; n_sl * 4];
            ctx.download(id_ik_w, &mut got_ik_w)?;
            ctx.download(id_ik_s, &mut got_ik_s)?;
            let mut ik_s_diffs = 0usize;
            let mut ik_w_diffs = 0usize;
            for i in 0..n_sl {
                let cpos = 10 + i;
                if (cpos & 3) == 2 {
                    let loc_j = cpos >> 2;
                    let src_arr: &[u16; 128] = (&ik_f16[i * 128..(i + 1) * 128]).try_into().unwrap();
                    let mut rw = [0u8; 64];
                    let mut rs = [0u8; 4];
                    quantize_mxfp4_128_from_f16(src_arr, &mut rw, &mut rs);
                    ik_s_diffs += got_ik_s[loc_j * 4..(loc_j + 1) * 4].iter().zip(rs.iter()).filter(|(a, b)| a != b).count();
                    ik_w_diffs += got_ik_w[loc_j * 64..(loc_j + 1) * 64].iter().zip(rw.iter()).filter(|(a, b)| a != b).count();
                }
            }
            println!("  [PR22 VERIFY] fp16_to_mxfp4_ik (N={n_sl} tp=4 r=2) | s_diffs={ik_s_diffs} w_diffs={ik_w_diffs} | {us_qik:.1}us");
            if ik_s_diffs > 0 || ik_w_diffs > 0 {
                return Err(format!("fp16_to_mxfp4_ik FAIL: s_diffs={ik_s_diffs} w_diffs={ik_w_diffs}"));
            }

            // Verify ALL 4 Bank-1 FP4 FlashMLA kernels (`mla_dir_fp4`, `mla_split_fp4`, `mla_prefill_hmma_fp4`, `mla_split_hmma_fp4`)
            // on mixed Bank-0 FP16 (slots 0..16) + Bank-1 FP4 (slots 1024..1024+64) + masked `-1` slots!
            let (m_a, h_a, topk_a) = (4usize, 16usize, 80usize);
            let (q_a, _) = make_lcg_f16(m_a * h_a * 512, 0x22A1, 0.25);
            let (win_kv, _) = make_lcg_f16(32 * 512, 0x22A2, 0.5);
            let sink_a: Vec<f32> = (0..h_a).map(|i| -0.5 + (i as f32) * 0.1).collect();
            let mut topk_a_v = vec![-1i32; m_a * topk_a];
            for mi in 0..m_a {
                for j in 0..16 { topk_a_v[mi * topk_a + j] = (j + mi) as i32; } // Bank 0 FP16
                for j in 0..n_sl.min(topk_a - 16) {
                    if j % 11 != 9 {
                        topk_a_v[mi * topk_a + 16 + j] = (1024 + j) as i32; // Bank 1 FP4!
                    }
                }
            }
            let id_qa = ctx.dev.alloc_vram(q_a.len() * 2)?;
            let id_win = ctx.dev.alloc_vram(win_kv.len() * 2)?;
            let id_dec_kv = ctx.dev.alloc_vram(dec_ref_f16.len() * 2)?;
            let id_sk = ctx.dev.alloc_vram(sink_a.len() * 4)?;
            let id_tk = ctx.dev.alloc_vram(topk_a_v.len() * 4)?;
            let id_o_ref = ctx.dev.alloc_vram(m_a * h_a * 512 * 2)?;
            let id_o_fp4 = ctx.dev.alloc_vram(m_a * h_a * 512 * 2)?;
            let id_opart = ctx.dev.alloc_vram(4 * m_a * h_a * 512 * 4)?;
            let id_ml = ctx.dev.alloc_vram(4 * m_a * h_a * 2 * 4)?;
            ctx.upload(id_qa, f16_slice_as_bytes(&q_a))?;
            ctx.upload(id_win, f16_slice_as_bytes(&win_kv))?;
            ctx.upload(id_dec_kv, f16_slice_as_bytes(&dec_ref_f16))?;
            ctx.upload(id_sk, f32_slice_as_bytes(&sink_a))?;
            ctx.upload(id_tk, unsafe { std::slice::from_raw_parts(topk_a_v.as_ptr() as *const u8, topk_a_v.len() * 4) })?;

            let sc_a = (512.0f32).powf(-0.5);
            let k_ref_h = emit_mla_prefill_hmma_sm70();
            let mut pr = Vec::with_capacity(80);
            push_u64(&mut pr, ctx.dev.buf(id_qa).gpu_va); push_u64(&mut pr, ctx.dev.buf(id_win).gpu_va);
            push_u64(&mut pr, ctx.dev.buf(id_o_ref).gpu_va); push_u64(&mut pr, ctx.dev.buf(id_sk).gpu_va);
            push_u64(&mut pr, ctx.dev.buf(id_tk).gpu_va); push_u64(&mut pr, 0);
            push_u32(&mut pr, h_a as u32); push_u32(&mut pr, topk_a as u32); push_f32(&mut pr, sc_a);
            push_u32(&mut pr, m_a as u32); push_u32(&mut pr, topk_a as u32); push_u32(&mut pr, 1024);
            push_u64(&mut pr, ctx.dev.buf(id_dec_kv).gpu_va);
            let _ = ctx.launch_k(&k_ref_h, m_a as u32, 1, 1, &pr, 1)?;
            let mut b_ref = vec![0u8; m_a * h_a * 512 * 2];
            ctx.download(id_o_ref, &mut b_ref)?;
            let o_ref: Vec<f32> = bytes_to_u16_vec(&b_ref).into_iter().map(f16_to_f32).collect();

            let k_mrg = emit_mla_split_merge_sm70();
            let mut p_mrg = Vec::with_capacity(44);
            push_u64(&mut p_mrg, ctx.dev.buf(id_opart).gpu_va); push_u64(&mut p_mrg, ctx.dev.buf(id_ml).gpu_va);
            push_u64(&mut p_mrg, ctx.dev.buf(id_sk).gpu_va); push_u64(&mut p_mrg, ctx.dev.buf(id_o_fp4).gpu_va);
            push_u32(&mut p_mrg, m_a as u32); push_u32(&mut p_mrg, h_a as u32); push_u32(&mut p_mrg, 2);

            for &(name, split, hmma) in &[
                ("mla_dir_fp4", false, false),
                ("mla_split_fp4", true, false),
                ("mla_prefill_hmma_fp4", false, true),
                ("mla_split_hmma_fp4", true, true),
            ] {
                let kk = match (split, hmma) {
                    (false, false) => emit_mla_sparse_attn_fp4_sm70(false),
                    (true, false) => emit_mla_sparse_attn_fp4_sm70(true),
                    (false, true) => emit_mla_prefill_hmma_fp4_sm70(),
                    (true, true) => emit_mla_split_hmma_fp4_sm70(),
                };
                let kv_ps = if split { 48u32 } else { topk_a as u32 };
                let mut pf = Vec::with_capacity(88);
                push_u64(&mut pf, ctx.dev.buf(id_qa).gpu_va); push_u64(&mut pf, ctx.dev.buf(id_win).gpu_va);
                push_u64(&mut pf, if split { ctx.dev.buf(id_opart).gpu_va } else { ctx.dev.buf(id_o_fp4).gpu_va });
                push_u64(&mut pf, ctx.dev.buf(id_sk).gpu_va); push_u64(&mut pf, ctx.dev.buf(id_tk).gpu_va);
                push_u64(&mut pf, if split { ctx.dev.buf(id_ml).gpu_va } else { 0 });
                push_u32(&mut pf, h_a as u32); push_u32(&mut pf, topk_a as u32); push_f32(&mut pf, sc_a);
                push_u32(&mut pf, m_a as u32); push_u32(&mut pf, kv_ps); push_u32(&mut pf, 1024);
                push_u64(&mut pf, ctx.dev.buf(id_kv_q).gpu_va);
                push_u64(&mut pf, ctx.dev.buf(id_kv_s).gpu_va);

                let gy = if hmma { 1u16 } else { (h_a / 8) as u16 };
                let gz = if split { 2u16 } else { 1u16 };
                let mut first = Vec::new();
                let mut det = 0usize;
                for run in 0..20 {
                    let _ = ctx.launch_k(&kk, m_a as u32, gy, gz, &pf, 1)?;
                    if split {
                        let _ = ctx.launch_k(&k_mrg, m_a as u32, h_a as u16, 1, &p_mrg, 1)?;
                    }
                    let mut bo = vec![0u8; m_a * h_a * 512 * 2];
                    ctx.download(id_o_fp4, &mut bo)?;
                    if run == 0 { first = bo; } else if bo != first { det += 1; }
                }
                let o_got: Vec<f32> = bytes_to_u16_vec(&first).into_iter().map(f16_to_f32).collect();
                let num: f64 = o_ref.iter().zip(o_got.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
                let den: f64 = o_ref.iter().map(|&a| (a as f64).powi(2)).sum();
                let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
                println!("  [PR22 VERIFY] {name:<22} (Bank0=FP16 + Bank1=288B FP4) | rel={rel:.2e} | 20x={det}");
                if det > 0 || rel > 3e-3 || rel.is_nan() {
                    return Err(format!("{name} FAIL: det={det} rel={rel:e}"));
                }
            }
        }

        // 13D. Deep Research #2 & #3: Raw STREAM Copy HBM2 BW (`64 MiB`) + `<=4 MiB` L2-Resident vs `32 MiB` HBM2 FP8 GEMV BW!
        {
            let k_cp = emit_copy_f32_vec4_sm70();
            let sz_stream = 64usize * 1024 * 1024;
            let id_sa = ctx.dev.alloc_vram(sz_stream)?;
            let id_sb = ctx.dev.alloc_vram(sz_stream)?;
            let n_v4 = (sz_stream / 16) as u32;
            let mut pcp = Vec::with_capacity(20);
            push_u64(&mut pcp, ctx.dev.buf(id_sa).gpu_va);
            push_u64(&mut pcp, ctx.dev.buf(id_sb).gpu_va);
            push_u32(&mut pcp, n_v4);
            let _ = ctx.launch_k(&k_cp, (n_v4 + 255) / 256, 1, 1, &pcp, 5)?;
            let us_st = ctx.launch_k(&k_cp, (n_v4 + 255) / 256, 1, 1, &pcp, 30)?;
            let stream_gbs = (2.0 * sz_stream as f64) / (us_st * 1e-6) / 1e9;

            let k_f8_m1 = emit_fp8_gemv_sm70(1);
            let k_f8_m6 = emit_fp8_gemv_sm70(6);
            let id_lx = ctx.dev.alloc_vram(6 * 5120 * 2)?;
            let id_lw = ctx.dev.alloc_vram(32 * 1024 * 1024)?;
            let id_ls = ctx.dev.alloc_vram(1024 * 1024)?;
            let id_ly = ctx.dev.alloc_vram(6 * 8192 * 4)?;
            let mut run_f8 = |k_f8: &GeneratedKernel, n: u32, k: u32| -> Result<(f64, f64), String> {
                let mut p = Vec::with_capacity(48);
                push_u64(&mut p, ctx.dev.buf(id_lx).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_lw).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_ls).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_ly).gpu_va);
                push_u32(&mut p, n); push_u32(&mut p, k); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
                let _ = ctx.launch_k(k_f8, n / 4, 1, 1, &p, 5)?;
                let us = ctx.launch_k(k_f8, n / 4, 1, 1, &p, 30)?;
                let bytes = (n as f64) * (k as f64) * (1.0 + 1.0 / 1024.0);
                Ok((us, bytes / (us * 1e-6) / 1e9))
            };
            let (us_l2_1, gb_l2_1) = run_f8(&k_f8_m1, 1024, 2048)?;  // 2.0 MiB <= 6 MiB L2!
            let (us_hb_1, gb_hb_1) = run_f8(&k_f8_m1, 6144, 5120)?;  // 30.0 MiB HBM2!
            let (us_l2_6, gb_l2_6) = run_f8(&k_f8_m6, 1024, 2048)?;
            let (us_hb_6, gb_hb_6) = run_f8(&k_f8_m6, 6144, 5120)?;
            println!(
                "  [DR #2/#3 DIAG] STREAM-Copy 64MiB={stream_gbs:.1} GB/s ({us_st:.1}us) | FP8 M=1 L2(2MiB)={gb_l2_1:.0} GB/s ({us_l2_1:.1}us) vs HBM(30MiB)={gb_hb_1:.0} GB/s ({us_hb_1:.1}us) | M=6 L2={gb_l2_6:.0} vs HBM={gb_hb_6:.0} GB/s ({us_l2_6:.1}/{us_hb_6:.1}us)"
            );
        }

        // 13E. Deep Research #4: CPU AVX-512 vs Volta GPU MXFP4 Expert Parity Audit (`M=1` & `M=6`, `N=2304, K=5120`)!
        //      Audits BOTH real DS4 weight scales (`e ∈ {120, 121}`) AND wide synthetic stress scales (`e ∈ 123..131`)!
        {
            use dyalith_cpu::cpu_moe_avx512::{CpuExpertJob, SharedCpuMoePool};
            let (n_e, k_e) = (2304usize, 5120usize);
            let (x_f16, _) = make_lcg_f16(6 * k_e, 0x4444, 0.15);
            let (w1, s1_wide) = make_mxfp4_data(n_e, k_e, 0x4445);
            let (w3, s3_wide) = make_mxfp4_data(n_e, k_e, 0x4446);
            let (w2, s2_wide) = make_mxfp4_data(k_e, n_e, 0x4447);
            // Real DeepSeek-V4.1-Flash MXFP4 scale distribution (`99.48%` in `{120, 121}`!)
            let to_real_sc = |src: &[u8]| -> Vec<u8> { src.iter().map(|&b| 120u8 + (b & 1)).collect() };
            let s1_real = to_real_sc(&s1_wide);
            let s3_real = to_real_sc(&s3_wide);
            let s2_real = to_real_sc(&s2_wide);

            let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
            let id_w1 = ctx.dev.alloc_vram(w1.len())?; let id_s1 = ctx.dev.alloc_vram(s1_wide.len())?;
            let id_w3 = ctx.dev.alloc_vram(w3.len())?; let id_s3 = ctx.dev.alloc_vram(s3_wide.len())?;
            let id_w2 = ctx.dev.alloc_vram(w2.len())?; let id_s2 = ctx.dev.alloc_vram(s2_wide.len())?;
            let id_h = ctx.dev.alloc_vram(6 * n_e * 2)?;
            let id_y = ctx.dev.alloc_vram(6 * k_e * 4)?;
            let id_eids = ctx.dev.alloc_vram(6 * 4)?;
            let id_rw = ctx.dev.alloc_vram(6 * 4)?;
            ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
            ctx.upload(id_w1, &w1)?; ctx.upload(id_w3, &w3)?; ctx.upload(id_w2, &w2)?;
            let eids_z = vec![0u32; 6];
            let rws_v: Vec<f32> = vec![0.42, 0.31, 0.55, 0.28, 0.61, 0.37];
            ctx.upload(id_eids, u32_slice_as_bytes(&eids_z))?;
            ctx.upload(id_rw, f32_slice_as_bytes(&rws_v))?;

            let pool = SharedCpuMoePool::new(1);
            for &(dist_lbl, s1, s3, s2, max_rel_gate) in &[
                ("real-e120..121", &s1_real[..], &s3_real[..], &s2_real[..], 2e-3f32),
                ("wide-e123..131", &s1_wide[..], &s3_wide[..], &s2_wide[..], 1.5e-2f32),
            ] {
                ctx.upload(id_s1, s1)?; ctx.upload(id_s3, s3)?; ctx.upload(id_s2, s2)?;
                for &m_p in &[1usize, 6usize] {
                    let mut p_sw = Vec::with_capacity(80);
                    push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
                    push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
                    push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
                    push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_eids).gpu_va);
                    push_u32(&mut p_sw, n_e as u32); push_u32(&mut p_sw, k_e as u32);
                    push_u32(&mut p_sw, w1.len() as u32); push_u32(&mut p_sw, s1.len() as u32);
                    push_f32(&mut p_sw, 10.0); push_f32(&mut p_sw, -10.0);
                    let mut p_dn = Vec::with_capacity(68);
                    push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
                    push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
                    push_u64(&mut p_dn, ctx.dev.buf(id_y).gpu_va);
                    push_u64(&mut p_dn, ctx.dev.buf(id_eids).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_rw).gpu_va);
                    push_u32(&mut p_dn, k_e as u32); push_u32(&mut p_dn, n_e as u32);
                    push_u32(&mut p_dn, w2.len() as u32); push_u32(&mut p_dn, s2.len() as u32);
                    push_u32(&mut p_dn, 1);

                    let k_sw = emit_mxfp4_moe_swiglu_gemv_sm70(m_p as u32);
                    let k_dn = emit_mxfp4_moe_down_gemv_sm70(m_p as u32);
                    let _ = ctx.launch_k(&k_sw, (n_e / 4) as u32, 1, 1, &p_sw, 1)?;
                    let _ = ctx.launch_k(&k_dn, (k_e / 4) as u32, 1, 1, &p_dn, 1)?;
                    let mut yb = vec![0u8; m_p * k_e * 4];
                    ctx.download(id_y, &mut yb)?;
                    let y_gpu = bytes_to_f32_vec(&yb);

                    let occs: Vec<(usize, f32)> = (0..m_p).map(|ti| (ti, rws_v[ti])).collect();
                    let job = CpuExpertJob { w1: &w1, s1, w3: &w3, s3, w2: &w2, s2, occs };
                    let mut y_cpu = vec![0.0f32; m_p * k_e];
                    pool.exec_cold_experts_dims(0, k_e, n_e, m_p, &x_f16[..m_p * k_e], &[job], &mut y_cpu);

                    let max_abs = y_gpu.iter().zip(y_cpu.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let num: f64 = y_gpu.iter().zip(y_cpu.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = y_gpu.iter().map(|&a| (a as f64).powi(2)).sum();
                    let rel_l2 = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
                    let bf16_exact = y_gpu.iter().zip(y_cpu.iter()).filter(|(&a, &b)| (a.to_bits() >> 16) == (b.to_bits() >> 16)).count();
                    println!(
                        "  [DR #4 PARITY] MXFP4 GPU vs CPU ({dist_lbl}) M={m_p} | rel_l2={rel_l2:.2e} max_abs={max_abs:.2e} | bf16_exact={:.2}% ({bf16_exact}/{})",
                        100.0 * (bf16_exact as f64) / ((m_p * k_e) as f64),
                        m_p * k_e
                    );
                    if rel_l2 > max_rel_gate || rel_l2.is_nan() {
                        return Err(format!("DR #4 CPU vs GPU MXFP4 ({dist_lbl}) M={m_p} FAIL: rel_l2={rel_l2:e}"));
                    }
                }
            }
        }
    }

    // ========================================================================
    // 14. PR #23 SILICON VERIFICATION: Fasi–Higham `HMMA.884` Probe + Exact Associative MoE (`CPU == GPU` & `M`-Invariant!)
    // ========================================================================
    {
        // 14A. Fasi–Higham–Mikaitis–Pranesh (`PeerJ CS 7:e330`) direct `sm_70` SASS probe on live GPU!
        let k_fh = emit_hmma884_fasi_higham_probe_sm70();
        let k_max = 5120usize;
        let id_a = ctx.dev.alloc_vram(16 * k_max * 2)?;
        let id_b = ctx.dev.alloc_vram(16 * k_max * 2)?;
        let id_c = ctx.dev.alloc_vram(16 * 16 * 4)?;
        let id_df = ctx.dev.alloc_vram(16 * 16 * 4)?;
        let id_di = ctx.dev.alloc_vram(16 * 16 * 4)?;

        let run_fh = |ctx: &mut BenchCtx, a16: &[u16], b16: &[u16], c32: &[f32], k_iters: u32, s_chunks: u32| -> Result<(Vec<f32>, Vec<i32>), String> {
            let k_tot = k_iters * 4 * s_chunks;
            ctx.upload(id_a, f16_slice_as_bytes(a16))?;
            ctx.upload(id_b, f16_slice_as_bytes(b16))?;
            ctx.upload(id_c, f32_slice_as_bytes(c32))?;
            let mut p = Vec::with_capacity(52);
            push_u64(&mut p, ctx.dev.buf(id_a).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_b).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_c).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_df).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_di).gpu_va);
            push_u32(&mut p, k_iters);
            push_u32(&mut p, s_chunks);
            push_u32(&mut p, k_tot);
            let _ = ctx.launch_k(&k_fh, 1, 1, 1, &p, 1)?;
            let mut bf = vec![0u8; 256 * 4];
            let mut bi = vec![0u8; 256 * 4];
            ctx.download(id_df, &mut bf)?;
            ctx.download(id_di, &mut bi)?;
            let df = bytes_to_f32_vec(&bf);
            let di: Vec<i32> = bi.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Ok((df, di))
        };

        // 14A-1: Single K=4 tile — verify RZ + 0 guard bits (`2^24 + 1 -> 2^24`), exact `2^24 - 1 + 1 -> 2^24`, and subnormal `2^-15 * 2^15 -> 1.0`!
        let mut a4 = vec![0u16; 16 * 4];
        let mut b4 = vec![0u16; 16 * 4];
        let mut c4 = vec![0.0f32; 256];
        // Row 0: a=[1,0,0,0], b=[1,0,0,0], c=2^24 -> RZ/0-guard gives 2^24; c=2^24-1 -> exact 2^24!
        a4[0] = f32_to_f16(1.0);
        b4[0] = f32_to_f16(1.0);
        b4[4] = f32_to_f16(1.0);
        c4[0] = 16_777_216.0f32; // 2^24
        c4[1] = 16_777_215.0f32; // 2^24 - 1
        // Row 2: FP16 subnormal `0x0200` (2^-15) * `0x7800` (2^15 = 32768.0) -> exact 1.0!
        a4[2 * 4] = 0x0200u16;
        b4[2 * 4] = 0x7800u16;
        let (df1, _) = run_fh(&mut ctx, &a4, &b4, &c4, 1, 1)?;
        let rz_0guard_ok = df1[0].to_bits() == 16_777_216.0f32.to_bits();
        let exact_2p24_ok = df1[1].to_bits() == 16_777_216.0f32.to_bits();
        let subnorm_ok = df1[2 * 16 + 2].to_bits() == 1.0f32.to_bits();
        if !rz_0guard_ok || !exact_2p24_ok || !subnorm_ok {
            return Err(format!(
                "14A-1 Fasi-Higham probe FAIL: 2^24+1={} (exp 16777216), 2^24-1+1={} (exp 16777216), subnorm={} (exp 1.0)",
                df1[0], df1[1], df1[2 * 16 + 2]
            ));
        }

        // 14A-2: Full `K = 5120` (`S = 16` chunks × `K_acc = 320` = `80` `K=4` iters) adversarial exact integer bound!
        // Row 0 × Col 0: all +2048 * +24 -> per chunk = 15,728,640 <= 2^24 -> 16 chunks = +251,658,240 EXACT!
        // Row 1 × Col 1: alternating signs + random bounded `[-2048, +2048] × [-24, +24]` across ALL 256 entries!
        let mut a5k = vec![0u16; 16 * 5120];
        let mut b5k = vec![0u16; 16 * 5120];
        let mut a_int = vec![0i32; 16 * 5120];
        let mut b_int = vec![0i32; 16 * 5120];
        let mut st_fh = 0xFA51_4164u64;
        for r in 0..16 {
            for k in 0..5120 {
                let (av, bv) = if r == 0 {
                    (2048i32, 24i32)
                } else if r == 1 {
                    (if (k & 1) == 0 { 2048 } else { -2048 }, if (k % 3) == 0 { -24 } else { 24 })
                } else {
                    st_fh = st_fh.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let a_v = (((st_fh >> 48) as i32) % 4097) - 2048;
                    st_fh = st_fh.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let b_v = (((st_fh >> 48) as i32) % 49) - 24;
                    (a_v, b_v)
                };
                a_int[r * 5120 + k] = av;
                b_int[r * 5120 + k] = bv;
                a5k[r * 5120 + k] = f32_to_f16(av as f32);
                b5k[r * 5120 + k] = f32_to_f16(bv as f32);
            }
        }
        let c_zero = vec![0.0f32; 256];
        let (df5k, di5k) = run_fh(&mut ctx, &a5k, &b5k, &c_zero, 80, 16)?;
        let mut fh_mismatches = 0usize;
        for r in 0..16 {
            for c in 0..16 {
                let exp: i32 = (0..5120).map(|k| a_int[r * 5120 + k] * b_int[c * 5120 + k]).sum();
                if di5k[r * 16 + c] != exp {
                    fh_mismatches += 1;
                }
            }
        }
        if fh_mismatches > 0 || di5k[0] != 251_658_240 || df5k[0] != 15_728_640.0 {
            return Err(format!(
                "14A-2 Fasi-Higham K=5120 FAIL: mismatches={fh_mismatches}, di[0]={} (exp 251658240), last_chunk={} (exp 15728640)",
                di5k[0], df5k[0]
            ));
        }
        println!(
            "  [PR23 FASI-HIGHAM] sm_70 HMMA.884 silicon proof: RZ/0-guard=OK, subnorm=OK, K_acc=320 (15,728,640) × S=16 (251,658,240) | 256/256 EXACT (0 err)!"
        );

        // 14B. End-to-End PR #23 Exact Associative MXFP4 MoE (`GPU == CPU` BIT-FOR-BIT, `M=1/4/8/16` BIT-EXACT, `BinnedAcc32` BIT-EXACT!)
        let (k_e, n_e) = (5120usize, 2304usize);
        let max_m = 16usize;
        let mut x16_all = vec![0u16; max_m * k_e];
        let mut w1 = vec![0u8; n_e * (k_e / 2)];
        let mut s1 = vec![120u8; n_e * (k_e / 32)];
        let mut w3 = vec![0u8; n_e * (k_e / 2)];
        let mut s3 = vec![120u8; n_e * (k_e / 32)];
        let mut w2 = vec![0u8; k_e * (n_e / 2)];
        let mut s2 = vec![120u8; k_e * (n_e / 32)];
        let mut st_e = 0x23_B17E_0001u64;
        let mut rng_u64 = || -> u64 {
            st_e = st_e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st_e
        };
        for mi in 0..max_m {
            for k in 0..k_e {
                let val = if mi == 0 && k % 173 == 0 {
                    // Tiny subnormal / sparse activation tail (`2^-20`)!
                    2.0f32.powi(-20) * if (k & 1) == 0 { 1.0 } else { -1.0 }
                } else if mi == 1 {
                    // Adversarial large magnitude near Fasi-Higham boundary
                    if (k % 5) == 0 { -128.0 } else { 128.0 }
                } else {
                    (((rng_u64() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0
                };
                x16_all[mi * k_e + k] = f32_to_f16(val);
            }
        }
        for b in &mut w1 { *b = (rng_u64() >> 56) as u8; }
        for b in &mut w3 { *b = (rng_u64() >> 56) as u8; }
        for b in &mut w2 { *b = (rng_u64() >> 56) as u8; }
        // Inject realistic 99.8% {120,121} + 0.2% rare {114, 115, 119, 122, 125} across W1, W3, W2!
        for arr in [&mut s1, &mut s3, &mut s2] {
            for (idx, sb) in arr.iter_mut().enumerate() {
                let r = (rng_u64() >> 48) % 500;
                *sb = match r {
                    0 => 114,
                    1 => 119,
                    2 => 122,
                    3 => 125,
                    _ => if (idx & 1) == 0 { 120 } else { 121 },
                };
            }
        }
        let rws_all: Vec<f32> = (0..max_m).map(|i| 0.15 + (i as f32) * 0.047).collect();

        // Upload weights + 256 KiB BF16 SiLU LUT + PR #23 scratch buffers
        let silu_lut = silu_bf16_lut();
        let id_silu = ctx.dev.alloc_vram(silu_lut.len() * 4)?;
        ctx.upload(id_silu, f32_slice_as_bytes(silu_lut))?;
        let id_x = ctx.dev.alloc_vram(max_m * k_e * 2)?;
        let id_xp = ctx.dev.alloc_vram(max_m * 2 * k_e * 2)?;
        let id_qx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_scx = ctx.dev.alloc_vram(max_m * 4)?;
        let id_spx = ctx.dev.alloc_vram(max_m * k_e * 8)?;
        let id_w1 = ctx.dev.alloc_vram(w1.len())?; let id_s1 = ctx.dev.alloc_vram(s1.len())?;
        let id_w3 = ctx.dev.alloc_vram(w3.len())?; let id_s3 = ctx.dev.alloc_vram(s3.len())?;
        let id_w2 = ctx.dev.alloc_vram(w2.len())?; let id_s2 = ctx.dev.alloc_vram(s2.len())?;
        let id_ga = ctx.dev.alloc_vram(max_m * k_e * 8)?;
        let id_ub = ctx.dev.alloc_vram(max_m * n_e * 8)?;
        let id_h = ctx.dev.alloc_vram(max_m * n_e * 2)?;
        let id_hp = ctx.dev.alloc_vram(max_m * 2 * n_e * 2)?;
        let id_qh = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sch = ctx.dev.alloc_vram(max_m * 4)?;
        let id_sph = ctx.dev.alloc_vram(max_m * n_e * 8)?;
        let id_y = ctx.dev.alloc_vram(max_m * k_e * 4)?;
        let id_desc = ctx.dev.alloc_vram(4096)?;
        let id_tbl_sw = ctx.dev.alloc_vram(max_m * 16)?;
        let id_tbl_dn = ctx.dev.alloc_vram(max_m * 16)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x16_all))?;
        ctx.upload(id_w1, &w1)?; ctx.upload(id_s1, &s1)?;
        ctx.upload(id_w3, &w3)?; ctx.upload(id_s3, &s3)?;
        ctx.upload(id_w2, &w2)?; ctx.upload(id_s2, &s2)?;

        let k_spl_f16 = emit_act_split_planes12_sm70(false);
        let k_spl_bf16 = emit_act_split_planes12_sm70(true);
        let k_sw8 = emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70();
        let k_dn8 = emit_mxfp4_exact_hmma_8x32x64_down_sm70();
        let k_epi_sw = emit_exact_moe_epilogue_sm70(false);
        let k_epi_dn = emit_exact_moe_epilogue_sm70(true);

        // Compute pure exact CPU reference for ALL 16 tokens independently!
        let mut y_ref_all = vec![0.0f32; max_m * k_e];
        for mi in 0..max_m {
            exact_mxfp4_expert_cpu(
                k_e, n_e,
                &x16_all[mi * k_e..(mi + 1) * k_e],
                &w1, &s1, &w3, &s3, &w2, &s2,
                rws_all[mi],
                &mut y_ref_all[mi * k_e..(mi + 1) * k_e],
            );
        }

        // Verify GPU == CPU bit-for-bit across `M = 1, 4, 8, 16` AND `20x = 0` determinism at `M = 4`!
        let pool_ex = SharedCpuMoePool::new(1);
        let mut m1_tok0_bits: Vec<u32> = Vec::new();
        for &m_cur in &[1usize, 4usize, 8usize, 16usize] {
            let n_grp = (m_cur + 7) / 8;
            let mut desc_b = vec![0u8; n_grp * 256];
            let mut tbl_sw_b = vec![0u8; m_cur * 16];
            let mut tbl_dn_b = vec![0u8; m_cur * 16];
            for gi in 0..n_grp {
                let base_t = gi * 8;
                let g = (m_cur - base_t).min(8);
                let off = gi * 256;
                desc_b[off..off + 4].copy_from_slice(&0u32.to_le_bytes()); // slot_id = 0
                desc_b[off + 4..off + 8].copy_from_slice(&(g as u32).to_le_bytes());
                for r in 0..g {
                    let ti = (base_t + r) as u32;
                    desc_b[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    desc_b[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    desc_b[off + 136 + r * 4..off + 140 + r * 4].copy_from_slice(&rws_all[ti as usize].to_le_bytes());
                }
            }
            for ti in 0..m_cur {
                let off = ti * 16;
                let sw_e = [0u32, ti as u32, ti as u32, rws_all[ti].to_bits()];
                let dn_e = [0u32, ti as u32, ti as u32, rws_all[ti].to_bits()];
                for w in 0..4 {
                    tbl_sw_b[off + w * 4..off + (w + 1) * 4].copy_from_slice(&sw_e[w].to_le_bytes());
                    tbl_dn_b[off + w * 4..off + (w + 1) * 4].copy_from_slice(&dn_e[w].to_le_bytes());
                }
            }
            ctx.upload(id_desc, &desc_b)?;
            ctx.upload(id_tbl_sw, &tbl_sw_b)?;
            ctx.upload(id_tbl_dn, &tbl_dn_b)?;

            let mut p_s1 = Vec::with_capacity(48);
            push_u64(&mut p_s1, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_xp).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_qx).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut p_s1, ctx.dev.buf(id_spx).gpu_va);
            push_u32(&mut p_s1, k_e as u32);
            push_u32(&mut p_s1, k_e as u32);

            let mut p_sw = Vec::with_capacity(84);
            push_u64(&mut p_sw, ctx.dev.buf(id_xp).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_ga).gpu_va); push_u64(&mut p_sw, ctx.dev.buf(id_ub).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_sw, n_e as u32); push_u32(&mut p_sw, k_e as u32);
            push_u32(&mut p_sw, w1.len() as u32); push_u32(&mut p_sw, s1.len() as u32);
            push_u32(&mut p_sw, 5u32);

            let mut p_esw = Vec::with_capacity(132);
            push_u64(&mut p_esw, ctx.dev.buf(id_ga).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_ub).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_qx).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_scx).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_spx).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_esw, ctx.dev.buf(id_silu).gpu_va);
            push_u64(&mut p_esw, ctx.dev.buf(id_tbl_sw).gpu_va);
            push_u32(&mut p_esw, n_e as u32); push_u32(&mut p_esw, k_e as u32);
            push_u32(&mut p_esw, w1.len() as u32); push_u32(&mut p_esw, s1.len() as u32);
            push_u32(&mut p_esw, k_e as u32);
            push_f32(&mut p_esw, 10.0); push_f32(&mut p_esw, -10.0);

            let mut p_s2 = Vec::with_capacity(48);
            push_u64(&mut p_s2, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_qh).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut p_s2, ctx.dev.buf(id_sph).gpu_va);
            push_u32(&mut p_s2, n_e as u32);
            push_u32(&mut p_s2, n_e as u32);

            let mut p_dn = Vec::with_capacity(60);
            push_u64(&mut p_dn, ctx.dev.buf(id_hp).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_ga).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
            push_u32(&mut p_dn, k_e as u32); push_u32(&mut p_dn, n_e as u32);
            push_u32(&mut p_dn, w2.len() as u32); push_u32(&mut p_dn, s2.len() as u32);
            push_u32(&mut p_dn, 4u32);

            let mut p_edn = Vec::with_capacity(96);
            push_u64(&mut p_edn, ctx.dev.buf(id_ga).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_qh).gpu_va); push_u64(&mut p_edn, ctx.dev.buf(id_sch).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_sph).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_y).gpu_va);
            push_u64(&mut p_edn, ctx.dev.buf(id_tbl_dn).gpu_va);
            push_u32(&mut p_edn, k_e as u32); push_u32(&mut p_edn, n_e as u32);
            push_u32(&mut p_edn, w2.len() as u32); push_u32(&mut p_edn, s2.len() as u32);
            push_u32(&mut p_edn, n_e as u32);

            let us_s1 = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 1)?;
            let us_sw = ctx.launch_k(&k_sw8, (n_e / 32) as u32, n_grp as u16, 1, &p_sw, 1)?;
            let us_esw = ctx.launch_k(&k_epi_sw, (n_e / 8) as u32, m_cur as u16, 1, &p_esw, 1)?;
            let us_s2 = ctx.launch_k(&k_spl_bf16, m_cur as u32, 1, 1, &p_s2, 1)?;
            let us_dn = ctx.launch_k(&k_dn8, (k_e / 32) as u32, n_grp as u16, 1, &p_dn, 1)?;
            let us_edn = ctx.launch_k(&k_epi_dn, (k_e / 8) as u32, m_cur as u16, 1, &p_edn, 1)?;

            let mut yb = vec![0u8; m_cur * k_e * 4];
            ctx.download(id_y, &mut yb)?;
            let y_gpu = bytes_to_f32_vec(&yb);

            // Also run parallel AVX-512 `exec_cold_experts_exact_dims_numa` and verify BIT-EXACT against BOTH GPU and scalar ref!
            let occs: Vec<(usize, f32)> = (0..m_cur).map(|ti| (ti, rws_all[ti])).collect();
            let job = CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs };
            let mut cpu_b32 = vec![BinnedAcc32::default(); m_cur * k_e];
            pool_ex.exec_cold_experts_exact_dims_numa(0, None, k_e, n_e, m_cur, &x16_all[..m_cur * k_e], &[job], &mut cpu_b32);

            let mut gpu_vs_ref_diffs = 0usize;
            let mut cpu_vs_gpu_diffs = 0usize;
            for idx in 0..(m_cur * k_e) {
                let g_bits = y_gpu[idx].to_bits();
                let r_bits = y_ref_all[idx].to_bits();
                let mut acc = ExactDyadicSum::zero();
                acc.add_binned32(&cpu_b32[idx]);
                let c_bits = acc.to_f32_rne().to_bits();
                if g_bits != r_bits {
                    if gpu_vs_ref_diffs < 3 {
                        eprintln!(
                            "    M={m_cur} idx={idx} (tok={} col={}): gpu={} (0x{g_bits:08x}) != ref={} (0x{r_bits:08x})",
                            idx / k_e, idx % k_e, y_gpu[idx], y_ref_all[idx]
                        );
                    }
                    gpu_vs_ref_diffs += 1;
                }
                if c_bits != g_bits {
                    cpu_vs_gpu_diffs += 1;
                }
            }
            let tok0_bits: Vec<u32> = y_gpu[..k_e].iter().map(|v| v.to_bits()).collect();
            let m_inv_diffs = if m_cur == 1 {
                m1_tok0_bits = tok0_bits;
                0
            } else {
                tok0_bits.iter().zip(m1_tok0_bits.iter()).filter(|(a, b)| a != b).count()
            };
            let mut det20 = 0usize;
            if m_cur == 4 {
                for _ in 0..20 {
                    let _ = ctx.launch_k(&k_spl_f16, m_cur as u32, 1, 1, &p_s1, 1)?;
                    let _ = ctx.launch_k(&k_sw8, (n_e / 32) as u32, n_grp as u16, 1, &p_sw, 1)?;
                    let _ = ctx.launch_k(&k_epi_sw, (n_e / 8) as u32, m_cur as u16, 1, &p_esw, 1)?;
                    let _ = ctx.launch_k(&k_spl_bf16, m_cur as u32, 1, 1, &p_s2, 1)?;
                    let _ = ctx.launch_k(&k_dn8, (k_e / 32) as u32, n_grp as u16, 1, &p_dn, 1)?;
                    let _ = ctx.launch_k(&k_epi_dn, (k_e / 8) as u32, m_cur as u16, 1, &p_edn, 1)?;
                    let mut yb2 = vec![0u8; m_cur * k_e * 4];
                    ctx.download(id_y, &mut yb2)?;
                    if yb2 != yb { det20 += 1; }
                }
            }
            println!(
                "  [PR23 EXACT MOE] M={m_cur:<2} | GPU==Ref: {gpu_vs_ref_diffs} diffs | GPU==CPU_AVX512: {cpu_vs_gpu_diffs} diffs | M==M1: {m_inv_diffs} diffs | 20x={det20} | tot={:.1}us (spl={us_s1:.0}/{us_s2:.0} sw={us_sw:.0}+{us_esw:.0} dn={us_dn:.0}+{us_edn:.0})",
                us_s1 + us_sw + us_esw + us_s2 + us_dn + us_edn
            );
            if gpu_vs_ref_diffs > 0 || cpu_vs_gpu_diffs > 0 || m_inv_diffs > 0 || det20 > 0 {
                return Err(format!(
                    "14B PR23 Exact MoE M={m_cur} FAIL: gpu_vs_ref={gpu_vs_ref_diffs} cpu_vs_gpu={cpu_vs_gpu_diffs} m_inv={m_inv_diffs} det20={det20}"
                ));
            }
        }

        // 14C. Verify `moe_reduce_binned32` GPU vs CPU `ExactDyadicSum::to_binned32` on adversarial catastrophic cancellation!
        {
            let m_r = 4usize;
            let d_r = 5120usize;
            let topk_r = 6usize;
            let mut sub_v = vec![0.0f32; m_r * d_r];
            let mut ytmp_v = vec![0.0f32; m_r * topk_r * d_r];
            let kloc_v = [6u32, 0u32, 3u32, 6u32];
            for mi in 0..m_r {
                for c in 0..d_r {
                    sub_v[mi * d_r + c] = if c % 3 == 0 { 1e7 } else { -3.1415925 };
                    for j in 0..topk_r {
                        let v = match j {
                            0 => if c % 3 == 0 { -1e7 } else { 3.1415927 },
                            1 => 2.0f32.powi(-24) * if (c & 1) == 0 { 1.0 } else { -1.0 },
                            2 => 1e-4 * ((c % 17) as f32 - 8.0),
                            3 => -0.000123456,
                            4 => 42.5 * if (mi & 1) == 0 { 1.0 } else { -1.0 },
                            _ => 2.0f32.powi(-130), // subnormal!
                        };
                        ytmp_v[(mi * topk_r + j) * d_r + c] = v;
                    }
                }
            }
            let id_sub = ctx.dev.alloc_vram(sub_v.len() * 4)?;
            let id_yt = ctx.dev.alloc_vram(ytmp_v.len() * 4)?;
            let id_kl = ctx.dev.alloc_vram(m_r * 4)?;
            let id_b32 = ctx.dev.alloc_vram(m_r * d_r * 32)?;
            ctx.upload(id_sub, f32_slice_as_bytes(&sub_v))?;
            ctx.upload(id_yt, f32_slice_as_bytes(&ytmp_v))?;
            ctx.upload(id_kl, u32_slice_as_bytes(&kloc_v))?;

            let k_rb = emit_moe_reduce_binned32_sm70();
            let mut pr = Vec::with_capacity(40);
            push_u64(&mut pr, ctx.dev.buf(id_sub).gpu_va);
            push_u64(&mut pr, ctx.dev.buf(id_yt).gpu_va);
            push_u64(&mut pr, ctx.dev.buf(id_kl).gpu_va);
            push_u64(&mut pr, ctx.dev.buf(id_b32).gpu_va);
            push_u32(&mut pr, d_r as u32);
            push_u32(&mut pr, topk_r as u32);
            let us_rb = ctx.launch_k(&k_rb, (d_r / 256) as u32, m_r as u16, 1, &pr, 10)?;

            let mut rb_bytes = vec![0u8; m_r * d_r * 32];
            ctx.download(id_b32, &mut rb_bytes)?;
            let mut b32_diffs = 0usize;
            for mi in 0..m_r {
                for c in 0..d_r {
                    let idx = mi * d_r + c;
                    let mut ref_acc = ExactDyadicSum::zero();
                    ref_acc.add_f32(sub_v[idx]);
                    for j in 0..(kloc_v[mi] as usize) {
                        ref_acc.add_f32(ytmp_v[(mi * topk_r + j) * d_r + c]);
                    }
                    let exp = ref_acc.to_binned32();
                    let off = idx * 32;
                    let got = BinnedAcc32 {
                        hi: i64::from_le_bytes(rb_bytes[off..off + 8].try_into().unwrap()),
                        mid: i64::from_le_bytes(rb_bytes[off + 8..off + 16].try_into().unwrap()),
                        lo: i64::from_le_bytes(rb_bytes[off + 16..off + 24].try_into().unwrap()),
                        base_bin: i32::from_le_bytes(rb_bytes[off + 24..off + 28].try_into().unwrap()),
                        _pad: i32::from_le_bytes(rb_bytes[off + 28..off + 32].try_into().unwrap()),
                    };
                    if got != exp {
                        if b32_diffs < 3 {
                            eprintln!("    14C BinnedAcc32 mi={mi} c={c}: got={got:?} != exp={exp:?}");
                        }
                        b32_diffs += 1;
                    }
                }
            }
            println!(
                "  [PR23 BINNED32] moe_reduce_binned32 (M={m_r} D={d_r} k_loc={kloc_v:?}) | BIT-EXACT={b32_diffs} diffs | {us_rb:.1}us"
            );
            if b32_diffs > 0 {
                return Err(format!("14C BinnedAcc32 GPU vs CPU FAIL: {b32_diffs} diffs"));
            }
        }
    }

    println!("=== ALL PR #5 + PR #6 + PR #22 + PR #23 SILICON VERIFICATIONS PASSED! ===");
    Ok(())
}

/// Fast (~2s) Single-GPU PR #6 Roofline & Crossover Microbench: exact µs, TFLOP/s & GB/s for
/// prefill `HMMA.884`, `bf16_m6`, decode `fp8_gemv_m6`, `moe_ind` vs `moe_hmma16` (`g=1..6`),
/// `mla_split`, `hc_mixes_proj_m6`, and `18.8 MB` expert `0xC3B5` PCIe DMA vs host memcpy!
pub fn run_pr6_prof(gpu: Option<usize>) -> Result<(), String> {
    let mut ctx = BenchCtx::open(gpu)?;
    println!("=== PR #6 GPU Roofline & Crossover Profiler on /dev/nvidia{} ({}) ===", ctx.dev.card.minor, ctx.dev.card.arch_label());

    // 1. FP8 HMMA 128x128x32, 128x64x32 & 64x64x32 on real DS4 shapes
    let k_fp8_128x128 = emit_fp8_hmma_128x128x32_sm70();
    let k_fp8_128 = emit_fp8_hmma_128x64x32_sm70();
    let k_fp8_64 = emit_fp8_hmma_64x64x32_sm70();
    let id_x = ctx.dev.alloc_vram(1024 * 6144 * 2)?;
    let id_w = ctx.dev.alloc_vram(8192 * 6144 * 2)?;
    let id_s = ctx.dev.alloc_vram(8192 * 256)?;
    let id_y = ctx.dev.alloc_vram(1024 * 8192 * 4)?;
    for &(m, n, k) in &[(512usize, 8192usize, 1280usize), (512, 5120, 2048), (1024, 5120, 576), (384, 6400, 6144), (512, 1280, 5120)] {
        let mut p = Vec::with_capacity(48);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va); push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n as u32); push_u32(&mut p, k as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
        let _ = ctx.launch_k(&k_fp8_128, (n / 64) as u32, (m / 128) as u16, 1, &p, 5)?;
        let us64 = ctx.launch_k(&k_fp8_128, (n / 64) as u32, (m / 128) as u16, 1, &p, 20)?;
        let tf64 = (2.0 * (m * n * k) as f64) / (us64 * 1e-6) / 1e12;
        if n % 128 == 0 {
            let _ = ctx.launch_k(&k_fp8_128x128, (n / 128) as u32, (m / 128) as u16, 1, &p, 5)?;
            let us128 = ctx.launch_k(&k_fp8_128x128, (n / 128) as u32, (m / 128) as u16, 1, &p, 20)?;
            let tf128 = (2.0 * (m * n * k) as f64) / (us128 * 1e-6) / 1e12;
            println!("  [FP8 HMMA   ] {:4}x{:4}x{:4} | 128x64={:6.1}us ({:5.2}TF) | 128x128={:6.1}us ({:5.2}TF)", m, n, k, us64, tf64, us128, tf128);
        } else {
            println!("  [FP8 HMMA   ] {:4}x{:4}x{:4} | 128x64={:6.1}us ({:5.2}TF)", m, n, k, us64, tf64);
        }
    }
    {
        let (m, n, k) = (64usize, 5120usize, 5120usize);
        let mut p = Vec::with_capacity(48);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va); push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n as u32); push_u32(&mut p, k as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
        let _ = ctx.launch_k(&k_fp8_64, (n / 64) as u32, 1, 1, &p, 5)?;
        let us = ctx.launch_k(&k_fp8_64, (n / 64) as u32, 1, 1, &p, 30)?;
        let tf = (2.0 * (m * n * k) as f64) / (us * 1e-6) / 1e12;
        println!("  [FP8 HMMA64 ] {:3}x{:4}x{:4} | {:6.1} us | {:5.2} TF", m, n, k, us, tf);
    }

    // 2. MXFP4 HMMA 128x128x32, 128x64x32 & 64x64x32 on expert W1/W3 (2304x5120) & W2 (5120x2304)
    let k_mx_128x128 = emit_mxfp4_hmma_128x128x32_sm70();
    let k_mx_128 = emit_mxfp4_hmma_128x64x32_sm70();
    let k_mx_64 = emit_mxfp4_hmma_64x64x32_sm70();
    for &(m, n, k) in &[(64usize, 2304usize, 5120usize), (64, 5120, 2304), (128, 2304, 5120), (128, 5120, 2304), (256, 2304, 5120), (256, 5120, 2304), (512, 2304, 5120), (512, 5120, 2304)] {
        let mut p = Vec::with_capacity(52);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_s).gpu_va); push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n as u32); push_u32(&mut p, k as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, m as u32);
        let (kern, gy) = if m >= 128 { (&k_mx_128, (m / 128) as u16) } else { (&k_mx_64, 1u16) };
        let _ = ctx.launch_k(kern, (n / 64) as u32, gy, 1, &p, 5)?;
        let us = ctx.launch_k(kern, (n / 64) as u32, gy, 1, &p, 20)?;
        let tf = (2.0 * (m * n * k) as f64) / (us * 1e-6) / 1e12;
        if m >= 128 && n % 128 == 0 {
            let _ = ctx.launch_k(&k_mx_128x128, (n / 128) as u32, gy, 1, &p, 5)?;
            let us128 = ctx.launch_k(&k_mx_128x128, (n / 128) as u32, gy, 1, &p, 20)?;
            let tf128 = (2.0 * (m * n * k) as f64) / (us128 * 1e-6) / 1e12;
            println!("  [MXFP4 HMMA ] {:3}x{:4}x{:4} | 128x64={:6.1}us ({:5.2}TF) | 128x128={:6.1}us ({:5.2}TF)", m, n, k, us, tf, us128, tf128);
        } else {
            println!("  [MXFP4 HMMA ] {:3}x{:4}x{:4} |  64x64={:6.1}us ({:5.2}TF)", m, n, k, us, tf);
        }
    }

    // 3. BF16 HMMA 64x64x32 vs BF16 GEMV m=6 x 22 on gate_w (384x5120) & comp_wkv (512x5120)
    let k_bf6 = emit_bf16_gemv_sm70(6);
    let k_bfh = emit_bf16_hmma_64x64x32_sm70();
    for &(m_bf, n, k) in &[(128usize, 384usize, 5120usize), (1024, 384, 5120), (128, 512, 5120)] {
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va); push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
        push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
        let id_xb = ctx.dev.alloc_vram(m_bf * k * 2)?;
        let id_yb = ctx.dev.alloc_vram(m_bf * n * 4)?;
        p[0..8].copy_from_slice(&ctx.dev.buf(id_xb).gpu_va.to_le_bytes());
        p[16..24].copy_from_slice(&ctx.dev.buf(id_yb).gpu_va.to_le_bytes());
        let _ = ctx.launch_k(&k_bfh, (n / 64) as u32, (m_bf / 64) as u16, 1, &p, 5)?;
        let ush = ctx.launch_k(&k_bfh, (n / 64) as u32, (m_bf / 64) as u16, 1, &p, 20)?;
        let tf = (2.0 * (m_bf * n * k) as f64) / (ush * 1e-6) / 1e12;
        println!("  [BF16 HMMA64] {:4}x{:4}x{:4} | {:6.1} us | {:5.2} TF", m_bf, n, k, ush, tf);
    }
    for &(n, k) in &[(384usize, 5120usize), (512, 5120)] {
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va); push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
        push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
        let _ = ctx.launch_k(&k_bf6, (n / 4) as u32, 1, 1, &p, 5)?;
        let us6 = ctx.launch_k(&k_bf6, (n / 4) as u32, 1, 1, &p, 20)?;
        println!("  [BF16 m6    ] 6x{:4}x{:4} | {:6.1} us (x22 for M=128 = {:6.1} us!)", n, k, us6, us6 * 22.0);
    }

    // 4. Decode FP8 GEMV vs Direct-Acc 4-Warp FP8 HMMA16 vs Split-K & BF16 GEMV vs BF16 HMMA16 vs Split-K!
    {
        let k_fp8_g6 = emit_fp8_gemv_sm70(6);
        let k_fp8_h16 = emit_fp8_hmma_16x32x32_sm70(false, false);
        let k_fp8_h16_sk = emit_fp8_hmma_16x32x32_sm70(false, true);
        let k_red = emit_splitk_reduce_f32_sm70();
        let id_ypart = ctx.dev.alloc_vram(4 * 1024 * 1024)?;
        for &(n, k, sk) in &[
            (5120usize, 2048usize, 2u32),
            (5120, 2304, 2),
            (8192, 1280, 2),
            (1792, 5120, 5),
            (1280, 5120, 5),
            (1152, 5120, 8),
            (576, 5120, 16),
            (512, 5120, 16),
        ] {
            let mut p = Vec::with_capacity(52);
            push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut p, ctx.dev.buf(id_s).gpu_va); push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut p, n as u32); push_u32(&mut p, k as u32); push_f32(&mut p, 1.0); push_f32(&mut p, 0.0);
            push_u32(&mut p, 6);
            let mut psk = p.clone();
            psk[24..32].copy_from_slice(&ctx.dev.buf(id_ypart).gpu_va.to_le_bytes());
            push_u32(&mut psk, (k as u32 / 64) / sk);
            let mut pr = Vec::with_capacity(40);
            push_u64(&mut pr, ctx.dev.buf(id_ypart).gpu_va); push_u64(&mut pr, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut pr, (n / 4) as u32); push_u32(&mut pr, (6 * n * 4) as u32);
            push_u32(&mut pr, (n * 4) as u32); push_u32(&mut pr, sk); push_f32(&mut pr, 0.25); push_f32(&mut pr, 0.0);
            let _ = ctx.launch_k(&k_fp8_g6, (n / 4) as u32, 1, 1, &p[..48], 5)?;
            let us_g = ctx.launch_k(&k_fp8_g6, (n / 4) as u32, 1, 1, &p[..48], 30)?;
            let _ = ctx.launch_k(&k_fp8_h16, (n / 32) as u32, 1, 1, &p, 5)?;
            let us_h = ctx.launch_k(&k_fp8_h16, (n / 32) as u32, 1, 1, &p, 30)?;
            let _ = ctx.launch_k(&k_fp8_h16_sk, (n / 32) as u32, 1, sk as u16, &psk, 5)?;
            let us_sk = ctx.launch_k(&k_fp8_h16_sk, (n / 32) as u32, 1, sk as u16, &psk, 30)?;
            let us_rd = ctx.launch_k(&k_red, ((n / 4 + 63) / 64) as u32, 6, 1, &pr, 30)?;
            let us_sk_tot = us_sk + us_rd;
            println!(
                "  [FP8 M=6    ] 6x{:4}x{:4} sk={:<2} | gemv={:5.1}us | h16={:5.1}us | sk={:4.1}+{:3.1}={:5.1}us ({:.2}x vs gemv)",
                n, k, sk, us_g, us_h, us_sk, us_rd, us_sk_tot, us_g / us_sk_tot
            );
        }
        {
            let k_str_g6 = dyalith_isa_sm70::fp8_sm70::emit_fp8_gemv_strided_sm70(6);
            let k_str_h16 = emit_fp8_hmma_16x32x32_sm70(true, false);
            let k_str_sk = emit_fp8_hmma_16x32x32_sm70(true, true);
            let (n, k, sk) = (1024usize, 4096usize, 8u32);
            let mut pg = Vec::with_capacity(56);
            push_u64(&mut pg, ctx.dev.buf(id_x).gpu_va); push_u64(&mut pg, ctx.dev.buf(id_w).gpu_va);
            push_u64(&mut pg, ctx.dev.buf(id_s).gpu_va); push_u64(&mut pg, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut pg, n as u32); push_u32(&mut pg, k as u32); push_f32(&mut pg, 1.0); push_f32(&mut pg, 0.0);
            push_u32(&mut pg, (2 * 4096 * 2) as u32); push_u32(&mut pg, (2 * 1024 * 4) as u32);
            let mut ph = Vec::with_capacity(60);
            ph.extend_from_slice(&pg[..48]); push_u32(&mut ph, 6); ph.extend_from_slice(&pg[48..56]);
            let mut psk = ph.clone();
            psk[24..32].copy_from_slice(&ctx.dev.buf(id_ypart).gpu_va.to_le_bytes());
            push_u32(&mut psk, (k as u32 / 64) / sk);
            let mut pr = Vec::with_capacity(40);
            push_u64(&mut pr, ctx.dev.buf(id_ypart).gpu_va); push_u64(&mut pr, ctx.dev.buf(id_y).gpu_va);
            push_u32(&mut pr, (n / 4) as u32); push_u32(&mut pr, (6 * n * 4) as u32);
            push_u32(&mut pr, (2 * 1024 * 4) as u32); push_u32(&mut pr, sk); push_f32(&mut pr, 0.25); push_f32(&mut pr, 0.0);
            let _ = ctx.launch_k(&k_str_g6, (n / 4) as u32, 1, 1, &pg, 5)?;
            let us_g = ctx.launch_k(&k_str_g6, (n / 4) as u32, 1, 1, &pg, 30)?;
            let _ = ctx.launch_k(&k_str_h16, (n / 32) as u32, 1, 1, &ph, 5)?;
            let us_h = ctx.launch_k(&k_str_h16, (n / 32) as u32, 1, 1, &ph, 30)?;
            let _ = ctx.launch_k(&k_str_sk, (n / 32) as u32, 1, sk as u16, &psk, 5)?;
            let us_sk = ctx.launch_k(&k_str_sk, (n / 32) as u32, 1, sk as u16, &psk, 30)?;
            let us_rd = ctx.launch_k(&k_red, ((n / 4 + 63) / 64) as u32, 6, 1, &pr, 30)?;
            println!(
                "  [FP8 STR M=6] 6x1024x4096 sk=8  | gemv={:5.1}us | h16={:5.1}us | sk={:4.1}+{:3.1}={:5.1}us ({:.2}x vs gemv)",
                us_g, us_h, us_sk, us_rd, us_sk + us_rd, us_g / (us_sk + us_rd)
            );
        }
        let k_bf16_h16 = emit_bf16_hmma_16x32x64_sm70(false);
        let k_bf16_sk = emit_bf16_hmma_16x32x64_sm70(true);
        let id_lm_w = ctx.dev.alloc_vram(32_320 * 5120 * 2)?;
        let id_lm_y = ctx.dev.alloc_vram(16 * 32_320 * 4)?;
        for &(n, k, sk, w_id, y_id) in &[
            (384usize, 5120usize, 16u32, id_w, id_y),
            (384, 5120, 10, id_w, id_y),
            (512, 5120, 16, id_w, id_y),
            (512, 5120, 10, id_w, id_y),
            (32_320, 5120, 1, id_lm_w, id_lm_y),
        ] {
            let mut p = Vec::with_capacity(44);
            push_u64(&mut p, ctx.dev.buf(id_x).gpu_va); push_u64(&mut p, ctx.dev.buf(w_id).gpu_va);
            push_u64(&mut p, ctx.dev.buf(y_id).gpu_va); push_u32(&mut p, n as u32); push_u32(&mut p, k as u32);
            push_f32(&mut p, 1.0); push_f32(&mut p, 0.0); push_u32(&mut p, 6);
            let _ = ctx.launch_k(&k_bf6, (n / 4) as u32, 1, 1, &p[..40], 5)?;
            let us_g = ctx.launch_k(&k_bf6, (n / 4) as u32, 1, 1, &p[..40], 20)?;
            let _ = ctx.launch_k(&k_bf16_h16, (n / 32) as u32, 1, 1, &p, 5)?;
            let us_h = ctx.launch_k(&k_bf16_h16, (n / 32) as u32, 1, 1, &p, 20)?;
            if sk > 1 {
                let mut psk = p.clone();
                psk[16..24].copy_from_slice(&ctx.dev.buf(id_ypart).gpu_va.to_le_bytes());
                push_u32(&mut psk, (k as u32 / 64) / sk);
                let mut pr = Vec::with_capacity(40);
                push_u64(&mut pr, ctx.dev.buf(id_ypart).gpu_va); push_u64(&mut pr, ctx.dev.buf(y_id).gpu_va);
                push_u32(&mut pr, (n / 4) as u32); push_u32(&mut pr, (6 * n * 4) as u32);
                push_u32(&mut pr, (n * 4) as u32); push_u32(&mut pr, sk); push_f32(&mut pr, 1.0); push_f32(&mut pr, 0.0);
                let _ = ctx.launch_k(&k_bf16_sk, (n / 32) as u32, 1, sk as u16, &psk, 5)?;
                let us_sk = ctx.launch_k(&k_bf16_sk, (n / 32) as u32, 1, sk as u16, &psk, 20)?;
                let us_rd = ctx.launch_k(&k_red, ((n / 4 + 63) / 64) as u32, 6, 1, &pr, 20)?;
                println!(
                    "  [BF16 M=6   ] 6x{:5}x{:4} sk={:<2} | gemv={:5.1}us | h16={:5.1}us | sk={:4.1}+{:3.1}={:5.1}us ({:.2}x vs gemv)",
                    n, k, sk, us_g, us_h, us_sk, us_rd, us_sk + us_rd, us_g / (us_sk + us_rd)
                );
            } else {
                let gbs_h = ((n * k * 2) as f64) / (us_h * 1e-6) / 1e9;
                println!("  [BF16 M=6   ] 6x{:5}x{:4} sk=1  | gemv={:6.1}us | h16={:6.1}us ({:4.0} GB/s) ({:.2}x)", n, k, us_g, us_h, gbs_h, us_g / us_h);
            }
        }
    }

    // 5. Decode MoE crossover: moe_sw_ind(g) vs moe_sw_hmma16 AND moe_dn_ind(g) vs moe_dn_hmma16 (2 groups!)
    {
        let (k_hid, n_int) = (5120usize, 2304usize);
        let w1_e = n_int * (k_hid / 2);
        let s1_e = n_int * (k_hid / 32);
        let w2_e = k_hid * (n_int / 2);
        let s2_e = k_hid * (n_int / 32);
        let id_w1 = ctx.dev.alloc_vram(4 * w1_e)?;
        let id_s1 = ctx.dev.alloc_vram(4 * s1_e)?;
        let id_w3 = ctx.dev.alloc_vram(4 * w1_e)?;
        let id_s3 = ctx.dev.alloc_vram(4 * s1_e)?;
        let id_w2 = ctx.dev.alloc_vram(4 * w2_e)?;
        let id_s2 = ctx.dev.alloc_vram(4 * s2_e)?;
        let id_h = ctx.dev.alloc_vram(96 * n_int * 2)?;
        let id_yt = ctx.dev.alloc_vram(96 * k_hid * 4)?;
        let id_desc_i = ctx.dev.alloc_vram(4096)?;
        let id_desc_h = ctx.dev.alloc_vram(4096)?;
        let k_swh = emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70();
        let k_dnh = emit_mxfp4_hmma_16x32x64_ind_down_sm70();
        for g in 1usize..=6 {
            let mut di = vec![0u8; 2 * 128];
            let mut dh = vec![0u8; 2 * 256];
            for gi in 0..2 {
                let slot = (gi as u32) + 1;
                di[gi * 128..gi * 128 + 4].copy_from_slice(&slot.to_le_bytes());
                dh[gi * 256..gi * 256 + 4].copy_from_slice(&slot.to_le_bytes());
                dh[gi * 256 + 4..gi * 256 + 8].copy_from_slice(&(g as u32).to_le_bytes());
                for r in 0..g {
                    let ti = r as u32;
                    let ds = (gi * 8 + r) as u32;
                    let rw = 0.25f32;
                    di[gi * 128 + 4 + r * 4..gi * 128 + 8 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    di[gi * 128 + 28 + r * 4..gi * 128 + 32 + r * 4].copy_from_slice(&ds.to_le_bytes());
                    di[gi * 128 + 52 + r * 4..gi * 128 + 56 + r * 4].copy_from_slice(&rw.to_le_bytes());
                    dh[gi * 256 + 8 + r * 4..gi * 256 + 12 + r * 4].copy_from_slice(&ti.to_le_bytes());
                    dh[gi * 256 + 72 + r * 4..gi * 256 + 76 + r * 4].copy_from_slice(&ds.to_le_bytes());
                    dh[gi * 256 + 136 + r * 4..gi * 256 + 140 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            ctx.upload(id_desc_i, &di)?;
            ctx.upload(id_desc_h, &dh)?;
            let mut p_swi = Vec::with_capacity(80);
            push_u64(&mut p_swi, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_swi, ctx.dev.buf(id_w1).gpu_va); push_u64(&mut p_swi, ctx.dev.buf(id_s1).gpu_va);
            push_u64(&mut p_swi, ctx.dev.buf(id_w3).gpu_va); push_u64(&mut p_swi, ctx.dev.buf(id_s3).gpu_va);
            push_u64(&mut p_swi, ctx.dev.buf(id_h).gpu_va); push_u64(&mut p_swi, ctx.dev.buf(id_desc_i).gpu_va);
            push_u32(&mut p_swi, n_int as u32); push_u32(&mut p_swi, k_hid as u32);
            push_u32(&mut p_swi, w1_e as u32); push_u32(&mut p_swi, s1_e as u32);
            push_f32(&mut p_swi, 10.0); push_f32(&mut p_swi, -10.0);
            let mut p_swh = p_swi.clone();
            p_swh[48..56].copy_from_slice(&ctx.dev.buf(id_desc_h).gpu_va.to_le_bytes());

            let mut p_dni = Vec::with_capacity(56);
            push_u64(&mut p_dni, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_dni, ctx.dev.buf(id_w2).gpu_va); push_u64(&mut p_dni, ctx.dev.buf(id_s2).gpu_va);
            push_u64(&mut p_dni, ctx.dev.buf(id_yt).gpu_va); push_u64(&mut p_dni, ctx.dev.buf(id_desc_i).gpu_va);
            push_u32(&mut p_dni, k_hid as u32); push_u32(&mut p_dni, n_int as u32);
            push_u32(&mut p_dni, w2_e as u32); push_u32(&mut p_dni, s2_e as u32);
            let mut p_dnh = p_dni.clone();
            p_dnh[32..40].copy_from_slice(&ctx.dev.buf(id_desc_h).gpu_va.to_le_bytes());

            let k_swi = emit_mxfp4_moe_swiglu_indirect_sm70(g as u32);
            let k_dni = emit_mxfp4_moe_down_indirect_sm70(g as u32);
            let _ = ctx.launch_k(&k_swi, (n_int / 4) as u32, 2, 1, &p_swi, 5)?;
            let us_swi = ctx.launch_k(&k_swi, (n_int / 4) as u32, 2, 1, &p_swi, 20)?;
            let _ = ctx.launch_k(&k_swh, (n_int / 32) as u32, 2, 1, &p_swh, 5)?;
            let us_swh = ctx.launch_k(&k_swh, (n_int / 32) as u32, 2, 1, &p_swh, 20)?;
            let _ = ctx.launch_k(&k_dni, (k_hid / 4) as u32, 2, 1, &p_dni, 5)?;
            let us_dni = ctx.launch_k(&k_dni, (k_hid / 4) as u32, 2, 1, &p_dni, 20)?;
            let _ = ctx.launch_k(&k_dnh, (k_hid / 32) as u32, 2, 1, &p_dnh, 5)?;
            let us_dnh = ctx.launch_k(&k_dnh, (k_hid / 32) as u32, 2, 1, &p_dnh, 20)?;
            println!(
                "  [MOE 2grp g={g}] sw: ind={us_swi:5.1}us vs hmma16={us_swh:5.1}us | dn: ind={us_dni:5.1}us vs hmma16={us_dnh:5.1}us | best={:.1}us",
                us_swi.min(us_swh) + us_dni.min(us_dnh)
            );
        }
    }

    // 6. Prefill FlashMLA (`mla_prefill_hmma` vs `mla_dir`, M=128 H=16 topk=640) & FP16 HMMA Indexer (`M=128 clen=12288`)
    {
        let (m_t, h_t, topk_t) = (128usize, 16usize, 640usize);
        let id_q = ctx.dev.alloc_vram(m_t * h_t * 512 * 2)?;
        let id_kw = ctx.dev.alloc_vram(1024 * 512 * 2)?;
        let id_kc = ctx.dev.alloc_vram(1024 * 512 * 2)?;
        let id_sk = ctx.dev.alloc_vram(h_t * 4)?;
        let id_ix = ctx.dev.alloc_vram(m_t * topk_t * 4)?;
        let id_o = ctx.dev.alloc_vram(m_t * h_t * 512 * 2)?;
        let idxs: Vec<i32> = (0..m_t * topk_t).map(|i| (i % 512) as i32).collect();
        ctx.upload(id_ix, i32_slice_as_bytes(&idxs))?;
        let mut p = Vec::with_capacity(80);
        push_u64(&mut p, ctx.dev.buf(id_q).gpu_va); push_u64(&mut p, ctx.dev.buf(id_kw).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_o).gpu_va); push_u64(&mut p, ctx.dev.buf(id_sk).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_ix).gpu_va); push_u64(&mut p, 0);
        push_u32(&mut p, h_t as u32); push_u32(&mut p, topk_t as u32);
        push_f32(&mut p, (512.0f32).powf(-0.5)); push_u32(&mut p, m_t as u32);
        push_u32(&mut p, topk_t as u32); push_u32(&mut p, 1024); push_u64(&mut p, ctx.dev.buf(id_kc).gpu_va);
        let k_dir = emit_mla_sparse_attn_sm70(false);
        let k_hm = emit_mla_prefill_hmma_sm70();
        let _ = ctx.launch_k(&k_dir, m_t as u32, 2, 1, &p, 2)?;
        let us_dir = ctx.launch_k(&k_dir, m_t as u32, 2, 1, &p, 10)?;
        let _ = ctx.launch_k(&k_hm, m_t as u32, 1, 1, &p, 2)?;
        let us_hm = ctx.launch_k(&k_hm, m_t as u32, 1, 1, &p, 10)?;
        let tf_hm = (4.0 * (m_t * h_t * topk_t * 512) as f64) / (us_hm * 1e-6) / 1e12;
        println!(
            "  [MLA M=128  ] dir={us_dir:7.1}us vs HMMA={us_hm:6.1}us ({:.1}x faster, {tf_hm:.2} TF!)",
            us_dir / us_hm
        );
        // Decode M=6, 11, 16: compare mla_split (ns=8/4) vs mla_prefill_hmma at topk=640!
        let k_spl = emit_mla_sparse_attn_sm70(true);
        let k_mrg = emit_mla_split_merge_sm70();
        let id_op = ctx.dev.alloc_vram(16 * 16 * 8 * 512 * 4)?;
        let id_ml = ctx.dev.alloc_vram(16 * 16 * 8 * 2 * 4)?;
        for &(md, ns) in &[(6usize, 8u32), (11, 8), (11, 4), (16, 8), (16, 4)] {
            let kv_per_split = (((topk_t as u32 + ns - 1) / ns + 7) / 8) * 8;
            let mut ps1 = Vec::with_capacity(80);
            push_u64(&mut ps1, ctx.dev.buf(id_q).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_kw).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_op).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_sk).gpu_va);
            push_u64(&mut ps1, ctx.dev.buf(id_ix).gpu_va); push_u64(&mut ps1, ctx.dev.buf(id_ml).gpu_va);
            push_u32(&mut ps1, h_t as u32); push_u32(&mut ps1, topk_t as u32);
            push_f32(&mut ps1, (512.0f32).powf(-0.5)); push_u32(&mut ps1, md as u32);
            push_u32(&mut ps1, kv_per_split); push_u32(&mut ps1, 1024); push_u64(&mut ps1, ctx.dev.buf(id_kc).gpu_va);
            let mut ps2 = Vec::with_capacity(44);
            push_u64(&mut ps2, ctx.dev.buf(id_op).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_ml).gpu_va);
            push_u64(&mut ps2, ctx.dev.buf(id_sk).gpu_va); push_u64(&mut ps2, ctx.dev.buf(id_o).gpu_va);
            push_u32(&mut ps2, md as u32); push_u32(&mut ps2, h_t as u32); push_u32(&mut ps2, ns);
            let mut ph = Vec::with_capacity(80);
            push_u64(&mut ph, ctx.dev.buf(id_q).gpu_va); push_u64(&mut ph, ctx.dev.buf(id_kw).gpu_va);
            push_u64(&mut ph, ctx.dev.buf(id_o).gpu_va); push_u64(&mut ph, ctx.dev.buf(id_sk).gpu_va);
            push_u64(&mut ph, ctx.dev.buf(id_ix).gpu_va); push_u64(&mut ph, 0);
            push_u32(&mut ph, h_t as u32); push_u32(&mut ph, topk_t as u32);
            push_f32(&mut ph, (512.0f32).powf(-0.5)); push_u32(&mut ph, md as u32);
            push_u32(&mut ph, topk_t as u32); push_u32(&mut ph, 1024); push_u64(&mut ph, ctx.dev.buf(id_kc).gpu_va);
            let us_s1 = ctx.launch_k(&k_spl, md as u32, 2, ns as u16, &ps1, 15)?;
            let us_s2 = ctx.launch_k(&k_mrg, md as u32, h_t as u16, 1, &ps2, 15)?;
            let us_hm_d = ctx.launch_k(&k_hm, md as u32, 1, 1, &ph, 15)?;
            println!(
                "  [MLA M={md:2}   ] split(ns={ns})={us_s1:5.1}+{us_s2:4.1}={:5.1}us vs HMMA={us_hm_d:5.1}us",
                us_s1 + us_s2
            );
        }

        let clen_b = 12_288usize;
        let id_iq = ctx.dev.alloc_vram(m_t * 8 * 128 * 2)?;
        let id_ik = ctx.dev.alloc_vram(clen_b * 128 * 2)?;
        let id_iw = ctx.dev.alloc_vram(m_t * 8 * 4)?;
        let id_io = ctx.dev.alloc_vram(m_t * clen_b * 4)?;
        let mut pi1 = Vec::with_capacity(40);
        push_u64(&mut pi1, ctx.dev.buf(id_iq).gpu_va); push_u64(&mut pi1, ctx.dev.buf(id_ik).gpu_va);
        push_u64(&mut pi1, ctx.dev.buf(id_iw).gpu_va); push_u64(&mut pi1, ctx.dev.buf(id_io).gpu_va);
        push_u32(&mut pi1, 8); push_u32(&mut pi1, clen_b as u32);
        let mut pi2 = Vec::with_capacity(40);
        push_u64(&mut pi2, ctx.dev.buf(id_iq).gpu_va); push_u64(&mut pi2, ctx.dev.buf(id_ik).gpu_va);
        push_u64(&mut pi2, ctx.dev.buf(id_iw).gpu_va); push_u64(&mut pi2, ctx.dev.buf(id_io).gpu_va);
        push_u32(&mut pi2, clen_b as u32); push_u32(&mut pi2, m_t as u32);
        let k_ir = emit_indexer_score_sm70();
        let k_ih = emit_indexer_score_fp16_hmma_sm70();
        let _ = ctx.launch_k(&k_ir, ((clen_b + 7) / 8) as u32, m_t as u16, 1, &pi1, 2)?;
        let us_ir = ctx.launch_k(&k_ir, ((clen_b + 7) / 8) as u32, m_t as u16, 1, &pi1, 10)?;
        let _ = ctx.launch_k(&k_ih, ((clen_b + 63) / 64) as u32, (m_t / 4) as u16, 1, &pi2, 2)?;
        let us_ih = ctx.launch_k(&k_ih, ((clen_b + 63) / 64) as u32, (m_t / 4) as u16, 1, &pi2, 10)?;
        let tf_ih = (2.0 * (m_t * 8 * clen_b * 128) as f64) / (us_ih * 1e-6) / 1e12;
        println!(
            "  [IDX 128x12K] scalar={us_ir:6.1}us vs HMMA={us_ih:6.1}us ({:.1}x faster, {tf_ih:.2} TF!)",
            us_ir / us_ih
        );
    }

    // 7. PCIe 18.8 MB DMA vs Host memcpy bandwidth!
    {
        let exp_b = 18_800_640usize;
        let id_v = ctx.dev.alloc_vram(exp_b)?;
        let src_ram = vec![0x5Au8; exp_b];
        let t_cp = std::time::Instant::now();
        for _ in 0..10 {
            ctx.dev.buf_mut(ctx.stage_id).as_mut_slice()[..exp_b].copy_from_slice(&src_ram);
        }
        let cp_ms = t_cp.elapsed().as_secs_f64() * 1e3 / 10.0;
        let dst_va = ctx.dev.buf(id_v).gpu_va;
        let src_va = ctx.dev.buf(ctx.stage_id).gpu_va;
        let _ = ctx.dev.dma_copy(dst_va, src_va, exp_b)?;
        let t_dma = std::time::Instant::now();
        for _ in 0..10 {
            ctx.dev.dma_copy(dst_va, src_va, exp_b)?;
        }
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
            "  [PCIE 18.8MB] host_memcpy={cp_ms:.2}ms ({:.1} GB/s) | 0xC3B5_dma={dma_ms:.2}ms ({:.1} GB/s)",
            (exp_b as f64) / (cp_ms * 1e-3) / 1e9,
            (exp_b as f64) / (dma_ms * 1e-3) / 1e9
        );
    }
    Ok(())
}

