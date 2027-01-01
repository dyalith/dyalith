//! Core MXFP4, FP8, MLA, and transformer-op silicon verification suites.

use super::{
    BenchCtx, bytes_to_f32_vec, bytes_to_u16_vec, f16_slice_as_bytes, f32_slice_as_bytes,
    i32_slice_as_bytes, make_fp8_data, make_lcg_bf16, make_lcg_f16, make_mxfp4_data, push_f32,
    push_u32, push_u64, u32_slice_as_bytes,
};
use dyalith_isa_sm70::fp8_sm70::{
    emit_fp8_gemv_sm70, emit_fp8_hmma_128x128x32_sm70, emit_fp8_hmma_128x64x32_sm70,
    emit_fp8_hmma_64x64x32_sm70,
};
use dyalith_isa_sm70::mla_sm70::{emit_mla_sparse_attn_sm70, emit_mla_split_merge_sm70};
use dyalith_isa_sm70::mxfp4_sm70::{
    emit_mxfp4_gemv_sm70, emit_mxfp4_hmma_128x128x32_sm70, emit_mxfp4_hmma_128x64x32_sm70,
    emit_mxfp4_hmma_64x64x32_sm70, emit_mxfp4_moe_down_gemv_sm70,
    emit_mxfp4_moe_swiglu_gemv_sm70,
};
use dyalith_isa_sm70::ops_sm70::{
    emit_bf16_gemv_sm70, emit_hc_post_f32_sm70, emit_hc_pre_f32_sm70,
    emit_rmsnorm_bf16w_to_f16_sm70, emit_rope_inplace_f16_sm70,
};
use dyalith_formats::safetensors::{
    SafeTensorsSet, bf16_to_f32, dequant_fp8_block32, dequant_mxfp4, f16_to_f32, f32_to_f16,
};

fn check_mxfp4_gemv(
    ctx: &mut BenchCtx,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
) -> Result<(), String> {
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0x1111 + m as u64, 0.125);
    let (w_u8, s_u8) = make_mxfp4_data(n as usize, k as usize, 0x2222 + n as u64);
    let (_, y0_f32) = make_lcg_f16((m * n) as usize, 0x3333, 0.25);
    let w_dq = dequant_mxfp4(&w_u8, &s_u8, n as usize, k as usize);

    let mut y_ref = vec![0.0f32; (m * n) as usize];
    for rm in 0..m as usize {
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rm * k as usize + rk] * w_dq[rn * k as usize + rk];
            }
            y_ref[rm * n as usize + rn] = alpha * acc + beta * y0_f32[rm * n as usize + rn];
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w = ctx.dev.alloc_vram(w_u8.len())?;
    let id_s = ctx.dev.alloc_vram(s_u8.len().max(64))?;
    let id_y = ctx.dev.alloc_vram(y0_f32.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w, &w_u8)?;
    ctx.upload(id_s, &s_u8)?;
    ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;

    let mut params = Vec::with_capacity(48);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, n);
    push_u32(&mut params, k);
    push_f32(&mut params, alpha);
    push_f32(&mut params, beta);

    let kern = emit_mxfp4_gemv_sm70(m);
    let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst = (0usize, 0.0f32, 0.0f32);
    for (idx, (&g, &r)) in y_gpu.iter().zip(y_ref.iter()).enumerate() {
        let diff = (g - r).abs();
        let rel = diff / r.abs().max(1.0);
        if diff > max_abs {
            max_abs = diff;
            worst = (idx, g, r);
        }
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!(
        "  [VERIFY] {:<26} M={:<2} N={:<4} K={:<4} a={:.2} b={:.2} | {:6.2} us | max_abs={:.2e} max_rel={:.2e}",
        kern.name, m, n, k, alpha, beta, us, max_abs, max_rel
    );
    if max_rel > 2e-3 || max_abs.is_nan() {
        for r in 0..y_gpu.len().min(16) {
            eprintln!("    row {r:2}: gpu={:12.6} ref={:12.6} ratio={:.6}", y_gpu[r], y_ref[r], if y_ref[r] != 0.0 { y_gpu[r] / y_ref[r] } else { 0.0 });
        }
        return Err(format!(
            "MXFP4 GEMV FAIL {} M={m} N={n} K={k}: worst idx={} gpu={} ref={} max_abs={max_abs:e} max_rel={max_rel:e}",
            kern.name, worst.0, worst.1, worst.2
        ));
    }
    Ok(())
}

fn check_mxfp4_moe_fused(ctx: &mut BenchCtx, m: u32, n: u32, k: u32, top_k: u32) -> Result<(), String> {
    let n_experts = 8u32;
    let limit = 10.0f32;
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0x4444 + m as u64, 0.125);

    let w_stride = (n * (k / 2)) as usize;
    let s_stride = (n * (k / 32)) as usize;
    let mut w1_all = vec![0u8; n_experts as usize * w_stride];
    let mut s1_all = vec![0u8; n_experts as usize * s_stride];
    let mut w3_all = vec![0u8; n_experts as usize * w_stride];
    let mut s3_all = vec![0u8; n_experts as usize * s_stride];
    let w2_stride = (k * (n / 2)) as usize;
    let s2_stride = (k * (n / 32)) as usize;
    let mut w2_all = vec![0u8; n_experts as usize * w2_stride];
    let mut s2_all = vec![0u8; n_experts as usize * s2_stride];

    for e in 0..n_experts as usize {
        let (w1, s1) = make_mxfp4_data(n as usize, k as usize, 0x5000 + e as u64);
        let (w3, s3) = make_mxfp4_data(n as usize, k as usize, 0x6000 + e as u64);
        let (w2, s2) = make_mxfp4_data(k as usize, n as usize, 0x7000 + e as u64);
        w1_all[e * w_stride..(e + 1) * w_stride].copy_from_slice(&w1);
        s1_all[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s1);
        w3_all[e * w_stride..(e + 1) * w_stride].copy_from_slice(&w3);
        s3_all[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s3);
        w2_all[e * w2_stride..(e + 1) * w2_stride].copy_from_slice(&w2);
        s2_all[e * s2_stride..(e + 1) * s2_stride].copy_from_slice(&s2);
    }

    let expert_ids: Vec<u32> = (0..top_k).map(|i| (i * 3 + 1) % n_experts).collect();
    let mut route_w = vec![0.0f32; (m * top_k) as usize];
    for rm in 0..m as usize {
        for e in 0..top_k as usize {
            route_w[rm * top_k as usize + e] = 0.15 + 0.05 * ((rm + e) as f32);
        }
    }

    // CPU reference: SwiGLU + Down
    let mut h_ref = vec![0.0f32; (top_k * m * n) as usize];
    let mut y_ref = vec![0.0f32; (m * k) as usize];
    for (ei, &eid) in expert_ids.iter().enumerate() {
        let eu = eid as usize;
        let w1_dq = dequant_mxfp4(&w1_all[eu * w_stride..(eu + 1) * w_stride], &s1_all[eu * s_stride..(eu + 1) * s_stride], n as usize, k as usize);
        let w3_dq = dequant_mxfp4(&w3_all[eu * w_stride..(eu + 1) * w_stride], &s3_all[eu * s_stride..(eu + 1) * s_stride], n as usize, k as usize);
        let w2_dq = dequant_mxfp4(&w2_all[eu * w2_stride..(eu + 1) * w2_stride], &s2_all[eu * s2_stride..(eu + 1) * s2_stride], k as usize, n as usize);
        for rm in 0..m as usize {
            for rn in 0..n as usize {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for rk in 0..k as usize {
                    let xv = x_f32[rm * k as usize + rk];
                    g += xv * w1_dq[rn * k as usize + rk];
                    u += xv * w3_dq[rn * k as usize + rk];
                }
                let gc = g.min(limit);
                let uc = u.clamp(-limit, limit);
                let val = (gc / (1.0 + (-gc).exp())) * uc;
                let vf16 = f16_to_f32(f32_to_f16(val));
                h_ref[(ei * m as usize + rm) * n as usize + rn] = vf16;
            }
            let rw = route_w[rm * top_k as usize + ei];
            for rk in 0..k as usize {
                let mut acc = 0.0f32;
                for rn in 0..n as usize {
                    acc += h_ref[(ei * m as usize + rm) * n as usize + rn] * w2_dq[rk * n as usize + rn];
                }
                y_ref[rm * k as usize + rk] += rw * acc;
            }
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w1 = ctx.dev.alloc_vram(w1_all.len())?;
    let id_s1 = ctx.dev.alloc_vram(s1_all.len())?;
    let id_w3 = ctx.dev.alloc_vram(w3_all.len())?;
    let id_s3 = ctx.dev.alloc_vram(s3_all.len())?;
    let id_w2 = ctx.dev.alloc_vram(w2_all.len())?;
    let id_s2 = ctx.dev.alloc_vram(s2_all.len())?;
    let id_h = ctx.dev.alloc_vram((top_k * m * n) as usize * 2)?;
    let id_y = ctx.dev.alloc_vram((m * k) as usize * 4)?;
    let id_eids = ctx.dev.alloc_vram(expert_ids.len() * 4)?;
    let id_rw = ctx.dev.alloc_vram(route_w.len() * 4)?;

    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w1, &w1_all)?;
    ctx.upload(id_s1, &s1_all)?;
    ctx.upload(id_w3, &w3_all)?;
    ctx.upload(id_s3, &s3_all)?;
    ctx.upload(id_w2, &w2_all)?;
    ctx.upload(id_s2, &s2_all)?;
    ctx.upload(id_eids, u32_slice_as_bytes(&expert_ids))?;
    ctx.upload(id_rw, f32_slice_as_bytes(&route_w))?;

    let mut p_sw = Vec::with_capacity(80);
    push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
    push_u64(&mut p_sw, ctx.dev.buf(id_eids).gpu_va);
    push_u32(&mut p_sw, n);
    push_u32(&mut p_sw, k);
    push_u32(&mut p_sw, w_stride as u32);
    push_u32(&mut p_sw, s_stride as u32);
    push_f32(&mut p_sw, limit);
    push_f32(&mut p_sw, -limit);

    let k_sw = emit_mxfp4_moe_swiglu_gemv_sm70(m);
    let us_sw = ctx.launch_k(&k_sw, n / 4, top_k as u16, 1, &p_sw, 1)?;
    let mut h_bytes = vec![0u8; h_ref.len() * 2];
    ctx.download(id_h, &mut h_bytes)?;
    let h_gpu: Vec<f32> = bytes_to_u16_vec(&h_bytes).into_iter().map(f16_to_f32).collect();
    let max_rel_h = h_gpu
        .iter()
        .zip(h_ref.iter())
        .map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0))
        .fold(0.0f32, f32::max);

    let mut p_dn = Vec::with_capacity(68);
    push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
    push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va);
    push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
    push_u64(&mut p_dn, ctx.dev.buf(id_y).gpu_va);
    push_u64(&mut p_dn, ctx.dev.buf(id_eids).gpu_va);
    push_u64(&mut p_dn, ctx.dev.buf(id_rw).gpu_va);
    push_u32(&mut p_dn, k);
    push_u32(&mut p_dn, n);
    push_u32(&mut p_dn, w2_stride as u32);
    push_u32(&mut p_dn, s2_stride as u32);
    push_u32(&mut p_dn, top_k);

    let k_dn = emit_mxfp4_moe_down_gemv_sm70(m);
    let us_dn = ctx.launch_k(&k_dn, k / 4, 1, 1, &p_dn, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);
    let rms_y = (y_ref.iter().map(|&r| (r as f64) * (r as f64)).sum::<f64>() / (y_ref.len() as f64)).sqrt().max(1.0) as f32;
    let max_abs_y = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
    let rms_rel_y = max_abs_y / rms_y;

    println!(
        "  [VERIFY] Fused MoE M={m} N={n} K={k} top_k={top_k} | SwiGLU={us_sw:.1}us (rel={max_rel_h:.2e}) | Down={us_dn:.1}us (rms_rel={rms_rel_y:.2e}, max_abs={max_abs_y:.2e})"
    );
    if max_rel_h > 3e-3 || rms_rel_y > 3e-3 || max_rel_h.is_nan() || rms_rel_y.is_nan() {
        return Err(format!("Fused MoE FAIL M={m}: rel_h={max_rel_h:e}, rms_rel_y={rms_rel_y:e}"));
    }
    Ok(())
}

pub(super) fn check_mxfp4_hmma(ctx: &mut BenchCtx, m: u32, n: u32, k: u32, alpha: f32, beta: f32) -> Result<(), String> {
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0x8111, 0.125);
    let (w_u8, s_u8) = make_mxfp4_data(n as usize, k as usize, 0x8222);
    let (_, y0_f32) = make_lcg_f16((m * n) as usize, 0x8333, 0.25);
    let w_dq = dequant_mxfp4(&w_u8, &s_u8, n as usize, k as usize);

    let mut y_ref = vec![0.0f32; (m * n) as usize];
    for rm in 0..m as usize {
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rm * k as usize + rk] * w_dq[rn * k as usize + rk];
            }
            y_ref[rm * n as usize + rn] = alpha * acc + beta * y0_f32[rm * n as usize + rn];
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w = ctx.dev.alloc_vram(w_u8.len())?;
    let id_s = ctx.dev.alloc_vram(s_u8.len())?;
    let id_y = ctx.dev.alloc_vram(y0_f32.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w, &w_u8)?;
    ctx.upload(id_s, &s_u8)?;
    ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;

    let mut params = Vec::with_capacity(52);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, n);
    push_u32(&mut params, k);
    push_f32(&mut params, alpha);
    push_f32(&mut params, beta);
    push_u32(&mut params, m);

    let kern = emit_mxfp4_hmma_64x64x32_sm70();
    let us = ctx.launch_k(&kern, n / 64, (m / 64) as u16, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);

    let mut worst = (0usize, 0.0f32, 0.0f32);
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (idx, (&g, &r)) in y_gpu.iter().zip(y_ref.iter()).enumerate() {
        let d = (g - r).abs();
        let rel = d / r.abs().max(1.0);
        if d > max_abs {
            max_abs = d;
            worst = (idx, g, r);
        }
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!(
        "  [VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us:6.2} us | max_abs={max_abs:.2e} max_rel={max_rel:.2e}",
        kern.name
    );
    if max_rel > 1e-4 || max_abs.is_nan() {
        return Err(format!(
            "MXFP4 HMMA FAIL {m}x{n}x{k}: worst ({},{}) gpu={} ref={} max_abs={max_abs:e} max_rel={max_rel:e}",
            worst.0 / (n as usize), worst.0 % (n as usize), worst.1, worst.2
        ));
    }
    if m % 128 == 0 {
        ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;
        let k128 = emit_mxfp4_hmma_128x64x32_sm70();
        let us2 = ctx.launch_k(&k128, n / 64, (m / 128) as u16, 1, &params, 1)?;
        ctx.download(id_y, &mut y_bytes)?;
        let y_gpu2 = bytes_to_f32_vec(&y_bytes);
        let max_abs2 = y_gpu2.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let max_rel2 = y_gpu2.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
        println!(
            "  [VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us2:6.2} us | max_abs={max_abs2:.2e} max_rel={max_rel2:.2e}",
            k128.name
        );
        if max_rel2 > 1e-4 || max_abs2.is_nan() {
            return Err(format!("MXFP4 HMMA 128x64 FAIL {m}x{n}x{k}: max_abs={max_abs2:e} max_rel={max_rel2:e}"));
        }
    }
    if m % 128 == 0 && n % 128 == 0 {
        let k128x128 = emit_mxfp4_hmma_128x128x32_sm70();
        let mut first_b = Vec::new();
        let mut det = 0usize;
        let mut us3 = 0.0f64;
        for run in 0..10 {
            ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;
            us3 = ctx.launch_k(&k128x128, n / 128, (m / 128) as u16, 1, &params, 1)?;
            ctx.download(id_y, &mut y_bytes)?;
            if run == 0 {
                first_b = y_bytes.clone();
            } else if y_bytes != first_b {
                det += 1;
            }
        }
        let y_gpu3 = bytes_to_f32_vec(&first_b);
        let max_abs3 = y_gpu3.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let max_rel3 = y_gpu3.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
        println!(
            "  [PR6 VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us3:6.2} us | max_abs={max_abs3:.2e} max_rel={max_rel3:.2e} det={det}/10",
            k128x128.name
        );
        if max_rel3 > 1e-4 || max_abs3.is_nan() || det > 0 {
            return Err(format!("MXFP4 HMMA 128x128 FAIL {m}x{n}x{k}: max_abs={max_abs3:e} max_rel={max_rel3:e} det={det}"));
        }
    }
    Ok(())
}

pub(super) fn check_fp8_gemv(ctx: &mut BenchCtx, m: u32, n: u32, k: u32, alpha: f32, beta: f32) -> Result<(), String> {
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0x9111 + m as u64, 0.125);
    let (w_u8, s_u8) = make_fp8_data(n as usize, k as usize, 0x9222 + n as u64);
    let (_, y0_f32) = make_lcg_f16((m * n) as usize, 0x9333, 0.25);
    let w_dq = dequant_fp8_block32(&w_u8, &s_u8, n as usize, k as usize);

    let mut y_ref = vec![0.0f32; (m * n) as usize];
    for rm in 0..m as usize {
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rm * k as usize + rk] * w_dq[rn * k as usize + rk];
            }
            y_ref[rm * n as usize + rn] = alpha * acc + beta * y0_f32[rm * n as usize + rn];
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w = ctx.dev.alloc_vram(w_u8.len())?;
    let id_s = ctx.dev.alloc_vram(s_u8.len().max(64))?;
    let id_y = ctx.dev.alloc_vram(y0_f32.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w, &w_u8)?;
    ctx.upload(id_s, &s_u8)?;
    ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;

    let mut params = Vec::with_capacity(48);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, n);
    push_u32(&mut params, k);
    push_f32(&mut params, alpha);
    push_f32(&mut params, beta);

    let kern = emit_fp8_gemv_sm70(m);
    let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);

    let max_abs = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
    let rms_y = (y_ref.iter().map(|&r| (r as f64) * (r as f64)).sum::<f64>() / (y_ref.len() as f64)).sqrt().max(1.0) as f32;
    let rms_rel = max_abs / rms_y;
    println!(
        "  [VERIFY] {:<26} M={:<2} N={:<4} K={:<4} a={alpha:.2} b={beta:.2} | {us:6.2} us | max_abs={max_abs:.2e} rms_rel={rms_rel:.2e}",
        kern.name, m, n, k
    );
    if rms_rel > 3e-3 || max_abs.is_nan() {
        return Err(format!("FP8 GEMV FAIL {} M={m} N={n} K={k}: max_abs={max_abs:e} rms_rel={rms_rel:e}", kern.name));
    }
    Ok(())
}

pub(super) fn check_fp8_hmma(ctx: &mut BenchCtx, m: u32, n: u32, k: u32, alpha: f32, beta: f32) -> Result<(), String> {
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0xA111, 0.125);
    let (w_u8, s_u8) = make_fp8_data(n as usize, k as usize, 0xA222);
    let (_, y0_f32) = make_lcg_f16((m * n) as usize, 0xA333, 0.25);
    let w_dq = dequant_fp8_block32(&w_u8, &s_u8, n as usize, k as usize);

    let mut y_ref = vec![0.0f32; (m * n) as usize];
    for rm in 0..m as usize {
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rm * k as usize + rk] * w_dq[rn * k as usize + rk];
            }
            y_ref[rm * n as usize + rn] = alpha * acc + beta * y0_f32[rm * n as usize + rn];
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w = ctx.dev.alloc_vram(w_u8.len())?;
    let id_s = ctx.dev.alloc_vram(s_u8.len())?;
    let id_y = ctx.dev.alloc_vram(y0_f32.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w, &w_u8)?;
    ctx.upload(id_s, &s_u8)?;
    ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;

    let mut params = Vec::with_capacity(48);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, n);
    push_u32(&mut params, k);
    push_f32(&mut params, alpha);
    push_f32(&mut params, beta);

    let kern = emit_fp8_hmma_64x64x32_sm70();
    let us = ctx.launch_k(&kern, n / 64, (m / 64) as u16, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);

    let max_abs = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
    let max_rel = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
    println!(
        "  [VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us:6.2} us | max_abs={max_abs:.2e} max_rel={max_rel:.2e}",
        kern.name
    );
    if max_rel > 1e-4 || max_abs.is_nan() {
        return Err(format!("FP8 HMMA FAIL {m}x{n}x{k}: max_abs={max_abs:e} max_rel={max_rel:e}"));
    }
    if m % 128 == 0 {
        ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;
        let k128 = emit_fp8_hmma_128x64x32_sm70();
        let us2 = ctx.launch_k(&k128, n / 64, (m / 128) as u16, 1, &params, 1)?;
        ctx.download(id_y, &mut y_bytes)?;
        let y_gpu2 = bytes_to_f32_vec(&y_bytes);
        let max_abs2 = y_gpu2.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let max_rel2 = y_gpu2.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
        println!(
            "  [VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us2:6.2} us | max_abs={max_abs2:.2e} max_rel={max_rel2:.2e}",
            k128.name
        );
        if max_rel2 > 1e-4 || max_abs2.is_nan() {
            return Err(format!("FP8 HMMA 128x64 FAIL {m}x{n}x{k}: max_abs={max_abs2:e} max_rel={max_rel2:e}"));
        }
    }
    if m % 128 == 0 && n % 128 == 0 {
        let k128x128 = emit_fp8_hmma_128x128x32_sm70();
        let mut first_b = Vec::new();
        let mut det = 0usize;
        let mut us3 = 0.0f64;
        for run in 0..10 {
            ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;
            us3 = ctx.launch_k(&k128x128, n / 128, (m / 128) as u16, 1, &params, 1)?;
            ctx.download(id_y, &mut y_bytes)?;
            if run == 0 {
                first_b = y_bytes.clone();
            } else if y_bytes != first_b {
                det += 1;
            }
        }
        let y_gpu3 = bytes_to_f32_vec(&first_b);
        let max_abs3 = y_gpu3.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let max_rel3 = y_gpu3.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
        println!(
            "  [PR6 VERIFY] {:<30} {m}x{n}x{k} a={alpha:.2} b={beta:.2} | {us3:6.2} us | max_abs={max_abs3:.2e} max_rel={max_rel3:.2e} det={det}/10",
            k128x128.name
        );
        if max_rel3 > 1e-4 || max_abs3.is_nan() || det > 0 {
            return Err(format!("FP8 HMMA 128x128 FAIL {m}x{n}x{k}: max_abs={max_abs3:e} max_rel={max_rel3:e} det={det}"));
        }
    }
    Ok(())
}

pub fn run_ds4_suite(gpu: Option<usize>, iters: usize, model_dir: Option<&str>) -> Result<(), String> {
    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== Phase 2 DeepSeek-V4.1-Flash MXFP4 + FP8 sm_70 Suite on GPU {} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    println!("\n--- 1. Exhaustive MXFP4 GEMV Correctness ---");
    check_mxfp4_gemv(&mut ctx, 1, 32, 32, 1.0, 0.0)?;
    check_mxfp4_gemv(&mut ctx, 1, 64, 576, 1.0, 0.0)?;
    check_mxfp4_gemv(&mut ctx, 1, 128, 1024, 1.25, 0.5)?;
    check_mxfp4_gemv(&mut ctx, 2, 64, 576, 0.75, 0.25)?;
    check_mxfp4_gemv(&mut ctx, 4, 64, 1024, 1.0, 0.0)?;
    check_mxfp4_gemv(&mut ctx, 6, 64, 576, 1.0, 0.0)?;
    check_mxfp4_gemv(&mut ctx, 8, 64, 256, 1.0, 0.5)?;

    println!("\n--- 2. Exhaustive Fused MoE SwiGLU + Down MXFP4 Correctness ---");
    check_mxfp4_moe_fused(&mut ctx, 1, 64, 128, 6)?;
    check_mxfp4_moe_fused(&mut ctx, 6, 64, 128, 6)?;

    println!("\n--- 3. Exhaustive MXFP4 HMMA.884 Prefill Correctness ---");
    check_mxfp4_hmma(&mut ctx, 64, 64, 32, 1.0, 0.0)?;
    check_mxfp4_hmma(&mut ctx, 64, 64, 32, 1.5, 0.25)?;
    check_mxfp4_hmma(&mut ctx, 128, 128, 64, 1.0, 0.0)?;
    check_mxfp4_hmma(&mut ctx, 128, 256, 96, 1.0, 0.0)?;
    check_mxfp4_hmma(&mut ctx, 128, 256, 96, 1.5, 0.25)?;

    println!("\n--- 4. Exhaustive FP8 (E4M3FN + ue8m0 32x32) GEMV & HMMA.884 Correctness ---");
    check_fp8_gemv(&mut ctx, 1, 32, 32, 1.0, 0.0)?;
    check_fp8_gemv(&mut ctx, 1, 64, 576, 1.0, 0.0)?;
    check_fp8_gemv(&mut ctx, 1, 128, 1280, 1.25, 0.5)?;
    check_fp8_gemv(&mut ctx, 6, 64, 576, 1.0, 0.0)?;
    check_fp8_hmma(&mut ctx, 64, 64, 32, 1.0, 0.0)?;
    check_fp8_hmma(&mut ctx, 128, 128, 64, 1.0, 0.0)?;
    check_fp8_hmma(&mut ctx, 128, 256, 96, 1.5, 0.25)?;

    println!("\n--- 5. Live V100S Benchmarks on Exact DeepSeek-V4.1-Flash Shapes ---");
    let bench_iters = iters.max(30);
    for &(m, n, k, label) in &[
        (1u32, 2304u32, 5120u32, "MoE w1/w3 full (M=1)"),
        (1, 576, 5120, "MoE w1/w3 TP=4 (M=1)"),
        (1, 5120, 2304, "MoE w2 full (M=1)"),
        (1, 5120, 576, "MoE w2 TP=4 (M=1)"),
        (6, 2304, 5120, "MoE w1/w3 full (DSpark M=6)"),
        (6, 576, 5120, "MoE w1/w3 TP=4 (DSpark M=6)"),
        (6, 5120, 576, "MoE w2 TP=4 (DSpark M=6)"),
    ] {
        let (x_f16, _) = make_lcg_f16((m * k) as usize, 1, 0.1);
        let (w_u8, s_u8) = make_mxfp4_data(n as usize, k as usize, 2);
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_u8.len())?;
        let id_s = ctx.dev.alloc_vram(s_u8.len())?;
        let id_y = ctx.dev.alloc_vram((m * n) as usize * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, &w_u8)?;
        ctx.upload(id_s, &s_u8)?;
        let mut params = Vec::with_capacity(48);
        push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut params, n);
        push_u32(&mut params, k);
        push_f32(&mut params, 1.0);
        push_f32(&mut params, 0.0);
        let kern = emit_mxfp4_gemv_sm70(m);
        let _ = ctx.launch_k(&kern, n / 4, 1, 1, &params, 5)?;
        let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, bench_iters)?;
        let bytes = (w_u8.len() + s_u8.len() + x_f16.len() * 2 + (m * n) as usize * 4) as f64;
        let gbs = bytes / (us * 1e-6) / 1e9;
        let fp16_floor_us = ((n as f64 * k as f64 * 2.0) / 1134e9) * 1e6;
        println!(
            "  [BENCH MXFP4 GEMV] {:<28} {:7.2} us | {:6.1} GB/s | {:.2}x vs FP16 floor ({:.1} us)",
            label, us, gbs, fp16_floor_us / us, fp16_floor_us
        );
    }

    for &m in &[1u32, 6u32] {
        let n = 576u32;
        let k = 5120u32;
        let top_k = 6u32;
        let w1_stride = (n * (k / 2)) as usize;
        let s1_stride = (n * (k / 32)) as usize;
        let w2_stride = (k * (n / 2)) as usize;
        let s2_stride = (k * (n / 32)) as usize;
        let id_x = ctx.dev.alloc_vram((m * k) as usize * 2)?;
        let id_w1 = ctx.dev.alloc_vram(top_k as usize * w1_stride)?;
        let id_s1 = ctx.dev.alloc_vram(top_k as usize * s1_stride)?;
        let id_w3 = ctx.dev.alloc_vram(top_k as usize * w1_stride)?;
        let id_s3 = ctx.dev.alloc_vram(top_k as usize * s1_stride)?;
        let id_w2 = ctx.dev.alloc_vram(top_k as usize * w2_stride)?;
        let id_s2 = ctx.dev.alloc_vram(top_k as usize * s2_stride)?;
        let id_h = ctx.dev.alloc_vram((top_k * m * n) as usize * 2)?;
        let id_y = ctx.dev.alloc_vram((m * k) as usize * 4)?;
        let id_eids = ctx.dev.alloc_vram(top_k as usize * 4)?;
        let id_rw = ctx.dev.alloc_vram((m * top_k) as usize * 4)?;
        let eids: Vec<u32> = (0..top_k).collect();
        let rws = vec![0.25f32; (m * top_k) as usize];
        ctx.upload(id_eids, u32_slice_as_bytes(&eids))?;
        ctx.upload(id_rw, f32_slice_as_bytes(&rws))?;

        let mut p_sw = Vec::with_capacity(80);
        push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_s1).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_s3).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_eids).gpu_va);
        push_u32(&mut p_sw, n);
        push_u32(&mut p_sw, k);
        push_u32(&mut p_sw, w1_stride as u32);
        push_u32(&mut p_sw, s1_stride as u32);
        push_f32(&mut p_sw, 10.0);
        push_f32(&mut p_sw, -10.0);

        let mut p_dn = Vec::with_capacity(68);
        push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_s2).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_y).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_eids).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_rw).gpu_va);
        push_u32(&mut p_dn, k);
        push_u32(&mut p_dn, n);
        push_u32(&mut p_dn, w2_stride as u32);
        push_u32(&mut p_dn, s2_stride as u32);
        push_u32(&mut p_dn, top_k);

        let k_sw = emit_mxfp4_moe_swiglu_gemv_sm70(m);
        let k_dn = emit_mxfp4_moe_down_gemv_sm70(m);
        let _ = ctx.launch_k(&k_sw, n / 4, top_k as u16, 1, &p_sw, 5)?;
        let us_sw = ctx.launch_k(&k_sw, n / 4, top_k as u16, 1, &p_sw, bench_iters)?;
        let _ = ctx.launch_k(&k_dn, k / 4, 1, 1, &p_dn, 5)?;
        let us_dn = ctx.launch_k(&k_dn, k / 4, 1, 1, &p_dn, bench_iters)?;
        let tot_bytes = (top_k as usize) * (2 * (w1_stride + s1_stride) + (w2_stride + s2_stride));
        let tot_us = us_sw + us_dn;
        let gbs = (tot_bytes as f64) / (tot_us * 1e-6) / 1e9;
        println!(
            "  [BENCH 6-EXP FUSED TP=4] M={m} | SwiGLU={us_sw:6.1} us + Down={us_dn:6.1} us = {tot_us:6.1} us/layer ({gbs:6.1} GB/s, 40L = {:.2} ms)",
            tot_us * 40.0 / 1000.0
        );
    }

    for &(m, n, k, label) in &[
        (1u32, 1280u32, 5120u32, "Attn wq_a (M=1)"),
        (1, 8192, 1280, "Attn wq_b TP=4 (M=1)"),
        (1, 2048, 4096, "Attn wo_a TP=4 (M=1)"),
        (1, 5120, 2048, "Attn wo_b TP=4 (M=1)"),
        (1, 2304, 5120, "Shared w1/w3 full (M=1)"),
        (1, 576, 5120, "Shared w1/w3 TP=4 (M=1)"),
        (6, 8192, 1280, "Attn wq_b TP=4 (DSpark M=6)"),
    ] {
        let (x_f16, _) = make_lcg_f16((m * k) as usize, 3, 0.1);
        let (w_u8, s_u8) = make_fp8_data(n as usize, k as usize, 4);
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(w_u8.len())?;
        let id_s = ctx.dev.alloc_vram(s_u8.len())?;
        let id_y = ctx.dev.alloc_vram((m * n) as usize * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, &w_u8)?;
        ctx.upload(id_s, &s_u8)?;
        let mut params = Vec::with_capacity(48);
        push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut params, n);
        push_u32(&mut params, k);
        push_f32(&mut params, 1.0);
        push_f32(&mut params, 0.0);
        let kern = emit_fp8_gemv_sm70(m);
        let _ = ctx.launch_k(&kern, n / 4, 1, 1, &params, 5)?;
        let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, bench_iters)?;
        let bytes = (w_u8.len() + s_u8.len() + x_f16.len() * 2 + (m * n) as usize * 4) as f64;
        let gbs = bytes / (us * 1e-6) / 1e9;
        println!(
            "  [BENCH FP8 GEMV]   {:<28} {:7.2} us | {:6.1} GB/s",
            label, us, gbs
        );
    }

    for &(m, n, k, is_fp8, label) in &[
        (1024u32, 2304u32, 5120u32, false, "MXFP4 Prefill 1024x2304x5120"),
        (2048, 2304, 5120, false, "MXFP4 Prefill 2048x2304x5120"),
        (1024, 5120, 2304, false, "MXFP4 Prefill 1024x5120x2304"),
        (1024, 8192, 1280, true, "FP8 Prefill wq_b 1024x8192x1280"),
        (2048, 5120, 2304, true, "FP8 Prefill 2048x5120x2304"),
        (2048, 2304, 5120, true, "FP8 Prefill 2048x2304x5120"),
    ] {
        let id_x = ctx.dev.alloc_vram((m * k) as usize * 2)?;
        let id_w = ctx.dev.alloc_vram(if is_fp8 { (n * k) as usize } else { (n * k / 2) as usize })?;
        let id_s = ctx.dev.alloc_vram(if is_fp8 { ((n / 32) * (k / 32)) as usize } else { (n * (k / 32)) as usize })?;
        let id_y = ctx.dev.alloc_vram((m * n) as usize * 4)?;
        let mut params = Vec::with_capacity(52);
        push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut params, n);
        push_u32(&mut params, k);
        push_f32(&mut params, 1.0);
        push_f32(&mut params, 0.0);
        if !is_fp8 {
            push_u32(&mut params, m);
        }
        let kern = if is_fp8 { emit_fp8_hmma_64x64x32_sm70() } else { emit_mxfp4_hmma_64x64x32_sm70() };
        let _ = ctx.launch_k(&kern, n / 64, (m / 64) as u16, 1, &params, 3)?;
        let us = ctx.launch_k(&kern, n / 64, (m / 64) as u16, 1, &params, 20)?;
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let tflops = flops / (us * 1e-6) / 1e12;
        println!(
            "  [BENCH HMMA 64x64] {:<34} {:7.3} ms | {:6.2} TFLOP/s",
            label,
            us / 1000.0,
            tflops
        );
        let k128 = if is_fp8 { emit_fp8_hmma_128x64x32_sm70() } else { emit_mxfp4_hmma_128x64x32_sm70() };
        let _ = ctx.launch_k(&k128, n / 64, (m / 128) as u16, 1, &params, 3)?;
        let us2 = ctx.launch_k(&k128, n / 64, (m / 128) as u16, 1, &params, 20)?;
        let tflops2 = flops / (us2 * 1e-6) / 1e12;
        println!(
            "  [BENCH HMMA 128x64]{:<34} {:7.3} ms | {:6.2} TFLOP/s (+{:.1}%)",
            label,
            us2 / 1000.0,
            tflops2,
            (tflops2 / tflops - 1.0) * 100.0
        );
    }

    if let Some(dir) = model_dir {
        println!("\n--- 6. REAL DeepSeek-V4.1-Flash-1214 SafeTensors Zero-Copy Verification ({dir}) ---");
        let shard9 = format!("{dir}/model-00009-of-00048.safetensors");
        let set = SafeTensorsSet::open_file(&shard9)?;
        println!("  Opened {} ({} tensors, zero-copy mmap)", shard9, set.tensors.len());

        let (wi, wb) = set.bytes("layers.6.ffn.experts.0.w1.weight")?;
        let (si, sb) = set.bytes("layers.6.ffn.experts.0.w1.scale")?;
        let (n, k) = (wi.shape[0] as u32, (wi.shape[1] * 2) as u32);
        let (min_s, max_s) = sb.iter().fold((255u8, 0u8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        println!(
            "  Real MXFP4 tensor layers.6.ffn.experts.0.w1: shape=[{n}, {k}], scale shape={:?}, ue8m0 range=[{min_s}..{max_s}] (2^{}..2^{})",
            si.shape,
            min_s as i32 - 127,
            max_s as i32 - 127
        );

        let (x_f16, x_f32) = make_lcg_f16(k as usize, 0xCAFE, 0.25);
        let w_dq = dequant_mxfp4(wb, sb, n as usize, k as usize);
        let mut y_ref = vec![0.0f32; n as usize];
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rk] * w_dq[rn * k as usize + rk];
            }
            y_ref[rn] = acc;
        }
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(wb.len())?;
        let id_s = ctx.dev.alloc_vram(sb.len())?;
        let id_y = ctx.dev.alloc_vram(n as usize * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, wb)?;
        ctx.upload(id_s, sb)?;
        let mut params = Vec::with_capacity(48);
        push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_s).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut params, n);
        push_u32(&mut params, k);
        push_f32(&mut params, 1.0);
        push_f32(&mut params, 0.0);
        let kern = emit_mxfp4_gemv_sm70(1);
        let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, 1)?;
        let mut y_bytes = vec![0u8; n as usize * 4];
        ctx.download(id_y, &mut y_bytes)?;
        let y_gpu = bytes_to_f32_vec(&y_bytes);
        let max_abs = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let rms_y = (y_ref.iter().map(|&r| (r as f64) * (r as f64)).sum::<f64>() / (y_ref.len() as f64)).sqrt().max(1e-3) as f32;
        let rms_rel = max_abs / rms_y;
        println!(
            "  [REAL WEIGHT MXFP4] layers.6.ffn.experts.0.w1 (2304x5120) | {us:.2} us | max_abs={max_abs:.2e} rms_rel={rms_rel:.2e}"
        );
        if rms_rel > 3e-3 || max_abs.is_nan() {
            return Err(format!("REAL MXFP4 weight verify FAIL: max_abs={max_abs:e} rms_rel={rms_rel:e}"));
        }

        let (fwi, fwb) = set.bytes("layers.6.ffn.shared_experts.w1.weight")?;
        let (fsi, fsb) = set.bytes("layers.6.ffn.shared_experts.w1.scale")?;
        let (fn_, fk) = (fwi.shape[0] as u32, fwi.shape[1] as u32);
        let (fmin_s, fmax_s) = fsb.iter().fold((255u8, 0u8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        println!(
            "  Real FP8 tensor layers.6.ffn.shared_experts.w1: shape=[{fn_}, {fk}], scale shape={:?}, ue8m0 range=[{fmin_s}..{fmax_s}]",
            fsi.shape
        );
        let fw_dq = dequant_fp8_block32(fwb, fsb, fn_ as usize, fk as usize);
        let mut fy_ref = vec![0.0f32; fn_ as usize];
        for rn in 0..fn_ as usize {
            let mut acc = 0.0f32;
            for rk in 0..fk as usize {
                acc += x_f32[rk] * fw_dq[rn * fk as usize + rk];
            }
            fy_ref[rn] = acc;
        }
        let fid_w = ctx.dev.alloc_vram(fwb.len())?;
        let fid_s = ctx.dev.alloc_vram(fsb.len())?;
        let fid_y = ctx.dev.alloc_vram(fn_ as usize * 4)?;
        ctx.upload(fid_w, fwb)?;
        ctx.upload(fid_s, fsb)?;
        let mut fparams = Vec::with_capacity(48);
        push_u64(&mut fparams, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut fparams, ctx.dev.buf(fid_w).gpu_va);
        push_u64(&mut fparams, ctx.dev.buf(fid_s).gpu_va);
        push_u64(&mut fparams, ctx.dev.buf(fid_y).gpu_va);
        push_u32(&mut fparams, fn_);
        push_u32(&mut fparams, fk);
        push_f32(&mut fparams, 1.0);
        push_f32(&mut fparams, 0.0);
        let fkern = emit_fp8_gemv_sm70(1);
        let fus = ctx.launch_k(&fkern, fn_ / 4, 1, 1, &fparams, 1)?;
        let mut fy_bytes = vec![0u8; fn_ as usize * 4];
        ctx.download(fid_y, &mut fy_bytes)?;
        let fy_gpu = bytes_to_f32_vec(&fy_bytes);
        let fmax_abs = fy_gpu.iter().zip(fy_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        let frms_y = (fy_ref.iter().map(|&r| (r as f64) * (r as f64)).sum::<f64>() / (fy_ref.len() as f64)).sqrt().max(1e-3) as f32;
        let frms_rel = fmax_abs / frms_y;
        println!(
            "  [REAL WEIGHT FP8]   layers.6.ffn.shared_experts.w1 (2304x5120) | {fus:.2} us | max_abs={fmax_abs:.2e} rms_rel={frms_rel:.2e}"
        );
        if frms_rel > 3e-3 || fmax_abs.is_nan() {
            return Err(format!("REAL FP8 weight verify FAIL: max_abs={fmax_abs:e} rms_rel={frms_rel:e}"));
        }
    }

    println!("\n=== ALL PHASE 2 MXFP4 + FP8 SILICON TESTS PASSED! ===");
    Ok(())
}


fn cpu_mla_sparse_attn(
    q_f32: &[f32],      // [M, H, 512]
    kv_f32: &[f32],     // [N_kv, 512]
    sink: &[f32],       // [H]
    topk_idxs: &[i32],  // [M, topk]
    m: usize,
    h: usize,
    topk: usize,
    scale: f32,
) -> Vec<f32> {
    let hd = 512usize;
    let mut out = vec![0.0f32; m * h * hd];
    for qi in 0..m {
        for hi in 0..h {
            let q_off = (qi * h + hi) * hd;
            let mut scores = Vec::with_capacity(topk);
            let mut m_max = -1.0e30f64;
            for slot in 0..topk {
                let idx = topk_idxs[qi * topk + slot];
                if idx < 0 {
                    scores.push(f64::NEG_INFINITY);
                } else {
                    let kv_off = (idx as usize) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (q_f32[q_off + d] as f64) * (kv_f32[kv_off + d] as f64);
                    }
                    let sc = dot * (scale as f64);
                    if sc > m_max {
                        m_max = sc;
                    }
                    scores.push(sc);
                }
            }
            let mut acc = vec![0.0f64; hd];
            let mut l_sum = 0.0f64;
            for (slot, &sc) in scores.iter().enumerate() {
                if sc.is_finite() {
                    let p = (sc - m_max).exp();
                    l_sum += p;
                    let kv_off = (topk_idxs[qi * topk + slot] as usize) * hd;
                    for d in 0..hd {
                        acc[d] += p * (kv_f32[kv_off + d] as f64);
                    }
                }
            }
            let sink_p = if sink[hi].is_finite() {
                ((sink[hi] as f64) - m_max).exp()
            } else {
                0.0
            };
            l_sum += sink_p;
            let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
            for d in 0..hd {
                out[q_off + d] = f16_to_f32(f32_to_f16((acc[d] * inv_l) as f32));
            }
        }
    }
    out
}

fn check_mla_attn(
    ctx: &mut BenchCtx,
    m: u32,
    h: u32,
    n_kv: u32,
    topk: u32,
    num_splits: u32,
    all_masked_last_row: bool,
    neg_inf_sink: bool,
) -> Result<(), String> {
    let hd = 512usize;
    let scale = (hd as f32).powf(-0.5);
    let (q_f16, q_f32) = make_lcg_f16((m * h) as usize * hd, 0xB101 + m as u64, 0.25);
    let (kv_f16, kv_f32) = make_lcg_f16((n_kv as usize) * hd, 0xB202 + topk as u64, 0.25);
    let sink: Vec<f32> = (0..h as usize)
        .map(|hi| {
            if neg_inf_sink {
                f32::NEG_INFINITY
            } else {
                -0.8 + 0.15 * (hi as f32)
            }
        })
        .collect();
    let mut topk_idxs = vec![-1i32; (m * topk) as usize];
    let mut rng = 0xB303u64 ^ ((m as u64) << 16) ^ (topk as u64);
    for qi in 0..m as usize {
        if all_masked_last_row && qi == (m as usize) - 1 {
            continue;
        }
        for slot in 0..topk as usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(11);
            // Make ~20% of slots -1 (masked) to stress masking in every block-8!
            if ((rng >> 56) & 7) == 0 {
                topk_idxs[qi * topk as usize + slot] = -1;
            } else {
                topk_idxs[qi * topk as usize + slot] = ((rng >> 32) as u32 % n_kv) as i32;
            }
        }
    }

    let o_ref = cpu_mla_sparse_attn(&q_f32, &kv_f32, &sink, &topk_idxs, m as usize, h as usize, topk as usize, scale);

    let id_q = ctx.dev.alloc_vram(q_f16.len() * 2)?;
    let id_kv = ctx.dev.alloc_vram(kv_f16.len() * 2)?;
    let id_sink = ctx.dev.alloc_vram(sink.len() * 4)?;
    let id_topk = ctx.dev.alloc_vram(topk_idxs.len() * 4)?;
    let id_o = ctx.dev.alloc_vram((m * h) as usize * hd * 2)?;
    ctx.upload(id_q, f16_slice_as_bytes(&q_f16))?;
    ctx.upload(id_kv, f16_slice_as_bytes(&kv_f16))?;
    ctx.upload(id_sink, f32_slice_as_bytes(&sink))?;
    ctx.upload(id_topk, i32_slice_as_bytes(&topk_idxs))?;

    let us = if num_splits == 0 {
        let mut params = Vec::with_capacity(76);
        push_u64(&mut params, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_kv).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_o).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_sink).gpu_va);
        push_u64(&mut params, ctx.dev.buf(id_topk).gpu_va);
        push_u64(&mut params, 0);
        push_u32(&mut params, h);
        push_u32(&mut params, topk);
        push_f32(&mut params, scale);
        push_u32(&mut params, m);
        push_u32(&mut params, topk);
        push_u32(&mut params, 0x7FFF_FFFF);
        push_u64(&mut params, 0);
        let k = emit_mla_sparse_attn_sm70(false);
        ctx.launch_k(&k, m, (h / 8) as u16, 1, &params, 1)?
    } else {
        let kv_per_split = (((topk + num_splits - 1) / num_splits + 7) / 8) * 8;
        let id_opart = ctx.dev.alloc_vram((num_splits * m * h) as usize * hd * 4)?;
        let id_ml = ctx.dev.alloc_vram((num_splits * m * h) as usize * 8)?;

        let mut p1 = Vec::with_capacity(76);
        push_u64(&mut p1, ctx.dev.buf(id_q).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_kv).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_opart).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_sink).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_topk).gpu_va);
        push_u64(&mut p1, ctx.dev.buf(id_ml).gpu_va);
        push_u32(&mut p1, h);
        push_u32(&mut p1, topk);
        push_f32(&mut p1, scale);
        push_u32(&mut p1, m);
        push_u32(&mut p1, kv_per_split);
        push_u32(&mut p1, 0x7FFF_FFFF);
        push_u64(&mut p1, 0);
        let k1 = emit_mla_sparse_attn_sm70(true);
        let us1 = ctx.launch_k(&k1, m, (h / 8) as u16, num_splits as u16, &p1, 1)?;

        let mut p2 = Vec::with_capacity(44);
        push_u64(&mut p2, ctx.dev.buf(id_opart).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_ml).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_sink).gpu_va);
        push_u64(&mut p2, ctx.dev.buf(id_o).gpu_va);
        push_u32(&mut p2, m);
        push_u32(&mut p2, h);
        push_u32(&mut p2, num_splits);
        let k2 = emit_mla_split_merge_sm70();
        let us2 = ctx.launch_k(&k2, m, h as u16, 1, &p2, 1)?;
        us1 + us2
    };

    let mut o_bytes = vec![0u8; o_ref.len() * 2];
    ctx.download(id_o, &mut o_bytes)?;
    let o_gpu: Vec<f32> = bytes_to_u16_vec(&o_bytes).into_iter().map(f16_to_f32).collect();

    let mut max_abs = 0.0f32;
    let mut worst = (0usize, 0.0f32, 0.0f32);
    for (idx, (&g, &r)) in o_gpu.iter().zip(o_ref.iter()).enumerate() {
        let d = (g - r).abs();
        if d > max_abs || g.is_nan() {
            max_abs = if g.is_nan() { f32::NAN } else { d };
            worst = (idx, g, r);
            if g.is_nan() {
                break;
            }
        }
    }
    let mode_lbl = if num_splits == 0 {
        "direct".to_string()
    } else {
        format!("split={num_splits}")
    };
    println!(
        "  [VERIFY MLA] {:<9} M={m} H={h:<2} topk={topk:<3} allmask={:<5} -inf={:<5} | {us:6.2} us | max_abs={max_abs:.2e}",
        mode_lbl, all_masked_last_row, neg_inf_sink
    );
    if max_abs > 3e-3 || max_abs.is_nan() {
        return Err(format!(
            "MLA FAIL ({mode_lbl} M={m} H={h} topk={topk}): worst idx={} gpu={} ref={} max_abs={max_abs:e}",
            worst.0, worst.1, worst.2
        ));
    }
    Ok(())
}

fn check_rmsnorm(ctx: &mut BenchCtx, m: u32, d: u32, x_is_f16: bool) -> Result<(), String> {
    let eps = 1e-20f32;
    let (x_f16, x_f32) = make_lcg_f16((m * d) as usize, 0xC101 + d as u64, 0.25);
    let (w_bf16, w_f32) = make_lcg_bf16(d as usize, 0xC202 + d as u64, 0.125);

    let mut y_ref = vec![0.0f32; (m * d) as usize];
    for rm in 0..m as usize {
        let row = &x_f32[rm * d as usize..(rm + 1) * d as usize];
        let mean_sq = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
        let rstd = 1.0 / (mean_sq + eps as f64).sqrt();
        for rd in 0..d as usize {
            let val = ((row[rd] as f64) * rstd * (w_f32[rd] as f64)) as f32;
            y_ref[rm * d as usize + rd] = f16_to_f32(f32_to_f16(val));
        }
    }

    let id_x = ctx.dev.alloc_vram(if x_is_f16 { x_f16.len() * 2 } else { x_f32.len() * 4 })?;
    let id_w = ctx.dev.alloc_vram(w_bf16.len() * 2)?;
    let id_y = ctx.dev.alloc_vram((m * d) as usize * 2)?;
    if x_is_f16 {
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    } else {
        ctx.upload(id_x, f32_slice_as_bytes(&x_f32))?;
    }
    ctx.upload(id_w, f16_slice_as_bytes(&w_bf16))?;

    let mut params = Vec::with_capacity(36);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, d);
    push_f32(&mut params, 1.0 / (d as f32));
    push_f32(&mut params, eps);

    let kern = emit_rmsnorm_bf16w_to_f16_sm70(x_is_f16);
    let us = ctx.launch_k(&kern, m, 1, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 2];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu: Vec<f32> = bytes_to_u16_vec(&y_bytes).into_iter().map(f16_to_f32).collect();
    let max_abs = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
    println!(
        "  [VERIFY] {:<35} M={m} D={d:<4} | {us:6.2} us | max_abs={max_abs:.2e}",
        kern.name
    );
    if max_abs > 3e-3 || max_abs.is_nan() {
        return Err(format!("RMSNorm FAIL {} M={m} D={d}: max_abs={max_abs:e}", kern.name));
    }
    Ok(())
}

fn check_rope(ctx: &mut BenchCtx, m: u32, h: u32, head_dim: u32) -> Result<(), String> {
    let max_pos = 128usize;
    let (x_f16, x_f32) = make_lcg_f16((m * h * head_dim) as usize, 0xD101 + h as u64, 0.25);
    let mut cos_sin = vec![0.0f32; max_pos * 32 * 2];
    for pos in 0..max_pos {
        for p in 0..32 {
            let theta = (pos as f64) * 10000.0f64.powf(-(2.0 * p as f64) / 64.0);
            cos_sin[(pos * 32 + p) * 2] = theta.cos() as f32;
            cos_sin[(pos * 32 + p) * 2 + 1] = theta.sin() as f32;
        }
    }
    let pos_ids: Vec<u32> = (0..m).map(|i| (i * 17 + 5) % (max_pos as u32)).collect();

    let mut fwd_ref = x_f32.clone();
    let rope_start = (head_dim - 64) as usize;
    for mi in 0..m as usize {
        let pos = pos_ids[mi] as usize;
        for hi in 0..h as usize {
            let base = (mi * h as usize + hi) * head_dim as usize + rope_start;
            for p in 0..32 {
                let c = cos_sin[(pos * 32 + p) * 2];
                let s = cos_sin[(pos * 32 + p) * 2 + 1];
                let x0 = x_f32[base + p * 2];
                let x1 = x_f32[base + p * 2 + 1];
                fwd_ref[base + p * 2] = f16_to_f32(f32_to_f16(x0 * c - x1 * s));
                fwd_ref[base + p * 2 + 1] = f16_to_f32(f32_to_f16(x0 * s + x1 * c));
            }
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_cs = ctx.dev.alloc_vram(cos_sin.len() * 4)?;
    let id_pos = ctx.dev.alloc_vram(pos_ids.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_cs, f32_slice_as_bytes(&cos_sin))?;
    ctx.upload(id_pos, u32_slice_as_bytes(&pos_ids))?;

    let kern = emit_rope_inplace_f16_sm70();
    let gy = ((h + 7) / 8) as u16;
    let mut p_fwd = Vec::with_capacity(40);
    push_u64(&mut p_fwd, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut p_fwd, ctx.dev.buf(id_cs).gpu_va);
    push_u64(&mut p_fwd, ctx.dev.buf(id_pos).gpu_va);
    push_u32(&mut p_fwd, h);
    push_u32(&mut p_fwd, head_dim);
    push_u32(&mut p_fwd, 0);
    let us_fwd = ctx.launch_k(&kern, m, gy, 1, &p_fwd, 1)?;
    let mut out_bytes = vec![0u8; x_f16.len() * 2];
    ctx.download(id_x, &mut out_bytes)?;
    let fwd_gpu: Vec<f32> = bytes_to_u16_vec(&out_bytes).into_iter().map(f16_to_f32).collect();
    let max_fwd = fwd_gpu.iter().zip(fwd_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);

    // Now run inverse conjugate (inverse = 1) in-place and verify round-trip inv(fwd(x)) == x!
    let mut p_inv = p_fwd.clone();
    p_inv[32..36].copy_from_slice(&1u32.to_le_bytes());
    let us_inv = ctx.launch_k(&kern, m, gy, 1, &p_inv, 1)?;
    ctx.download(id_x, &mut out_bytes)?;
    let rt_gpu: Vec<f32> = bytes_to_u16_vec(&out_bytes).into_iter().map(f16_to_f32).collect();
    let max_rt = rt_gpu.iter().zip(x_f32.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);

    println!(
        "  [VERIFY] {:<28} M={m} H={h:<2} hd={head_dim} | fwd={us_fwd:5.2}us inv={us_inv:5.2}us | max_fwd={max_fwd:.2e} max_rt={max_rt:.2e}",
        kern.name
    );
    if max_fwd > 2e-3 || max_rt > 3e-3 || max_fwd.is_nan() || max_rt.is_nan() {
        return Err(format!("RoPE FAIL M={m} H={h}: max_fwd={max_fwd:e} max_rt={max_rt:e}"));
    }
    Ok(())
}

fn check_bf16_gemv(ctx: &mut BenchCtx, m: u32, n: u32, k: u32, alpha: f32, beta: f32) -> Result<(), String> {
    let (x_f16, x_f32) = make_lcg_f16((m * k) as usize, 0xE101 + m as u64, 0.125);
    let (w_bf16, w_f32) = make_lcg_bf16((n * k) as usize, 0xE202 + n as u64, 0.125);
    let (_, y0_f32) = make_lcg_f16((m * n) as usize, 0xE303, 0.25);

    let mut y_ref = vec![0.0f32; (m * n) as usize];
    for rm in 0..m as usize {
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rm * k as usize + rk] * w_f32[rn * k as usize + rk];
            }
            y_ref[rm * n as usize + rn] = alpha * acc + beta * y0_f32[rm * n as usize + rn];
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w = ctx.dev.alloc_vram(w_bf16.len() * 2)?;
    let id_y = ctx.dev.alloc_vram(y0_f32.len() * 4)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w, f16_slice_as_bytes(&w_bf16))?;
    ctx.upload(id_y, f32_slice_as_bytes(&y0_f32))?;

    let mut params = Vec::with_capacity(40);
    push_u64(&mut params, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_w).gpu_va);
    push_u64(&mut params, ctx.dev.buf(id_y).gpu_va);
    push_u32(&mut params, n);
    push_u32(&mut params, k);
    push_f32(&mut params, alpha);
    push_f32(&mut params, beta);

    let kern = emit_bf16_gemv_sm70(m);
    let us = ctx.launch_k(&kern, n / 4, 1, 1, &params, 1)?;
    let mut y_bytes = vec![0u8; y_ref.len() * 4];
    ctx.download(id_y, &mut y_bytes)?;
    let y_gpu = bytes_to_f32_vec(&y_bytes);
    let max_abs = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
    let max_rel = y_gpu.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0)).fold(0.0f32, f32::max);
    println!(
        "  [VERIFY] {:<26} M={m} N={n:<4} K={k:<4} a={alpha:.2} b={beta:.2} | {us:6.2} us | max_abs={max_abs:.2e} max_rel={max_rel:.2e}",
        kern.name
    );
    if max_rel > 1e-4 || max_abs.is_nan() {
        return Err(format!("BF16 GEMV FAIL {} M={m}: max_abs={max_abs:e} max_rel={max_rel:e}", kern.name));
    }
    Ok(())
}

fn check_hc_pre_post(ctx: &mut BenchCtx, m: u32, d: u32) -> Result<(), String> {
    let (_, x_f32) = make_lcg_f16((m * 4 * d) as usize, 0xF101 + m as u64, 0.25);
    let (_, pre) = make_lcg_f16((m * 4) as usize, 0xF202, 0.125);
    let (_, post) = make_lcg_f16((m * 4) as usize, 0xF303, 0.125);
    let (_, comb) = make_lcg_f16((m * 16) as usize, 0xF404, 0.125);
    let (_, sub) = make_lcg_f16((m * d) as usize, 0xF505, 0.25);

    let mut pre_ref = vec![0.0f32; (m * d) as usize];
    for mi in 0..m as usize {
        for di in 0..d as usize {
            let mut acc = 0.0f32;
            for c in 0..4 {
                acc += pre[mi * 4 + c] * x_f32[(mi * 4 + c) * d as usize + di];
            }
            pre_ref[mi * d as usize + di] = acc;
        }
    }
    let mut post_ref = vec![0.0f32; (m * 4 * d) as usize];
    for mi in 0..m as usize {
        for c in 0..4 {
            for di in 0..d as usize {
                let mut acc = post[mi * 4 + c] * sub[mi * d as usize + di];
                for k in 0..4 {
                    acc += comb[mi * 16 + k * 4 + c] * x_f32[(mi * 4 + k) * d as usize + di];
                }
                post_ref[(mi * 4 + c) * d as usize + di] = acc;
            }
        }
    }

    let id_x = ctx.dev.alloc_vram(x_f32.len() * 4)?;
    let id_pre = ctx.dev.alloc_vram(pre.len() * 4)?;
    let id_post = ctx.dev.alloc_vram(post.len() * 4)?;
    let id_comb = ctx.dev.alloc_vram(comb.len() * 4)?;
    let id_sub = ctx.dev.alloc_vram(sub.len() * 4)?;
    let id_ypre = ctx.dev.alloc_vram(pre_ref.len() * 4)?;
    let id_ypost = ctx.dev.alloc_vram(post_ref.len() * 4)?;
    ctx.upload(id_x, f32_slice_as_bytes(&x_f32))?;
    ctx.upload(id_pre, f32_slice_as_bytes(&pre))?;
    ctx.upload(id_post, f32_slice_as_bytes(&post))?;
    ctx.upload(id_comb, f32_slice_as_bytes(&comb))?;
    ctx.upload(id_sub, f32_slice_as_bytes(&sub))?;

    let mut p_pre = Vec::with_capacity(28);
    push_u64(&mut p_pre, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut p_pre, ctx.dev.buf(id_pre).gpu_va);
    push_u64(&mut p_pre, ctx.dev.buf(id_ypre).gpu_va);
    push_u32(&mut p_pre, d);
    let k_pre = emit_hc_pre_f32_sm70();
    let us_pre = ctx.launch_k(&k_pre, d / 256, m as u16, 1, &p_pre, 1)?;
    let mut b_pre = vec![0u8; pre_ref.len() * 4];
    ctx.download(id_ypre, &mut b_pre)?;
    let g_pre = bytes_to_f32_vec(&b_pre);
    let err_pre = g_pre.iter().zip(pre_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);

    let mut p_post = Vec::with_capacity(44);
    push_u64(&mut p_post, ctx.dev.buf(id_sub).gpu_va);
    push_u64(&mut p_post, ctx.dev.buf(id_x).gpu_va);
    push_u64(&mut p_post, ctx.dev.buf(id_post).gpu_va);
    push_u64(&mut p_post, ctx.dev.buf(id_comb).gpu_va);
    push_u64(&mut p_post, ctx.dev.buf(id_ypost).gpu_va);
    push_u32(&mut p_post, d);
    let k_post = emit_hc_post_f32_sm70();
    let us_post = ctx.launch_k(&k_post, d / 256, m as u16, 1, &p_post, 1)?;
    let mut b_post = vec![0u8; post_ref.len() * 4];
    ctx.download(id_ypost, &mut b_post)?;
    let g_post = bytes_to_f32_vec(&b_post);
    let err_post = g_post.iter().zip(post_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);

    println!(
        "  [VERIFY] HC pre/post M={m} D={d} | pre={us_pre:5.2}us (max_abs={err_pre:.2e}) | post={us_post:5.2}us (max_abs={err_post:.2e})"
    );
    if err_pre > 1e-5 || err_post > 1e-5 || err_pre.is_nan() || err_post.is_nan() {
        return Err(format!("HC FAIL M={m}: err_pre={err_pre:e} err_post={err_post:e}"));
    }
    Ok(())
}

pub fn run_mla_ops_suite(gpu: Option<usize>, iters: usize, model_dir: Option<&str>) -> Result<(), String> {
    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== Step 4: DeepSeek-V4.1-Flash MLA FlashAttention/FlashDecoding + Transformer Ops on GPU {} ({}) ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    println!("\n--- 1. MLA Sparse Attention (Direct + Split-KV FlashDecoding + Merge) ---");
    check_mla_attn(&mut ctx, 1, 16, 64, 8, 0, false, false)?;
    check_mla_attn(&mut ctx, 1, 16, 256, 128, 0, false, false)?;
    check_mla_attn(&mut ctx, 1, 16, 1024, 640, 0, false, false)?;
    check_mla_attn(&mut ctx, 6, 16, 1024, 640, 0, true, false)?; // last row ALL -1 masked!
    check_mla_attn(&mut ctx, 2, 16, 64, 32, 0, true, true)?; // all -1 AND -inf sink -> exact 0.0, no NaN!
    check_mla_attn(&mut ctx, 1, 16, 1024, 640, 1, false, false)?;
    check_mla_attn(&mut ctx, 1, 16, 1024, 640, 4, false, false)?;
    check_mla_attn(&mut ctx, 1, 16, 1024, 640, 8, false, false)?;
    check_mla_attn(&mut ctx, 6, 16, 1024, 640, 4, true, false)?;
    check_mla_attn(&mut ctx, 2, 16, 64, 24, 8, true, true)?; // trailing empty splits + -inf sink!

    println!("\n--- 2. RMSNorm (FP32/FP16 -> FP16, BF16 weights, eps=1e-20) ---");
    check_rmsnorm(&mut ctx, 1, 512, false)?;
    check_rmsnorm(&mut ctx, 1, 1280, true)?;
    check_rmsnorm(&mut ctx, 6, 5120, false)?;
    check_rmsnorm(&mut ctx, 6, 5120, true)?;

    println!("\n--- 3. Complex RoPE (rope_dim=64, forward + inverse conjugate round-trip) ---");
    check_rope(&mut ctx, 1, 1, 512)?;
    check_rope(&mut ctx, 1, 16, 512)?;
    check_rope(&mut ctx, 6, 16, 512)?;
    check_rope(&mut ctx, 6, 1, 128)?;

    println!("\n--- 4. BF16 GEMV (router gate / lm_head / hc_fn) ---");
    check_bf16_gemv(&mut ctx, 1, 64, 512, 1.0, 0.0)?;
    check_bf16_gemv(&mut ctx, 1, 384, 5120, 1.25, 0.5)?;
    check_bf16_gemv(&mut ctx, 6, 384, 5120, 1.0, 0.25)?;

    println!("\n--- 5. Hyper-Connections (hc_mult=4 pre collapse + post Sinkhorn mix) ---");
    check_hc_pre_post(&mut ctx, 1, 5120)?;
    check_hc_pre_post(&mut ctx, 6, 5120)?;

    println!("\n--- 6. Live V100S Latency Benchmarks (Exact DeepSeek-V4.1-Flash TP=4 Decode Shapes) ---");
    let bench_iters = iters.max(30);
    // MLA topk=640, H=16 (TP=4), M=1 and M=6 across direct & split-KV (4, 8, 10 splits)
    let id_q = ctx.dev.alloc_vram(6 * 16 * 512 * 2)?;
    let id_kv = ctx.dev.alloc_vram(1024 * 512 * 2)?;
    let id_o = ctx.dev.alloc_vram(6 * 16 * 512 * 2)?;
    let id_sink = ctx.dev.alloc_vram(16 * 4)?;
    let id_topk = ctx.dev.alloc_vram(6 * 640 * 4)?;
    let id_opart = ctx.dev.alloc_vram(32 * 6 * 16 * 512 * 4)?;
    let id_ml = ctx.dev.alloc_vram(32 * 6 * 16 * 8)?;
    let topk_bench: Vec<i32> = (0..6 * 640).map(|i| (i % 1024) as i32).collect();
    ctx.upload(id_topk, i32_slice_as_bytes(&topk_bench))?;
    let k_mla_dir = emit_mla_sparse_attn_sm70(false);
    let k_mla_spl = emit_mla_sparse_attn_sm70(true);
    let k_mla_mrg = emit_mla_split_merge_sm70();
    for &m in &[1u32, 6u32] {
        for &ns in &[0u32, 4, 8, 16, 20] {
            if ns == 0 {
                let mut p = Vec::with_capacity(76);
                push_u64(&mut p, ctx.dev.buf(id_q).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_kv).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_o).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_sink).gpu_va);
                push_u64(&mut p, ctx.dev.buf(id_topk).gpu_va);
                push_u64(&mut p, 0);
                push_u32(&mut p, 16);
                push_u32(&mut p, 640);
                push_f32(&mut p, 512.0f32.powf(-0.5));
                push_u32(&mut p, m);
                push_u32(&mut p, 640);
                push_u32(&mut p, 0x7FFF_FFFF);
                push_u64(&mut p, 0);
                let _ = ctx.launch_k(&k_mla_dir, m, 2, 1, &p, 5)?;
                let us = ctx.launch_k(&k_mla_dir, m, 2, 1, &p, bench_iters)?;
                println!("  [BENCH MLA] M={m} H=16 topk=640 direct   | {us:6.2} us (40L = {:.2} ms)", us * 40.0 / 1e3);
            } else {
                let kv_per_split = (((640 + ns - 1) / ns + 7) / 8) * 8;
                let mut p1 = Vec::with_capacity(76);
                push_u64(&mut p1, ctx.dev.buf(id_q).gpu_va);
                push_u64(&mut p1, ctx.dev.buf(id_kv).gpu_va);
                push_u64(&mut p1, ctx.dev.buf(id_opart).gpu_va);
                push_u64(&mut p1, ctx.dev.buf(id_sink).gpu_va);
                push_u64(&mut p1, ctx.dev.buf(id_topk).gpu_va);
                push_u64(&mut p1, ctx.dev.buf(id_ml).gpu_va);
                push_u32(&mut p1, 16);
                push_u32(&mut p1, 640);
                push_f32(&mut p1, 512.0f32.powf(-0.5));
                push_u32(&mut p1, m);
                push_u32(&mut p1, kv_per_split);
                push_u32(&mut p1, 0x7FFF_FFFF);
                push_u64(&mut p1, 0);
                let mut p2 = Vec::with_capacity(44);
                push_u64(&mut p2, ctx.dev.buf(id_opart).gpu_va);
                push_u64(&mut p2, ctx.dev.buf(id_ml).gpu_va);
                push_u64(&mut p2, ctx.dev.buf(id_sink).gpu_va);
                push_u64(&mut p2, ctx.dev.buf(id_o).gpu_va);
                push_u32(&mut p2, m);
                push_u32(&mut p2, 16);
                push_u32(&mut p2, ns);
                let _ = ctx.launch_k(&k_mla_spl, m, 2, ns as u16, &p1, 5)?;
                let us1 = ctx.launch_k(&k_mla_spl, m, 2, ns as u16, &p1, bench_iters)?;
                let _ = ctx.launch_k(&k_mla_mrg, m, 16, 1, &p2, 5)?;
                let us2 = ctx.launch_k(&k_mla_mrg, m, 16, 1, &p2, bench_iters)?;
                println!(
                    "  [BENCH MLA] M={m} H=16 topk=640 split={ns:<2} | {us1:6.2} + {us2:5.2} = {:6.2} us (40L = {:.2} ms)",
                    us1 + us2,
                    (us1 + us2) * 40.0 / 1e3
                );
            }
        }
    }

    // BF16 GEMV benchmarks: router gate [384, 5120] & lm_head TP=4 [32320, 5120]
    for &(m, n, k, label) in &[
        (1u32, 384u32, 5120u32, "Router gate BF16 (M=1)"),
        (6, 384, 5120, "Router gate BF16 (M=6)"),
        (1, 32320, 5120, "lm_head TP=4 BF16 (M=1)"),
        (6, 32320, 5120, "lm_head TP=4 BF16 (M=6)"),
    ] {
        let id_x = ctx.dev.alloc_vram((m * k) as usize * 2)?;
        let id_w = ctx.dev.alloc_vram((n * k) as usize * 2)?;
        let id_y = ctx.dev.alloc_vram((m * n) as usize * 4)?;
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n);
        push_u32(&mut p, k);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        let kern = emit_bf16_gemv_sm70(m);
        let _ = ctx.launch_k(&kern, n / 4, 1, 1, &p, 5)?;
        let us = ctx.launch_k(&kern, n / 4, 1, 1, &p, bench_iters)?;
        let bytes = ((n * k) as usize * 2 + (m * k) as usize * 2 + (m * n) as usize * 4) as f64;
        let gbs = bytes / (us * 1e-6) / 1e9;
        println!("  [BENCH BF16 GEMV]  {:<26} {:7.2} us | {:6.1} GB/s", label, us, gbs);
    }

    if let Some(dir) = model_dir {
        println!("\n--- 7. REAL DeepSeek-V4.1-Flash-1214 BF16 Weight Verification ({dir}) ---");
        let shard9 = format!("{dir}/model-00009-of-00048.safetensors");
        let set = SafeTensorsSet::open_file(&shard9)?;
        let (gi, gb) = set.bytes("layers.6.ffn.gate.weight")?;
        let (n, k) = (gi.shape[0] as u32, gi.shape[1] as u32);
        let (x_f16, x_f32) = make_lcg_f16(k as usize, 0xFACE, 0.25);
        let w_f32: Vec<f32> = bytes_to_u16_vec(gb).into_iter().map(bf16_to_f32).collect();
        let mut y_ref = vec![0.0f32; n as usize];
        for rn in 0..n as usize {
            let mut acc = 0.0f32;
            for rk in 0..k as usize {
                acc += x_f32[rk] * w_f32[rn * k as usize + rk];
            }
            y_ref[rn] = acc;
        }
        let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
        let id_w = ctx.dev.alloc_vram(gb.len())?;
        let id_y = ctx.dev.alloc_vram(n as usize * 4)?;
        ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
        ctx.upload(id_w, gb)?;
        let mut p = Vec::with_capacity(40);
        push_u64(&mut p, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_w).gpu_va);
        push_u64(&mut p, ctx.dev.buf(id_y).gpu_va);
        push_u32(&mut p, n);
        push_u32(&mut p, k);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        let kern = emit_bf16_gemv_sm70(1);
        let us = ctx.launch_k(&kern, n / 4, 1, 1, &p, 1)?;
        let mut yb = vec![0u8; n as usize * 4];
        ctx.download(id_y, &mut yb)?;
        let yg = bytes_to_f32_vec(&yb);
        let max_abs = yg.iter().zip(y_ref.iter()).map(|(&g, &r)| (g - r).abs()).fold(0.0f32, f32::max);
        println!(
            "  [REAL WEIGHT BF16] layers.6.ffn.gate.weight ({n}x{k}) | {us:.2} us | max_abs={max_abs:.2e}"
        );
        if max_abs > 1e-4 || max_abs.is_nan() {
            return Err(format!("REAL BF16 weight verify FAIL: max_abs={max_abs:e}"));
        }
    }

    println!("\n=== ALL STEP 4 MLA + TRANSFORMER OPS SILICON TESTS PASSED! ===");
    Ok(())
}

