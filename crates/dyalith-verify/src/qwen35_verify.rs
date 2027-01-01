//! Live bare-metal silicon verification & benchmark runner for multi-GPU (`TP = 1..N`)
//! **Qwen3.5** (`Volta sm_70` + `Blackwell sm_120a`, GGUF + SafeTensors, 0 CUDA).
//!
//! - `--qwen35-verify`: verifies every Volta `sm_70` Qwen3.5 SASS kernel against a pure-CPU
//!   FP32 reference directly on V100 hardware (including non-1024-multiple `K=4352` GEMV tails,
//!   `IQ4_G32` LUT, parameterized DeltaNet recurrence, GQA FlashDecode, and 8B `(idx, val)` argmax).
//! - `--qwen35 <PATH>`: loads `Qwen35Engine` across all available GPUs (`TP=4` on 4× V100 `z8`),
//!   runs greedy raw parity (`"The capital of France is"`), interactive/prompt generation with full
//!   sampling, and a `tg128` wall-clock decode throughput benchmark.

use std::io::Write;
use std::time::Instant;

use dyalith_config::maya_config::SamplingParams;
use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;
use dyalith_engine::qwen35_engine::{format_qwen35_chat_prompt, Qwen35Engine};
use dyalith_engine::qwen35_sm120_engine::build_partial_rope_tables;
use dyalith_formats::gguf::{
    build_iq3_u8x4_lut_bytes, dequant_iq2_s_row, dequant_iq2_xs_row, dequant_iq3_s_row,
    dequant_iq3_xxs_row, dequant_iq4_xs_row, dequant_q2_k_row, dequant_q3_k_row,
    pack_iq2_to_iq2g16_f16, pack_iq3_s_to_native_soa, pack_iq3_xxs_to_native_soa,
    pack_iq4_xs_to_native_soa, pack_q2_k_to_q2g16_bf16, pack_q3_k_to_q3g16_f16, GgmlType,
};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::gemm_sm70::{
    choose_l2_swizzle_grid, emit_gemm_128x128x32_sm70, GeneratedKernel, SassGemmMode,
};
use dyalith_isa_sm70::ops_sm70::{emit_bf16_hmma_64x64x32_sm70, emit_f32_to_f16_sm70};
use dyalith_isa_sm70::qwen35_dp4a_sm70::{
    emit_dp4a_gemv_iq2g16_sm70, emit_dp4a_gemv_iq3_sm70, emit_dp4a_gemv_iq4xs_sm70,
    emit_dp4a_gemv_q3g16_sm70, emit_dp4a_gemv_q4g32_sm70, emit_dp4a_gemv_q5g32_sm70,
    emit_dp4a_gemv_q6g16_sm70, emit_quantize_f32_to_q8_1_sm70,
};
use dyalith_isa_sm70::qwen35_fused_sm70::{
    emit_fused_gqa_norm_rope_kv_sm70, emit_rmsnorm_gated_d128_q8_sm70,
    emit_turbo_fused_add_rmsnorm_sm70,
};
use dyalith_isa_sm70::qwen35_prefill_sm70::{
    emit_attn_prefill_d256_gated_sm70, emit_conv1d_silu_prefill_k4_sm70,
    emit_deltanet_prefill_d128_sm70, emit_dequant_bf16_f16_sm70, emit_dequant_iq2g16_f16_sm70,
    emit_dequant_iq3_f16_sm70, emit_dequant_iq4g32_f16_sm70, emit_dequant_iq4xs_f16_sm70,
    emit_dequant_q2g16_f16_sm70, emit_dequant_q3g16_f16_sm70, emit_dequant_q4g32_f16_sm70,
    emit_dequant_q5g32_f16_sm70, emit_dequant_q6g16_f16_sm70, emit_dequant_q8g32_f16_sm70,
    emit_gqa_norm_rope_kv_prefill_sm70, emit_pack_f32_to_bf16_128_sm70,
    emit_prefill_ar_bf16_rmsnorm_sm70, emit_rmsnorm_gated_prefill_d128_sm70,
};
use dyalith_isa_sm70::qwen35_sm70::{
    emit_argmax_f32_stage1_sm70, emit_argmax_f32_stage2_sm70,
    emit_attention_decode_d256_gated_f32_sm70, emit_conv1d_silu_k4_f32_sm70,
    emit_deltanet_step_d128_f32_sm70, emit_gemv_bf16_f32_sm70, emit_gemv_iq4g32_f32_sm70,
    emit_gemv_q4g32_bf16_f32_sm70, emit_gemv_q5g32_bf16_f32_sm70, emit_gemv_q6g16_bf16_f32_sm70,
    emit_gemv_q8g32_f32_sm70, emit_gpu_ar_f32_reduce_add_sm70, emit_kv_append_f32_sm70,
    emit_qwen35_head_norm_rope_d256_sm70, emit_rmsnorm_f32_sm70, emit_rmsnorm_gated_d128_f32_sm70,
    emit_swiglu_f32_sm70, emit_vec_add_f32_sm70,
};
use dyalith_isa_sm70::qwen35_turbo_sm70::{
    emit_turbo_gemv_bf16_sm70, emit_turbo_gemv_iq2g16_sm70, emit_turbo_gemv_iq3_sm70,
    emit_turbo_gemv_iq4g32_sm70, emit_turbo_gemv_iq4xs_sm70, emit_turbo_gemv_q2g16_sm70,
    emit_turbo_gemv_q3g16_sm70, emit_turbo_gemv_q4g32_sm70, emit_turbo_gemv_q5g32_sm70,
    emit_turbo_gemv_q6g16_sm70, emit_turbo_gemv_q8g32_smalln_sm70, emit_turbo_gemv_q8g32_sm70,
};
use dyalith_sampling::sampling::Rng64;

fn upload_k_sm70(dev: &mut VoltaDevice, stg: usize, k: &GeneratedKernel) -> Result<u64, String> {
    let rep = audit_kernel(k);
    if !rep.ok() {
        return Err(format!("sm_70 audit failed for {}: {:?}", k.name, rep.violations));
    }
    let sz = ((k.code.len() + 4095) & !4095) + 4096;
    let id = dev.alloc_vram(sz)?;
    let va = dev.buf(id).gpu_va;
    let stg_va = dev.buf(stg).gpu_va;
    let mut padded = vec![0u8; sz];
    padded[..k.code.len()].copy_from_slice(&k.code);
    dev.buf_mut(stg).as_mut_slice()[..sz].copy_from_slice(&padded);
    dev.dma_copy(va, stg_va, sz)?;
    Ok(va)
}

fn upload_bytes(dev: &mut VoltaDevice, stg: usize, dst_va: u64, src: &[u8]) -> Result<(), String> {
    let cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(cap);
        dev.buf_mut(stg).as_mut_slice()[..len].copy_from_slice(&src[off..off + len]);
        dev.dma_copy(dst_va + off as u64, stg_va, len)?;
        off += len;
    }
    Ok(())
}

fn download_bytes(dev: &mut VoltaDevice, stg: usize, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
    let cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < dst.len() {
        let len = (dst.len() - off).min(cap);
        dev.dma_copy(stg_va, src_va + off as u64, len)?;
        dst[off..off + len].copy_from_slice(&dev.buf(stg).as_slice()[..len]);
        off += len;
    }
    Ok(())
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bs: &[u8]) -> Vec<f32> {
    bs.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if !x.is_finite() || !y.is_finite() {
                f32::INFINITY
            } else {
                (x - y).abs()
            }
        })
        .fold(0.0f32, f32::max)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Live Volta `sm_70` silicon verification for ALL 20 Qwen3.5 SASS kernels against CPU FP32 reference!
pub fn run_qwen35_sm70_kernel_verify(gpu: Option<usize>) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    let stg = dev.alloc_sysmem(16 * 1024 * 1024)?;
    println!(
        "=== Dyalith Volta (sm_70) Qwen3.5 Live Silicon Kernel Self-Test (/dev/nvidia{}, {}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );

    // 1. RMSNorm (H=5120, eps=1e-6)
    {
        let k = emit_rmsnorm_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let h = 5120usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..h).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.05).collect();
        let w: Vec<f32> = (0..h).map(|i| 0.8 + ((i * 13) % 41) as f32 * 0.01).collect();
        let dx = dev.alloc_vram(h * 4)?;
        let dw = dev.alloc_vram(h * 4)?;
        let dy = dev.alloc_vram(h * 4)?;
        let (dx_va, dw_va, dy_va) = (dev.buf(dx).gpu_va, dev.buf(dw).gpu_va, dev.buf(dy).gpu_va);
        upload_bytes(&mut dev, stg, dx_va, &f32_bytes(&x))?;
        upload_bytes(&mut dev, stg, dw_va, &f32_bytes(&w))?;
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&dx_va.to_le_bytes());
        p[8..16].copy_from_slice(&dw_va.to_le_bytes());
        p[16..24].copy_from_slice(&dy_va.to_le_bytes());
        p[24..28].copy_from_slice(&(h as u32).to_le_bytes());
        p[28..32].copy_from_slice(&eps.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, (1, 1, 1), (256, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; h * 4];
        download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
        let got = bytes_to_f32(&out_b);
        let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (1.0 / ((ss / h as f64) + eps as f64).sqrt()) as f32;
        let cpu: Vec<f32> = x.iter().zip(&w).map(|(&xv, &wv)| xv * inv * wv).collect();
        let err = max_abs_diff(&got, &cpu);
        if err > 1e-5 {
            return Err(format!("rmsnorm_f32_sm70 FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:38} | H={h:5} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 2. SwiGLU (N=4352) & VecAdd (N=5120)
    {
        let k = emit_swiglu_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let n = 4352usize;
        let g: Vec<f32> = (0..n).map(|i| (((i * 23 + 3) % 61) as f32 - 30.0) * 0.1).collect();
        let u: Vec<f32> = (0..n).map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.1).collect();
        let dg = dev.alloc_vram(n * 4)?;
        let du = dev.alloc_vram(n * 4)?;
        let do_ = dev.alloc_vram(n * 4)?;
        let (dg_va, du_va, do_va) = (dev.buf(dg).gpu_va, dev.buf(du).gpu_va, dev.buf(do_).gpu_va);
        upload_bytes(&mut dev, stg, dg_va, &f32_bytes(&g))?;
        upload_bytes(&mut dev, stg, du_va, &f32_bytes(&u))?;
        let mut p = [0u8; 28];
        p[0..8].copy_from_slice(&dg_va.to_le_bytes());
        p[8..16].copy_from_slice(&du_va.to_le_bytes());
        p[16..24].copy_from_slice(&do_va.to_le_bytes());
        p[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, 0, 0, ((n as u32 + 255) / 256, 1, 1), (256, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; n * 4];
        download_bytes(&mut dev, stg, do_va, &mut out_b)?;
        let got = bytes_to_f32(&out_b);
        let cpu: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
        let err = max_abs_diff(&got, &cpu);
        if err > 1e-4 {
            return Err(format!("swiglu_f32_sm70 FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:38} | N={n:5} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);

        let kv = emit_vec_add_f32_sm70();
        let progv = upload_k_sm70(&mut dev, stg, &kv)?;
        let ns2 = dev.launch_compute(progv, None, kv.regs, 0, 0, 0, ((n as u32 + 255) / 256, 1, 1), (256, 1, 1), &p, 1)?;
        download_bytes(&mut dev, stg, do_va, &mut out_b)?;
        let gotv = bytes_to_f32(&out_b);
        let cpuv: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| a + b).collect();
        let errv = max_abs_diff(&gotv, &cpuv);
        if errv > 0.0 {
            return Err(format!("vec_add_f32_sm70 FAILED: max_abs={errv:.3e}"));
        }
        println!("  [PASS] {:38} | N={n:5} | max_abs={errv:.2e} (0 ULP) | {:.1} us", kv.name, ns2 as f64 / 1e3);
    }

    // 3. Fused GPU-AR Reduce+Add (TP = 2, 3, 4; H = 5120 -> 0 ULP bit-exact!)
    for tp in [2u8, 3, 4] {
        let k = emit_gpu_ar_f32_reduce_add_sm70(tp);
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let h = 5120usize;
        let x0: Vec<f32> = (0..h).map(|i| ((i % 29) as f32 - 14.0) * 0.125).collect();
        let s: Vec<Vec<f32>> = (0..4)
            .map(|r| (0..h).map(|i| (((i * (r + 3) + r * 17) % 31) as f32 - 15.0) * 0.075).collect())
            .collect();
        let dx = dev.alloc_vram(h * 4)?;
        let dx_va = dev.buf(dx).gpu_va;
        upload_bytes(&mut dev, stg, dx_va, &f32_bytes(&x0))?;
        let mut s_vas = [0u64; 4];
        for r in 0..4 {
            let id = dev.alloc_vram(h * 4)?;
            s_vas[r] = dev.buf(id).gpu_va;
            upload_bytes(&mut dev, stg, s_vas[r], &f32_bytes(&s[r]))?;
        }
        let n_vec4 = (h / 4) as u32;
        let mut p = [0u8; 44];
        p[0..8].copy_from_slice(&dx_va.to_le_bytes());
        for r in 0..4 {
            p[8 + r * 8..16 + r * 8].copy_from_slice(&s_vas[r].to_le_bytes());
        }
        p[40..44].copy_from_slice(&n_vec4.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, 0, 0, 0, ((n_vec4 + 255) / 256, 1, 1), (256, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; h * 4];
        download_bytes(&mut dev, stg, dx_va, &mut out_b)?;
        let got = bytes_to_f32(&out_b);
        let mut ulp_diffs = 0usize;
        for i in 0..h {
            let sum = match tp {
                2 => (s[0][i] + s[1][i]) + x0[i],
                3 => ((s[0][i] + s[1][i]) + s[2][i]) + x0[i],
                _ => ((s[0][i] + s[1][i]) + (s[2][i] + s[3][i])) + x0[i],
            };
            if got[i].to_bits() != sum.to_bits() {
                ulp_diffs += 1;
            }
        }
        if ulp_diffs != 0 {
            return Err(format!("{} FAILED: {ulp_diffs} bit mismatches", k.name));
        }
        println!("  [PASS] {:38} | H={h:5} | 0 ULP exact | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 4. KV Append (kv_dim=256, pos=19)
    {
        let k = emit_kv_append_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let kv_dim = 256usize;
        let pos = 19u32;
        let ks: Vec<f32> = (0..kv_dim).map(|i| i as f32 * 0.1 - 12.0).collect();
        let vs: Vec<f32> = (0..kv_dim).map(|i| 5.0 - i as f32 * 0.05).collect();
        let d_ks = dev.alloc_vram(kv_dim * 4)?;
        let d_vs = dev.alloc_vram(kv_dim * 4)?;
        let d_kc = dev.alloc_vram(64 * kv_dim * 4)?;
        let d_vc = dev.alloc_vram(64 * kv_dim * 4)?;
        let (ks_va, vs_va, kc_va, vc_va) = (
            dev.buf(d_ks).gpu_va, dev.buf(d_vs).gpu_va, dev.buf(d_kc).gpu_va, dev.buf(d_vc).gpu_va,
        );
        upload_bytes(&mut dev, stg, ks_va, &f32_bytes(&ks))?;
        upload_bytes(&mut dev, stg, vs_va, &f32_bytes(&vs))?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&ks_va.to_le_bytes());
        p[8..16].copy_from_slice(&vs_va.to_le_bytes());
        p[16..24].copy_from_slice(&kc_va.to_le_bytes());
        p[24..32].copy_from_slice(&vc_va.to_le_bytes());
        p[32..36].copy_from_slice(&pos.to_le_bytes());
        p[36..40].copy_from_slice(&(kv_dim as u32).to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, 0, 0, 0, (1, 1, 1), (256, 1, 1), &p, 1)?;
        let mut kb = vec![0u8; kv_dim * 4];
        let mut vb = vec![0u8; kv_dim * 4];
        let off = (pos as u64) * (kv_dim as u64) * 4;
        download_bytes(&mut dev, stg, kc_va + off, &mut kb)?;
        download_bytes(&mut dev, stg, vc_va + off, &mut vb)?;
        if bytes_to_f32(&kb) != ks || bytes_to_f32(&vb) != vs {
            return Err("kv_append_f32_sm70 FAILED".into());
        }
        println!("  [PASS] {:38} | D={kv_dim:5} | 0 ULP exact | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 5. All 6 Quantized & BF16 GEMVs on non-1024-multiple K=4352 (27B FFN TP=4!) & N=133 (non-8-multiple!)
    {
        let (n, kk) = (133usize, 4352usize);
        let ng = kk / 32;
        let x: Vec<f32> = (0..kk).map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.03).collect();
        let dx = dev.alloc_vram(kk * 4)?;
        let dy = dev.alloc_vram(n * 4)?;
        let (dx_va, dy_va) = (dev.buf(dx).gpu_va, dev.buf(dy).gpu_va);
        upload_bytes(&mut dev, stg, dx_va, &f32_bytes(&x))?;
        let grid = (((n + 7) / 8) as u32, 1u16, 1u16);
        let mut out_b = vec![0u8; n * 4];

        // 5a. Q4_G32_BF16
        {
            let k = emit_gemv_q4g32_bf16_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut qs = vec![0u8; n * (kk / 2)];
            let mut dm = vec![0u32; n * ng];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for g in 0..ng {
                    let d = bf16_to_f32(f32_to_bf16(0.015 + ((r * 7 + g * 3) % 19) as f32 * 0.002));
                    let m = bf16_to_f32(f32_to_bf16(0.08 + ((r * 5 + g * 11) % 13) as f32 * 0.005));
                    dm[r * ng + g] = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                    for p in 0..16 {
                        let lo = ((r * 13 + g * 7 + p * 3) & 15) as u8;
                        let hi = ((r * 11 + g * 5 + p * 7 + 1) & 15) as u8;
                        qs[r * (kk / 2) + g * 16 + p] = lo | (hi << 4);
                        acc += (d * lo as f32 - m) as f64 * x[g * 32 + p * 2] as f64;
                        acc += (d * hi as f32 - m) as f64 * x[g * 32 + p * 2 + 1] as f64;
                    }
                }
                cpu[r] = acc as f32;
            }
            let dqs = dev.alloc_vram(qs.len())?;
            let ddm = dev.alloc_vram(dm.len() * 4)?;
            let (qs_va, dm_va) = (dev.buf(dqs).gpu_va, dev.buf(ddm).gpu_va);
            upload_bytes(&mut dev, stg, qs_va, &qs)?;
            let dm_bytes: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_bytes(&mut dev, stg, dm_va, &dm_bytes)?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&dm_va.to_le_bytes());
            p[16..24].copy_from_slice(&dx_va.to_le_bytes());
            p[24..32].copy_from_slice(&dy_va.to_le_bytes());
            p[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 5b. Q5_G32_BF16
        {
            let k = emit_gemv_q5g32_bf16_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut qs = vec![0u8; n * (kk / 2)];
            let mut aux = vec![0u64; n * ng];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for g in 0..ng {
                    let d = bf16_to_f32(f32_to_bf16(0.012 + ((r * 3 + g * 5) % 17) as f32 * 0.002));
                    let m = bf16_to_f32(f32_to_bf16(0.15 + ((r * 7 + g * 2) % 11) as f32 * 0.004));
                    let dm32 = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                    let mut qh = 0u32;
                    for p in 0..16 {
                        let q0 = ((r * 7 + g * 13 + p * 5) & 31) as u8;
                        let q1 = ((r * 11 + g * 3 + p * 9 + 1) & 31) as u8;
                        qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                        if q0 >= 16 { qh |= 1u32 << (p * 2); }
                        if q1 >= 16 { qh |= 1u32 << (p * 2 + 1); }
                        acc += (d * q0 as f32 - m) as f64 * x[g * 32 + p * 2] as f64;
                        acc += (d * q1 as f32 - m) as f64 * x[g * 32 + p * 2 + 1] as f64;
                    }
                    aux[r * ng + g] = (dm32 as u64) | ((qh as u64) << 32);
                }
                cpu[r] = acc as f32;
            }
            let dqs = dev.alloc_vram(qs.len())?;
            let daux = dev.alloc_vram(aux.len() * 8)?;
            let (qs_va, aux_va) = (dev.buf(dqs).gpu_va, dev.buf(daux).gpu_va);
            upload_bytes(&mut dev, stg, qs_va, &qs)?;
            let aux_bytes: Vec<u8> = aux.iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_bytes(&mut dev, stg, aux_va, &aux_bytes)?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&aux_va.to_le_bytes());
            p[16..24].copy_from_slice(&dx_va.to_le_bytes());
            p[24..32].copy_from_slice(&dy_va.to_le_bytes());
            p[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 5c. Q6_G16_BF16
        {
            let k = emit_gemv_q6g16_bf16_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut qs = vec![0u8; n * (kk / 2)];
            let mut qh = vec![0u64; n * ng];
            let mut sc = vec![0u32; n * ng];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for g in 0..ng {
                    let s0 = bf16_to_f32(f32_to_bf16((((r + g * 3) % 15) as f32 - 7.0) * 0.005));
                    let s1 = bf16_to_f32(f32_to_bf16((((r * 5 + g) % 15) as f32 - 7.0) * 0.005));
                    sc[r * ng + g] = (f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16);
                    let mut qh64 = 0u64;
                    for p in 0..16 {
                        let q0 = ((r * 5 + g * 11 + p * 7) & 63) as u8;
                        let q1 = ((r * 9 + g * 13 + p * 3 + 5) & 63) as u8;
                        qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                        qh64 |= (((q0 >> 4) & 3) as u64) << (p * 4);
                        qh64 |= (((q1 >> 4) & 3) as u64) << (p * 4 + 2);
                        let sc_lo = if p < 8 { s0 } else { s1 };
                        acc += (sc_lo * (q0 as i32 - 32) as f32) as f64 * x[g * 32 + p * 2] as f64;
                        acc += (sc_lo * (q1 as i32 - 32) as f32) as f64 * x[g * 32 + p * 2 + 1] as f64;
                    }
                    qh[r * ng + g] = qh64;
                }
                cpu[r] = acc as f32;
            }
            let dqs = dev.alloc_vram(qs.len())?;
            let dqh = dev.alloc_vram(qh.len() * 8)?;
            let dsc = dev.alloc_vram(sc.len() * 4)?;
            let (qs_va, qh_va, sc_va) = (dev.buf(dqs).gpu_va, dev.buf(dqh).gpu_va, dev.buf(dsc).gpu_va);
            upload_bytes(&mut dev, stg, qs_va, &qs)?;
            upload_bytes(&mut dev, stg, qh_va, &qh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            upload_bytes(&mut dev, stg, sc_va, &sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            let mut p = [0u8; 48];
            p[0..8].copy_from_slice(&qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&qh_va.to_le_bytes());
            p[16..24].copy_from_slice(&sc_va.to_le_bytes());
            p[24..32].copy_from_slice(&dx_va.to_le_bytes());
            p[32..40].copy_from_slice(&dy_va.to_le_bytes());
            p[40..44].copy_from_slice(&(n as u32).to_le_bytes());
            p[44..48].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 5d. IQ4_G32_F32 (0.0-error lossless IQ4_XS / IQ4_NL LUT!)
        {
            let k = emit_gemv_iq4g32_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut qs = vec![0u8; n * (kk / 2)];
            let mut sc = vec![0.0f32; n * ng];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for g in 0..ng {
                    let s = (((r * 11 + g * 5) % 21) as f32 - 10.0) * 0.0005;
                    sc[r * ng + g] = s;
                    for p in 0..16 {
                        let lo = ((r * 3 + g * 7 + p * 11) & 15) as usize;
                        let hi = ((r * 9 + g * 5 + p * 3 + 2) & 15) as usize;
                        qs[r * (kk / 2) + g * 16 + p] = (lo as u8) | ((hi as u8) << 4);
                        acc += (s * KVALUES_IQ4NL[lo] as f32) as f64 * x[g * 32 + p * 2] as f64;
                        acc += (s * KVALUES_IQ4NL[hi] as f32) as f64 * x[g * 32 + p * 2 + 1] as f64;
                    }
                }
                cpu[r] = acc as f32;
            }
            let dqs = dev.alloc_vram(qs.len())?;
            let dsc = dev.alloc_vram(sc.len() * 4)?;
            let (qs_va, sc_va) = (dev.buf(dqs).gpu_va, dev.buf(dsc).gpu_va);
            upload_bytes(&mut dev, stg, qs_va, &qs)?;
            upload_bytes(&mut dev, stg, sc_va, &f32_bytes(&sc))?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&sc_va.to_le_bytes());
            p[16..24].copy_from_slice(&dx_va.to_le_bytes());
            p[24..32].copy_from_slice(&dy_va.to_le_bytes());
            p[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 5e. Q8_G32_F32
        {
            let k = emit_gemv_q8g32_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut qs = vec![0u8; n * kk];
            let mut sc = vec![0.0f32; n * ng];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for g in 0..ng {
                    let s = 0.002 + ((r * 3 + g * 7) % 13) as f32 * 0.0003;
                    sc[r * ng + g] = s;
                    for j in 0..32 {
                        let q = (((r * 17 + g * 5 + j * 11) % 251) as i32 - 125) as i8;
                        qs[r * kk + g * 32 + j] = q as u8;
                        acc += (s * q as f32) as f64 * x[g * 32 + j] as f64;
                    }
                }
                cpu[r] = acc as f32;
            }
            let dqs = dev.alloc_vram(qs.len())?;
            let dsc = dev.alloc_vram(sc.len() * 4)?;
            let (qs_va, sc_va) = (dev.buf(dqs).gpu_va, dev.buf(dsc).gpu_va);
            upload_bytes(&mut dev, stg, qs_va, &qs)?;
            upload_bytes(&mut dev, stg, sc_va, &f32_bytes(&sc))?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&qs_va.to_le_bytes());
            p[8..16].copy_from_slice(&sc_va.to_le_bytes());
            p[16..24].copy_from_slice(&dx_va.to_le_bytes());
            p[24..32].copy_from_slice(&dy_va.to_le_bytes());
            p[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, 0, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 5f. Native BF16 GEMV
        {
            let k = emit_gemv_bf16_f32_sm70();
            let prog = upload_k_sm70(&mut dev, stg, &k)?;
            let mut w_bf16 = vec![0u16; n * kk];
            let mut cpu = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for j in 0..kk {
                    let b = f32_to_bf16((((r * 13 + j * 7) % 37) as f32 - 18.0) * 0.02);
                    w_bf16[r * kk + j] = b;
                    acc += bf16_to_f32(b) as f64 * x[j] as f64;
                }
                cpu[r] = acc as f32;
            }
            let dw = dev.alloc_vram(w_bf16.len() * 2)?;
            let dw_va = dev.buf(dw).gpu_va;
            upload_bytes(&mut dev, stg, dw_va, &w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&dw_va.to_le_bytes());
            p[8..16].copy_from_slice(&dx_va.to_le_bytes());
            p[16..24].copy_from_slice(&dy_va.to_le_bytes());
            p[24..28].copy_from_slice(&(n as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns = dev.launch_compute(prog, None, k.regs, k.barriers, 0, 0, grid, (256, 1, 1), &p, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
            if err > 5e-4 {
                return Err(format!("{} FAILED: max_abs={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
        }
    }

    // 6. Conv1D + rolling state shift + SiLU (C=2560, 3 sequential tokens!)
    {
        let k = emit_conv1d_silu_k4_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let c_dim = 2560usize;
        let w: Vec<f32> = (0..c_dim * 4).map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.05).collect();
        let mut cpu_state = vec![0.0f32; 3 * c_dim];
        let d_in = dev.alloc_vram(c_dim * 4)?;
        let d_st = dev.alloc_vram(3 * c_dim * 4)?;
        let d_w = dev.alloc_vram(c_dim * 4 * 4)?;
        let d_out = dev.alloc_vram(c_dim * 4)?;
        let (in_va, st_va, w_va, out_va) = (
            dev.buf(d_in).gpu_va, dev.buf(d_st).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_out).gpu_va,
        );
        upload_bytes(&mut dev, stg, st_va, &f32_bytes(&cpu_state))?;
        upload_bytes(&mut dev, stg, w_va, &f32_bytes(&w))?;
        let mut p = [0u8; 36];
        p[0..8].copy_from_slice(&in_va.to_le_bytes());
        p[8..16].copy_from_slice(&st_va.to_le_bytes());
        p[16..24].copy_from_slice(&w_va.to_le_bytes());
        p[24..32].copy_from_slice(&out_va.to_le_bytes());
        p[32..36].copy_from_slice(&(c_dim as u32).to_le_bytes());
        let mut worst = 0.0f32;
        let mut last_ns = 0u64;
        for step in 0..3usize {
            let inp: Vec<f32> = (0..c_dim).map(|i| (((i * 17 + step * 31) % 43) as f32 - 21.0) * 0.07).collect();
            upload_bytes(&mut dev, stg, in_va, &f32_bytes(&inp))?;
            last_ns = dev.launch_compute(prog, None, k.regs, 0, 0, 0, ((c_dim as u32 + 255) / 256, 1, 1), (256, 1, 1), &p, 1)?;
            let mut out_b = vec![0u8; c_dim * 4];
            download_bytes(&mut dev, stg, out_va, &mut out_b)?;
            let mut cpu_out = vec![0.0f32; c_dim];
            for c in 0..c_dim {
                let s0 = cpu_state[c];
                let s1 = cpu_state[c_dim + c];
                let s2 = cpu_state[2 * c_dim + c];
                cpu_state[c] = s1;
                cpu_state[c_dim + c] = s2;
                cpu_state[2 * c_dim + c] = inp[c];
                let y = s0 * w[c * 4] + s1 * w[c * 4 + 1] + s2 * w[c * 4 + 2] + inp[c] * w[c * 4 + 3];
                cpu_out[c] = silu_f32(y);
            }
            worst = worst.max(max_abs_diff(&bytes_to_f32(&out_b), &cpu_out));
        }
        if worst > 1e-5 {
            return Err(format!("conv1d_silu_k4_f32_sm70 FAILED: max_abs={worst:.3e}"));
        }
        println!("  [PASS] {:38} | C={c_dim} (3 steps) | max_abs={worst:.2e} | {:.1} us", k.name, last_ns as f64 / 1e3);
    }

    // 7. Parameterized Gated DeltaNet Step (BOTH 27B TP=4 [H_k=4, H_v=12] & 9B TP=4 [H_k=4, H_v=8], 3 steps!)
    {
        let k = emit_deltanet_step_d128_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let eps = 1e-6f32;
        for &(hk, hv) in &[(4usize, 12usize), (4usize, 8usize)] {
            let s_dim = 128usize;
            let qkv_len = (2 * hk + hv) * s_dim;
            let dt_bias: Vec<f32> = (0..hv).map(|h| -1.5 + h as f32 * 0.25).collect();
            let ssm_a: Vec<f32> = (0..hv).map(|h| -0.2 - h as f32 * 0.05).collect();
            let mut cpu_state = vec![0.0f32; hv * s_dim * s_dim];

            let d_qkv = dev.alloc_vram(qkv_len * 4)?;
            let d_al = dev.alloc_vram(hv * 4)?;
            let d_be = dev.alloc_vram(hv * 4)?;
            let d_dt = dev.alloc_vram(hv * 4)?;
            let d_a = dev.alloc_vram(hv * 4)?;
            let d_st = dev.alloc_vram(cpu_state.len() * 4)?;
            let d_out = dev.alloc_vram(hv * s_dim * 4)?;
            let (qkv_va, al_va, be_va, dt_va, a_va, st_va, out_va) = (
                dev.buf(d_qkv).gpu_va, dev.buf(d_al).gpu_va, dev.buf(d_be).gpu_va,
                dev.buf(d_dt).gpu_va, dev.buf(d_a).gpu_va, dev.buf(d_st).gpu_va, dev.buf(d_out).gpu_va,
            );
            upload_bytes(&mut dev, stg, dt_va, &f32_bytes(&dt_bias))?;
            upload_bytes(&mut dev, stg, a_va, &f32_bytes(&ssm_a))?;
            upload_bytes(&mut dev, stg, st_va, &f32_bytes(&cpu_state))?;

            let mut p = [0u8; 68];
            p[0..8].copy_from_slice(&qkv_va.to_le_bytes());
            p[8..16].copy_from_slice(&al_va.to_le_bytes());
            p[16..24].copy_from_slice(&be_va.to_le_bytes());
            p[24..32].copy_from_slice(&dt_va.to_le_bytes());
            p[32..40].copy_from_slice(&a_va.to_le_bytes());
            p[40..48].copy_from_slice(&st_va.to_le_bytes());
            p[48..56].copy_from_slice(&out_va.to_le_bytes());
            p[56..60].copy_from_slice(&eps.to_le_bytes());
            p[60..64].copy_from_slice(&(hk as u32).to_le_bytes());
            p[64..68].copy_from_slice(&(hv as u32).to_le_bytes());

            let mut worst = 0.0f32;
            let mut last_ns = 0u64;
            for step in 0..3usize {
                let qkv: Vec<f32> = (0..qkv_len).map(|i| (((i * 23 + step * 41 + 7) % 59) as f32 - 29.0) * 0.05).collect();
                let alpha: Vec<f32> = (0..hv).map(|h| ((h * 7 + step * 3) % 11) as f32 * 0.2 - 1.0).collect();
                let beta: Vec<f32> = (0..hv).map(|h| ((h * 5 + step * 9) % 13) as f32 * 0.15 - 0.8).collect();
                upload_bytes(&mut dev, stg, qkv_va, &f32_bytes(&qkv))?;
                upload_bytes(&mut dev, stg, al_va, &f32_bytes(&alpha))?;
                upload_bytes(&mut dev, stg, be_va, &f32_bytes(&beta))?;
                last_ns = dev.launch_compute(
                    prog, None, k.regs, 0, 0, 0, (((hv * 128 + 7) / 8) as u32, 1, 1), (256, 1, 1), &p, 1,
                )?;
                let mut out_b = vec![0u8; hv * s_dim * 4];
                download_bytes(&mut dev, stg, out_va, &mut out_b)?;

                let mut cpu_out = vec![0.0f32; hv * s_dim];
                let inv_sqrt_d = 1.0f32 / (s_dim as f32).sqrt();
                for h in 0..hv {
                    let kh = h % hk;
                    let q_raw = &qkv[kh * s_dim..(kh + 1) * s_dim];
                    let k_raw = &qkv[(hk + kh) * s_dim..(hk + kh + 1) * s_dim];
                    let v_raw = &qkv[(2 * hk + h) * s_dim..(2 * hk + h + 1) * s_dim];
                    let q_ss: f32 = q_raw.iter().map(|&v| v * v).sum();
                    let k_ss: f32 = k_raw.iter().map(|&v| v * v).sum();
                    let q_inv = 1.0 / (q_ss + eps).sqrt() * inv_sqrt_d;
                    let k_inv = 1.0 / (k_ss + eps).sqrt();
                    let qn: Vec<f32> = q_raw.iter().map(|&v| v * q_inv).collect();
                    let kn: Vec<f32> = k_raw.iter().map(|&v| v * k_inv).collect();
                    let x_sp = alpha[h] + dt_bias[h];
                    let sp = if x_sp > 20.0 { x_sp } else { (1.0 + x_sp.exp()).ln() };
                    let decay = (sp * ssm_a[h]).exp();
                    let b_sig = sigmoid_f32(beta[h]);
                    for j in 0..s_dim {
                        let st_row = &mut cpu_state[(h * s_dim + j) * s_dim..(h * s_dim + j + 1) * s_dim];
                        for v in st_row.iter_mut() { *v *= decay; }
                        let sk: f32 = st_row.iter().zip(&kn).map(|(&m, &kv)| m * kv).sum();
                        let d = (v_raw[j] - sk) * b_sig;
                        for (m, &kv) in st_row.iter_mut().zip(&kn) { *m += kv * d; }
                        cpu_out[h * s_dim + j] = st_row.iter().zip(&qn).map(|(&m, &qv)| m * qv).sum();
                    }
                }
                let gpu_out = bytes_to_f32(&out_b);
                let step_err = max_abs_diff(&gpu_out, &cpu_out);
                if step_err > 1e-4 {
                    let (mut bi, mut bd) = (0usize, 0.0f32);
                    for (i, (&g, &c)) in gpu_out.iter().zip(&cpu_out).enumerate() {
                        let d = (g - c).abs();
                        if d > bd || d.is_nan() { bd = d; bi = i; }
                    }
                    return Err(format!(
                        "deltanet_step(Hk={hk},Hv={hv},step={step}) FAILED: max_abs={step_err:.3e} at idx={bi} (h={},j={}): gpu={:.6e} cpu={:.6e}",
                        bi / s_dim, bi % s_dim, gpu_out[bi], cpu_out[bi]
                    ));
                }
                worst = worst.max(step_err);
            }
            println!("  [PASS] {:38} | Hk={hk},Hv={hv:2} (3 steps) | max_abs={worst:.2e} | {:.1} us", k.name, last_ns as f64 / 1e3);
        }
    }

    // 8. Gated RMSNorm (H_v=12, d=128)
    {
        let k = emit_rmsnorm_gated_d128_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let (hv, d, eps) = (12usize, 128usize, 1e-6f32);
        let inp: Vec<f32> = (0..hv * d).map(|i| (((i * 19 + 5) % 47) as f32 - 23.0) * 0.06).collect();
        let w: Vec<f32> = (0..d).map(|i| 0.7 + (i % 23) as f32 * 0.02).collect();
        let z: Vec<f32> = (0..hv * d).map(|i| (((i * 13 + 7) % 39) as f32 - 19.0) * 0.08).collect();
        let din = dev.alloc_vram(inp.len() * 4)?;
        let dw = dev.alloc_vram(d * 4)?;
        let dz = dev.alloc_vram(z.len() * 4)?;
        let do_ = dev.alloc_vram(inp.len() * 4)?;
        let (in_va, w_va, z_va, o_va) = (dev.buf(din).gpu_va, dev.buf(dw).gpu_va, dev.buf(dz).gpu_va, dev.buf(do_).gpu_va);
        upload_bytes(&mut dev, stg, in_va, &f32_bytes(&inp))?;
        upload_bytes(&mut dev, stg, w_va, &f32_bytes(&w))?;
        upload_bytes(&mut dev, stg, z_va, &f32_bytes(&z))?;
        let mut p = [0u8; 36];
        p[0..8].copy_from_slice(&in_va.to_le_bytes());
        p[8..16].copy_from_slice(&w_va.to_le_bytes());
        p[16..24].copy_from_slice(&z_va.to_le_bytes());
        p[24..32].copy_from_slice(&o_va.to_le_bytes());
        p[32..36].copy_from_slice(&eps.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, (hv as u32, 1, 1), (128, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; hv * d * 4];
        download_bytes(&mut dev, stg, o_va, &mut out_b)?;
        let mut cpu = vec![0.0f32; hv * d];
        for h in 0..hv {
            let ss: f32 = inp[h * d..(h + 1) * d].iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for j in 0..d {
                cpu[h * d + j] = (inp[h * d + j] * inv * w[j]) * silu_f32(z[h * d + j]);
            }
        }
        let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
        if err > 1e-5 {
            return Err(format!("rmsnorm_gated FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:38} | Hv={hv},d=128 | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 9. Head Norm + Partial NeoX RoPE (d=256, rot=64, stride=512 interleaved Q+Gate)
    {
        let k = emit_qwen35_head_norm_rope_d256_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let (nh, hd, stride, pos, eps) = (6usize, 256usize, 512usize, 23usize, 1e-6f32);
        let src: Vec<f32> = (0..nh * stride).map(|i| (((i * 31 + 13) % 71) as f32 - 35.0) * 0.04).collect();
        let w: Vec<f32> = (0..hd).map(|i| 0.9 + (i % 19) as f32 * 0.01).collect();
        let (cos_t, sin_t) = build_partial_rope_tables(pos + 2, 64, 10_000_000.0);
        let cos_row = &cos_t[pos * 32..(pos + 1) * 32];
        let sin_row = &sin_t[pos * 32..(pos + 1) * 32];
        let ds = dev.alloc_vram(src.len() * 4)?;
        let dw = dev.alloc_vram(hd * 4)?;
        let dc = dev.alloc_vram(32 * 4)?;
        let dsn = dev.alloc_vram(32 * 4)?;
        let dd = dev.alloc_vram(nh * hd * 4)?;
        let (s_va, w_va, c_va, sn_va, d_va) = (
            dev.buf(ds).gpu_va, dev.buf(dw).gpu_va, dev.buf(dc).gpu_va, dev.buf(dsn).gpu_va, dev.buf(dd).gpu_va,
        );
        upload_bytes(&mut dev, stg, s_va, &f32_bytes(&src))?;
        upload_bytes(&mut dev, stg, w_va, &f32_bytes(&w))?;
        upload_bytes(&mut dev, stg, c_va, &f32_bytes(cos_row))?;
        upload_bytes(&mut dev, stg, sn_va, &f32_bytes(sin_row))?;
        let mut p = [0u8; 48];
        p[0..8].copy_from_slice(&s_va.to_le_bytes());
        p[8..16].copy_from_slice(&w_va.to_le_bytes());
        p[16..24].copy_from_slice(&c_va.to_le_bytes());
        p[24..32].copy_from_slice(&sn_va.to_le_bytes());
        p[32..40].copy_from_slice(&d_va.to_le_bytes());
        p[40..44].copy_from_slice(&(stride as u32).to_le_bytes());
        p[44..48].copy_from_slice(&eps.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, (nh as u32, 1, 1), (256, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; nh * hd * 4];
        download_bytes(&mut dev, stg, d_va, &mut out_b)?;
        let mut cpu = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let row = &src[h * stride..h * stride + hd];
            let ss: f32 = row.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / hd as f32 + eps).sqrt();
            let yn: Vec<f32> = row.iter().zip(&w).map(|(&xv, &wv)| xv * inv * wv).collect();
            for d in 0..hd {
                cpu[h * hd + d] = if d < 32 {
                    yn[d] * cos_row[d] - yn[d + 32] * sin_row[d]
                } else if d < 64 {
                    yn[d] * cos_row[d - 32] + yn[d - 32] * sin_row[d - 32]
                } else {
                    yn[d]
                };
            }
        }
        let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
        if err > 1e-5 {
            return Err(format!("head_norm_rope_d256 FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:38} | 6H d=256 rot=64 | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 10. Gated GQA FlashDecode d=256 (6 Q heads, 1 KV head, seq_len=37)
    {
        let k = emit_attention_decode_d256_gated_f32_sm70();
        let prog = upload_k_sm70(&mut dev, stg, &k)?;
        let (nh, nkv, hd, seq) = (6usize, 1usize, 256usize, 37usize);
        let gqa = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..nh * hd).map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.05).collect();
        let q_full: Vec<f32> = (0..nh * 512).map(|i| (((i * 13 + 9) % 29) as f32 - 14.0) * 0.08).collect();
        let kc: Vec<f32> = (0..seq * nkv * hd).map(|i| (((i * 23 + 5) % 27) as f32 - 13.0) * 0.05).collect();
        let vc: Vec<f32> = (0..seq * nkv * hd).map(|i| (((i * 19 + 11) % 25) as f32 - 12.0) * 0.05).collect();
        let dq = dev.alloc_vram(q.len() * 4)?;
        let dqf = dev.alloc_vram(q_full.len() * 4)?;
        let dk = dev.alloc_vram(kc.len() * 4)?;
        let dv = dev.alloc_vram(vc.len() * 4)?;
        let do_ = dev.alloc_vram(q.len() * 4)?;
        let (q_va, qf_va, k_va, v_va, o_va) = (
            dev.buf(dq).gpu_va, dev.buf(dqf).gpu_va, dev.buf(dk).gpu_va, dev.buf(dv).gpu_va, dev.buf(do_).gpu_va,
        );
        upload_bytes(&mut dev, stg, q_va, &f32_bytes(&q))?;
        upload_bytes(&mut dev, stg, qf_va, &f32_bytes(&q_full))?;
        upload_bytes(&mut dev, stg, k_va, &f32_bytes(&kc))?;
        upload_bytes(&mut dev, stg, v_va, &f32_bytes(&vc))?;
        let mut p = [0u8; 56];
        p[0..8].copy_from_slice(&q_va.to_le_bytes());
        p[8..16].copy_from_slice(&k_va.to_le_bytes());
        p[16..24].copy_from_slice(&v_va.to_le_bytes());
        p[24..32].copy_from_slice(&qf_va.to_le_bytes());
        p[32..40].copy_from_slice(&o_va.to_le_bytes());
        p[40..44].copy_from_slice(&(seq as u32).to_le_bytes());
        p[44..48].copy_from_slice(&(nkv as u32).to_le_bytes());
        p[48..52].copy_from_slice(&(gqa as u32).to_le_bytes());
        p[52..56].copy_from_slice(&scale.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, (nh as u32, 1, 1), (k.block_x as u16, 1, 1), &p, 1)?;
        let mut out_b = vec![0u8; nh * hd * 4];
        download_bytes(&mut dev, stg, o_va, &mut out_b)?;
        let mut cpu = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / gqa;
            let mut sc = vec![0.0f32; seq];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[h * hd + d] * kc[(t * nkv + kvh) * hd + d];
                }
                sc[t] = dot * scale;
                mx = mx.max(sc[t]);
            }
            let mut se = 0.0f32;
            for v in &mut sc { *v = (*v - mx).exp(); se += *v; }
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..seq {
                    acc += (sc[t] / se) * vc[(t * nkv + kvh) * hd + d];
                }
                cpu[h * hd + d] = acc * sigmoid_f32(q_full[h * 512 + 256 + d]);
            }
        }
        let err = max_abs_diff(&bytes_to_f32(&out_b), &cpu);
        if err > 1e-4 {
            return Err(format!("attention_decode_d256_gated FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:38} | 6H/1KV S={seq} | max_abs={err:.2e} | {:.1} us", k.name, ns as f64 / 1e3);
    }

    // 11. 2-Stage Vocab-Parallel GPU Argmax returning `[best_idx: u32, best_val: f32]` (`8 B`)
    {
        let k1 = emit_argmax_f32_stage1_sm70();
        let k2 = emit_argmax_f32_stage2_sm70();
        let p1_va = upload_k_sm70(&mut dev, stg, &k1)?;
        let p2_va = upload_k_sm70(&mut dev, stg, &k2)?;
        let vocab_shard = 62_080usize;
        let mut logits: Vec<f32> = (0..vocab_shard).map(|i| ((i * 37) % 1000) as f32 * 0.01 - 5.0).collect();
        let target_idx = 41_927usize;
        let target_val = 19.375f32;
        logits[target_idx] = target_val;
        let dl = dev.alloc_vram(vocab_shard * 4)?;
        let dpv = dev.alloc_vram(256 * 4)?;
        let dpi = dev.alloc_vram(256 * 4)?;
        let dout = dev.alloc_vram(16)?;
        let (l_va, pv_va, pi_va, o_va) = (
            dev.buf(dl).gpu_va, dev.buf(dpv).gpu_va, dev.buf(dpi).gpu_va, dev.buf(dout).gpu_va,
        );
        upload_bytes(&mut dev, stg, l_va, &f32_bytes(&logits))?;
        let mut a1 = [0u8; 28];
        a1[0..8].copy_from_slice(&l_va.to_le_bytes());
        a1[8..16].copy_from_slice(&pv_va.to_le_bytes());
        a1[16..24].copy_from_slice(&pi_va.to_le_bytes());
        a1[24..28].copy_from_slice(&(vocab_shard as u32).to_le_bytes());
        let ns1 = dev.launch_compute(p1_va, None, k1.regs, k1.barriers, k1.smem_bytes, 0, (256, 1, 1), (256, 1, 1), &a1, 1)?;
        let mut a2 = [0u8; 24];
        a2[0..8].copy_from_slice(&pv_va.to_le_bytes());
        a2[8..16].copy_from_slice(&pi_va.to_le_bytes());
        a2[16..24].copy_from_slice(&o_va.to_le_bytes());
        let ns2 = dev.launch_compute(p2_va, None, k2.regs, k2.barriers, k2.smem_bytes, 0, (1, 1, 1), (256, 1, 1), &a2, 1)?;
        let mut res_b = [0u8; 8];
        download_bytes(&mut dev, stg, o_va, &mut res_b)?;
        let got_idx = u32::from_le_bytes(res_b[0..4].try_into().unwrap()) as usize;
        let got_val = f32::from_le_bytes(res_b[4..8].try_into().unwrap());
        if got_idx != target_idx || got_val.to_bits() != target_val.to_bits() {
            return Err(format!(
                "argmax_stage1+2 FAILED: got ({got_idx}, {got_val}), expected ({target_idx}, {target_val})"
            ));
        }
        println!(
            "  [PASS] {:38} | N={vocab_shard} | idx={got_idx} val={got_val:.3} (0 ULP) | {:.1} us",
            "qwen35_argmax_f32_stage1+2_sm70",
            (ns1 + ns2) as f64 / 1e3
        );
    }

    // 12. ALL 25 Volta sm_70 Turbo GEMV & Fused-SwiGLU Kernels (N=133, K=4352 non-8 / non-512 tail!)
    println!("\n--- 12. Volta sm_70 Turbo GEMV + Fused-SwiGLU (All 12 Formats, 25 Kernels) ---");
    {
        let (n, kk) = (133usize, 4352usize);
        let nb = kk / 256;
        let ng = kk / 32;
        let x: Vec<f32> = (0..kk).map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.015).collect();
        let dx = dev.alloc_vram(kk * 4)?;
        let dy = dev.alloc_vram(n * 4)?;
        let (dx_va, dy_va) = (dev.buf(dx).gpu_va, dev.buf(dy).gpu_va);
        upload_bytes(&mut dev, stg, dx_va, &f32_bytes(&x))?;

        let iq3_lut_b = build_iq3_u8x4_lut_bytes();
        let diq3_lut = dev.alloc_vram(iq3_lut_b.len())?;
        let iq3s_lut_va = dev.buf(diq3_lut).gpu_va;
        let iq3xxs_lut_va = iq3s_lut_va + 2048;
        upload_bytes(&mut dev, stg, iq3s_lut_va, &iq3_lut_b)?;

        let grid_g = (((n + 7) / 8) as u32, 1u16, 1u16);
        let grid_s = (((n + 3) / 4) as u32, 1u16, 1u16);
        let mut out_b = vec![0u8; n * 4];

        // Helper: verify both standard 2-row GEMV and fused FFN gate+up+SwiGLU for 2-pointer formats
        let check_2ptr = |dev: &mut VoltaDevice,
                          out_b: &mut [u8],
                          k_g: GeneratedKernel,
                          k_s: GeneratedKernel,
                          qs0: &[u8],
                          ax0: &[u8],
                          cpu0: &[f32],
                          qs1: &[u8],
                          ax1: &[u8],
                          cpu1: &[f32],
                          tol: f32|
         -> Result<(), String> {
            let p_g = upload_k_sm70(dev, stg, &k_g)?;
            let p_s = upload_k_sm70(dev, stg, &k_s)?;
            let d_qs0 = dev.alloc_vram(qs0.len())?;
            let d_ax0 = dev.alloc_vram(ax0.len())?;
            let d_qs1 = dev.alloc_vram(qs1.len())?;
            let d_ax1 = dev.alloc_vram(ax1.len())?;
            let (qs0_va, ax0_va, qs1_va, ax1_va) = (
                dev.buf(d_qs0).gpu_va, dev.buf(d_ax0).gpu_va, dev.buf(d_qs1).gpu_va, dev.buf(d_ax1).gpu_va,
            );
            upload_bytes(dev, stg, qs0_va, qs0)?;
            upload_bytes(dev, stg, ax0_va, ax0)?;
            upload_bytes(dev, stg, qs1_va, qs1)?;
            upload_bytes(dev, stg, ax1_va, ax1)?;

            let mut pg = [0u8; 40];
            pg[0..8].copy_from_slice(&qs0_va.to_le_bytes());
            pg[8..16].copy_from_slice(&ax0_va.to_le_bytes());
            pg[16..24].copy_from_slice(&dx_va.to_le_bytes());
            pg[24..32].copy_from_slice(&dy_va.to_le_bytes());
            pg[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            pg[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns_g = dev.launch_compute(p_g, None, k_g.regs, k_g.barriers, k_g.smem_bytes, 0, grid_g, (k_g.block_x as u16, 1, 1), &pg, 1)?;
            download_bytes(dev, stg, dy_va, out_b)?;
            let err_g = max_abs_diff(&bytes_to_f32(out_b), cpu0);
            if err_g > tol {
                return Err(format!("{} FAILED: max_abs={err_g:.3e} > {tol:.1e}", k_g.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_g:.2e} | {:.1} us", k_g.name, ns_g as f64 / 1e3);

            let mut ps = [0u8; 56];
            ps[0..8].copy_from_slice(&qs0_va.to_le_bytes());
            ps[8..16].copy_from_slice(&ax0_va.to_le_bytes());
            ps[16..24].copy_from_slice(&qs1_va.to_le_bytes());
            ps[24..32].copy_from_slice(&ax1_va.to_le_bytes());
            ps[32..40].copy_from_slice(&dx_va.to_le_bytes());
            ps[40..48].copy_from_slice(&dy_va.to_le_bytes());
            ps[48..52].copy_from_slice(&(n as u32).to_le_bytes());
            ps[52..56].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns_s = dev.launch_compute(p_s, None, k_s.regs, k_s.barriers, k_s.smem_bytes, 0, grid_s, (k_s.block_x as u16, 1, 1), &ps, 1)?;
            download_bytes(dev, stg, dy_va, out_b)?;
            let cpu_sw: Vec<f32> = cpu0.iter().zip(cpu1).map(|(&g, &u)| silu_f32(g) * u).collect();
            let err_s = max_abs_diff(&bytes_to_f32(out_b), &cpu_sw);
            if err_s > tol {
                return Err(format!("{} FAILED: max_abs={err_s:.3e} > {tol:.1e}", k_s.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_s:.2e} | {:.1} us", k_s.name, ns_s as f64 / 1e3);
            Ok(())
        };

        // Helper: verify 3-pointer formats (Q6G16, Q3G16, IQ2G16) + optional LUT (IQ3_S, IQ3_XXS)
        let check_3ptr = |dev: &mut VoltaDevice,
                          out_b: &mut [u8],
                          k_g: GeneratedKernel,
                          k_s: GeneratedKernel,
                          lut_opt: Option<u64>,
                          a0: &[u8],
                          b0: &[u8],
                          c0: &[u8],
                          cpu0: &[f32],
                          a1: &[u8],
                          b1: &[u8],
                          c1: &[u8],
                          cpu1: &[f32],
                          tol: f32|
         -> Result<(), String> {
            let p_g = upload_k_sm70(dev, stg, &k_g)?;
            let p_s = upload_k_sm70(dev, stg, &k_s)?;
            let (da0, db0, dc0) = (dev.alloc_vram(a0.len())?, dev.alloc_vram(b0.len())?, dev.alloc_vram(c0.len())?);
            let (da1, db1, dc1) = (dev.alloc_vram(a1.len())?, dev.alloc_vram(b1.len())?, dev.alloc_vram(c1.len())?);
            let (a0v, b0v, c0v) = (dev.buf(da0).gpu_va, dev.buf(db0).gpu_va, dev.buf(dc0).gpu_va);
            let (a1v, b1v, c1v) = (dev.buf(da1).gpu_va, dev.buf(db1).gpu_va, dev.buf(dc1).gpu_va);
            upload_bytes(dev, stg, a0v, a0)?;
            upload_bytes(dev, stg, b0v, b0)?;
            upload_bytes(dev, stg, c0v, c0)?;
            upload_bytes(dev, stg, a1v, a1)?;
            upload_bytes(dev, stg, b1v, b1)?;
            upload_bytes(dev, stg, c1v, c1)?;

            let mut pg = [0u8; 56];
            pg[0..8].copy_from_slice(&a0v.to_le_bytes());
            pg[8..16].copy_from_slice(&b0v.to_le_bytes());
            pg[16..24].copy_from_slice(&c0v.to_le_bytes());
            let plen_g = if let Some(lva) = lut_opt {
                pg[24..32].copy_from_slice(&lva.to_le_bytes());
                pg[32..40].copy_from_slice(&dx_va.to_le_bytes());
                pg[40..48].copy_from_slice(&dy_va.to_le_bytes());
                pg[48..52].copy_from_slice(&(n as u32).to_le_bytes());
                pg[52..56].copy_from_slice(&(kk as u32).to_le_bytes());
                56
            } else {
                pg[24..32].copy_from_slice(&dx_va.to_le_bytes());
                pg[32..40].copy_from_slice(&dy_va.to_le_bytes());
                pg[40..44].copy_from_slice(&(n as u32).to_le_bytes());
                pg[44..48].copy_from_slice(&(kk as u32).to_le_bytes());
                48
            };
            let ns_g = dev.launch_compute(p_g, None, k_g.regs, k_g.barriers, k_g.smem_bytes, 0, grid_g, (k_g.block_x as u16, 1, 1), &pg[..plen_g], 1)?;
            download_bytes(dev, stg, dy_va, out_b)?;
            let err_g = max_abs_diff(&bytes_to_f32(out_b), cpu0);
            if err_g > tol {
                return Err(format!("{} FAILED: max_abs={err_g:.3e} > {tol:.1e}", k_g.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_g:.2e} | {:.1} us", k_g.name, ns_g as f64 / 1e3);

            let mut ps = [0u8; 80];
            ps[0..8].copy_from_slice(&a0v.to_le_bytes());
            ps[8..16].copy_from_slice(&b0v.to_le_bytes());
            ps[16..24].copy_from_slice(&c0v.to_le_bytes());
            ps[24..32].copy_from_slice(&a1v.to_le_bytes());
            ps[32..40].copy_from_slice(&b1v.to_le_bytes());
            ps[40..48].copy_from_slice(&c1v.to_le_bytes());
            let plen_s = if let Some(lva) = lut_opt {
                ps[48..56].copy_from_slice(&lva.to_le_bytes());
                ps[56..64].copy_from_slice(&dx_va.to_le_bytes());
                ps[64..72].copy_from_slice(&dy_va.to_le_bytes());
                ps[72..76].copy_from_slice(&(n as u32).to_le_bytes());
                ps[76..80].copy_from_slice(&(kk as u32).to_le_bytes());
                80
            } else {
                ps[48..56].copy_from_slice(&dx_va.to_le_bytes());
                ps[56..64].copy_from_slice(&dy_va.to_le_bytes());
                ps[64..68].copy_from_slice(&(n as u32).to_le_bytes());
                ps[68..72].copy_from_slice(&(kk as u32).to_le_bytes());
                72
            };
            let ns_s = dev.launch_compute(p_s, None, k_s.regs, k_s.barriers, k_s.smem_bytes, 0, grid_s, (k_s.block_x as u16, 1, 1), &ps[..plen_s], 1)?;
            download_bytes(dev, stg, dy_va, out_b)?;
            let cpu_sw: Vec<f32> = cpu0.iter().zip(cpu1).map(|(&g, &u)| silu_f32(g) * u).collect();
            let err_s = max_abs_diff(&bytes_to_f32(out_b), &cpu_sw);
            if err_s > tol {
                return Err(format!("{} FAILED: max_abs={err_s:.3e} > {tol:.1e}", k_s.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_s:.2e} | {:.1} us", k_s.name, ns_s as f64 / 1e3);
            Ok(())
        };

        // 12a. Turbo Q4_G32_BF16
        {
            let mk_q4 = |seed: usize| {
                let mut qs = vec![0u8; n * (kk / 2)];
                let mut dm = vec![0u32; n * ng];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..ng {
                        let d = bf16_to_f32(f32_to_bf16(0.015 + ((r * 7 + g * 3 + seed) % 19) as f32 * 0.002));
                        let m = bf16_to_f32(f32_to_bf16(0.08 + ((r * 5 + g * 11 + seed * 3) % 13) as f32 * 0.005));
                        dm[r * ng + g] = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                        for p in 0..16 {
                            let lo = ((r * 13 + g * 7 + p * 3 + seed) & 15) as u8;
                            let hi = ((r * 11 + g * 5 + p * 7 + 1 + seed) & 15) as u8;
                            qs[r * (kk / 2) + g * 16 + p] = lo | (hi << 4);
                            acc += (d * lo as f32 - m) as f64 * x[g * 32 + p * 2] as f64;
                            acc += (d * hi as f32 - m) as f64 * x[g * 32 + p * 2 + 1] as f64;
                        }
                    }
                    cpu[r] = acc as f32;
                }
                let dm_b: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
                (qs, dm_b, cpu)
            };
            let (q0, a0, c0) = mk_q4(0);
            let (q1, a1, c1) = mk_q4(7);
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_q4g32_sm70(false), emit_turbo_gemv_q4g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;
        }

        // 12b. Turbo Q5_G32_BF16
        {
            let mk_q5 = |seed: usize| {
                let mut qs = vec![0u8; n * (kk / 2)];
                let mut aux = vec![0u64; n * ng];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..ng {
                        let d = bf16_to_f32(f32_to_bf16(0.012 + ((r * 3 + g * 5 + seed) % 17) as f32 * 0.002));
                        let m = bf16_to_f32(f32_to_bf16(0.15 + ((r * 7 + g * 2 + seed) % 11) as f32 * 0.004));
                        let dm32 = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                        let mut qh = 0u32;
                        for p in 0..16 {
                            let q0 = ((r * 7 + g * 13 + p * 5 + seed) & 31) as u8;
                            let q1 = ((r * 11 + g * 3 + p * 9 + 1 + seed) & 31) as u8;
                            qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                            if q0 >= 16 { qh |= 1u32 << (p * 2); }
                            if q1 >= 16 { qh |= 1u32 << (p * 2 + 1); }
                            acc += (d * q0 as f32 - m) as f64 * x[g * 32 + p * 2] as f64;
                            acc += (d * q1 as f32 - m) as f64 * x[g * 32 + p * 2 + 1] as f64;
                        }
                        aux[r * ng + g] = (dm32 as u64) | ((qh as u64) << 32);
                    }
                    cpu[r] = acc as f32;
                }
                let ax_b: Vec<u8> = aux.iter().flat_map(|v| v.to_le_bytes()).collect();
                (qs, ax_b, cpu)
            };
            let (q0, a0, c0) = mk_q5(0);
            let (q1, a1, c1) = mk_q5(5);
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_q5g32_sm70(false), emit_turbo_gemv_q5g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;
        }

        // 12c. Turbo Q6_G16_BF16
        {
            let mk_q6 = |seed: usize| {
                let mut qs = vec![0u8; n * (kk / 2)];
                let mut qh = vec![0u64; n * ng];
                let mut sc = vec![0u32; n * ng];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..ng {
                        let s0 = bf16_to_f32(f32_to_bf16((((r + g * 3 + seed) % 15) as f32 - 7.0) * 0.005));
                        let s1 = bf16_to_f32(f32_to_bf16((((r * 5 + g + seed) % 15) as f32 - 7.0) * 0.005));
                        sc[r * ng + g] = (f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16);
                        let mut qh64 = 0u64;
                        for p in 0..16 {
                            let q0 = ((r * 5 + g * 11 + p * 7 + seed) & 63) as u8;
                            let q1 = ((r * 9 + g * 13 + p * 3 + 5 + seed) & 63) as u8;
                            qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                            qh64 |= (((q0 >> 4) & 3) as u64) << (p * 4);
                            qh64 |= (((q1 >> 4) & 3) as u64) << (p * 4 + 2);
                            let sl = if p < 8 { s0 } else { s1 };
                            acc += (sl * (q0 as i32 - 32) as f32) as f64 * x[g * 32 + p * 2] as f64;
                            acc += (sl * (q1 as i32 - 32) as f32) as f64 * x[g * 32 + p * 2 + 1] as f64;
                        }
                        qh[r * ng + g] = qh64;
                    }
                    cpu[r] = acc as f32;
                }
                let qh_b: Vec<u8> = qh.iter().flat_map(|v| v.to_le_bytes()).collect();
                let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                (qs, qh_b, sc_b, cpu)
            };
            let (a0, b0, c0, y0) = mk_q6(0);
            let (a1, b1, c1, y1) = mk_q6(9);
            check_3ptr(&mut dev, &mut out_b, emit_turbo_gemv_q6g16_sm70(false), emit_turbo_gemv_q6g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1, 2e-4)?;
        }

        // 12d. Turbo Native IQ4_XS (packed via real pack_iq4_xs_to_native_soa!)
        {
            let mk_iq4xs = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let mut raw = vec![0u8; n * nb * 136];
                let mut cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * 136;
                        let d = 0.0004 + ((r * 3 + b * 7 + seed) % 11) as f32 * 0.0001;
                        raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                        for j in 2..136 {
                            raw[off + j] = ((r * 17 + b * 23 + j * 13 + seed * 7) & 0xFF) as u8;
                        }
                    }
                    dequant_iq4_xs_row(&raw[r * nb * 136..(r + 1) * nb * 136], &mut row_f);
                    cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, hdr) = pack_iq4_xs_to_native_soa(&raw, n, kk)?;
                let hdr_b: Vec<u8> = hdr.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok((qs, hdr_b, cpu))
            };
            let (q0, a0, c0) = mk_iq4xs(0)?;
            let (q1, a1, c1) = mk_iq4xs(3)?;
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_iq4xs_sm70(false), emit_turbo_gemv_iq4xs_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;
        }

        // 12e. Turbo IQ4_G32_F32 (IQ4_NL)
        {
            let mk_iq4nl = |seed: usize| {
                let mut qs = vec![0u8; n * (kk / 2)];
                let mut sc = vec![0.0f32; n * ng];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..ng {
                        let s = (((r * 11 + g * 5 + seed) % 21) as f32 - 10.0) * 0.0005;
                        sc[r * ng + g] = s;
                        for p in 0..16 {
                            let lo = ((r * 3 + g * 7 + p * 11 + seed) & 15) as usize;
                            let hi = ((r * 9 + g * 5 + p * 3 + 2 + seed) & 15) as usize;
                            qs[r * (kk / 2) + g * 16 + p] = (lo as u8) | ((hi as u8) << 4);
                            acc += (s * KVALUES_IQ4NL[lo] as f32) as f64 * x[g * 32 + p * 2] as f64;
                            acc += (s * KVALUES_IQ4NL[hi] as f32) as f64 * x[g * 32 + p * 2 + 1] as f64;
                        }
                    }
                    cpu[r] = acc as f32;
                }
                (qs, f32_bytes(&sc), cpu)
            };
            let (q0, a0, c0) = mk_iq4nl(0);
            let (q1, a1, c1) = mk_iq4nl(5);
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_iq4g32_sm70(false), emit_turbo_gemv_iq4g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;
        }

        // 12f. Turbo Native IQ3_S (3.50 bpw, packed via real pack_iq3_s_to_native_soa!)
        {
            let mk_iq3s = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let mut raw = vec![0u8; n * nb * 110];
                let mut cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * 110;
                        let d = 0.002 + ((r * 5 + b * 3 + seed) % 9) as f32 * 0.0005;
                        raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                        for j in 2..110 {
                            raw[off + j] = ((r * 19 + b * 29 + j * 11 + seed * 5) & 0xFF) as u8;
                        }
                    }
                    dequant_iq3_s_row(&raw[r * nb * 110..(r + 1) * nb * 110], &mut row_f);
                    cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, sgn, meta) = pack_iq3_s_to_native_soa(&raw, n, kk)?;
                Ok((qs, sgn, meta, cpu))
            };
            let (a0, b0, c0, y0) = mk_iq3s(0)?;
            let (a1, b1, c1, y1) = mk_iq3s(4)?;
            check_3ptr(&mut dev, &mut out_b, emit_turbo_gemv_iq3_sm70(true, false), emit_turbo_gemv_iq3_sm70(true, true), Some(iq3s_lut_va), &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1, 5e-4)?;
        }

        // 12g. Turbo Native IQ3_XXS (3.25 bpw, packed via real pack_iq3_xxs_to_native_soa!)
        {
            let mk_iq3xxs = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let mut raw = vec![0u8; n * nb * 98];
                let mut cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * 98;
                        let d = 0.004 + ((r * 7 + b * 11 + seed) % 9) as f32 * 0.0005;
                        raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                        for j in 2..98 {
                            raw[off + j] = ((r * 23 + b * 13 + j * 17 + seed * 9) & 0xFF) as u8;
                        }
                    }
                    dequant_iq3_xxs_row(&raw[r * nb * 98..(r + 1) * nb * 98], &mut row_f);
                    cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, sgn, meta) = pack_iq3_xxs_to_native_soa(&raw, n, kk)?;
                let meta_b: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok((qs, sgn, meta_b, cpu))
            };
            let (a0, b0, c0, y0) = mk_iq3xxs(0)?;
            let (a1, b1, c1, y1) = mk_iq3xxs(6)?;
            check_3ptr(&mut dev, &mut out_b, emit_turbo_gemv_iq3_sm70(false, false), emit_turbo_gemv_iq3_sm70(false, true), Some(iq3xxs_lut_va), &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1, 2e-4)?;
        }

        // 12h. Turbo Q3_G16_F16 (Q3_K, 4.00 bpw)
        {
            let mk_q3k = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let mut raw = vec![0u8; n * nb * 110];
                let mut ggml_cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * 110;
                        for j in 0..108 {
                            raw[off + j] = ((r * 13 + b * 17 + j * 19 + seed * 3) & 0xFF) as u8;
                        }
                        let d = 0.002 + ((r * 3 + b * 5 + seed) % 11) as f32 * 0.0005;
                        raw[off + 108..off + 110].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                    }
                    dequant_q3_k_row(&raw[r * nb * 110..(r + 1) * nb * 110], &mut row_f);
                    ggml_cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, qh, sc) = pack_q3_k_to_q3g16_f16(&raw, n, kk)?;
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g16 in 0..(kk / 16) {
                        let dl = f16_to_f32(sc[r * (kk / 16) + g16]);
                        for sub in 0..2 {
                            let q16 = u16::from_le_bytes([
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2],
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2 + 1],
                            ]);
                            let hb = qh[r * (kk / 8) + g16 * 2 + sub];
                            for j in 0..8 {
                                let q3 = (((q16 >> (2 * j)) & 3) as i32) | ((((hb >> j) & 1) as i32) << 2);
                                acc += (dl * (q3 - 4) as f32) as f64 * x[g16 * 16 + sub * 8 + j] as f64;
                            }
                        }
                    }
                    cpu[r] = acc as f32;
                }
                let pack_err = max_abs_diff(&cpu, &ggml_cpu);
                if pack_err > 5e-3 {
                    return Err(format!("pack_q3_k_to_q3g16_f16 drift too large: {pack_err:.3e}"));
                }
                let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok((qs, qh, sc_b, cpu))
            };
            let (a0, b0, c0, y0) = mk_q3k(0)?;
            let (a1, b1, c1, y1) = mk_q3k(8)?;
            check_3ptr(&mut dev, &mut out_b, emit_turbo_gemv_q3g16_sm70(false), emit_turbo_gemv_q3g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1, 2e-4)?;
        }

        // 12i. Turbo IQ2_G16_F16 (Unified IQ2_S & IQ2_XS, 4.00 bpw)
        {
            let mk_iq2 = |ty: GgmlType, seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let bsz = if ty == GgmlType::Iq2S { 82 } else { 74 };
                let mut raw = vec![0u8; n * nb * bsz];
                let mut ggml_cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * bsz;
                        let d = 0.002 + ((r * 7 + b * 3 + seed) % 9) as f32 * 0.0005;
                        raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                        for j in 2..bsz {
                            raw[off + j] = ((r * 29 + b * 11 + j * 7 + seed * 13) & 0xFF) as u8;
                        }
                    }
                    if ty == GgmlType::Iq2S {
                        dequant_iq2_s_row(&raw[r * nb * bsz..(r + 1) * nb * bsz], &mut row_f);
                    } else {
                        dequant_iq2_xs_row(&raw[r * nb * bsz..(r + 1) * nb * bsz], &mut row_f);
                    }
                    ggml_cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, sgn, sc) = pack_iq2_to_iq2g16_f16(ty, &raw, n, kk)?;
                let mags = [8.0f32, 25.0, 43.0, 0.0];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g16 in 0..(kk / 16) {
                        let dl = f16_to_f32(sc[r * (kk / 16) + g16]) * 0.25;
                        for sub in 0..2 {
                            let q16 = u16::from_le_bytes([
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2],
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2 + 1],
                            ]);
                            let sb = sgn[r * (kk / 8) + g16 * 2 + sub];
                            for j in 0..8 {
                                let code = ((q16 >> (2 * j)) & 3) as usize;
                                let sign = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                                acc += (dl * mags[code] * sign) as f64 * x[g16 * 16 + sub * 8 + j] as f64;
                            }
                        }
                    }
                    cpu[r] = acc as f32;
                }
                let pack_err = max_abs_diff(&cpu, &ggml_cpu);
                if pack_err > 5e-3 {
                    return Err(format!("pack_iq2_to_iq2g16_f16 drift too large: {pack_err:.3e}"));
                }
                let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok((qs, sgn, sc_b, cpu))
            };
            // Test IQ2_S as gate AND IQ2_XS as up in the SAME unified fused SwiGLU kernel (matches 27B layer 0!)
            let (a0, b0, c0, y0) = mk_iq2(GgmlType::Iq2S, 0)?;
            let (a1, b1, c1, y1) = mk_iq2(GgmlType::Iq2Xs, 2)?;
            check_3ptr(&mut dev, &mut out_b, emit_turbo_gemv_iq2g16_sm70(false), emit_turbo_gemv_iq2g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1, 2e-4)?;
        }

        // 12j. Turbo Q2_G16_BF16 (Q2_K, 4.00 bpw)
        {
            let mk_q2k = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>), String> {
                let mut raw = vec![0u8; n * nb * 84];
                let mut ggml_cpu = vec![0.0f32; n];
                let mut row_f = vec![0.0f32; kk];
                for r in 0..n {
                    for b in 0..nb {
                        let off = (r * nb + b) * 84;
                        for j in 0..80 {
                            raw[off + j] = ((r * 11 + b * 23 + j * 13 + seed * 5) & 0xFF) as u8;
                        }
                        let d = 0.008 + ((r * 3 + b * 7 + seed) % 9) as f32 * 0.001;
                        let dm = 0.006 + ((r * 5 + b * 3 + seed) % 9) as f32 * 0.001;
                        raw[off + 80..off + 82].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                        raw[off + 82..off + 84].copy_from_slice(&f32_to_f16(dm).to_le_bytes());
                    }
                    dequant_q2_k_row(&raw[r * nb * 84..(r + 1) * nb * 84], &mut row_f);
                    ggml_cpu[r] = row_f.iter().zip(&x).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                }
                let (qs, dm) = pack_q2_k_to_q2g16_bf16(&raw, n, kk)?;
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g16 in 0..(kk / 16) {
                        let packed = dm[r * (kk / 16) + g16];
                        let dl = bf16_to_f32((packed & 0xFFFF) as u16);
                        let ml = bf16_to_f32((packed >> 16) as u16);
                        for sub in 0..2 {
                            let q16 = u16::from_le_bytes([
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2],
                                qs[r * (kk / 4) + (g16 * 2 + sub) * 2 + 1],
                            ]);
                            for j in 0..8 {
                                let q2 = ((q16 >> (2 * j)) & 3) as f32;
                                acc += (dl * q2 - ml) as f64 * x[g16 * 16 + sub * 8 + j] as f64;
                            }
                        }
                    }
                    cpu[r] = acc as f32;
                }
                let pack_err = max_abs_diff(&cpu, &ggml_cpu);
                if pack_err > 1e-2 {
                    return Err(format!("pack_q2_k_to_q2g16_bf16 drift too large: {pack_err:.3e}"));
                }
                let dm_b: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok((qs, dm_b, cpu))
            };
            let (q0, a0, c0) = mk_q2k(0)?;
            let (q1, a1, c1) = mk_q2k(3)?;
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_q2g16_sm70(false), emit_turbo_gemv_q2g16_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;
        }

        // 12k. Turbo Q8_G32_F32
        {
            let mk_q8 = |seed: usize| {
                let mut qs = vec![0u8; n * kk];
                let mut sc = vec![0.0f32; n * ng];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for g in 0..ng {
                        let s = 0.002 + ((r * 3 + g * 7 + seed) % 13) as f32 * 0.0003;
                        sc[r * ng + g] = s;
                        for j in 0..32 {
                            let q = (((r * 17 + g * 5 + j * 11 + seed * 3) % 251) as i32 - 125) as i8;
                            qs[r * kk + g * 32 + j] = q as u8;
                            acc += (s * q as f32) as f64 * x[g * 32 + j] as f64;
                        }
                    }
                    cpu[r] = acc as f32;
                }
                (qs, f32_bytes(&sc), cpu)
            };
            let (q0, a0, c0) = mk_q8(0);
            let (q1, a1, c1) = mk_q8(4);
            check_2ptr(&mut dev, &mut out_b, emit_turbo_gemv_q8g32_sm70(false), emit_turbo_gemv_q8g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1, 2e-4)?;

            // 12k-2. Small-N Q8_G32 (N=96, K=5120 -> 1 CTA per row, 256 threads/CTA, tail K > 4096!)
            let (sn, sk) = (96usize, 5120usize);
            let sng = sk / 32;
            let sx: Vec<f32> = (0..sk).map(|i| (((i * 31 + 7) % 43) as f32 - 21.0) * 0.015).collect();
            let mut sqs = vec![0u8; sn * sk];
            let mut ssc = vec![0.0f32; sn * sng];
            let mut scpu = vec![0.0f32; sn];
            for r in 0..sn {
                let mut acc = 0.0f64;
                for g in 0..sng {
                    let s = 0.002 + ((r * 5 + g * 3) % 13) as f32 * 0.0003;
                    ssc[r * sng + g] = s;
                    for j in 0..32 {
                        let q = (((r * 19 + g * 7 + j * 13) % 251) as i32 - 125) as i8;
                        sqs[r * sk + g * 32 + j] = q as u8;
                        acc += (s * q as f32) as f64 * sx[g * 32 + j] as f64;
                    }
                }
                scpu[r] = acc as f32;
            }
            let k_sm = emit_turbo_gemv_q8g32_smalln_sm70();
            let p_sm = upload_k_sm70(&mut dev, stg, &k_sm)?;
            let d_sqs = dev.alloc_vram(sqs.len())?;
            let d_ssc = dev.alloc_vram(ssc.len() * 4)?;
            let d_sx = dev.alloc_vram(sk * 4)?;
            let d_sy = dev.alloc_vram(sn * 4)?;
            let (sqs_va, ssc_va, sx_va, sy_va) = (
                dev.buf(d_sqs).gpu_va, dev.buf(d_ssc).gpu_va, dev.buf(d_sx).gpu_va, dev.buf(d_sy).gpu_va,
            );
            upload_bytes(&mut dev, stg, sqs_va, &sqs)?;
            upload_bytes(&mut dev, stg, ssc_va, &f32_bytes(&ssc))?;
            upload_bytes(&mut dev, stg, sx_va, &f32_bytes(&sx))?;
            let mut psm = [0u8; 40];
            psm[0..8].copy_from_slice(&sqs_va.to_le_bytes());
            psm[8..16].copy_from_slice(&ssc_va.to_le_bytes());
            psm[16..24].copy_from_slice(&sx_va.to_le_bytes());
            psm[24..32].copy_from_slice(&sy_va.to_le_bytes());
            psm[32..36].copy_from_slice(&(sn as u32).to_le_bytes());
            psm[36..40].copy_from_slice(&(sk as u32).to_le_bytes());
            let ns_sm = dev.launch_compute(p_sm, None, k_sm.regs, k_sm.barriers, k_sm.smem_bytes, 0, (sn as u32, 1, 1), (k_sm.block_x as u16, 1, 1), &psm, 1)?;
            let mut sout = vec![0u8; sn * 4];
            download_bytes(&mut dev, stg, sy_va, &mut sout)?;
            let got_sm = bytes_to_f32(&sout);
            let err_sm = max_abs_diff(&got_sm, &scpu);
            if err_sm > 2e-4 {
                return Err(format!(
                    "{} FAILED: max_abs={err_sm:.3e} > 2e-4 | got={:?} cpu={:?}",
                    k_sm.name, &got_sm[..4], &scpu[..4]
                ));
            }
            println!("  [PASS] {:38} | {sn}x{sk} | max_abs={err_sm:.2e} | {:.1} us", k_sm.name, ns_sm as f64 / 1e3);
        }

        // 12l. Turbo Native BF16 (GEMV + Fused SwiGLU)
        {
            let mk_bf16 = |seed: usize| {
                let mut w = vec![0u16; n * kk];
                let mut cpu = vec![0.0f32; n];
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for j in 0..kk {
                        let b = f32_to_bf16((((r * 13 + j * 7 + seed) % 37) as f32 - 18.0) * 0.02);
                        w[r * kk + j] = b;
                        acc += bf16_to_f32(b) as f64 * x[j] as f64;
                    }
                    cpu[r] = acc as f32;
                }
                let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
                (wb, cpu)
            };
            let (w0, c0) = mk_bf16(0);
            let (w1, c1) = mk_bf16(7);
            let k_g = emit_turbo_gemv_bf16_sm70(false);
            let k_s = emit_turbo_gemv_bf16_sm70(true);
            let p_g = upload_k_sm70(&mut dev, stg, &k_g)?;
            let p_s = upload_k_sm70(&mut dev, stg, &k_s)?;
            let dw0 = dev.alloc_vram(w0.len())?;
            let dw1 = dev.alloc_vram(w1.len())?;
            let (w0v, w1v) = (dev.buf(dw0).gpu_va, dev.buf(dw1).gpu_va);
            upload_bytes(&mut dev, stg, w0v, &w0)?;
            upload_bytes(&mut dev, stg, w1v, &w1)?;

            let mut pg = [0u8; 32];
            pg[0..8].copy_from_slice(&w0v.to_le_bytes());
            pg[8..16].copy_from_slice(&dx_va.to_le_bytes());
            pg[16..24].copy_from_slice(&dy_va.to_le_bytes());
            pg[24..28].copy_from_slice(&(n as u32).to_le_bytes());
            pg[28..32].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns_g = dev.launch_compute(p_g, None, k_g.regs, k_g.barriers, 0, 0, grid_g, (k_g.block_x as u16, 1, 1), &pg, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let err_g = max_abs_diff(&bytes_to_f32(&out_b), &c0);
            if err_g > 2e-4 {
                return Err(format!("{} FAILED: max_abs={err_g:.3e}", k_g.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_g:.2e} | {:.1} us", k_g.name, ns_g as f64 / 1e3);

            let mut ps = [0u8; 40];
            ps[0..8].copy_from_slice(&w0v.to_le_bytes());
            ps[8..16].copy_from_slice(&w1v.to_le_bytes());
            ps[16..24].copy_from_slice(&dx_va.to_le_bytes());
            ps[24..32].copy_from_slice(&dy_va.to_le_bytes());
            ps[32..36].copy_from_slice(&(n as u32).to_le_bytes());
            ps[36..40].copy_from_slice(&(kk as u32).to_le_bytes());
            let ns_s = dev.launch_compute(p_s, None, k_s.regs, k_s.barriers, 0, 0, grid_s, (k_s.block_x as u16, 1, 1), &ps, 1)?;
            download_bytes(&mut dev, stg, dy_va, &mut out_b)?;
            let cpu_sw: Vec<f32> = c0.iter().zip(&c1).map(|(&g, &u)| silu_f32(g) * u).collect();
            let err_s = max_abs_diff(&bytes_to_f32(&out_b), &cpu_sw);
            if err_s > 2e-4 {
                return Err(format!("{} FAILED: max_abs={err_s:.3e}", k_s.name));
            }
            println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_s:.2e} | {:.1} us", k_s.name, ns_s as f64 / 1e3);
        }

        // 13. Live V100 HBM2 Bandwidth Micro-Benchmark (N=16384, K=5120, PSEUDO-RANDOM NON-ZERO WEIGHTS!)
        println!("\n--- 13. Live V100 HBM2 Bandwidth Micro-Benchmark (16384 x 5120, random weights, 30 iters) ---");
        {
            let (bn, bk) = (16384usize, 5120usize);
            let iters = 30usize;
            let bx = dev.alloc_vram(bk * 4)?;
            let by = dev.alloc_vram(bn * 4)?;
            let (bx_va, by_va) = (dev.buf(bx).gpu_va, dev.buf(by).gpu_va);
            let big_a = dev.alloc_vram(bn * bk * 2)?; // 160 MiB reusable pool
            let big_b = dev.alloc_vram(bn * (bk / 32) * 8)?; // 20 MiB aux pool
            let big_c = dev.alloc_vram(bn * (bk / 32) * 4)?; // 10 MiB aux2 pool
            let (va_a, va_b, va_c) = (dev.buf(big_a).gpu_va, dev.buf(big_b).gpu_va, dev.buf(big_c).gpu_va);
            // Fill with pseudo-random non-zero bytes so SMEM/LUT bank conflicts match REAL model weights!
            let mut rnd_chunk = vec![0u8; 4 * 1024 * 1024];
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            for ch in rnd_chunk.chunks_exact_mut(8) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ch.copy_from_slice(&rng.to_le_bytes());
            }
            for &(dst, total) in &[(va_a, bn * bk * 2), (va_b, bn * (bk / 32) * 8), (va_c, bn * (bk / 32) * 4)] {
                let mut off = 0usize;
                while off < total {
                    let len = (total - off).min(rnd_chunk.len());
                    upload_bytes(&mut dev, stg, dst + off as u64, &rnd_chunk[..len])?;
                    off += len;
                }
            }
            let bx_vals: Vec<f32> = (0..bk).map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.01).collect();
            upload_bytes(&mut dev, stg, bx_va, &f32_bytes(&bx_vals))?;
            let g_big = ((bn as u32 + 7) / 8, 1u16, 1u16);

            let bench_2p = |dev: &mut VoltaDevice, k: GeneratedKernel, bytes: usize| -> Result<(), String> {
                let pva = upload_k_sm70(dev, stg, &k)?;
                let mut p = [0u8; 40];
                p[0..8].copy_from_slice(&va_a.to_le_bytes());
                p[8..16].copy_from_slice(&va_b.to_le_bytes());
                p[16..24].copy_from_slice(&bx_va.to_le_bytes());
                p[24..32].copy_from_slice(&by_va.to_le_bytes());
                p[32..36].copy_from_slice(&(bn as u32).to_le_bytes());
                p[36..40].copy_from_slice(&(bk as u32).to_le_bytes());
                let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, 3)?;
                let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, iters)?;
                let us = (ns as f64 / iters as f64) / 1e3;
                let gbs = (bytes as f64) / (us * 1e-6) / 1e9;
                println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, gbs);
                Ok(())
            };
            bench_2p(&mut dev, emit_gemv_q4g32_bf16_f32_sm70(), bn * (bk / 2 + bk / 32 * 4))?;
            bench_2p(&mut dev, emit_turbo_gemv_q4g32_sm70(false), bn * (bk / 2 + bk / 32 * 4))?;
            bench_2p(&mut dev, emit_turbo_gemv_q5g32_sm70(false), bn * (bk / 2 + bk / 32 * 8))?;
            bench_2p(&mut dev, emit_turbo_gemv_iq4xs_sm70(false), bn * (bk / 2 + bk / 256 * 8))?;

            // Q6_G16
            {
                let k = emit_turbo_gemv_q6g16_sm70(false);
                let pva = upload_k_sm70(&mut dev, stg, &k)?;
                let mut p = [0u8; 48];
                p[0..8].copy_from_slice(&va_a.to_le_bytes());
                p[8..16].copy_from_slice(&va_b.to_le_bytes());
                p[16..24].copy_from_slice(&va_c.to_le_bytes());
                p[24..32].copy_from_slice(&bx_va.to_le_bytes());
                p[32..40].copy_from_slice(&by_va.to_le_bytes());
                p[40..44].copy_from_slice(&(bn as u32).to_le_bytes());
                p[44..48].copy_from_slice(&(bk as u32).to_le_bytes());
                let bytes = bn * (bk / 2 + bk / 32 * 12);
                let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, 3)?;
                let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, iters)?;
                let us = (ns as f64 / iters as f64) / 1e3;
                println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
            }
            // IQ3_S & IQ3_XXS
            for &(is_s, bpw_num, lva) in &[(true, 112usize, iq3s_lut_va), (false, 104usize, iq3xxs_lut_va)] {
                let k = emit_turbo_gemv_iq3_sm70(is_s, false);
                let pva = upload_k_sm70(&mut dev, stg, &k)?;
                let mut p = [0u8; 56];
                p[0..8].copy_from_slice(&va_a.to_le_bytes());
                p[8..16].copy_from_slice(&va_b.to_le_bytes());
                p[16..24].copy_from_slice(&va_c.to_le_bytes());
                p[24..32].copy_from_slice(&lva.to_le_bytes());
                p[32..40].copy_from_slice(&bx_va.to_le_bytes());
                p[40..48].copy_from_slice(&by_va.to_le_bytes());
                p[48..52].copy_from_slice(&(bn as u32).to_le_bytes());
                p[52..56].copy_from_slice(&(bk as u32).to_le_bytes());
                let bytes = bn * (bk / 256) * bpw_num;
                let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, 3)?;
                let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, iters)?;
                let us = (ns as f64 / iters as f64) / 1e3;
                println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
            }
            // BF16 legacy vs turbo
            for k in [emit_gemv_bf16_f32_sm70(), emit_turbo_gemv_bf16_sm70(false)] {
                let pva = upload_k_sm70(&mut dev, stg, &k)?;
                let mut p = [0u8; 32];
                p[0..8].copy_from_slice(&va_a.to_le_bytes());
                p[8..16].copy_from_slice(&bx_va.to_le_bytes());
                p[16..24].copy_from_slice(&by_va.to_le_bytes());
                p[24..28].copy_from_slice(&(bn as u32).to_le_bytes());
                p[28..32].copy_from_slice(&(bk as u32).to_le_bytes());
                let bytes = bn * bk * 2;
                let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, 3)?;
                let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (k.block_x as u16, 1, 1), &p, iters)?;
                let us = (ns as f64 / iters as f64) / 1e3;
                println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
            }
            // Small-N Q8_G32 benchmark (96 x 5120: w_alpha + w_beta concatenated!)
            for (k, g) in [
                (emit_turbo_gemv_q8g32_sm70(false), (12u32, 1u16, 1u16)),
                (emit_turbo_gemv_q8g32_smalln_sm70(), (96u32, 1u16, 1u16)),
            ] {
                let pva = upload_k_sm70(&mut dev, stg, &k)?;
                let mut p = [0u8; 40];
                p[0..8].copy_from_slice(&va_a.to_le_bytes());
                p[8..16].copy_from_slice(&va_b.to_le_bytes());
                p[16..24].copy_from_slice(&bx_va.to_le_bytes());
                p[24..32].copy_from_slice(&by_va.to_le_bytes());
                p[32..36].copy_from_slice(&96u32.to_le_bytes());
                p[36..40].copy_from_slice(&(bk as u32).to_le_bytes());
                let bytes = 96 * (bk + bk / 32 * 4);
                let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g, (k.block_x as u16, 1, 1), &p, 3)?;
                let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g, (k.block_x as u16, 1, 1), &p, iters)?;
                let us = (ns as f64 / iters as f64) / 1e3;
                println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s (96x5120)", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
            }
            // 14. ALL 17 Volta sm_70 Q8_1 + DP4A (IDP.4A.S8.S8) Kernels — Live Accuracy + Real-Random HBM2 BW!
            println!("\n--- 14. Volta sm_70 Q8_1 + DP4A (IDP.4A.S8.S8) Kernels (17 Kernels) ---");
            {
                let d_xq = dev.alloc_vram(kk)?;
                let d_xds = dev.alloc_vram((kk / 32) * 8)?;
                let (xq_va, xds_va) = (dev.buf(d_xq).gpu_va, dev.buf(d_xds).gpu_va);

                // 14a. Quantize x[0..kk] on GPU and verify exact Q8_1 output vs CPU!
                let kq = emit_quantize_f32_to_q8_1_sm70();
                let pq = upload_k_sm70(&mut dev, stg, &kq)?;
                let mut ppq = [0u8; 32];
                ppq[0..8].copy_from_slice(&dx_va.to_le_bytes());
                ppq[8..16].copy_from_slice(&xq_va.to_le_bytes());
                ppq[16..24].copy_from_slice(&xds_va.to_le_bytes());
                ppq[24..28].copy_from_slice(&(kk as u32).to_le_bytes());
                let ns_q = dev.launch_compute(pq, None, kq.regs, kq.barriers, 0, 0, (((kk + 127) / 128) as u32, 1, 1), (128, 1, 1), &ppq, 1)?;
                let mut got_xq = vec![0u8; kk];
                let mut got_xds_b = vec![0u8; (kk / 32) * 8];
                download_bytes(&mut dev, stg, xq_va, &mut got_xq)?;
                download_bytes(&mut dev, stg, xds_va, &mut got_xds_b)?;
                let got_xds = bytes_to_f32(&got_xds_b);

                // CPU reference Q8_1 & reconstructed x_q8 (so we check exact DP4A match!)
                let mut x_rec = vec![0.0f32; kk];
                let mut x_sum_g = vec![0.0f32; kk / 32];
                let mut max_q_err = 0i32;
                let mut max_ds_err = 0.0f32;
                for g in 0..(kk / 32) {
                    let amax = x[g * 32..(g + 1) * 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sum: f32 = x[g * 32..(g + 1) * 32].iter().sum();
                    let d = amax / 127.0;
                    let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    max_ds_err = max_ds_err.max((got_xds[g * 2] - d).abs());
                    max_ds_err = max_ds_err.max((got_xds[g * 2 + 1] - (-0.25 * sum)).abs());
                    x_sum_g[g] = sum;
                    for j in 0..32 {
                        let q_cpu = (x[g * 32 + j] * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8;
                        let q_gpu = got_xq[g * 32 + j] as i8;
                        max_q_err = max_q_err.max((q_gpu as i32 - q_cpu as i32).abs());
                        x_rec[g * 32 + j] = (q_gpu as f32) * got_xds[g * 2];
                    }
                }
                if max_q_err > 1 || max_ds_err > 1e-6 {
                    return Err(format!("qwen35_quantize_f32_to_q8_1_sm70 FAILED: max_q_err={max_q_err}, max_ds_err={max_ds_err:.3e}"));
                }
                println!("  [PASS] {:38} | K={kk} | max_q_err={max_q_err} max_ds_err={max_ds_err:.2e} | {:.1} us", kq.name, ns_q as f64 / 1e3);

                // Helper: verify DP4A 2-ptr GEMV + Fused-SwiGLU
                let check_dp4a_2p = |dev: &mut VoltaDevice,
                                     out_b: &mut [u8],
                                     k_g: GeneratedKernel,
                                     k_s: GeneratedKernel,
                                     qs0: &[u8], ax0: &[u8], cpu0: &[f32],
                                     qs1: &[u8], ax1: &[u8], cpu1: &[f32]| -> Result<(), String> {
                    let p_g = upload_k_sm70(dev, stg, &k_g)?;
                    let p_s = upload_k_sm70(dev, stg, &k_s)?;
                    let (d0, a0, d1, a1) = (dev.alloc_vram(qs0.len())?, dev.alloc_vram(ax0.len())?, dev.alloc_vram(qs1.len())?, dev.alloc_vram(ax1.len())?);
                    let (v0, va0, v1, va1) = (dev.buf(d0).gpu_va, dev.buf(a0).gpu_va, dev.buf(d1).gpu_va, dev.buf(a1).gpu_va);
                    upload_bytes(dev, stg, v0, qs0)?; upload_bytes(dev, stg, va0, ax0)?;
                    upload_bytes(dev, stg, v1, qs1)?; upload_bytes(dev, stg, va1, ax1)?;
                    let mut pg = [0u8; 48];
                    pg[0..8].copy_from_slice(&v0.to_le_bytes());
                    pg[8..16].copy_from_slice(&va0.to_le_bytes());
                    pg[16..24].copy_from_slice(&xq_va.to_le_bytes());
                    pg[24..32].copy_from_slice(&xds_va.to_le_bytes());
                    pg[32..40].copy_from_slice(&dy_va.to_le_bytes());
                    pg[40..44].copy_from_slice(&(n as u32).to_le_bytes());
                    pg[44..48].copy_from_slice(&(kk as u32).to_le_bytes());
                    let ns_g = dev.launch_compute(p_g, None, k_g.regs, k_g.barriers, k_g.smem_bytes, 0, grid_g, (128, 1, 1), &pg, 1)?;
                    download_bytes(dev, stg, dy_va, out_b)?;
                    let err_g = max_abs_diff(&bytes_to_f32(out_b), cpu0);
                    if err_g > 2e-4 {
                        return Err(format!("{} FAILED: max_abs={err_g:.3e} got={:?} cpu={:?}", k_g.name, &bytes_to_f32(out_b)[..4], &cpu0[..4]));
                    }
                    println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_g:.2e} | {:.1} us", k_g.name, ns_g as f64 / 1e3);

                    let mut ps = [0u8; 64];
                    ps[0..8].copy_from_slice(&v0.to_le_bytes());
                    ps[8..16].copy_from_slice(&va0.to_le_bytes());
                    ps[16..24].copy_from_slice(&v1.to_le_bytes());
                    ps[24..32].copy_from_slice(&va1.to_le_bytes());
                    ps[32..40].copy_from_slice(&xq_va.to_le_bytes());
                    ps[40..48].copy_from_slice(&xds_va.to_le_bytes());
                    ps[48..56].copy_from_slice(&dy_va.to_le_bytes());
                    ps[56..60].copy_from_slice(&(n as u32).to_le_bytes());
                    ps[60..64].copy_from_slice(&(kk as u32).to_le_bytes());
                    let ns_s = dev.launch_compute(p_s, None, k_s.regs, k_s.barriers, k_s.smem_bytes, 0, grid_s, (128, 1, 1), &ps, 1)?;
                    download_bytes(dev, stg, dy_va, out_b)?;
                    let cpu_sw: Vec<f32> = cpu0.iter().zip(cpu1).map(|(&g, &u)| silu_f32(g) * u).collect();
                    let err_s = max_abs_diff(&bytes_to_f32(out_b), &cpu_sw);
                    if err_s > 2e-4 {
                        return Err(format!("{} FAILED: max_abs={err_s:.3e}", k_s.name));
                    }
                    println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_s:.2e} | {:.1} us", k_s.name, ns_s as f64 / 1e3);
                    Ok(())
                };

                // Helper: verify DP4A 3-ptr (+ optional LUT) GEMV + Fused-SwiGLU
                let check_dp4a_3p = |dev: &mut VoltaDevice,
                                     out_b: &mut [u8],
                                     k_g: GeneratedKernel,
                                     k_s: GeneratedKernel,
                                     lut_opt: Option<u64>,
                                     a0: &[u8], b0: &[u8], c0: &[u8], cpu0: &[f32],
                                     a1: &[u8], b1: &[u8], c1: &[u8], cpu1: &[f32]| -> Result<(), String> {
                    let p_g = upload_k_sm70(dev, stg, &k_g)?;
                    let p_s = upload_k_sm70(dev, stg, &k_s)?;
                    let (da0, db0, dc0) = (dev.alloc_vram(a0.len())?, dev.alloc_vram(b0.len())?, dev.alloc_vram(c0.len())?);
                    let (da1, db1, dc1) = (dev.alloc_vram(a1.len())?, dev.alloc_vram(b1.len())?, dev.alloc_vram(c1.len())?);
                    let (a0v, b0v, c0v) = (dev.buf(da0).gpu_va, dev.buf(db0).gpu_va, dev.buf(dc0).gpu_va);
                    let (a1v, b1v, c1v) = (dev.buf(da1).gpu_va, dev.buf(db1).gpu_va, dev.buf(dc1).gpu_va);
                    upload_bytes(dev, stg, a0v, a0)?; upload_bytes(dev, stg, b0v, b0)?; upload_bytes(dev, stg, c0v, c0)?;
                    upload_bytes(dev, stg, a1v, a1)?; upload_bytes(dev, stg, b1v, b1)?; upload_bytes(dev, stg, c1v, c1)?;

                    let mut pg = [0u8; 64];
                    pg[0..8].copy_from_slice(&a0v.to_le_bytes());
                    pg[8..16].copy_from_slice(&b0v.to_le_bytes());
                    pg[16..24].copy_from_slice(&c0v.to_le_bytes());
                    let plen_g = if let Some(lva) = lut_opt {
                        pg[24..32].copy_from_slice(&lva.to_le_bytes());
                        pg[32..40].copy_from_slice(&xq_va.to_le_bytes());
                        pg[40..48].copy_from_slice(&xds_va.to_le_bytes());
                        pg[48..56].copy_from_slice(&dy_va.to_le_bytes());
                        pg[56..60].copy_from_slice(&(n as u32).to_le_bytes());
                        pg[60..64].copy_from_slice(&(kk as u32).to_le_bytes());
                        64
                    } else {
                        pg[24..32].copy_from_slice(&xq_va.to_le_bytes());
                        pg[32..40].copy_from_slice(&xds_va.to_le_bytes());
                        pg[40..48].copy_from_slice(&dy_va.to_le_bytes());
                        pg[48..52].copy_from_slice(&(n as u32).to_le_bytes());
                        pg[52..56].copy_from_slice(&(kk as u32).to_le_bytes());
                        56
                    };
                    let ns_g = dev.launch_compute(p_g, None, k_g.regs, k_g.barriers, k_g.smem_bytes, 0, grid_g, (128, 1, 1), &pg[..plen_g], 1)?;
                    download_bytes(dev, stg, dy_va, out_b)?;
                    let err_g = max_abs_diff(&bytes_to_f32(out_b), cpu0);
                    if err_g > 2e-4 {
                        return Err(format!("{} FAILED: max_abs={err_g:.3e} got={:?} cpu={:?}", k_g.name, &bytes_to_f32(out_b)[..4], &cpu0[..4]));
                    }
                    println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_g:.2e} | {:.1} us", k_g.name, ns_g as f64 / 1e3);

                    let mut ps = [0u8; 88];
                    ps[0..8].copy_from_slice(&a0v.to_le_bytes());
                    ps[8..16].copy_from_slice(&b0v.to_le_bytes());
                    ps[16..24].copy_from_slice(&c0v.to_le_bytes());
                    ps[24..32].copy_from_slice(&a1v.to_le_bytes());
                    ps[32..40].copy_from_slice(&b1v.to_le_bytes());
                    ps[40..48].copy_from_slice(&c1v.to_le_bytes());
                    let plen_s = if let Some(lva) = lut_opt {
                        ps[48..56].copy_from_slice(&lva.to_le_bytes());
                        ps[56..64].copy_from_slice(&xq_va.to_le_bytes());
                        ps[64..72].copy_from_slice(&xds_va.to_le_bytes());
                        ps[72..80].copy_from_slice(&dy_va.to_le_bytes());
                        ps[80..84].copy_from_slice(&(n as u32).to_le_bytes());
                        ps[84..88].copy_from_slice(&(kk as u32).to_le_bytes());
                        88
                    } else {
                        ps[48..56].copy_from_slice(&xq_va.to_le_bytes());
                        ps[56..64].copy_from_slice(&xds_va.to_le_bytes());
                        ps[64..72].copy_from_slice(&dy_va.to_le_bytes());
                        ps[72..76].copy_from_slice(&(n as u32).to_le_bytes());
                        ps[76..80].copy_from_slice(&(kk as u32).to_le_bytes());
                        80
                    };
                    let ns_s = dev.launch_compute(p_s, None, k_s.regs, k_s.barriers, k_s.smem_bytes, 0, grid_s, (128, 1, 1), &ps[..plen_s], 1)?;
                    download_bytes(dev, stg, dy_va, out_b)?;
                    let cpu_sw: Vec<f32> = cpu0.iter().zip(cpu1).map(|(&g, &u)| silu_f32(g) * u).collect();
                    let err_s = max_abs_diff(&bytes_to_f32(out_b), &cpu_sw);
                    if err_s > 2e-4 {
                        return Err(format!("{} FAILED: max_abs={err_s:.3e}", k_s.name));
                    }
                    println!("  [PASS] {:38} | {n}x{kk} | max_abs={err_s:.2e} | {:.1} us", k_s.name, ns_s as f64 / 1e3);
                    Ok(())
                };

                // 14b. DP4A IQ4_XS
                {
                    let mk = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>), String> {
                        let mut raw = vec![0u8; n * nb * 136];
                        let mut cpu = vec![0.0f32; n];
                        let mut row_f = vec![0.0f32; kk];
                        for r in 0..n {
                            for b in 0..nb {
                                let off = (r * nb + b) * 136;
                                let d = 0.0004 + ((r * 3 + b * 7 + seed) % 11) as f32 * 0.0001;
                                raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                                for j in 2..136 { raw[off + j] = ((r * 17 + b * 23 + j * 13 + seed * 7) & 0xFF) as u8; }
                            }
                            dequant_iq4_xs_row(&raw[r * nb * 136..(r + 1) * nb * 136], &mut row_f);
                            cpu[r] = row_f.iter().zip(&x_rec).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                        }
                        let (qs, hdr) = pack_iq4_xs_to_native_soa(&raw, n, kk)?;
                        let hdr_b: Vec<u8> = hdr.iter().flat_map(|v| v.to_le_bytes()).collect();
                        Ok((qs, hdr_b, cpu))
                    };
                    let (q0, a0, c0) = mk(0)?;
                    let (q1, a1, c1) = mk(3)?;
                    check_dp4a_2p(&mut dev, &mut out_b, emit_dp4a_gemv_iq4xs_sm70(false), emit_dp4a_gemv_iq4xs_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1)?;
                }
                // 14c. DP4A IQ3_S & IQ3_XXS
                {
                    let mk_s = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                        let mut raw = vec![0u8; n * nb * 110];
                        let mut cpu = vec![0.0f32; n];
                        let mut row_f = vec![0.0f32; kk];
                        for r in 0..n {
                            for b in 0..nb {
                                let off = (r * nb + b) * 110;
                                let d = 0.002 + ((r * 5 + b * 3 + seed) % 9) as f32 * 0.0005;
                                raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                                for j in 2..110 { raw[off + j] = ((r * 19 + b * 29 + j * 11 + seed * 5) & 0xFF) as u8; }
                            }
                            dequant_iq3_s_row(&raw[r * nb * 110..(r + 1) * nb * 110], &mut row_f);
                            cpu[r] = row_f.iter().zip(&x_rec).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                        }
                        let (qs, sgn, meta) = pack_iq3_s_to_native_soa(&raw, n, kk)?;
                        Ok((qs, sgn, meta, cpu))
                    };
                    let (a0, b0, c0, y0) = mk_s(0)?;
                    let (a1, b1, c1, y1) = mk_s(4)?;
                    check_dp4a_3p(&mut dev, &mut out_b, emit_dp4a_gemv_iq3_sm70(true, false), emit_dp4a_gemv_iq3_sm70(true, true), Some(iq3s_lut_va), &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1)?;

                    let mk_x = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                        let mut raw = vec![0u8; n * nb * 98];
                        let mut cpu = vec![0.0f32; n];
                        let mut row_f = vec![0.0f32; kk];
                        for r in 0..n {
                            for b in 0..nb {
                                let off = (r * nb + b) * 98;
                                let d = 0.004 + ((r * 7 + b * 11 + seed) % 9) as f32 * 0.0005;
                                raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                                for j in 2..98 { raw[off + j] = ((r * 23 + b * 13 + j * 17 + seed * 9) & 0xFF) as u8; }
                            }
                            dequant_iq3_xxs_row(&raw[r * nb * 98..(r + 1) * nb * 98], &mut row_f);
                            cpu[r] = row_f.iter().zip(&x_rec).map(|(&w, &xv)| w as f64 * xv as f64).sum::<f64>() as f32;
                        }
                        let (qs, sgn, meta) = pack_iq3_xxs_to_native_soa(&raw, n, kk)?;
                        let meta_b: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
                        Ok((qs, sgn, meta_b, cpu))
                    };
                    let (a0, b0, c0, y0) = mk_x(0)?;
                    let (a1, b1, c1, y1) = mk_x(6)?;
                    check_dp4a_3p(&mut dev, &mut out_b, emit_dp4a_gemv_iq3_sm70(false, false), emit_dp4a_gemv_iq3_sm70(false, true), Some(iq3xxs_lut_va), &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1)?;
                }
                // 14d. DP4A Q4_G32
                {
                    let mk = |seed: usize| {
                        let mut qs = vec![0u8; n * (kk / 2)];
                        let mut dm = vec![0u32; n * ng];
                        let mut cpu = vec![0.0f32; n];
                        for r in 0..n {
                            let mut acc = 0.0f64;
                            for g in 0..ng {
                                let d = bf16_to_f32(f32_to_bf16(0.015 + ((r * 7 + g * 3 + seed) % 19) as f32 * 0.002));
                                let m = bf16_to_f32(f32_to_bf16(0.08 + ((r * 5 + g * 11 + seed * 3) % 13) as f32 * 0.005));
                                dm[r * ng + g] = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                                for p in 0..16 {
                                    let lo = ((r * 13 + g * 7 + p * 3 + seed) & 15) as u8;
                                    let hi = ((r * 11 + g * 5 + p * 7 + 1 + seed) & 15) as u8;
                                    qs[r * (kk / 2) + g * 16 + p] = lo | (hi << 4);
                                    acc += (d * lo as f32) as f64 * x_rec[g * 32 + p * 2] as f64;
                                    acc += (d * hi as f32) as f64 * x_rec[g * 32 + p * 2 + 1] as f64;
                                }
                                acc -= (m as f64) * (x_sum_g[g] as f64);
                            }
                            cpu[r] = acc as f32;
                        }
                        let dm_b: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
                        (qs, dm_b, cpu)
                    };
                    let (q0, a0, c0) = mk(0);
                    let (q1, a1, c1) = mk(7);
                    check_dp4a_2p(&mut dev, &mut out_b, emit_dp4a_gemv_q4g32_sm70(false), emit_dp4a_gemv_q4g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1)?;
                }
                // 14e. DP4A Q5_G32
                {
                    let mk = |seed: usize| {
                        let mut qs = vec![0u8; n * (kk / 2)];
                        let mut aux = vec![0u64; n * ng];
                        let mut cpu = vec![0.0f32; n];
                        for r in 0..n {
                            let mut acc = 0.0f64;
                            for g in 0..ng {
                                let d = bf16_to_f32(f32_to_bf16(0.012 + ((r * 3 + g * 5 + seed) % 17) as f32 * 0.002));
                                let m = bf16_to_f32(f32_to_bf16(0.15 + ((r * 7 + g * 2 + seed) % 11) as f32 * 0.004));
                                let dm32 = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                                let mut qh = 0u32;
                                for p in 0..16 {
                                    let q0 = ((r * 7 + g * 13 + p * 5 + seed) & 31) as u8;
                                    let q1 = ((r * 11 + g * 3 + p * 9 + 1 + seed) & 31) as u8;
                                    qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                                    if q0 >= 16 { qh |= 1u32 << (p * 2); }
                                    if q1 >= 16 { qh |= 1u32 << (p * 2 + 1); }
                                    acc += (d * q0 as f32) as f64 * x_rec[g * 32 + p * 2] as f64;
                                    acc += (d * q1 as f32) as f64 * x_rec[g * 32 + p * 2 + 1] as f64;
                                }
                                acc -= (m as f64) * (x_sum_g[g] as f64);
                                aux[r * ng + g] = (dm32 as u64) | ((qh as u64) << 32);
                            }
                            cpu[r] = acc as f32;
                        }
                        let ax_b: Vec<u8> = aux.iter().flat_map(|v| v.to_le_bytes()).collect();
                        (qs, ax_b, cpu)
                    };
                    let (q0, a0, c0) = mk(0);
                    let (q1, a1, c1) = mk(5);
                    check_dp4a_2p(&mut dev, &mut out_b, emit_dp4a_gemv_q5g32_sm70(false), emit_dp4a_gemv_q5g32_sm70(true), &q0, &a0, &c0, &q1, &a1, &c1)?;
                }
                // 14f. DP4A Q6_G16
                {
                    let mk = |seed: usize| {
                        let mut qs = vec![0u8; n * (kk / 2)];
                        let mut qh = vec![0u64; n * ng];
                        let mut sc = vec![0u32; n * ng];
                        let mut cpu = vec![0.0f32; n];
                        for r in 0..n {
                            let mut acc = 0.0f64;
                            for g in 0..ng {
                                let s0 = bf16_to_f32(f32_to_bf16((((r + g * 3 + seed) % 15) as f32 - 7.0) * 0.005));
                                let s1 = bf16_to_f32(f32_to_bf16((((r * 5 + g + seed) % 15) as f32 - 7.0) * 0.005));
                                sc[r * ng + g] = (f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16);
                                let mut qh64 = 0u64;
                                for p in 0..16 {
                                    let q0 = ((r * 5 + g * 11 + p * 7 + seed) & 63) as u8;
                                    let q1 = ((r * 9 + g * 13 + p * 3 + 5 + seed) & 63) as u8;
                                    qs[r * (kk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                                    qh64 |= (((q0 >> 4) & 3) as u64) << (p * 4);
                                    qh64 |= (((q1 >> 4) & 3) as u64) << (p * 4 + 2);
                                    let sl = if p < 8 { s0 } else { s1 };
                                    acc += (sl * (q0 as i32 - 32) as f32) as f64 * x_rec[g * 32 + p * 2] as f64;
                                    acc += (sl * (q1 as i32 - 32) as f32) as f64 * x_rec[g * 32 + p * 2 + 1] as f64;
                                }
                                qh[r * ng + g] = qh64;
                            }
                            cpu[r] = acc as f32;
                        }
                        let qh_b: Vec<u8> = qh.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                        (qs, qh_b, sc_b, cpu)
                    };
                    let (a0, b0, c0, y0) = mk(0);
                    let (a1, b1, c1, y1) = mk(9);
                    check_dp4a_3p(&mut dev, &mut out_b, emit_dp4a_gemv_q6g16_sm70(false), emit_dp4a_gemv_q6g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1)?;
                }
                // 14g. DP4A Q3_G16_F16 (Q3_K)
                {
                    let mk = |seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                        let mut raw = vec![0u8; n * nb * 110];
                        for r in 0..n {
                            for b in 0..nb {
                                let off = (r * nb + b) * 110;
                                for j in 0..108 {
                                    raw[off + j] = ((r * 13 + b * 17 + j * 19 + seed * 3) & 0xFF) as u8;
                                }
                                let d = 0.002 + ((r * 3 + b * 5 + seed) % 11) as f32 * 0.0005;
                                raw[off + 108..off + 110].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                            }
                        }
                        let (qs, qh, sc) = pack_q3_k_to_q3g16_f16(&raw, n, kk)?;
                        let mut cpu = vec![0.0f32; n];
                        for r in 0..n {
                            let mut acc = 0.0f64;
                            for g16 in 0..(kk / 16) {
                                let dl = f16_to_f32(sc[r * (kk / 16) + g16]);
                                for sub in 0..2 {
                                    let q16 = u16::from_le_bytes([
                                        qs[r * (kk / 4) + (g16 * 2 + sub) * 2],
                                        qs[r * (kk / 4) + (g16 * 2 + sub) * 2 + 1],
                                    ]);
                                    let hb = qh[r * (kk / 8) + g16 * 2 + sub];
                                    for j in 0..8 {
                                        let q3 = (((q16 >> (2 * j)) & 3) as i32) | ((((hb >> j) & 1) as i32) << 2);
                                        acc += (dl * (q3 - 4) as f32) as f64 * x_rec[g16 * 16 + sub * 8 + j] as f64;
                                    }
                                }
                            }
                            cpu[r] = acc as f32;
                        }
                        let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                        Ok((qs, qh, sc_b, cpu))
                    };
                    let (a0, b0, c0, y0) = mk(0)?;
                    let (a1, b1, c1, y1) = mk(8)?;
                    check_dp4a_3p(&mut dev, &mut out_b, emit_dp4a_gemv_q3g16_sm70(false), emit_dp4a_gemv_q3g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1)?;
                }
                // 14h. DP4A IQ2_G16_F16 (IQ2_S + IQ2_XS unified!)
                {
                    let mk = |ty: GgmlType, seed: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>), String> {
                        let bsz = if ty == GgmlType::Iq2S { 82 } else { 74 };
                        let mut raw = vec![0u8; n * nb * bsz];
                        for r in 0..n {
                            for b in 0..nb {
                                let off = (r * nb + b) * bsz;
                                let d = 0.002 + ((r * 7 + b * 3 + seed) % 9) as f32 * 0.0005;
                                raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                                for j in 2..bsz {
                                    raw[off + j] = ((r * 29 + b * 11 + j * 7 + seed * 13) & 0xFF) as u8;
                                }
                            }
                        }
                        let (qs, sgn, sc) = pack_iq2_to_iq2g16_f16(ty, &raw, n, kk)?;
                        let mags = [8.0f32, 25.0, 43.0, 0.0];
                        let mut cpu = vec![0.0f32; n];
                        for r in 0..n {
                            let mut acc = 0.0f64;
                            for g16 in 0..(kk / 16) {
                                let dl = f16_to_f32(sc[r * (kk / 16) + g16]) * 0.25;
                                for sub in 0..2 {
                                    let q16 = u16::from_le_bytes([
                                        qs[r * (kk / 4) + (g16 * 2 + sub) * 2],
                                        qs[r * (kk / 4) + (g16 * 2 + sub) * 2 + 1],
                                    ]);
                                    let sb = sgn[r * (kk / 8) + g16 * 2 + sub];
                                    for j in 0..8 {
                                        let code = ((q16 >> (2 * j)) & 3) as usize;
                                        let sign = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                                        acc += (dl * mags[code] * sign) as f64 * x_rec[g16 * 16 + sub * 8 + j] as f64;
                                    }
                                }
                            }
                            cpu[r] = acc as f32;
                        }
                        let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                        Ok((qs, sgn, sc_b, cpu))
                    };
                    let (a0, b0, c0, y0) = mk(GgmlType::Iq2S, 0)?;
                    let (a1, b1, c1, y1) = mk(GgmlType::Iq2Xs, 2)?;
                    check_dp4a_3p(&mut dev, &mut out_b, emit_dp4a_gemv_iq2g16_sm70(false), emit_dp4a_gemv_iq2g16_sm70(true), None, &a0, &b0, &c0, &y0, &a1, &b1, &c1, &y1)?;
                }

                // 14g. Live V100 HBM2 Bandwidth Benchmark for DP4A on 16384 x 5120 RANDOM weights!
                println!("\n--- 14b. Live V100 DP4A HBM2 Bandwidth (16384 x 5120, random weights, 30 iters) ---");
                let b_xq = dev.alloc_vram(bk)?;
                let b_xds = dev.alloc_vram((bk / 32) * 8)?;
                let (bxq_va, bxds_va) = (dev.buf(b_xq).gpu_va, dev.buf(b_xds).gpu_va);
                let mut ppq2 = [0u8; 32];
                ppq2[0..8].copy_from_slice(&bx_va.to_le_bytes());
                ppq2[8..16].copy_from_slice(&bxq_va.to_le_bytes());
                ppq2[16..24].copy_from_slice(&bxds_va.to_le_bytes());
                ppq2[24..28].copy_from_slice(&(bk as u32).to_le_bytes());
                let _ = dev.launch_compute(pq, None, kq.regs, kq.barriers, 0, 0, (((bk + 127) / 128) as u32, 1, 1), (128, 1, 1), &ppq2, 3)?;
                let ns_q17 = dev.launch_compute(pq, None, kq.regs, kq.barriers, 0, 0, ((17408u32 + 127) / 128, 1, 1), (128, 1, 1), &{
                    let mut tmp = ppq2;
                    tmp[24..28].copy_from_slice(&5120u32.to_le_bytes());
                    tmp
                }, iters)?;
                println!("  [BW] {:38} | K= 5120 | {:6.1} us", kq.name, (ns_q17 as f64 / iters as f64) / 1e3);

                let bench_dp4a_2p = |dev: &mut VoltaDevice, k: GeneratedKernel, bytes: usize| -> Result<(), String> {
                    let pva = upload_k_sm70(dev, stg, &k)?;
                    let mut p = [0u8; 48];
                    p[0..8].copy_from_slice(&va_a.to_le_bytes());
                    p[8..16].copy_from_slice(&va_b.to_le_bytes());
                    p[16..24].copy_from_slice(&bxq_va.to_le_bytes());
                    p[24..32].copy_from_slice(&bxds_va.to_le_bytes());
                    p[32..40].copy_from_slice(&by_va.to_le_bytes());
                    p[40..44].copy_from_slice(&(bn as u32).to_le_bytes());
                    p[44..48].copy_from_slice(&(bk as u32).to_le_bytes());
                    let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, 3)?;
                    let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, iters)?;
                    let us = (ns as f64 / iters as f64) / 1e3;
                    println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
                    Ok(())
                };
                bench_dp4a_2p(&mut dev, emit_dp4a_gemv_q4g32_sm70(false), bn * (bk / 2 + bk / 32 * 4))?;
                bench_dp4a_2p(&mut dev, emit_dp4a_gemv_q5g32_sm70(false), bn * (bk / 2 + bk / 32 * 8))?;
                bench_dp4a_2p(&mut dev, emit_dp4a_gemv_iq4xs_sm70(false), bn * (bk / 2 + bk / 256 * 8))?;
                {
                    let k = emit_dp4a_gemv_q6g16_sm70(false);
                    let pva = upload_k_sm70(&mut dev, stg, &k)?;
                    let mut p = [0u8; 56];
                    p[0..8].copy_from_slice(&va_a.to_le_bytes());
                    p[8..16].copy_from_slice(&va_b.to_le_bytes());
                    p[16..24].copy_from_slice(&va_c.to_le_bytes());
                    p[24..32].copy_from_slice(&bxq_va.to_le_bytes());
                    p[32..40].copy_from_slice(&bxds_va.to_le_bytes());
                    p[40..48].copy_from_slice(&by_va.to_le_bytes());
                    p[48..52].copy_from_slice(&(bn as u32).to_le_bytes());
                    p[52..56].copy_from_slice(&(bk as u32).to_le_bytes());
                    let bytes = bn * (bk / 2 + bk / 32 * 12);
                    let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, 3)?;
                    let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, iters)?;
                    let us = (ns as f64 / iters as f64) / 1e3;
                    println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
                }
                for &(is_s, bpw_num, lva) in &[(true, 112usize, iq3s_lut_va), (false, 104usize, iq3xxs_lut_va)] {
                    let k = emit_dp4a_gemv_iq3_sm70(is_s, false);
                    let pva = upload_k_sm70(&mut dev, stg, &k)?;
                    let mut p = [0u8; 64];
                    p[0..8].copy_from_slice(&va_a.to_le_bytes());
                    p[8..16].copy_from_slice(&va_b.to_le_bytes());
                    p[16..24].copy_from_slice(&va_c.to_le_bytes());
                    p[24..32].copy_from_slice(&lva.to_le_bytes());
                    p[32..40].copy_from_slice(&bxq_va.to_le_bytes());
                    p[40..48].copy_from_slice(&bxds_va.to_le_bytes());
                    p[48..56].copy_from_slice(&by_va.to_le_bytes());
                    p[56..60].copy_from_slice(&(bn as u32).to_le_bytes());
                    p[60..64].copy_from_slice(&(bk as u32).to_le_bytes());
                    let bytes = bn * (bk / 256) * bpw_num;
                    let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, 3)?;
                    let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, iters)?;
                    let us = (ns as f64 / iters as f64) / 1e3;
                    println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
                }
                for (k, bytes) in [
                    (emit_dp4a_gemv_q3g16_sm70(false), bn * (bk / 4 + bk / 8 + bk / 8)),
                    (emit_dp4a_gemv_iq2g16_sm70(false), bn * (bk / 4 + bk / 8 + bk / 8)),
                ] {
                    let pva = upload_k_sm70(&mut dev, stg, &k)?;
                    let mut p = [0u8; 56];
                    p[0..8].copy_from_slice(&va_a.to_le_bytes());
                    p[8..16].copy_from_slice(&va_b.to_le_bytes());
                    p[16..24].copy_from_slice(&va_c.to_le_bytes());
                    p[24..32].copy_from_slice(&bxq_va.to_le_bytes());
                    p[32..40].copy_from_slice(&bxds_va.to_le_bytes());
                    p[40..48].copy_from_slice(&by_va.to_le_bytes());
                    p[48..52].copy_from_slice(&(bn as u32).to_le_bytes());
                    p[52..56].copy_from_slice(&(bk as u32).to_le_bytes());
                    let _ = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, 3)?;
                    let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, g_big, (128, 1, 1), &p, iters)?;
                    let us = (ns as f64 / iters as f64) / 1e3;
                    println!("  [BW] {:38} | {:6.2} MiB | {:6.1} us | {:6.1} GB/s", k.name, bytes as f64 / 1048576.0, us, bytes as f64 / (us * 1e-6) / 1e9);
                }
                // 15. ALL 12 Volta sm_70 Task 2B Fused Kernels (Add/AR+RMSNorm+Q8, RMSNormGated+Q8, GQA-Fuse)
                println!("\n--- 15. Volta sm_70 Task 2B Fused Kernels (12 Kernels, multi-row H=5120) ---");
                {
                    let (rows, hh) = (3usize, 5120usize);
                    let eps_f = 1e-6f32;
                    let mk_vec = |seed: usize, len: usize| -> Vec<f32> {
                        (0..len).map(|i| (((i * 37 + seed * 13 + 7) % 53) as f32 - 26.0) * 0.03).collect()
                    };
                    let x0 = mk_vec(1, rows * hh);
                    let s0 = mk_vec(2, rows * hh);
                    let s1 = mk_vec(3, rows * hh);
                    let s2 = mk_vec(4, rows * hh);
                    let s3 = mk_vec(5, rows * hh);
                    let w_rm: Vec<f32> = (0..hh).map(|i| 0.8 + ((i * 11) % 19) as f32 * 0.02).collect();

                    let d_x = dev.alloc_vram(rows * hh * 4)?;
                    let d_xout = dev.alloc_vram(rows * hh * 4)?;
                    let d_s0 = dev.alloc_vram(rows * hh * 4)?;
                    let d_s1 = dev.alloc_vram(rows * hh * 4)?;
                    let d_s2 = dev.alloc_vram(rows * hh * 4)?;
                    let d_s3 = dev.alloc_vram(rows * hh * 4)?;
                    let d_w = dev.alloc_vram(hh * 4)?;
                    let d_y = dev.alloc_vram(rows * hh * 4)?;
                    let d_yq = dev.alloc_vram(rows * hh)?;
                    let d_yds = dev.alloc_vram(rows * (hh / 32) * 8)?;
                    let (vx, vxout, vs0, vs1, vs2, vs3, vw, vy, vyq, vyds) = (
                        dev.buf(d_x).gpu_va, dev.buf(d_xout).gpu_va, dev.buf(d_s0).gpu_va, dev.buf(d_s1).gpu_va,
                        dev.buf(d_s2).gpu_va, dev.buf(d_s3).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_y).gpu_va,
                        dev.buf(d_yq).gpu_va, dev.buf(d_yds).gpu_va,
                    );
                    upload_bytes(&mut dev, stg, vs0, &f32_bytes(&s0))?;
                    upload_bytes(&mut dev, stg, vs1, &f32_bytes(&s1))?;
                    upload_bytes(&mut dev, stg, vs2, &f32_bytes(&s2))?;
                    upload_bytes(&mut dev, stg, vs3, &f32_bytes(&s3))?;
                    upload_bytes(&mut dev, stg, vw, &f32_bytes(&w_rm))?;

                    for mode in 0..=4u8 {
                        for emit_q8 in [false, true] {
                            upload_bytes(&mut dev, stg, vx, &f32_bytes(&x0))?;
                            let k = emit_turbo_fused_add_rmsnorm_sm70(mode, emit_q8);
                            let pva = upload_k_sm70(&mut dev, stg, &k)?;
                            let mut p = [0u8; 88];
                            let plen = match mode {
                                0 => {
                                    p[0..8].copy_from_slice(&vx.to_le_bytes());
                                    p[8..16].copy_from_slice(&vw.to_le_bytes());
                                    p[16..24].copy_from_slice(&vxout.to_le_bytes());
                                    p[24..32].copy_from_slice(&vy.to_le_bytes());
                                    if emit_q8 {
                                        p[32..40].copy_from_slice(&vyq.to_le_bytes());
                                        p[40..48].copy_from_slice(&vyds.to_le_bytes());
                                        p[48..52].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[52..56].copy_from_slice(&eps_f.to_le_bytes());
                                        56
                                    } else {
                                        p[32..36].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[36..40].copy_from_slice(&eps_f.to_le_bytes());
                                        40
                                    }
                                }
                                1 => {
                                    p[0..8].copy_from_slice(&vx.to_le_bytes());
                                    p[8..16].copy_from_slice(&vs0.to_le_bytes());
                                    p[16..24].copy_from_slice(&vw.to_le_bytes());
                                    p[24..32].copy_from_slice(&vy.to_le_bytes());
                                    if emit_q8 {
                                        p[32..40].copy_from_slice(&vyq.to_le_bytes());
                                        p[40..48].copy_from_slice(&vyds.to_le_bytes());
                                        p[48..52].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[52..56].copy_from_slice(&eps_f.to_le_bytes());
                                        56
                                    } else {
                                        p[32..36].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[36..40].copy_from_slice(&eps_f.to_le_bytes());
                                        40
                                    }
                                }
                                2 => {
                                    p[0..8].copy_from_slice(&vx.to_le_bytes());
                                    p[8..16].copy_from_slice(&vs0.to_le_bytes());
                                    p[16..24].copy_from_slice(&vs1.to_le_bytes());
                                    p[24..32].copy_from_slice(&vw.to_le_bytes());
                                    p[32..40].copy_from_slice(&vy.to_le_bytes());
                                    if emit_q8 {
                                        p[40..48].copy_from_slice(&vyq.to_le_bytes());
                                        p[48..56].copy_from_slice(&vyds.to_le_bytes());
                                        p[56..60].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[60..64].copy_from_slice(&eps_f.to_le_bytes());
                                        64
                                    } else {
                                        p[40..44].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[44..48].copy_from_slice(&eps_f.to_le_bytes());
                                        48
                                    }
                                }
                                3 => {
                                    p[0..8].copy_from_slice(&vx.to_le_bytes());
                                    p[8..16].copy_from_slice(&vs0.to_le_bytes());
                                    p[16..24].copy_from_slice(&vs1.to_le_bytes());
                                    p[24..32].copy_from_slice(&vs2.to_le_bytes());
                                    p[32..40].copy_from_slice(&vw.to_le_bytes());
                                    p[40..48].copy_from_slice(&vy.to_le_bytes());
                                    if emit_q8 {
                                        p[48..56].copy_from_slice(&vyq.to_le_bytes());
                                        p[56..64].copy_from_slice(&vyds.to_le_bytes());
                                        p[64..68].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[68..72].copy_from_slice(&eps_f.to_le_bytes());
                                        72
                                    } else {
                                        p[48..52].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[52..56].copy_from_slice(&eps_f.to_le_bytes());
                                        56
                                    }
                                }
                                _ => {
                                    p[0..8].copy_from_slice(&vx.to_le_bytes());
                                    p[8..16].copy_from_slice(&vs0.to_le_bytes());
                                    p[16..24].copy_from_slice(&vs1.to_le_bytes());
                                    p[24..32].copy_from_slice(&vs2.to_le_bytes());
                                    p[32..40].copy_from_slice(&vs3.to_le_bytes());
                                    p[40..48].copy_from_slice(&vw.to_le_bytes());
                                    p[48..56].copy_from_slice(&vy.to_le_bytes());
                                    if emit_q8 {
                                        p[56..64].copy_from_slice(&vyq.to_le_bytes());
                                        p[64..72].copy_from_slice(&vyds.to_le_bytes());
                                        p[72..76].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[76..80].copy_from_slice(&eps_f.to_le_bytes());
                                        80
                                    } else {
                                        p[56..60].copy_from_slice(&(hh as u32).to_le_bytes());
                                        p[60..64].copy_from_slice(&eps_f.to_le_bytes());
                                        64
                                    }
                                }
                            };
                            let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, (rows as u32, 1, 1), (k.block_x as u16, 1, 1), &p[..plen], 1)?;
                            let mut got_x_b = vec![0u8; rows * hh * 4];
                            let mut got_y_b = vec![0u8; rows * hh * 4];
                            download_bytes(&mut dev, stg, if mode == 0 { vxout } else { vx }, &mut got_x_b)?;
                            download_bytes(&mut dev, stg, vy, &mut got_y_b)?;
                            let got_x = bytes_to_f32(&got_x_b);
                            let got_y = bytes_to_f32(&got_y_b);

                            let mut cpu_x = vec![0.0f32; rows * hh];
                            let mut cpu_y = vec![0.0f32; rows * hh];
                            for r in 0..rows {
                                let mut ss = 0.0f64;
                                for i in 0..hh {
                                    let idx = r * hh + i;
                                    let xv = match mode {
                                        0 => x0[idx],
                                        1 => x0[idx] + s0[idx],
                                        2 => x0[idx] + (s0[idx] + s1[idx]),
                                        3 => x0[idx] + ((s0[idx] + s1[idx]) + s2[idx]),
                                        _ => x0[idx] + ((s0[idx] + s1[idx]) + (s2[idx] + s3[idx])),
                                    };
                                    cpu_x[idx] = xv;
                                    ss += (xv as f64) * (xv as f64);
                                }
                                let rstd = 1.0f32 / ((ss / hh as f64) as f32 + eps_f).sqrt();
                                for i in 0..hh {
                                    cpu_y[r * hh + i] = cpu_x[r * hh + i] * rstd * w_rm[i];
                                }
                            }
                            let err_x = max_abs_diff(&got_x, &cpu_x);
                            let err_y = max_abs_diff(&got_y, &cpu_y);
                            if err_x > 1e-6 || err_y > 1e-5 {
                                return Err(format!("{} FAILED: err_x={err_x:.3e} err_y={err_y:.3e}", k.name));
                            }
                            if emit_q8 {
                                let mut got_q = vec![0u8; rows * hh];
                                let mut got_ds_b = vec![0u8; rows * (hh / 32) * 8];
                                download_bytes(&mut dev, stg, vyq, &mut got_q)?;
                                download_bytes(&mut dev, stg, vyds, &mut got_ds_b)?;
                                let got_ds = bytes_to_f32(&got_ds_b);
                                let mut mq = 0i32;
                                let mut mds = 0.0f32;
                                for g in 0..(rows * (hh / 32)) {
                                    let sl = &got_y[g * 32..(g + 1) * 32];
                                    let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                                    let sum: f32 = sl.iter().sum();
                                    let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                                    mds = mds.max((got_ds[g * 2] - amax / 127.0).abs());
                                    mds = mds.max((got_ds[g * 2 + 1] - (-0.25 * sum)).abs());
                                    for j in 0..32 {
                                        let qc = (sl[j] * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8;
                                        mq = mq.max((got_q[g * 32 + j] as i8 as i32 - qc as i32).abs());
                                    }
                                }
                                if mq > 1 || mds > 1e-5 {
                                    let sample_g: Vec<i8> = got_q[..8].iter().map(|&b| b as i8).collect();
                                    return Err(format!("{} Q8 FAILED: mq={mq} mds={mds:.3e} got_q[0..8]={sample_g:?} y[0..4]={:?} ds[0..2]={:?}", k.name, &got_y[..4], &got_ds[..2]));
                                }
                            }
                            // Time single-row decode latency (30 iters)
                            let ns1 = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, (1, 1, 1), (k.block_x as u16, 1, 1), &p[..plen], 30)?;
                            let _ = ns;
                            println!("  [PASS] {:38} | {rows}x{hh} | err_x={err_x:.1e} err_y={err_y:.1e} | 1-row {:.1} us", k.name, ns1 as f64 / 30e3);
                        }
                    }

                    // 15b. rmsnorm_gated_d128_q8_sm70 (Hv=12, d=128)
                    {
                        let hv = 12usize;
                        let x_g = mk_vec(11, hv * 128);
                        let z_g = mk_vec(12, hv * 128);
                        let w_g: Vec<f32> = (0..128).map(|i| 0.7 + (i % 13) as f32 * 0.03).collect();
                        let (din, dw, dz, dout, doq, dods) = (
                            dev.alloc_vram(hv * 128 * 4)?, dev.alloc_vram(128 * 4)?, dev.alloc_vram(hv * 128 * 4)?,
                            dev.alloc_vram(hv * 128 * 4)?, dev.alloc_vram(hv * 128)?, dev.alloc_vram(hv * 4 * 8)?,
                        );
                        let (vin, vw2, vz, vout, voq, vods) = (
                            dev.buf(din).gpu_va, dev.buf(dw).gpu_va, dev.buf(dz).gpu_va,
                            dev.buf(dout).gpu_va, dev.buf(doq).gpu_va, dev.buf(dods).gpu_va,
                        );
                        upload_bytes(&mut dev, stg, vin, &f32_bytes(&x_g))?;
                        upload_bytes(&mut dev, stg, vw2, &f32_bytes(&w_g))?;
                        upload_bytes(&mut dev, stg, vz, &f32_bytes(&z_g))?;
                        let k = emit_rmsnorm_gated_d128_q8_sm70();
                        let pva = upload_k_sm70(&mut dev, stg, &k)?;
                        let mut p = [0u8; 52];
                        p[0..8].copy_from_slice(&vin.to_le_bytes());
                        p[8..16].copy_from_slice(&vw2.to_le_bytes());
                        p[16..24].copy_from_slice(&vz.to_le_bytes());
                        p[24..32].copy_from_slice(&vout.to_le_bytes());
                        p[32..40].copy_from_slice(&voq.to_le_bytes());
                        p[40..48].copy_from_slice(&vods.to_le_bytes());
                        p[48..52].copy_from_slice(&eps_f.to_le_bytes());
                        let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, (hv as u32, 1, 1), (128, 1, 1), &p, 1)?;
                        let mut out_b2 = vec![0u8; hv * 128 * 4];
                        let mut oq_b = vec![0u8; hv * 128];
                        let mut ods_b = vec![0u8; hv * 4 * 8];
                        download_bytes(&mut dev, stg, vout, &mut out_b2)?;
                        download_bytes(&mut dev, stg, voq, &mut oq_b)?;
                        download_bytes(&mut dev, stg, vods, &mut ods_b)?;
                        let got = bytes_to_f32(&out_b2);
                        let got_ds = bytes_to_f32(&ods_b);
                        let mut cpu = vec![0.0f32; hv * 128];
                        for h in 0..hv {
                            let ss: f32 = x_g[h * 128..(h + 1) * 128].iter().map(|v| v * v).sum();
                            let rstd = 1.0f32 / (ss / 128.0 + eps_f).sqrt();
                            for d in 0..128 {
                                cpu[h * 128 + d] = x_g[h * 128 + d] * rstd * w_g[d] * silu_f32(z_g[h * 128 + d]);
                            }
                        }
                        let err = max_abs_diff(&got, &cpu);
                        let mut mq = 0i32;
                        for g in 0..(hv * 4) {
                            let sl = &got[g * 32..(g + 1) * 32];
                            let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                            let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                            if (got_ds[g * 2] - amax / 127.0).abs() > 1e-6 {
                                return Err(format!("{} ds mismatch", k.name));
                            }
                            for j in 0..32 {
                                let qc = (sl[j] * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8;
                                mq = mq.max((oq_b[g * 32 + j] as i8 as i32 - qc as i32).abs());
                            }
                        }
                        if err > 1e-5 || mq > 1 {
                            return Err(format!("{} FAILED: err={err:.3e} mq={mq}", k.name));
                        }
                        println!("  [PASS] {:38} | Hv={hv} d=128 | err={err:.2e} mq={mq} | {:.1} us", k.name, ns as f64 / 1e3);
                    }

                    // 15c. fused_gqa_norm_rope_kv_sm70 (nh=6, nkv=2, d=256, rot=64)
                    {
                        let (nh, nkv) = (6usize, 2usize);
                        let q_raw = mk_vec(21, nh * 512);
                        let k_tmp = mk_vec(22, nkv * 256);
                        let v_tmp = mk_vec(23, nkv * 256);
                        let qw: Vec<f32> = (0..256).map(|i| 0.9 + (i % 11) as f32 * 0.02).collect();
                        let kw: Vec<f32> = (0..256).map(|i| 0.8 + (i % 13) as f32 * 0.02).collect();
                        let (cos_t, sin_t) = build_partial_rope_tables(16, 64, 10_000_000.0);
                        let pos_t = 7usize;
                        let cos_s = &cos_t[pos_t * 32..(pos_t + 1) * 32];
                        let sin_s = &sin_t[pos_t * 32..(pos_t + 1) * 32];

                        let (dqr, dkt, dvt, dqw, dkw, dcos, dsin, dqo, dkd, dvd) = (
                            dev.alloc_vram(q_raw.len() * 4)?, dev.alloc_vram(k_tmp.len() * 4)?, dev.alloc_vram(v_tmp.len() * 4)?,
                            dev.alloc_vram(256 * 4)?, dev.alloc_vram(256 * 4)?, dev.alloc_vram(32 * 4)?, dev.alloc_vram(32 * 4)?,
                            dev.alloc_vram(nh * 256 * 4)?, dev.alloc_vram(nkv * 256 * 4)?, dev.alloc_vram(nkv * 256 * 4)?,
                        );
                        let (vqr, vkt, vvt, vqw, vkw, vcos, vsin, vqo, vkd, vvd) = (
                            dev.buf(dqr).gpu_va, dev.buf(dkt).gpu_va, dev.buf(dvt).gpu_va, dev.buf(dqw).gpu_va, dev.buf(dkw).gpu_va,
                            dev.buf(dcos).gpu_va, dev.buf(dsin).gpu_va, dev.buf(dqo).gpu_va, dev.buf(dkd).gpu_va, dev.buf(dvd).gpu_va,
                        );
                        upload_bytes(&mut dev, stg, vqr, &f32_bytes(&q_raw))?;
                        upload_bytes(&mut dev, stg, vkt, &f32_bytes(&k_tmp))?;
                        upload_bytes(&mut dev, stg, vvt, &f32_bytes(&v_tmp))?;
                        upload_bytes(&mut dev, stg, vqw, &f32_bytes(&qw))?;
                        upload_bytes(&mut dev, stg, vkw, &f32_bytes(&kw))?;
                        upload_bytes(&mut dev, stg, vcos, &f32_bytes(cos_s))?;
                        upload_bytes(&mut dev, stg, vsin, &f32_bytes(sin_s))?;

                        let k = emit_fused_gqa_norm_rope_kv_sm70();
                        let pva = upload_k_sm70(&mut dev, stg, &k)?;
                        let mut p = [0u8; 88];
                        p[0..8].copy_from_slice(&vqr.to_le_bytes());
                        p[8..16].copy_from_slice(&vkt.to_le_bytes());
                        p[16..24].copy_from_slice(&vvt.to_le_bytes());
                        p[24..32].copy_from_slice(&vqw.to_le_bytes());
                        p[32..40].copy_from_slice(&vkw.to_le_bytes());
                        p[40..48].copy_from_slice(&vcos.to_le_bytes());
                        p[48..56].copy_from_slice(&vsin.to_le_bytes());
                        p[56..64].copy_from_slice(&vqo.to_le_bytes());
                        p[64..72].copy_from_slice(&vkd.to_le_bytes());
                        p[72..80].copy_from_slice(&vvd.to_le_bytes());
                        p[80..84].copy_from_slice(&(nh as u32).to_le_bytes());
                        p[84..88].copy_from_slice(&eps_f.to_le_bytes());
                        let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, ((nh + nkv) as u32, 1, 1), (256, 1, 1), &p, 1)?;

                        let (mut qo_b, mut kd_b, mut vd_b) = (vec![0u8; nh * 256 * 4], vec![0u8; nkv * 256 * 4], vec![0u8; nkv * 256 * 4]);
                        download_bytes(&mut dev, stg, vqo, &mut qo_b)?;
                        download_bytes(&mut dev, stg, vkd, &mut kd_b)?;
                        download_bytes(&mut dev, stg, vvd, &mut vd_b)?;

                        let norm_rope_cpu = |src: &[f32], stride: usize, w: &[f32], heads: usize| -> Vec<f32> {
                            let mut out = vec![0.0f32; heads * 256];
                            for h in 0..heads {
                                let sl = &src[h * stride..h * stride + 256];
                                let ss: f32 = sl.iter().map(|v| v * v).sum();
                                let rstd = 1.0f32 / (ss / 256.0 + eps_f).sqrt();
                                let mut tmp = [0.0f32; 256];
                                for d in 0..256 { tmp[d] = sl[d] * rstd * w[d]; }
                                for j in 0..32 {
                                    out[h * 256 + j] = tmp[j] * cos_s[j] - tmp[j + 32] * sin_s[j];
                                    out[h * 256 + j + 32] = tmp[j + 32] * cos_s[j] + tmp[j] * sin_s[j];
                                }
                                for d in 64..256 { out[h * 256 + d] = tmp[d]; }
                            }
                            out
                        };
                        let eq = max_abs_diff(&bytes_to_f32(&qo_b), &norm_rope_cpu(&q_raw, 512, &qw, nh));
                        let ek = max_abs_diff(&bytes_to_f32(&kd_b), &norm_rope_cpu(&k_tmp, 256, &kw, nkv));
                        let ev = max_abs_diff(&bytes_to_f32(&vd_b), &v_tmp);
                        if eq > 1e-6 || ek > 1e-6 || ev > 0.0 {
                            return Err(format!("{} FAILED: eq={eq:.2e} ek={ek:.2e} ev={ev:.2e}", k.name));
                        }
                        println!("  [PASS] {:38} | {nh}Q+{nkv}KV d=256 | eq={eq:.1e} ek={ek:.1e} ev={ev:.1e} | {:.1} us", k.name, ns as f64 / 1e3);
                    }
                }
            }
        }
    }

    // 16. ALL 17 Volta sm_70 Task 2C Prefill Kernels (12 Dequant->FP16 + HMMA + 5 Multi-Token Kernels)
    println!("\n--- 16. Volta sm_70 Task 2C Batched Tensor-Core Prefill Kernels (21 Kernels) ---");
    {
        let (dn, dn_pad, dk) = (96usize, 128usize, 512usize);
        let dnb = dk / 256;
        let dng = dk / 32;
        let d_dst = dev.alloc_vram(dn_pad * dk * 2)?;
        let v_dst = dev.buf(d_dst).gpu_va;
        let g_dq = ((dn_pad / 4) as u32, ((dk + 255) / 256) as u16, 1u16);

        let iq3_lut_b = build_iq3_u8x4_lut_bytes();
        let d_iq3_lut = dev.alloc_vram(iq3_lut_b.len())?;
        let v_iq3s_lut = dev.buf(d_iq3_lut).gpu_va;
        let v_iq3xxs_lut = v_iq3s_lut + 2048;
        upload_bytes(&mut dev, stg, v_iq3s_lut, &iq3_lut_b)?;

        let check_f16_mat = |dev: &mut VoltaDevice, name: &str, ns: u64, cpu_f32: &[f32]| -> Result<(), String> {
            let mut raw = vec![0u8; dn_pad * dk * 2];
            download_bytes(dev, stg, v_dst, &mut raw)?;
            let mut max_err = 0.0f32;
            let mut max_pad = 0.0f32;
            for r in 0..dn_pad {
                for c in 0..dk {
                    let off = (r * dk + c) * 2;
                    let got = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    if r < dn {
                        let exp = f16_to_f32(f32_to_f16(cpu_f32[r * dk + c]));
                        max_err = max_err.max((got - exp).abs());
                    } else {
                        max_pad = max_pad.max(got.abs());
                    }
                }
            }
            if max_err > 1e-4 || max_pad > 0.0 {
                return Err(format!("{name} FAILED: max_err={max_err:.3e} max_pad={max_pad:.3e}"));
            }
            println!("  [PASS] {:38} | {dn}->{dn_pad}x{dk} | err={max_err:.1e} pad={max_pad:.1e} | {:.1} us", name, ns as f64 / 1e3);
            Ok(())
        };

        // 16.1 Q4_G32
        {
            let mut qs = vec![0u8; dn * (dk / 2)];
            let mut dm = vec![0u32; dn * dng];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g in 0..dng {
                    let d = bf16_to_f32(f32_to_bf16(0.015 + ((r * 7 + g * 3) % 19) as f32 * 0.002));
                    let m = bf16_to_f32(f32_to_bf16(0.08 + ((r * 5 + g * 11) % 13) as f32 * 0.005));
                    dm[r * dng + g] = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                    for p in 0..16 {
                        let lo = ((r * 13 + g * 7 + p * 3) & 15) as u8;
                        let hi = ((r * 11 + g * 5 + p * 7 + 1) & 15) as u8;
                        qs[r * (dk / 2) + g * 16 + p] = lo | (hi << 4);
                        cpu[r * dk + g * 32 + p * 2] = d * lo as f32 - m;
                        cpu[r * dk + g * 32 + p * 2 + 1] = d * hi as f32 - m;
                    }
                }
            }
            let k = emit_dequant_q4g32_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, dd) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(dm.len() * 4)?);
            let (vq, vd) = (dev.buf(dq).gpu_va, dev.buf(dd).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            let dmb: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_bytes(&mut dev, stg, vd, &dmb)?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vd.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, k.barriers, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;

            // End-to-end HMMA.884 GEMM sanity check on the dequantized FP16 matrix!
            let dm_m = 128usize;
            let a_f32: Vec<f32> = (0..dm_m * dk).map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.015).collect();
            let (da32, da16, dc32) = (dev.alloc_vram(dm_m * dk * 4)?, dev.alloc_vram(dm_m * dk * 2)?, dev.alloc_vram(dm_m * dn_pad * 4)?);
            let (va32, va16, vc32) = (dev.buf(da32).gpu_va, dev.buf(da16).gpu_va, dev.buf(dc32).gpu_va);
            upload_bytes(&mut dev, stg, va32, &f32_bytes(&a_f32))?;
            let kf16 = emit_f32_to_f16_sm70();
            let pf16 = upload_k_sm70(&mut dev, stg, &kf16)?;
            let mut pf = [0u8; 20];
            pf[0..8].copy_from_slice(&va32.to_le_bytes());
            pf[8..16].copy_from_slice(&va16.to_le_bytes());
            pf[16..20].copy_from_slice(&((dm_m * dk) as u32).to_le_bytes());
            dev.launch_compute(pf16, None, kf16.regs, 0, 0, 0, ((((dm_m * dk) / 2 + 255) / 256) as u32, 1, 1), (256, 1, 1), &pf, 1)?;
            let kg = emit_gemm_128x128x32_sm70(SassGemmMode::Nt);
            let pg = upload_k_sm70(&mut dev, stg, &kg)?;
            let mut pgemm = [0u8; 44];
            pgemm[0..8].copy_from_slice(&va16.to_le_bytes());
            pgemm[8..16].copy_from_slice(&v_dst.to_le_bytes());
            pgemm[16..24].copy_from_slice(&vc32.to_le_bytes());
            pgemm[24..28].copy_from_slice(&(dm_m as u32).to_le_bytes());
            pgemm[28..32].copy_from_slice(&(dn_pad as u32).to_le_bytes());
            pgemm[32..36].copy_from_slice(&(dk as u32).to_le_bytes());
            pgemm[36..40].copy_from_slice(&1.0f32.to_le_bytes());
            pgemm[40..44].copy_from_slice(&0.0f32.to_le_bytes());
            let g_hmma = choose_l2_swizzle_grid((dn_pad / 128) as u32, (dm_m / 128) as u16, true);
            let ns_g = dev.launch_compute(pg, None, kg.regs, kg.barriers, kg.smem_bytes, 0, g_hmma, (256, 1, 1), &pgemm, 1)?;
            let mut c_b = vec![0u8; dm_m * dn_pad * 4];
            download_bytes(&mut dev, stg, vc32, &mut c_b)?;
            let c_got = bytes_to_f32(&c_b);
            let mut g_err = 0.0f32;
            for r in 0..dm_m {
                for c in 0..dn_pad {
                    let exp = if c < dn {
                        (0..dk).map(|j| f16_to_f32(f32_to_f16(a_f32[r * dk + j])) * f16_to_f32(f32_to_f16(cpu[c * dk + j]))).sum::<f32>()
                    } else { 0.0 };
                    g_err = g_err.max((c_got[r * dn_pad + c] - exp).abs());
                }
            }
            if g_err > 5e-4 {
                return Err(format!("dequant_q4g32 + HMMA.884 FAILED: max_abs={g_err:.3e}"));
            }
            println!("  [PASS] {:38} | {dm_m}x{dn_pad}x{dk} | max_abs={g_err:.2e} | {:.1} us", "q4g32_dequant + hmma_128x128x32_nt", ns_g as f64 / 1e3);
        }

        // 16.2 Q5_G32
        {
            let mut qs = vec![0u8; dn * (dk / 2)];
            let mut aux = vec![0u64; dn * dng];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g in 0..dng {
                    let d = bf16_to_f32(f32_to_bf16(0.012 + ((r * 3 + g * 5) % 17) as f32 * 0.002));
                    let m = bf16_to_f32(f32_to_bf16(0.15 + ((r * 7 + g * 2) % 11) as f32 * 0.004));
                    let dm32 = (f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16);
                    let mut qh = 0u32;
                    for p in 0..16 {
                        let q0 = ((r * 7 + g * 13 + p * 5) & 31) as u8;
                        let q1 = ((r * 11 + g * 3 + p * 9 + 1) & 31) as u8;
                        qs[r * (dk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                        if q0 >= 16 { qh |= 1u32 << (p * 2); }
                        if q1 >= 16 { qh |= 1u32 << (p * 2 + 1); }
                        cpu[r * dk + g * 32 + p * 2] = d * q0 as f32 - m;
                        cpu[r * dk + g * 32 + p * 2 + 1] = d * q1 as f32 - m;
                    }
                    aux[r * dng + g] = (dm32 as u64) | ((qh as u64) << 32);
                }
            }
            let k = emit_dequant_q5g32_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let axb: Vec<u8> = aux.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (dq, da) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(axb.len())?);
            let (vq, va) = (dev.buf(dq).gpu_va, dev.buf(da).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            upload_bytes(&mut dev, stg, va, &axb)?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&va.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.3 Q6_G16
        {
            let mut qs = vec![0u8; dn * (dk / 2)];
            let mut qh = vec![0u64; dn * dng];
            let mut sc = vec![0u32; dn * dng];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g in 0..dng {
                    let s0 = bf16_to_f32(f32_to_bf16((((r + g * 3) % 15) as f32 - 7.0) * 0.005));
                    let s1 = bf16_to_f32(f32_to_bf16((((r * 5 + g) % 15) as f32 - 7.0) * 0.005));
                    sc[r * dng + g] = (f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16);
                    let mut qh64 = 0u64;
                    for p in 0..16 {
                        let q0 = ((r * 5 + g * 11 + p * 7) & 63) as u8;
                        let q1 = ((r * 9 + g * 13 + p * 3 + 5) & 63) as u8;
                        qs[r * (dk / 2) + g * 16 + p] = (q0 & 15) | ((q1 & 15) << 4);
                        qh64 |= (((q0 >> 4) & 3) as u64) << (p * 4);
                        qh64 |= (((q1 >> 4) & 3) as u64) << (p * 4 + 2);
                        let sl = if p < 8 { s0 } else { s1 };
                        cpu[r * dk + g * 32 + p * 2] = sl * (q0 as i32 - 32) as f32;
                        cpu[r * dk + g * 32 + p * 2 + 1] = sl * (q1 as i32 - 32) as f32;
                    }
                    qh[r * dng + g] = qh64;
                }
            }
            let k = emit_dequant_q6g16_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let qhb: Vec<u8> = qh.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scb: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (dq, dh, ds) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(qhb.len())?, dev.alloc_vram(scb.len())?);
            let (vq, vh, vs) = (dev.buf(dq).gpu_va, dev.buf(dh).gpu_va, dev.buf(ds).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            upload_bytes(&mut dev, stg, vh, &qhb)?;
            upload_bytes(&mut dev, stg, vs, &scb)?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vh.to_le_bytes());
            p[16..24].copy_from_slice(&vs.to_le_bytes());
            p[24..32].copy_from_slice(&v_dst.to_le_bytes());
            p[32..36].copy_from_slice(&(dn as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.4 IQ4_XS
        {
            let mut raw = vec![0u8; dn * dnb * 136];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for b in 0..dnb {
                    let off = (r * dnb + b) * 136;
                    let d = 0.004 + ((r * 5 + b * 7) % 11) as f32 * 0.0007;
                    raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                    for j in 2..136 { raw[off + j] = ((r * 17 + b * 31 + j * 13) & 0xFF) as u8; }
                }
                dequant_iq4_xs_row(&raw[r * dnb * 136..(r + 1) * dnb * 136], &mut cpu[r * dk..(r + 1) * dk]);
            }
            let (qs, hdr) = pack_iq4_xs_to_native_soa(&raw, dn, dk)?;
            let hdr_b: Vec<u8> = hdr.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k = emit_dequant_iq4xs_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, dh) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(hdr_b.len())?);
            let (vq, vh) = (dev.buf(dq).gpu_va, dev.buf(dh).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            upload_bytes(&mut dev, stg, vh, &hdr_b)?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vh.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.5 IQ4_G32
        {
            let mut qs = vec![0u8; dn * (dk / 2)];
            let mut sc = vec![0.0f32; dn * dng];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g in 0..dng {
                    let dl = 0.002 + ((r * 3 + g * 5) % 13) as f32 * 0.0004;
                    sc[r * dng + g] = dl;
                    for p in 0..16 {
                        let lo = ((r * 11 + g * 7 + p * 5) & 15) as usize;
                        let hi = ((r * 13 + g * 3 + p * 9 + 1) & 15) as usize;
                        qs[r * (dk / 2) + g * 16 + p] = (lo as u8) | ((hi as u8) << 4);
                        cpu[r * dk + g * 32 + p * 2] = dl * KVALUES_IQ4NL[lo] as f32;
                        cpu[r * dk + g * 32 + p * 2 + 1] = dl * KVALUES_IQ4NL[hi] as f32;
                    }
                }
            }
            let k = emit_dequant_iq4g32_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, ds) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(sc.len() * 4)?);
            let (vq, vs) = (dev.buf(dq).gpu_va, dev.buf(ds).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            upload_bytes(&mut dev, stg, vs, &f32_bytes(&sc))?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vs.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.6 IQ3_S & 16.7 IQ3_XXS
        for &(is_s, bsz, lva) in &[(true, 110usize, v_iq3s_lut), (false, 98usize, v_iq3xxs_lut)] {
            let mut raw = vec![0u8; dn * dnb * bsz];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for b in 0..dnb {
                    let off = (r * dnb + b) * bsz;
                    let d = 0.004 + ((r * 7 + b * 11) % 9) as f32 * 0.0005;
                    raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                    for j in 2..bsz { raw[off + j] = ((r * 23 + b * 13 + j * 17) & 0xFF) as u8; }
                }
                if is_s {
                    dequant_iq3_s_row(&raw[r * dnb * bsz..(r + 1) * dnb * bsz], &mut cpu[r * dk..(r + 1) * dk]);
                } else {
                    dequant_iq3_xxs_row(&raw[r * dnb * bsz..(r + 1) * dnb * bsz], &mut cpu[r * dk..(r + 1) * dk]);
                }
            }
            let (qs, sgn, meta_b) = if is_s {
                pack_iq3_s_to_native_soa(&raw, dn, dk)?
            } else {
                let (q, s, m) = pack_iq3_xxs_to_native_soa(&raw, dn, dk)?;
                (q, s, m.iter().flat_map(|v| v.to_le_bytes()).collect())
            };
            let k = emit_dequant_iq3_f16_sm70(is_s);
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, ds, dm) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(sgn.len())?, dev.alloc_vram(meta_b.len())?);
            let (vq, vs, vm) = (dev.buf(dq).gpu_va, dev.buf(ds).gpu_va, dev.buf(dm).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?;
            upload_bytes(&mut dev, stg, vs, &sgn)?;
            upload_bytes(&mut dev, stg, vm, &meta_b)?;
            let mut p = [0u8; 48];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vs.to_le_bytes());
            p[16..24].copy_from_slice(&vm.to_le_bytes());
            p[24..32].copy_from_slice(&lva.to_le_bytes());
            p[32..40].copy_from_slice(&v_dst.to_le_bytes());
            p[40..44].copy_from_slice(&(dn as u32).to_le_bytes());
            p[44..48].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.8 Q3_G16_F16
        {
            let mut raw = vec![0u8; dn * dnb * 110];
            for r in 0..dn {
                for b in 0..dnb {
                    let off = (r * dnb + b) * 110;
                    for j in 0..108 { raw[off + j] = ((r * 13 + b * 17 + j * 19) & 0xFF) as u8; }
                    let d = 0.002 + ((r * 3 + b * 5) % 11) as f32 * 0.0005;
                    raw[off + 108..off + 110].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                }
            }
            let (qs, qh, sc) = pack_q3_k_to_q3g16_f16(&raw, dn, dk)?;
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g16 in 0..(dk / 16) {
                    let dl = f16_to_f32(sc[r * (dk / 16) + g16]);
                    for sub in 0..2 {
                        let q16 = u16::from_le_bytes([qs[r * (dk / 4) + (g16 * 2 + sub) * 2], qs[r * (dk / 4) + (g16 * 2 + sub) * 2 + 1]]);
                        let hb = qh[r * (dk / 8) + g16 * 2 + sub];
                        for j in 0..8 {
                            let q3 = (((q16 >> (2 * j)) & 3) as i32) | ((((hb >> j) & 1) as i32) << 2);
                            cpu[r * dk + g16 * 16 + sub * 8 + j] = dl * (q3 - 4) as f32;
                        }
                    }
                }
            }
            let scb: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k = emit_dequant_q3g16_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, dh, ds) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(qh.len())?, dev.alloc_vram(scb.len())?);
            let (vq, vh, vs) = (dev.buf(dq).gpu_va, dev.buf(dh).gpu_va, dev.buf(ds).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?; upload_bytes(&mut dev, stg, vh, &qh)?; upload_bytes(&mut dev, stg, vs, &scb)?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vh.to_le_bytes());
            p[16..24].copy_from_slice(&vs.to_le_bytes());
            p[24..32].copy_from_slice(&v_dst.to_le_bytes());
            p[32..36].copy_from_slice(&(dn as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.9 IQ2_G16_F16
        {
            let mut raw = vec![0u8; dn * dnb * 82];
            for r in 0..dn {
                for b in 0..dnb {
                    let off = (r * dnb + b) * 82;
                    let d = 0.002 + ((r * 7 + b * 3) % 9) as f32 * 0.0005;
                    raw[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                    for j in 2..82 { raw[off + j] = ((r * 29 + b * 11 + j * 7) & 0xFF) as u8; }
                }
            }
            let (qs, sgn, sc) = pack_iq2_to_iq2g16_f16(GgmlType::Iq2S, &raw, dn, dk)?;
            let mags = [8.0f32, 25.0, 43.0, 0.0];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g16 in 0..(dk / 16) {
                    let dl = f16_to_f32(sc[r * (dk / 16) + g16]) * 0.25;
                    for sub in 0..2 {
                        let q16 = u16::from_le_bytes([qs[r * (dk / 4) + (g16 * 2 + sub) * 2], qs[r * (dk / 4) + (g16 * 2 + sub) * 2 + 1]]);
                        let sb = sgn[r * (dk / 8) + g16 * 2 + sub];
                        for j in 0..8 {
                            let code = ((q16 >> (2 * j)) & 3) as usize;
                            let sign = if (sb & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            cpu[r * dk + g16 * 16 + sub * 8 + j] = dl * mags[code] * sign;
                        }
                    }
                }
            }
            let scb: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k = emit_dequant_iq2g16_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, dg, ds) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(sgn.len())?, dev.alloc_vram(scb.len())?);
            let (vq, vg, vs) = (dev.buf(dq).gpu_va, dev.buf(dg).gpu_va, dev.buf(ds).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?; upload_bytes(&mut dev, stg, vg, &sgn)?; upload_bytes(&mut dev, stg, vs, &scb)?;
            let mut p = [0u8; 40];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vg.to_le_bytes());
            p[16..24].copy_from_slice(&vs.to_le_bytes());
            p[24..32].copy_from_slice(&v_dst.to_le_bytes());
            p[32..36].copy_from_slice(&(dn as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.10 Q2_G16_BF16
        {
            let mut raw = vec![0u8; dn * dnb * 84];
            for r in 0..dn {
                for b in 0..dnb {
                    let off = (r * dnb + b) * 84;
                    for j in 0..80 { raw[off + j] = ((r * 11 + b * 23 + j * 13) & 0xFF) as u8; }
                    let d = 0.008 + ((r * 3 + b * 7) % 9) as f32 * 0.001;
                    let dm = 0.006 + ((r * 5 + b * 3) % 9) as f32 * 0.001;
                    raw[off + 80..off + 82].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                    raw[off + 82..off + 84].copy_from_slice(&f32_to_f16(dm).to_le_bytes());
                }
            }
            let (qs, dm) = pack_q2_k_to_q2g16_bf16(&raw, dn, dk)?;
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g16 in 0..(dk / 16) {
                    let pk = dm[r * (dk / 16) + g16];
                    let dl = bf16_to_f32((pk & 0xFFFF) as u16);
                    let ml = bf16_to_f32((pk >> 16) as u16);
                    for sub in 0..2 {
                        let q16 = u16::from_le_bytes([qs[r * (dk / 4) + (g16 * 2 + sub) * 2], qs[r * (dk / 4) + (g16 * 2 + sub) * 2 + 1]]);
                        for j in 0..8 {
                            cpu[r * dk + g16 * 16 + sub * 8 + j] = dl * ((q16 >> (2 * j)) & 3) as f32 - ml;
                        }
                    }
                }
            }
            let dmb: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k = emit_dequant_q2g16_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, dd) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(dmb.len())?);
            let (vq, vd) = (dev.buf(dq).gpu_va, dev.buf(dd).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?; upload_bytes(&mut dev, stg, vd, &dmb)?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vd.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.11 Q8_G32_F32
        {
            let mut qs = vec![0u8; dn * dk];
            let mut sc = vec![0.0f32; dn * dng];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for g in 0..dng {
                    let s = 0.002 + ((r * 3 + g * 7) % 13) as f32 * 0.0003;
                    sc[r * dng + g] = s;
                    for j in 0..32 {
                        let q = (((r * 17 + g * 5 + j * 11) % 251) as i32 - 125) as i8;
                        qs[r * dk + g * 32 + j] = q as u8;
                        cpu[r * dk + g * 32 + j] = s * q as f32;
                    }
                }
            }
            let k = emit_dequant_q8g32_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let (dq, ds) = (dev.alloc_vram(qs.len())?, dev.alloc_vram(sc.len() * 4)?);
            let (vq, vs) = (dev.buf(dq).gpu_va, dev.buf(ds).gpu_va);
            upload_bytes(&mut dev, stg, vq, &qs)?; upload_bytes(&mut dev, stg, vs, &f32_bytes(&sc))?;
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&vq.to_le_bytes());
            p[8..16].copy_from_slice(&vs.to_le_bytes());
            p[16..24].copy_from_slice(&v_dst.to_le_bytes());
            p[24..28].copy_from_slice(&(dn as u32).to_le_bytes());
            p[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;
        }

        // 16.12 BF16 (+ bf16_hmma_64x64x32 sanity check!)
        {
            let mut w_bf = vec![0u16; dn * dk];
            let mut cpu = vec![0.0f32; dn * dk];
            for r in 0..dn {
                for c in 0..dk {
                    let b = f32_to_bf16((((r * 13 + c * 7) % 37) as f32 - 18.0) * 0.02);
                    w_bf[r * dk + c] = b;
                    cpu[r * dk + c] = bf16_to_f32(b);
                }
            }
            let wb: Vec<u8> = w_bf.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k = emit_dequant_bf16_f16_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let dw = dev.alloc_vram(wb.len())?;
            let vw = dev.buf(dw).gpu_va;
            upload_bytes(&mut dev, stg, vw, &wb)?;
            let mut p = [0u8; 24];
            p[0..8].copy_from_slice(&vw.to_le_bytes());
            p[8..16].copy_from_slice(&v_dst.to_le_bytes());
            p[16..20].copy_from_slice(&(dn as u32).to_le_bytes());
            p[20..24].copy_from_slice(&(dk as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, g_dq, (128, 1, 1), &p, 1)?;
            check_f16_mat(&mut dev, &k.name, ns, &cpu)?;

            // Quick check bf16_hmma_64x64x32 (128 x 64 x 512)
            let kb = emit_bf16_hmma_64x64x32_sm70();
            let pb = upload_k_sm70(&mut dev, stg, &kb)?;
            let a_f16: Vec<u16> = (0..128 * dk).map(|i| f32_to_f16((((i * 19 + 3) % 31) as f32 - 15.0) * 0.02)).collect();
            let ab: Vec<u8> = a_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (da, dc) = (dev.alloc_vram(ab.len())?, dev.alloc_vram(128 * 64 * 4)?);
            let (va, vc) = (dev.buf(da).gpu_va, dev.buf(dc).gpu_va);
            upload_bytes(&mut dev, stg, va, &ab)?;
            let mut p64 = [0u8; 40];
            p64[0..8].copy_from_slice(&va.to_le_bytes());
            p64[8..16].copy_from_slice(&vw.to_le_bytes());
            p64[16..24].copy_from_slice(&vc.to_le_bytes());
            p64[24..28].copy_from_slice(&64u32.to_le_bytes());
            p64[28..32].copy_from_slice(&(dk as u32).to_le_bytes());
            p64[32..36].copy_from_slice(&1.0f32.to_le_bytes());
            p64[36..40].copy_from_slice(&0.0f32.to_le_bytes());
            let ns_b = dev.launch_compute(pb, None, kb.regs, kb.barriers, kb.smem_bytes, 0, (1, 2, 1), (128, 1, 1), &p64, 1)?;
            let mut cb = vec![0u8; 128 * 64 * 4];
            download_bytes(&mut dev, stg, vc, &mut cb)?;
            let cg = bytes_to_f32(&cb);
            let mut berr = 0.0f32;
            for r in 0..128 {
                for c in 0..64 {
                    let exp: f32 = (0..dk).map(|j| f16_to_f32(a_f16[r * dk + j]) * f16_to_f32(f32_to_f16(cpu[c * dk + j]))).sum();
                    berr = berr.max((cg[r * 64 + c] - exp).abs());
                }
            }
            if berr > 5e-4 {
                return Err(format!("bf16_hmma_64x64x32 FAILED: err={berr:.3e}"));
            }
            println!("  [PASS] {:38} | 128x64x{dk} | max_abs={berr:.2e} | {:.1} us", kb.name, ns_b as f64 / 1e3);
        }

        // 16.13 Conv1D+SiLU Prefill (M=17, c_dim=512, strided in_stride=768)
        {
            let (m_real, c_dim, in_stride) = (17usize, 512usize, 768usize);
            let inp: Vec<f32> = (0..m_real * in_stride).map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.04).collect();
            let mut state_cpu: Vec<f32> = (0..3 * c_dim).map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.03).collect();
            let w: Vec<f32> = (0..c_dim * 4).map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.05).collect();
            let (di, ds, dw, dout) = (dev.alloc_vram(inp.len() * 4)?, dev.alloc_vram(state_cpu.len() * 4)?, dev.alloc_vram(w.len() * 4)?, dev.alloc_vram(m_real * c_dim * 4)?);
            let (vi, vs, vw, vo) = (dev.buf(di).gpu_va, dev.buf(ds).gpu_va, dev.buf(dw).gpu_va, dev.buf(dout).gpu_va);
            upload_bytes(&mut dev, stg, vi, &f32_bytes(&inp))?;
            upload_bytes(&mut dev, stg, vs, &f32_bytes(&state_cpu))?;
            upload_bytes(&mut dev, stg, vw, &f32_bytes(&w))?;
            let k = emit_conv1d_silu_prefill_k4_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let mut p = [0u8; 44];
            p[0..8].copy_from_slice(&vi.to_le_bytes());
            p[8..16].copy_from_slice(&vs.to_le_bytes());
            p[16..24].copy_from_slice(&vw.to_le_bytes());
            p[24..32].copy_from_slice(&vo.to_le_bytes());
            p[32..36].copy_from_slice(&(c_dim as u32).to_le_bytes());
            p[36..40].copy_from_slice(&(in_stride as u32).to_le_bytes());
            p[40..44].copy_from_slice(&(m_real as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, (((c_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &p, 1)?;
            let mut out_cpu = vec![0.0f32; m_real * c_dim];
            for t in 0..m_real {
                for c in 0..c_dim {
                    let cur = inp[t * in_stride + c];
                    let y = state_cpu[c] * w[c * 4] + state_cpu[c_dim + c] * w[c * 4 + 1] + state_cpu[2 * c_dim + c] * w[c * 4 + 2] + cur * w[c * 4 + 3];
                    state_cpu[c] = state_cpu[c_dim + c];
                    state_cpu[c_dim + c] = state_cpu[2 * c_dim + c];
                    state_cpu[2 * c_dim + c] = cur;
                    out_cpu[t * c_dim + c] = silu_f32(y);
                }
            }
            let (mut ob, mut sb) = (vec![0u8; m_real * c_dim * 4], vec![0u8; 3 * c_dim * 4]);
            download_bytes(&mut dev, stg, vo, &mut ob)?;
            download_bytes(&mut dev, stg, vs, &mut sb)?;
            let eo = max_abs_diff(&bytes_to_f32(&ob), &out_cpu);
            let es = max_abs_diff(&bytes_to_f32(&sb), &state_cpu);
            if eo > 1e-5 || es > 0.0 {
                return Err(format!("{} FAILED: eo={eo:.3e} es={es:.3e}", k.name));
            }
            println!("  [PASS] {:38} | M={m_real} C={c_dim} str={in_stride} | eo={eo:.1e} es={es:.1e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 16.14 DeltaNet Prefill (M=11, Hk=4, Hv=12, ab_stride=128)
        {
            let (m_real, hk, hv, ab_str) = (11usize, 4usize, 12usize, 128usize);
            let conv_ch = (2 * hk + hv) * 128;
            let eps_f = 1e-6f32;
            let qkv: Vec<f32> = (0..m_real * conv_ch).map(|i| (((i * 31 + 11) % 47) as f32 - 23.0) * 0.03).collect();
            let mut ab = vec![0.0f32; m_real * ab_str];
            for t in 0..m_real {
                for h in 0..hv {
                    ab[t * ab_str + h] = (((t * 17 + h * 7) % 23) as f32 - 11.0) * 0.15;
                    ab[t * ab_str + hv + h] = (((t * 13 + h * 5 + 3) % 19) as f32 - 9.0) * 0.2;
                }
            }
            let dt_b: Vec<f32> = (0..hv).map(|h| -1.5 + (h as f32) * 0.1).collect();
            let ssm_a: Vec<f32> = (0..hv).map(|h| -0.05 - (h as f32) * 0.01).collect();
            let mut st_cpu: Vec<f32> = (0..hv * 128 * 128).map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.005).collect();
            let (dqkv, dab, ddt, da, dst, dout) = (
                dev.alloc_vram(qkv.len() * 4)?, dev.alloc_vram(ab.len() * 4)?, dev.alloc_vram(dt_b.len() * 4)?,
                dev.alloc_vram(ssm_a.len() * 4)?, dev.alloc_vram(st_cpu.len() * 4)?, dev.alloc_vram(m_real * hv * 128 * 4)?,
            );
            let (vqkv, vab, vdt, va, vst, vo) = (
                dev.buf(dqkv).gpu_va, dev.buf(dab).gpu_va, dev.buf(ddt).gpu_va,
                dev.buf(da).gpu_va, dev.buf(dst).gpu_va, dev.buf(dout).gpu_va,
            );
            upload_bytes(&mut dev, stg, vqkv, &f32_bytes(&qkv))?;
            upload_bytes(&mut dev, stg, vab, &f32_bytes(&ab))?;
            upload_bytes(&mut dev, stg, vdt, &f32_bytes(&dt_b))?;
            upload_bytes(&mut dev, stg, va, &f32_bytes(&ssm_a))?;
            upload_bytes(&mut dev, stg, vst, &f32_bytes(&st_cpu))?;
            let k = emit_deltanet_prefill_d128_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let mut p = [0u8; 76];
            p[0..8].copy_from_slice(&vqkv.to_le_bytes());
            p[8..16].copy_from_slice(&vab.to_le_bytes());
            p[16..24].copy_from_slice(&(vab + (hv * 4) as u64).to_le_bytes());
            p[24..32].copy_from_slice(&vdt.to_le_bytes());
            p[32..40].copy_from_slice(&va.to_le_bytes());
            p[40..48].copy_from_slice(&vst.to_le_bytes());
            p[48..56].copy_from_slice(&vo.to_le_bytes());
            p[56..60].copy_from_slice(&eps_f.to_le_bytes());
            p[60..64].copy_from_slice(&(hk as u32).to_le_bytes());
            p[64..68].copy_from_slice(&(hv as u32).to_le_bytes());
            p[68..72].copy_from_slice(&(ab_str as u32).to_le_bytes());
            p[72..76].copy_from_slice(&(m_real as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, 0, 0, 0, (((hv * 128 + 7) / 8) as u32, 1, 1), (256, 1, 1), &p, 1)?;
            let mut out_cpu = vec![0.0f32; m_real * hv * 128];
            for t in 0..m_real {
                let row_qkv = &qkv[t * conv_ch..(t + 1) * conv_ch];
                for h in 0..hv {
                    let kh = h % hk;
                    let q_raw = &row_qkv[kh * 128..(kh + 1) * 128];
                    let k_raw = &row_qkv[(hk + kh) * 128..(hk + kh + 1) * 128];
                    let qn = 1.0f32 / (q_raw.iter().map(|v| v * v).sum::<f32>() + eps_f).sqrt() / 128.0f32.sqrt();
                    let kn = 1.0f32 / (k_raw.iter().map(|v| v * v).sum::<f32>() + eps_f).sqrt();
                    let qv: Vec<f32> = q_raw.iter().map(|v| v * qn).collect();
                    let kv: Vec<f32> = k_raw.iter().map(|v| v * kn).collect();
                    let x = ab[t * ab_str + h] + dt_b[h];
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    let decay = (sp * ssm_a[h]).exp();
                    let beta = 1.0f32 / (1.0 + (-ab[t * ab_str + hv + h]).exp());
                    for j in 0..128 {
                        let vj = row_qkv[2 * hk * 128 + h * 128 + j];
                        let s_sl = &mut st_cpu[(h * 128 + j) * 128..(h * 128 + j + 1) * 128];
                        let mut sk = 0.0f32;
                        for i in 0..128 {
                            s_sl[i] *= decay;
                            sk += s_sl[i] * kv[i];
                        }
                        let diff = (vj - sk) * beta;
                        let mut o = 0.0f32;
                        for i in 0..128 {
                            s_sl[i] += kv[i] * diff;
                            o += s_sl[i] * qv[i];
                        }
                        out_cpu[t * hv * 128 + h * 128 + j] = o;
                    }
                }
            }
            let (mut ob, mut sb) = (vec![0u8; out_cpu.len() * 4], vec![0u8; st_cpu.len() * 4]);
            download_bytes(&mut dev, stg, vo, &mut ob)?;
            download_bytes(&mut dev, stg, vst, &mut sb)?;
            let eo = max_abs_diff(&bytes_to_f32(&ob), &out_cpu);
            let es = max_abs_diff(&bytes_to_f32(&sb), &st_cpu);
            if eo > 2e-5 || es > 2e-5 {
                return Err(format!("{} FAILED: eo={eo:.3e} es={es:.3e}", k.name));
            }
            println!("  [PASS] {:38} | M={m_real} Hk={hk} Hv={hv} | eo={eo:.1e} es={es:.1e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 16.15 RMSNorm Gated Prefill (M=7, Hv=12, strided z_stride=4096)
        {
            let (m_real, hv, z_str) = (7usize, 12usize, 4096usize);
            let eps_f = 1e-6f32;
            let inp: Vec<f32> = (0..m_real * hv * 128).map(|i| (((i * 23 + 3) % 37) as f32 - 18.0) * 0.04).collect();
            let z: Vec<f32> = (0..m_real * z_str).map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.05).collect();
            let w: Vec<f32> = (0..128).map(|i| 0.8 + (i % 11) as f32 * 0.03).collect();
            let (di, dw, dz, dout) = (dev.alloc_vram(inp.len() * 4)?, dev.alloc_vram(128 * 4)?, dev.alloc_vram(z.len() * 4)?, dev.alloc_vram(inp.len() * 4)?);
            let (vi, vw, vz, vo) = (dev.buf(di).gpu_va, dev.buf(dw).gpu_va, dev.buf(dz).gpu_va, dev.buf(dout).gpu_va);
            upload_bytes(&mut dev, stg, vi, &f32_bytes(&inp))?;
            upload_bytes(&mut dev, stg, vw, &f32_bytes(&w))?;
            upload_bytes(&mut dev, stg, vz, &f32_bytes(&z))?;
            let k = emit_rmsnorm_gated_prefill_d128_sm70();
            let pva = upload_k_sm70(&mut dev, stg, &k)?;
            let mut p = [0u8; 44];
            p[0..8].copy_from_slice(&vi.to_le_bytes());
            p[8..16].copy_from_slice(&vw.to_le_bytes());
            p[16..24].copy_from_slice(&vz.to_le_bytes());
            p[24..32].copy_from_slice(&vo.to_le_bytes());
            p[32..36].copy_from_slice(&eps_f.to_le_bytes());
            p[36..40].copy_from_slice(&(hv as u32).to_le_bytes());
            p[40..44].copy_from_slice(&(z_str as u32).to_le_bytes());
            let ns = dev.launch_compute(pva, None, k.regs, k.barriers, k.smem_bytes, 0, (hv as u32, m_real as u16, 1), (128, 1, 1), &p, 1)?;
            let mut cpu = vec![0.0f32; inp.len()];
            for t in 0..m_real {
                for h in 0..hv {
                    let sl = &inp[(t * hv + h) * 128..(t * hv + h + 1) * 128];
                    let rstd = 1.0f32 / (sl.iter().map(|v| v * v).sum::<f32>() / 128.0 + eps_f).sqrt();
                    for d in 0..128 {
                        cpu[(t * hv + h) * 128 + d] = sl[d] * rstd * w[d] * silu_f32(z[t * z_str + h * 128 + d]);
                    }
                }
            }
            let mut ob = vec![0u8; cpu.len() * 4];
            download_bytes(&mut dev, stg, vo, &mut ob)?;
            let err = max_abs_diff(&bytes_to_f32(&ob), &cpu);
            if err > 1e-5 {
                return Err(format!("{} FAILED: err={err:.3e}", k.name));
            }
            println!("  [PASS] {:38} | M={m_real} Hv={hv} zstr={z_str} | err={err:.1e} | {:.1} us", k.name, ns as f64 / 1e3);
        }

        // 16.16 GQA Norm+RoPE+KV Prefill + 16.17 Causal FlashPrefill d=256 (M=9, start_pos=5, strided fused QKV!)
        {
            let (m_real, start_pos, nh, nkv) = (9usize, 5usize, 6usize, 2usize);
            let gqa_ratio = nh / nkv;
            let (q_full, kv_dim) = (nh * 512, nkv * 256);
            let qkv_stride = q_full + 2 * kv_dim;
            let max_s = start_pos + m_real;
            let eps_f = 1e-6f32;
            let scale = 1.0f32 / 256.0f32.sqrt();
            let qkv_raw: Vec<f32> = (0..m_real * qkv_stride).map(|i| (((i * 29 + 13) % 53) as f32 - 26.0) * 0.03).collect();
            let qw: Vec<f32> = (0..256).map(|i| 0.9 + (i % 11) as f32 * 0.02).collect();
            let kw: Vec<f32> = (0..256).map(|i| 0.8 + (i % 13) as f32 * 0.02).collect();
            let (cos_t, sin_t) = build_partial_rope_tables(max_s + 4, 64, 10_000_000.0);
            let mut kc_cpu: Vec<f32> = (0..max_s * kv_dim).map(|i| (((i * 17 + 7) % 37) as f32 - 18.0) * 0.03).collect();
            let mut vc_cpu: Vec<f32> = (0..max_s * kv_dim).map(|i| (((i * 23 + 3) % 41) as f32 - 20.0) * 0.03).collect();

            let (dqkv, dqw, dkw, dcos, dsin, dqo, dkc, dvc, do_g) = (
                dev.alloc_vram(qkv_raw.len() * 4)?, dev.alloc_vram(256 * 4)?, dev.alloc_vram(256 * 4)?,
                dev.alloc_vram(cos_t.len() * 4)?, dev.alloc_vram(sin_t.len() * 4)?,
                dev.alloc_vram(m_real * nh * 256 * 4)?, dev.alloc_vram(kc_cpu.len() * 4)?,
                dev.alloc_vram(vc_cpu.len() * 4)?, dev.alloc_vram(m_real * nh * 256 * 4)?,
            );
            let (vqkv, vqw, vkw, vcos, vsin, vqo, vkc, vvc, vog) = (
                dev.buf(dqkv).gpu_va, dev.buf(dqw).gpu_va, dev.buf(dkw).gpu_va, dev.buf(dcos).gpu_va,
                dev.buf(dsin).gpu_va, dev.buf(dqo).gpu_va, dev.buf(dkc).gpu_va, dev.buf(dvc).gpu_va, dev.buf(do_g).gpu_va,
            );
            upload_bytes(&mut dev, stg, vqkv, &f32_bytes(&qkv_raw))?;
            upload_bytes(&mut dev, stg, vqw, &f32_bytes(&qw))?;
            upload_bytes(&mut dev, stg, vkw, &f32_bytes(&kw))?;
            upload_bytes(&mut dev, stg, vcos, &f32_bytes(&cos_t))?;
            upload_bytes(&mut dev, stg, vsin, &f32_bytes(&sin_t))?;
            upload_bytes(&mut dev, stg, vkc, &f32_bytes(&kc_cpu))?;
            upload_bytes(&mut dev, stg, vvc, &f32_bytes(&vc_cpu))?;

            let k1 = emit_gqa_norm_rope_kv_prefill_sm70();
            let p1va = upload_k_sm70(&mut dev, stg, &k1)?;
            let mut p1 = [0u8; 108];
            p1[0..8].copy_from_slice(&vqkv.to_le_bytes());
            p1[8..16].copy_from_slice(&(vqkv + (q_full * 4) as u64).to_le_bytes());
            p1[16..24].copy_from_slice(&(vqkv + ((q_full + kv_dim) * 4) as u64).to_le_bytes());
            p1[24..32].copy_from_slice(&vqw.to_le_bytes());
            p1[32..40].copy_from_slice(&vkw.to_le_bytes());
            p1[40..48].copy_from_slice(&vcos.to_le_bytes());
            p1[48..56].copy_from_slice(&vsin.to_le_bytes());
            p1[56..64].copy_from_slice(&vqo.to_le_bytes());
            p1[64..72].copy_from_slice(&vkc.to_le_bytes());
            p1[72..80].copy_from_slice(&vvc.to_le_bytes());
            p1[80..84].copy_from_slice(&(nh as u32).to_le_bytes());
            p1[84..88].copy_from_slice(&(nkv as u32).to_le_bytes());
            p1[88..92].copy_from_slice(&(qkv_stride as u32).to_le_bytes());
            p1[92..96].copy_from_slice(&(qkv_stride as u32).to_le_bytes());
            p1[96..100].copy_from_slice(&(qkv_stride as u32).to_le_bytes());
            p1[100..104].copy_from_slice(&(start_pos as u32).to_le_bytes());
            p1[104..108].copy_from_slice(&eps_f.to_le_bytes());
            let ns1 = dev.launch_compute(p1va, None, k1.regs, k1.barriers, k1.smem_bytes, 0, ((nh + nkv) as u32, m_real as u16, 1), (256, 1, 1), &p1, 1)?;

            let mut q_cpu = vec![0.0f32; m_real * nh * 256];
            for t in 0..m_real {
                let pos = start_pos + t;
                let cs = &cos_t[pos * 32..(pos + 1) * 32];
                let ss = &sin_t[pos * 32..(pos + 1) * 32];
                for h in 0..nh {
                    let sl = &qkv_raw[t * qkv_stride + h * 512..t * qkv_stride + h * 512 + 256];
                    let rstd = 1.0f32 / (sl.iter().map(|v| v * v).sum::<f32>() / 256.0 + eps_f).sqrt();
                    let mut tmp = [0.0f32; 256];
                    for d in 0..256 { tmp[d] = sl[d] * rstd * qw[d]; }
                    let dst = &mut q_cpu[(t * nh + h) * 256..(t * nh + h + 1) * 256];
                    for j in 0..32 {
                        dst[j] = tmp[j] * cs[j] - tmp[j + 32] * ss[j];
                        dst[j + 32] = tmp[j + 32] * cs[j] + tmp[j] * ss[j];
                    }
                    dst[64..256].copy_from_slice(&tmp[64..256]);
                }
                for kh in 0..nkv {
                    let ksl = &qkv_raw[t * qkv_stride + q_full + kh * 256..t * qkv_stride + q_full + (kh + 1) * 256];
                    let vsl = &qkv_raw[t * qkv_stride + q_full + kv_dim + kh * 256..t * qkv_stride + q_full + kv_dim + (kh + 1) * 256];
                    let rstd = 1.0f32 / (ksl.iter().map(|v| v * v).sum::<f32>() / 256.0 + eps_f).sqrt();
                    let mut tmp = [0.0f32; 256];
                    for d in 0..256 { tmp[d] = ksl[d] * rstd * kw[d]; }
                    let kdst = &mut kc_cpu[(pos * nkv + kh) * 256..(pos * nkv + kh + 1) * 256];
                    for j in 0..32 {
                        kdst[j] = tmp[j] * cs[j] - tmp[j + 32] * ss[j];
                        kdst[j + 32] = tmp[j + 32] * cs[j] + tmp[j] * ss[j];
                    }
                    kdst[64..256].copy_from_slice(&tmp[64..256]);
                    vc_cpu[(pos * nkv + kh) * 256..(pos * nkv + kh + 1) * 256].copy_from_slice(vsl);
                }
            }
            let (mut qob, mut kcb, mut vcb) = (vec![0u8; q_cpu.len() * 4], vec![0u8; kc_cpu.len() * 4], vec![0u8; vc_cpu.len() * 4]);
            download_bytes(&mut dev, stg, vqo, &mut qob)?;
            download_bytes(&mut dev, stg, vkc, &mut kcb)?;
            download_bytes(&mut dev, stg, vvc, &mut vcb)?;
            let eq = max_abs_diff(&bytes_to_f32(&qob), &q_cpu);
            let ek = max_abs_diff(&bytes_to_f32(&kcb), &kc_cpu);
            let ev = max_abs_diff(&bytes_to_f32(&vcb), &vc_cpu);
            if eq > 1e-6 || ek > 1e-6 || ev > 0.0 {
                return Err(format!("{} FAILED: eq={eq:.2e} ek={ek:.2e} ev={ev:.2e}", k1.name));
            }
            println!("  [PASS] {:38} | M={m_real} pos={start_pos} | eq={eq:.1e} ek={ek:.1e} ev={ev:.1e} | {:.1} us", k1.name, ns1 as f64 / 1e3);

            // 16.17 Causal FlashPrefill d=256 + sigmoid gate
            let k2 = emit_attn_prefill_d256_gated_sm70();
            let p2va = upload_k_sm70(&mut dev, stg, &k2)?;
            let mut p2 = [0u8; 64];
            p2[0..8].copy_from_slice(&vqo.to_le_bytes());
            p2[8..16].copy_from_slice(&vkc.to_le_bytes());
            p2[16..24].copy_from_slice(&vvc.to_le_bytes());
            p2[24..32].copy_from_slice(&vqkv.to_le_bytes());
            p2[32..40].copy_from_slice(&vog.to_le_bytes());
            p2[40..44].copy_from_slice(&(start_pos as u32).to_le_bytes());
            p2[44..48].copy_from_slice(&(nh as u32).to_le_bytes());
            p2[48..52].copy_from_slice(&(nkv as u32).to_le_bytes());
            p2[52..56].copy_from_slice(&(gqa_ratio as u32).to_le_bytes());
            p2[56..60].copy_from_slice(&(qkv_stride as u32).to_le_bytes());
            p2[60..64].copy_from_slice(&scale.to_le_bytes());
            let ns2 = dev.launch_compute(p2va, None, k2.regs, k2.barriers, k2.smem_bytes, 0, (nh as u32, m_real as u16, 1), (256, 1, 1), &p2, 1)?;
            let mut o_cpu = vec![0.0f32; m_real * nh * 256];
            for t in 0..m_real {
                let seq = start_pos + t + 1;
                for h in 0..nh {
                    let kh = h / gqa_ratio;
                    let qv = &q_cpu[(t * nh + h) * 256..(t * nh + h + 1) * 256];
                    let mut scores = vec![0.0f32; seq];
                    let mut smax = f32::NEG_INFINITY;
                    for s in 0..seq {
                        let kv = &kc_cpu[(s * nkv + kh) * 256..(s * nkv + kh + 1) * 256];
                        let sc = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        scores[s] = sc;
                        smax = smax.max(sc);
                    }
                    let mut lsum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - smax).exp();
                        lsum += *sc;
                    }
                    let g_sl = &qkv_raw[t * qkv_stride + h * 512 + 256..t * qkv_stride + h * 512 + 512];
                    for d in 0..256 {
                        let mut acc = 0.0f32;
                        for s in 0..seq {
                            acc += scores[s] * vc_cpu[(s * nkv + kh) * 256 + d];
                        }
                        let sig = 1.0f32 / (1.0 + (-g_sl[d]).exp());
                        o_cpu[(t * nh + h) * 256 + d] = (acc / lsum) * sig;
                    }
                }
            }
            let mut ogb = vec![0u8; o_cpu.len() * 4];
            download_bytes(&mut dev, stg, vog, &mut ogb)?;
            let eo = max_abs_diff(&bytes_to_f32(&ogb), &o_cpu);
            if eo > 1e-5 {
                return Err(format!("{} FAILED: eo={eo:.3e}", k2.name));
            }
            println!("  [PASS] {:38} | M={m_real} pos={start_pos} {nh}Q/{nkv}KV | eo={eo:.1e} | {:.1} us", k2.name, ns2 as f64 / 1e3);
        }

        // 16.18-21 Coalesced FP32->BF16 dual-pack + BF16 Prefill AllReduce + RMSNorm (TP=2,3,4, H=5120, p_w!=0 & p_w==0!)
        {
            let (m_real, hh) = (5usize, 5120usize);
            let n_el = m_real * hh;
            let eps_f = 1e-6f32;
            let inv_h = 1.0f32 / (hh as f32);
            let mut s_f32: Vec<Vec<f32>> = Vec::new();
            let mut s_bf16_cpu: Vec<Vec<u16>> = Vec::new();
            for r in 0..4usize {
                let v: Vec<f32> = (0..n_el)
                    .map(|i| (((i * (17 + r * 6) + r * 13 + 7) % 53) as f32 - 26.0) * 0.04)
                    .collect();
                let b: Vec<u16> = v.iter().map(|&f| f32_to_bf16(f)).collect();
                s_f32.push(v);
                s_bf16_cpu.push(b);
            }
            let x_init: Vec<f32> = (0..n_el).map(|i| (((i * 23 + 11) % 41) as f32 - 20.0) * 0.05).collect();
            let w_f32: Vec<f32> = (0..hh).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();

            let kp = emit_pack_f32_to_bf16_128_sm70();
            let pvp = upload_k_sm70(&mut dev, stg, &kp)?;
            let mut v_bf16 = [0u64; 4];
            let d_src = dev.alloc_vram(n_el * 4)?;
            let v_src = dev.buf(d_src).gpu_va;
            for r in 0..4usize {
                let d0 = dev.alloc_vram(n_el * 2)?;
                let d1 = dev.alloc_vram(n_el * 2)?;
                let (v0, v1) = (dev.buf(d0).gpu_va, dev.buf(d1).gpu_va);
                upload_bytes(&mut dev, stg, v_src, &f32_bytes(&s_f32[r]))?;
                let mut pp = [0u8; 32];
                pp[0..8].copy_from_slice(&v_src.to_le_bytes());
                pp[8..16].copy_from_slice(&v0.to_le_bytes());
                pp[16..24].copy_from_slice(&v1.to_le_bytes());
                pp[24..28].copy_from_slice(&(n_el as u32).to_le_bytes());
                let ns_p = dev.launch_compute(pvp, None, kp.regs, 0, 0, 0, (((n_el / 8 + 255) / 256) as u32, 1, 1), (256, 1, 1), &pp, 1)?;
                if r == 0 {
                    let (mut b0, mut b1) = (vec![0u8; n_el * 2], vec![0u8; n_el * 2]);
                    download_bytes(&mut dev, stg, v0, &mut b0)?;
                    download_bytes(&mut dev, stg, v1, &mut b1)?;
                    let exp_b: Vec<u8> = s_bf16_cpu[0].iter().flat_map(|u| u.to_le_bytes()).collect();
                    if b0 != exp_b || b1 != exp_b {
                        return Err(format!("{} FAILED: bit mismatch against f32_to_bf16 RNE", kp.name));
                    }
                    println!("  [PASS] {:38} | {m_real}x{hh} | 0-ULP bit-exact dual STG.128 | {:.1} us", kp.name, ns_p as f64 / 1e3);
                }
                v_bf16[r] = v0;
            }

            let (dx, dw, dy) = (dev.alloc_vram(n_el * 4)?, dev.alloc_vram(hh * 4)?, dev.alloc_vram(n_el * 4)?);
            let (vx, vw, vy) = (dev.buf(dx).gpu_va, dev.buf(dw).gpu_va, dev.buf(dy).gpu_va);
            upload_bytes(&mut dev, stg, vw, &f32_bytes(&w_f32))?;
            for tp in [2u8, 3, 4] {
                let ka = emit_prefill_ar_bf16_rmsnorm_sm70(tp);
                let pva = upload_k_sm70(&mut dev, stg, &ka)?;
                upload_bytes(&mut dev, stg, vx, &f32_bytes(&x_init))?;
                let mut pa = [0u8; 72];
                pa[0..8].copy_from_slice(&vx.to_le_bytes());
                pa[8..16].copy_from_slice(&vw.to_le_bytes());
                pa[16..24].copy_from_slice(&vy.to_le_bytes());
                for r in 0..tp as usize {
                    pa[24 + r * 8..32 + r * 8].copy_from_slice(&v_bf16[r].to_le_bytes());
                }
                let off_h = 24 + (tp as usize) * 8;
                pa[off_h..off_h + 4].copy_from_slice(&(hh as u32).to_le_bytes());
                pa[off_h + 4..off_h + 8].copy_from_slice(&inv_h.to_le_bytes());
                pa[off_h + 8..off_h + 12].copy_from_slice(&eps_f.to_le_bytes());
                let ns_a = dev.launch_compute(pva, None, ka.regs, ka.barriers, ka.smem_bytes, 0, (m_real as u32, 1, 1), (1024, 1, 1), &pa[..off_h + 12], 1)?;
                let mut x_cpu = vec![0.0f32; n_el];
                let mut y_cpu = vec![0.0f32; n_el];
                for t in 0..m_real {
                    let mut ss = 0.0f64;
                    for i in 0..hh {
                        let idx = t * hh + i;
                        let s0 = bf16_to_f32(s_bf16_cpu[0][idx]);
                        let s1 = bf16_to_f32(s_bf16_cpu[1][idx]);
                        let sum = match tp {
                            2 => s0 + s1,
                            3 => (s0 + s1) + bf16_to_f32(s_bf16_cpu[2][idx]),
                            _ => (s0 + s1) + (bf16_to_f32(s_bf16_cpu[2][idx]) + bf16_to_f32(s_bf16_cpu[3][idx])),
                        };
                        let xv = x_init[idx] + sum;
                        x_cpu[idx] = xv;
                        ss += (xv as f64) * (xv as f64);
                    }
                    let rstd = 1.0f32 / ((ss / hh as f64) as f32 + eps_f).sqrt();
                    for i in 0..hh {
                        y_cpu[t * hh + i] = x_cpu[t * hh + i] * rstd * w_f32[i];
                    }
                }
                let (mut xb, mut yb) = (vec![0u8; n_el * 4], vec![0u8; n_el * 4]);
                download_bytes(&mut dev, stg, vx, &mut xb)?;
                download_bytes(&mut dev, stg, vy, &mut yb)?;
                let ex = max_abs_diff(&bytes_to_f32(&xb), &x_cpu);
                let ey = max_abs_diff(&bytes_to_f32(&yb), &y_cpu);
                if ex > 0.0 || ey > 1e-5 {
                    return Err(format!("{} FAILED: ex={ex:.2e} ey={ey:.2e}", ka.name));
                }
                // Also test `p_w == 0` (final layer Add-only fast exit!)
                upload_bytes(&mut dev, stg, vx, &f32_bytes(&x_init))?;
                pa[8..16].copy_from_slice(&0u64.to_le_bytes());
                let _ = dev.launch_compute(pva, None, ka.regs, ka.barriers, ka.smem_bytes, 0, (m_real as u32, 1, 1), (1024, 1, 1), &pa[..off_h + 12], 1)?;
                download_bytes(&mut dev, stg, vx, &mut xb)?;
                let ex0 = max_abs_diff(&bytes_to_f32(&xb), &x_cpu);
                if ex0 > 0.0 {
                    return Err(format!("{} (p_w=0) FAILED: ex={ex0:.2e}", ka.name));
                }
                println!("  [PASS] {:38} | {m_real}x{hh} | ex={ex:.1e} ey={ey:.1e} ex0={ex0:.1e} | {:.1} us", ka.name, ns_a as f64 / 1e3);
            }
        }
    }

    println!("[PASS] ALL 95 Volta (sm_70) Qwen3.5 SASS kernels PASSED live silicon verification!");
    Ok(())
}

/// Run real multi-GPU (`TP = 1..N`) Qwen3.5 GGUF/SafeTensors generation, greedy parity check,
/// and `tg` decode throughput benchmark (`--qwen35 <PATH>`).
#[allow(clippy::too_many_arguments)]
pub fn run_qwen35_cli(
    requested_gpus: Option<&[usize]>,
    model_path: &str,
    prompt: &str,
    max_new: usize,
    sampling: &SamplingParams,
    raw_prompt: bool,
    bench_tg: usize,
    bench_pp: &[usize],
    max_seq: usize,
) -> Result<(), String> {
    println!("=== Dyalith Bare-Metal Multi-GPU Qwen3.5 Engine (Pure Rust, 0 CUDA, 0 Crates) ===");
    println!("  Loading: {model_path}");
    let mut eng = Qwen35Engine::load(model_path, requested_gpus, max_seq)?;
    let cfg = eng.cfg().clone();
    let per_gpu_gib: Vec<String> = eng
        .per_gpu_weight_bytes()
        .iter()
        .map(|&b| format!("{:.2}", b as f64 / (1024.0 * 1024.0 * 1024.0)))
        .collect();
    println!(
        "  Loaded : {} ({}) in {:.2}s | {} | TP={} (GPUs {:?}) | AR={}",
        cfg.model_name,
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        eng.load_time_s(),
        eng.arch_label(),
        eng.tp(),
        eng.gpu_ids(),
        eng.ar_transport_label(),
    );
    println!(
        "  Arch   : {}L (nextn={}) | H={} | inter={} | GQA={}Q/{}KV d={} rot={} | DeltaNet Hk={} Hv={} S={} | vocab={} (tied={})",
        cfg.num_layers,
        cfg.nextn_predict_layers,
        cfg.hidden_dim,
        cfg.inter_dim,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.rope_dim,
        cfg.ssm_group_count,
        cfg.ssm_time_step_rank,
        cfg.ssm_state_size,
        cfg.vocab_size,
        cfg.tied_embeddings,
    );
    println!(
        "  Memory : weights={:.2} GiB total ([{}] GiB/GPU) + states={:.1} MiB | {} ops/tok",
        eng.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        per_gpu_gib.join(", "),
        eng.total_state_bytes() as f64 / (1024.0 * 1024.0),
        eng.ops_per_decode_token(),
    );

    // 1. Deterministic Raw Greedy Parity Test ("The capital of France is")
    {
        let raw_text = "The capital of France is";
        let ids = eng.tokenizer().encode(raw_text);
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..SamplingParams::default()
        };
        let stats = eng.generate_stream(&ids, 16, &greedy, &[], |_, _| true)?;
        let decoded = eng.tokenizer().decode(&stats.generated_ids);
        println!(
            "\n--- 1. Raw Greedy Parity Check (temp=0, prompt={raw_text:?}, {} prompt toks) ---",
            ids.len()
        );
        println!("  Prompt IDs : {ids:?}");
        println!("  Gen IDs    : {:?}", stats.generated_ids);
        println!("  Output     : {raw_text}{decoded}");
        println!(
            "  Timing     : prefill={:.1} ms ({:.1} tok/s) | decode={:.1} ms ({:.2} tok/s)",
            stats.prefill_s * 1e3,
            stats.prefill_tok_s(),
            stats.decode_s * 1e3,
            stats.decode_tok_s(),
        );
    }

    // 2. Prompt Generation
    {
        let formatted = if raw_prompt {
            prompt.to_string()
        } else {
            let msgs = vec![("user".to_string(), prompt.to_string())];
            format_qwen35_chat_prompt(&msgs, false)
        };
        let prompt_ids = eng.tokenizer().encode(&formatted);
        println!(
            "\n--- 2. Generation ({} prompt toks, max_new={max_new}, temp={:.2}, top_p={:.2}, top_k={}, min_p={:.2}) ---",
            prompt_ids.len(),
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
        );
        print!("  Assistant: ");
        let _ = std::io::stdout().flush();
        let stats = eng.generate_stream(&prompt_ids, max_new, sampling, &[], |_, delta| {
            print!("{delta}");
            let _ = std::io::stdout().flush();
            true
        })?;
        println!();
        println!(
            "  Stats    : {} toks ({}) | prefill={:.1} ms ({:.1} tok/s) | decode={:.2} ms/tok ({:.2} tok/s)",
            stats.completion_tokens,
            stats.finish_reason,
            stats.prefill_s * 1e3,
            stats.prefill_tok_s(),
            if stats.decode_tok_s() > 0.0 { 1000.0 / stats.decode_tok_s() } else { 0.0 },
            stats.decode_tok_s(),
        );
    }

    // 3. Dedicated tgN wall-clock decode benchmark (ignores EOS so exact N decode steps are timed!)
    if bench_tg > 0 {
        let seed_ids = eng.tokenizer().encode("Explain how tensor parallelism works across 4 GPUs:");
        eng.reset_state()?;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..SamplingParams::default()
        };
        let mut rng = Rng64::from_seed(42);
        let (mut tok, pp_s) = eng.forward_and_sample(&seed_ids, 0, &greedy, &mut rng, &[])?;
        let t_dec = Instant::now();
        for step in 0..bench_tg {
            let pos = (seed_ids.len() + step) as u32;
            let (nxt, _) = eng.forward_and_sample(&[tok], pos, &greedy, &mut rng, &[])?;
            tok = nxt;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let ms_per_tok = (dec_s * 1e3) / (bench_tg as f64);
        let tok_s = (bench_tg as f64) / dec_s;
        let agg_gbs = (eng.total_weight_bytes() as f64) / (ms_per_tok * 1e-3) / 1e9;
        println!(
            "\n--- 3. Wall-Clock Decode Benchmark (tg{bench_tg}, TP={}, AR={}) ---",
            eng.tp(),
            eng.ar_transport_label()
        );
        println!(
            "  pp{} = {:.2} tok/s ({:.1} ms) | tg{} = {:.2} tok/s ({:.2} ms/tok) | eff BW = {:.1} GB/s ({:.1} GB/s/GPU)",
            seed_ids.len(),
            seed_ids.len() as f64 / pp_s,
            pp_s * 1e3,
            bench_tg,
            tok_s,
            ms_per_tok,
            agg_gbs,
            agg_gbs / eng.tp() as f64,
        );
    }

    // 4. Dedicated ppN wall-clock prefill benchmark (`--bench-pp 512,2048`)
    if !bench_pp.is_empty() {
        let base_ids = eng.tokenizer().encode(
            "Volta GV100 Tensor Cores execute 4x4x4 FP16 matrix multiply-accumulate operations with FP32 accumulation per clock cycle across eight subcores per streaming multiprocessor. ",
        );
        println!(
            "\n--- 4. Wall-Clock Prefill Benchmark (TP={}, AR={}) ---",
            eng.tp(),
            eng.ar_transport_label()
        );
        for &pp_n in bench_pp {
            if pp_n == 0 || pp_n + 2 > eng.max_seq() {
                println!("  pp{pp_n}: skipped (exceeds max_seq={})", eng.max_seq());
                continue;
            }
            let mut prompt_ids = Vec::with_capacity(pp_n);
            while prompt_ids.len() < pp_n {
                let rem = pp_n - prompt_ids.len();
                let take = rem.min(base_ids.len());
                prompt_ids.extend_from_slice(&base_ids[..take]);
            }
            eng.reset_state()?;
            let greedy = SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ..SamplingParams::default()
            };
            let mut rng = Rng64::from_seed(42);
            let (_tok, pp_s) = eng.forward_and_sample(&prompt_ids, 0, &greedy, &mut rng, &[])?;
            println!(
                "  pp{pp_n:<4} = {:8.2} tok/s ({:7.1} ms)",
                pp_n as f64 / pp_s,
                pp_s * 1e3,
            );
        }
    }

    Ok(())
}
