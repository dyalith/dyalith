//! End-to-end bare-metal Volta (`sm_70`) verification of:
//! 1. All remaining DeepSeek-V4.1-Flash ops (`f32_to_f16`, `f32_add_inplace`, `swiglu_clamp`,
//!    `hc_mixes` fused matvec+Sinkhorn, `moe_gate_topk` sqrtsoftplus+bias+top-6+renorm).
//! 2. **REAL DeepSeek-V4.1-Flash-1214 Layer 0 (`layers.0`) multi-step decode forward pass**
//!    loaded zero-copy from `model-00002` (`embed.weight`) and `model-00003` (`layers.0.*`),
//!    comparing EVERY intermediate tensor + final `[4, 5120]` hidden state against an exact
//!    CPU FP32 reference matching `DeepSeek-V4.1-Flash/inference/model.py`!
//!
//! ZERO CUDA libraries, ZERO `ptxas`, ZERO Python.

#![allow(dead_code)]

use dyalith_isa_sm70::fp8_sm70::emit_fp8_gemv_sm70;
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::mla_sm70::{emit_mla_sparse_attn_sm70, emit_mla_split_merge_sm70};
use dyalith_isa_sm70::mxfp4_sm70::{emit_mxfp4_moe_down_gemv_sm70, emit_mxfp4_moe_swiglu_gemv_sm70};
use dyalith_isa_sm70::ops_sm70::{
    emit_bf16_gemv_sm70, emit_compress_pool2_sm70, emit_engram_gate_add_sm70,
    emit_f32_add_inplace_sm70, emit_f32_to_f16_sm70, emit_hc_mixes_f32_sm70,
    emit_hc_post_f32_sm70, emit_hc_pre_f32_sm70, emit_indexer_score_sm70,
    emit_moe_gate_topk_sm70, emit_rmsnorm_bf16w_to_f16_sm70, emit_rope_inplace_f16_sm70,
    emit_swiglu_clamp_f32_to_f16_sm70,
};
use dyalith_formats::safetensors::{
    bf16_to_f32, dequant_fp8_block32, dequant_mxfp4, f16_to_f32, f32_to_f16, SafeTensorsSet,
};
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};

fn push_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn u32_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

struct GpuRunner {
    dev: VoltaDevice,
    stage_id: usize,
    stage_cap: usize,
}

impl GpuRunner {
    fn open(gpu: Option<usize>) -> Result<Self, String> {
        let mut dev = VoltaDevice::open(gpu)?;
        let stage_cap = 32 * 1024 * 1024;
        let stage_id = dev.alloc_sysmem(stage_cap)?;
        Ok(Self { dev, stage_id, stage_cap })
    }

    fn upload(&mut self, dst_id: usize, data: &[u8]) -> Result<(), String> {
        let dst_va = self.dev.buf(dst_id).gpu_va;
        let src_va = self.dev.buf(self.stage_id).gpu_va;
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(self.stage_cap);
            self.dev.buf_mut(self.stage_id).as_mut_slice()[..chunk]
                .copy_from_slice(&data[off..off + chunk]);
            self.dev.dma_copy(dst_va + off as u64, src_va, chunk)?;
            off += chunk;
        }
        Ok(())
    }

    fn upload_at(&mut self, dst_id: usize, dst_off: usize, data: &[u8]) -> Result<(), String> {
        let dst_va = self.dev.buf(dst_id).gpu_va + dst_off as u64;
        let src_va = self.dev.buf(self.stage_id).gpu_va;
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(self.stage_cap);
            self.dev.buf_mut(self.stage_id).as_mut_slice()[..chunk]
                .copy_from_slice(&data[off..off + chunk]);
            self.dev.dma_copy(dst_va + off as u64, src_va, chunk)?;
            off += chunk;
        }
        Ok(())
    }

    fn download(&mut self, src_id: usize, out: &mut [u8]) -> Result<(), String> {
        let src_va = self.dev.buf(src_id).gpu_va;
        let dst_va = self.dev.buf(self.stage_id).gpu_va;
        let mut off = 0usize;
        while off < out.len() {
            let chunk = (out.len() - off).min(self.stage_cap);
            self.dev.dma_copy(dst_va, src_va + off as u64, chunk)?;
            out[off..off + chunk]
                .copy_from_slice(&self.dev.buf(self.stage_id).as_slice()[..chunk]);
            off += chunk;
        }
        Ok(())
    }

    fn alloc_and_upload(&mut self, data: &[u8]) -> Result<usize, String> {
        let id = self.dev.alloc_vram(data.len().max(64))?;
        self.upload(id, data)?;
        Ok(id)
    }

    fn upload_kernel(&mut self, k: &GeneratedKernel) -> Result<(u64, GeneratedKernel), String> {
        let sz = (k.code.len() + 4095) & !4095;
        let id = self.dev.alloc_vram(sz + 4096)?;
        self.upload(id, &k.code)?;
        Ok((self.dev.buf(id).gpu_va, k.clone()))
    }

    fn run_k(
        &mut self,
        code_va: u64,
        k: &GeneratedKernel,
        gx: u32,
        gy: u16,
        gz: u16,
        params: &[u8],
    ) -> Result<f64, String> {
        let ns = self.dev.launch_compute(
            code_va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (gx, gy, gz),
            (k.block_x, 1, 1),
            params,
            1,
        )?;
        Ok((ns as f64) / 1e3)
    }
}

fn cosine_and_rms_rel(gpu: &[f32], cpu: &[f32]) -> (f64, f32, f32) {
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nc = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        let gd = g as f64;
        let cd = c as f64;
        dot += gd * cd;
        ng += gd * gd;
        nc += cd * cd;
        let d = (g - c).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += (gd - cd) * (gd - cd);
    }
    let cos = if ng > 0.0 && nc > 0.0 {
        dot / (ng.sqrt() * nc.sqrt())
    } else {
        1.0
    };
    let rms_rel = if nc > 0.0 { (diff_sq / nc).sqrt() as f32 } else { 0.0 };
    (cos, rms_rel, max_abs)
}

// =========================================================================
// Exact CPU FP32 References matching DeepSeek-V4.1-Flash/inference/model.py
// =========================================================================

fn cpu_hc_mixes(
    x_flat: &[f32], // [20480]
    w_fn: &[f32],   // [24, 20480]
    scale: &[f32],  // [3]
    base: &[f32],   // [24]
    norm_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> ([f32; 4], [f32; 4], [f32; 16]) {
    let d_hc = x_flat.len();
    let mean_sq: f64 = x_flat.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d_hc as f64);
    let rsqrt = (1.0 / (mean_sq + norm_eps as f64).sqrt()) as f32;
    let mut mixes = [0.0f32; 24];
    for r in 0..24 {
        let row = &w_fn[r * d_hc..(r + 1) * d_hc];
        let dot: f64 = x_flat.iter().zip(row.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        mixes[r] = (dot as f32) * rsqrt;
    }
    let sigmoid = |z: f32| 1.0f32 / (1.0 + (-z).exp());
    let mut pre = [0.0f32; 4];
    let mut post = [0.0f32; 4];
    for j in 0..4 {
        pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + hc_eps;
        post[j] = 2.0 * sigmoid(mixes[j + 4] * scale[1] + base[j + 4]);
    }
    let mut comb = [[0.0f32; 4]; 4];
    for j in 0..4 {
        let mut rmax = f32::NEG_INFINITY;
        for k in 0..4 {
            let v = mixes[8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k];
            comb[j][k] = v;
            if v > rmax {
                rmax = v;
            }
        }
        let mut rsum = 0.0f32;
        for k in 0..4 {
            comb[j][k] = (comb[j][k] - rmax).exp();
            rsum += comb[j][k];
        }
        for k in 0..4 {
            comb[j][k] = comb[j][k] / rsum + hc_eps;
        }
    }
    // First col norm
    for k in 0..4 {
        let csum: f32 = (0..4).map(|j| comb[j][k]).sum();
        for j in 0..4 {
            comb[j][k] /= csum + hc_eps;
        }
    }
    for _ in 1..sinkhorn_iters {
        for j in 0..4 {
            let rsum: f32 = comb[j].iter().sum();
            for k in 0..4 {
                comb[j][k] /= rsum + hc_eps;
            }
        }
        for k in 0..4 {
            let csum: f32 = (0..4).map(|j| comb[j][k]).sum();
            for j in 0..4 {
                comb[j][k] /= csum + hc_eps;
            }
        }
    }
    let mut comb_flat = [0.0f32; 16];
    for j in 0..4 {
        for k in 0..4 {
            comb_flat[j * 4 + k] = comb[j][k];
        }
    }
    (pre, post, comb_flat)
}

fn cpu_moe_gate_topk(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    inv_temp: f32,
    route_scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let scores: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let z = l * inv_temp;
            let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
            sp.sqrt()
        })
        .collect();
    let mut sel: Vec<(usize, f32)> = scores
        .iter()
        .zip(bias.iter())
        .enumerate()
        .map(|(i, (&s, &b))| (i, s + b))
        .collect();
    sel.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let eids: Vec<u32> = sel[..top_k].iter().map(|&(i, _)| i as u32).collect();
    let mut w: Vec<f32> = eids.iter().map(|&i| scores[i as usize]).collect();
    let sum: f32 = w.iter().sum();
    if top_k > 1 {
        for v in &mut w {
            *v = (*v / (sum + 1e-20)) * route_scale;
        }
    } else {
        for v in &mut w {
            *v *= route_scale;
        }
    }
    (eids, w)
}

fn cpu_rmsnorm(x: &[f32], w_bf16: &[u16], eps: f32) -> Vec<f32> {
    let d = x.len();
    let mean_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
    let rstd = 1.0 / (mean_sq + eps as f64).sqrt();
    (0..d)
        .map(|i| ((x[i] as f64) * rstd * (bf16_to_f32(w_bf16[i]) as f64)) as f32)
        .collect()
}

fn cpu_matvec(x: &[f32], w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut acc = 0.0f64;
        for c in 0..k {
            acc += (x[c] as f64) * (row[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

fn precompute_rope_cos_sin(max_pos: usize, rope_dim: usize, base: f64) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut out = vec![0.0f32; max_pos * half * 2];
    for pos in 0..max_pos {
        for p in 0..half {
            let freq = 1.0 / base.powf((2 * p) as f64 / rope_dim as f64);
            let theta = (pos as f64) * freq;
            out[(pos * half + p) * 2] = theta.cos() as f32;
            out[(pos * half + p) * 2 + 1] = theta.sin() as f32;
        }
    }
    out
}

fn cpu_rope_inplace(x: &mut [f32], heads: usize, hd: usize, cos_sin: &[f32], pos: usize, inverse: bool) {
    let rope_start = hd - 64;
    for h in 0..heads {
        let base = h * hd + rope_start;
        for p in 0..32 {
            let c = cos_sin[(pos * 32 + p) * 2];
            let s0 = cos_sin[(pos * 32 + p) * 2 + 1];
            let s = if inverse { -s0 } else { s0 };
            let x0 = x[base + p * 2];
            let x1 = x[base + p * 2 + 1];
            x[base + p * 2] = x0 * c - x1 * s;
            x[base + p * 2 + 1] = x0 * s + x1 * c;
        }
    }
}

/// Verify the 5 new ops + run full REAL `DeepSeek-V4.1-Flash-1214` Layer 0 multi-step decode parity test!
pub fn run_layer0_verify(gpu: Option<usize>, model_dir: &str) -> Result<(), String> {
    let mut r = GpuRunner::open(gpu)?;
    println!(
        "=== DeepSeek-V4.1-Flash-1214 Remaining Ops + REAL Layer 0 End-to-End Verification on GPU {} ({}) ===",
        r.dev.card.minor,
        r.dev.card.arch_label()
    );

    // Pre-upload all kernels once (fast & realistic engine pattern!)
    let (va_f32_f16, k_f32_f16) = r.upload_kernel(&emit_f32_to_f16_sm70())?;
    let (va_add, k_add) = r.upload_kernel(&emit_f32_add_inplace_sm70())?;
    let (va_swiglu, k_swiglu) = r.upload_kernel(&emit_swiglu_clamp_f32_to_f16_sm70())?;
    let (va_hcmix, k_hcmix) = r.upload_kernel(&emit_hc_mixes_f32_sm70())?;
    let (va_hcpre, k_hcpre) = r.upload_kernel(&emit_hc_pre_f32_sm70())?;
    let (va_hcpost, k_hcpost) = r.upload_kernel(&emit_hc_post_f32_sm70())?;
    let (va_gate_tk, k_gate_tk) = r.upload_kernel(&emit_moe_gate_topk_sm70())?;
    let (va_rms_f32, k_rms_f32) = r.upload_kernel(&emit_rmsnorm_bf16w_to_f16_sm70(false))?;
    let (va_rope, k_rope) = r.upload_kernel(&emit_rope_inplace_f16_sm70())?;
    let (va_fp8_m1, k_fp8_m1) = r.upload_kernel(&emit_fp8_gemv_sm70(1))?;
    let (va_bf16_m1, k_bf16_m1) = r.upload_kernel(&emit_bf16_gemv_sm70(1))?;
    let (va_mla_dir, k_mla_dir) = r.upload_kernel(&emit_mla_sparse_attn_sm70(false))?;
    let (va_moe_sw, k_moe_sw) = r.upload_kernel(&emit_mxfp4_moe_swiglu_gemv_sm70(1))?;
    let (va_moe_dn, k_moe_dn) = r.upload_kernel(&emit_mxfp4_moe_down_gemv_sm70(1))?;
    let (va_idx_sc, k_idx_sc) = r.upload_kernel(&emit_indexer_score_sm70())?;
    let (va_pool2, k_pool2) = r.upload_kernel(&emit_compress_pool2_sm70())?;
    let (va_engram, k_engram) = r.upload_kernel(&emit_engram_gate_add_sm70())?;
    let _ = emit_mla_split_merge_sm70();

    // --- Part 1: Unit silicon verification of the 5 new ops ---
    println!("\n--- 1. Silicon Verification of New Layer Ops ---");
    {
        // f32_to_f16 + f32_add_inplace + swiglu_clamp
        let n = 2304usize;
        let a_f32: Vec<f32> = (0..n).map(|i| ((i as i32 % 41) - 20) as f32 * 0.75).collect();
        let b_f32: Vec<f32> = (0..n).map(|i| ((i as i32 % 37) - 18) as f32 * 0.65).collect();
        let id_a = r.alloc_and_upload(f32_as_bytes(&a_f32))?;
        let id_b = r.alloc_and_upload(f32_as_bytes(&b_f32))?;
        let id_o16 = r.dev.alloc_vram(n * 2)?;

        let mut p = Vec::new();
        push_u64(&mut p, r.dev.buf(id_a).gpu_va);
        push_u64(&mut p, r.dev.buf(id_o16).gpu_va);
        push_u32(&mut p, n as u32);
        let us = r.run_k(va_f32_f16, &k_f32_f16, ((n / 2 + 255) / 256) as u32, 1, 1, &p)?;
        let mut out = vec![0u8; n * 2];
        r.download(id_o16, &mut out)?;
        let got: Vec<f32> = bytes_to_u16(&out).into_iter().map(f16_to_f32).collect();
        let err = got.iter().zip(a_f32.iter()).map(|(&g, &x)| (g - f16_to_f32(f32_to_f16(x))).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_f32_to_f16_sm70           N={n} | {us:5.2} us | max_abs={err:.2e}");
        if err > 0.0 {
            return Err(format!("f32_to_f16 FAIL: {err:e}"));
        }

        // swiglu_clamp
        let mut ps = Vec::new();
        push_u64(&mut ps, r.dev.buf(id_a).gpu_va);
        push_u64(&mut ps, r.dev.buf(id_b).gpu_va);
        push_u64(&mut ps, r.dev.buf(id_o16).gpu_va);
        push_u32(&mut ps, n as u32);
        push_f32(&mut ps, 10.0);
        push_f32(&mut ps, -10.0);
        let us = r.run_k(va_swiglu, &k_swiglu, ((n + 255) / 256) as u32, 1, 1, &ps)?;
        r.download(id_o16, &mut out)?;
        let got: Vec<f32> = bytes_to_u16(&out).into_iter().map(f16_to_f32).collect();
        let ref_sw: Vec<f32> = a_f32.iter().zip(b_f32.iter()).map(|(&g, &u)| {
            let gc = g.min(10.0);
            let uc = u.clamp(-10.0, 10.0);
            f16_to_f32(f32_to_f16((gc / (1.0 + (-gc).exp())) * uc))
        }).collect();
        let err = got.iter().zip(ref_sw.iter()).map(|(&g, &x)| (g - x).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_swiglu_clamp_f32_to_f16   N={n} | {us:5.2} us | max_abs={err:.2e}");
        if err > 1e-2 {
            return Err(format!("swiglu_clamp FAIL: {err:e}"));
        }

        // f32_add_inplace
        let mut pa = Vec::new();
        push_u64(&mut pa, r.dev.buf(id_a).gpu_va);
        push_u64(&mut pa, r.dev.buf(id_b).gpu_va);
        push_u32(&mut pa, n as u32);
        push_f32(&mut pa, 0.5);
        let us = r.run_k(va_add, &k_add, ((n + 255) / 256) as u32, 1, 1, &pa)?;
        let mut out4 = vec![0u8; n * 4];
        r.download(id_a, &mut out4)?;
        let got = bytes_to_f32(&out4);
        let err = got.iter().zip(a_f32.iter().zip(b_f32.iter())).map(|(&g, (&a, &b))| (g - (a + 0.5 * b)).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_f32_add_inplace_sm70      N={n} | {us:5.2} us | max_abs={err:.2e}");
        if err > 1e-6 {
            return Err(format!("f32_add_inplace FAIL: {err:e}"));
        }

        // moe_gate_topk (E=384, top_k=6, incl. z > 20 & z < -20 & ties)
        let e = 384usize;
        let logits: Vec<f32> = (0..e).map(|i| if i == 17 { 25.0 } else if i == 300 { -25.0 } else { ((i * 73) % 101) as f32 * 0.08 - 3.5 }).collect();
        let bias: Vec<f32> = (0..e).map(|i| (((i * 29) % 31) as f32 - 15.0) * 0.03).collect();
        let (eids_ref, rw_ref) = cpu_moe_gate_topk(&logits, &bias, 6, 1.0, 1.5);
        let id_log = r.alloc_and_upload(f32_as_bytes(&logits))?;
        let id_bias = r.alloc_and_upload(f32_as_bytes(&bias))?;
        let id_eids = r.dev.alloc_vram(6 * 4)?;
        let id_rw = r.dev.alloc_vram(6 * 4)?;
        let mut pg = Vec::new();
        push_u64(&mut pg, r.dev.buf(id_log).gpu_va);
        push_u64(&mut pg, r.dev.buf(id_bias).gpu_va);
        push_u64(&mut pg, r.dev.buf(id_eids).gpu_va);
        push_u64(&mut pg, r.dev.buf(id_rw).gpu_va);
        push_u32(&mut pg, e as u32);
        push_u32(&mut pg, 6);
        push_f32(&mut pg, 1.0);
        push_f32(&mut pg, 1.5);
        let us = r.run_k(va_gate_tk, &k_gate_tk, 1, 1, 1, &pg)?;
        let mut be = vec![0u8; 24];
        let mut bw = vec![0u8; 24];
        r.download(id_eids, &mut be)?;
        r.download(id_rw, &mut bw)?;
        let eids_gpu = bytes_to_u32(&be);
        let rw_gpu = bytes_to_f32(&bw);
        let w_err = rw_gpu.iter().zip(rw_ref.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_moe_gate_topk_sm70        E=384 top6 | {us:5.2} us | eids={eids_gpu:?} (ref={eids_ref:?}) | w_err={w_err:.2e}");
        if eids_gpu != eids_ref || w_err > 1e-5 {
            return Err(format!("moe_gate_topk FAIL: gpu={eids_gpu:?} ref={eids_ref:?} w_err={w_err:e}"));
        }

        // rmsnorm D=128 (indexer.k_norm)
        let d128 = 128usize;
        let x128: Vec<f32> = (0..d128).map(|i| ((i as i32 % 29) - 14) as f32 * 0.25).collect();
        let w128: Vec<u16> = (0..d128)
            .map(|i| (((0.8 + (i % 9) as f32 * 0.05).to_bits() + 0x7FFF) >> 16) as u16)
            .collect();
        let id_x128 = r.alloc_and_upload(f32_as_bytes(&x128))?;
        let id_w128 = r.alloc_and_upload(u16_as_bytes(&w128))?;
        let id_y128 = r.dev.alloc_vram(d128 * 2)?;
        let mut pr = Vec::new();
        push_u64(&mut pr, r.dev.buf(id_x128).gpu_va);
        push_u64(&mut pr, r.dev.buf(id_w128).gpu_va);
        push_u64(&mut pr, r.dev.buf(id_y128).gpu_va);
        push_u32(&mut pr, d128 as u32);
        push_f32(&mut pr, 1.0 / (d128 as f32));
        push_f32(&mut pr, 1e-6);
        let us = r.run_k(va_rms_f32, &k_rms_f32, 1, 1, 1, &pr)?;
        let mut b128 = vec![0u8; d128 * 2];
        r.download(id_y128, &mut b128)?;
        let got128: Vec<f32> = bytes_to_u16(&b128).into_iter().map(f16_to_f32).collect();
        let ref128 = cpu_rmsnorm(&x128, &w128, 1e-6);
        let err = got128.iter().zip(ref128.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_rmsnorm_f32_to_f16        D=128      | {us:5.2} us | max_abs={err:.2e}");
        if err > 5e-3 {
            return Err(format!("rmsnorm D=128 FAIL: {err:e}"));
        }

        // indexer_score (M=2, H_loc=8, compress_len=37)
        let (mi, hl, clen) = (2usize, 8usize, 37usize);
        let q_idx: Vec<u16> = (0..mi * hl * 128).map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.125)).collect();
        let k_idx: Vec<u16> = (0..clen * 128).map(|i| f32_to_f16(((i % 23) as f32 - 11.0) * 0.125)).collect();
        let w_idx: Vec<f32> = (0..mi * hl).map(|i| 0.1 + (i as f32) * 0.03).collect();
        let id_qi = r.alloc_and_upload(u16_as_bytes(&q_idx))?;
        let id_ki = r.alloc_and_upload(u16_as_bytes(&k_idx))?;
        let id_wi = r.alloc_and_upload(f32_as_bytes(&w_idx))?;
        let id_si = r.dev.alloc_vram(mi * clen * 4)?;
        let mut pi = Vec::new();
        push_u64(&mut pi, r.dev.buf(id_qi).gpu_va);
        push_u64(&mut pi, r.dev.buf(id_ki).gpu_va);
        push_u64(&mut pi, r.dev.buf(id_wi).gpu_va);
        push_u64(&mut pi, r.dev.buf(id_si).gpu_va);
        push_u32(&mut pi, hl as u32);
        push_u32(&mut pi, clen as u32);
        let us = r.run_k(va_idx_sc, &k_idx_sc, ((clen + 7) / 8) as u32, mi as u16, 1, &pi)?;
        let mut bsi = vec![0u8; mi * clen * 4];
        r.download(id_si, &mut bsi)?;
        let got_si = bytes_to_f32(&bsi);
        let mut ref_si = vec![0.0f32; mi * clen];
        for mm in 0..mi {
            for t in 0..clen {
                let mut acc = 0.0f32;
                for h in 0..hl {
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        let qv = f16_to_f32(q_idx[(mm * hl + h) * 128 + d]);
                        let kv = f16_to_f32(k_idx[t * 128 + d]);
                        dot += f16_to_f32(f32_to_f16(qv * kv));
                    }
                    acc += dot.max(0.0) * w_idx[mm * hl + h];
                }
                ref_si[mm * clen + t] = acc;
            }
        }
        let err = got_si.iter().zip(ref_si.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_indexer_score_sm70        M=2 H=8 L=37| {us:5.2} us | max_abs={err:.2e}");
        if err > 1e-4 {
            return Err(format!("indexer_score FAIL: {err:e}"));
        }

        // compress_pool2 (512)
        let kv0: Vec<f32> = (0..512).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
        let kv1: Vec<f32> = (0..512).map(|i| ((i % 21) as f32 - 10.0) * 0.25).collect();
        let s0: Vec<f32> = (0..512).map(|i| ((i % 13) as f32 - 6.0) * 0.3).collect();
        let s1: Vec<f32> = (0..512).map(|i| ((i % 11) as f32 - 5.0) * 0.3).collect();
        let id_kv0 = r.alloc_and_upload(f32_as_bytes(&kv0))?;
        let id_kv1 = r.alloc_and_upload(f32_as_bytes(&kv1))?;
        let id_s0 = r.alloc_and_upload(f32_as_bytes(&s0))?;
        let id_s1 = r.alloc_and_upload(f32_as_bytes(&s1))?;
        let id_po = r.dev.alloc_vram(512 * 4)?;
        let mut pp = Vec::new();
        push_u64(&mut pp, r.dev.buf(id_kv0).gpu_va);
        push_u64(&mut pp, r.dev.buf(id_kv1).gpu_va);
        push_u64(&mut pp, r.dev.buf(id_s0).gpu_va);
        push_u64(&mut pp, r.dev.buf(id_s1).gpu_va);
        push_u64(&mut pp, r.dev.buf(id_po).gpu_va);
        let us = r.run_k(va_pool2, &k_pool2, 2, 1, 1, &pp)?;
        let mut bpo = vec![0u8; 512 * 4];
        r.download(id_po, &mut bpo)?;
        let got_po = bytes_to_f32(&bpo);
        let err = (0..512).map(|i| {
            let w0 = 1.0f32 / (1.0 + (-(s0[i] - s1[i])).exp());
            let rf = w0 * kv0[i] + (1.0 - w0) * kv1[i];
            (got_po[i] - rf).abs()
        }).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_compress_pool2_sm70       D=512      | {us:5.2} us | max_abs={err:.2e}");
        if err > 1e-5 {
            return Err(format!("compress_pool2 FAIL: {err:e}"));
        }

        // engram_gate_add (M=2, hc_mult=4, D=5120)
        let (me, de) = (2usize, 5120usize);
        let h_eng: Vec<f32> = (0..me * 4 * de).map(|i| ((i % 31) as f32 - 15.0) * 0.1).collect();
        let kv_eng: Vec<f32> = (0..me * 5 * de).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
        let qw_eng: Vec<u16> = (0..4 * de).map(|i| (((0.9 + (i % 7) as f32 * 0.04).to_bits() + 0x7FFF) >> 16) as u16).collect();
        let kw_eng: Vec<u16> = (0..4 * de).map(|i| (((0.85 + (i % 5) as f32 * 0.05).to_bits() + 0x7FFF) >> 16) as u16).collect();
        let id_he = r.alloc_and_upload(f32_as_bytes(&h_eng))?;
        let id_kve = r.alloc_and_upload(f32_as_bytes(&kv_eng))?;
        let id_qwe = r.alloc_and_upload(u16_as_bytes(&qw_eng))?;
        let id_kwe = r.alloc_and_upload(u16_as_bytes(&kw_eng))?;
        let mut pe = Vec::new();
        push_u64(&mut pe, r.dev.buf(id_he).gpu_va);
        push_u64(&mut pe, r.dev.buf(id_kve).gpu_va);
        push_u64(&mut pe, r.dev.buf(id_qwe).gpu_va);
        push_u64(&mut pe, r.dev.buf(id_kwe).gpu_va);
        push_u32(&mut pe, de as u32);
        push_f32(&mut pe, 1.0 / (de as f32));
        push_f32(&mut pe, 1.0 / (de as f32).sqrt());
        push_f32(&mut pe, 1e-20);
        push_f32(&mut pe, 1e-6);
        let us = r.run_k(va_engram, &k_engram, 4, me as u16, 1, &pe)?;
        let mut bhe = vec![0u8; me * 4 * de * 4];
        r.download(id_he, &mut bhe)?;
        let got_he = bytes_to_f32(&bhe);
        let mut ref_he = h_eng.clone();
        for mm in 0..me {
            for c in 0..4 {
                let hb = (mm * 4 + c) * de;
                let kb = (mm * 5 + c) * de;
                let vb = (mm * 5 + 4) * de;
                let wb = c * de;
                let mut sh = 0.0f64;
                let mut sk = 0.0f64;
                let mut sd = 0.0f64;
                for d in 0..de {
                    let hv = h_eng[hb + d] as f64;
                    let kv = kv_eng[kb + d] as f64;
                    let qw = bf16_to_f32(qw_eng[wb + d]) as f64;
                    let kw = bf16_to_f32(kw_eng[wb + d]) as f64;
                    sh += hv * hv;
                    sk += kv * kv;
                    sd += hv * qw * kw * kv;
                }
                let rstd = (sh / (de as f64) + 1e-20).sqrt().recip() * (sk / (de as f64) + 1e-20).sqrt().recip();
                let dot = (sd * rstd / (de as f64).sqrt()) as f32;
                let sdot = dot.abs().max(1e-6).sqrt().copysign(dot);
                let gate = 1.0f32 / (1.0 + (-sdot).exp());
                for d in 0..de {
                    ref_he[hb + d] += gate * kv_eng[vb + d];
                }
            }
        }
        let err = got_he.iter().zip(ref_he.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [VERIFY] sass_engram_gate_add_sm70      M=2 C=4    | {us:5.2} us | max_abs={err:.2e}");
        if err > 1e-4 {
            return Err(format!("engram_gate_add FAIL: {err:e}"));
        }
    }

    // --- Part 2: Load REAL DeepSeek-V4.1-Flash-1214 embed + layers.0 weights zero-copy! ---
    println!("\n--- 2. Loading REAL DeepSeek-V4.1-Flash-1214 Weights (Zero-Copy SafeTensors mmap) ---");
    let shard2 = SafeTensorsSet::open_file(&format!("{model_dir}/model-00002-of-00048.safetensors"))?;
    let shard3 = SafeTensorsSet::open_file(&format!("{model_dir}/model-00003-of-00048.safetensors"))?;

    let (_, embed_b) = shard2.bytes("embed.weight")?;
    let load_bytes = |name: &str| -> Result<&[u8], String> { Ok(shard3.bytes(name)?.1) };

    let hc_attn_fn_b = load_bytes("layers.0.hc_attn_fn")?;
    let hc_attn_sc_b = load_bytes("layers.0.hc_attn_scale")?;
    let hc_attn_bs_b = load_bytes("layers.0.hc_attn_base")?;
    let hc_ffn_fn_b = load_bytes("layers.0.hc_ffn_fn")?;
    let hc_ffn_sc_b = load_bytes("layers.0.hc_ffn_scale")?;
    let hc_ffn_bs_b = load_bytes("layers.0.hc_ffn_base")?;
    let attn_norm_b = load_bytes("layers.0.attn_norm.weight")?;
    let q_norm_b = load_bytes("layers.0.attn.q_norm.weight")?;
    let kv_norm_b = load_bytes("layers.0.attn.kv_norm.weight")?;
    let ffn_norm_b = load_bytes("layers.0.ffn_norm.weight")?;
    let sink_b = load_bytes("layers.0.attn.attn_sink")?;

    let wqa_w = load_bytes("layers.0.attn.wq_a.weight")?;
    let wqa_s = load_bytes("layers.0.attn.wq_a.scale")?;
    let wqb_w = load_bytes("layers.0.attn.wq_b.weight")?;
    let wqb_s = load_bytes("layers.0.attn.wq_b.scale")?;
    let wkv_w = load_bytes("layers.0.attn.wkv.weight")?;
    let wkv_s = load_bytes("layers.0.attn.wkv.scale")?;
    let woa_w = load_bytes("layers.0.attn.wo_a.weight")?;
    let woa_s = load_bytes("layers.0.attn.wo_a.scale")?;
    let wob_w = load_bytes("layers.0.attn.wo_b.weight")?;
    let wob_s = load_bytes("layers.0.attn.wo_b.scale")?;

    let gate_w_b = load_bytes("layers.0.ffn.gate.weight")?;
    let gate_b_b = load_bytes("layers.0.ffn.gate.bias")?;
    let sh_w1_w = load_bytes("layers.0.ffn.shared_experts.w1.weight")?;
    let sh_w1_s = load_bytes("layers.0.ffn.shared_experts.w1.scale")?;
    let sh_w3_w = load_bytes("layers.0.ffn.shared_experts.w3.weight")?;
    let sh_w3_s = load_bytes("layers.0.ffn.shared_experts.w3.scale")?;
    let sh_w2_w = load_bytes("layers.0.ffn.shared_experts.w2.weight")?;
    let sh_w2_s = load_bytes("layers.0.ffn.shared_experts.w2.scale")?;

    // Upload dense layer 0 weights to VRAM (ZERO repacking!)
    let d_hc_attn_fn = r.alloc_and_upload(hc_attn_fn_b)?;
    let d_hc_attn_sc = r.alloc_and_upload(hc_attn_sc_b)?;
    let d_hc_attn_bs = r.alloc_and_upload(hc_attn_bs_b)?;
    let d_hc_ffn_fn = r.alloc_and_upload(hc_ffn_fn_b)?;
    let d_hc_ffn_sc = r.alloc_and_upload(hc_ffn_sc_b)?;
    let d_hc_ffn_bs = r.alloc_and_upload(hc_ffn_bs_b)?;
    let d_attn_norm = r.alloc_and_upload(attn_norm_b)?;
    let d_q_norm = r.alloc_and_upload(q_norm_b)?;
    let d_kv_norm = r.alloc_and_upload(kv_norm_b)?;
    let d_ffn_norm = r.alloc_and_upload(ffn_norm_b)?;
    let d_sink = r.alloc_and_upload(sink_b)?;
    let d_wqa_w = r.alloc_and_upload(wqa_w)?;
    let d_wqa_s = r.alloc_and_upload(wqa_s)?;
    let d_wqb_w = r.alloc_and_upload(wqb_w)?;
    let d_wqb_s = r.alloc_and_upload(wqb_s)?;
    let d_wkv_w = r.alloc_and_upload(wkv_w)?;
    let d_wkv_s = r.alloc_and_upload(wkv_s)?;
    let d_woa_w = r.alloc_and_upload(woa_w)?;
    let d_woa_s = r.alloc_and_upload(woa_s)?;
    let d_wob_w = r.alloc_and_upload(wob_w)?;
    let d_wob_s = r.alloc_and_upload(wob_s)?;
    let d_gate_w = r.alloc_and_upload(gate_w_b)?;
    let d_gate_b = r.alloc_and_upload(gate_b_b)?;
    let d_sh_w1_w = r.alloc_and_upload(sh_w1_w)?;
    let d_sh_w1_s = r.alloc_and_upload(sh_w1_s)?;
    let d_sh_w3_w = r.alloc_and_upload(sh_w3_w)?;
    let d_sh_w3_s = r.alloc_and_upload(sh_w3_s)?;
    let d_sh_w2_w = r.alloc_and_upload(sh_w2_w)?;
    let d_sh_w2_s = r.alloc_and_upload(sh_w2_s)?;

    // RoPE cos/sin table (theta = 10000, pure sliding window on layer 0!)
    let cos_sin = precompute_rope_cos_sin(128, 64, 10000.0);
    let d_cos_sin = r.alloc_and_upload(f32_as_bytes(&cos_sin))?;

    // Scratch buffers in VRAM
    let d_hc_x = r.dev.alloc_vram(4 * 5120 * 4)?;
    let d_hc_x2 = r.dev.alloc_vram(4 * 5120 * 4)?;
    let d_pre_in = r.dev.alloc_vram(4 * 4)?;
    let d_attn_pre = r.dev.alloc_vram(4 * 4)?;
    let d_attn_post = r.dev.alloc_vram(4 * 4)?;
    let d_attn_comb = r.dev.alloc_vram(16 * 4)?;
    let d_ffn_pre = r.dev.alloc_vram(4 * 4)?;
    let d_ffn_post = r.dev.alloc_vram(4 * 4)?;
    let d_ffn_comb = r.dev.alloc_vram(16 * 4)?;
    let d_sub_f32 = r.dev.alloc_vram(5120 * 4)?;
    let d_norm_f16 = r.dev.alloc_vram(5120 * 2)?;
    let d_qr_f32 = r.dev.alloc_vram(1280 * 4)?;
    let d_qr_f16 = r.dev.alloc_vram(1280 * 2)?;
    let d_q_f32 = r.dev.alloc_vram(64 * 512 * 4)?;
    let d_q_f16 = r.dev.alloc_vram(64 * 512 * 2)?;
    let d_kv_f32 = r.dev.alloc_vram(512 * 4)?;
    let d_kv_cache = r.dev.alloc_vram(128 * 512 * 2)?;
    let d_o_f16 = r.dev.alloc_vram(64 * 512 * 2)?;
    let d_olora_f32 = r.dev.alloc_vram(8192 * 4)?;
    let d_olora_f16 = r.dev.alloc_vram(8192 * 2)?;
    let d_attn_out = r.dev.alloc_vram(5120 * 4)?;
    let d_pos = r.dev.alloc_vram(4)?;
    let d_topk = r.dev.alloc_vram(128 * 4)?;
    let d_logits = r.dev.alloc_vram(384 * 4)?;
    let d_eids = r.dev.alloc_vram(6 * 4)?;
    let d_slot_eids = r.alloc_and_upload(u32_as_bytes(&[0u32, 1, 2, 3, 4, 5]))?;
    let d_rw = r.dev.alloc_vram(6 * 4)?;
    let d_moe_h = r.dev.alloc_vram(6 * 2304 * 2)?;
    let d_moe_out = r.dev.alloc_vram(5120 * 4)?;
    let d_sh_g = r.dev.alloc_vram(2304 * 4)?;
    let d_sh_u = r.dev.alloc_vram(2304 * 4)?;
    let d_sh_h = r.dev.alloc_vram(2304 * 2)?;

    // 6-slot MXFP4 expert buffer (holds the 6 active experts of this token)
    let w1_stride = 2304 * (5120 / 2);
    let s1_stride = 2304 * (5120 / 32);
    let w2_stride = 5120 * (2304 / 2);
    let s2_stride = 5120 * (2304 / 32);
    let d_ex_w1 = r.dev.alloc_vram(6 * w1_stride)?;
    let d_ex_s1 = r.dev.alloc_vram(6 * s1_stride)?;
    let d_ex_w3 = r.dev.alloc_vram(6 * w1_stride)?;
    let d_ex_s3 = r.dev.alloc_vram(6 * s1_stride)?;
    let d_ex_w2 = r.dev.alloc_vram(6 * w2_stride)?;
    let d_ex_s2 = r.dev.alloc_vram(6 * s2_stride)?;

    // Pre-dequantize CPU reference dense weights ONCE (fast across all test tokens!)
    let hc_attn_fn_cpu = bytes_to_f32(hc_attn_fn_b);
    let hc_attn_sc_cpu = bytes_to_f32(hc_attn_sc_b);
    let hc_attn_bs_cpu = bytes_to_f32(hc_attn_bs_b);
    let hc_ffn_fn_cpu = bytes_to_f32(hc_ffn_fn_b);
    let hc_ffn_sc_cpu = bytes_to_f32(hc_ffn_sc_b);
    let hc_ffn_bs_cpu = bytes_to_f32(hc_ffn_bs_b);
    let attn_norm_cpu = bytes_to_u16(attn_norm_b);
    let q_norm_cpu = bytes_to_u16(q_norm_b);
    let kv_norm_cpu = bytes_to_u16(kv_norm_b);
    let ffn_norm_cpu = bytes_to_u16(ffn_norm_b);
    let sink_cpu = bytes_to_f32(sink_b);
    let wqa_cpu = dequant_fp8_block32(wqa_w, wqa_s, 1280, 5120);
    let wqb_cpu = dequant_fp8_block32(wqb_w, wqb_s, 32768, 1280);
    let wkv_cpu = dequant_fp8_block32(wkv_w, wkv_s, 512, 5120);
    let woa_cpu = dequant_fp8_block32(woa_w, woa_s, 8192, 4096);
    let wob_cpu = dequant_fp8_block32(wob_w, wob_s, 5120, 8192);
    let gate_w_cpu: Vec<f32> = bytes_to_u16(gate_w_b).into_iter().map(bf16_to_f32).collect();
    let gate_b_cpu = bytes_to_f32(gate_b_b);
    let sh_w1_cpu = dequant_fp8_block32(sh_w1_w, sh_w1_s, 2304, 5120);
    let sh_w3_cpu = dequant_fp8_block32(sh_w3_w, sh_w3_s, 2304, 5120);
    let sh_w2_cpu = dequant_fp8_block32(sh_w2_w, sh_w2_s, 5120, 2304);

    // Run 3 sequential real decode steps (pos = 0, 1, 2) with real token IDs:
    //   pos 0: BOS (0), pos 1: 9906, pos 2: 220!
    let mut cpu_kv_cache = vec![0.0f32; 128 * 512];
    let test_tokens = [0usize, 9906usize, 220usize];

    println!("\n--- 3. REAL Layer 0 Multi-Step Decode Parity (GPU Bare-Metal sm_70 vs CPU FP32 model.py) ---");
    for (pos, &tok_id) in test_tokens.iter().enumerate() {
        // Real embedding from model-00002 -> replicate across hc_mult=4 copies
        let row_off = tok_id * 5120 * 2;
        let emb_bf16 = bytes_to_u16(&embed_b[row_off..row_off + 5120 * 2]);
        let emb_f32: Vec<f32> = emb_bf16.into_iter().map(bf16_to_f32).collect();
        let mut x_hc = vec![0.0f32; 4 * 5120];
        for c in 0..4 {
            x_hc[c * 5120..(c + 1) * 5120].copy_from_slice(&emb_f32);
        }
        let pre_in = [1.0f32, 0.0, 0.0, 0.0];

        r.upload(d_hc_x, f32_as_bytes(&x_hc))?;
        r.upload(d_pre_in, f32_as_bytes(&pre_in))?;
        r.upload(d_pos, u32_as_bytes(&[pos as u32]))?;
        let mut topk_vec = vec![-1i32; 128];
        for slot in 0..=pos {
            topk_vec[slot] = slot as i32;
        }
        r.upload(d_topk, i32_as_bytes(&topk_vec))?;

        let mut gpu_us = 0.0f64;

        // (1) hc_mixes (attn)
        let mut p = Vec::new();
        push_u64(&mut p, r.dev.buf(d_hc_x).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_attn_fn).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_attn_sc).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_attn_bs).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_pre).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_post).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_comb).gpu_va);
        push_u32(&mut p, 20480);
        push_f32(&mut p, 1.0 / 20480.0);
        push_f32(&mut p, 1e-20);
        push_f32(&mut p, 1e-6);
        push_u32(&mut p, 20);
        gpu_us += r.run_k(va_hcmix, &k_hcmix, 1, 1, 1, &p)?;

        // (2) hc_pre -> attn_norm
        p.clear();
        push_u64(&mut p, r.dev.buf(d_hc_x).gpu_va);
        push_u64(&mut p, r.dev.buf(d_pre_in).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sub_f32).gpu_va);
        push_u32(&mut p, 5120);
        gpu_us += r.run_k(va_hcpre, &k_hcpre, 5120 / 256, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_sub_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_norm).gpu_va);
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0 / 5120.0);
        push_f32(&mut p, 1e-20);
        gpu_us += r.run_k(va_rms_f32, &k_rms_f32, 1, 1, 1, &p)?;

        // (3) wq_a -> q_norm -> wq_b -> f32_to_f16 -> RoPE(Q)
        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wqa_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wqa_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_qr_f32).gpu_va);
        push_u32(&mut p, 1280);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 1280 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_qr_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_q_norm).gpu_va);
        push_u64(&mut p, r.dev.buf(d_qr_f16).gpu_va);
        push_u32(&mut p, 1280);
        push_f32(&mut p, 1.0 / 1280.0);
        push_f32(&mut p, 1e-20);
        gpu_us += r.run_k(va_rms_f32, &k_rms_f32, 1, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_qr_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wqb_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wqb_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_q_f32).gpu_va);
        push_u32(&mut p, 32768);
        push_u32(&mut p, 1280);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 32768 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_q_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_q_f16).gpu_va);
        push_u32(&mut p, 32768);
        gpu_us += r.run_k(va_f32_f16, &k_f32_f16, (32768 / 2) / 256, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_q_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_cos_sin).gpu_va);
        push_u64(&mut p, r.dev.buf(d_pos).gpu_va);
        push_u32(&mut p, 64);
        push_u32(&mut p, 512);
        push_u32(&mut p, 0);
        gpu_us += r.run_k(va_rope, &k_rope, 1, 64 / 8, 1, &p)?;

        // (4) wkv -> kv_norm directly into kv_cache[pos % 128] -> RoPE(KV)
        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wkv_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wkv_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_kv_f32).gpu_va);
        push_u32(&mut p, 512);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 512 / 4, 1, 1, &p)?;

        let kv_slot_va = r.dev.buf(d_kv_cache).gpu_va + ((pos % 128) * 512 * 2) as u64;
        p.clear();
        push_u64(&mut p, r.dev.buf(d_kv_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_kv_norm).gpu_va);
        push_u64(&mut p, kv_slot_va);
        push_u32(&mut p, 512);
        push_f32(&mut p, 1.0 / 512.0);
        push_f32(&mut p, 1e-20);
        gpu_us += r.run_k(va_rms_f32, &k_rms_f32, 1, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, kv_slot_va);
        push_u64(&mut p, r.dev.buf(d_cos_sin).gpu_va);
        push_u64(&mut p, r.dev.buf(d_pos).gpu_va);
        push_u32(&mut p, 1);
        push_u32(&mut p, 512);
        push_u32(&mut p, 0);
        gpu_us += r.run_k(va_rope, &k_rope, 1, 1, 1, &p)?;

        // (5) MLA sparse_attn -> inverse RoPE(O) -> 8x grouped wo_a -> f32_to_f16 -> wo_b -> hc_post
        p.clear();
        push_u64(&mut p, r.dev.buf(d_q_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_kv_cache).gpu_va);
        push_u64(&mut p, r.dev.buf(d_o_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sink).gpu_va);
        push_u64(&mut p, r.dev.buf(d_topk).gpu_va);
        push_u64(&mut p, 0);
        push_u32(&mut p, 64);
        push_u32(&mut p, ((pos + 1 + 7) / 8 * 8) as u32);
        push_f32(&mut p, 512.0f32.powf(-0.5));
        push_u32(&mut p, 1);
        push_u32(&mut p, 128);
        push_u32(&mut p, 0x7FFF_FFFF);
        push_u64(&mut p, 0);
        gpu_us += r.run_k(va_mla_dir, &k_mla_dir, 1, 64 / 8, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_o_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_cos_sin).gpu_va);
        push_u64(&mut p, r.dev.buf(d_pos).gpu_va);
        push_u32(&mut p, 64);
        push_u32(&mut p, 512);
        push_u32(&mut p, 1); // inverse!
        gpu_us += r.run_k(va_rope, &k_rope, 1, 64 / 8, 1, &p)?;

        for g in 0..8u64 {
            p.clear();
            push_u64(&mut p, r.dev.buf(d_o_f16).gpu_va + g * 4096 * 2);
            push_u64(&mut p, r.dev.buf(d_woa_w).gpu_va + g * 1024 * 4096);
            push_u64(&mut p, r.dev.buf(d_woa_s).gpu_va + g * 32 * 128);
            push_u64(&mut p, r.dev.buf(d_olora_f32).gpu_va + g * 1024 * 4);
            push_u32(&mut p, 1024);
            push_u32(&mut p, 4096);
            push_f32(&mut p, 1.0);
            push_f32(&mut p, 0.0);
            gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 1024 / 4, 1, 1, &p)?;
        }

        p.clear();
        push_u64(&mut p, r.dev.buf(d_olora_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_olora_f16).gpu_va);
        push_u32(&mut p, 8192);
        gpu_us += r.run_k(va_f32_f16, &k_f32_f16, (8192 / 2) / 256, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_olora_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wob_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_wob_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_out).gpu_va);
        push_u32(&mut p, 5120);
        push_u32(&mut p, 8192);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 5120 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_attn_out).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_x).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_post).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_comb).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_x2).gpu_va);
        push_u32(&mut p, 5120);
        gpu_us += r.run_k(va_hcpost, &k_hcpost, 5120 / 256, 1, 1, &p)?;

        // (6) FFN: hc_mixes -> hc_pre(attn_pre) -> ffn_norm -> gate BF16 -> moe_gate_topk
        p.clear();
        push_u64(&mut p, r.dev.buf(d_hc_x2).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_ffn_fn).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_ffn_sc).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_ffn_bs).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_pre).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_post).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_comb).gpu_va);
        push_u32(&mut p, 20480);
        push_f32(&mut p, 1.0 / 20480.0);
        push_f32(&mut p, 1e-20);
        push_f32(&mut p, 1e-6);
        push_u32(&mut p, 20);
        gpu_us += r.run_k(va_hcmix, &k_hcmix, 1, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_hc_x2).gpu_va);
        push_u64(&mut p, r.dev.buf(d_attn_pre).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sub_f32).gpu_va);
        push_u32(&mut p, 5120);
        gpu_us += r.run_k(va_hcpre, &k_hcpre, 5120 / 256, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_sub_f32).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_norm).gpu_va);
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0 / 5120.0);
        push_f32(&mut p, 1e-20);
        gpu_us += r.run_k(va_rms_f32, &k_rms_f32, 1, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_gate_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_logits).gpu_va);
        push_u32(&mut p, 384);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_bf16_m1, &k_bf16_m1, 384 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_logits).gpu_va);
        push_u64(&mut p, r.dev.buf(d_gate_b).gpu_va);
        push_u64(&mut p, r.dev.buf(d_eids).gpu_va);
        push_u64(&mut p, r.dev.buf(d_rw).gpu_va);
        push_u32(&mut p, 384);
        push_u32(&mut p, 6);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 1.5);
        gpu_us += r.run_k(va_gate_tk, &k_gate_tk, 1, 1, 1, &p)?;

        // Download the 6 GPU-selected expert IDs & upload ONLY those 6 real MXFP4 experts from shard3!
        let mut beids = vec![0u8; 24];
        let mut brw = vec![0u8; 24];
        r.download(d_eids, &mut beids)?;
        r.download(d_rw, &mut brw)?;
        let gpu_eids = bytes_to_u32(&beids);
        let gpu_rw = bytes_to_f32(&brw);

        for (slot, &eid) in gpu_eids.iter().enumerate() {
            let pfx = format!("layers.0.ffn.experts.{eid}");
            r.upload_at(d_ex_w1, slot * w1_stride, load_bytes(&format!("{pfx}.w1.weight"))?)?;
            r.upload_at(d_ex_s1, slot * s1_stride, load_bytes(&format!("{pfx}.w1.scale"))?)?;
            r.upload_at(d_ex_w3, slot * w1_stride, load_bytes(&format!("{pfx}.w3.weight"))?)?;
            r.upload_at(d_ex_s3, slot * s1_stride, load_bytes(&format!("{pfx}.w3.scale"))?)?;
            r.upload_at(d_ex_w2, slot * w2_stride, load_bytes(&format!("{pfx}.w2.weight"))?)?;
            r.upload_at(d_ex_s2, slot * s2_stride, load_bytes(&format!("{pfx}.w2.scale"))?)?;
        }

        // (7) Fused 6-expert MXFP4 SwiGLU + Down
        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_w1).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_s1).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_w3).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_s3).gpu_va);
        push_u64(&mut p, r.dev.buf(d_moe_h).gpu_va);
        push_u64(&mut p, r.dev.buf(d_slot_eids).gpu_va);
        push_u32(&mut p, 2304);
        push_u32(&mut p, 5120);
        push_u32(&mut p, w1_stride as u32);
        push_u32(&mut p, s1_stride as u32);
        push_f32(&mut p, 10.0);
        push_f32(&mut p, -10.0);
        gpu_us += r.run_k(va_moe_sw, &k_moe_sw, 2304 / 4, 6, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_moe_h).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_w2).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ex_s2).gpu_va);
        push_u64(&mut p, r.dev.buf(d_moe_out).gpu_va);
        push_u64(&mut p, r.dev.buf(d_slot_eids).gpu_va);
        push_u64(&mut p, r.dev.buf(d_rw).gpu_va);
        push_u32(&mut p, 5120);
        push_u32(&mut p, 2304);
        push_u32(&mut p, w2_stride as u32);
        push_u32(&mut p, s2_stride as u32);
        push_u32(&mut p, 6);
        gpu_us += r.run_k(va_moe_dn, &k_moe_dn, 5120 / 4, 1, 1, &p)?;

        // (8) Shared expert FP8 (w1, w3, SwiGLU clamp, w2 with beta=1.0 directly into d_moe_out!)
        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w1_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w1_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_g).gpu_va);
        push_u32(&mut p, 2304);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 2304 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_norm_f16).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w3_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w3_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_u).gpu_va);
        push_u32(&mut p, 2304);
        push_u32(&mut p, 5120);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 0.0);
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 2304 / 4, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_sh_g).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_u).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_h).gpu_va);
        push_u32(&mut p, 2304);
        push_f32(&mut p, 10.0);
        push_f32(&mut p, -10.0);
        gpu_us += r.run_k(va_swiglu, &k_swiglu, (2304 + 255) / 256, 1, 1, &p)?;

        p.clear();
        push_u64(&mut p, r.dev.buf(d_sh_h).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w2_w).gpu_va);
        push_u64(&mut p, r.dev.buf(d_sh_w2_s).gpu_va);
        push_u64(&mut p, r.dev.buf(d_moe_out).gpu_va);
        push_u32(&mut p, 5120);
        push_u32(&mut p, 2304);
        push_f32(&mut p, 1.0);
        push_f32(&mut p, 1.0); // beta=1.0 adds shared_out directly into routed_out!
        gpu_us += r.run_k(va_fp8_m1, &k_fp8_m1, 5120 / 4, 1, 1, &p)?;

        // (9) Final hc_post -> d_hc_x
        p.clear();
        push_u64(&mut p, r.dev.buf(d_moe_out).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_x2).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_post).gpu_va);
        push_u64(&mut p, r.dev.buf(d_ffn_comb).gpu_va);
        push_u64(&mut p, r.dev.buf(d_hc_x).gpu_va);
        push_u32(&mut p, 5120);
        gpu_us += r.run_k(va_hcpost, &k_hcpost, 5120 / 256, 1, 1, &p)?;

        // Download GPU outputs for full comparison
        let mut b_out = vec![0u8; 4 * 5120 * 4];
        let mut b_attn = vec![0u8; 5120 * 4];
        let mut b_fpre = vec![0u8; 16];
        r.download(d_hc_x, &mut b_out)?;
        r.download(d_attn_out, &mut b_attn)?;
        r.download(d_ffn_pre, &mut b_fpre)?;
        let gpu_out = bytes_to_f32(&b_out);
        let gpu_attn = bytes_to_f32(&b_attn);
        let gpu_fpre = bytes_to_f32(&b_fpre);

        // --- Exact CPU FP32 reference for this token ---
        let (c_apre, c_apost, c_acomb) = cpu_hc_mixes(&x_hc, &hc_attn_fn_cpu, &hc_attn_sc_cpu, &hc_attn_bs_cpu, 1e-20, 1e-6, 20);
        let mut c_xin = vec![0.0f32; 5120];
        for d in 0..5120 {
            c_xin[d] = (0..4).map(|c| pre_in[c] * x_hc[c * 5120 + d]).sum();
        }
        let c_anorm = cpu_rmsnorm(&c_xin, &attn_norm_cpu, 1e-20);
        let c_qr = cpu_rmsnorm(&cpu_matvec(&c_anorm, &wqa_cpu, 1280, 5120), &q_norm_cpu, 1e-20);
        let mut c_q = cpu_matvec(&c_qr, &wqb_cpu, 32768, 1280);
        cpu_rope_inplace(&mut c_q, 64, 512, &cos_sin, pos, false);
        let mut c_kv = cpu_rmsnorm(&cpu_matvec(&c_anorm, &wkv_cpu, 512, 5120), &kv_norm_cpu, 1e-20);
        cpu_rope_inplace(&mut c_kv, 1, 512, &cos_sin, pos, false);
        cpu_kv_cache[(pos % 128) * 512..(pos % 128 + 1) * 512].copy_from_slice(&c_kv);

        // Exact CPU sparse_attn over slots 0..=pos
        let mut c_o = vec![0.0f32; 64 * 512];
        let scale = 512.0f64.powf(-0.5);
        for h in 0..64 {
            let mut scores = vec![0.0f64; pos + 1];
            let mut mmax = -1e30f64;
            for s in 0..=pos {
                let mut dot = 0.0f64;
                for d in 0..512 {
                    dot += (c_q[h * 512 + d] as f64) * (cpu_kv_cache[s * 512 + d] as f64);
                }
                let sc = dot * scale;
                if sc > mmax { mmax = sc; }
                scores[s] = sc;
            }
            let mut lsum = ((sink_cpu[h] as f64) - mmax).exp();
            let mut acc = vec![0.0f64; 512];
            for s in 0..=pos {
                let p = (scores[s] - mmax).exp();
                lsum += p;
                for d in 0..512 {
                    acc[d] += p * (cpu_kv_cache[s * 512 + d] as f64);
                }
            }
            for d in 0..512 {
                c_o[h * 512 + d] = (acc[d] / lsum) as f32;
            }
        }
        cpu_rope_inplace(&mut c_o, 64, 512, &cos_sin, pos, true);
        let mut c_olora = vec![0.0f32; 8192];
        for g in 0..8 {
            let sub = cpu_matvec(&c_o[g * 4096..(g + 1) * 4096], &woa_cpu[g * 1024 * 4096..(g + 1) * 1024 * 4096], 1024, 4096);
            c_olora[g * 1024..(g + 1) * 1024].copy_from_slice(&sub);
        }
        let c_aout = cpu_matvec(&c_olora, &wob_cpu, 5120, 8192);
        let mut c_x2 = vec![0.0f32; 4 * 5120];
        for c in 0..4 {
            for d in 0..5120 {
                let mut v = c_apost[c] * c_aout[d];
                for k in 0..4 {
                    v += c_acomb[k * 4 + c] * x_hc[k * 5120 + d];
                }
                c_x2[c * 5120 + d] = v;
            }
        }

        let (c_fpre, c_fpost, c_fcomb) = cpu_hc_mixes(&c_x2, &hc_ffn_fn_cpu, &hc_ffn_sc_cpu, &hc_ffn_bs_cpu, 1e-20, 1e-6, 20);
        let mut c_fin = vec![0.0f32; 5120];
        for d in 0..5120 {
            c_fin[d] = (0..4).map(|c| c_apre[c] * c_x2[c * 5120 + d]).sum();
        }
        let c_fnorm = cpu_rmsnorm(&c_fin, &ffn_norm_cpu, 1e-20);
        let c_logits = cpu_matvec(&c_fnorm, &gate_w_cpu, 384, 5120);
        let (c_eids, c_rw) = cpu_moe_gate_topk(&c_logits, &gate_b_cpu, 6, 1.0, 1.5);

        let mut c_moe = vec![0.0f32; 5120];
        for (&eid, &rw) in c_eids.iter().zip(c_rw.iter()) {
            let pfx = format!("layers.0.ffn.experts.{eid}");
            let ew1 = dequant_mxfp4(load_bytes(&format!("{pfx}.w1.weight"))?, load_bytes(&format!("{pfx}.w1.scale"))?, 2304, 5120);
            let ew3 = dequant_mxfp4(load_bytes(&format!("{pfx}.w3.weight"))?, load_bytes(&format!("{pfx}.w3.scale"))?, 2304, 5120);
            let ew2 = dequant_mxfp4(load_bytes(&format!("{pfx}.w2.weight"))?, load_bytes(&format!("{pfx}.w2.scale"))?, 5120, 2304);
            let g = cpu_matvec(&c_fnorm, &ew1, 2304, 5120);
            let u = cpu_matvec(&c_fnorm, &ew3, 2304, 5120);
            let h: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| {
                let gc = gv.min(10.0);
                let uc = uv.clamp(-10.0, 10.0);
                (gc / (1.0 + (-gc).exp())) * uc
            }).collect();
            let y = cpu_matvec(&h, &ew2, 5120, 2304);
            for d in 0..5120 {
                c_moe[d] += rw * y[d];
            }
        }
        let sg = cpu_matvec(&c_fnorm, &sh_w1_cpu, 2304, 5120);
        let su = cpu_matvec(&c_fnorm, &sh_w3_cpu, 2304, 5120);
        let sh: Vec<f32> = sg.iter().zip(su.iter()).map(|(&gv, &uv)| {
            let gc = gv.min(10.0);
            let uc = uv.clamp(-10.0, 10.0);
            (gc / (1.0 + (-gc).exp())) * uc
        }).collect();
        let sy = cpu_matvec(&sh, &sh_w2_cpu, 5120, 2304);
        for d in 0..5120 {
            c_moe[d] += sy[d];
        }
        let mut c_out = vec![0.0f32; 4 * 5120];
        for c in 0..4 {
            for d in 0..5120 {
                let mut v = c_fpost[c] * c_moe[d];
                for k in 0..4 {
                    v += c_fcomb[k * 4 + c] * c_x2[k * 5120 + d];
                }
                c_out[c * 5120 + d] = v;
            }
        }

        let (cos_a, rms_a, max_a) = cosine_and_rms_rel(&gpu_attn, &c_aout);
        let (cos_o, rms_o, max_o) = cosine_and_rms_rel(&gpu_out, &c_out);
        let fpre_err = gpu_fpre.iter().zip(c_fpre.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rw_err = gpu_rw.iter().zip(c_rw.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);

        println!(
            "  [POS={pos} TOK={tok_id:<5}] GPU={gpu_us:6.1} us (1xV100S full-width) | eids_match={} ({gpu_eids:?}) rw_err={rw_err:.2e} | attn cos={cos_a:.6} rms_rel={rms_a:.2e} | OUT[4x5120] cos={cos_o:.6} rms_rel={rms_o:.2e} max_abs={max_o:.2e} fpre_err={fpre_err:.2e}",
            gpu_eids == c_eids
        );
        if gpu_eids != c_eids || cos_o < 0.9999 || rms_o > 5e-3 || max_a.is_nan() || max_o.is_nan() {
            return Err(format!(
                "REAL Layer 0 FAIL at pos={pos}: eids gpu={gpu_eids:?} cpu={c_eids:?}, cos_o={cos_o:.6}, rms_o={rms_o:e}"
            ));
        }

        // On last token (pos==2), also benchmark ONE single zero-sync `launch_batch` of ALL 30 Layer 0 kernels
        // with concurrent GigaThread scheduling on independent ops (`wq_a+wkv`, 8x `wo_a`, `MoE+shared w1/w3`)!
        if pos == 2 {
            let mk = |va: u64, k: &GeneratedKernel, gx: u32, gy: u16, p: Vec<u8>, wb: bool| (va, k.clone(), gx, gy, p, wb);
            let mut specs: Vec<(u64, GeneratedKernel, u32, u16, Vec<u8>, bool)> = Vec::new();
            let mut pb = Vec::new();
            // 1. hc_mixes (attn) + hc_pre (concurrent!)
            push_u64(&mut pb, r.dev.buf(d_hc_x).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_hc_attn_fn).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_hc_attn_sc).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_hc_attn_bs).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_attn_pre).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_attn_post).gpu_va);
            push_u64(&mut pb, r.dev.buf(d_attn_comb).gpu_va);
            push_u32(&mut pb, 20480); push_f32(&mut pb, 1.0 / 20480.0); push_f32(&mut pb, 1e-20); push_f32(&mut pb, 1e-6); push_u32(&mut pb, 20);
            specs.push(mk(va_hcmix, &k_hcmix, 1, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_hc_x).gpu_va); push_u64(&mut pb, r.dev.buf(d_pre_in).gpu_va); push_u64(&mut pb, r.dev.buf(d_sub_f32).gpu_va); push_u32(&mut pb, 5120);
            specs.push(mk(va_hcpre, &k_hcpre, 5120 / 256, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_sub_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_attn_norm).gpu_va); push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0 / 5120.0); push_f32(&mut pb, 1e-20);
            specs.push(mk(va_rms_f32, &k_rms_f32, 1, 1, pb.clone(), true));

            // wq_a + wkv concurrent!
            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_wqa_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_wqa_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_qr_f32).gpu_va); push_u32(&mut pb, 1280); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 1280 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_wkv_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_wkv_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_kv_f32).gpu_va); push_u32(&mut pb, 512); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 512 / 4, 1, pb.clone(), false));

            // q_norm + kv_norm concurrent!
            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_qr_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_q_norm).gpu_va); push_u64(&mut pb, r.dev.buf(d_qr_f16).gpu_va); push_u32(&mut pb, 1280); push_f32(&mut pb, 1.0 / 1280.0); push_f32(&mut pb, 1e-20);
            specs.push(mk(va_rms_f32, &k_rms_f32, 1, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_kv_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_kv_norm).gpu_va); push_u64(&mut pb, kv_slot_va); push_u32(&mut pb, 512); push_f32(&mut pb, 1.0 / 512.0); push_f32(&mut pb, 1e-20);
            specs.push(mk(va_rms_f32, &k_rms_f32, 1, 1, pb.clone(), false));

            // wq_b + RoPE(KV) concurrent!
            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_qr_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_wqb_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_wqb_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_q_f32).gpu_va); push_u32(&mut pb, 32768); push_u32(&mut pb, 1280); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 32768 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, kv_slot_va); push_u64(&mut pb, r.dev.buf(d_cos_sin).gpu_va); push_u64(&mut pb, r.dev.buf(d_pos).gpu_va); push_u32(&mut pb, 1); push_u32(&mut pb, 512); push_u32(&mut pb, 0);
            specs.push(mk(va_rope, &k_rope, 1, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_q_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_q_f16).gpu_va); push_u32(&mut pb, 32768);
            specs.push(mk(va_f32_f16, &k_f32_f16, (32768 / 2) / 256, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_q_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_cos_sin).gpu_va); push_u64(&mut pb, r.dev.buf(d_pos).gpu_va); push_u32(&mut pb, 64); push_u32(&mut pb, 512); push_u32(&mut pb, 0);
            specs.push(mk(va_rope, &k_rope, 1, 64 / 8, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_q_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_kv_cache).gpu_va); push_u64(&mut pb, r.dev.buf(d_o_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_sink).gpu_va); push_u64(&mut pb, r.dev.buf(d_topk).gpu_va); push_u64(&mut pb, 0); push_u32(&mut pb, 64); push_u32(&mut pb, 8); push_f32(&mut pb, 512.0f32.powf(-0.5)); push_u32(&mut pb, 1); push_u32(&mut pb, 128); push_u32(&mut pb, 0x7FFF_FFFF); push_u64(&mut pb, 0);
            specs.push(mk(va_mla_dir, &k_mla_dir, 1, 64 / 8, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_o_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_cos_sin).gpu_va); push_u64(&mut pb, r.dev.buf(d_pos).gpu_va); push_u32(&mut pb, 64); push_u32(&mut pb, 512); push_u32(&mut pb, 1);
            specs.push(mk(va_rope, &k_rope, 1, 64 / 8, pb.clone(), true));

            // All 8 wo_a groups concurrent!
            for g in 0..8u64 {
                pb.clear();
                push_u64(&mut pb, r.dev.buf(d_o_f16).gpu_va + g * 4096 * 2); push_u64(&mut pb, r.dev.buf(d_woa_w).gpu_va + g * 1024 * 4096); push_u64(&mut pb, r.dev.buf(d_woa_s).gpu_va + g * 32 * 128); push_u64(&mut pb, r.dev.buf(d_olora_f32).gpu_va + g * 1024 * 4); push_u32(&mut pb, 1024); push_u32(&mut pb, 4096); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
                specs.push(mk(va_fp8_m1, &k_fp8_m1, 1024 / 4, 1, pb.clone(), g == 0));
            }

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_olora_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_olora_f16).gpu_va); push_u32(&mut pb, 8192);
            specs.push(mk(va_f32_f16, &k_f32_f16, (8192 / 2) / 256, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_olora_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_wob_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_wob_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_attn_out).gpu_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 8192); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 5120 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_attn_out).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_x).gpu_va); push_u64(&mut pb, r.dev.buf(d_attn_post).gpu_va); push_u64(&mut pb, r.dev.buf(d_attn_comb).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_x2).gpu_va); push_u32(&mut pb, 5120);
            specs.push(mk(va_hcpost, &k_hcpost, 5120 / 256, 1, pb.clone(), true));

            // FFN hc_mixes + hc_pre concurrent!
            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_hc_x2).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_ffn_fn).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_ffn_sc).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_ffn_bs).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_pre).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_post).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_comb).gpu_va); push_u32(&mut pb, 20480); push_f32(&mut pb, 1.0 / 20480.0); push_f32(&mut pb, 1e-20); push_f32(&mut pb, 1e-6); push_u32(&mut pb, 20);
            specs.push(mk(va_hcmix, &k_hcmix, 1, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_hc_x2).gpu_va); push_u64(&mut pb, r.dev.buf(d_attn_pre).gpu_va); push_u64(&mut pb, r.dev.buf(d_sub_f32).gpu_va); push_u32(&mut pb, 5120);
            specs.push(mk(va_hcpre, &k_hcpre, 5120 / 256, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_sub_f32).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_norm).gpu_va); push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0 / 5120.0); push_f32(&mut pb, 1e-20);
            specs.push(mk(va_rms_f32, &k_rms_f32, 1, 1, pb.clone(), true));

            // gate + shared w1 + shared w3 + 6-exp MoE SwiGLU ALL CONCURRENT (when experts resident in VRAM)!
            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_gate_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_logits).gpu_va); push_u32(&mut pb, 384); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_bf16_m1, &k_bf16_m1, 384 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w1_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w1_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_g).gpu_va); push_u32(&mut pb, 2304); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 2304 / 4, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w3_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w3_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_u).gpu_va); push_u32(&mut pb, 2304); push_u32(&mut pb, 5120); push_f32(&mut pb, 1.0); push_f32(&mut pb, 0.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 2304 / 4, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_logits).gpu_va); push_u64(&mut pb, r.dev.buf(d_gate_b).gpu_va); push_u64(&mut pb, r.dev.buf(d_eids).gpu_va); push_u64(&mut pb, r.dev.buf(d_rw).gpu_va); push_u32(&mut pb, 384); push_u32(&mut pb, 6); push_f32(&mut pb, 1.0); push_f32(&mut pb, 1.5);
            specs.push(mk(va_gate_tk, &k_gate_tk, 1, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_sh_g).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_u).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_h).gpu_va); push_u32(&mut pb, 2304); push_f32(&mut pb, 10.0); push_f32(&mut pb, -10.0);
            specs.push(mk(va_swiglu, &k_swiglu, (2304 + 255) / 256, 1, pb.clone(), false));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_norm_f16).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_w1).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_s1).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_w3).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_s3).gpu_va); push_u64(&mut pb, r.dev.buf(d_moe_h).gpu_va); push_u64(&mut pb, r.dev.buf(d_slot_eids).gpu_va); push_u32(&mut pb, 2304); push_u32(&mut pb, 5120); push_u32(&mut pb, w1_stride as u32); push_u32(&mut pb, s1_stride as u32); push_f32(&mut pb, 10.0); push_f32(&mut pb, -10.0);
            specs.push(mk(va_moe_sw, &k_moe_sw, 2304 / 4, 6, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_moe_h).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_w2).gpu_va); push_u64(&mut pb, r.dev.buf(d_ex_s2).gpu_va); push_u64(&mut pb, r.dev.buf(d_moe_out).gpu_va); push_u64(&mut pb, r.dev.buf(d_slot_eids).gpu_va); push_u64(&mut pb, r.dev.buf(d_rw).gpu_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 2304); push_u32(&mut pb, w2_stride as u32); push_u32(&mut pb, s2_stride as u32); push_u32(&mut pb, 6);
            specs.push(mk(va_moe_dn, &k_moe_dn, 5120 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_sh_h).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w2_w).gpu_va); push_u64(&mut pb, r.dev.buf(d_sh_w2_s).gpu_va); push_u64(&mut pb, r.dev.buf(d_moe_out).gpu_va); push_u32(&mut pb, 5120); push_u32(&mut pb, 2304); push_f32(&mut pb, 1.0); push_f32(&mut pb, 1.0);
            specs.push(mk(va_fp8_m1, &k_fp8_m1, 5120 / 4, 1, pb.clone(), true));

            pb.clear();
            push_u64(&mut pb, r.dev.buf(d_moe_out).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_x2).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_post).gpu_va); push_u64(&mut pb, r.dev.buf(d_ffn_comb).gpu_va); push_u64(&mut pb, r.dev.buf(d_hc_x).gpu_va); push_u32(&mut pb, 5120);
            specs.push(mk(va_hcpost, &k_hcpost, 5120 / 256, 1, pb.clone(), true));

            let ops: Vec<BatchOp<'_>> = specs.iter().map(|(va, k, gx, gy, p, wb)| BatchOp {
                prog_va: *va,
                const2_va: None,
                regs: k.regs,
                barriers: k.barriers,
                smem_bytes: k.smem_bytes,
                slm_bytes: 0,
                grid: (*gx, *gy, 1),
                block: (k.block_x, 1, 1),
                params: p,
                wait_before: *wb,
            }).collect();

            // Re-upload initial x_hc and run ONE zero-sync CommandBatch!
            r.upload(d_hc_x, f32_as_bytes(&x_hc))?;
            let batch_us = (r.dev.launch_batch(&ops)? as f64) / 1e3;
            let mut b_bat = vec![0u8; 4 * 5120 * 4];
            r.download(d_hc_x, &mut b_bat)?;
            let bat_out = bytes_to_f32(&b_bat);
            let max_diff_sync_vs_batch = bat_out.iter().zip(gpu_out.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);

            // Timed warm average over 20 full-layer CommandBatch runs
            let mut sum_us = 0.0;
            for _ in 0..20 {
                r.upload(d_hc_x, f32_as_bytes(&x_hc))?;
                sum_us += (r.dev.launch_batch(&ops)? as f64) / 1e3;
            }
            println!(
                "  [COMMAND-BATCH 1xV100S FULL-WIDTH] 30 kernels in 1 doorbell: {:.1} us (avg20={:.1} us vs sync {:.1} us, batch_vs_sync_diff={:.2e})",
                batch_us, sum_us / 20.0, gpu_us, max_diff_sync_vs_batch
            );
            if max_diff_sync_vs_batch > 1e-5 {
                return Err(format!("CommandBatch mismatch vs sync: {max_diff_sync_vs_batch:e}"));
            }
        }
    }

    println!("\n=== REAL DeepSeek-V4.1-Flash-1214 LAYER 0 END-TO-END PARITY PASSED (cos >= 0.9999, 6/6 EXACT EXPERTS)! ===");
    Ok(())
}
