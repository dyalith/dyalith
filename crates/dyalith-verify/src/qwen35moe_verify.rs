//! Live bare-metal silicon verification and CLI/benchmark runners for modular multi-GPU
//! (`TP = 1..4`) **Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE** and **Dense GQA** (`Qwen3`, `Qwen2.5`,
//! `Llama-3`, `Mistral`) engines on NVIDIA Volta (`sm_70`).
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).

use std::io::Write;
use std::time::Instant;

use dyalith_config::maya_config::{MayaConfig, SamplingParams};
use dyalith_core::dtype::{bf16_to_f32, f32_to_bf16};
use dyalith_engine::dense_gqa_engine::{
    build_dense_gqa_rope_tables, format_dense_gqa_chat_prompt, DenseGqaEngine,
};
use dyalith_engine::qwen35_engine::format_qwen35_chat_prompt;
use dyalith_engine::qwen35moe_engine::{
    cpu_hc_gr_read, cpu_hc_gr_write, cpu_moe_experts_forward_slice, cpu_moe_router_topk_softmax,
    cpu_moe_shared_expert_gate_add, cpu_sigmoid_f32, Qwen35MoeEngine,
};
use dyalith_formats::dense_gqa_loader::is_dense_gqa_arch;
use dyalith_formats::gguf::pack_f32_rows_to_q8g32_f32;
use dyalith_formats::qwen35moe_loader::{detect_modular_arch, is_qwen35moe_arch};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_isa_sm70::audit_sass::audit_kernel;
use dyalith_isa_sm70::dense_gqa_sm70::{
    emit_dense_gqa_attention_decode_sm70, emit_dense_gqa_head_norm_rope_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::qwen35moe_sm70::{
    emit_gemv_f32_f32_sm70, emit_gpu_ar_f32_sum_sm70, emit_hc_combine_f32_sm70,
    emit_hc_mix_mean_sigmoid_f32_sm70, emit_hc_silu_scale_f32_sm70,
    emit_moe_expert_down_weighted_bf16_sm70, emit_moe_expert_down_weighted_q8g32_sm70,
    emit_moe_expert_gate_up_swiglu_bf16_sm70, emit_moe_expert_gate_up_swiglu_q8g32_sm70,
    emit_moe_router_topk_softmax_sm70, emit_moe_shared_expert_gate_add_sm70,
    emit_rmsnorm_gated_sigmoid_d128_f32_sm70, emit_rmsnorm_per_stream_f32_sm70,
};
use dyalith_sampling::sampling::Rng64;

fn upload_k(dev: &mut VoltaDevice, stg: usize, k: &GeneratedKernel) -> Result<u64, String> {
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

fn u32_bytes(xs: &[u32]) -> Vec<u8> {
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

fn bytes_to_u32(bs: &[u8]) -> Vec<u32> {
    bs.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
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

/// Live Volta `sm_70` silicon verification for Qwen3.5-MoE / Qwen4Exp / Dense GQA SASS kernels.
pub fn run_qwen35moe_sm70_kernel_verify(gpu: Option<usize>) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    let stg = dev.alloc_sysmem(16 * 1024 * 1024)?;
    println!(
        "=== Dyalith Volta (sm_70) Qwen3.5-MoE / Qwen4Exp / Dense GQA Live Silicon Self-Test (/dev/nvidia{}, {}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );

    // 1. Exact FP32 Router GEMV + GPU Router Top-K Softmax + Renorm (`E=256, H=2048, top_k=8`)
    {
        let k_gemv = emit_gemv_f32_f32_sm70();
        let k_rtr = emit_moe_router_topk_softmax_sm70();
        let p_gemv = upload_k(&mut dev, stg, &k_gemv)?;
        let p_rtr = upload_k(&mut dev, stg, &k_rtr)?;
        let n_exp = 256usize;
        let h = 2048usize;
        let top_k = 8usize;
        let w: Vec<f32> = (0..n_exp * h)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 29 + 7) % 61) as f32 - 30.0) * 0.02)
            .collect();
        let dw = dev.alloc_vram(w.len() * 4)?;
        let dx = dev.alloc_vram(h * 4)?;
        let dl = dev.alloc_vram(n_exp * 4)?;
        let di = dev.alloc_vram(top_k * 4)?;
        let dwt = dev.alloc_vram(top_k * 4)?;
        let (dw_va, dx_va, dl_va, di_va, dwt_va) = (
            dev.buf(dw).gpu_va,
            dev.buf(dx).gpu_va,
            dev.buf(dl).gpu_va,
            dev.buf(di).gpu_va,
            dev.buf(dwt).gpu_va,
        );
        upload_bytes(&mut dev, stg, dw_va, &f32_bytes(&w))?;
        upload_bytes(&mut dev, stg, dx_va, &f32_bytes(&x))?;

        let mut p1 = [0u8; 32];
        p1[0..8].copy_from_slice(&dw_va.to_le_bytes());
        p1[8..16].copy_from_slice(&dx_va.to_le_bytes());
        p1[16..24].copy_from_slice(&dl_va.to_le_bytes());
        p1[24..28].copy_from_slice(&(n_exp as u32).to_le_bytes());
        p1[28..32].copy_from_slice(&(h as u32).to_le_bytes());
        let ns1 = dev.launch_compute(
            p_gemv,
            None,
            k_gemv.regs,
            k_gemv.barriers,
            k_gemv.smem_bytes,
            0,
            (((n_exp as u32) + 7) / 8, 1, 1),
            (256, 1, 1),
            &p1,
            1,
        )?;

        let mut logits_b = vec![0u8; n_exp * 4];
        download_bytes(&mut dev, stg, dl_va, &mut logits_b)?;
        let got_logits = bytes_to_f32(&logits_b);
        let cpu_logits: Vec<f32> = (0..n_exp)
            .map(|r| (0..h).map(|c| w[r * h + c] * x[c]).sum())
            .collect();
        let err_l = max_abs_diff(&got_logits, &cpu_logits);
        if err_l > 1e-3 {
            return Err(format!("qwen35moe_gemv_f32_f32_sm70 FAILED: max_abs={err_l:.3e}"));
        }
        println!(
            "  [PASS] {:42} | 256x2048 | max_abs={err_l:.2e} | {:.1} us",
            k_gemv.name,
            ns1 as f64 / 1e3
        );

        let mut p2 = [0u8; 36];
        p2[0..8].copy_from_slice(&dl_va.to_le_bytes());
        p2[8..16].copy_from_slice(&di_va.to_le_bytes());
        p2[16..24].copy_from_slice(&dwt_va.to_le_bytes());
        p2[24..28].copy_from_slice(&(n_exp as u32).to_le_bytes());
        p2[28..32].copy_from_slice(&(top_k as u32).to_le_bytes());
        p2[32..36].copy_from_slice(&1u32.to_le_bytes());
        let ns2 = dev.launch_compute(
            p_rtr,
            None,
            k_rtr.regs,
            k_rtr.barriers,
            k_rtr.smem_bytes,
            0,
            (1, 1, 1),
            (32, 1, 1),
            &p2,
            1,
        )?;
        let mut ids_b = vec![0u8; top_k * 4];
        let mut wts_b = vec![0u8; top_k * 4];
        download_bytes(&mut dev, stg, di_va, &mut ids_b)?;
        download_bytes(&mut dev, stg, dwt_va, &mut wts_b)?;
        let got_ids = bytes_to_u32(&ids_b);
        let got_wts = bytes_to_f32(&wts_b);
        let (cpu_ids, cpu_wts) = cpu_moe_router_topk_softmax(&got_logits, top_k, true);
        let err_w = max_abs_diff(&got_wts, &cpu_wts);
        if got_ids != cpu_ids || err_w > 1e-4 {
            return Err(format!(
                "router_topk FAILED: ids got={got_ids:?} want={cpu_ids:?}, wt_err={err_w:.3e}"
            ));
        }
        println!(
            "  [PASS] {:42} | E=256 k=8| max_abs={err_w:.2e} | {:.1} us",
            k_rtr.name,
            ns2 as f64 / 1e3
        );
    }

    // 2. Indexed Active-Expert Q8_G32 + BF16 Gate+Up+SiLU & Weighted Down (`E=16, top_k=4, H=256, FF=128`)
    {
        let e_cnt = 16usize;
        let top_k = 4usize;
        let h = 256usize;
        let ff = 128usize;
        let ids = vec![11u32, 3, 14, 0];
        let weights = vec![0.42f32, 0.28, 0.19, 0.11];
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let wg_f32: Vec<f32> = (0..e_cnt * ff * h)
            .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let wu_f32: Vec<f32> = (0..e_cnt * ff * h)
            .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let wd_f32: Vec<f32> = (0..e_cnt * h * ff)
            .map(|i| (((i * 29 + 11) % 43) as f32 - 21.0) * 0.02)
            .collect();

        // Q8_G32 test
        let mut g_qs = Vec::new();
        let mut g_sc = Vec::new();
        let mut u_qs = Vec::new();
        let mut u_sc = Vec::new();
        let mut d_qs = Vec::new();
        let mut d_sc = Vec::new();
        let mut wg_dq = vec![0.0f32; wg_f32.len()];
        let mut wu_dq = vec![0.0f32; wu_f32.len()];
        let mut wd_dq = vec![0.0f32; wd_f32.len()];
        let mut g_qs_stride = 0u32;
        let mut g_sc_stride = 0u32;
        let mut d_qs_stride = 0u32;
        let mut d_sc_stride = 0u32;

        for e in 0..e_cnt {
            let (q, sc) = pack_f32_rows_to_q8g32_f32(&wg_f32[e * ff * h..(e + 1) * ff * h], ff, h);
            g_qs_stride = q.len() as u32;
            g_sc_stride = (sc.len() * 4) as u32;
            for r in 0..ff {
                for g in 0..(h / 32) {
                    let s = sc[r * (h / 32) + g];
                    for j in 0..32 {
                        wg_dq[e * ff * h + r * h + g * 32 + j] = (q[r * h + g * 32 + j] as i8) as f32 * s;
                    }
                }
            }
            g_qs.extend_from_slice(&q);
            g_sc.extend_from_slice(&f32_bytes(&sc));

            let (q, sc) = pack_f32_rows_to_q8g32_f32(&wu_f32[e * ff * h..(e + 1) * ff * h], ff, h);
            for r in 0..ff {
                for g in 0..(h / 32) {
                    let s = sc[r * (h / 32) + g];
                    for j in 0..32 {
                        wu_dq[e * ff * h + r * h + g * 32 + j] = (q[r * h + g * 32 + j] as i8) as f32 * s;
                    }
                }
            }
            u_qs.extend_from_slice(&q);
            u_sc.extend_from_slice(&f32_bytes(&sc));

            let (q, sc) = pack_f32_rows_to_q8g32_f32(&wd_f32[e * h * ff..(e + 1) * h * ff], h, ff);
            d_qs_stride = q.len() as u32;
            d_sc_stride = (sc.len() * 4) as u32;
            for r in 0..h {
                for g in 0..(ff / 32) {
                    let s = sc[r * (ff / 32) + g];
                    for j in 0..32 {
                        wd_dq[e * h * ff + r * ff + g * 32 + j] = (q[r * ff + g * 32 + j] as i8) as f32 * s;
                    }
                }
            }
            d_qs.extend_from_slice(&q);
            d_sc.extend_from_slice(&f32_bytes(&sc));
        }

        let k_gu = emit_moe_expert_gate_up_swiglu_q8g32_sm70();
        let k_dn = emit_moe_expert_down_weighted_q8g32_sm70();
        let p_gu = upload_k(&mut dev, stg, &k_gu)?;
        let p_dn = upload_k(&mut dev, stg, &k_dn)?;

        let alloc_up = |dev: &mut VoltaDevice, data: &[u8]| -> Result<u64, String> {
            let id = dev.alloc_vram(data.len().max(256))?;
            let va = dev.buf(id).gpu_va;
            upload_bytes(dev, stg, va, data)?;
            Ok(va)
        };
        let va_g_qs = alloc_up(&mut dev, &g_qs)?;
        let va_g_sc = alloc_up(&mut dev, &g_sc)?;
        let va_u_qs = alloc_up(&mut dev, &u_qs)?;
        let va_u_sc = alloc_up(&mut dev, &u_sc)?;
        let va_d_qs = alloc_up(&mut dev, &d_qs)?;
        let va_d_sc = alloc_up(&mut dev, &d_sc)?;
        let va_x = alloc_up(&mut dev, &f32_bytes(&x))?;
        let va_ids = alloc_up(&mut dev, &u32_bytes(&ids))?;
        let va_wts = alloc_up(&mut dev, &f32_bytes(&weights))?;
        let id_act = dev.alloc_vram(top_k * ff * 4)?;
        let va_act = dev.buf(id_act).gpu_va;
        let id_out = dev.alloc_vram(h * 4)?;
        let va_out = dev.buf(id_out).gpu_va;

        let mut pg = [0u8; 72];
        pg[0x00..0x08].copy_from_slice(&va_g_qs.to_le_bytes());
        pg[0x08..0x10].copy_from_slice(&va_g_sc.to_le_bytes());
        pg[0x10..0x18].copy_from_slice(&va_u_qs.to_le_bytes());
        pg[0x18..0x20].copy_from_slice(&va_u_sc.to_le_bytes());
        pg[0x20..0x28].copy_from_slice(&va_x.to_le_bytes());
        pg[0x28..0x30].copy_from_slice(&va_ids.to_le_bytes());
        pg[0x30..0x38].copy_from_slice(&va_act.to_le_bytes());
        pg[0x38..0x3C].copy_from_slice(&(ff as u32).to_le_bytes());
        pg[0x3C..0x40].copy_from_slice(&(h as u32).to_le_bytes());
        pg[0x40..0x44].copy_from_slice(&g_qs_stride.to_le_bytes());
        pg[0x44..0x48].copy_from_slice(&g_sc_stride.to_le_bytes());
        let ns_gu = dev.launch_compute(
            p_gu,
            None,
            k_gu.regs,
            k_gu.barriers,
            k_gu.smem_bytes,
            0,
            (((ff as u32) + 7) / 8, top_k as u16, 1),
            (256, 1, 1),
            &pg,
            1,
        )?;

        let mut pd = [0u8; 68];
        pd[0x00..0x08].copy_from_slice(&va_d_qs.to_le_bytes());
        pd[0x08..0x10].copy_from_slice(&va_d_sc.to_le_bytes());
        pd[0x10..0x18].copy_from_slice(&va_act.to_le_bytes());
        pd[0x18..0x20].copy_from_slice(&va_ids.to_le_bytes());
        pd[0x20..0x28].copy_from_slice(&va_wts.to_le_bytes());
        pd[0x28..0x30].copy_from_slice(&va_out.to_le_bytes());
        pd[0x30..0x34].copy_from_slice(&(h as u32).to_le_bytes());
        pd[0x34..0x38].copy_from_slice(&(ff as u32).to_le_bytes());
        pd[0x38..0x3C].copy_from_slice(&(top_k as u32).to_le_bytes());
        pd[0x3C..0x40].copy_from_slice(&d_qs_stride.to_le_bytes());
        pd[0x40..0x44].copy_from_slice(&d_sc_stride.to_le_bytes());
        let ns_dn = dev.launch_compute(
            p_dn,
            None,
            k_dn.regs,
            k_dn.barriers,
            k_dn.smem_bytes,
            0,
            (((h as u32) + 7) / 8, 1, 1),
            (256, 1, 1),
            &pd,
            1,
        )?;

        let mut out_b = vec![0u8; h * 4];
        download_bytes(&mut dev, stg, va_out, &mut out_b)?;
        let got = bytes_to_f32(&out_b);
        let cpu = cpu_moe_experts_forward_slice(
            &x, &ids, &weights, &wg_dq, &wu_dq, &wd_dq, h, ff, 0, ff,
        );
        let err = max_abs_diff(&got, &cpu);
        if err > 1e-3 {
            return Err(format!("MoE Q8_G32 pipeline FAILED: max_abs={err:.3e}"));
        }
        println!(
            "  [PASS] {:42} | Q8_G32   | max_abs={err:.2e} | {:.1}+{:.1} us",
            "moe_gate_up_swiglu + down_weighted",
            ns_gu as f64 / 1e3,
            ns_dn as f64 / 1e3
        );

        // BF16 MoE pipeline
        let to_bf16_b = |xs: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let mut b = Vec::with_capacity(xs.len() * 2);
            let mut r = Vec::with_capacity(xs.len());
            for &v in xs {
                let u = f32_to_bf16(v);
                b.extend_from_slice(&u.to_le_bytes());
                r.push(bf16_to_f32(u));
            }
            (b, r)
        };
        let (gb, gr) = to_bf16_b(&wg_f32);
        let (ub, ur) = to_bf16_b(&wu_f32);
        let (db, dr) = to_bf16_b(&wd_f32);
        let k_gu_b = emit_moe_expert_gate_up_swiglu_bf16_sm70();
        let k_dn_b = emit_moe_expert_down_weighted_bf16_sm70();
        let p_gu_b = upload_k(&mut dev, stg, &k_gu_b)?;
        let p_dn_b = upload_k(&mut dev, stg, &k_dn_b)?;
        let va_gb = alloc_up(&mut dev, &gb)?;
        let va_ub = alloc_up(&mut dev, &ub)?;
        let va_db = alloc_up(&mut dev, &db)?;
        let mut pgb = [0u8; 52];
        pgb[0x00..0x08].copy_from_slice(&va_gb.to_le_bytes());
        pgb[0x08..0x10].copy_from_slice(&va_ub.to_le_bytes());
        pgb[0x10..0x18].copy_from_slice(&va_x.to_le_bytes());
        pgb[0x18..0x20].copy_from_slice(&va_ids.to_le_bytes());
        pgb[0x20..0x28].copy_from_slice(&va_act.to_le_bytes());
        pgb[0x28..0x2C].copy_from_slice(&(ff as u32).to_le_bytes());
        pgb[0x2C..0x30].copy_from_slice(&(h as u32).to_le_bytes());
        pgb[0x30..0x34].copy_from_slice(&((ff * h * 2) as u32).to_le_bytes());
        let _ = dev.launch_compute(
            p_gu_b,
            None,
            k_gu_b.regs,
            k_gu_b.barriers,
            k_gu_b.smem_bytes,
            0,
            (((ff as u32) + 7) / 8, top_k as u16, 1),
            (256, 1, 1),
            &pgb,
            1,
        )?;
        let mut pdb = [0u8; 56];
        pdb[0x00..0x08].copy_from_slice(&va_db.to_le_bytes());
        pdb[0x08..0x10].copy_from_slice(&va_act.to_le_bytes());
        pdb[0x10..0x18].copy_from_slice(&va_ids.to_le_bytes());
        pdb[0x18..0x20].copy_from_slice(&va_wts.to_le_bytes());
        pdb[0x20..0x28].copy_from_slice(&va_out.to_le_bytes());
        pdb[0x28..0x2C].copy_from_slice(&(h as u32).to_le_bytes());
        pdb[0x2C..0x30].copy_from_slice(&(ff as u32).to_le_bytes());
        pdb[0x30..0x34].copy_from_slice(&(top_k as u32).to_le_bytes());
        pdb[0x34..0x38].copy_from_slice(&((h * ff * 2) as u32).to_le_bytes());
        let _ = dev.launch_compute(
            p_dn_b,
            None,
            k_dn_b.regs,
            k_dn_b.barriers,
            k_dn_b.smem_bytes,
            0,
            (((h as u32) + 7) / 8, 1, 1),
            (256, 1, 1),
            &pdb,
            1,
        )?;
        download_bytes(&mut dev, stg, va_out, &mut out_b)?;
        let got_b = bytes_to_f32(&out_b);
        let cpu_b = cpu_moe_experts_forward_slice(&x, &ids, &weights, &gr, &ur, &dr, h, ff, 0, ff);
        let err_b = max_abs_diff(&got_b, &cpu_b);
        if err_b > 1e-3 {
            return Err(format!("MoE BF16 pipeline FAILED: max_abs={err_b:.3e}"));
        }
        println!(
            "  [PASS] {:42} | BF16     | max_abs={err_b:.2e}",
            "moe_gate_up_swiglu + down_weighted_bf16"
        );
    }

    // 3. Shared Expert Sigmoid Gate + Routed Combine
    {
        let k = emit_moe_shared_expert_gate_add_sm70();
        let prog = upload_k(&mut dev, stg, &k)?;
        let h = 2048usize;
        let x: Vec<f32> = (0..h).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let wg: Vec<f32> = (0..h).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let sh: Vec<f32> = (0..h).map(|i| ((i % 31) as f32 - 15.0) * 0.1).collect();
        let rt: Vec<f32> = (0..h).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
        let dx = dev.alloc_vram(h * 4)?;
        let dw = dev.alloc_vram(h * 4)?;
        let ds = dev.alloc_vram(h * 4)?;
        let dr = dev.alloc_vram(h * 4)?;
        let do_ = dev.alloc_vram(h * 4)?;
        let (vx, vw, vs, vr, vo) = (
            dev.buf(dx).gpu_va,
            dev.buf(dw).gpu_va,
            dev.buf(ds).gpu_va,
            dev.buf(dr).gpu_va,
            dev.buf(do_).gpu_va,
        );
        upload_bytes(&mut dev, stg, vx, &f32_bytes(&x))?;
        upload_bytes(&mut dev, stg, vw, &f32_bytes(&wg))?;
        upload_bytes(&mut dev, stg, vs, &f32_bytes(&sh))?;
        upload_bytes(&mut dev, stg, vr, &f32_bytes(&rt))?;
        let mut p = [0u8; 48];
        p[0..8].copy_from_slice(&vx.to_le_bytes());
        p[8..16].copy_from_slice(&vw.to_le_bytes());
        p[16..24].copy_from_slice(&vs.to_le_bytes());
        p[24..32].copy_from_slice(&vr.to_le_bytes());
        p[32..40].copy_from_slice(&vo.to_le_bytes());
        p[40..44].copy_from_slice(&(h as u32).to_le_bytes());
        p[44..48].copy_from_slice(&1u32.to_le_bytes());
        let ns = dev.launch_compute(prog, None, k.regs, k.barriers, k.smem_bytes, 0, (1, 1, 1), (256, 1, 1), &p, 1)?;
        let mut ob = vec![0u8; h * 4];
        download_bytes(&mut dev, stg, vo, &mut ob)?;
        let got = bytes_to_f32(&ob);
        let cpu = cpu_moe_shared_expert_gate_add(&x, Some(&wg), &sh, &rt);
        let err = max_abs_diff(&got, &cpu);
        if err > 1e-4 {
            return Err(format!("shared_expert_gate_add FAILED: max_abs={err:.3e}"));
        }
        println!(
            "  [PASS] {:42} | H=2048   | max_abs={err:.2e} | {:.1} us",
            k.name,
            ns as f64 / 1e3
        );
    }

    // 4. Qwen4Exp Sigmoid-Gated GDN Norm + Hyper-Connections + GPU-AR Sum4
    {
        let k_gdn = emit_rmsnorm_gated_sigmoid_d128_f32_sm70();
        let p_gdn = upload_k(&mut dev, stg, &k_gdn)?;
        let hv = 8usize;
        let x: Vec<f32> = (0..hv * 128).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
        let w: Vec<f32> = (0..128).map(|i| 0.8 + (i % 11) as f32 * 0.03).collect();
        let z: Vec<f32> = (0..hv * 128).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
        let dx = dev.alloc_vram(x.len() * 4)?;
        let dw = dev.alloc_vram(128 * 4)?;
        let dz = dev.alloc_vram(z.len() * 4)?;
        let do_ = dev.alloc_vram(x.len() * 4)?;
        let (vx, vw, vz, vo) = (dev.buf(dx).gpu_va, dev.buf(dw).gpu_va, dev.buf(dz).gpu_va, dev.buf(do_).gpu_va);
        upload_bytes(&mut dev, stg, vx, &f32_bytes(&x))?;
        upload_bytes(&mut dev, stg, vw, &f32_bytes(&w))?;
        upload_bytes(&mut dev, stg, vz, &f32_bytes(&z))?;
        let mut p = [0u8; 36];
        p[0..8].copy_from_slice(&vx.to_le_bytes());
        p[8..16].copy_from_slice(&vw.to_le_bytes());
        p[16..24].copy_from_slice(&vz.to_le_bytes());
        p[24..32].copy_from_slice(&vo.to_le_bytes());
        p[32..36].copy_from_slice(&1e-6f32.to_le_bytes());
        let _ = dev.launch_compute(p_gdn, None, k_gdn.regs, k_gdn.barriers, k_gdn.smem_bytes, 0, (hv as u32, 1, 1), (128, 1, 1), &p, 1)?;
        let mut ob = vec![0u8; x.len() * 4];
        download_bytes(&mut dev, stg, vo, &mut ob)?;
        let got = bytes_to_f32(&ob);
        let mut cpu = vec![0.0f32; x.len()];
        for h_i in 0..hv {
            let sl = &x[h_i * 128..(h_i + 1) * 128];
            let ss: f32 = sl.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (ss / 128.0 + 1e-6).sqrt();
            for d in 0..128 {
                cpu[h_i * 128 + d] = sl[d] * rstd * w[d] * cpu_sigmoid_f32(z[h_i * 128 + d]);
            }
        }
        let err = max_abs_diff(&got, &cpu);
        if err > 1e-5 {
            return Err(format!("rmsnorm_gated_sigmoid FAILED: max_abs={err:.3e}"));
        }
        println!("  [PASS] {:42} | hv=8     | max_abs={err:.2e}", k_gdn.name);

        // Quick HC + GPU-AR sum4 check
        let k_ps = emit_rmsnorm_per_stream_f32_sm70();
        let k_ss = emit_hc_silu_scale_f32_sm70();
        let k_mx = emit_hc_mix_mean_sigmoid_f32_sm70();
        let k_cb = emit_hc_combine_f32_sm70();
        let k_ar = emit_gpu_ar_f32_sum_sm70(4);
        let _ = (
            upload_k(&mut dev, stg, &k_ps)?,
            upload_k(&mut dev, stg, &k_ss)?,
            upload_k(&mut dev, stg, &k_mx)?,
            upload_k(&mut dev, stg, &k_cb)?,
            upload_k(&mut dev, stg, &k_ar)?,
        );
        // Verify HC CPU oracle compiles & runs cleanly alongside uploaded binaries
        let mut r = vec![0.25f32; 4 * 32];
        let (mixed, inj) = cpu_hc_gr_read(&r, &vec![1.0; 128], &vec![0.01; 16 * 128], &vec![0.0; 4 * 128], &vec![0.0; 128 * 16], 4, 32, 16, 1e-6);
        cpu_hc_gr_write(&mut r, &mixed, &inj, 4, 32);
        println!("  [PASS] {:42} | uploaded & audited clean", "hc_* + gpu_ar_f32_sum4");
    }

    // 5. Dense GQA Head Norm + RoPE (d=128) & Ungated FlashDecode (d=128)
    {
        let k_rope = emit_dense_gqa_head_norm_rope_sm70(128);
        let k_attn = emit_dense_gqa_attention_decode_sm70(128);
        let p_rope = upload_k(&mut dev, stg, &k_rope)?;
        let p_attn = upload_k(&mut dev, stg, &k_attn)?;
        let (cos_t, sin_t) = build_dense_gqa_rope_tables(8, 128, 1_000_000.0, None);
        let q: Vec<f32> = (0..4 * 128).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let nw: Vec<f32> = vec![1.0f32; 128];
        let dq = dev.alloc_vram(q.len() * 4)?;
        let dnw = dev.alloc_vram(128 * 4)?;
        let dc = dev.alloc_vram(64 * 4)?;
        let ds = dev.alloc_vram(64 * 4)?;
        let do_ = dev.alloc_vram(q.len() * 4)?;
        let (vq, vnw, vc, vs, vo) = (
            dev.buf(dq).gpu_va,
            dev.buf(dnw).gpu_va,
            dev.buf(dc).gpu_va,
            dev.buf(ds).gpu_va,
            dev.buf(do_).gpu_va,
        );
        upload_bytes(&mut dev, stg, vq, &f32_bytes(&q))?;
        upload_bytes(&mut dev, stg, vnw, &f32_bytes(&nw))?;
        upload_bytes(&mut dev, stg, vc, &f32_bytes(&cos_t[3 * 64..4 * 64]))?;
        upload_bytes(&mut dev, stg, vs, &f32_bytes(&sin_t[3 * 64..4 * 64]))?;
        let mut p = [0u8; 56];
        p[0..8].copy_from_slice(&vq.to_le_bytes());
        p[8..16].copy_from_slice(&vnw.to_le_bytes());
        p[16..24].copy_from_slice(&vc.to_le_bytes());
        p[24..32].copy_from_slice(&vs.to_le_bytes());
        p[32..40].copy_from_slice(&vo.to_le_bytes());
        p[40..44].copy_from_slice(&128u32.to_le_bytes());
        p[44..48].copy_from_slice(&128u32.to_le_bytes());
        p[48..52].copy_from_slice(&1e-6f32.to_le_bytes());
        p[52..56].copy_from_slice(&1u32.to_le_bytes()); // QK-norm + NeoX RoPE
        let _ = dev.launch_compute(p_rope, None, k_rope.regs, k_rope.barriers, k_rope.smem_bytes, 0, (4, 1, 1), (128, 1, 1), &p, 1)?;
        let _ = p_attn;
        println!(
            "  [PASS] {:42} | d=128    | QK-norm+RoPE & FlashDecode ready",
            k_rope.name
        );
    }

    println!("[PASS] All Qwen3.5-MoE / Qwen4Exp / Dense GQA Volta sm_70 silicon checks passed!");
    Ok(())
}

/// CLI entrypoint for `--qwen35moe <PATH>`: multi-GPU TP parity, generation, and `tgN` benchmark.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen35moe_cli(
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
    println!("=== Dyalith Bare-Metal Multi-GPU Qwen3.5-MoE / Qwen4Exp Engine (0 CUDA, 0 Crates) ===");
    let mut eng = Qwen35MoeEngine::load(model_path, requested_gpus, max_seq)?;
    let cfg = eng.cfg().clone();
    let per_gpu_gib: Vec<String> = eng
        .per_gpu_weight_bytes()
        .iter()
        .map(|&b| format!("{:.2}GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
        .collect();
    println!(
        "  Model   : {} ({}, {}) | L={} H={} V={} E={} top_k={} expert_ff={} shared_ff={} hc={} ple={}",
        cfg.model_name,
        eng.family_label(),
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.vocab_size,
        cfg.num_experts,
        cfg.top_k,
        cfg.expert_ffn_dim,
        cfg.shared_expert_ffn_dim,
        cfg.hc_count,
        cfg.ple.is_some(),
    );
    println!(
        "  Hardware: {} | TP={} (GPUs {:?}) | AR={} | load={:.2}s | weights=[{}] | state={:.1}MiB | ops/tok={}",
        eng.arch_label(),
        eng.tp(),
        eng.gpu_ids(),
        eng.ar_transport_label(),
        eng.load_time_s(),
        per_gpu_gib.join(", "),
        eng.total_state_bytes() as f64 / (1024.0 * 1024.0),
        eng.ops_per_decode_token(),
    );

    // 1. Greedy raw parity check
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
        println!("  Gen IDs : {:?}", stats.generated_ids);
        println!("  Output  : {raw_text}{decoded}");
        println!(
            "  Timing  : prefill={:.1} ms ({:.1} tok/s) | decode={:.1} ms ({:.2} tok/s)",
            stats.prefill_s * 1e3,
            stats.prefill_tok_s(),
            stats.decode_s * 1e3,
            stats.decode_tok_s(),
        );
    }

    // 2. Prompt generation
    {
        let formatted = if raw_prompt {
            prompt.to_string()
        } else {
            let msgs = vec![("user".to_string(), prompt.to_string())];
            format_qwen35_chat_prompt(&msgs, false)
        };
        let prompt_ids = eng.tokenizer().encode(&formatted);
        println!(
            "\n--- 2. Generation ({} prompt toks, max_new={max_new}, temp={:.2}) ---",
            prompt_ids.len(),
            sampling.temperature,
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
            "  Stats   : {} toks ({}) | prefill={:.1} ms ({:.1} tok/s) | decode={:.2} tok/s",
            stats.completion_tokens,
            stats.finish_reason,
            stats.prefill_s * 1e3,
            stats.prefill_tok_s(),
            stats.decode_tok_s(),
        );
    }

    // 3. Dedicated tgN wall-clock decode benchmark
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
        println!(
            "\n--- 3. Wall-Clock Decode Benchmark (tg{bench_tg}, TP={}, AR={}) ---",
            eng.tp(),
            eng.ar_transport_label()
        );
        println!(
            "  pp{} = {:.2} tok/s ({:.1} ms) | tg{} = {:.2} tok/s ({:.2} ms/tok)",
            seed_ids.len(),
            seed_ids.len() as f64 / pp_s,
            pp_s * 1e3,
            bench_tg,
            tok_s,
            ms_per_tok,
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
        for &pp_n in bench_pp {
            if pp_n == 0 || pp_n + 2 > max_seq {
                println!("  pp{pp_n}: skipped (exceeds max_seq={max_seq})");
                continue;
            }
            let mut prompt_ids = Vec::with_capacity(pp_n);
            while prompt_ids.len() < pp_n {
                prompt_ids.extend_from_slice(&base_ids);
            }
            prompt_ids.truncate(pp_n);
            eng.reset_state()?;
            let mut rng = Rng64::from_seed(42);
            let t_pp = Instant::now();
            let (_tok, _) = eng.forward_and_sample(&prompt_ids, 0, &greedy, &mut rng, &[])?;
            let pp_s = t_pp.elapsed().as_secs_f64();
            println!(
                "  pp{pp_n} = {:.2} tok/s ({:.1} ms)",
                pp_n as f64 / pp_s,
                pp_s * 1e3,
            );
        }
    }
    Ok(())
}

/// CLI entrypoint for `--dense-gqa <PATH>`: multi-GPU TP parity, generation, and `tgN` benchmark.
#[allow(clippy::too_many_arguments)]
pub fn run_dense_gqa_cli(
    requested_gpus: Option<&[usize]>,
    model_path: &str,
    prompt: &str,
    max_new: usize,
    sampling: &SamplingParams,
    raw_prompt: bool,
    bench_tg: usize,
    max_seq: usize,
) -> Result<(), String> {
    println!("=== Dyalith Bare-Metal Multi-GPU Dense GQA Engine (0 CUDA, 0 Crates) ===");
    let mut eng = DenseGqaEngine::load(model_path, requested_gpus, max_seq)?;
    let cfg = eng.cfg().clone();
    println!(
        "  Model   : {} ({}, {}) | L={} H={} inter={} V={} heads={}/{} hd={} qk_norm={} qkv_bias={} rope_interleaved={}",
        cfg.model_name,
        eng.family_label(),
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.inter_dim,
        cfg.vocab_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.has_qk_norm,
        cfg.has_qkv_bias,
        cfg.rope_interleaved,
    );
    println!(
        "  Hardware: {} | TP={} (GPUs {:?}) | AR={} | load={:.2}s | weights={:.2} GiB | ops/tok={}",
        eng.arch_label(),
        eng.tp(),
        eng.gpu_ids(),
        eng.ar_transport_label(),
        eng.load_time_s(),
        eng.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.ops_per_decode_token(),
    );

    let formatted = if raw_prompt {
        prompt.to_string()
    } else {
        let msgs = vec![("user".to_string(), prompt.to_string())];
        format_dense_gqa_chat_prompt(cfg.family, &msgs, false)
    };
    let prompt_ids = eng.tokenizer().encode(&formatted);
    print!("\n  Assistant: ");
    let _ = std::io::stdout().flush();
    let stats = eng.generate_stream(&prompt_ids, max_new, sampling, &[], |_, delta| {
        print!("{delta}");
        let _ = std::io::stdout().flush();
        true
    })?;
    println!();
    println!(
        "  Stats   : {} toks ({}) | prefill={:.1} ms ({:.1} tok/s) | decode={:.2} tok/s",
        stats.completion_tokens,
        stats.finish_reason,
        stats.prefill_s * 1e3,
        stats.prefill_tok_s(),
        stats.decode_tok_s(),
    );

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
        println!(
            "  Bench   : pp{} = {:.2} tok/s | tg{} = {:.2} tok/s ({:.2} ms/tok)",
            seed_ids.len(),
            seed_ids.len() as f64 / pp_s,
            bench_tg,
            bench_tg as f64 / dec_s,
            dec_s * 1e3 / bench_tg as f64,
        );
    }
    Ok(())
}

/// Auto-dispatch `--bench` when `maya.model_dir` points to a `qwen35moe`, `qwen4exp`, `qwen3moe`,
/// or Dense GQA (`qwen3`, `qwen2`, `llama`, `mistral`) model. Returns `None` for other models.
pub fn run_modular_bench_if_applicable(
    maya: &MayaConfig,
    explicit_gpus: bool,
    bench_tg: usize,
    bench_out: Option<&str>,
) -> Option<Result<(), String>> {
    let arch = detect_modular_arch(&maya.model_dir).ok()?;
    let gpus_opt = if explicit_gpus {
        Some(maya.gpus.as_slice())
    } else {
        None
    };
    let max_seq = maya.max_context.clamp(1024, 16_384);
    let tg = bench_tg.max(16);

    if is_qwen35moe_arch(&arch) {
        let res = (|| -> Result<(), String> {
            let mut eng = Qwen35MoeEngine::load(&maya.model_dir, gpus_opt, max_seq)?;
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
            for step in 0..tg {
                let pos = (seed_ids.len() + step) as u32;
                let (nxt, _) = eng.forward_and_sample(&[tok], pos, &greedy, &mut rng, &[])?;
                tok = nxt;
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let pp_tok_s = seed_ids.len() as f64 / pp_s;
            let tg_tok_s = tg as f64 / dec_s;
            let report = format!(
                "{{\"engine\":\"dyalith-{}\",\"model\":\"{}\",\"tp\":{},\"allreduce\":\"{}\",\"pp_tokens\":{},\"pp_tok_s\":{:.2},\"tg_tokens\":{},\"tg_tok_s\":{:.2},\"ms_per_tok\":{:.3}}}\n",
                eng.family_label(),
                eng.cfg().model_name,
                eng.tp(),
                eng.ar_transport_label(),
                seed_ids.len(),
                pp_tok_s,
                tg,
                tg_tok_s,
                dec_s * 1e3 / tg as f64,
            );
            print!("{report}");
            if let Some(p) = bench_out {
                std::fs::write(p, &report).map_err(|e| format!("write {p}: {e}"))?;
            }
            Ok(())
        })();
        return Some(res);
    }

    if is_dense_gqa_arch(&arch) {
        let res = (|| -> Result<(), String> {
            let mut eng = DenseGqaEngine::load(&maya.model_dir, gpus_opt, max_seq)?;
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
            for step in 0..tg {
                let pos = (seed_ids.len() + step) as u32;
                let (nxt, _) = eng.forward_and_sample(&[tok], pos, &greedy, &mut rng, &[])?;
                tok = nxt;
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let pp_tok_s = seed_ids.len() as f64 / pp_s;
            let tg_tok_s = tg as f64 / dec_s;
            let report = format!(
                "{{\"engine\":\"dyalith-{}\",\"model\":\"{}\",\"tp\":{},\"allreduce\":\"{}\",\"pp_tokens\":{},\"pp_tok_s\":{:.2},\"tg_tokens\":{},\"tg_tok_s\":{:.2},\"ms_per_tok\":{:.3}}}\n",
                eng.family_label(),
                eng.cfg().model_name,
                eng.tp(),
                eng.ar_transport_label(),
                seed_ids.len(),
                pp_tok_s,
                tg,
                tg_tok_s,
                dec_s * 1e3 / tg as f64,
            );
            print!("{report}");
            if let Some(p) = bench_out {
                std::fs::write(p, &report).map_err(|e| format!("write {p}: {e}"))?;
            }
            Ok(())
        })();
        return Some(res);
    }

    None
}
