//! Pure-Rust NVIDIA Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) static SASS auditor,
//! live-silicon hardware verification suite (`--verify-pascal`), and Qwen3.5 benchmark runner.
//!
//! Zero CUDA libraries, zero `ptxas`, zero `nvdisasm`, zero external crates.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::time::Instant;

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;
use dyalith_core::ir_contract::IsaBackend;
use dyalith_engine::qwen35_pascal::{default_sm6x_max_seq_for_vram, Sm6xQwen35Engine};
use dyalith_engine::qwen35_sm120_engine::build_partial_rope_tables;
use dyalith_hal_nvrm::volta_dev::{enumerate_cards, GpuArchFamily, VoltaDevice};
use dyalith_isa_sm6x::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
use dyalith_isa_sm6x::kernels_sm6x::{
    all_sm50_kernels, all_sm52_kernels, all_sm60_kernels, all_sm61_kernels,
    emit_argmax_stage1_sm6x, emit_argmax_stage2_sm6x, emit_attention_decode_d256_gated_sm6x,
    emit_conv1d_silu_k4_sm6x, emit_deltanet_step_d128_sm6x, emit_gemv_bf16_sm6x,
    emit_gemv_fp16x2_sm60, emit_gemv_iq4g32_sm6x, emit_gemv_q4g32_idp4a_sm61,
    emit_gemv_q4g32_sm6x, emit_gemv_q5g32_sm6x, emit_gemv_q6g16_sm6x, emit_gemv_q8_idp4a_sm61,
    emit_gemv_q8g32_sm6x, emit_kv_append_f32_sm6x, emit_qwen35_head_norm_rope_d256_sm6x,
    emit_rmsnorm_f32_sm6x, emit_rmsnorm_gated_d128_sm6x, emit_smoke_write_tid_sm6x,
    emit_swiglu_f32_sm6x, emit_vec_add_f32_sm6x,
};
use dyalith_isa_sm6x::sass_sm6x::{GeneratedKernelSm6x, PascalTarget};
use dyalith_runtime::arch_dispatch::select_pascal_allreduce_mode;

fn upload_kernel(dev: &mut VoltaDevice, stg: usize, k: &GeneratedKernelSm6x) -> Result<u64, String> {
    match k.target {
        PascalTarget::Sm50 => Sm50Backend
            .audit_kernel(k)
            .map_err(|vs| format!("static sm_50 audit failed for {}: {vs:?}", k.name))?,
        PascalTarget::Sm52 => Sm52Backend
            .audit_kernel(k)
            .map_err(|vs| format!("static sm_52 audit failed for {}: {vs:?}", k.name))?,
        PascalTarget::Sm60 => Sm60Backend
            .audit_kernel(k)
            .map_err(|vs| format!("static sm_60 audit failed for {}: {vs:?}", k.name))?,
        PascalTarget::Sm61 => Sm61Backend
            .audit_kernel(k)
            .map_err(|vs| format!("static sm_61 audit failed for {}: {vs:?}", k.name))?,
    };
    let alloc_sz = ((k.code.len() + 4095) & !4095) + 4096;
    let d = dev.alloc_vram(alloc_sz)?;
    let d_va = dev.buf(d).gpu_va;
    let mut padded = vec![0u8; alloc_sz];
    padded[..k.code.len()].copy_from_slice(&k.code);
    upload_bytes(dev, stg, d_va, &padded)?;
    Ok(d_va)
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

fn f32_to_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bs: &[u8]) -> Vec<f32> {
    bs.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn max_abs_f64(got: &[f32], ref_f64: &[f64]) -> f64 {
    got.iter()
        .zip(ref_f64.iter())
        .map(|(&g, &r)| {
            if !g.is_finite() {
                f64::INFINITY
            } else {
                ((g as f64) - r).abs()
            }
        })
        .fold(0.0f64, f64::max)
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// CLI handler for `--audit-sass-sm50`: statically verifies every pure-Rust `sm_50`
/// (Maxwell GM107 / GM108: GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10) kernel.
pub fn run_audit_sass_sm50_cli() -> Result<(), String> {
    let backend = Sm50Backend;
    let kernels = all_sm50_kernels();
    println!(
        "=== Dyalith Static Maxwell GM107/GM108 (sm_50) SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    let mut total_violations = 0usize;
    for k in &kernels {
        match backend.audit_kernel(k) {
            Ok(rep) => {
                println!(
                    "  [PASS] {:34} | {:5} B ({:3} bundles, {:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | IDP4A={} FP16x2={} XMAD={:2}",
                    rep.name,
                    rep.code_bytes,
                    rep.bundle_count,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    k.smem_bytes,
                    rep.idp4a_count,
                    rep.fp16x2_count,
                    rep.xmad_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!("sm_50 static audit failed with {total_violations} violations"));
    }
    println!(
        "[PASS] All {} pure-Rust sm_50 kernels passed static audit with 0 violations!",
        kernels.len()
    );
    Ok(())
}

/// CLI handler for `--audit-sass-sm52`: statically verifies every pure-Rust `sm_52`
/// (Maxwell GM200 / GM204 / GM206: Tesla M40/M60/M4, TITAN X Maxwell, GTX 980 Ti/980/970/960/950) kernel.
pub fn run_audit_sass_sm52_cli() -> Result<(), String> {
    let backend = Sm52Backend;
    let kernels = all_sm52_kernels();
    println!(
        "=== Dyalith Static Maxwell GM200/204/206 (sm_52) SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    let mut total_violations = 0usize;
    for k in &kernels {
        match backend.audit_kernel(k) {
            Ok(rep) => {
                println!(
                    "  [PASS] {:34} | {:5} B ({:3} bundles, {:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | IDP4A={} FP16x2={} XMAD={:2}",
                    rep.name,
                    rep.code_bytes,
                    rep.bundle_count,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    k.smem_bytes,
                    rep.idp4a_count,
                    rep.fp16x2_count,
                    rep.xmad_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!("sm_52 static audit failed with {total_violations} violations"));
    }
    println!(
        "[PASS] All {} pure-Rust sm_52 kernels passed static audit with 0 violations!",
        kernels.len()
    );
    Ok(())
}

/// CLI handler for `--audit-sass-sm60`: statically verifies every pure-Rust `sm_60` (GP100 / Tesla P100) kernel.
pub fn run_audit_sass_sm60_cli() -> Result<(), String> {
    let backend = Sm60Backend;
    let kernels = all_sm60_kernels();
    println!(
        "=== Dyalith Static Pascal GP100 (sm_60 / Tesla P100) SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    let mut total_violations = 0usize;
    for k in &kernels {
        match backend.audit_kernel(k) {
            Ok(rep) => {
                println!(
                    "  [PASS] {:34} | {:5} B ({:3} bundles, {:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | FP16x2={:2} IDP4A={} XMAD={:2}",
                    rep.name,
                    rep.code_bytes,
                    rep.bundle_count,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    k.smem_bytes,
                    rep.fp16x2_count,
                    rep.idp4a_count,
                    rep.xmad_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!("sm_60 static audit failed with {total_violations} violations"));
    }
    println!(
        "[PASS] All {} pure-Rust sm_60 kernels passed static audit with 0 violations!",
        kernels.len()
    );
    Ok(())
}

/// CLI handler for `--audit-sass-sm61`: statically verifies every pure-Rust `sm_61`
/// (GTX 1070 / 1080 Ti / Tesla P40 / P4 / P102-100 / P104-100 / P106-100) kernel.
pub fn run_audit_sass_sm61_cli() -> Result<(), String> {
    let backend = Sm61Backend;
    let kernels = all_sm61_kernels();
    println!(
        "=== Dyalith Static Pascal GP102/104/106 (sm_61) SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    let mut total_violations = 0usize;
    for k in &kernels {
        match backend.audit_kernel(k) {
            Ok(rep) => {
                println!(
                    "  [PASS] {:34} | {:5} B ({:3} bundles, {:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | IDP4A={:2} FP16x2={} XMAD={:2}",
                    rep.name,
                    rep.code_bytes,
                    rep.bundle_count,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    k.smem_bytes,
                    rep.idp4a_count,
                    rep.fp16x2_count,
                    rep.xmad_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!("sm_61 static audit failed with {total_violations} violations"));
    }
    println!(
        "[PASS] All {} pure-Rust sm_61 kernels passed static audit with 0 violations!",
        kernels.len()
    );
    Ok(())
}

/// Self-contained live-silicon verification & VRAM bandwidth benchmark (`--verify-maxwell`)
/// for ANY NVIDIA Maxwell GPU (`sm_50` GTX 750 Ti/750/K1200/K2200/M2000M or `sm_52` Tesla M40/M60/M4/TITAN X/GTX 980 Ti/980/970/960/950).
pub fn run_verify_maxwell(gpu: Option<usize>) -> Result<(), String> {
    run_verify_maxwell_or_pascal(gpu, true)
}

/// Self-contained live-silicon verification & VRAM bandwidth benchmark (`--verify-pascal`)
/// for ANY NVIDIA Pascal GPU (`sm_60` Tesla P100 or `sm_61` GTX 1070 / 1080 Ti / Tesla P40 / P4 / P102 / P104 / P106).
/// If only Maxwell (`sm_50`/`sm_52`) hardware is present (or selected), redirects cleanly to `QMDV01_07` verification.
pub fn run_verify_pascal(gpu: Option<usize>) -> Result<(), String> {
    let all_cards = enumerate_cards()?;
    let selected_is_maxwell = match gpu {
        Some(g) => all_cards
            .iter()
            .find(|c| c.minor as usize == g || c.index == g)
            .map(|c| c.is_maxwell())
            .unwrap_or(false),
        None => !all_cards.iter().any(|c| c.is_pascal()) && all_cards.iter().any(|c| c.is_maxwell()),
    };
    if selected_is_maxwell {
        println!("[INFO] Maxwell GPU detected (sm_50/sm_52); redirecting --verify-pascal to Maxwell QMDV01_07 suite (--verify-maxwell).");
        return run_verify_maxwell_or_pascal(gpu, true);
    }
    run_verify_maxwell_or_pascal(gpu, false)
}

fn run_verify_maxwell_or_pascal(gpu: Option<usize>, maxwell_only: bool) -> Result<(), String> {
    let all_cards = enumerate_cards()?;
    let family_cards: Vec<_> = all_cards
        .iter()
        .filter(|c| {
            if maxwell_only {
                c.is_maxwell()
            } else {
                c.is_pascal()
            }
        })
        .cloned()
        .collect();
    if family_cards.is_empty() {
        return Err(if maxwell_only {
            "no NVIDIA Maxwell (sm_50 / sm_52) GPU detected via /dev/nvidiactl".into()
        } else {
            "no NVIDIA Pascal (sm_60 / sm_61) GPU detected via /dev/nvidiactl".into()
        });
    }

    let mut dev = if maxwell_only {
        VoltaDevice::open_maxwell(gpu)?
    } else {
        VoltaDevice::open_pascal(gpu)?
    };
    let target = match dev.family() {
        GpuArchFamily::MaxwellSm50 => PascalTarget::Sm50,
        GpuArchFamily::MaxwellSm52 => PascalTarget::Sm52,
        GpuArchFamily::PascalSm60 => PascalTarget::Sm60,
        GpuArchFamily::PascalSm61 => PascalTarget::Sm61,
        other => return Err(format!("expected Maxwell/Pascal GPU, opened {other:?}")),
    };
    let fam_name = if target.is_maxwell() { "Maxwell" } else { "Pascal" };
    let qmd_name = if target.is_maxwell() { "QMDV01_07" } else { "QMDV02_01" };
    let (cc_maj, cc_min) = dev
        .card
        .compute_capability()
        .unwrap_or(if target.is_maxwell() { (5, 2) } else { (6, 1) });
    let (_, g_cls, c_cls, d_cls) = dev.rm_classes();
    let link_w = dev.card.pcie_link_width();
    let link_spd = dev.card.pcie_link_speed().unwrap_or_else(|| "unknown".into());
    let tp1_ar = select_pascal_allreduce_mode(std::slice::from_ref(&dev.card), false, link_w, false);
    let multi_ar = select_pascal_allreduce_mode(
        &family_cards,
        family_cards.iter().all(|c| c.supports_bar1_p2p_hint()),
        family_cards.iter().filter_map(|c| c.pcie_link_width()).min(),
        false,
    );
    let peak_gbs = dev.card.estimated_mem_bw_gbs();

    println!(
        "=== Dyalith Live-Silicon {fam_name} ({}) Verification & Bandwidth Suite ({qmd_name}, ZERO CUDA) ===",
        target.arch_tag()
    );
    println!(
        "  GPU        : /dev/nvidia{} | PCI {:02x}:{:02x}.0 | id=0x{:04x} | {}",
        dev.card.minor,
        dev.card.pci_bus,
        dev.card.pci_slot,
        dev.card.device_id,
        dev.card.arch_label(),
    );
    println!(
        "  Hardware   : CC {}.{} ({}) | {} MiB VRAM | SMs={} | peak_bw={:.0} GB/s | PCIe x{} ({}) | mining={}",
        cc_maj,
        cc_min,
        target.arch_tag(),
        dev.card.fb_mib,
        dev.sm_count(),
        peak_gbs,
        link_w.map(|w| w.to_string()).unwrap_or_else(|| "?".into()),
        link_spd,
        dev.card.is_headless_mining_card(),
    );
    println!(
        "  Control    : driver=R{} | RM classes gpfifo=0x{:04X} compute=0x{:04X} dma=0x{:04X} | TP=1 AR={:?} | multi-GPU({}) AR={:?}",
        dev.driver_major(),
        g_cls,
        c_cls,
        d_cls,
        tp1_ar,
        family_cards.len(),
        multi_ar,
    );

    let stg = dev.alloc_sysmem(16 * 1024 * 1024)?;

    // -------------------------------------------------------------------------
    // Gate 1: smoke_write_tid_sm6x (QMDV02_01 + 0x140 cbuf0 + BAR1 USERD doorbell)
    // -------------------------------------------------------------------------
    {
        let k = emit_smoke_write_tid_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let n = 1024u32;
        let magic = 0x1070_0061u32;
        let d_out = dev.alloc_vram(4096)?;
        let d_out_va = dev.buf(d_out).gpu_va;
        upload_bytes(&mut dev, stg, d_out_va, &vec![0u8; 4096])?;
        let mut p = [0u8; 16];
        p[0..8].copy_from_slice(&d_out_va.to_le_bytes());
        p[8..12].copy_from_slice(&n.to_le_bytes());
        p[12..16].copy_from_slice(&magic.to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            ((n + 31) / 32, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; (n as usize) * 4];
        download_bytes(&mut dev, stg, d_out_va, &mut raw)?;
        for gid in 0..n as usize {
            let got = u32::from_le_bytes(raw[gid * 4..gid * 4 + 4].try_into().unwrap());
            let want = (gid as u32).wrapping_add(magic);
            if got != want {
                return Err(format!("Gate 1 {} mismatch at gid={gid}: got=0x{got:x} want=0x{want:x}", k.name));
            }
        }
        println!("  [PASS] Gate  1 {:32} | {:6.2} us | 1024/1024 exact (QMDV02_01 + 0x140 ABI)", k.name, dt_ns as f64 / 1e3);
    }

    // -------------------------------------------------------------------------
    // Gate 2: vec_add_f32_sm6x (with non-multiple tail n = 4097)
    // -------------------------------------------------------------------------
    {
        let k = emit_vec_add_f32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let n = 4097usize;
        let a: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.125).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.0625).collect();
        let ref_out: Vec<f64> = a.iter().zip(&b).map(|(&x, &y)| x as f64 + y as f64).collect();
        let d_a = dev.alloc_vram(n * 4)?;
        let d_b = dev.alloc_vram(n * 4)?;
        let d_o = dev.alloc_vram(n * 4)?;
        let (va_a, va_b, va_o) = (dev.buf(d_a).gpu_va, dev.buf(d_b).gpu_va, dev.buf(d_o).gpu_va);
        upload_bytes(&mut dev, stg, va_a, &f32_to_bytes(&a))?;
        upload_bytes(&mut dev, stg, va_b, &f32_to_bytes(&b))?;
        let mut p = [0u8; 28];
        p[0..8].copy_from_slice(&va_a.to_le_bytes());
        p[8..16].copy_from_slice(&va_b.to_le_bytes());
        p[16..24].copy_from_slice(&va_o.to_le_bytes());
        p[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n as u32) + 255) / 256, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n * 4];
        download_bytes(&mut dev, stg, va_o, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 2 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  2 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 3: rmsnorm_f32_sm6x (4 rows x 4096)
    // -------------------------------------------------------------------------
    {
        let k = emit_rmsnorm_f32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let rows = 4usize;
        let h = 4096usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..rows * h).map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.05).collect();
        let w: Vec<f32> = (0..h).map(|i| 0.75 + ((i % 13) as f32) * 0.04).collect();
        let mut ref_out = vec![0.0f64; rows * h];
        for r in 0..rows {
            let ss: f64 = (0..h).map(|j| { let v = x[r * h + j] as f64; v * v }).sum();
            let inv = 1.0 / (ss / (h as f64) + eps as f64).sqrt();
            for j in 0..h {
                ref_out[r * h + j] = (x[r * h + j] as f64) * inv * (w[j] as f64);
            }
        }
        let d_x = dev.alloc_vram(rows * h * 4)?;
        let d_w = dev.alloc_vram(h * 4)?;
        let d_y = dev.alloc_vram(rows * h * 4)?;
        let (va_x, va_w, va_y) = (dev.buf(d_x).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_y).gpu_va);
        upload_bytes(&mut dev, stg, va_x, &f32_to_bytes(&x))?;
        upload_bytes(&mut dev, stg, va_w, &f32_to_bytes(&w))?;
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&va_x.to_le_bytes());
        p[8..16].copy_from_slice(&va_w.to_le_bytes());
        p[16..24].copy_from_slice(&va_y.to_le_bytes());
        p[24..28].copy_from_slice(&(h as u32).to_le_bytes());
        p[28..32].copy_from_slice(&eps.to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (rows as u32, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; rows * h * 4];
        download_bytes(&mut dev, stg, va_y, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 3 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  3 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 4: rmsnorm_gated_d128_sm6x (32 heads x 128)
    // -------------------------------------------------------------------------
    {
        let k = emit_rmsnorm_gated_d128_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let hv = 32usize;
        let d = 128usize;
        let eps = 1e-6f32;
        let inp: Vec<f32> = (0..hv * d).map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.08).collect();
        let w: Vec<f32> = (0..d).map(|i| 0.8 + (i % 11) as f32 * 0.03).collect();
        let z: Vec<f32> = (0..hv * d).map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.1).collect();
        let mut ref_out = vec![0.0f64; hv * d];
        for h in 0..hv {
            let ss: f64 = (0..d).map(|j| { let v = inp[h * d + j] as f64; v * v }).sum();
            let inv = 1.0 / (ss / (d as f64) + eps as f64).sqrt();
            for j in 0..d {
                ref_out[h * d + j] = (inp[h * d + j] as f64) * inv * (w[j] as f64) * silu_f64(z[h * d + j] as f64);
            }
        }
        let d_i = dev.alloc_vram(hv * d * 4)?;
        let d_w = dev.alloc_vram(d * 4)?;
        let d_z = dev.alloc_vram(hv * d * 4)?;
        let d_o = dev.alloc_vram(hv * d * 4)?;
        let (vi, vw, vz, vo) = (dev.buf(d_i).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_z).gpu_va, dev.buf(d_o).gpu_va);
        upload_bytes(&mut dev, stg, vi, &f32_to_bytes(&inp))?;
        upload_bytes(&mut dev, stg, vw, &f32_to_bytes(&w))?;
        upload_bytes(&mut dev, stg, vz, &f32_to_bytes(&z))?;
        let mut p = [0u8; 36];
        p[0..8].copy_from_slice(&vi.to_le_bytes());
        p[8..16].copy_from_slice(&vw.to_le_bytes());
        p[16..24].copy_from_slice(&vz.to_le_bytes());
        p[24..32].copy_from_slice(&vo.to_le_bytes());
        p[32..36].copy_from_slice(&eps.to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (hv as u32, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; hv * d * 4];
        download_bytes(&mut dev, stg, vo, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 4 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  4 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 5: swiglu_f32_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_swiglu_f32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let n = 4096usize;
        let g: Vec<f32> = (0..n).map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.1).collect();
        let u: Vec<f32> = (0..n).map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.1).collect();
        let ref_out: Vec<f64> = g.iter().zip(&u).map(|(&x, &y)| silu_f64(x as f64) * (y as f64)).collect();
        let d_g = dev.alloc_vram(n * 4)?;
        let d_u = dev.alloc_vram(n * 4)?;
        let d_o = dev.alloc_vram(n * 4)?;
        let (vg, vu, vo) = (dev.buf(d_g).gpu_va, dev.buf(d_u).gpu_va, dev.buf(d_o).gpu_va);
        upload_bytes(&mut dev, stg, vg, &f32_to_bytes(&g))?;
        upload_bytes(&mut dev, stg, vu, &f32_to_bytes(&u))?;
        let mut p = [0u8; 28];
        p[0..8].copy_from_slice(&vg.to_le_bytes());
        p[8..16].copy_from_slice(&vu.to_le_bytes());
        p[16..24].copy_from_slice(&vo.to_le_bytes());
        p[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            ((n as u32 + 255) / 256, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n * 4];
        download_bytes(&mut dev, stg, vo, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 5 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  5 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 6: kv_append_f32_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_kv_append_f32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let kv_dim = 1024usize;
        let pos = 5u32;
        let kv_slots = 16usize;
        let kk: Vec<f32> = (0..kv_dim).map(|i| (i as f32) * 0.01 - 5.0).collect();
        let vv: Vec<f32> = (0..kv_dim).map(|i| (i as f32) * -0.02 + 3.0).collect();
        let d_k = dev.alloc_vram(kv_dim * 4)?;
        let d_v = dev.alloc_vram(kv_dim * 4)?;
        let d_kc = dev.alloc_vram(kv_slots * kv_dim * 4)?;
        let d_vc = dev.alloc_vram(kv_slots * kv_dim * 4)?;
        let (vk, vv_va, vkc, vvc) = (dev.buf(d_k).gpu_va, dev.buf(d_v).gpu_va, dev.buf(d_kc).gpu_va, dev.buf(d_vc).gpu_va);
        upload_bytes(&mut dev, stg, vk, &f32_to_bytes(&kk))?;
        upload_bytes(&mut dev, stg, vv_va, &f32_to_bytes(&vv))?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&vk.to_le_bytes());
        p[8..16].copy_from_slice(&vv_va.to_le_bytes());
        p[16..24].copy_from_slice(&vkc.to_le_bytes());
        p[24..32].copy_from_slice(&vvc.to_le_bytes());
        p[32..36].copy_from_slice(&pos.to_le_bytes());
        p[36..40].copy_from_slice(&(kv_dim as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            ((kv_dim as u32 + 255) / 256, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut rk = vec![0u8; kv_dim * 4];
        let mut rv = vec![0u8; kv_dim * 4];
        download_bytes(&mut dev, stg, vkc + (pos as u64) * (kv_dim as u64) * 4, &mut rk)?;
        download_bytes(&mut dev, stg, vvc + (pos as u64) * (kv_dim as u64) * 4, &mut rv)?;
        if bytes_to_f32(&rk) != kk || bytes_to_f32(&rv) != vv {
            return Err(format!("Gate 6 {} failed: appended KV mismatch", k.name));
        }
        println!("  [PASS] Gate  6 {:32} | {:6.2} us | 0.00e0 (bit-exact)", k.name, dt_ns as f64 / 1e3);
    }

    // Shared GEMV test geometry with non-1024-multiple tail (`K = 1536 = 1024 + 512`, `N = 128`)
    let n_gemv = 128usize;
    let k_gemv = 1536usize;
    let ng = k_gemv / 32;
    let x_gemv: Vec<f32> = (0..k_gemv).map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.03).collect();
    let d_xg = dev.alloc_vram(k_gemv * 4)?;
    let va_xg = dev.buf(d_xg).gpu_va;
    upload_bytes(&mut dev, stg, va_xg, &f32_to_bytes(&x_gemv))?;
    let d_yg = dev.alloc_vram(n_gemv * 4)?;
    let va_yg = dev.buf(d_yg).gpu_va;

    // -------------------------------------------------------------------------
    // Gate 7: gemv_q4g32_sm60 / gemv_q4g32_sm61
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_q4g32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut qs = vec![0u8; n_gemv * (k_gemv / 2)];
        let mut dm = vec![0u32; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let d_f = bf16_to_f32(f32_to_bf16(0.015 + ((r + g * 3) % 7) as f32 * 0.004));
                let m_f = bf16_to_f32(f32_to_bf16(0.05 + ((r * 5 + g) % 5) as f32 * 0.01));
                dm[r * ng + g] = (f32_to_bf16(d_f) as u32) | ((f32_to_bf16(m_f) as u32) << 16);
                let mut dq = 0.0f64;
                let mut sx = 0.0f64;
                for j in 0..16 {
                    let q0 = ((r * 7 + g * 13 + j * 3) % 16) as u8;
                    let q1 = ((r * 11 + g * 5 + j * 7 + 1) % 16) as u8;
                    qs[r * (k_gemv / 2) + g * 16 + j] = q0 | (q1 << 4);
                    let x0 = x_gemv[g * 32 + 2 * j] as f64;
                    let x1 = x_gemv[g * 32 + 2 * j + 1] as f64;
                    dq += (q0 as f64) * x0 + (q1 as f64) * x1;
                    sx += x0 + x1;
                }
                acc += (d_f as f64) * dq - (m_f as f64) * sx;
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_dm = dev.alloc_vram(dm.len() * 4)?;
        let (vqs, vdm) = (dev.buf(d_qs).gpu_va, dev.buf(d_dm).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        let dm_b: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, vdm, &dm_b)?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vdm.to_le_bytes());
        p[16..24].copy_from_slice(&va_xg.to_le_bytes());
        p[24..32].copy_from_slice(&va_yg.to_le_bytes());
        p[32..36].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[36..40].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 7 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  7 {:32} | {:6.2} us | max_abs={:.2e} (128x1536 tail)", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 8: gemv_q5g32_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_q5g32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut qs = vec![0u8; n_gemv * (k_gemv / 2)];
        let mut aux = vec![0u64; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let d_f = bf16_to_f32(f32_to_bf16(0.01 + ((r + g * 5) % 7) as f32 * 0.003));
                let m_f = bf16_to_f32(f32_to_bf16(0.08 + ((r * 3 + g) % 5) as f32 * 0.015));
                let dm = (f32_to_bf16(d_f) as u32) | ((f32_to_bf16(m_f) as u32) << 16);
                let mut qh = 0u32;
                let mut dq = 0.0f64;
                let mut sx = 0.0f64;
                for j in 0..16 {
                    let q0 = ((r * 3 + g * 7 + j * 5) % 32) as u8;
                    let q1 = ((r * 5 + g * 11 + j * 3 + 1) % 32) as u8;
                    qs[r * (k_gemv / 2) + g * 16 + j] = (q0 & 0xF) | ((q1 & 0xF) << 4);
                    if (q0 & 16) != 0 { qh |= 1u32 << (2 * j); }
                    if (q1 & 16) != 0 { qh |= 1u32 << (2 * j + 1); }
                    let x0 = x_gemv[g * 32 + 2 * j] as f64;
                    let x1 = x_gemv[g * 32 + 2 * j + 1] as f64;
                    dq += (q0 as f64) * x0 + (q1 as f64) * x1;
                    sx += x0 + x1;
                }
                aux[r * ng + g] = (dm as u64) | ((qh as u64) << 32);
                acc += (d_f as f64) * dq - (m_f as f64) * sx;
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_aux = dev.alloc_vram(aux.len() * 8)?;
        let (vqs, vaux) = (dev.buf(d_qs).gpu_va, dev.buf(d_aux).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        let aux_b: Vec<u8> = aux.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, vaux, &aux_b)?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vaux.to_le_bytes());
        p[16..24].copy_from_slice(&va_xg.to_le_bytes());
        p[24..32].copy_from_slice(&va_yg.to_le_bytes());
        p[32..36].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[36..40].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 8 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  8 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 9: gemv_q6g16_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_q6g16_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut qs = vec![0u8; n_gemv * (k_gemv / 2)];
        let mut qh = vec![0u64; n_gemv * ng];
        let mut sc = vec![0u32; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let s0 = bf16_to_f32(f32_to_bf16((((r + g) % 9) as f32 - 4.0) * 0.005));
                let s1 = bf16_to_f32(f32_to_bf16((((r * 3 + g) % 9) as f32 - 4.0) * 0.005));
                sc[r * ng + g] = (f32_to_bf16(s0) as u32) | ((f32_to_bf16(s1) as u32) << 16);
                let mut qh_v = 0u64;
                let mut d0 = 0.0f64;
                let mut d1 = 0.0f64;
                for j in 0..16 {
                    let a6 = ((r * 7 + g * 5 + j * 3) % 64) as u8;
                    let b6 = ((r * 11 + g * 3 + j * 5 + 1) % 64) as u8;
                    qs[r * (k_gemv / 2) + g * 16 + j] = (a6 & 0xF) | ((b6 & 0xF) << 4);
                    qh_v |= (((a6 >> 4) & 3) as u64) << (4 * j);
                    qh_v |= (((b6 >> 4) & 3) as u64) << (4 * j + 2);
                    let w0 = (a6 as i32 - 32) as f64;
                    let w1 = (b6 as i32 - 32) as f64;
                    let x0 = x_gemv[g * 32 + 2 * j] as f64;
                    let x1 = x_gemv[g * 32 + 2 * j + 1] as f64;
                    if j < 8 {
                        d0 += w0 * x0 + w1 * x1;
                    } else {
                        d1 += w0 * x0 + w1 * x1;
                    }
                }
                qh[r * ng + g] = qh_v;
                acc += (s0 as f64) * d0 + (s1 as f64) * d1;
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_qh = dev.alloc_vram(qh.len() * 8)?;
        let d_sc = dev.alloc_vram(sc.len() * 4)?;
        let (vqs, vqh, vsc) = (dev.buf(d_qs).gpu_va, dev.buf(d_qh).gpu_va, dev.buf(d_sc).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        let qh_b: Vec<u8> = qh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, vqh, &qh_b)?;
        upload_bytes(&mut dev, stg, vsc, &sc_b)?;
        let mut p = [0u8; 48];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vqh.to_le_bytes());
        p[16..24].copy_from_slice(&vsc.to_le_bytes());
        p[24..32].copy_from_slice(&va_xg.to_le_bytes());
        p[32..40].copy_from_slice(&va_yg.to_le_bytes());
        p[40..44].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[44..48].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 9 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate  9 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 10: gemv_iq4g32_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_iq4g32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut qs = vec![0u8; n_gemv * (k_gemv / 2)];
        let mut sc = vec![0.0f32; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let s = 0.002 * (((r + g * 3) % 7) as f32 - 3.0);
                sc[r * ng + g] = s;
                let mut dot = 0.0f64;
                for j in 0..16 {
                    let i0 = (r * 5 + g * 7 + j) % 16;
                    let i1 = (r * 3 + g * 11 + j + 2) % 16;
                    qs[r * (k_gemv / 2) + g * 16 + j] = (i0 as u8) | ((i1 as u8) << 4);
                    dot += (KVALUES_IQ4NL[i0] as f64) * (x_gemv[g * 32 + 2 * j] as f64)
                        + (KVALUES_IQ4NL[i1] as f64) * (x_gemv[g * 32 + 2 * j + 1] as f64);
                }
                acc += (s as f64) * dot;
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_sc = dev.alloc_vram(sc.len() * 4)?;
        let (vqs, vsc) = (dev.buf(d_qs).gpu_va, dev.buf(d_sc).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        upload_bytes(&mut dev, stg, vsc, &f32_to_bytes(&sc))?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vsc.to_le_bytes());
        p[16..24].copy_from_slice(&va_xg.to_le_bytes());
        p[24..32].copy_from_slice(&va_yg.to_le_bytes());
        p[32..36].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[36..40].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 10 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 10 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 11: gemv_q8g32_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_q8g32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut qs = vec![0u8; n_gemv * k_gemv];
        let mut sc = vec![0.0f32; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let s = 0.002 + ((r + g) % 5) as f32 * 0.001;
                sc[r * ng + g] = s;
                let mut dot = 0.0f64;
                for j in 0..32 {
                    let q = (((r * 13 + g * 7 + j * 5) % 121) as i32 - 60) as i8;
                    qs[r * k_gemv + g * 32 + j] = q as u8;
                    dot += (q as f64) * (x_gemv[g * 32 + j] as f64);
                }
                acc += (s as f64) * dot;
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_sc = dev.alloc_vram(sc.len() * 4)?;
        let (vqs, vsc) = (dev.buf(d_qs).gpu_va, dev.buf(d_sc).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        upload_bytes(&mut dev, stg, vsc, &f32_to_bytes(&sc))?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vsc.to_le_bytes());
        p[16..24].copy_from_slice(&va_xg.to_le_bytes());
        p[24..32].copy_from_slice(&va_yg.to_le_bytes());
        p[32..36].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[36..40].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 11 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 11 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 12: gemv_bf16_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_gemv_bf16_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let mut w_bf16 = vec![0u16; n_gemv * k_gemv];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for j in 0..k_gemv {
                let v = f32_to_bf16((((r * 7 + j * 11) % 31) as f32 - 15.0) * 0.01);
                w_bf16[r * k_gemv + j] = v;
                acc += (bf16_to_f32(v) as f64) * (x_gemv[j] as f64);
            }
            ref_y[r] = acc;
        }
        let wb: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_w = dev.alloc_vram(wb.len())?;
        let vw = dev.buf(d_w).gpu_va;
        upload_bytes(&mut dev, stg, vw, &wb)?;
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&vw.to_le_bytes());
        p[8..16].copy_from_slice(&va_xg.to_le_bytes());
        p[16..24].copy_from_slice(&va_yg.to_le_bytes());
        p[24..28].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[28..32].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 12 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 12 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 13: Target-specific ISA gate (sm_61 IDP.4A vs sm_60 HFMA2; skipped on Maxwell sm_50/sm_52)
    // -------------------------------------------------------------------------
    if target.is_maxwell() {
        println!(
            "  [SKIP] Gate 13 {:32} | N/A on {} (Maxwell lacks IDP.4A and HFMA2; pure FFMA/XMAD/SHFL path)",
            "target_isa_ext",
            target.arch_tag()
        );
    } else if target == PascalTarget::Sm61 {
        let mut xq = vec![0u8; k_gemv];
        let mut xs = vec![0.0f32; ng];
        for g in 0..ng {
            xs[g] = 0.01 + (g % 5) as f32 * 0.002;
            for j in 0..32 {
                xq[g * 32 + j] = ((((g * 7 + j * 13) % 97) as i32 - 48) as i8) as u8;
            }
        }
        let d_xq = dev.alloc_vram(xq.len())?;
        let d_xs = dev.alloc_vram(xs.len() * 4)?;
        let (vxq, vxs) = (dev.buf(d_xq).gpu_va, dev.buf(d_xs).gpu_va);
        upload_bytes(&mut dev, stg, vxq, &xq)?;
        upload_bytes(&mut dev, stg, vxs, &f32_to_bytes(&xs))?;

        // 13a: gemv_q4g32_idp4a_sm61 (IDP.4A.U8.S8)
        let k4 = emit_gemv_q4g32_idp4a_sm61();
        let va_k4 = upload_kernel(&mut dev, stg, &k4)?;
        let mut qs = vec![0u8; n_gemv * (k_gemv / 2)];
        let mut dm = vec![0u32; n_gemv * ng];
        let mut ref_y = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let d_f = bf16_to_f32(f32_to_bf16(0.012 + ((r + g) % 5) as f32 * 0.003));
                let m_f = bf16_to_f32(f32_to_bf16(0.04 + ((r * 3 + g) % 4) as f32 * 0.01));
                dm[r * ng + g] = (f32_to_bf16(d_f) as u32) | ((f32_to_bf16(m_f) as u32) << 16);
                let mut idot = 0i64;
                let mut isum = 0i64;
                for j in 0..16 {
                    let q0 = ((r * 5 + g * 3 + j) % 16) as u8;
                    let q1 = ((r * 7 + g * 9 + j + 1) % 16) as u8;
                    qs[r * (k_gemv / 2) + g * 16 + j] = q0 | (q1 << 4);
                    let a0 = (xq[g * 32 + 2 * j] as i8) as i64;
                    let a1 = (xq[g * 32 + 2 * j + 1] as i8) as i64;
                    idot += (q0 as i64) * a0 + (q1 as i64) * a1;
                    isum += a0 + a1;
                }
                acc += (d_f as f64) * (xs[g] as f64) * (idot as f64) - (m_f as f64) * (xs[g] as f64) * (isum as f64);
            }
            ref_y[r] = acc;
        }
        let d_qs = dev.alloc_vram(qs.len())?;
        let d_dm = dev.alloc_vram(dm.len() * 4)?;
        let (vqs, vdm) = (dev.buf(d_qs).gpu_va, dev.buf(d_dm).gpu_va);
        upload_bytes(&mut dev, stg, vqs, &qs)?;
        let dmb: Vec<u8> = dm.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, vdm, &dmb)?;
        let mut p = [0u8; 48];
        p[0..8].copy_from_slice(&vqs.to_le_bytes());
        p[8..16].copy_from_slice(&vdm.to_le_bytes());
        p[16..24].copy_from_slice(&vxq.to_le_bytes());
        p[24..32].copy_from_slice(&vxs.to_le_bytes());
        p[32..40].copy_from_slice(&va_yg.to_le_bytes());
        p[40..44].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p[44..48].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            va_k4, None, k4.regs, k4.barriers, k4.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k4.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_y);
        if err > 1e-4 {
            return Err(format!("Gate 13a {} failed: max_abs={err:.3e}", k4.name));
        }
        println!("  [PASS] Gate 13a {:31} | {:6.2} us | max_abs={:.2e} (native sm_61 IDP.4A.U8.S8)", k4.name, dt_ns as f64 / 1e3, err);

        // 13b: gemv_q8_idp4a_sm61 (IDP.4A.S8.S8)
        let k8 = emit_gemv_q8_idp4a_sm61();
        let va_k8 = upload_kernel(&mut dev, stg, &k8)?;
        let mut qw = vec![0u8; n_gemv * k_gemv];
        let mut sw = vec![0.0f32; n_gemv * ng];
        let mut ref8 = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for g in 0..ng {
                let s = 0.002 + ((r + g * 3) % 7) as f32 * 0.001;
                sw[r * ng + g] = s;
                let mut idot = 0i64;
                for j in 0..32 {
                    let w = (((r * 11 + g * 7 + j * 3) % 97) as i32 - 48) as i8;
                    qw[r * k_gemv + g * 32 + j] = w as u8;
                    idot += (w as i64) * ((xq[g * 32 + j] as i8) as i64);
                }
                acc += (s as f64) * (xs[g] as f64) * (idot as f64);
            }
            ref8[r] = acc;
        }
        let d_qw = dev.alloc_vram(qw.len())?;
        let d_sw = dev.alloc_vram(sw.len() * 4)?;
        let (vqw, vsw) = (dev.buf(d_qw).gpu_va, dev.buf(d_sw).gpu_va);
        upload_bytes(&mut dev, stg, vqw, &qw)?;
        upload_bytes(&mut dev, stg, vsw, &f32_to_bytes(&sw))?;
        let mut p8 = [0u8; 48];
        p8[0..8].copy_from_slice(&vqw.to_le_bytes());
        p8[8..16].copy_from_slice(&vsw.to_le_bytes());
        p8[16..24].copy_from_slice(&vxq.to_le_bytes());
        p8[24..32].copy_from_slice(&vxs.to_le_bytes());
        p8[32..40].copy_from_slice(&va_yg.to_le_bytes());
        p8[40..44].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        p8[44..48].copy_from_slice(&(k_gemv as u32).to_le_bytes());
        let dt_ns8 = dev.launch_compute(
            va_k8, None, k8.regs, k8.barriers, k8.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (k8.block_x, 1, 1), &p8, 1,
        )?;
        let mut raw8 = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw8)?;
        let err8 = max_abs_f64(&bytes_to_f32(&raw8), &ref8);
        if err8 > 1e-4 {
            return Err(format!("Gate 13b {} failed: max_abs={err8:.3e}", k8.name));
        }
        println!("  [PASS] Gate 13b {:31} | {:6.2} us | max_abs={:.2e} (native sm_61 IDP.4A.S8.S8)", k8.name, dt_ns8 as f64 / 1e3, err8);
    } else {
        // sm_60 GP100 native HFMA2 / HADD2 FP16x2 GEMV
        let kh = emit_gemv_fp16x2_sm60();
        let va_kh = upload_kernel(&mut dev, stg, &kh)?;
        let k_h = 256usize;
        let x_h: Vec<u16> = (0..k_h).map(|i| f32_to_f16((((i * 7 + 3) % 15) as f32 - 7.0) * 0.03)).collect();
        let mut w_h = vec![0u16; n_gemv * k_h];
        let mut ref_h = vec![0.0f64; n_gemv];
        for r in 0..n_gemv {
            let mut acc = 0.0f64;
            for j in 0..k_h {
                let v = f32_to_f16((((r * 5 + j * 3) % 13) as f32 - 6.0) * 0.02);
                w_h[r * k_h + j] = v;
                acc += (f16_to_f32(v) as f64) * (f16_to_f32(x_h[j]) as f64);
            }
            ref_h[r] = acc;
        }
        let wb: Vec<u8> = w_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb: Vec<u8> = x_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_w = dev.alloc_vram(wb.len())?;
        let d_x = dev.alloc_vram(xb.len())?;
        let (vw, vx) = (dev.buf(d_w).gpu_va, dev.buf(d_x).gpu_va);
        upload_bytes(&mut dev, stg, vw, &wb)?;
        upload_bytes(&mut dev, stg, vx, &xb)?;
        let mut ph = [0u8; 32];
        ph[0..8].copy_from_slice(&vw.to_le_bytes());
        ph[8..16].copy_from_slice(&vx.to_le_bytes());
        ph[16..24].copy_from_slice(&va_yg.to_le_bytes());
        ph[24..28].copy_from_slice(&(n_gemv as u32).to_le_bytes());
        ph[28..32].copy_from_slice(&(k_h as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            va_kh, None, kh.regs, kh.barriers, kh.smem_bytes, 0,
            (((n_gemv as u32) + 7) / 8, 1, 1), (kh.block_x, 1, 1), &ph, 1,
        )?;
        let mut raw = vec![0u8; n_gemv * 4];
        download_bytes(&mut dev, stg, va_yg, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_h);
        if err > 2e-2 {
            return Err(format!("Gate 13 {} failed: max_abs={err:.3e}", kh.name));
        }
        println!("  [PASS] Gate 13 {:32} | {:6.2} us | max_abs={:.2e} (native sm_60 HFMA2 FP16x2)", kh.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 14: conv1d_silu_k4_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_conv1d_silu_k4_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let c_dim = 512usize;
        let inp: Vec<f32> = (0..c_dim).map(|i| (((i * 7 + 1) % 23) as f32 - 11.0) * 0.08).collect();
        let state: Vec<f32> = (0..3 * c_dim).map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.06).collect();
        let w: Vec<f32> = (0..c_dim * 4).map(|i| (((i * 13 + 3) % 17) as f32 - 8.0) * 0.07).collect();
        let mut ref_out = vec![0.0f64; c_dim];
        let mut ref_st = vec![0.0f64; 3 * c_dim];
        for c in 0..c_dim {
            let s0 = state[c] as f64;
            let s1 = state[c_dim + c] as f64;
            let s2 = state[2 * c_dim + c] as f64;
            let x = inp[c] as f64;
            let v = s0 * w[c * 4] as f64 + s1 * w[c * 4 + 1] as f64 + s2 * w[c * 4 + 2] as f64 + x * w[c * 4 + 3] as f64;
            ref_out[c] = silu_f64(v);
            ref_st[c] = s1;
            ref_st[c_dim + c] = s2;
            ref_st[2 * c_dim + c] = x;
        }
        let d_i = dev.alloc_vram(c_dim * 4)?;
        let d_s = dev.alloc_vram(3 * c_dim * 4)?;
        let d_w = dev.alloc_vram(c_dim * 4 * 4)?;
        let d_o = dev.alloc_vram(c_dim * 4)?;
        let (vi, vs, vw, vo) = (dev.buf(d_i).gpu_va, dev.buf(d_s).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_o).gpu_va);
        upload_bytes(&mut dev, stg, vi, &f32_to_bytes(&inp))?;
        upload_bytes(&mut dev, stg, vs, &f32_to_bytes(&state))?;
        upload_bytes(&mut dev, stg, vw, &f32_to_bytes(&w))?;
        let mut p = [0u8; 36];
        p[0..8].copy_from_slice(&vi.to_le_bytes());
        p[8..16].copy_from_slice(&vs.to_le_bytes());
        p[16..24].copy_from_slice(&vw.to_le_bytes());
        p[24..32].copy_from_slice(&vo.to_le_bytes());
        p[32..36].copy_from_slice(&(c_dim as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            ((c_dim as u32 + 255) / 256, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut ro = vec![0u8; c_dim * 4];
        let mut rs = vec![0u8; 3 * c_dim * 4];
        download_bytes(&mut dev, stg, vo, &mut ro)?;
        download_bytes(&mut dev, stg, vs, &mut rs)?;
        let err = max_abs_f64(&bytes_to_f32(&ro), &ref_out).max(max_abs_f64(&bytes_to_f32(&rs), &ref_st));
        if err > 1e-4 {
            return Err(format!("Gate 14 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 14 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 15: deltanet_step_d128_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_deltanet_step_d128_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let hk = 4usize;
        let hv = 8usize;
        let s_dim = 128usize;
        let eps = 1e-6f32;
        let qkv_len = (2 * hk + hv) * s_dim;
        let qkv: Vec<f32> = (0..qkv_len).map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.04).collect();
        let alpha: Vec<f32> = (0..hv).map(|i| -0.5 + (i as f32) * 0.1).collect();
        let beta: Vec<f32> = (0..hv).map(|i| -0.3 + (i as f32) * 0.15).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| 0.2 + (i as f32) * 0.05).collect();
        let ssm_a: Vec<f32> = (0..hv).map(|i| -0.15 - (i as f32) * 0.02).collect();
        let mut st_ref: Vec<f64> = (0..hv * s_dim * s_dim)
            .map(|i| ((((i * 17 + 3) % 23) as f32 - 11.0) * 0.01) as f64)
            .collect();
        let st_in: Vec<f32> = st_ref.iter().map(|&v| v as f32).collect();
        let mut out_ref = vec![0.0f64; hv * s_dim];
        for h in 0..hv {
            let kh = h % hk;
            let q_off = kh * s_dim;
            let k_off = (hk + kh) * s_dim;
            let v_off = (2 * hk + h) * s_dim;
            let qn_sq: f64 = (0..s_dim).map(|d| (qkv[q_off + d] as f64).powi(2)).sum();
            let kn_sq: f64 = (0..s_dim).map(|d| (qkv[k_off + d] as f64).powi(2)).sum();
            let q_scale = (1.0 / (qn_sq + eps as f64).sqrt()) / (s_dim as f64).sqrt();
            let k_scale = 1.0 / (kn_sq + eps as f64).sqrt();
            let qv: Vec<f64> = (0..s_dim).map(|d| (qkv[q_off + d] as f64) * q_scale).collect();
            let kv: Vec<f64> = (0..s_dim).map(|d| (qkv[k_off + d] as f64) * k_scale).collect();
            let g_dec = (softplus_f64(alpha[h] as f64 + dt_bias[h] as f64) * (ssm_a[h] as f64)).exp();
            let b_val = sigmoid_f64(beta[h] as f64);
            for j in 0..s_dim {
                let row_off = (h * s_dim + j) * s_dim;
                let mut sk = 0.0f64;
                for d in 0..s_dim {
                    st_ref[row_off + d] *= g_dec;
                    sk += st_ref[row_off + d] * kv[d];
                }
                let delta = b_val * ((qkv[v_off + j] as f64) - sk);
                let mut o = 0.0f64;
                for d in 0..s_dim {
                    st_ref[row_off + d] += delta * kv[d];
                    o += st_ref[row_off + d] * qv[d];
                }
                out_ref[h * s_dim + j] = o;
            }
        }
        let d_qkv = dev.alloc_vram(qkv.len() * 4)?;
        let d_al = dev.alloc_vram(hv * 4)?;
        let d_be = dev.alloc_vram(hv * 4)?;
        let d_dt = dev.alloc_vram(hv * 4)?;
        let d_sa = dev.alloc_vram(hv * 4)?;
        let d_st = dev.alloc_vram(st_in.len() * 4)?;
        let d_ou = dev.alloc_vram(hv * s_dim * 4)?;
        let (vqkv, val, vbe, vdt, vsa, vst, vou) = (
            dev.buf(d_qkv).gpu_va, dev.buf(d_al).gpu_va, dev.buf(d_be).gpu_va,
            dev.buf(d_dt).gpu_va, dev.buf(d_sa).gpu_va, dev.buf(d_st).gpu_va, dev.buf(d_ou).gpu_va,
        );
        upload_bytes(&mut dev, stg, vqkv, &f32_to_bytes(&qkv))?;
        upload_bytes(&mut dev, stg, val, &f32_to_bytes(&alpha))?;
        upload_bytes(&mut dev, stg, vbe, &f32_to_bytes(&beta))?;
        upload_bytes(&mut dev, stg, vdt, &f32_to_bytes(&dt_bias))?;
        upload_bytes(&mut dev, stg, vsa, &f32_to_bytes(&ssm_a))?;
        upload_bytes(&mut dev, stg, vst, &f32_to_bytes(&st_in))?;
        let mut p = [0u8; 68];
        p[0..8].copy_from_slice(&vqkv.to_le_bytes());
        p[8..16].copy_from_slice(&val.to_le_bytes());
        p[16..24].copy_from_slice(&vbe.to_le_bytes());
        p[24..32].copy_from_slice(&vdt.to_le_bytes());
        p[32..40].copy_from_slice(&vsa.to_le_bytes());
        p[40..48].copy_from_slice(&vst.to_le_bytes());
        p[48..56].copy_from_slice(&vou.to_le_bytes());
        p[56..60].copy_from_slice(&eps.to_le_bytes());
        p[60..64].copy_from_slice(&(hk as u32).to_le_bytes());
        p[64..68].copy_from_slice(&(hv as u32).to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (((hv * s_dim) as u32 + 7) / 8, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut ro = vec![0u8; hv * s_dim * 4];
        let mut rs = vec![0u8; st_in.len() * 4];
        download_bytes(&mut dev, stg, vou, &mut ro)?;
        download_bytes(&mut dev, stg, vst, &mut rs)?;
        let err = max_abs_f64(&bytes_to_f32(&ro), &out_ref).max(max_abs_f64(&bytes_to_f32(&rs), &st_ref));
        if err > 1e-4 {
            return Err(format!("Gate 15 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 15 {:32} | {:6.2} us | max_abs={:.2e} (out + state)", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 16: qwen35_head_norm_rope_d256_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_qwen35_head_norm_rope_d256_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let nh = 8usize;
        let stride = 512usize;
        let eps = 1e-6f32;
        let src: Vec<f32> = (0..nh * stride).map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.05).collect();
        let w: Vec<f32> = (0..256).map(|i| 0.7 + (i % 17) as f32 * 0.03).collect();
        let (cos_tbl, sin_tbl) = build_partial_rope_tables(16, 64, 10_000_000.0);
        let pos = 7usize;
        let cos = &cos_tbl[pos * 32..(pos + 1) * 32];
        let sin = &sin_tbl[pos * 32..(pos + 1) * 32];
        let mut ref_out = vec![0.0f64; nh * 256];
        for h in 0..nh {
            let ss: f64 = (0..256).map(|d| (src[h * stride + d] as f64).powi(2)).sum();
            let inv = 1.0 / (ss / 256.0 + eps as f64).sqrt();
            let normed: Vec<f64> = (0..256).map(|d| (src[h * stride + d] as f64) * inv * (w[d] as f64)).collect();
            for j in 0..32 {
                let c = cos[j] as f64;
                let s = sin[j] as f64;
                ref_out[h * 256 + j] = normed[j] * c - normed[j + 32] * s;
                ref_out[h * 256 + j + 32] = normed[j + 32] * c + normed[j] * s;
            }
            for d in 64..256 {
                ref_out[h * 256 + d] = normed[d];
            }
        }
        let d_s = dev.alloc_vram(src.len() * 4)?;
        let d_w = dev.alloc_vram(256 * 4)?;
        let d_c = dev.alloc_vram(32 * 4)?;
        let d_sn = dev.alloc_vram(32 * 4)?;
        let d_o = dev.alloc_vram(nh * 256 * 4)?;
        let (vs, vw, vc, vsn, vo) = (
            dev.buf(d_s).gpu_va, dev.buf(d_w).gpu_va, dev.buf(d_c).gpu_va, dev.buf(d_sn).gpu_va, dev.buf(d_o).gpu_va,
        );
        upload_bytes(&mut dev, stg, vs, &f32_to_bytes(&src))?;
        upload_bytes(&mut dev, stg, vw, &f32_to_bytes(&w))?;
        upload_bytes(&mut dev, stg, vc, &f32_to_bytes(cos))?;
        upload_bytes(&mut dev, stg, vsn, &f32_to_bytes(sin))?;
        let mut p = [0u8; 48];
        p[0..8].copy_from_slice(&vs.to_le_bytes());
        p[8..16].copy_from_slice(&vw.to_le_bytes());
        p[16..24].copy_from_slice(&vc.to_le_bytes());
        p[24..32].copy_from_slice(&vsn.to_le_bytes());
        p[32..40].copy_from_slice(&vo.to_le_bytes());
        p[40..44].copy_from_slice(&(stride as u32).to_le_bytes());
        p[44..48].copy_from_slice(&eps.to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (nh as u32, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; nh * 256 * 4];
        download_bytes(&mut dev, stg, vo, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 16 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 16 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 17: attention_decode_d256_gated_sm6x
    // -------------------------------------------------------------------------
    {
        let k = emit_attention_decode_d256_gated_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let nh = 8usize;
        let nkv = 2usize;
        let gqa_ratio = 4usize;
        let seq_len = 19usize;
        let scale = 1.0f32 / 16.0f32;
        let q: Vec<f32> = (0..nh * 256).map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.05).collect();
        let kc: Vec<f32> = (0..seq_len * nkv * 256).map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.05).collect();
        let vc: Vec<f32> = (0..seq_len * nkv * 256).map(|i| (((i * 13 + 1) % 17) as f32 - 8.0) * 0.05).collect();
        let q_full: Vec<f32> = (0..nh * 512).map(|i| (((i * 17 + 7) % 29) as f32 - 14.0) * 0.07).collect();
        let mut ref_out = vec![0.0f64; nh * 256];
        for h in 0..nh {
            let kvh = h / gqa_ratio;
            let mut scores = vec![0.0f64; seq_len];
            let mut mx = f64::NEG_INFINITY;
            for t in 0..seq_len {
                let mut dot = 0.0f64;
                for d in 0..256 {
                    dot += (q[h * 256 + d] as f64) * (kc[(t * nkv + kvh) * 256 + d] as f64);
                }
                let s = dot * (scale as f64);
                scores[t] = s;
                if s > mx { mx = s; }
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let denom: f64 = exps.iter().sum();
            for d in 0..256 {
                let mut acc = 0.0f64;
                for t in 0..seq_len {
                    acc += (exps[t] / denom) * (vc[(t * nkv + kvh) * 256 + d] as f64);
                }
                let gate = sigmoid_f64(q_full[h * 512 + 256 + d] as f64);
                ref_out[h * 256 + d] = acc * gate;
            }
        }
        let d_q = dev.alloc_vram(q.len() * 4)?;
        let d_k = dev.alloc_vram(kc.len() * 4)?;
        let d_v = dev.alloc_vram(vc.len() * 4)?;
        let d_qf = dev.alloc_vram(q_full.len() * 4)?;
        let d_o = dev.alloc_vram(nh * 256 * 4)?;
        let (vq, vk, vv, vqf, vo) = (
            dev.buf(d_q).gpu_va, dev.buf(d_k).gpu_va, dev.buf(d_v).gpu_va, dev.buf(d_qf).gpu_va, dev.buf(d_o).gpu_va,
        );
        upload_bytes(&mut dev, stg, vq, &f32_to_bytes(&q))?;
        upload_bytes(&mut dev, stg, vk, &f32_to_bytes(&kc))?;
        upload_bytes(&mut dev, stg, vv, &f32_to_bytes(&vc))?;
        upload_bytes(&mut dev, stg, vqf, &f32_to_bytes(&q_full))?;
        let mut p = [0u8; 56];
        p[0..8].copy_from_slice(&vq.to_le_bytes());
        p[8..16].copy_from_slice(&vk.to_le_bytes());
        p[16..24].copy_from_slice(&vv.to_le_bytes());
        p[24..32].copy_from_slice(&vqf.to_le_bytes());
        p[32..40].copy_from_slice(&vo.to_le_bytes());
        p[40..44].copy_from_slice(&(seq_len as u32).to_le_bytes());
        p[44..48].copy_from_slice(&(nkv as u32).to_le_bytes());
        p[48..52].copy_from_slice(&(gqa_ratio as u32).to_le_bytes());
        p[52..56].copy_from_slice(&scale.to_le_bytes());
        let dt_ns = dev.launch_compute(
            prog_va, None, k.regs, k.barriers, k.smem_bytes, 0,
            (nh as u32, 1, 1), (k.block_x, 1, 1), &p, 1,
        )?;
        let mut raw = vec![0u8; nh * 256 * 4];
        download_bytes(&mut dev, stg, vo, &mut raw)?;
        let err = max_abs_f64(&bytes_to_f32(&raw), &ref_out);
        if err > 1e-4 {
            return Err(format!("Gate 17 {} failed: max_abs={err:.3e}", k.name));
        }
        println!("  [PASS] Gate 17 {:32} | {:6.2} us | max_abs={:.2e}", k.name, dt_ns as f64 / 1e3, err);
    }

    // -------------------------------------------------------------------------
    // Gate 18: argmax_stage1_sm6x + argmax_stage2_sm6x (248,320 Qwen3.5 vocab)
    // -------------------------------------------------------------------------
    {
        let k1 = emit_argmax_stage1_sm6x(target);
        let k2 = emit_argmax_stage2_sm6x(target);
        let va_k1 = upload_kernel(&mut dev, stg, &k1)?;
        let va_k2 = upload_kernel(&mut dev, stg, &k2)?;
        let vocab = 248_320usize;
        let win_idx = 197_531usize;
        let win_val = 42.625f32;
        let mut logits: Vec<f32> = (0..vocab).map(|i| (((i * 31 + 17) % 1000) as f32) * 0.01 - 5.0).collect();
        logits[win_idx] = win_val;
        let d_l = dev.alloc_vram(vocab * 4)?;
        let d_pv = dev.alloc_vram(256 * 4)?;
        let d_pi = dev.alloc_vram(256 * 4)?;
        let d_out = dev.alloc_vram(16)?;
        let (vl, vpv, vpi, vout) = (dev.buf(d_l).gpu_va, dev.buf(d_pv).gpu_va, dev.buf(d_pi).gpu_va, dev.buf(d_out).gpu_va);
        upload_bytes(&mut dev, stg, vl, &f32_to_bytes(&logits))?;
        let mut p1 = [0u8; 28];
        p1[0..8].copy_from_slice(&vl.to_le_bytes());
        p1[8..16].copy_from_slice(&vpv.to_le_bytes());
        p1[16..24].copy_from_slice(&vpi.to_le_bytes());
        p1[24..28].copy_from_slice(&(vocab as u32).to_le_bytes());
        let mut p2 = [0u8; 24];
        p2[0..8].copy_from_slice(&vpv.to_le_bytes());
        p2[8..16].copy_from_slice(&vpi.to_le_bytes());
        p2[16..24].copy_from_slice(&vout.to_le_bytes());
        let t1 = dev.launch_compute(va_k1, None, k1.regs, k1.barriers, k1.smem_bytes, 0, (256, 1, 1), (k1.block_x, 1, 1), &p1, 1)?;
        let t2 = dev.launch_compute(va_k2, None, k2.regs, k2.barriers, k2.smem_bytes, 0, (1, 1, 1), (k2.block_x, 1, 1), &p2, 1)?;
        let mut out_b = [0u8; 8];
        download_bytes(&mut dev, stg, vout, &mut out_b)?;
        let got_idx = u32::from_le_bytes(out_b[0..4].try_into().unwrap()) as usize;
        let got_val = f32::from_le_bytes(out_b[4..8].try_into().unwrap());
        if got_idx != win_idx || (got_val - win_val).abs() > 1e-6 {
            return Err(format!("Gate 18 argmax failed: got=({got_idx}, {got_val}) want=({win_idx}, {win_val})"));
        }
        println!(
            "  [PASS] Gate 18 {:32} | {:6.2} us | exact idx={got_idx} val={got_val:.3}",
            format!("argmax_stage1+2_{}", target.arch_tag()),
            (t1 + t2) as f64 / 1e3,
        );
    }

    // -------------------------------------------------------------------------
    // VRAM Memory Bandwidth Benchmark (Real HBM2 / GDDR5 / GDDR5X saturation)
    // -------------------------------------------------------------------------
    println!("\n--- Pascal VRAM Bandwidth Benchmark (theoretical peak = {:.0} GB/s) ---", peak_gbs);
    let bw_iters = 64usize;
    {
        // Q4_G32 GEMV 4096 x 12288 (25.17 MiB qs + 6.29 MiB dm = 31.46 MiB read per launch!)
        let k = emit_gemv_q4g32_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let bn = 4096usize;
        let bk = 12288usize;
        let qs_sz = bn * (bk / 2);
        let dm_sz = bn * (bk / 32) * 4;
        let d_qs = dev.alloc_vram(qs_sz)?;
        let d_dm = dev.alloc_vram(dm_sz)?;
        let d_x = dev.alloc_vram(bk * 4)?;
        let d_y = dev.alloc_vram(bn * 4)?;
        let mut p = [0u8; 40];
        p[0..8].copy_from_slice(&dev.buf(d_qs).gpu_va.to_le_bytes());
        p[8..16].copy_from_slice(&dev.buf(d_dm).gpu_va.to_le_bytes());
        p[16..24].copy_from_slice(&dev.buf(d_x).gpu_va.to_le_bytes());
        p[24..32].copy_from_slice(&dev.buf(d_y).gpu_va.to_le_bytes());
        p[32..36].copy_from_slice(&(bn as u32).to_le_bytes());
        p[36..40].copy_from_slice(&(bk as u32).to_le_bytes());
        let grid = ((bn as u32 + 7) / 8, 1, 1);
        let _ = dev.launch_compute(prog_va, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (k.block_x, 1, 1), &p, 8)?;
        let dt_ns = dev.launch_compute(prog_va, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (k.block_x, 1, 1), &p, bw_iters)?;
        let bytes = (qs_sz + dm_sz + bk * 4 + bn * 4) as f64;
        let avg_us = (dt_ns as f64) / (bw_iters as f64) / 1e3;
        let gbs = bytes / (avg_us * 1e-6) / 1e9;
        println!(
            "  [BENCH] {:30} 4096x12288 | {:7.2} us | {:6.1} GB/s ({:4.1}% of {:.0} GB/s peak)",
            k.name, avg_us, gbs, 100.0 * gbs / peak_gbs, peak_gbs
        );
    }
    {
        // BF16 GEMV 4096 x 4096 (33.55 MiB weight read per launch)
        let k = emit_gemv_bf16_sm6x(target);
        let prog_va = upload_kernel(&mut dev, stg, &k)?;
        let bn = 4096usize;
        let bk = 4096usize;
        let w_sz = bn * bk * 2;
        let d_w = dev.alloc_vram(w_sz)?;
        let d_x = dev.alloc_vram(bk * 4)?;
        let d_y = dev.alloc_vram(bn * 4)?;
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&dev.buf(d_w).gpu_va.to_le_bytes());
        p[8..16].copy_from_slice(&dev.buf(d_x).gpu_va.to_le_bytes());
        p[16..24].copy_from_slice(&dev.buf(d_y).gpu_va.to_le_bytes());
        p[24..28].copy_from_slice(&(bn as u32).to_le_bytes());
        p[28..32].copy_from_slice(&(bk as u32).to_le_bytes());
        let grid = ((bn as u32 + 7) / 8, 1, 1);
        let _ = dev.launch_compute(prog_va, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (k.block_x, 1, 1), &p, 8)?;
        let dt_ns = dev.launch_compute(prog_va, None, k.regs, k.barriers, k.smem_bytes, 0, grid, (k.block_x, 1, 1), &p, bw_iters)?;
        let bytes = (w_sz + bk * 4 + bn * 4) as f64;
        let avg_us = (dt_ns as f64) / (bw_iters as f64) / 1e3;
        let gbs = bytes / (avg_us * 1e-6) / 1e9;
        println!(
            "  [BENCH] {:30}  4096x4096 | {:7.2} us | {:6.1} GB/s ({:4.1}% of {:.0} GB/s peak)",
            k.name, avg_us, gbs, 100.0 * gbs / peak_gbs, peak_gbs
        );
    }

    println!(
        "\n[PASS] ALL {} live-silicon {fam_name} ({}) verification gates PASSED (max_abs <= 1e-4, {qmd_name}, 0 CUDA)!",
        if target.is_maxwell() { 17 } else { 18 },
        target.arch_tag()
    );
    Ok(())
}

/// CLI runner for Qwen3.5 GGUF/SafeTensors generation & `tg128` benchmark on NVIDIA Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`).
#[allow(clippy::too_many_arguments)]
pub fn run_pascal_qwen35_cli(
    gpu: Option<usize>,
    model_path: &str,
    prompt: &str,
    max_new: usize,
    bench_tg: usize,
    req_max_seq: usize,
    bench_only: bool,
    kv_mode: dyalith_kv::kv_policy::KvCacheMode,
    embd_mmap_mode: dyalith_kv::kv_policy::EmbdMmapMode,
) -> Result<(), String> {
    let mut dev = VoltaDevice::open_maxwell_or_pascal(gpu)?;
    let default_seq = default_sm6x_max_seq_for_vram(dev.family(), dev.card.fb_mib);
    let max_seq = if kv_mode == dyalith_kv::kv_policy::KvCacheMode::Fp32 {
        if req_max_seq > 0 && req_max_seq <= 65_536 {
            req_max_seq.min(default_seq.saturating_mul(2).max(4096))
        } else {
            default_seq
        }
    } else if req_max_seq > 0 {
        req_max_seq.clamp(1024, 262_144)
    } else {
        default_seq
    };
    let target = match dev.family() {
        GpuArchFamily::MaxwellSm50 => PascalTarget::Sm50,
        GpuArchFamily::MaxwellSm52 => PascalTarget::Sm52,
        GpuArchFamily::PascalSm60 => PascalTarget::Sm60,
        GpuArchFamily::PascalSm61 => PascalTarget::Sm61,
        other => return Err(format!("expected Maxwell/Pascal GPU, opened {other:?}")),
    };
    let fam_name = if target.is_maxwell() { "Maxwell" } else { "Pascal" };
    println!(
        "=== Dyalith {fam_name} ({}) Qwen3.5 Bare-Metal Runner (ZERO CUDA) ===",
        target.arch_tag()
    );
    println!(
        "  GPU   : /dev/nvidia{} ({}, {} MiB, SMs={}, peak {:.0} GB/s)",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib,
        dev.sm_count(),
        dev.card.estimated_mem_bw_gbs(),
    );
    println!("  Model : {model_path} (max_seq={max_seq})");

    let mut eng = Sm6xQwen35Engine::load_model_with_options(
        &mut dev,
        model_path,
        max_seq,
        kv_mode,
        embd_mmap_mode,
    )?;
    println!(
        "  Loaded: {:.2} GiB weights + {:.1} MiB state in {:.2}s | {} layers ({} ops/tok) | AllReduce={:?}",
        eng.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.total_state_bytes as f64 / (1024.0 * 1024.0),
        eng.load_time_s,
        eng.cfg.num_layers,
        eng.ops_per_decode_token(),
        eng.allreduce_mode(),
    );

    if !bench_only {
        let n_gen = max_new.clamp(16, 256);
        let chat_prompt = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let toks = eng.tokenizer.encode(&chat_prompt);
        println!("\n--- Chat Generation ({} prompt tokens, max {} generated) ---", toks.len(), n_gen);
        eng.reset_state(&mut dev)?;
        let t_prefill = Instant::now();
        let mut pos = 0u32;
        let mut next_tok = 0u32;
        for (i, &t) in toks.iter().enumerate() {
            let (nt, _) = eng.step_token(&mut dev, t, pos, i + 1 == toks.len(), true)?;
            next_tok = nt;
            pos += 1;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        let t_gen = Instant::now();
        let mut gen_ids = Vec::with_capacity(n_gen);
        for _ in 0..n_gen {
            if eng.is_eos(next_tok) {
                break;
            }
            gen_ids.push(next_tok);
            let (nt, _) = eng.step_token(&mut dev, next_tok, pos, true, true)?;
            next_tok = nt;
            pos += 1;
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        let tok_s = (gen_ids.len() as f64) / gen_s;
        let gbs = (eng.total_weight_bytes as f64 * gen_ids.len() as f64) / gen_s / 1e9;
        println!("  Output:\n{}", eng.tokenizer.decode(&gen_ids));
        println!(
            "  [GEN] Prefill: {} toks in {:.1} ms ({:.1} tok/s) | Decode: {} toks in {:.2}s => {:.2} tok/s ({:.1} GB/s effective)",
            toks.len(),
            prefill_ms,
            toks.len() as f64 / (prefill_ms * 1e-3),
            gen_ids.len(),
            gen_s,
            tok_s,
            gbs,
        );
    }

    let n_bench = bench_tg.clamp(16, 256);
    println!("\n--- TG{n_bench} Decode Benchmark (Pascal {}, TP=1 Zero-AR) ---", target.arch_tag());
    eng.reset_state(&mut dev)?;
    let mut pos = 0u32;
    let (mut tok, _) = eng.step_token(&mut dev, 760, pos, true, true)?;
    pos += 1;
    for _ in 0..4 {
        let (nt, _) = eng.step_token(&mut dev, tok, pos, true, true)?;
        tok = nt;
        pos += 1;
    }
    let t0 = Instant::now();
    for _ in 0..n_bench {
        let (nt, _) = eng.step_token(&mut dev, tok, pos, true, true)?;
        tok = nt;
        pos += 1;
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let wall_tok_s = (n_bench as f64) / wall_s;
    let wall_gbs = (eng.total_weight_bytes as f64 * n_bench as f64) / wall_s / 1e9;
    let peak_gbs = dev.card.estimated_mem_bw_gbs();
    println!(
        "  [TG{n_bench}] Wall-clock: {:.2} tok/s ({:.2} ms/tok) | Effective BW: {:.1} GB/s ({:.1}% of {:.0} GB/s peak)",
        wall_tok_s,
        1000.0 / wall_tok_s,
        wall_gbs,
        100.0 * wall_gbs / peak_gbs,
        peak_gbs,
    );
    Ok(())
}
