//! Ada Lovelace (`sm_89`: RTX 4090 / 4080 / 4070 / 4060, L40S, L4, RTX 6000 Ada)
//! static SASS audit CLI (`--audit-sass-sm89`) and live-silicon verifier (`--verify-ada`).
//!
//! Current status: static audit + nvdisasm check; tested on NVIDIA L4 (sm_89).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero runtime CUDA.

use std::collections::HashMap;
use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_engine::qwen35_ada::{build_ada_runtime_plan, ADA_VERIFICATION_STATUS};
use dyalith_hal_nvrm::volta_dev::{enumerate_cards, VoltaDevice};
use dyalith_isa_sm89::audit_sass_sm89::audit_kernel_sm89;
use dyalith_isa_sm89::backend::Sm89Backend;
use dyalith_isa_sm89::kernels_sm89::all_sm89_kernels;
use dyalith_isa_sm89::sass_sm89::GeneratedKernelSm89;
use dyalith_kv::kv_policy::{EmbdMmapMode, KvCacheMode};
use dyalith_runtime::arch_dispatch::select_ada_allreduce_mode;

/// Run static audit over all pure-Rust Ada Lovelace `sm_89` kernels (`--audit-sass-sm89`).
pub fn run_audit_sass_sm89_cli() -> Result<(), String> {
    let kernels = all_sm89_kernels();
    println!(
        "=== Dyalith Ada Lovelace (sm_89) Static SASS Audit ({} kernels) ===",
        kernels.len()
    );
    println!("  Status: {ADA_VERIFICATION_STATUS}");

    let mut total_violations = 0usize;
    let mut total_insns = 0usize;
    for k in &kernels {
        let rep = audit_kernel_sm89(k);
        total_insns += rep.insn_count;
        if rep.ok() {
            println!(
                "  [OK] {:<32} {:>4} B ({:>3} insns) regs={:>2}/{:>2} qmma={} hmma={} imma={} ldgsts={} idp4a={}",
                rep.name,
                rep.code_bytes,
                rep.insn_count,
                rep.max_gpr_used,
                rep.declared_regs,
                rep.qmma_count,
                rep.hmma_count,
                rep.imma_count,
                rep.ldgsts_count,
                rep.idp4a_count
            );
        } else {
            total_violations += rep.violations.len();
            println!("  [FAIL] {} ({} violations)", rep.name, rep.violations.len());
            for v in &rep.violations {
                println!("    - {v}");
            }
        }
    }

    if total_violations > 0 {
        return Err(format!(
            "sm_89 static SASS audit failed with {total_violations} violation(s)"
        ));
    }
    println!(
        "[PASS] All {} pure-Rust sm_89 kernels ({total_insns} 128-bit instructions) passed static audit with 0 violations!",
        kernels.len()
    );
    println!("  Status: {ADA_VERIFICATION_STATUS}");
    Ok(())
}

struct UploadedKernel {
    va: u64,
    regs: u32,
    barriers: u32,
    smem_bytes: u32,
    block_x: u16,
}

fn upload_all_sm89_kernels(
    dev: &mut VoltaDevice,
    kernels: &[GeneratedKernelSm89],
) -> Result<(usize, HashMap<String, UploadedKernel>), String> {
    let mut slab = Vec::new();
    let mut offs = Vec::with_capacity(kernels.len());
    for k in kernels {
        Sm89Backend
            .audit_kernel(k)
            .map_err(|vs| format!("sm_89 audit failed for {}: {vs:?}", k.name))?;
        let pad = (256 - (slab.len() % 256)) % 256;
        slab.resize(slab.len() + pad, 0);
        offs.push(slab.len());
        slab.extend_from_slice(&k.code);
    }
    let alloc_bytes = slab.len().max(4096);
    let code_id = dev.alloc_vram(alloc_bytes)?;
    let stg_id = dev.alloc_sysmem(alloc_bytes)?;
    dev.buf_mut(stg_id).as_mut_slice()[..slab.len()].copy_from_slice(&slab);
    let dst_va = dev.buf(code_id).gpu_va;
    let src_va = dev.buf(stg_id).gpu_va;
    dev.dma_copy(dst_va, src_va, slab.len())?;

    let mut map = HashMap::with_capacity(kernels.len());
    for (k, off) in kernels.iter().zip(offs.into_iter()) {
        map.insert(
            k.name.clone(),
            UploadedKernel {
                va: dst_va + off as u64,
                regs: k.regs,
                barriers: k.barriers,
                smem_bytes: k.smem_bytes,
                block_x: k.block_x as u16,
            },
        );
    }
    Ok((code_id, map))
}

fn run_tc_smoke_128(
    dev: &mut VoltaDevice,
    k: &UploadedKernel,
    a_fill_byte: u8,
    b_fill_byte: u8,
    expected_f32: Option<f32>,
    expected_i32: Option<i32>,
    label: &str,
) -> Result<(), String> {
    let a_id = dev.alloc_vram(4096)?;
    let b_id = dev.alloc_vram(4096)?;
    let d_id = dev.alloc_vram(4096)?;
    let stg_id = dev.alloc_sysmem(4096)?;

    // Fill A (512 B) and B (256 B) with constant test elements.
    dev.buf_mut(stg_id).as_mut_slice()[..512].fill(a_fill_byte);
    let (a_va, b_va, d_va, stg_va) = (
        dev.buf(a_id).gpu_va,
        dev.buf(b_id).gpu_va,
        dev.buf(d_id).gpu_va,
        dev.buf(stg_id).gpu_va,
    );
    dev.dma_copy(a_va, stg_va, 512)?;
    dev.buf_mut(stg_id).as_mut_slice()[..256].fill(b_fill_byte);
    dev.dma_copy(b_va, stg_va, 256)?;
    dev.buf_mut(stg_id).as_mut_slice()[..512].fill(0);
    dev.dma_copy(d_va, stg_va, 512)?;

    let mut params = [0u8; 24];
    params[0..8].copy_from_slice(&a_va.to_le_bytes());
    params[8..16].copy_from_slice(&b_va.to_le_bytes());
    params[16..24].copy_from_slice(&d_va.to_le_bytes());
    dev.launch_compute(
        k.va,
        None,
        k.regs,
        k.barriers,
        k.smem_bytes,
        0,
        (1, 1, 1),
        (k.block_x, 1, 1),
        &params,
        1,
    )?;

    dev.dma_copy(stg_va, d_va, 512)?;
    let out = &dev.buf(stg_id).as_slice()[..512];
    if let Some(exp) = expected_f32 {
        for i in 0..128 {
            let v = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if !v.is_finite() || (v - exp).abs() > 0.05 {
                return Err(format!("{label} mismatch at [{i}]: got {v}, expected {exp}"));
            }
        }
    } else if let Some(exp) = expected_i32 {
        for i in 0..128 {
            let v = i32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if v != exp {
                return Err(format!("{label} mismatch at [{i}]: got {v}, expected {exp}"));
            }
        }
    }
    println!("  [PASS] {label} (128/128 outputs exact)");
    Ok(())
}

/// Live-silicon verification suite ready for RTX 4090 / RTX 4060 / L40S / RTX 6000 Ada (`--verify-ada`).
pub fn run_verify_ada(gpu: Option<usize>) -> Result<(), String> {
    let all_cards = enumerate_cards()?;
    let ada_cards: Vec<_> = all_cards.iter().filter(|c| c.is_ada()).cloned().collect();
    if ada_cards.is_empty() {
        return Err(format!(
            "no NVIDIA Ada Lovelace (sm_89) GPU detected via /dev/nvidiactl (build status: {ADA_VERIFICATION_STATUS})"
        ));
    }

    let mut dev = VoltaDevice::open_ada(gpu)?;
    let (cc_maj, cc_min) = dev.card.compute_capability().unwrap_or((8, 9));
    let (um_cls, gf_cls, cp_cls, dm_cls) = dev.rm_classes();
    let link_w = dev.card.pcie_link_width();
    let link_spd = dev.card.pcie_link_speed().unwrap_or_else(|| "unknown".into());
    let tp1_ar = select_ada_allreduce_mode(std::slice::from_ref(&dev.card), false, link_w, false);
    let multi_ar = select_ada_allreduce_mode(
        &ada_cards,
        ada_cards.iter().all(|c| c.supports_bar1_p2p_hint()),
        ada_cards.iter().filter_map(|c| c.pcie_link_width()).min(),
        false,
    );

    println!("=== Dyalith Ada Lovelace (sm_89) Live Silicon Verification (ZERO CUDA) ===");
    println!(
        "  GPU       : /dev/nvidia{} ({}, CC {cc_maj}.{cc_min}, {} MiB, SMs={}, peak {:.0} GB/s)",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib,
        dev.sm_count(),
        dev.card.estimated_mem_bw_gbs()
    );
    println!(
        "  RM Classes: USERMODE=0x{um_cls:04x} GPFIFO=0x{gf_cls:04x} COMPUTE=0x{cp_cls:04x} DMA=0x{dm_cls:04x} (QMDV03_00, sass=0x{:02x})",
        dev.sass_version()
    );
    let link_w_str = link_w
        .map(|w| format!("x{w}"))
        .unwrap_or_else(|| "unknown".into());
    println!(
        "  PCIe/AR   : link={link_w_str} @ {link_spd}, TP=1={tp1_ar:?}, fleet({} cards)={multi_ar:?}",
        ada_cards.len()
    );

    let sample_plan = build_ada_runtime_plan(
        std::slice::from_ref(&dev.card),
        false,
        link_w,
        false,
        6_400 * 1024 * 1024,
        1_024 * 1024 * 1024,
        8,
        4,
        256,
        4_096,
        KvCacheMode::Auto,
        EmbdMmapMode::Auto,
    )?;
    println!(
        "  Budget    : {}, {}, exl3_8gb={}, spill={} B",
        sample_plan.kv_plan.format_log_line(dev.card.fb_mib * 1024 * 1024),
        sample_plan.embd_plan.format_log_line(),
        sample_plan.exl3_8gb_mode,
        sample_plan.est_local_mem_spill_bytes
    );

    let kernels = all_sm89_kernels();
    let (_code_id, kmap) = upload_all_sm89_kernels(&mut dev, &kernels)?;
    println!("  Uploaded  : {} statically-audited sm_89 kernels", kmap.len());

    // 1. smoke_write_tid_sm89
    {
        let k = &kmap["smoke_write_tid_sm89"];
        let n: u32 = 256;
        let magic: u32 = 0x5A00_8900;
        let out_id = dev.alloc_vram(4096)?;
        let stg_id = dev.alloc_sysmem(4096)?;
        let (out_va, stg_va) = (dev.buf(out_id).gpu_va, dev.buf(stg_id).gpu_va);
        let mut params = [0u8; 16];
        params[0..8].copy_from_slice(&out_va.to_le_bytes());
        params[8..12].copy_from_slice(&n.to_le_bytes());
        params[12..16].copy_from_slice(&magic.to_le_bytes());
        dev.launch_compute(
            k.va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (n / 32, 1, 1),
            (k.block_x, 1, 1),
            &params,
            1,
        )?;
        dev.dma_copy(stg_va, out_va, (n as usize) * 4)?;
        let out = dev.buf(stg_id).as_slice();
        for i in 0..n {
            let v = u32::from_le_bytes(out[i as usize * 4..i as usize * 4 + 4].try_into().unwrap());
            let exp = i + magic;
            if v != exp {
                return Err(format!("smoke_write_tid_sm89 mismatch at [{i}]: got 0x{v:08x}, expected 0x{exp:08x}"));
            }
        }
        println!("  [PASS] smoke_write_tid_sm89 ({n}/{n} threads exact)");
    }

    // 2. vec_add_f32_sm89
    {
        let k = &kmap["vec_add_f32_sm89"];
        let n: u32 = 256;
        let a_id = dev.alloc_vram(4096)?;
        let b_id = dev.alloc_vram(4096)?;
        let o_id = dev.alloc_vram(4096)?;
        let stg_id = dev.alloc_sysmem(4096)?;
        let (a_va, b_va, o_va, stg_va) = (
            dev.buf(a_id).gpu_va,
            dev.buf(b_id).gpu_va,
            dev.buf(o_id).gpu_va,
            dev.buf(stg_id).gpu_va,
        );
        for i in 0..n {
            let v = (i as f32) * 0.5;
            dev.buf_mut(stg_id).as_mut_slice()[i as usize * 4..i as usize * 4 + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        dev.dma_copy(a_va, stg_va, (n as usize) * 4)?;
        for i in 0..n {
            let v = (i as f32) * 1.25 - 3.0;
            dev.buf_mut(stg_id).as_mut_slice()[i as usize * 4..i as usize * 4 + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        dev.dma_copy(b_va, stg_va, (n as usize) * 4)?;
        let mut params = [0u8; 28];
        params[0..8].copy_from_slice(&a_va.to_le_bytes());
        params[8..16].copy_from_slice(&b_va.to_le_bytes());
        params[16..24].copy_from_slice(&o_va.to_le_bytes());
        params[24..28].copy_from_slice(&n.to_le_bytes());
        let grid_x = (n + (k.block_x as u32) - 1) / (k.block_x as u32);
        dev.launch_compute(
            k.va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (grid_x, 1, 1),
            (k.block_x, 1, 1),
            &params,
            1,
        )?;
        dev.dma_copy(stg_va, o_va, (n as usize) * 4)?;
        let out = dev.buf(stg_id).as_slice();
        for i in 0..n {
            let v = f32::from_le_bytes(out[i as usize * 4..i as usize * 4 + 4].try_into().unwrap());
            let exp = (i as f32) * 1.75 - 3.0;
            if (v - exp).abs() > 1e-4 {
                return Err(format!("vec_add_f32_sm89 mismatch at [{i}]: got {v}, expected {exp}"));
            }
        }
        println!("  [PASS] vec_add_f32_sm89 ({n}/{n} elements exact)");
    }

    // 3. Async copy (cp.async / LDGSTS.E.BYPASS.128) — isolates LDGSTS+LDGDEPBAR+DEPBAR.LE+LDS+STG
    {
        let k = &kmap["cp_async_copy_sm89"];
        let n_vec4: u32 = 32;
        let bytes = (n_vec4 as usize) * 16;
        let src_id = dev.alloc_vram(4096)?;
        let dst_id = dev.alloc_vram(4096)?;
        let stg_id = dev.alloc_sysmem(4096)?;
        let (src_va, dst_va, stg_va) = (
            dev.buf(src_id).gpu_va,
            dev.buf(dst_id).gpu_va,
            dev.buf(stg_id).gpu_va,
        );
        let src_data: Vec<u8> = (0..bytes).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        dev.buf_mut(stg_id).as_mut_slice()[..bytes].copy_from_slice(&src_data);
        dev.dma_copy(src_va, stg_va, bytes)?;
        dev.buf_mut(stg_id).as_mut_slice()[..bytes].fill(0);
        dev.dma_copy(dst_va, stg_va, bytes)?;
        let mut params = [0u8; 20];
        params[0..8].copy_from_slice(&src_va.to_le_bytes());
        params[8..16].copy_from_slice(&dst_va.to_le_bytes());
        params[16..20].copy_from_slice(&n_vec4.to_le_bytes());
        dev.launch_compute(
            k.va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (1, 1, 1),
            (k.block_x, 1, 1),
            &params,
            1,
        )?;
        dev.dma_copy(stg_va, dst_va, bytes)?;
        if &dev.buf(stg_id).as_slice()[..bytes] != src_data.as_slice() {
            return Err("cp_async_copy_sm89 byte mismatch".into());
        }
        println!("  [PASS] cp_async_copy_sm89 LDGSTS.E.BYPASS.128 ({bytes}/{bytes} bytes exact)");
    }

    // 4. Tensor Core smokes: all 4 FP8 QMMA variants, FP16 HMMA, BF16 HMMA, INT8 IMMA
    // E4M3 1.0 = 0x38, E5M2 1.0 = 0x3C, INT8 1 = 0x01
    run_tc_smoke_128(
        &mut dev,
        &kmap["fp8_qmma_16832_e4m3_sm89"],
        0x38,
        0x38,
        Some(32.0),
        None,
        "fp8_qmma_16832_e4m3_sm89",
    )?;
    run_tc_smoke_128(
        &mut dev,
        &kmap["fp8_qmma_16832_e5m2_sm89"],
        0x3C,
        0x3C,
        Some(32.0),
        None,
        "fp8_qmma_16832_e5m2_sm89",
    )?;
    run_tc_smoke_128(
        &mut dev,
        &kmap["fp8_qmma_16832_e4m3_e5m2_sm89"],
        0x38,
        0x3C,
        Some(32.0),
        None,
        "fp8_qmma_16832_e4m3_e5m2_sm89",
    )?;
    run_tc_smoke_128(
        &mut dev,
        &kmap["fp8_qmma_16832_e5m2_e4m3_sm89"],
        0x3C,
        0x38,
        Some(32.0),
        None,
        "fp8_qmma_16832_e5m2_e4m3_sm89",
    )?;
    // FP16 1.0 = 0x3C00, BF16 1.0 = 0x3F80
    for (kname, one_bits) in [
        ("hmma_16816_f32_sm89", 0x3C00u16),
        ("bf16_hmma_16816_sm89", 0x3F80u16),
    ] {
        let k = &kmap[kname];
        let a_id = dev.alloc_vram(4096)?;
        let b_id = dev.alloc_vram(4096)?;
        let d_id = dev.alloc_vram(4096)?;
        let stg_id = dev.alloc_sysmem(4096)?;
        let (a_va, b_va, d_va, stg_va) = (
            dev.buf(a_id).gpu_va,
            dev.buf(b_id).gpu_va,
            dev.buf(d_id).gpu_va,
            dev.buf(stg_id).gpu_va,
        );
        for chunk in dev.buf_mut(stg_id).as_mut_slice()[..512].chunks_exact_mut(2) {
            chunk.copy_from_slice(&one_bits.to_le_bytes());
        }
        dev.dma_copy(a_va, stg_va, 512)?;
        dev.dma_copy(b_va, stg_va, 256)?;
        dev.buf_mut(stg_id).as_mut_slice()[..512].fill(0);
        dev.dma_copy(d_va, stg_va, 512)?;
        let mut params = [0u8; 24];
        params[0..8].copy_from_slice(&a_va.to_le_bytes());
        params[8..16].copy_from_slice(&b_va.to_le_bytes());
        params[16..24].copy_from_slice(&d_va.to_le_bytes());
        dev.launch_compute(
            k.va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (1, 1, 1),
            (k.block_x, 1, 1),
            &params,
            1,
        )?;
        dev.dma_copy(stg_va, d_va, 512)?;
        let out = &dev.buf(stg_id).as_slice()[..512];
        for i in 0..128 {
            let v = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if !v.is_finite() || (v - 16.0).abs() > 0.05 {
                return Err(format!("{kname} mismatch at [{i}]: got {v}, expected 16.0"));
            }
        }
        println!("  [PASS] {kname} (128/128 outputs exact)");
    }
    run_tc_smoke_128(
        &mut dev,
        &kmap["imma_16832_s8_sm89"],
        0x01,
        0x01,
        None,
        Some(32),
        "imma_16832_s8_sm89",
    )?;

    // 5. 16 MiB PCIe DMA bandwidth & bit-exact VRAM roundtrip check
    let dma_bytes = 16 * 1024 * 1024usize;
    let h_src = dev.alloc_sysmem(dma_bytes)?;
    let d_buf = dev.alloc_vram(dma_bytes)?;
    let h_dst = dev.alloc_sysmem(dma_bytes)?;
    for (i, chunk) in dev.buf_mut(h_src).as_mut_slice().chunks_exact_mut(4).enumerate() {
        let v = (i as u32).wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let (hs_va, db_va, hd_va) = (dev.buf(h_src).gpu_va, dev.buf(d_buf).gpu_va, dev.buf(h_dst).gpu_va);
    dev.dma_copy(db_va, hs_va, dma_bytes)?;
    dev.dma_copy(hd_va, db_va, dma_bytes)?;
    if dev.buf(h_src).as_slice() != dev.buf(h_dst).as_slice() {
        return Err("16 MiB DMA roundtrip mismatch".into());
    }
    let iters = 8usize;
    let t_h2d = Instant::now();
    for _ in 0..iters {
        dev.dma_copy(db_va, hs_va, dma_bytes)?;
    }
    let h2d_gbs = (dma_bytes as f64 * iters as f64) / t_h2d.elapsed().as_secs_f64() / 1e9;
    let t_d2h = Instant::now();
    for _ in 0..iters {
        dev.dma_copy(hd_va, db_va, dma_bytes)?;
    }
    let d2h_gbs = (dma_bytes as f64 * iters as f64) / t_d2h.elapsed().as_secs_f64() / 1e9;
    println!(
        "  [PASS] DMA (0x{dm_cls:04X}) 16 MiB H2D={h2d_gbs:.2} GB/s | D2H={d2h_gbs:.2} GB/s | bit-exact=true"
    );

    println!("[PASS] Ada Lovelace (sm_89) live verification passed on /dev/nvidia{}!", dev.card.minor);
    Ok(())
}
