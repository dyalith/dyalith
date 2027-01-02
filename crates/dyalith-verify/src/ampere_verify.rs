//! Pure-Rust NVIDIA Ampere (`sm_80` GA100 & `sm_86` GA102..GA107) static SASS auditors
//! (`--audit-sass-sm80`, `--audit-sass-sm86`) and silicon verification suite (`--verify-ampere`).
//!
//! Honest status: **static audit + nvdisasm check; tested on A100 PCIe 80GB (`sm_80`) and RTX A4000 (`sm_86`)**.
//!
//! Zero runtime CUDA libraries, zero external crates.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::time::Instant;

use dyalith_core::ir_contract::IsaBackend;
use dyalith_hal_nvrm::volta_dev::{enumerate_cards, GpuArchFamily, VoltaDevice};
use dyalith_isa_sm8x::backend::{Sm80Backend, Sm86Backend};
use dyalith_isa_sm8x::cubin_sm8x::{emit_sm8x_cubin, CubinKernelSpecSm8x, CubinParamSm8x};
use dyalith_isa_sm8x::kernels_sm8x::{
    all_sm80_kernels, all_sm86_kernels, emit_cp_async_copy_sm8x, emit_dmma_884_f64_sm80,
    emit_gemv_bf16_sm8x, emit_hmma_16816_bf16_sm8x, emit_hmma_16816_f32_sm8x,
    emit_imma_16832_s8_sm8x, emit_probe_smem_alloc_only_sm8x,
    emit_probe_smem_bar_sync_variant_sm8x, emit_probe_smem_sts_lds_sm8x,
    emit_smoke_write_tid_sm8x, emit_vec_add_f32_sm8x,
};
use dyalith_isa_sm8x::sass_sm8x::{AmpereTarget, GeneratedKernelSm8x};
use dyalith_runtime::arch_dispatch::select_ampere_allreduce_mode;

const AMPERE_STATUS: &str = "static audit + nvdisasm check; tested on A100 PCIe 80GB (sm_80) and RTX A4000 (sm_86)";

fn run_audit_for(target: AmpereTarget) -> Result<(), String> {
    let kernels = match target {
        AmpereTarget::Sm80 => all_sm80_kernels(),
        AmpereTarget::Sm86 => all_sm86_kernels(),
    };
    let label = match target {
        AmpereTarget::Sm80 => "Ampere GA100 (sm_80: A100 40/80 GB, A30, CMP 170HX)",
        AmpereTarget::Sm86 => "Ampere GA102..GA107 (sm_86: RTX 3090/3080/3060, A6000, A40, A10)",
    };
    println!(
        "=== Dyalith Static {label} SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    println!("  Status: {AMPERE_STATUS}");
    let mut total_violations = 0usize;
    for k in &kernels {
        let res = match target {
            AmpereTarget::Sm80 => Sm80Backend.audit_kernel(k),
            AmpereTarget::Sm86 => Sm86Backend.audit_kernel(k),
        };
        match res {
            Ok(rep) => {
                println!(
                    "  [PASS] {:30} | {:4} B ({:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | LDGSTS={} IDP4A={} HMMA={} IMMA={} DMMA={} BF16={}",
                    rep.name,
                    rep.code_bytes,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    k.smem_bytes,
                    rep.ldgsts_count,
                    rep.idp4a_count,
                    rep.hmma_count,
                    rep.imma_count,
                    rep.dmma_count,
                    rep.bf16_fma_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!(
            "{} static audit failed with {total_violations} violations",
            target.arch_tag()
        ));
    }
    println!(
        "[PASS] All {} pure-Rust {} kernels passed static audit with 0 violations! ({AMPERE_STATUS})",
        kernels.len(),
        target.arch_tag()
    );
    Ok(())
}

/// CLI handler for `--audit-sass-sm80`.
pub fn run_audit_sass_sm80_cli() -> Result<(), String> {
    run_audit_for(AmpereTarget::Sm80)
}

/// CLI handler for `--audit-sass-sm86`.
pub fn run_audit_sass_sm86_cli() -> Result<(), String> {
    run_audit_for(AmpereTarget::Sm86)
}

/// Build a single multi-kernel ELF64 `.cubin` containing every kernel for `target`
/// (used for offline `nvdisasm -b SM80` / `-b SM86` validation).
pub fn build_full_ampere_cubin(target: AmpereTarget) -> Vec<u8> {
    let kernels = match target {
        AmpereTarget::Sm80 => all_sm80_kernels(),
        AmpereTarget::Sm86 => all_sm86_kernels(),
    };
    let p_dummy = [
        CubinParamSm8x { offset: 0x00, size: 8 },
        CubinParamSm8x { offset: 0x08, size: 8 },
        CubinParamSm8x { offset: 0x10, size: 8 },
        CubinParamSm8x { offset: 0x18, size: 8 },
    ];
    let specs: Vec<CubinKernelSpecSm8x<'_>> = kernels
        .iter()
        .map(|k| CubinKernelSpecSm8x { kernel: k, params: &p_dummy })
        .collect();
    emit_sm8x_cubin(target, &specs)
}

fn upload_kernel(dev: &mut VoltaDevice, stg: usize, k: &GeneratedKernelSm8x) -> Result<u64, String> {
    match k.target {
        AmpereTarget::Sm80 => Sm80Backend
            .audit_kernel(k)
            .map_err(|vs| format!("sm_80 audit failed for {}: {vs:?}", k.name))?,
        AmpereTarget::Sm86 => Sm86Backend
            .audit_kernel(k)
            .map_err(|vs| format!("sm_86 audit failed for {}: {vs:?}", k.name))?,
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

/// CLI handler for `--verify-ampere`.
/// Runs static + cubin audits and, when an Ampere GPU (`sm_80` / `sm_86`) is present,
/// executes live-silicon smoke, `cp.async` (`LDGSTS`), and `vec_add` checks + VRAM bandwidth test.
pub fn run_verify_ampere(gpu: Option<usize>) -> Result<(), String> {
    println!("=== Dyalith NVIDIA Ampere (sm_80 / sm_86) Verification Suite ===");
    println!("  Pre-silicon status: {AMPERE_STATUS}");
    run_audit_sass_sm80_cli()?;
    run_audit_sass_sm86_cli()?;

    let cards = match enumerate_cards() {
        Ok(c) => c,
        Err(e) if e.contains("errno=2") => {
            println!(
                "[DEFERRED] /dev/nvidiactl not present on this host ({e}) — status remains: {AMPERE_STATUS}"
            );
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let ampere_cards: Vec<_> = cards.into_iter().filter(|c| c.is_ampere()).collect();
    if ampere_cards.is_empty() {
        println!(
            "[DEFERRED] No physical Ampere sm_80/sm_86 GPU detected on this host — status remains: {AMPERE_STATUS}"
        );
        return Ok(());
    }

    let ar_mode = select_ampere_allreduce_mode(&ampere_cards, false, ampere_cards[0].pcie_link_width(), false);
    println!(
        "  Detected {} Ampere card(s) | selected AllReduce mode: {ar_mode:?}",
        ampere_cards.len()
    );
    let mut dev = VoltaDevice::open_ampere(gpu)?;
    let target = match dev.family() {
        GpuArchFamily::AmpereSm80 => AmpereTarget::Sm80,
        GpuArchFamily::AmpereSm86 => AmpereTarget::Sm86,
        other => return Err(format!("unexpected GPU family {other:?}")),
    };
    let (u_cls, g_cls, c_cls, d_cls) = dev.rm_classes();
    println!(
        "  [OPEN] /dev/nvidia{} ({}) | {} MiB | sm_version=0x{:03x} sass=0x{:02x} | SMs={} | classes: usermode=0x{u_cls:04X} gpfifo=0x{g_cls:04X} compute=0x{c_cls:04X} dma=0x{d_cls:04X}",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib,
        dev.sm_version(),
        dev.sass_version(),
        dev.sm_count(),
    );

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;

    // 1. Smoke write tid
    let k_smoke = emit_smoke_write_tid_sm8x(target);
    let smoke_va = upload_kernel(&mut dev, stg, &k_smoke)?;
    let n_smoke = 32u32;
    let d_smoke = dev.alloc_vram(4096)?;
    let ds_va = dev.buf(d_smoke).gpu_va;
    let mut p_smoke = [0u8; 12];
    p_smoke[0..8].copy_from_slice(&ds_va.to_le_bytes());
    p_smoke[8..12].copy_from_slice(&n_smoke.to_le_bytes());
    dev.launch_compute(smoke_va, None, k_smoke.regs, k_smoke.barriers, 0, 0, (1, 1, 1), (32, 1, 1), &p_smoke, 1)?;
    let mut out_s = vec![0u8; (n_smoke as usize) * 4];
    download_bytes(&mut dev, stg, ds_va, &mut out_s)?;
    for i in 0..(n_smoke as usize) {
        let got = u32::from_le_bytes(out_s[i * 4..i * 4 + 4].try_into().unwrap());
        if got != i as u32 {
            return Err(format!("smoke_write_tid_sm8x mismatch at {i}: got {got}"));
        }
    }
    println!("  [PASS] smoke_write_tid_sm8x ({})", target.arch_tag());

    // 2. vec_add_f32_sm8x (no SMEM / no LDGSTS)
    let d_src = dev.alloc_vram(4096)?;
    let d_dst = dev.alloc_vram(4096)?;
    let (src_va, dst_va) = (dev.buf(d_src).gpu_va, dev.buf(d_dst).gpu_va);
    let k_add = emit_vec_add_f32_sm8x(target);
    let add_va = upload_kernel(&mut dev, stg, &k_add)?;
    let n_add = 256u32;
    let a_f32: Vec<f32> = (0..n_add).map(|i| i as f32 * 0.5).collect();
    let b_f32: Vec<f32> = (0..n_add).map(|i| -(i as f32) * 0.25 + 1.0).collect();
    let mut ab = Vec::with_capacity((n_add as usize) * 4);
    let mut bb = Vec::with_capacity((n_add as usize) * 4);
    for (&x, &y) in a_f32.iter().zip(b_f32.iter()) {
        ab.extend_from_slice(&x.to_le_bytes());
        bb.extend_from_slice(&y.to_le_bytes());
    }
    let t0 = Instant::now();
    upload_bytes(&mut dev, stg, src_va, &ab)?;
    upload_bytes(&mut dev, stg, dst_va, &bb)?;
    let mut p_add = [0u8; 20];
    p_add[0..8].copy_from_slice(&src_va.to_le_bytes());
    p_add[8..16].copy_from_slice(&dst_va.to_le_bytes());
    p_add[16..20].copy_from_slice(&n_add.to_le_bytes());
    dev.launch_compute(add_va, None, k_add.regs, k_add.barriers, 0, 0, (1, 1, 1), (256, 1, 1), &p_add, 1)?;
    let mut out_a = vec![0u8; (n_add as usize) * 4];
    download_bytes(&mut dev, stg, src_va, &mut out_a)?;
    for i in 0..(n_add as usize) {
        let got = f32::from_le_bytes(out_a[i * 4..i * 4 + 4].try_into().unwrap());
        let exp = a_f32[i] + b_f32[i];
        if (got - exp).abs() > 1e-6 {
            return Err(format!("vec_add_f32_sm8x mismatch at {i}: got {got}, exp {exp}"));
        }
    }
    println!(
        "  [PASS] vec_add_f32_sm8x ({}) | elapsed {:.2} ms",
        target.arch_tag(),
        t0.elapsed().as_secs_f64() * 1e3
    );

    // Allocate Tensor Core / GEMV buffers once before diagnostic-ordered checks:
    //   smem=0 scalar/BF16/DMMA -> smem=512 cp.async (LDGSTS+BAR.SYNC) -> smem=1024 STS+BAR.SYNC+LDSM+HMMA/IMMA.
    let d_tc_a = dev.alloc_vram(4096)?;
    let d_tc_b = dev.alloc_vram(4096)?;
    let d_tc_c = dev.alloc_vram(4096)?;
    let d_tc_d = dev.alloc_vram(4096)?;
    let (ta_va, tb_va, tc_va, td_va) = (
        dev.buf(d_tc_a).gpu_va,
        dev.buf(d_tc_b).gpu_va,
        dev.buf(d_tc_c).gpu_va,
        dev.buf(d_tc_d).gpu_va,
    );
    let mut p_mma = [0u8; 32];
    p_mma[0..8].copy_from_slice(&ta_va.to_le_bytes());
    p_mma[8..16].copy_from_slice(&tb_va.to_le_bytes());
    p_mma[16..24].copy_from_slice(&tc_va.to_le_bytes());
    p_mma[24..32].copy_from_slice(&td_va.to_le_bytes());

    // 3. BF16 GEMV parity check (smem=0, no BAR.SYNC)
    {
        let k_gemv = emit_gemv_bf16_sm8x(target);
        let va = upload_kernel(&mut dev, stg, &k_gemv)?;
        let n_rows = 8u32;
        let k_dim = 64u32;
        let mut w_bf16 = Vec::with_capacity((n_rows * k_dim * 2) as usize);
        let mut x_f32 = Vec::with_capacity(k_dim as usize);
        let mut x_bytes = Vec::with_capacity((k_dim * 4) as usize);
        for k in 0..k_dim {
            let xv = (k as f32) * 0.25 - 1.0;
            x_f32.push(xv);
            x_bytes.extend_from_slice(&xv.to_le_bytes());
        }
        let mut exp_y = Vec::with_capacity(n_rows as usize);
        for r in 0..n_rows {
            let mut acc = 0.0f32;
            for k in 0..k_dim {
                let wv = ((r + 1) * (k % 4 + 1)) as f32;
                let bf = (wv.to_bits() >> 16) as u16;
                w_bf16.extend_from_slice(&bf.to_le_bytes());
                acc += f32::from_bits((bf as u32) << 16) * x_f32[k as usize];
            }
            exp_y.push(acc);
        }
        upload_bytes(&mut dev, stg, ta_va, &w_bf16)?;
        upload_bytes(&mut dev, stg, tb_va, &x_bytes)?;
        let mut p_g = [0u8; 24];
        p_g[0..8].copy_from_slice(&ta_va.to_le_bytes());
        p_g[8..16].copy_from_slice(&tb_va.to_le_bytes());
        p_g[16..24].copy_from_slice(&td_va.to_le_bytes());
        let mut p_gemv = [0u8; 32];
        p_gemv[0..24].copy_from_slice(&p_g);
        p_gemv[24..28].copy_from_slice(&n_rows.to_le_bytes());
        p_gemv[28..32].copy_from_slice(&k_dim.to_le_bytes());
        dev.launch_compute(va, None, k_gemv.regs, k_gemv.barriers, 0, 0, (n_rows, 1, 1), (32, 1, 1), &p_gemv, 1)?;
        let mut y_raw = vec![0u8; (n_rows as usize) * 4];
        download_bytes(&mut dev, stg, td_va, &mut y_raw)?;
        for r in 0..(n_rows as usize) {
            let got = f32::from_le_bytes(y_raw[r * 4..r * 4 + 4].try_into().unwrap());
            let exp = exp_y[r];
            if !got.is_finite() || (got - exp).abs() > 1e-3 {
                return Err(format!("gemv_bf16_sm8x mismatch at row {r}: got {got}, exp {exp}"));
            }
        }
        println!("  [PASS] gemv_bf16_sm8x ({}, {n_rows}x{k_dim} exact)", target.arch_tag());
    }

    // 4. GA100 FP64 Tensor Core DMMA.884 (sm_80 only, smem=0, S2R LaneId + LDG.E.64/128 + STG.E.128)
    if target == AmpereTarget::Sm80 {
        let k_dmma = emit_dmma_884_f64_sm80();
        let va = upload_kernel(&mut dev, stg, &k_dmma)?;
        let a_f64: Vec<u8> = (0..32).flat_map(|_| 2.0f64.to_le_bytes()).collect();
        let b_f64: Vec<u8> = (0..32).flat_map(|_| 3.0f64.to_le_bytes()).collect();
        let c_f64: Vec<u8> = (0..64).flat_map(|_| 1.0f64.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, ta_va, &a_f64)?;
        upload_bytes(&mut dev, stg, tb_va, &b_f64)?;
        upload_bytes(&mut dev, stg, tc_va, &c_f64)?;
        dev.launch_compute(va, None, k_dmma.regs, k_dmma.barriers, k_dmma.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_mma, 1)?;
        let mut out = vec![0u8; 512];
        download_bytes(&mut dev, stg, td_va, &mut out)?;
        for i in 0..64 {
            let got = f64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap());
            if !got.is_finite() || (got - 25.0).abs() > 1e-9 {
                return Err(format!("dmma_884_f64_sm80 mismatch at {i}: got {got}, exp 25.0"));
            }
        }
        println!("  [PASS] dmma_884_f64_sm80 (sm_80, 64/64 exact=25.0)");
    }

    // 4b. 3-rung SMEM isolation ladder (smem=256 B) before LDGSTS/HMMA:
    //     alloc-only -> STS.32/LDS.32 -> STS.32/BAR.SYNC/LDS.32.
    let k_bar_probe = emit_probe_smem_bar_sync_variant_sm8x(target, "defer")?;
    for probe in [
        emit_probe_smem_alloc_only_sm8x(target),
        emit_probe_smem_sts_lds_sm8x(target),
        k_bar_probe,
    ] {
        let p_va = upload_kernel(&mut dev, stg, &probe)?;
        let n_probe = if probe.block_x > n_smoke { n_smoke } else { probe.block_x };
        let mut p_probe = p_smoke;
        p_probe[8..12].copy_from_slice(&n_probe.to_le_bytes());
        upload_bytes(&mut dev, stg, ds_va, &[0xCCu8; 128])?;
        let res = dev.launch_compute(
            p_va,
            None,
            probe.regs,
            probe.barriers,
            probe.smem_bytes,
            0,
            (1, 1, 1),
            (probe.block_x as u16, 1, 1),
            &p_probe,
            1,
        );
        if let Err(e) = res {
            let qmd_diag = dev.format_last_ampere_qmd_diag();
            return Err(format!("{} failed: {e} | {qmd_diag}", probe.name));
        }
        let mut out_p = vec![0u8; (n_probe as usize) * 4];
        download_bytes(&mut dev, stg, ds_va, &mut out_p)?;
        for i in 0..(n_probe as usize) {
            let got = u32::from_le_bytes(out_p[i * 4..i * 4 + 4].try_into().unwrap());
            if got != i as u32 {
                let qmd_diag = dev.format_last_ampere_qmd_diag();
                return Err(format!("{} mismatch at {i}: got {got} | {qmd_diag}", probe.name));
            }
        }
        println!("  [PASS] {} ({})", probe.name, target.arch_tag());
    }

    // 5. cp.async (LDGSTS.E.BYPASS.128, smem=512 B + BAR.SYNC + LDS.128)
    {
        let k_cp = emit_cp_async_copy_sm8x(target);
        let cp_va = upload_kernel(&mut dev, stg, &k_cp)?;
        let n_vec4 = 32u32;
        let bytes = (n_vec4 as usize) * 16;
        let src_data: Vec<u8> = (0..bytes).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        upload_bytes(&mut dev, stg, src_va, &src_data)?;
        let mut p_cp = [0u8; 20];
        p_cp[0..8].copy_from_slice(&src_va.to_le_bytes());
        p_cp[8..16].copy_from_slice(&dst_va.to_le_bytes());
        p_cp[16..20].copy_from_slice(&n_vec4.to_le_bytes());
        let res = dev.launch_compute(cp_va, None, k_cp.regs, k_cp.barriers, k_cp.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_cp, 1);
        let qmd_diag = dev.format_last_ampere_qmd_diag();
        if let Err(e) = res {
            return Err(format!("cp_async_copy_sm8x failed: {e} | {qmd_diag}"));
        }
        let mut dst_data = vec![0u8; bytes];
        download_bytes(&mut dev, stg, dst_va, &mut dst_data)?;
        if src_data != dst_data {
            return Err("cp_async_copy_sm8x byte mismatch".into());
        }
        println!("  [PASS] cp_async_copy_sm8x LDGSTS.E.BYPASS.128 ({})", target.arch_tag());
    }

    // 6. Tensor Core SMEM+LDSM checks: HMMA.16816 (FP16 & BF16), IMMA.16832 (S8) (smem=1024 B)
    let run_f32_tc = |dev: &mut VoltaDevice, k: &GeneratedKernelSm8x, a_b: &[u8], b_b: &[u8], c_val: f32, exp: f32| -> Result<(), String> {
        let va = upload_kernel(dev, stg, k)?;
        let c_b: Vec<u8> = (0..128).flat_map(|_| c_val.to_le_bytes()).collect();
        upload_bytes(dev, stg, ta_va, a_b)?;
        upload_bytes(dev, stg, tb_va, b_b)?;
        upload_bytes(dev, stg, tc_va, &c_b)?;
        dev.launch_compute(va, None, k.regs, k.barriers, k.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_mma, 1)?;
        let mut out = vec![0u8; 512];
        download_bytes(dev, stg, td_va, &mut out)?;
        for i in 0..128 {
            let got = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if !got.is_finite() || (got - exp).abs() > 1e-3 {
                return Err(format!("{} mismatch at {i}: got {got}, exp {exp}", k.name));
            }
        }
        println!("  [PASS] {} ({}, 128/128 exact={exp})", k.name, target.arch_tag());
        Ok(())
    };

    let fp16_ones: Vec<u8> = (0..256).flat_map(|_| 0x3C00u16.to_le_bytes()).collect();
    run_f32_tc(&mut dev, &emit_hmma_16816_f32_sm8x(target), &fp16_ones, &fp16_ones, 2.5, 18.5)?;

    let bf16_ones: Vec<u8> = (0..256).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
    let bf16_twos: Vec<u8> = (0..256).flat_map(|_| 0x4000u16.to_le_bytes()).collect();
    run_f32_tc(&mut dev, &emit_hmma_16816_bf16_sm8x(target), &bf16_ones, &bf16_twos, -1.5, 30.5)?;

    {
        let k_imma = emit_imma_16832_s8_sm8x(target);
        let va = upload_kernel(&mut dev, stg, &k_imma)?;
        let a_s8 = vec![2i8 as u8; 512];
        let b_s8 = vec![(-3i8) as u8; 512];
        let c_i32: Vec<u8> = (0..128).flat_map(|_| 100i32.to_le_bytes()).collect();
        upload_bytes(&mut dev, stg, ta_va, &a_s8)?;
        upload_bytes(&mut dev, stg, tb_va, &b_s8)?;
        upload_bytes(&mut dev, stg, tc_va, &c_i32)?;
        dev.launch_compute(va, None, k_imma.regs, k_imma.barriers, k_imma.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_mma, 1)?;
        let mut out = vec![0u8; 512];
        download_bytes(&mut dev, stg, td_va, &mut out)?;
        for i in 0..128 {
            let got = i32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if got != -92 {
                return Err(format!("imma_16832_s8_sm8x mismatch at {i}: got {got}, exp -92"));
            }
        }
        println!("  [PASS] imma_16832_s8_sm8x ({}, 128/128 exact=-92)", target.arch_tag());
    }

    // 7. 16 MiB PCIe DMA BW & VRAM roundtrip sanity check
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
        "  [PASS] DMA (0x{d_cls:04X}) 16 MiB H2D={h2d_gbs:.2} GB/s | D2H={d2h_gbs:.2} GB/s | bit-exact=true"
    );
    Ok(())
}
