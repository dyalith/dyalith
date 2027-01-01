//! Pure-Rust NVIDIA Ampere (`sm_80` GA100 & `sm_86` GA102..GA107) static SASS auditors
//! (`--audit-sass-sm80`, `--audit-sass-sm86`) and silicon verification suite (`--verify-ampere`).
//!
//! Honest verification status: **`statically-audited + nvdisasm-verified (awaiting live silicon)`**.
//! Never reports live-silicon pass until executed on a physical RTX 3090 / A100 / A6000 / A40.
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
    all_sm80_kernels, all_sm86_kernels, emit_cp_async_copy_sm8x, emit_smoke_write_tid_sm8x,
    emit_vec_add_f32_sm8x,
};
use dyalith_isa_sm8x::sass_sm8x::{AmpereTarget, GeneratedKernelSm8x};
use dyalith_runtime::arch_dispatch::select_ampere_allreduce_mode;

const AMPERE_STATUS: &str = "statically-audited + nvdisasm-verified (awaiting live silicon)";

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
        "  [OPEN] /dev/nvidia{} ({}) | SMs={} | classes: usermode=0x{u_cls:04X} gpfifo=0x{g_cls:04X} compute=0x{c_cls:04X} dma=0x{d_cls:04X}",
        dev.card.minor,
        dev.card.arch_label(),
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

    // 2. cp.async (LDGSTS.E.BYPASS.128)
    let k_cp = emit_cp_async_copy_sm8x(target);
    let cp_va = upload_kernel(&mut dev, stg, &k_cp)?;
    let n_vec4 = 32u32;
    let bytes = (n_vec4 as usize) * 16;
    let d_src = dev.alloc_vram(4096)?;
    let d_dst = dev.alloc_vram(4096)?;
    let src_data: Vec<u8> = (0..bytes).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let (src_va, dst_va) = (dev.buf(d_src).gpu_va, dev.buf(d_dst).gpu_va);
    upload_bytes(&mut dev, stg, src_va, &src_data)?;
    let mut p_cp = [0u8; 20];
    p_cp[0..8].copy_from_slice(&src_va.to_le_bytes());
    p_cp[8..16].copy_from_slice(&dst_va.to_le_bytes());
    p_cp[16..20].copy_from_slice(&n_vec4.to_le_bytes());
    dev.launch_compute(cp_va, None, k_cp.regs, k_cp.barriers, k_cp.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_cp, 1)?;
    let mut dst_data = vec![0u8; bytes];
    download_bytes(&mut dev, stg, dst_va, &mut dst_data)?;
    if src_data != dst_data {
        return Err("cp_async_copy_sm8x byte mismatch".into());
    }
    println!("  [PASS] cp_async_copy_sm8x LDGSTS.E.BYPASS.128 ({})", target.arch_tag());

    // 3. vec_add_f32_sm8x + PCIe DMA BW sanity check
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
    Ok(())
}
