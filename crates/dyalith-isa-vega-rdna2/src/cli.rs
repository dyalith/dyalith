//! CLI static audit runners for `--audit-isa-gfx906` and `--audit-isa-gfx1030`.
//!
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero runtime ROCm/HIP/HSA/LLVM/CUDA.

use crate::arch_vega_rdna2::{AmdTarget, AMD_VERIFICATION_STATUS};
use crate::audit_vega_rdna2::audit_kernel_amd;
use crate::hsaco_vega_rdna2::{emit_hsaco_v3, parse_hsaco};
use crate::kernels_vega_rdna2::{all_gfx1030_kernels, all_gfx906_kernels};

fn run_audit_target(target: AmdTarget) -> Result<(), String> {
    let kernels = match target {
        AmdTarget::Gfx906 => all_gfx906_kernels(),
        AmdTarget::Gfx1030 => all_gfx1030_kernels(),
    };
    let label = match target {
        AmdTarget::Gfx906 => "AMD Vega 20 / GCN 5 (gfx906, Wave64: MI50/MI60/Radeon VII)",
        AmdTarget::Gfx1030 => "AMD RDNA 2 (gfx1030, Wave32: RX 6800/6900 XT/W6800)",
    };
    println!("=== Dyalith {label} Static AMDGPU ISA Audit ({} kernels) ===", kernels.len());
    println!("  Status: {AMD_VERIFICATION_STATUS}");

    let mut total_insns = 0usize;
    let mut total_violations = 0usize;
    let mut high_occ_count = 0usize;
    let mut low_occ_count = 0usize;
    let mut total_ubyte_cvt = 0usize;
    for k in &kernels {
        let rep = audit_kernel_amd(k);
        total_insns += rep.insn_count;
        total_ubyte_cvt += rep.ubyte_cvt_count;
        if rep.high_occupancy {
            high_occ_count += 1;
        } else {
            low_occ_count += 1;
        }
        if rep.ok() {
            println!(
                "  [OK] {:<34} {:>4} B ({:>3} insns) vgpr={:>2} sgpr={:>2} lds={:>3} PRIV={} VSP={} SSP={} occ={} ubyte={} dot4={} dot2={} ds={} wait={} vscnt={} br={}",
                rep.name,
                rep.code_bytes,
                rep.insn_count,
                rep.vgpr_count,
                rep.sgpr_count,
                rep.lds_bytes,
                rep.private_bytes,
                rep.vector_spill_count,
                rep.scalar_spill_count,
                rep.occupancy_tier,
                rep.ubyte_cvt_count,
                rep.dot4_count,
                rep.dot2_count,
                rep.ds_count,
                rep.waitcnt_count,
                rep.vscnt_count,
                rep.branch_count,
            );
        } else {
            total_violations += rep.violations.len();
            println!("  [FAIL] {} ({} violations)", rep.name, rep.violations.len());
            for v in &rep.violations {
                println!("    - {v}");
            }
        }
    }

    // Round-trip AMDHSA V3 ELF64 packaging check.
    let refs: Vec<_> = kernels.iter().collect();
    let hsaco = emit_hsaco_v3(target, &refs)?;
    let parsed = parse_hsaco(&hsaco)?;
    if parsed.kernels.len() != kernels.len() {
        return Err(format!(
            "{} HSACO kernel count mismatch: emitted {}, parsed {}",
            target.arch_tag(),
            kernels.len(),
            parsed.kernels.len()
        ));
    }

    if total_violations > 0 {
        return Err(format!(
            "{} static AMDGPU ISA audit failed with {total_violations} violation(s)",
            target.arch_tag()
        ));
    }
    println!(
        "[PASS] All {} pure-Rust {} kernels ({total_insns} insns, {total_ubyte_cvt} ubyte_cvt, PRIV=0 VSP=0 SSP=0, occ HIGH={high_occ_count} LOW={low_occ_count}, {} B HSACO V3) passed static audit with 0 violations!",
        kernels.len(),
        target.arch_tag(),
        hsaco.len()
    );
    println!("  Status: {AMD_VERIFICATION_STATUS}");
    Ok(())
}

/// Run static audit over all 22 pure-Rust Vega 20 `gfx906` kernels (`--audit-isa-gfx906`).
pub fn run_audit_isa_gfx906_cli() -> Result<(), String> {
    run_audit_target(AmdTarget::Gfx906)
}

/// Run static audit over all 22 pure-Rust RDNA 2 `gfx1030` kernels (`--audit-isa-gfx1030`).
pub fn run_audit_isa_gfx1030_cli() -> Result<(), String> {
    run_audit_target(AmdTarget::Gfx1030)
}
