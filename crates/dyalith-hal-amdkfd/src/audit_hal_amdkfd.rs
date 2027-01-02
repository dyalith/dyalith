//! Self-contained offline static verifier for `dyalith-hal-amdkfd` (`--audit-hal-amdkfd`).
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use dyalith_core::ir_contract::{
    amd_arch_limits, ControlPlaneKind, MmaFamily, ARCH_GFX1030_RDNA2, ARCH_GFX1100_RDNA3,
    ARCH_GFX1200_RDNA4, ARCH_GFX906_VEGA20, ARCH_GFX90A_CDNA2, ARCH_GFX942_CDNA3,
    ARCH_GFX950_CDNA4,
};

use crate::amdhsa::{
    emit_amdhsa_elf64, parse_amdhsa_elf64, verify_kernel_descriptor_layout, AmdGcnArch,
    AmdKernelSpec, CodeObjectVersion, KernelDescriptorConfig, EM_AMDGPU,
};
use crate::aql::{
    verify_aql_layouts, verify_indirect_moe_batch, AqlBarrierPacket, AqlDispatchPacket,
    AqlFenceScope, AqlRingAllocator, DoorbellWidth,
};
use crate::device::{AmdAuxP2pStream, AmdAuxQueueKind, VaBumpAllocator};
use crate::kfd_ioctl::verify_kfd_abi_layout;
use crate::topology::{GfxTargetVersion, KfdTopology, HSA_CAP_DOORBELL_TYPE_2_0};

/// Summary returned by [`run_audit_hal_amdkfd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalAmdKfdAuditSummary {
    pub kfd_abi_checks: usize,
    pub aql_layout_checks: usize,
    pub kd_layout_checks: usize,
    pub elf_roundtrips: usize,
    pub topology_checks: usize,
    pub arch_contract_checks: usize,
}

/// Run the full offline self-contained `dyalith-hal-amdkfd` audit (zero external tools, zero GPU).
pub fn run_audit_hal_amdkfd() -> Result<HalAmdKfdAuditSummary, Vec<String>> {
    let mut errs = Vec::new();

    // 1. Linux UAPI `kfd_ioctl.h` structs & ioctl command codes
    let kfd_abi_checks = match verify_kfd_abi_layout() {
        Ok(n) => n,
        Err(mut e) => {
            errs.append(&mut e);
            0
        }
    };

    // 2. 64-byte HSA AQL packets, 64-byte signal, and mock ring + doorbell check
    let mut aql_layout_checks = match verify_aql_layouts() {
        Ok(n) => n,
        Err(mut e) => {
            errs.append(&mut e);
            0
        }
    };
    if let Err(e) = verify_aql_mock_submission() {
        errs.push(e);
    } else {
        aql_layout_checks += 1;
    }
    match verify_indirect_moe_batch() {
        Ok(n) => aql_layout_checks += n,
        Err(e) => errs.push(e),
    }
    if let Err(e) = verify_aux_p2p_stream_handoff() {
        errs.push(e);
    } else {
        aql_layout_checks += 1;
    }

    // 3. 64-byte AMDHSA kernel descriptor layout & golden bitfields
    let mut kd_layout_checks = match verify_kernel_descriptor_layout() {
        Ok(n) => n,
        Err(mut e) => {
            errs.append(&mut e);
            0
        }
    };
    if let Err(e) = verify_golden_descriptors() {
        errs.push(e);
    } else {
        kd_layout_checks += 7;
    }

    // 4. ELF64 EM_AMDGPU emit + parse round-trip across all 6 target arches and COV V4/V5/V6
    let mut elf_roundtrips = 0usize;
    for arch in AmdGcnArch::ALL {
        for cov in [
            CodeObjectVersion::V4,
            CodeObjectVersion::V5,
            CodeObjectVersion::V6,
        ] {
            let spec = AmdKernelSpec::endpgm_stub("dyalith_audit_noop", arch);
            match emit_amdhsa_elf64(arch, cov, &[spec]).and_then(|b| parse_amdhsa_elf64(&b)) {
                Ok(parsed) => {
                    if parsed.e_machine != EM_AMDGPU
                        || parsed.arch != Some(arch)
                        || parsed.code_object_version != Some(cov)
                        || parsed.kernels.len() != 1
                        || parsed.text.get(0..4) != Some(&arch.s_endpgm_word().to_le_bytes())
                        || parsed.note_metadata.is_empty()
                    {
                        errs.push(format!(
                            "ELF64 round-trip mismatch for {} {:?}",
                            arch.as_str(),
                            cov
                        ));
                    } else {
                        elf_roundtrips += 1;
                    }
                }
                Err(e) => errs.push(format!(
                    "ELF64 emit/parse failed for {} {:?}: {e}",
                    arch.as_str(),
                    cov
                )),
            }
        }
    }

    // 5. Mock sysfs topology discovery + peer XGMI/PCIe routing + GPUVM allocator
    let topology_checks = match verify_mock_topology_and_va() {
        Ok(n) => n,
        Err(e) => {
            errs.push(e);
            0
        }
    };

    // 6. Vendor-neutral `dyalith-core` AMD ArchCaps & MmaFamily contracts
    let arch_contract_checks = verify_arch_contracts(&mut errs);

    if errs.is_empty() {
        Ok(HalAmdKfdAuditSummary {
            kfd_abi_checks,
            aql_layout_checks,
            kd_layout_checks,
            elf_roundtrips,
            topology_checks,
            arch_contract_checks,
        })
    } else {
        Err(errs)
    }
}

fn verify_aql_mock_submission() -> Result<(), String> {
    #[repr(C, align(64))]
    struct Ring([u8; 1024]);
    let mut ring_mem = Ring([0u8; 1024]);
    let mut wp: u64 = 0;
    let rp: u64 = 0;
    let mut db: u64 = 0;
    let mut alloc = AqlRingAllocator::new(1024, DoorbellWidth::Bit64)?;
    let pkt = AqlDispatchPacket::new(1, (64, 1, 1), (64, 1, 1), 0, 0, 0x1000, 0x2000, 0x3000);
    let hdr = AqlDispatchPacket::publish_header(true, AqlFenceScope::System, AqlFenceScope::System);
    let idx = unsafe {
        alloc.submit_dispatch(
            ring_mem.0.as_mut_ptr(),
            &mut wp as *mut u64,
            &rp as *const u64,
            &mut db as *mut u64 as *mut u8,
            &pkt,
            hdr,
        )?
    };
    if idx != 0 || wp != 1 || db != 0 {
        return Err("AQL dispatch ring bookkeeping mismatch".to_string());
    }
    let bar = AqlBarrierPacket::new([0x3000, 0, 0, 0, 0], 0x4000);
    let bhdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
    let bidx = unsafe {
        alloc.submit_barrier(
            ring_mem.0.as_mut_ptr(),
            &mut wp as *mut u64,
            &rp as *const u64,
            &mut db as *mut u64 as *mut u8,
            &bar,
            bhdr,
        )?
    };
    if bidx != 1 || wp != 2 || db != 1 {
        return Err("AQL barrier ring bookkeeping mismatch".to_string());
    }
    Ok(())
}

fn verify_aux_p2p_stream_handoff() -> Result<(), String> {
    #[repr(C, align(64))]
    struct Ring([u8; 1024]);
    let mut ring_mem = Ring([0u8; 1024]);
    let mut wp: u64 = 0;
    let rp: u64 = 0;
    let mut db: u64 = 0;
    let mut alloc = AqlRingAllocator::new(1024, DoorbellWidth::Bit64)?;
    let mut stream = AmdAuxP2pStream::new(
        0,
        1,
        1002,
        AmdAuxQueueKind::from_is_xgmi(false),
        0,
        0x4000_0000,
        0x4000_0040,
    )?;
    let handoff = stream.begin_overlap_stage(4096)?;
    unsafe {
        stream.enqueue_compute_wait_for_p2p(
            &mut alloc,
            ring_mem.0.as_mut_ptr(),
            &mut wp as *mut u64,
            &rp as *const u64,
            &mut db as *mut u64 as *mut u8,
            &handoff,
            0x5000_0000,
        )?;
        stream.enqueue_compute_signal_p2p_ready(
            &mut alloc,
            ring_mem.0.as_mut_ptr(),
            &mut wp as *mut u64,
            &rp as *const u64,
            &mut db as *mut u64 as *mut u8,
            &handoff,
            [0x5000_0000, 0, 0, 0, 0],
        )?;
    }
    stream.complete_stage(&handoff)?;
    if wp != 2 || db != 1 || stream.completed_stages() != 1 {
        return Err("aux P2P stream handoff bookkeeping mismatch".to_string());
    }
    Ok(())
}

fn verify_golden_descriptors() -> Result<(), String> {
    let expected: [(AmdGcnArch, u32, u32, u32, u16); 7] = [
        (AmdGcnArch::Gfx906, 0x0000_0000, 0x00AF_0087, 0x0000_1084, 0x0008),
        (AmdGcnArch::Gfx90a, 0x0000_0007, 0x00AF_0083, 0x0000_1084, 0x0008),
        (AmdGcnArch::Gfx942, 0x0000_0007, 0x00AF_0083, 0x0000_1084, 0x0008),
        (AmdGcnArch::Gfx950, 0x0000_0007, 0x00AF_0083, 0x0000_1084, 0x0008),
        (AmdGcnArch::Gfx1030, 0x0000_0000, 0xE0AF_0003, 0x0000_1084, 0x0408),
        (AmdGcnArch::Gfx1100, 0x0000_0000, 0xE0AF_0003, 0x0000_1084, 0x0408),
        (AmdGcnArch::Gfx1200, 0x0000_0000, 0xE00F_0003, 0x0000_1084, 0x0408),
    ];
    for (arch, r3, r1, r2, kcp) in expected {
        let mut cfg = KernelDescriptorConfig::default_for(arch);
        cfg.group_segment_fixed_size = 4096;
        cfg.private_segment_fixed_size = 16;
        cfg.kernarg_size = 64;
        cfg.next_free_vgpr = 32;
        cfg.next_free_sgpr = 16;
        cfg.system_vgpr_workitem_id = 2;
        if arch.is_gfx90a_or_942() {
            cfg.accum_offset = 32;
        }
        let kd = cfg.build(0x1000)?;
        if (kd.compute_pgm_rsrc3, kd.compute_pgm_rsrc1, kd.compute_pgm_rsrc2, kd.kernel_code_properties)
            != (r3, r1, r2, kcp)
        {
            return Err(format!(
                "{} golden KD mismatch: got (0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:04x})",
                arch.as_str(),
                kd.compute_pgm_rsrc3,
                kd.compute_pgm_rsrc1,
                kd.compute_pgm_rsrc2,
                kd.kernel_code_properties
            ));
        }
    }
    Ok(())
}

fn verify_mock_topology_and_va() -> Result<usize, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("clock error: {e}"))?
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "dyalith_audit_kfd_{}_{}",
        std::process::id(),
        stamp
    ));
    let n1 = root.join("1");
    let n2 = root.join("2");
    fs::create_dir_all(n1.join("mem_banks/0")).map_err(|e| e.to_string())?;
    fs::create_dir_all(n1.join("io_links/0")).map_err(|e| e.to_string())?;
    fs::create_dir_all(n2.join("mem_banks/0")).map_err(|e| e.to_string())?;

    let write = |p: std::path::PathBuf, s: &str| fs::write(p, s).map_err(|e| e.to_string());
    write(n1.join("gpu_id"), "1001\n")?;
    write(
        n1.join("properties"),
        "gfx_target_version 90402\nsimd_count 1216\nsimd_per_cu 4\nwave_front_size 64\nlds_size_in_kb 64\nmax_waves_per_simd 8\ndrm_render_minor 128\ncapability 8192\n",
    )?;
    write(
        n1.join("mem_banks/0/properties"),
        "heap_type 1\nsize_in_bytes 206158430208\nflags 0\nwidth 8192\nmem_clk_max 1300\n",
    )?;
    write(
        n1.join("io_links/0/properties"),
        "type 11\nversion_major 3\nversion_minor 0\nnode_from 1\nnode_to 2\nweight 15\nmin_bandwidth 100000\nmax_bandwidth 128000\nflags 0\n",
    )?;
    write(n2.join("gpu_id"), "1002\n")?;
    write(
        n2.join("properties"),
        "gfx_target_version 90010\nsimd_count 416\nsimd_per_cu 4\nwave_front_size 64\nlds_size_in_kb 64\nmax_waves_per_simd 8\ndrm_render_minor 129\ncapability 8192\n",
    )?;
    write(
        n2.join("mem_banks/0/properties"),
        "heap_type 1\nsize_in_bytes 68719476736\nflags 0\nwidth 4096\nmem_clk_max 1600\n",
    )?;

    let res = KfdTopology::discover_at(&root);
    let _ = fs::remove_dir_all(&root);
    let topo = res?;
    let gpus = topo.gpu_nodes();
    if gpus.len() != 2 {
        return Err(format!("expected 2 mock GPUs, got {}", gpus.len()));
    }
    if gpus[0].doorbell_type() != HSA_CAP_DOORBELL_TYPE_2_0
        || gpus[0].gfx_target_version.arch_tag() != Some("gfx942")
        || gpus[1].gfx_target_version.arch_tag() != Some("gfx90a")
    {
        return Err("mock topology decode mismatch".to_string());
    }
    let route = topo
        .find_peer_route(1, 2)
        .ok_or_else(|| "missing mock XGMI route".to_string())?;
    if !route.is_xgmi || !route.p2p_supported || route.hops != 1 {
        return Err("mock XGMI route attributes invalid".to_string());
    }
    for (raw, tag) in [
        (90006, "gfx906"),
        (90010, "gfx90a"),
        (90402, "gfx942"),
        (90500, "gfx950"),
        (100300, "gfx1030"),
        (110000, "gfx1100"),
        (120000, "gfx1200"),
    ] {
        if GfxTargetVersion::from_raw(raw).arch_tag() != Some(tag) {
            return Err(format!("gfx_target_version {raw} did not map to {tag}"));
        }
    }
    let mut va = VaBumpAllocator::new(0x1000_0000, 0x1001_0000)?;
    if va.alloc(4096, 4096)? != 0x1000_0000 || va.alloc(4096, 8192)? != 0x1000_2000 {
        return Err("VaBumpAllocator alignment mismatch".to_string());
    }
    Ok(10)
}

fn verify_arch_contracts(errs: &mut Vec<String>) -> usize {
    let arches = [
        (ARCH_GFX906_VEGA20, MmaFamily::AmdDotI8F16, false, false, false, 65_536, 64, 102, 0),
        (ARCH_GFX90A_CDNA2, MmaFamily::AmdMfma16x16, true, false, false, 65_536, 64, 102, 256),
        (ARCH_GFX942_CDNA3, MmaFamily::AmdMfma16x16, true, true, false, 65_536, 64, 102, 256),
        (ARCH_GFX950_CDNA4, MmaFamily::AmdMfma16x16, true, true, true, 163_840, 64, 102, 256),
        (ARCH_GFX1030_RDNA2, MmaFamily::AmdDotI8F16, false, false, false, 65_536, 32, 106, 0),
        (ARCH_GFX1100_RDNA3, MmaFamily::AmdWmma16x16, true, false, false, 65_536, 32, 106, 0),
        (ARCH_GFX1200_RDNA4, MmaFamily::AmdWmma16x16, true, true, false, 65_536, 32, 106, 0),
    ];
    let mut checks = 0usize;
    for (caps, mma, bf16, fp8, fp4, lds, wave, sgprs, agprs) in arches {
        checks += 1;
        let lim = amd_arch_limits(caps.arch_tag);
        if caps.control_plane != ControlPlaneKind::AmdKfdAql
            || caps.primary_mma != mma
            || caps.max_smem_bytes != lds
            || caps.max_regs_per_thread != 256
            || caps.supports_bf16_tc != bf16
            || caps.supports_fp8_tc != fp8
            || caps.supports_fp4_tc != fp4
            || !caps.supports_imma_s8
            || lim.map(|l| (l.wavefront_size, l.max_sgprs, l.max_agprs, l.lds_bytes_per_cu))
                != Some((wave, sgprs, agprs, lds))
        {
            errs.push(format!("ArchCaps contract mismatch for {}", caps.arch_tag));
        }
    }
    checks
}

/// CLI entrypoint for `--audit-hal-amdkfd`.
pub fn run_audit_hal_amdkfd_cli() -> Result<(), String> {
    println!("=== Dyalith AMD Zero-ROCm HAL Audit (dyalith-hal-amdkfd) ===");
    println!(
        "Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon)"
    );
    match run_audit_hal_amdkfd() {
        Ok(s) => {
            println!("  [PASS] kfd_ioctl UAPI ABI checks:     {}", s.kfd_abi_checks);
            println!("  [PASS] AQL packet/ring/signal checks: {}", s.aql_layout_checks);
            println!("  [PASS] AMDHSA KD V3 layout/golden:    {}", s.kd_layout_checks);
            println!("  [PASS] ELF64 EM_AMDGPU round-trips:   {} (7 arches x V4/V5/V6)", s.elf_roundtrips);
            println!("  [PASS] Mock KFD topology/XGMI/VA:     {}", s.topology_checks);
            println!("  [PASS] Core AMD ArchCaps contracts:   {}", s.arch_contract_checks);
            println!("RESULT: PASS (0 violations)");
            Ok(())
        }
        Err(errs) => {
            for e in &errs {
                eprintln!("  [FAIL] {e}");
            }
            Err(format!("dyalith-hal-amdkfd audit failed with {} violation(s)", errs.len()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_hal_amdkfd_passes_offline() {
        let s = run_audit_hal_amdkfd().expect("offline HAL audit failed");
        assert!(s.kfd_abi_checks >= 50);
        assert!(s.aql_layout_checks >= 26);
        assert_eq!(s.kd_layout_checks, 18);
        assert_eq!(s.elf_roundtrips, 21);
        assert_eq!(s.topology_checks, 10);
        assert_eq!(s.arch_contract_checks, 7);
    }
}
