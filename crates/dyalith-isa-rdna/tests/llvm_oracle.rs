//! Offline unit & LLVM oracle verification tests for `dyalith-isa-rdna`.
//!
//! Uses `/usr/bin/llvm-objdump` and `/usr/bin/llvm-readelf` ONLY in offline tests
//! (gracefully skipped when absent in CI). The crate itself has zero runtime dependency
//! on LLVM, ROCm, HIP, HSA, or CUDA.

use std::path::Path;
use std::process::Command;

use dyalith_isa_rdna::audit_rdna::{audit_kernel_rdna, audit_kernel_rdna_with_descriptor};
use dyalith_isa_rdna::hsaco_rdna::{
    emit_hsaco_rdna, emit_hsaco_rdna_with_mach, parse_hsaco_rdna, AmhsaCodeObjectVersion,
    KernelDescriptorRdna, EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1151,
    EF_AMDGPU_MACH_AMDGCN_GFX1200, EF_AMDGPU_MACH_AMDGCN_GFX1201, RSRC1_DX10_CLAMP,
    RSRC1_IEEE_MODE,
};
use dyalith_isa_rdna::isa_rdna::{
    swizzle, DelayId, DelaySkip, GeneratedKernelRdna, Gfx11WaitCnt, MemScope, RdnaAsm, RdnaTarget,
    SSrc, Src, sreg,
};
use dyalith_isa_rdna::kernels_rdna::{all_gfx1100_kernels, all_gfx1200_kernels};

fn has_tool(path: &str) -> bool {
    Path::new(path).exists()
}

fn temp_file(tag: &str, ext: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("dyalith_rdna_{tag}_{pid}_{nanos}.{ext}"))
}

fn objdump_check(target: RdnaTarget, hsaco: &[u8], tag: &str) -> Option<String> {
    if !has_tool("/usr/bin/llvm-objdump") {
        return None;
    }
    let path = temp_file(tag, "hsaco");
    std::fs::write(&path, hsaco).expect("write temp hsaco");
    let out = Command::new("/usr/bin/llvm-objdump")
        .args([
            "-d",
            "--triple=amdgcn-amd-amdhsa",
            &format!("--mcpu={}", target.arch_tag()),
            path.to_str().unwrap(),
        ])
        .output()
        .expect("run llvm-objdump");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "llvm-objdump failed for {tag}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !stdout.contains("<unknown>")
            && !stdout.contains("invalid")
            && !stderr.contains("error")
            && !stderr.contains("warning"),
        "llvm-objdump reported unknown/invalid encoding for {tag}:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    Some(stdout)
}

fn emit_all_instruction_variants(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let l1 = a.label();
    let l2 = a.label();

    // SOP1 / SOP2 / SOPC / SOPK / SOPP
    a.s_mov_b32(0, SSrc::Sgpr(1));
    a.s_mov_b32(0, SSrc::imm_i32(0));
    a.s_mov_b32(0, SSrc::imm_i32(-1));
    a.s_mov_b32(0, SSrc::Literal(0x1234_5678));
    a.s_mov_b64(0, SSrc::Sgpr(2));
    a.s_not_b32(2, SSrc::Sgpr(0));
    a.s_and_saveexec_b32(2, SSrc::VccLo);
    a.s_add_u32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_add_u32(2, SSrc::Sgpr(0), SSrc::Literal(0x100));
    a.s_sub_u32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_addc_u32(3, SSrc::Sgpr(1), SSrc::Sgpr(2));
    a.s_mul_i32(2, SSrc::Sgpr(0), SSrc::imm_i32(16));
    a.s_lshl_b32(2, SSrc::Sgpr(0), SSrc::imm_i32(2));
    a.s_lshr_b32(2, SSrc::Sgpr(0), SSrc::imm_i32(2));
    a.s_ashr_i32(2, SSrc::Sgpr(0), SSrc::imm_i32(4));
    a.s_lshl_b64(2, SSrc::Sgpr(0), SSrc::imm_i32(2));
    a.s_lshr_b64(2, SSrc::Sgpr(0), SSrc::imm_i32(2));
    a.s_min_u32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_max_u32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_and_b32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_or_b32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_xor_b32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_bfe_u32(2, SSrc::Sgpr(0), SSrc::Literal(0x0008_0004));
    a.s_cselect_b32(2, SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_ge_i32(SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_lt_i32(SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_eq_u32(SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_lg_u32(SSrc::Sgpr(0), SSrc::imm_i32(0));
    a.s_cmp_gt_u32(SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_ge_u32(SSrc::Sgpr(0), SSrc::Sgpr(1));
    a.s_cmp_lt_u32(SSrc::Sgpr(0), SSrc::imm_i32(16));
    a.s_movk_i32(4, 0x1234);
    a.s_addk_i32(4, 0x10);
    a.s_nop(0);
    a.s_clause(1);
    a.s_delay_alu(DelayId::ValuDep2, DelaySkip::Next, DelayId::ValuDep1);
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    a.s_delay_alu(DelayId::SaluCycle1, DelaySkip::None, DelayId::NoDep);
    a.s_cbranch_scc0(l1);
    a.s_cbranch_scc1(l1);
    a.s_cbranch_execz(l1);
    a.s_cbranch_execnz(l1);
    a.s_branch(l2);
    a.bind_label(l1);
    a.s_nop(1);
    a.bind_label(l2);

    // Target-specific waits & barriers
    match target {
        RdnaTarget::Gfx1100 => {
            a.s_waitcnt(Gfx11WaitCnt::ALL);
            a.s_waitcnt(Gfx11WaitCnt::VM_ZERO);
            a.s_waitcnt(Gfx11WaitCnt::LGKM_ZERO);
            a.s_waitcnt(Gfx11WaitCnt::EXP_ZERO);
            a.s_waitcnt(Gfx11WaitCnt {
                vmcnt: 1,
                lgkmcnt: 2,
                expcnt: 7,
            });
            a.s_waitcnt_vscnt(0);
            a.s_waitcnt_vscnt(1);
            a.s_barrier();
        }
        RdnaTarget::Gfx1200 => {
            a.s_wait_loadcnt(0);
            a.s_wait_loadcnt(0x3F);
            a.s_wait_storecnt(0);
            a.s_wait_dscnt(0);
            a.s_wait_kmcnt(0);
            a.s_wait_expcnt(0);
            a.s_wait_loadcnt_dscnt(1, 2);
            a.s_wait_storecnt_dscnt(1, 2);
            a.s_barrier_signal_wg();
            a.s_barrier_wait_wg();
        }
    }

    // SMEM
    a.s_load_b32(4, 0, 0x18);
    a.s_load_b32_soff(4, 0, 2, 0x18);
    a.s_load_b64(4, 0, 0x8);
    a.s_load_b128(4, 0, 0x20);
    a.emit_wait_smem();

    // VOP1
    a.v_mov_b32(0, Src::V(1));
    a.v_mov_b32(0, Src::sgpr(1));
    a.v_mov_b32(0, Src::f32(1.0));
    a.v_mov_b32(0, Src::f32(0.5));
    a.v_mov_b32(0, Src::lit(0x3A80_0000));
    a.v_readfirstlane_b32(10, 0);
    a.v_cvt_f32_i32(1, Src::V(0));
    a.v_cvt_f32_u32(1, Src::V(0));
    a.v_cvt_u32_f32(1, Src::V(0));
    a.v_cvt_i32_f32(1, Src::V(0));
    a.v_cvt_f16_f32_lo(1, Src::V(0));
    a.v_cvt_f16_f32_hi(1, Src::V(0));
    a.v_cvt_f32_f16_lo(1, 0);
    a.v_cvt_f32_f16_hi(1, 0);
    a.v_cvt_f32_ubyte0(1, Src::V(0));
    a.v_cvt_f32_ubyte1(2, Src::V(1));
    a.v_cvt_f32_ubyte2(3, Src::V(2));
    a.v_cvt_f32_ubyte3(4, Src::V(3));
    a.v_cvt_f32_ubyte0(1, Src::sgpr(1));
    a.v_cvt_f32_ubyte3(1, Src::lit(0x1234_5678));
    a.v_trunc_f32(1, Src::V(0));
    a.v_floor_f32(1, Src::V(0));
    a.v_exp_f32(1, Src::V(0));
    a.v_log_f32(1, Src::V(0));
    a.v_rcp_f32(1, Src::V(0));
    a.v_rsq_f32(1, Src::V(0));
    a.v_sqrt_f32(1, Src::V(0));
    a.v_sin_f32(1, Src::V(0));
    a.v_cos_f32(1, Src::V(0));
    a.v_bfrev_b32(1, Src::V(0));
    if target.is_gfx12() {
        a.v_cvt_f32_fp8(1, 0);
        a.v_cvt_f32_bf8(1, 0);
    }

    // VOP2
    a.v_cndmask_b32(2, Src::V(0), 1);
    a.v_add_f32(2, Src::V(0), 1);
    a.v_add_f32(2, Src::f32(1.0), 0);
    a.v_sub_f32(2, Src::V(0), 1);
    a.v_mul_f32(2, Src::V(0), 1);
    a.v_mul_f32(2, Src::lit(0x3F31_7218), 1);
    a.v_mul_u32_u24(2, Src::V(0), 1);
    a.v_min_f32(2, Src::V(0), 1);
    a.v_max_f32(2, Src::V(0), 1);
    a.v_max_f32(2, Src::int(0), 0);
    a.v_min_u32(2, Src::V(0), 1);
    a.v_max_u32(2, Src::V(0), 1);
    a.v_lshlrev_b32(2, Src::int(2), 0);
    a.v_lshrrev_b32(2, Src::int(2), 0);
    a.v_ashrrev_i32(2, Src::int(16), 0);
    a.v_and_b32(2, Src::lit(0x7FFF_FFFF), 0);
    a.v_or_b32(2, Src::V(0), 1);
    a.v_xor_b32(2, Src::lit(0x8000_0000), 0);
    a.v_add_co_ci_u32(3, Src::V(1), 2);
    a.v_add_nc_u32(2, Src::int(16), 1);
    a.v_add_nc_u32(2, Src::lit(0x1000), 0);
    a.v_sub_nc_u32(2, Src::V(0), 1);
    a.v_subrev_nc_u32(2, Src::V(0), 1);
    a.v_fmac_f32(2, Src::V(0), 1);
    a.v_cvt_pk_rtz_f16_f32(2, Src::V(0), 1);

    // VOPC e32 + e64
    a.v_cmp_lt_f32(Src::V(0), 1);
    a.v_cmp_gt_f32(Src::V(0), 1);
    a.v_cmp_ge_f32(Src::V(0), 1);
    a.v_cmp_lt_u32(Src::V(0), 1);
    a.v_cmp_le_u32(Src::V(0), 1);
    a.v_cmp_gt_u32(Src::V(0), 1);
    a.v_cmp_ne_u32(Src::V(0), 1);
    a.v_cmp_ge_u32(Src::V(0), 1);
    a.v_cmp_lt_f32_e64(10, Src::V(0), Src::V(1));
    a.v_cmp_gt_f32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(0));
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(0));
    a.v_cmp_eq_u32_e64(sreg::VCC_LO, Src::V(0), Src::int(0));
    a.v_cmp_gt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(0));
    a.v_cmp_ge_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(0));

    // VOP3
    a.v_cndmask_b32_e64(3, Src::V(0), Src::V(1), SSrc::Sgpr(0));
    a.v_bfe_u32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_bfe_i32(3, Src::V(0), Src::int(4), Src::int(4));
    a.v_bfi_b32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_fma_f32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_fma_f32_neg(3, Src::V(0), Src::V(1), Src::V(2), 1);
    a.v_max3_f32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_med3_f32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_perm_b32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_lshl_add_u32(3, Src::V(0), Src::int(2), Src::V(1));
    a.v_add3_u32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_and_or_b32(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_permlane16_b32(7, 5, SSrc::Sgpr(1), SSrc::Sgpr(2));
    a.v_permlanex16_b32(1, 0, SSrc::imm_i32(-1), SSrc::imm_i32(-1));
    a.v_mad_u64_u32(4, sreg::NULL, Src::V(0), Src::V(1), 2);
    a.v_add_co_u32(2, sreg::VCC_LO, Src::V(0), Src::V(1));
    a.v_add_co_ci_u32_e64(5, sreg::VCC_LO, Src::sgpr(5), Src::int(0), SSrc::VccLo);
    a.v_mbcnt_lo_u32_b32(0, Src::int(-1), Src::int(0));
    a.v_mul_lo_u32(2, Src::V(0), Src::V(1));
    a.v_mul_hi_u32(2, Src::V(0), Src::V(1));
    a.v_readlane_b32(10, 0, SSrc::imm_i32(0));
    if target.is_gfx12() {
        a.v_cvt_pk_fp8_f32(2, Src::V(0), Src::V(1));
        a.v_cvt_pk_bf8_f32(2, Src::V(0), Src::V(1));
    }

    // VOP3P dots + WMMA
    a.v_dot2_f32_f16(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_dot2_f32_bf16(3, Src::V(0), Src::V(1), Src::V(2));
    a.v_dot4_i32_iu8(3, Src::V(0), Src::V(1), Src::V(2), 0);
    a.v_dot4_i32_iu8(3, Src::V(0), Src::V(1), Src::V(2), 1);
    match target {
        RdnaTarget::Gfx1100 => {
            a.v_wmma_f32_16x16x16_f16(24, 0, 8, 24);
            a.v_wmma_f32_16x16x16_bf16(24, 0, 8, 24);
            a.v_wmma_f16_16x16x16_f16(24, 0, 8, 24);
            a.v_wmma_i32_16x16x16_iu8(24, 4, 8, 24);
        }
        RdnaTarget::Gfx1200 => {
            a.v_wmma_f32_16x16x16_f16(24, 4, 8, 24);
            a.v_wmma_f32_16x16x16_bf16(24, 4, 8, 24);
            a.v_wmma_i32_16x16x16_iu8(24, 4, 6, 24);
            a.v_wmma_f32_16x16x16_fp8_fp8(24, 4, 6, 24);
            a.v_wmma_f32_16x16x16_fp8_bf8(24, 4, 6, 24);
            a.v_wmma_f32_16x16x16_bf8_fp8(24, 4, 6, 24);
        }
    }

    // DS
    a.ds_swizzle_b32(1, 0, swizzle::swap(16));
    a.ds_swizzle_b32(1, 0, swizzle::swap(8));
    a.ds_swizzle_b32(1, 0, swizzle::swap(4));
    a.ds_swizzle_b32(1, 0, swizzle::swap(2));
    a.ds_swizzle_b32(1, 0, swizzle::swap(1));
    a.ds_swizzle_b32(1, 0, swizzle::quad_perm(0, 1, 2, 3));
    a.ds_swizzle_b32(1, 0, swizzle::IDENTITY);
    a.emit_wait_ds();
    a.ds_bpermute_b32(2, 0, 1);
    a.emit_wait_ds();
    a.ds_store_b32(0, 1, 16);
    a.ds_store_b64(0, 2, 16);
    a.ds_store_b128(0, 4, 32);
    a.ds_load_u16(1, 0, 0);
    a.ds_load_b32(1, 0, 16);
    a.ds_load_b64(2, 0, 16);
    a.ds_load_b128(4, 0, 32);
    a.emit_wait_ds();

    // GLOBAL (64-bit FLAT on gfx11 vs 96-bit VGLOBAL on gfx12)
    a.global_load_u8(5, 10, sreg::NULL, 0);
    a.global_load_i8(5, 10, sreg::NULL, 0);
    a.global_load_u16(5, 10, sreg::NULL, 0);
    a.global_load_b32(5, 10, sreg::NULL, 0x123);
    a.global_load_b32(5, 10, 6, -16);
    a.global_load_b64(4, 10, sreg::NULL, 0);
    a.global_load_b128(4, 10, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.global_store_b8(10, 7, sreg::NULL, 0);
    a.global_store_b16(10, 7, sreg::NULL, 0);
    a.global_store_b32(10, 7, sreg::NULL, 0x123);
    a.global_store_b32(10, 7, 6, 0x123);
    a.global_store_b64(10, 2, sreg::NULL, 0);
    a.global_store_b128(10, 12, sreg::NULL, 0x20);
    a.global_atomic_add_u32(10, 7, sreg::NULL, 0);
    a.global_atomic_add_f32(10, 7, sreg::NULL, 4, MemScope::Cu);
    if target.is_gfx12() {
        a.global_atomic_add_f32(10, 7, sreg::NULL, 0, MemScope::Sys);
    }
    a.emit_wait_vmem_store();
    a.s_sendmsg_dealloc_vgprs();
    a.s_endpgm();

    GeneratedKernelRdna {
        name: format!("oracle_all_{}", target.arch_tag()),
        target,
        code: a.finish(),
        vgprs: 32,
        sgprs: 16,
        lds_bytes: 2048,
        kernarg_bytes: 32,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    }
}

#[test]
fn llvm_oracle_verifies_every_instruction_variant_gfx1100_and_gfx1200() {
    for target in [RdnaTarget::Gfx1100, RdnaTarget::Gfx1200] {
        let k = emit_all_instruction_variants(target);
        let rep = audit_kernel_rdna(&k);
        assert!(
            rep.ok(),
            "{} oracle kernel failed static audit: {:?}",
            target.arch_tag(),
            rep.violations
        );
        let hsaco = emit_hsaco_rdna(target, AmhsaCodeObjectVersion::V5, &[k]);
        if let Some(dis) = objdump_check(target, &hsaco, &format!("all_{}", target.arch_tag())) {
            let dis_insns = dis.lines().filter(|l| l.contains("//")).count();
            assert_eq!(
                dis_insns,
                rep.insn_count,
                "{}: instruction count mismatch between static auditor ({}) and llvm-objdump ({}):\n{dis}",
                target.arch_tag(),
                rep.insn_count,
                dis_insns
            );
            if target.is_gfx12() {
                assert!(dis.contains("s_wait_loadcnt"));
                assert!(dis.contains("s_wait_dscnt"));
                assert!(dis.contains("s_wait_kmcnt"));
                assert!(dis.contains("s_barrier_signal"));
                assert!(dis.contains("s_barrier_wait"));
                assert!(dis.contains("v_wmma_f32_16x16x16_fp8_fp8"));
            } else {
                assert!(dis.contains("s_waitcnt vmcnt(0)"));
                assert!(dis.contains("s_waitcnt_vscnt"));
                assert!(dis.contains("s_barrier"));
                assert!(dis.contains("v_wmma_f32_16x16x16_f16"));
            }
        }
    }
}

#[test]
fn all_44_kernels_pass_static_audit_and_llvm_objdump() {
    let k11 = all_gfx1100_kernels();
    let k12 = all_gfx1200_kernels();
    assert_eq!(k11.len(), 23);
    assert_eq!(k12.len(), 25);
    assert_eq!(k11.len() + k12.len(), 48);

    for (target, kernels) in [
        (RdnaTarget::Gfx1100, k11),
        (RdnaTarget::Gfx1200, k12),
    ] {
        let mut expected_total_insns = 0usize;
        for k in &kernels {
            let rep = audit_kernel_rdna(k);
            assert!(
                rep.ok(),
                "{} failed static audit: {:?}",
                k.name,
                rep.violations
            );
            assert_eq!(rep.private_segment_fixed_size, 0, "{} PRIV!=0", k.name);
            assert_eq!(rep.vector_spill_count, 0, "{} VSP!=0", k.name);
            assert_eq!(rep.scalar_spill_count, 0, "{} SSP!=0", k.name);
            assert!(rep.high_occupancy, "{} exceeds VGPR<=64", k.name);
            if k.name.contains("ubyte_unpack") {
                assert!(rep.ubyte_cvt_count >= 4, "{} missing v_cvt_f32_ubyte0..3", k.name);
            }
            expected_total_insns += rep.insn_count;
        }
        let hsaco = emit_hsaco_rdna(target, AmhsaCodeObjectVersion::V5, &kernels);
        let parsed = parse_hsaco_rdna(&hsaco).expect("parse hsaco");
        assert_eq!(parsed.abi_version, AmhsaCodeObjectVersion::V5 as u8);
        assert_eq!(parsed.e_flags, target.ef_amdgpu_mach());
        assert_eq!(parsed.kernels.len(), kernels.len());
        for (orig, pk) in kernels.iter().zip(parsed.kernels.iter()) {
            assert_eq!(orig.name, pk.name);
            assert_eq!(orig.code, pk.code);
            assert!(pk.descriptor.is_wave32());
            assert_eq!(
                (pk.descriptor.compute_pgm_rsrc1 & (RSRC1_DX10_CLAMP | RSRC1_IEEE_MODE)) != 0,
                !target.is_gfx12()
            );
        }

        if let Some(dis) = objdump_check(target, &hsaco, &format!("suite_{}", target.arch_tag())) {
            // Skip zero-fill inter-symbol alignment words (0x0000_0000) printed as v_add_f32 v0, v0, v0.
            let dis_insns = dis
                .lines()
                .filter(|l| l.contains("//") && !l.ends_with(": 00000000"))
                .count();
            assert_eq!(
                dis_insns, expected_total_insns,
                "{}: dis_insns={dis_insns} != expected={expected_total_insns}",
                target.arch_tag()
            );
        }
    }
}

#[test]
fn hsaco_family_mach_flags_verified_with_readelf() {
    let k11 = &all_gfx1100_kernels()[..1];
    let k12 = &all_gfx1200_kernels()[..1];
    for (mach, label, ks) in [
        (EF_AMDGPU_MACH_AMDGCN_GFX1100, "0x41", k11),
        (EF_AMDGPU_MACH_AMDGCN_GFX1151, "0x4a", k11),
        (EF_AMDGPU_MACH_AMDGCN_GFX1200, "0x48", k12),
        (EF_AMDGPU_MACH_AMDGCN_GFX1201, "0x4e", k12),
    ] {
        let hsaco = emit_hsaco_rdna_with_mach(mach, AmhsaCodeObjectVersion::V6, ks);
        let parsed = parse_hsaco_rdna(&hsaco).unwrap();
        assert_eq!(parsed.e_flags, mach);
        assert_eq!(parsed.abi_version, 4);
        if has_tool("/usr/bin/llvm-readelf") {
            let p = temp_file(label, "hsaco");
            std::fs::write(&p, &hsaco).unwrap();
            let out = Command::new("/usr/bin/llvm-readelf")
                .args(["-h", "-l", "-S", "-s", p.to_str().unwrap()])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(out.status.success());
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(txt.contains("EM_AMDGPU"));
            assert!(txt.contains("AMDGPU - HSA"));
            assert!(txt.contains("ABI Version:                       4"));
            assert!(txt.contains(label), "missing mach {label} in:\n{txt}");
            assert!(txt.contains(".kd"));
        }
    }
}

#[test]
fn static_auditor_catches_real_hazards_and_arch_violations() {
    // 1. Reading SMEM loaded register before wait on gfx1200
    let mut a = RdnaAsm::new(RdnaTarget::Gfx1200);
    a.s_load_b32(4, 0, 0);
    a.s_add_u32(5, SSrc::Sgpr(4), SSrc::imm_i32(1));
    a.s_endpgm();
    let bad_smem = GeneratedKernelRdna {
        name: "bad_smem".into(),
        target: RdnaTarget::Gfx1200,
        code: a.finish(),
        vgprs: 8,
        sgprs: 12,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };
    let r = audit_kernel_rdna(&bad_smem);
    assert!(!r.ok());
    assert!(r.violations.iter().any(|v| v.contains("SMEM wait")));

    // 2. Reading VMEM loaded VGPR before s_waitcnt vmcnt(0) on gfx1100
    let mut b = RdnaAsm::new(RdnaTarget::Gfx1100);
    b.global_load_b32(2, 0, sreg::NULL, 0);
    b.v_add_f32(3, Src::V(2), 2);
    b.s_endpgm();
    let bad_vmem = GeneratedKernelRdna {
        name: "bad_vmem".into(),
        target: RdnaTarget::Gfx1100,
        code: b.finish(),
        vgprs: 8,
        sgprs: 12,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };
    let r = audit_kernel_rdna(&bad_vmem);
    assert!(!r.ok());
    assert!(r.violations.iter().any(|v| v.contains("VMEM load wait")));

    // 3. Unpaired s_barrier_signal on gfx1200
    let mut c = RdnaAsm::new(RdnaTarget::Gfx1200);
    c.s_barrier_signal_wg();
    c.s_endpgm();
    let bad_bar = GeneratedKernelRdna {
        name: "bad_bar".into(),
        target: RdnaTarget::Gfx1200,
        code: c.finish(),
        vgprs: 8,
        sgprs: 12,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };
    let r = audit_kernel_rdna(&bad_bar);
    assert!(!r.ok());
    assert!(r.violations.iter().any(|v| v.contains("unmatched s_barrier_signal")));

    // 4. Out-of-bounds branch & missing s_endpgm
    let mut d = RdnaAsm::new(RdnaTarget::Gfx1100);
    d.s_branch_raw(100);
    let bad_br = GeneratedKernelRdna {
        name: "bad_br".into(),
        target: RdnaTarget::Gfx1100,
        code: d.finish(),
        vgprs: 8,
        sgprs: 12,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };
    let r = audit_kernel_rdna(&bad_br);
    assert!(!r.ok());
    assert!(r.violations.iter().any(|v| v.contains("missing s_endpgm")));
    assert!(r.violations.iter().any(|v| v.contains("branch target")));

    // 5. FP8 WMMA injected into gfx1100 stream must be rejected
    let mut g12 = RdnaAsm::new(RdnaTarget::Gfx1200);
    g12.v_wmma_f32_16x16x16_fp8_fp8(24, 4, 6, 24);
    g12.s_endpgm();
    let bad_fp8_on_g11 = GeneratedKernelRdna {
        name: "bad_fp8_on_g11".into(),
        target: RdnaTarget::Gfx1100,
        code: g12.finish(),
        vgprs: 32,
        sgprs: 16,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };
    let r = audit_kernel_rdna(&bad_fp8_on_g11);
    assert!(!r.ok());
    assert!(r.violations.iter().any(|v| v.contains("FP8/BF8 WMMA")));
}

#[test]
fn static_auditor_enforces_zero_spill_priv_vsp_ssp_and_occupancy() {
    let mk = |target: RdnaTarget, code: Vec<u8>, vgprs: u32| GeneratedKernelRdna {
        name: "spill_test".into(),
        target,
        code,
        vgprs,
        sgprs: 16,
        lds_bytes: 0,
        kernarg_bytes: 16,
        block_x: 32,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    };

    // 1. PRIV!=0 caught in descriptor
    let mut noop = RdnaAsm::new(RdnaTarget::Gfx1200);
    noop.s_endpgm();
    let k = mk(RdnaTarget::Gfx1200, noop.finish(), 8);
    let mut bad_kd = KernelDescriptorRdna::from_kernel(&k, 0);
    bad_kd.private_segment_fixed_size = 32;
    let rp = audit_kernel_rdna_with_descriptor(&k, &bad_kd);
    assert!(!rp.ok());
    assert!(rp.violations.iter().any(|v| v.contains("PRIV!=0")));

    // 2. gfx1100 scratch_load_b32 (seg=1) & MUBUF buffer_load_b32 offen caught as VSP!=0
    let mut s11 = Vec::new();
    s11.extend_from_slice(&0xDC51_0000u32.to_le_bytes());
    s11.extend_from_slice(&0x00FC_0001u32.to_le_bytes());
    s11.extend_from_slice(&0xBFB0_0000u32.to_le_bytes());
    let r = audit_kernel_rdna(&mk(RdnaTarget::Gfx1100, s11, 8));
    assert!(!r.ok());
    assert_eq!(r.vector_spill_count, 1);
    assert!(r.violations.iter().any(|v| v.contains("VSP!=0")));

    let mut b11 = Vec::new();
    b11.extend_from_slice(&0xE050_0000u32.to_le_bytes());
    b11.extend_from_slice(&0x8040_0001u32.to_le_bytes()); // offen bit 22 (LLVM 23.1.7 verified)
    b11.extend_from_slice(&0xBFB0_0000u32.to_le_bytes());
    let r = audit_kernel_rdna(&mk(RdnaTarget::Gfx1100, b11, 8));
    assert!(!r.ok());
    assert_eq!(r.vector_spill_count, 1);
    assert!(r.violations.iter().any(|v| v.contains("buffer_*_offen")));

    // 3. gfx1200 VSCRATCH (0xED) & VBUFFER buffer_load_b32 offen (0xC4, w1 bit 30) caught as VSP!=0
    let mut s12 = Vec::new();
    s12.extend_from_slice(&0xED05_007Cu32.to_le_bytes());
    s12.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s12.extend_from_slice(&0x0000_0001u32.to_le_bytes());
    s12.extend_from_slice(&0xBFB0_0000u32.to_le_bytes());
    let r = audit_kernel_rdna(&mk(RdnaTarget::Gfx1200, s12, 8));
    assert!(!r.ok());
    assert_eq!(r.vector_spill_count, 1);
    assert!(r.violations.iter().any(|v| v.contains("VSCRATCH")));

    let mut b12 = Vec::new();
    b12.extend_from_slice(&0xC405_007Cu32.to_le_bytes());
    b12.extend_from_slice(&0x4080_0000u32.to_le_bytes()); // offen bit 30
    b12.extend_from_slice(&0x0000_0001u32.to_le_bytes());
    b12.extend_from_slice(&0xBFB0_0000u32.to_le_bytes());
    let r = audit_kernel_rdna(&mk(RdnaTarget::Gfx1200, b12, 8));
    assert!(!r.ok());
    assert_eq!(r.vector_spill_count, 1);
    assert!(r.violations.iter().any(|v| v.contains("buffer_*_offen")));

    // 4. Occupancy tier check: VGPR<=64 HIGH, >64 LOW
    let mut hi = RdnaAsm::new(RdnaTarget::Gfx1100);
    hi.s_endpgm();
    let rhi = audit_kernel_rdna(&mk(RdnaTarget::Gfx1100, hi.finish(), 64));
    assert!(rhi.ok() && rhi.high_occupancy && rhi.occupancy_tier == "HIGH");

    let mut lo = RdnaAsm::new(RdnaTarget::Gfx1100);
    lo.s_endpgm();
    let rlo = audit_kernel_rdna(&mk(RdnaTarget::Gfx1100, lo.finish(), 72));
    assert!(rlo.ok() && !rlo.high_occupancy && rlo.occupancy_tier == "LOW");
}
