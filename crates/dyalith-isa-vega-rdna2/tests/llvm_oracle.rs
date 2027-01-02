//! Comprehensive pure-Rust static-audit tests + offline LLVM 23 oracle cross-verification
//! for `dyalith-isa-vega-rdna2` (`gfx906` Vega 20 Wave64 & `gfx1030` RDNA 2 Wave32).
//!
//! Offline oracle tests invoke `/usr/bin/llvm-objdump` / `/usr/bin/llvm-mc` ONLY during `cargo test`
//! (never linked at runtime) and gracefully skip if the binaries are absent in minimal CI images.

use std::path::Path;
use std::process::Command;

use dyalith_isa_vega_rdna2::arch_vega_rdna2::{AmdTarget, GeneratedKernelAmd};
use dyalith_isa_vega_rdna2::audit_vega_rdna2::audit_kernel_amd;
use dyalith_isa_vega_rdna2::hsaco_vega_rdna2::{emit_hsaco_v3, parse_hsaco};
use dyalith_isa_vega_rdna2::isa_gfx1030::{AsmGfx1030, GFX1030_NULL, VCC_LO as VCC_LO_1030};
use dyalith_isa_vega_rdna2::isa_gfx906::{
    swizzle_xor_offset, AsmGfx906, CmpOp, Sgpr, Ssrc, Vgpr, Vsrc, EXEC_LO, GFX906_GLOBAL_SADDR_OFF,
    VCC_LO,
};
use dyalith_isa_vega_rdna2::kernels_vega_rdna2::{all_gfx1030_kernels, all_gfx906_kernels};

fn build_all_variants_gfx906() -> Vec<u8> {
    let mut a = AsmGfx906::new();
    let lbl = a.create_label();
    // SOP1
    a.s_mov_b32(Sgpr(0), Ssrc::s(1));
    a.s_mov_b32(Sgpr(2), Ssrc::int(0));
    a.s_mov_b32(Sgpr(3), Ssrc::int(42));
    a.s_mov_b32(Sgpr(4), Ssrc::int(64));
    a.s_mov_b32(Sgpr(5), Ssrc::int(-1));
    a.s_mov_b32(Sgpr(6), Ssrc::u32(0x1234_5678));
    a.s_mov_b32(Sgpr(7), Ssrc::vcc_lo());
    a.s_mov_b32(Sgpr(8), Ssrc::exec_lo());
    a.s_mov_b64(Sgpr(0), Ssrc::s(2));
    a.s_mov_b64(Sgpr(2), Ssrc::int(0));
    a.s_mov_b64(Sgpr(4), Ssrc::exec_lo());
    a.s_not_b32(Sgpr(0), Ssrc::s(1));
    a.s_not_b64(Sgpr(0), Ssrc::s(2));
    a.s_and_saveexec_b64(Sgpr(2), Ssrc::vcc_lo());
    a.s_mov_b64(Sgpr(EXEC_LO), Ssrc::s(2));
    // SOP2
    a.s_add_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_add_u32(Sgpr(0), Ssrc::s(1), Ssrc::int(4));
    a.s_add_u32(Sgpr(0), Ssrc::s(1), Ssrc::u32(0x100));
    a.s_sub_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_add_i32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_sub_i32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_addc_u32(Sgpr(1), Ssrc::s(2), Ssrc::s(3));
    a.s_subb_u32(Sgpr(1), Ssrc::s(2), Ssrc::s(3));
    a.s_min_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_max_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_cselect_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_cselect_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_and_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(63));
    a.s_and_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_or_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_or_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_xor_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_andn2_b64(Sgpr(EXEC_LO), Ssrc::s(2), Ssrc::exec_lo());
    a.s_lshl_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(2));
    a.s_lshl_b64(Sgpr(0), Ssrc::s(2), Ssrc::int(2));
    a.s_lshr_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(2));
    a.s_lshr_b64(Sgpr(0), Ssrc::s(2), Ssrc::int(2));
    a.s_mul_i32(Sgpr(0), Ssrc::s(1), Ssrc::int(16));
    // SOPC
    a.s_cmp_eq_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lg_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lt_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_ge_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_gt_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_le_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lt_i32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_ge_i32(Ssrc::s(0), Ssrc::s(1));
    // SOPK
    a.s_movk_i32(Sgpr(0), 0x1234);
    a.s_addk_i32(Sgpr(0), -1);
    // SOPP
    a.s_nop(0);
    a.s_nop(3);
    a.s_barrier();
    a.s_waitcnt_vmcnt(0);
    a.s_waitcnt_lgkmcnt(0);
    a.s_waitcnt_all();
    a.s_waitcnt(1, 7, 2);
    a.s_waitcnt(31, 7, 15);
    a.s_waitcnt(0, 0, 0);
    a.s_branch(lbl);
    a.s_cbranch_scc0(lbl);
    a.s_cbranch_scc1(lbl);
    a.s_cbranch_vccz(lbl);
    a.s_cbranch_vccnz(lbl);
    a.s_cbranch_execz(lbl);
    a.s_cbranch_execnz(lbl);
    a.bind_label(lbl);
    // SMEM
    a.s_load_dword(Sgpr(4), Sgpr(0), 0x0);
    a.s_load_dword(Sgpr(5), Sgpr(0), 0x10);
    a.s_load_dword_soff(Sgpr(4), Sgpr(0), Sgpr(2));
    a.s_load_dwordx2(Sgpr(6), Sgpr(0), 0x8);
    a.s_load_dwordx4(Sgpr(8), Sgpr(0), 0x20);
    a.s_load_dwordx8(Sgpr(8), Sgpr(0), 0x0);
    a.s_load_dwordx16(Sgpr(16), Sgpr(0), 0x0);
    a.s_memtime(Sgpr(4));
    // VOP1
    a.v_mov_b32(Vgpr(0), Vsrc::V(1));
    a.v_mov_b32(Vgpr(0), Vsrc::S(2));
    a.v_mov_b32(Vgpr(0), Vsrc::int(0));
    a.v_mov_b32(Vgpr(0), Vsrc::f32(1.0));
    a.v_mov_b32(Vgpr(0), Vsrc::f32(-0.5));
    a.v_mov_b32(Vgpr(0), Vsrc::u32(0x1234_5678));
    a.v_readfirstlane_b32(Sgpr(0), Vgpr(1));
    a.v_cvt_f32_i32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_u32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_u32_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_i32_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f16_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_f16(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_ubyte0(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_ubyte1(Vgpr(2), Vsrc::V(3));
    a.v_cvt_f32_ubyte2(Vgpr(4), Vsrc::V(5));
    a.v_cvt_f32_ubyte3(Vgpr(6), Vsrc::V(7));
    a.v_cvt_f32_ubyte0(Vgpr(0), Vsrc::S(1));
    a.v_cvt_f32_ubyte3(Vgpr(0), Vsrc::u32(0x1234_5678));
    a.v_fract_f32(Vgpr(0), Vsrc::V(1));
    a.v_trunc_f32(Vgpr(0), Vsrc::V(1));
    a.v_rndne_f32(Vgpr(0), Vsrc::V(1));
    a.v_floor_f32(Vgpr(0), Vsrc::V(1));
    a.v_exp_f32(Vgpr(0), Vsrc::V(1));
    a.v_log_f32(Vgpr(0), Vsrc::V(1));
    a.v_rcp_f32(Vgpr(0), Vsrc::V(1));
    a.v_rsq_f32(Vgpr(0), Vsrc::V(1));
    a.v_sqrt_f32(Vgpr(0), Vsrc::V(1));
    a.v_not_b32(Vgpr(0), Vsrc::V(1));
    // VOP2
    a.v_cndmask_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_f32(Vgpr(0), Vsrc::S(1), Vgpr(2));
    a.v_sub_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_subrev_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_mul_f32(Vgpr(0), Vsrc::f32(0.5), Vgpr(2));
    a.v_mul_i32_i24(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_mul_u32_u24(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_i32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_i32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_lshrrev_b32(Vgpr(0), Vsrc::int(4), Vgpr(1));
    a.v_ashrrev_i32(Vgpr(0), Vsrc::int(16), Vgpr(1));
    a.v_lshlrev_b32(Vgpr(0), Vsrc::int(16), Vgpr(1));
    a.v_and_b32(Vgpr(0), Vsrc::int(15), Vgpr(1));
    a.v_or_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_xor_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_mac_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_fmac_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_co_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_addc_co_u32(Vgpr(1), Vsrc::int(0), Vgpr(2));
    a.v_add_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_sub_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_subrev_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    // VOPC + VOP3 cmp
    for cmp in [CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt, CmpOp::Ne, CmpOp::Ge] {
        a.v_cmp_u32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_i32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_f32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_u32_e64(cmp, VCC_LO, Vsrc::V(0), Vsrc::S(2));
        a.v_cmp_i32_e64(cmp, 4, Vsrc::V(0), Vsrc::S(2));
        a.v_cmp_f32_e64(cmp, VCC_LO, Vsrc::V(0), Vsrc::S(2));
    }
    a.v_cmpx_lt_u32_e64(VCC_LO, Vsrc::V(0), Vsrc::S(2));
    // VOP3 & VOP3P DL-Ops
    a.v_cndmask_b32_e64(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Sgpr(4));
    a.v_mad_f32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_fma_f32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_fma_f32(Vgpr(0), Vsrc::S(2), Vsrc::V(1), Vsrc::V(0));
    a.v_mad_u32_u24(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_bfe_u32(Vgpr(0), Vsrc::V(1), Vsrc::int(4), Vsrc::int(4));
    a.v_bfe_i32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::int(4));
    a.v_bfi_b32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_perm_b32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_lshl_add_u32(Vgpr(0), Vsrc::V(1), Vsrc::int(2), Vsrc::V(2));
    a.v_add3_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_mul_lo_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_mul_hi_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_readlane_b32(Sgpr(0), Vgpr(1), Ssrc::int(31));
    a.v_readlane_b32(Sgpr(1), Vgpr(1), Ssrc::int(63));
    a.v_writelane_b32(Vgpr(0), Ssrc::s(1), Ssrc::int(0));
    a.v_mbcnt_lo_u32_b32(Vgpr(0), Vsrc::int(-1), Vsrc::int(0));
    a.v_mbcnt_hi_u32_b32(Vgpr(0), Vsrc::int(-1), Vsrc::V(0));
    a.v_pack_b32_f16(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_dot4_i32_i8(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot4_i32_i8(Vgpr(0), Vsrc::S(2), Vsrc::V(1), Vsrc::V(0));
    a.v_dot4_u32_u8(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot2_f32_f16(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot2_f32_f16(Vgpr(0), Vsrc::V(1), Vsrc::S(2), Vsrc::V(0));
    // GLOBAL
    a.global_load_ubyte(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_sbyte(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_ushort(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_sshort(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 16);
    a.global_load_dword(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, -4);
    a.global_load_dword(Vgpr(0), Vgpr(1), 2, 64);
    a.global_load_dword_glc(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx2(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx4(Vgpr(0), Vgpr(2), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_store_byte(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 1);
    a.global_store_short(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 4);
    a.global_store_dword(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 16);
    a.global_store_dword_glc(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_store_dwordx2(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_store_dwordx4(Vgpr(2), Vgpr(0), GFX906_GLOBAL_SADDR_OFF, 0);
    a.global_atomic_add_u32_glc(Vgpr(0), Vgpr(2), Vgpr(1), GFX906_GLOBAL_SADDR_OFF, 0);
    // DS
    a.ds_write_b32(Vgpr(0), Vgpr(1), 16);
    a.ds_write_b64(Vgpr(0), Vgpr(2), 0);
    a.ds_write_b128(Vgpr(0), Vgpr(4), 0);
    a.ds_read_b32(Vgpr(0), Vgpr(1), 16);
    a.ds_read_b64(Vgpr(0), Vgpr(2), 0);
    a.ds_read_b128(Vgpr(0), Vgpr(4), 0);
    for xor in [1u16, 2, 4, 8, 16] {
        a.ds_swizzle_b32(Vgpr(0), Vgpr(1), swizzle_xor_offset(xor));
    }
    a.ds_bpermute_b32(Vgpr(0), Vgpr(1), Vgpr(2));
    a.s_endpgm();
    a.finish()
}

fn build_all_variants_gfx1030() -> Vec<u8> {
    let mut a = AsmGfx1030::new();
    let lbl = a.create_label();
    // SOP1
    a.s_mov_b32(Sgpr(0), Ssrc::s(1));
    a.s_mov_b32(Sgpr(2), Ssrc::int(0));
    a.s_mov_b32(Sgpr(3), Ssrc::int(42));
    a.s_mov_b32(Sgpr(4), Ssrc::int(64));
    a.s_mov_b32(Sgpr(5), Ssrc::int(-1));
    a.s_mov_b32(Sgpr(6), Ssrc::u32(0x1234_5678));
    a.s_mov_b32(Sgpr(7), Ssrc::vcc_lo());
    a.s_mov_b32(Sgpr(8), Ssrc::exec_lo());
    a.s_mov_b64(Sgpr(0), Ssrc::s(2));
    a.s_mov_b64(Sgpr(2), Ssrc::int(0));
    a.s_not_b32(Sgpr(0), Ssrc::s(1));
    a.s_not_b64(Sgpr(0), Ssrc::s(2));
    a.s_and_saveexec_b32(Sgpr(2), Ssrc::vcc_lo());
    a.s_mov_b32(Sgpr(EXEC_LO), Ssrc::s(2));
    // SOP2
    a.s_add_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_add_u32(Sgpr(0), Ssrc::s(1), Ssrc::u32(0x100));
    a.s_sub_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_add_i32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_sub_i32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_addc_u32(Sgpr(1), Ssrc::s(2), Ssrc::s(3));
    a.s_subb_u32(Sgpr(1), Ssrc::s(2), Ssrc::s(3));
    a.s_min_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_max_u32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_cselect_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_cselect_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_and_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(63));
    a.s_and_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_or_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_or_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_xor_b32(Sgpr(0), Ssrc::s(1), Ssrc::s(2));
    a.s_andn2_b32(Sgpr(EXEC_LO), Ssrc::s(2), Ssrc::exec_lo());
    a.s_andn2_b64(Sgpr(0), Ssrc::s(2), Ssrc::s(4));
    a.s_lshl_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(2));
    a.s_lshl_b64(Sgpr(0), Ssrc::s(2), Ssrc::int(2));
    a.s_lshr_b32(Sgpr(0), Ssrc::s(1), Ssrc::int(2));
    a.s_lshr_b64(Sgpr(0), Ssrc::s(2), Ssrc::int(2));
    a.s_mul_i32(Sgpr(0), Ssrc::s(1), Ssrc::int(16));
    // SOPC
    a.s_cmp_eq_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lg_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lt_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_ge_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_gt_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_le_u32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_lt_i32(Ssrc::s(0), Ssrc::s(1));
    a.s_cmp_ge_i32(Ssrc::s(0), Ssrc::s(1));
    // SOPK + s_waitcnt_vscnt
    a.s_movk_i32(Sgpr(0), 0x1234);
    a.s_addk_i32(Sgpr(0), -1);
    a.s_waitcnt_vscnt_null(0);
    a.s_waitcnt_vscnt_null(1);
    // SOPP
    a.s_nop(0);
    a.s_nop(3);
    a.s_barrier();
    a.s_waitcnt_vmcnt(0);
    a.s_waitcnt_lgkmcnt(0);
    a.s_waitcnt_all();
    a.s_waitcnt(1, 7, 2);
    a.s_waitcnt(63, 7, 32);
    a.s_waitcnt(0, 0, 0);
    a.s_branch(lbl);
    a.s_cbranch_scc0(lbl);
    a.s_cbranch_scc1(lbl);
    a.s_cbranch_vccz(lbl);
    a.s_cbranch_vccnz(lbl);
    a.s_cbranch_execz(lbl);
    a.s_cbranch_execnz(lbl);
    a.bind_label(lbl);
    // SMEM
    a.s_load_dword(Sgpr(4), Sgpr(0), 0x0);
    a.s_load_dword(Sgpr(5), Sgpr(0), 0x10);
    a.s_load_dword_soff(Sgpr(4), Sgpr(0), Sgpr(2));
    a.s_load_dwordx2(Sgpr(6), Sgpr(0), 0x8);
    a.s_load_dwordx4(Sgpr(8), Sgpr(0), 0x20);
    a.s_load_dwordx8(Sgpr(8), Sgpr(0), 0x0);
    a.s_load_dwordx16(Sgpr(16), Sgpr(0), 0x0);
    // VOP1
    a.v_mov_b32(Vgpr(0), Vsrc::V(1));
    a.v_mov_b32(Vgpr(0), Vsrc::S(2));
    a.v_mov_b32(Vgpr(0), Vsrc::int(0));
    a.v_mov_b32(Vgpr(0), Vsrc::f32(1.0));
    a.v_mov_b32(Vgpr(0), Vsrc::u32(0x1234_5678));
    a.v_readfirstlane_b32(Sgpr(0), Vgpr(1));
    a.v_cvt_f32_i32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_u32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_u32_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_i32_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f16_f32(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_f16(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_ubyte0(Vgpr(0), Vsrc::V(1));
    a.v_cvt_f32_ubyte1(Vgpr(2), Vsrc::V(3));
    a.v_cvt_f32_ubyte2(Vgpr(4), Vsrc::V(5));
    a.v_cvt_f32_ubyte3(Vgpr(6), Vsrc::V(7));
    a.v_cvt_f32_ubyte0(Vgpr(0), Vsrc::S(1));
    a.v_cvt_f32_ubyte3(Vgpr(0), Vsrc::u32(0x1234_5678));
    a.v_fract_f32(Vgpr(0), Vsrc::V(1));
    a.v_trunc_f32(Vgpr(0), Vsrc::V(1));
    a.v_rndne_f32(Vgpr(0), Vsrc::V(1));
    a.v_floor_f32(Vgpr(0), Vsrc::V(1));
    a.v_exp_f32(Vgpr(0), Vsrc::V(1));
    a.v_log_f32(Vgpr(0), Vsrc::V(1));
    a.v_rcp_f32(Vgpr(0), Vsrc::V(1));
    a.v_rsq_f32(Vgpr(0), Vsrc::V(1));
    a.v_sqrt_f32(Vgpr(0), Vsrc::V(1));
    a.v_not_b32(Vgpr(0), Vsrc::V(1));
    // VOP2
    a.v_cndmask_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_f32(Vgpr(0), Vsrc::u32(0x3C80_0000), Vgpr(1));
    a.v_sub_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_subrev_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_mul_f32(Vgpr(0), Vsrc::f32(0.5), Vgpr(2));
    a.v_mul_i32_i24(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_mul_u32_u24(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_i32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_i32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_min_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_max_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_lshrrev_b32(Vgpr(0), Vsrc::int(4), Vgpr(1));
    a.v_ashrrev_i32(Vgpr(0), Vsrc::int(16), Vgpr(1));
    a.v_lshlrev_b32(Vgpr(0), Vsrc::int(16), Vgpr(1));
    a.v_and_b32(Vgpr(0), Vsrc::u32(0xFFFF), Vgpr(1));
    a.v_or_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_xor_b32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_nc_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_sub_nc_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_subrev_nc_u32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    a.v_add_co_ci_u32(Vgpr(1), Vsrc::int(0), Vgpr(2));
    a.v_fmac_f32(Vgpr(0), Vsrc::V(1), Vgpr(2));
    // VOPC + VOP3 cmp
    for cmp in [CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt, CmpOp::Ne, CmpOp::Ge] {
        a.v_cmp_u32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_i32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_f32(cmp, Vsrc::V(0), Vgpr(1));
        a.v_cmp_u32_e64(cmp, VCC_LO_1030, Vsrc::V(0), Vsrc::S(2));
        a.v_cmp_i32_e64(cmp, 4, Vsrc::V(0), Vsrc::S(2));
        a.v_cmp_f32_e64(cmp, VCC_LO_1030, Vsrc::V(0), Vsrc::S(2));
    }
    a.v_cmpx_lt_u32_e64(Vsrc::V(0), Vsrc::S(2));
    // VOP3 & VOP3P DL-Ops (including RDNA 2 literal support!)
    a.v_cndmask_b32_e64(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Sgpr(4));
    a.v_add_co_u32(Vgpr(2), VCC_LO_1030, Vsrc::V(2), Vsrc::V(4));
    a.v_add_co_ci_u32_e64(Vgpr(3), Sgpr(4), Vsrc::int(0), Vsrc::V(3), Sgpr(4));
    a.v_mad_u32_u24(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_bfe_u32(Vgpr(0), Vsrc::V(1), Vsrc::int(4), Vsrc::int(4));
    a.v_bfe_i32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::int(4));
    a.v_bfi_b32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_fma_f32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_fma_f32(Vgpr(0), Vsrc::V(1), Vsrc::u32(0x3DCC_CCCD), Vsrc::V(2));
    a.v_perm_b32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_lshl_add_u32(Vgpr(0), Vsrc::V(1), Vsrc::int(2), Vsrc::V(2));
    a.v_add3_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_mul_lo_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_mul_hi_u32(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_readlane_b32(Sgpr(0), Vgpr(1), Ssrc::int(31));
    a.v_writelane_b32(Vgpr(0), Ssrc::s(1), Ssrc::int(0));
    a.v_mbcnt_lo_u32_b32(Vgpr(0), Vsrc::int(-1), Vsrc::int(0));
    a.v_mbcnt_hi_u32_b32(Vgpr(0), Vsrc::int(-1), Vsrc::V(0));
    a.v_pack_b32_f16(Vgpr(0), Vsrc::V(1), Vsrc::V(2));
    a.v_dot4_i32_i8(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot4_i32_i8(Vgpr(0), Vsrc::u32(0x0101_0101), Vsrc::V(1), Vsrc::V(0));
    a.v_dot4_u32_u8(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot2_f32_f16(Vgpr(0), Vsrc::V(1), Vsrc::V(2), Vsrc::V(3));
    a.v_dot2_f32_f16(Vgpr(0), Vsrc::V(1), Vsrc::S(2), Vsrc::V(0));
    // GLOBAL
    a.global_load_ubyte(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_sbyte(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_ushort(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_sshort(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_dword(Vgpr(0), Vgpr(2), GFX1030_NULL, 16);
    a.global_load_dword(Vgpr(0), Vgpr(2), GFX1030_NULL, -4);
    a.global_load_dword(Vgpr(0), Vgpr(1), 2, 64);
    a.global_load_dword_glc(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_dwordx2(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_load_dwordx4(Vgpr(0), Vgpr(2), GFX1030_NULL, 0);
    a.global_store_byte(Vgpr(2), Vgpr(0), GFX1030_NULL, 1);
    a.global_store_short(Vgpr(2), Vgpr(0), GFX1030_NULL, 4);
    a.global_store_dword(Vgpr(2), Vgpr(0), GFX1030_NULL, 16);
    a.global_store_dword_glc(Vgpr(2), Vgpr(0), GFX1030_NULL, 0);
    a.global_store_dwordx2(Vgpr(2), Vgpr(0), GFX1030_NULL, 0);
    a.global_store_dwordx4(Vgpr(2), Vgpr(0), GFX1030_NULL, 0);
    a.global_atomic_add_u32_glc(Vgpr(0), Vgpr(2), Vgpr(1), GFX1030_NULL, 0);
    // DS
    a.ds_write_b32(Vgpr(0), Vgpr(1), 16);
    a.ds_write_b64(Vgpr(0), Vgpr(2), 0);
    a.ds_write_b128(Vgpr(0), Vgpr(4), 0);
    a.ds_read_b32(Vgpr(0), Vgpr(1), 16);
    a.ds_read_b64(Vgpr(0), Vgpr(2), 0);
    a.ds_read_b128(Vgpr(0), Vgpr(4), 0);
    for xor in [1u16, 2, 4, 8, 16] {
        a.ds_swizzle_b32(Vgpr(0), Vgpr(1), swizzle_xor_offset(xor));
    }
    a.ds_bpermute_b32(Vgpr(0), Vgpr(1), Vgpr(2));
    a.s_endpgm();
    a.finish()
}

fn llvm_objdump_check(target: AmdTarget, name: &str, code: &[u8]) {
    if !Path::new("/usr/bin/llvm-objdump").exists() {
        return;
    }
    let k = GeneratedKernelAmd::simple_1d(name, target, code.to_vec(), 64, 64, 0, 16, target.caps().wavefront_size);
    let hsaco = emit_hsaco_v3(target, &[&k]).expect("emit_hsaco_v3");
    let tmp = std::env::temp_dir().join(format!("dyalith_{}_{}_{}.hsaco", target.arch_tag(), name, std::process::id()));
    std::fs::write(&tmp, &hsaco).expect("write temp hsaco");
    let out = Command::new("/usr/bin/llvm-objdump")
        .args(["-d", &format!("--mcpu={}", target.arch_tag()), tmp.to_str().unwrap()])
        .output()
        .expect("run llvm-objdump");
    let _ = std::fs::remove_file(&tmp);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{name} llvm-objdump failed:\n{stderr}\n{stdout}");
    assert!(!stdout.contains("<unknown>"), "{name} has <unknown> opcode:\n{stdout}");
    assert!(!stdout.contains("invalid"), "{name} has invalid opcode:\n{stdout}");
    assert!(!stdout.contains("error:"), "{name} has error:\n{stdout}");
    assert!(stdout.contains("s_endpgm"), "{name} missing s_endpgm:\n{stdout}");
    let decoded_lines = stdout
        .lines()
        .filter(|l| l.contains("// 00000000"))
        .count();
    assert!(decoded_lines > 0, "{name} decoded 0 instructions:\n{stdout}");
    let last_off = stdout
        .lines()
        .filter_map(|l| l.split("// ").nth(1))
        .filter_map(|r| r.split(':').next())
        .filter_map(|h| usize::from_str_radix(h.trim(), 16).ok())
        .last()
        .expect("at least one decoded instruction offset");
    assert!(
        last_off >= 0x1000 + code.len().saturating_sub(12) && last_off < 0x1000 + code.len(),
        "{name} last decoded offset 0x{last_off:x} does not match code end 0x{:x}",
        0x1000 + code.len()
    );
}

#[test]
fn all_48_kernels_pass_static_audit_and_hsaco_roundtrip() {
    let k906 = all_gfx906_kernels();
    let k1030 = all_gfx1030_kernels();
    assert_eq!(k906.len(), 24);
    assert_eq!(k1030.len(), 24);

    for k in &k906 {
        let rep = audit_kernel_amd(k);
        assert!(rep.ok(), "gfx906 audit failed for {}: {:?}", k.name, rep.violations);
        assert_eq!(rep.vscnt_count, 0, "gfx906 must not emit s_waitcnt_vscnt");
        assert_eq!(rep.private_bytes, 0, "gfx906 PRIV!=0 for {}", k.name);
        assert_eq!(rep.vector_spill_count, 0, "gfx906 VSP!=0 for {}", k.name);
        assert_eq!(rep.scalar_spill_count, 0, "gfx906 SSP!=0 for {}", k.name);
        assert!(rep.high_occupancy, "gfx906 {} exceeds VGPR<=64", k.name);
        if k.name.contains("ubyte_unpack") {
            assert!(rep.ubyte_cvt_count >= 4, "gfx906 {} missing v_cvt_f32_ubyte0..3", k.name);
        }
    }
    for k in &k1030 {
        let rep = audit_kernel_amd(k);
        assert!(rep.ok(), "gfx1030 audit failed for {}: {:?}", k.name, rep.violations);
        assert!(rep.vscnt_count >= 1, "gfx1030 kernel {} should emit s_waitcnt_vscnt", k.name);
        assert_eq!(rep.private_bytes, 0, "gfx1030 PRIV!=0 for {}", k.name);
        assert_eq!(rep.vector_spill_count, 0, "gfx1030 VSP!=0 for {}", k.name);
        assert_eq!(rep.scalar_spill_count, 0, "gfx1030 SSP!=0 for {}", k.name);
        assert!(rep.high_occupancy, "gfx1030 {} exceeds VGPR<=64", k.name);
        if k.name.contains("ubyte_unpack") {
            assert!(rep.ubyte_cvt_count >= 4, "gfx1030 {} missing v_cvt_f32_ubyte0..3", k.name);
        }
    }

    // Round-trip AMDHSA V3 ELF64 packaging & parsing.
    let r906: Vec<_> = k906.iter().collect();
    let h906 = emit_hsaco_v3(AmdTarget::Gfx906, &r906).expect("hsaco gfx906");
    let p906 = parse_hsaco(&h906).expect("parse hsaco gfx906");
    assert_eq!(p906.target, AmdTarget::Gfx906);
    assert_eq!(p906.e_flags, 0x2F);
    assert_eq!(p906.abi_version, 1);
    assert_eq!(p906.kernels.len(), k906.len());
    for pk in &p906.kernels {
        assert!(!pk.wavefront_size32, "gfx906 must be Wave64");
    }

    let r1030: Vec<_> = k1030.iter().collect();
    let h1030 = emit_hsaco_v3(AmdTarget::Gfx1030, &r1030).expect("hsaco gfx1030");
    let p1030 = parse_hsaco(&h1030).expect("parse hsaco gfx1030");
    assert_eq!(p1030.target, AmdTarget::Gfx1030);
    assert_eq!(p1030.e_flags, 0x36);
    assert_eq!(p1030.abi_version, 1);
    assert_eq!(p1030.kernels.len(), k1030.len());
    for pk in &p1030.kernels {
        assert!(pk.wavefront_size32, "gfx1030 must set WAVEFRONT_SIZE32=1");
    }
}

#[test]
fn llvm_oracle_verifies_every_variant_and_all_44_kernels() {
    let v906 = build_all_variants_gfx906();
    llvm_objdump_check(AmdTarget::Gfx906, "all_variants_gfx906", &v906);
    let v1030 = build_all_variants_gfx1030();
    llvm_objdump_check(AmdTarget::Gfx1030, "all_variants_gfx1030", &v1030);

    for k in all_gfx906_kernels() {
        llvm_objdump_check(AmdTarget::Gfx906, &k.name, &k.code);
    }
    for k in all_gfx1030_kernels() {
        llvm_objdump_check(AmdTarget::Gfx1030, &k.name, &k.code);
    }
}

#[test]
fn static_auditor_catches_illegal_instructions_and_waitcnt_hazards() {
    // 1. Leaked v_mfma_* on gfx906 and gfx1030
    let mut mfma_code = Vec::new();
    mfma_code.extend_from_slice(&0xD3C2_0000u32.to_le_bytes());
    mfma_code.extend_from_slice(&0x0402_0300u32.to_le_bytes());
    mfma_code.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let k_mfma_906 = GeneratedKernelAmd::simple_1d("bad_mfma", AmdTarget::Gfx906, mfma_code.clone(), 8, 8, 0, 0, 64);
    assert!(audit_kernel_amd(&k_mfma_906).violations.iter().any(|v| v.contains("v_mfma")));
    let k_mfma_1030 = GeneratedKernelAmd::simple_1d("bad_mfma", AmdTarget::Gfx1030, mfma_code, 8, 8, 0, 0, 32);
    assert!(audit_kernel_amd(&k_mfma_1030).violations.iter().any(|v| v.contains("v_mfma")));

    // 2. Leaked v_wmma_* on gfx906 and gfx1030
    let mut wmma_code = Vec::new();
    wmma_code.extend_from_slice(&0xCC40_4000u32.to_le_bytes());
    wmma_code.extend_from_slice(&0x1C02_2108u32.to_le_bytes());
    wmma_code.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let k_wmma_906 = GeneratedKernelAmd::simple_1d("bad_wmma", AmdTarget::Gfx906, wmma_code.clone(), 8, 8, 0, 0, 64);
    assert!(audit_kernel_amd(&k_wmma_906).violations.iter().any(|v| v.contains("v_wmma")));
    let k_wmma_1030 = GeneratedKernelAmd::simple_1d("bad_wmma", AmdTarget::Gfx1030, wmma_code, 8, 8, 0, 0, 32);
    assert!(audit_kernel_amd(&k_wmma_1030).violations.iter().any(|v| v.contains("v_wmma")));

    // 3. s_waitcnt_vscnt illegal on gfx906
    let mut vscnt_code = Vec::new();
    vscnt_code.extend_from_slice(&0xBBFD_0000u32.to_le_bytes());
    vscnt_code.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let k_vscnt = GeneratedKernelAmd::simple_1d("bad_vscnt", AmdTarget::Gfx906, vscnt_code, 8, 8, 0, 0, 64);
    assert!(audit_kernel_amd(&k_vscnt).violations.iter().any(|v| v.contains("s_waitcnt_vscnt")));

    // 4. Missing s_endpgm
    let no_end = GeneratedKernelAmd::simple_1d("no_end", AmdTarget::Gfx906, 0xBF80_0000u32.to_le_bytes().to_vec(), 8, 8, 0, 0, 64);
    assert!(audit_kernel_amd(&no_end).violations.iter().any(|v| v.contains("s_endpgm")));

    // 5. Missing s_waitcnt lgkmcnt(0) after s_load_dwordx2
    let mut a = AsmGfx906::new();
    a.s_load_dwordx2(Sgpr(4), Sgpr(0), 0);
    a.s_add_u32(Sgpr(6), Ssrc::s(4), Ssrc::int(1)); // hazard! reads s4 without waitcnt
    a.s_endpgm();
    let k_lgkm_haz = GeneratedKernelAmd::simple_1d("lgkm_haz", AmdTarget::Gfx906, a.finish(), 8, 8, 0, 8, 64);
    assert!(audit_kernel_amd(&k_lgkm_haz).violations.iter().any(|v| v.contains("lgkmcnt")));

    // 6. Missing s_waitcnt vmcnt(0) after global_load_dword
    let mut a = AsmGfx1030::new();
    a.global_load_dword(Vgpr(4), Vgpr(0), GFX1030_NULL, 0);
    a.v_add_f32(Vgpr(5), Vsrc::V(4), Vgpr(1)); // hazard! reads v4 without waitcnt
    a.s_endpgm();
    let k_vm_haz = GeneratedKernelAmd::simple_1d("vm_haz", AmdTarget::Gfx1030, a.finish(), 8, 8, 0, 8, 32);
    assert!(audit_kernel_amd(&k_vm_haz).violations.iter().any(|v| v.contains("vmcnt")));

    // 7. Missing s_waitcnt lgkmcnt(0) after ds_read_b32
    let mut a = AsmGfx906::new();
    a.ds_read_b32(Vgpr(3), Vgpr(0), 0);
    a.v_add_f32(Vgpr(4), Vsrc::V(3), Vgpr(1)); // hazard!
    a.s_endpgm();
    let k_ds_haz = GeneratedKernelAmd::simple_1d("ds_haz", AmdTarget::Gfx906, a.finish(), 8, 8, 256, 0, 64);
    assert!(audit_kernel_amd(&k_ds_haz).violations.iter().any(|v| v.contains("ds_read")));

    // 8. Resource cap violations
    let over_sgpr_906 = GeneratedKernelAmd::simple_1d("over_s", AmdTarget::Gfx906, 0xBF81_0000u32.to_le_bytes().to_vec(), 8, 103, 0, 0, 64);
    assert!(audit_kernel_amd(&over_sgpr_906).violations.iter().any(|v| v.contains("sgpr_count")));
    let over_sgpr_1030 = GeneratedKernelAmd::simple_1d("over_s", AmdTarget::Gfx1030, 0xBF81_0000u32.to_le_bytes().to_vec(), 8, 107, 0, 0, 32);
    assert!(audit_kernel_amd(&over_sgpr_1030).violations.iter().any(|v| v.contains("sgpr_count")));
    let over_lds = GeneratedKernelAmd::simple_1d("over_lds", AmdTarget::Gfx1030, 0xBF81_0000u32.to_le_bytes().to_vec(), 8, 8, 65_537, 0, 32);
    assert!(audit_kernel_amd(&over_lds).violations.iter().any(|v| v.contains("lds_bytes")));
    let bad_wg = GeneratedKernelAmd::simple_1d("bad_wg", AmdTarget::Gfx906, 0xBF81_0000u32.to_le_bytes().to_vec(), 8, 8, 0, 0, 32);
    assert!(audit_kernel_amd(&bad_wg).violations.iter().any(|v| v.contains("workgroup size")));

    // 9. VOP3 literal rejected on gfx906 (src0 = 0x0FF = 32-bit literal, bit 8 = 0)
    let mut bad_lit = Vec::new();
    bad_lit.extend_from_slice(&0xD1CB_0000u32.to_le_bytes()); // v_fma_f32
    bad_lit.extend_from_slice(&0x0402_02FFu32.to_le_bytes()); // src0 = 0x0FF literal
    bad_lit.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let k_lit = GeneratedKernelAmd::simple_1d("bad_lit", AmdTarget::Gfx906, bad_lit, 8, 8, 0, 0, 64);
    assert!(audit_kernel_amd(&k_lit).violations.iter().any(|v| v.contains("literal")));
}

#[test]
fn static_auditor_enforces_zero_spill_priv_vsp_ssp_and_occupancy() {
    // 1. PRIV!=0 caught via GeneratedKernelAmd.private_bytes
    let mut k_priv = GeneratedKernelAmd::simple_1d(
        "bad_priv",
        AmdTarget::Gfx1030,
        0xBF81_0000u32.to_le_bytes().to_vec(),
        8,
        8,
        0,
        0,
        32,
    );
    k_priv.private_bytes = 24;
    let rp = audit_kernel_amd(&k_priv);
    assert!(!rp.ok());
    assert!(rp.violations.iter().any(|v| v.contains("PRIV!=0")));

    // 2. scratch_load_dword (seg=1) caught on gfx906 & gfx1030
    for (target, w0, saddr, wave) in [
        (AmdTarget::Gfx906, 0xDC50_4000u32, 0x007F_0001u32, 64),
        (AmdTarget::Gfx1030, 0xDC30_4000u32, 0x007D_0001u32, 32),
    ] {
        let mut c = Vec::new();
        c.extend_from_slice(&w0.to_le_bytes());
        c.extend_from_slice(&saddr.to_le_bytes());
        c.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
        let k = GeneratedKernelAmd::simple_1d("bad_scratch", target, c, 8, 8, 0, 0, wave);
        let r = audit_kernel_amd(&k);
        assert!(!r.ok());
        assert_eq!(r.vector_spill_count, 1);
        assert!(r.violations.iter().any(|v| v.contains("VSP!=0")));
    }

    // 3. MUBUF buffer_load_dword ... offen caught on gfx906 & gfx1030
    let mut mubuf = Vec::new();
    mubuf.extend_from_slice(&0xE030_1000u32.to_le_bytes());
    mubuf.extend_from_slice(&0x8000_0001u32.to_le_bytes());
    mubuf.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let km = GeneratedKernelAmd::simple_1d("bad_mubuf", AmdTarget::Gfx1030, mubuf, 8, 8, 0, 0, 32);
    let rm = audit_kernel_amd(&km);
    assert!(!rm.ok());
    assert_eq!(rm.vector_spill_count, 1);
    assert!(rm.violations.iter().any(|v| v.contains("VSP!=0")));

    // 4. Scalar scratch spill (s_scratch_load_dword) caught on gfx906
    let mut sscr = Vec::new();
    sscr.extend_from_slice(&0xC016_0000u32.to_le_bytes());
    sscr.extend_from_slice(&0x0000_0000u32.to_le_bytes());
    sscr.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    let ks = GeneratedKernelAmd::simple_1d("bad_sscr", AmdTarget::Gfx906, sscr, 8, 8, 0, 0, 64);
    let rs = audit_kernel_amd(&ks);
    assert!(!rs.ok());
    assert_eq!(rs.scalar_spill_count, 1);
    assert!(rs.violations.iter().any(|v| v.contains("SSP!=0")));

    // 5. Occupancy tier check: VGPR<=64 HIGH, >64 LOW
    let k_hi = GeneratedKernelAmd::simple_1d("hi", AmdTarget::Gfx906, 0xBF81_0000u32.to_le_bytes().to_vec(), 64, 8, 0, 0, 64);
    let rhi = audit_kernel_amd(&k_hi);
    assert!(rhi.ok() && rhi.high_occupancy && rhi.occupancy_tier == "HIGH");

    let k_lo = GeneratedKernelAmd::simple_1d("lo", AmdTarget::Gfx906, 0xBF81_0000u32.to_le_bytes().to_vec(), 72, 8, 0, 0, 64);
    let rlo = audit_kernel_amd(&k_lo);
    assert!(rlo.ok() && !rlo.high_occupancy && rlo.occupancy_tier == "LOW");
}
