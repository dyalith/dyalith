//! Pure-Rust AMD CDNA 2 (`gfx90a`) and CDNA 3 (`gfx942`) LLM inference kernel suite.
//!
//! Emits **22 audited kernels on `gfx90a`** and **24 audited kernels on `gfx942`**
//! (**46 kernels total**), covering:
//! - Smoke & P2P: `smoke_noop_store`, `allreduce_sum_f32` (XGMI/PCIe P2P)
//! - Norms, RoPE, activations, reductions: `rmsnorm_f32`, `rmsnorm_f16`, `rope_neox_f32`,
//!   `swiglu_f32`, `silu_mul_f32`, `residual_add_f32`, `softmax_f32`, `argmax_f32`
//! - Embeddings, KV cache, attention: `embed_lookup_f16`, `kv_append_f16`,
//!   `kv_append_fp8` (`gfx942` native E4M3FNUZ), `flash_attn_decode_gqa`
//! - Quantized & half-precision GEMVs: `gemv_f16_f32`, `gemv_bf16_f32`, `gemv_q8_0_f32`,
//!   `gemv_i8_dot4` (`v_dot4_i32_i8`), `gemv_q4_k_f32`, `gemv_mxfp4_f32`
//! - CDNA Matrix Core GEMMs (`VOP3P-MAI`, AGPR accumulators, LDS staging, arch-exact `s_nop`
//!   hazard waits): `mfma_gemm_f16_16x16x16`, `mfma_gemm_bf16_16x16x16`, `mfma_gemm_i8`
//!   (`16x16x16i8` on `gfx90a`, `16x16x32_i8` on `gfx942`), `mfma_gemm_fp8` (`gfx942` native
//!   E4M3FNUZ `16x16x32_fp8_fp8`).
//!
//! ## Conventions (AMDHSA Wave64 Kernarg ABI)
//! - `s[0:1]`: 64-bit kernarg segment base pointer (`USER_SGPR_COUNT = 2`).
//! - `s2`: `workgroup_id_x` (`ENABLE_SGPR_WORKGROUP_ID_X = 1`).
//! - `v0`: `workitem_id_x` (`0..block_x - 1`, Wave64).
//!
//! ## Scientific Lineage & Primary Sources
//! - **RMSNorm**: B. Zhang & R. Sennrich (2019), *Root Mean Square Layer Normalization*.
//! - **RoPE**: J. Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
//! - **SwiGLU / SiLU**: N. Shazeer (2020), *GLU Variants Improve Transformer*; S. Elfwing et al. (2018).
//! - **Online Softmax / FlashDecoding**: M. Milakov & N. Gimelshein (2018); T. Dao et al. (2022–2023).
//! - **Quantized formats**: Georgi Gerganov / `ggml` (`Q8_0`, `Q4_K`); OCP Microscaling Formats v1.0
//!   (`MXFP4` E2M1 + E8M0 shared exponent).
//! - **Offset-binary byte-to-FP32 unpack (`v_cvt_f32_ubyte0..3`)**: IEEE 754-1985/2008 binary32
//!   exact integer range + offset-binary signed encoding (`x ^ 0x80` -> `u8 - 128`, Burks–Goldstine–von Neumann 1946).
//! - **Matrix Core instruction encodings**: AMD CDNA 2 (`gfx90a`) & CDNA 3 (`gfx942`) open ISA guides.
//!
//! ## Open-Source Engineering Inspirations
//! - `@Darkfibr3` (BLACKADDER v2.8.0): engineering adaptation using `v_cvt_f32_ubyte0..3` for
//!   packed S8/S4 KV cache & weight decode at `VGPR <= 64`.
//!
//! Verification status: static audit + LLVM/UAPI cross-check (MI350X gfx950 partial smoke run).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

use crate::backend::CdnaTarget;
use crate::isa_cdna::{
    swizzle_xor_swap, CdnaAsm, DppCtrl, GeneratedKernelCdna, MfmaReg, Src, VCmp,
    GLOBAL_SADDR_OFF,
};

const LOG2E_F32: f32 = core::f32::consts::LOG2_E;

/// Helper: `v_dst[0:1] = (s_base_lo:s_base_hi) + zext(v_byte_off)`.
///
/// NOTE: On CDNA (`gfx90a`/`gfx942`/`gfx950`), `v_addc_co_u32_e32 v_hi, vcc, s_base_hi, v_zero, vcc`
/// violates the 1-SGPR GFX9 constant-bus restriction (reading both `s_base_hi` and implicit `vcc`),
/// rejected by `llvm-mc -mcpu=gfx950`. Move `s_base_hi` into `v_hi` first (`v_mov_b32` does not
/// modify `vcc`), then add inline constant `0` + `v_hi` + carry-in `vcc`.
fn emit_ptr_add_u32(
    a: &mut CdnaAsm,
    v_lo: u8,
    v_hi: u8,
    s_base_lo: u8,
    s_base_hi: u8,
    v_byte_off: u8,
    _v_zero: u8,
) {
    assert!(
        v_hi != v_lo && v_hi != v_byte_off,
        "emit_ptr_add_u32: v_hi (v{v_hi}) must not alias v_lo (v{v_lo}) or v_byte_off (v{v_byte_off})"
    );
    a.v_add_co_u32(v_lo, Src::S(s_base_lo), v_byte_off);
    a.v_mov_b32(v_hi, Src::S(s_base_hi));
    // hasVDecCoExecHazard (gfx942/gfx950): VALU write to VCC -> VALU read of VCC needs 2 wait states.
    a.s_nop(0);
    a.v_addc_co_u32(v_hi, Src::Int(0), v_hi);
}

/// Helper: `v_dst[0:1] = (s_base_lo:s_base_hi) + zext(s_byte_off)` using `v_zero`.
fn emit_ptr_add_s32(
    a: &mut CdnaAsm,
    v_lo: u8,
    v_hi: u8,
    s_base_lo: u8,
    s_base_hi: u8,
    s_tmp_lo: u8,
    s_tmp_hi: u8,
    s_byte_off: u8,
) {
    a.s_add_u32(s_tmp_lo, Src::S(s_base_lo), Src::S(s_byte_off));
    a.s_addc_u32(s_tmp_hi, Src::S(s_base_hi), Src::Int(0));
    a.v_mov_b32(v_lo, Src::S(s_tmp_lo));
    a.v_mov_b32(v_hi, Src::S(s_tmp_hi));
}

/// Helper: Wave64 FP32 sum reduction across all 64 lanes using CDNA DPP (`row_shr` + `bound_ctrl:1`)
/// followed by 4-way row-leader scalar sum (`v_readlane_b32` lanes 15, 31, 47, 63).
/// Leaves the identical full Wave64 sum in `v_val` on every lane.
/// Uses `s_t0..s_t3` as scratch SGPRs. Zero LDS, zero barriers.
/// Inserts GFX9/CDNA hardware wait states:
/// - `s_nop 4` (5 ws) before the first DPP (`EXEC -> DPP` / `VALU -> DPP`).
/// - `s_nop 1` (2 ws) after each DPP (`VALU -> DPP` and `DPP -> v_readlane_b32`).
fn emit_wave64_sum_f32(a: &mut CdnaAsm, v_val: u8, s_t0: u8, s_t1: u8, s_t2: u8, s_t3: u8) {
    a.s_nop_wait_states(5);
    for &sh in &[1u8, 2, 4, 8] {
        a.v_add_f32_dpp(v_val, v_val, v_val, DppCtrl::row_shr(sh).with_bound_ctrl(true));
        a.s_nop_wait_states(2);
    }
    a.v_readlane_b32(s_t0, v_val, Src::Int(15));
    a.v_readlane_b32(s_t1, v_val, Src::Int(31));
    a.v_readlane_b32(s_t2, v_val, Src::Int(47));
    a.v_readlane_b32(s_t3, v_val, Src::Int(63));
    a.v_mov_b32(v_val, Src::S(s_t0));
    a.v_add_f32(v_val, Src::S(s_t1), v_val);
    a.v_add_f32(v_val, Src::S(s_t2), v_val);
    a.v_add_f32(v_val, Src::S(s_t3), v_val);
}

/// Helper: Wave64 FP32 max reduction across all 64 lanes using `ds_swizzle_b32` XOR swaps
/// (exact for negative values and `-inf`) + `v_readlane_b32` lanes 31 & 63.
fn emit_wave64_max_f32(a: &mut CdnaAsm, v_val: u8, v_tmp: u8, s_t0: u8, s_t1: u8) {
    for &mask in &[1u8, 2, 4, 8, 16] {
        a.ds_swizzle_b32(v_tmp, v_val, swizzle_xor_swap(mask));
        a.s_waitcnt_lgkmcnt(0);
        a.v_max_f32(v_val, Src::V(v_tmp), v_val);
    }
    a.s_nop(0); // hasVDecCoExecHazard: VALU write to VGPR -> v_readlane_b32 needs 1 wait state.
    a.v_readlane_b32(s_t0, v_val, Src::Int(31));
    a.v_readlane_b32(s_t1, v_val, Src::Int(63));
    a.s_nop(1); // hasVDecCoExecHazard: VALU write to SGPR -> VALU read of SGPR needs 2 wait states.
    a.v_mov_b32(v_tmp, Src::S(s_t0));
    a.v_max_f32(v_val, Src::S(s_t1), v_tmp);
}

fn finish_kernel(
    name: String,
    target: CdnaTarget,
    a: CdnaAsm,
    vgprs: u32,
    agprs: u32,
    sgprs: u32,
    lds_bytes: u32,
    kernarg_bytes: u32,
    block_x: u32,
) -> GeneratedKernelCdna {
    GeneratedKernelCdna {
        name,
        target,
        code: a.finish(),
        vgprs,
        agprs,
        sgprs,
        lds_bytes,
        kernarg_bytes,
        block_x,
        workgroup_id_y: false,
        workgroup_id_z: false,
        workitem_id_dims: 0,
        user_sgprs: 2,
    }
}

/// 1. `smoke_noop_store`: `out[gid] = gid + magic`.
/// Kernargs (16 B): `[p_out: u64, n: u32, magic: u32]`.
pub fn emit_smoke_noop_store(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // s[4:5]=p_out, s6=n, s7=magic
    a.s_lshl_b32(8, Src::S(2), Src::Int(6)); // wg_x * 64
    a.s_waitcnt_lgkmcnt(0);
    a.v_add_u32(1, Src::S(8), 0); // gid
    a.v_cmp_e64(VCmp::LtU32, 10, Src::V(1), Src::S(6));
    a.s_and_saveexec_b64(12, Src::S(10));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.v_add_u32(2, Src::S(7), 1); // gid + magic
    a.v_lshlrev_b32(3, Src::Int(2), 1); // byte offset
    a.v_mov_b32(6, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 3, 6);
    a.global_store_dword(4, 2, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("smoke_noop_store_{}", target.arch_tag()),
        target,
        a,
        8,
        0,
        16,
        0,
        16,
        64,
    )
}

/// 2. `rmsnorm_f32`: one row per Wave64 workgroup, `out = x * rsqrt(mean(x^2) + eps) * w`.
/// Kernargs (32 B): `[p_x: u64, p_w: u64, p_out: u64, dim: u32, eps: f32]`.
pub fn emit_rmsnorm_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_x[4:5], p_w[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_out[8:9], dim=s10, eps=s11
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(12, Src::S(2), Src::S(10)); // row_elem = wg_x * dim
    a.s_lshl_b32(13, Src::S(12), Src::Int(2)); // row_bytes
    emit_ptr_add_s32(&mut a, 12, 13, 4, 5, 14, 15, 13);
    emit_ptr_add_s32(&mut a, 14, 15, 8, 9, 16, 17, 13);
    a.v_mov_b32(1, Src::Int(0)); // sum_sq
    a.v_mov_b32(2, Src::V(0)); // idx = tid
    a.v_mov_b32(11, Src::Int(0)); // zero
    let l_sum = a.new_label();
    let l_sum_end = a.new_label();
    a.bind_label(l_sum);
    a.v_cmp_e64(VCmp::LtU32, 18, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(20, Src::S(18));
    a.s_cbranch_execz(l_sum_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_dword(6, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_fma_f32(1, Src::V(6), Src::V(6), Src::V(1));
    a.s_mov_b64(126, Src::S(20));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_sum);
    a.bind_label(l_sum_end);
    a.s_mov_b64(126, Src::S(20));
    emit_wave64_sum_f32(&mut a, 1, 18, 19, 20, 21);
    a.v_cvt_f32_u32(7, Src::S(10));
    a.v_rcp_f32(7, Src::V(7));
    a.s_nop(0); // hasTransForwardingHazard (gfx942/gfx950): TRANS -> non-TRANS VALU needs 1 wait state.
    a.v_fma_f32(1, Src::V(1), Src::V(7), Src::S(11));
    a.v_rsq_f32(1, Src::V(1)); // inv_rms
    // Pass 2: normalize & scale
    a.v_mov_b32(2, Src::V(0));
    let l_out = a.new_label();
    let l_out_end = a.new_label();
    a.bind_label(l_out);
    a.v_cmp_e64(VCmp::LtU32, 18, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(20, Src::S(18));
    a.s_cbranch_execz(l_out_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_dword(6, 4, GLOBAL_SADDR_OFF, 0);
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 3, 11);
    a.global_load_dword(10, 8, GLOBAL_SADDR_OFF, 0);
    a.v_add_co_u32(4, Src::V(14), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(15), 11);
    a.s_waitcnt_vmcnt(0);
    a.v_mul_f32(6, Src::V(6), 1);
    a.v_mul_f32(6, Src::V(6), 10);
    a.global_store_dword(4, 6, GLOBAL_SADDR_OFF, 0);
    a.s_mov_b64(126, Src::S(20));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_out);
    a.bind_label(l_out_end);
    a.s_endpgm();
    finish_kernel(
        format!("rmsnorm_f32_{}", target.arch_tag()),
        target,
        a,
        20,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 3. `rmsnorm_f16`: FP16 input/weight/output RMSNorm with FP32 accumulation.
/// Kernargs (32 B): `[p_x: u64, p_w: u64, p_out: u64, dim: u32, eps: f32]`.
pub fn emit_rmsnorm_f16(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16);
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(12, Src::S(2), Src::S(10));
    a.s_lshl_b32(13, Src::S(12), Src::Int(1)); // FP16 byte stride
    emit_ptr_add_s32(&mut a, 12, 13, 4, 5, 14, 15, 13);
    emit_ptr_add_s32(&mut a, 14, 15, 8, 9, 16, 17, 13);
    a.v_mov_b32(1, Src::Int(0));
    a.v_mov_b32(2, Src::V(0));
    a.v_mov_b32(11, Src::Int(0));
    let l_sum = a.new_label();
    let l_sum_end = a.new_label();
    a.bind_label(l_sum);
    a.v_cmp_e64(VCmp::LtU32, 18, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(20, Src::S(18));
    a.s_cbranch_execz(l_sum_end);
    a.v_lshlrev_b32(3, Src::Int(1), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_ushort(6, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(6, Src::V(6));
    a.v_fma_f32(1, Src::V(6), Src::V(6), Src::V(1));
    a.s_mov_b64(126, Src::S(20));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_sum);
    a.bind_label(l_sum_end);
    a.s_mov_b64(126, Src::S(20));
    emit_wave64_sum_f32(&mut a, 1, 18, 19, 20, 21);
    a.v_cvt_f32_u32(7, Src::S(10));
    a.v_rcp_f32(7, Src::V(7));
    a.s_nop(0);
    a.v_fma_f32(1, Src::V(1), Src::V(7), Src::S(11));
    a.v_rsq_f32(1, Src::V(1));
    a.v_mov_b32(2, Src::V(0));
    let l_out = a.new_label();
    let l_out_end = a.new_label();
    a.bind_label(l_out);
    a.v_cmp_e64(VCmp::LtU32, 18, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(20, Src::S(18));
    a.s_cbranch_execz(l_out_end);
    a.v_lshlrev_b32(3, Src::Int(1), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_ushort(6, 4, GLOBAL_SADDR_OFF, 0);
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 3, 11);
    a.global_load_ushort(10, 8, GLOBAL_SADDR_OFF, 0);
    a.v_add_co_u32(4, Src::V(14), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(15), 11);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(6, Src::V(6));
    a.v_cvt_f32_f16(10, Src::V(10));
    a.v_mul_f32(6, Src::V(6), 1);
    a.v_mul_f32(6, Src::V(6), 10);
    a.v_cvt_f16_f32(6, Src::V(6));
    a.global_store_short(4, 6, GLOBAL_SADDR_OFF, 0);
    a.s_mov_b64(126, Src::S(20));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_out);
    a.bind_label(l_out_end);
    a.s_endpgm();
    finish_kernel(
        format!("rmsnorm_f16_{}", target.arch_tag()),
        target,
        a,
        20,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 4. `rope_neox_f32`: NeoX split-half rotary position embedding using `v_sin_f32`/`v_cos_f32`.
/// Kernargs (24 B): `[p_x: u64, half_dim: u32, pos: u32, neg_log2_theta_div_hd: f32, inv_2pi: f32]`.
pub fn emit_rope_neox_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx2(4, 0, 0);
    a.s_load_dwordx4(6, 0, 8); // s6=half_dim, s7=pos, s8=neg_log2_theta_div_hd, s9=inv_2pi
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(10, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(10), 0); // pair index
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(1), Src::S(6));
    a.s_and_saveexec_b64(14, Src::S(12));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    // freq = exp2(pair * neg_log2_theta_div_hd), angle = pos * freq * inv_2pi
    a.v_cvt_f32_u32(2, Src::V(1));
    a.v_mul_f32(2, Src::S(8), 2);
    a.v_exp_f32(2, Src::V(2));
    a.v_cvt_f32_u32(3, Src::S(7));
    a.v_mul_f32(2, Src::V(2), 3);
    a.v_mul_f32(2, Src::S(9), 2);
    a.v_cos_f32(3, Src::V(2));
    a.v_sin_f32(2, Src::V(2));
    a.v_mov_b32(11, Src::Int(0));
    a.v_lshlrev_b32(4, Src::Int(2), 1); // byte off of lo element
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 4, 11);
    a.v_add_u32(8, Src::S(6), 1);
    a.v_lshlrev_b32(8, Src::Int(2), 8); // byte off of hi element
    emit_ptr_add_u32(&mut a, 8, 9, 4, 5, 8, 11);
    a.global_load_dword(10, 6, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(12, 8, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    // y0 = x0*cos - x1*sin; y1 = x0*sin + x1*cos
    a.v_mul_f32(13, Src::V(10), 3);
    a.v_fma_f32_mod(13, Src::V(12), Src::V(2), Src::V(13), 0b001, 0);
    a.v_mul_f32(14, Src::V(10), 2);
    a.v_fma_f32(14, Src::V(12), Src::V(3), Src::V(14));
    a.global_store_dword(6, 13, GLOBAL_SADDR_OFF, 0);
    a.global_store_dword(8, 14, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("rope_neox_f32_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        16,
        0,
        24,
        64,
    )
}

fn emit_gated_silu_mul(target: CdnaTarget, name: &str) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_gate[4:5], p_up[6:7]
    a.s_load_dwordx2(8, 0, 16); // p_out[8:9]
    a.s_load_dword(10, 0, 24); // n
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(11, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(11), 0);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(1), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.v_lshlrev_b32(2, Src::Int(2), 1);
    a.v_mov_b32(11, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 11);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 2, 11);
    emit_ptr_add_u32(&mut a, 8, 9, 8, 9, 2, 11);
    a.global_load_dword(3, 4, GLOBAL_SADDR_OFF, 0); // g
    a.global_load_dword(10, 6, GLOBAL_SADDR_OFF, 0); // u
    a.s_waitcnt_vmcnt(0);
    // silu(g) = g / (1 + exp2(-g * log2e))
    a.v_mul_f32(12, Src::f32(-LOG2E_F32), 3);
    a.v_exp_f32(12, Src::V(12));
    a.s_nop(0);
    a.v_add_f32(12, Src::F1, 12);
    a.v_rcp_f32(12, Src::V(12));
    a.s_nop(0);
    a.v_mul_f32(3, Src::V(3), 12);
    a.v_mul_f32(3, Src::V(3), 10);
    a.global_store_dword(8, 3, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(format!("{name}_{}", target.arch_tag()), target, a, 16, 0, 16, 0, 32, 64)
}

/// 5. `swiglu_f32`: `out[i] = silu(gate[i]) * up[i]`.
pub fn emit_swiglu_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    emit_gated_silu_mul(target, "swiglu_f32")
}

/// 6. `silu_mul_f32`: `out[i] = (x[i] / (1 + exp(-x[i]))) * y[i]`.
pub fn emit_silu_mul_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    emit_gated_silu_mul(target, "silu_mul_f32")
}

/// 7. `residual_add_f32`: vectorized `dwordx4` residual add (`out[i] = x[i] + r[i]`).
/// Kernargs (32 B): `[p_x: u64, p_r: u64, p_out: u64, n_vec4: u32]`.
pub fn emit_residual_add_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16); // p_out[8:9], n_vec4=s10
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(11, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(11), 0);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(1), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.v_lshlrev_b32(2, Src::Int(4), 1); // 16-byte stride
    a.v_mov_b32(15, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 15);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 2, 15);
    emit_ptr_add_u32(&mut a, 8, 9, 8, 9, 2, 15);
    a.global_load_dwordx4(16, 4, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx4(20, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_add_f32(16, Src::V(16), 20);
    a.v_add_f32(17, Src::V(17), 21);
    a.v_add_f32(18, Src::V(18), 22);
    a.v_add_f32(19, Src::V(19), 23);
    a.global_store_dwordx4(8, 16, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("residual_add_f32_{}", target.arch_tag()),
        target,
        a,
        24,
        0,
        16,
        0,
        32,
        64,
    )
}

/// 8. `softmax_f32`: Wave64 numerically-stable softmax (`ds_swizzle` max + DPP sum).
/// Kernargs (24 B): `[p_x: u64, p_out: u64, len: u32]`.
pub fn emit_softmax_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_x[4:5], p_out[6:7]
    a.s_load_dword(8, 0, 16); // len
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(9, Src::S(2), Src::S(8));
    a.s_lshl_b32(9, Src::S(9), Src::Int(2));
    emit_ptr_add_s32(&mut a, 12, 13, 4, 5, 10, 11, 9);
    emit_ptr_add_s32(&mut a, 14, 15, 6, 7, 10, 11, 9);
    a.v_mov_b32(1, Src::f32(f32::NEG_INFINITY)); // max
    a.v_mov_b32(2, Src::V(0));
    a.v_mov_b32(11, Src::Int(0));
    let l_max = a.new_label();
    let l_max_end = a.new_label();
    a.bind_label(l_max);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(8));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_max_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_dword(6, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_max_f32(1, Src::V(6), 1);
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_max);
    a.bind_label(l_max_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_max_f32(&mut a, 1, 7, 12, 13);
    // Pass 2: sum exp2((x - max) * log2e)
    a.v_mov_b32(8, Src::Int(0)); // sum
    a.v_mov_b32(2, Src::V(0));
    let l_sum = a.new_label();
    let l_sum_end = a.new_label();
    a.bind_label(l_sum);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(8));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_sum_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_dword(6, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_sub_f32(6, Src::V(6), 1);
    a.v_mul_f32(6, Src::f32(LOG2E_F32), 6);
    a.v_exp_f32(6, Src::V(6));
    a.s_nop(0);
    a.v_add_f32(8, Src::V(6), 8);
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_sum);
    a.bind_label(l_sum_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_sum_f32(&mut a, 8, 12, 13, 14, 15);
    a.v_rcp_f32(8, Src::V(8)); // inv_sum
    // Pass 3: write normalized output
    a.v_mov_b32(2, Src::V(0));
    let l_out = a.new_label();
    let l_out_end = a.new_label();
    a.bind_label(l_out);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(8));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_out_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    a.v_add_co_u32(4, Src::V(12), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(13), 11);
    a.global_load_dword(6, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_sub_f32(6, Src::V(6), 1);
    a.v_mul_f32(6, Src::f32(LOG2E_F32), 6);
    a.v_exp_f32(6, Src::V(6));
    a.s_nop(0);
    a.v_mul_f32(6, Src::V(6), 8);
    a.v_add_co_u32(4, Src::V(14), 3);
    a.s_nop(1);
    a.v_addc_co_u32(5, Src::V(15), 11);
    a.global_store_dword(4, 6, GLOBAL_SADDR_OFF, 0);
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_out);
    a.bind_label(l_out_end);
    a.s_endpgm();
    finish_kernel(
        format!("softmax_f32_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        16,
        0,
        24,
        64,
    )
}

/// 9. `argmax_f32`: Wave64 `(val, idx)` reduction via `ds_swizzle_b32` + `v_cndmask_b32`.
/// Kernargs (24 B): `[p_x: u64, p_out_idx: u64, len: u32]`.
pub fn emit_argmax_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_x[4:5], p_out_idx[6:7]
    a.s_load_dword(8, 0, 16); // len
    a.s_waitcnt_lgkmcnt(0);
    a.v_mov_b32(1, Src::f32(f32::NEG_INFINITY)); // best_v
    a.v_mov_b32(2, Src::Int(0)); // best_i
    a.v_mov_b32(3, Src::V(0)); // idx
    a.v_mov_b32(11, Src::Int(0));
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.v_cmp_e64(VCmp::LtU32, 10, Src::V(3), Src::S(8));
    a.s_and_saveexec_b64(12, Src::S(10));
    a.s_cbranch_execz(l_done);
    a.v_lshlrev_b32(4, Src::Int(2), 3);
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 4, 11);
    a.global_load_dword(5, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cmp_e64(VCmp::GtF32, 14, Src::V(5), Src::V(1));
    a.s_nop(1);
    a.v_cndmask_b32_e64(1, Src::V(1), Src::V(5), 14);
    a.v_cndmask_b32_e64(2, Src::V(2), Src::V(3), 14);
    a.s_mov_b64(126, Src::S(12));
    a.v_add_u32(3, Src::Int(64), 3);
    a.s_branch(l_loop);
    a.bind_label(l_done);
    a.s_mov_b64(126, Src::S(12));
    for &mask in &[1u8, 2, 4, 8, 16] {
        a.ds_swizzle_b32(8, 1, swizzle_xor_swap(mask));
        a.ds_swizzle_b32(9, 2, swizzle_xor_swap(mask));
        a.s_waitcnt_lgkmcnt(0);
        a.v_cmp_e64(VCmp::GtF32, 14, Src::V(8), Src::V(1));
        a.s_nop(1);
        a.v_cndmask_b32_e64(1, Src::V(1), Src::V(8), 14);
        a.v_cndmask_b32_e64(2, Src::V(2), Src::V(9), 14);
    }
    // Combine lane 31 and lane 63
    a.v_readlane_b32(10, 1, Src::Int(31));
    a.v_readlane_b32(11, 2, Src::Int(31));
    a.v_readlane_b32(12, 1, Src::Int(63));
    a.v_readlane_b32(13, 2, Src::Int(63));
    a.v_cmp_e64(VCmp::EqU32, 14, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(16, Src::S(14));
    a.v_mov_b32(8, Src::S(10));
    a.v_mov_b32(9, Src::S(12));
    a.v_cmp_e64(VCmp::GtF32, 14, Src::V(9), Src::V(8));
    a.v_mov_b32(1, Src::S(11));
    a.v_mov_b32(2, Src::S(13));
    a.v_cndmask_b32_e64(2, Src::V(1), Src::V(2), 14);
    a.v_mov_b32(6, Src::S(6));
    a.v_mov_b32(7, Src::S(7));
    a.global_store_dword(6, 2, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("argmax_f32_{}", target.arch_tag()),
        target,
        a,
        12,
        0,
        20,
        0,
        24,
        64,
    )
}

/// 10. `embed_lookup_f16`: `out[d] = f16_to_f32(table[token_id * dim + d])`.
/// Kernargs (24 B): `[p_table: u64, p_out: u64, token_id: u32, dim: u32]`.
pub fn emit_embed_lookup_f16(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx2(8, 0, 16); // s8=token_id, s9=dim
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(10, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(10), 0);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(1), Src::S(9));
    a.s_and_saveexec_b64(14, Src::S(12));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.s_mul_i32(10, Src::S(8), Src::S(9));
    a.s_lshl_b32(10, Src::S(10), Src::Int(1));
    a.s_add_u32(4, Src::S(4), Src::S(10));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_lshlrev_b32(2, Src::Int(1), 1); // src byte off
    a.v_lshlrev_b32(3, Src::Int(2), 1); // dst byte off
    a.v_mov_b32(11, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 11);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 3, 11);
    a.global_load_ushort(8, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(8, Src::V(8));
    a.global_store_dword(6, 8, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("embed_lookup_f16_{}", target.arch_tag()),
        target,
        a,
        12,
        0,
        16,
        0,
        24,
        64,
    )
}

/// 11. `kv_append_f16`: append FP32 K and V vectors into FP16 KV cache at `pos * kv_dim + d`.
/// Kernargs (40 B): `[p_k_in: u64, p_v_in: u64, p_k_cache: u64, p_v_cache: u64, pos: u32, kv_dim: u32]`.
pub fn emit_kv_append_f16(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_k_in[4:5], p_v_in[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_k_cache[8:9], p_v_cache[10:11]
    a.s_load_dwordx2(12, 0, 32); // s12=pos, s13=kv_dim
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(14, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(14), 0);
    a.v_cmp_e64(VCmp::LtU32, 16, Src::V(1), Src::S(13));
    a.s_and_saveexec_b64(18, Src::S(16));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.s_mul_i32(14, Src::S(12), Src::S(13));
    a.s_lshl_b32(14, Src::S(14), Src::Int(1));
    a.s_add_u32(8, Src::S(8), Src::S(14));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));
    a.s_add_u32(10, Src::S(10), Src::S(14));
    a.s_addc_u32(11, Src::S(11), Src::Int(0));
    a.v_lshlrev_b32(2, Src::Int(2), 1);
    a.v_lshlrev_b32(3, Src::Int(1), 1);
    a.v_mov_b32(15, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 15);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 2, 15);
    emit_ptr_add_u32(&mut a, 8, 9, 8, 9, 3, 15);
    emit_ptr_add_u32(&mut a, 10, 11, 10, 11, 3, 15);
    a.global_load_dword(12, 4, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(13, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f16_f32(12, Src::V(12));
    a.v_cvt_f16_f32(13, Src::V(13));
    a.global_store_short(8, 12, GLOBAL_SADDR_OFF, 0);
    a.global_store_short(10, 13, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("kv_append_f16_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        24,
        0,
        40,
        64,
    )
}

/// 12. `kv_append_fp8` (CDNA 3 `gfx942` / CDNA 4 `gfx950`): native `v_cvt_pk_fp8_f32` KV cache append.
/// Each thread packs 2 FP32 K values and 2 FP32 V values into 16-bit FP8 pairs.
/// Kernargs (40 B): `[p_k_in: u64, p_v_in: u64, p_k_cache: u64, p_v_cache: u64, pos: u32, kv_dim_pairs: u32]`.
pub fn emit_kv_append_fp8(target: CdnaTarget) -> GeneratedKernelCdna {
    assert!(target.has_fp8_ops(), "kv_append_fp8 requires gfx942 or gfx950");
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16);
    a.s_load_dwordx2(12, 0, 32); // s12=pos, s13=kv_dim_pairs
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(14, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(14), 0);
    a.v_cmp_e64(VCmp::LtU32, 16, Src::V(1), Src::S(13));
    a.s_and_saveexec_b64(18, Src::S(16));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.s_mul_i32(14, Src::S(12), Src::S(13));
    a.s_lshl_b32(14, Src::S(14), Src::Int(1)); // 2 FP8 bytes per pair
    a.s_add_u32(8, Src::S(8), Src::S(14));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));
    a.s_add_u32(10, Src::S(10), Src::S(14));
    a.s_addc_u32(11, Src::S(11), Src::Int(0));
    a.v_lshlrev_b32(2, Src::Int(3), 1); // 2 * f32 = 8 bytes
    a.v_lshlrev_b32(3, Src::Int(1), 1); // 2 * fp8 = 2 bytes
    a.v_mov_b32(15, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 15);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 2, 15);
    emit_ptr_add_u32(&mut a, 8, 9, 8, 9, 3, 15);
    emit_ptr_add_u32(&mut a, 10, 11, 10, 11, 3, 15);
    a.global_load_dwordx2(12, 4, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx2(16, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_pk_fp8_f32(14, Src::V(12), Src::V(13), false);
    a.v_cvt_pk_fp8_f32(18, Src::V(16), Src::V(17), false);
    a.global_store_short(8, 14, GLOBAL_SADDR_OFF, 0);
    a.global_store_short(10, 18, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(format!("kv_append_fp8_{}", target.arch_tag()), target, a, 20, 0, 24, 0, 40, 64)
}

/// Convenience wrapper for `kv_append_fp8_gfx942`.
pub fn emit_kv_append_fp8_gfx942() -> GeneratedKernelCdna {
    emit_kv_append_fp8(CdnaTarget::Gfx942)
}

/// 13. `flash_attn_decode_gqa`: online-softmax GQA decode over `seq_len` cached tokens.
/// Wave64 handles one Q head (`wg_x = q_head`, `kv_head = q_head / gqa_group`).
/// Kernargs (48 B): `[p_q: u64, p_k: u64, p_v: u64, p_out: u64, seq_len: u32, head_dim: u32, scale_log2e: f32, gqa_shift: u32]`.
pub fn emit_flash_attn_decode_gqa(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_q[4:5], p_k[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_v[8:9], p_out[10:11]
    a.s_load_dwordx4(12, 0, 32); // s12=seq_len, s13=head_dim, s14=scale_log2e, s15=gqa_shift
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshr_b32(16, Src::S(2), Src::S(15)); // kv_head
    a.s_mul_i32(17, Src::S(16), Src::S(13));
    a.s_lshl_b32(17, Src::S(17), Src::Int(2)); // kv_head byte offset
    a.s_mul_i32(18, Src::S(2), Src::S(13));
    a.s_lshl_b32(18, Src::S(18), Src::Int(2)); // q_head byte offset
    a.s_add_u32(4, Src::S(4), Src::S(18));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.s_add_u32(10, Src::S(10), Src::S(18));
    a.s_addc_u32(11, Src::S(11), Src::Int(0));
    a.s_add_u32(6, Src::S(6), Src::S(17));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(8, Src::S(8), Src::S(17));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));
    a.s_lshl_b32(19, Src::S(13), Src::Int(2)); // head_dim * 4 byte step per token
    a.v_mov_b32(15, Src::Int(0));
    a.v_lshlrev_b32(1, Src::Int(2), 0); // lane * 4
    emit_ptr_add_u32(&mut a, 2, 3, 4, 5, 1, 15);
    a.global_load_dword(4, 2, GLOBAL_SADDR_OFF, 0); // q[lane]
    a.s_waitcnt_vmcnt(0);
    a.v_mov_b32(5, Src::f32(f32::NEG_INFINITY)); // m_running
    a.v_mov_b32(6, Src::Int(0)); // l_running
    a.v_mov_b32(7, Src::Int(0)); // o_acc[lane]
    a.s_mov_b32(20, Src::Int(0)); // t = 0
    let l_tok = a.new_label();
    let l_tok_end = a.new_label();
    a.bind_label(l_tok);
    a.s_cmp_ge_u32(Src::S(20), Src::S(12));
    a.s_cbranch_scc1(l_tok_end);
    // score = dot(q, K[t]) * scale_log2e
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 1, 15);
    emit_ptr_add_u32(&mut a, 10, 11, 8, 9, 1, 15);
    a.global_load_dword(12, 8, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(13, 10, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_mul_f32(14, Src::V(4), 12);
    emit_wave64_sum_f32(&mut a, 14, 22, 23, 24, 25);
    a.v_mul_f32(14, Src::S(14), 14);
    // Online softmax update: m_new = max(m, score); alpha = exp2(m - m_new); p = exp2(score - m_new)
    a.v_max_f32(16, Src::V(14), 5);
    a.v_sub_f32(17, Src::V(5), 16);
    a.v_exp_f32(17, Src::V(17)); // alpha
    a.v_sub_f32(18, Src::V(14), 16);
    a.v_exp_f32(18, Src::V(18)); // p
    a.v_mul_f32(6, Src::V(6), 17);
    a.v_add_f32(6, Src::V(18), 6);
    a.v_mul_f32(7, Src::V(7), 17);
    a.v_fma_f32(7, Src::V(18), Src::V(13), Src::V(7));
    a.v_mov_b32(5, Src::V(16));
    a.s_add_u32(6, Src::S(6), Src::S(19));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(8, Src::S(8), Src::S(19));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));
    a.s_add_u32(20, Src::S(20), Src::Int(1));
    a.s_branch(l_tok);
    a.bind_label(l_tok_end);
    a.v_rcp_f32(6, Src::V(6));
    a.s_nop(0);
    a.v_mul_f32(7, Src::V(7), 6);
    emit_ptr_add_u32(&mut a, 2, 3, 10, 11, 1, 15);
    a.global_store_dword(2, 7, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("flash_attn_decode_gqa_{}", target.arch_tag()),
        target,
        a,
        24,
        0,
        28,
        0,
        48,
        64,
    )
}

/// 14. `gemv_f16_f32`: one output row per Wave64 (`y[row] = sum_k f16(W[row,k]) * x[k]`).
/// Kernargs (32 B): `[p_w: u64, p_x: u64, p_y: u64, k_dim: u32]`.
pub fn emit_gemv_f16_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_w[4:5], p_x[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_y[8:9], s10=k_dim
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(11, Src::S(2), Src::S(10));
    a.s_lshl_b32(11, Src::S(11), Src::Int(1)); // FP16 row byte off
    a.s_add_u32(4, Src::S(4), Src::S(11));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0)); // acc
    a.v_mov_b32(2, Src::V(0)); // k = lane
    a.v_mov_b32(11, Src::Int(0));
    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_k_end);
    a.v_lshlrev_b32(3, Src::Int(1), 2);
    a.v_lshlrev_b32(4, Src::Int(2), 2);
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 3, 11);
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 4, 11);
    a.global_load_ushort(10, 6, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(12, 8, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(10, Src::V(10));
    a.v_fma_f32(1, Src::V(10), Src::V(12), Src::V(1));
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_k);
    a.bind_label(l_k_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_sum_f32(&mut a, 1, 12, 13, 14, 15);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(11, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 12, 13, 11);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_f16_f32_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 15. `gemv_bf16_f32`: BF16 (`u16 << 16` -> FP32) GEMV with Wave64 DPP reduction.
/// Kernargs (32 B): `[p_w: u64, p_x: u64, p_y: u64, k_dim: u32]`.
pub fn emit_gemv_bf16_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16);
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(11, Src::S(2), Src::S(10));
    a.s_lshl_b32(11, Src::S(11), Src::Int(1));
    a.s_add_u32(4, Src::S(4), Src::S(11));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0));
    a.v_mov_b32(2, Src::V(0));
    a.v_mov_b32(11, Src::Int(0));
    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_k_end);
    a.v_lshlrev_b32(3, Src::Int(1), 2);
    a.v_lshlrev_b32(4, Src::Int(2), 2);
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 3, 11);
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 4, 11);
    a.global_load_ushort(10, 6, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(12, 8, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_lshlrev_b32(10, Src::Int(16), 10); // BF16 -> exact FP32 bits
    a.v_fma_f32(1, Src::V(10), Src::V(12), Src::V(1));
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_k);
    a.bind_label(l_k_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_sum_f32(&mut a, 1, 12, 13, 14, 15);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(11, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 12, 13, 11);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_bf16_f32_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 16. `gemv_q8_0_f32`: GGML Q8_0 block (2B FP16 scale `d` + 32B `i8[32]`, 34 bytes/block).
/// Kernargs (32 B): `[p_w: u64, p_x: u64, p_y: u64, n_blocks: u32]`.
pub fn emit_gemv_q8_0_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16); // s10=n_blocks
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(11, Src::S(2), Src::S(10));
    a.s_mul_i32(11, Src::S(11), Src::Int(34)); // 34 bytes per Q8_0 block
    a.s_add_u32(4, Src::S(4), Src::S(11));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0)); // acc
    a.v_mov_b32(11, Src::Int(0));
    a.v_lshrrev_b32(2, Src::Int(5), 0); // half_id = tid / 32 (0 or 1)
    a.v_and_b32(3, Src::Int(31), 0); // q_idx = tid % 32
    let l_blk = a.new_label();
    let l_blk_end = a.new_label();
    a.bind_label(l_blk);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_blk_end);
    a.v_mul_lo_u32(4, Src::V(2), Src::Int(34));
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 4, 11);
    a.global_load_ushort(8, 6, GLOBAL_SADDR_OFF, 0); // FP16 d
    a.v_add_u32(9, Src::Int(2), 3); // 2 + q_idx
    a.v_add_u32(9, Src::V(4), 9);
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 9, 11);
    a.global_load_sbyte(9, 6, GLOBAL_SADDR_OFF, 0); // signed i8
    a.v_lshlrev_b32(10, Src::Int(5), 2);
    a.v_add_u32(10, Src::V(10), 3);
    a.v_lshlrev_b32(10, Src::Int(2), 10);
    emit_ptr_add_u32(&mut a, 12, 13, 6, 7, 10, 11);
    a.global_load_dword(14, 12, GLOBAL_SADDR_OFF, 0); // x
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(8, Src::V(8));
    a.v_cvt_f32_i32(9, Src::V(9));
    a.v_mul_f32(9, Src::V(8), 9);
    a.v_fma_f32(1, Src::V(9), Src::V(14), Src::V(1));
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(2), 2); // advance 2 blocks per wave64 step
    a.s_branch(l_blk);
    a.bind_label(l_blk_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_sum_f32(&mut a, 1, 12, 13, 14, 15);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(11, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 12, 13, 11);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_q8_0_f32_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 17. `gemv_i8_dot4`: native packed INT8 `v_dot4_i32_i8` GEMV with FP32 scale output.
/// Kernargs (32 B): `[p_w_i8: u64, p_x_i8: u64, p_y_f32: u64, n_i32_words: u32, scale: f32]`.
pub fn emit_gemv_i8_dot4(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16); // p_y[8:9], s10=n_i32, s11=scale
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(12, Src::S(2), Src::S(10));
    a.s_lshl_b32(12, Src::S(12), Src::Int(2));
    a.s_add_u32(4, Src::S(4), Src::S(12));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0)); // i32 acc
    a.v_mov_b32(2, Src::V(0));
    a.v_mov_b32(11, Src::Int(0));
    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_k_end);
    a.v_lshlrev_b32(3, Src::Int(2), 2);
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 3, 11);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 3, 11);
    a.global_load_dword(8, 4, GLOBAL_SADDR_OFF, 0);
    a.global_load_dword(9, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_dot4_i32_i8(1, Src::V(8), Src::V(9), Src::V(1));
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(64), 2);
    a.s_branch(l_k);
    a.bind_label(l_k_end);
    a.s_mov_b64(126, Src::S(14));
    a.v_cvt_f32_i32(1, Src::V(1));
    a.v_mul_f32(1, Src::S(11), 1);
    emit_wave64_sum_f32(&mut a, 1, 12, 13, 14, 15);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(12, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 14, 15, 12);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_i8_dot4_{}", target.arch_tag()),
        target,
        a,
        16,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 18. `gemv_q4_k_f32`: GGML Q4_K super-block (144 bytes / 256 elems: `d`, `dmin`, 12B scales, 128B nibbles).
/// Kernargs (32 B): `[p_w: u64, p_x: u64, p_y: u64, n_superblocks: u32]`.
pub fn emit_gemv_q4_k_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16); // s10=n_superblocks
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(11, Src::S(2), Src::S(10));
    a.s_mul_i32(11, Src::S(11), Src::Lit(144)); // 144 bytes / Q4_K superblock
    a.s_add_u32(4, Src::S(4), Src::S(11));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0)); // acc
    a.v_mov_b32(11, Src::Int(0));
    a.s_mov_b32(12, Src::Int(0)); // sb = 0
    let l_sb = a.new_label();
    let l_sb_end = a.new_label();
    a.bind_label(l_sb);
    a.s_cmp_ge_u32(Src::S(12), Src::S(10));
    a.s_cbranch_scc1(l_sb_end);
    a.s_mul_i32(13, Src::S(12), Src::Lit(144));
    emit_ptr_add_s32(&mut a, 2, 3, 4, 5, 14, 15, 13);
    a.global_load_ushort(4, 2, GLOBAL_SADDR_OFF, 0); // d (f16)
    a.global_load_ushort(5, 2, GLOBAL_SADDR_OFF, 2); // dmin (f16)
    // Load packed 6-bit scale byte for sub-block (lane / 8)
    a.v_lshrrev_b32(6, Src::Int(3), 0); // group 0..7
    a.v_add_u32(7, Src::Int(4), 6);
    a.v_add_co_u32(8, Src::V(2), 7);
    a.s_nop(1);
    a.v_addc_co_u32(9, Src::V(3), 11);
    a.global_load_ubyte(10, 8, GLOBAL_SADDR_OFF, 0); // raw scale byte (groups 0..7)
    a.global_load_ubyte(20, 8, GLOBAL_SADDR_OFF, 4); // raw min byte (offset +4 -> 8+group)
    // Each lane processes 4 elements per 64-lane pass (nibble byte at offset 16 + lane)
    a.v_add_u32(12, Src::Int(16), 0);
    a.v_add_co_u32(8, Src::V(2), 12);
    a.s_nop(1);
    a.v_addc_co_u32(9, Src::V(3), 11);
    a.global_load_ubyte(13, 8, GLOBAL_SADDR_OFF, 0); // qs byte (lo + hi nibble)
    a.s_mul_i32(16, Src::S(12), Src::Lit(1024)); // 256 * 4 bytes
    a.v_lshlrev_b32(14, Src::Int(2), 0);
    a.v_add_u32(14, Src::S(16), 14);
    emit_ptr_add_u32(&mut a, 16, 17, 6, 7, 14, 11);
    a.global_load_dword(18, 16, GLOBAL_SADDR_OFF, 0); // x[lo]
    a.global_load_dword(19, 16, GLOBAL_SADDR_OFF, 128); // x[hi] (+32 elems)
    a.s_waitcnt_vmcnt(0);
    a.v_cvt_f32_f16(4, Src::V(4)); // d
    a.v_cvt_f32_f16(5, Src::V(5)); // dmin
    a.v_and_b32(10, Src::Int(63), 10); // 6-bit scale
    a.v_cvt_f32_u32(10, Src::V(10));
    a.v_mul_f32(10, Src::V(4), 10); // d_sc
    a.v_and_b32(20, Src::Int(63), 20); // 6-bit min
    a.v_cvt_f32_u32(20, Src::V(20));
    a.v_mul_f32(20, Src::V(5), 20); // dmin_m
    a.v_and_b32(14, Src::Int(15), 13); // lo nibble
    a.v_cvt_f32_u32(14, Src::V(14));
    a.v_fma_f32_mod(14, Src::V(14), Src::V(10), Src::V(20), 0b100, 0); // q*d_sc - dmin_m
    a.v_fma_f32(1, Src::V(14), Src::V(18), Src::V(1));
    a.v_bfe_u32(15, Src::V(13), Src::Int(4), Src::Int(4)); // hi nibble
    a.v_cvt_f32_u32(15, Src::V(15));
    a.v_fma_f32_mod(15, Src::V(15), Src::V(10), Src::V(20), 0b100, 0);
    a.v_fma_f32(1, Src::V(15), Src::V(19), Src::V(1));
    a.s_add_u32(12, Src::S(12), Src::Int(1));
    a.s_branch(l_sb);
    a.bind_label(l_sb_end);
    emit_wave64_sum_f32(&mut a, 1, 14, 15, 16, 17);
    a.v_cmp_e64(VCmp::EqU32, 18, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(20, Src::S(18));
    a.s_lshl_b32(13, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 14, 15, 13);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_q4_k_f32_{}", target.arch_tag()),
        target,
        a,
        24,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 19. `gemv_mxfp4_f32`: OCP MXFP4 (1B E8M0 shared exponent + 16B packed E2M1 = 32 elems/block).
/// Decodes E2M1 nibble sign + 2-bit exponent + 1-bit mantissa into FP32 scaled by `2^(e8m0 - 127)`.
/// Kernargs (32 B): `[p_w: u64, p_x: u64, p_y: u64, n_blocks: u32]`.
pub fn emit_gemv_mxfp4_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0);
    a.s_load_dwordx4(8, 0, 16); // s10=n_blocks
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(11, Src::S(2), Src::S(10));
    a.s_mul_i32(11, Src::S(11), Src::Int(17)); // 1B E8M0 + 16B packed E2M1
    a.s_add_u32(4, Src::S(4), Src::S(11));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.v_mov_b32(1, Src::Int(0)); // acc
    a.v_mov_b32(11, Src::Int(0));
    a.v_lshrrev_b32(2, Src::Int(5), 0); // block idx within pair
    a.v_and_b32(3, Src::Int(31), 0); // elem 0..31
    let l_blk = a.new_label();
    let l_blk_end = a.new_label();
    a.bind_label(l_blk);
    a.v_cmp_e64(VCmp::LtU32, 12, Src::V(2), Src::S(10));
    a.s_and_saveexec_b64(14, Src::S(12));
    a.s_cbranch_execz(l_blk_end);
    a.v_mul_lo_u32(4, Src::V(2), Src::Int(17));
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 4, 11);
    a.global_load_ubyte(8, 6, GLOBAL_SADDR_OFF, 0); // E8M0 shared exponent
    a.v_lshrrev_b32(9, Src::Int(1), 3); // byte offset 0..15
    a.v_add_u32(9, Src::Int(1), 9); // skip E8M0 byte
    a.v_add_u32(9, Src::V(4), 9);
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 9, 11);
    a.global_load_ubyte(9, 6, GLOBAL_SADDR_OFF, 0); // packed pair byte
    a.v_lshlrev_b32(10, Src::Int(5), 2);
    a.v_add_u32(10, Src::V(10), 3);
    a.v_lshlrev_b32(10, Src::Int(2), 10);
    emit_ptr_add_u32(&mut a, 12, 13, 6, 7, 10, 11);
    a.global_load_dword(14, 12, GLOBAL_SADDR_OFF, 0); // x
    a.s_waitcnt_vmcnt(0);
    // Select lo/hi nibble based on elem & 1
    a.v_and_b32(15, Src::Int(1), 3);
    a.v_lshlrev_b32(15, Src::Int(2), 15);
    a.v_lshrrev_b32(9, Src::V(15), 9);
    a.v_and_b32(9, Src::Int(15), 9); // E2M1 nibble (bit3=sign, bit2:1=exp, bit0=mant)
    // E8M0 scale float = u32(e8m0) << 23 (exact power-of-two IEEE FP32)
    a.v_lshlrev_b32(8, Src::Int(23), 8);
    // Exact E2M1 -> FP32 magnitude:
    //   exp == 0 (subnormal): 0.5 * m   (yields 0.0 or 0.5)
    //   exp >  0 (normal)   : (1 + 0.5 * m) * 2^(exp - 1)  (yields 1, 1.5, 2, 3, 4, 6)
    a.v_bfe_u32(15, Src::V(9), Src::Int(1), Src::Int(2)); // exp 0..3
    a.v_and_b32(16, Src::Int(1), 9); // mant 0..1
    a.v_cvt_f32_u32(16, Src::V(16));
    a.v_mul_f32(16, Src::F05, 16); // subnormal = 0.5 * m
    a.v_cvt_f32_i32(17, Src::V(15));
    a.v_exp_f32(17, Src::V(17)); // 2^exp
    a.v_add_f32(18, Src::F1, 16); // 1 + 0.5 * m
    a.v_mul_f32(17, Src::V(18), 17);
    a.v_mul_f32(17, Src::F05, 17); // normal = (1 + 0.5*m) * 2^(exp-1)
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(15), Src::Int(0));
    a.s_nop(1);
    a.v_cndmask_b32_e64(16, Src::V(17), Src::V(16), 16);
    // Apply nibble sign bit (bit 3 -> bit 31)
    a.v_and_b32(9, Src::Int(8), 9);
    a.v_lshlrev_b32(9, Src::Int(28), 9);
    a.v_xor_b32(16, Src::V(9), 16);
    a.v_mul_f32(16, Src::V(8), 16); // apply E8M0 scale
    a.v_fma_f32(1, Src::V(16), Src::V(14), Src::V(1));
    a.s_mov_b64(126, Src::S(14));
    a.v_add_u32(2, Src::Int(2), 2);
    a.s_branch(l_blk);
    a.bind_label(l_blk_end);
    a.s_mov_b64(126, Src::S(14));
    emit_wave64_sum_f32(&mut a, 1, 12, 13, 14, 15);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(11, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 12, 13, 11);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_mxfp4_f32_{}", target.arch_tag()),
        target,
        a,
        20,
        0,
        24,
        0,
        32,
        64,
    )
}

#[derive(Clone, Copy)]
enum MfmaKind {
    F16,
    Bf16,
    I8,
    Fp8,
}

/// Shared Matrix Core 16x16 tiled GEMM emitter using LDS staging, AGPR `a[0:3]` accumulators,
/// arch-exact MFMA hazard `s_nop`s, `v_accvgpr_read_b32`, and `global_store_dwordx4`.
/// Kernargs (32 B): `[p_a: u64, p_b: u64, p_c: u64, k_tiles: u32]`.
fn emit_mfma_gemm(target: CdnaTarget, kind: MfmaKind, name: &str) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_a[4:5], p_b[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_c[8:9], s10=k_tiles
    a.s_waitcnt_lgkmcnt(0);

    // Zero AGPR accumulator a[0:3] and satisfy acc_write -> MFMA wait states.
    for acc in 0..4u8 {
        a.v_accvgpr_write_b32(acc, Src::Int(0));
    }
    a.s_nop_acc_write_to_mfma();

    a.v_lshlrev_b32(1, Src::Int(3), 0); // lane * 8 bytes (dwordx2)
    a.v_mov_b32(11, Src::Int(0));
    a.s_mov_b32(12, Src::Int(0)); // kt = 0

    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.s_cmp_ge_u32(Src::S(12), Src::S(10));
    a.s_cbranch_scc1(l_k_end);

    // Stage A and B tiles into LDS via dwordx2 loads & ds_write_b64.
    emit_ptr_add_u32(&mut a, 2, 3, 4, 5, 1, 11);
    emit_ptr_add_u32(&mut a, 4, 5, 6, 7, 1, 11);
    a.global_load_dwordx2(6, 2, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx2(8, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.ds_write_b64(1, 6, 0);
    a.ds_write_b64(1, 8, 512);
    a.s_waitcnt_lgkmcnt(0);
    a.s_barrier();
    a.ds_read_b64(6, 1, 0);
    a.ds_read_b64(8, 1, 512);
    a.s_waitcnt_lgkmcnt(0);

    match kind {
        MfmaKind::F16 => {
            a.v_mfma_f32_16x16x16f16(
                MfmaReg::A(0),
                MfmaReg::V(6),
                MfmaReg::V(8),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
        MfmaKind::Bf16 => {
            a.v_mfma_f32_16x16x16bf16_1k(
                MfmaReg::A(0),
                MfmaReg::V(6),
                MfmaReg::V(8),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
        MfmaKind::I8 => match target {
            CdnaTarget::Gfx90a => {
                a.v_mfma_i32_16x16x16i8(
                    MfmaReg::A(0),
                    MfmaReg::V(6),
                    MfmaReg::V(8),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
            }
            CdnaTarget::Gfx942 | CdnaTarget::Gfx950 => {
                a.v_mfma_i32_16x16x32_i8(
                    MfmaReg::A(0),
                    MfmaReg::V(6),
                    MfmaReg::V(8),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
            }
        },
        MfmaKind::Fp8 => {
            a.v_mfma_f32_16x16x32_fp8_fp8(
                MfmaReg::A(0),
                MfmaReg::V(6),
                MfmaReg::V(8),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
    }
    a.s_nop_mfma_to_mfma_acc();

    // Advance tile pointers by 512 bytes (64 * 8 B)
    a.s_add_u32(4, Src::S(4), Src::Lit(512));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.s_add_u32(6, Src::S(6), Src::Lit(512));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(12, Src::S(12), Src::Int(1));
    a.s_branch(l_k);
    a.bind_label(l_k_end);

    // Arch-exact wait states before reading AGPR accumulators into VGPRs!
    a.s_nop_mfma_to_acc_read();
    for i in 0..4u8 {
        a.v_accvgpr_read_b32(12 + i, i);
    }
    a.v_lshlrev_b32(10, Src::Int(4), 0); // lane * 16 bytes (dwordx4)
    emit_ptr_add_u32(&mut a, 2, 3, 8, 9, 10, 11);
    a.global_store_dwordx4(2, 12, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();

    finish_kernel(
        format!("{name}_{}", target.arch_tag()),
        target,
        a,
        16,
        4,
        16,
        1024,
        32,
        64,
    )
}

/// 20. `mfma_gemm_f16_16x16x16`: CDNA2 + CDNA3 FP16 MFMA GEMM.
pub fn emit_mfma_gemm_f16_16x16x16(target: CdnaTarget) -> GeneratedKernelCdna {
    emit_mfma_gemm(target, MfmaKind::F16, "mfma_gemm_f16_16x16x16")
}

/// 21. `mfma_gemm_bf16_16x16x16`: CDNA2 + CDNA3 BF16 MFMA GEMM.
pub fn emit_mfma_gemm_bf16_16x16x16(target: CdnaTarget) -> GeneratedKernelCdna {
    emit_mfma_gemm(target, MfmaKind::Bf16, "mfma_gemm_bf16_16x16x16")
}

/// 22. `mfma_gemm_i8`: INT8 MFMA GEMM (`16x16x16i8` on `gfx90a`, `16x16x32_i8` on `gfx942`).
pub fn emit_mfma_gemm_i8(target: CdnaTarget) -> GeneratedKernelCdna {
    emit_mfma_gemm(target, MfmaKind::I8, "mfma_gemm_i8")
}

/// 23. `mfma_gemm_fp8` (CDNA 3 `gfx942` / CDNA 4 `gfx950`): native `16x16x32_fp8_fp8` MFMA GEMM.
pub fn emit_mfma_gemm_fp8(target: CdnaTarget) -> GeneratedKernelCdna {
    assert!(target.has_fp8_ops(), "mfma_gemm_fp8 requires gfx942 or gfx950");
    emit_mfma_gemm(target, MfmaKind::Fp8, "mfma_gemm_fp8")
}

/// Convenience wrapper for `mfma_gemm_fp8_gfx942`.
pub fn emit_mfma_gemm_fp8_gfx942() -> GeneratedKernelCdna {
    emit_mfma_gemm_fp8(CdnaTarget::Gfx942)
}

#[derive(Clone, Copy)]
enum Cdna4WideMfmaKind {
    F16x32,
    Bf16x32,
    I8x64,
    Mxfp4x128,
}

/// CDNA 4 (`gfx950`) double-K / scaled 16x16 tiled MFMA GEMM using `dwordx4` loads,
/// 2 KiB LDS staging (`ds_write_b128`/`ds_read_b128`), AGPR `a[0:3]` accumulators,
/// and exact `s_nop 7` (8 wait states) before `v_accvgpr_read_b32`.
/// Kernargs (32 B): `[p_a: u64, p_b: u64, p_c: u64, k_tiles: u32]` (for `Mxfp4x128`,
/// scales default to unit E8M0 `127` in `v16`/`v17`, keeping the identical 32-byte ABI).
fn emit_cdna4_wide_mfma_gemm(kind: Cdna4WideMfmaKind, name: &str) -> GeneratedKernelCdna {
    let target = CdnaTarget::Gfx950;
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_a[4:5], p_b[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_c[8:9], s10=k_tiles
    a.s_waitcnt_lgkmcnt(0);

    for acc in 0..4u8 {
        a.v_accvgpr_write_b32(acc, Src::Int(0));
    }
    a.s_nop_acc_write_to_mfma();

    if matches!(kind, Cdna4WideMfmaKind::Mxfp4x128) {
        a.v_mov_b32(16, Src::Lit(127)); // unit E8M0 scale = 2^(127-127) = 1.0
        a.v_mov_b32(17, Src::Lit(127));
    }

    a.v_lshlrev_b32(1, Src::Int(4), 0); // lane * 16 bytes (dwordx4)
    a.v_mov_b32(11, Src::Int(0));
    a.s_mov_b32(12, Src::Int(0)); // kt = 0

    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.s_cmp_ge_u32(Src::S(12), Src::S(10));
    a.s_cbranch_scc1(l_k_end);

    emit_ptr_add_u32(&mut a, 2, 3, 4, 5, 1, 11);
    emit_ptr_add_u32(&mut a, 4, 5, 6, 7, 1, 11);
    a.global_load_dwordx4(12, 2, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx4(20, 4, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.ds_write_b128(1, 12, 0);
    a.ds_write_b128(1, 20, 1024);
    a.s_waitcnt_lgkmcnt(0);
    a.s_barrier();
    a.ds_read_b128(12, 1, 0);
    a.ds_read_b128(20, 1, 1024);
    a.s_waitcnt_lgkmcnt(0);

    match kind {
        Cdna4WideMfmaKind::F16x32 => {
            a.v_mfma_f32_16x16x32_f16(
                MfmaReg::A(0),
                MfmaReg::V(12),
                MfmaReg::V(20),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
        Cdna4WideMfmaKind::Bf16x32 => {
            a.v_mfma_f32_16x16x32_bf16(
                MfmaReg::A(0),
                MfmaReg::V(12),
                MfmaReg::V(20),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
        Cdna4WideMfmaKind::I8x64 => {
            a.v_mfma_i32_16x16x64_i8(
                MfmaReg::A(0),
                MfmaReg::V(12),
                MfmaReg::V(20),
                Some(MfmaReg::A(0)),
                0,
                0,
                0,
            );
        }
        Cdna4WideMfmaKind::Mxfp4x128 => {
            a.v_mfma_scale_f32_16x16x128_f8f6f4(
                MfmaReg::A(0),
                MfmaReg::V(12),
                MfmaReg::V(20),
                Some(MfmaReg::A(0)),
                16,
                17,
                4,
                4,
            );
        }
    }
    a.s_nop_mfma_to_mfma_acc();

    a.s_add_u32(4, Src::S(4), Src::Lit(1024));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.s_add_u32(6, Src::S(6), Src::Lit(1024));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(12, Src::S(12), Src::Int(1));
    a.s_branch(l_k);
    a.bind_label(l_k_end);

    a.s_nop_mfma_to_acc_read();
    for i in 0..4u8 {
        a.v_accvgpr_read_b32(12 + i, i);
    }
    emit_ptr_add_u32(&mut a, 2, 3, 8, 9, 1, 11);
    a.global_store_dwordx4(2, 12, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();

    finish_kernel(format!("{name}_gfx950"), target, a, 24, 4, 16, 2048, 32, 64)
}

/// CDNA 4 (`gfx950`) double-K FP16 MFMA GEMM (`v_mfma_f32_16x16x32_f16`).
pub fn emit_mfma_gemm_f16_16x16x32_gfx950() -> GeneratedKernelCdna {
    emit_cdna4_wide_mfma_gemm(Cdna4WideMfmaKind::F16x32, "mfma_gemm_f16_16x16x32")
}

/// CDNA 4 (`gfx950`) double-K BF16 MFMA GEMM (`v_mfma_f32_16x16x32_bf16`).
pub fn emit_mfma_gemm_bf16_16x16x32_gfx950() -> GeneratedKernelCdna {
    emit_cdna4_wide_mfma_gemm(Cdna4WideMfmaKind::Bf16x32, "mfma_gemm_bf16_16x16x32")
}

/// CDNA 4 (`gfx950`) double-K INT8 MFMA GEMM (`v_mfma_i32_16x16x64_i8`).
pub fn emit_mfma_gemm_i8_16x16x64_gfx950() -> GeneratedKernelCdna {
    emit_cdna4_wide_mfma_gemm(Cdna4WideMfmaKind::I8x64, "mfma_gemm_i8_16x16x64")
}

/// CDNA 4 (`gfx950`) native block-scaled MXFP4 MFMA GEMM (`v_mfma_scale_f32_16x16x128_f8f6f4`).
pub fn emit_mfma_gemm_mxfp4_16x16x128_gfx950() -> GeneratedKernelCdna {
    emit_cdna4_wide_mfma_gemm(Cdna4WideMfmaKind::Mxfp4x128, "mfma_gemm_mxfp4_16x16x128")
}

/// 24. `allreduce_sum_f32`: XGMI/PCIe P2P FP32 reduction (`dst[i] += peer[i]`, vectorized `dwordx4`).
/// Kernargs (24 B): `[p_dst: u64, p_peer: u64, n_vec4: u32]`.
pub fn emit_allreduce_sum_f32(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_dst[4:5], p_peer[6:7]
    a.s_load_dword(8, 0, 16); // n_vec4
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshl_b32(9, Src::S(2), Src::Int(6));
    a.v_add_u32(1, Src::S(9), 0);
    a.v_cmp_e64(VCmp::LtU32, 10, Src::V(1), Src::S(8));
    a.s_and_saveexec_b64(12, Src::S(10));
    let l_done = a.new_label();
    a.s_cbranch_execz(l_done);
    a.v_lshlrev_b32(2, Src::Int(4), 1);
    a.v_mov_b32(11, Src::Int(0));
    emit_ptr_add_u32(&mut a, 4, 5, 4, 5, 2, 11);
    emit_ptr_add_u32(&mut a, 6, 7, 6, 7, 2, 11);
    a.global_load_dwordx4(12, 4, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx4(16, 6, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_add_f32(12, Src::V(12), 16);
    a.v_add_f32(13, Src::V(13), 17);
    a.v_add_f32(14, Src::V(14), 18);
    a.v_add_f32(15, Src::V(15), 19);
    a.global_store_dwordx4(4, 12, GLOBAL_SADDR_OFF, 0);
    a.bind_label(l_done);
    a.s_endpgm();
    finish_kernel(
        format!("allreduce_sum_f32_{}", target.arch_tag()),
        target,
        a,
        20,
        0,
        16,
        0,
        24,
        64,
    )
}

/// 25. `gemv_s8_ubyte_unpack`: packed signed INT8 GEMV using hardware `v_cvt_f32_ubyte0..3`.
///
/// Converts each packed `s8x4` word via offset-binary XOR (`^ 0x8080_8080`) + single-cycle
/// `v_cvt_f32_ubyte0..3` into exact FP32 `[0..255]`, fusing the `-128.0 * sum(x)` zero-point
/// correction outside the loop. Hits `VGPR=24 <= 64` (`HIGH` occupancy) with `PRIV=0, VSP=0, SSP=0`.
///
/// Kernargs (32 B): `[p_w_s8x4: u64, p_x_f32x4: u64, p_y_f32: u64, n_words: u32, scale: f32]`.
pub fn emit_gemv_s8_ubyte_unpack(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_w[4:5], p_x[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_y[8:9], s10=n_words, s11=scale
    a.s_mov_b32(12, Src::Lit(0x8080_8080)); // offset-binary XOR mask
    a.s_mov_b32(13, Src::f32(-128.0)); // exact bias correction
    a.s_waitcnt_lgkmcnt(0);
    a.s_mul_i32(14, Src::S(2), Src::S(10));
    a.s_lshl_b32(14, Src::S(14), Src::Int(2));
    a.s_add_u32(4, Src::S(4), Src::S(14));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));

    a.v_mov_b32(1, Src::Int(0)); // acc
    a.v_mov_b32(2, Src::Int(0)); // xsum
    a.v_mov_b32(3, Src::V(0)); // word index
    a.v_mov_b32(11, Src::Int(0)); // carry zero
    let l_k = a.new_label();
    let l_k_end = a.new_label();
    a.bind_label(l_k);
    a.v_cmp_e64(VCmp::LtU32, 16, Src::V(3), Src::S(10));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_cbranch_execz(l_k_end);
    a.v_lshlrev_b32(4, Src::Int(2), 3); // 4B packed s8x4
    a.v_lshlrev_b32(5, Src::Int(4), 3); // 16B float4 x
    emit_ptr_add_u32(&mut a, 6, 7, 4, 5, 4, 11);
    emit_ptr_add_u32(&mut a, 8, 9, 6, 7, 5, 11);
    a.global_load_dword(10, 6, GLOBAL_SADDR_OFF, 0);
    a.global_load_dwordx4(12, 8, GLOBAL_SADDR_OFF, 0);
    a.s_waitcnt_vmcnt(0);
    a.v_xor_b32(10, Src::S(12), 10);
    a.v_cvt_f32_ubyte0(16, Src::V(10));
    a.v_cvt_f32_ubyte1(17, Src::V(10));
    a.v_cvt_f32_ubyte2(18, Src::V(10));
    a.v_cvt_f32_ubyte3(19, Src::V(10));
    a.v_fma_f32(1, Src::V(16), Src::V(12), Src::V(1));
    a.v_fma_f32(1, Src::V(17), Src::V(13), Src::V(1));
    a.v_fma_f32(1, Src::V(18), Src::V(14), Src::V(1));
    a.v_fma_f32(1, Src::V(19), Src::V(15), Src::V(1));
    a.v_add_f32(2, Src::V(12), 2);
    a.v_add_f32(2, Src::V(13), 2);
    a.v_add_f32(2, Src::V(14), 2);
    a.v_add_f32(2, Src::V(15), 2);
    a.s_mov_b64(126, Src::S(18));
    a.v_add_u32(3, Src::Int(64), 3);
    a.s_branch(l_k);
    a.bind_label(l_k_end);
    a.s_mov_b64(126, Src::S(18));
    a.v_fma_f32(1, Src::S(13), Src::V(2), Src::V(1));
    a.v_mul_f32(1, Src::S(11), 1);
    emit_wave64_sum_f32(&mut a, 1, 16, 17, 18, 19);
    a.v_cmp_e64(VCmp::EqU32, 16, Src::V(0), Src::Int(0));
    a.s_and_saveexec_b64(18, Src::S(16));
    a.s_lshl_b32(14, Src::S(2), Src::Int(2));
    emit_ptr_add_s32(&mut a, 6, 7, 8, 9, 16, 17, 14);
    a.global_store_dword(6, 1, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("gemv_s8_ubyte_unpack_{}", target.arch_tag()),
        target,
        a,
        24,
        0,
        24,
        0,
        32,
        64,
    )
}

/// 26. `attn_kv_s8_ubyte_unpack`: online-softmax GQA decode with packed INT8 KV cache unpacked
/// via hardware `v_cvt_f32_ubyte0..3` (4 head-dim elements per lane per token).
/// Hits `VGPR=32 <= 64` (`HIGH` occupancy) with `PRIV=0, VSP=0, SSP=0`.
///
/// Kernargs (48 B): `[p_q_f32x4: u64, p_k_s8x4: u64, p_v_s8x4: u64, p_out_f32x4: u64, seq_len: u32, k_scale_log2e: f32, v_scale: f32, gqa_shift: u32]`.
pub fn emit_attn_kv_s8_ubyte_unpack(target: CdnaTarget) -> GeneratedKernelCdna {
    let mut a = CdnaAsm::new(target);
    a.s_load_dwordx4(4, 0, 0); // p_q[4:5], p_k[6:7]
    a.s_load_dwordx4(8, 0, 16); // p_v[8:9], p_out[10:11]
    a.s_load_dwordx4(12, 0, 32); // s12=seq_len, s13=k_scale_log2e, s14=v_scale, s15=gqa_shift
    a.s_mov_b32(19, Src::Lit(0x8080_8080)); // offset-binary XOR mask
    a.s_mov_b32(20, Src::f32(-128.0)); // exact bias correction
    a.s_mov_b32(22, Src::Lit(256)); // 64 lanes * 4 B/token
    a.s_waitcnt_lgkmcnt(0);
    a.s_lshr_b32(16, Src::S(2), Src::S(15)); // kv_head
    a.s_mul_i32(17, Src::S(16), Src::Lit(256));
    a.s_mul_i32(18, Src::S(2), Src::Lit(1024)); // 64 lanes * 16 B float4
    a.s_add_u32(4, Src::S(4), Src::S(18));
    a.s_addc_u32(5, Src::S(5), Src::Int(0));
    a.s_add_u32(10, Src::S(10), Src::S(18));
    a.s_addc_u32(11, Src::S(11), Src::Int(0));
    a.s_add_u32(6, Src::S(6), Src::S(17));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(8, Src::S(8), Src::S(17));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));

    a.v_lshlrev_b32(1, Src::Int(2), 0); // lane * 4
    a.v_lshlrev_b32(2, Src::Int(4), 0); // lane * 16
    a.v_mov_b32(3, Src::Int(0)); // carry zero
    emit_ptr_add_u32(&mut a, 16, 17, 4, 5, 2, 3);
    a.global_load_dwordx4(4, 16, GLOBAL_SADDR_OFF, 0); // q[0..3]
    a.s_waitcnt_vmcnt(0);
    a.v_add_f32(14, Src::V(4), 5);
    a.v_add_f32(14, Src::V(6), 14);
    a.v_add_f32(14, Src::V(7), 14); // qsum = q0+q1+q2+q3
    for j in 0..4u8 {
        a.v_mov_b32(8 + j, Src::Int(0)); // o[0..3] = 0
    }
    a.v_mov_b32(12, Src::f32(f32::NEG_INFINITY)); // m
    a.v_mov_b32(13, Src::Int(0)); // l
    a.s_mov_b32(21, Src::Int(0)); // t = 0
    let l_tok = a.new_label();
    let l_tok_end = a.new_label();
    a.bind_label(l_tok);
    a.s_cmp_ge_u32(Src::S(21), Src::S(12));
    a.s_cbranch_scc1(l_tok_end);
    emit_ptr_add_u32(&mut a, 16, 17, 6, 7, 1, 3);
    emit_ptr_add_u32(&mut a, 18, 19, 8, 9, 1, 3);
    a.global_load_dword(20, 16, GLOBAL_SADDR_OFF, 0); // k_s8x4
    a.global_load_dword(21, 18, GLOBAL_SADDR_OFF, 0); // v_s8x4
    a.s_waitcnt_vmcnt(0);
    // Unpack K via offset-binary + v_cvt_f32_ubyte0..3
    a.v_xor_b32(20, Src::S(19), 20);
    a.v_cvt_f32_ubyte0(22, Src::V(20));
    a.v_cvt_f32_ubyte1(23, Src::V(20));
    a.v_cvt_f32_ubyte2(24, Src::V(20));
    a.v_cvt_f32_ubyte3(25, Src::V(20));
    a.v_mul_f32(26, Src::V(22), 4);
    a.v_fma_f32(26, Src::V(23), Src::V(5), Src::V(26));
    a.v_fma_f32(26, Src::V(24), Src::V(6), Src::V(26));
    a.v_fma_f32(26, Src::V(25), Src::V(7), Src::V(26));
    a.v_fma_f32(26, Src::S(20), Src::V(14), Src::V(26)); // dot - 128*qsum
    emit_wave64_sum_f32(&mut a, 26, 24, 25, 26, 27);
    a.v_mul_f32(26, Src::S(13), 26); // score * log2e
    // Online softmax update
    a.v_max_f32(27, Src::V(26), 12); // m_new
    a.v_sub_f32(28, Src::V(12), 27);
    a.v_exp_f32(28, Src::V(28)); // alpha
    a.v_sub_f32(29, Src::V(26), 27);
    a.v_exp_f32(29, Src::V(29)); // p
    a.v_mul_f32(13, Src::V(13), 28);
    a.v_add_f32(13, Src::V(29), 13);
    a.v_mov_b32(12, Src::V(27));
    a.v_mul_f32(29, Src::S(14), 29); // p * v_scale
    // Unpack V via offset-binary + v_cvt_f32_ubyte0..3
    a.v_xor_b32(21, Src::S(19), 21);
    a.v_cvt_f32_ubyte0(22, Src::V(21));
    a.v_cvt_f32_ubyte1(23, Src::V(21));
    a.v_cvt_f32_ubyte2(24, Src::V(21));
    a.v_cvt_f32_ubyte3(25, Src::V(21));
    for j in 0..4u8 {
        a.v_add_f32(22 + j, Src::S(20), 22 + j);
        a.v_mul_f32(8 + j, Src::V(8 + j), 28);
        a.v_fma_f32(8 + j, Src::V(29), Src::V(22 + j), Src::V(8 + j));
    }
    a.s_add_u32(6, Src::S(6), Src::S(22));
    a.s_addc_u32(7, Src::S(7), Src::Int(0));
    a.s_add_u32(8, Src::S(8), Src::S(22));
    a.s_addc_u32(9, Src::S(9), Src::Int(0));
    a.s_add_u32(21, Src::S(21), Src::Int(1));
    a.s_branch(l_tok);
    a.bind_label(l_tok_end);
    a.v_rcp_f32(13, Src::V(13));
    a.s_nop(0);
    for j in 0..4u8 {
        a.v_mul_f32(8 + j, Src::V(8 + j), 13);
    }
    emit_ptr_add_u32(&mut a, 16, 17, 10, 11, 2, 3);
    a.global_store_dwordx4(16, 8, GLOBAL_SADDR_OFF, 0);
    a.s_endpgm();
    finish_kernel(
        format!("attn_kv_s8_ubyte_unpack_{}", target.arch_tag()),
        target,
        a,
        32,
        0,
        32,
        0,
        48,
        64,
    )
}

/// Return the full kernel suite for `target` (24 kernels on `gfx90a`, 26 on `gfx942`, 30 on `gfx950`).
pub fn all_cdna_kernels(target: CdnaTarget) -> Vec<GeneratedKernelCdna> {
    let mut v = vec![
        emit_smoke_noop_store(target),
        emit_rmsnorm_f32(target),
        emit_rmsnorm_f16(target),
        emit_rope_neox_f32(target),
        emit_swiglu_f32(target),
        emit_silu_mul_f32(target),
        emit_residual_add_f32(target),
        emit_softmax_f32(target),
        emit_argmax_f32(target),
        emit_embed_lookup_f16(target),
        emit_kv_append_f16(target),
        emit_flash_attn_decode_gqa(target),
        emit_attn_kv_s8_ubyte_unpack(target),
        emit_gemv_f16_f32(target),
        emit_gemv_bf16_f32(target),
        emit_gemv_q8_0_f32(target),
        emit_gemv_i8_dot4(target),
        emit_gemv_s8_ubyte_unpack(target),
        emit_gemv_q4_k_f32(target),
        emit_gemv_mxfp4_f32(target),
        emit_mfma_gemm_f16_16x16x16(target),
        emit_mfma_gemm_bf16_16x16x16(target),
        emit_mfma_gemm_i8(target),
        emit_allreduce_sum_f32(target),
    ];
    if target.has_fp8_ops() {
        v.push(emit_kv_append_fp8(target));
        v.push(emit_mfma_gemm_fp8(target));
    }
    if target == CdnaTarget::Gfx950 {
        v.push(emit_mfma_gemm_f16_16x16x32_gfx950());
        v.push(emit_mfma_gemm_bf16_16x16x32_gfx950());
        v.push(emit_mfma_gemm_i8_16x16x64_gfx950());
        v.push(emit_mfma_gemm_mxfp4_16x16x128_gfx950());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_cdna::audit_kernel_cdna;
    use crate::hsaco_cdna::{emit_hsaco_cdna_with_abi, ELFABIVERSION_AMDGPU_HSA_V4};

    #[test]
    fn all_cdna_kernels_pass_static_audit_and_llvm_objdump() {
        let k90 = all_cdna_kernels(CdnaTarget::Gfx90a);
        let k942 = all_cdna_kernels(CdnaTarget::Gfx942);
        let k950 = all_cdna_kernels(CdnaTarget::Gfx950);
        assert_eq!(k90.len(), 24, "expected 24 gfx90a kernels, got {}", k90.len());
        assert_eq!(k942.len(), 26, "expected 26 gfx942 kernels, got {}", k942.len());
        assert_eq!(k950.len(), 30, "expected 30 gfx950 kernels, got {}", k950.len());
        assert_eq!(k90.len() + k942.len() + k950.len(), 80);

        for (target, kernels) in [
            (CdnaTarget::Gfx90a, &k90),
            (CdnaTarget::Gfx942, &k942),
            (CdnaTarget::Gfx950, &k950),
        ] {
            for k in kernels {
                let rep = audit_kernel_cdna(k);
                assert!(
                    rep.ok(),
                    "static audit failed for {}:\n  {}",
                    k.name,
                    rep.violations.join("\n  ")
                );
                assert_eq!(rep.private_segment_fixed_size, 0, "{} PRIV!=0", k.name);
                assert_eq!(rep.vector_spill_count, 0, "{} VSP!=0", k.name);
                assert_eq!(rep.scalar_spill_count, 0, "{} SSP!=0", k.name);
                assert!(rep.high_occupancy, "{} exceeds VGPR<=64", k.name);
                if k.name.contains("ubyte_unpack") {
                    assert!(rep.ubyte_cvt_count >= 4, "{} missing v_cvt_f32_ubyte0..3", k.name);
                }
            }
            // Cross-verify EVERY emitted kernel via offline LLVM objdump oracle!
            if std::path::Path::new("/usr/bin/llvm-objdump").exists() {
                let elf = emit_hsaco_cdna_with_abi(target, kernels, ELFABIVERSION_AMDGPU_HSA_V4)
                    .unwrap();
                let path = std::env::temp_dir().join(format!(
                    "dyalith_cdna_suite_{}_{}.co",
                    target.arch_tag(),
                    std::process::id()
                ));
                std::fs::write(&path, &elf).unwrap();
                let out = std::process::Command::new("/usr/bin/llvm-objdump")
                    .args([
                        "-d",
                        "--triple=amdgcn-amd-amdhsa",
                        &format!("--mcpu={}", target.arch_tag()),
                    ])
                    .arg(&path)
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&path);
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success(), "llvm-objdump failed on {}:\n{stdout}", target.arch_tag());
                assert!(
                    !stdout.contains("<unknown>") && !stdout.contains("invalid"),
                    "llvm-objdump found unknown/invalid opcode in {} suite:\n{stdout}",
                    target.arch_tag()
                );
                for k in kernels {
                    assert!(
                        stdout.contains(&format!("<{}>:", k.name)),
                        "missing symbol <{}> in llvm-objdump output",
                        k.name
                    );
                }
                // Re-assemble EVERY disassembled instruction with `llvm-mc` to catch
                // constant-bus violations and operand restrictions missed by `llvm-objdump`.
                if std::path::Path::new("/usr/bin/llvm-mc").exists() {
                    let mut asm_lines = String::new();
                    for line in stdout.lines() {
                        let trimmed = line.trim();
                        if trimmed.is_empty()
                            || trimmed.contains("file format")
                            || trimmed.starts_with("Disassembly")
                            || trimmed.starts_with('.')
                            || trimmed.ends_with(">:")
                        {
                            continue;
                        }
                        if let Some((left, _)) = trimmed.split_once("//") {
                            let mut insn = left.trim().to_string();
                            // Replace resolved branch target labels with `0` for single-line syntax checks.
                            if insn.starts_with("s_branch ") || insn.starts_with("s_cbranch_") {
                                if let Some((mn, _)) = insn.split_once(' ') {
                                    insn = format!("{mn} 0");
                                }
                            }
                            if !insn.is_empty() {
                                asm_lines.push_str(&insn);
                                asm_lines.push('\n');
                            }
                        }
                    }
                    let mc_in = std::env::temp_dir().join(format!(
                        "dyalith_cdna_mc_{}_{}.s",
                        target.arch_tag(),
                        std::process::id()
                    ));
                    std::fs::write(&mc_in, &asm_lines).unwrap();
                    let mc_out = std::process::Command::new("/usr/bin/llvm-mc")
                        .args([
                            "-triple=amdgcn-amd-amdhsa",
                            &format!("-mcpu={}", target.arch_tag()),
                            "-filetype=null",
                        ])
                        .arg(&mc_in)
                        .output()
                        .unwrap();
                    let _ = std::fs::remove_file(&mc_in);
                    assert!(
                        mc_out.status.success(),
                        "llvm-mc rejected disassembled {} instructions:\n{}",
                        target.arch_tag(),
                        String::from_utf8_lossy(&mc_out.stderr)
                    );
                }
            }
        }
    }
}
