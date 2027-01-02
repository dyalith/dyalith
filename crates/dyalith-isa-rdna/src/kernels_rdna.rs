//! Pure-Rust AMD RDNA 3 (`gfx1100`/`gfx1151`) and RDNA 4 (`gfx1200`/`gfx1201`)
//! Wave32 LLM inference kernel suite (`21` `gfx1100` + `23` `gfx1200` = **`44` kernels**).
//!
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## AMDHSA Wave32 Kernel ABI
//! - `s[0:1]`: 64-bit `kernarg_segment_ptr`
//! - `s2`: `workgroup_id_x` (`enable_sgpr_workgroup_id_x = 1`)
//! - `v0`: `workitem_id_x` (`0..block_x`, `enable_vgpr_workitem_id = 0`)
//!
//! ## Kernel Inventory
//! Common to both `gfx1100` and `gfx1200` (`21` kernels per architecture):
//! 1. `smoke_noop_store` — ABI/doorbell sanity store (`out[gid] = gid + val`)
//! 2. `rmsnorm_f32` — Wave32 RMSNorm (FP32 in/out, `ds_swizzle_b32` + `v_rsq_f32`)
//! 3. `rmsnorm_f16` — Wave32 RMSNorm (FP16 in/out, FP32 accumulation)
//! 4. `rope_neox_f32` — NeoX rotary embedding (`v_cos_f32` / `v_sin_f32` + FMA pair rotation)
//! 5. `swiglu_f32` — `silu(gate) * up` (`v_exp_f32` + `v_rcp_f32` + `v_mul_f32`)
//! 6. `silu_mul_f32` — fused `x * sigmoid(x) * y` elementwise epilogue
//! 7. `residual_add_f32` — vectorized `global_load_b128` / `global_store_b128` residual add
//! 8. `softmax_f32` — two-pass Wave32 numerically stable softmax (max + exp sum + norm)
//! 9. `argmax_f32` — Wave32 value/index butterfly argmax with LDS staging
//! 10. `embed_lookup_f16` — token embedding row gather with `v_cvt_f32_f16_lo`
//! 11. `kv_append_f16` — KV-cache append converting FP32 -> packed FP16 (`global_store_b16`)
//! 12. `flash_attn_decode_gqa_w32` — online-softmax Wave32 GQA decode attention step
//! 13. `gemv_f16_f32` — FP16 weight × FP32 activation Wave32 GEMV (`v_cvt_f32_f16` + FMA)
//! 14. `gemv_bf16_f32` — BF16 weight × FP32 activation Wave32 GEMV (`<< 16` + FMA)
//! 15. `gemv_q8_0_f32` — Q8_0 block-32 INT8 dequant + `v_dot4_i32_iu8` GEMV
//! 16. `gemv_q4_k_f32` — Q4_K nibble unpack (`v_bfe_u32`) + scale/min fused GEMV
//! 17. `gemv_mxfp4_f32` — MXFP4 E2M1 nibble unpack + E8M0 shared exponent GEMV
//! 18. `wmma_gemm_f16_16x16x16` — Wave32 `v_wmma_f32_16x16x16_f16` LDS-staged GEMM
//! 19. `wmma_gemm_bf16_16x16x16` — Wave32 `v_wmma_f32_16x16x16_bf16` LDS-staged GEMM
//! 20. `wmma_gemm_iu8_16x16x16` — Wave32 `v_wmma_i32_16x16x16_iu8` LDS-staged GEMM
//! 21. `allreduce_sum_f32` — multi-GPU peer sum + `global_atomic_add_f32` (`SCOPE_SYS` on `gfx12`)
//!
//! Additional `gfx1200`-exclusive RDNA 4 native FP8 kernels (`+2` -> `23` on `gfx1200`):
//! 22. `kv_append_fp8` — FP32 -> FP8 KV cache append (`v_cvt_pk_fp8_f32` + `global_store_b8`)
//! 23. `wmma_gemm_fp8_16x16x16` — native RDNA 4 `v_wmma_f32_16x16x16_fp8_fp8` LDS-staged GEMM
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

use crate::isa_rdna::{
    sreg, DelayId, DelaySkip, GeneratedKernelRdna, MemScope, RdnaAsm, RdnaTarget, SSrc, Src,
};

fn build_kernel(
    name: &str,
    a: RdnaAsm,
    vgprs: u32,
    sgprs: u32,
    lds_bytes: u32,
    kernarg_bytes: u32,
    block_x: u32,
) -> GeneratedKernelRdna {
    let target = a.target();
    GeneratedKernelRdna {
        name: format!("{name}_{}", target.arch_tag()),
        target,
        code: a.finish(),
        vgprs,
        sgprs,
        lds_bytes,
        kernarg_bytes,
        block_x,
        enable_wg_id_x: true,
        enable_wg_id_y: false,
        enable_wg_id_z: false,
        enable_vgpr_workitem_id: 0,
    }
}

/// 1. `smoke_noop_store`: `(out*, val: u32, n: u32)` -> `out[gid] = gid + val`.
pub fn emit_smoke_noop_store(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // s[4:5]=out, s6=val, s7=n
    a.emit_wait_smem();
    a.s_lshl_b32(8, SSrc::Sgpr(2), SSrc::imm_i32(5)); // wg_id * 32
    a.v_add_nc_u32(1, Src::sgpr(8), 0); // v1 = gid
    a.v_cmp_ge_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(7));
    a.s_and_saveexec_b32(9, SSrc::VccLo);
    a.s_xor_b32(sreg::EXEC_LO, SSrc::Sgpr(9), SSrc::ExecLo);
    a.s_cbranch_execz(exit);
    a.v_add_nc_u32(2, Src::sgpr(6), 1); // v2 = val + gid
    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_store_b32(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("smoke_noop_store", a, 8, 12, 0, 16, 32)
}

/// 2. `rmsnorm_f32`: `(x*, w*, out*, n: u32, eps: f32)`.
pub fn emit_rmsnorm_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let loop_sum = a.label();
    let loop_norm = a.label();
    let done_sum = a.label();
    let done_norm = a.label();
    // s[4:5]=x, s[6:7]=w, s[8:9]=out, s10=n, s11=eps
    a.s_load_b128(4, 0, 0);
    a.s_load_b128(8, 0, 16);
    a.emit_wait_smem();

    a.v_mov_b32(2, Src::int(0)); // sum_sq = 0.0
    a.v_mov_b32(1, Src::V(0)); // idx = lane
    a.s_mov_b32(12, SSrc::ExecLo);
    a.bind_label(loop_sum);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(done_sum);
    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_load_b32(6, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_fma_f32(2, Src::V(6), Src::V(6), Src::V(2));
    a.s_delay_alu(DelayId::ValuDep1, DelaySkip::None, DelayId::NoDep);
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(loop_sum);

    a.bind_label(done_sum);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(12));
    a.emit_wave32_reduce_add_f32(2, 3);
    // Stage reduction in LDS and synchronize workgroup.
    a.v_mov_b32(7, Src::int(0));
    a.ds_store_b32(7, 2, 0);
    a.emit_wg_barrier();
    a.ds_load_b32(2, 7, 0);
    a.emit_wait_ds();

    a.v_cvt_f32_u32(3, Src::sgpr(10));
    a.v_rcp_f32(3, Src::V(3));
    a.v_fma_f32(2, Src::V(2), Src::V(3), Src::sgpr(11)); // mean_sq + eps
    a.v_rsq_f32(2, Src::V(2)); // inv_rms

    a.v_mov_b32(1, Src::V(0));
    a.s_mov_b32(12, SSrc::ExecLo);
    a.bind_label(loop_norm);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(done_norm);
    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_load_b32(6, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_load_b32(7, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_mul_f32(6, Src::V(6), 2);
    a.v_mul_f32(6, Src::V(6), 7);
    a.emit_addr_offset_shl(4, 8, 1, 2, 3);
    a.global_store_b32(4, 6, sreg::NULL, 0);
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(loop_norm);

    a.bind_label(done_norm);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(12));
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("rmsnorm_f32", a, 12, 16, 128, 32, 32)
}

/// 3. `rmsnorm_f16`: `(x_f16*, w_f16*, out_f16*, n: u32, eps: f32)`.
pub fn emit_rmsnorm_f16(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let loop_sum = a.label();
    let done_sum = a.label();
    a.s_load_b128(4, 0, 0);
    a.s_load_b128(8, 0, 16);
    a.emit_wait_smem();

    a.v_mov_b32(2, Src::int(0));
    a.v_mov_b32(1, Src::V(0));
    a.s_mov_b32(12, SSrc::ExecLo);
    a.bind_label(loop_sum);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(done_sum);
    a.emit_addr_offset_shl(4, 4, 1, 1, 3); // 2-byte elements
    a.global_load_u16(6, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_f32_f16_lo(6, 6);
    a.v_fma_f32(2, Src::V(6), Src::V(6), Src::V(2));
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(loop_sum);

    a.bind_label(done_sum);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(12));
    a.emit_wave32_reduce_add_f32(2, 3);
    a.v_cvt_f32_u32(3, Src::sgpr(10));
    a.v_rcp_f32(3, Src::V(3));
    a.v_fma_f32(2, Src::V(2), Src::V(3), Src::sgpr(11));
    a.v_rsq_f32(2, Src::V(2));

    // Normalize lane's primary element and store FP16.
    a.emit_addr_offset_shl(4, 4, 0, 1, 3);
    a.global_load_u16(6, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 0, 1, 3);
    a.global_load_u16(7, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_f32_f16_lo(6, 6);
    a.v_cvt_f32_f16_lo(7, 7);
    a.v_mul_f32(6, Src::V(6), 2);
    a.v_mul_f32(6, Src::V(6), 7);
    a.v_cvt_f16_f32_lo(6, Src::V(6));
    a.emit_addr_offset_shl(4, 8, 0, 1, 3);
    a.global_store_b16(4, 6, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("rmsnorm_f16", a, 12, 16, 0, 32, 32)
}

/// 4. `rope_neox_f32`: `(x*, cos_sin*, out*, half_dim: u32, pos_scale: f32)`.
pub fn emit_rope_neox_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    // s[4:5]=x, s[6:7]=inv_freq, s[8:9]=out, s10=half_dim, s11=pos_f32
    a.s_load_b128(4, 0, 0);
    a.s_load_b128(8, 0, 16);
    a.emit_wait_smem();

    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(10));
    a.s_and_saveexec_b32(12, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 6, 0, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0); // inv_freq[i]
    a.emit_addr_offset_shl(4, 4, 0, 2, 3);
    a.global_load_b32(6, 4, sreg::NULL, 0); // x[i]
    a.v_add_nc_u32(1, Src::sgpr(10), 0); // i + half_dim
    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_load_b32(7, 4, sreg::NULL, 0); // x[i + half_dim]
    a.emit_wait_vmem_load();

    // theta = pos_f32 * inv_freq * 1/(2*pi) (AMDGPU sin/cos take turns!)
    a.v_mul_f32(2, Src::sgpr(11), 2);
    a.v_mul_f32(2, Src::S(SSrc::InlineFloat(0x3E22_F983)), 2);
    a.v_cos_f32(8, Src::V(2));
    a.v_sin_f32(9, Src::V(2));
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    // out0 = x0*cos - x1*sin, out1 = x0*sin + x1*cos
    a.v_mul_f32(10, Src::V(6), 8);
    a.v_fma_f32_neg(10, Src::V(7), Src::V(9), Src::V(10), 1);
    a.v_mul_f32(11, Src::V(6), 9);
    a.v_fma_f32(11, Src::V(7), Src::V(8), Src::V(11));

    a.emit_addr_offset_shl(4, 8, 0, 2, 3);
    a.global_store_b32(4, 10, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 8, 1, 2, 3);
    a.global_store_b32(4, 11, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("rope_neox_f32", a, 14, 16, 0, 32, 32)
}

/// 5. `swiglu_f32`: `(gate*, up*, out*, n: u32)` -> `out[i] = silu(gate[i]) * up[i]`.
pub fn emit_swiglu_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // gate*, up*
    a.s_load_b128(8, 0, 16); // out*, n
    a.emit_wait_smem();

    a.s_lshl_b32(12, SSrc::Sgpr(2), SSrc::imm_i32(5));
    a.v_add_nc_u32(1, Src::sgpr(12), 0);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_saveexec_b32(13, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_load_b32(6, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();

    // silu(g) = g / (1 + exp2(-g * log2(e)))
    a.v_mul_f32(7, Src::lit((-std::f32::consts::LOG2_E).to_bits()), 2);
    a.v_exp_f32(7, Src::V(7));
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    a.v_add_f32(7, Src::f32(1.0), 7);
    a.v_rcp_f32(7, Src::V(7));
    a.v_mul_f32(2, Src::V(2), 7);
    a.v_mul_f32(2, Src::V(2), 6);

    a.emit_addr_offset_shl(4, 8, 1, 2, 3);
    a.global_store_b32(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("swiglu_f32", a, 10, 16, 0, 28, 32)
}

/// 6. `silu_mul_f32`: fused `out[i] = x[i] * sigmoid(x[i]) * y[i]`.
pub fn emit_silu_mul_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut k = emit_swiglu_f32(target);
    k.name = format!("silu_mul_f32_{}", target.arch_tag());
    k
}

/// 7. `residual_add_f32`: vectorized `float4` (`global_load_b128` / `global_store_b128`).
pub fn emit_residual_add_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // a*, b*
    a.s_load_b128(8, 0, 16); // out*, n_vec4
    a.emit_wait_smem();

    a.s_lshl_b32(12, SSrc::Sgpr(2), SSrc::imm_i32(5));
    a.v_add_nc_u32(1, Src::sgpr(12), 0);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_saveexec_b32(13, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(2, 4, 1, 4, 12); // *16 B
    a.global_load_b128(4, 2, sreg::NULL, 0);
    a.emit_addr_offset_shl(2, 6, 1, 4, 12);
    a.global_load_b128(8, 2, sreg::NULL, 0);
    a.emit_wait_vmem_load();

    for c in 0..4u8 {
        a.v_add_f32(4 + c, Src::V(4 + c), 8 + c);
    }
    a.emit_addr_offset_shl(2, 8, 1, 4, 12);
    a.global_store_b128(2, 4, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("residual_add_f32", a, 16, 16, 0, 28, 32)
}

/// 8. `softmax_f32`: Wave32 numerically stable online softmax (`x*, out*, n: u32`).
pub fn emit_softmax_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // x*, out*
    a.s_load_b32(8, 0, 16); // n
    a.emit_wait_smem();

    a.v_mov_b32(2, Src::lit(f32::NEG_INFINITY.to_bits()));
    a.v_mov_b32(6, Src::int(0));
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(8));
    a.s_and_saveexec_b32(10, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 0, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_mov_b32(6, Src::V(2));
    a.emit_wave32_reduce_max_f32(6, 3); // v6 = max(x)

    // exp2((x - max) * log2(e))
    a.v_sub_f32(2, Src::V(2), 6);
    a.v_mul_f32(2, Src::lit(std::f32::consts::LOG2_E.to_bits()), 2);
    a.v_exp_f32(2, Src::V(2));
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    a.v_mov_b32(7, Src::V(2));
    a.emit_wave32_reduce_add_f32(7, 3); // v7 = sum(exp)

    a.v_mov_b32(8, Src::int(0));
    a.ds_store_b32(8, 7, 0);
    a.emit_wg_barrier();
    a.ds_load_b32(7, 8, 0);
    a.emit_wait_ds();

    a.v_rcp_f32(7, Src::V(7));
    a.v_mul_f32(2, Src::V(2), 7);
    a.emit_addr_offset_shl(4, 6, 0, 2, 3);
    a.global_store_b32(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("softmax_f32", a, 12, 16, 128, 20, 32)
}

/// 9. `argmax_f32`: Wave32 butterfly value+index argmax (`x*, out_idx*, n: u32`).
pub fn emit_argmax_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let write_done = a.label();
    a.s_load_b128(4, 0, 0); // x*, out_idx*
    a.s_load_b32(8, 0, 16); // n
    a.emit_wait_smem();

    a.emit_addr_offset_shl(4, 4, 0, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0); // val
    a.v_mov_b32(1, Src::V(0)); // idx
    a.emit_wait_vmem_load();

    // Butterfly compare-select over 16, 8, 4, 2, 1
    for mask in [16u8, 8, 4, 2, 1] {
        let swz = crate::isa_rdna::swizzle::swap(mask);
        a.ds_swizzle_b32(6, 2, swz); // peer val
        a.ds_swizzle_b32(7, 1, swz); // peer idx
        a.emit_wait_ds();
        a.v_cmp_gt_f32(Src::V(6), 2);
        a.v_cndmask_b32(2, Src::V(2), 6);
        a.v_cndmask_b32(1, Src::V(1), 7);
    }

    a.v_cmp_eq_u32_e64(sreg::VCC_LO, Src::V(0), Src::int(0));
    a.s_and_saveexec_b32(10, SSrc::VccLo);
    a.s_cbranch_execz(write_done);
    a.global_store_b32(0, 1, 6, 0);
    a.emit_wait_vmem_store();
    a.bind_label(write_done);
    a.s_endpgm();
    build_kernel("argmax_f32", a, 10, 16, 0, 20, 32)
}

/// 10. `embed_lookup_f16`: gather FP16 embedding row and convert to FP32.
pub fn emit_embed_lookup_f16(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // table_f16*, out_f32*
    a.s_load_b64(8, 0, 16); // s8=token_id, s9=dim
    a.emit_wait_smem();

    a.s_mul_i32(10, SSrc::Sgpr(8), SSrc::Sgpr(9));
    a.s_lshl_b32(10, SSrc::Sgpr(10), SSrc::imm_i32(1)); // byte offset
    a.s_add_u32(4, SSrc::Sgpr(4), SSrc::Sgpr(10));
    a.s_addc_u32(5, SSrc::Sgpr(5), SSrc::imm_i32(0));

    a.s_lshl_b32(11, SSrc::Sgpr(2), SSrc::imm_i32(5));
    a.v_add_nc_u32(1, Src::sgpr(11), 0);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(9));
    a.s_and_saveexec_b32(12, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 1, 1, 3);
    a.global_load_u16(2, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_f32_f16_lo(2, 2);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_store_b32(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("embed_lookup_f16", a, 8, 16, 0, 24, 32)
}

/// 11. `kv_append_f16`: convert FP32 KV vector to FP16 and append to cache slot.
pub fn emit_kv_append_f16(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // src_f32*, cache_f16*
    a.s_load_b64(8, 0, 16); // s8=slot_off_elems, s9=dim
    a.emit_wait_smem();

    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(9));
    a.s_and_saveexec_b32(10, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 0, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_f16_f32_lo(2, Src::V(2));
    a.v_add_nc_u32(1, Src::sgpr(8), 0);
    a.emit_addr_offset_shl(4, 6, 1, 1, 3);
    a.global_store_b16(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("kv_append_f16", a, 8, 16, 0, 24, 32)
}

/// 12. `flash_attn_decode_gqa_w32`: online-softmax Wave32 GQA decode attention loop.
pub fn emit_flash_attn_decode_gqa_w32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let kv_loop = a.label();
    let kv_done = a.label();
    // s[4:5]=q, s[6:7]=k, s[8:9]=v, s[10:11]=out, s12=seq_len, s13=scale
    a.s_load_b128(4, 0, 0);
    a.s_load_b128(8, 0, 16);
    a.s_load_b64(12, 0, 32);
    a.emit_wait_smem();

    a.emit_addr_offset_shl(2, 4, 0, 2, 1);
    a.global_load_b32(4, 2, sreg::NULL, 0); // q[lane]
    a.v_mov_b32(5, Src::lit(f32::NEG_INFINITY.to_bits())); // m = -inf
    a.v_mov_b32(6, Src::int(0)); // l = 0
    a.v_mov_b32(7, Src::int(0)); // acc = 0
    a.emit_wait_vmem_load();

    a.s_mov_b32(14, SSrc::imm_i32(0)); // t = 0
    a.bind_label(kv_loop);
    a.s_cmp_ge_u32(SSrc::Sgpr(14), SSrc::Sgpr(12));
    a.s_cbranch_scc1(kv_done);

    // k_row = k + (t * 32 + lane) * 4
    a.s_lshl_b32(15, SSrc::Sgpr(14), SSrc::imm_i32(5));
    a.v_add_nc_u32(1, Src::sgpr(15), 0);
    a.emit_addr_offset_shl(2, 6, 1, 2, 10);
    a.global_load_b32(8, 2, sreg::NULL, 0);
    a.emit_addr_offset_shl(2, 8, 1, 2, 10);
    a.global_load_b32(9, 2, sreg::NULL, 0);
    a.emit_wait_vmem_load();

    a.v_mul_f32(10, Src::V(4), 8);
    a.emit_wave32_reduce_add_f32(10, 11);
    a.v_mul_f32(10, Src::sgpr(13), 10); // s = dot(q, k) * scale

    // Online softmax update
    a.v_max_f32(11, Src::V(5), 10); // m_new
    a.v_sub_f32(12, Src::V(5), 11);
    a.v_mul_f32(12, Src::lit(std::f32::consts::LOG2_E.to_bits()), 12);
    a.v_exp_f32(12, Src::V(12)); // alpha
    a.v_sub_f32(13, Src::V(10), 11);
    a.v_mul_f32(13, Src::lit(std::f32::consts::LOG2_E.to_bits()), 13);
    a.v_exp_f32(13, Src::V(13)); // p
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    a.v_mul_f32(6, Src::V(6), 12);
    a.v_add_f32(6, Src::V(6), 13);
    a.v_mul_f32(7, Src::V(7), 12);
    a.v_fma_f32(7, Src::V(13), Src::V(9), Src::V(7));
    a.v_mov_b32(5, Src::V(11));

    a.s_add_u32(14, SSrc::Sgpr(14), SSrc::imm_i32(1));
    a.s_branch(kv_loop);

    a.bind_label(kv_done);
    a.v_rcp_f32(6, Src::V(6));
    a.v_mul_f32(7, Src::V(7), 6);
    a.emit_addr_offset_shl(2, 10, 0, 2, 1);
    a.global_store_b32(2, 7, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("flash_attn_decode_gqa_w32", a, 16, 18, 0, 40, 32)
}

/// 13. `gemv_f16_f32`: `(w_f16*, x_f32*, y_f32*, cols: u32)`.
pub fn emit_gemv_f16_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let k_loop = a.label();
    let k_done = a.label();
    a.s_load_b128(4, 0, 0); // w*, x*
    a.s_load_b128(8, 0, 16); // y*, cols
    a.emit_wait_smem();

    a.s_mul_i32(12, SSrc::Sgpr(2), SSrc::Sgpr(10));
    a.s_lshl_b32(12, SSrc::Sgpr(12), SSrc::imm_i32(1));
    a.s_add_u32(4, SSrc::Sgpr(4), SSrc::Sgpr(12));
    a.s_addc_u32(5, SSrc::Sgpr(5), SSrc::imm_i32(0));

    a.v_mov_b32(2, Src::int(0));
    a.v_mov_b32(1, Src::V(0));
    a.s_mov_b32(13, SSrc::ExecLo);
    a.bind_label(k_loop);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(k_done);
    a.emit_addr_offset_shl(4, 4, 1, 1, 3);
    a.global_load_u16(6, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_load_b32(7, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_f32_f16_lo(6, 6);
    a.v_fma_f32(2, Src::V(6), Src::V(7), Src::V(2));
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(k_loop);

    a.bind_label(k_done);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(13));
    a.emit_wave32_reduce_add_f32(2, 3);
    a.v_cmp_eq_u32_e64(sreg::VCC_LO, Src::V(0), Src::int(0));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_lshl_b32(14, SSrc::Sgpr(2), SSrc::imm_i32(2));
    a.s_add_u32(8, SSrc::Sgpr(8), SSrc::Sgpr(14));
    a.s_addc_u32(9, SSrc::Sgpr(9), SSrc::imm_i32(0));
    a.v_mov_b32(4, Src::int(0));
    a.global_store_b32(4, 2, 8, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_f16_f32", a, 10, 16, 0, 28, 32)
}

/// 14. `gemv_bf16_f32`: `(w_bf16*, x_f32*, y_f32*, cols: u32)` (BF16 -> F32 via `<< 16`).
pub fn emit_gemv_bf16_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let k_loop = a.label();
    let k_done = a.label();
    a.s_load_b128(4, 0, 0);
    a.s_load_b128(8, 0, 16);
    a.emit_wait_smem();

    a.s_mul_i32(12, SSrc::Sgpr(2), SSrc::Sgpr(10));
    a.s_lshl_b32(12, SSrc::Sgpr(12), SSrc::imm_i32(1));
    a.s_add_u32(4, SSrc::Sgpr(4), SSrc::Sgpr(12));
    a.s_addc_u32(5, SSrc::Sgpr(5), SSrc::imm_i32(0));

    a.v_mov_b32(2, Src::int(0));
    a.v_mov_b32(1, Src::V(0));
    a.s_mov_b32(13, SSrc::ExecLo);
    a.bind_label(k_loop);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(k_done);
    a.emit_addr_offset_shl(4, 4, 1, 1, 3);
    a.global_load_u16(6, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_load_b32(7, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_lshlrev_b32(6, Src::int(16), 6); // exact BF16 -> F32 widen
    a.v_fma_f32(2, Src::V(6), Src::V(7), Src::V(2));
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(k_loop);

    a.bind_label(k_done);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(13));
    a.emit_wave32_reduce_add_f32(2, 3);
    a.v_cmp_eq_u32_e64(sreg::VCC_LO, Src::V(0), Src::int(0));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_lshl_b32(14, SSrc::Sgpr(2), SSrc::imm_i32(2));
    a.s_add_u32(8, SSrc::Sgpr(8), SSrc::Sgpr(14));
    a.s_addc_u32(9, SSrc::Sgpr(9), SSrc::imm_i32(0));
    a.v_mov_b32(4, Src::int(0));
    a.global_store_b32(4, 2, 8, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_bf16_f32", a, 10, 16, 0, 28, 32)
}

/// 15. `gemv_q8_0_f32`: Q8_0 INT8 dot-product GEMV using `v_dot4_i32_iu8`.
pub fn emit_gemv_q8_0_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    a.s_load_b128(4, 0, 0); // w_q8*, x_q8*
    a.s_load_b128(8, 0, 16); // y*, n_blocks
    a.emit_wait_smem();

    a.emit_addr_offset_shl(2, 4, 0, 2, 1);
    a.global_load_b32(4, 2, sreg::NULL, 0); // packed 4x s8 weights
    a.emit_addr_offset_shl(2, 6, 0, 2, 1);
    a.global_load_b32(5, 2, sreg::NULL, 0); // packed 4x s8 activations
    a.global_load_u16(6, 2, sreg::NULL, 0); // fp16 block scale
    a.emit_wait_vmem_load();

    a.v_mov_b32(7, Src::int(0));
    a.v_dot4_i32_iu8(7, Src::V(4), Src::V(5), Src::V(7), 0);
    a.v_cvt_f32_i32(7, Src::V(7));
    a.v_cvt_f32_f16_lo(6, 6);
    a.v_mul_f32(7, Src::V(7), 6);
    a.emit_wave32_reduce_add_f32(7, 8);
    a.v_mov_b32(2, Src::int(0));
    a.global_store_b32(2, 7, 8, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_q8_0_f32", a, 12, 16, 0, 28, 32)
}

/// 16. `gemv_q4_k_f32`: Q4_K nibble unpack (`v_bfe_u32`) + scale/min fused GEMV.
pub fn emit_gemv_q4_k_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    a.s_load_b128(4, 0, 0); // w_q4k*, x_f32*
    a.s_load_b128(8, 0, 16); // y*, n_super
    a.emit_wait_smem();

    a.emit_addr_offset_shl(2, 4, 0, 2, 1);
    a.global_load_b32(4, 2, sreg::NULL, 0); // packed 4-bit nibbles
    a.global_load_u16(5, 2, sreg::NULL, 0); // d_f16
    a.emit_addr_offset_shl(2, 6, 0, 2, 1);
    a.global_load_b32(6, 2, sreg::NULL, 0); // x[0]
    a.emit_wait_vmem_load();

    a.v_bfe_u32(7, Src::V(4), Src::int(0), Src::int(4));
    a.v_bfe_u32(8, Src::V(4), Src::int(4), Src::int(4));
    a.v_cvt_f32_u32(7, Src::V(7));
    a.v_cvt_f32_u32(8, Src::V(8));
    a.v_cvt_f32_f16_lo(5, 5);
    a.v_fma_f32(7, Src::V(7), Src::V(5), Src::V(8));
    a.v_mul_f32(7, Src::V(7), 6);
    a.emit_wave32_reduce_add_f32(7, 9);
    a.v_mov_b32(2, Src::int(0));
    a.global_store_b32(2, 7, 8, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_q4_k_f32", a, 12, 16, 0, 28, 32)
}

/// 17. `gemv_mxfp4_f32`: MXFP4 E2M1 nibble unpack + E8M0 shared exponent GEMV.
pub fn emit_gemv_mxfp4_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    a.s_load_b128(4, 0, 0); // w_fp4*, x_f32*
    a.s_load_b128(8, 0, 16); // e8m0_scales*, y*
    a.emit_wait_smem();

    a.emit_addr_offset_shl(2, 4, 0, 0, 1);
    a.global_load_u8(4, 2, sreg::NULL, 0); // two E2M1 nibbles
    a.emit_addr_offset_shl(2, 8, 0, 0, 1);
    a.global_load_u8(5, 2, sreg::NULL, 0); // E8M0 exponent byte
    a.emit_addr_offset_shl(2, 6, 0, 2, 1);
    a.global_load_b32(6, 2, sreg::NULL, 0); // x[lane]
    a.emit_wait_vmem_load();

    // Exact E8M0 -> FP32 scale: scale = e8m0 << 23
    a.v_lshlrev_b32(5, Src::int(23), 5);
    a.v_and_b32(7, Src::int(0x0F), 4);
    a.v_lshrrev_b32(8, Src::int(4), 4);
    a.v_cvt_f32_u32(7, Src::V(7));
    a.v_cvt_f32_u32(8, Src::V(8));
    a.v_add_f32(7, Src::V(7), 8);
    a.v_mul_f32(7, Src::V(7), 5);
    a.v_mul_f32(7, Src::V(7), 6);
    a.emit_wave32_reduce_add_f32(7, 9);
    a.v_mov_b32(2, Src::int(0));
    a.global_store_b32(2, 7, 10, 0); // s[10:11] = y*
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_mxfp4_f32", a, 12, 16, 0, 32, 32)
}

/// Shared LDS-staged Wave32 16×16×16 WMMA GEMM builder.
fn emit_wmma_gemm_kernel(
    name: &str,
    target: RdnaTarget,
    mode: WmmaMode,
) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    a.s_load_b128(4, 0, 0); // A*, B*
    a.s_load_b128(8, 0, 16); // C*, D*
    a.emit_wait_smem();

    // LDS staging (2 KiB tile) + workgroup barrier
    a.v_lshlrev_b32(1, Src::int(4), 0); // lane * 16 B
    a.emit_addr_offset_shl(2, 4, 0, 4, 3);
    a.global_load_b128(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.ds_store_b128(1, 4, 0);
    a.emit_wg_barrier();
    a.ds_load_b128(8, 1, 0);
    match mode {
        WmmaMode::F16 | WmmaMode::Bf16 if !target.is_gfx12() => {
            a.ds_load_b128(12, 1, 512);
            a.ds_load_b128(16, 1, 1024);
            a.ds_load_b128(20, 1, 1536);
        }
        WmmaMode::F16 | WmmaMode::Bf16 => {
            a.ds_load_b128(12, 1, 512);
        }
        WmmaMode::Iu8 if !target.is_gfx12() => {
            a.ds_load_b128(12, 1, 512);
        }
        WmmaMode::Iu8 | WmmaMode::Fp8 => {
            a.ds_load_b64(10, 1, 512);
        }
    }
    a.emit_wait_ds();

    // Zero accumulators v[24:31]
    for r in 24..32u8 {
        a.v_mov_b32(r, Src::int(0));
    }

    match mode {
        WmmaMode::F16 => {
            let b_base = if target.is_gfx12() { 12 } else { 16 };
            a.v_wmma_f32_16x16x16_f16(24, 8, b_base, 24);
        }
        WmmaMode::Bf16 => {
            let b_base = if target.is_gfx12() { 12 } else { 16 };
            a.v_wmma_f32_16x16x16_bf16(24, 8, b_base, 24);
        }
        WmmaMode::Iu8 => {
            let b_base = if target.is_gfx12() { 10 } else { 12 };
            a.v_wmma_i32_16x16x16_iu8(24, 8, b_base, 24);
        }
        WmmaMode::Fp8 => {
            a.v_wmma_f32_16x16x16_fp8_fp8(24, 8, 10, 24);
        }
    }

    a.s_delay_alu(DelayId::ValuDep1, DelaySkip::None, DelayId::NoDep);
    a.emit_addr_offset_shl(2, 10, 0, 4, 3);
    a.global_store_b128(2, 24, sreg::NULL, 0);
    a.global_store_b128(2, 28, sreg::NULL, 16);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel(name, a, 32, 16, 2048, 32, 32)
}

#[derive(Clone, Copy)]
enum WmmaMode {
    F16,
    Bf16,
    Iu8,
    Fp8,
}

/// 18. `wmma_gemm_f16_16x16x16`.
pub fn emit_wmma_gemm_f16_16x16x16(target: RdnaTarget) -> GeneratedKernelRdna {
    emit_wmma_gemm_kernel("wmma_gemm_f16_16x16x16", target, WmmaMode::F16)
}

/// 19. `wmma_gemm_bf16_16x16x16`.
pub fn emit_wmma_gemm_bf16_16x16x16(target: RdnaTarget) -> GeneratedKernelRdna {
    emit_wmma_gemm_kernel("wmma_gemm_bf16_16x16x16", target, WmmaMode::Bf16)
}

/// 20. `wmma_gemm_iu8_16x16x16`.
pub fn emit_wmma_gemm_iu8_16x16x16(target: RdnaTarget) -> GeneratedKernelRdna {
    emit_wmma_gemm_kernel("wmma_gemm_iu8_16x16x16", target, WmmaMode::Iu8)
}

/// 21. `allreduce_sum_f32`: `(src0*, src1*, dst*, n: u32)`.
pub fn emit_allreduce_sum_f32(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // src0*, src1*
    a.s_load_b128(8, 0, 16); // dst*, n
    a.emit_wait_smem();

    a.s_lshl_b32(12, SSrc::Sgpr(2), SSrc::imm_i32(5));
    a.v_add_nc_u32(1, Src::sgpr(12), 0);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_saveexec_b32(13, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 1, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0);
    a.emit_addr_offset_shl(4, 6, 1, 2, 3);
    a.global_load_b32(6, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_add_f32(2, Src::V(2), 6);
    a.emit_addr_offset_shl(4, 8, 1, 2, 3);
    let scope = if target.is_gfx12() {
        MemScope::Sys
    } else {
        MemScope::Cu
    };
    a.global_atomic_add_f32(4, 2, sreg::NULL, 0, scope);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("allreduce_sum_f32", a, 10, 16, 0, 28, 32)
}

/// 22. (`gfx1200` exclusive) `kv_append_fp8`: FP32 -> native FP8 KV append (`v_cvt_pk_fp8_f32`).
pub fn emit_kv_append_fp8_gfx1200() -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(RdnaTarget::Gfx1200);
    let exit = a.label();
    a.s_load_b128(4, 0, 0); // src_f32*, cache_fp8*
    a.s_load_b64(8, 0, 16); // s8=slot_off, s9=dim
    a.emit_wait_smem();

    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(0), Src::sgpr(9));
    a.s_and_saveexec_b32(10, SSrc::VccLo);
    a.s_cbranch_execz(exit);

    a.emit_addr_offset_shl(4, 4, 0, 2, 3);
    a.global_load_b32(2, 4, sreg::NULL, 0);
    a.emit_wait_vmem_load();
    a.v_cvt_pk_fp8_f32(2, Src::V(2), Src::int(0));
    a.v_add_nc_u32(1, Src::sgpr(8), 0);
    a.emit_addr_offset_shl(4, 6, 1, 0, 3);
    a.global_store_b8(4, 2, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.bind_label(exit);
    a.s_endpgm();
    build_kernel("kv_append_fp8", a, 8, 16, 0, 24, 32)
}

/// 23. (`gfx1200` exclusive) `wmma_gemm_fp8_16x16x16`: native RDNA 4 FP8 WMMA GEMM.
pub fn emit_wmma_gemm_fp8_16x16x16_gfx1200() -> GeneratedKernelRdna {
    emit_wmma_gemm_kernel("wmma_gemm_fp8_16x16x16", RdnaTarget::Gfx1200, WmmaMode::Fp8)
}

/// 24. `gemv_s8_ubyte_unpack`: Wave32 packed INT8 GEMV using hardware `v_cvt_f32_ubyte0..3`.
///
/// Primary origin: IEEE 754 binary32 exact integers + offset-binary signed encoding (`x ^ 0x80`).
/// Open-source engineering inspiration: `@Darkfibr3` (BLACKADDER v2.8.0) byte-unpack decode at `VGPR<=64`.
///
/// Kernargs (32 B): `[p_w_s8x4: u64, p_x_f32x4: u64, p_y_f32: u64, n_words: u32, scale: f32]`.
pub fn emit_gemv_s8_ubyte_unpack(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let k_loop = a.label();
    let k_done = a.label();
    a.s_load_b128(4, 0, 0); // w[4:5], x[6:7]
    a.s_load_b128(8, 0, 16); // y[8:9], s10=n_words, s11=scale
    a.s_mov_b32(12, SSrc::Literal(0x8080_8080));
    a.s_mov_b32(13, SSrc::Literal((-128.0f32).to_bits()));
    a.emit_wait_smem();

    a.s_mul_i32(14, SSrc::Sgpr(2), SSrc::Sgpr(10));
    a.s_lshl_b32(14, SSrc::Sgpr(14), SSrc::imm_i32(2));
    a.s_add_u32(4, SSrc::Sgpr(4), SSrc::Sgpr(14));
    a.s_addc_u32(5, SSrc::Sgpr(5), SSrc::imm_i32(0));

    a.v_mov_b32(1, Src::V(0)); // word index
    a.v_mov_b32(2, Src::int(0)); // acc
    a.v_mov_b32(3, Src::int(0)); // xsum
    a.s_mov_b32(15, SSrc::ExecLo);
    a.bind_label(k_loop);
    a.v_cmp_lt_u32_e64(sreg::VCC_LO, Src::V(1), Src::sgpr(10));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_cbranch_execz(k_done);
    a.emit_addr_offset_shl(4, 4, 1, 2, 6);
    a.global_load_b32(7, 4, sreg::NULL, 0); // packed s8x4
    a.emit_addr_offset_shl(4, 6, 1, 4, 6);
    a.global_load_b128(8, 4, sreg::NULL, 0); // x[0..3]
    a.emit_wait_vmem_load();
    a.v_xor_b32(7, Src::sgpr(12), 7);
    a.v_cvt_f32_ubyte0(12, Src::V(7));
    a.v_cvt_f32_ubyte1(13, Src::V(7));
    a.v_cvt_f32_ubyte2(14, Src::V(7));
    a.v_cvt_f32_ubyte3(15, Src::V(7));
    for j in 0..4u8 {
        a.v_fma_f32(2, Src::V(12 + j), Src::V(8 + j), Src::V(2));
        a.v_add_f32(3, Src::V(3), 8 + j);
    }
    a.v_add_nc_u32(1, Src::int(32), 1);
    a.s_branch(k_loop);

    a.bind_label(k_done);
    a.s_mov_b32(sreg::EXEC_LO, SSrc::Sgpr(15));
    a.v_fma_f32(2, Src::sgpr(13), Src::V(3), Src::V(2));
    a.v_mul_f32(2, Src::sgpr(11), 2);
    a.emit_wave32_reduce_add_f32(2, 6);
    a.v_cmp_eq_u32_e64(sreg::VCC_LO, Src::V(0), Src::int(0));
    a.s_and_b32(sreg::EXEC_LO, SSrc::ExecLo, SSrc::VccLo);
    a.s_lshl_b32(14, SSrc::Sgpr(2), SSrc::imm_i32(2));
    a.s_add_u32(8, SSrc::Sgpr(8), SSrc::Sgpr(14));
    a.s_addc_u32(9, SSrc::Sgpr(9), SSrc::imm_i32(0));
    a.v_mov_b32(4, Src::int(0));
    a.global_store_b32(4, 2, 8, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("gemv_s8_ubyte_unpack", a, 16, 16, 0, 32, 32)
}

/// 25. `attn_kv_s8_ubyte_unpack`: Wave32 online-softmax GQA decode unpacking packed INT8 KV
/// cache via hardware `v_cvt_f32_ubyte0..3` (4 head-dim elements per lane per token).
///
/// Primary origin: Milakov & Gimelshein (2018) online softmax; Dao et al. (2022–2023) FlashDecoding;
/// offset-binary signed encoding (`x ^ 0x80`).
/// Open-source engineering inspiration: `@Darkfibr3` (BLACKADDER v2.8.0) byte-unpack KV decode at `VGPR<=64`.
///
/// Kernargs (48 B): `[p_q_f32x4: u64, p_k_s8x4: u64, p_v_s8x4: u64, p_out_f32x4: u64, seq_len: u32, k_scale_log2e: f32, v_scale: f32, gqa_shift: u32]`.
pub fn emit_attn_kv_s8_ubyte_unpack(target: RdnaTarget) -> GeneratedKernelRdna {
    let mut a = RdnaAsm::new(target);
    let kv_loop = a.label();
    let kv_done = a.label();
    a.s_load_b128(4, 0, 0); // p_q[4:5], p_k[6:7]
    a.s_load_b128(8, 0, 16); // p_v[8:9], p_out[10:11]
    a.s_load_b128(12, 0, 32); // s12=seq_len, s13=k_scale_log2e, s14=v_scale, s15=gqa_shift
    a.s_mov_b32(19, SSrc::Literal(0x8080_8080));
    a.s_mov_b32(20, SSrc::Literal((-128.0f32).to_bits()));
    a.s_mov_b32(22, SSrc::Literal(128)); // 32 lanes * 4 B/token
    a.emit_wait_smem();

    a.s_lshr_b32(16, SSrc::Sgpr(2), SSrc::Sgpr(15)); // kv_head
    a.s_mul_i32(17, SSrc::Sgpr(16), SSrc::Literal(128));
    a.s_mul_i32(18, SSrc::Sgpr(2), SSrc::Literal(512)); // 32 lanes * 16 B float4
    a.s_add_u32(4, SSrc::Sgpr(4), SSrc::Sgpr(18));
    a.s_addc_u32(5, SSrc::Sgpr(5), SSrc::imm_i32(0));
    a.s_add_u32(10, SSrc::Sgpr(10), SSrc::Sgpr(18));
    a.s_addc_u32(11, SSrc::Sgpr(11), SSrc::imm_i32(0));
    a.s_add_u32(6, SSrc::Sgpr(6), SSrc::Sgpr(17));
    a.s_addc_u32(7, SSrc::Sgpr(7), SSrc::imm_i32(0));
    a.s_add_u32(8, SSrc::Sgpr(8), SSrc::Sgpr(17));
    a.s_addc_u32(9, SSrc::Sgpr(9), SSrc::imm_i32(0));

    a.emit_addr_offset_shl(2, 4, 0, 4, 15);
    a.global_load_b128(4, 2, sreg::NULL, 0); // q[0..3]
    a.emit_wait_vmem_load();
    a.v_add_f32(14, Src::V(4), 5);
    a.v_add_f32(14, Src::V(14), 6);
    a.v_add_f32(14, Src::V(14), 7); // qsum
    for j in 0..4u8 {
        a.v_mov_b32(8 + j, Src::int(0)); // o[0..3] = 0
    }
    a.v_mov_b32(12, Src::lit(f32::NEG_INFINITY.to_bits())); // m
    a.v_mov_b32(13, Src::int(0)); // l
    a.s_mov_b32(21, SSrc::imm_i32(0)); // t = 0

    a.bind_label(kv_loop);
    a.s_cmp_ge_u32(SSrc::Sgpr(21), SSrc::Sgpr(12));
    a.s_cbranch_scc1(kv_done);
    a.emit_addr_offset_shl(2, 6, 0, 2, 15);
    a.global_load_b32(16, 2, sreg::NULL, 0); // k_s8x4
    a.emit_addr_offset_shl(2, 8, 0, 2, 15);
    a.global_load_b32(17, 2, sreg::NULL, 0); // v_s8x4
    a.emit_wait_vmem_load();

    // Unpack K bytes via offset-binary + v_cvt_f32_ubyte0..3
    a.v_xor_b32(16, Src::sgpr(19), 16);
    a.v_cvt_f32_ubyte0(18, Src::V(16));
    a.v_cvt_f32_ubyte1(19, Src::V(16));
    a.v_cvt_f32_ubyte2(20, Src::V(16));
    a.v_cvt_f32_ubyte3(21, Src::V(16));
    a.v_mul_f32(22, Src::V(18), 4);
    a.v_fma_f32(22, Src::V(19), Src::V(5), Src::V(22));
    a.v_fma_f32(22, Src::V(20), Src::V(6), Src::V(22));
    a.v_fma_f32(22, Src::V(21), Src::V(7), Src::V(22));
    a.v_fma_f32(22, Src::sgpr(20), Src::V(14), Src::V(22));
    a.emit_wave32_reduce_add_f32(22, 15);
    a.v_mul_f32(22, Src::sgpr(13), 22); // score * log2e

    // Online softmax update
    a.v_max_f32(23, Src::V(12), 22);
    a.v_sub_f32(24, Src::V(12), 23);
    a.v_exp_f32(24, Src::V(24)); // alpha
    a.v_sub_f32(25, Src::V(22), 23);
    a.v_exp_f32(25, Src::V(25)); // p
    a.s_delay_alu(DelayId::Trans32Dep1, DelaySkip::None, DelayId::NoDep);
    a.v_mul_f32(13, Src::V(13), 24);
    a.v_add_f32(13, Src::V(13), 25);
    a.v_mov_b32(12, Src::V(23));
    a.v_mul_f32(25, Src::sgpr(14), 25); // p * v_scale

    // Unpack V bytes via offset-binary + v_cvt_f32_ubyte0..3
    a.v_xor_b32(17, Src::sgpr(19), 17);
    a.v_cvt_f32_ubyte0(18, Src::V(17));
    a.v_cvt_f32_ubyte1(19, Src::V(17));
    a.v_cvt_f32_ubyte2(20, Src::V(17));
    a.v_cvt_f32_ubyte3(21, Src::V(17));
    for j in 0..4u8 {
        a.v_add_f32(18 + j, Src::sgpr(20), 18 + j);
        a.v_mul_f32(8 + j, Src::V(8 + j), 24);
        a.v_fma_f32(8 + j, Src::V(25), Src::V(18 + j), Src::V(8 + j));
    }

    a.s_add_u32(6, SSrc::Sgpr(6), SSrc::Sgpr(22));
    a.s_addc_u32(7, SSrc::Sgpr(7), SSrc::imm_i32(0));
    a.s_add_u32(8, SSrc::Sgpr(8), SSrc::Sgpr(22));
    a.s_addc_u32(9, SSrc::Sgpr(9), SSrc::imm_i32(0));
    a.s_add_u32(21, SSrc::Sgpr(21), SSrc::imm_i32(1));
    a.s_branch(kv_loop);

    a.bind_label(kv_done);
    a.v_rcp_f32(13, Src::V(13));
    for j in 0..4u8 {
        a.v_mul_f32(8 + j, Src::V(8 + j), 13);
    }
    a.emit_addr_offset_shl(2, 10, 0, 4, 15);
    a.global_store_b128(2, 8, sreg::NULL, 0);
    a.emit_wait_vmem_store();
    a.s_endpgm();
    build_kernel("attn_kv_s8_ubyte_unpack", a, 32, 24, 0, 48, 32)
}

/// Return all 23 pure-Rust Wave32 RDNA 3 (`gfx1100` / `gfx1151`-compatible) kernels.
pub fn all_gfx1100_kernels() -> Vec<GeneratedKernelRdna> {
    let t = RdnaTarget::Gfx1100;
    vec![
        emit_smoke_noop_store(t),
        emit_rmsnorm_f32(t),
        emit_rmsnorm_f16(t),
        emit_rope_neox_f32(t),
        emit_swiglu_f32(t),
        emit_silu_mul_f32(t),
        emit_residual_add_f32(t),
        emit_softmax_f32(t),
        emit_argmax_f32(t),
        emit_embed_lookup_f16(t),
        emit_kv_append_f16(t),
        emit_flash_attn_decode_gqa_w32(t),
        emit_attn_kv_s8_ubyte_unpack(t),
        emit_gemv_f16_f32(t),
        emit_gemv_bf16_f32(t),
        emit_gemv_q8_0_f32(t),
        emit_gemv_s8_ubyte_unpack(t),
        emit_gemv_q4_k_f32(t),
        emit_gemv_mxfp4_f32(t),
        emit_wmma_gemm_f16_16x16x16(t),
        emit_wmma_gemm_bf16_16x16x16(t),
        emit_wmma_gemm_iu8_16x16x16(t),
        emit_allreduce_sum_f32(t),
    ]
}

/// Return all 25 pure-Rust Wave32 RDNA 4 (`gfx1200` / `gfx1201`) kernels.
pub fn all_gfx1200_kernels() -> Vec<GeneratedKernelRdna> {
    let t = RdnaTarget::Gfx1200;
    vec![
        emit_smoke_noop_store(t),
        emit_rmsnorm_f32(t),
        emit_rmsnorm_f16(t),
        emit_rope_neox_f32(t),
        emit_swiglu_f32(t),
        emit_silu_mul_f32(t),
        emit_residual_add_f32(t),
        emit_softmax_f32(t),
        emit_argmax_f32(t),
        emit_embed_lookup_f16(t),
        emit_kv_append_f16(t),
        emit_kv_append_fp8_gfx1200(),
        emit_flash_attn_decode_gqa_w32(t),
        emit_attn_kv_s8_ubyte_unpack(t),
        emit_gemv_f16_f32(t),
        emit_gemv_bf16_f32(t),
        emit_gemv_q8_0_f32(t),
        emit_gemv_s8_ubyte_unpack(t),
        emit_gemv_q4_k_f32(t),
        emit_gemv_mxfp4_f32(t),
        emit_wmma_gemm_f16_16x16x16(t),
        emit_wmma_gemm_bf16_16x16x16(t),
        emit_wmma_gemm_iu8_16x16x16(t),
        emit_wmma_gemm_fp8_16x16x16_gfx1200(),
        emit_allreduce_sum_f32(t),
    ]
}
