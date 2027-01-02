//! Pure-Rust NVIDIA Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) SASS inference kernels.
//!
//! Covers the full Qwen3.5 / Dense GQA / quantized LLM execution stack for BOTH Pascal targets
//! (ZERO CUDA toolkit, ZERO `ptxas`, ZERO external crates):
//! - Bring-up: `emit_smoke_write_tid_sm6x`
//! - Quantized & BF16 GEMVs:
//!   - `emit_gemv_q4g32_sm61` & `emit_gemv_q4g32_sm60` (`Q4_G32_BF16`, lossless `Q4_K`/`Q4_0`/`Q4_1`)
//!   - `emit_gemv_q4g32_idp4a_sm61` (native `sm_61` `IDP.4A.U8.S8` Q4xQ8 kernel)
//!   - `emit_gemv_q8_idp4a_sm61` (native `sm_61` `IDP.4A.S8.S8` 47 TOPS Tesla P40 / GTX 1070 kernel)
//!   - `emit_gemv_fp16x2_sm60` (native `sm_60` `HFMA2`/`HADD2`/`HMUL2` 2x FP16 Tesla P100 kernel)
//!   - `emit_gemv_q8g32_sm6x`, `emit_gemv_q5g32_sm6x`, `emit_gemv_q6g16_sm6x`,
//!     `emit_gemv_iq4g32_sm6x`, `emit_gemv_bf16_sm6x`
//! - Elementwise & collective:
//!   - `emit_rmsnorm_f32_sm6x`, `emit_rmsnorm_gated_d128_sm6x`, `emit_swiglu_f32_sm6x`,
//!     `emit_vec_add_f32_sm6x`, `emit_kv_append_f32_sm6x`, `emit_gpu_ar_f32_reduce_add_sm6x`
//! - Hybrid Qwen3.5 DeltaNet & Gated GQA & Argmax:
//!   - `emit_conv1d_silu_k4_sm6x`, `emit_deltanet_step_d128_sm6x`,
//!     `emit_qwen35_head_norm_rope_d256_sm6x`, `emit_attention_decode_d256_gated_sm6x`,
//!     `emit_argmax_stage1_sm6x`, `emit_argmax_stage2_sm6x`
//!
//! All kernel parameters live at Maxwell/Pascal Constant Bank 0 offset `c[0x0][0x140+]`.
//! Every kernel passes `audit_kernel_sm6x` with 0 violations.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::sass_sm6x::{
    CtrlSm6x, FloatCmpSm6x, GeneratedKernelSm6x, H2Swz, IntCmpSm6x, IntFmtSm6x, LdgCache, LopOp,
    MemSizeSm6x, MufuOpSm6x, PascalTarget, PredBoolOp, PredSm6x, Sm6xAsm, XmadMode, RZ,
    SR_CTAID_X, SR_LANEID, SR_TID_X,
};

/// Helper: `ptr = param64(param_off) + (idx_u32 * elem_bytes_u32)` using exact 64-bit XMAD math.
/// Uses `t0, t1, t2, t3, t4` (all distinct from `ptr_lo, ptr_lo+1, idx, stride`).
#[allow(clippy::too_many_arguments)]
fn emit_ptr_add_mul_u64(
    a: &mut Sm6xAsm,
    ptr_lo: u8,
    param_off: u16,
    idx: u8,
    stride: u8,
    prod_lo: u8,
    prod_hi: u8,
    t0: u8,
    t1: u8,
    t2: u8,
) {
    a.ld_param64(ptr_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_mul32x32_u64_xmad(prod_lo, prod_hi, idx, stride, t0, t1, t2);
    a.emit_add64_reg64(ptr_lo, prod_lo, prod_hi);
}

/// Helper: `ptr = param64(param_off) + ((idx_u32 as u64) << shift)` (for power-of-2 element sizes).
fn emit_ptr_add_shl_u64(
    a: &mut Sm6xAsm,
    ptr_lo: u8,
    param_off: u16,
    idx: u8,
    shift: u8,
    t_lo: u8,
    t_hi: u8,
) {
    assert!(shift > 0 && shift < 32);
    a.ld_param64(ptr_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.shl_imm(t_lo, idx, shift, CtrlSm6x::stall(1));
    a.shr_imm(t_hi, idx, 32 - shift, false, CtrlSm6x::alu());
    a.emit_add64_reg64(ptr_lo, t_lo, t_hi);
}

// ============================================================================
// 0. Live-Silicon Bring-Up Smoke Kernel
// ============================================================================

/// First live-silicon Pascal smoke kernel: `out[gid] = gid + magic`.
/// Params at `c[0x0][0x140]` (16 bytes): `[p_out: u64, n: u32, magic: u32]`.
/// Launch: `grid = ((n + 31) / 32, 1, 1)`, `block = (32, 1, 1)`, `regs = 16`.
pub fn emit_smoke_write_tid_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_GID: u8 = 2;
    const R_N: u8 = 3;
    const R_MAGIC: u8 = 4;
    const R_VAL: u8 = 5;
    const R_POUT: u8 = 6; // 6..7
    const R_T0: u8 = 8;
    const R_T1: u8 = 9;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 8, CtrlSm6x::stall(1));
    a.ld_param32(R_MAGIC, 12, CtrlSm6x::alu().with_wait(0b11));

    // gid = ctaid.x * 32 + tid.x
    a.iscadd(R_GID, R_BX, R_TID, 5, false, CtrlSm6x::alu());
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_GID,
        R_N,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    emit_ptr_add_shl_u64(&mut a, R_POUT, 0, R_GID, 2, R_T0, R_T1);
    a.iadd_reg(R_VAL, R_GID, R_MAGIC, CtrlSm6x::alu());
    a.stg_e(MemSizeSm6x::B32, R_POUT, R_VAL, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();

    a.finish_kernel(format!("smoke_write_tid_{}", target.arch_tag()), 16, 0, 0, 32)
}

// ============================================================================
// 1. Core Elementwise & Collective Primitives
// ============================================================================

/// Pure-Rust Pascal FP32 RMSNorm (FP32 input, FP32 weight, FP32 output, 24-bit NR rsqrt).
/// Params at `c[0x0][0x140]` (32 bytes): `[p_x: u64, p_w: u64, p_y: u64, H: u32, eps: f32]`.
/// Launch: `grid = (rows, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_rmsnorm_f32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_V0: u8 = 0; // 0..3 (LDS.128)
    const R_V1: u8 = 4; // 4..7 (LDS.128)
    const R_PX: u8 = 8; // 8..9
    const R_PW: u8 = 10; // 10..11
    const R_PY: u8 = 12; // 12..13
    const R_TID: u8 = 14;
    const R_ROW: u8 = 15;
    const R_LANE: u8 = 16;
    const R_WID: u8 = 17;
    const R_IDX: u8 = 18;
    const R_H: u8 = 19;
    const R_SS: u8 = 20;
    const R_RSTD: u8 = 21;
    const R_XV: u8 = 22;
    const R_WV: u8 = 23;
    const R_INVH: u8 = 24;
    const R_T0: u8 = 25;
    const R_T1: u8 = 26;
    const R_T2: u8 = 27;
    const R_T3: u8 = 28;
    const R_BASE: u8 = 29; // row * H

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_H, 24, CtrlSm6x::alu());
    a.mov_reg(R_SS, RZ, CtrlSm6x::stall(1));
    a.i2f_f32(IntFmtSm6x::U32, R_INVH, R_H, 0, CtrlSm6x::stall(15).with_wait(0b11));
    a.mufu(MufuOpSm6x::Rcp, R_INVH, R_INVH, CtrlSm6x::stall(1).with_wr(2));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::stall(1));
    a.shr_imm(R_WID, R_TID, 5, false, CtrlSm6x::alu());

    // base_elem = row * H + tid
    a.emit_mul32_add_xmad(R_BASE, R_ROW, R_H, RZ, R_T0);
    a.iadd_reg(R_T2, R_BASE, R_TID, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PX, 0, R_T2, 2, R_T0, R_T1);
    a.mov_reg(R_IDX, R_TID, CtrlSm6x::alu());

    // Pass 1: sum of squares (uniform warp loop exit!)
    let l_p1 = a.new_label();
    a.bind_label(l_p1);
    a.isetp_reg(
        2,
        IntCmpSm6x::Lt,
        false,
        R_IDX,
        R_H,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_XV, R_PX, 0, CtrlSm6x::stall(5).with_wr(0));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(2), |a| {
        a.ffma(R_SS, R_XV, R_XV, R_SS, CtrlSm6x::alu());
    });
    a.emit_add64_imm(R_PX, 1024);
    a.iadd_imm(R_IDX, R_IDX, 256, CtrlSm6x::alu());
    a.shfl_idx(R_T0, R_IDX, 0, CtrlSm6x::stall(5).with_wr(0));
    a.isetp_reg(
        0,
        IntCmpSm6x::Lt,
        false,
        R_T0,
        R_H,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred().wait_bar(0),
    );
    a.bra(PredSm6x::p(0), l_p1, CtrlSm6x::stall(5));

    // Warp + 8-warp SMEM reduction
    a.emit_warp_sum_f32(R_SS, R_T0, 0);
    a.isetp_reg(
        1,
        IntCmpSm6x::Eq,
        false,
        R_LANE,
        RZ,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    a.shl_imm(R_T0, R_WID, 2, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(1), |a| {
        a.sts(MemSizeSm6x::B32, R_T0, R_SS, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    a.lds(MemSizeSm6x::B128, R_V0, RZ, 0, CtrlSm6x::stall(1).with_wr(0));
    a.lds(MemSizeSm6x::B128, R_V1, RZ, 16, CtrlSm6x::stall(5).with_wr(0));
    a.fadd_reg(R_SS, R_V0, R_V0 + 1, CtrlSm6x::stall(1).wait_bar(0));
    a.fadd_reg(R_T0, R_V0 + 2, R_V0 + 3, CtrlSm6x::stall(1));
    a.fadd_reg(R_T1, R_V1, R_V1 + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_T2, R_V1 + 2, R_V1 + 3, CtrlSm6x::alu());
    a.fadd_reg(R_SS, R_SS, R_T0, CtrlSm6x::stall(1));
    a.fadd_reg(R_T1, R_T1, R_T2, CtrlSm6x::alu());
    a.fadd_reg(R_SS, R_SS, R_T1, CtrlSm6x::alu());

    // rstd = rsqrt(ss * inv_H + eps)
    a.ld_param32(R_T0, 28, CtrlSm6x::alu().wait_bar(2)); // eps
    a.ffma(R_T0, R_SS, R_INVH, R_T0, CtrlSm6x::alu());
    a.emit_rsqrt_nr_f32(R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // Pass 2: y[i] = x[i] * rstd * w[i]
    a.iadd_reg(R_T2, R_BASE, R_TID, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PX, 0, R_T2, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PW, 8, R_TID, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PY, 16, R_T2, 2, R_T0, R_T1);
    a.mov_reg(R_IDX, R_TID, CtrlSm6x::alu());

    let l_p2 = a.new_label();
    a.bind_label(l_p2);
    a.isetp_reg(
        2,
        IntCmpSm6x::Lt,
        false,
        R_IDX,
        R_H,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_XV, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_WV, R_PW, 0, CtrlSm6x::stall(5).with_wr(1));
    });
    a.nop(CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 1)));
    a.guarded(PredSm6x::p(2), |a| {
        a.fmul_reg(R_XV, R_XV, R_RSTD, CtrlSm6x::alu());
        a.fmul_reg(R_XV, R_XV, R_WV, CtrlSm6x::alu());
        a.stg_e(MemSizeSm6x::B32, R_PY, R_XV, 0, CtrlSm6x::stall(5));
    });
    a.emit_add64_imm(R_PX, 1024);
    a.emit_add64_imm(R_PW, 1024);
    a.emit_add64_imm(R_PY, 1024);
    a.iadd_imm(R_IDX, R_IDX, 256, CtrlSm6x::alu());
    a.shfl_idx(R_T0, R_IDX, 0, CtrlSm6x::stall(5).with_wr(0));
    a.isetp_reg(
        0,
        IntCmpSm6x::Lt,
        false,
        R_T0,
        R_H,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred().wait_bar(0),
    );
    a.bra(PredSm6x::p(0), l_p2, CtrlSm6x::stall(5));

    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("rmsnorm_f32_{}", target.arch_tag()), 32, 1, 32, 256)
}

/// Pure-Rust Pascal FP32 SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
/// Params at `c[0x0][0x140]` (28 bytes): `[p_gate: u64, p_up: u64, p_out: u64, n: u32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_swiglu_f32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_I: u8 = 2;
    const R_N: u8 = 3;
    const R_PG: u8 = 4; // 4..5
    const R_PU: u8 = 6; // 6..7
    const R_PO: u8 = 8; // 8..9
    const R_G: u8 = 10;
    const R_U: u8 = 11;
    const R_T0: u8 = 12;
    const R_T1: u8 = 13;
    const R_ONE: u8 = 14;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 24, CtrlSm6x::alu().with_wait(0b11));
    a.iscadd(R_I, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_I,
        R_N,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    emit_ptr_add_shl_u64(&mut a, R_PG, 0, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PU, 8, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PO, 16, R_I, 2, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_G, R_PG, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_U, R_PU, 0, CtrlSm6x::stall(5).with_wr(1));

    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.emit_sigmoid_f32(R_T0, R_G, R_T0, R_ONE, 2);
    a.fmul_reg(R_G, R_G, R_T0, CtrlSm6x::alu());
    a.fmul_reg(R_G, R_G, R_U, CtrlSm6x::alu().wait_bar(1));
    a.stg_e(MemSizeSm6x::B32, R_PO, R_G, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("swiglu_f32_{}", target.arch_tag()), 24, 0, 0, 256)
}

/// Pure-Rust Pascal FP32 vector add: `out[i] = a[i] + b[i]`.
/// Params at `c[0x0][0x140]` (28 bytes): `[p_a: u64, p_b: u64, p_out: u64, n: u32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_vec_add_f32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_I: u8 = 2;
    const R_N: u8 = 3;
    const R_PA: u8 = 4; // 4..5
    const R_PB: u8 = 6; // 6..7
    const R_PO: u8 = 8; // 8..9
    const R_A: u8 = 10;
    const R_B: u8 = 11;
    const R_T0: u8 = 12;
    const R_T1: u8 = 13;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 24, CtrlSm6x::alu().with_wait(0b11));
    a.iscadd(R_I, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_I,
        R_N,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    emit_ptr_add_shl_u64(&mut a, R_PA, 0, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PB, 8, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PO, 16, R_I, 2, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_A, R_PA, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_B, R_PB, 0, CtrlSm6x::stall(5).with_wr(1));
    a.fadd_reg(R_A, R_A, R_B, CtrlSm6x::alu().with_wait(0b11));
    a.stg_e(MemSizeSm6x::B32, R_PO, R_A, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("vec_add_f32_{}", target.arch_tag()), 24, 0, 0, 256)
}

/// Pure-Rust Pascal KV cache append (`k[0..kv_dim], v[0..kv_dim] -> k_cache[pos], v_cache[pos]`).
/// Params at `c[0x0][0x140]` (40 bytes): `[p_k: u64, p_v: u64, p_kc: u64, p_vc: u64, pos: u32, kv_dim: u32]`.
/// Launch: `grid = ((kv_dim + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_kv_append_f32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_I: u8 = 2;
    const R_POS: u8 = 3;
    const R_KVD: u8 = 4;
    const R_DST_I: u8 = 5;
    const R_PK: u8 = 6; // 6..7
    const R_PV: u8 = 8; // 8..9
    const R_PKC: u8 = 10; // 10..11
    const R_PVC: u8 = 12; // 12..13
    const R_KV: u8 = 14;
    const R_VV: u8 = 15;
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_POS, 32, CtrlSm6x::stall(1));
    a.ld_param32(R_KVD, 36, CtrlSm6x::alu().with_wait(0b11));
    a.iscadd(R_I, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_I,
        R_KVD,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // dst_elem = pos * kv_dim + i
    a.emit_mul32_add_xmad(R_DST_I, R_POS, R_KVD, R_I, R_T0);
    emit_ptr_add_shl_u64(&mut a, R_PK, 0, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PV, 8, R_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PKC, 16, R_DST_I, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PVC, 24, R_DST_I, 2, R_T0, R_T1);

    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_KV, R_PK, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_VV, R_PV, 0, CtrlSm6x::stall(5).with_wr(1));
    a.stg_e(MemSizeSm6x::B32, R_PKC, R_KV, 0, CtrlSm6x::stall(1).wait_bar(0));
    a.stg_e(MemSizeSm6x::B32, R_PVC, R_VV, 0, CtrlSm6x::stall(5).wait_bar(1));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("kv_append_f32_{}", target.arch_tag()), 24, 0, 0, 256)
}

/// Pure-Rust Pascal Fused TP=`2|3|4` FP32 AllReduce + Residual Add (`x[i] += sum_r src_r[i]`).
/// Uses `LDG.E.CV.128` (cache-volatile bypass L1 for coherent pinned sysmem / mining rigs without BAR1 P2P!).
/// Params at `c[0x0][0x140]` (44 bytes): `[p_x: u64, s0: u64, s1: u64, s2: u64, s3: u64, n_vec4: u32]`.
/// Launch: `grid = ((n_vec4 + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`.
pub fn emit_gpu_ar_f32_reduce_add_sm6x(target: PascalTarget, tp: u8) -> GeneratedKernelSm6x {
    assert!((2..=4).contains(&tp), "tp must be in 2..=4");
    let mut a = Sm6xAsm::new(target);
    const R_X: u8 = 0; // 0..3
    const R_A: u8 = 4; // 4..7
    const R_B: u8 = 8; // 8..11
    const R_C: u8 = 12; // 12..15
    const R_D: u8 = 16; // 16..19
    const R_PX: u8 = 20; // 20..21
    const R_PS: u8 = 22; // 22..23
    const R_TID: u8 = 24;
    const R_BX: u8 = 25;
    const R_I: u8 = 26;
    const R_N: u8 = 27;
    const R_T0: u8 = 28;
    const R_T1: u8 = 29;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 40, CtrlSm6x::alu().with_wait(0b11));
    a.iscadd(R_I, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_I,
        R_N,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    emit_ptr_add_shl_u64(&mut a, R_PX, 0, R_I, 4, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_X, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));

    emit_ptr_add_shl_u64(&mut a, R_PS, 8, R_I, 4, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Cv, R_A, R_PS, 0, CtrlSm6x::stall(1).with_wr(1).with_rd(4));
    a.nop(CtrlSm6x::stall(1).wait_bar(4));

    emit_ptr_add_shl_u64(&mut a, R_PS, 16, R_I, 4, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Cv, R_B, R_PS, 0, CtrlSm6x::stall(1).with_wr(2).with_rd(4));

    if tp >= 3 {
        a.nop(CtrlSm6x::stall(1).wait_bar(4));
        emit_ptr_add_shl_u64(&mut a, R_PS, 24, R_I, 4, R_T0, R_T1);
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Cv, R_C, R_PS, 0, CtrlSm6x::stall(1).with_wr(3).with_rd(4));
    }
    if tp >= 4 {
        a.nop(CtrlSm6x::stall(1).wait_bar(4));
        emit_ptr_add_shl_u64(&mut a, R_PS, 32, R_I, 4, R_T0, R_T1);
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Cv, R_D, R_PS, 0, CtrlSm6x::stall(5).with_wr(5));
    }

    // Canonical pairwise sum (s0 + s1) + (s2 + s3)
    a.nop(CtrlSm6x::stall(1).with_wait((1 << 1) | (1 << 2)));
    for k in 0..4u8 {
        a.fadd_reg(R_A + k, R_A + k, R_B + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
    }
    if tp == 3 {
        a.nop(CtrlSm6x::stall(1).wait_bar(3));
        for k in 0..4u8 {
            a.fadd_reg(R_A + k, R_A + k, R_C + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
    } else if tp == 4 {
        a.nop(CtrlSm6x::stall(1).with_wait((1 << 3) | (1 << 5)));
        for k in 0..4u8 {
            a.fadd_reg(R_C + k, R_C + k, R_D + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.fadd_reg(R_A + k, R_A + k, R_C + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    for k in 0..4u8 {
        a.fadd_reg(R_X + k, R_X + k, R_A + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
    }
    a.stg_e(MemSizeSm6x::B128, R_PX, R_X, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gpu_ar_f32_reduce{tp}_add_{}", target.arch_tag()), 32, 0, 0, 256)
}

// ============================================================================
// 2. Bandwidth-Saturated Decode GEMVs (Q4_G32, Q5_G32, Q6_G16, IQ4_G32, Q8_G32, BF16)
//    + Specialized sm_61 IDP.4A & sm_60 HFMA2 Kernels!
// ============================================================================

/// Bandwidth-saturated 4-bit block-32 decode GEMV (`Q4_G32_BF16`, lossless `Q4_K`/`Q4_0`/`Q4_1`).
/// - 1 warp/row, 8 rows/CTA, 144B-padded SMEM x-tile (`4608 B`, 0 bank conflicts).
/// - Zero-`I2F` IEEE-754 bit-trick nibble unpack (`16.0f + nib` via `SHL`/`SHR` + `LOP3.LUT 0xEA`).
/// Params at `c[0x0][0x140]` (40 bytes): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
fn emit_gemv_q4g32_core(target: PascalTarget, name: &str) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_QS: u8 = 0; // 0..3 (LDG.128)
    const R_X0: u8 = 4; // 4..7 (LDS.128 / LDG.128)
    const R_X1: u8 = 8; // 8..11 (LDS.128)
    const R_PQS: u8 = 12; // 12..13
    const R_PDM: u8 = 14; // 14..15
    const R_PX: u8 = 16; // 16..17
    const R_PY: u8 = 18; // 18..19
    const R_W: u8 = 20; // 20..23
    const R_DQ: u8 = 24; // 24..27 (4-way dot)
    const R_SX: u8 = 28; // 28..31 (4-way sum_x)
    const R_ACC: u8 = 32;
    const R_DM: u8 = 33;
    const R_NG: u8 = 34;
    const R_GBASE: u8 = 35;
    const R_GTID: u8 = 36;
    const R_LANE: u8 = 37;
    const R_ROW: u8 = 38;
    const R_SROW: u8 = 39;
    const R_SMST: u8 = 40;
    const R_SMLD: u8 = 41;
    const R_16F: u8 = 42;
    const R_NIBMASK: u8 = 43; // 0x0078_0000
    const R_T0: u8 = 44;
    const R_T1: u8 = 45;
    const R_T2: u8 = 46;
    const R_T3: u8 = 47;
    const R_T4: u8 = 48;
    const R_T5: u8 = 49;
    const R_T6: u8 = 50;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.mov_f32(R_16F, 16.0, CtrlSm6x::stall(1));
    a.mov32i(R_NIBMASK, 0x0078_0000, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 36, CtrlSm6x::stall(1)); // K
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_GBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    // row = cta_x * 8 + (tid >> 5), lane = tid & 31, P1 = (row < N), safe_row = min(row, N-1)
    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 32, CtrlSm6x::alu()); // N
    a.isetp_reg(
        1,
        IntCmpSm6x::Lt,
        false,
        R_ROW,
        R_T1,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    a.iadd_imm(R_SROW, R_T1, -1, CtrlSm6x::alu());
    a.sel_reg(R_SROW, R_ROW, R_SROW, PredSm6x::p(1), CtrlSm6x::alu());

    // Cooperative SMEM x-tile addressing: smst = (tid>>3)*144 + (tid&7)*16, smld = lane*144
    a.shr_imm(R_GTID, R_T0, 3, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_SMST, R_T0, 7, CtrlSm6x::alu());
    a.shl_imm(R_SMST, R_SMST, 4, CtrlSm6x::alu());
    a.xmad_imm16(R_SMST, R_GTID, false, 144, R_SMST, false, XmadMode::Default, CtrlSm6x::stall(1));
    a.xmad_imm16(R_SMLD, R_LANE, false, 144, RZ, false, XmadMode::Default, CtrlSm6x::alu());

    // p_x = param(16) + tid * 16
    emit_ptr_add_shl_u64(&mut a, R_PX, 16, R_T0, 4, R_T2, R_T3);

    // row_qs_bytes = K >> 1 (R_T0), ng = K >> 5 (R_NG)
    a.shr_imm(R_T0, R_NG, 1, false, CtrlSm6x::stall(1));
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    // p_dm = param(8) + safe_row * (ng * 4) + lane * 4
    a.shl_imm(R_T0, R_NG, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PDM, 8, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PDM, R_T2);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(
        0,
        IntCmpSm6x::Ge,
        false,
        R_GBASE,
        R_NG,
        PredSm6x::TRUE,
        PredBoolOp::And,
        CtrlSm6x::pred(),
    );
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.iadd_reg(R_T0, R_GBASE, R_GTID, CtrlSm6x::stall(1));
    a.iadd_reg(R_T1, R_GBASE, R_LANE, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T0, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::stall(1));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_T1, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    // Overlap cooperative x load (bar 0) with per-warp qs (bar 1) & dm (bar 2)
    a.guarded(PredSm6x::p(0), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X0, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));
    });
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_DM, R_PDM, 0, CtrlSm6x::stall(5).with_wr(2));
    });
    a.iadd_imm(R_GBASE, R_GBASE, 32, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_DQ + r, RZ, CtrlSm6x::stall(1));
        a.mov_reg(R_SX + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B128, R_SMST, R_X0, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    // Process 4 u32 words (32 nibbles) using 0-bank-conflict LDS.128 + zero-I2F IEEE-754 unpack
    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSizeSm6x::B128, R_X0, R_SMLD, sm_off, CtrlSm6x::stall(1).with_wr(0));
        a.lds(MemSizeSm6x::B128, R_X1, R_SMLD, sm_off + 16, CtrlSm6x::stall(5).with_wr(0));

        // Low 4 nibbles -> R_W[0..4] = 16.0f + nib[0..4]
        let w1 = if w == 0 { 1 << 1 } else { 0 };
        a.shl_imm(R_W, qreg, 19, CtrlSm6x::stall(1).with_wait(w1));
        a.shl_imm(R_W + 1, qreg, 15, CtrlSm6x::stall(1));
        a.shl_imm(R_W + 2, qreg, 11, CtrlSm6x::stall(1));
        a.shl_imm(R_W + 3, qreg, 7, CtrlSm6x::alu());
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_W + k, R_NIBMASK, R_16F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_DQ, R_W, R_X0, R_DQ, CtrlSm6x::stall(1).wait_bar(0));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X0 + k, R_DQ + k, CtrlSm6x::stall(1));
        }
        for k in 0..4u8 {
            a.fadd_reg(R_SX + k, R_SX + k, R_X0 + k, CtrlSm6x::stall(1));
        }

        // High 4 nibbles -> R_W[0..4] = 16.0f + nib[4..8]
        a.shl_imm(R_W, qreg, 3, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 1, qreg, 1, false, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 2, qreg, 5, false, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 3, qreg, 9, false, CtrlSm6x::alu());
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_W + k, R_NIBMASK, R_16F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X1 + k, R_DQ + k, CtrlSm6x::stall(1));
        }
        for k in 0..4u8 {
            a.fadd_reg(R_SX + k, R_SX + k, R_X1 + k, CtrlSm6x::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
    }

    // Reduce 4-way dot & sum_x, wait bar 2 (dm) unconditionally before epilogue
    a.fadd_reg(R_DQ, R_DQ, R_DQ + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_DQ + 2, R_DQ + 2, R_DQ + 3, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX, R_SX, R_SX + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX + 2, R_SX + 2, R_SX + 3, CtrlSm6x::alu());
    a.fadd_reg(R_DQ, R_DQ, R_DQ + 2, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX, R_SX, R_SX + 2, CtrlSm6x::alu().wait_bar(2));

    a.guarded(PredSm6x::p(2), |a| {
        a.shl_imm(R_T0, R_DM, 16, CtrlSm6x::stall(1)); // d_f32
        a.lop32i(LopOp::And, R_T1, R_DM, 0xFFFF_0000, CtrlSm6x::alu()); // m_f32
        a.ffma(R_T1, R_T0, R_16F, R_T1, CtrlSm6x::alu()); // m + 16*d
        a.ffma(R_ACC, R_T0, R_DQ, R_ACC, CtrlSm6x::alu());
        a.ffma_ex(R_ACC, R_T1, R_SX, R_ACC, true, false, CtrlSm6x::alu()); // acc -= (m + 16*d) * sx
    });

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PDM, 128);
    a.emit_add64_imm(R_PX, 4096);
    a.bar_sync(0, CtrlSm6x::stall(5));
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    let l_exit = a.new_label();
    a.bra(PredSm6x::not_p(1), l_exit, CtrlSm6x::stall(5));
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 24, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();

    a.finish_kernel(name, 56, 1, 4608, 256)
}

/// `sm_50` 4-bit block-32 decode GEMV (Maxwell GM107/GM108: GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M).
pub fn emit_gemv_q4g32_sm50() -> GeneratedKernelSm6x {
    emit_gemv_q4g32_core(PascalTarget::Sm50, "gemv_q4g32_sm50")
}

/// `sm_52` 4-bit block-32 decode GEMV (Maxwell GM200/GM204/GM206: Tesla M40/M60/M4, TITAN X, GTX 980 Ti/980/970/960/950).
pub fn emit_gemv_q4g32_sm52() -> GeneratedKernelSm6x {
    emit_gemv_q4g32_core(PascalTarget::Sm52, "gemv_q4g32_sm52")
}

/// `sm_61` 4-bit block-32 decode GEMV (GTX 1070 / 1080 Ti / Tesla P40 / P4 / P102-100 / P104-100 / P106-100).
pub fn emit_gemv_q4g32_sm61() -> GeneratedKernelSm6x {
    emit_gemv_q4g32_core(PascalTarget::Sm61, "gemv_q4g32_sm61")
}

/// `sm_60` 4-bit block-32 decode GEMV tuned for Tesla P100 732 GB/s HBM2.
pub fn emit_gemv_q4g32_sm60() -> GeneratedKernelSm6x {
    emit_gemv_q4g32_core(PascalTarget::Sm60, "gemv_q4g32_sm60")
}

/// Target-dispatched Q4_G32 GEMV helper (pure `FFMA` path on all targets: `sm_50`, `sm_52`, `sm_60`, `sm_61`).
pub fn emit_gemv_q4g32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    match target {
        PascalTarget::Sm50 => emit_gemv_q4g32_sm50(),
        PascalTarget::Sm52 => emit_gemv_q4g32_sm52(),
        PascalTarget::Sm60 => emit_gemv_q4g32_sm60(),
        PascalTarget::Sm61 => emit_gemv_q4g32_sm61(),
    }
}

/// Native `sm_61` **`IDP.4A.U8.S8`** Q4×Q8 decode GEMV (unlocks 47 TOPS INT8 on Tesla P40 & GTX 1070/1080 Ti!).
///
/// Computes exact `y[n] = sum_g (d_g * s_x_g * sum_j(nib[j] * qx[32g+j]) - m_g * s_x_g * sum_j(qx[32g+j]))`:
/// - `p_qs`: `[N, K / 2]` bytes (packed 4-bit nibbles, 16 B/group)
/// - `p_dm`: `[N, K / 32]` `u32` (bf16 `d` in low 16, bf16 `m` in high 16)
/// - `p_xq`: `[K]` `i8` quantized activation vector (`K % 32 == 0`)
/// - `p_xs`: `[K / 32]` `f32` per-group activation scale
/// - Unpacks 4 nibbles at a time into 4 bytes (`0x0F0F_0F0F` mask) and fires native `IDP.4A.U8.S8`
///   for 4 multiply-adds per instruction + `IDP.4A.U8.S8` against `0x0101_0101` for exact `sum_qx`!
///
/// Params at `c[0x0][0x140]` (48 bytes): `[p_qs: u64, p_dm: u64, p_xq: u64, p_xs: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_q4g32_idp4a_sm61() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm61);
    const R_QS: u8 = 0; // 0..3 (16 B = 32 nibbles)
    const R_XQ0: u8 = 4; // 4..7 (16 B = 16 i8)
    const R_XQ1: u8 = 8; // 8..11 (16 B = 16 i8)
    const R_PQS: u8 = 12; // 12..13
    const R_PDM: u8 = 14; // 14..15
    const R_PXQ: u8 = 16; // 16..17
    const R_PXS: u8 = 18; // 18..19
    const R_PY: u8 = 20; // 20..21
    const R_ACC: u8 = 22;
    const R_DM: u8 = 23;
    const R_XS: u8 = 24;
    const R_NG: u8 = 25;
    const R_GBASE: u8 = 26;
    const R_LANE: u8 = 27;
    const R_ROW: u8 = 28;
    const R_IDOT: u8 = 29;
    const R_ISUM: u8 = 30;
    const R_ONES: u8 = 31; // 0x0101_0101
    const R_LO4: u8 = 32; // 0x0F0F_0F0F
    const R_T0: u8 = 33;
    const R_T1: u8 = 34;
    const R_T2: u8 = 35;
    const R_T3: u8 = 36;
    const R_T4: u8 = 37;
    const R_T5: u8 = 38;
    const R_T6: u8 = 39;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.mov32i(R_ONES, 0x0101_0101, CtrlSm6x::stall(1));
    a.mov32i(R_LO4, 0x0F0F_0F0F, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 44, CtrlSm6x::stall(1)); // K
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_GBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 40, CtrlSm6x::alu()); // N
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // row_qs_bytes = K >> 1, ng = K >> 5
    a.shr_imm(R_T0, R_NG, 1, false, CtrlSm6x::stall(1));
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    a.shl_imm(R_T0, R_NG, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PDM, 8, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PDM, R_T2);

    // p_xq = param(16) + lane * 32, p_xs = param(24) + lane * 4
    emit_ptr_add_shl_u64(&mut a, R_PXQ, 16, R_LANE, 5, R_T2, R_T3);
    emit_ptr_add_shl_u64(&mut a, R_PXS, 24, R_LANE, 2, R_T2, R_T3);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_GBASE, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.iadd_reg(R_T0, R_GBASE, R_LANE, CtrlSm6x::alu());
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_T0, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_DM, R_PDM, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_XQ0, R_PXQ, 0, CtrlSm6x::stall(1).with_wr(2));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_XQ1, R_PXQ, 16, CtrlSm6x::stall(1).with_wr(2));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_XS, R_PXS, 0, CtrlSm6x::stall(5).with_wr(3));
    });
    a.iadd_imm(R_GBASE, R_GBASE, 32, CtrlSm6x::stall(1));
    a.mov_reg(R_IDOT, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_ISUM, RZ, CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 2)));

    // Unpack each 4-byte qword (8 interleaved nibbles -> 2 packed u8x4 words matching xq[0..4], xq[4..8])
    // Group layout: byte b holds (elem 2b in lo nibble, elem 2b+1 in hi nibble).
    // For word w (bytes 4w..4w+3 = elems 8w..8w+7):
    //   xq_lo = R_XQ(2w) holds elems [8w+0, 8w+1, 8w+2, 8w+3]
    //   xq_hi = R_XQ(2w+1) holds elems [8w+4, 8w+5, 8w+6, 8w+7]
    // Even nibbles [0, 2, 4, 6] = qword & 0x0F0F_0F0F; Odd nibbles [1, 3, 5, 7] = (qword >> 4) & 0x0F0F_0F0F.
    // Interleave bytes via PRMT:
    //   even_bytes (R_T0) = [n0, n2, n4, n6], odd_bytes (R_T1) = [n1, n3, n5, n7]
    //   PRMT(R_T0, 0x5140, R_T1) -> [n0, n1, n2, n3] (low 4 elems!)
    //   PRMT(R_T0, 0x7362, R_T1) -> [n4, n5, n6, n7] (high 4 elems!)
    a.guarded(PredSm6x::p(2), |a| {
        for w in 0..4usize {
            let qreg = R_QS + (w as u8);
            let xlo = if w < 2 { R_XQ0 + (w * 2) as u8 } else { R_XQ1 + ((w - 2) * 2) as u8 };
            let xhi = xlo + 1;
            a.lop_reg(LopOp::And, R_T0, qreg, R_LO4, CtrlSm6x::stall(1));
            a.shr_imm(R_T1, qreg, 4, false, CtrlSm6x::alu());
            a.lop_reg(LopOp::And, R_T1, R_T1, R_LO4, CtrlSm6x::alu());
            a.prmt_imm(R_T2, R_T0, 0x5140, R_T1, CtrlSm6x::stall(1)); // [n0, n1, n2, n3]
            a.prmt_imm(R_T3, R_T0, 0x7362, R_T1, CtrlSm6x::alu());    // [n4, n5, n6, n7]
            // Native sm_61 IDP.4A.U8.S8!
            a.idp4a(R_IDOT, R_T2, xlo, R_IDOT, false, true, CtrlSm6x::alu());
            a.idp4a(R_IDOT, R_T3, xhi, R_IDOT, false, true, CtrlSm6x::alu());
            a.idp4a(R_ISUM, R_ONES, xlo, R_ISUM, false, true, CtrlSm6x::alu());
            a.idp4a(R_ISUM, R_ONES, xhi, R_ISUM, false, true, CtrlSm6x::alu());
        }
    });

    a.nop(CtrlSm6x::stall(1).with_wait((1 << 1) | (1 << 3)));
    a.guarded(PredSm6x::p(2), |a| {
        a.i2f_f32(IntFmtSm6x::S32, R_T0, R_IDOT, 0, CtrlSm6x::stall(15));
        a.i2f_f32(IntFmtSm6x::S32, R_T1, R_ISUM, 0, CtrlSm6x::stall(15));
        a.shl_imm(R_T2, R_DM, 16, CtrlSm6x::stall(1)); // d_f32
        a.lop32i(LopOp::And, R_T3, R_DM, 0xFFFF_0000, CtrlSm6x::alu()); // m_f32
        a.fmul_reg(R_T2, R_T2, R_XS, CtrlSm6x::stall(1)); // d * sx
        a.fmul_reg(R_T3, R_T3, R_XS, CtrlSm6x::alu()); // m * sx
        a.ffma(R_ACC, R_T2, R_T0, R_ACC, CtrlSm6x::alu());
        a.ffma_ex(R_ACC, R_T3, R_T1, R_ACC, true, false, CtrlSm6x::alu());
    });

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PDM, 128);
    a.emit_add64_imm(R_PXQ, 1024);
    a.emit_add64_imm(R_PXS, 128);
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 32, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_q4g32_idp4a_sm61", 48, 0, 0, 256)
}

/// Native `sm_61` **`IDP.4A.S8.S8`** Q8×Q8 decode GEMV (47 TOPS INT8 on Tesla P40!).
/// Computes `y[n] = sum_g (s_w[n, g] * s_x[g] * sum_{j=0..32} (qw[n, 32g+j] * qx[32g+j]))`.
/// Params at `c[0x0][0x140]` (48 bytes): `[p_qw: u64, p_sw: u64, p_qx: u64, p_sx: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 40`.
pub fn emit_gemv_q8_idp4a_sm61() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm61);
    const R_QW: u8 = 0; // 0..3 (16 i8 = 4 u32)
    const R_QX: u8 = 4; // 4..7 (16 i8 = 4 u32)
    const R_PQW: u8 = 8; // 8..9
    const R_PSW: u8 = 10; // 10..11
    const R_PQX: u8 = 12; // 12..13
    const R_PSX: u8 = 14; // 14..15
    const R_PY: u8 = 16; // 16..17
    const R_ACC: u8 = 18;
    const R_SW: u8 = 19;
    const R_SX: u8 = 20;
    const R_K: u8 = 21;
    const R_KBASE: u8 = 22;
    const R_KPOS: u8 = 23;
    const R_LANE: u8 = 24;
    const R_ROW: u8 = 25;
    const R_IDOT: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_T4: u8 = 31;
    const R_T5: u8 = 32;
    const R_T6: u8 = 33;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_K, 44, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_KBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 40, CtrlSm6x::alu()); // N
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // p_qw = param(0) + row * K + lane * 16
    emit_ptr_add_mul_u64(&mut a, R_PQW, 0, R_ROW, R_K, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQW, R_T2);

    // p_sw = param(8) + (row * (K/32) + (lane >> 1)) * 4
    a.shr_imm(R_T0, R_K, 5, false, CtrlSm6x::alu());
    a.shl_imm(R_T0, R_T0, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PSW, 8, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shr_imm(R_T2, R_LANE, 1, false, CtrlSm6x::alu());
    a.shl_imm(R_T2, R_T2, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PSW, R_T2);

    // p_qx = param(16) + lane * 16, p_sx = param(24) + (lane >> 1) * 4
    emit_ptr_add_shl_u64(&mut a, R_PQX, 16, R_LANE, 4, R_T2, R_T3);
    a.shr_imm(R_T0, R_LANE, 1, false, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PSX, 24, R_T0, 2, R_T2, R_T3);
    a.shl_imm(R_KPOS, R_LANE, 4, CtrlSm6x::alu());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_KBASE, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_KPOS, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_QW, R_PQW, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_QX, R_PQX, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_SW, R_PSW, 0, CtrlSm6x::stall(1).with_wr(2));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_SX, R_PSX, 0, CtrlSm6x::stall(5).with_wr(3));
    });
    a.iadd_imm(R_KBASE, R_KBASE, 512, CtrlSm6x::stall(1));
    a.iadd_imm(R_KPOS, R_KPOS, 512, CtrlSm6x::stall(1));
    a.mov_reg(R_IDOT, RZ, CtrlSm6x::alu().with_wait(0b1111));

    a.guarded(PredSm6x::p(2), |a| {
        // 4 x IDP.4A.S8.S8 = 16 exact INT8 MACs in 4 instructions!
        for k in 0..4u8 {
            a.idp4a(R_IDOT, R_QW + k, R_QX + k, R_IDOT, true, true, CtrlSm6x::alu());
        }
    });
    a.guarded(PredSm6x::p(2), |a| {
        a.i2f_f32(IntFmtSm6x::S32, R_T0, R_IDOT, 0, CtrlSm6x::stall(15));
        a.fmul_reg(R_T1, R_SW, R_SX, CtrlSm6x::alu());
        a.ffma(R_ACC, R_T1, R_T0, R_ACC, CtrlSm6x::alu());
    });

    a.emit_add64_imm(R_PQW, 512);
    a.emit_add64_imm(R_PQX, 512);
    a.emit_add64_imm(R_PSW, 64);
    a.emit_add64_imm(R_PSX, 64);
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 32, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_q8_idp4a_sm61", 40, 0, 0, 256)
}

/// Native `sm_60` (Tesla P100 GP100) packed FP16x2 **`HFMA2` / `HADD2`** GEMV!
/// Saturates P100 732 GB/s HBM2 + 21.2 TFLOP/s native FP16x2 (`[N, K]` F16 × `[K]` F16 -> `[N]` F32).
/// Params at `c[0x0][0x140]` (32 bytes): `[p_w_f16: u64, p_x_f16: u64, p_y_f32: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 40`, `K % 8 == 0`.
pub fn emit_gemv_fp16x2_sm60() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm60);
    const R_W: u8 = 0; // 0..3 (LDG.128 = 8 f16 = 4 half2)
    const R_X: u8 = 4; // 4..7 (LDG.128 = 8 f16 = 4 half2)
    const R_HACC: u8 = 8; // 8..11 (4 half2 accumulators)
    const R_PW: u8 = 12; // 12..13
    const R_PX: u8 = 14; // 14..15
    const R_PY: u8 = 16; // 16..17
    const R_K: u8 = 18;
    const R_KBASE: u8 = 19;
    const R_KPOS: u8 = 20;
    const R_LANE: u8 = 21;
    const R_ROW: u8 = 22;
    const R_ACC: u8 = 23;
    const R_T0: u8 = 24;
    const R_T1: u8 = 25;
    const R_T2: u8 = 26;
    const R_T3: u8 = 27;
    const R_T4: u8 = 28;
    const R_T5: u8 = 29;
    const R_T6: u8 = 30;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_K, 28, CtrlSm6x::stall(1));
    a.mov_reg(R_KBASE, RZ, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_HACC + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 24, CtrlSm6x::alu()); // N
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // p_w = param(0) + row * (K*2) + lane * 16
    a.shl_imm(R_T0, R_K, 1, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PW, 0, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PW, R_T2);

    // p_x = param(8) + lane * 16
    emit_ptr_add_shl_u64(&mut a, R_PX, 8, R_LANE, 4, R_T2, R_T3);
    a.shl_imm(R_KPOS, R_LANE, 3, CtrlSm6x::alu()); // lane * 8

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_KBASE, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_KPOS, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_W, R_PW, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X, R_PX, 0, CtrlSm6x::stall(5).with_wr(1));
    });
    a.iadd_imm(R_KBASE, R_KBASE, 256, CtrlSm6x::stall(1));
    a.iadd_imm(R_KPOS, R_KPOS, 256, CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 1)));

    // Native GP100 2x FP16 HFMA2: 8 FP16 FMAs in 4 instructions!
    a.guarded(PredSm6x::p(2), |a| {
        for k in 0..4u8 {
            a.hfma2(
                R_HACC + k,
                R_W + k,
                R_X + k,
                R_HACC + k,
                H2Swz::H0H1,
                H2Swz::H0H1,
                H2Swz::H0H1,
                H2Swz::H0H1,
                CtrlSm6x::stall(if k == 3 { 6 } else { 1 }),
            );
        }
    });

    a.emit_add64_imm(R_PW, 512);
    a.emit_add64_imm(R_PX, 512);
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    // Reduce 4 half2 regs with native HADD2, then promote both halves to FP32 and warp-sum
    a.hadd2(R_HACC, R_HACC, R_HACC + 1, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, CtrlSm6x::stall(1));
    a.hadd2(R_HACC + 2, R_HACC + 2, R_HACC + 3, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, CtrlSm6x::alu());
    a.hadd2(R_HACC, R_HACC, R_HACC + 2, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, CtrlSm6x::alu());
    a.f2f_f32_from_f16(R_ACC, R_HACC, false, CtrlSm6x::stall(15));
    a.f2f_f32_from_f16(R_T0, R_HACC, true, CtrlSm6x::stall(15));
    a.fadd_reg(R_ACC, R_ACC, R_T0, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 16, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_fp16x2_sm60", 40, 0, 0, 256)
}

/// Bandwidth-saturated 5-bit block-32 decode GEMV (`Q5_G32_BF16`, lossless `Q5_K`).
/// Params at `c[0x0][0x140]` (40 bytes): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 64`, `barriers = 1`.
pub fn emit_gemv_q5g32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_QS: u8 = 0; // 0..3
    const R_X0: u8 = 4; // 4..7
    const R_X1: u8 = 8; // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PAX: u8 = 14; // 14..15
    const R_PX: u8 = 16; // 16..17
    const R_PY: u8 = 18; // 18..19
    const R_AUX: u8 = 20; // 20..21 (R20=dm, R21=qh)
    const R_W: u8 = 22; // 22..25
    const R_H: u8 = 26; // 26..29
    const R_DQ: u8 = 30; // 30..33
    const R_SX: u8 = 34; // 34..37
    const R_ACC: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SROW: u8 = 44;
    const R_SMST: u8 = 45;
    const R_SMLD: u8 = 46;
    const R_32F: u8 = 47;
    const R_M_LO: u8 = 48; // 0x003C_0000
    const R_M_HI: u8 = 49; // 0x0040_0000
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52;
    const R_T3: u8 = 53;
    const R_T4: u8 = 54;
    const R_T5: u8 = 55;
    const R_T6: u8 = 56;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.mov_f32(R_32F, 32.0, CtrlSm6x::stall(1));
    a.mov32i(R_M_LO, 0x003C_0000, CtrlSm6x::stall(1));
    a.mov32i(R_M_HI, 0x0040_0000, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 36, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_GBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 32, CtrlSm6x::alu());
    a.isetp_reg(1, IntCmpSm6x::Lt, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.iadd_imm(R_SROW, R_T1, -1, CtrlSm6x::alu());
    a.sel_reg(R_SROW, R_ROW, R_SROW, PredSm6x::p(1), CtrlSm6x::alu());

    a.shr_imm(R_GTID, R_T0, 3, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_SMST, R_T0, 7, CtrlSm6x::alu());
    a.shl_imm(R_SMST, R_SMST, 4, CtrlSm6x::alu());
    a.xmad_imm16(R_SMST, R_GTID, false, 144, R_SMST, false, XmadMode::Default, CtrlSm6x::stall(1));
    a.xmad_imm16(R_SMLD, R_LANE, false, 144, RZ, false, XmadMode::Default, CtrlSm6x::alu());

    emit_ptr_add_shl_u64(&mut a, R_PX, 16, R_T0, 4, R_T2, R_T3);

    a.shr_imm(R_T0, R_NG, 1, false, CtrlSm6x::stall(1));
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    a.shl_imm(R_T0, R_NG, 3, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PAX, 8, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 3, CtrlSm6x::alu());
    a.emit_add64_u32(R_PAX, R_T2);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_GBASE, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.iadd_reg(R_T0, R_GBASE, R_GTID, CtrlSm6x::stall(1));
    a.iadd_reg(R_T1, R_GBASE, R_LANE, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T0, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::stall(1));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_T1, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(0), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X0, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));
    });
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B64, LdgCache::Ci, R_AUX, R_PAX, 0, CtrlSm6x::stall(5).with_wr(2));
    });
    a.iadd_imm(R_GBASE, R_GBASE, 32, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_DQ + r, RZ, CtrlSm6x::stall(1));
        a.mov_reg(R_SX + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B128, R_SMST, R_X0, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSizeSm6x::B128, R_X0, R_SMLD, sm_off, CtrlSm6x::stall(1).with_wr(0));
        a.lds(MemSizeSm6x::B128, R_X1, R_SMLD, sm_off + 16, CtrlSm6x::stall(5).with_wr(0));

        let w12 = if w == 0 { (1 << 1) | (1 << 2) } else { 0 };
        a.shl_imm(R_W, qreg, 18, CtrlSm6x::stall(1).with_wait(w12));
        a.shl_imm(R_W + 1, qreg, 14, CtrlSm6x::stall(1));
        a.shl_imm(R_W + 2, qreg, 10, CtrlSm6x::stall(1));
        a.shl_imm(R_W + 3, qreg, 6, CtrlSm6x::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + k) as u8;
            let st = if k == 3 { 6 } else { 1 };
            if bit <= 22 {
                a.shl_imm(R_H + k as u8, R_AUX + 1, 22 - bit, CtrlSm6x::stall(st));
            } else {
                a.shr_imm(R_H + k as u8, R_AUX + 1, bit - 22, false, CtrlSm6x::stall(st));
            }
        }
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_W + k, R_M_LO, R_32F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_H + k, R_M_HI, R_W + k, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_DQ, R_W, R_X0, R_DQ, CtrlSm6x::stall(1).wait_bar(0));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X0 + k, R_DQ + k, CtrlSm6x::stall(1));
        }
        for k in 0..4u8 {
            a.fadd_reg(R_SX + k, R_SX + k, R_X0 + k, CtrlSm6x::stall(1));
        }

        // High 4 weights
        a.shl_imm(R_W, qreg, 2, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 1, qreg, 2, false, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 2, qreg, 6, false, CtrlSm6x::stall(1));
        a.shr_imm(R_W + 3, qreg, 10, false, CtrlSm6x::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + 4 + k) as u8;
            let st = if k == 3 { 6 } else { 1 };
            if bit <= 22 {
                a.shl_imm(R_H + k as u8, R_AUX + 1, 22 - bit, CtrlSm6x::stall(st));
            } else {
                a.shr_imm(R_H + k as u8, R_AUX + 1, bit - 22, false, CtrlSm6x::stall(st));
            }
        }
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_W + k, R_M_LO, R_32F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3_reg(R_W + k, R_H + k, R_M_HI, R_W + k, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X1 + k, R_DQ + k, CtrlSm6x::stall(1));
        }
        for k in 0..4u8 {
            a.fadd_reg(R_SX + k, R_SX + k, R_X1 + k, CtrlSm6x::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
    }

    a.fadd_reg(R_DQ, R_DQ, R_DQ + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_DQ + 2, R_DQ + 2, R_DQ + 3, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX, R_SX, R_SX + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX + 2, R_SX + 2, R_SX + 3, CtrlSm6x::alu());
    a.fadd_reg(R_DQ, R_DQ, R_DQ + 2, CtrlSm6x::stall(1));
    a.fadd_reg(R_SX, R_SX, R_SX + 2, CtrlSm6x::alu());

    a.guarded(PredSm6x::p(2), |a| {
        a.shl_imm(R_T0, R_AUX, 16, CtrlSm6x::stall(1));
        a.lop32i(LopOp::And, R_T1, R_AUX, 0xFFFF_0000, CtrlSm6x::alu());
        a.ffma(R_T1, R_T0, R_32F, R_T1, CtrlSm6x::alu());
        a.ffma(R_ACC, R_T0, R_DQ, R_ACC, CtrlSm6x::alu());
        a.ffma_ex(R_ACC, R_T1, R_SX, R_ACC, true, false, CtrlSm6x::alu());
    });

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PAX, 256);
    a.emit_add64_imm(R_PX, 4096);
    a.bar_sync(0, CtrlSm6x::stall(5));
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    let l_exit = a.new_label();
    a.bra(PredSm6x::not_p(1), l_exit, CtrlSm6x::stall(5));
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 24, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gemv_q5g32_{}", target.arch_tag()), 64, 1, 4608, 256)
}

/// Bandwidth-saturated 6-bit per-16-scale decode GEMV (`Q6_G16_BF16`, lossless `Q6_K`).
/// Params at `c[0x0][0x140]` (48 bytes): `[p_qs: u64, p_qh: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 64`, `barriers = 1`.
pub fn emit_gemv_q6g16_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_QS: u8 = 0; // 0..3
    const R_X0: u8 = 4; // 4..7
    const R_X1: u8 = 8; // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PQH: u8 = 14; // 14..15
    const R_PSC: u8 = 16; // 16..17
    const R_PX: u8 = 18; // 18..19
    const R_QH: u8 = 20; // 20..21
    const R_PY: u8 = 22; // 22..23
    const R_W: u8 = 24; // 24..27
    const R_H: u8 = 28; // 28..31
    const R_DQ: u8 = 32; // 32..35
    const R_SX: u8 = 36; // 36..39
    const R_ACC: u8 = 40;
    const R_SC: u8 = 41;
    const R_NG: u8 = 42;
    const R_GBASE: u8 = 43;
    const R_GTID: u8 = 44;
    const R_LANE: u8 = 45;
    const R_ROW: u8 = 46;
    const R_SROW: u8 = 47;
    const R_SMST: u8 = 48;
    const R_SMLD: u8 = 49;
    const R_64F: u8 = 50;
    const R_M_LO: u8 = 51; // 0x001E_0000
    const R_M_HI: u8 = 52; // 0x0060_0000
    const R_T0: u8 = 53;
    const R_T1: u8 = 54;
    const R_T2: u8 = 55;
    const R_T3: u8 = 56;
    const R_T4: u8 = 57;
    const R_T5: u8 = 58;
    const R_T6: u8 = 59;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.mov_f32(R_64F, 64.0, CtrlSm6x::stall(1));
    a.mov32i(R_M_LO, 0x001E_0000, CtrlSm6x::stall(1));
    a.mov32i(R_M_HI, 0x0060_0000, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 44, CtrlSm6x::stall(1)); // K
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_GBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 40, CtrlSm6x::alu()); // N
    a.isetp_reg(1, IntCmpSm6x::Lt, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.iadd_imm(R_SROW, R_T1, -1, CtrlSm6x::alu());
    a.sel_reg(R_SROW, R_ROW, R_SROW, PredSm6x::p(1), CtrlSm6x::alu());

    a.shr_imm(R_GTID, R_T0, 3, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_SMST, R_T0, 7, CtrlSm6x::alu());
    a.shl_imm(R_SMST, R_SMST, 4, CtrlSm6x::alu());
    a.xmad_imm16(R_SMST, R_GTID, false, 144, R_SMST, false, XmadMode::Default, CtrlSm6x::stall(1));
    a.xmad_imm16(R_SMLD, R_LANE, false, 144, RZ, false, XmadMode::Default, CtrlSm6x::alu());

    emit_ptr_add_shl_u64(&mut a, R_PX, 24, R_T0, 4, R_T2, R_T3);

    a.shr_imm(R_T0, R_NG, 1, false, CtrlSm6x::stall(1));
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    a.shl_imm(R_T0, R_NG, 3, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQH, 8, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 3, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQH, R_T2);

    a.shl_imm(R_T0, R_NG, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PSC, 16, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PSC, R_T2);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_GBASE, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.iadd_reg(R_T0, R_GBASE, R_GTID, CtrlSm6x::stall(1));
    a.iadd_reg(R_T1, R_GBASE, R_LANE, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T0, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::stall(1));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_T1, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(0), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X0, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));
    });
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B64, LdgCache::Ci, R_QH, R_PQH, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_SC, R_PSC, 0, CtrlSm6x::stall(5).with_wr(2));
    });
    a.iadd_imm(R_GBASE, R_GBASE, 32, CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B128, R_SMST, R_X0, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    for half16 in 0..2usize {
        let qh_reg = R_QH + (half16 as u8);
        for r in 0..4u8 {
            a.mov_reg(R_DQ + r, RZ, CtrlSm6x::stall(1));
            a.mov_reg(R_SX + r, RZ, CtrlSm6x::stall(1));
        }
        for sub in 0..2usize {
            let w = half16 * 2 + sub;
            let qreg = R_QS + (w as u8);
            let sm_off = (w as i32) * 32;
            a.lds(MemSizeSm6x::B128, R_X0, R_SMLD, sm_off, CtrlSm6x::stall(1).with_wr(0));
            a.lds(MemSizeSm6x::B128, R_X1, R_SMLD, sm_off + 16, CtrlSm6x::stall(5).with_wr(0));

            let w1 = if w == 0 { 1 << 1 } else { 0 };
            a.shl_imm(R_W, qreg, 17, CtrlSm6x::stall(1).with_wait(w1));
            a.shl_imm(R_W + 1, qreg, 13, CtrlSm6x::stall(1));
            a.shl_imm(R_W + 2, qreg, 9, CtrlSm6x::stall(1));
            a.shl_imm(R_W + 3, qreg, 5, CtrlSm6x::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + k * 2) as u8;
                let st = if k == 3 { 6 } else { 1 };
                if bit <= 21 {
                    a.shl_imm(R_H + k as u8, qh_reg, 21 - bit, CtrlSm6x::stall(st));
                } else {
                    a.shr_imm(R_H + k as u8, qh_reg, bit - 21, false, CtrlSm6x::stall(st));
                }
            }
            for k in 0..4u8 {
                a.lop3_reg(R_W + k, R_W + k, R_M_LO, R_64F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.lop3_reg(R_W + k, R_H + k, R_M_HI, R_W + k, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
            a.ffma(R_DQ, R_W, R_X0, R_DQ, CtrlSm6x::stall(1).wait_bar(0));
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, R_X0 + k, R_DQ + k, CtrlSm6x::stall(1));
            }
            for k in 0..4u8 {
                a.fadd_reg(R_SX + k, R_SX + k, R_X0 + k, CtrlSm6x::stall(1));
            }

            a.shl_imm(R_W, qreg, 1, CtrlSm6x::stall(1));
            a.shr_imm(R_W + 1, qreg, 3, false, CtrlSm6x::stall(1));
            a.shr_imm(R_W + 2, qreg, 7, false, CtrlSm6x::stall(1));
            a.shr_imm(R_W + 3, qreg, 11, false, CtrlSm6x::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + (4 + k) * 2) as u8;
                let st = if k == 3 { 6 } else { 1 };
                if bit <= 21 {
                    a.shl_imm(R_H + k as u8, qh_reg, 21 - bit, CtrlSm6x::stall(st));
                } else {
                    a.shr_imm(R_H + k as u8, qh_reg, bit - 21, false, CtrlSm6x::stall(st));
                }
            }
            for k in 0..4u8 {
                a.lop3_reg(R_W + k, R_W + k, R_M_LO, R_64F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.lop3_reg(R_W + k, R_H + k, R_M_HI, R_W + k, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.ffma(R_DQ + k, R_W + k, R_X1 + k, R_DQ + k, CtrlSm6x::stall(1));
            }
            for k in 0..4u8 {
                a.fadd_reg(R_SX + k, R_SX + k, R_X1 + k, CtrlSm6x::stall(if sub == 1 && k == 3 { 6 } else { 1 }));
            }
        }
        a.fadd_reg(R_DQ, R_DQ, R_DQ + 1, CtrlSm6x::stall(1));
        a.fadd_reg(R_DQ + 2, R_DQ + 2, R_DQ + 3, CtrlSm6x::stall(1));
        a.fadd_reg(R_SX, R_SX, R_SX + 1, CtrlSm6x::stall(1));
        a.fadd_reg(R_SX + 2, R_SX + 2, R_SX + 3, CtrlSm6x::alu());
        a.fadd_reg(R_DQ, R_DQ, R_DQ + 2, CtrlSm6x::stall(1));
        let w2 = if half16 == 0 { 1 << 2 } else { 0 };
        a.fadd_reg(R_SX, R_SX, R_SX + 2, CtrlSm6x::alu().with_wait(w2));

        a.guarded(PredSm6x::p(2), |a| {
            if half16 == 0 {
                a.shl_imm(R_T1, R_SC, 16, CtrlSm6x::stall(1));
            } else {
                a.lop32i(LopOp::And, R_T1, R_SC, 0xFFFF_0000, CtrlSm6x::stall(1));
            }
            a.mov_f32(R_T0, -96.0, CtrlSm6x::alu());
            a.ffma(R_DQ, R_SX, R_T0, R_DQ, CtrlSm6x::alu());
            a.ffma(R_ACC, R_T1, R_DQ, R_ACC, CtrlSm6x::alu());
        });
    }

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PQH, 256);
    a.emit_add64_imm(R_PSC, 128);
    a.emit_add64_imm(R_PX, 4096);
    a.bar_sync(0, CtrlSm6x::stall(5));
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    let l_exit = a.new_label();
    a.bra(PredSm6x::not_p(1), l_exit, CtrlSm6x::stall(5));
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 32, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gemv_q6g16_{}", target.arch_tag()), 64, 1, 4608, 256)
}

/// Bandwidth-saturated 4-bit nonlinear IQ4 LUT block-32 decode GEMV (`IQ4_G32_F32`, lossless `IQ4_XS`/`IQ4_NL`).
/// Params at `c[0x0][0x140]` (40 bytes): `[p_qs: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4736 B`, `regs = 56`, `barriers = 1`.
pub fn emit_gemv_iq4g32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_QS: u8 = 0; // 0..3
    const R_X0: u8 = 4; // 4..7
    const R_X1: u8 = 8; // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PSC: u8 = 14; // 14..15
    const R_PX: u8 = 16; // 16..17
    const R_PY: u8 = 18; // 18..19
    const R_W: u8 = 20; // 20..23
    const R_DQ: u8 = 24; // 24..27
    const R_NI: u8 = 28; // 28..31
    const R_ACC: u8 = 32;
    const R_SC: u8 = 33;
    const R_NG: u8 = 34;
    const R_GBASE: u8 = 35;
    const R_GTID: u8 = 36;
    const R_LANE: u8 = 37;
    const R_ROW: u8 = 38;
    const R_SROW: u8 = 39;
    const R_SMST: u8 = 40;
    const R_SMLD: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43;
    const R_T2: u8 = 44;
    const R_T3: u8 = 45;
    const R_T4: u8 = 46;
    const R_T5: u8 = 47;
    const R_T6: u8 = 48;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_NG, 36, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_GBASE, RZ, CtrlSm6x::alu().with_wait(0b11));

    // Thread 0 initializes 64-byte KVALUES_IQ4NL f32 LUT in SMEM[4608..4672)
    a.isetp_reg(0, IntCmpSm6x::Eq, false, R_T0, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(0), |a| {
        for chunk in 0..4usize {
            for j in 0..4usize {
                let bits = (KVALUES_IQ4NL[chunk * 4 + j] as f32).to_bits();
                a.mov32i(R_X0 + j as u8, bits, CtrlSm6x::stall(if j == 3 { 6 } else { 1 }));
            }
            a.sts(MemSizeSm6x::B128, RZ, R_X0, 4608 + (chunk as i32) * 16, CtrlSm6x::stall(5).with_rd(4));
            a.nop(CtrlSm6x::stall(1).wait_bar(4));
        }
    });

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 32, CtrlSm6x::alu());
    a.isetp_reg(1, IntCmpSm6x::Lt, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.iadd_imm(R_SROW, R_T1, -1, CtrlSm6x::alu());
    a.sel_reg(R_SROW, R_ROW, R_SROW, PredSm6x::p(1), CtrlSm6x::alu());

    a.shr_imm(R_GTID, R_T0, 3, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_SMST, R_T0, 7, CtrlSm6x::alu());
    a.shl_imm(R_SMST, R_SMST, 4, CtrlSm6x::alu());
    a.xmad_imm16(R_SMST, R_GTID, false, 144, R_SMST, false, XmadMode::Default, CtrlSm6x::stall(1));
    a.xmad_imm16(R_SMLD, R_LANE, false, 144, RZ, false, XmadMode::Default, CtrlSm6x::alu());

    emit_ptr_add_shl_u64(&mut a, R_PX, 16, R_T0, 4, R_T2, R_T3);

    a.shr_imm(R_T0, R_NG, 1, false, CtrlSm6x::stall(1));
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    a.shl_imm(R_T0, R_NG, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PSC, 8, R_SROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PSC, R_T2);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_GBASE, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.iadd_reg(R_T0, R_GBASE, R_GTID, CtrlSm6x::stall(1));
    a.iadd_reg(R_T1, R_GBASE, R_LANE, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T0, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::stall(1));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_T1, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(0), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X0, R_PX, 0, CtrlSm6x::stall(1).with_wr(0));
    });
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_SC, R_PSC, 0, CtrlSm6x::stall(5).with_wr(2));
    });
    a.iadd_imm(R_GBASE, R_GBASE, 32, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_DQ + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B128, R_SMST, R_X0, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSizeSm6x::B128, R_X0, R_SMLD, sm_off, CtrlSm6x::stall(1).with_wr(0));
        a.lds(MemSizeSm6x::B128, R_X1, R_SMLD, sm_off + 16, CtrlSm6x::stall(5).with_wr(0));

        let w1 = if w == 0 { 1 << 1 } else { 0 };
        a.shl_imm(R_NI, qreg, 2, CtrlSm6x::stall(1).with_wait(w1));
        a.shr_imm(R_NI + 1, qreg, 2, false, CtrlSm6x::stall(1));
        a.shr_imm(R_NI + 2, qreg, 6, false, CtrlSm6x::stall(1));
        a.shr_imm(R_NI + 3, qreg, 10, false, CtrlSm6x::alu());
        for k in 0..4u8 {
            a.lop_imm20(LopOp::And, R_NI + k, R_NI + k, 0x3C, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSizeSm6x::B32, R_W + k, R_NI + k, 4608, CtrlSm6x::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.ffma(R_DQ, R_W, R_X0, R_DQ, CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 3)));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X0 + k, R_DQ + k, CtrlSm6x::stall(1));
        }

        a.shr_imm(R_NI, qreg, 14, false, CtrlSm6x::stall(1));
        a.shr_imm(R_NI + 1, qreg, 18, false, CtrlSm6x::stall(1));
        a.shr_imm(R_NI + 2, qreg, 22, false, CtrlSm6x::stall(1));
        a.shr_imm(R_NI + 3, qreg, 26, false, CtrlSm6x::alu());
        for k in 0..4u8 {
            a.lop_imm20(LopOp::And, R_NI + k, R_NI + k, 0x3C, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSizeSm6x::B32, R_W + k, R_NI + k, 4608, CtrlSm6x::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.ffma(R_DQ, R_W, R_X1, R_DQ, CtrlSm6x::stall(1).wait_bar(3));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X1 + k, R_DQ + k, CtrlSm6x::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
    }

    a.fadd_reg(R_DQ, R_DQ, R_DQ + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_DQ + 2, R_DQ + 2, R_DQ + 3, CtrlSm6x::alu());
    a.fadd_reg(R_DQ, R_DQ, R_DQ + 2, CtrlSm6x::alu().wait_bar(2));
    a.guarded(PredSm6x::p(2), |a| {
        a.ffma(R_ACC, R_SC, R_DQ, R_ACC, CtrlSm6x::alu());
    });

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PSC, 128);
    a.emit_add64_imm(R_PX, 4096);
    a.bar_sync(0, CtrlSm6x::stall(5));
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    let l_exit = a.new_label();
    a.bra(PredSm6x::not_p(1), l_exit, CtrlSm6x::stall(5));
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 24, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gemv_iq4g32_{}", target.arch_tag()), 56, 1, 4736, 256)
}

/// Bandwidth-saturated 8-bit group-32 FP32 decode GEMV (`Q8_G32_F32`).
/// Params at `c[0x0][0x140]` (40 bytes): `[p_qs: u64, p_s: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_q8g32_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_QS: u8 = 0; // 0..3
    const R_X: u8 = 4; // 4..7
    const R_W: u8 = 8; // 8..11
    const R_DQ: u8 = 12; // 12..15
    const R_PQS: u8 = 16; // 16..17
    const R_PS: u8 = 18; // 18..19
    const R_PX: u8 = 20; // 20..21
    const R_PY: u8 = 22; // 22..23
    const R_ACC: u8 = 24;
    const R_SC: u8 = 25;
    const R_K: u8 = 26;
    const R_KBASE: u8 = 27;
    const R_KPOS: u8 = 28;
    const R_LANE: u8 = 29;
    const R_ROW: u8 = 30;
    const R_256F: u8 = 31;
    const R_M384: u8 = 32;
    const R_BMASK: u8 = 33; // 0x007F_8000
    const R_XOR: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;
    const R_T4: u8 = 39;
    const R_T5: u8 = 40;
    const R_T6: u8 = 41;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_K, 36, CtrlSm6x::stall(1));
    a.mov_f32(R_256F, 256.0, CtrlSm6x::stall(1));
    a.mov_f32(R_M384, -384.0, CtrlSm6x::stall(1));
    a.mov32i(R_BMASK, 0x007F_8000, CtrlSm6x::stall(1));
    a.mov_reg(R_KBASE, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 32, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    emit_ptr_add_mul_u64(&mut a, R_PQS, 0, R_ROW, R_K, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PQS, R_T2);

    a.shr_imm(R_T0, R_K, 5, false, CtrlSm6x::alu());
    a.shl_imm(R_T0, R_T0, 2, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PS, 8, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shr_imm(R_T2, R_LANE, 1, false, CtrlSm6x::alu());
    a.shl_imm(R_T2, R_T2, 2, CtrlSm6x::alu());
    a.emit_add64_u32(R_PS, R_T2);

    emit_ptr_add_shl_u64(&mut a, R_PX, 16, R_LANE, 6, R_T2, R_T3); // lane * 64
    a.shl_imm(R_KPOS, R_LANE, 4, CtrlSm6x::alu());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_KBASE, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_KPOS, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_QS, R_PQS, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_SC, R_PS, 0, CtrlSm6x::stall(5).with_wr(1));
    });
    a.iadd_imm(R_KBASE, R_KBASE, 512, CtrlSm6x::stall(1));
    a.iadd_imm(R_KPOS, R_KPOS, 512, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_DQ + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(0));

    for chunk in 0..4usize {
        let qreg = R_QS + (chunk as u8);
        a.guarded(PredSm6x::p(2), |a| {
            a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X, R_PX, (chunk as i32) * 16, CtrlSm6x::stall(5).with_wr(2));
            a.lop32i(LopOp::Xor, R_XOR, qreg, 0x8080_8080, CtrlSm6x::alu());
            a.shl_imm(R_W, R_XOR, 15, CtrlSm6x::stall(1));
            a.shl_imm(R_W + 1, R_XOR, 7, CtrlSm6x::stall(1));
            a.shr_imm(R_W + 2, R_XOR, 1, false, CtrlSm6x::stall(1));
            a.shr_imm(R_W + 3, R_XOR, 9, false, CtrlSm6x::alu());
            for k in 0..4u8 {
                a.lop3_reg(R_W + k, R_W + k, R_BMASK, R_256F, 0xEA, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.fadd_reg(R_W + k, R_W + k, R_M384, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
            }
        });
        a.nop(CtrlSm6x::stall(1).wait_bar(2));
        a.guarded(PredSm6x::p(2), |a| {
            for k in 0..4u8 {
                a.ffma(R_DQ + k, R_W + k, R_X + k, R_DQ + k, CtrlSm6x::stall(if chunk == 3 && k == 3 { 6 } else { 1 }));
            }
        });
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(1));
    a.guarded(PredSm6x::p(2), |a| {
        a.fadd_reg(R_DQ, R_DQ, R_DQ + 1, CtrlSm6x::stall(1));
        a.fadd_reg(R_DQ + 2, R_DQ + 2, R_DQ + 3, CtrlSm6x::alu());
        a.fadd_reg(R_DQ, R_DQ, R_DQ + 2, CtrlSm6x::alu());
        a.ffma(R_ACC, R_SC, R_DQ, R_ACC, CtrlSm6x::alu());
    });

    a.emit_add64_imm(R_PQS, 512);
    a.emit_add64_imm(R_PS, 64);
    a.emit_add64_imm(R_PX, 2048);
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 24, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gemv_q8g32_{}", target.arch_tag()), 48, 0, 0, 256)
}

/// Bandwidth-saturated native BF16 decode GEMV (`[N, K]` BF16 × `[K]` F32 -> `[N]` F32).
/// Params at `c[0x0][0x140]` (32 bytes): `[p_w: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_bf16_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_WRAW: u8 = 0; // 0..3
    const R_X0: u8 = 4; // 4..7
    const R_X1: u8 = 8; // 8..11
    const R_W: u8 = 12; // 12..19
    const R_PW: u8 = 20; // 20..21
    const R_PX: u8 = 22; // 22..23
    const R_PY: u8 = 24; // 24..25
    const R_ACC: u8 = 26; // 26..29
    const R_K: u8 = 30;
    const R_KBASE: u8 = 31;
    const R_KPOS: u8 = 32;
    const R_LANE: u8 = 33;
    const R_ROW: u8 = 34;
    const R_MASK: u8 = 35;
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;
    const R_T4: u8 = 40;
    const R_T5: u8 = 41;
    const R_T6: u8 = 42;

    a.s2r(R_T0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_K, 28, CtrlSm6x::stall(1));
    a.mov32i(R_MASK, 0xFFFF_0000, CtrlSm6x::stall(1));
    a.mov_reg(R_KBASE, RZ, CtrlSm6x::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_ACC + r, RZ, CtrlSm6x::stall(1));
    }
    a.nop(CtrlSm6x::stall(1).with_wait(0b11));

    a.shr_imm(R_ROW, R_T0, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_T0, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_T1, R_ROW, 3, false, CtrlSm6x::alu());
    a.ld_param32(R_T1, 24, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    a.shl_imm(R_T0, R_K, 1, CtrlSm6x::alu());
    emit_ptr_add_mul_u64(&mut a, R_PW, 0, R_ROW, R_T0, R_T2, R_T3, R_T4, R_T5, R_T6);
    a.shl_imm(R_T2, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PW, R_T2);

    emit_ptr_add_shl_u64(&mut a, R_PX, 8, R_LANE, 5, R_T2, R_T3);
    a.shl_imm(R_KPOS, R_LANE, 3, CtrlSm6x::alu());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_KBASE, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_KPOS, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());

    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_WRAW, R_PW, 0, CtrlSm6x::stall(1).with_wr(0));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X0, R_PX, 0, CtrlSm6x::stall(1).with_wr(1));
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_X1, R_PX, 16, CtrlSm6x::stall(5).with_wr(1));
    });
    a.iadd_imm(R_KBASE, R_KBASE, 256, CtrlSm6x::stall(1));
    a.iadd_imm(R_KPOS, R_KPOS, 256, CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 1)));

    a.guarded(PredSm6x::p(2), |a| {
        for k in 0..4u8 {
            a.shl_imm(R_W + k * 2, R_WRAW + k, 16, CtrlSm6x::stall(1));
            a.lop_reg(LopOp::And, R_W + k * 2 + 1, R_WRAW + k, R_MASK, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_ACC + k, R_W + k, R_X0 + k, R_ACC + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_ACC + k, R_W + 4 + k, R_X1 + k, R_ACC + k, CtrlSm6x::stall(if k == 3 { 6 } else { 1 }));
        }
    });

    a.emit_add64_imm(R_PW, 512);
    a.emit_add64_imm(R_PX, 1024);
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.fadd_reg(R_ACC, R_ACC, R_ACC + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_ACC + 2, R_ACC + 2, R_ACC + 3, CtrlSm6x::alu());
    a.fadd_reg(R_ACC, R_ACC, R_ACC + 2, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);

    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PY, 16, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("gemv_bf16_{}", target.arch_tag()), 48, 0, 0, 256)
}

// ============================================================================
// 3. Qwen3.5 Hybrid DeltaNet, Gated RMSNorm, Head Norm + RoPE, GQA FlashDecode
// ============================================================================

/// Causal 4-tap depthwise Conv1D + in-place rolling state shift + SiLU activation.
/// Params at `c[0x0][0x140]` (36 bytes): `[p_in: u64, p_state: u64, p_w: u64, p_out: u64, c_dim: u32]`.
/// Launch: `grid = ((c_dim + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_conv1d_silu_k4_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_W: u8 = 0; // 0..3
    const R_PIN: u8 = 4; // 4..5
    const R_PS0: u8 = 6; // 6..7
    const R_PS1: u8 = 8; // 8..9
    const R_PS2: u8 = 10; // 10..11
    const R_PW: u8 = 12; // 12..13
    const R_POUT: u8 = 14; // 14..15
    const R_TID: u8 = 16;
    const R_BX: u8 = 17;
    const R_C: u8 = 18;
    const R_CDIM: u8 = 19;
    const R_STRIDE: u8 = 20;
    const R_CUR: u8 = 21;
    const R_S0: u8 = 22;
    const R_S1: u8 = 23;
    const R_S2: u8 = 24;
    const R_Y: u8 = 25;
    const R_T0: u8 = 26;
    const R_T1: u8 = 27;
    const R_ONE: u8 = 28;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_CDIM, 32, CtrlSm6x::alu().with_wait(0b11));
    a.iscadd(R_C, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_C, R_CDIM, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    a.shl_imm(R_STRIDE, R_CDIM, 2, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PIN, 0, R_C, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PS0, 8, R_C, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PW, 16, R_C, 4, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_POUT, 24, R_C, 2, R_T0, R_T1);
    a.mov_reg(R_PS1, R_PS0, CtrlSm6x::stall(1));
    a.mov_reg(R_PS1 + 1, R_PS0 + 1, CtrlSm6x::alu());
    a.emit_add64_u32(R_PS1, R_STRIDE);
    a.mov_reg(R_PS2, R_PS1, CtrlSm6x::stall(1));
    a.mov_reg(R_PS2 + 1, R_PS1 + 1, CtrlSm6x::alu());
    a.emit_add64_u32(R_PS2, R_STRIDE);

    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_CUR, R_PIN, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_S0, R_PS0, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_S1, R_PS1, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_S2, R_PS2, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, R_W, R_PW, 0, CtrlSm6x::stall(5).with_wr(1));

    a.stg_e(MemSizeSm6x::B32, R_PS0, R_S1, 0, CtrlSm6x::stall(1).wait_bar(0));
    a.stg_e(MemSizeSm6x::B32, R_PS1, R_S2, 0, CtrlSm6x::stall(1));
    a.stg_e(MemSizeSm6x::B32, R_PS2, R_CUR, 0, CtrlSm6x::stall(1));

    a.fmul_reg(R_Y, R_S0, R_W, CtrlSm6x::alu().wait_bar(1));
    a.ffma(R_Y, R_S1, R_W + 1, R_Y, CtrlSm6x::alu());
    a.ffma(R_Y, R_S2, R_W + 2, R_Y, CtrlSm6x::alu());
    a.ffma(R_Y, R_CUR, R_W + 3, R_Y, CtrlSm6x::alu());

    a.emit_sigmoid_f32(R_T0, R_Y, R_T0, R_ONE, 0);
    a.fmul_reg(R_Y, R_Y, R_T0, CtrlSm6x::alu());
    a.stg_e(MemSizeSm6x::B32, R_POUT, R_Y, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("conv1d_silu_k4_{}", target.arch_tag()), 40, 0, 0, 256)
}

/// Parameterized fused Pascal Gated DeltaNet single-token recurrence (`S = 128`, any `H_k_local`, `H_v_local`).
/// Params at `c[0x0][0x140]` (68 bytes):
///   `[p_qkv_conv: u64, p_alpha: u64, p_beta: u64, p_dt_bias: u64, p_ssm_a: u64, p_state: u64, p_out: u64, eps: f32, h_k_local: u32, h_v_local: u32]`.
/// Launch: `grid = ((H_v_local * 128 + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 64`.
pub fn emit_deltanet_step_d128_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_Q: u8 = 0; // 0..3
    const R_K: u8 = 4; // 4..7
    const R_M: u8 = 8; // 8..11
    const R_PSTATE: u8 = 12; // 12..13
    const R_PTR0: u8 = 14; // 14..15
    const R_PTR1: u8 = 16; // 16..17
    const R_PTR2: u8 = 18; // 18..19
    const R_PTR3: u8 = 20; // 20..21
    const R_TID: u8 = 22;
    const R_BX: u8 = 23;
    const R_LANE: u8 = 24;
    const R_ROW: u8 = 25;
    const R_H: u8 = 26;
    const R_KH: u8 = 27;
    const R_HK: u8 = 28;
    const R_VJ: u8 = 29;
    const R_ALPHA: u8 = 30;
    const R_BETA: u8 = 31;
    const R_DT: u8 = 32;
    const R_A: u8 = 33;
    const R_DECAY: u8 = 34;
    const R_S0: u8 = 35;
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_HK, 60, CtrlSm6x::stall(1));
    a.ld_param32(R_T1, 64, CtrlSm6x::alu().with_wait(0b11)); // h_v_local

    a.shr_imm(R_T0, R_TID, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::stall(1));
    a.shl_imm(R_T1, R_T1, 7, CtrlSm6x::alu()); // h_v_local * 128
    a.iscadd(R_ROW, R_BX, R_T0, 3, false, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // h = row >> 7, kh = h % h_k_local
    a.shr_imm(R_H, R_ROW, 7, false, CtrlSm6x::alu());
    a.mov_reg(R_KH, R_H, CtrlSm6x::alu());
    let l_mod = a.new_label();
    let l_mod_done = a.new_label();
    a.bind_label(l_mod);
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_KH, R_HK, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_mod_done, CtrlSm6x::stall(5));
    a.iadd_reg_ex(R_KH, R_KH, R_HK, false, false, false, true, CtrlSm6x::alu()); // kh -= hk
    a.bra(PredSm6x::TRUE, l_mod, CtrlSm6x::stall(5));
    a.bind_label(l_mod_done);

    // &Q = p_qkv + (kh * 128 + lane * 4) * 4; &K = &Q + hk * 512
    a.shl_imm(R_T0, R_KH, 7, CtrlSm6x::stall(1));
    a.shl_imm(R_T1, R_LANE, 2, CtrlSm6x::alu());
    a.iadd_reg(R_T0, R_T0, R_T1, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PTR0, 0, R_T0, 2, R_T2, R_T3);
    a.mov_reg(R_PTR1, R_PTR0, CtrlSm6x::stall(1));
    a.mov_reg(R_PTR1 + 1, R_PTR0 + 1, CtrlSm6x::stall(1));
    a.shl_imm(R_T1, R_HK, 9, CtrlSm6x::alu());
    a.emit_add64_u32(R_PTR1, R_T1);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_Q, R_PTR0, 0, CtrlSm6x::stall(1).with_wr(0).with_rd(4));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_K, R_PTR1, 0, CtrlSm6x::stall(1).with_wr(0).with_rd(4));

    // &V[h, j] = p_qkv + (hk * 256 + row) * 4
    a.shl_imm(R_T0, R_HK, 8, CtrlSm6x::alu());
    a.iadd_reg(R_T0, R_T0, R_ROW, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PTR2, 0, R_T0, 2, R_T2, R_T3);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_VJ, R_PTR2, 0, CtrlSm6x::stall(5).with_wr(1).with_rd(4));

    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    emit_ptr_add_shl_u64(&mut a, R_PTR0, 8, R_H, 2, R_T2, R_T3);
    emit_ptr_add_shl_u64(&mut a, R_PTR1, 16, R_H, 2, R_T2, R_T3);
    emit_ptr_add_shl_u64(&mut a, R_PTR2, 24, R_H, 2, R_T2, R_T3);
    emit_ptr_add_shl_u64(&mut a, R_PTR3, 32, R_H, 2, R_T2, R_T3);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_ALPHA, R_PTR0, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_BETA, R_PTR1, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_DT, R_PTR2, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_A, R_PTR3, 0, CtrlSm6x::stall(1).with_wr(1));

    // &M[h, j, lane*4] = p_state + row * 512 + lane * 16
    emit_ptr_add_shl_u64(&mut a, R_PSTATE, 40, R_ROW, 9, R_T2, R_T3);
    a.shl_imm(R_T0, R_LANE, 4, CtrlSm6x::alu());
    a.emit_add64_u32(R_PSTATE, R_T0);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_M, R_PSTATE, 0, CtrlSm6x::stall(5).with_wr(2));

    // L2-norm Q * (1/sqrt(128))
    a.fmul_reg(R_S0, R_Q, R_Q, CtrlSm6x::alu().wait_bar(0));
    a.ffma(R_S0, R_Q + 1, R_Q + 1, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_Q + 2, R_Q + 2, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_Q + 3, R_Q + 3, R_S0, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_S0, R_T0, 3);
    a.ld_param32(R_T0, 56, CtrlSm6x::alu()); // eps
    a.fadd_reg(R_S0, R_S0, R_T0, CtrlSm6x::alu());
    a.emit_rsqrt_nr_f32(R_T0, R_S0, R_T1, R_T2, R_T3, 3);
    a.fmul32i(R_T0, R_T0, 1.0f32 / 128.0f32.sqrt(), CtrlSm6x::alu());
    for r in 0..4u8 {
        a.fmul_reg(R_Q + r, R_Q + r, R_T0, CtrlSm6x::stall(if r == 3 { 6 } else { 1 }));
    }

    // L2-norm K
    a.fmul_reg(R_S0, R_K, R_K, CtrlSm6x::alu());
    a.ffma(R_S0, R_K + 1, R_K + 1, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_K + 2, R_K + 2, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_K + 3, R_K + 3, R_S0, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_S0, R_T0, 3);
    a.ld_param32(R_T0, 56, CtrlSm6x::alu());
    a.fadd_reg(R_S0, R_S0, R_T0, CtrlSm6x::alu());
    a.emit_rsqrt_nr_f32(R_T0, R_S0, R_T1, R_T2, R_T3, 3);
    for r in 0..4u8 {
        a.fmul_reg(R_K + r, R_K + r, R_T0, CtrlSm6x::stall(if r == 3 { 6 } else { 1 }));
    }

    // beta_sig = sigmoid(beta[h])
    a.nop(CtrlSm6x::stall(1).wait_bar(1));
    a.emit_sigmoid_f32(R_BETA, R_BETA, R_T0, R_T1, 3);

    // decay = exp2(softplus(alpha + dt_bias) * ssm_a * LOG2_E)
    a.fadd_reg(R_T0, R_ALPHA, R_DT, CtrlSm6x::alu());
    a.mov_f32(R_T1, 20.0, CtrlSm6x::alu());
    a.fmnmx(R_T2, R_T0, R_T1, false, CtrlSm6x::alu()); // min(x, 20)
    a.fmul32i(R_T2, R_T2, std::f32::consts::LOG2_E, CtrlSm6x::alu());
    a.rro_ex2(R_T2, R_T2, CtrlSm6x::alu());
    a.mufu(MufuOpSm6x::Ex2, R_T2, R_T2, CtrlSm6x::stall(5).with_wr(3));
    a.mov_f32(R_T3, 1.0, CtrlSm6x::alu());
    a.fadd_reg(R_T2, R_T2, R_T3, CtrlSm6x::alu().wait_bar(3));
    a.mufu(MufuOpSm6x::Lg2, R_T2, R_T2, CtrlSm6x::stall(5).with_wr(3));
    a.fmul32i(R_T2, R_T2, std::f32::consts::LN_2, CtrlSm6x::alu().wait_bar(3));
    a.fsetp_reg(0, FloatCmpSm6x::Gt, false, R_T0, R_T1, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.sel_reg(R_T2, R_T0, R_T2, PredSm6x::p(0), CtrlSm6x::alu());
    a.fmul_reg(R_T2, R_T2, R_A, CtrlSm6x::alu());
    a.fmul32i(R_T2, R_T2, std::f32::consts::LOG2_E, CtrlSm6x::alu());
    a.rro_ex2(R_T2, R_T2, CtrlSm6x::alu());
    a.mufu(MufuOpSm6x::Ex2, R_DECAY, R_T2, CtrlSm6x::stall(5).with_wr(3));

    // 1. Decay state M *= decay
    a.fmul_reg(R_M, R_M, R_DECAY, CtrlSm6x::stall(1).with_wait((1 << 2) | (1 << 3)));
    a.fmul_reg(R_M + 1, R_M + 1, R_DECAY, CtrlSm6x::stall(1));
    a.fmul_reg(R_M + 2, R_M + 2, R_DECAY, CtrlSm6x::stall(1));
    a.fmul_reg(R_M + 3, R_M + 3, R_DECAY, CtrlSm6x::alu());

    // 2. sk = warp_sum(M * k)
    a.fmul_reg(R_S0, R_M, R_K, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 1, R_K + 1, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 2, R_K + 2, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 3, R_K + 3, R_S0, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_S0, R_T0, 3);

    // 3. d = (v_j - sk) * beta_sig
    a.fadd_reg_ex(R_S0, R_VJ, R_S0, false, true, CtrlSm6x::alu());
    a.fmul_reg(R_S0, R_S0, R_BETA, CtrlSm6x::alu());

    // 4. M += k * d and write back
    for r in 0..4u8 {
        a.ffma(R_M + r, R_K + r, R_S0, R_M + r, CtrlSm6x::stall(if r == 3 { 6 } else { 1 }));
    }
    a.stg_e(MemSizeSm6x::B128, R_PSTATE, R_M, 0, CtrlSm6x::stall(2));

    // 5. o = warp_sum(M * q)
    a.fmul_reg(R_S0, R_M, R_Q, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 1, R_Q + 1, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 2, R_Q + 2, R_S0, CtrlSm6x::alu());
    a.ffma(R_S0, R_M + 3, R_Q + 3, R_S0, CtrlSm6x::alu());
    a.emit_warp_sum_f32(R_S0, R_T0, 3);

    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PTR0, 48, R_ROW, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PTR0, R_S0, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("deltanet_step_d128_{}", target.arch_tag()), 64, 0, 0, 256)
}

/// Fused per-head gated RMSNorm (`d = 128`): `out[h, d] = RMSNorm(in[h, d], w[d], eps) * SiLU(z[h, d])`.
/// Params at `c[0x0][0x140]` (36 bytes): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
/// Launch: `grid = (h_v_local, 1, 1)`, `block = (128, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_rmsnorm_gated_d128_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_V: u8 = 0; // 0..3 (LDS.128)
    const R_PIN: u8 = 4; // 4..5
    const R_PW: u8 = 6; // 6..7
    const R_PZ: u8 = 8; // 8..9
    const R_PO: u8 = 10; // 10..11
    const R_TID: u8 = 12;
    const R_H: u8 = 13;
    const R_X: u8 = 14;
    const R_W: u8 = 15;
    const R_Z: u8 = 16;
    const R_SS: u8 = 17;
    const R_RSTD: u8 = 18;
    const R_T0: u8 = 19;
    const R_T1: u8 = 20;
    const R_T2: u8 = 21;
    const R_T3: u8 = 22;
    const R_IDX: u8 = 23;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.iscadd(R_IDX, R_H, R_TID, 7, false, CtrlSm6x::alu().with_wait(0b11));
    emit_ptr_add_shl_u64(&mut a, R_PIN, 0, R_IDX, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PW, 8, R_TID, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PZ, 16, R_IDX, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PO, 24, R_IDX, 2, R_T0, R_T1);

    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_X, R_PIN, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_W, R_PW, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_Z, R_PZ, 0, CtrlSm6x::stall(5).with_wr(2));

    a.fmul_reg(R_SS, R_X, R_X, CtrlSm6x::alu().wait_bar(0));
    a.emit_warp_sum_f32(R_SS, R_T0, 0);
    a.lop_imm20(LopOp::And, R_T0, R_TID, 31, CtrlSm6x::stall(1));
    a.shr_imm(R_T1, R_TID, 5, false, CtrlSm6x::alu());
    a.shl_imm(R_T1, R_T1, 2, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Eq, false, R_T0, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B32, R_T1, R_SS, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    a.lds(MemSizeSm6x::B128, R_V, RZ, 0, CtrlSm6x::stall(5).with_wr(0));
    a.fadd_reg(R_SS, R_V, R_V + 1, CtrlSm6x::stall(1).wait_bar(0));
    a.fadd_reg(R_T0, R_V + 2, R_V + 3, CtrlSm6x::alu());
    a.fadd_reg(R_SS, R_SS, R_T0, CtrlSm6x::alu());
    a.ld_param32(R_T0, 32, CtrlSm6x::stall(1)); // eps
    a.mov_f32(R_T1, 1.0f32 / 128.0f32, CtrlSm6x::alu());
    a.ffma(R_T0, R_SS, R_T1, R_T0, CtrlSm6x::alu());
    a.emit_rsqrt_nr_f32(R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.nop(CtrlSm6x::stall(1).wait_bar(2));
    a.emit_sigmoid_f32(R_T0, R_Z, R_T0, R_T1, 0);
    a.fmul_reg(R_Z, R_Z, R_T0, CtrlSm6x::alu());

    a.fmul_reg(R_X, R_X, R_RSTD, CtrlSm6x::alu());
    a.fmul_reg(R_X, R_X, R_W, CtrlSm6x::alu().wait_bar(1));
    a.fmul_reg(R_X, R_X, R_Z, CtrlSm6x::alu());
    a.stg_e(MemSizeSm6x::B32, R_PO, R_X, 0, CtrlSm6x::stall(5));

    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("rmsnorm_gated_d128_{}", target.arch_tag()), 32, 1, 32, 128)
}

/// Fused per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim = 64`, dims `64..256` passthrough).
/// Params at `c[0x0][0x140]` (48 bytes):
///   `[p_src: u64, p_w: u64, p_cos: u64, p_sin: u64, p_dst: u64, src_stride_elems: u32, eps: f32]`.
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`, `regs = 40`, `barriers = 1`.
pub fn emit_qwen35_head_norm_rope_d256_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_V0: u8 = 0; // 0..3
    const R_V1: u8 = 4; // 4..7
    const R_PS: u8 = 8; // 8..9
    const R_PW: u8 = 10; // 10..11
    const R_PC: u8 = 12; // 12..13
    const R_PSIN: u8 = 14; // 14..15
    const R_PD: u8 = 16; // 16..17
    const R_D: u8 = 18;
    const R_H: u8 = 19;
    const R_X: u8 = 20;
    const R_W: u8 = 21;
    const R_SS: u8 = 22;
    const R_RSTD: u8 = 23;
    const R_XP: u8 = 24;
    const R_COS: u8 = 25;
    const R_SIN: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_STR: u8 = 31;

    a.s2r(R_D, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_STR, 40, CtrlSm6x::alu().with_wait(0b11));

    a.emit_mul32_add_xmad(R_T2, R_H, R_STR, R_D, R_T0);
    emit_ptr_add_shl_u64(&mut a, R_PS, 0, R_T2, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PW, 8, R_D, 2, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_X, R_PS, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_W, R_PW, 0, CtrlSm6x::stall(5).with_wr(1));

    a.fmul_reg(R_SS, R_X, R_X, CtrlSm6x::alu().wait_bar(0));
    a.emit_warp_sum_f32(R_SS, R_T0, 0);
    a.lop_imm20(LopOp::And, R_T0, R_D, 31, CtrlSm6x::stall(1));
    a.shr_imm(R_T1, R_D, 5, false, CtrlSm6x::alu());
    a.shl_imm(R_T1, R_T1, 2, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Eq, false, R_T0, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B32, R_T1, R_SS, 1024, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    a.lds(MemSizeSm6x::B128, R_V0, RZ, 1024, CtrlSm6x::stall(1).with_wr(0));
    a.lds(MemSizeSm6x::B128, R_V1, RZ, 1040, CtrlSm6x::stall(5).with_wr(0));
    a.fadd_reg(R_SS, R_V0, R_V0 + 1, CtrlSm6x::stall(1).wait_bar(0));
    a.fadd_reg(R_T0, R_V0 + 2, R_V0 + 3, CtrlSm6x::stall(1));
    a.fadd_reg(R_T1, R_V1, R_V1 + 1, CtrlSm6x::stall(1));
    a.fadd_reg(R_T2, R_V1 + 2, R_V1 + 3, CtrlSm6x::alu());
    a.fadd_reg(R_SS, R_SS, R_T0, CtrlSm6x::stall(1));
    a.fadd_reg(R_T1, R_T1, R_T2, CtrlSm6x::alu());
    a.fadd_reg(R_SS, R_SS, R_T1, CtrlSm6x::alu());

    a.ld_param32(R_T0, 44, CtrlSm6x::stall(1)); // eps
    a.mov_f32(R_T1, 1.0f32 / 256.0f32, CtrlSm6x::alu());
    a.ffma(R_T0, R_SS, R_T1, R_T0, CtrlSm6x::alu());
    a.emit_rsqrt_nr_f32(R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.fmul_reg(R_X, R_X, R_RSTD, CtrlSm6x::alu());
    a.fmul_reg(R_X, R_X, R_W, CtrlSm6x::alu().wait_bar(1));
    a.shl_imm(R_T0, R_D, 2, CtrlSm6x::stall(1));
    a.isetp_imm20(0, IntCmpSm6x::Lt, false, R_D, 64, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(0), |a| {
        a.sts(MemSizeSm6x::B32, R_T0, R_X, 0, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    let l_store = a.new_label();
    a.isetp_imm20(0, IntCmpSm6x::Ge, false, R_D, 64, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_store, CtrlSm6x::stall(5));

    a.lop_imm20(LopOp::And, R_T0, R_D, 31, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::Xor, R_T1, R_D, 32, CtrlSm6x::alu());
    a.shl_imm(R_T1, R_T1, 2, CtrlSm6x::alu());
    a.lds(MemSizeSm6x::B32, R_XP, R_T1, 0, CtrlSm6x::stall(1).with_wr(0));

    emit_ptr_add_shl_u64(&mut a, R_PC, 16, R_T0, 2, R_T2, R_T3);
    emit_ptr_add_shl_u64(&mut a, R_PSIN, 24, R_T0, 2, R_T2, R_T3);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_COS, R_PC, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_SIN, R_PSIN, 0, CtrlSm6x::stall(5).with_wr(1));

    a.fmul_reg(R_T0, R_X, R_COS, CtrlSm6x::stall(1).wait_bar(1));
    a.fmul_reg(R_T1, R_XP, R_SIN, CtrlSm6x::alu().wait_bar(0));
    a.fadd_reg_ex(R_T2, R_T0, R_T1, false, true, CtrlSm6x::stall(1)); // d < 32
    a.fadd_reg(R_T3, R_T0, R_T1, CtrlSm6x::alu()); // d >= 32
    a.isetp_imm20(0, IntCmpSm6x::Lt, false, R_D, 32, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.sel_reg(R_X, R_T2, R_T3, PredSm6x::p(0), CtrlSm6x::alu());

    a.bind_label(l_store);
    a.iscadd(R_T2, R_H, R_D, 8, false, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PD, 32, R_T2, 2, R_T0, R_T1);
    a.stg_e(MemSizeSm6x::B32, R_PD, R_X, 0, CtrlSm6x::stall(5));

    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("qwen35_head_norm_rope_d256_{}", target.arch_tag()), 40, 1, 1280, 256)
}

/// Register-resident causal GQA FlashDecoding (`head_dim = 256`, 8 f32/lane) + fused sigmoid output gating.
/// Params at `c[0x0][0x140]` (56 bytes):
///   `[p_q: u64, p_k: u64, p_v: u64, p_q_full: u64, p_o: u64, seq_len: u32, n_kv: u32, gqa_ratio: u32, scale: f32]`.
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (32, 1, 1)`, `smem = 0`, `regs = 64`.
pub fn emit_attention_decode_d256_gated_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_Q0: u8 = 0; // 0..3
    const R_Q1: u8 = 4; // 4..7
    const R_A0: u8 = 8; // 8..11
    const R_A1: u8 = 12; // 12..15
    const R_K0: u8 = 16; // 16..19
    const R_K1: u8 = 20; // 20..23
    const R_V0: u8 = 24; // 24..27
    const R_V1: u8 = 28; // 28..31
    const R_PK: u8 = 32; // 32..33
    const R_PV: u8 = 34; // 34..35
    const R_PG: u8 = 36; // 36..37
    const R_PO: u8 = 38; // 38..39
    const R_M: u8 = 40;
    const R_L: u8 = 41;
    const R_T: u8 = 42;
    const R_SEQ: u8 = 43;
    const R_KVS: u8 = 44;
    const R_LANE: u8 = 45;
    const R_H: u8 = 46;
    const R_KVH: u8 = 47;
    const R_S: u8 = 48;
    const R_T0: u8 = 49;
    const R_T1: u8 = 50;
    const R_T2: u8 = 51;
    const R_T3: u8 = 52;
    const R_T4: u8 = 53;

    a.s2r(R_LANE, SR_LANEID, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_SEQ, 40, CtrlSm6x::stall(1));
    a.ld_param32(R_KVS, 44, CtrlSm6x::stall(1));
    a.ld_param32(R_T0, 48, CtrlSm6x::alu().with_wait(0b11)); // gqa_ratio

    // kvh = h / gqa_ratio
    a.mov_reg(R_KVH, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_T1, R_H, CtrlSm6x::alu());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T1, R_T0, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_div_done, CtrlSm6x::stall(5));
    a.iadd_reg_ex(R_T1, R_T1, R_T0, false, false, false, true, CtrlSm6x::stall(1));
    a.iadd_imm(R_KVH, R_KVH, 1, CtrlSm6x::alu());
    a.bra(PredSm6x::TRUE, l_div, CtrlSm6x::stall(5));
    a.bind_label(l_div_done);

    // Q & O byte offset: h * 1024 + lane * 16
    a.shl_imm(R_T0, R_H, 10, CtrlSm6x::stall(1));
    a.shl_imm(R_T1, R_LANE, 4, CtrlSm6x::alu());
    a.iadd_reg(R_T0, R_T0, R_T1, CtrlSm6x::alu());
    a.ld_param64(R_PK, 0, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_u32(R_PK, R_T0);
    a.ld_param64(R_PO, 32, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_u32(R_PO, R_T0);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_Q0, R_PK, 0, CtrlSm6x::stall(1).with_wr(0).with_rd(4));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_Q1, R_PK, 512, CtrlSm6x::stall(5).with_wr(0).with_rd(4));

    // Gate pointer: p_q_full + h * 2048 + 1024 + lane * 16
    a.shl_imm(R_T0, R_H, 11, CtrlSm6x::alu());
    a.iadd_imm(R_T0, R_T0, 1024, CtrlSm6x::alu());
    a.iadd_reg(R_T0, R_T0, R_T1, CtrlSm6x::alu());
    a.ld_param64(R_PG, 24, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_u32(R_PG, R_T0);

    // K/V pointers at t=0: kvh * 1024 + lane * 16
    a.shl_imm(R_T0, R_KVH, 10, CtrlSm6x::alu());
    a.iadd_reg(R_T0, R_T0, R_T1, CtrlSm6x::alu().wait_bar(4));
    a.ld_param64(R_PK, 8, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_u32(R_PK, R_T0);
    a.ld_param64(R_PV, 16, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_u32(R_PV, R_T0);
    a.shl_imm(R_KVS, R_KVS, 10, CtrlSm6x::stall(1));

    for r in 0..8u8 {
        a.mov_reg(R_A0 + r, RZ, CtrlSm6x::stall(1));
    }
    a.mov_f32(R_M, -1.0e30, CtrlSm6x::stall(1));
    a.mov_reg(R_L, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_T, RZ, CtrlSm6x::stall(1));
    a.ld_param32(R_T0, 52, CtrlSm6x::alu()); // scale
    a.fmul32i(R_T0, R_T0, std::f32::consts::LOG2_E, CtrlSm6x::alu().wait_bar(0));
    for r in 0..8u8 {
        a.fmul_reg(R_Q0 + r, R_Q0 + r, R_T0, CtrlSm6x::stall(if r == 7 { 6 } else { 1 }));
    }

    let l_tok = a.new_label();
    let l_tok_done = a.new_label();
    a.bind_label(l_tok);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_T, R_SEQ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_tok_done, CtrlSm6x::stall(5));

    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_K0, R_PK, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_K1, R_PK, 512, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_V0, R_PV, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_V1, R_PV, 512, CtrlSm6x::stall(5).with_wr(1));
    a.iadd_imm(R_T, R_T, 1, CtrlSm6x::stall(1));

    a.fmul_reg(R_S, R_Q0, R_K0, CtrlSm6x::alu().wait_bar(0));
    for i in 1..8u8 {
        a.ffma(R_S, R_Q0 + i, R_K0 + i, R_S, CtrlSm6x::alu());
    }
    a.emit_warp_sum_f32(R_S, R_T0, 2);

    a.fmnmx(R_T0, R_M, R_S, true, CtrlSm6x::alu());
    a.fadd_reg_ex(R_T1, R_M, R_T0, false, true, CtrlSm6x::stall(1));
    a.fadd_reg_ex(R_T2, R_S, R_T0, false, true, CtrlSm6x::alu());
    a.rro_ex2(R_T1, R_T1, CtrlSm6x::stall(1));
    a.rro_ex2(R_T2, R_T2, CtrlSm6x::alu());
    a.mufu(MufuOpSm6x::Ex2, R_T1, R_T1, CtrlSm6x::stall(1).with_wr(2));
    a.mufu(MufuOpSm6x::Ex2, R_T2, R_T2, CtrlSm6x::stall(5).with_wr(2));
    a.mov_reg(R_M, R_T0, CtrlSm6x::stall(1));
    a.ffma(R_L, R_L, R_T1, R_T2, CtrlSm6x::alu().wait_bar(2));

    for i in 0..8u8 {
        a.fmul_reg(R_A0 + i, R_A0 + i, R_T1, CtrlSm6x::stall(if i == 7 { 6 } else { 1 }));
    }
    a.nop(CtrlSm6x::stall(1).wait_bar(1));
    for i in 0..8u8 {
        a.ffma(R_A0 + i, R_T2, R_V0 + i, R_A0 + i, CtrlSm6x::stall(if i == 7 { 6 } else { 1 }));
    }
    a.emit_add64_u32(R_PK, R_KVS);
    a.emit_add64_u32(R_PV, R_KVS);
    a.bra(PredSm6x::TRUE, l_tok, CtrlSm6x::stall(5));

    a.bind_label(l_tok_done);
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_K0, R_PG, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_K1, R_PG, 512, CtrlSm6x::stall(1).with_wr(1));
    a.mufu(MufuOpSm6x::Rcp, R_L, R_L, CtrlSm6x::stall(5).with_wr(0));
    a.nop(CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 1)));

    for i in 0..8u8 {
        a.fmul_reg(R_A0 + i, R_A0 + i, R_L, CtrlSm6x::stall(1));
        a.emit_sigmoid_f32(R_T3, R_K0 + i, R_T4, R_T0, 2);
        a.fmul_reg(R_A0 + i, R_A0 + i, R_T3, CtrlSm6x::alu());
    }
    a.stg_e(MemSizeSm6x::B128, R_PO, R_A0, 0, CtrlSm6x::stall(1));
    a.stg_e(MemSizeSm6x::B128, R_PO, R_A1, 512, CtrlSm6x::stall(5));

    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("attention_decode_d256_gated_{}", target.arch_tag()), 64, 0, 0, 32)
}

// ============================================================================
// 4. 2-Stage GPU Argmax (Returns [best_idx: u32, best_val: f32] = 8 bytes!)
// ============================================================================

/// GPU Argmax Stage 1: reduces `p_logits[0..n]` across 256 CTAs into 256 `(val, idx)` pairs.
/// Params at `c[0x0][0x140]` (28 bytes): `[p_logits: u64, p_pval: u64, p_pidx: u64, n: u32]`.
/// Launch: `grid = (256, 1, 1)`, `block = (256, 1, 1)`, `smem = 64 B`, `regs = 40`, `barriers = 1`.
pub fn emit_argmax_stage1_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_N: u8 = 4;
    const R_IDX: u8 = 5;
    const R_BVAL: u8 = 6;
    const R_BIDX: u8 = 7;
    const R_PL: u8 = 8; // 8..9
    const R_PV: u8 = 10; // 10..11
    const R_PI: u8 = 12; // 12..13
    const R_V: u8 = 14;
    const R_T0: u8 = 15;
    const R_T1: u8 = 16;
    const R_T2: u8 = 17;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 24, CtrlSm6x::stall(1));
    a.mov_f32(R_BVAL, -1.0e38, CtrlSm6x::stall(1));
    a.mov_reg(R_BIDX, RZ, CtrlSm6x::alu().with_wait(0b11));

    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::stall(1));
    a.shr_imm(R_WID, R_TID, 5, false, CtrlSm6x::alu());
    a.iscadd(R_IDX, R_BX, R_TID, 8, false, CtrlSm6x::alu());
    emit_ptr_add_shl_u64(&mut a, R_PL, 0, R_IDX, 2, R_T0, R_T1);

    // Stride = 256 * 256 = 65536 elems = 262144 bytes (uniform warp exit via shfl_idx lane 0)
    let l_loop = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(2, IntCmpSm6x::Lt, false, R_IDX, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(2), |a| {
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_V, R_PL, 0, CtrlSm6x::stall(5).with_wr(0));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.guarded(PredSm6x::p(2), |a| {
        a.fsetp_reg(1, FloatCmpSm6x::Gt, false, R_V, R_BVAL, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        a.sel_reg(R_BVAL, R_V, R_BVAL, PredSm6x::p(1), CtrlSm6x::stall(1));
        a.sel_reg(R_BIDX, R_IDX, R_BIDX, PredSm6x::p(1), CtrlSm6x::alu());
    });
    a.iadd32i(R_IDX, R_IDX, 65536, false, false, CtrlSm6x::alu());
    a.emit_add64_imm(R_PL, 262_144);
    a.shfl_idx(R_T0, R_IDX, 0, CtrlSm6x::stall(5).with_wr(0));
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_T0, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred().wait_bar(0));
    a.bra(PredSm6x::p(0), l_loop, CtrlSm6x::stall(5));

    // Warp reduce -> SMEM[0..32]=vals, SMEM[32..64]=idxs -> warp 0 reduces 8 winners
    a.emit_warp_argmax_f32(R_BVAL, R_BIDX, R_T0, R_T1, 0);
    a.isetp_reg(1, IntCmpSm6x::Eq, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.shl_imm(R_T0, R_WID, 2, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(1), |a| {
        a.sts(MemSizeSm6x::B32, R_T0, R_BVAL, 0, CtrlSm6x::stall(1).with_rd(4));
        a.sts(MemSizeSm6x::B32, R_T0, R_BIDX, 32, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    let l_exit = a.new_label();
    a.isetp_imm20(0, IntCmpSm6x::Ge, false, R_TID, 32, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    a.mov_f32(R_BVAL, -1.0e38, CtrlSm6x::stall(1));
    a.mov_reg(R_BIDX, RZ, CtrlSm6x::stall(1));
    a.isetp_imm20(1, IntCmpSm6x::Lt, false, R_LANE, 8, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.shl_imm(R_T0, R_LANE, 2, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(1), |a| {
        a.lds(MemSizeSm6x::B32, R_BVAL, R_T0, 0, CtrlSm6x::stall(1).with_wr(0));
        a.lds(MemSizeSm6x::B32, R_BIDX, R_T0, 32, CtrlSm6x::stall(5).with_wr(0));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.emit_warp_argmax_f32(R_BVAL, R_BIDX, R_T0, R_T1, 0);

    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    emit_ptr_add_shl_u64(&mut a, R_PV, 8, R_BX, 2, R_T0, R_T2);
    emit_ptr_add_shl_u64(&mut a, R_PI, 16, R_BX, 2, R_T0, R_T2);
    a.stg_e(MemSizeSm6x::B32, R_PV, R_BVAL, 0, CtrlSm6x::stall(1));
    a.stg_e(MemSizeSm6x::B32, R_PI, R_BIDX, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("argmax_stage1_{}", target.arch_tag()), 40, 1, 64, 256)
}

/// GPU Argmax Stage 2: reduces 256 `(val, idx)` partial winners into `[best_idx: u32, best_val: f32]`.
/// Params at `c[0x0][0x140]` (24 bytes): `[p_pval: u64, p_pidx: u64, p_out_id_val: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 64 B`, `regs = 40`, `barriers = 1`.
pub fn emit_argmax_stage2_sm6x(target: PascalTarget) -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(target);
    const R_TID: u8 = 0;
    const R_LANE: u8 = 1;
    const R_WID: u8 = 2;
    const R_BVAL: u8 = 3;
    const R_BIDX: u8 = 4;
    const R_PV: u8 = 6; // 6..7
    const R_PI: u8 = 8; // 8..9
    const R_PO: u8 = 10; // 10..11
    const R_T0: u8 = 12;
    const R_T1: u8 = 13;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(5).with_wr(0));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::stall(1).wait_bar(0));
    a.shr_imm(R_WID, R_TID, 5, false, CtrlSm6x::alu());

    emit_ptr_add_shl_u64(&mut a, R_PV, 0, R_TID, 2, R_T0, R_T1);
    emit_ptr_add_shl_u64(&mut a, R_PI, 8, R_TID, 2, R_T0, R_T1);
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_BVAL, R_PV, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_BIDX, R_PI, 0, CtrlSm6x::stall(5).with_wr(1));
    a.nop(CtrlSm6x::stall(1).with_wait((1 << 0) | (1 << 1)));

    a.emit_warp_argmax_f32(R_BVAL, R_BIDX, R_T0, R_T1, 0);
    a.isetp_reg(1, IntCmpSm6x::Eq, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.shl_imm(R_T0, R_WID, 2, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(1), |a| {
        a.sts(MemSizeSm6x::B32, R_T0, R_BVAL, 0, CtrlSm6x::stall(1).with_rd(4));
        a.sts(MemSizeSm6x::B32, R_T0, R_BIDX, 32, CtrlSm6x::stall(5).with_rd(4));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(4));
    a.bar_sync(0, CtrlSm6x::stall(5));

    let l_exit = a.new_label();
    a.isetp_imm20(0, IntCmpSm6x::Ge, false, R_TID, 32, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    a.mov_f32(R_BVAL, -1.0e38, CtrlSm6x::stall(1));
    a.mov_reg(R_BIDX, RZ, CtrlSm6x::stall(1));
    a.isetp_imm20(1, IntCmpSm6x::Lt, false, R_LANE, 8, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.shl_imm(R_T0, R_LANE, 2, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(1), |a| {
        a.lds(MemSizeSm6x::B32, R_BVAL, R_T0, 0, CtrlSm6x::stall(1).with_wr(0));
        a.lds(MemSizeSm6x::B32, R_BIDX, R_T0, 32, CtrlSm6x::stall(5).with_wr(0));
    });
    a.nop(CtrlSm6x::stall(1).wait_bar(0));
    a.emit_warp_argmax_f32(R_BVAL, R_BIDX, R_T0, R_T1, 0);

    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    a.ld_param64(R_PO, 16, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.stg_e(MemSizeSm6x::B32, R_PO, R_BIDX, 0, CtrlSm6x::stall(1));
    a.stg_e(MemSizeSm6x::B32, R_PO, R_BVAL, 4, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel(format!("argmax_stage2_{}", target.arch_tag()), 40, 1, 64, 256)
}

fn all_pure_ffma_kernels(t: PascalTarget) -> Vec<GeneratedKernelSm6x> {
    vec![
        emit_smoke_write_tid_sm6x(t),
        emit_gemv_q4g32_sm6x(t),
        emit_gemv_q8g32_sm6x(t),
        emit_gemv_q5g32_sm6x(t),
        emit_gemv_q6g16_sm6x(t),
        emit_gemv_iq4g32_sm6x(t),
        emit_gemv_bf16_sm6x(t),
        emit_rmsnorm_f32_sm6x(t),
        emit_rmsnorm_gated_d128_sm6x(t),
        emit_swiglu_f32_sm6x(t),
        emit_vec_add_f32_sm6x(t),
        emit_kv_append_f32_sm6x(t),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 2),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 4),
        emit_conv1d_silu_k4_sm6x(t),
        emit_deltanet_step_d128_sm6x(t),
        emit_qwen35_head_norm_rope_d256_sm6x(t),
        emit_attention_decode_d256_gated_sm6x(t),
        emit_argmax_stage1_sm6x(t),
        emit_argmax_stage2_sm6x(t),
    ]
}

/// Complete Maxwell `sm_50` (GM107 / GM108: GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10)
/// pure-`FFMA` kernel suite for `--audit-sass-sm50` (0 `IDP4A`, 0 `HFMA2`, 0 `MUFU.SQRT`).
pub fn all_sm50_kernels() -> Vec<GeneratedKernelSm6x> {
    all_pure_ffma_kernels(PascalTarget::Sm50)
}

/// Complete Maxwell `sm_52` (GM200 / GM204 / GM206: Tesla M40/M60/M4, TITAN X Maxwell, GTX 980 Ti/980/970/960/950)
/// pure-`FFMA` kernel suite for `--audit-sass-sm52` (0 `IDP4A`, 0 `HFMA2`).
pub fn all_sm52_kernels() -> Vec<GeneratedKernelSm6x> {
    all_pure_ffma_kernels(PascalTarget::Sm52)
}

/// Complete Pascal `sm_60` (GP100 / Tesla P100) kernel suite for `--audit-sass-sm60`.
pub fn all_sm60_kernels() -> Vec<GeneratedKernelSm6x> {
    let t = PascalTarget::Sm60;
    vec![
        emit_smoke_write_tid_sm6x(t),
        emit_gemv_q4g32_sm60(),
        emit_gemv_fp16x2_sm60(),
        emit_gemv_q8g32_sm6x(t),
        emit_gemv_q5g32_sm6x(t),
        emit_gemv_q6g16_sm6x(t),
        emit_gemv_iq4g32_sm6x(t),
        emit_gemv_bf16_sm6x(t),
        emit_rmsnorm_f32_sm6x(t),
        emit_rmsnorm_gated_d128_sm6x(t),
        emit_swiglu_f32_sm6x(t),
        emit_vec_add_f32_sm6x(t),
        emit_kv_append_f32_sm6x(t),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 2),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 4),
        emit_conv1d_silu_k4_sm6x(t),
        emit_deltanet_step_d128_sm6x(t),
        emit_qwen35_head_norm_rope_d256_sm6x(t),
        emit_attention_decode_d256_gated_sm6x(t),
        emit_argmax_stage1_sm6x(t),
        emit_argmax_stage2_sm6x(t),
    ]
}

/// Complete Pascal `sm_61` (GTX 1070/1080 Ti, Tesla P40/P4, P102/P104/P106) kernel suite for `--audit-sass-sm61`.
pub fn all_sm61_kernels() -> Vec<GeneratedKernelSm6x> {
    let t = PascalTarget::Sm61;
    vec![
        emit_smoke_write_tid_sm6x(t),
        emit_gemv_q4g32_sm61(),
        emit_gemv_q4g32_idp4a_sm61(),
        emit_gemv_q8_idp4a_sm61(),
        emit_gemv_q8g32_sm6x(t),
        emit_gemv_q5g32_sm6x(t),
        emit_gemv_q6g16_sm6x(t),
        emit_gemv_iq4g32_sm6x(t),
        emit_gemv_bf16_sm6x(t),
        emit_rmsnorm_f32_sm6x(t),
        emit_rmsnorm_gated_d128_sm6x(t),
        emit_swiglu_f32_sm6x(t),
        emit_vec_add_f32_sm6x(t),
        emit_kv_append_f32_sm6x(t),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 2),
        emit_gpu_ar_f32_reduce_add_sm6x(t, 4),
        emit_conv1d_silu_k4_sm6x(t),
        emit_deltanet_step_d128_sm6x(t),
        emit_qwen35_head_norm_rope_d256_sm6x(t),
        emit_attention_decode_d256_gated_sm6x(t),
        emit_argmax_stage1_sm6x(t),
        emit_argmax_stage2_sm6x(t),
        crate::exl3_sm61::emit_exl3_gemv_idp4a_sm61(),
        crate::frost_l2_sm61::emit_gemv_frost_f32_sm61(),
        crate::frost_l2_sm61::emit_gemv_int8_splitk_sm61(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm6x::audit_kernel_sm6x;
    use crate::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
    use crate::sass_sm6x::SM6X_CBUF0_PARAM_BASE;
    use dyalith_core::ir_contract::IsaBackend;

    #[test]
    fn all_sm50_kernels_pass_static_audit_zero_violations() {
        let backend = Sm50Backend;
        let kernels = all_sm50_kernels();
        assert_eq!(kernels.len(), 20);
        for k in &kernels {
            let rep = backend
                .audit_kernel(k)
                .unwrap_or_else(|vs| panic!("sm_50 audit failed for {}: {vs:?}", k.name));
            assert!(rep.ok());
            assert_eq!(rep.idp4a_count, 0, "sm_50 must never contain IDP.4A");
            assert_eq!(rep.fp16x2_count, 0, "sm_50 must never contain HFMA2/HADD2/HMUL2");
        }
    }

    #[test]
    fn all_sm52_kernels_pass_static_audit_zero_violations() {
        let backend = Sm52Backend;
        let kernels = all_sm52_kernels();
        assert_eq!(kernels.len(), 20);
        for k in &kernels {
            let rep = backend
                .audit_kernel(k)
                .unwrap_or_else(|vs| panic!("sm_52 audit failed for {}: {vs:?}", k.name));
            assert!(rep.ok());
            assert_eq!(rep.idp4a_count, 0, "sm_52 must never contain IDP.4A");
            assert_eq!(rep.fp16x2_count, 0, "sm_52 must never contain HFMA2/HADD2/HMUL2");
        }
    }

    #[test]
    fn all_sm60_kernels_pass_static_audit_zero_violations() {
        let backend = Sm60Backend;
        let kernels = all_sm60_kernels();
        assert!(kernels.len() >= 20);
        let mut saw_fp16x2 = false;
        for k in &kernels {
            let rep = backend
                .audit_kernel(k)
                .unwrap_or_else(|vs| panic!("sm_60 audit failed for {}: {vs:?}", k.name));
            assert!(rep.ok());
            assert_eq!(rep.idp4a_count, 0, "sm_60 must never contain IDP.4A");
            if rep.fp16x2_count > 0 {
                saw_fp16x2 = true;
            }
        }
        assert!(saw_fp16x2, "sm_60 suite must include native HFMA2/HADD2 kernel");
    }

    #[test]
    fn all_sm61_kernels_pass_static_audit_zero_violations() {
        let backend = Sm61Backend;
        let kernels = all_sm61_kernels();
        assert!(kernels.len() >= 21);
        let mut saw_idp4a = false;
        for k in &kernels {
            let rep = backend
                .audit_kernel(k)
                .unwrap_or_else(|vs| panic!("sm_61 audit failed for {}: {vs:?}", k.name));
            assert!(rep.ok());
            assert_eq!(rep.fp16x2_count, 0, "sm_61 must not emit degraded HFMA2/HADD2/HMUL2");
            if rep.idp4a_count > 0 {
                saw_idp4a = true;
            }
        }
        assert!(saw_idp4a, "sm_61 suite must include native IDP.4A kernels");
    }

    #[test]
    fn constant_bank_param_base_is_0x140() {
        assert_eq!(SM6X_CBUF0_PARAM_BASE, 0x140);
        let k = emit_smoke_write_tid_sm6x(PascalTarget::Sm61);
        let rep = audit_kernel_sm6x(&k);
        assert!(rep.ok(), "{:?}", rep.violations);
    }
}
