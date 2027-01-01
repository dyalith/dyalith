//! Fused / Persistent Volta (`GV100` / `sm_70`) Megakernel SASS Building Blocks.
//!
//! ## Scientific Lineage
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` `MUFU`, `SHFL.BFLY`, SMEM banking, and top-2 reserved GPR rules.
//! - **V. M. Glushkov** (*Sintez tsifrovykh avtomatov*, Moscow, 1962) & **A. P. Ershov**
//!   (*Programming Program for the BESM Computer*, Moscow, 1958) — static machine-code
//!   verification and fused operator scheduling invariants.
//! - **CMU Mirage Persistent Kernel (MPK)** & **Stanford MegaKernels** (2025–2026) — kernel
//!   fusion to collapse HBM round-trips and per-layer launch overhead. See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.
//!
//! ## Emitted Kernels (all verified with 0 violations in `audit_sass.rs`)
//! 1. [`emit_rmsnorm_add_residual_f32_sm70`] — fused `x += residual; y = RMSNorm(x) * w`.
//! 2. [`emit_fused_qkv_split_f32_sm70`] — single-launch split of `[Q | K | V | Z]` rows.
//! 3. [`emit_fused_conv1d_silu_k4_f32_sm70`] — fused causal `Conv1D(K=4)` state shift + `SiLU`.
//! 4. [`emit_k8_append_f32_sm70`] — fused per-64 `INT8` (`K8V4` key) quantization and append.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};

#[inline]
fn emit_add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

/// Fused Residual Add + RMSNorm (`x[r, i] += residual[r, i]`, `y[r, i] = x[r, i] * rstd * w[i]`).
///
/// Param buffer (`c[0][0x160..0x18C]`, 44 B):
/// - `0x160`: `x_inout`  (`u64`, `[M, D]` FP32, updated in place)
/// - `0x168`: `residual` (`u64`, `[M, D]` FP32)
/// - `0x170`: `w`        (`u64`, `[D]` FP32)
/// - `0x178`: `y_out`    (`u64`, `[M, D]` FP32)
/// - `0x180`: `D`        (`u32`)
/// - `0x184`: `inv_D`    (`f32`, `1.0 / D`)
/// - `0x188`: `eps`      (`f32`)
///
/// Launch: `block = 256`, `grid = (M, 1, 1)`, `smem = 32 B`.
pub fn emit_rmsnorm_add_residual_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_RES: u16 = 0x168;
    const P_W: u16 = 0x170;
    const P_Y: u16 = 0x178;
    const P_D: u16 = 0x180;
    const P_INV_D: u16 = 0x184;
    const P_EPS: u16 = 0x188;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX: u8 = 4;
    const R_D: u8 = 5;
    const R_SUMSQ: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_XPTR: u8 = 8;   // 8..9
    const R_RPTR: u8 = 10;  // 10..11
    const R_WPTR: u8 = 12;  // 12..13
    const R_YPTR: u8 = 14;  // 14..15
    const R_XVAL: u8 = 16;
    const R_RVAL: u8 = 17;
    const R_WVAL: u8 = 18;
    const R_T0: u8 = 19;
    const R_T1: u8 = 20;
    const R_T2: u8 = 21;
    const R_T3: u8 = 22;
    const R_C4: u8 = 23;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.mov(R_C4, Src::Imm(4), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Row byte start element index = row * D + tid.
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_X), false, Ctrl::stall(6));
    a.imad_wide(R_RPTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_RES), false, Ctrl::stall(6));

    // Pass 1: x += residual; sumsq += x * x.
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XVAL, R_XPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, R_RVAL, R_RPTR, 0, Ctrl::stall(5).with_wr(1));
        a.fadd(R_XVAL, R_XVAL, Src::Reg(R_RVAL), Ctrl::stall(6).with_wait(0b11));
        a.stg_e(MemSize::B32, R_XPTR, R_XVAL, 0, Ctrl::stall(5));
        a.ffma(R_SUMSQ, R_XVAL, Src::Reg(R_XVAL), Src::Reg(R_SUMSQ), Ctrl::stall(6));
    });
    emit_add_u64_imm(&mut a, R_XPTR, 1024, 1);
    emit_add_u64_imm(&mut a, R_RPTR, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_p1, Ctrl::stall(5));

    // Warp reduction.
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }

    // Cross-warp reduction via 32 B SMEM.
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_SUMSQ, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B32, R_SUMSQ, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T0, RZ, 4, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 8, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 12, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T1), Ctrl::stall(1));

    a.lds(MemSize::B32, R_T0, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 20, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 24, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, RZ, 28, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6));

    // rstd = rsqrt(sumsq * inv_D + eps) — load eps into GPR so FADD stays form=1 reg-reg!
    a.mov(R_T1, Src::Cbuf(0, P_EPS), Ctrl::stall(1));
    a.fmul(R_SUMSQ, R_SUMSQ, Src::Cbuf(0, P_INV_D), Ctrl::stall(6));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T1), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_SUMSQ, Ctrl::stall(5).with_wr(0));

    // Pass 2: y = (x * rstd) * w.
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_X), false, Ctrl::stall(6));
    a.imad_wide(R_YPTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_TID, Src::Reg(R_C4), Src::Cbuf(0, P_W), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6).with_wait(1 << 0));

    let lbl_p2 = a.label();
    a.bind(lbl_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XVAL, R_XPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, R_WVAL, R_WPTR, 0, Ctrl::stall(5).with_wr(1));
        a.fmul(R_XVAL, R_XVAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_XVAL, R_XVAL, Src::Reg(R_WVAL), Ctrl::stall(6).with_wait(1 << 1));
        a.stg_e(MemSize::B32, R_YPTR, R_XVAL, 0, Ctrl::stall(5));
    });
    emit_add_u64_imm(&mut a, R_XPTR, 1024, 1);
    emit_add_u64_imm(&mut a, R_YPTR, 1024, 1);
    emit_add_u64_imm(&mut a, R_WPTR, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_rmsnorm_add_residual_f32_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Fused `[Q | K | V | Z]` row-split kernel (single launch replacing 4 separate copy kernels).
///
/// Param buffer (`c[0][0x160..0x198]`, 56 B):
/// - `0x160`: `src_qkvz` (`u64`, `[M, q_dim + k_dim + v_dim + z_dim]` FP32)
/// - `0x168`: `q_out`    (`u64`, `[M, q_dim]` FP32)
/// - `0x170`: `k_out`    (`u64`, `[M, k_dim]` FP32)
/// - `0x178`: `v_out`    (`u64`, `[M, v_dim]` FP32)
/// - `0x180`: `z_out`    (`u64`, `[M, z_dim]` FP32)
/// - `0x188`: `q_dim`    (`u32`)
/// - `0x18C`: `k_dim`    (`u32`)
/// - `0x190`: `v_dim`    (`u32`)
/// - `0x194`: `z_dim`    (`u32`)
///
/// Launch: `block = 256`, `grid = (ceil(total_dim / 256), M, 1)`, `smem = 0`.
pub fn emit_fused_qkv_split_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SRC: u16 = 0x160;
    const P_Q: u16 = 0x168;
    const P_K: u16 = 0x170;
    const P_V: u16 = 0x178;
    const P_Z: u16 = 0x180;
    const P_QD: u16 = 0x188;
    const P_KD: u16 = 0x18C;
    const P_VD: u16 = 0x190;
    const P_ZD: u16 = 0x194;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_ROW: u8 = 2;
    const R_COL: u8 = 3;
    const R_QD: u8 = 4;
    const R_KD: u8 = 5;
    const R_VD: u8 = 6;
    const R_ZD: u8 = 7;
    const R_QK: u8 = 8;
    const R_QKV: u8 = 9;
    const R_TOT: u8 = 10;
    const R_VAL: u8 = 11;
    const R_PTR: u8 = 12; // 12..13
    const R_T0: u8 = 14;
    const R_C4: u8 = 15;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_QD, Src::Cbuf(0, P_QD), Ctrl::stall(1));
    a.mov(R_KD, Src::Cbuf(0, P_KD), Ctrl::stall(1));
    a.mov(R_VD, Src::Cbuf(0, P_VD), Ctrl::stall(1));
    a.mov(R_ZD, Src::Cbuf(0, P_ZD), Ctrl::stall(1));
    a.mov(R_C4, Src::Imm(4), Ctrl::stall(6));

    a.iadd3(R_QK, R_QD, Src::Reg(R_KD), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_QKV, R_QK, Src::Reg(R_VD), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_TOT, R_QKV, Src::Reg(R_ZD), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(0b111));
    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6));

    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Reg(R_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Read src[row * total + col].
    a.imad(R_T0, R_ROW, Src::Reg(R_TOT), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_SRC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));

    // Route to Q, K, V, or Z destination.
    let lbl_k = a.label();
    let lbl_v = a.label();
    let lbl_z = a.label();

    a.isetp(1, IntCmp::Lt, false, R_COL, Src::Reg(R_QD), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_k, Ctrl::stall(5));
    a.imad(R_T0, R_ROW, Src::Reg(R_QD), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_Q), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    a.bind(lbl_k);
    a.isetp(1, IntCmp::Lt, false, R_COL, Src::Reg(R_QK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_v, Ctrl::stall(5));
    // Subtract q_dim via two's complement negate (iadd3 with ~q_dim + 1).
    a.lop3(R_T0, R_QD, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6)); // ~q_dim
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_COL, R_COL, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_KD), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_K), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    a.bind(lbl_v);
    a.isetp(1, IntCmp::Lt, false, R_COL, Src::Reg(R_QKV), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_z, Ctrl::stall(5));
    a.lop3(R_T0, R_QK, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_COL, R_COL, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_VD), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_V), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    a.bind(lbl_z);
    a.lop3(R_T0, R_QKV, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_COL, R_COL, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_ZD), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_C4), Src::Cbuf(0, P_Z), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fused_qkv_split_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused causal depthwise `Conv1D(K=4)` + state shift + `SiLU` activation (`sm_70`).
///
/// Param buffer (`c[0][0x160..0x184]`, 36 B):
/// - `0x160`: `x_in`             (`u64`, `[C]` FP32)
/// - `0x168`: `conv_state_inout` (`u64`, `[3, C]` FP32: oldest row 0 .. newest row 2)
/// - `0x170`: `conv_w`           (`u64`, `[4, C]` FP32)
/// - `0x178`: `y_out`            (`u64`, `[C]` FP32)
/// - `0x180`: `C`                (`u32`)
///
/// Launch: `block = 256`, `grid = (ceil(C / 256), 1, 1)`, `smem = 0`.
pub fn emit_fused_conv1d_silu_k4_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_ST: u16 = 0x168;
    const P_W: u16 = 0x170;
    const P_Y: u16 = 0x178;
    const P_C: u16 = 0x180;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_CH: u8 = 2;
    const R_C: u8 = 3;
    const R_C_BYTES: u8 = 4;
    const R_XPTR: u8 = 6;   // 6..7
    const R_SPTR: u8 = 8;   // 8..9
    const R_WPTR: u8 = 10;  // 10..11
    const R_YPTR: u8 = 12;  // 12..13
    const R_S0: u8 = 14;
    const R_S1: u8 = 15;
    const R_S2: u8 = 16;
    const R_X: u8 = 17;
    const R_W0: u8 = 18;
    const R_W1: u8 = 19;
    const R_W2: u8 = 20;
    const R_W3: u8 = 21;
    const R_ACC: u8 = 22;
    const R_T0: u8 = 23;
    const R_ONE: u8 = 24;
    const R_NL2E: u8 = 25;
    const R_C4: u8 = 26;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_C, Src::Cbuf(0, P_C), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm((1.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_NL2E, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(1));
    a.mov(R_C4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    a.lea(R_CH, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_CH, Src::Reg(R_C), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.shf_l(R_C_BYTES, R_C, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_CH, Src::Reg(R_C4), Src::Cbuf(0, P_X), false, Ctrl::stall(6));
    a.imad_wide(R_SPTR, R_CH, Src::Reg(R_C4), Src::Cbuf(0, P_ST), false, Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_CH, Src::Reg(R_C4), Src::Cbuf(0, P_W), false, Ctrl::stall(6));
    a.imad_wide(R_YPTR, R_CH, Src::Reg(R_C4), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));

    // Load s0, s1, s2, x and w0, w1, w2, w3.
    a.ldg_e(MemSize::B32, R_X, R_XPTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S0, R_SPTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_W0, R_WPTR, 0, Ctrl::stall(6).with_wr(1));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_C_BYTES, 2);
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_C_BYTES, 2);
    a.ldg_e(MemSize::B32, R_S1, R_SPTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_W1, R_WPTR, 0, Ctrl::stall(6).with_wr(1));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_C_BYTES, 2);
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_C_BYTES, 2);
    a.ldg_e(MemSize::B32, R_S2, R_SPTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_W2, R_WPTR, 0, Ctrl::stall(6).with_wr(1));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_C_BYTES, 2);
    a.ldg_e(MemSize::B32, R_W3, R_WPTR, 0, Ctrl::stall(5).with_wr(1));

    // Dot product + SiLU(acc) = acc / (1 + exp(-acc)).
    a.fmul(R_ACC, R_S0, Src::Reg(R_W0), Ctrl::stall(6).with_wait(0b11));
    a.ffma(R_ACC, R_S1, Src::Reg(R_W1), Src::Reg(R_ACC), Ctrl::stall(6));
    a.ffma(R_ACC, R_S2, Src::Reg(R_W2), Src::Reg(R_ACC), Ctrl::stall(6));
    a.ffma(R_ACC, R_X, Src::Reg(R_W3), Src::Reg(R_ACC), Ctrl::stall(6));

    // Shift state in place: row0 = s1, row1 = s2, row2 = x.
    a.imad_wide(R_SPTR, R_CH, Src::Reg(R_C4), Src::Cbuf(0, P_ST), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_SPTR, R_S1, 0, Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_C_BYTES, 2);
    a.stg_e(MemSize::B32, R_SPTR, R_S2, 0, Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_C_BYTES, 2);
    a.stg_e(MemSize::B32, R_SPTR, R_X, 0, Ctrl::stall(1));

    // SiLU using MUFU.EX2 + reg-reg FADD + MUFU.RCP.
    a.fmul(R_T0, R_ACC, Src::Reg(R_NL2E), Ctrl::stall(6));
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_ACC, R_ACC, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_YPTR, R_ACC, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fused_conv1d_silu_k4_f32_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused per-64 `INT8` key quantization and KV append kernel (`K8V4` key path on `sm_70`).
///
/// One CTA (`block = 64`, 2 warps) quantizes one 64-element group of `k_in`:
/// computes `amax = max(|k[i]|)`, `scale = amax / 127.0`, stores `f32_to_f16(scale)` to
/// `k_dst_scale[cta]`, and stores clamped `i8` bytes to `k_dst_q[cta * 64 + tid]`.
///
/// Param buffer (`c[0][0x160..0x17C]`, 28 B):
/// - `0x160`: `k_in`        (`u64`, `[n_groups * 64]` FP32)
/// - `0x168`: `k_dst_q`     (`u64`, `[n_groups * 64]` `i8`)
/// - `0x170`: `k_dst_scale` (`u64`, `[n_groups]` `f16`)
/// - `0x178`: `n_groups`    (`u32`)
///
/// Launch: `block = 64`, `grid = (n_groups, 1, 1)`, `smem = 8 B`.
pub fn emit_k8_append_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_IN: u16 = 0x160;
    const P_Q: u16 = 0x168;
    const P_SC: u16 = 0x170;
    const P_NG: u16 = 0x178;

    const R_TID: u8 = 0;
    const R_GRP: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_NG: u8 = 4;
    const R_IDX: u8 = 5;
    const R_VAL: u8 = 6;
    const R_AMAX: u8 = 7;
    const R_T0: u8 = 8;
    const R_T1: u8 = 9;
    const R_SCALE: u8 = 10;
    const R_INV: u8 = 11;
    const R_Q: u8 = 12;
    const R_PTR: u8 = 14; // 14..15
    const R_C4: u8 = 16;
    const R_C2: u8 = 17;
    const R_C127: u8 = 18;
    const R_CM127: u8 = 19;
    const R_INV127: u8 = 20;
    const R_ZERO: u8 = 21;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_GRP, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NG, Src::Cbuf(0, P_NG), Ctrl::stall(1));
    a.mov(R_C4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_C2, Src::Imm(2), Ctrl::stall(1));
    a.mov(R_C127, Src::Imm((127.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_CM127, Src::Imm((-127.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_INV127, Src::Imm((1.0f32 / 127.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_ZERO, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.isetp(0, IntCmp::Lt, false, R_GRP, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_IDX, R_GRP, Src::Imm(6), RZ, Ctrl::stall(6));
    a.iadd3(R_IDX, R_IDX, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));

    // Load k[grp * 64 + tid] and take |val| by clearing sign bit.
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_C4), Src::Cbuf(0, P_IN), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_AMAX, R_VAL, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));

    // Warp max reduction.
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_AMAX, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), true, Ctrl::stall(6).with_wait(1 << 0));
    }

    // Cross-warp max via 8 B SMEM.
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_AMAX, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B32, R_T0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 4, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_AMAX, R_T0, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));

    // scale = amax / 127.0; guard scale > 0 before reciprocal.
    a.fmul(R_SCALE, R_AMAX, Src::Reg(R_INV127), Ctrl::stall(6));
    a.fsetp(2, FloatCmp::OrdGt, R_SCALE, Src::Reg(R_ZERO), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_INV, Src::Reg(R_ZERO), Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.mufu_rcp(R_INV, R_SCALE, Ctrl::stall(5).with_wr(1));
    });

    // Thread 0 stores f16 scale.
    a.isetp(3, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.f2f_f16_f32(R_T0, Src::Reg(R_SCALE), Ctrl::stall(5).with_wr(2));
        a.imad_wide(R_PTR, R_GRP, Src::Reg(R_C2), Src::Cbuf(0, P_SC), false, Ctrl::stall(6));
        a.stg_e(MemSize::B16, R_PTR, R_T0, 0, Ctrl::stall(5).with_wait(1 << 2));
    });

    // Quantize to round-to-nearest clamped i8 in [-127, 127] and store 1 byte.
    a.fmul(R_T0, R_VAL, Src::Reg(R_INV), Ctrl::stall(6).with_wait(1 << 1));
    a.lop3(R_T1, R_T0, Src::Imm(0x8000_0000), RZ, 0xC0, Ctrl::stall(6)); // sign bit
    a.lop3(R_T1, R_T1, Src::Imm((0.5f32).to_bits()), RZ, 0xFC, Ctrl::stall(6)); // copysign(0.5, x)
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_C127), false, Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_CM127), true, Ctrl::stall(6));
    a.f2i_s32_f32_trunc(R_Q, Src::Reg(R_T0), Ctrl::stall(5).with_wr(0));
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_T1), Src::Cbuf(0, P_Q), false, Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_PTR, R_Q, 0, Ctrl::stall(5).with_wait(1 << 0));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_k8_append_f32_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 8,
        block_x: 64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_fused_qwen_sm70_kernels_pass_static_audit() {
        let kernels = [
            emit_rmsnorm_add_residual_f32_sm70(),
            emit_fused_qkv_split_f32_sm70(),
            emit_fused_conv1d_silu_k4_f32_sm70(),
            emit_k8_append_f32_sm70(),
        ];
        for k in &kernels {
            let rep = audit_kernel(k);
            assert!(rep.ok(), "{} failed audit_sass: {:?}", k.name, rep.violations);
            assert!(rep.reg_headroom >= 0);
        }
    }
}
