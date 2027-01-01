//! Pure-Rust Volta (`GV100` / `sm_70`) SASS Kernels for Native `FP8 (E4M3FN + ue8m0 32×32)`.
//!
//! Operates DIRECTLY on raw HuggingFace / DeepSeek-V4.1-Flash `safetensors` byte layout
//! (`W[N, K]` `F8_E4M3`, `S[N/32, K/32]` `F8_E8M0`) — ZERO weight repacking!
//!
//! Key Volta `sm_70` bit-level breakthrough (zero LUT, zero SMEM, zero subnormals, zero overflow):
//!   Given 2 FP8 bytes `[b1, 0, b0, 0]` via `PRMT(w32, 0x1404|0x3424, RZ)`:
//!     `raw_f16 = (r & 0x8000_8000) | ((r >> 1) & 0x3F80_3F80)`  ==  `FP8 * 2^-8`
//!     `w_mid   = HMUL2(raw_f16, 16.0)` (`0x4C00`)               ==  `FP8 / 16.0` (100% NORMAL FP16 `[2^-13, 28.0]`!)
//!     `scale   = ((e_u8 + 4) << 23)`                            ==  `2^(e_u8 - 127) * 16.0` (exact even for `e=0`!)
//!   => `w_mid * scale == FP8 * 2^(e_u8 - 127)` bit-for-bit across all 254 finite FP8 values and `e ∈ 0..250`!
//!
//! Kernels emitted:
//! 1. `sass_fp8_gemv_m{1,2,4,6,8}_sm70`   — Zero-SMEM coalesced 512B/warp `HFMA2` decode GEMV (zero PRMT on X!)
//! 2. `sass_fp8_hmma_64x64x32_sm70`       — Prefill `HMMA.884` Tensor Core GEMM (1 scalar `scale` per warp per K32!)

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_CTAID_Z, SR_TID_X,
};

const P_X_LO: u16 = 0x160;
const P_W_LO: u16 = 0x168;
const P_S_LO: u16 = 0x170;
const P_Y_LO: u16 = 0x178;
const P_N: u16 = 0x180;
const P_K: u16 = 0x184;
const P_ALPHA: u16 = 0x188;
const P_BETA: u16 = 0x18C;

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

/// Emit interleaved pure-register unpack of 2 `u32` words (`8` FP8 E4M3FN bytes)
/// into 4 contiguous `FP16x2` registers `wf[0..4]` = `[b1:b0, b3:b2, b5:b4, b7:b6] / 16.0`!
/// Matches `LDG.E.128` of `X` directly with ZERO `PRMT` on `X`!
fn emit_unpack_fp8_2xu32_to_4xf16x2(
    a: &mut Sm70Asm,
    w0: u8,
    w1: u8,
    wf: [u8; 4],
    t: [u8; 4],
    c_3f80: u8, // 0x3F80_3F80
    c_8000: u8, // 0x8000_8000
    c_16_0: u8, // 0x4C00_4C00 (16.0)
) {
    // Stage 1: Position FP8 bytes into [b_hi, 0, b_lo, 0] -> wf[0..4]
    a.prmt(wf[0], w0, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf[1], w0, Src::Imm(0x3424), RZ, Ctrl::stall(1));
    a.prmt(wf[2], w1, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf[3], w1, Src::Imm(0x3424), RZ, Ctrl::stall(4));

    // Stage 2: Shift right by 1 -> t[0..4] (exp+man into bits [13:7, 29:23])
    a.shf_r_u32(t[0], RZ, Src::Imm(1), wf[0], Ctrl::stall(1));
    a.shf_r_u32(t[1], RZ, Src::Imm(1), wf[1], Ctrl::stall(1));
    a.shf_r_u32(t[2], RZ, Src::Imm(1), wf[2], Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(1), wf[3], Ctrl::stall(4));

    // Stage 3: Mask exp+man with 0x3F80_3F80
    a.lop3(t[0], t[0], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[1], t[1], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[2], t[2], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[3], t[3], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(4));

    // Stage 4: Merge sign bits `(wf & 0x8000_8000) | t` (LUT 0xEA = (A & B) | C)
    a.lop3(wf[0], wf[0], Src::Reg(c_8000), t[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], wf[1], Src::Reg(c_8000), t[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], wf[2], Src::Reg(c_8000), t[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], wf[3], Src::Reg(c_8000), t[3], 0xEA, Ctrl::stall(4));

    // Stage 5: Multiply by 16.0 -> normal FP16 `[2^-13, 28.0]` (zero subnormals, zero overflow!)
    a.hmul2(wf[0], wf[0], c_16_0, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[1], wf[1], c_16_0, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[2], wf[2], c_16_0, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[3], wf[3], c_16_0, Ctrl::stall(6));
}

/// Zero-HMUL2 pure-register unpack of 2 `u32` words (`8` FP8 E4M3FN bytes) into `E4M3FN * 2^-8` (`16` insns, `-20%`!).
/// Exact for `HMMA.884.F32.F32` (preserves FP16 subnormals without FTZ); fold `+8` into `ue8m0` (`(e + 8) << 23`).
fn emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
    a: &mut Sm70Asm,
    w0: u8,
    w1: u8,
    wf: [u8; 4],
    t: [u8; 4],
    c_3f80: u8, // 0x3F80_3F80
    c_8000: u8, // 0x8000_8000
) {
    a.prmt(wf[0], w0, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf[1], w0, Src::Imm(0x3424), RZ, Ctrl::stall(1));
    a.prmt(wf[2], w1, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf[3], w1, Src::Imm(0x3424), RZ, Ctrl::stall(4));

    a.shf_r_u32(t[0], RZ, Src::Imm(1), wf[0], Ctrl::stall(1));
    a.shf_r_u32(t[1], RZ, Src::Imm(1), wf[1], Ctrl::stall(1));
    a.shf_r_u32(t[2], RZ, Src::Imm(1), wf[2], Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(1), wf[3], Ctrl::stall(4));

    a.lop3(t[0], t[0], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[1], t[1], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[2], t[2], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[3], t[3], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(4));

    a.lop3(wf[0], wf[0], Src::Reg(c_8000), t[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], wf[1], Src::Reg(c_8000), t[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], wf[2], Src::Reg(c_8000), t[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], wf[3], Src::Reg(c_8000), t[3], 0xEA, Ctrl::stall(6));
}

/// Zero-HMUL2 8-way interleaved pure-register unpack of 4 `u32` words (`16` FP8 E4M3FN bytes)
/// into 8 contiguous `FP16x2` registers (`wf0[0..4]`, `wf1[0..4]`) = `E4M3FN * 2^-8`, hiding all 4-cycle
/// ALU dependencies between the two halves (`stall(1)` throughout!).
#[allow(clippy::too_many_arguments)]
fn emit_unpack_fp8_4xu32_to_8xf16x2_hmma(
    a: &mut Sm70Asm,
    w: u8,       // 4 consecutive u32 regs: w..w+3
    wf0: u8,     // 4 consecutive FP16x2 regs
    wf1: u8,     // 4 consecutive FP16x2 regs
    t: [u8; 4],  // 4 scratch regs
    c_3f80: u8,  // 0x3F80_3F80
    c_8000: u8,  // 0x8000_8000
) {
    // Stage 1 (8-way): PRMT all 8 FP16x2 pairs -> hides 4-cycle RAW latency before Stage 2a!
    a.prmt(wf0,     w,     Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf0 + 1, w,     Src::Imm(0x3424), RZ, Ctrl::stall(1));
    a.prmt(wf0 + 2, w + 1, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf0 + 3, w + 1, Src::Imm(0x3424), RZ, Ctrl::stall(1));
    a.prmt(wf1,     w + 2, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf1 + 1, w + 2, Src::Imm(0x3424), RZ, Ctrl::stall(1));
    a.prmt(wf1 + 2, w + 3, Src::Imm(0x1404), RZ, Ctrl::stall(1).reuse_a());
    a.prmt(wf1 + 3, w + 3, Src::Imm(0x3424), RZ, Ctrl::stall(1));

    // Half A: SHF -> LOP3(mask) -> LOP3(merge) with 4-way interleaving (`1+1+1+3 = 6` cycles exact!)
    a.shf_r_u32(t[0], RZ, Src::Imm(1), wf0,     Ctrl::stall(1));
    a.shf_r_u32(t[1], RZ, Src::Imm(1), wf0 + 1, Ctrl::stall(1));
    a.shf_r_u32(t[2], RZ, Src::Imm(1), wf0 + 2, Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(1), wf0 + 3, Ctrl::stall(3));

    a.lop3(t[0], t[0], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[1], t[1], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[2], t[2], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[3], t[3], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(3));

    a.lop3(wf0,     wf0,     Src::Reg(c_8000), t[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf0 + 1, wf0 + 1, Src::Reg(c_8000), t[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf0 + 2, wf0 + 2, Src::Reg(c_8000), t[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf0 + 3, wf0 + 3, Src::Reg(c_8000), t[3], 0xEA, Ctrl::stall(1));

    // Half B: SHF -> LOP3(mask) -> LOP3(merge) (t[0..3] already free!)
    a.shf_r_u32(t[0], RZ, Src::Imm(1), wf1,     Ctrl::stall(1));
    a.shf_r_u32(t[1], RZ, Src::Imm(1), wf1 + 1, Ctrl::stall(1));
    a.shf_r_u32(t[2], RZ, Src::Imm(1), wf1 + 2, Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(1), wf1 + 3, Ctrl::stall(3));

    a.lop3(t[0], t[0], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[1], t[1], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[2], t[2], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(t[3], t[3], Src::Reg(c_3f80), RZ, 0xC0, Ctrl::stall(3));

    a.lop3(wf1,     wf1,     Src::Reg(c_8000), t[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf1 + 1, wf1 + 1, Src::Reg(c_8000), t[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf1 + 2, wf1 + 2, Src::Reg(c_8000), t[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf1 + 3, wf1 + 3, Src::Reg(c_8000), t[3], 0xEA, Ctrl::stall(3));
}

/// Pure-Rust Volta `sm_70` coalesced `FP8 (E4M3FN + ue8m0 32×32)` decode GEMV (`M ∈ {1,2,4,6,8}`).
///
/// - `block = 128` (`4` warps), `grid = (N / 4, 1, 1)`, `smem = 0` (`M=1`) or `M * 1024` (`M>1` coalesced `X` staging)
/// - `N` must be a multiple of `32` (or `4` with `S` rows `ceil(N/32)`); `K` must be a multiple of `32`
/// - Each warp computes 1 output row; 32 lanes load `512 B` contiguous `FP8` (`16` weights/lane)
/// - Exact for ANY `K % 32 == 0` with zero ITS warp divergence, ZERO `PRMT` on `X`, and double-buffered `X` prefetch!
pub fn emit_fp8_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    emit_fp8_gemv_impl(m_rows, false)
}

/// Strided batched `FP8` GEMV for grouped projections (`wo_a` across `M ∈ {2,4,6}` tokens in ONE pass!).
/// Same 48-byte header as `emit_fp8_gemv_sm70` PLUS:
///   `0x190`: `x_row_bytes` (u32, byte stride between consecutive token rows in `X`, e.g. `g_loc * 4096 * 2`)
///   `0x194`: `y_row_bytes` (u32, byte stride between consecutive token rows in `Y`, e.g. `g_loc * 1024 * 4`)
pub fn emit_fp8_gemv_strided_sm70(m_rows: u32) -> GeneratedKernel {
    emit_fp8_gemv_impl(m_rows, true)
}

fn emit_fp8_gemv_impl(m_rows: u32, strided: bool) -> GeneratedKernel {
    assert!(matches!(m_rows, 1 | 2 | 4 | 6 | 8), "supported M: 1, 2, 4, 6, 8");
    let m = m_rows as u8;
    let mut a = Sm70Asm::new();

    const P_X_STRIDE: u16 = 0x190;
    const P_Y_STRIDE: u16 = 0x194;

    const R_W0: u8 = 0; // R0..R3 (LDG.E.128 = 16 FP8 bytes)
    const R_X0: u8 = 4; // R4..R7 (LDG.E.128 = 8 FP16, double-buffer A, SB2)
    const R_X1: u8 = 8; // R8..R11 (LDG.E.128 = 8 FP16, double-buffer B, SB3)
    const R_WF0: u8 = 12; // R12..R15
    const R_WPTR: u8 = 16; // R16..R17
    const R_SPTR: u8 = 18; // R18..R19
    const R_K16: u8 = 20;
    const R_K16_TOT: u8 = 21;
    const R_ITERS: u8 = 22;
    const R_ROW: u8 = 23;
    const R_LANE: u8 = 24;
    const R_C_3F80: u8 = 25;
    const R_C_8000: u8 = 26;
    const R_C_16_0: u8 = 27;
    const R_S_U8: u8 = 28;
    const R_SCALE_F32: u8 = 29;
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_T3: u8 = 33;
    const R_HACC_BASE: u8 = 34;
    const R_HACC_ALT: u8 = 35;
    const R_STS_OFF: u8 = 36; // (m > 1): row_sub*1024 + half_t*512 + lane_t*16
    const R_LDS_OFF: u8 = 37; // (m > 1): lane * 16 (0-way bank conflict!)
    const R_KLOAD: u8 = 38; // (m > 1): k_base16 + lane_t
    // Dynamic compact arrays: R_ACC[0..m] + (m>1: R_HACC[0..m]) + even-aligned R_XPTR[0..n_xptrs]
    let use_smem = m > 1;
    let n_xptrs: u8 = if use_smem { m / 2 } else { 1 };
    const R_ACC_BASE: u8 = 39;
    let r_hacc: u8 = R_ACC_BASE + m;
    let r_xptr: u8 = if use_smem { (r_hacc + m + 1) & !1 } else { (R_ACC_BASE + m + 1) & !1 };
    let n_regs: u32 = (((r_xptr + 2 * n_xptrs) as u32 + 2 + 7) & !7).max(48);

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_16_0, Src::Imm(0x4C00_4C00), Ctrl::stall(1));
    for r in 0..m {
        a.mov(R_ACC_BASE + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T2), 2, None, Ctrl::stall(1));

    // K16_tot = K >> 4; iters = (K16_tot + 31) >> 5; x_row_bytes -> R_HACC_ALT (temp in prologue!)
    a.mov(R_T1, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_K16_TOT, RZ, Src::Imm(4), R_T1, Ctrl::stall(1));
    if strided {
        a.mov(R_HACC_ALT, Src::Cbuf(0, P_X_STRIDE), Ctrl::stall(6));
    } else {
        a.shf_l(R_HACC_ALT, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    }
    a.iadd3(R_ITERS, R_K16_TOT, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));

    // W_ptr = W_base + row * K + lane * 16
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_T1), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T2, 1);

    // S_ptr = S_base + (row >> 5) * (K >> 5) + (lane >> 1)
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_ROW, Ctrl::stall(1)); // s_row
    a.shf_r_u32(R_T3, RZ, Src::Imm(5), R_T1, Ctrl::stall(6)); // K/32
    a.imad_wide(R_SPTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));
    a.shf_r_u32(R_T3, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6)); // lane >> 1
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_T3, 1);

    if use_smem {
        // 128-thread coalesced SMEM staging: 2 full rows per LDG.E.128!
        //   row_sub = tid >> 6 (0..1), t64 = tid & 63, lane_t = t64 >> 1 (0..31), half_t = t64 & 1
        //   R_STS_OFF = row_sub * 1024 + half_t * 512 + lane_t * 16; R_LDS_OFF = lane * 16 (0-way bank conflict!)
        a.shf_r_u32(R_T1, RZ, Src::Imm(6), R_T0, Ctrl::stall(1)); // row_sub (0..1)
        a.lop3(R_T2, R_T0, Src::Imm(63), RZ, 0xC0, Ctrl::stall(6)); // t64 (0..63)
        a.shf_r_u32(R_KLOAD, RZ, Src::Imm(1), R_T2, Ctrl::stall(1)); // lane_t (0..31)
        a.lop3(R_T3, R_T2, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // half_t (0..1)
        a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
        a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6)); // lane_t * 16
        a.lea(R_STS_OFF, R_T3, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(6)); // + half_t * 512
        a.lea(R_STS_OFF, R_T1, Src::Reg(R_STS_OFF), 10, None, Ctrl::stall(1)); // + row_sub * 1024

        // r_xptr[p] = X_base + (p * 2 + row_sub) * x_row_bytes + t64 * 16
        a.shf_l(R_T2, R_T2, Src::Imm(4), RZ, Ctrl::stall(1)); // t64 * 16
        a.imad_wide(r_xptr, R_T1, Src::Reg(R_HACC_ALT), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr, r_xptr, R_T2, 1);
        a.shf_l(R_T3, R_HACC_ALT, Src::Imm(1), RZ, Ctrl::stall(6)); // 2 * x_row_bytes
        for p in 1..n_xptrs {
            emit_add_u64_reg(&mut a, r_xptr + p * 2, r_xptr + (p - 1) * 2, R_T3, 1);
        }
    } else {
        a.shf_l(R_T2, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
        a.mov(r_xptr, Src::Cbuf(0, P_X_LO), Ctrl::stall(1));
        a.mov(r_xptr + 1, Src::Cbuf(0, P_X_LO + 4), Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr, r_xptr, R_T2, 1);
    }

    a.mov(R_K16, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    if use_smem {
        a.isetp(0, IntCmp::Lt, false, R_K16, Src::Reg(R_K16_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_K16_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B8, R_S_U8, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
        });
        let ldg_x0_st = if n_xptrs == 1 { 5 } else { 1 };
        a.guarded(Pred::p(3), |a| {
            a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(ldg_x0_st).with_wr(2));
        });
        for p in 0..n_xptrs {
            let (cur_x, cur_sb, nxt_x, nxt_sb) = if p % 2 == 0 {
                (R_X0, 2u8, R_X1, 3u8)
            } else {
                (R_X1, 3u8, R_X0, 2u8)
            };
            if p + 1 < n_xptrs {
                let w_rd = if p >= 1 { 1u8 << 4 } else { 0 };
                a.guarded(Pred::p(3), |a| {
                    a.ldg_e_const(MemSize::B128, nxt_x, r_xptr + (p + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_rd));
                });
            }
            let sts_st = if p + 1 == n_xptrs { 5 } else { 1 };
            a.guarded(Pred::p(3), |a| {
                a.sts(MemSize::B128, R_STS_OFF, cur_x, (p as i32) * 2048, Ctrl::stall(sts_st).with_wait(1 << cur_sb).with_rd(4));
            });
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
        a.bar_sync(Ctrl::stall(5));
        a.lds(MemSize::B128, R_X0, R_LDS_OFF, 0, Ctrl::stall(1).with_wr(2));
    } else {
        a.isetp(0, IntCmp::Lt, false, R_K16, Src::Reg(R_K16_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B8, R_S_U8, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(5).with_wr(2));
        });
    }

    // Scale = ((e_u8 + 4) << 23) = 2^(e_u8 - 127) * 16.0
    a.iadd3(R_T0, R_S_U8, Src::Imm(4), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(1));

    let total_steps = 2 * (m as usize);
    for half in 0u8..2u8 {
        if half == 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        emit_unpack_fp8_2xu32_to_4xf16x2(
            &mut a,
            R_W0 + half * 2,
            R_W0 + half * 2 + 1,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
            R_C_16_0,
        );
        for row_m in 0..m {
            let step_idx = (half as usize) * (m as usize) + (row_m as usize);
            let (cur_x, cur_sb, next_x, next_sb) = if step_idx % 2 == 0 {
                (R_X0, 2u8, R_X1, 3u8)
            } else {
                (R_X1, 3u8, R_X0, 2u8)
            };
            if step_idx + 1 < total_steps {
                let next_row = ((step_idx + 1) % (m as usize)) as i32;
                let next_half = ((step_idx + 1) / (m as usize)) as i32;
                if use_smem {
                    a.lds(MemSize::B128, next_x, R_LDS_OFF, next_row * 1024 + next_half * 512, Ctrl::stall(1).with_wr(next_sb));
                } else {
                    a.guarded(Pred::p(0), |a| {
                        a.ldg_e_const(MemSize::B128, next_x, r_xptr, next_half * 16, Ctrl::stall(1).with_wr(next_sb));
                    });
                }
            }
            a.hmul2(R_HACC_BASE, R_WF0, cur_x, Ctrl::stall(1).with_wait(1 << cur_sb));
            a.hmul2(R_HACC_ALT, R_WF0 + 1, cur_x + 1, Ctrl::stall(5));
            a.hfma2(R_HACC_BASE, R_WF0 + 2, cur_x + 2, R_HACC_BASE, Ctrl::stall(1));
            a.hfma2(R_HACC_ALT, R_WF0 + 3, cur_x + 3, R_HACC_ALT, Ctrl::stall(6));
            if use_smem {
                if half == 0 {
                    a.hadd2(r_hacc + row_m, R_HACC_BASE, R_HACC_ALT, Ctrl::stall(1));
                } else {
                    a.hadd2(R_HACC_BASE, R_HACC_BASE, R_HACC_ALT, Ctrl::stall(6));
                    a.hadd2(r_hacc + row_m, r_hacc + row_m, R_HACC_BASE, Ctrl::stall(1));
                }
            } else {
                a.hadd2(R_HACC_BASE, R_HACC_BASE, R_HACC_ALT, Ctrl::stall(6));
                a.guarded(Pred::p(0), |a| {
                    a.hadd2_f32_from_f16(R_T0, R_HACC_BASE, false, Ctrl::stall(1).reuse_a());
                    a.hadd2_f32_from_f16(R_T1, R_HACC_BASE, true, Ctrl::stall(8));
                    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
                    a.ffma(R_ACC_BASE + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(R_ACC_BASE + row_m), Ctrl::stall(1));
                });
            }
        }
    }

    if use_smem {
        // Paired F2F.F32.F16 conversion ONCE per K=16 block (4x fewer XU stall cycles than per-half scalar!)
        // Wait 6 cycles for the last row's `hadd2(r_hacc + m - 1, ...)` before reading it (`m = 2` RAW safety!).
        a.nop(Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            let mut row_m = 0u8;
            while row_m + 1 < m {
                a.hadd2_f32_from_f16(R_T0, r_hacc + row_m, false, Ctrl::stall(1).reuse_a());
                a.hadd2_f32_from_f16(R_T1, r_hacc + row_m, true, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_T2, r_hacc + row_m + 1, false, Ctrl::stall(1).reuse_a());
                a.hadd2_f32_from_f16(R_T3, r_hacc + row_m + 1, true, Ctrl::stall(8));
                a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1));
                a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
                a.ffma(R_ACC_BASE + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(R_ACC_BASE + row_m), Ctrl::stall(1).reuse_b());
                a.ffma(R_ACC_BASE + row_m + 1, R_T2, Src::Reg(R_SCALE_F32), Src::Reg(R_ACC_BASE + row_m + 1), Ctrl::stall(1));
                row_m += 2;
            }
        });
        // Single-stage SMEM (`m * 1024 B` -> 10 CTAs/SM occupancy!) with barrier before next iter's STS!
        a.bar_sync(Ctrl::stall(5));
    }
    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    emit_add_u64_imm(&mut a, R_SPTR, 16, 1);
    for p in 0..n_xptrs {
        emit_add_u64_imm(&mut a, r_xptr + p * 2, 1024, 1);
    }
    a.iadd3(R_K16, R_K16, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    if use_smem {
        a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    }
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduction across 32 lanes (SHFL is MIO variable-latency -> wr=0 + wait!)
    for row_m in 0..m {
        let acc = R_ACC_BASE + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Epilogue (lane 0)
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    if strided {
        a.mov(R_T1, Src::Cbuf(0, P_Y_STRIDE), Ctrl::stall(6));
    } else {
        a.mov(R_T0, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1));
    }
    a.mov(R_K16, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_K16), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    for row_m in 0..m {
        if row_m > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T1, 1);
        }
        let acc = R_ACC_BASE + row_m;
        a.fmul(acc, acc, Src::Reg(R_T2), Ctrl::stall(6));
        a.guarded(Pred::p(3), |a| {
            a.ldg_e(MemSize::B32, R_T0, R_WPTR, 0, Ctrl::stall(5).with_wr(0));
            a.ffma(acc, R_T0, Src::Reg(R_T3), Src::Reg(acc), Ctrl::stall(6).with_wait(1 << 0));
        });
        a.stg_e(MemSize::B32, R_WPTR, acc, 0, Ctrl::stall(5).with_rd(1));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if strided {
            format!("sass_fp8_gemv_strided_m{m_rows}_sm70")
        } else {
            format!("sass_fp8_gemv_m{m_rows}_sm70")
        },
        code: a.finish(),
        regs: n_regs,
        barriers: if use_smem { 1 } else { 0 },
        smem_bytes: if use_smem { m_rows * 1024 } else { 0 },
        block_x: 128,
    }
}

/// Pure-Rust Volta `sm_70` `64×64×32` `HMMA.884` Tensor Core GEMM for Native `FP8 (E4M3FN + ue8m0 32×32)` Prefill!
///
/// Computes `Y_f32[M, N] = alpha * (X_f16[M, K] @ dequant(W_fp8[N, K], S_e8m0[N/32, K/32])^T) + beta * Y_f32[M, N]`.
/// Because `FP8` scales are `32×32` blocks, ONE single scalar `S[bx*2 + wn, k_blk]` covers an entire `32×32` warp tile!
/// - `block = 128` (`4` warps, `2×2` warp grid of `32×32`), `grid = (N/64, M/64, 1)`
/// - `M % 64 == 0`, `N % 64 == 0`, `K % 32 == 0`, `smem = 16 KiB` (double-buffered XOR-swizzled `A` & `B`)
pub fn emit_fp8_hmma_64x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const R_A_FRAG: u8 = 64; // R64..R67
    const R_B_FRAG: u8 = 68; // R68..R71
    const R_SCALE_CUR: u8 = 72; // Current K32 warp scalar FP32 scale
    const R_SCALE_NEXT: u8 = 73; // Prefetched next K32 scale byte
    const R_LDG_A0: u8 = 76; // R76..R79 (4-aligned!)
    const R_LDG_A1: u8 = 80; // R80..R83 (4-aligned!)
    const R_LDG_B0: u8 = 84; // R84..R87 (4-aligned! 16 FP8 bytes!)
    const R_WF0: u8 = 88; // R88..R91 (4-aligned!)
    const R_WF1: u8 = 92; // R92..R95 (4-aligned!)
    const R_GA0: u8 = 96; // R96..R97
    const R_GA1: u8 = 98; // R98..R99
    const R_GB: u8 = 100; // R100..R101
    const R_GS: u8 = 102; // R102..R103 (per-warp uniform scale ptr!)
    const R_STS_A0: u8 = 104;
    const R_STS_A1: u8 = 105;
    const R_STS_B0: u8 = 106;
    const R_STS_B1: u8 = 107;
    const R_LDS_A: u8 = 108;
    const R_LDS_B: u8 = 109;
    const R_KTILES: u8 = 110;
    const R_C_3F80: u8 = 111;
    const R_C_8000: u8 = 112;
    const R_C_16_0: u8 = 113;
    const R_T0: u8 = 114;
    const R_T1: u8 = 115;
    const R_T2: u8 = 116;
    const R_T3: u8 = 117;
    const R_T4: u8 = 118;
    const R_T5: u8 = 119;
    const R_TMP: u8 = 120;

    const STAGE_A: u32 = 4096;
    const BASE_B: u32 = 8192;
    const STAGE_B: u32 = 4096;

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }
    #[inline]
    const fn c_tmp(mi: u8, ni: u8, step: u8) -> u8 {
        32 + ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_16_0, Src::Imm(0x4C00_4C00), Ctrl::stall(1));
    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // Global A pointers (4 threads/row, 2 passes of 32 rows)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 6, None, Ctrl::stall(6));
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    a.shf_l(R_TMP, R_T3, Src::Imm(6), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(32 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[N, K] FP8 pointers (2 threads/row, 16 FP8 bytes/thread -> 32 FP8/row!)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // bx*64 + b_row
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // b_half * 16 bytes
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B0, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes in FP16 SMEM
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T5, R_T5, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T4, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Warp indices + LDS bases + per-warp uniform scale pointer S[bx*2 + wn, 0]
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid
    a.shf_r_u32(R_TMP, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn

    // R_GS = S_base + (bx*2 + wn) * (K/32)
    a.lea(R_T3, R_T1, Src::Reg(R_T2), 1, None, Ctrl::stall(6));
    a.imad_wide(R_GS, R_T3, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    // A_lds_row
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_TMP, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));

    // B_lds_row
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Helper: unpack 16 FP8 bytes in R_LDG_B0..3 -> R_WF0..3 & R_WF1..3 (* 2^-8, 0 HMUL2!) and STS.128 x 2
    let emit_unpack_and_sts_fp8_b = |a: &mut Sm70Asm| {
        emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
            a,
            R_LDG_B0,
            R_LDG_B0 + 1,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
            a,
            R_LDG_B0 + 2,
            R_LDG_B0 + 3,
            [R_WF1, R_WF1 + 1, R_WF1 + 2, R_WF1 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(5).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=32 tile into stage 0 (L1-cached LDG + rd(3) guard on GA/GB/GS!) ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
    a.ldg_e_const(MemSize::B8, R_SCALE_NEXT, R_GS, 0, Ctrl::stall(5).with_wr(2).with_rd(3));

    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);
    emit_add_u64_imm(&mut a, R_GB, 32, 1); // 32 FP8 bytes!
    emit_add_u64_imm(&mut a, R_GS, 1, 1);

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_unpack_and_sts_fp8_b(&mut a);

    // Convert current warp scale byte -> FP32 `((e + 8) << 23)` (folds 2^8 from zero-HMUL2 unpack!)
    a.iadd3(R_T0, R_SCALE_NEXT, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
    a.shf_l(R_SCALE_CUR, R_T0, Src::Imm(23), RZ, Ctrl::stall(1));

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
        a.ldg_e_const(MemSize::B8, R_SCALE_NEXT, R_GS, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
    });

    for r in (32u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev_hmma = if k8 > 0 { 1 << 4 } else { 0 };
        let (base_a, base_b) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T4, R_T5)
        };
        a.lds(MemSize::B128, R_A_FRAG, base_a, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev_hmma));
        a.lds(MemSize::B128, R_B_FRAG, base_b, 0, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_WF0, base_a, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_WF1, base_b, 16 * 64, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A_FRAG + k4 * 2;
            let a1 = R_WF0 + k4 * 2;
            let b0 = R_B_FRAG + k4 * 2;
            let b1 = R_WF1 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let d = c_tmp(mi, ni, step);
                        let is_last = k4 == 1 && ni == 1 && mi == 1 && step == 3;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(if is_last { 5 } else { 1 }).with_reuse(reuse);
                        if ni == 0 && mi == 0 && step == 0 && wait_first != 0 {
                            c = c.with_wait(wait_first);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                    }
                }
            }
        }
    }

    // Single scalar FFMA across all 32 warp outputs: wait on SB4 (HMMA completion)!
    for r in 0u8..32u8 {
        let w = if r == 0 { 1 << 4 } else { 0 };
        a.ffma(r, 32 + r, Src::Reg(R_SCALE_CUR), Src::Reg(r), Ctrl::stall(1).with_wait(w));
    }

    a.guarded(Pred::p(0), |a| {
        a.nop(Ctrl::stall(1).with_wait(1 << 3));
        emit_add_u64_imm(a, R_GA0, 64, 1);
        emit_add_u64_imm(a, R_GA1, 64, 1);
        emit_add_u64_imm(a, R_GB, 32, 1);
        emit_add_u64_imm(a, R_GS, 1, 1);

        a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        emit_unpack_and_sts_fp8_b(a);

        a.iadd3(R_T0, R_SCALE_NEXT, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SCALE_CUR, R_T0, Src::Imm(23), RZ, Ctrl::stall(1));
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue (identical 32x32 warp store) ---
    const E_TID: u8 = 64;
    const E_BX: u8 = 65;
    const E_BY: u8 = 66;
    const E_LANE: u8 = 67;
    const E_WM: u8 = 68;
    const E_WN: u8 = 69;
    const E_ROW0: u8 = 70;
    const E_COL0: u8 = 71;
    const E_PTR: u8 = 72;
    const E_PTR2: u8 = 74;
    const E_2N: u8 = 76;
    const E_16N: u8 = 77;
    const E_C0: u8 = 78;
    const E_C1: u8 = 80;
    const E_C2: u8 = 82;
    const E_C3: u8 = 84;
    const E_ALPHA: u8 = 86;
    const E_BETA: u8 = 87;
    const E_T1: u8 = 88;
    const E_T2: u8 = 89;
    const E_T3: u8 = 90;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1)); // wait for mi=0 STGs to finish reading E_PTR/E_PTR2!
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..2u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 6 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(6));
            });

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fp8_hmma_64x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 16_384,
        block_x: 128,
    }
}

/// High-throughput Volta `sm_70` `128×64×32` `HMMA.884` Tensor Core GEMM for Native `FP8 (E4M3FN + ue8m0 32×32)` Prefill!
///
/// - `block = 256` (`8` warps: `4×2` warp grid of `32×32` tiles), `grid = (N/64, M/128, 1)`
/// - `M % 128 == 0`, `N % 64 == 0`, `K % 32 == 0`, `smem = 24,576 B`, `regs = 128` (`2` CTAs/SM = `16` warps/SM)
/// - `2×` less FP8 unpack per thread (`LDG.E.64` = 8 FP8 bytes/thread, 1× `STS.128`), `2×` higher weight reuse,
///   and **double-buffered `k8` `LDS` fragments** hiding SMEM latency behind back-to-back `HMMA.884`!
pub fn emit_fp8_hmma_128x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Direct-Acc (ZERO C_tmp, ZERO CS2R, ZERO FFMA -> 96 regs = 2 CTAs/SM = 16 warps/SM!)
    // Exact power-of-2 `UE8M0` scale folded into unpacked FP16 weights via `HMUL2` (`4x` boost, `E_ALPHA *= 0.25`)!
    // C_acc: R0..R31
    const R_BUF0: u8 = 32;     // 32..47
    const R_BUF1: u8 = 48;     // 48..63
    // Scratch inside dead R_BUF0/R_BUF1 during prologue & unpack:
    const R_WF0: u8 = 32;      // 32..35 (4-aligned for STS.128)
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;
    const R_T4: u8 = 40;
    const R_TMP: u8 = 41;
    const R_SC_H2: u8 = 42;
    // Persistent registers (`R64..R92` -> `regs = 96`!)
    const R_LDG_A0: u8 = 64;   // 64..67
    const R_LDG_A1: u8 = 68;   // 68..71
    const R_LDG_B0: u8 = 72;   // 72..73 (LDG.E.64 = 8 FP8 bytes)
    const R_SCALE_B: u8 = 74;  // per-thread uniform UE8M0 scale byte for `bx*2 + (b_row>>5)`!
    const R_GA0: u8 = 76;      // 76..77
    const R_GA1: u8 = 78;      // 78..79
    const R_GB: u8 = 80;       // 80..81
    const R_GS: u8 = 82;       // 82..83
    const R_STS_A0: u8 = 84;
    const R_STS_A1: u8 = 85;
    const R_STS_B: u8 = 86;
    const R_LDS_A: u8 = 87;
    const R_LDS_B: u8 = 88;
    const R_KTILES: u8 = 89;
    const R_C_3F80: u8 = 90;
    const R_C_8000: u8 = 91;
    const R_T5: u8 = 92;

    const STAGE_A: u32 = 8192;
    const BASE_B: u32 = 16384;
    const STAGE_B: u32 = 4096;

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // Global A pointers (4 threads/row, 2 passes of 64 rows = 128 rows)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // 0..63
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6)); // by*128 + a_row
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    a.shf_l(R_TMP, R_T3, Src::Imm(7), RZ, Ctrl::stall(6)); // 64 * K * 2
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[N, K] FP8 pointers (4 threads/row) + uniform UE8M0 scale ptr S[bx*2 + (b_row >> 5), 0]!
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // b_qtr 0..3
    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // bx*64 + b_row
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // b_qtr * 8 bytes
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B, 1);

    a.shf_r_u32(R_TMP, RZ, Src::Imm(7), R_T0, Ctrl::stall(6)); // b_row >> 5 (0 for warps 0..3, 1 for warps 4..7!)
    a.lea(R_TMP, R_T1, Src::Reg(R_TMP), 1, None, Ctrl::stall(6)); // bx*2 + (b_row >> 5)
    a.imad_wide(R_GS, R_TMP, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B);
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // b_qtr * 16 bytes in FP16 SMEM
    a.lop3(R_STS_B, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B, R_T4, Src::Reg(R_STS_B), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Warp indices + LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid 0..7
    a.shf_r_u32(R_TMP, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm 0..3
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn 0..1

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_TMP, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Unpack 8 FP8 bytes + fold exact power-of-2 UE8M0 scale (`2^(s-117)`) via `4 x HMUL2` (ZERO C_tmp / FFMA!)
    let emit_unpack_1_and_sts_fp8_b = |a: &mut Sm70Asm| {
        // Kick `F2F.F16.F32` (SB3) on XU FIRST so it resolves 100% in parallel with FP8 ALU unpack!
        a.iadd3(R_SC_H2, R_SCALE_B, Src::Imm(10), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(23), RZ, Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SC_H2), Ctrl::stall(1).with_wr(3));
        emit_add_u64_imm(a, R_GS, 1, 1);

        emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
            a,
            R_LDG_B0,
            R_LDG_B0 + 1,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(6).with_wait(1 << 3));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B, R_WF0, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 32, 1);
    emit_unpack_1_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop (Direct-Acc into C_acc, ZERO CS2R, ZERO FFMA!) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;
        let xor_nxt = ((k8 + 1) as u32) * 16;

        for k4 in 0u8..2u8 {
            let a0 = cur_buf + k4 * 2;
            let b0 = cur_buf + 4 + k4 * 2;
            let a1 = cur_buf + 8 + k4 * 2;
            let b1 = cur_buf + 12 + k4 * 2;
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let slot = k4 * 16 + ni * 8 + mi * 4 + step;
                        let d = c_acc(mi, ni, step);
                        let is_last = slot == 31;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(1).with_reuse(reuse);
                        if slot == 0 {
                            c = c.with_wait(1 << cur_sb);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                        if do_nxt {
                            match slot {
                                4 => {
                                    let w = if k8 >= 1 { 1 << 4 } else { 0 };
                                    a.lop3(nxt_buf, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(w));
                                }
                                5 => a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1)),
                                10 => a.lds(MemSize::B128, nxt_buf + 8, nxt_buf, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                12 => a.lds(MemSize::B128, nxt_buf + 4, R_T5, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                14 => a.lds(MemSize::B128, nxt_buf + 12, R_T5, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                16 => a.lds(MemSize::B128, nxt_buf, nxt_buf, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let lbl_skip_store = a.label();
    a.bra(Pred::not_p(0), lbl_skip_store, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(1), Ctrl::stall(1));
    a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(6));
    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

    a.iadd3(R_GB, R_GB, Src::Imm(32), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait(1 << 1));
    a.iadd3_x(R_GB + 1, R_GB + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    emit_unpack_1_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_skip_store);

    // --- Epilogue (`E_ALPHA *= 0.25` compensates `4x` scale boost!) ---
    const E_TID: u8 = 32;
    const E_BX: u8 = 33;
    const E_BY: u8 = 34;
    const E_LANE: u8 = 35;
    const E_WM: u8 = 36;
    const E_WN: u8 = 37;
    const E_ROW0: u8 = 38;
    const E_COL0: u8 = 39;
    const E_PTR: u8 = 40;
    const E_PTR2: u8 = 42;
    const E_2N: u8 = 44;
    const E_16N: u8 = 45;
    const E_C0: u8 = 46;
    const E_C1: u8 = 48;
    const E_C2: u8 = 50;
    const E_C3: u8 = 52;
    const E_ALPHA: u8 = 54;
    const E_BETA: u8 = 55;
    const E_T1: u8 = 56;
    const E_T2: u8 = 57;
    const E_T3: u8 = 58;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_T1, Src::Imm(0x3E80_0000), Ctrl::stall(6)); // 0.25f32 = 1/4
    a.fmul(E_ALPHA, E_ALPHA, Src::Reg(E_T1), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111 | (1 << 4)));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..2u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 8 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(8));
            });

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fp8_hmma_128x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 96,
        barriers: 1,
        smem_bytes: 24_576,
        block_x: 256,
    }
}

/// Peak-throughput Direct-Acc Volta `sm_70` `128×128×32` `HMMA.884` Tensor Core GEMM for Native `FP8`!
/// - `block = 256`, **`regs = 160`** (down from `255`!), **ZERO `C_tmp`, ZERO `CS2R`, ZERO `FFMA`!**
/// - Dual disjoint unpack buffers (`R_WF0` + `R_WF1`) -> ZERO mid-unpack `STS` stall!
/// - Exact power-of-2 `UE8M0` scale (`bx*4 + (b_row>>5)`) folded via `8 x HMUL2` (`E_ALPHA *= 0.25`)!
pub fn emit_fp8_hmma_128x128x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // C_acc: R0..R63 (ZERO C_tmp!)
    const R_BUF0: u8 = 64;     // 64..87
    const R_BUF1: u8 = 88;     // 88..111
    // Unpack scratch inside dead R_BUF0/R_BUF1 (`R64..R111`):
    const R_WF0: u8 = 64;      // 64..67
    const R_WF1: u8 = 68;      // 68..71
    const R_T0: u8 = 72;
    const R_T1: u8 = 73;
    const R_T2: u8 = 74;
    const R_T3: u8 = 75;
    const R_T4: u8 = 76;
    const R_T5: u8 = 77;
    const R_SC_H2: u8 = 78;
    // Persistent registers (`R112..R148` -> `regs = 160`!)
    const R_LDG_A0: u8 = 112;  // 112..115
    const R_LDG_A1: u8 = 116;  // 116..119
    const R_LDG_B: u8 = 120;   // 120..123 (LDG.E.128 = 16 FP8 bytes!)
    const R_GA0: u8 = 124;     // 124..125
    const R_GA1: u8 = 126;     // 126..127
    const R_GB: u8 = 128;      // 128..129
    const R_GS: u8 = 130;      // 130..131 (uniform UE8M0 scale ptr for `bx*4 + (b_row>>5)`!)
    const R_SCALE_B: u8 = 132;
    const R_STS_A0: u8 = 133;
    const R_STS_A1: u8 = 134;
    const R_STS_B0: u8 = 135;
    const R_STS_B1: u8 = 136;
    const R_LDS_A: u8 = 137;   // 137..140 (k8 = 0..3 pre-XORed!)
    const R_LDS_B: u8 = 141;   // 141..144 (k8 = 0..3 pre-XORed!)
    const R_KTILES: u8 = 145;
    const R_C_3F80: u8 = 146;
    const R_C_8000: u8 = 147;
    const R_TMP: u8 = 148;

    const STAGE_A: u32 = 8192;
    const BASE_B: u32 = 16384;
    const STAGE_B: u32 = 8192;

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1));

    // Global A[M, K] FP16 pointers
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    a.shf_l(R_TMP, R_T3, Src::Imm(7), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[N, K] FP8 pointers (2 threads/row) + 1 uniform UE8M0 scale ptr S[bx*4 + (b_row>>5), 0]!
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..127
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B0, 1);

    a.shf_r_u32(R_TMP, RZ, Src::Imm(6), R_T0, Ctrl::stall(6)); // b_row >> 5 = tid >> 6 (0..3, uniform per warp pair!)
    a.lea(R_TMP, R_T1, Src::Reg(R_TMP), 2, None, Ctrl::stall(6)); // bx*4 + (b_row >> 5)
    a.imad_wide(R_GS, R_TMP, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(6));

    // Warp indices + pre-XORed LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.shf_r_u32(R_TMP, RZ, Src::Imm(1), R_T5, Ctrl::stall(1));
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_TMP, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    for k8 in 1u8..4u8 {
        a.lop3(R_LDS_A + k8, R_LDS_A, Src::Imm((k8 as u32) * 16), RZ, 0x3C, Ctrl::stall(1));
    }

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    for k8 in 1u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B, Src::Imm((k8 as u32) * 16), RZ, 0x3C, Ctrl::stall(if k8 == 3 { 6 } else { 1 }));
    }

    // Unpack 16 FP8 bytes into disjoint R_WF0 & R_WF1 + fold exact UE8M0 scale via `8 x HMUL2` -> back-to-back 2x STS.128!
    let emit_unpack_2_and_sts_fp8_b = |a: &mut Sm70Asm| {
        a.iadd3(R_SC_H2, R_SCALE_B, Src::Imm(10), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(23), RZ, Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SC_H2), Ctrl::stall(1).with_wr(3));
        emit_add_u64_imm(a, R_GS, 1, 1);

        emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
            a,
            R_LDG_B,
            R_LDG_B + 1,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        emit_unpack_fp8_2xu32_to_4xf16x2_hmma(
            a,
            R_LDG_B + 2,
            R_LDG_B + 3,
            [R_WF1, R_WF1 + 1, R_WF1 + 2, R_WF1 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(6).with_wait(1 << 3));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1, R_WF1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 32, 1);
    emit_unpack_2_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop: 256 Direct-Acc HMMAs with ZERO LOP3s, ZERO CS2R, ZERO FFMA! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 16, R_LDS_B, 32 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 20, R_LDS_B, 48 * 64, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        for k4 in 0u8..2u8 {
            let a0 = cur_buf + k4 * 2;
            let a1 = cur_buf + 4 + k4 * 2;
            for ni in 0u8..4u8 {
                let br = cur_buf + 8 + ni * 4 + k4 * 2;
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let slot = k4 * 32 + ni * 8 + mi * 4 + step;
                        let d = c_acc(mi, ni, step);
                        let is_last = slot == 63;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(1).with_reuse(reuse);
                        if slot == 0 {
                            c = c.with_wait(1 << cur_sb);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);

                        if do_nxt {
                            let la = R_LDS_A + k8 + 1;
                            let lb = R_LDS_B + k8 + 1;
                            match slot {
                                8 => {
                                    let w = if k8 >= 1 { 1 << 4 } else { 0 };
                                    a.lds(MemSize::B128, nxt_buf, la, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w));
                                }
                                12 => a.lds(MemSize::B128, nxt_buf + 4, la, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                16 => a.lds(MemSize::B128, nxt_buf + 8, lb, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                20 => a.lds(MemSize::B128, nxt_buf + 12, lb, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                24 => a.lds(MemSize::B128, nxt_buf + 16, lb, 32 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                28 => a.lds(MemSize::B128, nxt_buf + 20, lb, 48 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let lbl_skip_store = a.label();
    a.bra(Pred::not_p(0), lbl_skip_store, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(1), Ctrl::stall(1));
    a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(6));
    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

    a.iadd3(R_GB, R_GB, Src::Imm(32), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait(1 << 1));
    a.iadd3_x(R_GB + 1, R_GB + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    emit_unpack_2_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_A + k8, R_LDS_A + k8, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    }
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B + k8, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(if k8 == 3 { 5 } else { 1 }));
    }
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_skip_store);

    // --- Epilogue (`E_ALPHA *= 0.25` compensates `4x` scale boost!) ---
    const E_TID: u8 = 64;
    const E_BX: u8 = 65;
    const E_BY: u8 = 66;
    const E_LANE: u8 = 67;
    const E_WM: u8 = 68;
    const E_WN: u8 = 69;
    const E_ROW0: u8 = 70;
    const E_COL0: u8 = 71;
    const E_PTR: u8 = 72;
    const E_PTR2: u8 = 74;
    const E_2N: u8 = 76;
    const E_16N: u8 = 77;
    const E_C0: u8 = 78;
    const E_C1: u8 = 80;
    const E_C2: u8 = 82;
    const E_C3: u8 = 84;
    const E_ALPHA: u8 = 86;
    const E_BETA: u8 = 87;
    const E_T1: u8 = 88;
    const E_T2: u8 = 89;
    const E_T3: u8 = 90;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_T1, Src::Imm(0x3E80_0000), Ctrl::stall(6)); // 0.25f32 = 1/4
    a.fmul(E_ALPHA, E_ALPHA, Src::Reg(E_T1), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111 | (1 << 4)));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 7, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 8 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(8));
            });

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fp8_hmma_128x128x32_sm70".to_string(),
        code: a.finish(),
        regs: 160,
        barriers: 1,
        smem_bytes: 32_768,
        block_x: 256,
    }
}

/// Peak-bandwidth Direct-Acc 4-Warp 2×-K-Split Volta `sm_70` Small-M (`M ∈ 1..=16`) `16×32×64` `HMMA.884` GEMM for Native `FP8`!
///
/// - **Direct-Acc:** Folds exact power-of-2 `UE8M0` scale `(e+10)<<23` via `8 × HMUL2` (`E_ALPHA *= 0.25`) ->
///   **ZERO `C_tmp`, ZERO `CS2R`, ZERO `FFMA`**, double-buffered `k8` `LDS` overlapping `HMMA.884`!
/// - **4-Warp 2×-K-Split (`block = 128`):** Warps `0,1` compute `k32=0`, Warps `2,3` compute `k32=1` + 2-barrier
///   epilogue SMEM sum -> `2×` warps/SM on narrow DS4 shapes (`wqa/wkv/woa/sh1/sh3`), `7` CTAs/SM = `28` warps/SM!
/// - `grid = (N / 32, ceil(M / 16), 1)`, `N % 32 == 0`, `K % 64 == 0`, ANY `M >= 1`!
/// - `smem = 12,288 B`, `regs = 64`!
///
/// Param buffer (`c[0][0x160..]`):
///   `0x160`: X (u64), `0x168`: W (u64), `0x170`: S (u64), `0x178`: Y / Y_part (u64),
///   `0x180`: N (u32), `0x184`: K (u32), `0x188`: alpha (f32), `0x18C`: beta (f32),
///   `0x190`: M_total (u32), if `strided`: `0x194`: x_row_bytes (u32), `0x198`: y_row_bytes (u32),
///   and if `splitk`: `k_tiles_per_split` at `0x19C` (strided) or `0x194` (non-strided) (`grid.z = split_k`,
///   writing raw unscaled partials to contiguous `Y_part[bz, row, col]`; follow with `splitk_reduce_f32` passing `alpha * 0.25`!).
pub fn emit_fp8_hmma_16x32x32_sm70(strided: bool, splitk: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_M_TOT: u16 = 0x190;
    const P_X_STRIDE: u16 = 0x194;
    const P_Y_STRIDE: u16 = 0x198;
    let p_ktiles_split: u16 = if strided { 0x19C } else { 0x194 };

    // Register map (R0..R61 + 2 PC = 64 regs exact -> 7 CTAs/SM = 28 warps/SM!)
    // C_acc: R0..R7 (ZERO C_tmp!)
    const R_BUF0: u8 = 8;      // 8..15  (A0: 8..11,  B0: 12..15)
    const R_BUF1: u8 = 16;     // 16..23 (A1: 16..19, B1: 20..23)
    const R_LDG_A: u8 = 24;    // 24..27 (zeroed once so !P4 stays 0.0!)
    const R_LDG_B: u8 = 28;    // 28..31 (LDG.E.128 = 16 FP8 bytes!)
    const R_WF0: u8 = 32;      // 32..35
    const R_WF1: u8 = 36;      // 36..39
    const R_GA: u8 = 40;       // 40..41
    const R_GB: u8 = 42;       // 42..43
    const R_GS: u8 = 44;       // 44..45
    const R_SCALE_B: u8 = 46;
    const R_SC_H2: u8 = 47;
    const R_STS_A: u8 = 48;
    const R_STS_B0: u8 = 49;
    const R_STS_B1: u8 = 50;
    const R_LDS_A: u8 = 51;
    const R_LDS_B: u8 = 52;
    const R_KTILES: u8 = 53;
    const R_C_3F80: u8 = 54;
    const R_C_8000: u8 = 55;
    const R_T0: u8 = 56;
    const R_T1: u8 = 57;
    const R_T2: u8 = 58;
    const R_T3: u8 = 59;
    const R_T4: u8 = 60;
    const R_T5: u8 = 61;

    // B: [0..8192] (`0x0000 ^ 0x1000`), A: [8192..12288] (`0x2000 ^ 0x0800`) -> 12,288 B exact, 0 XOR collisions!
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096; // 32 * 64 * 2B
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048; // 16 * 64 * 2B

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/32)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2)); // by (M/16)
    if splitk {
        a.s2r(R_WF0, SR_CTAID_Z, Ctrl::stall(5).with_wr(3)); // bz (split_k)
    }

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.cs2r_zero64(R_LDG_A, Ctrl::stall(1));
    a.cs2r_zero64(R_LDG_A + 2, Ctrl::stall(1));

    if splitk {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(1).with_wait(0b1111));
        a.mov(R_KTILES, Src::Cbuf(0, p_ktiles_split), Ctrl::stall(6));
        a.imad(R_WF0, R_WF0, Src::Reg(R_KTILES), Src::Reg(RZ), false, Ctrl::stall(6)); // k_tile0 = bz * k_tiles_split
        a.shf_l(R_WF0 + 1, R_WF0, Src::Imm(7), RZ, Ctrl::stall(1)); // A start byte offset (k_tile0 * 128)
        a.shf_l(R_WF0 + 2, R_WF0, Src::Imm(6), RZ, Ctrl::stall(1)); // B start byte offset (k_tile0 * 64)
        a.shf_l(R_WF0 + 3, R_WF0, Src::Imm(1), RZ, Ctrl::stall(6)); // S start byte offset (k_tile0 * 2)
    } else {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
        a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64
    }

    // --- Global A[16, 64] FP16 pointer (`128` threads: `a_row = tid>>3` in 0..15, `a_col8 = tid&7` in 0..7) ---
    a.shf_r_u32(R_T4, RZ, Src::Imm(3), R_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_T5, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // a_col8 0..7
    a.lea(R_SCALE_B, R_T2, Src::Reg(R_T4), 4, None, Ctrl::stall(6)); // g_a_row = by*16 + a_row
    a.isetp(4, IntCmp::Lt, false, R_SCALE_B, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    if strided {
        a.mov(R_SC_H2, Src::Cbuf(0, P_X_STRIDE), Ctrl::stall(6));
    } else {
        a.shf_l(R_SC_H2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    }
    a.imad_wide(R_GA, R_SCALE_B, Src::Reg(R_SC_H2), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(1));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // a_col8 * 16 bytes
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GA, R_GA, R_WF0 + 1, 1);
    }

    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_T5, Ctrl::stall(1)); // a_k32 (0..1)
    a.lop3(R_T5, R_T5, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));    // a_sub (0..3)
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_A);
    a.lop3(R_SCALE_B, R_T5, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T4, Src::Reg(R_SCALE_B), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6)); // + a_k32 * 1024
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B[32, 64] FP8 pointer (`128` threads: `b_row = tid>>2`, `b_k32 = (tid>>1)&1`, `b_half = tid&1`) ---
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row 0..31
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // b_k32 0..1
    a.lea(R_SCALE_B, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // bx*32 + b_row
    a.imad_wide(R_GB, R_SCALE_B, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // b_half * 16
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 5, None, Ctrl::stall(6)); // + b_k32 * 32
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GB, R_GB, R_WF0 + 2, 1);
    }

    // Scale pointer `S[bx, b_k32]` (advances by +2 per K=64 tile!)
    a.shf_r_u32(R_SC_H2, RZ, Src::Imm(5), R_T3, Ctrl::stall(6)); // K / 32
    a.imad_wide(R_GS, R_T1, Src::Reg(R_SC_H2), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B1, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GS, R_GS, R_WF0 + 3, 1);
    }

    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes in FP16 SMEM
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 11, None, Ctrl::stall(6)); // + b_k32 * 2048
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(6));

    // --- LDS base addresses (`lane = tid & 31`, `wid = tid >> 5` in 0..3, `wn = wid & 1`, `kh = wid >> 1`) ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid
    a.lop3(R_T2, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // wn (0..1)
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // kh (0..1)

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6)); // + kh * 1024
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6)); // + wn * 16
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, R_T0, Src::Reg(R_LDS_B), 11, None, Ctrl::stall(6)); // + kh * 2048
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Direct-Acc unpack: fold exact power-of-2 UE8M0 scale `(e+10)<<23` via `8 x HMUL2` (`E_ALPHA *= 0.25`)!
    // 8-way interleaved unpack hides 100% of 15-cycle `F2F` scale latency and 4-cycle ALU RAW stalls!
    let emit_unpack_and_sts_fp8_b = |a: &mut Sm70Asm| {
        a.iadd3(R_SC_H2, R_SCALE_B, Src::Imm(10), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(23), RZ, Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SC_H2), Ctrl::stall(1).with_wr(3));
        emit_add_u64_imm(a, R_GS, 2, 1);

        emit_unpack_fp8_4xu32_to_8xf16x2_hmma(
            a,
            R_LDG_B,
            R_WF0,
            R_WF1,
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(6).with_wait(1 << 3));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1, R_WF1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=64 tile into stage 0 ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 64, 1);
    emit_unpack_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 loop: Direct-Acc 32 HMMA.884/warp with double-buffered k8 LDS, ZERO CS2R, ZERO FFMA! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    // Issue ISETP early and hide 13-cycle predicate latency behind k8=0 LDS + k8=1 addr XOR!
    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(4).with_wr(5));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(1));
    a.lop3(R_T4, R_LDS_A, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_T5, R_LDS_B, Src::Imm(16), RZ, 0x3C, Ctrl::stall(11));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        if do_nxt {
            if k8 >= 1 {
                let xor_nxt = ((k8 + 1) as u32) * 16;
                a.lop3(R_T4, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << cur_sb));
                a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
            }
            let w_prev = if k8 >= 1 { 1 << 4 } else { 0 };
            a.lds(MemSize::B128, nxt_buf, R_T4, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_prev));
            a.lds(MemSize::B128, nxt_buf + 4, R_T5, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }

        for k4 in 0u8..2u8 {
            let ar = cur_buf + k4 * 2;
            let br = cur_buf + 4 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << cur_sb } else { 0 };
            for step in 0u8..4u8 {
                let d = step * 2;
                let is_last = k4 == 1 && step == 3;
                let reuse = if step < 3 { 0b11 } else { 0 };
                let mut c = Ctrl::stall(if is_last { 5 } else { 2 }).with_reuse(reuse);
                if step == 0 && wait_first != 0 {
                    c = c.with_wait(wait_first);
                }
                if is_last {
                    c = c.with_wr(4);
                }
                a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
            }
        }
    }

    let lbl_done_k = a.label();
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 64, 1);
    emit_unpack_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 2-barrier K-split sum + `E_ALPHA *= 0.25` + optional `beta` + guarded STG.E.64 ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_ROW2: u8 = 23;
    const E_PTR: u8 = 24;  // 24..25
    const E_PTR2: u8 = 26; // 26..27
    const E_YSTRIDE: u8 = 28;
    const E_2Y: u8 = 29;
    const E_C0: u8 = 30;   // 30..31
    const E_C1: u8 = 32;   // 32..33
    const E_C2: u8 = 34;   // 34..35
    const E_C3: u8 = 36;   // 36..37
    const E_ALPHA: u8 = 38;
    const E_BETA: u8 = 39;
    const E_T1: u8 = 40;
    const E_T2: u8 = 41;
    const E_T3: u8 = 42;
    const E_SM: u8 = 43;

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2));
    if splitk {
        a.s2r(E_ALPHA, SR_CTAID_Z, Ctrl::stall(5).with_wr(3)); // E_ALPHA holds bz in splitk mode!
    }

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(if splitk { 0b1111 } else { 0b111 }));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // wid (0..3)
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // wn (0..1)
    a.shf_r_u32(E_T2, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));  // kh (0..1)
    a.shf_l(E_SM, E_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lea(E_SM, E_WN, Src::Reg(E_SM), 10, None, Ctrl::stall(6)); // wn*1024 + lane*32
    a.isetp(3, IntCmp::Eq, false, E_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3: kh==0

    a.guarded(Pred::not_p(3), |a| {
        a.sts(MemSize::B128, E_SM, 0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, E_SM, 4, 16, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let lbl_exit = a.label();
    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(5));

    a.lds(MemSize::B128, 8, E_SM, 0, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B128, 12, E_SM, 16, Ctrl::stall(5).with_wr(2));
    for r in 0u8..8u8 {
        let w = if r == 0 { 1 << 2 } else { 0 };
        a.fadd(r, r, Src::Reg(8 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
    }

    // row0 = by*16 + ((lane&4)<<1) | ((lane&16)>>2) | (lane&1)
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 4, None, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    if splitk {
        // Contiguous Y_part[bz, row0, col0] (even when strided == true; splitk_reduce_f32 handles strided Y_dst + alpha*0.25 + beta!)
        a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(E_YSTRIDE, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        a.imad(E_T3, E_ALPHA, Src::Cbuf(0, P_M_TOT), Src::Reg(E_ROW0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR, E_T3, Src::Reg(E_YSTRIDE), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    } else {
        a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
        a.mov(E_T1, Src::Imm(0x3E80_0000), Ctrl::stall(6)); // 0.25f32 compensates 4x scale boost!
        a.fmul(E_ALPHA, E_ALPHA, Src::Reg(E_T1), Ctrl::stall(1));
        a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
        a.fsetp(1, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(5), PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(6), PredOp::And, Ctrl::stall(13));
        if strided {
            a.mov(E_YSTRIDE, Src::Cbuf(0, P_Y_STRIDE), Ctrl::stall(6));
        } else {
            a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
            a.shf_l(E_YSTRIDE, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        }
        a.imad_wide(E_PTR, E_ROW0, Src::Reg(E_YSTRIDE), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    }
    a.shf_l(E_T2, E_COL0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_T2, 3);
    a.shf_l(E_2Y, E_YSTRIDE, Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2Y, 3);

    if !splitk {
        a.guarded(Pred::p(1), |a| {
            a.ldg_e(MemSize::B64, E_C0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, E_C2, E_PTR, 16, Ctrl::stall(1).with_wr(0));
        });
        a.guarded(Pred::p(2), |a| {
            a.ldg_e(MemSize::B64, E_C1, E_PTR2, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B64, E_C3, E_PTR2, 16, Ctrl::stall(5).with_wr(1));
        });

        for r in 0u8..8u8 {
            a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if r == 7 { 6 } else { 1 }));
        }

        a.guarded(Pred::p(1), |a| {
            a.ffma(0, E_C0, Src::Reg(E_BETA), Src::Reg(0), Ctrl::stall(1).with_wait(1 << 0));
            a.ffma(1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(1), Ctrl::stall(1));
            a.ffma(4, E_C2, Src::Reg(E_BETA), Src::Reg(4), Ctrl::stall(1));
            a.ffma(5, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(5), Ctrl::stall(6));
        });
        a.guarded(Pred::p(2), |a| {
            a.ffma(2, E_C1, Src::Reg(E_BETA), Src::Reg(2), Ctrl::stall(1).with_wait(1 << 1));
            a.ffma(3, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(3), Ctrl::stall(1));
            a.ffma(6, E_C3, Src::Reg(E_BETA), Src::Reg(6), Ctrl::stall(1));
            a.ffma(7, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(7), Ctrl::stall(6));
        });
    }

    a.guarded(Pred::p(5), |a| {
        a.stg_e(MemSize::B64, E_PTR, 0, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR, 4, 16, Ctrl::stall(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.stg_e(MemSize::B64, E_PTR2, 2, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR2, 6, 16, Ctrl::stall(5));
    });

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (strided, splitk) {
            (false, false) => "sass_fp8_hmma_16x32x32_sm70".to_string(),
            (true, false) => "sass_fp8_hmma_16x32x32_strided_sm70".to_string(),
            (false, true) => "sass_fp8_hmma_16x32x32_sk_sm70".to_string(),
            (true, true) => "sass_fp8_hmma_16x32x32_strided_sk_sm70".to_string(),
        },
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 128,
    }
}

/// Peak-bandwidth Direct-Acc 4-Warp 4×-K-Split Volta `sm_70` Small-M (`M ∈ 1..=32`) `16×32×128` `HMMA.884` GEMM for Native `FP8`!
///
/// Doubles weight throughput per `BAR.SYNC` over `16×32×64` (`32 B/thread = 4,096 B/CTA/iter`, matching
/// `bf16_hmma_16x32x64`'s 128B full-L2-cacheline fetches!):
/// - **Full 128B Coalesced L2 Cacheline per Row:** Every 8 consecutive threads read `128 B` contiguous `W[row, k..k+128]`
///   across 2 row passes (`b_row0` and `b_row0 + 16`), sharing ONE single `LDG.E.8` + ONE `F2F` scale across all 32 FP8 bytes!
/// - **4-Warp 4×-K-Split (`block = 128`):** Warp `wid ∈ 0..3` computes `k32 = wid` across BOTH `N`-tiles (`ni ∈ {0, 1}`,
///   `R0..R15`), halving `A` `LDS.128` traffic and hitting 7/8 `A` register-reuse cache!
/// - **`24,576 B` Double-Buffered SMEM (`4` CTAs/SM on GV100's 96 KiB carveout!), `regs = 88`, `2×` fewer `BAR.SYNC`s!**
/// - Exact same param ABI as `emit_fp8_hmma_16x32x32_sm70` with `K % 128 == 0` (`k_tiles_per_split = (K / 128) / sk`).
pub fn emit_fp8_hmma_16x32x128_sm70(strided: bool, splitk: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_M_TOT: u16 = 0x190;
    const P_X_STRIDE: u16 = 0x194;
    const P_Y_STRIDE: u16 = 0x198;
    let p_ktiles_split: u16 = if strided { 0x19C } else { 0x194 };

    // Register map (R0..R79 + 2 PC = 81 <= 88 -> 4 CTAs/SM = 16 warps/SM at 24 KiB SMEM!)
    // R0..R15: C_acc (`ni=0`: 0..7, `ni=1`: 8..15)
    const R_BUF0: u8 = 16;   // 16..27 (A0: 16..19, B0_0: 20..23, B0_1: 24..27)
    const R_BUF1: u8 = 28;   // 28..39 (A1: 28..31, B1_0: 32..35, B1_1: 36..39)
    // Unpack temporaries aliased to dead R_BUF0/R_BUF1 after SB4!
    const R_WF0: u8 = 16;    // 16..19 (4-aligned!)
    const R_WF1: u8 = 20;    // 20..23 (4-aligned!)
    const R_WF2: u8 = 24;    // 24..27 (4-aligned!)
    const R_WF3: u8 = 28;    // 28..31 (4-aligned!)
    const R_LDG_A0: u8 = 40; // 40..43 (zeroed once so !P4 stays 0.0!)
    const R_LDG_A1: u8 = 44; // 44..47 (zeroed once so !P4 stays 0.0!)
    const R_LDG_B0: u8 = 48; // 48..51 (16 FP8 bytes of row b_row0)
    const R_LDG_B1: u8 = 52; // 52..55 (16 FP8 bytes of row b_row0 + 16)
    const R_GA: u8 = 56;     // 56..57
    const R_GB0: u8 = 58;    // 58..59
    const R_GB1: u8 = 60;    // 60..61
    const R_GS: u8 = 62;     // 62..63
    const R_SCALE_B: u8 = 64;
    const R_SC_H2: u8 = 65;
    const R_STS_A: u8 = 66;
    const R_STS_B0: u8 = 67;
    const R_STS_B1: u8 = 68;
    const R_LDS_A: u8 = 69;
    const R_LDS_B: u8 = 70;
    const R_KTILES: u8 = 71;
    const R_C_3F80: u8 = 72;
    const R_C_8000: u8 = 73;
    const R_T0: u8 = 74;
    const R_T1: u8 = 75;
    const R_T2: u8 = 76;
    const R_T3: u8 = 77;
    const R_T4: u8 = 78;
    const R_T5: u8 = 79;

    // B: [0..16384) (`0x0000 ^ 0x2000`), A: [16384..24576) (`0x4000 ^ 0x1000`) -> 24,576 B exact, 0 XOR collisions!
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 8192;  // 4 * 32 * 32 * 2B
    const BASE_A: u32 = 16_384;
    const STAGE_A: u32 = 4096;  // 4 * 16 * 32 * 2B

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/32)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2)); // by (M/16)
    if splitk {
        a.s2r(R_WF0, SR_CTAID_Z, Ctrl::stall(5).with_wr(3)); // bz (split_k)
    }

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    if splitk {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(1).with_wait(0b1111));
        a.mov(R_KTILES, Src::Cbuf(0, p_ktiles_split), Ctrl::stall(6));
        a.imad(R_WF0, R_WF0, Src::Reg(R_KTILES), Src::Reg(RZ), false, Ctrl::stall(6)); // k_tile0 = bz * k_tiles_split
        a.shf_l(R_WF0 + 1, R_WF0, Src::Imm(8), RZ, Ctrl::stall(1)); // A start byte offset (k_tile0 * 256)
        a.shf_l(R_WF0 + 2, R_WF0, Src::Imm(7), RZ, Ctrl::stall(1)); // B start byte offset (k_tile0 * 128)
        a.shf_l(R_WF0 + 3, R_WF0, Src::Imm(2), RZ, Ctrl::stall(6)); // S start byte offset (k_tile0 * 4)
    } else {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
        a.shf_r_u32(R_KTILES, RZ, Src::Imm(7), R_T3, Ctrl::stall(1)); // K / 128
    }

    // --- Global A[16, 128] FP16 (`a_row = tid>>3` in 0..15, `a_col8 = tid&7` in 0..7; load 0 at +0, load 1 at +128) ---
    a.shf_r_u32(R_T4, RZ, Src::Imm(3), R_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_T5, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // a_col8 0..7
    a.lea(R_SCALE_B, R_T2, Src::Reg(R_T4), 4, None, Ctrl::stall(6)); // g_a_row = by*16 + a_row
    a.isetp(4, IntCmp::Lt, false, R_SCALE_B, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    if strided {
        a.mov(R_SC_H2, Src::Cbuf(0, P_X_STRIDE), Ctrl::stall(6));
    } else {
        a.shf_l(R_SC_H2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    }
    a.imad_wide(R_GA, R_SCALE_B, Src::Reg(R_SC_H2), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(1));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // a_col8 * 16 B
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GA, R_GA, R_WF0 + 1, 1);
    }

    // R_STS_A = BASE_A + (a_col8>>2)*1024 + a_row*64 + ((a_col8&3)*16 ^ swiz(a_row)); load 1 stores at +2048!
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_T5, Ctrl::stall(1)); // a_k32_lo (0..1)
    a.lop3(R_T5, R_T5, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));    // a_sub (0..3)
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_A);
    a.lop3(R_SCALE_B, R_T5, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T4, Src::Reg(R_SCALE_B), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6)); // + a_k32_lo * 1024
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B[32, 128] FP8 (8 threads/row = 128B full L2 cacheline! Pass 0: b_row0=tid>>3, Pass 1: +16*K) ---
    // R_T4 already holds `tid >> 3` = b_row0 (0..15)!
    a.lop3(R_T5, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));     // b_c16 (0..7) — must wait 6 cyc before reading R_T5!
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1));  // b_k32 (0..3)
    a.lop3(R_SC_H2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));  // b_half (0..1)
    a.lea(R_SCALE_B, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // bx*32 + b_row0
    a.imad_wide(R_GB0, R_SCALE_B, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(1));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6));      // b_c16 * 16 B
    emit_add_u64_reg(&mut a, R_GB0, R_GB0, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GB0, R_GB0, R_WF0 + 2, 1);
    }
    a.shf_l(R_STS_B0, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));      // 16 * K
    emit_add_u64_reg(&mut a, R_GB1, R_GB0, R_STS_B0, 1);

    // Scale pointer `S[bx, b_k32]` (1 single byte covers BOTH Pass 0 and Pass 1! Advances by +4 per K=128!)
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T3, Ctrl::stall(6));      // K / 32
    a.imad_wide(R_GS, R_T1, Src::Reg(R_T5), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B1, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GS, R_GS, R_WF0 + 3, 1);
    }

    // R_STS_B0 = BASE_B + b_k32*2048 + b_row0*64 + ((b_half*32) ^ swiz(b_row0)); Pass 1 stores at +1024!
    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_B0);
    a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(5), RZ, Ctrl::stall(6));    // b_half * 32 B
    a.lop3(R_STS_B0, R_SC_H2, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 11, None, Ctrl::stall(6)); // + b_k32 * 2048
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(6));

    // --- LDS base addresses (`lane = tid & 31`, `wid = tid >> 5` in 0..3 -> k32 = wid!) ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid (0..3)

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6)); // + wid * 1024
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6)); // b_row in 0..15 (ni=1 at +1024!)
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, R_T0, Src::Reg(R_LDS_B), 11, None, Ctrl::stall(6)); // + wid * 2048
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Direct-Acc unpack of ALL 32 FP8 bytes (B0 + B1) sharing ONE scale byte + ONE F2F -> 4 × STS.128!
    let emit_unpack_2_and_sts_fp8_b = |a: &mut Sm70Asm| {
        a.iadd3(R_SC_H2, R_SCALE_B, Src::Imm(10), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(23), RZ, Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SC_H2), Ctrl::stall(1).with_wr(3));
        emit_add_u64_imm(a, R_GS, 4, 1);

        emit_unpack_fp8_4xu32_to_8xf16x2_hmma(
            a,
            R_LDG_B0,
            R_WF0,
            R_WF1,
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        emit_unpack_fp8_4xu32_to_8xf16x2_hmma(
            a,
            R_LDG_B1,
            R_WF2,
            R_WF3,
            [R_T0, R_T1, R_T2, R_T3],
            R_C_3F80,
            R_C_8000,
        );
        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(6).with_wait(1 << 3));
        for base_wf in [R_WF0, R_WF1, R_WF2, R_WF3] {
            for k in 0u8..4u8 {
                let st = if base_wf == R_WF3 && k == 3 { 8 } else { 1 };
                a.hmul2(base_wf + k, base_wf + k, R_SC_H2, Ctrl::stall(st));
            }
        }
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B0, R_WF2, 1024, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF3, 1024, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=128 tile into stage 0 ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 128, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB0, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 2048, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 256, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB0, 128, 1);
    emit_add_u64_imm(&mut a, R_GB1, 128, 1);
    emit_unpack_2_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=128 loop: Direct-Acc 64 HMMA.884/warp (ni=0,1) with double-buffered k8 LDS! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_B, 1024, Ctrl::stall(3).with_wr(5));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(1));
    a.lop3(R_T4, R_LDS_A, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_T5, R_LDS_B, Src::Imm(16), RZ, 0x3C, Ctrl::stall(11));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 128, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        if do_nxt {
            if k8 >= 1 {
                let xor_nxt = ((k8 + 1) as u32) * 16;
                a.lop3(R_T4, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << cur_sb));
                a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
            }
            let w_prev = if k8 >= 1 { 1 << 4 } else { 0 };
            a.lds(MemSize::B128, nxt_buf, R_T4, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_prev));
            a.lds(MemSize::B128, nxt_buf + 4, R_T5, 0, Ctrl::stall(1).with_wr(nxt_sb));
            a.lds(MemSize::B128, nxt_buf + 8, R_T5, 1024, Ctrl::stall(1).with_wr(nxt_sb));
        }

        for k4 in 0u8..2u8 {
            let ar = cur_buf + k4 * 2;
            let b0 = cur_buf + 4 + k4 * 2;
            let b1 = cur_buf + 8 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << cur_sb } else { 0 };
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for step in 0u8..4u8 {
                    let d = ni * 8 + step * 2;
                    let is_last = k4 == 1 && ni == 1 && step == 3;
                    let reuse_a = !(ni == 1 && step == 3);
                    let reuse_b = step < 3;
                    let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                    let mut c = Ctrl::stall(if is_last { 5 } else { 1 }).with_reuse(reuse);
                    if ni == 0 && step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }

    let lbl_done_k = a.label();
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 2048, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 256, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB0, 128, 1);
    emit_add_u64_imm(&mut a, R_GB1, 128, 1);
    emit_unpack_2_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 4-warp deterministic SMEM reduction -> 2-warp parallel store (wn = wid in {0, 1})! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_ROW2: u8 = 23;
    const E_PTR: u8 = 24;  // 24..25
    const E_PTR2: u8 = 26; // 26..27
    const E_YSTRIDE: u8 = 28;
    const E_2Y: u8 = 29;
    const E_C0: u8 = 30;   // 30..31
    const E_C1: u8 = 32;   // 32..33
    const E_C2: u8 = 34;   // 34..35
    const E_C3: u8 = 36;   // 36..37
    const E_ALPHA: u8 = 38;
    const E_BETA: u8 = 39;
    const E_T1: u8 = 40;
    const E_T2: u8 = 41;
    const E_T3: u8 = 42;
    const E_SM: u8 = 43;

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2));
    if splitk {
        a.s2r(E_ALPHA, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));
    }

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(if splitk { 0b1111 } else { 0b111 }));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // wid (0..3)
    a.shf_l(E_SM, E_LANE, Src::Imm(6), RZ, Ctrl::stall(6));    // lane * 64
    a.lea(E_SM, E_WN, Src::Reg(E_SM), 11, None, Ctrl::stall(6)); // wid * 2048 + lane * 64

    a.sts(MemSize::B128, E_SM, 0, 0, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, E_SM, 4, 16, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, E_SM, 8, 32, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, E_SM, 12, 48, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Only warps 0 (ni=0) and 1 (ni=1) reduce across all 4 K32 warps & store in parallel!
    a.isetp(3, IntCmp::Lt, false, E_WN, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(5));

    a.shf_l(E_SM, E_LANE, Src::Imm(6), RZ, Ctrl::stall(6));    // lane * 64
    a.lea(E_SM, E_WN, Src::Reg(E_SM), 5, None, Ctrl::stall(6)); // lane * 64 + wn * 32
    a.lds(MemSize::B128, 0, E_SM, 0, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B128, 4, E_SM, 16, Ctrl::stall(5).with_wr(2));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for kw in 1i32..4i32 {
        let off = kw * 2048;
        a.lds(MemSize::B128, 8, E_SM, off, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, 12, E_SM, off + 16, Ctrl::stall(5).with_wr(2));
        for r in 0u8..8u8 {
            let w = if r == 0 { 1 << 2 } else { 0 };
            a.fadd(r, r, Src::Reg(8 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
        }
    }

    // row0 = by*16 + ((lane&4)<<1) | ((lane&16)>>2) | (lane&1)
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 4, None, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    if splitk {
        a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(E_YSTRIDE, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        a.imad(E_T3, E_ALPHA, Src::Cbuf(0, P_M_TOT), Src::Reg(E_ROW0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR, E_T3, Src::Reg(E_YSTRIDE), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    } else {
        a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
        a.mov(E_T1, Src::Imm(0x3E80_0000), Ctrl::stall(6)); // 0.25f32 compensates 4x scale boost!
        a.fmul(E_ALPHA, E_ALPHA, Src::Reg(E_T1), Ctrl::stall(1));
        a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
        a.fsetp(1, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(5), PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(6), PredOp::And, Ctrl::stall(13));
        if strided {
            a.mov(E_YSTRIDE, Src::Cbuf(0, P_Y_STRIDE), Ctrl::stall(6));
        } else {
            a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
            a.shf_l(E_YSTRIDE, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        }
        a.imad_wide(E_PTR, E_ROW0, Src::Reg(E_YSTRIDE), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    }
    a.shf_l(E_T2, E_COL0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_T2, 3);
    a.shf_l(E_2Y, E_YSTRIDE, Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2Y, 3);

    if !splitk {
        a.guarded(Pred::p(1), |a| {
            a.ldg_e(MemSize::B64, E_C0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, E_C2, E_PTR, 16, Ctrl::stall(1).with_wr(0));
        });
        a.guarded(Pred::p(2), |a| {
            a.ldg_e(MemSize::B64, E_C1, E_PTR2, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B64, E_C3, E_PTR2, 16, Ctrl::stall(5).with_wr(1));
        });

        for r in 0u8..8u8 {
            a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if r == 7 { 6 } else { 1 }));
        }

        a.guarded(Pred::p(1), |a| {
            a.ffma(0, E_C0, Src::Reg(E_BETA), Src::Reg(0), Ctrl::stall(1).with_wait(1 << 0));
            a.ffma(1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(1), Ctrl::stall(1));
            a.ffma(4, E_C2, Src::Reg(E_BETA), Src::Reg(4), Ctrl::stall(1));
            a.ffma(5, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(5), Ctrl::stall(6));
        });
        a.guarded(Pred::p(2), |a| {
            a.ffma(2, E_C1, Src::Reg(E_BETA), Src::Reg(2), Ctrl::stall(1).with_wait(1 << 1));
            a.ffma(3, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(3), Ctrl::stall(1));
            a.ffma(6, E_C3, Src::Reg(E_BETA), Src::Reg(6), Ctrl::stall(1));
            a.ffma(7, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(7), Ctrl::stall(6));
        });
    }

    a.guarded(Pred::p(5), |a| {
        a.stg_e(MemSize::B64, E_PTR, 0, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR, 4, 16, Ctrl::stall(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.stg_e(MemSize::B64, E_PTR2, 2, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR2, 6, 16, Ctrl::stall(5));
    });

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (strided, splitk) {
            (false, false) => "sass_fp8_hmma_16x32x128_sm70".to_string(),
            (true, false) => "sass_fp8_hmma_16x32x128_strided_sm70".to_string(),
            (false, true) => "sass_fp8_hmma_16x32x128_sk_sm70".to_string(),
            (true, true) => "sass_fp8_hmma_16x32x128_strided_sk_sm70".to_string(),
        },
        code: a.finish(),
        regs: 88,
        barriers: 1,
        smem_bytes: 24_576,
        block_x: 128,
    }
}

/// PR #26 Peak-Bandwidth Decode `FP8 (E4M3FN + ue8m0 32×32) HMMA.884 16×16×128` (`M = 1..=16`)!
///
/// Combines FULL 128B L2-cacheline-per-row coalescing (`4` rows/warp, ZERO L1 tag-replay!) with
/// single-pass `16 B`/thread W unpack (`2×` fewer ALU insns than `16×32×128`), `64` regs + `16 KiB` SMEM
/// (`6` CTAs/SM = `24` warps/SM, `1.5×` occupancy), `2×` more N-CTAs (`N / 16` -> `wq_b = 512` CTAs, `wo_b = 320` CTAs at `sk = 1`!),
/// AND direct `F32 / F16 / BF16` epilogue!
/// - `100%` bit-exact across `M = 1..=16` (`H(M=1) == H(M=16)` when `sk` is fixed!).
/// - Grid: `(N / 16, (M + 15) / 16, sk)` (`N % 16 == 0`, `K % 128 == 0`, `k_tiles_split = (K / 128) / sk`).
pub fn emit_fp8_hmma_16x16x128_sm70(strided: bool, splitk: bool, out_mode: u8) -> GeneratedKernel {
    assert!(!(splitk && out_mode != 0), "splitk mode writes F32 partials (out_mode=0)");
    let mut a = Sm70Asm::new();

    const P_M_TOT: u16 = 0x190;
    const P_X_STRIDE: u16 = 0x194;
    const P_Y_STRIDE: u16 = 0x198;
    let p_ktiles_split: u16 = if strided { 0x19C } else { 0x194 };

    // Exact 64-reg map (R0..R61 + 2 PC = 64 -> 6 CTAs/SM = 24 warps/SM at 16 KiB SMEM!)
    // C_acc: R0..R7; R_BUF0 (8..11) is reused as 4 scratch regs during `emit_unpack_and_sts_fp8_b`!
    const R_BUF0: u8 = 8;      // 8..15  (A0: 8..11,  B0: 12..15)
    const R_BUF1: u8 = 16;     // 16..23 (A1: 16..19, B1: 20..23)
    const R_LDG_A0: u8 = 24;   // 24..27
    const R_LDG_A1: u8 = 28;   // 28..31
    const R_LDG_B: u8 = 32;    // 32..35 (16 FP8 bytes!)
    const R_WF0: u8 = 36;      // 36..39
    const R_WF1: u8 = 40;      // 40..43
    const R_GA: u8 = 44;       // 44..45
    const R_GB: u8 = 46;       // 46..47
    const R_GS: u8 = 48;       // 48..49
    const R_SCALE_B: u8 = 50;
    const R_SC_H2: u8 = 51;
    const R_STS_A: u8 = 52;
    const R_STS_B0: u8 = 53;
    const R_STS_B1: u8 = 54;
    const R_LDS_A: u8 = 55;
    const R_LDS_B: u8 = 56;
    const R_KTILES: u8 = 57;
    const R_C_3F80: u8 = 58;
    const R_C_8000: u8 = 59;
    const R_T4: u8 = 60;
    const R_T5: u8 = 61;

    // B: [0..8192) (`0x0000 ^ 0x1000`), A: [8192..16384) (`0x2000 ^ 0x1000`) -> 16,384 B exact, 0 XOR collisions!
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096; // 4 k32 * 16 rows * 64 B
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 4096; // 4 k32 * 16 rows * 64 B

    // Prologue scratch aliases (inside dead R_BUF0..R_BUF1 = 8..15 BEFORE main loop!)
    const P_T0: u8 = 8;
    const P_T1: u8 = 9;
    const P_T2: u8 = 10;
    const P_T3: u8 = 11;
    const P_T6: u8 = 12;
    const P_T7: u8 = 13;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(P_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(P_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/16)
    a.s2r(P_T2, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2)); // by (M/16)
    if splitk {
        a.s2r(R_WF0, SR_CTAID_Z, Ctrl::stall(5).with_wr(3)); // bz
    }

    a.mov(R_C_3F80, Src::Imm(0x3F80_3F80), Ctrl::stall(1));
    a.mov(R_C_8000, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    if splitk {
        a.mov(P_T3, Src::Cbuf(0, P_K), Ctrl::stall(1).with_wait(0b1111));
        a.mov(R_KTILES, Src::Cbuf(0, p_ktiles_split), Ctrl::stall(6));
        a.imad(R_WF0, R_WF0, Src::Reg(R_KTILES), Src::Reg(RZ), false, Ctrl::stall(6)); // k128_0 = bz * ktiles_split
        a.shf_l(R_WF0 + 1, R_WF0, Src::Imm(8), RZ, Ctrl::stall(1)); // A start byte offset (k128_0 * 256)
        a.shf_l(R_WF0 + 2, R_WF0, Src::Imm(7), RZ, Ctrl::stall(1)); // B start byte offset (k128_0 * 128)
        a.shf_l(R_WF0 + 3, R_WF0, Src::Imm(2), RZ, Ctrl::stall(6)); // S start byte offset (k128_0 * 4)
    } else {
        a.mov(P_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
        a.shf_r_u32(R_KTILES, RZ, Src::Imm(7), P_T3, Ctrl::stall(1)); // K / 128
    }

    // --- Global A[16, 128] FP16 pointer (`a_row = tid>>3`, `a_col8 = tid&7`: LDG0 at +0, LDG1 at +128) ---
    a.shf_r_u32(R_T4, RZ, Src::Imm(3), P_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_T5, P_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // a_col8 0..7
    a.lea(R_SCALE_B, P_T2, Src::Reg(R_T4), 4, None, Ctrl::stall(6)); // g_a_row = by*16 + a_row
    a.isetp(4, IntCmp::Lt, false, R_SCALE_B, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    if strided {
        a.mov(R_SC_H2, Src::Cbuf(0, P_X_STRIDE), Ctrl::stall(6));
    } else {
        a.shf_l(R_SC_H2, P_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    }
    a.imad_wide(R_GA, R_SCALE_B, Src::Reg(R_SC_H2), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(1));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // a_col8 * 16 B
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GA, R_GA, R_WF0 + 1, 1);
    }

    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_T5, Ctrl::stall(1)); // a_k32 (0..1)
    a.lop3(R_T5, R_T5, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));    // a_sub (0..3)
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_A);
    a.lop3(R_SCALE_B, R_T5, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T4, Src::Reg(R_SCALE_B), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6)); // + a_k32 * 1024
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B[16, 128] FP8 pointer (`b_row = tid>>3`, `b_k32 = (tid>>1)&3`, `b_half = tid&1`: 128B/row coalesced!) ---
    // Note R_T4 ALREADY holds `b_row = tid >> 3` (`0..15`)!
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), P_T0, Ctrl::stall(1));
    a.lop3(R_T5, P_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));      // b_half (0..1)
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1)); // b_k32 (0..3)
    a.lea(R_SCALE_B, P_T1, Src::Reg(R_T4), 4, None, Ctrl::stall(6));   // g_b_row = bx*16 + b_row
    a.imad_wide(R_GB, R_SCALE_B, Src::Reg(P_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // b_half * 16 B
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 5, None, Ctrl::stall(6)); // + b_k32 * 32 B
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GB, R_GB, R_WF0 + 2, 1);
    }

    // Scale pointer `S[bx >> 1, k128_0 * 4 + b_k32]` (advances by +4 per K=128!)
    a.shf_r_u32(P_T6, RZ, Src::Imm(1), P_T1, Ctrl::stall(1)); // bx >> 1
    a.shf_r_u32(P_T7, RZ, Src::Imm(5), P_T3, Ctrl::stall(6)); // K / 32
    a.imad_wide(R_GS, P_T6, Src::Reg(P_T7), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B1, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GS, R_GS, R_WF0 + 3, 1);
    }

    // R_STS_B0 = BASE_B + b_k32*1024 + b_row*64 + ((b_half*32) ^ swiz(b_row) ^ ((b_k32 & 2) << 3))
    emit_swiz(&mut a, R_SCALE_B, R_T4, R_STS_B0);
    a.lop3(P_T6, R_STS_B1, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(P_T6, P_T6, Src::Imm(3), RZ, Ctrl::stall(6)); // (b_k32 & 2) << 3 (0 or 16)
    a.lop3(R_SCALE_B, R_SCALE_B, Src::Reg(P_T6), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 B
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_SCALE_B), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 10, None, Ctrl::stall(6)); // + b_k32 * 1024
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(6));

    // --- LDS base addresses (`lane = tid & 31`, `wid = tid >> 5` in 0..3 -> k32 = wid!) ---
    a.lop3(R_T4, P_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(P_T0, RZ, Src::Imm(5), P_T0, Ctrl::stall(6)); // wid (0..3)

    a.lop3(P_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(P_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(P_T1, RZ, Src::Imm(2), P_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(P_T3, P_T3, Src::Reg(P_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, P_T1, P_T3, R_LDS_A);
    a.lea(R_LDS_A, P_T3, Src::Reg(P_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, P_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6)); // + wid * 1024
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(P_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(P_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(P_T1, RZ, Src::Imm(2), P_T1, Ctrl::stall(6));
    a.lop3(P_T3, P_T3, Src::Reg(P_T1), R_LDS_B, 0xFE, Ctrl::stall(6)); // b_row in 0..15
    emit_swiz(&mut a, P_T1, P_T3, R_LDS_B);
    a.lop3(P_T6, P_T0, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(P_T6, P_T6, Src::Imm(3), RZ, Ctrl::stall(6)); // (wid & 2) << 3
    a.lop3(P_T1, P_T1, Src::Reg(P_T6), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_LDS_B, P_T3, Src::Reg(P_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, P_T0, Src::Reg(R_LDS_B), 10, None, Ctrl::stall(6)); // + wid * 1024
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Single-pass 16-byte FP8 unpack using dead R_BUF0[0..4] (R8..R11) as scratch -> 2 × STS.128!
    let emit_unpack_and_sts_fp8_b = |a: &mut Sm70Asm| {
        a.iadd3(R_SC_H2, R_SCALE_B, Src::Imm(10), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_SC_H2, R_SC_H2, Src::Imm(23), RZ, Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SC_H2), Ctrl::stall(1).with_wr(3));
        emit_add_u64_imm(a, R_GS, 4, 1);

        emit_unpack_fp8_4xu32_to_8xf16x2_hmma(
            a,
            R_LDG_B,
            R_WF0,
            R_WF1,
            [R_BUF0, R_BUF0 + 1, R_BUF0 + 2, R_BUF0 + 3],
            R_C_3F80,
            R_C_8000,
        );
        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(6).with_wait(1 << 3));
        for r in R_WF0..R_WF0 + 8 {
            a.hmul2(r, r, R_SC_H2, Ctrl::stall(if r == R_WF0 + 7 { 8 } else { 1 }));
        }
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=128 tile into stage 0 ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 128, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 2048, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 256, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 128, 1);
    emit_unpack_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=128 loop: 128B/row coalesced + 32 HMMA.884/warp + 6 CTAs/SM (24 warps/SM)! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(4).with_wr(5));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(1));
    a.lop3(R_T4, R_LDS_A, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_T5, R_LDS_B, Src::Imm(16), RZ, 0x3C, Ctrl::stall(11));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 128, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_SCALE_B, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        if do_nxt {
            if k8 >= 1 {
                let xor_nxt = ((k8 + 1) as u32) * 16;
                a.lop3(R_T4, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << cur_sb));
                a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
            }
            let w_prev = if k8 >= 1 { 1 << 4 } else { 0 };
            a.lds(MemSize::B128, nxt_buf, R_T4, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_prev));
            a.lds(MemSize::B128, nxt_buf + 4, R_T5, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }

        for k4 in 0u8..2u8 {
            let ar = cur_buf + k4 * 2;
            let br = cur_buf + 4 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << cur_sb } else { 0 };
            for step in 0u8..4u8 {
                let d = step * 2;
                let is_last = k4 == 1 && step == 3;
                let reuse = if step < 3 { 0b11 } else { 0 };
                let mut c = Ctrl::stall(if is_last { 5 } else { 2 }).with_reuse(reuse);
                if step == 0 && wait_first != 0 {
                    c = c.with_wait(wait_first);
                }
                if is_last {
                    c = c.with_wr(4);
                }
                a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
            }
        }
    }

    let lbl_done_k = a.label();
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 2048, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 256, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 128, 1);
    emit_unpack_and_sts_fp8_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 4-warp deterministic SMEM reduction (`[0..4096)`) -> Warp 0 writes `16×16` directly! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_BZ: u8 = 19;
    const E_LANE: u8 = 20;
    const E_WID: u8 = 21;
    const E_ROW0: u8 = 22;
    const E_ROW2: u8 = 23;
    const E_COL0: u8 = 24;
    const E_PTR: u8 = 26;  // 26..27
    const E_PTR2: u8 = 28; // 28..29
    const E_YSTR: u8 = 30;
    const E_2Y: u8 = 31;
    const E_C0: u8 = 32;   // 32..33
    const E_C1: u8 = 34;   // 34..35
    const E_C2: u8 = 36;   // 36..37
    const E_C3: u8 = 38;   // 38..39
    const E_ALPHA: u8 = 40;
    const E_BETA: u8 = 41;
    const E_T1: u8 = 42;
    const E_T2: u8 = 43;
    const E_T3: u8 = 44;
    const E_SM: u8 = 45;

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2));
    if splitk {
        a.s2r(E_BZ, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));
    }

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(if splitk { 0b1111 } else { 0b111 }));
    a.shf_r_u32(E_WID, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // wid (0..3)
    a.shf_l(E_SM, E_LANE, Src::Imm(5), RZ, Ctrl::stall(1));     // lane * 32
    a.isetp(3, IntCmp::Eq, false, E_WID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3: wid==0

    // Warps 1..3 write R0..R7 to SMEM[wid * 1024 + lane * 32]
    a.guarded(Pred::not_p(3), |a| {
        a.lea(E_T1, E_WID, Src::Reg(E_SM), 10, None, Ctrl::stall(8));
        a.sts(MemSize::B128, E_T1, 0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, E_T1, 4, 16, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let lbl_exit = a.label();
    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(5));

    for kw in 1i32..4i32 {
        let off = kw * 1024;
        a.lds(MemSize::B128, 8, E_SM, off, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, 12, E_SM, off + 16, Ctrl::stall(5).with_wr(2));
        for r in 0u8..8u8 {
            let w = if r == 0 { 1 << 2 } else { 0 };
            a.fadd(r, r, Src::Reg(8 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
        }
    }

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 4, None, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 4, None, Ctrl::stall(6)); // + bx * 16

    let elem_shift: u32 = if out_mode == 0 { 2 } else { 1 };
    let pair_off: i32 = if out_mode == 0 { 16 } else { 8 };
    if splitk {
        a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(E_YSTR, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        a.imad(E_T3, E_BZ, Src::Cbuf(0, P_M_TOT), Src::Reg(E_ROW0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR, E_T3, Src::Reg(E_YSTR), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    } else {
        a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
        a.mov(E_T1, Src::Imm(0x3E80_0000), Ctrl::stall(6)); // 0.25f32 compensates 4x scale boost!
        a.fmul(E_ALPHA, E_ALPHA, Src::Reg(E_T1), Ctrl::stall(1));
        if out_mode == 0 {
            a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
            a.fsetp(1, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(5), PredOp::And, Ctrl::stall(1));
            a.fsetp(2, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(6), PredOp::And, Ctrl::stall(13));
        }
        if strided {
            a.mov(E_YSTR, Src::Cbuf(0, P_Y_STRIDE), Ctrl::stall(6));
        } else {
            a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
            a.shf_l(E_YSTR, E_T1, Src::Imm(elem_shift), RZ, Ctrl::stall(6));
        }
        a.imad_wide(E_PTR, E_ROW0, Src::Reg(E_YSTR), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    }
    a.shf_l(E_T2, E_COL0, Src::Imm(elem_shift), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_T2, 3);
    a.shf_l(E_2Y, E_YSTR, Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2Y, 3);

    if !splitk {
        if out_mode == 0 {
            a.guarded(Pred::p(1), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, 16, Ctrl::stall(1).with_wr(0));
            });
            a.guarded(Pred::p(2), |a| {
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, 0, Ctrl::stall(1).with_wr(1));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, 16, Ctrl::stall(5).with_wr(1));
            });
        }
        for r in 0u8..8u8 {
            a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if r == 7 { 6 } else { 1 }));
        }
        if out_mode == 0 {
            a.guarded(Pred::p(1), |a| {
                a.ffma(0, E_C0, Src::Reg(E_BETA), Src::Reg(0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(1), Ctrl::stall(1));
                a.ffma(4, E_C2, Src::Reg(E_BETA), Src::Reg(4), Ctrl::stall(1));
                a.ffma(5, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(5), Ctrl::stall(6));
            });
            a.guarded(Pred::p(2), |a| {
                a.ffma(2, E_C1, Src::Reg(E_BETA), Src::Reg(2), Ctrl::stall(1).with_wait(1 << 1));
                a.ffma(3, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(3), Ctrl::stall(1));
                a.ffma(6, E_C3, Src::Reg(E_BETA), Src::Reg(6), Ctrl::stall(1));
                a.ffma(7, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(7), Ctrl::stall(6));
            });
        }
    }

    if out_mode == 0 {
        a.guarded(Pred::p(5), |a| {
            a.stg_e(MemSize::B64, E_PTR, 0, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B64, E_PTR, 4, pair_off, Ctrl::stall(1));
        });
        a.guarded(Pred::p(6), |a| {
            a.stg_e(MemSize::B64, E_PTR2, 2, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B64, E_PTR2, 6, pair_off, Ctrl::stall(5));
        });
    } else if out_mode == 1 {
        a.mov(E_T1, Src::Imm(65504.0f32.to_bits()), Ctrl::stall(1));
        a.mov(E_T2, Src::Imm((-65504.0f32).to_bits()), Ctrl::stall(6));
        for r in 0u8..8u8 {
            a.fmnmx(r, r, Src::Reg(E_T1), false, Ctrl::stall(if r == 7 { 6 } else { 1 }));
        }
        for r in 0u8..8u8 {
            a.fmnmx(r, r, Src::Reg(E_T2), true, Ctrl::stall(if r == 7 { 6 } else { 1 }));
        }
        for r in 0u8..8u8 {
            a.f2f_f16_f32(r, Src::Reg(r), Ctrl::stall(if r == 7 { 5 } else { 1 }).with_wr(0));
        }
        a.prmt(E_C0, 0, Src::Imm(0x5410), 1, Ctrl::stall(1).with_wait(1 << 0));
        a.prmt(E_C2, 4, Src::Imm(0x5410), 5, Ctrl::stall(1));
        a.prmt(E_C1, 2, Src::Imm(0x5410), 3, Ctrl::stall(1));
        a.prmt(E_C3, 6, Src::Imm(0x5410), 7, Ctrl::stall(6));
        a.guarded(Pred::p(5), |a| {
            a.stg_e(MemSize::B32, E_PTR, E_C0, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B32, E_PTR, E_C2, pair_off, Ctrl::stall(1));
        });
        a.guarded(Pred::p(6), |a| {
            a.stg_e(MemSize::B32, E_PTR2, E_C1, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B32, E_PTR2, E_C3, pair_off, Ctrl::stall(5));
        });
    } else {
        for r in 0u8..8u8 {
            a.shf_r_u32(E_T1, RZ, Src::Imm(16), r, Ctrl::stall(6));
            a.lop3(E_T1, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
            a.iadd3(r, r, Src::Imm(0x7FFF), Src::Reg(E_T1), None, Ctrl::stall(1));
        }
        a.nop(Ctrl::stall(6));
        a.prmt(E_C0, 0, Src::Imm(0x7632), 1, Ctrl::stall(1));
        a.prmt(E_C2, 4, Src::Imm(0x7632), 5, Ctrl::stall(1));
        a.prmt(E_C1, 2, Src::Imm(0x7632), 3, Ctrl::stall(1));
        a.prmt(E_C3, 6, Src::Imm(0x7632), 7, Ctrl::stall(6));
        a.guarded(Pred::p(5), |a| {
            a.stg_e(MemSize::B32, E_PTR, E_C0, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B32, E_PTR, E_C2, pair_off, Ctrl::stall(1));
        });
        a.guarded(Pred::p(6), |a| {
            a.stg_e(MemSize::B32, E_PTR2, E_C1, 0, Ctrl::stall(1));
            a.stg_e(MemSize::B32, E_PTR2, E_C3, pair_off, Ctrl::stall(5));
        });
    }

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!(
            "sass_fp8_hmma_16x16x128{}{}{}_sm70",
            if strided { "_st" } else { "" },
            if splitk { "_sk" } else { "" },
            match out_mode { 1 => "_f16", 2 => "_bf16", _ => "" }
        ),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 16_384,
        block_x: 128,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_all_fp8_kernels() {
        for m in [1, 2, 4, 6, 8] {
            let k = emit_fp8_gemv_sm70(m);
            assert!(k.code.len() % 128 == 0 && !k.code.is_empty());
            assert_eq!(k.smem_bytes, if m == 1 { 0 } else { m * 1024 });
        }
        let kg = emit_fp8_hmma_64x64x32_sm70();
        assert!(kg.code.len() % 128 == 0);
        assert_eq!(kg.regs, 128);
        assert_eq!(kg.smem_bytes, 16_384);
        for st in [false, true] {
            for sk in [false, true] {
                let k16 = emit_fp8_hmma_16x32x32_sm70(st, sk);
                assert!(k16.code.len() % 128 == 0);
                assert_eq!(k16.regs, 64);
                assert_eq!(k16.smem_bytes, 12_288);
                assert_eq!(k16.block_x, 128);
                let k128 = emit_fp8_hmma_16x32x128_sm70(st, sk);
                assert!(k128.code.len() % 128 == 0);
                assert_eq!(k128.regs, 88);
                assert_eq!(k128.smem_bytes, 24_576);
                assert_eq!(k128.block_x, 128);
            }
        }
        for (st, sk, om) in [
            (false, false, 0),
            (false, true, 0),
            (true, false, 0),
            (true, true, 0),
            (false, false, 1),
            (true, false, 1),
            (false, false, 2),
        ] {
            let k128 = emit_fp8_hmma_16x16x128_sm70(st, sk, om);
            assert!(k128.code.len() % 128 == 0 && !k128.code.is_empty());
            assert_eq!(k128.smem_bytes, 16_384);
            assert_eq!(k128.barriers, 1);
            assert_eq!(k128.regs, 64);
            assert_eq!(k128.block_x, 128);
            assert!(k128.code.len() <= 12_288, "{} code={} B > 12 KiB!", k128.name, k128.code.len());
        }
    }
}
