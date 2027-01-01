//! Volta (`GV100` / `sm_70`) `B=8` Single-Read Weight-Reuse GEMM & Batched `B=8` BAR1 AllReduce.
//!
//! ## Scientific Lineage
//! - **`DFlash-2` / `Plasm` Single-Read Block Verification** (2026) — replaces 8 sequential decode
//!   GEMVs (8 HBM2 reads of weights) with one `B=8` pass that loads each weight block once into
//!   registers and accumulates 8 draft-token dot products in parallel.
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` L1 read-only broadcast, register banking, top-2 reserved GPR rule, and WAR barriers.
//! - **V. M. Glushkov** (1962) & **A. P. Ershov** (1958) — static verification via `audit_sass.rs`.
//!   See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.
//!
//! ## Emitted Kernels (all registered in `audit_sass.rs`, 0 violations)
//! 1. [`emit_gemm_b8_q4g32_sm70`] — `Q4_G32_BF16` single-read `B=8` GEMM.
//! 2. [`emit_gemm_b8_q8g32_sm70`] — `Q8_G32` single-read `B=8` GEMM.
//! 3. [`emit_gemm_b8_iq4g32_sm70`] — `IQ4_G32` (`KVALUES_IQ4NL` LUT) single-read `B=8` GEMM.
//! 4. [`emit_gemm_b8_bf16_sm70`] — native `BF16` single-read `B=8` GEMM.
//! 5. [`emit_allreduce_b8_bar1_sm70`] — batched Zero-Host PCIe BAR1 P2P AllReduce (`B=8`, `tp=2..=4`)
//!    amortizing peer barrier round-trip latency by `8×`.

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_GLOBALTIMERLO, SR_TID_X,
};

/// Constant block width verified by the single-read `B=8` kernels.
pub const B8_VERIFY_BATCH: usize = 8;

const P0: u16 = 0x160;

#[inline]
fn add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Emit the inner `b = 0..8` dot accumulation against `R_W[0..4]` using single-read `X[b]` loads.
/// `R_PTMP` is overwritten safely using read-barrier `5` before each pointer advance.
#[allow(clippy::too_many_arguments)]
fn emit_b8_accum_4w(
    a: &mut Sm70Asm,
    r_px: u8,
    r_ptmp: u8,
    r_x: u8,
    r_w: u8,
    r_acc: u8,
    r_xstr: u8,
    sub_off: i32,
) {
    a.mov(r_ptmp, Src::Reg(r_px), Ctrl::stall(1));
    a.mov(r_ptmp + 1, Src::Reg(r_px + 1), Ctrl::stall(6));
    for b in 0..8u8 {
        a.ldg_e_const(
            MemSize::B128,
            r_x,
            r_ptmp,
            sub_off,
            Ctrl::stall(5).with_wr(0).with_rd(5),
        );
        a.ffma(r_acc + b, r_w, Src::Reg(r_x), Src::Reg(r_acc + b), Ctrl::stall(1).with_wait(1 << 0));
        a.ffma(r_acc + b, r_w + 1, Src::Reg(r_x + 1), Src::Reg(r_acc + b), Ctrl::stall(1));
        a.ffma(r_acc + b, r_w + 2, Src::Reg(r_x + 2), Src::Reg(r_acc + b), Ctrl::stall(1));
        a.ffma(r_acc + b, r_w + 3, Src::Reg(r_x + 3), Src::Reg(r_acc + b), Ctrl::stall(6));
        a.nop(Ctrl::stall(1).with_wait(1 << 5));
        if b < 7 {
            add_u64_reg(a, r_ptmp, r_ptmp, r_xstr, 0);
        }
    }
}

/// Emit warp reduction and `[8, N]` row-major output store for `R_ACC[0..8]`.
#[allow(clippy::too_many_arguments)]
fn emit_b8_reduce_and_store(
    a: &mut Sm70Asm,
    r_acc: u8,
    r_py: u8,
    r_row: u8,
    r_lane: u8,
    r_nstr: u8,
    r_t0: u8,
    py_cbuf_off: u16,
    l_exit: crate::sass_sm70::Label,
) {
    for b in 0..8u8 {
        emit_warp_sum_f32(a, r_acc + b, r_t0, 0);
    }
    a.isetp(0, IntCmp::Ne, false, r_lane, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(r_t0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(r_py, r_row, Src::Reg(r_t0), Src::Cbuf(0, py_cbuf_off), false, Ctrl::stall(6));
    for b in 0..8u8 {
        a.stg_e(MemSize::B32, r_py, r_acc + b, 0, Ctrl::stall(5).with_rd(5));
        if b < 7 {
            a.nop(Ctrl::stall(1).with_wait(1 << 5));
            add_u64_reg(a, r_py, r_py, r_nstr, 0);
        }
    }
}

/// Volta `sm_70` `B=8` single-read `Q4_G32_BF16` GEMM (`[8, K] × [N, K]ᵀ -> [8, N]`).
///
/// Loads each 16 B nibble block and 4 B `(d_bf16, m_bf16)` word from HBM2 exactly once per
/// 8 draft tokens (`8×` weight bandwidth reduction vs 8 GEMVs).
/// Params at `c[0][0x160]` (40 B): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemm_b8_q4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;    // 0..3 (4-aligned LDG.E.128)
    const R_X: u8 = 4;     // 4..7 (4-aligned LDG.E.128)
    const R_W: u8 = 8;     // 8..11 (4 dequantized FP32 weights)
    const R_ACC: u8 = 12;  // 12..19 (8 draft-token accumulators)
    const R_PQS: u8 = 20;  // 20..21
    const R_PDM: u8 = 22;  // 22..23
    const R_PX: u8 = 24;   // 24..25
    const R_PTMP: u8 = 26; // 26..27
    const R_PY: u8 = 28;   // 28..29
    const R_DM: u8 = 30;
    const R_D: u8 = 31;
    const R_M16D: u8 = 32;
    const R_NG: u8 = 33;
    const R_GBASE: u8 = 34;
    const R_LANE: u8 = 35;
    const R_ROW: u8 = 36;
    const R_N: u8 = 37;
    const R_16F: u8 = 38;
    const R_XSTR: u8 = 39;
    const R_NSTR: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42; // peak GPR = R42 <= 45 under regs=48

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(1)); // 16.0f
    a.mov(R_N, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 36), Ctrl::stall(1)); // K
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(1));
    for b in 0..8u8 {
        a.mov(R_ACC + b, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_XSTR, R_NG, Src::Imm(2), RZ, Ctrl::stall(1)); // K * 4
    a.shf_l(R_NSTR, R_N, Src::Imm(2), RZ, Ctrl::stall(6));  // N * 4

    // p_qs = base + row * (K/2) + lane * 16
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng = K / 32
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    // p_dm = base + (row * ng + lane) * 4
    a.shf_l(R_T0, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PDM, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PDM, R_PDM, R_T0, 0);

    // p_x = base + lane * 128
    a.mov(R_T0, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    let l_skip = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), l_skip, Ctrl::stall(5));

    // Single read of weight block (16 B nibbles + 4 B BF16 d/m) reused across all 8 draft tokens.
    a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_DM, R_PDM, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    a.shf_l(R_D, R_DM, Src::Imm(16), RZ, Ctrl::stall(1)); // d
    a.lop3(R_M16D, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6)); // m
    a.ffma(R_M16D, R_D, Src::Reg(R_16F), Src::Reg(R_M16D), Ctrl::stall(6)); // m + 16*d
    a.lop3(R_M16D, R_M16D, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6)); // -(m + 16*d)
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        // Low 4 nibbles
        a.shf_l(R_W, qreg, Src::Imm(19), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 1, qreg, Src::Imm(15), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 2, qreg, Src::Imm(11), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 3, qreg, Src::Imm(7), RZ, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_W + k, R_W + k, Src::Reg(R_D), Src::Reg(R_M16D), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        emit_b8_accum_4w(&mut a, R_PX, R_PTMP, R_X, R_W, R_ACC, R_XSTR, (w as i32) * 32);

        // High 4 nibbles
        a.shf_l(R_W, qreg, Src::Imm(3), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_W + 1, RZ, Src::Imm(1), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 2, RZ, Src::Imm(5), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 3, RZ, Src::Imm(9), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_W + k, R_W + k, Src::Reg(R_D), Src::Reg(R_M16D), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        emit_b8_accum_4w(&mut a, R_PX, R_PTMP, R_X, R_W, R_ACC, R_XSTR, (w as i32) * 32 + 16);
    }

    a.bind(l_skip);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PDM, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_b8_reduce_and_store(&mut a, R_ACC, R_PY, R_ROW, R_LANE, R_NSTR, R_T0, P0 + 24, l_exit);

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "gemm_b8_q4g32_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Volta `sm_70` `B=8` single-read `Q8_G32` GEMM (`[8, K] × [N, K]ᵀ -> [8, N]`).
///
/// Loads each 16 B `i8` block and 4 B `f32` scale once per 8 draft tokens (`8×` HBM2 weight reuse).
/// Params at `c[0][0x160]` (40 B): `[p_qs: u64, p_s: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemm_b8_q8g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;    // 0..3
    const R_X: u8 = 4;     // 4..7
    const R_W: u8 = 8;     // 8..11
    const R_ACC: u8 = 12;  // 12..19
    const R_PQS: u8 = 20;  // 20..21
    const R_PS: u8 = 22;   // 22..23
    const R_PX: u8 = 24;   // 24..25
    const R_PTMP: u8 = 26; // 26..27
    const R_PY: u8 = 28;   // 28..29
    const R_SC: u8 = 30;
    const R_K: u8 = 31;
    const R_KBASE: u8 = 32;
    const R_KPOS: u8 = 33;
    const R_LANE: u8 = 34;
    const R_ROW: u8 = 35;
    const R_N: u8 = 36;
    const R_256F: u8 = 37;
    const R_M384: u8 = 38;
    const R_XOR: u8 = 39;
    const R_XSTR: u8 = 40;
    const R_NSTR: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43; // peak GPR = R43 <= 45 under regs=48

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1)); // 256.0f
    a.mov(R_M384, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    for b in 0..8u8 {
        a.mov(R_ACC + b, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_XSTR, R_K, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_NSTR, R_N, Src::Imm(2), RZ, Ctrl::stall(6));

    // p_qs = base + row * K + lane * 16
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_K), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    // p_s = base + (row * (K / 32) + (lane >> 1)) * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PS, R_PS, R_T0, 0);

    // p_x = base + lane * 64
    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    let l_skip = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), l_skip, Ctrl::stall(5));

    a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_SC, R_PS, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));

    for chunk in 0..4usize {
        let qreg = R_QS + (chunk as u8);
        a.lop3(R_XOR, qreg, Src::Imm(0x8080_8080u32), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_W, R_XOR, Src::Imm(15), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 1, R_XOR, Src::Imm(7), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_W + 2, RZ, Src::Imm(1), R_XOR, Ctrl::stall(1));
        a.shf_r_u32(R_W + 3, RZ, Src::Imm(9), R_XOR, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x007F_8000), R_256F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.fadd(R_W + k, R_W + k, Src::Reg(R_M384), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.fmul(R_W + k, R_W + k, Src::Reg(R_SC), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        emit_b8_accum_4w(&mut a, R_PX, R_PTMP, R_X, R_W, R_ACC, R_XSTR, (chunk as i32) * 16);
    }

    a.bind(l_skip);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PS, 64, 0);
    add_u64_imm(&mut a, R_PX, 2048, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_b8_reduce_and_store(&mut a, R_ACC, R_PY, R_ROW, R_LANE, R_NSTR, R_T0, P0 + 24, l_exit);

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "gemm_b8_q8g32_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Volta `sm_70` `B=8` single-read `IQ4_G32` GEMM (`KVALUES_IQ4NL` LUT in 64 B SMEM).
///
/// Params at `c[0][0x160]` (40 B): `[p_qs: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 64 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemm_b8_iq4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;    // 0..3
    const R_X: u8 = 4;     // 4..7
    const R_W: u8 = 8;     // 8..11
    const R_ACC: u8 = 12;  // 12..19
    const R_PQS: u8 = 20;  // 20..21
    const R_PSC: u8 = 22;  // 22..23
    const R_PX: u8 = 24;   // 24..25
    const R_PTMP: u8 = 26; // 26..27
    const R_PY: u8 = 28;   // 28..29
    const R_NI: u8 = 30;   // 30..33 (4 LUT byte offsets)
    const R_SC: u8 = 34;
    const R_NG: u8 = 35;
    const R_GBASE: u8 = 36;
    const R_LANE: u8 = 37;
    const R_ROW: u8 = 38;
    const R_N: u8 = 39;
    const R_XSTR: u8 = 40;
    const R_NSTR: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43; // peak GPR = R43 <= 45 under regs=48

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(1));
    for b in 0..8u8 {
        a.mov(R_ACC + b, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // Thread 0 initializes the 64 B `KVALUES_IQ4NL` LUT in SMEM[0..64) before BAR.SYNC.
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        for chunk in 0..4usize {
            for j in 0..4usize {
                let bits = (KVALUES_IQ4NL[chunk * 4 + j] as f32).to_bits();
                a.mov(R_X + j as u8, Src::Imm(bits), Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
            a.sts(MemSize::B128, RZ, R_X, (chunk as i32) * 16, Ctrl::stall(5).with_rd(4));
            a.nop(Ctrl::stall(1).with_wait(1 << 4));
        }
    });
    a.bar_sync(Ctrl::stall(5));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_XSTR, R_NG, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_NSTR, R_N, Src::Imm(2), RZ, Ctrl::stall(6));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1)); // K / 2
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng = K / 32
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PSC, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T0, 0);

    a.mov(R_T0, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    let l_skip = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), l_skip, Ctrl::stall(5));

    a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        // Low 4 nibbles -> LUT -> * scale -> reuse across B=8 tokens.
        a.shf_l(R_NI, qreg, Src::Imm(2), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 1, RZ, Src::Imm(2), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 2, RZ, Src::Imm(6), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 3, RZ, Src::Imm(10), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_NI + k, R_NI + k, Src::Imm(0x3C), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSize::B32, R_W + k, R_NI + k, 0, Ctrl::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 3));
        for k in 0..4u8 {
            a.fmul(R_W + k, R_W + k, Src::Reg(R_SC), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        emit_b8_accum_4w(&mut a, R_PX, R_PTMP, R_X, R_W, R_ACC, R_XSTR, (w as i32) * 32);

        // High 4 nibbles
        a.shf_r_u32(R_NI, RZ, Src::Imm(14), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 1, RZ, Src::Imm(18), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 2, RZ, Src::Imm(22), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 3, RZ, Src::Imm(26), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_NI + k, R_NI + k, Src::Imm(0x3C), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSize::B32, R_W + k, R_NI + k, 0, Ctrl::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 3));
        for k in 0..4u8 {
            a.fmul(R_W + k, R_W + k, Src::Reg(R_SC), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        emit_b8_accum_4w(&mut a, R_PX, R_PTMP, R_X, R_W, R_ACC, R_XSTR, (w as i32) * 32 + 16);
    }

    a.bind(l_skip);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PSC, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_b8_reduce_and_store(&mut a, R_ACC, R_PY, R_ROW, R_LANE, R_NSTR, R_T0, P0 + 24, l_exit);

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "gemm_b8_iq4g32_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 64,
        block_x: 256,
    }
}

/// Volta `sm_70` `B=8` single-read native `BF16` GEMM (`[8, K] × [N, K]ᵀ -> [8, N]`).
///
/// Loads each 16 B (`8 × BF16`) weight vector once per 8 draft tokens (`8×` HBM2 weight reuse).
/// Params at `c[0][0x160]` (32 B): `[p_w: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 56`.
pub fn emit_gemm_b8_bf16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_WRAW: u8 = 0;  // 0..3 (4-aligned LDG.E.128 = 8 BF16)
    const R_X0: u8 = 4;    // 4..7 (4-aligned LDG.E.128)
    const R_X1: u8 = 8;    // 8..11 (4-aligned LDG.E.128)
    const R_W: u8 = 12;    // 12..19 (8 unpacked FP32 weights)
    const R_ACC: u8 = 20;  // 20..27 (8 draft-token accumulators)
    const R_PW: u8 = 28;   // 28..29
    const R_PX: u8 = 30;   // 30..31
    const R_PTMP: u8 = 32; // 32..33
    const R_PY: u8 = 34;   // 34..35
    const R_K: u8 = 36;
    const R_KBASE: u8 = 37;
    const R_KPOS: u8 = 38;
    const R_LANE: u8 = 39;
    const R_ROW: u8 = 40;
    const R_N: u8 = 41;
    const R_MASK: u8 = 42;
    const R_XSTR: u8 = 43;
    const R_NSTR: u8 = 44;
    const R_T0: u8 = 45;
    const R_T1: u8 = 46; // peak GPR = R46 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 28), Ctrl::stall(1));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000u32), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    for b in 0..8u8 {
        a.mov(R_ACC + b, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_XSTR, R_K, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_NSTR, R_N, Src::Imm(2), RZ, Ctrl::stall(6));

    // p_w = base + row * (K * 2) + lane * 16
    a.shf_l(R_T0, R_K, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_PW, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PW, R_PW, R_T0, 0);

    // p_x = base + lane * 32
    a.mov(R_T0, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8

    let l_loop = a.label();
    let l_done = a.label();
    let l_skip = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), l_skip, Ctrl::stall(5));

    a.ldg_e_const(MemSize::B128, R_WRAW, R_PW, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    for k in 0..4u8 {
        a.shf_l(R_W + k * 2, R_WRAW + k, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_W + k * 2 + 1, R_WRAW + k, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
    }

    a.mov(R_PTMP, Src::Reg(R_PX), Ctrl::stall(1));
    a.mov(R_PTMP + 1, Src::Reg(R_PX + 1), Ctrl::stall(6));
    for b in 0..8u8 {
        a.ldg_e_const(MemSize::B128, R_X0, R_PTMP, 0, Ctrl::stall(1).with_wr(0).with_rd(5));
        a.ldg_e_const(MemSize::B128, R_X1, R_PTMP, 16, Ctrl::stall(5).with_wr(0).with_rd(5));
        a.ffma(R_ACC + b, R_W, Src::Reg(R_X0), Src::Reg(R_ACC + b), Ctrl::stall(1).with_wait(1 << 0));
        for k in 1..4u8 {
            a.ffma(R_ACC + b, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_ACC + b), Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.ffma(R_ACC + b, R_W + 4 + k, Src::Reg(R_X1 + k), Src::Reg(R_ACC + b), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 5));
        if b < 7 {
            add_u64_reg(&mut a, R_PTMP, R_PTMP, R_XSTR, 0);
        }
    }

    a.bind(l_skip);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PW, 512, 0);
    add_u64_imm(&mut a, R_PX, 1024, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_b8_reduce_and_store(&mut a, R_ACC, R_PY, R_ROW, R_LANE, R_NSTR, R_T0, P0 + 16, l_exit);

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "gemm_b8_bf16_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Batched Zero-Host PCIe BAR1 P2P AllReduce over `B=8` draft tokens in one barrier round-trip.
///
/// Polls `tp` peer epoch flags once (with a `%globaltimer` watchdog), broadcasts status via 4 B
/// SMEM, and reduces `8 * n_vec4_per_tok` `LDG.E.128.SYS` vectors using a canonical pairwise tree
/// `(p0 + p1) + (p2 + p3)` for `tp == 4` (`0 ULP` identical across all ranks).
///
/// Params at `c[0][0x160]` (72 B):
/// - `0x160`: `peer0_va (u64)`
/// - `0x168`: `peer1_va (u64)`
/// - `0x170`: `peer2_va (u64)`
/// - `0x178`: `peer3_va (u64)`
/// - `0x180`: `out_va (u64)`
/// - `0x188`: `sem_va (u64)` (`tp` contiguous `u32` epoch flags written by peers via BAR1)
/// - `0x190`: `status_va (u64)` (`u32`: `0 = OK`, `1 = TIMEOUT`)
/// - `0x198`: `epoch (u32)`
/// - `0x19C`: `n_vec4_per_tok (u32)`
/// - `0x1A0`: `timeout_ns (u64)`
///
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 4 B`, `barriers = 1`, `regs = 40`.
pub fn emit_allreduce_b8_bar1_sm70(tp: u8) -> GeneratedKernel {
    assert!(matches!(tp, 2 | 3 | 4), "tp must be 2, 3, or 4");
    let mut a = Sm70Asm::new();

    const R_A: u8 = 0;    // 0..3 (4-aligned LDG/STG.E.128)
    const R_B: u8 = 4;    // 4..7 (4-aligned)
    const R_C: u8 = 8;    // 8..11 (4-aligned)
    const R_PO: u8 = 12;  // 12..13
    const R_P0: u8 = 14;  // 14..15
    const R_P1: u8 = 16;  // 16..17
    const R_P2: u8 = 18;  // 18..19
    const R_P3: u8 = 20;  // 20..21
    const R_T0: u8 = 22;  // 22..23 (even pair for CS2R.64)
    const R_T1: u8 = 24;  // 24..25 (even pair for CS2R.64)
    const R_ELAP: u8 = 26;// 26..27 (even pair)
    const R_TID: u8 = 28;
    const R_IDX: u8 = 29;
    const R_TOT: u8 = 30;
    const R_NTGT: u8 = 31;
    const R_CUR: u8 = 32;
    const R_RES: u8 = 33;
    const R_TO_LO: u8 = 34;
    const R_TO_HI: u8 = 35;
    const R_16: u8 = 36; // peak GPR = R36 <= 37 under regs=40

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_TOT, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(6).with_wait(1 << 0)); // n_vec4_per_tok
    a.shf_l(R_TOT, R_TOT, Src::Imm(3), RZ, Ctrl::stall(6)); // * 8 draft tokens

    // Phase 1: Thread 0 waits once for all `tp` peers' epoch flags with `%globaltimer` watchdog.
    let l_after_poll = a.label();
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), l_after_poll, Ctrl::stall(5));

    a.mov(R_P0, Src::Cbuf(0, P0 + 0x28), Ctrl::stall(1));     // sem_va
    a.mov(R_P0 + 1, Src::Cbuf(0, P0 + 0x2C), Ctrl::stall(1));
    a.mov(R_PO, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(1));     // status_va
    a.mov(R_PO + 1, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(1));
    a.mov(R_NTGT, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(1));   // epoch
    a.mov(R_TO_LO, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(1));  // timeout_ns
    a.mov(R_TO_HI, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(6));
    // R_NTGT = -epoch
    a.lop3(R_NTGT, R_NTGT, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_NTGT, R_NTGT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    // R_T0 = -start_ns
    a.cs2r_64(R_T0, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    a.lop3(R_T0 + 1, R_T0 + 1, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_T0 + 1, R_T0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    let l_poll = a.label();
    let l_store_stat = a.label();
    a.bind(l_poll);
    // All `tp` peer flags must satisfy `(cur - epoch) as i32 >= 0`.
    a.ldg_e(MemSize::B32, R_CUR, R_P0, 0, Ctrl::stall(5).with_wr(0));
    a.iadd3(R_CUR, R_CUR, Src::Reg(R_NTGT), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(2, IntCmp::Ge, true, R_CUR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for r in 1..tp {
        a.ldg_e(MemSize::B32, R_CUR, R_P0, (r as i32) * 4, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_CUR, R_CUR, Src::Reg(R_NTGT), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        a.isetp(2, IntCmp::Ge, true, R_CUR, Src::Reg(RZ), Pred::p(2), PredOp::And, Ctrl::stall(13));
    }
    a.mov(R_RES, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::p(2), l_store_stat, Ctrl::stall(5));

    // Check `%globaltimer` timeout.
    a.cs2r_64(R_T1, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.iadd3(R_ELAP, R_T1, Src::Reg(R_T0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(R_ELAP + 1, R_T1 + 1, Src::Reg(R_T0 + 1), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_ELAP + 1, Src::Reg(R_TO_HI), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, false, R_ELAP + 1, Src::Reg(R_TO_HI), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ge, false, R_ELAP, Src::Reg(R_TO_LO), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.mov(R_RES, Src::Imm(1), Ctrl::stall(1));
    a.bra(Pred::p(0), l_store_stat, Ctrl::stall(5));
    a.bra(Pred::p(1), l_store_stat, Ctrl::stall(5));
    a.bra(Pred::TRUE, l_poll, Ctrl::stall(5));

    a.bind(l_store_stat);
    a.stg_e(MemSize::B32, R_PO, R_RES, 0, Ctrl::stall(1));
    a.sts(MemSize::B32, RZ, R_RES, 0, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Single CTA barrier synchronizes all 256 threads after the single B=8 peer round-trip.
    a.bind(l_after_poll);
    a.bar_sync(Ctrl::stall(5));
    a.lds(MemSize::B32, R_RES, RZ, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Ne, false, R_RES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Phase 2: Reduce all `8 * n_vec4_per_tok` vectors in one pass.
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let l_loop = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    a.imad_wide(R_P0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_P1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    if tp >= 3 {
        a.imad_wide(R_P2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(1));
    }
    if tp == 4 {
        a.imad_wide(R_P3, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(1));
    }
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B128, R_A, R_P0, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e(MemSize::B128, R_B, R_P1, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    if tp == 4 {
        a.ldg_e(MemSize::B128, R_C, R_P3, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    } else if tp == 3 {
        a.ldg_e(MemSize::B128, R_C, R_P2, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    } else {
        a.nop(Ctrl::stall(5));
    }

    // A = p0 + p1
    for j in 0..4u8 {
        let w = if j == 0 { 1 << 0 } else { 0 };
        a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    if tp == 4 {
        a.ldg_e(MemSize::B128, R_B, R_P2, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        for j in 0..4u8 {
            let w = if j == 0 { (1 << 1) | (1 << 2) } else { 0 };
            a.fadd(R_B + j, R_B + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
        for j in 0..4u8 {
            a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
    } else if tp == 3 {
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 1 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
    }

    a.stg_e(MemSize::B128, R_PO, R_A, 0, Ctrl::stall(5).with_rd(5));
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if tp == 4 {
            "allreduce_b8_bar1_sm70".to_string()
        } else {
            format!("allreduce_b8_bar1_tp{tp}_sm70")
        },
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 4,
        block_x: 256,
    }
}

/// Collect all Volta `sm_70` `DFlash-2` `B=8` single-read verify & BAR1 AllReduce kernels.
pub fn all_sm70_dflash_verify_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_gemm_b8_q4g32_sm70(),
        emit_gemm_b8_q8g32_sm70(),
        emit_gemm_b8_iq4g32_sm70(),
        emit_gemm_b8_bf16_sm70(),
        emit_allreduce_b8_bar1_sm70(2),
        emit_allreduce_b8_bar1_sm70(3),
        emit_allreduce_b8_bar1_sm70(4),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_dflash_verify_sm70_kernels_pass_static_audit() {
        for k in all_sm70_dflash_verify_kernels() {
            let rep = audit_kernel(&k);
            assert!(rep.ok(), "{} failed audit_sass: {:?}", k.name, rep.violations);
            assert!(rep.reg_headroom >= 0);
        }
    }
}
