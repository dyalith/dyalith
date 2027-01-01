//! Native Volta (`sm_70`) SASS Hyper-Connections Sheleikhovskii–Bregman / Sinkhorn projection kernels.
//!
//! ## Scientific Lineage
//! - **G. V. Sheleikhovskii** (Leningrad, 1930s) & **L. M. Bregman** (*Proof of the convergence of
//!   Sheleikhovskii's method*, *Zh. Vychisl. Mat. Mat. Fiz.* 7(1):147–156 [Eng. 191–204], 1967;
//!   *Relaxation method of finding the common point of convex sets*, *ibid.* 7(3):620–631, 1967) —
//!   iterative matrix scaling and KL/Bregman convex projections (predating Sinkhorn–Knopp by ~30 years;
//!   alongside J. Kruithof 1937 & Deming–Stephan 1940).
//! - **R. Sinkhorn & P. Knopp** (*Pacific J. Math.* 21(2):343–348, 1967) & **mHC** (`arXiv:2512.24880`).
//!   See `FOUNDATIONS.md`.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z,
    SR_TID_X,
};
use super::emit_add_u64_imm;

/// Stage 1 of 96-CTA Parallel `hc_mixes`: computes `[M, 24, 16]` partial dot products + `[M, 1, 16]` `sumsq` partials
/// across ALL 80 SMs (`grid = (16, 6, M)` = 96 CTAs at M=1, 576 CTAs at M=6, vs 1 CTA before = ~18x faster!).
/// Param buffer (`c[0][0x160..0x17C]`, 28 bytes): `X_ptr (u64), W_ptr (u64), part_out (u64, [M, 25, 16] F32), D_hc (u32)`.
/// Launch: `block = 128` (`4` warps = 4 rows/CTA), `grid = (16, 6, M)`, `smem = 0`, `regs = 40`.
pub fn emit_hc_mixes_proj_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PP_X: u16 = 0x160;
    const PP_W: u16 = 0x168;
    const PP_OUT: u16 = 0x170;
    const PP_DHC: u16 = 0x178;

    const R_X0: u8 = 0; // R0..R3 (LDG.E.128)
    const R_W0: u8 = 4; // R4..R7 (LDG.E.128)
    const R_A0: u8 = 8; // R8..R11 (4 independent dot accumulators for full ILP!)
    const R_S0: u8 = 12; // R12..R15 (4 independent sumsq accumulators!)
    const R_PX: u8 = 16; // 16..17
    const R_PW: u8 = 18; // 18..19
    const R_PO: u8 = 20; // 20..21
    const R_TID: u8 = 22;
    const R_SPLIT: u8 = 23; // cta_x (0..15)
    const R_RG: u8 = 24; // cta_y (0..5)
    const R_M: u8 = 25; // cta_z (0..M-1)
    const R_LANE: u8 = 26;
    const R_WID: u8 = 27;
    const R_ROW: u8 = 28; // rg * 4 + wid (0..23)
    const R_DHC: u8 = 29;
    const R_ITERS: u8 = 30;
    const R_T0: u8 = 31;
    const R_T1: u8 = 32;
    const R_T2: u8 = 33;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SPLIT, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_RG, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_M, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));

    for r in (R_A0..R_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_DHC, Src::Cbuf(0, PP_DHC), Ctrl::stall(6));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b1111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.lea(R_ROW, R_RG, Src::Reg(R_WID), 2, None, Ctrl::stall(1)); // row = rg*4 + wid

    // chunk = D_hc >> 4; iters = chunk >> 7; k_off = split * chunk + lane * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(4), R_DHC, Ctrl::stall(6)); // chunk (1280)
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(7), R_T0, Ctrl::stall(1)); // iters (10)
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.imad(R_T0, R_SPLIT, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6)); // k_off

    // PX = X + (m * D_hc + k_off) * 4; PW = W + (row * D_hc + k_off) * 4
    a.imad(R_T1, R_M, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.imad(R_T2, R_ROW, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T1, Src::Reg(R_T0), Src::Cbuf(0, PP_X), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_T2, Src::Reg(R_T0), Src::Cbuf(0, PP_W), false, Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.ldg_e(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_W0, R_PW, 0, Ctrl::stall(5).with_wr(1));

    // Wait X (SB0) -> 4-way ILP sumsq
    a.ffma(R_S0, R_X0, Src::Reg(R_X0), Src::Reg(R_S0), Ctrl::stall(1).with_wait(1 << 0));
    a.ffma(R_S0 + 1, R_X0 + 1, Src::Reg(R_X0 + 1), Src::Reg(R_S0 + 1), Ctrl::stall(1));
    a.ffma(R_S0 + 2, R_X0 + 2, Src::Reg(R_X0 + 2), Src::Reg(R_S0 + 2), Ctrl::stall(1));
    a.ffma(R_S0 + 3, R_X0 + 3, Src::Reg(R_X0 + 3), Src::Reg(R_S0 + 3), Ctrl::stall(1));

    // Wait W (SB1) -> 4-way ILP dot product
    a.ffma(R_A0, R_X0, Src::Reg(R_W0), Src::Reg(R_A0), Ctrl::stall(1).with_wait(1 << 1));
    a.ffma(R_A0 + 1, R_X0 + 1, Src::Reg(R_W0 + 1), Src::Reg(R_A0 + 1), Ctrl::stall(1));
    a.ffma(R_A0 + 2, R_X0 + 2, Src::Reg(R_W0 + 2), Src::Reg(R_A0 + 2), Ctrl::stall(1));
    a.ffma(R_A0 + 3, R_X0 + 3, Src::Reg(R_W0 + 3), Src::Reg(R_A0 + 3), Ctrl::stall(1));

    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Combine 4-way accumulators + warp reduce
    a.fadd(R_A0, R_A0, Src::Reg(R_A0 + 1), Ctrl::stall(1));
    a.fadd(R_A0 + 2, R_A0 + 2, Src::Reg(R_A0 + 3), Ctrl::stall(1));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 1), Ctrl::stall(1));
    a.fadd(R_S0 + 2, R_S0 + 2, Src::Reg(R_S0 + 3), Ctrl::stall(6));
    a.fadd(R_A0, R_A0, Src::Reg(R_A0 + 2), Ctrl::stall(1));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 2), Ctrl::stall(6));

    for reg in [R_A0, R_S0] {
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, reg, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(reg, reg, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Lane 0 stores part_out[(m * 25 + row) * 16 + split]; row == 0 also stores sumsq at row 24!
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Eq, false, R_ROW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    a.imad(R_T0, R_M, Src::Imm(25), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.lea(R_T0, R_T0, Src::Reg(R_SPLIT), 4, None, Ctrl::stall(6)); // ((m*25)+row)*16 + split
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_A0, 0, Ctrl::stall(1).with_rd(2));

    a.guarded(Pred::p(2), |a| {
        // row 24 offset from row 0 = 24 * 16 * 4 = 1536 bytes!
        a.stg_e(MemSize::B32, R_PO, R_S0, 1536, Ctrl::stall(5));
    });

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_proj_sm70".to_string(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Batched 96-CTA `hc_mixes` Stage 1 (`m_rows = 6`): reads the `1.97 MB` `hc_fn` weight matrix ONCE for up to
/// `6` tokens (`6x` less HBM2 traffic than `grid.z = M` at `M = 6`, works for any `M >= 1` via `grid.z = (M+5)/6`!).
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes):
///   `X_ptr (u64), W_ptr (u64), part_out (u64, [M, 25, 16] F32), D_hc (u32), M_act (u32)`.
/// Launch: `block = 128` (`4` warps = 4 rows/CTA), `grid = (16, 6, (M + 5) / 6)`, `smem = 0`, `regs = 64`.
pub fn emit_hc_mixes_proj_m6_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PP_X: u16 = 0x160;
    const PP_W: u16 = 0x168;
    const PP_OUT: u16 = 0x170;
    const PP_DHC: u16 = 0x178;
    const PP_M: u16 = 0x17C;

    const R_W0: u8 = 0; // R0..R3 (LDG.E.128 W, SB0)
    const R_XA: u8 = 4; // R4..R7 (LDG.E.128 even X, SB1)
    const R_XB: u8 = 8; // R8..R11 (LDG.E.128 odd X, SB2)
    const R_A: u8 = 12; // R12..R17 (6 dot accumulators)
    const R_S: u8 = 18; // R18..R23 (6 sumsq accumulators)
    const R_PX: u8 = 24; // R24..R35 (6 x 64-bit X pointers, 2 regs each)
    const R_PW: u8 = 36; // R36..R37
    const R_PO: u8 = 38; // R38..R39
    const R_TID: u8 = 40;
    const R_SPLIT: u8 = 41;
    const R_RG: u8 = 42;
    const R_MBASE: u8 = 43;
    const R_LANE: u8 = 44;
    const R_WID: u8 = 45;
    const R_ROW: u8 = 46;
    const R_DHC: u8 = 47;
    const R_ITERS: u8 = 48;
    const R_MACT: u8 = 49;
    const R_MMAX: u8 = 50;
    const R_T0: u8 = 51;
    const R_T1: u8 = 52;
    const R_T2: u8 = 53;
    const R_KOFF: u8 = 54;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SPLIT, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_RG, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_MBASE, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));

    for r in (R_A..R_A + 12).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_DHC, Src::Cbuf(0, PP_DHC), Ctrl::stall(1));
    a.mov(R_MACT, Src::Cbuf(0, PP_M), Ctrl::stall(6));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b1111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.imad(R_MBASE, R_MBASE, Src::Imm(6), Src::Reg(RZ), false, Ctrl::stall(1)); // cta_z * 6
    a.iadd3(R_MMAX, R_MACT, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6)); // M_act - 1
    a.lea(R_ROW, R_RG, Src::Reg(R_WID), 2, None, Ctrl::stall(1)); // row = rg*4 + wid

    // chunk = D_hc >> 4; iters = chunk >> 7; k_off = split * chunk + lane * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(4), R_DHC, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(7), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_KOFF, R_SPLIT, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));

    // PW = W + (row * D_hc + k_off) * 4
    a.imad(R_T1, R_ROW, Src::Reg(R_DHC), Src::Reg(R_KOFF), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PW, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_W), false, Ctrl::stall(6));

    // Precompute 6 clamped in-bounds 64-bit pointers PX[r] = X + (min(m_base + r, M_act - 1) * D_hc + k_off) * 4
    for r in 0u8..6u8 {
        a.iadd3(R_T0, R_MBASE, Src::Imm(r as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_MMAX), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_T0, R_T0, Src::Reg(R_MMAX), Pred::p(0), Ctrl::stall(6));
        a.imad(R_T1, R_T0, Src::Reg(R_DHC), Src::Reg(R_KOFF), false, Ctrl::stall(6));
        a.imad_wide(R_PX + r * 2, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_X), false, Ctrl::stall(6));
    }

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.ldg_e_const(MemSize::B128, R_W0, R_PW, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_XA, R_PX, 0, Ctrl::stall(5).with_wr(1));

    for r in 0u8..6u8 {
        let (cur, cur_sb, nxt, nxt_sb) = if r % 2 == 0 {
            (R_XA, 1u8, R_XB, 2u8)
        } else {
            (R_XB, 2u8, R_XA, 1u8)
        };
        if r + 1 < 6 {
            a.ldg_e_const(MemSize::B128, nxt, R_PX + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }
        let wmask = (1u8 << cur_sb) | if r == 0 { 1u8 << 0 } else { 0 };
        a.ffma(R_A + r, cur, Src::Reg(R_W0), Src::Reg(R_A + r), Ctrl::stall(1).with_wait(wmask));
        a.fmul(R_T0, cur + 1, Src::Reg(R_W0 + 1), Ctrl::stall(1));
        a.ffma(R_S + r, cur, Src::Reg(cur), Src::Reg(R_S + r), Ctrl::stall(1));
        a.fmul(R_T1, cur + 1, Src::Reg(cur + 1), Ctrl::stall(4));

        a.ffma(R_A + r, cur + 2, Src::Reg(R_W0 + 2), Src::Reg(R_A + r), Ctrl::stall(1));
        a.ffma(R_T0, cur + 3, Src::Reg(R_W0 + 3), Src::Reg(R_T0), Ctrl::stall(1));
        a.ffma(R_S + r, cur + 2, Src::Reg(cur + 2), Src::Reg(R_S + r), Ctrl::stall(1));
        a.ffma(R_T1, cur + 3, Src::Reg(cur + 3), Src::Reg(R_T1), Ctrl::stall(6));

        a.fadd(R_A + r, R_A + r, Src::Reg(R_T0), Ctrl::stall(1));
        a.fadd(R_S + r, R_S + r, Src::Reg(R_T1), Ctrl::stall(1));
    }

    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    for r in 0u8..6u8 {
        emit_add_u64_imm(&mut a, R_PX + r * 2, 512, 1);
    }
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Warp reduce all 6 dot products + 6 sumsq accumulators
    for r in 0u8..6u8 {
        for reg in [R_A + r, R_S + r] {
            for delta in [16u8, 8, 4, 2, 1] {
                a.shfl_bfly(R_T0, reg, delta, Ctrl::stall(5).with_wr(0));
                a.fadd(reg, reg, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
            }
        }
    }

    // Lane 0 stores part_out[(m_idx * 25 + row) * 16 + split] for each valid m_idx < M_act
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Eq, false, R_ROW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    for r in 0u8..6u8 {
        a.iadd3(R_T0, R_MBASE, Src::Imm(r as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(4, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(3), |a| {
            if r > 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 2));
            }
            a.imad(R_T1, R_T0, Src::Imm(25), Src::Reg(R_ROW), false, Ctrl::stall(6));
            a.lea(R_T1, R_T1, Src::Reg(R_SPLIT), 4, None, Ctrl::stall(6));
            a.imad_wide(R_PO, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
            a.stg_e(MemSize::B32, R_PO, R_A + r, 0, Ctrl::stall(1).with_rd(2));
        });
        a.guarded(Pred::p(4), |a| {
            a.stg_e(MemSize::B32, R_PO, R_S + r, 1536, Ctrl::stall(5).with_rd(2));
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_proj_m6_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// 6×-Less-HBM2-Bandwidth Wide Prefill `hc_mixes` Stage 1 (`1×` read of `X` into SMEM for ALL `24` rows of `W`!):
/// - Eliminates the `6×` redundant HBM2 reads of `X[M, 20480]` (`638.8 GB -> 106.4 GB` across 40 layers on 16K prefill!).
/// - `block = 128` (`4` warps), `grid = (16, ceil(M/4), 1)`, `smem = 2,048 B` (`4` tokens × `512 B`), `regs = 80` (`6` CTAs/SM!).
/// - Each warp loads 1 token of `X` into SMEM (`1×` HBM2 read!) and accumulates `sumsq` for its own token, then all 4 warps
///   read all 4 tokens from SMEM (0 bank conflicts!) and multiply against 6 rows of `W` each (`4 × 6 = 24` rows, `1.96 MB` 100% L2-hot!).
/// - Exact same 32-byte param buffer as `emit_hc_mixes_proj_m6_sm70` (`X, W, part_out, D_hc, M_act`).
pub fn emit_hc_mixes_proj_wide_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PP_X: u16 = 0x160;
    const PP_W: u16 = 0x168;
    const PP_OUT: u16 = 0x170;
    const PP_DHC: u16 = 0x178;
    const PP_M: u16 = 0x17C;

    const R_A: u8 = 0;       // R0..R23  (6 rows × 4 tokens FP32 accumulators)
    const R_X: u8 = 24;      // R24..R39 (4 tokens × vec4 loaded from SMEM, 4-aligned!)
    const R_WA: u8 = 40;     // R40..R43 (ping-pong W even / X load scratch, 4-aligned, SB0/SB1)
    const R_WB: u8 = 44;     // R44..R47 (ping-pong W odd, 4-aligned, SB2)
    const R_PW: u8 = 48;     // R48..R59 (6 × 64-bit W row pointers, even-aligned)
    const R_PX: u8 = 60;     // R60..R61 (64-bit X pointer for this warp's token `m_base + wid`)
    const R_PO: u8 = 62;     // R62..R63 (64-bit epilogue output pointer)
    const R_S: u8 = 64;      // sumsq accumulator for this warp's token `m_base + wid`
    const R_STS_X: u8 = 65;  // wid * 512 + lane * 16
    const R_LDS_X: u8 = 66;  // lane * 16
    const R_SPLIT: u8 = 67;
    const R_MBASE: u8 = 68;
    const R_LANE: u8 = 69;
    const R_WID: u8 = 70;
    const R_ROW0: u8 = 71;   // wid * 6
    const R_MACT: u8 = 72;
    const R_ITERS: u8 = 73;
    const R_T0: u8 = 74;
    const R_T1: u8 = 75;
    const R_T2: u8 = 76;
    const R_T3: u8 = 77;

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SPLIT, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_MBASE, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    for r in (R_A..R_A + 24).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_S, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MACT, Src::Cbuf(0, PP_M), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, PP_DHC), Ctrl::stall(6)); // D_hc

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_MBASE, R_MBASE, Src::Imm(2), RZ, Ctrl::stall(6)); // cta_y * 4
    a.shf_l(R_LDS_X, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));  // lane * 16
    a.lea(R_STS_X, R_WID, Src::Reg(R_LDS_X), 9, None, Ctrl::stall(1)); // wid * 512 + lane * 16
    a.imad(R_ROW0, R_WID, Src::Imm(6), Src::Reg(RZ), false, Ctrl::stall(1)); // wid * 6

    // chunk = D_hc >> 4; iters = chunk >> 7; k_off = split * chunk + lane * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(4), R_T1, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(7), R_T0, Ctrl::stall(1));
    a.shf_l(R_T2, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T3, R_SPLIT, Src::Reg(R_T0), Src::Reg(R_T2), false, Ctrl::stall(6)); // k_off

    // Precompute 6 × 64-bit W pointers PW[r] = W + ((wid*6 + r) * D_hc + k_off) * 4
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    for r in 0u8..6u8 {
        a.iadd3(R_T0, R_ROW0, Src::Imm(r as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.imad(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.imad_wide(R_PW + r * 2, R_T0, Src::Reg(R_T2), Src::Cbuf(0, PP_W), false, Ctrl::stall(6));
    }

    // Precompute clamped X pointer PX = X + (min(m_base + wid, M_act - 1) * D_hc + k_off) * 4
    a.iadd3(R_T0, R_MACT, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(1)); // M_act - 1
    a.iadd3(R_PO, R_MBASE, Src::Reg(R_WID), Src::Reg(RZ), None, Ctrl::stall(6)); // m_base + wid
    a.isetp(0, IntCmp::Lt, false, R_PO, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_PO, R_PO, Src::Reg(R_T0), Pred::p(0), Ctrl::stall(6));
    a.imad(R_T0, R_PO, Src::Reg(R_T1), Src::Reg(R_T3), false, Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T2), Src::Cbuf(0, PP_X), false, Ctrl::stall(6));

    // --- Main K-chunk loop: 1× HBM2 read of X -> SMEM, then 6× L2-hot W rows × 4 tokens ---
    let lbl_loop = a.label();
    a.bind(lbl_loop);

    // 1. Load this warp's token X[m_base + wid] (1× from HBM2!), stage to SMEM, accumulate sumsq in STS shadow!
    a.ldg_e_const(MemSize::B128, R_WA, R_PX, 0, Ctrl::stall(5).with_wr(1));
    a.sts(MemSize::B128, R_STS_X, R_WA, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
    a.ffma(R_S, R_WA, Src::Reg(R_WA), Src::Reg(R_S), Ctrl::stall(1));
    a.fmul(R_T0, R_WA + 1, Src::Reg(R_WA + 1), Ctrl::stall(1));
    a.fmul(R_T1, R_WA + 2, Src::Reg(R_WA + 2), Ctrl::stall(1));
    a.fmul(R_T2, R_WA + 3, Src::Reg(R_WA + 3), Ctrl::stall(6));
    a.fadd(R_S, R_S, Src::Reg(R_T0), Ctrl::stall(1));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_S, R_S, Src::Reg(R_T1), Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // 2. Kick W[0] (SB0) + 4× bank-conflict-free LDS.128 of X[0..3] (SB5)!
    a.ldg_e_const(MemSize::B128, R_WA, R_PW, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_X, R_LDS_X, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_X + 4, R_LDS_X, 512, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_X + 8, R_LDS_X, 1024, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_X + 12, R_LDS_X, 1536, Ctrl::stall(5).with_wr(5));

    // 3. Unrolled 6 W rows × 4 tokens with double-buffered L2-hot W loads (`96` back-to-back FFMAs!)
    for r in 0u8..6u8 {
        let (cur_w, cur_sb, nxt_w, nxt_sb) = if r % 2 == 0 {
            (R_WA, 0u8, R_WB, 2u8)
        } else {
            (R_WB, 2u8, R_WA, 0u8)
        };
        if r + 1 < 6 {
            a.ldg_e_const(MemSize::B128, nxt_w, R_PW + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }
        let wmask = (1u8 << cur_sb) | if r == 0 { 1u8 << 5 } else { 0 };
        for k in 0u8..4u8 {
            for t in 0u8..4u8 {
                let acc = R_A + r * 4 + t;
                let xr = R_X + t * 4 + k;
                let mut c = Ctrl::stall(if t == 3 { 3 } else { 1 });
                if k == 0 && t == 0 {
                    c = c.with_wait(wmask);
                }
                a.ffma(acc, xr, Src::Reg(cur_w + k), Src::Reg(acc), c);
            }
        }
    }

    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    for r in 0u8..6u8 {
        emit_add_u64_imm(&mut a, R_PW + r * 2, 512, 1);
    }
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Warp reduce sumsq + 4-way interleaved SHFL.BFLY across all 6×4 dot accumulators (`4×` fewer stalls!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_S, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_S, R_S, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
    for r in 0u8..6u8 {
        let base = R_A + r * 4;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, base, delta, Ctrl::stall(1).with_wr(0));
            a.shfl_bfly(R_T1, base + 1, delta, Ctrl::stall(1).with_wr(1));
            a.shfl_bfly(R_T2, base + 2, delta, Ctrl::stall(1).with_wr(2));
            a.shfl_bfly(R_T3, base + 3, delta, Ctrl::stall(5).with_wr(3));
            a.fadd(base, base, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
            a.fadd(base + 1, base + 1, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
            a.fadd(base + 2, base + 2, Src::Reg(R_T2), Ctrl::stall(1).with_wait(1 << 2));
            a.fadd(base + 3, base + 3, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 3));
        }
    }

    // Lane 0 stores sumsq for `m_base + wid` and 6 rows × 4 tokens of dot products
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm(24), Ctrl::stall(6));
    // 1. Store sumsq for this warp's own token `m_base + wid` into row 24
    a.iadd3(R_T0, R_MBASE, Src::Reg(R_WID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.imad(R_T1, R_T0, Src::Imm(25), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.lea(R_T1, R_T1, Src::Reg(R_SPLIT), 4, None, Ctrl::stall(6));
        a.imad_wide(R_PO, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PO, R_S, 0, Ctrl::stall(5).with_rd(2));
    });

    // 2. Store 6 rows (contiguous +64 B apart!) for each valid token `t ∈ 0..4`
    for t in 0u8..4u8 {
        a.iadd3(R_T0, R_MBASE, Src::Imm(t as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(3), |a| {
            a.nop(Ctrl::stall(1).with_wait(1 << 2));
            a.imad(R_T1, R_T0, Src::Imm(25), Src::Reg(R_ROW0), false, Ctrl::stall(6));
            a.lea(R_T1, R_T1, Src::Reg(R_SPLIT), 4, None, Ctrl::stall(6));
            a.imad_wide(R_PO, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
            for r in 0u8..6u8 {
                a.stg_e(
                    MemSize::B32,
                    R_PO,
                    R_A + r * 4 + t,
                    (r as i32) * 64,
                    Ctrl::stall(if r == 5 { 5 } else { 1 }).with_rd(2),
                );
            }
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_proj_wide_sm70".to_string(),
        code: a.finish(),
        regs: 80,
        barriers: 1,
        smem_bytes: 2048,
        block_x: 128,
    }
}

/// Stage 2 of 96-CTA Parallel `hc_mixes`: reduces the 16 partials per row + runs 20-iter Sinkhorn-Knopp in 1 warp (`< 2 µs`!).
/// Param buffer (`c[0][0x160..0x1A0]`, 64 bytes):
///   `0x160`: part_in (`[M, 25, 16]` FP32), `0x168`: scale_ptr (`[3]`), `0x170`: base_ptr (`[24]`),
///   `0x178`: pre_out (`[M, 4]`), `0x180`: post_out (`[M, 4]`), `0x188`: comb_out (`[M, 16]`),
///   `0x190`: inv_D_hc (`f32`), `0x194`: norm_eps (`f32`), `0x198`: hc_eps (`f32`), `0x19C`: sinkhorn_iters (`u32`).
/// Launch: `block = 32` (`1` warp), `grid = (M, 1, 1)`, `smem = 128 B`, `regs = 40`.
pub fn emit_hc_mixes_sinkhorn_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PS_PART: u16 = 0x160;
    const PS_SCALE: u16 = 0x168;
    const PS_BASE: u16 = 0x170;
    const PS_PRE: u16 = 0x178;
    const PS_POST: u16 = 0x180;
    const PS_COMB: u16 = 0x188;
    const PS_INVD: u16 = 0x190;
    const PS_NEPS: u16 = 0x194;
    const PS_HEPS: u16 = 0x198;
    const PS_ITERS: u16 = 0x19C;

    const SMEM_MIX: i32 = 32; // 0x20..0x80 = mixes[0..24], 0x00 = rsqrt

    const R_V0: u8 = 0; // R0..R3 (LDG.E.128)
    const R_V1: u8 = 4; // R4..R7 (LDG.E.128)
    const R_V2: u8 = 8; // R8..R11 (LDG.E.128)
    const R_V3: u8 = 12; // R12..R15 (LDG.E.128)
    const R_LANE: u8 = 16;
    const R_M: u8 = 17;
    const R_PTR: u8 = 18; // 18..19
    const R_T0: u8 = 20;
    const R_T1: u8 = 21;
    const R_T2: u8 = 22;
    const R_T3: u8 = 23;
    const R_RSTD: u8 = 24;
    const R_SC0: u8 = 25;
    const R_SC1: u8 = 26;
    const R_SC2: u8 = 27;
    const R_VAL: u8 = 28;
    const R_LOG2E: u8 = 29;
    const R_NLOG2E: u8 = 30;
    const R_ONE: u8 = 31;
    const R_HEPS: u8 = 32;
    const R_K: u8 = 33;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(R_HEPS, Src::Cbuf(0, PS_HEPS), Ctrl::stall(1));

    // Lanes 0..24 load 16 partials (`4 x LDG.E.128` = 64 B) for row `lane` and reduce to 1 sum!
    a.isetp(0, IntCmp::Lt, false, R_LANE, Src::Imm(25), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(0b11));
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(24), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Imm(24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad(R_T0, R_M, Src::Imm(25), Src::Reg(R_LANE), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(64), Ctrl::stall(6)); // 16 floats * 4 B
        a.imad_wide(R_PTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PS_PART), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B128, R_V0, R_PTR, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V1, R_PTR, 16, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V2, R_PTR, 32, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V3, R_PTR, 48, Ctrl::stall(5).with_wr(0).with_rd(3));
    });

    // Wait for LSU to capture `R_PTR` (SB3) before reusing `R_PTR` to load `scale[0..3]`!
    a.mov(R_PTR, Src::Cbuf(0, PS_SCALE), Ctrl::stall(1).with_wait(1 << 3));
    a.mov(R_PTR + 1, Src::Cbuf(0, PS_SCALE + 4), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_SC0, R_PTR, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC1, R_PTR, 4, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC2, R_PTR, 8, Ctrl::stall(5).with_wr(1));

    a.guarded(Pred::p(0), |a| {
        a.fadd(R_V0, R_V0, Src::Reg(R_V1), Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_V0 + 1, R_V0 + 1, Src::Reg(R_V1 + 1), Ctrl::stall(1));
        a.fadd(R_V0 + 2, R_V0 + 2, Src::Reg(R_V1 + 2), Ctrl::stall(1));
        a.fadd(R_V0 + 3, R_V0 + 3, Src::Reg(R_V1 + 3), Ctrl::stall(1));
        a.fadd(R_V2, R_V2, Src::Reg(R_V3), Ctrl::stall(1));
        a.fadd(R_V2 + 1, R_V2 + 1, Src::Reg(R_V3 + 1), Ctrl::stall(1));
        a.fadd(R_V2 + 2, R_V2 + 2, Src::Reg(R_V3 + 2), Ctrl::stall(1));
        a.fadd(R_V2 + 3, R_V2 + 3, Src::Reg(R_V3 + 3), Ctrl::stall(6));
        a.fadd(R_V0, R_V0, Src::Reg(R_V2), Ctrl::stall(1));
        a.fadd(R_V0 + 1, R_V0 + 1, Src::Reg(R_V2 + 1), Ctrl::stall(1));
        a.fadd(R_V0 + 2, R_V0 + 2, Src::Reg(R_V2 + 2), Ctrl::stall(1));
        a.fadd(R_V0 + 3, R_V0 + 3, Src::Reg(R_V2 + 3), Ctrl::stall(6));
        a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1));
        a.fadd(R_V0 + 2, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(6));
        a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 2), Ctrl::stall(6));
    });

    // Store mixes[0..24] -> SMEM_MIX, and lane 24 stores rsqrt -> SMEM[0]!
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_V0, SMEM_MIX, Ctrl::stall(1).with_rd(4));
    });
    a.guarded(Pred::p(2), |a| {
        a.mov(R_T1, Src::Cbuf(0, PS_NEPS), Ctrl::stall(6));
        a.ffma(R_T1, R_V0, Src::Cbuf(0, PS_INVD), Src::Reg(R_T1), Ctrl::stall(6));
        a.mufu_rsq(R_RSTD, R_T1, Ctrl::stall(5).with_wr(2));
        a.sts(MemSize::B32, RZ, R_RSTD, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 1)));
    a.bar_sync(Ctrl::stall(5));
    a.lds(MemSize::B32, R_RSTD, RZ, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // --- Part A: pre[0..4] (lanes 0..3) and post[0..4] (lanes 4..7) ---
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_LANE, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Ge, false, R_LANE, Src::Imm(4), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_VAL, R_T0, SMEM_MIX, Ctrl::stall(1).with_wr(0));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_LANE, Src::Reg(R_T1), Src::Cbuf(0, PS_BASE), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

        a.fsel(R_T3, R_SC0, Src::Reg(R_SC1), Pred::p(2), Ctrl::stall(6));
        a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.ffma(R_VAL, R_VAL, Src::Reg(R_T3), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_VAL, R_VAL, Src::Reg(R_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_rcp(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2));
        a.fadd(R_T0, R_VAL, Src::Reg(R_HEPS), Ctrl::stall(1).with_wait(1 << 2));
        a.fadd(R_T1, R_VAL, Src::Reg(R_VAL), Ctrl::stall(6));

        a.shf_l(R_T2, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PS_PRE), false, Ctrl::stall(6));
    });
    a.guarded(Pred::p(2), |a| {
        a.stg_e(MemSize::B32, R_PTR, R_T0, 0, Ctrl::stall(5).with_rd(3));
    });
    a.guarded(Pred::p(3), |a| {
        a.iadd3(R_T2, R_T2, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 3));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PS_POST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_T1, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));

    // --- Part B: 4x4 Sinkhorn-Knopp on ALL 32 lanes ---
    a.lop3(R_T0, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_T1, R_T0, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(R_T2, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_VAL, R_T2, SMEM_MIX, Ctrl::stall(1).with_wr(0));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T1, Src::Reg(R_T3), Src::Cbuf(0, PS_BASE), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_SC2), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));

    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_VAL, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_T2, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    a.fsub(R_VAL, R_VAL, R_T2, Ctrl::stall(6));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_T2), Src::Reg(R_HEPS), Ctrl::stall(6).with_wait(1 << 0));

    a.shfl_bfly(R_T1, R_VAL, 4, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 8, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));

    a.mov(R_K, Src::Cbuf(0, PS_ITERS), Ctrl::stall(6));
    a.iadd3(R_K, R_K, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Gt, true, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sk_done = a.label();
    a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));

    let lbl_sk = a.label();
    a.bind(lbl_sk);
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_VAL, 4, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 8, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));

    a.iadd3(R_K, R_K, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Gt, true, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(3), lbl_sk, Ctrl::stall(5));

    a.bind(lbl_sk_done);
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T1, R_M, Src::Imm(4), RZ, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PS_COMB), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_sinkhorn_sm70".to_string(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 128,
        block_x: 32,
    }
}

/// PR #26 Fast 192-CTA (`32`-split, `D=2` W prefetch, warp-uniform `row==0` sumsq skip!) `hc_mixes` Stage 1 (`M=1`).
/// Splits `D_hc = 20480` into `32` chunks of `640` floats (`5` iters/CTA -> `2×` CTA occupancy over 16-split!).
/// Param buffer (`c[0][0x160..0x17C]`, 28 bytes): `X_ptr (u64), W_ptr (u64), part_out (u64, [M, 25, 32] F32), D_hc (u32)`.
/// Launch: `block = 128` (`4` warps = 4 rows/CTA), `grid = (32, 6, M)`, `smem = 0`, `regs = 48`.
pub fn emit_hc_mixes_proj_s32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PP_X: u16 = 0x160;
    const PP_W: u16 = 0x168;
    const PP_OUT: u16 = 0x170;
    const PP_DHC: u16 = 0x178;

    const R_XA: u8 = 0;  // 0..3 (SB0)
    const R_WA: u8 = 4;  // 4..7 (SB1)
    const R_XB: u8 = 8;  // 8..11 (SB2)
    const R_WB: u8 = 12; // 12..15 (SB3)
    const R_A0: u8 = 16; // 16..19 (4-way ILP dot)
    const R_S0: u8 = 20; // 20..23 (4-way ILP sumsq — ONLY row==0!)
    const R_PX: u8 = 24; // 24..25
    const R_PW: u8 = 26; // 26..27
    const R_PO: u8 = 28; // 28..29
    const R_TID: u8 = 30;
    const R_SPLIT: u8 = 31;
    const R_RG: u8 = 32;
    const R_M: u8 = 33;
    const R_LANE: u8 = 34;
    const R_WID: u8 = 35;
    const R_ROW: u8 = 36;
    const R_DHC: u8 = 37;
    const R_ITERS: u8 = 38;
    const R_T0: u8 = 39;
    const R_T1: u8 = 40;
    const R_T2: u8 = 41;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SPLIT, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_RG, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_M, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));

    for r in (R_A0..R_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_DHC, Src::Cbuf(0, PP_DHC), Ctrl::stall(6));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b1111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.lea(R_ROW, R_RG, Src::Reg(R_WID), 2, None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Eq, false, R_ROW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P5: warp-uniform row==0!

    // chunk = D_hc >> 5 (640); iters = chunk >> 7 (5); k_off = split * chunk + lane * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_DHC, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(7), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T0, R_SPLIT, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));

    a.imad(R_T1, R_M, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.imad(R_T2, R_ROW, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T1, Src::Reg(R_T0), Src::Cbuf(0, PP_X), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_T2, Src::Reg(R_T0), Src::Cbuf(0, PP_W), false, Ctrl::stall(6));

    // Prologue: fire buffer A (X + W)
    a.ldg_e_const(MemSize::B128, R_XA, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_WA, R_PW, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));

    let lbl_loop = a.label();
    let lbl_done_k = a.label();
    a.bind(lbl_loop);

    // Stage A -> prefetch B if R_ITERS > 0!
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_XB, R_PX, 0, Ctrl::stall(1).with_wr(2).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_WB, R_PW, 0, Ctrl::stall(1).with_wr(3).with_rd(4));
    });
    a.guarded(Pred::p(5), |a| {
        a.ffma(R_S0,     R_XA,     Src::Reg(R_XA),     Src::Reg(R_S0),     Ctrl::stall(1).with_wait(1 << 0));
        a.ffma(R_S0 + 1, R_XA + 1, Src::Reg(R_XA + 1), Src::Reg(R_S0 + 1), Ctrl::stall(1));
        a.ffma(R_S0 + 2, R_XA + 2, Src::Reg(R_XA + 2), Src::Reg(R_S0 + 2), Ctrl::stall(1));
        a.ffma(R_S0 + 3, R_XA + 3, Src::Reg(R_XA + 3), Src::Reg(R_S0 + 3), Ctrl::stall(1));
    });
    a.ffma(R_A0,     R_XA,     Src::Reg(R_WA),     Src::Reg(R_A0),     Ctrl::stall(1).with_wait((1 << 0) | (1 << 1)));
    a.ffma(R_A0 + 1, R_XA + 1, Src::Reg(R_WA + 1), Src::Reg(R_A0 + 1), Ctrl::stall(1));
    a.ffma(R_A0 + 2, R_XA + 2, Src::Reg(R_WA + 2), Src::Reg(R_A0 + 2), Ctrl::stall(1));
    a.ffma(R_A0 + 3, R_XA + 3, Src::Reg(R_WA + 3), Src::Reg(R_A0 + 3), Ctrl::stall(1));
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_XA, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_WA, R_PW, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    });
    a.guarded(Pred::p(5), |a| {
        a.ffma(R_S0,     R_XB,     Src::Reg(R_XB),     Src::Reg(R_S0),     Ctrl::stall(1).with_wait(1 << 2));
        a.ffma(R_S0 + 1, R_XB + 1, Src::Reg(R_XB + 1), Src::Reg(R_S0 + 1), Ctrl::stall(1));
        a.ffma(R_S0 + 2, R_XB + 2, Src::Reg(R_XB + 2), Src::Reg(R_S0 + 2), Ctrl::stall(1));
        a.ffma(R_S0 + 3, R_XB + 3, Src::Reg(R_XB + 3), Src::Reg(R_S0 + 3), Ctrl::stall(1));
    });
    a.ffma(R_A0,     R_XB,     Src::Reg(R_WB),     Src::Reg(R_A0),     Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
    a.ffma(R_A0 + 1, R_XB + 1, Src::Reg(R_WB + 1), Src::Reg(R_A0 + 1), Ctrl::stall(1));
    a.ffma(R_A0 + 2, R_XB + 2, Src::Reg(R_WB + 2), Src::Reg(R_A0 + 2), Ctrl::stall(1));
    a.ffma(R_A0 + 3, R_XB + 3, Src::Reg(R_WB + 3), Src::Reg(R_A0 + 3), Ctrl::stall(1));
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(5));

    a.bind(lbl_done_k);
    a.fadd(R_A0, R_A0, Src::Reg(R_A0 + 1), Ctrl::stall(1));
    a.fadd(R_A0 + 2, R_A0 + 2, Src::Reg(R_A0 + 3), Ctrl::stall(6));
    a.fadd(R_A0, R_A0, Src::Reg(R_A0 + 2), Ctrl::stall(6));
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_A0, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_A0, R_A0, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }

    // Only warp with row==0 reduces sumsq (warp-uniform branch -> zero divergence!)
    let lbl_skip_sumsq = a.label();
    a.bra(Pred::not_p(5), lbl_skip_sumsq, Ctrl::stall(5));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 1), Ctrl::stall(1));
    a.fadd(R_S0 + 2, R_S0 + 2, Src::Reg(R_S0 + 3), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 2), Ctrl::stall(6));
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_S0, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_S0, R_S0, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
    a.bind(lbl_skip_sumsq);

    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    a.imad(R_T0, R_M, Src::Imm(25), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.lea(R_T0, R_T0, Src::Reg(R_SPLIT), 5, None, Ctrl::stall(6)); // ((m*25)+row)*32 + split
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_A0, 0, Ctrl::stall(1).with_rd(2));
    a.guarded(Pred::p(5), |a| {
        // row 24 offset from row 0 = 24 * 32 * 4 = 3072 bytes!
        a.stg_e(MemSize::B32, R_PO, R_S0, 3072, Ctrl::stall(5));
    });

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_proj_s32_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// PR #26 Fast 192-CTA (`32`-split, `D=2` W prefetch, warp-uniform `row==0` sumsq skip, 3-way interleaved `SHFL`!)
/// batched `hc_mixes` Stage 1 (`m_rows = 6`, cuts `17.9 µs -> ~5 µs`!).
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes): `X, W, part_out ([M, 25, 32] F32), D_hc, M_act`.
/// Launch: `block = 128`, `grid = (32, 6, (M + 5) / 6)`, `smem = 0`, `regs = 64`.
pub fn emit_hc_mixes_proj_m6_s32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PP_X: u16 = 0x160;
    const PP_W: u16 = 0x168;
    const PP_OUT: u16 = 0x170;
    const PP_DHC: u16 = 0x178;
    const PP_M: u16 = 0x17C;

    const R_WA: u8 = 0;  // 0..3 (SB0)
    const R_WB: u8 = 4;  // 4..7 (SB3)
    const R_XA: u8 = 8;  // 8..11 (SB1)
    const R_XB: u8 = 12; // 12..15 (SB2)
    const R_A: u8 = 16;  // 16..21 (6 dot accumulators)
    const R_S: u8 = 22;  // 22..27 (6 sumsq accumulators — ONLY row==0!)
    const R_PX: u8 = 28; // 28..39 (6 x 64-bit X pointers)
    const R_PW: u8 = 40; // 40..41
    const R_PO: u8 = 42; // 42..43
    const R_TID: u8 = 44;
    const R_SPLIT: u8 = 45;
    const R_RG: u8 = 46;
    const R_MBASE: u8 = 47;
    const R_LANE: u8 = 48;
    const R_WID: u8 = 49;
    const R_ROW: u8 = 50;
    const R_DHC: u8 = 51;
    const R_ITERS: u8 = 52;
    const R_MACT: u8 = 53;
    const R_MMAX: u8 = 54;
    const R_KOFF: u8 = 55;
    const R_T0: u8 = 56;
    const R_T1: u8 = 57;
    const R_T2: u8 = 58;
    const R_T3: u8 = 59;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SPLIT, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_RG, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_MBASE, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));

    for r in (R_A..R_A + 12).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_DHC, Src::Cbuf(0, PP_DHC), Ctrl::stall(1));
    a.mov(R_MACT, Src::Cbuf(0, PP_M), Ctrl::stall(6));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b1111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.imad(R_MBASE, R_MBASE, Src::Imm(6), Src::Reg(RZ), false, Ctrl::stall(1));
    a.iadd3(R_MMAX, R_MACT, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lea(R_ROW, R_RG, Src::Reg(R_WID), 2, None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Eq, false, R_ROW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P5: warp-uniform row==0!

    // chunk = D_hc >> 5 (640); iters = chunk >> 7 (5); k_off = split * chunk + lane * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_DHC, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(7), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_KOFF, R_SPLIT, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));

    a.imad(R_T1, R_ROW, Src::Reg(R_DHC), Src::Reg(R_KOFF), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PW, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_W), false, Ctrl::stall(6));

    for r in 0u8..6u8 {
        a.iadd3(R_T0, R_MBASE, Src::Imm(r as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_MMAX), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_T0, R_T0, Src::Reg(R_MMAX), Pred::p(0), Ctrl::stall(6));
        a.imad(R_T1, R_T0, Src::Reg(R_DHC), Src::Reg(R_KOFF), false, Ctrl::stall(6));
        a.imad_wide(R_PX + r * 2, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_X), false, Ctrl::stall(6));
    }

    // Helper: process 6 tokens against `w_reg` (SB `w_sb`), double-buffering `R_XA/R_XB` + skipping sumsq if !P5!
    let emit_dot6 = |a: &mut Sm70Asm, w_reg: u8, w_sb: u8| {
        a.ldg_e_const(MemSize::B128, R_XA, R_PX, 0, Ctrl::stall(1).with_wr(1));
        for r in 0u8..6u8 {
            let (cur, cur_sb, nxt, nxt_sb) = if r % 2 == 0 {
                (R_XA, 1u8, R_XB, 2u8)
            } else {
                (R_XB, 2u8, R_XA, 1u8)
            };
            if r + 1 < 6 {
                a.ldg_e_const(MemSize::B128, nxt, R_PX + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb));
            }
            let wmask = (1u8 << cur_sb) | if r == 0 { 1u8 << w_sb } else { 0 };
            a.ffma(R_A + r, cur, Src::Reg(w_reg), Src::Reg(R_A + r), Ctrl::stall(1).with_wait(wmask));
            a.fmul(R_T0, cur + 1, Src::Reg(w_reg + 1), Ctrl::stall(1));
            a.fmul(R_T1, cur + 2, Src::Reg(w_reg + 2), Ctrl::stall(1));
            a.fmul(R_T2, cur + 3, Src::Reg(w_reg + 3), Ctrl::stall(4));
            a.fadd(R_A + r, R_A + r, Src::Reg(R_T0), Ctrl::stall(1));
            a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(5));
            a.fadd(R_A + r, R_A + r, Src::Reg(R_T1), Ctrl::stall(1));
            a.guarded(Pred::p(5), |a| {
                a.ffma(R_S + r, cur, Src::Reg(cur), Src::Reg(R_S + r), Ctrl::stall(1));
                a.fmul(R_T0, cur + 1, Src::Reg(cur + 1), Ctrl::stall(1));
                a.fmul(R_T1, cur + 2, Src::Reg(cur + 2), Ctrl::stall(1));
                a.fmul(R_T2, cur + 3, Src::Reg(cur + 3), Ctrl::stall(4));
                a.fadd(R_S + r, R_S + r, Src::Reg(R_T0), Ctrl::stall(1));
                a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(5));
                a.fadd(R_S + r, R_S + r, Src::Reg(R_T1), Ctrl::stall(1));
            });
        }
        for r in 0u8..6u8 {
            emit_add_u64_imm(a, R_PX + r * 2, 512, 1);
        }
    };

    // Prologue: kick first W -> R_WA (SB0, rd SB4)
    a.ldg_e_const(MemSize::B128, R_WA, R_PW, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));

    let lbl_loop = a.label();
    let lbl_done_k = a.label();
    a.bind(lbl_loop);

    // Phase A: prefetch next W -> R_WB (SB3, rd SB4) while multiplying R_WA (SB0) × X[0..6]!
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_WB, R_PW, 0, Ctrl::stall(1).with_wr(3).with_rd(4));
    });
    emit_dot6(&mut a, R_WA, 0);
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_WA, R_PW, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    });
    emit_dot6(&mut a, R_WB, 3);
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PW, 512, 1);
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // 3-way interleaved SHFL.BFLY for R_A[0..6] (`10` SHFL waits instead of `60`!)
    for grp in [0u8, 3u8] {
        let b = R_A + grp;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, b,     delta, Ctrl::stall(1).with_wr(0));
            a.shfl_bfly(R_T1, b + 1, delta, Ctrl::stall(1).with_wr(1));
            a.shfl_bfly(R_T2, b + 2, delta, Ctrl::stall(5).with_wr(2));
            a.fadd(b,     b,     Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
            a.fadd(b + 1, b + 1, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
            a.fadd(b + 2, b + 2, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 2));
        }
    }

    // Only row==0 reduces R_S[0..6] (3-way interleaved SHFL.BFLY, warp-uniform skip for 23/24 warps!)
    let lbl_skip_sumsq = a.label();
    a.bra(Pred::not_p(5), lbl_skip_sumsq, Ctrl::stall(5));
    for grp in [0u8, 3u8] {
        let b = R_S + grp;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, b,     delta, Ctrl::stall(1).with_wr(0));
            a.shfl_bfly(R_T1, b + 1, delta, Ctrl::stall(1).with_wr(1));
            a.shfl_bfly(R_T2, b + 2, delta, Ctrl::stall(5).with_wr(2));
            a.fadd(b,     b,     Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
            a.fadd(b + 1, b + 1, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
            a.fadd(b + 2, b + 2, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 2));
        }
    }
    a.bind(lbl_skip_sumsq);

    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    for r in 0u8..6u8 {
        a.iadd3(R_T0, R_MBASE, Src::Imm(r as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(4, IntCmp::Lt, false, R_T0, Src::Reg(R_MACT), Pred::p(5), PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(3), |a| {
            if r > 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 2));
            }
            a.imad(R_T1, R_T0, Src::Imm(25), Src::Reg(R_ROW), false, Ctrl::stall(6));
            a.lea(R_T1, R_T1, Src::Reg(R_SPLIT), 5, None, Ctrl::stall(6)); // * 32 + split
            a.imad_wide(R_PO, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PP_OUT), false, Ctrl::stall(6));
            a.stg_e(MemSize::B32, R_PO, R_A + r, 0, Ctrl::stall(1).with_rd(2));
        });
        a.guarded(Pred::p(4), |a| {
            a.stg_e(MemSize::B32, R_PO, R_S + r, 3072, Ctrl::stall(5).with_rd(2));
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_proj_m6_s32_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// PR #26 Stage 2 of 192-CTA (`32`-split) `hc_mixes`: loads ALL 32 partials (`128 B` = 1 full L2 cacheline!)
/// via `8 × LDG.E.128` in ONE single L2 RTT + runs exact 20-iter Sinkhorn-Knopp!
/// Exact same 64-byte param buffer as `emit_hc_mixes_sinkhorn_sm70` (reads `[M, 25, 32]` FP32 partials).
/// Launch: `block = 32` (`1` warp), `grid = (M, 1, 1)`, `smem = 128 B`, `regs = 56`.
pub fn emit_hc_mixes_sinkhorn_s32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PS_PART: u16 = 0x160;
    const PS_SCALE: u16 = 0x168;
    const PS_BASE: u16 = 0x170;
    const PS_PRE: u16 = 0x178;
    const PS_POST: u16 = 0x180;
    const PS_COMB: u16 = 0x188;
    const PS_INVD: u16 = 0x190;
    const PS_NEPS: u16 = 0x194;
    const PS_HEPS: u16 = 0x198;
    const PS_ITERS: u16 = 0x19C;

    const SMEM_MIX: i32 = 32;

    const R_V0: u8 = 0;   // 0..3
    const R_V1: u8 = 4;   // 4..7
    const R_V2: u8 = 8;   // 8..11
    const R_V3: u8 = 12;  // 12..15
    const R_V4: u8 = 16;  // 16..19
    const R_V5: u8 = 20;  // 20..23
    const R_V6: u8 = 24;  // 24..27
    const R_V7: u8 = 28;  // 28..31
    const R_LANE: u8 = 32;
    const R_M: u8 = 33;
    const R_PTR: u8 = 34; // 34..35
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;
    const R_RSTD: u8 = 40;
    const R_SC0: u8 = 41;
    const R_SC1: u8 = 42;
    const R_SC2: u8 = 43;
    const R_VAL: u8 = 44;
    const R_LOG2E: u8 = 45;
    const R_NLOG2E: u8 = 46;
    const R_ONE: u8 = 47;
    const R_HEPS: u8 = 48;
    const R_K: u8 = 49;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(R_HEPS, Src::Cbuf(0, PS_HEPS), Ctrl::stall(1));

    // Lanes 0..24 load ALL 32 partials (`8 × LDG.E.128` = 128 B full L2 cacheline) in ONE RTT!
    a.isetp(0, IntCmp::Lt, false, R_LANE, Src::Imm(25), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(0b11));
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(24), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Imm(24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad(R_T0, R_M, Src::Imm(25), Src::Reg(R_LANE), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(128), Ctrl::stall(6)); // 32 floats * 4 B
        a.imad_wide(R_PTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PS_PART), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B128, R_V0, R_PTR, 0,   Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V1, R_PTR, 16,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V2, R_PTR, 32,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V3, R_PTR, 48,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V4, R_PTR, 64,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V5, R_PTR, 80,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V6, R_PTR, 96,  Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B128, R_V7, R_PTR, 112, Ctrl::stall(5).with_wr(0).with_rd(3));
    });

    a.mov(R_PTR, Src::Cbuf(0, PS_SCALE), Ctrl::stall(1).with_wait(1 << 3));
    a.mov(R_PTR + 1, Src::Cbuf(0, PS_SCALE + 4), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_SC0, R_PTR, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC1, R_PTR, 4, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC2, R_PTR, 8, Ctrl::stall(5).with_wr(1));

    a.guarded(Pred::p(0), |a| {
        for j in 0u8..4u8 {
            let w = if j == 0 { 1 << 0 } else { 0 };
            a.fadd(R_V0 + j, R_V0 + j, Src::Reg(R_V1 + j), Ctrl::stall(1).with_wait(w));
            a.fadd(R_V2 + j, R_V2 + j, Src::Reg(R_V3 + j), Ctrl::stall(1));
            a.fadd(R_V4 + j, R_V4 + j, Src::Reg(R_V5 + j), Ctrl::stall(1));
            a.fadd(R_V6 + j, R_V6 + j, Src::Reg(R_V7 + j), Ctrl::stall(1));
        }
        for j in 0u8..4u8 {
            a.fadd(R_V0 + j, R_V0 + j, Src::Reg(R_V2 + j), Ctrl::stall(1));
            a.fadd(R_V4 + j, R_V4 + j, Src::Reg(R_V6 + j), Ctrl::stall(1));
        }
        a.nop(Ctrl::stall(4));
        for j in 0u8..4u8 {
            a.fadd(R_V0 + j, R_V0 + j, Src::Reg(R_V4 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
        a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1));
        a.fadd(R_V0 + 2, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(6));
        a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 2), Ctrl::stall(6));
    });

    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_V0, SMEM_MIX, Ctrl::stall(1).with_rd(4));
    });
    a.guarded(Pred::p(2), |a| {
        a.mov(R_T1, Src::Cbuf(0, PS_NEPS), Ctrl::stall(6));
        a.ffma(R_T1, R_V0, Src::Cbuf(0, PS_INVD), Src::Reg(R_T1), Ctrl::stall(6));
        a.mufu_rsq(R_RSTD, R_T1, Ctrl::stall(5).with_wr(2));
        a.sts(MemSize::B32, RZ, R_RSTD, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 1)));
    a.bar_sync(Ctrl::stall(5));
    a.lds(MemSize::B32, R_RSTD, RZ, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Part A: pre[0..4] (lanes 0..3) and post[0..4] (lanes 4..7)
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_LANE, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Ge, false, R_LANE, Src::Imm(4), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_VAL, R_T0, SMEM_MIX, Ctrl::stall(1).with_wr(0));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_LANE, Src::Reg(R_T1), Src::Cbuf(0, PS_BASE), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

        a.fsel(R_T3, R_SC0, Src::Reg(R_SC1), Pred::p(2), Ctrl::stall(6));
        a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.ffma(R_VAL, R_VAL, Src::Reg(R_T3), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_VAL, R_VAL, Src::Reg(R_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_rcp(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2));
        a.fadd(R_T0, R_VAL, Src::Reg(R_HEPS), Ctrl::stall(1).with_wait(1 << 2));
        a.fadd(R_T1, R_VAL, Src::Reg(R_VAL), Ctrl::stall(6));

        a.shf_l(R_T2, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PS_PRE), false, Ctrl::stall(6));
    });
    a.guarded(Pred::p(2), |a| {
        a.stg_e(MemSize::B32, R_PTR, R_T0, 0, Ctrl::stall(5).with_rd(3));
    });
    a.guarded(Pred::p(3), |a| {
        a.iadd3(R_T2, R_T2, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 3));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PS_POST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_T1, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));

    // Part B: 4x4 Sinkhorn-Knopp on ALL 32 lanes
    a.lop3(R_T0, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_T1, R_T0, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(R_T2, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_VAL, R_T2, SMEM_MIX, Ctrl::stall(1).with_wr(0));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T1, Src::Reg(R_T3), Src::Cbuf(0, PS_BASE), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_SC2), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));

    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_VAL, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_T2, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    a.fsub(R_VAL, R_VAL, R_T2, Ctrl::stall(6));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_T2), Src::Reg(R_HEPS), Ctrl::stall(6).with_wait(1 << 0));

    a.shfl_bfly(R_T1, R_VAL, 4, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 8, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));

    a.mov(R_K, Src::Cbuf(0, PS_ITERS), Ctrl::stall(6));
    a.iadd3(R_K, R_K, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Gt, true, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sk_done = a.label();
    a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));

    let lbl_sk = a.label();
    a.bind(lbl_sk);
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_VAL, 4, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 8, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));

    a.iadd3(R_K, R_K, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Gt, true, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(3), lbl_sk, Ctrl::stall(5));

    a.bind(lbl_sk_done);
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T1, R_M, Src::Imm(4), RZ, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T1, Src::Reg(R_T2), Src::Cbuf(0, PS_COMB), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_sinkhorn_s32_sm70".to_string(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 128,
        block_x: 32,
    }
}
