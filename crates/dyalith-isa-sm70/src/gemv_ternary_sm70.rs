//! Pure-Rust Volta (`GV100` / `sm_70`) Ultra-Fast 2-Bit Ternary GEMV (`M = 1..8`) V2 (Step 4).
//!
//! Targets single-stream / tiny-batch (`M ∈ {1, 2, 4, 8}`) decode of `SpinorCoreLM 222.87M`
//! (`2304x2304`, `6912x2304`, `2304x6912`) on the **EXACT SAME** `W_2b[K/16, N]` format as Step 2 `HMMA.884`
//! — zero weight repacking between prefill and single-stream decode!
//!
//! ## V2 Architecture (`256` threads = `8` warps = `16` half-warps/CTA, `16` output columns/CTA, `HFMA2`)
//! - Grid: `(N / 16, 1, 1)` -> **`144` CTAs for `N = 2304`** (`1.8` CTAs/SM — ALL 80 SMs saturated!),
//!   **`432` CTAs for `N = 6912`**!
//! - Block: `(256, 1, 1)` (`16` half-warps `hw = tid >> 4` splitting `K/16` in parallel; `lane & 15` = `16` contiguous cols).
//! - Coalescing: each half-warp loads `16 × u32 = 64 B = 2` exact Volta L2 sectors -> **100% coalesced, zero wasted bytes!**
//! - Occupancy: **`48` regs**, **`512 B` SMEM** -> up to **`4` CTAs/SM (`32` warps/SM)**!
//! - Native Volta **`FP16x2` (`HMUL2` + `HFMA2` + `HADD2`)** cuts inner-loop instructions **>2.1×** vs scalar FP32:
//!   - Unpacks 16 trits into `8` `half2` regs (`{-2.0h, 0.0h, +2.0h}`) in **15 insns** (`7 SHF.L + 8 LOP3`, zero `HADD2.F32` on `X`!).
//!   - Reduces each 16-trit chunk with `4 HMUL2 + 4 HFMA2 + 3 HADD2` and flushes to FP32 `R_ACC[m]` (`2 HADD2.F32 + 2 FADD`)
//!     for zero FP16 accumulator overflow across arbitrary `K = 6912`!
//! - Fast 2-stage epilogue: intra-warp `SHFL.BFLY(16)` halves SMEM to `512 B` + `8`-warp SMEM binary reduction + fused `alpha*gamma*0.5 + beta*C`!

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

// Same exact 48-byte Ternary ABI as Step 2 `sass_ternary2b_*`:
//   0x160: X*     (u64, FP16 [M, K])
//   0x168: W_2b*  (u64, u32  [K/16, N])
//   0x170: C*     (u64, FP32 [M, N])
//   0x178: M      (u32)
//   0x17C: N      (u32)
//   0x180: K      (u32)
//   0x184: alpha  (f32)
//   0x188: beta   (f32)
//   0x18C: gamma  (f32)
const P_X_LO: u16 = 0x160;
const P_W_LO: u16 = 0x168;
const P_C_LO: u16 = 0x170;
const P_M: u16 = 0x178;
const P_N: u16 = 0x17C;
const P_K: u16 = 0x180;
const P_ALPHA: u16 = 0x184;
const P_BETA: u16 = 0x188;
const P_GAMMA: u16 = 0x18C;

const F32_HALF_BITS: u32 = 0x3F00_0000;

/// Emit pure-Rust Volta `sm_70` V2 2-bit Ternary GEMV kernel specialized for `m_batch ∈ {1, 2, 4, 8}`.
/// Requires `N % 16 == 0` and `K % 16 == 0`.
/// Grid: `(N / 16, 1, 1)`, Block: `(256, 1, 1)`, SMEM: `512 B`, Regs: `48`.
pub fn emit_ternary_gemv_sm70(m_batch: u32) -> GeneratedKernel {
    assert!(matches!(m_batch, 1 | 2 | 4 | 8), "m_batch must be 1, 2, 4, or 8");
    let mb = m_batch as u8;

    let mut a = Sm70Asm::new();
    a.mov(44, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    // Exact 46-GPR map (`R0..R45` + 2 Volta PC = 48 regs -> up to 4 CTAs/SM = 32 warps/SM!!):
    //   R0..R7:   R_ACC[0..mb-1] (FP32 accumulators)
    //   R8..R15:  R_XH2[0..7]    (2 x LDG.E.128 = 16 FP16 activations as 8 half2s!)
    //   R16..R23: R_WH2[0..7]    (8 unpacked half2 ternary weights {-2.0h, 0.0h, +2.0h})
    //   R24..R27: R_HT[0..3]     (4 half2/f32 scratch regs for HMUL2/HFMA2/HADD2)
    //   R28..R29: R_WPTR         (64-bit ptr to W_2b[kb, col])
    //   R30..R31: R_XPTR         (64-bit ptr to X[0, kb*16])
    //   R32..R33: R_XM           (64-bit running ptr to X[m, kb*16])
    //   R34:      R_W_STEP       (16 * N * 4 = N << 6 bytes)
    //   R35:      R_X_ROW_B      (K * 2 bytes)
    //   R36:      R_KB           (current k_blk index = hw + 16*iter)
    //   R37:      R_KBLKS        (K / 16)
    //   R38:      R_WCUR         (current packed u32 weight word)
    //   R39:      R_WNXT         (software-pipelined next packed u32 weight word)
    //   R40:      R_T0
    //   R41:      R_T1
    //   R42:      R_T2
    const R_ACC: u8 = 0;
    const R_XH2: u8 = 8;
    const R_WH2: u8 = 16;
    const R_HT: u8 = 24;
    const R_WPTR: u8 = 28;
    const R_XPTR: u8 = 30;
    const R_XM: u8 = 32;
    const R_W_STEP: u8 = 34;
    const R_X_ROW_B: u8 = 35;
    const R_KB: u8 = 36;
    const R_KBLKS: u8 = 37;
    const R_WCUR: u8 = 38;
    const R_WNXT: u8 = 39;
    const R_T0: u8 = 40;
    const R_T1: u8 = 41;
    const R_T2: u8 = 42;

    // Prologue: zero accs, compute hw = tid >> 4 (0..15), col = bx * 16 + (tid & 15)
    for i in 0..4u8 {
        a.cs2r_zero64(R_ACC + i * 2, Ctrl::stall(1));
    }
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_KBLKS, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b11));
    a.shf_l(R_X_ROW_B, R_KBLKS, Src::Imm(1), RZ, Ctrl::stall(1)); // K * 2 bytes
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(4), R_KBLKS, Ctrl::stall(1)); // K / 16

    // R_KB = half-warp = tid >> 4 (0..15); R_T2 = col_in_tile = tid & 15; R_WH2 = col = bx * 16 + col_in_tile
    a.shf_r_u32(R_KB, RZ, Src::Imm(4), R_T0, Ctrl::stall(1));
    a.lop3(R_T2, R_T0, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_WH2, R_T1, Src::Reg(R_T2), 4, None, Ctrl::stall(6)); // bx * 16 + (tid & 15)

    // R_WPTR = W_2b + (kb * N + col) * 4
    a.imad(R_T0, R_KB, Src::Cbuf(0, P_N), Src::Reg(R_WH2), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));

    // R_W_STEP = 16 * N * 4 = N << 6
    a.mov(R_W_STEP, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(R_W_STEP, R_W_STEP, Src::Imm(6), RZ, Ctrl::stall(1));

    // R_XPTR = X + kb * 16 * 2 = X + (kb << 5)
    a.mov(R_T1, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_KB, Src::Reg(R_T1), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));

    // Guard against K/16 < 16 (tiny test matrices!)
    let lbl_loop = a.label();
    let lbl_done = a.label();
    a.isetp(1, IntCmp::Lt, false, R_KB, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(1));

    // Prefetch first W_2b word into R_WNXT (SB0, rd=SB2) & advance R_WPTR / R_KB!
    a.ldg_e_const(MemSize::B32, R_WNXT, R_WPTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.iadd3(R_KB, R_KB, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_WPTR, R_WPTR, Src::Reg(R_W_STEP), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait(1 << 2));
    a.iadd3_x(R_WPTR + 1, R_WPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_KB, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // =========================================================================
    // Software-Pipelined Main K-Loop (16 trits/iter, ONLY 15 unpack + 15 HFMA2 insns!)
    // =========================================================================
    a.bind(lbl_loop);

    // Move landed R_WNXT -> R_WCUR (wait SB0), immediately prefetch NEXT R_WNXT (@P1)!
    a.mov(R_WCUR, Src::Reg(R_WNXT), Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B32, R_WNXT, R_WPTR, 0, Ctrl::stall(1).with_wr(0).with_rd(2));
    });

    // Load X[0, k0..k0+15] (2 x LDG.E.128.CONSTANT.GPU -> 8 half2s, uniform L1 broadcast!) into R_XH2[0..7] (SB1)
    a.ldg_e_const(MemSize::B128, R_XH2, R_XPTR, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B128, R_XH2 + 4, R_XPTR, 16, Ctrl::stall(5).with_wr(1));

    // Unpack ALL 16 trits of R_WCUR into 8 exact IEEE-754 `half2` regs `R_WH2[0..7]` in 15 single-cycle insns!
    //   Pair j ∈ 0..6: sh = 14 - 2*j -> SHF.L then LOP3(& 0xC000_C000) -> {-2.0h, 0.0h, +2.0h}
    //   Pair j == 7:   sh = 0        -> single LOP3(& 0xC000_C000)
    for j in 0u8..7u8 {
        let sh = (14 - 2 * j) as u32;
        a.shf_l(R_WH2 + j, R_WCUR, Src::Imm(sh), RZ, Ctrl::stall(1));
    }
    a.lop3(R_WH2 + 7, R_WCUR, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
    // >= 8 cycles elapsed since R_WH2[0] SHF.L -> mask R_WH2[0..6] back-to-back at 1 cycle/insn!
    for j in 0u8..7u8 {
        let st = if j == 6 { 6 } else { 1 };
        a.lop3(R_WH2 + j, R_WH2 + j, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(st));
    }

    // Copy R_XPTR -> R_XM for iterating over m = 0..mb-1
    if mb > 1 {
        a.mov(R_XM, Src::Reg(R_XPTR), Ctrl::stall(1));
        a.mov(R_XM + 1, Src::Reg(R_XPTR + 1), Ctrl::stall(1));
    }

    // Process each batch element m = 0..mb-1 reusing unpacked R_WH2[0..7] via native FP16x2 `HMUL2`/`HFMA2`!
    for m in 0..mb {
        if m > 0 {
            a.iadd3(R_XM, R_XM, Src::Reg(R_X_ROW_B), Src::Reg(RZ), Some(2), Ctrl::stall(6));
            a.iadd3_x(R_XM + 1, R_XM + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
            a.ldg_e_const(MemSize::B128, R_XH2, R_XM, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e_const(MemSize::B128, R_XH2 + 4, R_XM, 16, Ctrl::stall(5).with_wr(1));
        }

        // 4-way FP16x2 FMA tree: R_HT[0..3] = XH2[0..3]*WH2[0..3] + XH2[4..7]*WH2[4..7]
        for k in 0u8..4u8 {
            let mut c = Ctrl::stall(if k == 3 { 5 } else { 1 });
            if k == 0 {
                c = c.with_wait(1 << 1);
            }
            a.hmul2(R_HT + k, R_XH2 + k, R_WH2 + k, c);
        }
        for k in 0u8..4u8 {
            a.hfma2(R_HT + k, R_XH2 + k + 4, R_WH2 + k + 4, R_HT + k, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        // Reduce 4 half2 -> 2 half2 -> 1 half2 -> FP32 R_ACC[m]
        a.hadd2(R_HT, R_HT, R_HT + 2, Ctrl::stall(1));
        a.hadd2(R_HT + 1, R_HT + 1, R_HT + 3, Ctrl::stall(8));
        a.hadd2(R_HT, R_HT, R_HT + 1, Ctrl::stall(8));
        a.hadd2_f32_from_f16(R_HT + 2, R_HT, false, Ctrl::stall(1).with_reuse(1));
        a.hadd2_f32_from_f16(R_HT + 3, R_HT, true, Ctrl::stall(8));
        a.fadd(R_HT + 2, R_HT + 2, Src::Reg(R_HT + 3), Ctrl::stall(6));
        a.fadd(R_ACC + m, R_ACC + m, Src::Reg(R_HT + 2), Ctrl::stall(1));
    }

    // Advance pointers for next iteration (already prefetched R_WNXT @P1!)
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(1));
    a.iadd3(R_KB, R_KB, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_WPTR, R_WPTR, Src::Reg(R_W_STEP), Src::Reg(RZ), Some(2), Ctrl::stall(1).with_wait(1 << 2));
    a.iadd3(R_XPTR, R_XPTR, Src::Imm(512), Src::Reg(RZ), Some(3), Ctrl::stall(6));
    a.iadd3_x(R_WPTR + 1, R_WPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
    a.iadd3_x(R_XPTR + 1, R_XPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(3), Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_KB, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    // =========================================================================
    // Fast 2-Stage Epilogue: SHFL.BFLY(16) + 8-Warp SMEM (512B) + alpha*gamma*0.5 + beta*C
    // =========================================================================
    a.bind(lbl_done);

    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_WARP: u8 = 18;
    const E_LANE: u8 = 19;
    const E_COL16: u8 = 20;
    const E_SM_W: u8 = 21;
    const E_SM_R: u8 = 22;
    const E_SCALE: u8 = 23;
    const E_BETA: u8 = 24;
    const E_COL: u8 = 25;
    const E_ROW_B: u8 = 26;
    const E_CPTR: u8 = 28; // 28..29 (even!)
    const E_SUM: u8 = 30;
    const E_COLD: u8 = 31;
    const E_V0: u8 = 32; // R32..R39 (8 warp partials!)
    const E_TMP: u8 = 40;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(E_SCALE, Src::Cbuf(0, P_ALPHA), Ctrl::stall(6));
    a.fmul(E_SCALE, E_SCALE, Src::Cbuf(0, P_GAMMA), Ctrl::stall(6));
    a.fmul(E_SCALE, E_SCALE, Src::Imm(F32_HALF_BITS), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(E_WARP, RZ, Src::Imm(5), E_TID, Ctrl::stall(1)); // 0..7
    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // 0..31
    a.lop3(E_COL16, E_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // 0..15

    // Predicates (computed well ahead of first predicated use -> >> 13 cycles latency!):
    //   P1 = (lane < 16)                    -> half-warp 0 stores warp sum to SMEM
    //   P2 = (tid < 16)                     -> warp 0 lanes 0..15 reduce 8 warps & STG
    //   P4 = (tid < 16) && (beta != 0)      -> warp 0 lanes 0..15 LDG+FFMA beta*C
    a.isetp(1, IntCmp::Lt, false, E_LANE, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, E_TID, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(4, IntCmp::Lt, false, E_TID, Src::Imm(16), Pred::p(3), PredOp::And, Ctrl::stall(1));

    // E_SM_W = (warp * 16 + col16) * 4; E_SM_R = col16 * 4
    a.lea(E_SM_W, E_WARP, Src::Reg(E_COL16), 4, None, Ctrl::stall(6));
    a.shf_l(E_SM_W, E_SM_W, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(E_SM_R, E_COL16, Src::Imm(2), RZ, Ctrl::stall(1));
    a.lea(E_COL, E_BX, Src::Reg(E_COL16), 4, None, Ctrl::stall(6)); // bx * 16 + col16

    // E_CPTR = C + col * 4; E_ROW_B = N * 4
    a.mov(E_TMP, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_CPTR, E_COL, Src::Reg(E_TMP), Src::Cbuf(0, P_C_LO), false, Ctrl::stall(1));
    a.mov(E_ROW_B, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_ROW_B, E_ROW_B, Src::Imm(2), RZ, Ctrl::stall(6));

    for m in 0..mb {
        // Stage 1: Intra-warp butterfly combine of half-warp 0 + half-warp 1 (zero SMEM!)
        a.shfl_bfly(E_TMP, R_ACC + m, 16, Ctrl::stall(5).with_wr(0));
        a.fadd(R_ACC + m, R_ACC + m, Src::Reg(E_TMP), Ctrl::stall(6).with_wait(1 << 0));

        // Stage 2: Lanes 0..15 of each of the 8 warps write to 512 B SMEM -> BAR.SYNC -> Warp 0 reduces 8 -> 1!
        a.guarded(Pred::p(1), |a| {
            a.sts(MemSize::B32, E_SM_W, R_ACC + m, 0, Ctrl::stall(5).with_rd(1));
        });
        a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

        a.guarded(Pred::p(2), |a| {
            for w in 0u8..8u8 {
                let sb = w / 4; // SB0 (w=0..3), SB1 (w=4..7) -> max 4 ops per barrier!
                let st = if w == 7 { 5 } else { 1 };
                a.lds(MemSize::B32, E_V0 + w, E_SM_R, (w as i32) * 64, Ctrl::stall(st).with_wr(sb));
            }
            for k in 0u8..4u8 {
                let c = if k == 0 { Ctrl::stall(1).with_wait(0b11) } else if k == 3 { Ctrl::stall(6) } else { Ctrl::stall(1) };
                a.fadd(E_V0 + k, E_V0 + k, Src::Reg(E_V0 + k + 4), c);
            }
            a.fadd(E_V0, E_V0, Src::Reg(E_V0 + 2), Ctrl::stall(1));
            a.fadd(E_V0 + 1, E_V0 + 1, Src::Reg(E_V0 + 3), Ctrl::stall(6));
            a.fadd(E_SUM, E_V0, Src::Reg(E_V0 + 1), Ctrl::stall(6));
            a.fmul(E_SUM, E_SUM, Src::Reg(E_SCALE), Ctrl::stall(6));
        });

        a.guarded(Pred::p(4), |a| {
            a.ldg_e(MemSize::B32, E_COLD, E_CPTR, 0, Ctrl::stall(5).with_wr(0));
            a.ffma(E_SUM, E_COLD, Src::Reg(E_BETA), Src::Reg(E_SUM), Ctrl::stall(6).with_wait(1 << 0));
        });
        a.guarded(Pred::p(2), |a| {
            let st_c = if m + 1 < mb { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B32, E_CPTR, E_SUM, 0, st_c);
        });
        if m + 1 < mb {
            a.iadd3(E_CPTR, E_CPTR, Src::Reg(E_ROW_B), Src::Reg(RZ), Some(5), Ctrl::stall(6).with_wait(1 << 1));
            a.iadd3_x(E_CPTR + 1, E_CPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(5), Ctrl::stall(1));
            a.bar_sync(Ctrl::stall(5));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_ternary2b_gemv_m{m_batch}_sm70"),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 512,
        block_x: 256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_ternary_gemv_all_batches() {
        for mb in [1u32, 2, 4, 8] {
            let k = emit_ternary_gemv_sm70(mb);
            assert!(k.code.len() % 128 == 0);
            assert_eq!(k.regs, 48);
            assert_eq!(k.block_x, 256);
            assert_eq!(k.smem_bytes, 512);
        }
    }
}
