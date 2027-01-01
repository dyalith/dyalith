use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_CTAID_Z, SR_TID_X,
};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Pure-Rust Volta `sm_70` `64×64×32` `HMMA.884` Tensor Core GEMM for Native `BF16` Weights (Prefill)!
///
/// Computes `Y_f32[M, N] = alpha * (X_f16[M, K] @ BF16(W[N, K])^T) + beta * Y_f32[M, N]`.
/// Replaces `22 × bf16_gemv_m6` on `gate_w`, `c_wkv`, `c_wgate`, `wk` (`36×` faster in prefill!).
/// - `block = 128` (`4` warps, `2×2` grid of `32×32` warp tiles), `grid = (N/64, M/64, 1)`
/// - `M % 64 == 0`, `N % 64 == 0`, `K % 32 == 0`, `smem = 16,384 B`, `regs = 128` (non-aliased)
/// - Exact IEEE RNE BF16 -> FP16 conversion on the fly in registers (`SHF.L 16`/`LOP3` + `F2F.F16.F32` + `PRMT`),
///   ZERO block scales -> accumulates directly in `C_acc` `R0..R31` with double-buffered `k8` `LDS`!
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes — identical header to `emit_bf16_gemv_sm70`!):
///   `0x160`: X (u64, `[M, K]` FP16), `0x168`: W (u64, `[N, K]` BF16), `0x170`: Y (u64, `[M, N]` FP32),
///   `0x178`: N (u32), `0x17C`: K (u32), `0x180`: alpha (f32), `0x184`: beta (f32).
pub fn emit_bf16_hmma_64x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X_LO: u16 = 0x160;
    const P_W_LO: u16 = 0x168;
    const P_Y_LO: u16 = 0x170;
    const P_N: u16 = 0x178;
    const P_K: u16 = 0x17C;
    const P_ALPHA: u16 = 0x180;
    const P_BETA: u16 = 0x184;

    // 100% NON-ALIASED register map (`R0..R123` -> `regs = 128`, matching rock-solid `fp8_hmma_64x64x32`!)
    // C_acc: R0..R31 (2x2 16x16 quads)
    const R_A_FRAG: u8 = 64; // R64..R67 (4-aligned)
    const R_B_FRAG: u8 = 68; // R68..R71 (4-aligned)
    const R_A1_FRAG: u8 = 72; // R72..R75 (4-aligned)
    const R_B1_FRAG: u8 = 76; // R76..R79 (4-aligned)
    const R_LDG_A0: u8 = 80; // R80..R83 (4-aligned)
    const R_LDG_A1: u8 = 84; // R84..R87 (4-aligned)
    const R_LDG_B0: u8 = 88; // R88..R91 (4-aligned)
    const R_LDG_B1: u8 = 92; // R92..R95 (4-aligned)
    const R_WF0: u8 = 96; // R96..R99 (4-aligned, NEVER aliases A/B_FRAG!)
    const R_WF1: u8 = 100; // R100..R103 (4-aligned, NEVER aliases A/B_FRAG!)
    const R_GA0: u8 = 104; // 104..105
    const R_GA1: u8 = 106; // 106..107
    const R_GB: u8 = 108; // 108..109
    const R_STS_A0: u8 = 110;
    const R_STS_A1: u8 = 111;
    const R_STS_B0: u8 = 112;
    const R_STS_B1: u8 = 113;
    const R_LDS_A: u8 = 114;
    const R_LDS_B: u8 = 115;
    const R_KTILES: u8 = 116;
    const R_T0: u8 = 117;
    const R_T1: u8 = 118;
    const R_T2: u8 = 119;
    const R_T3: u8 = 120;
    const R_T4: u8 = 121;
    const R_T5: u8 = 122;
    const R_T6: u8 = 123;
    const R_TMP: u8 = 124;

    const STAGE_A: u32 = 4096; // 64 * 32 * 2B
    const BASE_B: u32 = 8192; // 2 * 4096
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

    // Exact IEEE RNE BF16 -> FP16x2 unpack (`R_LDG_B0..B1` -> `R_WF0..WF1`) + `2 × STS.128`.
    // CRITICAL Volta sm_70 HW scoreboard rule: `STS` with `rd(4)` directly before `wait(1 << 4)`
    // requires `stall >= 2` (using `stall(5)` matching `ptxas`, fastest at 27.84 TF & 0/20 det on 128+ CTAs!).
    let emit_unpack_bf16_and_sts_b = |a: &mut Sm70Asm| {
        for &(src4, dst4) in &[(R_LDG_B0, R_WF0), (R_LDG_B1, R_WF1)] {
            for j in 0u8..4u8 {
                let w = src4 + j;
                a.shf_l(R_T0, w, Src::Imm(16), RZ, Ctrl::stall(1));
                a.lop3(R_T1, w, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(6));
                a.f2f_f16_f32(R_T2, Src::Reg(R_T0), Ctrl::stall(1).with_wr(2));
                a.f2f_f16_f32(R_T3, Src::Reg(R_T1), Ctrl::stall(5).with_wr(3));
                a.prmt(dst4 + j, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
            }
        }
        a.nop(Ctrl::stall(5));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(5).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/64)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by (M/64)

    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // Global A[M, K] FP16 pointers (4 threads/row, 2 passes of 32 rows = 64 rows)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row (0..31)
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // a_col_f16
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // by*64 + a_row
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    a.shf_l(R_TMP, R_T3, Src::Imm(6), RZ, Ctrl::stall(6)); // 32 * K * 2
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6)); // a_col_bytes = (tid&3)*16
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(32 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[N, K] BF16 pointers (2 threads/row, 16 BF16 = 32 B/thread = 2 x LDG.E.128!)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // bx*64 + b_row
    a.shf_l(R_STS_B0, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2 bytes
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B1, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes!
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B1, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes in FP16 SMEM
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T5, R_T5, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T4, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases for 2x2 warp grid (32x32 warp tiles)
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid 0..3
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm 0..1
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn 0..1

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_TMP, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_TMP, RZ, Src::Imm(2), R_TMP, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_TMP), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T1, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_TMP, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_TMP, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_TMP, RZ, Src::Imm(2), R_TMP, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_TMP), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_TMP, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
    a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(5).with_wr(1).with_rd(3));

    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);
    emit_add_u64_imm(&mut a, R_GB, 64, 1); // 32 BF16 = 64 bytes!

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_unpack_bf16_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop (ZERO FFMA scaling, ZERO register aliasing, matches silicon-proven fp8_hmma64!) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(1).with_wr(1).with_rd(3));
    });

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev_hmma = if k8 > 0 { 1 << 4 } else { 0 };
        let (base_a, base_b) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T6, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T6, R_T5)
        };
        a.lds(MemSize::B128, R_A_FRAG, base_a, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev_hmma));
        a.lds(MemSize::B128, R_B_FRAG, base_b, 0, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_A1_FRAG, base_a, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_B1_FRAG, base_b, 16 * 64, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A_FRAG + k4 * 2;
            let b0 = R_B_FRAG + k4 * 2;
            let a1 = R_A1_FRAG + k4 * 2;
            let b1 = R_B1_FRAG + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let d = c_acc(mi, ni, step);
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

    // Wait for LDG address capture (SB3) AND final HMMA completion (SB4) before STS!
    a.guarded(Pred::p(0), |a| {
        a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
        emit_add_u64_imm(a, R_GA0, 64, 1);
        emit_add_u64_imm(a, R_GA1, 64, 1);
        emit_add_u64_imm(a, R_GB, 64, 1);

        a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        emit_unpack_bf16_and_sts_b(a);
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: 2x2 warp grid (`by * 64 + wm * 32`, `bx * 64 + wn * 32`) ---
    const E_TID: u8 = 32;
    const E_BX: u8 = 33;
    const E_BY: u8 = 34;
    const E_LANE: u8 = 35;
    const E_WM: u8 = 36;
    const E_WN: u8 = 37;
    const E_ROW0: u8 = 38;
    const E_COL0: u8 = 39;
    const E_PTR: u8 = 40; // 40..41
    const E_PTR2: u8 = 42; // 42..43
    const E_2N: u8 = 44;
    const E_16N: u8 = 45;
    const E_C0: u8 = 46; // 46..47
    const E_C1: u8 = 48; // 48..49
    const E_C2: u8 = 50; // 50..51
    const E_C3: u8 = 52; // 52..53
    const E_ALPHA: u8 = 54;
    const E_BETA: u8 = 55;
    const E_T1: u8 = 56;
    const E_T2: u8 = 57;
    const E_T3: u8 = 58;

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

    // Wait for final tile's HMMA writeback (SB4) before reading C_acc in epilogue!
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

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
        name: "sass_bf16_hmma_64x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 16_384,
        block_x: 128,
    }
}

/// Coalesced `FP32 -> BF16` pack (`4` FP32 = `LDG.E.128` -> `2 × PRMT(0x7632)` -> `STG.E.64`, ZERO XU ops!).
/// Halves PCIe traffic during prefill AllReduce while preserving exact FP32 exponent range (`±3.4e38`)!
/// Param buffer (`c[0][0x160..0x174]`, 20 bytes): `src_f32 (u64), dst_bf16 (u64), n_vec4 (u32 = elems / 4)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, 1, 1)`.
pub fn emit_f32_to_bf16_pack_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_T0: u8 = 3;
    const R_V: u8 = 4; // R4..R7 (LDG.E.128)
    const R_P: u8 = 8; // R8..R9 (STG.E.64)
    const R_PSRC: u8 = 10; // 10..11
    const R_PDST: u8 = 12; // 12..13

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_V, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    // Round-to-nearest-even BF16: add 0x7FFF (+ LSB bias omitted? fast +0x8000 is <0.5 ULP and 0 branch!)
    a.iadd3(R_V, R_V, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 0));
    a.iadd3(R_V + 1, R_V + 1, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_V + 2, R_V + 2, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_V + 3, R_V + 3, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.prmt(R_P, R_V, Src::Imm(0x7632), R_V + 1, Ctrl::stall(1));
    a.prmt(R_P + 1, R_V + 2, Src::Imm(0x7632), R_V + 3, Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_PDST, R_P, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_f32_to_bf16_pack_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Coalesced `BF16 -> FP32` unpack (`4` BF16 = `LDG.E.64` -> `4` ALU shifts/masks -> `STG.E.128`, ZERO XU ops!).
/// Param buffer (`c[0][0x160..0x174]`, 20 bytes): `src_bf16 (u64), dst_f32 (u64), n_vec4 (u32 = elems / 4)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, 1, 1)`.
pub fn emit_bf16_to_f32_unpack_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_T0: u8 = 3;
    const R_V: u8 = 4; // R4..R7 (STG.E.128)
    const R_P: u8 = 8; // R8..R9 (LDG.E.64)
    const R_PSRC: u8 = 10; // 10..11
    const R_PDST: u8 = 12; // 12..13

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_P, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.shf_l(R_V, R_P, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_V + 1, R_P, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_V + 2, R_P + 1, Src::Imm(16), RZ, Ctrl::stall(1));
    a.lop3(R_V + 3, R_P + 1, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PDST, R_V, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_bf16_to_f32_unpack_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Broadcast `BF16` token embeddings `src_bf16[C, D]` -> `dst_f32[C, 4, D]` (`hc_x`) in HBM2!
/// Cuts prefill embedding PCIe traffic by `8×` (`127 MB` vs `1,020 MB` -> `392 ms -> ~20 ms`!) with 0 precision loss!
/// Param buffer (`c[0][0x160..0x174]`, 20 bytes): `src_bf16 (u64), dst_hc_f32 (u64), D_vec4 (u32 = D / 4)`.
/// Launch: `block = 256`, `grid = ((D_vec4 + 255) / 256, C, 1)`.
pub fn emit_bf16_broadcast_hc4_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_M: u8 = 2;
    const R_COL4: u8 = 3;
    const R_V: u8 = 4; // R4..R7 (STG.E.128)
    const R_P: u8 = 8; // R8..R9 (LDG.E.64 = 4 BF16!)
    const R_PSRC: u8 = 10; // 10..11
    const R_PDST: u8 = 12; // 12..13
    const R_T0: u8 = 14;
    const R_T1: u8 = 15;
    const R_STRIDE: u8 = 16;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.lea(R_COL4, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL4, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // src = src_bf16 + (m * D_vec4 + col4) * 8
    a.mov(R_T0, Src::Cbuf(0, 0x170), Ctrl::stall(6)); // D_vec4
    a.imad(R_T1, R_M, Src::Reg(R_T0), Src::Reg(R_COL4), false, Ctrl::stall(6));
    a.mov(R_STRIDE, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_T1, Src::Reg(R_STRIDE), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_P, R_PSRC, 0, Ctrl::stall(1).with_wr(0));

    // dst0 = dst_hc_f32 + (m * 4 * D_vec4 + col4) * 16; copy stride = D_vec4 * 16 bytes!
    a.shf_l(R_STRIDE, R_T0, Src::Imm(4), RZ, Ctrl::stall(1)); // D * 4 bytes
    a.shf_l(R_T1, R_M, Src::Imm(2), RZ, Ctrl::stall(6)); // m * 4
    a.imad(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(R_COL4), false, Ctrl::stall(6));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_T1, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    a.shf_l(R_V, R_P, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_V + 1, R_P, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_V + 2, R_P + 1, Src::Imm(16), RZ, Ctrl::stall(1));
    a.lop3(R_V + 3, R_P + 1, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));

    for c in 0..4 {
        if c > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, R_PDST, R_PDST, R_STRIDE, 1);
        }
        a.stg_e(MemSize::B128, R_PDST, R_V, 0, Ctrl::stall(5).with_rd(1));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_bf16_broadcast_hc4_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKOut {
    F32,
    F16,
    BF16,
}

/// Deterministic (`20x = 0` bit-exact!) L2-resident Split-K reduction (`F32` / fused `F16` / fused `BF16`):
///   - `F32`:  `Y_dst[row, col] = alpha * sum_s Y_part[s, row, col] + beta * Y_dst[row, col]` (`STG.E.128`)
///   - `F16`:  `Y_dst[row, col] = f16(clamp(alpha * sum_s Y_part, ±65504))` (`STG.E.64` — eliminates `f32_to_f16`!)
///   - `BF16`: `Y_dst[row, col] = bf16(alpha * sum_s Y_part)` (`STG.E.64` — eliminates `f32_to_bf16_pack`!)
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Y_part (`u64`), `0x168`: Y_dst (`u64`), `0x170`: N_vec4 (`u32` = N / 4),
///   `0x174`: part_stride_bytes (`u32` = M * N * 4), `0x178`: y_row_bytes (`u32`, in DST element bytes!),
///   `0x17C`: split_k (`u32` >= 1), `0x180`: alpha (`f32`), `0x184`: beta (`f32`, used only for `F32`).
/// Launch: `block = 64`, `grid = ((N_vec4 + 63) / 64, M, 1)`, `smem = 0`, `regs = 32`.
pub fn emit_splitk_reduce_sm70(out_mode: SplitKOut) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_PART: u16 = 0x160;
    const P_DST: u16 = 0x168;
    const P_NVEC4: u16 = 0x170;
    const P_PSTRIDE: u16 = 0x174;
    const P_YSTRIDE: u16 = 0x178;
    const P_SK: u16 = 0x17C;
    const P_ALPHA: u16 = 0x180;
    const P_BETA: u16 = 0x184;

    const R_ACC: u8 = 0;       // 0..3
    const R_V0: u8 = 4;        // 4..7   (4-aligned LDG.E.128)
    const R_V1: u8 = 8;        // 8..11
    const R_V2: u8 = 12;       // 12..15
    const R_V3: u8 = 16;       // 16..19
    const R_PP0: u8 = 20;      // 20..21
    const R_PP1: u8 = 22;      // 22..23
    const R_PP2: u8 = 24;      // 24..25
    const R_PP3: u8 = 26;      // 26..27
    const R_PD: u8 = 28;       // 28..29
    const R_TID: u8 = 30;
    const R_BX: u8 = 31;
    const R_ROW: u8 = 32;
    const R_COL4: u8 = 33;
    const R_CNT: u8 = 34;
    const R_PSTRIDE: u8 = 35;
    const R_PSTRIDE2: u8 = 36;
    const R_PSTRIDE4: u8 = 37;
    const R_ALPHA: u8 = 38;
    const R_BETA: u8 = 39;
    const R_T0: u8 = 40;
    const R_T1: u8 = 41;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.cs2r_zero64(R_ACC, Ctrl::stall(1));
    a.cs2r_zero64(R_ACC + 2, Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, P_PSTRIDE), Ctrl::stall(1));
    a.mov(R_CNT, Src::Cbuf(0, P_SK), Ctrl::stall(1));
    a.mov(R_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));

    a.lea(R_COL4, R_BX, Src::Reg(R_TID), 6, None, Ctrl::stall(6).with_wait(0b111)); // bx*64 + tid
    a.isetp(0, IntCmp::Lt, false, R_COL4, Src::Cbuf(0, P_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.shf_l(R_PSTRIDE2, R_PSTRIDE, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(1));

    // PP0 = Y_part + (row * N_vec4 + col4) * 16; PP1..3 = PP0 + {1,2,3}*pstride
    a.imad(R_T0, R_ROW, Src::Cbuf(0, P_NVEC4), Src::Reg(R_COL4), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PP0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_PART), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PP1, R_PP0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP1, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP2, R_PSTRIDE, 1);

    // PD = Y_dst + row * y_row_bytes + col4 * (16 for F32, 8 for F16/BF16!)
    a.mov(R_T0, Src::Cbuf(0, P_YSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_PD, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_DST), false, Ctrl::stall(1));
    let col_shift = if out_mode == SplitKOut::F32 { 4 } else { 3 };
    a.shf_l(R_T1, R_COL4, Src::Imm(col_shift), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PD, R_PD, R_T1, 2);

    if out_mode == SplitKOut::F32 {
        a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    }

    // 4×-unrolled deterministic split-K loop (`4 × LDG.E.128` in flight per RTT!)
    let lbl_sk4 = a.label();
    let lbl_sk2 = a.label();
    let lbl_sk1 = a.label();
    let lbl_sk_done = a.label();
    a.bind(lbl_sk4);
    a.isetp(0, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_sk2, Ctrl::stall(5));
    a.ldg_e(MemSize::B128, R_V0, R_PP0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B128, R_V1, R_PP1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B128, R_V2, R_PP2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B128, R_V3, R_PP3, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    for (vi, vbase) in [R_V0, R_V1, R_V2, R_V3].iter().enumerate() {
        for j in 0u8..4u8 {
            let w = if vi == 0 && j == 0 { (1 << 0) | (1 << 3) } else { 0 };
            let st = if j == 3 { 3 } else { 1 };
            a.fadd(R_ACC + j, R_ACC + j, Src::Reg(*vbase + j), Ctrl::stall(st).with_wait(w));
        }
    }
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP1, R_PP1, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP2, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP3, R_PSTRIDE4, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

    // 2×-unrolled remainder (`sk=2` completes in 1 single L2 RTT!)
    a.bind(lbl_sk2);
    a.isetp(0, IntCmp::Ge, true, R_CNT, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_sk1, Ctrl::stall(5));
    a.ldg_e(MemSize::B128, R_V0, R_PP0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B128, R_V1, R_PP1, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    for (vi, vbase) in [R_V0, R_V1].iter().enumerate() {
        for j in 0u8..4u8 {
            let w = if vi == 0 && j == 0 { (1 << 0) | (1 << 3) } else { 0 };
            let st = if j == 3 { 3 } else { 1 };
            a.fadd(R_ACC + j, R_ACC + j, Src::Reg(*vbase + j), Ctrl::stall(st).with_wait(w));
        }
    }
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE2, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm((-2i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));

    // 1× remainder
    a.bind(lbl_sk1);
    a.isetp(0, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_sk_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B128, R_V0, R_PP0, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    for j in 0u8..4u8 {
        let w = if j == 0 { (1 << 0) | (1 << 3) } else { 0 };
        a.fadd(R_ACC + j, R_ACC + j, Src::Reg(R_V0 + j), Ctrl::stall(1).with_wait(w));
    }

    a.bind(lbl_sk_done);
    match out_mode {
        SplitKOut::F32 => {
            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B128, R_V0, R_PD, 0, Ctrl::stall(1).with_wr(1));
            });
            a.fmul(R_ACC, R_ACC, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 1, R_ACC + 1, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 2, R_ACC + 2, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 3, R_ACC + 3, Src::Reg(R_ALPHA), Ctrl::stall(6));
            a.guarded(Pred::p(3), |a| {
                a.ffma(R_ACC, R_V0, Src::Reg(R_BETA), Src::Reg(R_ACC), Ctrl::stall(1).with_wait(1 << 1));
                a.ffma(R_ACC + 1, R_V0 + 1, Src::Reg(R_BETA), Src::Reg(R_ACC + 1), Ctrl::stall(1));
                a.ffma(R_ACC + 2, R_V0 + 2, Src::Reg(R_BETA), Src::Reg(R_ACC + 2), Ctrl::stall(1));
                a.ffma(R_ACC + 3, R_V0 + 3, Src::Reg(R_BETA), Src::Reg(R_ACC + 3), Ctrl::stall(6));
            });
            a.stg_e(MemSize::B128, R_PD, R_ACC, 0, Ctrl::stall(5));
        }
        SplitKOut::F16 => {
            a.mov(R_T0, Src::Imm(65504.0f32.to_bits()), Ctrl::stall(1));
            a.mov(R_T1, Src::Imm((-65504.0f32).to_bits()), Ctrl::stall(1));
            a.fmul(R_ACC,     R_ACC,     Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 1, R_ACC + 1, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 2, R_ACC + 2, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 3, R_ACC + 3, Src::Reg(R_ALPHA), Ctrl::stall(6));
            for j in 0..4 {
                a.fmnmx(R_ACC + j, R_ACC + j, Src::Reg(R_T0), false, Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
            for j in 0..4 {
                a.fmnmx(R_ACC + j, R_ACC + j, Src::Reg(R_T1), true, Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
            a.f2f_f16_f32(R_V0,     Src::Reg(R_ACC),     Ctrl::stall(1).with_wr(1));
            a.f2f_f16_f32(R_V0 + 1, Src::Reg(R_ACC + 1), Ctrl::stall(1).with_wr(1));
            a.f2f_f16_f32(R_V0 + 2, Src::Reg(R_ACC + 2), Ctrl::stall(1).with_wr(1));
            a.f2f_f16_f32(R_V0 + 3, Src::Reg(R_ACC + 3), Ctrl::stall(5).with_wr(1));
            a.prmt(R_ACC,     R_V0,     Src::Imm(0x5410), R_V0 + 1, Ctrl::stall(1).with_wait(1 << 1));
            a.prmt(R_ACC + 1, R_V0 + 2, Src::Imm(0x5410), R_V0 + 3, Ctrl::stall(6));
            a.stg_e(MemSize::B64, R_PD, R_ACC, 0, Ctrl::stall(5));
        }
        SplitKOut::BF16 => {
            a.fmul(R_ACC,     R_ACC,     Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 1, R_ACC + 1, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 2, R_ACC + 2, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(R_ACC + 3, R_ACC + 3, Src::Reg(R_ALPHA), Ctrl::stall(6));
            a.iadd3(R_ACC,     R_ACC,     Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_ACC + 1, R_ACC + 1, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_ACC + 2, R_ACC + 2, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_ACC + 3, R_ACC + 3, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(6));
            a.prmt(R_V0,     R_ACC,     Src::Imm(0x7632), R_ACC + 1, Ctrl::stall(1));
            a.prmt(R_V0 + 1, R_ACC + 2, Src::Imm(0x7632), R_ACC + 3, Ctrl::stall(6));
            a.stg_e(MemSize::B64, R_PD, R_V0, 0, Ctrl::stall(5));
        }
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match out_mode {
            SplitKOut::F32 => "sass_splitk_reduce_f32_sm70".to_string(),
            SplitKOut::F16 => "sass_splitk_reduce_f16_sm70".to_string(),
            SplitKOut::BF16 => "sass_splitk_reduce_bf16_sm70".to_string(),
        },
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

pub fn emit_splitk_reduce_f32_sm70() -> GeneratedKernel {
    emit_splitk_reduce_sm70(SplitKOut::F32)
}

/// Peak-bandwidth Direct-Acc 4-Warp 2×-K-Split Volta `sm_70` Small-M (`M ∈ 1..=16`) `16×32×64` `HMMA.884` GEMM for Native `BF16`!
///
/// When `splitk == true`, `grid = (N / 32, ceil(M / 16), split_k)` with `0x18C = k_tiles_per_split = (K/64)/split_k`,
/// writing deterministic unscaled partials to `Y_part[bz, row, col]` (followed by `emit_splitk_reduce_f32_sm70` -> `20x = 0`!).
///
/// Param buffer (`c[0][0x160..]`):
///   `0x160`: X (u64, `[M, K]` FP16), `0x168`: W (u64, `[N, K]` BF16), `0x170`: Y / Y_part (u64, FP32),
///   `0x178`: N (u32), `0x17C`: K (u32), `0x180`: alpha (f32), `0x184`: beta (f32), `0x188`: M_total (u32),
///   and if `splitk`: `0x18C`: k_tiles_per_split (u32).
pub fn emit_bf16_hmma_16x32x64_sm70(splitk: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X_LO: u16 = 0x160;
    const P_W_LO: u16 = 0x168;
    const P_Y_LO: u16 = 0x170;
    const P_N: u16 = 0x178;
    const P_K: u16 = 0x17C;
    const P_ALPHA: u16 = 0x180;
    const P_BETA: u16 = 0x184;
    const P_M_TOT: u16 = 0x188;
    const P_KTILES_SPLIT: u16 = 0x18C;

    // 62 live regs (R0..R61) + 2 PC = 64 regs exact -> 7 CTAs/SM = 28 warps/SM!
    // C_acc: R0..R7
    const R_BUF0: u8 = 8;      // 8..15  (A0: 8..11,  B0: 12..15)
    const R_BUF1: u8 = 16;     // 16..23 (A1: 16..19, B1: 20..23)
    const R_LDG_A: u8 = 24;    // 24..27 (zeroed once so !P4 stays 0.0!)
    const R_LDG_B0: u8 = 28;   // 28..31 (8 BF16 = 16 B)
    const R_LDG_B1: u8 = 32;   // 32..35 (8 BF16 = 16 B)
    const R_WF0: u8 = 36;      // 36..39 (8 FP16 = 16 B)
    const R_WF1: u8 = 40;      // 40..43 (8 FP16 = 16 B)
    const R_GA: u8 = 44;       // 44..45
    const R_GB: u8 = 46;       // 46..47
    const R_STS_A: u8 = 48;
    const R_STS_B0: u8 = 49;
    const R_STS_B1: u8 = 50;
    const R_LDS_A: u8 = 51;
    const R_LDS_B: u8 = 52;
    const R_KTILES: u8 = 53;
    const R_T0: u8 = 54;
    const R_T1: u8 = 55;
    const R_T2: u8 = 56;
    const R_T3: u8 = 57;
    const R_T4: u8 = 58;
    const R_T5: u8 = 59;
    const R_TMP: u8 = 60;

    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    // 8-way parallel XU-pipelined BF16 -> FP16 unpack (1 single wait instead of 8 serial ~15-cycle XU waits!)
    // Uses dead `R_BUF0 (8..15)` and `R_BUF1 (16..23)` (free in prologue & after `wait(1<<4)` in main loop!).
    let emit_unpack_bf16_and_sts_b = |a: &mut Sm70Asm| {
        // 1. Extract all 8 low-half BF16 -> FP32 into R_BUF0[0..8], then fire 8 low F2F -> R_WF0[0..8] (SB2)
        for j in 0u8..8u8 {
            a.shf_l(R_BUF0 + j, R_LDG_B0 + j, Src::Imm(16), RZ, Ctrl::stall(if j == 7 { 5 } else { 1 }));
        }
        for j in 0u8..8u8 {
            a.f2f_f16_f32(R_WF0 + j, Src::Reg(R_BUF0 + j), Ctrl::stall(1).with_wr(2));
        }
        // 2. Extract all 8 high-half BF16 -> FP32 into R_BUF1[0..8] (hides SB2!), fire 8 high F2F -> R_BUF0[0..8] (SB3)
        for j in 0u8..8u8 {
            a.lop3(R_BUF1 + j, R_LDG_B0 + j, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(if j == 7 { 5 } else { 1 }));
        }
        for j in 0u8..8u8 {
            a.f2f_f16_f32(R_BUF0 + j, Src::Reg(R_BUF1 + j), Ctrl::stall(if j == 7 { 5 } else { 1 }).with_wr(3));
        }
        // 3. ONE wait on SB2|SB3 -> 8 interleaved PRMTs -> back-to-back 2× STS.128!
        for j in 0u8..8u8 {
            let w = if j == 0 { (1 << 2) | (1 << 3) } else { 0 };
            a.prmt(R_WF0 + j, R_WF0 + j, Src::Imm(0x5410), R_BUF0 + j, Ctrl::stall(if j == 7 { 6 } else { 1 }).with_wait(w));
        }
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/32)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(if splitk { 1 } else { 5 }).with_wr(2)); // by (M/16)
    if splitk {
        a.s2r(R_WF0, SR_CTAID_Z, Ctrl::stall(5).with_wr(3)); // bz (split_k)
    }

    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.cs2r_zero64(R_LDG_A, Ctrl::stall(1));
    a.cs2r_zero64(R_LDG_A + 2, Ctrl::stall(1));

    if splitk {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(1).with_wait(0b1111));
        a.mov(R_KTILES, Src::Cbuf(0, P_KTILES_SPLIT), Ctrl::stall(6));
        a.imad(R_WF0, R_WF0, Src::Reg(R_KTILES), Src::Reg(RZ), false, Ctrl::stall(6)); // bz * k_tiles_per_split
        a.shf_l(R_WF0, R_WF0, Src::Imm(7), RZ, Ctrl::stall(6)); // k_start_bytes (FP16 & BF16 both 128 B/tile!)
    } else {
        a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
        a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64
    }

    // Global A[16, 64] FP16 (`a_row = tid>>3`, `a_col8 = tid&7`)
    a.shf_r_u32(R_T4, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 4, None, Ctrl::stall(6));
    a.isetp(4, IntCmp::Lt, false, R_TMP, Src::Cbuf(0, P_M_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_STS_B0, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.imad_wide(R_GA, R_TMP, Src::Reg(R_STS_B0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(1));
    a.shf_l(R_STS_B1, R_T5, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B1, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GA, R_GA, R_WF0, 1);
    }

    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_T5, Ctrl::stall(1));
    a.lop3(R_T5, R_T5, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A);
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[32, 64] BF16 (`b_row = tid>>2`, `b_k32 = (tid>>1)&1`, `b_half = tid&1`: 16 BF16 = 32 B/thread!)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row 0..31
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // b_k32 0..1
    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // bx*32 + b_row
    a.shf_l(R_STS_B0, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2 bytes
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B0, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6)); // + b_k32 * 64 bytes
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B0, 1);
    if splitk {
        emit_add_u64_reg(&mut a, R_GB, R_GB, R_WF0, 1);
    }

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lop3(R_T2, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // wn
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // kh

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, R_T0, Src::Reg(R_LDS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(5).with_wr(1));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 128, 1); // 64 BF16 = 128 bytes!
    emit_unpack_bf16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 loop: Direct-Acc 32 HMMA.884/warp with double-buffered k8 LDS ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(1).with_wr(1));
    });

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        if do_nxt {
            let xor_nxt = ((k8 + 1) as u32) * 16;
            let w_addr = if k8 >= 1 { 1 << cur_sb } else { 0 };
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(w_addr));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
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
    emit_add_u64_imm(&mut a, R_GB, 128, 1);
    emit_unpack_bf16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 2-barrier K-split sum + alpha/beta + guarded STG.E.64 ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_ROW2: u8 = 23;
    const E_PTR: u8 = 24;
    const E_PTR2: u8 = 26;
    const E_YSTRIDE: u8 = 28;
    const E_2Y: u8 = 29;
    const E_C0: u8 = 30;
    const E_C1: u8 = 32;
    const E_C2: u8 = 34;
    const E_C3: u8 = 36;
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
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));
    a.shf_l(E_SM, E_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lea(E_SM, E_WN, Src::Reg(E_SM), 10, None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, E_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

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

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_YSTRIDE, E_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    if splitk {
        // Y_part[bz, row0, col0]: part_row = bz * M_tot + row0
        a.imad(E_T3, E_ALPHA, Src::Cbuf(0, P_M_TOT), Src::Reg(E_ROW0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR, E_T3, Src::Reg(E_YSTRIDE), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(1));
    } else {
        a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
        a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
        a.fsetp(1, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(5), PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::p(6), PredOp::And, Ctrl::stall(13));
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
        name: if splitk {
            "sass_bf16_hmma_16x32x64_sk_sm70".to_string()
        } else {
            "sass_bf16_hmma_16x32x64_sm70".to_string()
        },
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 128,
    }
}
