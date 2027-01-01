use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Hyper-Connections (`hc_mult = 4`) collapse: `Y[m, d] = sum_{c=0..3} pre[m, c] * X[m, c, d]` (FP32).
/// Param buffer (`c[0][0x160..0x17C]`, 28 bytes): `X_ptr, pre_ptr, Y_ptr, D`.
/// Launch: `block = 256`, `grid = (D / 256, M, 1)`.
pub fn emit_hc_pre_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_M: u8 = 2;
    const R_COL: u8 = 3;
    const R_D: u8 = 4;
    const R_D4: u8 = 5;
    const R_PRE: u8 = 8; // 8..11 (LDG.E.128, 4-aligned!)
    const R_P0: u8 = 12; // 12..13 (X[0])
    const R_X0: u8 = 14;
    const R_X1: u8 = 15;
    const R_X2: u8 = 16;
    const R_X3: u8 = 17;
    const R_ACC: u8 = 18;
    const R_T0: u8 = 19;
    const R_T1: u8 = 20;
    const R_PPRE: u8 = 22; // 22..23 (pre[m] — dedicated ptr, never overwritten while LDG in flight!)
    const R_P1: u8 = 24; // 24..25 (X[1])
    const R_P2: u8 = 26; // 26..27 (X[2])
    const R_P3: u8 = 28; // 28..29 (X[3])

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(1).with_wait(0b111));
    a.mov(R_D, Src::Cbuf(0, 0x178), Ctrl::stall(6));
    a.shf_l(R_D4, R_D, Src::Imm(2), RZ, Ctrl::stall(1)); // D * 4 bytes

    // Load pre[m, 0..4] (16 bytes!) using dedicated R_PPRE
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PPRE, R_M, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_PRE, R_PPRE, 0, Ctrl::stall(1).with_wr(0));

    // Compute 4 distinct 64-bit pointers for X[m, 0..3, col] -> issue all 4 LDGs back-to-back with ZERO WAR hazard!
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6)); // m * 4
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_P1, R_P0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_P2, R_P1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_P3, R_P2, R_D4, 1);

    a.ldg_e(MemSize::B32, R_X0, R_P0, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_X1, R_P1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_X2, R_P2, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_X3, R_P3, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_ACC, R_X0, Src::Reg(R_PRE), Ctrl::stall(1).with_wait(0b11));
    a.fmul(R_T0, R_X1, Src::Reg(R_PRE + 1), Ctrl::stall(5));
    a.ffma(R_ACC, R_X2, Src::Reg(R_PRE + 2), Src::Reg(R_ACC), Ctrl::stall(1));
    a.ffma(R_T0, R_X3, Src::Reg(R_PRE + 3), Src::Reg(R_T0), Ctrl::stall(6));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_T0), Ctrl::stall(6));

    // Store Y[m, col]
    a.imad(R_T0, R_M, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_P0, R_ACC, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_pre_f32_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Hyper-Connections (`hc_mult = 4`) expand + Sinkhorn mix:
/// `Out[m, c, d] = post[m, c] * Sub[m, d] + sum_{k=0..3} comb[m, k, c] * Res[m, k, d]` (matching `model.py:hc_post`!).
/// Note: in `model.py`: `comb` is `[m, k, c]` (`sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)`),
/// so output copy `c` takes `comb[m, k, c]` for input residual copy `k`!
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes): `Sub_ptr, Res_ptr, post_ptr, comb_ptr, Out_ptr, D`.
/// Launch: `block = 256`, `grid = (D / 256, M, 1)`.
pub fn emit_hc_post_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_POST: u8 = 0; // R0..R3 (LDG.E.128)
    const R_C0: u8 = 4; // R4..R7 (comb[m, 0, 0..4])
    const R_C1: u8 = 8; // R8..R11 (comb[m, 1, 0..4])
    const R_C2: u8 = 12; // R12..R15 (comb[m, 2, 0..4])
    const R_C3: u8 = 16; // R16..R19 (comb[m, 3, 0..4])
    const R_RES: u8 = 20; // R20..R23 (res[m, 0..4, col])
    const R_SUB: u8 = 24;
    const R_TID: u8 = 25;
    const R_BX: u8 = 26;
    const R_M: u8 = 27;
    const R_COL: u8 = 28;
    const R_D: u8 = 29;
    const R_D4: u8 = 30;
    const R_PTR: u8 = 32; // 32..33 (post / Out)
    const R_Y: u8 = 34; // 34..37
    const R_T0: u8 = 38;
    const R_T1: u8 = 39;
    const R_PCOMB: u8 = 40; // 40..41
    const R_PSUB: u8 = 42; // 42..43
    const R_PR0: u8 = 44; // 44..45 (Res[0])
    const R_PR1: u8 = 46; // 46..47 (Res[1])
    const R_PR2: u8 = 48; // 48..49 (Res[2])
    const R_PR3: u8 = 50; // 50..51 (Res[3])

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(1).with_wait(0b111));
    a.mov(R_D, Src::Cbuf(0, 0x188), Ctrl::stall(6));
    a.shf_l(R_D4, R_D, Src::Imm(2), RZ, Ctrl::stall(1));

    // Load post[m, 0..4] (16 B) and comb[m, 0..4, 0..4] (64 B = 4 x LDG.E.128!) using dedicated pointers!
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_M, Src::Reg(R_T0), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_POST, R_PTR, 0, Ctrl::stall(1).with_wr(0));

    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PCOMB, R_M, Src::Reg(R_T0), Src::Cbuf(0, 0x178), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_C0, R_PCOMB, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C1, R_PCOMB, 16, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C2, R_PCOMB, 32, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C3, R_PCOMB, 48, Ctrl::stall(1).with_wr(0));

    // Load Sub[m, col]
    a.imad(R_T0, R_M, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PSUB, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_SUB, R_PSUB, 0, Ctrl::stall(1).with_wr(1));

    // Load Res[m, 0..4, col] using 4 dedicated 64-bit pointers (ZERO address-reg WAR hazard!)
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PR0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PR1, R_PR0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR2, R_PR1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR3, R_PR2, R_D4, 1);
    a.ldg_e(MemSize::B32, R_RES, R_PR0, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_RES + 1, R_PR1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_RES + 2, R_PR2, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_RES + 3, R_PR3, 0, Ctrl::stall(5).with_wr(1));

    // Compute Out[c] = post[c] * sub + sum_k comb[k, c] * res[k] for c = 0..3
    a.nop(Ctrl::stall(1).with_wait(0b11));
    for c in 0u8..4u8 {
        a.fmul(R_Y + c, R_POST + c, Src::Reg(R_SUB), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    for c in 0u8..4u8 {
        a.ffma(R_Y + c, R_C0 + c, Src::Reg(R_RES), Src::Reg(R_Y + c), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    for c in 0u8..4u8 {
        a.ffma(R_Y + c, R_C1 + c, Src::Reg(R_RES + 1), Src::Reg(R_Y + c), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    for c in 0u8..4u8 {
        a.ffma(R_Y + c, R_C2 + c, Src::Reg(R_RES + 2), Src::Reg(R_Y + c), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    for c in 0u8..4u8 {
        a.ffma(R_Y + c, R_C3 + c, Src::Reg(R_RES + 3), Src::Reg(R_Y + c), Ctrl::stall(if c == 3 { 6 } else { 1 }));
    }

    // Store Out[m, 0..4, col] using 4 dedicated pointers (all 4 STGs issue back-to-back!)
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PR0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PR1, R_PR0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR2, R_PR1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR3, R_PR2, R_D4, 1);
    a.stg_e(MemSize::B32, R_PR0, R_Y, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PR1, R_Y + 1, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PR2, R_Y + 2, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PR3, R_Y + 3, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_post_f32_sm70".to_string(),
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused 128-bit Vectorized BF16 `hc_post` (`8` elems/thread, `100%` `LDG.E.128` PCIe + `LDG.E.128`/`STG.E.128` HBM2!):
/// `Out_f32[m, c, d] = post[m, c] * bf16_to_f32(Sub_bf16[m, d]) + sum_{k=0..3} comb[m, k, c] * Res_f32[m, k, d]`.
/// Eliminates `bf16_to_f32_unpack` (`26.8 GB` HBM2 traffic per 16K prefill) AND reads coherent sysmem `ar_in`
/// in full 128-bit PCIe bursts (0 XU ops — pure `SHF.L 16` + `LOP3`!).
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes): `Sub_bf16_ptr, Res_ptr, post_ptr, comb_ptr, Out_ptr, D`.
/// Launch: `block = 128`, `grid = (D / 1024, M, 1)` (`D` must be multiple of 1024, e.g. `5120 -> 5`).
pub fn emit_hc_post_bf16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_POST: u8 = 0; // 0..3 (LDG.E.128)
    const R_C0: u8 = 4; // 4..7
    const R_C1: u8 = 8; // 8..11
    const R_C2: u8 = 12; // 12..15
    const R_C3: u8 = 16; // 16..19
    const R_BF: u8 = 20; // 20..23 (LDG.E.128 = 8 BF16!)
    const R_SUB: u8 = 24; // 24..31 (8 unpacked FP32)
    const R_RES0: u8 = 32; // 32..35
    const R_RES1: u8 = 36; // 36..39
    const R_RES2: u8 = 40; // 40..43
    const R_RES3: u8 = 44; // 44..47
    const R_Y0: u8 = 48; // 48..51
    const R_Y1: u8 = 52; // 52..55
    const R_Y2: u8 = 56; // 56..59
    const R_Y3: u8 = 60; // 60..63
    const R_TID: u8 = 64;
    const R_BX: u8 = 65;
    const R_M: u8 = 66;
    const R_COL0: u8 = 67;
    const R_D: u8 = 68;
    const R_D4: u8 = 69;
    const R_T0: u8 = 70;
    const R_T1: u8 = 71;
    const R_PTR: u8 = 72; // 72..73
    const R_PCOMB: u8 = 74; // 74..75
    const R_PSUB: u8 = 76; // 76..77
    const R_PR0: u8 = 78; // 78..79
    const R_PR1: u8 = 80; // 80..81
    const R_PR2: u8 = 82; // 82..83
    const R_PR3: u8 = 84; // 84..85
    const R_PO0: u8 = 86; // 86..87
    const R_PO1: u8 = 88; // 88..89
    const R_PO2: u8 = 90; // 90..91
    const R_PO3: u8 = 92; // 92..93

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // col0 = (bx * 128 + tid) * 8
    a.lea(R_COL0, R_BX, Src::Reg(R_TID), 7, None, Ctrl::stall(6).with_wait(0b111));
    a.shf_l(R_COL0, R_COL0, Src::Imm(3), RZ, Ctrl::stall(1));
    a.mov(R_D, Src::Cbuf(0, 0x188), Ctrl::stall(6));
    a.shf_l(R_D4, R_D, Src::Imm(2), RZ, Ctrl::stall(1));

    // Load post[m, 0..4] (16 B) and comb[m, 0..4, 0..4] (64 B = 4 x LDG.E.128)
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_M, Src::Reg(R_T0), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_POST, R_PTR, 0, Ctrl::stall(1).with_wr(0));

    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PCOMB, R_M, Src::Reg(R_T0), Src::Cbuf(0, 0x178), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_C0, R_PCOMB, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C1, R_PCOMB, 16, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C2, R_PCOMB, 32, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_C3, R_PCOMB, 48, Ctrl::stall(1).with_wr(0));

    // Load 8 BF16 elements from Sub_bf16[m, col0..col0+8] via ONE 128-bit coalesced LDG.E.128.SYS!
    a.imad(R_T0, R_M, Src::Reg(R_D), Src::Reg(R_COL0), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PSUB, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_BF, R_PSUB, 0, Ctrl::stall(1).with_wr(1));

    // Compute 4 Res pointers and 4 Out pointers (`(m * 4) * D + col0`, bytes = * 4)
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_COL0), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PR0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
    a.imad_wide(R_PO0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PR1, R_PR0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR2, R_PR1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PR3, R_PR2, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PO1, R_PO0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PO2, R_PO1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PO3, R_PO2, R_D4, 1);

    // Unpack 4 u32 (`8` BF16) -> 8 FP32 (`R_SUB[0..7]`) with ZERO XU ops!
    for j in 0u8..4u8 {
        let w = if j == 0 { 1 << 1 } else { 0 };
        a.shf_l(R_SUB + j * 2, R_BF + j, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
        a.lop3(R_SUB + j * 2 + 1, R_BF + j, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
    }

    // Two vec4 halves (`off = 0` and `off = 16`): 4x LDG.E.128 -> 80x FMUL/FFMA -> 4x STG.E.128!
    let res_bases = [R_RES0, R_RES1, R_RES2, R_RES3];
    let y_bases = [R_Y0, R_Y1, R_Y2, R_Y3];
    let pr_bases = [R_PR0, R_PR1, R_PR2, R_PR3];
    let po_bases = [R_PO0, R_PO1, R_PO2, R_PO3];
    let c_bases = [R_C0, R_C1, R_C2, R_C3];

    for half in 0u8..2u8 {
        let off = (half as i32) * 16;
        let sub_base = R_SUB + half * 4;
        for k in 0usize..4usize {
            let st = if k == 3 { 5 } else { 1 };
            a.ldg_e(MemSize::B128, res_bases[k], pr_bases[k], off, Ctrl::stall(st).with_wr(3));
        }
        // Wait for Res (SB3), post/comb (SB0 on half==0), and previous STG read-out of R_Y (SB2 on half==1)
        let wmask: u8 = if half == 0 { (1 << 0) | (1 << 3) } else { (1 << 2) | (1 << 3) };
        for c in 0usize..4usize {
            for l in 0u8..4u8 {
                let w = if c == 0 && l == 0 { wmask } else { 0 };
                a.fmul(y_bases[c] + l, R_POST + c as u8, Src::Reg(sub_base + l), Ctrl::stall(1).with_wait(w));
            }
        }
        for k in 0usize..4usize {
            for c in 0usize..4usize {
                for l in 0u8..4u8 {
                    let is_last = k == 3 && c == 3 && l == 3;
                    a.ffma(
                        y_bases[c] + l,
                        c_bases[k] + c as u8,
                        Src::Reg(res_bases[k] + l),
                        Src::Reg(y_bases[c] + l),
                        Ctrl::stall(if is_last { 6 } else { 1 }),
                    );
                }
            }
        }
        for c in 0usize..4usize {
            let ctrl = if half == 0 {
                Ctrl::stall(if c == 3 { 5 } else { 1 }).with_rd(2)
            } else {
                Ctrl::stall(if c == 3 { 5 } else { 1 })
            };
            a.stg_e(MemSize::B128, po_bases[c], y_bases[c], off, ctrl);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_post_bf16_sm70".to_string(),
        code: a.finish(),
        regs: 96,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Vectorized FP32 -> FP16 cast (`N` must be even; each thread converts 2 elements via `LDG.E.64` + `STG.E.32`).
/// Clamps finite values to `[-65504.0, +65504.0]` so massive outliers NEVER turn into `±Inf -> NaN` downstream!
/// Param buffer (`c[0][0x160..0x174]`, 20 bytes): `src_f32 (u64), dst_f16 (u64), N (u32)`.
/// Launch: `block = 256`, `grid = ((N/2 + 255) / 256, 1, 1)`.
pub fn emit_f32_to_f16_sm70() -> GeneratedKernel {
    emit_f32_to_f16_impl(false)
}

/// Vectorized scaled FP32 -> FP16 cast: `dst[i] = f16(clamp(src[i] * scale, -65504.0, +65504.0))`.
/// Used for un-normalized DeepSeek-V4.1 residual streams (`DSpark` `main_hidden` at layers 37..39 where BOS/sink
/// tokens reach `|x| > 200,000` in FP32/BF16!): scaling by exact power-of-two `2^-8` (`1/256`) + `alpha = 256.0`
/// in `main_proj` preserves full 10-bit FP16 mantissa up to `|x| = 16.7M` with ZERO overflow and ZERO NaN!
/// Param buffer (`c[0][0x160..0x178]`, 24 bytes): `src_f32 (u64), dst_f16 (u64), N (u32), scale (f32)`.
/// Launch: `block = 256`, `grid = ((N/2 + 255) / 256, 1, 1)`.
pub fn emit_f32_scaled_to_f16_sm70() -> GeneratedKernel {
    emit_f32_to_f16_impl(true)
}

fn emit_f32_to_f16_impl(scaled: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2; // pair index = bx*256 + tid
    const R_HALF_N: u8 = 3;
    const R_VAL: u8 = 4; // 4..5 (LDG.E.64)
    const R_H0: u8 = 6;
    const R_H1: u8 = 7;
    const R_PACK: u8 = 8;
    const R_PSRC: u8 = 10; // 10..11
    const R_PDST: u8 = 12; // 12..13
    const R_T0: u8 = 14;
    const R_POS_MAX: u8 = 15;
    const R_NEG_MAX: u8 = 16;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_T0, Src::Cbuf(0, 0x170), Ctrl::stall(1)); // N
    a.mov(R_POS_MAX, Src::Imm(65504.0f32.to_bits()), Ctrl::stall(1));
    a.mov(R_NEG_MAX, Src::Imm((-65504.0f32).to_bits()), Ctrl::stall(5));
    a.shf_r_u32(R_HALF_N, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // N / 2
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));

    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_HALF_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_VAL, R_PSRC, 0, Ctrl::stall(1).with_wr(0));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    if scaled {
        a.fmul(R_VAL, R_VAL, Src::Cbuf(0, 0x174), Ctrl::stall(1).with_wait(1 << 0));
        a.fmul(R_VAL + 1, R_VAL + 1, Src::Cbuf(0, 0x174), Ctrl::stall(6));
        a.fmnmx(R_VAL, R_VAL, Src::Reg(R_POS_MAX), false, Ctrl::stall(1));
        a.fmnmx(R_VAL + 1, R_VAL + 1, Src::Reg(R_POS_MAX), false, Ctrl::stall(6));
    } else {
        a.fmnmx(R_VAL, R_VAL, Src::Reg(R_POS_MAX), false, Ctrl::stall(1).with_wait(1 << 0));
        a.fmnmx(R_VAL + 1, R_VAL + 1, Src::Reg(R_POS_MAX), false, Ctrl::stall(6));
    }
    a.fmnmx(R_VAL, R_VAL, Src::Reg(R_NEG_MAX), true, Ctrl::stall(1));
    a.fmnmx(R_VAL + 1, R_VAL + 1, Src::Reg(R_NEG_MAX), true, Ctrl::stall(6));

    a.f2f_f16_f32(R_H0, Src::Reg(R_VAL), Ctrl::stall(1).with_wr(1));
    a.f2f_f16_f32(R_H1, Src::Reg(R_VAL + 1), Ctrl::stall(5).with_wr(2));
    a.prmt(R_PACK, R_H0, Src::Imm(0x5410), R_H1, Ctrl::stall(6).with_wait(0b110));
    a.stg_e(MemSize::B32, R_PDST, R_PACK, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if scaled {
            "sass_f32_scaled_to_f16_sm70".to_string()
        } else {
            "sass_f32_to_f16_sm70".to_string()
        },
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// In-place scaled FP32 add: `dst[i] += scale * src[i]`.
/// Param buffer (`c[0][0x160..0x178]`, 24 bytes): `dst_f32 (u64), src_f32 (u64), N (u32), scale (f32)`.
/// Launch: `block = 256`, `grid = ((N + 255) / 256, 1, 1)`.
pub fn emit_f32_add_inplace_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_D: u8 = 3;
    const R_S: u8 = 4;
    const R_SC: u8 = 5;
    const R_PDST: u8 = 6; // 6..7
    const R_PSRC: u8 = 8; // 8..9
    const R_T0: u8 = 10;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_SC, Src::Cbuf(0, 0x174), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_D, R_PDST, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.ffma(R_D, R_S, Src::Reg(R_SC), Src::Reg(R_D), Ctrl::stall(6).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PDST, R_D, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_f32_add_inplace_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused SwiGLU with DeepSeek-V4.1-Flash clamp for `shared_experts` (`FP32 -> FP16`):
/// `out[i] = f16(silu(min(gate[i], limit)) * clamp(up[i], neg_limit, limit))`.
/// Param buffer (`c[0][0x160..0x184]`, 36 bytes): `gate_f32, up_f32, out_f16, N (u32), limit (f32), neg_limit (f32)`.
/// Launch: `block = 256`, `grid = ((N + 255) / 256, 1, 1)`.
pub fn emit_swiglu_clamp_f32_to_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_G: u8 = 3;
    const R_U: u8 = 4;
    const R_PG: u8 = 6; // 6..7
    const R_PU: u8 = 8; // 8..9
    const R_PO: u8 = 10; // 10..11
    const R_T0: u8 = 12;
    const R_T1: u8 = 13;
    const R_NLOG2E: u8 = 14;
    const R_ONE: u8 = 15;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1)); // -log2(e)
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, 0x178), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PG, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PU, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_T1), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_G, R_PG, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_U, R_PU, 0, Ctrl::stall(5).with_wr(0));

    a.fmnmx(R_G, R_G, Src::Cbuf(0, 0x17C), false, Ctrl::stall(1).with_wait(1 << 0)); // min(g, limit)
    a.fmnmx(R_U, R_U, Src::Cbuf(0, 0x17C), false, Ctrl::stall(6)); // min(u, limit)
    a.fmnmx(R_U, R_U, Src::Cbuf(0, 0x180), true, Ctrl::stall(1)); // max(u, -limit)
    a.fmul(R_T0, R_G, Src::Reg(R_NLOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(1));
    a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 1));
    a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
    a.fmul(R_T0, R_G, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 2));
    a.fmul(R_T0, R_T0, Src::Reg(R_U), Ctrl::stall(6));
    a.f2f_f16_f32(R_T1, Src::Reg(R_T0), Ctrl::stall(5).with_wr(3));
    a.stg_e(MemSize::B16, R_PO, R_T1, 0, Ctrl::stall(5).with_wait(1 << 3));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_swiglu_clamp_f32_to_f16_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Interleaved Clamped SwiGLU for load-time fused `sh_w1 + sh_w3` (`gu_f32[M, 2*H]` -> `out_f16[M, H]`):
/// `out[row, col] = f16(silu(min(gu[row, col], limit)) * clamp(gu[row, H + col], neg_limit, limit))`.
/// Param buffer (`c[0][0x160..0x17C]`, 28 bytes): `gu_f32 (u64), out_f16 (u64), H (u32), limit (f32), neg_limit (f32)`.
/// Launch: `block = 256`, `grid = ((H + 255) / 256, M, 1)`, `regs = 24`.
pub fn emit_swiglu_clamp_interleaved_f32_to_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_ROW: u8 = 2;
    const R_COL: u8 = 3;
    const R_H: u8 = 4;
    const R_G: u8 = 5;
    const R_U: u8 = 6;
    const R_PG: u8 = 8;  // 8..9
    const R_PU: u8 = 10; // 10..11
    const R_PO: u8 = 12; // 12..13
    const R_T0: u8 = 14;
    const R_T1: u8 = 15;
    const R_NLOG2E: u8 = 16;
    const R_ONE: u8 = 17;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_H, Src::Cbuf(0, 0x170), Ctrl::stall(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // g_idx = (row * 2 * H) + col; u_idx = g_idx + H; o_idx = row * H + col
    a.shf_l(R_T0, R_H, Src::Imm(1), RZ, Ctrl::stall(6)); // 2*H
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_COL), false, Ctrl::stall(6)); // g_idx
    a.iadd3(R_T1, R_T0, Src::Reg(R_H), Src::Reg(RZ), None, Ctrl::stall(1));      // u_idx
    a.mov(R_G, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PG, R_T0, Src::Reg(R_G), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PU, R_T1, Src::Reg(R_G), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_G, R_PG, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_U, R_PU, 0, Ctrl::stall(1).with_wr(0));

    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T1), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    a.fmnmx(R_G, R_G, Src::Cbuf(0, 0x174), false, Ctrl::stall(1).with_wait(1 << 0));
    a.fmnmx(R_U, R_U, Src::Cbuf(0, 0x174), false, Ctrl::stall(6));
    a.fmnmx(R_U, R_U, Src::Cbuf(0, 0x178), true, Ctrl::stall(1));
    a.fmul(R_T0, R_G, Src::Reg(R_NLOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(1));
    a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 1));
    a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
    a.fmul(R_T0, R_G, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 2));
    a.fmul(R_T0, R_T0, Src::Reg(R_U), Ctrl::stall(6));
    a.f2f_f16_f32(R_T1, Src::Reg(R_T0), Ctrl::stall(5).with_wr(3));
    a.stg_e(MemSize::B16, R_PO, R_T1, 0, Ctrl::stall(5).with_wait(1 << 3));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_swiglu_clamp_interleaved_f32_to_f16_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Hyper-Connections `hc_mixes` + 20-iter Sinkhorn-Knopp (`hc_mult = 4`, `mix_hc = 24`) in ONE kernel!
///
/// Matches `DeepSeek-V4.1-Flash/inference/model.py:Block.hc_mixes` + `kernel.py:hc_split_sinkhorn` bit-for-bit:
///   1. Single-pass `X[m, 0..D_hc]` (`D_hc = 20480` FP32): computes `sumsq` (in warp 0) AND all 24 dot
///      products `mixes[m, r] = X[m] · hc_fn[r]` across `8` warps (`3` rows/warp, reading `X` ONCE from L1!).
///   2. Warp 0 computes `pre[m, 0..4]`, `post[m, 0..4]`, and 20-iteration doubly-stochastic `comb[m, 4, 4]`
///      purely in registers via `SHFL.BFLY 1,2` (rows) and `SHFL.BFLY 4,8` (cols) — ZERO host syncs!
///
/// Param buffer (`c[0][0x160..0x1AC]`, 76 bytes):
///   `0x160`: X_ptr (`[M, D_hc]` FP32)
///   `0x168`: W_ptr (`[24, D_hc]` FP32, `hc_fn`)
///   `0x170`: scale_ptr (`[3]` FP32)
///   `0x178`: base_ptr (`[24]` FP32)
///   `0x180`: pre_out (`[M, 4]` FP32)
///   `0x188`: post_out (`[M, 4]` FP32)
///   `0x190`: comb_out (`[M, 16]` FP32)
///   `0x198`: D_hc (`u32`, multiple of 128, e.g. 20480)
///   `0x19C`: inv_D_hc (`f32`, `1.0 / D_hc`)
///   `0x1A0`: norm_eps (`f32`, `1e-20`)
///   `0x1A4`: hc_eps (`f32`, `1e-6`)
///   `0x1A8`: sinkhorn_iters (`u32`, `20`)
///
/// Launch: `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 192 B`, `regs = 56`.
pub fn emit_hc_mixes_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_SCALE: u16 = 0x170;
    const P_BASE: u16 = 0x178;
    const P_PRE: u16 = 0x180;
    const P_POST: u16 = 0x188;
    const P_COMB: u16 = 0x190;
    const P_DHC: u16 = 0x198;
    const P_INVD: u16 = 0x19C;
    const P_NEPS: u16 = 0x1A0;
    const P_HEPS: u16 = 0x1A4;
    const P_ITERS: u16 = 0x1A8;

    const R_X0: u8 = 0; // R0..R3 (LDG.E.128)
    const R_W0: u8 = 4; // R4..R7 (LDG.E.128)
    const R_W1: u8 = 8; // R8..R11 (LDG.E.128)
    const R_W2: u8 = 12; // R12..R15 (LDG.E.128)
    const R_PX: u8 = 16; // 16..17
    const R_PW0: u8 = 18; // 18..19
    const R_PW1: u8 = 20; // 20..21
    const R_PW2: u8 = 22; // 22..23
    const R_ACC0: u8 = 24;
    const R_ACC1: u8 = 25;
    const R_ACC2: u8 = 26;
    const R_SUMSQ: u8 = 27;
    const R_TID: u8 = 28;
    const R_M: u8 = 29;
    const R_LANE: u8 = 30;
    const R_WID: u8 = 31;
    const R_K: u8 = 32;
    const R_DHC: u8 = 33;
    const R_R0: u8 = 34; // wid * 3
    const R_DHC4: u8 = 35; // D_hc * 4 bytes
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
    const R_PTR: u8 = 50; // 50..51

    // SMEM layout (192 B):
    //   0x00..0x04: rsqrt
    //   0x20..0x80: mixes[0..24] (24 floats = 96 B)
    const SMEM_MIX: i32 = 32;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_DHC, Src::Cbuf(0, P_DHC), Ctrl::stall(6));
    a.shf_l(R_DHC4, R_DHC, Src::Imm(2), RZ, Ctrl::stall(1)); // D_hc * 4 bytes

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.imad(R_R0, R_WID, Src::Imm(3), Src::Reg(RZ), false, Ctrl::stall(6)); // row0 = wid * 3

    // PX = X + (m * D_hc + lane * 4) * 4
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.imad(R_T1, R_M, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_X), false, Ctrl::stall(6));

    // PW0 = W + (row0 * D_hc + lane * 4) * 4; PW1 = PW0 + D_hc*4; PW2 = PW1 + D_hc*4
    a.imad(R_T1, R_R0, Src::Reg(R_DHC), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.imad_wide(R_PW0, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_W), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PW1, R_PW0, R_DHC4, 1);
    emit_add_u64_reg(&mut a, R_PW2, R_PW1, R_DHC4, 1);

    // Loop k = 0, 128, ..., D_hc (each lane processes 4 floats/iter -> 128 floats = 512 B/warp!)
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_loop = a.label();
    a.bind(lbl_loop);

    a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_W0, R_PW0, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B128, R_W1, R_PW1, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e_const(MemSize::B128, R_W2, R_PW2, 0, Ctrl::stall(5).with_wr(3));

    // Wait X (SB0) + accumulate sumsq (all warps do it cheaply; only warp 0 writes rsqrt!)
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.ffma(R_SUMSQ, R_X0, Src::Reg(R_X0), Src::Reg(R_SUMSQ), Ctrl::stall(6));
    a.ffma(R_SUMSQ, R_X0 + 1, Src::Reg(R_X0 + 1), Src::Reg(R_SUMSQ), Ctrl::stall(6));
    a.ffma(R_SUMSQ, R_X0 + 2, Src::Reg(R_X0 + 2), Src::Reg(R_SUMSQ), Ctrl::stall(6));
    a.ffma(R_SUMSQ, R_X0 + 3, Src::Reg(R_X0 + 3), Src::Reg(R_SUMSQ), Ctrl::stall(1));

    // Wait W0 (SB1) -> dot into R_ACC0
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    for i in 0u8..4u8 {
        a.ffma(R_ACC0, R_X0 + i, Src::Reg(R_W0 + i), Src::Reg(R_ACC0), Ctrl::stall(6));
    }
    // Wait W1 (SB2) -> dot into R_ACC1
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for i in 0u8..4u8 {
        a.ffma(R_ACC1, R_X0 + i, Src::Reg(R_W1 + i), Src::Reg(R_ACC1), Ctrl::stall(6));
    }
    // Wait W2 (SB3) -> dot into R_ACC2
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    for i in 0u8..4u8 {
        a.ffma(R_ACC2, R_X0 + i, Src::Reg(R_W2 + i), Src::Reg(R_ACC2), Ctrl::stall(6));
    }

    // All 4 LDGs completed before advancing pointers!
    emit_add_u64_imm(&mut a, R_PX, 512, 1);
    emit_add_u64_imm(&mut a, R_PW0, 512, 1);
    emit_add_u64_imm(&mut a, R_PW1, 512, 1);
    emit_add_u64_imm(&mut a, R_PW2, 512, 1);
    a.iadd3(R_K, R_K, Src::Imm(128), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_K, Src::Reg(R_DHC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Warp reduce R_ACC0, R_ACC1, R_ACC2, R_SUMSQ
    for reg in [R_ACC0, R_ACC1, R_ACC2, R_SUMSQ] {
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, reg, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(reg, reg, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Lane 0 of each warp stores raw dots to SMEM_MIX[(wid*3 + 0..2)*4]; tid == 0 stores rsqrt to SMEM[0]!
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.shf_l(R_T0, R_R0, Src::Imm(2), RZ, Ctrl::stall(6)); // row0 * 4
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_ACC0, SMEM_MIX, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_ACC1, SMEM_MIX + 4, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_ACC2, SMEM_MIX + 8, Ctrl::stall(5).with_rd(4));
    });
    a.mov(R_T1, Src::Cbuf(0, P_NEPS), Ctrl::stall(6));
    a.ffma(R_T1, R_SUMSQ, Src::Cbuf(0, P_INVD), Src::Reg(R_T1), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T1, Ctrl::stall(5).with_wr(0));
    a.guarded(Pred::p(2), |a| {
        a.sts(MemSize::B32, RZ, R_RSTD, 0, Ctrl::stall(5).with_wait(1 << 0).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Only warp 0 runs Sinkhorn + stores pre/post/comb! (All 32 lanes of warp 0 stay converged!)
    a.isetp(0, IntCmp::Eq, false, R_WID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Load rsqrt, constants, and scale[0..3]
    a.lds(MemSize::B32, R_RSTD, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(R_HEPS, Src::Cbuf(0, P_HEPS), Ctrl::stall(1));
    a.mov(R_PTR, Src::Cbuf(0, P_SCALE), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_SCALE + 4), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_SC0, R_PTR, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC1, R_PTR, 4, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SC2, R_PTR, 8, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // --- Part A: pre[0..4] (lanes 0..3) and post[0..4] (lanes 4..7) ---
    // Lane l in 0..7 computes: j = l; z = mixes[j]*rsqrt * scale[l>=4 ? 1 : 0] + base[j]
    // sigmoid(z) = 1 / (1 + exp2(-z * log2e)); pre = sig + eps; post = 2 * sig!
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_LANE, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Ge, false, R_LANE, Src::Imm(4), Pred::p(1), PredOp::And, Ctrl::stall(13)); // 4 <= lane < 8
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_VAL, R_T0, SMEM_MIX, Ctrl::stall(1).with_wr(0));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_LANE, Src::Reg(R_T1), Src::Cbuf(0, P_BASE), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

        a.fsel(R_T3, R_SC0, Src::Reg(R_SC1), Pred::p(2), Ctrl::stall(6)); // scale[0] or scale[1]
        a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.ffma(R_VAL, R_VAL, Src::Reg(R_T3), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_VAL, R_VAL, Src::Reg(R_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_rcp(R_VAL, R_VAL, Ctrl::stall(5).with_wr(2)); // sigmoid
        a.fadd(R_T0, R_VAL, Src::Reg(R_HEPS), Ctrl::stall(1).with_wait(1 << 2)); // pre = sig + eps
        a.fadd(R_T1, R_VAL, Src::Reg(R_VAL), Ctrl::stall(6)); // post = 2 * sig

        a.shf_l(R_T2, R_M, Src::Imm(2), RZ, Ctrl::stall(6)); // m * 4
        a.iadd3(R_T2, R_T2, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_PRE), false, Ctrl::stall(6));
    });
    // Store pre (lanes 0..3 only — P2 implies P1!)
    a.guarded(Pred::p(2), |a| {
        a.stg_e(MemSize::B32, R_PTR, R_T0, 0, Ctrl::stall(5).with_rd(3));
    });
    // Store post (lanes 4..7 only — P3 = (4 <= lane < 8)!)
    a.guarded(Pred::p(3), |a| {
        a.iadd3(R_T2, R_T2, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 3));
        a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_POST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_T1, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));

    // --- Part B: 4x4 Sinkhorn-Knopp on ALL 32 lanes (lane_c = lane & 15; shadow copy in 16..31) ---
    a.lop3(R_T0, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // lane_c = 0..15
    a.iadd3(R_T1, R_T0, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6)); // 8 + lane_c
    a.shf_l(R_T2, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_VAL, R_T2, SMEM_MIX, Ctrl::stall(1).with_wr(0));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T1, Src::Reg(R_T3), Src::Cbuf(0, P_BASE), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_T2, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_VAL, R_VAL, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_SC2), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));

    // Initial row-wise softmax + hc_eps
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_VAL, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fmnmx(R_T2, R_T2, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0)); // row_max
    a.fsub(R_VAL, R_VAL, R_T2, Ctrl::stall(6));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_VAL, R_VAL, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    // row_sum = sum over k=0..3 (BFLY 1, 2)
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.ffma(R_VAL, R_VAL, Src::Reg(R_T2), Src::Reg(R_HEPS), Ctrl::stall(6).with_wait(1 << 0));

    // First col normalization: comb /= col_sum + hc_eps (BFLY 4, 8)
    a.shfl_bfly(R_T1, R_VAL, 4, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 8, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));

    // Remaining (sinkhorn_iters - 1) iterations
    a.mov(R_K, Src::Cbuf(0, P_ITERS), Ctrl::stall(6));
    a.iadd3(R_K, R_K, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Gt, true, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sk_done = a.label();
    a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));

    let lbl_sk = a.label();
    a.bind(lbl_sk);
    // Row normalize
    a.shfl_bfly(R_T1, R_VAL, 1, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_VAL, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.shfl_bfly(R_T1, R_T2, 2, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_HEPS), Ctrl::stall(6));
    a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 0));
    // Col normalize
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
    // Lanes 0..15 write comb[m, lane]
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T1, R_M, Src::Imm(4), RZ, Ctrl::stall(6)); // m * 16
        a.iadd3(R_T1, R_T1, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_COMB), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5));
    });

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_mixes_f32_sm70".to_string(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 192,
        block_x: 256,
    }
}
