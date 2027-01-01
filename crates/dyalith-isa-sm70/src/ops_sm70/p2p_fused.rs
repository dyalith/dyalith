use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Pure-Rust Volta `sm_70` PCIe BAR1 P2P Posted-Write Push (`num_peers = 1` intra-socket or `3` 4-GPU one-shot).
/// Reads `16 B` (`8 × BF16`) from local VRAM (`LDG.E.128.SYS`) and fires `num_peers` simultaneous
/// `STG.E.128.SYS` PCIe BAR1 posted writes directly into peer GPUs' UVA-mapped VRAM!
/// Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///   `0x160: src_va (u64)`, `0x168: dst0_va (u64)`, `0x170: dst1_va (u64)`, `0x178: dst2_va (u64)`, `0x180: n_vec4 (u32)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, 1, 1)`, `regs = 24`, `smem = 0`.
pub fn emit_p2p_bf16_push_sm70(num_peers: u8) -> GeneratedKernel {
    assert!(matches!(num_peers, 1 | 2 | 3), "num_peers must be 1..=3");
    let mut a = Sm70Asm::new();
    const PP_SRC: u16 = 0x160;
    const PP_DST0: u16 = 0x168;
    const PP_DST1: u16 = 0x170;
    const PP_DST2: u16 = 0x178;
    const PP_NVEC4: u16 = 0x180;

    const R_V0: u8 = 0; // R0..R3 (4-aligned LDG.E.128 / STG.E.128)
    const R_TID: u8 = 4;
    const R_BX: u8 = 5;
    const R_IDX: u8 = 6;
    const R_16: u8 = 7;
    const R_PSRC: u8 = 8;  // 8..9
    const R_PD0: u8 = 10;  // 10..11
    const R_PD1: u8 = 12;  // 12..13
    const R_PD2: u8 = 14;  // 14..15

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, PP_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PP_SRC), false, Ctrl::stall(1));
    a.imad_wide(R_PD0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PP_DST0), false, Ctrl::stall(1));
    if num_peers >= 2 {
        a.imad_wide(R_PD1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PP_DST1), false, Ctrl::stall(1));
    }
    if num_peers >= 3 {
        a.imad_wide(R_PD2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PP_DST2), false, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(6));

    a.ldg_e(MemSize::B128, R_V0, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.stg_e(
        MemSize::B128,
        R_PD0,
        R_V0,
        0,
        Ctrl::stall(if num_peers == 1 { 5 } else { 1 }).with_wait(1 << 0),
    );
    if num_peers >= 2 {
        a.stg_e(
            MemSize::B128,
            R_PD1,
            R_V0,
            0,
            Ctrl::stall(if num_peers == 2 { 5 } else { 1 }),
        );
    }
    if num_peers >= 3 {
        a.stg_e(MemSize::B128, R_PD2, R_V0, 0, Ctrl::stall(5));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_p2p_bf16_push{num_peers}_sm70"),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` Bit-Exact Pairwise-Tree BF16 Sum (`n_inputs = 2` or `4`, RNE rounding!).
/// Computes `(s0 + s1)` or `(s0 + s1) + (s2 + s3)` in FP32 with exact round-to-nearest-even back to BF16 —
/// **100% BIT-FOR-BIT IDENTICAL** to CPU AVX-512 `sum4_bf16_avx512` (`0` ULP diff across all 4 ranks!).
/// Uses `LDG.E.128.SYS` (`8 × BF16` / thread) bypassing SM L1 so peer BAR1 posted writes in L2 are immediately visible.
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   `0x160: dst_va (u64)`, `0x168: src0_va (u64)`, `0x170: src1_va (u64)`,
///   `0x178: src2_va (u64)`, `0x180: src3_va (u64)`, `0x188: n_vec4 (u32 = bf16_elems / 8)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, 1, 1)`, `regs = 48`, `smem = 0`.
pub fn emit_p2p_bf16_reduce_sm70(n_inputs: u8) -> GeneratedKernel {
    assert!(matches!(n_inputs, 2 | 4), "n_inputs must be 2 or 4");
    let mut a = Sm70Asm::new();
    const PR_DST: u16 = 0x160;
    const PR_S0: u16 = 0x168;
    const PR_S1: u16 = 0x170;
    const PR_S2: u16 = 0x178;
    const PR_S3: u16 = 0x180;
    const PR_NVEC4: u16 = 0x188;

    const R_A0: u8 = 0;   // R0..R7   (8 FP32 accumulators)
    const R_B0: u8 = 8;   // R8..R15  (8 FP32 rhs / second pair)
    const R_V0: u8 = 16;  // R16..R19 (4-aligned LDG.E.128 src0/src2 + STG.E.128 dst)
    const R_V1: u8 = 20;  // R20..R23 (4-aligned LDG.E.128 src1/src3)
    const R_T0: u8 = 24;  // R24..R31 (8 FP32 temps for src3 / RNE LSB)
    const R_PDST: u8 = 32; // 32..33
    const R_PS0: u8 = 34;  // 34..35
    const R_PS1: u8 = 36;  // 36..37
    const R_PS2: u8 = 38;  // 38..39
    const R_PS3: u8 = 40;  // 40..41
    const R_TID: u8 = 42;
    const R_BX: u8 = 43;
    const R_IDX: u8 = 43;  // overwrites R_BX in LEA; R42 (R_TID) then free for R_MASK!
    const R_16: u8 = 44;
    const R_MASK: u8 = 42; // peak GPR = R44 <= 45 (Volta sm_70 top-2 reserved under regs=48!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000u32), Ctrl::stall(1));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, PR_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_DST), false, Ctrl::stall(1));
    a.imad_wide(R_PS0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S0), false, Ctrl::stall(1));
    a.imad_wide(R_PS1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S1), false, Ctrl::stall(1));
    if n_inputs == 4 {
        a.imad_wide(R_PS2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S2), false, Ctrl::stall(1));
        a.imad_wide(R_PS3, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S3), false, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(6));

    // Load pair 0: src0 -> V0, src1 -> V1
    a.ldg_e(MemSize::B128, R_V0, R_PS0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_V1, R_PS1, 0, Ctrl::stall(5).with_wr(0));

    // Unpack V0 (8 BF16) -> A0..A7, V1 (8 BF16) -> B0..B7
    for k in 0u8..4u8 {
        let w = if k == 0 { 1 << 0 } else { 0 };
        a.shf_l(R_A0 + k * 2, R_V0 + k, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
        a.lop3(R_A0 + k * 2 + 1, R_V0 + k, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(1));
    }
    for k in 0u8..4u8 {
        a.shf_l(R_B0 + k * 2, R_V1 + k, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(
            R_B0 + k * 2 + 1,
            R_V1 + k,
            Src::Reg(R_MASK),
            RZ,
            0xC0,
            Ctrl::stall(if k == 3 { 6 } else { 1 }),
        );
    }
    // Pairwise sum 0: A = s0 + s1
    for j in 0u8..8u8 {
        a.fadd(R_A0 + j, R_A0 + j, Src::Reg(R_B0 + j), Ctrl::stall(if j == 7 { 6 } else { 1 }));
    }

    if n_inputs == 4 {
        // Load pair 1: src2 -> V0, src3 -> V1
        a.ldg_e(MemSize::B128, R_V0, R_PS2, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e(MemSize::B128, R_V1, R_PS3, 0, Ctrl::stall(5).with_wr(1));
        for k in 0u8..4u8 {
            let w = if k == 0 { 1 << 1 } else { 0 };
            a.shf_l(R_B0 + k * 2, R_V0 + k, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
            a.lop3(R_B0 + k * 2 + 1, R_V0 + k, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(1));
        }
        for k in 0u8..4u8 {
            a.shf_l(R_T0 + k * 2, R_V1 + k, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(
                R_T0 + k * 2 + 1,
                R_V1 + k,
                Src::Reg(R_MASK),
                RZ,
                0xC0,
                Ctrl::stall(if k == 3 { 6 } else { 1 }),
            );
        }
        // Pairwise sum 1: B = s2 + s3, then final A = (s0 + s1) + (s2 + s3)!
        for j in 0u8..8u8 {
            a.fadd(R_B0 + j, R_B0 + j, Src::Reg(R_T0 + j), Ctrl::stall(if j == 7 { 6 } else { 1 }));
        }
        for j in 0u8..8u8 {
            a.fadd(R_A0 + j, R_A0 + j, Src::Reg(R_B0 + j), Ctrl::stall(if j == 7 { 6 } else { 1 }));
        }
    }

    // Exact round-to-nearest-even (RNE) FP32 -> BF16: b + 0x7FFF + ((b >> 16) & 1) -> PRMT 0x7632
    for j in 0u8..8u8 {
        a.shf_r_u32(R_T0 + j, RZ, Src::Imm(16), R_A0 + j, Ctrl::stall(if j == 7 { 6 } else { 1 }));
    }
    for j in 0u8..8u8 {
        a.lop3(R_T0 + j, R_T0 + j, Src::Imm(1), RZ, 0xC0, Ctrl::stall(if j == 7 { 6 } else { 1 }));
    }
    for j in 0u8..8u8 {
        a.iadd3(
            R_A0 + j,
            R_A0 + j,
            Src::Imm(0x7FFF),
            Src::Reg(R_T0 + j),
            None,
            Ctrl::stall(if j == 7 { 6 } else { 1 }),
        );
    }
    for k in 0u8..4u8 {
        a.prmt(
            R_V0 + k,
            R_A0 + k * 2,
            Src::Imm(0x7632),
            R_A0 + k * 2 + 1,
            Ctrl::stall(if k == 3 { 6 } else { 1 }),
        );
    }
    a.stg_e(MemSize::B128, R_PDST, R_V0, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_p2p_bf16_reduce{n_inputs}_sm70"),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Hyper-Connections Pre-Collapse + BF16-Weight RMSNorm -> FP16 (`86×/step` across Attn + MoE!):
/// Computes `x[m, d] = (x0*p0 + x2*p2) + (x1*p1 + x3*p3)` (exact pairwise tree matching `hc_pre_f32`!),
/// then `y_f16[m, d] = f16((x[m, d] * rstd) * bf16(w[d]))` in exact stride-256 reduction order (`exact = true`!).
/// 4× unrolled across strides (`16` in-flight `LDG.E.32`s in Pass 1, `4×` interleaved `LDS+LDG+F2F+STG` in Pass 2):
/// only `5` iterations for `D = 5120`, zero `SHFL.IDX`, eliminating `sub_f32` I/O, `86` launches, `86 WFI` barriers,
/// AND hiding `hc_mixes_sinkhorn` 100% inside `wq_a||wkv` & `gate_w||sh13`!
///
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   `0x160`: hc_x (`u64`, `[M, 4, D]` FP32), `0x168`: pre_in (`u64`, `[M, 4]` FP32),
///   `0x170`: w_bf16 (`u64`, `[D]` BF16), `0x178`: y_f16 (`u64`, `[M, D]` FP16),
///   `0x180`: D (`u32`, <= 5120), `0x184`: inv_D (`f32`), `0x188`: eps (`f32`).
/// Launch: `block = 256`, `grid = (M, 1, 1)`, `smem = 20,512 B`, `regs = 64`, `barriers = 1`.
pub fn emit_hc_pre_rmsnorm_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_HCX: u16 = 0x160;
    const P_PRE: u16 = 0x168;
    const P_W: u16 = 0x170;
    const P_Y: u16 = 0x178;
    const P_D: u16 = 0x180;
    const P_INV_D: u16 = 0x184;
    const P_EPS: u16 = 0x188;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX_BASE: u8 = 4;
    const R_D: u8 = 5;
    const R_SUMSQ: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_P: u8 = 8;      // 8..11 (4-aligned LDG.E.128 of pre_in[row, 0..4])
    const R_PX0: u8 = 12;   // 12..13
    const R_PX1: u8 = 14;   // 14..15
    const R_PX2: u8 = 16;   // 16..17
    const R_PX3: u8 = 18;   // 18..19
    const R_WPTR: u8 = 20;  // 20..21
    const R_YPTR: u8 = 22;  // 22..23
    const R_SMEM: u8 = 24;
    const R_D4: u8 = 25;
    const R_IDX: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_V: u8 = 32;     // 32..47 (4 strides x 4 streams in Pass 1; 4 LDS + 4 LDG in Pass 2)
    const R_ACC: u8 = 48;   // 48..51 (4 collapsed x in Pass 1; 4 F2F f16 outputs in Pass 2)
    const R_B: u8 = 52;     // 52..55 (4 pairwise x1*p1 + x3*p3 temps in Pass 1)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_D4, R_D, Src::Imm(2), RZ, Ctrl::stall(6));

    // Load pre_in[row, 0..4] (16 B) via LDG.E.128 into R_P..R_P+3
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX0, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_PRE), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_P, R_PX0, 0, Ctrl::stall(5).with_wr(2).with_rd(2));

    // Base pointers PX0..PX3 for stream 0..3 at `((row * 4) * D + tid) * 4`
    a.shf_l(R_T0, R_ROW, Src::Imm(2), RZ, Ctrl::stall(6).with_wait(1 << 2));
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_HCX), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PX1, R_PX0, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PX2, R_PX1, R_D4, 1);
    emit_add_u64_reg(&mut a, R_PX3, R_PX2, R_D4, 1);

    // SMEM layout: 0..32 = 8 warp sumsq, 32..20512 = collapsed x[0..D]
    a.shf_l(R_SMEM, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.mov(R_IDX_BASE, Src::Reg(RZ), Ctrl::stall(6));

    // Pass 1 (4x unrolled): 16 in-flight LDG.E.32 -> exact pairwise collapse -> SMEM + sumsq
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.iadd3(R_T0, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_IDX, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T2, R_IDX, Src::Imm(768), Src::Reg(RZ), None, Ctrl::stall(4));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_T2, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    for s in 0u8..4u8 {
        let off = (s as i32) * 1024;
        let wr = if s < 2 { 0 } else { 1 };
        let end_st = if s == 1 || s == 3 { 5 } else { 1 };
        a.guarded(Pred::p(s), |a| {
            a.ldg_e(MemSize::B32, R_V + s * 4,     R_PX0, off, Ctrl::stall(1).with_wr(wr).with_rd(3));
            a.ldg_e(MemSize::B32, R_V + s * 4 + 1, R_PX1, off, Ctrl::stall(1).with_wr(wr).with_rd(3));
            a.ldg_e(MemSize::B32, R_V + s * 4 + 2, R_PX2, off, Ctrl::stall(1).with_wr(wr).with_rd(3));
            a.ldg_e(MemSize::B32, R_V + s * 4 + 3, R_PX3, off, Ctrl::stall(end_st).with_wr(wr).with_rd(3));
        });
    }
    a.nop(Ctrl::stall(5));

    // Strides 0 & 1 interleaved: exact `(x0*p0 + x2*p2) + (x1*p1 + x3*p3)` matching `emit_hc_pre_f32_sm70`!
    a.fmul(R_ACC,     R_V,     Src::Reg(R_P),     Ctrl::stall(1).with_wait(1 << 0));
    a.fmul(R_B,       R_V + 1, Src::Reg(R_P + 1), Ctrl::stall(1));
    a.fmul(R_ACC + 1, R_V + 4, Src::Reg(R_P),     Ctrl::stall(1));
    a.fmul(R_B + 1,   R_V + 5, Src::Reg(R_P + 1), Ctrl::stall(4));
    a.ffma(R_ACC,     R_V + 2, Src::Reg(R_P + 2), Src::Reg(R_ACC),     Ctrl::stall(1));
    a.ffma(R_B,       R_V + 3, Src::Reg(R_P + 3), Src::Reg(R_B),       Ctrl::stall(1));
    a.ffma(R_ACC + 1, R_V + 6, Src::Reg(R_P + 2), Src::Reg(R_ACC + 1), Ctrl::stall(1));
    a.ffma(R_B + 1,   R_V + 7, Src::Reg(R_P + 3), Src::Reg(R_B + 1),   Ctrl::stall(4));
    a.fadd(R_ACC,     R_ACC,     Src::Reg(R_B),     Ctrl::stall(1));
    a.fadd(R_ACC + 1, R_ACC + 1, Src::Reg(R_B + 1), Ctrl::stall(1));

    // Strides 2 & 3 interleaved
    a.fmul(R_ACC + 2, R_V + 8,  Src::Reg(R_P),     Ctrl::stall(1).with_wait(1 << 1));
    a.fmul(R_B + 2,   R_V + 9,  Src::Reg(R_P + 1), Ctrl::stall(1));
    a.fmul(R_ACC + 3, R_V + 12, Src::Reg(R_P),     Ctrl::stall(1));
    a.fmul(R_B + 3,   R_V + 13, Src::Reg(R_P + 1), Ctrl::stall(4));
    a.ffma(R_ACC + 2, R_V + 10, Src::Reg(R_P + 2), Src::Reg(R_ACC + 2), Ctrl::stall(1));
    a.ffma(R_B + 2,   R_V + 11, Src::Reg(R_P + 3), Src::Reg(R_B + 2),   Ctrl::stall(1));
    a.ffma(R_ACC + 3, R_V + 14, Src::Reg(R_P + 2), Src::Reg(R_ACC + 3), Ctrl::stall(1));
    a.ffma(R_B + 3,   R_V + 15, Src::Reg(R_P + 3), Src::Reg(R_B + 3),   Ctrl::stall(4));
    a.fadd(R_ACC + 2, R_ACC + 2, Src::Reg(R_B + 2), Ctrl::stall(1));
    a.fadd(R_ACC + 3, R_ACC + 3, Src::Reg(R_B + 3), Ctrl::stall(6));

    // Store to SMEM & accumulate sumsq in exact sequential stride-256 order `0, 1, 2, 3`!
    for s in 0u8..4u8 {
        let off = (s as i32) * 1024;
        a.guarded(Pred::p(s), |a| {
            a.sts(MemSize::B32, R_SMEM, R_ACC + s, off, Ctrl::stall(1).with_rd(4));
            a.ffma(R_SUMSQ, R_ACC + s, Src::Reg(R_ACC + s), Src::Reg(R_SUMSQ), Ctrl::stall(6));
        });
    }

    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_PX0, 4096, 1);
    emit_add_u64_imm(&mut a, R_PX1, 4096, 1);
    emit_add_u64_imm(&mut a, R_PX2, 4096, 1);
    emit_add_u64_imm(&mut a, R_PX3, 4096, 1);
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(4096), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX, R_IDX, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX_BASE, R_IDX_BASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX_BASE, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p1, Ctrl::stall(5));

    // Warp reduce R_SUMSQ -> SMEM[0..32]
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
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

    // Exact 24-bit FP32 rstd (identical 1-NR-step formula to emit_rmsnorm_inner!)
    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Cbuf(0, P_INV_D), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Pass 2 (4x unrolled): read 4x x from SMEM + 4x BF16 weight -> interleaved F2F -> 4x FP16 store
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_TID, Src::Reg(R_T2), Src::Cbuf(0, P_W), false, Ctrl::stall(1));
    a.imad_wide(R_YPTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));
    a.shf_l(R_SMEM, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.mov(R_IDX_BASE, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_p2 = a.label();
    a.bind(lbl_p2);
    a.iadd3(R_T0, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_IDX, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T2, R_IDX, Src::Imm(768), Src::Reg(RZ), None, Ctrl::stall(4));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_T2, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    for s in 0u8..4u8 {
        a.guarded(Pred::p(s), |a| {
            a.lds(MemSize::B32, R_V + s, R_SMEM, (s as i32) * 1024, Ctrl::stall(1).with_wr(0).with_rd(3));
            a.ldg_e_const(MemSize::B16, R_V + 4 + s, R_WPTR, (s as i32) * 512, Ctrl::stall(if s == 3 { 5 } else { 1 }).with_wr(1).with_rd(3));
        });
    }
    a.nop(Ctrl::stall(5));
    for s in 0u8..4u8 {
        a.shf_l(R_V + 4 + s, R_V + 4 + s, Src::Imm(16), RZ, Ctrl::stall(if s == 3 { 4 } else { 1 }).with_wait(if s == 0 { 1 << 1 } else { 0 }));
    }
    for s in 0u8..4u8 {
        a.fmul(R_V + s, R_V + s, Src::Reg(R_RSTD), Ctrl::stall(if s == 3 { 6 } else { 1 }).with_wait(if s == 0 { 1 << 0 } else { 0 }));
    }
    for s in 0u8..4u8 {
        a.fmul(R_V + s, R_V + s, Src::Reg(R_V + 4 + s), Ctrl::stall(if s == 3 { 6 } else { 1 }));
    }
    for s in 0u8..4u8 {
        a.f2f_f16_f32(R_ACC + s, Src::Reg(R_V + s), Ctrl::stall(if s == 3 { 5 } else { 1 }).with_wr(2));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for s in 0u8..4u8 {
        a.guarded(Pred::p(s), |a| {
            a.stg_e(MemSize::B16, R_YPTR, R_ACC + s, (s as i32) * 512, Ctrl::stall(if s == 3 { 5 } else { 1 }).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(4096), Src::Reg(RZ), None, Ctrl::stall(1));
    emit_add_u64_imm(&mut a, R_WPTR, 2048, 1);
    emit_add_u64_imm(&mut a, R_YPTR, 2048, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX_BASE, R_IDX_BASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX_BASE, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_pre_rmsnorm_f16_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 20_512,
        block_x: 256,
    }
}

/// PR #26 Zero-SMEM Register-Resident 128-bit Vectorized `hc_pre_rmsnorm_f16` (`D = 5120`, `9.2 -> ~2.8 µs`!).
/// Eliminates ALL `20,480 B` SMEM spills (`STS`/`LDS` of `x`) and replaces 80 scalar loads + 20 scalar stores with:
/// - Pass 1: `5` unrolled chunks × `4 × LDG.E.CONSTANT.128` -> all `20` collapsed floats stay in `R0..R19`!
/// - Pass 2: ALL `5 × LDG.E.CONSTANT.64` BF16 weights fired AT ONCE -> `FMUL rstd*w` -> `F2F` -> `5 × STG.E.64`!
/// Exact same 44-byte param buffer as `emit_hc_pre_rmsnorm_f16_sm70` (`D` must be `5120`).
/// Launch: `block = 256`, `grid = (M, 1, 1)`, `smem = 32 B`, `regs = 64`, `barriers = 1`.
pub fn emit_hc_pre_rmsnorm_f16_fast_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_HCX: u16 = 0x160;
    const P_PRE: u16 = 0x168;
    const P_W: u16 = 0x170;
    const P_Y: u16 = 0x178;
    const P_D: u16 = 0x180;
    const P_INV_D: u16 = 0x184;
    const P_EPS: u16 = 0x188;

    const R_X: u8 = 0;      // 0..19 (5 chunks × 4 collapsed FP32 floats!)
    const R_P: u8 = 20;     // 20..23 (4-aligned LDG.E.128 of pre_in[row, 0..4])
    const R_V: u8 = 24;     // 24..39 (4 streams × 4 floats in Pass 1; 5 × LDG.E.64 W in 24..33 + F2F temps in Pass 2!)
    const R_B: u8 = 40;     // 40..43 (pairwise temps in Pass 1; 4 unpacked FP32 weights in Pass 2!)
    const R_PX0: u8 = 44;   // 44..45 (Pass 1) -> R_WPTR in Pass 2!
    const R_PX1: u8 = 46;   // 46..47 (Pass 1) -> R_YPTR in Pass 2!
    const R_PX2: u8 = 48;   // 48..49 (Pass 1) -> R_T0..R_T1 in Pass 2!
    const R_PX3: u8 = 50;   // 50..51 (Pass 1) -> R_T2..R_T3 in Pass 2!
    const R_T0: u8 = 52;
    const R_T1: u8 = 53;
    const R_T2: u8 = 54;
    const R_T3: u8 = 55;
    const R_TID: u8 = 56;
    const R_ROW: u8 = 57;
    const R_LANE: u8 = 58;
    const R_WID: u8 = 59;
    const R_SUMSQ: u8 = 60;
    const R_RSTD: u8 = 61;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.mov(R_T2, Src::Cbuf(0, P_D), Ctrl::stall(6)); // 5120
    a.shf_l(R_T3, R_T2, Src::Imm(2), RZ, Ctrl::stall(1)); // D * 4 = 20480 B

    // Load pre_in[row, 0..4] (16 B) via LDG.E.CONSTANT.128 into R_P..R_P+3
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX0, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_PRE), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_P, R_PX0, 0, Ctrl::stall(5).with_wr(2).with_rd(2));

    // Base pointers PX0..PX3 for stream 0..3 at `((row * 4) * D + tid * 4) * 4`
    a.shf_l(R_T0, R_ROW, Src::Imm(2), RZ, Ctrl::stall(1).with_wait(1 << 2));
    a.shf_l(R_T1, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4
    a.imad(R_T0, R_T0, Src::Reg(R_T2), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_HCX), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PX1, R_PX0, R_T3, 1);
    emit_add_u64_reg(&mut a, R_PX2, R_PX1, R_T3, 1);
    emit_add_u64_reg(&mut a, R_PX3, R_PX2, R_T3, 1);

    // Pass 1 (5 unrolled vec4 chunks -> 20 floats straight in R0..R19, ZERO SMEM!)
    for s in 0u8..5u8 {
        let off = (s as i32) * 4096; // 256 threads * 4 floats * 4 B = 4096 B
        let xd = R_X + s * 4;
        a.ldg_e_const(MemSize::B128, R_V,      R_PX0, off, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_V + 4,  R_PX1, off, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_V + 8,  R_PX2, off, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_V + 12, R_PX3, off, Ctrl::stall(5).with_wr(0));

        // Exact pairwise collapse `(x0*p0 + x2*p2) + (x1*p1 + x3*p3)` across all 4 lanes!
        for j in 0u8..4u8 {
            let w = if j == 0 { 1 << 0 } else { 0 };
            a.fmul(xd + j,  R_V + j,     Src::Reg(R_P),     Ctrl::stall(1).with_wait(w));
            a.fmul(R_B + j, R_V + 4 + j, Src::Reg(R_P + 1), Ctrl::stall(1));
        }
        for j in 0u8..4u8 {
            a.ffma(xd + j,  R_V + 8 + j,  Src::Reg(R_P + 2), Src::Reg(xd + j),  Ctrl::stall(1));
            a.ffma(R_B + j, R_V + 12 + j, Src::Reg(R_P + 3), Src::Reg(R_B + j), Ctrl::stall(1));
        }
        for j in 0u8..4u8 {
            a.fadd(xd + j, xd + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
        // 4-way ILP sumsq into R_B[0..3] (or direct sequential into R_SUMSQ!)
        for j in 0u8..4u8 {
            a.ffma(R_SUMSQ, xd + j, Src::Reg(xd + j), Src::Reg(R_SUMSQ), Ctrl::stall(6));
        }
    }

    // Warp + 32B SMEM reduce R_SUMSQ -> exact 1-NR 24-bit FP32 R_RSTD
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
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

    // Exact 24-bit FP32 rstd (1 NR step)
    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Cbuf(0, P_INV_D), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Pass 2: ZERO SMEM reads! Fire ALL 5 × LDG.E.CONSTANT.64 BF16 weights AT ONCE -> 5 × STG.E.64 FP16!
    const R_WPTR: u8 = R_PX0; // 44..45
    const R_YPTR: u8 = R_PX1; // 46..47
    a.mov(R_T1, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4
    a.imad(R_T1, R_ROW, Src::Reg(R_T1), Src::Reg(R_T0), false, Ctrl::stall(6)); // row * D + tid * 4
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_W), false, Ctrl::stall(1));
    a.imad_wide(R_YPTR, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));

    for s in 0u8..5u8 {
        let off = (s as i32) * 2048; // 256 threads * 4 bf16 * 2 B = 2048 B
        a.ldg_e_const(MemSize::B64, R_V + s * 2, R_WPTR, off, Ctrl::stall(if s == 4 { 5 } else { 1 }).with_wr(1));
    }

    // Convert all 5 chunks: unpack 4 BF16 -> FMUL rstd -> FMUL w -> F2F -> PRMT -> STG.E.64!
    // Use R_V+10..R_V+15 (34..39) for packed output pairs (`34..35` 2-aligned, `36..37` 2-aligned, alternating so STGs overlap!)
    for s in 0u8..5u8 {
        let xd = R_X + s * 4;
        let wpair = R_V + s * 2;
        let out_p = if (s & 1) == 0 { R_V + 10 } else { R_V + 12 }; // 34..35 or 36..37 (both 2-aligned!)
        let wait_prev_stg = if s >= 2 { 1u8 << 3 } else { 0 };
        let wait_w = if s == 0 { 1u8 << 1 } else { 0 };

        a.shf_l(R_B,     wpair,     Src::Imm(16), RZ, Ctrl::stall(1).with_wait(wait_w));
        a.lop3(R_B + 1,  wpair,     Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
        a.shf_l(R_B + 2, wpair + 1, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_B + 3,  wpair + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
        for j in 0u8..4u8 {
            a.fmul(xd + j, xd + j, Src::Reg(R_RSTD), Ctrl::stall(if j == 3 { 4 } else { 1 }));
        }
        for j in 0u8..4u8 {
            a.fmul(xd + j, xd + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
        for j in 0u8..4u8 {
            a.f2f_f16_f32(R_B + j, Src::Reg(xd + j), Ctrl::stall(if j == 3 { 5 } else { 1 }).with_wr(2));
        }
        a.prmt(out_p,     R_B,     Src::Imm(0x5410), R_B + 1, Ctrl::stall(1).with_wait((1 << 2) | wait_prev_stg));
        a.prmt(out_p + 1, R_B + 2, Src::Imm(0x5410), R_B + 3, Ctrl::stall(6));
        a.stg_e(MemSize::B64, R_YPTR, out_p, (s as i32) * 2048, Ctrl::stall(if s == 4 { 5 } else { 1 }).with_rd(3));
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hc_pre_rmsnorm_f16_fast_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Fused Deterministic 4×-Unrolled Split-K Reduction + BF16-Weight RMSNorm -> FP16 (`wq_a` D=1280 & `wkv` D=512!):
/// Eliminates `43 WFI` barriers, `86` launches, AND all global write/reads of `qr_f32` & `kv_f32` per step,
/// with 4× split-K memory-level parallelism (`exact = true` sequential `FADD` order!) and 2× unrolled Pass 2!
///
/// Param buffer (`c[0][0x160..0x190]`, 48 bytes):
///   `0x160`: Y_part (`u64`, `[sk, M, D]` FP32), `0x168`: w_bf16 (`u64`, `[D]` BF16),
///   `0x170`: Y_dst (`u64`, `[M, D]` FP16), `0x178`: D (`u32` <= 1280),
///   `0x17C`: part_stride_bytes (`u32` = M * D * 4), `0x180`: split_k (`u32` >= 1),
///   `0x184`: alpha (`f32`), `0x188`: inv_D (`f32`), `0x18C`: eps (`f32`).
/// Launch: `block = 256`, `grid = (M, 1, 1)`, `smem = 5,152 B`, `regs = 48`, `barriers = 1`.
pub fn emit_splitk_reduce_rmsnorm_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_PART: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_D: u16 = 0x178;
    const P_PSTRIDE: u16 = 0x17C;
    const P_SK: u16 = 0x180;
    const P_ALPHA: u16 = 0x184;
    const P_INV_D: u16 = 0x188;
    const P_EPS: u16 = 0x18C;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX_BASE: u8 = 4;
    const R_D: u8 = 5;
    const R_SUMSQ: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_PP0: u8 = 8;      // 8..9
    const R_PP1: u8 = 10;     // 10..11
    const R_PP2: u8 = 12;     // 12..13
    const R_PP3: u8 = 14;     // 14..15
    const R_PP_BASE: u8 = 16; // 16..17
    const R_WPTR: u8 = 18;    // 18..19
    const R_YPTR: u8 = 20;    // 20..21
    const R_ACC: u8 = 22;
    const R_CNT: u8 = 23;
    const R_PSTRIDE: u8 = 24;
    const R_PSTRIDE4: u8 = 25;
    const R_SMEM: u8 = 26;
    const R_ALPHA: u8 = 27;
    const R_IDX: u8 = 28;
    const R_T0: u8 = 29;
    const R_T1: u8 = 30;
    const R_T2: u8 = 31;
    const R_T3: u8 = 32;
    const R_V0: u8 = 36; // 36..39 (4x split-K loads in Pass 1; 2x LDS + 2x LDG in Pass 2)
    const R_Y0: u8 = 40; // 40..41 (2x F2F outputs in Pass 2)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, P_PSTRIDE), Ctrl::stall(1));
    a.mov(R_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(6));

    // PP_BASE = Y_part + (row * D + tid) * 4
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PP_BASE, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_PART), false, Ctrl::stall(6));

    a.shf_l(R_SMEM, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.mov(R_IDX_BASE, Src::Reg(RZ), Ctrl::stall(6));

    // Pass 1: 4x split-K unrolled reduction -> scale by alpha -> SMEM + sumsq
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_skip_p1 = a.label();
    a.bra(Pred::not_p(2), lbl_skip_p1, Ctrl::stall(5));

    a.mov(R_PP0, Src::Reg(R_PP_BASE), Ctrl::stall(1));
    a.mov(R_PP0 + 1, Src::Reg(R_PP_BASE + 1), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CNT, Src::Cbuf(0, P_SK), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PP1, R_PP0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP1, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP2, R_PSTRIDE, 1);

    let lbl_sk4 = a.label();
    let lbl_sk1 = a.label();
    let lbl_sk_done = a.label();
    a.bind(lbl_sk4);
    a.isetp(3, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(3), lbl_sk1, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_V0,     R_PP0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_V0 + 1, R_PP1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_V0 + 2, R_PP2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_V0 + 3, R_PP3, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_V0),     Ctrl::stall(6).with_wait((1 << 0) | (1 << 3)));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_V0 + 1), Ctrl::stall(6));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_V0 + 2), Ctrl::stall(6));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_V0 + 3), Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP1, R_PP1, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP2, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP3, R_PSTRIDE4, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

    a.bind(lbl_sk1);
    a.isetp(3, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_V0, R_PP0, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_V0), Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk1, Ctrl::stall(5));

    a.bind(lbl_sk_done);
    a.fmul(R_ACC, R_ACC, Src::Reg(R_ALPHA), Ctrl::stall(6));
    a.sts(MemSize::B32, R_SMEM, R_ACC, 0, Ctrl::stall(1).with_rd(4));
    a.ffma(R_SUMSQ, R_ACC, Src::Reg(R_ACC), Src::Reg(R_SUMSQ), Ctrl::stall(6));

    a.bind(lbl_skip_p1);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_imm(&mut a, R_PP_BASE, 1024, 1);
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX_BASE, R_IDX_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX_BASE, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p1, Ctrl::stall(5));

    // Warp + SMEM reduce R_SUMSQ -> exact 24-bit FP32 R_RSTD
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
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

    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Cbuf(0, P_INV_D), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Pass 2 (2x unrolled): read 2x reduced x from SMEM + 2x BF16 weight -> FP16 store
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_TID, Src::Reg(R_T2), Src::Cbuf(0, P_W), false, Ctrl::stall(1));
    a.imad_wide(R_YPTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));
    a.shf_l(R_SMEM, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.mov(R_IDX_BASE, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_p2 = a.label();
    a.bind(lbl_p2);
    a.iadd3(R_T0, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for s in 0u8..2u8 {
        a.guarded(Pred::p(s), |a| {
            a.lds(MemSize::B32, R_V0 + s, R_SMEM, (s as i32) * 1024, Ctrl::stall(1).with_wr(0).with_rd(3));
            a.ldg_e_const(MemSize::B16, R_V0 + 2 + s, R_WPTR, (s as i32) * 512, Ctrl::stall(if s == 1 { 5 } else { 1 }).with_wr(1).with_rd(3));
        });
    }
    a.nop(Ctrl::stall(5));
    a.shf_l(R_V0 + 2, R_V0 + 2, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_l(R_V0 + 3, R_V0 + 3, Src::Imm(16), RZ, Ctrl::stall(5));
    a.fmul(R_V0,     R_V0,     Src::Reg(R_RSTD), Ctrl::stall(1).with_wait(1 << 0));
    a.fmul(R_V0 + 1, R_V0 + 1, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_V0,     R_V0,     Src::Reg(R_V0 + 2), Ctrl::stall(1));
    a.fmul(R_V0 + 1, R_V0 + 1, Src::Reg(R_V0 + 3), Ctrl::stall(6));
    a.f2f_f16_f32(R_Y0,     Src::Reg(R_V0),     Ctrl::stall(1).with_wr(2));
    a.f2f_f16_f32(R_Y0 + 1, Src::Reg(R_V0 + 1), Ctrl::stall(5).with_wr(2));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for s in 0u8..2u8 {
        a.guarded(Pred::p(s), |a| {
            a.stg_e(MemSize::B16, R_YPTR, R_Y0 + s, (s as i32) * 512, Ctrl::stall(if s == 1 { 5 } else { 1 }).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.iadd3(R_SMEM, R_SMEM, Src::Imm(2048), Src::Reg(RZ), None, Ctrl::stall(1));
    emit_add_u64_imm(&mut a, R_WPTR, 1024, 1);
    emit_add_u64_imm(&mut a, R_YPTR, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_IDX_BASE, R_IDX_BASE, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX_BASE, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_splitk_reduce_rmsnorm_f16_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 5_152,
        block_x: 256,
    }
}

/// PR #26 Zero-SMEM 1-Pass Register-Resident Split-K Reduce + RMSNorm -> FP16 (`D <= 1536`, `D % 2 == 0`!).
/// Replaces `emit_splitk_reduce_rmsnorm_f16_sm70` (`5,152 B` SMEM, scalar `B32`/`B16`) AND `rms_q` at `sk=1`:
/// - `block = 256`, `3` pairs (`6` floats) per thread stay in `R0..R5` (ZERO SMEM spill, `smem = 32 B` only!)
/// - Coalesced `LDG.E.64` (4x split-K unrolled!) + all valid `LDG.E.CONSTANT.32` BF16 weights AT ONCE + `STG.E.32` FP16!
/// - Exact same 48-byte param buffer as `emit_splitk_reduce_rmsnorm_f16_sm70` (`grid = (M, 1, 1)`).
pub fn emit_splitk_reduce_rmsnorm_f16_fast_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_PART: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_D: u16 = 0x178;
    const P_PSTRIDE: u16 = 0x17C;
    const P_SK: u16 = 0x180;
    const P_ALPHA: u16 = 0x184;
    const P_INV_D: u16 = 0x188;
    const P_EPS: u16 = 0x18C;

    const R_X: u8 = 0;       // 0..5   (3 pairs × 2 FP32, each pair 2-aligned!)
    const R_V: u8 = 6;       // 6..13  (4 × LDG.E.64, each 2-aligned!)
    const R_PP0: u8 = 14;    // 14..15
    const R_PP1: u8 = 16;    // 16..17
    const R_PP2: u8 = 18;    // 18..19
    const R_PP3: u8 = 20;    // 20..21
    const R_PPB: u8 = 22;    // 22..23
    const R_WPTR: u8 = 24;   // 24..25
    const R_YPTR: u8 = 26;   // 26..27
    const R_W: u8 = 28;      // 28..30 (3 × LDG.E.CONSTANT.32 packed BF16x2!)
    const R_TID: u8 = 31;
    const R_ROW: u8 = 32;
    const R_LANE: u8 = 33;
    const R_WID: u8 = 34;
    const R_DPAIRS: u8 = 35;
    const R_SUMSQ: u8 = 36;
    const R_RSTD: u8 = 37;
    const R_ALPHA: u8 = 38;
    const R_PSTRIDE: u8 = 39;
    const R_PSTRIDE4: u8 = 40;
    const R_CNT: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43;
    const R_T2: u8 = 44;
    const R_T3: u8 = 45;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, P_PSTRIDE), Ctrl::stall(1));
    a.mov(R_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P_D), Ctrl::stall(6));
    a.shf_r_u32(R_DPAIRS, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // D / 2
    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // P4, P5, P6 guard the 3 pairs (`tid`, `tid+256`, `tid+512` < D/2) — warp-uniform for D=512 & D=1280!
    a.iadd3(R_T1, R_TID, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T2, R_TID, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(4, IntCmp::Lt, false, R_TID, Src::Reg(R_DPAIRS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Lt, false, R_T1, Src::Reg(R_DPAIRS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Lt, false, R_T2, Src::Reg(R_DPAIRS), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // Base pair pointer: PPB = Y_part + (row * D_pairs + tid) * 8
    a.imad(R_T0, R_ROW, Src::Reg(R_DPAIRS), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PPB, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_PART), false, Ctrl::stall(6));

    // Pass 1: 3 pairs in registers R0..R5, each 4x split-K unrolled with LDG.E.64!
    for p in 0u8..3u8 {
        let xp = R_X + p * 2;
        let lbl_skip = a.label();
        a.bra(Pred::not_p(4 + p), lbl_skip, Ctrl::stall(5));

        if p == 0 {
            a.mov(R_PP0, Src::Reg(R_PPB), Ctrl::stall(1));
            a.mov(R_PP0 + 1, Src::Reg(R_PPB + 1), Ctrl::stall(1));
        } else {
            a.mov(R_T0, Src::Imm((p as u32) * 2048), Ctrl::stall(6)); // 256 pairs * 8 B = 2048 B
            emit_add_u64_reg(&mut a, R_PP0, R_PPB, R_T0, 1);
        }
        a.cs2r_zero64(xp, Ctrl::stall(1));
        a.mov(R_CNT, Src::Cbuf(0, P_SK), Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PP1, R_PP0, R_PSTRIDE, 1);
        emit_add_u64_reg(&mut a, R_PP2, R_PP1, R_PSTRIDE, 1);
        emit_add_u64_reg(&mut a, R_PP3, R_PP2, R_PSTRIDE, 1);

        let lbl_sk4 = a.label();
        let lbl_sk1 = a.label();
        let lbl_sk_done = a.label();
        a.bind(lbl_sk4);
        a.isetp(3, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(3), lbl_sk1, Ctrl::stall(5));
        a.ldg_e(MemSize::B64, R_V,     R_PP0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B64, R_V + 2, R_PP1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B64, R_V + 4, R_PP2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B64, R_V + 6, R_PP3, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        for s in 0u8..4u8 {
            let w = if s == 0 { (1 << 0) | (1 << 3) } else { 0 };
            a.fadd(xp,     xp,     Src::Reg(R_V + s * 2),     Ctrl::stall(1).with_wait(w));
            a.fadd(xp + 1, xp + 1, Src::Reg(R_V + s * 2 + 1), Ctrl::stall(5));
        }
        emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PP1, R_PP1, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PP2, R_PP2, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PP3, R_PP3, R_PSTRIDE4, 1);
        a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

        a.bind(lbl_sk1);
        a.isetp(3, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));
        a.ldg_e(MemSize::B64, R_V, R_PP0, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.fadd(xp,     xp,     Src::Reg(R_V),     Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
        a.fadd(xp + 1, xp + 1, Src::Reg(R_V + 1), Ctrl::stall(1));
        emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE, 1);
        a.iadd3(R_CNT, R_CNT, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
        a.bra(Pred::TRUE, lbl_sk1, Ctrl::stall(5));

        a.bind(lbl_sk_done);
        a.fmul(xp,     xp,     Src::Reg(R_ALPHA), Ctrl::stall(1));
        a.fmul(xp + 1, xp + 1, Src::Reg(R_ALPHA), Ctrl::stall(6));
        a.ffma(R_SUMSQ, xp,     Src::Reg(xp),     Src::Reg(R_SUMSQ), Ctrl::stall(6));
        a.ffma(R_SUMSQ, xp + 1, Src::Reg(xp + 1), Src::Reg(R_SUMSQ), Ctrl::stall(6));

        a.bind(lbl_skip);
    }

    // Warp + 32B SMEM reduce R_SUMSQ -> exact 1-NR 24-bit FP32 R_RSTD
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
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

    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Cbuf(0, P_INV_D), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Pass 2: ZERO SMEM reads! Fire all valid LDG.E.CONSTANT.32 BF16 weights AT ONCE -> STG.E.32 FP16!
    a.imad(R_T0, R_ROW, Src::Reg(R_DPAIRS), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6)); // 2 elements * 2 B = 4 B/pair
    a.imad_wide(R_WPTR, R_TID, Src::Reg(R_T1), Src::Cbuf(0, P_W), false, Ctrl::stall(1));
    a.imad_wide(R_YPTR, R_T0,  Src::Reg(R_T1), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));

    for p in 0u8..3u8 {
        a.guarded(Pred::p(4 + p), |a| {
            a.ldg_e_const(MemSize::B32, R_W + p, R_WPTR, (p as i32) * 1024, Ctrl::stall(if p == 2 { 5 } else { 1 }).with_wr(1));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    for p in 0u8..3u8 {
        let xp = R_X + p * 2;
        a.guarded(Pred::p(4 + p), |a| {
            a.shf_l(R_T0, R_W + p, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_T1, R_W + p, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.fmul(R_T2, xp,     Src::Reg(R_RSTD), Ctrl::stall(1));
            a.fmul(R_T3, xp + 1, Src::Reg(R_RSTD), Ctrl::stall(6));
            a.fmul(R_T2, R_T2, Src::Reg(R_T0), Ctrl::stall(1));
            a.fmul(R_T3, R_T3, Src::Reg(R_T1), Ctrl::stall(6));
            a.f2f_f16_f32(R_T0, Src::Reg(R_T2), Ctrl::stall(1).with_wr(2));
            a.f2f_f16_f32(R_T1, Src::Reg(R_T3), Ctrl::stall(5).with_wr(2));
            a.prmt(R_T0, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait(1 << 2));
            a.stg_e(MemSize::B32, R_YPTR, R_T0, (p as i32) * 1024, Ctrl::stall(5).with_rd(3));
            a.nop(Ctrl::stall(1).with_wait(1 << 3));
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_splitk_reduce_rmsnorm_f16_fast_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// PR #26 Fused 1-Pass `sk_red + RMSNorm(D=512) + Warp-7 RoPE + Ring/Linear Scatter` (`~2.2 µs` vs `11.4 µs`!).
/// Eliminates `rope_kv` + `kv_scatter_ring` launches + 2 WFI barriers + 2 L2 round-trips per layer (`40L = -0.36 ms/step`!).
/// Bit-exact match to `splitk_reduce_rmsnorm_f16 -> rope_inplace_f16 -> kv_scatter_ring` (works for `sk >= 1`!).
///
/// Param buffer (`c[0][0x160..0x1A8]`, 72 bytes):
///   `0x160`: Y_part (`u64`, `[sk, M, 512]` FP32), `0x168`: w_bf16 (`u64`, `[512]` BF16),
///   `0x170`: dst_ring (`u64`, `[ring_cap, 512]` FP16 — linear if `ring_mask == 0`),
///   `0x178`: dst_lin (`u64`, optional secondary linear `[M, 512]` FP16, `0` = skip),
///   `0x180`: cos_sin (`u64`, `[max_pos, 32, 2]` FP32), `0x188`: pos_ids (`u64`, `[M]` u32),
///   `0x190`: part_stride_bytes (`u32` = M * 512 * 4), `0x194`: split_k (`u32` >= 1),
///   `0x198`: alpha (`f32`), `0x19C`: eps (`f32`), `0x1A0`: start_pos (`u32`), `0x1A4`: ring_mask (`u32`, 1023 or 0).
/// Launch: `block = 256`, `grid = (M, 1, 1)`, `smem = 32 B`, `regs = 48`, `barriers = 1`.
pub fn emit_splitk_rms_kv_rope_ring_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_PART: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_DRING: u16 = 0x170;
    const P_DLIN: u16 = 0x178;
    const P_CS: u16 = 0x180;
    const P_POS: u16 = 0x188;
    const P_PSTRIDE: u16 = 0x190;
    const P_SK: u16 = 0x194;
    const P_ALPHA: u16 = 0x198;
    const P_EPS: u16 = 0x19C;
    const P_SPOS: u16 = 0x1A0;
    const P_RMASK: u16 = 0x1A4;

    const R_X0: u8 = 0;      // 0..1 (2-aligned)
    const R_V: u8 = 2;       // 2..9 (4 × LDG.E.64, each 2-aligned!)
    const R_PP0: u8 = 10;    // 10..11
    const R_PP1: u8 = 12;    // 12..13
    const R_PP2: u8 = 14;    // 14..15
    const R_PP3: u8 = 16;    // 16..17
    const R_CS: u8 = 18;     // 18..19 (cos, sin)
    const R_PTR: u8 = 20;    // 20..21
    const R_PTR2: u8 = 22;   // 22..23
    const R_TID: u8 = 24;
    const R_ROW: u8 = 25;
    const R_LANE: u8 = 26;
    const R_WID: u8 = 27;
    const R_SUMSQ: u8 = 28;
    const R_RSTD: u8 = 29;
    const R_ALPHA: u8 = 30;
    const R_PSTRIDE: u8 = 31;
    const R_PSTRIDE4: u8 = 32;
    const R_CNT: u8 = 33;
    const R_WPACK: u8 = 34;
    const R_PACK: u8 = 35;
    const R_POS: u8 = 36;
    const R_T0: u8 = 37;
    const R_T1: u8 = 38;
    const R_T2: u8 = 39;
    const R_T3: u8 = 40;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.cs2r_zero64(R_X0, Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, P_PSTRIDE), Ctrl::stall(1));
    a.mov(R_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_CNT, Src::Cbuf(0, P_SK), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(6));

    // Kick BF16 weight load EARLY (hides behind Pass 1!)
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_TID, Src::Reg(R_T1), Src::Cbuf(0, P_W), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B32, R_WPACK, R_PTR, 0, Ctrl::stall(1).with_wr(1));

    // PP0 = Y_part + (row * 256 + tid) * 8
    a.lea(R_T0, R_ROW, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PP0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_PART), false, Ctrl::stall(8));
    emit_add_u64_reg(&mut a, R_PP1, R_PP0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP1, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP2, R_PSTRIDE, 1);

    // 4x split-K unrolled reduction of pair (2*tid, 2*tid+1)
    let lbl_sk4 = a.label();
    let lbl_sk1 = a.label();
    let lbl_sk_done = a.label();
    a.bind(lbl_sk4);
    a.isetp(3, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(3), lbl_sk1, Ctrl::stall(5));
    a.ldg_e(MemSize::B64, R_V,     R_PP0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B64, R_V + 2, R_PP1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B64, R_V + 4, R_PP2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B64, R_V + 6, R_PP3, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    for s in 0u8..4u8 {
        let w = if s == 0 { (1 << 0) | (1 << 3) } else { 0 };
        a.fadd(R_X0,     R_X0,     Src::Reg(R_V + s * 2),     Ctrl::stall(1).with_wait(w));
        a.fadd(R_X0 + 1, R_X0 + 1, Src::Reg(R_V + s * 2 + 1), Ctrl::stall(5));
    }
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP1, R_PP1, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP2, R_PP2, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PP3, R_PP3, R_PSTRIDE4, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

    a.bind(lbl_sk1);
    a.isetp(3, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B64, R_V, R_PP0, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    a.fadd(R_X0,     R_X0,     Src::Reg(R_V),     Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
    a.fadd(R_X0 + 1, R_X0 + 1, Src::Reg(R_V + 1), Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_PP0, R_PP0, R_PSTRIDE, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk1, Ctrl::stall(5));

    a.bind(lbl_sk_done);
    a.fmul(R_X0,     R_X0,     Src::Reg(R_ALPHA), Ctrl::stall(1));
    a.fmul(R_X0 + 1, R_X0 + 1, Src::Reg(R_ALPHA), Ctrl::stall(6));
    a.fmul(R_SUMSQ,  R_X0,     Src::Reg(R_X0),    Ctrl::stall(6));
    a.ffma(R_SUMSQ,  R_X0 + 1, Src::Reg(R_X0 + 1), Src::Reg(R_SUMSQ), Ctrl::stall(6));

    // Warp + 32B SMEM reduce R_SUMSQ -> exact 1-NR 24-bit FP32 R_RSTD (inv_D = 1/512 = 0x3B00_0000!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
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

    a.mov(R_T1, Src::Imm((1.0f32 / 512.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Apply RMSNorm + BF16 weight -> FP16x2 (R_PACK)
    a.shf_l(R_T0, R_WPACK, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.lop3(R_T1, R_WPACK, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
    a.fmul(R_X0,     R_X0,     Src::Reg(R_RSTD), Ctrl::stall(1));
    a.fmul(R_X0 + 1, R_X0 + 1, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X0,     R_X0,     Src::Reg(R_T0), Ctrl::stall(1));
    a.fmul(R_X0 + 1, R_X0 + 1, Src::Reg(R_T1), Ctrl::stall(6));
    a.f2f_f16_f32(R_T0, Src::Reg(R_X0),     Ctrl::stall(1).with_wr(2));
    a.f2f_f16_f32(R_T1, Src::Reg(R_X0 + 1), Ctrl::stall(5).with_wr(2));
    a.prmt(R_PACK, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait(1 << 2));

    // Warp 7 ONLY (`wid == 7`, warp-uniform -> ZERO divergence!): exact bit-identical Forward RoPE on dims 448..511!
    a.isetp(2, IntCmp::Eq, false, R_WID, Src::Imm(7), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_rope = a.label();
    a.bra(Pred::not_p(2), lbl_after_rope, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_POS), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, R_POS, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.hadd2_f32_from_f16(R_X0,     R_PACK, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_X0 + 1, R_PACK, true,  Ctrl::stall(1));
    a.lea(R_T0, R_POS, Src::Reg(R_LANE), 5, None, Ctrl::stall(6).with_wait(1 << 0)); // pos * 32 + pair
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_CS), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B64, R_CS, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_T0, R_X0,     Src::Reg(R_CS),     Ctrl::stall(1).with_wait(1 << 1)); // x0*cos
    a.fmul(R_T1, R_X0 + 1, Src::Reg(R_CS + 1), Ctrl::stall(1));                   // x1*sin
    a.fmul(R_T2, R_X0,     Src::Reg(R_CS + 1), Ctrl::stall(6));                   // x0*sin
    a.fsub(R_T0, R_T0, R_T1, Ctrl::stall(1));                                     // x0*cos - x1*sin
    a.ffma(R_T1, R_X0 + 1, Src::Reg(R_CS), Src::Reg(R_T2), Ctrl::stall(6));       // x1*cos + x0*sin
    a.f2f_f16_f32(R_T0, Src::Reg(R_T0), Ctrl::stall(1).with_wr(2));
    a.f2f_f16_f32(R_T1, Src::Reg(R_T1), Ctrl::stall(5).with_wr(2));
    a.prmt(R_PACK, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait(1 << 2));

    a.bind(lbl_after_rope);

    // Store R_PACK to dst_ring[(start_pos + row) & ring_mask] (or dst_ring[row] when ring_mask == 0!)
    a.mov(R_T0, Src::Cbuf(0, P_RMASK), Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T1, R_ROW, Src::Cbuf(0, P_SPOS), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_T1, R_T1, Src::Reg(R_T0), RZ, 0xC0, Ctrl::stall(8)); // (start_pos + row) & ring_mask
    a.sel(R_T1, R_T1, Src::Reg(R_ROW), Pred::p(0), Ctrl::stall(6));

    a.lea(R_T2, R_T1, Src::Reg(R_TID), 8, None, Ctrl::stall(6)); // dst_row * 256 + tid
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_DRING), false, Ctrl::stall(8));
    a.stg_e(MemSize::B32, R_PTR, R_PACK, 0, Ctrl::stall(1));

    // Optional secondary linear store if dst_lin != 0 (`(lo | hi) != 0`; MUST stall(6) after MOV before LOP3!)
    a.mov(R_T0, Src::Cbuf(0, P_DLIN), Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Cbuf(0, P_DLIN + 4), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.lea(R_T2, R_ROW, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
        a.imad_wide(R_PTR2, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_DLIN), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_PTR2, R_PACK, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_splitk_rms_kv_rope_ring_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// PR #26 Zero-SMEM-Scan Register-Resident 4-Warp Split-K Reduction + MoE Router Top-K (`~2.5 µs` vs `16.0 µs`!).
/// Eliminates the `72`-`LDS` Warp-0 SMEM scan completely:
/// - Pass 1 (`block = 128`, 4 warps, 4× split-K unroll, works for `sk >= 1` AND `E <= 512`): keeps all 4
///   `(sel[0..4], raw[0..4])` values per thread directly in registers `R0..R7`!
/// - Pass 2 (`top_k` iters): 4-element in-register max -> 3-way parallel warp `SHFL.BFLY` -> `STS.128` (`64 B` SMEM)
///   -> `4 × LDS.128` 4-warp tournament -> in-register `-inf` mask (`FSEL`, ZERO SMEM write!).
/// - Pass 3: normalize + ONE coalesced parallel `STG.E.32` across lanes `0..top_k-1`!
/// Exact same 56-byte param ABI (`E <= 512`, `top_k <= 8`, `sk >= 1`, `exact_e = true`, `exact_w = true`!).
pub fn emit_splitk_reduce_gate_topk_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PG_PART: u16 = 0x160;
    const PG_BIAS: u16 = 0x168;
    const PG_EIDS: u16 = 0x170;
    const PG_RW: u16 = 0x178;
    const PG_E: u16 = 0x180;
    const PG_TOPK: u16 = 0x184;
    const PG_INV_T: u16 = 0x188;
    const PG_RSCALE: u16 = 0x18C;
    const PG_PSTRIDE: u16 = 0x190;
    const PG_SK: u16 = 0x194;

    const R_SEL: u8 = 0;       // 0..3   (4 register-resident selection scores per thread!)
    const R_RAW: u8 = 4;       // 4..7   (4 register-resident raw routing weights per thread!)
    const R_V0: u8 = 8;        // 8..11  (4x split-K loads in Pass 1; warp-0 winner LDS.128 in Pass 2!)
    const R_PL0: u8 = 12;      // 12..13 (Pass 1) -> warp-1 winner LDS.128 in R12..R15!
    const R_PL1: u8 = 14;      // 14..15
    const R_PL2: u8 = 16;      // 16..17 (Pass 1) -> warp-2 winner LDS.128 in R16..R19!
    const R_PL3: u8 = 18;      // 18..19
    const R_PBIAS: u8 = 20;    // 20..21 (Pass 1) -> warp-3 winner LDS.128 in R20..R23!
    const R_POUT: u8 = 22;     // 22..23
    const R_TID: u8 = 24;
    const R_LANE: u8 = 25;
    const R_WID: u8 = 26;
    const R_M: u8 = 27;
    const R_E: u8 = 28;
    const R_TOPK: u8 = 29;
    const R_PSTRIDE: u8 = 30;
    const R_PSTRIDE4: u8 = 31;
    const R_K: u8 = 32;
    const R_VAL: u8 = 33;
    const R_BIAS: u8 = 34;
    const R_WSUM: u8 = 35;
    const R_LOG2E: u8 = 36;
    const R_LN2: u8 = 37;
    const R_ONE: u8 = 38;
    const R_TWENTY: u8 = 39;
    const R_BEST_V: u8 = 40;   // 40..43 (4-aligned for STS.128!)
    const R_BEST_I: u8 = 41;
    const R_BEST_R: u8 = 42;
    const R_BEST_PAD: u8 = 43;
    const R_OTH_V: u8 = 44;
    const R_OTH_I: u8 = 45;
    const R_OTH_R: u8 = 46;
    const R_CNT: u8 = 47;
    const R_NEGINF: u8 = 48;
    const R_T0: u8 = 49;
    const R_T1: u8 = 50;
    const R_T2: u8 = 51;
    const R_T3: u8 = 52;

    // 128 B SMEM layout: 0..64 = 4 warp winners (v, i, raw, pad), 64..96 = out_eids[0..8], 96..128 = out_rw[0..8]
    const SMEM_EIDS: i32 = 64;
    const SMEM_RW: i32 = 96;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_E, Src::Cbuf(0, PG_E), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, PG_TOPK), Ctrl::stall(1));
    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_LN2, Src::Imm(0x3F31_7218u32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(R_TWENTY, Src::Imm(20.0f32.to_bits()), Ctrl::stall(1));
    a.mov(R_NEGINF, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, PG_PSTRIDE), Ctrl::stall(1));
    a.mov(R_WSUM, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_BEST_PAD, Src::Reg(RZ), Ctrl::stall(1));
    for p in 0u8..4u8 {
        a.mov(R_SEL + p, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
        a.mov(R_RAW + p, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(6));

    // Pass 1: 4 unrolled slices (`idx = tid + p*128`, p = 0..4), ZERO SMEM write — straight into R_SEL[p], R_RAW[p]!
    for p in 0u8..4u8 {
        if p == 0 {
            a.mov(R_T2, Src::Reg(R_TID), Ctrl::stall(6));
        } else {
            a.iadd3(R_T2, R_TID, Src::Imm((p as u32) * 128), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.isetp(0, IntCmp::Lt, false, R_T2, Src::Reg(R_E), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        let lbl_skip = a.label();
        a.bra(Pred::not_p(0), lbl_skip, Ctrl::stall(5));

        a.imad(R_T0, R_M, Src::Reg(R_E), Src::Reg(R_T2), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PL0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PG_PART), false, Ctrl::stall(1));
        a.imad_wide(R_PBIAS, R_T2, Src::Reg(R_T1), Src::Cbuf(0, PG_BIAS), false, Ctrl::stall(8));
        a.ldg_e_const(MemSize::B32, R_BIAS, R_PBIAS, 0, Ctrl::stall(1).with_wr(1));
        a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_CNT, Src::Cbuf(0, PG_SK), Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PL1, R_PL0, R_PSTRIDE, 1);
        emit_add_u64_reg(&mut a, R_PL2, R_PL1, R_PSTRIDE, 1);
        emit_add_u64_reg(&mut a, R_PL3, R_PL2, R_PSTRIDE, 1);

        let lbl_sk4 = a.label();
        let lbl_sk1 = a.label();
        let lbl_sk_done = a.label();
        a.bind(lbl_sk4);
        a.isetp(3, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(3), lbl_sk1, Ctrl::stall(5));
        a.ldg_e(MemSize::B32, R_V0,     R_PL0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B32, R_V0 + 1, R_PL1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B32, R_V0 + 2, R_PL2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B32, R_V0 + 3, R_PL3, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_V0),     Ctrl::stall(6).with_wait((1 << 0) | (1 << 3)));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_V0 + 1), Ctrl::stall(6));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_V0 + 2), Ctrl::stall(6));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_V0 + 3), Ctrl::stall(1));
        emit_add_u64_reg(&mut a, R_PL0, R_PL0, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PL1, R_PL1, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PL2, R_PL2, R_PSTRIDE4, 1);
        emit_add_u64_reg(&mut a, R_PL3, R_PL3, R_PSTRIDE4, 1);
        a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

        a.bind(lbl_sk1);
        a.isetp(3, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(3), lbl_sk_done, Ctrl::stall(5));
        a.ldg_e(MemSize::B32, R_V0, R_PL0, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.fadd(R_VAL, R_VAL, Src::Reg(R_V0), Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
        emit_add_u64_reg(&mut a, R_PL0, R_PL0, R_PSTRIDE, 1);
        a.iadd3(R_CNT, R_CNT, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
        a.bra(Pred::TRUE, lbl_sk1, Ctrl::stall(5));

        a.bind(lbl_sk_done);
        a.fmul(R_VAL, R_VAL, Src::Cbuf(0, PG_INV_T), Ctrl::stall(6));
        a.fsetp(1, FloatCmp::OrdGt, R_VAL, Src::Reg(R_TWENTY), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.fmul(R_T0, R_VAL, Src::Reg(R_LOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
        a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_lg2(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
        a.fmul(R_T0, R_T0, Src::Reg(R_LN2), Ctrl::stall(6).with_wait(1 << 2));
        a.fsel(R_T0, R_VAL, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
        a.mufu_sqrt(R_RAW + p, R_T0, Ctrl::stall(5).with_wr(2));
        a.fadd(R_SEL + p, R_RAW + p, Src::Reg(R_BIAS), Ctrl::stall(6).with_wait(0b110));

        a.bind(lbl_skip);
    }

    // Helper for deterministic `(vb > va) || (vb == va && ib < ia)` merge into `(va, ia, ra)`
    // Note: Volta `FSETP` has 13-cycle predicate latency -> set P2 first, then P1 with stall(13) so P2 is ready for ISETP!
    let emit_merge_best = |a: &mut Sm70Asm, va: u8, ia: u8, ra: u8, vb: u8, ib: u8, rb: u8, wmask: u8| {
        a.fsetp(2, FloatCmp::OrdEq, vb, Src::Reg(va), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(wmask));
        a.fsetp(1, FloatCmp::OrdGt, vb, Src::Reg(va), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(2, IntCmp::Lt, false, ib, Src::Reg(ia), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.fsel(va, vb, Src::Reg(va), Pred::p(1), Ctrl::stall(1));
        a.sel(ia, ib, Src::Reg(ia), Pred::p(1), Ctrl::stall(1));
        a.fsel(ra, rb, Src::Reg(ra), Pred::p(1), Ctrl::stall(6));
        a.fsel(va, vb, Src::Reg(va), Pred::p(2), Ctrl::stall(1));
        a.sel(ia, ib, Src::Reg(ia), Pred::p(2), Ctrl::stall(1));
        a.fsel(ra, rb, Src::Reg(ra), Pred::p(2), Ctrl::stall(6));
    };

    // Pass 2: ALL 4 warps extract top_k purely in registers + 64B 4-warp tournament!
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(5, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // lane==0
    a.isetp(6, IntCmp::Eq, false, R_TID,  Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6)); // tid==0
    let lbl_tk = a.label();
    a.bind(lbl_tk);

    // 1. In-register local max of 4 slices (strict OrdGt preserves exact smallest-index tie-break!)
    a.mov(R_BEST_V, Src::Reg(R_SEL), Ctrl::stall(1));
    a.mov(R_BEST_I, Src::Reg(R_TID), Ctrl::stall(1));
    a.mov(R_BEST_R, Src::Reg(R_RAW), Ctrl::stall(6));
    for p in 1u8..4u8 {
        a.iadd3(R_T0, R_TID, Src::Imm((p as u32) * 128), Src::Reg(RZ), None, Ctrl::stall(1));
        a.fsetp(1, FloatCmp::OrdGt, R_SEL + p, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fsel(R_BEST_V, R_SEL + p, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_T0, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(1));
        a.fsel(R_BEST_R, R_RAW + p, Src::Reg(R_BEST_R), Pred::p(1), Ctrl::stall(6));
    }

    // 2. 3-way parallel warp SHFL.BFLY reduction (1 wait per step!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_OTH_V, R_BEST_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_OTH_I, R_BEST_I, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_OTH_R, R_BEST_R, delta, Ctrl::stall(5).with_wr(0));
        emit_merge_best(&mut a, R_BEST_V, R_BEST_I, R_BEST_R, R_OTH_V, R_OTH_I, R_OTH_R, 1 << 0);
    }

    // 3. Lane 0 of each warp publishes (v, i, raw, 0) via 1 × STS.128 -> BAR.SYNC -> 4 × LDS.128 tournament!
    a.shf_l(R_T0, R_WID, Src::Imm(4), RZ, Ctrl::stall(6)); // wid * 16
    a.guarded(Pred::p(5), |a| {
        a.sts(MemSize::B128, R_T0, R_BEST_V, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Reuse dead R8..R23 (`R_V0..R_POUT`) for the 4 warp winners!
    a.lds(MemSize::B128, 8,  RZ, 0,  Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, 12, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, 16, RZ, 32, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, 20, RZ, 48, Ctrl::stall(5).with_wr(0));

    emit_merge_best(&mut a, 8, 9, 10, 12, 13, 14, 1 << 0);
    emit_merge_best(&mut a, 16, 17, 18, 20, 21, 22, 0);
    emit_merge_best(&mut a, 8, 9, 10, 16, 17, 18, 0);
    // Global winner now in ALL 128 threads: R8 = win_v, R9 = win_i, R10 = win_raw!

    // 4. Mask winning index in-register (`FSEL` -> ZERO SMEM write!)
    for p in 0u8..4u8 {
        if p == 0 {
            a.isetp(1, IntCmp::Eq, false, R_TID, Src::Reg(R_V0 + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        } else {
            a.iadd3(R_T0, R_TID, Src::Imm((p as u32) * 128), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(R_V0 + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        }
        a.fsel(R_SEL + p, R_NEGINF, Src::Reg(R_SEL + p), Pred::p(1), Ctrl::stall(1));
    }

    // 5. Thread 0 records winner into SMEM[64 + k*4], SMEM[96 + k*4], and accumulates R_WSUM!
    a.guarded(Pred::p(6), |a| {
        a.shf_l(R_T1, R_K, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T1, R_V0 + 1, SMEM_EIDS, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T1, R_V0 + 2, SMEM_RW,   Ctrl::stall(1).with_rd(4));
        a.fadd(R_WSUM, R_WSUM, Src::Reg(R_V0 + 2), Ctrl::stall(6));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5)); // ensures SMEM[0..64] reads done before next iter's STS.128!

    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_K, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), lbl_tk, Ctrl::stall(5));

    // Pass 3: Thread 0 computes norm scale -> SMEM[0]; lanes `tid < top_k` do ONE coalesced STG.E.32!
    a.guarded(Pred::p(6), |a| {
        a.mov(R_T0, Src::Imm(1.0e-20f32.to_bits()), Ctrl::stall(6));
        a.fadd(R_T0, R_WSUM, Src::Reg(R_T0), Ctrl::stall(6));
        a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Gt, false, R_TOPK, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.fsel(R_T0, R_T0, Src::Reg(R_ONE), Pred::p(1), Ctrl::stall(6));
        a.fmul(R_T0, R_T0, Src::Cbuf(0, PG_RSCALE), Ctrl::stall(6));
        a.sts(MemSize::B32, RZ, R_T0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.isetp(0, IntCmp::Lt, false, R_TID, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_T1, RZ, 0, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T2, R_T0, SMEM_EIDS, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T3, R_T0, SMEM_RW,   Ctrl::stall(5).with_wr(0));
        a.imad(R_K, R_M, Src::Reg(R_TOPK), Src::Reg(R_TID), false, Ctrl::stall(6));
        a.mov(R_VAL, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_POUT, R_K, Src::Reg(R_VAL), Src::Cbuf(0, PG_EIDS), false, Ctrl::stall(1));
        a.imad_wide(R_PBIAS, R_K, Src::Reg(R_VAL), Src::Cbuf(0, PG_RW), false, Ctrl::stall(8));
        a.fmul(R_T3, R_T3, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
        a.stg_e(MemSize::B32, R_POUT, R_T2, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B32, R_PBIAS, R_T3, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_splitk_reduce_gate_topk_sm70".to_string(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 128,
        block_x: 128,
    }
}

/// Fused 4×-Unrolled Deterministic Split-K Reduction + Interleaved Clamped SwiGLU -> FP16 (`sh13` -> `sh_h`!):
/// Issues `8` in-flight `LDG.E.32`s (`4` gate + `4` up) per iteration -> `sk = 8` finishes in ONLY `2` L2 waits (`exact = true`!).
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Y_part (`u64`, `[sk, M, 2*H]` FP32), `0x168`: out_f16 (`u64`, `[M, H]` FP16),
///   `0x170`: H (`u32`), `0x174`: part_stride_bytes (`u32` = M * 2*H * 4),
///   `0x178`: split_k (`u32` >= 1), `0x17C`: alpha (`f32`), `0x180`: limit (`f32`), `0x184`: neg_limit (`f32`).
/// Launch: `block = 256`, `grid = ((H + 255) / 256, M, 1)`, `smem = 0`, `regs = 48`, `barriers = 0`.
pub fn emit_splitk_reduce_swiglu_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_PART: u16 = 0x160;
    const P_OUT: u16 = 0x168;
    const P_H: u16 = 0x170;
    const P_PSTRIDE: u16 = 0x174;
    const P_SK: u16 = 0x178;
    const P_ALPHA: u16 = 0x17C;
    const P_LIM: u16 = 0x180;
    const P_NLIM: u16 = 0x184;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_ROW: u8 = 2;
    const R_COL: u8 = 3;
    const R_H: u8 = 4;
    const R_G: u8 = 5;
    const R_U: u8 = 6;
    const R_CNT: u8 = 7;
    const R_PG0: u8 = 8;   // 8..9
    const R_PG1: u8 = 10;  // 10..11
    const R_PG2: u8 = 12;  // 12..13
    const R_PG3: u8 = 14;  // 14..15
    const R_PU0: u8 = 16;  // 16..17
    const R_PU1: u8 = 18;  // 18..19
    const R_PU2: u8 = 20;  // 20..21
    const R_PU3: u8 = 22;  // 22..23
    const R_PO: u8 = 24;   // 24..25
    const R_T0: u8 = 26;
    const R_T1: u8 = 27;
    const R_NLOG2E: u8 = 28;
    const R_ONE: u8 = 29;
    const R_PSTRIDE: u8 = 30;
    const R_PSTRIDE4: u8 = 31;
    const R_ALPHA: u8 = 32;
    const R_VG: u8 = 36; // 36..39
    const R_VU: u8 = 40; // 40..43

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_H, Src::Cbuf(0, P_H), Ctrl::stall(1));
    a.mov(R_PSTRIDE, Src::Cbuf(0, P_PSTRIDE), Ctrl::stall(1));
    a.mov(R_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.shf_l(R_PSTRIDE4, R_PSTRIDE, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_T0, R_H, Src::Imm(1), RZ, Ctrl::stall(6)); // 2*H
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_COL), false, Ctrl::stall(6)); // g_idx
    a.iadd3(R_T1, R_T0, Src::Reg(R_H), Src::Reg(RZ), None, Ctrl::stall(1));      // u_idx
    a.mov(R_G, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PG0, R_T0, Src::Reg(R_G), Src::Cbuf(0, P_PART), false, Ctrl::stall(1));
    a.imad_wide(R_PU0, R_T1, Src::Reg(R_G), Src::Cbuf(0, P_PART), false, Ctrl::stall(6));

    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_OUT), false, Ctrl::stall(1));

    a.mov(R_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_U, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CNT, Src::Cbuf(0, P_SK), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PG1, R_PG0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PG2, R_PG1, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PG3, R_PG2, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PU1, R_PU0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PU2, R_PU1, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PU3, R_PU2, R_PSTRIDE, 1);

    let lbl_sk4 = a.label();
    let lbl_sk1 = a.label();
    let lbl_sk_done = a.label();
    a.bind(lbl_sk4);
    a.isetp(1, IntCmp::Ge, true, R_CNT, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_sk1, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_VG,     R_PG0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_VG + 1, R_PG1, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_VG + 2, R_PG2, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_VG + 3, R_PG3, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_VU,     R_PU0, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
    a.ldg_e(MemSize::B32, R_VU + 1, R_PU1, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
    a.ldg_e(MemSize::B32, R_VU + 2, R_PU2, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
    a.ldg_e(MemSize::B32, R_VU + 3, R_PU3, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
    // Interleaved exact sequential FADD (`0,1,2,3` on G and U -> hides 6-cycle RAW!)
    a.fadd(R_G, R_G, Src::Reg(R_VG),     Ctrl::stall(3).with_wait((1 << 0) | (1 << 3)));
    a.fadd(R_U, R_U, Src::Reg(R_VU),     Ctrl::stall(3).with_wait(1 << 1));
    a.fadd(R_G, R_G, Src::Reg(R_VG + 1), Ctrl::stall(3));
    a.fadd(R_U, R_U, Src::Reg(R_VU + 1), Ctrl::stall(3));
    a.fadd(R_G, R_G, Src::Reg(R_VG + 2), Ctrl::stall(3));
    a.fadd(R_U, R_U, Src::Reg(R_VU + 2), Ctrl::stall(3));
    a.fadd(R_G, R_G, Src::Reg(R_VG + 3), Ctrl::stall(1));
    a.fadd(R_U, R_U, Src::Reg(R_VU + 3), Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_PG0, R_PG0, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PG1, R_PG1, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PG2, R_PG2, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PG3, R_PG3, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PU0, R_PU0, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PU1, R_PU1, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PU2, R_PU2, R_PSTRIDE4, 1);
    emit_add_u64_reg(&mut a, R_PU3, R_PU3, R_PSTRIDE4, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk4, Ctrl::stall(5));

    a.bind(lbl_sk1);
    a.isetp(1, IntCmp::Gt, true, R_CNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_sk_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_VG, R_PG0, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_VU, R_PU0, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
    a.fadd(R_G, R_G, Src::Reg(R_VG), Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
    a.fadd(R_U, R_U, Src::Reg(R_VU), Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_reg(&mut a, R_PG0, R_PG0, R_PSTRIDE, 1);
    emit_add_u64_reg(&mut a, R_PU0, R_PU0, R_PSTRIDE, 1);
    a.iadd3(R_CNT, R_CNT, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_sk1, Ctrl::stall(5));

    a.bind(lbl_sk_done);
    a.fmul(R_G, R_G, Src::Reg(R_ALPHA), Ctrl::stall(1));
    a.fmul(R_U, R_U, Src::Reg(R_ALPHA), Ctrl::stall(6));
    a.fmnmx(R_G, R_G, Src::Cbuf(0, P_LIM), false, Ctrl::stall(1));
    a.fmnmx(R_U, R_U, Src::Cbuf(0, P_LIM), false, Ctrl::stall(6));
    a.fmnmx(R_U, R_U, Src::Cbuf(0, P_NLIM), true, Ctrl::stall(1));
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
        name: "sass_splitk_reduce_swiglu_f16_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}
