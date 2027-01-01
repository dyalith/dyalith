//! Pascal `sm_61` (GP102 / GP104 / GP106: GTX 1070 8 GB, Tesla P40 24 GB, Mining P102/P104/P106)
//! Native **`IDP.4A`** EXL3 Trellis GEMV Kernel.
//!
//! **CRITICAL ISA BOUNDARY**:
//! This kernel uses native `IDP.4A.U8.U8` (branchless `mul1` -> signed `int8` `draft_codes4` in
//! `[-127, 124]`) and `IDP.4A.S8.S8` dot products against quantized `int8` activations.
//! It is registered **strictly only** in [`crate::kernels_sm6x::all_sm61_kernels`] — NEVER in
//! `sm_50`, `sm_52`, or `sm_60` (which lack `IDP.4A`).
//!
//! Unlocks fitting 30B `1.9 bpw` EXL3 checkpoints (`~6.5 GiB`) directly inside 8 GB GTX 1070 VRAM
//! with `0` register spills and 4 KiB SMEM activation staging!
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.

use crate::sass_sm6x::{
    CtrlSm6x, GeneratedKernelSm6x, IntCmpSm6x, IntFmtSm6x, LdgCache, LopOp, MemSizeSm6x,
    PascalTarget, PredBoolOp, PredSm6x, Sm6xAsm, SR_CTAID_X, SR_TID_X, RZ,
};

const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_DRAFT_MASK: u32 = 0x4040_4040;
const EXL3_MUL1_DRAFT_BIAS: u32 = 0x8100;
const EXL3_MUL1_I8_SCALE_F32: f32 = 4.0 / 147.816_704_f32;

fn add_param_offset64(
    a: &mut Sm6xAsm,
    dst_lo: u8,
    param_off: u16,
    add_u32: u8,
    tmp_lo: u8,
    tmp_hi: u8,
) {
    a.ld_param64(dst_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.mov_reg(tmp_lo, add_u32, CtrlSm6x::stall(1));
    a.mov_reg(tmp_hi, RZ, CtrlSm6x::alu());
    a.emit_add64_reg64(dst_lo, tmp_lo, tmp_hi);
}

fn mul_add_param64(
    a: &mut Sm6xAsm,
    dst_lo: u8,
    param_off: u16,
    idx: u8,
    stride: u8,
    lo: u8,
    hi: u8,
    t0: u8,
    t1: u8,
    t2: u8,
) {
    a.emit_mul32x32_u64_xmad(lo, hi, idx, stride, t0, t1, t2);
    a.ld_param64(dst_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_reg64(dst_lo, lo, hi);
}

/// Pascal `sm_61`-only native `IDP.4A` EXL3 trellis GEMV (`draft_codes4` signed `int8` path).
///
/// Params at `c[0x0][0x140]` (48 B):
/// - `+0x00`: `p_trellis: u64` (`[K/64][N][rate]` packed `u32` words)
/// - `+0x08`: `p_xq: u64`      (`K` signed `int8` rotated activations)
/// - `+0x10`: `p_xs: u64`      (`K/64` FP32 activation group scales)
/// - `+0x18`: `p_y: u64`       (`N` FP32 output activations)
/// - `+0x20`: `n_rows: u32`
/// - `+0x24`: `k_dim: u32`     (multiple of 64)
/// - `+0x28`: `rate: u32`      (`3..=8`, `1.5..=4.0 bpw`)
///
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_idp4a_sm61() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm61);

    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ROW: u8 = 3;
    const R_SAFE_ROW: u8 = 4;
    const R_N: u8 = 5;
    const R_NG: u8 = 6;
    const R_RATE: u8 = 7;
    const R_G: u8 = 8;
    const R_ROW_STR: u8 = 9;
    const R_PT: u8 = 10;      // 10..11
    const R_PXQ: u8 = 12;     // 12..13
    const R_PXS: u8 = 14;     // 14..15
    const R_PY: u8 = 16;      // 16..17
    const R_TMP64: u8 = 18;   // 18..19
    const R_MULT: u8 = 20;
    const R_DMASK: u8 = 21;   // 0x4040_4040
    const R_DBIAS: u8 = 22;   // 0x8100
    const R_ACC: u8 = 23;
    const R_IDOT: u8 = 24;
    const R_XS: u8 = 25;
    const R_W0: u8 = 26;
    const R_W1: u8 = 27;
    const R_PACK4: u8 = 28;
    const R_XQ4: u8 = 29;
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_T3: u8 = 33;
    const R_T4: u8 = 34;
    const R_SHIFT: u8 = 35;
    const R_STATE: u8 = 36;
    const R_JBASE: u8 = 37;
    const R_SMEM_OFF: u8 = 38;
    const R_SC: u8 = 39;      // EXL3_MUL1_I8_SCALE_F32
    const R_4: u8 = 40;
    const R_MASK16: u8 = 41;
    const R_BYTE: u8 = 42;
    const R_SUB: u8 = 43;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 32, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 36, CtrlSm6x::stall(1));
    a.ld_param32(R_RATE, 40, CtrlSm6x::stall(1));
    a.mov32i(R_MULT, EXL3_MUL1_MULT, CtrlSm6x::stall(1));
    a.mov32i(R_DMASK, EXL3_MUL1_DRAFT_MASK, CtrlSm6x::stall(1));
    a.mov32i(R_DBIAS, EXL3_MUL1_DRAFT_BIAS, CtrlSm6x::stall(1));
    a.mov32i(R_SC, EXL3_MUL1_I8_SCALE_F32.to_bits(), CtrlSm6x::stall(1));
    a.mov32i(R_MASK16, 0xFFFF, CtrlSm6x::stall(1));
    a.mov_imm20(R_4, 4, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_G, RZ, CtrlSm6x::alu().with_wait(0b11));

    // warp = tid >> 5, lane = tid & 31, row = cta * 8 + warp
    a.shr_imm(R_T0, R_TID, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_CTA, R_T0, 3, false, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_ROW, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.iadd_imm(R_SAFE_ROW, R_N, -1, CtrlSm6x::alu());
    a.guarded(PredSm6x::p(0), |a| {
        a.mov_reg(R_SAFE_ROW, R_ROW, CtrlSm6x::alu());
    });

    // ng = K >> 6; row_stride_bytes = rows * rate * 4
    a.shr_imm(R_NG, R_NG, 6, false, CtrlSm6x::stall(1));
    a.emit_mul32_add_xmad(R_ROW_STR, R_N, R_RATE, RZ, R_T0);
    a.shl_imm(R_ROW_STR, R_ROW_STR, 2, CtrlSm6x::alu());

    // p_trellis = base + safe_row * rate * 4
    a.emit_mul32_add_xmad(R_T0, R_SAFE_ROW, R_RATE, RZ, R_T1);
    a.shl_imm(R_T0, R_T0, 2, CtrlSm6x::alu());
    add_param_offset64(&mut a, R_PT, 0, R_T0, R_T1, R_T2);

    // Each thread loads one 4-byte chunk for staging 64 int8 activations in SMEM.
    a.shl_imm(R_SMEM_OFF, R_TID, 2, CtrlSm6x::alu());
    add_param_offset64(&mut a, R_PXQ, 8, R_SMEM_OFF, R_T1, R_T2);
    a.ld_param64(R_PXS, 16, CtrlSm6x::stall(1), CtrlSm6x::alu());

    // Main loop over 64-element trellis groups.
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_G, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    // Stage 64 int8 bytes (16 u32 words) into 4 KiB SMEM staging buffer.
    a.isetp_imm20(1, IntCmpSm6x::Lt, false, R_TID, 16, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(1), |a| {
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_XQ4, R_PXQ, 0, CtrlSm6x::stall(1).with_wr(2));
        a.nop(CtrlSm6x::stall(1).with_wait(1 << 2));
        a.sts(MemSizeSm6x::B32, R_SMEM_OFF, R_XQ4, 0, CtrlSm6x::stall(5));
    });
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_XS, R_PXS, 0, CtrlSm6x::stall(1).with_wr(3));
    a.bar_sync(0, CtrlSm6x::stall(5));

    a.mov_reg(R_IDOT, RZ, CtrlSm6x::stall(1));
    // Lanes 0..16 each decode 4 consecutive states -> 1 packed u32 draft_codes4 -> IDP.4A.S8.S8!
    a.isetp_imm20(2, IntCmpSm6x::Lt, false, R_LANE, 16, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(2), |a| {
        a.shl_imm(R_JBASE, R_LANE, 2, CtrlSm6x::stall(1)); // j = lane * 4
        a.mov_reg(R_PACK4, RZ, CtrlSm6x::alu());
        a.mov_reg(R_SUB, RZ, CtrlSm6x::alu());
        let l_sub = a.new_label();
        let l_sub_done = a.new_label();
        a.bind_label(l_sub);
        a.isetp_imm20(3, IntCmpSm6x::Ge, false, R_SUB, 4, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        a.bra(PredSm6x::p(3), l_sub_done, CtrlSm6x::stall(5));

        a.iadd_reg(R_T0, R_JBASE, R_SUB, CtrlSm6x::stall(1));
        a.emit_mul32_add_xmad(R_T0, R_T0, R_RATE, RZ, R_T1);
        a.shr_imm(R_T0, R_T0, 1, false, CtrlSm6x::alu());
        a.lop_imm20(LopOp::And, R_SHIFT, R_T0, 31, CtrlSm6x::alu());
        a.shr_imm(R_T1, R_T0, 5, false, CtrlSm6x::alu());
        a.shl_imm(R_T2, R_T1, 2, CtrlSm6x::alu());
        a.mov_reg(R_TMP64, R_PT, CtrlSm6x::alu());
        a.mov_reg(R_TMP64 + 1, R_PT + 1, CtrlSm6x::alu());
        a.emit_add64_u32(R_TMP64, R_T2);
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_W0, R_TMP64, 0, CtrlSm6x::stall(1).with_wr(2));

        a.iadd_imm(R_T1, R_T1, 1, CtrlSm6x::alu());
        a.isetp_reg(4, IntCmpSm6x::Lt, false, R_T1, R_RATE, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        a.mov_reg(R_T2, RZ, CtrlSm6x::alu());
        a.guarded(PredSm6x::p(4), |a| {
            a.shl_imm(R_T2, R_T1, 2, CtrlSm6x::alu());
        });
        a.mov_reg(R_TMP64, R_PT, CtrlSm6x::alu());
        a.mov_reg(R_TMP64 + 1, R_PT + 1, CtrlSm6x::alu());
        a.emit_add64_u32(R_TMP64, R_T2);
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_W1, R_TMP64, 0, CtrlSm6x::stall(1).with_wr(2));
        a.nop(CtrlSm6x::stall(1).with_wait(1 << 2));

        // Funnel-shift 16-bit trellis state: (w0 >> shift) | (w1 << (32 - shift))
        a.shr_reg(R_STATE, R_W0, R_SHIFT, false, CtrlSm6x::stall(1));
        a.lop_imm20(LopOp::Xor, R_T3, R_SHIFT, -1, CtrlSm6x::alu());
        a.iadd_imm(R_T3, R_T3, 33, CtrlSm6x::alu()); // (!shift) + 33 == 32 - shift
        a.shl_reg(R_T4, R_W1, R_T3, CtrlSm6x::alu());
        a.isetp_imm20(4, IntCmpSm6x::Ne, false, R_SHIFT, 0, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        a.guarded(PredSm6x::p(4), |a| {
            a.lop_reg(LopOp::Or, R_STATE, R_STATE, R_T4, CtrlSm6x::alu());
        });
        a.lop_reg(LopOp::And, R_STATE, R_STATE, R_MASK16, CtrlSm6x::alu());

        // Branchless mul1 -> draft_codes4 via native sm_61 IDP.4A.U8.U8!
        a.emit_mul32_add_xmad(R_T0, R_STATE, R_MULT, RZ, R_T1);
        a.idp4a(R_BYTE, R_T0, R_DMASK, R_DBIAS, false, false, CtrlSm6x::alu());
        a.shr_imm(R_BYTE, R_BYTE, 8, false, CtrlSm6x::alu());
        a.lop_imm20(LopOp::And, R_BYTE, R_BYTE, 0xFF, CtrlSm6x::alu());
        a.shl_imm(R_T2, R_SUB, 3, CtrlSm6x::alu());
        a.shl_reg(R_BYTE, R_BYTE, R_T2, CtrlSm6x::alu());
        a.lop_reg(LopOp::Or, R_PACK4, R_PACK4, R_BYTE, CtrlSm6x::alu());

        a.iadd_imm(R_SUB, R_SUB, 1, CtrlSm6x::alu());
        a.bra(PredSm6x::TRUE, l_sub, CtrlSm6x::stall(5));
        a.bind_label(l_sub_done);

        // Load 4 staged int8 activations & run native sm_61 IDP.4A.S8.S8!
        a.lds(MemSizeSm6x::B32, R_XQ4, R_JBASE, 0, CtrlSm6x::stall(1).with_wr(2));
        a.nop(CtrlSm6x::stall(1).with_wait(1 << 2));
        a.idp4a(R_IDOT, R_PACK4, R_XQ4, R_IDOT, true, true, CtrlSm6x::alu());
    });

    a.nop(CtrlSm6x::stall(1).with_wait(1 << 3));
    a.i2f_f32(IntFmtSm6x::S32, R_T0, R_IDOT, 0, CtrlSm6x::stall(15));
    a.fmul_reg(R_T0, R_T0, R_SC, CtrlSm6x::alu());
    a.ffma(R_ACC, R_T0, R_XS, R_ACC, CtrlSm6x::alu());

    a.emit_add64_u32(R_PT, R_ROW_STR);
    a.emit_add64_imm(R_PXQ, 64);
    a.emit_add64_imm(R_PXS, 4);
    a.iadd_imm(R_G, R_G, 1, CtrlSm6x::alu());
    a.bar_sync(0, CtrlSm6x::stall(5));
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    mul_add_param64(&mut a, R_PY, 24, R_ROW, R_4, R_T0, R_T1, R_T2, R_T3, R_T4);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("exl3_gemv_idp4a_sm61", 48, 1, 4096, 256)
}

/// Strictly `sm_61`-only EXL3 kernel suite (NEVER registered in `sm_50`, `sm_52`, or `sm_60`!).
pub fn all_sm61_exl3_kernels() -> Vec<GeneratedKernelSm6x> {
    vec![emit_exl3_gemv_idp4a_sm61()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
    use crate::kernels_sm6x::{all_sm50_kernels, all_sm52_kernels, all_sm60_kernels, all_sm61_kernels};
    use dyalith_core::ir_contract::IsaBackend;

    #[test]
    fn test_exl3_gemv_idp4a_sm61_passes_audit_and_is_sm61_exclusive() {
        let k = emit_exl3_gemv_idp4a_sm61();
        assert_eq!(k.target, PascalTarget::Sm61);
        let rep = Sm61Backend.audit_kernel(&k).unwrap_or_else(|vs| {
            panic!("sm_61 EXL3 audit failed: {vs:?}");
        });
        assert!(rep.ok());
        assert!(rep.idp4a_count >= 2, "expected native IDP.4A.U8.U8 + IDP.4A.S8.S8");
        assert_eq!(rep.fp16x2_count, 0);

        // Enforce strict target exclusion!
        assert!(all_sm50_kernels().iter().all(|x| !x.name.contains("exl3")));
        assert!(all_sm52_kernels().iter().all(|x| !x.name.contains("exl3")));
        assert!(all_sm60_kernels().iter().all(|x| !x.name.contains("exl3")));
        assert!(all_sm61_kernels().iter().any(|x| x.name == "exl3_gemv_idp4a_sm61"));

        // Confirm sm_50/sm_52/sm_60 static auditors actively REJECT this kernel if mis-targeted.
        let mut wrong60 = k.clone();
        wrong60.target = PascalTarget::Sm60;
        assert!(Sm60Backend.audit_kernel(&wrong60).is_err());
        let mut wrong52 = k.clone();
        wrong52.target = PascalTarget::Sm52;
        assert!(Sm52Backend.audit_kernel(&wrong52).is_err());
        let mut wrong50 = k;
        wrong50.target = PascalTarget::Sm50;
        assert!(Sm50Backend.audit_kernel(&wrong50).is_err());
    }
}
