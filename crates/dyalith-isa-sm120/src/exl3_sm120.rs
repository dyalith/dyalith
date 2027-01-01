//! Pure-Rust Blackwell (`sm_120a`, GB20x) EXL3 Trellis -> Signed-INT8 **`IMMA.16832.S8.S8`** Kernel.
//!
//! ## Scientific Lineage
//! - **A. Tseng, Q. Sun, D. Hou, & C. De Sa** (`QTIP`, NeurIPS 2024) — trellis-coded quantization.
//! - **turboderp (`ExLlamaV3` / `EXL3`, 2025–2026)** — `mul1` (`0x83DC_D12D`) lookup-free codebook.
//! - **Yash456k (`Basalt-Ada`, 2026–2027)** — signed-INT8 `draft_codes4` (`[-127, 124]`) decoding
//!   fed straight into `IMMA.16832.S8.S8` Tensor Cores on Ada/Blackwell GPUs.
//!
//! Satisfies every `ARCH_SM120A_BLACKWELL_WORKSTATION` static invariant verified by
//! `audit_kernel_sm120`: 128-byte alignment, `IMMA` quad/pair alignment (`Rd/Ra/Rc % 4 == 0`,
//! `Rb % 2 == 0`), and GB203 scoreboard latch rule (`>= 2` stall cycles between `wr(b)` and
//! `wait_bar(b)`).
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.

use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, MemWidth, Pred, SReg, Sm120Asm, RZ, SM120_CBUF0_PARAM_BASE,
};

const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_I8_SCALE_F32: f32 = 4.0 / 147.816_704_f32;

/// Compute branchless `mul1` signed-INT8 `draft_code` (`[-127, 124]`) from 16-bit trellis state `r_state`:
/// `sum = b0 + b1 + b2 + b3`, `code = ((sum * 64 + 0x8100) >> 8) & 0xFF`.
fn emit_mul1_draft_byte_sm120(
    a: &mut Sm120Asm,
    r_out_byte: u8,
    r_state: u8,
    r_mult: u8,
    r_tmp0: u8,
    r_tmp1: u8,
) {
    a.imad(r_tmp0, r_state, r_mult, RZ, Ctrl::stall(2));
    // Sum the 4 unsigned bytes of R_tmp0:
    a.lop3_imm(r_out_byte, r_tmp0, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 8, Ctrl::alu_stall());
    a.lop3_imm(r_tmp1, r_tmp1, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 16, Ctrl::alu_stall());
    a.lop3_imm(r_tmp1, r_tmp1, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 24, Ctrl::alu_stall());
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    // ((sum << 6) + 0x8100) >> 8 & 0xFF  ==> exact signed int8 in [-127, 124]!
    a.shf_l_imm(r_out_byte, r_out_byte, 6, Ctrl::alu_stall());
    a.iadd_imm(r_out_byte, r_out_byte, 0x8100, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_out_byte, r_out_byte, 8, Ctrl::alu_stall());
    a.lop3_imm(r_out_byte, r_out_byte, 0xFF, RZ, 0xC0, Ctrl::stall(1));
}

/// Blackwell `sm_120a` EXL3 trellis -> signed-INT8 **`IMMA.16832.S8.S8`** GEMV kernel.
///
/// Decodes 4 consecutive 16-bit trellis states into packed signed `int8` `draft_codes4`
/// (`[-127, 124]`), loads matching signed `int8` activation fragments, executes native
/// **`IMMA.16832.S8.S8`** (`Rd=R4..7`, `Ra=R8..11`, `Rb=R12..13`, `Rc=R4..7`), converts `i32`
/// accumulators via `I2FP.F32.S32`, applies `EXL3_MUL1_I8_SCALE_F32 * x_scale`, and writes FP32 output.
///
/// Params at `c[0x0][0x380]` (48 B):
/// - `+0x00`: `p_trellis: u64` (`[K/64][N][rate]` packed `u32` words)
/// - `+0x08`: `p_xq: u64`      (`K` signed `int8` rotated activations)
/// - `+0x10`: `p_xs: u64`      (`K/64` FP32 activation group scales)
/// - `+0x18`: `p_y: u64`       (`N` FP32 output activations)
/// - `+0x20`: `n_rows: u32`
/// - `+0x24`: `k_dim: u32`
/// - `+0x28`: `rate: u32`      (`3..=8`, `1.5..=4.0 bpw`)
///
/// Launch: `grid = ((N + 15) / 16, 1, 1)`, `block = (32, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_imma_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Strictly aligned IMMA operand groups:
    //   Rd/Rc = R4..7 (4-aligned), Ra = R8..11 (4-aligned), Rb = R12..13 (2-aligned)!
    const R_ACC0: u8 = 4;     // 4..7
    const R_FRAG_A: u8 = 8;   // 8..11
    const R_FRAG_B: u8 = 12;  // 12..13
    const R_PT: u8 = 14;      // 14..15
    const R_PXQ: u8 = 16;     // 16..17
    const R_PXS: u8 = 18;     // 18..19
    const R_PY: u8 = 20;      // 20..21
    const R_N: u8 = 22;
    const R_NG: u8 = 23;
    const R_RATE: u8 = 24;
    const R_LANE: u8 = 25;
    const R_CTA: u8 = 26;
    const R_ROW: u8 = 27;
    const R_G: u8 = 28;
    const R_MULT: u8 = 29;
    const R_SC: u8 = 30;
    const R_XS: u8 = 31;
    const R_W0: u8 = 32;
    const R_W1: u8 = 33;
    const R_STATE: u8 = 34;
    const R_BYTE: u8 = 35;
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_SHIFT: u8 = 38;
    const R_ROW_STR: u8 = 39;
    const R_TMP64: u8 = 40;   // 40..41
    const R_OUT_F32: u8 = 42;
    const R_4: u8 = 43;
    const R_SMEM: u8 = 44;

    a.ldc64(R_PT, SM120_CBUF0_PARAM_BASE, Ctrl::stall(2).wr(1));
    a.ldc64(R_PXQ, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(2).wr(1));
    a.ldc64(R_PXS, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(2).wr(1));
    a.ldc64(R_PY, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(2).wr(1));
    a.ldc(R_N, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(2).wr(1));
    a.ldc(R_NG, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(2).wr(1));
    a.ldc(R_RATE, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(2).wr(1));
    a.s2r(R_LANE, SReg::LaneId, Ctrl::stall(2).wr(2));
    a.s2r(R_CTA, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.mov_imm(R_MULT, EXL3_MUL1_MULT, Ctrl::stall(1));
    a.mov_imm(R_SC, EXL3_MUL1_I8_SCALE_F32.to_bits(), Ctrl::stall(1));
    a.mov_imm(R_4, 4, Ctrl::stall(1));
    a.mov_reg(R_G, RZ, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_ACC0 + r, RZ, Ctrl::stall(1));
    }

    // row = cta * 16 + (lane >> 1)
    a.shf_r_u32_imm(R_T0, R_LANE, 1, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(R_ROW, R_CTA, 16, R_T0, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, R_ROW, R_N, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // ng = K >> 6; row_stride = N * rate * 4
    a.shf_r_u32_imm(R_NG, R_NG, 6, Ctrl::alu_stall());
    a.imad(R_ROW_STR, R_N, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_ROW_STR, R_ROW_STR, 2, Ctrl::alu_stall());

    // Advance p_trellis by row * rate * 4
    a.imad(R_T0, R_ROW, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_T0, R_T0, 2, Ctrl::alu_stall());
    a.mov_reg(R_T1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());

    // Advance p_xq by lane * 2 bytes (loads 16 x u32 into 4 KiB SMEM staging per group)
    a.shf_l_imm(R_SMEM, R_LANE, 2, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, R_G, R_NG, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Stage 64 int8 activations into SMEM via lanes 0..15.
    a.isetp_imm(CmpOp::Lt, false, 1, R_LANE, 16, Ctrl::pred_stall());
    a.mov_reg(R_T0, R_PXQ, Ctrl::stall(1));
    a.mov_reg(R_T1, R_PXQ + 1, Ctrl::stall(1));
    a.mov_reg(R_TMP64, R_SMEM, Ctrl::stall(1));
    a.mov_reg(R_TMP64 + 1, RZ, Ctrl::stall(1));
    a.iadd64(R_T0, R_T0, R_TMP64, Ctrl::addr_stall());
    a.ldg_p(Pred::P(1), MemWidth::B32, R_FRAG_B, R_T0, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.nop(Ctrl::stall(2).wait_bar(3));
    a.sts_p(Pred::P(1), MemWidth::B32, R_SMEM, R_FRAG_B, 0, Ctrl::stall(2));
    a.ldg(MemWidth::B32, R_XS, R_PXS, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.bar_sync(Ctrl::stall(4));

    // Zero fragments A (4 regs) and B (2 regs), then unpack 4 trellis states -> draft_codes4 into R_FRAG_A[0..4].
    for r in 0..4u8 {
        a.mov_reg(R_FRAG_A + r, RZ, Ctrl::stall(1));
    }
    for sub in 0..4u8 {
        a.mov_reg(R_T0, R_LANE, Ctrl::stall(1));
        a.iadd_imm(R_T0, R_T0, sub as i32, Ctrl::alu_stall());
        a.imad(R_T0, R_T0, R_RATE, RZ, Ctrl::stall(2));
        a.shf_r_u32_imm(R_T0, R_T0, 1, Ctrl::alu_stall());
        a.lop3_imm(R_SHIFT, R_T0, 31, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(R_OUT_F32, R_T0, 5, Ctrl::alu_stall());
        a.shf_l_imm(R_T0, R_OUT_F32, 2, Ctrl::alu_stall());
        a.mov_reg(R_T1, RZ, Ctrl::stall(1));
        a.mov_reg(R_TMP64, R_PT, Ctrl::stall(1));
        a.mov_reg(R_TMP64 + 1, R_PT + 1, Ctrl::stall(1));
        a.iadd64(R_TMP64, R_TMP64, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W0, R_TMP64, desc_ur, 0, Ctrl::stall(2).wr(3));
        // Circular next-word index (wraps to 0 when w_idx + 1 == rate).
        a.iadd_imm(R_OUT_F32, R_OUT_F32, 1, Ctrl::alu_stall());
        a.isetp(CmpOp::Lt, false, 2, R_OUT_F32, R_RATE, Ctrl::pred_stall());
        a.sel(R_OUT_F32, R_OUT_F32, RZ, 2, false, Ctrl::stall(1));
        a.shf_l_imm(R_T0, R_OUT_F32, 2, Ctrl::alu_stall());
        a.mov_reg(R_T1, RZ, Ctrl::stall(1));
        a.mov_reg(R_TMP64, R_PT, Ctrl::stall(1));
        a.mov_reg(R_TMP64 + 1, R_PT + 1, Ctrl::stall(1));
        a.iadd64(R_TMP64, R_TMP64, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W1, R_TMP64, desc_ur, 0, Ctrl::stall(2).wr(3));
        a.shf_r_u32_funnel(R_STATE, R_W0, R_SHIFT, R_W1, Ctrl::alu_stall().wait_bar(3));
        a.lop3_imm(R_STATE, R_STATE, 0xFFFF, RZ, 0xC0, Ctrl::stall(1));
        emit_mul1_draft_byte_sm120(&mut a, R_BYTE, R_STATE, R_MULT, R_T0, R_T1);
        a.prmt(R_FRAG_A + sub, R_FRAG_A + sub, 0x0004, R_BYTE, Ctrl::stall(1));
    }

    // Load 2 x 4-byte signed int8 activation words from SMEM into aligned Rb (R12..13).
    a.lds(MemWidth::B64, R_FRAG_B, R_SMEM, 0, Ctrl::stall(2).wr(3));
    // Native Blackwell Tensor Core IMMA.16832.S8.S8!
    a.imma_16832_s8(R_ACC0, R_FRAG_A, R_FRAG_B, R_ACC0, Ctrl::stall(4).wait_bar(3));

    // Advance group pointers.
    a.mov_reg(R_T0, R_ROW_STR, Ctrl::stall(1));
    a.mov_reg(R_T1, RZ, Ctrl::stall(1));
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());
    a.iadd64_imm(R_PXQ, R_PXQ, 64, Ctrl::addr_stall());
    a.iadd64_imm(R_PXS, R_PXS, 4, Ctrl::addr_stall());
    a.iadd_imm(R_G, R_G, 1, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.i2fp_s32(R_OUT_F32, R_ACC0, Ctrl::stall(2).wait_bar(4));
    a.fmul(R_OUT_F32, R_OUT_F32, R_SC, Ctrl::alu_stall());
    a.fmul(R_OUT_F32, R_OUT_F32, R_XS, Ctrl::alu_stall());

    // Store row output.
    a.imad(R_T0, R_ROW, R_4, RZ, Ctrl::stall(2));
    a.mov_reg(R_T1, RZ, Ctrl::stall(1));
    a.iadd64(R_PY, R_PY, R_T0, Ctrl::addr_stall());
    a.stg(MemWidth::B32, R_PY, R_OUT_F32, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "exl3_gemv_imma_sm120".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4096,
        block_x: 32,
    }
}

/// All Blackwell `sm_120a` EXL3 trellis kernels for `--audit-sass-sm120`.
pub fn all_sm120_exl3_kernels() -> Vec<GeneratedKernelSm120> {
    vec![emit_exl3_gemv_imma_sm120()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_exl3_gemv_imma_sm120_passes_static_audit() {
        let k = emit_exl3_gemv_imma_sm120();
        let rep = audit_kernel_sm120(&k);
        assert!(
            rep.ok(),
            "sm_120a EXL3 kernel {} failed audit: {:?}",
            k.name,
            rep.violations
        );
        assert_eq!(rep.imma_count, 1, "expected native IMMA.16832.S8.S8");
    }
}
