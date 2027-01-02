//! Pure-Rust NVIDIA Ada Lovelace (`sm_89`) SASS kernel suite.
//!
//! Includes:
//! - Smoke & Tensor Core verification kernels:
//!   - `smoke_write_tid_sm89`
//!   - `fp8_qmma_16832_e4m3_sm89` & `fp8_qmma_16832_e5m2_sm89` (`QMMA.16832.F32` native FP8)
//!   - `bf16_hmma_16816_sm89` (`HMMA.16816.F32.BF16` + `LDGSTS` + `LDSM`)
//!   - `imma_16832_s8_sm89` (`IMMA.16832.S8.S8` + `LDGSTS` + `LDSM`)
//! - EXL3 trellis kernels (for 8 GB RTX 4060 zero-spill inference):
//!   - `exl3_gemv_idp4a_sm89` (`IDP.4A.S8.S8` branchless `mul1` draft decode)
//!   - `exl3_gemv_imma_sm89` (`IMMA.16832.S8.S8` branchless `mul1` draft decode)
//! - Qwen3.5 + Dense GQA inference kernels (`c[0x0][0x160]` ABI, `LDGSTS` async staging):
//!   - `gemv_q4g32_sm89`, `gemv_q5g32_sm89`, `gemv_q6g16_sm89`, `gemv_iq4xs_sm89`,
//!     `gemv_q8g32_sm89`, `gemv_bf16_sm89`
//!   - `rmsnorm_f32_sm89`, `rmsnorm_gated_d128_sm89`, `swiglu_f32_sm89`, `vec_add_f32_sm89`,
//!     `kv_append_f32_sm89`, `conv1d_silu_k4_sm89`, `deltanet_step_d128_sm89`,
//!     `qwen35_head_norm_rope_d256_sm89`, `attention_decode_d256_gated_sm89`,
//!     `argmax_stage1_sm89`, `argmax_stage2_sm89`
//! - Multi-GPU `TP=2..8` AllReduce kernel: `gpu_ar_f32_reduce_add_sm89`
//!
//! ## Scientific Lineage & Engineering Inspirations
//! - **Trellis-Coded Quantization**: M. W. Marcellin & T. R. Fischer (1990), IEEE Trans. Comm.
//!   Modern LLM adaptation: QTIP (A. Tseng et al., Cornell, 2024); `ExLlamaV3` (`turboderp`)
//!   `mul1` codebook; `Basalt-Ada` (`@Yash456k`) branchless `IDP.4A` / `IMMA` draft-code path.
//! - **Fast Delta Rule / Linear Attention**: B. Widrow & M. E. Hoff (1960); J. Schmidhuber (1992).
//! - **Online Softmax / FlashDecoding**: M. Milakov & N. Gimelshein (2018); T. Dao et al. (2022–2023).
//! - **RMSNorm**: B. Zhang & R. Sennrich (2019). **RoPE**: J. Su et al. (2021).
//! - **SwiGLU**: N. Shazeer (2020).
//!
//! Verification status: statically-audited + nvdisasm-verified (awaiting live silicon).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero runtime CUDA, zero `ptxas`.

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::sass_sm89::{
    CmpOp, Ctrl, GeneratedKernelSm89, Idp4aMode, LdgstsWidth, LdsmMode, MemWidth, MufuOp, Pred,
    QmmaFp8Fmt, SReg, Sm89Asm, RZ, SM89_CBUF0_PARAM_BASE,
};

const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_I8_SCALE_F32: f32 = 4.0 / 147.816_704_f32;

/// Warp butterfly FP32 sum reduction using `SHFL.BFLY`.
fn emit_warp_sum_f32(a: &mut Sm89Asm, val_reg: u8, tmp_reg: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_reg, val_reg, delta, Ctrl::stall(2).wr(5));
        a.fadd(val_reg, val_reg, tmp_reg, false, Ctrl::alu_stall().wait_bar(5));
    }
}

/// Warp butterfly argmax over `(val_reg, idx_reg)` using `(tmp_v, tmp_i)` and `P0`.
fn emit_warp_argmax_f32(a: &mut Sm89Asm, val_reg: u8, idx_reg: u8, tmp_v: u8, tmp_i: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_v, val_reg, delta, Ctrl::stall(1).wr(5));
        a.shfl_bfly(tmp_i, idx_reg, delta, Ctrl::stall(2).wr(5));
        a.fsetp(CmpOp::Gt, 0, tmp_v, val_reg, Ctrl::pred_stall().wait_bar(5));
        a.mov_reg_p(Pred::P(0), val_reg, tmp_v, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), idx_reg, tmp_i, Ctrl::alu_stall());
    }
}

/// Emit branchless `mul1` signed-INT8 `draft_code` (`[-127, 124]`) from 16-bit trellis state.
fn emit_mul1_draft_byte_sm89(
    a: &mut Sm89Asm,
    r_out_byte: u8,
    r_state: u8,
    r_mult: u8,
    r_tmp0: u8,
    r_tmp1: u8,
) {
    a.imad(r_tmp0, r_state, r_mult, RZ, Ctrl::stall(2));
    a.lop3_imm(r_out_byte, r_tmp0, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 8, Ctrl::alu_stall());
    a.lop3_imm(r_tmp1, r_tmp1, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 16, Ctrl::alu_stall());
    a.lop3_imm(r_tmp1, r_tmp1, 0xFF, RZ, 0xC0, Ctrl::stall(1));
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_tmp1, r_tmp0, 24, Ctrl::alu_stall());
    a.iadd(r_out_byte, r_out_byte, r_tmp1, Ctrl::alu_stall());
    a.shf_l_imm(r_out_byte, r_out_byte, 6, Ctrl::alu_stall());
    a.iadd_imm(r_out_byte, r_out_byte, 0x8100, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_out_byte, r_out_byte, 8, Ctrl::alu_stall());
    a.lop3_imm(r_out_byte, r_out_byte, 0xFF, RZ, 0xC0, Ctrl::stall(1));
}

/// Smoke kernel: `out[gid] = gid + magic`.
/// Params at `c[0x0][0x160]` (16 B): `[p_out: u64, n: u32, magic: u32]`.
/// Launch: `grid = ((n + 31) / 32, 1, 1)`, `block = (32, 1, 1)`, `regs = 16`.
pub fn emit_smoke_write_tid_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc(5, SM89_CBUF0_PARAM_BASE + 12, Ctrl::stall(1).wr(1));
    a.s2r(6, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(7, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(8, 7, 32, 6, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 8, 4, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.iadd(9, 8, 5, Ctrl::alu_stall());
    a.shf_l_imm(10, 8, 2, Ctrl::alu_stall());
    a.mov_imm(11, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 10, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 2, 9, 0, Ctrl::stall(5));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "smoke_write_tid_sm89".into(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Native Ada Lovelace FP8 Tensor Core smoke: `QMMA.16832.F32.<fmt>`.
///
/// Stages fragments `A` (`16x32` FP8 = 512 B) and `B` (`32x8` FP8 = 256 B) into SMEM via
/// `LDGSTS.E.BYPASS.128` (`cp.async.cg`), executes one warp-level `QMMA.16832.F32`, and writes
/// `D` (`16x8` FP32 = 128 floats, 4 floats/lane) to global memory.
///
/// Params at `c[0x0][0x160]` (24 B): `[p_a: u64, p_b: u64, p_d: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 1024 B`, `regs = 32`, `barriers = 1`.
pub fn emit_fp8_qmma_16832_sm89(fmt: QmmaFp8Fmt) -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_a
    a.ldc64(14, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_b
    a.ldc64(16, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_d
    a.s2r(18, SReg::LaneId, Ctrl::stall(2).wr(2));

    // Async stage 512 B of A via cp.async.cg (32 lanes x 16 B) and 256 B of B (lanes 0..15 x 16 B).
    a.shf_l_imm(20, 18, 4, Ctrl::alu_stall().wait_bar(2)); // lane * 16
    a.mov_imm(21, 0, Ctrl::alu_stall().wait_bar(1));
    a.iadd64(2, 2, 20, Ctrl::addr_stall());
    a.ldgsts(LdgstsWidth::BypassB128, 20, 0, 2, 0, Ctrl::stall(4));
    a.isetp_imm(CmpOp::Lt, false, 0, 18, 16, Ctrl::pred_stall());
    a.iadd64(14, 14, 20, Ctrl::addr_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 20, 512, 14, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    // Load A frag (R4..7) and B frag (R8..9) from SMEM, zero accumulator D (R24..27; keeps R1 SP intact).
    a.lds(MemWidth::B128, 4, 20, 0, Ctrl::stall(1).wr(3));
    a.shf_l_imm(22, 18, 3, Ctrl::alu_stall()); // lane * 8
    a.lds(MemWidth::B64, 8, 22, 512, Ctrl::stall(2).wr(3));
    for r in 24..28u8 {
        a.mov_reg(r, RZ, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(3));

    // Native Ada 4th-gen FP8 Tensor Core MMA: D[16x8 f32] = A[16x32 fp8] * B[32x8 fp8] + C
    a.qmma_16832_fp8(fmt, 24, 4, 8, 24, Ctrl::stall(11));
    // Pad past Ada Tensor Core writeback latency (>= 24 cycles per ptxas -arch=sm_89).
    a.nop(Ctrl::stall(14));

    // Store 4 f32 accumulator registers per lane -> 128 f32s.
    a.iadd64(16, 16, 20, Ctrl::addr_stall());
    a.stg(MemWidth::B128, 16, 24, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();

    let suffix = match fmt {
        QmmaFp8Fmt::E4m3E4m3 => "e4m3",
        QmmaFp8Fmt::E5m2E4m3 => "e5m2_e4m3",
        QmmaFp8Fmt::E4m3E5m2 => "e4m3_e5m2",
        QmmaFp8Fmt::E5m2E5m2 => "e5m2",
    };
    GeneratedKernelSm89 {
        name: format!("fp8_qmma_16832_{suffix}_sm89"),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 32,
    }
}

/// Native Ada async-copy (`cp.async.cg`) smoke: `LDGSTS.E.BYPASS.128` + `LDGDEPBAR` + `DEPBAR.LE`.
/// Mirrors live-verified `cp_async_copy_sm8x` (`sm_86`) 1:1 on `sm_89`.
///
/// Params at `c[0x0][0x160]` (20 B): `[p_src: u64, p_dst: u64, n_vec4: u32]`.
/// Launch: `grid = ((n_vec4 + 31) / 32, 1, 1)`, `block = (32, 1, 1)`, `smem = 512 B`, `regs = 32`, `barriers = 1`.
pub fn emit_cp_async_copy_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(7, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(9, 8, 32, 7, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 9, 6, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(10, 7, 4, Ctrl::alu_stall()); // smem_off = tid * 16
    a.shf_l_imm(12, 9, 4, Ctrl::alu_stall()); // byte_off_lo = gid * 16
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::addr_stall());
    a.iadd64(4, 4, 12, Ctrl::addr_stall());
    a.ldgsts(LdgstsWidth::BypassB128, 10, 0, 2, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));
    a.lds(MemWidth::B128, 16, 10, 0, Ctrl::stall(2).wr(3));
    a.stg(MemWidth::B128, 4, 16, 0, Ctrl::stall(5).wait_bar(3));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "cp_async_copy_sm89".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 512,
        block_x: 32,
    }
}

/// Native Ada FP16 Tensor Core kernel: `HMMA.16816.F32` with `LDGSTS` (`cp.async`) + `LDSM`.
///
/// Params at `c[0x0][0x160]` (24 B): `[p_a: u64, p_b: u64, p_d: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 1024 B`, `regs = 32`, `barriers = 1`.
pub fn emit_hmma_16816_f32_sm89() -> GeneratedKernelSm89 {
    emit_hmma_16816_sm89_inner("hmma_16816_f32_sm89", false)
}

/// Native Ada BF16 Tensor Core kernel: `HMMA.16816.F32.BF16` with `LDGSTS` (`cp.async`) + `LDSM`.
///
/// Params at `c[0x0][0x160]` (24 B): `[p_a: u64, p_b: u64, p_d: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 1024 B`, `regs = 32`, `barriers = 1`.
pub fn emit_bf16_hmma_16816_sm89() -> GeneratedKernelSm89 {
    emit_hmma_16816_sm89_inner("bf16_hmma_16816_sm89", true)
}

fn emit_hmma_16816_sm89_inner(name: &str, is_bf16: bool) -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(16, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(18, SReg::LaneId, Ctrl::stall(2).wr(2));

    a.shf_l_imm(20, 18, 4, Ctrl::alu_stall().wait_bar(2)); // lane * 16
    a.mov_imm(21, 0, Ctrl::alu_stall().wait_bar(1));
    a.iadd64(2, 2, 20, Ctrl::addr_stall());
    a.ldgsts(LdgstsWidth::BypassB128, 20, 0, 2, 0, Ctrl::stall(4));
    a.isetp_imm(CmpOp::Lt, false, 0, 18, 16, Ctrl::pred_stall());
    a.iadd64(14, 14, 20, Ctrl::addr_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 20, 512, 14, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    // Use LDSM warp matrix shared loads directly into MMA fragments.
    a.ldsm(LdsmMode::M88x4, 4, 20, 0, Ctrl::stall(1).wr(3));
    a.ldsm(LdsmMode::Mt88x2, 8, 20, 512, Ctrl::stall(2).wr(3));
    for r in 24..28u8 {
        a.mov_reg(r, RZ, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(3));
    if is_bf16 {
        a.hmma_16816_f32_bf16(24, 4, 8, 24, Ctrl::stall(11));
    } else {
        a.hmma_16816_f32(24, 4, 8, 24, Ctrl::stall(11));
    }
    a.nop(Ctrl::stall(14));

    a.iadd64(16, 16, 20, Ctrl::addr_stall());
    a.stg(MemWidth::B128, 16, 24, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: name.into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 32,
    }
}

/// Exact integer Tensor Core smoke: `IMMA.16832.S8.S8` with `LDGSTS` (`cp.async`) + `LDSM`.
///
/// Params at `c[0x0][0x160]` (24 B): `[p_a: u64, p_b: u64, p_d: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 1024 B`, `regs = 32`, `barriers = 1`.
pub fn emit_imma_16832_s8_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(16, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(18, SReg::LaneId, Ctrl::stall(2).wr(2));

    a.shf_l_imm(20, 18, 4, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(21, 0, Ctrl::alu_stall().wait_bar(1));
    a.iadd64(2, 2, 20, Ctrl::addr_stall());
    a.ldgsts(LdgstsWidth::BypassB128, 20, 0, 2, 0, Ctrl::stall(4));
    a.isetp_imm(CmpOp::Lt, false, 0, 18, 16, Ctrl::pred_stall());
    a.iadd64(14, 14, 20, Ctrl::addr_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 20, 512, 14, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    a.ldsm(LdsmMode::M88x4, 4, 20, 0, Ctrl::stall(1).wr(3));
    a.ldsm(LdsmMode::M88x2, 8, 20, 512, Ctrl::stall(2).wr(3));
    for r in 24..28u8 {
        a.mov_reg(r, RZ, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(3));
    a.imma_16832_s8(24, 4, 8, 24, Ctrl::stall(11));
    a.nop(Ctrl::stall(14));

    a.iadd64(16, 16, 20, Ctrl::addr_stall());
    a.stg(MemWidth::B128, 16, 24, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "imma_16832_s8_sm89".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 32,
    }
}

/// Ada `sm_89` EXL3 trellis -> signed-INT8 **`IDP.4A.S8.S8`** GEMV (Basalt-Ada inspired).
/// Fits 30B `1.9 bpw` EXL3 checkpoints inside 8 GB RTX 4060 VRAM with zero spills.
///
/// Params at `c[0x0][0x160]` (48 B):
/// `[p_trellis: u64, p_xq: u64, p_xs: u64, p_y: u64, n_rows: u32, k_dim: u32, rate: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_idp4a_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    const R_PT: u8 = 2; // 2..3
    const R_PXQ: u8 = 4; // 4..5
    const R_PXS: u8 = 6; // 6..7
    const R_PY: u8 = 8; // 8..9
    const R_N: u8 = 10;
    const R_NG: u8 = 11;
    const R_RATE: u8 = 12;
    const R_TID: u8 = 13;
    const R_CTA: u8 = 14;
    const R_LANE: u8 = 15;
    const R_ROW: u8 = 16;
    const R_SROW: u8 = 17;
    const R_G: u8 = 18;
    const R_ROW_STR: u8 = 19;
    const R_MULT: u8 = 20;
    const R_SC: u8 = 21;
    const R_IDOT: u8 = 22;
    const R_ACC: u8 = 23;
    const R_XS: u8 = 24;
    const R_W0: u8 = 25;
    const R_W1: u8 = 26;
    const R_PACK4: u8 = 27;
    const R_XQ4: u8 = 28;
    const R_STATE: u8 = 29;
    const R_BYTE: u8 = 30;
    const R_SHIFT: u8 = 31;
    const R_SMEM: u8 = 32;
    const R_T0: u8 = 34; // 34..35
    const R_T1: u8 = 36; // 36..37
    const R_T2: u8 = 38;

    a.ldc64(R_PT, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(R_PXQ, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(R_PXS, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(R_PY, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(R_N, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(R_NG, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.ldc(R_RATE, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.s2r(R_TID, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(R_CTA, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.mov_imm(R_MULT, EXL3_MUL1_MULT, Ctrl::stall(1));
    a.mov_imm(R_SC, EXL3_MUL1_I8_SCALE_F32.to_bits(), Ctrl::stall(1));
    a.mov_reg(R_G, RZ, Ctrl::stall(1));
    a.mov_reg(R_ACC, RZ, Ctrl::alu_stall().wait_bar(2));

    a.shf_r_u32_imm(R_T2, R_TID, 5, Ctrl::stall(1)); // warp
    a.lop3_imm(R_LANE, R_TID, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(R_ROW, R_CTA, 8, R_T2, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, R_ROW, R_N, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(R_SROW, R_N, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), R_SROW, R_ROW, Ctrl::alu_stall());

    a.shf_r_u32_imm(R_NG, R_NG, 6, Ctrl::alu_stall());
    a.imad(R_ROW_STR, R_N, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_ROW_STR, R_ROW_STR, 2, Ctrl::alu_stall());
    a.imad(R_T0, R_SROW, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_T0, R_T0, 2, Ctrl::alu_stall());
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());

    a.shf_l_imm(R_SMEM, R_TID, 2, Ctrl::alu_stall());
    a.mov_reg(R_T0, R_SMEM, Ctrl::stall(1));
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PXQ, R_PXQ, R_T0, Ctrl::addr_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, R_G, R_NG, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Async stage 64 signed int8 activations via cp.async (LDGSTS.E)
    a.isetp_imm(CmpOp::Lt, false, 2, R_TID, 16, Ctrl::pred_stall());
    a.ldgsts_p(Pred::P(2), LdgstsWidth::B32, R_SMEM, 0, R_PXQ, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg(MemWidth::B32, R_XS, R_PXS, 0, Ctrl::stall(2).wr(4));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    // Each lane decodes 2 trellis states (64 weights / 32 lanes) -> packed i8 dot product.
    a.shf_l_imm(R_T2, R_LANE, 1, Ctrl::alu_stall()); // lane * 2
    a.mov_reg(R_PACK4, RZ, Ctrl::stall(1));
    for sub in 0..2u8 {
        a.iadd_imm(R_T0, R_T2, sub as i32, Ctrl::alu_stall());
        a.imad(R_T0, R_T0, R_RATE, RZ, Ctrl::stall(2));
        a.shf_r_u32_imm(R_T0, R_T0, 1, Ctrl::alu_stall());
        a.lop3_imm(R_SHIFT, R_T0, 31, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(R_W0, R_T0, 5, Ctrl::alu_stall());
        a.shf_l_imm(R_T0, R_W0, 2, Ctrl::alu_stall());
        a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
        a.iadd64(R_T1, R_PT, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W1, R_T1, 0, Ctrl::stall(2).wr(3));
        a.iadd_imm(R_W0, R_W0, 1, Ctrl::alu_stall());
        a.isetp(CmpOp::Lt, false, 2, R_W0, R_RATE, Ctrl::pred_stall());
        a.sel(R_W0, R_W0, RZ, 2, false, Ctrl::stall(1));
        a.shf_l_imm(R_T0, R_W0, 2, Ctrl::alu_stall());
        a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
        a.iadd64(R_T1, R_PT, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W0, R_T1, 0, Ctrl::stall(2).wr(3));
        a.shf_r_u32_funnel(R_STATE, R_W1, R_SHIFT, R_W0, Ctrl::alu_stall().wait_bar(3));
        a.lop3_imm(R_STATE, R_STATE, 0xFFFF, RZ, 0xC0, Ctrl::stall(1));
        emit_mul1_draft_byte_sm89(&mut a, R_BYTE, R_STATE, R_MULT, R_T0, R_T0 + 1);
        a.prmt(R_PACK4, R_PACK4, if sub == 0 { 0x0004 } else { 0x0040 }, R_BYTE, Ctrl::stall(1));
    }
    a.shf_l_imm(R_T2, R_LANE, 1, Ctrl::alu_stall());
    a.lds(MemWidth::U16, R_XQ4, R_T2, 0, Ctrl::stall(2).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    // Native Ada IDP.4A.S8.S8!
    a.idp4a(Idp4aMode::S8S8, R_IDOT, R_PACK4, R_XQ4, RZ, Ctrl::stall(2));
    a.i2fp_s32(R_W0, R_IDOT, Ctrl::alu_stall().wait_bar(4));
    a.fmul(R_W0, R_W0, R_XS, Ctrl::alu_stall());
    a.ffma(R_ACC, R_W0, R_SC, R_ACC, Ctrl::alu_stall());

    a.mov_reg(R_T0, R_ROW_STR, Ctrl::stall(1));
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());
    a.iadd64_imm(R_PXQ, R_PXQ, 64, Ctrl::addr_stall());
    a.iadd64_imm(R_PXS, R_PXS, 4, Ctrl::addr_stall());
    a.iadd_imm(R_G, R_G, 1, Ctrl::alu_stall());
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, R_LANE, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(R_T0, R_ROW, 2, Ctrl::alu_stall());
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PY, R_PY, R_T0, Ctrl::addr_stall());
    a.stg(MemWidth::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "exl3_gemv_idp4a_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4096,
        block_x: 256,
    }
}

/// Ada `sm_89` EXL3 trellis -> signed-INT8 **`IMMA.16832.S8.S8`** GEMV (Basalt-Ada inspired).
///
/// Params at `c[0x0][0x160]` (48 B):
/// `[p_trellis: u64, p_xq: u64, p_xs: u64, p_y: u64, n_rows: u32, k_dim: u32, rate: u32]`.
/// Launch: `grid = ((N + 15) / 16, 1, 1)`, `block = (32, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_imma_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    const R_ACC0: u8 = 4; // 4..7
    const R_FRAG_A: u8 = 8; // 8..11
    const R_FRAG_B: u8 = 12; // 12..13
    const R_PT: u8 = 14; // 14..15
    const R_PXQ: u8 = 16; // 16..17
    const R_PXS: u8 = 18; // 18..19
    const R_PY: u8 = 20; // 20..21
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
    const R_T0: u8 = 36; // 36..37
    const R_SHIFT: u8 = 38;
    const R_ROW_STR: u8 = 39;
    const R_TMP64: u8 = 40; // 40..41
    const R_OUT_F32: u8 = 42;
    const R_4: u8 = 43;
    const R_SMEM: u8 = 44;

    a.ldc64(R_PT, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(R_PXQ, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(R_PXS, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(R_PY, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(R_N, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(R_NG, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.ldc(R_RATE, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.s2r(R_LANE, SReg::LaneId, Ctrl::stall(1).wr(2));
    a.s2r(R_CTA, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.mov_imm(R_MULT, EXL3_MUL1_MULT, Ctrl::stall(1));
    a.mov_imm(R_SC, EXL3_MUL1_I8_SCALE_F32.to_bits(), Ctrl::stall(1));
    a.mov_imm(R_4, 4, Ctrl::stall(1));
    a.mov_reg(R_G, RZ, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_ACC0 + r, RZ, Ctrl::stall(1));
    }

    a.shf_r_u32_imm(R_T0, R_LANE, 1, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(R_ROW, R_CTA, 16, R_T0, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, R_ROW, R_N, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_r_u32_imm(R_NG, R_NG, 6, Ctrl::alu_stall());
    a.imad(R_ROW_STR, R_N, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_ROW_STR, R_ROW_STR, 2, Ctrl::alu_stall());
    a.imad(R_T0, R_ROW, R_RATE, RZ, Ctrl::stall(2));
    a.shf_l_imm(R_T0, R_T0, 2, Ctrl::alu_stall());
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());
    a.shf_l_imm(R_SMEM, R_LANE, 2, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, R_G, R_NG, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.isetp_imm(CmpOp::Lt, false, 1, R_LANE, 16, Ctrl::pred_stall());
    a.mov64_reg(R_T0, R_PXQ, Ctrl::stall(1));
    a.mov_reg(R_TMP64, R_SMEM, Ctrl::stall(1));
    a.mov_reg(R_TMP64 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_T0, R_T0, R_TMP64, Ctrl::addr_stall());
    a.ldgsts_p(Pred::P(1), LdgstsWidth::B32, R_SMEM, 0, R_T0, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg(MemWidth::B32, R_XS, R_PXS, 0, Ctrl::stall(2).wr(4));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    for r in 0..4u8 {
        a.mov_reg(R_FRAG_A + r, RZ, Ctrl::stall(1));
    }
    for sub in 0..4u8 {
        a.iadd_imm(R_T0, R_LANE, sub as i32, Ctrl::alu_stall());
        a.imad(R_T0, R_T0, R_RATE, RZ, Ctrl::stall(2));
        a.shf_r_u32_imm(R_T0, R_T0, 1, Ctrl::alu_stall());
        a.lop3_imm(R_SHIFT, R_T0, 31, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(R_OUT_F32, R_T0, 5, Ctrl::alu_stall());
        a.shf_l_imm(R_T0, R_OUT_F32, 2, Ctrl::alu_stall());
        a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
        a.mov64_reg(R_TMP64, R_PT, Ctrl::stall(1));
        a.iadd64(R_TMP64, R_TMP64, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W0, R_TMP64, 0, Ctrl::stall(2).wr(3));
        a.iadd_imm(R_OUT_F32, R_OUT_F32, 1, Ctrl::alu_stall());
        a.isetp(CmpOp::Lt, false, 2, R_OUT_F32, R_RATE, Ctrl::pred_stall());
        a.sel(R_OUT_F32, R_OUT_F32, RZ, 2, false, Ctrl::stall(1));
        a.shf_l_imm(R_T0, R_OUT_F32, 2, Ctrl::alu_stall());
        a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
        a.mov64_reg(R_TMP64, R_PT, Ctrl::stall(1));
        a.iadd64(R_TMP64, R_TMP64, R_T0, Ctrl::addr_stall());
        a.ldg(MemWidth::B32, R_W1, R_TMP64, 0, Ctrl::stall(2).wr(3));
        a.shf_r_u32_funnel(R_STATE, R_W0, R_SHIFT, R_W1, Ctrl::alu_stall().wait_bar(3));
        a.lop3_imm(R_STATE, R_STATE, 0xFFFF, RZ, 0xC0, Ctrl::stall(1));
        emit_mul1_draft_byte_sm89(&mut a, R_BYTE, R_STATE, R_MULT, R_T0, R_T0 + 1);
        a.prmt(R_FRAG_A + sub, R_FRAG_A + sub, 0x0004, R_BYTE, Ctrl::stall(1));
    }

    a.lds(MemWidth::B64, R_FRAG_B, R_SMEM, 0, Ctrl::stall(2).wr(3));
    a.imma_16832_s8(R_ACC0, R_FRAG_A, R_FRAG_B, R_ACC0, Ctrl::stall(11).wait_bar(3));

    a.mov_reg(R_T0, R_ROW_STR, Ctrl::stall(1));
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PT, R_PT, R_T0, Ctrl::addr_stall());
    a.iadd64_imm(R_PXQ, R_PXQ, 64, Ctrl::addr_stall());
    a.iadd64_imm(R_PXS, R_PXS, 4, Ctrl::addr_stall());
    a.iadd_imm(R_G, R_G, 1, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.i2fp_s32(R_OUT_F32, R_ACC0, Ctrl::stall(2).wait_bar(4));
    a.fmul(R_OUT_F32, R_OUT_F32, R_SC, Ctrl::alu_stall());
    a.fmul(R_OUT_F32, R_OUT_F32, R_XS, Ctrl::alu_stall());

    a.imad(R_T0, R_ROW, R_4, RZ, Ctrl::stall(2));
    a.mov_reg(R_T0 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PY, R_PY, R_T0, Ctrl::addr_stall());
    a.stg(MemWidth::B32, R_PY, R_OUT_F32, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "exl3_gemv_imma_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4096,
        block_x: 32,
    }
}

/// 4-bit block-32 decode GEMV (`Q4_G32_BF16`, lossless `Q4_K`) with `LDGSTS` (`cp.async.cg`).
/// Params at `c[0x0][0x160]` (40 B): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemv_q4g32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qs
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dm
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_y
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // N
    a.ldc(11, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4180_0000, Ctrl::alu_stall()); // 16.0f

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    // Async copy x-tile directly from global -> SMEM via cp.async.cg!
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 14, 0, 6, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 4, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));
    for &r in &[21u8, 13, 18, 19, 23, 40, 41, 42] {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    for w in 0..4usize {
        let qreg = 24 + (w as u8);
        let smem_off = (w as i32) * 32;
        a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
        a.shf_l_imm(36, qreg, 19, c0);
        a.shf_l_imm(37, qreg, 15, Ctrl::stall(1));
        a.shf_l_imm(38, qreg, 11, Ctrl::stall(1));
        a.shf_l_imm(39, qreg, 7, Ctrl::alu_stall());
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 36 + k, 0x0078_0000, 12, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(13, 37, 29, 13, Ctrl::stall(1));
        a.ffma(18, 38, 30, 18, Ctrl::stall(1));
        a.ffma(19, 39, 31, 19, Ctrl::stall(1));
        a.fadd(23, 23, 28, false, Ctrl::stall(1));
        a.fadd(40, 40, 29, false, Ctrl::stall(1));
        a.fadd(41, 41, 30, false, Ctrl::stall(1));
        a.fadd(42, 42, 31, false, Ctrl::stall(1));

        a.shf_l_imm(36, qreg, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(37, qreg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(38, qreg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(39, qreg, 9, Ctrl::alu_stall());
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 36 + k, 0x0078_0000, 12, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        a.ffma(21, 36, 32, 21, Ctrl::stall(1));
        a.ffma(13, 37, 33, 13, Ctrl::stall(1));
        a.ffma(18, 38, 34, 18, Ctrl::stall(1));
        a.ffma(19, 39, 35, 19, Ctrl::stall(1));
        a.fadd(23, 23, 32, false, Ctrl::stall(1));
        a.fadd(40, 40, 33, false, Ctrl::stall(1));
        a.fadd(41, 41, 34, false, Ctrl::stall(1));
        a.fadd(42, 42, 35, false, if w == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
    }

    a.fadd(21, 21, 13, false, Ctrl::stall(1));
    a.fadd(18, 18, 19, false, Ctrl::stall(1));
    a.fadd(23, 23, 40, false, Ctrl::stall(1));
    a.fadd(41, 41, 42, false, Ctrl::alu_stall());
    a.fadd(21, 21, 18, false, Ctrl::stall(1));
    a.fadd(23, 23, 41, false, Ctrl::alu_stall().wait_bar(5));

    a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
    a.shf_l_imm(36, 22, 16, Ctrl::stall(1));
    a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall());
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());
    a.ffma(20, 36, 21, 20, Ctrl::alu_stall());
    a.ffma(20, 37, 23, 20, Ctrl::alu_stall());

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 128, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_q4g32_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// 5-bit block-32 decode GEMV (`Q5_G32_BF16`, lossless `Q5_K`) with `LDGSTS` (`cp.async.cg`).
/// Params at `c[0x0][0x160]` (40 B): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
pub fn emit_gemv_q5g32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4200_0000, Ctrl::alu_stall()); // 32.0f

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 14, 0, 6, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, 0, Ctrl::stall(2).wr(5)); // R44=dm, R45=qh
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));
    for &r in &[21u8, 13, 18, 19, 23, 40, 41, 42] {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    for w in 0..4usize {
        let qreg = 24 + (w as u8);
        let smem_off = (w as i32) * 32;
        a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

        // Low 4 weights: lo4 -> bits 21..18, hi1 from R45 -> bit 22
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3).wait_bar(5) } else { Ctrl::stall(1) };
        a.shf_l_imm(36, qreg, 18, c0);
        a.shf_l_imm(37, qreg, 14, Ctrl::stall(1));
        a.shf_l_imm(38, qreg, 10, Ctrl::stall(1));
        a.shf_l_imm(39, qreg, 6, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(46 + k as u8, 45, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(46 + k as u8, 45, bit - 22, ctrl);
            }
        }
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 36 + k, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 46 + k, 0x0040_0000, 36 + k, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(13, 37, 29, 13, Ctrl::stall(1));
        a.ffma(18, 38, 30, 18, Ctrl::stall(1));
        a.ffma(19, 39, 31, 19, Ctrl::stall(1));
        a.fadd(23, 23, 28, false, Ctrl::stall(1));
        a.fadd(40, 40, 29, false, Ctrl::stall(1));
        a.fadd(41, 41, 30, false, Ctrl::stall(1));
        a.fadd(42, 42, 31, false, Ctrl::stall(1));

        a.shf_l_imm(36, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(37, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(38, qreg, 6, Ctrl::stall(1));
        a.shf_r_u32_imm(39, qreg, 10, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + 4 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(46 + k as u8, 45, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(46 + k as u8, 45, bit - 22, ctrl);
            }
        }
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 36 + k, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.lop3_imm(36 + k, 46 + k, 0x0040_0000, 36 + k, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        a.ffma(21, 36, 32, 21, Ctrl::stall(1));
        a.ffma(13, 37, 33, 13, Ctrl::stall(1));
        a.ffma(18, 38, 34, 18, Ctrl::stall(1));
        a.ffma(19, 39, 35, 19, Ctrl::stall(1));
        a.fadd(23, 23, 32, false, Ctrl::stall(1));
        a.fadd(40, 40, 33, false, Ctrl::stall(1));
        a.fadd(41, 41, 34, false, Ctrl::stall(1));
        a.fadd(42, 42, 35, false, if w == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
    }

    a.fadd(21, 21, 13, false, Ctrl::stall(1));
    a.fadd(18, 18, 19, false, Ctrl::stall(1));
    a.fadd(23, 23, 40, false, Ctrl::stall(1));
    a.fadd(41, 41, 42, false, Ctrl::alu_stall());
    a.fadd(21, 21, 18, false, Ctrl::stall(1));
    a.fadd(23, 23, 41, false, Ctrl::alu_stall());

    a.mov_imm_p(Pred::NotP(2), 44, 0, Ctrl::alu_stall());
    a.shf_l_imm(36, 44, 16, Ctrl::stall(1));
    a.lop3_imm(37, 44, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall());
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());
    a.ffma(20, 36, 21, 20, Ctrl::alu_stall());
    a.ffma(20, 37, 23, 20, Ctrl::alu_stall());

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_q5g32_sm89".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// 6-bit per-16-scale decode GEMV (`Q6_G16_BF16`, lossless `Q6_K`) with `LDGSTS` (`cp.async.cg`).
/// Params at `c[0x0][0x160]` (48 B): `[p_qs: u64, p_qh: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
pub fn emit_gemv_q6g16_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(50, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(11, SM89_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4280_0000, Ctrl::alu_stall()); // 64.0f

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, 14, 0, 8, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 6, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    for half16 in 0..2usize {
        let qh_reg = 44 + (half16 as u8);
        for &r in &[21u8, 13, 18, 19, 23, 40, 41, 42] {
            a.mov_imm(r, 0, Ctrl::stall(1));
        }
        for sub in 0..2usize {
            let w = half16 * 2 + sub;
            let qreg = 24 + (w as u8);
            let smem_off = (w as i32) * 32;
            a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
            a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

            let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
            a.shf_l_imm(36, qreg, 17, c0);
            a.shf_l_imm(37, qreg, 13, Ctrl::stall(1));
            a.shf_l_imm(38, qreg, 9, Ctrl::stall(1));
            a.shf_l_imm(39, qreg, 5, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + k * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(46 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(46 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            for k in 0..4u8 {
                a.lop3_imm(36 + k, 36 + k, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.lop3_imm(36 + k, 46 + k, 0x0060_0000, 36 + k, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
            }
            a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
            a.ffma(13, 37, 29, 13, Ctrl::stall(1));
            a.ffma(18, 38, 30, 18, Ctrl::stall(1));
            a.ffma(19, 39, 31, 19, Ctrl::stall(1));
            a.fadd(23, 23, 28, false, Ctrl::stall(1));
            a.fadd(40, 40, 29, false, Ctrl::stall(1));
            a.fadd(41, 41, 30, false, Ctrl::stall(1));
            a.fadd(42, 42, 31, false, Ctrl::stall(1));

            a.shf_l_imm(36, qreg, 1, Ctrl::stall(1));
            a.shf_r_u32_imm(37, qreg, 3, Ctrl::stall(1));
            a.shf_r_u32_imm(38, qreg, 7, Ctrl::stall(1));
            a.shf_r_u32_imm(39, qreg, 11, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + (4 + k) * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(46 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(46 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            for k in 0..4u8 {
                a.lop3_imm(36 + k, 36 + k, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.lop3_imm(36 + k, 46 + k, 0x0060_0000, 36 + k, 0xEA, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
            }
            a.ffma(21, 36, 32, 21, Ctrl::stall(1));
            a.ffma(13, 37, 33, 13, Ctrl::stall(1));
            a.ffma(18, 38, 34, 18, Ctrl::stall(1));
            a.ffma(19, 39, 35, 19, Ctrl::stall(1));
            a.fadd(23, 23, 32, false, Ctrl::stall(1));
            a.fadd(40, 40, 33, false, Ctrl::stall(1));
            a.fadd(41, 41, 34, false, Ctrl::stall(1));
            a.fadd(42, 42, 35, false, if sub == 1 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }

        a.fadd(21, 21, 13, false, Ctrl::stall(1));
        a.fadd(18, 18, 19, false, Ctrl::stall(1));
        a.fadd(23, 23, 40, false, Ctrl::stall(1));
        a.fadd(41, 41, 42, false, Ctrl::alu_stall());
        a.fadd(21, 21, 18, false, Ctrl::stall(1));
        a.fadd(23, 23, 41, false, if half16 == 0 { Ctrl::alu_stall().wait_bar(5) } else { Ctrl::alu_stall() });

        if half16 == 0 {
            a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
            a.shf_l_imm(37, 22, 16, Ctrl::stall(1));
        } else {
            a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
        }
        a.fmul_imm(36, 23, -96.0, Ctrl::alu_stall());
        a.fadd(21, 21, 36, false, Ctrl::alu_stall());
        a.ffma(20, 37, 21, 20, Ctrl::alu_stall());
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 128, Ctrl::stall(1));
    a.iadd64_imm(8, 8, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 50, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_q6g16_sm89".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// 4-bit nonlinear `IQ4_XS` / `IQ4_NL` block-32 LUT decode GEMV (`IQ4_G32_F32`) with `LDGSTS`.
/// Params at `c[0x0][0x160]` (40 B): `[p_qs: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4736 B`, `regs = 56`, `barriers = 1`.
pub fn emit_gemv_iq4xs_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    const R_QS: u8 = 4; // 4..7 (keeps R1 SP intact)
    const R_X0: u8 = 8; // 8..11
    const R_X1: u8 = 12; // 12..15
    const R_PQS: u8 = 16; // 16..17
    const R_PSC: u8 = 18; // 18..19
    const R_PX: u8 = 20; // 20..21
    const R_PY: u8 = 22; // 22..23
    const R_W: u8 = 24; // 24..27
    const R_DQ: u8 = 28; // 28..31
    const R_NI: u8 = 32; // 32..35
    const R_ACC: u8 = 36;
    const R_SC: u8 = 37;
    const R_NG: u8 = 38;
    const R_GBASE: u8 = 39;
    const R_GTID: u8 = 40;
    const R_LANE: u8 = 41;
    const R_ROW: u8 = 42;
    const R_SROW: u8 = 43;
    const R_SMST: u8 = 44;
    const R_SMLD: u8 = 45;
    const R_T0: u8 = 46;
    const R_T1: u8 = 47;
    const R_T2: u8 = 48; // 48..49
    const R_N: u8 = 50;

    a.ldc64(R_PQS, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(R_PSC, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(R_PX, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(R_PY, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(R_N, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(R_NG, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(R_T0, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(R_T1, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.mov_reg(R_ACC, RZ, Ctrl::stall(1));
    a.mov_reg(R_GBASE, RZ, Ctrl::alu_stall().wait_bar(2));

    // Thread 0 initializes 64-byte KVALUES_IQ4NL f32 LUT in SMEM[4608..4672).
    a.isetp_imm(CmpOp::Eq, false, 0, R_T0, 0, Ctrl::pred_stall());
    let l_lut_done = a.new_label();
    a.bra_p(Pred::NotP(0), l_lut_done, Ctrl::stall(5));
    for chunk in 0..4usize {
        for j in 0..4usize {
            let bits = (KVALUES_IQ4NL[chunk * 4 + j] as f32).to_bits();
            a.mov_imm(R_X0 + j as u8, bits, Ctrl::stall(if j == 3 { 4 } else { 1 }));
        }
        a.sts(MemWidth::B128, RZ, R_X0, 4608 + (chunk as i32) * 16, Ctrl::stall(4));
    }
    a.bind_label(l_lut_done);

    a.shf_r_u32_imm(R_ROW, R_T0, 5, Ctrl::stall(1));
    a.lop3_imm(R_LANE, R_T0, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(R_ROW, R_T1, 8, R_ROW, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, R_ROW, R_N, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(R_SROW, R_N, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), R_SROW, R_ROW, Ctrl::alu_stall());

    a.shf_r_u32_imm(R_GTID, R_T0, 3, Ctrl::stall(1));
    a.lop3_imm(R_SMST, R_T0, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(R_SMST, R_SMST, 4, Ctrl::alu_stall());
    a.imad_imm(R_SMST, R_GTID, 144, R_SMST, Ctrl::stall(1));
    a.imad_imm(R_SMLD, R_LANE, 144, RZ, Ctrl::alu_stall());

    a.shf_l_imm(R_T2, R_T0, 4, Ctrl::alu_stall());
    a.mov_reg(R_T2 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PX, R_PX, R_T2, Ctrl::addr_stall());

    a.shf_r_u32_imm(R_T0, R_NG, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(R_NG, R_NG, 5, Ctrl::alu_stall());
    a.imad(R_T2, R_SROW, R_T0, RZ, Ctrl::stall(1));
    a.imad_hi(R_T2 + 1, R_SROW, R_T0, RZ, Ctrl::alu_stall());
    a.iadd64(R_PQS, R_PQS, R_T2, Ctrl::addr_stall());
    a.shf_l_imm(R_T2, R_LANE, 4, Ctrl::alu_stall());
    a.mov_reg(R_T2 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PQS, R_PQS, R_T2, Ctrl::addr_stall());

    a.shf_l_imm(R_T0, R_NG, 2, Ctrl::alu_stall());
    a.imad(R_T2, R_SROW, R_T0, RZ, Ctrl::stall(1));
    a.imad_hi(R_T2 + 1, R_SROW, R_T0, RZ, Ctrl::alu_stall());
    a.iadd64(R_PSC, R_PSC, R_T2, Ctrl::addr_stall());
    a.shf_l_imm(R_T2, R_LANE, 2, Ctrl::alu_stall());
    a.mov_reg(R_T2 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PSC, R_PSC, R_T2, Ctrl::addr_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, R_GBASE, R_NG, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(R_T0, R_GBASE, R_GTID, Ctrl::stall(1));
    a.iadd(R_T1, R_GBASE, R_LANE, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, R_T0, R_NG, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, R_T1, R_NG, Ctrl::pred_stall());
    a.ldgsts_p(Pred::P(0), LdgstsWidth::BypassB128, R_SMST, 0, R_PX, 0, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.ldg_p(Pred::P(2), MemWidth::B128, R_QS, R_PQS, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, R_SC, R_PSC, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(R_GBASE, R_GBASE, 32, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov_reg(R_DQ + r, RZ, Ctrl::stall(1));
    }
    a.depbar_le(0, Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemWidth::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(2).wr(4));

        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
        a.shf_l_imm(R_NI, qreg, 2, c0);
        a.shf_r_u32_imm(R_NI + 1, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(R_NI + 2, qreg, 6, Ctrl::stall(1));
        a.shf_r_u32_imm(R_NI + 3, qreg, 10, Ctrl::alu_stall());
        for k in 0..4u8 {
            a.lop3_imm(R_NI + k, R_NI + k, 0x3C, RZ, 0xC0, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        for k in 0..4u8 {
            a.lds(MemWidth::B32, R_W + k, R_NI + k, 4608, Ctrl::stall(if k == 3 { 2 } else { 1 }).wr(3));
        }
        a.ffma(R_DQ, R_W, R_X0, R_DQ, Ctrl::stall(1).wait_bar(3).wait_bar(4));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X0 + k, R_DQ + k, Ctrl::stall(1));
        }

        a.shf_r_u32_imm(R_NI, qreg, 14, Ctrl::stall(1));
        a.shf_r_u32_imm(R_NI + 1, qreg, 18, Ctrl::stall(1));
        a.shf_r_u32_imm(R_NI + 2, qreg, 22, Ctrl::stall(1));
        a.shf_r_u32_imm(R_NI + 3, qreg, 26, Ctrl::alu_stall());
        for k in 0..4u8 {
            a.lop3_imm(R_NI + k, R_NI + k, 0x3C, RZ, 0xC0, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        for k in 0..4u8 {
            a.lds(MemWidth::B32, R_W + k, R_NI + k, 4608, Ctrl::stall(if k == 3 { 2 } else { 1 }).wr(3));
        }
        a.ffma(R_DQ, R_W, R_X1, R_DQ, Ctrl::stall(1).wait_bar(3));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, R_X1 + k, R_DQ + k, if w == 3 && k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
    }

    a.fadd(R_DQ, R_DQ, R_DQ + 1, false, Ctrl::stall(1));
    a.fadd(R_DQ + 2, R_DQ + 2, R_DQ + 3, false, Ctrl::alu_stall());
    a.fadd(R_DQ, R_DQ, R_DQ + 2, false, Ctrl::alu_stall().wait_bar(5));
    a.mov_imm_p(Pred::NotP(2), R_SC, 0, Ctrl::alu_stall());
    a.ffma(R_ACC, R_SC, R_DQ, R_ACC, Ctrl::alu_stall());

    a.iadd64_imm(R_PQS, R_PQS, 512, Ctrl::stall(1));
    a.iadd64_imm(R_PSC, R_PSC, 128, Ctrl::stall(1));
    a.iadd64_imm(R_PX, R_PX, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, R_LANE, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(R_T2, R_ROW, 2, Ctrl::alu_stall());
    a.mov_reg(R_T2 + 1, RZ, Ctrl::alu_stall());
    a.iadd64(R_PY, R_PY, R_T2, Ctrl::addr_stall());
    a.stg(MemWidth::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_iq4xs_sm89".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4736,
        block_x: 256,
    }
}

/// 8-bit group-32 FP32 decode GEMV (`Q8_G32_F32`).
/// Params at `c[0x0][0x160]` (40 B): `[p_qs: u64, p_s: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_q8g32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.imad(18, 16, 11, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 11, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 5, Ctrl::alu_stall());
    a.shf_l_imm(17, 17, 2, Ctrl::alu_stall());
    a.imad(18, 16, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_r_u32_imm(18, 15, 1, Ctrl::alu_stall());
    a.shf_l_imm(18, 18, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.shf_l_imm(18, 15, 6, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 15, 4, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(40, 0x4380_0000, Ctrl::alu_stall()); // 256.0f

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 24, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 22, 4, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 512, Ctrl::stall(1));
    for &r in &[21u8, 36, 37, 38] {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    for chunk in 0..4usize {
        let w_reg = 24 + (chunk as u8);
        a.ldg(MemWidth::B128, 28, 6, (chunk as i32) * 16, Ctrl::stall(2).wr(4));
        let c0 = if chunk == 0 { Ctrl::alu_stall().wait_bar(3) } else { Ctrl::alu_stall() };
        a.lop3_imm(39, w_reg, 0x8080_8080, RZ, 0x3C, c0);
        a.shf_l_imm(32, 39, 15, Ctrl::stall(1));
        a.shf_l_imm(33, 39, 7, Ctrl::stall(1));
        a.shf_r_u32_imm(34, 39, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(35, 39, 9, Ctrl::alu_stall());
        for k in 0..4u8 {
            a.lop3_imm(32 + k, 32 + k, 0x007F_8000, 40, 0xEA, Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.fadd_imm(32 + k, 32 + k, -384.0, if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }
        a.ffma(21, 32, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(36, 33, 29, 36, Ctrl::stall(1));
        a.ffma(37, 34, 30, 37, Ctrl::stall(1));
        a.ffma(38, 35, 31, 38, if chunk == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
    }
    a.fadd(21, 21, 36, false, Ctrl::stall(1));
    a.fadd(37, 37, 38, false, Ctrl::alu_stall());
    a.fadd(21, 21, 37, false, Ctrl::alu_stall());
    a.ffma(20, 22, 21, 20, Ctrl::alu_stall().wait_bar(5));

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 2048, Ctrl::addr_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_q8g32_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// BF16 weights × FP32 activations -> FP32 output decode GEMV (`[N, K]` BF16 × `[K]` F32 -> `[N]` F32).
/// Params at `c[0x0][0x160]` (32 B): `[p_w: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 40`.
pub fn emit_gemv_bf16_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_y
    a.ldc(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // N
    a.ldc(9, SM89_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // K
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(12, 10, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(13, 10, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(14, 11, 8, 12, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 14, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // row_bytes = K * 2; p_w += row * K * 2 + lane * 16; p_x += lane * 32
    a.shf_l_imm(15, 9, 1, Ctrl::alu_stall());
    a.imad(16, 14, 15, RZ, Ctrl::stall(1));
    a.imad_hi(17, 14, 15, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.shf_l_imm(16, 13, 4, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.shf_l_imm(16, 13, 5, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());

    a.shf_l_imm(15, 13, 3, Ctrl::stall(1)); // k_pos = lane * 8
    a.mov_imm(18, 0, Ctrl::alu_stall()); // acc = 0.0

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 15, 9, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 20, 2, 0, Ctrl::stall(1).wr(3)); // 8 bf16 = 4 u32
    a.ldg(MemWidth::B128, 24, 4, 0, Ctrl::stall(1).wr(4)); // 4 f32
    a.ldg(MemWidth::B128, 28, 4, 16, Ctrl::stall(2).wr(4)); // 4 f32
    a.iadd_imm(15, 15, 256, Ctrl::alu_stall().wait_bar(3).wait_bar(4));
    for i in 0..4u8 {
        a.shf_l_imm(32, 20 + i, 16, Ctrl::stall(1)); // lo bf16 -> f32
        a.lop3_imm(33, 20 + i, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // hi bf16 -> f32
        a.ffma(18, 32, 24 + i * 2, 18, Ctrl::stall(1));
        a.ffma(18, 33, 25 + i * 2, 18, Ctrl::alu_stall());
    }
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 1024, Ctrl::addr_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 18, 19);
    a.isetp_imm(CmpOp::Ne, false, 0, 13, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 16, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 6, 18, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "gemv_bf16_sm89".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// FP32 RMSNorm: `y[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * w[d]`.
/// Params at `c[0x0][0x160]` (32 B): `[p_x: u64, p_w: u64, p_y: u64, H: u32, eps: f32]`.
/// Launch: `grid = (rows, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`, `regs = 36`, `barriers = 1`.
pub fn emit_rmsnorm_f32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // H
    a.ldc(9, SM89_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // eps
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // Advance p_x, p_y by row * H * 4.
    a.shf_l_imm(12, 8, 2, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.imad(14, 11, 12, RZ, Ctrl::stall(1));
    a.imad_hi(15, 11, 12, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::alu_stall());

    a.mov_reg(16, 10, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::alu_stall()); // sum_sq
    let l_sum = a.new_label();
    let l_sum_done = a.new_label();
    a.bind_label(l_sum);
    a.isetp(CmpOp::Ge, false, 0, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_sum_done, Ctrl::stall(5));
    a.shf_l_imm(14, 16, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(18, 2, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 20, 18, 0, Ctrl::stall(2).wr(3));
    a.iadd_imm(16, 16, 256, Ctrl::alu_stall().wait_bar(3));
    a.ffma(17, 20, 20, 17, Ctrl::alu_stall());
    a.bra(l_sum, Ctrl::stall(5));
    a.bind_label(l_sum_done);

    emit_warp_sum_f32(&mut a, 17, 20);
    a.lop3_imm(21, 10, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(22, 10, 5, Ctrl::alu_stall());
    a.shf_l_imm(22, 22, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 21, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 17, 0, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(2).wr(3));
    a.fadd(17, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(24, 26, 27, false, Ctrl::alu_stall());
    a.fadd(17, 17, 24, false, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    a.fadd(30, 30, 31, false, Ctrl::alu_stall());
    a.fadd(28, 28, 30, false, Ctrl::alu_stall());
    a.fadd(17, 17, 28, false, Ctrl::alu_stall());
    a.i2fp_u32(20, 8, Ctrl::stall(2));
    a.mufu(MufuOp::Rcp, 20, 20, Ctrl::stall(4).wr(3));
    a.ffma(17, 17, 20, 9, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rsq, 17, 17, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));

    a.mov_reg(16, 10, Ctrl::alu_stall());
    let l_out = a.new_label();
    let l_exit = a.new_label();
    a.bind_label(l_out);
    a.isetp(CmpOp::Ge, false, 0, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(14, 16, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(18, 2, 14, Ctrl::stall(1));
    a.iadd64(20, 4, 14, Ctrl::stall(1));
    a.iadd64(22, 6, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 24, 18, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 25, 20, 0, Ctrl::stall(2).wr(3));
    a.iadd_imm(16, 16, 256, Ctrl::alu_stall().wait_bar(3));
    a.fmul(24, 24, 17, Ctrl::alu_stall());
    a.fmul(24, 24, 25, Ctrl::alu_stall());
    a.stg(MemWidth::B32, 22, 24, 0, Ctrl::stall(2));
    a.bra(l_out, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "rmsnorm_f32_sm89".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Fused per-head gated RMSNorm (`d = 128`) for Qwen3.5 DeltaNet.
/// Params at `c[0x0][0x160]` (36 B): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
/// Launch: `grid = (32, 1, 1)`, `block = (128, 1, 1)`, `smem = 256 B`, `regs = 36`, `barriers = 1`.
pub fn emit_rmsnorm_gated_d128_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(14, 12, 128, 11, Ctrl::alu_stall().wait_bar(2));
    a.shf_l_imm(14, 14, 2, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.shf_l_imm(16, 11, 2, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 14, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 18, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 19, 4, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 20, 6, 0, Ctrl::stall(2).wr(4));

    a.fmul(21, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut a, 21, 22);
    a.lop3_imm(22, 11, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(23, 11, 5, Ctrl::alu_stall());
    a.shf_l_imm(23, 23, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 22, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 23, 21, 0, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    a.mov_imm(23, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 23, 0, Ctrl::stall(2).wr(3));
    a.fadd(21, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(24, 26, 27, false, Ctrl::alu_stall());
    a.fadd(21, 21, 24, false, Ctrl::alu_stall());
    a.mov_imm(22, (1.0f32 / 128.0f32).to_bits(), Ctrl::alu_stall());
    a.ffma(21, 21, 22, 10, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 21, 21, Ctrl::stall(4).wr(3));

    a.fmul_imm(22, 20, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Ex2, 22, 22, Ctrl::stall(4).wr(4));
    a.fadd_imm(22, 22, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Rcp, 22, 22, Ctrl::stall(4).wr(4));
    a.fmul(20, 20, 22, Ctrl::alu_stall().wait_bar(4));

    a.fmul(18, 18, 21, Ctrl::alu_stall().wait_bar(3));
    a.fmul(18, 18, 19, Ctrl::alu_stall());
    a.fmul(18, 18, 20, Ctrl::alu_stall());
    a.stg(MemWidth::B32, 8, 18, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "rmsnorm_gated_d128_sm89".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 256,
        block_x: 128,
    }
}

/// FP32 SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
/// Params at `c[0x0][0x160]` (28 B): `[p_gate: u64, p_up: u64, p_out: u64, n: u32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_swiglu_f32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(12, 11, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::stall(1));
    a.iadd64(4, 4, 12, Ctrl::stall(1));
    a.iadd64(6, 6, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 14, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 15, 4, 0, Ctrl::stall(2).wr(3));
    a.fmul_imm(16, 14, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Ex2, 16, 16, Ctrl::stall(4).wr(3));
    a.fadd_imm(16, 16, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 16, 16, Ctrl::stall(4).wr(3));
    a.fmul(14, 14, 16, Ctrl::alu_stall().wait_bar(3));
    a.fmul(14, 14, 15, Ctrl::alu_stall());
    a.stg(MemWidth::B32, 6, 14, 0, Ctrl::stall(5));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "swiglu_f32_sm89".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// FP32 vector add: `out[i] = a[i] + b[i]`.
/// Params at `c[0x0][0x160]` (28 B): `[p_a: u64, p_b: u64, p_out: u64, n: u32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_vec_add_f32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(12, 11, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::stall(1));
    a.iadd64(4, 4, 12, Ctrl::stall(1));
    a.iadd64(6, 6, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 14, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 15, 4, 0, Ctrl::stall(2).wr(3));
    a.fadd(14, 14, 15, false, Ctrl::alu_stall().wait_bar(3));
    a.stg(MemWidth::B32, 6, 14, 0, Ctrl::stall(5));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "vec_add_f32_sm89".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// KV cache append: copies `k[0..kv_dim]` and `v[0..kv_dim]` into `cache[pos]`.
/// Params at `c[0x0][0x160]` (40 B): `[p_k: u64, p_v: u64, p_kc: u64, p_vc: u64, pos: u32, kv_dim: u32]`.
/// Launch: `grid = ((kv_dim + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_kv_append_f32_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // pos
    a.ldc(11, SM89_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // kv_dim
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(14, 13, 256, 12, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 14, 11, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::stall(1));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.imad(18, 10, 11, 14, Ctrl::alu_stall());
    a.shf_l_imm(16, 18, 2, Ctrl::alu_stall());
    a.iadd64(6, 6, 16, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 20, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 21, 4, 0, Ctrl::stall(2).wr(3));
    a.stg(MemWidth::B32, 6, 20, 0, Ctrl::stall(1).wait_bar(3));
    a.stg(MemWidth::B32, 8, 21, 0, Ctrl::stall(5));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "kv_append_f32_sm89".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Causal 4-tap depthwise Conv1D + rolling state shift + SiLU for Qwen3.5 DeltaNet.
/// Params at `c[0x0][0x160]` (36 B): `[p_in: u64, p_state: u64, p_w: u64, p_out: u64, c_dim: u32]`.
/// Launch: `grid = ((C + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_conv1d_silu_k4_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();
    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(13, 12, 256, 11, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 13, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(14, 13, 2, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.shf_l_imm(16, 10, 2, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 14, Ctrl::stall(1));
    a.iadd64(4, 4, 14, Ctrl::alu_stall());
    a.iadd64(18, 4, 16, Ctrl::alu_stall());
    a.iadd64(20, 18, 16, Ctrl::stall(1));
    a.shf_l_imm(14, 13, 4, Ctrl::alu_stall());
    a.iadd64(6, 6, 14, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 22, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 23, 4, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 24, 18, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 25, 20, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 28, 6, 0, Ctrl::stall(2).wr(4));

    a.stg(MemWidth::B32, 4, 24, 0, Ctrl::stall(1).wait_bar(3));
    a.stg(MemWidth::B32, 18, 25, 0, Ctrl::stall(1));
    a.stg(MemWidth::B32, 20, 22, 0, Ctrl::stall(1));

    a.fmul(26, 23, 28, Ctrl::alu_stall().wait_bar(4));
    a.ffma(26, 24, 29, 26, Ctrl::alu_stall());
    a.ffma(26, 25, 30, 26, Ctrl::alu_stall());
    a.ffma(26, 22, 31, 26, Ctrl::alu_stall());

    a.fmul_imm(27, 26, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 27, 27, Ctrl::stall(4).wr(3));
    a.fadd_imm(27, 27, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 27, 27, Ctrl::stall(4).wr(3));
    a.fmul(26, 26, 27, Ctrl::alu_stall().wait_bar(3));
    a.stg(MemWidth::B32, 8, 26, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "conv1d_silu_k4_sm89".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Qwen3.5 Gated DeltaNet single-token recurrence (`H_v = 32, H_k = 16, S = 128`).
/// Params at `c[0x0][0x160]` (60 B):
/// `[p_qkv: u64, p_alpha: u64, p_beta: u64, p_dt_bias: u64, p_ssm_a: u64, p_state: u64, p_out: u64, eps_sq: f32]`.
/// Launch: `grid = (512, 1, 1)`, `block = (256, 1, 1)`, `regs = 64`.
pub fn emit_deltanet_step_d128_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc64(12, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM89_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(16, SM89_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1));
    a.s2r(17, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(18, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(19, 17, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(20, 17, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(21, 18, 8, 19, Ctrl::alu_stall());
    a.shf_r_u32_imm(22, 21, 7, Ctrl::stall(1));
    a.lop3_imm(23, 21, 127, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(24, 22, 15, RZ, 0xC0, Ctrl::alu_stall());

    a.shf_l_imm(26, 24, 9, Ctrl::alu_stall());
    a.imad_imm(26, 20, 16, 26, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(36, 2, 26, Ctrl::addr_stall().wait_bar(1));
    a.ldg(MemWidth::B128, 28, 36, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 32, 36, 2048 * 4, Ctrl::stall(1).wr(3));

    a.shf_l_imm(26, 21, 2, Ctrl::alu_stall());
    a.iadd64(54, 2, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 38, 54, 4096 * 4, Ctrl::stall(1).wr(4));

    a.shf_l_imm(26, 22, 2, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::stall(1));
    a.iadd64(6, 6, 26, Ctrl::stall(1));
    a.iadd64(8, 8, 26, Ctrl::stall(1));
    a.iadd64(10, 10, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 39, 4, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 40, 6, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 41, 8, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 42, 10, 0, Ctrl::stall(1).wr(4));

    a.shf_l_imm(26, 21, 9, Ctrl::alu_stall());
    a.imad_imm(26, 20, 16, 26, Ctrl::alu_stall());
    a.iadd64(12, 12, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 44, 12, 0, Ctrl::stall(2).wr(2));

    a.fmul(48, 28, 28, Ctrl::alu_stall().wait_bar(3));
    a.ffma(48, 29, 29, 48, Ctrl::alu_stall());
    a.ffma(48, 30, 30, 48, Ctrl::alu_stall());
    a.ffma(48, 31, 31, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.fmul_imm(48, 48, 1.0f32 / 128.0f32.sqrt(), Ctrl::alu_stall().wait_bar(3));
    for r in 28..32u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    a.fmul(48, 32, 32, Ctrl::alu_stall());
    a.ffma(48, 33, 33, 48, Ctrl::alu_stall());
    a.ffma(48, 34, 34, 48, Ctrl::alu_stall());
    a.ffma(48, 35, 35, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for r in 32..36u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    a.fmul_imm(49, 40, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Ex2, 49, 49, Ctrl::stall(4).wr(3));
    a.fadd_imm(49, 49, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 40, 49, Ctrl::stall(4).wr(3));

    a.fadd(50, 39, 41, false, Ctrl::alu_stall());
    a.mov_imm(51, 20.0f32.to_bits(), Ctrl::alu_stall());
    a.fmnmx(52, 50, 51, false, Ctrl::alu_stall());
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(4));
    a.fadd_imm(52, 52, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Lg2, 52, 52, Ctrl::stall(4).wr(4));
    a.fmul_imm(52, 52, std::f32::consts::LN_2, Ctrl::alu_stall().wait_bar(4));
    a.fsetp_imm(CmpOp::Gt, 0, 50, 20.0, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 52, 50, Ctrl::alu_stall());
    a.fmul(52, 52, 42, Ctrl::alu_stall());
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 49, 52, Ctrl::stall(4).wr(4));

    a.fmul(44, 44, 49, Ctrl::stall(1).wait_bar(4).wait_bar(2));
    a.fmul(45, 45, 49, Ctrl::stall(1));
    a.fmul(46, 46, 49, Ctrl::stall(1));
    a.fmul(47, 47, 49, Ctrl::alu_stall());

    a.fmul(50, 44, 32, Ctrl::alu_stall());
    a.ffma(50, 45, 33, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 34, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 35, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    a.fadd(50, 50, 38, true, Ctrl::alu_stall().wait_bar(3));
    a.fmul(50, 50, 40, Ctrl::alu_stall());

    a.ffma(44, 32, 50, 44, Ctrl::stall(1));
    a.ffma(45, 33, 50, 45, Ctrl::stall(1));
    a.ffma(46, 34, 50, 46, Ctrl::stall(1));
    a.ffma(47, 35, 50, 47, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 12, 44, 0, Ctrl::stall(2));

    a.fmul(50, 44, 28, Ctrl::alu_stall());
    a.ffma(50, 45, 29, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 30, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 31, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    a.isetp_imm(CmpOp::Ne, false, 0, 20, 0, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(26, 21, 2, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(14, 14, 26, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 14, 50, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "deltanet_step_d128_sm89".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim = 64`) for Qwen3.5 full GQA.
/// Params at `c[0x0][0x160]` (48 B):
/// `[p_src: u64, p_w: u64, p_cos: u64, p_sin: u64, p_dst: u64, src_stride_elems: u32, eps: f32]`.
/// Launch: `grid = (n_heads, 1, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`, `regs = 40`, `barriers = 1`.
pub fn emit_qwen35_head_norm_rope_d256_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM89_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(14, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(15, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad(16, 15, 12, 14, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.shf_l_imm(16, 16, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::stall(1));
    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 18, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 19, 4, 0, Ctrl::stall(2).wr(4));

    a.fmul(20, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut a, 20, 21);
    a.lop3_imm(21, 14, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(22, 14, 5, Ctrl::alu_stall());
    a.shf_l_imm(22, 22, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 21, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 20, 1024, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    a.mov_imm(22, 1024, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(2).wr(3));
    a.fadd(20, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(24, 26, 27, false, Ctrl::alu_stall());
    a.fadd(20, 20, 24, false, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    a.fadd(30, 30, 31, false, Ctrl::alu_stall());
    a.fadd(28, 28, 30, false, Ctrl::alu_stall());
    a.fadd(20, 20, 28, false, Ctrl::alu_stall());
    a.mov_imm(21, (1.0f32 / 256.0f32).to_bits(), Ctrl::alu_stall());
    a.ffma(20, 20, 21, 13, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 20, 20, Ctrl::stall(4).wr(3));

    a.fmul(18, 18, 20, Ctrl::alu_stall().wait_bar(3));
    a.fmul(18, 18, 19, Ctrl::alu_stall().wait_bar(4));
    a.shf_l_imm(22, 14, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 64, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 18, 0, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    let l_store = a.new_label();
    a.isetp_imm(CmpOp::Ge, false, 0, 14, 64, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_store, Ctrl::stall(5));

    a.lop3_imm(23, 14, 31, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(24, 14, 32, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(24, 24, 2, Ctrl::alu_stall());
    a.lds(MemWidth::B32, 25, 24, 0, Ctrl::stall(2).wr(3));

    a.shf_l_imm(16, 23, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 16, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 26, 6, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 27, 8, 0, Ctrl::stall(2).wr(4));

    a.fmul(28, 18, 26, Ctrl::alu_stall().wait_bar(4));
    a.fmul(29, 25, 27, Ctrl::alu_stall().wait_bar(3));
    a.fadd(30, 29, 28, true, Ctrl::stall(1));
    a.fadd(31, 28, 29, false, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 32, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 18, 30, Ctrl::stall(1));
    a.mov_reg_p(Pred::NotP(0), 18, 31, Ctrl::alu_stall());

    a.bind_label(l_store);
    a.imad_imm(16, 15, 256, 14, Ctrl::alu_stall());
    a.shf_l_imm(16, 16, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(10, 10, 16, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 10, 18, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "qwen35_head_norm_rope_d256_sm89".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

/// Register-resident causal GQA FlashDecoding (`head_dim = 256`) with fused sigmoid output gate.
/// Params at `c[0x0][0x160]` (56 B):
/// `[p_q: u64, p_k: u64, p_v: u64, p_q_full: u64, p_o: u64, seq_len: u32, n_kv: u32, gqa: u32, scale: f32]`.
/// Launch: `grid = (n_heads, 1, 1)`, `block = (32, 1, 1)`, `regs = 64`.
pub fn emit_attention_decode_d256_gated_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM89_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.ldc(14, SM89_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(15, SM89_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1));
    a.s2r(16, SReg::LaneId, Ctrl::stall(1).wr(2));
    a.s2r(17, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.mov_imm(18, 0, Ctrl::stall(1).wait_bar(1).wait_bar(2));
    a.mov_reg(19, 17, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 19, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(38, 14, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(38, 38, 1, Ctrl::alu_stall());
    a.iadd(19, 19, 38, Ctrl::stall(1));
    a.iadd_imm(18, 18, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    a.shf_l_imm(38, 17, 10, Ctrl::alu_stall());
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 38, Ctrl::stall(1));
    a.iadd64(10, 10, 38, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 24, 2, 512, Ctrl::stall(1).wr(3));

    a.shf_l_imm(38, 17, 11, Ctrl::alu_stall());
    a.iadd_imm(38, 38, 1024, Ctrl::alu_stall());
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.iadd64(8, 8, 38, Ctrl::addr_stall());

    a.shf_l_imm(38, 18, 10, Ctrl::alu_stall());
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());

    a.shf_l_imm(38, 13, 10, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::stall(1));

    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::alu_stall().wait_bar(3));

    a.fmul_imm(15, 15, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    for r in 20..28u8 {
        a.fmul(r, r, 15, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());

    let l_tok = a.new_label();
    let l_tok_done = a.new_label();
    a.bind_label(l_tok);
    a.isetp(CmpOp::Ge, false, 0, 19, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_tok_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 40, 4, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 44, 4, 512, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 48, 6, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 52, 6, 512, Ctrl::stall(2).wr(4));
    a.iadd_imm(19, 19, 1, Ctrl::stall(1));

    a.fmul(56, 20, 40, Ctrl::alu_stall().wait_bar(3));
    for i in 1..8u8 {
        a.ffma(56, 20 + i, 40 + i, 56, Ctrl::alu_stall());
    }
    emit_warp_sum_f32(&mut a, 56, 57);

    a.fmnmx(57, 36, 56, true, Ctrl::alu_stall());
    a.fadd(58, 57, 36, true, Ctrl::stall(1));
    a.fadd(59, 57, 56, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 58, 58, Ctrl::stall(1).wr(3));
    a.mufu(MufuOp::Ex2, 59, 59, Ctrl::stall(4).wr(3));
    a.mov_reg(36, 57, Ctrl::stall(1));
    a.ffma(37, 37, 58, 59, Ctrl::alu_stall().wait_bar(3));

    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 58, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(4));
    for i in 0..8u8 {
        a.ffma(28 + i, 59, 48 + i, 28 + i, Ctrl::stall(1));
    }
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());
    a.bra(l_tok, Ctrl::stall(5));

    a.bind_label(l_tok_done);
    a.ldg(MemWidth::B128, 40, 8, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 8, 512, Ctrl::stall(1).wr(4));
    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));

    for i in 0..8u8 {
        let ar = 28 + i;
        let gr = 40 + i;
        a.fmul(ar, ar, 37, Ctrl::stall(1));
        a.fmul_imm(56, gr, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 56, 56, Ctrl::stall(4).wr(3));
        a.fadd_imm(56, 56, 1.0, Ctrl::alu_stall().wait_bar(3));
        a.mufu(MufuOp::Rcp, 56, 56, Ctrl::stall(4).wr(3));
        a.fmul(ar, ar, 56, Ctrl::alu_stall().wait_bar(3));
    }
    a.stg(MemWidth::B128, 10, 28, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 10, 32, 512, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "attention_decode_d256_gated_sm89".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// GPU Argmax Stage 1: reduces `p_logits[0..n]` across `256` CTAs into `(val, idx)` pairs.
/// Params at `c[0x0][0x160]` (28 B): `[p_logits: u64, p_pval: u64, p_pidx: u64, n: u32]`.
/// Launch: `grid = (256, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`, `regs = 44`, `barriers = 1`.
pub fn emit_argmax_stage1_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(12, (-1.0e38f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(13, 0, Ctrl::alu_stall().wait_bar(1));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));
    a.shf_l_imm(14, 11, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(16, 2, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 18, 16, 0, Ctrl::stall(2).wr(3));
    a.fsetp(CmpOp::Gt, 0, 18, 12, Ctrl::pred_stall().wait_bar(3));
    a.mov_reg_p(Pred::P(0), 12, 18, Ctrl::stall(1));
    a.mov_reg_p(Pred::P(0), 13, 11, Ctrl::stall(1));
    a.iadd_imm(11, 11, 256 * 256, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 32, 22, 32, Ctrl::stall(1).wr(4));
    a.lds(MemWidth::B128, 36, 22, 48, Ctrl::stall(2).wr(4));
    a.mov_reg(12, 24, Ctrl::stall(1).wait_bar(3));
    a.mov_reg(13, 32, Ctrl::alu_stall().wait_bar(4));
    for w in 1..8u8 {
        a.fsetp(CmpOp::Gt, 0, 24 + w, 12, Ctrl::pred_stall());
        a.mov_reg_p(Pred::P(0), 12, 24 + w, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), 13, 32 + w, Ctrl::alu_stall());
    }
    a.shf_l_imm(14, 10, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 14, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 4, 12, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 6, 13, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "argmax_stage1_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// GPU Argmax Stage 2: reduces `256` `(val, idx)` partial winners into one `u32` token ID.
/// Params at `c[0x0][0x160]` (24 B): `[p_pval: u64, p_pidx: u64, p_out_id: u64]`.
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`, `regs = 44`, `barriers = 1`.
pub fn emit_argmax_stage2_sm89() -> GeneratedKernelSm89 {
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(2, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(2).wr(2));

    a.shf_l_imm(14, 9, 2, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    a.iadd64(4, 4, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 12, 2, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 13, 4, 0, Ctrl::stall(2).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 32, 22, 32, Ctrl::stall(1).wr(4));
    a.lds(MemWidth::B128, 36, 22, 48, Ctrl::stall(2).wr(4));
    a.mov_reg(12, 24, Ctrl::stall(1).wait_bar(3));
    a.mov_reg(13, 32, Ctrl::alu_stall().wait_bar(4));
    for w in 1..8u8 {
        a.fsetp(CmpOp::Gt, 0, 24 + w, 12, Ctrl::pred_stall());
        a.mov_reg_p(Pred::P(0), 12, 24 + w, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), 13, 32 + w, Ctrl::alu_stall());
    }
    a.stg(MemWidth::B32, 6, 13, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: "argmax_stage2_sm89".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Multi-GPU `TP=2..8` FP32 `vec4` AllReduce sum (`out[i] += sum_{r=0..tp} shard[r][i]`).
/// Supports both L40S/L4/RTX 6000 Ada BAR1 P2P buffers and pinned Host-AR sysmem buffers.
/// Params at `c[0x0][0x160]` (44 B): `[p_x: u64, s0: u64, s1: u64, s2: u64, s3: u64, n_vec4: u32]`.
/// Launch: `grid = ((n_vec4 + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_gpu_ar_f32_reduce_add_sm89(tp: u8) -> GeneratedKernelSm89 {
    assert!((2..=4).contains(&tp), "reduce-add tile supports 2..=4 shards per pass (chain 2 passes for TP=8)");
    let mut a = Sm89Asm::new();
    a.emit_prologue();

    a.ldc64(16, SM89_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(18, SM89_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // s0
    a.ldc64(20, SM89_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // s1
    if tp >= 3 {
        a.ldc64(22, SM89_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // s2
    }
    if tp >= 4 {
        a.ldc64(24, SM89_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // s3
    }
    a.ldc(26, SM89_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // n_vec4
    a.s2r(27, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(28, SReg::CtaIdX, Ctrl::stall(2).wr(2));
    a.imad_imm(29, 28, 256, 27, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 29, 26, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(30, 29, 4, Ctrl::alu_stall()); // vec4 * 16B
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.iadd64(16, 16, 30, Ctrl::stall(1));
    a.iadd64(18, 18, 30, Ctrl::stall(1));
    a.iadd64(20, 20, 30, if tp == 2 { Ctrl::addr_stall() } else { Ctrl::stall(1) });
    if tp >= 3 {
        a.iadd64(22, 22, 30, if tp == 3 { Ctrl::addr_stall() } else { Ctrl::stall(1) });
    }
    if tp >= 4 {
        a.iadd64(24, 24, 30, Ctrl::addr_stall());
    }
    a.ldg(MemWidth::B128, 0, 16, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 4, 18, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 8, 20, 0, Ctrl::stall(2).wr(3));
    if tp >= 3 {
        a.ldg(MemWidth::B128, 12, 22, 0, Ctrl::stall(2).wr(4));
    }
    for k in 0..4u8 {
        a.fadd(k, k, 4 + k, false, if k == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) });
    }
    for k in 0..4u8 {
        a.fadd(k, k, 8 + k, false, Ctrl::stall(1));
    }
    if tp >= 3 {
        for k in 0..4u8 {
            a.fadd(k, k, 12 + k, false, if k == 0 { Ctrl::stall(1).wait_bar(4) } else { Ctrl::stall(1) });
        }
    }
    if tp >= 4 {
        a.ldg(MemWidth::B128, 12, 24, 0, Ctrl::stall(2).wr(4));
        for k in 0..4u8 {
            a.fadd(k, k, 12 + k, false, if k == 0 { Ctrl::stall(1).wait_bar(4) } else { Ctrl::stall(1) });
        }
    }
    a.stg(MemWidth::B128, 16, 0, 0, Ctrl::stall(5));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm89 {
        name: format!("gpu_ar_f32_reduce_add_tp{tp}_sm89"),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Complete list of Ada Lovelace `sm_89` kernels audited by `--audit-sass-sm89`
/// and verified offline with `nvdisasm`.
pub fn all_sm89_kernels() -> Vec<GeneratedKernelSm89> {
    vec![
        emit_smoke_write_tid_sm89(),
        emit_cp_async_copy_sm89(),
        emit_fp8_qmma_16832_sm89(QmmaFp8Fmt::E4m3E4m3),
        emit_fp8_qmma_16832_sm89(QmmaFp8Fmt::E5m2E5m2),
        emit_fp8_qmma_16832_sm89(QmmaFp8Fmt::E4m3E5m2),
        emit_fp8_qmma_16832_sm89(QmmaFp8Fmt::E5m2E4m3),
        emit_hmma_16816_f32_sm89(),
        emit_bf16_hmma_16816_sm89(),
        emit_imma_16832_s8_sm89(),
        emit_exl3_gemv_idp4a_sm89(),
        emit_exl3_gemv_imma_sm89(),
        emit_gemv_q4g32_sm89(),
        emit_gemv_q5g32_sm89(),
        emit_gemv_q6g16_sm89(),
        emit_gemv_iq4xs_sm89(),
        emit_gemv_q8g32_sm89(),
        emit_gemv_bf16_sm89(),
        emit_rmsnorm_f32_sm89(),
        emit_rmsnorm_gated_d128_sm89(),
        emit_swiglu_f32_sm89(),
        emit_vec_add_f32_sm89(),
        emit_kv_append_f32_sm89(),
        emit_conv1d_silu_k4_sm89(),
        emit_deltanet_step_d128_sm89(),
        emit_qwen35_head_norm_rope_d256_sm89(),
        emit_attention_decode_d256_gated_sm89(),
        emit_argmax_stage1_sm89(),
        emit_argmax_stage2_sm89(),
        emit_gpu_ar_f32_reduce_add_sm89(2),
        emit_gpu_ar_f32_reduce_add_sm89(4),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm89::audit_kernel_sm89;
    use crate::cubin_sm89::{emit_sm89_cubin, parse_sm89_cubin, CubinKernelSpecSm89, CubinParamSm89};

    #[test]
    fn all_30_sm89_kernels_pass_static_audit() {
        let kernels = all_sm89_kernels();
        assert_eq!(kernels.len(), 30);
        let mut total_qmma = 0usize;
        let mut total_hmma = 0usize;
        let mut total_imma = 0usize;
        let mut total_ldgsts = 0usize;
        let mut total_idp4a = 0usize;
        for k in &kernels {
            let rep = audit_kernel_sm89(k);
            assert!(
                rep.ok(),
                "sm_89 kernel {} failed static audit: {:?}",
                k.name,
                rep.violations
            );
            // Enforce top-2 reserved GPR rule (max_gpr <= regs - 3) across every sm_89 kernel.
            assert!(
                (rep.max_gpr_used as u32) <= rep.declared_regs.saturating_sub(3),
                "sm_89 kernel {} violates top-2 reserved GPR rule: max R{} with regs={}",
                k.name,
                rep.max_gpr_used,
                rep.declared_regs
            );
            total_qmma += rep.qmma_count;
            total_hmma += rep.hmma_count;
            total_imma += rep.imma_count;
            total_ldgsts += rep.ldgsts_count;
            total_idp4a += rep.idp4a_count;
        }
        assert!(total_qmma >= 4, "expected all 4 native FP8 QMMA kernels");
        assert!(total_hmma >= 2, "expected native FP16 and BF16 HMMA kernels");
        assert!(total_imma >= 2, "expected native INT8 IMMA kernels");
        assert!(total_ldgsts >= 12, "expected LDGSTS cp.async kernels");
        assert!(total_idp4a >= 1, "expected native IDP.4A EXL3 kernel");
    }

    #[test]
    fn export_all_sm89_kernels_to_cubin_roundtrip() {
        let kernels = all_sm89_kernels();
        let params = [CubinParamSm89 { offset: 0x00, size: 8 }];
        let specs: Vec<CubinKernelSpecSm89<'_>> = kernels
            .iter()
            .map(|k| CubinKernelSpecSm89 { kernel: k, params: &params })
            .collect();
        let cubin = emit_sm89_cubin(&specs);
        for k in &kernels {
            let parsed = parse_sm89_cubin(&cubin, &k.name).expect("kernel missing in cubin");
            assert_eq!(parsed.code, k.code);
            assert_eq!(parsed.param_cbank_offset, 0x0160);
        }
        // Optional dump path used by offline CPU-only nvdisasm verification.
        if let Ok(path) = std::env::var("DYALITH_DUMP_SM89_CUBIN") {
            std::fs::write(&path, &cubin).expect("write sm_89 cubin");
        }
    }
}
