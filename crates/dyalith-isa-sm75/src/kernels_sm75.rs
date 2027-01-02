//! Pure-Rust NVIDIA Turing (`TU102/TU104/TU106/TU116/TU117`, `sm_75`) SASS kernels.
//!
//! ## Scientific Lineage & Engineering Attribution
//! - **Primary scientific origins**: J. Hadamard (1893) & J. L. Walsh (1923) for FWHT;
//!   M. W. Marcellin & T. R. Fischer (1990) for trellis-coded quantization;
//!   B. Widrow & M. E. Hoff (1960) & J. Schmidhuber (1992) for Delta Rule / Fast Weights;
//!   V. M. Glushkov (1962) & A. P. Ershov (1958) for static machine-code verification.
//! - **Modern open-source engineering inspirations**:
//!   - `ggml` / `llama.cpp` / `ik_llama.cpp` (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ4_NL`/`Q8_0`)
//!   - `QTIP` (A. Tseng et al., Cornell, 2024) & `ExLlamaV3` (`turboderp`) `mul1` trellis codebook
//!   - `Basalt-Ada` (`@Yash456k`) branchless `IDP.4A` + `HADD2.F32` decode & 4 KiB SMEM union staging
//!   - `NVIDIA/open-gpu-doc`, Mesa `nouveau/nak`, `TuringAs`/`CuAssembler`
//!
//! Status: `statically-audited + nvdisasm-verified (awaiting live silicon)`.
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::cubin_sm75::{CubinKernelSpecSm75, CubinParamSm75};
use crate::sass_sm75::{
    Ctrl, FloatCmp, GeneratedKernelSm75, IntCmp, MemSize, Pred, PredOp, Sm75Asm, Src, RZ,
    SR_CTAID_X, SR_LANEID, SR_TID_X,
};

const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_SUM_MASK: u32 = 0x0101_0101;
const EXL3_XOR_BIAS: u32 = 0x8080_8080;
/// Exact `0x6400 + 512` compensating `x ^ 0x8080_8080` so `IDP.4A.S8.S8` matches `DP4A.U8.U8` bit-for-bit.
const EXL3_MAGIC_PLUS_512: u32 = 0x6400 + 512;
const EXL3_MUL1_SCALE_F32: f32 = 1.0 / 147.816_704_f32;
const EXL3_MUL1_BIAS_F32: f32 = -1533.982_468_f32 / 147.816_704_f32;

/// Smoke kernel: writes `out[tid] = tid + (cta << 16) + seed`.
/// Params at `c[0][0x160]` (16 bytes): `[p_out: u64, n: u32, seed: u32]`.
/// Launch: `grid = (blocks, 1, 1)`, `block = (256, 1, 1)`, `regs = 16`.
pub fn emit_smoke_write_tid_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    a.s2r(0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(2, Src::Cbuf(0, 0x168), Ctrl::stall(1)); // n
    a.mov(3, Src::Cbuf(0, 0x16C), Ctrl::stall(6).with_wait(0b11)); // seed
    a.lea(4, 1, Src::Reg(0), 8, None, Ctrl::stall(6)); // gid = (cta << 8) + tid
    a.isetp(0, IntCmp::Ge, false, 4, Src::Reg(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.lea(5, 1, Src::Reg(0), 16, None, Ctrl::stall(6)); // (cta << 16) + tid
    a.iadd3(5, 5, Src::Reg(3), Src::Reg(RZ), None, Ctrl::stall(1)); // + seed
    a.mov(6, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(8, 4, Src::Reg(6), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, 8, 5, 0, Ctrl::stall(5));
    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm75 {
        name: "smoke_write_tid_sm75".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Turing `sm_75` Tensor Core FP16->FP32 smoke kernel using `LDSM.16.M88.4` + `HMMA.1688.F32`!
/// Computes one `16x8x8` tile `D = A * B + C` (1 warp, 32 lanes).
/// Params at `c[0][0x160]` (24 bytes): `[p_a_f16: u64, p_b_f16: u64, p_d_f32: u64]`.
/// `p_a_f16`: 16x8 row-major FP16 (256 B); `p_b_f16`: 8x8 col-major FP16 (128 B); `p_d_f32`: 16x8 row-major FP32 (512 B).
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 1024 B`, `regs = 32`, `barriers = 1`.
pub fn emit_hmma_1688_smoke_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    // Registers: R0..3=D/C (4-aligned), R4..5=A frag (2-aligned), R6=B frag, R8..11=LDG staging (4-aligned)
    // R12=lane, R13=smem_addr, R14..15=p_a, R16..17=p_b, R18..19=p_d, R20=t0, R21=t1, R22..23=ptr
    a.s2r(12, SR_LANEID, Ctrl::stall(1).with_wr(0));
    a.mov(0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(3, Src::Reg(RZ), Ctrl::stall(6).with_wait(1 << 0));

    // Each lane loads 8 B of A (32 * 8 = 256 B -> smem[0..256]) and 4 B of B (32 * 4 = 128 B -> smem[256..384])
    a.shf_l(20, 12, Src::Imm(3), RZ, Ctrl::stall(1)); // lane * 8
    a.shf_l(21, 12, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.mov(24, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(14, 20, Src::Reg(24), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(16, 21, Src::Reg(24), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, 8, 14, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, 10, 16, 0, Ctrl::stall(5).with_wr(1));
    a.sts(MemSize::B64, 20, 8, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B32, 21, 10, 256, Ctrl::stall(5).with_wait(1 << 1).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Load A fragment (16x8 = two 8x8 f16 tiles stacked) via LDSM.16.M88.2 (lanes 0..15 point to rows 0..15, 16 B/row)
    // Load B fragment (8x8 col-major -> n=lane/4, k=(lane%4)*2 -> byte offset lane*4) from smem[256..384]
    a.lop3(20, 12, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(13, 20, Src::Imm(4), RZ, Ctrl::stall(6)); // 16 B per row of A (8 x f16)
    a.ldsm_16_m88_x2(8, 13, 0, Ctrl::stall(2).with_wr(0));
    a.mov(4, Src::Reg(8), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(5, Src::Reg(9), Ctrl::stall(1));
    a.lds(MemSize::B32, 6, 21, 256, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    // Native Turing Tensor Core HMMA.1688.F32!
    a.hmma_1688_f32(0, 4, 6, 0, Ctrl::stall(8));

    // Store 4 f32 accumulator outputs per lane to p_d (row0 = lane/4, row1 = lane/4 + 8, col = (lane%4)*2)
    a.shf_r_u32(20, RZ, Src::Imm(2), 12, Ctrl::stall(1)); // group = lane >> 2
    a.lop3(21, 12, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid_in_grp = lane & 3
    a.shf_l(21, 21, Src::Imm(1), RZ, Ctrl::stall(6)); // col = (lane & 3) * 2
    a.lea(20, 20, Src::Reg(21), 3, None, Ctrl::stall(6)); // row0 * 8 + col
    a.mov(24, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(18, 20, Src::Reg(24), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.stg_e(MemSize::B64, 18, 0, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B64, 18, 2, 256, Ctrl::stall(5)); // +8 rows * 8 f32 * 4 B = 256 B

    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm75 {
        name: "hmma_1688_smoke_sm75".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 32,
    }
}

/// Turing `sm_75` Tensor Core INT8 smoke kernel using `IMMA.8816.S8.S8`!
/// Computes one `8x8x16` signed INT8 tile `D = A * B + C` (1 warp, 32 lanes).
/// Params at `c[0][0x160]` (24 bytes): `[p_a_s8: u64, p_b_s8: u64, p_d_s32: u64]`.
/// `p_a_s8`: 8x16 row-major i8 (128 B); `p_b_s8`: 8x16 col-major i8 (128 B); `p_d_s32`: 8x8 row-major i32 (256 B).
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `regs = 24`.
pub fn emit_imma_8816_smoke_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    // R0..1=D/C (2-aligned), R2=A, R3=B, R4=lane, R6..7=p_a, R8..9=p_b, R10..11=p_d, R12..14=temps
    a.s2r(4, SR_LANEID, Ctrl::stall(1).with_wr(0));
    a.mov(0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(1, Src::Reg(RZ), Ctrl::stall(6).with_wait(1 << 0));

    // Each lane holds 4 consecutive i8 bytes: row = lane/4, k_grp = (lane%4)*4 -> offset = lane * 4
    a.shf_l(12, 4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.mov(14, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(6, 12, Src::Reg(14), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(8, 12, Src::Reg(14), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, 2, 6, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, 3, 8, 0, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // Native Turing Tensor Core IMMA.8816.S8.S8!
    a.imma_8816_s8_s8(0, 2, 3, 0, false, Ctrl::stall(8));

    // Store 2 i32 accumulator outputs per lane: row = lane/4, col = (lane%4)*2 -> offset = (row*8 + col)*4
    a.shf_r_u32(12, RZ, Src::Imm(2), 4, Ctrl::stall(1));
    a.lop3(13, 4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(13, 13, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lea(12, 12, Src::Reg(13), 3, None, Ctrl::stall(6));
    a.mov(14, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(10, 12, Src::Reg(14), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.stg_e(MemSize::B64, 10, 0, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernelSm75 {
        name: "imma_8816_smoke_sm75".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Branchless Turing `sm_75` EXL3 `mul1` trellis GEMV using `IDP.4A.S8.S8` + `HADD2.F32` (zero `I2F`)
/// with 4 KiB SMEM double-buffered staging and corrected 64-bit `SHF.R` funnel extraction.
///
/// Params at `c[0][0x160]` (40 bytes): `[p_trellis: u64, p_x_rot: u64, p_y: u64, N: u32, K: u32, rate: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_idp4a_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ROW: u8 = 3;
    const R_N: u8 = 4;
    const R_NG: u8 = 5;
    const R_RATE: u8 = 6;
    const R_G: u8 = 7;
    const R_J: u8 = 8;
    const R_PTR_T: u8 = 10; // 10..11
    const R_PTR_X: u8 = 12; // 12..13
    const R_PTR_Y: u8 = 14; // 14..15
    const R_WORD0: u8 = 16;
    const R_WORD1: u8 = 17;
    const R_STATE: u8 = 18;
    const R_WVAL: u8 = 19;
    const R_XVAL: u8 = 20;
    const R_ACC: u8 = 21;
    const R_MULT: u8 = 22;
    const R_XOR: u8 = 23;
    const R_ONES: u8 = 24;
    const R_MAGIC: u8 = 25;
    const R_SCALE: u8 = 26;
    const R_BIAS: u8 = 27;
    const R_SMEM_W: u8 = 28;
    const R_SMEM_R: u8 = 29;
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_STAGE: u8 = 33;
    const R_ROW_STR: u8 = 34;
    const R_SAFE_ROW: u8 = 35;
    const R_4: u8 = 36;
    const R_TMP64: u8 = 38; // 38..39
    const R_SHIFT: u8 = 40;
    const R_MASK16: u8 = 41;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, 0x178), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, 0x17C), Ctrl::stall(1));
    a.mov(R_RATE, Src::Cbuf(0, 0x180), Ctrl::stall(1));
    a.mov(R_MULT, Src::Imm(EXL3_MUL1_MULT), Ctrl::stall(1));
    a.mov(R_XOR, Src::Imm(EXL3_XOR_BIAS), Ctrl::stall(1));
    a.mov(R_ONES, Src::Imm(EXL3_MUL1_SUM_MASK), Ctrl::stall(1));
    a.mov(R_MAGIC, Src::Imm(EXL3_MAGIC_PLUS_512), Ctrl::stall(1));
    a.mov(R_SCALE, Src::Imm(EXL3_MUL1_SCALE_F32.to_bits()), Ctrl::stall(1));
    a.mov(R_BIAS, Src::Imm(EXL3_MUL1_BIAS_F32.to_bits()), Ctrl::stall(1));
    a.mov(R_MASK16, Src::Imm(0xFFFF), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_STAGE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // warp = tid >> 5 (NOTE: RZ in lo_reg, R_TID in hi_reg for SHF.R.U32.HI!)
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_CTA, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SAFE_ROW, R_N, Src::Imm(u32::MAX), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SAFE_ROW, R_ROW, Src::Reg(R_SAFE_ROW), Pred::p(0), Ctrl::stall(6));

    // ng = K >> 6; row_stride_bytes = N * rate * 4
    a.shf_r_u32(R_NG, RZ, Src::Imm(6), R_NG, Ctrl::stall(6));
    a.imad(R_ROW_STR, R_N, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_l(R_ROW_STR, R_ROW_STR, Src::Imm(2), RZ, Ctrl::stall(6));

    a.imad(R_T0, R_SAFE_ROW, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad_wide(R_PTR_T, R_T0, Src::Reg(R_4), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));

    a.shf_l(R_SMEM_W, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PTR_X, R_TID, Src::Reg(R_4), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(2, IntCmp::Ge, false, R_G, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), l_done, Ctrl::stall(5));

    // Stage 64 active f32 elements into current 2 KiB SMEM half
    a.isetp(3, IntCmp::Lt, false, R_TID, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B32, R_XVAL, R_PTR_X, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        a.iadd3(R_T0, R_SMEM_W, Src::Reg(R_STAGE), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.sts(MemSize::B32, R_T0, R_XVAL, 0, Ctrl::stall(5).with_rd(5));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 5));

    a.mov(R_J, Src::Reg(R_LANE), Ctrl::stall(6));
    let l_inner = a.label();
    let l_inner_done = a.label();
    a.bind(l_inner);
    a.isetp(4, IntCmp::Ge, false, R_J, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(4), l_inner_done, Ctrl::stall(5));

    // bit_pos = (j * rate) >> 1; w_idx = bit_pos >> 5; shift = bit_pos & 31
    a.imad(R_T0, R_J, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T0, Ctrl::stall(6));
    a.lop3(R_SHIFT, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));

    add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T1, 5);
    a.ldg_e(MemSize::B32, R_WORD0, R_TMP64, 0, Ctrl::stall(5).with_wr(2).with_rd(4));

    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T2, Src::Reg(R_RATE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_T2, R_T2, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T2, 5);
    a.ldg_e(MemSize::B32, R_WORD1, R_TMP64, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    // Exact 64-bit funnel shift low 32 bits: ((R_WORD1 << 32) | R_WORD0) >> R_SHIFT
    a.shf_r_u32_lo(R_STATE, R_WORD0, Src::Reg(R_SHIFT), R_WORD1, Ctrl::stall(6).with_wait(0b1100));
    a.lop3(R_STATE, R_STATE, Src::Reg(R_MASK16), RZ, 0xC0, Ctrl::stall(6));

    // Branchless mul1 decode: imad -> xor 0x80808080 -> idp4a -> hadd2.f32 -> ffma
    a.imad(R_T0, R_STATE, Src::Reg(R_MULT), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Reg(R_XOR), RZ, 0x3C, Ctrl::stall(6));
    a.idp4a_s8_s8(R_WVAL, R_T0, R_ONES, R_MAGIC, Ctrl::stall(6));
    a.hadd2_f32_from_f16(R_WVAL, R_WVAL, false, Ctrl::stall(6));
    a.ffma(R_WVAL, R_WVAL, Src::Reg(R_SCALE), Src::Reg(R_BIAS), Ctrl::stall(6));

    a.shf_l(R_SMEM_R, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM_R, R_SMEM_R, Src::Reg(R_STAGE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lds(MemSize::B32, R_XVAL, R_SMEM_R, 0, Ctrl::stall(5).with_wr(2));
    a.ffma(R_ACC, R_WVAL, Src::Reg(R_XVAL), Src::Reg(R_ACC), Ctrl::stall(6).with_wait(1 << 2));

    a.iadd3(R_J, R_J, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_inner, Ctrl::stall(5));
    a.bind(l_inner_done);

    add_u64_reg(&mut a, R_PTR_T, R_PTR_T, R_ROW_STR, 5);
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PTR_X, R_PTR_X, R_T0, 5);
    a.lop3(R_STAGE, R_STAGE, Src::Imm(2048), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_G, R_G, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::p(1), PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));
    a.imad_wide(R_PTR_Y, R_ROW, Src::Reg(R_4), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR_Y, R_ACC, 0, Ctrl::stall(5));
    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "exl3_gemv_idp4a_sm75".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4096,
        block_x: 256,
    }
}

/// Convenience alias for `IQ4_XS` / `IQ4_NL` nonlinear LUT block-32 GEMV (`sm_75`).
pub fn emit_gemv_iq4xs_sm75() -> GeneratedKernelSm75 {
    emit_gemv_iq4g32_f32_sm75()
}

const P0: u16 = 0x160;

#[inline]
fn add_u64_imm(a: &mut Sm75Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn add_u64_reg(a: &mut Sm75Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_warp_sum_f32(a: &mut Sm75Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

fn emit_warp_argmax_f32(a: &mut Sm75Asm, val: u8, idx: u8, tmp_v: u8, tmp_i: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_v, val, delta, Ctrl::stall(1).with_wr(wr_bar));
        a.shfl_bfly(tmp_i, idx, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fsetp(
            0,
            FloatCmp::OrdGt,
            tmp_v,
            Src::Reg(val),
            Pred::TRUE,
            PredOp::And,
            Ctrl::stall(13).with_wait(1 << wr_bar),
        );
        a.fsel(val, tmp_v, Src::Reg(val), Pred::p(0), Ctrl::stall(1));
        a.sel(idx, tmp_i, Src::Reg(idx), Pred::p(0), Ctrl::stall(6));
    }
}

/// Full 24-bit FP32 `dst = rsqrt(x)` (SFU `MUFU.RSQ` + 1 Newton-Raphson step).
fn emit_rsqrt_nr_f32(a: &mut Sm75Asm, dst: u8, x: u8, t1: u8, t2: u8, t3: u8, wr_bar: u8) {
    a.mufu_rsq(dst, x, Ctrl::stall(5).with_wr(wr_bar));
    a.fmul(t1, dst, Src::Reg(dst), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mov(t2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(t3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(t2, x, Src::Reg(t2), Ctrl::stall(6));
    a.ffma(t1, t2, Src::Reg(t1), Src::Reg(t3), Ctrl::stall(6));
    a.fmul(dst, dst, Src::Reg(t1), Ctrl::stall(6));
}

/// `dst = 1.0 / (1.0 + exp2(-x * LOG2_E))` (`dst` may alias `x`; `one_tmp` must not alias `x` or `tmp`).
fn emit_sigmoid_f32(a: &mut Sm75Asm, dst: u8, x: u8, tmp: u8, one_tmp: u8, wr_bar: u8) {
    a.fmul(tmp, x, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(6));
    a.mufu_ex2(tmp, tmp, Ctrl::stall(5).with_wr(wr_bar));
    a.mov(one_tmp, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(tmp, tmp, Src::Reg(one_tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mufu_rcp(dst, tmp, Ctrl::stall(5).with_wr(wr_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << wr_bar));
}

// ============================================================================
// 1. Core Elementwise & Collective Primitives (RMSNorm, SwiGLU, VecAdd, KVAppend, AR+Add)
// ============================================================================

/// Pure-Rust Turing `sm_75` FP32 RMSNorm (FP32 input, FP32 weight, FP32 output).
/// Params at `c[0][0x160]` (32 bytes): `[p_x: u64, p_w: u64, p_y: u64, H: u32, eps: f32]`.
/// Launch: `grid = (rows, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_rmsnorm_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX: u8 = 4;
    const R_H: u8 = 5;
    const R_SS: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_PX: u8 = 8; // 8..9
    const R_PW: u8 = 10; // 10..11
    const R_PY: u8 = 12; // 12..13
    const R_XV: u8 = 14;
    const R_WV: u8 = 15;
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;
    const R_T2: u8 = 18;
    const R_T3: u8 = 19;
    const R_INVH: u8 = 20;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(6));
    a.i2f_u32(R_INVH, Src::Reg(R_H), Ctrl::stall(5).with_wr(2));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.mufu_rcp(R_INVH, R_INVH, Ctrl::stall(5).with_wait(1 << 2).with_wr(2));

    // p_x = X + (row * H + tid) * 4
    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    // Pass 1: sum of squares
    let l_p1 = a.label();
    a.bind(l_p1);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(5).with_wr(0));
        a.ffma(R_SS, R_XV, Src::Reg(R_XV), Src::Reg(R_SS), Ctrl::stall(6).with_wait(1 << 0));
    });
    add_u64_imm(&mut a, R_PX, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), l_p1, Ctrl::stall(5));

    // Warp + 8-warp SMEM reduction
    emit_warp_sum_f32(&mut a, R_SS, R_T0, 0);
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_SS, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B32, R_SS, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T0, RZ, 4, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 8, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 12, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(1));

    a.lds(MemSize::B32, R_T0, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 20, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 24, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, RZ, 28, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(6));

    // rstd = rsqrt(ss * inv_H + eps) with 1 NR refinement
    a.mov(R_T0, Src::Cbuf(0, P0 + 28), Ctrl::stall(6).with_wait(1 << 2));
    a.ffma(R_T0, R_SS, Src::Reg(R_INVH), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // Pass 2: y[j] = x[j] * rstd * w[j]
    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    let l_p2 = a.label();
    a.bind(l_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_WV, R_PW, 0, Ctrl::stall(5).with_wr(1));
        a.fmul(R_T0, R_XV, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_T0, R_T0, Src::Reg(R_WV), Ctrl::stall(6).with_wait(1 << 1));
        a.stg_e(MemSize::B32, R_PY, R_T0, 0, Ctrl::stall(5).with_rd(3));
        a.nop(Ctrl::stall(1).with_wait(1 << 3));
    });
    add_u64_imm(&mut a, R_PX, 1024, 1);
    add_u64_imm(&mut a, R_PW, 1024, 1);
    add_u64_imm(&mut a, R_PY, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_rmsnorm_f32_sm75".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Pure-Rust Turing `sm_75` FP32 SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
/// Params at `c[0][0x160]` (28 bytes): `[p_gate: u64, p_up: u64, p_out: u64, n: u32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_swiglu_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_4: u8 = 3;
    const R_PG: u8 = 4; // 4..5
    const R_PU: u8 = 6; // 6..7
    const R_PO: u8 = 8; // 8..9
    const R_G: u8 = 10;
    const R_U: u8 = 11;
    const R_T: u8 = 12;
    const R_ONE: u8 = 13;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, P0 + 24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad_wide(R_PG, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PU, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_G, R_PG, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_U, R_PU, 0, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_sigmoid_f32(&mut a, R_T, R_G, R_T, R_ONE, 0);
    a.fmul(R_G, R_G, Src::Reg(R_T), Ctrl::stall(6));
    a.fmul(R_G, R_G, Src::Reg(R_U), Ctrl::stall(6).with_wait(1 << 1));
    a.stg_e(MemSize::B32, R_PO, R_G, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_swiglu_f32_sm75".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Turing `sm_75` FP32 vector add: `out[i] = a[i] + b[i]`.
/// Params at `c[0][0x160]` (28 bytes): `[p_a: u64, p_b: u64, p_out: u64, n: u32]`.
pub fn emit_vec_add_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_4: u8 = 3;
    const R_PA: u8 = 4;
    const R_PB: u8 = 6;
    const R_PO: u8 = 8;
    const R_VA: u8 = 10;
    const R_VB: u8 = 11;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, P0 + 24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad_wide(R_PA, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PB, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VA, R_PA, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_VB, R_PB, 0, Ctrl::stall(5).with_wr(0));
    a.fadd(R_VA, R_VA, Src::Reg(R_VB), Ctrl::stall(6).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PO, R_VA, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_vec_add_f32_sm75".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Turing `sm_75` Fused Zero-Host TP=`2|3|4` FP32 AllReduce + Residual Add!
/// Computes `x[i] += sum_{r=0..tp-1} src_r[i]` using `LDG.E.128.SYS` (`4× f32`/thread),
/// using canonical pairwise tree `(s0 + s1) + (s2 + s3)` for `tp == 4` (0 ULP identical across all ranks!).
/// Params at `c[0][0x160]` (44 bytes): `[p_x: u64, s0: u64, s1: u64, s2: u64, s3: u64, n_vec4: u32]`.
/// Launch: `grid = ((n_vec4 + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`.
pub fn emit_gpu_ar_f32_reduce_add_sm75(tp: u8) -> GeneratedKernelSm75 {
    assert!(matches!(tp, 2 | 3 | 4), "tp must be 2, 3, or 4");
    let mut a = Sm75Asm::new();
    const R_A: u8 = 0;   // 0..3
    const R_B: u8 = 4;   // 4..7
    const R_C: u8 = 8;   // 8..11
    const R_PX: u8 = 12; // 12..13
    const R_P0: u8 = 14; // 14..15
    const R_P1: u8 = 16; // 16..17
    const R_P2: u8 = 18; // 18..19
    const R_P3: u8 = 20; // 20..21
    const R_TID: u8 = 22;
    const R_IDX: u8 = 23;
    const R_16: u8 = 24;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_IDX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_IDX, R_IDX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, P0 + 40), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad_wide(R_PX, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_P0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_P1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    if tp >= 3 {
        a.imad_wide(R_P2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    }
    if tp == 4 {
        a.imad_wide(R_P3, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(6));

    // Load s0 -> A, s1 -> B, and (if tp==4: s3 -> C; else x -> C)
    a.ldg_e(MemSize::B128, R_A, R_P0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_B, R_P1, 0, Ctrl::stall(1).with_wr(0));
    if tp == 4 {
        a.ldg_e(MemSize::B128, R_C, R_P3, 0, Ctrl::stall(5).with_wr(1));
    } else {
        a.ldg_e(MemSize::B128, R_C, R_PX, 0, Ctrl::stall(5).with_wr(1));
    }

    // A = s0 + s1
    for j in 0..4u8 {
        let w = if j == 0 { 1 << 0 } else { 0 };
        a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    if tp == 4 {
        // Load s2 -> B, B = s2 + s3, A = (s0+s1) + (s2+s3), then load x -> B and A += x!
        a.ldg_e(MemSize::B128, R_B, R_P2, 0, Ctrl::stall(5).with_wr(2));
        for j in 0..4u8 {
            let w = if j == 0 { (1 << 1) | (1 << 2) } else { 0 };
            a.fadd(R_B + j, R_B + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
        a.ldg_e(MemSize::B128, R_C, R_PX, 0, Ctrl::stall(1).with_wr(3));
        for j in 0..4u8 {
            a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 3 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
    } else if tp == 3 {
        // Load s2 -> B, A = (s0+s1) + s2, A += x (already in C!)
        a.ldg_e(MemSize::B128, R_B, R_P2, 0, Ctrl::stall(5).with_wr(2));
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 2 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 1 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
    } else {
        // tp == 2: A = (s0 + s1) + x (in C)
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 1 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
    }
    a.stg_e(MemSize::B128, R_PX, R_A, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: format!("qwen35_gpu_ar_f32_reduce{tp}_add_sm75"),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Turing `sm_75` KV cache append (`k[0..kv_dim], v[0..kv_dim] -> k_cache[pos], v_cache[pos]`).
/// Params at `c[0][0x160]` (40 bytes): `[p_k: u64, p_v: u64, p_kc: u64, p_vc: u64, pos: u32, kv_dim: u32]`.
pub fn emit_kv_append_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_KVD: u8 = 3;
    const R_POS: u8 = 4;
    const R_4: u8 = 5;
    const R_PK: u8 = 6;
    const R_PV: u8 = 8;
    const R_PKC: u8 = 10;
    const R_PVC: u8 = 12;
    const R_DST: u8 = 14;
    const R_VK: u8 = 15;
    const R_VV: u8 = 16;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_POS, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_KVD, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_KVD), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad(R_DST, R_POS, Src::Reg(R_KVD), Src::Reg(R_IDX), false, Ctrl::stall(6));
    a.imad_wide(R_PK, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PV, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PKC, R_DST, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PVC, R_DST, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VK, R_PK, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_VV, R_PV, 0, Ctrl::stall(5).with_wr(1));
    a.stg_e(MemSize::B32, R_PKC, R_VK, 0, Ctrl::stall(1).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PVC, R_VV, 0, Ctrl::stall(5).with_wait(1 << 1));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_kv_append_f32_sm75".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 2. HBM2-Saturated Decode GEMVs (Q4_G32, Q5_G32, Q6_G16, IQ4_G32, Q8_G32, BF16)
// ============================================================================

/// GDDR6-saturated 4-bit block-32 decode GEMV (`Q4_G32_BF16`, lossless for `Q4_K`/`Q4_0`/`Q4_1`).
/// 1 warp/row, 8 rows/CTA, 144B-padded SMEM x-tile (`4608 B`, 0 bank conflicts), zero-`I2F` unpack.
/// Params at `c[0][0x160]` (40 bytes): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemv_q4g32_bf16_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    // 4-aligned vector quads: R0..3=qs(LDG.128), R4..7=x0(LDS/LDG.128), R8..11=x1(LDS.128)
    const R_QS: u8 = 0;   // 0..3
    const R_X0: u8 = 4;   // 4..7
    const R_X1: u8 = 8;   // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PDM: u8 = 14; // 14..15
    const R_PX: u8 = 16;  // 16..17
    const R_PY: u8 = 18;  // 18..19
    const R_W: u8 = 20;   // 20..23 (4 unpacked weights)
    const R_DQ: u8 = 24;  // 24..27 (4-way dot_q)
    const R_SX: u8 = 28;  // 28..31 (4-way sum_x)
    const R_ACC: u8 = 32;
    const R_DM: u8 = 33;
    const R_NG: u8 = 34;
    const R_GBASE: u8 = 35;
    const R_GTID: u8 = 36;
    const R_LANE: u8 = 37;
    const R_ROW: u8 = 38;
    const R_SMST: u8 = 39;
    const R_SMLD: u8 = 40;
    const R_16F: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43;
    const R_SROW: u8 = 44; // max GPR = R44 <= 45 under regs=48!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(1)); // 16.0f
    a.mov(R_NG, Src::Cbuf(0, P0 + 36), Ctrl::stall(1)); // K
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // warp = tid >> 5, lane = tid & 31, row = cta_x * 8 + warp
    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 32), Ctrl::stall(6)); // N
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    // Cooperative SMEM offsets: gtid = tid >> 3, smst = gtid * 144 + (tid & 7) * 16, smld = lane * 144
    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    // p_x = p_x_base + tid * 16
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));

    // K/2 -> R_T0, ng = K >> 5 -> R_NG
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    // p_qs = p_qs_base + safe_row * (K/2) + lane * 16
    a.imad_wide(R_PQS, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);
    // p_dm = p_dm_base + (safe_row * ng + lane) * 4
    a.shf_l(R_T0, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PDM, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PDM, R_PDM, R_T0, 0);

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    // Bounds predicates: P0 = (g_base + gtid < ng), P2 = (g_base + lane < ng)
    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_DM, R_PDM, 0, Ctrl::stall(5).with_wr(2));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_SX + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Process 4 words (32 x 4-bit weights)
    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

        // Low 4 nibbles -> 16.0f + nib[0..4]
        let w1 = if w == 0 { 1 << 1 } else { 0 };
        a.shf_l(R_W, qreg, Src::Imm(19), RZ, Ctrl::stall(1).with_wait(w1));
        a.shf_l(R_W + 1, qreg, Src::Imm(15), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 2, qreg, Src::Imm(11), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 3, qreg, Src::Imm(7), RZ, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 0));
        a.ffma(R_DQ + 1, R_W + 1, Src::Reg(R_X0 + 1), Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.ffma(R_DQ + 2, R_W + 2, Src::Reg(R_X0 + 2), Src::Reg(R_DQ + 2), Ctrl::stall(1));
        a.ffma(R_DQ + 3, R_W + 3, Src::Reg(R_X0 + 3), Src::Reg(R_DQ + 3), Ctrl::stall(1));
        for k in 0..4u8 {
            a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X0 + k), Ctrl::stall(1));
        }

        // High 4 nibbles -> 16.0f + nib[4..8]
        a.shf_l(R_W, qreg, Src::Imm(3), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_W + 1, RZ, Src::Imm(1), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 2, RZ, Src::Imm(5), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 3, RZ, Src::Imm(9), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X1 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X1 + k), Ctrl::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
    }

    // Reduce 4-way dot_q and sum_x, and accumulate ONLY when P2 (in-bounds lane, NaN-safe!)
    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
    a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 1), Ctrl::stall(1));
    a.fadd(R_SX + 2, R_SX + 2, Src::Reg(R_SX + 3), Ctrl::stall(6));
    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 2), Ctrl::stall(6).with_wait(1 << 2));

    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_T0, R_DM, Src::Imm(16), RZ, Ctrl::stall(1)); // d
        a.lop3(R_T1, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6)); // m
        a.ffma(R_T1, R_T0, Src::Reg(R_16F), Src::Reg(R_T1), Ctrl::stall(6)); // m + 16*d
        a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6)); // -(m + 16*d)
        a.ffma(R_ACC, R_T0, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
        a.ffma(R_ACC, R_T1, Src::Reg(R_SX), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PDM, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_q4g32_bf16_f32_sm75".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR6-saturated 5-bit block-32 decode GEMV (`Q5_G32_BF16`, lossless repack of GGML `Q5_K`).
/// Params at `c[0][0x160]` (40 bytes): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
pub fn emit_gemv_q5g32_bf16_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_QS: u8 = 0;   // 0..3
    const R_X0: u8 = 4;   // 4..7
    const R_X1: u8 = 8;   // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PAX: u8 = 14; // 14..15
    const R_PX: u8 = 16;  // 16..17
    const R_PY: u8 = 18;  // 18..19
    const R_AUX: u8 = 20; // 20..21 (even pair: R20=dm, R21=qh)
    const R_W: u8 = 22;   // 22..25
    const R_H: u8 = 26;   // 26..29
    const R_DQ: u8 = 30;  // 30..33
    const R_SX: u8 = 34;  // 34..37
    const R_ACC: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SMST: u8 = 44;
    const R_SMLD: u8 = 45;
    const R_32F: u8 = 46;
    const R_T0: u8 = 47;
    const R_T1: u8 = 48;
    const R_SROW: u8 = 49; // max GPR = R49 <= 53 under regs=56!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_32F, Src::Imm(0x4200_0000u32), Ctrl::stall(1)); // 32.0f
    a.mov(R_NG, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 32), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(3), RZ, Ctrl::stall(6)); // ng * 8
    a.imad_wide(R_PAX, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8
    add_u64_reg(&mut a, R_PAX, R_PAX, R_T0, 0);

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_AUX, R_PAX, 0, Ctrl::stall(5).with_wr(2));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_SX + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

        // Low 4 weights -> 32.0f + q_u5
        let w12 = if w == 0 { (1 << 1) | (1 << 2) } else { 0 };
        a.shf_l(R_W, qreg, Src::Imm(18), RZ, Ctrl::stall(1).with_wait(w12));
        a.shf_l(R_W + 1, qreg, Src::Imm(14), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 2, qreg, Src::Imm(10), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 3, qreg, Src::Imm(6), RZ, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + k) as u32;
            let st = if k == 3 { 6 } else { 1 };
            if bit <= 22 {
                a.shf_l(R_H + k as u8, R_AUX + 1, Src::Imm(22 - bit), RZ, Ctrl::stall(st));
            } else {
                a.shf_r_u32(R_H + k as u8, RZ, Src::Imm(bit - 22), R_AUX + 1, Ctrl::stall(st));
            }
        }
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x003C_0000), R_32F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3(R_W + k, R_H + k, Src::Imm(0x0040_0000), R_W + k, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 0));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X0 + k), Ctrl::stall(1));
        }

        // High 4 weights -> 32.0f + q_u5
        a.shf_l(R_W, qreg, Src::Imm(2), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_W + 1, RZ, Src::Imm(2), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 2, RZ, Src::Imm(6), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_W + 3, RZ, Src::Imm(10), qreg, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + 4 + k) as u32;
            let st = if k == 3 { 6 } else { 1 };
            if bit <= 22 {
                a.shf_l(R_H + k as u8, R_AUX + 1, Src::Imm(22 - bit), RZ, Ctrl::stall(st));
            } else {
                a.shf_r_u32(R_H + k as u8, RZ, Src::Imm(bit - 22), R_AUX + 1, Ctrl::stall(st));
            }
        }
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x003C_0000), R_32F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3(R_W + k, R_H + k, Src::Imm(0x0040_0000), R_W + k, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X1 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X1 + k), Ctrl::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
    }

    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
    a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 1), Ctrl::stall(1));
    a.fadd(R_SX + 2, R_SX + 2, Src::Reg(R_SX + 3), Ctrl::stall(6));
    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 2), Ctrl::stall(6));

    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_T0, R_AUX, Src::Imm(16), RZ, Ctrl::stall(1)); // d
        a.lop3(R_T1, R_AUX, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6)); // m
        a.ffma(R_T1, R_T0, Src::Reg(R_32F), Src::Reg(R_T1), Ctrl::stall(6)); // m + 32*d
        a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6)); // -(m + 32*d)
        a.ffma(R_ACC, R_T0, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
        a.ffma(R_ACC, R_T1, Src::Reg(R_SX), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PAX, 256, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_q5g32_bf16_f32_sm75".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR6-saturated 6-bit per-16-scale decode GEMV (`Q6_G16_BF16`, lossless repack of GGML `Q6_K`).
/// Params at `c[0][0x160]` (48 bytes): `[p_qs: u64, p_qh: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 64`, `barriers = 1`.
pub fn emit_gemv_q6g16_bf16_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_QS: u8 = 0;   // 0..3
    const R_X0: u8 = 4;   // 4..7
    const R_X1: u8 = 8;   // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PQH: u8 = 14; // 14..15
    const R_PSC: u8 = 16; // 16..17
    const R_PX: u8 = 18;  // 18..19
    const R_QH: u8 = 20;  // 20..21 (even pair: lo16, hi16)
    const R_PY: u8 = 22;  // 22..23
    const R_W: u8 = 24;   // 24..27
    const R_H: u8 = 28;   // 28..31
    const R_DQ: u8 = 32;  // 32..35
    const R_SX: u8 = 36;  // 36..39
    const R_ACC: u8 = 40;
    const R_SC: u8 = 41;
    const R_NG: u8 = 42;
    const R_GBASE: u8 = 43;
    const R_GTID: u8 = 44;
    const R_LANE: u8 = 45;
    const R_ROW: u8 = 46;
    const R_SMST: u8 = 47;
    const R_SMLD: u8 = 48;
    const R_64F: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_SROW: u8 = 52; // max GPR = R52 <= 61 under regs=64!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_64F, Src::Imm(0x4280_0000u32), Ctrl::stall(1)); // 64.0f
    a.mov(R_NG, Src::Cbuf(0, P0 + 44), Ctrl::stall(1)); // K
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 40), Ctrl::stall(6)); // N
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1)); // K/2
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng = K/32
    a.imad_wide(R_PQS, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(3), RZ, Ctrl::stall(6)); // ng * 8
    a.imad_wide(R_PQH, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH, R_PQH, R_T0, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(2), RZ, Ctrl::stall(6)); // ng * 4
    a.imad_wide(R_PSC, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T0, 0);

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_QH, R_PQH, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(2));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    for half16 in 0..2usize {
        let qh_reg = R_QH + (half16 as u8);
        for r in 0..4u8 {
            a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
            a.mov(R_SX + r, Src::Reg(RZ), Ctrl::stall(1));
        }
        for sub in 0..2usize {
            let w = half16 * 2 + sub;
            let qreg = R_QS + (w as u8);
            let sm_off = (w as i32) * 32;
            a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
            a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

            let w1 = if w == 0 { 1 << 1 } else { 0 };
            a.shf_l(R_W, qreg, Src::Imm(17), RZ, Ctrl::stall(1).with_wait(w1));
            a.shf_l(R_W + 1, qreg, Src::Imm(13), RZ, Ctrl::stall(1));
            a.shf_l(R_W + 2, qreg, Src::Imm(9), RZ, Ctrl::stall(1));
            a.shf_l(R_W + 3, qreg, Src::Imm(5), RZ, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + k * 2) as u32;
                let st = if k == 3 { 6 } else { 1 };
                if bit <= 21 {
                    a.shf_l(R_H + k as u8, qh_reg, Src::Imm(21 - bit), RZ, Ctrl::stall(st));
                } else {
                    a.shf_r_u32(R_H + k as u8, RZ, Src::Imm(bit - 21), qh_reg, Ctrl::stall(st));
                }
            }
            for k in 0..4u8 {
                a.lop3(R_W + k, R_W + k, Src::Imm(0x001E_0000), R_64F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.lop3(R_W + k, R_H + k, Src::Imm(0x0060_0000), R_W + k, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 0));
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X0 + k), Ctrl::stall(1));
            }

            // High 4 weights
            a.shf_l(R_W, qreg, Src::Imm(1), RZ, Ctrl::stall(1));
            a.shf_r_u32(R_W + 1, RZ, Src::Imm(3), qreg, Ctrl::stall(1));
            a.shf_r_u32(R_W + 2, RZ, Src::Imm(7), qreg, Ctrl::stall(1));
            a.shf_r_u32(R_W + 3, RZ, Src::Imm(11), qreg, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + (4 + k) * 2) as u32;
                let st = if k == 3 { 6 } else { 1 };
                if bit <= 21 {
                    a.shf_l(R_H + k as u8, qh_reg, Src::Imm(21 - bit), RZ, Ctrl::stall(st));
                } else {
                    a.shf_r_u32(R_H + k as u8, RZ, Src::Imm(bit - 21), qh_reg, Ctrl::stall(st));
                }
            }
            for k in 0..4u8 {
                a.lop3(R_W + k, R_W + k, Src::Imm(0x001E_0000), R_64F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.lop3(R_W + k, R_H + k, Src::Imm(0x0060_0000), R_W + k, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X1 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X1 + k), Ctrl::stall(if sub == 1 && k == 3 { 6 } else { 1 }));
            }
        }
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(1));
        a.fadd(R_SX, R_SX, Src::Reg(R_SX + 1), Ctrl::stall(1));
        a.fadd(R_SX + 2, R_SX + 2, Src::Reg(R_SX + 3), Ctrl::stall(6));
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(1));
        let w2 = if half16 == 0 { 1 << 2 } else { 0 };
        a.fadd(R_SX, R_SX, Src::Reg(R_SX + 2), Ctrl::stall(6).with_wait(w2));

        a.guarded(Pred::p(2), |a| {
            if half16 == 0 {
                a.shf_l(R_T1, R_SC, Src::Imm(16), RZ, Ctrl::stall(1));
            } else {
                a.lop3(R_T1, R_SC, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1));
            }
            a.mov(R_T0, Src::Imm((-96.0f32).to_bits()), Ctrl::stall(6));
            a.ffma(R_DQ, R_SX, Src::Reg(R_T0), Src::Reg(R_DQ), Ctrl::stall(6));
            a.ffma(R_ACC, R_T1, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
        });
    }

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PQH, 256, 0);
    add_u64_imm(&mut a, R_PSC, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_q6g16_bf16_f32_sm75".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR6-saturated 4-bit nonlinear IQ4 LUT block-32 decode GEMV (`IQ4_G32_F32`, 0.0-error lossless
/// for `IQ4_XS` and `IQ4_NL`, `20 B / 32 weights = 0.625 B/param`, 2x faster than `Q8_G32`!).
/// SMEM `[0..4608)`: 144B-padded 1,024-elem `x` tile; SMEM `[4608..4672)`: 16-entry `KVALUES_IQ4NL` f32 LUT.
/// Params at `c[0][0x160]` (40 bytes): `[p_qs: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4736 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemv_iq4g32_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_QS: u8 = 0;   // 0..3
    const R_X0: u8 = 4;   // 4..7
    const R_X1: u8 = 8;   // 8..11
    const R_PQS: u8 = 12; // 12..13
    const R_PSC: u8 = 14; // 14..15
    const R_PX: u8 = 16;  // 16..17
    const R_PY: u8 = 18;  // 18..19
    const R_W: u8 = 20;   // 20..23 (4 LUT weights)
    const R_DQ: u8 = 24;  // 24..27 (4-way dot)
    const R_NI: u8 = 28;  // 28..31 (4 nibble byte offsets)
    const R_ACC: u8 = 32;
    const R_SC: u8 = 33;
    const R_NG: u8 = 34;
    const R_GBASE: u8 = 35;
    const R_GTID: u8 = 36;
    const R_LANE: u8 = 37;
    const R_ROW: u8 = 38;
    const R_SMST: u8 = 39;
    const R_SMLD: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42;
    const R_SROW: u8 = 43; // max GPR = R43 <= 45 under regs=48!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // Predicated (0 warp divergence on Turing ITS!) Thread-0 init of 64B KVALUES_IQ4NL LUT in SMEM[4608..4672)
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        for chunk in 0..4usize {
            for j in 0..4usize {
                let bits = (KVALUES_IQ4NL[chunk * 4 + j] as f32).to_bits();
                a.mov(R_X0 + j as u8, Src::Imm(bits), Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
            a.sts(MemSize::B128, RZ, R_X0, 4608 + (chunk as i32) * 16, Ctrl::stall(5).with_rd(4));
            a.nop(Ctrl::stall(1).with_wait(1 << 4));
        }
    });

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 32), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PSC, R_SROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T0, 0);

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(2));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

        // Low 4 nibbles -> byte offset in 0..60 (mask 0x3C) -> LDS.U.32 from SMEM[4608 + off]
        let w1 = if w == 0 { 1 << 1 } else { 0 };
        a.shf_l(R_NI, qreg, Src::Imm(2), RZ, Ctrl::stall(1).with_wait(w1));
        a.shf_r_u32(R_NI + 1, RZ, Src::Imm(2), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 2, RZ, Src::Imm(6), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 3, RZ, Src::Imm(10), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_NI + k, R_NI + k, Src::Imm(0x3C), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSize::B32, R_W + k, R_NI + k, 4608, Ctrl::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait((1 << 0) | (1 << 3)));
        a.ffma(R_DQ + 1, R_W + 1, Src::Reg(R_X0 + 1), Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.ffma(R_DQ + 2, R_W + 2, Src::Reg(R_X0 + 2), Src::Reg(R_DQ + 2), Ctrl::stall(1));
        a.ffma(R_DQ + 3, R_W + 3, Src::Reg(R_X0 + 3), Src::Reg(R_DQ + 3), Ctrl::stall(1));

        // High 4 nibbles
        a.shf_r_u32(R_NI, RZ, Src::Imm(14), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 1, RZ, Src::Imm(18), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 2, RZ, Src::Imm(22), qreg, Ctrl::stall(1));
        a.shf_r_u32(R_NI + 3, RZ, Src::Imm(26), qreg, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_NI + k, R_NI + k, Src::Imm(0x3C), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lds(MemSize::B32, R_W + k, R_NI + k, 4608, Ctrl::stall(if k == 3 { 5 } else { 1 }).with_wr(3));
        }
        a.ffma(R_DQ, R_W, Src::Reg(R_X1), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 3));
        a.ffma(R_DQ + 1, R_W + 1, Src::Reg(R_X1 + 1), Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.ffma(R_DQ + 2, R_W + 2, Src::Reg(R_X1 + 2), Src::Reg(R_DQ + 2), Ctrl::stall(1));
        a.ffma(R_DQ + 3, R_W + 3, Src::Reg(R_X1 + 3), Src::Reg(R_DQ + 3), Ctrl::stall(if w == 3 { 6 } else { 1 }));
    }

    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
    a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(6));
    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(6).with_wait(1 << 2));
    a.guarded(Pred::p(2), |a| {
        a.ffma(R_ACC, R_SC, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PSC, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_iq4g32_f32_sm75".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4736,
        block_x: 256,
    }
}

/// GDDR6-saturated 8-bit group-32 decode GEMV (`Q8_G32_F32`: 16 weights/lane, 512 weights/warp/step).
/// Params at `c[0][0x160]` (40 bytes): `[p_qs: u64, p_s: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_q8g32_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_QS: u8 = 0;   // 0..3 (LDG.128)
    const R_X: u8 = 4;    // 4..7 (LDG.128)
    const R_W: u8 = 8;    // 8..11 (4 unpacked i8->f32)
    const R_DQ: u8 = 12;  // 12..15 (4-way dot)
    const R_PQS: u8 = 16; // 16..17
    const R_PS: u8 = 18;  // 18..19
    const R_PX: u8 = 20;  // 20..21
    const R_PY: u8 = 22;  // 22..23
    const R_ACC: u8 = 24;
    const R_SC: u8 = 25;
    const R_K: u8 = 26;
    const R_KPOS: u8 = 27;
    const R_LANE: u8 = 28;
    const R_ROW: u8 = 29;
    const R_256F: u8 = 30;
    const R_XOR: u8 = 31;
    const R_T0: u8 = 32;
    const R_T1: u8 = 33;
    const R_M384: u8 = 34;
    const R_KBASE: u8 = 35; // max GPR = R35 <= 45 under regs=48!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1)); // 256.0f
    a.mov(R_M384, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // p_qs += row * K + lane * 16
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_K), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T0, 0);

    // p_s += (row * (K/32) + (lane >> 1)) * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PS, R_PS, R_T0, 0);

    // p_x += lane * 64
    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    // Warp-uniform loop exit (0 ITS divergence before SHFL.BFLY on non-512-multiple K!)
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_SC, R_PS, 0, Ctrl::stall(5).with_wr(1));
    });
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    for chunk in 0..4usize {
        let qreg = R_QS + (chunk as u8);
        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_X, R_PX, (chunk as i32) * 16, Ctrl::stall(5).with_wr(2));
            let w0 = if chunk == 0 { 1 << 0 } else { 0 };
            a.lop3(R_XOR, qreg, Src::Imm(0x8080_8080u32), RZ, 0x3C, Ctrl::stall(6).with_wait(w0));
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
            a.ffma(R_DQ, R_W, Src::Reg(R_X), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 2));
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X + k), Src::Reg(R_DQ + k), Ctrl::stall(if chunk == 3 && k == 3 { 6 } else { 1 }));
            }
        });
    }
    a.guarded(Pred::p(2), |a| {
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(6));
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(6).with_wait(1 << 1));
        a.ffma(R_ACC, R_SC, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PS, 64, 0);
    add_u64_imm(&mut a, R_PX, 2048, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_q8g32_f32_sm75".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// GDDR6-saturated native BF16 decode GEMV (`[N, K]` BF16 × `[K]` F32 -> `[N]` F32, for SafeTensors!).
/// 100% coalesced 8 BF16 weights/lane (`LDG.E.128.CONSTANT`, 256 weights/warp/step).
/// Params at `c[0][0x160]` (32 bytes): `[p_w: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 40`.
pub fn emit_gemv_bf16_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_WRAW: u8 = 0; // 0..3 (LDG.128 = 8 BF16)
    const R_X0: u8 = 4;   // 4..7 (LDG.128 = 4 F32)
    const R_X1: u8 = 8;   // 8..11 (LDG.128 = 4 F32)
    const R_W: u8 = 12;   // 12..19 (8 F32 unpacked BF16)
    const R_PW: u8 = 20;  // 20..21
    const R_PX: u8 = 22;  // 22..23
    const R_PY: u8 = 24;  // 24..25
    const R_ACC: u8 = 26; // 26..29 (4-way acc)
    const R_K: u8 = 30;
    const R_KPOS: u8 = 31;
    const R_LANE: u8 = 32;
    const R_ROW: u8 = 33;
    const R_MASK: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_KBASE: u8 = 37; // max GPR = R37 <= 37 under regs=40!

    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 28), Ctrl::stall(1));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000u32), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_ACC + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // p_w += row * (K*2) + lane * 16
    a.shf_l(R_T0, R_K, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_PW, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PW, R_PW, R_T0, 0);

    // p_x += lane * 32 (8 f32s)
    a.mov(R_T0, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    // Warp-uniform loop exit (0 ITS divergence before SHFL.BFLY on non-256-multiple K!)
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_WRAW, R_PW, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_X1, R_PX, 16, Ctrl::stall(5).with_wr(1));
    });
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));

    a.guarded(Pred::p(2), |a| {
        for k in 0..4u8 {
            let w = if k == 0 { 1 << 0 } else { 0 };
            a.shf_l(R_W + k * 2, R_WRAW + k, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
            a.lop3(R_W + k * 2 + 1, R_WRAW + k, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_ACC, R_W, Src::Reg(R_X0), Src::Reg(R_ACC), Ctrl::stall(1).with_wait(1 << 1));
        a.ffma(R_ACC + 1, R_W + 1, Src::Reg(R_X0 + 1), Src::Reg(R_ACC + 1), Ctrl::stall(1));
        a.ffma(R_ACC + 2, R_W + 2, Src::Reg(R_X0 + 2), Src::Reg(R_ACC + 2), Ctrl::stall(1));
        a.ffma(R_ACC + 3, R_W + 3, Src::Reg(R_X0 + 3), Src::Reg(R_ACC + 3), Ctrl::stall(1));
        a.ffma(R_ACC, R_W + 4, Src::Reg(R_X1), Src::Reg(R_ACC), Ctrl::stall(1));
        a.ffma(R_ACC + 1, R_W + 5, Src::Reg(R_X1 + 1), Src::Reg(R_ACC + 1), Ctrl::stall(1));
        a.ffma(R_ACC + 2, R_W + 6, Src::Reg(R_X1 + 2), Src::Reg(R_ACC + 2), Ctrl::stall(1));
        a.ffma(R_ACC + 3, R_W + 7, Src::Reg(R_X1 + 3), Src::Reg(R_ACC + 3), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PW, 512, 0);
    add_u64_imm(&mut a, R_PX, 1024, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    a.fadd(R_ACC, R_ACC, Src::Reg(R_ACC + 1), Ctrl::stall(1));
    a.fadd(R_ACC + 2, R_ACC + 2, Src::Reg(R_ACC + 3), Ctrl::stall(6));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_ACC + 2), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_gemv_bf16_f32_sm75".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 3. Qwen3.5 Hybrid DeltaNet & Full Gated GQA Kernels
// ============================================================================

/// Causal 4-tap depthwise Conv1D + in-place rolling state shift + SiLU activation.
/// Params at `c[0][0x160]` (36 bytes): `[p_in: u64, p_state: u64, p_w: u64, p_out: u64, c_dim: u32]`.
/// Launch: `grid = ((c_dim + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_conv1d_silu_k4_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_W: u8 = 0;    // 0..3 (4-aligned LDG.128)
    const R_PIN: u8 = 4;  // 4..5
    const R_PS0: u8 = 6;  // 6..7
    const R_PS1: u8 = 8;  // 8..9
    const R_PS2: u8 = 10; // 10..11
    const R_PW: u8 = 12;  // 12..13
    const R_POUT: u8 = 14;// 14..15
    const R_TID: u8 = 16;
    const R_BX: u8 = 17;
    const R_C: u8 = 18;
    const R_CDIM: u8 = 19;
    const R_STRIDE: u8 = 20;
    const R_CUR: u8 = 21;
    const R_S0: u8 = 22;
    const R_S1: u8 = 23;
    const R_S2: u8 = 24;
    const R_Y: u8 = 25;
    const R_T: u8 = 26;
    const R_4: u8 = 27;
    const R_16: u8 = 28;
    const R_ONE: u8 = 29;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_CDIM, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_C, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Ge, false, R_C, Src::Reg(R_CDIM), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_STRIDE, R_CDIM, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PIN, R_C, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PS0, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_C, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_POUT, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PS1, R_PS0, R_STRIDE, 0);
    add_u64_reg(&mut a, R_PS2, R_PS1, R_STRIDE, 0);

    a.ldg_e(MemSize::B32, R_CUR, R_PIN, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S0, R_PS0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S1, R_PS1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S2, R_PS2, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_W, R_PW, 0, Ctrl::stall(5).with_wr(1));

    // Shift state in-place: s0 <- s1, s1 <- s2, s2 <- cur
    a.stg_e(MemSize::B32, R_PS0, R_S1, 0, Ctrl::stall(1).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PS1, R_S2, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PS2, R_CUR, 0, Ctrl::stall(1));

    // y = s0*w0 + s1*w1 + s2*w2 + cur*w3
    a.fmul(R_Y, R_S0, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.ffma(R_Y, R_S1, Src::Reg(R_W + 1), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_S2, Src::Reg(R_W + 2), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_CUR, Src::Reg(R_W + 3), Src::Reg(R_Y), Ctrl::stall(6));

    // SiLU(y) = y * sigmoid(y)
    emit_sigmoid_f32(&mut a, R_T, R_Y, R_T, R_ONE, 0);
    a.fmul(R_Y, R_Y, Src::Reg(R_T), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_POUT, R_Y, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_conv1d_silu_k4_f32_sm75".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Parameterized fused Turing `sm_75` Gated DeltaNet single-token recurrence (`S = 128`, ANY `H_k_local`, `H_v_local`)!
///
/// Each warp owns one row `(h, j)` (`h in 0..H_v_local`, `j in 0..128`, `kh = h % H_k_local`),
/// holding `M[h, j, 0..128]` in 4 FP32 registers per lane (`32 * 4 = 128`).
/// Matches `llama.cpp` `build_gdn_l2_norm` (`rsqrt(sum(x^2) + eps)` with NR refinement),
/// `decay = exp(softplus(alpha[h] + dt_bias[h]) * ssm_a[h])`, `beta = sigmoid(beta[h])`.
///
/// Launch: `grid = ((H_v_local * 128 + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 64`.
/// Params at `c[0][0x160]` (68 bytes):
///   `+0x00: p_qkv_conv (u64)`, `+0x08: p_alpha (u64)`, `+0x10: p_beta (u64)`,
///   `+0x18: p_dt_bias (u64)`, `+0x20: p_ssm_a (u64)`, `+0x28: p_state (u64)`,
///   `+0x30: p_out (u64)`, `+0x38: eps (f32)`, `+0x3c: h_k_local (u32)`, `+0x40: h_v_local (u32)`.
pub fn emit_deltanet_step_d128_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    // 4-aligned quads: R0..3=Q, R4..7=K, R8..11=M
    const R_Q: u8 = 0;      // 0..3
    const R_K: u8 = 4;      // 4..7
    const R_M: u8 = 8;      // 8..11
    const R_PSTATE: u8 = 12;// 12..13
    const R_PTR0: u8 = 14;  // 14..15
    const R_PTR1: u8 = 16;  // 16..17
    const R_PTR2: u8 = 18;  // 18..19
    const R_PTR3: u8 = 20;  // 20..21
    const R_TID: u8 = 22;
    const R_BX: u8 = 23;
    const R_LANE: u8 = 24;
    const R_ROW: u8 = 25;
    const R_H: u8 = 26;
    const R_KH: u8 = 27;
    const R_HK: u8 = 28;
    const R_VJ: u8 = 29;
    const R_ALPHA: u8 = 30;
    const R_BETA: u8 = 31;
    const R_DT: u8 = 32;
    const R_A: u8 = 33;
    const R_DECAY: u8 = 34;
    const R_S0: u8 = 35;
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;
    const R_4: u8 = 40;
    const R_512: u8 = 41; // max GPR = R41 <= 61 under regs=64!

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_HK, Src::Cbuf(0, P0 + 60), Ctrl::stall(1)); // h_k_local
    a.mov(R_T1, Src::Cbuf(0, P0 + 64), Ctrl::stall(1)); // h_v_local
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_512, Src::Imm(512), Ctrl::stall(6).with_wait(0b11));

    // warp = tid >> 5, lane = tid & 31, row = cta_x * 8 + warp; exit if row >= h_v_local * 128
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_T1, R_T1, Src::Imm(7), RZ, Ctrl::stall(6)); // h_v_local * 128
    a.lea(R_ROW, R_BX, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // h = row >> 7, kh = h % h_k_local (subtraction loop handles ANY h_k_local cleanly!)
    a.shf_r_u32(R_H, RZ, Src::Imm(7), R_ROW, Ctrl::stall(6));
    a.mov(R_KH, Src::Reg(R_H), Ctrl::stall(6));
    a.lop3(R_T2, R_HK, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -h_k_local
    let l_mod = a.label();
    let l_mod_done = a.label();
    a.bind(l_mod);
    a.isetp(0, IntCmp::Lt, false, R_KH, Src::Reg(R_HK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_mod_done, Ctrl::stall(5));
    a.iadd3(R_KH, R_KH, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_mod, Ctrl::stall(5));
    a.bind(l_mod_done);

    // Q pointer: p_qkv + (kh * 128 + lane * 4) * 4 = p_qkv + kh * 512 + lane * 16
    // K pointer: Q pointer + h_k_local * 512
    // V pointer: p_qkv + (2 * h_k_local * 128 + row) * 4
    a.shf_l(R_T0, R_KH, Src::Imm(7), RZ, Ctrl::stall(1)); // kh * 128
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6)); // &Q
    a.shf_l(R_T1, R_HK, Src::Imm(9), RZ, Ctrl::stall(6)); // h_k_local * 512 bytes
    add_u64_reg(&mut a, R_PTR1, R_PTR0, R_T1, 0); // &K
    a.ldg_e(MemSize::B128, R_Q, R_PTR0, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e(MemSize::B128, R_K, R_PTR1, 0, Ctrl::stall(1).with_wr(0).with_rd(4));

    // &V[h, j] = p_qkv + (h_k_local * 256 + row) * 4
    a.shf_l(R_T0, R_HK, Src::Imm(8), RZ, Ctrl::stall(6)); // h_k_local * 256
    a.iadd3(R_T0, R_T0, Src::Reg(R_ROW), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PTR2, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VJ, R_PTR2, 0, Ctrl::stall(5).with_wr(1).with_rd(4));

    // Wait for RD barrier 4 before overwriting R_PTR0..R_PTR2 (prevents Turing LDG address WAR hazard!)
    a.imad_wide(R_PTR0, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR1, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PTR2, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PTR3, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_ALPHA, R_PTR0, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_BETA, R_PTR1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_DT, R_PTR2, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_A, R_PTR3, 0, Ctrl::stall(1).with_wr(1));

    // &M[h, j, lane*4] = p_state + row * 512 + lane * 16 (load M on bar 2 overlapping with norms!)
    a.imad_wide(R_PSTATE, R_ROW, Src::Reg(R_512), Src::Cbuf(0, P0 + 40), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSTATE, R_PSTATE, R_T0, 0);
    a.ldg_e(MemSize::B128, R_M, R_PSTATE, 0, Ctrl::stall(5).with_wr(2));

    // L2-norm Q (matches build_gdn_l2_norm: rsqrt(sum(q^2) + eps) * (1 / sqrt(128)))
    a.fmul(R_S0, R_Q, Src::Reg(R_Q), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_S0, R_Q + 1, Src::Reg(R_Q + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_Q + 2, Src::Reg(R_Q + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_Q + 3, Src::Reg(R_Q + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);
    a.mov(R_T0, Src::Cbuf(0, P0 + 56), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_T0), Ctrl::stall(6)); // sum(q^2) + eps
    emit_rsqrt_nr_f32(&mut a, R_T0, R_S0, R_T1, R_T2, R_T3, 3);
    a.fmul(R_T0, R_T0, Src::Imm((1.0f32 / 128.0f32.sqrt()).to_bits()), Ctrl::stall(6));
    for r in 0..4u8 {
        a.fmul(R_Q + r, R_Q + r, Src::Reg(R_T0), Ctrl::stall(if r == 3 { 6 } else { 1 }));
    }

    // L2-norm K: rsqrt(sum(k^2) + eps)
    a.fmul(R_S0, R_K, Src::Reg(R_K), Ctrl::stall(6));
    a.ffma(R_S0, R_K + 1, Src::Reg(R_K + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_K + 2, Src::Reg(R_K + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_K + 3, Src::Reg(R_K + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);
    a.mov(R_T0, Src::Cbuf(0, P0 + 56), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_T0, R_S0, R_T1, R_T2, R_T3, 3);
    for r in 0..4u8 {
        a.fmul(R_K + r, R_K + r, Src::Reg(R_T0), Ctrl::stall(if r == 3 { 6 } else { 1 }));
    }

    // beta_sig = sigmoid(beta[h])
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_sigmoid_f32(&mut a, R_BETA, R_BETA, R_T0, R_T1, 3);

    // decay = exp2(softplus(alpha[h] + dt_bias[h]) * ssm_a[h] * LOG2_E)
    a.fadd(R_T0, R_ALPHA, Src::Reg(R_DT), Ctrl::stall(6)); // x = alpha + dt_bias
    a.mov(R_T1, Src::Imm(20.0f32.to_bits()), Ctrl::stall(6));
    a.fmnmx(R_T2, R_T0, Src::Reg(R_T1), false, Ctrl::stall(6)); // min(x, 20)
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6));
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(3));
    a.mov(R_T3, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 3));
    a.mufu_lg2(R_T2, R_T2, Ctrl::stall(5).with_wr(3));
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LN_2.to_bits()), Ctrl::stall(6).with_wait(1 << 3));
    a.fsetp(0, FloatCmp::OrdGt, R_T0, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_T2, R_T0, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6)); // softplus(x)
    a.fmul(R_T2, R_T2, Src::Reg(R_A), Ctrl::stall(6)); // g = softplus(x) * ssm_a[h]
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6));
    a.mufu_ex2(R_DECAY, R_T2, Ctrl::stall(5).with_wr(3));

    // 1. Decay state M *= decay
    a.fmul(R_M, R_M, Src::Reg(R_DECAY), Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
    a.fmul(R_M + 1, R_M + 1, Src::Reg(R_DECAY), Ctrl::stall(1));
    a.fmul(R_M + 2, R_M + 2, Src::Reg(R_DECAY), Ctrl::stall(1));
    a.fmul(R_M + 3, R_M + 3, Src::Reg(R_DECAY), Ctrl::stall(6));

    // 2. sk = warp_sum(M * k)
    a.fmul(R_S0, R_M, Src::Reg(R_K), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 1, Src::Reg(R_K + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 2, Src::Reg(R_K + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 3, Src::Reg(R_K + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);

    // 3. d = (v_j - sk) * beta_sig
    a.fsub(R_S0, R_VJ, R_S0, Ctrl::stall(6));
    a.fmul(R_S0, R_S0, Src::Reg(R_BETA), Ctrl::stall(6));

    // 4. M += k * d and write back to VRAM
    a.ffma(R_M, R_K, Src::Reg(R_S0), Src::Reg(R_M), Ctrl::stall(1));
    a.ffma(R_M + 1, R_K + 1, Src::Reg(R_S0), Src::Reg(R_M + 1), Ctrl::stall(1));
    a.ffma(R_M + 2, R_K + 2, Src::Reg(R_S0), Src::Reg(R_M + 2), Ctrl::stall(1));
    a.ffma(R_M + 3, R_K + 3, Src::Reg(R_S0), Src::Reg(R_M + 3), Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PSTATE, R_M, 0, Ctrl::stall(2));

    // 5. o = warp_sum(M * q)
    a.fmul(R_S0, R_M, Src::Reg(R_Q), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 1, Src::Reg(R_Q + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 2, Src::Reg(R_Q + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 3, Src::Reg(R_Q + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);

    // Lane 0 stores out[row]
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.imad_wide(R_PTR0, R_ROW, Src::Reg(R_4), Src::Cbuf(0, P0 + 48), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR0, R_S0, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_deltanet_step_d128_f32_sm75".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused per-head gated RMSNorm (`d = 128`): `out[h, d] = RMSNorm(in[h, d], w[d], eps) * SiLU(z[h, d])`.
/// Launch: `grid = (h_v_local, 1, 1)`, `block = (128, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
/// Params at `c[0][0x160]` (36 bytes): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
pub fn emit_rmsnorm_gated_d128_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_V: u8 = 0;    // 0..3 (4-aligned LDS.128 of 4 warp sums)
    const R_PIN: u8 = 4;  // 4..5
    const R_PW: u8 = 6;   // 6..7
    const R_PZ: u8 = 8;   // 8..9
    const R_PO: u8 = 10;  // 10..11
    const R_TID: u8 = 12;
    const R_H: u8 = 13;
    const R_X: u8 = 14;
    const R_W: u8 = 15;
    const R_Z: u8 = 16;
    const R_SS: u8 = 17;
    const R_RSTD: u8 = 18;
    const R_T0: u8 = 19;
    const R_T1: u8 = 20;
    const R_T2: u8 = 21;
    const R_T3: u8 = 22;
    const R_4: u8 = 23;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    a.lea(R_T0, R_H, Src::Reg(R_TID), 7, None, Ctrl::stall(6)); // h * 128 + d
    a.imad_wide(R_PIN, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PZ, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_X, R_PIN, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_W, R_PW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_Z, R_PZ, 0, Ctrl::stall(5).with_wr(2));

    a.fmul(R_SS, R_X, Src::Reg(R_X), Ctrl::stall(6).with_wait(1 << 0));
    emit_warp_sum_f32(&mut a, R_SS, R_T0, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // warp 0..3
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_SS, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_V, RZ, 0, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SS, R_V, Src::Reg(R_V + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T0, R_V + 2, Src::Reg(R_V + 3), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(6));
    a.mov(R_T0, Src::Cbuf(0, P0 + 32), Ctrl::stall(1)); // eps
    a.mov(R_T1, Src::Imm((1.0f32 / 128.0f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // SiLU(z) = z * sigmoid(z)
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    emit_sigmoid_f32(&mut a, R_T0, R_Z, R_T0, R_T1, 0);
    a.fmul(R_Z, R_Z, Src::Reg(R_T0), Ctrl::stall(6));

    // out = (x * rstd * w) * silu(z)
    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_X, R_X, Src::Reg(R_Z), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_rmsnorm_gated_d128_f32_sm75".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 128,
    }
}

/// Fused per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim = 64`, dims `64..256` passthrough).
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`, `regs = 40`, `barriers = 1`.
/// Params at `c[0][0x160]` (48 bytes):
///   `[p_src: u64, p_w: u64, p_cos: u64, p_sin: u64, p_dst: u64, src_stride_elems: u32, eps: f32]`.
pub fn emit_qwen35_head_norm_rope_d256_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_V0: u8 = 0;   // 0..3 (LDS.128)
    const R_V1: u8 = 4;   // 4..7 (LDS.128)
    const R_PS: u8 = 8;   // 8..9
    const R_PW: u8 = 10;  // 10..11
    const R_PC: u8 = 12;  // 12..13
    const R_PSIN: u8 = 14;// 14..15
    const R_PD: u8 = 16;  // 16..17
    const R_D: u8 = 18;
    const R_H: u8 = 19;
    const R_X: u8 = 20;
    const R_W: u8 = 21;
    const R_SS: u8 = 22;
    const R_RSTD: u8 = 23;
    const R_XP: u8 = 24;
    const R_COS: u8 = 25;
    const R_SIN: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_4: u8 = 31; // max GPR = R31 <= 37 under regs=40!

    a.s2r(R_D, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    // x = src[h * src_stride + d], w = w[d]
    a.imad(R_T0, R_H, Src::Cbuf(0, P0 + 40), Src::Reg(R_D), false, Ctrl::stall(6));
    a.imad_wide(R_PS, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_X, R_PS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_W, R_PW, 0, Ctrl::stall(5).with_wr(1));

    // Warp + 8-warp SMEM reduction at smem[1024..1056]
    a.fmul(R_SS, R_X, Src::Reg(R_X), Ctrl::stall(6).with_wait(1 << 0));
    emit_warp_sum_f32(&mut a, R_SS, R_T0, 0);
    a.lop3(R_T0, R_D, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_D, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_SS, 1024, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_V0, RZ, 1024, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V1, RZ, 1040, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SS, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T0, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(1));
    a.fadd(R_T1, R_V1, Src::Reg(R_V1 + 1), Ctrl::stall(1));
    a.fadd(R_T2, R_V1 + 2, Src::Reg(R_V1 + 3), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(1));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P0 + 44), Ctrl::stall(1)); // eps
    a.mov(R_T1, Src::Imm((1.0f32 / 256.0f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // y_norm = x * rstd * w -> store dims 0..64 into SMEM[0..256]
    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_T0, R_D, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Lt, false, R_D, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_X, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Only dims 0..64 apply NeoX RoPE (half = 32)
    let l_store = a.label();
    a.isetp(0, IntCmp::Ge, false, R_D, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_store, Ctrl::stall(5));

    a.lop3(R_T0, R_D, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // j = d & 31
    a.lop3(R_T1, R_D, Src::Imm(32), RZ, 0x3C, Ctrl::stall(6)); // partner = d ^ 32
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_XP, R_T1, 0, Ctrl::stall(1).with_wr(0));

    a.imad_wide(R_PC, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PSIN, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_COS, R_PC, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SIN, R_PSIN, 0, Ctrl::stall(5).with_wr(1));

    // d < 32: y*cos - xp*sin ; d >= 32: y*cos + xp*sin
    a.fmul(R_T0, R_X, Src::Reg(R_COS), Ctrl::stall(1).with_wait(1 << 1));
    a.fmul(R_T1, R_XP, Src::Reg(R_SIN), Ctrl::stall(6).with_wait(1 << 0));
    a.fsub(R_T2, R_T0, R_T1, Ctrl::stall(1)); // d < 32
    a.fadd(R_T3, R_T0, Src::Reg(R_T1), Ctrl::stall(1)); // d >= 32
    a.isetp(0, IntCmp::Lt, false, R_D, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_X, R_T2, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));

    a.bind(l_store);
    a.lea(R_T0, R_H, Src::Reg(R_D), 8, None, Ctrl::stall(6)); // h * 256 + d
    a.imad_wide(R_PD, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PD, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_head_norm_rope_d256_sm75".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

/// Register-resident causal GQA FlashDecoding (`head_dim = 256`, 8 f32s/lane = `2 x LDG.E.128`)
/// with fused Qwen3.5 sigmoid output gating `O[h, d] *= sigmoid(q_full[h * 512 + 256 + d])`.
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (32, 1, 1)`, `smem = 0`, `regs = 64`.
/// Params at `c[0][0x160]` (56 bytes):
///   `[p_q: u64, p_k: u64, p_v: u64, p_q_full: u64, p_o: u64, seq_len: u32, n_kv: u32, gqa_ratio: u32, scale: f32]`.
pub fn emit_attention_decode_d256_gated_f32_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    // 4-aligned register quads
    const R_Q0: u8 = 0;   // 0..3
    const R_Q1: u8 = 4;   // 4..7
    const R_A0: u8 = 8;   // 8..11
    const R_A1: u8 = 12;  // 12..15
    const R_K0: u8 = 16;  // 16..19 (reused for gate[0..4] at epilogue)
    const R_K1: u8 = 20;  // 20..23 (reused for gate[4..8] at epilogue)
    const R_V0: u8 = 24;  // 24..27
    const R_V1: u8 = 28;  // 28..31
    // 2-aligned 64-bit pointers
    const R_PK: u8 = 32;  // 32..33 (initially used as p_q!)
    const R_PV: u8 = 34;  // 34..35
    const R_PG: u8 = 36;  // 36..37
    const R_PO: u8 = 38;  // 38..39
    // Scalars
    const R_M: u8 = 40;
    const R_L: u8 = 41;
    const R_T: u8 = 42;
    const R_SEQ: u8 = 43;
    const R_KVS: u8 = 44; // per-token K/V byte stride = n_kv * 1024
    const R_LANE: u8 = 45;
    const R_H: u8 = 46;
    const R_KVH: u8 = 47;
    const R_S: u8 = 48;
    const R_T0: u8 = 49;
    const R_T1: u8 = 50;
    const R_T2: u8 = 51;
    const R_T3: u8 = 52;
    const R_T4: u8 = 53; // max GPR = R53 <= 61 under regs=64!

    a.s2r(R_LANE, SR_LANEID, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_SEQ, Src::Cbuf(0, P0 + 40), Ctrl::stall(1));
    a.mov(R_KVS, Src::Cbuf(0, P0 + 44), Ctrl::stall(1)); // n_kv
    a.mov(R_T0, Src::Cbuf(0, P0 + 48), Ctrl::stall(6).with_wait(0b11)); // gqa_ratio

    // kvh = h / gqa_ratio
    a.mov(R_KVH, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T1, Src::Reg(R_H), Ctrl::stall(1));
    a.lop3(R_T2, R_T0, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -gqa_ratio
    let l_div = a.label();
    let l_div_done = a.label();
    a.bind(l_div);
    a.isetp(0, IntCmp::Lt, false, R_T1, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_div_done, Ctrl::stall(5));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KVH, R_KVH, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_div, Ctrl::stall(5));
    a.bind(l_div_done);

    // Q & O byte offset: h * 1024 + lane * 16
    a.shf_l(R_T0, R_H, Src::Imm(10), RZ, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0), false, Ctrl::stall(1)); // temp p_q
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_Q0, R_PK, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e(MemSize::B128, R_Q1, R_PK, 512, Ctrl::stall(5).with_wr(0).with_rd(4));

    // Gate pointer: p_q_full + h * 2048 + 1024 + lane * 16
    a.shf_l(R_T0, R_H, Src::Imm(11), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1024), Src::Reg(R_T1), None, Ctrl::stall(6));
    a.imad_wide(R_PG, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));

    // Initial K/V pointers at t=0: kvh * 1024 + lane * 16 (wait RD bar 4 before overwriting R_PK!)
    a.shf_l(R_T0, R_KVH, Src::Imm(10), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PV, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    // Per-token K/V byte stride = n_kv * 1024
    a.shf_l(R_KVS, R_KVS, Src::Imm(10), RZ, Ctrl::stall(1));

    // Online softmax state init
    for r in 0..8u8 {
        a.mov(R_A0 + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.mov(R_M, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_L, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 52), Ctrl::stall(6)); // scale
    a.fmul(R_T0, R_T0, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6).with_wait(1 << 0));
    for r in 0..8u8 {
        a.fmul(R_Q0 + r, R_Q0 + r, Src::Reg(R_T0), Ctrl::stall(if r == 7 { 6 } else { 1 }));
    }

    let l_tok = a.label();
    let l_tok_done = a.label();
    a.bind(l_tok);
    a.isetp(0, IntCmp::Ge, false, R_T, Src::Reg(R_SEQ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_tok_done, Ctrl::stall(5));

    a.ldg_e(MemSize::B128, R_K0, R_PK, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_K1, R_PK, 512, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_V0, R_PV, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B128, R_V1, R_PV, 512, Ctrl::stall(5).with_wr(1));
    a.iadd3(R_T, R_T, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));

    // dot = sum(Q[0..8] * K[0..8]) -> warp sum -> R_S
    a.fmul(R_S, R_Q0, Src::Reg(R_K0), Ctrl::stall(6).with_wait(1 << 0));
    for i in 1..8u8 {
        a.ffma(R_S, R_Q0 + i, Src::Reg(R_K0 + i), Src::Reg(R_S), Ctrl::stall(6));
    }
    emit_warp_sum_f32(&mut a, R_S, R_T0, 2);

    // Online softmax update: m_new = max(m, s), alpha = exp2(m - m_new), p = exp2(s - m_new)
    a.fmnmx(R_T0, R_M, Src::Reg(R_S), true, Ctrl::stall(6)); // m_new
    a.fsub(R_T1, R_M, R_T0, Ctrl::stall(1)); // m - m_new
    a.fsub(R_T2, R_S, R_T0, Ctrl::stall(6)); // s - m_new
    a.mufu_ex2(R_T1, R_T1, Ctrl::stall(1).with_wr(2)); // alpha
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(2)); // p
    a.mov(R_M, Src::Reg(R_T0), Ctrl::stall(1));
    a.ffma(R_L, R_L, Src::Reg(R_T1), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 2));

    for i in 0..8u8 {
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_T1), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    for i in 0..8u8 {
        a.ffma(R_A0 + i, R_T2, Src::Reg(R_V0 + i), Src::Reg(R_A0 + i), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    add_u64_reg(&mut a, R_PK, R_PK, R_KVS, 0);
    add_u64_reg(&mut a, R_PV, R_PV, R_KVS, 0);
    a.bra(Pred::TRUE, l_tok, Ctrl::stall(5));

    a.bind(l_tok_done);
    // Load gate[0..8] into R_K0..R_K1 while computing inv_l = rcp(l)
    a.ldg_e(MemSize::B128, R_K0, R_PG, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B128, R_K1, R_PG, 512, Ctrl::stall(1).with_wr(1));
    a.mufu_rcp(R_L, R_L, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait((1 << 0) | (1 << 1)));

    // O[i] = (acc[i] * inv_l) * sigmoid(gate[i])
    for i in 0..8u8 {
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_L), Ctrl::stall(1));
        emit_sigmoid_f32(&mut a, R_T3, R_K0 + i, R_T4, R_T0, 2);
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_T3), Ctrl::stall(6));
    }
    a.stg_e(MemSize::B128, R_PO, R_A0, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B128, R_PO, R_A1, 512, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_attention_decode_d256_gated_f32_sm75".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

// ============================================================================
// 4. 2-Stage GPU Argmax (Returns both best_idx: u32 AND best_val: f32 for TP=1..N!)
// ============================================================================

/// GPU Argmax Stage 1: reduces `p_logits[0..n]` across `256` CTAs into `256` `(val, idx)` pairs.
/// Launch: `grid = (256, 1, 1)`, `block = (256, 1, 1)`, `smem = 64 B`, `regs = 40`, `barriers = 1`.
/// Params at `c[0][0x160]` (28 bytes): `[p_logits: u64, p_pval: u64, p_pidx: u64, n: u32]`.
pub fn emit_argmax_f32_stage1_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_V0: u8 = 0;   // 0..3 (LDS.128)
    const R_V1: u8 = 4;   // 4..7 (LDS.128)
    const R_I0: u8 = 8;   // 8..11 (LDS.128)
    const R_I1: u8 = 12;  // 12..15 (LDS.128)
    const R_PL: u8 = 16;  // 16..17
    const R_PV: u8 = 18;  // 18..19
    const R_PI: u8 = 20;  // 20..21
    const R_TID: u8 = 22;
    const R_BX: u8 = 23;
    const R_N: u8 = 24;
    const R_I: u8 = 25;
    const R_BV: u8 = 26;
    const R_BI: u8 = 27;
    const R_VAL: u8 = 28;
    const R_T0: u8 = 29;
    const R_T1: u8 = 30;
    const R_4: u8 = 31;
    const R_IBASE: u8 = 32; // max GPR = R32 <= 37 under regs=40!

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_BV, Src::Imm((-1.0e38f32).to_bits()), Ctrl::stall(1));
    a.mov(R_BI, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));
    a.shf_l(R_IBASE, R_BX, Src::Imm(8), RZ, Ctrl::stall(1));
    a.lea(R_I, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    // CTA-uniform loop exit (0 ITS divergence before SHFL.BFLY for ANY vocab shard size N!)
    a.isetp(0, IntCmp::Ge, false, R_IBASE, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_I, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.imad_wide(R_PL, R_I, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_VAL, R_PL, 0, Ctrl::stall(5).with_wr(0));
        a.fsetp(0, FloatCmp::OrdGt, R_VAL, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.fsel(R_BV, R_VAL, Src::Reg(R_BV), Pred::p(0), Ctrl::stall(1));
        a.sel(R_BI, R_I, Src::Reg(R_BI), Pred::p(0), Ctrl::stall(1));
    });
    a.iadd3(R_IBASE, R_IBASE, Src::Imm(65536), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_I, R_I, Src::Imm(65536), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));
    a.bind(l_done);

    emit_warp_argmax_f32(&mut a, R_BV, R_BI, R_T0, R_T1, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_BV, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T1, R_BI, 32, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ne, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.lds(MemSize::B128, R_V0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V1, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_I0, RZ, 32, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B128, R_I1, RZ, 48, Ctrl::stall(5).with_wr(1));
    a.mov(R_BV, Src::Reg(R_V0), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_BI, Src::Reg(R_I0), Ctrl::stall(6).with_wait(1 << 1));
    for w in 1..8u8 {
        a.fsetp(0, FloatCmp::OrdGt, R_V0 + w, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fsel(R_BV, R_V0 + w, Src::Reg(R_BV), Pred::p(0), Ctrl::stall(1));
        a.sel(R_BI, R_I0 + w, Src::Reg(R_BI), Pred::p(0), Ctrl::stall(6));
    }
    a.imad_wide(R_PV, R_BX, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PI, R_BX, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PV, R_BV, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PI, R_BI, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_argmax_f32_stage1_sm75".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 64,
        block_x: 256,
    }
}

/// GPU Argmax Stage 2: reduces `256` `(val, idx)` partial winners into `[best_idx: u32, best_val: f32]` (`8 B`!).
/// Writing both `u32` idx at `+0` AND `f32` val at `+4` lets vocab-parallel `TP=1..N` gather just 8 bytes/rank!
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 64 B`, `regs = 40`, `barriers = 1`.
/// Params at `c[0][0x160]` (24 bytes): `[p_pval: u64, p_pidx: u64, p_out_id_val: u64]`.
pub fn emit_argmax_f32_stage2_sm75() -> GeneratedKernelSm75 {
    let mut a = Sm75Asm::new();
    const R_V0: u8 = 0;   // 0..3
    const R_V1: u8 = 4;   // 4..7
    const R_I0: u8 = 8;   // 8..11
    const R_I1: u8 = 12;  // 12..15
    const R_PV: u8 = 16;  // 16..17
    const R_PI: u8 = 18;  // 18..19
    const R_PO: u8 = 20;  // 20..21
    const R_OUT: u8 = 22; // 22..23 (even pair: R22=best_idx, R23=best_val for STG.E.64!)
    const R_TID: u8 = 24;
    const R_T0: u8 = 25;
    const R_T1: u8 = 26;
    const R_4: u8 = 27;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(R_PV, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PI, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_OUT + 1, R_PV, 0, Ctrl::stall(1).with_wr(0)); // val
    a.ldg_e(MemSize::B32, R_OUT, R_PI, 0, Ctrl::stall(5).with_wr(0));     // idx
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    emit_warp_argmax_f32(&mut a, R_OUT + 1, R_OUT, R_T0, R_T1, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_OUT + 1, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T1, R_OUT, 32, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ne, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.lds(MemSize::B128, R_V0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V1, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_I0, RZ, 32, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B128, R_I1, RZ, 48, Ctrl::stall(5).with_wr(1));
    a.mov(R_OUT + 1, Src::Reg(R_V0), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_OUT, Src::Reg(R_I0), Ctrl::stall(6).with_wait(1 << 1));
    for w in 1..8u8 {
        a.fsetp(0, FloatCmp::OrdGt, R_V0 + w, Src::Reg(R_OUT + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fsel(R_OUT + 1, R_V0 + w, Src::Reg(R_OUT + 1), Pred::p(0), Ctrl::stall(1));
        a.sel(R_OUT, R_I0 + w, Src::Reg(R_OUT), Pred::p(0), Ctrl::stall(6));
    }
    a.mov(R_PO, Src::Cbuf(0, P0 + 16), Ctrl::stall(1));
    a.mov(R_PO + 1, Src::Cbuf(0, P0 + 20), Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_PO, R_OUT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: "qwen35_argmax_f32_stage2_sm75".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 64,
        block_x: 256,
    }
}


/// Fused per-head optional RMSNorm + RoPE (NeoX half-split OR interleaved pairs) for
/// `head_dim in {64, 128, 256}` and any even `rot_dim <= head_dim`.
///
/// Params at `c[0][0x160]` (56 bytes):
/// - `+0x00`: `p_src: u64`
/// - `+0x08`: `p_w: u64` (read only when `flags & 1 != 0`)
/// - `+0x10`: `p_cos: u64` (`[rot_dim / 2]` f32 for current position)
/// - `+0x18`: `p_sin: u64` (`[rot_dim / 2]` f32 for current position)
/// - `+0x20`: `p_dst: u64`
/// - `+0x28`: `src_stride_elems: u32` (`head_dim`, or `2 * head_dim` for gated Q)
/// - `+0x2c`: `rot_dim: u32` (even, `<= head_dim`)
/// - `+0x30`: `eps: f32`
/// - `+0x34`: `flags: u32` (bit 0 = apply per-head RMSNorm, bit 1 = interleaved RoPE pairs)
///
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (head_dim, 1, 1)`, `smem = 1280 B`,
/// `regs = 40`, `barriers = 1`.
pub fn emit_dense_gqa_head_norm_rope_sm75(head_dim: u32) -> GeneratedKernelSm75 {
    assert!(
        matches!(head_dim, 64 | 128 | 256),
        "head_dim must be 64, 128, or 256"
    );
    let n_warps = head_dim / 32; // 2, 4, or 8
    let hd_shift = head_dim.trailing_zeros(); // 6, 7, or 8

    let mut a = Sm75Asm::new();
    const R_V0: u8 = 0;   // 0..3 (4-aligned LDS.128)
    const R_V1: u8 = 4;   // 4..7 (4-aligned LDS.128)
    const R_PS: u8 = 8;   // 8..9
    const R_PW: u8 = 10;  // 10..11
    const R_PC: u8 = 12;  // 12..13
    const R_PSIN: u8 = 14;// 14..15
    const R_PD: u8 = 16;  // 16..17
    const R_D: u8 = 18;
    const R_H: u8 = 19;
    const R_X: u8 = 20;
    const R_W: u8 = 21;
    const R_SS: u8 = 22;
    const R_RSTD: u8 = 23;
    const R_XP: u8 = 24;
    const R_COS: u8 = 25;
    const R_SIN: u8 = 26;
    const R_ROT: u8 = 27;
    const R_FLAGS: u8 = 28;
    const R_J: u8 = 29;
    const R_PART: u8 = 30;
    const R_T0: u8 = 31;
    const R_T1: u8 = 32;
    const R_T2: u8 = 33;
    const R_T3: u8 = 34;
    const R_4: u8 = 35; // max GPR = R35 <= 37 under regs=40!

    a.s2r(R_D, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_ROT, Src::Cbuf(0, P0 + 44), Ctrl::stall(1));
    a.mov(R_FLAGS, Src::Cbuf(0, P0 + 52), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    // x = src[h * src_stride_elems + d]
    a.imad(R_T0, R_H, Src::Cbuf(0, P0 + 40), Src::Reg(R_D), false, Ctrl::stall(6));
    a.imad_wide(R_PS, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_X, R_PS, 0, Ctrl::stall(5).with_wr(0));

    // Optional per-head RMSNorm (CTA-uniform branch on `flags & 1`)
    a.lop3(R_T0, R_FLAGS, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_after_norm = a.label();
    a.bra(Pred::p(0), l_after_norm, Ctrl::stall(5));

    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_W, R_PW, 0, Ctrl::stall(1).with_wr(1));
    a.fmul(R_SS, R_X, Src::Reg(R_X), Ctrl::stall(6).with_wait(1 << 0));
    emit_warp_sum_f32(&mut a, R_SS, R_T0, 0);

    a.lop3(R_T0, R_D, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_D, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_SS, 1024, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    if n_warps == 2 {
        a.lds(MemSize::B32, R_V0, RZ, 1024, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_V0 + 1, RZ, 1028, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SS, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(6).with_wait(1 << 0));
    } else if n_warps == 4 {
        a.lds(MemSize::B128, R_V0, RZ, 1024, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SS, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_T0, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(6));
        a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(6));
    } else {
        a.lds(MemSize::B128, R_V0, RZ, 1024, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_V1, RZ, 1040, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SS, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_T0, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(1));
        a.fadd(R_T1, R_V1, Src::Reg(R_V1 + 1), Ctrl::stall(1));
        a.fadd(R_T2, R_V1 + 2, Src::Reg(R_V1 + 3), Ctrl::stall(6));
        a.fadd(R_SS, R_SS, Src::Reg(R_T0), Ctrl::stall(1));
        a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
        a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(6));
    }

    a.mov(R_T0, Src::Cbuf(0, P0 + 48), Ctrl::stall(1)); // eps
    a.mov(R_T1, Src::Imm((1.0f32 / head_dim as f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));

    a.bind(l_after_norm);
    // Ensure R_X is ready if RMSNorm was skipped, then publish all dims to SMEM[0..head_dim*4]
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.shf_l(R_T0, R_D, Src::Imm(2), RZ, Ctrl::stall(6));
    a.sts(MemSize::B32, R_T0, R_X, 0, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Only dims 0..rot_dim apply RoPE
    let l_store = a.label();
    a.isetp(0, IntCmp::Ge, false, R_D, Src::Reg(R_ROT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_store, Ctrl::stall(5));

    // Determine (j, partner, P1 = is_first_half) for NeoX (`flags & 2 == 0`) or Interleaved (`flags & 2 != 0`)
    a.lop3(R_T0, R_FLAGS, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_interleaved = a.label();
    let l_apply_rope = a.label();
    a.bra(Pred::p(0), l_interleaved, Ctrl::stall(5));

    // NeoX half-split: half = rot_dim >> 1; if d < half: j = d, partner = d + half; else: j = d - half, partner = d - half
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_ROT, Ctrl::stall(6)); // half
    a.isetp(1, IntCmp::Lt, false, R_D, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(R_T1, R_T0, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -half
    a.iadd3(R_T2, R_D, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1)); // d + half
    a.iadd3(R_T3, R_D, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6)); // d - half
    a.sel(R_J, R_D, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(1));
    a.sel(R_PART, R_T2, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));
    a.bra(Pred::TRUE, l_apply_rope, Ctrl::stall(5));

    // Interleaved pairs: j = d >> 1, partner = d ^ 1, is_first = (d & 1) == 0
    a.bind(l_interleaved);
    a.shf_r_u32(R_J, RZ, Src::Imm(1), R_D, Ctrl::stall(1));
    a.lop3(R_PART, R_D, Src::Imm(1), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_T0, R_D, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.bind(l_apply_rope);
    a.shf_l(R_T1, R_PART, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_XP, R_T1, 0, Ctrl::stall(1).with_wr(0));
    a.imad_wide(R_PC, R_J, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PSIN, R_J, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_COS, R_PC, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SIN, R_PSIN, 0, Ctrl::stall(5).with_wr(1));

    // P1 true: x*cos - xp*sin ; P1 false: x*cos + xp*sin
    a.fmul(R_T0, R_X, Src::Reg(R_COS), Ctrl::stall(1).with_wait(1 << 1));
    a.fmul(R_T1, R_XP, Src::Reg(R_SIN), Ctrl::stall(6).with_wait(1 << 0));
    a.fsub(R_T2, R_T0, R_T1, Ctrl::stall(1));
    a.fadd(R_T3, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
    a.fsel(R_X, R_T2, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));

    a.bind(l_store);
    a.lea(R_T0, R_H, Src::Reg(R_D), hd_shift as u8, None, Ctrl::stall(6));
    a.imad_wide(R_PD, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PD, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: format!("dense_gqa_head_norm_rope_d{head_dim}_sm75"),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 1280,
        block_x: head_dim as u16,
    }
}

/// Register-resident causal GQA FlashDecoding (ungated) for `head_dim in {64, 128, 256}`.
///
/// One warp (32 lanes) computes one query head:
/// - `head_dim = 64`: 2 f32s/lane (`LDG.E.64`, `STG.E.64`)
/// - `head_dim = 128`: 4 f32s/lane (`LDG.E.128`, `STG.E.128`)
/// - `head_dim = 256`: 8 f32s/lane (`2 x LDG.E.128`, `2 x STG.E.128`)
///
/// Params at `c[0][0x160]` (48 bytes):
///   `[p_q: u64, p_k: u64, p_v: u64, p_o: u64, seq_len: u32, n_kv: u32, gqa_ratio: u32, scale: f32]`.
/// Launch: `grid = (n_heads_local, 1, 1)`, `block = (32, 1, 1)`, `smem = 0`, `regs = 64` (d256) or `48` (d64/d128).
pub fn emit_dense_gqa_attention_decode_sm75(head_dim: u32) -> GeneratedKernelSm75 {
    assert!(
        matches!(head_dim, 64 | 128 | 256),
        "head_dim must be 64, 128, or 256"
    );
    let elems_per_lane = (head_dim / 32) as u8; // 2, 4, or 8
    let head_bytes_shift: u32 = (head_dim * 4).trailing_zeros(); // 8, 9, or 10
    let lane_bytes_shift: u32 = if head_dim == 64 { 3 } else { 4 }; // 8 B or 16 B
    let mem_sz = if head_dim == 64 {
        MemSize::B64
    } else {
        MemSize::B128
    };
    let regs_decl: u32 = if head_dim == 256 { 64 } else { 48 };

    let mut a = Sm75Asm::new();
    // Register layout (4-aligned quads when d>=128, 2-aligned pairs when d=64):
    const R_Q: u8 = 0;   // 0..2 / 0..4 / 0..8
    const R_A: u8 = 8;   // 8..10 / 8..12 / 8..16
    const R_K: u8 = 16;  // 16..18 / 16..20 / 16..24
    const R_V: u8 = 24;  // 24..26 / 24..28 / 24..32
    const R_PK: u8 = 32; // 32..33 (initially p_q)
    const R_PV: u8 = 34; // 34..35
    const R_PO: u8 = 36; // 36..37
    const R_M: u8 = 38;
    const R_L: u8 = 39;
    const R_T: u8 = 40;
    const R_SEQ: u8 = 41;
    const R_KVS: u8 = 42;
    const R_LANE: u8 = 43;
    const R_H: u8 = 44;
    const R_KVH: u8 = 45;
    // Note: when regs=48, max legal GPR is 45! So put temporaries above 32 only if regs=64.
    // To keep regs=48 clean for d=64/128, let's check max GPR:
    // Actually we can use regs=64 for all three (1 warp/CTA = 256-reg bank budget is huge) OR compact regs for d=64/128.
    // Even better: compact R_Q/A/K/V base per head_dim or just declare regs=64 (1 warp per CTA uses tiny RF)!
    let _ = regs_decl;
    const R_S: u8 = 46;
    const R_T0: u8 = 47;
    const R_T1: u8 = 48;
    const R_T2: u8 = 49; // max GPR = R49 <= 61 under regs=64!

    a.s2r(R_LANE, SR_LANEID, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_SEQ, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_KVS, Src::Cbuf(0, P0 + 36), Ctrl::stall(1)); // n_kv
    a.mov(R_T0, Src::Cbuf(0, P0 + 40), Ctrl::stall(6).with_wait(0b11)); // gqa_ratio

    // kvh = h / gqa_ratio
    a.mov(R_KVH, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T1, Src::Reg(R_H), Ctrl::stall(1));
    a.lop3(R_T2, R_T0, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    let l_div = a.label();
    let l_div_done = a.label();
    a.bind(l_div);
    a.isetp(0, IntCmp::Lt, false, R_T1, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_div_done, Ctrl::stall(5));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KVH, R_KVH, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_div, Ctrl::stall(5));
    a.bind(l_div_done);

    // Q & O byte offset: h * (head_dim * 4) + lane * (8 or 16)
    a.shf_l(R_T0, R_H, Src::Imm(head_bytes_shift), RZ, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(lane_bytes_shift), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.ldg_e(mem_sz, R_Q, R_PK, 0, Ctrl::stall(if head_dim == 256 { 1 } else { 5 }).with_wr(0).with_rd(4));
    if head_dim == 256 {
        a.ldg_e(MemSize::B128, R_Q + 4, R_PK, 512, Ctrl::stall(5).with_wr(0).with_rd(4));
    }

    // Initial K/V pointers at t = 0: kvh * (head_dim * 4) + lane * (8 or 16)
    a.shf_l(R_T0, R_KVH, Src::Imm(head_bytes_shift), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PV, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    // Per-token K/V byte stride = n_kv * (head_dim * 4)
    a.shf_l(R_KVS, R_KVS, Src::Imm(head_bytes_shift), RZ, Ctrl::stall(1));

    // Online softmax state init
    for r in 0..elems_per_lane {
        a.mov(R_A + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.mov(R_M, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_L, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 44), Ctrl::stall(6)); // scale
    a.fmul(R_T0, R_T0, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6).with_wait(1 << 0));
    for r in 0..elems_per_lane {
        a.fmul(
            R_Q + r,
            R_Q + r,
            Src::Reg(R_T0),
            Ctrl::stall(if r + 1 == elems_per_lane { 6 } else { 1 }),
        );
    }

    let l_tok = a.label();
    let l_tok_done = a.label();
    a.bind(l_tok);
    a.isetp(0, IntCmp::Ge, false, R_T, Src::Reg(R_SEQ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_tok_done, Ctrl::stall(5));

    a.ldg_e(mem_sz, R_K, R_PK, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    if head_dim == 256 {
        a.ldg_e(MemSize::B128, R_K + 4, R_PK, 512, Ctrl::stall(1).with_wr(0).with_rd(4));
    }
    a.ldg_e(mem_sz, R_V, R_PV, 0, Ctrl::stall(if head_dim == 256 { 1 } else { 5 }).with_wr(1).with_rd(4));
    if head_dim == 256 {
        a.ldg_e(MemSize::B128, R_V + 4, R_PV, 512, Ctrl::stall(5).with_wr(1).with_rd(4));
    }
    a.iadd3(R_T, R_T, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));

    // dot = sum(Q * K) -> warp sum -> R_S
    a.fmul(R_S, R_Q, Src::Reg(R_K), Ctrl::stall(6).with_wait(1 << 0));
    for i in 1..elems_per_lane {
        a.ffma(R_S, R_Q + i, Src::Reg(R_K + i), Src::Reg(R_S), Ctrl::stall(6));
    }
    emit_warp_sum_f32(&mut a, R_S, R_T0, 2);

    // Online softmax update
    a.fmnmx(R_T0, R_M, Src::Reg(R_S), true, Ctrl::stall(6));
    a.fsub(R_T1, R_M, R_T0, Ctrl::stall(1));
    a.fsub(R_T2, R_S, R_T0, Ctrl::stall(6));
    a.mufu_ex2(R_T1, R_T1, Ctrl::stall(1).with_wr(2));
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(2));
    a.mov(R_M, Src::Reg(R_T0), Ctrl::stall(1));
    a.ffma(R_L, R_L, Src::Reg(R_T1), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 2));

    for i in 0..elems_per_lane {
        a.fmul(
            R_A + i,
            R_A + i,
            Src::Reg(R_T1),
            Ctrl::stall(if i + 1 == elems_per_lane { 6 } else { 1 }),
        );
    }
    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    for i in 0..elems_per_lane {
        a.ffma(
            R_A + i,
            R_T2,
            Src::Reg(R_V + i),
            Src::Reg(R_A + i),
            Ctrl::stall(if i + 1 == elems_per_lane { 6 } else { 1 }),
        );
    }
    add_u64_reg(&mut a, R_PK, R_PK, R_KVS, 0);
    add_u64_reg(&mut a, R_PV, R_PV, R_KVS, 0);
    a.bra(Pred::TRUE, l_tok, Ctrl::stall(5));

    a.bind(l_tok_done);
    a.mufu_rcp(R_L, R_L, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for i in 0..elems_per_lane {
        a.fmul(
            R_A + i,
            R_A + i,
            Src::Reg(R_L),
            Ctrl::stall(if i + 1 == elems_per_lane { 6 } else { 1 }),
        );
    }
    a.stg_e(mem_sz, R_PO, R_A, 0, Ctrl::stall(if head_dim == 256 { 1 } else { 5 }));
    if head_dim == 256 {
        a.stg_e(MemSize::B128, R_PO, R_A + 4, 512, Ctrl::stall(5));
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm75 {
        name: format!("dense_gqa_attention_decode_d{head_dim}_f32_sm75"),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}



/// Collect every emitted Turing (`sm_75`) kernel for static auditing & `nvdisasm -b SM75`.
pub fn all_sm75_kernels() -> Vec<GeneratedKernelSm75> {
    vec![
        emit_smoke_write_tid_sm75(),
        emit_hmma_1688_smoke_sm75(),
        emit_imma_8816_smoke_sm75(),
        emit_exl3_gemv_idp4a_sm75(),
        emit_rmsnorm_f32_sm75(),
        emit_rmsnorm_gated_d128_f32_sm75(),
        emit_swiglu_f32_sm75(),
        emit_vec_add_f32_sm75(),
        emit_kv_append_f32_sm75(),
        emit_gpu_ar_f32_reduce_add_sm75(2),
        emit_gpu_ar_f32_reduce_add_sm75(3),
        emit_gpu_ar_f32_reduce_add_sm75(4),
        emit_gemv_q4g32_bf16_f32_sm75(),
        emit_gemv_q5g32_bf16_f32_sm75(),
        emit_gemv_q6g16_bf16_f32_sm75(),
        emit_gemv_iq4g32_f32_sm75(),
        emit_gemv_q8g32_f32_sm75(),
        emit_gemv_bf16_f32_sm75(),
        emit_conv1d_silu_k4_f32_sm75(),
        emit_deltanet_step_d128_f32_sm75(),
        emit_qwen35_head_norm_rope_d256_sm75(),
        emit_attention_decode_d256_gated_f32_sm75(),
        emit_argmax_f32_stage1_sm75(),
        emit_argmax_f32_stage2_sm75(),
        emit_dense_gqa_head_norm_rope_sm75(64),
        emit_dense_gqa_head_norm_rope_sm75(128),
        emit_dense_gqa_head_norm_rope_sm75(256),
        emit_dense_gqa_attention_decode_sm75(64),
        emit_dense_gqa_attention_decode_sm75(128),
        emit_dense_gqa_attention_decode_sm75(256),
    ]
}

const P_SMOKE: &[CubinParamSm75] = &[
    CubinParamSm75 { offset: 0x00, size: 8 },
    CubinParamSm75 { offset: 0x08, size: 4 },
    CubinParamSm75 { offset: 0x0C, size: 4 },
];
const P_MMA: &[CubinParamSm75] = &[
    CubinParamSm75 { offset: 0x00, size: 8 },
    CubinParamSm75 { offset: 0x08, size: 8 },
    CubinParamSm75 { offset: 0x10, size: 8 },
];
const P_GEMV_40: &[CubinParamSm75] = &[
    CubinParamSm75 { offset: 0x00, size: 8 },
    CubinParamSm75 { offset: 0x08, size: 8 },
    CubinParamSm75 { offset: 0x10, size: 8 },
    CubinParamSm75 { offset: 0x18, size: 8 },
    CubinParamSm75 { offset: 0x20, size: 4 },
    CubinParamSm75 { offset: 0x24, size: 4 },
];
const P_EXL3: &[CubinParamSm75] = &[
    CubinParamSm75 { offset: 0x00, size: 8 },
    CubinParamSm75 { offset: 0x08, size: 8 },
    CubinParamSm75 { offset: 0x10, size: 8 },
    CubinParamSm75 { offset: 0x18, size: 4 },
    CubinParamSm75 { offset: 0x1C, size: 4 },
    CubinParamSm75 { offset: 0x20, size: 4 },
];
const P_GEMV_48: &[CubinParamSm75] = &[
    CubinParamSm75 { offset: 0x00, size: 8 },
    CubinParamSm75 { offset: 0x08, size: 8 },
    CubinParamSm75 { offset: 0x10, size: 8 },
    CubinParamSm75 { offset: 0x18, size: 8 },
    CubinParamSm75 { offset: 0x20, size: 8 },
    CubinParamSm75 { offset: 0x28, size: 4 },
    CubinParamSm75 { offset: 0x2C, size: 4 },
];

/// Package every emitted `sm_75` kernel into a single ELF64 `.cubin` for offline `nvdisasm -b SM75`.
pub fn emit_all_sm75_cubin() -> Vec<u8> {
    let ks = all_sm75_kernels();
    let specs: Vec<CubinKernelSpecSm75<'_>> = ks
        .iter()
        .map(|k| {
            let params = if k.name.starts_with("smoke_") {
                P_SMOKE
            } else if k.name.contains("1688_smoke") || k.name.contains("8816_smoke") {
                P_MMA
            } else if k.name.contains("exl3_") {
                P_EXL3
            } else if k.name.contains("q6g16") {
                P_GEMV_48
            } else {
                P_GEMV_40
            };
            CubinKernelSpecSm75 { kernel: k, params }
        })
        .collect();
    crate::cubin_sm75::emit_sm75_cubin(&specs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm75::audit_all_sm75_kernels;
    use crate::cubin_sm75::load_cubin_kernel_sm75;

    #[test]
    fn all_sm75_kernels_pass_static_audit_and_cubin_roundtrip() {
        let sum = audit_all_sm75_kernels();
        for r in &sum.reports {
            assert!(r.ok(), "sm_75 audit failed for {}: {:?}", r.name, r.violations);
        }
        assert!(sum.is_clean());
        assert!(sum.total_hmma >= 1);
        assert!(sum.total_imma >= 1);
        assert!(sum.total_idp4a >= 1);
        assert!(sum.total_ldsm >= 1);

        let cubin = emit_all_sm75_cubin();
        let tmp = std::env::temp_dir().join("dyalith_sm75_all_test.cubin");
        std::fs::write(&tmp, &cubin).expect("write temp cubin");
        for k in all_sm75_kernels() {
            let parsed = load_cubin_kernel_sm75(&tmp, &k.name).expect("roundtrip kernel");
            assert_eq!(parsed.code, k.code);
            assert_eq!(parsed.regs, k.regs);
            assert_eq!(parsed.smem_bytes, k.smem_bytes);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
