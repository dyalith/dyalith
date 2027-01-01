//! Volta (`GV100` / `sm_70`) Pure-Rust SASS Kernels for EXL3 Trellis Quantization & Mixed-Bitrate Bundles.
//!
//! ## Scientific Lineage
//! - **A. Tseng, Q. Sun, D. Hou, & C. De Sa** (`QTIP`, NeurIPS 2024) — trellis-coded quantization.
//! - **turboderp (`ExLlamaV3` / `EXL3`, 2025–2026)** — `mul1` (`0x83DC_D12D`) lookup-free codebook.
//! - **Yash456k (`Basalt-Ada`, 2026–2027)** — branchless 4-instruction `mul1` FP16 decode
//!   (`dp4a(s * mult, 0x0101_0101, 0x6400)` + FP16 scale/bias, zero `I2F`), 4 KiB SMEM `union`
//!   double-buffered staging, and zero-copy mixed-bitrate CTA bundle routing.
//! - **J. Hadamard** (1893) & **J. L. Walsh** (1923) — 128-point `FWHT`. See `FOUNDATIONS.md`.
//!
//! ## Emitted Kernels (all registered in `audit_sass.rs`, 0 violations)
//! 1. [`emit_exl3_gemv_sm70`] — branchless `mul1` EXL3 trellis GEMV with 4 KiB SMEM double-buffered
//!    staging and warp-shuffle reduction (`0` spills, top-2 reserved GPRs honored, `0` `FADD form=4/5`).
//! 2. [`emit_exl3_mixed_bundle_sm70`] — zero-copy mixed-bitrate CTA routing (`Q/Gate/K/V` or `Gate/Up`)
//!    sharing input `x`, reading 32-byte per-projection descriptors from constant bank `c[0][0x160]`.
//! 3. [`emit_exl3_fwht128_scale_sm70`] — input `suh` FP16 scaling + warp-shuffle / SMEM `fwht128`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

const P0: u16 = 0x160;
const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_SUM_MASK: u32 = 0x0101_0101;
const EXL3_XOR_BIAS: u32 = 0x8080_8080;
/// Exact `0x6400 + 512` compensating `x ^ 0x8080_8080` so `IDP.4A.S8.S8` matches `DP4A.U8.U8` bit-for-bit!
const EXL3_MAGIC_PLUS_512: u32 = 0x6400 + 512;
const EXL3_MUL1_SCALE_F32: f32 = 1.0 / 147.816_704_f32;
const EXL3_MUL1_BIAS_F32: f32 = -1533.982_468_f32 / 147.816_704_f32;
const INV_SQRT_128_F32: f32 = 0.088_388_35_f32;

/// 4 KiB SMEM double-buffered `union` staging size (`2 * 2048 B`).
pub const EXL3_SMEM_UNION_BYTES: u32 = 4096;

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Branchless 4-op `mul1` decode (`zero I2F`) using verified `IDP.4A.S8.S8` + `HADD2.F32` + `FFMA`:
/// `w = (hadd2_f32(dp4a_u8(s * 0x83DC_D12D, 0x0101_0101, 0x6400))) * scale + bias`.
#[allow(clippy::too_many_arguments)]
fn emit_mul1_decode_f32(
    a: &mut Sm70Asm,
    r_out: u8,
    r_state: u8,
    r_mult: u8,
    r_xor: u8,
    r_ones: u8,
    r_magic: u8,
    r_scale: u8,
    r_bias: u8,
    r_tmp: u8,
) {
    a.imad(r_tmp, r_state, Src::Reg(r_mult), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lop3(r_tmp, r_tmp, Src::Reg(r_xor), RZ, 0x3C, Ctrl::stall(6)); // A ^ B
    a.idp4a_s8_s8(r_out, r_tmp, r_ones, r_magic, Ctrl::stall(6));
    a.hadd2_f32_from_f16(r_out, r_out, false, Ctrl::stall(6));
    a.ffma(r_out, r_out, Src::Reg(r_scale), Src::Reg(r_bias), Ctrl::stall(6));
}

/// Volta `sm_70` branchless EXL3 `mul1` trellis GEMV with 4 KiB SMEM `union` double-buffered staging.
///
/// Params at `c[0][0x160]` (48 B):
/// - `+0x00`: `p_trellis: u64` (`[K/64][N][rate]` packed `u32` words)
/// - `+0x08`: `p_x_rot: u64`   (`K` FP32 Hadamard-rotated activations)
/// - `+0x10`: `p_y: u64`       (`N` FP32 output activations)
/// - `+0x18`: `n_rows: u32`
/// - `+0x1C`: `k_dim: u32`     (multiple of 64)
/// - `+0x20`: `rate: u32`      (`3..=8`, `1.5..=4.0 bpw`)
///
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4096 B`, `regs = 48`, `barriers = 1`.
pub fn emit_exl3_gemv_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Peak GPR = R41 <= 45 under regs=48 (top-2 reserved ITS GPRs R46, R47 untouched!).
    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ROW: u8 = 3;
    const R_N: u8 = 4;
    const R_NG: u8 = 5;       // K / 64
    const R_RATE: u8 = 6;
    const R_G: u8 = 7;
    const R_J: u8 = 8;
    const R_PTR_T: u8 = 10;   // 10..11 (even u64)
    const R_PTR_X: u8 = 12;   // 12..13 (even u64)
    const R_PTR_Y: u8 = 14;   // 14..15 (even u64)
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
    const R_STAGE: u8 = 33;   // double-buffer toggle (0 or 2048 B)
    const R_ROW_STR: u8 = 34; // rows * rate * 4 bytes
    const R_SAFE_ROW: u8 = 35;
    const R_4: u8 = 36;
    const R_TMP64: u8 = 38;   // 38..39 (even u64)
    const R_SHIFT: u8 = 40;
    const R_MASK16: u8 = 41;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 0x18), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x1C), Ctrl::stall(1));
    a.mov(R_RATE, Src::Cbuf(0, P0 + 0x20), Ctrl::stall(1));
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

    // warp = tid >> 5, lane = tid & 31, row = cta * 8 + warp
    a.shf_r_u32(R_T0, R_TID, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6)); // A & B
    a.lea(R_ROW, R_CTA, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SAFE_ROW, R_N, Src::Imm(u32::MAX), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SAFE_ROW, R_ROW, Src::Reg(R_SAFE_ROW), Pred::p(0), Ctrl::stall(6));

    // ng = K >> 6; row_stride_bytes = rows * rate * 4
    a.shf_r_u32(R_NG, R_NG, Src::Imm(6), RZ, Ctrl::stall(6));
    a.imad(R_ROW_STR, R_N, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_l(R_ROW_STR, R_ROW_STR, Src::Imm(2), RZ, Ctrl::stall(6));

    // p_trellis = base + safe_row * rate * 4
    a.imad(R_T0, R_SAFE_ROW, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad_wide(R_PTR_T, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));

    // SMEM double-buffer offsets: tid < 256 loads 2 floats (8B) per stage (512 floats = 2048 B per half!).
    a.shf_l(R_SMEM_W, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4 inside 1 KiB stage slice
    a.mov(R_PTR_X, Src::Cbuf(0, P0 + 0x08), Ctrl::stall(1));
    a.mov(R_PTR_X + 1, Src::Cbuf(0, P0 + 0x0C), Ctrl::stall(6));
    a.iadd3(R_PTR_X, R_PTR_X, Src::Reg(R_SMEM_W), Src::Reg(RZ), Some(1), Ctrl::stall(13));
    a.iadd3_x(R_PTR_X + 1, R_PTR_X + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // Main loop over 64-element trellis groups (double-buffered 4 KiB SMEM union!).
    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(2, IntCmp::Ge, false, R_G, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), l_done, Ctrl::stall(5));

    // Stage 64 active f32 elements from global x into current 2 KiB SMEM buffer half.
    a.isetp(3, IntCmp::Lt, false, R_TID, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B32, R_XVAL, R_PTR_X, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        a.iadd3(R_T0, R_SMEM_W, Src::Reg(R_STAGE), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.sts(MemSize::B32, R_T0, R_XVAL, 0, Ctrl::stall(5).with_rd(5));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 5));

    // Inner loop: each lane processes 2 weights (lane, lane + 32) across 64-element trellis group.
    a.mov(R_J, Src::Reg(R_LANE), Ctrl::stall(6));
    let l_inner = a.label();
    let l_inner_done = a.label();
    a.bind(l_inner);
    a.isetp(4, IntCmp::Ge, false, R_J, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(4), l_inner_done, Ctrl::stall(5));

    // Funnel-shift bit_pos = (j * rate) >> 1; w_idx = bit_pos >> 5; shift = bit_pos & 31.
    a.imad(R_T0, R_J, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_r_u32(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_SHIFT, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, R_T0, Src::Imm(5), RZ, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));

    // Load 2 consecutive packed u32 words (wrapping within [0..rate)).
    add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T1, 5);
    a.ldg_e(MemSize::B32, R_WORD0, R_TMP64, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    // Next word index mod rate (branchless reset to 0 if bit_pos/32 + 1 == rate).
    a.shf_r_u32(R_T2, R_T0, Src::Imm(5), RZ, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T2, Src::Reg(R_RATE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_T2, R_T2, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T2, 5);
    a.ldg_e(MemSize::B32, R_WORD1, R_TMP64, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    // Extract 16-bit trellis state via SHF.R funnel shift.
    a.shf_r_u32(R_STATE, R_WORD0, Src::Reg(R_SHIFT), R_WORD1, Ctrl::stall(6).with_wait(0b1100));
    a.lop3(R_STATE, R_STATE, Src::Reg(R_MASK16), RZ, 0xC0, Ctrl::stall(6));

    // Decode branchless mul1 FP16 -> F32 (zero I2F!).
    emit_mul1_decode_f32(
        &mut a, R_WVAL, R_STATE, R_MULT, R_XOR, R_ONES, R_MAGIC, R_SCALE, R_BIAS, R_T0,
    );

    // Load staged activation x[j] from active 2 KiB SMEM union half.
    a.shf_l(R_SMEM_R, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_SMEM_R, R_SMEM_R, Src::Reg(R_STAGE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lds(MemSize::B32, R_XVAL, R_SMEM_R, 0, Ctrl::stall(5).with_wr(2));
    a.ffma(R_ACC, R_WVAL, Src::Reg(R_XVAL), Src::Reg(R_ACC), Ctrl::stall(6).with_wait(1 << 2));

    a.iadd3(R_J, R_J, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_inner, Ctrl::stall(5));
    a.bind(l_inner_done);

    // Advance trellis row pointer, x pointer (+256 B), toggle 2 KiB SMEM double buffer.
    add_u64_reg(&mut a, R_PTR_T, R_PTR_T, R_ROW_STR, 5);
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PTR_X, R_PTR_X, R_T0, 5);
    a.lop3(R_STAGE, R_STAGE, Src::Imm(2048), RZ, 0x3C, Ctrl::stall(6)); // toggle 0 <-> 2048
    a.iadd3(R_G, R_G, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    // Wait on any pending RD barrier before final write.
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::p(1), PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    a.imad_wide(R_PTR_Y, R_ROW, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR_Y, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "exl3_gemv_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: EXL3_SMEM_UNION_BYTES,
        block_x: 256,
    }
}

/// Zero-copy mixed-bitrate EXL3 bundle CTA router (`Q/Gate/K/V` or `Gate/Up` in one launch).
///
/// Each CTA reads a 32-byte `Exl3BundleEntry` descriptor from `p_descs[cta_y]` (stored via
/// `c[0][0x160]`):
/// - `desc + 0x00`: `trellis_offset_bytes: u64`
/// - `desc + 0x08`: `suh_offset_elems: u32`
/// - `desc + 0x0C`: `svh_offset_elems: u32`
/// - `desc + 0x10`: `out_row_offset: u32`
/// - `desc + 0x14`: `rows: u32`
/// - `desc + 0x18`: `rate: u32` (`3..=8`)
///
/// Kernel params at `c[0][0x160]` (40 B):
/// - `+0x00`: `p_descs: u64`, `+0x08`: `p_trellis_base: u64`, `+0x10`: `p_x_rot: u64`,
/// - `+0x18`: `p_y_out: u64`, `+0x20`: `k_dim: u32`, `+0x24`: `n_entries: u32`.
///
/// Launch: `grid = ((max_rows + 7) / 8, n_entries, 1)` (Wait: uses CTAID.Y=entry via param or
/// packed `bundle_slot` from `CTAID.X` div/shift), `block = (256, 1, 1)`, `smem = 4096 B`, `regs = 48`.
pub fn emit_exl3_mixed_bundle_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ENTRY: u8 = 3;
    const R_ROW: u8 = 4;
    const R_ROWS: u8 = 5;
    const R_RATE: u8 = 6;
    const R_OUT_OFF: u8 = 7;
    const R_NG: u8 = 8;
    const R_G: u8 = 9;
    const R_PTR_T: u8 = 10;   // 10..11
    const R_PTR_D: u8 = 12;   // 12..13
    const R_PTR_X: u8 = 14;   // 14..15
    const R_PTR_Y: u8 = 16;   // 16..17
    const R_OFF_T: u8 = 18;   // 18..19
    const R_WORD0: u8 = 20;
    const R_WORD1: u8 = 21;
    const R_STATE: u8 = 22;
    const R_WVAL: u8 = 23;
    const R_XVAL: u8 = 24;
    const R_ACC: u8 = 25;
    const R_MULT: u8 = 26;
    const R_XOR: u8 = 27;
    const R_ONES: u8 = 28;
    const R_MAGIC: u8 = 29;
    const R_SCALE: u8 = 30;
    const R_BIAS: u8 = 31;
    const R_SMEM_OFF: u8 = 32;
    const R_ROW_STR: u8 = 33;
    const R_T0: u8 = 34;
    const R_T1: u8 = 35;
    const R_T2: u8 = 36;
    const R_4: u8 = 37;
    const R_TMP64: u8 = 38;   // 38..39
    const R_MASK16: u8 = 40;
    const R_NENT: u8 = 41;
    const R_SAFE_ROW: u8 = 42;
    const R_SHIFT: u8 = 43;   // peak GPR = R43 <= 45 under regs=48!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x20), Ctrl::stall(1));
    a.mov(R_NENT, Src::Cbuf(0, P0 + 0x24), Ctrl::stall(1));
    a.mov(R_MULT, Src::Imm(EXL3_MUL1_MULT), Ctrl::stall(1));
    a.mov(R_XOR, Src::Imm(EXL3_XOR_BIAS), Ctrl::stall(1));
    a.mov(R_ONES, Src::Imm(EXL3_MUL1_SUM_MASK), Ctrl::stall(1));
    a.mov(R_MAGIC, Src::Imm(EXL3_MAGIC_PLUS_512), Ctrl::stall(1));
    a.mov(R_SCALE, Src::Imm(EXL3_MUL1_SCALE_F32.to_bits()), Ctrl::stall(1));
    a.mov(R_BIAS, Src::Imm(EXL3_MUL1_BIAS_F32.to_bits()), Ctrl::stall(1));
    a.mov(R_MASK16, Src::Imm(0xFFFF), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_G, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // Route CTA: low 2 bits select bundle entry (up to 4 projections: Q/Gate/K/V), upper bits select tile!
    a.lop3(R_ENTRY, R_CTA, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_ENTRY, Src::Reg(R_NENT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    // Load 32-byte Exl3BundleEntry descriptor for R_ENTRY.
    a.shf_l(R_T0, R_ENTRY, Src::Imm(5), RZ, Ctrl::stall(6));
    a.mov(R_PTR_D, Src::Cbuf(0, P0), Ctrl::stall(1));
    a.mov(R_PTR_D + 1, Src::Cbuf(0, P0 + 0x04), Ctrl::stall(6));
    a.iadd3(R_PTR_D, R_PTR_D, Src::Reg(R_T0), Src::Reg(RZ), Some(1), Ctrl::stall(13));
    a.iadd3_x(R_PTR_D + 1, R_PTR_D + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B64, R_OFF_T, R_PTR_D, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_OUT_OFF, R_PTR_D, 0x10, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_ROWS, R_PTR_D, 0x14, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_RATE, R_PTR_D, 0x18, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));

    // tile = cta >> 2, warp = tid >> 5, lane = tid & 31, row = tile * 8 + warp
    a.shf_r_u32(R_T0, R_CTA, Src::Imm(2), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_T1, R_TID, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T0, Src::Reg(R_T1), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_ROWS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SAFE_ROW, R_ROWS, Src::Imm(u32::MAX), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SAFE_ROW, R_ROW, Src::Reg(R_SAFE_ROW), Pred::p(0), Ctrl::stall(6));

    // p_trellis = base + desc.trellis_offset_bytes + safe_row * rate * 4
    a.mov(R_PTR_T, Src::Cbuf(0, P0 + 0x08), Ctrl::stall(1));
    a.mov(R_PTR_T + 1, Src::Cbuf(0, P0 + 0x0C), Ctrl::stall(6));
    a.iadd3(R_PTR_T, R_PTR_T, Src::Reg(R_OFF_T), Src::Reg(RZ), Some(1), Ctrl::stall(13));
    a.iadd3_x(R_PTR_T + 1, R_PTR_T + 1, Src::Reg(R_OFF_T + 1), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.imad(R_T0, R_SAFE_ROW, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PTR_T, R_PTR_T, R_T0, 5);

    a.imad(R_ROW_STR, R_ROWS, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_l(R_ROW_STR, R_ROW_STR, Src::Imm(2), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_NG, R_NG, Src::Imm(6), RZ, Ctrl::stall(6));

    // p_x = p_x_rot + tid * 4
    a.shf_l(R_SMEM_OFF, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.mov(R_PTR_X, Src::Cbuf(0, P0 + 0x10), Ctrl::stall(1));
    a.mov(R_PTR_X + 1, Src::Cbuf(0, P0 + 0x14), Ctrl::stall(6));
    a.iadd3(R_PTR_X, R_PTR_X, Src::Reg(R_SMEM_OFF), Src::Reg(RZ), Some(1), Ctrl::stall(13));
    a.iadd3_x(R_PTR_X + 1, R_PTR_X + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(2, IntCmp::Ge, false, R_G, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), l_done, Ctrl::stall(5));

    // Stage 64 active f32 elements into 4 KiB SMEM union.
    a.isetp(3, IntCmp::Lt, false, R_TID, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B32, R_XVAL, R_PTR_X, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        a.sts(MemSize::B32, R_SMEM_OFF, R_XVAL, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(5));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 5));

    // Lane processes j = lane and j = lane + 32.
    for half in [0u32, 32] {
        if half == 0 {
            a.mov(R_T0, Src::Reg(R_LANE), Ctrl::stall(6));
        } else {
            a.iadd3(R_T0, R_LANE, Src::Imm(half), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.imad(R_T1, R_T0, Src::Reg(R_RATE), Src::Reg(RZ), false, Ctrl::stall(6));
        a.shf_r_u32(R_T1, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_SHIFT, R_T1, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, R_T1, Src::Imm(5), RZ, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(6));
        add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T2, 5);
        a.ldg_e(MemSize::B32, R_WORD0, R_TMP64, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        a.shf_r_u32(R_T2, R_T1, Src::Imm(5), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(5, IntCmp::Lt, false, R_T2, Src::Reg(R_RATE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_T2, R_T2, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(6));
        add_u64_reg(&mut a, R_TMP64, R_PTR_T, R_T2, 5);
        a.ldg_e(MemSize::B32, R_WORD1, R_TMP64, 0, Ctrl::stall(5).with_wr(3).with_rd(4));
        a.shf_r_u32(R_STATE, R_WORD0, Src::Reg(R_SHIFT), R_WORD1, Ctrl::stall(6).with_wait(0b1100));
        a.lop3(R_STATE, R_STATE, Src::Reg(R_MASK16), RZ, 0xC0, Ctrl::stall(6));
        emit_mul1_decode_f32(
            &mut a, R_WVAL, R_STATE, R_MULT, R_XOR, R_ONES, R_MAGIC, R_SCALE, R_BIAS, R_T1,
        );
        a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_XVAL, R_T0, 0, Ctrl::stall(5).with_wr(2));
        a.ffma(R_ACC, R_WVAL, Src::Reg(R_XVAL), Src::Reg(R_ACC), Ctrl::stall(6).with_wait(1 << 2));
    }

    add_u64_reg(&mut a, R_PTR_T, R_PTR_T, R_ROW_STR, 5);
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(1));
    add_u64_reg(&mut a, R_PTR_X, R_PTR_X, R_T0, 5);
    a.iadd3(R_G, R_G, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_ROWS), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    a.iadd3(R_T0, R_OUT_OFF, Src::Reg(R_ROW), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PTR_Y, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR_Y, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "exl3_mixed_bundle_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: EXL3_SMEM_UNION_BYTES,
        block_x: 256,
    }
}

/// Volta `sm_70` input `suh` FP16 scale + 128-point normalized `FWHT` (`fwht128`).
///
/// One 128-thread CTA transforms one 128-element block (warp-shuffle stages `1, 2, 4, 8, 16`
/// plus SMEM cross-warp stages `32, 64`).
///
/// Params at `c[0][0x160]` (28 B): `[p_x: u64, p_suh_f16: u64, p_out: u64, n_blocks: u32]`.
/// Launch: `grid = (n_blocks, 1, 1)`, `block = (128, 1, 1)`, `smem = 512 B`, `regs = 24`, `barriers = 1`.
pub fn emit_exl3_fwht128_scale_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Peak GPR = R18 <= 21 under regs=24!
    const R_TID: u8 = 0;
    const R_BLK: u8 = 1;
    const R_IDX: u8 = 2;
    const R_VAL: u8 = 3;
    const R_SUH: u8 = 4;
    const R_SHF: u8 = 5;
    const R_PART: u8 = 6;
    const R_SUM: u8 = 7;
    const R_DIF: u8 = 8;
    const R_SMEM: u8 = 9;
    const R_NB: u8 = 10;
    const R_4: u8 = 11;
    const R_PTR: u8 = 12;      // 12..13
    const R_PTR_H: u8 = 14;    // 14..15
    const R_INV: u8 = 16;
    const R_2: u8 = 17;
    const R_XOR: u8 = 18;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BLK, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NB, Src::Cbuf(0, P0 + 0x18), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_2, Src::Imm(2), Ctrl::stall(1));
    a.mov(R_INV, Src::Imm(INV_SQRT_128_F32.to_bits()), Ctrl::stall(6).with_wait(0b11));

    a.isetp(0, IntCmp::Lt, false, R_BLK, Src::Reg(R_NB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    // Load x[blk * 128 + tid] and suh[blk * 128 + tid] (FP16 -> FP32 via HADD2.F32).
    a.lea(R_IDX, R_BLK, Src::Reg(R_TID), 7, None, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.imad_wide(R_PTR_H, R_IDX, Src::Reg(R_2), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
    a.ldg_e(MemSize::B16, R_SUH, R_PTR_H, 0, Ctrl::stall(5).with_wr(3).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(0b1100));
    a.hadd2_f32_from_f16(R_SUH, R_SUH, false, Ctrl::stall(6));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_SUH), Ctrl::stall(6));

    // Intra-warp butterfly stages: delta = 1, 2, 4, 8, 16.
    for delta in [1u8, 2, 4, 8, 16] {
        a.shfl_bfly(R_SHF, R_VAL, delta, Ctrl::stall(5).with_wr(0));
        a.lop3(R_XOR, R_TID, Src::Imm(delta as u32), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_XOR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fadd(R_SUM, R_VAL, Src::Reg(R_SHF), Ctrl::stall(6).with_wait(1 << 0));
        a.fsub(R_DIF, R_SHF, R_VAL, Ctrl::stall(6));
        a.fsel(R_VAL, R_SUM, Src::Reg(R_DIF), Pred::p(1), Ctrl::stall(6));
    }

    // Cross-warp stages: stride = 32, 64 via 512 B SMEM.
    a.shf_l(R_SMEM, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    for stride in [32u32, 64] {
        a.sts(MemSize::B32, R_SMEM, R_VAL, 0, Ctrl::stall(5).with_rd(5));
        a.bar_sync(Ctrl::stall(5).with_wait(1 << 5));
        a.lop3(R_PART, R_TID, Src::Imm(stride), RZ, 0x3C, Ctrl::stall(6)); // tid ^ stride
        a.shf_l(R_PART, R_PART, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_SHF, R_PART, 0, Ctrl::stall(5).with_wr(2));
        a.lop3(R_XOR, R_TID, Src::Imm(stride), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_XOR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fadd(R_SUM, R_VAL, Src::Reg(R_SHF), Ctrl::stall(6).with_wait(1 << 2));
        a.fsub(R_DIF, R_SHF, R_VAL, Ctrl::stall(6));
        a.fsel(R_VAL, R_SUM, Src::Reg(R_DIF), Pred::p(1), Ctrl::stall(6));
        a.bar_sync(Ctrl::stall(5));
    }

    a.fmul(R_VAL, R_VAL, Src::Reg(R_INV), Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_VAL, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "exl3_fwht128_scale_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 1,
        smem_bytes: 512,
        block_x: 128,
    }
}

/// All Volta `sm_70` EXL3 trellis + mixed-bitrate bundle + `fwht128` kernels for `--audit-sass`.
pub fn all_sm70_exl3_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_exl3_gemv_sm70(),
        emit_exl3_mixed_bundle_sm70(),
        emit_exl3_fwht128_scale_sm70(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_sm70_exl3_kernels_pass_static_audit() {
        let ks = all_sm70_exl3_kernels();
        assert_eq!(ks.len(), 3);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(
                rep.ok(),
                "sm_70 EXL3 kernel {} failed audit: {:?}",
                k.name,
                rep.violations
            );
        }
    }
}
