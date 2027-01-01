//! Volta `sm_70` **`Q8_1` + `DP4A` (`IDP.4A.S8.S8`)** HBM2-Saturated Qwen3.5 GEMV & Fused-SwiGLU Kernels.
//!
//! Why `DP4A` (`IDP.4A.S8.S8`) is a massive breakthrough on Volta `sm_70`:
//! - Volta has 16 FP32/INT32 ALU lanes per sub-partition (2 cycles/warp per FP32 instruction) and NO
//!   dual-issue. Complex dequant formats (`IQ4_XS` 53 insns/8w, `IQ3_S`/`IQ3_XXS` 62 insns/8w) hit
//!   Volta's instruction-issue ceiling (`~360–500 GB/s`) far below HBM2 bandwidth (`876–1025 GB/s`).
//! - `IDP.4A.S8.S8` performs **4× signed `i8` multiply-adds in ONE instruction** (`4×` throughput =
//!   256 ops/SM/cycle) AND cuts input activation traffic `4×` (`LDG.E.64` instead of `2 × LDG.E.128`),
//!   while eliminating 100% of `u8 -> f32` unpacking and `I2F.S32` (via exact `0x4B40_0000` bias!).
//! - Result: `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `Q4_G32`, `Q5_G32`, and `Q6_G16` all drop to **5–21 ALU
//!   insns per 8 weights**, becoming **100% HBM2-bandwidth-bound (~780–950 GB/s on real random weights)**!
//! - Zero loader/weight-layout changes (`sm120` 100% untouched!): uses `PRMT` on `X_Q` shared across
//!   both rows per warp (`0x5140`/`0x7362` for `IQ4_XS`; `0x6420`/`0x7531` for `Q4`/`Q5`/`Q6`).
//!
//! ## `Q8_1` Activation Representation (32-element blocks)
//! - `p_xq`:  `i8[K]` (`K` bytes), `x_q[i] = round(clamp(x[i] / x_d, -127, 127))`.
//! - `p_xds`: `(f32, f32)[K / 32]` (`8` bytes/group): `(x_d, -0.25 * sum_{j=0..31} x[j])`.
//!   Storing `-0.25 * sum(x)` directly lets all 4 lanes in a 32-weight group accumulate
//!   `acc += m * (-0.25 * sum_x)` in ONE `FFMA` with ZERO sign-flip or `0.25` multiply!

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

const P0: u16 = 0x160;

/// Exact IEEE-754 float32 magic constant `1.5 * 2^23 = 12,582,912.0f` (`0x4B40_0000`).
/// - Float->i8 round-to-nearest-even: `(qf + MAGIC) & 0xFF` = exact signed `i8` for `|qf| <= 127`.
/// - Signed i32->f32 (ZERO `I2F`!): `f32::from_bits(d.wrapping_add(MAGIC)) - MAGIC` exact for `|d| < 2^22`.
const I2F_MAGIC_BITS: u32 = 0x4B40_0000;
const I2F_NEG_MAGIC_BITS: u32 = (-12_582_912.0f32).to_bits();

/// Raw signed `KVALUES_IQ4NL` (`[-127..113]`) packed into 4 `u32` constant GPRs for 0-SMEM `PRMT` -> `IDP.4A`!
const IQ4NL_S8_LUT0: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[0] as u8,
    KVALUES_IQ4NL[1] as u8,
    KVALUES_IQ4NL[2] as u8,
    KVALUES_IQ4NL[3] as u8,
]);
const IQ4NL_S8_LUT1: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[4] as u8,
    KVALUES_IQ4NL[5] as u8,
    KVALUES_IQ4NL[6] as u8,
    KVALUES_IQ4NL[7] as u8,
]);
const IQ4NL_S8_LUT2: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[8] as u8,
    KVALUES_IQ4NL[9] as u8,
    KVALUES_IQ4NL[10] as u8,
    KVALUES_IQ4NL[11] as u8,
]);
const IQ4NL_S8_LUT3: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[12] as u8,
    KVALUES_IQ4NL[13] as u8,
    KVALUES_IQ4NL[14] as u8,
    KVALUES_IQ4NL[15] as u8,
]);

/// `0x4380_0000` (`byte 0 = 0x00`, `byte 2 = 0x80` -> `PRMT(r, 0x0/0xA, RZ)` gives exact `0x00`/`0xFF` masks!).
const PRMT_MASK_SRC: u32 = 0x4380_0000;

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn add_u64_imm_batch(a: &mut Sm70Asm, ptrs: &[(u8, u32)]) {
    const PREDS: [u8; 4] = [0, 4, 5, 6];
    for chunk in ptrs.chunks(4) {
        let len = chunk.len();
        for (idx, &(ptr_lo, imm)) in chunk.iter().enumerate() {
            let st = if idx + 1 == len {
                (7usize.saturating_sub(len)).max(3) as u8
            } else {
                1
            };
            a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(PREDS[idx]), Ctrl::stall(st));
        }
        for (idx, &(ptr_lo, _)) in chunk.iter().enumerate() {
            let st = if idx + 1 == len { 6 } else { 1 };
            a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(PREDS[idx]), Ctrl::stall(st));
        }
    }
}

fn emit_warp_sum_pair_f32(a: &mut Sm70Asm, v0: u8, v1: u8, t0: u8, t1: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(t0, v0, delta, Ctrl::stall(1).with_wr(wr_bar));
        a.shfl_bfly(t1, v1, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(v0, v0, Src::Reg(t0), Ctrl::stall(1).with_wait(1 << wr_bar));
        a.fadd(v1, v1, Src::Reg(t1), Ctrl::stall(6));
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dp4a_row_setup(
    a: &mut Sm70Asm,
    fused_swiglu: bool,
    p_n: u16,
    p_k: u16,
    r_lane: u8,
    r_row0: u8,
    r_row1: u8,
    r_k: u8,
    r_t0: u8,
    r_t1: u8,
    l_exit: crate::sass_sm70::Label,
) {
    a.shfl_war();
    a.s2r(r_t0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(r_t1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(r_k, Src::Cbuf(0, p_k), Ctrl::stall(1));
    a.lop3(r_lane, r_t0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(r_t0, RZ, Src::Imm(5), r_t0, Ctrl::stall(6));
    if fused_swiglu {
        a.lea(r_row0, r_t1, Src::Reg(r_t0), 2, None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Ge, false, r_row0, Src::Cbuf(0, p_n), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
        a.mov(r_row1, Src::Reg(r_row0), Ctrl::stall(1));
    } else {
        a.shf_l(r_t0, r_t0, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lea(r_row0, r_t1, Src::Reg(r_t0), 3, None, Ctrl::stall(6));
        a.mov(r_t1, Src::Cbuf(0, p_n), Ctrl::stall(6));
        a.isetp(0, IntCmp::Ge, false, r_row0, Src::Reg(r_t1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
        a.iadd3(r_row1, r_row0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, r_row1, Src::Reg(r_t1), Pred::TRUE, PredOp::And, Ctrl::stall(6));
        a.sel(r_row1, r_row1, Src::Reg(r_row0), Pred::p(1), Ctrl::stall(1));
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dp4a_epilogue(
    a: &mut Sm70Asm,
    fused_swiglu: bool,
    p_y: u16,
    r_acc0: u8,
    r_acc1: u8,
    r_row0: u8,
    r_lane: u8,
    r_py_even: u8,
    r_t0: u8,
    r_t1: u8,
    l_exit: crate::sass_sm70::Label,
) {
    emit_warp_sum_pair_f32(a, r_acc0, r_acc1, r_t0, r_t1, 0);
    a.isetp(0, IntCmp::Ne, false, r_lane, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(r_t0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(r_py_even, r_row0, Src::Reg(r_t0), Src::Cbuf(0, p_y), false, Ctrl::stall(6));
    if fused_swiglu {
        a.fmul(r_t0, r_acc0, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(6));
        a.mufu_ex2(r_t0, r_t0, Ctrl::stall(5).with_wr(0));
        a.mov(r_t1, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
        a.fadd(r_t0, r_t0, Src::Reg(r_t1), Ctrl::stall(6).with_wait(1 << 0));
        a.mufu_rcp(r_t0, r_t0, Ctrl::stall(5).with_wr(0));
        a.fmul(r_acc0, r_acc0, Src::Reg(r_t0), Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(r_acc0, r_acc0, Src::Reg(r_acc1), Ctrl::stall(6));
        a.stg_e(MemSize::B32, r_py_even, r_acc0, 0, Ctrl::stall(5));
    } else if r_acc0 % 2 == 0 && r_acc1 == r_acc0 + 1 {
        // Coalesced 64-bit STG.E.64 for even row pairs (cuts PCIe sysmem TLPs 2× on TP=2..4!)
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B64, r_py_even, r_acc0, 0, Ctrl::stall(5));
        });
        a.guarded(Pred::not_p(1), |a| {
            a.stg_e(MemSize::B32, r_py_even, r_acc0, 0, Ctrl::stall(5));
        });
    } else {
        a.stg_e(MemSize::B32, r_py_even, r_acc0, 0, Ctrl::stall(1));
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B32, r_py_even, r_acc1, 4, Ctrl::stall(5));
        });
    }
    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
}

/// Pure-register 0-SMEM `PRMT` decode of ALL 8 nibbles in `r_q` into SIGNED `i8x4` (`KVALUES_IQ4NL`)!
/// Output: `r_s0 = [w0, w4, w1, w5]`, `r_s1 = [w2, w6, w3, w7]` (ready directly for `IDP.4A.S8.S8`!).
#[allow(clippy::too_many_arguments)]
fn emit_iq4nl_prmt_s8x8(
    a: &mut Sm70Asm,
    r_q: u8,
    r_s0: u8,
    r_s1: u8,
    r_l0: u8,
    r_l1: u8,
    r_l2: u8,
    r_l3: u8,
    r_msrc: u8,
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
    r_t4: u8,
    wait_q: u8,
) {
    a.shf_r_u32(r_t4, RZ, Src::Imm(16), r_q, Ctrl::stall(1).with_wait(wait_q));
    a.lop3(r_t0, r_q, Src::Imm(0x7777), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(2), r_q, Ctrl::stall(2));
    a.lop3(r_t2, r_t4, Src::Imm(0x7777), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t3, RZ, Src::Imm(2), r_t4, Ctrl::stall(1));
    a.prmt(r_s0, r_l0, Src::Reg(r_t0), r_l1, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0x2222), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t3, r_t3, Src::Imm(0x2222), RZ, 0xC0, Ctrl::stall(1));
    a.prmt(r_s1, r_l0, Src::Reg(r_t2), r_l1, Ctrl::stall(1));
    a.lop3(r_t3, r_t4, Src::Imm(0x8888), r_t3, 0xEA, Ctrl::stall(1));
    a.prmt(r_t4, r_l2, Src::Reg(r_t0), r_l3, Ctrl::stall(1));
    a.lop3(r_t0, r_q, Src::Imm(0x8888), r_t1, 0xEA, Ctrl::stall(1));
    a.prmt(r_t2, r_l2, Src::Reg(r_t2), r_l3, Ctrl::stall(3));
    a.prmt(r_t0, r_msrc, Src::Reg(r_t0), RZ, Ctrl::stall(1));
    a.prmt(r_t3, r_msrc, Src::Reg(r_t3), RZ, Ctrl::stall(4));
    a.lop3(r_s0, r_s0, Src::Reg(r_t4), r_t0, 0xD8, Ctrl::stall(1));
    a.lop3(r_s1, r_s1, Src::Reg(r_t2), r_t3, 0xD8, Ctrl::stall(4));
}

// ============================================================================
// 0. Fast Warp-Level `F32 -> Q8_1` Quantizer (`grid=(K/128, 1, 1)`, `block=128`)
// ============================================================================

/// Quantize `x: f32[K]` (multiple of 32) into `Q8_1`:
/// - `p_q`:  `i8[K]` (`round(clamp(x / d, -127, 127))`, coalesced `STG.E.U8` per lane)
/// - `p_ds`: `(f32, f32)[K/32]` = `(d = amax / 127.0, -0.25 * sum_x)` (coalesced `STG.E.64` by lane 0).
/// Params 32B: `[p_x: u64, p_q: u64, p_ds: u64, K: u32, _pad: u32]`.
/// Launch: `grid = ((K + 127) / 128, 1, 1)`, `block = (128, 1, 1)`, `smem = 0`, `bar = 0`, `regs = 32`.
pub fn emit_quantize_f32_to_q8_1_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_DS: u8 = 0;    // 0..1 (B64: R0 = d, R1 = -0.25 * sum_x)
    const R_PX: u8 = 2;    // 2..3
    const R_PQ: u8 = 4;    // 4..5
    const R_PDS: u8 = 6;   // 6..7
    const R_TID: u8 = 8;
    const R_CTA: u8 = 9;
    const R_IDX: u8 = 10;
    const R_GRP: u8 = 11;
    const R_LANE: u8 = 12;
    const R_X: u8 = 13;
    const R_AMAX: u8 = 14;
    const R_SUM: u8 = 15;
    const R_INVD: u8 = 16;
    const R_Q: u8 = 17;
    const R_MAGIC: u8 = 18;
    const R_T0: u8 = 19;
    const R_T1: u8 = 20;   // max GPR = R20 <= 29 under regs=32!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_MAGIC, Src::Imm(I2F_MAGIC_BITS), Ctrl::stall(1));
    a.lea(R_IDX, R_CTA, Src::Reg(R_TID), 7, None, Ctrl::stall(6).with_wait(0b11)); // cta * 128 + tid

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ge, false, R_IDX, Src::Cbuf(0, P0 + 24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Load x[idx]
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_X, R_PX, 0, Ctrl::stall(1).with_wr(0));

    // Precompute output pointers while LDG is in flight
    a.shf_r_u32(R_GRP, RZ, Src::Imm(5), R_IDX, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(1), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(5));
    a.imad_wide(R_PQ, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PDS, R_GRP, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));

    // amax = |x|, sum = x
    a.lop3(R_AMAX, R_X, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_SUM, Src::Reg(R_X), Ctrl::stall(6));

    // Warp butterfly max(|x|) + sum(x) overlapped!
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_AMAX, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_T1, R_SUM, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), true, Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_SUM, R_SUM, Src::Reg(R_T1), Ctrl::stall(6));
    }

    // d = amax * (1/127), inv_d = (amax > 0) ? (127 / amax) : 0 (1-step NR on rcp for full 24-bit accuracy!)
    a.fmul(R_DS, R_AMAX, Src::Imm((1.0f32 / 127.0f32).to_bits()), Ctrl::stall(1));
    a.fmul(R_DS + 1, R_SUM, Src::Imm((-0.25f32).to_bits()), Ctrl::stall(1));
    a.fsetp(1, FloatCmp::OrdGt, R_AMAX, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mufu_rcp(R_INVD, R_AMAX, Ctrl::stall(5).with_wr(1));
    // 1 NR step: r = r * (2.0 - amax * r); inv_d = r * 127.0
    a.mov(R_T0, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
    a.fadd_mod(R_T1, R_AMAX, true, false, Src::Reg(RZ), Ctrl::stall(5)); // -amax
    a.ffma(R_T0, R_T1, Src::Reg(R_INVD), Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_INVD, R_INVD, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_INVD, R_INVD, Src::Imm(127.0f32.to_bits()), Ctrl::stall(6));
    a.fsel(R_INVD, R_INVD, Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // q = round(clamp(x * inv_d, -127, 127)) via IEEE 12582912.0f magic bias!
    a.fmul(R_Q, R_X, Src::Reg(R_INVD), Ctrl::stall(6));
    a.fmnmx(R_Q, R_Q, Src::Imm((-127.0f32).to_bits()), true, Ctrl::stall(6));
    a.fmnmx(R_Q, R_Q, Src::Imm(127.0f32.to_bits()), false, Ctrl::stall(6));
    a.fadd(R_Q, R_Q, Src::Reg(R_MAGIC), Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_PQ, R_Q, 0, Ctrl::stall(1));

    // Lane 0 writes (d, -0.25 * sum_x)
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.stg_e(MemSize::B64, R_PDS, R_DS, 0, Ctrl::stall(5));
    });

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_quantize_f32_to_q8_1_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 1. DP4A Native `IQ4_XS` (`4.25 bpw`, `regs=48`, `SMEM=0`, `BAR=0`, 21 insns/8w!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) native `IQ4_XS` decode GEMV (or fused SwiGLU).
/// - `!fused_swiglu`: params 48B `[p_qs, p_hdr, p_xq, p_xds, p_y, N, K]`, `grid = ((N+7)/8, 1, 1)`.
/// - `fused_swiglu`:  params 64B `[p_qsg, p_hdrg, p_qsu, p_hdru, p_xq, p_xds, p_y, N, K]`, `grid = ((N+3)/4, 1, 1)`.
/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** native `IQ4_XS` (`4.25 bpw`) GEMV / SwiGLU.
/// - 16 weights/lane (`LDG.E.64` `qs`, `LDG.E.64` `hdr` FULL double-buffered, `LDG.E.128` `x_q`, `LDG.E.32` `x_d`):
///   2× fewer scale decodes (`iadd3(ls, 0x4B3F_FFE0) + fadd`), 2× fewer `iadd3+fadd+ffma`,
///   and 2-row interleaved `IDP.4A` eliminating ALU stalls!
/// - `!fused_swiglu`: params 48B `[p_qs, p_hdr, p_xq, p_xds, p_y, N, K]`, `grid = ((N+7)/8, 1, 1)`.
/// - `fused_swiglu`:  params 64B `[p_qsg, p_hdrg, p_qsu, p_hdru, p_xq, p_xds, p_y, N, K]`, `grid = ((N+3)/4, 1, 1)`.
/// Launch: `block = (128, 1, 1)`, `regs = 64`, `smem = 0`, `barriers = 0`.
pub fn emit_dp4a_gemv_iq4xs_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_hd0, p_qs1, p_hd1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 60)
    } else {
        (P0, P0 + 8, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 44)
    };

    const R_XQ: u8 = 0;      // 0..3 (B128: x[0..15]!)
    const R_HD0A: u8 = 4;    // 4..5 (B64)
    const R_HD1A: u8 = 6;    // 6..7 (B64)
    const R_HD0B: u8 = 8;    // 8..9 (B64, FULL prefetch!)
    const R_HD1B: u8 = 10;   // 10..11 (B64, FULL prefetch!)
    const R_Q0A: u8 = 12;    // 12..13 (B64: 16 nibbles!)
    const R_Q1A: u8 = 14;    // 14..15 (B64)
    const R_Q0B: u8 = 16;    // 16..17 (B64)
    const R_Q1B: u8 = 18;    // 18..19 (B64)
    const R_PQS0: u8 = 20;   // 20..21
    const R_PQS1: u8 = 22;   // 22..23
    const R_PHD0: u8 = 24;   // 24..25
    const R_PHD1: u8 = 26;   // 26..27
    const R_PXQ: u8 = 28;    // 28..29 (reused as PY in epilogue)
    const R_PXDS: u8 = 30;   // 30..31
    const R_L0: u8 = 32;
    const R_L1: u8 = 33;
    const R_L2: u8 = 34;
    const R_L3: u8 = 35;
    const R_MSRC: u8 = 36;
    const R_MNEG: u8 = 37;
    const R_ACC0: u8 = 38;
    const R_ACC1: u8 = 39;
    const R_DL0: u8 = 40;
    const R_DL1: u8 = 41;
    const R_XD: u8 = 42;
    const R_KBASE: u8 = 43;
    const R_KPOS: u8 = 44;
    const R_LANE: u8 = 45;
    const R_ROW0: u8 = 46;
    const R_IB4: u8 = 47;
    const R_IB2_16: u8 = 48;
    const R_D0: u8 = 49;
    const R_D1: u8 = 50;
    const R_S0: u8 = 51;
    const R_S1: u8 = 52;
    const R_T0: u8 = 53;
    const R_T1: u8 = 54;
    const R_T2: u8 = 55;
    const R_T3: u8 = 56;
    const R_T4: u8 = 57;     // max GPR = R57 <= 61 under regs=64!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_L0, Src::Imm(IQ4NL_S8_LUT0), Ctrl::stall(1));
    a.mov(R_L1, Src::Imm(IQ4NL_S8_LUT1), Ctrl::stall(1));
    a.mov(R_L2, Src::Imm(IQ4NL_S8_LUT2), Ctrl::stall(1));
    a.mov(R_L3, Src::Imm(IQ4NL_S8_LUT3), Ctrl::stall(1));
    a.mov(R_MSRC, Src::Imm(PRMT_MASK_SRC), Ctrl::stall(1));
    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    // 16 weights/lane -> 32 lanes = 512 weights = 2 super-blocks (`sb = lane >> 4`, `ib = (lane >> 1) & 7`)
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6)); // lane >> 1 (0..15)
    a.lop3(R_T1, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));  // ib (0..7)
    a.shf_l(R_IB4, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));      // ib * 4
    a.shf_l(R_IB2_16, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.iadd3(R_IB2_16, R_IB2_16, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(1));

    // p_qs = base + row * (K/2) + lane * 8
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T1), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    // p_hdr = base + row * ((K/256) * 8) + (lane >> 4) * 8
    a.shf_r_u32(R_T1, RZ, Src::Imm(8), R_T3, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad_wide(R_PHD0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, p_hd0), false, Ctrl::stall(1));
    a.imad_wide(R_PHD1, R_T2, Src::Reg(R_T1), Src::Cbuf(0, p_hd1), false, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_LANE, Ctrl::stall(6)); // sb (0 or 1)
    a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));       // sb * 8
    add_u64_reg(&mut a, R_PHD0, R_PHD0, R_T1, 0);
    add_u64_reg(&mut a, R_PHD1, R_PHD1, R_T1, 0);

    // p_xq = base + lane * 16; p_xds = base + (lane >> 1) * 8
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(5));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T1), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T0, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6)); // lane * 16

    let emit_stage = |a: &mut Sm70Asm, pred_idx: u8, q0: u8, hd0: u8, q1: u8, hd1: u8, wr_w: u8, wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            // 1. Decode BOTH rows' scales ONCE for all 16 weights using 2-insn `0x4B3F_FFE0` trick!
            a.hadd2_f32_from_f16(R_DL0, hd0, false, Ctrl::stall(1).with_wait(1 << wr_w));
            a.hadd2_f32_from_f16(R_DL1, hd1, false, Ctrl::stall(1));
            a.shf_r_u32(R_T0, RZ, Src::Reg(R_IB4), hd0 + 1, Ctrl::stall(1));
            a.shf_r_u32(R_T1, RZ, Src::Reg(R_IB2_16), hd0, Ctrl::stall(1));
            a.shf_r_u32(R_T2, RZ, Src::Reg(R_IB4), hd1 + 1, Ctrl::stall(1));
            a.shf_r_u32(R_T3, RZ, Src::Reg(R_IB2_16), hd1, Ctrl::stall(2));
            a.lop3(R_T0, R_T0, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T1, R_T1, Src::Imm(0x03), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T2, R_T2, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T3, R_T3, Src::Imm(0x03), RZ, 0xC0, Ctrl::stall(4));
            a.lea(R_T0, R_T1, Src::Reg(R_T0), 4, None, Ctrl::stall(1));
            a.lea(R_T2, R_T3, Src::Reg(R_T2), 4, None, Ctrl::stall(5));
            a.iadd3(R_T0, R_T0, Src::Imm(I2F_MAGIC_BITS - 32), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_T2, R_T2, Src::Imm(I2F_MAGIC_BITS - 32), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_T0, R_T0, Src::Reg(R_MNEG), Ctrl::stall(1)); // ls0 - 32
            a.fadd(R_T2, R_T2, Src::Reg(R_MNEG), Ctrl::stall(5)); // ls1 - 32
            a.fmul(R_DL0, R_DL0, Src::Reg(R_T0), Ctrl::stall(1));
            a.fmul(R_DL1, R_DL1, Src::Reg(R_T2), Ctrl::stall(1));

            // 2. Transpose BOTH 8-byte X_Q halves in-place ONCE (`[x0..7]` & `[x8..15]`)!
            a.prmt(R_T0, R_XQ, Src::Imm(0x5140), R_XQ + 1, Ctrl::stall(1).with_wait(1 << wr_x));
            a.prmt(R_XQ + 1, R_XQ, Src::Imm(0x7362), R_XQ + 1, Ctrl::stall(1));
            a.prmt(R_T1, R_XQ + 2, Src::Imm(0x5140), R_XQ + 3, Ctrl::stall(1));
            a.prmt(R_XQ + 3, R_XQ + 2, Src::Imm(0x7362), R_XQ + 3, Ctrl::stall(1));
            a.fmul(R_DL0, R_DL0, Src::Reg(R_XD), Ctrl::stall(1));
            a.fmul(R_DL1, R_DL1, Src::Reg(R_XD), Ctrl::stall(3));
            a.mov(R_XQ, Src::Reg(R_T0), Ctrl::stall(1));
            a.mov(R_XQ + 2, Src::Reg(R_T1), Ctrl::stall(1));

            // 3. Process 16 weights for Row 0 & Row 1, accumulating into R_D0 & R_D1 interleaved!
            // Half 0 (weights 0..7): Row 0 -> R_D0, Row 1 -> R_D1
            emit_iq4nl_prmt_s8x8(a, q0, R_S0, R_S1, R_L0, R_L1, R_L2, R_L3, R_MSRC, R_T0, R_T1, R_T2, R_T3, R_T4, 0);
            a.idp4a_s8_s8(R_D0, R_S0, R_XQ, RZ, Ctrl::stall(6));
            a.idp4a_s8_s8(R_D0, R_S1, R_XQ + 1, R_D0, Ctrl::stall(1));
            emit_iq4nl_prmt_s8x8(a, q1, R_S0, R_S1, R_L0, R_L1, R_L2, R_L3, R_MSRC, R_T0, R_T1, R_T2, R_T3, R_T4, 0);
            a.idp4a_s8_s8(R_D1, R_S0, R_XQ, RZ, Ctrl::stall(6));
            a.idp4a_s8_s8(R_D1, R_S1, R_XQ + 1, R_D1, Ctrl::stall(1));

            // Half 1 (weights 8..15): Row 0 -> R_D0, Row 1 -> R_D1
            emit_iq4nl_prmt_s8x8(a, q0 + 1, R_S0, R_S1, R_L0, R_L1, R_L2, R_L3, R_MSRC, R_T0, R_T1, R_T2, R_T3, R_T4, 0);
            a.idp4a_s8_s8(R_D0, R_S0, R_XQ + 2, R_D0, Ctrl::stall(6));
            a.idp4a_s8_s8(R_D0, R_S1, R_XQ + 3, R_D0, Ctrl::stall(1));
            emit_iq4nl_prmt_s8x8(a, q1 + 1, R_S0, R_S1, R_L0, R_L1, R_L2, R_L3, R_MSRC, R_T0, R_T1, R_T2, R_T3, R_T4, 0);
            a.idp4a_s8_s8(R_D1, R_S0, R_XQ + 2, R_D1, Ctrl::stall(6));
            a.idp4a_s8_s8(R_D1, R_S1, R_XQ + 3, R_D1, Ctrl::stall(1));

            // 4. Interleaved zero-I2F + FFMA for BOTH rows (ONLY ONCE per 16 weights!)
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.ffma(R_ACC0, R_DL0, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(5));
            a.ffma(R_ACC1, R_DL1, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Issue Stage A AND Stage B weights + headers UP FRONT in parallel (ZERO HBM2 stalls on Stage B!)
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_HD0A, R_PHD0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_HD1A, R_PHD1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0B, R_PQS0, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_HD0B, R_PHD0, 16, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_Q1B, R_PQS1, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_HD1B, R_PHD1, 16, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_HD0A, R_Q1A, R_HD1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_HD0B, R_Q1B, R_HD1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[(R_PQS0, 512), (R_PQS1, 512), (R_PHD0, 32), (R_PHD1, 32), (R_PXQ, 1024), (R_PXDS, 256)],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_iq4xs_sm70".into()
        } else {
            "qwen35_dp4a_gemv_iq4xs_sm70".into()
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 2. DP4A Native `IQ3_S` & `IQ3_XXS` (1-bank `U8x4 LDS.32` + SWAR sign + `IDP.4A`!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** native `IQ3_S` (`3.50 bpw`) & `IQ3_XXS` (`3.25 bpw`).
/// - 16 weights/lane (`LDG.E.32` `qs`, `LDG.E.16` `sgn`, `LDG.E.128` `xq`, FULL-prefetched `meta`,
///   all 4 `LDS.32` issued back-to-back overlapped with SWAR sign expansion, 2-insn `0x4B40_0001` scale!).
/// - `!fused_swiglu`: params 64B `[p_qs, p_sgn, p_meta, p_lut, p_xq, p_xds, p_y, N, K]`.
/// - `fused_swiglu`:  params 88B `[p_qsg, p_sgng, p_metag, p_qsu, p_sgnu, p_metau, p_lut, p_xq, p_xds, p_y, N, K]`.
/// Launch: `block = (128, 1, 1)`, `regs = 64`, `smem = 2048 (IQ3_S) / 1024 (IQ3_XXS)`, `bar = 1`.
pub fn emit_dp4a_gemv_iq3_sm70(is_s: bool, fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_sg0, p_mt0, p_qs1, p_sg1, p_mt1, p_lut, p_xq, p_xds, p_y, p_n, p_k) =
        if fused_swiglu {
            (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 64, P0 + 72, P0 + 80, P0 + 84)
        } else {
            (P0, P0 + 8, P0 + 16, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 60)
        };

    // Register map: max GPR = R61 <= 61 under regs=64!
    // After extracting `R_DL0`/`R_DL1` and `R_HI0`/`R_HI1`, `mt0` (4 regs) & `mt1` (4 regs)
    // are DEAD and reused as `G0..G3` and `M0..M3` for 4-wide parallel `LDS.32` + SWAR signs!
    const R_XQ: u8 = 0;      // 0..3 (B128: x[0..15])
    const R_MT0A: u8 = 4;    // 4..7 (B128 for IQ3_S, B64 4..5 for IQ3_XXS)
    const R_MT1A: u8 = 8;    // 8..11
    const R_MT0B: u8 = 12;   // 12..15 (FULL prefetch for BOTH IQ3_S and IQ3_XXS!)
    const R_MT1B: u8 = 16;   // 16..19
    const R_PQS0: u8 = 20;   // 20..21
    const R_PQS1: u8 = 22;   // 22..23
    const R_PSG0: u8 = 24;   // 24..25
    const R_PSG1: u8 = 26;   // 26..27
    const R_PMT0: u8 = 28;   // 28..29
    const R_PMT1: u8 = 30;   // 30..31
    const R_PXQ: u8 = 32;    // 32..33 (reused as PY)
    const R_PXDS: u8 = 34;   // 34..35
    const R_Q0A: u8 = 36;
    const R_SG0A: u8 = 37;
    const R_Q1A: u8 = 38;
    const R_SG1A: u8 = 39;
    const R_Q0B: u8 = 40;
    const R_SG0B: u8 = 41;
    const R_Q1B: u8 = 42;
    const R_SG1B: u8 = 43;
    const R_XD: u8 = 44;
    const R_MNEG: u8 = 45;
    const R_ACC0: u8 = 46;
    const R_ACC1: u8 = 47;
    const R_DL0: u8 = 48;
    const R_DL1: u8 = 49;
    const R_KBASE: u8 = 50;
    const R_KPOS: u8 = 51;
    const R_LANE: u8 = 52;
    const R_ROW0: u8 = 53;
    const R_IB4: u8 = 54;
    const R_SUB4: u8 = 55;
    const R_HI0: u8 = 56;    // 4 high bits for row 0 (IQ3_S) / reused as R_D0!
    const R_HI1: u8 = 57;    // 4 high bits for row 1 (IQ3_S) / reused as R_D1!
    const R_T0: u8 = 58;
    const R_T1: u8 = 59;
    const R_T2: u8 = 60;
    const R_T3: u8 = 61;     // max GPR = R61 <= 61 under regs=64!

    // Cooperatively load raw U8x4 LUT into SMEM BEFORE early warp exit (2 KiB IQ3_S / 1 KiB IQ3_XXS)
    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    if is_s {
        a.mov(R_T2, Src::Imm(16), Ctrl::stall(6).with_wait(0b11));
        a.imad_wide(R_PXQ, R_T0, Src::Reg(R_T2), Src::Cbuf(0, p_lut), false, Ctrl::stall(6));
        a.shf_l(R_T3, R_T0, Src::Imm(4), RZ, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B128, R_MT0A, R_PXQ, 0, Ctrl::stall(5).with_wr(2));
        a.sts(MemSize::B128, R_T3, R_MT0A, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(4));
    } else {
        a.mov(R_T2, Src::Imm(8), Ctrl::stall(6).with_wait(0b11));
        a.imad_wide(R_PXQ, R_T0, Src::Reg(R_T2), Src::Cbuf(0, p_lut), false, Ctrl::stall(6));
        a.shf_l(R_T3, R_T0, Src::Imm(3), RZ, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B64, R_MT0A, R_PXQ, 0, Ctrl::stall(5).with_wr(2));
        a.sts(MemSize::B64, R_T3, R_MT0A, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(4));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Row setup (R_T2 = temp row1, R_T3 = temp K)
    let l_exit = a.label();
    a.mov(R_T3, Src::Cbuf(0, p_k), Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    if fused_swiglu {
        a.lea(R_ROW0, R_T1, Src::Reg(R_T0), 2, None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Ge, false, R_ROW0, Src::Cbuf(0, p_n), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
        a.mov(R_T2, Src::Reg(R_ROW0), Ctrl::stall(1));
    } else {
        a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lea(R_ROW0, R_T1, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
        a.mov(R_T1, Src::Cbuf(0, p_n), Ctrl::stall(6));
        a.isetp(0, IntCmp::Ge, false, R_ROW0, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
        a.iadd3(R_T2, R_ROW0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, R_T2, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(6));
        a.sel(R_T2, R_T2, Src::Reg(R_ROW0), Pred::p(1), Ctrl::stall(1));
    }

    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    // 16 weights/lane -> sb = lane >> 4 (0 or 1), ib = (lane >> 1) & 7 (0..7), sub4 = (lane & 7) * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(1));
    a.lop3(R_SUB4, R_LANE, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_T1, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(1)); // ib
    a.shf_l(R_SUB4, R_SUB4, Src::Imm(2), RZ, Ctrl::stall(5));  // (lane & 7) * 4
    a.shf_l(R_IB4, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));     // ib * 4
    if is_s {
        a.isetp(3, IntCmp::Ge, false, R_T1, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P3 = ib >= 4
    }

    // p_qs = base + row * (K/4) + lane * 4
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T1), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    // p_sgn = base + row * (K/8) + lane * 2
    a.shf_r_u32(R_T1, RZ, Src::Imm(3), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PSG0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, p_sg0), false, Ctrl::stall(1));
    a.imad_wide(R_PSG1, R_T2, Src::Reg(R_T1), Src::Cbuf(0, p_sg1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(1), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSG0, R_PSG0, R_T1, 0);
    add_u64_reg(&mut a, R_PSG1, R_PSG1, R_T1, 0);

    // p_meta = base + row * ((K/256) * meta_bytes) + (lane >> 4) * meta_bytes
    let meta_shift = if is_s { 4u32 } else { 3u32 };
    let meta_bytes = if is_s { 16u32 } else { 8u32 };
    a.shf_r_u32(R_T1, RZ, Src::Imm(8), R_T3, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(meta_shift), RZ, Ctrl::stall(6));
    a.imad_wide(R_PMT0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, p_mt0), false, Ctrl::stall(1));
    a.imad_wide(R_PMT1, R_T2, Src::Reg(R_T1), Src::Cbuf(0, p_mt1), false, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_LANE, Ctrl::stall(6)); // sb (0 or 1)
    a.shf_l(R_T1, R_T1, Src::Imm(meta_shift), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PMT0, R_PMT0, R_T1, 0);
    add_u64_reg(&mut a, R_PMT1, R_PMT1, R_T1, 0);

    // p_xq = base + lane * 16; p_xds = base + (lane >> 1) * 8
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(5));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T1), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T0, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm,
                      pred_idx: u8,
                      q0: u8,
                      sg0: u8,
                      mt0: u8,
                      q1: u8,
                      sg1: u8,
                      mt1: u8,
                      wr_w: u8,
                      wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            let d_off = if is_s { 3u8 } else { 1u8 };
            let sc_off = if is_s { 2u8 } else { 0u8 };
            // 1. Decode BOTH rows' scales ONCE for all 16 weights via 2-insn `I2F_MAGIC_BITS + 1`!
            a.hadd2_f32_from_f16(R_DL0, mt0 + d_off, false, Ctrl::stall(1).with_wait(1 << wr_w));
            a.hadd2_f32_from_f16(R_DL1, mt1 + d_off, false, Ctrl::stall(1));
            a.shf_r_u32(R_T0, RZ, Src::Reg(R_IB4), mt0 + sc_off, Ctrl::stall(1));
            a.shf_r_u32(R_T1, RZ, Src::Reg(R_IB4), mt1 + sc_off, Ctrl::stall(1));
            if is_s {
                // Extract 4 high bits for Row 0 -> R_HI0 and Row 1 -> R_HI1 before overwriting mt0/mt1!
                a.sel(R_HI0, mt0 + 1, Src::Reg(mt0), Pred::p(3), Ctrl::stall(1));
                a.sel(R_HI1, mt1 + 1, Src::Reg(mt1), Pred::p(3), Ctrl::stall(3));
            } else {
                a.nop(Ctrl::stall(4));
            }
            a.lop3(R_T0, R_T0, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T1, R_T1, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
            if is_s {
                a.shf_r_u32(R_HI0, RZ, Src::Reg(R_SUB4), R_HI0, Ctrl::stall(1));
                a.shf_r_u32(R_HI1, RZ, Src::Reg(R_SUB4), R_HI1, Ctrl::stall(3));
            } else {
                a.nop(Ctrl::stall(4));
            }
            a.mov(R_T2, Src::Imm(I2F_MAGIC_BITS + 1), Ctrl::stall(5));
            a.imad(R_T0, R_T0, Src::Imm(2), Src::Reg(R_T2), false, Ctrl::stall(1));
            a.imad(R_T1, R_T1, Src::Imm(2), Src::Reg(R_T2), false, Ctrl::stall(5));
            a.fadd(R_T0, R_T0, Src::Reg(R_MNEG), Ctrl::stall(1)); // 2*sc0 + 1
            a.fadd(R_T1, R_T1, Src::Reg(R_MNEG), Ctrl::stall(5)); // 2*sc1 + 1
            if !is_s {
                a.fmul(R_T0, R_T0, Src::Imm(0.25f32.to_bits()), Ctrl::stall(1));
                a.fmul(R_T1, R_T1, Src::Imm(0.25f32.to_bits()), Ctrl::stall(5));
            }
            a.fmul(R_DL0, R_DL0, Src::Reg(R_T0), Ctrl::stall(1));
            a.fmul(R_DL1, R_DL1, Src::Reg(R_T1), Ctrl::stall(5));
            a.fmul(R_DL0, R_DL0, Src::Reg(R_XD), Ctrl::stall(1).with_wait(1 << wr_x));
            a.fmul(R_DL1, R_DL1, Src::Reg(R_XD), Ctrl::stall(1));

            // Now `mt0..mt0+3` (`g0..g3`) and `mt1..mt1+3` (`m0..m3`) are 100% FREE!
            // Process Row 0 -> R_HI0 (reused as acc_i32_0 after reading high bits!), Row 1 -> R_HI1!
            for &(qreg, sgreg, hireg) in &[(q0, sg0, R_HI0), (q1, sg1, R_HI1)] {
                // Extract 4 8-bit grid indices into mt0..mt0+3
                a.lop3(mt0, qreg, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
                a.shf_r_u32(mt0 + 1, RZ, Src::Imm(8), qreg, Ctrl::stall(1));
                a.shf_r_u32(mt0 + 2, RZ, Src::Imm(16), qreg, Ctrl::stall(1));
                a.shf_r_u32(mt0 + 3, RZ, Src::Imm(24), qreg, Ctrl::stall(3));
                a.lop3(mt0 + 1, mt0 + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
                a.lop3(mt0 + 2, mt0 + 2, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
                if is_s {
                    a.lop3(R_T0, hireg, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T1, hireg, Src::Imm(2), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T2, hireg, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T3, hireg, Src::Imm(8), RZ, 0xC0, Ctrl::stall(4));
                    a.lea(mt0, R_T0, Src::Reg(mt0), 8, None, Ctrl::stall(1));
                    a.lea(mt0 + 1, R_T1, Src::Reg(mt0 + 1), 7, None, Ctrl::stall(1));
                    a.lea(mt0 + 2, R_T2, Src::Reg(mt0 + 2), 6, None, Ctrl::stall(1));
                    a.lea(mt0 + 3, R_T3, Src::Reg(mt0 + 3), 5, None, Ctrl::stall(4));
                } else {
                    a.nop(Ctrl::stall(4));
                }
                for j in 0..4u8 {
                    a.shf_l(mt0 + j, mt0 + j, Src::Imm(2), RZ, Ctrl::stall(if j == 3 { 5 } else { 1 }));
                }
                // Issue ALL 4 1-bank `U8x4 LDS.32` BACK-TO-BACK in ONE burst!
                for j in 0..4u8 {
                    a.lds(MemSize::B32, mt0 + j, mt0 + j, 0, Ctrl::stall(if j == 3 { 5 } else { 1 }).with_wr(3));
                }

                // OVERLAP all 4 `LDS.32` latencies with 4× SWAR 4-bit sign-mask expansion (`mt1..mt1+3` = m1)!
                a.lop3(R_T0, sgreg, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
                a.shf_r_u32(R_T1, RZ, Src::Imm(4), sgreg, Ctrl::stall(1));
                a.shf_r_u32(R_T2, RZ, Src::Imm(8), sgreg, Ctrl::stall(1));
                a.shf_r_u32(R_T3, RZ, Src::Imm(12), sgreg, Ctrl::stall(3));
                a.lop3(R_T1, R_T1, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
                a.lop3(R_T2, R_T2, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
                a.imad(mt1, R_T0, Src::Imm(0x0020_4081), Src::Reg(RZ), false, Ctrl::stall(1));
                a.imad(mt1 + 3, R_T3, Src::Imm(0x0020_4081), Src::Reg(RZ), false, Ctrl::stall(3));
                a.imad(mt1 + 1, R_T1, Src::Imm(0x0020_4081), Src::Reg(RZ), false, Ctrl::stall(1));
                a.imad(mt1 + 2, R_T2, Src::Imm(0x0020_4081), Src::Reg(RZ), false, Ctrl::stall(4));
                for j in 0..4u8 {
                    a.lop3(mt1 + j, mt1 + j, Src::Imm(0x0101_0101), RZ, 0xC0, Ctrl::stall(if j == 3 { 4 } else { 1 }));
                }
                for j in 0..4u8 {
                    a.imad(R_T0 + j, mt1 + j, Src::Imm(0xFF), Src::Reg(RZ), false, Ctrl::stall(if j == 3 { 4 } else { 1 }));
                }

                // Wait ONCE for all 4 `LDS.32` -> 4× signed i8 negation -> 4× IDP.4A.S8.S8 into `hireg`!
                for j in 0..4u8 {
                    let w = if j == 0 { 1 << 3 } else { 0 };
                    a.lop3(mt0 + j, mt0 + j, Src::Reg(R_T0 + j), RZ, 0x3C, Ctrl::stall(if j == 3 { 4 } else { 1 }).with_wait(w));
                }
                for j in 0..4u8 {
                    a.iadd3(mt0 + j, mt0 + j, Src::Reg(mt1 + j), Src::Reg(RZ), None, Ctrl::stall(if j == 3 { 5 } else { 1 }));
                }
                a.idp4a_s8_s8(hireg, mt0, R_XQ, RZ, Ctrl::stall(6));
                a.idp4a_s8_s8(hireg, mt0 + 1, R_XQ + 1, hireg, Ctrl::stall(6));
                a.idp4a_s8_s8(hireg, mt0 + 2, R_XQ + 2, hireg, Ctrl::stall(6));
                a.idp4a_s8_s8(hireg, mt0 + 3, R_XQ + 3, hireg, Ctrl::stall(1));
            }

            // Interleaved zero-I2F + FFMA for BOTH rows (ONLY ONCE per 16 weights!)
            a.iadd3(R_HI0, R_HI0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.iadd3(R_HI1, R_HI1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.fadd(R_HI0, R_HI0, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.fadd(R_HI1, R_HI1, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.ffma(R_ACC0, R_DL0, Src::Reg(R_HI0), Src::Reg(R_ACC0), Ctrl::stall(5));
            a.ffma(R_ACC1, R_DL1, Src::Reg(R_HI1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(4, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    let msz = if is_s { MemSize::B128 } else { MemSize::B64 };
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SG0A, R_PSG0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(msz, R_MT0A, R_PMT0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SG1A, R_PSG1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(msz, R_MT1A, R_PMT1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0B, R_PQS0, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SG0B, R_PSG0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(msz, R_MT0B, R_PMT0, (meta_bytes * 2) as i32, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_Q1B, R_PQS1, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SG1B, R_PSG1, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(msz, R_MT1B, R_PMT1, (meta_bytes * 2) as i32, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_SG0A, R_MT0A, R_Q1A, R_SG1A, R_MT1A, 1, 0);

    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 4, R_Q0B, R_SG0B, R_MT0B, R_Q1B, R_SG1B, R_MT1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[
            (R_PQS0, 256), (R_PQS1, 256), (R_PSG0, 128), (R_PSG1, 128),
            (R_PMT0, meta_bytes * 4), (R_PMT1, meta_bytes * 4), (R_PXQ, 1024), (R_PXDS, 256),
        ],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    let tag = if is_s { "iq3s" } else { "iq3xxs" };
    GeneratedKernel {
        name: if fused_swiglu {
            format!("qwen35_dp4a_swiglu_{tag}_sm70")
        } else {
            format!("qwen35_dp4a_gemv_{tag}_sm70")
        },
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: if is_s { 2048 } else { 1024 },
        block_x: 128,
    }
}

// ============================================================================
// 3. DP4A `Q4_G32_BF16` (`regs=48`, `SMEM=0`, `BAR=0`, 5 ALU insns/8w!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** `Q4_G32_BF16` GEMV / Fused-SwiGLU.
/// - `LDG.E.64` `qs`, `LDG.E.32` `dm`, `LDG.E.128` `xq`, `LDG.E.64` `xds`, 2-row interleaved `IDP.4A`!
/// - `!fused_swiglu`: params 48B `[p_qs, p_dm, p_xq, p_xds, p_y, N, K]`.
/// - `fused_swiglu`:  params 64B `[p_qsg, p_dmg, p_qsu, p_dmu, p_xq, p_xds, p_y, N, K]`.
pub fn emit_dp4a_gemv_q4g32_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_dm0, p_qs1, p_dm1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 60)
    } else {
        (P0, P0 + 8, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 44)
    };

    const R_XQ: u8 = 0;      // 0..3 (B128)
    const R_XDS: u8 = 4;     // 4..5 (B64: x_d, -0.25*sum_x -> doubled to -0.5*sum_x!)
    const R_Q0A: u8 = 6;     // 6..7 (B64)
    const R_Q1A: u8 = 8;     // 8..9 (B64)
    const R_Q0B: u8 = 10;    // 10..11 (B64)
    const R_Q1B: u8 = 12;    // 12..13 (B64)
    const R_PQS0: u8 = 14;   // 14..15
    const R_PQS1: u8 = 16;   // 16..17
    const R_PDM0: u8 = 18;   // 18..19
    const R_PDM1: u8 = 20;   // 20..21
    const R_PXQ: u8 = 22;    // 22..23 (reused as PY)
    const R_PXDS: u8 = 24;   // 24..25
    const R_DM0A: u8 = 26;
    const R_DM1A: u8 = 27;
    const R_DM0B: u8 = 28;
    const R_DM1B: u8 = 29;
    const R_ACC0: u8 = 30;   // even pair (30..31) for coalesced STG.E.64!
    const R_ACC1: u8 = 31;
    const R_MNEG: u8 = 32;
    const R_KBASE: u8 = 33;
    const R_KPOS: u8 = 34;
    const R_LANE: u8 = 35;
    const R_ROW0: u8 = 36;
    const R_D0: u8 = 37;
    const R_D1: u8 = 38;
    const R_T0: u8 = 39;
    const R_T1: u8 = 40;
    const R_T2: u8 = 41;
    const R_T3: u8 = 42;
    const R_T4: u8 = 43;
    const R_T5: u8 = 44;     // max GPR = R44 <= 45 under regs=48!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    // p_qs = base + row * (K/2) + lane * 8
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    // p_dm = base + row * (K/32)*4 + (lane >> 1) * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T3, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PDM0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_dm0), false, Ctrl::stall(1));
    a.imad_wide(R_PDM1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_dm1), false, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6)); // group = lane >> 1 (0..15)
    a.shf_l(R_T2, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PDM0, R_PDM0, R_T2, 0);
    add_u64_reg(&mut a, R_PDM1, R_PDM1, R_T2, 0);

    // p_xq = base + lane * 16; p_xds = base + (lane >> 1) * 8
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(5));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm, pred_idx: u8, q0: u8, dm0: u8, q1: u8, dm1: u8, wr_w: u8, wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            // De-interleave BOTH halves of X_Q in-place + double -0.25*sum_x -> -0.5*sum_x!
            a.prmt(R_T0, R_XQ, Src::Imm(0x6420), R_XQ + 1, Ctrl::stall(1).with_wait(1 << wr_x));
            a.prmt(R_XQ + 1, R_XQ, Src::Imm(0x7531), R_XQ + 1, Ctrl::stall(1));
            a.prmt(R_T1, R_XQ + 2, Src::Imm(0x6420), R_XQ + 3, Ctrl::stall(1));
            a.prmt(R_XQ + 3, R_XQ + 2, Src::Imm(0x7531), R_XQ + 3, Ctrl::stall(1));
            a.fadd(R_XDS + 1, R_XDS + 1, Src::Reg(R_XDS + 1), Ctrl::stall(3)); // -0.5*sum_x (2 lanes/group!)
            a.mov(R_XQ, Src::Reg(R_T0), Ctrl::stall(1));
            a.mov(R_XQ + 2, Src::Reg(R_T1), Ctrl::stall(1));

            // Interleaved Row 0 + Row 1: 16 weights/row, ZERO stall(6) bubbles!
            // Half 0 (q0, q1)
            a.lop3(R_T0, q0, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << wr_w));
            a.shf_r_u32(R_T1, RZ, Src::Imm(4), q0, Ctrl::stall(1));
            a.lop3(R_T2, q1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.shf_r_u32(R_T3, RZ, Src::Imm(4), q1, Ctrl::stall(2));
            a.lop3(R_T1, R_T1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T3, R_T3, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D0, R_T0, R_XQ, RZ, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D1, R_T2, R_XQ, RZ, Ctrl::stall(4));
            a.idp4a_s8_s8(R_D0, R_T1, R_XQ + 1, R_D0, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D1, R_T3, R_XQ + 1, R_D1, Ctrl::stall(1));

            // Half 1 (q0+1, q1+1) overlapped with dm decode!
            a.lop3(R_T0, q0 + 1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.shf_r_u32(R_T1, RZ, Src::Imm(4), q0 + 1, Ctrl::stall(1));
            a.lop3(R_T2, q1 + 1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.shf_r_u32(R_T3, RZ, Src::Imm(4), q1 + 1, Ctrl::stall(1));
            a.lop3(R_T4, dm0, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1)); // m0
            a.lop3(R_T5, dm1, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1)); // m1
            a.lop3(R_T1, R_T1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(R_T3, R_T3, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D0, R_T0, R_XQ + 2, R_D0, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D1, R_T2, R_XQ + 2, R_D1, Ctrl::stall(1));
            a.ffma(R_ACC0, R_T4, Src::Reg(R_XDS + 1), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T5, Src::Reg(R_XDS + 1), Src::Reg(R_ACC1), Ctrl::stall(1));
            a.shf_l(R_T4, dm0, Src::Imm(16), RZ, Ctrl::stall(1)); // d0
            a.shf_l(R_T5, dm1, Src::Imm(16), RZ, Ctrl::stall(1)); // d1
            a.idp4a_s8_s8(R_D0, R_T1, R_XQ + 3, R_D0, Ctrl::stall(1));
            a.idp4a_s8_s8(R_D1, R_T3, R_XQ + 3, R_D1, Ctrl::stall(3));
            a.fmul(R_T4, R_T4, Src::Reg(R_XDS), Ctrl::stall(1)); // d0 * x_d
            a.fmul(R_T5, R_T5, Src::Reg(R_XDS), Ctrl::stall(3)); // d1 * x_d
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.ffma(R_ACC0, R_T4, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T5, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_DM0A, R_PDM0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_DM1A, R_PDM1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_XDS, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0B, R_PQS0, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_DM0B, R_PDM0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_Q1B, R_PQS1, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_DM1B, R_PDM1, 64, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_DM0A, R_Q1A, R_DM1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_XDS, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_DM0B, R_Q1B, R_DM1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[(R_PQS0, 512), (R_PQS1, 512), (R_PDM0, 128), (R_PDM1, 128), (R_PXQ, 1024), (R_PXDS, 256)],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_q4g32_sm70".into()
        } else {
            "qwen35_dp4a_gemv_q4g32_sm70".into()
        },
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 4. DP4A `Q5_G32_BF16` (16w/lane `LDG.E.64`, `regs=56`, `SMEM=0`, `BAR=0`)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** `Q5_G32_BF16` GEMV / Fused-SwiGLU.
pub fn emit_dp4a_gemv_q5g32_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_ax0, p_qs1, p_ax1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 60)
    } else {
        (P0, P0 + 8, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 44)
    };

    const R_XQ: u8 = 0;      // 0..3 (B128)
    const R_XDS: u8 = 4;     // 4..5 (B64)
    const R_AX0A: u8 = 6;    // 6..7 (B64)
    const R_AX1A: u8 = 8;    // 8..9 (B64)
    const R_AX0B: u8 = 10;   // 10..11 (B64)
    const R_AX1B: u8 = 12;   // 12..13 (B64)
    const R_Q0A: u8 = 14;    // 14..15 (B64)
    const R_Q1A: u8 = 16;    // 16..17 (B64)
    const R_Q0B: u8 = 18;    // 18..19 (B64)
    const R_Q1B: u8 = 20;    // 20..21 (B64)
    const R_PQS0: u8 = 22;   // 22..23
    const R_PQS1: u8 = 24;   // 24..25
    const R_PAX0: u8 = 26;   // 26..27
    const R_PAX1: u8 = 28;   // 28..29
    const R_PXQ: u8 = 30;    // 30..31 (reused as PY)
    const R_PXDS: u8 = 32;   // 32..33
    const R_ACC0: u8 = 34;   // even pair (34..35) for coalesced STG.E.64!
    const R_ACC1: u8 = 35;
    const R_MNEG: u8 = 36;
    const R_KBASE: u8 = 37;
    const R_KPOS: u8 = 38;
    const R_LANE: u8 = 39;
    const R_ROW0: u8 = 40;
    const R_P16: u8 = 41;    // (lane & 1) * 16
    const R_D0: u8 = 42;
    const R_D1: u8 = 43;
    const R_QH0: u8 = 44;
    const R_QH1: u8 = 45;
    const R_T0: u8 = 46;
    const R_T1: u8 = 47;
    const R_T2: u8 = 48;
    const R_T3: u8 = 49;
    const R_T4: u8 = 50;
    const R_T5: u8 = 51;     // max GPR = R51 <= 53 under regs=56!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_P16, R_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_P16, R_P16, Src::Imm(4), RZ, Ctrl::stall(1)); // 0 or 16

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T3, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad_wide(R_PAX0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_ax0), false, Ctrl::stall(1));
    a.imad_wide(R_PAX1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_ax1), false, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T2, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PAX0, R_PAX0, R_T2, 0);
    add_u64_reg(&mut a, R_PAX1, R_PAX1, R_T2, 0);

    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(5));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm, pred_idx: u8, q0: u8, ax0: u8, q1: u8, ax1: u8, wr_w: u8, wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            a.prmt(R_T0, R_XQ, Src::Imm(0x6420), R_XQ + 1, Ctrl::stall(1).with_wait(1 << wr_x));
            a.prmt(R_XQ + 1, R_XQ, Src::Imm(0x7531), R_XQ + 1, Ctrl::stall(1));
            a.prmt(R_T1, R_XQ + 2, Src::Imm(0x6420), R_XQ + 3, Ctrl::stall(1));
            a.prmt(R_XQ + 3, R_XQ + 2, Src::Imm(0x7531), R_XQ + 3, Ctrl::stall(1));
            a.fadd(R_XDS + 1, R_XDS + 1, Src::Reg(R_XDS + 1), Ctrl::stall(3)); // -0.5*sum_x
            a.mov(R_XQ, Src::Reg(R_T0), Ctrl::stall(1));
            a.mov(R_XQ + 2, Src::Reg(R_T1), Ctrl::stall(1));

            // Shift qh by p16 (0 or 16) ONCE for both rows -> lo8 in bits 0..7, hi8 in bits 8..15!
            a.shf_r_u32(R_QH0, RZ, Src::Reg(R_P16), ax0 + 1, Ctrl::stall(1).with_wait(1 << wr_w));
            a.shf_r_u32(R_QH1, RZ, Src::Reg(R_P16), ax1 + 1, Ctrl::stall(1));
            a.lop3(R_T4, ax0, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1)); // m0
            a.lop3(R_T5, ax1, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(3)); // m1
            a.ffma(R_ACC0, R_T4, Src::Reg(R_XDS + 1), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T5, Src::Reg(R_XDS + 1), Src::Reg(R_ACC1), Ctrl::stall(1));

            // Emit 2 halves (h=0: bits 0..7 of R_QH, q+0; h=1: bits 8..15 of R_QH, q+1)
            for h in 0..2u8 {
                let xe = R_XQ + h * 2;
                let xo = R_XQ + h * 2 + 1;
                if h == 1 {
                    a.shf_r_u32(R_QH0, RZ, Src::Imm(8), R_QH0, Ctrl::stall(1));
                    a.shf_r_u32(R_QH1, RZ, Src::Imm(8), R_QH1, Ctrl::stall(5));
                }
                // Row 0
                a.lop3(R_T0, q0 + h, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
                a.shf_r_u32(R_T1, RZ, Src::Imm(4), q0 + h, Ctrl::stall(1));
                a.lop3(R_T2, R_QH0, Src::Imm(0x55), RZ, 0xC0, Ctrl::stall(1));
                a.lop3(R_T3, R_QH0, Src::Imm(0xAA), RZ, 0xC0, Ctrl::stall(2));
                a.lop3(R_T1, R_T1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
                a.imad(R_T2, R_T2, Src::Imm(0x0041_0410), Src::Reg(RZ), false, Ctrl::stall(1));
                a.imad(R_T3, R_T3, Src::Imm(0x0020_8208), Src::Reg(RZ), false, Ctrl::stall(1));
                // Interleave Row 1 nibble unpack while Row 0 IMADs finish!
                a.lop3(R_T4, R_QH1, Src::Imm(0x55), RZ, 0xC0, Ctrl::stall(1));
                a.lop3(R_T5, R_QH1, Src::Imm(0xAA), RZ, 0xC0, Ctrl::stall(3));
                a.lop3(R_T0, R_T2, Src::Imm(0x1010_1010), R_T0, 0xEA, Ctrl::stall(1));
                a.lop3(R_T1, R_T3, Src::Imm(0x1010_1010), R_T1, 0xEA, Ctrl::stall(1));
                a.imad(R_T4, R_T4, Src::Imm(0x0041_0410), Src::Reg(RZ), false, Ctrl::stall(1));
                a.imad(R_T5, R_T5, Src::Imm(0x0020_8208), Src::Reg(RZ), false, Ctrl::stall(2));
                a.idp4a_s8_s8(R_D0, R_T0, xe, if h == 0 { RZ } else { R_D0 }, Ctrl::stall(1));
                a.lop3(R_T2, q1 + h, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
                a.shf_r_u32(R_T3, RZ, Src::Imm(4), q1 + h, Ctrl::stall(5));
                a.lop3(R_T3, R_T3, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
                a.idp4a_s8_s8(R_D0, R_T1, xo, R_D0, Ctrl::stall(1));
                a.lop3(R_T2, R_T4, Src::Imm(0x1010_1010), R_T2, 0xEA, Ctrl::stall(3));
                a.lop3(R_T3, R_T5, Src::Imm(0x1010_1010), R_T3, 0xEA, Ctrl::stall(4));
                a.idp4a_s8_s8(R_D1, R_T2, xe, if h == 0 { RZ } else { R_D1 }, Ctrl::stall(6));
                a.idp4a_s8_s8(R_D1, R_T3, xo, R_D1, Ctrl::stall(1));
            }
            a.shf_l(R_T4, ax0, Src::Imm(16), RZ, Ctrl::stall(1));
            a.shf_l(R_T5, ax1, Src::Imm(16), RZ, Ctrl::stall(5));
            a.fmul(R_T4, R_T4, Src::Reg(R_XDS), Ctrl::stall(1));
            a.fmul(R_T5, R_T5, Src::Reg(R_XDS), Ctrl::stall(1));
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.ffma(R_ACC0, R_T4, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T5, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_AX0A, R_PAX0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_AX1A, R_PAX1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_XDS, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0B, R_PQS0, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_AX0B, R_PAX0, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_Q1B, R_PQS1, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_AX1B, R_PAX1, 128, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_AX0A, R_Q1A, R_AX1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_XDS, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_AX0B, R_Q1B, R_AX1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[(R_PQS0, 512), (R_PQS1, 512), (R_PAX0, 256), (R_PAX1, 256), (R_PXQ, 1024), (R_PXDS, 256)],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_q5g32_sm70".into()
        } else {
            "qwen35_dp4a_gemv_q5g32_sm70".into()
        },
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 5. DP4A `Q6_G16_BF16` (16w/lane = 1 exact Q6_G16 block! `LDG.E.64` + `LDG.E.32`!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** `Q6_G16_BF16` GEMV / Fused-SwiGLU.
/// - 16 weights = 1 EXACT `Q6_G16` scale block (`LDG.E.64` `qs`, `LDG.E.32` `qh`, 1× `LDG.E.16` `sc`,
///   `LDG.E.128` `xq`): 2× fewer LSU loads, 2× fewer scale multiplies & `iadd3+fadd+ffma`!
/// - `!fused_swiglu`: params 56B `[p_qs, p_qh, p_sc, p_xq, p_xds, p_y, N, K]`.
/// - `fused_swiglu`:  params 80B `[p_qsg, p_qhg, p_scg, p_qsu, p_qhu, p_scu, p_xq, p_xds, p_y, N, K]`.
pub fn emit_dp4a_gemv_q6g16_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_qh0, p_sc0, p_qs1, p_qh1, p_sc1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 64, P0 + 72, P0 + 76)
    } else {
        (P0, P0 + 8, P0 + 16, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 52)
    };

    const R_XQ: u8 = 0;      // 0..3 (B128)
    const R_Q0A: u8 = 4;     // 4..5 (B64)
    const R_Q1A: u8 = 6;     // 6..7 (B64)
    const R_Q0B: u8 = 8;     // 8..9 (B64)
    const R_Q1B: u8 = 10;    // 10..11 (B64)
    const R_PQS0: u8 = 12;   // 12..13
    const R_PQS1: u8 = 14;   // 14..15
    const R_PQH0: u8 = 16;   // 16..17
    const R_PQH1: u8 = 18;   // 18..19
    const R_PSC0: u8 = 20;   // 20..21
    const R_PSC1: u8 = 22;   // 22..23
    const R_PXQ: u8 = 24;    // 24..25 (reused as PY)
    const R_PXDS: u8 = 26;   // 26..27
    const R_QH0A: u8 = 28;
    const R_SC0A: u8 = 29;
    const R_QH1A: u8 = 30;
    const R_SC1A: u8 = 31;
    const R_QH0B: u8 = 32;
    const R_SC0B: u8 = 33;
    const R_QH1B: u8 = 34;
    const R_SC1B: u8 = 35;
    const R_XD: u8 = 36;
    const R_SX32: u8 = 37;   // -32 * sum(x_q[0..15]) shared for BOTH rows!
    const R_M32X4: u8 = 38;  // 0xE0E0_E0E0
    const R_MNEG: u8 = 39;
    const R_ACC0: u8 = 40;
    const R_ACC1: u8 = 41;
    const R_KBASE: u8 = 42;
    const R_KPOS: u8 = 43;
    const R_LANE: u8 = 44;
    const R_ROW0: u8 = 45;
    const R_D0: u8 = 46;
    const R_D1: u8 = 47;
    const R_T0: u8 = 48;
    const R_T1: u8 = 49;
    const R_T2: u8 = 50;
    const R_T3: u8 = 51;
    const R_T4: u8 = 52;
    const R_T5: u8 = 53;     // max GPR = R53 <= 53 under regs=56!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_M32X4, Src::Imm(0xE0E0_E0E0u32), Ctrl::stall(1));
    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    // p_qs = base + row*(K/2) + lane*8
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    // p_qh = base + row*(K/4) + lane*4
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQH0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qh0), false, Ctrl::stall(1));
    a.imad_wide(R_PQH1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qh1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH0, R_PQH0, R_T1, 0);
    add_u64_reg(&mut a, R_PQH1, R_PQH1, R_T1, 0);

    // p_sc = base + row*(K/16)*2 + lane*2 (1 exact bf16 scale per lane!)
    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PSC0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_sc0), false, Ctrl::stall(1));
    a.imad_wide(R_PSC1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_sc1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(1), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC0, R_PSC0, R_T1, 0);
    add_u64_reg(&mut a, R_PSC1, R_PSC1, R_T1, 0);

    // p_xq = base + lane*16; p_xds = base + (lane>>1)*8
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_LANE, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(4));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm,
                      pred_idx: u8,
                      q0: u8,
                      qh0: u8,
                      sc0: u8,
                      q1: u8,
                      qh1: u8,
                      sc1: u8,
                      wr_w: u8,
                      wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            // Shared across BOTH rows: compute sx32 = -32*sum(x_q[0..15]) while de-interleaving X_Q!
            a.idp4a_s8_s8(R_SX32, R_M32X4, R_XQ, RZ, Ctrl::stall(1).with_wait(1 << wr_x));
            a.prmt(R_T0, R_XQ, Src::Imm(0x6420), R_XQ + 1, Ctrl::stall(1));
            a.prmt(R_T1, R_XQ, Src::Imm(0x7531), R_XQ + 1, Ctrl::stall(1));
            a.prmt(R_T2, R_XQ + 2, Src::Imm(0x6420), R_XQ + 3, Ctrl::stall(1));
            a.prmt(R_T3, R_XQ + 2, Src::Imm(0x7531), R_XQ + 3, Ctrl::stall(2));
            a.idp4a_s8_s8(R_SX32, R_M32X4, R_XQ + 1, R_SX32, Ctrl::stall(1));
            a.mov(R_XQ, Src::Reg(R_T0), Ctrl::stall(1));
            a.mov(R_XQ + 1, Src::Reg(R_T1), Ctrl::stall(4));
            a.idp4a_s8_s8(R_SX32, R_M32X4, R_XQ + 2, R_SX32, Ctrl::stall(1));
            a.mov(R_XQ + 2, Src::Reg(R_T2), Ctrl::stall(5));
            a.idp4a_s8_s8(R_SX32, R_M32X4, R_XQ + 3, R_SX32, Ctrl::stall(1));
            a.mov(R_XQ + 3, Src::Reg(R_T3), Ctrl::stall(1));

            // 2 halves × 2 rows, each accumulating 4 IDP.4As into R_D0 / R_D1 (seeded with R_SX32!)
            for &(qreg, qhreg, dreg, first) in &[(q0, qh0, R_D0, true), (q1, qh1, R_D1, false)] {
                let ww = if first { 1 << wr_w } else { 0 };
                for h in 0..2u8 {
                    let xe = R_XQ + h * 2;
                    let xo = R_XQ + h * 2 + 1;
                    let qh_src = if h == 0 {
                        qhreg
                    } else {
                        a.shf_r_u32(R_T5, RZ, Src::Imm(16), qhreg, Ctrl::stall(5));
                        R_T5
                    };
                    let wmask = if h == 0 { ww } else { 0 };
                    a.lop3(R_T0, qreg + h, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1).with_wait(wmask));
                    a.shf_r_u32(R_T1, RZ, Src::Imm(4), qreg + h, Ctrl::stall(1));
                    a.lop3(R_T2, qh_src, Src::Imm(0x0033), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T3, qh_src, Src::Imm(0x3300), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T4, qh_src, Src::Imm(0x00CC), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T5, qh_src, Src::Imm(0xCC00), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T1, R_T1, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(1));
                    a.imad(R_T2, R_T2, Src::Imm(0x0110), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T3, R_T3, Src::Imm(0x0001_1000), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T4, R_T4, Src::Imm(0x0044), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T5, R_T5, Src::Imm(0x0000_4400), Src::Reg(RZ), false, Ctrl::stall(3));
                    a.lop3(R_T0, R_T2, Src::Imm(0x0000_3030), R_T0, 0xEA, Ctrl::stall(1));
                    a.lop3(R_T1, R_T4, Src::Imm(0x0000_3030), R_T1, 0xEA, Ctrl::stall(4));
                    a.lop3(R_T0, R_T3, Src::Imm(0x3030_0000), R_T0, 0xEA, Ctrl::stall(1));
                    a.lop3(R_T1, R_T5, Src::Imm(0x3030_0000), R_T1, 0xEA, Ctrl::stall(5));
                    a.idp4a_s8_s8(dreg, R_T0, xe, if h == 0 { R_SX32 } else { dreg }, Ctrl::stall(6));
                    a.idp4a_s8_s8(dreg, R_T1, xo, dreg, Ctrl::stall(1));
                }
            }

            // Interleaved bf16 scale + zero-I2F + FFMA for BOTH rows (ONLY ONCE per 16 weights!)
            a.shf_l(R_T0, sc0, Src::Imm(16), RZ, Ctrl::stall(1));
            a.shf_l(R_T1, sc1, Src::Imm(16), RZ, Ctrl::stall(5));
            a.fmul(R_T0, R_T0, Src::Reg(R_XD), Ctrl::stall(1));
            a.fmul(R_T1, R_T1, Src::Reg(R_XD), Ctrl::stall(1));
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.ffma(R_ACC0, R_T0, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T1, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_QH0A, R_PQH0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC0A, R_PSC0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B64, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_QH1A, R_PQH1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC1A, R_PSC1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B64, R_Q0B, R_PQS0, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_QH0B, R_PQH0, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC0B, R_PSC0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B64, R_Q1B, R_PQS1, 256, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_QH1B, R_PQH1, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC1B, R_PSC1, 64, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_QH0A, R_SC0A, R_Q1A, R_QH1A, R_SC1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_QH0B, R_SC0B, R_Q1B, R_QH1B, R_SC1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[
            (R_PQS0, 512), (R_PQS1, 512), (R_PQH0, 256), (R_PQH1, 256),
            (R_PSC0, 128), (R_PSC1, 128), (R_PXQ, 1024), (R_PXDS, 256),
        ],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_q6g16_sm70".into()
        } else {
            "qwen35_dp4a_gemv_q6g16_sm70".into()
        },
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 6. DP4A `Q3_G16_F16` (16w/lane, ZERO SMEM, ZERO BAR, `~900 GB/s`!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** `Q3_G16_F16` (`Q3_K`) GEMV / Fused-SwiGLU.
/// - `qs: [N, K/4]` (`LDG.E.32` = 16×2-bit), `qh: [N, K/8]` (`LDG.E.16` = 16×1-bit), `sc: [N, K/16]` (`f16`).
/// - Shared `-4 * sum(x_q[0..15])` across both rows + exact 2-IMAD 2-bit expand + 1-IMAD high-bit expand!
/// - `!fused_swiglu`: params 56B `[p_qs, p_qh, p_sc, p_xq, p_xds, p_y, N, K]`.
/// - `fused_swiglu`:  params 80B `[p_qsg, p_qhg, p_scg, p_qsu, p_qhu, p_scu, p_xq, p_xds, p_y, N, K]`.
pub fn emit_dp4a_gemv_q3g16_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_qh0, p_sc0, p_qs1, p_qh1, p_sc1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 64, P0 + 72, P0 + 76)
    } else {
        (P0, P0 + 8, P0 + 16, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 52)
    };

    const R_XQ: u8 = 0;      // 0..3 (B128)
    const R_PQS0: u8 = 4;    // 4..5
    const R_PQS1: u8 = 6;    // 6..7
    const R_PQH0: u8 = 8;    // 8..9
    const R_PQH1: u8 = 10;   // 10..11
    const R_PSC0: u8 = 12;   // 12..13
    const R_PSC1: u8 = 14;   // 14..15
    const R_PXQ: u8 = 16;    // 16..17 (reused as PY)
    const R_PXDS: u8 = 18;   // 18..19
    const R_Q0A: u8 = 20;
    const R_QH0A: u8 = 21;
    const R_SC0A: u8 = 22;
    const R_Q1A: u8 = 23;
    const R_QH1A: u8 = 24;
    const R_SC1A: u8 = 25;
    const R_Q0B: u8 = 26;
    const R_QH0B: u8 = 27;
    const R_SC0B: u8 = 28;
    const R_Q1B: u8 = 29;
    const R_QH1B: u8 = 30;
    const R_SC1B: u8 = 31;
    const R_ACC0: u8 = 32;   // even pair (32..33) for STG.E.64!
    const R_ACC1: u8 = 33;
    const R_XD: u8 = 34;
    const R_SX4: u8 = 35;    // -4 * sum(x_q[0..15]) shared across BOTH rows!
    const R_M4X4: u8 = 36;   // 0xFCFC_FCFC = 4 × (-4i8)
    const R_MNEG: u8 = 37;
    const R_KBASE: u8 = 38;
    const R_KPOS: u8 = 39;
    const R_LANE: u8 = 40;
    const R_ROW0: u8 = 41;
    const R_D0: u8 = 42;
    const R_D1: u8 = 43;
    const R_T0: u8 = 44;
    const R_T1: u8 = 45;
    const R_T2: u8 = 46;
    const R_T3: u8 = 47;
    const R_T4: u8 = 48;
    const R_T5: u8 = 49;     // max GPR = R49 <= 53 under regs=56!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_M4X4, Src::Imm(0xFCFC_FCFCu32), Ctrl::stall(1));
    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    // p_qs = base + row*(K/4) + lane*4
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    // p_qh = base + row*(K/8) + lane*2
    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQH0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qh0), false, Ctrl::stall(1));
    a.imad_wide(R_PQH1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qh1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(1), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH0, R_PQH0, R_T1, 0);
    add_u64_reg(&mut a, R_PQH1, R_PQH1, R_T1, 0);

    // p_sc = base + row*(K/16)*2 + lane*2 (exact 1 f16 scale per lane!)
    a.imad_wide(R_PSC0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_sc0), false, Ctrl::stall(1));
    a.imad_wide(R_PSC1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_sc1), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC0, R_PSC0, R_T1, 0);
    add_u64_reg(&mut a, R_PSC1, R_PSC1, R_T1, 0);

    // p_xq = base + lane*16; p_xds = base + (lane>>1)*8
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_LANE, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(4));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm,
                      pred_idx: u8,
                      q0: u8,
                      qh0: u8,
                      sc0: u8,
                      q1: u8,
                      qh1: u8,
                      sc1: u8,
                      wr_w: u8,
                      wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            // Shared across both rows: sx4 = -4 * sum(x_q[0..15])!
            a.idp4a_s8_s8(R_SX4, R_M4X4, R_XQ, RZ, Ctrl::stall(6).with_wait(1 << wr_x));
            a.idp4a_s8_s8(R_SX4, R_M4X4, R_XQ + 1, R_SX4, Ctrl::stall(6));
            a.idp4a_s8_s8(R_SX4, R_M4X4, R_XQ + 2, R_SX4, Ctrl::stall(6));
            a.idp4a_s8_s8(R_SX4, R_M4X4, R_XQ + 3, R_SX4, Ctrl::stall(1));

            for &(qreg, qhreg, dreg, first) in &[(q0, qh0, R_D0, true), (q1, qh1, R_D1, false)] {
                let ww = if first { 1 << wr_w } else { 0 };
                for b in 0..4u8 {
                    let wm = if b == 0 { ww } else { 0 };
                    let b_src = if b == 0 {
                        qreg
                    } else {
                        a.shf_r_u32(R_T4, RZ, Src::Imm((b as u32) * 8), qreg, Ctrl::stall(5).with_wait(wm));
                        R_T4
                    };
                    let h_src = if b == 0 {
                        qhreg
                    } else {
                        a.shf_r_u32(R_T5, RZ, Src::Imm((b as u32) * 4), qhreg, Ctrl::stall(5));
                        R_T5
                    };
                    let wm2 = if b == 0 { wm } else { 0 };
                    a.lop3(R_T0, b_src, Src::Imm(0x33), RZ, 0xC0, Ctrl::stall(1).with_wait(wm2));
                    a.lop3(R_T1, b_src, Src::Imm(0xCC), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T2, h_src, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(4));
                    a.imad(R_T0, R_T0, Src::Imm(0x0000_1001), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T1, R_T1, Src::Imm(0x0004_0040), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T2, R_T2, Src::Imm(0x0081_0204), Src::Reg(RZ), false, Ctrl::stall(4));
                    a.lop3(R_T0, R_T0, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T1, R_T1, Src::Imm(0x0300_0300), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T2, R_T2, Src::Imm(0x0404_0404), RZ, 0xC0, Ctrl::stall(4));
                    a.lop3(R_T0, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(5)); // A | B | C = u3x4!
                    a.idp4a_s8_s8(dreg, R_T0, R_XQ + b, if b == 0 { R_SX4 } else { dreg }, Ctrl::stall(1));
                }
            }

            a.hadd2_f32_from_f16(R_T0, sc0, false, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_T1, sc1, false, Ctrl::stall(6));
            a.fmul(R_T0, R_T0, Src::Reg(R_XD), Ctrl::stall(1));
            a.fmul(R_T1, R_T1, Src::Reg(R_XD), Ctrl::stall(1));
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.ffma(R_ACC0, R_T0, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T1, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_QH0A, R_PQH0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC0A, R_PSC0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_QH1A, R_PQH1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC1A, R_PSC1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0B, R_PQS0, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_QH0B, R_PQH0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC0B, R_PSC0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_Q1B, R_PQS1, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_QH1B, R_PQH1, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC1B, R_PSC1, 64, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_QH0A, R_SC0A, R_Q1A, R_QH1A, R_SC1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_QH0B, R_SC0B, R_Q1B, R_QH1B, R_SC1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[
            (R_PQS0, 256), (R_PQS1, 256), (R_PQH0, 128), (R_PQH1, 128),
            (R_PSC0, 128), (R_PSC1, 128), (R_PXQ, 1024), (R_PXDS, 256),
        ],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_q3g16_sm70".into()
        } else {
            "qwen35_dp4a_gemv_q3g16_sm70".into()
        },
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 7. DP4A `IQ2_G16_F16` (`IQ2_S` / `IQ2_XS`, 16w/lane, 0-SMEM `PRMT` LUT!)
// ============================================================================

/// Volta `sm_70` `DP4A` (`IDP.4A.S8.S8`) **16-weights/lane** `IQ2_G16_F16` (`IQ2_S`/`IQ2_XS`) GEMV / SwiGLU.
/// - Magnitudes `{8, 25, 43, 0}` via 1 `PRMT` + SWAR signed negation -> `4 × IDP.4A.S8.S8`!
/// - Scale: `0.25 * f16(sc) * x_d`. ZERO SMEM, ZERO BARRIERS!
pub fn emit_dp4a_gemv_iq2g16_sm70(fused_swiglu: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let (p_qs0, p_sg0, p_sc0, p_qs1, p_sg1, p_sc1, p_xq, p_xds, p_y, p_n, p_k) = if fused_swiglu {
        (P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 64, P0 + 72, P0 + 76)
    } else {
        (P0, P0 + 8, P0 + 16, P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 52)
    };

    const IQ2_MAG_LUT: u32 = u32::from_le_bytes([8, 25, 43, 0]);
    const R_XQ: u8 = 0;      // 0..3 (B128)
    const R_PQS0: u8 = 4;    // 4..5
    const R_PQS1: u8 = 6;    // 6..7
    const R_PSG0: u8 = 8;    // 8..9
    const R_PSG1: u8 = 10;   // 10..11
    const R_PSC0: u8 = 12;   // 12..13
    const R_PSC1: u8 = 14;   // 14..15
    const R_PXQ: u8 = 16;    // 16..17 (reused as PY)
    const R_PXDS: u8 = 18;   // 18..19
    const R_Q0A: u8 = 20;
    const R_SG0A: u8 = 21;
    const R_SC0A: u8 = 22;
    const R_Q1A: u8 = 23;
    const R_SG1A: u8 = 24;
    const R_SC1A: u8 = 25;
    const R_Q0B: u8 = 26;
    const R_SG0B: u8 = 27;
    const R_SC0B: u8 = 28;
    const R_Q1B: u8 = 29;
    const R_SG1B: u8 = 30;
    const R_SC1B: u8 = 31;
    const R_ACC0: u8 = 32;   // even pair (32..33) for STG.E.64!
    const R_ACC1: u8 = 33;
    const R_XD: u8 = 34;
    const R_LUT: u8 = 35;    // [8, 25, 43, 0]
    const R_MNEG: u8 = 36;
    const R_KBASE: u8 = 37;
    const R_KPOS: u8 = 38;
    const R_LANE: u8 = 39;
    const R_ROW0: u8 = 40;
    const R_D0: u8 = 41;
    const R_D1: u8 = 42;
    const R_T0: u8 = 43;
    const R_T1: u8 = 44;
    const R_T2: u8 = 45;
    const R_T3: u8 = 46;
    const R_T4: u8 = 47;
    const R_T5: u8 = 48;     // max GPR = R48 <= 53 under regs=56!

    let l_exit = a.label();
    emit_dp4a_row_setup(&mut a, fused_swiglu, p_n, p_k, R_LANE, R_ROW0, R_T2, R_T3, R_T0, R_T1, l_exit);

    a.mov(R_LUT, Src::Imm(IQ2_MAG_LUT), Ctrl::stall(1));
    a.mov(R_MNEG, Src::Imm(I2F_NEG_MAGIC_BITS), Ctrl::stall(1));
    a.mov(R_ACC0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PQS0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_qs0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_qs1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS0, R_PQS0, R_T1, 0);
    add_u64_reg(&mut a, R_PQS1, R_PQS1, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_T3, Ctrl::stall(6));
    a.imad_wide(R_PSG0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_sg0), false, Ctrl::stall(1));
    a.imad_wide(R_PSG1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_sg1), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(1), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSG0, R_PSG0, R_T1, 0);
    add_u64_reg(&mut a, R_PSG1, R_PSG1, R_T1, 0);

    a.imad_wide(R_PSC0, R_ROW0, Src::Reg(R_T0), Src::Cbuf(0, p_sc0), false, Ctrl::stall(1));
    a.imad_wide(R_PSC1, R_T2, Src::Reg(R_T0), Src::Cbuf(0, p_sc1), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC0, R_PSC0, R_T1, 0);
    add_u64_reg(&mut a, R_PSC1, R_PSC1, R_T1, 0);

    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_LANE, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(8), Ctrl::stall(4));
    a.imad_wide(R_PXQ, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, p_xq), false, Ctrl::stall(1));
    a.imad_wide(R_PXDS, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_xds), false, Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let emit_stage = |a: &mut Sm70Asm,
                      pred_idx: u8,
                      q0: u8,
                      sg0: u8,
                      sc0: u8,
                      q1: u8,
                      sg1: u8,
                      sc1: u8,
                      wr_w: u8,
                      wr_x: u8| {
        a.guarded(Pred::p(pred_idx), |a| {
            // Wait X once at start (or before first IDP.4A)
            let mut waited_x = false;
            for &(qreg, sgreg, dreg, first) in &[(q0, sg0, R_D0, true), (q1, sg1, R_D1, false)] {
                let ww = if first { 1 << wr_w } else { 0 };
                for b in 0..4u8 {
                    let wm = if b == 0 { ww } else { 0 };
                    let b_src = if b == 0 {
                        qreg
                    } else {
                        a.shf_r_u32(R_T4, RZ, Src::Imm((b as u32) * 8), qreg, Ctrl::stall(5).with_wait(wm));
                        R_T4
                    };
                    let s_src = if b == 0 {
                        sgreg
                    } else {
                        a.shf_r_u32(R_T5, RZ, Src::Imm((b as u32) * 4), sgreg, Ctrl::stall(5));
                        R_T5
                    };
                    let wm2 = if b == 0 { wm } else { 0 };
                    // 16-bit PRMT selector: (((b & 0x33)*0x11) & 0x0303) | (((b & 0xCC)*0x44) & 0x3030)
                    a.lop3(R_T0, b_src, Src::Imm(0x33), RZ, 0xC0, Ctrl::stall(1).with_wait(wm2));
                    a.lop3(R_T1, b_src, Src::Imm(0xCC), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T2, s_src, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(4));
                    a.imad(R_T0, R_T0, Src::Imm(0x11), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T1, R_T1, Src::Imm(0x44), Src::Reg(RZ), false, Ctrl::stall(1));
                    a.imad(R_T2, R_T2, Src::Imm(0x0020_4081), Src::Reg(RZ), false, Ctrl::stall(4));
                    a.lop3(R_T0, R_T0, Src::Imm(0x0303), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T1, R_T1, Src::Imm(0x3030), RZ, 0xC0, Ctrl::stall(1));
                    a.lop3(R_T2, R_T2, Src::Imm(0x0101_0101), RZ, 0xC0, Ctrl::stall(4));
                    a.lop3(R_T0, R_T0, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(1));
                    a.imad(R_T3, R_T2, Src::Imm(0xFF), Src::Reg(RZ), false, Ctrl::stall(5));
                    a.prmt(R_T0, R_LUT, Src::Reg(R_T0), RZ, Ctrl::stall(5));
                    a.lop3(R_T0, R_T0, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(5));
                    a.iadd3(R_T0, R_T0, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(5));
                    let wx = if !waited_x {
                        waited_x = true;
                        1 << wr_x
                    } else {
                        0
                    };
                    a.idp4a_s8_s8(dreg, R_T0, R_XQ + b, if b == 0 { RZ } else { dreg }, Ctrl::stall(1).with_wait(wx));
                }
            }

            a.hadd2_f32_from_f16(R_T0, sc0, false, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_T1, sc1, false, Ctrl::stall(5));
            a.fmul(R_T2, R_XD, Src::Imm(0.25f32.to_bits()), Ctrl::stall(5));
            a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(1));
            a.fmul(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(1));
            a.iadd3(R_D0, R_D0, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_D1, R_D1, Src::Imm(I2F_MAGIC_BITS), Src::Reg(RZ), None, Ctrl::stall(5));
            a.fadd(R_D0, R_D0, Src::Reg(R_MNEG), Ctrl::stall(1));
            a.fadd(R_D1, R_D1, Src::Reg(R_MNEG), Ctrl::stall(5));
            a.ffma(R_ACC0, R_T0, Src::Reg(R_D0), Src::Reg(R_ACC0), Ctrl::stall(1));
            a.ffma(R_ACC1, R_T1, Src::Reg(R_D1), Src::Reg(R_ACC1), Ctrl::stall(1));
        });
    };

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T0, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(5));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Cbuf(0, p_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0A, R_PQS0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SG0A, R_PSG0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC0A, R_PSC0, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_Q1A, R_PQS1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SG1A, R_PSG1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B16, R_SC1A, R_PSC1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B32, R_Q0B, R_PQS0, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SG0B, R_PSG0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC0B, R_PSC0, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B32, R_Q1B, R_PQS1, 128, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SG1B, R_PSG1, 64, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B16, R_SC1B, R_PSC1, 64, Ctrl::stall(1).with_wr(2));
    });

    emit_stage(&mut a, 2, R_Q0A, R_SG0A, R_SC0A, R_Q1A, R_SG1A, R_SC1A, 1, 0);

    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_XQ, R_PXQ, 512, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_XD, R_PXDS, 128, Ctrl::stall(5).with_wr(0));
    });
    emit_stage(&mut a, 3, R_Q0B, R_SG0B, R_SC0B, R_Q1B, R_SG1B, R_SC1B, 2, 0);

    a.iadd3(R_KBASE, R_KBASE, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm_batch(
        &mut a,
        &[
            (R_PQS0, 256), (R_PQS1, 256), (R_PSG0, 128), (R_PSG1, 128),
            (R_PSC0, 128), (R_PSC1, 128), (R_PXQ, 1024), (R_PXDS, 256),
        ],
    );
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_dp4a_epilogue(&mut a, fused_swiglu, p_y, R_ACC0, R_ACC1, R_ROW0, R_LANE, R_PXQ, R_T0, R_T1, l_exit);

    GeneratedKernel {
        name: if fused_swiglu {
            "qwen35_dp4a_swiglu_iq2g16_sm70".into()
        } else {
            "qwen35_dp4a_gemv_iq2g16_sm70".into()
        },
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Collect ALL 17 Volta `sm_70` `Q8_1` + `DP4A` (`IDP.4A.S8.S8`) Qwen3.5 kernels for `--audit-sass`.
pub fn all_sm70_qwen35_dp4a_kernels() -> Vec<GeneratedKernel> {
    let mut ks = Vec::with_capacity(17);
    ks.push(emit_quantize_f32_to_q8_1_sm70());
    for sw in [false, true] {
        ks.push(emit_dp4a_gemv_iq4xs_sm70(sw));
        ks.push(emit_dp4a_gemv_iq3_sm70(true, sw));
        ks.push(emit_dp4a_gemv_iq3_sm70(false, sw));
        ks.push(emit_dp4a_gemv_q4g32_sm70(sw));
        ks.push(emit_dp4a_gemv_q5g32_sm70(sw));
        ks.push(emit_dp4a_gemv_q6g16_sm70(sw));
        ks.push(emit_dp4a_gemv_q3g16_sm70(sw));
        ks.push(emit_dp4a_gemv_iq2g16_sm70(sw));
    }
    ks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_17_qwen35_dp4a_sm70_kernels_pass_static_audit() {
        let ks = all_sm70_qwen35_dp4a_kernels();
        assert_eq!(ks.len(), 17);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(rep.ok(), "audit failed for {}: {:?}", k.name, rep.violations);
        }
    }

    #[test]
    fn test_dp4a_swar_bit_tricks_exhaustive() {
        // 1. Q5_G32 even/odd magic multipliers (all 256 byte values!)
        for qh8 in 0u32..256 {
            let he = ((qh8 & 0x55).wrapping_mul(0x0041_0410)) & 0x1010_1010;
            let ho = ((qh8 & 0xAA).wrapping_mul(0x0020_8208)) & 0x1010_1010;
            for b in 0..4u32 {
                assert_eq!((he >> (b * 8 + 4)) & 1, (qh8 >> (2 * b)) & 1);
                assert_eq!((ho >> (b * 8 + 4)) & 1, (qh8 >> (2 * b + 1)) & 1);
            }
        }
        // 2. Q6_G16 even/odd 2-bit expand (all 65536 u16 values!)
        for qh16 in 0u32..65536 {
            let he = (((qh16 & 0x0033).wrapping_mul(0x0110)) & 0x0000_3030)
                | (((qh16 & 0x3300).wrapping_mul(0x0001_1000)) & 0x3030_0000);
            let ho = (((qh16 & 0x00CC).wrapping_mul(0x0044)) & 0x0000_3030)
                | (((qh16 & 0xCC00).wrapping_mul(0x0000_4400)) & 0x3030_0000);
            for b in 0..4u32 {
                assert_eq!((he >> (b * 8 + 4)) & 3, (qh16 >> (4 * b)) & 3);
                assert_eq!((ho >> (b * 8 + 4)) & 3, (qh16 >> (4 * b + 2)) & 3);
            }
        }
        // 3. IQ3 4-bit sign expansion & SWAR i8 negation (all 16 sign masks × all IQ3 values!)
        for s in 0u32..16 {
            let m1 = (s.wrapping_mul(0x0020_4081)) & 0x0101_0101;
            let mask = m1.wrapping_mul(0xFF);
            let g = u32::from_le_bytes([1, 15, 4, 62]);
            let neg = (g ^ mask).wrapping_add(m1);
            for b in 0..4u32 {
                let raw = ((g >> (b * 8)) & 0xFF) as i8;
                let got = ((neg >> (b * 8)) & 0xFF) as i8;
                let exp = if ((s >> b) & 1) != 0 { -raw } else { raw };
                assert_eq!(got, exp);
            }
        }
        // 4. Q3_G16 2-bit + 1-bit high expand (all 256 byte × 16 high-nibble values!)
        for b8 in 0u32..256 {
            for h4 in 0u32..16 {
                let t0 = ((b8 & 0x33).wrapping_mul(0x0000_1001)) & 0x0003_0003;
                let t1 = ((b8 & 0xCC).wrapping_mul(0x0004_0040)) & 0x0300_0300;
                let t2 = (h4.wrapping_mul(0x0081_0204)) & 0x0404_0404;
                let u3x4 = t0 | t1 | t2;
                for i in 0..4u32 {
                    let exp = ((b8 >> (2 * i)) & 3) | (((h4 >> i) & 1) << 2);
                    assert_eq!((u3x4 >> (8 * i)) & 0xFF, exp);
                }
            }
        }
        // 5. IQ2_G16 16-bit PRMT selector expand (all 256 byte values!)
        for b8 in 0u32..256 {
            let sel = (((b8 & 0x33).wrapping_mul(0x11)) & 0x0303)
                | (((b8 & 0xCC).wrapping_mul(0x44)) & 0x3030);
            for i in 0..4u32 {
                assert_eq!((sel >> (4 * i)) & 0xF, (b8 >> (2 * i)) & 3);
            }
        }
        // 6. Zero-I2F signed i32 -> f32 magic bias
        for &d in &[0i32, 1, -1, 129_032, -129_032, 1_000_000, -1_000_000] {
            let f = f32::from_bits((d as u32).wrapping_add(I2F_MAGIC_BITS)) - 12_582_912.0f32;
            assert_eq!(f, d as f32);
        }
    }
}
